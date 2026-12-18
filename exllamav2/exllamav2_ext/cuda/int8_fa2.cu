#include "int8_fa2.cuh"
#include "int8_decode.cuh"
#include "kv_paged.cuh"

// FA2-style pipelined INT8 verify attention. HD templated (512 and 128); NQ =
// (nq/nkv)*q_len must be a multiple of 16 (hd512: 16/32; hd128: 16/32/48 — Behemoth
// Mistral nq96/nkv8 group12, W=3 -> q_len4 -> NQ48).
//
// Why this exists: the warp kernel is CUDA-core compute-bound (~35 GB/s effective)
// and the HMMA kernel runs QK^T on only the hs==0 warp of each query tile (2 of 8
// warps), so its QK phase is ~4x longer than the PV phase that follows it. Both
// lose to FlashInfer's fp16 paged prefill at long context, which is why INT8 KV
// made verify SLOWER there despite halving the bytes. hd128 had NO tensor-core
// path at all (the warp kernel only) — this adds it.
//
// Here every warp does useful work in BOTH phases:
//   QK: warp w owns keys [w*8, w*8+8) of the TK=32 tile  -> mma m16n8k16, N=8 full
//   PV: warp w owns HD cols [w*HPW, (w+1)*HPW)           -> HPW/8 n-tiles
// Both are MT*(TK/16 ... ) mma per warp per tile (MT = NQ/16), phases balanced.
// Cross-warp online softmax reduces only per-row m/l partials through smem (never
// the full S tile). K/V stream as INT8 through double-buffered cp.async tiles and
// are dequantized to half in registers at fragment-load time.
//
// Graph-safe and numerically identical in scheme to int8_attn_fast: fp16 scales
// (per-(token,head) when group_size==0, else per-(token,head,group) along head_dim),
// exp2 online softmax, unnormalized fp32 partials + (m,l) merged by int8_merge_cuda.
// Per-row causal frontier kv_len_dev[b] - q_len + r + 1.
//
// Per-group scales (group_size>0, a multiple of 16 dividing HD): the scale smem
// tiles hold ng=HD/group_size halves per key instead of one. QK reads the scale of
// the group owning each 16-dim k-step; PV reads the group owning each warp's HD
// column tile. group_size==0 reduces every index to the legacy per-head layout.

#define FA2_NW 4
#define FA2_TK 32
#define FA2_KPW (FA2_TK / FA2_NW)      // 8 keys per warp in QK

__device__ __forceinline__ void fa2_cp16(void* smem, const void* gmem, bool valid)
{
    unsigned s = (unsigned)__cvta_generic_to_shared(smem);
    int sz = valid ? 16 : 0;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(s), "l"(gmem), "r"(sz));
}

__device__ __forceinline__ void fa2_commit() { asm volatile("cp.async.commit_group;\n"); }

template <int N>
__device__ __forceinline__ void fa2_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N)); }

__device__ __forceinline__ void fa2_mma(float& d0, float& d1, float& d2, float& d3,
                                        unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                        unsigned b0, unsigned b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ unsigned fa2_h2i(half a, half b)
{
    __half2 h = __halves2half2(a, b);
    return *(unsigned*)&h;
}

// int8 pair -> dequantized half2 (bit-identical to float multiply then round:
// both operands are exact halves, so the product rounds once either way).
__device__ __forceinline__ unsigned fa2_deq2(int a, int b, half2 sc)
{
    __half2 h = __halves2half2(__int2half_rn(a), __int2half_rn(b));
    h = __hmul2(h, sc);
    return *(unsigned*)&h;
}

template <int NQ, int HD>
__global__ void __launch_bounds__(FA2_NW * 32, 1)
int8_attn_fa2_kernel(
    const half* __restrict__ q,
    const int8_t* __restrict__ k_i8,
    const int8_t* __restrict__ v_i8,
    const half* __restrict__ k_scale,
    const half* __restrict__ v_scale,
    float* __restrict__ po,
    float* __restrict__ pl,
    const int* __restrict__ kv_len_dev,
    const int* __restrict__ row_map,
    const int* __restrict__ page_table,
    int pt_stride,
    int depth, int q_len, int num_qo_heads, int num_kv_heads,
    int num_splits, int batch_size, float scale_log2e, int group_size)
{
    constexpr int HPW = HD / FA2_NW;       // HD cols per warp in PV
    constexpr int MT = NQ / 16;            // mma M-tiles
    constexpr int NT = HPW / 8;            // PV n-tiles per warp
    constexpr int KS = HD / 16;            // QK k-steps
    constexpr int ROWS_PER_WARP = NQ / FA2_NW;
    const int ng = group_size > 0 ? HD / group_size : 1;   // scale groups per head
    const int ksg = group_size > 0 ? group_size / 16 : KS; // QK k-steps per group

    // sm86 caps a block at 101376 B. K double-buffered, V single (prefetched at the
    // top of the tile, waited on before PV). hd128 fits with room to spare.
    extern __shared__ char smem_raw[];
    int8_t* Ks = (int8_t*)smem_raw;                                  // 2 * TK * HD
    int8_t* Vs = Ks + 2 * FA2_TK * HD;                               // TK * HD
    half*   Qs = (half*)(Vs + FA2_TK * HD);                          // NQ * HD
    half*   Ps = Qs + NQ * HD;                                       // NQ * TK
    float*  m_run = (float*)(Ps + NQ * FA2_TK);
    float*  l_run = m_run + NQ;
    float*  m_part = l_run + NQ;                                     // NW * NQ
    float*  l_part = m_part + FA2_NW * NQ;
    float*  m_new = l_part + FA2_NW * NQ;
    float*  alpha = m_new + NQ;
    half*   ks_s = (half*)(alpha + NQ);                              // 2 * TK * ng (double buffered)
    half*   vs_s = ks_s + 2 * FA2_TK * ng;                           // TK * ng

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;             // mma group id (row / key-n)
    const int tig = lane & 3;              // thread in group (col / k)

    const int wid = blockIdx.x;
    const int total = num_kv_heads * num_splits * batch_size;
    if (wid >= total) return;
    const int kvh = wid % num_kv_heads;
    const int sb = wid / num_kv_heads;
    const int split = sb % num_splits;
    const int b = sb / num_splits;
    const int br = row_map ? row_map[b] : b;
    const int group = num_qo_heads / num_kv_heads;
    const int kv_len0 = kv_len_dev[b];

    const int chunk = (kv_len0 + num_splits - 1) / num_splits;
    const int kv_begin = split * chunk;
    int kv_end = kv_begin + chunk;
    if (kv_end > kv_len0) kv_end = kv_len0;

    const long kstride = (long)num_kv_heads * HD;
    const long rowoff = page_table ? 0 : (long)br * depth;
    const int8_t* kbase = k_i8 + rowoff * kstride + (long)kvh * HD;
    const int8_t* vbase = v_i8 + rowoff * kstride + (long)kvh * HD;
    const long sstride = (long)num_kv_heads * ng;
    const half* skbase = k_scale + (rowoff * num_kv_heads + kvh) * ng;
    const half* svbase = v_scale + (rowoff * num_kv_heads + kvh) * ng;

    // ---- Q into smem (row qi = h*q_len + r within this kv head's GQA group) ----
    {
        const int chunks = NQ * HD * 2 / 16;
        for (int c = tid; c < chunks; c += FA2_NW * 32)
        {
            int qi = c / (HD * 2 / 16);
            int off = (c % (HD * 2 / 16)) * 16;
            int h = qi / q_len, r = qi % q_len;
            const half* src = q + (((long)b * q_len + r) * num_qo_heads + kvh * group + h) * HD + off / 2;
            fa2_cp16(Qs + qi * HD + off / 2, src, true);
        }
        fa2_commit();
    }

    // ---- per-row causal frontiers for this lane's accumulator rows ----
    float causA[MT], causB[MT];
    #pragma unroll
    for (int mt = 0; mt < MT; mt++)
    {
        int qiA = mt * 16 + gid, qiB = mt * 16 + gid + 8;
        causA[mt] = (float)(kv_len0 - q_len + (qiA % q_len) + 1);
        causB[mt] = (float)(kv_len0 - q_len + (qiB % q_len) + 1);
    }

    // ---- O accumulators (this warp's HD slice) ----
    float oacc[MT][NT][4];
    #pragma unroll
    for (int mt = 0; mt < MT; mt++)
        #pragma unroll
        for (int nt = 0; nt < NT; nt++)
            #pragma unroll
            for (int i = 0; i < 4; i++) oacc[mt][nt][i] = 0.0f;

    if (tid < NQ) { m_run[tid] = -1e30f; l_run[tid] = 0.0f; }

    // ---- prologue: first K/V tile ----
    const int ntiles = (kv_end > kv_begin) ? (kv_end - kv_begin + FA2_TK - 1) / FA2_TK : 0;
    const int chunks = FA2_TK * HD / 16;
    auto issue_k = [&](int t, int buf)
    {
        int key0 = kv_begin + t * FA2_TK;
        int nu = min(FA2_TK, kv_end - key0);
        for (int c = tid; c < chunks; c += FA2_NW * 32)
        {
            int kk = c / (HD / 16);
            int off = (c % (HD / 16)) * 16;
            bool ok = kk < nu;
            long ko = kv_paged_key(page_table, pt_stride, b, key0 + (ok ? kk : 0), 0);  // base pointers already carry rowoff
            long g = ko * kstride + off;
            fa2_cp16(Ks + buf * FA2_TK * HD + kk * HD + off, kbase + g, ok);
        }
        for (int i = tid; i < FA2_TK * ng; i += FA2_NW * 32)
        {
            int kk = i / ng, gr = i - kk * ng;
            bool ok = kk < nu;
            long ko = kv_paged_key(page_table, pt_stride, b, key0 + kk, 0);  // base pointers already carry rowoff
            ks_s[buf * FA2_TK * ng + i] = ok ? skbase[ko * sstride + gr] : __float2half(0.0f);
        }
    };
    auto issue_v = [&](int t)
    {
        int key0 = kv_begin + t * FA2_TK;
        int nu = min(FA2_TK, kv_end - key0);
        for (int c = tid; c < chunks; c += FA2_NW * 32)
        {
            int kk = c / (HD / 16);
            int off = (c % (HD / 16)) * 16;
            bool ok = kk < nu;
            long ko = kv_paged_key(page_table, pt_stride, b, key0 + (ok ? kk : 0), 0);  // base pointers already carry rowoff
            long g = ko * kstride + off;
            fa2_cp16(Vs + kk * HD + off, vbase + g, ok);
        }
        for (int i = tid; i < FA2_TK * ng; i += FA2_NW * 32)
        {
            int kk = i / ng, gr = i - kk * ng;
            bool ok = kk < nu;
            long ko = kv_paged_key(page_table, pt_stride, b, key0 + kk, 0);  // base pointers already carry rowoff
            vs_s[i] = ok ? svbase[ko * sstride + gr] : __float2half(0.0f);
        }
    };

    if (ntiles > 0) { issue_k(0, 0); fa2_commit(); }
    fa2_wait<0>();
    __syncthreads();

    for (int t = 0; t < ntiles; t++)
    {
        const int buf = t & 1;
        const int key0 = kv_begin + t * FA2_TK;
        const int nu = min(FA2_TK, kv_end - key0);
        const int8_t* Kt = Ks + buf * FA2_TK * HD;
        const int8_t* Vt = Vs;

        if (t + 1 < ntiles) issue_k(t + 1, buf ^ 1);
        issue_v(t);
        fa2_commit();

        // ---------------- QK^T: this warp's 8 keys ----------------
        float s[MT][4];
        #pragma unroll
        for (int mt = 0; mt < MT; mt++)
            #pragma unroll
            for (int i = 0; i < 4; i++) s[mt][i] = 0.0f;

        const int kw = warp * FA2_KPW + gid;      // key index within the tile
        #pragma unroll
        for (int ks = 0; ks < KS; ks++)
        {
            const int hd0 = ks * 16 + tig * 2;
            const half2 ksc = __half2half2(ks_s[buf * FA2_TK * ng + kw * ng + ks / ksg]);
            const int8_t* kp = Kt + kw * HD + hd0;
            unsigned b0 = fa2_deq2(kp[0], kp[1], ksc);
            unsigned b1 = fa2_deq2(kp[8], kp[9], ksc);
            #pragma unroll
            for (int mt = 0; mt < MT; mt++)
            {
                const half* qa = Qs + (mt * 16 + gid) * HD + hd0;
                const half* qb = Qs + (mt * 16 + gid + 8) * HD + hd0;
                unsigned a0 = *(const unsigned*)(qa);
                unsigned a1 = *(const unsigned*)(qb);
                unsigned a2 = *(const unsigned*)(qa + 8);
                unsigned a3 = *(const unsigned*)(qb + 8);
                fa2_mma(s[mt][0], s[mt][1], s[mt][2], s[mt][3], a0, a1, a2, a3, b0, b1);
            }
        }

        #pragma unroll
        for (int mt = 0; mt < MT; mt++)
            #pragma unroll
            for (int i = 0; i < 4; i++) s[mt][i] *= scale_log2e;

        // ---------------- online softmax (cross-warp m/l reduction) ----------------
        const int kcl = warp * FA2_KPW + tig * 2;            // this lane's 2 keys, tile-local
        const int gkey0 = key0 + kcl;                        // ... and global
        float lmaxA[MT], lmaxB[MT];
        #pragma unroll
        for (int mt = 0; mt < MT; mt++)
        {
            float a0 = (gkey0 + 0 < causA[mt] && kcl + 0 < nu) ? s[mt][0] : -1e30f;
            float a1 = (gkey0 + 1 < causA[mt] && kcl + 1 < nu) ? s[mt][1] : -1e30f;
            float b0 = (gkey0 + 0 < causB[mt] && kcl + 0 < nu) ? s[mt][2] : -1e30f;
            float b1 = (gkey0 + 1 < causB[mt] && kcl + 1 < nu) ? s[mt][3] : -1e30f;
            lmaxA[mt] = fmaxf(a0, a1);
            lmaxB[mt] = fmaxf(b0, b1);
            lmaxA[mt] = fmaxf(lmaxA[mt], __shfl_xor_sync(0xffffffffu, lmaxA[mt], 1));
            lmaxA[mt] = fmaxf(lmaxA[mt], __shfl_xor_sync(0xffffffffu, lmaxA[mt], 2));
            lmaxB[mt] = fmaxf(lmaxB[mt], __shfl_xor_sync(0xffffffffu, lmaxB[mt], 1));
            lmaxB[mt] = fmaxf(lmaxB[mt], __shfl_xor_sync(0xffffffffu, lmaxB[mt], 2));
            if (tig == 0)
            {
                m_part[warp * NQ + mt * 16 + gid] = lmaxA[mt];
                m_part[warp * NQ + mt * 16 + gid + 8] = lmaxB[mt];
            }
        }
        __syncthreads();

        #pragma unroll
        for (int i = 0; i < ROWS_PER_WARP; i++)
        {
            int row = warp * ROWS_PER_WARP + i;
            float tm = m_part[row];
            #pragma unroll
            for (int w = 1; w < FA2_NW; w++) tm = fmaxf(tm, m_part[w * NQ + row]);
            float mo = m_run[row];
            float mn = fmaxf(mo, tm);
            m_new[row] = mn;
            alpha[row] = exp2f(mo - mn);
        }
        __syncthreads();

        float lsumA[MT], lsumB[MT];
        #pragma unroll
        for (int mt = 0; mt < MT; mt++)
        {
            float alA = alpha[mt * 16 + gid];
            float alB = alpha[mt * 16 + gid + 8];
            float mnA = m_new[mt * 16 + gid];
            float mnB = m_new[mt * 16 + gid + 8];
            #pragma unroll
            for (int nt = 0; nt < NT; nt++)
            {
                oacc[mt][nt][0] *= alA; oacc[mt][nt][1] *= alA;
                oacc[mt][nt][2] *= alB; oacc[mt][nt][3] *= alB;
            }
            float p0 = (gkey0 + 0 < causA[mt] && kcl + 0 < nu) ? exp2f(s[mt][0] - mnA) : 0.0f;
            float p1 = (gkey0 + 1 < causA[mt] && kcl + 1 < nu) ? exp2f(s[mt][1] - mnA) : 0.0f;
            float p2 = (gkey0 + 0 < causB[mt] && kcl + 0 < nu) ? exp2f(s[mt][2] - mnB) : 0.0f;
            float p3 = (gkey0 + 1 < causB[mt] && kcl + 1 < nu) ? exp2f(s[mt][3] - mnB) : 0.0f;
            Ps[(mt * 16 + gid) * FA2_TK + kcl] = __float2half(p0);
            Ps[(mt * 16 + gid) * FA2_TK + kcl + 1] = __float2half(p1);
            Ps[(mt * 16 + gid + 8) * FA2_TK + kcl] = __float2half(p2);
            Ps[(mt * 16 + gid + 8) * FA2_TK + kcl + 1] = __float2half(p3);
            lsumA[mt] = p0 + p1;
            lsumB[mt] = p2 + p3;
            lsumA[mt] += __shfl_xor_sync(0xffffffffu, lsumA[mt], 1);
            lsumA[mt] += __shfl_xor_sync(0xffffffffu, lsumA[mt], 2);
            lsumB[mt] += __shfl_xor_sync(0xffffffffu, lsumB[mt], 1);
            lsumB[mt] += __shfl_xor_sync(0xffffffffu, lsumB[mt], 2);
            if (tig == 0)
            {
                l_part[warp * NQ + mt * 16 + gid] = lsumA[mt];
                l_part[warp * NQ + mt * 16 + gid + 8] = lsumB[mt];
            }
        }
        __syncthreads();

        #pragma unroll
        for (int i = 0; i < ROWS_PER_WARP; i++)
        {
            int row = warp * ROWS_PER_WARP + i;
            float ls = l_part[row];
            #pragma unroll
            for (int w = 1; w < FA2_NW; w++) ls += l_part[w * NQ + row];
            l_run[row] = l_run[row] * alpha[row] + ls;
            m_run[row] = m_new[row];
        }
        __syncthreads();

        // ---------------- PV: this warp's HD cols ----------------
        fa2_wait<0>();
        __syncthreads();
        const int hdw = warp * HPW;
        #pragma unroll
        for (int ks = 0; ks < FA2_TK / 16; ks++)
        {
            const int k0 = ks * 16 + tig * 2;
            #pragma unroll
            for (int nt = 0; nt < NT; nt++)
            {
                const int hd = hdw + nt * 8 + gid;
                const int vg = group_size > 0 ? hd / group_size : 0;
                const half sv0 = vs_s[k0 * ng + vg];
                const half sv1 = vs_s[(k0 + 1) * ng + vg];
                const half sv8 = vs_s[(k0 + 8) * ng + vg];
                const half sv9 = vs_s[(k0 + 9) * ng + vg];
                unsigned b0 = fa2_h2i(__hmul(__int2half_rn(Vt[k0 * HD + hd]), sv0),
                                      __hmul(__int2half_rn(Vt[(k0 + 1) * HD + hd]), sv1));
                unsigned b1 = fa2_h2i(__hmul(__int2half_rn(Vt[(k0 + 8) * HD + hd]), sv8),
                                      __hmul(__int2half_rn(Vt[(k0 + 9) * HD + hd]), sv9));
                #pragma unroll
                for (int mt = 0; mt < MT; mt++)
                {
                    const half* pa = Ps + (mt * 16 + gid) * FA2_TK + k0;
                    const half* pb = Ps + (mt * 16 + gid + 8) * FA2_TK + k0;
                    unsigned a0 = *(const unsigned*)(pa);
                    unsigned a1 = *(const unsigned*)(pb);
                    unsigned a2 = *(const unsigned*)(pa + 8);
                    unsigned a3 = *(const unsigned*)(pb + 8);
                    fa2_mma(oacc[mt][nt][0], oacc[mt][nt][1], oacc[mt][nt][2], oacc[mt][nt][3],
                            a0, a1, a2, a3, b0, b1);
                }
            }
        }

        __syncthreads();
    }

    // ---------------- unnormalized partials + (m,l) ----------------
    const int HR = num_qo_heads * q_len;
    #pragma unroll
    for (int mt = 0; mt < MT; mt++)
    {
        int qiA = mt * 16 + gid, qiB = mt * 16 + gid + 8;
        int hA = qiA / q_len, rA = qiA % q_len;
        int hB = qiB / q_len, rB = qiB % q_len;
        int hrA = rA * num_qo_heads + kvh * group + hA;
        int hrB = rB * num_qo_heads + kvh * group + hB;
        long baseA = (((long)b * num_splits + split) * HR + hrA) * HD + warp * HPW;
        long baseB = (((long)b * num_splits + split) * HR + hrB) * HD + warp * HPW;
        #pragma unroll
        for (int nt = 0; nt < NT; nt++)
        {
            int c = nt * 8 + tig * 2;
            po[baseA + c] = oacc[mt][nt][0];
            po[baseA + c + 1] = oacc[mt][nt][1];
            po[baseB + c] = oacc[mt][nt][2];
            po[baseB + c + 1] = oacc[mt][nt][3];
        }
        if (tig == 0)
        {
            long miA = (((long)b * num_splits + split) * HR + hrA) * 2;
            long miB = (((long)b * num_splits + split) * HR + hrB) * 2;
            pl[miA + 0] = m_run[qiA]; pl[miA + 1] = l_run[qiA];
            pl[miB + 0] = m_run[qiB]; pl[miB + 1] = l_run[qiB];
        }
    }
}

template <int NQ, int HD>
static void launch_fa2(
    const half* q, const int8_t* k8, const int8_t* v8, const half* ks, const half* vs,
    float* po, float* pl, const int* kvl, const int* row_map,
    const int* page_table, int pt_stride,
    int depth, int qlen, int nq, int nkv, int splits, int B, float sc, int group_size,
    cudaStream_t stream)
{
    const int ng = group_size > 0 ? HD / group_size : 1;
    const int smem = 2 * FA2_TK * HD                      // K int8, double buffered
                   + FA2_TK * HD                          // V int8, single (prefetched)
                   + NQ * HD * 2                          // Q half
                   + NQ * FA2_TK * 2                      // P half
                   + NQ * 4 * 4                           // m_run, l_run, m_new, alpha
                   + FA2_NW * NQ * 4 * 2                  // m_part, l_part
                   + 2 * FA2_TK * ng * 2                  // k scales, double buffered
                   + FA2_TK * ng * 2;                     // v scales, single
    // Worst case is the finest group (16 dims -> ng = HD/16); the opt-in attribute
    // is set once at that ceiling so any runtime group_size launch fits.
    constexpr int smem_max = 2 * FA2_TK * HD + FA2_TK * HD + NQ * HD * 2
                           + NQ * FA2_TK * 2 + NQ * 4 * 4 + FA2_NW * NQ * 4 * 2
                           + 2 * FA2_TK * (HD / 16) * 2 + FA2_TK * (HD / 16) * 2;
    static_assert(smem_max <= 101376, "sm86 per-block shared memory optin limit");
    static bool attr_set = false;
    if (!attr_set)
    {
        cudaFuncSetAttribute(int8_attn_fa2_kernel<NQ, HD>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, smem_max);
        attr_set = true;
    }
    int total = nkv * splits * B;
    int8_attn_fa2_kernel<NQ, HD><<<total, FA2_NW * 32, smem, stream>>>(
        q, k8, v8, ks, vs, po, pl, kvl, row_map, page_table, pt_stride,
        depth, qlen, nq, nkv, splits, B, sc, group_size);
}

void int8_attn_fa2_cuda(
    const half* q, const int8_t* k_i8, const int8_t* v_i8,
    const half* k_scale, const half* v_scale, half* o,
    float* po, float* pl, const int* kv_len_dev, const int* row_map,
    const int* page_table, int pt_stride,
    int depth, int batch_size, int q_len, int num_qo_heads, int num_kv_heads,
    int num_splits, float sm_scale, int head_dim, int group_size, cudaStream_t stream)
{
    if (num_kv_heads <= 0 || num_qo_heads % num_kv_heads != 0) return;
    if (head_dim != 512 && head_dim != 128) return;
    int group = num_qo_heads / num_kv_heads;
    int nq_rt = group * q_len;
    if (nq_rt % 16 != 0) return;   // unsupported geometry -- caller falls back
    // Per-group scales: the QK phase dequantizes whole 16-dim k-steps with one
    // scale, so the group must be a multiple of 16 dividing head_dim. Anything
    // else -> no-op, caller falls back to int8_attn_fast (per-lane group index).
    if (group_size <= 0 || group_size >= head_dim) group_size = 0;
    if (group_size > 0 && (head_dim % group_size != 0 || group_size % 16 != 0)) return;
    float scale_log2e = sm_scale * 1.4426950408889634f;

#define FA2_LAUNCH(NQV, HDV) \
    launch_fa2<NQV, HDV>(q, k_i8, v_i8, k_scale, v_scale, po, pl, kv_len_dev, row_map, \
                         page_table, pt_stride, \
                         depth, q_len, num_qo_heads, num_kv_heads, num_splits, batch_size, \
                         scale_log2e, group_size, stream)
    if (head_dim == 512)
    {
        if (nq_rt == 16) FA2_LAUNCH(16, 512);
        else if (nq_rt == 32) FA2_LAUNCH(32, 512);
        else return;
    }
    else // head_dim == 128
    {
        if (nq_rt == 16) FA2_LAUNCH(16, 128);
        else if (nq_rt == 32) FA2_LAUNCH(32, 128);
        else if (nq_rt == 48) FA2_LAUNCH(48, 128);
        else return;
    }
#undef FA2_LAUNCH
    int HR = num_qo_heads * q_len;
    int8_merge_cuda(po, pl, o, HR, batch_size, num_splits, head_dim, stream);
}
