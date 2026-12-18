#include "int8_attn_fast.cuh"
#include "int8_decode.cuh"
#include "kv_paged.cuh"

// Fast INT8 KV attention (decode q_len=1 AND verify q_len>1 in one kernel).
//
// Root cause of the old warp-per-CTA family's slowness (P10b gate, 2026-11-23):
// sm86 caps resident CTAs per SM at 16, so 32-thread CTAs hard-cap occupancy at
// 16 warps/SM (33%) regardless of registers -- too few in-flight loads to hide
// memory latency (~52-81 GB/s vs FI 340-530). Two fixes here:
//   1. WARPS_PER_CTA=4 independent warps per 128-thread CTA (no shared memory,
//      no syncs -- each warp owns one (head-row, split, batch) work item), so
//      the 16-CTA cap now allows up to 64 warps/SM (register-limited below).
//   2. U=4 multi-key unroll: four independent dot-product chains per warp with
//      interleaved shfl reductions -> 4x the memory-level parallelism per warp.
// Adjacent warps in a CTA share the same split chunk and (via GQA) the same kv
// head bytes, so L2 absorbs the cross-warp reuse exactly like the old kernel.
//
// Graph-safe: device-side kv_len frontier, caller-owned persistent partials,
// optional logical->physical row_map. Same numerical scheme as int8_decode
// (per-(token,head) fp16 scales, exp2 online softmax, fp32 partials + merge).

#define WARPS_PER_CTA 4
// U=1 + 8 CTAs/SM (32 warps, 67% occupancy, ~48 regs, no spill) measured best of
// the warp family on sm86 (standalone sweep 2026-11-24): decode ~130 GB/s, verify
// ~35 GB/s effective. Multi-row verify is COMPUTE-bound (per-key dot + 5-shfl
// reduction + exp2 online softmax on CUDA cores), not memory-bound -- key-outer
// rows-inner (no redundant reads) and shared-tile variants are no faster. Matching
// FlashInfer's ~500 GB/s verify needs an HMMA/tensor-core tiled kernel (future work).
#define U 1

template <int HD>
__global__ void __launch_bounds__(128, 8)
int8_attn_fast_kernel
(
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
    int depth,
    int q_len,
    int num_qo_heads,
    int num_kv_heads,
    int num_splits,
    int batch_size,
    float scale_log2e,
    int group_size
)
{
    constexpr int DPL = HD / 32;
    const int HR = num_qo_heads * q_len;
    const int wid = blockIdx.x * WARPS_PER_CTA + (threadIdx.x >> 5);
    const int total = HR * num_splits * batch_size;
    if (wid >= total) return;
    // hr-major within a (split, batch) group: adjacent warps share kv-head bytes.
    const int hr = wid % HR;
    const int sb = wid / HR;
    const int split = sb % num_splits;
    const int b = sb / num_splits;
    const int h = hr % num_qo_heads;
    const int r = hr / num_qo_heads;
    const int br = row_map ? row_map[b] : b;
    // Verify: row r's causal frontier is kv_len - q_len + r + 1 (kv_len_dev holds
    // the frontier AFTER all q_len rows were written). Decode (q_len=1): kv_len.
    const int kv_len = kv_len_dev[b] - q_len + r + 1;
    const int lane = threadIdx.x & 31;
    const int d0 = lane * DPL;
    const int kvh = h / (num_qo_heads / num_kv_heads);
    const int ng = group_size > 0 ? HD / group_size : 1;
    const int gidx = group_size > 0 ? d0 / group_size : 0;

    const int chunk = (kv_len + num_splits - 1) / num_splits;
    const int kv_begin = split * chunk;
    int kv_end = kv_begin + chunk;
    if (kv_end > kv_len) kv_end = kv_len;

    float qf[DPL];
    {
        const half* qp = q + (((long)b * q_len + r) * num_qo_heads + h) * HD + d0;
        #pragma unroll
        for (int i = 0; i < DPL; i++) qf[i] = __half2float(qp[i]) * scale_log2e;
    }

    float oacc[DPL];
    #pragma unroll
    for (int i = 0; i < DPL; i++) oacc[i] = 0.0f;
    float m_i = -1e30f, l_i = 0.0f;

    const long rowoff = page_table ? 0 : (long)br * depth;
    const int8_t* kbase = k_i8 + rowoff * num_kv_heads * HD + (long)kvh * HD + d0;
    const int8_t* vbase = v_i8 + rowoff * num_kv_heads * HD + (long)kvh * HD + d0;
    const half* skbase = k_scale + (rowoff * num_kv_heads + kvh) * ng + gidx;
    const half* svbase = v_scale + (rowoff * num_kv_heads + kvh) * ng + gidx;
    const long sstride = (long)num_kv_heads * ng;

    for (int key = kv_begin; key < kv_end; key += U)
    {
        int8_t kr[U][DPL], vr[U][DPL];
        float sk[U], sv[U], s[U];
        const int nu = min(U, kv_end - key);
        #pragma unroll
        for (int u = 0; u < U; u++)
        {
            if (u < nu)
            {
                const long ko = kv_paged_key(page_table, pt_stride, b, key + u, 0);  // base pointers already carry rowoff
                const int8_t* kp = kbase + ko * num_kv_heads * HD;
                const int8_t* vp = vbase + ko * num_kv_heads * HD;
                int8_load_dims<DPL>(kr[u], kp);
                int8_load_dims<DPL>(vr[u], vp);
                sk[u] = __half2float(skbase[ko * sstride]);
                sv[u] = __half2float(svbase[ko * sstride]);
            }
        }
        // U independent dot products; the shfl chains interleave (MLP).
        #pragma unroll
        for (int u = 0; u < U; u++)
        {
            s[u] = 0.0f;
            if (u < nu)
            {
                #pragma unroll
                for (int i = 0; i < DPL; i++)
                    s[u] = fmaf(qf[i], (float)kr[u][i] * sk[u], s[u]);
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
        {
            #pragma unroll
            for (int u = 0; u < U; u++)
                s[u] += __shfl_xor_sync(0xffffffffu, s[u], off);
        }
        // Online softmax over the U scores (sequential, cheap vs the loads).
        #pragma unroll
        for (int u = 0; u < U; u++)
        {
            if (u < nu)
            {
                float mnew = fmaxf(m_i, s[u]);
                float alpha = exp2f(m_i - mnew);
                float p = exp2f(s[u] - mnew);
                l_i = l_i * alpha + p;
                #pragma unroll
                for (int i = 0; i < DPL; i++)
                    oacc[i] = oacc[i] * alpha + p * ((float)vr[u][i] * sv[u]);
                m_i = mnew;
            }
        }
    }

    long pbase = (((long)b * num_splits + split) * HR + hr) * HD;
    #pragma unroll
    for (int i = 0; i < DPL; i++) po[pbase + d0 + i] = oacc[i];
    if (lane == 0)
    {
        long mi = (((long)b * num_splits + split) * HR + hr) * 2;
        pl[mi + 0] = m_i;
        pl[mi + 1] = l_i;
    }
}

// Smem-tiled GQA decode (q_len=1, per-(token,head) scales): one CTA per
// (batch, kv_head, split). The K/V tile is loaded ONCE into shared memory and
// shared by all G = nq/nkv query-head warps -- the warp-per-head-row kernel
// above re-reads the same KV bytes G times through L2 (G=8 on Gemma-4 full
// layers), which caps it at ~155 GB/s effective. Same numerics (fp32 online
// softmax, exp2, per-lane DPL dims) and the same po/pl partial layout, so
// int8_merge_cuda is unchanged. Graph-safe: device-side kv_len, fixed buffers.
template <int HD, int G>
__global__ void __launch_bounds__(G * 32)
int8_attn_gqa_kernel
(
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
    int depth,
    int num_qo_heads,
    int num_kv_heads,
    int num_splits,
    int batch_size,
    float scale_log2e
)
{
    constexpr int DPL = HD / 32;
    constexpr int T = 8192 / HD;                  // keys per tile (8KB K + 8KB V per buffer)
    __shared__ int8_t sk[2][T * HD];
    __shared__ int8_t sv[2][T * HD];
    __shared__ half ssk[2][T];
    __shared__ half ssv[2][T];

    const int tid = threadIdx.x;
    const int w = tid >> 5;                       // query head within the group
    const int lane = tid & 31;
    const int d0 = lane * DPL;
    const int b = blockIdx.x / (num_kv_heads * num_splits);
    const int rem = blockIdx.x % (num_kv_heads * num_splits);
    const int kvh = rem / num_splits;
    const int split = rem % num_splits;
    const int h = kvh * G + w;
    const int br = row_map ? row_map[b] : b;
    const int kv_len = kv_len_dev[b];
    const int chunk = (kv_len + num_splits - 1) / num_splits;
    const int kv_begin = split * chunk;
    int kv_end = kv_begin + chunk;
    if (kv_end > kv_len) kv_end = kv_len;

    float qf[DPL];
    {
        const half* qp = q + ((long)b * num_qo_heads + h) * HD + d0;
        #pragma unroll
        for (int i = 0; i < DPL; i++) qf[i] = __half2float(qp[i]) * scale_log2e;
    }
    float oacc[DPL];
    #pragma unroll
    for (int i = 0; i < DPL; i++) oacc[i] = 0.0f;
    float m_i = -1e30f, l_i = 0.0f;

    const long rowoff = page_table ? 0 : (long)br * depth;
    const int8_t* kbase = k_i8 + rowoff * num_kv_heads * HD + (long)kvh * HD;
    const int8_t* vbase = v_i8 + rowoff * num_kv_heads * HD + (long)kvh * HD;
    const half* skbase = k_scale + rowoff * num_kv_heads + kvh;
    const half* svbase = v_scale + rowoff * num_kv_heads + kvh;
    const long sstride = num_kv_heads;

    int buf = 0;
    for (int t0 = kv_begin; t0 < kv_end; t0 += T, buf ^= 1)
    {
        const int nu = min(T, kv_end - t0);
        // Cooperative tile load: K/V rows for nu keys, zero-fill the rest so
        // smem reads stay in bounds (masked out of the softmax below).
        for (int off = tid * 16; off < T * HD; off += blockDim.x * 16)
        {
            int key = off / HD;
            int4 zk = make_int4(0, 0, 0, 0);
            if (key < nu)
            {
                const long ko = kv_paged_key(page_table, pt_stride, b, t0 + key, 0);  // base pointers already carry rowoff
                zk = *((const int4*)(kbase + ko * num_kv_heads * HD + (off % HD)));
                *((int4*)&sk[buf][off]) = zk;
                zk = *((const int4*)(vbase + ko * num_kv_heads * HD + (off % HD)));
                *((int4*)&sv[buf][off]) = zk;
            }
            else
            {
                *((int4*)&sk[buf][off]) = make_int4(0, 0, 0, 0);
                *((int4*)&sv[buf][off]) = make_int4(0, 0, 0, 0);
            }
        }
        for (int i = tid; i < T; i += blockDim.x)
        {
            const long ko = kv_paged_key(page_table, pt_stride, b, t0 + i, 0);  // base pointers already carry rowoff
            ssk[buf][i] = i < nu ? skbase[ko * sstride] : __float2half(0.0f);
            ssv[buf][i] = i < nu ? svbase[ko * sstride] : __float2half(0.0f);
        }
        __syncthreads();

        for (int u = 0; u < nu; u++)
        {
            int8_t kr[DPL], vr[DPL];
            int8_load_dims<DPL>(kr, &sk[buf][u * HD + d0]);
            int8_load_dims<DPL>(vr, &sv[buf][u * HD + d0]);
            float skf = __half2float(ssk[buf][u]);
            float svf = __half2float(ssv[buf][u]);
            float s = 0.0f;
            #pragma unroll
            for (int i = 0; i < DPL; i++)
                s = fmaf(qf[i], (float)kr[i] * skf, s);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                s += __shfl_xor_sync(0xffffffffu, s, off);
            float mnew = fmaxf(m_i, s);
            float alpha = exp2f(m_i - mnew);
            float p = exp2f(s - mnew);
            l_i = l_i * alpha + p;
            #pragma unroll
            for (int i = 0; i < DPL; i++)
                oacc[i] = oacc[i] * alpha + p * ((float)vr[i] * svf);
            m_i = mnew;
        }
        // The next tile loads into buf^1, whose previous compute finished
        // before this tile's post-load barrier (double-buffer contract).
        __syncthreads();
    }

    const int HR = num_qo_heads;
    long pbase = (((long)b * num_splits + split) * HR + h) * HD;
    #pragma unroll
    for (int i = 0; i < DPL; i++) po[pbase + d0 + i] = oacc[i];
    if (lane == 0)
    {
        long mi = (((long)b * num_splits + split) * HR + h) * 2;
        pl[mi + 0] = m_i;
        pl[mi + 1] = l_i;
    }
}

void int8_attn_fast_cuda
(
    const half* q,
    const int8_t* k_i8,
    const int8_t* v_i8,
    const half* k_scale,
    const half* v_scale,
    half* o,
    float* po,
    float* pl,
    const int* kv_len_dev,
    const int* row_map,
    const int* page_table,
    int pt_stride,
    int depth,
    int batch_size,
    int q_len,
    int num_qo_heads,
    int num_kv_heads,
    int num_splits,
    float sm_scale,
    int head_dim,
    int group_size,
    cudaStream_t stream
)
{
    if (num_splits > 2048) return;
    float scale_log2e = sm_scale * 1.4426950408889634f;
    int HR = num_qo_heads * q_len;
    int total = HR * num_splits * batch_size;
    dim3 grid((total + WARPS_PER_CTA - 1) / WARPS_PER_CTA, 1, 1);

    // GQA smem-tiled decode: q_len=1, per-(token,head) scales (group_size 0),
    // whole query groups per kv head, G in {1,2,4,8}. Loads KV once per CTA
    // instead of G times through L2. Other geometries keep the warp kernel.
    if (q_len == 1 && group_size == 0 && num_kv_heads > 0
            && num_qo_heads % num_kv_heads == 0)
    {
        int G = num_qo_heads / num_kv_heads;
        int ggrid = num_kv_heads * num_splits * batch_size;
        bool served = true;
        #define GQA_LAUNCH(HDV, GV) \
            int8_attn_gqa_kernel<HDV, GV><<<ggrid, GV * 32, 0, stream>>> \
                (q, k_i8, v_i8, k_scale, v_scale, po, pl, kv_len_dev, row_map, \
                 page_table, pt_stride, \
                 depth, num_qo_heads, num_kv_heads, num_splits, batch_size, scale_log2e)
        if (head_dim == 512)
        {
            if (G == 8) GQA_LAUNCH(512, 8);
            else if (G == 4) GQA_LAUNCH(512, 4);
            else if (G == 2) GQA_LAUNCH(512, 2);
            else if (G == 1) GQA_LAUNCH(512, 1);
            else served = false;
        }
        else if (head_dim == 256)
        {
            if (G == 8) GQA_LAUNCH(256, 8);
            else if (G == 4) GQA_LAUNCH(256, 4);
            else if (G == 2) GQA_LAUNCH(256, 2);
            else if (G == 1) GQA_LAUNCH(256, 1);
            else served = false;
        }
        else if (head_dim == 128)
        {
            if (G == 8) GQA_LAUNCH(128, 8);
            else if (G == 4) GQA_LAUNCH(128, 4);
            else if (G == 2) GQA_LAUNCH(128, 2);
            else if (G == 1) GQA_LAUNCH(128, 1);
            else served = false;
        }
        else served = false;
        #undef GQA_LAUNCH
        if (served)
        {
            int8_merge_cuda(po, pl, o, HR, batch_size, num_splits, head_dim, stream);
            return;
        }
    }

    if (head_dim == 512)
    {
        int8_attn_fast_kernel<512><<<grid, 128, 0, stream>>>
            (q, k_i8, v_i8, k_scale, v_scale, po, pl, kv_len_dev, row_map,
             page_table, pt_stride,
             depth, q_len, num_qo_heads, num_kv_heads, num_splits, batch_size,
             scale_log2e, group_size);
        int8_merge_cuda(po, pl, o, HR, batch_size, num_splits, 512, stream);
    }
    else if (head_dim == 256)
    {
        int8_attn_fast_kernel<256><<<grid, 128, 0, stream>>>
            (q, k_i8, v_i8, k_scale, v_scale, po, pl, kv_len_dev, row_map,
             page_table, pt_stride,
             depth, q_len, num_qo_heads, num_kv_heads, num_splits, batch_size,
             scale_log2e, group_size);
        int8_merge_cuda(po, pl, o, HR, batch_size, num_splits, 256, stream);
    }
    else if (head_dim == 128)
    {
        int8_attn_fast_kernel<128><<<grid, 128, 0, stream>>>
            (q, k_i8, v_i8, k_scale, v_scale, po, pl, kv_len_dev, row_map,
             page_table, pt_stride,
             depth, q_len, num_qo_heads, num_kv_heads, num_splits, batch_size,
             scale_log2e, group_size);
        int8_merge_cuda(po, pl, o, HR, batch_size, num_splits, 128, stream);
    }
    else if (head_dim == 64)
    {
        int8_attn_fast_kernel<64><<<grid, 128, 0, stream>>>
            (q, k_i8, v_i8, k_scale, v_scale, po, pl, kv_len_dev, row_map,
             page_table, pt_stride,
             depth, q_len, num_qo_heads, num_kv_heads, num_splits, batch_size,
             scale_log2e, group_size);
        int8_merge_cuda(po, pl, o, HR, batch_size, num_splits, 64, stream);
    }
}
