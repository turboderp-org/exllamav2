#include "kvq.cuh"
#include "int8_decode.cuh"
#include "kv_paged.cuh"
#include <cstdio>

// Generic quantized KV: independent per-side precision (fp16 / int8 / q6 / int4).
// See kvq.cuh for the storage layout. The bits=8 path is byte-identical to the
// legacy INT8-primary kernels; the Python dispatcher keeps using those for the
// symmetric int8/int8 case so the verified fast path (incl. the HMMA/FA2 verify
// kernels) is untouched. Everything else -- q6, int4, mixed K/V precision and
// quantized sliding-window rings -- is served here.
//
// Numerics match the legacy scheme exactly: symmetric per-group max-abs scale,
// rounded to fp16 BEFORE quantizing so the write and every read agree, rintf
// rounding, clamp to +-QMAX, fp32 accumulate, exp2 online softmax, split-KV
// partials merged by int8_merge_cuda.

// ---------------------------------------------------------------- value types

template <int BITS> struct KVQVal { using type = int8_t; };
template <> struct KVQVal<16> { using type = half; };

template <int BITS>
__device__ __forceinline__ float kvq_v2f(typename KVQVal<BITS>::type v)
{
    if constexpr (BITS == 16) return __half2float(v);
    else return (float)(int)v;
}

// Per-lane dim load: DPL = HD/32 contiguous dims starting at d0 = lane*DPL.
// `src` is the head stripe base (byte 0 of dim 0). Quantized values land in
// int8_t (all ranges fit: +-7 / +-31 / +-127) so register pressure matches the
// legacy INT8 kernel; fp16 lands in half.
template <int BITS, int DPL>
__device__ __forceinline__ void kvq_load_dims(typename KVQVal<BITS>::type* dst, const void* src, int d0)
{
    if constexpr (BITS == 16)
    {
        const half* p = (const half*) src + d0;
        #pragma unroll
        for (int i = 0; i < DPL; i += 4)
        {
            if constexpr (DPL >= 4) *(int2*)(dst + i) = *(const int2*)(p + i);
            else *(int*)(dst + i) = *(const int*)(p + i);
        }
    }
    else if constexpr (BITS == 8)
    {
        int8_load_dims<DPL>(dst, (const int8_t*) src + d0);
    }
    else if constexpr (BITS == 4)
    {
        constexpr int NB = DPL / 2;
        const uint8_t* p = (const uint8_t*) src + (d0 >> 1);
        uint8_t b[NB];
        if constexpr (NB == 8) *(int2*) b = *(const int2*) p;
        else if constexpr (NB == 4) *(int*) b = *(const int*) p;
        else if constexpr (NB == 2) *(short*) b = *(const short*) p;
        else b[0] = p[0];
        #pragma unroll
        for (int i = 0; i < DPL; i++)
        {
            const uint32_t byte = b[i >> 1];
            const int nib = (i & 1) ? (int)(byte >> 4) : (int)(byte & 15u);
            dst[i] = (int8_t)((nib << 28) >> 28);
        }
    }
    else // 6-bit: four signed values per 3 bytes (mtp_q6 convention)
    {
        constexpr int GPL = (DPL + 3) / 4;
        const int g0 = d0 >> 2;
        const uint8_t* p = (const uint8_t*) src + (long) g0 * 3;
        #pragma unroll
        for (int g = 0; g < GPL; g++)
        {
            const uint32_t b0 = p[g * 3 + 0];
            const uint32_t b1 = p[g * 3 + 1];
            const uint32_t b2 = p[g * 3 + 2];
            int w[4];
            w[0] = (int)((b0 & 63u) << 26) >> 26;
            w[1] = (int)(((b0 >> 6) | ((b1 & 15u) << 2)) << 26) >> 26;
            w[2] = (int)(((b1 >> 4) | ((b2 & 3u) << 4)) << 26) >> 26;
            w[3] = (int)(((b2 >> 2) & 63u) << 26) >> 26;
            #pragma unroll
            for (int j = 0; j < 4; j++)
            {
                const int idx = (g0 + g) * 4 + j - d0;
                if (idx >= 0 && idx < DPL) dst[idx] = (int8_t) w[j];
            }
        }
    }
}

// Single-element read (dequant path). `base` is the head stripe base.
template <int BITS>
__device__ __forceinline__ float kvq_read_elem(const void* base, int d, const half* scale, int ng, int gs)
{
    if constexpr (BITS == 16)
    {
        return __half2float(((const half*) base)[d]);
    }
    else
    {
        const float s = __half2float(scale[(ng > 1) ? d / gs : 0]);
        if constexpr (BITS == 8)
        {
            return (float)((const int8_t*) base)[d] * s;
        }
        else if constexpr (BITS == 4)
        {
            const uint32_t byte = ((const uint8_t*) base)[d >> 1];
            const int nib = (d & 1) ? (int)(byte >> 4) : (int)(byte & 15u);
            return (float)((nib << 28) >> 28) * s;
        }
        else
        {
            const uint8_t* p = (const uint8_t*) base + (d >> 2) * 3;
            const uint32_t b0 = p[0], b1 = p[1], b2 = p[2];
            int w;
            switch (d & 3)
            {
                case 0: w = (int)((b0 & 63u) << 26) >> 26; break;
                case 1: w = (int)(((b0 >> 6) | ((b1 & 15u) << 2)) << 26) >> 26; break;
                case 2: w = (int)(((b1 >> 4) | ((b2 & 3u) << 4)) << 26) >> 26; break;
                default: w = (int)(((b2 >> 2) & 63u) << 26) >> 26; break;
            }
            return (float) w * s;
        }
    }
}

// ------------------------------------------------------------- quantize side

// One block per (token, kv_head); `smax` is a blockDim-independent shared scratch
// of >= ng ints. BITS 16 is a straight fp16 copy (no scale tensor).
template <int BITS>
__device__ __forceinline__ void kvq_quant_side
(
    const half* src,
    void* dst,
    half* scale,
    int head_dim,
    int group_size,
    int* smax,
    int tid,
    int nthr
)
{
    if constexpr (BITS == 16)
    {
        half* d = (half*) dst;
        for (int i = tid; i < head_dim; i += nthr) d[i] = src[i];
        return;
    }
    else
    {
        constexpr int QMAX = (BITS == 8) ? 127 : ((BITS == 6) ? 31 : 7);
        const int ng = (group_size > 0 && group_size < head_dim) ? head_dim / group_size : 1;
        const int gs = (ng > 1) ? group_size : head_dim;

        for (int g = tid; g < ng; g += nthr) smax[g] = 0;
        __syncthreads();
        for (int i = tid; i < head_dim; i += nthr)
        {
            const int g = (ng > 1) ? i / gs : 0;
            atomicMax(&smax[g], __float_as_int(fabsf(__half2float(src[i]))));
        }
        __syncthreads();
        // Round the scale to fp16 FIRST so quantization and every read agree.
        for (int g = tid; g < ng; g += nthr)
            scale[g] = __float2half(__int_as_float(smax[g]) / (float) QMAX);
        __syncthreads();

        if constexpr (BITS == 8)
        {
            int8_t* d = (int8_t*) dst;
            for (int i = tid; i < head_dim; i += nthr)
            {
                const int g = (ng > 1) ? i / gs : 0;
                float s = __half2float(scale[g]); if (s == 0.0f) s = 1e-8f;
                const int q = (int) rintf(__half2float(src[i]) / s);
                d[i] = (int8_t) max(-QMAX, min(QMAX, q));
            }
        }
        else if constexpr (BITS == 4)
        {
            // One thread per BYTE (two dims) -- no cross-thread byte sharing.
            uint8_t* d = (uint8_t*) dst;
            for (int j = tid; j < head_dim / 2; j += nthr)
            {
                const int i0 = 2 * j, i1 = 2 * j + 1;
                const int g0 = (ng > 1) ? i0 / gs : 0;
                const int g1 = (ng > 1) ? i1 / gs : 0;
                float s0 = __half2float(scale[g0]); if (s0 == 0.0f) s0 = 1e-8f;
                float s1 = __half2float(scale[g1]); if (s1 == 0.0f) s1 = 1e-8f;
                const int q0 = max(-QMAX, min(QMAX, (int) rintf(__half2float(src[i0]) / s0)));
                const int q1 = max(-QMAX, min(QMAX, (int) rintf(__half2float(src[i1]) / s1)));
                d[j] = (uint8_t)((q0 & 15) | ((q1 & 15) << 4));
            }
        }
        else
        {
            // One thread per 3-byte group (four dims).
            uint8_t* d = (uint8_t*) dst;
            for (int j = tid; j < head_dim / 4; j += nthr)
            {
                int w[4];
                #pragma unroll
                for (int t = 0; t < 4; t++)
                {
                    const int i = 4 * j + t;
                    const int g = (ng > 1) ? i / gs : 0;
                    float s = __half2float(scale[g]); if (s == 0.0f) s = 1e-8f;
                    w[t] = max(-QMAX, min(QMAX, (int) rintf(__half2float(src[i]) / s)));
                }
                const uint32_t u0 = (uint32_t)(w[0] & 63);
                const uint32_t u1 = (uint32_t)(w[1] & 63);
                const uint32_t u2 = (uint32_t)(w[2] & 63);
                const uint32_t u3 = (uint32_t)(w[3] & 63);
                d[3 * j + 0] = (uint8_t)(u0 | ((u1 & 3u) << 6));
                d[3 * j + 1] = (uint8_t)((u1 >> 2) | ((u2 & 15u) << 4));
                d[3 * j + 2] = (uint8_t)((u2 >> 4) | (u3 << 2));
            }
        }
        __syncthreads();
    }
}

// ------------------------------------------------------- write: new rows

template <int KB, int VB>
__global__ void kvq_quant_new_kernel
(
    const half* __restrict__ src_k,
    const half* __restrict__ src_v,
    void* __restrict__ kq,
    void* __restrict__ vq,
    half* __restrict__ k_scale,
    half* __restrict__ v_scale,
    const int32_t* __restrict__ pos,
    const int32_t* __restrict__ row_map,
    const int32_t* __restrict__ page_table,
    int pt_stride,
    int batch_size,
    int q_len,
    int kv_heads,
    int head_dim,
    int dst_depth,
    int k_group,
    int v_group
)
{
    const int idx = blockIdx.x;
    const int head = idx % kv_heads;
    const int row = idx / kv_heads;
    const int b = row / q_len;
    const int t = row - b * q_len;

    const int p = pos[b];
    if (p < 0) return;
    const int cache_b = row_map ? row_map[b] : b;
    const int dst_row = p + t;
    if (dst_row >= dst_depth) return;

    const long soff = (((long) b * q_len + t) * kv_heads + head) * head_dim;
    const long ko = kv_paged_key(page_table, pt_stride, b, dst_row, (long) cache_b * dst_depth);
    const long dbase = ko * kv_heads + head;
    const long koff = dbase * (head_dim * KB / 8);
    const long voff = dbase * (head_dim * VB / 8);
    const long ksoff = dbase * ((k_group > 0 && k_group < head_dim) ? head_dim / k_group : 1);
    const long vsoff = dbase * ((v_group > 0 && v_group < head_dim) ? head_dim / v_group : 1);

    __shared__ int gk[512], gv[512];
    kvq_quant_side<KB>(src_k + soff, (uint8_t*) kq + koff,
                       k_scale ? k_scale + ksoff : nullptr,
                       head_dim, k_group, gk, threadIdx.x, blockDim.x);
    kvq_quant_side<VB>(src_v + soff, (uint8_t*) vq + voff,
                       v_scale ? v_scale + vsoff : nullptr,
                       head_dim, v_group, gv, threadIdx.x, blockDim.x);
}

// ------------------------------------------------------- write: contiguous chunk

template <int KB, int VB>
__global__ void kvq_quant_chunk_kernel
(
    const half* __restrict__ src_k,
    const half* __restrict__ src_v,
    void* __restrict__ kq,
    void* __restrict__ vq,
    half* __restrict__ k_scale,
    half* __restrict__ v_scale,
    int dst_row,
    int n,
    int kv_heads,
    int head_dim,
    int dst_depth,
    int k_group,
    int v_group
)
{
    const int idx = blockIdx.x;
    const int head = idx % kv_heads;
    const int t = idx / kv_heads;
    if (t >= n) return;

    const long soff = ((long) t * kv_heads + head) * head_dim;
    const long dbase = (((long) dst_row + t) * kv_heads + head);
    const long koff = dbase * (head_dim * KB / 8);
    const long voff = dbase * (head_dim * VB / 8);
    const long ksoff = dbase * ((k_group > 0 && k_group < head_dim) ? head_dim / k_group : 1);
    const long vsoff = dbase * ((v_group > 0 && v_group < head_dim) ? head_dim / v_group : 1);

    __shared__ int gk[512], gv[512];
    kvq_quant_side<KB>(src_k + soff, (uint8_t*) kq + koff,
                       k_scale ? k_scale + ksoff : nullptr,
                       head_dim, k_group, gk, threadIdx.x, blockDim.x);
    kvq_quant_side<VB>(src_v + soff, (uint8_t*) vq + voff,
                       v_scale ? v_scale + vsoff : nullptr,
                       head_dim, v_group, gv, threadIdx.x, blockDim.x);
}

// ------------------------------------------------------------- dequantize

template <int KB, int VB>
__global__ void kvq_dequant_kernel
(
    const void* __restrict__ kq,
    const void* __restrict__ vq,
    const half* __restrict__ k_scale,
    const half* __restrict__ v_scale,
    half* __restrict__ dst_k,
    half* __restrict__ dst_v,
    const int32_t* __restrict__ page_table,
    int pt_stride,
    int start,
    int n,
    int kv_heads,
    int head_dim,
    int k_group,
    int v_group
)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = n * kv_heads * head_dim;
    if (idx >= total) return;
    const int row_elems = kv_heads * head_dim;
    const int t = idx / row_elems;
    const int rem = idx - t * row_elems;
    const int head = rem / head_dim;
    const int d = rem - head * head_dim;

    const long ko = kv_paged_key(page_table, pt_stride, 0, start + t, 0);
    const long dbase = ko * kv_heads + head;
    const int kng = (k_group > 0 && k_group < head_dim) ? head_dim / k_group : 1;
    const int vng = (v_group > 0 && v_group < head_dim) ? head_dim / v_group : 1;
    const int kgs = (kng > 1) ? k_group : head_dim;
    const int vgs = (vng > 1) ? v_group : head_dim;

    dst_k[idx] = __float2half(kvq_read_elem<KB>((const uint8_t*) kq + dbase * (head_dim * KB / 8),
                                                d, k_scale ? k_scale + dbase * kng : nullptr, kng, kgs));
    dst_v[idx] = __float2half(kvq_read_elem<VB>((const uint8_t*) vq + dbase * (head_dim * VB / 8),
                                                d, v_scale ? v_scale + dbase * vng : nullptr, vng, vgs));
}

// ------------------------------------------------------------- attention

// Same work decomposition as int8_attn_fast_kernel: 4 independent warps per
// 128-thread CTA, one (head-row, split, batch) item per warp, U=1 (measured best
// on sm86), online softmax in fp32, unnormalized partials merged by int8_merge.
// `window` > 0 clamps each row to its last `window` keys (SWA ring).
#define KVQ_WARPS_PER_CTA 4

template <int HD, int KB, int VB>
__global__ void __launch_bounds__(128, 8)
kvq_attn_kernel
(
    const half* __restrict__ q,
    const void* __restrict__ kq,
    const void* __restrict__ vq,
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
    int k_group,
    int v_group,
    int window
)
{
    constexpr int DPL = HD / 32;
    const int HR = num_qo_heads * q_len;
    const int wid = blockIdx.x * KVQ_WARPS_PER_CTA + (threadIdx.x >> 5);
    const int total = HR * num_splits * batch_size;
    if (wid >= total) return;
    const int hr = wid % HR;
    const int sb = wid / HR;
    const int split = sb % num_splits;
    const int b = sb / num_splits;
    const int h = hr % num_qo_heads;
    const int r = hr / num_qo_heads;
    const int br = row_map ? row_map[b] : b;
    // Verify: row r's causal frontier is kv_len - q_len + r + 1 (kv_len_dev holds
    // the frontier AFTER all q_len rows were written). Decode (q_len=1): kv_len.
    int kv_len = kv_len_dev[b] - q_len + r + 1;
    // DIAGNOSTIC (2026-12-06): a kv_len beyond the buffer depth is impossible in
    // valid state -- it means kv_len_dev was corrupted, and the unclamped loop
    // below would run ~forever (GPU pegged 100%). Print and clamp.
    if (kv_len > depth || kv_len < 0)
    {
        if (threadIdx.x == 0)
            printf("[kvq-badlen] b %d r %d q_len %d kv_len_dev %d depth %d\n",
                   b, r, q_len, kv_len_dev[b], depth);
        kv_len = kv_len > depth ? depth : 0;
    }
    const int lane = threadIdx.x & 31;
    const int d0 = lane * DPL;
    const int kvh = h / (num_qo_heads / num_kv_heads);

    const int kng = (k_group > 0 && k_group < HD) ? HD / k_group : 1;
    const int vng = (v_group > 0 && v_group < HD) ? HD / v_group : 1;
    const int kgs = (kng > 1) ? k_group : HD;
    const int vgs = (vng > 1) ? v_group : HD;
    const int kgidx = (kng > 1) ? d0 / kgs : 0;
    const int vgidx = (vng > 1) ? d0 / vgs : 0;

    // Sliding window: only the last `window` keys of the row's frontier.
    const int lo = (window > 0 && kv_len > window) ? kv_len - window : 0;
    const int span = kv_len - lo;
    const int chunk = (span + num_splits - 1) / num_splits;
    int kv_begin = lo + split * chunk;
    int kv_end = kv_begin + chunk;
    if (kv_end > kv_len) kv_end = kv_len;

    float qf[DPL];
    {
        const half* qp = q + (((long) b * q_len + r) * num_qo_heads + h) * HD + d0;
        #pragma unroll
        for (int i = 0; i < DPL; i++) qf[i] = __half2float(qp[i]) * scale_log2e;
    }

    float oacc[DPL];
    #pragma unroll
    for (int i = 0; i < DPL; i++) oacc[i] = 0.0f;
    float m_i = -1e30f, l_i = 0.0f;

    const long rowoff = page_table ? 0 : (long) br * depth;
    const long krow = rowoff * num_kv_heads + kvh;
    const long vrow = krow;
    const uint8_t* kbase = (const uint8_t*) kq + krow * (HD * KB / 8);
    const uint8_t* vbase = (const uint8_t*) vq + vrow * (HD * VB / 8);
    const long kstride = (long) num_kv_heads * (HD * KB / 8);
    const long vstride = (long) num_kv_heads * (HD * VB / 8);
    const half* skbase = k_scale ? k_scale + (rowoff * num_kv_heads + kvh) * kng + kgidx : nullptr;
    const half* svbase = v_scale ? v_scale + (rowoff * num_kv_heads + kvh) * vng + vgidx : nullptr;
    const long skstride = (long) num_kv_heads * kng;
    const long svstride = (long) num_kv_heads * vng;

    for (int key = kv_begin; key < kv_end; key++)
    {
        typename KVQVal<KB>::type kr[DPL];
        typename KVQVal<VB>::type vr[DPL];
        const long ko = kv_paged_key(page_table, pt_stride, b, key, 0);  // base pointers already carry rowoff
        kvq_load_dims<KB, DPL>(kr, kbase + ko * kstride, d0);
        kvq_load_dims<VB, DPL>(vr, vbase + ko * vstride, d0);
        float sk = 1.0f, sv = 1.0f;
        if constexpr (KB != 16) sk = __half2float(skbase[ko * skstride]);
        if constexpr (VB != 16) sv = __half2float(svbase[ko * svstride]);

        float s = 0.0f;
        #pragma unroll
        for (int i = 0; i < DPL; i++)
            s = fmaf(qf[i], kvq_v2f<KB>(kr[i]) * sk, s);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            s += __shfl_xor_sync(0xffffffffu, s, off);

        const float mnew = fmaxf(m_i, s);
        const float alpha = exp2f(m_i - mnew);
        const float p = exp2f(s - mnew);
        l_i = l_i * alpha + p;
        #pragma unroll
        for (int i = 0; i < DPL; i++)
            oacc[i] = oacc[i] * alpha + p * (kvq_v2f<VB>(vr[i]) * sv);
        m_i = mnew;
    }

    const long pbase = (((long) b * num_splits + split) * HR + hr) * HD;
    #pragma unroll
    for (int i = 0; i < DPL; i++) po[pbase + d0 + i] = oacc[i];
    if (lane == 0)
    {
        const long mi = (((long) b * num_splits + split) * HR + hr) * 2;
        pl[mi + 0] = m_i;
        pl[mi + 1] = l_i;
    }
}

// Smem-tiled GQA decode for symmetric quantized KV (int4/q6/int8, q_len=1):
// one CTA per (batch, kv_head, split); the packed K/V tile is loaded ONCE and
// shared by all G = nq/nkv query-head warps. The warp-per-head-row kernel above
// re-reads the same KV bytes G times through L2 (G=8 on Gemma-4 full layers),
// capping effective bandwidth at ~155 GB/s. Same numerics (per-group fp16
// scales, fp32 exp2 online softmax) and po/pl layout -> int8_merge unchanged.
// `window` > 0 serves the SWA ring. Graph-safe: device-side kv_len, fixed bufs.
template <int HD, int BITS, int G>
__global__ void __launch_bounds__(G * 32)
kvq_attn_gqa_kernel
(
    const half* __restrict__ q,
    const void* __restrict__ kq,
    const void* __restrict__ vq,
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
    float scale_log2e,
    int group,
    int window
)
{
    constexpr int DPL = HD / 32;
    constexpr int RB = HD * BITS / 8;             // packed bytes per key row
    constexpr int T = 16384 / (2 * RB);           // keys per tile (<=16KB K+V)
    constexpr int NGMAX = HD / 32;                // max groups (group_size >= 32)
    __shared__ uint8_t sk[2][T * RB];
    __shared__ uint8_t sv[2][T * RB];
    __shared__ half ssk[2][T * NGMAX];
    __shared__ half ssv[2][T * NGMAX];

    const int tid = threadIdx.x;
    const int w = tid >> 5;
    const int lane = tid & 31;
    const int d0 = lane * DPL;
    const int b = blockIdx.x / (num_kv_heads * num_splits);
    const int rem = blockIdx.x % (num_kv_heads * num_splits);
    const int kvh = rem / num_splits;
    const int split = rem % num_splits;
    const int h = kvh * G + w;
    const int br = row_map ? row_map[b] : b;
    int kv_len = kv_len_dev[b];
    if (kv_len > depth || kv_len < 0)
    {
        if (tid == 0)
            printf("[kvq-gqa-badlen] b %d kv_len_dev %d depth %d\n", b, kv_len_dev[b], depth);
        kv_len = kv_len > depth ? depth : 0;
    }
    const int ng = (group > 0 && group < HD) ? HD / group : 1;
    const int gs = (ng > 1) ? group : HD;
    const int gidx = (ng > 1) ? d0 / gs : 0;

    const int lo = (window > 0 && kv_len > window) ? kv_len - window : 0;
    const int span = kv_len - lo;
    const int chunk = (span + num_splits - 1) / num_splits;
    const int kv_begin = lo + split * chunk;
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
    const long row = rowoff * num_kv_heads + kvh;
    const uint8_t* kbase = (const uint8_t*)kq + row * RB;
    const uint8_t* vbase = (const uint8_t*)vq + row * RB;
    const long stride = (long)num_kv_heads * RB;
    const half* skbase = k_scale ? k_scale + row * ng : nullptr;
    const half* svbase = v_scale ? v_scale + row * ng : nullptr;
    const long sstride = (long)num_kv_heads * ng;

    int buf = 0;
    for (int t0 = kv_begin; t0 < kv_end; t0 += T, buf ^= 1)
    {
        const int nu = min(T, kv_end - t0);
        for (int off = tid * 16; off < T * RB; off += blockDim.x * 16)
        {
            const int key = off / RB;
            if (key < nu)
            {
                const long ko = kv_paged_key(page_table, pt_stride, b, t0 + key, 0);  // base pointers already carry rowoff
                *((int4*)&sk[buf][off]) = *((const int4*)(kbase + ko * stride + (off % RB)));
                *((int4*)&sv[buf][off]) = *((const int4*)(vbase + ko * stride + (off % RB)));
            }
            else
            {
                *((int4*)&sk[buf][off]) = make_int4(0, 0, 0, 0);
                *((int4*)&sv[buf][off]) = make_int4(0, 0, 0, 0);
            }
        }
        for (int i = tid; i < T * ng; i += blockDim.x)
        {
            const int key = i / ng;
            const int g = i % ng;
            const long ko = kv_paged_key(page_table, pt_stride, b, t0 + key, 0);  // base pointers already carry rowoff
            ssk[buf][i] = (key < nu && skbase) ? skbase[ko * sstride + g] : __float2half(0.0f);
            ssv[buf][i] = (key < nu && svbase) ? svbase[ko * sstride + g] : __float2half(0.0f);
        }
        __syncthreads();

        for (int u = 0; u < nu; u++)
        {
            typename KVQVal<BITS>::type kr[DPL], vr[DPL];
            kvq_load_dims<BITS, DPL>(kr, &sk[buf][u * RB], d0);
            kvq_load_dims<BITS, DPL>(vr, &sv[buf][u * RB], d0);
            const float skf = __half2float(ssk[buf][u * ng + gidx]);
            const float svf = __half2float(ssv[buf][u * ng + gidx]);
            float s = 0.0f;
            #pragma unroll
            for (int i = 0; i < DPL; i++)
                s = fmaf(qf[i], kvq_v2f<BITS>(kr[i]) * skf, s);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                s += __shfl_xor_sync(0xffffffffu, s, off);
            const float mnew = fmaxf(m_i, s);
            const float alpha = exp2f(m_i - mnew);
            const float p = exp2f(s - mnew);
            l_i = l_i * alpha + p;
            #pragma unroll
            for (int i = 0; i < DPL; i++)
                oacc[i] = oacc[i] * alpha + p * (kvq_v2f<BITS>(vr[i]) * svf);
            m_i = mnew;
        }
        __syncthreads();
    }

    const int HR = num_qo_heads;
    const long pbase = (((long)b * num_splits + split) * HR + h) * HD;
    #pragma unroll
    for (int i = 0; i < DPL; i++) po[pbase + d0 + i] = oacc[i];
    if (lane == 0)
    {
        const long mi = (((long)b * num_splits + split) * HR + h) * 2;
        pl[mi + 0] = m_i;
        pl[mi + 1] = l_i;
    }
}

// ------------------------------------------------------------- dispatch

#define KVQ_BITS_CASES(CALL, A) \
    case 4 * 16 + 4:   CALL(A, 4, 4);   break; \
    case 4 * 16 + 6:   CALL(A, 4, 6);   break; \
    case 4 * 16 + 8:   CALL(A, 4, 8);   break; \
    case 4 * 16 + 16:  CALL(A, 4, 16);  break; \
    case 6 * 16 + 4:   CALL(A, 6, 4);   break; \
    case 6 * 16 + 6:   CALL(A, 6, 6);   break; \
    case 6 * 16 + 8:   CALL(A, 6, 8);   break; \
    case 6 * 16 + 16:  CALL(A, 6, 16);  break; \
    case 8 * 16 + 4:   CALL(A, 8, 4);   break; \
    case 8 * 16 + 6:   CALL(A, 8, 6);   break; \
    case 8 * 16 + 8:   CALL(A, 8, 8);   break; \
    case 8 * 16 + 16:  CALL(A, 8, 16);  break; \
    case 16 * 16 + 4:  CALL(A, 16, 4);  break; \
    case 16 * 16 + 6:  CALL(A, 16, 6);  break; \
    case 16 * 16 + 8:  CALL(A, 16, 8);  break; \
    case 16 * 16 + 16: CALL(A, 16, 16); break;

#define KVQ_QUANT_NEW_CALL(A, KB, VB) \
    kvq_quant_new_kernel<KB, VB><<<blocks, 256, 0, stream>>>( \
        src_k, src_v, kq, vq, k_scale, v_scale, pos, row_map, page_table, pt_stride, \
        batch_size, q_len, kv_heads, head_dim, dst_depth, k_group, v_group)

void kvq_quant_new_cuda
(
    cudaStream_t stream,
    const half* src_k,
    const half* src_v,
    void* kq,
    void* vq,
    half* k_scale,
    half* v_scale,
    const int32_t* pos,
    const int32_t* row_map,
    const int32_t* page_table,
    int pt_stride,
    int batch_size,
    int q_len,
    int kv_heads,
    int head_dim,
    int dst_depth,
    int k_bits,
    int v_bits,
    int k_group,
    int v_group
)
{
    const int blocks = batch_size * q_len * kv_heads;
    if (blocks <= 0) return;
    switch (k_bits * 16 + v_bits)
    {
        KVQ_BITS_CASES(KVQ_QUANT_NEW_CALL, 0)
        default: break;
    }
}

#define KVQ_QUANT_CHUNK_CALL(A, KB, VB) \
    kvq_quant_chunk_kernel<KB, VB><<<blocks, 256, 0, stream>>>( \
        src_k, src_v, kq, vq, k_scale, v_scale, \
        dst_row, n, kv_heads, head_dim, dst_depth, k_group, v_group)

void kvq_quant_chunk_cuda
(
    cudaStream_t stream,
    const half* src_k,
    const half* src_v,
    void* kq,
    void* vq,
    half* k_scale,
    half* v_scale,
    int dst_row,
    int n,
    int kv_heads,
    int head_dim,
    int dst_depth,
    int k_bits,
    int v_bits,
    int k_group,
    int v_group
)
{
    const int blocks = n * kv_heads;
    if (blocks <= 0) return;
    switch (k_bits * 16 + v_bits)
    {
        KVQ_BITS_CASES(KVQ_QUANT_CHUNK_CALL, 0)
        default: break;
    }
}

#define KVQ_DEQUANT_CALL(A, KB, VB) \
    kvq_dequant_kernel<KB, VB><<<blocks, threads, 0, stream>>>( \
        kq, vq, k_scale, v_scale, dst_k, dst_v, page_table, pt_stride, \
        start, n, kv_heads, head_dim, k_group, v_group)

void kvq_dequant_cuda
(
    cudaStream_t stream,
    const void* kq,
    const void* vq,
    const half* k_scale,
    const half* v_scale,
    half* dst_k,
    half* dst_v,
    const int32_t* page_table,
    int pt_stride,
    int start,
    int n,
    int kv_heads,
    int head_dim,
    int k_bits,
    int v_bits,
    int k_group,
    int v_group
)
{
    const int total = n * kv_heads * head_dim;
    if (total <= 0) return;
    const int threads = 256;
    const int blocks = (total + threads - 1) / threads;
    switch (k_bits * 16 + v_bits)
    {
        KVQ_BITS_CASES(KVQ_DEQUANT_CALL, 0)
        default: break;
    }
}

#define KVQ_ATTN_CALL(HD, KB, VB) \
    kvq_attn_kernel<HD, KB, VB><<<grid, 128, 0, stream>>>( \
        q, kq, vq, k_scale, v_scale, po, pl, kv_len_dev, row_map, page_table, pt_stride, \
        depth, q_len, num_qo_heads, num_kv_heads, num_splits, batch_size, \
        scale_log2e, k_group, v_group, window)

void kvq_attn_cuda
(
    const half* q,
    const void* kq,
    const void* vq,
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
    int k_bits,
    int v_bits,
    int k_group,
    int v_group,
    int window,
    cudaStream_t stream
)
{
    if (num_splits > 2048 || num_splits < 1) return;
    if (num_kv_heads <= 0 || num_qo_heads % num_kv_heads) return;
    const float scale_log2e = sm_scale * 1.4426950408889634f;
    const int HR = num_qo_heads * q_len;
    const int total = HR * num_splits * batch_size;
    const dim3 grid((total + KVQ_WARPS_PER_CTA - 1) / KVQ_WARPS_PER_CTA, 1, 1);
    const int bits = k_bits * 16 + v_bits;

    // GQA smem-tiled decode: symmetric int4/q6/int8, q_len=1, whole query
    // groups (G 2/4/8). Loads KV once per CTA instead of G times through L2.
    // Mixed precision / other G keep the warp kernel below.
    if (q_len == 1 && k_bits == v_bits && k_group == v_group
            && (k_group == 0 || k_group >= 32)
            && (k_bits == 4 || k_bits == 6 || k_bits == 8)
            && (head_dim == 512 || head_dim == 256 || head_dim == 128))
    {
        const int G = num_qo_heads / num_kv_heads;
        if (G == 2 || G == 4 || G == 8)
        {
            const int ggrid = num_kv_heads * num_splits * batch_size;
            #define KVQ_GQA_CALL(HDV, BV, GV) \
                kvq_attn_gqa_kernel<HDV, BV, GV><<<ggrid, GV * 32, 0, stream>>>( \
                    q, kq, vq, k_scale, v_scale, po, pl, kv_len_dev, row_map, \
                    page_table, pt_stride, \
                    depth, num_qo_heads, num_kv_heads, num_splits, batch_size, \
                    scale_log2e, k_group, window)
            #define KVQ_GQA_G(HDV, BV) \
                if (G == 8) KVQ_GQA_CALL(HDV, BV, 8); \
                else if (G == 4) KVQ_GQA_CALL(HDV, BV, 4); \
                else KVQ_GQA_CALL(HDV, BV, 2)
            if (head_dim == 512)
            {
                if (k_bits == 4) KVQ_GQA_G(512, 4);
                else if (k_bits == 6) KVQ_GQA_G(512, 6);
                else KVQ_GQA_G(512, 8);
            }
            else if (head_dim == 256)
            {
                if (k_bits == 4) KVQ_GQA_G(256, 4);
                else if (k_bits == 6) KVQ_GQA_G(256, 6);
                else KVQ_GQA_G(256, 8);
            }
            else
            {
                if (k_bits == 4) KVQ_GQA_G(128, 4);
                else if (k_bits == 6) KVQ_GQA_G(128, 6);
                else KVQ_GQA_G(128, 8);
            }
            #undef KVQ_GQA_G
            #undef KVQ_GQA_CALL
            int8_merge_cuda(po, pl, o, HR, batch_size, num_splits, head_dim, stream);
            return;
        }
    }

    if (head_dim == 512)
    {
        switch (bits) { KVQ_BITS_CASES(KVQ_ATTN_CALL, 512) default: return; }
        int8_merge_cuda(po, pl, o, HR, batch_size, num_splits, 512, stream);
    }
    else if (head_dim == 256)
    {
        switch (bits) { KVQ_BITS_CASES(KVQ_ATTN_CALL, 256) default: return; }
        int8_merge_cuda(po, pl, o, HR, batch_size, num_splits, 256, stream);
    }
    else if (head_dim == 128)
    {
        switch (bits) { KVQ_BITS_CASES(KVQ_ATTN_CALL, 128) default: return; }
        int8_merge_cuda(po, pl, o, HR, batch_size, num_splits, 128, stream);
    }
    else if (head_dim == 64)
    {
        switch (bits) { KVQ_BITS_CASES(KVQ_ATTN_CALL, 64) default: return; }
        int8_merge_cuda(po, pl, o, HR, batch_size, num_splits, 64, stream);
    }
}
