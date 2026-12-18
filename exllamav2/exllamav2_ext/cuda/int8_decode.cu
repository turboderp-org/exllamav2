#include "int8_decode.cuh"
#include <cstdio>
#include "kv_paged.cuh"

// One warp per CTA. Each lane owns HD/32 contiguous dims of one q-head; the warp
// cooperates on one key at a time (dot via shfl reduction), streaming its split's
// key range with online softmax. INT8 K/V dequantized in-register with per-(token,
// head) fp16 scales. No shared memory, no block syncs; 32-thread CTAs pack to full
// warp occupancy. Partials merged by int8_decode_merge_kernel.

template <int HD>
__global__ void __launch_bounds__(32, 32)
int8_decode_kernel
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
    float scale_log2e,
    int group_size
)
{
    constexpr int DPL = HD / 32;
    const int h = blockIdx.x;
    const int split = blockIdx.y;
    const int b = blockIdx.z;
    // Per-row kv_lens: scalar (1,) for single-row decode, (batch,) for batched rounds.
    const int kv_len = kv_len_dev[b];
    // Optional logical->physical row map (batched draft over a subset of shadow rows);
    // q/o/partials stay in logical batch order, K/V/scales read the physical row.
    const int br = row_map ? row_map[b] : b;
    const int lane = threadIdx.x;
    const int d0 = lane * DPL;
    const int kvh = h / (num_qo_heads / num_kv_heads);
    // Per-group KV scales (group along head_dim): ng groups per (token,kv-head).
    // group_size==0 -> ng=1, the legacy per-(token,head) scheme (target/Gemma).
    // DPL <= group_size keeps each lane's dims inside one group -> one scale/lane.
    const int ng = group_size > 0 ? HD / group_size : 1;
    const int gidx = group_size > 0 ? d0 / group_size : 0;

    const int chunk = (kv_len + num_splits - 1) / num_splits;
    const int kv_begin = split * chunk;
    int kv_end = kv_begin + chunk;
    if (kv_end > kv_len) kv_end = kv_len;

    // Q dims for this lane, pre-scaled for exp2f softmax.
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
    const int8_t* kbase = k_i8 + rowoff * num_kv_heads * HD + (long)kvh * HD + d0;
    const int8_t* vbase = v_i8 + rowoff * num_kv_heads * HD + (long)kvh * HD + d0;
    const half* skbase = k_scale + (rowoff * num_kv_heads + kvh) * ng + gidx;
    const half* svbase = v_scale + (rowoff * num_kv_heads + kvh) * ng + gidx;
    const long sstride = (long)num_kv_heads * ng;

    int8_t kr[DPL], vr[DPL];
    float sk = 0.0f, sv = 0.0f;
    auto load_key = [&](int key)
    {
        const long ko = kv_paged_key(page_table, pt_stride, b, key, 0);  // base pointers already carry rowoff; ko is the within-base key offset
        const int8_t* kp = kbase + ko * num_kv_heads * HD;
        const int8_t* vp = vbase + ko * num_kv_heads * HD;
        int8_load_dims<DPL>(kr, kp);
        int8_load_dims<DPL>(vr, vp);
        sk = __half2float(skbase[ko * sstride]);
        sv = __half2float(svbase[ko * sstride]);
    };

    if (kv_begin < kv_end) load_key(kv_begin);
    for (int key = kv_begin; key < kv_end; key++)
    {
        // prefetch next key's bytes while computing this one
        int8_t kr2[DPL], vr2[DPL];
        float sk2 = 0.0f, sv2 = 0.0f;
        if (key + 1 < kv_end)
        {
            const long ko = kv_paged_key(page_table, pt_stride, b, key + 1, 0);  // base pointers already carry rowoff; ko is the within-base key offset
            const int8_t* kp = kbase + ko * num_kv_heads * HD;
            const int8_t* vp = vbase + ko * num_kv_heads * HD;
            int8_load_dims<DPL>(kr2, kp);
            int8_load_dims<DPL>(vr2, vp);
            sk2 = __half2float(skbase[ko * sstride]);
            sv2 = __half2float(svbase[ko * sstride]);
        }

        float s = 0.0f;
        #pragma unroll
        for (int i = 0; i < DPL; i++) s = fmaf(qf[i], (float)kr[i] * sk, s);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);

        float mnew = fmaxf(m_i, s);
        float alpha = exp2f(m_i - mnew);
        float p = exp2f(s - mnew);
        l_i = l_i * alpha + p;
        #pragma unroll
        for (int i = 0; i < DPL; i++)
            oacc[i] = oacc[i] * alpha + p * ((float)vr[i] * sv);
        m_i = mnew;

        #pragma unroll
        for (int i = 0; i < DPL; i++) { kr[i] = kr2[i]; vr[i] = vr2[i]; }
        sk = sk2; sv = sv2;
    }

    long pbase = (((long)b * num_splits + split) * num_qo_heads + h) * HD;
    #pragma unroll
    for (int i = 0; i < DPL; i++) po[pbase + d0 + i] = oacc[i];
    if (lane == 0)
    {
        long mi = (((long)b * num_splits + split) * num_qo_heads + h) * 2;
        pl[mi + 0] = m_i;
        pl[mi + 1] = l_i;
    }
}

// INT8 verify attention: q_len query rows (the MTP verify window), each warp owns
// one (q-head, row) pair and streams its split's key range with online softmax.
// Row r's causal limit is kv_len_dev[b] - q_len + r + 1 (kv_len_dev = the frontier
// AFTER all q_len rows were written). Same INT8 dequant + GQA layout as decode;
// KV bytes are read once per kv-head when the (nq/kvh)*q_len warps sharing a kv
// head run concurrently (adjacent blockIdx.x) and the split chunk fits L2.
template <int HD>
__global__ void __launch_bounds__(32, 32)
int8_verify_kernel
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
    float scale_log2e,
    int group_size
)
{
    constexpr int DPL = HD / 32;
    const int hr = blockIdx.x;
    // r-major (hr = r * nq + h) so the merge kernel's flat output index matches the
    // (B, q_len, nq, HD) tensor layout; adjacent blocks still share kv heads (GQA).
    const int h = hr % num_qo_heads;
    const int r = hr / num_qo_heads;
    const int split = blockIdx.y;
    const int b = blockIdx.z;
    const int br = row_map ? row_map[b] : b;
    const int kv_len = kv_len_dev[b] - q_len + r + 1;
    const int lane = threadIdx.x;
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

    int8_t kr[DPL], vr[DPL];
    float sk = 0.0f, sv = 0.0f;
    if (kv_begin < kv_end)
    {
        const long ko = kv_paged_key(page_table, pt_stride, b, kv_begin, 0);  // base pointers already carry rowoff; ko is the within-base key offset
        const int8_t* kp = kbase + ko * num_kv_heads * HD;
        const int8_t* vp = vbase + ko * num_kv_heads * HD;
        int8_load_dims<DPL>(kr, kp);
        int8_load_dims<DPL>(vr, vp);
        sk = __half2float(skbase[ko * sstride]);
        sv = __half2float(svbase[ko * sstride]);
    }
    for (int key = kv_begin; key < kv_end; key++)
    {
        int8_t kr2[DPL], vr2[DPL];
        float sk2 = 0.0f, sv2 = 0.0f;
        if (key + 1 < kv_end)
        {
            const long ko = kv_paged_key(page_table, pt_stride, b, key + 1, 0);  // base pointers already carry rowoff; ko is the within-base key offset
            const int8_t* kp = kbase + ko * num_kv_heads * HD;
            const int8_t* vp = vbase + ko * num_kv_heads * HD;
            int8_load_dims<DPL>(kr2, kp);
            int8_load_dims<DPL>(vr2, vp);
            sk2 = __half2float(skbase[ko * sstride]);
            sv2 = __half2float(svbase[ko * sstride]);
        }

        float s = 0.0f;
        #pragma unroll
        for (int i = 0; i < DPL; i++) s = fmaf(qf[i], (float)kr[i] * sk, s);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);

        float mnew = fmaxf(m_i, s);
        float alpha = exp2f(m_i - mnew);
        float p = exp2f(s - mnew);
        l_i = l_i * alpha + p;
        #pragma unroll
        for (int i = 0; i < DPL; i++)
            oacc[i] = oacc[i] * alpha + p * ((float)vr[i] * sv);
        m_i = mnew;

        #pragma unroll
        for (int i = 0; i < DPL; i++) { kr[i] = kr2[i]; vr[i] = vr2[i]; }
        sk = sk2; sv = sv2;
    }

    long pbase = (((long)b * num_splits + split) * (num_qo_heads * q_len) + hr) * HD;
    #pragma unroll
    for (int i = 0; i < DPL; i++) po[pbase + d0 + i] = oacc[i];
    if (lane == 0)
    {
        long mi = (((long)b * num_splits + split) * (num_qo_heads * q_len) + hr) * 2;
        pl[mi + 0] = m_i;
        pl[mi + 1] = l_i;
    }
}

// Merge split partials: one block per (batch, q-head), HD threads stripe the dims.
template <int HD>
__global__ void int8_decode_merge_kernel
(
    const float* __restrict__ po,
    const float* __restrict__ pl,
    half* __restrict__ o,
    int num_qo_heads,
    int num_splits
)
{
    const int h = blockIdx.x;
    const int b = blockIdx.y;
    const int d = threadIdx.x;
    __shared__ float s_w[2048];
    __shared__ float s_gm, s_den;

    if (d == 0)
    {
        float gm = -1e30f;
        for (int s = 0; s < num_splits; s++)
        {
            long mi = (((long)b * num_splits + s) * num_qo_heads + h) * 2;
            gm = fmaxf(gm, pl[mi + 0]);
        }
        s_gm = gm;
        s_den = 0.0f;
    }
    __syncthreads();
    const float gm = s_gm;
    for (int s = d; s < num_splits; s += HD)
    {
        long mi = (((long)b * num_splits + s) * num_qo_heads + h) * 2;
        float w = exp2f(pl[mi + 0] - gm);
        s_w[s] = w;
        atomicAdd(&s_den, w * pl[mi + 1]);
    }
    __syncthreads();
    const float inv = (s_den > 0.0f) ? 1.0f / s_den : 0.0f;
    float num = 0.0f;
    for (int s = 0; s < num_splits; s++)
    {
        long pi = (((long)b * num_splits + s) * num_qo_heads + h) * HD + d;
        num += s_w[s] * po[pi];
    }
    o[((long)b * num_qo_heads + h) * HD + d] = __float2half(num * inv);
}

void int8_merge_cuda
(
    float* po,
    float* pl,
    half* o,
    int num_head_rows,
    int batch_size,
    int num_splits,
    int head_dim,
    cudaStream_t stream
)
{
    dim3 mgrid(num_head_rows, batch_size);
    if (head_dim == 512)
        int8_decode_merge_kernel<512><<<mgrid, 512, 0, stream>>>(po, pl, o, num_head_rows, num_splits);
    else if (head_dim == 256)
        int8_decode_merge_kernel<256><<<mgrid, 256, 0, stream>>>(po, pl, o, num_head_rows, num_splits);
    else if (head_dim == 128)
        int8_decode_merge_kernel<128><<<mgrid, 128, 0, stream>>>(po, pl, o, num_head_rows, num_splits);
    else if (head_dim == 64)
        int8_decode_merge_kernel<64><<<mgrid, 64, 0, stream>>>(po, pl, o, num_head_rows, num_splits);
}

void int8_decode_cuda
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
    dim3 grid(num_qo_heads, num_splits, batch_size);
    if (head_dim == 512)
    {
        int8_decode_kernel<512><<<grid, 32, 0, stream>>>
            (q, k_i8, v_i8, k_scale, v_scale, po, pl, kv_len_dev, row_map,
             page_table, pt_stride,
             depth, num_qo_heads, num_kv_heads, num_splits, scale_log2e, group_size);
    }
    else if (head_dim == 256)
    {
        int8_decode_kernel<256><<<grid, 32, 0, stream>>>
            (q, k_i8, v_i8, k_scale, v_scale, po, pl, kv_len_dev, row_map,
             page_table, pt_stride,
             depth, num_qo_heads, num_kv_heads, num_splits, scale_log2e, group_size);
    }
    else if (head_dim == 128)
    {
        int8_decode_kernel<128><<<grid, 32, 0, stream>>>
            (q, k_i8, v_i8, k_scale, v_scale, po, pl, kv_len_dev, row_map,
             page_table, pt_stride,
             depth, num_qo_heads, num_kv_heads, num_splits, scale_log2e, group_size);
    }
    else if (head_dim == 64)
    {
        int8_decode_kernel<64><<<grid, 32, 0, stream>>>
            (q, k_i8, v_i8, k_scale, v_scale, po, pl, kv_len_dev, row_map,
             page_table, pt_stride,
             depth, num_qo_heads, num_kv_heads, num_splits, scale_log2e, group_size);
    }
    else return;

    dim3 mgrid(num_qo_heads, batch_size);
    if (head_dim == 512)
        int8_decode_merge_kernel<512><<<mgrid, 512, 0, stream>>>(po, pl, o, num_qo_heads, num_splits);
    else if (head_dim == 256)
        int8_decode_merge_kernel<256><<<mgrid, 256, 0, stream>>>(po, pl, o, num_qo_heads, num_splits);
    else if (head_dim == 128)
        int8_decode_merge_kernel<128><<<mgrid, 128, 0, stream>>>(po, pl, o, num_qo_heads, num_splits);
    else
        int8_decode_merge_kernel<64><<<mgrid, 64, 0, stream>>>(po, pl, o, num_qo_heads, num_splits);
}

void int8_verify_cuda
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
    int hr = num_qo_heads * q_len;
    dim3 grid(hr, num_splits, batch_size);
    if (head_dim == 512)
    {
        int8_verify_kernel<512><<<grid, 32, 0, stream>>>
            (q, k_i8, v_i8, k_scale, v_scale, po, pl, kv_len_dev, row_map,
             page_table, pt_stride,
             depth, q_len, num_qo_heads, num_kv_heads, num_splits, scale_log2e, group_size);
        dim3 mgrid(hr, batch_size);
        int8_decode_merge_kernel<512><<<mgrid, 512, 0, stream>>>(po, pl, o, hr, num_splits);
    }
    else if (head_dim == 256)
    {
        int8_verify_kernel<256><<<grid, 32, 0, stream>>>
            (q, k_i8, v_i8, k_scale, v_scale, po, pl, kv_len_dev, row_map,
             page_table, pt_stride,
             depth, q_len, num_qo_heads, num_kv_heads, num_splits, scale_log2e, group_size);
        dim3 mgrid(hr, batch_size);
        int8_decode_merge_kernel<256><<<mgrid, 256, 0, stream>>>(po, pl, o, hr, num_splits);
    }
    else if (head_dim == 128)
    {
        int8_verify_kernel<128><<<grid, 32, 0, stream>>>
            (q, k_i8, v_i8, k_scale, v_scale, po, pl, kv_len_dev, row_map,
             page_table, pt_stride,
             depth, q_len, num_qo_heads, num_kv_heads, num_splits, scale_log2e, group_size);
        dim3 mgrid(hr, batch_size);
        int8_decode_merge_kernel<128><<<mgrid, 128, 0, stream>>>(po, pl, o, hr, num_splits);
    }
    else if (head_dim == 64)
    {
        int8_verify_kernel<64><<<grid, 32, 0, stream>>>
            (q, k_i8, v_i8, k_scale, v_scale, po, pl, kv_len_dev, row_map,
             page_table, pt_stride,
             depth, q_len, num_qo_heads, num_kv_heads, num_splits, scale_log2e, group_size);
        dim3 mgrid(hr, batch_size);
        int8_decode_merge_kernel<64><<<mgrid, 64, 0, stream>>>(po, pl, o, hr, num_splits);
    }
}
