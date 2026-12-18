#include "kv_write.cuh"
#include "kv_paged.cuh"

// One thread per half2 element. Total elements = batch * q_len * kv_heads * head_dim / 2.
//
// The destination row is (pos + row_within_seq), read from device memory so the kernel is
// position-agnostic and can be replayed from a captured graph at any step.
__global__ void kv_write_kernel
(
    const half* __restrict__ src_k,
    const half* __restrict__ src_v,
    half* __restrict__ cache_k,
    half* __restrict__ cache_v,
    const int32_t* __restrict__ pos,
    const int32_t* __restrict__ row_map,
    int batch_size,
    int q_len,
    int kv_heads,
    int head_dim,
    int cache_len,
    int total_half2
)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_half2) return;

    int row_elems = kv_heads * head_dim;          // elements per token
    int row_half2 = row_elems / 2;                // half2 per token

    int row = idx / row_half2;                    // global row in src, 0..batch*q_len-1
    int col = idx - row * row_half2;              // half2 index within the token

    int b = row / q_len;                          // which sequence
    int t = row - b * q_len;                      // token within this call

    // Multi-batch: each sequence has its own write position (pos[b]) and may live in
    // any cache row (row_map[b]); the batched graph replays for any active slot subset.
    // Single-sequence callers pass pos filled with one scalar and no row_map, which
    // reduces to the original pos[0] / row b behaviour exactly.
    int p = pos[b];
    if (p < 0) return;
    int cache_b = row_map ? row_map[b] : b;

    int dst_row = p + t;
    if (dst_row >= cache_len) return;             // never write past the buffer

    // Cache is [batch, cache_len, kv_heads, head_dim]; source is [batch, q_len, ...]
    size_t src_off = ((size_t) row * row_half2 + col);
    size_t dst_off = (((size_t) cache_b * cache_len + dst_row) * row_half2 + col);

    ((half2*) cache_k)[dst_off] = ((const half2*) src_k)[src_off];
    ((half2*) cache_v)[dst_off] = ((const half2*) src_v)[src_off];
}

void kv_write_cuda
(
    cudaStream_t stream,
    const half* src_k,
    const half* src_v,
    half* cache_k,
    half* cache_v,
    const int32_t* pos,
    const int32_t* row_map,
    int batch_size,
    int q_len,
    int kv_heads,
    int head_dim,
    int cache_len
)
{
    int total_half2 = batch_size * q_len * kv_heads * head_dim / 2;
    if (total_half2 <= 0) return;

    int threads = 256;
    int blocks = (total_half2 + threads - 1) / threads;

    kv_write_kernel<<<blocks, threads, 0, stream>>>
    (
        src_k,
        src_v,
        cache_k,
        cache_v,
        pos,
        row_map,
        batch_size,
        q_len,
        kv_heads,
        head_dim,
        cache_len,
        total_half2
    );
}

// Quantize freshly written fp16 cache rows into an INT8 shadow (Ampere has no FP8).
// Symmetric per-(token, head) scales: scale = max|row| / 127, stored fp16; the kernel
// dequantizes with the SAME fp16-rounded scale. One block per (row, head); position
// logic mirrors kv_write_kernel (device-side pos/row_map -> graph-safe).
__global__ void kv_quant_shadow_kernel
(
    const half* __restrict__ cache_k,
    const half* __restrict__ cache_v,
    int8_t* __restrict__ k_i8,
    int8_t* __restrict__ v_i8,
    half* __restrict__ k_scale,
    half* __restrict__ v_scale,
    const int32_t* __restrict__ pos,
    const int32_t* __restrict__ row_map,
    int batch_size,
    int q_len,
    int kv_heads,
    int head_dim,
    int cache_len
)
{
    int idx = blockIdx.x;
    int head = idx % kv_heads;
    int row = idx / kv_heads;
    int b = row / q_len;
    int t = row - b * q_len;

    int p = pos[b];
    if (p < 0) return;
    int cache_b = row_map ? row_map[b] : b;
    int dst_row = p + t;
    if (dst_row >= cache_len) return;

    long off = (((long)cache_b * cache_len + dst_row) * kv_heads + head) * head_dim;
    const half* kp = cache_k + off;
    const half* vp = cache_v + off;

    float mk = 0.0f, mv = 0.0f;
    for (int i = threadIdx.x; i < head_dim; i += blockDim.x)
    {
        mk = fmaxf(mk, fabsf(__half2float(kp[i])));
        mv = fmaxf(mv, fabsf(__half2float(vp[i])));
    }
    __shared__ float red[512];
    red[threadIdx.x] = mk;
    red[blockDim.x + threadIdx.x] = mv;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1)
    {
        if (threadIdx.x < s)
        {
            red[threadIdx.x] = fmaxf(red[threadIdx.x], red[threadIdx.x + s]);
            red[blockDim.x + threadIdx.x] = fmaxf(red[blockDim.x + threadIdx.x], red[blockDim.x + threadIdx.x + s]);
        }
        __syncthreads();
    }
    // Round the scale to fp16 FIRST so quantization and the read-side dequant agree.
    half shk = __float2half(red[0] / 127.0f);
    half shv = __float2half(red[blockDim.x] / 127.0f);
    float usk = __half2float(shk); if (usk == 0.0f) usk = 1e-8f;
    float usv = __half2float(shv); if (usv == 0.0f) usv = 1e-8f;

    long soff = ((long)cache_b * cache_len + dst_row) * kv_heads + head;
    if (threadIdx.x == 0)
    {
        k_scale[soff] = shk;
        v_scale[soff] = shv;
    }
    float inv_k = 1.0f / usk, inv_v = 1.0f / usv;
    for (int i = threadIdx.x; i < head_dim; i += blockDim.x)
    {
        int qk = (int)rintf(__half2float(kp[i]) * inv_k);
        int qv = (int)rintf(__half2float(vp[i]) * inv_v);
        qk = max(-127, min(127, qk));
        qv = max(-127, min(127, qv));
        k_i8[off + i] = (int8_t)qk;
        v_i8[off + i] = (int8_t)qv;
    }
}

void kv_quant_shadow_cuda
(
    cudaStream_t stream,
    const half* cache_k,
    const half* cache_v,
    int8_t* k_i8,
    int8_t* v_i8,
    half* k_scale,
    half* v_scale,
    const int32_t* pos,
    const int32_t* row_map,
    int batch_size,
    int q_len,
    int kv_heads,
    int head_dim,
    int cache_len
)
{
    int blocks = batch_size * q_len * kv_heads;
    if (blocks <= 0) return;
    kv_quant_shadow_kernel<<<blocks, 256, 0, stream>>>
    (
        cache_k, cache_v, k_i8, v_i8, k_scale, v_scale,
        pos, row_map, batch_size, q_len, kv_heads, head_dim, cache_len
    );
}

// INT8-primary write: quantize the NEW rows (src batch,q_len,kvh,hd) directly into
// the full-depth INT8 destination. Same per-(token,head) symmetric scheme and
// device-side position logic as kv_quant_shadow_kernel, but src and dst depths
// differ (src is the fresh q_len-row projection output, not a cache buffer).
__global__ void kv_quant_new_kernel
(
    const half* __restrict__ src_k,
    const half* __restrict__ src_v,
    int8_t* __restrict__ k_i8,
    int8_t* __restrict__ v_i8,
    half* __restrict__ k_scale,
    half* __restrict__ v_scale,
    const int32_t* __restrict__ pos,
    const int32_t* __restrict__ row_map,
    int batch_size,
    int q_len,
    int kv_heads,
    int head_dim,
    int dst_depth,
    int group_size
)
{
    int idx = blockIdx.x;
    int head = idx % kv_heads;
    int row = idx / kv_heads;
    int b = row / q_len;
    int t = row - b * q_len;

    int p = pos[b];
    if (p < 0) return;
    int cache_b = row_map ? row_map[b] : b;
    int dst_row = p + t;
    if (dst_row >= dst_depth) return;

    long soff = (((long)b * q_len + t) * kv_heads + head) * head_dim;
    long doff = (((long)cache_b * dst_depth + dst_row) * kv_heads + head) * head_dim;
    const half* kp = src_k + soff;
    const half* vp = src_v + soff;

    // Per-group symmetric INT8 along head_dim (drafter EAGLE KV): one scale per
    // (token, head, group) instead of per (token, head). Outlier-dominated K/V rows
    // quantize coarsely under a single 128-wide scale; per-group keeps each slice
    // accurate. group_size<=0 or >=head_dim -> legacy per-(token,head) path below.
    if (group_size > 0 && group_size < head_dim)
    {
        const int ng = head_dim / group_size;
        __shared__ int gk[512], gv[512];
        for (int g = threadIdx.x; g < ng; g += blockDim.x) { gk[g] = 0; gv[g] = 0; }
        __syncthreads();
        for (int i = threadIdx.x; i < head_dim; i += blockDim.x)
        {
            int g = i / group_size;
            atomicMax(&gk[g], __float_as_int(fabsf(__half2float(kp[i]))));
            atomicMax(&gv[g], __float_as_int(fabsf(__half2float(vp[i]))));
        }
        __syncthreads();
        long ssbase = (((long)cache_b * dst_depth + dst_row) * kv_heads + head) * ng;
        for (int g = threadIdx.x; g < ng; g += blockDim.x)
        {
            k_scale[ssbase + g] = __float2half(__int_as_float(gk[g]) / 127.0f);
            v_scale[ssbase + g] = __float2half(__int_as_float(gv[g]) / 127.0f);
        }
        __syncthreads();
        for (int i = threadIdx.x; i < head_dim; i += blockDim.x)
        {
            int g = i / group_size;
            float sk = __half2float(k_scale[ssbase + g]); if (sk == 0.0f) sk = 1e-8f;
            float sv = __half2float(v_scale[ssbase + g]); if (sv == 0.0f) sv = 1e-8f;
            int qk = max(-127, min(127, (int)rintf(__half2float(kp[i]) / sk)));
            int qv = max(-127, min(127, (int)rintf(__half2float(vp[i]) / sv)));
            k_i8[doff + i] = (int8_t)qk;
            v_i8[doff + i] = (int8_t)qv;
        }
        return;
    }

    float mk = 0.0f, mv = 0.0f;
    for (int i = threadIdx.x; i < head_dim; i += blockDim.x)
    {
        mk = fmaxf(mk, fabsf(__half2float(kp[i])));
        mv = fmaxf(mv, fabsf(__half2float(vp[i])));
    }
    __shared__ float red[512];
    red[threadIdx.x] = mk;
    red[blockDim.x + threadIdx.x] = mv;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1)
    {
        if (threadIdx.x < s)
        {
            red[threadIdx.x] = fmaxf(red[threadIdx.x], red[threadIdx.x + s]);
            red[blockDim.x + threadIdx.x] = fmaxf(red[blockDim.x + threadIdx.x], red[blockDim.x + threadIdx.x + s]);
        }
        __syncthreads();
    }
    half shk = __float2half(red[0] / 127.0f);
    half shv = __float2half(red[blockDim.x] / 127.0f);
    float usk = __half2float(shk); if (usk == 0.0f) usk = 1e-8f;
    float usv = __half2float(shv); if (usv == 0.0f) usv = 1e-8f;

    long ss = ((long)cache_b * dst_depth + dst_row) * kv_heads + head;
    if (threadIdx.x == 0)
    {
        k_scale[ss] = shk;
        v_scale[ss] = shv;
    }
    float inv_k = 1.0f / usk, inv_v = 1.0f / usv;
    for (int i = threadIdx.x; i < head_dim; i += blockDim.x)
    {
        int qk = (int)rintf(__half2float(kp[i]) * inv_k);
        int qv = (int)rintf(__half2float(vp[i]) * inv_v);
        qk = max(-127, min(127, qk));
        qv = max(-127, min(127, qv));
        k_i8[doff + i] = (int8_t)qk;
        v_i8[doff + i] = (int8_t)qv;
    }
}

void kv_quant_new_cuda
(
    cudaStream_t stream,
    const half* src_k,
    const half* src_v,
    int8_t* k_i8,
    int8_t* v_i8,
    half* k_scale,
    half* v_scale,
    const int32_t* pos,
    const int32_t* row_map,
    int batch_size,
    int q_len,
    int kv_heads,
    int head_dim,
    int dst_depth,
    int group_size
)
{
    int blocks = batch_size * q_len * kv_heads;
    if (blocks <= 0) return;
    kv_quant_new_kernel<<<blocks, 256, 0, stream>>>
    (
        src_k, src_v, k_i8, v_i8, k_scale, v_scale,
        pos, row_map, batch_size, q_len, kv_heads, head_dim, dst_depth, group_size
    );
}

// INT8 -> fp16 dequantize (prefill continuation staging). One thread per element;
// scale is the fp16-rounded per-(token,head) value written by the quant kernels.
__global__ void kv_dequant_kernel
(
    const int8_t* __restrict__ k_i8,
    const int8_t* __restrict__ v_i8,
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
    int group_size
)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = n * kv_heads * head_dim;
    if (idx >= total) return;
    int row_elems = kv_heads * head_dim;
    int t = idx / row_elems;
    int rem = idx - t * row_elems;
    int head = rem / head_dim;
    int d = rem - head * head_dim;
    long ko = kv_paged_key(page_table, pt_stride, 0, start + t, 0);
    long soff = (ko * kv_heads + head) * head_dim + d;
    int ng = group_size > 0 ? head_dim / group_size : 1;
    int gidx = group_size > 0 ? d / group_size : 0;
    long ss = (ko * kv_heads + head) * ng + gidx;
    float sk = __half2float(k_scale[ss]);
    float sv = __half2float(v_scale[ss]);
    dst_k[idx] = __float2half((float)k_i8[soff] * sk);
    dst_v[idx] = __float2half((float)v_i8[soff] * sv);
}

void kv_dequant_cuda
(
    cudaStream_t stream,
    const int8_t* k_i8,
    const int8_t* v_i8,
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
    int group_size
)
{
    int total = n * kv_heads * head_dim;
    if (total <= 0) return;
    int threads = 256;
    int blocks = (total + threads - 1) / threads;
    kv_dequant_kernel<<<blocks, threads, 0, stream>>>
    (
        k_i8, v_i8, k_scale, v_scale, dst_k, dst_v,
        page_table, pt_stride,
        start, n, kv_heads, head_dim, group_size
    );
}

// Quantize a contiguous fp16 chunk (n, kvh, hd) into ONE row of a full-depth INT8
// destination at absolute row dst_row (source and destination depths differ -- the
// MTP gather stages deltas through a small fp16 buffer when INT8 is primary).
__global__ void kv_quant_chunk_kernel
(
    const half* __restrict__ src_k,
    const half* __restrict__ src_v,
    int8_t* __restrict__ k_i8,
    int8_t* __restrict__ v_i8,
    half* __restrict__ k_scale,
    half* __restrict__ v_scale,
    int dst_row,
    int n,
    int kv_heads,
    int head_dim,
    int dst_depth,
    int group_size
)
{
    int idx = blockIdx.x;
    int head = idx % kv_heads;
    int t = idx / kv_heads;
    if (t >= n) return;

    long soff = ((long)t * kv_heads + head) * head_dim;
    const half* kp = src_k + soff;
    const half* vp = src_v + soff;

    if (group_size > 0 && group_size < head_dim)
    {
        const int ng = head_dim / group_size;
        __shared__ int gk[512], gv[512];
        for (int g = threadIdx.x; g < ng; g += blockDim.x) { gk[g] = 0; gv[g] = 0; }
        __syncthreads();
        for (int i = threadIdx.x; i < head_dim; i += blockDim.x)
        {
            int g = i / group_size;
            atomicMax(&gk[g], __float_as_int(fabsf(__half2float(kp[i]))));
            atomicMax(&gv[g], __float_as_int(fabsf(__half2float(vp[i]))));
        }
        __syncthreads();
        long ssbase = (((long)dst_row + t) * kv_heads + head) * ng;
        long doffg = (((long)dst_row + t) * kv_heads + head) * head_dim;
        for (int g = threadIdx.x; g < ng; g += blockDim.x)
        {
            k_scale[ssbase + g] = __float2half(__int_as_float(gk[g]) / 127.0f);
            v_scale[ssbase + g] = __float2half(__int_as_float(gv[g]) / 127.0f);
        }
        __syncthreads();
        for (int i = threadIdx.x; i < head_dim; i += blockDim.x)
        {
            int g = i / group_size;
            float sk = __half2float(k_scale[ssbase + g]); if (sk == 0.0f) sk = 1e-8f;
            float sv = __half2float(v_scale[ssbase + g]); if (sv == 0.0f) sv = 1e-8f;
            int qk = max(-127, min(127, (int)rintf(__half2float(kp[i]) / sk)));
            int qv = max(-127, min(127, (int)rintf(__half2float(vp[i]) / sv)));
            k_i8[doffg + i] = (int8_t)qk;
            v_i8[doffg + i] = (int8_t)qv;
        }
        return;
    }

    float mk = 0.0f, mv = 0.0f;
    for (int i = threadIdx.x; i < head_dim; i += blockDim.x)
    {
        mk = fmaxf(mk, fabsf(__half2float(kp[i])));
        mv = fmaxf(mv, fabsf(__half2float(vp[i])));
    }
    __shared__ float red[512];
    red[threadIdx.x] = mk;
    red[blockDim.x + threadIdx.x] = mv;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1)
    {
        if (threadIdx.x < s)
        {
            red[threadIdx.x] = fmaxf(red[threadIdx.x], red[threadIdx.x + s]);
            red[blockDim.x + threadIdx.x] = fmaxf(red[blockDim.x + threadIdx.x], red[blockDim.x + threadIdx.x + s]);
        }
        __syncthreads();
    }
    half shk = __float2half(red[0] / 127.0f);
    half shv = __float2half(red[blockDim.x] / 127.0f);
    float usk = __half2float(shk); if (usk == 0.0f) usk = 1e-8f;
    float usv = __half2float(shv); if (usv == 0.0f) usv = 1e-8f;

    long doff = (((long)dst_row + t) * kv_heads + head) * head_dim;
    long ss = ((long)dst_row + t) * kv_heads + head;
    if (threadIdx.x == 0)
    {
        k_scale[ss] = shk;
        v_scale[ss] = shv;
    }
    float inv_k = 1.0f / usk, inv_v = 1.0f / usv;
    for (int i = threadIdx.x; i < head_dim; i += blockDim.x)
    {
        int qk = (int)rintf(__half2float(kp[i]) * inv_k);
        int qv = (int)rintf(__half2float(vp[i]) * inv_v);
        qk = max(-127, min(127, qk));
        qv = max(-127, min(127, qv));
        k_i8[doff + i] = (int8_t)qk;
        v_i8[doff + i] = (int8_t)qv;
    }
}

void kv_quant_chunk_cuda
(
    cudaStream_t stream,
    const half* src_k,
    const half* src_v,
    int8_t* k_i8,
    int8_t* v_i8,
    half* k_scale,
    half* v_scale,
    int dst_row,
    int n,
    int kv_heads,
    int head_dim,
    int dst_depth,
    int group_size
)
{
    int blocks = n * kv_heads;
    if (blocks <= 0) return;
    kv_quant_chunk_kernel<<<blocks, 256, 0, stream>>>
    (
        src_k, src_v, k_i8, v_i8, k_scale, v_scale,
        dst_row, n, kv_heads, head_dim, dst_depth, group_size
    );
}

// ===================================================================== paged
// Unified KV pool variants (EXL2_KV_POOL). Identical arithmetic to the row
// kernels above — ONLY the destination addressing differs: logical position
// dst_row maps through the slot's device page table to a physical arena page,
// dst = page_table[b*pt_stride + dst_row/page_size]*page_size + dst_row%page_size.
// The page-table buffer has a stable address and its CONTENT is refreshed per
// step outside the graph, so captured replays write to the current mapping
// (same contract as pos/row_map). Row kernels remain byte-for-byte untouched.

__global__ void kv_write_paged_kernel
(
    const half* __restrict__ src_k,
    const half* __restrict__ src_v,
    half* __restrict__ cache_k,
    half* __restrict__ cache_v,
    const int32_t* __restrict__ pos,
    const int32_t* __restrict__ page_table,
    int pt_stride,
    int page_size,
    int batch_size,
    int q_len,
    int kv_heads,
    int head_dim,
    int max_seq_len,
    int total_half2
)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_half2) return;

    int row_elems = kv_heads * head_dim;
    int row_half2 = row_elems / 2;

    int row = idx / row_half2;
    int col = idx - row * row_half2;

    int b = row / q_len;
    int t = row - b * q_len;

    int p = pos[b];
    if (p < 0) return;
    int dst_row = p + t;
    if (dst_row >= max_seq_len) return;

    int phys = page_table[b * pt_stride + dst_row / page_size];
    int off = dst_row - (dst_row / page_size) * page_size;

    size_t src_off = ((size_t) row * row_half2 + col);
    size_t dst_off = (((size_t) phys * page_size + off) * row_half2 + col);

    ((half2*) cache_k)[dst_off] = ((const half2*) src_k)[src_off];
    ((half2*) cache_v)[dst_off] = ((const half2*) src_v)[src_off];
}

void kv_write_paged_cuda
(
    cudaStream_t stream,
    const half* src_k,
    const half* src_v,
    half* cache_k,
    half* cache_v,
    const int32_t* pos,
    const int32_t* page_table,
    int pt_stride,
    int page_size,
    int batch_size,
    int q_len,
    int kv_heads,
    int head_dim,
    int max_seq_len
)
{
    int total_half2 = batch_size * q_len * kv_heads * head_dim / 2;
    if (total_half2 <= 0) return;
    int threads = 256;
    int blocks = (total_half2 + threads - 1) / threads;
    kv_write_paged_kernel<<<blocks, threads, 0, stream>>>
    (
        src_k, src_v, cache_k, cache_v, pos, page_table, pt_stride, page_size,
        batch_size, q_len, kv_heads, head_dim, max_seq_len, total_half2
    );
}

// INT8-primary paged write: same per-(token,head) / per-group symmetric scheme
// as kv_quant_new_kernel, destination stripes AND scales addressed via the
// slot's page table. Quantization math unchanged -> bitwise parity with the
// row kernel for identical inputs.
__global__ void kv_quant_new_paged_kernel
(
    const half* __restrict__ src_k,
    const half* __restrict__ src_v,
    int8_t* __restrict__ k_i8,
    int8_t* __restrict__ v_i8,
    half* __restrict__ k_scale,
    half* __restrict__ v_scale,
    const int32_t* __restrict__ pos,
    const int32_t* __restrict__ page_table,
    int pt_stride,
    int page_size,
    int batch_size,
    int q_len,
    int kv_heads,
    int head_dim,
    int max_seq_len,
    int group_size
)
{
    int idx = blockIdx.x;
    int head = idx % kv_heads;
    int row = idx / kv_heads;
    int b = row / q_len;
    int t = row - b * q_len;

    int p = pos[b];
    if (p < 0) return;
    int dst_row = p + t;
    if (dst_row >= max_seq_len) return;

    int phys = page_table[b * pt_stride + dst_row / page_size];
    int off = dst_row - (dst_row / page_size) * page_size;
    long poff = (long) phys * page_size + off;

    long soff = (((long)b * q_len + t) * kv_heads + head) * head_dim;
    long doff = (poff * kv_heads + head) * head_dim;
    const half* kp = src_k + soff;
    const half* vp = src_v + soff;

    if (group_size > 0 && group_size < head_dim)
    {
        const int ng = head_dim / group_size;
        __shared__ int gk[512], gv[512];
        for (int g = threadIdx.x; g < ng; g += blockDim.x) { gk[g] = 0; gv[g] = 0; }
        __syncthreads();
        for (int i = threadIdx.x; i < head_dim; i += blockDim.x)
        {
            int g = i / group_size;
            atomicMax(&gk[g], __float_as_int(fabsf(__half2float(kp[i]))));
            atomicMax(&gv[g], __float_as_int(fabsf(__half2float(vp[i]))));
        }
        __syncthreads();
        long ssbase = (poff * kv_heads + head) * ng;
        for (int g = threadIdx.x; g < ng; g += blockDim.x)
        {
            k_scale[ssbase + g] = __float2half(__int_as_float(gk[g]) / 127.0f);
            v_scale[ssbase + g] = __float2half(__int_as_float(gv[g]) / 127.0f);
        }
        __syncthreads();
        for (int i = threadIdx.x; i < head_dim; i += blockDim.x)
        {
            int g = i / group_size;
            float sk = __half2float(k_scale[ssbase + g]); if (sk == 0.0f) sk = 1e-8f;
            float sv = __half2float(v_scale[ssbase + g]); if (sv == 0.0f) sv = 1e-8f;
            int qk = max(-127, min(127, (int)rintf(__half2float(kp[i]) / sk)));
            int qv = max(-127, min(127, (int)rintf(__half2float(vp[i]) / sv)));
            k_i8[doff + i] = (int8_t)qk;
            v_i8[doff + i] = (int8_t)qv;
        }
        return;
    }

    float mk = 0.0f, mv = 0.0f;
    for (int i = threadIdx.x; i < head_dim; i += blockDim.x)
    {
        mk = fmaxf(mk, fabsf(__half2float(kp[i])));
        mv = fmaxf(mv, fabsf(__half2float(vp[i])));
    }
    __shared__ float red[512];
    red[threadIdx.x] = mk;
    red[blockDim.x + threadIdx.x] = mv;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1)
    {
        if (threadIdx.x < s)
        {
            red[threadIdx.x] = fmaxf(red[threadIdx.x], red[threadIdx.x + s]);
            red[blockDim.x + threadIdx.x] = fmaxf(red[blockDim.x + threadIdx.x], red[blockDim.x + threadIdx.x + s]);
        }
        __syncthreads();
    }
    half shk = __float2half(red[0] / 127.0f);
    half shv = __float2half(red[blockDim.x] / 127.0f);
    float usk = __half2float(shk); if (usk == 0.0f) usk = 1e-8f;
    float usv = __half2float(shv); if (usv == 0.0f) usv = 1e-8f;

    long ss = poff * kv_heads + head;
    if (threadIdx.x == 0)
    {
        k_scale[ss] = shk;
        v_scale[ss] = shv;
    }
    float inv_k = 1.0f / usk, inv_v = 1.0f / usv;
    for (int i = threadIdx.x; i < head_dim; i += blockDim.x)
    {
        int qk = (int)rintf(__half2float(kp[i]) * inv_k);
        int qv = (int)rintf(__half2float(vp[i]) * inv_v);
        qk = max(-127, min(127, qk));
        qv = max(-127, min(127, qv));
        k_i8[doff + i] = (int8_t)qk;
        v_i8[doff + i] = (int8_t)qv;
    }
}

void kv_quant_new_paged_cuda
(
    cudaStream_t stream,
    const half* src_k,
    const half* src_v,
    int8_t* k_i8,
    int8_t* v_i8,
    half* k_scale,
    half* v_scale,
    const int32_t* pos,
    const int32_t* page_table,
    int pt_stride,
    int page_size,
    int batch_size,
    int q_len,
    int kv_heads,
    int head_dim,
    int max_seq_len,
    int group_size
)
{
    int blocks = batch_size * q_len * kv_heads;
    if (blocks <= 0) return;
    kv_quant_new_paged_kernel<<<blocks, 256, 0, stream>>>
    (
        src_k, src_v, k_i8, v_i8, k_scale, v_scale,
        pos, page_table, pt_stride, page_size,
        batch_size, q_len, kv_heads, head_dim, max_seq_len, group_size
    );
}
