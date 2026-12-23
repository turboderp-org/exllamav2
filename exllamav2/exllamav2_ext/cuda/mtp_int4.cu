#include "mtp_int4.cuh"
#include <cstdlib>
#include <cstring>
#include <cstdio>

// Weight-only INT4 GEMV: out(m, N) = x(m, K) fp16 @ w4(N, K)^T * scale(N, K/gs).
// w4 packs two signed 4-bit weights per byte (low nibble = even k): (N, K/2)
// uint8. One WARP per output row (8 rows per 256-thread CTA); each lane owns
// 8-weight stripes (one 4-byte load, 32 lanes x 8 = 256 weights per pass).
// Because group_size % 8 == 0, an 8-aligned 8-wide stripe never crosses a group
// boundary, so the group scale applies LANE-LOCALLY and a single shfl reduction
// at the end suffices (no per-group cross-lane reduce). fp32 accumulate; the
// weight matrix streams exactly once, x stays L2-resident across rows.
// Bandwidth-bound by design (drafter m=1..B GEMVs, INT4 lm_head logits).

// Sign-extend a 4-bit two's-complement nibble. The previous
// shift-based form is signed-overflow UB for nibbles >= 8 (and relies on
// implementation-defined arithmetic shift); the ternary is branchless
// after unrolling and well-defined.
__device__ __forceinline__ int sign_extend4(int v)
{
    return v >= 8 ? v - 16 : v;
}

template <int M, typename OUT>
__global__ void __launch_bounds__(256)
mtp_int4_gemm_kernel
(
    const half* __restrict__ x,
    const uint8_t* __restrict__ w4,
    const half* __restrict__ scale,
    OUT* __restrict__ out,
    int N,
    int K,
    int group_size
)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * 8 + warp;
    if (n >= N) return;

    // Per-group symmetric INT4 (range -7..7): scale is (N, K/group_size).
    // Requires group_size % 8 == 0 and K % group_size == 0 (4-byte loads stay
    // aligned and stripes stay inside one group).
    const uint8_t* wrow = w4 + (long)n * (K >> 1);
    const int ng = K / group_size;
    float total[M];
    #pragma unroll
    for (int m = 0; m < M; m++) total[m] = 0.0f;

    for (int k = lane * 8; k < K; k += 256)
    {
        const uint32_t wv = *(const uint32_t*)(wrow + (k >> 1));
        const float gs = __half2float(scale[(long)n * ng + (k / group_size)]);
        float w[8];
        #pragma unroll
        for (int b = 0; b < 4; b++)
        {
            const uint32_t byte = (wv >> (8 * b)) & 0xffu;
            const int lo = (int)(byte & 0xfu);
            const int hi = (int)(byte >> 4);
            // Sign-extend the 4-bit two's-complement nibble.
            w[2 * b]     = (float)sign_extend4(lo);
            w[2 * b + 1] = (float)sign_extend4(hi);
        }
        #pragma unroll
        for (int m = 0; m < M; m++)
        {
            // half2 loads + paired conversion: 4 loads / 4 cvt per row instead of
            // 8 scalar loads / 8 cvt (the unpack + FMA chain is compute-bound at
            // m=1, and x traffic dominates at verify m=4..16).
            const half2* xh = (const half2*)(x + (long)m * K + k);
            float acc = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; j++)
            {
                const float2 xf = __half22float2(xh[j]);
                acc = fmaf(xf.x, w[2 * j], acc);
                acc = fmaf(xf.y, w[2 * j + 1], acc);
            }
            total[m] += acc * gs;
        }
    }

    #pragma unroll
    for (int m = 0; m < M; m++)
    {
        float s = total[m];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            s += __shfl_xor_sync(0xffffffffu, s, off);
        if (lane == 0)
        {
            if constexpr (sizeof(OUT) == 4) out[(long)m * N + n] = s;
            else out[(long)m * N + n] = __float2half(s);
        }
    }
}

// v2 (EXL2_MTP_INT4_V2, default ON): 16-weight (uint64) stripes with two
// independent FMA accumulators per row. The v1 kernel keeps a single `acc`
// chain per row, so at the draft's m=3 the FMA latency (~4 cycles) -- not
// weight bandwidth -- gates issue; halving the stripe count also halves the
// per-stripe scale loads. Accumulation stays per-stripe: even/odd FMA chains
// are summed, then scaled by gs exactly as v1, so the only rounding change
// is intra-stripe order. A 16-wide stripe never crosses a group boundary
// (group % 16 == 0, k 16-aligned), and the single possible 8-wide tail
// (K % 16 == 8) is handled by one v1-style stripe. Restricted to m <= 4,
// where the unpack cost is amortised over the fewest rows and the FMA-chain
// bottleneck bites hardest; m > 4 keeps v1 byte-for-byte. Dispatch guards
// (K % 16, group % 16, m) fall back to v1 when any is unmet.
template <int M, typename OUT>
__global__ void __launch_bounds__(256)
mtp_int4_gemm_kernel_v2
(
    const half* __restrict__ x,
    const uint8_t* __restrict__ w4,
    const half* __restrict__ scale,
    OUT* __restrict__ out,
    int N,
    int K,
    int group_size
)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * 8 + warp;
    if (n >= N) return;
    const uint8_t* wrow = w4 + (long)n * (K >> 1);
    const int ng = K / group_size;
    float total[M];
    #pragma unroll
    for (int m = 0; m < M; m++) total[m] = 0.0f;

    // Group index, advanced incrementally: a per-stripe integer division
    // (k / group_size) costs ~20 cycles and runs once per stripe per lane,
    // while the stripe loop itself is only a few dozen instructions.
    // When group_size divides 512 (32/128/256 -- every real int4 group)
    // the index advances by a constant; otherwise fall back to division.
    const bool gs_divides_step = (512 % group_size == 0);
    const int gs_step = gs_divides_step ? (512 / group_size) : 0;
    int gi = (lane * 16) / group_size;
    int k;
    for (k = lane * 16; k + 16 <= K; k += 512)
    {
        const uint64_t wv = *(const uint64_t*)(wrow + (k >> 1));
        const float gs = __half2float(scale[(long)n * ng + gi]);
        if (gs_divides_step) gi += gs_step;
        else gi = (k + 512) / group_size;
        float w[16];
        #pragma unroll
        for (int b = 0; b < 8; b++)
        {
            const uint32_t byte = (uint32_t)((wv >> (8 * b)) & 0xffu);
            const int lo = (int)(byte & 0xfu);
            const int hi = (int)(byte >> 4);
            w[2 * b]     = (float)sign_extend4(lo);
            w[2 * b + 1] = (float)sign_extend4(hi);
        }
        #pragma unroll
        for (int m = 0; m < M; m++)
        {
            const half2* xh = (const half2*)(x + (long)m * K + k);
            float a0 = 0.0f, a1 = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; j++)
            {
                const float2 xf = __half22float2(xh[j]);
                a0 = fmaf(xf.x, w[2 * j], a0);
                a1 = fmaf(xf.y, w[2 * j + 1], a1);
            }
            total[m] += (a0 + a1) * gs;
        }
    }
    if (k < K)
    {
        // K % 16 == 8: exactly one 8-weight tail stripe for this lane.
        const uint32_t wv = *(const uint32_t*)(wrow + (k >> 1));
        const float gs = __half2float(scale[(long)n * ng + (k / group_size)]);
        float w[8];
        #pragma unroll
        for (int b = 0; b < 4; b++)
        {
            const uint32_t byte = (wv >> (8 * b)) & 0xffu;
            const int lo = (int)(byte & 0xfu);
            const int hi = (int)(byte >> 4);
            w[2 * b]     = (float)sign_extend4(lo);
            w[2 * b + 1] = (float)sign_extend4(hi);
        }
        #pragma unroll
        for (int m = 0; m < M; m++)
        {
            const half2* xh = (const half2*)(x + (long)m * K + k);
            float a0 = 0.0f, a1 = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; j++)
            {
                const float2 xf = __half22float2(xh[j]);
                a0 = fmaf(xf.x, w[2 * j], a0);
                a1 = fmaf(xf.y, w[2 * j + 1], a1);
            }
            total[m] += (a0 + a1) * gs;
        }
    }

    #pragma unroll
    for (int m = 0; m < M; m++)
    {
        float s = total[m];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            s += __shfl_xor_sync(0xffffffffu, s, off);
        if (lane == 0)
        {
            if constexpr (sizeof(OUT) == 4) out[(long)m * N + n] = s;
            else out[(long)m * N + n] = __float2half(s);
        }
    }
}

// Default ON (user order 2026-12-23): the v2 kernel is the draft default
// for eligible shapes (m <= 4, K % 16 == 0, group % 16 == 0); everything
// else keeps v1 byte-for-byte. Opt out explicitly with
// EXL2_MTP_INT4_V2=0 / false / off / no. Read once.
static bool mtp_int4_v2_enabled()
{
    static const bool on = []() {
        const char* v = std::getenv("EXL2_MTP_INT4_V2");
        bool on = true;
        if (v)
            on = !(std::strcmp(v, "0") == 0 || std::strcmp(v, "false") == 0 ||
                   std::strcmp(v, "off") == 0 || std::strcmp(v, "no") == 0);
        if (on)
            std::fprintf(stderr, "[mtp_int4] EXL2_MTP_INT4_V2=1 (default): v2 kernel enabled for m<=4, K%%16==0, group%%16==0\n");
        return on;
    }();
    return on;
}

template <typename OUT>
void mtp_int4_gemm_cuda_t
(
    const half* x,
    const uint8_t* w4,
    const half* scale,
    OUT* out,
    int m,
    int N,
    int K,
    int group_size,
    cudaStream_t stream
)
{
    dim3 grid((N + 7) / 8);
    if (mtp_int4_v2_enabled() && m >= 1 && m <= 4 && K % 16 == 0 && group_size % 16 == 0)
    {
        switch (m)
        {
            case 1: mtp_int4_gemm_kernel_v2<1, OUT><<<grid, 256, 0, stream>>>(x, w4, scale, out, N, K, group_size); break;
            case 2: mtp_int4_gemm_kernel_v2<2, OUT><<<grid, 256, 0, stream>>>(x, w4, scale, out, N, K, group_size); break;
            case 3: mtp_int4_gemm_kernel_v2<3, OUT><<<grid, 256, 0, stream>>>(x, w4, scale, out, N, K, group_size); break;
            case 4: mtp_int4_gemm_kernel_v2<4, OUT><<<grid, 256, 0, stream>>>(x, w4, scale, out, N, K, group_size); break;
        }
        return;
    }
    switch (m)
    {
        case 1: mtp_int4_gemm_kernel<1, OUT><<<grid, 256, 0, stream>>>(x, w4, scale, out, N, K, group_size); break;
        case 2: mtp_int4_gemm_kernel<2, OUT><<<grid, 256, 0, stream>>>(x, w4, scale, out, N, K, group_size); break;
        case 3: mtp_int4_gemm_kernel<3, OUT><<<grid, 256, 0, stream>>>(x, w4, scale, out, N, K, group_size); break;
        case 4: mtp_int4_gemm_kernel<4, OUT><<<grid, 256, 0, stream>>>(x, w4, scale, out, N, K, group_size); break;
        case 5: mtp_int4_gemm_kernel<5, OUT><<<grid, 256, 0, stream>>>(x, w4, scale, out, N, K, group_size); break;
        case 6: mtp_int4_gemm_kernel<6, OUT><<<grid, 256, 0, stream>>>(x, w4, scale, out, N, K, group_size); break;
        case 7: mtp_int4_gemm_kernel<7, OUT><<<grid, 256, 0, stream>>>(x, w4, scale, out, N, K, group_size); break;
        case 8: mtp_int4_gemm_kernel<8, OUT><<<grid, 256, 0, stream>>>(x, w4, scale, out, N, K, group_size); break;
        case 9: mtp_int4_gemm_kernel<9, OUT><<<grid, 256, 0, stream>>>(x, w4, scale, out, N, K, group_size); break;
        case 10: mtp_int4_gemm_kernel<10, OUT><<<grid, 256, 0, stream>>>(x, w4, scale, out, N, K, group_size); break;
        case 11: mtp_int4_gemm_kernel<11, OUT><<<grid, 256, 0, stream>>>(x, w4, scale, out, N, K, group_size); break;
        case 12: mtp_int4_gemm_kernel<12, OUT><<<grid, 256, 0, stream>>>(x, w4, scale, out, N, K, group_size); break;
        case 13: mtp_int4_gemm_kernel<13, OUT><<<grid, 256, 0, stream>>>(x, w4, scale, out, N, K, group_size); break;
        case 14: mtp_int4_gemm_kernel<14, OUT><<<grid, 256, 0, stream>>>(x, w4, scale, out, N, K, group_size); break;
        case 15: mtp_int4_gemm_kernel<15, OUT><<<grid, 256, 0, stream>>>(x, w4, scale, out, N, K, group_size); break;
        case 16: mtp_int4_gemm_kernel<16, OUT><<<grid, 256, 0, stream>>>(x, w4, scale, out, N, K, group_size); break;
        default: break;
    }
}

template void mtp_int4_gemm_cuda_t<half>(const half*, const uint8_t*, const half*, half*, int, int, int, int, cudaStream_t);
template void mtp_int4_gemm_cuda_t<float>(const half*, const uint8_t*, const half*, float*, int, int, int, int, cudaStream_t);

void mtp_int4_gemm_cuda
(
    const half* x, const uint8_t* w4, const half* scale, half* out,
    int m, int N, int K, int group_size, cudaStream_t stream
)
{
    mtp_int4_gemm_cuda_t<half>(x, w4, scale, out, m, N, K, group_size, stream);
}

// fp32-output variant for TP row-parallel partials (no fp16 rounding before allreduce).
void mtp_int4_gemm_cuda_f32
(
    const half* x, const uint8_t* w4, const half* scale, float* out,
    int m, int N, int K, int group_size, cudaStream_t stream
)
{
    mtp_int4_gemm_cuda_t<float>(x, w4, scale, out, m, N, K, group_size, stream);
}
