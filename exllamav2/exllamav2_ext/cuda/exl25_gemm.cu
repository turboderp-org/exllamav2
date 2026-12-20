// EXL2.5 fast-lane dispatch + activation transform (reconstruct/cuBLAS path).

#include "exl25_gemm.cuh"
#include "exl25_gemm_tc.cuh"
#include "exl25_transform.cuh"
#include "q_matrix.cuh"
#include "util.cuh"
#include "graph.cuh"

#include <mutex>
#include <unordered_map>
#include <unordered_set>

#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGuard.h>

// EXL2.5 tensor-core dot gate (EXL2_EXL25_TC, default ON per user directive
// 2026-12-09; =0 kill switch restores the hfma2 lane). m >= 16 ONLY: same-session
// A/B on sm86 @200W measured TC 0.3-0.7x at m=4 and ~coin-flip at m=8 (the MMA's
// fixed 16-row M-tile + B-tile smem stores cost more than an exact-m hfma2 dot),
// but 1.2-1.6x at m=16 on the large projections. m < 16 stays on the hfma2 lane.
// exl25_tc_enable overrides for in-process A/B; env initializes on first dispatch.
static int exl25_tc_state = -1;

void exl25_tc_enable(int v) { exl25_tc_state = v ? 1 : 0; }

static inline int exl25_tc_gate()
{
    if (exl25_tc_state < 0)
    {
        const char* e = getenv("EXL2_EXL25_TC");
        exl25_tc_state = (e && atoi(e) == 0) ? 0 : 1;
    }
    return exl25_tc_state;
}

// kn=256 TC kernels need >48KB dynamic smem (sm86 opt-in). Set once per (device, kernel)
// at first dispatch -- load-time warmup is eager, so the attribute is in place before any
// graph capture; the call itself is host-side immediate (not a stream op).
//
// cudaFuncSetAttribute is PER-DEVICE: the "already set" cache MUST be keyed by device as
// well as kernel pointer. Under multi-GPU quantization (convert.py -d 0,1,2,3) a worker on
// device N must set the attribute on device N even if another device already set it for the
// same kernel; keying by kernel pointer alone skips the call on device N and the >48KB
// dyn-smem launch then fails there with cudaErrorInvalidValue (Muse-Glimmer 6bpw quant:
// attention passed on the device that set it, MLP down_proj crashed on a different device).
static bool exl25_tc_ensure_smem(fp_exl25_gemm_kernel kernel, int bytes)
{
    if (bytes <= 48 * 1024) return true;
    static std::mutex mu;
    static std::unordered_map<int, std::unordered_set<const void*>> done;
    std::lock_guard<std::mutex> lock(mu);
    int dev = 0;
    cudaGetDevice(&dev);
    const void* kptr = (const void*) kernel;
    auto& s = done[dev];
    if (s.count(kptr)) return true;
    cudaError_t err = cudaFuncSetAttribute(kptr, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    if (err != cudaSuccess)
    {
        fprintf(stderr, " ## EXL2.5 TC smem attribute failed (%d B): %s -- falling back to hfma2 lane\n",
                bytes, cudaGetErrorString(err));
        return false;
    }
    s.insert(kptr);
    return true;
}

// Eligibility: returns the k-block size to use, or 0 to fall back to the legacy EXL2
// kernel (uniform tensors keep q_groups/q_group_map, so the legacy path stays correct).
int exl25_serve_kn(const QMatrix* b, int size_m, int size_n, int size_k)
{
    // Kill switch / A/B gate: EXL2_EXL25=0 serves PLAIN uniform tensors with the legacy
    // kernel (they keep valid q_groups/q_group_map, so legacy is correct, just slower).
    // had/awq tensors are exempt: legacy cannot apply the activation transform, so they
    // always take the fast lane regardless of the gate.
    static int enabled = -1;
    if (enabled < 0) { const char* e = getenv("EXL2_EXL25"); enabled = (e && atoi(e) == 0) ? 0 : 1; }
    if (!enabled && !b->had_k && !b->cuda_awq_scale) return 0;

    if (b->is_gptq || b->exl25_bits == 0) return 0;
    int bits = b->exl25_bits;
    if (bits < 2 || bits > 8 || bits == 7) return 0;
    int gs = b->exl25_groupsize;
    if (gs < 32 || gs > 256 || gs % 32 != 0) return 0;
    if (size_k % gs != 0) return 0;
    if (b->had_k != 0 && b->had_k != 128) return 0;
    if (b->had_k && size_k % 128 != 0) return 0;

    bool ok128 = (size_k % 128 == 0) && gs <= 128;
    bool ok256 = (size_k % 256 == 0) && gs <= 256;
    if (b->had_k) { /* both >= 128, fine */ }
    if (!ok128 && !ok256) return 0;
    if (!ok256) return 128;
    if (!ok128) return 256;

    // Occupancy heuristic: prefer 128 when the 256-grid would underfill the GPU
    // (decode m=1, narrow n), 256 when there is already enough parallelism (less
    // preload/scale overhead per weight).
    int blocks256 = DIVIDE(size_n, 1024) * (size_k / 256);
    int target = 164;  // ~2 waves on 82-SM Ampere
    if (blocks256 < target) return 128;
    return 256;
}

void exl25_gemm_cuda_part
(
    cudaStream_t stream,
    const half* a,
    QMatrix* b,
    half* c,
    int size_m,
    int size_n,
    int size_k,
    int m_count,
    bool clear,
    const half* r_weights,
    int r_weights_stride,
    bool mul_r_weights,
    Graph* graph,
    int label,
    int kn,
    bool pre_tf
)
{
    fp_exl25_gemm_kernel kernel = NULL;
    int dyn_smem = 0;
    if (exl25_tc_gate() && m_count >= 16)
    {
        kernel = pick_exl25_tc_kernel(b->exl25_bits, m_count, kn, r_weights != NULL, mul_r_weights, &dyn_smem);
        if (kernel && !exl25_tc_ensure_smem(kernel, dyn_smem)) kernel = NULL;
    }
    if (!kernel)
    {
        kernel = pick_exl25_kernel(b->exl25_bits, m_count, kn, r_weights != NULL, mul_r_weights);
        dyn_smem = 0;
    }
    if (!kernel) return;

    dim3 blockDim, gridDim;
    blockDim.x = kn;
    blockDim.y = 1;
    blockDim.z = 1;
    gridDim.x = DIVIDE(size_n, kn * 4);
    gridDim.y = DIVIDE(size_m, m_count);
    gridDim.z = DIVIDE(size_k, kn);

    kernel<<<gridDim, blockDim, dyn_smem, stream>>>
    (
        a,
        b->cuda_q_weight,
        b->cuda_q_scale,
        b->cuda_q_scale_max,
        c,
        size_m,
        size_n,
        size_k,
        b->exl25_groupsize,
        pre_tf ? NULL : b->cuda_awq_scale,
        pre_tf ? 0 : b->had_k,
        clear,
        r_weights,
        r_weights_stride
    );
    if (graph) graph->attach_label(stream, label, 3 /* GEMM_EXL2 */);
}

// ---- activation transform (awq inverse-scale + Hadamard butterfly), out-of-place ----
//
// Used by the reconstruct+cuBLAS path (m > MAX_Q_GEMM_ROWS prefill): cuBLAS must see
// (a * S^-1 * H) to match the pre-rotated stored weights. The small-m fast lane does the
// same transform in-kernel on the shared-memory preload.

__global__ void exl25_transform_kernel
(
    const half* __restrict__ a,
    half* __restrict__ out,
    int size_k,
    const half* __restrict__ awq_scale,
    int had_k
)
{
    // fp32 intermediates: real Gemma-4 activations carry ~3000-magnitude outlier
    // channels; butterfly PARTIAL sums (up to 128 aligned terms, AWQ can amplify
    // small channels 4x) overflow fp16's 65504 even when the final sums fit.
    // fp16 stages produced inf -> inf-inf = NaN -> gibberish decode.
    __shared__ float sh[128];
    int t = threadIdx.x;
    int idx = blockIdx.y * size_k + blockIdx.x * 128 + t;

    float v = __half2float(a[idx]);
    if (awq_scale) v *= __half2float(awq_scale[blockIdx.x * 128 + t]);
    sh[t] = v;
    __syncthreads();

    if (had_k)
    {
        #pragma unroll
        for (int h = 1; h < 128; h <<= 1)
        {
            float x = sh[t];
            float y = sh[t ^ h];
            __syncthreads();
            sh[t] = (t & h) ? (y - x) : (x + y);
            __syncthreads();
        }
    }
    out[idx] = __float2half_rn(sh[t]);
}

// Grow-only per-device scratch (process lifetime; eager prefill path only -- never
// allocated under graph capture: the fork's graphs stay <= MAX_Q_GEMM_ROWS rows, which
// take the in-kernel-transform lane).
static std::mutex exl25_scratch_mutex;
static std::unordered_map<int, std::pair<half*, size_t>> exl25_scratch;

half* exl25_get_scratch(int device, size_t numel)
{
    std::lock_guard<std::mutex> lock(exl25_scratch_mutex);
    auto it = exl25_scratch.find(device);
    if (it != exl25_scratch.end() && it->second.second >= numel) return it->second.first;

    cudaStream_t stream = NULL;
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    cudaStreamIsCapturing(stream, &cs);
    if (cs != cudaStreamCaptureStatusNone)
    {
        fprintf(stderr, " ## EXL2.5 transform scratch growth under graph capture (m > %d captured?) -- refusing\n", MAX_Q_GEMM_ROWS);
        return NULL;
    }

    // Allocate through PyTorch's caching allocator, NOT raw cudaMalloc. A raw
    // cudaMalloc scratch lives outside the allocator's pool and can land on memory
    // the allocator hands to a live tensor (e.g. the DFlash drafter's ~1.4 GB of
    // post-load allocations on cuda:0): the m>32 reconstruct+cuBLAS lane then reads
    // corrupted transformed activations -> garbled prefill logits. Sharing the pool
    // means the held scratch can never overlap a live tensor. (Muse-Glimmer BUG #4.)
    half* ptr = NULL;
    {
        c10::cuda::CUDAGuard guard(device);
        ptr = (half*) c10::cuda::CUDACachingAllocator::raw_alloc(numel * sizeof(half));
    }
    if (!ptr)
    {
        fprintf(stderr, " ## EXL2.5 transform scratch alloc failed\n");
        return NULL;
    }
    if (it != exl25_scratch.end()) c10::cuda::CUDACachingAllocator::raw_delete(it->second.first);
    exl25_scratch[device] = { ptr, numel };
    return ptr;
}

void exl25_transform_a
(
    cudaStream_t stream,
    const half* a,
    half* out,
    int size_m,
    int size_k,
    const half* awq_scale,
    int had_k
)
{
    dim3 blockDim(128), gridDim(size_k / 128, size_m);
    exl25_transform_kernel<<<gridDim, blockDim, 0, stream>>>(a, out, size_k, awq_scale, had_k);
}

