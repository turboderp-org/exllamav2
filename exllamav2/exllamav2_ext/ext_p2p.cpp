#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <cstring>

#include "ext_p2p.h"
#include "cuda/p2p.cuh"

// Returns true only if THIS device can peer-access every other device in the
// group. The Python side MIN-allreduces the result so the whole group agrees
// before any P2P kernel runs; any failure -> NCCL fallback.
bool p2p_enable_peer_access(int64_t rank, int64_t world)
{
    const c10::cuda::CUDAGuard guard((c10::DeviceIndex)rank);
    for (int p = 0; p < (int)world; p++)
    {
        if (p == (int)rank) continue;
        int can = 0;
        cudaError_t e = cudaDeviceCanAccessPeer(&can, (int)rank, p);
        if (e != cudaSuccess || !can) return false;
        e = cudaDeviceEnablePeerAccess(p, 0);
        if (e != cudaSuccess && e != cudaErrorPeerAccessAlreadyEnabled) return false;
        if (e == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
    }
    return true;
}

// CUDA IPC (cudaIpcGetMemHandle/OpenMemHandle) is Linux-only. On Windows the MP/TP
// path is unavailable anyway (NCCL), so these are stubs that raise if ever reached;
// the guard keeps the extension linkable with MSVC. Linux code is unchanged.
pybind11::bytes p2p_ipc_handle(torch::Tensor arena)
{
#ifdef _WIN32
    TORCH_CHECK(false, "p2p_ipc_handle: CUDA IPC P2P is Linux-only (MP/TP unsupported on Windows)");
    return {};
#else
    TORCH_CHECK(arena.is_cuda() && arena.is_contiguous());
    const c10::cuda::CUDAGuard guard(arena.device());
    cudaIpcMemHandle_t h;
    cudaError_t e = cudaIpcGetMemHandle(&h, arena.data_ptr());
    TORCH_CHECK(e == cudaSuccess, "cudaIpcGetMemHandle failed: ", cudaGetErrorString(e));
    return pybind11::bytes((const char*)&h, sizeof(h));
#endif
}

int64_t p2p_ipc_open(const std::string& handle)
{
#ifdef _WIN32
    TORCH_CHECK(false, "p2p_ipc_open: CUDA IPC P2P is Linux-only (MP/TP unsupported on Windows)");
    return 0;
#else
    TORCH_CHECK(handle.size() == sizeof(cudaIpcMemHandle_t));
    cudaIpcMemHandle_t h;
    std::memcpy(&h, handle.data(), sizeof(h));
    void* ptr = nullptr;
    cudaError_t e = cudaIpcOpenMemHandle(&ptr, h, cudaIpcMemLazyEnablePeerAccess);
    TORCH_CHECK(e == cudaSuccess, "cudaIpcOpenMemHandle failed: ", cudaGetErrorString(e));
    return (int64_t)ptr;
#endif
}

// Wrap an IPC-opened peer pointer as a CUDA tensor WITHOUT copying (no-op deleter:
// the memory is owned by the peer process). Lets the master attend peer KV in place
// via P2P (graph-safe int8_decode / FI read the data_ptr). exemplar supplies dtype+device.
//
// torch::from_blob is unusable here: it queries cudaPointerGetAttributes and rejects
// the wrap because an IPC-opened pointer reports its ORIGIN device (the peer's GPU),
// not the accessing device. The memory IS validly mapped for access from the master
// device (cudaIpcOpenMemHandle + peer access), so we build the Storage with an explicit
// DataPtr that trusts the exemplar (master) device and labels the tensor accordingly.
torch::Tensor p2p_wrap_ptr(int64_t ptr, std::vector<int64_t> shape, torch::Tensor exemplar)
{
#ifdef _WIN32
    TORCH_CHECK(false, "p2p_wrap_ptr: CUDA IPC P2P is Linux-only");
    return {};
#else
    auto dev = exemplar.device();
    auto dt = exemplar.scalar_type();
    int64_t nbytes = c10::elementSize(dt);
    for (auto s : shape) nbytes *= s;
    auto storage = c10::Storage(c10::Storage::use_byte_size_t(), nbytes,
                                at::DataPtr((void*)ptr, (void*)ptr, [](void*){}, dev),
                                /*allocator=*/nullptr, /*resizable=*/false);
    auto t = at::empty({0}, torch::TensorOptions().device(dev).dtype(dt));
    t.set_(storage, /*storage_offset=*/0, shape, /*strides=*/{});
    return t;
#endif
}

torch::Tensor p2p_alloc_arena(int64_t nbytes, torch::Tensor exemplar)
{
#ifdef _WIN32
    TORCH_CHECK(false, "p2p_alloc_arena: CUDA IPC P2P is Linux-only");
    return {};
#else
    auto dev = exemplar.device();
    const c10::cuda::CUDAGuard guard(dev);
    void* ptr = nullptr;
    cudaError_t e = cudaMalloc(&ptr, (size_t)nbytes);
    TORCH_CHECK(e == cudaSuccess, "p2p_alloc_arena cudaMalloc failed: ", cudaGetErrorString(e));
    auto storage = c10::Storage(c10::Storage::use_byte_size_t(), nbytes,
                                at::DataPtr(ptr, ptr, [](void* p){ cudaFree(p); }, dev),
                                /*allocator=*/nullptr, /*resizable=*/false);
    auto t = at::empty({0}, torch::TensorOptions().device(dev).dtype(torch::kUInt8));
    t.set_(storage, /*storage_offset=*/0, {nbytes}, /*strides=*/{});
    return t;
#endif
}

void p2p_allgather
(
    int64_t arena_ptr,
    int64_t peer_ptrs_ptr,
    int64_t shard_ptr,
    int64_t slot_off,
    int64_t shard_bytes,
    int64_t row_bytes,
    int64_t world,
    int64_t rank,
    int64_t flags_off,
    int64_t acks_off,
    int64_t counter_off,
    int64_t wait_ack,
    int64_t layout_ptr
)
{
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    p2p_allgather_cuda
    (
        (char*)arena_ptr,
        (const int64_t*)peer_ptrs_ptr,
        (const char*)shard_ptr,
        (int)slot_off,
        (int)shard_bytes,
        (int)row_bytes,
        (int)world,
        (int)rank,
        (int)flags_off,
        (int)acks_off,
        (int)counter_off,
        (int)wait_ack,
        (const int*)layout_ptr,
        stream
    );
}

void p2p_barrier
(
    int64_t arena_ptr,
    int64_t peer_ptrs_ptr,
    int64_t acks_off,
    int64_t counter_off,
    int64_t world,
    int64_t rank
)
{
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    p2p_barrier_cuda
    (
        (char*)arena_ptr,
        (const int64_t*)peer_ptrs_ptr,
        (int)acks_off,
        (int)counter_off,
        (int)world,
        (int)rank,
        stream
    );
}

void p2p_ag_norm_res
(
    int64_t arena_ptr,
    int64_t peer_ptrs_ptr,
    int64_t shard_ptr,
    int64_t slot_off,
    int64_t shard_bytes,
    int64_t row_bytes,
    int64_t world,
    int64_t rank,
    int64_t flags_off,
    int64_t acks_off,
    int64_t counter_off,
    int64_t wait_ack,
    torch::Tensor weight,
    torch::Tensor residual,
    torch::Tensor out,
    int64_t rows,
    int64_t hidden,
    double eps,
    int64_t layout_ptr
)
{
    TORCH_CHECK(weight.is_cuda() && weight.dtype() == torch::kHalf
                && residual.dtype() == torch::kHalf && out.dtype() == torch::kHalf,
                "p2p_ag_norm_res: weight/residual/out must be CUDA fp16");
    TORCH_CHECK(weight.is_contiguous() && residual.is_contiguous() && out.is_contiguous(),
                "p2p_ag_norm_res: weight/residual/out must be contiguous");
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    p2p_ag_norm_res_cuda
    (
        (char*)arena_ptr,
        (const int64_t*)peer_ptrs_ptr,
        (const char*)shard_ptr,
        (int)slot_off,
        (int)shard_bytes,
        (int)row_bytes,
        (int)world,
        (int)rank,
        (int)flags_off,
        (int)acks_off,
        (int)counter_off,
        (int)wait_ack,
        weight.data_ptr(),
        residual.data_ptr(),
        out.data_ptr(),
        (int)rows,
        (int)hidden,
        (float)eps,
        (const int*)layout_ptr,
        stream
    );
}

void p2p_allreduce
(
    int64_t arena_ptr,
    int64_t peer_ptrs_ptr,
    int64_t data_ptr,
    int64_t ar_off,
    int64_t ar_slot_elems,
    int64_t elems,
    int64_t world,
    int64_t rank,
    int64_t flags_off,
    int64_t acks_off,
    int64_t counter_off,
    int64_t dtype,
    int64_t wait_ack
)
{
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    p2p_allreduce_cuda
    (
        (char*)arena_ptr,
        (const int64_t*)peer_ptrs_ptr,
        (void*)data_ptr,
        (int)ar_off,
        (int)ar_slot_elems,
        (int)elems,
        (int)world,
        (int)rank,
        (int)flags_off,
        (int)acks_off,
        (int)counter_off,
        (int)dtype,
        (int)wait_ack,
        stream
    );
}

void p2p_memcpy(int64_t dst_ptr, int64_t src_ptr, int64_t bytes)
{
    if (bytes <= 0) return;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    cudaError_t e = cudaMemcpyAsync((void*)dst_ptr, (const void*)src_ptr,
                                    (size_t)bytes, cudaMemcpyDeviceToDevice, stream);
    TORCH_CHECK(e == cudaSuccess, "p2p_memcpy failed: ", cudaGetErrorString(e));
}

void p2p_memcpy2d(int64_t dst_ptr, int64_t dpitch, int64_t src_ptr, int64_t spitch,
                  int64_t width, int64_t height)
{
    if (width <= 0 || height <= 0) return;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    cudaError_t e = cudaMemcpy2DAsync((void*)dst_ptr, (size_t)dpitch,
                                      (const void*)src_ptr, (size_t)spitch,
                                      (size_t)width, (size_t)height,
                                      cudaMemcpyDeviceToDevice, stream);
    TORCH_CHECK(e == cudaSuccess, "p2p_memcpy2d failed: ", cudaGetErrorString(e));
}

void p2p_ipc_close(int64_t ptr)
{
#ifdef _WIN32
    TORCH_CHECK(false, "p2p_ipc_close: CUDA IPC P2P is Linux-only");
#else
    if (!ptr) return;
    cudaError_t e = cudaIpcCloseMemHandle((void*)ptr);
    TORCH_CHECK(e == cudaSuccess, "p2p_ipc_close failed: ", cudaGetErrorString(e));
#endif
}