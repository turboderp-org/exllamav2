#ifndef EXT_P2P_H
#define EXT_P2P_H

#include <torch/extension.h>
#include <pybind11/pybind11.h>
#include <cstdint>
#include <string>

bool p2p_enable_peer_access(int64_t rank, int64_t world);
// py::bytes, NOT std::string: pybind UTF-8-decodes std::string returns into str,
// which raises on the raw binary cudaIpcMemHandle_t.
pybind11::bytes p2p_ipc_handle(torch::Tensor arena);
int64_t p2p_ipc_open(const std::string& handle);
torch::Tensor p2p_wrap_ptr(int64_t ptr, std::vector<int64_t> shape, torch::Tensor exemplar);

// Allocate an IPC-exportable arena via raw cudaMalloc (NOT the torch caching
// allocator). cudaIpcGetMemHandle requires the exact cudaMalloc base pointer; a
// torch.empty arena allocated late (e.g. the bulk-P2P large arena during prefill,
// after the DFlash drafter has fragmented the pool) can be sub-allocated inside a
// caching-allocator segment, so its data_ptr is not a base pointer and IPC export
// fails or maps the wrong region. Raw cudaMalloc guarantees a base pointer; the
// returned uint8 tensor owns the memory (cudaFree on destruction).
torch::Tensor p2p_alloc_arena(int64_t nbytes, torch::Tensor exemplar);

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
);

void p2p_barrier
(
    int64_t arena_ptr,
    int64_t peer_ptrs_ptr,
    int64_t acks_off,
    int64_t counter_off,
    int64_t world,
    int64_t rank
);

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
);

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
);

// Bulk one-sided P2P copy (copy-engine DMA over IPC-mapped peer memory), on the
// current stream. Stream-ordered on the SENDER; cross-rank completion is proven
// by the caller's flag rendezvous afterwards. dst/src may live on different
// devices (peer access enabled).
void p2p_memcpy(int64_t dst_ptr, int64_t src_ptr, int64_t bytes);

// Strided bulk P2P copy (row-interleaved allgather / reduce-scatter layouts):
// height rows of width bytes, dst pitch dpitch, src pitch spitch. One copy-engine
// call per peer; the 1-D contiguous rank-major layout is WRONG for rows > 1.
void p2p_memcpy2d(int64_t dst_ptr, int64_t dpitch, int64_t src_ptr, int64_t spitch,
                  int64_t width, int64_t height);

// Release an IPC-opened peer mapping (large-arena growth frees old regions).
void p2p_ipc_close(int64_t ptr);

#endif