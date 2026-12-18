#ifndef _kvq_cuh
#define _kvq_cuh

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>

// Generic quantized KV (per-side precision): K and V are quantized INDEPENDENTLY
// to 16 (fp16), 8 (int8), 6 (q6) or 4 (int4) bits with symmetric per-group fp16
// scales. Storage layout per (batch, token, kv_head) is one contiguous stripe:
//
//   bits 16 : half   [hd]          (no scale tensor)
//   bits  8 : int8   [hd]          (identical to the legacy INT8-primary layout)
//   bits  6 : uint8  [hd * 3 / 4]  four signed 6-bit values (-31..31) per 3 bytes
//   bits  4 : uint8  [hd / 2]      two signed nibbles (-7..7) per byte, low = even dim
//
// The 6-bit packing is byte-for-byte the mtp_q6 weight convention; the 4-bit
// packing is the mtp_int4 convention. Scales are fp16, one per (token, head,
// group) -- group_size 0 means one scale per (token, head).
//
// The tensor dtype + last-dim size carry the precision, so clone / offload / IPC
// / gather paths move the data without plumbing a separate mode flag.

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
);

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
);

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
);

// Split-KV attention over quantized K/V (decode q_len=1 AND verify q_len>1).
// Same buffer contract as int8_attn_fast / int8_decode: device-side kv_len
// frontier, caller-owned persistent partials, optional logical->physical row_map.
// `window` > 0 restricts each row to its last `window` keys (sliding-window rings).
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
);

#endif
