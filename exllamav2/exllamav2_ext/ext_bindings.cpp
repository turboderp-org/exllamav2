#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cstdio>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "ext_quant.h"
#include "ext_sampling.h"
#include "ext_stloader.h"
#include "ext_qmatrix.h"
#include "ext_qattn.h"
#include "ext_qmlp.h"
#include "ext_cache.h"
#include "ext_hadamard.h"
#include "ext_gemm.h"
#include "ext_norm.h"
#include "ext_rope.h"
#include "ext_element.h"
#include "ext_tp.h"
#include "ext_prefill.h"
#include "ext_verify.h"
#include "ext_p2p.h"
#include "ext_ngram.h"
#include "ext_gdn.h"

#include "cuda/cache.cuh"
#include "cuda/exl25_transform.cuh"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    // quant

    m.def("pack_rows_4", &pack_rows_4, "pack_rows_4");
    m.def("pack_columns", &pack_columns, "pack_columns");
    // Release the GIL for the quantization kernels: the multi-GPU quantizer
    // (conversion/schedule.py run_on_devices) runs one worker thread per device,
    // and the GPTQ recursion (quantize_range) is a long C++ loop of per-row CUDA
    // launches. Holding the GIL across it serialized the workers -> only one GPU
    // quantized at a time (round-robin). These are pure C++/ATen/CUDA calls with no
    // Python callback, so releasing the GIL lets the per-device recursions run
    // concurrently. pybind reacquires it on return / exception translation.
    m.def("quantize", &quantize, "quantize", py::call_guard<py::gil_scoped_release>());
    m.def("quantize_err", &quantize_err, "quantize_err", py::call_guard<py::gil_scoped_release>());
    m.def("quantize_range", &quantize_range, "quantize_range", py::call_guard<py::gil_scoped_release>());
    m.def("quantize_range_inplace", &quantize_range_inplace, "quantize_range_inplace", py::call_guard<py::gil_scoped_release>());
    m.def("sim_anneal", &sim_anneal, "sim_anneal");

    // sampling

    m.def("apply_rep_penalty", &apply_rep_penalty, "apply_rep_penalty");
    m.def("sample_basic", &sample_basic, "sample_basic");
    m.def("sample_probs", &sample_probs, "sample_probs");
    m.def("logit_filter_exclusive", &logit_filter_exclusive, "logit_filter_exclusive");
    m.def("fast_fill_cpu_ones_bool", &fast_fill_cpu_ones_bool, "fast_fill_cpu_ones_bool");
    m.def("fast_fadd_cpu", &fast_fadd_cpu, "fast_fadd_cpu");
    m.def("fast_copy_cpu", &fast_copy_cpu, "fast_copy_cpu");
    m.def("dump_profile_results", &dump_profile_results, "dump_profile_results");
    m.def("partial_strings_match", &partial_strings_match, "partial_strings_match");

    // safetensors/stloader

    m.def("stloader_read", &stloader_read, "stloader_read");
    m.def("tensor_remap", &tensor_remap, "tensor_remap");
    m.def("tensor_remap_4bit", &tensor_remap_4bit, "tensor_remap_4bit");

    // qmatrix

    m.def("make_q_matrix", &make_q_matrix, "make_q_matrix",
          py::arg("q_weight"), py::arg("q_perm"), py::arg("q_invperm"), py::arg("q_scale"),
          py::arg("q_scale_max"), py::arg("q_groups"), py::arg("q_group_map"),
          py::arg("gptq_qzeros"), py::arg("gptq_scales"), py::arg("gptq_g_idx"),
          py::arg("bias"), py::arg("temp_dq"), py::arg("max_dq_rows"),
          py::arg("awq_scale") = torch::Tensor(), py::arg("exl25_bits") = 0,
          py::arg("exl25_groupsize") = 0, py::arg("had_k") = 0);
    m.def("make_q_matrix_split", &make_q_matrix_split, "make_q_matrix_split",
          py::arg("q_weight"), py::arg("q_perm"), py::arg("q_invperm"), py::arg("q_scale"),
          py::arg("q_scale_max"), py::arg("q_groups"), py::arg("q_group_map"),
          py::arg("gptq_qzeros"), py::arg("gptq_scales"), py::arg("gptq_g_idx"),
          py::arg("bias"), py::arg("temp_dq"), py::arg("max_dq_rows"),
          py::arg("awq_scale") = torch::Tensor(), py::arg("exl25_bits") = 0,
          py::arg("exl25_groupsize") = 0, py::arg("had_k") = 0);
    m.def("free_q_matrix", &free_q_matrix, "free_q_matrix");
    m.def("prefill_hd512", &prefill_hd512, "prefill_hd512");
    m.def("verify_hd512", &verify_hd512, "verify_hd512");
    m.def("p2p_enable_peer_access", &p2p_enable_peer_access, "p2p_enable_peer_access");
    m.def("p2p_ipc_handle", &p2p_ipc_handle, "p2p_ipc_handle");
    m.def("p2p_ipc_open", &p2p_ipc_open, "p2p_ipc_open");
    m.def("p2p_wrap_ptr", &p2p_wrap_ptr, "p2p_wrap_ptr");
    m.def("p2p_alloc_arena", &p2p_alloc_arena, "p2p_alloc_arena");
    m.def("p2p_allgather", &p2p_allgather, "p2p_allgather");
    m.def("p2p_barrier", &p2p_barrier, "p2p_barrier");
    m.def("p2p_ag_norm_res", &p2p_ag_norm_res, "p2p_ag_norm_res");
    m.def("p2p_allreduce", &p2p_allreduce, "p2p_allreduce");
    m.def("p2p_memcpy", &p2p_memcpy, "p2p_memcpy");
    m.def("p2p_memcpy2d", &p2p_memcpy2d, "p2p_memcpy2d");
    m.def("p2p_ipc_close", &p2p_ipc_close, "p2p_ipc_close");
    m.def("reconstruct", &reconstruct, "reconstruct");
    m.def("gemm_half_q_half", &gemm_half_q_half, "gemm_half_q_half",
        py::arg("a"), py::arg("b"), py::arg("c"), py::arg("force_cuda"),
        py::arg("pre_transformed") = false);
    m.def("gemm_half_q_half_tp", &gemm_half_q_half_tp, "gemm_half_q_half_tp",
        py::arg("a"), py::arg("b"), py::arg("c"), py::arg("force_cuda"),
        py::arg("tp_context"), py::arg("t_device") = -1,
        py::arg("pre_transformed") = false);
    m.def("exl25_transform", &exl25_transform, "exl25_transform",
        py::arg("a"), py::arg("out"), py::arg("awq_scale"), py::arg("had_k"));
    m.def("exl25_tc_enable", &exl25_tc_enable, "exl25_tc_enable (EXL2_EXL25_TC gate override for A/B harness)");
    m.def("matrix_fp16_to_q4", &matrix_fp16_to_q4, "matrix_fp16_to_q4");
    m.def("matrix_q4_to_fp16", &matrix_q4_to_fp16, "matrix_q4_to_fp16");
    m.def("make_group_map", &make_group_map, "make_group_map");

    // EXL2.5 engram (hashed n-gram embedding tables)
    m.def("ngram_dequant_rows", &ngram_dequant_rows, "ngram_dequant_rows");

    // qattn

    m.def("make_q_attn", &make_q_attn, "make_q_attn");
    m.def("free_q_attn", &free_q_attn, "free_q_attn");
    m.def("q_attn_forward_1", &q_attn_forward_1, "q_attn_forward_1");
    m.def("q_attn_forward_2", &q_attn_forward_2, "q_attn_forward_2");
    m.def("q_attn_set_loras", &q_attn_set_loras, "q_attn_set_loras");
    m.def("tp_attn_forward_paged_", &tp_attn_forward_paged_, "tp_attn_forward_paged_");
    m.def("tp_attn_forward_", &tp_attn_forward_, "tp_attn_forward_");
    m.def("set_flash_attn_func", &set_flash_attn_func, "set_flash_attn_func");

    // qmlp

    m.def("make_q_mlp", &make_q_mlp, "make_q_mlp");
    m.def("mlp_act_mul_f32", &mlp_act_mul_f32, "mlp_act_mul_f32");
    m.def("free_q_mlp", &free_q_mlp, "free_q_mlp");
    m.def("make_q_moe_mlp", &make_q_moe_mlp, "make_q_moe_mlp");
    m.def("free_q_moe_mlp", &free_q_moe_mlp, "free_q_moe_mlp");
    m.def("q_mlp_forward_", &q_mlp_forward_, "q_mlp_forward_");
    m.def("q_mlp_set_loras", &q_mlp_set_loras, "q_mlp_set_loras");
    m.def("q_moe_mlp_forward_", &q_moe_mlp_forward_, "q_moe_mlp_forward_");
    m.def("make_q_nemo_moe", &make_q_nemo_moe, "make_q_nemo_moe");
    m.def("free_q_nemo_moe", &free_q_nemo_moe, "free_q_nemo_moe");
    m.def("q_nemo_moe_forward_", &q_nemo_moe_forward_, "q_nemo_moe_forward_");
    m.def("tp_mlp_forward_", &tp_mlp_forward_, "tp_mlp_forward_");
//    m.def("q_moe_mlp_set_loras", &q_moe_mlp_set_loras, "q_moe_mlp_set_loras");

    // cache

    m.def("fp16_to_fp8", &fp16_to_fp8, "fp16_to_fp8");
    m.def("fp8_to_fp16", &fp8_to_fp16, "fp8_to_fp16");
    m.def("fp16_to_q_kv", &fp16_to_q_kv, "fp16_to_q_kv");
    m.def("q_to_fp16_kv", &q_to_fp16_kv, "q_to_fp16_kv");
    m.def("count_match", &count_match, "count_match");
//    m.def("array_fp16_to_fp8_ref", &array_fp16_to_fp8_ref, "array_fp16_to_fp8_ref");
//    m.def("array_fp8_to_fp16_ref", &array_fp8_to_fp16_ref, "array_fp8_to_fp16_ref");
    m.def("cache_rotate", &cache_rotate, "cache_rotate");

    // hadamard

    m.def("had_paley", &had_paley, "had_paley");
    m.def("had_paley2", &had_paley2, "had_paley2");

    // gemm

    m.def("gemm_half_half_half", &gemm_half_half_half, "gemm_half_half_half");

    // norm

    m.def("rms_norm", &rms_norm, "rms_norm");
    m.def("rms_norm_", &rms_norm_, "rms_norm_");
    m.def("rms_norm_tp", &rms_norm_tp, "rms_norm_tp");
    m.def("layer_norm", &layer_norm, "layer_norm");
    m.def("layer_norm_", &layer_norm_, "layer_norm_");
    m.def("head_norm", &head_norm, "head_norm");
    m.def("head_norm_", &head_norm_, "head_norm_");

    // gdn

    m.def("gdn_recurrent_scan", &gdn_recurrent_scan, "gdn_recurrent_scan");

    // rope/mrope

    m.def("rope_", &rope_, "rope_");
    m.def("gen_mrope_pos_ids", &gen_mrope_pos_ids, "gen_mrope_pos_ids");

    // element

    m.def("softcap_", &softcap_, "softcap_");

    // tp

    m.def("make_tp_context", &make_tp_context, "make_tp_context");
    m.def("free_tp_context", &free_tp_context, "free_tp_context");
    m.def("tp_broadcast", &tp_broadcast, "tp_broadcast");
    m.def("tp_gather", &tp_gather, "tp_gather");
    m.def("tp_cross_device_barrier", &tp_cross_device_barrier, "tp_cross_device_barrier");
    m.def("tp_all_reduce", &tp_all_reduce, "tp_all_reduce");
    m.def("tp_graph_capture_begin", &tp_graph_capture_begin, "tp_graph_capture_begin");
    m.def("tp_graph_capture_end", &tp_graph_capture_end, "tp_graph_capture_end");
    m.def("tp_graph_launch", &tp_graph_launch, "tp_graph_launch");
    m.def("tp_graph_ready", &tp_graph_ready, "tp_graph_ready");
    m.def("tp_graph_capture_status", &tp_graph_capture_status, "tp_graph_capture_status");
    m.def("tp_set_capture_stream", &tp_set_capture_stream, "tp_set_capture_stream");
    m.def("tp_force_end_capture", &tp_force_end_capture, "tp_force_end_capture");
    m.def("tp_reset_counters", &tp_reset_counters, "tp_reset_counters");
    m.def("tp_raise_on_timeout", &tp_raise_on_timeout, "tp_raise_on_timeout");

    // cuda-graph-safe kv write (position from device memory)

    m.def("kv_write", &kv_write, "kv_write",
        py::arg("src_k"), py::arg("src_v"), py::arg("cache_k"), py::arg("cache_v"),
        py::arg("pos"), py::arg("batch_size"), py::arg("q_len"), py::arg("kv_heads"),
        py::arg("head_dim"), py::arg("row_map") = torch::Tensor());
    m.def("kv_write_paged", &kv_write_paged, "kv_write_paged",
        py::arg("src_k"), py::arg("src_v"), py::arg("cache_k"), py::arg("cache_v"),
        py::arg("pos"), py::arg("page_table"), py::arg("pt_stride"), py::arg("page_size"),
        py::arg("batch_size"), py::arg("q_len"), py::arg("kv_heads"),
        py::arg("head_dim"), py::arg("max_seq_len"));
    m.def("kv_quant_new_paged", &kv_quant_new_paged, "kv_quant_new_paged",
        py::arg("src_k"), py::arg("src_v"), py::arg("k_i8"), py::arg("v_i8"),
        py::arg("k_scale"), py::arg("v_scale"), py::arg("pos"), py::arg("page_table"),
        py::arg("pt_stride"), py::arg("page_size"),
        py::arg("batch_size"), py::arg("q_len"), py::arg("kv_heads"),
        py::arg("head_dim"), py::arg("max_seq_len"), py::arg("group_size") = 0);
    m.def("kv_quant_shadow", &kv_quant_shadow, "kv_quant_shadow",
        py::arg("cache_k"), py::arg("cache_v"), py::arg("k_i8"), py::arg("v_i8"),
        py::arg("k_scale"), py::arg("v_scale"), py::arg("pos"),
        py::arg("batch_size"), py::arg("q_len"), py::arg("kv_heads"),
        py::arg("head_dim"), py::arg("row_map") = torch::Tensor());
    m.def("int8_decode", &int8_decode, "int8_decode",
        py::arg("q"), py::arg("k_i8"), py::arg("v_i8"), py::arg("k_scale"), py::arg("v_scale"),
        py::arg("o"), py::arg("po"), py::arg("pl"), py::arg("kv_len_dev"),
        py::arg("batch_size"), py::arg("num_qo_heads"), py::arg("num_kv_heads"),
        py::arg("num_splits"), py::arg("sm_scale"), py::arg("head_dim"),
        py::arg("row_map") = torch::Tensor(), py::arg("group_size") = 0,
        py::arg("page_table") = torch::Tensor(), py::arg("pt_stride") = 0,
        py::arg("max_seq_len") = 0);
    m.def("mtp_int8_gemm", &mtp_int8_gemm, "mtp_int8_gemm",
        py::arg("x"), py::arg("w8"), py::arg("scale"), py::arg("group_size") = 0);
    m.def("mtp_int4_gemm", &mtp_int4_gemm, "mtp_int4_gemm",
        py::arg("x"), py::arg("w4"), py::arg("scale"), py::arg("group_size") = 32);
    m.def("mtp_q6_gemm", &mtp_q6_gemm, "mtp_q6_gemm",
        py::arg("x"), py::arg("w6"), py::arg("scale"), py::arg("group_size") = 32);
    m.def("mtp_int8_gemm_f32", &mtp_int8_gemm_f32, "mtp_int8_gemm_f32",
        py::arg("x"), py::arg("w8"), py::arg("scale"), py::arg("group_size") = 0);
    m.def("mtp_int4_gemm_f32", &mtp_int4_gemm_f32, "mtp_int4_gemm_f32",
        py::arg("x"), py::arg("w4"), py::arg("scale"), py::arg("group_size") = 32);
    m.def("mtp_q6_gemm_f32", &mtp_q6_gemm_f32, "mtp_q6_gemm_f32",
        py::arg("x"), py::arg("w6"), py::arg("scale"), py::arg("group_size") = 32);
    m.def("kv_quant_chunk", &kv_quant_chunk, "kv_quant_chunk",
        py::arg("src_k"), py::arg("src_v"), py::arg("k_i8"), py::arg("v_i8"),
        py::arg("k_scale"), py::arg("v_scale"), py::arg("dst_row"),
        py::arg("n"), py::arg("kv_heads"), py::arg("head_dim"), py::arg("group_size") = 0);
    m.def("int8_verify", &int8_verify, "int8_verify",
        py::arg("q"), py::arg("k_i8"), py::arg("v_i8"), py::arg("k_scale"), py::arg("v_scale"),
        py::arg("o"), py::arg("po"), py::arg("pl"), py::arg("kv_len_dev"),
        py::arg("batch_size"), py::arg("q_len"), py::arg("num_qo_heads"), py::arg("num_kv_heads"),
        py::arg("num_splits"), py::arg("sm_scale"), py::arg("head_dim"),
        py::arg("row_map") = torch::Tensor(), py::arg("group_size") = 0,
        py::arg("page_table") = torch::Tensor(), py::arg("pt_stride") = 0,
        py::arg("max_seq_len") = 0);
    m.def("int8_attn_fast", &int8_attn_fast, "int8_attn_fast",
        py::arg("q"), py::arg("k_i8"), py::arg("v_i8"), py::arg("k_scale"), py::arg("v_scale"),
        py::arg("o"), py::arg("po"), py::arg("pl"), py::arg("kv_len_dev"),
        py::arg("batch_size"), py::arg("q_len"), py::arg("num_qo_heads"), py::arg("num_kv_heads"),
        py::arg("num_splits"), py::arg("sm_scale"), py::arg("head_dim"),
        py::arg("row_map") = torch::Tensor(), py::arg("group_size") = 0,
        py::arg("page_table") = torch::Tensor(), py::arg("pt_stride") = 0,
        py::arg("max_seq_len") = 0);
    m.def("int8_attn_hmma", &int8_attn_hmma, "int8_attn_hmma",
        py::arg("q"), py::arg("k_i8"), py::arg("v_i8"), py::arg("k_scale"), py::arg("v_scale"),
        py::arg("o"), py::arg("po"), py::arg("pl"), py::arg("kv_len_dev"),
        py::arg("batch_size"), py::arg("q_len"), py::arg("num_qo_heads"), py::arg("num_kv_heads"),
        py::arg("num_splits"), py::arg("sm_scale"), py::arg("head_dim"),
        py::arg("row_map") = torch::Tensor(),
        py::arg("page_table") = torch::Tensor(), py::arg("pt_stride") = 0,
        py::arg("max_seq_len") = 0);
    m.def("int8_attn_fa2", &int8_attn_fa2, "int8_attn_fa2",
        py::arg("q"), py::arg("k_i8"), py::arg("v_i8"), py::arg("k_scale"), py::arg("v_scale"),
        py::arg("o"), py::arg("po"), py::arg("pl"), py::arg("kv_len_dev"),
        py::arg("batch_size"), py::arg("q_len"), py::arg("num_qo_heads"), py::arg("num_kv_heads"),
        py::arg("num_splits"), py::arg("sm_scale"), py::arg("head_dim"),
        py::arg("row_map") = torch::Tensor(), py::arg("group_size") = 0,
        py::arg("page_table") = torch::Tensor(), py::arg("pt_stride") = 0,
        py::arg("max_seq_len") = 0);
    m.def("kv_quant_new", &kv_quant_new, "kv_quant_new",
        py::arg("src_k"), py::arg("src_v"), py::arg("k_i8"), py::arg("v_i8"),
        py::arg("k_scale"), py::arg("v_scale"), py::arg("pos"),
        py::arg("batch_size"), py::arg("q_len"), py::arg("kv_heads"),
        py::arg("head_dim"), py::arg("row_map") = torch::Tensor(), py::arg("group_size") = 0);
    m.def("kv_dequant", &kv_dequant, "kv_dequant",
        py::arg("k_i8"), py::arg("v_i8"), py::arg("k_scale"), py::arg("v_scale"),
        py::arg("dst_k"), py::arg("dst_v"), py::arg("start"),
        py::arg("n"), py::arg("kv_heads"), py::arg("head_dim"), py::arg("group_size") = 0,
        py::arg("page_table") = torch::Tensor(), py::arg("pt_stride") = 0);
    m.def("kvq_quant_new", &kvq_quant_new, "kvq_quant_new",
        py::arg("src_k"), py::arg("src_v"), py::arg("kq"), py::arg("vq"),
        py::arg("k_scale"), py::arg("v_scale"), py::arg("pos"),
        py::arg("batch_size"), py::arg("q_len"), py::arg("kv_heads"),
        py::arg("head_dim"), py::arg("row_map") = torch::Tensor(),
        py::arg("page_table") = torch::Tensor(), py::arg("pt_stride") = 0,
        py::arg("max_seq_len") = 0);
    m.def("kvq_quant_chunk", &kvq_quant_chunk, "kvq_quant_chunk",
        py::arg("src_k"), py::arg("src_v"), py::arg("kq"), py::arg("vq"),
        py::arg("k_scale"), py::arg("v_scale"), py::arg("dst_row"),
        py::arg("n"), py::arg("kv_heads"), py::arg("head_dim"));
    m.def("kvq_dequant", &kvq_dequant, "kvq_dequant",
        py::arg("kq"), py::arg("vq"), py::arg("k_scale"), py::arg("v_scale"),
        py::arg("dst_k"), py::arg("dst_v"), py::arg("start"),
        py::arg("n"), py::arg("kv_heads"), py::arg("head_dim"),
        py::arg("page_table") = torch::Tensor(), py::arg("pt_stride") = 0);
    m.def("kvq_attn", &kvq_attn, "kvq_attn",
        py::arg("q"), py::arg("kq"), py::arg("vq"), py::arg("k_scale"), py::arg("v_scale"),
        py::arg("o"), py::arg("po"), py::arg("pl"), py::arg("kv_len_dev"),
        py::arg("batch_size"), py::arg("q_len"), py::arg("num_qo_heads"), py::arg("num_kv_heads"),
        py::arg("num_splits"), py::arg("sm_scale"), py::arg("head_dim"),
        py::arg("row_map") = torch::Tensor(), py::arg("window") = 0,
        py::arg("page_table") = torch::Tensor(), py::arg("pt_stride") = 0,
        py::arg("max_seq_len") = 0);
}