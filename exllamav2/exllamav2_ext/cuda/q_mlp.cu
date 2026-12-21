#include "q_mlp.cuh"
#include "q_gemm.cuh"
#include "rms_norm.cuh"
#include "layer_norm.cuh"
#include "util.cuh"
#include "matrix_view.cuh"
#include "lora.cuh"
#include "quant/qdq_util.cuh"
#include "../config.h"
#include "compat.cuh"

const int THREADS_X = 32;
const int THREADS_Y = 4;

#include "q_mlp_softmax.cuh"
#include "q_mlp_activation.cuh"

#include <iostream>

enum KernelLabels
{
    NORM = 1,
    GATE,
    UP,
    DOWN,
    POST_NORM
};

// const int MAX_DIMENSION = 8192;

QMLP::QMLP
(
    half* _layernorm,
    half* _layernorm_bias,
    bool _layernorm_is_rms,
    float _norm_epsilon,
    QMatrix* _gate,
    QMatrix* _up,
    QMatrix* _down,
    half* _temp_state,
    half* _temp_a,
    half* _temp_b,
    half* _temp_dq,
    int _max_rows,
    bool _act_gelu,
    bool _has_residual,
    half* _post_layernorm,
    half* _post_layernorm_bias,
    bool _residual_fp32,
    bool _use_graphs
):
    layernorm(_layernorm),
    layernorm_bias(_layernorm_bias),
    layernorm_is_rms(_layernorm_is_rms),
    norm_epsilon(_norm_epsilon),
    gate(_gate),
    up(_up),
    down(_down),
    temp_state(_temp_state),
    temp_a(_temp_a),
    temp_b(_temp_b),
    temp_dq(_temp_dq),
    max_rows(_max_rows),
    act_gelu(_act_gelu),
    has_residual(_has_residual),
    post_layernorm(_post_layernorm),
    post_layernorm_bias(_post_layernorm_bias),
    residual_fp32(_residual_fp32),
    use_graphs(_use_graphs)
{
}

QMLP::~QMLP()
{
    for (const auto& pair : graph_map) delete pair.second;
}

void QMLP::forward_
(
    cudaStream_t stream,
    cublasHandle_t cublas_handle,
    void* x,
    int rows,
    int columns,
    const std::vector<uintptr_t>& loras,
    half* lora_temp
)
{
    // Don't use graph if LoRAs enabled or if module might invoke cuBLAS

    if (!use_graphs || loras.size() || rows > MAX_Q_GEMM_ROWS)
    {
        forward_run_(stream, cublas_handle, x, rows, columns, loras, lora_temp);
        return;
    }

    QMLP_params_const pc = { rows, columns };
    auto it = graph_map.find(pc);
    Graph* graph;
    if (it == graph_map.end())
    {
        graph = new Graph();
        graph_map[pc] = graph;
//        printf("**** new graph ****\n");
//        DBGI2(rows, columns);
//        DBGX(x);
    }
    else graph = it->second;
    if (graph->count())
    {
        graph->begin_capture(stream);
        forward_run_(stream, cublas_handle, (void*) x, rows, columns, loras, lora_temp, graph);
        graph->end_capture(stream);
//        printf("**** record ****\n");
//        DBGI2(rows, columns);
//        DBGX(x);
    }
    if (graph->ready())
    {
        if (layernorm)
        {
            if (layernorm_is_rms)
                rms_norm_cuda_update_x(graph, KernelLabels::NORM, x);
            else
                layer_norm_cuda_update_x(graph, KernelLabels::NORM, x);
        }
        else
        {
            q_gemm_cuda_update_a(graph, KernelLabels::GATE, x);
            q_gemm_cuda_update_a(graph, KernelLabels::UP, x);
        }

        if (!post_layernorm)
        {
            q_gemm_cuda_update_c(graph, KernelLabels::DOWN, x);
        }
        else
        {
            if (layernorm_is_rms)
                rms_norm_cuda_update_y(graph, KernelLabels::POST_NORM, x);
            else
                layer_norm_cuda_update_y(graph, KernelLabels::POST_NORM, x);
        }

        graph->launch(stream);
    }
    else
    {
        forward_run_(stream, cublas_handle, x, rows, columns, loras, lora_temp);
    }
}

void QMLP::forward_run_
(
    cudaStream_t stream,
    cublasHandle_t cublas_handle,
    void* x,
    int rows,
    int columns,
    const std::vector<uintptr_t>& loras,
    half* lora_temp,
    Graph* graph
)
{
    bool use_half2 = true;
    int intermediate_size = up->width;

    // Activation kernel dims

    dim3 blockDim, gridDim;
    blockDim.x = THREADS_X;
    blockDim.y = THREADS_Y;
    gridDim.x = DIVIDE(up->width, THREADS_X) / (use_half2 ? 2 : 1);
    gridDim.y = DIVIDE(rows, THREADS_Y);

    // Layernorm

    half* norm_state = (half*) x;

    if (layernorm)
    {
        if (layernorm_is_rms)
            rms_norm_cuda(stream, x, layernorm, temp_state, norm_epsilon, rows, columns, false, residual_fp32, false, graph, KernelLabels::NORM);
        else
            layer_norm_cuda(stream, (half*) x, layernorm, layernorm_bias, temp_state, norm_epsilon, rows, columns, false, graph, KernelLabels::NORM);
        norm_state = temp_state;
    }

    // Up proj with gate

    if (gate)
    {
        gemm_half_q_half_cuda(stream, cublas_handle, norm_state, gate, temp_a, rows, intermediate_size, columns, true, temp_dq, false, NULL, 0, false, graph, KernelLabels::GATE);
        gemm_half_q_half_cuda(stream, cublas_handle, norm_state, up,   temp_b, rows, intermediate_size, columns, true, temp_dq, false, NULL, 0, false, graph, KernelLabels::UP);

        apply_loras_cuda(stream, cublas_handle, gate_proj_lora, loras, gate, norm_state, temp_a, lora_temp, rows);
        apply_loras_cuda(stream, cublas_handle, up_proj_lora,   loras, up,   norm_state, temp_b, lora_temp, rows);

        fp_act_mul_kernel kernel = pick_act_mul_kernel(use_half2, false, act_gelu);
        kernel<<<gridDim, blockDim, 0, stream>>>(temp_a, temp_b, rows, intermediate_size, NULL, 0);
        if (graph) graph->attach_label(stream, 0, 0);
    }

    // Up proj without gate

    else
    {
        gemm_half_q_half_cuda(stream, cublas_handle, norm_state, up,   temp_a, rows, intermediate_size, columns, true, temp_dq, false, NULL, 0, false, graph, KernelLabels::GATE);

        apply_loras_cuda(stream, cublas_handle, up_proj_lora,   loras, up,   norm_state, temp_a, lora_temp, rows);

        fp_act_kernel kernel = pick_act_kernel(use_half2, false, act_gelu);
        kernel<<<gridDim, blockDim, 0, stream>>>(temp_a, rows, intermediate_size, NULL, 0);
        if (graph) graph->attach_label(stream, 0, 0);
    }

    // Down proj without post_layernorm

    if (!post_layernorm)
    {
        gemm_half_q_half_cuda(stream, cublas_handle, temp_a, down, (half*) x, rows, columns, intermediate_size, !has_residual, temp_dq, false, NULL, 0, false, graph, KernelLabels::DOWN);
    }

    // Down proj with post_layernorm

    else
    {
        gemm_half_q_half_cuda(stream, cublas_handle, temp_a, down, temp_state, rows, columns, intermediate_size, true, temp_dq, false, NULL, 0, false, graph, 0);
        if (layernorm_is_rms)
            rms_norm_cuda(stream, temp_state, post_layernorm, x, norm_epsilon, rows, columns, true, false, residual_fp32, graph, KernelLabels::POST_NORM);
        else
            layer_norm_cuda(stream, temp_state, post_layernorm, post_layernorm_bias, (half*) x, norm_epsilon, rows, columns, true, graph, KernelLabels::POST_NORM);
    }

    apply_loras_cuda(stream, cublas_handle, down_proj_lora, loras, down, temp_a, (half*) x, lora_temp, rows);
}

void act_mul_cuda
(
    cudaStream_t stream,
    half* gate,
    half* up,
    int rows,
    int dim,
    bool act_gelu
)
{
    bool use_half2 = true;

    dim3 blockDim, gridDim;
    blockDim.x = THREADS_X;
    blockDim.y = THREADS_Y;
    gridDim.x = DIVIDE(dim, THREADS_X) / (use_half2 ? 2 : 1);
    gridDim.y = DIVIDE(rows, THREADS_Y);

    fp_act_mul_kernel kernel = pick_act_mul_kernel(use_half2, false, act_gelu);
    kernel<<<gridDim, blockDim, 0, stream>>>(gate, up, rows, dim, NULL, 0);
}

QMoEMLP::QMoEMLP
(
    half* _layernorm,
    half* _layernorm_bias,
    bool _layernorm_is_rms,
    float _norm_epsilon,
    half* _gate,
    int _num_experts,
    int _num_experts_per_token,
    std::vector<QMatrix*>& _w1,
    std::vector<QMatrix*>& _w2,
    std::vector<QMatrix*>& _w3,
    half* _temp_state,
    half* _temp_gathered_state,
    half* _temp_a,
    half* _temp_b,
    half* _temp_logits,
    half* _temp_dq,
    int _max_rows,
    int _hidden_dim,
    bool _act_gelu
):
    layernorm(_layernorm),
    layernorm_bias(_layernorm_bias),
    layernorm_is_rms(_layernorm_is_rms),
    norm_epsilon(_norm_epsilon),
    gate(_gate),
    num_experts(_num_experts),
    num_experts_per_token(_num_experts_per_token),
    w1(_w1),
    w2(_w2),
    w3(_w3),
    temp_state(_temp_state),
    temp_gathered_state(_temp_gathered_state),
    temp_a(_temp_a),
    temp_b(_temp_b),
    temp_logits(_temp_logits),
    temp_dq(_temp_dq),
    max_rows(_max_rows),
    hidden_dim(_hidden_dim),
    act_gelu(_act_gelu)
{
//    for (int i = 0; i < num_experts; ++i)
//    {
//        std::unordered_map<uintptr_t, std::tuple<half*, half*, int>> w1;
//        std::unordered_map<uintptr_t, std::tuple<half*, half*, int>> w2;
//        std::unordered_map<uintptr_t, std::tuple<half*, half*, int>> w3;
//        w1_lora.push_back(w1);
//        w2_lora.push_back(w2);
//        w3_lora.push_back(w3);
//    }
}

QMoEMLP::~QMoEMLP() {
}

void QMoEMLP::forward_
(
    cudaStream_t stream,
    cublasHandle_t cublas_handle,
    half* x,
    int rows,
    int columns
//    const std::vector<uintptr_t>& loras,
//    half* lora_temp
)
{
    if (rows > MAX_Q_GEMM_WEIGHTS)
    {
        printf(" ## ropws > %i not implemented\n", MAX_Q_GEMM_WEIGHTS);
        DBGI(rows);
    }

    if (num_experts != 4 && num_experts != 8 && num_experts != 16 && num_experts != 128)
    {
        printf(" ## num_experts must be 4, 8, 16 or 128\n");
        return;
    }

    bool use_half2 = true;

    // Norm

    if (layernorm_is_rms)
        rms_norm_cuda(stream, x, layernorm, temp_state, norm_epsilon, rows, columns);
    else
        layer_norm_cuda(stream, x, layernorm, layernorm_bias, temp_state, norm_epsilon, rows, columns);

    // Compute gate logits

    half alpha_ = __float2half(1.0f);
    half beta_ = __float2half(0.0f);
    cublasSetStream(cublas_handle, stream);
    cublasHgemm(cublas_handle,
                CUBLAS_OP_T, // gate is column-major
                CUBLAS_OP_N,
                num_experts, rows, hidden_dim,
                &alpha_,
                gate, hidden_dim,
                temp_state, hidden_dim,
                &beta_,
                temp_logits, num_experts);

    // Select activation kernel

    int intermediate_size = w1[0]->width;
    fp_act_mul_kernel kernel = pick_act_mul_kernel(use_half2, true, act_gelu);

    // For small no. rows, execute all kernels but pass the routing weights. Rows with a weight of zero will skip dot
    // product accum and kernels launched with only zero-weights will exit prematurely.

    if (num_experts == 4 || num_experts == 8 || num_experts == 16)
    {
        dim3 blockDim, gridDim;
        blockDim.x = WARPSIZE;
        blockDim.y = 1;
        gridDim.x = 1;
        gridDim.y = DIVIDE(rows, WARPSIZE);
        if (num_experts == 4)
            softmax4_topk_norm_kernel<<<gridDim, blockDim, 0, stream>>>(temp_logits, rows, num_experts_per_token);
        else if (num_experts == 8)
            softmax8_topk_norm_kernel<<<gridDim, blockDim, 0, stream>>>(temp_logits, rows, num_experts_per_token);
        else if (num_experts == 16)
            softmax16_topk_norm_kernel<<<gridDim, blockDim, 0, stream>>>(temp_logits, rows, num_experts_per_token);

        for (int i = 0; i < num_experts; i++)
        {
            gemm_half_q_half_cuda(stream, cublas_handle, temp_state, w1[i], temp_a, rows, intermediate_size, columns, true, temp_dq, true, temp_logits + i, num_experts, false);
            gemm_half_q_half_cuda(stream, cublas_handle, temp_state, w3[i], temp_b, rows, intermediate_size, columns, true, temp_dq, true, temp_logits + i, num_experts, false);

            blockDim.x = THREADS_X;
            blockDim.y = THREADS_Y;
            gridDim.x = DIVIDE(intermediate_size, THREADS_X) / (use_half2 ? 2 : 1);
            gridDim.y = DIVIDE(rows, THREADS_Y);
            kernel<<<gridDim, blockDim, 0, stream>>>(temp_a, temp_b, rows, intermediate_size, temp_logits + i, num_experts);

            gemm_half_q_half_cuda(stream, cublas_handle, temp_a, w2[i], x, rows, columns, intermediate_size, false, temp_dq, true, temp_logits + i, num_experts, true);
        }
     }

     // For very large number of experts (Qwen3 etc.) copy to CPU, synchronize and only launch top K experts. This is
     // not optimal but the kernel launch overhead is very severe otherwise. Really needs a graph

    else if (num_experts == 128)
    {
        dim3 blockDim, gridDim;
        blockDim.x = WARPSIZE;
        blockDim.y = 1;
        gridDim.x = 1;
        gridDim.y = DIVIDE(rows, WARPSIZE);
        softmax128_topk_norm_kernel<<<gridDim, blockDim, 0, stream>>>(temp_logits, rows, num_experts_per_token);

        half* h_logits;
        h_logits = (half*) malloc(128 * sizeof(half));
        cudaMemcpyAsync(h_logits, temp_logits, 128 * sizeof(half), cudaMemcpyDeviceToHost, stream);
        cudaStreamSynchronize(stream);

        for (int i = 0; i < num_experts; i++)
        {
            uint16_t w = *reinterpret_cast<const uint16_t*>(&h_logits[i]);
            if (!w) continue;

            gemm_half_q_half_cuda(stream, cublas_handle, temp_state, w1[i], temp_a, rows, intermediate_size, columns, true, temp_dq, true, temp_logits + i, num_experts, false);
            gemm_half_q_half_cuda(stream, cublas_handle, temp_state, w3[i], temp_b, rows, intermediate_size, columns, true, temp_dq, true, temp_logits + i, num_experts, false);

            blockDim.x = THREADS_X;
            blockDim.y = THREADS_Y;
            gridDim.x = DIVIDE(intermediate_size, THREADS_X) / (use_half2 ? 2 : 1);
            gridDim.y = DIVIDE(rows, THREADS_Y);
            kernel<<<gridDim, blockDim, 0, stream>>>(temp_a, temp_b, rows, intermediate_size, temp_logits + i, num_experts);

            gemm_half_q_half_cuda(stream, cublas_handle, temp_a, w2[i], x, rows, columns, intermediate_size, false, temp_dq, true, temp_logits + i, num_experts, true);
        }

        free(h_logits);
    }
}

// NemoChonk clamped-relu² activation: out = relu(fp16(scale*tanh(fp32(x)/scale)))².
// Bit-exact vs the torch reference (_clamped_relu2): tanh+scale in fp32, rounded to
// fp16 BEFORE the square; the fp16 square equals fp32 product of the rounded value
// re-rounded (11-bit mantissa product is exact in fp32). Rows with zero routing
// weight are skipped (their temp_a holds stale data; the w2 GEMM skips them too).
__global__ void nemo_clamped_relu2_kernel
(
    half* __restrict__ x,
    int rows,
    int dim,
    const half* __restrict__ r_weights,
    int r_weights_stride,
    float scale
)
{
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= rows) return;
    if (r_weights && !*((const uint16_t*) (r_weights + row * r_weights_stride))) return;

    half2* x2 = (half2*) (x + row * dim);
    int n2 = dim / 2;
    float inv_scale = 1.0f / scale;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n2; i += gridDim.x * blockDim.x)
    {
        half2 v = x2[i];
        float a0 = __half2float(v.x);
        float a1 = __half2float(v.y);
        float c0 = scale * tanhf(a0 * inv_scale);
        float c1 = scale * tanhf(a1 * inv_scale);
        half h0 = __float2half_rn(c0);
        half h1 = __float2half_rn(c1);
        float f0 = __half2float(h0);
        float f1 = __half2float(h1);
        float r0 = f0 > 0.0f ? f0 * f0 : 0.0f;
        float r1 = f1 > 0.0f ? f1 * f1 : 0.0f;
        half2 o;
        o.x = __float2half_rn(r0);
        o.y = __float2half_rn(r1);
        x2[i] = o;
    }
}

QNemoMoE::QNemoMoE
(
    std::vector<QMatrix*>& _w1,
    std::vector<QMatrix*>& _w2,
    half* _temp_a,
    half* _temp_dq,
    int _num_experts,
    int _max_rows,
    int _latent,
    float _clamp_scale
):
    w1(_w1),
    w2(_w2),
    temp_a(_temp_a),
    temp_dq(_temp_dq),
    num_experts(_num_experts),
    max_rows(_max_rows),
    latent(_latent),
    clamp_scale(_clamp_scale)
{
}

QNemoMoE::~QNemoMoE() {
}

void QNemoMoE::forward_
(
    cudaStream_t stream,
    cublasHandle_t cublas_handle,
    const half* x,
    half* out,
    const half* rw,
    int rows
)
{
    // Fixed-shape loop over ALL experts; the r_weights early-exit in the GEMM kernel
    // (q_gemm_kernel.cuh: `if (!any_w) return;` before any weight read) makes inactive
    // experts cost only the launch, so weight bandwidth is active-experts-only and the
    // whole loop bakes into a CUDA graph with no host sync.
    int inter = w1[0]->width;

    dim3 blockDim, gridDim;
    blockDim.x = THREADS_X;
    blockDim.y = THREADS_Y;
    gridDim.x = DIVIDE(inter / 2, THREADS_X);
    gridDim.y = DIVIDE(rows, THREADS_Y);

    for (int i = 0; i < num_experts; i++)
    {
        gemm_half_q_half_cuda(stream, cublas_handle, x, w1[i], temp_a, rows, inter, latent,
                              true, temp_dq, true, rw + i, num_experts, false);
        nemo_clamped_relu2_kernel<<<gridDim, blockDim, 0, stream>>>(temp_a, rows, inter,
                              rw + i, num_experts, clamp_scale);
        gemm_half_q_half_cuda(stream, cublas_handle, temp_a, w2[i], out, rows, latent, inter,
                              false, temp_dq, true, rw + i, num_experts, true);
    }
}

// Fused decode MLP activation: out = clamp(act(gate) * up, +-65504) with FP32
// intermediates, fp16 in/out. Replaces the 6-kernel torch chain (cast -> act ->
// cast -> mul -> clamp -> cast) that dominated the decode elementwise launch
// storm (~360 launches/step at 60 layers). The fp32 intermediate + clamp is
// load-bearing: Gemma-4/Mistral massive-activation channels (~3000 magnitude)
// overflow/lose precision in fp16 products (the MP-vs-fused cos 0.63 divergence).
// Numerics mirror the torch reference: gelu tanh approx / silu = x*sigmoid(x).
template <bool act_gelu>
__global__ void mlp_act_mul_f32_kernel
(
    const half* __restrict__ g,
    const half* __restrict__ u,
    half* __restrict__ out,
    int n
)
{
    int i = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (i + 8 <= n)
    {
        int4 gv = *((const int4*) (g + i));
        int4 uv = *((const int4*) (u + i));
        const half* gh = (const half*) &gv;
        const half* uh = (const half*) &uv;
        half r[8];
        #pragma unroll
        for (int k = 0; k < 8; k++)
        {
            float x = __half2float(gh[k]);
            float a;
            if constexpr (act_gelu)
            {
                float t = 0.7978845608028654f * (x + 0.044715f * x * x * x);
                a = 0.5f * x * (1.0f + tanhf(t));
            }
            else
            {
                a = x / (1.0f + expf(-x));
            }
            float y = a * __half2float(uh[k]);
            y = fminf(fmaxf(y, -65504.0f), 65504.0f);
            r[k] = __float2half_rn(y);
        }
        *((int4*) (out + i)) = *((int4*) r);
    }
    else
    {
        for (int k = i; k < n; k++)
        {
            float x = __half2float(g[k]);
            float a;
            if constexpr (act_gelu)
            {
                float t = 0.7978845608028654f * (x + 0.044715f * x * x * x);
                a = 0.5f * x * (1.0f + tanhf(t));
            }
            else
            {
                a = x / (1.0f + expf(-x));
            }
            float y = a * __half2float(u[k]);
            y = fminf(fmaxf(y, -65504.0f), 65504.0f);
            out[k] = __float2half_rn(y);
        }
    }
}

void mlp_act_mul_f32_cuda
(
    const half* g,
    const half* u,
    half* out,
    int n,
    bool act_gelu,
    cudaStream_t stream
)
{
    if (n <= 0) return;
    int threads = 256;
    int blocks = DIVIDE(DIVIDE(n, 8), threads);
    if (blocks < 1) blocks = 1;
    if (act_gelu)
        mlp_act_mul_f32_kernel<true><<<blocks, threads, 0, stream>>>(g, u, out, n);
    else
        mlp_act_mul_f32_kernel<false><<<blocks, threads, 0, stream>>>(g, u, out, n);
}
