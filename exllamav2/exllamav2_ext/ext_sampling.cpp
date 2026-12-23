#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cstdio>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "config.h"

#ifdef USE_AVX2
    #ifdef __linux__
        #include <mm_malloc.h>
    #else
        #define _mm_malloc(a, b) _aligned_malloc(a, b)
        #define _mm_free(a) _aligned_free(a)
    #endif
#else
    // aarch64-linux apparently has no mm_malloc, but it would only be needed for AVX2 anyway, which is also not
    // available on aarch64
    #define _mm_malloc(a, b) malloc(a)
    #define _mm_free(a) free(a)
#endif

#include <vector>

#include "ext_sampling.h"

#include "cpp/generator.h"
#include "cpp/sampling.h"

#include "cpp/util.h"
#include "Python.h"

void apply_rep_penalty
(
    torch::Tensor sequence,
    float penalty_max,
    int sustain,
    int decay,
    float alpha_frequency,
    float alpha_presence,
    torch::Tensor logits
)
{
    TORCH_CHECK_DTYPE(sequence, kLong);
    TORCH_CHECK_DTYPE(logits, kFloat);
    TORCH_CHECK_SHAPES(sequence, 0, logits, 0, 1);

    int vocab_size = logits.size(-1);
    int bsz = sequence.size(0);
    int seq_len = sequence.size(-1);

    Py_BEGIN_ALLOW_THREADS

    for (int i = 0; i < bsz; i++)
    {
        apply_rep_penalty_cpu
        (
            vocab_size,
            ((uint64_t*) sequence.data_ptr()) + i * seq_len,
            penalty_max,
            sustain,
            decay,
            alpha_frequency,
            alpha_presence,
            seq_len,
            ((float*) logits.data_ptr()) + i * vocab_size
        );
    }

    Py_END_ALLOW_THREADS
}

void dbg_candidates
(
    int num_candidates,
    float* temp_probs,
    int* temp_indices
)
{
    float sum = 0.0f;
    for (int i = 0; i < num_candidates; ++i)
    {
        DBGIF(temp_indices[i], temp_probs[i]);
        sum += temp_probs[i];
    }
    DBGF(sum);
    printf("----------\n");
}

std::vector<float> sample_basic
(
    torch::Tensor logits,           // shape [bsz, 1, vocab_size]
    float temperature,
    int top_k,
    float top_p,
    float top_a,
    float min_p,
    float tfs,
    float typical,
    float random,
    torch::Tensor output_tokens,    // shape [bsz, 1]
    torch::Tensor output_probs,     // shape [bsz, 1]
    torch::Tensor output_kprobs,    // None or [bsz, 1, num_probs]
    torch::Tensor output_ktokens,   // None or [bsz, 1, num_probs]
    torch::Tensor logit_filter,     // shape [bsz, vocab_size]
    bool mirostat,
    std::vector<float>& mirostat_mu,
    float mirostat_tau,
    float mirostat_eta,
    float post_temperature,
    torch::Tensor xtc_mask,
    float xtc_probability = 0.0f,
    float xtc_threshold = 0.1f,
    float min_temp = 0,
    float max_temp = 0.0f,
    float temp_exponent = 1.0f,
    float smoothing_factor = 0.0f,
    float skew = 0.0f
)
{
    TORCH_CHECK_DTYPE(logits, kFloat);
    TORCH_CHECK_DTYPE(output_tokens, kLong);
    TORCH_CHECK_DTYPE(output_probs, kFloat);
    TORCH_CHECK_DTYPE(logits, kFloat);
    TORCH_CHECK_DTYPE_OPT(logit_filter, kBool);

    TORCH_CHECK_SHAPES_OPT(logit_filter, 0, logits, 0, 1);
    TORCH_CHECK_SHAPES_OPT(logit_filter, 1, logits, -1, 1);

    int vocab_size = logits.size(-1);
    int bsz = logits.size(0);

    float* temp_probs = (float*) _mm_malloc(vocab_size * sizeof(float), 32);
    int* temp_indices = (int*) _mm_malloc(vocab_size * sizeof(int), 32);
    float* logits_ptr = (float*) logits.data_ptr();

    int num_probs = 0;
    if (!output_kprobs.device().is_meta())
        num_probs = output_kprobs.size(2);

    bool* logits_filter_ptr = logit_filter.device().is_meta() ? NULL : (bool*) logit_filter.data_ptr();

    Py_BEGIN_ALLOW_THREADS

    if (temperature < 0.01)
    {
        temperature = 1.0f;
        top_k = 1;
    }

    for (int i = 0; i < bsz; i++)
    {
        float exponent = 1.0f;
        if (smoothing_factor > 0)
        {
            exponent = 2.0f;
            temperature /= smoothing_factor;
        }

        int maxlogit = softmax_cpu
        (
             vocab_size,
             temperature,
             logits_ptr + i * vocab_size,
             logits_filter_ptr ? logits_filter_ptr + i * vocab_size : NULL,
             exponent,
             temp_probs
        );

        for (int j = 0; j < vocab_size; j++) temp_indices[j] = j;
        int num_candidates = vocab_size;

        if (top_k > 0 && top_k < vocab_size)
        {
            num_candidates = top_k_cpu(num_candidates, temp_probs, temp_indices, top_k, maxlogit);
            normalize_cpu(num_candidates, temp_probs);
        }

        if (num_candidates > 1 && top_p > 0.0f && top_p < 1.0f)
        {
            num_candidates = top_p_cpu(num_candidates, temp_probs, temp_indices, top_p);
            normalize_cpu(num_candidates, temp_probs);
        }

        if (num_candidates > 1 && top_a > 0.0f)
        {
            num_candidates = top_a_cpu(num_candidates, temp_probs, temp_indices, top_a);
            normalize_cpu(num_candidates, temp_probs);
        }

        if (num_candidates > 1 && min_p > 0.0f && min_p < 1.0f)
        {
            num_candidates = min_p_cpu(num_candidates, temp_probs, temp_indices, min_p);
            normalize_cpu(num_candidates, temp_probs);
        }

        if (num_candidates > 1 && tfs > 0.0f && tfs < 1.0f)
        {
            num_candidates = tfs_cpu(num_candidates, temp_probs, temp_indices, tfs);
            normalize_cpu(num_candidates, temp_probs);
        }

        if (num_candidates > 1 && typical > 0.0f && typical < 1.0f)
        {
            num_candidates = typical_cpu(num_candidates, temp_probs, temp_indices, typical);
            normalize_cpu(num_candidates, temp_probs);
        }

        if (num_candidates > 1 && mirostat)
        {
            num_candidates = mirostat_pre_cpu(num_candidates, temp_probs, temp_indices, mirostat_mu[i], mirostat_tau, mirostat_eta);
            normalize_cpu(num_candidates, temp_probs);
        }

        if (num_candidates > 1 && (post_temperature != 1.0f || max_temp > min_temp))
        {
            num_candidates = post_softmax_temperature(num_candidates, temp_probs, temp_indices, post_temperature, min_temp, max_temp, temp_exponent);
        }

        if (xtc_probability > 0.0f)
        {
            // dbg_candidates(num_candidates, temp_probs, temp_indices);

            num_candidates = xtc_cpu
            (
                num_candidates,
                temp_probs,
                temp_indices,
                (bool*) xtc_mask.data_ptr(),
                xtc_probability,
                xtc_threshold
            );

            // dbg_candidates(num_candidates, temp_probs, temp_indices);
        }

        if (num_probs || skew != 0.0f)
        {
            sort_descending(num_candidates, temp_probs, temp_indices, num_probs);
        }

        if (num_probs)
        {
            int j = 0;
            for (; j < num_candidates && j < num_probs; ++j)
            {
                float tp = temp_probs[j];
                if (tp == 0.0f) break;

                output_ktokens[i][0][j] = temp_indices[j];
                output_kprobs[i][0][j] = tp;
            }

            // Candidate tokens are only valid up to num_candidates, so fake the ones with prob == 0.
            // Build a used-mask over the kept candidates once, then walk fake_idx
            // upward skipping used ids. The previous scan-and-restart loop set
            // k = 0 and then ++k skipped index 0 on the rescan, so a used id at
            // position 0 (the top token) was missed whenever fake_idx incremented
            // past a used id at a later position -- emitting a duplicate fake
            // entry that overwrote the top token's prob with 0.0 in Python's
            // scatter_ (mass loss, wrong argmax, unnormalized _dense_probs).
            std::vector<char> used(vocab_size, 0);
            for (int k = 0; k < num_candidates; ++k)
                if (temp_indices[k] >= 0 && temp_indices[k] < vocab_size)
                    used[temp_indices[k]] = 1;
            int fake_idx = 0;
            for (; j < num_probs; ++j)
            {
                while (fake_idx < vocab_size && used[fake_idx]) fake_idx++;
                if (fake_idx >= vocab_size) break;
                output_ktokens[i][0][j] = fake_idx;
                output_kprobs[i][0][j] = 0.0f;
                fake_idx++;
            }
        }

        float random_s = random;

        if (skew != 0.0f)
        {
            random_s = powf(random, expf(-skew));
        }

        // Scale random sampling point a little to account for FP32 rounding errors during softmax. Probs
        // can potentially sum to slightly less than 1 for large-vocab models
        float random_s_adj = random_s * 0.9998;

        multinomial_cpu(num_candidates, temp_probs, temp_indices, random_s_adj);

        output_tokens[i][0] = temp_indices[0];
        output_probs[i][0] = temp_probs[0];

        if (mirostat)
        {
            mirostat_mu[i] = mirostat_post_cpu(num_candidates, temp_probs, temp_indices, mirostat_mu[i], mirostat_tau, mirostat_eta);
        }

        // Derive some more totally random numbers for subsequent samples in the same batch

        if (bsz > 1)
        {
            float r = random;
            for (int j = 0; j < 10; ++j)
            {
                r += 1.337 + random;
                r *= r;
                r = fmod(r, 1.0f);
            }
            random = r;
        }
    }

    _mm_free(temp_probs);
    _mm_free(temp_indices);

    Py_END_ALLOW_THREADS
    return mirostat_mu;
}

// BUG 105: return the full processed probability distribution (dense, by token id) using
// the SAME pipeline as sample_basic (softmax + top_k/top_p/top_a/min_p/tfs/typical +
// post-temperature), but WITHOUT sampling or top-token extraction. sample_basic with
// num_probs == vocab_size runs an O(V^2) fake-index loop that made speculative acceptance
// ~0.5 tok/s; this scatter path is O(V) and gives the exact target distribution needed for
// probabilistic acceptance / residual resampling.
void sample_probs
(
    torch::Tensor logits,           // shape [bsz, 1, vocab_size]
    float temperature,
    int top_k,
    float top_p,
    float top_a,
    float min_p,
    float tfs,
    float typical,
    torch::Tensor output_probs,     // shape [bsz, vocab_size] dense processed probs
    torch::Tensor logit_filter,     // shape [bsz, vocab_size] bool or meta
    float post_temperature,
    float min_temp,
    float max_temp,
    float temp_exponent,
    float smoothing_factor
)
{
    TORCH_CHECK_DTYPE(logits, kFloat);
    TORCH_CHECK_DTYPE(output_probs, kFloat);
    TORCH_CHECK_DTYPE_OPT(logit_filter, kBool);

    int vocab_size = logits.size(-1);
    int bsz = logits.size(0);

    float* temp_probs = (float*) _mm_malloc(vocab_size * sizeof(float), 32);
    int* temp_indices = (int*) _mm_malloc(vocab_size * sizeof(int), 32);
    float* logits_ptr = (float*) logits.data_ptr();
    float* out_ptr = (float*) output_probs.data_ptr();
    bool* logits_filter_ptr = logit_filter.device().is_meta() ? NULL : (bool*) logit_filter.data_ptr();

    Py_BEGIN_ALLOW_THREADS

    if (temperature < 0.01f)
    {
        temperature = 1.0f;
        top_k = 1;
    }

    for (int i = 0; i < bsz; i++)
    {
        float exponent = 1.0f;
        float temp_i = temperature;
        if (smoothing_factor > 0)
        {
            exponent = 2.0f;
            temp_i /= smoothing_factor;
        }

        int maxlogit = softmax_cpu
        (
            vocab_size, temp_i,
            logits_ptr + i * vocab_size,
            logits_filter_ptr ? logits_filter_ptr + i * vocab_size : NULL,
            exponent, temp_probs
        );

        for (int j = 0; j < vocab_size; j++) temp_indices[j] = j;
        int num_candidates = vocab_size;

        if (top_k > 0 && top_k < vocab_size)
        {
            num_candidates = top_k_cpu(num_candidates, temp_probs, temp_indices, top_k, maxlogit);
            normalize_cpu(num_candidates, temp_probs);
        }
        if (num_candidates > 1 && top_p > 0.0f && top_p < 1.0f)
        {
            // BUG 105 perf: with top_k disabled, top_p_cpu's heap runs over the FULL vocab
            // (O(V log V) per call) which dominated MTP acceptance. Bound the candidate set
            // with a cheap top-K prefilter first. EXACT whenever the top-K mass covers top_p
            // (the nucleus is then a subset of the top-K); only falls back to the full vocab
            // for near-flat distributions where the nucleus extends past K.
            if (top_k <= 0 && num_candidates > 4096)
            {
                int K = 4096;
                int nc = top_k_cpu(num_candidates, temp_probs, temp_indices, K, maxlogit);
                float mass = 0.0f;
                for (int j = 0; j < nc; j++) mass += temp_probs[j];
                if (mass >= top_p)
                {
                    num_candidates = nc;
                    normalize_cpu(num_candidates, temp_probs);
                }
                else
                {
                    // top_k_cpu rearranged temp_probs/temp_indices; restore the original
                    // dense probs by re-running softmax, then top_p over the full vocab.
                    softmax_cpu(vocab_size, temp_i, logits_ptr + i * vocab_size,
                                logits_filter_ptr ? logits_filter_ptr + i * vocab_size : NULL,
                                exponent, temp_probs);
                    for (int j = 0; j < vocab_size; j++) temp_indices[j] = j;
                    num_candidates = vocab_size;
                }
            }
            num_candidates = top_p_cpu(num_candidates, temp_probs, temp_indices, top_p);
            normalize_cpu(num_candidates, temp_probs);
        }
        if (num_candidates > 1 && top_a > 0.0f)
        {
            num_candidates = top_a_cpu(num_candidates, temp_probs, temp_indices, top_a);
            normalize_cpu(num_candidates, temp_probs);
        }
        if (num_candidates > 1 && min_p > 0.0f && min_p < 1.0f)
        {
            num_candidates = min_p_cpu(num_candidates, temp_probs, temp_indices, min_p);
            normalize_cpu(num_candidates, temp_probs);
        }
        if (num_candidates > 1 && tfs > 0.0f && tfs < 1.0f)
        {
            num_candidates = tfs_cpu(num_candidates, temp_probs, temp_indices, tfs);
            normalize_cpu(num_candidates, temp_probs);
        }
        if (num_candidates > 1 && typical > 0.0f && typical < 1.0f)
        {
            num_candidates = typical_cpu(num_candidates, temp_probs, temp_indices, typical);
            normalize_cpu(num_candidates, temp_probs);
        }
        if (num_candidates > 1 && (post_temperature != 1.0f || max_temp > min_temp))
        {
            num_candidates = post_softmax_temperature(num_candidates, temp_probs, temp_indices, post_temperature, min_temp, max_temp, temp_exponent);
        }

        float* out_i = out_ptr + i * vocab_size;
        for (int j = 0; j < vocab_size; j++) out_i[j] = 0.0f;
        for (int j = 0; j < num_candidates; j++) out_i[temp_indices[j]] = temp_probs[j];
    }

    Py_END_ALLOW_THREADS

    _mm_free(temp_probs);
    _mm_free(temp_indices);
}

void logit_filter_exclusive
(
    torch::Tensor filter,                                       // shape [bsz, vocab_size]
    const py::list& exclusive_lists
)
{
    TORCH_CHECK_DTYPE(filter, kBool);
    TORCH_CHECK((uint64_t) filter.size(0) == exclusive_lists.size(), "Number of lists does not match batch size")

    bool* filter_ptr = (bool*) filter.data_ptr();
    unsigned int vocab_size = filter.size(1);

//    Py_BEGIN_ALLOW_THREADS

    for(const auto& list_ : exclusive_lists)
    {
        auto list = list_.cast<py::list>();

        unsigned int id = 0;
        unsigned int next_id_idx = 0;
        unsigned int next_id = list[next_id_idx].cast<unsigned int>();

        while (id < vocab_size)
        {
            while (id < next_id)
            {
                filter_ptr[id] = false;
                id++;
            }
            id++;
            next_id_idx++;
            if (next_id_idx >= list.size()) next_id = vocab_size;
            else next_id = list[next_id_idx].cast<unsigned int>();;
        }

        filter_ptr += vocab_size;
    }

//    Py_END_ALLOW_THREADS
}

void fast_fill_cpu_ones_bool(torch::Tensor tensor)
{
    TORCH_CHECK_DTYPE(tensor, kBool);
    memset(tensor.data_ptr(), 1, tensor.numel());
}

void fast_fadd_cpu(torch::Tensor a, torch::Tensor b)
{
    TORCH_CHECK_DTYPE(a, kFloat);
    TORCH_CHECK_DTYPE(b, kFloat);
    int n = a.numel();
    int m = b.numel();
    int bsz = n / m;
    TORCH_CHECK(bsz * m == n, "a and b are incompatible sizes");

    float* a_ptr = (float*) a.data_ptr();
    float* b_ptr = (float*) b.data_ptr();

    Py_BEGIN_ALLOW_THREADS

    for (int i = 0; i < bsz; ++i)
    {
        float* b_ptr_ = b_ptr;
        for (int j = 0; j < m; ++j)
            *a_ptr++ += *b_ptr_++;
    }

    Py_END_ALLOW_THREADS
}

void fast_copy_cpu(torch::Tensor dst, torch::Tensor src)
{
    TORCH_CHECK(dst.sizes() == src.sizes(), "Tensors must have the same shape");
    TORCH_CHECK(dst.dtype() == src.dtype(), "Tensors must have the same dtype");

    auto dst_strides = dst.strides();
    auto src_strides = src.strides();
    auto sizes = dst.sizes();

    Py_BEGIN_ALLOW_THREADS

    if (dst.is_contiguous() && src.is_contiguous())
    {
        std::memcpy(dst.data_ptr(), src.data_ptr(), src.numel() * src.element_size());
    }
    else
    {
        auto copy_recursive = [&](auto& self, int64_t dst_offset, int64_t src_offset, int dim) -> void
        {
            if (dim == sizes.size())
            {
                std::memcpy(static_cast<char*>(dst.data_ptr()) + dst_offset * dst.element_size(),
                            static_cast<char*>(src.data_ptr()) + src_offset * src.element_size(),
                            dst.element_size());
                return;
            }

            for (int64_t i = 0; i < sizes[dim]; ++i)
            {
                self(self, dst_offset + i * dst_strides[dim],
                     src_offset + i * src_strides[dim],
                     dim + 1);
            }
        };

        copy_recursive(copy_recursive, 0, 0, 0);
    }

    Py_END_ALLOW_THREADS
}


//void fast_copy_cpu(torch::Tensor a, torch::Tensor b)
//{
//    size_t size_a = a.numel() * torch::elementSize(torch::typeMetaToScalarType(a.dtype()));
//    size_t size_b = b.numel() * torch::elementSize(torch::typeMetaToScalarType(b.dtype()));
//    TORCH_CHECK(size_a == size_b, "a and b are not the same size");
//
//    Py_BEGIN_ALLOW_THREADS
//
//    memcpy(a.data_ptr(), b.data_ptr(), size_a);
//
//    Py_END_ALLOW_THREADS
//}

void dump_profile_results()
{
    profile_results();
}