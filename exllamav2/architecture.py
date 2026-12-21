from dataclasses import dataclass, field
from enum import IntEnum

# Common keys

layer_keys_llama_norms = [["input_layernorm"],
                          ["post_attention_layernorm"]]
layer_keys_cohere_norms = [["input_layernorm"]]
layer_keys_gpt2_norms = [["ln_1"],
                         ["ln_2"]]
layer_keys_yi_norms = [["ln1", "input_layernorm"],
                       ["ln2", "post_attention_layernorm"]]
layer_keys_gemma2_norms = [["input_layernorm"],
                           ["post_attention_layernorm"],
                           ["pre_feedforward_layernorm"],
                           ["post_feedforward_layernorm"]]
layer_keys_internlm2_norms = [["attention_norm"],
                              ["ffn_norm"]]
layer_keys_glm4_norms = [["input_layernorm"],
                          ["post_self_attn_layernorm"],
                          ["post_attention_layernorm"],
                          ["post_mlp_layernorm"]]
layer_keys_llama_attn = [["self_attn.q_proj"],
                         ["self_attn.k_proj"],
                         ["self_attn.v_proj"],
                         ["self_attn.o_proj"]]
layer_keys_gpt2_attn = [["self_attn.c_attn", "self_attn.q_proj"],
                        ["self_attn.c_attn", "self_attn.k_proj"],
                        ["self_attn.c_attn", "self_attn.v_proj"],
                        ["self_attn.o_proj"]]
layer_keys_internlm2_attn = [["self_attn.wqkv", "self_attn.q_proj"],
                             ["self_attn.wqkv", "self_attn.k_proj"],
                             ["self_attn.wqkv", "self_attn.v_proj"],
                             ["self_attn.o_proj"]]
layer_keys_dbrx_attn = [["self_attn.Wqkv", "self_attn.q_proj"],
                        ["self_attn.Wqkv", "self_attn.k_proj"],
                        ["self_attn.Wqkv", "self_attn.v_proj"],
                        ["self_attn.o_proj"]]
layer_keys_phi3_attn = [["self_attn.qkv_proj", "self_attn.q_proj"],
                        ["self_attn.qkv_proj", "self_attn.k_proj"],
                        ["self_attn.qkv_proj", "self_attn.v_proj"],
                        ["self_attn.o_proj"]]
layer_keys_llama_mlp = [["mlp.down_proj"],
                        ["mlp.gate_proj"],
                        ["mlp.up_proj"]]
layer_keys_internlm2_mlp = [["feed_forward.w1"],
                            ["feed_forward.w2"],
                            ["feed_forward.w3"]]
layer_keys_phi3_mlp = [["mlp.down_proj"],
                       ["mlp.gate_up_proj", "mlp.gate_proj"],
                       ["mlp.gate_up_proj", "mlp.up_proj"]]
layer_keys_mixtral_mlp = [["block_sparse_moe.experts.*.w1"],
                          ["block_sparse_moe.experts.*.w2"],
                          ["block_sparse_moe.experts.*.w3"],
                          ["block_sparse_moe.gate"]]
layer_keys_qwen3moe_mlp = [["mlp.experts.*.gate_proj"],
                           ["mlp.experts.*.up_proj"],
                           ["mlp.experts.*.down_proj"],
                           ["mlp.gate"]]
layer_keys_dbrx_mlp = [["block_sparse_moe.experts.*.v1", "block_sparse_moe.experts.v1"],
                       ["block_sparse_moe.experts.*.w1", "block_sparse_moe.experts.w1"],
                       ["block_sparse_moe.experts.*.w2", "block_sparse_moe.experts.w2"],
                       ["block_sparse_moe.gate"]]
layer_keys_llama_mlp_swiglu = [["mlp.swiglu.w12"],
                               ["mlp.swiglu.w3"]]
layer_keys_starcoder2_mlp = [["mlp.c_fc"],
                             ["mlp.c_proj"]]
layer_keys_gpt2_mlp = [["mlp.c_fc"],
                       ["mlp.c_proj"]]
expect_keys_llama = [["lm_head"],
                     ["model.norm"],
                     ["model.embed_tokens"]]
expect_keys_gemma = [["model.norm"],
                     ["model.embed_tokens"]]
# Gemma-4 nests one level deeper: lm_prefix is `model.language_model.`, so the
# remaining keys are relative to that prefix.
expect_keys_gemma4 = [["norm"],
                      ["embed_tokens"]]
expect_keys_starcoder2 = [["model.norm"],
                          ["model.embed_tokens"]]
expect_keys_gpt2 = [["model.embed_tokens"]]

dbrx_keymap = [("transformer.", "model."),
               (".blocks.", ".layers."),
               (".ffn.experts.mlp.", ".block_sparse_moe.experts."),
               (".ffn.router.layer.", ".block_sparse_moe.gate."),
               (".norm_attn_norm.norm_1.", ".input_layernorm."),
               (".norm_attn_norm.norm_2.", ".post_attention_layernorm."),
               (".norm_attn_norm.attn.", ".self_attn."),
               (".out_proj.", ".o_proj."),
               (".norm_f.", ".norm."),
               (".wte.", ".embed_tokens.")]
bigcode_keymap = [("transformer.ln_f", "model.norm"),
                  ("transformer.", "model."),
                  (".attn.c_proj.", ".self_attn.o_proj."),
                  (".attn.", ".self_attn."),
                  (".h.", ".layers."),
                  (".wte.", ".embed_tokens.")]
gpt2_keymap = [("$ln_f.", "model.norm."),
               (".attn.c_proj.", ".self_attn.o_proj."),
               (".attn.", ".self_attn."),
               ("$h.", "model.layers."),
               ("$wte.", "model.embed_tokens."),
               ("$wpe.", "model.wpe.")]
internlm2_keymap = [("$output.", "lm_head."),
                    ("$model.tok_embeddings.", "model.embed_tokens."),
                    (".attention.", ".self_attn."),
                    (".wo.", ".o_proj.")]
google_keymap = [("mm_input_projection_weight", "mm_input_projection.weight"),
                 # Untied-head Gemma finetunes may store the head shard with a bare key
                 # (e.g. Nimbz/Gemma-4-Dark-Orthia-Untied-31B's model-lmhead.safetensors).
                 # $-anchored: only keys STARTING with lm_head.weight remap; already-prefixed
                 # keys (model.lm_head.weight, model.language_model.lm_head.weight) untouched.
                 ("$lm_head.weight", "model.language_model.lm_head.weight")]

no_default = object()

class RopeStyle(IntEnum):
    NONE = 0
    GPTJ = 1
    NEOX = 2

class ExLlamaV2ArchParams:

    def __init__(self, arch_string: str, read_config: dict):
        """
        Get architecture definition from model config. If the architecture isn't recognized, defaults to Llama
        architecture.

        :param arch_string:
            Architecture string from config.json

        :param read_config:
            config.json as Python dict
        """

        self.arch_string = arch_string
        arch_recognized = False

        self.keymap = None
        self.compile_fix_keymap = None

        @dataclass
        class Params:
            keys: dict = field(default_factory = lambda: {
                "norm_eps": "rms_norm_eps",
                "norm_1": ".input_layernorm",
                "norm_1_post": None,
                "fused_qkv": None,
                "mlp_gate": ".mlp.gate_proj",
                "mlp_up": ".mlp.up_proj",
                "mlp_down": ".mlp.down_proj",
                "lm_head": "lm_head",
                "norm_2": ".post_attention_layernorm",
                "norm_2_post": None,
                "fused_mlp_12": None,
                "fused_mlp_3": None,
                "learned_pos_emb": None,
                "attn_q": ".self_attn.q_proj",
                "attn_k": ".self_attn.k_proj",
                "attn_v": ".self_attn.v_proj",
                "attn_o": ".self_attn.o_proj",
                "layers": "layers",
                "patch_conv": "patch_conv",
            })

            # Compute logit scale from `dim_model_base` key in config.json (MiniCPM quirk)
            logit_scale_basedim = False

            # Clamp hidden states to FP16 range
            clamp_hidden_states = False

            # Upcast hidden state to FP32 before adding to residual stream
            residual_stream_fp32 = False

            # Normalize embeddings (Gemma quirk)
            normalize_embeddings = False

            # Constant bias for layernorm (Gemma quirk)
            norm_constant_bias = 0

            # Constant bias for the per-head q_norm/k_norm (Gemma quirk).
            #
            # Gemma-2/3 store their norms as `w` and apply `(1 + w)`, so the loader adds 1 to every
            # norm weight. Gemma-4 changed this: its `Gemma4RMSNorm` is a plain `x * w` with no +1
            # (transformers/models/gemma4/modeling_gemma4.py:219-223), and the checkpoint stores the
            # final weight directly. The main norms are covered by `norm_constant_bias = 0` for Gemma-4,
            # but the per-head norms are loaded by a different module (headnorm.py) that historically
            # reused the same flag. This field decouples them. PLAN.md §2.4 / §8 trap 19.
            headnorm_constant_bias = 0

            # Alternate packing scheme for fused QKV tensor (InternLM2 quirk)
            fused_qkv_altpack = False

            # SWA required by architecture
            swa = False
            alternating_swa = False
            sliding_rope_theta = None
            sliding_rope_scale = None
            pos_id_index = 0

            # Per-layer attention geometry (Gemma-4). `layer_types` is the authoritative list
            # from config.json; `global_head_dim` / `default_num_global_key_value_heads`
            # describe the full-attention layers. For every other architecture these stay at
            # their defaults and the geometry is uniform. PLAN.md §2.1.
            layer_types: list[str] | None = None
            global_head_dim = no_default
            default_num_global_key_value_heads = no_default

            # Full-attention layers have no v_proj; V is K (Gemma-4 `attention_k_eq_v`).
            attention_k_eq_v = False

            # Unweighted RMSNorm applied to V (Gemma-4 `v_norm`).
            v_norm = False

            # Per-layer scalar multiplier applied to the block output (Gemma-4 `layer_scalar`).
            layer_scalar = False

            # Hybrid linear-attention backbone (Qwen3.5 / Qwen3.8). `layer_types` entries
            # are "linear_attention" (gated delta net) or "full_attention"; linear layers
            # carry no K/V cache, only conv + recurrent state (see gdn.py / cache.py).
            hybrid_linear_attn = False
            linear_layer_keys: list[str] = field(default_factory = lambda: [])

            # Full-attention output gate (Qwen3.5): q_proj is 2x wide, the second half of
            # each head's output is a sigmoid gate applied to the attention output before
            # o_proj. transformers/models/qwen3_5/modeling_qwen3_5.py Qwen3_5Attention.
            attn_output_gate = False

            # Muse-Glimmer: the output gate is a SEPARATE `self_attn.gate_proj` tensor in the
            # checkpoint (hidden -> nq*hd), not fused into q_proj. At load time it is interleaved
            # into q_proj per head ([q(hd), gate(hd)] rows) so the existing attn_output_gate
            # forward/TP/graph machinery applies unchanged. modeling_muse_glimmer.py
            # MuseGlimmerTextAttention: attn_output * sigmoid(gate_proj(hidden_states)).
            attn_gate_fuse = False

            # Muse-Glimmer: q_norm/k_norm are SCALELESS RMSNorm (with_scale=False, no weight
            # tensor in the checkpoint). Load the per-head norms unweighted (weight=None).
            # modeling_muse_glimmer.py MuseGlimmerTextQKNorm.
            qk_norm_unweighted = False

            # Muse-Glimmer: query_states *= qk_scale_factor AFTER the scaleless q_norm, before
            # RoPE/attention. Folded into the attention logit scale (scaling *= qk_scale_factor),
            # which is equivalent because RoPE preserves the query norm.
            # modeling_muse_glimmer.py MuseGlimmerTextAttention `self.qk_scale_factor`.
            qk_scale_factor = 1.0

            # Muse-Glimmer: weightless RMSNorm applied to the token embeddings after lookup
            # (eps = rms_norm_eps), instead of Gemma's sqrt(hidden) scaling.
            # modeling_muse_glimmer.py MuseGlimmerTextNormedEmbedding.embed_norm.
            embed_rmsnorm = False

            # Muse-Glimmer: logits are multiplied by output_multiplier BEFORE final softcap.
            # modeling_muse_glimmer.py MuseGlimmerForConditionalGeneration `output_multiplier`.
            output_multiplier = 1.0

            # Muse-Glimmer: post_attention / post_feedforward norms use a smaller eps than the
            # input / pre_feedforward norms (post_norm_eps 1e-8 vs rms_norm_eps 1e-5). None means
            # every norm uses config.norm_eps.
            post_norm_eps = None

            # Muse-Glimmer: the FINAL model norm is a plain x*w RMSNorm (no +1), while the four
            # per-layer norms are centered (1+w). None means the final norm uses
            # norm_constant_bias like every other norm.
            final_norm_constant_bias = None

            # Muse-Glimmer: full-attention layers are NoPE (layer_rope_theta == 0). Implemented
            # as proportional RoPE with factor 0 on the global table -> sin=0/cos=1 identity.
            nope_global = False

            # MTP drafter built into the checkpoint (mtp.* tensors), no assistant model.
            builtin_mtp = False

            # Proportional RoPE for the global-attention layers (Gemma-4).
            rope_partial_rotary_factor = no_default

            # Attention logit scaling. When True, sm_scale is 1.0 instead of 1/sqrt(head_dim).
            # Gemma-4's Gemma4TextAttention sets `self.scaling = 1.0` because q_norm/k_norm
            # already normalise each head vector to unit RMS, so the usual 1/sqrt(d) factor
            # would attenuate every logit by a further 16x (head_dim 256) or 22.6x (head_dim
            # 512) and flatten the softmax towards uniform.
            # transformers/models/gemma4/modeling_gemma4.py:1170 `self.scaling = 1.0`.
            unit_attn_scale = False

            # Model only works with eager attention
            eager_attn_only = False

            # Expect bias for linear layers
            attention_bias_qkv = False
            attention_bias_o = False
            mlp_bias = False

            # Default multiplier for MLP inner dim (GPT2 quirk)
            default_inner_dim_mult = None

            # Use gated MLP
            mlp_gate = True

            # Use block-sparse MLP
            is_moe = False

            # Use parallel decoder blocks (Cohere quirk)
            parallel_decoder_blocks = False

            # Use MQA, effectively num_key_value_heads = 1 (GPTBigCode quirk)
            mqa = False

            # Model is incoherent without BOS at the start of the context
            requires_bos = False

            # Scale attn weights (GPT2 quirk, not important for inference)
            scale_attn_weights = False

            # Model implementation works in tensor-parallel mode
            supports_tp = False

            # Activation function
            mlp_act_func = "silu"

            # Layer norm type
            norm = "rmsnorm"
            headnorm = "layernorm"

            # RoPE style
            rope_style = RopeStyle.NEOX

            # Expected keys
            expect_keys: list[str] = field(default_factory = lambda: [])
            layer_keys: list[str] = field(default_factory = lambda: [])

            # Root of the per-layer key path, relative to `lm_prefix`.
            #
            # Most architectures nest layers at `<lm_prefix>model.layers.N`. Gemma-4
            # nests them at `<lm_prefix>layers.N` instead, because its lm_prefix is
            # already `model.language_model.`. Hard-coding "model.layers" and then
            # prepending lm_prefix produces `model.language_model.model.layers.N`,
            # which does not exist in the checkpoint. PLAN.md §2.1.
            layers_root = "model.layers"

            # Embedding and final-norm key paths, relative to `lm_prefix`.
            #
            # Same nesting problem as `layers_root`: these were hard-coded as
            # `<lm_prefix>model.embed_tokens` / `<lm_prefix>model.norm`, which for Gemma-4
            # expands to `model.language_model.model.embed_tokens` — a key that does not
            # exist. The real keys are `model.language_model.embed_tokens` and
            # `model.language_model.norm`. PLAN.md §2.1.
            embed_key = "model.embed_tokens"
            norm_key = "model.norm"

            # Defaults because Gemma3
            default_vocab_size = no_default
            default_rms_norm_eps = no_default
            default_head_dim = no_default
            default_num_attention_heads = no_default
            default_num_key_value_heads = no_default
            default_use_qk_norm = False
            default_sliding_window_pattern = 1
            default_rope_theta = 10000

            # Vision stuff
            patch_conv_bias: bool = False
            is_vision: bool = False
            vision_input_norm: bool = True
            vision_conv3d: bool = False
            mrope: bool = False
            rope_freq_half: bool = False
            learned_emb: bool = False
            output_norm: bool = False
            mlp_merger: bool = False
            mlp_patch_merger: bool = False

        # Component models
        self.lm_prefix = ""
        self.vt_prefix = ""
        self.mmp_prefix = ""
        # Built-in MTP drafter tensors (Qwen3.5 `mtp.*`), copied through the converter
        # unquantized and loaded by mtp_qwen35.py. Empty for every other architecture.
        self.mtp_prefix = ""
        self.lm = Params()
        self.mmp = Params()
        self.vt = Params()

        self.mmp.keys.update({
            "norm_1": None,
            "norm_1_post": None,
            "norm_2": None,
            "norm_2_post": None,
            "fused_mlp_12": None,
            "fused_mlp_3": None,
        })
        self.mmp.rope_style = RopeStyle.NONE

        self.vt.is_vision = True

        # Tensors are transposed in original model weights
        self.orig_weights_transposed = False

        # Add noise rows to calibration while quantizing
        self.standard_calib_noise = None

        # Mistral

        if arch_string == "MistralForCausalLM":
            arch_recognized = True
            self.lm.layer_keys += \
                layer_keys_llama_norms + \
                layer_keys_llama_attn + \
                layer_keys_llama_mlp
            self.lm.expect_keys += \
                expect_keys_llama
            self.lm.supports_tp = True
            # MP rides the generic forward_tp_old path (hd128, no fused kernel).
            # The seqpar hidden-sharded residual is validated only on the Gemma-4
            # per-layer-geometry path; Mistral keeps the replicated residual.
            self.lm.tp_no_seqpar = True

        # Mixtral

        if arch_string == "MixtralForCausalLM":
            arch_recognized = True
            self.lm.layer_keys += \
                layer_keys_llama_norms + \
                layer_keys_llama_attn + \
                layer_keys_mixtral_mlp
            self.lm.expect_keys += \
                expect_keys_llama
            self.lm.keys.update({
                "mlp_gate": ".block_sparse_moe.experts.*.w1",
                "mlp_up": ".block_sparse_moe.experts.*.w3",
                "mlp_down": ".block_sparse_moe.experts.*.w2",
                "mlp_expert_gate": ".block_sparse_moe.gate"
            })
            self.lm.is_moe = True

        # Pixtral

        if (
            arch_string == "LlavaForConditionalGeneration" and
            "vision_config" in read_config and
            read_config["vision_config"].get("model_type") == "pixtral"
        ):
            arch_recognized = True
            self.lm_prefix = "language_model."
            self.lm.layer_keys += \
                layer_keys_llama_norms + \
                layer_keys_llama_attn + \
                layer_keys_llama_mlp
            self.lm.expect_keys += \
                expect_keys_llama

            self.vt_prefix = "vision_tower."
            self.vt.keys.update({
                "attn_q": ".attention.q_proj",
                "attn_k": ".attention.k_proj",
                "attn_v": ".attention.v_proj",
                "attn_o": ".attention.o_proj",
                "mlp_gate": ".feed_forward.gate_proj",
                "mlp_up": ".feed_forward.up_proj",
                "mlp_down": ".feed_forward.down_proj",
                "norm_1": ".attention_norm",
                "norm_2": ".ffn_norm",
                "layers": "transformer.layers",
                "ln_pre": "ln_pre",
            })
            self.vt.mlp_merger = True

            self.mmp_prefix = "multi_modal_projector."
            self.mmp.keys.update({
                "mlp_gate": None,
                "mlp_up": "linear_1",
                "mlp_down": "linear_2",
            })
            self.mmp.mlp_gate = False
            self.mmp.mlp_act_func = "gelu"
            self.mmp.mlp_bias = bool(read_config.get("multimodal_projector_bias", True))

        # Mistral 3 multimodal

        if (
            arch_string == "Mistral3ForConditionalGeneration" and
            "vision_config" in read_config and
            read_config["vision_config"].get("model_type") == "pixtral"
        ):
            arch_recognized = True
            self.lm_prefix = "language_model."
            self.lm.layer_keys += \
                layer_keys_llama_norms + \
                layer_keys_llama_attn + \
                layer_keys_llama_mlp
            self.lm.expect_keys += \
                expect_keys_llama

            self.vt_prefix = "vision_tower."
            self.vt.keys.update({
                "attn_q": ".attention.q_proj",
                "attn_k": ".attention.k_proj",
                "attn_v": ".attention.v_proj",
                "attn_o": ".attention.o_proj",
                "mlp_gate": ".feed_forward.gate_proj",
                "mlp_up": ".feed_forward.up_proj",
                "mlp_down": ".feed_forward.down_proj",
                "norm_1": ".attention_norm",
                "norm_2": ".ffn_norm",
                "layers": "transformer.layers",
                "ln_pre": "ln_pre",
            })
            self.vt.mlp_merger = True
            self.vt.mlp_patch_merger = True

            self.mmp_prefix = "multi_modal_projector."
            self.mmp.keys.update({
                "norm_2": "norm",
                "mlp_gate": None,
                "mlp_up": "linear_1",
                "mlp_down": "linear_2",
                "patch_merger": "patch_merger.merging_layer",
            })
            self.mmp.mlp_patch_merger = True
            self.mmp.mlp_gate = False
            self.mmp.mlp_act_func = "gelu"
            self.mmp.mlp_bias = bool(read_config.get("multimodal_projector_bias", True))

        # Yi

        if arch_string == "YiForCausalLM":
            arch_recognized = True
            self.lm.layer_keys += \
                layer_keys_yi_norms + \
                layer_keys_llama_attn + \
                layer_keys_llama_mlp
            self.lm.expect_keys += \
                expect_keys_llama
            self.lm.keys.update({
                "norm_1": ".ln1",
                "norm_2": ".ln2",
            })

        # Orion

        if arch_string == "OrionForCausalLM":
            arch_recognized = True
            self.lm.layer_keys += \
                layer_keys_llama_norms + \
                layer_keys_llama_attn + \
                layer_keys_llama_mlp
            self.lm.expect_keys += \
                expect_keys_llama
            self.lm.norm = "layernorm"

        # Qwen2 (1.5, 2, 2.5)

        if arch_string == "Qwen2ForCausalLM":
            arch_recognized = True
            self.lm.layer_keys += \
                layer_keys_llama_norms + \
                layer_keys_llama_attn + \
                layer_keys_llama_mlp
            self.lm.expect_keys += \
                expect_keys_llama
            self.lm.attention_bias_qkv = True
            self.lm.supports_tp = True

        # Qwen3

        if arch_string == "Qwen3ForCausalLM":
            arch_recognized = True
            self.lm.layer_keys += \
                layer_keys_llama_norms + \
                layer_keys_llama_attn + \
                layer_keys_llama_mlp
            self.lm.expect_keys += \
                expect_keys_llama
            self.lm.supports_tp = True
            self.lm.default_use_qk_norm = True

        # Qwen3MoE

        if arch_string == "Qwen3MoeForCausalLM":
            arch_recognized = True
            self.lm.layer_keys += \
                layer_keys_llama_norms + \
                layer_keys_llama_attn + \
                layer_keys_qwen3moe_mlp
            self.lm.expect_keys += \
                expect_keys_llama
            self.lm.supports_tp = True
            self.lm.default_use_qk_norm = True
            self.lm.keys.update({
                "mlp_gate": ".mlp.experts.*.gate_proj",
                "mlp_up": ".mlp.experts.*.up_proj",
                "mlp_down": ".mlp.experts.*.down_proj",
                "mlp_expert_gate": ".mlp.gate"
            })
            self.lm.is_moe = True

        # Qwen2-VL (2, 2.5)

        if arch_string in ["Qwen2VLForConditionalGeneration", "Qwen2_5_VLForConditionalGeneration"]:
            arch_recognized = True
            self.lm.layer_keys += \
                layer_keys_llama_norms + \
                layer_keys_llama_attn + \
                layer_keys_llama_mlp
            self.lm.expect_keys += \
                expect_keys_llama
            self.lm.attention_bias_qkv = True
            self.lm.mrope = True
            self.lm.rope_freq_half = True

            self.vt_prefix = "visual."
            if arch_string == "Qwen2VLForConditionalGeneration":
                read_config["vision_config"].update({"model_type": "qwen2"})
                self.vt.keys.update({
                    "fused_qkv": ".attn.qkv",
                    "attn_o": ".attn.proj",
                    "mlp_gate": None,
                    "mlp_up": ".mlp.fc1",
                    "mlp_down": ".mlp.fc2",
                    "norm_1": ".norm1",
                    "norm_2": ".norm2",
                    "layers": "blocks",
                    "patch_conv": "patch_embed.proj",
                })
                self.vt.mlp_gate = False
                self.vt.mlp_act_func = "quickgelu"
                self.vt.norm = "layernorm"
            elif arch_string == "Qwen2_5_VLForConditionalGeneration":
                read_config["vision_config"].update({"model_type": "qwen2.5"})
                self.vt.keys.update({
                    "fused_qkv": ".attn.qkv",
                    "attn_o": ".attn.proj",
                    "mlp_gate": ".mlp.gate_proj",
                    "mlp_up": ".mlp.up_proj",
                    "mlp_down": ".mlp.down_proj",
                    "norm_1": ".norm1",
                    "norm_2": ".norm2",
                    "layers": "blocks",
                    "patch_conv": "patch_embed.proj",
                })
                self.vt.mlp_gate = True
                self.vt.mlp_act_func = "silu"
                self.vt.norm = "rmsnorm"
            self.vt.mlp_bias = True
            self.vt.attention_bias_qkv = True
            self.vt.attention_bias_o = True
            self.vt.vision_input_norm = False
            self.vt.vision_conv3d = True
            self.vt.mlp_merger = True

            self.mmp_prefix = "visual.merger."
            self.mmp.keys.update({
                "mlp_gate": None,
                "mlp_up": "mlp.0",
                "mlp_down": "mlp.2",
                "norm_2": "ln_q",
            })
            self.mmp.mlp_gate = False
            self.mmp.mlp_act_func = "gelu"
            self.mmp.mlp_bias = True
            self.mmp.norm = "layernorm"

            self.standard_calib_noise = (5, 30)

        # Gemma

        if arch_string == "GemmaForCausalLM":
            arch_recognized = True
            self.lm.layer_keys += \
                layer_keys_llama_norms + \
                layer_keys_llama_attn + \
                layer_keys_llama_mlp
            self.lm.expect_keys += \
                expect_keys_gemma
            self.lm.keys.update({
                "lm_head": "model.embed_tokens",
            })
            self.lm.mlp_act_func = "gelu"
            self.lm.normalize_embeddings = True
            self.lm.norm_constant_bias = 1
            self.lm.requires_bos = True

        # Gemma2

        if arch_string == "Gemma2ForCausalLM":
            arch_recognized = True
            self.lm.layer_keys += \
                layer_keys_gemma2_norms + \
                layer_keys_llama_attn + \
                layer_keys_llama_mlp
            self.lm.expect_keys += \
                expect_keys_gemma
            self.lm.keys.update({
                "lm_head": "model.embed_tokens",
                "norm_1": ".input_layernorm",
                "norm_1_post": ".post_attention_layernorm",
                "norm_2": ".pre_feedforward_layernorm",
                "norm_2_post": ".post_feedforward_layernorm",
            })
            self.lm.mlp_act_func = "gelu"
            self.lm.normalize_embeddings = True
            self.lm.norm_constant_bias = 1
            self.lm.requires_bos = True
            self.lm.alternating_swa = True
            self.lm.residual_stream_fp32 = True

        # Gemma3

        if arch_string == "Gemma3ForConditionalGeneration":
            arch_recognized = True
            self.lm.layer_keys += \
                layer_keys_gemma2_norms + \
                layer_keys_llama_attn + \
                layer_keys_llama_mlp
            self.lm.expect_keys += \
                expect_keys_gemma
            self.lm.keys.update({
                "lm_head": "model.embed_tokens",
                "norm_1": ".input_layernorm",
                "norm_1_post": ".post_attention_layernorm",
                "norm_2": ".pre_feedforward_layernorm",
                "norm_2_post": ".post_feedforward_layernorm",
            })
            self.lm_prefix = "language_model."
            self.lm.mlp_act_func = "gelu"
            self.lm.normalize_embeddings = True
            self.lm.norm_constant_bias = 1
            self.lm.requires_bos = True
            self.lm.alternating_swa = True
            self.lm.residual_stream_fp32 = True
            self.lm.sliding_rope_theta = 10000
            self.lm.sliding_rope_scale = 1
            self.lm.default_vocab_size = 262208
            self.lm.default_rms_norm_eps = 1e-06
            self.lm.default_head_dim = 256
            self.lm.default_num_attention_heads = 8
            self.lm.default_num_key_value_heads = 4
            self.lm.default_use_qk_norm = True
            self.lm.default_sliding_window_pattern = 6
            self.lm.default_rope_theta = 1e6
            self.lm.pos_id_index = 1
            self.lm.headnorm = "rmsnorm"

            self.vt_prefix = "vision_tower.vision_model."
            self.vt.keys.update({
                "attn_q": ".self_attn.q_proj",
                "attn_k": ".self_attn.k_proj",
                "attn_v": ".self_attn.v_proj",
                "attn_o": ".self_attn.out_proj",
                "norm_1": ".layer_norm1",
                "norm_2": ".layer_norm2",
                "mlp_gate": None,
                "mlp_up": ".mlp.fc1",
                "mlp_down": ".mlp.fc2",
                "layers": "encoder.layers",
                "patch_conv": "embeddings.patch_embedding",
                "position_embedding": "embeddings.position_embedding",
                "output_norm": "post_layernorm",
            })
            self.vt.norm = "rmsnorm"
            self.vt.patch_conv_bias = True
            self.vt.mlp_gate = False
            self.vt.mlp_bias = True
            self.vt.attention_bias_qkv = True
            self.vt.attention_bias_o = True
            self.vt.vision_input_norm = False
            self.vt.mlp_merger = False
            self.vt.norm = "layernorm"
            self.vt.learned_emb = True
            self.vt.rope_style = RopeStyle.NONE
            self.vt.mlp_act_func = "gelu"
            self.vt.output_norm = True

            self.keymap = google_keymap
            self.compile_fix_keymap = google_keymap
            self.mmp_prefix = "multi_modal_projector."
            self.mmp.keys.update({
                "input_projection": "mm_input_projection",
                "input_projection_norm": "mm_soft_emb_norm",
            })
            self.mmp.norm_constant_bias = 1

        # Gemma4
        #
        # Text-only port. The checkpoint is `Gemma4ForConditionalGeneration` and carries a
        # vision_tower, but vision is explicitly out of scope (PLAN.md §2.9): the loader accepts
        # the architecture string and skips every vision_tower.* / multi_modal_projector.* tensor.
        #
        # The defining property is per-layer-varying attention geometry: 5 sliding layers
        # (head_dim 256, 16 kv heads) then 1 full layer (head_dim 512, 4 kv heads), repeating.
        # Full layers have no v_proj (attention_k_eq_v) and use proportional RoPE at 0.25.

        if arch_string in ("Gemma4ForConditionalGeneration", "Gemma4ForCausalLM"):
            arch_recognized = True
            self.lm.layer_keys += \
                layer_keys_gemma2_norms + \
                layer_keys_llama_attn + \
                layer_keys_llama_mlp
            # Gemma-4-26B-A4B: every layer carries a parallel MoE block alongside
            # the dense MLP (enable_moe_block). Fused 3D expert tensors + router
            # with scale/per_expert_scale + the branch's own pre/post norms.
            _g4_moe = (read_config.get("text_config", read_config) or {}).get("enable_moe_block", False)
            if _g4_moe:
                self.lm.is_moe = True
                self.lm.gemma4_moe_block = True
                self.lm.layer_keys += \
                    [["experts.gate_up_proj", "experts.0.gate_proj", "experts.0.up_proj"],
                     ["experts.down_proj", "experts.0.down_proj"],
                     ["router.proj"],
                     ["router.scale"],
                     ["router.per_expert_scale"],
                     ["pre_feedforward_layernorm_2"],
                     ["post_feedforward_layernorm_1"],
                     ["post_feedforward_layernorm_2"]]
            self.lm.expect_keys += \
                expect_keys_gemma4
            self.lm.keys.update({
                "lm_head": "embed_tokens",
                "norm_1": ".input_layernorm",
                "norm_1_post": ".post_attention_layernorm",
                "norm_2": ".pre_feedforward_layernorm",
                "norm_2_post": ".post_feedforward_layernorm",
            })
            # Gemma-4 nests the text model one level deeper than Gemma-3, and its
            # layers sit directly under the prefix rather than under `model.`.
            self.lm_prefix = "model.language_model."
            self.lm.layers_root = "layers"
            self.lm.embed_key = "embed_tokens"
            self.lm.norm_key = "norm"
            self.lm.mlp_act_func = "gelu"
            self.lm.normalize_embeddings = True
            # Gemma-4's Gemma4RMSNorm is a plain `x * w` with NO `(1 + w)` bias, unlike Gemma-2/3.
            # The checkpoint stores the final weight directly (verified: the final norm weight has
            # rms 32.25, max 510, which is only sane as a direct multiplier). Setting this to 1 would
            # add 1 to every norm weight and corrupt the whole residual stream.
            # transformers/models/gemma4/modeling_gemma4.py:219-223. PLAN.md §2.4 / §8 trap 19.
            self.lm.norm_constant_bias = 0
            self.lm.headnorm_constant_bias = 0
            self.lm.requires_bos = True
            self.lm.alternating_swa = True
            self.lm.residual_stream_fp32 = True
            self.lm.sliding_rope_theta = 10000
            self.lm.sliding_rope_scale = 1
            self.lm.default_vocab_size = 262144
            self.lm.default_rms_norm_eps = 1e-06
            self.lm.default_head_dim = 256
            self.lm.default_num_attention_heads = 32
            self.lm.default_num_key_value_heads = 16
            self.lm.default_use_qk_norm = True
            self.lm.default_sliding_window_pattern = 6
            self.lm.default_rope_theta = 1e6
            self.lm.pos_id_index = 0
            self.lm.headnorm = "rmsnorm"

            # Per-layer geometry
            self.lm.global_head_dim = 512
            self.lm.default_num_global_key_value_heads = 4
            self.lm.attention_k_eq_v = True
            self.lm.v_norm = True
            self.lm.layer_scalar = True
            self.lm.rope_partial_rotary_factor = 0.25
            # Gemma4TextAttention sets scaling = 1.0 (q_norm/k_norm already normalise the heads).
            self.lm.unit_attn_scale = True

            # Tensor parallelism. Gemma-4 mixes two attention geometries in one model
            # (50 sliding layers: 16 kv heads / head_dim 256 / nkg 2; 10 full layers:
            # 4 kv heads / head_dim 512 / nkg 8). A single global split cannot describe
            # both, so the TP context carries one split set per geometry and the attention
            # module selects the right one per layer. See tensor_p.py:define_split.
            self.lm.supports_tp = True
            self.lm.tp_per_layer_geometry = True

            self.keymap = google_keymap
            self.compile_fix_keymap = google_keymap

            # Vision tower is declared so the loader can find and skip it, but nothing under
            # vt_prefix is ever instantiated (PLAN.md §2.9).
            self.vt_prefix = "vision_tower."
            self.mmp_prefix = "multi_modal_projector."

        # Muse-Glimmer (meta-models/Muse-Glimmer-1.5-30B). Text-only port of
        # MuseGlimmerForConditionalGeneration (transformers.models.muse_glimmer); the vision
        # tower / adapter / projection tensors are skipped exactly like Gemma-4. The text
        # tower is a Gemma-style sandwich-norm stack (4 centered RMSNorm per layer, SWA-2048
        # in a 3:1 sliding:full pattern) with three Muse-specific twists:
        #   * scaleless per-head Q/K RMSNorm + a qk_scale_factor on the query,
        #   * a sigmoid output gate from a separate self_attn.gate_proj (fused into q_proj),
        #   * NoPE on the full-attention layers (layer_rope_theta == 0),
        # plus a weightless RMSNorm on the embeddings and output_multiplier->softcap logits.
        # Geometry is uniform (head_dim 128, 32 q / 2 kv heads on every layer), so the only
        # per-layer divergence is the rope variant and the SWA window.

        if arch_string in ("MuseGlimmerForConditionalGeneration", "MuseGlimmerForCausalLM"):
            arch_recognized = True
            self.lm.keys.update({
                "norm_1": ".input_layernorm",
                "norm_1_post": ".post_attention_layernorm",
                "norm_2": ".pre_feedforward_layernorm",
                "norm_2_post": ".post_feedforward_layernorm",
                "lm_head": "lm_head",
            })
            self.lm.layer_keys += \
                layer_keys_gemma2_norms + \
                layer_keys_llama_attn + \
                layer_keys_llama_mlp
            self.lm.expect_keys += expect_keys_gemma4
            self.lm.supports_tp = True
            self.lm.residual_stream_fp32 = True
            # Replicated-residual rank-local MP flow (same as Qwen3.5 / Qwen4-Exp). With only
            # 2 KV heads the attention block runs replicated on EVERY rank (full block local,
            # no attention collectives; KV cache keeps the full head count). The explicit flag
            # forces the replicated path in scratch_space_tp / tp_load_rank / cache narrowing
            # unconditionally, matching Qwen4-Exp (the nkv<devs auto-detection misfires in the
            # MP sizing pass). The MLP still shards normally.
            self.lm.tp_no_seqpar = True
            self.lm.tp_kv_replicate = True

            # Centered (1+w) per-layer norms; plain (x*w) final norm and scaleless q/k norms.
            self.lm.norm_constant_bias = 1
            self.lm.headnorm_constant_bias = 0
            self.lm.final_norm_constant_bias = 0
            self.lm.default_use_qk_norm = True
            self.lm.qk_norm_unweighted = True
            self.lm.headnorm = "rmsnorm"

            # Sigmoid output gate from a separate gate_proj tensor, fused into q_proj at load.
            self.lm.attn_output_gate = True
            self.lm.attn_gate_fuse = True

            # Weightless RMSNorm on embeddings; output_multiplier applied before softcap.
            self.lm.embed_rmsnorm = True

            # SWA-2048, 3 sliding layers then 1 full (sliding_window_pattern 4).
            self.lm.alternating_swa = True
            self.lm.default_sliding_window_pattern = 4
            self.lm.sliding_rope_theta = 500000
            self.lm.sliding_rope_scale = 1

            # NoPE on the full-attention layers (proportional rope, factor 0 -> identity).
            self.lm.nope_global = True

            # Post norms use a tighter eps than the input/pre-FF norms.
            self.lm.post_norm_eps = 1e-8

            # Untied lm_head at the top level; google_keymap remaps $lm_head.weight into
            # model.language_model.lm_head.weight (same as the Gemma-4 untied finetunes).
            self.keymap = google_keymap
            self.compile_fix_keymap = google_keymap

            self.lm_prefix = "model.language_model."
            self.lm.layers_root = "layers"
            self.lm.embed_key = "embed_tokens"
            self.lm.norm_key = "norm"

            # Text-only port: vt_prefix / mmp_prefix stay empty so the converter drops the
            # model.vision_tower.* / vision_adapter.* / vision_projection.* tensors instead of
            # copying them through (same effective policy as Gemma-4). config.prepare forces
            # vision_disabled for this arch. A vision mmproj can be built later from HF source.

            self.lm.requires_bos = True
            self.lm.default_bos_token_id = 200000
            self.lm.default_eos_token_id = 200001
            self.lm.default_pad_token_id = 200018

        # NemoChonk-Nano-95B-A7B-Preview (Mistral Large 5 "Nano"). nemochonk-plan.md.
        #
        # 40-block wide-residual backbone (3 streams): 32 GDP (Householder-3 gated
        # delta net) + 8 DSA sparse-MQA mixers; 28 latent-MoE + 4 dense clamped-relu²
        # FFNs. All attention is NoPE MQA (16 q / 1 kv, hd 256). Native Megatron keys
        # kept verbatim (identity keymap). Built-in 1-layer MoE MTP (mtp_*), depth 3.
        # Vision tower is a separate mmproj (tabby backends/vision). MP rank-local TP:
        # GDP shards value heads, DSA replicates KV (nkv=1) + shards q heads, MoE shards
        # each expert's intermediate dim. Single-process TP not wired (MP is the path).
        if arch_string == "NemoChonkForCausalLM":
            arch_recognized = True
            self.lm.nemochonk = True
            self.lm.hybrid_linear_attn = True
            self.lm.builtin_mtp = True
            self.lm.is_moe = True
            self.lm.mqa = True
            self.lm.supports_tp = True
            self.lm.tp_no_seqpar = True
            self.lm.tp_kv_replicate = True
            self.lm.norm = "rmsnorm"
            self.lm.norm_constant_bias = 0
            self.lm.default_rms_norm_eps = 1e-5
            self.lm.default_rope_theta = 10000
            self.lm.mlp_gate = False
            self.lm.mlp_act_func = "clamped_relu2"
            self.lm.rope_style = RopeStyle.NONE
            self.lm.layers_root = "layers"
            self.lm.embed_key = "tok_embeddings"
            self.lm.norm_key = "norm"
            self.lm.keys["lm_head"] = "output"
            self.lm.keys["norm_1"] = ".attention_norm"
            self.lm.keys["norm_2"] = ".ffn_norm"
            self.lm.keys["attn_q"] = ".attention.wq"
            self.lm.keys["attn_k"] = ".attention.wk"
            self.lm.keys["attn_v"] = ".attention.wv"
            self.lm.keys["attn_o"] = ".attention.wo"
            self.lm.expect_keys = [["norm"], ["tok_embeddings"]]
            self.lm.layer_keys = [["attention_norm"]]
            self.lm.linear_layer_keys = [["attention_norm"]]
            self.mtp_prefix = "mtp"
            self.keymap = None
            self.compile_fix_keymap = None

        # Qwen3.5 / Qwen3.8 (Qwen/Qwen3.8-27B). newplan.md P6.
        #
        # Hybrid backbone: 3 gated-delta-net (linear attention) layers then 1 output-gated
        # full-attention layer, repeating (64 layers, 16 full). Text-only port of the VLM
        # checkpoint: the model.visual.* tower is skipped, same policy as Gemma-4. The MTP
        # drafter is built into the weights (mtp.*), not a separate assistant checkpoint.
        #
        # Norms are zero-centered (1 + w); q/k carry per-head RMSNorm; full attention rotates
        # only the first head_dim * partial_rotary_factor dims (64 of 256), NEOX, theta 1e7.
        # Attention output gate: sigmoid. Delta-net gated norm: silu (output_gate_type swish).
        #
        # MP rank-local TP: GDN shards by value heads, the gated attention/MLP use the
        # standard TP paths (layers with fewer KV heads than ranks replicate). Built-in
        # MTP runs on MP through BuiltinMTPMPAdapter. Single-process TP is not wired.

        if arch_string in ("Qwen3_5ForConditionalGeneration", "Qwen3_5ForCausalLM"):
            arch_recognized = True
            self.lm.hybrid_linear_attn = True
            self.lm.attn_output_gate = True
            self.lm.builtin_mtp = True
            self.lm.supports_tp = True
            # Replicated residual (no seqpar): the hybrid GDN/attention mix uses
            # the full-width rank-local flow, same design as Qwen4-Exp.
            self.lm.tp_no_seqpar = True

            self.lm.layer_keys += \
                layer_keys_llama_norms + \
                layer_keys_llama_attn + \
                [["self_attn.q_norm"], ["self_attn.k_norm"]] + \
                layer_keys_llama_mlp
            self.lm.linear_layer_keys += \
                layer_keys_llama_norms + \
                [["linear_attn.in_proj_qkv"],
                 ["linear_attn.in_proj_z"],
                 ["linear_attn.in_proj_b"],
                 ["linear_attn.in_proj_a"],
                 ["linear_attn.out_proj"],
                 ["linear_attn.conv1d"],
                 ["linear_attn.A_log"],
                 ["linear_attn.dt_bias"],
                 ["linear_attn.norm"]] + \
                layer_keys_llama_mlp
            self.lm.expect_keys += \
                expect_keys_gemma4 + [["lm_head"]]

            if arch_string == "Qwen3_5ForConditionalGeneration":
                self.lm_prefix = "model.language_model."
            else:
                self.lm_prefix = "model."
            self.lm.layers_root = "layers"
            self.lm.embed_key = "embed_tokens"
            self.lm.norm_key = "norm"

            self.lm.norm = "rmsnorm"
            self.lm.headnorm = "rmsnorm"
            self.lm.norm_constant_bias = 1
            self.lm.headnorm_constant_bias = 1
            self.lm.default_use_qk_norm = True
            self.lm.default_rms_norm_eps = 1e-06
            self.lm.default_rope_theta = 1e7
            self.lm.mlp_act_func = "silu"
            self.lm.mlp_gate = True
            self.lm.rope_style = RopeStyle.NEOX

            # The checkpoint stores an untied head at top-level `lm_head.weight`, outside
            # lm_prefix. google_keymap's anchored `$lm_head.weight` entry remaps it to
            # `model.language_model.lm_head.weight`, which is the module key the loader
            # builds (lm_prefix + "lm_head"). Same mechanism as Gemma-4 untied finetunes.
            self.keymap = google_keymap
            self.compile_fix_keymap = google_keymap

            self.mtp_prefix = "mtp."

        # Qwen3.8-Flash-Next (Qwen/Qwen3.8-Flash-Next). P7.
        #
        # qwen4_exp: 48-layer hybrid GDN/full-attention backbone like Qwen3.5, but with
        # hyper-connections (4-stream residual, lowrank mix / sigmoid inject), a QSA
        # indexer on the 12 full-attention layers (top-512 blocks of 4 tokens), MoE on
        # EVERY layer (512 routed experts top-10 + 1 sigmoid-gated shared expert, fused
        # 3D expert tensors), and PLE hashed n-gram embeddings at layer index 1. There
        # is NO final model norm: the global hyper_connection_mixer collapses the stream
        # for the untied top-level lm_head. Built-in 1-layer MTP (mtp.*) with its own
        # MoE + indexer + hyper-connections. Vision tower skipped (text-only).
        #
        # Norms are zero-centered (1+w); the GDN gated-norm activation is SIGMOID
        # (output_gate_type), unlike Qwen3.5's silu. Attention output gate: sigmoid.
        # Partial NEOX rope 64/256, theta 1e7. mrope is text-degenerate (all three
        # position grids identical) -> ordinary partial rope.

        if arch_string in ("Qwen4ExpForConditionalGeneration", "Qwen4ExpForCausalLM"):
            arch_recognized = True
            self.lm.hybrid_linear_attn = True
            self.lm.attn_output_gate = True
            self.lm.builtin_mtp = True
            self.lm.hc_residual = True
            self.lm.is_moe = True
            self.lm.qsa_indexer = True
            self.lm.ple_ngram = True

            # Full-attention layer key set (check_keys uses layer_keys for full
            # layers and linear_layer_keys for linear-attention layers).
            # Source checkpoints store fused 3D expert tensors; the compiled EXL2
            # model stores per-expert virtual keys. Accept either (expert 0 as the
            # representative).
            _q4_moe_keys = \
                [["mlp.experts.gate_up_proj", "mlp.experts.0.gate_proj", "mlp.experts.0.up_proj"],
                 ["mlp.experts.down_proj", "mlp.experts.0.down_proj"],
                 ["mlp.gate"],
                 ["mlp.shared_expert.gate_proj"],
                 ["mlp.shared_expert.up_proj"],
                 ["mlp.shared_expert.down_proj"],
                 ["mlp.shared_expert_gate"]]
            _q4_hc_keys = \
                [["attn_hyper_connection.hc_norm"],
                 ["attn_hyper_connection.input_mix_weight_down"],
                 ["attn_hyper_connection.input_mix_weight_up"],
                 ["attn_hyper_connection.block_inject_weight"],
                 ["mlp_hyper_connection.hc_norm"],
                 ["mlp_hyper_connection.input_mix_weight_down"],
                 ["mlp_hyper_connection.input_mix_weight_up"],
                 ["mlp_hyper_connection.block_inject_weight"]]
            self.lm.layer_keys += \
                layer_keys_llama_attn + \
                [["self_attn.q_norm"], ["self_attn.k_norm"],
                 ["self_attn.indexer.index_qk_proj"],
                 ["self_attn.indexer.q_layernorm"],
                 ["self_attn.indexer.k_layernorm"]] + \
                _q4_moe_keys + _q4_hc_keys
            self.lm.linear_layer_keys += \
                [["linear_attn.in_proj_qkv"],
                 ["linear_attn.in_proj_z"],
                 ["linear_attn.in_proj_b"],
                 ["linear_attn.in_proj_a"],
                 ["linear_attn.out_proj"],
                 ["linear_attn.conv1d"],
                 ["linear_attn.A_log"],
                 ["linear_attn.dt_bias"],
                 ["linear_attn.norm"]] + \
                _q4_moe_keys + _q4_hc_keys
            # PLE lives on one layer only (ple_layer_ids); the global mixer is
            # validated here, the PLE tensors are asserted by the module loader.
            self.lm.expect_keys += \
                [["embed_tokens"], ["lm_head"],
                 ["hyper_connection_mixer.hc_norm"],
                 ["hyper_connection_mixer.input_mix_weight_down"],
                 ["hyper_connection_mixer.input_mix_weight_up"]]

            if arch_string == "Qwen4ExpForConditionalGeneration":
                self.lm_prefix = "model.language_model."
            else:
                self.lm_prefix = "model."
            self.lm.layers_root = "layers"
            self.lm.embed_key = "embed_tokens"
            # No final norm: the global hyper-connection mixer is the output norm.
            self.lm.norm_key = None

            self.lm.norm = "rmsnorm"
            self.lm.headnorm = "rmsnorm"
            self.lm.norm_constant_bias = 1
            self.lm.headnorm_constant_bias = 1
            self.lm.default_use_qk_norm = True
            self.lm.default_rms_norm_eps = 1e-06
            self.lm.default_rope_theta = 1e7
            self.lm.mlp_act_func = "silu"
            self.lm.mlp_gate = True
            self.lm.rope_style = RopeStyle.NEOX

            self.lm.keys.update({
                "norm_1": None,
                "norm_2": None,
                "mlp_gate": ".mlp.experts.*.gate_proj",
                "mlp_up": ".mlp.experts.*.up_proj",
                "mlp_down": ".mlp.experts.*.down_proj",
                "mlp_expert_gate": ".mlp.gate",
            })

            # MP rank-local TP: the hyper-stream must stay full-width on every rank
            # (the mix reads all 4 streams), so seqpar is disabled for this arch.
            # Attention (2 KV heads) runs replicated on every rank; GDN shards by
            # value heads and the MoE shards/offloads through the usual paths.
            self.lm.supports_tp = True
            self.lm.tp_no_seqpar = True
            self.lm.tp_kv_replicate = True

            self.keymap = google_keymap
            self.compile_fix_keymap = google_keymap

            self.mtp_prefix = "mtp."
            self.vt_prefix = "model.visual."

        # StarCoder2

        if arch_string == "Starcoder2ForCausalLM":
            arch_recognized = True
            self.lm.layer_keys += \
                layer_keys_llama_norms + \
                layer_keys_llama_attn + \
                layer_keys_starcoder2_mlp
            self.lm.expect_keys += \
                expect_keys_starcoder2
            self.lm.keys.update({
                "mlp_gate": None,
                "mlp_up": ".mlp.c_fc",
                "mlp_down": ".mlp.c_proj",
                "lm_head": "model.embed_tokens",
                "norm_eps": "layer_norm_epsilon",
            })
            self.lm.mlp_act_func = "gelu"
            self.lm.norm = "layernorm"
            self.lm.attention_bias_qkv = True
            self.lm.attention_bias_o = True
            self.lm.mlp_bias = True
            self.lm.mlp_gate = False

        # GemMoE

        if arch_string == "GemmoeForCausalLM":
            arch_recognized = True
            print(f" !! Warning, Gemmoe support is experimental and has not been fully tested")
            self.lm.layer_keys += \
                layer_keys_llama_norms + \
                layer_keys_llama_attn + \
                layer_keys_mixtral_mlp
            self.lm.expect_keys += \
                expect_keys_gemma
            self.lm.keys.update({
                "mlp_gate": ".block_sparse_moe.experts.*.w1",
                "mlp_up": ".block_sparse_moe.experts.*.w3",
                "mlp_down": ".block_sparse_moe.experts.*.w2",
                "mlp_expert_gate": ".block_sparse_moe.gate",
                "lm_head": "model.embed_tokens",
            })
            self.lm.mlp_act_func = "gelu"
            self.lm.normalize_embeddings = True
            self.lm.norm_constant_bias = 1
            self.lm.is_moe = True
            self.lm.requires_bos = True

        # Cohere

        if arch_string == "CohereForCausalLM":
            arch_recognized = True
            self.lm.layer_keys += \
                layer_keys_cohere_norms + \
                layer_keys_llama_attn + \
                layer_keys_llama_mlp
            self.lm.expect_keys += \
                expect_keys_gemma
            self.lm.keys.update({
                "norm_eps": "layer_norm_eps",
                "lm_head": "model.embed_tokens",
                "norm_1": ".input_layernorm",
                "norm_2": None,
            })
            self.lm.norm = "layernorm"
            self.lm.rope_style = RopeStyle.GPTJ
            self.lm.parallel_decoder_blocks = True
            self.lm.requires_bos = True

        # Cohere 2

        if arch_string == "Cohere2ForCausalLM":
            arch_recognized = True
            self.lm.layer_keys += \
                layer_keys_cohere_norms + \
                layer_keys_llama_attn + \
                layer_keys_llama_mlp
            self.lm.expect_keys += \
                expect_keys_gemma
            self.lm.keys.update({
                "norm_eps": "layer_norm_eps",
                "lm_head": "model.embed_tokens",
                "norm_1": ".input_layernorm",
                "norm_2": None,
            })
            self.lm.norm = "layernorm"
            self.lm.rope_style = RopeStyle.GPTJ
            self.lm.parallel_decoder_blocks = True
            self.lm.requires_bos = True
            self.lm.alternating_swa = True

        # DBRX

        if arch_string == "DbrxForCausalLM":
            arch_recognized = True
            self.keymap = dbrx_keymap
            self.lm.layer_keys += \
                layer_keys_llama_norms + \
                layer_keys_dbrx_attn + \
                layer_keys_dbrx_mlp
            self.lm.expect_keys += \
                expect_keys_llama
            self.lm.keys.update({
                "norm_eps": None,
                "mlp_gate": ".block_sparse_moe.experts.*.w1",
                "mlp_up": ".block_sparse_moe.experts.*.v1",
                "mlp_down": ".block_sparse_moe.experts.*.w2",
                "mlp_expert_gate": ".block_sparse_moe.gate",
                "fused_qkv": ".self_attn.Wqkv",
            })
            self.lm.norm = "layernorm"
            self.lm.is_moe = True

        # Phi3

        if arch_string == "Phi3ForCausalLM":
            arch_recognized = True
            self.lm.layer_keys += \
                layer_keys_llama_norms + \
                layer_keys_phi3_attn + \
                layer_keys_phi3_mlp
            self.lm.expect_keys += \
                expect_keys_llama
            self.lm.keys.update({
                "fused_qkv": ".self_attn.qkv_proj",
                "fused_mlp_12": "gate_up_proj",
            })

        # GPTBigCode

        if arch_string == "GPTBigCodeForCausalLM":
            arch_recognized = True
            self.keymap = bigcode_keymap
            self.lm.layer_keys += \
                layer_keys_gpt2_norms + \
                layer_keys_gpt2_attn + \
                layer_keys_gpt2_mlp
            self.lm.expect_keys += \
                expect_keys_gpt2
            self.lm.keys.update({
                "norm_eps": "layer_norm_epsilon",
                "mlp_gate": None,
                "mlp_up": ".mlp.c_fc",
                "mlp_down": ".mlp.c_proj",
                "lm_head": "model.embed_tokens",
                "norm_1": ".ln_1",
                "norm_2": ".ln_2",
                "fused_qkv": ".self_attn.c_attn",
                "learned_pos_emb": "model.wpe",
            })
            self.lm.mlp_act_func = "gelu"
            self.lm.norm = "layernorm"
            self.lm.rope_style = RopeStyle.NONE
            self.lm.mqa = True
            self.lm.attention_bias_qkv = True
            self.lm.attention_bias_o = True
            self.lm.mlp_bias = True
            self.lm.mlp_gate = False

        # GPT2

        if arch_string == "GPT2LMHeadModel":
            arch_recognized = True
            self.keymap = gpt2_keymap
            self.lm.layer_keys += \
                layer_keys_gpt2_norms + \
                layer_keys_gpt2_attn + \
                layer_keys_gpt2_mlp
            self.lm.expect_keys += \
                expect_keys_gpt2
            self.lm.keys.update({
                "norm_eps": "layer_norm_epsilon",
                "mlp_gate": None,
                "mlp_up": ".mlp.c_fc",
                "mlp_down": ".mlp.c_proj",
                "lm_head": "model.embed_tokens",
                "norm_1": ".ln_1",
                "norm_2": ".ln_2",
                "fused_qkv": ".self_attn.c_attn",
                "learned_pos_emb": "model.wpe",
            })
            self.lm.mlp_act_func = "gelu"
            self.lm.norm = "layernorm"
            self.lm.rope_style = RopeStyle.NONE
            self.lm.default_inner_dim_mult = 4
            self.lm.attention_bias_qkv = True
            self.lm.attention_bias_o = True
            self.lm.mlp_bias = True
            self.lm.mlp_gate = False
            self.orig_weights_transposed = True

        # MiniCPM

        if arch_string == "MiniCPMForCausalLM":
            arch_recognized = True
            self.lm.layer_keys += \
                layer_keys_llama_norms + \
                layer_keys_llama_attn + \
                layer_keys_llama_mlp
            self.lm.expect_keys += \
                expect_keys_llama
            self.lm.logit_scale_basedim = True

        # InternLM2

        if arch_string == "InternLM2ForCausalLM":
            arch_recognized = True
            self.keymap = internlm2_keymap
            self.lm.layer_keys += \
                layer_keys_internlm2_norms + \
                layer_keys_internlm2_attn + \
                layer_keys_internlm2_mlp
            self.lm.expect_keys += \
                expect_keys_llama
            self.lm.keys.update({
                "mlp_gate": ".feed_forward.w1",
                "mlp_up": ".feed_forward.w3",
                "mlp_down": ".feed_forward.w2",
                "norm_1": ".attention_norm",
                "norm_2": ".ffn_norm",
                "fused_qkv": ".self_attn.wqkv",
            })
            self.lm.fused_qkv_altpack = True

        # Index

        if arch_string == "IndexForCausalLM":
            arch_recognized = True
            self.lm.layer_keys += \
                layer_keys_llama_norms + \
                layer_keys_llama_attn + \
                layer_keys_llama_mlp
            self.lm.expect_keys += \
                expect_keys_llama

        # Granite (v3)

        if arch_string == "GraniteForCausalLM":
            arch_recognized = True
            self.lm.layer_keys += \
                layer_keys_llama_norms + \
                layer_keys_llama_attn + \
                layer_keys_llama_mlp
            self.lm.expect_keys += \
                expect_keys_llama

        # GLM4

        if arch_string == "Glm4ForCausalLM":
            arch_recognized = True
            self.lm.layer_keys += \
                layer_keys_glm4_norms + \
                layer_keys_llama_attn + \
                layer_keys_phi3_mlp
            self.lm.expect_keys += \
                expect_keys_llama
            self.lm.supports_tp = True
            self.lm.rope_style = RopeStyle.GPTJ
            self.lm.keys.update({
                "fused_mlp_12": "gate_up_proj",
                "lm_head": "model.embed_tokens",
                "norm_1": ".input_layernorm",
                "norm_1_post": ".post_self_attn_layernorm",
                "norm_2": ".post_attention_layernorm",
                "norm_2_post": ".post_mlp_layernorm",
            })
            self.lm.attention_bias_qkv = read_config.get("attention_bias", False)

        # Llama (default + fallback)

        if arch_string != "LlamaForCausalLM" and not arch_recognized:
            print(f" !! Warning, unknown architecture: {arch_string}")
            print(f" !! Loading as LlamaForCausalLM")
            self.arch_string = "LlamaForCausalLM"
        if not arch_recognized:
            self.lm.layer_keys += \
                layer_keys_llama_norms + \
                layer_keys_llama_attn + \
                layer_keys_llama_mlp
            self.lm.expect_keys += \
                expect_keys_llama
            self.lm.supports_tp = True

        # Arch overrides

        if read_config.get("attention_bias", False) and not (self.lm.attention_bias_qkv or self.lm.attention_bias_o):
            self.lm.attention_bias_qkv = True
            self.lm.attention_bias_o = True

        if read_config.get("mlp_bias", False):
            self.lm.mlp_bias = True

        if read_config.get("tie_word_embeddings", False):
            if ["lm_head"] in self.lm.expect_keys:
                self.lm.expect_keys.remove(["lm_head"])
                self.lm.keys.update({
                    "lm_head": "model.embed_tokens",
                })

        # Sanity checks

        if self.lm.residual_stream_fp32:
            assert self.lm.keys["norm_1_post"] and self.lm.keys["norm_2_post"], \
                "FP32 residual stream only implemented for arch with post layernorms"

    def make_fused_mlp(self):

        for x in layer_keys_llama_mlp: self.lm.layer_keys.remove(x)
        self.lm.layer_keys += layer_keys_llama_mlp_swiglu
        self.lm.keys.update({
            "fused_mlp_12": layer_keys_llama_mlp_swiglu[0][0],
            "fused_mlp_3": layer_keys_llama_mlp_swiglu[1][0],
        })
