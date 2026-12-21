from __future__ import annotations

import torch
import math
from exllamav2.stloader import STFile, cleanup_stfiles
from exllamav2.architecture import ExLlamaV2ArchParams, no_default
import os, glob, json
from typing import Any, Dict, List, TypeVar, Union, cast

T = TypeVar('T')

def read(
    input_dict: dict[str, Any],
    expected_type: type | list[type],
    keys: str | list[str],
    default = no_default,
    opt_subkey: str | None = None
) -> T:

    expected_types = expected_type if isinstance(expected_type, list) else [expected_type]

    if isinstance(keys, str): keys = [keys]

    if opt_subkey is not None:
        keys = keys + [opt_subkey + "->" + k for k in keys]

    for key in keys:
        input_dict_s = input_dict

        key_split = key.split("->")
        for subk in key_split[:-1]:
            input_dict_s = input_dict_s.get(subk, None)
            if not input_dict_s:
                key = None
                break
        if key is None: continue
        key = key_split[-1]

        x = input_dict_s.get(key, None)
        if x is not None:

            if expected_type == float and isinstance(x, int):
                x = float(x)
            if expected_type == int and isinstance(x, float) and x == int(x):
                x = int(x)

            for t in expected_types:
                if isinstance(x, t):
                    return cast(T, x)
            raise TypeError(f"Value for {key} is not of expected type {expected_type}")

    if default != no_default: return default
    raise ValueError(f"Missing any of the following keys: {keys}")


class ExLlamaV2Config:

    model_dir: str | None                       # Directory containing model files

    max_seq_len: int                            # Maximum sequence length. Sequences longer than this will throw an exception
    max_batch_size: int                         # Maximum size of batches to process
    max_input_len: int                          # Maximum length of input IDs in a single forward pass. Sequences longer than this will be processed in multiple steps
    max_attention_size: int                     # Sequences will be processed in chunks to keep the size of the attention weights matrix <= this
    max_output_len: int | None                  # Maximum number of output tokens per forward pass

    scale_pos_emb: float                        # Factor by which to scale positional embeddings, e.g. for 4096-token sequence use a scaling factor of 2.0, requires finetuned model or LoRA
    scale_alpha_value: float                    # Alpha value for NTK RoPE scaling. Similar to compress_pos_emb but works without finetuned model

    no_flash_attn: bool                         # Implementation will automatically use flash-attn-2 when available, set True to override
    no_xformers: bool                           # Implementation will automatically use xformers for sm<80 when available, unless flash-attn-2 is available, set True to override
    no_sdpa: bool                               # Do not use Torch SDPA even if causal_lower_right bias is available (seems to be unreliable on ROCm (?))
    load_in_q4: bool                            # Load float linear layers in Q4 format (for test/dev purposes, not performant)
    no_graphs: bool                             # Do not use CUDA graphs

    max_dq_size: int                            # Max number of elements to dequantize at once

    # Loaded/set by .prepare():

    architecture: str
    arch: ExLlamaV2ArchParams

    model_config: str
    tensor_file_map: dict
    tensor_files: list

    tokenizer_path: str

    bos_token_id: int
    eos_token_id: int
    pad_token_id: int

    hidden_size: int
    initializer_range: float
    intermediate_size: int
    num_attention_heads: int
    num_key_value_heads: int
    num_key_value_groups: int
    num_hidden_layers: int
    norm_eps: float | None
    vocab_size: int
    rotary_embedding_base: float
    rotary_embedding_base_alt: float | None
    pos_id_index: int
    scale_pos_emb_alt: float | None
    scale_long_factor: list[float] | None
    scale_short_factor: list[float] | None
    alt_rope_method: str | None
    original_max_seq_len: int
    head_dim: int
    num_experts: int | None
    num_experts_per_token: int | None
    logit_scale: float
    scale_depth: float
    scale_emb: float
    use_qk_norm: bool
    query_pre_attn_scalar: float | None
    final_logit_softcapping: float | None
    attn_logit_softcapping: float | None
    sliding_window: int
    sliding_window_pattern: int
    norm_head: int | None
    l3_rope_factor: float | None
    l3_rope_low_freq_factor: float | None
    l3_rope_high_freq_factor: float | None
    l3_rope_original_max_position_embeddings: int | None
    yarn_rope_factor: float | None
    yarn_rope_original_max_position_embeddings: int | None
    yarn_rope_beta_fast: float | None
    yarn_rope_beta_slow: float | None
    yarn_rope_attention_factor: float | None
    yarn_rope_mscale: float | None
    yarn_rope_mscale_all_dim: float | None
    checkpoint_fused_mlp: bool
    checkpoint_offset_qzeros: bool
    mrope_section: list | None
    attention_multiplier: float | None
    partial_rotary_factor: float | None

    # Per-layer attention geometry (Gemma-4). PLAN.md §2.1.
    layer_types: list[str] | None
    global_head_dim: int
    num_global_key_value_heads: int
    attention_k_eq_v: bool
    v_norm: bool
    layer_scalar: bool
    rope_partial_rotary_factor_global: float
    rope_type_global: str
    rope_theta_global: float
    rope_theta_local: float

    # SWA KV compression (workstream ③). PLAN.md §4.3 Phase 3F.
    sliding_window_overp: int | None
    swa_compression: bool

    no_flashinfer: bool

    vision_model_type: str | None
    vision_head_dim: int | None
    vision_num_attention_heads: int | None
    vision_num_key_value_heads: int | None
    vision_num_key_value_groups: int | None
    vision_hidden_size: int | None
    vision_intermediate_size: int | None
    vision_merger_intermediate_size: int | None
    vision_hidden_act: str | None
    vision_rope_theta: float | None
    vision_feature_layer: int | None
    vision_patch_size: dict | None
    vision_image_mean: list | None
    vision_image_std: list | None
    vision_resample: int | None
    vision_rescale_factor: float | None
    vision_size: dict | None
    vision_num_channels: int | None
    vision_num_layers: int | None
    vision_spatial_merge_size: int | None
    vision_spatial_patch_size: int | None
    vision_min_pixels: int | None
    vision_max_pixels: int | None
    vision_temporal_patch_size: int | None
    vision_max_size: int | None
    vision_fullatt_block_indexes: list | None
    vision_window_size: int | None

    # Deprecated fields, kept for compatibiltiy

    fasttensors: bool                           # Fasttensors loader removed in v0.2.3


    def __init__(self,
                 model_dir: str | None = None):
        """
        :param model_dir:
            If specified, initialize ExLlamaV2Config with values read from model config.
        """

        self.max_batch_size = 1
        self.max_input_len = 2048
        self.max_attention_size = 2048**2
        self.max_output_len = None
        self.scale_pos_emb = 1.0
        self.scale_alpha_value = 1.0
        self.scale_long_factor = None
        self.scale_short_factor = None
        self.alt_rope_method = None
        self.yarn_rope_factor = None
        self.yarn_rope_original_max_position_embeddings = None
        self.yarn_rope_beta_fast = None
        self.yarn_rope_beta_slow = None
        self.yarn_rope_attention_factor = None
        self.yarn_rope_mscale = None
        self.yarn_rope_mscale_all_dim = None

        self.no_flash_attn = 'EXLLAMA_NO_FLASH_ATTN' in os.environ
        self.no_xformers = 'EXLLAMA_NO_XFORMERS' in os.environ
        self.no_sdpa = 'EXLLAMA_NO_SDPA' in os.environ
        # Change98: FlashInfer >= 0.7.4 is mandatory (hard dependency, enforced in
        # attn_backend.py). EXLLAMA_NO_FLASHINFER no longer disables it; kept as an
        # attribute (always False) for compatibility with callers that read it.
        self.no_flashinfer = False
        self.load_in_q4 = False
        self.no_graphs = 'EXLLAMA_NO_GRAPHS' in os.environ

        if model_dir is not None:
            self.model_dir = model_dir
            self.prepare()
        else:
            self.model_dir = None

        self.max_dq_size = 512*(1024**2)


    def get_layer_attn_geometry(self, layer_idx: int) -> tuple[int, int, int, bool]:
        """
        Per-layer attention geometry.

        :return:
            ``(head_dim, num_q_heads, num_kv_heads, is_full_attention)``

        For every architecture except Gemma-4 this returns the uniform config values, so callers
        see no behaviour change. Gemma-4 alternates 5 sliding layers (head_dim 256, 16 kv heads)
        with 1 full layer (head_dim 512, 4 kv heads). PLAN.md §2.2 step 1.
        """

        layer_types = getattr(self, "layer_types", None)

        if layer_types is None:
            # Uniform geometry. `is_full_attention` is True when the layer is not a sliding
            # layer, which for non-alternating architectures means every layer.
            return (self.head_dim, self.num_attention_heads, self.num_key_value_heads, True)

        assert 0 <= layer_idx < len(layer_types), \
            f"layer_idx {layer_idx} out of range for {len(layer_types)} layer_types"

        # Hybrid linear-attention layers carry no K/V cache at all (gated delta net).
        # Report zero kv heads so cache sizing / TP splits skip them; the GDN module
        # owns their recurrent state instead. newplan.md P6.
        if getattr(self, "hybrid_linear_attn", False) and layer_types[layer_idx] == "linear_attention":
            return (self.head_dim, self.num_attention_heads, 0, False)

        is_full = layer_types[layer_idx] == "full_attention"

        if is_full:
            head_dim = getattr(self, "global_head_dim", self.head_dim)
            num_kv_heads = getattr(self, "num_global_key_value_heads", self.num_key_value_heads)
        else:
            head_dim = self.head_dim
            num_kv_heads = self.num_key_value_heads

        # Q heads are the same for both layer types in Gemma-4 (32), but derive from head_dim
        # rather than assume, so an unusual checkpoint is caught by the assertion below.
        num_q_heads = self.num_attention_heads

        assert num_q_heads % num_kv_heads == 0, \
            f"Layer {layer_idx}: {num_q_heads} query heads not divisible by {num_kv_heads} kv heads"

        return (head_dim, num_q_heads, num_kv_heads, is_full)


    def layer_has_v_proj(self, layer_idx: int) -> bool:
        """
        Whether this layer carries a ``self_attn.v_proj`` weight in the checkpoint.

        Gemma-4 sets ``attention_k_eq_v``: on the layers where it applies, V is literally K and
        the checkpoint contains no ``v_proj`` tensor. This must be decided per layer, because the
        flag only affects the full-attention layers (the 512-dim ones); the sliding layers keep
        their own ``v_proj``. Verified against the real checkpoint: layer 0 has
        ``self_attn.v_proj.weight``, layer 5 does not. PLAN.md §2.5.
        """

        if not getattr(self, "attention_k_eq_v", False):
            return True

        if getattr(self, "layer_types", None) is None:
            # Non-alternating architecture: k-eq-v, if set, applies to every layer.
            return False

        _, _, _, is_full = self.get_layer_attn_geometry(layer_idx)
        return not is_full


    def get_layer_sincos_size(self, layer_idx: int) -> int:
        """
        Width of the sin/cos table this layer reads.

        This is passed to the CUDA rope kernel as ``sincos_size``; the kernel derives
        ``half_dim = sincos_size / 2`` and reads ``column + half_dim``, so it must be the *actual
        table width*.

        For proportional rope the table spans the full head_dim (512), NOT
        ``head_dim * partial_rotary_factor`` (128). Getting this wrong rotates the wrong span and
        silently corrupts the 512-dim layers. PLAN.md §2.3 / §8 trap 1.
        """

        if getattr(self, "layer_types", None) is None:
            return int(self.head_dim * self.partial_rotary_factor)

        head_dim, _, _, is_full = self.get_layer_attn_geometry(layer_idx)

        if is_full and self.rope_type_global == "proportional":
            return head_dim

        return int(head_dim * self.partial_rotary_factor)


    # Set low-mem options

    def set_low_mem(self):

        self.max_input_len = 1024
        self.max_attention_size = 1024 ** 2
        self.max_output_len = None if self.max_output_len is None else min(self.max_output_len, 1024)


    # Populate config with required files from model_dir

    def prepare(self, no_tensors: bool = False):

        assert self.model_dir is not None, "No model_dir specified in ExLlamaV2Config"
        assert os.path.exists(self.model_dir), "Can't find " + self.model_dir

        # Load config.json

        self.model_config = os.path.join(self.model_dir, "config.json")
        assert os.path.exists(self.model_config), "Can't find " + self.model_config

        with open(self.model_config, encoding = "utf8") as f:
            read_config = json.load(f)

        # Load generation_config.json

        generation_config_path = os.path.join(self.model_dir, "generation_config.json")
        if os.path.exists(generation_config_path):
            with open(generation_config_path, encoding = "utf8") as f:
                gen_config = json.load(f)
                self.generation_config = {}
                try:
                    self.generation_config['eos_token_id'] = read(gen_config, list, "eos_token_id", None)
                except (ValueError, TypeError):
                    eos_token_id_as_int = read(gen_config, int, "eos_token_id", None)
                    if eos_token_id_as_int is not None:
                        self.generation_config['eos_token_id'] = [eos_token_id_as_int]
                    else:
                        self.generation_config['eos_token_id'] = None

        # Model architecture

        assert len(read_config["architectures"]) == 1, "Multiple architectures defined in config.json"
        self.architecture = read_config["architectures"][0]
        self.arch = ExLlamaV2ArchParams(self.architecture, read_config)

        # Vocab params

        self.bos_token_id = read(read_config, int, "bos_token_id", None)  # 1
        self.eos_token_id = read(read_config, [int, list], "eos_token_id", None)  # 2
        self.pad_token_id = read(read_config, int, "pad_token_id", None)  # 0
        self.vocab_size = read(read_config, int, "vocab_size", self.arch.lm.default_vocab_size, opt_subkey = "text_config")

        # Multi-token EOS. Gemma-4 ends a turn with <turn|> (106) rather than <eos> (1), and its
        # generation_config.json lists [1, 106, 50]. Truncating to the first element means generation
        # never stops at the real end-of-turn token and runs off into a repetition tail.
        #
        # Keep the whole set. generation_config.json is preferred because it is the more specific
        # source (config.json's eos_token_id is often a subset); fall back to config.json when absent.
        # `eos_token_id` stays the first element so every existing single-token consumer still works.
        _gen_eos = getattr(self, "generation_config", {}).get("eos_token_id", None) \
            if isinstance(getattr(self, "generation_config", None), dict) else None
        _cfg_eos = self.eos_token_id

        _all_eos: list[int] = []
        for _src in (_gen_eos, _cfg_eos):
            if _src is None:
                continue
            if isinstance(_src, int):
                _src = [_src]
            for _t in _src:
                if isinstance(_t, int) and _t not in _all_eos:
                    _all_eos.append(_t)

        self.eos_token_ids: list[int] = _all_eos
        self.eos_token_id = _all_eos[0] if _all_eos else None

        # Standard params

        self.initializer_range = read(read_config, float, ["initializer_range"], 0.02)
        self.num_hidden_layers = read(read_config, int, ["num_hidden_layers", "n_layers", "n_layer"], opt_subkey = "text_config")

        # Norm params

        if self.arch.lm.keys["norm_eps"]:
            self.norm_eps = read(read_config, float, self.arch.lm.keys["norm_eps"], self.arch.lm.default_rms_norm_eps, opt_subkey = "text_config")
        else:
            self.norm_eps = 1e-5  # Torch default

        # Model dimensions

        self.hidden_size = read(read_config, int, ["hidden_size", "d_model", "n_embd"], opt_subkey = "text_config")

        # Attn params

        self.num_attention_heads = read(read_config, int, ["num_attention_heads", "n_heads", "n_head"], 0, opt_subkey = "text_config")
        self.head_dim = read(
            read_config,
            int,
            "head_dim",
            (
                self.arch.lm.default_head_dim if self.arch.lm.default_head_dim != no_default else
                (self.hidden_size // self.num_attention_heads) if self.num_attention_heads else
                no_default
            ),
            opt_subkey = "text_config"
        )

        if not self.num_attention_heads:
            if self.arch.lm.default_num_attention_heads != no_default:
                self.num_attention_heads = self.arch.lm.default_num_attention_heads
            else:
                self.num_attention_heads = self.hidden_size // self.head_dim

        if self.arch.lm.mqa:
            self.num_key_value_heads = 1
        else:
            self.num_key_value_heads = read(
                read_config,
                int,
                ["num_key_value_heads", "attn_config->kv_n_heads"],
                self.arch.lm.default_num_key_value_heads if self.arch.lm.default_num_key_value_heads != no_default else self.num_attention_heads,
                opt_subkey = "text_config",
            )
        self.num_key_value_groups = self.num_attention_heads // self.num_key_value_heads
        self.use_qk_norm = read(read_config, bool, ["use_qk_norm"], self.arch.lm.default_use_qk_norm)

        self.query_pre_attn_scalar = read(read_config, float, ["query_pre_attn_scalar"], None, opt_subkey = "text_config")
        self.attention_multiplier = read(read_config, float, ["attention_multiplier"], None, opt_subkey = "text_config")

        # Muse-Glimmer: query scale factor (applied after the scaleless q_norm) and the logit
        # output multiplier (applied before final softcap). Both default to the arch value
        # (1.0) for every other architecture.
        self.qk_scale_factor = read(read_config, float, ["qk_scale_factor"],
                                    getattr(self.arch.lm, "qk_scale_factor", 1.0), opt_subkey = "text_config")
        self.arch.lm.qk_scale_factor = self.qk_scale_factor
        self.output_multiplier = read(read_config, float, ["output_multiplier"],
                                      getattr(self.arch.lm, "output_multiplier", 1.0), opt_subkey = "text_config")

        # Per-layer attention geometry (Gemma-4). PLAN.md §2.1 step 3.
        #
        # For every other architecture these default to the uniform values already read above,
        # so get_layer_attn_geometry() returns the same tuple for every layer and nothing else
        # changes.

        self.layer_types = read(read_config, list, "layer_types", None, opt_subkey = "text_config")
        self.global_head_dim = read(read_config, int, "global_head_dim", self.head_dim, opt_subkey = "text_config")
        self.num_global_key_value_heads = read(
            read_config,
            int,
            "num_global_key_value_heads",
            self.num_key_value_heads,
            opt_subkey = "text_config",
        )
        self.attention_k_eq_v = read(read_config, bool, "attention_k_eq_v", False, opt_subkey = "text_config")
        self.v_norm = getattr(self.arch.lm, "v_norm", False)
        self.layer_scalar = getattr(self.arch.lm, "layer_scalar", False)

        # Hybrid linear-attention geometry (Qwen3.5 / Qwen3.8). newplan.md P6.
        # Gated delta net: nk key heads (also query), nv value heads (nv % nk == 0),
        # depthwise causal conv over the concatenated q/k/v channels, fp32 recurrent
        # state per value head. None for every other architecture.
        self.hybrid_linear_attn = bool(getattr(self.arch.lm, "hybrid_linear_attn", False))
        self.linear_num_key_heads = read(read_config, int, "linear_num_key_heads", None, opt_subkey = "text_config")
        self.linear_num_value_heads = read(read_config, int, "linear_num_value_heads", None, opt_subkey = "text_config")
        self.linear_key_head_dim = read(read_config, int, "linear_key_head_dim", None, opt_subkey = "text_config")
        self.linear_value_head_dim = read(read_config, int, "linear_value_head_dim", None, opt_subkey = "text_config")
        self.linear_conv_kernel_dim = read(read_config, int, "linear_conv_kernel_dim", None, opt_subkey = "text_config")
        self.mtp_num_hidden_layers = read(read_config, int, "mtp_num_hidden_layers", 0, opt_subkey = "text_config")
        # Gated-norm activation inside the delta net ("swish" == silu). The full-attention
        # output gate is sigmoid regardless (HF/vLLM/exl3 all agree).
        self.output_gate_type = read(read_config, str, "output_gate_type", "silu", opt_subkey = "text_config")

        # Qwen3.8-Flash-Next (Qwen4Exp): hyper-connections, QSA indexer, PLE n-grams.
        self.hc_count = read(read_config, int, "hc_count", 1, opt_subkey = "text_config")
        self.hc_lowrank = read(read_config, int, "hc_lowrank", 0, opt_subkey = "text_config")
        self.indexer_n_heads = read(read_config, int, "indexer_n_heads", None, opt_subkey = "text_config")
        self.indexer_kv_heads = read(read_config, int, "indexer_kv_heads", 1, opt_subkey = "text_config")
        self.indexer_head_dim = read(read_config, int, "indexer_head_dim", None, opt_subkey = "text_config")
        self.indexer_budget = read(read_config, int, "indexer_budget", 0, opt_subkey = "text_config")
        self.indexer_compress_ratio = read(read_config, int, "indexer_compress_ratio", 1, opt_subkey = "text_config")
        self.ple_layer_ids = read(read_config, list, "ple_layer_ids", None, opt_subkey = "text_config")
        self.ple_embed_dim = read(read_config, int, "ple_embed_dim", 0, opt_subkey = "text_config")
        self.ple_conv_kernel_size = read(read_config, int, "ple_conv_kernel_size", 4, opt_subkey = "text_config")
        self.ngram_size = read(read_config, int, "ngram_size", 0, opt_subkey = "text_config")
        self.heads_per_ngram = read(read_config, int, "heads_per_ngram", 0, opt_subkey = "text_config")
        self.ngram_vocab_size_base = read(read_config, int, "ngram_vocab_size_base", 0, opt_subkey = "text_config")
        self.shared_expert_intermediate_size = read(read_config, int, "shared_expert_intermediate_size", 0, opt_subkey = "text_config")
        self.norm_topk_prob = read(read_config, bool, "norm_topk_prob", True, opt_subkey = "text_config")
        if self.hybrid_linear_attn:
            assert self.linear_num_key_heads and self.linear_num_value_heads \
                and self.linear_key_head_dim and self.linear_value_head_dim \
                and self.linear_conv_kernel_dim, \
                "Hybrid architecture missing linear-attention geometry in config"
            assert self.linear_num_value_heads % self.linear_num_key_heads == 0, \
                "linear_num_value_heads must be divisible by linear_num_key_heads"
            assert self.layer_types is not None, "Hybrid architecture requires layer_types"

        # NemoChonk-Nano (Mistral Large 5): wide residual + GDP (Householder) + DSA
        # sparse MQA + latent MoE. nemochonk-plan.md.
        self.nemochonk = bool(getattr(self.arch.lm, "nemochonk", False))
        if self.nemochonk:
            self.nemo_householder = read(read_config, int, "nemo_householder", 3)
            self.nemo_expert_latent_dim = read(read_config, int, "nemo_expert_latent_dim", 768)
            self.nemo_expert_hidden_dim = read(read_config, int, "nemo_expert_hidden_dim", 4096)
            self.nemo_routed_scale = read(read_config, float, "nemo_routed_scale", 1.0)
            self.nemo_num_shared_experts = read(read_config, int, "nemo_num_shared_experts", 1)
            self.nemo_clamp_scale = read(read_config, float, "nemo_clamp_scale", 16.0)
            self.nemo_num_residuals = read(read_config, int, "nemo_num_residuals", 3)
            self.nemo_max_forget = read(read_config, float, "nemo_max_forget", 0.1)
            self.nemo_index_topk = read(read_config, int, "nemo_index_topk", 2048)
            self.nemo_index_heads = read(read_config, int, "nemo_index_heads", 4)
            self.nemo_index_head_dim = read(read_config, int, "nemo_index_head_dim", 128)
            self.nemo_index_norm_eps = read(read_config, float, "nemo_index_norm_eps", 1e-6)
            self.nemo_fp8_kv = read(read_config, bool, "nemo_fp8_kv", True)
            self.nemo_fp8_indexer = read(read_config, bool, "nemo_fp8_indexer", True)
            self.nemo_ffn_types = read(read_config, list, "nemo_ffn_types", None)
            self.nemo_mixer_raw = read(read_config, list, "nemo_mixer_raw", None)
            self.nemo_ffn_raw = read(read_config, list, "nemo_ffn_raw", None)
            self.nemo_mtp = read(read_config, dict, "mtp", None)
            # The Qwen4Exp cache allocates indexer keys from indexer_head_dim.
            self.indexer_head_dim = self.nemo_index_head_dim

        # Proportional RoPE parameters for the global-attention layers. PLAN.md §2.3.
        self.rope_partial_rotary_factor_global = read(
            read_config,
            float,
            "rope_parameters->full_attention->partial_rotary_factor",
            1.0,
            opt_subkey = "text_config",
        )
        self.rope_type_global = read(
            read_config,
            str,
            "rope_parameters->full_attention->rope_type",
            "default",
            opt_subkey = "text_config",
        )
        self.rope_theta_global = read(
            read_config,
            float,
            "rope_parameters->full_attention->rope_theta",
            1e6,
            opt_subkey = "text_config",
        )
        self.rope_theta_local = read(
            read_config,
            float,
            "rope_parameters->sliding_attention->rope_theta",
            10000.0,
            opt_subkey = "text_config",
        )

        # Muse-Glimmer: full-attention layers are NoPE (layer_rope_theta == 0). The global
        # rope table is built as proportional with factor 0 -> zero frequencies -> sin=0 /
        # cos=1 identity, so the full layers rotate nothing while sliding layers use the alt
        # table (sliding_rope_theta). global_head_dim stays == head_dim (uniform geometry).
        if getattr(self.arch.lm, "nope_global", False):
            self.rope_type_global = "proportional"
            self.rope_partial_rotary_factor_global = 0.0

        # SWA KV compression (workstream ③). PLAN.md §4.3 Phase 3F.
        # `sliding_window_overp` gives the ring slack so a prefill chunk never has to shift
        # mid-chunk. Defaults to 2 * page_size, matching exllamav3 sliding_attn.py:281.
        self.sliding_window_overp = read(read_config, int, "sliding_window_overp", None, opt_subkey = "text_config")
        self.swa_compression = read(read_config, bool, "swa_compression", True, opt_subkey = "text_config")

        # Unsupported Gemma-4 features must fail loudly rather than silently producing garbage.
        # PLAN.md §2.1 step 4.
        _hspl = read(read_config, int, "hidden_size_per_layer_input", 0, opt_subkey = "text_config")
        assert not _hspl, \
            "Gemma-4 per-layer inputs (hidden_size_per_layer_input) are not implemented"
        # Gemma-4 MoE block (Gemma-4-26B-A4B): parallel dense MLP + routed experts.
        self.enable_moe_block = read(read_config, bool, "enable_moe_block", False, opt_subkey = "text_config")
        self.top_k_experts = read(read_config, int, "top_k_experts", 0, opt_subkey = "text_config")
        self.use_double_wide_mlp = read(read_config, bool, "use_double_wide_mlp", False, opt_subkey = "text_config")

        # Vision is out of scope for Gemma-4 (PLAN.md §2.9). Attention is therefore always
        # causal, and any non-causal span machinery must not be engaged.
        if self.arch.lm.layer_types is not None or self.layer_types is not None:
            self.arch.lm.layer_types = self.layer_types
            _bidir = read(read_config, str, "use_bidirectional_attention", None, opt_subkey = "text_config")
            assert _bidir in (None, "vision"), \
                f"Unsupported use_bidirectional_attention value: {_bidir}"

        # MLP params

        if self.arch.lm.default_inner_dim_mult is not None:
            default_intermediate_size = self.arch.lm.default_inner_dim_mult * self.hidden_size
        else:
            default_intermediate_size = no_default

        self.num_experts = read(read_config, int, ["num_local_experts", "ffn_config->moe_num_experts", "num_experts"], None, opt_subkey = "text_config")
        self.num_experts_per_token = read(read_config, int, ["num_experts_per_tok", "ffn_config->moe_top_k", "top_k_experts"], None, opt_subkey = "text_config")

        if self.arch.lm.is_moe:
            # MoE archs may carry ONLY moe_intermediate_size (Qwen4-Exp) or both
            # (Gemma-4-26B: dense MLP + MoE block). Resolve the expert size first.
            self.moe_intermediate_size = read(read_config, int, ["moe_intermediate_size"],
                                              None, opt_subkey = "text_config")
            if self.moe_intermediate_size is None:
                self.moe_intermediate_size = read(
                    read_config, int,
                    ["intermediate_size", "ffn_config->ffn_hidden_size", "n_inner"],
                    default_intermediate_size, opt_subkey = "text_config")
            if getattr(self.arch.lm, "gemma4_moe_block", False):
                self.intermediate_size = read(
                    read_config, int,
                    ["intermediate_size", "ffn_config->ffn_hidden_size", "n_inner"],
                    default_intermediate_size, opt_subkey = "text_config")
            else:
                self.intermediate_size = self.moe_intermediate_size
        else:
            self.intermediate_size = read(
                read_config, int,
                ["intermediate_size", "ffn_config->ffn_hidden_size", "n_inner"],
                default_intermediate_size, opt_subkey = "text_config")
            self.moe_intermediate_size = self.intermediate_size

        # Logit/embedding/residual scale

        self.logit_scale = read(read_config, float, "logit_scale", 1)
        if self.arch.lm.logit_scale_basedim:
            dim_model_base = read(read_config, int, "dim_model_base", self.hidden_size)
            self.logit_scale /= (self.hidden_size / dim_model_base)

        logit_scaling = read(read_config, float, "logits_scaling", None)  # Granite is backwards
        if logit_scaling:
            self.logit_scale = 1.0 / logit_scaling

        self.scale_emb = read(read_config, float, ["scale_emb", "embedding_multiplier"], 1)
        residual_multiplier = read(read_config, float, "residual_multiplier", None)
        scale_depth = read(read_config, float, "scale_depth", None)
        self.scale_depth = 1
        if residual_multiplier:
            self.scale_depth = residual_multiplier
        elif scale_depth:
            self.scale_depth = scale_depth / math.sqrt(self.num_hidden_layers)

        # Both of these live under `text_config` in Gemma-4's checkpoint. Without
        # `opt_subkey = "text_config"` they silently read as None, which disables the final
        # softcap entirely: logits run unbounded, the calibration perplexity explodes to ~1e300
        # and sampling degenerates. The key is absent for architectures that do not nest it, so
        # the subkey lookup is a no-op for them.
        self.attn_logit_softcapping = read(
            read_config, float, "attn_logit_softcapping", None, opt_subkey = "text_config"
        )
        self.final_logit_softcapping = read(
            read_config, float, "final_logit_softcapping", None, opt_subkey = "text_config"
        )

        # Normalize weights in head layer

        self.norm_head = read(read_config, int, "norm_head", None)

        # Positional embeddings

        self.rotary_embedding_base = read(
            read_config,
            float,
            ["rope_theta", "attn_config->rope_theta", "rope_parameters->rope_theta"],
            self.arch.lm.default_rope_theta,
            opt_subkey = "text_config",
        )

        self.rotary_embedding_base_alt = self.arch.lm.sliding_rope_theta
        self.scale_pos_emb_alt = self.arch.lm.sliding_rope_scale
        self.pos_id_index = self.arch.lm.pos_id_index

        self.max_seq_len = read(
            read_config,
            int,
            ["max_sequence_length", "model_max_length", "max_position_embeddings", "max_seq_len", "n_positions"],
            2048,
            opt_subkey = "text_config"
        )
        self.original_max_seq_len = self.max_seq_len

        self.sliding_window = read(read_config, int, ["sliding_window", "sliding_window_size"], 0, opt_subkey = "text_config")
        self.sliding_window_pattern = read(read_config, int, ["sliding_window_pattern"], self.arch.lm.default_sliding_window_pattern)

        # Validate the computed 5:1 SWA pattern against the checkpoint's own layer_types list.
        # `sliding_window_pattern = 6` reproduces Gemma-4-31B's pattern exactly, but a future
        # checkpoint may not follow the regular pattern, so assert rather than assume.
        # PLAN.md §2.2 step 3 / §8 trap 10.
        if self.layer_types is not None:
            assert len(self.layer_types) == self.num_hidden_layers, \
                f"text_config->layer_types has {len(self.layer_types)} entries but " \
                f"num_hidden_layers is {self.num_hidden_layers}"
            if self.arch.lm.hybrid_linear_attn:
                # Qwen3.5: "linear_attention" / "full_attention", no SWA pattern to check.
                for _li, _lt in enumerate(self.layer_types):
                    assert _lt in ("linear_attention", "full_attention"), \
                        f"layer_types[{_li}] = {_lt!r} not supported by the hybrid backbone"
            else:
                for _li, _lt in enumerate(self.layer_types):
                    if self.sliding_window_pattern > 1:
                        _computed = "sliding_attention" if (_li + 1) % self.sliding_window_pattern != 0 \
                            else "full_attention"
                    else:
                        _computed = "sliding_attention" if _li % 2 == 0 else "full_attention"
                    assert _computed == _lt, \
                        f"layer_types mismatch at layer {_li}: config says {_lt!r}, " \
                        f"sliding_window_pattern={self.sliding_window_pattern} computes {_computed!r}"

        # Qwen3.5 nests partial_rotary_factor under text_config (and rope_parameters);
        # the opt_subkey lookup is a no-op for architectures that keep it top-level.
        self.partial_rotary_factor = read(
            read_config, float,
            ["partial_rotary_factor", "rope_parameters->partial_rotary_factor"],
            1.0,
            opt_subkey = "text_config",
        )

        # transformers 5.x moved rope scaling into `rope_parameters` (same schema as
        # `rope_scaling`; Mistral Medium 3.5 ships yarn there). Gemma-4's nested
        # per-layer-type rope_parameters has no top-level type/rope_type, so it falls
        # through every branch unchanged.
        rs = read(read_config, dict,
                  ["rope_scaling", "text_config->rope_scaling",
                   "rope_parameters", "text_config->rope_parameters"], None)
        if rs:
            scaling_type = rs.get("type", None)
            rope_type = rs.get("rope_type", None)
            assert not (scaling_type and rope_type) or scaling_type == rope_type, \
                "rope_scaling key has conflicting `type` and `rope_type` subkeys"
            if not scaling_type: scaling_type = rope_type
            if scaling_type == "linear":
                assert "factor" in rs, "'factor' missing from 'rope_scaling' config"
                self.scale_pos_emb = rs.get("factor", 1.0)
            if scaling_type == "su" or scaling_type == "longrope":
                assert "long_factor" in rs, "'long_factor' missing from 'rope_scaling' config ('su' mode)"
                assert "short_factor" in rs, "'short_factor' missing from 'rope_scaling' config ('su' mode)"
                assert "original_max_position_embeddings" in read_config, \
                    "'original_max_position_embeddings' required for 'su' scaling"
                self.scale_long_factor = rs["long_factor"]
                self.scale_short_factor = rs["short_factor"]
                self.original_max_seq_len = read_config["original_max_position_embeddings"]
                self.alt_rope_method = "su"
            if scaling_type == "yarn":
                self.alt_rope_method = "yarn"
                self.yarn_rope_factor = rs["factor"]
                self.yarn_rope_original_max_position_embeddings = \
                    rs.get("original_max_position_embeddings",
                           read_config.get("max_position_embeddings", self.max_seq_len))
                # Optional HF yarn knobs (Mistral Medium 3.5: beta_fast 4, beta_slow 1,
                # mscale 1.0, mscale_all_dim 0.0). Defaults match transformers.
                self.yarn_rope_beta_fast = rs.get("beta_fast", None)
                self.yarn_rope_beta_slow = rs.get("beta_slow", None)
                self.yarn_rope_attention_factor = rs.get("attention_factor", None)
                self.yarn_rope_mscale = rs.get("mscale", None)
                self.yarn_rope_mscale_all_dim = rs.get("mscale_all_dim", None)
            if scaling_type == "llama3":
                self.alt_rope_method = "llama3"
                self.l3_rope_factor = rs["factor"]
                self.l3_rope_low_freq_factor = rs["low_freq_factor"]
                self.l3_rope_high_freq_factor = rs["high_freq_factor"]
                self.l3_rope_original_max_position_embeddings = rs["original_max_position_embeddings"]
            if scaling_type == "mrope":
                self.mrope_section = rs["mrope_section"]


        # Checkpoint format (for GPTQ models)

        checkpoint_format = read(read_config, str, ["quantization_config->checkpoint_format"], None)
        self.checkpoint_offset_qzeros = (checkpoint_format == "gptq_v2")

        # Create map of model tensors

        if no_tensors: return

        self.tensor_file_map = {}

        st_pattern = os.path.join(self.model_dir, "*.safetensors")
        self.tensor_files = glob.glob(st_pattern)

        if len(self.tensor_files) == 0:
            raise ValueError(f" ## No .safetensors files found in {self.model_dir}")

        for st_file in self.tensor_files:
            f = STFile.open(st_file, keymap = self.arch.keymap)
            for key in f.get_dict():
                self.tensor_file_map[key] = st_file

        # For loading checkpoints with fused MLP layers

        _lr = getattr(self.arch.lm, "layers_root", "model.layers")
        if f"{_lr}.0.mlp.down_proj.weight" not in self.tensor_file_map and \
            f"{_lr}.0.mlp.swiglu.w12.weight" in self.tensor_file_map:
            self.checkpoint_fused_mlp = True
            self.arch.make_fused_mlp()
        else:
            self.checkpoint_fused_mlp = False

        # Make sure we found all the layers we need

        def check_keys(archparams, prefix):

            expect_keys = archparams.expect_keys.copy()

            if not self.num_experts or self.num_experts == 1:
                per_layer_keys = archparams.layer_keys
            else:
                per_layer_keys = set()
                for expert_idx in range(self.num_experts):
                    for k in archparams.layer_keys:
                        skt = [sk.replace(".*.", f".{expert_idx}.") for sk in k]
                        per_layer_keys.add(tuple(skt))
                per_layer_keys = list(per_layer_keys)

            # `layers_root` is relative to lm_prefix. Most architectures use
            # "model.layers"; Gemma-4 uses "layers" because its lm_prefix already
            # ends in `model.language_model.`. PLAN.md §2.1.
            layers_root = getattr(archparams, "layers_root", "model.layers")
            for layer_idx in range(self.num_hidden_layers):
                # Hybrid backbone (Qwen3.5): linear-attention layers carry the delta-net
                # key set, full-attention layers the usual q/k/v/o set. newplan.md P6.
                if self.hybrid_linear_attn and archparams is self.arch.lm:
                    if self.layer_types[layer_idx] == "linear_attention":
                        layer_keys = archparams.linear_layer_keys
                    else:
                        layer_keys = archparams.layer_keys
                else:
                    layer_keys = per_layer_keys
                # Gemma-4 full-attention layers are k-eq-v: they carry no v_proj at all,
                # so requiring one here would fail on the very first full layer. PLAN.md §2.5.
                skip_v_proj = not self.layer_has_v_proj(layer_idx)
                # NemoChonk blocks are keyed by the MIXER raw sublayer index (not the
                # contiguous block index): MoE tensors live at the mixer index too.
                _key_idx = self.nemo_mixer_raw[layer_idx] if getattr(archparams, "nemochonk", False) else layer_idx
                for ks in layer_keys:
                    if skip_v_proj and any("v_proj" in k for k in ks):
                        continue
                    prefixes = [f"{layers_root}.{_key_idx}.{k}" for k in ks]
                    expect_keys.append(prefixes)

            if self.arch.lm_prefix:
                expect_keys = [
                    [prefix + k for k in k2]
                    for k2 in expect_keys
                ]

            all_keys = set(self.tensor_file_map.keys())
            suffixes = [".q_weight", ".qweight", ".weight", ""]

            for prefixes in expect_keys:
                match = False
                for prefix in prefixes:
                    for suffix in suffixes:
                        if (prefix + suffix) in all_keys:
                            match = True
                            break
                        if match: break
                    if match: break
                if not match:
                    raise ValueError(f" ## Could not find {prefix}.* in model")

        check_keys(self.arch.lm, self.arch.lm_prefix)
        check_keys(self.arch.mmp, self.arch.mmp_prefix)
        check_keys(self.arch.vt, self.arch.vt_prefix)

        # Vision models

        self.vision_model_type = read(read_config, str, "vision_config->model_type", None)

        # Gemma-4 vision is explicitly out of scope (PLAN.md §2.9). The checkpoint carries a
        # vision_tower, but we must not attempt to build it: no Gemma-4 vision module exists and
        # `vlm/` is not to be extended. Force text-only so the loader skips every
        # vision_tower.* / multi_modal_projector.* tensor instead of erroring on an unknown type.
        self.vision_disabled = False
        if self.arch.arch_string in ("Gemma4ForConditionalGeneration", "Gemma4ForCausalLM",
                                     "Qwen3_5ForConditionalGeneration", "Qwen3_5ForCausalLM",
                                     "Qwen4ExpForConditionalGeneration", "Qwen4ExpForCausalLM",
                                     "MuseGlimmerForConditionalGeneration", "MuseGlimmerForCausalLM"):
            if self.vision_model_type is not None:
                self.vision_disabled = True
                self.vision_model_type = None

        if self.vision_model_type:
            self.model_config = os.path.join(self.model_dir, "preprocessor_config.json")
            assert os.path.exists(self.model_config), "Can't find " + self.model_config
            with open(self.model_config, encoding = "utf8") as f:
                read_prep_config = json.load(f)

        # TODO: Cleanup & refactor

        self.vision_fullatt_block_indexes = None

        if self.vision_model_type is None:
            pass

        elif self.vision_model_type == "siglip_vision_model":
            self.vision_num_attention_heads = read(read_config, int, ["vision_config->num_attention_heads"], no_default)
            self.vision_num_key_value_heads = read(read_config, int, ["vision_config->num_key_value_heads"], self.vision_num_attention_heads)
            self.vision_num_key_value_groups = self.vision_num_attention_heads // self.vision_num_key_value_heads
            self.vision_hidden_size = read(read_config, int, ["vision_config->hidden_size"], no_default)
            self.vision_head_dim = read(read_config, int, ["vision_config->head_dim"], self.vision_hidden_size // self.vision_num_attention_heads)
            self.multimodal_projector_bias = read(read_config, bool, ["multimodal_projector_bias"], False)

            patch_size = read(read_config, int, ["vision_config->patch_size"], no_default)
            self.vision_patch_size = {"width": patch_size, "height": patch_size}
            self.vision_hidden_act = read(read_config, str, ["vision_config->hidden_act"], "silu")
            self.vision_num_layers = read(read_config, int, ["vision_config->num_hidden_layers"], 24)
            self.vision_intermediate_size = read(read_config, int, ["vision_config->intermediate_size"], self.hidden_size)

            image_processor_type = read(read_prep_config, str, ["image_processor_type"], no_default)
            assert image_processor_type == "Gemma3ImageProcessor", \
                f"Wrong image processor type: {image_processor_type}"
            self.vision_image_mean = read(read_prep_config, list, ["image_mean"], no_default)
            self.vision_image_std = read(read_prep_config, list, ["image_std"], no_default)
            # self.vision_patch_size = read(read_prep_config, dict, ["patch_size"], no_default)
            # assert all(self.vision_patch_size.get(x) == patch_size for x in ["width", "height"]), \
            #     "Patch size inconsistency between config.json and preprocessor_config.json"
            self.vision_resample = read(read_prep_config, int, ["resample"], no_default)
            self.vision_rescale_factor = read(read_prep_config, float, ["rescale_factor"], no_default)
            self.vision_size = read(read_prep_config, dict, ["size"], no_default)
            self.vision_mm_tokens_per_image = read(read_config, int, "mm_tokens_per_image", no_default)
            self.vision_num_channels = 3
            self.vision_spatial_merge_size = 1
            self.vision_max_size = 16384
            self.vision_window_size = None


        elif self.vision_model_type == "pixtral":
            self.vision_head_dim = read(read_config, int, ["vision_config->head_dim"], no_default)
            self.vision_num_attention_heads = read(read_config, int, ["vision_config->num_attention_heads"], no_default)
            self.vision_num_key_value_heads = read(read_config, int, ["vision_config->num_key_value_heads"], self.vision_num_attention_heads)
            self.vision_num_key_value_groups = self.vision_num_attention_heads // self.vision_num_key_value_heads
            self.multimodal_projector_bias = read(read_config, bool, ["multimodal_projector_bias"], True)

            self.vision_hidden_act = read(read_config, str, ["vision_config->hidden_act"], no_default)
            self.vision_hidden_size = read(read_config, int, ["vision_config->hidden_size"], 1024)
            patch_size = read(read_config, int, ["vision_config->patch_size"], no_default)
            self.vision_rope_theta = read(read_config, int, ["vision_config->rope_theta"], no_default)
            self.vision_feature_layer = read(read_config, int, ["vision_feature_layer"], no_default)
            self.vision_num_layers = read(read_config, int, ["vision_config->num_hidden_layers"], 24)
            self.vision_intermediate_size = read(read_config, int, ["vision_config->intermediate_size"], self.hidden_size)
            self.vision_merger_intermediate_size = self.vision_intermediate_size

            image_processor_type = read(read_prep_config, str, ["image_processor_type"], no_default)
            assert image_processor_type == "PixtralImageProcessor" or image_processor_type == "PixtralImageProcessorFast", \
                f"Wrong image processor type: {image_processor_type}"
            self.vision_image_mean = read(read_prep_config, list, ["image_mean"], no_default)
            self.vision_image_std = read(read_prep_config, list, ["image_std"], no_default)
            self.vision_patch_size = read(read_prep_config, object, ["patch_size"], no_default)
            if isinstance(self.vision_patch_size, int):
                self.vision_patch_size = {"width": self.vision_patch_size, "height": self.vision_patch_size}
            assert all(self.vision_patch_size.get(x) == patch_size for x in ["width", "height"]), \
                "Patch size inconsistency between config.json and preprocessor_config.json"
            self.vision_resample = read(read_prep_config, int, ["resample"], no_default)
            self.vision_rescale_factor = read(read_prep_config, float, ["rescale_factor"], no_default)
            self.vision_size = read(read_prep_config, dict, ["size"], no_default)
            self.vision_num_channels = 3
            self.vision_spatial_merge_size = read(read_config, int, ["spatial_merge_size"], 1)
            self.vision_max_size = 16384
            self.vision_window_size = None

        elif self.vision_model_type in ["qwen2", "qwen2.5"]:
            image_processor_type = read(read_prep_config, str, ["image_processor_type"], no_default)
            if self.vision_model_type == "qwen2":
                self.vision_hidden_size = read(read_config, int, ["vision_config->embed_dim"], no_default)
                mlp_ratio = read(read_config, int, ["vision_config->mlp_ratio"], None)
                self.vision_intermediate_size = self.vision_hidden_size * mlp_ratio
                self.vision_merger_intermediate_size = self.vision_intermediate_size
                assert image_processor_type == "Qwen2VLImageProcessor", \
                    f"Wrong image processor type: {image_processor_type}"
                self.vision_window_size = None
            elif self.vision_model_type == "qwen2.5":
                self.vision_hidden_size = read(read_config, int, ["vision_config->hidden_size"], no_default)
                self.vision_intermediate_size = read(read_config, int, ["vision_config->intermediate_size"], no_default)
                self.vision_fullatt_block_indexes = read(read_config, list, ["vision_config->fullatt_block_indexes", None])
                self.vision_window_size = read(read_config, int, ["vision_config->window_size", None])
                assert image_processor_type == "Qwen2_5_VLImageProcessor" or image_processor_type == "Qwen2VLImageProcessor", \
                    f"Wrong image processor type: {image_processor_type}"
                self.vision_merger_intermediate_size = 5120  # TODO: This doesn't seem to appear in the config anywhere?

            self.vision_num_attention_heads = read(read_config, int, ["vision_config->num_heads"], no_default)
            self.vision_num_key_value_heads = self.vision_num_attention_heads
            self.vision_head_dim = self.vision_hidden_size // self.vision_num_attention_heads
            self.vision_num_key_value_groups = 1
            self.vision_hidden_act = "quickgelu"
            self.vision_spatial_merge_size = read(read_config, int, ["vision_config->spatial_merge_size"], no_default)
            self.vision_spatial_patch_size = read(read_config, int, ["vision_config->spatial_patch_size"], no_default)
            patch_size = read(read_config, int, ["vision_config->patch_size"], no_default)
            self.vision_rope_theta = read(read_config, int, ["vision_config->rope_theta"], 10000.0)
            self.vision_num_layers = read(read_config, int, ["vision_config->depth"], no_default)

            self.vision_image_mean = read(read_prep_config, list, ["image_mean"], no_default)
            self.vision_image_std = read(read_prep_config, list, ["image_std"], no_default)
            assert read(read_prep_config, int, ["patch_size"], no_default) == patch_size, \
                "Incorrect patch size in preprocessor_config.json"
            self.vision_patch_size = {"height": patch_size, "width": patch_size}
            self.vision_temporal_patch_size = read(read_prep_config, int, ["temporal_patch_size"], no_default)
            self.vision_resample = 3
            self.vision_rescale_factor = None
            assert read(read_prep_config, int, ["merge_size"], no_default) == self.vision_spatial_merge_size, \
                "Incorrect merge size in preprocessor_config.json"
            self.vision_rescale_factor = read(read_prep_config, float, ["rescale_factor"], 0.00392156862745098)
            self.vision_num_channels = 3
            self.vision_min_pixels = read(read_prep_config, int, ["min_pixels"], no_default)
            self.vision_max_pixels = read(read_prep_config, int, ["max_pixels"], no_default)
            self.vision_max_size = 16384

        else:
            print(f" !! Warning: Unsupported vision model type: {self.vision_model_type}")

        # Cleanup

        cleanup_stfiles()


    def arch_compat_overrides(self, quiet: bool = False, warn_only = False):

        from exllamav2.attn import (
            has_flash_attn,
            has_flash_attn_with_window,
            has_flash_attn_with_softcap,
            has_xformers,
            has_flashinfer,
        )

        warnings = []

        if self.arch.lm.eager_attn_only:
            warnings.append(" !! Warning: Architecture currently supports only eager attention")
            if not warn_only:
                warnings.append(" !! Warning: flash-attn, xformers and SDPA are disabled")
                self.no_flash_attn = True
                self.no_xformers = True
                self.no_sdpa = True
            else:
                warnings.append(" !! Warning: flash-attn, xformers and SDPA should be disabled for correct inference")

        # FlashInfer supports both sliding-window (`window_left`) and logit softcapping
        # (`logits_soft_cap`) natively, so the "disable flash-attn for SWA/softcap models"
        # workarounds below only apply when FlashInfer is unavailable. This is a real win: today
        # Gemma-2/3/4 fall back to _attn_torch on older flash-attn, which is much slower.
        # PLAN.md §3.5 step 6.
        use_fi = has_flashinfer and not self.no_flashinfer

        if has_flash_attn and not self.no_flash_attn and not use_fi:
            disable = False
            if self.attn_logit_softcapping and not has_flash_attn_with_softcap:
                warnings.append(" !! Warning: model requires softcap, not supported in installed version of flash-attn")
                disable = True
            if (self.arch.lm.swa or self.arch.lm.alternating_swa) and not has_flash_attn_with_window:
                warnings.append(" !! Warning: model requires SWA, not supported in installed version of flash-attn")
                disable = True
            if disable and not warn_only:
                warnings.append(" !! Warning: disabling flash-attn")
                self.no_flash_attn = True

        if has_xformers and not self.no_xformers:
            disable = False
            if self.attn_logit_softcapping:
                warnings.append(" !! Warning: model requires softcap, not supported in xformers")
                disable = True
            if self.arch.lm.swa or self.arch.lm.alternating_swa:
                warnings.append(" !! Warning: model requires SWA, not supported in xformers")
                disable = True
            if disable and not warn_only:
                warnings.append(" !! Warning: disabling xformers")
                self.no_xformers = True

        # Gemma-4's global layers have head_dim 512. FlashInfer >= 0.7.4 serves them on
        # sm86 (paged decode wrapper + single_decode, verified cos 1.0); the old
        # "512 -> MLA / torch fallback" claim was wrong for Ampere. Informational only.
        if use_fi and self.layer_types is not None and self.global_head_dim != self.head_dim:
            warnings.append(
                f" -- Note: {self.layer_types.count('full_attention')} full-attention layers have "
                f"head_dim {self.global_head_dim} and use FlashInfer (hd512 verified on sm86)"
            )

        if not quiet:
            for w in warnings:
                print(w)
