"""
DFlash drafter (z-lab/gemma-4-31B-it-DFlash) for the Gemma-4-31B target.

DFlash ("Block Diffusion for Flash Speculative Decoding", arXiv 2602.06036) is a
lightweight block-diffusion draft model. Unlike the Gemma-4 MTP assistant
(mtp_drafter.py), which cross-attends to the target's K/V one token at a time,
DFlash drafts a WHOLE BLOCK in one parallel forward:

  * The target's residual streams after layers ``target_layer_ids``
    ([1, 12, 23, 35, 46, 57] for Gemma-4-31B) are concatenated and projected by
    ``fc`` + ``hidden_norm`` into a compact context feature per token.
  * Each draft layer turns that feature into context K/V with its OWN shared
    k_proj/v_proj (the same weights the block tokens use), k_norm + RoPE them,
    and stores them in a persistent per-layer draft KV cache. Context K/V is
    therefore derived from the target's hidden states -- the draft model never
    re-processes the prompt itself.
  * A draft block is [anchor, mask x (block_size-1)]: the anchor is the last
    decided (bonus) token, the mask positions (mask_token_id = 4) are denoised
    in parallel. Queries attend to the context K/V plus the block's own K/V:
    the sliding layers (0-3) use causal + sliding-window attention, the full
    layer (4) is NON-CAUSAL (bidirectional within the block, full context).
    Block isolation across rounds comes from the cache length bookkeeping:
    the block's noise K/V sits beyond the committed context length and is
    overwritten by the next round's context feed.
  * Logits come from the TARGET's lm_head (borrowed, full fp16 copy on the
    drafter device) with the target's final_logit_softcapping (30). Embeddings
    are the target's table scaled by sqrt(hidden_size) (Gemma-4 convention,
    matching vLLM's Gemma-4 DFlash integration).

Round protocol (maps onto MTPMPDriver's bonus-eliminated mode B, W = 15):

    prefill:  target forwards the prompt, returning per-row aux states
              (the 6-layer concat) -> feed_context(aux, 0) builds the draft
              KV context [0, n_prompt).
    round:    anchor = pending bonus at position pos (KV not yet committed).
              draft_window(anchor, pos) -> W tokens at pos+1 .. pos+W.
              verify [anchor, drafts] (W+1 rows) on the target -> accept the
              longest prefix, bonus' = row m_acc. The verify's aux rows
              0..m_acc (bonus + accepted drafts) are fed back as context at
              [pos, pos+m_acc+1), overwriting the block's noise K/V.

All draft attention uses FlashInfer paged prefill (fa2 backend, sm86-verified
hd128): one wrapper for the SWA geometry (causal=True, window_left=W-1) and one
for the full geometry (causal=False), re-planned per round at the round's kv_len
(the fork's standard host-side plan contract). Norms/RoPE/softcap use the fork's
fused ext kernels (BUG 38 pattern -- no pure-torch norm chains in the hot loop).

Reference semantics: z-lab/dflash model.py (transformers) + vLLM PR #41703
(qwen3_dflash.py / dflash.py, the Gemma-4 integration).
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from exllamav2.ext import exllamav2_ext as ext_c, none_tensor


# Known geometry of z-lab/gemma-4-31B-it-DFlash (read from its config.json at
# load; these defaults document the shape).
_DFLASH_HIDDEN = 5376
_DFLASH_INTERMEDIATE = 10752
_DFLASH_LAYERS = 5
_DFLASH_LAYER_TYPES = ["sliding_attention"] * 4 + ["full_attention"]
_DFLASH_HEAD_DIM = 128
_DFLASH_NUM_Q_HEADS = 64
_DFLASH_NUM_KV_HEADS = 8
_DFLASH_SLIDING_WINDOW = 2048
_DFLASH_BLOCK_SIZE = 16
_DFLASH_MASK_TOKEN_ID = 4
_DFLASH_TARGET_LAYER_IDS = [1, 12, 23, 35, 46, 57]
_DFLASH_VOCAB = 262144
_DFLASH_ROPE_THETA = 1000000.0
_DFLASH_SOFTCAP = 30.0

_PAGE = 128          # FlashInfer page size (fork-wide convention)
_CTX_CHUNK = 2048    # context-feed GEMM chunk (bounds the fc transient VRAM)


def _rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Fused weighted RMSNorm (fp32 reduce), same math as the target's norms."""
    shape = x.shape
    x2 = x.reshape(-1, shape[-1])
    y = torch.empty_like(x2)
    ext_c.rms_norm(x2, weight, y, eps)
    return y.view(shape)


def _head_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Per-head RMSNorm, in-place. ``x`` (..., heads, hd), ``weight`` (heads, hd)
    (the loader repeats the checkpoint's shared (hd,) weight, headnorm.py style)."""
    if x.dtype != torch.half:
        x = x.to(torch.half)
    if not x.is_contiguous():
        x = x.contiguous()
    ext_c.head_norm(x, weight, none_tensor, x, eps, True)
    return x


@dataclass
class _DFlashLayer:
    layer_idx: int
    is_full: bool
    input_ln: torch.Tensor
    q_proj: torch.Tensor        # (nq*hd, hidden)
    k_proj: torch.Tensor        # (nkv*hd, hidden)
    v_proj: torch.Tensor        # (nkv*hd, hidden)
    o_proj: torch.Tensor        # (hidden, nq*hd)
    q_norm: torch.Tensor        # (nq, hd) repeated
    k_norm: torch.Tensor        # (nkv, hd) repeated
    post_attn_ln: torch.Tensor
    gate: torch.Tensor          # (inter, hidden)
    up: torch.Tensor
    down: torch.Tensor          # (hidden, inter)


class DFlashDrafter:
    """
    DFlash block-diffusion drafter. Construct with the MP target (TPProcessGroup),
    the draft checkpoint directory and a device. ``enable_mtp`` on the process
    group then supplies the full lm_head copy, the aux-tap wiring and the draft
    KV allocation (alloc_kv). Per round: draft_window(); after each verify:
    feed_verify().
    """

    is_dflash = True

    def __init__(
        self,
        target,
        draft_dir: str,
        device: int = 0,
        num_draft_tokens: int | None = None,
        sparse_head_columns: int = 0,
    ):
        self.target = target
        self.tcfg = target.config
        self.device = device
        self.dev = torch.device("cuda", device)
        self.sparse_head_columns = int(sparse_head_columns or
                                       os.environ.get("EXL2_SPARSE_DRAFT_HEAD", "0"))
        self.sparse = None   # built in set_head (the head arrives at enable time)

        self._read_config(draft_dir)

        # Default draft window: block_size - 1 (the anchor occupies one slot).
        # Trained BS16 generalizes DOWN (paper ablation); smaller windows are
        # allowed, larger ones are not.
        if num_draft_tokens is None:
            num_draft_tokens = self.block_size - 1
        assert 1 <= num_draft_tokens <= self.block_size - 1, \
            f"draft_num_tokens must be in [1, {self.block_size - 1}] for DFlash"
        self.num_draft_tokens = int(num_draft_tokens)

        # Target-side sources. The embedding table is kept as a FULL CPU copy
        # (the target's may be vocab-sharded); sqrt(hidden) is folded in once.
        self.t_embed = target.modules[0]
        self._t_embed_full = None
        if getattr(self.t_embed, "_tp_vocab_shard", None) is not None:
            _prev = self.t_embed.device_idx
            self.t_embed.device_idx = -1
            try:
                _w = self.t_embed.load_weight(cpu = True)
            finally:
                self.t_embed.device_idx = _prev
            _w = _w.data.clone()
        else:
            _w = self.t_embed.embedding.weight.data.clone()
        if getattr(self.t_embed.archparams, "normalize_embeddings", False):
            _w *= self.hidden_size ** 0.5
        self._t_embed_full = _w.half()

        self._load_weights(draft_dir)

        # Full lm_head copy + padding, supplied by enable_mtp (vocab shards are
        # gathered from the workers there). None until then.
        self.head = None
        self.head_padding = 0
        self._head_mode = "fp16"
        self._head_q = None
        self._head_s = None
        self._head_group = 0

        # Draft KV cache (per-layer K/V, position-indexed, page-aligned depth).
        # Allocated by alloc_kv at enable time with a clean allocator. Row-indexed
        # for the batch driver: _k_store[li] is (max_batch, depth, nkv, hd); the
        # k_cache/v_cache/ctx_len/_last_aux properties view the CURRENT row
        # (_cur_row), so the proven scalar methods run unchanged per row. The
        # scalar driver always uses row 0; draft_window_batch swaps rows.
        self._k_store = None     # list of (max_batch, depth, nkv, hd) fp16
        self._v_store = None
        self.max_batch = 1
        self._cur_row = 0
        self.depth = 0
        self._ring = None        # DFlash2: sliding-window ring depth (None = full)
        self._ring_start = 0
        self._ring_len = 0
        self._ring_phys = None
        self._ctx_len = [0]      # per-row committed context length (== target pos)
        self._last_aux_store = [None]  # per-row (1, n_features*hidden) CPU aux row

        # RoPE tables (own theta/hd, NEOX), built in alloc_kv.
        self._sin = None
        self._cos = None
        self._rope_maxpos = 0

        # FlashInfer prefill wrappers (eager; one per layer geometry).
        self._wrap_swa = None
        self._wrap_full = None

    # ------------------------------------------------------------------ row views
    # The scalar methods read self.k_cache[li] / self.ctx_len / self._last_aux.
    # These properties view the current row so the same code serves every batch
    # row; _set_row swaps the active row (scalar driver stays on row 0).

    @property
    def k_cache(self):
        if self._k_store is None:
            return None
        return [t[self._cur_row] for t in self._k_store]

    @property
    def v_cache(self):
        if self._v_store is None:
            return None
        return [t[self._cur_row] for t in self._v_store]

    @property
    def ctx_len(self):
        return self._ctx_len[self._cur_row]

    @ctx_len.setter
    def ctx_len(self, v):
        self._ctx_len[self._cur_row] = int(v)

    @property
    def _last_aux(self):
        return self._last_aux_store[self._cur_row]

    @_last_aux.setter
    def _last_aux(self, v):
        self._last_aux_store[self._cur_row] = v

    def _set_row(self, r: int):
        self._cur_row = int(r)

    # ------------------------------------------------------------------ config

    def _read_config(self, draft_dir: str):
        path = os.path.join(draft_dir, "config.json")
        assert os.path.exists(path), f"DFlash draft config not found: {path}"
        with open(path, encoding = "utf-8") as f:
            cfg = json.load(f)
        dc = cfg.get("dflash_config", {})

        self.hidden_size = cfg.get("hidden_size", _DFLASH_HIDDEN)
        self.intermediate_size = cfg.get("intermediate_size", _DFLASH_INTERMEDIATE)
        self.num_hidden_layers = cfg.get("num_hidden_layers", _DFLASH_LAYERS)
        self.layer_types = cfg.get("layer_types", _DFLASH_LAYER_TYPES)
        self.head_dim = cfg.get("head_dim", _DFLASH_HEAD_DIM)
        self.num_q_heads = cfg.get("num_attention_heads", _DFLASH_NUM_Q_HEADS)
        self.num_kv_heads = cfg.get("num_key_value_heads", _DFLASH_NUM_KV_HEADS)
        self.sliding_window = cfg.get("sliding_window", _DFLASH_SLIDING_WINDOW)
        self.rms_norm_eps = cfg.get("rms_norm_eps", 1e-6)
        self.vocab_size = cfg.get("vocab_size", _DFLASH_VOCAB)
        # DFlash2 (Muse-Glimmer assistant) nests block_size under dflash_config; v1 keeps
        # it top-level. Read dc first, then cfg, then the documented default.
        self.block_size = int(dc.get("block_size", cfg.get("block_size", _DFLASH_BLOCK_SIZE)))
        self.mask_token_id = int(dc.get("mask_token_id", _DFLASH_MASK_TOKEN_ID))
        self.target_layer_ids = list(dc.get("target_layer_ids", _DFLASH_TARGET_LAYER_IDS))
        self.num_target_layers = cfg.get("num_target_layers", self.tcfg.num_hidden_layers)
        # DFlash2 nests rope_theta under rope_parameters; v1 keeps it top-level.
        _rp = cfg.get("rope_parameters", {}) or {}
        self.rope_theta = float(cfg.get("rope_theta", _rp.get("rope_theta", _DFLASH_ROPE_THETA)))
        # v1 DFlash: the target's softcap governs the borrowed head. DFlash2 overrides
        # this below (its reference calls the bare, unscaled head).
        self.softcap = cfg.get("final_logit_softcapping",
                               getattr(self.tcfg, "final_logit_softcapping", _DFLASH_SOFTCAP))
        self.sm_scale = self.head_dim ** -0.5

        # DFlash2 (meta-models/Muse-Glimmer-1.5-30B-assistant, "DFlash2DraftModel"): adds a
        # two-tap dynamic grouped causal conv around each attention/MLP sublayer and a
        # low-rank pairwise candidate selector. Detected by the conv/selector fields in
        # dflash_config (absent on every v1 checkpoint). Reference math: NeMo AutoModel
        # nemo_automodel/components/speculative/dflash/draft_qwen3_dflash2.py.
        self.is_dflash2 = ("conv_kernel_size" in dc or "selector_rank" in dc)
        self.conv_kernel_size = int(dc.get("conv_kernel_size", 2))
        self.conv_group_size = int(dc.get("conv_group_size", 16))
        self.selector_rank = int(dc.get("selector_rank", 256))
        self.selector_top_k = int(dc.get("selector_top_k", 16))
        # v1 DFlash drafts against the target's TRANSFORMED logits (output_multiplier
        # then softcap); both are applied to the borrowed head. v1 targets have no
        # output_multiplier (1.0). Read from the target config.
        self.output_multiplier = float(getattr(self.tcfg, "output_multiplier", 1.0) or 1.0)
        if self.is_dflash2:
            # DFlash2's reference drafter calls bare target.lm_head (unscaled linear
            # logits) unless its OWN config declares output_multiplier /
            # final_logit_softcapping. Muse-Glimmer folds 0.196 + softcap-20 into the
            # target head; applying them compresses the unary logits ~5.1x against the
            # selector's UNSCALED pairwise scores, so candidate selection degrades
            # (exllamav3 PR 803: +28-63% decode on Muse Glimmer 1.5). The assistant
            # config declares neither -> raw logits feed the selector.
            _dm = float(dc.get("output_multiplier", cfg.get("output_multiplier", 1.0)) or 1.0)
            _dcap = float(dc.get("final_logit_softcapping",
                                 cfg.get("final_logit_softcapping", 0.0)) or 0.0)
            if _dm == 1.0 and _dcap == 0.0 and self.output_multiplier != 1.0:
                self.output_multiplier = 1.0
                self.softcap = 0.0
            assert self.hidden_size % self.conv_group_size == 0, \
                "DFlash2 hidden_size must be divisible by conv_group_size"
            # The pairwise selector indexes the full vocabulary; a sparse head subset
            # would misalign the codebooks. Force the full head for DFlash2.
            self.sparse_head_columns = 0

        assert self.hidden_size == self.tcfg.hidden_size, \
            "DFlash draft hidden size must match the target's"
        assert self.num_target_layers == self.tcfg.num_hidden_layers, \
            "DFlash draft num_target_layers must match the target's layer count"
        assert len(self.target_layer_ids) * self.hidden_size > 0
        assert all(0 <= i < self.num_target_layers for i in self.target_layer_ids)
        assert self.vocab_size == self.tcfg.vocab_size, \
            "DFlash draft vocab must match the target's (tied head)"

    # ------------------------------------------------------------------ weights

    def _load_weights(self, draft_dir: str):
        from safetensors import safe_open
        st_path = os.path.join(draft_dir, "model.safetensors")
        if not os.path.exists(st_path):
            cands = sorted(f for f in os.listdir(draft_dir) if f.endswith(".safetensors"))
            assert cands, f"no safetensors in {draft_dir}"
            st_path = os.path.join(draft_dir, cands[0])

        W = {}
        with safe_open(st_path, framework = "pt") as f:
            for k in f.keys():
                W[k] = f.get_tensor(k)

        dev = self.dev

        def g(key, dtype = torch.half):
            assert key in W, f"missing DFlash weight {key}"
            return W[key].to(dev, dtype = dtype).contiguous()

        nft = len(self.target_layer_ids)
        self.fc = g("fc.weight")                      # (hidden, nft*hidden)
        assert self.fc.shape == (self.hidden_size, nft * self.hidden_size), \
            f"fc shape {tuple(self.fc.shape)} != {(self.hidden_size, nft * self.hidden_size)}"
        self.hidden_norm = g("hidden_norm.weight")    # (hidden,)
        self.final_norm = g("norm.weight")            # (hidden,)

        self.layers = []
        kv_rows = []
        for i in range(self.num_hidden_layers):
            prefix = f"layers.{i}"
            full = self.layer_types[i] == "full_attention"
            k_proj = g(f"{prefix}.self_attn.k_proj.weight")
            v_proj = g(f"{prefix}.self_attn.v_proj.weight")
            # Fused context-KV projection: one GEMM for all layers (vLLM's
            # precompute_and_store_context_kv pattern). Row order:
            # [layer0 K | layer0 V | layer1 K | ...].
            kv_rows.append(k_proj)
            kv_rows.append(v_proj)
            self.layers.append(_DFlashLayer(
                layer_idx = i,
                is_full = full,
                input_ln = g(f"{prefix}.input_layernorm.weight"),
                q_proj = g(f"{prefix}.self_attn.q_proj.weight"),
                k_proj = k_proj,
                v_proj = v_proj,
                o_proj = g(f"{prefix}.self_attn.o_proj.weight"),
                q_norm = g(f"{prefix}.self_attn.q_norm.weight").repeat(self.num_q_heads, 1),
                k_norm = g(f"{prefix}.self_attn.k_norm.weight").repeat(self.num_kv_heads, 1),
                post_attn_ln = g(f"{prefix}.post_attention_layernorm.weight"),
                gate = g(f"{prefix}.mlp.gate_proj.weight"),
                up = g(f"{prefix}.mlp.up_proj.weight"),
                down = g(f"{prefix}.mlp.down_proj.weight"),
            ))
        self.fused_kv = torch.cat(kv_rows, dim = 0)   # (L*2*nkv*hd, hidden)

        # DFlash2: per-sublayer dynamic conv (base_kernel [2, kernel, H] = [pre/post,
        # kernel, H]; kernel_projection [2*kernel*groups, H]) and the pairwise candidate
        # selector (hidden_projection [rank, H], predecessor/successor_codebook
        # [vocab, rank]). Kept fp16 on the draft device; the conv runs in fp32.
        self.attn_conv_base = []
        self.attn_conv_proj = []
        self.mlp_conv_base = []
        self.mlp_conv_proj = []
        self.sel_hidden_proj = None
        self.sel_pred_codebook = None
        self.sel_succ_codebook = None
        if self.is_dflash2:
            for i in range(self.num_hidden_layers):
                p = f"layers.{i}"
                self.attn_conv_base.append(g(f"{p}.attention_conv.base_kernel"))
                self.attn_conv_proj.append(g(f"{p}.attention_conv.kernel_projection.weight"))
                self.mlp_conv_base.append(g(f"{p}.mlp_conv.base_kernel"))
                self.mlp_conv_proj.append(g(f"{p}.mlp_conv.kernel_projection.weight"))
            self.sel_hidden_proj = g("candidate_selector.hidden_projection.weight")
            # Codebooks are bare nn.Parameter buffers (no ".weight" suffix).
            self.sel_pred_codebook = g("candidate_selector.predecessor_codebook")
            self.sel_succ_codebook = g("candidate_selector.successor_codebook")
            assert self.sel_pred_codebook.shape == (self.vocab_size, self.selector_rank), \
                f"selector predecessor codebook {tuple(self.sel_pred_codebook.shape)}"
            assert self.sel_succ_codebook.shape == (self.vocab_size, self.selector_rank), \
                f"selector successor codebook {tuple(self.sel_succ_codebook.shape)}"

        # Weight-only quantization (EXL2_MTP_WEIGHTS = fp16/int8/int4/q6). The
        # per-round draft block (q_len <= 16) runs the fused mtp_*_gemm kernels;
        # large-m context-feed chunks use block-dequant + cuBLAS. int8 = per-group
        # 128, int4/q6 = per-group 32 (the same schemes as the EAGLE/Gemma drafters).
        from exllamav2.weight_quant import resolve_weight_mode
        self._w_mode = resolve_weight_mode("EXL2_MTP_WEIGHTS", "EXL2_MTP_INT8_W")
        self._q6_w = self._w_mode == "q6"
        self._int8_w = self._w_mode == "int8"
        self._int4_w = self._w_mode == "int4"
        self._wq = {}   # id(packed weight) -> (q, s, group, bits)
        if self._q6_w or self._int8_w or self._int4_w:
            self._quantize_weights()

    def _quantize_weights(self):
        from exllamav2.weight_quant import (quantize_q6, q6_group_for,
            quantize_int8, int8_group_for, quantize_int4, int4_group_for)
        if self._q6_w:
            quant, group_for, bits = quantize_q6, q6_group_for, 6
        elif self._int8_w:
            quant, group_for, bits = quantize_int8, int8_group_for, 8
        else:
            quant, group_for, bits = quantize_int4, int4_group_for, 4
        n = 0
        with torch.inference_mode(False):
            def pack(w):
                nonlocal n
                grp = group_for(w.shape[1])
                if grp == 0:
                    return None
                q, s = quant(w, grp)
                self._wq[id(q)] = (q, s, grp, bits)
                n += 1
                return q
            self.fc = pack(self.fc)
            for L in self.layers:
                for attr in ("q_proj", "k_proj", "v_proj", "o_proj", "gate", "up", "down"):
                    setattr(L, attr, pack(getattr(L, attr)))
            if self.fc is None or any(getattr(L, a) is None for L in self.layers
                                      for a in ("q_proj", "k_proj", "v_proj", "o_proj",
                                                "gate", "up", "down")):
                print(f"[dflash] {self._w_mode} needs a kernel-legal K "
                      f"(q6: K%4, int8: K%128, int4: K%8); staying fp16", flush=True)
                self._q6_w = self._int8_w = self._int4_w = False
                self._w_mode = "fp16"
                self._wq = {}
                return
            # fused_kv = concat of packed k/v rows; scales concat along dim 0. All
            # k/v share K=hidden and the same group, so per-row dequant stays correct.
            kv_rows, kv_scales = [], []
            for L in self.layers:
                for attr in ("k_proj", "v_proj"):
                    q, s, g, _b = self._wq[id(getattr(L, attr))]
                    kv_rows.append(q); kv_scales.append(s)
            self.fused_kv = torch.cat(kv_rows, dim=0)
            # Logical K from the packed width: int4 = 2 nibbles/byte, q6 = 4 values/3 bytes.
            packed_w = self.fused_kv.shape[1]
            logical_K = packed_w * 2 if bits == 4 else (packed_w * 4 // 3 if bits == 6 else packed_w)
            self._wq[id(self.fused_kv)] = (self.fused_kv, torch.cat(kv_scales, dim=0),
                                           group_for(logical_K), bits)
        print(f"[dflash] {self._w_mode} weight-only GEMMs enabled ({n} matrices, "
              f"per-group({self._wq[id(self.fc)][2]}))", flush=True)

    def _mm(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        """x @ w.t(); fused weight-only dequant-GEMM when w is a packed tensor.

        Small m (the per-round draft block, q_len <= 16) runs the
        mtp_{q6,int8,int4}_gemm kernel: bit-identical to dequant+matmul, ~15-40x
        faster than reconstructing every weight matrix per call (the old
        block-dequant path cost ~270 ms/draft vs ~10 ms). Large m (context-feed
        chunks, cold path) keeps block-dequant + cuBLAS: the kernels are capped at
        m <= 16 and chunking 2048 rows through them would be slower than one big
        fp16 GEMM."""
        e = self._wq.get(id(w))
        if e is not None:
            from exllamav2.weight_quant import dequant_q6, dequant_int8, dequant_int4
            from exllamav2.ext import exllamav2_ext as ext_c
            q, s, g, bits = e
            n = q.shape[0]
            # x may be 3-D (1, q_len, hidden) in the parallel block pass --
            # flatten to 2-D for the GEMM, restore the lead dims.
            shp = x.shape
            xf = x.reshape(-1, shp[-1]).contiguous()
            m = xf.shape[0]
            if m <= 16:
                if bits == 6:
                    return ext_c.mtp_q6_gemm(xf, q, s, g).view(*shp[:-1], n)
                if bits == 8:
                    return ext_c.mtp_int8_gemm(xf, q, s, g).view(*shp[:-1], n)
                return ext_c.mtp_int4_gemm(xf, q, s, g).view(*shp[:-1], n)
            deq = dequant_q6 if bits == 6 else (dequant_int8 if bits == 8 else dequant_int4)
            out = torch.empty((m, n), dtype=torch.half, device=x.device)
            blk = 2048
            for i in range(0, n, blk):
                j = min(i + blk, n)
                wb = deq(q[i:j], s[i:j], g)
                out[:, i:j] = xf @ wb.t()
                del wb
            return out.view(*shp[:-1], n)
        return x @ w.t()

    def set_head(self, weight: torch.Tensor, padding: int):
        """Full target lm_head (vocab, hidden) + tail padding row count. Supplied
        by TPProcessGroup.enable_mtp (gathered vocab shards). Honors head_weights
        (EXL2_HEAD_WEIGHTS): int8/q6/int4 keep a packed weight-only copy (~half /
        ~62% / ~quarter VRAM) instead of fp16 -- the fp16 full head was a master
        GPU OOM source at B>1. The sparse head rebuilds from dequantized rows."""
        from exllamav2.weight_quant import (resolve_weight_mode, quantize_int8,
            quantize_q6, quantize_int4, int8_group_for, q6_group_for, int4_group_for)
        self.head_padding = int(padding)
        # Quantize BEFORE crossing to the GPU. The quantize helpers are pure
        # torch (CPU-legal); the TP assembly hands us a CPU tensor. Moving the
        # full fp16 head to the drafter device first (~2 GB at Muse vocab) just
        # to quantize it was the load-time OOM even at gpu_split 16 — only the
        # packed codes + scales (~4x smaller) need device memory. fp16 mode
        # still moves the full copy (it IS the serving weight).
        w = weight.to(dtype = torch.half).contiguous()
        _hmode = resolve_weight_mode("EXL2_HEAD_WEIGHTS", "EXL2_HEAD_INT8")
        K = w.shape[1]
        self._head_mode = "fp16"
        self._head_q = None
        self._head_s = None
        self._head_group = 0
        if _hmode == "int8" and int8_group_for(K):
            self._head_group = int8_group_for(K)
            _q, _s = quantize_int8(w, self._head_group)
            self._head_q, self._head_s = _q.to(self.dev), _s.to(self.dev)
            self._head_mode = "int8"
        elif _hmode == "q6" and q6_group_for(K):
            self._head_group = q6_group_for(K)
            _q, _s = quantize_q6(w, self._head_group)
            self._head_q, self._head_s = _q.to(self.dev), _s.to(self.dev)
            self._head_mode = "q6"
        elif _hmode == "int4" and int4_group_for(K):
            self._head_group = int4_group_for(K)
            _q, _s = quantize_int4(w, self._head_group)
            self._head_q, self._head_s = _q.to(self.dev), _s.to(self.dev)
            self._head_mode = "int4"
        if self._head_mode == "fp16":
            self.head = w.to(self.dev)
        else:
            self.head = None
            _mb = (self._head_q.numel() + self._head_s.numel() * 2) / 2**20
            print(f"[dflash] full head {_hmode} weight-only ({_mb:.0f} MiB vs fp16 "
                  f"{w.numel() * 2 / 2**20:.0f} MiB)", flush = True)
            del w
        if self.sparse_head_columns > 0:
            from exllamav2.sparse_head import SparseHead, stats_key_for
            from exllamav2.weight_quant import resolve_sparse_weight_mode
            _smode = resolve_sparse_weight_mode(getattr(self, "_w_mode", "fp16"))
            _skw = dict(int8=(_smode == "int8"), int4=(_smode == "int4"), q6=(_smode == "q6"))
            _skey = stats_key_for(getattr(self.tcfg, "model_dir", "model"), self.vocab_size)
            if self._head_mode == "fp16":
                self.sparse = SparseHead(
                    self.head, self.sparse_head_columns, _skey,
                    self.vocab_size, self.dev, **_skw)
            else:
                # Quantized full head: provider mode (no fp16 copy). Rebuild fetches
                # dequantized rows; the probe uses the quantized serving GEMM.
                self.sparse = SparseHead(
                    None, self.sparse_head_columns, _skey,
                    self.vocab_size, self.dev,
                    full_logits_fn=self._head_logits, full_rows_fn=self._head_rows,
                    **_skw)

    def _head_logits(self, x: torch.Tensor) -> torch.Tensor:
        """Dense draft logits over the full head (fp16 or weight-only quantized)."""
        from exllamav2.ext import exllamav2_ext as ext_c
        shp = x.shape
        if self._head_mode == "fp16":
            return x @ self.head.t()
        xf = x.reshape(-1, shp[-1]).contiguous()
        if self._head_mode == "int8":
            out = ext_c.mtp_int8_gemm(xf, self._head_q, self._head_s, self._head_group)
        elif self._head_mode == "q6":
            out = ext_c.mtp_q6_gemm(xf, self._head_q, self._head_s, self._head_group)
        else:
            out = ext_c.mtp_int4_gemm(xf, self._head_q, self._head_s, self._head_group)
        return out.view(*shp[:-1], self._head_q.shape[0])

    def _head_rows(self, ids: torch.Tensor) -> torch.Tensor:
        """Dequantized full-head rows for the sparse-head rebuild (cold path)."""
        from exllamav2.weight_quant import dequant_int8, dequant_q6, dequant_int4
        ids = ids.to(self._head_q.device)
        q, s = self._head_q[ids], self._head_s[ids]
        if self._head_mode == "int8":
            return dequant_int8(q, s, self._head_group)
        if self._head_mode == "q6":
            return dequant_q6(q, s, self._head_group)
        return dequant_int4(q, s, self._head_group)

    # ------------------------------------------------------------------ INT8 draft KV helpers

    def _kv_quant_store(self, li, k, v, p0, rows):
        """Quantize k/v (rows, nkv, hd) fp16 to per-(token,head) INT8 + fp16 scale
        and store into the current row at [p0, p0+rows)."""
        r = self._cur_row
        ks = k.abs().amax(dim = -1, keepdim = True).clamp_min(1e-8) / 127.0
        vs = v.abs().amax(dim = -1, keepdim = True).clamp_min(1e-8) / 127.0
        kq = torch.round(k / ks).clamp_(-127, 127).to(torch.int8)
        vq = torch.round(v / vs).clamp_(-127, 127).to(torch.int8)
        if self._ring:
            idx = torch.arange(p0, p0 + rows, device = self.dev) % self._ring
            self._k_store[li][r, idx] = kq
            self._v_store[li][r, idx] = vq
            self._k_scale[li][r, idx] = ks
            self._v_scale[li][r, idx] = vs
        else:
            self._k_store[li][r, p0:p0 + rows].copy_(kq)
            self._v_store[li][r, p0:p0 + rows].copy_(vq)
            self._k_scale[li][r, p0:p0 + rows].copy_(ks)
            self._v_scale[li][r, p0:p0 + rows].copy_(vs)

    def _kv_deq_pages(self, li, n):
        """Dequant the current row's used prefix [0, n) into the shared transient
        fp16 buffers; return FlashInfer page views (reads fp16 pages)."""
        r = self._cur_row
        self._kv_deq_k[:n].copy_(self._k_store[li][r, :n].half() * self._k_scale[li][r, :n])
        self._kv_deq_v[:n].copy_(self._v_store[li][r, :n].half() * self._v_scale[li][r, :n])
        nkv, hd = self.num_kv_heads, self.head_dim
        return (self._kv_deq_k.view(-1, _PAGE, nkv, hd),
                self._kv_deq_v.view(-1, _PAGE, nkv, hd))

    def _kv_deq_ring(self, li, start, length):
        """Ring variant: dequant the logical window [start, start+length) into the
        shared transient buffers IN LOGICAL ORDER (gather by physical slot), so the
        plan's page indices are the identity arange(length) with page_size 1."""
        r = self._cur_row
        idx = torch.arange(start, start + length, device = self.dev) % self._ring
        self._kv_deq_k[:length].copy_(self._k_store[li][r, idx].half()
                                      * self._k_scale[li][r, idx])
        self._kv_deq_v[:length].copy_(self._v_store[li][r, idx].half()
                                      * self._v_scale[li][r, idx])
        nkv, hd = self.num_kv_heads, self.head_dim
        return (self._kv_deq_k.view(-1, 1, nkv, hd),
                self._kv_deq_v.view(-1, 1, nkv, hd))

    # ------------------------------------------------------------------ KV cache / rope

    def alloc_kv(self, max_seq_len: int, max_batch: int = 1):
        """Allocate the position-indexed draft KV cache (all layers, full depth).

        Like vLLM's DFlash KV spec, the sliding layers keep FULL-depth context
        (the window is applied at attention time, not by eviction): a context
        token's K/V is written once and read by every later round. Depth covers
        max_seq_len plus the block headroom, page-aligned for FlashInfer.

        Normal tensors (inference_mode(False)): enable_mtp runs under the
        loader's InferenceMode but the job thread mutates these buffers in
        place outside it (the _alloc_mtp_kv contract).
        """
        assert self._k_store is None, "alloc_kv called twice"
        # DFlash2: EVERY layer is sliding-window (bidirectional within the block),
        # so attention never reads context older than sliding_window tokens. Keep
        # only a ring of the last sliding_window + block_size positions instead of
        # full-depth KV -- ~2176 tokens/row vs max_seq_len (81920): ~30x less draft
        # KV, which makes fp16 draft KV affordable (the int8 per-(token,head) quant
        # measurably degrades draft agreement). v1 has FULL-attention layers that
        # read the whole context -> keeps the full-depth position-indexed cache.
        self._ring = None
        if self.is_dflash2:
            self._ring = ((self.sliding_window + self.block_size + _PAGE - 1)
                          // _PAGE) * _PAGE
            depth = self._ring
        else:
            depth = ((max_seq_len + self.block_size + _PAGE - 1) // _PAGE) * _PAGE
        self.depth = depth
        self.max_batch = max(1, int(max_batch))
        self._cur_row = 0
        self._ctx_len = [0] * self.max_batch
        self._last_aux_store = [None] * self.max_batch
        nkv, hd = self.num_kv_heads, self.head_dim
        # INT8-primary draft KV (mtp_kv_cache: int8 -> EXL2_EAGLE_KV): per-(token,
        # head) symmetric INT8 + fp16 scale halves the persistent draft KV (the
        # master GPU OOM source at B>1). Attention dequantizes the used prefix into
        # a shared transient fp16 buffer (FlashInfer reads fp16 pages).
        self._kv_int8 = os.environ.get("EXL2_EAGLE_KV", "").strip().lower() == "int8"
        with torch.inference_mode(False):
            _kdt = torch.int8 if self._kv_int8 else torch.half
            self._k_store = [torch.zeros((self.max_batch, depth, nkv, hd), dtype = _kdt, device = self.dev)
                             for _ in range(self.num_hidden_layers)]
            self._v_store = [torch.zeros((self.max_batch, depth, nkv, hd), dtype = _kdt, device = self.dev)
                             for _ in range(self.num_hidden_layers)]
            if self._kv_int8:
                self._k_scale = [torch.zeros((self.max_batch, depth, nkv, 1), dtype = torch.half, device = self.dev)
                                 for _ in range(self.num_hidden_layers)]
                self._v_scale = [torch.zeros((self.max_batch, depth, nkv, 1), dtype = torch.half, device = self.dev)
                                 for _ in range(self.num_hidden_layers)]
                self._kv_deq_k = torch.zeros((depth, nkv, hd), dtype = torch.half, device = self.dev)
                self._kv_deq_v = torch.zeros((depth, nkv, hd), dtype = torch.half, device = self.dev)
            # RoPE tables: own theta (1e6) and head_dim (128), NEOX style,
            # (1, 1, maxpos, hd) fp16 -- the ext_c.rope_ table contract. Positions
            # are ABSOLUTE even with the ring KV (the ring only limits stored
            # context), so the table must cover max_seq_len, not the ring depth.
            maxpos = max(max_seq_len, depth) + self.block_size + _PAGE
            inv_freq = 1.0 / (self.rope_theta ** (
                torch.arange(0, hd, 2, device = self.dev).float() / hd))
            t = torch.arange(maxpos, device = self.dev, dtype = torch.float32)
            freqs = torch.einsum("i,j->ij", t, inv_freq)
            emb = torch.cat((freqs, freqs), dim = -1)
            self._sin = emb.sin()[None, None].half()
            self._cos = emb.cos()[None, None].half()
            self._rope_maxpos = maxpos
        if self._kv_int8:
            mb = (depth * nkv * hd * 2 * self.num_hidden_layers * self.max_batch  # int8 K/V
                  + depth * nkv * 2 * 2 * self.num_hidden_layers * self.max_batch  # fp16 scales
                  + depth * nkv * hd * 2 * 2) / 2**20                              # shared deq bufs
            _klabel = "int8+fp16 scales"
        else:
            mb = depth * nkv * hd * 2 * 2 * self.num_hidden_layers * self.max_batch / 2**20
            _klabel = "fp16"
        print(f"[dflash] draft KV cache: {self.num_hidden_layers} layers x "
              f"{self.max_batch} rows x {depth} tokens x {nkv} heads x {hd} dim {_klabel} "
              f"= {mb:.0f} MiB on cuda:{self.device}", flush = True)

    def _rope(self, x: torch.Tensor, pos: int, num_heads: int):
        """In-place NEOX RoPE. x (1, rows, heads, hd); token i gets position pos+i
        (the kernel's sincos_row = past_len + row/num_heads)."""
        rows = x.shape[1]
        assert pos + rows <= self._rope_maxpos, "DFlash RoPE position overflow"
        ext_c.rope_(x.view(1, rows * num_heads, self.head_dim),
                    self._sin, self._cos, pos, num_heads, self.head_dim,
                    none_tensor, True)

    # ------------------------------------------------------------------ context feed

    def reset(self):
        """New lineage: drop all context (buffers kept; length bookkeeping only)."""
        self.ctx_len = 0
        self._last_aux = None

    def trim(self, n: int):
        """Rewind the context length to at most n (distributed rewind / cache trim).
        K/V beyond the length is never read; the next feed overwrites it."""
        if n < self.ctx_len:
            self._last_aux = None
        self.ctx_len = min(self.ctx_len, n)

    def feed_context(self, aux: torch.Tensor, p0: int):
        """Append (or overwrite) context K/V for tokens [p0, p0+rows).

        ``aux`` is (rows, n_features*hidden) -- the concatenated target residual
        states at target_layer_ids, in order. May be CPU (prefill pipe join) or
        device (verify rows). Processed in chunks to bound the fc GEMM transient.
        Overwrites are allowed (p0 <= ctx_len): the heal re-commit and the mode-A
        anchor re-feed rewrite already-committed positions.
        """
        assert self.k_cache is not None, "alloc_kv before feed_context"
        assert aux.shape[-1] == len(self.target_layer_ids) * self.hidden_size
        rows = aux.shape[0]
        if rows == 0:
            return
        assert p0 <= self.ctx_len, \
            f"DFlash context hole: feed at {p0} with ctx_len {self.ctx_len}"
        # Ring (DFlash2): total context may exceed the ring -- only the last
        # ring_depth positions are kept (attention never reads older). Each
        # chunk must fit the ring so a wrapped write never overwrites itself.
        assert self._ring or p0 + rows <= self.depth, \
            "DFlash context exceeds draft KV depth"
        assert not self._ring or _CTX_CHUNK <= self._ring, \
            "DFlash context chunk exceeds ring depth"
        nkv, hd = self.num_kv_heads, self.head_dim
        L = self.num_hidden_layers
        for s in range(0, rows, _CTX_CHUNK):
            e = min(s + _CTX_CHUNK, rows)
            a = aux[s:e].to(self.dev, dtype = torch.half, non_blocking = True)
            fused = _rmsnorm(self._mm(a, self.fc), self.hidden_norm, self.rms_norm_eps)
            kv = self._mm(fused, self.fused_kv).view(e - s, L, 2, nkv, hd)
            for li in range(L):
                k = kv[:, li, 0].contiguous()
                _head_rmsnorm(k, self.layers[li].k_norm, self.rms_norm_eps)
                self._rope(k.view(1, e - s, nkv, hd), p0 + s, nkv)
                if self._kv_int8:
                    self._kv_quant_store(li, k, kv[:, li, 1], p0 + s, e - s)
                elif self._ring:
                    idx = torch.arange(p0 + s, p0 + e, device = self.dev) % self._ring
                    self.k_cache[li][idx] = k
                    self.v_cache[li][idx] = kv[:, li, 1]
                else:
                    self.k_cache[li][p0 + s : p0 + e].copy_(k)
                    self.v_cache[li][p0 + s : p0 + e].copy_(kv[:, li, 1])
        self.ctx_len = p0 + rows
        # CPU invariant: the mode-A re-feed cats this row with the verify aux,
        # which always arrives on CPU from the pipe boundary (dflash3.txt:
        # cuda:0 vs cpu cat mismatch). 64 KB -- device residency buys nothing.
        self._last_aux = aux[-1:].to("cpu", dtype = torch.half).clone()

    def feed_verify(self, vaux: torch.Tensor, m_acc: int, pos: int, mode_b: bool):
        """Post-acceptance context feed from the verify window's aux rows.

        Mode B: verify rows 0..m_acc are [bonus@pos, accepted drafts@pos+1..]
        -> feed at pos. Mode A: the verify covers only the drafts (at pos..);
        the anchor at pos-1 had its context K/V overwritten by the block's
        noise K/V during drafting, so re-feed its stored aux row first.

        ``vaux`` is (rows, n_features*hidden) -- the verify window's aux states,
        consumed (copied off the graph's static buffer) by the driver.
        """
        if mode_b:
            self.feed_context(vaux[: m_acc + 1], pos)
        else:
            assert self._last_aux is not None, \
                "DFlash mode-A feed needs the anchor aux row (heal re-commit)"
            self.feed_context(torch.cat([self._last_aux, vaux[:m_acc]], dim = 0),
                              pos - 1)

    # ------------------------------------------------------------------ per-row / batch
    # The batch driver (MTPMPBatchDriver) arms/feeds/drafts each cache row. These
    # swap the active row view and reuse the proven scalar methods. Mode B: the
    # anchor is the row's pending bonus at its frontier pos (== ctx_len).

    def feed_context_row(self, r: int, aux: torch.Tensor, p0: int):
        self._set_row(r)
        self.feed_context(aux, p0)

    def feed_verify_row(self, r: int, vaux, m_acc: int, pos: int, mode_b: bool):
        self._set_row(r)
        self.feed_verify(vaux, m_acc, pos, mode_b)

    def trim_row(self, r: int, n: int):
        self._set_row(r)
        self.trim(n)

    def reset_row(self, r: int):
        self._set_row(r)
        self.reset()

    def clone_context_row(self, src: int, dst: int, n: int):
        """Cross-slot prompt-cache clone: copy src row's draft context [0, n) to
        dst (the target KV is cloned separately by clone_row)."""
        if src == dst:
            self.trim_row(dst, n)
            return
        if self._ring:
            # Only the last ring_depth positions exist; both rows share the same
            # modulo mapping, so copy the surviving physical slots in place.
            take = min(n, self._ring)
            idx = torch.arange(n - take, n, device = self.dev) % self._ring
            for li in range(self.num_hidden_layers):
                self._k_store[li][dst, idx] = self._k_store[li][src, idx]
                self._v_store[li][dst, idx] = self._v_store[li][src, idx]
                if self._kv_int8:
                    self._k_scale[li][dst, idx] = self._k_scale[li][src, idx]
                    self._v_scale[li][dst, idx] = self._v_scale[li][src, idx]
        else:
            for li in range(self.num_hidden_layers):
                self._k_store[li][dst, :n].copy_(self._k_store[li][src, :n])
                self._v_store[li][dst, :n].copy_(self._v_store[li][src, :n])
                if self._kv_int8:
                    self._k_scale[li][dst, :n].copy_(self._k_scale[li][src, :n])
                    self._v_scale[li][dst, :n].copy_(self._v_scale[li][src, :n])
        self._ctx_len[dst] = min(n, self._ctx_len[src])
        self._last_aux_store[dst] = (self._last_aux_store[src].clone()
                                     if self._last_aux_store[src] is not None else None)

    def export_row(self, row: int):
        """Cold-tier offload: D2H this row's aux-fed draft context [0, ctx_len)
        (per-layer K/V + int8 scales + the mode-A anchor aux row). Master-local
        (the drafter runs on the master alone), travels in the bundle's master
        payload like the built-in MTP row. Returns None when the row is empty."""
        n = int(self._ctx_len[row])
        if n <= 0 or self._k_store is None:
            return None
        if self._ring:
            # Export the surviving window in LOGICAL order (oldest -> newest);
            # the absolute positions are recoverable from ctx_len + row count.
            take = min(n, self._ring)
            idx = torch.arange(n - take, n, device = self.dev) % self._ring
            _k = [self._k_store[li][row, idx].detach().cpu() for li in range(self.num_hidden_layers)]
            _v = [self._v_store[li][row, idx].detach().cpu() for li in range(self.num_hidden_layers)]
            _ks = ([self._k_scale[li][row, idx].detach().cpu() for li in range(self.num_hidden_layers)]
                   if self._kv_int8 else None)
            _vs = ([self._v_scale[li][row, idx].detach().cpu() for li in range(self.num_hidden_layers)]
                   if self._kv_int8 else None)
        else:
            _k = [self._k_store[li][row, :n].detach().cpu() for li in range(self.num_hidden_layers)]
            _v = [self._v_store[li][row, :n].detach().cpu() for li in range(self.num_hidden_layers)]
            _ks = ([self._k_scale[li][row, :n].detach().cpu() for li in range(self.num_hidden_layers)]
                   if self._kv_int8 else None)
            _vs = ([self._v_scale[li][row, :n].detach().cpu() for li in range(self.num_hidden_layers)]
                   if self._kv_int8 else None)
        out = {
            "ctx_len": n,
            "k": _k,
            "v": _v,
            "last_aux": (self._last_aux_store[row].clone()
                         if self._last_aux_store[row] is not None else None),
        }
        if self._kv_int8:
            out["ks"] = _ks
            out["vs"] = _vs
        return out

    def import_row(self, row: int, bundle, p: int):
        """Cold-tier restore: H2D a exported draft context into this row at
        position p (partial prefixes trim to p). Mirrors clone_context_row."""
        if bundle is None or self._k_store is None:
            self._ctx_len[row] = 0
            self._last_aux_store[row] = None
            return
        n = min(int(p), int(bundle["ctx_len"]))
        if self._ring:
            # Bundle rows are logical (oldest -> newest) covering source positions
            # [ctx_len_b - take_b, ctx_len_b). Restore the rows below p at their
            # ABSOLUTE positions (same modulo mapping on every row).
            take_b = bundle["k"][0].shape[0]
            base = int(bundle["ctx_len"]) - take_b
            keep = max(0, min(n - base, take_b))
            idx = torch.arange(base, base + keep, device = self.dev) % self._ring
            for li in range(self.num_hidden_layers):
                self._k_store[li][row, idx] = bundle["k"][li][:keep].to(self.dev, non_blocking=True)
                self._v_store[li][row, idx] = bundle["v"][li][:keep].to(self.dev, non_blocking=True)
                if self._kv_int8:
                    self._k_scale[li][row, idx] = bundle["ks"][li][:keep].to(self.dev, non_blocking=True)
                    self._v_scale[li][row, idx] = bundle["vs"][li][:keep].to(self.dev, non_blocking=True)
        else:
            for li in range(self.num_hidden_layers):
                self._k_store[li][row, :n].copy_(bundle["k"][li][:n].to(self.dev, non_blocking=True))
                self._v_store[li][row, :n].copy_(bundle["v"][li][:n].to(self.dev, non_blocking=True))
                if self._kv_int8:
                    self._k_scale[li][row, :n].copy_(bundle["ks"][li][:n].to(self.dev, non_blocking=True))
                    self._v_scale[li][row, :n].copy_(bundle["vs"][li][:n].to(self.dev, non_blocking=True))
        self._ctx_len[row] = n
        if n >= int(bundle["ctx_len"]) and bundle.get("last_aux") is not None:
            self._last_aux_store[row] = bundle["last_aux"].clone()
        else:
            self._last_aux_store[row] = None

    def gather_target_batch(self, rows):
        # DFlash conditions on aux-fed context KV, not a target-KV gather. No-op;
        # record the active rows for draft_window_batch.
        self._b_rows = list(rows)

    def draft_window_batch(self, base_tok, base_state, pos, window=None):
        """(B, window) CPU drafts. Per-row mode-B draft window (anchor = pending
        bonus at the row frontier). Rows draft sequentially against their own
        context KV / FlashInfer plan -- correct at any B (B==1 is the scalar path)."""
        rows = getattr(self, "_b_rows", None) or list(range(base_tok.shape[0]))
        window = self.num_draft_tokens if window is None else int(window)
        out = []
        for bi, r in enumerate(rows):
            self._set_row(r)
            d, _ = self.draft_window(base_tok[bi:bi + 1], None, int(pos[bi]), window)
            out.append(d)
        self._set_row(0)
        return torch.cat(out, dim=0)

    def feed_verify_batch(self, rows, vaux, m_acc_list, pos_list, mode_b=True):
        """Post-acceptance aux feed for every row. vaux is (B, W+1, feat) (the
        batched verify's aux rows); row bi feeds its accepted prefix."""
        if os.environ.get("EXL2_DFLASH_BATCH_DBG") == "1":
            print(f"[dfb] vaux.shape={tuple(vaux.shape)} "
                  f"expected_feat={len(self.target_layer_ids) * self.hidden_size} "
                  f"m_acc={m_acc_list} pos={pos_list}", flush=True)
        for bi, r in enumerate(rows):
            self._set_row(r)
            self.feed_verify(vaux[bi], int(m_acc_list[bi]), int(pos_list[bi]), mode_b)
        self._set_row(0)

    # ------------------------------------------------------------------ FlashInfer

    def _ensure_wrappers(self):
        if self._wrap_swa is not None:
            return
        from exllamav2 import attn_backend
        if not attn_backend.has_flashinfer:
            raise RuntimeError(
                "DFlash drafting requires FlashInfer (Linux-only). On Windows use the "
                "MTP drafter or disable DFlash."
            )
        import flashinfer
        ws = attn_backend.FlashInferPaged._get_workspace(self.dev)
        # Eager wrappers: plan() per round at the round's kv_len (host-side),
        # run() once per layer. fa2 backend pinned (the fork's sm86-verified
        # family; auto resolves to cuDNN under graphs, irrelevant here).
        self._wrap_swa = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
            ws, "NHD", backend = "fa2")
        self._wrap_full = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
            ws, "NHD", backend = "fa2")

    def _plan(self, q_len: int, kv_len: int, ring_indices: torch.Tensor = None):
        """One single-request plan per geometry: q_len block queries over the
        kv_len prefix (context + block). Causal right-alignment puts query i at
        absolute position kv_len - q_len + i == pos + i, matching the RoPE'd
        keys. SWA: causal + window_left = W-1 (inclusive, == the reference's
        `query_pos - key_pos < sliding_window`). Full: non-causal, no window
        (bidirectional block + full context).

        ring_indices (DFlash2 ring KV): page_size 1 plan over the logical window;
        the indices map logical token -> physical ring slot (fp16 path), or the
        identity when the int8 path dequantized the window into logical order."""
        if ring_indices is not None:
            pages = kv_len
            indptr = torch.tensor([0, pages], dtype = torch.int32, device = self.dev)
            indices = ring_indices
            lpl = torch.ones(1, dtype = torch.int32, device = self.dev)
            page_size = 1
        else:
            pages = (kv_len + _PAGE - 1) // _PAGE
            indptr = torch.tensor([0, pages], dtype = torch.int32, device = self.dev)
            indices = torch.arange(pages, dtype = torch.int32, device = self.dev)
            lpl = torch.tensor([kv_len - (pages - 1) * _PAGE], dtype = torch.int32,
                               device = self.dev)
            page_size = _PAGE
        qo_indptr = torch.tensor([0, q_len], dtype = torch.int32, device = self.dev)
        # DFlash2 (Muse-Glimmer): every layer is sliding AND bidirectional within the
        # block (HF create_bidirectional_sliding_window_mask). causal=False + window_left
        # gives queries access to the whole block plus the last `sliding_window` context
        # tokens -- exactly the reference mask, since the block (<=16) is far shorter than
        # the window (2048) and there are no keys beyond the block. v1 keeps causal SWA.
        if self.is_dflash2:
            geom = ((self._wrap_swa, False, self.sliding_window - 1),
                    (self._wrap_full, False, self.sliding_window - 1))
        else:
            geom = ((self._wrap_swa, True, self.sliding_window - 1),
                    (self._wrap_full, False, -1))
        for wrap, causal, window in geom:
            wrap.plan(
                qo_indptr = qo_indptr,
                paged_kv_indptr = indptr,
                paged_kv_indices = indices,
                paged_kv_last_page_len = lpl,
                num_qo_heads = self.num_q_heads,
                num_kv_heads = self.num_kv_heads,
                head_dim_qk = self.head_dim,
                page_size = page_size,
                causal = causal,
                pos_encoding_mode = "NONE",
                window_left = window,
                logits_soft_cap = None,
                sm_scale = self.sm_scale,
                q_data_type = torch.half,
                kv_data_type = torch.half,
            )

    # ------------------------------------------------------------------ draft block

    def gather_target(self, cache):
        """Interface compatibility with the MTP driver: DFlash context arrives
        via feed_context/feed_verify, not a K/V gather. No-op."""
        pass

    def _embed(self, ids: torch.Tensor) -> torch.Tensor:
        """Target embedding rows (scale folded into the CPU table at load)."""
        tid = ids.to("cpu", non_blocking = False).long()
        e = self._t_embed_full[tid]
        return e.to(self.dev, non_blocking = True)

    # ------------------------------------------------------------------ DFlash2 conv / selector

    def _grouped_convolve(self, x, base_k, dyn, block_size):
        """Two-tap dynamic depthwise conv, block-local (NeMo _grouped_dynamic_convolve).

        out_t = sum_offset (base_k[offset, c] + dyn[t, offset, g(c)]) * x_{t-offset},
        where g(c) = c // conv_group_size and a tap never crosses a block boundary
        (block position 0 reads zero padding). x (1, q_len, H) fp16; base_k (kernel, H);
        dyn (1, q_len, kernel, groups). Computed in fp32, cast back to x.dtype.
        """
        q_len, H = x.shape[1], x.shape[2]
        cg = self.conv_group_size
        groups = H // cg
        kernel = self.conv_kernel_size
        xf = x.float().view(q_len, groups, cg)
        basef = base_k.float().view(kernel, groups, cg)
        dynf = dyn.float().view(q_len, kernel, groups)
        out = torch.zeros_like(xf)
        t_idx = torch.arange(q_len, device = x.device)
        within = t_idx % block_size
        for offset in range(kernel):
            coef = basef[offset].unsqueeze(0) + dynf[:, offset, :].unsqueeze(-1)
            if offset == 0:
                shifted = xf
            else:
                shifted = torch.zeros_like(xf)
                valid = within >= offset
                shifted[valid] = xf[(t_idx - offset)[valid]]
            out = out + coef * shifted
        return out.view(1, q_len, H).to(x.dtype)

    def _conv_prepare(self, x, base, proj, block_size):
        """Pre-sublayer conv + the post-sublayer coefficients (NeMo prepare).
        base (2, kernel, H); proj (2*kernel*groups, H). Returns (convolved, post_dyn)."""
        q_len, H = x.shape[1], x.shape[2]
        groups = H // self.conv_group_size
        kernel = self.conv_kernel_size
        dyn = self._mm(x.view(q_len, H), proj).view(1, q_len, 2, kernel, groups)
        convolved = self._grouped_convolve(x, base[0], dyn[..., 0, :, :], block_size)
        return convolved, dyn[..., 1, :, :]

    def _conv_finish(self, x, post_dyn, base, block_size):
        """Post-sublayer conv (NeMo finish), using the second base kernel."""
        return self._grouped_convolve(x, base[1], post_dyn, block_size)

    def _draft2_layers(self, x, pos, q_len):
        """DFlash2 block forward: conv around each attention/MLP sublayer. Writes the
        block (noise) K/V into the draft cache exactly like v1, then returns the
        pre-final-norm hidden states (1, q_len, H)."""
        nq, nkv, hd = self.num_q_heads, self.num_kv_heads, self.head_dim
        for li, layer in enumerate(self.layers):
            residual = x
            y = _rmsnorm(x, layer.input_ln, self.rms_norm_eps)
            y, attn_dyn = self._conv_prepare(y, self.attn_conv_base[li],
                                             self.attn_conv_proj[li], q_len)
            q = self._mm(y, layer.q_proj).view(1, q_len, nq, hd)
            _head_rmsnorm(q, layer.q_norm, self.rms_norm_eps)
            self._rope(q, pos, nq)
            k = self._mm(y, layer.k_proj).view(1, q_len, nkv, hd)
            _head_rmsnorm(k, layer.k_norm, self.rms_norm_eps)
            self._rope(k, pos, nkv)
            v = self._mm(y, layer.v_proj).view(1, q_len, nkv, hd)
            if self._ring:
                bidx = torch.arange(pos, pos + q_len, device = self.dev) % self._ring
                if self._kv_int8:
                    self._kv_quant_store(li, k.view(q_len, nkv, hd), v.view(q_len, nkv, hd), pos, q_len)
                    k_pages, v_pages = self._kv_deq_ring(li, self._ring_start, self._ring_len)
                else:
                    self.k_cache[li][bidx] = k.view(q_len, nkv, hd)
                    self.v_cache[li][bidx] = v.view(q_len, nkv, hd)
                    k_pages = self.k_cache[li].view(-1, 1, nkv, hd)
                    v_pages = self.v_cache[li].view(-1, 1, nkv, hd)
            elif self._kv_int8:
                self._kv_quant_store(li, k.view(q_len, nkv, hd), v.view(q_len, nkv, hd), pos, q_len)
                k_pages, v_pages = self._kv_deq_pages(li, pos + q_len)
            else:
                self.k_cache[li][pos : pos + q_len].copy_(k.view(q_len, nkv, hd))
                self.v_cache[li][pos : pos + q_len].copy_(v.view(q_len, nkv, hd))
                k_pages = self.k_cache[li].view(-1, _PAGE, nkv, hd)
                v_pages = self.v_cache[li].view(-1, _PAGE, nkv, hd)
            out = self._wrap_swa.run(q.view(q_len, nq, hd), (k_pages, v_pages))
            a = self._mm(out.view(1, q_len, nq * hd), layer.o_proj)
            a = self._conv_finish(a, attn_dyn, self.attn_conv_base[li], q_len)
            x = residual + a
            residual = x
            y = _rmsnorm(x, layer.post_attn_ln, self.rms_norm_eps)
            y, mlp_dyn = self._conv_prepare(y, self.mlp_conv_base[li],
                                            self.mlp_conv_proj[li], q_len)
            m = self._mm(F.silu(self._mm(y, layer.gate)) * self._mm(y, layer.up), layer.down)
            m = self._conv_finish(m, mlp_dyn, self.mlp_conv_base[li], q_len)
            x = residual + m
        return x

    def _selector_walk(self, hidden, logits, anchor, window):
        """Greedy pairwise path walk (NeMo CandidateSelector.walk, temperature 0).

        S_t(a, b) = U_t(b) + <A(a) * H(h_t), B(b)> over the top-k draft candidates;
        position 0's predecessor is the anchor, each later position's predecessor is
        the token just picked. Deterministic -> rides the driver's greedy-draft accept
        walk (BUG 104), which makes the emitted stream exactly target-autoregressive.
        hidden (1, q_len, H) post-norm; logits (1, q_len, vocab) transformed.
        """
        h_mask = hidden[0, 1:, :]                       # (W, H)
        lg = logits[0, 1:, :].float()                   # (W, vocab)
        unary, cand = torch.topk(lg, self.selector_top_k, dim = -1)   # (W, k)
        gate_h = self._mm(h_mask, self.sel_hidden_proj).float()       # (W, rank)
        pred_cb = self.sel_pred_codebook
        succ_cb = self.sel_succ_codebook
        pred = int(anchor)
        path = torch.empty(window, dtype = torch.long, device = self.dev)
        for t in range(window):
            gate = pred_cb[pred].float() * gate_h[t]    # (rank,)
            succ = succ_cb[cand[t]].float()             # (k, rank)
            scores = unary[t] + succ @ gate             # (k,)
            tok = int(cand[t, int(scores.argmax())])
            path[t] = tok
            pred = tok
        return path.view(1, window)

    def draft_window(self, last_token: torch.Tensor, last_state, pos: int,
                     window: int | None = None, return_logits: bool = False):
        """One parallel draft block. Returns ((1, window) CPU ids, None).

        ``last_token`` is the anchor (mode B: the pending bonus at ``pos``;
        mode A: the last committed token at ``pos-1``). ``last_state`` is
        ignored (DFlash conditions on context K/V, not a hidden-state seed).
        ``pos`` is the ANCHOR's absolute position; the mask queries sit at
        pos+1 .. pos+window and their argmax logits are the drafted tokens.
        """
        assert self.k_cache is not None and (self.head is not None or self._head_q is not None), \
            "DFlash drafter not enabled (alloc_kv/set_head)"
        assert pos in (self.ctx_len, self.ctx_len - 1), \
            f"DFlash anchor position {pos} vs ctx_len {self.ctx_len}"
        window = self.num_draft_tokens if window is None else int(window)
        assert 1 <= window <= self.block_size - 1
        q_len = window + 1
        kv_len = pos + q_len
        assert self._ring or kv_len <= self.depth, "DFlash block exceeds draft KV depth"

        # NORMAL tensors: the first call runs inside the loader's InferenceMode
        # (load-time warmup), but these wrappers/buffers persist and are mutated
        # in place by every later plan() from the job thread OUTSIDE it --
        # inference tensors would raise there (dflash.txt: _kv_lens_buffer.copy_).
        # Same guard as the MTP drafter's batched path (_b_ensure_wrappers/_b_plan).
        with torch.inference_mode(False):
            self._ensure_wrappers()
            if self._ring:
                # Logical attention window: the oldest key query 0 can attend is
                # pos - (sliding_window - 1); the block extends to pos + q_len.
                start = max(0, pos - (self.sliding_window - 1))
                length = pos + q_len - start
                self._ring_start = start
                self._ring_len = length
                self._ring_phys = (torch.arange(start, start + length,
                                                device = self.dev, dtype = torch.int64)
                                   % self._ring).to(torch.int32)
                # int8 dequant gathers the window into logical order -> identity
                # indices; fp16 reads the ring slots directly -> physical map.
                _ridx = (torch.arange(length, dtype = torch.int32, device = self.dev)
                         if self._kv_int8 else self._ring_phys)
                self._plan(q_len, length, ring_indices = _ridx)
            else:
                self._plan(q_len, kv_len)

        # Block input: [anchor, mask x window], target embeddings (scaled).
        ids = torch.full((1, q_len), self.mask_token_id, dtype = torch.long)
        ids[0, 0] = int(last_token.item())
        x = self._embed(ids).view(1, q_len, self.hidden_size)

        nq, nkv, hd = self.num_q_heads, self.num_kv_heads, self.head_dim
        if self.is_dflash2:
            x = self._draft2_layers(x, pos, q_len)
        else:
            for li, layer in enumerate(self.layers):
                y = _rmsnorm(x, layer.input_ln, self.rms_norm_eps)
                q = self._mm(y, layer.q_proj).view(1, q_len, nq, hd)
                _head_rmsnorm(q, layer.q_norm, self.rms_norm_eps)
                self._rope(q, pos, nq)
                k = self._mm(y, layer.k_proj).view(1, q_len, nkv, hd)
                _head_rmsnorm(k, layer.k_norm, self.rms_norm_eps)
                self._rope(k, pos, nkv)
                v = self._mm(y, layer.v_proj).view(1, q_len, nkv, hd)
                # Block (noise) K/V into the position-indexed cache; the attention
                # below reads context [0, pos) + block [pos, pos+q_len). The next
                # round's context feed overwrites the accepted prefix.
                self.k_cache[li][pos : pos + q_len].copy_(k.view(q_len, nkv, hd))
                self.v_cache[li][pos : pos + q_len].copy_(v.view(q_len, nkv, hd))
                wrap = self._wrap_full if layer.is_full else self._wrap_swa
                k_pages = self.k_cache[li].view(-1, _PAGE, nkv, hd)
                v_pages = self.v_cache[li].view(-1, _PAGE, nkv, hd)
                out = wrap.run(q.view(q_len, nq, hd), (k_pages, v_pages))
                a = self._mm(out.view(1, q_len, nq * hd), layer.o_proj)
                x = x + a
                y = _rmsnorm(x, layer.post_attn_ln, self.rms_norm_eps)
                x = x + self._mm(F.silu(self._mm(y, layer.gate)) * self._mm(y, layer.up), layer.down)

        x = _rmsnorm(x, self.final_norm, self.rms_norm_eps)
        # Sparse head probe (miss gate) on the last mask row's hidden state.
        if self.sparse is not None and self.sparse.should_probe():
            self.sparse.probe(x[:, -1:, :])
        use_sparse = self.sparse is not None and self.sparse.active
        if use_sparse:
            # Subset logits: softcap is monotonic (argmax-invariant) and the subset
            # excludes padding rows, so neither post-processing step is needed.
            logits = self.sparse.logits(x)            # (1, q_len, columns)
        else:
            logits = self._head_logits(x)             # (1, q_len, vocab)
            # Config-driven logits transforms before the selector walk: v1 DFlash
            # applies the target's softcap; DFlash2 normally runs RAW (PR 803 gate
            # in _read_config) so unary scores match the unscaled pairwise term.
            if self.output_multiplier != 1.0:
                logits = logits * self.output_multiplier
            if self.softcap:
                ext_c.softcap_(logits, float(self.softcap))
            if self.head_padding > 0:
                logits[:, :, -self.head_padding:] = -65504.
        # Mask positions only: row 0 is the anchor (already decided).
        if self.is_dflash2:
            # Pairwise greedy path walk; the anchor (row 0 token) is position 0's
            # predecessor. x is the post-final-norm hidden state.
            draft = self._selector_walk(x, logits, int(last_token.item()), window)
        else:
            draft = logits[0, 1:, :].argmax(dim = -1).view(1, window)
            if use_sparse:
                draft = self.sparse.map_ids(draft)
        return draft.cpu(), None

    # ------------------------------------------------------------------ sparse head lifecycle

    def observe_tokens(self, ids):
        """Feed prompt/generated token ids into the sparse head's frequency stats."""
        if self.sparse is not None:
            self.sparse.observe(ids)

    def refresh_sparse_head(self):
        """Job-boundary subset rebuild (DFlash drafts eagerly -- no graph to drop)."""
        if self.sparse is not None and self.sparse.rebuild():
            print(f"[dflash] sparse draft head rebuilt: "
                  f"{self.sparse.subset.shape[0]} columns", flush = True)

    # ------------------------------------------------------------------ helpers

    def footprint(self) -> int:
        n = self.fc.numel() + self.hidden_norm.numel() + self.final_norm.numel()
        n += self.fused_kv.numel()
        if self.head is not None:
            n += self.head.numel()
        elif self._head_q is not None:
            n += self._head_q.numel() // 2 + self._head_s.numel()
        for L in self.layers:
            for v in vars(L).values():
                if torch.is_tensor(v):
                    n += v.numel()
        if self.is_dflash2:
            for lst in (self.attn_conv_base, self.attn_conv_proj,
                        self.mlp_conv_base, self.mlp_conv_proj):
                n += sum(t.numel() for t in lst)
            for t in (self.sel_hidden_proj, self.sel_pred_codebook, self.sel_succ_codebook):
                if t is not None:
                    n += t.numel()
        if self.k_cache is not None:
            n += sum(t.numel() for t in self.k_cache) + sum(t.numel() for t in self.v_cache)
        return n * 2
