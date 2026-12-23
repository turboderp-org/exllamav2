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

_STALE_DBG = None


def _dflash_stale_dbg():
    # EXL2_DFLASH_STALE_DBG=1: print when a draft window is clamped past
    # rolled-back ring content (prompt-cache restore/reuse/partial on a row the
    # previous job generated past). Default OFF.
    global _STALE_DBG
    if _STALE_DBG is None:
        _STALE_DBG = os.environ.get("EXL2_DFLASH_STALE_DBG", "0") == "1"
    return _STALE_DBG


def _dflash_stale_start(ring, ctx, hi, start, pos, q_len):
    """Clamp a draft read window past rolled-back ring content (post-trim rows).

    A ring slot holds the K/V of the position LAST FED to it. After a rewind
    (trim on prompt-cache reuse/restore/partial) the high-water mark ``hi``
    (max position ever fed) exceeds the committed ``ctx``. For any read at
    logical p < ctx the slot's content is some p + j*ring (j >= 0); it equals
    p (correct) iff no later position of the class was fed, i.e. iff
    p + ring >= hi. So the wrong-read region is EXACTLY the prefix
    [0, hi - ring): every position below hi - ring reads a later position's
    K/V (the previous job's rolled-back tail, including its <|eot|> close),
    every position at/above it reads its own. (A later lower-position rewrite
    -- the re-prefilled tail [B, ctx) -- only ever FIXES its own positions, and
    a p < ctx shadowed from below would need a feed span >= ring, impossible:
    feed chunks are < ring.)

    The clamp therefore just skips the prefix part that lies in the window:
    start' = max(start, min(hi - ring, end)). ``hi <= ctx`` (nothing rolled
    back): no-op. ``hi - ring >= end`` (the whole ring is rolled back): the
    window degrades to the block's own slots [pos, pos+q_len), which the round
    writes before the read. Returns the clamped start (>= start, <= end).
    """
    if ring is None or hi <= ctx:
        return start
    end = pos + q_len
    wrong_end = hi - ring
    if wrong_end > start:
        return min(wrong_end, end)
    return start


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
        # Per-row ring high-water mark: max position ever fed to the ring. A trim
        # (prompt-cache restore/reuse/partial) rewinds _ctx_len but the rolled-back
        # span [ctx_len, ring_hi) still occupies ring slots until overwritten; the
        # draft window clamp (_dflash_stale_start) uses it to skip that content.
        self._ring_hi = [0]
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

        # Resolve the weight mode BEFORE loading so the quantizable
        # projections (fc + q/k/v/o/gate/up/down) can stay on CPU/RAM while
        # they are quantized: previously every fp16 matrix was moved to the
        # drafter device first and only then quantized in place, so GPU0
        # held the full fp16 drafter (~5 GB) plus every packed matrix and
        # the fp32 quant blocks on top of the target model (22 GB peak vs
        # 18 GB finished). Norms / conv / selector weights are not
        # quantized and still go straight to the device.
        from exllamav2.weight_quant import resolve_weight_mode
        self._w_mode = resolve_weight_mode("EXL2_MTP_WEIGHTS", "EXL2_MTP_INT8_W")
        self._q6_w = self._w_mode == "q6"
        self._int8_w = self._w_mode == "int8"
        self._int4_w = self._w_mode == "int4"
        self._wq = {}   # id(packed weight) -> (q, s, group, bits)
        _quant_mode = self._q6_w or self._int8_w or self._int4_w

        def g(key, dtype = torch.half):
            assert key in W, f"missing DFlash weight {key}"
            t = W.pop(key)          # free the RAM copy as soon as it is used
            return t.to(dev, dtype = dtype).contiguous()

        def gq(key, dtype = torch.half):
            # Quantizable matrix: CPU/RAM while quant mode, device in fp16 mode.
            assert key in W, f"missing DFlash weight {key}"
            t = W.pop(key)
            return t.to("cpu" if _quant_mode else dev, dtype = dtype).contiguous()

        nft = len(self.target_layer_ids)
        self.fc = gq("fc.weight")                      # (hidden, nft*hidden)
        assert self.fc.shape == (self.hidden_size, nft * self.hidden_size), \
            f"fc shape {tuple(self.fc.shape)} != {(self.hidden_size, nft * self.hidden_size)}"
        self.hidden_norm = g("hidden_norm.weight")    # (hidden,)
        self.final_norm = g("norm.weight")            # (hidden,)

        self.layers = []
        kv_rows = []
        for i in range(self.num_hidden_layers):
            prefix = f"layers.{i}"
            full = self.layer_types[i] == "full_attention"
            k_proj = gq(f"{prefix}.self_attn.k_proj.weight")
            v_proj = gq(f"{prefix}.self_attn.v_proj.weight")
            # Fused context-KV projection: one GEMM for all layers (vLLM's
            # precompute_and_store_context_kv pattern). Row order:
            # [layer0 K | layer0 V | layer1 K | ...].
            kv_rows.append(k_proj)
            kv_rows.append(v_proj)
            self.layers.append(_DFlashLayer(
                layer_idx = i,
                is_full = full,
                input_ln = g(f"{prefix}.input_layernorm.weight"),
                q_proj = gq(f"{prefix}.self_attn.q_proj.weight"),
                k_proj = k_proj,
                v_proj = v_proj,
                o_proj = gq(f"{prefix}.self_attn.o_proj.weight"),
                q_norm = g(f"{prefix}.self_attn.q_norm.weight").repeat(self.num_q_heads, 1),
                k_norm = g(f"{prefix}.self_attn.k_norm.weight").repeat(self.num_kv_heads, 1),
                post_attn_ln = g(f"{prefix}.post_attention_layernorm.weight"),
                gate = gq(f"{prefix}.mlp.gate_proj.weight"),
                up = gq(f"{prefix}.mlp.up_proj.weight"),
                down = gq(f"{prefix}.mlp.down_proj.weight"),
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
        # In quant mode the projections above are still CPU-resident fp16 here;
        # _quantize_weights packs them on CPU and moves only q/s to the device.
        if _quant_mode:
            self._quantize_weights()
        elif self.fused_kv.device.type != "cuda":
            self.fused_kv = self.fused_kv.to(dev)

    def _quantize_weights(self):
        # CPU/RAM-first: every projection is still a CPU fp16 tensor here
        # (see _load_weights). Pack on CPU and transfer ONLY q/s to the
        # device; the fp16 source is dropped as each matrix is replaced, so
        # the device never holds fp16 + packed + fp32 quant blocks at once.
        from exllamav2.weight_quant import (quantize_q6, q6_group_for,
            quantize_int8, int8_group_for, quantize_int4, int4_group_for,
            quantize_cpu_first)
        if self._q6_w:
            quant, group_for, bits = quantize_q6, q6_group_for, 6
        elif self._int8_w:
            quant, group_for, bits = quantize_int8, int8_group_for, 8
        else:
            quant, group_for, bits = quantize_int4, int4_group_for, 4
        attrs = ("q_proj", "k_proj", "v_proj", "o_proj", "gate", "up", "down")
        # Validate EVERY K before packing anything. The old code packed as
        # it went and, on a grp==0 matrix, cleared _wq while leaving some
        # matrices already replaced by packed tensors -- a corrupt mix.
        # All-or-nothing: either every projection packs, or all stay fp16.
        all_w = [self.fc] + [getattr(L, a) for L in self.layers for a in attrs]
        if any(group_for(w.shape[1]) == 0 for w in all_w):
            print(f"[dflash] {self._w_mode} needs a kernel-legal K "
                  f"(q6: K%4, int8: K%128, int4: K%8); staying fp16", flush=True)
            self._q6_w = self._int8_w = self._int4_w = False
            self._w_mode = "fp16"
            self._wq = {}
            self.fc = self.fc.to(self.dev)
            for L in self.layers:
                for a in attrs:
                    setattr(L, a, getattr(L, a).to(self.dev))
            self.fused_kv = self.fused_kv.to(self.dev)
            return
        n = 0
        with torch.inference_mode(False):
            def pack(w):
                nonlocal n
                q, s = quantize_cpu_first(w, quant, group_for(w.shape[1]), self.dev)
                self._wq[id(q)] = (q, s, group_for(w.shape[1]), bits)
                n += 1
                return q
            self.fc = pack(self.fc)
            for L in self.layers:
                for attr in attrs:
                    setattr(L, attr, pack(getattr(L, attr)))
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
            quantize_q6, quantize_int4, int8_group_for, q6_group_for, int4_group_for,
            quantize_cpu_first)
        self.head_padding = int(padding)
        # Quantize BEFORE crossing to the GPU, on CPU/RAM regardless of the
        # caller's device: the quantize helpers allocate fp32 blocks on
        # w.device, so a GPU-resident fp16 head (~2 GB at Muse vocab) plus
        # its quant blocks was the load-time OOM even at gpu_split 16. Only
        # the packed codes + scales (~4x smaller) need device memory. fp16
        # mode still moves the full copy (it IS the serving weight).
        w = weight.detach().to(device = "cpu", dtype = torch.half).contiguous()
        _hmode = resolve_weight_mode("EXL2_HEAD_WEIGHTS", "EXL2_HEAD_INT8")
        K = w.shape[1]
        self._head_mode = "fp16"
        self._head_q = None
        self._head_s = None
        self._head_group = 0
        if _hmode == "int8" and int8_group_for(K):
            self._head_group = int8_group_for(K)
            self._head_q, self._head_s = quantize_cpu_first(
                w, quantize_int8, self._head_group, self.dev)
            self._head_mode = "int8"
        elif _hmode == "q6" and q6_group_for(K):
            self._head_group = q6_group_for(K)
            self._head_q, self._head_s = quantize_cpu_first(
                w, quantize_q6, self._head_group, self.dev)
            self._head_mode = "q6"
        elif _hmode == "int4" and int4_group_for(K):
            self._head_group = int4_group_for(K)
            self._head_q, self._head_s = quantize_cpu_first(
                w, quantize_int4, self._head_group, self.dev)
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
        """Dequantized full-head rows for the sparse-head rebuild (cold path).

        Dequantizes on CPU/RAM (the packed rows are copied to CPU first) so
        the sparse-head rebuild can quantize on CPU too and only the final
        packed subset crosses to the device; returns a CPU fp16 tensor."""
        from exllamav2.weight_quant import dequant_int8, dequant_q6, dequant_int4
        dev_ids = ids.to(self._head_q.device)
        q, s = self._head_q[dev_ids].cpu(), self._head_s[dev_ids].cpu()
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
        self._ring_hi = [0] * self.max_batch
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
        if getattr(self, "_tp_enabled", False):
            self.reset_tp(self._cur_row)
        self.ctx_len = 0
        self._ring_hi[self._cur_row] = 0
        self._last_aux = None

    def trim(self, n: int):
        """Rewind the context length to at most n (distributed rewind / cache trim).
        K/V beyond the length is never read; the next feed overwrites it."""
        if getattr(self, "_tp_enabled", False):
            self.trim_tp(self._cur_row, n)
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
        if getattr(self, "_tp_enabled", False):
            return self.feed_context_tp(aux, p0)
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
        self._ring_hi[self._cur_row] = max(self._ring_hi[self._cur_row], p0 + rows)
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
        if getattr(self, "_tp_enabled", False):
            if src == dst:
                self.trim_row(dst, n)
                return
            return self.clone_context_row_tp(src, dst, n)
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
        # Adopt the source's high-water mark: the clone copied src's ring slots, so
        # src's rolled-back span (if any) shadows the same positions in dst.
        self._ring_hi[dst] = self._ring_hi[src]
        self._last_aux_store[dst] = (self._last_aux_store[src].clone()
                                     if self._last_aux_store[src] is not None else None)

    def export_row(self, row: int):
        """Cold-tier offload: D2H this row's aux-fed draft context [0, ctx_len)
        (per-layer K/V + int8 scales + the mode-A anchor aux row). Master-local
        (the drafter runs on the master alone), travels in the bundle's master
        payload like the built-in MTP row. Returns None when the row is empty."""
        if getattr(self, "_tp_enabled", False):
            return self.export_row_tp(row)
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
        if getattr(self, "_tp_enabled", False):
            return self.import_row_tp(row, bundle, p)
        if bundle is None or self._k_store is None:
            self._ctx_len[row] = 0
            self._last_aux_store[row] = None
            return
        n = min(int(p), int(bundle["ctx_len"]))
        if self._ring:
            # The destination row may still hold a DIFFERENT lineage's ring
            # (cold imports land on idle slots): zero it so a deeply truncated
            # import (window reaching below the restored span) reads neutral
            # zeros, never foreign content. Mirrors the _dtp_import contract.
            for li in range(self.num_hidden_layers):
                self._k_store[li][row].zero_()
                self._v_store[li][row].zero_()
                if self._kv_int8:
                    self._k_scale[li][row].zero_()
                    self._v_scale[li][row].zero_()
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
        # The ring now holds exactly [0, n) of this lineage (restored + zeros):
        # reset the high-water mark so no phantom stale band is clamped.
        self._ring_hi[row] = n
        if n >= int(bundle["ctx_len"]) and bundle.get("last_aux") is not None:
            self._last_aux_store[row] = bundle["last_aux"].clone()
        else:
            self._last_aux_store[row] = None

    def gather_target_batch(self, rows):
        # DFlash conditions on aux-fed context KV, not a target-KV gather. No-op;
        # record the active rows for draft_window_batch.
        self._b_rows = list(rows)

    def draft_window_batch(self, base_tok, base_state, pos, window=None,
                           temps=None, rngs=None, return_qinfo=False):
        """(B, window) CPU drafts. Per-row mode-B draft window (anchor = pending
        bonus at the row frontier). Rows draft sequentially against their own
        context KV / FlashInfer plan -- correct at any B (B==1 is the scalar path).
        temps/rngs (per batch index, optional): temperature-matched sampling for
        DFlash2 selector rows; with return_qinfo the return is (drafts, qinfo_list)
        where qinfo_list[bi] is the row's [(cand, qdist, q_chosen)] or None (greedy)."""
        if getattr(self, "_tp_enabled", False):
            return self.draft_window_batch_tp(base_tok, base_state, pos, window,
                                              temps=temps, rngs=rngs, return_qinfo=return_qinfo)
        rows = getattr(self, "_b_rows", None) or list(range(base_tok.shape[0]))
        window = self.num_draft_tokens if window is None else int(window)
        out = []
        qinfos = []
        for bi, r in enumerate(rows):
            self._set_row(r)
            d, qi = self.draft_window(base_tok[bi:bi + 1], None, int(pos[bi]), window,
                                      draft_temp=(temps[bi] if temps else 0.0),
                                      rng=(rngs[bi] if rngs else None),
                                      return_qinfo=return_qinfo)
            out.append(d)
            qinfos.append(qi)
        self._set_row(0)
        drafts = torch.cat(out, dim=0)
        return (drafts, qinfos) if return_qinfo else drafts

    def feed_verify_batch(self, rows, vaux, m_acc_list, pos_list, mode_b=True):
        """Post-acceptance aux feed for every row. vaux is (B, W+1, feat) (the
        batched verify's aux rows); row bi feeds its accepted prefix."""
        if getattr(self, "_tp_enabled", False):
            return self.feed_verify_batch_tp(rows, vaux, m_acc_list, pos_list, mode_b)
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

    def _selector_walk(self, hidden, logits, anchor, window, draft_temp=0.0, rng=None):
        """Pairwise path walk (NeMo CandidateSelector.walk).

        S_t(a, b) = U_t(b) + <A(a) * H(h_t), B(b)> over the top-k draft candidates;
        position 0's predecessor is the anchor, each later position's predecessor is
        the token just picked.

        draft_temp == 0 (or rng None): GREEDY argmax walk, byte-identical to the
        legacy path -> rides the driver's point-mass accept walk (BUG 104).
        draft_temp > 0: SAMPLE each position from softmax(S_t / draft_temp) over the
        k candidates using the driver's per-row rng (seed-reproducible), and return
        qinfo = [(cand (k,), qdist (k,), q_chosen)] so the driver can run the exact
        min(1, p/q) accept + normalize(max(0, p - q)) residual. Emitted distribution
        is exactly target for ANY q; matching the draft temp to the target temp
        raises the acceptance RATE at sampling temps (greedy drafts only get
        p_target(top-1) there).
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
        sampling = draft_temp > 0.0 and rng is not None
        qinfo = [] if sampling else None
        for t in range(window):
            gate = pred_cb[pred].float() * gate_h[t]    # (rank,)
            succ = succ_cb[cand[t]].float()             # (k, rank)
            scores = unary[t] + succ @ gate             # (k,)
            if sampling:
                q = torch.softmax(scores / draft_temp, dim = -1)
                u = rng()
                idx = int(torch.searchsorted(torch.cumsum(q, dim = -1),
                                             torch.tensor(u, dtype = q.dtype, device = q.device)).item())
                idx = min(idx, q.numel() - 1)
                tok = int(cand[t, idx])
                qinfo.append((cand[t].cpu(), q.cpu(), float(q[idx])))
            else:
                tok = int(cand[t, int(scores.argmax())])
            path[t] = tok
            pred = tok
        return path.view(1, window), qinfo

    def draft_window(self, last_token: torch.Tensor, last_state, pos: int,
                     window: int | None = None, return_logits: bool = False,
                     draft_temp: float = 0.0, rng=None, return_qinfo: bool = False):
        """One parallel draft block. Returns ((1, window) CPU ids, None).

        ``last_token`` is the anchor (mode B: the pending bonus at ``pos``;
        mode A: the last committed token at ``pos-1``). ``last_state`` is
        ignored (DFlash conditions on context K/V, not a hidden-state seed).
        ``pos`` is the ANCHOR's absolute position; the mask queries sit at
        pos+1 .. pos+window and their argmax logits are the drafted tokens.
        """
        if getattr(self, "_tp_enabled", False):
            return self.draft_window_tp(last_token, pos, window, draft_temp=draft_temp,
                                        rng=rng, return_qinfo=return_qinfo)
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
                # Trimmed rows (prompt-cache restore/reuse/partial): the previous
                # job's rolled-back tail still occupies ring slots and would be
                # read as context -- clamp the window past the stale band.
                _start0 = start
                start = _dflash_stale_start(
                    self._ring, self.ctx_len, self._ring_hi[self._cur_row], start, pos, q_len)
                if start != _start0 and _dflash_stale_dbg():
                    print(f"[dflash] row {self._cur_row} draft window clamped "
                          f"{_start0}->{start} past rolled-back ring content "
                          f"(ctx {self.ctx_len}, hi {self._ring_hi[self._cur_row]})",
                          flush=True)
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
            # Pairwise path walk; the anchor (row 0 token) is position 0's
            # predecessor. x is the post-final-norm hidden state. draft_temp>0 +
            # rng -> temperature-matched sampling with qinfo for the driver's
            # min(1,p/q) accept; greedy otherwise (byte-identical legacy).
            draft, qinfo = self._selector_walk(x, logits, int(last_token.item()), window,
                                               draft_temp=draft_temp, rng=rng)
        else:
            draft = logits[0, 1:, :].argmax(dim = -1).view(1, window)
            if use_sparse:
                draft = self.sparse.map_ids(draft)
            qinfo = None
        return (draft.cpu(), qinfo) if return_qinfo else (draft.cpu(), None)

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

    # ================================================================== TP-sharded
    # EXL2_DFLASH_TP=1: shard the drafter across the MP ranks (EAGLE-TP template).
    # Megatron col/row weight shards + head-local KV ring; conv / codebooks / norms /
    # rope / fc REPLICATED full-H on every rank; the borrowed head is DROPPED -- draft
    # logits reuse the target's resident vocab-parallel shards (raw, PR-803). Eager
    # (DFlash drafts eagerly; no graph capture). Master keeps shard 0 only.

    def setup_tp(self, pg):
        """Shard the drafter weights + KV across the TP ranks and scatter shards
        1..world-1 to the workers. Opt-in EXL2_DFLASH_TP=1; on any unmet requirement
        print the reason and stay master-only (byte-unchanged). DFlash2 only (v1 has
        full-attention layers + a transformed borrowed head -- out of scope)."""
        self._tp_enabled = False
        self._tp_st = None
        # Default ON (user order 2026-12-21). setup_tp falls back to master-only
        # whenever a requirement is unmet (non-DFlash2, fp16 weights, nq/nkv not
        # divisible by world, no vocab-parallel head, LoRA head, unaligned row
        # shards), so the default is safe; EXL2_DFLASH_TP=0 forces master-only.
        if os.environ.get("EXL2_DFLASH_TP", "1") == "0":
            return
        if not self.is_dflash2:
            print("[dflash] EXL2_DFLASH_TP supports DFlash2 only; staying master-only", flush=True)
            return
        if not getattr(pg, "workers", None):
            print("[dflash] EXL2_DFLASH_TP needs the MP process group; staying master-only", flush=True)
            return
        if not self._wq:
            print("[dflash] EXL2_DFLASH_TP needs quantized weights (int8/int4/q6); staying master-only", flush=True)
            return
        world = pg._world_size
        if self.num_q_heads % world or self.num_kv_heads % world:
            print(f"[dflash] EXL2_DFLASH_TP needs nq/nkv divisible by world={world}; staying master-only", flush=True)
            return
        # Row-parallel (o/down) K shards must be group-aligned for the weight mode
        # (int8 group 128, int4/q6 group 32). Muse TP4 is aligned (o K=4096->1024,
        # down K=19968->4992, both %128==0); fall back rather than assert on odd splits.
        for li in range(self.num_hidden_layers):
            for attr in ("o_proj", "down"):
                _q, _s, _g, _b = self._wq[id(getattr(self.layers[li], attr))]
                _K = _dtp_logical_K(_q.shape[1], _b)
                for r in range(world):
                    if (_K * r // world) % _g or (_K * (r + 1) // world) % _g:
                        print(f"[dflash] EXL2_DFLASH_TP row shard {li}.{attr} K not "
                              f"group({_g})-aligned for world={world}; staying master-only", flush=True)
                        return
        # self.target is the TPProcessGroup, which proxies config/modules/head_layer_idx
        # but NOT _tp_vocab_head / tp_context -- read those off the underlying model.
        model = self.target.model
        head = model.modules[model.head_layer_idx]
        if not getattr(model, "_tp_vocab_head", False):
            print("[dflash] EXL2_DFLASH_TP needs the vocab-parallel head (EXL2_TP_VOCAB_HEAD=1); staying master-only", flush=True)
            return
        if getattr(head, "lora_head_shards", None):
            print("[dflash] EXL2_DFLASH_TP incompatible with a trained LoRA head; staying master-only", flush=True)
            return
        from exllamav2.tensor_p import BROADCAST_VC
        self._tp_pg = pg
        self._tp_world = world
        self._tp_nq_loc = self.num_q_heads // world
        self._tp_nkv_loc = self.num_kv_heads // world
        self._tp_split = sorted(model.tp_context.get_split_full(BROADCAST_VC),
                                key=lambda t: t[0])
        # Build per-rank weight shards + the replicated payload from the packed weights.
        shards, repl = _dflash_tp_build_shards(self, world)
        cfg = _dflash_tp_cfg(self, world)
        cfg["split"] = self._tp_split
        cfg["aux_feat"] = len(self.target_layer_ids) * self.hidden_size
        # Scatter shards 1..world-1 (CPU tensors over the pipe); master keeps shard 0.
        for r in range(1, world):
            payload = ({k: (v[0].detach().cpu(), v[1].detach().cpu(), v[2], v[3])
                        for k, v in shards[r].items()},
                       {k: (v.detach().cpu() if torch.is_tensor(v) else
                            [t.detach().cpu() for t in v]) for k, v in repl.items()},
                       cfg)
            pg.workers[r].send("dflash-tp-load", payload)
        for r in range(1, world):
            pg.workers[r].recv()
        # Master: replace its full weights with shard 0 in place (frees the full copies),
        # drop the borrowed head, re-alloc head-local KV, build the master TP state.
        _dflash_tp_install_master(self, shards[0], repl, cfg)
        self._tp_enabled = True
        print(f"[dflash] TP-sharded drafter enabled (world={world}, "
              f"nq_loc={self._tp_nq_loc}, nkv_loc={self._tp_nkv_loc}, eager, "
              f"head reuses target vocab shards)", flush=True)

    def _tp_head_fn(self, out2):
        head = self.target.modules[self.target.head_layer_idx]
        return _dflash_head_shard_logits(head, out2)

    def _tp_head_gather(self, hl):
        from exllamav2.eagle_drafter import _eagle_tp_head_gather
        return _eagle_tp_head_gather(hl, self._tp_pg.master_ctx["draft_group"],
                                     self._tp_split, self.vocab_size, hl.device)

    # ---- TP draft ----
    def draft_window_tp(self, last_token, pos, window,
                        draft_temp: float = 0.0, rng=None, return_qinfo: bool = False):
        # Env-gated draft timing (EXL2_DFLASH_DRAFT_TIMING=1, default OFF):
        # splits draft wall time into host plan / GPU layers / GPU head /
        # selector, so a CUDA-graph capture decision is based on measured
        # kernel-vs-gap, not guesswork. Event pairs are stored and only
        # synchronised once per 50 drafts (summary print), so the per-draft
        # overhead is two event records per phase.
        _timing = os.environ.get("EXL2_DFLASH_DRAFT_TIMING", "0") == "1"
        import time as _time
        _t_wall0 = _time.perf_counter() if _timing else 0.0
        import torch.distributed as dist
        st = self._tp_st
        st["cur_row"] = self._cur_row
        group = st["group"]
        window = self.num_draft_tokens if window is None else int(window)
        q_len = window + 1
        anchor = int(last_token.item())
        if st["C"]["ring"] is not None:
            _st0 = max(0, pos - (st["C"]["sw"] - 1))
            _st1 = _dflash_stale_start(st["C"]["ring"], self._ctx_len[self._cur_row],
                                       self._ring_hi[self._cur_row], _st0, pos, q_len)
            if _st1 != _st0 and _dflash_stale_dbg():
                print(f"[dflash] row {self._cur_row} draft window clamped "
                      f"{_st0}->{_st1} past rolled-back ring content (TP) "
                      f"(ctx {self._ctx_len[self._cur_row]}, "
                      f"hi {self._ring_hi[self._cur_row]})", flush=True)
        # Trigger the workers to enter the lockstep draft (plan + broadcast recv +
        # layers + head AG), then run the master's share in the same collective order.
        self._tp_pg.fanout_dflash_tp_draft(self._cur_row, anchor, pos, window)
        _t_plan = _time.perf_counter() if _timing else 0.0
        _ev_layers = _ev_head = None
        if _timing:
            _ev_layers = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
            _ev_head = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
            _ev_layers[0].record()
        with torch.inference_mode(False):
            _dtp_plan_ring(st, pos, q_len)
            if _timing:
                _plan_dt = _time.perf_counter() - _t_plan
            ids = torch.full((1, q_len), self.mask_token_id, dtype=torch.long)
            ids[0, 0] = anchor
            x = self._embed(ids).view(1, q_len, self.hidden_size).contiguous()
            dist.broadcast(x, src=0, group=group)
            x = _dtp_layers(st, x, pos, q_len)
            if _timing:
                _ev_layers[1].record()
                _ev_head[0].record()
            x = _rmsnorm(x, st["final_norm"], self.rms_norm_eps)
            logits = _dtp_head(st, x)
            if _timing:
                _ev_head[1].record()
            if self.output_multiplier != 1.0:
                logits = logits * self.output_multiplier
            if self.softcap:
                ext_c.softcap_(logits, float(self.softcap))
            _t_sel = _time.perf_counter() if _timing else 0.0
            draft, qinfo = self._selector_walk(x, logits, anchor, window,
                                               draft_temp=draft_temp, rng=rng)
            if _timing:
                _sel_dt = _time.perf_counter() - _t_sel
        for rr in range(1, self._tp_world):
            self._tp_pg.workers[rr].recv()
        _out = (draft.cpu(), qinfo) if return_qinfo else (draft.cpu(), None)
        if _timing:
            _tm = st.setdefault("timing", {"n": 0, "wall": [], "plan": [],
                                           "layers": [], "head": [], "selector": []})
            _tm["wall"].append(_time.perf_counter() - _t_wall0)
            _tm["plan"].append(_plan_dt)
            _tm["selector"].append(_sel_dt)
            _tm["layers"].append(_ev_layers)
            _tm["head"].append(_ev_head)
            _tm["n"] += 1
            if _tm["n"] % 50 == 0:
                # _ev_layers/_ev_head are (start, end) Event tuples, not
                # lists of tuples: [-1][1] indexed the Event itself.
                _ev_layers[1].synchronize()
                _ev_head[1].synchronize()
                _mean_s = lambda xs: sum(xs) / len(xs) * 1000.0  # seconds -> ms
                _mean_ms = lambda xs: sum(xs) / len(xs)         # already ms
                _lg = _mean_ms([a.elapsed_time(b) for a, b in _tm["layers"]])
                _hg = _mean_ms([a.elapsed_time(b) for a, b in _tm["head"]])
                print(f"[dflash-timing] n={_tm['n']} wall={_mean_s(_tm['wall']):.2f}ms "
                      f"plan={_mean_s(_tm['plan']):.2f}ms layers_gpu={_lg:.2f}ms "
                      f"head_gpu={_hg:.2f}ms selector={_mean_s(_tm['selector']):.2f}ms "
                      f"gpu_busy={( _lg + _hg) / _mean_s(_tm['wall']) * 100:.0f}% "
                      f"(gpu_busy<60% = launch/pipe-bound, graph will help; "
                      f">85% = kernel-bound)", flush=True)
                _tm.update({"wall": [], "plan": [], "layers": [], "head": [], "selector": []})
        return _out

    def draft_window_batch_tp(self, base_tok, base_state, pos, window=None,
                              temps=None, rngs=None, return_qinfo=False):
        rows = getattr(self, "_b_rows", None) or list(range(base_tok.shape[0]))
        window = self.num_draft_tokens if window is None else int(window)
        out = []
        qinfos = []
        for bi, r in enumerate(rows):
            self._set_row(r)
            d, qi = self.draft_window_tp(base_tok[bi:bi + 1], int(pos[bi]), window,
                                         draft_temp=(temps[bi] if temps else 0.0),
                                         rng=(rngs[bi] if rngs else None),
                                         return_qinfo=return_qinfo)
            out.append(d)
            qinfos.append(qi)
        self._set_row(0)
        drafts = torch.cat(out, dim=0)
        return (drafts, qinfos) if return_qinfo else drafts

    # ---- TP feed (replicated fc + broadcast aux; head-local fused_kv shard) ----
    def feed_context_tp(self, aux, p0):
        import torch.distributed as dist
        st = self._tp_st
        st["cur_row"] = self._cur_row
        group = st["group"]
        rows = aux.shape[0]
        if rows == 0:
            return
        assert p0 <= self._ctx_len[self._cur_row], "DFlash TP context hole"
        aux = aux.to(self.dev, dtype=torch.half)
        self._tp_pg.fanout_dflash_tp_feed(self._cur_row, p0, rows)
        for s in range(0, rows, _CTX_CHUNK):
            e = min(s + _CTX_CHUNK, rows)
            chunk = aux[s:e].contiguous()
            dist.broadcast(chunk, src=0, group=group)
            _dtp_feed_chunk(st, chunk, p0 + s, e - s)
        for rr in range(1, self._tp_world):
            self._tp_pg.workers[rr].recv()
        self._ctx_len[self._cur_row] = p0 + rows
        self._ring_hi[self._cur_row] = max(self._ring_hi[self._cur_row], p0 + rows)
        st["ctx_len"][self._cur_row] = p0 + rows
        st["ring_hi"][self._cur_row] = self._ring_hi[self._cur_row]
        self._last_aux_store[self._cur_row] = aux[-1:].to("cpu", dtype=torch.half).clone()

    def feed_verify_tp(self, vaux, m_acc, pos, mode_b):
        if mode_b:
            self.feed_context_tp(vaux[: m_acc + 1], pos)
        else:
            assert self._last_aux is not None, "DFlash TP mode-A feed needs anchor aux"
            self.feed_context_tp(torch.cat([self._last_aux, vaux[:m_acc]], dim=0), pos - 1)

    def feed_verify_batch_tp(self, rows, vaux, m_acc_list, pos_list, mode_b=True):
        for bi, r in enumerate(rows):
            self._set_row(r)
            self.feed_verify_tp(vaux[bi], int(m_acc_list[bi]), int(pos_list[bi]), mode_b)
        self._set_row(0)

    # ---- TP clone / export / import / reset / trim ----
    def clone_context_row_tp(self, src, dst, n):
        self._tp_pg.fanout_dflash_tp_clone(src, dst, n)
        _dtp_clone(self._tp_st, src, dst, n)
        for rr in range(1, self._tp_world):
            self._tp_pg.workers[rr].recv()
        self._ctx_len[dst] = min(n, self._ctx_len[src])
        self._ring_hi[dst] = self._ring_hi[src]
        self._tp_st["ctx_len"][dst] = self._ctx_len[dst]
        self._tp_st["ring_hi"][dst] = self._ring_hi[dst]
        self._last_aux_store[dst] = (self._last_aux_store[src].clone()
                                     if self._last_aux_store[src] is not None else None)

    def export_row_tp(self, row):
        n = int(self._ctx_len[row])
        if n <= 0:
            return None
        self._tp_pg.fanout_dflash_tp_export(row, n)
        local = _dtp_export(self._tp_st, row, n)
        parts = [local]
        for rr in range(1, self._tp_world):
            parts.append(self._tp_pg.workers[rr].recv())
        # Concatenate the head-local slices along the kv-head dim (rank order) -> full.
        out = {"ctx_len": n, "last_aux": (self._last_aux_store[row].clone()
                                         if self._last_aux_store[row] is not None else None)}
        for key in ("k", "v", "ks", "vs"):
            if parts[0].get(key) is None:
                continue
            out[key] = [torch.cat([p[key][li] for p in parts], dim=1)
                        for li in range(self.num_hidden_layers)]
        return out

    def import_row_tp(self, row, bundle, p):
        if bundle is None:
            self._tp_pg.fanout_dflash_tp_import(row, p, None)
            _dtp_import(self._tp_st, row, None, p)
            for rr in range(1, self._tp_world):
                self._tp_pg.workers[rr].recv()
            self._ctx_len[row] = 0
            self._ring_hi[row] = 0
            self._tp_st["ctx_len"][row] = 0
            self._tp_st["ring_hi"][row] = 0
            self._last_aux_store[row] = None
            return
        nl = self._tp_nkv_loc
        for rr in range(1, self._tp_world):
            a, b = rr * nl, (rr + 1) * nl
            slice_b = {"ctx_len": bundle["ctx_len"]}
            for key in ("k", "v", "ks", "vs"):
                if bundle.get(key) is not None:
                    slice_b[key] = [t[:, a:b].contiguous() for t in bundle[key]]
            self._tp_pg.workers[rr].send("dflash-tp-import", (row, p, slice_b))
        local_b = {"ctx_len": bundle["ctx_len"]}
        for key in ("k", "v", "ks", "vs"):
            if bundle.get(key) is not None:
                local_b[key] = [t[:, 0:nl].contiguous() for t in bundle[key]]
        _dtp_import(self._tp_st, row, local_b, p)
        for rr in range(1, self._tp_world):
            self._tp_pg.workers[rr].recv()
        n = min(int(p), int(bundle["ctx_len"]))
        self._ctx_len[row] = n
        # _dtp_import zeroed the row's ring first: the ring now holds exactly
        # [0, n) of this lineage -- reset the high-water mark accordingly.
        self._ring_hi[row] = n
        self._tp_st["ctx_len"][row] = n
        self._tp_st["ring_hi"][row] = n
        if n >= int(bundle["ctx_len"]) and bundle.get("last_aux") is not None:
            self._last_aux_store[row] = bundle["last_aux"].clone()
        else:
            self._last_aux_store[row] = None

    def reset_tp(self, row):
        self._tp_pg.fanout_dflash_tp_reset(row)
        for rr in range(1, self._tp_world):
            self._tp_pg.workers[rr].recv()
        self._tp_st["ctx_len"][row] = 0
        self._tp_st["ring_hi"][row] = 0

    def trim_tp(self, row, n):
        self._tp_pg.fanout_dflash_tp_trim(row, n)
        for rr in range(1, self._tp_world):
            self._tp_pg.workers[rr].recv()
        # Mirror the class bookkeeping into the master TP state (the plan reads
        # st["ctx_len"]); ring_hi is deliberately NOT touched -- that is what
        # marks the rolled-back span for the draft window clamp.
        self._tp_st["ctx_len"][row] = min(self._tp_st["ctx_len"][row], n)


# ---------------------------------------------------------------------- TP helpers
# Module-level so the master (setup_tp) and the workers (_worker_dflash_tp_load)
# build identical state and run the identical forward/feed in NCCL lockstep.

def _dflash_tp_cfg(d, world):
    return {
        "H": d.hidden_size, "nq": d.num_q_heads, "nkv": d.num_kv_heads,
        "hd": d.head_dim, "num_layers": d.num_hidden_layers, "eps": d.rms_norm_eps,
        "sw": d.sliding_window, "bs": d.block_size, "is_dflash2": d.is_dflash2,
        "vocab": d.vocab_size, "ring": d._ring, "kv_int8": d._kv_int8,
        "conv_group_size": d.conv_group_size, "conv_kernel_size": d.conv_kernel_size,
        "output_multiplier": d.output_multiplier, "softcap": d.softcap,
        "mask_token_id": d.mask_token_id, "selector_rank": d.selector_rank,
        "selector_top_k": d.selector_top_k, "world": world,
        "nq_loc": d.num_q_heads // world, "nkv_loc": d.num_kv_heads // world,
        "max_batch": d.max_batch, "depth": d.depth,
    }


def _dflash_head_shard_logits(head, out2):
    """This rank's RAW vocab-shard draft logits -- the borrowed head is a bare
    matmul (no bias / prescale), so omit head.forward's bias/prescale to match the
    master-only borrowed head exactly. head_int8 codes == the borrowed int8 head
    (same group-128 quant of the same fp16 weight)."""
    if getattr(head, "_head_int8", False):
        return head.head_int8_matmul(out2)
    return torch.matmul(out2, head.get_weight_tensor_dq())


def _dtp_packed_slice(q, s, grp, bits, ka, kb):
    """Row-parallel packed-byte slice for logical K range [ka, kb) (group-aligned)."""
    if bits == 4:
        return q[:, ka // 2:kb // 2].contiguous(), s[:, ka // grp:kb // grp].contiguous()
    if bits == 6:
        return q[:, ka * 3 // 4:kb * 3 // 4].contiguous(), s[:, ka // grp:kb // grp].contiguous()
    return q[:, ka:kb].contiguous(), s[:, ka // grp:kb // grp].contiguous()


def _dtp_logical_K(packed_w, bits):
    return packed_w * 2 if bits == 4 else (packed_w * 4 // 3 if bits == 6 else packed_w)


def _dflash_tp_build_shards(d, world):
    """Build per-rank weight shards (packed) + the replicated fp16 payload from the
    drafter's loaded weights. col keys split N; row keys (o/down) split K; fused_kv
    is head-aligned (local kv heads of every layer). fc stays FULL (replicated)."""
    nq, nkv, hd, H = d.num_q_heads, d.num_kv_heads, d.head_dim, d.hidden_size
    L = d.num_hidden_layers
    nkv_loc = nkv // world
    col = {"q", "k", "v", "gate", "up"}
    row = {"o", "down"}
    # fused_kv head-aligned row indices per rank (logical rows of the full tensor).
    fk_idx = []
    for r in range(world):
        idx = []
        for li in range(L):
            kbase = li * 2 * nkv * hd
            vbase = kbase + nkv * hd
            # Row order MUST be all-K-local-heads then all-V-local-heads per layer:
            # _dtp_feed_chunk views the shard output as (rows, L, 2, nkv_loc, hd).
            # Interleaving K/V per head scrambles the K/V blocks when nkv_loc > 1.
            for h in range(r * nkv_loc, (r + 1) * nkv_loc):
                idx.extend(range(kbase + h * hd, kbase + (h + 1) * hd))
            for h in range(r * nkv_loc, (r + 1) * nkv_loc):
                idx.extend(range(vbase + h * hd, vbase + (h + 1) * hd))
        fk_idx.append(torch.tensor(idx, dtype=torch.long))
    shards = [{} for _ in range(world)]
    # fc replicated full (packed) -- same on every rank.
    fcq, fcs, fcg, fcb = d._wq[id(d.fc)]
    for r in range(world):
        shards[r]["fc"] = (fcq, fcs, fcg, fcb)
    # fused_kv head-aligned shard.
    fkq, fks, fkg, fkb = d._wq[id(d.fused_kv)]
    for r in range(world):
        ix = fk_idx[r].to(fkq.device)
        shards[r]["fused_kv"] = (fkq[ix].contiguous(), fks[ix].contiguous(), fkg, fkb)
    # per-layer projections.
    for li in range(L):
        layer = d.layers[li]
        for attr in ("q_proj", "k_proj", "v_proj", "o_proj", "gate", "up", "down"):
            key = attr.split("_")[0]
            if key == "q_proj":
                key = "q"
            w = getattr(layer, attr)
            q, s, g, b = d._wq[id(w)]
            N = q.shape[0]
            K = _dtp_logical_K(q.shape[1], b)
            short = {"q_proj": "q", "k_proj": "k", "v_proj": "v", "o_proj": "o",
                     "gate": "gate", "up": "up", "down": "down"}[attr]
            for r in range(world):
                if short in col:
                    a, bb = N * r // world, N * (r + 1) // world
                    shards[r][f"{li}.{short}"] = (q[a:bb].contiguous(), s[a:bb].contiguous(), g, b)
                else:
                    ka, kb = K * r // world, K * (r + 1) // world
                    assert ka % g == 0 and kb % g == 0, f"DFlash TP row shard {li}.{short} not group-aligned"
                    sq, ss = _dtp_packed_slice(q, s, g, b, ka, kb)
                    shards[r][f"{li}.{short}"] = (sq, ss, g, b)
    repl = {
        "hidden_norm": d.hidden_norm, "final_norm": d.final_norm,
        "input_ln": [l.input_ln for l in d.layers],
        "post_attn_ln": [l.post_attn_ln for l in d.layers],
        "q_norm": [l.q_norm for l in d.layers],
        "k_norm": [l.k_norm for l in d.layers],
        "attn_conv_base": d.attn_conv_base, "attn_conv_proj": d.attn_conv_proj,
        "mlp_conv_base": d.mlp_conv_base, "mlp_conv_proj": d.mlp_conv_proj,
        "sel_hidden_proj": d.sel_hidden_proj,
        "sel_pred_codebook": d.sel_pred_codebook,
        "sel_succ_codebook": d.sel_succ_codebook,
        "sin": d._sin, "cos": d._cos,
    }
    return shards, repl


def dflash_tp_make_state(weights, repl, cfg, dev, rank, group, head_fn, head_gather):
    """Build one rank's TP state dict: sharded weights + replicated tensors + head-local
    KV ring + per-rank FlashInfer wrapper + rope + head closures. Used by master and
    workers identically. weights values are (q,s,grp,bits) on dev; repl tensors on dev."""
    import flashinfer
    from exllamav2 import attn_backend
    C = dict(cfg)
    C["rank"] = rank
    nq_loc, nkv_loc, hd = C["nq_loc"], C["nkv_loc"], C["hd"]
    L, H = C["num_layers"], C["H"]
    wq = {}
    layers = []
    for li in range(L):
        ld = {}
        for short in ("q", "k", "v", "o", "gate", "up", "down"):
            q, s, g, b = weights[f"{li}.{short}"]
            wq[id(q)] = (q, s, g, b)
            ld[short] = q
        ld["input_ln"] = repl["input_ln"][li]
        ld["post_attn_ln"] = repl["post_attn_ln"][li]
        layers.append(ld)
    fcq = weights["fc"][0]
    wq[id(fcq)] = weights["fc"]
    fkq = weights["fused_kv"][0]
    wq[id(fkq)] = weights["fused_kv"]
    q_norm = [repl["q_norm"][li][rank * nq_loc:(rank + 1) * nq_loc].contiguous() for li in range(L)]
    k_norm = [repl["k_norm"][li][rank * nkv_loc:(rank + 1) * nkv_loc].contiguous() for li in range(L)]
    depth, mb = C["depth"], C["max_batch"]
    ring = C["ring"]
    kv_int8 = C["kv_int8"]
    with torch.inference_mode(False):
        kdt = torch.int8 if kv_int8 else torch.half
        k_store = [torch.zeros((mb, depth, nkv_loc, hd), dtype=kdt, device=dev) for _ in range(L)]
        v_store = [torch.zeros((mb, depth, nkv_loc, hd), dtype=kdt, device=dev) for _ in range(L)]
        k_scale = v_scale = None
        kv_deq_k = kv_deq_v = None
        if kv_int8:
            k_scale = [torch.zeros((mb, depth, nkv_loc, 1), dtype=torch.half, device=dev) for _ in range(L)]
            v_scale = [torch.zeros((mb, depth, nkv_loc, 1), dtype=torch.half, device=dev) for _ in range(L)]
            kv_deq_k = torch.zeros((depth, nkv_loc, hd), dtype=torch.half, device=dev)
            kv_deq_v = torch.zeros((depth, nkv_loc, hd), dtype=torch.half, device=dev)
        ws = attn_backend.FlashInferPaged._get_workspace(dev)
        wrap_swa = flashinfer.BatchPrefillWithPagedKVCacheWrapper(ws, "NHD", backend="fa2")
    st = {
        "layers": layers, "q_norm": q_norm, "k_norm": k_norm,
        "fc": fcq, "fused_kv": fkq, "wq": wq,
        "hidden_norm": repl["hidden_norm"], "final_norm": repl["final_norm"],
        "attn_conv_base": repl["attn_conv_base"], "attn_conv_proj": repl["attn_conv_proj"],
        "mlp_conv_base": repl["mlp_conv_base"], "mlp_conv_proj": repl["mlp_conv_proj"],
        "sel_hidden_proj": repl["sel_hidden_proj"],
        "sel_pred_codebook": repl["sel_pred_codebook"],
        "sel_succ_codebook": repl["sel_succ_codebook"],
        "sin": repl["sin"], "cos": repl["cos"],
        "k_store": k_store, "v_store": v_store, "k_scale": k_scale, "v_scale": v_scale,
        "kv_deq_k": kv_deq_k, "kv_deq_v": kv_deq_v,
        # Incremental dequant cache (EXL2_DFLASH_TP_DEQ_CACHE=1, default OFF):
        # dequantized ring in slot order, updated only for slots written since
        # the last dequant. Allocated only when enabled; _dtp_deq_ring falls
        # back to the full gather when these are absent.
        "deq_slot_k": ([torch.zeros((mb, depth, nkv_loc, hd), dtype=torch.half, device=dev)
                        for _ in range(L)] if os.environ.get("EXL2_DFLASH_TP_DEQ_CACHE", "0") == "1" and kv_int8 else None),
        "deq_slot_v": ([torch.zeros((mb, depth, nkv_loc, hd), dtype=torch.half, device=dev)
                        for _ in range(L)] if os.environ.get("EXL2_DFLASH_TP_DEQ_CACHE", "0") == "1" and kv_int8 else None),
        "deq_dirty": [[[] for _ in range(mb)] for _ in range(L)],
        "deq_stale": [[True] * mb for _ in range(L)],
        "wrap_swa": wrap_swa, "C": C, "group": group, "dev": dev,
        "head_fn": head_fn, "head_gather": head_gather,
        "cur_row": 0, "ring_start": 0, "ring_len": 0,
        "ctx_len": [0] * mb,
        # Per-row ring high-water mark (max position ever fed): the draft window
        # clamp (_dflash_stale_start) skips rolled-back content after a trim.
        "ring_hi": [0] * mb,
    }
    return st


def _dflash_tp_install_master(d, shard0, repl, cfg):
    """Replace the master's full weights with shard 0 (freeing the full copies), drop
    the borrowed head, free the full KV, and build the master TP state."""
    # Free full packed weights not kept (the shard tensors are new contiguous copies).
    d._wq = {}
    for li in range(d.num_hidden_layers):
        for attr, short in (("q_proj", "q"), ("k_proj", "k"), ("v_proj", "v"),
                            ("o_proj", "o"), ("gate", "gate"), ("up", "up"), ("down", "down")):
            setattr(d.layers[li], attr, shard0[f"{li}.{short}"][0])
    d.fc = shard0["fc"][0]
    d.fused_kv = shard0["fused_kv"][0]
    # Drop the borrowed head copy (draft logits reuse the target vocab shards).
    d.head = None
    d._head_q = None
    d._head_s = None
    # Free the full-head KV stores; the TP state allocs head-local ones.
    d._k_store = None
    d._v_store = None
    d._k_scale = None
    d._v_scale = None
    d._kv_deq_k = None
    d._kv_deq_v = None
    import gc
    gc.collect()
    torch.cuda.empty_cache()
    group = d._tp_pg.master_ctx["draft_group"]
    weights = {k: (v[0].to(d.dev), v[1].to(d.dev), v[2], v[3]) for k, v in shard0.items()}
    repl_dev = {k: (v.to(d.dev) if torch.is_tensor(v) else [t.to(d.dev) for t in v])
                for k, v in repl.items()}
    d._tp_st = dflash_tp_make_state(weights, repl_dev, cfg, d.dev, 0, group,
                                    d._tp_head_fn, d._tp_head_gather)
    # Keep the drafter's row/ctx bookkeeping usable; KV now lives in the TP state.
    d._tp_st["cur_row"] = d._cur_row


def _dtp_mm(st, x, w, f32=False):
    e = st["wq"].get(id(w))
    if e is None:
        return x @ w.t()
    from exllamav2.weight_quant import dequant_q6, dequant_int8, dequant_int4
    q, s, g, bits = e
    n = q.shape[0]
    shp = x.shape
    xf = x.reshape(-1, shp[-1]).contiguous()
    m = xf.shape[0]
    if m <= 16:
        if f32:
            if bits == 6:
                return ext_c.mtp_q6_gemm_f32(xf, q, s, g).view(*shp[:-1], n)
            if bits == 8:
                return ext_c.mtp_int8_gemm_f32(xf, q, s, g).view(*shp[:-1], n)
            return ext_c.mtp_int4_gemm_f32(xf, q, s, g).view(*shp[:-1], n)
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


def _dtp_ar(x, group):
    import torch.distributed as dist
    dist.all_reduce(x, op=dist.ReduceOp.SUM, group=group)
    return x


def _dtp_rope(st, x, pos, num_heads):
    rows = x.shape[1]
    ext_c.rope_(x.view(1, rows * num_heads, st["C"]["hd"]),
                st["sin"], st["cos"], pos, num_heads, st["C"]["hd"], none_tensor, True)


def _dtp_grouped_convolve(st, x, base_k, dyn, block_size):
    q_len, H = x.shape[1], x.shape[2]
    cg = st["C"]["conv_group_size"]
    groups = H // cg
    kernel = st["C"]["conv_kernel_size"]
    xf = x.float().view(q_len, groups, cg)
    basef = base_k.float().view(kernel, groups, cg)
    dynf = dyn.float().view(q_len, kernel, groups)
    out = torch.zeros_like(xf)
    for offset in range(kernel):
        coef = basef[offset].unsqueeze(0) + dynf[:, offset, :].unsqueeze(-1)
        if offset == 0:
            shifted = xf
        elif q_len <= block_size:
            # Draft blocks always have q_len = window+1 <= block_size, so
            # within == t and the mask is just t >= offset: one cat shift
            # instead of a masked index-copy (same values, same order).
            if offset < q_len:
                shifted = torch.cat(
                    [torch.zeros(offset, *xf.shape[1:], dtype = xf.dtype,
                                  device = xf.device), xf[:-offset]], dim = 0)
            else:
                shifted = torch.zeros_like(xf)
        else:
            t_idx = torch.arange(q_len, device = x.device)
            within = t_idx % block_size
            shifted = torch.zeros_like(xf)
            valid = within >= offset
            shifted[valid] = xf[(t_idx - offset)[valid]]
        out = out + coef * shifted
    return out.view(1, q_len, H).to(x.dtype)


def _dtp_conv_prepare(st, x, base, proj, block_size):
    q_len, H = x.shape[1], x.shape[2]
    groups = H // st["C"]["conv_group_size"]
    kernel = st["C"]["conv_kernel_size"]
    dyn = _dtp_mm(st, x.view(q_len, H), proj).view(1, q_len, 2, kernel, groups)
    convolved = _dtp_grouped_convolve(st, x, base[0], dyn[..., 0, :, :], block_size)
    return convolved, dyn[..., 1, :, :]


def _dtp_conv_finish(st, x, post_dyn, base, block_size):
    return _dtp_grouped_convolve(st, x, base[1], post_dyn, block_size)


def _dtp_deq_cache_on(st):
    return st.get("deq_slot_k") is not None and st.get("deq_slot_v") is not None


def _dtp_kv_quant_store(st, li, k, v, p0, rows):
    r = st["cur_row"]
    ring = st["C"]["ring"]
    ks = k.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 127.0
    vs = v.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 127.0
    kq = torch.round(k / ks).clamp_(-127, 127).to(torch.int8)
    vq = torch.round(v / vs).clamp_(-127, 127).to(torch.int8)
    if ring:
        idx = torch.arange(p0, p0 + rows, device=st["dev"]) % ring
        st["k_store"][li][r, idx] = kq
        st["v_store"][li][r, idx] = vq
        st["k_scale"][li][r, idx] = ks
        st["v_scale"][li][r, idx] = vs
        if _dtp_deq_cache_on(st):
            st["deq_dirty"][li][r].append((p0, rows))
    else:
        st["k_store"][li][r, p0:p0 + rows].copy_(kq)
        st["v_store"][li][r, p0:p0 + rows].copy_(vq)
        st["k_scale"][li][r, p0:p0 + rows].copy_(ks)
        st["v_scale"][li][r, p0:p0 + rows].copy_(vs)


def _dtp_deq_ring(st, li, start, length):
    r = st["cur_row"]
    ring = st["C"]["ring"]
    nkv_loc, hd = st["C"]["nkv_loc"], st["C"]["hd"]
    idx = torch.arange(start, start + length, device=st["dev"]) % ring
    if _dtp_deq_cache_on(st) and ring:
        # Incremental path: dequantize only slots written since the last
        # dequant (feed ranges + this block's q_len rows) into the slot-order
        # cache, then gather the window from the cache. Full dequant on the
        # first use / after clone/import/reset (deq_stale).
        if st["deq_stale"][li][r]:
            all_idx = torch.arange(ring, device=st["dev"])
            st["deq_slot_k"][li][r].copy_(
                st["k_store"][li][r, all_idx].half() * st["k_scale"][li][r, all_idx])
            st["deq_slot_v"][li][r].copy_(
                st["v_store"][li][r, all_idx].half() * st["v_scale"][li][r, all_idx])
            st["deq_stale"][li][r] = False
        for _p0, _rows in st["deq_dirty"][li][r]:
            _didx = torch.arange(_p0, _p0 + _rows, device=st["dev"]) % ring
            st["deq_slot_k"][li][r, _didx].copy_(
                st["k_store"][li][r, _didx].half() * st["k_scale"][li][r, _didx])
            st["deq_slot_v"][li][r, _didx].copy_(
                st["v_store"][li][r, _didx].half() * st["v_scale"][li][r, _didx])
        st["deq_dirty"][li][r] = []
        st["kv_deq_k"][:length].copy_(st["deq_slot_k"][li][r, idx])
        st["kv_deq_v"][:length].copy_(st["deq_slot_v"][li][r, idx])
    else:
        st["kv_deq_k"][:length].copy_(st["k_store"][li][r, idx].half() * st["k_scale"][li][r, idx])
        st["kv_deq_v"][:length].copy_(st["v_store"][li][r, idx].half() * st["v_scale"][li][r, idx])
    return (st["kv_deq_k"].view(-1, 1, nkv_loc, hd), st["kv_deq_v"].view(-1, 1, nkv_loc, hd))


def _dtp_plan_ring(st, pos, q_len):
    C = st["C"]
    ring = C["ring"]
    nq_loc, nkv_loc, hd = C["nq_loc"], C["nkv_loc"], C["hd"]
    if ring:
        start = max(0, pos - (C["sw"] - 1))
        # Trimmed rows (prompt-cache restore/reuse/partial): clamp the window past
        # the rolled-back ring band (the master and every worker share the same
        # slot mapping and bookkeeping, so all ranks plan the identical window).
        start = _dflash_stale_start(ring, st["ctx_len"][st["cur_row"]],
                                    st["ring_hi"][st["cur_row"]], start, pos, q_len)
        length = pos + q_len - start
        st["ring_start"] = start
        st["ring_len"] = length
        phys = (torch.arange(start, start + length, device=st["dev"], dtype=torch.int64) % ring).to(torch.int32)
        ridx = torch.arange(length, dtype=torch.int32, device=st["dev"]) if C["kv_int8"] else phys
        pages = length
        indptr = torch.tensor([0, pages], dtype=torch.int32, device=st["dev"])
        indices = ridx
        lpl = torch.ones(1, dtype=torch.int32, device=st["dev"])
        page_size = 1
    else:
        kv_len = pos + q_len
        pages = (kv_len + _PAGE - 1) // _PAGE
        indptr = torch.tensor([0, pages], dtype=torch.int32, device=st["dev"])
        indices = torch.arange(pages, dtype=torch.int32, device=st["dev"])
        lpl = torch.tensor([kv_len - (pages - 1) * _PAGE], dtype=torch.int32, device=st["dev"])
        page_size = _PAGE
    qo_indptr = torch.tensor([0, q_len], dtype=torch.int32, device=st["dev"])
    st["wrap_swa"].plan(
        qo_indptr=qo_indptr, paged_kv_indptr=indptr, paged_kv_indices=indices,
        paged_kv_last_page_len=lpl, num_qo_heads=nq_loc, num_kv_heads=nkv_loc,
        head_dim_qk=hd, page_size=page_size, causal=False, pos_encoding_mode="NONE",
        window_left=C["sw"] - 1, logits_soft_cap=None, sm_scale=hd ** -0.5,
        q_data_type=torch.half, kv_data_type=torch.half)


def _dtp_store_block(st, li, k, v, pos, q_len):
    """Write the block (noise) K/V into the head-local ring/cache (mirrors _draft2_layers)."""
    C = st["C"]
    ring = C["ring"]
    nkv_loc, hd = C["nkv_loc"], C["hd"]
    r = st["cur_row"]
    if ring:
        bidx = torch.arange(pos, pos + q_len, device=st["dev"]) % ring
        if C["kv_int8"]:
            _dtp_kv_quant_store(st, li, k.view(q_len, nkv_loc, hd), v.view(q_len, nkv_loc, hd), pos, q_len)
            return _dtp_deq_ring(st, li, st["ring_start"], st["ring_len"])
        st["k_store"][li][r, bidx] = k.view(q_len, nkv_loc, hd)
        st["v_store"][li][r, bidx] = v.view(q_len, nkv_loc, hd)
        return (st["k_store"][li][r].view(-1, 1, nkv_loc, hd), st["v_store"][li][r].view(-1, 1, nkv_loc, hd))
    if C["kv_int8"]:
        _dtp_kv_quant_store(st, li, k.view(q_len, nkv_loc, hd), v.view(q_len, nkv_loc, hd), pos, q_len)
        n = pos + q_len
        st["kv_deq_k"][:n].copy_(st["k_store"][li][r, :n].half() * st["k_scale"][li][r, :n])
        st["kv_deq_v"][:n].copy_(st["v_store"][li][r, :n].half() * st["v_scale"][li][r, :n])
        return (st["kv_deq_k"].view(-1, _PAGE, nkv_loc, hd), st["kv_deq_v"].view(-1, _PAGE, nkv_loc, hd))
    st["k_store"][li][r, pos:pos + q_len].copy_(k.view(q_len, nkv_loc, hd))
    st["v_store"][li][r, pos:pos + q_len].copy_(v.view(q_len, nkv_loc, hd))
    return (st["k_store"][li][r].view(-1, _PAGE, nkv_loc, hd), st["v_store"][li][r].view(-1, _PAGE, nkv_loc, hd))


def _dtp_layers(st, x, pos, q_len):
    """TP-sharded DFlash2 block forward, run in NCCL lockstep on every rank. Replicated
    conv/norms on full-H x; col-shard q/k/v/gate/up; head-local attention; row-shard
    o/down + allreduce (fp32 partials). Returns post-layer hidden (1, q_len, H)."""
    C = st["C"]
    group = st["group"]
    nq_loc, nkv_loc, hd = C["nq_loc"], C["nkv_loc"], C["hd"]
    eps = C["eps"]
    bs = C["bs"]
    for li, layer in enumerate(st["layers"]):
        residual = x
        y = _rmsnorm(x, layer["input_ln"], eps)
        y, attn_dyn = _dtp_conv_prepare(st, y, st["attn_conv_base"][li], st["attn_conv_proj"][li], bs)
        q = _dtp_mm(st, y, layer["q"]).view(1, q_len, nq_loc, hd)
        _head_rmsnorm(q, st["q_norm"][li], eps)
        _dtp_rope(st, q, pos, nq_loc)
        k = _dtp_mm(st, y, layer["k"]).view(1, q_len, nkv_loc, hd)
        _head_rmsnorm(k, st["k_norm"][li], eps)
        _dtp_rope(st, k, pos, nkv_loc)
        v = _dtp_mm(st, y, layer["v"]).view(1, q_len, nkv_loc, hd)
        k_pages, v_pages = _dtp_store_block(st, li, k, v, pos, q_len)
        out = st["wrap_swa"].run(q.view(q_len, nq_loc, hd), (k_pages, v_pages))
        a = _dtp_mm(st, out.view(1, q_len, nq_loc * hd), layer["o"], f32=True)
        a = _dtp_ar(a, group).half()
        a = _dtp_conv_finish(st, a, attn_dyn, st["attn_conv_base"][li], bs)
        x = residual + a
        residual = x
        y = _rmsnorm(x, layer["post_attn_ln"], eps)
        y, mlp_dyn = _dtp_conv_prepare(st, y, st["mlp_conv_base"][li], st["mlp_conv_proj"][li], bs)
        g = _dtp_mm(st, y, layer["gate"])
        u = _dtp_mm(st, y, layer["up"])
        inter = F.silu(g) * u
        m = _dtp_mm(st, inter, layer["down"], f32=True)
        m = _dtp_ar(m, group).half()
        m = _dtp_conv_finish(st, m, mlp_dyn, st["mlp_conv_base"][li], bs)
        x = residual + m
    return x


def _dtp_head(st, x):
    hl = st["head_fn"](x.reshape(-1, st["C"]["H"]))
    full = st["head_gather"](hl)
    return full.view(1, x.shape[1], st["C"]["vocab"])


def _dtp_feed_chunk(st, aux, p0, rows):
    """Replicated fc + head-local fused_kv shard -> head-local KV store. aux (rows, nft*H)
    full (broadcast). Mirrors feed_context's chunk body, head-sliced."""
    C = st["C"]
    nkv_loc, hd = C["nkv_loc"], C["hd"]
    L = C["num_layers"]
    eps = C["eps"]
    ring = C["ring"]
    r = st["cur_row"]
    fused = _rmsnorm(_dtp_mm(st, aux, st["fc"]), st["hidden_norm"], eps)
    kv = _dtp_mm(st, fused, st["fused_kv"]).view(rows, L, 2, nkv_loc, hd)
    for li in range(L):
        k = kv[:, li, 0].contiguous()
        _head_rmsnorm(k, st["k_norm"][li], eps)
        _dtp_rope(st, k.view(1, rows, nkv_loc, hd), p0, nkv_loc)
        v = kv[:, li, 1]
        if C["kv_int8"]:
            _dtp_kv_quant_store(st, li, k, v, p0, rows)
        elif ring:
            idx = torch.arange(p0, p0 + rows, device=st["dev"]) % ring
            st["k_store"][li][r, idx] = k
            st["v_store"][li][r, idx] = v
        else:
            st["k_store"][li][r, p0:p0 + rows].copy_(k)
            st["v_store"][li][r, p0:p0 + rows].copy_(v)


def _dtp_clone(st, src, dst, n):
    C = st["C"]
    ring = C["ring"]
    L = C["num_layers"]
    if _dtp_deq_cache_on(st):
        for li in range(L):
            st["deq_stale"][li][dst] = True
            st["deq_dirty"][li][dst] = []
    if src == dst:
        return
    if ring:
        take = min(n, ring)
        idx = torch.arange(n - take, n, device=st["dev"]) % ring
        for li in range(L):
            st["k_store"][li][dst, idx] = st["k_store"][li][src, idx]
            st["v_store"][li][dst, idx] = st["v_store"][li][src, idx]
            if C["kv_int8"]:
                st["k_scale"][li][dst, idx] = st["k_scale"][li][src, idx]
                st["v_scale"][li][dst, idx] = st["v_scale"][li][src, idx]
    else:
        for li in range(L):
            st["k_store"][li][dst, :n].copy_(st["k_store"][li][src, :n])
            st["v_store"][li][dst, :n].copy_(st["v_store"][li][src, :n])
            if C["kv_int8"]:
                st["k_scale"][li][dst, :n].copy_(st["k_scale"][li][src, :n])
                st["v_scale"][li][dst, :n].copy_(st["v_scale"][li][src, :n])


def _dtp_export(st, row, n):
    C = st["C"]
    ring = C["ring"]
    L = C["num_layers"]
    if ring:
        take = min(n, ring)
        idx = torch.arange(n - take, n, device=st["dev"]) % ring
        k = [st["k_store"][li][row, idx].detach().cpu() for li in range(L)]
        v = [st["v_store"][li][row, idx].detach().cpu() for li in range(L)]
        ks = ([st["k_scale"][li][row, idx].detach().cpu() for li in range(L)] if C["kv_int8"] else None)
        vs = ([st["v_scale"][li][row, idx].detach().cpu() for li in range(L)] if C["kv_int8"] else None)
    else:
        k = [st["k_store"][li][row, :n].detach().cpu() for li in range(L)]
        v = [st["v_store"][li][row, :n].detach().cpu() for li in range(L)]
        ks = ([st["k_scale"][li][row, :n].detach().cpu() for li in range(L)] if C["kv_int8"] else None)
        vs = ([st["v_scale"][li][row, :n].detach().cpu() for li in range(L)] if C["kv_int8"] else None)
    out = {"k": k, "v": v}
    if C["kv_int8"]:
        out["ks"] = ks
        out["vs"] = vs
    return out


def _dtp_import(st, row, bundle, p):
    C = st["C"]
    L = C["num_layers"]
    if _dtp_deq_cache_on(st):
        for li in range(L):
            st["deq_stale"][li][row] = True
            st["deq_dirty"][li][row] = []
    if bundle is None:
        if C["ring"]:
            # Clear the row's ring: the caller resets its bookkeeping to 0, and a
            # later feed starts at 0 -- foreign content must not linger.
            for li in range(L):
                st["k_store"][li][row].zero_()
                st["v_store"][li][row].zero_()
                if C["kv_int8"]:
                    st["k_scale"][li][row].zero_()
                    st["v_scale"][li][row].zero_()
        return
    n = min(int(p), int(bundle["ctx_len"]))
    ring = C["ring"]
    if ring:
        # The destination row may still hold a DIFFERENT lineage's ring (cold
        # imports land on idle slots): zero it so a deeply truncated import
        # (window reaching below the restored span) reads neutral zeros, never
        # foreign content. The caller resets ring_hi to n afterwards.
        for li in range(L):
            st["k_store"][li][row].zero_()
            st["v_store"][li][row].zero_()
            if C["kv_int8"]:
                st["k_scale"][li][row].zero_()
                st["v_scale"][li][row].zero_()
        take_b = bundle["k"][0].shape[0]
        base = int(bundle["ctx_len"]) - take_b
        keep = max(0, min(n - base, take_b))
        idx = torch.arange(base, base + keep, device=st["dev"]) % ring
        for li in range(L):
            st["k_store"][li][row, idx] = bundle["k"][li][:keep].to(st["dev"], non_blocking=True)
            st["v_store"][li][row, idx] = bundle["v"][li][:keep].to(st["dev"], non_blocking=True)
            if C["kv_int8"]:
                st["k_scale"][li][row, idx] = bundle["ks"][li][:keep].to(st["dev"], non_blocking=True)
                st["v_scale"][li][row, idx] = bundle["vs"][li][:keep].to(st["dev"], non_blocking=True)
    else:
        for li in range(L):
            st["k_store"][li][row, :n].copy_(bundle["k"][li][:n].to(st["dev"], non_blocking=True))
            st["v_store"][li][row, :n].copy_(bundle["v"][li][:n].to(st["dev"], non_blocking=True))
            if C["kv_int8"]:
                st["k_scale"][li][row, :n].copy_(bundle["ks"][li][:n].to(st["dev"], non_blocking=True))
                st["v_scale"][li][row, :n].copy_(bundle["vs"][li][:n].to(st["dev"], non_blocking=True))
