"""
Gemma-4 MTP drafter (google/gemma-4-31B-it-assistant).

A small 4-layer *cross-attention* draft model that rides on a Gemma-4-31B target.
It has no keys/values of its own: each of its layers projects only a query and
attends, with that query, over the TARGET's K/V cache -- the last sliding layer
(target layer 58) for its sliding layers and the last full layer (target layer 59)
for its full layer. It therefore writes no K/V, has no cache, and needs no prefill.

Per draft step it consumes:
  * the target's embedding of the token (5376-dim), and
  * a backbone-width state: the target's last decoder output *after* the target's
    final norm on the first step of a round, and the drafter's own post-projected
    output on subsequent steps.

Those are concatenated and projected down to the drafter width (1024) by
``pre_projection``. After the 4 blocks the drafter's ``post_projection`` produces
the next step's state, and its own tied head (1024-dim ``embed_tokens``) produces
logits over the shared 262144 vocab.

The drafter is a single-device model. The target may run tensor-parallel (KV
sharded across devices), so the two source layers' K/V are gathered onto the
drafter device once per verification round and reused for every draft step.

All drafter attention uses FlashInfer (``flashinfer.single_decode_with_kv_cache``),
per the task requirement -- NOT flash-attn. That single API covers both the
head_dim 512 full layer (which flash-attn's paged kernel refuses) and the
head_dim 256 sliding layers, and its ``window_left`` restores the sliding window.

Ported from the exllamav3-fork reference (``exllamav3/architecture/gemma4_assistant.py``
+ the generator's ``iterate_draftmodel_mtp_gen`` / ``iterate_gen`` MTP path),
adapted to the EXL2 fork's module/config/cache conventions.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from exllamav2.compat import safe_move_tensor
from exllamav2.capture_gate import capture_gate
from exllamav2.ext import exllamav2_ext as ext_c, none_tensor

# The drafter's own geometry (google/gemma-4-31B-it-assistant). These are read from
# the checkpoint's config.json at load time, but the defaults here document the shape.
_DRAFTER_HIDDEN = 1024
_DRAFTER_INTERMEDIATE = 8192
_DRAFTER_LAYERS = 4
_DRAFTER_LAYER_TYPES = ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"]
_DRAFTER_HEAD_DIM = 256
_DRAFTER_GLOBAL_HEAD_DIM = 512
_DRAFTER_NUM_Q_HEADS = 32
_DRAFTER_NUM_KV_HEADS = 16
_DRAFTER_NUM_GLOBAL_KV_HEADS = 4
_DRAFTER_SLIDING_WINDOW = 1024
_DRAFTER_VOCAB = 262144


def _rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Weighted RMSNorm over the last dim (fp32 reduce, back to input dtype).

    BUG 38 pattern (same fix the target got): the pure-torch fp32 chain was ~8 kernel
    dispatches per norm; at ~17 norms per draft step that was ~130 dispatches/step of
    host time, the bulk of the drafter's per-step cost. The fused ext kernel does the
    identical math (fp32 reduce, single rounding) in one launch.
    """
    shape = x.shape
    x2 = x.reshape(-1, shape[-1])
    y = torch.empty_like(x2)
    ext_c.rms_norm(x2, weight, y, eps)
    return y.view(shape)


def _head_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Per-head RMSNorm. ``x`` is (..., heads, head_dim), ``weight`` is (heads, head_dim)
    (the loader repeats the checkpoint's shared (head_dim,) weight, as headnorm.py does)."""
    if x.dtype != torch.half:
        x = x.to(torch.half)
    if not x.is_contiguous():
        x = x.contiguous()
    ext_c.head_norm(x, weight, none_tensor, x, eps, True)
    return x


def _gelu_tanh(x: torch.Tensor) -> torch.Tensor:
    return F.gelu(x, approximate = "tanh")


@dataclass
class _DrafterLayer:
    layer_idx: int
    is_full: bool
    head_dim: int
    num_q_heads: int
    num_kv_heads: int
    rope_index: int          # 0 = base (proportional, 512), 1 = alt (default, 256)
    sliding_window: int      # 0 for full
    input_ln: torch.Tensor
    q_proj: torch.Tensor     # (num_q*hd, hidden)
    q_norm: torch.Tensor     # (num_q_heads, head_dim), repeated from the shared (head_dim,)
    o_proj: torch.Tensor     # (hidden, num_q*hd)
    post_attn_ln: torch.Tensor
    pre_ff_ln: torch.Tensor
    gate: torch.Tensor       # (inter, hidden)
    up: torch.Tensor         # (inter, hidden)
    down: torch.Tensor       # (hidden, inter)
    post_ff_ln: torch.Tensor
    layer_scalar: torch.Tensor


class Gemma4AssistantDrafter:

    """
    The Gemma-4 MTP draft model. Construct with the loaded target model, the draft
    checkpoint directory, and a device. Call :meth:`gather_target` once per
    verification round (after the target has advanced its cache), then
    :meth:`draft_window` to produce a speculative window.
    """

    def __init__(
        self,
        target,
        draft_dir: str,
        device: int = 0,
        num_draft_tokens: int = 6,
        sparse_head_columns: int = 0,
    ):
        self.target = target
        self.tcfg = target.config
        self.device = device
        self.dev = torch.device("cuda", device)
        self.num_draft_tokens = num_draft_tokens
        self.sparse_head_columns = int(sparse_head_columns or
                                       os.environ.get("EXL2_SPARSE_DRAFT_HEAD", "0"))
        self.draft_dir = draft_dir
        # TP head (EXL2_MTP_TP, MP only): the assistant head is sharded across the
        # workers' VC vocab ranges (loaded at enable_mtp); the master keeps no full
        # copy. Full-head logits/rows fan out via the process group. The hot sparse
        # subset stays on the master; the draft graph is disabled (can't bake fanout).
        self._tp_head = os.environ.get("EXL2_MTP_TP", "0") != "0" and hasattr(target, "workers")

        # Drafter geometry from its own config.json (fall back to the known defaults).
        self._read_config(draft_dir)

        # Target-side sources the drafter taps.
        #   * embedding  : target.modules[0] (CPU table, is_tp in TP mode)
        #   * final norm : the RMSNorm just before the target's lm_head
        #   * kv layers  : last full (59) and last sliding (58) target attention layers
        self.t_embed = target.modules[0]
        # The drafter indexes the target table with ARBITRARY token ids directly
        # (_target_embed / the graph's GPU table bypass the shard-aware forward). With the
        # vocab-sharded embedding (EXL2_TP_VOCAB_EMBED) the rank-local table holds
        # only this rank's rows -> out-of-bounds CUDA assert. Keep a full CPU copy
        # for the drafter: host RAM is plentiful, the per-token H2D is ~10 KB, and
        # the lookup stays off the collective path (the drafter runs on the master
        # alone, so it cannot participate in the embedding all_reduce).
        self._t_embed_full = None
        if getattr(self.t_embed, "_tp_vocab_shard", None) is not None:
            _prev = self.t_embed.device_idx
            self.t_embed.device_idx = -1
            try:
                _w = self.t_embed.load_weight(cpu = True)
            finally:
                self.t_embed.device_idx = _prev
            _w = _w.data.clone()
            if target.config.scale_emb != 1:
                _w *= target.config.scale_emb
            self._t_embed_full = _w
        self.t_final_norm = target.modules[target.head_layer_idx - 1]
        assert type(self.t_final_norm).__name__ == "ExLlamaV2RMSNorm", \
            f"drafting requires an RMSNorm final norm, got {type(self.t_final_norm).__name__}"

        n = self.tcfg.num_hidden_layers - getattr(self.tcfg, "num_kv_shared_layers", 0)
        types = list(self.tcfg.layer_types[:n])
        self.t_last_full = max(i for i, t in enumerate(types) if t == "full_attention")
        self.t_last_swa = max(i for i, t in enumerate(types) if t == "sliding_attention")

        # Weight-only quant opt-ins (default OFF, fp16 path unchanged):
        #   EXL2_MTP_WEIGHTS / legacy EXL2_MTP_INT8_W -- weight-only INT8/INT4 GEMVs
        #                       (custom mtp_int8_gemm / mtp_int4_gemm kernels; halves
        #                       the drafter's weight-read bandwidth at INT8, ~72% at
        #                       INT4 -- the m=1 GEMV floor). INT8 keeps the legacy
        #                       per-output-row fp16 scales; INT4 is per-group(32).
        #   EXL2_MTP_INT8_KV -- INT8 copy of the gathered FULL-layer target K/V shadow,
        #                       read by the int8 flash-decode kernel (halves the
        #                       long-context cross-attention KV read). SWA stays fp16.
        from exllamav2.weight_quant import resolve_weight_mode
        self._w_mode = resolve_weight_mode("EXL2_MTP_WEIGHTS", "EXL2_MTP_INT8_W")
        self._int8_w = self._w_mode == "int8"
        self._int4_w = self._w_mode == "int4"
        self._q6_w = self._w_mode == "q6"
        self._int8_kv = os.environ.get("EXL2_MTP_INT8_KV", "0") != "0"
        self._w8 = {}          # id(fp16 weight) -> (int8 (N,K), fp16 scale (N,))
        self._w4 = {}          # id(fp16 weight) -> (packed uint8 (N,K/2), fp16 scale (N,K/grp), grp)
        self._w6 = {}          # id(fp16 weight) -> (packed uint8 (N,K*3/4), fp16 scale (N,K/grp), grp)
        self._i8bufs = {}      # (B, nq, splits) -> (po, pl) persistent partials
        self._e_kvl = None     # eager scalar's persistent (1,) int32 kv_len
        self._g_kvl = None     # scalar graph's persistent (1,) int32 kv_len
        self._b_kvl = None     # batch's persistent (max_batch,) int32 kv_lens
        self._b_rowmap = None  # batch's persistent (max_batch,) int32 shadow row map
        if self._int8_kv and self.num_q_heads % self.num_global_kv_heads != 0:
            print("[mtp-drafter] INT8 KV needs nq % global_kv_heads == 0; staying fp16",
                  flush = True)
            self._int8_kv = False

        # Drafter weights (fp16 on self.device).
        self._load_weights(draft_dir)
        if self._int8_w or self._int4_w:
            self._quantize_weights()

        # Sparse draft head (opt-in): frequency-subset vocab columns for the draft
        # argmax; verification keeps the full head. None = full head always.
        self.sparse = None
        if self.sparse_head_columns > 0:
            from exllamav2.sparse_head import SparseHead, stats_key_for
            from exllamav2.weight_quant import resolve_sparse_weight_mode
            _smode = resolve_sparse_weight_mode(self._w_mode)
            if self._tp_head:
                self.sparse = SparseHead(
                    None, self.sparse_head_columns,
                    stats_key_for(getattr(self.tcfg, "model_dir", "model"), self.vocab_size),
                    self.vocab_size, self.dev,
                    int8 = _smode == "int8", int4 = _smode == "int4", q6 = _smode == "q6",
                    full_logits_fn = self._tp_head_logits, full_rows_fn = self._tp_head_rows)
            else:
                self.sparse = SparseHead(
                    self.head, self.sparse_head_columns,
                    stats_key_for(getattr(self.tcfg, "model_dir", "model"), self.head.shape[0]),
                    self.vocab_size, self.dev,
                    int8 = _smode == "int8", int4 = _smode == "int4", q6 = _smode == "q6")

        # Per-round gathered target K/V (None until gather_target runs).
        self.kv_full = None   # (1, L, num_global_kv_heads, global_head_dim)
        self.kv_swa = None    # (1, L, num_kv_heads, head_dim)
        self.kv_full_len = 0
        self.kv_swa_len = 0
        self.kv_swa_window_beg = 0

        # RoPE tables come from the target's device context so the drafter's queries
        # rotate exactly as the target's keys did (proportional for full, default for
        # sliding). Cached per device.
        self._rope = None

        # CUDA-graph draft window (MP backend, EXL2_MTP_DRAFT_GRAPH=1). The eager
        # drafter is host-dispatch-bound (~2.2 ms/step after the fused-norm fix, GPU
        # floor ~0.5 ms). The WHOLE W-step window is captured into one graph: embed
        # index_select from a GPU-resident table, argmax -> next step's index, and the
        # post-projected state all chain on-device -- zero host round trips per round.
        # Attention is FI paged decode (fa2) over the persistent MTP shadows, reading
        # only the valid prefix; kv_len is constant within a window (the drafter writes
        # no KV), so one host-side plan per round outside the graph serves every step
        # (the target's proven BUG 103 fixed-buffer graph contract).
        self._draft_graph = None
        self._graph_failed = False
        self._gpu_embed = None      # (vocab, backbone) fp16 device table, scale folded in
        self._g_state = None        # (1,1,backbone) final-normed base state input
        self._g_id_in = None        # (1,1) int64 base token input
        self._g_ids = None          # (1,W) int64 drafted ids output
        self._g_pos = None          # (1,) int32 device frontier position (RoPE)
        self._g_full = None         # FI paged-decode wrapper entry (full hd512 source)
        self._g_swa = None          # FI paged-decode wrapper entry (SWA hd256 source)
        self._kf_base = None        # full-depth (max_seq_len, kvh, hd) gather buffers
        self._vf_base = None
        self._ks_base = None        # ring-depth (ring, kvh, hd)
        self._vs_base = None

        # Multi-batch drafting (MP slot scheduler): the gathered shadows are 4-D
        # (max_batch, depth, kvh, hd); one eager FlashInfer batch-decode wrapper per
        # source geometry serves all active rows. The drafter writes no K/V, so the
        # per-row kv lengths are FIXED within a round: plan once, run per draft step.
        self._b_st = None           # target._mtp_kv (4-D shadows)
        self._b_rows = None         # cache rows of the active batch
        self._b_full_lens = None
        self._b_swa_lens = None
        self._b_wrap_full = None
        self._b_wrap_swa = None
        self._b_pr_full = None      # per-row A/B wrappers (EXL2_BATCH_DRAFT_PERROW)
        self._b_pr_swa = None
        self._b_pos = None          # (max_batch,) int32 device frontier positions
        # Batched whole-window draft graphs (EXL2_MTP_DRAFT_GRAPH=1, multi-batch):
        # one captured graph per active batch size, same on-device chaining contract
        # as the scalar draft graph (GPU embed, argmax -> next step, FI paged decode
        # over the persistent 4-D shadows with one host plan per round). The eager
        # batch path is host-dispatch-bound exactly like the scalar eager path was.
        self._b_graphs = {}         # B -> dict(graph, state, id_in, ids, pos, full, swa)
        self._b_graph_failed = set()  # batch sizes whose capture failed (eager fallback)
        self._bg_pages = None       # shared page views over the 4-D shadows

    # ------------------------------------------------------------------ config

    def _read_config(self, draft_dir: str):
        path = os.path.join(draft_dir, "config.json")
        cfg = {}
        tc = {}
        if os.path.exists(path):
            with open(path, encoding = "utf-8") as f:
                cfg = json.load(f)
            tc = cfg.get("text_config", cfg)
        # backbone_hidden_size is the *target* width (5376), read from the top-level config.
        self.backbone_hidden_size = cfg.get("backbone_hidden_size", self.tcfg.hidden_size)
        self.hidden_size = tc.get("hidden_size", _DRAFTER_HIDDEN)
        self.intermediate_size = tc.get("intermediate_size", _DRAFTER_INTERMEDIATE)
        self.num_hidden_layers = tc.get("num_hidden_layers", _DRAFTER_LAYERS)
        self.layer_types = tc.get("layer_types", _DRAFTER_LAYER_TYPES)
        self.head_dim = tc.get("head_dim", _DRAFTER_HEAD_DIM)
        self.global_head_dim = tc.get("global_head_dim", tc.get("head_dim", _DRAFTER_GLOBAL_HEAD_DIM))
        self.num_q_heads = tc.get("num_attention_heads", _DRAFTER_NUM_Q_HEADS)
        self.num_kv_heads = tc.get("num_key_value_heads", _DRAFTER_NUM_KV_HEADS)
        self.num_global_kv_heads = tc.get("num_global_key_value_heads", tc.get("num_key_value_heads", _DRAFTER_NUM_GLOBAL_KV_HEADS))
        self.sliding_window = tc.get("sliding_window", _DRAFTER_SLIDING_WINDOW)
        self.rms_norm_eps = tc.get("rms_norm_eps", 1e-6)
        self.vocab_size = tc.get("vocab_size", _DRAFTER_VOCAB)
        # num_assistant_tokens from generation_config.json (default draft length).
        self.num_assistant_tokens = 6
        gpath = os.path.join(draft_dir, "generation_config.json")
        if os.path.exists(gpath):
            try:
                with open(gpath, encoding = "utf-8") as f:
                    self.num_assistant_tokens = int(json.load(f).get("num_assistant_tokens", 6) or 6)
            except (OSError, ValueError):
                pass

    # ------------------------------------------------------------------ weights

    def _load_weights(self, draft_dir: str):
        from safetensors import safe_open
        st_path = os.path.join(draft_dir, "model.safetensors")
        if not os.path.exists(st_path):
            # Multi-file checkpoints: pick the first *.safetensors.
            cands = sorted(f for f in os.listdir(draft_dir) if f.endswith(".safetensors"))
            assert cands, f"no safetensors in {draft_dir}"
            st_path = os.path.join(draft_dir, cands[0])

        W = {}
        with safe_open(st_path, framework = "pt") as f:
            for k in f.keys():
                W[k] = f.get_tensor(k)

        dev = self.dev
        h = self.hidden_size

        def g(key, dtype = torch.half):
            assert key in W, f"missing draft weight {key}"
            return W[key].to(dev, dtype = dtype).contiguous()

        self.pre_projection = g("pre_projection.weight")      # (h, 2*backbone)
        self.post_projection = g("post_projection.weight")    # (backbone, h)
        # TP head: no master copy; shards loaded on every rank at enable_mtp.
        self.head = None if self._tp_head else g("model.embed_tokens.weight")  # (vocab, h) tied
        self.final_norm = g("model.norm.weight")              # (h,)

        self.layers = []
        for i in range(self.num_hidden_layers):
            full = self.layer_types[i] == "full_attention"
            hd = self.global_head_dim if full else self.head_dim
            nkv = self.num_global_kv_heads if full else self.num_kv_heads
            prefix = f"model.layers.{i}"
            self.layers.append(_DrafterLayer(
                layer_idx = i,
                is_full = full,
                head_dim = hd,
                num_q_heads = self.num_q_heads,
                num_kv_heads = nkv,
                rope_index = 0 if full else 1,
                sliding_window = 0 if full else self.sliding_window,
                input_ln = g(f"{prefix}.input_layernorm.weight"),
                q_proj = g(f"{prefix}.self_attn.q_proj.weight"),
                # head_norm kernel indexes w per head (w + hd*head); repeat the shared
                # (hd,) checkpoint weight to (nq, hd), exactly as ExLlamaV2HeadNorm.load.
                q_norm = g(f"{prefix}.self_attn.q_norm.weight").repeat(self.num_q_heads, 1),
                o_proj = g(f"{prefix}.self_attn.o_proj.weight"),
                post_attn_ln = g(f"{prefix}.post_attention_layernorm.weight"),
                pre_ff_ln = g(f"{prefix}.pre_feedforward_layernorm.weight"),
                gate = g(f"{prefix}.mlp.gate_proj.weight"),
                up = g(f"{prefix}.mlp.up_proj.weight"),
                down = g(f"{prefix}.mlp.down_proj.weight"),
                post_ff_ln = g(f"{prefix}.post_feedforward_layernorm.weight"),
                layer_scalar = g(f"{prefix}.layer_scalar").view(1),
            ))

    # ------------------------------------------------------------------ INT8

    @staticmethod
    def _quant_rows(w: torch.Tensor):
        """Per-output-row symmetric INT8 + fp16 scale (same scheme as the target's
        INT8 KV shadow). Chunked to bound the fp16 transient on the vocab head."""
        N, K = w.shape
        q = torch.empty((N, K), dtype = torch.int8, device = w.device)
        s = torch.empty(N, dtype = torch.half, device = w.device)
        for i in range(0, N, 32768):
            blk = w[i:i + 32768]
            amax = blk.abs().amax(dim = 1, keepdim = True).clamp_min(1e-8)
            sc = (amax / 127.0).half()
            q[i:i + blk.shape[0]] = torch.round(blk / sc).clamp_(-127, 127).to(torch.int8)
            s[i:i + blk.shape[0]] = sc.view(-1)
        return q.contiguous(), s.contiguous()

    def _quantize_weights(self):
        """Quantize every drafter GEMV weight (fp16 originals kept: the sparse head
        rebuilds its subset from the full head, and the fp16 path stays the fallback).
        INT8 = legacy per-output-row; INT4 = per-group(32) packed nibbles."""
        ws = [w for w in [self.pre_projection, self.post_projection, self.head] if w is not None]
        for L in self.layers:
            ws += [L.q_proj, L.o_proj, L.gate, L.up, L.down]
        if self._q6_w:
            from exllamav2.weight_quant import quantize_q6, q6_group_for
            with torch.inference_mode(False):
                for w in ws:
                    grp = q6_group_for(w.shape[1])
                    if grp == 0:
                        print(f"[mtp-drafter] Q6 needs K % 4 == 0 (got {w.shape[1]}); "
                              f"staying fp16", flush = True)
                        self._q6_w = False
                        return
                    self._w6[id(w)] = (*quantize_q6(w, grp), grp)
            print(f"[mtp-drafter] Q6 weight-only GEMVs enabled ({len(ws)} matrices, "
                  f"per-group(32))", flush = True)
            return
        if self._int4_w:
            from exllamav2.weight_quant import quantize_int4, int4_group_for
            with torch.inference_mode(False):
                for w in ws:
                    grp = int4_group_for(w.shape[1])
                    if grp == 0:
                        print(f"[mtp-drafter] INT4 needs K % 8 == 0 (got {w.shape[1]}); "
                              f"staying fp16", flush = True)
                        self._int4_w = False
                        return
                    self._w4[id(w)] = (*quantize_int4(w, grp), grp)
            print(f"[mtp-drafter] INT4 weight-only GEMVs enabled ({len(ws)} matrices, "
                  f"per-group(32))", flush = True)
            return
        with torch.inference_mode(False):
            for w in ws:
                self._w8[id(w)] = self._quant_rows(w)
        print(f"[mtp-drafter] INT8 weight-only GEMVs enabled ({len(ws)} matrices)",
              flush = True)

    def _lin(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        """x @ w.t() with the INT8/INT4 weight-only kernel when quantized (m <= 8)."""
        shp = x.shape
        if x.numel() // shp[-1] <= 8:
            if self._q6_w:
                e = self._w6.get(id(w))
                if e is not None:
                    return ext_c.mtp_q6_gemm(
                        x.reshape(-1, shp[-1]).contiguous(), e[0], e[1],
                        e[2]).view(*shp[:-1], w.shape[0])
            elif self._int4_w:
                e = self._w4.get(id(w))
                if e is not None:
                    return ext_c.mtp_int4_gemm(
                        x.reshape(-1, shp[-1]).contiguous(), e[0], e[1],
                        e[2]).view(*shp[:-1], w.shape[0])
            elif self._int8_w:
                e = self._w8.get(id(w))
                if e is not None:
                    return ext_c.mtp_int8_gemm(
                        x.reshape(-1, shp[-1]).contiguous(), e[0], e[1]).view(*shp[:-1], w.shape[0])
        return x @ w.t()

    def _i8_partials(self, B: int, nq: int, hd: int, depth: int):
        splits = max(8, min(256, depth // 512))
        key = (B, nq, splits)
        b = self._i8bufs.get(key)
        if b is None:
            with torch.inference_mode(False):
                b = (torch.empty(B, splits, nq, hd, device = self.dev, dtype = torch.float32),
                     torch.empty(B, splits, nq, 2, device = self.dev, dtype = torch.float32))
            self._i8bufs[key] = b
        return b, splits

    def _cross_attn_int8(self, q: torch.Tensor, B: int, nq: int, hd: int,
                         kv_len_dev: torch.Tensor, depth: int,
                         row_map: torch.Tensor = None):
        """INT8 flash-decode over the gathered FULL-layer shadow (the target's
        int8_decode kernel: GQA, per-row device kv_len, split-KV, graph-safe).
        q (B, nq, hd) already normed + RoPE'd; sm_scale 1.0 exactly as the FI path.
        row_map: logical batch -> physical shadow row (batched draft over the active
        slot subset); None = identity (scalar path, row 0)."""
        from exllamav2.cache import kv_i8_group
        st = self.target._mtp_kv
        nkv = self.num_global_kv_heads
        (po, pl), splits = self._i8_partials(B, nq, hd, depth)
        o = torch.empty(B, nq, hd, device = self.dev, dtype = torch.half)
        ext_c.int8_decode(q.contiguous(), st["kf8"], st["vf8"], st["kfs"], st["vfs"],
                          o, po, pl, kv_len_dev, B, nq, nkv, splits, 1.0, hd,
                          row_map if row_map is not None else none_tensor,
                          kv_i8_group(st["kfs"], hd, st["kf8"]))
        return o.view(B, 1, nq * hd)

    # ------------------------------------------------------------------ rope

    def _get_rope(self):
        if self._rope is None:
            ctx = self.target.get_device_context(self.device, scratch = False)
            # rope_index 0 = base (proportional, full 512), 1 = alt (default, sliding 256)
            self._rope = (
                (ctx.sin[0], ctx.cos[0]),
                (ctx.sin[1], ctx.cos[1]),
            )
        return self._rope

    # ------------------------------------------------------------------ target gather

    def gather_target(self, cache):
        """
        Gather the target's last full (59) and last sliding (58) K/V onto the drafter
        device, once per round. ``cache`` is the (TP) target cache.

        MP backend: when the target is a ``TPProcessGroup`` (its K/V lives in
        separate worker processes, one per GPU) the gather goes through
        ``target.gather_kv_mtp()`` -- incremental pipe pulls joined on the parent --
        instead of the in-process cross-device copies below.
        """
        if cache is None:
            return
        if hasattr(self.target, "gather_kv_mtp"):
            k_full, v_full, k_swa, v_swa, seq_len, window_beg = self.target.gather_kv_mtp()
            # INT8-primary shadow: no full-depth fp16 full-layer buffer exists; the
            # full-layer attention reads the INT8 copy directly (kv_full stays None).
            self.kv_full = (k_full, v_full)
            self.kv_full_len = seq_len
            self.kv_swa = (k_swa, v_swa)
            # Change98: the gathered SWA tensor is 3-D (S, kvh, hd) -- the valid length is
            # shape[0]. No-shadow mode returns None buffers: compute the valid ring length
            # from seq_len/window_beg (the distributed cross-attn reads native KV).
            if k_swa is not None:
                self.kv_swa_len = k_swa.shape[0]
            else:
                _ring = getattr(self.target.cache, "kv_state_size", self.sliding_window)
                self.kv_swa_len = max(0, min(seq_len - window_beg, _ring))
            self.kv_swa_window_beg = window_beg
            # Change98: the draft graph reads the FULL-DEPTH buffers (fixed shape, stable
            # address) with device-side length masks, not the per-round prefix slices.
            st = getattr(self.target, "_mtp_kv", None)
            if st is not None:
                self._kf_base = None if st.get("i8p") else st["kf"]
                self._vf_base = None if st.get("i8p") else st["vf"]
                self._ks_base = st["ks"]
                self._vs_base = st["vs"]
            return
        # TP cache: per-device slices. Non-TP: a single cache.
        if hasattr(cache, "caches"):
            per_dev = [(i, c) for i, c in enumerate(cache.caches) if c is not None]
            seq_len = cache.current_seq_len
            window_beg = getattr(cache, "window_beg", 0)
        else:
            per_dev = [(self.device, cache)]
            seq_len = cache.current_seq_len
            window_beg = 0

        # Full layer (59): each device holds a slice of the global kv heads (1 head on a
        # 4-way split); joining them along the kv-head axis (dim 1 of the sliced (S, nkv, hd)
        # tensor) reconstructs the full (S, num_global_kv_heads, global_head_dim) cache.
        # INT8-primary caches have no fp16 full-layer buffer: dequantize each rank's
        # slice into a transient fp16 tensor first (single-process TP path; the MP
        # production path pipes INT8 through gather_kv_mtp instead).
        from exllamav2.cache import kvq_dequant

        def _join(layer, length):
            """Join every rank's kv-head slice of one target layer into fp16 on
            the drafter device. A quantized primary (any per-side precision, full
            layer or SWA ring) is dequantized slice-wise first; a fp16 layer is
            read directly."""
            ks, vs = [], []
            for _, c in per_dev:
                pair = getattr(c, "kv_i8", {}).get(layer)
                if pair is not None:
                    ki, vi, ksc, vsc = pair
                    kvh = c.layer_num_kv_heads[layer]
                    hd = c.layer_head_dims[layer]
                    tk = torch.empty(length, kvh, hd, dtype = torch.half, device = ki.device)
                    tv = torch.empty(length, kvh, hd, dtype = torch.half, device = ki.device)
                    kvq_dequant(ki[0], vi[0],
                                ksc[0] if ksc is not None else None,
                                vsc[0] if vsc is not None else None,
                                tk, tv, 0, length, kvh, hd)
                    torch.cuda.synchronize(ki.device)
                    ks.append(tk.to(self.dev, non_blocking = True))
                    vs.append(tv.to(self.dev, non_blocking = True))
                else:
                    ks.append(c.key_states[layer][0, :length].to(self.dev, non_blocking = True))
                    vs.append(c.value_states[layer][0, :length].to(self.dev, non_blocking = True))
            return torch.cat(ks, dim = 1), torch.cat(vs, dim = 1)

        k_full, v_full = _join(self.t_last_full, seq_len)
        self.kv_full = (k_full, v_full)
        self.kv_full_len = seq_len

        # Sliding layer (58): ring of depth kv_state_size; valid prefix is
        # [0, seq_len - window_beg). Same kv-head join (16 heads total across devices).
        swa = per_dev[0][1]
        ring = swa.kv_state_size
        swa_len = min(seq_len - window_beg, ring)
        k_swa, v_swa = _join(self.t_last_swa, swa_len)
        self.kv_swa = (k_swa, v_swa)
        self.kv_swa_len = swa_len
        self.kv_swa_window_beg = window_beg

    # ------------------------------------------------------------------ embedding / state

    def _target_embed(self, token_id: torch.Tensor) -> torch.Tensor:
        """
        Target embedding of a (1,1) token id, moved to the drafter device (fp16).

        Does a direct row lookup on the target's (CPU-resident in TP mode) embedding table
        rather than calling ``t_embed.forward``: the latter, in TP mode, writes into the
        target's pinned staging buffer (``ctx.copy_pinned``), which we don't want to touch
        between rounds. The result is scaled exactly as the target's own forward scales it
        (``normalize_embeddings`` -> *sqrt(hidden)), so the drafter sees the same values the
        target's blocks saw.
        """
        tid = token_id.to("cpu", non_blocking = False).long()
        # Full CPU copy when the target table is vocab-sharded (see __init__).
        w = self._t_embed_full if self._t_embed_full is not None \
            else self.t_embed.embedding.weight                 # (vocab, backbone)
        e = w[tid]                                             # (1,1,backbone)
        ap = self.t_embed.archparams
        if getattr(ap, "normalize_embeddings", False):
            e = e * (self.backbone_hidden_size ** 0.5)
        if e.device != self.dev:
            e = e.to(self.dev, non_blocking = True)
        return e.half()

    def _target_final_norm(self, state: torch.Tensor) -> torch.Tensor:
        """Apply the target's final RMSNorm to a (1,1,backbone) pre-norm state."""
        w = self.t_final_norm.weight
        if w.device != self.dev:
            w = w.to(self.dev, non_blocking = True)
        eps = self.t_final_norm.variance_epsilon
        return _rmsnorm(state, w, eps)

    # ------------------------------------------------------------------ attention

    def _cross_attn(self, layer: _DrafterLayer, x_norm: torch.Tensor, pos: int):
        """
        Cross-attention of one drafter layer: project the query, norm + RoPE it, and
        attend (FlashInfer) over the gathered target K/V for this layer's source.
        ``x_norm`` is (1, 1, hidden). Returns (1, 1, hidden) (the o_proj output).
        """
        hd = layer.head_dim
        nq = layer.num_q_heads
        q = self._lin(x_norm, layer.q_proj)              # (1,1,nq*hd)
        q = q.view(1, 1, nq, hd)
        q = _head_rmsnorm(q, layer.q_norm, self.rms_norm_eps)
        # RoPE the query at absolute position pos (NEOX), matching the target's keys.
        sin, cos = self._get_rope()[layer.rope_index]
        ext_c.rope_(q, sin, cos, pos, nq, hd, none_tensor, True)

        # vLLM-style distributed cross-attn (opt-in EXL2_MTP_DIST_XATTN=1): workers attend
        # their LOCAL KV shard, NCCL combines tiny partials -- no peer KV over P2P. Eager
        # fan-out path; the graph path captures the same NCCL ops per-rank. DEFAULT ON
        # (2026-12-02 user order): ~2x long-ctx gen vs IPC peer-KV read; verified Gemma-4
        # INT8 B=1..4 parity MATCH + bit-exact. =0 restores the IPC peer-read path.
        if (os.environ.get("EXL2_MTP_DIST_XATTN", "1") != "0"
                and hasattr(self.target, "draft_cross_attn_dist")):
            if layer.is_full:
                li, kl, wl, tk = self.t_last_full, self.kv_full_len, -1, self.num_global_kv_heads
            else:
                li, kl, wl, tk = self.t_last_swa, self.kv_swa_len, self.sliding_window - 1, self.num_kv_heads
            out = self.target.draft_cross_attn_dist(q.view(1, nq, hd), li, [kl], wl, nq, tk)
            return self._lin(out.view(1, 1, nq * hd), layer.o_proj)

        # No-shadow graph-safe cross-attention (MP): master attends each rank's
        # IPC-mapped KV slice IN PLACE via P2P (int8_decode/FI) -- capturable, no pipe,
        # no gathered shadow.
        if hasattr(self.target, "draft_cross_attn_ipc"):
            if layer.is_full:
                li, kl, wl, tk = self.t_last_full, self.kv_full_len, -1, self.num_global_kv_heads
            else:
                li, kl, wl, tk = self.t_last_swa, self.kv_swa_len, self.sliding_window - 1, self.num_kv_heads
            out = self.target.draft_cross_attn_ipc(q.view(1, nq, hd), li, [kl], wl, nq, tk)
            return self._lin(out.view(1, 1, nq * hd), layer.o_proj)

        # Select the source K/V and its valid length.
        if layer.is_full:
            k, v = self.kv_full
            kv_len = self.kv_full_len
            window_left = -1
        else:
            k, v = self.kv_swa
            kv_len = self.kv_swa_len
            # FlashInfer's window_left is INCLUSIVE (last window_left+1 keys), matching
            # flash-attn's window_size=(W, W) on a causal decode only when passed as W-1.
            window_left = self.sliding_window - 1

        # INT8 KV shadow decode (full layer): half the KV bytes, no prefix copy.
        st = getattr(self.target, "_mtp_kv", None)
        if layer.is_full and self._int8_kv and st is not None and "kf8" in st:
            if self._e_kvl is None:
                with torch.inference_mode(False):
                    self._e_kvl = torch.zeros(1, dtype = torch.int32, device = self.dev)
            self._e_kvl.fill_(kv_len)
            out = self._cross_attn_int8(q.view(1, nq, hd), 1, nq, hd,
                                        self._e_kvl, st["kf8"].shape[1])
            return self._lin(out, layer.o_proj)          # (1,1,hidden)

        # FlashInfer single-request decode: q (H, D), k/v (S, HKV, D) NHD, no RoPE
        # (pos_encoding_mode NONE -- the query is already rotated, the keys were
        # rotated by the target). GQA is handled internally.
        # gather_target() already stored k/v as (S, HKV, D); take the valid prefix only.
        q2 = q[0, 0].contiguous()                        # (nq, hd)
        k2 = k[:kv_len].contiguous()                     # (kv_len, nkv, hd)
        v2 = v[:kv_len].contiguous()
        from exllamav2 import attn_backend
        if attn_backend.has_flashinfer:
            import flashinfer
            out = flashinfer.single_decode_with_kv_cache(
                q2, k2, v2,
                kv_layout = "NHD",
                pos_encoding_mode = "NONE",
                window_left = window_left,
                sm_scale = 1.0,
            )                                            # (nq, hd)
        else:
            # Windows / no-FlashInfer: same math as a fp32 masked GEMV (any head_dim).
            out = self._cross_attn_torch(q2, k2, v2, window_left)
        out = out.view(1, 1, nq * hd)
        return self._lin(out, layer.o_proj)              # (1,1,hidden)

    def _cross_attn_torch(self, q2: torch.Tensor, k2: torch.Tensor,
                          v2: torch.Tensor, window_left: int) -> torch.Tensor:
        """No-FlashInfer fallback for _cross_attn (Windows). Identical contract to
        single_decode_with_kv_cache(..., pos_encoding_mode NONE, sm_scale 1.0):
        q (nq, hd), k/v (S, nkv, hd) NHD, window_left INCLUSIVE (-1 = full).
        fp32 scores, GQA via per-KV-head batched GEMV."""
        nq, hd = q2.shape
        S, nkv, _ = k2.shape
        g = nq // nkv
        qg = q2.view(nkv, g, hd).float()
        kf = k2.permute(1, 0, 2).float()                 # (nkv, S, hd)
        vf = v2.permute(1, 0, 2).float()
        scores = torch.bmm(qg, kf.transpose(-1, -2))     # (nkv, g, S), sm_scale 1.0
        if 0 <= window_left < S - 1:
            scores[:, :, :S - (window_left + 1)] = float("-inf")
        probs = torch.softmax(scores, dim = -1)
        out = torch.bmm(probs, vf)                       # (nkv, g, hd)
        return out.reshape(nq, hd).to(q2.dtype)

    # ------------------------------------------------------------------ block

    def _block(self, layer: _DrafterLayer, x: torch.Tensor, pos: int) -> torch.Tensor:
        """
        One drafter transformer block (Gemma-4 post-norm convention, matching the
        exllamav3 reference and the EXL2 target):

            x += post_attn_ln( cross_attn( input_ln(x) ) )
            x += post_ff_ln(  mlp( pre_ff_ln(x) ) )
            x *= layer_scalar
        """
        h = self.hidden_size
        # Attention branch
        y = _rmsnorm(x, layer.input_ln, self.rms_norm_eps)
        a = self._cross_attn(layer, y, pos)
        a = _rmsnorm(a, layer.post_attn_ln, self.rms_norm_eps)
        x = x + a
        # MLP branch
        y = _rmsnorm(x, layer.pre_ff_ln, self.rms_norm_eps)
        gate = self._lin(y, layer.gate)
        up = self._lin(y, layer.up)
        y = _gelu_tanh(gate) * up
        y = self._lin(y, layer.down)
        y = _rmsnorm(y, layer.post_ff_ln, self.rms_norm_eps)
        x = x + y
        # Layer scalar
        x = x * layer.layer_scalar
        return x

    # ------------------------------------------------------------------ one step

    def _step(self, token_id: torch.Tensor, state: torch.Tensor, pos: int, first: bool,
              use_sparse: bool = False, probe: bool = False):
        """
        One draft step. Returns (logits (1,1,vocab or subset), next_state (1,1,backbone)).
        ``state`` is the backbone-width input state (pre-final-norm on the first
        step, already post-projected afterwards). ``use_sparse``: logits over the
        sparse head's column subset (caller maps argmax back via sparse.map_ids).
        ``probe``: measure full-vs-sparse argmax agreement on this state (miss gate).
        """
        if first:
            state = self._target_final_norm(state)
        emb = self._target_embed(token_id)               # (1,1,backbone)
        y = torch.cat((emb, state), dim = -1)            # (1,1,2*backbone)
        x = self._lin(y, self.pre_projection)            # (1,1,hidden)
        for layer in self.layers:
            x = self._block(layer, x, pos)
        x = _rmsnorm(x, self.final_norm, self.rms_norm_eps)
        next_state = self._lin(x, self.post_projection)  # (1,1,backbone)
        if probe and self.sparse is not None:
            self.sparse.probe(x)
        if use_sparse and self.sparse is not None and self.sparse.active:
            logits = self.sparse.logits(x)               # (1,1,columns)
        else:
            logits = self._head_logits(x)                # (1,1,vocab)
        return logits, next_state

    def _head_logits(self, x: torch.Tensor) -> torch.Tensor:
        if self._tp_head:
            return self._tp_head_logits(x)
        return self._lin(x, self.head)

    def _tp_head_logits(self, x: torch.Tensor) -> torch.Tensor:
        shp = x.shape
        # Fanout assembles on the master device; move to the drafter device so
        # draft_device != 0 (e.g. cuda:3) doesn't mix devices in probe/argmax.
        return self.target.draft_head_logits_assist(x.reshape(-1, shp[-1])).view(*shp[:-1], -1).to(self.dev)

    def _tp_head_rows(self, ids: torch.Tensor) -> torch.Tensor:
        return self.target.draft_head_rows_assist(ids).to(self.dev)

    # ------------------------------------------------------------------ draft window

    def draft_window(self, last_token: torch.Tensor, last_state: torch.Tensor, pos: int,
                     window: int | None = None, return_logits: bool = False):
        """
        Produce a speculative window of ``window`` token ids (greedy) starting from
        ``last_token`` / ``last_state``.

        The drafter reads the target's K/V, which ends at position ``pos - 1`` (the target
        has ``pos`` tokens in cache). Its query sits at ``pos`` -- the INPUT token's own
        absolute position -- for EVERY draft step; it does not advance, because the
        drafter writes no K/V of its own. This matches the exllamav3 reference
        (``params["positions"] = kv_seqlens``, held constant across the draft loop; the
        input bonus sits exactly at kv_seqlens). A query one position ahead (the old
        mode-B pos+1) shifts every query-key relative distance and collapses long-context
        acceptance.

        :param last_token: (1,1) id of the round's input token (the pending bonus in
            mode B, the last committed token in mode A).
        :param last_state: (1,1,backbone) target pre-final-norm hidden state of the
            token PRECEDING the input (the round's first state input).
        :param pos: the input token's absolute position (== number of cached tokens in
            mode B).
        :param window: number of draft tokens to produce (default num_draft_tokens).
        :return: (1, window) tensor of drafted token ids.
        """
        assert (self.kv_full is not None or self._int8_kv) and self.kv_swa is not None, \
            "call gather_target(cache) before draft_window"
        window = self.num_draft_tokens if window is None else window
        # Change98: graph path (MP backend only). Default OFF -- eager FlashInfer drafting
        # is the best verified state; EXL2_MTP_DRAFT_GRAPH=1 opts into the experiment.
        # Finding: the masked-GEMV graph (the only graph-safe dynamic-length attention here;
        # FI paged bakes scheduling, ragged crashes on replay) cannot beat eager FI. fp16
        # scores are fast (draft ~13.6 ms) but round before softmax and drop long-ctx
        # acceptance (32k 3.18->2.45). fp32 scores restore acceptance (cos 1.0 vs FI) but
        # the full-depth fp32 attention is bandwidth-bound (draft ~18 ms @4k, ~34 ms @32k),
        # erasing the launch-overhead saving: net neutral @4k/counting, a LOSS @32k vs eager.
        # Eager FI reads only kv_len in fp16 with optimized kernels. Re-enable only if a
        # graph-safe dynamic-length hd512 FI kernel becomes available.
        # BUG 105: the graph draft path only produces argmax ids (no per-step logits), so
        # when the caller needs logits for probabilistic acceptance (return_logits=True) we
        # must use the eager path, which returns (ids, logits). Otherwise the sampling caller
        # would unpack a single ids tensor and crash.
        _ipc = self._ipc_graph_ok()
        # Under the distributed TP head (self.head is None on the master) the FULL-head
        # graph branch can't run, but the SPARSE head keeps a master-local subset weight
        # (gathered at rebuild) whose GEMM is capturable -- so the graph works with
        # mtp_tp when the sparse head is active. The fanout is only used at rebuild/probe
        # (host-side, outside the graph). Full-head-under-TP stays eager.
        _head_graphable = (not self._tp_head) or (self.sparse is not None and self.sparse.active)
        if ((self._kf_base is not None or self._int8_kv or _ipc)
                and not self._graph_failed and not return_logits
                and _head_graphable
                and (getattr(self.target, "_mtp_kv", None) is not None or _ipc)
                and window == self.num_draft_tokens
                and os.environ.get("EXL2_MTP_DRAFT_GRAPH", "1") == "1"):
            self._ensure_draft_graph()
            if self._draft_graph is not None:
                return self._draft_window_graph(last_token, last_state, pos, window), None
        ids = []
        logits_list = []
        tok = last_token.to(self.dev, non_blocking = True)
        state = last_state.to(self.dev, non_blocking = True).half()
        if state.dim() == 1:                      # tolerate a flattened (H,) state
            state = state.view(1, 1, -1)
        # Sparse head: subset logits + id map for the greedy draft; return_logits
        # callers need the FULL distribution, so they always take the full head.
        use_sparse = (self.sparse is not None and self.sparse.active and not return_logits)
        probe = use_sparse and self.sparse.should_probe()
        for k in range(window):
            logits, state = self._step(tok, state, pos, first = (k == 0),
                                       use_sparse = use_sparse, probe = (probe and k == 0))
            nxt = torch.argmax(logits, dim = -1)         # (1,1)
            if use_sparse:
                nxt = self.sparse.map_ids(nxt)
            ids.append(nxt)
            logits_list.append(logits.float())
            tok = nxt
        ids_t = torch.cat(ids, dim = -1)                 # (1, window)
        # BUG 105: ALWAYS return a 2-tuple (ids, logits_or_None) so callers never unpack a
        # bare tensor (which iterates the window dim and crashes with a window-size-dependent
        # "not enough values to unpack"). logits is None unless return_logits=True.
        if return_logits:
            return ids_t, torch.cat(logits_list, dim = 1)
        return ids_t, None

    # ------------------------------------------------------------------ batched drafting

    def gather_target_batch(self, rows):
        """
        Multi-batch counterpart of gather_target: the target's joined K/V shadows are
        already per-row (TPProcessGroup._mtp_kv, 4-D), so this only records which rows
        are active and their valid lengths. Call after gather_kv_mtp_batch(rows).
        """
        st = getattr(self.target, "_mtp_kv", None)
        # No-shadow mode (st is None): the distributed cross-attn reads native per-rank
        # KV; only the per-row lengths + logical->physical row map are needed here.
        self._b_st = st
        self._b_rows = list(rows)
        cache = self.target.cache
        self._b_full_lens = [cache.seq_lens[r] for r in rows]
        ring = st["ks"].shape[1] if st is not None \
            else getattr(cache, "kv_state_size", self.sliding_window)
        self._b_swa_lens = [max(0, min(cache.seq_lens[r] - cache.window_begs[r], ring))
                            for r in rows]
        # Per-row kv_lens + row map (fixed within the round; the drafter writes no K/V).
        # Needed by the distributed cross-attn regardless of INT8. Normal tensors:
        # mutated in place on the scheduler thread outside the loader's InferenceMode.
        B = len(rows)
        with torch.inference_mode(False):
            if self._b_rowmap is None or self._b_rowmap.numel() < B:
                mb = max(B, getattr(self.target, "max_batch", B))
                self._b_kvl = torch.zeros(mb, dtype = torch.int32, device = self.dev)
                self._b_rowmap = torch.zeros(mb, dtype = torch.int32, device = self.dev)
            self._b_kvl[:B].copy_(torch.tensor(self._b_full_lens, dtype = torch.int32))
            self._b_rowmap[:B].copy_(torch.tensor(self._b_rows, dtype = torch.int32))

    def _b_ensure_wrappers(self):
        import flashinfer
        from exllamav2 import attn_backend
        if self._b_wrap_full is not None:
            return
        ws = attn_backend.FlashInferPaged._get_workspace(self.dev)
        # Eager wrappers (no CUDA graph): plan() once per round refreshes the scheduling
        # for the current per-row lengths; run() is one batched kernel per draft step.
        self._b_wrap_full = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
            ws, "NHD", backend = "fa2")
        self._b_wrap_swa = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
            ws, "NHD", backend = "fa2")

    def _b_plan(self):
        st = self._b_st
        page = 128
        for wrap, tensor, lens, nkv, hd, window in (
            (self._b_wrap_full, st["kf"], self._b_full_lens,
             self.num_global_kv_heads, self.global_head_dim, -1),
            (self._b_wrap_swa, st["ks"], self._b_swa_lens,
             self.num_kv_heads, self.head_dim, self.sliding_window - 1),
        ):
            if wrap is self._b_wrap_full and st.get("i8p"):
                continue
            depth = tensor.shape[1]
            npages = depth // page
            indptr = [0]
            indices = []
            lpl = []
            for r, l in zip(self._b_rows, lens):
                l = max(1, l)
                pv = (l + page - 1) // page
                base = r * npages
                indices.extend(range(base, base + pv))
                indptr.append(indptr[-1] + pv)
                lpl.append(l - (pv - 1) * page)
            wrap.plan(
                indptr = torch.tensor(indptr, dtype = torch.int32, device = self.dev),
                indices = torch.tensor(indices, dtype = torch.int32, device = self.dev),
                last_page_len = torch.tensor(lpl, dtype = torch.int32, device = self.dev),
                num_qo_heads = self.num_q_heads,
                num_kv_heads = nkv,
                head_dim = hd,
                page_size = page,
                pos_encoding_mode = "NONE",
                window_left = window,
                logits_soft_cap = None,
                sm_scale = 1.0,
                q_data_type = torch.half,
                kv_data_type = tensor.dtype,
            )

    def _cross_attn_batch(self, layer: _DrafterLayer, x_norm: torch.Tensor,
                          pos_t: torch.Tensor) -> torch.Tensor:
        """Batched cross-attention: (B,1,hidden) queries over the per-row target K/V.
        Same math as _cross_attn (RoPE at the per-row frontier, sm_scale 1.0, inclusive
        window_left = W-1), one FlashInfer batch-decode run for all rows."""
        hd = layer.head_dim
        nq = layer.num_q_heads
        B = x_norm.shape[0]
        q = self._lin(x_norm, layer.q_proj)              # (B,1,nq*hd)
        q = q.view(B, 1, nq, hd)
        q = _head_rmsnorm(q, layer.q_norm, self.rms_norm_eps)
        sin, cos = self._get_rope()[layer.rope_index]
        ext_c.rope_(q, sin, cos, -1, nq, hd, pos_t, True)
        if layer.is_full:
            li, lens, wl, tk = self.t_last_full, self._b_full_lens, -1, self.num_global_kv_heads
        else:
            li, lens, wl, tk = self.t_last_swa, self._b_swa_lens, self.sliding_window - 1, self.num_kv_heads
        # Honor EXL2_MTP_DIST_XATTN exactly like the scalar _cross_attn and the batch
        # GRAPH path: DEFAULT ON routes through the distributed collective (each rank
        # attends its LOCAL KV shard, NCCL combines) -- no peer KV over P2P. The eager
        # batch path previously hardcoded the IPC peer-read path, which crashes on the
        # unified paged pool (peer arena + small page-table buffers read over P2P); the
        # DIST path is the verified pool-mode route (B=1 scalar parity bit-exact).
        if (os.environ.get("EXL2_MTP_DIST_XATTN", "1") != "0"
                and hasattr(self.target, "draft_cross_attn_dist")):
            out = self.target.draft_cross_attn_dist(q.view(B, nq, hd), li, list(lens[:B]), wl, nq, tk,
                                                    self._b_rows[:B])
            return self._lin(out.view(B, 1, nq * hd), layer.o_proj)
        # No-shadow graph-safe cross-attention (MP): IPC-mapped peer KV attended in place.
        if hasattr(self.target, "draft_cross_attn_ipc"):
            out = self.target.draft_cross_attn_ipc(q.view(B, nq, hd), li, list(lens[:B]), wl, nq, tk,
                                                   self._b_rowmap[:B])
            return self._lin(out.view(B, 1, nq * hd), layer.o_proj)
        st = self._b_st
        page = 128
        if layer.is_full:
            k, v = st["kf"], st["vf"]
            wrap = self._b_wrap_full
            nkv = self.num_global_kv_heads
            if self._int8_kv and "kf8" in st and self._b_kvl is not None:
                out = self._cross_attn_int8(q.view(B, nq, hd), B, nq, hd,
                                            self._b_kvl[:B], st["kf8"].shape[1],
                                            self._b_rowmap[:B])
                return self._lin(out, layer.o_proj)
        else:
            k, v = st["ks"], st["vs"]
            wrap = self._b_wrap_swa
            nkv = self.num_kv_heads
        # A/B knob: per-row B=1 plans/runs instead of one B-row batched run. Isolates
        # the batched FI decode (kernel or plan metadata) from everything else when
        # multi-row draft quality degrades. EXL2_BATCH_DRAFT_PERROW=1 enables.
        if os.environ.get("EXL2_BATCH_DRAFT_PERROW", "0") == "1":
            import flashinfer
            from exllamav2 import attn_backend
            if self._b_pr_full is None:
                ws = attn_backend.FlashInferPaged._get_workspace(self.dev)
                self._b_pr_full = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
                    ws, "NHD", backend = "fa2")
                self._b_pr_swa = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
                    ws, "NHD", backend = "fa2")
            outs = []
            for b in range(B):
                r = self._b_rows[b]
                if layer.is_full:
                    wr, lens, nk, hd_, win = (self._b_pr_full, self._b_full_lens,
                                              self.num_global_kv_heads, self.global_head_dim, -1)
                    kk, vv = st["kf"], st["vf"]
                else:
                    wr, lens, nk, hd_, win = (self._b_pr_swa, self._b_swa_lens,
                                              self.num_kv_heads, self.head_dim,
                                              self.sliding_window - 1)
                    kk, vv = st["ks"], st["vs"]
                l = max(1, lens[b])
                pv = (l + page - 1) // page
                base = r * (kk.shape[1] // page)
                wr.plan(
                    indptr = torch.tensor([0, pv], dtype = torch.int32, device = self.dev),
                    indices = torch.tensor(list(range(base, base + pv)),
                                           dtype = torch.int32, device = self.dev),
                    last_page_len = torch.tensor([l - (pv - 1) * page],
                                                 dtype = torch.int32, device = self.dev),
                    num_qo_heads = nq, num_kv_heads = nk, head_dim = hd_,
                    page_size = page, pos_encoding_mode = "NONE", window_left = win,
                    logits_soft_cap = None, sm_scale = 1.0,
                    q_data_type = torch.half, kv_data_type = torch.half)
                kp = kk.view(-1, page, nk, hd_)
                vp = vv.view(-1, page, nk, hd_)
                outs.append(wr.run(q[b:b + 1].view(1, nq, hd), (kp, vp)))
            out = torch.cat(outs, dim = 0)
            return self._lin(out.view(B, 1, nq * hd), layer.o_proj)
        k_pages = k.view(-1, page, nkv, hd)
        v_pages = v.view(-1, page, nkv, hd)
        out = wrap.run(q.view(B, nq, hd), (k_pages, v_pages))   # (B, nq, hd)
        return self._lin(out.view(B, 1, nq * hd), layer.o_proj)

    def _block_batch(self, layer: _DrafterLayer, x: torch.Tensor,
                     pos_t: torch.Tensor) -> torch.Tensor:
        y = _rmsnorm(x, layer.input_ln, self.rms_norm_eps)
        a = self._cross_attn_batch(layer, y, pos_t)
        a = _rmsnorm(a, layer.post_attn_ln, self.rms_norm_eps)
        x = x + a
        y = _rmsnorm(x, layer.pre_ff_ln, self.rms_norm_eps)
        gate = self._lin(y, layer.gate)
        up = self._lin(y, layer.up)
        y = _gelu_tanh(gate) * up
        y = self._lin(y, layer.down)
        y = _rmsnorm(y, layer.post_ff_ln, self.rms_norm_eps)
        x = x + y
        return x * layer.layer_scalar

    def _step_batch(self, tok: torch.Tensor, state: torch.Tensor,
                    pos_t: torch.Tensor, first: bool,
                    use_sparse: bool = False, probe: bool = False):
        """One batched draft step. tok (B,1) device ids, state (B,1,backbone).
        use_sparse: logits over the sparse head's subset (caller maps argmax back).
        probe: measure full-vs-sparse argmax agreement on this step's hidden state."""
        if first:
            w = self.t_final_norm.weight
            if w.device != self.dev:
                w = w.to(self.dev, non_blocking = True)
            state = _rmsnorm(state, w, self.t_final_norm.variance_epsilon)
        tid = tok.to("cpu", non_blocking = False).long()
        w = self._t_embed_full if self._t_embed_full is not None \
            else self.t_embed.embedding.weight
        emb = w[tid]                                     # (B,1,backbone) CPU
        ap = self.t_embed.archparams
        if getattr(ap, "normalize_embeddings", False):
            emb = emb * (self.backbone_hidden_size ** 0.5)
        emb = emb.to(self.dev, non_blocking = True).half()
        y = torch.cat((emb, state), dim = -1)
        x = self._lin(y, self.pre_projection)
        for layer in self.layers:
            x = self._block_batch(layer, x, pos_t)
        x = _rmsnorm(x, self.final_norm, self.rms_norm_eps)
        next_state = self._lin(x, self.post_projection)
        if probe and self.sparse is not None:
            self.sparse.probe(x)
        if use_sparse and self.sparse is not None and self.sparse.active:
            logits = self.sparse.logits(x)               # (B,1,columns)
        else:
            logits = self._head_logits(x)
        return logits, next_state

    def draft_window_batch(self, base_tok: torch.Tensor, base_state: torch.Tensor,
                           pos: list, window: int | None = None) -> torch.Tensor:
        """
        Batched greedy draft window: (B, window) CPU ids for the active rows.

        ``base_tok`` (B,1) is each row's last decided token (the pending bonus),
        ``base_state`` (B,1,backbone) the target pre-final-norm state of each row's last
        COMMITTED token (the mode-B seed, one position stale exactly as in the scalar
        path), and ``pos[b]`` the row's frontier query position. Call
        gather_target_batch(rows) first; the per-row K/V lengths are fixed for the round.
        """
        # _b_rows is set by gather_target_batch regardless of shadow (no-shadow mode
        # has _b_st=None but still records rows + per-row lengths).
        assert self._b_rows is not None, "call gather_target_batch(rows) first"
        window = self.num_draft_tokens if window is None else window
        B = len(self._b_rows)
        # Sparse head: subset logits + id map for the greedy draft (the batch driver
        # never needs full logits -- acceptance runs on the TARGET's verified logits).
        use_sparse = self.sparse is not None and self.sparse.active
        probe = use_sparse and self.sparse.should_probe()
        graph = None
        if (window == self.num_draft_tokens and B not in self._b_graph_failed
                and (not self._tp_head or use_sparse)
                and (self._b_st is not None or self._ipc_graph_ok())
                and os.environ.get("EXL2_MTP_DRAFT_GRAPH", "1") == "1"):
            graph = self._ensure_draft_graph_batch(B)
            if graph is not None and probe:
                # Miss-rate probe: one EAGER first step, dual argmax on the same hidden
                # states (the scalar graph path's contract). A tripped gate drops the
                # graphs and falls through to the eager full-head window.
                with torch.inference_mode(False):
                    if self._b_st is not None:
                        self._b_ensure_wrappers()
                        self._b_plan()
                    self._b_ensure_pos(B, pos)
                tok0 = base_tok.to(self.dev, non_blocking = True).long()
                st0 = base_state.to(self.dev, non_blocking = True).half()
                if st0.dim() == 2:
                    st0 = st0.view(B, 1, -1)
                self._step_batch(tok0, st0, self._b_pos[:B], first = True,
                                 use_sparse = False, probe = True)
                if self.sparse.disabled:
                    self.invalidate_draft_graph()
                    graph = None
                    use_sparse = False
            if graph is not None:
                return self._draft_window_graph_batch(B, base_tok, base_state, pos, window)
        # NORMAL tensors: the first call may run inside the loader's InferenceMode
        # (load-time batch warmup), but these wrappers/buffers persist and are mutated
        # in place by every later plan()/fill from the scheduler thread OUTSIDE it.
        # Inference tensors would raise on those later in-place updates.
        with torch.inference_mode(False):
            if self._b_st is not None:
                self._b_ensure_wrappers()
                self._b_plan()
            self._b_ensure_pos(B, pos)
        tok = base_tok.to(self.dev, non_blocking = True).long()
        state = base_state.to(self.dev, non_blocking = True).half()
        if state.dim() == 2:
            state = state.view(B, 1, -1)
        ids = []
        for k in range(window):
            logits, state = self._step_batch(tok, state, self._b_pos[:B], first = (k == 0),
                                             use_sparse = use_sparse, probe = (probe and k == 0))
            nxt = torch.argmax(logits, dim = -1)         # (B,1)
            if use_sparse:
                nxt = self.sparse.map_ids(nxt)
            ids.append(nxt)
            tok = nxt
        return torch.cat(ids, dim = -1).cpu()            # (B, window)

    def _b_ensure_pos(self, B: int, pos: list):
        """(Re)allocate + fill the eager batch path's device frontier positions.
        Call under inference_mode(False) (job-thread in-place mutation)."""
        if self._b_pos is None or self._b_pos.numel() < B:
            self._b_pos = torch.zeros(max(B, getattr(self.target, "max_batch", B)),
                                      dtype = torch.int32, device = self.dev)
        self._b_pos[:B].copy_(torch.tensor(pos, dtype = torch.int32))

    # ------------------------------------------------------------------ batch draft graph

    def _graph_kv_plan_batch(self, B: int, full_lens: list, swa_lens: list):
        """Host-side per-round plan of the batch graph's two FI wrappers (OUTSIDE the
        graph). Per-row kv lengths are fixed within a draft window (the drafter writes
        no K/V), so one plan serves every captured step. plan() copies the dynamic
        metadata into the fixed buffers provided at construction -- the captured
        run()'s addresses stay stable (the target's BUG 103 graph contract)."""
        page = 128
        ent = self._b_graphs[B]
        if ent.get("dist"):
            # Distributed graph: per-row kv lengths into stable device buffers + master
            # rank-0 SWA FI plan (host, outside graph). Workers re-plan on the replay cmd.
            ent["kvl_full"].copy_(torch.tensor(full_lens, dtype = torch.int32))
            ent["kvl_swa"].copy_(torch.tensor(swa_lens, dtype = torch.int32))
            ent["rowmap"].copy_(torch.tensor(self._b_rows, dtype = torch.int32))
            self.target.plan_dist_swa_wrap(self.t_last_swa, swa_lens, self._b_rows, self.sliding_window - 1)
            return
        if ent.get("ipc"):
            # No-shadow IPC graph: the FULL layer's int8_decode reads per-row lengths +
            # the logical->physical row map from persistent device buffers; the fp16 SWA
            # layer's per-rank FI paged wrappers are replanned here (host, outside graph).
            ent["kvl_full"].copy_(torch.tensor(full_lens, dtype = torch.int32))
            ent["rowmap"].copy_(torch.tensor(self._b_rows, dtype = torch.int32))
            self.target.plan_xattn_swa_graph(ent["swa_ipc"], swa_lens, self._b_rows,
                                             self.sliding_window - 1)
            return
        if "kvl" in ent:
            ent["kvl"].copy_(torch.tensor(full_lens, dtype = torch.int32))
            ent["rowmap"].copy_(torch.tensor(self._b_rows, dtype = torch.int32))
        for e, lens, nkv, hd, window in (
            (ent["full"], full_lens, self.num_global_kv_heads, self.global_head_dim, -1),
            (ent["swa"], swa_lens, self.num_kv_heads, self.head_dim, self.sliding_window - 1),
        ):
            if e is None:
                continue
            npages = e["npages"]
            indptr = [0]
            indices = []
            lpl = []
            for r, l in zip(self._b_rows, lens):
                l = max(1, l)
                pv = (l + page - 1) // page
                base = r * npages
                indices.extend(range(base, base + pv))
                indptr.append(indptr[-1] + pv)
                lpl.append(l - (pv - 1) * page)
            e["wrapper"].plan(
                indptr = torch.tensor(indptr, dtype = torch.int32, device = self.dev),
                indices = torch.tensor(indices, dtype = torch.int32, device = self.dev),
                last_page_len = torch.tensor(lpl, dtype = torch.int32, device = self.dev),
                num_qo_heads = self.num_q_heads,
                num_kv_heads = nkv,
                head_dim = hd,
                page_size = page,
                pos_encoding_mode = "NONE",
                window_left = window,
                logits_soft_cap = None,
                sm_scale = 1.0,
                q_data_type = torch.half,
                kv_data_type = torch.half,
            )

    def _block_graph_fi_batch(self, layer: _DrafterLayer, x: torch.Tensor, ent: dict):
        """One drafter block for the captured batch window: same math as _block_batch,
        but attention is the graph-safe FI paged-decode run over the persistent 4-D
        shadows (per-row valid prefixes, fa2 fp16/fp32 softmax) and RoPE reads the
        per-row frontier positions from the entry's device tensor."""
        hd = layer.head_dim
        nq = layer.num_q_heads
        B = x.shape[0]
        y = _rmsnorm(x, layer.input_ln, self.rms_norm_eps)
        q = self._lin(y, layer.q_proj)
        q = q.view(B, 1, nq, hd)
        q = _head_rmsnorm(q, layer.q_norm, self.rms_norm_eps)
        sin, cos = self._get_rope()[layer.rope_index]
        ext_c.rope_(q, sin, cos, -1, nq, hd, ent["pos"], True)
        if ent.get("dist"):
            # vLLM-style distributed cross-attn (batch): NCCL broadcast q + master local
            # rank-0 partial + NCCL allreduce; workers' matching draft-xattn graph rendezvous
            # here on the dedicated draft communicator. KV stays local (no P2P KV read).
            source_li = self.t_last_full if layer.is_full else self.t_last_swa
            tk = self.num_global_kv_heads if layer.is_full else self.num_kv_heads
            kvl = ent["kvl_full"] if layer.is_full else ent["kvl_swa"]
            wl = -1 if layer.is_full else self.sliding_window - 1
            out = self.target.draft_cross_attn_dist_graph(
                q.view(B, nq, hd), source_li, ent["dist_q"][layer.layer_idx],
                ent["dist_p"][layer.layer_idx], kvl, ent["rowmap"], nq, tk, B, wl)
            a = self._lin(out.view(B, 1, nq * hd), layer.o_proj)
        elif ent.get("ipc"):
            # No-shadow graph-safe: FULL source layer INT8 (int8_decode over peer k8,
            # per-row lengths + row map from device buffers); SWA source layer fp16
            # (FI paged decode over peer ring pages). Both capturable, no shadow.
            if layer.is_full:
                out = self.target.draft_cross_attn_ipc_graph_b(
                    q.view(B, nq, hd), self.t_last_full, ent["kvl_full"],
                    ent["rowmap"], nq, self.num_global_kv_heads, B)
            else:
                out = self.target.draft_cross_attn_ipc_graph_swa(
                    q.view(B, nq, hd), ent["swa_ipc"], nq, self.num_kv_heads)
            a = self._lin(out.view(B, 1, nq * hd), layer.o_proj)
        else:
            kf_pages, vf_pages, ks_pages, vs_pages = self._bg_pages
            if layer.is_full:
                if self._int8_kv and "kvl" in ent:
                    out = self._cross_attn_int8(q.view(B, nq, hd), B, nq, hd,
                                                ent["kvl"], self._b_st["kf8"].shape[1],
                                                ent["rowmap"])
                    a = self._lin(out, layer.o_proj)
                else:
                    e, pages = ent["full"], (kf_pages, vf_pages)
                    out = e["wrapper"].run(q.view(B, nq, hd), pages)
                    a = self._lin(out.view(B, 1, nq * hd), layer.o_proj)
            else:
                e, pages = ent["swa"], (ks_pages, vs_pages)
                out = e["wrapper"].run(q.view(B, nq, hd), pages)
                a = self._lin(out.view(B, 1, nq * hd), layer.o_proj)
        a = _rmsnorm(a, layer.post_attn_ln, self.rms_norm_eps)
        x = x + a
        y = _rmsnorm(x, layer.pre_ff_ln, self.rms_norm_eps)
        gate = self._lin(y, layer.gate)
        up = self._lin(y, layer.up)
        y = _gelu_tanh(gate) * up
        y = self._lin(y, layer.down)
        y = _rmsnorm(y, layer.post_ff_ln, self.rms_norm_eps)
        x = x + y
        return x * layer.layer_scalar

    def _ensure_draft_graph_batch(self, B: int):
        """Capture the WHOLE W-step draft window for batch size B (lazy, once per B).

        Same contract as the scalar _ensure_draft_graph: GPU-resident embed table,
        on-device argmax -> next step's index and post-projected state chaining, FI
        graph-mode batch-decode wrappers with fixed metadata buffers replanned per
        round outside the graph. Every buffer is process-lifetime-held (the entry
        dict) or capture-pool-owned (BUG 110/121). The sparse subset is baked at
        capture; a rebuild/disable invalidates every batch graph explicitly.
        Capture failure falls back to the eager batch path for this B.
        """
        ent = self._b_graphs.get(B)
        if ent is not None:
            return ent
        _ipc = self._ipc_graph_ok()
        # Dist graph FULL layer uses int8_decode (needs INT8-primary KV); fp16 KV falls back
        # to eager dist (the _cross_attn path), so gate the graph on int8_primary.
        _dist = (os.environ.get("EXL2_MTP_DIST_XATTN", "1") != "0"
                 and hasattr(self.target, "draft_cross_attn_dist_graph")
                 and getattr(getattr(self.target, "cache", None), "int8_primary", False))
        if B in self._b_graph_failed or (not _ipc and self._b_st is None):
            return None
        _capture_sent = False
        try:
            import flashinfer
            from exllamav2 import attn_backend
            dev = self.dev
            H = self.backbone_hidden_size
            W = self.num_draft_tokens
            page = 128
            self._ensure_gpu_embed()
            if _ipc:
                # No-shadow: attention is int8_decode over IPC-mapped peer KV; no
                # gathered shadow, no FI wrappers/pages. Per-row lengths + row map
                # live in persistent device buffers replanned outside the graph.
                st = None
                i8p = True
                kf = vf = ks = vs = None
                self._bg_pages = None
            else:
                st = self._b_st
                kf, vf, ks, vs = st["kf"], st["vf"], st["ks"], st["vs"]
                i8p = bool(st.get("i8p"))
                if kf.dim() != 4 or (not i8p and kf.shape[1] % page) or ks.shape[1] % page:
                    raise RuntimeError(f"batch shadows not 4-D/page-aligned: {tuple(kf.shape)}")
                if self._bg_pages is None:
                    self._bg_pages = (
                        None if i8p else kf.view(-1, page, kf.shape[2], kf.shape[3]),
                        None if i8p else vf.view(-1, page, vf.shape[2], vf.shape[3]),
                        ks.view(-1, page, ks.shape[2], ks.shape[3]),
                        vs.view(-1, page, vs.shape[2], vs.shape[3]),
                    )
            workspace = attn_backend.FlashInferPaged._get_workspace(dev)

            def mk_entry(npages):
                indptr = torch.zeros(B + 1, dtype = torch.int32, device = dev)
                indices = torch.empty(B * npages, dtype = torch.int32, device = dev)
                lpl = torch.zeros(B, dtype = torch.int32, device = dev)
                return {
                    "wrapper": flashinfer.BatchDecodeWithPagedKVCacheWrapper(
                        workspace, "NHD",
                        use_cuda_graph = True,
                        backend = "fa2",
                        paged_kv_indptr_buffer = indptr,
                        paged_kv_indices_buffer = indices,
                        paged_kv_last_page_len_buffer = lpl,
                    ),
                    "npages": npages,
                }

            # inference_mode(False): capture may run inside the loader's InferenceMode
            # (load-time batch warmup); the graph's buffers are mutated in place by
            # every later replay-stage copy from the scheduler thread OUTSIDE it.
            with torch.inference_mode(False):
                ent = {
                    "graph": None,
                    "ipc": _ipc and not _dist,
                    "dist": _dist,
                    "full": None if (i8p or _ipc) else mk_entry(kf.shape[1] // page),
                    "swa": None if _ipc else mk_entry(ks.shape[1] // page),
                    "state": torch.empty((B, 1, H), dtype = torch.half, device = dev),
                    "id_in": torch.empty((B, 1), dtype = torch.long, device = dev),
                    "ids": torch.empty((B, W), dtype = torch.long, device = dev),
                    "pos": torch.zeros((B,), dtype = torch.int32, device = dev),
                }
                if _dist:
                    ent["dist_q"] = [torch.zeros(B, L.num_q_heads, L.head_dim, dtype = torch.half, device = dev) for L in self.layers]
                    ent["dist_p"] = [torch.zeros(B, L.num_q_heads, L.head_dim, dtype = torch.half, device = dev) for L in self.layers]
                    ent["kvl_full"] = torch.zeros(B, dtype = torch.int32, device = dev)
                    ent["kvl_swa"] = torch.zeros(B, dtype = torch.int32, device = dev)
                    ent["rowmap"] = torch.zeros(B, dtype = torch.int32, device = dev)
                    self.target.build_dist_swa_wrap(
                        self.t_last_swa, self.num_q_heads, self.num_kv_heads, dev, workspace, B)
                    ent["dist_specs"] = [(self.t_last_full if L.is_full else self.t_last_swa,
                                          L.is_full, L.head_dim, L.num_q_heads,
                                          -1 if L.is_full else self.sliding_window - 1,
                                          self.num_global_kv_heads if L.is_full else self.num_kv_heads) for L in self.layers]
                elif _ipc:
                    ent["kvl_full"] = torch.zeros(B, dtype = torch.int32, device = dev)
                    ent["rowmap"] = torch.zeros(B, dtype = torch.int32, device = dev)
                    ent["swa_ipc"] = self.target.build_xattn_swa_graph(
                        self.t_last_swa, self.num_q_heads, self.num_kv_heads, dev, workspace, B)
                elif self._int8_kv and "kf8" in st:
                    ent["kvl"] = torch.zeros(B, dtype = torch.int32, device = dev)
                    ent["rowmap"] = torch.zeros(B, dtype = torch.int32, device = dev)
                # Valid (non-degenerate) capture inputs: token 0's embed row, zero
                # state (RMSNorm eps guards), lengths >= 1 avoid all-masked softmax.
                ent["id_in"].zero_()
                ent["state"].zero_()
                ent["pos"].fill_(1)
                self._b_graphs[B] = ent
                self._graph_kv_plan_batch(B, self._b_full_lens, self._b_swa_lens)
                sparse_at_capture = self.sparse is not None and self.sparse.active

                def window_fn():
                    tok = ent["id_in"]
                    state = ent["state"]
                    for k in range(W):
                        emb = self._gpu_embed[tok.view(-1)].view(B, 1, H)
                        y = torch.cat((emb, state), dim = -1)
                        x = self._lin(y, self.pre_projection)
                        for layer in self.layers:
                            x = self._block_graph_fi_batch(layer, x, ent)
                        x = _rmsnorm(x, self.final_norm, self.rms_norm_eps)
                        state = self._lin(x, self.post_projection)
                        if sparse_at_capture:
                            tok = self.sparse.ids[self.sparse.logits(x).argmax(dim = -1)]
                        else:
                            tok = self._lin(x, self.head).argmax(dim = -1)
                        ent["ids"][:, k:k + 1].copy_(tok)

                if _dist:
                    _fl = [max(1, x) for x in self._b_full_lens]
                    _sl = [max(1, x) for x in self._b_swa_lens]
                    ent["kvl_full"].copy_(torch.tensor(_fl, dtype = torch.int32))
                    ent["kvl_swa"].copy_(torch.tensor(_sl, dtype = torch.int32))
                    ent["rowmap"].copy_(torch.tensor(self._b_rows, dtype = torch.int32))
                    self.target.plan_dist_swa_wrap(self.t_last_swa, _sl, self._b_rows, self.sliding_window - 1)
                    for d, w in sorted(self.target.workers.items()):
                        w.send("draft-xattn-graph", ("capture", ent["dist_specs"], _fl, _sl,
                                                     list(self._b_rows), W, B, self.num_q_heads, self.num_kv_heads))
                    _capture_sent = True
                with torch.cuda.device(dev):
                    s = torch.cuda.Stream(dev)
                    s.wait_stream(torch.cuda.current_stream(dev))
                    with torch.cuda.stream(s):
                        for _ in range(3):
                            window_fn()
                    torch.cuda.current_stream(dev).wait_stream(s)
                    g = torch.cuda.CUDAGraph()
                    with capture_gate(), torch.cuda.graph(g, pool = torch.cuda.graph_pool_handle()):
                        window_fn()
                ent["graph"] = g
                if _dist:
                    for d, w in sorted(self.target.workers.items()):
                        w.recv()
            print(f"[mtp-drafter] captured {W}-step batch draft window graph (B={B}, "
                  f"{'dist NCCL' if _dist else 'FI paged decode'}, GPU embed)", flush = True)
            return ent
        except Exception as e:
            self._b_graph_failed.add(B)
            self._b_graphs.pop(B, None)
            # A capture that raised AFTER fanning out "capture" leaves the workers'
            # completion replies undrained -> pipe desync (2026-12-10 crash). Drain them.
            if _capture_sent:
                self.target._drain_pending_replies()
            print(f"[mtp-drafter] batch graph capture failed B={B} "
                  f"({type(e).__name__}: {e}); eager fallback", flush = True)
            return None

    def _draft_window_graph_batch(self, B: int, base_tok, base_state, pos: list,
                                  window: int) -> torch.Tensor:
        ent = self._b_graphs[B]
        self._graph_kv_plan_batch(B, self._b_full_lens, self._b_swa_lens)
        ent["pos"].copy_(torch.tensor(pos, dtype = torch.int32))
        ent["id_in"].copy_(base_tok.to(self.dev, non_blocking = True).long())
        state = base_state.to(self.dev, non_blocking = True).half()
        if state.dim() == 2:
            state = state.view(B, 1, -1)
        # First step consumes the target's FINAL-NORMED state; later steps consume
        # the post-projected state the graph itself chains on-device.
        w = self.t_final_norm.weight
        if w.device != self.dev:
            w = w.to(self.dev, non_blocking = True)
        ent["state"].copy_(_rmsnorm(state, w, self.t_final_norm.variance_epsilon))
        if ent.get("dist"):
            _fl = [max(1, x) for x in self._b_full_lens]
            _sl = [max(1, x) for x in self._b_swa_lens]
            for d, w in sorted(self.target.workers.items()):
                w.send("draft-xattn-graph", ("replay", ent["dist_specs"], _fl, _sl,
                                             list(self._b_rows), self.num_draft_tokens, B,
                                             self.num_q_heads, self.num_kv_heads))
        try:
            ent["graph"].replay()
            if ent.get("dist"):
                for d, w in sorted(self.target.workers.items()):
                    w.recv()
        except Exception:
            if ent.get("dist"):
                self.target._drain_pending_replies()
            raise
        return ent["ids"].cpu()                          # (B, window)

    # ------------------------------------------------------------------ draft graph (FI)

    def _ensure_gpu_embed(self):
        """GPU-resident copy of the target embedding table (scale folded in once).

        The captured window indexes it on-device (no host round trip per step). Mirrors
        _target_embed's sources exactly: the full CPU copy when the target table is
        vocab-sharded (scale_emb already folded into it at load), else the module table;
        normalize_embeddings' sqrt(hidden) scale is folded here with an in-place fp16 mul
        (no fp32 transient of the 2.8 GB table).
        """
        if self._gpu_embed is not None:
            return
        w = self._t_embed_full if self._t_embed_full is not None \
            else self.t_embed.embedding.weight
        with torch.inference_mode(False):
            t = w.to(self.dev, dtype = torch.half)
            if getattr(self.t_embed.archparams, "normalize_embeddings", False):
                t.mul_(self.backbone_hidden_size ** 0.5)
        self._gpu_embed = t
        print(f"[mtp-drafter] GPU embed table: {t.shape[0]}x{t.shape[1]} fp16 "
              f"= {t.numel() * 2 / 2**20:.0f} MiB on cuda:{self.device}", flush = True)

    def _graph_kv_plan(self, full_len, swa_len):
        """Host-side per-round plan of the two drafter FI wrappers (OUTSIDE the graph).

        kv_len is constant within a draft window (the drafter writes no K/V), so one
        plan serves every captured step. Fixed indptr/indices/last_page_len buffers keep
        the captured run()'s addresses stable (the target's BUG 103 graph contract).
        """
        page = 128
        if getattr(self, "_g_dist", False):
            # Distributed graph: per-round kv lengths into stable device buffers + master
            # rank-0 SWA FI plan (host, outside the graph). Workers re-plan on replay cmd.
            self._g_kvl_full.fill_(full_len)
            self._g_kvl_swa.fill_(swa_len)
            self._g_rmap.fill_(0)
            self.target.plan_dist_swa_wrap(self.t_last_swa, [swa_len], [0], self.sliding_window - 1)
            return
        if getattr(self, "_g_ipc", False):
            # No-shadow IPC graph: the FULL layer's int8_decode reads its kv length from
            # a persistent device buffer; the fp16 SWA layer's per-rank FI paged wrappers
            # are replanned here (host, outside the graph) at the round's ring length.
            self._g_kvl_full.fill_(full_len)
            self.target.plan_xattn_swa_graph(self._g_swa_ipc, [swa_len], [0],
                                             self.sliding_window - 1)
            return
        if self._g_kvl is not None:
            self._g_kvl.fill_(full_len)
        for ent, l, nkv, hd, window in (
            (self._g_full, full_len, self.num_global_kv_heads, self.global_head_dim, -1),
            (self._g_swa, swa_len, self.num_kv_heads, self.head_dim, self.sliding_window - 1),
        ):
            if ent is None:
                continue
            pv = (l + page - 1) // page
            ent["indptr"][1].fill_(pv)
            ent["indices"][:pv].copy_(ent["page_ids"][:pv])
            ent["lpl"][0].fill_(l - (pv - 1) * page)
            ent["wrapper"].plan(
                indptr = ent["indptr"],
                indices = ent["indices"][:pv],
                last_page_len = ent["lpl"],
                num_qo_heads = self.num_q_heads,
                num_kv_heads = nkv,
                head_dim = hd,
                page_size = page,
                pos_encoding_mode = "NONE",
                window_left = window,
                logits_soft_cap = None,
                sm_scale = 1.0,
                q_data_type = torch.half,
                kv_data_type = torch.half,
            )

    def _block_graph_fi(self, layer: _DrafterLayer, x: torch.Tensor) -> torch.Tensor:
        """One drafter block for the captured window: same math as _block, but attention
        is a graph-safe FI paged-decode run over the persistent shadow (valid prefix only,
        fa2 fp16 with fp32 softmax -- the eager single_decode numerics family), and RoPE
        reads the frontier position from the device tensor."""
        hd = layer.head_dim
        nq = layer.num_q_heads
        y = _rmsnorm(x, layer.input_ln, self.rms_norm_eps)
        q = self._lin(y, layer.q_proj)
        q = q.view(1, 1, nq, hd)
        q = _head_rmsnorm(q, layer.q_norm, self.rms_norm_eps)
        sin, cos = self._get_rope()[layer.rope_index]
        ext_c.rope_(q, sin, cos, -1, nq, hd, self._g_pos, True)
        if getattr(self, "_g_dist", False):
            # vLLM-style distributed cross-attn (Phase 1b): NCCL broadcast q + master local
            # rank-0 partial + NCCL allreduce; workers' matching draft-xattn graph rendezvous
            # here. KV stays local on every rank (no P2P KV read).
            source_li = self.t_last_full if layer.is_full else self.t_last_swa
            tk = self.num_global_kv_heads if layer.is_full else self.num_kv_heads
            kvl = self._g_kvl_full if layer.is_full else self._g_kvl_swa
            wl = -1 if layer.is_full else self.sliding_window - 1
            out = self.target.draft_cross_attn_dist_graph(
                q.view(1, nq, hd), source_li, self._g_dist_q[layer.layer_idx],
                self._g_dist_p[layer.layer_idx], kvl, self._g_rmap, nq, tk, 1, wl)
            a = self._lin(out.view(1, 1, nq * hd), layer.o_proj)
        elif getattr(self, "_g_ipc", False):
            # No-shadow graph-safe: FULL source layer is INT8 (int8_decode over peer k8,
            # kv length from a persistent device buffer); SWA source layer is fp16 (FI
            # paged decode over peer ring pages). Both capturable, no host work, no shadow.
            if layer.is_full:
                out = self.target.draft_cross_attn_ipc_graph(
                    q.view(1, nq, hd), self.t_last_full, self._g_kvl_full,
                    nq, self.num_global_kv_heads)
            else:
                out = self.target.draft_cross_attn_ipc_graph_swa(
                    q.view(1, nq, hd), self._g_swa_ipc, nq, self.num_kv_heads)
            a = self._lin(out.view(1, 1, nq * hd), layer.o_proj)
        elif layer.is_full:
            if self._int8_kv and self._g_kvl is not None:
                st = self.target._mtp_kv
                out = self._cross_attn_int8(q.view(1, nq, hd), 1, nq, hd,
                                            self._g_kvl, st["kf8"].shape[1])
                a = self._lin(out, layer.o_proj)
            else:
                ent, pages = self._g_full, (self._g_kf_pages, self._g_vf_pages)
                # run() needs 3-D q (batch, heads, dim); 2-D is misread as q_len_per_req.
                out = ent["wrapper"].run(q.view(1, nq, hd), pages)
                a = self._lin(out.view(1, 1, nq * hd), layer.o_proj)
        else:
            ent, pages = self._g_swa, (self._g_ks_pages, self._g_vs_pages)
            out = ent["wrapper"].run(q.view(1, nq, hd), pages)
            a = self._lin(out.view(1, 1, nq * hd), layer.o_proj)
        a = _rmsnorm(a, layer.post_attn_ln, self.rms_norm_eps)
        x = x + a
        y = _rmsnorm(x, layer.pre_ff_ln, self.rms_norm_eps)
        gate = self._lin(y, layer.gate)
        up = self._lin(y, layer.up)
        y = _gelu_tanh(gate) * up
        y = self._lin(y, layer.down)
        y = _rmsnorm(y, layer.post_ff_ln, self.rms_norm_eps)
        x = x + y
        return x * layer.layer_scalar

    def _ipc_graph_ok(self):
        """No-shadow IPC draft graph is available: the target keeps no gathered MTP
        shadow, its KV is INT8-primary (each rank's k8/v8 IPC-mapped on the master),
        and the process group exposes the graph-safe in-place cross-attention. fp16
        no-shadow stays eager (FI single_decode over dynamic slices is not capturable)."""
        return (getattr(self.target, "_mtp_kv", None) is None
                and getattr(getattr(self.target, "cache", None), "int8_primary", False)
                and hasattr(self.target, "draft_cross_attn_ipc_graph"))

    def _ensure_draft_graph(self):
        """Capture the WHOLE draft window (W steps x 4 blocks + head + argmax) into one
        CUDA graph, lazily after the first gather. All chaining is device-side: embed
        index_select from the GPU table, argmax -> next step's index, post-projected
        state -> next step's input. Per round only the base token/state are copied in,
        the two FI wrappers are re-planned at the round's kv lengths, and the drafted
        ids are read out once -- zero per-step host round trips.

        Every buffer the graph touches is process-lifetime-held on self (inputs, shadow
        page views, FI metadata) or allocated inside capture (graph-private pool), per
        the BUG 110/121 contract. Capture failure falls back to the eager path.
        """
        if self._draft_graph is not None or self._graph_failed:
            return
        _ipc = self._ipc_graph_ok()
        if not _ipc and self._kf_base is None and not self._int8_kv:
            return
        _capture_sent = False
        try:
            import flashinfer
            from exllamav2 import attn_backend
            dev = self.dev
            H = self.backbone_hidden_size
            W = self.num_draft_tokens
            page = 128
            self._ensure_gpu_embed()
            _dist = (os.environ.get("EXL2_MTP_DIST_XATTN", "1") != "0"
                     and hasattr(self.target, "draft_cross_attn_dist_graph")
                     and getattr(getattr(self.target, "cache", None), "int8_primary", False))
            self._g_dist = _dist
            self._g_ipc = _ipc and not _dist
            _dist_specs = [(self.t_last_full if L.is_full else self.t_last_swa,
                            L.is_full, L.head_dim, L.num_q_heads,
                            -1 if L.is_full else self.sliding_window - 1,
                            self.num_global_kv_heads if L.is_full else self.num_kv_heads) for L in self.layers]
            self._dist_specs = _dist_specs
            if _ipc:
                kf = vf = ks = vs = None
            else:
                kf, vf = self._kf_base, self._vf_base
                ks, vs = self._ks_base, self._vs_base
            if not _ipc and ((kf is not None and kf.shape[0] % page) or ks.shape[0] % page):
                raise RuntimeError(f"shadow depth not page-aligned")
            self._g_kf_pages = kf.view(-1, page, kf.shape[1], kf.shape[2]) if kf is not None else None
            self._g_vf_pages = vf.view(-1, page, vf.shape[1], vf.shape[2]) if vf is not None else None
            self._g_ks_pages = ks.view(-1, page, ks.shape[1], ks.shape[2]) if ks is not None else None
            self._g_vs_pages = vs.view(-1, page, vs.shape[1], vs.shape[2]) if vs is not None else None

            workspace = attn_backend.FlashInferPaged._get_workspace(dev)

            def mk_entry(npages):
                indptr = torch.zeros(2, dtype = torch.int32, device = dev)
                indices = torch.empty(npages, dtype = torch.int32, device = dev)
                lpl = torch.zeros(1, dtype = torch.int32, device = dev)
                return {
                    "wrapper": flashinfer.BatchDecodeWithPagedKVCacheWrapper(
                        workspace, "NHD",
                        use_cuda_graph = True,
                        backend = "fa2",
                        paged_kv_indptr_buffer = indptr,
                        paged_kv_indices_buffer = indices,
                        paged_kv_last_page_len_buffer = lpl,
                    ),
                    "indptr": indptr, "indices": indices, "lpl": lpl,
                    "page_ids": torch.arange(npages, dtype = torch.int32, device = dev),
                }

            with torch.inference_mode(False):
                self._g_full = mk_entry(kf.shape[0] // page) if (not _ipc and kf is not None) else None
                self._g_swa = mk_entry(ks.shape[0] // page) if not _ipc else None
                self._g_state = torch.empty((1, 1, H), dtype = torch.half, device = dev)
                self._g_id_in = torch.empty((1, 1), dtype = torch.long, device = dev)
                self._g_ids = torch.empty((1, W), dtype = torch.long, device = dev)
                self._g_pos = torch.zeros((1,), dtype = torch.int32, device = dev)
                if _dist:
                    self._g_dist_q = [torch.zeros(1, L.num_q_heads, L.head_dim, dtype = torch.half, device = dev) for L in self.layers]
                    self._g_dist_p = [torch.zeros(1, L.num_q_heads, L.head_dim, dtype = torch.half, device = dev) for L in self.layers]
                    self._g_kvl_full = torch.zeros(1, dtype = torch.int32, device = dev)
                    self._g_kvl_swa = torch.zeros(1, dtype = torch.int32, device = dev)
                    self._g_rmap = torch.zeros(1, dtype = torch.int32, device = dev)
                    self.target.build_dist_swa_wrap(
                        self.t_last_swa, self.num_q_heads, self.num_kv_heads, dev, workspace, 1)
                if _ipc:
                    self._g_kvl_full = torch.zeros(1, dtype = torch.int32, device = dev)
                    self._g_swa_ipc = self.target.build_xattn_swa_graph(
                        self.t_last_swa, self.num_q_heads, self.num_kv_heads, dev, workspace, 1)
                elif self._int8_kv and "kf8" in getattr(self.target, "_mtp_kv", {}):
                    self._g_kvl = torch.zeros(1, dtype = torch.int32, device = dev)
                # Valid (non-degenerate) capture inputs: token 0's embed row, zero state
                # (RMSNorm eps guards), lengths >= 1 avoid an all-masked softmax.
                self._g_id_in.zero_()
                self._g_state.zero_()
                self._g_pos.fill_(1)
            self._graph_kv_plan(max(1, self.kv_full_len), max(1, self.kv_swa_len))

            # Sparse head baked at capture; a rebuild/disable invalidates the graph
            # (refresh_sparse_head / the probe gate), so the subset is stable here.
            sparse_at_capture = self.sparse is not None and self.sparse.active

            def window_fn():
                tok = self._g_id_in
                state = self._g_state
                for k in range(W):
                    emb = self._gpu_embed[tok.view(-1)].view(1, 1, H)
                    y = torch.cat((emb, state), dim = -1)
                    x = self._lin(y, self.pre_projection)
                    for layer in self.layers:
                        x = self._block_graph_fi(layer, x)
                    x = _rmsnorm(x, self.final_norm, self.rms_norm_eps)
                    state = self._lin(x, self.post_projection)
                    if sparse_at_capture:
                        tok = self.sparse.ids[self.sparse.logits(x).argmax(dim = -1)]
                    else:
                        tok = self._lin(x, self.head).argmax(dim = -1)
                    self._g_ids[:, k:k + 1].copy_(tok)

            if _dist:
                # Trigger workers to capture their matching W-step cross-attn graph; its
                # NCCL broadcast/allreduce rendezvous with this master graph's cross-attn
                # ops during the 3 warmup + capture passes below (same op count/order).
                _fl = [max(1, self.kv_full_len)]; _sl = [max(1, self.kv_swa_len)]; _rm = [0]
                self._g_kvl_full.fill_(_fl[0]); self._g_kvl_swa.fill_(_sl[0]); self._g_rmap.fill_(0)
                self.target.plan_dist_swa_wrap(self.t_last_swa, _sl, _rm, self.sliding_window - 1)
                for d, w in sorted(self.target.workers.items()):
                    w.send("draft-xattn-graph", ("capture", _dist_specs, _fl, _sl, _rm,
                                                 W, 1, self.num_q_heads, self.num_kv_heads))
                _capture_sent = True
            with torch.cuda.device(dev):
                s = torch.cuda.Stream(dev)
                s.wait_stream(torch.cuda.current_stream(dev))
                with torch.cuda.stream(s):
                    for _ in range(3):
                        window_fn()
                torch.cuda.current_stream(dev).wait_stream(s)
                g = torch.cuda.CUDAGraph()
                with capture_gate(), torch.cuda.graph(g, pool = torch.cuda.graph_pool_handle()):
                    window_fn()
            self._draft_graph = g
            if _dist:
                for d, w in sorted(self.target.workers.items()):
                    w.recv()
            print(f"[mtp-drafter] captured {W}-step draft window graph "
                  f"({'dist NCCL' if _dist else 'FI paged decode'}, GPU embed)", flush = True)
        except Exception as e:
            self._graph_failed = True
            self._draft_graph = None
            self._gpu_embed = None   # don't hold 2.7 GB for a path that won't be used
            # Drain workers' undrained capture replies so a failed capture can't desync
            # the pipe (2026-12-10 draft_head_rows_assist None-part crash).
            if _capture_sent:
                self.target._drain_pending_replies()
            print(f"[mtp-drafter] graph capture failed ({type(e).__name__}: {e}); "
                  f"eager fallback", flush = True)
            if os.environ.get("EXL2_MTP_CAPDBG", "0") != "0":
                import traceback
                traceback.print_exc()

    def _draft_window_graph(self, last_token, last_state, pos, window):
        # Miss-rate probe (every _PROBE_EVERY windows): one eager first step, dual
        # argmax. If the gate trips, drop the graph and re-enter draft_window, which
        # recaptures with the full head.
        if self.sparse is not None and self.sparse.should_probe():
            self.sparse.probe(self._probe_hidden(last_token, last_state, pos))
            if self.sparse.disabled:
                self.invalidate_draft_graph()
                return self.draft_window(last_token, last_state, pos, window)[0]
        self._g_pos.fill_(pos)
        self._graph_kv_plan(max(1, self.kv_full_len), max(1, self.kv_swa_len))
        self._g_id_in.copy_(last_token.to(self.dev, non_blocking = True))
        state = last_state.to(self.dev, non_blocking = True).half()
        if state.dim() == 1:
            state = state.view(1, 1, -1)
        # First step consumes the target's FINAL-NORMED state; later steps consume the
        # post-projected state the graph itself chains on-device.
        self._g_state.copy_(self._target_final_norm(state))
        if getattr(self, "_g_dist", False):
            # Workers replay their matching cross-attn graph; NCCL rendezvous with this
            # master graph replay. Per-round lens/row_map sent host-side (outside graph).
            _fl = [max(1, self.kv_full_len)]; _sl = [max(1, self.kv_swa_len)]; _rm = [0]
            for d, w in sorted(self.target.workers.items()):
                w.send("draft-xattn-graph", ("replay", self._dist_specs, _fl, _sl, _rm,
                                             self.num_draft_tokens, 1, self.num_q_heads, self.num_kv_heads))
        try:
            self._draft_graph.replay()
            if getattr(self, "_g_dist", False):
                for d, w in sorted(self.target.workers.items()):
                    w.recv()
        except Exception:
            if getattr(self, "_g_dist", False):
                self.target._drain_pending_replies()
            raise
        return self._g_ids.cpu()                         # (1, window)

    def _probe_hidden(self, last_token, last_state, pos):
        """Eager first-step final-norm hidden state for the sparse-head probe."""
        tok = last_token.to(self.dev, non_blocking = True)
        s = last_state.to(self.dev, non_blocking = True).half()
        if s.dim() == 1:
            s = s.view(1, 1, -1)
        s = self._target_final_norm(s)
        emb = self._target_embed(tok)
        x = self._lin(torch.cat((emb, s), dim = -1), self.pre_projection)
        for layer in self.layers:
            x = self._block(layer, x, pos)
        return _rmsnorm(x, self.final_norm, self.rms_norm_eps)

    # ------------------------------------------------------------------ sparse head lifecycle

    def observe_tokens(self, ids):
        """Feed prompt/generated token ids into the sparse head's frequency stats."""
        if self.sparse is not None:
            self.sparse.observe(ids)

    def refresh_sparse_head(self):
        """Job-boundary subset rebuild; a changed subset invalidates the draft graph."""
        if self.sparse is not None and self.sparse.rebuild():
            self.invalidate_draft_graph()
            print(f"[mtp-drafter] sparse draft head rebuilt: "
                  f"{self.sparse.subset.shape[0]} columns", flush = True)

    def invalidate_draft_graph(self):
        self._draft_graph = None
        # Batch graphs bake the sparse subset at capture too -- a rebuild/disable
        # invalidates every batch size's graph (recaptured lazily on the next round).
        if self._b_graphs:
            for ent in self._b_graphs.values():
                ent["graph"] = None
            self._b_graphs.clear()

    # ------------------------------------------------------------------ helpers

    def footprint(self) -> int:
        n = self.pre_projection.numel() + self.post_projection.numel() + self.final_norm.numel()
        if self.head is not None:
            n += self.head.numel()
        for L in self.layers:
            n += (L.input_ln.numel() + L.q_proj.numel() + L.q_norm.numel() + L.o_proj.numel()
                  + L.post_attn_ln.numel() + L.pre_ff_ln.numel() + L.gate.numel() + L.up.numel()
                  + L.down.numel() + L.post_ff_ln.numel() + L.layer_scalar.numel())
        return n * 2
