from __future__ import annotations

"""
Built-in MTP drafter for NemoChonk-Nano (nemochonk-plan.md P3).

The checkpoint ships a one-layer MoE MTP decoder under mtp_* (EAGLE-style, depth 3).
Structure (reference mistral_large5/nvidia/mtp.py + checkpoint):

  mtp_norm_e / mtp_norm_h : RMSNorm (plain x*w) on embedding / hidden
  mtp_linear              : 2H -> H
  mtp_layers.0            : single-stream pre-norm DSA-MQA + latent MoE block
                            (attention_norm -> DSA w/ own indexer+KV; post_attention
                             add+norm; shortcut_moe_pre_norm reads the BLOCK INPUT x;
                             latent MoE + shared; residual = x + attn + moe)
  mtp_norm                : final RMSNorm

Each step: cat(norm_e(embed(tok)), norm_h(h)) -> mtp_linear -> MTP layer -> mtp_norm
-> borrowed target lm_head. h is the target's final post-norm hidden (first step) or
the drafter's own mtp_norm output (later steps). The MTP DSA keeps its OWN per-row
K/V + indexer-key cache (fp16 KV per mtp.dsa.fp8_kv_cache=false; fp8 indexer).

The mtp_* tensors are copied through the converter unquantized (fp16). This drafter
mirrors Qwen35MTPDrafter's scalar + per-row batch protocol so BuiltinMTPMPAdapter /
MTPMPDriver / MTPMPBatchDriver drive it unchanged.
"""

import os
import torch
import torch.nn.functional as F

from exllamav2.stloader import STFile
from exllamav2.compat import safe_move_tensor
from exllamav2.nemochonk import (
    _clamped_relu2, _rms_norm, _layer_norm, _fp8_fake_quant,
)

from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from exllamav2.model import ExLlamaV2


class NemoChonkMTPDrafter:

    def __init__(self, model: ExLlamaV2, device=0, num_draft_tokens: int = 3,
                 max_seq_len: int | None = None, max_batch: int = 1,
                 sparse_head_columns: int = 0):
        self.model = model
        self.cfg = model.config
        self.device = torch.device(device if isinstance(device, str) else f"cuda:{device}")
        self.num_draft_tokens = num_draft_tokens
        self.max_batch = max_batch
        self._row = 0
        self.kv_lens = [0] * max_batch
        self.hidden_size = self.cfg.hidden_size
        self.nq = self.cfg.num_attention_heads
        self.nkv = self.cfg.num_key_value_heads
        self.hd = self.cfg.head_dim
        self.nkg = self.nq // self.nkv
        self.eps = self.cfg.norm_eps
        self.max_seq_len = max_seq_len or self.cfg.max_seq_len
        self.clamp = self.cfg.nemo_clamp_scale
        self.routed_scale = self.cfg.nemo_routed_scale
        self.topk = self.cfg.num_experts_per_token
        self.num_experts = self.cfg.num_experts
        self.latent = self.cfg.nemo_expert_latent_dim
        self.inter = self.cfg.nemo_expert_hidden_dim
        self.inh = self.cfg.nemo_index_heads
        self.ihd = self.cfg.nemo_index_head_dim
        self.index_eps = self.cfg.nemo_index_norm_eps
        self.index_topk = self.cfg.nemo_index_topk
        self.fp8_indexer = self.cfg.nemo_fp8_indexer
        self.weights_scale = (self.ihd ** -0.5) * (self.inh ** -0.5)
        # The driver pipes the PRE-readout 3-stream residual (extract_state_indices
        # taps the readout module's input); the drafter applies the readout itself.
        self.backbone_hidden_size = self.cfg.nemo_num_residuals * self.hidden_size
        self._pg = None
        self.sparse_head_columns = sparse_head_columns

        self.weights = {}
        self._load_weights()

        # Borrowed target embed + head (full copies on the master).
        emb_mod = self.model.modules[0]
        self._full_embed = emb_mod.get_weight() if hasattr(emb_mod, "get_weight") else None
        head_mod = self.model.modules[self.model.head_layer_idx]
        self._full_head = head_mod.linear.weight.data if hasattr(head_mod, "linear") else None
        # Target readout (mix + final norm) applied to the piped 3-stream state.
        self._readout_logit = None
        self._target_norm_w = None
        self._load_readout()

        # Per-row own KV + indexer cache (fp16).
        self.k_cache = torch.zeros((max_batch, self.max_seq_len, self.nkv, self.hd),
                                   dtype=torch.half, device=self.device)
        self.v_cache = torch.zeros_like(self.k_cache)
        self.idx_cache = torch.zeros((max_batch, self.max_seq_len, self.ihd),
                                     dtype=torch.half, device=self.device)
        self._draft_state = None  # last h_out per row (EAGLE recurrence)

    # ------------------------------------------------------------------ loading

    def _st(self, key):
        fn = self.cfg.tensor_file_map.get(key)
        if fn is None:
            return None
        st = STFile.open(fn, keymap=self.cfg.arch.keymap)
        return st.get_tensor(key, device=self.device)

    def _load_weights(self):
        w = self.weights
        for k in ["mtp_norm_e.weight", "mtp_norm_h.weight", "mtp_norm.weight", "mtp_linear.weight"]:
            w[k] = self._st(k).half()
        p = "mtp_layers.0."
        for k in ["attention.wq.weight", "attention.wk.weight", "attention.wv.weight", "attention.wo.weight",
                  "attention_norm.weight", "ffn_norm.weight",
                  "attention.indexer.wq_b.weight", "attention.indexer.wk.weight",
                  "attention.indexer.weights_proj.weight",
                  "attention.indexer.k_norm.weight", "attention.indexer.k_norm.bias",
                  "attention.indexer.q_input_norm.weight", "attention.indexer.q_input_norm.bias",
                  "gate.weight", "routed_expert_down_proj.weight", "routed_expert_up_proj.weight",
                  "routed_expert_norm.weight", "shortcut_moe_pre_norm.weight",
                  "shared_experts.w1.weight", "shared_experts.w2.weight",
                  "experts.w1", "experts.w2"]:
            w[p + k] = self._st(p + k).half()
        w[p + "router_biases"] = self._st(p + "router_biases").float()

    def _load_readout(self):
        rl = self._st("wide_residual_readout.read_logit")
        if rl is not None:
            self._readout_logit = rl.float()
        nk = getattr(self.cfg.arch.lm, "norm_key", "norm")
        tn = self._st(self.cfg.arch.lm_prefix + nk + ".weight")
        if tn is not None:
            self._target_norm_w = tn.half()

    def _apply_readout(self, streams):
        # streams (B,T,nr*H) -> mix + final norm -> (B,T,H). The driver pipes the
        # pre-readout 3-stream residual (extract_state_indices = readout input).
        nr = self.cfg.nemo_num_residuals
        B, T, _ = streams.shape
        r = streams.view(B, T, nr, self.hidden_size)
        f = torch.sigmoid(self._readout_logit).to(streams.dtype)
        mix = torch.matmul(f, r)
        return _rms_norm(mix, self._target_norm_w, self.eps)

    def _target_hidden(self, streams):
        # Piped target state is the pre-readout 3-stream residual -> post-readout H.
        return self._apply_readout(streams.to(self.device)).half()

    # ------------------------------------------------------------------ MTP layer

    def _dsa(self, x, row, past_len):
        """NoPE sparse MQA over the drafter's own KV cache. x (B,T,H)."""
        w = self.weights
        p = "mtp_layers.0."
        B, T, _ = x.shape
        q = F.linear(x, w[p + "attention.wq.weight"]).view(B, T, self.nq, self.hd)
        k = F.linear(x, w[p + "attention.wk.weight"]).view(B, T, self.nkv, self.hd)
        v = F.linear(x, w[p + "attention.wv.weight"]).view(B, T, self.nkv, self.hd)
        # write own KV (fp16; mtp fp8_kv_cache=false)
        kc = self.k_cache[row:row + 1]
        vc = self.v_cache[row:row + 1]
        kc[:, past_len:past_len + T] = k
        vc[:, past_len:past_len + T] = v
        kv_len = past_len + T
        # indexer keys
        ip = p + "attention.indexer."
        ik = _layer_norm(F.linear(x, w[ip + "wk.weight"]),
                         w[ip + "k_norm.weight"], w[ip + "k_norm.bias"], self.index_eps)
        if self.fp8_indexer:
            ik = _fp8_fake_quant(ik, self.ihd)
        self.idx_cache[row:row + 1, past_len:kv_len] = ik
        # attention
        if kv_len <= self.index_topk:
            ao = self._attn_dense(q, kc[:, :kv_len], vc[:, :kv_len], kv_len, past_len)
        else:
            sel = self._index_select(x, ik, row, past_len, kv_len)
            ao = self._attn_sparse(q, kc, vc, sel, past_len)
        return F.linear(ao.reshape(B, T, self.nq * self.hd), w[p + "attention.wo.weight"])

    def _index_select(self, x, ik, row, past_len, kv_len):
        w = self.weights
        p = "mtp_layers.0.attention.indexer."
        B, T, _ = x.shape
        qn = _layer_norm(x, w[p + "q_input_norm.weight"], w[p + "q_input_norm.bias"], self.index_eps)
        iq = F.linear(qn, w[p + "wq_b.weight"]).view(B, T, self.inh, self.ihd)
        iw = F.linear(x, w[p + "weights_proj.weight"])
        if self.fp8_indexer:
            iq = _fp8_fake_quant(iq, self.ihd)
        allk = self.idx_cache[row:row + 1, :kv_len]
        scores = torch.einsum("bthd,bsd->bths", iq.float(), allk.float())
        scores = (scores * iw.float().unsqueeze(-1)).sum(2) * self.weights_scale
        qpos = past_len + torch.arange(T, device=x.device)
        kpos = torch.arange(kv_len, device=x.device)
        scores = scores.masked_fill((kpos[None, None, :] > qpos[None, :, None]), float("-inf"))
        kk = min(self.index_topk, kv_len)
        return scores.topk(kk, dim=-1).indices

    def _attn_dense(self, q, kc, vc, kv_len, past_len):
        B, T, nq, hd = q.shape
        kf = kc[:B, :kv_len].float().repeat_interleave(self.nkg, dim=2)
        vf = vc[:B, :kv_len].float().repeat_interleave(self.nkg, dim=2)
        aw = torch.einsum("btqh,bsqh->btqs", q.float(), kf) * (hd ** -0.5)
        qpos = past_len + torch.arange(T, device=q.device)
        kpos = torch.arange(kv_len, device=q.device)
        aw = aw.masked_fill((kpos[None, None, :] > qpos[None, :, None]).unsqueeze(2), float("-inf"))
        aw = torch.softmax(aw, dim=-1)
        return torch.einsum("btqs,bsqh->btqh", aw, vf).to(q.dtype)

    def _attn_sparse(self, q, kc, vc, sel, past_len):
        B, T, nq, hd = q.shape
        S = sel.shape[-1]
        ao = torch.empty((B, T, nq, hd), dtype=q.dtype, device=q.device)
        qpos = past_len + torch.arange(T, device=q.device)
        sub = max(1, min(T, 268435456 // max(1, S * self.nkv * hd * 4 + nq * S * 4)))
        for s in range(0, T, sub):
            e = min(s + sub, T)
            t = e - s
            idx = sel[:, s:e]
            kg = torch.stack([kc[b].index_select(0, idx[b].reshape(-1)).view(t, S, self.nkv, hd) for b in range(B)])
            vg = torch.stack([vc[b].index_select(0, idx[b].reshape(-1)).view(t, S, self.nkv, hd) for b in range(B)])
            kf = kg.float().repeat_interleave(self.nkg, dim=3)
            vf = vg.float().repeat_interleave(self.nkg, dim=3)
            aw = torch.einsum("btqh,btsqh->btqs", q[:, s:e].float(), kf) * (hd ** -0.5)
            valid = idx <= qpos[s:e].view(1, t, 1)
            aw = aw.masked_fill(~valid.unsqueeze(2), float("-inf"))
            aw = torch.softmax(aw, dim=-1)
            ao[:, s:e] = torch.einsum("btqs,btsqh->btqh", aw, vf).to(q.dtype)
        return ao

    def _moe(self, ffn_in, shortcut):
        w = self.weights
        p = "mtp_layers.0."
        B, T, H = ffn_in.shape
        x = ffn_in.view(-1, H)
        sc = shortcut.view(-1, H)
        latent = F.linear(sc, w[p + "routed_expert_down_proj.weight"])
        logits = F.linear(x.float(), w[p + "gate.weight"].float())
        scores = torch.sigmoid(logits)
        keys = scores + w[p + "router_biases"]
        _, sel = torch.topk(keys, self.topk, dim=-1)
        rw = scores.gather(-1, sel)
        rw = (rw / rw.sum(-1, keepdim=True) * self.routed_scale).to(x.dtype)
        out = torch.zeros(x.shape[0], self.latent, dtype=x.dtype, device=x.device)
        mask = F.one_hot(sel, num_classes=self.num_experts).permute(2, 1, 0)
        w1 = w[p + "experts.w1"]
        w2 = w[p + "experts.w2"]
        for e in range(self.num_experts):
            idx, tx = torch.where(mask[e])
            if tx.shape[0] == 0:
                continue
            cur = latent[tx]
            h = _clamped_relu2(F.linear(cur, w1[e]), self.clamp)
            d = F.linear(h, w2[e])
            out.index_add_(0, tx, (d * rw[tx, idx, None]).to(out.dtype))
        routed = F.linear(_rms_norm(out, w[p + "routed_expert_norm.weight"], self.eps),
                          w[p + "routed_expert_up_proj.weight"])
        sh = _clamped_relu2(F.linear(x, w[p + "shared_experts.w1.weight"]), self.clamp)
        shared = F.linear(sh, w[p + "shared_experts.w2.weight"])
        return (routed + shared).view(B, T, H)

    def _layer(self, x, row, past_len):
        """Single-stream MTP decoder block. Returns (h_out, new_past_len)."""
        w = self.weights
        p = "mtp_layers.0."
        shortcut_in = x
        normed_attn = _rms_norm(x, w[p + "attention_norm.weight"], self.eps)
        attn_out = self._dsa(normed_attn, row, past_len)
        residual = x + attn_out
        normed_ffn = _rms_norm(residual, w[p + "ffn_norm.weight"], self.eps)
        routed_in = _rms_norm(shortcut_in, w[p + "shortcut_moe_pre_norm.weight"], self.eps)
        moe_out = self._moe(normed_ffn, routed_in)
        residual = residual + moe_out
        h_out = _rms_norm(residual, w["mtp_norm.weight"], self.eps)
        return h_out, past_len + x.shape[1]

    def _step(self, tok, h, row, past_len):
        """One draft step. tok (B,) long, h (B,H). Returns (logits, h_out, new_len)."""
        w = self.weights
        emb = F.embedding(tok, self._full_embed)
        ne = _rms_norm(emb, w["mtp_norm_e.weight"], self.eps)
        nh = _rms_norm(h, w["mtp_norm_h.weight"], self.eps)
        x = F.linear(torch.cat([ne, nh], dim=-1), w["mtp_linear.weight"]).unsqueeze(1)
        h_out, new_len = self._layer(x, row, past_len)
        h_out = h_out[:, 0]
        logits = F.linear(h_out.float(), self._full_head.float())
        return logits, h_out, new_len

    # ------------------------------------------------------------------ protocol

    def reset(self):
        self._row = 0
        self.kv_lens = [0] * self.max_batch
        self.k_cache.zero_()
        self.v_cache.zero_()
        self.idx_cache.zero_()
        self._draft_state = None

    def reset_row(self, row):
        self.kv_lens[row] = 0
        self.k_cache[row].zero_()
        self.v_cache[row].zero_()
        self.idx_cache[row].zero_()

    def gather_target(self, cache):
        return None

    def prefill(self, ids, target_states):
        """Build own KV over the prompt. ids (1,L), target_states (1,L,H) readout output."""
        self.reset()
        self.prefill_row(ids, target_states, 0)

    def prefill_row(self, ids, target_states, row):
        w = self.weights
        L = ids.shape[1]
        if L == 0:
            return
        h = self._target_hidden(target_states)
        emb = F.embedding(ids.to(self.device), self._full_embed)
        ne = _rms_norm(emb, w["mtp_norm_e.weight"], self.eps)
        nh = _rms_norm(h, w["mtp_norm_h.weight"], self.eps)
        x = F.linear(torch.cat([ne, nh], dim=-1), w["mtp_linear.weight"])
        # Process the prompt through the MTP layer to populate KV (no head needed).
        self._layer(x, row, self.kv_lens[row])
        self.kv_lens[row] += L

    def draft_window(self, base_tok, base_state, pos, num_tokens):
        """Greedy draft num_tokens from base_tok/base_state at frontier pos. Own KV
        advanced provisionally then rewound (verify/commit re-advances over accepted).
        Returns (drafts (num_tokens,), None)."""
        self._row = 0
        kv_save = self.kv_lens[0]
        tok = base_tok.view(1).to(self.device)
        h = self._target_hidden(base_state.view(1, 1, -1)).view(1, self.hidden_size)
        past = pos
        drafts = []
        for _ in range(num_tokens):
            logits, h, past = self._step(tok, h, 0, past)
            tok = logits.argmax(-1)
            drafts.append(tok.item())
        self.kv_lens[0] = kv_save
        return torch.tensor(drafts, device=self.device, dtype=torch.long), None

    def commit(self, ids, target_states, pos):
        """Advance own KV over committed ids (1,n) with target states (1,n,H)."""
        self.commit_batch(ids, target_states, [0])

    def commit_batch(self, ids, target_states, rows):
        w = self.weights
        n = ids.shape[1]
        if n == 0:
            return
        h = self._target_hidden(target_states)
        emb = F.embedding(ids.to(self.device), self._full_embed)
        ne = _rms_norm(emb, w["mtp_norm_e.weight"], self.eps)
        nh = _rms_norm(h, w["mtp_norm_h.weight"], self.eps)
        x = F.linear(torch.cat([ne, nh], dim=-1), w["mtp_linear.weight"])
        for r in rows:
            past = self.kv_lens[r]
            self._layer(x, r, past)
            self.kv_lens[r] = past + n

    def rewind(self, pos):
        self.kv_lens[0] = pos

    def rewind_row(self, row, pos):
        self.kv_lens[row] = pos

    def draft_window_batch(self, base_toks, base_states, pos_list, num_tokens, rows):
        """Per-row greedy draft. base_toks (B,), base_states (B,1,3H) pre-readout.
        Own KV advanced provisionally then rewound per row. Returns (B,num_tokens)."""
        B = len(rows)
        drafts = torch.zeros((B, num_tokens), dtype=torch.long, device=self.device)
        kv_save = [self.kv_lens[r] for r in rows]
        toks = base_toks.clone().to(self.device)
        hs = self._target_hidden(base_states.view(B, 1, -1)).view(B, self.hidden_size)
        pasts = list(pos_list)
        for _ in range(num_tokens):
            for bi, r in enumerate(rows):
                logits, hs[bi], pasts[bi] = self._step(toks[bi:bi + 1], hs[bi:bi + 1], r, pasts[bi])
                toks[bi] = logits.argmax(-1)[0]
                drafts[bi, _] = toks[bi]
        for bi, r in enumerate(rows):
            self.kv_lens[r] = kv_save[bi]
        return drafts

    def export_row(self, row):
        return {"kv_len": self.kv_lens[row],
                "k": self.k_cache[row, :self.kv_lens[row]].clone(),
                "v": self.v_cache[row, :self.kv_lens[row]].clone(),
                "idx": self.idx_cache[row, :self.kv_lens[row]].clone()}

    def import_row(self, row, state):
        n = state["kv_len"]
        self.kv_lens[row] = n
        self.k_cache[row, :n] = state["k"]
        self.v_cache[row, :n] = state["v"]
        self.idx_cache[row, :n] = state["idx"]
