from __future__ import annotations

"""
NemoChonk-Nano-95B-A7B-Preview (Mistral Large 5 "Nano") backbone.

Reference math transcribed from the Mistral vLLM fork
(/home/user/nemochonk-ref, vllm/models/mistral/mistral_large5/nvidia/):

  * Wide residual: 3 streams. read = RMSNorm(sum_s sigmoid(read_logit_s)*stream_s);
    write: stream_s = stream_s*(1 - max_forget*sigmoid(-retention_logit_s))
                      + update*2*sigmoid(write_logit_s).
  * GDP mixer (32 blocks): gated delta rule with num_householder=3 updates per
    token. Implemented as a per-token 3-step expansion of the fork's GDN scan
    (gdn.py): decay only on step 0, q only on the last step, k/v/beta tripled.
    conv4 causal+silu over q+k*3+v*3 channels; mamba2 silu output gate; per-channel
    grouped RMSNorm (o_norm). Reuses gdn.py scans + staging/rewind protocol.
  * DSA-MQA mixer (8 blocks): NoPE MQA (16 q / 1 kv, hd 256) + DSA indexer
    (4 heads hd128, LayerNorm q/k, fp8 ue8m0 fake-quant, top-2048 token selection).
    KV stored with fp8 ue8m0 per-128 fake-quant (model semantics) on top of the
    fork's KV storage precision (fp16/int8/q6/int4).
  * Latent MoE (28 blocks): sigmoid routing + router bias, top-10, renorm*routed_scale;
    shortcut read at block entry -> down_proj(3072->768) -> 512 experts
    (768->4096->768, clamped squared-ReLU) -> RMSNorm(768) -> up_proj(768->3072);
    shared clamped-relu² FFN (3072->4096->3072) on the FFN-normed read.
  * Dense FFN (4 blocks): clamped squared-ReLU 3072->12288->3072.

One ExLlamaV2NemoBlock per block (mixer + optional FFN + all wide-residual
connections) — self-contained per row, so measurement is exact (no cross-module
stash). MP rank-local TP: GDP shards value heads, DSA replicates KV (nkv=1) and
shards q heads, MoE shards each expert's intermediate dim (column w1 / row w2).
NO Triton. Graphs eager initially (data-dependent 512-expert routing + GDP dv64
torch scan); kernels/graphs are the perf follow-up.
"""

import math
import os
import torch
import torch.nn as nn
import torch.nn.functional as F

from exllamav2.module import ExLlamaV2Module
from exllamav2.linear import ExLlamaV2Linear
from exllamav2.rmsnorm import ExLlamaV2RMSNorm
from exllamav2.lora import ExLlamaV2Lora
from exllamav2.compat import safe_move_tensor
from exllamav2.ext import exllamav2_ext as ext_c, none_tensor
from exllamav2.gdn import (
    _recurrent_scan_raw, _chunk_scan, _l2norm, _stage_put,
)
from exllamav2.tensor_p import BROADCAST_RS, BROADCAST_ID, BROADCAST_GDN_K, BROADCAST_GDN_V, BROADCAST_MOE_ID, BROADCAST_DSA_Q
from exllamav2.cache import kvq_quant_new, kvq_dequant, kv_quant_pair

from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from exllamav2.model import ExLlamaV2


# --------------------------------------------------------------------- helpers

def _clamped_relu2(x: torch.Tensor, scale: float) -> torch.Tensor:
    """relu(scale*tanh(x/scale))²; tanh in fp32, rounded to x.dtype before relu²
    (the reference BF16 rounding point)."""
    c = (scale * torch.tanh(x.float() / scale)).to(x.dtype)
    return F.relu(c).square()


def _rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    var = xf.pow(2).mean(-1, keepdim=True)
    return (xf * torch.rsqrt(var + eps) * w.float()).to(x.dtype)


def _layer_norm(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor, eps: float) -> torch.Tensor:
    return F.layer_norm(x.float(), (x.shape[-1],), w.float(), b.float(), eps).to(x.dtype)


def _ue8m0_scale(amax: torch.Tensor) -> torch.Tensor:
    """round amax/448 UP to a power of two (reference fp8 block scale)."""
    x = (amax / 448.0).clamp_min(1e-30)
    return torch.exp2(torch.ceil(torch.log2(x)))


def _fp8_fake_quant(x: torch.Tensor, block: int) -> torch.Tensor:
    """Quantize to fp8-e4m3 with a per-`block` ue8m0 scale over the last dim, then
    dequantize back to x.dtype. Reproduces the reference fp8 numerics exactly
    (fp8 codes * pow2 scale are exact in fp32). block divides the last dim."""
    shp = x.shape
    xf = x.float().reshape(*shp[:-1], shp[-1] // block, block)
    amax = xf.abs().amax(dim=-1, keepdim=True)
    scale = _ue8m0_scale(amax)
    q = (xf / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float() * scale
    return q.reshape(shp).to(x.dtype)


# --------------------------------------------------------------------- GDP

class ExLlamaV2GDPAttention(ExLlamaV2Module):
    """Gated DeltaProduct mixer (Householder-3 expansion of the GDN scan)."""

    name = "GDP"

    def __init__(self, model, key, layer_idx, archparams=None):
        super().__init__(model, key, archparams)
        cfg = model.config
        self.layer_idx = layer_idx
        self.hidden_size = cfg.hidden_size
        self.nk = cfg.linear_num_key_heads
        self.nv = cfg.linear_num_value_heads
        self.dk = cfg.linear_key_head_dim
        self.dv = cfg.linear_value_head_dim
        self.hh = cfg.nemo_householder
        self.group = self.nv // self.nk
        self.conv_kernel = cfg.linear_conv_kernel_dim
        self.kd = self.nk * self.dk
        self.vd = self.nv * self.dv
        self.conv_dim = self.kd + self.kd * self.hh + self.vd * self.hh
        self.eps = cfg.norm_eps
        self.is_tp = False
        self.tp_v_a = 0
        self.tp_nv = self.nv

        k = key + ".attention"
        self.wq = ExLlamaV2Linear(model, k + ".wq", self.hidden_size, self.kd, False)
        self.wk = ExLlamaV2Linear(model, k + ".wk", self.hidden_size, self.kd * self.hh, False)
        self.wv = ExLlamaV2Linear(model, k + ".wv", self.hidden_size, self.vd * self.hh, False)
        self.wo_gate = ExLlamaV2Linear(model, k + ".wo_gate", self.hidden_size, self.vd, False)
        self.wo = ExLlamaV2Linear(model, k + ".wo", self.vd, self.hidden_size, False)
        # decay/beta logits stay fp16 (reference keeps them BF16; tiny + sensitive).
        self.w_decay = ExLlamaV2Linear(model, k + ".w_decay", self.hidden_size, self.nv, False, pad32=False)
        self.w_beta = ExLlamaV2Linear(model, k + ".w_beta", self.hidden_size, self.nv * self.hh, False, pad32=False)
        self.submodules = [self.wq, self.wk, self.wv, self.wo_gate, self.wo, self.w_decay, self.w_beta]

        self.conv1d_weight = None
        self.A_log = None
        self.dt_bias = None
        self.o_norm_w = None

    def numel(self):
        return sum(m.numel() for m in self.submodules) + \
            self.conv_dim * self.conv_kernel + 2 * self.nv + self.vd

    def weight_footprint(self):
        return sum(m.weight_footprint() for m in self.submodules) + \
            self.conv_dim * self.conv_kernel * 2 + self.nv * 8 + self.vd * 2

    def set_device_idx(self, idx):
        super().set_device_idx(idx)
        for m in self.submodules:
            m.set_device_idx(idx)

    def load(self, device_context=True):
        for m in self.submodules:
            m.load()
        k = self.key + ".attention"
        t = self.load_multi(k, ["q_conv1d.weight", "k_conv1d.weight", "v_conv1d.weight",
                                "decay.A_log", "decay.dt_bias", "o_norm.weight"])
        cw = torch.cat([t["q_conv1d.weight"], t["k_conv1d.weight"], t["v_conv1d.weight"]], dim=0)
        self.conv1d_weight = cw.view(self.conv_dim, 1, self.conv_kernel).half().to(self.device())
        self.A_log = t["decay.A_log"].float().to(self.device())
        self.dt_bias = t["decay.dt_bias"].float().to(self.device())
        self.o_norm_w = t["o_norm.weight"].half().to(self.device())

    def unload(self):
        for m in self.submodules:
            m.unload()
        self.conv1d_weight = self.A_log = self.dt_bias = self.o_norm_w = None

    def scratch_space_fixed(self):
        return 0

    def scratch_space(self):
        return self.model.config.max_input_len * self.vd * 2 + 128

    def scratch_space_tp(self):
        return [self.model.config.max_input_len * self.vd * 2 + 128] * self.model.tp_context.num_devices

    def _gates(self, decay_logits, beta_logits):
        g = -self.A_log.exp() * F.softplus(decay_logits.float() + self.dt_bias)
        beta = torch.sigmoid(beta_logits.float())
        return g, beta

    def _expand(self, qh, kh, vh, g, beta):
        """Token-indexed (B,T,...) -> step-indexed (B,T*hh,...). Decay on step 0,
        q on the last step; k/v/beta interleaved householder-major per token."""
        B, T = qh.shape[:2]
        hh = self.hh
        ks = kh.permute(0, 1, 3, 2, 4).reshape(B, T * hh, self.nk, self.dk)
        vs = vh.permute(0, 1, 3, 2, 4).reshape(B, T * hh, self.nv, self.dv)
        bs = beta.permute(0, 1, 3, 2).reshape(B, T * hh, self.nv)
        gs = torch.zeros((B, T * hh, self.nv), dtype=g.dtype, device=g.device)
        gs[:, 0::hh] = g
        qs = torch.zeros((B, T * hh, self.nk, self.dk), dtype=qh.dtype, device=qh.device)
        qs[:, hh - 1::hh] = qh
        return qs, ks, vs, gs, bs

    def _gated_norm(self, o, gate):
        # o, gate (B,T,nv,dv); per-channel o_norm weight (nv,dv).
        on = _rms_norm(o.float(), self.o_norm_w.view(self.nv, self.dv), self.eps)
        on = on * F.silu(gate.float())
        return on.to(o.dtype)

    def _scan(self, qh, kh, vh, g, beta, state, chunked, row_map=None):
        qs, ks, vs, gs, bs = self._expand(qh, kh, vh, g, beta)
        if chunked:
            qn, kn = _l2norm(qs.float()), _l2norm(ks.float())
            if row_map is not None:
                st = state.index_select(0, row_map)
                o = _chunk_scan(qn, kn, vs.float(), gs.float(), bs.float(), st)
                state.index_copy_(0, row_map, st)
            else:
                o = _chunk_scan(qn, kn, vs.float(), gs.float(), bs.float(), state)
        else:
            o = _recurrent_scan_raw(qs, ks, vs, gs, bs, state, row_map=row_map)
        return o[:, self.hh - 1::self.hh]

    def forward(self, hidden_states, cache=None, attn_params=None, past_len=None,
                intermediates=False, loras=None, **kwargs):
        if self.is_tp:
            return self.forward_tp_old(hidden_states, cache, attn_params, past_len,
                                       intermediates, loras, **kwargs)
        B, T, _ = hidden_states.shape
        x = hidden_states
        q = self.wq.forward(x, loras=loras)
        k = self.wk.forward(x, loras=loras)
        v = self.wv.forward(x, loras=loras)
        gate = self.wo_gate.forward(x, loras=loras)
        dl = self.w_decay.forward(x, loras=loras)
        bl = self.w_beta.forward(x, loras=loras)
        qkv = torch.cat([q, k, v], dim=-1)

        staging = False
        split_scan = False
        if cache is None:
            conv_out, _ = self._conv_prefill(qkv, None)
            state = torch.zeros((B, self.nv, self.dk, self.dv), dtype=torch.float32, device=x.device)
        else:
            if past_len is None:
                past_len = cache.current_seq_len
            conv = cache.gdn_conv_states[self.layer_idx]
            ssm = cache.gdn_ssm_states[self.layer_idx]
            bconv = cache.gdn_conv_backup[self.layer_idx]
            bssm = cache.gdn_ssm_backup[self.layer_idx]
            staging = getattr(cache, "gdn_staging", False) and T > 1
            if staging:
                stage = cache.gdn_stage.setdefault(self.layer_idx, {})
                _stage_put(stage, "base_conv", conv)
                _stage_put(stage, "base_ssm", ssm)
                xh = torch.cat([conv, qkv.transpose(1, 2)], dim=-1)
                _stage_put(stage, "hist", xh)
                C, K = self.conv_dim, self.conv_kernel
                conv_out = F.conv1d(xh, self.conv1d_weight.view(C, 1, K), groups=C).transpose(1, 2)
                conv.copy_(xh[..., -(K - 1):])
                cache.gdn_stage_start = past_len
                cache.gdn_stage_len = T
            elif T == 1:
                bconv.copy_(conv)
                bssm.copy_(ssm)
                cache.gdn_backup_pos[self.layer_idx] = past_len
                conv_out = self._conv_decode(qkv, conv)
            else:
                conv_out, new_conv = self._conv_prefill(qkv[:, :-1], conv)
                bconv.copy_(new_conv)
                bssm.copy_(ssm)
                cache.gdn_backup_pos[self.layer_idx] = past_len + T - 1
                last, new_conv = self._conv_prefill(qkv[:, -1:], new_conv)
                conv_out = torch.cat([conv_out, last], dim=1)
                conv.copy_(new_conv)
                split_scan = True
            state = ssm

        conv_out = F.silu(conv_out)
        qc, kc, vc = conv_out.split([self.kd, self.kd * self.hh, self.vd * self.hh], dim=-1)
        qh = qc.view(B, T, self.nk, self.dk)
        kh = kc.view(B, T, self.nk, self.hh, self.dk)
        vh = vc.view(B, T, self.nv, self.hh, self.dv)
        g, beta = self._gates(dl, bl)
        beta = beta.view(B, T, self.nv, self.hh)
        if staging:
            _stage_put(stage, "qkv", conv_out.detach())
            _stage_put(stage, "beta", beta.detach())
            _stage_put(stage, "g", g.detach())
        if split_scan:
            o = self._scan(qh[:, :-1], kh[:, :-1], vh[:, :-1], g[:, :-1], beta[:, :-1], state, True)
            bssm.copy_(state)
            o_last = self._scan(qh[:, -1:], kh[:, -1:], vh[:, -1:], g[:, -1:], beta[:, -1:], state, False)
            o = torch.cat([o, o_last], dim=1)
        else:
            o = self._scan(qh, kh, vh, g, beta, state, cache is None or T > 1)
        pre_out = self._gated_norm(o.view(B, T, self.nv, self.dv), gate.view(B, T, self.nv, self.dv))
        pre_out = pre_out.view(B, T, self.vd).to(x.dtype)
        out = self.wo.forward(pre_out, loras=loras)
        if intermediates:
            return {"hidden_states": out, "post_norm": x, "pre_out": pre_out}
        return out

    def _conv_prefill(self, qkv, conv_state):
        B, T, C = qkv.shape
        K = self.conv_kernel
        x = qkv.transpose(1, 2)
        if conv_state is not None:
            x = torch.cat([conv_state, x], dim=-1)
        else:
            x = F.pad(x, (K - 1, 0))
        out = F.conv1d(x, self.conv1d_weight.view(C, 1, K), groups=C).transpose(1, 2)
        return out, x[..., -(K - 1):].contiguous()

    def _conv_decode(self, qkv, conv_state):
        B, _, C = qkv.shape
        K = self.conv_kernel
        x = torch.cat([conv_state, qkv.transpose(1, 2)], dim=-1)
        out = F.conv1d(x, self.conv1d_weight.view(C, 1, K), groups=C).transpose(1, 2)
        conv_state.copy_(x[..., -(K - 1):])
        return out

    # ---- staging/rewind (mirror gdn.py protocol; model.gdn_rewind_to dispatches)

    @torch.inference_mode()
    def rewind_state(self, cache, pos):
        stage = cache.gdn_stage.get(self.layer_idx)
        if stage is None:
            return
        n = pos - cache.gdn_stage_start
        K = self.conv_kernel
        hist = stage["hist"]
        win = hist.shape[-1] - (K - 1)
        if n < 0 or n > win:
            return
        conv = cache.gdn_conv_states[self.layer_idx]
        ssm = cache.gdn_ssm_states[self.layer_idx]
        conv.copy_(hist[:, :, n:n + K - 1])
        ssm.copy_(stage["base_ssm"])
        if n > 0:
            self._replay(stage, 0, n, ssm)
        cache.gdn_backup_pos[self.layer_idx] = -1

    @torch.inference_mode()
    def rewind_state_row(self, cache, pos, slot, stage_start):
        stage = cache.gdn_stage.get(self.layer_idx)
        if stage is None:
            return
        rmap = stage.get("row_map")
        if rmap is not None:
            if slot not in rmap:
                return
            bi = rmap.index(slot)
        else:
            if slot != 0:
                return
            bi = 0
        if pos <= 0:
            return
        ss = stage_start[bi] if isinstance(stage_start, (list, tuple)) else stage_start
        n = pos - ss
        K = self.conv_kernel
        hist = stage["hist"]
        win = hist.shape[-1] - (K - 1)
        if n < 0 or n > win:
            return
        conv = cache.gdn_conv_states[self.layer_idx]
        ssm = cache.gdn_ssm_states[self.layer_idx]
        conv[slot:slot + 1].copy_(hist[bi:bi + 1, :, n:n + K - 1])
        ssm[slot:slot + 1].copy_(stage["base_ssm"][bi:bi + 1])
        if n > 0:
            self._replay(stage, bi, n, ssm[slot:slot + 1])
        cache.gdn_backup_pos[self.layer_idx] = -1

    def _replay(self, stage, bi, n, ssm):
        co = stage["qkv"][bi:bi + 1, :n]
        B = 1
        qc, kc, vc = co.split([self.kd, self.kd * self.hh, self.vd * self.hh], dim=-1)
        qh = qc.view(B, n, self.nk, self.dk)
        kh = kc.view(B, n, self.nk, self.hh, self.dk)
        vh = vc.view(B, n, self.nv, self.hh, self.dv)
        beta = stage["beta"][bi:bi + 1, :n]
        g = stage["g"][bi:bi + 1, :n]
        self._scan(qh, kh, vh, g, beta, ssm, False)

    # ---- MP rank-local TP (value-head shard; nk==nv so q/k shard identically)

    def tp_load_rank(self, rank):
        # Rank-local MP: column-parallel projections load this rank's value-head
        # shard (nk==nv); wo is row-parallel. After tp_load_rank each linear behaves
        # as a local single-device layer (.forward = local GEMM).
        self.is_tp = True
        ctx = self.model.tp_context
        # Head-index split (GDN_V spans nv value heads), NOT BROADCAST_ID — that
        # spans intermediate_size in feature units and would index the conv shard
        # far out of bounds. nk==nv here so the key- and value-head ranges coincide.
        for d, a, b in ctx.get_split(BROADCAST_GDN_V):
            if d == rank:
                self.tp_v_a, self.tp_v_b = a, b
        self.tp_nv = self.tp_v_b - self.tp_v_a
        # Column-parallel projections shard by heads; k/v carry the Householder-hh
        # expansion, so their per-head dim is dk*hh / dv*hh (mirrors gdn.py).
        self.wq.tp_load_rank(rank, BROADCAST_GDN_K, dim=self.dk)
        self.wk.tp_load_rank(rank, BROADCAST_GDN_K, dim=self.dk * self.hh)
        self.wv.tp_load_rank(rank, BROADCAST_GDN_V, dim=self.dv * self.hh)
        self.wo_gate.tp_load_rank(rank, BROADCAST_GDN_V, dim=self.dv)
        self.wo.tp_load_rank_row(rank, BROADCAST_GDN_V, BROADCAST_RS, dim=self.dv)
        # decay/beta logits stay replicated full-width; forward_tp slices them by
        # tp_v_a:tp_v_b (and *hh for beta).
        self.w_decay.load()
        self.w_beta.load()
        k = self.key + ".attention"
        t = self.load_multi(k, ["q_conv1d.weight", "k_conv1d.weight", "v_conv1d.weight",
                                "decay.A_log", "decay.dt_bias", "o_norm.weight"])
        cw = torch.cat([t["q_conv1d.weight"], t["k_conv1d.weight"], t["v_conv1d.weight"]], dim=0)
        cw = cw.view(self.conv_dim, self.conv_kernel)
        a, b = self.tp_v_a, self.tp_v_b
        nk_l = self.tp_nv // self.group
        q_lo, q_hi = a * self.dk, b * self.dk
        k_lo, k_hi = self.kd + a * self.dk * self.hh, self.kd + b * self.dk * self.hh
        v_lo, v_hi = self.kd + self.kd * self.hh + a * self.dv * self.hh, \
            self.kd + self.kd * self.hh + b * self.dv * self.hh
        cidx = torch.cat([torch.arange(q_lo, q_hi), torch.arange(k_lo, k_hi), torch.arange(v_lo, v_hi)])
        self.conv1d_weight = cw[cidx].view(-1, 1, self.conv_kernel).half().to(self.device())
        self.A_log = t["decay.A_log"][a:b].float().to(self.device())
        self.dt_bias = t["decay.dt_bias"][a:b].float().to(self.device())
        self.o_norm_w = t["o_norm.weight"].view(self.nv, self.dv)[a:b].reshape(-1).half().to(self.device())
        self.conv_dim_local = len(cidx)
        self.kd_local = nk_l * self.dk
        self.vd_local = self.tp_nv * self.dv

    def forward_tp_old(self, hidden_states, cache=None, attn_params=None, past_len=None,
                       intermediates=False, loras=None, **kwargs):
        ctx = self.model.tp_context
        assert ctx.rank is not None, "NemoChonk GDP TP: rank-local MP only (single-process TP follow-up)"
        B, T, _ = hidden_states.shape
        x = hidden_states
        nv_l, nk_l = self.tp_nv, self.tp_nv // self.group
        kd_l, vd_l = self.kd_local, self.vd_local
        q = self.wq.forward(x, loras=loras)
        k = self.wk.forward(x, loras=loras)
        v = self.wv.forward(x, loras=loras)
        gate = self.wo_gate.forward(x, loras=loras)
        dl = self.w_decay.forward(x, loras=loras)
        bl = self.w_beta.forward(x, loras=loras)
        qkv = torch.cat([q, k, v], dim=-1).view(B, T, -1)
        staging = False
        if cache is None:
            conv_state = None
            ssm = torch.zeros((B, nv_l, self.dk, self.dv), dtype=torch.float32, device=x.device)
        else:
            conv_state = cache.gdn_conv_states[self.layer_idx]
            ssm = cache.gdn_ssm_states[self.layer_idx]
            pl = past_len if past_len is not None else cache.current_seq_len
            staging = getattr(cache, "gdn_staging", False) and T > 1
            if staging:
                stage = cache.gdn_stage.setdefault(self.layer_idx, {})
                _stage_put(stage, "base_conv", conv_state, cache.batch_size)
                _stage_put(stage, "base_ssm", ssm, cache.batch_size)
            elif pl == 0:
                conv_state.zero_()
                ssm.zero_()
        C = self.conv_dim_local
        K = self.conv_kernel
        xx = qkv.transpose(1, 2)
        if conv_state is not None:
            if staging:
                xh = torch.cat([conv_state, xx], dim=-1)
                _stage_put(stage, "hist", xh, cache.batch_size)
                xx = xh
            else:
                xx = torch.cat([conv_state, xx], dim=-1)
        else:
            xx = F.pad(xx, (K - 1, 0))
        conv_out = F.conv1d(xx, self.conv1d_weight.view(C, 1, K), groups=C).transpose(1, 2)
        if conv_state is not None:
            conv_state.copy_(xx[..., -(K - 1):])
            if staging:
                cache.gdn_stage_start = pl
                cache.gdn_stage_len = T
        conv_out = F.silu(conv_out)
        qc, kc, vc = conv_out.split([kd_l, kd_l * self.hh, vd_l * self.hh], dim=-1)
        qh = qc.view(B, T, nk_l, self.dk)
        kh = kc.view(B, T, nk_l, self.hh, self.dk)
        vh = vc.view(B, T, nv_l, self.hh, self.dv)
        g = -self.A_log.exp() * F.softplus(dl[..., self.tp_v_a:self.tp_v_b].float() + self.dt_bias)
        beta = torch.sigmoid(bl[..., self.tp_v_a * self.hh:self.tp_v_b * self.hh].float()).view(B, T, nv_l, self.hh)
        if staging:
            _stage_put(stage, "qkv", conv_out.detach(), cache.batch_size)
            _stage_put(stage, "beta", beta.detach(), cache.batch_size)
            _stage_put(stage, "g", g.detach(), cache.batch_size)
        o = self._scan_local(qh, kh, vh, g, beta, ssm, nk_l, nv_l, cache is None or T > 1)
        on = _rms_norm(o.float(), self.o_norm_w.view(nv_l, self.dv), self.eps)
        on = (on * F.silu(gate.view(B, T, nv_l, self.dv).float())).to(x.dtype).view(B, T, vd_l)
        partial = self.wo.forward(on, loras=loras)
        out = ctx.all_reduce_hidden(partial, "gdp")
        if intermediates:
            return {"hidden_states": out, "post_norm": x, "pre_out": on}
        return out

    def _scan_local(self, qh, kh, vh, g, beta, state, nk_l, nv_l, chunked):
        B, T = qh.shape[:2]
        hh = self.hh
        ks = kh.permute(0, 1, 3, 2, 4).reshape(B, T * hh, nk_l, self.dk)
        vs = vh.permute(0, 1, 3, 2, 4).reshape(B, T * hh, nv_l, self.dv)
        bs = beta.permute(0, 1, 3, 2).reshape(B, T * hh, nv_l)
        gs = torch.zeros((B, T * hh, nv_l), dtype=g.dtype, device=g.device)
        gs[:, 0::hh] = g
        qs = torch.zeros((B, T * hh, nk_l, self.dk), dtype=qh.dtype, device=qh.device)
        qs[:, hh - 1::hh] = qh
        if chunked:
            o = _chunk_scan(_l2norm(qs.float()), _l2norm(ks.float()),
                            vs.float(), gs.float(), bs.float(), state)
        else:
            o = _recurrent_scan_raw(qs, ks, vs, gs, bs, state)
        return o[:, hh - 1::hh]


# --------------------------------------------------------------------- DSA

class ExLlamaV2DSAAttention(ExLlamaV2Module):
    """NoPE sparse MQA + DSA indexer (top-2048 token selection)."""

    name = "DSA"

    def __init__(self, model, key, layer_idx, archparams=None):
        super().__init__(model, key, archparams)
        cfg = model.config
        self.layer_idx = layer_idx
        self.hidden_size = cfg.hidden_size
        self.nq = cfg.num_attention_heads
        self.nkv = cfg.num_key_value_heads
        self.hd = cfg.head_dim
        self.scaling = self.hd ** -0.5
        self.topk = cfg.nemo_index_topk
        self.inh = cfg.nemo_index_heads
        self.ihd = cfg.nemo_index_head_dim
        self.index_eps = cfg.nemo_index_norm_eps
        self.fp8_kv = cfg.nemo_fp8_kv
        self.fp8_indexer = cfg.nemo_fp8_indexer
        self.weights_scale = (self.ihd ** -0.5) * (self.inh ** -0.5)
        self.is_tp = False
        self.tp_q_a = 0
        self.tp_nq = self.nq

        k = key + ".attention"
        self.wq = ExLlamaV2Linear(model, k + ".wq", self.hidden_size, self.nq * self.hd, False)
        self.wk = ExLlamaV2Linear(model, k + ".wk", self.hidden_size, self.nkv * self.hd, False)
        self.wv = ExLlamaV2Linear(model, k + ".wv", self.hidden_size, self.nkv * self.hd, False)
        self.wo = ExLlamaV2Linear(model, k + ".wo", self.nq * self.hd, self.hidden_size, False)
        self.submodules = [self.wq, self.wk, self.wv, self.wo]
        # Indexer weights stay fp16 (small; reference keeps them high precision).
        self.index_w = {}

    def numel(self):
        return sum(m.numel() for m in self.submodules) + \
            self.inh * self.ihd * self.hidden_size + self.ihd * self.hidden_size + \
            self.inh * self.hidden_size + 2 * self.ihd + 2 * self.hidden_size

    def weight_footprint(self):
        return sum(m.weight_footprint() for m in self.submodules) + self.numel() * 2

    def set_device_idx(self, idx):
        super().set_device_idx(idx)
        for m in self.submodules:
            m.set_device_idx(idx)

    def load(self, device_context=True):
        for m in self.submodules:
            m.load()
        k = self.key + ".attention.indexer"
        t = self.load_multi(k, ["wq_b.weight", "wk.weight", "weights_proj.weight",
                                "k_norm.weight", "k_norm.bias",
                                "q_input_norm.weight", "q_input_norm.bias"])
        self.index_w = {kk: vv.half().to(self.device()) for kk, vv in t.items()}

    def unload(self):
        for m in self.submodules:
            m.unload()
        self.index_w = {}

    def scratch_space_fixed(self):
        return 0

    def scratch_space(self):
        return self.model.config.max_input_len * self.nq * self.hd * 2 + 128

    def scratch_space_tp(self):
        return [self.model.config.max_input_len * self.nq * self.hd * 2 + 128] * self.model.tp_context.num_devices

    def _indexer_select(self, x, ik, past_len):
        """ik (B,T,ihd) already normed+fp8. Returns sel_idx (B,T,S)."""
        B, T, _ = x.shape
        w = self.index_w
        qn = _layer_norm(x, w["q_input_norm.weight"], w["q_input_norm.bias"], self.index_eps)
        iq = F.linear(qn, w["wq_b.weight"]).view(B, T, self.inh, self.ihd)
        iw = F.linear(x, w["weights_proj.weight"])  # (B,T,inh)
        if self.fp8_indexer:
            iq = _fp8_fake_quant(iq, self.ihd)
        kv_len = past_len + T
        cache = self._cache
        allk = cache.idx_k_states[self.layer_idx][:B, :kv_len]  # (B,S,ihd)
        scores = torch.einsum("bthd,bsd->bths", iq.float(), allk.float())
        scores = (scores * iw.float().unsqueeze(-1)).sum(dim=2) * self.weights_scale
        qpos = past_len + torch.arange(T, device=x.device)
        kpos = torch.arange(kv_len, device=x.device)
        scores = scores.masked_fill((kpos[None, :] > qpos[:, None]).unsqueeze(0), float("-inf"))
        kk = min(self.topk, kv_len)
        sel = scores.topk(kk, dim=-1).indices  # (B,T,kk)
        return sel

    def _attend(self, q, kcache, vcache, sel, past_len):
        """q (B,T,nq,hd); sel (B,T,S) token indices; gather + causal sparse attn."""
        B, T, nq, hd = q.shape
        S = sel.shape[-1]
        nkv = self.nkv
        g = nq // nkv
        ao = torch.empty((B, T, nq, hd), dtype=q.dtype, device=q.device)
        # chunk over T to bound the (T,S,nkv,hd) gather
        sub = max(1, min(T, 268435456 // max(1, S * nkv * hd * 4 + nq * S * 4)))
        qpos = past_len + torch.arange(T, device=q.device)
        for s in range(0, T, sub):
            e = min(s + sub, T)
            t = e - s
            idx = sel[:, s:e]  # (B,t,S)
            kg = torch.stack([kcache[b].index_select(0, idx[b].reshape(-1)).view(t, S, nkv, hd) for b in range(B)])
            vg = torch.stack([vcache[b].index_select(0, idx[b].reshape(-1)).view(t, S, nkv, hd) for b in range(B)])
            qf = q[:, s:e].float()
            kf = kg.float().repeat_interleave(g, dim=3)
            vf = vg.float().repeat_interleave(g, dim=3)
            aw = torch.einsum("btqh,btsqh->btqs", qf, kf) * self.scaling  # (B,t,nq,S)
            valid = idx <= qpos[s:e].view(1, t, 1)  # (B,t,S)
            aw = aw.masked_fill(~valid.unsqueeze(2), float("-inf"))
            aw = torch.softmax(aw, dim=-1)
            ao[:, s:e] = torch.einsum("btqs,btsqh->btqh", aw, vf).to(q.dtype)
        return ao

    def _attend_dense(self, q, kcache, vcache, kv_len, past_len):
        B, T, nq, hd = q.shape
        nkv = self.nkv
        g = nq // nkv
        kf = kcache[:B, :kv_len].float().repeat_interleave(g, dim=2)  # (B,S,nq,hd)
        vf = vcache[:B, :kv_len].float().repeat_interleave(g, dim=2)
        qf = q.float()
        aw = torch.einsum("btqh,bsqh->btqs", qf, kf) * self.scaling  # (B,T,nq,S)
        qpos = past_len + torch.arange(T, device=q.device)
        kpos = torch.arange(kv_len, device=q.device)
        causal = (kpos[None, None, :] > qpos[None, :, None]).unsqueeze(2)  # (1,T,1,S)
        aw = aw.masked_fill(causal, float("-inf"))
        aw = torch.softmax(aw, dim=-1)
        return torch.einsum("btqs,bsqh->btqh", aw, vf).to(q.dtype)

    def forward(self, hidden_states, cache=None, attn_params=None, past_len=None,
                intermediates=False, loras=None, **kwargs):
        if self.is_tp:
            return self.forward_tp_old(hidden_states, cache, attn_params, past_len,
                                       intermediates, loras, **kwargs)
        B, T, _ = hidden_states.shape
        x = hidden_states
        self._cache = cache
        q = self.wq.forward(x, loras=loras).view(B, T, self.nq, self.hd)
        k = self.wk.forward(x, loras=loras).view(B, T, self.nkv, self.hd)
        v = self.wv.forward(x, loras=loras).view(B, T, self.nkv, self.hd)
        if self.fp8_kv:
            k = _fp8_fake_quant(k, 128)
            v = _fp8_fake_quant(v, 128)
        if past_len is None:
            past_len = 0 if cache is None else cache.current_seq_len
        if cache is not None:
            self._write_kv(cache, k, v, past_len, B, T)
            kv_len = past_len + T
            kcache, vcache = self._read_kv(cache, kv_len)
            ik = self._indexer_keys(x)
            cache.idx_k_states[self.layer_idx][:B, past_len:kv_len] = ik
        else:
            kv_len = T
            kcache, vcache = k, v
            ik = self._indexer_keys(x)
            self._idx_tmp = ik
        if cache is None:
            # stateless measurement: build a temporary indexer cache
            class _C: pass
            cc = _C()
            cc.idx_k_states = [None] * (self.layer_idx + 1)
            cc.idx_k_states[self.layer_idx] = ik
            self._cache = cc
            sel = self._indexer_select(x, ik, 0) if kv_len > self.topk else None
            ao = self._attend_dense(q, kcache, vcache, kv_len, 0) if sel is None \
                else self._attend(q, kcache, vcache, sel, 0)
        else:
            if kv_len <= self.topk:
                ao = self._attend_dense(q, kcache, vcache, kv_len, past_len)
            else:
                sel = self._indexer_select(x, ik, past_len)
                ao = self._attend(q, kcache, vcache, sel, past_len)
        attn_output = ao.reshape(B, T, self.nq * self.hd)
        out = self.wo.forward(attn_output, loras=loras)
        if intermediates:
            return {"hidden_states": out, "post_norm": x, "attn_output": attn_output}
        return out

    def _indexer_keys(self, x):
        w = self.index_w
        ik = F.linear(x, w["wk.weight"])
        ik = _layer_norm(ik, w["k_norm.weight"], w["k_norm.bias"], self.index_eps)
        if self.fp8_indexer:
            ik = _fp8_fake_quant(ik, self.ihd)
        return ik

    def _write_kv(self, cache, k, v, past_len, B, T):
        # fp16 storage path (quantized storage handled separately). Direct slice
        # copy == kv_write numerics; graph-safe device-pos write is a perf follow-up.
        ks = cache.key_states[self.layer_idx]
        vs = cache.value_states[self.layer_idx]
        if ks is not None:
            ks[:B, past_len:past_len + T] = k
            vs[:B, past_len:past_len + T] = v
        else:
            self._write_kv_quant(cache, k, v, past_len, B, T)

    def _write_kv_quant(self, cache, k, v, past_len, B, T):
        kq, vq, ks, vs = cache.kv_i8[self.layer_idx]
        pos = torch.full((B,), past_len, dtype=torch.int32, device=k.device)
        kvq_quant_new(k, v, kq, vq, ks, vs, pos, B, T, self.nkv, self.hd)

    def _read_kv(self, cache, kv_len):
        ks = cache.key_states[self.layer_idx]
        vs = cache.value_states[self.layer_idx]
        if ks is not None:
            return ks, vs
        kq, vq, ksc, vsc = cache.kv_i8[self.layer_idx]
        kd = torch.empty((cache.batch_size, kv_len, self.nkv, self.hd), dtype=torch.half, device=self.device())
        vd = torch.empty_like(kd)
        kvq_dequant(kq, vq, ksc, vsc, kd, vd, 0, kv_len, self.nkv, self.hd)
        return kd, vd

    def _gather_rows(self, buf, sel, B, S):
        """buf (B, depth, ...) -> (B, 1, S, ...) gathered at sel (B, 1, S). Fixed
        shape, device indices -> CUDA-graph safe."""
        flat = buf.reshape(B, buf.shape[1], -1)
        idx = sel.view(B, S, 1).expand(B, S, flat.shape[-1])
        g = flat.gather(1, idx)
        return g.view(B, 1, S, *buf.shape[2:])

    def _decode_fixed(self, q, k, v, x, cache, past_len, B):
        """Fixed-shape T==1 decode (eager AND graph): device-pos KV/indexer writes,
        full-depth indexer scores with a device causal mask, constant-S top-k gather
        attention. No shape or branch depends on kv_len, so one captured graph replays
        at any position. Math mirrors the eager dense/sparse paths (the dense regime
        falls out of the same top-k: invalid positions score -inf and are masked after
        the gather). Per-row device pos also fixes the B>1 causal mask (the eager
        _attend mask used a single host past_len for all rows)."""
        ctx = self.model.tp_context
        if not ctx.graph_mode and B == 1:
            ctx.set_pos(past_len)
        pos = ctx.pos_tp.get(self.device_idx, ctx.pos)
        pos64 = pos.to(torch.long)
        li = self.layer_idx
        S = min(self.topk, cache.idx_k_states[li].shape[1])

        # KV write at device pos
        ks = cache.key_states[li]
        if ks is not None:
            hd2 = self.nkv * self.hd
            widx = pos64.view(B, 1, 1).expand(B, 1, hd2)
            ks[:B].view(B, -1, hd2).scatter_(1, widx, k.view(B, 1, hd2))
            cache.value_states[li][:B].view(B, -1, hd2).scatter_(1, widx, v.view(B, 1, hd2))
        else:
            kq, vq, ksc, vsc = cache.kv_i8[li]
            kvq_quant_new(k, v, kq, vq, ksc, vsc, pos, B, 1, self.nkv, self.hd)

        # Indexer keys write + full-depth scores with device causal mask
        ik = self._indexer_keys(x)
        ihd = ik.shape[-1]
        cache.idx_k_states[li][:B].scatter_(1, pos64.view(B, 1, 1).expand(B, 1, ihd), ik)
        w = self.index_w
        qn = _layer_norm(x, w["q_input_norm.weight"], w["q_input_norm.bias"], self.index_eps)
        iq = F.linear(qn, w["wq_b.weight"]).view(B, 1, self.inh, self.ihd)
        iw = F.linear(x, w["weights_proj.weight"])
        if self.fp8_indexer:
            iq = _fp8_fake_quant(iq, self.ihd)
        allk = cache.idx_k_states[li][:B]
        scores = torch.einsum("bthd,bsd->bths", iq.float(), allk.float())
        scores = (scores * iw.float().unsqueeze(-1)).sum(dim=2) * self.weights_scale
        kpos = torch.arange(allk.shape[1], device=x.device)
        scores = scores.masked_fill(kpos[None, None, :] > pos64.view(B, 1, 1), float("-inf"))
        sel = scores.topk(S, dim=-1).indices  # (B, 1, S)

        # Gather KV at the selected positions (fixed S), dequant if int8 primary
        if ks is not None:
            kg = self._gather_rows(ks[:B], sel, B, S)
            vg = self._gather_rows(cache.value_states[li][:B], sel, B, S)
        else:
            kqg = self._gather_rows(kq[:B], sel, B, S)
            vqg = self._gather_rows(vq[:B], sel, B, S)
            ksg = self._gather_rows(ksc[:B], sel, B, S) if ksc is not None else None
            vsg = self._gather_rows(vsc[:B], sel, B, S) if vsc is not None else None
            kg = torch.empty((B, 1, S, self.nkv, self.hd), dtype=torch.half, device=x.device)
            vg = torch.empty_like(kg)
            kvq_dequant(kqg.view(B, S, self.nkv, self.hd), vqg.view(B, S, self.nkv, self.hd),
                        ksg.view(B, S, *ksg.shape[3:]) if ksg is not None else None,
                        vsg.view(B, S, *vsg.shape[3:]) if vsg is not None else None,
                        kg.view(B, S, self.nkv, self.hd), vg.view(B, S, self.nkv, self.hd),
                        0, S, self.nkv, self.hd)

        # Attention over the gathered window; per-row device-pos validity mask
        g = self.tp_nq // self.nkv
        kf = kg.float().repeat_interleave(g, dim=3)
        vf = vg.float().repeat_interleave(g, dim=3)
        aw = torch.einsum("btqh,btsqh->btqs", q.float(), kf) * self.scaling
        valid = sel <= pos64.view(B, 1, 1)
        aw = aw.masked_fill(~valid.unsqueeze(2), float("-inf"))
        aw = torch.softmax(aw, dim=-1)
        return torch.einsum("btqs,btsqh->btqh", aw, vf).to(q.dtype)

    # ---- MP rank-local TP: KV replicated (nkv=1), q heads sharded.

    def tp_load_rank(self, rank):
        # q heads column-sharded; KV replicated FULL on every rank (nkv=1 < world);
        # wo row-parallel; indexer replicated full.
        self.is_tp = True
        ctx = self.model.tp_context
        # q heads shard over BROADCAST_DSA_Q (head units over nq), NOT BROADCAST_ID
        # (feature units over the dense intermediate) — tp_load_rank scales the split
        # by dim, so BROADCAST_ID double-scaled and sliced wq far out of bounds,
        # corrupting the CUDA context (surfaced as the next argsort invalid argument).
        for d, a, b in ctx.get_split(BROADCAST_DSA_Q):
            if d == rank:
                self.tp_q_a, self.tp_q_b = a, b
        self.tp_nq = self.tp_q_b - self.tp_q_a
        self.wq.tp_load_rank(rank, BROADCAST_DSA_Q, dim=self.hd)
        self.wk.load()
        self.wv.load()
        self.wo.tp_load_rank_row(rank, BROADCAST_DSA_Q, BROADCAST_RS, dim=self.hd)
        k = self.key + ".attention.indexer"
        t = self.load_multi(k, ["wq_b.weight", "wk.weight", "weights_proj.weight",
                                "k_norm.weight", "k_norm.bias",
                                "q_input_norm.weight", "q_input_norm.bias"])
        self.index_w = {kk: vv.half().to(self.device()) for kk, vv in t.items()}

    def forward_tp_old(self, hidden_states, cache=None, attn_params=None, past_len=None,
                       intermediates=False, loras=None, **kwargs):
        ctx = self.model.tp_context
        assert ctx.rank is not None, "NemoChonk DSA TP: rank-local MP only"
        B, T, _ = hidden_states.shape
        x = hidden_states
        self._cache = cache
        nq_l = self.tp_nq
        q = self.wq.forward(x, loras=loras).view(B, T, nq_l, self.hd)
        k = self.wk.forward(x, loras=loras).view(B, T, self.nkv, self.hd)
        v = self.wv.forward(x, loras=loras).view(B, T, self.nkv, self.hd)
        if self.fp8_kv:
            k = _fp8_fake_quant(k, 128)
            v = _fp8_fake_quant(v, 128)
        if past_len is None:
            past_len = 0 if cache is None else cache.current_seq_len
        if cache is not None and T == 1:
            ao = self._decode_fixed(q, k, v, x, cache, past_len, B)
        elif cache is not None:
            self._write_kv(cache, k, v, past_len, B, T)
            kv_len = past_len + T
            kcache, vcache = self._read_kv(cache, kv_len)
            ik = self._indexer_keys(x)
            cache.idx_k_states[self.layer_idx][:B, past_len:kv_len] = ik
            if kv_len <= self.topk:
                ao = self._attend_dense(q, kcache, vcache, kv_len, past_len)
            else:
                sel = self._indexer_select(x, ik, past_len)
                ao = self._attend(q, kcache, vcache, sel, past_len)
        else:
            ik = self._indexer_keys(x)
            class _C: pass
            cc = _C(); cc.idx_k_states = [None] * (self.layer_idx + 1)
            cc.idx_k_states[self.layer_idx] = ik
            self._cache = cc
            ao = self._attend_dense(q, k, v, T, 0)
        attn_output = ao.reshape(B, T, nq_l * self.hd)
        partial = self.wo.forward(attn_output, loras=loras)
        out = ctx.all_reduce_hidden(partial, "dsa")
        if intermediates:
            return {"hidden_states": out, "post_norm": x, "attn_output": attn_output}
        return out


# --------------------------------------------------------------------- MoE

class ExLlamaV2NemoMoE(ExLlamaV2Module):
    """Latent MoE: down_proj -> 512 experts (clamped relu²) -> norm -> up_proj,
    plus a shared clamped-relu² FFN. Routing: sigmoid + bias, top-k, renorm*scale."""

    name = "NemoMoE"

    def __init__(self, model, key, layer_idx, ffn_key, archparams=None):
        super().__init__(model, key, archparams)
        cfg = model.config
        self.layer_idx = layer_idx
        self.ffn_key = ffn_key
        self.hidden_size = cfg.hidden_size
        self.num_experts = cfg.num_experts
        self.top_k = cfg.num_experts_per_token
        self.latent = cfg.nemo_expert_latent_dim
        self.inter = cfg.nemo_expert_hidden_dim
        self.routed_scale = cfg.nemo_routed_scale
        self.clamp = cfg.nemo_clamp_scale
        self.eps = cfg.norm_eps
        self.is_tp = False
        self.tp_inter_a = 0
        self.tp_inter = self.inter

        fk = ffn_key
        self.gate = ExLlamaV2Linear(model, fk + ".gate", self.hidden_size, self.num_experts, False, pad32=False)
        self.down_proj = ExLlamaV2Linear(model, fk + ".routed_expert_down_proj", self.hidden_size, self.latent, False)
        self.up_proj = ExLlamaV2Linear(model, fk + ".routed_expert_up_proj", self.latent, self.hidden_size, False)
        self.shared_w1 = ExLlamaV2Linear(model, fk + ".shared_experts.w1", self.hidden_size, self.inter, False)
        self.shared_w2 = ExLlamaV2Linear(model, fk + ".shared_experts.w2", self.inter, self.hidden_size, False)
        self.w1 = []
        self.w2 = []
        w1_fkey = fk + ".experts.w1"
        w2_fkey = fk + ".experts.w2"
        for e in range(self.num_experts):
            self.w1.append(ExLlamaV2Linear(model, fk + f".experts.{e}.w1", self.latent, self.inter, False,
                                           f_key=w1_fkey, f_beg=e * self.inter, f_end=(e + 1) * self.inter))
            self.w2.append(ExLlamaV2Linear(model, fk + f".experts.{e}.w2", self.inter, self.latent, False,
                                           f_key=w2_fkey, f_beg=e * self.latent, f_end=(e + 1) * self.latent))
        self.submodules = [self.gate, self.down_proj, self.up_proj, self.shared_w1, self.shared_w2] + self.w1 + self.w2
        self.router_biases = None
        self.routed_norm_w = None
        self.shortcut_norm_w = None

    def numel(self):
        return sum(m.numel() for m in self.submodules) + self.num_experts + self.latent + self.hidden_size

    def weight_footprint(self):
        return sum(m.weight_footprint() for m in self.submodules) + \
            self.num_experts * 4 + self.latent * 2 + self.hidden_size * 2

    def set_device_idx(self, idx):
        super().set_device_idx(idx)
        for m in self.submodules:
            m.set_device_idx(idx)

    def load(self, device_context=True):
        for m in self.submodules:
            m.load()
        fk = self.ffn_key
        t = self.load_multi(fk, ["router_biases", "routed_expert_norm.weight", "shortcut_moe_pre_norm.weight"])
        self.router_biases = t["router_biases"].float().to(self.device())
        self.routed_norm_w = t["routed_expert_norm.weight"].half().to(self.device())
        self.shortcut_norm_w = t["shortcut_moe_pre_norm.weight"].half().to(self.device())

    def unload(self):
        for m in self.submodules:
            m.unload()
        self.router_biases = self.routed_norm_w = self.shortcut_norm_w = None
        if getattr(self, "_fused", None) is not None:
            ext_c.free_q_nemo_moe(self._fused)
            self._fused = None
        self._fused_temp_a = self._fused_rw = self._fused_partial = None

    def scratch_space_fixed(self):
        return 0

    def scratch_space(self):
        cfg = self.model.config
        return cfg.max_input_len * cfg.max_batch_size * self.num_experts * 2 + 128

    def scratch_space_tp(self):
        return [self.scratch_space()] * self.model.tp_context.num_devices

    def shortcut_norm(self, streams_mix):
        return _rms_norm(streams_mix, self.shortcut_norm_w, self.eps)

    def _route(self, x):
        logits = F.linear(x.float(), self.gate.linear.weight.float())
        scores = torch.sigmoid(logits)
        keys = scores + self.router_biases
        _, sel = torch.topk(keys, self.top_k, dim=-1)
        rw = scores.gather(-1, sel)
        rw = rw / rw.sum(dim=-1, keepdim=True) * self.routed_scale
        return sel, rw.to(x.dtype)

    def forward(self, hidden_states, cache=None, attn_params=None, past_len=None,
                intermediates=False, loras=None, shortcut=None, **kwargs):
        if self.is_tp:
            return self.forward_tp_old(hidden_states, cache, attn_params, past_len,
                                       intermediates, loras, shortcut=shortcut, **kwargs)
        B, T, H = hidden_states.shape
        x = hidden_states.view(-1, H)
        sc = shortcut.view(-1, H)
        latent = self.down_proj.forward(sc, loras=loras)
        sel, rw = self._route(x)
        out = torch.zeros((x.shape[0], self.latent), dtype=x.dtype, device=x.device)
        expert_mask = F.one_hot(sel, num_classes=self.num_experts).permute(2, 1, 0)
        pre_down = {}
        for e in range(self.num_experts):
            idx, top_x = torch.where(expert_mask[e])
            if top_x.shape[0] == 0:
                continue
            cur = latent[top_x]
            h = _clamped_relu2(self.w1[e].forward(cur, loras=loras), self.clamp)
            if intermediates:
                pre_down[e] = h
            d = self.w2[e].forward(h, loras=loras)
            out.index_add_(0, top_x, (d * rw[top_x, idx, None]).to(out.dtype))
        routed = self.up_proj.forward(_rms_norm(out, self.routed_norm_w, self.eps), loras=loras)
        sh = _clamped_relu2(self.shared_w1.forward(x, loras=loras), self.clamp)
        shared = self.shared_w2.forward(sh, loras=loras)
        res = (routed + shared).view(B, T, H)
        if intermediates:
            d = {"hidden_states": res, "latent_in": sc, "expert_in": latent,
                 "routed_normed": _rms_norm(out, self.routed_norm_w, self.eps),
                 "post_norm_ffn": x, "pre_down_shared": sh}
            for e, h in pre_down.items():
                d[f"pre_down.{e}"] = h
            return d
        return res

    def tp_load_rank(self, rank):
        # gate/down/up replicated full; each expert's w1 column-sharded (inter),
        # w2 row-sharded; shared FFN column/row sharded. Latent sum allreduced.
        self.is_tp = True
        ctx = self.model.tp_context
        # MoE experts use nemo_expert_hidden_dim (4096), NOT the dense FFN's
        # intermediate_size (12288) that BROADCAST_ID spans — BROADCAST_MOE_ID is
        # the 128-aligned split over the expert intermediate.
        for d, a, b in ctx.get_split(BROADCAST_MOE_ID):
            if d == rank:
                self.tp_inter_a, self.tp_inter_b = a, b
        self.tp_inter = self.tp_inter_b - self.tp_inter_a
        self.gate.load()
        self.down_proj.load()
        self.up_proj.load()
        # Expert/shared w2 is ROW-parallel over the expert intermediate, mirroring
        # MLP's DOWN_RS path: the quantized row GEMM applies w2's q_perm IN-KERNEL,
        # so w1 must load NATURAL (no output_map remap — pre-remapping double-permutes
        # the activation). The old column-loader + BROADCAST_RS left w2 full-width on
        # rank 0 (latent out 768 < hidden 3072) and OOMed.
        self.shared_w1.tp_load_rank(rank, BROADCAST_MOE_ID)
        self.shared_w2.tp_load_rank_row(rank, BROADCAST_MOE_ID, BROADCAST_RS)
        for e in range(self.num_experts):
            self.w1[e].tp_load_rank(rank, BROADCAST_MOE_ID)
            self.w2[e].tp_load_rank_row(rank, BROADCAST_MOE_ID, BROADCAST_RS)
        # Graph-safe fused decode handle: fixed expert loop with routing-weight
        # early-exit (the torch.where loop below host-syncs per expert and cannot be
        # captured). Routing stays in torch (_route) for exact eager parity; the
        # kernel consumes the (rows, E) rw matrix. temp_dq shares the transient
        # scratch region (offset 0) exactly like the per-expert loaders above.
        self._fused = None
        if self.w1[0].q_handle is not None and self.w2[0].q_handle is not None:
            max_rows = 4
            cfg = self.model.config
            dev = self.model.get_device_context(rank)
            dev.begin_scratch_alloc()
            temp_dq = dev.get_scratch_slice(2 * min(self.latent * self.tp_inter, cfg.max_dq_size))
            self._fused_temp_a = torch.zeros((max_rows, self.tp_inter), dtype=torch.half, device=self.device())
            self._fused_rw = torch.zeros((max_rows, self.num_experts), dtype=torch.half, device=self.device())
            self._fused_partial = torch.zeros((max_rows, self.latent), dtype=torch.half, device=self.device())
            self._fused = ext_c.make_q_nemo_moe(
                [m.q_handle for m in self.w1], [m.q_handle for m in self.w2],
                self._fused_temp_a, temp_dq,
                self.num_experts, max_rows, self.latent, self.clamp)
        fk = self.ffn_key
        t = self.load_multi(fk, ["router_biases", "routed_expert_norm.weight", "shortcut_moe_pre_norm.weight"])
        self.router_biases = t["router_biases"].float().to(self.device())
        self.routed_norm_w = t["routed_expert_norm.weight"].half().to(self.device())
        self.shortcut_norm_w = t["shortcut_moe_pre_norm.weight"].half().to(self.device())

    def forward_tp_old(self, hidden_states, cache=None, attn_params=None, past_len=None,
                       intermediates=False, loras=None, shortcut=None, **kwargs):
        ctx = self.model.tp_context
        assert ctx.rank is not None, "NemoChonk MoE TP: rank-local MP only"
        B, T, H = hidden_states.shape
        x = hidden_states.view(-1, H)
        sc = shortcut.view(-1, H)
        latent = self.down_proj.forward(sc, loras=loras)  # replicated
        sel, rw = self._route(x)
        rows = x.shape[0]
        if getattr(self, "_fused", None) is not None and rows <= 4 \
                and not intermediates and loras is None:
            # Fixed-shape fused expert loop (graph-safe). rw scattered into a
            # persistent (rows, E) buffer; weighted partials accumulate into a
            # persistent pre-zeroed (rows, latent) buffer for the allreduce.
            rwbuf = self._fused_rw[:rows]
            rwbuf.zero_()
            rwbuf.scatter_(1, sel, rw)
            partial = self._fused_partial[:rows]
            partial.zero_()
            ext_c.q_nemo_moe_forward_(self._fused, latent, rwbuf, partial)
        else:
            partial = torch.zeros((rows, self.latent), dtype=x.dtype, device=x.device)
            expert_mask = F.one_hot(sel, num_classes=self.num_experts).permute(2, 1, 0)
            for e in range(self.num_experts):
                idx, top_x = torch.where(expert_mask[e])
                if top_x.shape[0] == 0:
                    continue
                cur = latent[top_x]
                h = _clamped_relu2(self.w1[e].forward(cur, loras=loras), self.clamp)
                d = self.w2[e].forward(h, loras=loras)
                partial.index_add_(0, top_x, (d * rw[top_x, idx, None]).to(partial.dtype))
        out = ctx.all_reduce_hidden(partial, "moe")
        routed = self.up_proj.forward(_rms_norm(out, self.routed_norm_w, self.eps), loras=loras)
        sh = _clamped_relu2(self.shared_w1.forward(x, loras=loras), self.clamp)
        shared = ctx.all_reduce_hidden(self.shared_w2.forward(sh, loras=loras), "moe_shared")
        res = (routed + shared).view(B, T, H)
        if intermediates:
            return {"hidden_states": res, "latent_in": sc, "expert_in": latent,
                    "post_norm_ffn": x}
        return res


# --------------------------------------------------------------------- Block

class ExLlamaV2NemoBlock(ExLlamaV2Module):
    """One wide-residual block: mixer (GDP/DSA) + optional FFN (MoE/dense)."""

    name = "NemoBlock"
    _nemo_hybrid = True

    def __init__(self, model, key, layer_idx, mixer_type, ffn_type, ffn_key, archparams=None):
        super().__init__(model, key, archparams)
        cfg = model.config
        self.layer_idx = layer_idx
        self.mixer_type = mixer_type
        self.ffn_type = ffn_type
        self.ffn_key = ffn_key
        self.hidden_size = cfg.hidden_size
        self.num_residuals = cfg.nemo_num_residuals
        self.max_forget = cfg.nemo_max_forget
        self.clamp = cfg.nemo_clamp_scale
        self.eps = cfg.norm_eps
        self.is_tp = False

        if mixer_type == "gdp":
            self.mixer = ExLlamaV2GDPAttention(model, key, layer_idx, archparams)
        else:
            self.mixer = ExLlamaV2DSAAttention(model, key, layer_idx, archparams)
        self.attn_norm = ExLlamaV2RMSNorm(model, key + ".attention_norm", archparams)
        if ffn_type != "none":
            self.ffn_norm = ExLlamaV2RMSNorm(model, ffn_key + ".ffn_norm", archparams)
        else:
            self.ffn_norm = None
        if ffn_type == "moe":
            self.moe = ExLlamaV2NemoMoE(model, key, layer_idx, ffn_key, archparams)
        else:
            self.moe = None
        if ffn_type == "dense":
            self.dense_w1 = ExLlamaV2Linear(model, ffn_key + ".ffn.ffn.w1", self.hidden_size, cfg.intermediate_size, False)
            self.dense_w2 = ExLlamaV2Linear(model, ffn_key + ".ffn.ffn.w2", cfg.intermediate_size, self.hidden_size, False)
        else:
            self.dense_w1 = self.dense_w2 = None

        self.submodules = [self.mixer, self.attn_norm]
        if self.ffn_norm is not None:
            self.submodules.append(self.ffn_norm)
        if self.moe is not None:
            self.submodules.append(self.moe)
        if self.dense_w1 is not None:
            self.submodules += [self.dense_w1, self.dense_w2]

        # raw connection logits
        self.attn_read = self.attn_write = self.attn_retention = None
        self.ffn_read = self.ffn_write = self.ffn_retention = None
        self.shortcut_read = None

    def numel(self):
        n = sum(m.numel() for m in self.submodules)
        n += 3 * self.num_residuals  # attn connection
        if self.ffn_type != "none":
            n += 3 * self.num_residuals
        if self.ffn_type == "moe":
            n += self.num_residuals
        return n

    def weight_footprint(self):
        return sum(m.weight_footprint() for m in self.submodules) + 64 * self.num_residuals

    def set_device_idx(self, idx):
        super().set_device_idx(idx)
        for m in self.submodules:
            m.set_device_idx(idx)

    def load(self, device_context=True):
        for m in self.submodules:
            m.load()
        t = self.load_multi(self.key + ".attention_connection",
                            ["reader.read_logit", "writer.write_logit", "writer.discount.retention_logit"])
        self.attn_read = t["reader.read_logit"].float().to(self.device())
        self.attn_write = t["writer.write_logit"].float().to(self.device())
        self.attn_retention = t["writer.discount.retention_logit"].float().to(self.device())
        if self.ffn_type != "none":
            t = self.load_multi(self.ffn_key + ".ffn_connection",
                                ["reader.read_logit", "writer.write_logit", "writer.discount.retention_logit"])
            self.ffn_read = t["reader.read_logit"].float().to(self.device())
            self.ffn_write = t["writer.write_logit"].float().to(self.device())
            self.ffn_retention = t["writer.discount.retention_logit"].float().to(self.device())
        if self.ffn_type == "moe":
            t = self.load_multi(self.ffn_key, ["shortcut_moe_reader.read_logit"])
            self.shortcut_read = t["shortcut_moe_reader.read_logit"].float().to(self.device())

    def unload(self):
        for m in self.submodules:
            m.unload()
        self.attn_read = self.attn_write = self.attn_retention = None
        self.ffn_read = self.ffn_write = self.ffn_retention = None
        self.shortcut_read = None

    def scratch_space_fixed(self):
        return 0

    def scratch_space(self):
        return max(m.scratch_space() for m in self.submodules)

    def scratch_space_tp(self):
        n = self.model.tp_context.num_devices
        return [max(m.scratch_space_tp()[i] for m in self.submodules) for i in range(n)]

    def _mix(self, streams, read_logit):
        B, T, _ = streams.shape
        r = streams.view(B, T, self.num_residuals, self.hidden_size)
        factors = torch.sigmoid(read_logit.float()).to(streams.dtype)
        return torch.matmul(factors, r)  # (B,T,H)

    def _read(self, streams, read_logit, norm):
        return norm.forward(self._mix(streams, read_logit))

    def _write(self, streams, update, write_logit, retention_logit):
        B, T, _ = streams.shape
        r = streams.view(B, T, self.num_residuals, self.hidden_size)
        w = (2 * torch.sigmoid(write_logit.float())).to(streams.dtype).view(1, 1, self.num_residuals, 1)
        ret = (1 - self.max_forget * torch.sigmoid(-retention_logit.float())).to(streams.dtype).view(1, 1, self.num_residuals, 1)
        out = r * ret + update.unsqueeze(-2) * w
        return out.view(B, T, -1)

    def forward(self, hidden_states, cache=None, attn_params=None, past_len=None,
                intermediates=False, loras=None, **kwargs):
        if self.is_tp:
            return self.forward_tp_old(hidden_states, cache, attn_params, past_len,
                                       intermediates, loras, **kwargs)
        streams = hidden_states
        inter = {}
        shortcut_normed = None
        if self.ffn_type == "moe":
            sc_mix = self._mix(streams, self.shortcut_read)
            shortcut_normed = self.moe.shortcut_norm(sc_mix)
        attn_normed = self._read(streams, self.attn_read, self.attn_norm)
        mo = self.mixer.forward(attn_normed, cache, attn_params, past_len, intermediates, loras)
        if intermediates:
            inter["post_norm"] = mo["post_norm"]
            if "pre_out" in mo:
                inter["pre_out"] = mo["pre_out"]
            if "attn_output" in mo:
                inter["attn_output"] = mo["attn_output"]
            mo = mo["hidden_states"]
        streams = self._write(streams, mo, self.attn_write, self.attn_retention)
        if self.ffn_type != "none":
            ffn_normed = self._read(streams, self.ffn_read, self.ffn_norm)
            if self.ffn_type == "moe":
                fo = self.moe.forward(ffn_normed, cache, attn_params, past_len, intermediates, loras,
                                      shortcut=shortcut_normed)
                if intermediates:
                    for kk, vv in fo.items():
                        if kk != "hidden_states":
                            inter[kk] = vv
                    fo = fo["hidden_states"]
            else:
                h = _clamped_relu2(self.dense_w1.forward(ffn_normed, loras=loras), self.clamp)
                fo = self.dense_w2.forward(h, loras=loras)
                if intermediates:
                    inter["post_norm_ffn"] = ffn_normed
                    inter["pre_down_dense"] = h
            streams = self._write(streams, fo, self.ffn_write, self.ffn_retention)
        if intermediates:
            inter["hidden_states"] = streams
            return inter
        return streams

    def tp_load_rank(self, rank):
        self.is_tp = True
        # model.py's TP dispatch calls tp_load_rank without a prior set_device_idx
        # (the Readout self-assigns; NemoBlock must too). Propagate rank-local
        # devices to every submodule first so the fp16 pass-through loads (GDP
        # w_decay/w_beta, attn/ffn norms, MoE gate) have a device_idx; quantized
        # projections (re)set their own inside their tp_load_rank.
        self.set_device_idx(rank)
        self.mixer.tp_load_rank(rank)
        self.attn_norm.load()
        if self.ffn_norm is not None:
            self.ffn_norm.load()
        if self.moe is not None:
            self.moe.tp_load_rank(rank)
        if self.dense_w1 is not None:
            self.dense_w1.tp_load_rank(rank, BROADCAST_ID)
            # w2 is ROW-parallel over the intermediate: same BROADCAST_ID split as
            # w1's column shard (128-aligned -> HAD row slice legal), natural-order
            # h in, full-hidden partial out -> all_reduce_hidden. The column loader
            # sliced w2's OUTPUT instead, leaving in_features full (12288) while h
            # is the local intermediate width -> "a and b have incompatible shapes".
            self.dense_w2.tp_load_rank_row(rank, BROADCAST_ID, BROADCAST_RS)
        # load raw logits (replicated)
        t = self.load_multi(self.key + ".attention_connection",
                            ["reader.read_logit", "writer.write_logit", "writer.discount.retention_logit"])
        self.attn_read = t["reader.read_logit"].float().to(self.device())
        self.attn_write = t["writer.write_logit"].float().to(self.device())
        self.attn_retention = t["writer.discount.retention_logit"].float().to(self.device())
        if self.ffn_type != "none":
            t = self.load_multi(self.ffn_key + ".ffn_connection",
                                ["reader.read_logit", "writer.write_logit", "writer.discount.retention_logit"])
            self.ffn_read = t["reader.read_logit"].float().to(self.device())
            self.ffn_write = t["writer.write_logit"].float().to(self.device())
            self.ffn_retention = t["writer.discount.retention_logit"].float().to(self.device())
        if self.ffn_type == "moe":
            t = self.load_multi(self.ffn_key, ["shortcut_moe_reader.read_logit"])
            self.shortcut_read = t["shortcut_moe_reader.read_logit"].float().to(self.device())

    def forward_tp_old(self, hidden_states, cache=None, attn_params=None, past_len=None,
                       intermediates=False, loras=None, **kwargs):
        streams = hidden_states
        shortcut_normed = None
        if self.ffn_type == "moe":
            sc_mix = self._mix(streams, self.shortcut_read)
            shortcut_normed = self.moe.shortcut_norm(sc_mix)
        attn_normed = self._read(streams, self.attn_read, self.attn_norm)
        mo = self.mixer.forward_tp_old(attn_normed, cache, attn_params, past_len, intermediates, loras)
        if intermediates:
            mo = mo["hidden_states"]
        streams = self._write(streams, mo, self.attn_write, self.attn_retention)
        if self.ffn_type != "none":
            ffn_normed = self._read(streams, self.ffn_read, self.ffn_norm)
            if self.ffn_type == "moe":
                fo = self.moe.forward_tp_old(ffn_normed, cache, attn_params, past_len, intermediates, loras,
                                             shortcut=shortcut_normed)
                if intermediates:
                    fo = fo["hidden_states"]
            else:
                h = _clamped_relu2(self.dense_w1.forward(ffn_normed, loras=loras), self.clamp)
                fo = self.model.tp_context.all_reduce_hidden(self.dense_w2.forward(h, loras=loras), "dense")
            streams = self._write(streams, fo, self.ffn_write, self.ffn_retention)
        if intermediates:
            return {"hidden_states": streams}
        return streams

    # hybrid rewind dispatch (model.gdn_rewind_to / _rows)
    def rewind_state(self, cache, pos):
        if self.mixer_type == "gdp":
            self.mixer.rewind_state(cache, pos)

    def rewind_state_row(self, cache, pos, slot, stage_start):
        if self.mixer_type == "gdp":
            self.mixer.rewind_state_row(cache, pos, slot, stage_start)


# --------------------------------------------------------------------- Readout / Expand

class ExLlamaV2NemoReadout(ExLlamaV2Module):
    name = "NemoReadout"

    def __init__(self, model, key, archparams=None):
        super().__init__(model, key, archparams)
        cfg = model.config
        self.hidden_size = cfg.hidden_size
        self.num_residuals = cfg.nemo_num_residuals
        self.eps = cfg.norm_eps
        self.norm = ExLlamaV2RMSNorm(model, cfg.arch.lm.norm_key, archparams)
        self.submodules = [self.norm]
        self.read_logit = None

    def numel(self):
        return self.num_residuals + self.hidden_size

    def weight_footprint(self):
        return self.norm.weight_footprint() + self.num_residuals * 4

    def set_device_idx(self, idx):
        super().set_device_idx(idx)
        self.norm.set_device_idx(idx)

    def load(self, device_context=True):
        self.norm.load()
        t = self.load_multi("wide_residual_readout", ["read_logit"])
        self.read_logit = t["read_logit"].float().to(self.device())

    def tp_load_rank(self, rank):
        self.set_device_idx(rank)
        self.load()

    def unload(self):
        self.norm.unload()
        self.read_logit = None

    def scratch_space_fixed(self):
        return 0

    def scratch_space(self):
        return 0

    def scratch_space_tp(self):
        return [0] * self.model.tp_context.num_devices

    def mix(self, streams):
        B, T, _ = streams.shape
        r = streams.view(B, T, self.num_residuals, self.hidden_size)
        factors = torch.sigmoid(self.read_logit.float()).to(streams.dtype)
        return torch.matmul(factors, r)

    def forward(self, hidden_states, cache=None, attn_params=None, past_len=None,
                intermediates=False, loras=None, **kwargs):
        mix = self.mix(hidden_states)
        out = self.norm.forward(mix)
        if intermediates:
            return {"hidden_states": out}
        return out


class ExLlamaV2NemoExpand(ExLlamaV2Module):
    """Replicate the embedding into num_residuals streams (wide_embedding=false)."""
    name = "NemoExpand"

    def __init__(self, model, key, archparams=None):
        super().__init__(model, key, archparams)
        self.num_residuals = model.config.nemo_num_residuals

    def numel(self):
        return 0

    def weight_footprint(self):
        return 0

    def load(self, device_context=True):
        pass

    def unload(self):
        pass

    def scratch_space_fixed(self):
        return 0

    def scratch_space(self):
        return 0

    def scratch_space_tp(self):
        return [0] * self.model.tp_context.num_devices

    def forward(self, hidden_states, cache=None, attn_params=None, past_len=None,
                intermediates=False, loras=None, **kwargs):
        out = hidden_states.repeat(1, 1, self.num_residuals)
        if intermediates:
            return {"hidden_states": out}
        return out
