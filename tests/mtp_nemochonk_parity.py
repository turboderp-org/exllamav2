"""
Synthetic parity test for the NemoChonk MTP drafter layer math (nemochonk-plan.md P3).
Injects random weights into a NemoChonkMTPDrafter (bypassing checkpoint load) and
compares _layer (DSA + latent MoE + single-stream residual + norms) against an
independent pure-torch reference transcribed from mistral_large5/nvidia/mtp.py.

  venv/bin/python tests/mtp_nemochonk_parity.py
"""
import sys
import torch
import torch.nn.functional as F

torch.manual_seed(1)
DEV = "cuda:0"
DT = torch.float16

H = 128
NQ, NKV, HD = 2, 1, 128
IN_H, IN_HD = 2, 128
TOPK_IDX = 8
NE, TOPK = 8, 2
LATENT, INTER = 32, 64
EPS = 1e-5
IEPS = 1e-6
CLAMP = 16.0
RSCALE = 3.16
SEQ = 16


def rnd(*s, scale=0.02):
    return (torch.randn(*s, device=DEV, dtype=torch.float32) * scale).to(DT)


def make_weights():
    w = {}
    for k in ["mtp_norm_e.weight", "mtp_norm_h.weight", "mtp_norm.weight"]:
        w[k] = rnd(H, scale=0.5) + 1.0
    w["mtp_linear.weight"] = rnd(H, 2 * H)
    p = "mtp_layers.0."
    w[p + "attention.wq.weight"] = rnd(NQ * HD, H)
    w[p + "attention.wk.weight"] = rnd(NKV * HD, H)
    w[p + "attention.wv.weight"] = rnd(NKV * HD, H)
    w[p + "attention.wo.weight"] = rnd(H, NQ * HD)
    w[p + "attention_norm.weight"] = rnd(H, scale=0.5) + 1.0
    w[p + "ffn_norm.weight"] = rnd(H, scale=0.5) + 1.0
    ip = p + "attention.indexer."
    w[ip + "wq_b.weight"] = rnd(IN_H * IN_HD, H)
    w[ip + "wk.weight"] = rnd(IN_HD, H)
    w[ip + "weights_proj.weight"] = rnd(IN_H, H)
    w[ip + "k_norm.weight"] = rnd(IN_HD, scale=0.5) + 1.0
    w[ip + "k_norm.bias"] = rnd(IN_HD, scale=0.1)
    w[ip + "q_input_norm.weight"] = rnd(H, scale=0.5) + 1.0
    w[ip + "q_input_norm.bias"] = rnd(H, scale=0.1)
    w[p + "gate.weight"] = rnd(NE, H)
    w[p + "router_biases"] = torch.randn(NE, device=DEV, dtype=torch.float32) * 0.1
    w[p + "routed_expert_down_proj.weight"] = rnd(LATENT, H)
    w[p + "routed_expert_up_proj.weight"] = rnd(H, LATENT)
    w[p + "routed_expert_norm.weight"] = rnd(LATENT, scale=0.5) + 1.0
    w[p + "shortcut_moe_pre_norm.weight"] = rnd(H, scale=0.5) + 1.0
    w[p + "shared_experts.w1.weight"] = rnd(INTER, H)
    w[p + "shared_experts.w2.weight"] = rnd(H, INTER)
    w[p + "experts.w1"] = torch.stack([rnd(INTER, LATENT) for _ in range(NE)])
    w[p + "experts.w2"] = torch.stack([rnd(LATENT, INTER) for _ in range(NE)])
    return w


def rms(x, w, eps=EPS):
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * w.float()).to(x.dtype)


def ln(x, w, b, eps):
    return F.layer_norm(x.float(), (x.shape[-1],), w.float(), b.float(), eps).to(x.dtype)


def relu2(x):
    c = (CLAMP * torch.tanh(x.float() / CLAMP)).to(x.dtype)
    return F.relu(c).square()


def reference_layer(x, w):
    """Independent MTP decoder layer (single stream). x (1,T,H). Returns h_out (1,T,H)."""
    p = "mtp_layers.0."
    B, T, _ = x.shape
    shortcut_in = x
    normed_attn = rms(x, w[p + "attention_norm.weight"])
    # DSA (fp8 indexer OFF for this test to match drafter fp8_indexer flag set below)
    q = F.linear(normed_attn, w[p + "attention.wq.weight"]).view(B, T, NQ, HD)
    k = F.linear(normed_attn, w[p + "attention.wk.weight"]).view(B, T, NKV, HD)
    v = F.linear(normed_attn, w[p + "attention.wv.weight"]).view(B, T, NKV, HD)
    ip = p + "attention.indexer."
    qn = ln(normed_attn, w[ip + "q_input_norm.weight"], w[ip + "q_input_norm.bias"], IEPS)
    iq = F.linear(qn, w[ip + "wq_b.weight"]).view(B, T, IN_H, IN_HD)
    iw = F.linear(normed_attn, w[ip + "weights_proj.weight"])
    ik = ln(F.linear(normed_attn, w[ip + "wk.weight"]), w[ip + "k_norm.weight"], w[ip + "k_norm.bias"], IEPS)
    kv_len = T
    ws = (IN_HD ** -0.5) * (IN_H ** -0.5)
    scores = torch.einsum("bthd,bsd->bths", iq.float(), ik.float())
    scores = (scores * iw.float().unsqueeze(-1)).sum(2) * ws
    qpos = torch.arange(T, device=DEV)
    kpos = torch.arange(kv_len, device=DEV)
    scores = scores.masked_fill((kpos[None, None, :] > qpos[None, :, None]), float("-inf"))
    sel = scores.topk(min(TOPK_IDX, kv_len), dim=-1).indices
    g = NQ // NKV
    ao = torch.zeros(B, T, NQ, HD, device=DEV, dtype=torch.float32)
    for t in range(T):
        idx = sel[:, t]
        kg = torch.stack([k[b, idx[b]] for b in range(B)]).float().repeat_interleave(g, dim=2)
        vg = torch.stack([v[b, idx[b]] for b in range(B)]).float().repeat_interleave(g, dim=2)
        aw = torch.einsum("bqh,bsqh->bqs", q[:, t].float(), kg) * (HD ** -0.5)
        aw = aw.masked_fill(~(idx <= qpos[t]).unsqueeze(1), float("-inf"))
        aw = torch.softmax(aw, -1)
        ao[:, t] = torch.einsum("bqs,bsqh->bqh", aw, vg)
    attn_out = F.linear(ao.to(x.dtype).reshape(B, T, NQ * HD), w[p + "attention.wo.weight"])
    residual = x + attn_out
    normed_ffn = rms(residual, w[p + "ffn_norm.weight"])
    routed_in = rms(shortcut_in, w[p + "shortcut_moe_pre_norm.weight"])
    # MoE
    xx = normed_ffn.view(-1, H)
    sc = routed_in.view(-1, H)
    latent = F.linear(sc, w[p + "routed_expert_down_proj.weight"])
    logits = F.linear(xx.float(), w[p + "gate.weight"].float())
    scores2 = torch.sigmoid(logits)
    keys = scores2 + w[p + "router_biases"]
    _, sel2 = torch.topk(keys, TOPK, dim=-1)
    rw = scores2.gather(-1, sel2)
    rw = (rw / rw.sum(-1, keepdim=True) * RSCALE).to(xx.dtype)
    out = torch.zeros(xx.shape[0], LATENT, device=DEV, dtype=xx.dtype)
    mask = F.one_hot(sel2, num_classes=NE).permute(2, 1, 0)
    for e in range(NE):
        idx, tx = torch.where(mask[e])
        if tx.shape[0] == 0:
            continue
        h = relu2(F.linear(latent[tx], w[p + "experts.w1"][e]))
        d = F.linear(h, w[p + "experts.w2"][e])
        out.index_add_(0, tx, (d * rw[tx, idx, None]).to(out.dtype))
    routed = F.linear(rms(out, w[p + "routed_expert_norm.weight"]), w[p + "routed_expert_up_proj.weight"])
    sh = relu2(F.linear(xx, w[p + "shared_experts.w1.weight"]))
    shared = F.linear(sh, w[p + "shared_experts.w2.weight"])
    moe_out = (routed + shared).view(B, T, H)
    residual = residual + moe_out
    return rms(residual, w["mtp_norm.weight"])


def main():
    from exllamav2.mtp_nemochonk import NemoChonkMTPDrafter

    w = make_weights()
    # Build a drafter without checkpoint load: set geometry + weights directly.
    d = NemoChonkMTPDrafter.__new__(NemoChonkMTPDrafter)
    d.device = torch.device(DEV)
    d.hidden_size = H
    d.nq, d.nkv, d.hd = NQ, NKV, HD
    d.nkg = NQ // NKV
    d.eps = EPS
    d.clamp = CLAMP
    d.routed_scale = RSCALE
    d.topk = TOPK
    d.num_experts = NE
    d.latent, d.inter = LATENT, INTER
    d.inh, d.ihd = IN_H, IN_HD
    d.index_eps = IEPS
    d.index_topk = TOPK_IDX
    d.fp8_indexer = False  # reference uses no fp8 indexer
    d.weights_scale = (IN_HD ** -0.5) * (IN_H ** -0.5)
    d.max_seq_len = 4096
    d.weights = w
    d.k_cache = torch.zeros((1, 4096, NKV, HD), dtype=DT, device=DEV)
    d.v_cache = torch.zeros_like(d.k_cache)
    d.idx_cache = torch.zeros((1, 4096, IN_HD), dtype=DT, device=DEV)
    d.kv_lens = [0]

    x = torch.randn(1, SEQ, H, device=DEV, dtype=DT) * 0.5
    ref = reference_layer(x, w)
    got, new_len = d._layer(x, 0, 0)

    cos = F.cosine_similarity(ref.flatten().unsqueeze(0), got.flatten().unsqueeze(0)).item()
    rel = (ref.float() - got.float()).abs().max().item()
    print(f"MTP layer cos={cos:.6f} max_abs_diff={rel:.5f} new_len={new_len}")
    ok = cos > 0.999
    print("MTP PARITY", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
