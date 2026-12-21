"""
Synthetic parity test for the NemoChonk backbone (nemochonk-plan.md P1).

Builds a TINY random-weight NemoChonk checkpoint (native Megatron keys), loads it
through the fork on one GPU, and compares full-model logits against an INDEPENDENT
pure-torch reference transcribed from the Mistral vLLM math (not importing the fork
modules). Validates: wide-residual read/write, GDP Householder-3 expansion + conv +
gated norm, DSA indexer + top-k sparse MQA, latent MoE routing + clamped relu² +
shared expert, dense FFN, final readout.

Run on the rig:
  venv/bin/python mtp/synth_nemochonk_test.py
"""
import json, math, os, sys, tempfile
import torch
import torch.nn.functional as F

torch.manual_seed(0)
DEV = "cuda:0"
DT = torch.float16

# Tiny geometry (real GDP head dims so the scan path is exercised faithfully).
H = 128
NK = NV = 2
DK, DV = 128, 64
HH = 3
NQ, NKV, HD = 2, 1, 128
IN_H, IN_HD = 2, 128
TOPK_IDX = 8
NE, TOPK = 8, 2
LATENT, INTER = 32, 64
DENSE_INTER = 96
NR = 3
EPS = 1e-5
IEPS = 1e-6
CLAMP = 16.0
RSCALE = 3.16
MAXF = 0.1
# 4 blocks: GDP-dense, GDP-moe, DSA-moe, GDP-none
MIX = ["gdp", "gdp", "dsa", "gdp"]
FFN = ["dense", "moe", "moe", "none"]
MIXER_RAW = [0, 2, 4, 6]
FFN_RAW = [1, 2, 4, -1]   # dense at own index; moe at mixer index
LAYER_TYPES = ["linear_attention", "linear_attention", "full_attention", "linear_attention"]
VOCAB = 64
SEQ = 24


def rnd(*shape, scale=0.02):
    return (torch.randn(*shape, device=DEV, dtype=torch.float32) * scale).to(DT)


def make_weights():
    w = {}
    w["tok_embeddings.weight"] = rnd(VOCAB, H, scale=0.5)
    w["output.weight"] = rnd(VOCAB, H, scale=0.5)
    w["norm.weight"] = rnd(H, scale=0.5) + 1.0
    w["wide_residual_readout.read_logit"] = rnd(NR, scale=1.0)
    for bi in range(4):
        mr = MIXER_RAW[bi]
        p = f"layers.{mr}."
        if MIX[bi] == "gdp":
            kd, vd = NK * DK, NV * DV
            w[p + "attention.wq.weight"] = rnd(kd, H)
            w[p + "attention.wk.weight"] = rnd(kd * HH, H)
            w[p + "attention.wv.weight"] = rnd(vd * HH, H)
            w[p + "attention.wo_gate.weight"] = rnd(vd, H)
            w[p + "attention.wo.weight"] = rnd(H, vd)
            w[p + "attention.w_decay.weight"] = rnd(NV, H)
            w[p + "attention.w_beta.weight"] = rnd(NV * HH, H)
            w[p + "attention.q_conv1d.weight"] = rnd(kd, 4)
            w[p + "attention.k_conv1d.weight"] = rnd(kd * HH, 4)
            w[p + "attention.v_conv1d.weight"] = rnd(vd * HH, 4)
            w[p + "attention.decay.A_log"] = rnd(NV, scale=0.5)
            w[p + "attention.decay.dt_bias"] = rnd(NV, scale=0.5)
            w[p + "attention.o_norm.weight"] = rnd(vd, scale=0.5) + 1.0
        else:
            w[p + "attention.wq.weight"] = rnd(NQ * HD, H)
            w[p + "attention.wk.weight"] = rnd(NKV * HD, H)
            w[p + "attention.wv.weight"] = rnd(NKV * HD, H)
            w[p + "attention.wo.weight"] = rnd(H, NQ * HD)
            ip = p + "attention.indexer."
            w[ip + "wq_b.weight"] = rnd(IN_H * IN_HD, H)
            w[ip + "wk.weight"] = rnd(IN_HD, H)
            w[ip + "weights_proj.weight"] = rnd(IN_H, H)
            w[ip + "k_norm.weight"] = rnd(IN_HD, scale=0.5) + 1.0
            w[ip + "k_norm.bias"] = rnd(IN_HD, scale=0.1)
            w[ip + "q_input_norm.weight"] = rnd(H, scale=0.5) + 1.0
            w[ip + "q_input_norm.bias"] = rnd(H, scale=0.1)
        w[p + "attention_norm.weight"] = rnd(H, scale=0.5) + 1.0
        w[p + "attention_connection.reader.read_logit"] = rnd(NR, scale=1.0)
        w[p + "attention_connection.writer.write_logit"] = rnd(NR, scale=1.0)
        w[p + "attention_connection.writer.discount.retention_logit"] = rnd(NR, scale=1.0)
        if FFN[bi] != "none":
            fr = FFN_RAW[bi]
            fp = f"layers.{fr}."
            w[fp + "ffn_norm.weight"] = rnd(H, scale=0.5) + 1.0
            w[fp + "ffn_connection.reader.read_logit"] = rnd(NR, scale=1.0)
            w[fp + "ffn_connection.writer.write_logit"] = rnd(NR, scale=1.0)
            w[fp + "ffn_connection.writer.discount.retention_logit"] = rnd(NR, scale=1.0)
            if FFN[bi] == "dense":
                w[fp + "ffn.ffn.w1.weight"] = rnd(DENSE_INTER, H)
                w[fp + "ffn.ffn.w2.weight"] = rnd(H, DENSE_INTER)
            else:
                w[fp + "gate.weight"] = rnd(NE, H)
                w[fp + "router_biases"] = torch.randn(NE, device=DEV, dtype=torch.float32) * 0.1
                w[fp + "routed_expert_down_proj.weight"] = rnd(LATENT, H)
                w[fp + "routed_expert_up_proj.weight"] = rnd(H, LATENT)
                w[fp + "routed_expert_norm.weight"] = rnd(LATENT, scale=0.5) + 1.0
                w[fp + "shortcut_moe_pre_norm.weight"] = rnd(H, scale=0.5) + 1.0
                w[fp + "shortcut_moe_reader.read_logit"] = rnd(NR, scale=1.0)
                w[fp + "shared_experts.w1.weight"] = rnd(INTER, H)
                w[fp + "shared_experts.w2.weight"] = rnd(H, INTER)
                w1 = torch.empty(NE, INTER, LATENT, device=DEV, dtype=DT)
                w2 = torch.empty(NE, LATENT, INTER, device=DEV, dtype=DT)
                for e in range(NE):
                    w1[e] = rnd(INTER, LATENT)
                    w2[e] = rnd(LATENT, INTER)
                w[fp + "experts.w1"] = w1
                w[fp + "experts.w2"] = w2
    return w


# --------------------------------------------------------------- reference math

def ref_rms(x, w, eps=EPS):
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * w.float()).to(x.dtype)


def ref_ln(x, w, b, eps):
    return F.layer_norm(x.float(), (x.shape[-1],), w.float(), b.float(), eps).to(x.dtype)


def ref_relu2(x):
    c = (CLAMP * torch.tanh(x.float() / CLAMP)).to(x.dtype)
    return F.relu(c).square()


def ref_mix(streams, logit):
    B, T, _ = streams.shape
    r = streams.view(B, T, NR, H)
    f = torch.sigmoid(logit.float()).to(streams.dtype)
    return torch.matmul(f, r)


def ref_write(streams, update, wl, rl):
    B, T, _ = streams.shape
    r = streams.view(B, T, NR, H)
    w = (2 * torch.sigmoid(wl.float())).to(streams.dtype).view(1, 1, NR, 1)
    ret = (1 - MAXF * torch.sigmoid(-rl.float())).to(streams.dtype).view(1, 1, NR, 1)
    return (r * ret + update.unsqueeze(-2) * w).view(B, T, NR * H)


def ref_gdp(x, p, w):
    B, T, _ = x.shape
    kd, vd = NK * DK, NV * DV
    q = F.linear(x, w[p + "attention.wq.weight"])
    k = F.linear(x, w[p + "attention.wk.weight"])
    v = F.linear(x, w[p + "attention.wv.weight"])
    gate = F.linear(x, w[p + "attention.wo_gate.weight"])
    dl = F.linear(x, w[p + "attention.w_decay.weight"])
    bl = F.linear(x, w[p + "attention.w_beta.weight"])
    qkv = torch.cat([q, k, v], -1)
    cw = torch.cat([w[p + "attention.q_conv1d.weight"], w[p + "attention.k_conv1d.weight"],
                    w[p + "attention.v_conv1d.weight"]], 0)
    C = qkv.shape[-1]
    xx = F.pad(qkv.transpose(1, 2), (3, 0))
    co = F.conv1d(xx, cw.view(C, 1, 4), groups=C).transpose(1, 2)
    co = F.silu(co)
    qc, kc, vc = co.split([kd, kd * HH, vd * HH], -1)
    qh = qc.view(B, T, NK, DK).float()
    kh = kc.view(B, T, NK, HH, DK).float()
    vh = vc.view(B, T, NV, HH, DV).float()
    g = -w[p + "attention.decay.A_log"].float().exp() * F.softplus(dl.float() + w[p + "attention.decay.dt_bias"].float())
    beta = torch.sigmoid(bl.float()).view(B, T, NV, HH)
    qh = F.normalize(qh, dim=-1)
    kh = F.normalize(kh, dim=-1)
    scale = DK ** -0.5
    state = torch.zeros(B, NV, DK, DV, device=DEV, dtype=torch.float32)
    out = torch.zeros(B, T, NV, DV, device=DEV, dtype=torch.float32)
    for t in range(T):
        state = state * g[:, t].exp().view(B, NV, 1, 1)
        for j in range(HH):
            kj = kh[:, t, :, j, :].unsqueeze(-1)        # B,NK,DK,1
            vj = vh[:, t, :, j, :]                       # B,NV,DV
            bj = beta[:, t, :, j].view(B, NV, 1)
            mem = (state * kj).sum(-2)                   # B,NV,DV
            delta = (vj - mem) * bj
            state = state + kj * delta.unsqueeze(-2)
        qj = qh[:, t].unsqueeze(-1)                      # B,NK,DK,1
        out[:, t] = (state * qj).sum(-2) * scale
    on = out.float()
    on = on * torch.rsqrt(on.pow(2).mean(-1, keepdim=True) + EPS)
    on = on * w[p + "attention.o_norm.weight"].float().view(1, 1, NV, DV)
    on = on * F.silu(gate.float().view(B, T, NV, DV))
    on = on.to(x.dtype).view(B, T, vd)
    return F.linear(on, w[p + "attention.wo.weight"])


def ref_dsa(x, p, w, past=0):
    B, T, _ = x.shape
    q = F.linear(x, w[p + "attention.wq.weight"]).view(B, T, NQ, HD)
    k = F.linear(x, w[p + "attention.wk.weight"]).view(B, T, NKV, HD)
    v = F.linear(x, w[p + "attention.wv.weight"]).view(B, T, NKV, HD)
    ip = p + "attention.indexer."
    qn = ref_ln(x, w[ip + "q_input_norm.weight"], w[ip + "q_input_norm.bias"], IEPS)
    iq = F.linear(qn, w[ip + "wq_b.weight"]).view(B, T, IN_H, IN_HD)
    iw = F.linear(x, w[ip + "weights_proj.weight"])
    ik = ref_ln(F.linear(x, w[ip + "wk.weight"]), w[ip + "k_norm.weight"], w[ip + "k_norm.bias"], IEPS)
    kv_len = T
    ws = (IN_HD ** -0.5) * (IN_H ** -0.5)
    scores = torch.einsum("bthd,bsd->bths", iq.float(), ik.float())
    scores = (scores * iw.float().unsqueeze(-1)).sum(2) * ws
    qpos = torch.arange(T, device=DEV)
    kpos = torch.arange(kv_len, device=DEV)
    scores = scores.masked_fill((kpos[None, :] > qpos[:, None]).unsqueeze(0), float("-inf"))
    kk = min(TOPK_IDX, kv_len)
    sel = scores.topk(kk, dim=-1).indices
    g = NQ // NKV
    ao = torch.zeros(B, T, NQ, HD, device=DEV, dtype=torch.float32)
    for t in range(T):
        idx = sel[:, t]                                  # B,kk
        kg = torch.stack([k[b, idx[b]] for b in range(B)]).float()   # B,kk,NKV,HD
        vg = torch.stack([v[b, idx[b]] for b in range(B)]).float()
        kg = kg.repeat_interleave(g, dim=2)              # B,kk,NQ,HD
        vg = vg.repeat_interleave(g, dim=2)
        aw = torch.einsum("bqh,bsqh->bqs", q[:, t].float(), kg) * (HD ** -0.5)
        valid = idx <= qpos[t]
        aw = aw.masked_fill(~valid.unsqueeze(1), float("-inf"))
        aw = torch.softmax(aw, -1)
        ao[:, t] = torch.einsum("bqs,bsqh->bqh", aw, vg)
    ao = ao.to(x.dtype).view(B, T, NQ * HD)
    return F.linear(ao, w[p + "attention.wo.weight"])


def ref_moe(ffn_in, shortcut, fp, w):
    B, T, _ = ffn_in.shape
    x = ffn_in.view(-1, H)
    sc = shortcut.view(-1, H)
    latent = F.linear(sc, w[fp + "routed_expert_down_proj.weight"])
    logits = F.linear(x.float(), w[fp + "gate.weight"].float())
    scores = torch.sigmoid(logits)
    keys = scores + w[fp + "router_biases"]
    _, sel = torch.topk(keys, TOPK, dim=-1)
    rw = scores.gather(-1, sel)
    rw = (rw / rw.sum(-1, keepdim=True) * RSCALE).to(x.dtype)
    out = torch.zeros(x.shape[0], LATENT, device=DEV, dtype=x.dtype)
    mask = F.one_hot(sel, num_classes=NE).permute(2, 1, 0)
    for e in range(NE):
        idx, tx = torch.where(mask[e])
        if tx.shape[0] == 0:
            continue
        cur = latent[tx]
        h = ref_relu2(F.linear(cur, w[fp + "experts.w1"][e]))
        d = F.linear(h, w[fp + "experts.w2"][e])
        out.index_add_(0, tx, (d * rw[tx, idx, None]).to(out.dtype))
    routed = F.linear(ref_rms(out, w[fp + "routed_expert_norm.weight"]), w[fp + "routed_expert_up_proj.weight"])
    sh = ref_relu2(F.linear(x, w[fp + "shared_experts.w1.weight"]))
    shared = F.linear(sh, w[fp + "shared_experts.w2.weight"])
    return (routed + shared).view(B, T, H)


def reference(ids, w):
    B, T = ids.shape
    emb = F.embedding(ids, w["tok_embeddings.weight"])
    streams = emb.repeat(1, 1, NR)
    for bi in range(4):
        mr = MIXER_RAW[bi]
        p = f"layers.{mr}."
        sc_normed = None
        if FFN[bi] == "moe":
            fr = FFN_RAW[bi]
            fp = f"layers.{fr}."
            sc_mix = ref_mix(streams, w[fp + "shortcut_moe_reader.read_logit"])
            sc_normed = ref_rms(sc_mix, w[fp + "shortcut_moe_pre_norm.weight"])
        attn_normed = ref_rms(ref_mix(streams, w[p + "attention_connection.reader.read_logit"]),
                              w[p + "attention_norm.weight"])
        mo = ref_gdp(attn_normed, p, w) if MIX[bi] == "gdp" else ref_dsa(attn_normed, p, w)
        streams = ref_write(streams, mo, w[p + "attention_connection.writer.write_logit"],
                            w[p + "attention_connection.writer.discount.retention_logit"])
        if FFN[bi] != "none":
            fr = FFN_RAW[bi]
            fp = f"layers.{fr}."
            ffn_normed = ref_rms(ref_mix(streams, w[fp + "ffn_connection.reader.read_logit"]),
                                 w[fp + "ffn_norm.weight"])
            if FFN[bi] == "moe":
                fo = ref_moe(ffn_normed, sc_normed, fp, w)
            else:
                h = ref_relu2(F.linear(ffn_normed, w[fp + "ffn.ffn.w1.weight"]))
                fo = F.linear(h, w[fp + "ffn.ffn.w2.weight"])
            streams = ref_write(streams, fo, w[fp + "ffn_connection.writer.write_logit"],
                                w[fp + "ffn_connection.writer.discount.retention_logit"])
    mix = ref_mix(streams, w["wide_residual_readout.read_logit"])
    out = ref_rms(mix, w["norm.weight"])
    return F.linear(out.float(), w["output.weight"].float())


# --------------------------------------------------------------- fork load

def build_ckpt(w, d):
    from safetensors.torch import save_file
    cfg = {
        "architectures": ["NemoChonkForCausalLM"], "model_type": "nemochonk",
        "hidden_size": H, "num_hidden_layers": 4, "num_attention_heads": NQ,
        "num_key_value_heads": NKV, "head_dim": HD, "intermediate_size": DENSE_INTER,
        "vocab_size": VOCAB, "rms_norm_eps": EPS, "max_position_embeddings": 4096,
        "rope_theta": 10000.0, "tie_word_embeddings": False, "nope": True,
        "layer_types": LAYER_TYPES, "ffn_layer_types": FFN,
        "mixer_sublayer_index": MIXER_RAW, "ffn_sublayer_index": FFN_RAW,
        "linear_num_key_heads": NK, "linear_num_value_heads": NV,
        "linear_key_head_dim": DK, "linear_value_head_dim": DV, "linear_conv_kernel_dim": 4,
        "num_experts": NE, "num_experts_per_tok": TOPK,
        "nemo_householder": HH, "nemo_expert_latent_dim": LATENT, "nemo_expert_hidden_dim": INTER,
        "nemo_routed_scale": RSCALE, "nemo_num_shared_experts": 1, "nemo_clamp_scale": CLAMP,
        "nemo_num_residuals": NR, "nemo_max_forget": MAXF, "nemo_index_topk": TOPK_IDX,
        "nemo_index_heads": IN_H, "nemo_index_head_dim": IN_HD, "nemo_index_norm_eps": IEPS,
        "nemo_fp8_kv": False, "nemo_fp8_indexer": False,
        "nemo_ffn_types": FFN, "nemo_mixer_raw": MIXER_RAW, "nemo_ffn_raw": FFN_RAW,
        "ffn_type": "squared_relu", "squared_relu_tanh_clamp_scale": CLAMP,
    }
    json.dump(cfg, open(os.path.join(d, "config.json"), "w"))
    save_file({k: v.contiguous() for k, v in w.items()}, os.path.join(d, "model.safetensors"))


def main():
    w = make_weights()
    ids = torch.randint(0, VOCAB, (1, SEQ), device=DEV)
    ref_logits = reference(ids, w)

    with tempfile.TemporaryDirectory() as d:
        build_ckpt(w, d)
        from exllamav2.config import ExLlamaV2Config
        from exllamav2.model import ExLlamaV2
        from exllamav2.cache import ExLlamaV2Cache_Nemo
        c = ExLlamaV2Config(); c.model_dir = d
        c.max_seq_len = 4096; c.max_input_len = 4096; c.max_batch_size = 1
        c.prepare()
        m = ExLlamaV2(c)
        m.load()
        cache = ExLlamaV2Cache_Nemo(m, batch_size=1, max_seq_len=4096)
        logits, _ = m.forward(ids.cpu(), cache=cache, return_last_state=True)
        fork_logits = logits.float().to(DEV)

    cos = F.cosine_similarity(ref_logits.flatten().unsqueeze(0),
                              fork_logits.flatten().unsqueeze(0)).item()
    ref_am = ref_logits.argmax(-1)
    fork_am = fork_logits.argmax(-1)
    match = (ref_am == fork_am).float().mean().item()
    rel = (ref_logits - fork_logits).abs().max().item()
    print(f"logits cos={cos:.6f}  argmax_match={match:.3f}  max_abs_diff={rel:.5f}")
    print("ref argmax:", ref_am[0, :12].tolist())
    print("fork argmax:", fork_am[0, :12].tolist())
    ok = cos > 0.999 and match > 0.9
    print("PARITY", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
