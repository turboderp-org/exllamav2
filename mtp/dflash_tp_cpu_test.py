"""GPU-free CPU layout test for the TP-sharded DFlash2 drafter (EXL2_DFLASH_TP).

Verifies the weight-shard math in dflash_drafter._dflash_tp_build_shards: column-
parallel (q/k/v/gate/up split N), row-parallel (o/down split K, group-aligned packed
offsets), head-aligned fused_kv (local kv heads of every layer), and replicated fc.
The shards are exact slices of the FULL quantized weight, so dequantizing the shards
and reassembling must reproduce the full dequantized matmul EXACTLY (col/row) or the
full dequantized weight (fused_kv head permutation). No GPU / compiled kernel needed
(weight_quant helpers are pure torch).

Run: cd ~/exl2work && venv/bin/python exllamav2-Fork/mtp/dflash_tp_cpu_test.py
"""
import os
import sys
import types

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from exllamav2.weight_quant import (quantize_int4, int4_group_for,
                                    quantize_int8, int8_group_for,
                                    quantize_q6, q6_group_for,
                                    dequant_int4, dequant_int8, dequant_q6)
from exllamav2.dflash_drafter import (_dflash_tp_build_shards, _dtp_logical_K,
                                      _DFlashLayer)

PASS = 0
FAIL = 0


def check(name, cond):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  PASS {name}")
    else:
        FAIL += 1
        print(f"  FAIL {name}")


def quant(w, mode):
    K = w.shape[1]
    if mode == "int4":
        g = int4_group_for(K)
        q, s = quantize_int4(w, g)
        return q, s, g, 4
    if mode == "int8":
        g = int8_group_for(K)
        q, s = quantize_int8(w, g)
        return q, s, g, 8
    g = q6_group_for(K)
    q, s = quantize_q6(w, g)
    return q, s, g, 6


def dequant(q, s, g, bits):
    if bits == 4:
        return dequant_int4(q, s, g)
    if bits == 8:
        return dequant_int8(q, s, g)
    return dequant_q6(q, s, g)


def build_fake(H, nq, nkv, hd, inter, L, mode):
    """A minimal drafter-like object carrying full quantized weights + _wq metadata."""
    torch.manual_seed(0)
    d = types.SimpleNamespace()
    d.hidden_size = H
    d.num_q_heads = nq
    d.num_kv_heads = nkv
    d.head_dim = hd
    d.num_hidden_layers = L
    d._wq = {}

    def reg(w):
        q, s, g, b = quant(w, mode)
        d._wq[id(w)] = (q, s, g, b)
        return w

    d.fc = reg(torch.randn(H, 5 * H, dtype=torch.half) * 0.02)
    layers = []
    kv_rows = []
    for li in range(L):
        q_proj = reg(torch.randn(nq * hd, H, dtype=torch.half) * 0.02)
        k_proj = reg(torch.randn(nkv * hd, H, dtype=torch.half) * 0.02)
        v_proj = reg(torch.randn(nkv * hd, H, dtype=torch.half) * 0.02)
        o_proj = reg(torch.randn(H, nq * hd, dtype=torch.half) * 0.02)
        gate = reg(torch.randn(inter, H, dtype=torch.half) * 0.02)
        up = reg(torch.randn(inter, H, dtype=torch.half) * 0.02)
        down = reg(torch.randn(H, inter, dtype=torch.half) * 0.02)
        kv_rows += [k_proj, v_proj]
        layers.append(_DFlashLayer(
            layer_idx=li, is_full=False,
            input_ln=torch.ones(H, dtype=torch.half),
            q_proj=q_proj, k_proj=k_proj, v_proj=v_proj, o_proj=o_proj,
            q_norm=torch.ones(nq, hd, dtype=torch.half),
            k_norm=torch.ones(nkv, hd, dtype=torch.half),
            post_attn_ln=torch.ones(H, dtype=torch.half),
            gate=gate, up=up, down=down))
    d.layers = layers
    d.fused_kv = torch.cat(kv_rows, dim=0)
    fq, fs, fg, fb = quant(d.fused_kv, mode)
    d._wq[id(d.fused_kv)] = (fq, fs, fg, fb)
    # replicated payload (values irrelevant to the shard math; just present)
    d.hidden_norm = torch.ones(H, dtype=torch.half)
    d.final_norm = torch.ones(H, dtype=torch.half)
    d.attn_conv_base = [torch.ones(2, 2, H, dtype=torch.half) for _ in range(L)]
    d.attn_conv_proj = [torch.ones(2 * 2 * (H // 16), H, dtype=torch.half) for _ in range(L)]
    d.mlp_conv_base = [torch.ones(2, 2, H, dtype=torch.half) for _ in range(L)]
    d.mlp_conv_proj = [torch.ones(2 * 2 * (H // 16), H, dtype=torch.half) for _ in range(L)]
    d.sel_hidden_proj = torch.ones(256, H, dtype=torch.half)
    d.sel_pred_codebook = torch.ones(100, 256, dtype=torch.half)
    d.sel_succ_codebook = torch.ones(100, 256, dtype=torch.half)
    d._sin = torch.ones(1, 1, 64, hd, dtype=torch.half)
    d._cos = torch.ones(1, 1, 64, hd, dtype=torch.half)
    return d


def run_mode(mode, H=512, nq=16, nkv=8, hd=32, inter=1024, L=2, world=4):
    print(f"[{mode}] H={H} nq={nq} nkv={nkv} hd={hd} inter={inter} L={L} world={world}")
    d = build_fake(H, nq, nkv, hd, inter, L, mode)
    shards, repl = _dflash_tp_build_shards(d, world)
    nq_loc, nkv_loc = nq // world, nkv // world
    x = torch.randn(3, H, dtype=torch.half) * 0.5

    # fc replicated full on every rank.
    fc_full = dequant(*d._wq[id(d.fc)])
    for r in range(world):
        fc_r = dequant(*shards[r]["fc"])
        check(f"fc replicated rank{r}", torch.equal(fc_r, fc_full))

    # column-parallel keys: concat shard outputs along N == full output.
    for li in range(L):
        layer = d.layers[li]
        for attr, short in (("q_proj", "q"), ("k_proj", "k"), ("v_proj", "v"),
                            ("gate", "gate"), ("up", "up")):
            w = getattr(layer, attr)
            full = dequant(*d._wq[id(w)])
            y_full = x @ full.t()
            parts = [x @ dequant(*shards[r][f"{li}.{short}"]).t() for r in range(world)]
            y_cat = torch.cat(parts, dim=-1)
            check(f"{li}.{short} col concat", torch.equal(y_cat, y_full))

    # row-parallel keys: each shard dequantizes EXACTLY to its K-slice of the full
    # weight, and the sum of K-slice partials matches the full output. The input
    # width is the weight's K (nq*hd for o_proj, inter for down) -- NOT H. fp16
    # partial-sum accumulation order differs from one big matmul, so the output
    # check is tolerant; the slice check is exact.
    for li in range(L):
        layer = d.layers[li]
        for attr, short in (("o_proj", "o"), ("down", "down")):
            w = getattr(layer, attr)
            full = dequant(*d._wq[id(w)])
            K = full.shape[1]
            xr = torch.randn(3, K, dtype=torch.half) * 0.5
            y_full = xr @ full.t()
            acc = torch.zeros_like(y_full)
            for r in range(world):
                ka, kb = K * r // world, K * (r + 1) // world
                wr = dequant(*shards[r][f"{li}.{short}"])
                check(f"{li}.{short} row K-width rank{r}", wr.shape[1] == kb - ka)
                check(f"{li}.{short} row exact K-slice rank{r}", torch.equal(wr, full[:, ka:kb]))
                acc = acc + xr[:, ka:kb] @ wr.t()
            check(f"{li}.{short} row sum", torch.allclose(acc, y_full, atol=2e-2, rtol=2e-2))

    # fused_kv head-aligned: reassemble shard rows into the full row order, compare.
    fk_full = dequant(*d._wq[id(d.fused_kv)])           # (L*2*nkv*hd, H)
    reassembled = torch.zeros_like(fk_full)
    for r in range(world):
        shard_r = dequant(*shards[r]["fused_kv"])        # (L*2*nkv_loc*hd, H)
        # shard row order: per layer [K local heads, V local heads]
        pos = 0
        for li in range(L):
            kbase = li * 2 * nkv * hd
            vbase = kbase + nkv * hd
            for hh, h in enumerate(range(r * nkv_loc, (r + 1) * nkv_loc)):
                reassembled[kbase + h * hd: kbase + (h + 1) * hd] = shard_r[pos:pos + hd]
                pos += hd
            for hh, h in enumerate(range(r * nkv_loc, (r + 1) * nkv_loc)):
                reassembled[vbase + h * hd: vbase + (h + 1) * hd] = shard_r[pos:pos + hd]
                pos += hd
        check(f"fused_kv shard rank{r} row count", pos == shard_r.shape[0])
    check("fused_kv head-aligned reassemble", torch.equal(reassembled, fk_full))

    # fused_kv shard output viewed (rows, L, 2, nkv_loc, hd) matches the full slice.
    y_full = x @ fk_full.t()                             # (3, L*2*nkv*hd)
    y_full_v = y_full.view(3, L, 2, nkv, hd)
    for r in range(world):
        yr = x @ dequant(*shards[r]["fused_kv"]).t()
        yr_v = yr.view(3, L, 2, nkv_loc, hd)
        expect = y_full_v[:, :, :, r * nkv_loc:(r + 1) * nkv_loc, :]
        check(f"fused_kv shard output rank{r}", torch.equal(yr_v, expect))


if __name__ == "__main__":
    for mode in ("int4", "int8", "q6"):
        run_mode(mode)
    # uneven world (nq/nkv not divisible) is gated out in setup_tp; here use world=2
    # with nq=8/nkv=4 -> nq_loc=4/nkv_loc=2 (still even) to exercise a second geometry.
    run_mode("int4", H=256, nq=8, nkv=4, hd=32, inter=512, L=3, world=2)
    print(f"\n{PASS} passed, {FAIL} failed")
    sys.exit(1 if FAIL else 0)