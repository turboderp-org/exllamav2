#!/usr/bin/env python3
"""Surgical fix for the Betta-30B permuted-q/k bug WITHOUT requantization.

The GGUF stored q/k rows in llama.cpp interleaved-RoPE order; the dequant copied
them verbatim, so the compiled EXL2.5 quant carries permuted q/k. Row permutation
commutes with this quant format (groups/Hadamard/AWQ act along K; q_groups and
q_scale_max are K-block metadata; q_invperm is identity), so the fix is a pure
row shuffle of the packed codes + scales:

  q_weight (K/4, N) int32: byte i of word [kw, n] = code(K=4kw+i, N=n)
    -> uint8 view (K/4, N, 4), gather dim1 by the row permutation, repack.
  q_scale (Kgroups, N/8) int32: nibble i of byte = scale code for column 8j+i
    (low nibble first, per-value -1 bias moves with the value)
    -> unpack nibbles (Kgroups, N), gather dim1, repack.
  q_proj is FUSED q+gate, per-head [q(128), gate(128)] rows -> permute only the
  q half of each 256-row head block. k_proj: 2 heads x 128, no fusion.

Also patches the fp16 HF reference dir (plain row gather) and restores canonical
dir names. Every packed tensor is round-trip verified bit-exact before writing.
"""

import json
import os
import shutil
import sys
import torch
from safetensors.torch import load_file, save_file

BASE = "/home/westfox35/exl2work"
QDIR_BAD = os.path.join(BASE, "models/Betta-30B-v1e-EXL25-8U-HAD-AWQ-HB16-BADPERM")
QDIR = os.path.join(BASE, "models/Betta-30B-v1e-EXL25-8U-HAD-AWQ-HB16")
HF_BAD = os.path.join(BASE, "models/Betta-30B-v1e-HF-FP16-BADPERM")
HF = os.path.join(BASE, "models/Betta-30B-v1e-HF-FP16")
WORK_BAD = os.path.join(BASE, "Betta-30B-v1e_compile-BADPERM")
WORK = os.path.join(BASE, "Betta-30B-v1e_compile")
MUSE = os.path.join(BASE, "weights/Muse-Glimmer-1.5-30B")
NLAYERS = 52


def rope_idx(nh, hd=128):
    # out[h*hd + half*(hd//2) + pair] = in[h*hd + pair*2 + half]  (interleaved -> halves)
    return torch.arange(nh * hd).reshape(nh, hd // 2, 2).transpose(1, 2).reshape(-1)


IDX128 = rope_idx(1)
IDX_Q = torch.cat([torch.cat([h * 256 + IDX128, h * 256 + 128 + torch.arange(128)])
                   for h in range(32)])           # fused q+gate, 8192 rows
IDX_K = torch.cat([h * 128 + IDX128 for h in range(2)])  # 256 rows


def inv_of(idx):
    inv = torch.empty_like(idx)
    inv[idx] = torch.arange(idx.numel())
    return inv


def patch_qweight(qw, idx):
    K4, N = qw.shape
    u8 = qw.view(torch.uint8).reshape(K4, N, 4)
    out = u8[:, idx, :].contiguous().reshape(K4, N * 4).view(torch.int32)
    assert torch.equal(out.view(torch.uint8).reshape(K4, N, 4)[:, inv_of(idx), :]
                       .contiguous().reshape(K4, N * 4).view(torch.int32), qw), "q_weight roundtrip"
    return out


def _shuffle_qscale(qs, idx):
    G, N8 = qs.shape
    N = N8 * 8
    b = qs.view(torch.uint8).reshape(G, N // 2)
    codes = torch.stack((b & 0xF, b >> 4), dim=-1).reshape(G, N)
    codes = codes[:, idx].contiguous()
    pairs = codes.reshape(G, N // 2, 2)
    return (pairs[:, :, 0] | (pairs[:, :, 1] << 4)).reshape(G, N // 2).contiguous().view(torch.int32)


def patch_qscale(qs, idx):
    out = _shuffle_qscale(qs, idx)
    assert torch.equal(_shuffle_qscale(out, inv_of(idx)), qs), "q_scale roundtrip"
    return out


def patch_quant():
    # The fork's compile writes a bogus index (source-style keys, wrong shard
    # names); exllamav2 ignores it and scans file headers. Work off the actual
    # shards, then regenerate a correct index.
    import re
    shards = sorted(f for f in os.listdir(QDIR_BAD)
                    if re.fullmatch(r"output-\d+-of-\d+\.safetensors", f))
    assert shards, "no output shards found"
    n = 0
    weight_map = {}
    total_size = 0
    for shard in shards:
        path = os.path.join(QDIR_BAD, shard)
        d = load_file(path)
        patched = 0
        for key in list(d.keys()):
            m = re.fullmatch(r"(model\.language_model\.layers\.\d+\.self_attn\.(q_proj|k_proj))\.q_weight", key)
            if not m:
                continue
            base, role = m.group(1), m.group(2)
            idx = IDX_Q if role == "q_proj" else IDX_K
            nn = 8192 if role == "q_proj" else 256
            qw, qs = d[base + ".q_weight"], d[base + ".q_scale"]
            assert qw.shape[1] == nn, f"{base}: N={qw.shape[1]} expected {nn}"
            assert qs.shape[1] == nn // 8, f"{base}: q_scale {qs.shape}"
            assert d[base + ".q_uniform_bits"].item() == 8
            assert torch.equal(d[base + ".q_invperm"],
                               torch.arange(qw.shape[0] * 4, dtype=torch.int32))
            d[base + ".q_weight"] = patch_qweight(qw, idx)
            d[base + ".q_scale"] = patch_qscale(qs, idx)
            patched += 1
        for k, v in d.items():
            weight_map[k] = shard
            total_size += v.numel() * v.element_size()
        tmp = path + ".tmp"
        save_file(d, tmp)
        os.replace(tmp, path)
        n += patched
        print(f" -- {shard}: {patched} q/k tensors patched", flush=True)
    assert n == 2 * NLAYERS, f"expected {2 * NLAYERS} patched tensors, got {n}"
    with open(os.path.join(QDIR_BAD, "model.safetensors.index.json"), "w") as fp:
        json.dump({"metadata": {"total_size": total_size}, "weight_map": weight_map}, fp, indent=2)
    print(f" == quant: {n} tensors patched in {len(shards)} shards; index regenerated", flush=True)


def patch_hf():
    idx_map = json.load(open(os.path.join(HF_BAD, "model.safetensors.index.json")))["weight_map"]
    touched = {}
    for layer in range(NLAYERS):
        for role, idx in (("q_proj", IDX_Q), ("k_proj", IDX_K)):
            # HF dir has UNFUSED q_proj (4096 rows): pure 32-head permutation
            key = f"model.language_model.layers.{layer}.self_attn.{role}.weight"
            shard = idx_map[key]
            if shard not in touched:
                touched[shard] = load_file(os.path.join(HF_BAD, shard))
            d = touched[shard]
            w = d[key]
            i = torch.cat([h * 128 + IDX128 for h in range(32)]) if role == "q_proj" else IDX_K
            assert w.shape[0] == (4096 if role == "q_proj" else 256)
            d[key] = w[i].contiguous()
    for shard, d in touched.items():
        path = os.path.join(HF_BAD, shard)
        tmp = path + ".tmp"
        save_file(d, tmp)
        os.replace(tmp, path)
    print(f" == HF fp16: q/k patched in {len(touched)} shards", flush=True)

    # tripwire: layer-0 q/k vs Muse HF
    from safetensors import safe_open
    midx = json.load(open(os.path.join(MUSE, "model.safetensors.index.json")))["weight_map"]
    hidx = json.load(open(os.path.join(HF_BAD, "model.safetensors.index.json")))["weight_map"]
    for role in ("q", "k"):
        key = f"model.language_model.layers.0.self_attn.{role}_proj.weight"
        with safe_open(os.path.join(MUSE, midx[key]), framework="pt") as fp:
            m = fp.get_tensor(key).float().flatten().double()
        with safe_open(os.path.join(HF_BAD, hidx[key]), framework="pt") as fp:
            g = fp.get_tensor(key).float().flatten().double()
        c = (g @ m / (g.norm() * m.norm())).item()
        assert c > 0.98, f"{role}_proj cos {c} — permutation wrong"
        print(f" -- HF layer-0 {role}_proj cos vs Muse: {c:.4f}", flush=True)


def main():
    assert os.path.isdir(QDIR_BAD) and os.path.isdir(HF_BAD)
    assert not os.path.exists(QDIR) and not os.path.exists(HF)
    patch_quant()
    patch_hf()
    os.rename(QDIR_BAD, QDIR)
    os.rename(HF_BAD, HF)
    if os.path.isdir(WORK):
        os.rename(WORK, WORK_BAD)
    print(" == renamed to canonical paths; broken work dir kept as", WORK_BAD, flush=True)
    print(" == DONE", flush=True)


if __name__ == "__main__":
    main()