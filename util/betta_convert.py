#!/usr/bin/env python3
"""Betta-30B-v1e Q8_0 GGUF -> EXL2.5 8.0 bpw (uniform 8-bit + Hadamard + AWQ, fp16 head).

Betta is a muse-glimmer merge; transformers' GGUF loader does not know that arch,
so step 1 is a custom Q8_0 dequant into the MuseGlimmer HF text layout (verified
against weights/Muse-Glimmer-1.5-30B):
  * per-layer norms: GGUF stores w+1 -> subtract 1 (reader docstring + exact
    layer-0 match vs the Muse HF checkpoint)
  * final norm: stored verbatim (bit-identical to Muse HF)
  * attn_q_norm (=3.87) / attn_k_norm (=1.0): materialized scale factors, dropped;
    the fork applies qk_scale_factor 3.87 from config with scaleless QK norms
  * tokenizer: verified 100% identical to Muse (202048 tokens / 439802 merges);
    chat template: Betta's own (reasoning_effort default 'medium' vs Muse 'xhigh')

Steps 2/3: convert.py measurement (-om) + compile (-m) at -b 8.0 -x25u 8,
built-in standard calibration (no -c; same as every prior rig quant).

8.0 chosen over 6.0 for least conversion loss: Q8_0 source is 8.5 bpw effective;
8U+HAD+AWQ preserves it, 6U would add ~4x coarser quantization steps.

Run: ~/exl2work/venv/bin/python ~/exl2work/betta_convert.py [--dequant-only]
Resumable: dequant skips when the HF dir is complete; convert.py resumes its job.
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys

BASE = "/home/westfox35/exl2work"
FORK = os.path.join(BASE, "exllamav2-Fork")
VENV_PY = os.path.join(BASE, "venv/bin/python")
GGUF = os.path.join(BASE, "GGUF/Betta-30B-v1e-Q8_0.gguf")
MUSE = os.path.join(BASE, "weights/Muse-Glimmer-1.5-30B")
NAME = "Betta-30B-v1e"
HF = os.path.join(BASE, "models", NAME + "-HF-FP16")
WORK = os.path.join(BASE, NAME + "_work")
# Compile MUST use a fresh work dir: the -om measurement pass leaves job_new.json
# progress="finished", and convert.py exits rc=0 ("Job is already finished") when
# resumed — a false success if the compile pass shares the measurement work dir.
WORK_COMPILE = os.path.join(BASE, NAME + "_compile2")
MEAS = os.path.join(BASE, "measurements", NAME + "-EXL25-Measurement.json")
OUT = os.path.join(BASE, "models", NAME + "-EXL25-8U-HAD-AWQ-HB16")
MARKER = os.path.join(HF, "DEQUANT_DONE.json")

BITS = "8.0"
UBITS = "8"
GSIZE = "128"
HB = "16"
DEVICES = "0,1,2,3"

L = "model.language_model.layers."
# gguf suffix -> (hf suffix, kind); kind: q8 = 2-D weight, q8pq/q8pk = q8 + inverse
# llama.cpp RoPE permute (32 q heads / 2 kv heads), nc = centered norm (-1),
# np = plain norm (verbatim), drop = materialized scale factor (scaleless in HF)
BLK_MAP = {
    "attn_norm.weight":           ("input_layernorm.weight", "nc"),
    "post_attention_norm.weight": ("post_attention_layernorm.weight", "nc"),
    "ffn_norm.weight":            ("pre_feedforward_layernorm.weight", "nc"),
    "post_ffw_norm.weight":       ("post_feedforward_layernorm.weight", "nc"),
    "attn_q.weight":              ("self_attn.q_proj.weight", "q8pq"),
    "attn_k.weight":              ("self_attn.k_proj.weight", "q8pk"),
    "attn_v.weight":              ("self_attn.v_proj.weight", "q8"),
    "attn_output.weight":         ("self_attn.o_proj.weight", "q8"),
    "attn_gate.weight":           ("self_attn.gate_proj.weight", "q8"),
    "ffn_gate.weight":            ("mlp.gate_proj.weight", "q8"),
    "ffn_up.weight":              ("mlp.up_proj.weight", "q8"),
    "ffn_down.weight":            ("mlp.down_proj.weight", "q8"),
    "attn_q_norm.weight":         (None, "drop"),
    "attn_k_norm.weight":         (None, "drop"),
}
TOP_MAP = {
    "token_embd.weight":  ("model.language_model.embed_tokens.weight", "q8"),
    "output.weight":      ("lm_head.weight", "q8"),
    "output_norm.weight": ("model.language_model.norm.weight", "np"),
}


def unpermute_rope(w, n_heads, hd=128):
    # GGUF q/k rows are in llama.cpp interleaved-RoPE order; HF/fork use NEOX halves.
    # Inverse of convert_hf_to_gguf's permute. Verified: unpermute(Betta) vs Muse HF
    # cos 0.9990 (q) / 0.9991 (k); raw cos ~0.01. v/o/mlp are NOT permuted.
    return w.reshape(n_heads, hd // 2, 2, w.shape[-1]).transpose(1, 2).reshape(w.shape)


def hf_name(gguf_name):
    if gguf_name in TOP_MAP:
        return TOP_MAP[gguf_name]
    m = re.fullmatch(r"blk\.(\d+)\.(.+)", gguf_name)
    if m and m.group(2) in BLK_MAP:
        suf, kind = BLK_MAP[m.group(2)]
        return (L + m.group(1) + "." + suf, kind) if suf else (None, kind)
    raise KeyError(f"unmapped GGUF tensor: {gguf_name}")


def dequant():
    import torch
    from safetensors.torch import save_file
    from transformers.integrations.gguf.reader import GgufHeader, read_gguf_metadata

    torch.set_num_threads(16)
    h = GgufHeader.from_file(GGUF)
    f = open(GGUF, "rb")

    os.makedirs(HF, exist_ok=True)
    shard_tensors = {}
    shard_bytes = 0
    shard_no = 0
    weight_map = {}
    total_bytes = 0
    n_mapped = 0
    n_dropped = 0
    shards = []

    def flush():
        nonlocal shard_tensors, shard_bytes, shard_no
        if not shard_tensors:
            return
        shard_no += 1
        fn = f"model-{shard_no:05d}.safetensors"
        save_file(shard_tensors, os.path.join(HF, fn), metadata={"format": "pt"})
        for k in shard_tensors:
            weight_map[k] = fn
        shards.append(fn)
        print(f" -- wrote {fn} ({len(shard_tensors)} tensors, {shard_bytes / 1e9:.2f} GB)", flush=True)
        shard_tensors = {}
        shard_bytes = 0

    for t in h.tensors:
        name, kind = hf_name(t.name)
        if kind == "drop":
            n_dropped += 1
            continue
        rows, cols = t.shape[2], t.shape[3]
        f.seek(h.data_start + t.offset)
        raw = f.read(t.nbytes)
        assert len(raw) == t.nbytes
        if kind in ("q8", "q8pq", "q8pk"):
            assert t.ggml_type == 8, f"{t.name}: expected Q8_0, got {t.ggml_type}"
            assert cols % 32 == 0
            blk = torch.frombuffer(bytearray(raw), dtype=torch.uint8).reshape(-1, 34)
            d = blk[:, :2].contiguous().view(torch.float16).float()
            qs = blk[:, 2:].contiguous().view(torch.int8).float()
            w = (d * qs).reshape(rows, cols)
            if kind == "q8pq":
                w = unpermute_rope(w, 32)
            elif kind == "q8pk":
                w = unpermute_rope(w, 2)
            w = w.half()
        else:
            assert t.ggml_type == 0, f"{t.name}: expected F32, got {t.ggml_type}"
            w = torch.frombuffer(bytearray(raw), dtype=torch.float32).reshape(cols)
            if kind == "nc":
                w = w - 1.0
            w = w.half()
        assert torch.isfinite(w).all(), f"{t.name}: non-finite values after dequant"
        shard_tensors[name] = w
        nb = w.numel() * 2
        shard_bytes += nb
        total_bytes += nb
        n_mapped += 1
        if shard_bytes >= 8e9:
            flush()
    flush()
    f.close()

    assert n_mapped == 627, f"expected 627 mapped tensors, got {n_mapped}"
    assert n_dropped == 104, f"expected 104 dropped q/k norms, got {n_dropped}"

    index = {"metadata": {"total_size": total_bytes}, "weight_map": weight_map}
    with open(os.path.join(HF, "model.safetensors.index.json"), "w") as fp:
        json.dump(index, fp, indent=2)

    # Config + tokenizer: Muse reference (text hyperparams verified identical to the
    # GGUF metadata; tokenizer verified token-for-token identical). Betta's own chat
    # template (reasoning_effort default differs).
    for fn in ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json"):
        shutil.copyfile(os.path.join(MUSE, fn), os.path.join(HF, fn))
    cfg_path = os.path.join(HF, "config.json")
    cfg = json.load(open(cfg_path))
    cfg["dtype"] = "float16"
    with open(cfg_path, "w") as fp:
        json.dump(cfg, fp, indent=2)
    meta, _ = read_gguf_metadata(GGUF)
    tpl = meta["tokenizer.chat_template"]
    with open(os.path.join(HF, "chat_template.jinja"), "w") as fp:
        fp.write(tpl)
    tc_path = os.path.join(HF, "tokenizer_config.json")
    tc = json.load(open(tc_path))
    if "chat_template" in tc:
        tc["chat_template"] = tpl
        with open(tc_path, "w") as fp:
            json.dump(tc, fp, indent=2, ensure_ascii=False)

    # Tripwire: layer-0 input_layernorm must equal the Muse HF value exactly
    # (Betta's layer-0 norms are bit-identical to Muse's; catches any convention drift).
    from safetensors import safe_open
    midx = json.load(open(os.path.join(MUSE, "model.safetensors.index.json")))["weight_map"]
    key = "model.language_model.layers.0.input_layernorm.weight"
    with safe_open(os.path.join(MUSE, midx[key]), framework="pt") as fp:
        ref = fp.get_tensor(key).float()
    with safe_open(os.path.join(HF, weight_map[key]), framework="pt") as fp:
        got = fp.get_tensor(key).float()
    # atol 1e-6: bf16->fp16 is exact except subnormal-range tiny values (<=3e-8);
    # a convention error (missing/extra +1) would show O(1) differences.
    diff = (ref - got).abs().max().item()
    assert diff < 1e-6, f"layer-0 norm mismatch vs Muse HF (max diff {diff}) — convention wrong"
    print(f" -- layer-0 norm tripwire: match vs Muse HF (max diff {diff:.2e})", flush=True)

    # q/k RoPE-layout tripwire: unpermuted Betta q/k must correlate with Muse HF
    # (cos ~0.999; raw permuted layout gives ~0.01). Catches layout regressions.
    for role in ("q", "k"):
        key = f"model.language_model.layers.0.self_attn.{role}_proj.weight"
        with safe_open(os.path.join(MUSE, midx[key]), framework="pt") as fp:
            m = fp.get_tensor(key).float().flatten().double()
        with safe_open(os.path.join(HF, weight_map[key]), framework="pt") as fp:
            g = fp.get_tensor(key).float().flatten().double()
        c = (g @ m / (g.norm() * m.norm())).item()
        assert c > 0.98, f"layer-0 {role}_proj cos {c:.4f} vs Muse — RoPE layout wrong"
        print(f" -- layer-0 {role}_proj tripwire: cos {c:.4f} vs Muse HF", flush=True)

    with open(MARKER, "w") as fp:
        json.dump({"tensors": n_mapped, "dropped": n_dropped, "total_bytes": total_bytes,
                   "shards": shards}, fp, indent=2)
    print(f" == Dequant done: {n_mapped} tensors, {total_bytes / 1e9:.2f} GB fp16 -> {HF}", flush=True)


def dequant_done():
    if not os.path.isfile(MARKER):
        return False
    idx = os.path.join(HF, "model.safetensors.index.json")
    if not os.path.isfile(idx):
        return False
    wm = json.load(open(idx))["weight_map"]
    return len(wm) == 627 and all(os.path.isfile(os.path.join(HF, s)) for s in set(wm.values()))


def run_convert(extra, tag, work=WORK):
    fmt = ["-b", BITS, "-hb", HB, "-x25u", UBITS, "-x25g", GSIZE,
           "-x25h", "-x25a", "-d", DEVICES, "-crs", "off"]
    cmd = [VENV_PY, "convert.py", "-i", HF, "-o", work] + extra + fmt
    print(" == " + " ".join(cmd), flush=True)
    env = dict(os.environ)
    env["PATH"] = "/usr/local/cuda/bin:" + env.get("PATH", "")
    rc = subprocess.call(cmd, cwd=FORK, env=env)
    if rc != 0:
        sys.exit(f" !! convert.py {tag} failed (rc={rc}); re-run to resume the work dir")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dequant-only", action="store_true")
    args = p.parse_args()

    if dequant_done():
        print(f" == HF dir complete, skipping dequant: {HF}", flush=True)
    else:
        dequant()
    if args.dequant_only:
        return

    os.makedirs(os.path.dirname(MEAS), exist_ok=True)
    if os.path.isfile(MEAS) and os.path.getsize(MEAS) > 1000:
        print(f" == Reusing measurement: {MEAS}", flush=True)
    else:
        run_convert(["-om", MEAS, "-mr", "16", "-ml", "2048"], "measurement")
        if not os.path.isfile(MEAS):
            sys.exit(" !! measurement pass finished but no measurement file written")
        print(f" == Measurement saved: {MEAS} ({os.path.getsize(MEAS) / 1e6:.2f} MB)", flush=True)

    run_convert(["-m", MEAS, "-r", "100", "-l", "2048", "-cf", OUT], "compile", work=WORK_COMPILE)
    # rc=0 alone is not proof (convert.py exits 0 on "Job is already finished"):
    # verify the compiled model actually exists.
    if not (os.path.isdir(OUT) and os.path.isfile(os.path.join(OUT, "config.json"))
            and any(f.endswith(".safetensors") for f in os.listdir(OUT))):
        sys.exit(f" !! compile returned 0 but {OUT} is not populated — inspect the log")
    print(f" == Done. Compiled model: {OUT}", flush=True)
    print(" == Check the final calibration perplexity in the log above before serving.", flush=True)


if __name__ == "__main__":
    main()