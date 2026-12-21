"""
Pre-converter for NemoChonk-Nano-95B-A7B-Preview (Mistral-native consolidated
checkpoint -> BF16 working checkpoint for the EXL2.5 pipeline).

The native checkpoint stores dense weights in BF16 (qscale_weight tensors are
fp8 fake-quant leftovers the reference engine ignores for bf16-target linears)
and the 512 routed experts per MoE layer in MXFP4 (uint8 packed E2M1 + uint8
E8M0 block scales). This script:

  * dequantizes MXFP4 experts to BF16 and stacks them into fused 3D tensors
    (layers.N.experts.w1 / w2, mtp_layers.0.experts.w1 / w2) so the fork's
    f_key slice-read path applies;
  * drops qscale_weight / qscale_act leftovers and the vision tower (text-only
    port, Gemma-4/Muse precedent);
  * keeps every other tensor under its NATIVE key (the fork arch is keyed to
    the Megatron names directly);
  * writes config.json (HF-style fields the fork reads, derived from params.json)
    and a correct safetensors index.

Usage:
  python conversion/convert_nemochonk.py -i <native_ckpt_dir> -o <work_dir>

CPU-only, streams shard-by-shard; peak RAM ~ one MoE layer's fused experts
(~6.5 GB) + one output shard buffer.
"""

import argparse
import json
import os
import re
import struct

import torch
from safetensors import safe_open
from safetensors.torch import save_file


E2M1_LUT = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
     -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32)

VISION_PREFIXES = ("vision_encoder.", "vision_language_adapter.",
                   "patch_merger.", "pre_mm_projector_norm.")

SHARD_BYTES = 8 * 1024 ** 3


def dequant_mxfp4(w: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """w uint8 (N, K/2) packed E2M1 (low nibble = even k), s uint8 (N, K/32)
    E8M0 exponents -> BF16 (N, K). Matches the reference mxfp4 dequant."""
    n, kh = w.shape
    k = kh * 2
    lo = (w & 0x0F).to(torch.long)
    hi = (w >> 4).to(torch.long)
    vals = torch.empty((n, k), dtype=torch.float32)
    vals[:, 0::2] = E2M1_LUT[lo]
    vals[:, 1::2] = E2M1_LUT[hi]
    scale = (s.to(torch.int32) << 23).view(torch.float32)  # 2^(e-127)
    vals = vals.view(n, k // 32, 32) * scale.unsqueeze(-1)
    return vals.view(n, k).to(torch.bfloat16)


def block_map(pattern: str):
    """Return (mixer_raw, ffn_raw, ffn_kind, layer_types) per block."""
    mixer_raw, ffn_raw, ffn_kind, layer_types = [], [], [], []
    for i, ch in enumerate(pattern):
        if ch in "M*":
            mixer_raw.append(i)
            ffn_raw.append(-1)
            ffn_kind.append("none")
            layer_types.append("linear_attention" if ch == "M" else "full_attention")
        elif ch == "E":
            ffn_raw[-1] = mixer_raw[-1]      # MoE tensors live at the mixer index
            ffn_kind[-1] = "moe"
        elif ch == "-":
            ffn_raw[-1] = i                  # dense FFN has its own sublayer index
            ffn_kind[-1] = "dense"
        else:
            raise ValueError(f"bad pattern char {ch!r}")
    return mixer_raw, ffn_raw, ffn_kind, layer_types


def write_config(params: dict, out_dir: str):
    pattern = params["hybrid_layer_pattern"]
    mixer_raw, ffn_raw, ffn_kind, layer_types = block_map(pattern)
    gdp, dsa, moe = params["gdp"], params["dsa"], params["moe"]
    cfg = {
        "architectures": ["NemoChonkForCausalLM"],
        "model_type": "nemochonk",
        "torch_dtype": "bfloat16",
        "hidden_size": params["dim"],
        "num_hidden_layers": len(mixer_raw),
        "num_attention_heads": params["n_heads"],
        "num_key_value_heads": params["n_kv_heads"],
        "head_dim": params["head_dim"],
        "intermediate_size": params["hidden_dim"],
        "vocab_size": params["vocab_size"],
        "rms_norm_eps": params["norm_eps"],
        "max_position_embeddings": min(params["max_position_embeddings"], 131072),
        "rope_theta": params["rope_theta"],
        "tie_word_embeddings": params["tied_embeddings"],
        "nope": True,
        "hybrid_layer_pattern": pattern,
        "layer_types": layer_types,
        "ffn_layer_types": ffn_kind,
        "mixer_sublayer_index": mixer_raw,
        "ffn_sublayer_index": ffn_raw,
        # Top-level fields the fork's config.py already reads (GDN geometry + MoE).
        "linear_num_key_heads": gdp["n_qk_heads"],
        "linear_num_value_heads": gdp["n_v_heads"],
        "linear_key_head_dim": gdp["qk_head_dim"],
        "linear_value_head_dim": gdp["v_head_dim"],
        "linear_conv_kernel_dim": gdp["conv_kernel_size"],
        "num_experts": moe["num_experts"],
        "num_experts_per_tok": moe["num_experts_per_tok"],
        # Nemochonk-specific (read by config.py arch-gated block).
        "nemo_householder": gdp["num_householder"],
        "nemo_expert_latent_dim": moe["expert_latent_dim"],
        "nemo_expert_hidden_dim": moe["expert_hidden_dim"],
        "nemo_routed_scale": moe["routed_scale"],
        "nemo_num_shared_experts": moe["num_shared_experts"],
        "nemo_clamp_scale": params["squared_relu_tanh_clamp_scale"],
        "nemo_num_residuals": params["residual"]["wide_residual"]["num_residuals"],
        "nemo_max_forget": params["residual"]["wide_residual"]["retention"]["max_forget"],
        "nemo_index_topk": dsa["topk"],
        "nemo_index_heads": dsa["n_heads"],
        "nemo_index_head_dim": dsa["head_dim"],
        "nemo_index_norm_eps": dsa["norm_eps"],
        "nemo_fp8_kv": dsa["fp8_kv_cache"],
        "nemo_fp8_indexer": dsa["fp8_indexer"],
        "nemo_ffn_types": ffn_kind,
        "nemo_mixer_raw": mixer_raw,
        "nemo_ffn_raw": ffn_raw,
        "ffn_type": params["ffn_type"],
        "squared_relu_tanh_clamp_scale": params["squared_relu_tanh_clamp_scale"],
        "unemb_logits_in_fp32": params.get("unemb_logits_in_fp32", False),
        "mtp": params.get("mtp"),
    }
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)
    return cfg


class ShardWriter:
    def __init__(self, out_dir: str):
        self.out_dir = out_dir
        self.buf = {}
        self.buf_bytes = 0
        self.file_index = 1
        self.weight_map = {}
        self.total_size = 0

    def add(self, key: str, t: torch.Tensor):
        t = t.contiguous()
        self.buf[key] = t
        self.buf_bytes += t.numel() * t.element_size()
        if self.buf_bytes >= SHARD_BYTES:
            self.flush()

    def flush(self):
        if not self.buf:
            return
        name = f"model-{self.file_index:05d}.safetensors"
        save_file(self.buf, os.path.join(self.out_dir, name))
        for k, t in self.buf.items():
            self.weight_map[k] = name
            self.total_size += t.numel() * t.element_size()
        print(f" -- wrote {name} ({len(self.buf)} tensors, "
              f"{self.buf_bytes / 2**30:.2f} GiB)", flush=True)
        self.buf = {}
        self.buf_bytes = 0
        self.file_index += 1

    def finish(self):
        self.flush()
        n = self.file_index - 1
        # rename to the canonical -of- pattern
        for i in range(1, n + 1):
            old = os.path.join(self.out_dir, f"model-{i:05d}.safetensors")
            new = os.path.join(self.out_dir, f"model-{i:05d}-of-{n:05d}.safetensors")
            os.rename(old, new)
            for k, v in self.weight_map.items():
                if v == f"model-{i:05d}.safetensors":
                    self.weight_map[k] = f"model-{i:05d}-of-{n:05d}.safetensors"
        with open(os.path.join(self.out_dir, "model.safetensors.index.json"), "w") as f:
            json.dump({"metadata": {"total_size": self.total_size},
                       "weight_map": self.weight_map}, f, indent=2)
        print(f" -- index: {len(self.weight_map)} tensors, {n} shards, "
              f"{self.total_size / 2**30:.2f} GiB", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-i", "--input", required=True)
    ap.add_argument("-o", "--output", required=True)
    args = ap.parse_args()

    with open(os.path.join(args.input, "params.json")) as f:
        params = json.load(f)
    os.makedirs(args.output, exist_ok=True)
    cfg = write_config(params, args.output)
    print(f" -- config: {cfg['num_hidden_layers']} blocks, "
          f"{cfg['ffn_layer_types'].count('moe')} MoE, "
          f"{cfg['ffn_layer_types'].count('dense')} dense", flush=True)

    files = sorted(f for f in os.listdir(args.input) if f.endswith(".safetensors"))
    handles = {f: safe_open(os.path.join(args.input, f), framework="pt", device="cpu")
               for f in files}
    key_file = {}
    for f, h in handles.items():
        for k in h.keys():
            key_file[k] = f

    # Group expert tensors by (layer_prefix, proj).
    expert_re = re.compile(r"^(layers\.\d+|mtp_layers\.\d+)\.experts\.(\d+)\.(w[12])\.weight$")
    expert_groups = {}
    passthrough = []
    for k in sorted(key_file):
        if k.endswith(".qscale_weight") or k.endswith(".qscale_act"):
            continue
        if k.startswith(VISION_PREFIXES):
            continue
        m = expert_re.match(k)
        if m:
            expert_groups.setdefault((m.group(1), m.group(3)), {})[int(m.group(2))] = k
        else:
            passthrough.append(k)

    writer = ShardWriter(args.output)

    # Non-expert tensors: copy through (already BF16/F32).
    for k in passthrough:
        t = handles[key_file[k]].get_tensor(k)
        writer.add(k, t)
    print(f" -- passthrough: {len(passthrough)} tensors", flush=True)

    # Experts: dequant + stack per (layer, proj).
    for (prefix, proj), experts in sorted(expert_groups.items()):
        eids = sorted(experts)
        assert eids == list(range(len(eids))), f"non-contiguous experts in {prefix}.{proj}"
        first = handles[key_file[experts[0]]].get_tensor(experts[0])
        n, kh = first.shape
        k = kh * 2
        fused = torch.empty((len(eids), n, k), dtype=torch.bfloat16)
        for e in eids:
            wk = experts[e]
            sk = wk.replace(".weight", ".weight_scale")
            w = handles[key_file[wk]].get_tensor(wk)
            s = handles[key_file[sk]].get_tensor(sk)
            fused[e] = dequant_mxfp4(w, s)
        writer.add(f"{prefix}.experts.{proj}", fused)
        print(f" -- fused {prefix}.experts.{proj} {tuple(fused.shape)}", flush=True)

    writer.finish()

    # Copy tokenizer / non-tensor files.
    import shutil
    for f in os.listdir(args.input):
        src = os.path.join(args.input, f)
        if os.path.isfile(src) and not f.endswith(".safetensors") \
                and f != "params.json" and not f.endswith(".index.json"):
            shutil.copy(src, os.path.join(args.output, f))
    print(" -- done", flush=True)


if __name__ == "__main__":
    main()
