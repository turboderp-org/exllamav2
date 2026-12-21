"""
Build a NemoChonk-Nano vision mmproj artifact from the native Mistral checkpoint.

Extracts ONLY the vision tower + multimodal projector (the text model is never
touched) into a separate mmproj-style directory:

    <output>/mmproj.safetensors   bf16 vision weights (native keys)
    <output>/mmproj_config.json   vision config + text hidden + image token ids

The NemoVisionContainer (backends/vision) quantizes these at load time
(vision_weights fp16/int8/q6/int4) and injects soft tokens via the generic
set_mm_embeddings path, like a GGUF mmproj alongside the text model.

Usage:
    python convert_nemochonk_vision.py -i <native_ckpt_dir> -o <mmproj_out_dir>
"""
import argparse
import json
import pathlib

import torch
from safetensors import safe_open
from safetensors.torch import save_file

VISION_PREFIXES = ("vision_encoder.", "patch_merger.", "pre_mm_projector_norm.",
                   "vision_language_adapter.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-i", "--input", required=True)
    ap.add_argument("-o", "--output", required=True)
    args = ap.parse_args()

    model_dir = pathlib.Path(args.input)
    out_dir = pathlib.Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    params = json.loads((model_dir / "params.json").read_text())
    vc = params["vision_encoder"]
    text_hidden = params["dim"]

    files = sorted(f for f in model_dir.iterdir() if f.suffix == ".safetensors")
    out = {}
    for f in files:
        with safe_open(str(f), framework="pt") as fh:
            for k in fh.keys():
                if k.startswith(VISION_PREFIXES):
                    out[k] = fh.get_tensor(k).to(torch.bfloat16).contiguous()
    if not out:
        raise SystemExit("No vision tensors found in checkpoint.")

    save_file(out, str(out_dir / "mmproj.safetensors"))

    meta = {
        "model_type": "nemochonk_vision_mmproj",
        "arch": "pixtral",
        "vision_config": vc,
        "text_hidden_size": text_hidden,
        "image_token_id": vc.get("image_token_id", 10),
        "image_break_token_id": vc.get("image_break_token_id", 12),
        "image_end_token_id": vc.get("image_end_token_id", 13),
        "patch_size": vc["patch_size"],
        "spatial_merge_size": vc["spatial_merge_size"],
        "image_size": vc["image_size"],
        "max_image_size": vc["max_image_size"],
        "mm_projector_id": vc["mm_projector_id"],
        "add_pre_mm_projector_layer_norm": vc.get("add_pre_mm_projector_layer_norm", True),
        "projector_gelu_tanh_approximate": vc.get("projector_gelu_tanh_approximate", True),
    }
    (out_dir / "mmproj_config.json").write_text(json.dumps(meta, indent=2))

    n_params = sum(t.numel() for t in out.values())
    print(f"Wrote {len(out)} tensors ({n_params/1e6:.1f}M params, bf16) to {out_dir}")
    print(f"  vision hidden {vc['hidden_size']}, {vc['num_hidden_layers']} layers, "
          f"patch {vc['patch_size']}, spatial_merge {vc['spatial_merge_size']}, "
          f"projector -> {text_hidden}")


if __name__ == "__main__":
    main()
