"""Repair a bogus model.safetensors.index.json in place from the ACTUAL shards.

The pre-fix compile_full path copied the source HF index verbatim (original fp16
keys + original shard count), which does not match the compiled output. This
rebuilds the index exactly as conversion/compile.py now does: every quantized key
mapped to its real output-* shard, total_size = sum of tensor bytes. Backs up the
old index to *.bogus-bak before overwriting.
"""
import glob, json, os, struct, sys

_DT_ESZ = {"F16": 2, "BF16": 2, "F32": 4, "I8": 1, "U8": 1,
           "I16": 2, "I32": 4, "I64": 8, "F8_E4M3": 1, "F8_E5M2": 1}


def shard_header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n))


def main(model_dir):
    shards = sorted(glob.glob(os.path.join(model_dir, "*.safetensors")))
    assert shards, f"no safetensors in {model_dir}"
    num_files = len(shards)
    weight_map = {}
    total_size = 0
    for i, sh in enumerate(shards):
        name = "output.safetensors" if num_files == 1 else \
            f"output-{i + 1:05}-of-{num_files:05}.safetensors"
        assert os.path.basename(sh) == name, f"unexpected shard name {sh} (want {name})"
        hdr = shard_header(sh)
        for k, v in hdr.items():
            if k == "__metadata__":
                continue
            assert k not in weight_map, f"duplicate key {k}"
            weight_map[k] = name
            n = 1
            for s in v["shape"]:
                n *= s
            total_size += n * _DT_ESZ[v["dtype"]]

    idx_path = os.path.join(model_dir, "model.safetensors.index.json")
    if os.path.exists(idx_path):
        bak = idx_path + ".bogus-bak"
        if not os.path.exists(bak):
            os.replace(idx_path, bak)
            print(f"backed up old index -> {bak}")
    with open(idx_path, "w", encoding="utf8") as f:
        json.dump({"metadata": {"total_size": total_size}, "weight_map": weight_map},
                  f, indent=2)
    print(f"WROTE {idx_path}: {len(weight_map)} tensors, {num_files} shards, "
          f"total_size={total_size} bytes")


if __name__ == "__main__":
    main(sys.argv[1])
