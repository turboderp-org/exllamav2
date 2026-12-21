"""GPU-free verification of the compile.py index fix.

Reads the ACTUAL compiled shards of a model, rebuilds the weight_map exactly as
conversion/compile.py now does (key -> output shard filename, total_size), and
asserts the result is a correct bijection with the tensors really stored on disk.
Also reports whether the model's existing model.safetensors.index.json is bogus
(the pre-fix bug: copied source HF index with wrong shard names / fp16 keys).
"""
import glob, json, os, struct, sys


def shard_keys(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
    return {k: v for k, v in hdr.items() if k != "__metadata__"}


def main(model_dir):
    shards = sorted(glob.glob(os.path.join(model_dir, "*.safetensors")))
    assert shards, f"no safetensors in {model_dir}"
    num_files = len(shards)

    # Rebuild weight_map the way compile.py does after renaming temp shards.
    weight_map = {}
    total_size = 0
    for i, sh in enumerate(shards):
        if num_files == 1:
            name = "output.safetensors"
        else:
            name = f"output-{i + 1:05}-of-{num_files:05}.safetensors"
        assert os.path.basename(sh) == name, f"shard name mismatch {sh} vs {name}"
        hdr = shard_keys(sh)
        for k, v in hdr.items():
            assert k not in weight_map, f"duplicate key {k}"
            weight_map[k] = name
            shape = v["shape"]
            n = 1
            for s in shape:
                n *= s
            dt = v["dtype"]
            esz = {"F16": 2, "F32": 4, "I8": 1, "U8": 1, "I16": 2, "I32": 4, "I64": 8, "BF16": 2}[dt]
            total_size += n * esz

    # Every tensor on disk is mapped, and every mapped shard exists.
    disk_keys = set()
    for sh in shards:
        disk_keys |= set(shard_keys(sh).keys())
    assert set(weight_map) == disk_keys, "weight_map != union of shard tensors"
    assert set(weight_map.values()) <= {os.path.basename(s) for s in shards}

    print(f"REBUILT index OK: {len(weight_map)} tensors, {num_files} shards, "
          f"total_size={total_size} bytes")

    # Compare against the existing (possibly bogus) index.
    idx_path = os.path.join(model_dir, "model.safetensors.index.json")
    if os.path.exists(idx_path):
        old = json.load(open(idx_path))
        old_wm = old.get("weight_map", {})
        old_shards = sorted(set(old_wm.values()))
        bogus = (set(old_wm) != disk_keys) or (set(old_shards) != {os.path.basename(s) for s in shards})
        print(f"EXISTING index: {len(old_wm)} keys, shards={old_shards[:3]}... "
              f"-> {'BOGUS (pre-fix bug)' if bogus else 'already correct'}")
    else:
        print("EXISTING index: absent")


if __name__ == "__main__":
    main(sys.argv[1])
