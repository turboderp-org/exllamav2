#!/usr/bin/env python3
"""CPU test: page-aware paged-pool cold offload pack/restore (V2 fix).

Proves tp_mp._pack_row_offload / _restore_row_offload handle
ExLlamaV2Cache_Paged correctly: K/V is gathered through the slot's page
tables (full: absolute [0, pos); SWA: ring-relative [0, pos - wb)), NOT
read as key_states[l][row] (physical page `row`). Sequence:

  1. Write position-tagged K/V (tag == absolute position) into a CPU
     ExLlamaV2Cache_Paged via the real write_kv path, rotating the SWA
     ring so wb > 0 and the page tables are non-trivial.
  2. Pack slot -> flat + meta via _pack_row_offload (ctx dict).
  3. Zero every arena tensor (simulate reset / other tenant reuse).
  4. Restore full position via _restore_row_offload (entry_id set, so the
     paged restore binds a fresh lineage) and verify every tag through
     the page tables.
  5. Truncated restore to p < pos: full layers keep [0, p), SWA keeps
     ring-relative [0, p - wb); verify.
  6. Meta sanity: all blocks are "pg" kind, byte total matches geometry.

CPU-only. Run (from exllamav2-Fork):
  CUDA_VISIBLE_DEVICES= ~/exl2work/venv/bin/python test_paged_cold_offload.py
"""
from __future__ import annotations

import os
import sys
from types import SimpleNamespace

os.environ.setdefault("EXL2_TP_HEADROOM_GUARD", "0")
os.environ.pop("EXL2_KV", None)
os.environ.pop("EXL2_KV_SWA", None)
os.environ.pop("EXL2_KV_INT8", None)

import torch  # noqa: E402

# _pack/_restore call torch.cuda.synchronize() (ordering only); shim on CPU.
try:
    torch.cuda.synchronize()
except Exception:
    torch.cuda.synchronize = lambda *a, **k: None

sys.path.insert(0, ".")
from exllamav2.cache import ExLlamaV2Cache_Paged  # noqa: E402
from exllamav2.tp_mp import _pack_row_offload, _restore_row_offload  # noqa: E402

PAGE = 128
SW = 2048
RING = 4096
KVP_HD = (2, 32)
SLOT = 1
NLAY = 4  # 0,2 full; 1,3 SWA


class StubModel:
    def __init__(self):
        cfg = SimpleNamespace(
            sliding_window=SW, sliding_window_overp=None,
            max_input_len=2048, max_seq_len=16384,
            num_hidden_layers=NLAY, num_key_value_heads=KVP_HD[0],
            head_dim=KVP_HD[1], use_qk_norm=False,
            attn_logit_softcapping=None,
            arch=SimpleNamespace(lm=SimpleNamespace(
                tp_kv_replicate=False, tp_per_layer_geometry=False)))
        cfg.get_layer_attn_geometry = (
            lambda i: (KVP_HD[1], KVP_HD[1], KVP_HD[0], (i % 2 == 0)))
        self.config = cfg


def make_cache():
    cache = ExLlamaV2Cache_Paged(StubModel(), batch_size=4, max_seq_len=-1,
                                 pool_tokens=32768, idle_lineages=2,
                                 page_size=PAGE, fixed_device="cpu")
    assert cache.kv_state_size == RING
    cache.bind_lineage(SLOT, "sim-lin", [], 0, "sim", 0, 0)
    return cache


def tag_kv(li, pos, q_len):
    kvh, hd = KVP_HD
    vals = torch.arange(pos, pos + q_len, dtype=torch.float32)
    k = vals.repeat_interleave(kvh * hd).view(1, q_len, kvh, hd).half()
    v = (vals + 0.5).repeat_interleave(kvh * hd).view(1, q_len, kvh, hd).half()
    return k, v


def write(cache, seq, q_len):
    cache.grow(SLOT, seq + q_len)
    for li in range(NLAY):
        k, v = tag_kv(li, seq, q_len)
        cache.write_kv(SLOT, li, k, v, seq, q_len)


def check(cache, upto, label):
    """Full layers: tag == absolute pos for a in [0, upto).
    SWA: tag == wb + s for ring-relative s in [0, upto - wb)."""
    wb = cache.window_begs[SLOT]
    for li in range(NLAY):
        arena = cache.kv_i8[li][0]  # fp16 stub: (npages, PAGE, kvh, hd)
        a = arena.view(-1, PAGE, *KVP_HD)
        table = cache.pt_swa[SLOT] if li % 2 == 1 else cache.pt_full[SLOT]
        if li % 2 == 1:
            for s in range(0, upto - wb, max(1, (upto - wb) // 32)):
                lp, off = divmod(s, PAGE)
                assert abs(float(a[table[lp], off, 0, 0]) - (wb + s)) <= 2.0, \
                    f"{label} SWA layer {li} s={s}: got {a[table[lp], off, 0, 0]} want {wb + s}"
        else:
            for p_ in range(0, upto, max(1, upto // 32)):
                lp, off = divmod(p_, PAGE)
                assert abs(float(a[table[lp], off, 0, 0]) - p_) <= 2.0, \
                    f"{label} FULL layer {li} p={p_}: got {a[table[lp], off, 0, 0]} want {p_}"


def main():
    cache = make_cache()
    # Prefill 3000, then rotate the SWA ring once so wb > 0 (page tables
    # become non-trivial: SWA logical page 0 is not physical page 0).
    seq = 0
    while seq < 3000:
        chunk = min(2048, 3000 - seq)
        write(cache, seq, chunk)
        seq += chunk
    cache.swa_shift(SLOT, 128)  # wb: 0 -> 128
    assert cache.window_begs[SLOT] == 128
    pos, wb = cache.seq_lens[SLOT], cache.window_begs[SLOT]
    check(cache, pos, "pre-pack")

    flat, meta = _pack_row_offload({"cache": cache}, SLOT, pos, wb)
    pos0, wb0, blocks = meta
    assert (pos0, wb0) == (pos, wb)
    assert blocks and all(b[4] == "pg" for b in blocks), blocks
    # Byte total: full layers pos tokens, SWA layers min(pos-wb, RING) tokens,
    # two fp16 tensors (k, v) of kvh*hd*2 bytes each.
    per_tok = 2 * KVP_HD[0] * KVP_HD[1] * 2
    expect = (2 * pos + 2 * min(pos - wb, RING)) * per_tok
    assert flat.numel() == expect, f"flat bytes {flat.numel()} != {expect}"

    # Simulate row reset / foreign tenant reuse: zero every arena.
    with torch.inference_mode():
        for li in range(NLAY):
            for t in cache.kv_i8[li]:
                if t is not None:
                    t.zero_()
    # Restore full position into the same slot (still bound to its lineage:
    # grow-in-place, no rebind -- the admission path's real state).
    _restore_row_offload(cache, SLOT, flat, meta, pos, wb, entry_id="test-full")
    assert cache.seq_lens[SLOT] == pos and cache.window_begs[SLOT] == wb
    check(cache, pos, "full-restore")

    # Truncated restore: p = pos - 500 (full keeps [0, p); SWA keeps
    # ring-relative [0, p - wb)).
    with torch.inference_mode():
        for li in range(NLAY):
            for t in cache.kv_i8[li]:
                if t is not None:
                    t.zero_()
    p = pos - 500
    # Simulate an unbound slot (reset before restore): the paged restore
    # must bind a fresh lineage itself.
    cache._slot_lineage[SLOT] = None
    cache.pt_full[SLOT] = []
    cache.pt_swa[SLOT] = []
    _restore_row_offload(cache, SLOT, flat, meta, p, wb, entry_id="test-trunc")
    assert cache.seq_lens[SLOT] == p
    check(cache, p, "trunc-restore")
    print("PASS: paged cold offload pack/restore round-trips (full + truncated)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
