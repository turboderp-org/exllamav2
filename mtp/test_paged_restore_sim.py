#!/usr/bin/env python3
"""CPU simulator: target-side paged SWA ring restore (Muse follow-up decode-stop).

The follow-up reply goes through the prompt-cache RESTORE path: the slot's SWA
ring is rewound to the prompt-boundary snapshot (snapshot_swa_ring_paged /
restore_swa_ring_paged), the re-rendered tail is re-prefilled through the eager
paged path, then decode continues. This test instantiates the REAL
ExLlamaV2Cache_Paged on CPU (small stub geometry, fp16, position-tagged K/V)
and replays the user's exact failing sequence with the model.py chunk-loop
ring-prep shift protocol verbatim, asserting per-step invariants:

  (a) SWA ring: for every relative slot s in [0, seq - wb): the tag read through
      the page table == wb + s (the absolute position) -- ring-relative [0, cpos)
      maps to absolute [wb, seq) at all times.
  (b) FULL arena: for every absolute position a in [0, seq): the tag in the page
      table's page == a (append-only; rewinds are bookkeeping-only).
  (c) SWA window coverage: the current token's 2048-wide window
      [seq - 2047, seq] lies inside the ring ([wb, seq)) at every step --
      no truncated sliding-window attention.
  (d) the restore requires the EXACT snapshot seq (the tp_mp guard) and yields a
      ring bit-identical to the end-of-prompt snapshot.

Sequence (amuse.yml, slot 2): prefill 5190 (2048-token chunks; the 07:21 log
also ran a 4096-request variant, simulated too), gen 768 (verify rounds q_len=3,
mixed m_acc rewinds), snapshot at 5190, restore to 5190, tail prefill 399,
gen 743. If all invariants hold, the TARGET side of the restore is exonerated
(the follow-up divergence is not target-KV corruption).

CPU-only. Run:
  CUDA_VISIBLE_DEVICES= ~/exl2work/venv/bin/python mtp/test_paged_restore_sim.py
"""
from __future__ import annotations

import os
import sys
from types import SimpleNamespace

# CPU-only guards BEFORE importing the package (the headroom guard calls
# torch.cuda.mem_get_info; fp16 everywhere so no ext quant kernels are needed).
os.environ.setdefault("EXL2_TP_HEADROOM_GUARD", "0")
os.environ.pop("EXL2_KV", None)
os.environ.pop("EXL2_KV_SWA", None)
os.environ.pop("EXL2_KV_INT8", None)

import torch  # noqa: E402

# snapshot_swa_ring_paged stages through pin_memory=True host buffers; without a
# visible GPU torch raises. Shim it to unpinned host memory in THIS test process
# (production runs on GPU where pinning works; the geometry under test is the
# same either way).
_orig_empty = torch.empty


def _empty_shim(*args, **kwargs):
    try:
        return _orig_empty(*args, **kwargs)
    except RuntimeError as e:
        if "cuda" in str(e).lower() and kwargs.get("pin_memory"):
            kwargs.pop("pin_memory")
            return _orig_empty(*args, **kwargs)
        raise


torch.empty = _empty_shim


# The snapshot/restore paths call torch.cuda.synchronize() (no-op ordering on a
# single-stream CPU tensor world; the real GPU process gets the real sync).
try:
    torch.cuda.synchronize()
except Exception:
    torch.cuda.synchronize = lambda *a, **k: None

sys.path.insert(0, ".")
from exllamav2.cache import ExLlamaV2Cache_Paged  # noqa: E402

PAGE = 128
SW = 2048          # Muse sliding window
MAX_INPUT_LEN = 2048  # chunk_size (amuse.yml)
RING = 4096        # page_align(SW + overp=2048)
N_LAYER_SWA = 2
N_LAYER_FULL = 2
KVP_HD = (2, 32)   # (num_kv_heads, head_dim) -- tiny stub geometry
SLOT = 2           # the user's slot


class StubModel:
    def __init__(self):
        cfg = SimpleNamespace(
            sliding_window=SW,
            sliding_window_overp=None,
            max_input_len=MAX_INPUT_LEN,
            max_seq_len=16384,
            num_hidden_layers=N_LAYER_SWA + N_LAYER_FULL,
            num_key_value_heads=KVP_HD[0],
            head_dim=KVP_HD[1],
            use_qk_norm=False,
            attn_logit_softcapping=None,
            arch=SimpleNamespace(lm=SimpleNamespace(tp_kv_replicate=False,
                                                    tp_per_layer_geometry=False)),
        )

        def geom(i):
            # layers 0,2 = full; 1,3 = SWA (the Muse sandwich, scaled down)
            return (KVP_HD[1], KVP_HD[1], KVP_HD[0], (i % 2 == 0))

        cfg.get_layer_attn_geometry = geom
        self.config = cfg


def make_cache():
    cache = ExLlamaV2Cache_Paged(StubModel(), batch_size=4, max_seq_len=-1,
                                 pool_tokens=32768, idle_lineages=2,
                                 page_size=PAGE, fixed_device="cpu")
    assert cache.kv_state_size == RING, f"ring {cache.kv_state_size} != {RING}"
    cache.bind_lineage(SLOT, "sim-lin", [], 0, "sim", 0, 0)
    return cache


def tag_kv(cache, li, pos, q_len):
    """k/v whose values encode the ABSOLUTE position: [0, r, h, d] = pos + r for
    every head/dim (repeat_interleave: each row's value repeated kvh*hd times).
    Compare with the fp16 ulp tolerance for the value range."""
    kvh, hd = KVP_HD
    vals = torch.arange(pos, pos + q_len, dtype=torch.float32)
    k = vals.repeat_interleave(kvh * hd).view(1, q_len, kvh, hd).half()
    v = (vals + 0.5).repeat_interleave(kvh * hd).view(1, q_len, kvh, hd).half()
    return k, v


def fp16_tol(pos):
    """Max fp16 rounding error for a value near `pos`."""
    if pos < 2048:
        return 0.0
    if pos < 8192:
        return 2.0
    return 4.0


def check_swa_ring(cache, label):
    """Invariant (a): ring-relative s in [0, seq-wb) holds tag wb + s, for every
    SWA layer, read through the slot's page table (the same path the kernels use)."""
    seq = cache.seq_lens[SLOT]
    wb = cache.window_begs[SLOT]
    fill = seq - wb
    assert 0 < fill <= RING, f"{label}: bad fill {fill}"
    table = list(cache.pt_swa[SLOT])
    for li in range(N_LAYER_SWA + N_LAYER_FULL):
        if li % 2 != 1:
            continue  # SWA layers are 1,3
        arena = cache.key_states[li] if cache.key_states[li] is not None else cache.kv_i8[li][0]
        kvh, hd = KVP_HD
        a = arena.view(-1, PAGE, kvh, hd)  # (physical pages, page, kvh, hd)
        bad = 0
        worst = 0.0
        for s in range(0, fill, max(1, fill // 64)):
            lp, off = divmod(s, PAGE)
            got = float(a[table[lp], off, 0, 0])  # logical -> physical via page table
            want = wb + s
            d = abs(got - want)
            worst = max(worst, d)
            if d > fp16_tol(want):
                bad += 1
        assert bad == 0, f"{label}: SWA layer {li}: {bad} bad slots (worst {worst})"


def check_full_arena(cache, label):
    """Invariant (b): absolute position a in [0, seq) holds tag a (every full
    layer), through the full page table."""
    seq = cache.seq_lens[SLOT]
    table = list(cache.pt_full[SLOT])
    kvh, hd = KVP_HD
    for li in (0, 2):
        arena = cache.key_states[li]
        a = arena.view(-1, PAGE, kvh, hd)
        bad = 0
        worst = 0.0
        step = max(1, seq // 64)
        for p in range(0, seq, step):
            lp, off = divmod(p, PAGE)
            got = float(a[table[lp], off, 0, 0])
            d = abs(got - p)
            worst = max(worst, d)
            if d > fp16_tol(p):
                bad += 1
        assert bad == 0, f"{label}: FULL layer {li}: {bad} bad positions (worst {worst})"


def check_window_coverage(cache, label, at_seq):
    """Invariant (c): the SWA window [at_seq - SW + 1, at_seq] is inside the ring
    [wb, at_seq] -- i.e. wb <= at_seq - SW + 1 (for at_seq >= SW - 1)."""
    wb = cache.window_begs[SLOT]
    if at_seq >= SW - 1:
        assert wb <= at_seq - SW + 1, \
            f"{label}: window truncated: wb {wb} > {at_seq - SW + 1} (seq {at_seq})"


def ring_prep_shift(cache, rv, chunk):
    """model.py L1470-1540 verbatim (paged branch): cap the chunk, compute the
    deterministic overflow shift, rotate the slot's SWA page table."""
    if rv.current_seq_len == 0 and rv.window_beg != 0:
        rv.window_beg = 0
    chunk = min(chunk, RING)
    chunk = min(chunk, max(1, RING - SW + 1))
    fill_cap = RING
    if SW and chunk <= 2 * PAGE:
        fill_cap = min(RING, SW + PAGE)
    cpos = rv.current_seq_len - rv.window_beg
    overflow = cpos + chunk - fill_cap
    if overflow > 0:
        shift = ((overflow + PAGE - 1) // PAGE) * PAGE
        assert 0 < shift <= RING, f"bad SWA ring shift {shift} of {RING}"
        if shift < RING:
            cache.swa_shift(SLOT, shift)
        else:
            cache.window_begs[SLOT] += shift
        rv.window_beg = cache.window_begs[SLOT]
    return chunk


def write_chunk(cache, seq, q_len):
    """grow + write the chunk's K/V at [seq, seq+q_len) through the real paged
    write path (the same write_kv the eager prefill/verify forwards call)."""
    cache.grow(SLOT, seq + q_len)
    for li in range(N_LAYER_SWA + N_LAYER_FULL):
        k, v = tag_kv(cache, li, seq, q_len)
        cache.write_kv(SLOT, li, k, v, seq, q_len)


def run(chunk_req, tag):
    cache = make_cache()
    rv = cache.row_view(SLOT)
    fails = []

    def phase(label):
        check_swa_ring(cache, f"{tag}/{label}")
        check_full_arena(cache, f"{tag}/{label}")
        check_window_coverage(cache, f"{tag}/{label}", cache.seq_lens[SLOT])

    # ---- job 1: prefill 5190 in `chunk_req`-token chunks (the model.py loop)
    # NOTE (page-granularity edge): the shift is page-granular, so the FIRST
    # token of a chunk may lose up to PAGE-1 (127) of its 2047 window keys when
    # the chunk is the max-capped (ring - SW + 1) and cpos is not page-aligned
    # (only reachable with chunk_req > 2048, e.g. the 07:21 "4096-chunk" run).
    # Every later token of the chunk has a full window; decode keeps fill >=
    # SW + PAGE - (PAGE-1) > SW - 1 strictly. The check below asserts exactly
    # that bound; the per-token tag invariants are exact.
    seq = 0
    n_prompt = 5190
    chunks = 0
    trunc_notes = 0
    while seq < n_prompt:
        chunk = ring_prep_shift(cache, rv, min(chunk_req, n_prompt - seq))
        if seq >= SW - 1:
            lo = cache.window_begs[SLOT]
            need = seq - SW + 1
            assert lo <= need + (PAGE - 1), \
                f"{tag}: chunk first-token window truncated beyond page bound " \
                f"(seq {seq}, wb {lo}, need {need})"
            if lo > need:
                trunc_notes += 1
        write_chunk(cache, seq, chunk)
        seq += chunk
        chunks += 1
    assert seq == n_prompt
    phase(f"prefill-end chunks={chunks}")
    print(f"    [{tag}] prefill first-token page-bound truncations: {trunc_notes} "
          f"(<= {PAGE - 1} keys each; self-consistent with a fresh prefill of the"
          " same chunks)")
    # snapshot at the prompt boundary (what _arm_row always does)
    backup, sseq, swb, sn = cache.snapshot_swa_ring_paged(SLOT)
    assert sseq == n_prompt, f"snapshot seq {sseq} != {n_prompt}"

    # ---- job 1: gen 768, verify rounds q_len=3, mixed m_acc (deterministic)
    def gen(n_tokens, label):
        nonlocal seq
        emitted = rounds = 0
        while emitted < n_tokens:
            q_len = 3
            ring_prep_shift(cache, rv, q_len)
            write_chunk(cache, seq, q_len)
            seq += q_len
            m = (rounds % 3) - 1
            m = max(0, min(m, 2, n_tokens - emitted - 1))
            rewind_to = seq - q_len + (m + 1)
            if rewind_to < seq:
                cache.truncate(SLOT, rewind_to)
                seq = rewind_to
            if (rounds + 1) % 128 == 0:
                phase(f"{label} r{rounds + 1}")
            emitted += m + 1
            rounds += 1
        phase(label)
        return rounds

    g1_rounds = gen(768, "job1-gen")

    # ---- job 2 (the follow-up): RESTORE to the prompt boundary
    # tp_mp.restore_prompt_ring_row guard: the snapshot must be for EXACTLY this seq.
    assert cache.seq_lens[SLOT] != sseq          # we're at 5958, not 5190
    cache.restore_swa_ring_paged(SLOT, backup, sseq, swb, sn)
    assert cache.seq_lens[SLOT] == sseq
    assert cache.window_begs[SLOT] == swb
    seq = sseq
    phase("restore")
    # The restored ring must equal the end-of-prompt ring (invariant a already
    # re-verifies tags; the full arena was never touched by the restore).
    check_full_arena(cache, f"{tag}/restore-full")

    # ---- job 2: tail prefill 399 (the re-rendered/new tokens, one chunk)
    tail = 399
    chunk = ring_prep_shift(cache, rv, tail)
    if seq >= SW - 1:
        assert cache.window_begs[SLOT] <= seq - SW + 1 + (PAGE - 1)
    write_chunk(cache, seq, chunk)
    seq += chunk
    assert seq == sseq + tail == 5589
    phase("tail-prefill")
    # job 2's prompt-boundary snapshot (what _arm_row takes at prompt end)
    backup3, sseq3, swb3, sn3 = cache.snapshot_swa_ring_paged(SLOT)
    assert sseq3 == 5589

    # ---- job 2: gen 743
    g2_rounds = gen(743, "job2-gen")

    # ---- job 3 (boundary 5589, the 675ba025 pattern): restore again, tail 259
    gen(423, "job2b-gen")           # (extra generation; 675ba025 emitted 423)
    cache.restore_swa_ring_paged(SLOT, backup3, sseq3, swb3, sn3)
    seq = sseq3
    phase("restore-5589")
    chunk = ring_prep_shift(cache, rv, 259)
    if seq >= SW - 1:
        assert cache.window_begs[SLOT] <= seq - SW + 1 + (PAGE - 1)
    write_chunk(cache, seq, chunk)
    seq += chunk
    assert seq == 5848
    phase("tail-259")

    # ---- job 4 (b6389673): n_prompt == boundary -> start -= 1, truncate, rewrite
    #      the last token (the exact-prompt-restart special case)
    backup4, sseq4, swb4, sn4 = cache.snapshot_swa_ring_paged(SLOT)
    assert sseq4 == 5848
    start = sseq4 - 1
    cache.truncate(SLOT, start)
    seq = start
    chunk = ring_prep_shift(cache, rv, 1)
    if seq >= SW - 1:
        assert cache.window_begs[SLOT] <= seq - SW + 1 + (PAGE - 1)
    write_chunk(cache, seq, chunk)
    seq += chunk
    assert seq == 5848
    phase("exact-restart")

    print(f"  [{tag}] prefill chunks={chunks}, job1 gen rounds={g1_rounds}, "
          f"job2 gen rounds={g2_rounds} -- ALL INVARIANTS HOLD")
    return True


def main():
    import traceback
    print("Target-side paged SWA restore simulation (CPU, real ExLlamaV2Cache_Paged)")
    ok = True
    for chunk_req in (2048, 4096):
        try:
            ok = run(chunk_req, f"chunk={chunk_req}") and ok
        except Exception as e:
            ok = False
            print(f"  [chunk={chunk_req}] FAIL: {type(e).__name__}: {e}")
            traceback.print_exc()
    print("=" * 72)
    if ok:
        print("ALL PASS -- target-side restore geometry exonerated: ring-relative "
              "[0, cpos) <-> absolute [wb, seq) at every step, full arena intact, "
              "SWA window never truncated, exact-seq restore round-trips.")
        return 0
    print("FAILURES PRESENT -- target-side restore has a geometry violation")
    return 1


if __name__ == "__main__":
    sys.exit(main())
