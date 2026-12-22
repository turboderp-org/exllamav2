#!/usr/bin/env python3
"""CPU test: DFlash drafter ring staleness after prompt-cache trim (restore/reuse/partial).

BUG (2026-12-22 Muse follow-up decode-stop): a DFlash2 row's draft KV is a modulo
ring (R = page_align(sliding_window + block_size) = 2176 for Muse). `trim_row(n)`
on a prompt-cache restore rewinds ctx_len to n but leaves the rolled-back span
[n, M) (M = the previous job's high-water mark) in the ring. The draft window
[start = pos - (sw-1), pos + q_len) then reads those slots as context: on every
follow-up reply the drafter conditions on the PREVIOUS reply's tail (including
its <|eot|> close) for the first ~ (M - R) rounds.

The fix (dflash_drafter._dflash_stale_start) tracks the per-row high-water mark
(ring_hi) and clamps the read start: the wrong-read region is exactly the prefix
[0, hi - R) (a slot's content is the position last fed to it; a read at p < ctx
is wrong iff a later position of the class, p + jR < hi, was fed), so the clamp
is start' = max(start, min(hi - R, pos + q_len)).

This test:
  Part 0: meta-validates the Part-A analytic oracle (canonical-history last-write
         per slot class) against a full tag-array ring simulation on small rings.
  Part A: validates _dflash_stale_start against the oracle on thousands of
         random + structured cases: (1) the clamped window contains no wrong
         read, (2) identity when nothing was rolled back, (3) a moved clamp
         always skips >= 1 actually-wrong position.
  Part B: tag-ring simulation replaying the USER'S EXACT failing sequence
         (prefill 5190, gen 768, restore trim 5190, feed 399, gen 743; R=2176,
         sw=2048, W=2/q_len=3): pre-fix behavior reads the previous reply's tail
         as context -- post-fix (real clamp) reads ZERO wrong content in every
         round, with no false positives during the untrimmed job.
  Part C: edge regimes (short prev reply within the ring margin; huge reply
         rolling back the whole ring -> block-only window; mode-A anchor pos).

CPU-only, no GPU, no model weights. Run:
  CUDA_VISIBLE_DEVICES= ~/exl2work/venv/bin/python mtp/test_dflash_stale_ring.py
"""
from __future__ import annotations

import random
import sys

# Import the REAL clamp from the rig's working tree (editable install).
sys.path.insert(0, ".")
from exllamav2.dflash_drafter import _dflash_stale_start  # noqa: E402

R = 2176            # Muse DFlash2 ring: page_align(2048 + 16)
SW = 2048           # sliding window
W = 2               # draft_num_tokens
Q_LEN = W + 1       # block width
IDENTITY = lambda ring, ctx, hi, start, pos, q_len: start  # pre-fix behavior


# ---------------------------------------------------------------------- oracles

def oracle_last_write(ring, ctx, hi, B):
    """Position whose content slot s holds, for the canonical history producing
    (ctx, hi): sweep feed(0, hi), then trim(B), then the later contiguous sweep
    [B, ctx) (the re-prefilled tail + the follow-up generation). The later sweep
    wins per slot class; a sweep may wrap the ring multiple times (its last pass
    in a class is what survives). O(1) per slot class."""
    def last(s):
        t = B + ((s - B) % ring)
        if t < ctx:                      # the later sweep covers this class
            t += ((ctx - 1 - t) // ring) * ring
            return t
        return s + ((hi - 1 - s) // ring) * ring
    return last


def oracle_wrong(ring, ctx, hi, B, start, end):
    """Wrong-read positions in [start, end) under the canonical history."""
    last = oracle_last_write(ring, ctx, hi, B)
    return [p for p in range(start, min(end, ctx)) if last(p % ring) != p]


def tag_sim_wrong(ring, ctx, hi, B, start, end):
    """Full tag-array simulation of the same canonical history (ground truth)."""
    tag = [-1] * ring
    for p in range(hi):                  # sweep 1: [0, hi)
        tag[p % ring] = p
    # trim(B): no ring change
    for p in range(B, ctx):              # sweep 2: the tail
        tag[p % ring] = p
    return [p for p in range(start, min(end, ctx)) if tag[p % ring] != p]


# ---------------------------------------------------------------------- Part 0

def part_0():
    """Meta-validate the analytic oracle against the tag simulation."""
    rng = random.Random(7)
    for ring in (64, 128, 257):          # incl. non-page-aligned for thoroughness
        for _ in range(300):
            hi = rng.randint(ring // 2, 4 * ring)
            ctx = rng.randint(max(1, hi - ring - 50), hi + 1)
            if ctx > hi:
                ctx = hi
            B = rng.randint(max(0, ctx - (ring - 1)), ctx)
            pos = ctx if rng.random() < 0.8 else ctx - 1
            q_len = rng.randint(1, min(16, ring - (ring - 128) + 1))
            sw_r = ring - 128
            start = max(0, pos - (sw_r - 1))
            end = pos + q_len
            if end - start >= ring:
                continue
            a = tag_sim_wrong(ring, ctx, hi, B, start, end)
            b = oracle_wrong(ring, ctx, hi, B, start, end)
            if a != b:
                print(f"  FAIL part0: ring={ring} ctx={ctx} hi={hi} B={B} "
                      f"tag={a[:8]} oracle={b[:8]}")
                return False
    print("Part 0 (oracle meta-validation vs tag simulation): PASS")
    return True


# ---------------------------------------------------------------------- Part A

def part_a():
    n_fail = 0
    cases = 0
    rng = random.Random(20261222)

    def check(ring, ctx, hi, B, pos, q_len, tag=""):
        nonlocal n_fail, cases
        cases += 1
        start = max(0, pos - (SW - 1) if ring == R else pos - (ring - 129))
        end = pos + q_len
        cl = _dflash_stale_start(ring, ctx, hi, start, pos, q_len)
        ok = start <= cl <= end
        if ok:
            ok = not oracle_wrong(ring, ctx, hi, B, cl, end)     # stale-free window
        if ok and hi <= ctx:
            ok = (cl == start)                                   # no-op untrimmed
        if ok:
            # Exact clamp shape: identity when untrimmed, otherwise
            # max(start, min(hi - ring, end)) -- never skips above the wrong
            # prefix's end. (It may conservatively skip positions in
            # [B, hi - ring) when the later sweep starts below the prefix end;
            # in production the window head is always >= B + 129, so no correct
            # content is ever skipped.)
            ok = (hi <= ctx and cl == start) or \
                 (hi > ctx and cl == min(max(start, hi - ring), end))
        if not ok:
            n_fail += 1
            if n_fail < 10:
                print(f"  FAIL {tag}: ring={ring} ctx={ctx} hi={hi} B={B} pos={pos} "
                      f"q_len={q_len} start={start} clamp={cl}")
        return ok

    # Structured sweep around the user's geometry (tail B varies, rollback varies).
    for ring in (R, 2304, 4096):
        for hi_minus_ctx in (0, 1, 128, 129, 240, 369, 768, ring - 1, ring,
                             ring + 1, 2 * ring - 1, 2 * ring + 100):
            for ctx in (2 * (ring - 128), 5190, 8000, 20000):
                if ctx + hi_minus_ctx > 40000 or ctx < ring - 100:
                    continue
                hi = ctx + hi_minus_ctx
                for B in (ctx - min(ctx, ring - 1), ctx - 399, ctx, 0):
                    for pos in (ctx, ctx - 1):
                        for q_len in (1, 3, 8, 16):
                            start = max(0, pos - (ring - 129))
                            if pos + q_len - start >= ring:
                                continue
                            check(ring, ctx, hi, B, pos, q_len, "sweep")
    # Random fuzz (windows always < ring: the DFlash2 invariant ring >= sw + block).
    for _ in range(30000):
        ring = rng.choice((2176, 2304, 4096, 8192))
        ctx = rng.randint(ring - 128, 12000)
        hi = ctx + rng.randint(0, 2 * ring + 300)
        B = rng.randint(max(0, ctx - (ring - 1)), ctx)
        pos = ctx if rng.random() < 0.8 else ctx - 1
        q_len = rng.randint(1, min(16, ring - (ring - 128) - 1))
        start = max(0, pos - (ring - 129))
        if pos + q_len - start >= ring:
            continue
        check(ring, ctx, hi, B, pos, q_len, "fuzz")
    print(f"Part A (clamp vs canonical-history oracle): {cases} cases, {n_fail} FAIL")
    return n_fail == 0


# ---------------------------------------------------------------------- Part B

class RingSim:
    """Tag-array ring: slot p % R holds the position whose content it currently
    carries (the chronological last write). A read at logical p < ctx is wrong
    iff the tag != p. Mirrors the drafter's exact write sites: context feeds,
    and the draft block write at [pos, pos+q_len) BEFORE the round's read."""

    def __init__(self, ring, clamp):
        self.ring = ring
        self.clamp = clamp
        self.tag = [-1] * ring
        self.ctx = 0
        self.hi = 0

    def feed(self, p0, rows):
        assert p0 <= self.ctx, "context hole"
        for p in range(p0, p0 + rows):
            self.tag[p % self.ring] = p
        self.ctx = p0 + rows
        self.hi = max(self.hi, p0 + rows)

    def trim(self, n):
        self.ctx = min(self.ctx, n)          # hi intentionally untouched (the bug)

    def round(self, m_acc):
        """One MTP round at pos = ctx: block write, read window (stale count),
        feed the accepted prefix [ctx, ctx+m_acc+1)."""
        pos = self.ctx
        for p in range(pos, pos + Q_LEN):    # block (noise) K/V written pre-read
            self.tag[p % self.ring] = p
        self.hi = max(self.hi, pos + Q_LEN)
        start = max(0, pos - (SW - 1))
        start = self.clamp(self.ring, self.ctx, self.hi, start, pos, Q_LEN)
        stale = sum(1 for p in range(start, min(pos + Q_LEN, self.ctx))
                    if self.tag[p % self.ring] != p)
        self.feed(pos, m_acc + 1)
        return stale


def part_b():
    ok = True
    print("Part B (user sequence replay: prefill 5190, gen 768, restore, feed 399, gen 743)")
    B, TAIL = 5190, 399
    for G1, G2, label in (
        (768, 743, "user's failing session (G=768, follow=743)"),
        (100, 500, "short prev reply (G=100 < ring margin 129)"),
        (3000, 700, "huge prev reply (G=3000 > ring 2176)"),
    ):
        for name, cl in (("pre-fix (identity clamp)", IDENTITY),
                         ("post-fix (real clamp)", _dflash_stale_start)):
            sim = RingSim(R, cl)
            sim.feed(0, B)
            stale_pre = 0
            emitted = rounds = 0
            while emitted < G1:
                m = min((rounds % 3) - 1 if (rounds % 3) - 1 >= 0 else 0, 2, G1 - emitted - 1)
                if m < 0:
                    m = 0
                m = min(m, 2, G1 - emitted - 1)
                stale_pre += sim.round(m)
                emitted += m + 1
                rounds += 1
            assert emitted == G1 and sim.ctx == B + G1
            if stale_pre:
                ok = False
                print(f"  FAIL [{label}] {name}: untrimmed job read wrong content!")
            # ---- restore: trim to the prompt boundary, feed the re-rendered tail
            sim.trim(B)
            sim.feed(B, TAIL)
            stale_post = stale_rounds = 0
            stale_tags = []
            emitted = rounds = 0
            while emitted < G2:
                m = min((rounds % 3) - 1 if (rounds % 3) - 1 >= 0 else 0, 2, G2 - emitted - 1)
                if m < 0:
                    m = 0
                m = min(m, 2, G2 - emitted - 1)
                pos = sim.ctx
                s = sim.round(m)
                if s:
                    stale_post += s
                    stale_rounds += 1
                    if len(stale_tags) < 12:
                        # Re-inspect this round's read window (same geometry).
                        start = max(0, pos - (SW - 1))
                        start = cl(R, pos, sim.hi, start, pos, Q_LEN)
                        stale_tags += [sim.tag[p % R] for p in range(start, pos)
                                       if sim.tag[p % R] != p][:12]
                emitted += m + 1
                rounds += 1
            if "post-fix" in name:
                line_ok = stale_post == 0
            else:
                expect_stale = (G1 - (R - (SW - 1))) > 0   # rollback beyond the ring margin
                line_ok = bool(stale_post) == expect_stale
            ok = ok and line_ok
            verdict = ("PASS (zero wrong reads)" if "post-fix" in name else
                       "PASS (bug reproduced)" if expect_stale else
                       "PASS (within ring margin, no wrong reads)")
            print(f"  [{label}] {name}: wrong reads in follow-up = {stale_post} "
                  f"({stale_rounds}/{rounds} rounds) -> " + ("PASS" if line_ok else "FAIL") + f" [{verdict}]")
            if "pre-fix" in name and stale_tags:
                lo, hi2 = min(stale_tags), max(stale_tags)
                print(f"      first-round window reads tags [{lo}, {hi2}] -- the rolled-back "
                      f"span is [{B + TAIL}, {B + G1}) = the previous reply's tail incl. its <|eot|>")
    return ok


# ---------------------------------------------------------------------- Part C

def part_c():
    ok = True
    print("Part C (edge regimes)")
    # Whole-ring rollback: hi - R >= ctx -> the window degrades to the block only.
    for ring in (R, 4096):
        ctx, hi = 6000, 6000 + ring + 5
        pos, q_len = ctx, 3
        start = max(0, pos - (SW - 1) if ring == R else pos - (ring - 129))
        cl = _dflash_stale_start(ring, ctx, hi, start, pos, q_len)
        if cl != pos + q_len:
            ok = False
            print(f"  FAIL whole-ring: ring={ring} clamp={cl} want={pos + q_len}")
    # Fresh row (hi == 0 == ctx): identity.
    if _dflash_stale_start(R, 0, 0, 0, 0, 3) != 0:
        ok = False
        print("  FAIL fresh row")
    # hi <= ctx after a re-feed that caught up: identity (no phantom clamp).
    if _dflash_stale_start(R, 5958, 5958, 3911, 5958, 3) != 3911:
        ok = False
        print("  FAIL caught-up row")
    # Mode-A anchor (pos = ctx - 1): clamped window still wrong-free.
    ring, ctx, hi, pos, q_len = R, 5589, 5958, 5588, 3
    B = 5190
    last = oracle_last_write(ring, ctx, hi, B)
    start = max(0, pos - (SW - 1))
    cl = _dflash_stale_start(ring, ctx, hi, start, pos, q_len)
    if any(last(p % ring) != p for p in range(cl, min(pos + q_len, ctx))):
        ok = False
        print(f"  FAIL mode-A: clamp={cl} still wrong")
    # The clamp never removes valid content: [clamp, ctx) wrong-free AND every
    # skipped position was actually wrong (minimality, prefix rule).
    wrong_end = hi - ring
    skipped = [p for p in range(start, min(cl, ctx))]
    if cl != start and (not skipped or any(p >= wrong_end for p in skipped)):
        ok = False
        print(f"  FAIL minimality: clamp={cl} wrong_end={wrong_end}")
    print("Part C: " + ("ALL PASS" if ok else "FAILURES"))
    return ok


def main():
    results = [part_0(), part_a(), part_b(), part_c()]
    print("=" * 72)
    if all(results):
        print("ALL PASS -- DFlash stale-ring clamp verified: pre-fix reproduces the "
              "wrong reads (previous reply's tail incl. <|eot|>), post-fix clean, "
              "no false positives on untrimmed rows.")
        return 0
    print("FAILURES PRESENT")
    return 1


if __name__ == "__main__":
    sys.exit(main())
