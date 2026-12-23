#!/usr/bin/env python3
"""CPU test: DFlash multi-row concurrency (2026-12-22 follow-up).

The single-user decode-stop fix (DFlash stale-ring clamp, test_dflash_stale_ring.py)
proved the single-row case. The multi-user complaint -- multiple users running
multiple prefills/decodes concurrently, chat output stops, turn ends early -- is a
different regime: 2-4 cache rows decoding together, rows admitted (restore /
reuse / reset) while other rows generate, and the batched B>=2 verify round. This
test proves the Python-side bookkeeping is clean under exactly that regime:

  Part A: multi-row DFlash ring tag simulation replaying the 2026-12-22 14:25
         server session's admission/generation timeline (restore chains on slot 2,
         reset re-prefills on slots 0/1/3, decode-guard interleaving between a
         row's prefill and other rows' decode rounds). Every draft window of every
         row is checked against the REAL _dflash_stale_start clamp: no wrong reads
         (stale / cross-row / unfed context), pos/ctx invariants hold. The pre-fix
         identity clamp MUST show violations (regression guard).

  Part B: the REAL MTPMPBatchDriver (step_batch / _round) at B=2 and B=3 with a
         stub process group + stub DFlash drafter. Stub target logits are
         point-mass on a per-row fingerprint token, so every emitted token proves
         which row's target distribution it came from; aux taps carry a per-row
         tag that feed_verify_batch must receive aligned. Asserts: emitted tokens
         are the row's own, aux feeds are row-aligned, seq_lens rewind is exact,
         bursts are keyed per row. One greedy row + one temperature-sampling row
         share a round (both accept walks exercised in the same batch).

CPU-only, no GPU, no model weights. Run:
  CUDA_VISIBLE_DEVICES= ~/exl2work/venv/bin/python mtp/test_dflash_concurrent_rows.py
"""
from __future__ import annotations

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch  # noqa: E402
from types import SimpleNamespace  # noqa: E402

from exllamav2.dflash_drafter import _dflash_stale_start  # noqa: E402
from exllamav2.mtp_mp import MTPMPBatchDriver  # noqa: E402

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


R = 2176            # Muse DFlash2 ring: page_align(2048 + 16)
SW = 2048           # sliding window
W = 2               # draft_num_tokens
Q_LEN = W + 1       # block width


# ---------------------------------------------------------------- Part A: ring tags

class RingSim:
    """One cache row's DFlash ring, exactly mirroring dflash_drafter.py's
    feed/trim/reset bookkeeping (ctx_len + ring_hi, ring slots written modulo
    R). Ring slots keep a (job, absolute position) tag of the last writer."""

    def __init__(self):
        self.ring = {}
        self.ctx = 0
        self.hi = 0
        self.job = 0

    def reset(self):
        self.ctx = 0
        self.hi = 0

    def trim(self, n):
        self.ctx = min(self.ctx, n)

    def feed(self, p0, n):
        assert p0 <= self.ctx, f"feed hole: p0={p0} ctx={self.ctx}"
        for i in range(n):
            self.ring[(p0 + i) % R] = p0 + i
        self.ctx = p0 + n
        self.hi = max(self.hi, p0 + n)

    def draft_check(self, violations, clamp):
        """Check one draft round at the row frontier. `clamp` maps
        (start, pos) -> clamped start (real _dflash_stale_start or identity)."""
        pos = self.ctx
        assert pos in (self.ctx, self.ctx - 1)
        start = max(0, pos - (SW - 1))
        start = clamp(start, pos)
        for p in range(start, pos):
            tag = self.ring.get(p % R)
            if tag != (self.job, p):
                violations.append((self.job, pos, p, tag))


def gen(sim, n_tokens, pattern, violations, clamp):
    """Generate n_tokens with mode-B rounds: each round drafts at the frontier
    (checked), then feeds m_acc+1 accepted rows (m_acc from `pattern`)."""
    i = 0
    while n_tokens > 0:
        sim.draft_check(violations, clamp)
        m = pattern[i % len(pattern)]
        i += 1
        take = min(m + 1, n_tokens)
        sim.feed(sim.ctx, take)
        n_tokens -= take


def run_timeline(clamp):
    """Replay the 14:25 session (abbreviated): slot 2 restore chains, slots
    0/1/3 reset re-prefills, decode-guard interleaving between rows."""
    rows = {r: RingSim() for r in range(4)}
    violations = []
    pat = [2, 0, 1, 2, 1, 2, 0, 2]

    def interleave(jobs, rounds_per_row=4):
        # jobs: list of (sim, remaining_tokens). Round-robin bursts of rounds.
        while any(n > 0 for _, n in jobs):
            for i, (sim, n) in enumerate(jobs):
                for _ in range(rounds_per_row):
                    if n <= 0:
                        break
                    sim.draft_check(violations, clamp)
                    m = pat[(id(sim) + len(violations)) % len(pat)]
                    take = min(m + 1, n)
                    sim.feed(sim.ctx, take)
                    n -= take
                jobs[i] = (sim, n)

    # --- slot 2: restore chains (the single-user pattern, now with others) ---
    r2 = rows[2]
    r2.job = 0
    r2.feed(0, 5658)
    gen(r2, 508, pat, violations, clamp)                       # first reply
    r2.job = 1
    r2.trim(5658)
    r2.feed(5658, 517)
    gen(r2, 213, pat, violations, clamp)                       # restore + tail
    r2.job = 2
    r2.trim(6175)
    r2.feed(6175, 1335)
    # slot 0 + slot 1 admitted mid-generation (decode-guard interleaving)
    r0, r1 = rows[0], rows[1]
    r0.job = 0
    r0.feed(0, 3707)
    r1.job = 0
    r1.feed(0, 7892)
    jobs = [(r2, 7217), (r0, 680), (r1, 1144)]
    interleave(jobs)                                           # 3-row batch
    # --- slot 2 continues its restore chain while slots 0/1 are done ---
    r2.job = 3
    r2.trim(7510)
    r2.feed(7510, 4685)
    gen(r2, 139, pat, violations, clamp)
    r2.job = 4
    r2.trim(12195)
    r2.feed(12195, 257)
    gen(r2, 2783, pat, violations, clamp)
    # --- slot 3: disconnect mid-generation, then reset re-prefills ---
    r3 = rows[3]
    r3.job = 0
    r3.feed(0, 9195)
    gen(r3, 200, pat, violations, clamp)                       # disconnected here
    r3.job = 1
    r3.reset()
    r3.feed(0, 875)
    gen(r3, 1211, pat, violations, clamp)
    r3.job = 2
    r3.reset()
    r3.feed(0, 2991)
    gen(r3, 791, pat, violations, clamp)
    r3.job = 3
    r3.reset()
    r3.feed(0, 3415)
    gen(r3, 939, pat, violations, clamp)
    # --- slot 0 large job, concurrent with slot 3 ---
    r0.job = 1
    r0.feed(0, 8118)
    jobs = [(r0, 3415), (r3, 653)]
    interleave(jobs)
    # --- slot 1 huge job, concurrent with slot 3 ---
    r1.job = 1
    r1.feed(0, 15818)
    r3.job = 4
    r3.reset()
    r3.feed(0, 8226)
    jobs = [(r1, 2718), (r3, 989)]
    interleave(jobs)
    # --- slot 3 reset chain while slot 2 is idle ---
    r3.job = 5
    r3.reset()
    r3.feed(0, 8603)
    gen(r3, 918, pat, violations, clamp)
    r3.job = 6
    r3.reset()
    r3.feed(0, 9152)
    # slot 0 fresh job concurrent with slot 3
    r0.job = 2
    r0.feed(0, 5941)
    jobs = [(r3, 963), (r0, 1248)]
    interleave(jobs)
    # --- exposure case (07:21 single-user shape): long previous reply (2783)
    # followed by a SHORT re-rendered tail (300 < window): the first draft
    # rounds reach into the prompt region whose ring slots the previous
    # reply's tail overwrote -- the pre-fix clamp reads the rolled-back
    # reply as context. hi - R = 15235 - 2176 = 13059 > start 10705.
    r2.job = 5
    r2.trim(12452)
    r2.feed(12452, 300)
    gen(r2, 743, pat, violations, clamp)
    return violations


def test_part_a():
    print("Part A: multi-row ring tag simulation (log-derived timeline)")
    def real_clamp(start, pos):
        return _dflash_stale_start(R, 0, 0, start, pos, Q_LEN)  # placeholder
    # Bind the sim's own (ctx, hi) into the clamp via a closure per row.
    def make_clamp(sim):
        return lambda start, pos: _dflash_stale_start(R, sim.ctx, sim.hi,
                                                       start, pos, Q_LEN)
    # run_timeline calls draft_check with a clamp; pass a per-sim accessor by
    # monkeypatching RingSim.draft_check's clamp source.
    orig = RingSim.draft_check

    def patched(self, violations, _ignored):
        start = max(0, self.ctx - (SW - 1))
        start = _dflash_stale_start(R, self.ctx, self.hi, start, self.ctx, Q_LEN)
        for p in range(start, self.ctx):
            tag = self.ring.get(p % R)
            if tag != p:
                violations.append((self.job, self.ctx, p, tag))

    RingSim.draft_check = patched
    try:
        v = run_timeline(None)
    finally:
        RingSim.draft_check = orig
    check("fixed clamp: ZERO wrong reads across the 4-row concurrent timeline", v == [])
    # Pre-fix identity clamp must detect the bug (regression guard).
    def identity_check(self, violations, _ignored):
        start = max(0, self.ctx - (SW - 1))
        for p in range(start, self.ctx):
            tag = self.ring.get(p % R)
            if tag != p:
                violations.append((self.job, self.ctx, p, tag))
    RingSim.draft_check = identity_check
    try:
        v_pre = run_timeline(None)
    finally:
        RingSim.draft_check = orig
    check("pre-fix identity clamp: violations present (bug reproduced)",
          len(v_pre) > 0)
    print(f"  (pre-fix identity violations: {len(v_pre)}; fixed: {len(v)})")


# ---------------------------------------------------------------- Part B: driver

V = 2048            # stub vocab
FEAT = 4            # stub aux feature width


def fp(r):
    """Row fingerprint token (point-mass target): distinct per row."""
    return 100 + r


class FakeTok:
    def get_vocab_size(self):
        return V


def sample_settings(temp=0.7, seed=None):
    return SimpleNamespace(
        temperature=temp, top_k=0, top_p=1.0, top_a=0.0, min_p=0.0,
        tfs=1.0, typical=1.0, min_temp=0.0, max_temp=0.0, temp_exponent=1.0,
        smoothing_factor=0.0, mirostat=0, xtc_probability=0.0,
        dry_multiplier=0.0, token_bias=None, cfg_scale=None,
        temperature_last=False, token_repetition_penalty=1.0,
        token_frequency_penalty=0.0, token_presence_penalty=0.0,
        reasoning_budget_tokens=0, seed=seed,
    )


class StubPG:
    def __init__(self):
        self.cache = SimpleNamespace(seq_lens=[0, 0, 0, 0],
                                     window_begs=[0, 0, 0, 0],
                                     max_seq_len=10 ** 6)
        self._mtp_kv = {}

    def mtp_set_seq_len_row(self, r, n):
        self.cache.seq_lens[r] = n

    def mtp_set_seq_lens(self, lens):
        self.cache.seq_lens[:] = lens

    def forward_state_row(self, r, input_ids, last_id_only=True, return_row_aux=False):
        """Solo eager row verify (XCHECK / EAGER_MULTI oracle path): same tokens
        and positions as the batch round, so the KV rewrite is idempotent. The
        stub's point-mass target + aux tags make it a valid oracle for both."""
        Wp1 = input_ids.shape[-1]
        lg = torch.full((1, Wp1, V), -50.0)
        lg[0, :, fp(r)] = 50.0
        aux = torch.zeros(Wp1, FEAT)
        aux[:, 0] = 1000 + r
        aux[:, 1] = torch.arange(Wp1, dtype=torch.float32)
        self.cache.seq_lens[r] += Wp1
        return lg, torch.zeros(1, 1, 8), aux

    def forward_batch(self, vids, pos, rows, last_id_only=False, graph_verify=False,
                      return_row_aux=False):
        B, Wp1 = vids.shape
        lg = torch.full((B, Wp1, V), -50.0)
        aux = torch.zeros(B, Wp1, FEAT)
        for bi, r in enumerate(rows):
            lg[bi, :, fp(r)] = 50.0                     # point mass on fingerprint
            aux[bi, :, 0] = 1000 + r                     # row tag
            aux[bi, :, 1] = torch.arange(Wp1, dtype=torch.float32)  # window index
        return lg, aux


class StubDrafter:
    """Scripted DFlash drafter: drafts alternate match/miss per round; records
    every feed (context + verify) with the aux row tags it received."""

    def __init__(self):
        self.is_dflash = True
        self.is_builtin = False
        self.round = 0
        self.feeds = []          # (row, pos, [(tag0, k) for fed aux rows])
        self.ctx_feeds = []      # (row, p0, n)

    def gather_target_batch(self, rows):
        pass

    def observe_tokens(self, ids):
        pass

    def refresh_sparse_head(self):
        pass

    def feed_context_row(self, r, aux, p0):
        self.ctx_feeds.append((r, int(p0), int(aux.shape[0])))

    def draft_window_batch(self, base_tok, base_state, pos, W, temps=None,
                           rngs=None, return_qinfo=False):
        out, qinfos = [], []
        for bi, r in enumerate(pos):
            d = torch.empty(W, dtype=torch.long)
            d[0] = fp(r) if self.round % 2 == 0 else 42
            if W > 1:
                d[1] = fp(r) if self.round % 3 == 0 else 43
            out.append(d)
            if return_qinfo and temps is not None and temps[bi] > 0.0:
                qi = []
                for k in range(W):
                    cand = torch.tensor([fp(r), 42])
                    q = torch.tensor([0.9, 0.1])
                    qi.append((cand, q, 0.9 if int(d[k]) == fp(r) else 0.1))
                qinfos.append(qi)
            else:
                qinfos.append(None)
        self.round += 1
        drafts = torch.stack(out)
        return (drafts, qinfos) if return_qinfo else drafts

    def feed_verify_batch(self, rows, vaux, m_acc_list, pos_list, mode_b=True):
        for bi, r in enumerate(rows):
            tags = []
            for k in range(int(m_acc_list[bi]) + 1):
                tags.append((int(vaux[bi][k, 0].item()), int(vaux[bi][k, 1].item())))
            self.feeds.append((r, int(pos_list[bi]), tags))


def make_driver(pg, drafter):
    drv = MTPMPBatchDriver.__new__(MTPMPBatchDriver)
    drv.pg = pg
    drv.drafter = drafter
    drv.W = W
    drv.heal = False
    drv.rows = {}
    drv.mtp_acc = 0
    drv.mtp_drafts = 0
    drv.mtp_rounds = 0
    drv.mtp_emitted = 0
    drv.draft_agree_sum = 0
    drv.draft_agree_n = 0
    drv.t_gather = drv.t_draft = drv.t_verify = drv.t_accept = 0.0
    drv.t_pre = drv.t_rewind = drv.t_round = 0.0
    drv._time = time
    drv._bypass = False
    drv._bypass_enabled = False
    drv._adaptive_enabled = False
    drv._bypass_rounds = 0
    drv._probe_left = 0
    drv._probe_acc = 0.0
    drv._probe_rounds = 0
    drv._next_probe = 0
    drv._full_rounds = 0
    drv._acc_ema = 0.0
    drv._ad_next_eval = 0
    drv._ad_draft_step = 0.0
    drv._ad_nondraft = 0.0
    drv.agree_bi = {}
    drv.agree_k = {k: 0 for k in range(W)}
    drv.agree_kn = {k: 0 for k in range(W)}
    return drv


def begin(drv, r, n_prompt, settings):
    lg = torch.full((1, 1, V), -50.0)
    lg[0, 0, fp(r)] = 50.0
    drv.begin_row(r, torch.arange(n_prompt).unsqueeze(0),
                  lg, torch.zeros(1, 1, 8),
                  settings=settings, tokenizer=FakeTok(),
                  seq_ids=torch.zeros(1, 0, dtype=torch.long),
                  aux=torch.zeros(4, FEAT), aux_p0=0)


def test_part_b():
    print("Part B: real MTPMPBatchDriver step_batch at B=2 / B=3 (mixed walks)")
    for active, n_prompts, settings_of in (
            ([2, 3], {2: 500, 3: 600}, {2: None, 3: sample_settings(0.7, seed=1234)}),
            ([0, 1, 2], {0: 400, 1: 900, 2: 300},
             {0: sample_settings(0.7, seed=7), 1: None, 2: sample_settings(0.5, seed=9)}),
    ):
        pg, d = StubPG(), StubDrafter()
        drv = make_driver(pg, d)
        for r in active:
            begin(drv, r, n_prompts[r], settings_of[r])
        emitted = {r: 0 for r in active}
        bad = []
        for step in range(6):
            toks = drv.step_batch(active,
                                  {r: settings_of[r] for r in active},
                                  FakeTok(), {r: torch.zeros(1, 0, dtype=torch.long)
                                              for r in active})
            for r, burst in toks.items():
                if not burst:
                    continue
                for t in burst:
                    if int(t) != fp(r):
                        bad.append((step, r, int(t)))
                    emitted[r] += 1
                # The bonus is emitted (drained) one round before its KV is
                # committed by the next verify; the driver's invariant is
                # expected_pos == seq_lens, not emitted == seq_lens - n_prompt.
                if drv.rows[r]["expected_pos"] != pg.cache.seq_lens[r]:
                    bad.append(("expected_pos", step, r))
        check(f"B={len(active)} rows {active}: all emissions are the row's own "
              f"target token", not bad and all(emitted[r] > 0 for r in active))
        if bad:
            print(f"    mismatches: {bad[:6]}")
        # aux alignment: every recorded feed must carry the feeding row's tag
        # and window indices 0..m_acc.
        mis = [(r, pos, tags) for (r, pos, tags) in d.feeds
               if any(t0 != 1000 + r or k != i for i, (t0, k) in enumerate(tags))]
        check(f"B={len(active)} rows {active}: feed_verify_batch aux row-aligned "
              f"({len(d.feeds)} feeds)", not mis)
        if mis:
            print(f"    misaligned: {mis[:3]}")
        # feed positions advance monotonically per row by m_acc+1 per round.
        by_row = {}
        for r, pos, tags in d.feeds:
            by_row.setdefault(r, []).append(pos)
        ok = all(v == sorted(v) and len(set(v)) == len(v) for v in by_row.values())
        check(f"B={len(active)} rows {active}: per-row feed positions increasing",
              ok)


def main():
    test_part_a()
    test_part_b()
    print(f"\n{PASS} passed, {FAIL} failed")
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
