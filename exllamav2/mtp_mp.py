"""MTP driver for the multiprocess (MP) TP backend.

Mirrors the validated single-process round protocol from
``exllamav2/generator/streaming.py::_gen_single_token_mtp`` / ``_mtp_commit_base``,
adapted to the MP topology:

  * the target is a ``TPProcessGroup`` -- one worker process per GPU, KV sharded;
  * the drafter (``Gemma4AssistantDrafter``) lives in the PARENT on device 0 and
    reads the target's K/V through ``pg.gather_kv_mtp()`` (pipe round-trips);
  * every forward is a collective: the parent fans out to the workers and runs its
    own slice, so the driver only ever calls ``pg.forward`` / ``pg.forward_state``
    (never a bare model.forward, which would deadlock waiting for the other ranks);
  * rewinds are distributed (``pg.mtp_set_seq_len``) so all ranks' caches -- and
    their SWA ring bookkeeping, a deterministic function of ``current_seq_len``
    (BUG 94) -- stay in lockstep.

Sampling support (BUG 104): acceptance still compares the drafter's argmax window
against the target's argmax (the draft is greedy), but every emitted token is SAMPLED
from the target's verified logits with the caller's settings. When a sampled token
deviates from the cached draft/bonus token, the driver rewinds the distributed cache
to that position and re-commits the sampled token (the same exact-resync scheme as the
SP path's BUG 100 fix), so the K/V cache never desyncs from the emitted text and the
output distribution is exactly target-autoregressive under any sampler. Greedy
(settings=None) reduces to pure argmax with zero resyncs, identical to plain greedy.

The first base (logits + pre-final-norm state) is taken for free from the prefill
``forward_state`` call, so steady-state rounds need no re-commit. A re-commit
fallback exists for the case where something moves ``current_seq_len`` out from
under us (token healing / banned-string rewinds).

Bonus-forward elimination (default ON, ``EXL2_MTP_BONUS_ELIM=0`` restores the old
protocol): the separate 1-token bonus ``forward_state`` (~21 ms/round, a full second
target forward) is gone. Instead the bonus token becomes ROW 0 of the NEXT round's
verify window (W+1 rows), so that one forward writes its KV, produces its logits
(acceptance row 0) and its pre-final-norm state (returned per-row via
``return_row_states``). The drafter seeds from ``(bonus_id, last-committed-token
state)`` at query position pos+1 -- the state is one position stale (the EAGLE-style
tradeoff: acceptance may shift, but the emitted distribution stays EXACTLY
target-autoregressive because acceptance is still probabilistic against the target's
verified logits). The first round after begin()/re-commit is mode B too: step()
decides the first bonus from the base logits, queues it for emission, and the next
step()'s verify commits it as row 0 (the exl3 reference always drafts from an
uncommitted bonus). The legacy W-row mode A survives only for DFlash's anchor
geometry, EXL2_MTP_BONUS_ELIM=0, and the moved-cache re-commit fallback.

Usage::

    pg  = TPProcessGroup(MD, [20]*4, MAXSEQ, MAXSEQ, "ExLlamaV2Cache_SWA"); pg.start()
    d   = Gemma4AssistantDrafter(pg, DRAFT_DIR, device=0, num_draft_tokens=6)
    pg.enable_mtp(d, 6)
    drv = MTPMPDriver(pg, d, window=6)
    logits, state = pg.forward_state(ids, last_id_only=True, cpu_logits=True)  # prefill
    drv.begin(ids, logits, state)
    for _ in range(max_new):
        tok = drv.step()
"""
from __future__ import annotations

import os
import threading
import random as _random

import torch

from exllamav2.generator.hooks import ExLlamaV2ReasoningBudget


# EXL2_EAGLE_DEBUG_TOKENS=1: per-round draft-vs-target token comparison. Prints what
# the drafter proposed, what the target's argmax wanted, the target's probability mass
# on each draft token, and what was actually emitted. Diagnoses acceptance collapse
# (feature-transfer vs structural misalignment) without a fine-tune run. p_tgt(draft)
# near 0 at EVERY position => the drafter is in a different distribution; pos-1 high
# then falling => free-run recurrence divergence; all positions moderate but sampled
# rejection => normal temp-0.7 speculative loss.
_DBG_TOKENS = None


def _dbg_tokens_on():
    global _DBG_TOKENS
    if _DBG_TOKENS is None:
        _DBG_TOKENS = os.environ.get("EXL2_EAGLE_DEBUG_TOKENS", "0") == "1"
    return _DBG_TOKENS


# EXL2_MTP_BATCH_LOG=1: opt-in verbose [mtp-mp-batch] telemetry (the every-50-round
# acc/emit/ms summary + acc-bypass engage/disengage transitions). Default OFF -- these
# spam the console under steady serving. Genuine warnings stay unconditional.
_BATCH_LOG = None


def _batch_log_on():
    global _BATCH_LOG
    if _BATCH_LOG is None:
        _BATCH_LOG = os.environ.get("EXL2_MTP_BATCH_LOG", "0") == "1"
    return _BATCH_LOG


def _eagle_dbg_round(tag, pos, mode_b, W, draft, tgt_pred, p_draft, m_acc,
                     bonus_id, emitted, tokenizer):
    def dec(ids):
        ids = list(ids)
        for arg in (ids, torch.tensor(ids, dtype=torch.long)):
            try:
                return tokenizer.decode(arg)
            except Exception:
                continue
        return str(ids)
    mask = "".join("+" if draft[k] == tgt_pred[k] else "-" for k in range(W))
    ps = " ".join(f"{p:.4f}" for p in p_draft)
    print(f"[eagle-dbg]{tag} pos={pos} mode={'B' if mode_b else 'A'} "
          f"acc={m_acc}/{W} match={mask}\n"
          f"  draft : {draft} {dec(draft)!r}\n"
          f"  target: {tgt_pred} {dec(tgt_pred)!r}\n"
          f"  p_tgt(draft)=[{ps}]\n"
          f"  emit  : {emitted} {dec(emitted)!r} "
          f"bonus={bonus_id} {dec([bonus_id])!r}", flush=True)


def _adaptive_window(W_base, cur_W, acc_ema, draft_step, nondraft):
    """Ctx-adaptive draft window: pick W in [1, W_base] maximizing modeled
    throughput (1 + p + ... + p^W) / (nondraft + W*draft_step), where p is the
    per-position acceptance probability fitted to the recent acc/round EMA
    (acc = p + p^2 + ... + p^cur_W, geometric draft-survival model). Acceptance
    falls as context grows (drafter feature drift), so the optimum W shrinks
    with kv automatically -- no context threshold to tune. Hysteresis: switch
    only on a >3% modeled gain over the current W."""
    if W_base <= 1 or cur_W < 1 or draft_step <= 0 or nondraft <= 0:
        return cur_W
    lo, hi = 0.01, 0.99
    for _ in range(14):
        mid = (lo + hi) * 0.5
        s = 0.0
        pw = 1.0
        for _i in range(cur_W):
            pw *= mid
            s += pw
        if s < acc_ema:
            lo = mid
        else:
            hi = mid
    p = (lo + hi) * 0.5

    def tp(W):
        emit = 1.0
        pw = 1.0
        for _i in range(W):
            pw *= p
            emit += pw
        return emit / (nondraft + W * draft_step)

    best_W, best_tp = cur_W, tp(cur_W)
    for W in range(1, W_base + 1):
        t = tp(W)
        if t > best_tp:
            best_W, best_tp = W, t
    return best_W if best_tp > tp(cur_W) * 1.03 else cur_W


def _adaptive_window_dflash(W_base, cur_W, acc_ema, draft_const, nondraft,
                            marginal_frac = 0.08):
    """DFlash variant of _adaptive_window. DFlash drafts a whole block in ONE
    parallel pass, so draft cost is ~flat in W (q_len = W+1 only), unlike the
    sequential drafters _adaptive_window models. Pricing draft as
    W*draft_step (the old caller passed _draft_dt / W) systematically
    over-penalized larger W and shrank W 3 -> 2 on every eval in the field.
    Here cost(W) = draft_const + nondraft + marginal * (W - cur_W), where
    marginal is the verify/accept cost of one extra verify row: verify is
    weight-read dominated, so an extra row reuses the weight pass (measured
    ~3 ms/row against ~38 ms nondraft at W=3 on the 30B / 4x3090 rig, i.e.
    ~8% of nondraft). Same p-fit and 3% hysteresis as _adaptive_window."""
    if W_base <= 1 or cur_W < 1 or draft_const <= 0 or nondraft <= 0:
        return cur_W
    lo, hi = 0.01, 0.99
    for _ in range(14):
        mid = (lo + hi) * 0.5
        s = 0.0
        pw = 1.0
        for _i in range(cur_W):
            pw *= mid
            s += pw
        if s < acc_ema:
            lo = mid
        else:
            hi = mid
    p = (lo + hi) * 0.5
    marginal = max(0.5, marginal_frac * nondraft)

    def tp(W):
        emit = 1.0
        pw = 1.0
        for _i in range(W):
            pw *= p
            emit += pw
        return emit / (draft_const + nondraft + marginal * (W - cur_W))

    best_W, best_tp = cur_W, tp(cur_W)
    for W in range(1, W_base + 1):
        t = tp(W)
        if t > best_tp:
            best_W, best_tp = W, t
    return best_W if best_tp > tp(cur_W) * 1.03 else cur_W


def _dflash_w_cap(W_base, ctx_len):
    """Context cap for DFlash draft window (measured 2026-12-22, 22,259-token
    prompt, B=1): verify cost grows ~10 ms per extra verify row at long
    context (attention over the full KV), so W=2 (43.6 ms/round, 41.5 T/s)
    beats W=3 (57.4 ms, 34.3 T/s) and W=4 (68.5 ms, 29.6 T/s). At ~9k tokens
    W=3 was fine (41 T/s). The marginal-cost model in
    _adaptive_window_dflash underestimates the long-context verify marginal,
    so cap the window by context instead of trusting the model there."""
    if ctx_len >= 16384:
        return min(W_base, 2)
    if ctx_len >= 8192:
        return min(W_base, 3)
    return W_base


class MTPMPDriver:
    """One-token-at-a-time MTP speculation over a ``TPProcessGroup`` target."""

    def __init__(self, pg, drafter, window: int = 6, verbose: bool = False,
                 heal: bool = True):
        self.pg = pg
        self.d = drafter
        self.window = int(window)
        self.verbose = verbose
        # DFlash drafter: same round protocol (bonus-eliminated mode B), but the
        # drafter conditions on target aux states (context K/V) instead of a
        # hidden-state seed + gathered target K/V. The branch points below are
        # guarded by this flag; the MTP path is unchanged when it is False.
        self._dflash = getattr(drafter, "is_dflash", False)
        # Self-healing (Change95 §12): the prefill state can be corrupted (BUG 90a);
        # re-committing the boundary token -- and doing so again at every round via
        # the bonus commit -- escapes it. SP validation ran with token_healing=True.
        # DFlash REQUIRES heal: the mode-A anchor re-feed needs the fresh aux row
        # the heal re-commit produces (and the prefill aux can be corrupted too).
        self.heal = True if self._dflash else heal
        self.tokens: list[int] = []
        self.state = None            # (base_tok (1,1) cpu, base_state (1,1,H) cpu, base_pos)
        self.base_logits = None      # (1,1,vocab) cpu fp32, predicts base_pos+1
        self.pending = None          # (1,R,vocab) cpu fp32 verified rows not yet consumed
        self.pending_tokens = []     # BUG 104: cache token id expected for each pending row
        self.pending_pos = 0         # BUG 104: sequence position of the first pending row
        self.resyncs = 0             # BUG 104: sampling deviations that forced rewind+recommit
        # Per-job seeded RNG (settings.seed). None = unseeded -> global random, the
        # byte-identical legacy draw path. _ensure_rng installs it once per job.
        self._rng = None
        self._rng_seed = None
        # Bonus-forward elimination: the decided bonus token whose KV is NOT yet in the
        # cache (it becomes row 0 of the next verify). last_state is the pre-final-norm
        # state of the last COMMITTED token (cache.current_seq_len - 1) -- the drafter's
        # (stale) state seed while a bonus is pending. expected_pos is the cache position
        # the next round must start at; any deviation triggers the re-commit fallback.
        # DFlash always runs bonus-eliminated (the anchor IS the pending bonus;
        # the legacy bonus-forward protocol has no aux-state counterpart).
        self._bonus_elim = True if self._dflash \
            else os.environ.get("EXL2_MTP_BONUS_ELIM", "1") != "0"
        self.pending_bonus = None    # int token id decided but not yet KV-committed
        self.last_state = None       # (1,1,H) cpu, state of token at expected_pos-1
        self.expected_pos = 0
        self.total_rounds = 0
        self.total_draft = 0
        self.total_acc = 0
        # per-phase wall clocks (seconds), for gen-cost accounting
        import time as _time
        self._time = _time
        self.t_gather = 0.0    # cross-process KV gather
        self.t_draft = 0.0     # drafter window (GPU, device 0)
        self.t_verify = 0.0    # W-token target verify forward
        self.t_bonus = 0.0     # bonus-commit forward_state (+ rewind sync)
        self.t_rewind = 0.0    # distributed set-seqlen round-trips
        self.t_accept = 0.0    # probabilistic acceptance (dense probs + residual sampling)

    # ------------------------------------------------------------------ begin
    def begin(self, prompt_ids: torch.Tensor, prefill_logits, prefill_state,
              aux=None, aux_p0: int = 0, prefill_start: int = 0):
        """Seed the base from a prefill ``forward_state`` result.

        ``pg.forward_state(prompt_ids, ...)`` caches the whole prompt and returns the
        last prompt token's logits (predicting position ``n_prompt``) and its
        pre-final-norm state -- exactly the first round's base, at no extra forward.

        DFlash: ``aux`` is the prefill's (rows, n_features*hidden) target aux states
        for the tokens prefilled THIS job (the whole prompt on a fresh cache, only
        the new suffix on a prompt-cache hit/restore); ``aux_p0`` is their first
        absolute position. They become the draft KV context; the heal re-commit
        then refreshes the boundary token's row.
        """
        if self._dflash:
            assert aux is not None, "DFlash begin() requires the prefill aux states"
            self.d.feed_context(aux, aux_p0)
        # Sparse draft head: count the prompt's tokens and rebuild the subset at this
        # job boundary (never mid-round -- captured draft graphs stay valid).
        if hasattr(self.d, "observe_tokens"):
            self.d.observe_tokens(prompt_ids)
            self.d.refresh_sparse_head()
        # Built-in MTP (own draft KV): seed the drafter from the prefill row states.
        # prefill_state covers only the tokens prefilled THIS job -- on a prompt-cache
        # hit/restore that is the suffix at absolute position prefill_start, so the
        # ids slice must match it (the committed prefix's own KV stays / is restored).
        if hasattr(self.d, "prefill_target"):
            self.d.prefill_target(prompt_ids[:, prefill_start:],
                                  prefill_state.float().cpu(), prefill_start)
        self.tokens = prompt_ids[0].tolist()
        n = len(self.tokens)
        self._n_prompt = n
        # prefill_state is (1, n_prompt, H): the state is captured before the
        # last_id_only narrowing, so take the last prompt token's row -- the same
        # (1, 1, H) the SP path gets by forwarding a single base token.
        state = prefill_state[:, -1:, :]
        self.state = (
            prompt_ids[:, -1:].clone().cpu(),
            state.float().cpu(),
            n - 1,
        )
        self.base_logits = prefill_logits[:, -1:, :].float().cpu()
        self.pending = None
        self.pending_tokens = []
        self.pending_pos = 0
        self.pending_bonus = None
        self.last_state = self.state[1]
        self.expected_pos = self.pg.cache.current_seq_len
        if self.heal:
            # Self-healing entry: re-commit the last prompt token (idempotent KV
            # rewrite + fresh pre-final-norm state), mirroring SP token_healing.
            self._commit_base()
        if self.verbose:
            print(f"[mtp-mp] begin: n_prompt={n} base_pos={n-1} heal={self.heal} "
                  f"cur={self.pg.cache.current_seq_len}", flush=True)

    # ------------------------------------------------------------------ base
    def _commit_base(self):
        """Re-establish a consistent base (fallback for a moved-out-from-under-us cache).

        Re-commits the token at ``base_pos = current_seq_len - 1``: an idempotent KV
        rewrite that also refreshes the pre-final-norm state and next-position logits.
        """
        base_pos = self.pg.cache.current_seq_len - 1
        if base_pos >= len(self.tokens):
            raise RuntimeError(
                f"[mtp-mp] commit_base: base_pos {base_pos} beyond tracked tokens "
                f"{len(self.tokens)}")
        base_tok = torch.tensor([[self.tokens[base_pos]]], dtype=torch.long)
        self.pg.mtp_set_seq_len(base_pos)
        if self._dflash:
            # The re-commit also refreshes the boundary token's draft context K/V
            # (mtp_set_seq_len trimmed the draft length to base_pos; this feed
            # overwrites that row and restores ctx_len = base_pos + 1).
            logits, state, aux = self.pg.forward_state(
                base_tok, last_id_only=True, cpu_logits=True, return_row_aux=True)
            self.d.feed_context(aux, base_pos)
        else:
            logits, state = self.pg.forward_state(base_tok, last_id_only=True, cpu_logits=True)
        if hasattr(self.d, "commit_bonus"):
            self.d.commit_bonus(base_tok, state.float().cpu(),
                                self.pg.cache.current_seq_len - 1)
        self.state = (base_tok, state.float().cpu(), self.pg.cache.current_seq_len - 1)
        self.base_logits = logits.float().cpu()
        # Re-commit restores an ALIGNED base: no pending bonus, fresh state/logits.
        self.pending_bonus = None
        self.last_state = self.state[1]
        self.expected_pos = self.pg.cache.current_seq_len
        if self.verbose:
            print(f"[mtp-mp] commit_base pos={self.state[2]} tok={self.tokens[base_pos]}",
                  flush=True)

    # ------------------------------------------------------------------ seeded RNG
    def _ensure_rng(self, settings):
        """Install a per-job seeded RNG when settings.seed is set (once per job).
        Unseeded (None) keeps self._rng = None so _rand() falls back to the global
        random module -- byte-identical to the legacy draw path."""
        seed = getattr(settings, "seed", None) if settings is not None else None
        if seed is None:
            return
        if self._rng is None or self._rng_seed != seed:
            self._rng = _random.Random(int(seed))
            self._rng_seed = seed

    def _rand(self):
        return self._rng.random() if self._rng is not None else _random.random()

    # ------------------------------------------------------------------ step
    def step(self, settings=None, tokenizer=None, sequence_ids=None,
             random_value=None, prefix_token=None, ban_tokens=None,
             filters=None) -> int:
        """Emit one token from the current round's accepted sequence.

        BUG 105: with ``settings`` (sampling) the round uses probabilistic speculative
        acceptance (see _round), so the emitted tokens are already decided -- step() just
        hands them out in order. Without ``settings``: greedy argmax acceptance. Consuming
        a token never advances current_seq_len: the accepted drafts' KV is already in the
        cache, and the round's bonus token is KV-committed by the NEXT round's verify
        (row 0) under bonus-forward elimination (or by the legacy bonus forward).
        """
        self._ensure_rng(settings)
        if not self.pending_tokens:
            # MTP (bonus-elim): decide the first bonus from the base logits so EVERY
            # round is mode B -- the exl3 reference always drafts from an uncommitted
            # bonus with the query at its position. (DFlash keeps mode A: its block
            # anchor must be a context-committed token.) Same distribution as the old
            # mode-A first round: the bonus is drawn from the target's base logits.
            if (not self._dflash and self._bonus_elim
                    and self.pending_bonus is None and self.base_logits is not None):
                allow = (MTPMPBatchDriver._filter_allow_mask(filters, self.base_logits.shape[-1])
                         if filters else None)
                if settings is None:
                    r = self.base_logits[0, 0]
                    if allow is not None:
                        r = r.masked_fill(~allow, float("-inf"))
                    self.pending_bonus = int(r.argmax())
                else:
                    if sequence_ids is None:
                        sequence_ids = torch.tensor([self.tokens], dtype=torch.long)
                    p = self._dense_probs(self.base_logits, settings, tokenizer,
                                          sequence_ids, ban_tokens, allow_mask=allow)
                    self.pending_bonus = self._sample_from(p, self._rand())
                if filters:
                    for f in filters:
                        f.feed(self.pending_bonus)
                # This bonus has NOT been emitted yet -- steady-state bonuses are the
                # last token of the PREVIOUS round's queue, but the first one comes
                # straight from the base logits. Queue it for emission BEFORE the
                # round runs (the round executes on the next step()): verify row 0
                # commits its KV either way, so dropping it from the stream loses the
                # reply's first token (the thought-channel opener) and desyncs the
                # emitted text / token history from the cache.
                self.pending_tokens = [self.pending_bonus]
            if not self.pending_tokens:
                self._round(settings, tokenizer, sequence_ids, ban_tokens, filters)
        tok = self.pending_tokens.pop(0)
        self.tokens.append(tok)
        return tok

    @staticmethod
    def _dense_probs(logits_row, settings, tokenizer, sequence_ids, ban_tokens,
                     allow_mask=None):
        """Full processed target distribution (vocab,) via the sampler's own pipeline.

        BUG 105 perf: ext_c.sample_probs runs the exact softmax/top_k/top_p/top_a/min_p/
        tfs/typical/post-temp pipeline and scatters the result densely in O(V). The old
        approach (sample_basic with return_top_tokens=vocab) hit an O(V^2) extraction loop
        and ran ~0.5 tok/s. Repetition/frequency/presence penalties and bans are applied
        first, exactly as sample() does. Exotic modifiers handled outside sample_basic
        (mirostat/xtc/dry/bias/cfg/temperature_last/smoothing) fall back to the exact
        full-distribution sampler path.
        """
        from exllamav2.ext import exllamav2_ext as ext_c
        vocab = logits_row.shape[-1]
        exotic = (settings.mirostat or settings.xtc_probability > 0.0
                  or settings.dry_multiplier > 0.0 or settings.token_bias is not None
                  or settings.cfg_scale is not None or settings.temperature_last
                  or settings.smoothing_factor > 0.0)
        if exotic:
            from exllamav2.generator.sampler import ExLlamaV2Sampler
            _, kt, kp, _, _ = ExLlamaV2Sampler.sample(
                logits_row, settings, sequence_ids, 0.5, tokenizer,
                None, vocab, blocked_tokens=ban_tokens,
            )
            p = torch.zeros(vocab, dtype=torch.float32)
            p.scatter_(0, kt[0, 0].long(), kp[0, 0].float())
            # Defensive: the sample_basic top-k extraction can drop mass if a
            # fake (prob-0) entry duplicates a real token id. Renormalize so
            # acceptance / _sample_from always see a proper distribution.
            total = float(p.sum())
            if total > 0.0 and abs(total - 1.0) > 1e-6:
                p = p / total
            return p

        lg = logits_row.clone().float()
        if (settings.token_repetition_penalty != 1.0
                or settings.token_frequency_penalty != 0.0
                or settings.token_presence_penalty != 0.0):
            ext_c.apply_rep_penalty(
                sequence_ids, settings.token_repetition_penalty,
                settings.token_repetition_range, settings.token_repetition_decay,
                settings.token_frequency_penalty, settings.token_presence_penalty, lg)
        if ban_tokens:
            lg[:, :, ban_tokens] = -1e30
        if allow_mask is not None:
            # Grammar/schema constraint for this row: a bool mask over the vocab.
            # Applied AFTER the penalty/bias passes so it always wins -- a filter
            # must never be overridden by a repetition or DRY boost.
            lg[:, :, ~allow_mask] = -1e30
        vs = tokenizer.get_vocab_size()
        if vs < vocab:
            lg[:, :, vs:] = float("-inf")
        out = torch.zeros((1, vocab), dtype=torch.float32)
        meta_filter = torch.empty(0, dtype=torch.bool, device="meta")
        ext_c.sample_probs(
            lg, settings.temperature, settings.top_k, settings.top_p, settings.top_a,
            settings.min_p, settings.tfs, settings.typical, out, meta_filter,
            1.0, settings.min_temp, settings.max_temp, settings.temp_exponent,
            settings.smoothing_factor)
        return out[0]

    @staticmethod
    def _sample_from(p, rv):
        """Sample a token id from a dense probability vector with uniform rv in [0,1)."""
        total = float(p.sum())
        if total > 0.0:
            cdf = torch.cumsum(p / total, dim=0)
        else:
            return 0
        idx = int(torch.searchsorted(cdf, torch.tensor(rv, dtype=torch.float32)).item())
        return min(max(idx, 0), len(p) - 1)

    def _round(self, settings=None, tokenizer=None, sequence_ids=None, ban_tokens=None,
               filters=None):
        self._ensure_rng(settings)
        # ---- begin a round ----
        # The cache must sit exactly where the previous round left it: committed tokens
        # only. A pending bonus (if any) is NOT in the cache yet -- the next verify writes
        # it as row 0. Any external move (token healing / banned-string rewind) falls back
        # to the aligned re-commit protocol.
        if self.state is None or self.pg.cache.current_seq_len != self.expected_pos:
            self.pending_bonus = None
            self._commit_base()
            if filters:
                # External trim moved the cache: resync the filters to the
                # committed emission history (the batch driver's _recommit_row
                # contract -- reset + re-feed).
                hist = self.tokens[getattr(self, "_n_prompt", 0):
                                   self.pg.cache.current_seq_len]
                for f in filters:
                    f.reset()
                    for t in hist:
                        f.feed(int(t))
        pos = self.pg.cache.current_seq_len
        mode_b = self._bonus_elim and self.pending_bonus is not None
        if sequence_ids is None:
            sequence_ids = torch.tensor([self.tokens], dtype=torch.long)
        _t = self._time.perf_counter()

        # 1. gather target K/V for the drafter (once per round)
        self.d.gather_target(self.pg)
        self.t_gather += self._time.perf_counter() - _t
        _t = self._time.perf_counter()

        # 2. draft a greedy window.
        # QUERY POSITION RULE (exl3 reference, generator.py: positions = kv_seqlens):
        # RoPE attention scores depend on RELATIVE query-key distances. exl3 inputs the
        # UNCOMMITTED bonus at pos over KV [0, pos-1] with the query at pos -> distances
        # [1, pos]. Mode B matches that exactly (query at pos). The old pos+1 shifted
        # every distance by +1: mild local damage, catastrophic long-context acceptance
        # (the 82k collapse -- long-range key matching needs exact relative positions).
        # Mode A inputs the last COMMITTED token at pos-1 (its key IS in the KV):
        #   MTP legacy: query at pos keeps distances [1, pos] (the +1 compensates the
        #     committed input key, exactly like the SP streaming path).
        #   DFlash: the anchor self-attends by design -> query at pos-1 (distance 0).
        # MTP (bonus-elim) no longer enters mode A: step() decides the first bonus from
        # the base logits so every round is mode B, like exl3.
        if mode_b:
            base_tok = torch.tensor([[self.pending_bonus]], dtype=torch.long)
            dpos = pos
            draft, _ = self.d.draft_window(base_tok, self.last_state, dpos, self.window)
            draft = draft.cpu()                                    # cat with CPU bonus; pipe needs CPU
            verify_ids = torch.cat([base_tok, draft], dim=-1)      # (1, W+1)
        else:
            base_tok, base_state, base_pos = self.state
            dpos = pos - 1 if self._dflash else pos
            draft, _ = self.d.draft_window(base_tok, base_state, dpos, self.window)
            draft = draft.cpu()
            verify_ids = draft                                     # (1, W)
        self.total_draft += draft.shape[-1]
        self.t_draft += self._time.perf_counter() - _t
        _t = self._time.perf_counter()

        # 3. verify: ONE target forward over the window, writing its KV.
        #    Mode A: vlogits[i] (draft[i] at pos+i) predicts pos+i+1; draft[0]'s predictor
        #            is base_logits.
        #    Mode B: row 0 is the pending bonus at pos -> vlogits[0] predicts pos+1 (the
        #            bonus forward's logits, for free); vlogits[k] (k>=1) predicts the
        #            token after draft[k-1], i.e. draft[k]'s position. Acceptance row for
        #            draft[k] is therefore vlogits[k] directly, and the bonus row is
        #            vlogits[m_acc] -- always in range (W+1 rows).
        #    return_row_states: per-row pre-final-norm states (graph state mode 2), so the
        #    next round's drafter can seed from the last accepted draft's state.
        #    NOTE: input_ids cross the worker pipes -- they MUST be CPU tensors.
        if self._dflash:
            # DFlash verify: the per-row AUX states (6-layer residual taps) replace
            # the final-norm states -- they become the next round's draft context.
            # Already CPU (the pipe boundary copies off the graph's static buffer).
            vlogits, vaux = self.pg.forward(verify_ids.cpu(), pos, verify_ids.shape[-1],
                                            1, False, graph_verify = True,
                                            return_row_aux = True)
            vstates = None
        elif self._bonus_elim:
            vlogits, vstates = self.pg.forward(verify_ids.cpu(), pos, verify_ids.shape[-1],
                                               1, False, graph_verify = True,
                                               return_row_states = True)
            # Static graph buffer: consume (copy off device) before the next replay.
            vstates = vstates.cpu()
        else:
            vlogits = self.pg.forward(verify_ids.cpu(), pos, verify_ids.shape[-1], 1, False,
                                      graph_verify = True)
            vstates = None
        self.t_verify += self._time.perf_counter() - _t
        vlogits = vlogits.float().cpu()

        # 4. acceptance.
        draft_flat = draft[0].tolist()
        W = draft.shape[-1]
        if settings is None:
            # Greedy: longest draft prefix the target's argmax agrees with; bonus = argmax.
            m_acc = 0
            if filters:
                # Filtered greedy: serial masked argmax -- the mask at draft k
                # reflects the filter state advanced over the accepted prefix.
                V = vlogits.shape[-1]

                def _masked_argmax(row):
                    allow = MTPMPBatchDriver._filter_allow_mask(filters, V)
                    r = row[0, 0]
                    if allow is not None:
                        r = r.masked_fill(~allow, float("-inf"))
                    return int(r.argmax())

                for k in range(W):
                    row = (vlogits[:, k:k + 1, :] if mode_b else
                           (self.base_logits if k == 0 else vlogits[:, k - 1:k, :]))
                    pred = _masked_argmax(row)
                    if pred == draft_flat[k]:
                        m_acc = k + 1
                        for f in filters:
                            f.feed(pred)
                    else:
                        break
                bonus_row = (vlogits[:, m_acc:m_acc + 1, :] if mode_b else
                             (self.base_logits if m_acc == 0
                              else vlogits[:, m_acc - 1:m_acc, :]))
                bonus_id = _masked_argmax(bonus_row)
                for f in filters:
                    f.feed(bonus_id)
            else:
                v_argmax = vlogits[0].argmax(dim=-1).tolist()
                if mode_b:
                    for k in range(W):
                        if v_argmax[k] == draft_flat[k]:
                            m_acc = k + 1
                        else:
                            break
                    bonus_row = vlogits[:, m_acc:m_acc + 1, :]
                else:
                    bonus_pred = int(self.base_logits[0, 0].argmax())
                    for k in range(W):
                        pred = bonus_pred if k == 0 else v_argmax[k - 1]
                        if pred == draft_flat[k]:
                            m_acc = k + 1
                        else:
                            break
                    bonus_row = self.base_logits if m_acc == 0 else vlogits[:, m_acc - 1:m_acc, :]
                bonus_id = int(bonus_row[0, 0].argmax())
        else:
            # BUG 105: probabilistic speculative acceptance (exact target distribution).
            # The draft is greedy, so q_k is a point mass on draft_flat[k]: accept draft[k]
            # with probability p_target_k(draft[k]); on rejection resample from the residual
            # normalize(max(0, p_target_k - q_k)) and end the round. NO extra forward on
            # rejection. The emitted distribution is exactly target-autoregressive even
            # though mode B's drafts come from a stale state -- draft quality only affects
            # acceptance RATE, never correctness.
            _t = self._time.perf_counter()
            m_acc = 0
            bonus_id = None
            # Extend the penalty history with each accepted draft so p_target_k matches
            # plain autoregressive sampling (which sees all prior emitted tokens).
            seq = sequence_ids
            V = vlogits.shape[-1]
            for k in range(W):
                # Slice (not integer) index to keep the (1, 1, vocab) shape the sampler
                # requires; vlogits[:, k-1, :] would drop a dim -> (1, vocab) -> crash.
                if mode_b:
                    row = vlogits[:, k:k + 1, :]
                else:
                    row = self.base_logits if k == 0 else vlogits[:, k - 1:k, :]
                allow = (MTPMPBatchDriver._filter_allow_mask(filters, V)
                         if filters else None)
                p = self._dense_probs(row, settings, tokenizer, seq, ban_tokens,
                                      allow_mask=allow)
                dk = draft_flat[k]
                if self._rand() < float(p[dk]):
                    m_acc = k + 1
                    seq = torch.cat([seq, torch.tensor([[dk]], dtype=torch.long)], dim=-1)
                    if filters:
                        for f in filters:
                            f.feed(dk)
                    continue
                resid = p.clone()
                resid[dk] = 0.0
                s = float(resid.sum())
                resid = resid / s if s > 1e-12 else p
                bonus_id = self._sample_from(resid, self._rand())
                break
            if bonus_id is None:
                last_row = vlogits[:, W:W + 1, :] if mode_b else vlogits[:, W - 1:W, :]
                allow = (MTPMPBatchDriver._filter_allow_mask(filters, V)
                         if filters else None)
                pW = self._dense_probs(last_row, settings, tokenizer, seq, ban_tokens,
                                       allow_mask=allow)
                bonus_id = self._sample_from(pW, self._rand())
            if filters:
                for f in filters:
                    f.feed(bonus_id)
            self.t_accept += self._time.perf_counter() - _t
        self.total_acc += m_acc
        self.total_rounds += 1
        if self.verbose:
            print(f"[mtp-mp] round pos={pos} acc={m_acc}/{W} mode={'B' if mode_b else 'A'}",
                  flush=True)
        elif self.total_rounds % 50 == 0:
            st = self.stats()
            print(f"[mtp-mp] {st['rounds']} rounds acc/round={st['acc_per_round']} "
                  f"emit/round={st['emitted_per_round']} ms/round={st['ms/round']}", flush=True)

        # 5. rewind past the unaccepted tail; seed the next round.
        # Mode B: row 0 is the bonus at pos, so accepted draft d_k sits at pos+1+k and
        # m_acc accepted drafts commit through pos+m_acc -> rewind to pos+m_acc+1.
        # Mode A: drafts start at pos -> rewind to pos+m_acc (original protocol).
        _t = self._time.perf_counter()
        rewind_to = pos + m_acc + 1 if mode_b else pos + m_acc
        self.pg.mtp_set_seq_len(rewind_to)
        # Built-in MTP: advance the drafter's own KV over the accepted rows using
        # the target's verified per-row states (mode B row 0 is the pending bonus).
        if hasattr(self.d, "commit_accepted") and vstates is not None:
            n_acc_rows = m_acc + 1 if mode_b else m_acc
            if n_acc_rows > 0:
                self.d.commit_accepted(verify_ids[:, :n_acc_rows].cpu(),
                                       vstates[:, :n_acc_rows].float().cpu(), pos)
        self.t_rewind += self._time.perf_counter() - _t
        _t = self._time.perf_counter()
        self.pending_tokens = draft_flat[:m_acc] + [bonus_id]
        if _dbg_tokens_on():
            with torch.no_grad():
                if mode_b:
                    _rows = vlogits[0, :W]
                else:
                    _rows = torch.cat([self.base_logits[0, :1], vlogits[0, :W - 1]], dim=0)
                _tgt = _rows.argmax(dim=-1).tolist()
                _p = _rows.softmax(dim=-1).gather(
                    1, torch.tensor(draft_flat, dtype=torch.long).unsqueeze(1)).squeeze(1).tolist()
            _eagle_dbg_round("", pos, mode_b, W, draft_flat, _tgt, _p, m_acc,
                             bonus_id, self.pending_tokens, tokenizer)
        # Sparse draft head: count the round's committed tokens (accepted drafts + bonus).
        if hasattr(self.d, "observe_tokens"):
            self.d.observe_tokens(torch.tensor([self.pending_tokens], dtype=torch.long))
        # Mode B's first pending token (draft[0]) sits at pos+1 -- the bonus at pos was
        # already emitted at the end of the previous round.
        self.pending_pos = pos + 1 if mode_b else pos
        if self._bonus_elim:
            # NO bonus forward. The bonus token's KV/logits/state come from row 0 of the
            # NEXT verify. Track the state of the last COMMITTED token (rewind_to-1):
            #   mode B: row m_acc holds it for EVERY m_acc -- m_acc>0 -> d_{m_acc-1} at
            #           pos+m_acc (row i = d_{i-1} at pos+i); m_acc=0 -> the bonus itself
            #           (row 0 at pos).
            #   mode A: m_acc>0 -> row m_acc-1 (d_{m_acc-1} at pos+m_acc-1); m_acc=0 ->
            #           the aligned base state (token at pos-1, not in this window).
            if self._dflash:
                # Feed the accepted rows' aux states into the draft KV context:
                # mode B = [bonus, accepted drafts] at pos; mode A = the anchor's
                # stored row + accepted drafts at pos-1. Overwrites the block's
                # noise K/V; ctx_len lands exactly at rewind_to. No state seed.
                self.d.feed_verify(vaux, m_acc, pos, mode_b)
                self.last_state = None
                committed_tok = draft_flat[m_acc - 1] if m_acc > 0 else \
                    (int(self.pending_bonus) if mode_b else int(self.tokens[pos - 1]))
            elif mode_b:
                self.last_state = vstates[:, m_acc:m_acc + 1, :].float().cpu()
                committed_tok = draft_flat[m_acc - 1] if m_acc > 0 else int(self.pending_bonus)
            else:
                if m_acc > 0:
                    self.last_state = vstates[:, m_acc - 1:m_acc, :].float().cpu()
                else:
                    self.last_state = self.state[1]
                committed_tok = draft_flat[m_acc - 1] if m_acc > 0 else int(self.tokens[pos - 1])
            self.pending_bonus = bonus_id
            self.expected_pos = rewind_to
            self.state = (torch.tensor([[committed_tok]], dtype=torch.long),
                          self.last_state, self.expected_pos - 1)
        else:
            # Legacy protocol: commit the bonus with a dedicated 1-token forward_state.
            base_tok = torch.tensor([[bonus_id]], dtype=torch.long)
            logits, state = self.pg.forward_state(base_tok, last_id_only=True, cpu_logits=True)
            if hasattr(self.d, "commit_bonus"):
                self.d.commit_bonus(base_tok, state.float().cpu(),
                                    self.pg.cache.current_seq_len - 1)
            self.state = (base_tok, state.float().cpu(), self.pg.cache.current_seq_len - 1)
            self.base_logits = logits.float().cpu()
            self.pending_bonus = None
            self.last_state = self.state[1]
            self.expected_pos = self.pg.cache.current_seq_len
        self.t_bonus += self._time.perf_counter() - _t
        if self.verbose:
            print(f"[mtp-mp] bonus={bonus_id} committed_pos={self.expected_pos}", flush=True)

    # ------------------------------------------------------------------ stats
    def stats(self):
        r = max(self.total_rounds, 1)
        s = {
            "rounds": self.total_rounds,
            "drafted": self.total_draft,
            "accepted": self.total_acc,
            "acc_per_round": round(self.total_acc / r, 3),
            "emitted_per_round": round((self.total_acc + self.total_rounds) / r, 3),
        }
        if self.total_rounds:
            s.update({
                "ms/round": {
                    "gather": round(self.t_gather / r * 1000, 2),
                    "draft": round(self.t_draft / r * 1000, 2),
                    "verify": round(self.t_verify / r * 1000, 2),
                    "rewind": round(self.t_rewind / r * 1000, 2),
                    "bonus": round(self.t_bonus / r * 1000, 2),
                    "accept": round(self.t_accept / r * 1000, 2),
                },
                "overhead_ms/token": round(
                    (self.t_gather + self.t_draft + self.t_verify + self.t_rewind
                     + self.t_bonus + self.t_accept) / max(self.total_acc + self.total_rounds, 1) * 1000, 2),
            })
        return s


_accept_pool = None
_accept_threads_set = False


def _set_accept_threads():
    # torch.set_num_threads is PROCESS-GLOBAL and re-initializes the intra-op
    # thread pool; it is NOT safe to call concurrently. Set it ONCE (before the
    # pool fans out), never per precompute call: at B>1 several accept workers
    # used to call it simultaneously every round, racing the OMP runtime into a
    # 100%-CPU spin-contend with the GPUs idle (the concurrent-request stall).
    global _accept_threads_set
    if not _accept_threads_set:
        torch.set_num_threads(4)
        _accept_threads_set = True


def _get_accept_pool():
    """Thread pool for per-row acceptance precompute. The sampler ext kernels
    (apply_rep_penalty / sample_probs) wrap their compute in Py_BEGIN_ALLOW_THREADS
    and torch CPU ops release the GIL during execution, so independent rows truly
    parallelize -- same kernels, same math, same random-draw ORDER (draws happen in
    the serial per-row walk, not in the workers), hence the emitted distribution is
    unchanged. At B=4 the serial accept was ~9 ms/round; threaded it is ~1 ms."""
    global _accept_pool
    if _accept_pool is None:
        _set_accept_threads()
        from concurrent.futures import ThreadPoolExecutor
        _accept_pool = ThreadPoolExecutor(
            max_workers=min(8, os.cpu_count() or 4), thread_name_prefix="mtp-accept")
    return _accept_pool


_accept_tls = threading.local()

# One-shot latch for the filter-mask fallback warnings (per process).
_FILTER_MASK_WARNED = False


def _topk_pair(p, tok, k):
    """Top-k reporting pair from a dense (V,) distribution: ((1,1,k) ids,
    (1,1,k) probs, selected token's own prob). Mirrors the SP streaming path's
    torch.topk(p, return_top_tokens) at consumption (streaming.py)."""
    tv, ti = torch.topk(p, k)
    return (ti.view(1, 1, k).long(), tv.view(1, 1, k).float(), float(p[tok]))


def _accept_fast_eligible(st_, row_filters_):
    """Rows whose whole-window accept probs are outcome-independent (no penalties /
    exotic modifiers / stateful grammar filters). Shared by the precompute gate and
    the pre-draft temperature-matched sampling gate so a sampled draft ALWAYS lands
    on the generalized-q fast path (never the point-mass serial walk)."""
    if st_ is None:
        return False
    if (st_.token_repetition_penalty != 1.0
            or st_.token_frequency_penalty != 0.0
            or st_.token_presence_penalty != 0.0
            or st_.mirostat or st_.xtc_probability > 0.0
            or st_.dry_multiplier > 0.0 or st_.token_bias is not None
            or st_.cfg_scale is not None or st_.temperature_last
            or st_.smoothing_factor > 0.0):
        return False
    if row_filters_ and any(not getattr(f, "is_ban_filter", False)
                            for f in row_filters_):
        return False
    return True


def _accept_precompute(vl, settings, tokenizer, seq, ban, d, W, allow_mask=None,
                       ban_filters=None, top_k=0, qinfo=None):
    """Dense target probs + CDFs for one row's whole verify window, for the
    penalty-free fast path (probs at row k then do not depend on which earlier
    drafts were accepted, so all W+1 rows can be computed up front -- and in
    parallel across slots). Residual CDFs remove the draft's point mass exactly
    as the serial walk's normalize(max(0, p - q_k)) does.

    ban_filters (RegexBanFilter list): the ban mask at position k depends only
    on the tail + drafts[:k] -- and position k is only REACHED when every
    earlier draft was accepted (a rejection ends the round), so the whole
    window's masks are precomputable on a state clone fed along the draft
    chain. The caller feeds the real filters the accepted tokens afterwards.

    PERF: every vocab-sized buffer is THREAD-LOCAL and reused, and every torch op
    writes via out=. Fresh 1-4 MB allocations per op (stack/cumsum/clone/where)
    page-fault-serialize the worker threads through the kernel mmap path --
    measured ~15 ms/round at B=4 with allocations vs ~3 ms with reuse. The
    non-exotic sampler pipeline is inlined here (eligibility guarantees no
    penalties/exotic modifiers) to keep the ext call's output buffer reusable;
    the serial fallback keeps using MTPMPDriver._dense_probs verbatim."""
    # 4 intra-op threads keeps the vocab-sized cumsum/div/where glue fast without
    # oversubscribing OMP across workers. Set ONCE via the latch (process-global;
    # calling torch.set_num_threads concurrently from the B>1 accept workers raced
    # the OMP runtime into a 100%-CPU spin -- the concurrent-request stall). The
    # serial (B=1) path lands here too, so the latch covers it without the pool.
    _set_accept_threads()
    from exllamav2.ext import exllamav2_ext as ext_c
    V = vl.shape[-1]
    buf = getattr(_accept_tls, "buf", None)
    if buf is None or buf["P"].shape[0] != W + 1 or buf["P"].shape[1] != V:
        buf = _accept_tls.buf = {
            "lg": torch.empty(V, dtype=torch.float32),
            "out": torch.empty(V, dtype=torch.float32),
            "P": torch.empty(W + 1, V, dtype=torch.float32),
            "C": torch.empty(W + 1, V, dtype=torch.float32),
            "R": torch.empty(W + 1, V, dtype=torch.float32),
            "RC": torch.empty(W + 1, V, dtype=torch.float32),
            "idx": torch.arange(W, dtype=torch.long),
            "meta": torch.empty(0, dtype=torch.bool, device="meta"),
        }
    lg, out, P, C, R, RC = (buf["lg"], buf["out"], buf["P"], buf["C"],
                            buf["R"], buf["RC"])
    vs = tokenizer.get_vocab_size()
    clones = [f.state_clone() for f in ban_filters] if ban_filters else None
    for k in range(W + 1):
        lg.copy_(vl[k])
        if ban:
            lg[ban] = -1e30
        if allow_mask is not None:
            lg[~allow_mask] = -1e30
        if clones:
            for c in clones:
                c.apply_ban(lg)
        if vs < V:
            lg[vs:] = float("-inf")
        ext_c.sample_probs(
            lg.view(1, 1, V), settings.temperature, settings.top_k, settings.top_p,
            settings.top_a, settings.min_p, settings.tfs, settings.typical,
            out.view(1, V), buf["meta"],
            1.0, settings.min_temp, settings.max_temp, settings.temp_exponent,
            settings.smoothing_factor)
        P[k].copy_(out)
        if clones and k < W:
            for c in clones:
                c.feed(d[k])
    torch.cumsum(P, dim=-1, out=C)
    R.copy_(P)
    # Only the W draft rows carry a point mass to remove; row W is the bonus row
    # (sampled from C[W], its residual is never used).
    A = None
    S = None
    if qinfo is None:
        R[buf["idx"], torch.tensor(d, dtype=torch.long)] = 0.0
        s = R.sum(dim=-1, keepdim=True)
    else:
        # Sampled draft: q_k is a distribution over the selector's top-k candidates
        # (zero elsewhere). Residual = normalize(max(0, p - q_k)); accept threshold
        # min(1, p(d_k)/q_k(d_k)). Speculative-sampling exact for any q.
        for k in range(W):
            cand_k, qd_k, _qc = qinfo[k]
            R[k, cand_k] -= qd_k
        R.clamp_(min=0.0)
        s = R.sum(dim=-1, keepdim=True)
        A = torch.empty(W, dtype=torch.float32)
        for k in range(W):
            _qc = qinfo[k][2]
            A[k] = min(1.0, float(P[k, d[k]]) / _qc) if _qc > 1e-12 else 1.0
        S = s[:W].squeeze(-1).clone()
    torch.div(R, s, out=R)
    torch.where(s > 1e-12, R, P, out=R)
    torch.cumsum(R, dim=-1, out=RC)
    tops = None
    if top_k > 0:
        # Extract top-k HERE, while this row's thread-local P/R buffers are still
        # live: the accept walk reads them after other rows' precomputes may have
        # reused the same worker's buffers. Small fresh (W+1, k) tensors only.
        pv, pt = torch.topk(P, top_k, dim=-1)
        if W > 0:
            rv, rt = torch.topk(R[:W], top_k, dim=-1)
        else:
            rv = torch.empty(0, top_k, dtype=torch.float32)
            rt = torch.empty(0, top_k, dtype=torch.long)
        tops = (pt, pv, rt, rv)
    if qinfo is not None:
        return P, C, RC, tops, A, S
    return P, C, RC, tops


class MTPMPBatchDriver:
    """
    Multi-batch MTP driver for the MP slot scheduler: one independent mode-B state
    machine per cache row, advanced by shared batched rounds.

    Every round is the scalar driver's mode B, generalized to B rows: the verify window
    is [pending_bonus, draft_0 .. draft_{W-1}] (B, W+1) at each row's own position; row
    0's logits predict draft_0, row k's predict draft_k, row m_acc's give the next bonus.
    Acceptance, rewind and the bonus-elimination invariant are per-row; the KV rewrite,
    the drafter and the acceptance bookkeeping never mix rows. The first round after
    begin_row uses the bonus sampled from the prefill (heal) logits, so there is no
    separate mode-A shape -- one (B, W+1) graph per batch size serves every round.

    The target KV bookkeeping (cache.seq_lens / window_begs) is owned by this driver via
    the distributed row setters; the batched forward itself never advances it.
    """

    def __init__(self, pg, drafter, window: int = 6, heal: bool = True):
        self.pg = pg
        self.drafter = drafter
        self.W = window
        self.heal = heal
        self.rows = {}
        self.mtp_rounds = 0
        self.mtp_acc = 0
        self.mtp_drafts = 0
        self.mtp_emitted = 0
        import time as _time
        self._time = _time
        self.t_round = 0.0
        self.t_gather = 0.0
        self.t_draft = 0.0
        self.t_verify = 0.0
        self.t_accept = 0.0
        self.t_pre = 0.0
        self.t_rewind = 0.0
        # Draft-quality instrument: fraction of draft tokens equal to the target's
        # argmax on the same verify rows (separates draft degradation from accept math).
        self.draft_agree_sum = 0
        self.draft_agree_n = 0
        # Per-batch-index and per-draft-position split (localizes multi-row bugs).
        self.agree_bi = {}
        self.agree_k = [0] * 16
        self.agree_kn = [0] * 16
        # Acceptance-gated draft bypass (EXL2_MTP_ACC_BYPASS, default ON). With
        # near-zero acceptance a draft+verify round emits ~1 token yet costs a
        # (W+1)-row verify + draft window + accept walk -- strictly more than a
        # plain decode step. When rolling acceptance stays near zero, run 1-row
        # rounds (skip the draft window; the q_len=1 verify rides the decode-shaped
        # graph) so speculation never taxes base gen T/s. Periodic probe windows
        # re-measure acceptance and restore drafting when it recovers. Applies to
        # every drafter on this driver (EAGLE, assistant MTP, built-in MTP).
        self._bypass_enabled = os.environ.get("EXL2_MTP_ACC_BYPASS", "1") != "0"
        self._bypass = False
        self._bypass_rounds = 0
        self._next_probe = 256
        self._probe_left = 0
        self._probe_acc = 0.0
        self._probe_rounds = 0
        self._acc_ema = 0.0
        self._full_rounds = 0
        # Ctx-adaptive draft window (EXL2_MTP_ADAPTIVE_W, default ON): shrink W
        # when long-context acceptance drops, grow it back when acceptance is
        # high. Uses the same acc EMA as the bypass plus per-round cost EMAs.
        self._adaptive_enabled = os.environ.get("EXL2_MTP_ADAPTIVE_W", "1") != "0"
        self._ad_draft_step = 0.0
        self._ad_draft_const = 0.0
        self._ad_nondraft = 0.0
        self._ad_W = int(window)
        self._ad_next_eval = 32

    # -- per-row lifecycle -------------------------------------------------

    def begin_row(self, r: int, prompt_ids: torch.Tensor, logits, state,
                  settings=None, tokenizer=None, seq_ids=None, ban_tokens=None,
                  full_states=None, prefill_start: int = 0, filters=None,
                  top_k: int = 0, aux=None, aux_p0: int = 0):
        """Arm row r after its prefill. ``logits``/``state`` are the prefill's last-row
        outputs (None forces the heal recommit). The first bonus is decided here and
        queued for emission; its KV is committed by the first verify round (mode B).
        ``full_states`` (1, S, H) per-position target states prefills the built-in
        drafter's own row KV (the assistant drafter gathers KV instead). The states
        cover only the tokens prefilled THIS job: on a prompt-cache hit/clone/restore
        that is the suffix at absolute position ``prefill_start``."""
        # New job = new acceptance regime (fresh prompts can accept well even when
        # continuations collapse): give drafting a fresh 24-round trial.
        if self._bypass:
            self._bypass = False
            self._full_rounds = 0
            self._acc_ema = 0.0
            self._ad_W = int(self.W)
            self._probe_left = 0
        if full_states is not None and hasattr(self.drafter, "prefill_target_row"):
            self.drafter.prefill_target_row(r, prompt_ids[:, prefill_start:],
                                            full_states.float().cpu(), prefill_start)
        # DFlash: the prefill aux taps become this row's draft context KV. aux
        # covers only the tokens prefilled THIS job, at absolute position aux_p0.
        if getattr(self.drafter, "is_dflash", False) and aux is not None:
            self.drafter.feed_context_row(r, aux, aux_p0)
        # Sparse draft head: count the prompt's tokens and rebuild the subset at this
        # job boundary (never mid-round). A changed subset invalidates the captured
        # batch draft graphs; they recapture lazily on the next round. Other active
        # rows keep decoding -- their pending drafts are just tokens, acceptance is
        # always against the target's full-head logits.
        if hasattr(self.drafter, "observe_tokens"):
            self.drafter.observe_tokens(prompt_ids)
            self.drafter.refresh_sparse_head()
        n_prompt = prompt_ids.shape[-1]
        tokens = prompt_ids[0].tolist()
        if logits is not None:
            logits = logits[:, -1:, :].float().cpu()
        if state is not None:
            # Normalize to CPU float: rounds mix rows at different lifecycle stages
            # (first-round GPU states vs later-round CPU copies) into one batch tensor.
            state = state[:, -1:, :].float().cpu()
        last_tok = int(tokens[-1])
        self.pg.mtp_set_seq_len_row(r, n_prompt)
        if self.heal or logits is None or state is None:
            # Heal: recommit the last prompt token through the decode path (idempotent
            # KV rewrite) for a fresh, decode-aligned state + logits (BUG 90a/93).
            self.pg.mtp_set_seq_len_row(r, n_prompt - 1)
            logits, state = self.pg.forward_state_row(
                r, prompt_ids[:, -1:], last_id_only=True)
            # Normalize the heal outputs too: rounds cat states across rows at
            # different lifecycle stages, so every stored state must be CPU float.
            logits = logits.float().cpu()
            state = state.float().cpu()
        # Grammar/schema filters for this row (may be None). They are stateful: each
        # accepted token must be fed back before the next mask is computed, so a row
        # carrying filters always takes the serial acceptance walk (never the
        # parallel precompute, which assumes probs are independent of the outcome).
        if filters:
            for f in filters:
                f.begin("")
        # Per-row seeded RNG (settings.seed). Offset by the row so concurrent rows
        # with the same seed don't draw identical streams. None = unseeded (legacy).
        _seed = getattr(settings, "seed", None) if settings is not None else None
        row_rng = _random.Random(int(_seed) + r) if _seed is not None else None
        bonus, bonus_top = self._first_bonus(logits, settings, tokenizer, seq_ids,
                                             ban_tokens, filters=filters, top_k=top_k,
                                             rng=row_rng)
        # The bonus is the FIRST token this row emits, so the filter must consume it
        # now -- the next round's mask is computed from the state after it.
        if filters:
            for f in filters:
                f.feed(bonus)
        # Reasoning budget (batch path): per-row observer + forcing queue, the
        # scalar streaming path's hook applied at the batch accept point. Built-in
        # drafters keep recurrent state that cannot rewind for forced tokens --
        # skip there (same notice as the scalar path).
        budget = None
        if settings is not None and int(getattr(settings, "reasoning_budget_tokens", 0) or 0) > 0:
            if getattr(self.drafter, "is_builtin", False):
                if not getattr(self, "_budget_builtin_noted", False):
                    self._budget_builtin_noted = True
                    print("[reasoning-budget] ignored: built-in MTP cannot rewind "
                          "the recurrent state for forced tokens", flush=True)
            else:
                budget = ExLlamaV2ReasoningBudget(tokenizer, settings)
                if not budget.enabled:
                    budget = None
                elif bonus is not None:
                    # The bonus is the row's FIRST emitted token; the accept-walk
                    # observer only sees tokens from round 1 onward. Feed it now so
                    # a multi-token reasoning opener (Muse " to=self<|message|>")
                    # whose first piece lands here is still detected -- otherwise
                    # in_reasoning never arms and the thought phase runs unbounded.
                    budget.observe(bonus)
        self.rows[r] = {
            "tokens": tokens,
            "pending": [bonus],
            "pending_top": [bonus_top],
            "pending_bonus": bonus,
            "last_state": state,
            "expected_pos": n_prompt,
            "n_prompt": n_prompt,
            "base_logits": logits,
            "base_tok": last_tok,
            "filters": filters or None,
            "budget": budget,
            "forcing": False,
            "rng": row_rng,
        }
        if os.environ.get("EXL2_BATCH_THINK_DBG", "0") == "1":
            _sl = self.pg.cache.seq_lens[r]
            _bt = tokenizer.decode(torch.tensor([[bonus]], dtype=torch.long),
                                   decode_special_tokens=True)[0] if tokenizer else "?"
            print(f"[think-dbg] row {r} n_prompt={n_prompt} seq_len={_sl} "
                  f"first_bonus={bonus} {_bt!r} heal={self.heal} "
                  f"budget={budget is not None} "
                  f"enabled={budget.enabled if budget else None} "
                  f"end_tag={(budget.end_tag if budget else None)!r} "
                  f"in_reasoning={budget.in_reasoning if budget else None}",
                  flush=True)

    def finish_row(self, r: int):
        self.rows.pop(r, None)

    @staticmethod
    def _filter_allow_mask(filters, vocab):
        """Union the allowed-token sets of every filter into one bool vocab mask.

        Filters expose either a precomputed logit mask (can_mask_logits) or an
        allowed-token list (next()/get_next()). Both are supported here so a row can
        carry the same grammar filters the sequential path uses. Returns None when
        there is nothing to constrain (no filters, or every filter is inert), which
        keeps the unconstrained fast path byte-identical.
        """
        if not filters:
            return None
        global _FILTER_MASK_WARNED
        mask = None
        for f in filters:
            try:
                allow = None
                # Ban-type filters (RegexBanFilter) expose a direct bool
                # allow-mask: no allowed-set enumeration, one O(vocab) fill +
                # a small scatter of the banned ids.
                _am = getattr(f, "allow_mask", None)
                if callable(_am):
                    allow = _am(vocab)
                    if allow is None:
                        continue      # nothing banned at this state
                # A COMPLETED formatter allows only EOS (FormatterFilter.next()
                # semantics). The raw engine enumeration can be empty in that
                # state, which would silently drop the constraint and let the row
                # run on unconstrained after its JSON document finished.
                elif callable(getattr(f, "is_completed", None)) and f.is_completed():
                    allow = torch.zeros(vocab, dtype=torch.bool)
                    eos = getattr(getattr(f, "tokenizer", None), "eos_token_id", None)
                    if eos is not None and 0 <= int(eos) < vocab:
                        allow[int(eos)] = True
                else:
                    # Do NOT call f.mask_logits() here. formatron's FormatterFilter
                    # routes mask_logits through kbnf's TRITON kernel when triton is
                    # importable, and this runs on the scheduler thread on a CPU
                    # tensor -- that is a cross-thread CUDA launch from a thread that
                    # does not own the device context, and it hangs the process while
                    # the other TP ranks block in the next NCCL collective until the
                    # 120 s watchdog aborts the job (observed as "Fatal Python error:
                    # Aborted" with ranks 1-3 reporting WorkNCCL timeout).
                    #
                    # Instead take the CPU-side allowed-token set: get_next(mask=True)
                    # primes compute_allowed_tokens (pure CPU), then the engine writes
                    # the ids straight into an int64 buffer. No Python list round-trip:
                    # inside a JSON string the allowed set is ~100k ids, and
                    # list()->as_tensor cost ~10 ms per draft step; the buffer write +
                    # vectorized index fill is a fraction of that.
                    eng = getattr(getattr(f, "_formatter", None), "_engine", None)
                    if eng is not None and hasattr(eng, "write_allowed_token_ids_to_buffer"):
                        f.get_next(mask=True)
                        n = int(eng.get_number_of_allowed_token_ids())
                        allow = torch.zeros(vocab, dtype=torch.bool)
                        if n > 0:
                            buf = torch.empty(n, dtype=torch.int64)
                            eng.write_allowed_token_ids_to_buffer(buf.data_ptr(), n)
                            idx = buf[(buf >= 0) & (buf < vocab)]
                            allow[idx] = True
                    if allow is None:
                        pt, _et = f.get_next()
                        if pt is None:
                            continue      # filter is inert (e.g. already satisfied)
                        allow = torch.zeros(vocab, dtype=torch.bool)
                        idx = torch.as_tensor(list(pt), dtype=torch.long)
                        idx = idx[(idx >= 0) & (idx < vocab)]
                        allow[idx] = True
            except Exception as _fe:
                # A filter that cannot produce a mask must not wedge the row: fall
                # back to unconstrained for this step rather than raising mid-round.
                if not _FILTER_MASK_WARNED:
                    _FILTER_MASK_WARNED = True
                    print(f"[mtp-mp-batch] WARNING: a grammar filter raised while "
                          f"building its allowed-token mask ({type(_fe).__name__}: "
                          f"{_fe}); constraint dropped for this step (further "
                          f"occurrences silent)", flush=True)
                continue
            mask = allow if mask is None else (mask & allow)
        if mask is not None and not bool(mask.any()):
            # Empty intersection would make every logit -inf; drop the constraint
            # instead of emitting NaN probabilities.
            if not _FILTER_MASK_WARNED:
                _FILTER_MASK_WARNED = True
                print("[mtp-mp-batch] WARNING: grammar filter allowed-set "
                      "intersection is empty; constraint dropped for this step "
                      "(further occurrences silent)", flush=True)
            return None
        return mask

    def _first_bonus(self, logits, settings, tokenizer, seq_ids, ban_tokens=None,
                     filters=None, top_k=0, rng=None):
        """Returns (token, top) where top is None unless top_k > 0, else the
        _topk_pair of the distribution the bonus was drawn from. rng: the row's
        seeded RNG (None = global random, the legacy draw path)."""
        import random as _random
        # settings is None -> greedy, exactly the scalar driver's contract. Any real
        # settings object goes through the full sampler pipeline (_dense_probs handles
        # temp/top_k/exotic modifiers/bans), so low-temperature + bias/DRY/etc. requests
        # keep their exact semantics.
        allow = None
        if filters:
            allow = MTPMPBatchDriver._filter_allow_mask(filters, logits.shape[-1])
        if settings is None:
            lg = logits
            if allow is not None:
                lg = logits.clone()
                lg[:, :, ~allow] = -1e30
            tok = int(lg.argmax(dim=-1).item())
            top = (_topk_pair(torch.softmax(lg[0, -1].float(), dim=-1), tok, top_k)
                   if top_k > 0 else None)
            return tok, top
        if seq_ids is None:
            seq_ids = torch.zeros((1, 0), dtype=torch.long)
        probs = MTPMPDriver._dense_probs(logits, settings, tokenizer, seq_ids,
                                         ban_tokens, allow_mask=allow)
        tok = MTPMPDriver._sample_from(probs, rng.random() if rng is not None else _random.random())
        top = _topk_pair(probs, tok, top_k) if top_k > 0 else None
        return tok, top

    def _row_rand(self, r):
        """Per-row seeded draw (settings.seed at begin_row). Unseeded rows fall back
        to the global random module -- byte-identical to the legacy draw path."""
        row = self.rows.get(r)
        rng = row.get("rng") if row else None
        return rng.random() if rng is not None else _random.random()

    def _recommit_row(self, r, p, row, settings, tokenizer, seq_ids, top_k=0):
        """The row's cache moved outside the driver (external trim): rebuild its base
        with one solo decode-shaped forward, then re-arm a pending bonus (mode B)."""
        assert 1 <= p <= len(row["tokens"]), "batch MTP recommit: invalid position"
        base = row["tokens"][p - 1]
        self.pg.mtp_set_seq_len_row(r, p - 1)
        if getattr(self.drafter, "is_dflash", False):
            # DFlash: trim the draft context to the rewind point and re-feed the
            # base token's aux row (its target KV is rewritten by the solo forward).
            self.drafter.trim_row(r, p - 1)
            bl, st, fa = self.pg.forward_state_row(
                r, torch.tensor([[base]], dtype=torch.long), last_id_only=True,
                return_row_aux=True)
            self.drafter.feed_context_row(r, fa, p - 1)
        else:
            bl, st = self.pg.forward_state_row(
                r, torch.tensor([[base]], dtype=torch.long), last_id_only=True)
        bl = bl.float().cpu()
        st = st.float().cpu()
        filters = row.get("filters")
        if filters:
            # The trim discards emitted tokens the filters already consumed, and
            # kbnf has no rollback: reset each filter and re-feed the surviving
            # emission history so its state matches tokens[n_prompt:p] exactly.
            # Recommit runs at round entry with pending drained, so filter state
            # == emitted history is the invariant here. Sampling the replacement
            # bonus WITHOUT the filters (the old behavior) both emitted an
            # unconstrained token and left the filter state a token behind.
            hist = row["tokens"][row["n_prompt"]:p]
            for f in filters:
                f.reset()
                for t in hist:
                    f.feed(int(t))
        bonus, bonus_top = self._first_bonus(bl, settings, tokenizer, seq_ids, None,
                                             filters=filters, top_k=top_k,
                                             rng=row.get("rng"))
        if filters:
            for f in filters:
                f.feed(bonus)
        row["tokens"] = row["tokens"][:p]
        row["last_state"] = st
        row["base_logits"] = bl
        row["base_tok"] = base
        row["expected_pos"] = p
        row["pending"] = [bonus]
        row["pending_top"] = [bonus_top]
        row["pending_bonus"] = bonus

    def _budget_truncate(self, row, bi, d, m_acc, cut, vstates, row_filters):
        """Truncate a decided burst at the reasoning-budget cap: keep the first
        `cut` emitted tokens (drafts only -- a triggered bonus is dropped, its KV
        was never committed), reset the filters to the surviving emission history
        (the walk already fed the discarded tokens), and return the adjusted
        (m_acc, bonus_id=None, last_state). The forcing branch commits the rest."""
        keep = min(cut, m_acc)
        last_state = vstates[bi:bi + 1, keep:keep + 1].float().cpu()
        if row_filters:
            hist = row["tokens"][row["n_prompt"]:] + d[:keep]
            for f in row_filters:
                f.reset()
                for t in hist:
                    f.feed(int(t))
        return keep, None, last_state

    def _force_round(self, force_rows, settings_map, tokenizer, seq_ids_map, filter_map,
                     top_k_map=None):
        """Reasoning-budget forcing window: commit the next forced token (closer
        tag / budget message) on each row via a solo decode-shaped forward -- KV
        advances normally, one token per round, the scalar path's forcing scheme.
        Filters see every forced token (the thought-phase grammar gate activates
        on the closer). When the queue empties, the row samples its next bonus and
        resumes normal MTP rounds."""
        pg = self.pg
        for r in force_rows:
            row = self.rows[r]
            b = row["budget"]
            p = pg.cache.seq_lens[r]
            tid = int(b._next_forced(torch.device("cpu")).view(-1)[0])
            if getattr(self.drafter, "is_dflash", False):
                # DFlash: the forced token's aux taps feed the draft context KV at
                # its position p (the target KV advances via the solo forward).
                bl, st, fa = pg.forward_state_row(
                    r, torch.tensor([[tid]], dtype=torch.long), last_id_only=True,
                    return_row_aux=True)
                self.drafter.feed_context_row(r, fa, p)
            else:
                bl, st = pg.forward_state_row(
                    r, torch.tensor([[tid]], dtype=torch.long), last_id_only=True)
            bl = bl.float().cpu()
            st = st.float().cpu()
            row["pending"] = [tid]
            # Forced tokens have no sampling distribution -> no logprobs entry.
            row["pending_top"] = [None]
            row["last_state"] = st
            row["base_logits"] = bl
            row["base_tok"] = tid
            row["expected_pos"] = p + 1
            rf = filter_map.get(r) if filter_map else None
            if rf:
                for f in rf:
                    f.feed(tid)
            if b.forcing:
                row["pending_bonus"] = None
            else:
                row["forcing"] = False
                bonus, bonus_top = self._first_bonus(
                    bl, settings_map.get(r), tokenizer, seq_ids_map.get(r), None,
                    filters=rf, top_k=(top_k_map or {}).get(r, 0),
                    rng=row.get("rng"))
                if rf:
                    for f in rf:
                        f.feed(bonus)
                row["pending_bonus"] = bonus
                # The resume bonus must be QUEUED for emission like every other
                # pending_bonus (begin_row / _round invariant): the next verify
                # commits its KV either way, so leaving it out of pending dropped
                # the first post-forcing token from the stream while the cache
                # advanced past it.
                row["pending"].append(bonus)
                row["pending_top"].append(bonus_top)

    # -- round orchestration -----------------------------------------------

    def step_batch(self, active, settings_map, tokenizer, seq_ids_map, ban_map=None,
                   filter_map=None, top_k_map=None):
        """One scheduler step: run a shared verify round for the rows whose pending
        queue ran dry, then DRAIN every active row's decided tokens. Returns
        {row: [tokens]} (a burst of m_acc+1 per refreshed row).

        top_k_map ({row: k}, logprobs requests only): also returns a second dict
        {row: [top]} aligned token-for-token with the burst, where top is None
        (forced token) or ((1,1,k) ids, (1,1,k) probs, selected-token prob).
        Without top_k_map the return shape and every computed value are unchanged.

        Draining fully (instead of popping one token per step) keeps every row's
        queue empty at round time, so EVERY round runs at the full active batch
        size. The old one-token pop desynchronized rows under staggered admission
        and variable acceptance: queues drifted apart, rounds ran at B~1 in
        rotation, and the batched verify almost never engaged (measured 83.7 t/s
        aggregate at 4 streams vs ~68 solo). Bursts of 3-4 chunks per round are
        imperceptible to streaming clients, and the penalty history is NOW aligned
        at round time (seq_ids caught up through the full drain -- strictly better
        than the old pending-queue lag). Stop/max-token truncation discards the
        burst tail exactly as the old mid-round stops did (overshoot <= W)."""
        need = [r for r in active if not self.rows[r]["pending"]]
        if need:
            self._round(need, settings_map, tokenizer, seq_ids_map, ban_map, filter_map,
                        top_k_map=top_k_map)
        out = {}
        out_top = {}
        for r in active:
            row = self.rows[r]
            if row["pending"]:
                ts = row["pending"]
                row["pending"] = []
                row["tokens"].extend(ts)
                out[r] = ts
                if top_k_map is not None and r in top_k_map:
                    out_top[r] = row.get("pending_top") or []
                row["pending_top"] = []
        if top_k_map is not None:
            return out, out_top
        return out

    def _round(self, rows, settings_map, tokenizer, seq_ids_map, ban_map,
               filter_map=None, top_k_map=None):
        pg = self.pg
        cache = pg.cache
        # Sticky adaptive W: persist the last evaluated window across rounds
        # (was reset to self.W every round, so an evaluation only ever applied
        # to a single round before being discarded).
        W = self._ad_W
        _t0 = self._time.perf_counter()
        _acc_before = self.mtp_acc
        # Bypass mode: near-zero acceptance -> 1-row decode rounds (no draft window).
        _probing = False
        if self._bypass_enabled and self.W > 0 and self._bypass:
            if self._probe_left == 0 and self._bypass_rounds >= self._next_probe:
                self._probe_left = 4
                self._probe_acc = 0.0
                self._probe_rounds = 0
                self._next_probe += 256
            if self._probe_left > 0:
                self._probe_left -= 1
                _probing = True
            else:
                W = 0
                self._bypass_rounds += 1

        # Ctx-adaptive window: re-evaluate every 16 rounds once acceptance and
        # cost stats exist (long-context acceptance drop shrinks W; recovery
        # grows it back toward the configured base).
        if self._adaptive_enabled and not self._bypass and W > 0 and not _probing \
                and self._full_rounds >= 32 and self.mtp_rounds >= self._ad_next_eval:
            self._ad_next_eval = self.mtp_rounds + 16
            if getattr(self.drafter, "is_dflash", False):
                _ctx = max((cache.seq_lens[r] for r in rows), default=0)
                _w_cap = _dflash_w_cap(self.W, _ctx)
                if _w_cap < W:
                    # Above the context cap: force down immediately (the
                    # marginal-cost model would keep W on hysteresis).
                    if _batch_log_on():
                        print(f"[mtp-mp-batch] adaptive W: {W} -> {_w_cap} "
                              f"(ctx cap, seq {_ctx})", flush=True)
                    W = _w_cap
                    self._ad_W = W
                else:
                    _nw = _adaptive_window_dflash(_w_cap, W, self._acc_ema,
                                                  self._ad_draft_const,
                                                  self._ad_nondraft)
                    if _nw != W:
                        if _batch_log_on():
                            print(f"[mtp-mp-batch] adaptive W: {W} -> {_nw} "
                                  f"(acc EMA {self._acc_ema:.3f})", flush=True)
                        W = _nw
                    self._ad_W = W
            else:
                _nw = _adaptive_window(self.W, W, self._acc_ema,
                                       self._ad_draft_step, self._ad_nondraft)
                if _nw != W:
                    if _batch_log_on():
                        print(f"[mtp-mp-batch] adaptive W: {W} -> {_nw} "
                              f"(acc EMA {self._acc_ema:.3f})", flush=True)
                    W = _nw
                self._ad_W = W

        for r in rows:
            row = self.rows[r]
            if cache.seq_lens[r] != row["expected_pos"]:
                self._recommit_row(r, cache.seq_lens[r], row,
                                   settings_map.get(r), tokenizer, seq_ids_map.get(r),
                                   top_k=(top_k_map or {}).get(r, 0))

        # Reasoning-budget forcing window: these rows commit one forced token
        # (closer tag / budget message) via a solo decode forward this round and
        # sit out the batched verify. Mixed batches keep verifying the other rows.
        _force = [r for r in rows if self.rows[r].get("forcing")]
        if _force:
            self._force_round(_force, settings_map, tokenizer, seq_ids_map, filter_map,
                              top_k_map=top_k_map)
            rows = [r for r in rows if r not in _force]
            if not rows:
                self.mtp_rounds += 1
                self.mtp_emitted += sum(len(self.rows[r]["pending"]) for r in _force)
                if hasattr(self.drafter, "observe_tokens"):
                    self.drafter.observe_tokens(torch.tensor(
                        [t for r in _force for t in self.rows[r]["pending"]],
                        dtype=torch.long))
                self.t_round += self._time.perf_counter() - _t0
                return

        pos = [cache.seq_lens[r] for r in rows]

        # Batched gather + draft. Mode-B seed per row: (pending bonus, state of the last
        # COMMITTED token), query at the bonus's OWN position pos over KV ending at
        # pos-1 (exl3: positions = kv_seqlens) -- the scalar driver's geometry.
        _t = self._time.perf_counter()
        # Built-in drafters keep their own per-row KV (no target-KV shadow gather);
        # DFlash conditions on aux-fed context KV (no shadow either).
        if not getattr(self.drafter, "is_builtin", False) \
                and not getattr(self.drafter, "is_dflash", False):
            pg.gather_kv_mtp_batch(rows)
        self.drafter.gather_target_batch(rows)
        self.t_gather += self._time.perf_counter() - _t
        base_tok = torch.tensor([[self.rows[r]["pending_bonus"]] for r in rows],
                                dtype=torch.long)
        # DFlash drafts from its aux-fed context KV and ignores base_state
        # (draft_window_batch passes None). Its rounded rows store a (1,1,1) dummy
        # last_state while a freshly admitted row stores the (1,1,H) prefill state;
        # catting them crashes at B>=2. Skip the unused gather for DFlash.
        if getattr(self.drafter, "is_dflash", False):
            base_state = None
        else:
            base_state = torch.cat([self.rows[r]["last_state"] for r in rows], dim=0)
        _t = self._time.perf_counter()
        # Temperature-matched draft sampling (DFlash2 selector): rows that will take
        # the generalized-q fast accept path draft by SAMPLING at the target temp
        # instead of greedy argmax. Acceptance becomes min(1, p/q) ~ 1-TV(p,q) rather
        # than p_target(top-1) -- higher at sampling temps; emitted distribution stays
        # exactly target. Greedy rows (temp 0 / penalties / stateful filters) are
        # byte-identical to the legacy point-mass path.
        _temps = None
        _rngs = None
        _qinfos = None
        if getattr(self.drafter, "is_dflash", False) and W > 0 \
                and os.environ.get("EXL2_DFLASH_SAMPLE", "1") != "0":
            _tl = []
            _any = False
            for bi, r in enumerate(rows):
                st_ = settings_map.get(r)
                t_ = 0.0
                if st_ is not None and st_.temperature > 0.0 and _accept_fast_eligible(
                        st_, filter_map.get(r) if filter_map else None):
                    t_ = float(st_.temperature)
                    _any = True
                _tl.append(t_)
            if _any:
                _temps = _tl
                _rngs = [(lambda r=r: self._row_rand(r)) for r in rows]
        if W > 0:
            if _temps is not None:
                draft, _qinfos = self.drafter.draft_window_batch(
                    base_tok, base_state, list(pos), W,
                    temps=_temps, rngs=_rngs, return_qinfo=True)
            else:
                draft = self.drafter.draft_window_batch(
                    base_tok, base_state, list(pos), W)         # (B, W) CPU
        else:
            draft = torch.zeros((len(rows), 0), dtype=torch.long)
        _draft_dt = self._time.perf_counter() - _t
        self.t_draft += _draft_dt

        # Batched verify: [bonus, drafts] per row. Row 0 commits the bonus KV; rows
        # 1..W write the drafts. vlogits[k] predicts the token after verify row k.
        vids = torch.cat([base_tok, draft], dim=-1)             # (B, W+1)
        _t = self._time.perf_counter()
        _dflash = getattr(self.drafter, "is_dflash", False)
        if _dflash:
            # DFlash verify: ONE batched graphed forward returning per-row AUX taps
            # (state_mode 3). The old per-row scalar loop paid B× the verify cost and
            # collapsed concurrent-request t/s (solo 41 -> ~6.8 at B=2); the batched
            # graph captures aux for every row in a single replay. The verify window
            # runs decode_repl full-width, so aux (B, W+1, feat) is master-only.
            # vstates is a dummy the accept walk stores; the DFlash draft ignores it.
            # EXL2_DFLASH_VERIFY_EAGER_MULTI=1 (OFF by default, diagnostic bypass):
            # run a B>=2 round as per-row solo EAGER verifies through the proven B=1
            # row path instead of the batched verify graph. The state_mode-3 B>=2
            # graph is the one DFlash regime that never ran user-validated, and it
            # was the prime suspect for multi-user turns ending early (single-user
            # B=1 was clean); the solo path is the exact single-user machinery (same
            # tokens/positions, so the KV rewrite is idempotent). Each solo forward
            # advances its row's seq_len -- rewind it afterwards; the driver owns
            # the bookkeeping and applies the distributed post-accept rewind
            # regardless. Costs ~B× the verify time (the old per-row scalar loop
            # collapsed concurrent-request t/s, solo 41 -> ~6.8 at B=2), so it stays
            # a diagnostic only -- use EXL2_DFLASH_XCHECK to confirm whether the
            # batched graph is actually at fault before paying that cost.
            if len(rows) > 1 and os.environ.get(
                    "EXL2_DFLASH_VERIFY_EAGER_MULTI", "0") == "1":
                _vls, _auxs = [], []
                for _bi, _r in enumerate(rows):
                    _lg, _st, _ax = pg.forward_state_row(
                        _r, vids[_bi:_bi + 1], last_id_only=False,
                        return_row_aux=True)
                    pg.mtp_set_seq_len_row(_r, pos[_bi])
                    _vls.append(_lg.float().cpu())
                    if _ax is None:
                        _ax = torch.zeros(W + 1, 1)
                    _auxs.append(_ax)
                vlogits = torch.cat(_vls, dim=0)          # (B, W+1, V)
                vaux = torch.stack(_auxs, dim=0)          # (B, W+1, feat)
            else:
                vlogits, vaux = pg.forward_batch(vids, pos, rows, last_id_only=False,
                                                 graph_verify=True, return_row_aux=True)
                vlogits = vlogits.float().cpu()
                if torch.is_tensor(vaux):
                    vaux = vaux.detach().cpu()                # consume static buffer now
            vstates = torch.zeros(len(rows), W + 1, 1, dtype=torch.float32)
        else:
            vlogits, vstates = pg.forward_batch(
                vids, pos, rows, last_id_only=False, graph_verify=True,
                return_row_states=True)
            vlogits = vlogits.float().cpu()
            vaux = None
        self.t_verify += self._time.perf_counter() - _t
        _va = vlogits.argmax(dim=-1)
        _eq = (draft == _va[:, :W])
        self.draft_agree_sum += int(_eq.sum())
        self.draft_agree_n += draft.numel()
        # XCHECK: run the SCALAR draft path on row 0's shadow (3-D views of the same
        # gathered K/V, scalar RoPE position) and compare against the batch draft and
        # the target argmax. scalar==batch!=target -> verify logits wrong at B>1;
        # scalar==target!=batch -> batch draft compute wrong; all differ -> gather.
        _xc_on = (os.environ.get("EXL2_BATCH_DRAFT_XCHECK", "0") == "1"
                  and self.mtp_rounds % 25 == 0 and W > 0 and not _dflash)
        # DFlash XCHECK (EXL2_DFLASH_XCHECK=1, OFF by default, multi-row only):
        # re-run row 0's verify window through the proven B=1 EAGER row path (same
        # tokens, same positions: the KV rewrite is idempotent; the row's position is
        # rewound after) and diff the TARGET output (vlogits) and the DFlash aux taps
        # against the batched verify graph's. solo==batch -> the B>=2 graph is clean
        # (look at drafter/accept/streaming); a large logit diff -> the batched
        # graphed verify corrupts this row's target output at B>=2; a large aux diff
        # with clean logits -> the state_mode-3 aux tap capture is wrong (poisoned
        # draft context). Small fp16 near-tie flips are expected (eager fp16-staging
        # attention vs the int8 tensor-core kernel): the discriminator is magnitude.
        _xcd_on = (os.environ.get("EXL2_DFLASH_XCHECK", "0") == "1"
                   and _dflash and len(rows) > 1 and W > 0
                   and self.mtp_rounds % 25 == 0)
        _i8p = bool((pg._mtp_kv or {}).get("i8p"))
        r0 = rows[0]
        if _xcd_on:
            _vl_solo, _st_solo, _aux_solo = pg.forward_state_row(
                r0, vids[0:1], last_id_only=False, return_row_aux=True)
            pg.mtp_set_seq_len_row(r0, pos[0])
            _vl_solo = _vl_solo.float().cpu()[0]
            _vb = vlogits[0]
            _diff = (_vl_solo - _vb).abs().max().item()
            _am = int((_vl_solo.argmax(dim=-1) == _vb.argmax(dim=-1)).sum())
            _vsz = tokenizer.get_vocab_size()
            _rv = ((_vl_solo[:, :_vsz] - _vb[:, :_vsz]).abs().max().item()
                   if _vsz < _vb.shape[-1] else _diff)
            _t5 = (_vl_solo.topk(5, dim=-1).values
                   - _vb.topk(5, dim=-1).values).abs().max().item()
            _aux_d = 0.0
            if _aux_solo is not None and vaux is not None and _aux_solo.dim() == 2:
                _as_, _ab = _aux_solo.float(), vaux[0].float()
                _n = min(_as_.shape[0], _ab.shape[0])
                _aux_d = (_as_[:_n] - _ab[:_n]).abs().max().item()
            print(f"[xcheck-dflash] round {self.mtp_rounds} row {r0} B={len(rows)} "
                  f"solo-vs-batch verify argmax {_am}/{W + 1} maxlogitdiff={_diff:.4f} "
                  f"realvocab={_rv:.4f} top5={_t5:.4f} auxmaxdiff={_aux_d:.6f} "
                  f"pos={pos[0]} solo={_vl_solo.argmax(dim=-1).tolist()} "
                  f"batch={_vb.argmax(dim=-1).tolist()}", flush=True)
        # Scalar draft comparison needs the full-depth fp16 shadow (skip under INT8).
        if _xc_on and not _i8p:
            d_ = self.drafter
            st_ = pg._mtp_kv
            ring_ = st_["ks"].shape[1]
            sv = (d_.kv_full, d_.kv_full_len, d_.kv_swa, d_.kv_swa_len,
                  d_.kv_swa_window_beg)
            d_.kv_full = (st_["kf"][r0], st_["vf"][r0])
            d_.kv_full_len = cache.seq_lens[r0]
            d_.kv_swa = (st_["ks"][r0], st_["vs"][r0])
            d_.kv_swa_len = min(cache.seq_lens[r0] - cache.window_begs[r0], ring_)
            d_.kv_swa_window_beg = cache.window_begs[r0]
            try:
                ids_s, _ = d_.draft_window(base_tok[0:1], base_state[0:1], pos[0], W)
                print(f"[xcheck] row {r0} scalar={ids_s[0].tolist()} "
                      f"batch={draft[0].tolist()} target={_va[0, :W].tolist()}",
                      flush=True)
            finally:
                (d_.kv_full, d_.kv_full_len, d_.kv_swa, d_.kv_swa_len,
                 d_.kv_swa_window_beg) = sv
        if _xc_on:
            # Solo EAGER verify of row 0 on the same vids/position (the verified B=1
            # path) vs the batched graphed verify: argmax agreement + max logit diff
            # separates fp16 near-tie flips (small diff) from a plumbing bug (large).
            # The KV rewrite is idempotent; restore the row position afterwards.
            # INT8-CAPABLE: compares logits, no fp16 shadow needed -- this is the
            # discriminator for the INT8-primary degeneration (solo!=batch => the
            # batched graphed verify writes wrong logits; solo==batch => KV/gather).
            vl_solo = pg.forward_row(r0, vids[0:1], last_id_only=False)
            pg.mtp_set_seq_len_row(r0, pos[0])
            vl_solo = vl_solo.float().cpu()[0]
            _vb = vlogits[0]
            _diff = (vl_solo - _vb).abs().max().item()
            _am = int((vl_solo.argmax(dim=-1) == _vb.argmax(dim=-1)).sum())
            # Real-vocab diff (exclude padding rows vs:V, which can differ harmlessly
            # and dominate the full-vocab max) + top-5 logit diff (the sampling-relevant
            # magnitudes). Distinguishes a real graph compute error from padding noise.
            _vs = tokenizer.get_vocab_size()
            _rv = (vl_solo[:, :_vs] - _vb[:, :vs]).abs().max().item() if _vs < _vb.shape[-1] else _diff
            _t5 = (vl_solo.topk(5, dim=-1).values - _vb.topk(5, dim=-1).values).abs().max().item()
            print(f"[xcheck-verify] row {r0} solo-vs-batch argmax {_am}/{W + 1} "
                  f"maxlogitdiff={_diff:.4f} realvocab={_rv:.4f} top5={_t5:.4f} "
                  f"solo={vl_solo.argmax(dim=-1).tolist()} "
                  f"batch={_vb.argmax(dim=-1).tolist()}", flush=True)
            # Force a FULL re-pull of row 0's shadow and diff against the incremental
            # gather's content: nonzero diff = the incremental multi-row gather left
            # stale/wrong K/V. fp16 shadow only (skip under INT8-primary).
            if not _i8p:
                st_ = pg._mtp_kv
                _seq0 = cache.seq_lens[r0]
                _wb0 = cache.window_begs[r0]
                _swa0 = min(_seq0 - _wb0, st_["ks"].shape[1])
                _kf_b = st_["kf"][r0, :_seq0].clone()
                _vf_b = st_["vf"][r0, :_seq0].clone()
                _ks_b = st_["ks"][r0, :_swa0].clone()
                _vs_b = st_["vs"][r0, :_swa0].clone()
                st_["fls"][r0] = 0
                st_["sls"][r0] = 0
                st_["wbs"][r0] = _wb0
                pg.gather_kv_mtp_batch([r0])
                _dk = (st_["kf"][r0, :_seq0] - _kf_b).abs().max().item()
                _dv = (st_["vf"][r0, :_seq0] - _vf_b).abs().max().item()
                _dks = (st_["ks"][r0, :_swa0] - _ks_b).abs().max().item()
                _dvs = (st_["vs"][r0, :_swa0] - _vs_b).abs().max().item()
                print(f"[xcheck-gather] row {r0} re-pull diffs K={_dk:.5f} V={_dv:.5f} "
                      f"Ks={_dks:.5f} Vs={_dvs:.5f} (seq={_seq0} swa={_swa0} wb={_wb0})",
                      flush=True)
        for _bi in range(len(rows)):
            _s, _n = self.agree_bi.get(_bi, (0, 0))
            self.agree_bi[_bi] = (_s + int(_eq[_bi].sum()), _n + W)
            for _k in range(W):
                self.agree_k[_k] += int(_eq[_bi, _k])
                self.agree_kn[_k] += 1

        new_lens = list(cache.seq_lens)
        _t = self._time.perf_counter()
        # Parallel acceptance precompute: penalty-free sampling rows have accept probs
        # that do not depend on the acceptance outcome (no rep-penalty history growth),
        # so each row's whole (W+1, V) probs + CDFs + residual CDFs can be computed up
        # front -- in worker threads (the ext sampler releases the GIL). Rows with
        # penalties/exotic modifiers keep the exact serial walk below. Random draws
        # stay in the serial per-row walk, in the original order.
        pre = {}
        for bi, r in enumerate(rows):
            st_ = settings_map.get(r)
            row_filters_ = filter_map.get(r) if filter_map else None
            # Same predicate as the pre-draft sampling gate: a sampled draft must
            # land here (generalized-q residual), never on the point-mass serial walk.
            if not _accept_fast_eligible(st_, row_filters_):
                continue
            seq_ = seq_ids_map.get(r)
            if seq_ is None:
                seq_ = torch.zeros((1, 0), dtype=torch.long)
            ban_ = ban_map.get(r) if ban_map else None
            pre[bi] = (vlogits[bi], st_, seq_, ban_, draft[bi].tolist(), row_filters_,
                       (top_k_map or {}).get(r, 0),
                       _qinfos[bi] if _qinfos is not None else None)
        if len(pre) > 1:
            _pool = _get_accept_pool()
            _futs = {bi: _pool.submit(_accept_precompute, vl_, st_, tokenizer, seq_, ban_, d_, W,
                                      None, bf_, k_, qi_)
                     for bi, (vl_, st_, seq_, ban_, d_, bf_, k_, qi_) in pre.items()}
            _tp = self._time.perf_counter()
            pre = {bi: f.result() for bi, f in _futs.items()}
            self.t_pre += self._time.perf_counter() - _tp
        elif len(pre) == 1:
            bi_, (vl_, st_, seq_, ban_, d_, bf_, k_, qi_) = next(iter(pre.items()))
            _tp = self._time.perf_counter()
            pre = {bi_: _accept_precompute(vl_, st_, tokenizer, seq_, ban_, d_, W, None, bf_, k_, qi_)}
            self.t_pre += self._time.perf_counter() - _tp
        for bi, r in enumerate(rows):
            row = self.rows[r]
            p = pos[bi]
            settings = settings_map.get(r)
            seq_ids = seq_ids_map.get(r)
            ban = ban_map.get(r) if ban_map else None
            d = draft[bi].tolist()
            vl = vlogits[bi]                                    # (W+1, V)
            # Logprobs reporting (top_k_map rows only): the distribution each
            # emitted token was actually decided from -- accepted draft k -> target
            # probs at verify row k; rejection bonus -> residual; full-accept bonus
            # -> row W. Same semantics as the SP path's _mtp_accept_probabilistic.
            K = (top_k_map or {}).get(r, 0)
            tops_drafts = []
            bonus_top = None

            if settings is None:
                # Greedy rows still honor grammar filters: mask the verify logits
                # before the argmax match, and advance the filter state over the
                # accepted drafts + bonus exactly like the serial walk.
                row_filters = filter_map.get(r) if filter_map else None
                _has_ban = row_filters and any(
                    getattr(f, "is_ban_filter", False) for f in row_filters)
                if _has_ban:
                    # Ban masks are stateful per position: the mask at row k must
                    # reflect the accepted drafts[:k] (a single pre-draft mask
                    # would let a banned construction complete mid-window).
                    V = vl.shape[-1]
                    m_acc = 0
                    bonus_id = None
                    for k in range(W + 1):
                        allow = MTPMPBatchDriver._filter_allow_mask(row_filters, V)
                        rk = vl[k]
                        if allow is not None:
                            rk = rk.masked_fill(~allow, float("-inf"))
                        pred = int(rk.argmax())
                        if k < W and pred == d[k]:
                            m_acc = k + 1
                            if K:
                                tops_drafts.append(
                                    _topk_pair(torch.softmax(rk, dim=-1), pred, K))
                            for f in row_filters:
                                f.feed(pred)
                        else:
                            bonus_id = pred
                            if K:
                                bonus_top = _topk_pair(
                                    torch.softmax(rk, dim=-1), pred, K)
                            break
                    for f in row_filters:
                        f.feed(bonus_id)
                else:
                    allow = (MTPMPBatchDriver._filter_allow_mask(row_filters, vl.shape[-1])
                             if row_filters else None)
                    vm = (vl if allow is None
                          else vl.masked_fill(~allow.unsqueeze(0), float("-inf")))
                    va = vm.argmax(dim=-1)
                    m_acc = 0
                    while m_acc < W and int(va[m_acc]) == d[m_acc]:
                        m_acc += 1
                    bonus_id = int(va[m_acc])
                    if K:
                        ps = torch.softmax(vm, dim=-1)
                        tops_drafts = [_topk_pair(ps[k], d[k], K) for k in range(m_acc)]
                        bonus_top = _topk_pair(ps[m_acc], bonus_id, K)
                    if row_filters:
                        for t in d[:m_acc] + [bonus_id]:
                            for f in row_filters:
                                f.feed(t)
                # (1,1,H) -- EVERY stored last_state must be 3-dim: begin_row seeds
                # (1,1,H), and rounds cat states across rows at different lifecycle
                # stages. vstates[bi, k:k+1] would drop a dim ((1,H)); homogeneous
                # batches tolerated it (the drafter reshapes all-2-dim input), but a
                # freshly admitted row mixed with rounded rows crashed the cat.
                last_state = vstates[bi:bi + 1, m_acc:m_acc + 1].float().cpu()
            elif bi in pre:
                # Fast path: precomputed probs/CDFs (parallel across rows). Same math
                # and draw order as the serial walk: u_k ~ U[0,1) per draft, residual
                # draw on the first rejection, one bonus draw on full acceptance.
                import random as _random
                res = pre[bi]
                _tup = res.result() if hasattr(res, "result") else res
                if len(_tup) == 6:
                    P, C, RC, tops_pre, _A, _S = _tup
                else:
                    P, C, RC, tops_pre = _tup
                    _A = _S = None
                PT, PV, RT, RV = tops_pre if tops_pre is not None else (None,) * 4
                vocab = vl.shape[-1]
                m_acc = 0
                bonus_id = None
                for k in range(W):
                    # Sampled draft: accept min(1, p/q) (_A); greedy point mass: p.
                    _thr = float(_A[k]) if _A is not None else float(P[k, d[k]])
                    if self._row_rand(r) < _thr:
                        m_acc = k + 1
                        if K:
                            tops_drafts.append(
                                (PT[k:k + 1].view(1, 1, K), PV[k:k + 1].view(1, 1, K),
                                 float(P[k, d[k]])))
                        continue
                    bonus_id = min(int(torch.searchsorted(
                        RC[k], torch.tensor(self._row_rand(r), dtype=torch.float32)
                    ).item()), vocab - 1)
                    if K:
                        # Residual prob of the bonus: P with the draft's mass removed,
                        # renormalized (the precompute's R row k; _S = its sum for
                        # sampled drafts, 1 - p(d_k) for the greedy point mass).
                        _s = float(_S[k]) if _S is not None else 1.0 - float(P[k, d[k]])
                        _pb = float(P[k, bonus_id])
                        bonus_top = (RT[k:k + 1].view(1, 1, K), RV[k:k + 1].view(1, 1, K),
                                     _pb / _s if _s > 1e-12 else _pb)
                    last_state = vstates[bi:bi + 1, k:k + 1].float().cpu()
                    break
                if bonus_id is None:
                    bonus_id = min(int(torch.searchsorted(
                        C[W], torch.tensor(self._row_rand(r), dtype=torch.float32)
                    ).item()), vocab - 1)
                    if K:
                        bonus_top = (PT[W:W + 1].view(1, 1, K), PV[W:W + 1].view(1, 1, K),
                                     float(P[W, bonus_id]))
                    last_state = vstates[bi:bi + 1, W:W + 1].float().cpu()
                # Advance the real ban filters over the emitted tokens (the
                # precompute walked a state clone along the all-accepted chain).
                _bf = filter_map.get(r) if filter_map else None
                if _bf:
                    for t in d[:m_acc] + [bonus_id]:
                        for f in _bf:
                            f.feed(t)
            else:
                # BUG 105/106: probabilistic acceptance against the TARGET distribution,
                # per row -- the scalar mode-B math verbatim. The draft is greedy (point
                # mass q_k on d[k]): accept with p_target_k(d[k]); on rejection resample
                # the residual normalize(max(0, p - q_k)). Emitted distribution is exactly
                # target-autoregressive; draft quality only affects the acceptance RATE.
                # Serial fallback for penalty/exotic/filtered rows: probs at row k depend
                # on the accepted drafts appended to the penalty history, and (with a
                # grammar filter) on the filter state advanced by each accepted token.
                # INVARIANT: sampled drafts (qinfo) only go to fast-path-eligible rows
                # (_accept_fast_eligible gates both), so this point-mass walk never sees
                # a non-greedy q.
                assert _qinfos is None or _qinfos[bi] is None, \
                    "sampled draft routed to the point-mass serial accept walk"
                import random as _random
                m_acc = 0
                bonus_id = None
                last_state = None
                seq = seq_ids if seq_ids is not None else torch.zeros((1, 0), dtype=torch.long)
                row_filters = filter_map.get(r) if filter_map else None

                def _mask_for(filters):
                    if not filters:
                        return None
                    return MTPMPBatchDriver._filter_allow_mask(filters, vl.shape[-1])

                for k in range(W):
                    # (1,1,V) slice shape the sampler pipeline requires. NB: locals here
                    # must NOT be named `row` (the per-slot state dict) or `p` (the row's
                    # cache position) -- shadowing either corrupts the post-loop updates.
                    lg_row = vl[k:k + 1].unsqueeze(0)
                    allow = _mask_for(row_filters)
                    probs = MTPMPDriver._dense_probs(lg_row, settings, tokenizer, seq, ban,
                                                     allow_mask=allow)
                    dk = d[k]
                    if self._row_rand(r) < float(probs[dk]):
                        m_acc = k + 1
                        if K:
                            tops_drafts.append(_topk_pair(probs, dk, K))
                        seq = torch.cat([seq, torch.tensor([[dk]], dtype=torch.long)], dim=-1)
                        if row_filters:
                            for f in row_filters:
                                f.feed(dk)
                        continue
                    resid = probs.clone()
                    resid[dk] = 0.0
                    s = float(resid.sum())
                    resid = resid / s if s > 1e-12 else probs
                    bonus_id = MTPMPDriver._sample_from(resid, self._row_rand(r))
                    if K:
                        bonus_top = _topk_pair(resid, bonus_id, K)
                    last_state = vstates[bi:bi + 1, k:k + 1].float().cpu()
                    break
                if bonus_id is None:
                    allow = _mask_for(row_filters)
                    pW = MTPMPDriver._dense_probs(vl[W:W + 1].unsqueeze(0), settings,
                                                  tokenizer, seq, ban, allow_mask=allow)
                    bonus_id = MTPMPDriver._sample_from(pW, self._row_rand(r))
                    if K:
                        bonus_top = _topk_pair(pW, bonus_id, K)
                    last_state = vstates[bi:bi + 1, W:W + 1].float().cpu()
                # The new bonus is emitted next; advance the filter over it so the
                # following round starts from the correct state.
                if row_filters:
                    for f in row_filters:
                        f.feed(bonus_id)

            # Reasoning budget (batch path): observe the decided emission sequence
            # in order; when the thought cap arms forcing, truncate the burst to
            # the tokens before the cap and hand the row to the forced-decode
            # branch (closer/message committed one per round, KV exact). A dropped
            # bonus was never KV-committed; dropped drafts are rewound below.
            _b = row.get("budget")
            if _b is not None and _b.enabled and not _b.spent and not _b.forcing:
                _emit = d[:m_acc] + [bonus_id]
                _cut = len(_emit)
                _was_in = _b.in_reasoning
                # NB: do NOT name these _t/_i -- _t is the round's accept timer.
                for _oi, _ot in enumerate(_emit):
                    _b.observe(_ot)
                    if _b.forcing:
                        _cut = _oi
                        break
                if os.environ.get("EXL2_BATCH_THINK_DBG", "0") == "1":
                    if _b.in_reasoning and not _was_in:
                        print(f"[think-dbg] row {r} budget ARMED at round "
                              f"{self.mtp_rounds}", flush=True)
                    if _b.forcing:
                        print(f"[think-dbg] row {r} budget FORCING at count "
                              f"{_b.count} round {self.mtp_rounds} "
                              f"force_ids={len(_b.force_ids)}", flush=True)
                if _cut < len(_emit):
                    m_acc, bonus_id, last_state = self._budget_truncate(
                        row, bi, d, m_acc, _cut, vstates,
                        filter_map.get(r) if filter_map else None)
                    row["forcing"] = True
            if os.environ.get("EXL2_BATCH_THINK_DBG", "0") == "1" \
                    and self.mtp_rounds % 50 == 0 and row.get("budget") is not None:
                _bb = row["budget"]
                print(f"[think-dbg] row {r} round {self.mtp_rounds} "
                      f"enabled={_bb.enabled} in={_bb.in_reasoning} count={_bb.count} "
                      f"spent={_bb.spent} forcing={_bb.forcing} "
                      f"start={_bb.start_tag!r} end={_bb.end_tag!r} "
                      f"tail={len(_bb.tail)}", flush=True)

            rewind = p + m_acc + 1
            new_lens[r] = rewind
            row["pending"] = d[:m_acc] + ([bonus_id] if bonus_id is not None else [])
            # Aligned with pending (budget truncation slices both the same way).
            row["pending_top"] = (tops_drafts[:m_acc]
                                  + ([bonus_top] if bonus_id is not None else [])) if K else []
            if _dbg_tokens_on():
                with torch.no_grad():
                    _rows = vl[:W]
                    _tgt = _rows.argmax(dim=-1).tolist()
                    _p = _rows.softmax(dim=-1).gather(
                        1, torch.tensor(d, dtype=torch.long).unsqueeze(1)).squeeze(1).tolist()
                _eagle_dbg_round(f"[r{r}]", p, True, W, d, _tgt, _p, m_acc,
                                 bonus_id, row["pending"], tokenizer)
            row["pending_bonus"] = bonus_id
            row["last_state"] = last_state
            row["expected_pos"] = rewind
            row["_m_acc"] = m_acc
            self.mtp_acc += m_acc
            self.mtp_drafts += W

        self.t_accept += self._time.perf_counter() - _t
        # Built-in MTP: advance each row's drafter KV over its accepted tokens (drafts +
        # bonus) using the target's verified per-row states. The assistant drafter has no
        # own KV (it re-gathers from the target each round), so this hook is built-in only.
        if _dflash:
            # DFlash context advances via the verify AUX rows (not target states).
            # Mode B feeds vaux[:m_acc+1] (bonus + m_acc accepted drafts) at pos.
            # Use the walk's explicit m_acc (budget truncation drops the bonus from
            # pending, so len(pending)-1 would undercount by one -> context hole).
            m_acc_list = [self.rows[r].get("_m_acc", 0) for r in rows]
            self.drafter.feed_verify_batch(rows, vaux, m_acc_list, pos, mode_b=True)
        elif hasattr(self.drafter, "commit_batch"):
            ids_list, states_list, pos_list = [], [], []
            for bi, r in enumerate(rows):
                pend = self.rows[r]["pending"]
                # Commit the VERIFIED rows (seed bonus + accepted drafts) aligned with
                # their hiddens -- exactly the scalar driver's commit_accepted(
                # verify_ids[:m_acc+1], vstates[:m_acc+1], pos). `pend` is the EMISSION
                # set (accepted drafts + the NEW bonus); committing it against vstates
                # shifted every (token, hidden) pair by one slot (ids[0]=draft[0] paired
                # with the seed bonus's hidden) -> misaligned EAGLE KV -> garbage drafts.
                n_acc = len(pend)   # mode B: m_acc accepted drafts + the seed-bonus row
                ids_list.append(vids[bi:bi + 1, :n_acc].cpu())
                states_list.append(vstates[bi:bi + 1, :n_acc].float().cpu())
                pos_list.append(pos[bi])
            self.drafter.commit_batch(rows, ids_list, states_list, pos_list)
        # One distributed rewind for every row (full layers: bookkeeping only; SWA: the
        # ring fill shrinks, slots beyond it are ignored until overwritten; hybrid GDN:
        # per-row recurrent-state restore from the verify staging).
        _t = self._time.perf_counter()
        pg.mtp_set_seq_lens(new_lens)
        self.t_rewind += self._time.perf_counter() - _t
        self.mtp_rounds += 1
        self.mtp_emitted += sum(len(self.rows[r]["pending"]) for r in rows + _force)
        _round_wall = self._time.perf_counter() - _t0
        self.t_round += _round_wall
        # Acceptance-gated bypass + adaptive-window bookkeeping (per-round
        # accepted drafts / row).
        if (self._bypass_enabled or self._adaptive_enabled) and self.W > 0:
            if W > 0:
                _a = (self.mtp_acc - _acc_before) / max(1, len(rows))
                self._full_rounds += 1
                self._acc_ema = _a if self._full_rounds == 1 else \
                    self._acc_ema + (_a - self._acc_ema) / 16.0
                if self._adaptive_enabled:
                    _ds = _draft_dt / W
                    _nd = _round_wall - _draft_dt
                    if self._full_rounds == 1:
                        self._ad_draft_step, self._ad_nondraft = _ds, _nd
                        self._ad_draft_const = _draft_dt
                    else:
                        self._ad_draft_step += (_ds - self._ad_draft_step) / 16.0
                        self._ad_nondraft += (_nd - self._ad_nondraft) / 16.0
                        self._ad_draft_const += (_draft_dt - self._ad_draft_const) / 16.0
                if _probing:
                    self._probe_acc += _a
                    self._probe_rounds += 1
                    if self._probe_left == 0:
                        _pavg = self._probe_acc / max(1, self._probe_rounds)
                        if _pavg >= max(0.5, 0.25 * self.W):
                            self._bypass = False
                            self._full_rounds = 0
                            self._acc_ema = 0.0
                            self._ad_W = int(self.W)
                            if _batch_log_on():
                                print(f"[mtp-mp-batch] acc-bypass DISENGAGED: probe "
                                      f"acc/round {_pavg:.3f} -- drafting restored", flush=True)
                elif not self._bypass \
                        and self._full_rounds >= (
                            6 if getattr(self.drafter, "is_dflash", False) else 24) \
                        and self._acc_ema < 0.15:
                    # DFlash drafts eagerly (~240 ms/round) and its acceptance is
                    # established within a few rounds; a 24-round warmup burns ~7 s
                    # of slow eager drafting on every short chat before the fast
                    # 1-row decode path engages. React sooner (still probes every
                    # 256 rounds and re-engages drafting if acceptance recovers).
                    self._bypass = True
                    self._bypass_rounds = 0
                    self._next_probe = 256
                    if _batch_log_on():
                        print(f"[mtp-mp-batch] acc-bypass ENGAGED: acc/round EMA "
                              f"{self._acc_ema:.3f} < 0.15 -- 1-row decode rounds "
                              f"(draft skipped); probe every 256 rounds", flush=True)
        # Sparse draft head: count every row's committed tokens (accepted drafts +
        # bonus) in ONE observation -- the scalar driver's per-round observe, batched.
        if hasattr(self.drafter, "observe_tokens"):
            self.drafter.observe_tokens(torch.tensor(
                [t for r in rows + _force for t in self.rows[r]["pending"]],
                dtype=torch.long))
        if self.mtp_rounds % 50 == 0 and _batch_log_on():
            r = self.mtp_rounds
            agree = (self.draft_agree_sum / self.draft_agree_n
                     if self.draft_agree_n else 0.0)
            bi_str = " ".join(
                f"bi{b}={s / n:.2f}" for b, (s, n) in sorted(self.agree_bi.items()) if n)
            k_str = " ".join(
                f"k{k}={self.agree_k[k] / self.agree_kn[k]:.2f}"
                for k in range(W) if self.agree_kn[k])
            print(f"[mtp-mp-batch] {r} rounds B={len(rows)} pre_n={len(pre)} "
                  f"acc/round={self.mtp_acc / r:.3f} "
                  f"emit/round={self.mtp_emitted / r:.3f} "
                  f"ms/round={self.t_round / r * 1000:.2f} "
                  f"(gather={self.t_gather / r * 1000:.2f} "
                  f"draft={self.t_draft / r * 1000:.2f} "
                  f"verify={self.t_verify / r * 1000:.2f} "
                  f"accept={self.t_accept / r * 1000:.2f} "
                  f"pre={self.t_pre / r * 1000:.2f} "
                  f"rewind={self.t_rewind / r * 1000:.2f}) "
                  f"draft_agree={agree:.3f} [{bi_str}] [{k_str}]"
                  f"{' bypass=1' if self._bypass else ''}", flush=True)

    def stats(self):
        return {
            "mtp_rounds": self.mtp_rounds,
            "mtp_draft_tokens": self.mtp_drafts,
            "mtp_accepted_tokens": self.mtp_acc,
            "mtp_acceptance_rate": (self.mtp_acc / self.mtp_drafts) if self.mtp_drafts else 0.0,
        }
