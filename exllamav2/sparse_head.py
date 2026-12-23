"""
Dynamic sparse draft LM head (port of exllamav3's sparse_draft_head to the exl2 fork).

The MTP assistant and DFlash drafters both spend a large share of their draft latency
reading the FULL vocabulary head (MTP: 262144x1024 fp16 = 512 MiB per draft step;
DFlash: 262144x5376 = 2.7 GiB per block). Drafting only needs the argmax, and the
argmax almost always lives in a small high-frequency subset of the vocabulary. This
module keeps a frequency-selected subset of head rows on the drafter device; the
drafter argmaxes over the subset and maps back to full-vocab ids. VERIFICATION always
uses the target's full head, so the output distribution is unaffected except for
occasional draft misses (which speculative acceptance simply rejects).

Safety (exl3's self-gating pattern):
  * The subset is built from token frequencies observed in prompts + generations,
    persisted per model under ~/.cache/exllamav2-fork/token_stats/. Until enough
    tokens are observed, the full head is used.
  * Periodic probes compute BOTH argmaxes on the same hidden state and measure the
    miss rate; above a threshold the sparse head disables itself (full head resumes).
  * The subset is rebuilt only at job boundaries (driver.begin), never mid-round, so
    captured draft graphs stay valid; a rebuild invalidates the graph explicitly.

No Triton, no new kernels: the subset GEMM is the same torch matmul, narrower.
"""

from __future__ import annotations

import os
import tempfile

import torch


_STATS_DIR = os.path.join(os.path.expanduser("~"), ".cache", "exllamav2-fork", "token_stats")
# Tokens observed before the subset is trusted. Lowered 4096 -> 256 so the head
# activates right after the FIRST prompt (observe_tokens(prompt_ids) runs before
# refresh_sparse_head at job begin): under TP the EAGLE/assistant draft graph is
# gated on an active sparse head (master-local subset GEMV is capturable; the full
# TP-head fanout is not), so a high threshold kept the draft graph eager for any
# run shorter than 4096 tokens. Correctness is unaffected by an early/rough subset
# -- verification always uses the target's FULL head and the miss-gate probe
# disables the subset if it degrades -- only draft acceptance rate is at stake.
# EXL2_SPARSE_MIN_OBSERVED overrides (set lower for very short prompts).
_MIN_OBSERVED = int(os.environ.get("EXL2_SPARSE_MIN_OBSERVED", "256"))
_SAVE_EVERY = 8192        # observations between persistence writes
_PROBE_EVERY = 64         # draft windows between miss-rate probes
# At 16 probes a SINGLE noise miss (1/16 = 6.25%) trips the 5% gate; even a true 2%
# miss rate has a ~28% chance of >=1 miss in 16 probes, so the head disabled itself
# constantly by luck (server.log: 1/16, 1/17, 2/16 trips) and the 8192-token re-enable
# cooldown never completed within a reply. 64 probes require >=4 misses to trip:
# noise (1-3 misses) never disables, genuine degradation (e.g. 18.75%) still trips
# fast (~21 probes). Threshold and cadence unchanged.
_PROBE_MIN = 64           # probes before the steady-state gate may disable
_MISS_RATE_MAX = 0.05     # disable above this probe miss rate
# Early validation: a freshly built subset (especially a COLD one seeded only by
# the prompt's ~1k tokens) can be badly wrong -- its top-frequency columns are
# mostly zero-count low-id fill, so the draft argmax falls back to punctuation and
# acceptance collapses to ~0. The steady-state gate (1 probe / 64 windows, 64
# probes) needs ~4096 rounds to notice, far longer than a typical reply. Probe
# EVERY window for the first _PROBE_EARLY windows after a rebuild and disable
# immediately on a clearly-bad subset (>50% miss -- far above noise), so the full
# head resumes within the first reply instead of drafting garbage for thousands of
# rounds. The noise-resistant 64-probe/5% steady-state gate is unchanged.
_PROBE_EARLY = int(os.environ.get("EXL2_SPARSE_PROBE_EARLY", "16"))
_EARLY_MISS_MAX = 0.5
# Minimum fraction of columns that must turn over before a rebuild swaps the subset
# (and invalidates captured draft graphs). Debounces per-reply tie-boundary churn.
_REBUILD_MIN_CHANGE = float(os.environ.get("EXL2_SPARSE_REBUILD_MIN_CHANGE", "0.02"))
# After the miss gate disables the head, re-enable (force a fresh subset re-selection +
# re-probe) once this many NEW tokens have been observed -- INDEPENDENT of subset change.
# Without this, a disabled head only re-enabled on a material subset swap, so a stable
# frequency subset stayed disabled forever (the "never re-enables" bug). The cooldown
# avoids rapid enable/disable oscillation while letting the subset re-adapt to a shifted
# workload (prompt-cache reuse / batch-slot mix).
_REENABLE_TOKENS = int(os.environ.get("EXL2_SPARSE_REENABLE_TOKENS", "8192"))


class SparseHead:
    """Frequency-subset draft head over a full (vocab, hidden) fp16 weight matrix.

    ``active`` is False until enough statistics exist (or after the miss gate trips);
    callers must fall back to the full head then. ``logits``/``map_ids`` operate on
    the subset; ``probe`` measures full-vs-sparse argmax agreement on one state.
    """

    def __init__(self, full_head: torch.Tensor, columns: int, stats_key: str,
                 vocab_size: int, device: torch.device, int8: bool = False,
                 int4: bool = False, q6: bool = False,
                 full_logits_fn=None, full_rows_fn=None):
        # full_head may be None when the full head is DISTRIBUTED across TP ranks
        # (multi-GPU drafter): full_logits_fn(hidden)->(B,vocab) and
        # full_rows_fn(ids)->(len(ids),hidden) fetch from the workers' vocab shards
        # for the rare probe / rebuild, so no full copy lives on the master.
        self.full = full_head
        self.full_logits_fn = full_logits_fn
        self.full_rows_fn = full_rows_fn
        self.columns = int(columns)
        self.device = device
        self.vocab_size = int(vocab_size)
        self.stats_key = stats_key
        # INT8/INT4/Q6 weight-only subset GEMV (opt-in, EXL2_SPARSE_WEIGHTS /
        # draft_model.sparse_weights; unset follows the drafter's EXL2_MTP_WEIGHTS /
        # EXL2_MTP_INT8_W): the subset is re-quantized on every rebuild. The probe
        # uses full_logits_fn when provided (serving head, correct device); the
        # raw fp16 `full` is only the rebuild source and may be host-resident.
        self.int8 = bool(int8)
        self.int4 = bool(int4)
        self.q6 = bool(q6)
        self.subset8 = None
        self.subset_s = None
        # NORMAL tensor: constructed under the loader's InferenceMode, but observe()
        # does in-place += on the job thread OUTSIDE it (inference tensors forbid that).
        _n = full_head.shape[0] if full_head is not None else int(vocab_size)
        with torch.inference_mode(False):
            self.counts = torch.zeros(_n, dtype=torch.long)
        self._load()
        self.observed = int(self.counts.sum())
        self._since_save = 0
        self.subset = None          # (columns, hidden) fp16 device
        self.ids = None             # (columns,) int64 device, sorted ascending
        self._ids_cpu = None
        self.probes = 0
        self.misses = 0
        self.argmax_misses = 0
        self.disabled = False
        self._disabled_at = None     # observed count when the miss gate last disabled
        self.window_count = 0
        self._windows_at_rebuild = 0
        self._observed_at_rebuild = 0
        # Provider mode (distributed full head): defer the first rebuild to the
        # job-boundary refresh — the process group is wired after construction.
        if self.full is not None:
            self.rebuild()

    # ------------------------------------------------------------------ stats

    def _path(self) -> str:
        safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in self.stats_key)
        return os.path.join(_STATS_DIR, safe + ".pt")

    def _load(self):
        try:
            t = torch.load(self._path(), map_location = "cpu", weights_only = True)
            if t.shape == self.counts.shape:
                # copy_ into the NORMAL buffer (legal under InferenceMode), instead of
                # replacing it with a possibly-inference loaded tensor.
                self.counts.copy_(t.long())
        except (OSError, RuntimeError, ValueError):
            pass

    def _save(self):
        try:
            os.makedirs(_STATS_DIR, exist_ok = True)
            fd, tmp = tempfile.mkstemp(dir = _STATS_DIR, suffix = ".tmp")
            os.close(fd)
            torch.save(self.counts, tmp)
            os.replace(tmp, self._path())
        except OSError:
            pass

    def observe(self, ids: torch.Tensor):
        """Count token ids (prompt or generated). CPU tensor, any shape."""
        flat = ids.detach().to("cpu").reshape(-1).long()
        flat = flat[(flat >= 0) & (flat < self.counts.shape[0])]
        if flat.numel() == 0:
            return
        self.counts += torch.bincount(flat, minlength = self.counts.shape[0])
        self.observed += int(flat.numel())
        self._since_save += int(flat.numel())
        if self._since_save >= _SAVE_EVERY:
            self._since_save = 0
            self._save()

    # ------------------------------------------------------------------ subset

    def rebuild(self) -> bool:
        """(Re)select the top-frequency columns. Returns True if the subset CHANGED
        (callers must invalidate captured draft graphs then)."""
        if self.columns <= 0 or self.observed < _MIN_OBSERVED:
            return False
        # Re-enable a miss-gate-disabled head after a cooldown, INDEPENDENT of subset
        # change. The old code reset `disabled` only on a material subset swap, so a
        # stable frequency subset stayed disabled forever ("never re-enables"). Force a
        # fresh re-selection + re-probe so the subset re-adapts to the current workload.
        reenable = (self.disabled and self.subset is not None
                    and self._disabled_at is not None
                    and (self.observed - self._disabled_at) >= _REENABLE_TOKENS)
        # Throttle re-selection: a rebuild invalidates every captured draft graph, so
        # doing it at EVERY job boundary (each reply re-observes the whole prompt and
        # nudges the rank-`columns` tie boundary) churned the graphs and ratcheted VRAM
        # up to an OOM. Only re-select once enough NEW tokens accumulated to shift the
        # frequency ranking meaningfully; between rebuilds the subset (and the graphs
        # baked from it) stay valid. (Bypassed when re-enabling a disabled head.)
        if not reenable and self._ids_cpu is not None and \
                (self.observed - self._observed_at_rebuild) < max(_MIN_OBSERVED, self.columns // 4):
            return False
        c = self.counts.clone()
        c[self.vocab_size:] = 0            # head padding rows are never real tokens
        c[0] = 0                           # pad id
        top = torch.topk(c, min(self.columns, c.shape[0])).indices.sort().values
        if self._ids_cpu is not None and not reenable:
            if torch.equal(top, self._ids_cpu):
                self._observed_at_rebuild = self.observed
                return False
            # Hysteresis: only swap the subset when a MATERIAL fraction of columns
            # turns over. Each reply re-observes the whole prompt and nudges the
            # rank-`columns` tie boundary by a few tokens; swapping on every tiny
            # change invalidated all captured draft graphs each job (the VRAM
            # ratchet). Keep the incumbent until enough columns genuinely change.
            # We compare against the FIXED incumbent (not the previous candidate), so
            # small per-reply drift accumulates and trips the threshold within a few
            # replies -- no indefinite staleness -- and the miss-gate probe still
            # catches any real coverage loss in the meantime.
            overlap = torch.isin(top, self._ids_cpu).sum().item()
            if (1.0 - overlap / top.numel()) < _REBUILD_MIN_CHANGE:
                self._observed_at_rebuild = self.observed
                return False
        self._ids_cpu = top
        self._observed_at_rebuild = self.observed
        with torch.inference_mode(False):
            # Gather the fp16 source rows on CPU/RAM and quantize there:
            # quantize_* allocates fp32 blocks on w.device, so gathering +
            # quantizing on the compute device held a full fp16 subset plus
            # quant blocks on GPU0 at every rebuild. self.subset stays a
            # CPU tensor in quant modes (shape/compat only; logits() uses
            # the packed device copy, dequant-chunked for m > 16). In fp16
            # mode the subset IS the serving weight, so it goes to the
            # device as before.
            if self.full is not None:
                self.subset = self.full[top.to(self.full.device)].cpu().contiguous()
            else:
                self.subset = self.full_rows_fn(top).cpu().contiguous()
            self.ids = top.to(self.device)
            # Any quant mode quantizes the subset; int8/int4/q6 select the scheme.
            # (The old gate was `if self.int8:` alone, so int4/q6-only flags silently
            # stayed fp16 unless the caller also set int8 as a master switch.)
            if self.int8 or self.int4 or self.q6:
                from exllamav2.weight_quant import quantize_cpu_first
                w = self.subset
                N, K = w.shape
                if self.q6:
                    from exllamav2.weight_quant import quantize_q6, q6_group_for
                    grp = q6_group_for(K)
                    if grp == 0:
                        print(f"[sparse-head] Q6 needs K % 4 == 0 (got {K}); "
                              f"subset stays fp16", flush = True)
                        self.subset8 = self.subset_s = None
                        self.subset = self.subset.to(self.device)
                    else:
                        self._group = grp
                        self.subset8, self.subset_s = quantize_cpu_first(w, quantize_q6, grp, self.device)
                elif self.int4:
                    # Per-group(32) symmetric INT4, packed two nibbles/byte. Finer
                    # groups than INT8's 128 (the 4-bit range is 16x coarser per
                    # step); same outlier-row rationale as the INT8 subset fix.
                    from exllamav2.weight_quant import quantize_int4, int4_group_for
                    grp = int4_group_for(K)
                    if grp == 0:
                        print(f"[sparse-head] INT4 needs K % 8 == 0 (got {K}); "
                              f"subset stays fp16", flush = True)
                        self.subset8 = self.subset_s = None
                        self.subset = self.subset.to(self.device)
                    else:
                        self._group = grp
                        self.subset8, self.subset_s = quantize_cpu_first(w, quantize_int4, grp, self.device)
                else:
                    # Per-group(128) symmetric INT8, NOT per-output-row: the head rows are
                    # outlier-dominated, so per-row scales collapse the subset logits to a
                    # constant common token once the sparse head activates (acc~0). Same
                    # defect/fix as the drafter weights + INT8 lm_head. Falls back to per-row
                    # if K isn't a multiple of 128.
                    from exllamav2.weight_quant import quantize_int8
                    grp = 128 if K % 128 == 0 else K
                    self._group = grp
                    self.subset8, self.subset_s = quantize_cpu_first(w, quantize_int8, grp, self.device)
            else:
                self.subset = self.subset.to(self.device)
        self.probes = 0
        self.misses = 0
        self.argmax_misses = 0
        self.disabled = False
        self._disabled_at = None
        self._windows_at_rebuild = self.window_count
        return True

    @property
    def active(self) -> bool:
        return self.subset is not None and not self.disabled

    # ------------------------------------------------------------------ draft

    def logits(self, x: torch.Tensor) -> torch.Tensor:
        shp = x.shape
        # GEMV kernels support m <= 16 (the _mm / _dtp_mm cap); use them for
        # the whole draft block, not just m <= 8, so a q_len 9..16 block
        # does not fall back to a dequant + fp16 matmul.
        if self.subset8 is not None and x.numel() // shp[-1] <= 16:
            from exllamav2.ext import exllamav2_ext as ext_c
            if self.q6:
                return ext_c.mtp_q6_gemm(
                    x.reshape(-1, shp[-1]).contiguous(),
                    self.subset8, self.subset_s, self._group).view(*shp[:-1], self.subset.shape[0])
            if self.int4:
                return ext_c.mtp_int4_gemm(
                    x.reshape(-1, shp[-1]).contiguous(),
                    self.subset8, self.subset_s, self._group).view(*shp[:-1], self.subset.shape[0])
            return ext_c.mtp_int8_gemm(
                x.reshape(-1, shp[-1]).contiguous(),
                self.subset8, self.subset_s, self._group).view(*shp[:-1], self.subset.shape[0])
        if self.subset8 is not None:
            # m > 16: the GEMV kernels are capped at m <= 16, and a wider
            # call must not fall back to the CPU fp16 subset (device
            # mismatch, and it would re-materialize the fp16 copy on the
            # device). Dequant the packed rows in blocks on the device
            # instead -- same cold-path pattern as DFlash _mm.
            from exllamav2.weight_quant import dequant_q6, dequant_int8, dequant_int4
            deq = dequant_q6 if self.q6 else (dequant_int4 if self.int4 else dequant_int8)
            xf = x.reshape(-1, shp[-1]).contiguous()
            out = torch.empty((xf.shape[0], self.subset.shape[0]),
                              dtype=torch.half, device=x.device)
            for i in range(0, self.subset.shape[0], 2048):
                j = min(i + 2048, self.subset.shape[0])
                out[:, i:j] = xf @ deq(self.subset8[i:j], self.subset_s[i:j], self._group).t()
            return out.view(*shp[:-1], self.subset.shape[0])
        return x @ self.subset.t()

    def map_ids(self, subset_ids: torch.Tensor) -> torch.Tensor:
        return self.ids[subset_ids]

    def argmax(self, x: torch.Tensor) -> torch.Tensor:
        return self.map_ids(self.logits(x).argmax(dim = -1))

    # ------------------------------------------------------------------ gate

    def should_probe(self) -> bool:
        self.window_count += 1
        if not self.active:
            return False
        # Dense early validation right after a rebuild (catch a bad cold subset
        # within the first reply), then the steady-state cadence.
        if self.window_count - self._windows_at_rebuild <= _PROBE_EARLY:
            return True
        return self.window_count % _PROBE_EVERY == 0

    def probe(self, x: torch.Tensor):
        """Coverage probe: is the full-head argmax token IN the subset?

        The old gate compared full-vs-sparse ARGMAX equality, which conflates
        subset coverage with quantization noise: with an int4 subset vs the int4
        serving head, near-tie argmaxes flip at a few percent even when the
        correct token is present. Each false trip disabled the head for 8192
        tokens AND dropped the TP draft graph (full-head fanout is eager-only),
        collapsing draft speed. Coverage misses are the real defect (the subset
        cannot draft the token at all); a catastrophic argmax divergence (>50%,
        far above any noise floor) still trips as a broken-subset guard.
        """
        if not self.active:
            return
        # Prefer the provider's full-logits fn: it computes on the serving device
        # with the serving (quantized) head. The raw fp16 `full` may be HOST-resident
        # (EAGLE CPU quant-load), and x @ full.t() would be a GPUxCPU matmul.
        if self.full_logits_fn is not None:
            full_id = self.full_logits_fn(x).argmax(dim = -1)
        else:
            full_id = (x @ self.full.t()).argmax(dim = -1)
        sparse_id = self.argmax(x)
        self.probes += int(full_id.numel())
        self.misses += int((~torch.isin(full_id, self.ids)).sum())
        self.argmax_misses += int((full_id != sparse_id).sum())
        _rate = self.misses / max(1, self.probes)
        _amax_rate = self.argmax_misses / max(1, self.probes)
        _early_bad = self.probes >= _PROBE_EARLY and (_rate > _EARLY_MISS_MAX
                                                     or _amax_rate > _EARLY_MISS_MAX)
        if _early_bad or (self.probes >= _PROBE_MIN and (_rate > _MISS_RATE_MAX
                                                         or _amax_rate > 0.5)):
            self.disabled = True
            self._disabled_at = self.observed
            print(f"[sparse-head] coverage miss {_rate:.1%} ({self.misses}/{self.probes}), "
                  f"argmax miss {_amax_rate:.1%}; disabling sparse draft head (full head "
                  f"resumes; re-enables after {_REENABLE_TOKENS} new tokens)", flush = True)


def stats_key_for(model_dir: str, vocab_size: int) -> str:
    return f"{os.path.basename(os.path.normpath(str(model_dir)))}_{vocab_size}"
