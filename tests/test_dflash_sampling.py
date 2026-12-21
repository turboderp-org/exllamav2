"""
CPU tests for DFlash2 temperature-matched draft sampling (no GPU needed).

1. _accept_precompute generalized-q residual: R/RC == normalize(max(0, p - q)),
   A == min(1, p(d)/q(d)), S == sum(max(0, p - q)); greedy qinfo=None stays
   byte-identical to the legacy point-mass residual.
2. Speculative-sampling exactness: replicating the driver's fast-walk draw order
   on the precomputed buffers, the emitted marginal at every verify row equals
   the target distribution (TV < 0.01 over 200k trials), and the acceptance rate
   matches sum(min(p, q)) theory.
3. _selector_walk sampling: position-0 marginal == softmax(scores/temp) over the
   selector candidates; greedy deterministic; seeded draws reproducible; qinfo
   well-formed.

Usage: venv/bin/python exllamav2-Fork/tests/test_dflash_sampling.py
"""

import os
import sys
import random
import math

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
import torch.nn.functional as F

from exllamav2.mtp_mp import _accept_precompute
from exllamav2.generator.sampler import ExLlamaV2Sampler
from exllamav2.dflash_drafter import DFlashDrafter

torch.manual_seed(7)
V = 64
W = 2
FAILS = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")
    if not ok:
        FAILS.append(name)


class TokStub:
    def get_vocab_size(self):
        return V


def settings(temp=1.0):
    s = ExLlamaV2Sampler.Settings()
    s.temperature = temp
    s.top_k = 0
    s.top_p = 0.0
    s.top_a = 0.0
    s.min_p = 0.0
    s.tfs = 0.0
    s.typical = 0.0
    s.min_temp = 0.0
    s.max_temp = 0.0
    s.temp_exponent = 1.0
    s.smoothing_factor = 0.0
    s.token_repetition_penalty = 1.0
    s.token_frequency_penalty = 0.0
    s.token_presence_penalty = 0.0
    s.mirostat = False
    s.xtc_probability = 0.0
    s.dry_multiplier = 0.0
    s.token_bias = None
    s.cfg_scale = None
    s.temperature_last = False
    return s


def make_qinfo(P, k=8, temp=1.0, seed=0):
    """Correlated 'drafter' distribution over top-k candidates per row."""
    g = torch.Generator().manual_seed(seed)
    qinfo = []
    d = []
    for r in range(W):
        scores = P[r].log() + torch.randn(V, generator=g) * 1.5
        cand = torch.topk(scores, k).indices
        qd = torch.softmax(scores[cand] / temp, dim=-1)
        idx = int(torch.multinomial(qd, 1, generator=g).item())
        qinfo.append((cand, qd, float(qd[idx])))
        d.append(int(cand[idx]))
    return qinfo, d


def test_precompute():
    vl = torch.randn(W + 1, V) * 2.0
    qinfo, d = make_qinfo(torch.softmax(vl, dim=-1))
    P, C, RC, tops, A, S = _accept_precompute(vl, settings(), TokStub(), None, None, d, W,
                                              qinfo=qinfo)
    # independent reference
    Pref = torch.softmax(vl, dim=-1)
    okP = torch.allclose(P, Pref, atol=1e-5)
    Rref = Pref.clone()
    for k in range(W):
        cand, qd, _ = qinfo[k]
        Rref[k, cand] -= qd
    Rref.clamp_(min=0.0)
    sref = Rref.sum(-1, keepdim=True)
    Rref = torch.where(sref > 1e-12, Rref / sref, Pref)
    RCref = torch.cumsum(Rref, -1)
    okR = torch.allclose(RC, RCref, atol=1e-5)
    okA = all(abs(float(A[k]) - min(1.0, float(Pref[k, d[k]]) / qinfo[k][2])) < 1e-6
              for k in range(W))
    okS = all(abs(float(S[k]) - float(sref[k, 0])) < 1e-5 for k in range(W))
    check("precompute P == softmax", okP)
    check("precompute residual CDF == normalize(max(0,p-q))", okR)
    check("precompute A == min(1, p/q)", okA)
    check("precompute S == residual mass", okS)

    # greedy byte-identity: qinfo=None residual == point-mass removal (reference
    # built from the RETURNED P -- the ext sampler's softmax is not bit-identical
    # to torch.softmax, only close).
    Pg, Cg, RCg, tg = _accept_precompute(vl, settings(), TokStub(), None, None, d, W)
    Rg = Pg.clone()
    Rg[torch.arange(W), torch.tensor(d)] = 0.0
    sg = Rg.sum(-1, keepdim=True)
    torch.div(Rg, sg, out=Rg)
    Rg = torch.where(sg > 1e-12, Rg, Pg)
    check("greedy residual byte-identical", torch.equal(RCg, torch.cumsum(Rg, -1)))


def walk_emit(P, C, RC, A, d, rng):
    """Replica of the driver fast-walk draw order; returns (emitted tokens, m_acc)."""
    out = []
    for k in range(W):
        thr = float(A[k]) if A is not None else float(P[k, d[k]])
        if rng.random() < thr:
            out.append(d[k])
            continue
        u = torch.tensor(rng.random(), dtype=torch.float32)
        out.append(min(int(torch.searchsorted(RC[k], u).item()), V - 1))
        return out, k
    u = torch.tensor(rng.random(), dtype=torch.float32)
    out.append(min(int(torch.searchsorted(C[W], u).item()), V - 1))
    return out, W


def test_exactness():
    vl = torch.randn(W + 1, V) * 2.0
    P = torch.softmax(vl, dim=-1)
    qinfo, d0 = make_qinfo(P, seed=3)
    _, C, RC, _, A, S = _accept_precompute(vl, settings(), TokStub(), None, None, d0, W,
                                           qinfo=qinfo)
    N = 200000
    rng = random.Random(11)
    counts = [torch.zeros(V) for _ in range(W)]
    acc = [0] * W
    reached = [0] * W
    g = torch.Generator().manual_seed(5)
    for _ in range(N):
        # fresh draft draw per trial (the drafter samples q each round)
        d = []
        for k in range(W):
            cand, qd, _ = qinfo[k]
            d.append(int(cand[torch.multinomial(qd, 1, generator=g).item()]))
        # A depends on the sampled token's q prob; the residual support (cand, qd)
        # is fixed, so RC/C are reused verbatim.
        Ak = torch.tensor([min(1.0, float(P[k, d[k]]) / float(qinfo[k][1][
            (qinfo[k][0] == d[k]).nonzero()[0, 0]])) for k in range(W)])
        e, m_acc = walk_emit(P, C, RC, Ak, d, rng)
        for k, t in enumerate(e[:W]):  # full-accept bonus (row W) is not a draft row
            counts[k][t] += 1
        for k in range(W):
            if k <= m_acc:
                reached[k] += 1
            if k < m_acc:
                acc[k] += 1
    for k in range(W):
        emp = counts[k] / counts[k].sum()
        tv = 0.5 * (emp - P[k]).abs().sum().item()
        check(f"emit marginal row {k} == target (TV<0.01)", tv < 0.01, f"TV={tv:.4f}")
    # theory: per-position acceptance (conditional on reaching the row) = sum_x min(p_k, q_k)
    for k in range(W):
        cand, qd, _ = qinfo[k]
        qfull = torch.zeros(V)
        qfull[cand] = qd
        theory = torch.minimum(P[k], qfull).sum().item()
        emp = acc[k] / max(1, reached[k])
        check(f"acceptance row {k} ~ sum(min(p,q))", abs(emp - theory) < 0.01,
              f"emp={emp:.3f} theory={theory:.3f}")


class WalkStub:
    selector_top_k = 8
    dev = "cpu"
    sel_hidden_proj = torch.randn(16, 4)
    sel_pred_codebook = torch.randn(V, 4)
    sel_succ_codebook = torch.randn(V, 4)

    def _mm(self, x, w):
        return x @ w


def test_selector():
    stub = WalkStub()
    hidden = torch.randn(1, W + 1, 16)
    logits = torch.randn(1, W + 1, V) * 2.0
    anchor = 5
    # greedy determinism
    p1, q1 = DFlashDrafter._selector_walk(stub, hidden, logits, anchor, W)
    p2, q2 = DFlashDrafter._selector_walk(stub, hidden, logits, anchor, W)
    check("greedy deterministic + qinfo None", torch.equal(p1, p2) and q1 is None and q2 is None)
    # seeded reproducibility (rng is a callable, as the driver passes it)
    pa, qa = DFlashDrafter._selector_walk(stub, hidden, logits, anchor, W,
                                          draft_temp=1.0, rng=random.Random(42).random)
    pb, qb = DFlashDrafter._selector_walk(stub, hidden, logits, anchor, W,
                                          draft_temp=1.0, rng=random.Random(42).random)
    check("seeded sampling reproducible", torch.equal(pa, pb))
    okqi = qa is not None and len(qa) == W
    if okqi:
        for t, (cand, qd, qc) in enumerate(qa):
            idx = (cand == int(pa[0, t])).nonzero()[0, 0]
            okqi &= abs(float(qd.sum()) - 1.0) < 1e-5 and abs(float(qd[idx]) - qc) < 1e-6
    check("qinfo well-formed", bool(okqi))
    # position-0 marginal == softmax(scores/temp) over candidates (anchor fixed)
    lg = logits[0, 1:, :].float()
    unary, cand = torch.topk(lg, stub.selector_top_k, dim=-1)
    gate = stub.sel_pred_codebook[anchor].float() * (hidden[0, 1:, :] @ stub.sel_hidden_proj).float()[0]
    scores = unary[0] + stub.sel_succ_codebook[cand[0]].float() @ gate
    qref = torch.softmax(scores, dim=-1)
    N = 40000
    cnt = torch.zeros(stub.selector_top_k)
    rng = random.Random(3).random
    for _ in range(N):
        p, _ = DFlashDrafter._selector_walk(stub, hidden, logits, anchor, W,
                                            draft_temp=1.0, rng=rng)
        idx = (cand[0] == int(p[0, 0])).nonzero()[0, 0]
        cnt[idx] += 1
    emp = cnt / cnt.sum()
    tv = 0.5 * (emp - qref).abs().sum().item()
    check("selector pos-0 marginal == softmax(scores/temp)", tv < 0.02, f"TV={tv:.4f}")


if __name__ == "__main__":
    test_precompute()
    test_exactness()
    test_selector()
    print("ALL PASS" if not FAILS else f"{len(FAILS)} FAILURES: {FAILS}")
    sys.exit(1 if FAILS else 0)
