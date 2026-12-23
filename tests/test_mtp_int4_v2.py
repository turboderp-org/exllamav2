"""CPU reference for the int4 GEMV v2 kernel (mtp_int4.cu, default ON via EXL2_MTP_INT4_V2).

The CUDA kernel itself cannot run on CPU, so this test re-implements the
v2 stripe partitioning exactly (16-weight uint64 stripes, lane*16 stepping
512, dual even/odd FMA chains summed per stripe, then scaled by the group
scale, with the defensive 8-weight tail) and checks it against the
dequant_int4 reference used by mtp/int4_weight_test.py. It validates the
indexing / tail / group-boundary logic -- the parts a CUDA edit can get
wrong silently -- at draft geometries (K=6656 hidden, K=4992 TP shard,
group 32, m=1..4 = the W=2 draft's q_len=3).

Dispatch eligibility (m <= 4, K % 16 == 0, group % 16 == 0) is enforced in
mtp_int4_gemm_cuda_t; note group % 16 == 0 plus K % group == 0 already
implies K % 16 == 0, so the tail is defensive only.
"""

import importlib.util
import os

import torch

# Load weight_quant by file path: importing the exllamav2 package pulls in the
# CUDA extension, which is unavailable in CPU-only checkouts. weight_quant
# itself is pure torch.
_spec = importlib.util.spec_from_file_location(
    "weight_quant", os.path.join(os.path.dirname(__file__), "..", "exllamav2", "weight_quant.py"))
_wq = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_wq)
quantize_int4, dequant_int4 = _wq.quantize_int4, _wq.dequant_int4


def _unpack(q: torch.Tensor) -> torch.Tensor:
    """Packed uint8 (N, K/2) -> signed int8 weights (N, K), low nibble = even k."""
    lo = (q & 0xF).to(torch.int8)
    hi = (q >> 4).to(torch.int8)
    lo = torch.where(lo >= 8, lo - 16, lo)
    hi = torch.where(hi >= 8, hi - 16, hi)
    return torch.stack((lo, hi), dim=-1).view(q.shape[0], q.shape[1] * 2)


def _stripe(x: torch.Tensor, w: torch.Tensor, k: int, width: int) -> torch.Tensor:
    """One stripe: even/odd FMA chains, summed (mirrors the kernel's a0/a1)."""
    a0 = torch.zeros(x.shape[0], dtype=torch.float64)
    a1 = torch.zeros(x.shape[0], dtype=torch.float64)
    for j in range(0, width, 2):
        a0 += x[:, k + j].to(torch.float64) * w[k + j].to(torch.float64)
        if j + 1 < width:
            a1 += x[:, k + j + 1].to(torch.float64) * w[k + j + 1].to(torch.float64)
    return a0 + a1


def int4_v2_reference(x: torch.Tensor, q: torch.Tensor, s: torch.Tensor, group: int) -> torch.Tensor:
    """v2 algorithm on CPU: x (m, K) half, q (N, K/2) uint8, s (N, K/group) half."""
    w_all = _unpack(q)
    out = torch.zeros((x.shape[0], q.shape[0]), dtype=torch.float64)
    for n in range(q.shape[0]):
        for lane in range(32):
            k = lane * 16
            while k + 16 <= x.shape[1]:
                out[:, n] += _stripe(x, w_all[n], k, 16) * s[n, k // group].to(torch.float64)
                k += 512
            if k < x.shape[1]:
                # Defensive tail (K % 16 == 8): exactly one 8-weight stripe.
                assert x.shape[1] - k == 8, f"unexpected tail at k={k}, K={x.shape[1]}"
                out[:, n] += _stripe(x, w_all[n], k, 8) * s[n, k // group].to(torch.float64)
    return out.half()


def _stripe_coverage(K: int) -> torch.Tensor:
    counts = torch.zeros(K, dtype=torch.int64)
    for lane in range(32):
        k = lane * 16
        while k + 16 <= K:
            counts[k:k + 16] += 1
            k += 512
        if k < K:
            counts[k:k + 8] += 1
    return counts


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-9))


def test_stripe_coverage_exactly_once():
    for K in (16, 512, 520, 1024, 4992, 6656):
        counts = _stripe_coverage(K)
        assert torch.equal(counts, torch.ones(K, dtype=torch.int64)), \
            f"K={K}: stripe partition does not cover each k exactly once"


def test_v2_reference_parity_draft_geometries():
    torch.manual_seed(1234)
    cases = [(37, 4992, 32), (16, 6656, 32), (8, 1024, 16), (5, 16, 16)]
    for N, K, grp in cases:
        w = torch.randn(N, K, dtype=torch.half) * 0.02
        q, s = quantize_int4(w, grp)
        deq = dequant_int4(q, s, grp)
        for m in (1, 2, 3, 4):
            x = torch.randn(m, K, dtype=torch.half) * 0.1
            got = int4_v2_reference(x, q, s, grp)
            assert got.shape == (m, N)
            assert _rel_l2(got, x @ deq.t()) < 5e-3, f"N={N} K={K} grp={grp} m={m}"


def test_incremental_group_index_matches_division():
    # The v2 kernel advances the scale group index incrementally instead of
    # dividing k / group_size per stripe. Mirror its logic exactly and
    # check it against the division for every lane, including groups that
    # do not divide the 512 step (48: fallback path) and group == K.
    for K, grp in ((4992, 32), (6656, 32), (1024, 16), (960, 48),
                   (512, 512), (6656, 128)):
        assert K % grp == 0 and grp % 16 == 0
        for lane in range(32):
            gi = (lane * 16) // grp
            gs_divides_step = (512 % grp == 0)
            gs_step = (512 // grp) if gs_divides_step else 0
            k = lane * 16
            while k + 16 <= K:
                assert gi == k // grp, f"K={K} grp={grp} lane={lane} k={k}"
                if gs_divides_step:
                    gi += gs_step
                else:
                    gi = (k + 512) // grp
                k += 512


def test_tail_is_unreachable_under_dispatch_guards():
    # A 16-wide stripe needs group % 16 == 0 and K % group == 0, which forces
    # K % 16 == 0 -- so the kernel's 8-wide tail can never fire for eligible
    # shapes (it exists only as defence if the guards are ever relaxed).
    # The K=520 partition in the coverage test exercises the tail *logic*;
    # parity at group 8 would be wrong because a 16-wide stripe would cross
    # an 8-wide group boundary and a single scale could not apply.
    for K, grp in ((4992, 32), (6656, 32), (1024, 16)):
        assert K % grp == 0 and grp % 16 == 0 and K % 16 == 0
