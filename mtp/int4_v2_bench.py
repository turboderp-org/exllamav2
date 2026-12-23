"""GPU A/B for the int4 GEMV v2 kernel (EXL2_MTP_INT4_V2).

The v2 kernel is read once from the environment at first launch, so run this
script twice as separate processes:

    EXL2_MTP_INT4_V2=0 CUDA_VISIBLE_DEVICES=0 venv/bin/python mtp/int4_v2_bench.py   # v1
    CUDA_VISIBLE_DEVICES=0 venv/bin/python mtp/int4_v2_bench.py   # v2 (default ON)

It checks parity vs the dequant reference at the DFlash TP shard geometries
(hidden 6656, intermediate 19968/4=4992, group 32, m=3 = W=2 draft q_len)
and times m=1/3/4, printing effective packed-weight GB/s. Kill criterion
(from trylater.md): if v2 is not >= 1.3x faster than v1 at m=3 on the
4992x6656 and 6656x4992 shards, keep EXL2_MTP_INT4_V2 off and take the
next kernel route instead. Server-side validation is still the muse-bench
run + [dflash-timing] (gpu_busy stays >85% => kernel-bound; the win should
show as layers_gpu ms, not as a graph effect).
"""

import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from exllamav2.ext import exllamav2_ext as ext_c
from exllamav2.weight_quant import quantize_int4, dequant_int4

DEV = sys.argv[1] if len(sys.argv) > 1 else "cuda:0"
torch.manual_seed(1234)


def rel_l2(a, b):
    return float((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-9))


def timeit(fn, iters=50):
    for _ in range(10):
        fn()
    torch.cuda.synchronize()
    st, en = torch.cuda.Event(True), torch.cuda.Event(True)
    st.record()
    for _ in range(iters):
        fn()
    en.record()
    torch.cuda.synchronize()
    return st.elapsed_time(en) / iters


def main():
    print(f"EXL2_MTP_INT4_V2={os.environ.get('EXL2_MTP_INT4_V2', '(unset)')!r} on {DEV}",
          flush=True)
    # Parity at draft geometries (both kernels must pass; v2 differs from
    # dequant only by intra-stripe rounding).
    for N, K in ((1024, 6656), (4992, 6656), (6656, 4992), (256, 6656)):
        w = torch.randn(N, K, device=DEV, dtype=torch.half) * 0.02
        q, s = quantize_int4(w, 32)
        deq = dequant_int4(q, s, 32)
        for m in (1, 3, 4):
            x = torch.randn(m, K, device=DEV, dtype=torch.half) * 0.1
            rk = rel_l2(ext_c.mtp_int4_gemm(x, q, s, 32), x @ deq.t())
            assert rk < 5e-3, f"parity FAIL N={N} K={K} m={m}: {rk}"
    print("parity m=1/3/4 at draft shard geometries PASS", flush=True)

    for N, K in ((1024, 6656), (4992, 6656), (6656, 4992), (256, 6656)):
        w = torch.randn(N, K, device=DEV, dtype=torch.half) * 0.02
        q, s = quantize_int4(w, 32)
        packed_bytes = N * (K // 2)
        for m in (1, 3, 4):
            x = torch.randn(m, K, device=DEV, dtype=torch.half) * 0.1
            t = timeit(lambda: ext_c.mtp_int4_gemm(x, q, s, 32))
            print(f"  N={N:5d} K={K:5d} m={m}: {t:.4f} ms  "
                  f"{packed_bytes / 1e6 / (t / 1000) / 1e9:.1f} GB/s (packed bytes)",
                  flush=True)


if __name__ == "__main__":
    main()
