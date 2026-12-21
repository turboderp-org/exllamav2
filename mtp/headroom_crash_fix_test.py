"""GPU verification of the 2026-12-20 crash fixes + load-time headroom guard.

Uses the user's EXACT config.yml values (Betta-30B-v1e-EXL25-8U, gpu_split
[20,22,22,22], max_seq_len 102400, cache_size 409600, max_batch 4, chunk 2048,
unified paged pool, int8 K/V + fp16 SWA, int8 head). Verifies:
  1. Load completes (the guard's MIN all_reduce does not deadlock the TP group).
  2. The headroom guard caps the KV pool and leaves real prefill headroom on GPU0
     (the crash was a 52 MiB fp32 norm OOM with ~48 MiB free).
  3. Fix 1: a master-side fanout exception marks the group failed -> workers_alive()
     False (so the owner reloads instead of wedging the next forward in NCCL).
Run as a fresh subprocess. No parity test (user ban respected) -- load + mechanism.
"""
import os, sys, torch

os.environ.setdefault("EXL2_KV_POOL", "1")
os.environ.setdefault("EXL2_KV_K", "int8")
os.environ.setdefault("EXL2_KV_V", "int8")
os.environ.setdefault("EXL2_KV_SWA", "fp16")
os.environ.setdefault("EXL2_HEAD_WEIGHTS", "int8")
os.environ.setdefault("EXL2_HEAD_INT8", "1")
os.environ.setdefault("EXL2_TP_GRAPHS", "1")
os.environ.setdefault("NCCL_P2P_LEVEL", "PXB")

from exllamav2.tp_mp import TPProcessGroup

MODEL = "/home/westfox35/exl2work/models/Betta-30B-v1e-EXL25-8U-HAD-AWQ-HB16"
GPU_SPLIT = [20, 22, 22, 22]
MAX_SEQ_LEN = 102400
CACHE_TOKENS = 409600
MAX_BATCH = 4
CHUNK = 2048


def main():
    torch.cuda.init()
    free0_before = torch.cuda.mem_get_info(0)[0]
    print(f"[test] GPU0 free before load: {free0_before // 1024**2} MiB", flush=True)

    pg = TPProcessGroup(
        MODEL, GPU_SPLIT,
        max_seq_len=MAX_SEQ_LEN,
        cache_tokens=CACHE_TOKENS,
        cache_base_name="ExLlamaV2Cache_SWA",
        max_batch=MAX_BATCH,
        max_input_len=CHUNK,
    )
    pg.start()  # loads weights + KV pool on every rank; guard runs here
    print("[test] LOAD OK (no all_reduce deadlock)", flush=True)

    cache = pg.cache
    pool = getattr(cache, "pool_tokens", None)
    seq = getattr(cache, "max_seq_len", None)
    print(f"[test] cache pool_tokens={pool} (requested {CACHE_TOKENS}), "
          f"max_seq_len={seq} (requested {MAX_SEQ_LEN})", flush=True)
    assert pg.workers_alive(), "workers should be alive after a clean load"

    free0_after = torch.cuda.mem_get_info(0)[0]
    print(f"[test] GPU0 free after load: {free0_after // 1024**2} MiB", flush=True)
    # The crash had ~48 MiB free. The guard must leave substantial prefill headroom.
    assert free0_after >= 512 * 1024**2, \
        f"headroom guard left only {free0_after // 1024**2} MiB free on GPU0"
    if pool is not None:
        assert pool <= CACHE_TOKENS, "pool must not exceed requested capacity"
    print("[test] HEADROOM OK (>=512 MiB free on GPU0 for prefill activations)", flush=True)

    # ---- Fix 1: master-side fanout exception -> group declared failed ----
    import exllamav2.tp_mp as tp
    orig = tp._worker_forward
    def _boom(*a, **k):
        raise RuntimeError("simulated master-side prefill OOM")
    tp._worker_forward = _boom
    try:
        ids = torch.zeros((1, 16), dtype=torch.long)
        try:
            pg.forward(ids, 0, 16, 1, True)
        except RuntimeError as e:
            print(f"[test] forward raised as expected: {e}", flush=True)
        assert pg._group_failed, "_group_failed must be set after a master-side fanout exception"
        assert not pg.workers_alive(), "workers_alive() must be False once the group is failed"
        print("[test] FAIL-FATAL OK (group declared dead -> owner will reload)", flush=True)
    finally:
        tp._worker_forward = orig

    pg.close()
    print("[test] ALL PASS", flush=True)


if __name__ == "__main__":
    main()
