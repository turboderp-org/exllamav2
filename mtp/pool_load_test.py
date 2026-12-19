"""P3 load gate: build the MP target in unified-pool mode (EXL2_KV_POOL=1) on the
user's exact Gemma-4 config and verify the paged cache is created rank-narrowed on
the master, the VRAM reservation holds (no OOM), and the pool geometry is sane.
Load-only (no generation): the forward-path wiring is gated separately.

Run: EXL2_KV_POOL=1 ../venv/bin/python mtp/pool_load_test.py
"""
import os, sys, time

os.environ.setdefault("EXL2_KV_POOL", "1")
os.environ.setdefault("EXL2_KV_POOL_IDLE", "2")
os.environ.setdefault("EXL2_KV_K", "int8")
os.environ.setdefault("EXL2_KV_V", "int8")
os.environ.setdefault("EXL2_KV_SWA", "fp16")
os.environ.setdefault("EXL2_KV_INT8", "0")
os.environ.setdefault("NCCL_P2P_LEVEL", "PXB")
os.environ.setdefault("EXL2_MTP_WARMUP", "0")

import torch

MODEL = "/home/westfox35/exl2work/models/Gemma-4-31B-IT-EXL25-8U-HAD-AWQ-HB16"
SPLIT = [20, 22, 22, 22]
MAX_SEQ_LEN = 167936
CACHE_TOKENS = 503808
MAX_BATCH = 3
MAX_INPUT_LEN = 4096

fails = []
def check(name, cond):
    print(("PASS  " if cond else "FAIL  ") + name, flush=True)
    if not cond:
        fails.append(name)

def main():
    from exllamav2.tp_mp import TPProcessGroup
    t0 = time.perf_counter()
    pg = TPProcessGroup(
        MODEL, SPLIT, max_seq_len=MAX_SEQ_LEN, cache_tokens=CACHE_TOKENS,
        cache_base_name="ExLlamaV2Cache_SWA", master_device=0,
        max_batch=MAX_BATCH, max_input_len=MAX_INPUT_LEN)
    pg.start()
    print(f"[pool-load] target loaded in {time.perf_counter()-t0:.1f}s", flush=True)

    c = pg.cache
    check("master cache is paged", getattr(c, "paged", False))
    check("pool_tokens == cache_size", c.pool_tokens == CACHE_TOKENS)
    check("max_seq_len per-slot cap", c.max_seq_len == MAX_SEQ_LEN)
    check("batch_size == max_batch", c.batch_size == MAX_BATCH)
    check("int8 full primary", c.int8_primary and c.kv_modes_full == (8, 8))
    check("fp16 SWA", c.kv_modes_swa == (16, 16) and not c.swa_quant)
    # Rank narrowing: master is rank 0. Full layers (4 kv heads / 4 ranks) -> 1 head;
    # SWA layers (16 kv heads / 4 ranks) -> 4 heads.
    full_kvh = {c.layer_num_kv_heads[i] for i in range(c.num_hidden_layers)
                if not c.is_swa_layer[i] and c.layer_num_kv_heads[i] > 0}
    swa_kvh = {c.layer_num_kv_heads[i] for i in range(c.num_hidden_layers)
               if c.is_swa_layer[i]}
    print(f"[pool-load] rank0 full_kvh={sorted(full_kvh)} swa_kvh={sorted(swa_kvh)}", flush=True)
    from exllamav2.tensor_p import BROADCAST_KV
    _sp = pg.model.tp_context.get_split(BROADCAST_KV)
    print(f"[pool-load] rank0 KV split={_sp}", flush=True)
    check("rank0 full-layer kv heads narrowed to 1", full_kvh == {1})
    # Expected SWA slice = rank0's share of the 16 SWA kv heads under the KV split.
    _exp_swa = None
    for _d, _a, _b in pg.model.tp_context.geometry_splits[
            pg.model.tp_context.geometry_keys[
                next(i for i in range(c.num_hidden_layers) if c.is_swa_layer[i])]]["kv"][0]:
        if _d == 0:
            _exp_swa = _b - _a
    check(f"rank0 SWA kv heads narrowed to {_exp_swa}", swa_kvh == {_exp_swa})
    fp = c.footprint()
    print(f"[pool-load] master cache footprint = {fp/1024**3:.2f} GiB", flush=True)
    print(f"[pool-load] stats = {c.stats()}", flush=True)
    check("footprint positive and bounded", 0 < fp < 20 * 1024**3)
    # Arena page counts.
    check("full arena pages == pool_tokens/128",
          c.num_pages_full == CACHE_TOKENS // 128)
    check("swa arena pages == ring_pages*(batch+idle)",
          c.num_pages_swa == c.ring_pages * (MAX_BATCH + c.idle_lineages))
    for d in range(torch.cuda.device_count()):
        free, total = torch.cuda.mem_get_info(d)
        print(f"[pool-load] GPU{d} used={(total-free)/1024**3:.2f} GiB", flush=True)

    print(("ALL PASS" if not fails else f"{len(fails)} FAILURES: {fails}"), flush=True)
    # Hard exit: daemon workers die with the parent and the CUDA context is
    # released by process exit (avoids the NCCL-teardown shutdown hang).
    os._exit(1 if fails else 0)

if __name__ == "__main__":
    main()