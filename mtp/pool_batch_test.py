"""P3/P5 B>1 + two-salt isolation gate. Two slots, DISTINCT tenants (cache_salt),
batched prefill + batched graph decode in unified-pool mode. Verifies:
  - B>1 multi-batch forward generates coherent independent text per slot.
  - Strict salt isolation: each slot's page table references ONLY its own tenant's
    lineage pages; cross-salt attach raises IsolationError; no cross-salt dedup.
Run: EXL2_KV_POOL=1 ../venv/bin/python mtp/pool_batch_test.py
"""
import os, sys, json, torch

sys.path.insert(0, "/home/westfox35/exl2work/exllamav2-Fork")
MD = "/home/westfox35/exl2work/models/Gemma-4-31B-IT-EXL25-8U-HAD-AWQ-HB16"
HF = "/home/westfox35/exl2work/models/gemma-4-31B-it"

fails = []
def check(name, cond):
    print(("PASS  " if cond else "FAIL  ") + name, flush=True)
    if not cond:
        fails.append(name)


def main():
    from transformers import AutoTokenizer
    from exllamav2.tp_mp import TPProcessGroup
    from exllamav2.kv_pool import IsolationError
    os.environ.setdefault("EXL2_KV_K", "int8")
    os.environ.setdefault("EXL2_KV_V", "int8")
    os.environ.setdefault("EXL2_KV_SWA", "fp16")
    os.environ.setdefault("EXL2_KV_POOL_IDLE", "2")
    os.environ.setdefault("EXL2_MTP_WARMUP", "0")
    pool = os.environ.get("EXL2_KV_POOL", "0") != "0"
    tok = AutoTokenizer.from_pretrained(HF)
    ctx, n = 256, 24
    # Same-length prompts, DIFFERENT text + DIFFERENT tenants.
    pa = ("The old lighthouse stood at the edge of the town, and every evening the "
          "keeper climbed the stairs to light the lamp. ")
    pb = ("In the morning the market square filled with fishermen mending nets and "
          "arguing about the weather and the price of salt. ")
    ia = tok(pa * 40, return_tensors="pt").input_ids[:, :ctx]
    ib = tok(pb * 40, return_tensors="pt").input_ids[:, :ctx]
    assert ia.shape[-1] == ctx and ib.shape[-1] == ctx
    ids = torch.cat([ia, ib], dim=0)  # (2, ctx)

    pg = TPProcessGroup(MD, [20.0, 22.0, 22.0, 22.0], ctx + n + 64, ctx + n + 64,
                        "ExLlamaV2Cache_SWA", max_batch=2, max_input_len=3072)
    pg.start()
    c = pg.cache
    print(f"[pool-batch] pool={pool} paged={getattr(c,'paged',False)}", flush=True)
    if not getattr(c, "paged", False):
        print("SKIP: not paged"); os._exit(0)

    # Distinct tenant identities per slot.
    pg.pool_set_identity(0, "tenantA", 0, ia[0])
    pg.pool_set_identity(1, "tenantB", 0, ib[0])

    with torch.inference_mode():
        c.begin_prefill_staging(ctx, rows=[0, 1])
        plg = pg.forward_prefill_batch(ids, [0, 0], [0, 0], [0, 1], last_id_only=True)
        c.end_prefill_staging()
        torch.cuda.synchronize()
        cur = plg.argmax(-1).cpu()
        outs = [[int(cur[0, 0])], [int(cur[1, 0])]]
        sl = [ctx, ctx]
        for step in range(n - 1):
            lg = pg.forward_batch(cur, sl, [0, 1], last_id_only=True)
            cur = lg.argmax(-1).cpu()
            for b in range(2):
                outs[b].append(int(cur[b, 0]))
            sl = [s + 1 for s in sl]
        torch.cuda.synchronize()

    ta, tb = tok.decode(outs[0]), tok.decode(outs[1])
    print("[pool-batch] A: " + repr(ta)[:160], flush=True)
    print("[pool-batch] B: " + repr(tb)[:160], flush=True)
    check("slot0 generated tokens", len(outs[0]) == n)
    check("slot1 generated tokens", len(outs[1]) == n)
    check("slots produced different text (distinct prompts)", ta != tb)

    # Isolation: page tables reference only own-tenant lineage pages.
    reg = c.registry
    la = reg.lineages[c._slot_lineage[0]]
    lb = reg.lineages[c._slot_lineage[1]]
    check("slot0 lineage salt == tenantA", la.salt == "tenantA")
    check("slot1 lineage salt == tenantB", lb.salt == "tenantB")
    pa_pages = set(la.pages.get("full", []))
    pb_pages = set(lb.pages.get("full", []))
    check("full-page sets disjoint (no cross-tenant sharing)", not (pa_pages & pb_pages))
    # Every page in slot0's table is owned by lineage A.
    ok = all(reg.arenas["full"].owner[p] == la.id for p in c.pt_full[0])
    check("slot0 page table owned by lineage A", ok)
    ok = all(reg.arenas["full"].owner[p] == lb.id for p in c.pt_full[1])
    check("slot1 page table owned by lineage B", ok)
    # Cross-salt attach must raise.
    try:
        reg.attach(la.id, 1, "tenantB", 0)
        check("cross-salt attach refused", False)
    except IsolationError:
        check("cross-salt attach refused", True)
    # Cross-salt match returns nothing (no token comparison across tenants).
    m, ml = reg.match(ia[0].tolist(), "tenantB", 0)
    check("cross-salt match returns no lineage", m is None)
    print(f"[pool-batch] registry={reg.stats()}", flush=True)
    print("ALL PASS" if not fails else f"{len(fails)} FAILURES: {fails}", flush=True)
    pg.close()
    os._exit(1 if fails else 0)


if __name__ == "__main__":
    main()