"""Regression: page-table buffer shape must stay stable across batched + row-view
scalar forwards. Reproduces the live crash (ensure_pt_buffers 'full shape change
(3,1312)->(1,1312)'): a batched forward allocates the buffer at the full paged
batch, then a row-view scalar forward (forward_state_row, batch_size=1) must NOT
resize it. Run: EXL2_KV_POOL=1 ../venv/bin/python mtp/pool_rowview_test.py
"""
import os, sys, torch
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
    os.environ.setdefault("EXL2_KV_K", "int8")
    os.environ.setdefault("EXL2_KV_V", "int8")
    os.environ.setdefault("EXL2_KV_SWA", "fp16")
    os.environ.setdefault("EXL2_KV_POOL_IDLE", "2")
    os.environ.setdefault("EXL2_MTP_WARMUP", "0")
    tok = AutoTokenizer.from_pretrained(HF)
    ctx = 256
    pa = ("The old lighthouse stood at the edge of the town, and every evening the "
          "keeper climbed the stairs to light the lamp. ")
    pb = ("In the morning the market square filled with fishermen mending nets and "
          "arguing about the weather and the price of salt. ")
    ia = tok(pa * 40, return_tensors="pt").input_ids[:, :ctx]
    ib = tok(pb * 40, return_tensors="pt").input_ids[:, :ctx]
    ids = torch.cat([ia, ib], dim=0)
    pg = TPProcessGroup(MD, [20.0, 22.0, 22.0, 22.0], ctx + 64, ctx + 64,
                        "ExLlamaV2Cache_SWA", max_batch=2, max_input_len=3072)
    pg.start()
    c = pg.cache
    check("paged", getattr(c, "paged", False))
    pg.pool_set_identity(0, "tA", 0, ia[0])
    pg.pool_set_identity(1, "tB", 0, ib[0])
    with torch.inference_mode():
        c.begin_prefill_staging(ctx, rows=[0, 1])
        plg = pg.forward_prefill_batch(ids, [0, 0], [0, 0], [0, 1], last_id_only=True)
        c.end_prefill_staging()
        cur = plg.argmax(-1).cpu()
        # batched decode (allocates pt buffers at full batch=2)
        for _ in range(4):
            lg = pg.forward_batch(cur, [ctx, ctx], [0, 1], last_id_only=True)
            cur = lg.argmax(-1).cpu()
        torch.cuda.synchronize()
    check("batched decode ok", True)
    # row-view scalar forward (batch_size=1) AFTER batched — the live crash path.
    try:
        with torch.inference_mode():
            lg0, _ = pg.forward_state_row(0, cur[0:1], last_id_only=True)
        check("row-view scalar forward after batched (no shape-change crash)", lg0 is not None)
    except RuntimeError as e:
        check(f"row-view scalar forward (got {e})", False)
    # buffer shape stayed at the full paged batch
    shp = pg.model.tp_context.pt_shape.get("full")
    check(f"pt buffer shape stable at full batch {shp}", shp == (c.batch_size, c.max_pages_seq))
    print("ALL PASS" if not fails else f"{len(fails)} FAILURES: {fails}", flush=True)
    pg.close()
    os._exit(1 if fails else 0)


if __name__ == "__main__":
    main()