"""P3 MTP gate: Gemma-4 assistant drafter on MP in unified-pool mode (EXL2_KV_POOL=1)
vs row (=0). User geometry: EXL25-8U-HAD-AWQ-HB16, split [20,22,22,22], int8 K/V full +
fp16 SWA, draft window 3, B=1. Prints acceptance stats + generated text so two fresh
subprocess runs can be compared (greedy parity masks bad drafts -- gate on acceptance).

Run: EXL2_KV_POOL=1 ../venv/bin/python mtp/pool_mtp_test.py
"""
import os, sys, time, json, torch

sys.path.insert(0, "/home/westfox35/exl2work/exllamav2-Fork")
MD = "/home/westfox35/exl2work/models/Gemma-4-31B-IT-EXL25-8U-HAD-AWQ-HB16"
DRAFT_DIR = "/home/westfox35/exl2work/models/gemma-4-31B-it-assistant"
HF_DIR = "/home/westfox35/exl2work/models/gemma-4-31B-it"
WINDOW = 3


def main():
    from transformers import AutoTokenizer
    from exllamav2.tp_mp import TPProcessGroup, MTPMPDriver
    from exllamav2.mtp_drafter import Gemma4AssistantDrafter

    os.environ.setdefault("EXL2_KV_K", "int8")
    os.environ.setdefault("EXL2_KV_V", "int8")
    os.environ.setdefault("EXL2_KV_SWA", "fp16")
    os.environ.setdefault("EXL2_KV_POOL_IDLE", "2")
    os.environ.setdefault("EXL2_MTP_WARMUP", "0")
    pool = os.environ.get("EXL2_KV_POOL", "0") != "0"

    tok = AutoTokenizer.from_pretrained(HF_DIR)
    ctx = int(os.environ.get("MTP_CTX", "512"))
    ngen = int(os.environ.get("MTP_N", "40"))
    base = ("The old lighthouse stood at the edge of the town, and every evening "
            "the keeper climbed the stairs to light the lamp. ")
    ids = tok(base * 4000, return_tensors="pt").input_ids[:, :ctx]
    maxseq = ctx + ngen + 64

    pg = TPProcessGroup(MD, [20.0, 22.0, 22.0, 22.0], maxseq, maxseq,
                        "ExLlamaV2Cache_SWA", max_batch=1, max_input_len=3072)
    pg.start()
    drafter = Gemma4AssistantDrafter(pg, DRAFT_DIR, device=0, num_draft_tokens=WINDOW)
    pg.enable_mtp(drafter, WINDOW)
    print(f"[pool-mtp] pool={pool} paged={getattr(pg.cache,'paged',False)}", flush=True)

    with torch.inference_mode():
        logits, state = pg.forward_state(ids, last_id_only=True, cpu_logits=True)
        drv = MTPMPDriver(pg, drafter, window=WINDOW)
        drv.begin(ids, logits, state)
        for _ in range(8):
            drv.step()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out_ids = []
        while len(out_ids) < ngen:
            out_ids.append(drv.step())
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
    stats = drv.stats()
    text = tok.decode(out_ids)
    print(f"[pool-mtp] gen_tps={len(out_ids)/dt:.2f} stats={json.dumps(stats)}", flush=True)
    print("[pool-mtp] text: " + repr(text)[:400], flush=True)
    print("MTP_IDS " + json.dumps(out_ids), flush=True)
    pg.close()
    os._exit(0)


if __name__ == "__main__":
    main()