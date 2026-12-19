"""P3 reset/isolation gate: two DISTINCT prompts with a full cache reset between them
in unified-pool mode. Verifies the reset frees lineages/pages and the second job is
not contaminated by the first (no stale KV). Prints both generations for pool-vs-row
comparison. Run: EXL2_KV_POOL=1 ../venv/bin/python mtp/pool_reset_test.py
"""
import os, sys, json, torch

sys.path.insert(0, "/home/westfox35/exl2work/exllamav2-Fork")
MD = "/home/westfox35/exl2work/models/Gemma-4-31B-IT-EXL25-8U-HAD-AWQ-HB16"
HF = "/home/westfox35/exl2work/models/gemma-4-31B-it"


def gen(pg, tok, prompt, n):
    ids = tok(prompt, return_tensors="pt").input_ids
    with torch.inference_mode():
        logits, _ = pg.forward_state(ids, last_id_only=True, cpu_logits=True)
        cur = logits.argmax(-1).cpu()
        out = [int(cur[0, 0])]
        for _ in range(n - 1):
            logits, _ = pg.forward_state(cur, last_id_only=True, cpu_logits=True)
            cur = logits.argmax(-1).cpu()
            out.append(int(cur[0, 0]))
    return out


def main():
    from transformers import AutoTokenizer
    from exllamav2.tp_mp import TPProcessGroup
    os.environ.setdefault("EXL2_KV_K", "int8")
    os.environ.setdefault("EXL2_KV_V", "int8")
    os.environ.setdefault("EXL2_KV_SWA", "fp16")
    os.environ.setdefault("EXL2_KV_POOL_IDLE", "2")
    os.environ.setdefault("EXL2_MTP_WARMUP", "0")
    pool = os.environ.get("EXL2_KV_POOL", "0") != "0"
    tok = AutoTokenizer.from_pretrained(HF)
    pg = TPProcessGroup(MD, [20.0, 22.0, 22.0, 22.0], 4096, 4096,
                        "ExLlamaV2Cache_SWA", max_batch=1, max_input_len=3072)
    pg.start()
    print(f"[pool-reset] pool={pool} paged={getattr(pg.cache,'paged',False)}", flush=True)
    a = gen(pg, tok, "The old lighthouse stood at the edge of town, and every evening the keeper climbed the stairs to light the lamp. He had done this for forty years, and ", 24)
    pg.mtp_reset_cache()
    b = gen(pg, tok, "The capital of France is", 16)
    pg.mtp_reset_cache()
    c = gen(pg, tok, "Water freezes at a temperature of", 16)
    print("A_IDS " + json.dumps(a), flush=True)
    print("B_IDS " + json.dumps(b), flush=True)
    print("C_IDS " + json.dumps(c), flush=True)
    print("[pool-reset] A: " + repr(tok.decode(a))[:200], flush=True)
    print("[pool-reset] B: " + repr(tok.decode(b))[:200], flush=True)
    print("[pool-reset] C: " + repr(tok.decode(c))[:200], flush=True)
    print(f"[pool-reset] registry={pg.cache.stats() if getattr(pg.cache,'paged',False) else 'row'}", flush=True)
    pg.close()
    os._exit(0)


if __name__ == "__main__":
    main()