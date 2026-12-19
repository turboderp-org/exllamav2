"""P3 generation gate: greedy prefill+decode on the MP target in unified-pool mode
(EXL2_KV_POOL=1) vs row mode (=0), user Gemma-4 geometry. Prints the generated token
ids so two fresh-subprocess runs can be diffed for KV parity. No MTP (drafter wiring
is gated separately). Fresh subprocess per run (second process-group init crashes).

Run: EXL2_KV_POOL=1 ../venv/bin/python mtp/pool_gen_test.py
"""
import os, sys, json, time
import torch

sys.path.insert(0, "/home/westfox35/exl2work/exllamav2-Fork")
MODEL_ROOT = "/home/westfox35/exl2work/models"
EXL_DIR = MODEL_ROOT + "/Gemma-4-31B-IT-EXL25-8U-HAD-AWQ-HB16"
HF_DIR = MODEL_ROOT + "/gemma-4-31B-it"


def main():
    from transformers import AutoTokenizer
    from exllamav2.tp_mp import TPProcessGroup

    os.environ.setdefault("EXL2_KV_K", "int8")
    os.environ.setdefault("EXL2_KV_V", "int8")
    os.environ.setdefault("EXL2_KV_SWA", "fp16")
    os.environ.setdefault("EXL2_KV_POOL_IDLE", "2")
    os.environ.setdefault("EXL2_MTP_WARMUP", "0")
    pool = os.environ.get("EXL2_KV_POOL", "0") != "0"

    tok = AutoTokenizer.from_pretrained(HF_DIR)
    ctx = int(os.environ.get("GEN_CTX", "512"))
    n = int(os.environ.get("GEN_N", "40"))
    base = ("The old lighthouse stood at the edge of the town, and every evening "
            "the keeper climbed the stairs to light the lamp. ")
    if os.environ.get("GEN_VARIED"):
        base = ("The old lighthouse stood at the edge of the town, and every evening "
                "the keeper climbed the stairs to light the lamp. Ships passed in the "
                "night, their bells ringing softly across the water. In the morning "
                "the market square filled with fishermen mending nets and arguing "
                "about the weather. A stranger arrived on the Tuesday coach, carrying "
                "a leather case and a letter nobody wanted to deliver. The keeper's "
                "daughter watched him from the window of the chandlery, counting the "
                "buttons on his coat. By Friday the whole town knew his name, and by "
                "Sunday they wished they did not. Storms came early that year, and the "
                "lamp burned longer than it ever had. Nobody spoke of what the light "
                "had shown them on the third night of the gale. ")
    ids = tok(base * 4000, return_tensors="pt").input_ids[:, :ctx]
    assert ids.shape[-1] == ctx

    maxseq = ctx + n + 64
    pg = TPProcessGroup(EXL_DIR, [20.0, 22.0, 22.0, 22.0],
                        max_seq_len=maxseq, cache_tokens=maxseq,
                        cache_base_name="ExLlamaV2Cache_SWA",
                        max_batch=1, max_input_len=3072)
    pg.start()
    print(f"[pool-gen] pool={pool} cache.paged={getattr(pg.cache,'paged',False)}", flush=True)

    with torch.inference_mode():
        t0 = time.perf_counter()
        logits, state = pg.forward_state(ids, last_id_only=True, cpu_logits=True)
        cur = logits.argmax(-1).cpu()
        torch.cuda.synchronize()
        prefill_s = time.perf_counter() - t0
        torch.save(logits.detach().float().cpu(),
                   f"/tmp/pool_prefill_logits_{'pool' if pool else 'row'}.pt")
        gen_ids = [int(cur[0, 0])]
        for _ in range(n - 1):
            logits, state = pg.forward_state(cur, last_id_only=True, cpu_logits=True)
            cur = logits.argmax(-1).cpu()
            gen_ids.append(int(cur[0, 0]))
        torch.cuda.synchronize()
    print(f"[pool-gen] prefill={prefill_s:.2f}s ({ctx/prefill_s:.0f} t/s)", flush=True)
    print("[pool-gen] text: " + repr(tok.decode(gen_ids))[:400], flush=True)
    print("GEN_IDS " + json.dumps(gen_ids), flush=True)
    pg.close()
    os._exit(0)


if __name__ == "__main__":
    main()