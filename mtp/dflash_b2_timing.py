"""DFlash concurrency timing: admit B rows, step them together, report per-stage
ms/round + per-row t/s. Isolates whether the per-row scalar verify (B x cost) or
the TP draft fan-out dominates the concurrent-request t/s collapse.

One B per invocation (fresh subprocess; second TPProcessGroup init crashes).
  DFLASH_B=1 EXL2_DFLASH_TP=1 DFLASH_SPLIT=15,22,22,22 venv/bin/python exllamav2-Fork/mtp/dflash_b2_timing.py
  DFLASH_B=2 EXL2_DFLASH_TP=1 ...
  DFLASH_B=2 EXL2_DFLASH_TP=0 ...   (master-only drafter, isolates TP overhead)
"""
import os
import sys
import time

os.environ.setdefault("EXL2_KV_POOL", "1")
os.environ.setdefault("EXL2_KV_K", "int8")
os.environ.setdefault("EXL2_KV_V", "int8")
os.environ.setdefault("EXL2_KV_SWA", "fp16")
os.environ.setdefault("EXL2_MTP_WEIGHTS", "int4")
os.environ.setdefault("EXL2_EAGLE_KV", "int8")
os.environ.setdefault("EXL2_HEAD_WEIGHTS", "int8")

import torch

MD = os.environ.get("DFLASH_MODEL_DIR", "models/Muse-Glimmer-1.5-30B-EXL25-6U-HB16")
DRAFT = os.environ.get("DFLASH_DRAFT_DIR", "weights/Muse-Glimmer-1.5-30B-assistant")
MAXSEQ = int(os.environ.get("DFLASH_MAXSEQ", "4096"))
W = int(os.environ.get("DFLASH_NUM_TOKENS", "2"))
ROUNDS = int(os.environ.get("DFLASH_ROUNDS", "80"))
B = int(os.environ.get("DFLASH_B", "2"))
SPLIT = [float(x) for x in os.environ.get("DFLASH_SPLIT", "15,22,22,22").split(",")]
PROMPT = os.environ.get("DFLASH_PROMPT", "Hello, how are you today?")


def main():
    from exllamav2 import ExLlamaV2Config, ExLlamaV2Tokenizer
    from exllamav2.tp_mp import TPProcessGroup
    from exllamav2.dflash_drafter import DFlashDrafter
    from exllamav2.mtp_mp import MTPMPBatchDriver
    from exllamav2.generator import ExLlamaV2Sampler
    c = ExLlamaV2Config()
    c.model_dir = MD
    c.prepare()
    c.arch_compat_overrides()
    c.max_seq_len = MAXSEQ
    tok = ExLlamaV2Tokenizer(c)
    pg = TPProcessGroup(MD, SPLIT, MAXSEQ, MAXSEQ, "ExLlamaV2Cache_SWA", max_batch=4)
    pg.start()
    drafter = DFlashDrafter(pg, DRAFT, device=0, num_draft_tokens=W)
    pg.enable_mtp(drafter, drafter.num_draft_tokens)
    drv = MTPMPBatchDriver(pg, drafter, window=drafter.num_draft_tokens, heal=False)
    print("[b2] tp_enabled=%s B=%d W=%d" % (getattr(drafter, "_tp_enabled", False), B, W), flush=True)

    settings = ExLlamaV2Sampler.Settings()
    settings.temperature = 0.0
    settings.top_p = 1.0
    settings.top_k = 0

    enc = tok.encode(PROMPT)
    if hasattr(enc, "tolist"):
        enc = enc.view(-1).tolist()
    seq_ids = {}
    for r in range(B):
        ids = torch.tensor([[200000] + list(enc)], dtype=torch.long)
        pg.prefill_staging_begin(r, pg.cache.seq_lens[r] + ids.shape[-1])
        lg, st, aux = pg.forward_state_row(r, ids, last_id_only=True, return_row_aux=True)
        pg.prefill_staging_end(r)
        seq_ids[r] = ids.clone()
        drv.begin_row(r, ids, lg, st, settings=settings, tokenizer=tok,
                      seq_ids=seq_ids[r], aux=aux, aux_p0=0)
    active = list(range(B))
    emitted = {r: 0 for r in active}
    t0 = time.perf_counter()
    for _ in range(ROUNDS):
        if not active:
            break
        bursts = drv.step_batch(active, {r: settings for r in active}, tok, seq_ids)
        nxt = []
        for r in active:
            ts = bursts.get(r, [])
            if ts:
                emitted[r] += len(ts)
                seq_ids[r] = torch.cat([seq_ids[r], torch.tensor([ts], dtype=torch.long)], dim=-1)
                nxt.append(r)
        active = nxt
    dt = time.perf_counter() - t0
    rounds = getattr(drv, "mtp_rounds", 0) or 1
    print("[b2] rounds=%d wall=%.2fs | ms/round: draft=%.2f verify=%.2f gather=%.2f accept=%.2f rewind=%.2f bonus=%.2f total=%.2f"
          % (rounds, dt, drv.t_draft / rounds * 1000, drv.t_verify / rounds * 1000,
             drv.t_gather / rounds * 1000, getattr(drv, "t_accept", 0) / rounds * 1000,
             getattr(drv, "t_rewind", 0) / rounds * 1000, getattr(drv, "t_bonus", 0) / rounds * 1000,
             drv.t_round / rounds * 1000), flush=True)
    for r in range(B):
        print("[b2] row%d emitted=%d t/s=%.2f" % (r, emitted[r], emitted[r] / dt if dt else 0), flush=True)
    pg.close()
    print("[b2] CLOSED", flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
