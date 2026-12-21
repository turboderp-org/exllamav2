"""DFlash BATCH-driver repro: verify DFlash rides MTPMPBatchDriver (per-row aux
context, mode-B draft, budget hook). NO parity comparison. B=1 first.

Usage (from ~/exl2work):
  DFLASH_MODEL_DIR=models/Muse-Glimmer-1.5-30B-EXL25-6U-HB16 \
  python exllamav2-Fork/mtp/muse_batch_repro.py [budget]
"""
import os
import sys

os.environ.setdefault("EXL2_KV_POOL", "1")
os.environ.setdefault("EXL2_KV_K", "int8")
os.environ.setdefault("EXL2_KV_V", "int8")
os.environ.setdefault("EXL2_KV_SWA", "fp16")
# Match the server drafter quant config (mtp_weights q6 / mtp_kv_cache int8 /
# head_weights int8 / sparse_weights q6).
os.environ.setdefault("EXL2_MTP_WEIGHTS", "q6")
os.environ.setdefault("EXL2_EAGLE_KV", "int8")
os.environ.setdefault("EXL2_HEAD_WEIGHTS", "int8")
os.environ.setdefault("EXL2_SPARSE_WEIGHTS", "q6")

import torch

MD = os.environ.get("DFLASH_MODEL_DIR", "models/Muse-Glimmer-1.5-30B-EXL25-6U-HB16")
DRAFT = os.environ.get("DFLASH_DRAFT_DIR", "weights/Muse-Glimmer-1.5-30B-assistant")
MAXSEQ = int(os.environ.get("DFLASH_MAXSEQ", "4096"))
W = int(os.environ.get("DFLASH_NUM_TOKENS", "7"))
ROUNDS = int(os.environ.get("DFLASH_ROUNDS", "80"))
PROMPT = os.environ.get("DFLASH_PROMPT", "Hello, how are you today?")
SPLIT = [float(x) for x in os.environ.get("DFLASH_SPLIT", "20,22,22,22").split(",")]
BUDGET = len(sys.argv) > 1 and sys.argv[1] == "budget"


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
    print("[batch-repro] loaded", flush=True)

    enc = tok.encode(PROMPT)
    if hasattr(enc, "tolist"):
        enc = enc.view(-1).tolist()
    ids = torch.tensor([[200000] + list(enc)], dtype=torch.long)
    n = ids.shape[-1]

    settings = ExLlamaV2Sampler.Settings()
    settings.temperature = float(os.environ.get("DFLASH_TEMP", "0.7"))
    settings.top_p = 0.9
    settings.top_k = 64
    if BUDGET:
        settings.reasoning_budget_tokens = 48
        settings.reasoning_budget_message = "\n\nFinal answer:"
        settings.reasoning_start_tag = "<|channel>thought"
        settings.reasoning_end_tag = "<channel|>"
        settings.reasoning_budget_start_open = True

    # Prefill row 0 with aux (DFlash draft context).
    pg.prefill_staging_begin(0, pg.cache.seq_lens[0] + n)
    logits, state, aux = pg.forward_state_row(0, ids, last_id_only=True,
                                              return_row_aux=True)
    pg.prefill_staging_end(0)
    seq_ids = ids.clone()
    drv.begin_row(0, ids, logits, state, settings=settings, tokenizer=tok,
                  seq_ids=seq_ids, aux=aux, aux_p0=0)
    print("[batch-repro] begin_row done ctx_len=%d" % drafter._ctx_len[0], flush=True)
    free0, tot0 = torch.cuda.mem_get_info(0)
    print("[batch-repro] GPU0 used=%d MiB free=%d MiB (weights=%s)"
          % ((tot0 - free0) // 2**20, free0 // 2**20, drafter._w_mode), flush=True)

    out = []
    for _ in range(ROUNDS):
        bursts = drv.step_batch([0], {0: settings}, tok, {0: seq_ids})
        ts = bursts.get(0, [])
        if not ts:
            break
        out.extend(ts)
        seq_ids = torch.cat([seq_ids, torch.tensor([ts], dtype=torch.long)], dim=-1)
    st = drv.stats() if hasattr(drv, "stats") else {}
    _r = getattr(drv, "mtp_rounds", 0) or 0
    _agree = (drv.draft_agree_sum / drv.draft_agree_n
              if getattr(drv, "draft_agree_n", 0) else 0.0)
    print("[batch-repro] rounds=%s acc=%s emitted=%s acc/round=%.3f emit/round=%.3f agree=%.3f"
          % (_r, getattr(drv, "mtp_acc", "?"), len(out),
             (getattr(drv, "mtp_acc", 0) / _r) if _r else 0.0,
             len(out) / _r if _r else 0.0, _agree), flush=True)
    print("[batch-repro] TEXT:", tok.decode(torch.tensor([out]))[0], flush=True)
    pg.close()
    print("[batch-repro] CLOSED", flush=True)
    # Hard exit after results: skips interpreter-shutdown NCCL/CUDA static
    # destructors that std::terminate once peers have exited (the benign EXIT 134
    # teardown abort). Results are already printed; the server keeps its pg alive.
    os._exit(0)


if __name__ == "__main__":
    main()