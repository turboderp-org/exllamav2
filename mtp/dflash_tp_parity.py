"""DFlash TP-shard parity harness (EXL2_DFLASH_TP). ONE arm per invocation (a second
TPProcessGroup init in the same process crashes -- run TP=0 and TP=1 as separate
subprocesses and diff the emitted ids).

Greedy (temp 0): speculative acceptance is lossless, so the EMITTED token stream must
be IDENTICAL with TP on vs off regardless of draft quality. Draft ids / agree may
differ; the generated ids are the parity guarantee. Also prints acc/round + agree +
GPU0 census so the parent can confirm acceptance health + VRAM relief.

Usage (from ~/exl2work):
  EXL2_DFLASH_TP=0 DFLASH_SPLIT=15,22,22,22 venv/bin/python exllamav2-Fork/mtp/dflash_tp_parity.py
  EXL2_DFLASH_TP=1 DFLASH_SPLIT=15,22,22,22 venv/bin/python exllamav2-Fork/mtp/dflash_tp_parity.py
"""
import os
import sys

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
ROUNDS = int(os.environ.get("DFLASH_ROUNDS", "60"))
PROMPT = os.environ.get("DFLASH_PROMPT", "Hello, how are you today?")
SPLIT = [float(x) for x in os.environ.get("DFLASH_SPLIT", "15,22,22,22").split(",")]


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
    print("[parity] loaded tp_enabled=%s" % getattr(drafter, "_tp_enabled", False), flush=True)

    enc = tok.encode(PROMPT)
    if hasattr(enc, "tolist"):
        enc = enc.view(-1).tolist()
    ids = torch.tensor([[200000] + list(enc)], dtype=torch.long)
    n = ids.shape[-1]

    settings = ExLlamaV2Sampler.Settings()
    settings.temperature = 0.0          # greedy: lossless acceptance -> identical output
    settings.top_p = 1.0
    settings.top_k = 0

    pg.prefill_staging_begin(0, pg.cache.seq_lens[0] + n)
    logits, state, aux = pg.forward_state_row(0, ids, last_id_only=True, return_row_aux=True)
    pg.prefill_staging_end(0)
    seq_ids = ids.clone()
    drv.begin_row(0, ids, logits, state, settings=settings, tokenizer=tok,
                  seq_ids=seq_ids, aux=aux, aux_p0=0)
    free0, tot0 = torch.cuda.mem_get_info(0)
    print("[parity] GPU0 used=%d MiB free=%d MiB" % ((tot0 - free0) // 2**20, free0 // 2**20), flush=True)

    out = []
    for _ in range(ROUNDS):
        bursts = drv.step_batch([0], {0: settings}, tok, {0: seq_ids})
        ts = bursts.get(0, [])
        if not ts:
            break
        out.extend(ts)
        seq_ids = torch.cat([seq_ids, torch.tensor([ts], dtype=torch.long)], dim=-1)
    _r = getattr(drv, "mtp_rounds", 0) or 0
    _agree = (drv.draft_agree_sum / drv.draft_agree_n if getattr(drv, "draft_agree_n", 0) else 0.0)
    print("[parity] rounds=%s acc/round=%.3f agree=%.3f" % (
        _r, (getattr(drv, "mtp_acc", 0) / _r) if _r else 0.0, _agree), flush=True)
    print("[parity] IDS=%s" % out, flush=True)
    print("[parity] TEXT=%s" % tok.decode(torch.tensor([out]))[0], flush=True)
    pg.close()
    print("[parity] CLOSED", flush=True)
    # Hard exit after results: skips interpreter-shutdown NCCL/CUDA static
    # destructors that std::terminate ("terminate called without an active
    # exception") once peers have exited. Results are already printed; the
    # server keeps its pg alive and never hits this path.
    os._exit(0)


if __name__ == "__main__":
    main()