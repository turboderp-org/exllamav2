"""Minimal Muse MP generation repro for the replicated-attention paged/int8 crash.
Matches the server KV config (unified paged pool + int8 full / fp16 SWA). NO parity
comparison -- drives the target TP forward (prefill + decode) to reproduce/verify.

Usage (from ~/exl2work):
  DFLASH_MODEL_DIR=models/Muse-Glimmer-1.5-30B-EXL25-6U-HB16 \
  python exllamav2-Fork/mtp/muse_gen_repro.py [mtp]
"""
import os
import sys

# Match the live server KV config (tabby config -> env mapping).
os.environ.setdefault("EXL2_KV_POOL", "1")
os.environ.setdefault("EXL2_KV_K", "int8")
os.environ.setdefault("EXL2_KV_V", "int8")
os.environ.setdefault("EXL2_KV_SWA", "fp16")

import torch

MD = os.environ.get("DFLASH_MODEL_DIR", "models/Muse-Glimmer-1.5-30B-EXL25-6U-HB16")
DRAFT = os.environ.get("DFLASH_DRAFT_DIR", "weights/Muse-Glimmer-1.5-30B-assistant")
MAXSEQ = 4096
SPLIT = [20.0, 22.0, 22.0, 22.0]
USE_MTP = len(sys.argv) > 1 and sys.argv[1] == "mtp"


def main():
    from exllamav2 import ExLlamaV2Config, ExLlamaV2Tokenizer
    from exllamav2.tp_mp import TPProcessGroup
    c = ExLlamaV2Config()
    c.model_dir = MD
    c.prepare()
    c.arch_compat_overrides()
    c.max_seq_len = MAXSEQ
    tok = ExLlamaV2Tokenizer(c)
    pg = TPProcessGroup(MD, SPLIT, MAXSEQ, MAXSEQ, "ExLlamaV2Cache_SWA")
    pg.start()
    print("[repro] loaded pool=%s k=%s v=%s swa=%s"
          % (os.environ.get("EXL2_KV_POOL"), os.environ.get("EXL2_KV_K"),
             os.environ.get("EXL2_KV_V"), os.environ.get("EXL2_KV_SWA")), flush=True)
    enc = tok.encode("Hello, how are you today?")
    if hasattr(enc, "tolist"):
        enc = enc.view(-1).tolist()
    ids = torch.tensor([[200000] + list(enc)], dtype=torch.long)  # BOS + prompt
    n = ids.shape[-1]

    if USE_MTP:
        from exllamav2.dflash_drafter import DFlashDrafter
        from exllamav2.mtp_mp import MTPMPDriver
        drafter = DFlashDrafter(pg, DRAFT, device=0, num_draft_tokens=7)
        pg.enable_mtp(drafter, drafter.num_draft_tokens)
        logits, state, aux = pg.forward_state(ids, last_id_only=True, cpu_logits=True,
                                              return_row_aux=True)
        print("[repro] n=%d aux.shape=%s cache.cur=%d drafter.ctx_len=%d"
              % (n, tuple(aux.shape) if aux is not None else None,
                 pg.cache.current_seq_len, drafter.ctx_len), flush=True)
        drv = MTPMPDriver(pg, drafter, window=drafter.num_draft_tokens)
        drv.begin(ids, logits, state, aux=aux, aux_p0=0)
        print("[repro] after begin: cache.cur=%d drafter.ctx_len=%d expected_pos=%d"
              % (pg.cache.current_seq_len, drafter.ctx_len, drv.expected_pos), flush=True)
        out = [drv.step() for _ in range(64)]
        st = drv.stats()
        print("[repro] MTP stats: rounds=%s acc/round=%s emit/round=%s"
              % (st.get("rounds"), st.get("acc_per_round"),
                 st.get("emitted_per_round")), flush=True)
        print("[repro] MTP OK:", tok.decode(torch.tensor([out]))[0], flush=True)
    else:
        logits = pg.forward(ids, 0, n, 1, True)
        nxt = int(torch.argmax(logits[0, -1].float()))
        print("[repro] prefill OK, first token", nxt, flush=True)
        past = n
        out = [nxt]
        for _ in range(8):
            cur = torch.tensor([[nxt]], dtype=torch.long)
            lg = pg.forward(cur, past, 1, 1, True)
            nxt = int(torch.argmax(lg[0, -1].float()))
            out.append(nxt)
            past += 1
        print("[repro] decode OK:", tok.decode(torch.tensor([out]))[0], flush=True)
    pg.close()
    print("[repro] CLOSED", flush=True)


if __name__ == "__main__":
    main()