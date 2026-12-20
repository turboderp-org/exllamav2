"""Muse BUG #4 bisection: row-view prefill (forward_state_row) + batch decode,
with and without the DFlash driver. One load, several cases, cache reset between.

Prints the FIRST token straight from the prefill logits (before any driver step),
then the decoded continuation. Localizes prefill vs verify/driver vs plain batch.

Usage (from ~/exl2work):
  python exllamav2-Fork/mtp/muse_batch_iso.py                 # all cases
  ISO_CASES=full_driver,full_plain python ...                 # subset
"""
import os

os.environ.setdefault("EXL2_KV_POOL", "1")
os.environ.setdefault("EXL2_KV_K", "int8")
os.environ.setdefault("EXL2_KV_V", "int8")
os.environ.setdefault("EXL2_KV_SWA", "fp16")
os.environ.setdefault("EXL2_MTP_WEIGHTS", "q6")
os.environ.setdefault("EXL2_EAGLE_KV", "int8")
os.environ.setdefault("EXL2_HEAD_WEIGHTS", "int8")
import torch

MD = os.environ.get("DFLASH_MODEL_DIR", "models/Muse-Glimmer-1.5-30B-EXL25")
DRAFT = os.environ.get("DFLASH_DRAFT_DIR", "weights/Muse-Glimmer-1.5-30B-assistant")
MAXSEQ = 4096
SPLIT = [20.0, 22.0, 22.0, 22.0]
BOS = 200000


def enc_ids(tok, s):
    enc = tok.encode(s, encode_special_tokens=True)
    if hasattr(enc, "tolist"):
        enc = enc.view(-1).tolist()
    return [BOS] + list(enc)


def build(tok, system, user):
    s = ""
    if system is not None:
        s += "<|start|>system<|message|>" + system + "<|eot|>"
    s += "<|start|>user<|message|>" + user + "<|eot|><|start|>assistant"
    return enc_ids(tok, s)


def at_length(tok, system, target):
    base = build(tok, system, "Hi")
    k = max(0, target - len(base))
    ids = base
    for _ in range(8):
        ids = build(tok, system, "Hi" + " hello" * k)
        if len(ids) == target:
            return ids
        k += target - len(ids)
        if k < 0:
            k = 0
    return ids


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
    drafter = DFlashDrafter(pg, DRAFT, device=0, num_draft_tokens=int(os.environ.get("W", "7")))
    pg.enable_mtp(drafter, drafter.num_draft_tokens)
    print("[biso] loaded pool=%s k=%s v=%s swa=%s head=%s W=%d"
          % (os.environ.get("EXL2_KV_POOL"), os.environ.get("EXL2_KV_K"),
             os.environ.get("EXL2_KV_V"), os.environ.get("EXL2_KV_SWA"),
             os.environ.get("EXL2_HEAD_WEIGHTS"), drafter.num_draft_tokens), flush=True)

    full = open("/tmp/muse_full_prompt.txt").read()
    sysmsg = full.split("<|start|>system<|message|>", 1)[1].split("<|eot|>", 1)[0]
    prompts = {
        "min": enc_ids(tok, "<|start|>user<|message|>Hello, how are you today?<|eot|><|start|>assistant"),
        "full": enc_ids(tok, full),
        "pad200": at_length(tok, None, 200),
        "sys129": at_length(tok, sysmsg, 129),
        "sys200": at_length(tok, sysmsg, 200),
        "pad120": at_length(tok, None, 120),
        "pad127": at_length(tok, None, 127),
        "pad128": at_length(tok, None, 128),
        "pad129": at_length(tok, None, 129),
        "pad140": at_length(tok, None, 140),
    }

    settings = ExLlamaV2Sampler.Settings()
    settings.temperature = 0.7
    settings.top_p = 0.9
    settings.top_k = 64

    cases = os.environ.get("ISO_CASES", "full_driver,full_plain,min_driver,pad200_driver,sys129_driver").split(",")
    for case in cases:
        pname, mode = case.rsplit("_", 1)
        ids_list = prompts[pname]
        pg.mtp_reset_cache()
        ids = torch.tensor([ids_list], dtype=torch.long)
        n = ids.shape[-1]
        if mode == "scalar":
            logits = pg.forward(ids, 0, n, 1, True)
            state = aux = None
        else:
            pg.prefill_staging_begin(0, pg.cache.seq_lens[0] + n)
            logits, state, aux = pg.forward_state_row(0, ids, last_id_only=True, return_row_aux=True)
            pg.prefill_staging_end(0)
        first = int(torch.argmax(logits[0, -1].float()))
        print("[biso] %s n=%d PREFILL_FIRST=%d (%r)"
              % (case, n, first, tok.decode(torch.tensor([[first]]), decode_special_tokens=True)[0]), flush=True)
        seq_ids = ids.clone()
        out = []
        if mode == "driver":
            drv = MTPMPBatchDriver(pg, drafter, window=drafter.num_draft_tokens, heal=False)
            drv.begin_row(0, ids, logits, state, settings=settings, tokenizer=tok,
                          seq_ids=seq_ids, aux=aux, aux_p0=0)
            for _rnd in range(40):
                bursts = drv.step_batch([0], {0: settings}, tok, {0: seq_ids})
                ts = bursts.get(0, [])
                if not ts:
                    break
                out.extend(ts)
                seq_ids = torch.cat([seq_ids, torch.tensor([ts], dtype=torch.long)], dim=-1)
            print("[biso] %s rounds=%s acc=%s emitted=%d"
                  % (case, getattr(drv, "mtp_rounds", "?"), getattr(drv, "mtp_acc", "?"), len(out)), flush=True)
        else:
            nxt = first
            out.append(nxt)
            past = n
            for _ in range(24):
                cur = torch.tensor([[nxt]], dtype=torch.long)
                if mode == "scalar":
                    lg = pg.forward(cur, past, 1, 1, True)
                else:
                    lg = pg.forward_batch(cur, [past], [0], last_id_only=True)
                nxt = int(torch.argmax(lg[0, -1].float()))
                out.append(nxt)
                past += 1
        txt = tok.decode(torch.tensor([out]), decode_special_tokens=True)[0] if out else ""
        print("[biso] %s TEXT: %r" % (case, txt), flush=True)
    pg.close()
    print("[biso] CLOSED", flush=True)


if __name__ == "__main__":
    main()
