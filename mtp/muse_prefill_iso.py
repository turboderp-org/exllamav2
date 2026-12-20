"""Muse long-prefill garble isolation (BUG #4): length vs content vs KV config.
Target-only (no drafter), one load, cache reset between prompts. Prints the
first greedy token (straight from prefill logits) and a 24-token continuation.

Usage (from ~/exl2work):
  python exllamav2-Fork/mtp/muse_prefill_iso.py            # server KV config
  EXL2_KV_POOL=0 EXL2_KV_K=fp16 EXL2_KV_V=fp16 python ... # fp16 row-cache A/B
  EXL2_KV_LAZY_STAGING=0 python ...                        # staging-off A/B
"""
import os
import sys

os.environ.setdefault("EXL2_KV_POOL", "1")
os.environ.setdefault("EXL2_KV_K", "int8")
os.environ.setdefault("EXL2_KV_V", "int8")
os.environ.setdefault("EXL2_KV_SWA", "fp16")
os.environ.setdefault("EXL2_HEAD_WEIGHTS", "int8")
import torch

MD = os.environ.get("DFLASH_MODEL_DIR", "models/Muse-Glimmer-1.5-30B-EXL25-6U-HB16")
MAXSEQ = 4096
SPLIT = [20.0, 22.0, 22.0, 22.0]
BOS = 200000
FULL_PROMPT_FILE = "/tmp/muse_full_prompt.txt"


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
    """'Hi' + ' hello'*k sized so the total prompt is ~target tokens."""
    base = build(tok, system, "Hi")
    k = max(0, target - len(base))
    for _ in range(8):
        ids = build(tok, system, "Hi" + " hello" * k)
        if len(ids) == target:
            return ids
        k += target - len(ids)
        if k < 0:
            k = 0
    return ids


def run_case(pg, tok, name, ids):
    pg.mtp_reset_cache()
    n = len(ids)
    t = torch.tensor([ids], dtype=torch.long)
    logits = pg.forward(t, 0, n, 1, True)
    nxt = int(torch.argmax(logits[0, -1].float()))
    out = [nxt]
    past = n
    for _ in range(24):
        cur = torch.tensor([[nxt]], dtype=torch.long)
        lg = pg.forward(cur, past, 1, 1, True)
        nxt = int(torch.argmax(lg[0, -1].float()))
        out.append(nxt)
        past += 1
    txt = tok.decode(torch.tensor([out]), decode_special_tokens=True)[0]
    print("[iso] %-10s n=%3d first=%6d TEXT: %r" % (name, n, out[0], txt), flush=True)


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
    print("[iso] loaded pool=%s k=%s v=%s swa=%s staging=%s head=%s"
          % (os.environ.get("EXL2_KV_POOL"), os.environ.get("EXL2_KV_K"),
             os.environ.get("EXL2_KV_V"), os.environ.get("EXL2_KV_SWA"),
             os.environ.get("EXL2_KV_LAZY_STAGING", "1"),
             os.environ.get("EXL2_HEAD_WEIGHTS")), flush=True)

    full = open(FULL_PROMPT_FILE).read()
    sysmsg = full.split("<|start|>system<|message|>", 1)[1].split("<|eot|>", 1)[0]

    cases = []
    cases.append(("min", enc_ids(tok, "<|start|>user<|message|>Hello, how are you today?<|eot|><|start|>assistant")))
    cases.append(("full", enc_ids(tok, full)))
    cases.append(("nosys200", at_length(tok, None, 200)))
    for L in (120, 127, 128, 129, 160, 200):
        cases.append(("sys%d" % L, at_length(tok, sysmsg, L)))
    only = os.environ.get("ISO_ONLY")
    for name, ids in cases:
        if only and name not in only.split(","):
            continue
        run_case(pg, tok, name, ids)
    pg.close()
    print("[iso] CLOSED", flush=True)


if __name__ == "__main__":
    main()
