"""Muse BUG #4 variable isolation: max_batch vs drafter-loaded vs forward path.
One config per process (fresh subprocess). Env: MB=1|4, DRAFT=0|1, MODE=state|forward,
PROMPT=full|min|padN. Target prefill + 16 greedy decode; prints first token + text.
"""
import os
os.environ.setdefault("EXL2_KV_POOL", "1")
os.environ.setdefault("EXL2_KV_K", "int8")
os.environ.setdefault("EXL2_KV_V", "int8")
os.environ.setdefault("EXL2_KV_SWA", "fp16")
os.environ.setdefault("EXL2_HEAD_WEIGHTS", "int8")
import torch

MD = os.environ.get("DFLASH_MODEL_DIR", "models/Muse-Glimmer-1.5-30B-EXL25")
DRAFT_DIR = os.environ.get("DFLASH_DRAFT_DIR", "weights/Muse-Glimmer-1.5-30B-assistant")
MB = int(os.environ.get("MB", "4"))
USE_DRAFT = os.environ.get("DRAFT", "1") == "1"
MODE = os.environ.get("MODE", "state")
MAXSEQ = 4096
SPLIT = [20.0, 22.0, 22.0, 22.0]
BOS = 200000


def enc_ids(tok, s):
    e = tok.encode(s, encode_special_tokens=True)
    if hasattr(e, "tolist"):
        e = e.view(-1).tolist()
    return [BOS] + list(e)


def main():
    from exllamav2 import ExLlamaV2Config, ExLlamaV2Tokenizer
    from exllamav2.tp_mp import TPProcessGroup
    c = ExLlamaV2Config()
    c.model_dir = MD
    c.prepare()
    c.arch_compat_overrides()
    c.max_seq_len = MAXSEQ
    tok = ExLlamaV2Tokenizer(c)
    pg = TPProcessGroup(MD, SPLIT, MAXSEQ, MAXSEQ, "ExLlamaV2Cache_SWA", max_batch=MB)
    pg.start()
    emb = pg.model.modules[0]
    def _emb_tag():
        w = emb.embedding.weight
        return "shape=%s dev=%s shard=%s dtype=%s" % (
            tuple(w.shape), w.device, getattr(emb, "_tp_vocab_shard", None), w.dtype)
    print("[mb] EMBED before drafter: %s" % _emb_tag(), flush=True)
    if USE_DRAFT:
        from exllamav2.dflash_drafter import DFlashDrafter
        d = DFlashDrafter(pg, DRAFT_DIR, device=0, num_draft_tokens=7)
        pg.enable_mtp(d, d.num_draft_tokens)
        print("[mb] EMBED after drafter: %s" % _emb_tag(), flush=True)
    print("[mb] MB=%d DRAFT=%d MODE=%s pool=%s k=%s swa=%s"
          % (MB, USE_DRAFT, MODE, os.environ.get("EXL2_KV_POOL"),
             os.environ.get("EXL2_KV_K"), os.environ.get("EXL2_KV_SWA")), flush=True)

    p = os.environ.get("PROMPT", "full")
    if p == "full":
        ids = enc_ids(tok, open("/tmp/muse_full_prompt.txt").read())
    elif p == "min":
        ids = enc_ids(tok, "<|start|>user<|message|>Hello, how are you today?<|eot|><|start|>assistant")
    else:
        n_t = int(p[3:])
        base = enc_ids(tok, "<|start|>user<|message|>Hi<|eot|><|start|>assistant")
        k = max(0, n_t - len(base))
        ids = base
        for _ in range(8):
            ids = enc_ids(tok, "<|start|>user<|message|>Hi" + " hello" * k + "<|eot|><|start|>assistant")
            if len(ids) == n_t:
                break
            k += n_t - len(ids)
            k = max(0, k)
    n = len(ids)
    t = torch.tensor([ids], dtype=torch.long)
    pg.mtp_reset_cache()
    if MODE == "state":
        pg.prefill_staging_begin(0, pg.cache.seq_lens[0] + n)
        r = pg.forward_state_row(0, t, last_id_only=True, return_row_aux=USE_DRAFT)
        logits, state = r[0], r[1]
        aux = r[2] if len(r) > 2 else None
        pg.prefill_staging_end(0)
    else:
        logits = pg.forward(t, 0, n, 1, True)
    first = int(torch.argmax(logits[0, -1].float()))
    out = [first]
    nxt, past = first, n
    for _ in range(16):
        cur = torch.tensor([[nxt]], dtype=torch.long)
        if MODE == "state":
            lg = pg.forward_batch(cur, [past], [0], last_id_only=True)
        else:
            lg = pg.forward(cur, past, 1, 1, True)
        nxt = int(torch.argmax(lg[0, -1].float()))
        out.append(nxt)
        past += 1
    txt = tok.decode(torch.tensor([out]), decode_special_tokens=True)[0]
    print("[mb] n=%d FIRST=%d TEXT: %r" % (n, first, txt), flush=True)
    pg.close()
    print("[mb] CLOSED", flush=True)


if __name__ == "__main__":
    main()
