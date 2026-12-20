"""Per-module residual stats during Muse full prefill (drafter loaded).
Finds the first module whose output goes NaN/inf or anomalous -> the corrupt stage.
Env: DRAFT=1|0, PROMPT=full|min. Prints max_abs / nan / inf per module output.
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
USE_DRAFT = os.environ.get("DRAFT", "1") == "1"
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
    pg = TPProcessGroup(MD, SPLIT, MAXSEQ, MAXSEQ, "ExLlamaV2Cache_SWA", max_batch=1)
    pg.start()
    if USE_DRAFT:
        from exllamav2.dflash_drafter import DFlashDrafter
        d = DFlashDrafter(pg, DRAFT_DIR, device=0, num_draft_tokens=7)
        pg.enable_mtp(d, d.num_draft_tokens)

    stats = {}
    tensors = {}
    def mk(idx, key, orig):
        def wrapped(*a, **kw):
            out = orig(*a, **kw)
            t = out[0] if isinstance(out, tuple) else out
            if torch.is_tensor(t):
                tf = t.detach().float()
                stats[idx] = (key, float(tf.abs().max()), int(torch.isnan(tf).sum()),
                              int(torch.isinf(tf).sum()), tuple(t.shape))
                tensors[idx] = t.detach().to("cpu", torch.float16).clone()
            return out
        return wrapped
    for i, m in enumerate(pg.model.modules):
        m.forward = mk(i, m.key, m.forward)

    p = os.environ.get("PROMPT", "full")
    if p == "full":
        ids = enc_ids(tok, open("/tmp/muse_full_prompt.txt").read())
    else:
        ids = enc_ids(tok, "<|start|>user<|message|>Hello, how are you today?<|eot|><|start|>assistant")
    n = len(ids)
    t = torch.tensor([ids], dtype=torch.long)
    pg.mtp_reset_cache()
    logits = pg.forward(t, 0, n, 1, True)
    first = int(torch.argmax(logits[0, -1].float()))
    print("[dbg] DRAFT=%d n=%d FIRST=%d" % (USE_DRAFT, n, first), flush=True)
    for i in sorted(stats):
        key, mx, nan, inf, shp = stats[i]
        flag = " <<<" if (nan or inf or mx > 1e5) else ""
        print("[dbg] %2d %-40s max=%12.3f nan=%d inf=%d %s%s"
              % (i, key, mx, nan, inf, shp, flag), flush=True)
    torch.save({"stats": stats, "tensors": tensors, "first": first},
               "/tmp/muse_draft%d.pt" % USE_DRAFT)
    print("[dbg] SAVED /tmp/muse_draft%d.pt" % USE_DRAFT, flush=True)
    pg.close()
    print("[dbg] CLOSED", flush=True)


if __name__ == "__main__":
    main()
