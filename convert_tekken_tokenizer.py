"""
Convert a Mistral tekken.json tokenizer to HF tokenizers tokenizer.json for the
exllamav2 fork (which loads tokenizer.json via the HF tokenizers library).

Tekken is a byte-level BPE backed by tiktoken (mergeable_ranks) with a regex
pre-tokenizer. We reconstruct the HF BPE vocab + merges from the tiktoken ranks
(GPT-2 bytes_to_unicode mapping), attach the tekken regex pre-tokenizer + ByteLevel,
register the special tokens, and VERIFY exact encode parity against mistral-common.

Usage: python convert_tekken_tokenizer.py <tekken.json> <out_tokenizer.json>
"""
import json
import sys
from functools import lru_cache

from tokenizers import Tokenizer, models, pre_tokenizers, decoders, AddedToken


@lru_cache()
def bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + \
        list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


def b2u(b: bytes) -> str:
    m = bytes_to_unicode()
    return "".join(m[x] for x in b)


def reconstruct_merges(ranks: dict):
    """tiktoken mergeable_ranks (bytes->rank) -> ordered BPE merge pairs (bytes).
    Ascending rank; each multi-byte token splits into the first pair of lower-rank
    sub-tokens (the merge that created it)."""
    merges = []
    for tok, rank in sorted(ranks.items(), key=lambda kv: kv[1]):
        if len(tok) < 2:
            continue
        for i in range(1, len(tok)):
            a, b = tok[:i], tok[i:]
            ra, rb = ranks.get(a), ranks.get(b)
            if ra is not None and rb is not None and ra < rank and rb < rank:
                merges.append((a, b))
                break
    return merges


def main():
    src, out = sys.argv[1], sys.argv[2]
    from mistral_common.tokens.tokenizers.tekken import Tekkenizer
    tk = Tekkenizer.from_file(src)
    enc = tk._model
    ranks = enc._mergeable_ranks
    pattern = enc._pat_str
    if isinstance(pattern, bytes):
        pattern = pattern.decode("utf-8")

    cfg = json.load(open(src))
    specials = cfg["special_tokens"]
    n_special = len(specials)  # 1000; BPE ids are offset by this (specials occupy 0..999)

    # BPE vocab: specials at their rank (0..999) + byte-level BPE tokens at rank+n_special.
    vocab = {st["token_str"]: st["rank"] for st in specials}
    for tok, rank in ranks.items():
        vocab[b2u(tok)] = rank + n_special
    merges_bytes = reconstruct_merges(ranks)
    merges = [[b2u(a), b2u(b)] for a, b in merges_bytes]
    print(f"vocab {len(vocab)} merges {len(merges)} n_special {n_special}", flush=True)

    # Mirror the working Mistral HF tokenizer.json format (ignore_merges=True ==
    # tiktoken rank semantics; Split Isolated regex pre-tokenizer + ByteLevel).
    tj = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": [
            {"id": st["rank"], "content": st["token_str"], "single_word": False,
             "lstrip": False, "rstrip": False, "normalized": False, "special": True}
            for st in specials
        ],
        "normalizer": None,
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {"type": "Split", "pattern": {"Regex": pattern},
                 "behavior": "Isolated", "invert": False},
                {"type": "ByteLevel", "add_prefix_space": False,
                 "trim_offsets": True, "use_regex": False},
            ],
        },
        "post_processor": {
            "type": "ByteLevel", "add_prefix_space": True,
            "trim_offsets": False, "use_regex": True,
        },
        "decoder": {
            "type": "ByteLevel", "add_prefix_space": True,
            "trim_offsets": True, "use_regex": True,
        },
        "model": {
            "type": "BPE", "dropout": None, "unk_token": None,
            "continuing_subword_prefix": None, "end_of_word_suffix": None,
            "fuse_unk": False, "byte_fallback": False, "ignore_merges": True,
            "vocab": vocab, "merges": merges,
        },
    }
    with open(out, "w") as f:
        json.dump(tj, f, ensure_ascii=False)
    print(f"saved {out}", flush=True)

    # ---- verify exact encode parity vs mistral-common ----
    hf = Tokenizer.from_file(out)
    samples = [
        "Hello, world! This is a test of the NemoChonk tokenizer.",
        "The quick brown fox jumps over the lazy dog. 0123456789",
        "def foo(x):\n    return x ** 2 + 3 * x - 7\n",
        "Unicode: café naïve résumé — 日本語 한국어 中文 Ελληνικά العربية",
        "Mixed\twhitespace\nand\r\nline breaks   spaces.",
        "Numbers 1234567890 1,234,567 3.14159 1e-10 0xFF 100% $50",
        "Emoji: 😀🎉🚀❤️ — symbols ©®™±×÷≠≤≥",
        "   leading and trailing   ",
        "a" * 50 + " " + "b" * 50,
        "The capital of France is Paris. [INST] What is 2+2? [/INST]",
        "".join(chr(i) for i in range(32, 127)),
        "contractions don't can't won't it's she'd",
    ]
    bad = 0
    for s in samples:
        ref = tk.encode(s, bos=False, eos=False)
        got = hf.encode(s, add_special_tokens=False).ids
        if ref != got:
            bad += 1
            print(f"MISMATCH on {s[:40]!r}\n  ref {ref[:20]}\n  got {got[:20]}", flush=True)
    print(f"parity: {len(samples) - bad}/{len(samples)} exact", flush=True)
    if bad:
        sys.exit(1)
    print("TOKENIZER PARITY PASS", flush=True)


if __name__ == "__main__":
    main()
