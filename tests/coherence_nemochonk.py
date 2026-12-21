"""
Real-checkpoint coherence test for the compiled NemoChonk quant. Loads the model
across GPUs (autosplit, single-process plain forward) and greedy-generates a few
tokens from a prompt. Coherent text == the backbone + quant are wired correctly.

  venv/bin/python tests/coherence_nemochonk.py <compiled_model_dir> [prompt]
"""
import os
import sys
import torch
from exllamav2.config import ExLlamaV2Config
from exllamav2.model import ExLlamaV2
from exllamav2.cache import ExLlamaV2Cache_Nemo
from mistral_common.tokens.tokenizers.tekken import Tekkenizer

model_dir = sys.argv[1]
prompt = sys.argv[2] if len(sys.argv) > 2 else "The capital of France is"

cfg = ExLlamaV2Config()
cfg.model_dir = model_dir
cfg.max_seq_len = 128
cfg.max_input_len = 64
cfg.max_batch_size = 1
cfg.prepare()

model = ExLlamaV2(cfg)
cache = ExLlamaV2Cache_Nemo(model, batch_size=1, max_seq_len=128, lazy=True)
model.load_autosplit(cache)
# Native Mistral tekken tokenizer (byte-exact); the HF tokenizer.json conversion
# has BPE merge gaps on whitespace/contractions, so use mistral-common here.
tok = Tekkenizer.from_file(os.path.join(model_dir, "tekken.json"))

enc = tok.encode(prompt, bos=True, eos=False)
ids = torch.tensor([enc], dtype=torch.long).to("cpu")

# Prefill
logits, _ = model.forward(ids, cache=cache, return_last_state=True)
next_tok = logits[0, -1].argmax().item()
out = [next_tok]
cache.current_seq_len = ids.shape[1]

# Decode
for _ in range(40):
    inp = torch.tensor([[next_tok]], dtype=torch.long)
    logits, _ = model.forward(inp, cache=cache, return_last_state=True)
    next_tok = logits[0, -1].argmax().item()
    out.append(next_tok)
    cache.current_seq_len += 1
    if next_tok == cfg.eos_token_id:
        break

text = tok.decode(out)
print("PROMPT:", prompt)
print("GENERATED:", text)
print("COHERENCE TEST DONE")
