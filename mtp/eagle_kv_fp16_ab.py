"""Controlled fp16-vs-int8 EAGLE own-KV A/B at IDENTICAL temp/prompt (fresh + continuation).
Settles whether fp16 own-KV is genuinely worse than int8 (a real bug) or identical (the
general temp/continuation acceptance issue). Greedy AND temp-0.6 rounds. Fresh subprocess
per KV mode (process-group re-init crashes). Usage: python mtp/eagle_kv_fp16_ab.py KV
  KV in {fp16,int8,q6}. Prints fresh + continuation acc/round, draft_agree, tok/s.
"""
import os, sys, time, torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
KV = sys.argv[1] if len(sys.argv) > 1 else "fp16"
MODEL = "/home/westfox35/exl2work/models/Mistral-Medium-3.5-128B-BF16-Text-Only-EXL25-4U-HAD-AWQ-HB16"
EAGLE = "/home/westfox35/exl2work/models/Mistral-Medium-3.5-128B-EAGLE"
TEXT = "/home/westfox35/exl2work/behemoth_sample.txt"
T = 512; DEPTH = 4096; ROUNDS = 30
os.environ["EXL2_MTP_WEIGHTS"] = "int4"
os.environ["EXL2_KV_INT8"] = "1"; os.environ["EXL2_KV_INT8_GROUP"] = "32"
os.environ["EXL2_MTP_TP"] = "1"; os.environ["EXL2_EAGLE_TP"] = "1"
os.environ["EXL2_EAGLE_KV"] = KV
os.environ["EXL2_MTP_DRAFT_GRAPH"] = "0"
from exllamav2.tp_mp import TPProcessGroup
from exllamav2 import ExLlamaV2Config, ExLlamaV2Tokenizer, ExLlamaV2Sampler
from exllamav2.eagle_drafter import EagleMistralDrafter
from exllamav2.mtp_builtin_mp import BuiltinMTPMPAdapter
from exllamav2.mtp_mp import MTPMPBatchDriver
cfg = ExLlamaV2Config(MODEL); cfg.max_seq_len = DEPTH
tok = ExLlamaV2Tokenizer(cfg)
text = open(TEXT).read()
enc = tok.encode(text).tolist()
if isinstance(enc[0], list): enc = enc[0]
ids = torch.tensor(enc[:T], dtype=torch.long).unsqueeze(0)
pg = TPProcessGroup(MODEL, [17.0, 22.0, 22.0, 22.0], max_seq_len=DEPTH, cache_tokens=DEPTH,
                    cache_base_name="ExLlamaV2Cache", max_batch=1, max_input_len=T + 8)
pg.start()
drafter = EagleMistralDrafter(pg.model, EAGLE, device=0, num_draft_tokens=3, max_seq_len=DEPTH, max_batch=1)
adapter = BuiltinMTPMPAdapter(drafter, pg)
pg.enable_mtp(adapter, num_draft_tokens=3)
driver = MTPMPBatchDriver(pg, adapter, window=3, heal=False)


def prefill():
    pg.mtp_reset_cache(); drafter.reset_row(0); pg.mtp_set_seq_len_row(0, 0)
    lg, rs = pg.forward_row_states(0, ids)
    driver.begin_row(0, ids, lg, rs[:, -1:, :], tokenizer=tok, full_states=rs)


def run(label, settings):
    prefill()
    driver.mtp_acc = 0; driver.mtp_rounds = 0
    driver.draft_agree_sum = 0; driver.draft_agree_n = 0
    emitted = []; t0 = time.perf_counter()
    for i in range(ROUNDS):
        driver._round([0], {0: settings}, tok, {0: ids}, {0: None})
        emitted.extend(driver.rows[0]["pending"])
    dt = time.perf_counter() - t0
    acc = driver.mtp_acc / max(1, driver.mtp_rounds * 3)
    agree = driver.draft_agree_sum / max(1, driver.draft_agree_n)
    print(f"[kv-ab] KV={KV} {label}: acc/round={acc:.3f} agree={agree:.3f} "
          f"tok/s={len(emitted)/max(1e-9,dt):.1f}", flush=True)


with torch.inference_mode():
    g = ExLlamaV2Sampler.Settings.greedy()
    run("fresh-greedy", g)
    s06 = ExLlamaV2Sampler.Settings(); s06.temperature = 0.6; s06.top_p = 0.9; s06.top_k = 64
    run("fresh-t0.6", s06)
pg.close()