"""Regression: paged-cache persistent buffers must be NORMAL tensors so the
scheduler thread can refresh page tables / zero dirty pages OUTSIDE InferenceMode.
Reproduces the live crash (cache created under the loader's inference_mode, then
mtp_reset_row -> unbind_slot -> _sync_device_tables -> dev_buf.zero_() RuntimeError).
Run: ../venv/bin/python mtp/pool_inference_test.py
"""
import os, sys, types
os.environ["EXL2_KV"] = "int8"
os.environ["EXL2_KV_SWA"] = "fp16"
os.environ.pop("EXL2_KV_INT8", None)
sys.path.insert(0, "/home/westfox35/exl2work/exllamav2-Fork")
import torch
from exllamav2.cache import ExLlamaV2Cache_Paged

fails = []
def check(name, cond):
    print(("PASS  " if cond else "FAIL  ") + name, flush=True)
    if not cond:
        fails.append(name)


def stub_model():
    geo = [(512, 4, 4, True), (256, 16, 16, False)] * 2
    cfg = types.SimpleNamespace(
        max_seq_len=2048, sliding_window=1024, sliding_window_overp=None,
        max_input_len=512, num_hidden_layers=4, head_dim=512,
        num_key_value_heads=4, use_qk_norm=True, attn_logit_softcapping=None,
        arch=types.SimpleNamespace(lm=types.SimpleNamespace(tp_per_layer_geometry=True)),
        get_layer_attn_geometry=lambda i: geo[i])
    return types.SimpleNamespace(config=cfg)


def main():
    # Create UNDER inference_mode, exactly like the tabby load path.
    with torch.inference_mode():
        c = ExLlamaV2Cache_Paged(stub_model(), batch_size=2, max_seq_len=2048,
                                 pool_tokens=4096, idle_lineages=2, fixed_device=0)
    check("pt_full_dev is a normal tensor", not c.pt_full_dev.is_inference())
    check("pt_swa_dev is a normal tensor", not c.pt_swa_dev.is_inference())
    check("arena kv_i8[0] is a normal tensor", not c.kv_i8[0][0].is_inference())

    # Scheduler-thread operations OUTSIDE inference_mode (bind/grow/reset).
    c.set_slot_identity(0, "tenantA", 0, list(range(300)))
    lin = c.bind_lineage(0, ("slot", 0), list(range(300)), 300, "tenantA", 0)
    check("bind_lineage outside InferenceMode", lin is not None)
    c.grow(0, 600)                       # allocates pages, may zero dirty ones in-place
    check("grow outside InferenceMode", c.seq_lens[0] == 600)
    c.swa_shift(0, 128)                  # ring rotation -> _refresh_tables -> _sync_device_tables
    check("swa_shift outside InferenceMode", c.window_begs[0] == 128)
    c.reset_slot(0)                      # unbind -> _sync_device_tables -> dev_buf.zero_()
    check("reset_slot outside InferenceMode (the live crash)", c._slot_lineage[0] is None)
    c.reset()                            # full reset
    check("reset outside InferenceMode", all(s is None for s in c._slot_lineage))

    print("ALL PASS" if not fails else f"{len(fails)} FAILURES: {fails}", flush=True)
    os._exit(1 if fails else 0)


if __name__ == "__main__":
    main()