"""GDN conv-rewind bounds regression. Reproduces the server crash (conv width K-1
vs a short hist slice) by driving rewind_state_row with gdn_stage_len drifted LARGER
than the staged hist window, and verifies the fix bounds by the actual buffer.
GPU-light: no model load. Run: ../venv/bin/python mtp/gdn_rewind_test.py
"""
import os, sys, torch
sys.path.insert(0, "/home/westfox35/exl2work/exllamav2-Fork")

fails = []
def check(name, cond):
    print(("PASS  " if cond else "FAIL  ") + name, flush=True)
    if not cond:
        fails.append(name)


def main():
    from exllamav2.gdn import ExLlamaV2GatedDeltaNet
    dev = "cuda:0"
    K = 4            # conv kernel -> conv state width K-1 = 3 (the crash's "3")
    C, T = 8, 3      # channels, staged window tokens
    slots = 2
    # Minimal module instance (rewind only needs these attrs; n=0 avoids the scan).
    m = object.__new__(ExLlamaV2GatedDeltaNet)
    m.layer_idx = 0
    m.conv_kernel = K
    m.kd = m.vd = C
    m.nk = m.nv = 2
    m.dk = m.dv = 4
    m.group = 1

    hist_w = (K - 1) + T          # 6
    hist = torch.arange(1 * C * hist_w, dtype=torch.float32, device=dev).reshape(1, C, hist_w)
    base_ssm = torch.zeros(1, m.nk, m.dk, m.dv, device=dev)
    conv = torch.zeros(slots, C, K - 1, device=dev)
    ssm = torch.zeros(slots, m.nk, m.dk, m.dv, device=dev)

    class Cache:
        pass
    c = Cache()
    qkv = torch.randn(1, T, m.kd + m.kd + m.vd, device=dev)
    gg = torch.rand(1, T, m.nk, device=dev)
    bb = torch.rand(1, T, m.nk, device=dev)
    c.gdn_stage = {0: {"hist": hist, "base_ssm": base_ssm, "row_map": [0],
                       "qkv": qkv, "g": gg, "beta": bb}}
    c.gdn_conv_states = [conv]
    c.gdn_ssm_states = [ssm]
    c.gdn_stage_start = [100]
    c.gdn_backup_pos = {}
    # DRIFT: bookkeeping claims a window one larger than the buffer actually holds.
    c.gdn_stage_len = T + 1

    ss = 100
    # n = 0: valid, copies conv hist[0:3] + base_ssm (no scan).
    conv.zero_()
    m.rewind_state_row(c, ss + 0, 0, [ss])
    check("n=0 rewinds conv from hist[0:K-1]", torch.equal(conv[0], hist[0, :, 0:K - 1]))
    # n = T (= real window): valid boundary, hist[T:T+3] has exactly K-1 elems.
    conv.zero_()
    m.rewind_state_row(c, ss + T, 0, [ss])
    check("n=win boundary rewinds (full slice)", torch.equal(conv[0], hist[0, :, T:T + K - 1]))
    # n = T+1 (= drifted gdn_stage_len): OLD code sliced hist[T+1:T+4] -> 2 elems -> crash.
    conv.zero_()
    try:
        m.rewind_state_row(c, ss + T + 1, 0, [ss])
        check("n=win+1 (drift) skipped without crash", bool((conv[0] == 0).all()))
    except RuntimeError as e:
        check(f"n=win+1 (drift) skipped without crash (got {e})", False)
    # scalar path same bound.
    c.gdn_stage_start = ss
    conv.zero_()
    try:
        m.rewind_state(c, ss + T + 1)
        check("scalar n=win+1 skipped without crash", bool((conv[0] == 0).all()))
    except RuntimeError as e:
        check(f"scalar n=win+1 skipped (got {e})", False)

    print("ALL PASS" if not fails else f"{len(fails)} FAILURES: {fails}", flush=True)
    os._exit(1 if fails else 0)


if __name__ == "__main__":
    main()