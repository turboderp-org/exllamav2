"""
NemoChonk fused MoE decode parity + CUDA-graph replay test.

Validates ext_c.make_q_nemo_moe / q_nemo_moe_forward_ (fixed expert loop with
routing-weight early-exit, clamped-relu² activation, rank-local shard widths)
against the eager torch.where reference loop using the SAME EXL2.5 quantized
handles (6-bit, gs64, had128, AWQ — the rig's NemoChonk-6U format).

Part 1: eager parity at rows 1/2/3/4.
Part 2: capture the fused forward in a CUDA graph, replay with NEW inputs,
        compare against the eager reference recomputed for those inputs.

Usage: venv/bin/python exllamav2-Fork/mtp/nemo_moe_fused_test.py
"""

import sys, os
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from exllamav2.ext import exllamav2_ext as ext_c, none_tensor
from exl25_gemm_test import quantize_tensor, load_handle, rel_l2, make_weights, make_cal, DEV

LATENT = 768
INTER = 1024
E = 16
TOPK = 10
CLAMP = 16.0
ROUTES = 3.16
MAX_DQ = 16 * 1024 * 1024


def clamped_relu2(x, scale):
    c = (scale * torch.tanh(x.float() / scale)).to(x.dtype)
    return F.relu(c).square()


def gemm(x, handle, n):
    out = torch.empty(x.shape[0], n, dtype=torch.half, device=DEV)
    ext_c.gemm_half_q_half(x.half(), handle, out, True)
    return out


def route(x, g):
    sel = torch.stack([torch.randperm(E, generator=g, device=DEV)[:TOPK] for _ in range(x.shape[0])])
    rw = torch.rand(x.shape[0], TOPK, generator=g, device=DEV) + 0.1
    rw = rw / rw.sum(-1, keepdim=True) * ROUTES
    return sel, rw.half()


def eager_ref(x, sel, rw, h1, h2):
    partial = torch.zeros(x.shape[0], LATENT, dtype=torch.half, device=DEV)
    mask = F.one_hot(sel, num_classes=E).permute(2, 1, 0)
    for e in range(E):
        idx, top_x = torch.where(mask[e])
        if top_x.shape[0] == 0:
            continue
        h = clamped_relu2(gemm(x[top_x], h1[e], INTER), CLAMP)
        d = gemm(h, h2[e], LATENT)
        partial.index_add_(0, top_x, (d * rw[top_x, idx, None]).to(partial.dtype))
    return partial


def main():
    g = torch.Generator(device=DEV).manual_seed(1234)
    h1, h2 = [], []
    keep = []  # KEEP REFERENCES: QMatrix holds raw pointers to the q_tensors +
    # temp_dq; dropping them lets the allocator reuse live weight memory (the
    # exl25_moe_test dangling-pointer trap).
    for e in range(E):
        w1 = make_weights(LATENT, INTER, seed=e)
        w2 = make_weights(INTER, LATENT, seed=100 + e)
        cal1 = make_cal(LATENT, rows=64, seed=e)
        cal2 = make_cal(INTER, rows=64, seed=100 + e)
        p1 = quantize_tensor(w1, cal1, 6, gs=64, had=128, awq=True)
        p2 = quantize_tensor(w2, cal2, 6, gs=64, had=128, awq=True)
        a, wa, dqa = load_handle(p1, LATENT, INTER)
        b, wb, dqb = load_handle(p2, INTER, LATENT)
        keep += [wa, wb, dqa, dqb]
        h1.append(a)
        h2.append(b)
    print(f"handles built: E={E} latent={LATENT} inter={INTER} (6bit gs64 had128 awq)")

    temp_a = torch.zeros(4, INTER, dtype=torch.half, device=DEV)
    temp_dq = torch.empty(2 * min(LATENT * INTER, MAX_DQ), dtype=torch.half, device=DEV)
    handle = ext_c.make_q_nemo_moe(h1, h2, temp_a, temp_dq, E, 4, LATENT, CLAMP)

    fails = 0
    for rows in (1, 2, 3, 4):
        x = (torch.randn(rows, LATENT, generator=g, device=DEV) * 0.5).half()
        sel, rw = route(x, g)
        ref = eager_ref(x, sel, rw, h1, h2)
        rwbuf = torch.zeros(rows, E, dtype=torch.half, device=DEV)
        rwbuf.scatter_(1, sel, rw)
        out = torch.zeros(rows, LATENT, dtype=torch.half, device=DEV)
        ext_c.q_nemo_moe_forward_(handle, x, rwbuf, out)
        torch.cuda.synchronize()
        r = rel_l2(out, ref)
        md = (out.float() - ref.float()).abs().max().item()
        ok = r < 5e-3
        print(f"rows={rows}: rel_l2={r:.6f} max_abs={md:.5f} {'PASS' if ok else 'FAIL'}")
        if not ok:
            fails += 1

    # Part 2: CUDA-graph capture + replay with new inputs
    rows = 2
    sx = torch.zeros(rows, LATENT, dtype=torch.half, device=DEV)
    srw = torch.zeros(rows, E, dtype=torch.half, device=DEV)
    sout = torch.zeros(rows, LATENT, dtype=torch.half, device=DEV)
    x = (torch.randn(rows, LATENT, generator=g, device=DEV) * 0.5).half()
    sel, rw = route(x, g)
    sx.copy_(x)
    srw.scatter_(1, sel, rw)
    # warmup on a side stream (allocator/cuBLAS init before capture)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            sout.zero_()
            ext_c.q_nemo_moe_forward_(handle, sx, srw, sout)
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        sout.zero_()
        ext_c.q_nemo_moe_forward_(handle, sx, srw, sout)
    for it in range(3):
        x = (torch.randn(rows, LATENT, generator=g, device=DEV) * 0.5).half()
        sel, rw = route(x, g)
        ref = eager_ref(x, sel, rw, h1, h2)
        sx.copy_(x)
        srw.zero_()
        srw.scatter_(1, sel, rw)
        graph.replay()
        torch.cuda.synchronize()
        r = rel_l2(sout, ref)
        ok = r < 5e-3
        print(f"graph replay {it}: rel_l2={r:.6f} {'PASS' if ok else 'FAIL'}")
        if not ok:
            fails += 1

    ext_c.free_q_nemo_moe(handle)
    print("ALL PASS" if fails == 0 else f"{fails} FAILURES")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
