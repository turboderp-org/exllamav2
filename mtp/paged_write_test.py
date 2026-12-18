"""P2 write-kernel gate: paged kv_write / kv_quant_new vs the verified row kernels.

Bitwise parity (identical quantization math, only destination addressing differs):
  1. fp16 kv_write_paged == kv_write (row), scattered physical pages
  2. int8 per-head kv_quant_new_paged == kv_quant_new (stripes + scales)
  3. int8 per-group (group=128) parity
  4. non-page-aligned positions crossing page boundaries, multi-batch row subsets
  5. CUDA-graph capture of the paged write; replay after page-table CONTENT
     mutation (reshuffle) lands bytes at the new mapping

Run on the rig AFTER the extension rebuild:
  cd ~/exl2work/exllamav2-Fork && ../venv/bin/python mtp/paged_write_test.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from exllamav2.ext import exllamav2_ext as ext_c

DEV = 0
PAGE = 128
_pass = _fail = 0


def check(name, cond, detail=""):
    global _pass, _fail
    print(f"{'PASS' if cond else 'FAIL'}  {name}" + (f"  [{detail}]" if detail else ""))
    if cond:
        _pass += 1
    else:
        _fail += 1


def rand(*shape_and_gen):
    gen = shape_and_gen[-1]
    return torch.randn(*shape_and_gen[:-1], device=DEV, dtype=torch.half, generator=gen)


def gather_pages(arena, table, start, n, kvh, hd):
    """Reference gather: arena pages -> contiguous (n, kvh, hd)."""
    out = torch.empty(n, kvh, hd, dtype=arena.dtype, device=DEV)
    done = 0
    while done < n:
        lp = (start + done) // PAGE
        off = (start + done) % PAGE
        take = min(PAGE - off, n - done)
        out[done:done + take] = arena[table[lp], off:off + take]
        done += take
    return out


def main():
    torch.cuda.set_device(DEV)
    gen = torch.Generator(device=DEV).manual_seed(11)
    B, Q = 2, 300           # non-page-aligned chunk crossing pages
    KVH, HD = 4, 512
    NPAGES_ROW = 8          # 1024 logical tokens per slot
    ARENA_PAGES = B * NPAGES_ROW
    MAXSEQ = NPAGES_ROW * PAGE

    perm = torch.randperm(ARENA_PAGES, device=DEV, generator=gen)
    pt = torch.tensor([[int(perm[b * NPAGES_ROW + j]) for j in range(NPAGES_ROW)]
                       for b in range(B)], dtype=torch.int32, device=DEV)
    pos = torch.tensor([100, 700], dtype=torch.int32, device=DEV)  # cross-page starts

    k = rand(B, Q, KVH, HD, gen)
    v = rand(B, Q, KVH, HD, gen)

    print("\n[fp16 paged write parity]")
    ck_row = torch.zeros(B, MAXSEQ, KVH, HD, device=DEV, dtype=torch.half)
    cv_row = torch.zeros_like(ck_row)
    ext_c.kv_write(k, v, ck_row, cv_row, pos, B, Q, KVH, HD, torch.Tensor())
    ck_pg = torch.zeros(ARENA_PAGES, PAGE, KVH, HD, device=DEV, dtype=torch.half)
    cv_pg = torch.zeros_like(ck_pg)
    ext_c.kv_write_paged(k, v, ck_pg, cv_pg, pos, pt, NPAGES_ROW, PAGE,
                         B, Q, KVH, HD, MAXSEQ)
    okk = okv = True
    for b in range(B):
        p = int(pos[b])
        gk = gather_pages(ck_pg, pt[b].tolist(), p, Q, KVH, HD)
        gv = gather_pages(cv_pg, pt[b].tolist(), p, Q, KVH, HD)
        okk &= torch.equal(gk, k[b])
        okv &= torch.equal(gv, v[b])
        # untouched logical ranges stay zero
        okk &= bool((ck_row[b, :p] == 0).all()) and bool((ck_row[b, p + Q:] == 0).all())
    check("fp16 paged K bitwise == row kernel + sources", okk)
    check("fp16 paged V bitwise == row kernel + sources", okv)

    print("\n[int8 per-head paged quant parity]")
    for group in (0, 128):
        tag = "per-head" if group == 0 else f"group={group}"
        ng = HD // group if group else 1
        kq_r = torch.zeros(B, MAXSEQ, KVH, HD, device=DEV, dtype=torch.int8)
        vq_r = torch.zeros_like(kq_r)
        ks_r = torch.zeros(B, MAXSEQ, KVH, ng, device=DEV, dtype=torch.half)
        vs_r = torch.zeros_like(ks_r)
        ext_c.kv_quant_new(k, v, kq_r, vq_r, ks_r, vs_r, pos, B, Q, KVH, HD,
                           torch.Tensor(), group)
        kq_p = torch.zeros(ARENA_PAGES, PAGE, KVH, HD, device=DEV, dtype=torch.int8)
        vq_p = torch.zeros_like(kq_p)
        ks_p = torch.zeros(ARENA_PAGES, PAGE, KVH, ng, device=DEV, dtype=torch.half)
        vs_p = torch.zeros_like(ks_p)
        ext_c.kv_quant_new_paged(k, v, kq_p, vq_p, ks_p, vs_p, pos, pt, NPAGES_ROW,
                                 PAGE, B, Q, KVH, HD, MAXSEQ, group)
        ok = True
        for b in range(B):
            p = int(pos[b])
            ok &= torch.equal(gather_pages(kq_p, pt[b].tolist(), p, Q, KVH, HD), kq_r[b, p:p + Q])
            ok &= torch.equal(gather_pages(vq_p, pt[b].tolist(), p, Q, KVH, HD), vq_r[b, p:p + Q])
            ok &= torch.equal(gather_pages(ks_p, pt[b].tolist(), p, Q, KVH, ng), ks_r[b, p:p + Q])
            ok &= torch.equal(gather_pages(vs_p, pt[b].tolist(), p, Q, KVH, ng), vs_r[b, p:p + Q])
        check(f"int8 {tag}: stripes+scales bitwise == row kernel", ok)

    print("\n[graph replay with page-table mutation]")
    # capture the paged fp16 write; then reshuffle physical pages (content moved),
    # refresh pt content, replay -> bytes must land at the NEW mapping.
    ck_g = torch.zeros(ARENA_PAGES, PAGE, KVH, HD, device=DEV, dtype=torch.half)
    cv_g = torch.zeros_like(ck_g)
    pos_g = pos.clone()
    pt_g = pt.clone()
    ext_c.kv_write_paged(k, v, ck_g, cv_g, pos_g, pt_g, NPAGES_ROW, PAGE,
                         B, Q, KVH, HD, MAXSEQ)  # warmup
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        ext_c.kv_write_paged(k, v, ck_g, cv_g, pos_g, pt_g, NPAGES_ROW, PAGE,
                             B, Q, KVH, HD, MAXSEQ)
    # reshuffle: move logical content to a new physical permutation IN PLACE
    perm2 = torch.randperm(ARENA_PAGES, device=DEV, generator=gen)
    logical_k = ck_g[perm].clone()
    logical_v = cv_g[perm].clone()
    ck_g.zero_(); cv_g.zero_()
    ck_g[perm2] = logical_k
    cv_g[perm2] = logical_v
    pt2 = torch.tensor([[int(perm2[b * NPAGES_ROW + j]) for j in range(NPAGES_ROW)]
                        for b in range(B)], dtype=torch.int32, device=DEV)
    pt_g.copy_(pt2)
    # new source data for the replay
    k2 = rand(B, Q, KVH, HD, gen)
    v2 = rand(B, Q, KVH, HD, gen)
    k.copy_(k2); v.copy_(v2)
    graph.replay()
    torch.cuda.synchronize()
    ok = True
    for b in range(B):
        p = int(pos[b])
        ok &= torch.equal(gather_pages(ck_g, pt2[b].tolist(), p, Q, KVH, HD), k2[b])
        ok &= torch.equal(gather_pages(cv_g, pt2[b].tolist(), p, Q, KVH, HD), v2[b])
    check("graph replay after table reshuffle writes new mapping", ok)

    print(f"\npaged_write: {_pass} passed, {_fail} failed")
    sys.exit(1 if _fail else 0)


if __name__ == "__main__":
    main()
