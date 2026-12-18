"""P1 go/no-go localizer: FlashInfer paged attention with SCATTERED physical page
ids (the unified KV pool's core contract), eager AND CUDA-graph captured.

The production row path builds page indices as contiguous runs row*npages+[0,pv).
The pool maps logical page j of slot b to an ARBITRARY physical page. FI's wrapper
contract allows this (indices are data), but it is unexercised in this codebase —
this localizer proves it before the cache rewrite depends on it:

  1. eager decode/prefill/rows: paged-scattered == row-linear, bitwise
  2. graph capture of the paged run(); replay parity with eager
  3. kv GROWTH across replays (re-plan outside the graph, new logical pages)
  4. physical RESHUFFLE across replays (contents moved within the SAME arena
     tensor — stable base address, mutated page-table content)
  5. subset batch (row_map=[1]) with per-slot tables
  6. EXL2_FI_GUARD=1 compatibility (pages_bound = arena pages)

Run on the rig (GPU + flashinfer):
  cd ~/exl2work/exllamav2-Fork && ../venv/bin/python mtp/paged_kv_test.py
Fresh subprocess per run (fork bench rule). No model load.
"""

import os
import sys

os.environ.setdefault("EXL2_FI_GUARD", "1")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from exllamav2.tensor_p import TPContext

PAGE = 128
DEV = 0
_pass = _fail = 0


def check(name, cond, detail=""):
    global _pass, _fail
    print(f"{'PASS' if cond else 'FAIL'}  {name}" + (f"  [{detail}]" if detail else ""))
    if cond:
        _pass += 1
    else:
        _fail += 1


def same(a, b, name):
    if torch.equal(a, b):
        check(name, True)
    else:
        d = (a.float() - b.float()).abs().max().item()
        check(name, False, f"max abs diff {d:.6g}")


def same_or_placement_equivalent(a, b, b_sw, name):
    """Bitwise parity, OR within the row path's OWN physical-placement variance.

    The hd512 fa2 decode kernel rounds at the 1-ULP level depending on physical
    page placement even in pure row-linear mode (row_map permutation — which
    production subset batches use constantly). Probe evidence (paged_kv_probe.py):
    row-swap and paged-scatter produce the IDENTICAL 1-ULP signature at hd512
    kv=[300,700]; paged-vs-paged across different scatterings is bitwise 0.
    So the gate is: paged diff must not exceed the row path's own row-swap diff.
    """
    if torch.equal(a, b):
        check(name, True, "bitwise")
        return
    d = (a.float() - b.float()).abs().max().item()
    dsw = (b_sw.float() - b.float()).abs().max().item()
    check(name, d <= dsw, f"paged diff {d:.6g} <= row-placement variance {dsw:.6g}")


def make_ctx():
    ctx = TPContext.__new__(TPContext)
    ctx.fi_decode = {}
    ctx.fi_prefill = {}
    ctx.fi_decode_rows = {}
    ctx.streams_dev = {DEV: torch.cuda.Stream(device=DEV)}
    ctx.rank = 0
    ctx.device = DEV
    ctx.max_batch = 8
    return ctx


def rand(*shape_and_gen):
    gen = shape_and_gen[-1]
    return torch.randn(*shape_and_gen[:-1], device=DEV, dtype=torch.half, generator=gen)


class Geometry:
    def __init__(self, nq, nkv, hd, B, depth, tag):
        self.nq, self.nkv, self.hd, self.B, self.depth = nq, nkv, hd, B, depth
        self.tag = tag
        self.npages_row = depth // PAGE
        self.arena_pages = B * self.npages_row
        self.scale = hd ** -0.5
        gen = torch.Generator(device=DEV).manual_seed(1234)
        self.k_row = rand(B, depth, nkv, hd, gen)
        self.v_row = rand(B, depth, nkv, hd, gen)
        self.q = rand(B, 1, nq, hd, gen)
        self.qv = rand(B, 3, nq, hd, gen)  # verify window q_len=3
        self.perm = torch.randperm(self.arena_pages, device=DEV, generator=gen)
        self.arena_k = torch.zeros(self.arena_pages, PAGE, nkv, hd, device=DEV, dtype=torch.half)
        self.arena_v = torch.zeros_like(self.arena_k)
        self._scatter(self.perm)

    def _scatter(self, perm):
        self.arena_k[perm] = self.k_row.view(-1, PAGE, self.nkv, self.hd)
        self.arena_v[perm] = self.v_row.view(-1, PAGE, self.nkv, self.hd)

    def tables(self, perm=None):
        p = self.perm if perm is None else perm
        return [
            [int(p[b * self.npages_row + j]) for j in range(self.npages_row)]
            for b in range(self.B)
        ]

    def reshuffle(self, gen):
        """Move logical contents to a NEW physical permutation WITHIN the same
        arena tensors (stable base address — the graph contract)."""
        new_perm = torch.randperm(self.arena_pages, device=DEV, generator=gen)
        logical_k = self.arena_k[self.perm].clone()
        logical_v = self.arena_v[self.perm].clone()
        self.arena_k[new_perm] = logical_k
        self.arena_v[new_perm] = logical_v
        self.perm = new_perm

    def grow(self, row, old_len, new_len, gen):
        """Append tokens [old_len, new_len) to one row's logical KV (both layouts)."""
        nk = rand(new_len - old_len, self.nkv, self.hd, gen)
        nv = rand(new_len - old_len, self.nkv, self.hd, gen)
        self.k_row[row, old_len:new_len] = nk
        self.v_row[row, old_len:new_len] = nv
        for i, pos in enumerate(range(old_len, new_len)):
            lp, off = pos // PAGE, pos % PAGE
            phys = int(self.perm[row * self.npages_row + lp])
            self.arena_k[phys, off] = nk[i]
            self.arena_v[phys, off] = nv[i]


def run_geometry(g):
    # Separate contexts: a wrapper entry is one mode for life (graph contract);
    # production never mixes row-linear and paged under the same key.
    ctx_ref = make_ctx()
    ctx = make_ctx()
    B, depth = g.B, g.depth
    kv_lens = [300, 700][:B]
    key = (DEV, g.nq, g.nkv, g.hd, g.scale, -1, B)
    vkey = (DEV, g.nq, g.nkv, g.hd, g.scale, -1, 3, B)

    print(f"\n[{g.tag}: nq={g.nq} nkv={g.nkv} hd={g.hd} B={B} depth={depth}]")

    # ---- eager decode: row-linear reference vs paged scattered
    assert ctx_ref.fi_decode_plan(key, kv_lens, g.k_row)
    ref = ctx_ref.fi_decode_run(key, g.q, g.k_row, g.v_row).clone()
    # row path's own placement variance (swapped physical rows, same logic)
    assert ctx_ref.fi_decode_plan(key, kv_lens[::-1], g.k_row, row_map=[1, 0])
    ref_sw = ctx_ref.fi_decode_run(key, g.q.flip(0), g.k_row, g.v_row).clone().flip(0)
    assert ctx_ref.fi_decode_plan(key, kv_lens, g.k_row)  # restore identity plan
    assert ctx.fi_decode_plan(key, kv_lens, g.arena_k, page_tables=g.tables(),
                              paged_npages=g.arena_pages)
    got = ctx.fi_decode_run(key, g.q, g.arena_k, g.arena_v).clone()
    same_or_placement_equivalent(got, ref, ref_sw, "eager decode: scattered == row-linear")

    # ---- full-page-only decode (isolates partial-page tail handling)
    kv_full = [256, 512][:B]
    assert ctx_ref.fi_decode_plan(key, kv_full, g.k_row)
    reff = ctx_ref.fi_decode_run(key, g.q, g.k_row, g.v_row).clone()
    assert ctx.fi_decode_plan(key, kv_full, g.arena_k, page_tables=g.tables(),
                              paged_npages=g.arena_pages)
    gotf = ctx.fi_decode_run(key, g.q, g.arena_k, g.arena_v).clone()
    same(gotf, reff, "eager decode FULL pages only: scattered == row-linear")

    # ---- eager prefill (verify window q_len=3)
    assert ctx_ref.fi_prefill_plan(vkey, [l + 3 for l in kv_lens], g.k_row)
    refv = ctx_ref.fi_prefill_run(vkey, g.qv, g.k_row, g.v_row).clone()
    assert ctx.fi_prefill_plan(vkey, [l + 3 for l in kv_lens], g.arena_k,
                               page_tables=g.tables(), paged_npages=g.arena_pages)
    gotv = ctx.fi_prefill_run(vkey, g.qv, g.arena_k, g.arena_v).clone()
    same(gotv, refv, "eager prefill q_len=3: scattered == row-linear (bitwise)")

    # ---- eager rows (SWA verify pattern: B*q_len requests)
    q_len = 3
    flat_lens, flat_rows, flat_tables = [], [], []
    for b in range(B):
        for i in range(q_len):
            flat_lens.append(min(kv_lens[b] + i + 1, depth))
            flat_rows.append(b)
            flat_tables.append(g.tables()[b])
    rkey = (DEV, g.nq, g.nkv, g.hd, g.scale, -1, q_len, B)
    assert ctx_ref.fi_decode_rows_plan(rkey, flat_lens, flat_rows, g.k_row)
    refr = ctx_ref.fi_decode_rows_run(rkey, g.qv, g.k_row, g.v_row).clone()
    assert ctx.fi_decode_rows_plan(rkey, flat_lens, flat_rows, g.arena_k,
                                   page_tables=flat_tables, paged_npages=g.arena_pages)
    gotr = ctx.fi_decode_rows_run(rkey, g.qv, g.arena_k, g.arena_v).clone()
    same(gotr, refr, "eager rows (B*q_len requests): scattered == row-linear")

    # ---- subset batch (row_map=[1]): tables for the active slot only
    if B > 1:
        skey = (DEV, g.nq, g.nkv, g.hd, g.scale, -1, 1)
        assert ctx.fi_decode_plan(skey, [kv_lens[1]], g.arena_k, row_map=[1],
                                  page_tables=[g.tables()[1]], paged_npages=g.arena_pages)
        gs = ctx.fi_decode_run(skey, g.q[1:2], g.arena_k, g.arena_v).clone()
        assert ctx_ref.fi_decode_plan(skey, [kv_lens[1]], g.k_row, row_map=[1])
        rs = ctx_ref.fi_decode_run(skey, g.q[1:2], g.k_row, g.v_row).clone()
        same(gs, rs, "subset batch row_map=[1]: scattered == row-linear")

    # ---- CUDA graph: capture the paged decode run, replay with mutated state
    torch.cuda.synchronize()
    assert ctx.fi_decode_plan(key, kv_lens, g.arena_k, page_tables=g.tables(),
                              paged_npages=g.arena_pages)
    warm = ctx.fi_decode_run(key, g.q, g.arena_k, g.arena_v).clone()  # alloc persistent out
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        gout = ctx.fi_decode_run(key, g.q, g.arena_k, g.arena_v)
    graph.replay()
    torch.cuda.synchronize()
    same(gout.clone(), warm, "graph replay == eager (capture state)")

    # grow kv across replays: new logical pages, re-plan OUTSIDE the graph
    gen = torch.Generator(device=DEV).manual_seed(99)
    g.grow(0, 300, 428, gen)
    g.grow(1, 700, 828, gen)
    kv2 = [428, 828][:B]
    assert ctx.fi_decode_plan(key, kv2, g.arena_k, page_tables=g.tables(),
                              paged_npages=g.arena_pages)
    eager2 = ctx.fi_decode_run(key, g.q, g.arena_k, g.arena_v).clone()
    graph.replay()
    torch.cuda.synchronize()
    same(gout.clone(), eager2, "graph replay after kv GROWTH == eager")

    # physical reshuffle across replays: same arena base address, new mapping
    g.reshuffle(gen)
    assert ctx.fi_decode_plan(key, kv2, g.arena_k, page_tables=g.tables(),
                              paged_npages=g.arena_pages)
    eager3 = ctx.fi_decode_run(key, g.q, g.arena_k, g.arena_v).clone()
    graph.replay()
    torch.cuda.synchronize()
    same(gout.clone(), eager3, "graph replay after physical RESHUFFLE == eager")
    same(eager3, eager2, "reshuffle preserved logical content")

    # graphed prefill too (verify window is the production graph path)
    assert ctx.fi_prefill_plan(vkey, [l + 3 for l in kv2], g.arena_k,
                               page_tables=g.tables(), paged_npages=g.arena_pages)
    warmv = ctx.fi_prefill_run(vkey, g.qv, g.arena_k, g.arena_v).clone()
    vgraph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(vgraph):
        gvout = ctx.fi_prefill_run(vkey, g.qv, g.arena_k, g.arena_v)
    g.reshuffle(gen)
    assert ctx.fi_prefill_plan(vkey, [l + 3 for l in kv2], g.arena_k,
                               page_tables=g.tables(), paged_npages=g.arena_pages)
    eager4 = ctx.fi_prefill_run(vkey, g.qv, g.arena_k, g.arena_v).clone()
    vgraph.replay()
    torch.cuda.synchronize()
    same(gvout.clone(), eager4, "graphed PREFILL replay after reshuffle == eager")


def main():
    torch.cuda.set_device(DEV)
    # Gemma-4 full-attn geometry (hd512, kvh4) + a GQA-4 hd128 geometry.
    run_geometry(Geometry(4, 4, 512, 2, 1024, "gemma-full hd512"))
    run_geometry(Geometry(8, 2, 128, 2, 1024, "gqa4 hd128"))
    print(f"\npaged_kv localizer: {_pass} passed, {_fail} failed")
    sys.exit(1 if _fail else 0)


if __name__ == "__main__":
    main()
