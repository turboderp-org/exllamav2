"""P2 attention-kernel gate: paged vs row addressing, bitwise output parity.

Every quantized attention family the fork ships, fed IDENTICAL logical K/V:
  int8_decode / int8_verify (legacy warp), int8_attn_fast (warp + GQA smem),
  int8_attn_fa2 / int8_attn_hmma (tensor-core verify), kvq_attn (generic
  q6/int4/mixed + sliding window). Row mode = reference; paged mode = arena
  pages scattered by a random permutation + device page table. Same arithmetic
  -> outputs must be BITWISE identical (attention reads, no reduction-order
  change: split assignment is by logical key range in both modes).

Run on the rig AFTER the extension rebuild:
  cd ~/exl2work/exllamav2-Fork && ../venv/bin/python mtp/paged_attn_test.py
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


class Case:
    """One geometry + KV layout, in row and paged form."""
    def __init__(self, nq, kvh, hd, B, depth, bits_k, bits_v, group, gen, tag):
        self.tag = tag
        self.nq, self.kvh, self.hd, self.B, self.depth = nq, kvh, hd, B, depth
        self.group = group
        self.npages_row = depth // PAGE
        self.arena_pages = B * self.npages_row
        self.maxseq = depth
        ng = hd // group if group else 1

        def storage(bits):
            # exl2 KV storage widths: fp16=hd half, int8=hd int8,
            # q6=hd*3/4 uint8, int4=hd/2 uint8 (packed stripes).
            if bits == 16:
                return hd, torch.half
            if bits == 8:
                return hd, torch.int8
            if bits == 6:
                return hd * 3 // 4, torch.uint8
            return hd // 2, torch.uint8

        wk, dt_k = storage(bits_k)
        wv, dt_v = storage(bits_v)
        # row storage
        self.kq_r = torch.zeros(B, depth, kvh, wk, dtype=dt_k, device=DEV)
        self.vq_r = torch.zeros(B, depth, kvh, wv, dtype=dt_v, device=DEV)
        self.ks_r = torch.zeros(B, depth, kvh, ng, dtype=torch.half, device=DEV) if bits_k < 16 else None
        self.vs_r = torch.zeros(B, depth, kvh, ng, dtype=torch.half, device=DEV) if bits_v < 16 else None
        k = rand(B, depth, kvh, hd, gen)
        v = rand(B, depth, kvh, hd, gen)
        pos = torch.zeros(B, dtype=torch.int32, device=DEV)
        # NB: this fork's pybind defaults (torch::Tensor()) render as None and are
        # rejected when omitted — every argument must be passed explicitly.
        ext_c.kvq_quant_new(k, v, self.kq_r, self.vq_r,
                            self.ks_r if self.ks_r is not None else torch.Tensor(),
                            self.vs_r if self.vs_r is not None else torch.Tensor(),
                            pos, B, depth, kvh, hd, torch.Tensor(),
                            torch.Tensor(), 0, 0)
        # paged arenas (scatter row content by a random permutation)
        self.perm = torch.randperm(self.arena_pages, device=DEV, generator=gen)
        self.pt = torch.tensor([[int(self.perm[b * self.npages_row + j])
                                 for j in range(self.npages_row)] for b in range(B)],
                               dtype=torch.int32, device=DEV)
        def scatter(t):
            a = torch.zeros((self.arena_pages, PAGE) + t.shape[2:], dtype=t.dtype, device=DEV)
            a[self.perm] = t.reshape(-1, PAGE, *t.shape[2:])
            return a
        self.kq_p = scatter(self.kq_r)
        self.vq_p = scatter(self.vq_r)
        self.ks_p = scatter(self.ks_r) if self.ks_r is not None else None
        self.vs_p = scatter(self.vs_r) if self.vs_r is not None else None
        self.q = rand(B, 4, nq, hd, gen)  # q_len up to 4

    def bufs(self, q_len, splits):
        HR = self.nq * q_len
        po = torch.zeros(self.B, splits, HR, self.hd, dtype=torch.float, device=DEV)
        pl = torch.zeros(self.B, splits, HR, 2, dtype=torch.float, device=DEV)
        o = torch.zeros(self.B, q_len, self.nq, self.hd, dtype=torch.half, device=DEV)
        return o, po, pl

    def kvl(self, q_len, base):
        # frontier AFTER writing q_len rows: base + q_len (per row)
        return torch.tensor([base + q_len] * self.B, dtype=torch.int32, device=DEV)


def run_pair(case, q_len, splits, base, fn, name):
    """fn(mode, o, po, pl, kvl) runs one kernel in row ('r') or paged ('p') mode."""
    kvl = case.kvl(q_len, base)
    o_r, po_r, pl_r = case.bufs(q_len, splits)
    o_p, po_p, pl_p = case.bufs(q_len, splits)
    fn("r", o_r, po_r, pl_r, kvl)
    fn("p", o_p, po_p, pl_p, kvl)
    if torch.equal(o_r, o_p):
        check(name, True)
    else:
        d = (o_r.float() - o_p.float()).abs().max().item()
        check(name, False, f"max abs diff {d:.6g}")


def main():
    torch.cuda.set_device(DEV)
    gen = torch.Generator(device=DEV).manual_seed(23)
    B, depth = 2, 1024
    base = 300  # non-page-aligned frontier

    # Gemma-4 full-layer geometry: hd512 kvh4, per-head int8 (user's config)
    c512 = Case(4, 4, 512, B, depth, 8, 8, 0, gen, "hd512 int8 per-head")
    # SWA geometry: hd256 kvh16
    c256 = Case(16, 16, 256, B, depth, 8, 8, 0, gen, "hd256 int8 per-head")
    # GQA-4 hd128 (fa2 NQ16 at q_len4)
    c128 = Case(8, 2, 128, B, depth, 8, 8, 0, gen, "hd128 int8 GQA4")
    # hmma geometry: hd512 nq16 kvh4 -> NQ16 at q_len4
    chmma = Case(16, 4, 512, B, depth, 8, 8, 0, gen, "hd512 int8 NQ16")
    # generic kvq: per-group int8 g128 + q6/q6 g32 + mixed q6/int8
    cg128 = Case(8, 2, 128, B, depth, 8, 8, 128, gen, "hd128 int8 g128")
    cq6 = Case(8, 2, 128, B, depth, 6, 6, 32, gen, "hd128 q6/q6 g32")
    cmix = Case(8, 2, 128, B, depth, 6, 8, 32, gen, "hd128 q6/int8 mixed")

    def call(case, fn_name, q_len, splits, window=0):
        nt = torch.Tensor()
        scale = case.hd ** -0.5
        q4 = case.q[:, :q_len].contiguous()
        q3 = q4.view(B, case.nq, case.hd) if q_len == 1 else None
        grp = case.group

        def fn(mode, o, po, pl, kvl):
            paged = mode == "p"
            kq = case.kq_p if paged else case.kq_r
            vq = case.vq_p if paged else case.vq_r
            ks = (case.ks_p if paged else case.ks_r)
            vs = (case.vs_p if paged else case.vs_r)
            ks = ks if ks is not None else nt
            vs = vs if vs is not None else nt
            pt = case.pt if paged else nt
            pts = case.npages_row if paged else 0
            ms = case.maxseq if paged else 0
            rm = nt
            f = getattr(ext_c, fn_name)
            if fn_name == "int8_decode":
                f(q3, kq, vq, ks, vs, o.view(B, case.nq, case.hd), po, pl, kvl,
                  B, case.nq, case.kvh, splits, scale, case.hd, rm, grp, pt, pts, ms)
            elif fn_name == "int8_verify":
                f(q4, kq, vq, ks, vs, o, po, pl, kvl,
                  B, q_len, case.nq, case.kvh, splits, scale, case.hd, rm, grp, pt, pts, ms)
            elif fn_name in ("int8_attn_fast", "int8_attn_fa2"):
                f(q4, kq, vq, ks, vs, o, po, pl, kvl,
                  B, q_len, case.nq, case.kvh, splits, scale, case.hd, rm, grp, pt, pts, ms)
            elif fn_name == "int8_attn_hmma":
                f(q4, kq, vq, ks, vs, o, po, pl, kvl,
                  B, q_len, case.nq, case.kvh, splits, scale, case.hd, rm, pt, pts, ms)
            elif fn_name == "kvq_attn":
                f(q4, kq, vq, ks, vs, o, po, pl, kvl,
                  B, q_len, case.nq, case.kvh, splits, scale, case.hd, rm, window, pt, pts, ms)
            else:
                raise ValueError(fn_name)

        run_pair(case, q_len, splits, base, fn,
                 f"{case.tag} {fn_name} q{q_len} s{splits}" + (f" w{window}" if window else ""))

    print("\n[legacy warp kernels]")
    for c in (c512, c256, c128):
        call(c, "int8_decode", 1, 1)
        call(c, "int8_decode", 1, 4)
        call(c, "int8_verify", 4, 1)
        call(c, "int8_verify", 4, 4)

    print("\n[fast warp + GQA smem kernels]")
    for c in (c512, c256, c128):
        call(c, "int8_attn_fast", 1, 1)
        call(c, "int8_attn_fast", 1, 4)
        call(c, "int8_attn_fast", 4, 4)
    # GQA smem decode path: nq/kvh in {2,4,8}, per-head scales
    cgqa = Case(8, 2, 128, B, depth, 8, 8, 0, gen, "hd128 GQA4 smem")
    call(cgqa, "int8_attn_fast", 1, 4)
    cgqa8 = Case(16, 2, 256, B, depth, 8, 8, 0, gen, "hd256 GQA8 smem")
    call(cgqa8, "int8_attn_fast", 1, 4)

    print("\n[tensor-core verify kernels]")
    call(c128, "int8_attn_fa2", 4, 4)     # NQ = 4*4 = 16
    call(chmma, "int8_attn_hmma", 4, 4)   # NQ = 4*4 = 16
    call(chmma, "int8_attn_fa2", 4, 4)    # hd512 NQ16

    print("\n[generic kvq kernels]")
    for c in (cg128, cq6, cmix):
        call(c, "kvq_attn", 1, 4)
        call(c, "kvq_attn", 4, 4)
    # sliding window (SWA ring semantics over paged window pages)
    call(c256, "kvq_attn", 1, 4, window=512)
    call(c256, "kvq_attn", 4, 4, window=512)

    print(f"\npaged_attn: {_pass} passed, {_fail} failed")
    sys.exit(1 if _fail else 0)


if __name__ == "__main__":
    main()
