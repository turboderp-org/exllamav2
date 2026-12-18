"""Probe: is the hd512 partial-page 1-ULP decode diff caused by PHYSICAL page
placement per se (kernel reduction order), or by the paged indirection?

Key test: row-linear mode with SWAPPED physical rows (row_map=[1,0], q/k/v rows
swapped so logical content is identical). If that also differs by 1 ULP from
identity placement, the kernel is placement-sensitive at the ULP level in BOTH
modes — the pool is within the existing numerical envelope.
"""
import os, sys
os.environ.setdefault("EXL2_FI_GUARD", "0")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from exllamav2.tensor_p import TPContext

PAGE, DEV = 128, 0
torch.cuda.set_device(DEV)


def ctx_new():
    c = TPContext.__new__(TPContext)
    c.fi_decode, c.fi_prefill, c.fi_decode_rows = {}, {}, {}
    c.streams_dev = {DEV: torch.cuda.Stream(device=DEV)}
    c.rank, c.device, c.max_batch = 0, DEV, 8
    return c


def probe(nq, nkv, hd, kv_lens, tag):
    B, depth = len(kv_lens), 1024
    gen = torch.Generator(device=DEV).manual_seed(1234)
    k = torch.randn(B, depth, nkv, hd, device=DEV, dtype=torch.half, generator=gen)
    v = torch.randn(B, depth, nkv, hd, device=DEV, dtype=torch.half, generator=gen)
    q = torch.randn(B, 1, nq, hd, device=DEV, dtype=torch.half, generator=gen)
    scale = hd ** -0.5
    key = (DEV, nq, nkv, hd, scale, -1, B)

    c1 = ctx_new()
    assert c1.fi_decode_plan(key, kv_lens, k)
    ref = c1.fi_decode_run(key, q, k, v).clone()

    # swapped physical rows, identical logical content: batch row b reads
    # physical row 1-b (which holds original row 1-b's K/V — tensors NOT flipped),
    # kv_lens swapped, queries swapped, outputs swapped back.
    c2 = ctx_new()
    assert c2.fi_decode_plan(key, kv_lens[::-1], k, row_map=[1, 0])
    got = c2.fi_decode_run(key, q.flip(0), k, v).clone().flip(0)
    d_sw = (ref.float() - got.float()).abs().max().item()
    n_sw = int((ref != got).sum())

    # scattered arena
    npages_row = depth // PAGE
    arena_pages = B * npages_row
    perm = torch.randperm(arena_pages, device=DEV, generator=gen)
    ak = torch.zeros(arena_pages, PAGE, nkv, hd, device=DEV, dtype=torch.half)
    av = torch.zeros_like(ak)
    ak[perm] = k.view(-1, PAGE, nkv, hd)
    av[perm] = v.view(-1, PAGE, nkv, hd)
    tables = [[int(perm[b * npages_row + j]) for j in range(npages_row)] for b in range(B)]
    c3 = ctx_new()
    assert c3.fi_decode_plan(key, kv_lens, ak, page_tables=tables, paged_npages=arena_pages)
    gp = c3.fi_decode_run(key, q, ak, av).clone()
    d_pg = (ref.float() - gp.float()).abs().max().item()
    n_pg = int((ref != gp).sum())

    # second scattering (different perm, same logical content) vs first
    perm2 = torch.randperm(arena_pages, device=DEV, generator=gen)
    ak2 = torch.zeros_like(ak)
    av2 = torch.zeros_like(av)
    ak2[perm2] = k.view(-1, PAGE, nkv, hd)
    av2[perm2] = v.view(-1, PAGE, nkv, hd)
    tables2 = [[int(perm2[b * npages_row + j]) for j in range(npages_row)] for b in range(B)]
    c4 = ctx_new()
    assert c4.fi_decode_plan(key, kv_lens, ak2, page_tables=tables2, paged_npages=arena_pages)
    gp2 = c4.fi_decode_run(key, q, ak2, av2).clone()
    d_pp = (gp.float() - gp2.float()).abs().max().item()
    n_pp = int((gp != gp2).sum())
    # paged mode with IDENTITY tables (contiguous physical runs, same as row
    # mode): isolates scatter-detection kernel variants from the tensor view.
    ident = [[b * npages_row + j for j in range(npages_row)] for b in range(B)]
    c5 = ctx_new()
    assert c5.fi_decode_plan(key, kv_lens, ak, page_tables=ident, paged_npages=arena_pages)
    gi = c5.fi_decode_run(key, q, ak, av).clone()
    d_id = (ref.float() - gi.float()).abs().max().item()
    n_id = int((ref != gi).sum())
    print(f"{tag} kv={kv_lens}: row-swap={d_sw:.6g} ({n_sw}) | "
          f"paged-vs-row={d_pg:.6g} ({n_pg}) | paged-vs-paged={d_pp:.6g} ({n_pp}) | "
          f"paged-identity-vs-row={d_id:.6g} ({n_id})")


probe(4, 4, 512, [300, 700], "hd512 both-partial")
probe(4, 4, 512, [300, 300], "hd512 equal-partial")
probe(4, 4, 512, [700, 700], "hd512 equal-partial2")
probe(4, 4, 512, [300, 256], "hd512 one-partial")
probe(4, 4, 512, [256, 512], "hd512 full")
probe(4, 4, 512, [428, 828], "hd512 grown")
probe(8, 2, 128, [300, 700], "hd128 both-partial")
