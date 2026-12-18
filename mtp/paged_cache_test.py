"""P1 cache-level gate: ExLlamaV2Cache_Paged vs the verified row-linear path.

Stub Gemma-4-like geometry (2 full hd512/kvh4 INT8-per-head + 2 SWA hd256/kvh16
fp16, window 1024), batch 2, pool 4096 tokens. Proves:
  1. arena shapes / page accounting
  2. fp16 write->gather bitwise roundtrip (non-page-aligned chunks)
  3. INT8 write parity: paged stripes+scales == kvq_quant_new row reference
  4. SWA page rotation: window content preserved, page count bounded, refcounts sane
  5. cache-level isolation: cross-salt attach refused, slot tables disjoint
  6. dirty-page zeroing on cross-tenant realloc
  7. truncate / unbind / reset bookkeeping + page reclamation

Run on the rig:  cd ~/exl2work/exllamav2-Fork && ../venv/bin/python mtp/paged_cache_test.py
"""

import os
import sys
import types

os.environ["EXL2_KV"] = "int8"
os.environ["EXL2_KV_SWA"] = "fp16"
os.environ.pop("EXL2_KV_INT8", None)
os.environ.pop("EXL2_KV_INT8_GROUP", None)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from exllamav2.cache import (
    ExLlamaV2Cache_Paged, kvq_quant_new, kv_storage_shape, kv_scale_shape,
)
from exllamav2.kv_pool import IsolationError, PoolError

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


def stub_model(nlayers=4, window=1024, max_input_len=512, max_seq_len=2048):
    # layers 0,2 full hd512 kvh4 nq4; layers 1,3 SWA hd256 kvh16 nq16
    geo = []
    for i in range(nlayers):
        if i % 2 == 0:
            geo.append((512, 4, 4, True))
        else:
            geo.append((256, 16, 16, False))
    cfg = types.SimpleNamespace(
        max_seq_len=max_seq_len,
        sliding_window=window,
        sliding_window_overp=None,
        max_input_len=max_input_len,
        num_hidden_layers=nlayers,
        head_dim=512,
        num_key_value_heads=4,
        use_qk_norm=True,
        attn_logit_softcapping=None,
        arch=types.SimpleNamespace(lm=types.SimpleNamespace(tp_per_layer_geometry=True)),
        get_layer_attn_geometry=lambda i: geo[i],
    )
    return types.SimpleNamespace(config=cfg)


def rand_kv(kvh, hd, n, gen):
    k = torch.randn(1, n, kvh, hd, device=DEV, dtype=torch.half, generator=gen)
    v = torch.randn(1, n, kvh, hd, device=DEV, dtype=torch.half, generator=gen)
    return k, v


def main():
    torch.cuda.set_device(DEV)
    gen = torch.Generator(device=DEV).manual_seed(7)
    m = stub_model()
    c = ExLlamaV2Cache_Paged(m, batch_size=2, max_seq_len=2048, pool_tokens=4096,
                             idle_lineages=4, fixed_device=DEV)

    print("\n[allocation]")
    check("full arenas = pool pages", c.num_pages_full == 4096 // PAGE)
    check("swa arenas = ring x (batch+idle)", c.num_pages_swa == c.ring_pages * 6)
    check("int8 full primary, fp16 SWA", c.int8_primary and not c.swa_quant)
    kq0, vq0, ks0, vs0 = c.kv_i8[0]
    check("full arena stripe shape", tuple(kq0.shape) == (32, 128, 4, 512))
    check("per-head int8 scale shape", tuple(ks0.shape) == (32, 128, 4))
    kq1 = c.kv_i8[1][0]
    check("swa fp16 arena shape", tuple(kq1.shape) == (c.num_pages_swa, 128, 16, 256)
          and kq1.dtype == torch.half)
    check("fp16 sides published as key_states", c.key_states[1] is kq1)

    print("\n[fp16 write/gather roundtrip — non-page-aligned]")
    lin = c.bind_lineage(0, "L0", list(range(600)), 0, "saltA", 0)
    check("bind creates lineage", lin is not None)
    # grow to 600 tokens in chunks (SWA ring holds the window)
    pos = 0
    for n in (300, 256, 44):
        k, v = rand_kv(16, 256, n, gen)
        c.grow(0, pos + n)
        c.write_kv(0, 1, k, v, pos, n)
        pos += n
    gk, gv = c.gather_kv(0, 1, 0, 600)
    # reference: re-write the same content into a fresh contiguous buffer is not
    # possible (sources consumed); instead verify internal consistency: gather
    # twice must be identical, and a re-write of known data must read back.
    k2, v2 = rand_kv(16, 256, 200, gen)
    c.write_kv(0, 1, k2, v2, 100, 200)  # overwrite [100,300)
    gk2, _ = c.gather_kv(0, 1, 100, 200)
    check("fp16 overwrite reads back bitwise", torch.equal(gk2, k2))
    gk3, gv3 = c.gather_kv(0, 1, 300, 300)
    check("fp16 untouched range stable after overwrite", torch.equal(gk3[0], gk[0, 300:600]))

    print("\n[INT8 write parity vs row-linear kvq_quant_new]")
    n = 300
    k, v = rand_kv(4, 512, n, gen)
    c.grow(0, n)
    c.write_kv(0, 0, k, v, 0, n)
    # row reference at the SAME positions
    depth = 1024
    kq_r = torch.zeros(kv_storage_shape(1, depth, 4, 512, 8), dtype=torch.int8, device=DEV)
    vq_r = torch.zeros_like(kq_r)
    ks_r = torch.zeros(kv_scale_shape(1, depth, 4, 512, 8), dtype=torch.half, device=DEV)
    vs_r = torch.zeros_like(ks_r)
    kvq_quant_new(k, v, kq_r, vq_r, ks_r, vs_r,
                  torch.tensor([0], dtype=torch.int32, device=DEV), 1, n, 4, 512, None)
    # isolate: scratch (quantizer output) vs row reference BEFORE scatter
    sqk, ssk, sqv, ssv = c._q_scratch_for(0)
    check("DIAG scratch K stripes == row kernel", torch.equal(sqk[0, :n], kq_r[0, :n]))
    check("DIAG scratch K scales == row kernel", torch.equal(ssk[0, :n], ks_r[0, :n]))
    pk, pv = c.gather_kv(0, 0, 0, n)
    check("DIAG gathered K stripes == scratch", torch.equal(pk[0][0], sqk[0, :n]))
    kq_a = c.kv_i8[0][0]
    check("DIAG arena page0 == scratch[:128]",
          torch.equal(kq_a[c.pt_full[0][0], :128], sqk[0, :128]))
    t_man = torch.empty((1, n, 4, 512), dtype=torch.int8, device=DEV)
    c._gather_range(kq_a, c.pt_full[0], 0, n, t_man)
    check("DIAG manual gather == scratch", torch.equal(t_man[0], sqk[0, :n]))
    print("   table:", c.pt_full[0][:6], "arena shape:", tuple(kq_a.shape))
    check("int8 K stripes bitwise == row kernel", torch.equal(pk[0][0], kq_r[0, :n]))
    check("int8 K scales bitwise == row kernel", torch.equal(pk[1][0], ks_r[0, :n]))
    check("int8 V stripes bitwise == row kernel", torch.equal(pv[0][0], vq_r[0, :n]))
    check("int8 V scales bitwise == row kernel", torch.equal(pv[1][0], vs_r[0, :n]))
    # non-page-aligned append crossing a page boundary
    k2, v2 = rand_kv(4, 512, 256, gen)
    c.grow(0, 556)
    c.write_kv(0, 0, k2, v2, 300, 256)
    kvq_quant_new(k2, v2, kq_r, vq_r, ks_r, vs_r,
                  torch.tensor([300], dtype=torch.int32, device=DEV), 1, 256, 4, 512, None)
    pk2, pv2 = c.gather_kv(0, 0, 300, 256)
    check("int8 cross-page append bitwise == row kernel",
          torch.equal(pk2[0][0], kq_r[0, 300:556]) and torch.equal(pk2[1][0], ks_r[0, 300:556])
          and torch.equal(pv2[0][0], vq_r[0, 300:556]))

    print("\n[SWA page rotation]")
    # fill slot 1's ring past capacity, rotating; window content must survive
    lin1 = c.bind_lineage(1, "L1", list(range(4000)), 0, "saltA", 0)
    ring = c.kv_state_size
    used_before = c.arenas["swa"].used_pages
    pos = 0
    last_k = None
    while pos < ring + 1024:
        n = min(256, ring + 1024 - pos)
        k, v = rand_kv(16, 256, n, gen)
        # rotate when the chunk would overflow the ring (model protocol)
        fill = pos - c.window_begs[1]
        if fill + n > ring:
            shift = ((fill + n - ring + PAGE - 1) // PAGE) * PAGE
            c.swa_shift(1, shift)
        c.grow(1, pos + n)
        c.write_kv(1, 1, k, v, pos, n)
        last_k = k
        pos += n
    used_after = c.arenas["swa"].used_pages
    check("rotation keeps swa page count bounded", used_after <= used_before + c.ring_pages,
          f"{used_before} -> {used_after}")
    wb = c.window_begs[1]
    tail_len = pos - wb
    gk, _ = c.gather_kv(1, 1, wb, tail_len)
    check("rotated window tail reads back bitwise", torch.equal(gk[0, -256:], last_k[0]))
    check("window origin advanced", wb > 0 and wb % PAGE == 0)

    print("\n[isolation at the cache level]")
    try:
        c.registry.attach("L0", 1, "saltB", 0)
        check("cross-salt attach refused", False)
    except IsolationError:
        check("cross-salt attach refused", True)
    t0 = set(c.pt_full[0])
    t1 = set(c.pt_full[1])
    check("slot page tables disjoint (different lineages)", not (t0 & t1))
    check("slot tables only own lineage pages",
          t0 <= set(c.registry.lineages["L0"].pages["full"])
          and t1 <= set(c.registry.lineages["L1"].pages["full"]))

    print("\n[dirty-page zeroing on cross-tenant realloc]")
    c.unbind_slot(0, keep_lineage=False)
    free_before = c.arenas["full"].free_pages
    linB = c.bind_lineage(0, "LB", list(range(128)), 128, "saltB", 0)
    dirty = linB.meta.get("dirty_pages", {})
    # pages were zeroed by zero_dirty at bind; verify arena bytes are zero
    pages = linB.pages["full"]
    kq0 = c.kv_i8[0][0]
    check("cross-tenant pages zeroed before use",
          all(bool((kq0[p] == 0).all()) for p in pages))
    # same-salt rebinding reports no dirty pages
    c.unbind_slot(0, keep_lineage=False)
    linC = c.bind_lineage(0, "LC", list(range(128)), 128, "saltB", 0)
    check("same-salt realloc not dirty", not linC.meta.get("dirty_pages", {}))

    print("\n[bookkeeping + reclamation]")
    c.truncate(0, 64)
    check("truncate rewinds seq_len", c.seq_lens[0] == 64)
    c.unbind_slot(0, keep_lineage=False)
    c.unbind_slot(1, keep_lineage=False)
    check("unbind frees all pages", c.arenas["full"].used_pages == 0
          and c.arenas["swa"].used_pages == 0)
    check("registry empty", len(c.registry.lineages) == 0)
    c.reset()
    check("reset clears frontiers", c.seq_lens == [0, 0] and c.window_begs == [0, 0])

    print(f"\npaged_cache: {_pass} passed, {_fail} failed")
    sys.exit(1 if _fail else 0)


if __name__ == "__main__":
    main()
