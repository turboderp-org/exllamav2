"""CPU tests for the CPU/RAM-first DFlash weight quantisation.

The CUDA extension cannot load on a CPU-only machine, so this test loads
weight_quant and sparse_head by file path (the same trick as
test_mtp_int4_v2.py) and checks:

  * quantize_cpu_first packs on CPU and returns the packed tensors on the
    requested device (here: cpu), bit-identical to the direct quantize_*
    call -- the only thing that may cross to the device is q/s.
  * SparseHead.rebuild in int8/int4/q6 keeps the fp16 subset on CPU and
    puts only the packed subset on the device, with dequant parity.
  * SparseHead.logits with m > 16 (above the GEMV cap) dequantizes the
    packed subset in blocks instead of reading a device fp16 copy.
"""

import importlib.util
import os
import sys
import types

import pytest
import torch

ROOT = os.path.join(os.path.dirname(__file__), "..")


def _load(name, relpath):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, relpath))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# Stub the exllamav2 package so `from exllamav2.weight_quant import ...`
# inside sparse_head resolves to the file-loaded module, without pulling
# in exllamav2/__init__ (which loads the CUDA extension).
_pkg = types.ModuleType("exllamav2")
_pkg.__path__ = [os.path.join(ROOT, "exllamav2")]
sys.modules.setdefault("exllamav2", _pkg)
_wq = _load("exllamav2.weight_quant", "exllamav2/weight_quant.py")
sys.modules["exllamav2.weight_quant"] = _wq
_sh = _load("exllamav2.sparse_head", "exllamav2/sparse_head.py")
SparseHead = _sh.SparseHead


def _rel_l2(a, b):
    return float((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-9))


@pytest.mark.parametrize("quant,group,packed_width", [
    (_wq.quantize_int4, 32, lambda K: K // 2),
    (_wq.quantize_int8, 128, lambda K: K),
    (_wq.quantize_q6, 32, lambda K: K * 3 // 4),
])
def test_quantize_cpu_first_matches_direct(quant, group, packed_width):
    torch.manual_seed(0)
    w = torch.randn(64, 256, dtype=torch.half) * 0.02
    q0, s0 = quant(w, group)
    q1, s1 = _wq.quantize_cpu_first(w, quant, group, torch.device("cpu"))
    assert q1.device.type == "cpu" and s1.device.type == "cpu"
    assert torch.equal(q1, q0) and torch.equal(s1, s0)
    assert q1.shape[1] == packed_width(256)


@pytest.mark.parametrize("mode,kwargs", [
    ("int8", dict(int8=True)),
    ("int4", dict(int4=True)),
    ("q6", dict(q6=True)),
    ("fp16", dict()),
])
def test_sparse_rebuild_cpu_first(mode, kwargs):
    torch.manual_seed(1)
    vocab, hidden, columns = 512, 128, 64
    full = torch.randn(vocab, hidden, dtype=torch.half)
    head = SparseHead(full, columns, f"cpuquant-{mode}", vocab,
                      torch.device("cpu"), **kwargs)
    head.observe(torch.randint(1, vocab, (400,)))
    assert head.rebuild()
    # fp16 subset stays on CPU in every mode now (quant modes pack from it).
    assert head.subset.device.type == "cpu"
    assert tuple(head.subset.shape) == (columns, hidden)
    if mode == "fp16":
        assert head.subset8 is None
        return
    assert head.subset8 is not None and head.subset8.device.type == "cpu"
    if mode == "int4":
        rec = _wq.dequant_int4(head.subset8, head.subset_s, head._group)
    elif mode == "q6":
        rec = _wq.dequant_q6(head.subset8, head.subset_s, head._group)
    else:
        rec = head.subset8.half() * head.subset_s.repeat_interleave(head._group, dim=1)
    assert _rel_l2(rec, head.subset) < 0.15


def test_sparse_rebuild_provider_mode_cpu_rows():
    """full_rows_fn (DFlash provider mode) returning CPU rows packs on CPU."""
    torch.manual_seed(2)
    vocab, hidden, columns = 256, 128, 32
    full = torch.randn(vocab, hidden, dtype=torch.half)

    def rows(ids):
        return full[ids].cpu().contiguous()

    head = SparseHead(None, columns, "cpuquant-provider", vocab,
                      torch.device("cpu"), int4=True,
                      full_logits_fn=lambda x: x @ full.t(),
                      full_rows_fn=rows)
    head.observe(torch.randint(1, vocab, (400,)))
    assert head.rebuild()
    assert head.subset.device.type == "cpu"
    assert head.subset8 is not None and head.subset8.shape == (columns, hidden // 2)


def test_sparse_logits_large_m_uses_dequant_not_device_fp16():
    """m > 16 logits dequantize the packed subset (no CUDA ext needed)."""
    torch.manual_seed(3)
    vocab, hidden, columns = 512, 128, 64
    full = torch.randn(vocab, hidden, dtype=torch.half)
    head = SparseHead(full, columns, "cpuquant-large-m", vocab,
                      torch.device("cpu"), int4=True)
    head.observe(torch.randint(1, vocab, (400,)))
    assert head.rebuild()
    x = torch.randn(20, hidden, dtype=torch.half) * 0.1
    got = head.logits(x)
    rec = _wq.dequant_int4(head.subset8, head.subset_s, head._group)
    assert _rel_l2(got, x @ rec.t()) < 0.02
