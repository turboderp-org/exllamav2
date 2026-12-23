#!/usr/bin/env python3
"""CPU test: DFlash-flat adaptive-W model vs the sequential model.

Uses the bench run 20261223_012220 phase timers: ms/round 44.06,
draft 12.71, verify 26.17, accept 2.50, pre 2.19, emit 2.325,
acc/round 1.325, agree k0=0.76 k1=0.67. The sequential model prices
draft as W * (12.71/2) and caps W at the configured base; the DFlash
model prices draft as a constant + a marginal verify row, so it can
grow W when acceptance is high.

CPU-only. Run (from exllamav2-Fork):
  CUDA_VISIBLE_DEVICES= ~/exl2work/venv/bin/python mtp/test_adaptive_window_dflash.py
"""
import sys

sys.path.insert(0, ".")
from exllamav2.mtp_mp import _adaptive_window, _adaptive_window_dflash

# Bench numbers (ms/round)
DRAFT, VERIFY, MS = 12.71, 26.17, 44.06
BASE = MS - DRAFT - VERIFY  # accept+pre+rewind+overhead ~5.18
ACC = 1.325  # acc/round EMA


def main():
    # DFlash model grows W when acceptance is high and W_base allows it.
    assert _adaptive_window_dflash(4, 2, ACC, DRAFT, BASE, VERIFY) in (3, 4), \
        _adaptive_window_dflash(4, 2, ACC, DRAFT, BASE, VERIFY)
    assert _adaptive_window_dflash(3, 2, ACC, DRAFT, BASE, VERIFY) == 3
    # With W_base=2 (current amuse.yml) nothing can grow: the config
    # must raise draft_num_tokens for the model to matter.
    assert _adaptive_window_dflash(2, 2, ACC, DRAFT, BASE, VERIFY) == 2
    # Low acceptance -> shrink to 1 (or stay small).
    assert _adaptive_window_dflash(4, 3, 0.3, DRAFT, BASE, VERIFY) <= 2
    # Degenerate inputs keep cur_W.
    assert _adaptive_window_dflash(4, 2, ACC, 0.0, BASE, VERIFY) == 2
    assert _adaptive_window_dflash(4, 2, ACC, DRAFT, 0.0, VERIFY) == 2
    # The sequential model, pricing draft as W * 6.355, is more
    # conservative than the flat-draft model on the same numbers.
    assert _adaptive_window(4, 2, ACC, DRAFT / 2, MS - DRAFT) < \
        _adaptive_window_dflash(4, 2, ACC, DRAFT, BASE, VERIFY)
    print("PASS: DFlash-flat adaptive-W model grows W on high acceptance; "
          "sequential model is more conservative")
    return 0


if __name__ == "__main__":
    sys.exit(main())
