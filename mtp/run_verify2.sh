#!/bin/bash
cd ~/exl2work
export DFLASH_MODEL_DIR=models/Muse-Glimmer-1.5-30B-EXL25
echo "===== target-only full (default P2P large ON) ====="
MB=1 DRAFT=1 MODE=forward EXL2_MTP_WARMUP=0 PROMPT=full venv/bin/python -u exllamav2-Fork/mtp/muse_mb_iso.py 2>&1 | grep -a "\[mb\] n="
echo "===== target-only pad200 ====="
MB=1 DRAFT=1 MODE=forward EXL2_MTP_WARMUP=0 PROMPT=pad200 venv/bin/python -u exllamav2-Fork/mtp/muse_mb_iso.py 2>&1 | grep -a "\[mb\] n="
echo "===== DFlash batch full repro (user-facing) ====="
DFLASH_MODEL_DIR=models/Muse-Glimmer-1.5-30B-EXL25 venv/bin/python -u exllamav2-Fork/mtp/muse_batch_full.py 2>&1 | grep -a "\[bt\]"
echo "===== ALL DONE ====="
