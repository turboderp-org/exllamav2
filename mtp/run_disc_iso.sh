#!/bin/bash
cd ~/exl2work
export DFLASH_MODEL_DIR=models/Muse-Glimmer-1.5-30B-EXL25
export MB=1 DRAFT=1 MODE=forward EXL2_MTP_WARMUP=0 PROMPT=full
echo "===== baseline (control) ====="
venv/bin/python exllamav2-Fork/mtp/muse_mb_iso.py 2>&1 | grep -a "\[mb\]"
echo "===== P2P=0 ====="
EXL2_TP_P2P=0 venv/bin/python exllamav2-Fork/mtp/muse_mb_iso.py 2>&1 | grep -a "\[mb\]"
echo "===== HEAD=fp16 ====="
EXL2_HEAD_WEIGHTS=fp16 venv/bin/python exllamav2-Fork/mtp/muse_mb_iso.py 2>&1 | grep -a "\[mb\]"
echo "===== ALL DONE ====="
