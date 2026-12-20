#!/bin/bash
cd ~/exl2work
export DFLASH_MODEL_DIR=models/Muse-Glimmer-1.5-30B-EXL25
export MB=1 DRAFT=1 MODE=forward PROMPT=full
echo "===== WARMUP=1 (control) ====="
EXL2_MTP_WARMUP=1 venv/bin/python exllamav2-Fork/mtp/muse_mb_iso.py 2>&1 | grep -a "\[mb\]\|\[dflash\]"
echo "===== WARMUP=0 ====="
EXL2_MTP_WARMUP=0 venv/bin/python exllamav2-Fork/mtp/muse_mb_iso.py 2>&1 | grep -a "\[mb\]\|\[dflash\]"
echo "===== ALL DONE ====="
