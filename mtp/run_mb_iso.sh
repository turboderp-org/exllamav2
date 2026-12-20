#!/bin/bash
cd ~/exl2work
export DFLASH_MODEL_DIR=models/Muse-Glimmer-1.5-30B-EXL25
for cfg in "1 0 state" "4 0 state" "1 1 forward" "1 0 forward"; do
  set -- $cfg
  echo "===== MB=$1 DRAFT=$2 MODE=$3 ====="
  MB=$1 DRAFT=$2 MODE=$3 PROMPT=full venv/bin/python exllamav2-Fork/mtp/muse_mb_iso.py 2>&1 | grep -a "\[mb\]"
done
echo "===== ALL DONE ====="
