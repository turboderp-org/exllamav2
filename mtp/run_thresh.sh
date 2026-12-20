#!/bin/bash
cd ~/exl2work
export DFLASH_MODEL_DIR=models/Muse-Glimmer-1.5-30B-EXL25
export MB=1 DRAFT=1 MODE=forward EXL2_MTP_WARMUP=0
for p in pad16 pad17 pad20 pad32; do
  echo "===== PROMPT=$p ====="
  PROMPT=$p venv/bin/python exllamav2-Fork/mtp/muse_mb_iso.py 2>&1 | grep -a "\[mb\] n=\|EMBED"
done
echo "===== full P2P=0 ====="
PROMPT=full EXL2_TP_P2P=0 venv/bin/python exllamav2-Fork/mtp/muse_mb_iso.py 2>&1 | grep -a "\[mb\] n=\|EMBED"
echo "===== ALL DONE ====="
