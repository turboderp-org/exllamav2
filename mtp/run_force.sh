#!/bin/bash
cd ~/exl2work
export DFLASH_MODEL_DIR=models/Muse-Glimmer-1.5-30B-EXL25
export MB=1 DRAFT=1 MODE=forward EXL2_MTP_WARMUP=0 PROMPT=full
echo "===== control (reconstruct+cuBLAS lane) ====="
venv/bin/python exllamav2-Fork/mtp/muse_mb_iso.py 2>&1 | grep -a "\[mb\] n="
echo "===== FORCE_CUDA_GEMM=1 (in-kernel lane) ====="
EXL2_FORCE_CUDA_GEMM=1 venv/bin/python exllamav2-Fork/mtp/muse_mb_iso.py 2>&1 | grep -a "\[mb\] n="
echo "===== ALL DONE ====="
