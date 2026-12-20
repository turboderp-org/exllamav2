"""Muse MP-INIT probe via the REAL TPProcessGroup.start() path (load-only).

NO generation, NO parity comparison -- this only exercises the exact worker/master
load sequence (incl. P2PComm init) that crashed at startup, then closes. Used to
root-cause the full-load P2P-probe illegal access that the isolated harness misses.

Usage (from ~/exl2work):
  DFLASH_MODEL_DIR=models/Muse-Glimmer-1.5-30B-EXL25-6U-HB16 \
  python exllamav2-Fork/mtp/muse_init_probe.py [maxseq] [maxbatch] [split]
"""
import os
import sys

MD = os.environ.get("DFLASH_MODEL_DIR", "models/Muse-Glimmer-1.5-30B-EXL25-6U-HB16")
MAXSEQ = int(sys.argv[1]) if len(sys.argv) > 1 else 4096
MAXBATCH = int(sys.argv[2]) if len(sys.argv) > 2 else 1
SPLIT = [float(x) for x in sys.argv[3].split(",")] if len(sys.argv) > 3 else [20.0] * 4


def main():
    from exllamav2.tp_mp import TPProcessGroup
    print("[init-probe] MD=%s maxseq=%d maxbatch=%d split=%s alloc=%s"
          % (MD, MAXSEQ, MAXBATCH, SPLIT,
             os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "<default>")), flush=True)
    pg = TPProcessGroup(MD, SPLIT, MAXSEQ, MAXSEQ, "ExLlamaV2Cache_SWA",
                        max_batch=MAXBATCH)
    pg.start()
    p2p = pg.model.tp_context.p2p
    print("[init-probe] LOAD OK; master P2P enabled=%s" % (p2p.enabled if p2p else None),
          flush=True)
    pg.close()
    print("[init-probe] CLOSED", flush=True)


if __name__ == "__main__":
    main()