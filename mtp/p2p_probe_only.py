"""Minimal P2P probe isolation. Replicates the mp_worker pre-P2PComm sequence
incrementally to find what corrupts memory before the probe.
Usage: python p2p_probe_only.py <n_slots> <port> <mode>
  mode 0: dist + P2PComm only
  mode 1: + dist.new_group (draft_group)
  mode 2: + ExLlamaV2Config.prepare + ExLlamaV2(cfg) construction
  mode 3: + TPContext (define_split)
"""
import os
import sys
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

MODEL_DIR = os.environ.get("DFLASH_MODEL_DIR", "models/Muse-Glimmer-1.5-30B-EXL25-6U-HB16")


def worker(rank, world, n_slots, port, mode):
    torch.cuda.set_device(rank)
    dist.init_process_group(
        backend="nccl", init_method="tcp://127.0.0.1:%d" % port,
        world_size=world, rank=rank,
        timeout=__import__("datetime").timedelta(seconds=60),
    )
    if mode >= 1:
        draft_group = dist.new_group()
    cfg = None
    model = None
    if mode >= 2:
        from exllamav2 import ExLlamaV2, ExLlamaV2Config
        cfg = ExLlamaV2Config()
        cfg.model_dir = MODEL_DIR
        cfg.prepare()
        cfg.arch_compat_overrides()
        cfg.max_seq_len = 4096
        cfg.max_input_len = 2048
        model = ExLlamaV2(cfg)
    if mode >= 3:
        from exllamav2.tensor_p import TPContext
        from exllamav2.cache import ExLlamaV2Cache_SWA
        ctx = TPContext(model, [20.0] * 4, 4096, ExLlamaV2Cache_SWA, max_batch=1)
        ctx.set_rank(rank)
    from exllamav2.p2p_comm import P2PComm
    p2p = P2PComm(rank, world, n_slots=n_slots)
    print("[probe-only] rank %d mode=%d n_slots=%d enabled=%s" % (rank, mode, n_slots, p2p.enabled), flush=True)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    n_slots = int(sys.argv[1]) if len(sys.argv) > 1 else 64
    port = int(sys.argv[2]) if len(sys.argv) > 2 else 29571
    mode = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    mp.spawn(worker, args=(4, n_slots, port, mode), nprocs=4, join=True)
    print("[probe-only] DONE mode=%d n_slots=%d" % (mode, n_slots), flush=True)