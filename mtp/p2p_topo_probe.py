"""Replicate the REAL mp_worker process topology around the P2P probe to root-cause
the Muse full-load init fault (ranks 2/3 illegal access) that the isolated mp.spawn
harness (p2p_probe_only.py) does NOT hit.

The real TPProcessGroup.start() runs rank 0 (master) IN THE PARENT process and spawns
ranks 1..N-1 as DAEMON workers, with torch.multiprocessing sharing strategy
"file_system". p2p_probe_only.py instead uses mp.spawn (all non-daemon children,
file_descriptor strategy, parent never touches CUDA). This harness toggles those
knobs independently so the trigger can be bisected.

Usage (from ~/exl2work):
  python exllamav2-Fork/mtp/p2p_topo_probe.py --topo parent --sharing file_system
  python exllamav2-Fork/mtp/p2p_topo_probe.py --topo spawn  --sharing file_descriptor
Knobs:
  --topo     parent | spawn        (rank0 in parent + daemon workers, vs mp.spawn)
  --sharing  file_system | file_descriptor
  --prealloc 0|1                   parent allocates a CUDA tensor BEFORE spawning
  --newgroup 0|1                   create the draft_group (dist.new_group)
  --model    0|1                   construct ExLlamaV2(cfg)+TPContext (mode-3 equiv)
  --nslots   N                     arena slots (default 64, Muse B=1)
  --port     P                     TCPStore port
"""
import argparse
import os
import sys
import datetime

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

MODEL_DIR = os.environ.get("DFLASH_MODEL_DIR", "models/Muse-Glimmer-1.5-30B-EXL25-6U-HB16")
WORLD = 4


def _rank_body(rank, args, port):
    torch.cuda.set_device(rank)
    dist.init_process_group(
        backend="nccl", init_method="tcp://127.0.0.1:%d" % port,
        world_size=WORLD, rank=rank,
        timeout=datetime.timedelta(seconds=90),
    )
    if args.newgroup:
        dist.new_group()
    if args.model:
        from exllamav2 import ExLlamaV2, ExLlamaV2Config
        from exllamav2.tensor_p import TPContext
        from exllamav2.cache import ExLlamaV2Cache_SWA
        cfg = ExLlamaV2Config()
        cfg.model_dir = MODEL_DIR
        cfg.prepare()
        cfg.arch_compat_overrides()
        cfg.max_seq_len = 4096
        cfg.max_input_len = 2048
        cfg.no_graphs = True
        model = ExLlamaV2(cfg)
        ctx = TPContext(model, [20.0] * WORLD, 4096, ExLlamaV2Cache_SWA, max_batch=1)
        ctx.set_rank(rank)
    from exllamav2.p2p_comm import P2PComm
    p2p = P2PComm(rank, WORLD, n_slots=args.nslots)
    print("[topo] rank %d enabled=%s (topo=%s sharing=%s prealloc=%s model=%d)"
          % (rank, p2p.enabled, args.topo, args.sharing, args.prealloc, args.model),
          flush=True)
    dist.barrier()
    dist.destroy_process_group()
    return p2p.enabled


def _worker(rank, args, port):
    try:
        _rank_body(rank, args, port)
    except Exception as e:
        import traceback
        print("[topo] rank %d WORKER EXCEPTION: %s" % (rank, e), flush=True)
        traceback.print_exc()
        os._exit(3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--topo", choices=["parent", "spawn"], default="parent")
    ap.add_argument("--sharing", choices=["file_system", "file_descriptor"],
                    default="file_system")
    ap.add_argument("--prealloc", type=int, default=0)
    ap.add_argument("--newgroup", type=int, default=1)
    ap.add_argument("--model", type=int, default=1)
    ap.add_argument("--nslots", type=int, default=64)
    ap.add_argument("--port", type=int, default=29581)
    args = ap.parse_args()

    mp.set_sharing_strategy(args.sharing)
    print("[topo] CONFIG topo=%s sharing=%s prealloc=%d newgroup=%d model=%d nslots=%d"
          % (args.topo, args.sharing, args.prealloc, args.newgroup, args.model,
             args.nslots), flush=True)

    if args.topo == "spawn":
        mp.spawn(_worker, args=(args, args.port), nprocs=WORLD, join=True)
        print("[topo] DONE (spawn)", flush=True)
        return

    # parent topology: rank 0 in THIS process, ranks 1..N-1 daemon workers.
    import multiprocessing
    multiprocessing.set_start_method("spawn", force=True)
    procs = []
    for rank in range(1, WORLD):
        p = mp.Process(target=_worker, args=(rank, args, args.port), daemon=True)
        p.start()
        procs.append(p)

    if args.prealloc:
        # Simulate the parent having a live CUDA context + allocation before the
        # workers open rank-0's IPC handle.
        t = torch.empty(64 * 1024 * 1024, dtype=torch.uint8, device=0)
        t.zero_()
        torch.cuda.synchronize(0)
        print("[topo] parent preallocated 64MB on device0", flush=True)

    ok0 = _rank_body(0, args, args.port)
    for p in procs:
        p.join(timeout=120)
        if p.is_alive():
            p.terminate()
            p.join()
    codes = [p.exitcode for p in procs]
    print("[topo] DONE (parent) rank0_enabled=%s worker_exitcodes=%s"
          % (ok0, codes), flush=True)
    if any(c != 0 for c in codes):
        sys.exit(1)


if __name__ == "__main__":
    main()