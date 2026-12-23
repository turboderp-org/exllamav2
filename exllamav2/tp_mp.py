"""
exllamav2/tp_mp.py

Multiprocess tensor-parallel backend: one Python process per GPU.

WHY THIS EXISTS
---------------
EXL2 TP runs all four GPUs from a single Python thread. Every module forward is a Python
call that issues work to device i, then to device i+1, ... serially, and every TP
collective is a C++ call made from that same thread. The result is that the four GPUs can
never be busy at the same time: the host is the critical path.

Measured on 4x RTX 3090, Gemma-4-31B EXL2 6.0bpw, decode:

    wall                13.31 ms/token
    GPU utilisation     27% / 10% / 26% / 14%   (nvidia-smi, during the decode loop)
    CPU                 93% of ONE core, 96% of the machine idle
    aten self time      0.39 ms/token  (so the core is spinning in CUDA sync, not working)

exllamav3 gets roughly double the decode throughput on the same hardware because it does
not do this: `Model.create_tp_context()` spawns one worker process per device, each with
its own CUDA context, its own module shards and its own dispatch thread, and the ranks
exchange tensors through NCCL. Four dispatch threads instead of one.

This module brings the same structure to exllamav2:

  * one spawned worker process per device (spawn, not fork: CUDA cannot be forked safely)
  * each worker loads only its own shard of the model
  * a `torch.distributed` NCCL process group per worker for collectives
  * the parent keeps device 0 in-process (the "master") so the logits are already local
  * commands and small metadata go over a Pipe; tensors move through NCCL

The parent drives the workers with a fan-out dispatch: every worker gets the command
*before* the parent runs its own slice, so the master's blocking work overlaps the
workers' work instead of following it.
"""

import os
import sys
import math
import signal
import threading
import traceback
import uuid
import functools
from multiprocessing import Process, Pipe

import torch
import torch.distributed as dist


# ---------------------------------------------------------------------------
# Worker-side context
# ---------------------------------------------------------------------------

def _init_pg(device: int, world_size: int, rank: int, init_method: str, uuid_hex: str):
    """Initialise this worker's NCCL process group."""
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = init_method.rsplit(":", 1)[-1]
    torch.cuda.set_device(device)
    dist.init_process_group(
        backend = "nccl",
        init_method = init_method,
        world_size = world_size,
        rank = rank,
        timeout = __import__("datetime").timedelta(seconds = 120),
    )
    # Dedicated communicator for the distributed drafter cross-attn (broadcast q / allreduce
    # partials). Its graph-captured NCCL ops must NOT share the default communicator with the
    # target verify graph's captured collectives -- that collision corrupts the verify logits
    # (greedy MTP parity mismatch). A separate group isolates the two captured op streams.
    draft_group = dist.new_group()
    return {"device": device, "rank": rank, "world_size": world_size, "draft_group": draft_group}


def _parent_watchdog(parent_pid):
    """BUG 92: exit this worker if its parent dies.

    A daemon spawn worker is NOT killed when its parent is SIGKILLed -- it is
    reparented to init, stays parked in conn.recv() below, and keeps its GPU
    shard pinned (the 9-12 GiB of 'leftover' VRAM seen after force-killed
    tests). Poll the parent PID; if it changes, the parent is gone, so exit
    immediately and release the VRAM.
    """
    import time
    while True:
        time.sleep(2)
        try:
            if os.getppid() != parent_pid:
                os._exit(0)
        except Exception:
            os._exit(0)


def mp_worker(conn, device, world_size, rank, init_method, uuid_hex, model_dir, gpu_split,
              max_seq_len, cache_tokens, cache_base_name, max_batch = 1, max_input_len = 2048):
    """
    Worker process entry point. Owns one GPU for the lifetime of the model.

    Protocol: the parent sends (cmd, args) tuples and expects one reply per command.
    """
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    threading.Thread(target = _parent_watchdog, args = (os.getppid(),), daemon = True).start()

    try:
        torch.cuda.set_device(device)
        from exllamav2 import crash_debug
        crash_debug.set_rank(rank)
        _hd = os.environ.get("EXL2_HANG_DUMP")
        if _hd:
            import faulthandler
            faulthandler.dump_traceback_later(float(_hd), exit = True)
        ctx = _init_pg(device, world_size, rank, init_method, uuid_hex)

        from exllamav2 import ExLlamaV2, ExLlamaV2Config
        from exllamav2 import cache as _cache_mod
        from exllamav2.cache import ExLlamaV2Cache_SWA

        cfg = ExLlamaV2Config()
        cfg.model_dir = model_dir
        cfg.prepare()
        cfg.arch_compat_overrides()
        cfg.max_seq_len = max_seq_len
        cfg.max_input_len = max_input_len

        # Resolve the cache base the parent asked for (hybrid GDN-state cache for
        # Qwen3.5, SWA ring cache for Gemma-4, plain otherwise). newplan.md P6.
        _cache_base = getattr(_cache_mod, cache_base_name, None) or ExLlamaV2Cache_SWA

        model = ExLlamaV2(cfg)
        # Load ONLY this rank's shard. load_tp() would materialise every module in full on
        # this process, which defeats the entire purpose (the model does not fit on one card).
        # load_tp_rank() reads just this rank's byte ranges out of the checkpoint and leaves
        # every sharded linear in single-device state. Verified bit-identical to
        # load_tp()+tp_split() in order100.md.
        model.load_tp_rank(rank, gpu_split,
                           expect_cache_tokens = cache_tokens,
                           expect_cache_base = _cache_base,
                           load_head = (rank == 0),
                           max_batch = max_batch)

        # Per-rank KV cache: this rank's slice of the KV split, under each layer's own
        # geometry. ExLlamaV2Cache_TP would build all four devices' caches.
        from exllamav2.cache import tp_rank_cache
        cache = tp_rank_cache(model, rank, base = _cache_base,
                              max_seq_len = max_seq_len, batch_size = max_batch)

        ctx["model"] = model
        ctx["cfg"] = cfg
        ctx["cache"] = cache
        conn.send(("ready", None))
    except Exception as e:
        conn.send(("error", "".join(traceback.format_exception(e))))
        return

    # Command loop
    while True:
        try:
            msg = conn.recv()
        except EOFError:
            break
        if msg == "quit":
            # Coordinated NCCL teardown: barrier + destroy_process_group TOGETHER
            # with the master (which does the same right after sending quit), so no
            # rank destroys its comms while peers are mid-exit. That race fired the
            # ProcessGroupNCCL watchdog ("timeout watchdog detected operation error")
            # -> std::abort / EXIT 134 at harness teardown AFTER results printed.
            # Destroying while all ranks are still alive completes cleanly; os._exit
            # then skips the interpreter-shutdown NCCL destructors that also abort
            # ("terminate called without an active exception"). A short watchdog
            # bounds any hang (e.g. a crashed peer never reaches the barrier); the
            # parent's join_and_escalate reaps a stuck worker regardless.
            def _quit_watchdog():
                import time
                time.sleep(3)
                os._exit(0)
            threading.Thread(target = _quit_watchdog, daemon = True).start()
            try:
                import torch.distributed as _dist
                if _dist.is_initialized():
                    _dist.barrier()
                    _dist.destroy_process_group()
            except Exception:
                pass
            os._exit(0)

        cmd, args = msg
        try:
            from exllamav2 import crash_debug as _cd
            if cmd in ("forward", "forward-row", "forward-state-row", "forward-row-states",
                       "forward-prefill-batch", "forward-batch", "i8-stage-begin", "i8-stage-end"):
                _a = args if isinstance(args, (tuple, list)) else (args,)
                _cd.crumb("cmd:" + cmd, "args0=%s" % (str(_a[0])[:48] if _a else "",))
            if cmd == "forward":
                # args: (input_ids, past_len, seq_len, batch_size, last_id_only,
                #        graph_verify, return_row_states[, return_row_aux[, row]])
                with torch.cuda.stream(_compute_stream(ctx["device"])):
                    result = _worker_forward(ctx, *args)
                conn.send(("ok", result))
            elif cmd == "forward-state":
                # MTP: args: (input_ids, last_id_only, cpu_logits[, return_row_aux]).
                # Fan-out collective: every rank runs its slice; only rank 0 returns
                # (logits, last_state[, aux]). DFlash aux shards come from every rank.
                with torch.cuda.stream(_compute_stream(ctx["device"])):
                    result = _worker_forward_state(ctx, *args)
                conn.send(("ok", result))
            elif cmd == "set-aux-taps":
                # DFlash: the module indices whose input residual is captured on
                # return_row_aux forwards. Must match on every rank (the capture is
                # collective; a divergent tap set would desync the graph state mode).
                ctx["model"]._dflash_aux_taps = list(args[0])
                conn.send(("ok", None))
            elif cmd == "set-mm-embeddings":
                # Multimodal (vision) indexed embeddings for the active jobs. Published
                # on the model so EVERY prefill forward path picks them up via the
                # embedding module without per-command threading. None clears.
                ctx["model"]._mm_indexed_embeddings = args[0]
                conn.send(("ok", None))
            elif cmd == "load-lora":
                # LoRA on MP (theplan.md §13): every rank loads the adapter onto its
                # own shard (A/B views + embed shard prepared by update_loras).
                from exllamav2.lora import ExLlamaV2Lora
                _dir, _scaling = args
                # Mask buffers must cover the cache's batch capacity; the worker cfg
                # keeps max_batch_size=1 so TP scratch sizing stays unchanged.
                ctx["model"]._lora_mask_cap = ctx["cache"].batch_size
                _lora = ExLlamaV2Lora.from_directory(ctx["model"], _dir, _scaling)
                ctx.setdefault("loras", []).append(_lora)
                conn.send(("ok", len(ctx["loras"])))
            elif cmd == "unload-loras":
                for _l in ctx.get("loras", []):
                    _l.unload()
                ctx["loras"] = []
                conn.send(("ok", None))
            elif cmd == "requant":
                # Per-layer on-demand requant (hot swap): this rank requantizes its
                # OWN shard with the identical spec (never-upcast guard), then
                # releases its captured TP graphs so they recapture at the new weight
                # addresses. Must be called while the model is idle.
                result = ctx["model"].requantize_layers(args)
                conn.send(("ok", result))
            elif cmd == "set-lora-row":
                # Per-cache-row adapter identity (0 = base). The graph replay staging
                # derives the per-row LoRA masks from this on every rank.
                _c = ctx["cache"]
                if not hasattr(_c, "lora_ids"):
                    _c.lora_ids = [0] * _c.batch_size
                _row, _lid = args
                _c.lora_ids[_row] = _lid
                conn.send(("ok", None))
            elif cmd == "head-shard":
                # DFlash: this rank's vocab-parallel lm_head shard (CPU fp16), so the
                # parent can assemble the full head for the drafter's logits GEMM.
                # INT8 head: dequantize the shard for the assembly (cold path).
                m = ctx["model"]
                head = m.modules[m.head_layer_idx]
                hw = head.head_int8_dequant() if getattr(head, "_head_int8", False) \
                    else head.linear.weight
                conn.send(("ok", hw.detach().cpu()))
            elif cmd == "draft-head":
                # Multi-GPU drafter: vocab-shard head + VC allgather. Run on the
                # compute stream (same as the target forward): the gather returns a
                # SHARED cached buffer, so on the default stream it races the target's
                # compute-stream gather (BUG 114 same-stream class) -> garbage draft
                # logits -> acc/round 0. Sync before the pipe send materializes it.
                with torch.cuda.stream(_compute_stream(ctx["device"])):
                    _dh = _worker_draft_head(ctx, args[0])
                    torch.cuda.current_stream().synchronize()
                conn.send(("ok", _dh))
            elif cmd == "head-rows":
                # Multi-GPU drafter sparse rebuild: this rank's rows for global ids.
                conn.send(("ok", _worker_head_rows(ctx, args[0])))
            elif cmd == "load-draft-head":
                # Assistant drafter TP head: load this rank's assistant head shard.
                conn.send(("ok", _worker_load_draft_head(ctx, *args)))
            elif cmd == "draft-head-assist":
                with torch.cuda.stream(_compute_stream(ctx["device"])):
                    _dh = _worker_draft_head_assist(ctx, args[0])
                    torch.cuda.current_stream().synchronize()
                conn.send(("ok", _dh))
            elif cmd == "head-rows-assist":
                conn.send(("ok", _worker_head_rows_assist(ctx, args[0])))
            elif cmd == "draft-xattn":
                conn.send(("ok", _worker_draft_xattn(ctx, *args)))
            elif cmd == "draft-xattn-dist":
                # vLLM-style distributed cross-attn: NCCL broadcast q + local-KV attention
                # + NCCL allreduce partials (rendezvous with the master). Result reaches the
                # master via the allreduce; send a completion ack for the master's recv().
                with torch.cuda.stream(_compute_stream(ctx["device"])):
                    _worker_draft_xattn_dist(ctx, *args)
                conn.send(("ok", None))
            elif cmd == "draft-xattn-graph":
                # Phase 1b: capture/replay this rank's W-step distributed cross-attn graph.
                # Its NCCL broadcast/allreduce rendezvous with the master's draft graph.
                # args: (mode, specs, full_lens, swa_lens, row_map, W, B, nq_global, total_kvh).
                with torch.cuda.stream(_compute_stream(ctx["device"])):
                    _worker_draft_xattn_graph(ctx, *args)
                conn.send(("ok", None))
            elif cmd == "eagle-tp-load":
                # TP-sharded EAGLE drafter: store this rank's weight shard + config,
                # rebuild rope/embed/head locally, allocate head-local own-KV.
                with torch.cuda.stream(_compute_stream(ctx["device"])):
                    _worker_eagle_tp_load(ctx, *args)
                conn.send(("ok", None))
            elif cmd == "eagle-tp-draft":
                # Run the W-step TP draft loop in NCCL lockstep with the master.
                # args: (tok (B,1) CPU, h (B,1,H) CPU, slots list, W).
                with torch.cuda.stream(_compute_stream(ctx["device"])):
                    _worker_eagle_tp_draft(ctx, *args)
                conn.send(("ok", None))
            elif cmd == "eagle-tp-kv":
                # Mirror a master own-KV write into this rank's head-local slice.
                # args: (row, slot0, T, [(k,v,ks,vs) per layer] CPU).
                with torch.cuda.stream(_compute_stream(ctx["device"])):
                    _worker_eagle_tp_kv(ctx, *args)
                conn.send(("ok", None))
            elif cmd == "eagle-tp-kv-check":
                # DEBUG: return this rank's committed own-KV prefix for master comparison.
                n, = args
                ent = ctx["eagle_tp"]
                kv = ent["kv"]
                with torch.inference_mode():
                    if ent["int8_kv"]:
                        out = [(kv["k8"][l][0, :n].detach().cpu(),
                                kv["v8"][l][0, :n].detach().cpu())
                               for l in range(len(kv["k8"]))]
                    else:
                        out = [(kv["k"][l][0, :n].detach().cpu(),
                                kv["v"][l][0, :n].detach().cpu())
                               for l in range(len(kv["k"]))]
                conn.send(("ok", out))
            elif cmd == "kv-ipc":
                # No-shadow graph-safe cross-attn: IPC handles of this rank's source-layer
                # KV buffers so the master can map them and attend in place via P2P.
                # args: (layer_indices). Reply: {layer: (k_handle, v_handle, shape, dtype,
                # i8_handles_or_None)} hex handles.
                from exllamav2.ext import exllamav2_ext as ext_c
                cache = ctx["cache"]
                out = {}
                for li in args[0]:
                    ks = cache.key_states[li] if cache.key_states[li] is not None else None
                    vs = cache.value_states[li] if cache.value_states[li] is not None else None
                    i8 = cache.kv_i8.get(li)
                    ent = {"shape": tuple(ks.shape) if ks is not None else (tuple(i8[0].shape) if i8 else None)}
                    if ks is not None:
                        ent["k"] = ext_c.p2p_ipc_handle(ks).hex()
                        ent["v"] = ext_c.p2p_ipc_handle(vs).hex()
                    if i8 is not None:
                        ent["k8"] = ext_c.p2p_ipc_handle(i8[0]).hex()
                        ent["v8"] = ext_c.p2p_ipc_handle(i8[1]).hex()
                        ent["ks"] = ext_c.p2p_ipc_handle(i8[2]).hex() if i8[2] is not None else None
                        ent["vs"] = ext_c.p2p_ipc_handle(i8[3]).hex() if i8[3] is not None else None
                        # Layout travels with the handles: each side carries its own
                        # precision (packed width + dtype) and scale granularity
                        # (per-group 4-D vs per-head 3-D). The master wraps the peer
                        # pointers with THESE shapes, not the fp16 K/V shape.
                        ent["kshape"] = tuple(i8[0].shape)
                        ent["vshape"] = tuple(i8[1].shape)
                        ent["kdtype"] = str(i8[0].dtype)
                        ent["vdtype"] = str(i8[1].dtype)
                        ent["sshape"] = tuple(i8[2].shape) if i8[2] is not None else None
                        ent["vsshape"] = tuple(i8[3].shape) if i8[3] is not None else None
                    # Unified paged pool: the KV buffers above are ARENAS
                    # (npages, page, kvh, hd); the slot page table maps logical->
                    # physical. Export it so the master's IPC cross-attn reads the
                    # pool in place (batch-row-indexed, refreshed per replay).
                    if getattr(cache, "paged", False):
                        _grp = "swa" if cache.is_swa_layer[li] else "full"
                        _pt = cache.pt_swa_dev if _grp == "swa" else cache.pt_full_dev
                        ent["paged"] = True
                        ent["pt"] = ext_c.p2p_ipc_handle(_pt).hex()
                        ent["ptshape"] = tuple(_pt.shape)
                        ent["npages"] = cache.num_pages_swa if _grp == "swa" else cache.num_pages_full
                    out[li] = ent
                conn.send(("ok", out))
            elif cmd == "rope-tables":
                # MTP drafter on this worker's GPU: lend the parent our RoPE tables
                # (CUDA IPC, zero-copy). They stay alive in this rank's persistent
                # device context; the parent caches the mapped tensors in a shim.
                m = ctx["model"]
                dc = m.get_device_context(ctx["rank"], scratch = False)
                conn.send(("ok", (dc.sin, dc.cos)))
            elif cmd == "set-seqlen":
                # MTP: distributed rewind. All ranks must move current_seq_len together
                # (the SWA ring shift is a deterministic function of it -- BUG 94).
                _c = ctx["cache"]
                _n = args[0]
                # Hybrid GDN/PLE recurrent state: restore the staged accepted prefix
                # (verify wrote state for rejected rows too). Full reset zeroes it.
                if hasattr(_c, "gdn_staging"):
                    if _n == 0:
                        _c.reset()
                    elif getattr(_c, "gdn_stage", None) or getattr(_c, "ple_stage", None):
                        ctx["model"].gdn_rewind_to(_c, _n)
                _c.current_seq_len = _n
                if _n == 0:
                    _c.window_beg = 0   # full reset (new sequence)
                if getattr(_c, "paged", False):
                    # Paged: rewind the slot's logical frontier (pages stay owned for
                    # re-extension); a full reset unbinds the lineage and frees pages.
                    if _n == 0:
                        _c.reset()
                    else:
                        _c.truncate(0, _n)
                conn.send(("ok", None))
            elif cmd == "reset-cache":
                # MTP validation: zero current_seq_len + window_beg on this rank.
                # Hybrid: reset() also zeroes the GDN/PLE recurrent state -- without
                # it the next prefill would start from the previous job's state.
                _c = ctx["cache"]
                if hasattr(_c, "gdn_staging"):
                    _c.reset()
                if getattr(_c, "paged", False):
                    _c.reset()   # unbind all lineages, free pages (cross-tenant zero on realloc)
                _c.current_seq_len = 0
                _c.window_beg = 0
                conn.send(("ok", None))
            elif cmd == "kv-slice":
                # MTP: return this rank's K/V rows [start:end] of one layer (the parent
                # joins the four ranks' slices along the kv-head axis).
                conn.send(("ok", _worker_kv_slice(ctx, *args)))
            elif cmd == "i8-stage-begin":
                # INT8-primary batch prefill: open the fp16 staging for one row
                # (the scheduler owns the lifecycle around its chunk loop). The
                # batched-prefill form passes row=None plus the prefilling rows so
                # every rank opens the same per-row lazy staging as the serial path.
                row, needed = args[0], args[1]
                rows = args[2] if len(args) > 2 else None
                ctx["cache"].begin_prefill_staging(needed, row = row, rows = rows)
                conn.send(("ok", None))
            elif cmd == "i8-stage-end":
                ctx["cache"].end_prefill_staging(row = args[0])
                conn.send(("ok", None))
            elif cmd == "kv-pack":
                # MTP gather batching: both drafter source layers' K/V deltas packed
                # into one pinned CPU tensor (see _worker_kv_pack).
                conn.send(("ok", _worker_kv_pack(ctx, *args)))
            elif cmd == "ring-snapshot":
                # Prompt-boundary prompt cache: save this rank's SWA ring + bookkeeping.
                ctx["ring_backup"] = _clone_swa_ring(ctx["cache"])
                ctx["ring_backup_wb"] = ctx["cache"].window_beg
                if getattr(ctx["cache"], "gdn_conv_states", None):
                    ctx.setdefault("gdn_backup_rows", {})[0] = (
                        ctx["cache"].current_seq_len,
                        _clone_gdn_snapshot(ctx["cache"], 0))
                conn.send(("ok", None))
            elif cmd == "ring-restore":
                # Restore the saved ring and rewind to the snapshot position. Exact:
                # the ring content IS the state the original prefill left at that
                # position -- no recompute (SWA K/V cannot be recomputed from a
                # truncated start: attention windows would regress to the sequence
                # start). Full-layer K/V above the position is ignored via seq_len.
                _restore_swa_ring(ctx["cache"], ctx["ring_backup"], args,
                                  ctx["ring_backup_wb"])
                conn.send(("ok", None))
            elif cmd == "forward-batch":
                # Multi-batch graphed step: (input_ids, seq_lens, window_begs, row_map,
                # last_id_only, graph_verify, return_row_states). The per-row lists are
                # the master's authoritative bookkeeping; the ring prep inside
                # forward_tp_batch mutates window_begs identically on every rank.
                with torch.cuda.stream(_compute_stream(ctx["device"])):
                    result = _worker_forward_batch(ctx, *args)
                conn.send(("ok", result))
            elif cmd == "forward-row":
                # Eager prefill chunk into ONE cache row (row view): (row, input_ids,
                # last_id_only, preprocess_only).
                result = _worker_forward_row(ctx, *args)
                conn.send(("ok", result))
            elif cmd == "forward-prefill-batch":
                # Eager BATCHED PREFILL across B>1 rows: (input_ids, seq_lens,
                # window_begs, row_map, return_row_states, preprocess_only, last_id_only).
                # BUG 114 same-stream contract: gather_residual shares cached collective
                # buffers; run on the compute/TP stream like forward-batch.
                with torch.cuda.stream(_compute_stream(ctx["device"])):
                    result = _worker_forward_prefill_batch(ctx, *args)
                conn.send(("ok", result))
            elif cmd == "forward-state-row":
                # Solo decode-shaped forward on one row returning (logits, last_state):
                # (row, input_ids, last_id_only). MTP heal / recommit fallback.
                result = _worker_forward_state_row(ctx, *args)
                conn.send(("ok", result))
            elif cmd == "forward-row-states":
                # Eager prefill chunk returning (logits, per-position row_states):
                # (row, input_ids). Built-in MTP drafter prefill state source.
                # BUG 114 same-stream contract: the seqpar gather_residual that
                # reassembles the row states returns a SHARED cached _gather_nccl
                # buffer; it must run on the compute/TP stream like forward-batch,
                # not the legacy default stream (races the workers' collectives ->
                # corrupted prefill states -> EAGLE drafter collapse).
                with torch.cuda.stream(_compute_stream(ctx["device"])):
                    result = _worker_forward_row_states(ctx, *args)
                conn.send(("ok", result))
            elif cmd == "set-seqlens":
                # Distributed per-row rewind: replace the whole seq_lens list.
                # Hybrid GDN: restore each slot's recurrent state to its accepted
                # prefix from the batched verify staging (full layers: bookkeeping only).
                _c = ctx["cache"]
                if hasattr(_c, "gdn_staging") and getattr(_c, "gdn_staging", False):
                    ctx["model"].gdn_rewind_to_rows(_c, args[0])
                _c.seq_lens[:] = args[0]
                conn.send(("ok", None))
            elif cmd == "set-seqlen-row":
                ctx["cache"].seq_lens[args[0]] = args[1]
                conn.send(("ok", None))
            elif cmd == "gdn-trim":
                # Job-end hybrid overshoot trim: rewind the scalar GDN state to n
                # using the LAST verify window (bookkeeping preserved, flag re-armed).
                _c = ctx["cache"]
                if getattr(_c, "gdn_stage", None) and _c.gdn_stage_len > 0:
                    _c.gdn_staging = True
                    ctx["model"].gdn_rewind_to(_c, args[0])
                _c.current_seq_len = args[0]
                conn.send(("ok", None))
            elif cmd == "gdn-trim-row":
                _c = ctx["cache"]
                _r, _n = args
                if getattr(_c, "gdn_stage", None) and _c.gdn_stage_len > 0:
                    _sl = list(_c.seq_lens)
                    _sl[_r] = _n
                    _c.gdn_staging = True
                    ctx["model"].gdn_rewind_to_rows(_c, _sl)
                _c.seq_lens[_r] = _n
                conn.send(("ok", None))
            elif cmd == "reset-row":
                # Full reset of ONE slot (new lineage): position + ring origin zeroed.
                # Ring content beyond the (zero) valid prefix is never read.
                _c = ctx["cache"]
                _c.seq_lens[args[0]] = 0
                _c.window_begs[args[0]] = 0
                # Hybrid GDN: the recurrent state is destructive -- a reused row
                # MUST start from zero state, not the previous lineage's frontier.
                if getattr(_c, "gdn_conv_states", None):
                    _reset_gdn_row(_c, args[0])
                if getattr(_c, "paged", False):
                    _c.reset_slot(args[0])   # unbind lineage, free pages
                conn.send(("ok", None))
            elif cmd == "truncate-row":
                # Partial prefix reuse: rewind ONE slot to position p (>= its ring
                # origin). K/V beyond p is ignored until overwritten -- full layers
                # by seq_len, SWA by the ring fill. No copies, no ring shift.
                r, p = args
                assert p >= ctx["cache"].window_begs[r]
                ctx["cache"].seq_lens[r] = p
                if getattr(ctx["cache"], "paged", False):
                    ctx["cache"].truncate(r, p)
                conn.send(("ok", None))
            elif cmd == "pool-identity":
                # Unified pool: scheduler sets the slot's tenant identity (salt/lora)
                # + lineage ids before admission, so the bind tags pages correctly.
                r, salt, lora_id, ids = args
                if getattr(ctx["cache"], "paged", False):
                    ctx["cache"].set_slot_identity(r, salt, lora_id, ids)
                conn.send(("ok", None))
            elif cmd == "clone-row":
                # Shared-prefix prompt cache: copy src row's committed K/V state at
                # position p into dst row -- full layers [0, p), SWA ring prefix
                # [0, p - window_begs[src]) at the SAME ring origin. A physical copy
                # (slots never share live K/V). Bookkeeping adopts the source's origin.
                src, dst, p = args
                cache = ctx["cache"]
                wb = cache.window_begs[src]
                n = p - wb
                _i8c = getattr(cache, "kv_i8", {})
                _is_swa_c = getattr(cache, "is_swa_layer", None)
                with torch.inference_mode():
                    for l in range(len(cache.key_states)):
                        if l in _i8c:
                            continue
                        kc, vc = cache.key_states[l], cache.value_states[l]
                        if kc is None:
                            continue
                        if kc.shape[1] == getattr(cache, "kv_state_size", 0):
                            kc[dst, :n].copy_(kc[src, :n])
                            vc[dst, :n].copy_(vc[src, :n])
                        else:
                            kc[dst, :p].copy_(kc[src, :p])
                            vc[dst, :p].copy_(vc[src, :p])
                    # Quantized primary: the packed tensors ARE the KV -- copy them
                    # (and their scales) directly at each side's own precision. SWA
                    # rings copy their valid ring prefix, full layers [0, p).
                    for l, pair in _i8c.items():
                        rows = n if (_is_swa_c is not None and _is_swa_c[l]) else p
                        for t in pair:
                            if t is not None:
                                t[dst, :rows].copy_(t[src, :rows])
                cache.seq_lens[dst] = p
                cache.window_begs[dst] = wb
                if getattr(cache, "gdn_conv_states", None):
                    snap = ctx.get("gdn_backup_rows", {}).get(src)
                    assert snap is not None and snap[0] == p, \
                        "hybrid clone: no GDN prompt-boundary snapshot at clone position"
                    _restore_gdn_snapshot(cache, dst, snap[1])
                _requant_shadow_row(cache, dst, p)
                conn.send(("ok", None))
            elif cmd == "kv-pack-batch":
                # Multi-batch MTP gather: per-row deltas of both drafter source layers,
                # packed into one pinned CPU tensor (see _worker_kv_pack_batch).
                conn.send(("ok", _worker_kv_pack_batch(ctx, *args)))
            elif cmd == "ring-snapshot-row":
                # Per-slot prompt-boundary ring snapshot (pinned CPU, row-scoped).
                r = args[0]
                backups = ctx.setdefault("ring_backup_rows", {})
                backups[r] = _clone_swa_ring(ctx["cache"].row_view(r))
                ctx.setdefault("ring_backup_rows_wb", {})[r] = ctx["cache"].window_begs[r]
                # Hybrid: the GDN recurrent state at the prompt boundary is the
                # only restorable state below the row's frontier -- snapshot it
                # for cross-slot clones (the SWA ring is empty on hybrids).
                if getattr(ctx["cache"], "gdn_conv_states", None):
                    ctx.setdefault("gdn_backup_rows", {})[r] = (
                        ctx["cache"].seq_lens[r],
                        _clone_gdn_snapshot(ctx["cache"], r))
                conn.send(("ok", None))
            elif cmd == "ring-restore-row":
                r, seq = args
                _restore_swa_ring(ctx["cache"].row_view(r),
                                  ctx["ring_backup_rows"][r], seq,
                                  ctx["ring_backup_rows_wb"][r])
                conn.send(("ok", None))
            elif cmd == "offload-row":
                # Prompt-cache RAM offload: D2H this rank's slice of ONE idle row
                # into worker-local host storage (the KV never crosses the pipe --
                # each rank keeps its own slice; the parent stores only metadata +
                # its own master slice + the MTP shadow). The row's prompt-boundary
                # ring snapshot, if any, is re-keyed to the entry id (zero-copy).
                # args: (row, pos, wb, entry_id). Reply: (meta, nbytes, snap_bytes)
                # or None when host allocation fails (parent skips the offload).
                row, pos, wb, entry_id = args
                try:
                    # MTP bandwidth priority: background offload D2H runs on a
                    # LOW-priority CUDA stream so it yields to MTP draft/verify
                    # compute + gather/P2P/NCCL collectives when they overlap (the
                    # eviction is background; the decode round is latency-critical).
                    _os = _offload_stream(ctx["device"])
                    with torch.cuda.stream(_os):
                        flat, meta = _pack_row_offload(ctx, row, pos, wb)
                    _os.synchronize()
                    # PAGEABLE storage. A pinned .clone() stays page-locked:
                    # unswappable, and torch's caching host allocator retains freed
                    # pinned blocks, so cap eviction never returns RAM to the OS.
                    # A near-full pinned store + one post-prefill ring snapshot
                    # OOM-killed this worker (2026-11-26 server.log) -> EOFError ->
                    # BrokenPipe FATAL cascade. Pageable frees munmap back to the OS.
                    store = torch.empty(flat.shape, dtype = flat.dtype)
                    store.copy_(flat)
                    del flat
                except Exception as _e:
                    if os.environ.get("EXL2_OFFLOAD_DEBUG", "0") == "1":
                        # NOTE: no inner `import traceback` here -- it would make
                        # `traceback` function-local and UnboundLocalError the
                        # worker error handler below (module import at top covers it).
                        print(f"[offload-dbg] row {row} WORKER PACK FAILED "
                              f"(dev {ctx['device']}): {type(_e).__name__}: {_e}\n"
                              f"{traceback.format_exc()}", flush=True)
                    conn.send(("ok", None))
                    continue
                ctx.setdefault("cold_bundles", {})[entry_id] = (store, meta)
                snap_bytes = _detach_ring_snapshot(ctx, row, entry_id)
                snap_bytes += _detach_gdn_snapshot(ctx, row, entry_id)
                conn.send(("ok", (meta, store.numel() * store.element_size(), snap_bytes)))
            elif cmd == "restore-row":
                # H2D a stored offload bundle back into ONE idle row, truncated to
                # position p (>= the bundle's ring origin). args:
                # (row, entry_id, p, wb, attach_snapshot). The bundle's meta carries
                # the ORIGINAL packed shapes; only the [0, p) / [0, p - wb) prefixes
                # are copied (the rest of the row is unread until overwritten).
                row, entry_id, p, wb, attach_snapshot = args
                store, meta = ctx["cold_bundles"][entry_id]
                _restore_row_offload(ctx["cache"], row, store, meta, p, wb,
                                     entry_id=entry_id)
                _requant_shadow_row(ctx["cache"], row, p)
                if attach_snapshot:
                    _attach_ring_snapshot(ctx, row, entry_id)
                    gsnap = ctx.get("gdn_backup_cold", {}).pop(entry_id, None)
                    if gsnap is not None:
                        ctx.setdefault("gdn_backup_rows", {})[row] = gsnap
                conn.send(("ok", None))
            elif cmd == "gdn-restore-row":
                # Hybrid prompt-boundary restore: copy the row's GDN snapshot back
                # into the live recurrent state; K/V above seq is ignored via seq_lens.
                r, seq = args
                snap = ctx.get("gdn_backup_rows", {}).get(r)
                assert snap is not None and snap[0] == seq, \
                    "gdn-restore-row: no snapshot at the requested boundary"
                _restore_gdn_snapshot(ctx["cache"], r, snap[1])
                ctx["cache"].seq_lens[r] = seq
                if ctx["cache"].batch_size == 1:
                    ctx["cache"].current_seq_len = seq
                conn.send(("ok", None))
            elif cmd == "drop-cold-bundle":
                # Free one offloaded lineage's worker-local storage + detached ring
                # snapshot (RAM-cap eviction / entry consumed by a full restore).
                entry_id = args[0]
                ctx.get("cold_bundles", {}).pop(entry_id, None)
                ctx.get("ring_backup_cold", {}).pop(entry_id, None)
                ctx.get("gdn_backup_cold", {}).pop(entry_id, None)
                conn.send(("ok", None))
            elif cmd == "disk-save-cold-bundle":
                # Prompt-cache DISK tier: serialize this rank's cold storage (flat
                # K/V + detached ring/GDN snapshots) to its OWN shard file. All
                # ranks write in parallel (batched large writes); the KV never
                # crosses the pipe. Storage stays in RAM until the parent drops it
                # after a successful save. args: (entry_id, path).
                # Reply: ("ok", file_bytes) or ("ok", None) on failure.
                entry_id, path = args
                try:
                    store, meta = ctx["cold_bundles"][entry_id]
                    payload = {
                        "store": store, "meta": meta,
                        "ring": ctx.get("ring_backup_cold", {}).get(entry_id),
                        "gdn": ctx.get("gdn_backup_cold", {}).get(entry_id),
                    }
                    tmp = path + ".tmp"
                    torch.save(payload, tmp)
                    os.replace(tmp, path)
                    conn.send(("ok", os.path.getsize(path)))
                except Exception:
                    try:
                        os.remove(path + ".tmp")
                    except Exception:
                        pass
                    conn.send(("ok", None))
            elif cmd == "disk-load-cold-bundle":
                # Read this rank's shard file back into cold storage (one big
                # sequential read per tensor; ranks read in parallel). The normal
                # restore-row command then H2Ds it like a RAM-tier bundle.
                # args: (entry_id, path). Reply: ("ok", True) / ("ok", None).
                entry_id, path = args
                try:
                    payload = torch.load(path, map_location = "cpu", weights_only = True)
                    ctx.setdefault("cold_bundles", {})[entry_id] = \
                        (payload["store"], payload["meta"])
                    if payload.get("ring") is not None:
                        ctx.setdefault("ring_backup_cold", {})[entry_id] = payload["ring"]
                    if payload.get("gdn") is not None:
                        ctx.setdefault("gdn_backup_cold", {})[entry_id] = payload["gdn"]
                    conn.send(("ok", True))
                except Exception:
                    conn.send(("ok", None))
            elif cmd == "dflash-tp-load":
                with torch.cuda.stream(_compute_stream(ctx["device"])):
                    _worker_dflash_tp_load(ctx, *args)
                conn.send(("ok", None))
            elif cmd == "dflash-tp-draft":
                with torch.cuda.stream(_compute_stream(ctx["device"])):
                    _worker_dflash_tp_draft(ctx, *args)
                conn.send(("ok", None))
            elif cmd == "dflash-tp-feed":
                with torch.cuda.stream(_compute_stream(ctx["device"])):
                    _worker_dflash_tp_feed(ctx, *args)
                conn.send(("ok", None))
            elif cmd == "dflash-tp-clone":
                with torch.cuda.stream(_compute_stream(ctx["device"])):
                    _worker_dflash_tp_clone(ctx, *args)
                conn.send(("ok", None))
            elif cmd == "dflash-tp-export":
                with torch.cuda.stream(_compute_stream(ctx["device"])):
                    out = _worker_dflash_tp_export(ctx, *args)
                conn.send(("ok", out))
            elif cmd == "dflash-tp-import":
                with torch.cuda.stream(_compute_stream(ctx["device"])):
                    _worker_dflash_tp_import(ctx, *args)
                conn.send(("ok", None))
            elif cmd == "dflash-tp-reset":
                _worker_dflash_tp_reset(ctx, *args)
                conn.send(("ok", None))
            elif cmd == "dflash-tp-trim":
                _worker_dflash_tp_trim(ctx, *args)
                conn.send(("ok", None))
            elif cmd == "sync":
                torch.cuda.synchronize()
                conn.send(("ok", None))
            elif cmd == "barrier":
                dist.barrier()
                conn.send(("ok", None))
            elif cmd == "exec":
                fn, a = args
                conn.send(("ok", fn(ctx, *a)))
            else:
                conn.send(("error", "unknown command " + str(cmd)))
        except Exception as e:
            # BUG 74: also write to stderr. The parent is usually blocked in a collective
            # waiting for this rank, so it never reads the pipe reply -- without this the
            # traceback is lost and the run just hangs.
            tb = "".join(traceback.format_exception(e))
            sys.stderr.write("[rank%d] worker error:\n%s\n" % (rank, tb))
            sys.stderr.flush()
            # Crash breadcrumbs: the CUDA fault is async/sticky, so the traceback above
            # only shows where it surfaced. Dump the recent stage trail to localize the
            # kernel that actually faulted (see exllamav2/crash_debug.py).
            try:
                from exllamav2 import crash_debug
                crash_debug.dump(e, header="worker command '%s' failed" % cmd)
            except Exception:
                pass
            conn.send(("error", tb))


def _worker_forward_state(ctx, input_ids, last_id_only, cpu_logits, return_row_aux = False):
    """
    MTP: one forward that ALSO returns the pre-final-norm hidden state.

    Only rank 0 (the master, which owns lm_head) returns a value; the other ranks
    run the same collective and return None.

    Change98: single-token state requests (the MTP bonus commit) now RUN through the
    CUDA-graph path -- the bonus graph copies the pre-final-norm state into a static
    buffer inside the capture. The returned state/logits are that runner's static
    buffers: callers must consume (copy / serialize) them before the next replay.
    Multi-token state requests (prefill) still take the eager path.

    DFlash (return_row_aux): also return the per-row aux states (the target-layer
    residual taps, concatenated). Prefill is seqpar-sharded, so EVERY rank returns
    its (rows, n_features * hidden_local) shard on CPU and the parent joins them;
    a full-width step (decode_repl) returns rank 0's (rows, n_features * hidden)
    only. The return is (logits, state, aux) on rank 0, aux-or-None on workers.
    """
    model = ctx["model"]
    cache = ctx["cache"]
    dev = ctx["device"]
    if input_ids.device.index != dev:
        input_ids = input_ids.to(dev)
    r = model.forward(input_ids, cache = cache, last_id_only = last_id_only,
                      return_last_state = True, cpu_logits = cpu_logits,
                      return_row_aux = return_row_aux)
    if r is None:
        return None
    if return_row_aux:
        logits, state, aux = r
        aux = aux[0].detach().cpu() if aux is not None else None
        if ctx["rank"] != 0:
            return _aux_shard_or_none(model, aux)
        return (logits, state, aux)
    if isinstance(r, tuple):
        logits, state = r
    else:
        logits, state = r, None
    if ctx["rank"] != 0:
        return None
    return (logits, state)


def _aux_shard_or_none(model, aux):
    """DFlash pipe protocol: a worker pipes its aux shard only when the states are
    seqpar-sharded (width < n_features * hidden). Full-width steps (decode_repl
    verify) are rank-0-only -- workers return None and the parent uses rank 0's."""
    if aux is None:
        return None
    full_w = len(model._dflash_aux_taps) * model.config.hidden_size
    return aux if aux.shape[-1] < full_w else None


def _join_aux(aux0, worker_auxes, n_features, hidden_size):
    """Join the ranks' DFlash aux shards into (rows, n_features * hidden).

    Each rank's tensor is (rows, n_features * hidden_local): the concat of its
    per-tap hidden shards. Viewing as (rows, n_features, hidden_local) and
    concatenating along dim 2 in RANK order reconstructs every tap's full hidden
    state (the RS split assigns contiguous rank-ordered ranges, set_split).
    Full-width rank-0 states (all workers None) pass through unchanged.
    """
    full_w = n_features * hidden_size
    if all(a is None for a in worker_auxes):
        assert aux0.shape[-1] == full_w, \
            f"DFlash aux: rank-0 width {aux0.shape[-1]} != full {full_w}"
        return aux0
    parts = [aux0] + list(worker_auxes)
    rows = aux0.shape[0]
    shards = [p.view(rows, n_features, p.shape[-1] // n_features) for p in parts]
    full = torch.cat(shards, dim = 2)
    assert full.shape[2] == hidden_size, \
        f"DFlash aux shard join width {full.shape[2]} != hidden {hidden_size}"
    return full.reshape(rows, full_w)


def _worker_draft_head(ctx, hidden):
    """Multi-GPU drafter: raw vocab-shard head GEMV + VC allgather -> full logits.
    Every rank participates (symmetric NCCL, same contract as the target head
    forward); the assembled logits slice off head padding. RAW GEMV (no headnorm)
    -- the drafter feeds already-normed hidden, matching its old full-head GEMV."""
    model = ctx["model"]
    head = model.modules[model.head_layer_idx]
    # The gather's cached padded buffer is an inference tensor (created under the
    # loader/forward InferenceMode); the command handler runs outside it, so wrap.
    with torch.inference_mode():
        h = hidden.to(ctx["device"])
        # Use the target head's OWN forward -- the exact path that produces the
        # serving output logits (fp16/INT8 matmul + bias + prescale + LoRA-head
        # select + vocab-parallel allgather). The previous manual reimplementation
        # (matmul(get_weight_tensor_dq) + bias + prescale + _gather_nccl) diverged
        # from the target's logits under mtp_tp -> every draft argmax wrong ->
        # acc/round 0.000. head.forward is symmetric on every rank (same collective
        # contract) and is the ground truth, so draft logits == target logits.
        full = head.forward(h)
        full = full.reshape(-1, full.shape[-1])
        return full[:, :model.config.vocab_size].contiguous()


def _worker_head_rows(ctx, ids):
    """Multi-GPU drafter sparse rebuild: this rank's head rows for the global vocab
    ids in its VC range. Returns (global_ids, rows) on CPU."""
    from exllamav2.tensor_p import BROADCAST_VC
    model = ctx["model"]
    head = model.modules[model.head_layer_idx]
    a = b = 0
    for d, aa, bb in model.tp_context.get_split(BROADCAST_VC):
        if d == ctx["rank"]:
            a, b = aa, bb
            break
    w = head.linear.weight
    ids = ids.to("cpu").long()
    gids = ids[(ids >= a) & (ids < b)]
    with torch.inference_mode():
        idx = (gids - a).to(w.device)
        if getattr(head, "_head_int8", False):
            # Sparse rebuild reads fp16 rows: dequantize ONLY the selected rows.
            # head_int8 is PER-GROUP(128) (e07e39f): _w8_scale is (N, K/group), so
            # each scale must be expanded across its 128-wide input slice. The old
            # per-row unsqueeze(1) broadcast group-0's scale over the whole row,
            # corrupting the sparse subset under TP + head_int8. INT4 heads store
            # packed nibbles (N, K/2) -> unpack via the shared dequant.
            g = head._head_int8_group
            if getattr(head, "_head_bits", 8) == 6:
                from exllamav2.weight_quant import dequant_q6
                rows = dequant_q6(w[idx], head._w8_scale[idx], g).detach().cpu()
            elif getattr(head, "_head_bits", 8) == 4:
                from exllamav2.weight_quant import dequant_int4
                rows = dequant_int4(w[idx], head._w8_scale[idx], g).detach().cpu()
            else:
                rows = (w[idx].half()
                        * head._w8_scale[idx].repeat_interleave(g, dim=1)).detach().cpu()
        else:
            rows = w[idx].detach().cpu()
    return (gids, rows)


_COMPUTE_STREAMS = {}


def _compute_stream(dev):
    """High-priority CUDA stream for MTP/decode forward compute (verify, draft,
    base decode), so it wins GPU/copy scheduling over background offload (low
    priority) and other best-effort work. Cached per device. The whole forward
    runs on this one stream (graph replay + P2P collectives included) so epochs
    stay consistent."""
    s = _COMPUTE_STREAMS.get(dev)
    if s is None:
        try:
            _lo, hi = torch.cuda.get_stream_priority_range()
        except Exception:
            hi = -1
        s = torch.cuda.Stream(device=dev, priority=hi)
        _COMPUTE_STREAMS[dev] = s
    return s


_OFFLOAD_STREAMS = {}


def _offload_stream(dev):
    """Low-priority CUDA stream for background prompt-cache offload D2H, so MTP
    draft/verify compute + collectives (default/higher priority) win PCIe/copy
    scheduling when they overlap. Cached per device."""
    s = _OFFLOAD_STREAMS.get(dev)
    if s is None:
        try:
            lo, _hi = torch.cuda.get_stream_priority_range()
        except Exception:
            lo = 0
        s = torch.cuda.Stream(device=dev, priority=lo)
        _OFFLOAD_STREAMS[dev] = s
    return s


def _draft_head_shard_from_ckpt(draft_dir, a, b):
    """Load assistant head rows [a:b) (VC range) from the draft checkpoint, zero-padded
    to the split width (b-a) so the VC allgather widths match the target head's."""
    from safetensors import safe_open
    st_path = os.path.join(draft_dir, "model.safetensors")
    if not os.path.exists(st_path):
        cands = sorted(f for f in os.listdir(draft_dir) if f.endswith(".safetensors"))
        st_path = os.path.join(draft_dir, cands[0])
    with safe_open(st_path, framework="pt") as f:
        key = "model.embed_tokens.weight" if "model.embed_tokens.weight" in f.keys() \
            else next(k for k in f.keys() if k.endswith("embed_tokens.weight"))
        full = f.get_tensor(key)
    rows = full[a:min(b, full.shape[0])].to(torch.half)
    if rows.shape[0] < b - a:
        rows = torch.nn.functional.pad(rows, (0, 0, 0, (b - a) - rows.shape[0]))
    return rows.contiguous()


def _worker_load_draft_head(ctx, draft_dir):
    from exllamav2.tensor_p import BROADCAST_VC
    model = ctx["model"]
    a = b = 0
    for d, aa, bb in model.tp_context.get_split(BROADCAST_VC):
        if d == ctx["rank"]:
            a, b = aa, bb
            break
    ctx["draft_head_shard"] = _draft_head_shard_from_ckpt(draft_dir, a, b).to(ctx["device"])
    ctx["draft_head_a"] = a
    return None


def _worker_draft_head_assist(ctx, hidden):
    """Assistant drafter distributed head: raw shard GEMV (assistant-hidden dim) + VC
    allgather. Reads this rank's assistant head shard (ctx['draft_head_shard'])."""
    from exllamav2.tensor_p import BROADCAST_VC
    model = ctx["model"]
    w = ctx["draft_head_shard"]
    with torch.inference_mode():
        h = hidden.to(w.device)
        shard = h @ w.t()
        full = model.tp_context._gather_nccl(shard.view(-1, shard.shape[-1]), BROADCAST_VC, 1, tag = 3)
        full = full.view(shard.shape[0], -1)
        return full[:, :model.config.vocab_size].contiguous()


def _worker_head_rows_assist(ctx, ids):
    w = ctx["draft_head_shard"]
    a = ctx["draft_head_a"]
    b = a + w.shape[0]
    ids = ids.to("cpu").long()
    gids = ids[(ids >= a) & (ids < b)]
    with torch.inference_mode():
        rows = w[(gids - a).to(w.device)].detach().cpu()
    return (gids, rows)


def _worker_draft_xattn(ctx, q, layer_idx, kv_lens, window_left, nq_global, total_kvh, row_map):
    """No-shadow distributed drafter cross-attention: this rank attends its NATIVE
    target-cache KV slice (no gathered shadow) for the query-head group belonging to
    its kv-head shard, returns the partial output (B, nq_local, hd) on CPU. The master
    concatenates rank partials along the head axis. q is (B, nq_global, hd), RoPE'd."""
    from exllamav2 import attn_backend
    from exllamav2.ext import exllamav2_ext as ext_c, none_tensor
    from exllamav2.cache import kv_i8_group
    cache = ctx["cache"]; rank = ctx["rank"]; dev = ctx["device"]
    q = q.to(dev)
    B, _, hd = q.shape
    i8 = layer_idx in getattr(cache, "kv_i8", {})
    if i8:
        ki, vi, ks, vs = cache.kv_i8[layer_idx]
        kvh_local = ki.shape[2]; depth = ki.shape[1]
    else:
        kvh_local = cache.key_states[layer_idx].shape[2]; depth = cache.key_states[layer_idx].shape[1]
    kv_start = rank * kvh_local
    g = nq_global // total_kvh
    q_loc = q[:, kv_start * g:(kv_start + kvh_local) * g, :].contiguous()
    nq_loc = q_loc.shape[1]
    splits = max(8, min(256, depth // 512))
    outs = []
    with torch.inference_mode():
        for b in range(B):
            r = int(row_map[b]) if row_map is not None else b
            kl = max(1, int(kv_lens[b]))
            if i8:
                o = torch.empty(1, nq_loc, hd, device=dev, dtype=torch.half)
                kvl = torch.tensor([kl], dtype=torch.int32, device=dev)
                po = torch.empty(1, splits, nq_loc, hd, device=dev, dtype=torch.float32)
                pl = torch.empty(1, splits, nq_loc, 2, device=dev, dtype=torch.float32)
                _kv_attn_slice(q_loc[b:b + 1], ki[r:r + 1], vi[r:r + 1],
                               ks[r:r + 1] if ks is not None else None,
                               vs[r:r + 1] if vs is not None else None,
                               o, po, pl, kvl, 1, nq_loc, kvh_local, splits, hd,
                               window=max(0, window_left))
                outs.append(o[0])
            else:
                k = cache.key_states[layer_idx][r, :kl]
                v = cache.value_states[layer_idx][r, :kl]
                if attn_backend.has_flashinfer:
                    import flashinfer
                    o = flashinfer.single_decode_with_kv_cache(
                        q_loc[b], k, v, kv_layout="NHD", pos_encoding_mode="NONE",
                        window_left=window_left, sm_scale=1.0)
                else:
                    nqv, hdv = q_loc[b].shape
                    gg = nqv // kvh_local
                    qg = q_loc[b].view(kvh_local, gg, hdv).float()
                    kf = k.permute(1, 0, 2).float(); vf = v.permute(1, 0, 2).float()
                    sc = torch.bmm(qg, kf.transpose(-1, -2))
                    S = k.shape[0]
                    if 0 <= window_left < S - 1:
                        sc[:, :, :S - (window_left + 1)] = float("-inf")
                    o = torch.bmm(torch.softmax(sc, dim=-1), vf).reshape(nqv, hdv).to(q_loc.dtype)
                outs.append(o)
    return torch.stack(outs).detach().cpu()


def _worker_draft_xattn_dist(ctx, q, layer_idx, kv_lens, window_left, row_map,
                             nq_global, total_kvh, B):
    """vLLM-style distributed drafter cross-attn (graph-safe). NCCL broadcast q from the
    master; each rank attends its LOCAL target-KV head shard at HBM bandwidth (NO peer KV
    over P2P), writes its partial into a zero-padded full-head-width buffer, and NCCL
    allreduce SUM combines the ranks. Only q and the (B, nq_global, hd) partial cross the
    wire -- the KV never moves. Mirrors forward_batch's master+worker same-function NCCL
    lockstep so it captures into per-rank graphs. q is (B, nq_global, hd) RoPE'd; workers
    pass a same-shaped receive buffer. Returns the combined (B, nq_global, hd) on dev."""
    import torch.distributed as dist
    from exllamav2 import attn_backend
    from exllamav2.ext import exllamav2_ext as ext_c, none_tensor
    from exllamav2.cache import kv_i8_group
    cache = ctx["cache"]; rank = ctx["rank"]; dev = ctx["device"]
    q = q.to(dev)
    _nccl = dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1
    if _nccl:
        dist.broadcast(q, src=0, group=ctx["draft_group"])
    Bq, _, hd = q.shape
    # This rank's kv-head range from the per-layer geometry split (uneven-safe; the old
    # rank*kvh_local assumed uniform shards and mis-partitioned the query on 3/5 GPUs).
    geo = ctx["cfg"].get_layer_attn_geometry(layer_idx)
    split = ctx["model"].tp_context.geometry_splits[geo]["kv"][0]
    a = b = 0
    for d, aa, bb in split:
        if d == rank:
            a, b = aa, bb
            break
    kvh_local = b - a
    g = nq_global // total_kvh
    out = torch.zeros(Bq, nq_global, hd, device=dev, dtype=torch.half)
    if kvh_local > 0:
        i8 = layer_idx in getattr(cache, "kv_i8", {})
        _paged = getattr(cache, "paged", False)
        if _paged:
            _grp = "swa" if cache.is_swa_layer[layer_idx] else "full"
            _pt_buf = cache.pt_swa_dev if _grp == "swa" else cache.pt_full_dev
            depth = cache._arena_depth(_grp)
        elif i8:
            ki, vi, ks, vs = cache.kv_i8[layer_idx]
            depth = ki.shape[1]
        else:
            depth = cache.key_states[layer_idx].shape[1]
        if i8:
            ki, vi, ks, vs = cache.kv_i8[layer_idx]
        q_loc = q[:, a * g:b * g, :].contiguous()
        nq_loc = q_loc.shape[1]
        splits = max(8, min(256, depth // 512))
        with torch.inference_mode():
            for bb2 in range(Bq):
                r = int(row_map[bb2]) if row_map is not None else bb2
                kl = max(1, int(kv_lens[bb2]))
                if i8:
                    o = torch.empty(1, nq_loc, hd, device=dev, dtype=torch.half)
                    kvl = torch.tensor([kl], dtype=torch.int32, device=dev)
                    po = torch.empty(1, splits, nq_loc, hd, device=dev, dtype=torch.float32)
                    pl = torch.empty(1, splits, nq_loc, 2, device=dev, dtype=torch.float32)
                    if _paged:
                        _kv_attn_slice(q_loc[bb2:bb2 + 1], ki, vi, ks, vs,
                                       o, po, pl, kvl, 1, nq_loc, kvh_local, splits, hd,
                                       window=max(0, window_left),
                                       page_table=_pt_buf[r:r + 1],
                                       pt_stride=_pt_buf.shape[1], max_seq_len=depth)
                    else:
                        _kv_attn_slice(q_loc[bb2:bb2 + 1], ki[r:r + 1], vi[r:r + 1],
                                       ks[r:r + 1] if ks is not None else None,
                                       vs[r:r + 1] if vs is not None else None,
                                       o, po, pl, kvl, 1, nq_loc, kvh_local, splits, hd,
                                       window=max(0, window_left))
                    out[bb2, a * g:b * g] = o[0]
                else:
                    if _paged:
                        _pg = cache.page_size
                        _np = (kl + _pg - 1) // _pg
                        _ids = _pt_buf[r, :_np].long()
                        k = cache.key_states[layer_idx][_ids].reshape(-1, kvh_local, hd)[:kl]
                        v = cache.value_states[layer_idx][_ids].reshape(-1, kvh_local, hd)[:kl]
                    else:
                        k = cache.key_states[layer_idx][r, :kl]
                        v = cache.value_states[layer_idx][r, :kl]
                    if attn_backend.has_flashinfer:
                        import flashinfer
                        o = flashinfer.single_decode_with_kv_cache(
                            q_loc[bb2], k, v, kv_layout="NHD", pos_encoding_mode="NONE",
                            window_left=window_left, sm_scale=1.0)
                    else:
                        nqv, hdv = q_loc[bb2].shape
                        gg = nqv // kvh_local
                        qg = q_loc[bb2].view(kvh_local, gg, hdv).float()
                        kf = k.permute(1, 0, 2).float(); vf = v.permute(1, 0, 2).float()
                        sc = torch.bmm(qg, kf.transpose(-1, -2))
                        S = k.shape[0]
                        if 0 <= window_left < S - 1:
                            sc[:, :, :S - (window_left + 1)] = float("-inf")
                        o = torch.bmm(torch.softmax(sc, dim=-1), vf).reshape(nqv, hdv).to(q_loc.dtype)
                    out[bb2, a * g:b * g] = o
    if _nccl:
        dist.all_reduce(out, op=dist.ReduceOp.SUM, group=ctx["draft_group"])
    return out


def _worker_draft_xattn_graph(ctx, mode, specs, full_lens, swa_lens, row_map, W, B, nq_global, total_kvh):
    """Worker side of the graph-safe distributed drafter cross-attn (Phase 1b). Captures
    (mode='capture') or replays (mode='replay') a W-step graph whose ONLY collectives are
    the per-layer NCCL broadcast(q)+allreduce(partial) that rendezvous with the master's
    draft graph. Local q_proj/MLP/head stay master-only (no worker match needed). specs is
    the drafter layer order: list of (source_li, is_full, hd, nq, window). kv_lens/row_map
    are per-round host lists copied into stable device buffers before replay (graph reads
    them at replay time). The q/partial buffers are stable (graph-baked)."""
    import torch.distributed as dist
    from exllamav2.tp_graph import TPGraphRunner
    dev = ctx["device"]; rank = ctx["rank"]
    cache = ctx["cache"]
    # Per-(W,B,specs) graph dict: multiple batch sizes coexist (a single slot would be
    # overwritten by a later B's capture, leaving an earlier B's replay with graph=None).
    graphs = ctx.setdefault("_draft_xattn_g", {})
    key = (W, B, tuple(specs))
    st = graphs.get(key)
    if st is None:
        # Build stable buffers + graph for this shape.
        nl = len(specs)
        q_buf = [torch.zeros(B, sp[3], sp[2], device=dev, dtype=torch.half) for sp in specs]
        p_buf = [torch.zeros(B, sp[3], sp[2], device=dev, dtype=torch.half) for sp in specs]
        kvl_full = torch.zeros(B, dtype=torch.int32, device=dev)
        kvl_swa = torch.zeros(B, dtype=torch.int32, device=dev)
        rmap = torch.zeros(B, dtype=torch.int32, device=dev)
        geo_ranges = []
        for sp in specs:
            geo = ctx["cfg"].get_layer_attn_geometry(sp[0])
            split = ctx["model"].tp_context.geometry_splits[geo]["kv"][0]
            a = b = 0
            for d, aa, bb in split:
                if d == rank:
                    a, b = aa, bb
                    break
            geo_ranges.append((a, b))

        # Graph-safe local attention setup: INT8 FULL layers use the batched int8_decode
        # (per-row device kv_len + row_map); fp16 SWA layers use a graph-mode FI paged
        # wrapper over the LOCAL ring (BUG 103 fixed-buffer contract). No .item()/host
        # indexing inside step_fn -- everything reads stable device buffers at replay.
        from exllamav2.ext import exllamav2_ext as ext_c, none_tensor
        from exllamav2.cache import kv_i8_group
        import flashinfer
        from exllamav2 import attn_backend
        workspace = attn_backend.FlashInferPaged._get_workspace(dev)
        page = 128
        attn_setup = []
        for li_idx, sp in enumerate(specs):
            source_li, is_full, hd, nq, window, tk = sp
            a, b = geo_ranges[li_idx]
            kvh_local = b - a
            g = nq // tk if tk else 1
            nq_loc = (b - a) * g
            i8 = source_li in getattr(cache, "kv_i8", {})
            ent = {"a": a, "b": b, "g": g, "nq_loc": nq_loc, "i8": i8, "hd": hd,
                   "kvh_local": kvh_local, "window": window, "is_full": is_full}
            _paged = getattr(cache, "paged", False)
            ent["paged"] = _paged
            if _paged:
                _grp = "swa" if cache.is_swa_layer[source_li] else "full"
                ent["pt"] = cache.pt_swa_dev if _grp == "swa" else cache.pt_full_dev
                ent["arena_depth"] = cache._arena_depth(_grp)
            if kvh_local > 0 and i8:
                ki, vi, ks, vs = cache.kv_i8[source_li]
                _depth = ent["arena_depth"] if _paged else ki.shape[1]
                ent["depth"] = _depth
                ent["splits"] = max(8, min(256, _depth // 512))
                ent["kv"] = (ki, vi, ks, vs)
            elif kvh_local > 0:
                k = cache.key_states[source_li]; v = cache.value_states[source_li]
                if _paged:
                    npages_row = cache.num_pages_swa
                    kpages, vpages = k, v
                else:
                    rows, ring, _, _ = k.shape
                    npages_row = ring // page
                    kpages = k.view(-1, page, kvh_local, hd)
                    vpages = v.view(-1, page, kvh_local, hd)
                indptr = torch.zeros(B + 1, dtype=torch.int32, device=dev)
                indices = torch.empty(B * npages_row, dtype=torch.int32, device=dev)
                lpl = torch.zeros(B, dtype=torch.int32, device=dev)
                wrap = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
                    workspace, "NHD", use_cuda_graph=True, backend="fa2",
                    paged_kv_indptr_buffer=indptr, paged_kv_indices_buffer=indices,
                    paged_kv_last_page_len_buffer=lpl)
                ent.update({"wrap": wrap, "indptr": indptr, "indices": indices, "lpl": lpl,
                            "page_ids": torch.arange(npages_row, dtype=torch.int32, device=dev),
                            "kpages": kpages, "vpages": vpages,
                            "npages_row": npages_row})
            attn_setup.append(ent)

        def step_fn():
            for s in range(W):
                for li_idx, sp in enumerate(specs):
                    e = attn_setup[li_idx]
                    qb = q_buf[li_idx]; pb = p_buf[li_idx]
                    dist.broadcast(qb, src=0, group=ctx["draft_group"])
                    pb.zero_()
                    if e["kvh_local"] > 0:
                        a, b, g, nq_loc, hd = e["a"], e["b"], e["g"], e["nq_loc"], e["hd"]
                        q_loc = qb[:, a * g:b * g, :].contiguous()
                        if e["i8"]:
                            ki, vi, ks, vs = e["kv"]
                            splits = e["splits"]
                            o = torch.empty(B, nq_loc, hd, device=dev, dtype=torch.half)
                            po = torch.empty(B, splits, nq_loc, hd, device=dev, dtype=torch.float32)
                            pl = torch.empty(B, splits, nq_loc, 2, device=dev, dtype=torch.float32)
                            # A quantized SWA ring reads the RING-RELATIVE length
                            # buffer and clamps to the sliding window; a full layer
                            # reads the absolute frontier.
                            _kvl = kvl_full if e["is_full"] else kvl_swa
                            if e.get("paged"):
                                if "ptb" not in e:
                                    e["ptb"] = torch.empty(B, e["pt"].shape[1],
                                                           dtype=torch.int32, device=dev)
                                torch.index_select(e["pt"], 0, rmap, out=e["ptb"])
                                _kv_attn_slice(q_loc, ki, vi, ks, vs, o, po, pl, _kvl,
                                               B, nq_loc, e["kvh_local"], splits, hd, None,
                                               window=0 if e["is_full"] else max(0, e["window"]),
                                               page_table=e["ptb"], pt_stride=e["ptb"].shape[1],
                                               max_seq_len=e["arena_depth"])
                            else:
                                _kv_attn_slice(q_loc, ki, vi, ks, vs, o, po, pl, _kvl,
                                               B, nq_loc, e["kvh_local"], splits, hd, rmap,
                                               window=0 if e["is_full"] else max(0, e["window"]))
                            pb[:, a * g:b * g] = o
                        else:
                            out = e["wrap"].run(q_loc.view(B, nq_loc, hd), (e["kpages"], e["vpages"]))
                            pb[:, a * g:b * g] = out.view(B, nq_loc, hd)
                    dist.all_reduce(pb, op=dist.ReduceOp.SUM, group=ctx["draft_group"])

        runner = TPGraphRunner(step_fn, dev, key, ctx["model"].tp_context)
        runner.cache = cache
        st = {"runner": runner, "q_buf": q_buf, "p_buf": p_buf,
              "kvl_full": kvl_full, "kvl_swa": kvl_swa, "rmap": rmap,
              "specs": specs, "attn_setup": attn_setup}
        graphs[key] = st
    # Per-round inputs into stable buffers (host -> device, outside the graph) + SWA plan.
    st["kvl_full"].copy_(torch.tensor(full_lens[:B], dtype=torch.int32))
    st["kvl_swa"].copy_(torch.tensor(swa_lens[:B], dtype=torch.int32))
    st["rmap"].copy_(torch.tensor(row_map[:B], dtype=torch.int32))
    page = 128
    for e in st["attn_setup"]:
        if e["kvh_local"] > 0 and not e["i8"]:
            npr = e["npages_row"]
            _paged = e.get("paged", False)
            indptr = [0]; indices = []; lpl = []
            for b2 in range(B):
                l = max(1, int(swa_lens[b2]))
                pv = (l + page - 1) // page
                if _paged:
                    indices.extend(e["pt"][int(row_map[b2]), :pv].tolist())
                else:
                    base = int(row_map[b2]) * npr
                    indices.extend(range(base, base + pv))
                indptr.append(indptr[-1] + pv)
                lpl.append(l - (pv - 1) * page)
            e["indptr"].copy_(torch.tensor(indptr, dtype=torch.int32))
            e["indices"][:len(indices)].copy_(torch.tensor(indices, dtype=torch.int32))
            e["lpl"].copy_(torch.tensor(lpl, dtype=torch.int32))
            e["wrap"].plan(
                indptr=e["indptr"], indices=e["indices"][:len(indices)], last_page_len=e["lpl"],
                num_qo_heads=e["nq_loc"], num_kv_heads=e["kvh_local"], head_dim=e["hd"],
                page_size=page, pos_encoding_mode="NONE", window_left=e["window"],
                logits_soft_cap=None, sm_scale=1.0,
                q_data_type=torch.half, kv_data_type=torch.half)
    if mode == "capture":
        st["runner"].capture()
    else:
        st["runner"].graph.replay()
    return None


def _worker_eagle_tp_load(ctx, shards, cfg):
    """TP-sharded EAGLE drafter: store this rank's INT8 weight shard, rebuild the
    rope tables + GPU embed locally, wire the head shard / gather / fp16-attn
    closures, and allocate the head-local own-KV. The master keeps shard 0 + the
    full weights (prefill/commit stay master-only); workers only run draft steps."""
    import torch.nn.functional as F
    from exllamav2.eagle_drafter import (
        _eagle_tp_head_shard_logits, _eagle_tp_head_gather, _eagle_tp_fp16_attn,
        _eagle_tp_embed)
    from exllamav2 import rope
    dev = ctx["device"]
    model = ctx["model"]
    cfgm = ctx["cfg"]
    W = {k: (v[0].to(dev), v[1].to(dev), v[2]) for k, v in shards.items()}
    # rope: identical construction to the drafter's _build_rope (target yarn rope).
    inv_freq, sf = rope.get_rope_params(dev, cfgm, cfgm.rotary_embedding_base)
    t = torch.arange(cfg["max_seq_len"], device=dev, dtype=torch.float32)
    freqs = torch.einsum("i,j->ij", t, inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    sin = (emb.sin() * sf)[None, None, :, :].half()
    cos = (emb.cos() * sf)[None, None, :, :].half()
    C = dict(cfg)
    C["rank"] = ctx["rank"]
    C["sin"] = sin
    C["cos"] = cos
    C["attn_norm"] = [x.to(dev) for x in cfg["attn_norm"]]
    C["ffn_norm"] = [x.to(dev) for x in cfg["ffn_norm"]]
    C["norm_w"] = cfg["norm_w"].to(dev)
    # Embed: reuse the target's existing vocab shard + draft_group SUM-reduce
    # (zero extra VRAM -- no second full 3 GB table; that was the worker OOM).
    C["embed"] = lambda ids: _eagle_tp_embed(ids, model.modules[0], ctx["draft_group"], dev)
    C["head_fn"] = lambda o2: _eagle_tp_head_shard_logits(model, o2)
    C["head_gather"] = lambda hl: _eagle_tp_head_gather(
        hl, ctx["draft_group"], cfg["split"], cfg["vocab"], dev)
    # head-local own-KV (same per-side precision as the master).
    from exllamav2.cache import kv_storage_shape, kv_storage_dtype
    nkv_loc, hd = cfg["nkv_loc"], cfg["hd"]
    mb, ms = cfg["max_batch"], cfg["max_seq_len"]
    kv = {"k8": [], "v8": [], "ks": [], "vs": [], "k": [], "v": []}
    with torch.inference_mode(False):
        if cfg["int8_kv"]:
            kb = cfg["kv_bits"]
            kvng = cfg["kvng"]
            for _ in range(cfg["num_layers"]):
                kv["k8"].append(torch.zeros(kv_storage_shape(mb, ms, nkv_loc, hd, kb[0]), dtype=kv_storage_dtype(kb[0]), device=dev))
                kv["v8"].append(torch.zeros(kv_storage_shape(mb, ms, nkv_loc, hd, kb[1]), dtype=kv_storage_dtype(kb[1]), device=dev))
                kv["ks"].append(torch.zeros((mb, ms, nkv_loc, kvng[0]), dtype=torch.half, device=dev) if kb[0] != 16 else None)
                kv["vs"].append(torch.zeros((mb, ms, nkv_loc, kvng[1]), dtype=torch.half, device=dev) if kb[1] != 16 else None)
            kv["kvl"] = torch.zeros((mb,), dtype=torch.int32, device=dev)
            kv["po"] = torch.empty((mb, cfg["splits"], cfg["nq_loc"], hd), dtype=torch.float32, device=dev)
            kv["pl"] = torch.empty((mb, cfg["splits"], cfg["nq_loc"], 2), dtype=torch.float32, device=dev)
        else:
            for _ in range(cfg["num_layers"]):
                kv["k"].append(torch.zeros((mb, ms, nkv_loc, hd), dtype=torch.half, device=dev))
                kv["v"].append(torch.zeros((mb, ms, nkv_loc, hd), dtype=torch.half, device=dev))
    fi_prefill = None
    if not cfg["int8_kv"]:
        import flashinfer
        from exllamav2 import attn_backend
        with torch.inference_mode(False):
            ws = attn_backend.FlashInferPaged._get_workspace(dev)
            fi_prefill = flashinfer.BatchPrefillWithPagedKVCacheWrapper(ws, "NHD", backend="fa2")
    C["fp16_attn"] = lambda l, q, kv_lens: _eagle_tp_fp16_attn(
        kv, l, q, kv_lens, cfg["page_size"], cfg["npages"], mb, nkv_loc, hd, fi_prefill, dev)
    ctx["eagle_tp"] = {"W": W, "C": C, "kv": kv, "int8_kv": cfg["int8_kv"]}
    return None


def _worker_eagle_tp_draft(ctx, tok, h, slots, W):
    """Run the W-step TP draft loop in NCCL lockstep with the master. The master
    computes the authoritative argmax from the allgathered logits; the worker's
    own argmax keeps its recurrence in step (same full logits on every rank)."""
    from exllamav2.eagle_drafter import (eagle_tp_step, _eagle_tp_kv_snapshot,
                                         _eagle_tp_kv_restore)
    ent = ctx["eagle_tp"]
    dev = ctx["device"]
    with torch.inference_mode():
        tok = tok.to(dev)
        h = h.to(dev)
        slots = list(slots)
        # Isolate this rank's provisional draft KV (master does the same on its
        # slice) so speculative stripes never leak across rounds.
        _iso = _eagle_tp_kv_snapshot(ent["kv"], slots, W, ent["int8_kv"])
        for _ in range(W):
            logits, h = eagle_tp_step(ent["W"], ent["kv"], ent["C"], tok, h,
                                      slots, ctx["draft_group"])
            tok = logits.argmax(dim=-1)
            slots = [s + 1 for s in slots]
        _eagle_tp_kv_restore(ent["kv"], _iso)
    return None


def _worker_eagle_tp_kv(ctx, row, slot0, T, layers):
    """Mirror a master own-KV write into this rank's head-local slice."""
    ent = ctx["eagle_tp"]
    kv = ent["kv"]
    dev = ctx["device"]
    e = slot0 + T
    with torch.inference_mode():
        for l, (k, v, ks, vs) in enumerate(layers):
            if ent["int8_kv"]:
                kv["k8"][l][row, slot0:e].copy_(k.to(dev))
                kv["v8"][l][row, slot0:e].copy_(v.to(dev))
                if ks is not None:
                    kv["ks"][l][row, slot0:e].copy_(ks.to(dev))
                if vs is not None:
                    kv["vs"][l][row, slot0:e].copy_(vs.to(dev))
            else:
                kv["k"][l][row, slot0:e].copy_(k.to(dev))
                kv["v"][l][row, slot0:e].copy_(v.to(dev))
    return None


# ---------------------------------------------------- TP-sharded DFlash2 drafter
def _worker_dflash_tp_load(ctx, shards, repl, cfg):
    """Store this rank's DFlash weight shard + replicated tensors, alloc the head-local
    KV ring + per-rank FlashInfer wrapper, wire the target-head shard/gather closures."""
    from exllamav2.dflash_drafter import dflash_tp_make_state, _dflash_head_shard_logits
    from exllamav2.eagle_drafter import _eagle_tp_head_gather
    dev = ctx["device"]
    model = ctx["model"]
    weights = {k: (v[0].to(dev), v[1].to(dev), v[2], v[3]) for k, v in shards.items()}
    repl_dev = {k: (v.to(dev) if torch.is_tensor(v) else [t.to(dev) for t in v])
                for k, v in repl.items()}
    head = model.modules[model.head_layer_idx]
    group = ctx["draft_group"]
    split = cfg["split"]
    vocab = cfg["vocab"]
    head_fn = lambda out2: _dflash_head_shard_logits(head, out2)
    head_gather = lambda hl: _eagle_tp_head_gather(hl, group, split, vocab, hl.device)
    st = dflash_tp_make_state(weights, repl_dev, cfg, dev, ctx["rank"], group,
                              head_fn, head_gather)
    ctx["dflash_tp"] = st
    return None


def _worker_dflash_tp_draft(ctx, row, anchor, pos, window):
    """Run this rank's share of the TP draft block in NCCL lockstep with the master:
    plan, recv the broadcast block embed, sharded layers (2 allreduce/layer), head
    shard logits + allgather. The master alone runs the selector walk."""
    import torch.distributed as dist
    from exllamav2.dflash_drafter import (_dtp_plan_ring, _dtp_layers, _dtp_head,
                                          _rmsnorm)
    st = ctx["dflash_tp"]
    st["cur_row"] = row
    dev = ctx["device"]
    q_len = window + 1
    with torch.inference_mode(False):
        _dtp_plan_ring(st, pos, q_len)
        x = torch.empty(1, q_len, st["C"]["H"], dtype=torch.half, device=dev)
        dist.broadcast(x, src=0, group=st["group"])
        x = _dtp_layers(st, x, pos, q_len)
        x = _rmsnorm(x, st["final_norm"], st["C"]["eps"])
        _dtp_head(st, x)
    return None


def _worker_dflash_tp_feed(ctx, row, p0, rows):
    """Recv the broadcast aux chunks and feed this rank's head-local KV shard
    (replicated fc + head-aligned fused_kv shard)."""
    import torch.distributed as dist
    from exllamav2.dflash_drafter import _dtp_feed_chunk, _CTX_CHUNK
    st = ctx["dflash_tp"]
    st["cur_row"] = row
    dev = ctx["device"]
    feat = st["C"]["aux_feat"]
    with torch.inference_mode(False):
        for s in range(0, rows, _CTX_CHUNK):
            e = min(s + _CTX_CHUNK, rows)
            chunk = torch.empty(e - s, feat, dtype=torch.half, device=dev)
            dist.broadcast(chunk, src=0, group=st["group"])
            _dtp_feed_chunk(st, chunk, p0 + s, e - s)
    st["ctx_len"][row] = p0 + rows
    # Ring high-water mark (draft window stale-band clamp): the ring slots hold
    # content up to the highest fed position, which survives a later trim.
    st["ring_hi"][row] = max(st["ring_hi"][row], p0 + rows)
    return None


def _worker_dflash_tp_clone(ctx, src, dst, n):
    from exllamav2.dflash_drafter import _dtp_clone
    st = ctx["dflash_tp"]
    _dtp_clone(st, src, dst, n)
    st["ctx_len"][dst] = min(n, st["ctx_len"][src])
    # Adopt the source's high-water mark (the clone copied src's ring slots, so
    # src's rolled-back span, if any, shadows the same positions in dst).
    st["ring_hi"][dst] = st["ring_hi"][src]
    return None


def _worker_dflash_tp_export(ctx, row, n):
    from exllamav2.dflash_drafter import _dtp_export
    return _dtp_export(ctx["dflash_tp"], row, n)


def _worker_dflash_tp_import(ctx, row, p, bundle):
    from exllamav2.dflash_drafter import _dtp_import
    st = ctx["dflash_tp"]
    _dtp_import(st, row, bundle, p)
    st["ctx_len"][row] = min(int(p), int(bundle["ctx_len"])) if bundle is not None else 0
    # _dtp_import zeroed the row's ring first: it now holds exactly [0, ctx_len)
    # of the imported lineage -- reset the high-water mark to match.
    st["ring_hi"][row] = st["ctx_len"][row]
    return None


def _worker_dflash_tp_reset(ctx, row):
    st = ctx["dflash_tp"]
    st["ctx_len"][row] = 0
    st["ring_hi"][row] = 0
    return None


def _worker_dflash_tp_trim(ctx, row, n):
    st = ctx["dflash_tp"]
    st["ctx_len"][row] = min(st["ctx_len"][row], n)
    return None


def _worker_kv_slice(ctx, layer_idx, start, end):
    """MTP: this rank's K/V rows [start:end] of one target layer, on CPU.

    Returns 3-D ``(S, kvh, hd)`` tensors -- the same layout the single-process
    drafter path builds (``key_states[layer][0, :len]``) -- so the parent can join
    the four ranks along the kv-head axis (dim 1) and feed FlashInfer directly.
    Quantized-primary layers have no (complete) fp16 buffer: dequantize the
    requested slice at whatever precision each side carries.
    """
    cache = ctx["cache"]
    if layer_idx in getattr(cache, "kv_i8", {}):
        width = cache.kv_i8[layer_idx][0].shape[1]
        start = max(0, min(start, width))
        end = max(start, min(end, width))
        k, v = _dequant_full_slice(ctx, layer_idx, 0, start, end)
        return (k.cpu(), v.cpu())
    width = cache.key_states[layer_idx].shape[1]
    start = max(0, min(start, width))
    end = max(start, min(end, width))
    k = cache.key_states[layer_idx][0, start:end].detach().cpu()
    v = cache.value_states[layer_idx][0, start:end].detach().cpu()
    return (k, v)


def _requant_shadow_row(cache, row, n):
    """
    Re-quantize the INT8 KV shadow for a row whose fp16 KV was just cloned/restored.
    The shadow is derived state: a raw fp16 copy (clone-row, restore-row) leaves it
    stale, and the int8 decode would read garbage for the copied prefix.
    INT8-PRIMARY mode: clone/restore copy the INT8 tensors themselves -- nothing
    to re-quantize (and no fp16 source exists).
    """
    if getattr(cache, "kv_i8", None):
        return
    sh = getattr(cache, "kv_i8", None)
    if not sh or n <= 0:
        return
    from exllamav2.ext import exllamav2_ext as ext_c
    with torch.inference_mode():
        for l, (ki, vi, ks, vs) in sh.items():
            kc, vc = cache.key_states[l], cache.value_states[l]
            if kc is None:
                continue
            dev = kc.device
            pos = torch.zeros(1, dtype = torch.int32, device = dev)
            rmap = torch.tensor([row], dtype = torch.int32, device = dev)
            ext_c.kv_quant_shadow(kc, vc, ki, vi, ks, vs, pos, 1, n,
                                  kc.shape[2], kc.shape[3], rmap)


def _clone_swa_ring(cache):
    """Pinned-CPU copy of every SWA layer's ring (the ring-depth buffers).

    Was a device-side clone: at ring = window + chunk (2304+ slots) that is ~0.5 GB
    of GPU per rank held for the whole job, which OOMs the master alongside the hb16
    head + drafter + 160k KV (debug2.txt). Host pinned memory is free here (125 GB
    RAM); the snapshot pays one ~30 ms D2H at job end and the restore one H2D, both
    negligible against seconds of prefill.

    inference_mode: the cache buffers are inference tensors (allocated under
    inference_mode at load); these helpers run OUTSIDE model.forward's
    @torch.inference_mode() scope (prompt-cache decision block), where inplace
    ops on inference tensors raise. Nesting the mode is reentrant-safe."""
    # Hybrid (GDN) caches have no SWA ring -- nothing to snapshot.
    ring = getattr(cache, "kv_state_size", None)
    if ring is None:
        return {}
    # Pool mode: kv_i8[l] is the SHARED multi-lineage arena, not a per-slot ring.
    # Snapshot only this slot's bounded ring via its page table (else a per-slot
    # pinned clone of the whole arena OOMs host RAM and copy-back clobbers peers).
    if getattr(cache, "paged", False):
        pc = getattr(cache, "_rc", cache)
        row = getattr(cache, "_row", 0)
        backup, _seq, _wb, _n = pc.snapshot_swa_ring_paged(row)
        return backup
    with torch.inference_mode():
        out = {}
        _is_swa = getattr(cache, "is_swa_layer", None)
        _i8 = getattr(cache, "kv_i8", {})
        for l in range(len(cache.key_states)):
            if _is_swa is not None:
                if not _is_swa[l]:
                    continue
            elif cache.key_states[l] is None or cache.key_states[l].shape[1] != ring:
                continue
            # Snapshot the PRIMARY storage only (packed stripes + scales, or the
            # fp16 ring). Transient prefill staging is derived state -- it is
            # re-dequantized from the primary on the next begin_prefill_staging,
            # so it must not be part of the snapshot (its presence varies).
            if l in _i8:
                ts = [t for t in _i8[l] if t is not None]
            else:
                ts = [cache.key_states[l], cache.value_states[l]]
            snaps = []
            for t in ts:
                s = torch.empty(t.shape, dtype = t.dtype, pin_memory = True)
                s.copy_(t, non_blocking = True)
                snaps.append(s)
            out[l] = tuple(snaps)
        # The caller may overwrite the rings (next prefill) as soon as this returns;
        # every async D2H above must have landed first. One sync for the whole batch.
        torch.cuda.synchronize()
        return out


def _restore_swa_ring(cache, backup, seq, wb):
    if getattr(cache, "paged", False):
        pc = getattr(cache, "_rc", cache)
        row = getattr(cache, "_row", 0)
        n = max(0, min(seq - wb, getattr(pc, "kv_state_size", 0)))
        pc.restore_swa_ring_paged(row, backup, seq, wb, n)
        return
    _i8 = getattr(cache, "kv_i8", {})
    with torch.inference_mode():
        for l, snaps in backup.items():
            if l in _i8:
                ts = [t for t in _i8[l] if t is not None]
            else:
                ts = [cache.key_states[l], cache.value_states[l]]
            for t, s in zip(ts, snaps):
                t.copy_(s, non_blocking = True)
        torch.cuda.synchronize()
    # The primary ring just changed underneath any live fp16 staging ring.
    if hasattr(cache, "invalidate_swa_staging"):
        cache.invalidate_swa_staging()
    cache.current_seq_len = seq
    cache.window_beg = wb


def _reset_gdn_row(cache, row):
    """Zero ONE slot's hybrid GDN recurrent state (+ its one-token backup) for a
    new lineage. The state tensors are inference tensors (load-time allocation);
    these handlers run outside model.forward's InferenceMode scope."""
    with torch.inference_mode():
        for l, t in enumerate(cache.gdn_conv_states):
            if t is None:
                continue
            t[row].zero_()
            cache.gdn_ssm_states[l][row].zero_()
            cache.gdn_conv_backup[l][row].zero_()
            cache.gdn_ssm_backup[l][row].zero_()
            cache.gdn_backup_pos[l] = -1


def _clone_gdn_snapshot(cache, row):
    """Prompt-boundary recurrent-state snapshot of ONE slot (GPU clones, one
    buffer per row, replaced per job). The hybrid analogue of _clone_swa_ring:
    the GDN state at the prompt end is the only recurrent state available below
    the row's live frontier, and it is what a shared-prefix clone adopts."""
    out = {}
    with torch.inference_mode():
        for l, t in enumerate(getattr(cache, "gdn_conv_states", []) or []):
            if t is None:
                continue
            out[l] = (t[row].clone(), cache.gdn_ssm_states[l][row].clone())
    return out


def _restore_gdn_snapshot(cache, row, snap):
    """Copy a prompt-boundary GDN snapshot into slot ``row`` (clone destination).
    The one-token backup is invalidated -- the destination's next prefill/decode
    re-stashes its own."""
    with torch.inference_mode():
        for l, (conv, ssm) in snap.items():
            cache.gdn_conv_states[l][row].copy_(conv)
            cache.gdn_ssm_states[l][row].copy_(ssm)
            cache.gdn_conv_backup[l][row].zero_()
            cache.gdn_ssm_backup[l][row].zero_()
            cache.gdn_backup_pos[l] = -1


# ---------------------------------------------------------------------------
# Prompt-cache RAM offload (opt-in): row-level D2H / H2D of committed K/V.
#
# Each rank stores its OWN slice of an offloaded lineage in host RAM (worker:
# ctx["cold_bundles"], master: the parent's bundle dict). The KV never crosses
# the process pipe -- only metadata does. The MTP drafter's joined shadow row
# and the prompt-boundary ring snapshots travel with the lineage (the snapshots
# are already host-resident per rank; offload/restore just re-keys ownership).
#
# VRAM safety: every copy targets the PREALLOCATED cache rows / shadow buffers.
# Nothing here allocates device memory, so offload/restore cannot OOM VRAM.
# Host safety: storage allocation failures abort the offload gracefully (the
# scheduler falls back to a full re-prefill); the RAM cap is enforced by the
# scheduler's cold store BEFORE it calls offload_row.
# ---------------------------------------------------------------------------

def _pack_row_offload(ctx, row, pos, wb):
    """D2H one idle cache row's committed K/V into a flat pinned staging tensor.

    Full-attention layers: [0, pos). SWA layers: the ring's valid prefix
    [0, min(pos - wb, ring)) -- the stale tail beyond the fill is never read
    (attention is bounded by swa_len; the same invariant clone_row relies on).
    Layout: per layer in index order, K block then V block, each (rows, kvh, hd).
    meta = (pos, wb, [(layer, rows, kvh, hd), ...]) lets the restore unpack the
    ORIGINAL shapes even when restoring a truncated prefix p < pos.

    Transient pinned staging (freed once the caller clones the returned view),
    async copies + a single sync -- the kv-pack pattern."""
    cache = ctx["cache"]
    # The committed primary was written on the HIGH-priority compute stream; this
    # pack runs on the LOW-priority offload stream. Drain the whole device first so
    # the D2H cannot read primary bytes the compute stream has not committed, and so
    # no compute kernel is left in flight to race the row reset / re-prefill that
    # follows this offload (mid-prefill cudaErrorLaunchFailure on the follow-up).
    torch.cuda.synchronize()
    if getattr(cache, "paged", False):
        # Unified paged pool: K/V lives in shared (npages, page_size, kvh, hd)
        # arenas, NOT in per-row tensors -- key_states[l][row] would read
        # physical page `row`, not the slot's logical KV. Gather through the
        # slot's page tables instead (full: absolute [0, pos); SWA:
        # ring-relative [0, pos - wb) capped at the ring depth).
        return _pack_row_offload_paged(cache, row, pos, wb)
    ring = getattr(cache, "kv_state_size", 0)
    n = max(0, min(pos - wb, ring))
    blocks = []
    total = 0
    i8 = getattr(cache, "kv_i8", {})
    _is_swa = getattr(cache, "is_swa_layer", None)
    for l in range(len(cache.key_states)):
        if l in i8:
            # Quantized primary: pack each side's packed stripes + fp16 scales at
            # its OWN precision (the offload tier shrinks with the cache). A fp16
            # side of a mixed-precision layer is packed as fp16. SWA rings pack
            # their valid ring prefix, full layers [0, pos).
            _swa_l = bool(_is_swa[l]) if _is_swa is not None else False
            rows = n if _swa_l else pos
            if rows <= 0:
                continue
            nb = 0
            for t in i8[l]:
                if t is not None:
                    # Per-row bytes = prod(shape[2:]) * element_size, rank-agnostic.
                    # Packed stripes are (batch, DEPTH, kvh, hd_packed) (4-D) but the
                    # scales are per-head (batch, DEPTH, kvh) (3-D) or per-group
                    # (batch, DEPTH, kvh, ng) (4-D) -- indexing shape[3] crashed every
                    # offload on per-head int8 KV (IndexError), silently emptying the
                    # cold tier so continuations always full-re-prefilled. shape[1] is
                    # the full cache depth, so it must NOT enter the per-row product
                    # (the old depth*kvh over-allocated ~200x, 2026-12-06).
                    nb += rows * math.prod(t.shape[2:]) * t.element_size()
            blocks.append((l, rows, 0, 0, "q"))
            total += nb
            continue
        kc = cache.key_states[l]
        if kc is None:
            continue
        rows = n if kc.shape[1] == ring else pos
        if rows <= 0:
            continue
        kh, hd = kc.shape[2], kc.shape[3]
        blocks.append((l, rows, kh, hd, "h"))
        total += 4 * rows * kh * hd
    # Hybrid GDN recurrent state: the conv history + SSM state ARE the lineage's
    # prefix state (destructive recurrence -- cannot be recomputed from a truncated
    # K/V start). One row per layer; restored only at the bundle's full position.
    for l, t in enumerate(getattr(cache, "gdn_conv_states", []) or []):
        if t is None:
            continue
        blocks.append((l, 1, t.shape[1], t.shape[2], "gc"))
        total += 2 * t.shape[1] * t.shape[2]
    for l, t in enumerate(getattr(cache, "gdn_ssm_states", []) or []):
        if t is None:
            continue
        blocks.append((l, 1, t.shape[1] * t.shape[2], t.shape[3], "gs"))
        total += 4 * t.shape[1] * t.shape[2] * t.shape[3]
    # Transient PAGEABLE staging, freed once the caller clones the returned view.
    # NOT pinned: page-locked host RAM is unswappable, so on a near-full shared box
    # the kernel cannot reclaim it and OOM-kills a rank mid-offload instead (2026-12-06
    # 07:50 master killed: anon 17GB + shmem 18GB, "master packed took 17.86s" = the
    # cudaHostAlloc page-locking stall under pressure; same class as the 2026-11-26
    # worker OOM). Pageable staging is reclaimable under pressure; the D2H is a touch
    # slower but offload runs on the low-priority background stream, so it yields to
    # MTP anyway. NOT cached grow-only either (a persistent buffer sized to the largest
    # context ever offloaded holds GBs/rank for the whole server life).
    stag = torch.empty(max(total, 1), dtype = torch.uint8, pin_memory = False)
    o = 0
    for (l, rows, kh, hd, kind) in blocks:
        if kind == "q":
            srcs = tuple(t[row, :rows].view(torch.uint8) for t in i8[l] if t is not None)
        elif kind == "gc":
            srcs = (cache.gdn_conv_states[l][row].view(torch.uint8),)
        elif kind == "gs":
            srcs = (cache.gdn_ssm_states[l][row].reshape(-1).view(torch.uint8),)
        else:
            srcs = (cache.key_states[l][row, :rows].view(torch.uint8),
                    cache.value_states[l][row, :rows].view(torch.uint8))
        for t in srcs:
            stag[o:o + t.numel()].view(t.shape).copy_(t, non_blocking = True)
            o += t.numel()
    # Full-device drain (not just current_stream): the copies may sit on the
    # low-priority offload stream while other streams still hold work; the row is
    # reset and re-prefilled the instant this returns, so every stream must be idle.
    torch.cuda.synchronize()
    return stag[:total], (pos, wb, blocks)


def _pack_row_offload_paged(cache, row, pos, wb):
    """Paged-pool variant of _pack_row_offload: gather ONE slot's logical K/V
    through its page tables (full: absolute [0, pos); SWA: ring-relative
    [0, min(pos - wb, ring))) into a flat host staging tensor. Every layer
    reads kv_i8[l] (stripes + scales, or fp16 arenas for fp16 sides) in
    kv_i8 order; meta blocks are 6-tuples (layer, count, 0, 0, "pg", is_swa)
    so _restore_row_offload_paged can scatter the same tensors back."""
    ring = getattr(cache, "kv_state_size", 0)
    n_swa = max(0, min(pos - wb, ring))
    blocks = []
    total = 0
    for l in range(cache.num_hidden_layers):
        pair = cache.kv_i8.get(l)
        if not pair:
            continue
        is_swa = bool(cache.is_swa_layer[l])
        count = n_swa if is_swa else pos
        if count <= 0:
            continue
        nb = 0
        for t in pair:
            if t is not None:
                nb += count * math.prod(t.shape[2:]) * t.element_size()
        if nb <= 0:
            continue
        blocks.append((l, count, 0, 0, "pg", is_swa))
        total += nb
    stag = torch.empty(max(total, 1), dtype=torch.uint8, pin_memory=False)
    o = 0
    for (l, count, _kh, _hd, _kind, is_swa) in blocks:
        table = cache.pt_swa[row] if is_swa else cache.pt_full[row]
        for t in cache.kv_i8[l]:
            if t is None:
                continue
            g = torch.empty((1, count) + tuple(t.shape[2:]),
                            dtype=t.dtype, device=t.device)
            cache._gather_range(t, table, 0, count, g)
            gu = g.contiguous().view(torch.uint8)
            stag[o:o + gu.numel()].view(gu.shape).copy_(gu, non_blocking=True)
            o += gu.numel()
    torch.cuda.synchronize()
    return stag[:total], (pos, wb, blocks)


def _restore_row_offload_paged(cache, row, flat, meta, p, wb, entry_id=None):
    """Paged-pool variant of _restore_row_offload: scatter a paged bundle's
    prefixes back into ONE slot's pages. Binds/grows a lineage for the slot
    (deterministic per rank: same inputs -> same free-list allocation, like
    _pool_prepare) then scatters full layers at absolute [0, take) and SWA
    layers at ring-relative [0, take) through the refreshed page tables."""
    pc = getattr(cache, "_rc", cache)
    if pc._slot_lineage[row] is None:
        pc.bind_lineage(row, ("cold", entry_id) if entry_id else ("slot", row),
                        pc._slot_ids[row] or [], 0,
                        pc._slot_salt[row], pc._slot_lora[row], window_beg=wb)
    pc.window_begs[row] = wb
    pc.grow(row, p)
    o = 0
    with torch.inference_mode():
        for (l, count, _kh, _hd, _kind, is_swa) in meta[2]:
            take = min(p - wb, count) if is_swa else min(p, count)
            take = max(0, take)
            table = pc.pt_swa[row] if is_swa else pc.pt_full[row]
            for t in pc.kv_i8[l]:
                if t is None:
                    continue
                row_bytes = math.prod(t.shape[2:]) * t.element_size()
                if take > 0:
                    g = (flat[o:o + take * row_bytes].view(t.dtype)
                         .view(1, take, *t.shape[2:]))
                    pc._scatter_range(t, table, 0, take, g)
                o += count * row_bytes
        torch.cuda.synchronize()
    pc.seq_lens[row] = p
    pc.window_begs[row] = wb
    if pc.batch_size == 1:
        pc.current_seq_len = p
        pc.window_beg = wb
    if hasattr(pc, "invalidate_swa_staging"):
        pc.invalidate_swa_staging()


def _restore_row_offload(cache, row, flat, meta, p, wb, entry_id=None):
    """H2D an offloaded bundle's prefixes into one idle row at position p.

    Unpacks with the ORIGINAL packed shapes (meta), copies full layers [0, p)
    and the SWA ring prefix [0, p - wb), then adopts the bookkeeping. At
    batch_size 1 the scalar current_seq_len / window_beg fields are synced too
    (the verified single-sequence path reads those, not the row lists)."""
    pos0, wb0, blocks = meta
    assert wb <= p <= pos0, f"restore_row_offload: bad position {p} (wb {wb}, pos0 {pos0})"
    if blocks and blocks[0][4] == "pg":
        # Paged-pool bundle: scatter through the slot's page tables.
        return _restore_row_offload_paged(cache, row, flat, meta, p, wb,
                                          entry_id=entry_id)
    ring = getattr(cache, "kv_state_size", 0)
    _is_swa_r = getattr(cache, "is_swa_layer", None)
    o = 0
    with torch.inference_mode():
        for (l, rows, kh, hd, kind) in blocks:
            if kind == "q":
                # Layout (dtype, packed width, scale granularity) comes from the
                # LIVE tensors: the bundle was packed by this same deployment, so
                # a byte-exact per-side copy restores any precision combination.
                # SWA rings were packed ring-relative, so a truncated restore
                # takes p - wb rows, not p (same rule as the fp16 branch below).
                _swa_l = bool(_is_swa_r[l]) if _is_swa_r is not None else False
                take = min(p - wb, rows) if _swa_l else min(p, rows)
                take = max(0, take)
                for t in cache.kv_i8[l]:
                    if t is None:
                        continue
                    # Per-row bytes = prod(shape[2:]) * element_size, rank-agnostic
                    # (stripes 4-D, per-head scales 3-D, per-group scales 4-D). Must
                    # match _pack_row_offload's block sizing exactly or the flat
                    # offsets desync. shape[1] is the cache DEPTH and must NOT enter
                    # the product. Indexing shape[3] crashed per-head int8 restores.
                    row_bytes = math.prod(t.shape[2:]) * t.element_size()
                    if take > 0:
                        dst = t[row, :take].view(torch.uint8).reshape(take, row_bytes)
                        dst.copy_(flat[o:o + take * row_bytes].view(take, row_bytes),
                                  non_blocking = True)
                    o += rows * row_bytes
                continue
            if kind == "gc":
                # Recurrent state is the prefix state AT pos0 -- a truncated
                # restore (p < pos0) cannot rewind it; the scheduler gates hybrid
                # lineages to full-position restores.
                assert p == pos0, "hybrid GDN restore requires the full bundle position"
                nb = 2 * kh * hd
                t = flat[o:o + nb].view(torch.half).view(kh, hd); o += nb
                cache.gdn_conv_states[l][row].copy_(t, non_blocking = True)
                cache.gdn_backup_pos[l] = -1
                continue
            if kind == "gs":
                nb = 4 * kh * hd
                t = flat[o:o + nb].view(torch.float32).view(kh, hd); o += nb
                cache.gdn_ssm_states[l][row].view(kh, hd).copy_(t, non_blocking = True)
                continue
            kc, vc = cache.key_states[l], cache.value_states[l]
            take = min(p - wb, rows) if kc.shape[1] == ring else min(p, rows)
            nb = 2 * rows * kh * hd
            k = flat[o:o + nb].view(torch.half).view(rows, kh, hd); o += nb
            v = flat[o:o + nb].view(torch.half).view(rows, kh, hd); o += nb
            if take > 0:
                kc[row, :take].copy_(k[:take], non_blocking = True)
                vc[row, :take].copy_(v[:take], non_blocking = True)
        torch.cuda.current_stream().synchronize()
    cache.seq_lens[row] = p
    cache.window_begs[row] = wb
    if cache.batch_size == 1:
        cache.current_seq_len = p
        cache.window_beg = wb
    if hasattr(cache, "invalidate_swa_staging"):
        cache.invalidate_swa_staging()


def _detach_ring_snapshot(ctx, row, entry_id):
    """Move a row's prompt-boundary ring snapshot into cold storage keyed by the
    offload entry id (zero-copy -- the snapshot is already pinned host RAM).
    Returns the snapshot's byte size (0 when the row had none). Handles both the
    per-row batch snapshots and the scalar batch-1 snapshot."""
    cache = ctx["cache"]
    cold = ctx.setdefault("ring_backup_cold", {})
    backups = ctx.get("ring_backup_rows", {})
    if row in backups:
        backup = backups.pop(row)
        wb = ctx["ring_backup_rows_wb"].pop(row)
        seq = ctx.get("ring_backup_rows_seq", {}).pop(row, None)
    elif cache.batch_size == 1 and ctx.get("ring_backup") is not None:
        backup = ctx.pop("ring_backup")
        wb = ctx.pop("ring_backup_wb")
        seq = None   # the scalar restore takes the position as an argument
    else:
        return 0
    cold[entry_id] = (backup, wb, seq)
    # A snapshot is a variable-length tuple of tensors per layer: fp16 K/V, or
    # the quantized primary's packed stripes + per-side scales (a fp16 side of a
    # mixed-precision layer has no scale tensor). Sum generically.
    return sum(t.numel() * t.element_size()
               for snaps in backup.values() for t in snaps)


def _detach_gdn_snapshot(ctx, row, entry_id):
    """Move a row's prompt-boundary GDN snapshot into cold storage keyed by the
    offload entry id (GPU tensors stay GPU-resident; one buffer per lineage)."""
    backups = ctx.get("gdn_backup_rows", {})
    if row not in backups:
        return 0
    snap = backups.pop(row)
    ctx.setdefault("gdn_backup_cold", {})[entry_id] = snap
    return sum(c.numel() * c.element_size() + s.numel() * s.element_size()
               for c, s in snap[1].values())


def _attach_ring_snapshot(ctx, row, entry_id):
    """Move a detached ring snapshot back to a row (full-lineage restore). The
    snapshot keeps its ORIGINAL prompt-boundary position -- exactly the state a
    hot row would carry, so the thought-stripping restore path works unchanged."""
    cold = ctx.get("ring_backup_cold", {})
    if entry_id not in cold:
        return
    backup, wb, seq = cold.pop(entry_id)
    if ctx["cache"].batch_size == 1:
        ctx["ring_backup"] = backup
        ctx["ring_backup_wb"] = wb
    else:
        ctx.setdefault("ring_backup_rows", {})[row] = backup
        ctx.setdefault("ring_backup_rows_wb", {})[row] = wb
        if seq is not None:
            ctx.setdefault("ring_backup_rows_seq", {})[row] = seq


def _i8_gather_mode(ctx, drafter_i8, lf=None, ls=None):
    """MTP gather wire format for this rank: "i8" = pipe the INT8 primary directly
    (drafter stores INT8, half the pipe bytes); "deq" = dequantize to fp16 first
    (drafter keeps an fp16 shadow -- GQA-incompatible drafters); "fp16" = legacy.

    The direct INT8 pipe is only valid for the legacy symmetric-int8 full layers
    with fp16 SWA rings. Any other precision combination (q6, int4, mixed K/V,
    quantized SWA) dequantizes to fp16 for the gather, which the drafter's fp16
    shadow already handles."""
    cache = ctx["cache"]
    _i8 = getattr(cache, "kv_i8", {})
    _quant = getattr(cache, "int8_primary", False) or getattr(cache, "swa_quant", False)
    # Per-layer reality check: the head-dim gate can leave a source layer fp16
    # even when the cache-wide mode is int8, and a quantized SWA source has no
    # fp16 ring to pipe. Either way the direct INT8 wire format does not apply.
    if lf is not None and lf not in _i8:
        return "deq" if _quant else "fp16"
    if ls is not None and ls in _i8:
        return "deq"
    if not getattr(cache, "int8_primary", False):
        return "deq" if getattr(cache, "swa_quant", False) else "fp16"
    if getattr(cache, "kv_modes_full", (8, 8)) != (8, 8) \
            or getattr(cache, "kv_modes_swa", (16, 16)) != (16, 16):
        return "deq"
    return "i8" if drafter_i8 else "deq"


def _dequant_full_slice(ctx, layer, row, a, b):
    """fp16 view of quantized-primary rows [a, b) of one layer (gather fallback /
    kv-slice). Works at any per-side precision, full layer or SWA ring. Grow-only
    GPU staging keyed by (layer, geometry) so two source layers never alias; the
    caller consumes it before the next call for the SAME key."""
    from exllamav2.cache import kvq_dequant
    cache = ctx["cache"]
    ki, vi, ks, vs = cache.kv_i8[layer]
    n = b - a
    kvh = cache.layer_num_kv_heads[layer]
    hd = cache.layer_head_dims[layer]
    stags = ctx.setdefault("kv_deq_staging_by_layer", {})
    key = (layer, kvh, hd)
    stag = stags.get(key)
    if stag is None or stag.shape[0] < n:
        stag = stags[key] = torch.empty(
            (max(n, 1), 2, kvh, hd), dtype = torch.half, device = ki.device)
    kvq_dequant(ki[row], vi[row],
                ks[row] if ks is not None else None,
                vs[row] if vs is not None else None,
                stag[:n, 0], stag[:n, 1], a, n, kvh, hd)
    return stag[:n, 0], stag[:n, 1]


def _kv_attn_slice(q, kq, vq, ks, vs, o, po, pl, kvl, B, nq, nkv, splits, hd,
                   row_map=None, window=0, page_table=None, pt_stride=0, max_seq_len=0):
    """Attention over one quantized KV slice (drafter cross-attention, local or
    IPC-mapped). The legacy symmetric-int8 case keeps the verified int8_decode
    kernel; any other per-side precision (q6/int4/mixed) or a sliding window takes
    the generic quantized kernel. Same persistent-buffer contract as int8_decode.
    page_table: unified-pool batch-row-indexed mapping (arena storage)."""
    from exllamav2.ext import exllamav2_ext as ext_c, none_tensor
    from exllamav2.cache import kv_pair_bits, kvq_attn, kv_i8_group
    _rm = row_map if row_map is not None else none_tensor
    _pt = page_table if page_table is not None else none_tensor
    if not window and kv_pair_bits((kq, vq, ks, vs), hd) == (8, 8):
        ext_c.int8_decode(q, kq, vq, ks, vs, o, po, pl, kvl, B, nq, nkv,
                          splits, 1.0, hd, _rm, kv_i8_group(ks, hd, kq),
                          _pt, pt_stride, max_seq_len)
    else:
        kvq_attn(q, kq, vq, ks, vs, o, po, pl, kvl, B, 1, nq, nkv,
                 splits, 1.0, hd, _rm, window=window,
                 page_table=page_table, pt_stride=pt_stride, max_seq_len=max_seq_len)


def _worker_kv_pack(ctx, lf, fl0, fl1, ls, sl0, sl1, mode = "fp16"):
    """MTP gather batching: this rank's K/V deltas for BOTH drafter source layers in
    ONE pinned CPU tensor (one pipe message instead of two commands + two replies).

    fp16/deq layout: [K_full | V_full | K_swa | V_swa], each (rows, kvh_local, hd).
    i8 layout: a 3-tuple (k8v8 uint8 [K_full|V_full] int8 bytes, ksvs fp16
    [K_scale|V_scale], swa fp16 [K_swa|V_swa]) -- the INT8 primary crosses the pipe
    directly (half the bytes), no re-quantize on the parent. The parent knows every
    shape from the request args and unpacks zero-copy views. Grow-only pinned
    staging; async D2H + a single sync.
    """
    cache = ctx["cache"]

    def clamp(layer, a, b):
        width = cache.kv_i8[layer][0].shape[1] if layer in cache.kv_i8 \
            else cache.key_states[layer].shape[1]
        a = max(0, min(a, width))
        b = max(a, min(b, width))
        return a, b

    fl0, fl1 = clamp(lf, fl0, fl1)
    sl0, sl1 = clamp(ls, sl0, sl1)
    if mode == "i8":
        ki, vi, ks, vs = cache.kv_i8[lf]
        df = fl1 - fl0
        fkh, hd = ki.shape[2], ki.shape[3]
        ng = ks.shape[3] if ks.dim() == 4 else 1   # scale groups per head
        skh = cache.key_states[ls].shape[2]
        ds = sl1 - sl0
        n8 = 2 * df * fkh * hd
        ns = 2 * df * fkh * ng
        nswa = 2 * ds * skh * cache.layer_head_dims[ls]
        stag = ctx.get("kv_pack_staging")
        if stag is None or stag.numel() < n8 + 2 * ns + 2 * nswa:
            stag = ctx["kv_pack_staging"] = torch.empty(
                max(n8 + 2 * ns + 2 * nswa, 1), dtype = torch.uint8, pin_memory = True)
        k8 = stag[:n8]
        ksvs = stag[n8:n8 + 2 * ns].view(torch.half)
        swa = stag[n8 + 2 * ns:n8 + 2 * ns + 2 * nswa].view(torch.half)
        o = 0
        for t in (ki[0, fl0:fl1], vi[0, fl0:fl1]):
            k8[o:o + t.numel()].view(t.shape).copy_(t, non_blocking = True)
            o += t.numel()
        o = 0
        for t in (ks[0, fl0:fl1], vs[0, fl0:fl1]):
            ksvs[o:o + t.numel()].view(t.shape).copy_(t, non_blocking = True)
            o += t.numel()
        o = 0
        for t in (cache.key_states[ls][0, sl0:sl1], cache.value_states[ls][0, sl0:sl1]):
            swa[o:o + t.numel()].view(t.shape).copy_(t, non_blocking = True)
            o += t.numel()
        torch.cuda.current_stream().synchronize()
        return (k8, ksvs, swa)
    if mode == "deq":
        kf, vf = _dequant_full_slice(ctx, lf, 0, fl0, fl1)
    else:
        kf = cache.key_states[lf][0, fl0:fl1].detach()
        vf = cache.value_states[lf][0, fl0:fl1].detach()
    if ls in getattr(cache, "kv_i8", {}):
        # Quantized SWA ring: dequantize the requested ring slice to fp16.
        ks, vs = _dequant_full_slice(ctx, ls, 0, sl0, sl1)
    else:
        ks = cache.key_states[ls][0, sl0:sl1].detach()
        vs = cache.value_states[ls][0, sl0:sl1].detach()
    n = kf.numel() + vf.numel() + ks.numel() + vs.numel()
    stag = ctx.get("kv_pack_staging_h")
    if stag is None or stag.numel() < n:
        stag = ctx["kv_pack_staging_h"] = torch.empty(n, dtype = torch.half, pin_memory = True)
    o = 0
    for t in (kf, vf, ks, vs):
        stag[o:o + t.numel()].view(t.shape).copy_(t, non_blocking = True)
        o += t.numel()
    torch.cuda.current_stream().synchronize()
    # Safe to return a view of the reusable staging: the pipe pickler copies CPU tensor
    # data into shared memory at send time (same mechanism the old kv-slice path used).
    return stag[:n]


class _MMEmbeddingRef:
    """Picklable stand-in for ExLlamaV2MMEmbedding sent to TP workers. Carries only
    the fields the embedding module reads (first_index / length / embeddings); the
    real object holds a model reference that cannot be pickled across the pipe."""

    __slots__ = ("first_index", "length", "embeddings")

    def __init__(self, first_index, length, embeddings):
        self.first_index = first_index
        self.length = length
        self.embeddings = embeddings


def _worker_forward(ctx, input_ids, past_len, seq_len, batch_size, last_id_only,
                    graph_verify = False, return_row_states = False, return_row_aux = False,
                    row = None):
    """
    Run this rank's share of one forward pass.

    Every rank runs the whole module stack; each one only computes its own column-parallel
    shard and the collectives reassemble the full width. Only rank 0 has lm_head, so only
    rank 0 returns logits.

    ``graph_verify`` marks the fixed-shape MTP verify window so forward_chunk may capture /
    replay it as a CUDA graph (Change98). Every rank must agree on it: the capture is a
    collective step, and a rank taking the eager path while the others replay would deadlock.

    ``return_row_states`` (bonus-forward elimination): also return the pre-final-norm hidden
    state of EVERY processed row, so the MTP driver can seed the next round's drafter from
    the last accepted draft's verify state instead of paying a separate bonus forward.
    Rank 0 returns ``(logits, row_states)``; the other ranks return None. Every rank must
    agree on this flag too -- it changes the captured graph's state mode.

    ``return_row_aux`` (DFlash): return the per-row aux states instead of the final-norm
    states -- rank 0 ``(logits, aux)`` (aux is (rows, n_features*hidden), CPU); workers
    their aux shard when seqpar-sharded, else None (see _aux_shard_or_none). The verify
    window is decode_repl (full width), so this is normally rank-0-only; the graph's aux
    buffer is static -- the parent consumes it before the next replay.
    """
    model = ctx["model"]
    cache = ctx["cache"]

    # Hybrid backbone (Qwen3.5 / Qwen4-Exp): the MTP verify window writes GDN/PLE
    # state for ALL rows, including rejected ones. Stage the per-token inputs so
    # the distributed rewind (set-seqlen -> gdn_rewind_to) can restore the exact
    # accepted-prefix state. Every rank agrees (same flags).
    if graph_verify and return_row_states and hasattr(cache, "gdn_staging"):
        cache.gdn_staging = True

    # BUG 63: the embedding table is device-resident in a worker (tp_load_rank moves it off
    # the host), so the token ids have to be on that device too.
    dev = ctx["device"]
    if input_ids.device.index != dev:
        input_ids = input_ids.to(dev)

    # Multi-row paged cache: a scalar forward for job row r must scope the slot
    # bookkeeping to that row. The bare cache resolves the page tables / SWA ring
    # prep / eager row map to slot 0, so a per-row verify on row r > 0 would attend
    # to (and write over) slot 0's KV -- garbage from the first decode round. Set
    # the same _row marker the row views carry (every paged path already honors it)
    # while keeping the FULL cache identity, so the per-shape verify graph stays
    # shared across rows (a row-view identity would drop/recapture it on every row
    # switch -- TPGraphManager keys runners by shape, not cache).
    _scoped_row = None
    if row is not None and cache is not None and getattr(cache, "paged", False) \
            and getattr(cache, "batch_size", 1) > 1:
        _scoped_row = row
        cache._row = row
        cache.window_beg = cache.window_begs[row]

    # The scalar forward position is past_len. The paged cache derives forward_chunk
    # past_len from the GLOBAL current_seq_len, which mtp_set_seq_len_row leaves stale
    # (it only sets seq_lens[row]). Without this the DFlash per-row verify graph stages
    # position 0 and writes the bonus/draft KV over the prompt (frontier KV never written).
    if cache is not None:
        cache.current_seq_len = past_len
    try:
        r = model.forward(
            input_ids,
            cache = cache,
            last_id_only = last_id_only,
            graph_verify = graph_verify,
            return_row_states = return_row_states,
            return_row_aux = return_row_aux,
        )
    finally:
        if _scoped_row is not None:
            # The ring prep may have shifted this slot's window; persist it and drop
            # the marker so later batched steps never see a stale _row override.
            cache.window_begs[_scoped_row] = cache.window_beg
            del cache._row
    if r is None:
        return None
    if return_row_aux:
        logits, _state, aux = r
        aux = aux[0].detach().cpu() if aux is not None else None
        if ctx["rank"] != 0:
            return _aux_shard_or_none(model, aux)
        return (logits, aux)
    if return_row_states:
        if ctx["rank"] != 0:
            return None
        logits, states = r
        return (logits, states)
    if isinstance(r, tuple):
        r = r[0]
    if isinstance(r, dict):
        return r.get("logits", None)
    return r


def _worker_forward_batch(ctx, input_ids, seq_lens, window_begs, row_map,
                          last_id_only, graph_verify, return_row_states,
                          return_row_aux=False):
    """Multi-batch graphed step on this rank. The master's per-row bookkeeping is
    authoritative: adopt it, then run the same deterministic ring prep + graphed step
    every rank runs. Only rank 0 returns (logits[, row_states | row_aux])."""
    model = ctx["model"]
    cache = ctx["cache"]
    dev = ctx["device"]
    if input_ids.device.index != dev:
        input_ids = input_ids.to(dev)
    # Per-BATCH-ROW lists (length B, the round's active subset): adopt them into the
    # cache rows named by row_map, leaving every other slot's bookkeeping intact.
    # forward_tp_batch persists its ring shifts back into cache.window_begs[r].
    seq_lens = list(seq_lens)
    wb = list(window_begs)
    row_map = list(row_map)
    for b, r in enumerate(row_map):
        cache.seq_lens[r] = seq_lens[b]
        cache.window_begs[r] = wb[b]
    r = model.forward_tp_batch(
        input_ids, cache, seq_lens, wb, row_map,
        last_id_only = last_id_only, graph_verify = graph_verify,
        return_row_states = return_row_states,
        return_row_aux = return_row_aux,
    )
    if ctx["rank"] != 0:
        return None
    return r


def _worker_forward_row(ctx, row, input_ids, last_id_only, preprocess_only):
    """Eager prefill chunk into one cache row via its persistent row view. The scalar
    chunk loop / SWA ring protocol runs unchanged, scoped to the row. Graphs are
    disabled: a row view is a different cache identity than the batched graphs' full
    cache, and prefill is eager by design."""
    model = ctx["model"]
    cache = ctx["cache"]
    dev = ctx["device"]
    if input_ids.device.index != dev:
        input_ids = input_ids.to(dev)
    r = model.forward(input_ids, cache = cache.row_view(row),
                      last_id_only = last_id_only, preprocess_only = preprocess_only,
                      use_graphs = False)
    if ctx["rank"] != 0:
        return None
    return r


def _worker_forward_prefill_batch(ctx, input_ids, seq_lens, window_begs, row_map,
                                  return_row_states, preprocess_only, last_id_only):
    """Eager batched prefill on this rank over the full multi-row cache. Adopt the
    master's per-row bookkeeping, then run the same deterministic ring prep + eager
    module loop every rank runs (lockstep collectives). Only rank 0 returns results."""
    model = ctx["model"]
    cache = ctx["cache"]
    dev = ctx["device"]
    if input_ids.device.index != dev:
        input_ids = input_ids.to(dev)
    for b, r in enumerate(row_map):
        cache.seq_lens[r] = seq_lens[b]
        cache.window_begs[r] = window_begs[b]
    out = model.forward_prefill_batch(
        input_ids, cache, seq_lens, window_begs, row_map,
        return_row_states = return_row_states,
        preprocess_only = preprocess_only, last_id_only = last_id_only)
    if ctx["rank"] != 0:
        return None
    return out


def _worker_forward_state_row(ctx, row, input_ids, last_id_only, return_row_aux = False):
    """Solo decode-shaped forward on one row returning (logits, last_state) on rank 0
    (or (logits, last_state, aux) when return_row_aux -- DFlash forced-token feed).
    Eager (use_graphs=False): the heal/recommit path must not capture row-view graphs
    that would thrash the batched graphs' cache identity."""
    model = ctx["model"]
    cache = ctx["cache"]
    dev = ctx["device"]
    if input_ids.device.index != dev:
        input_ids = input_ids.to(dev)
    from exllamav2 import crash_debug as _cd
    _cd.crumb("state-row:begin", "row=%s qlen=%s past=%s wb=%s dev=%s"
              % (row, input_ids.shape[-1], cache.seq_lens[row], cache.window_begs[row], dev))
    r = model.forward(input_ids, cache = cache.row_view(row),
                      last_id_only = last_id_only, return_last_state = True,
                      return_row_aux = return_row_aux,
                      cpu_logits = True, use_graphs = False)
    _cd.crumb("state-row:end", "row=%s qlen=%s" % (row, input_ids.shape[-1]))
    if ctx["rank"] != 0:
        return None
    if isinstance(r, tuple):
        # DFlash aux: drop the batch dim so feed_context sees (rows, feat), matching
        # the scalar forward_state path (_worker_forward_state's aux[0]).
        if return_row_aux and len(r) == 3 and r[2] is not None and r[2].dim() == 3:
            r = (r[0], r[1], r[2][0])
        return r
    return (r, None)


def _worker_forward_row_states(ctx, row, input_ids):
    """Eager prefill chunk on one row returning (logits, row_states (1,T,H)) on rank 0.
    Built-in MTP drafter prefill consumes the per-position target states."""
    model = ctx["model"]
    cache = ctx["cache"]
    dev = ctx["device"]
    if input_ids.device.index != dev:
        input_ids = input_ids.to(dev)
    r = model.forward(input_ids, cache = cache.row_view(row),
                      last_id_only = True, return_row_states = True,
                      cpu_logits = True, use_graphs = False)
    if ctx["rank"] != 0:
        return None
    return r


def _worker_kv_pack_batch(ctx, lf, ls, specs, mode = "fp16"):
    """Multi-batch MTP gather: this rank's per-row K/V deltas for both drafter source
    layers in ONE pinned CPU tensor. ``specs`` is a list of (row, fl0, fl1, sl0, sl1)
    in the parent's request order; the flat layout concatenates each row's
    [K_full | V_full | K_swa | V_swa] block, so the parent unpacks zero-copy views
    with the shapes it already knows. i8 mode: 3-tuple (int8 K/V bytes, fp16 scales,
    fp16 SWA), each concatenating the rows in spec order (see _worker_kv_pack)."""
    cache = ctx["cache"]

    def clamp(layer, a, b):
        width = cache.kv_i8[layer][0].shape[1] if layer in cache.kv_i8 \
            else cache.key_states[layer].shape[1]
        a = max(0, min(a, width))
        b = max(a, min(b, width))
        return a, b

    if mode == "i8":
        ki, vi, ks, vs = cache.kv_i8[lf]
        fkh, hd = ki.shape[2], ki.shape[3]
        ng = ks.shape[3] if ks.dim() == 4 else 1   # scale groups per head
        skh = cache.key_states[ls].shape[2]
        shd = cache.layer_head_dims[ls]
        n8 = ns = nswa = 0
        clamped = []
        for row, fl0, fl1, sl0, sl1 in specs:
            fl0, fl1 = clamp(lf, fl0, fl1)
            sl0, sl1 = clamp(ls, sl0, sl1)
            clamped.append((row, fl0, fl1, sl0, sl1))
            n8 += 2 * (fl1 - fl0) * fkh * hd
            ns += 2 * (fl1 - fl0) * fkh * ng
            nswa += 2 * (sl1 - sl0) * skh * shd
        stag = ctx.get("kv_pack_staging")
        if stag is None or stag.numel() < n8 + 2 * ns + 2 * nswa:
            stag = ctx["kv_pack_staging"] = torch.empty(
                max(n8 + 2 * ns + 2 * nswa, 1), dtype = torch.uint8, pin_memory = True)
        k8 = stag[:n8]
        ksvs = stag[n8:n8 + 2 * ns].view(torch.half)
        swa = stag[n8 + 2 * ns:n8 + 2 * ns + 2 * nswa].view(torch.half)
        o8 = os_ = osw = 0
        for row, fl0, fl1, sl0, sl1 in clamped:
            for t in (ki[row, fl0:fl1], vi[row, fl0:fl1]):
                k8[o8:o8 + t.numel()].view(t.shape).copy_(t, non_blocking = True)
                o8 += t.numel()
            for t in (ks[row, fl0:fl1], vs[row, fl0:fl1]):
                ksvs[os_:os_ + t.numel()].view(t.shape).copy_(t, non_blocking = True)
                os_ += t.numel()
            for t in (cache.key_states[ls][row, sl0:sl1],
                      cache.value_states[ls][row, sl0:sl1]):
                swa[osw:osw + t.numel()].view(t.shape).copy_(t, non_blocking = True)
                osw += t.numel()
        torch.cuda.current_stream().synchronize()
        return (k8, ksvs, swa)

    parts = []
    n = 0
    for row, fl0, fl1, sl0, sl1 in specs:
        fl0, fl1 = clamp(lf, fl0, fl1)
        sl0, sl1 = clamp(ls, sl0, sl1)
        if mode == "deq":
            # D2H immediately: the dequant staging is reused by the next row.
            kf, vf = _dequant_full_slice(ctx, lf, row, fl0, fl1)
            full = (kf.cpu(), vf.cpu())
        else:
            full = (cache.key_states[lf][row, fl0:fl1],
                    cache.value_states[lf][row, fl0:fl1])
        for t in full + (cache.key_states[ls][row, sl0:sl1],
                         cache.value_states[ls][row, sl0:sl1]):
            parts.append(t.detach())
            n += t.numel()
    stag = ctx.get("kv_pack_staging_h")
    if stag is None or stag.numel() < n:
        stag = ctx["kv_pack_staging_h"] = torch.empty(max(n, 1), dtype = torch.half,
                                                      pin_memory = True)
    o = 0
    for t in parts:
        stag[o:o + t.numel()].view(t.shape).copy_(t, non_blocking = True)
        o += t.numel()
    torch.cuda.current_stream().synchronize()
    return stag[:n]


# ---------------------------------------------------------------------------
# Parent-side handle
# ---------------------------------------------------------------------------

class TPWorkerHandle:
    """Parent-side proxy for one worker process."""

    def __init__(self, device, conn, proc):
        self.device = device
        self.conn = conn
        self.proc = proc
        self.dead = False

    def _pipe_died(self, op, e):
        # EOF/BrokenPipe means the worker PROCESS is gone (host OOM-kill, native
        # crash) -- not a Python exception inside it (that returns ("error", tb)).
        # Mark the handle so the group can be declared dead and rebuilt instead of
        # cascading BrokenPipe FATALs on every later request.
        self.dead = True
        return RuntimeError(
            "TP worker %d process died (pipe %s on %s); the TP group must be "
            "rebuilt (model reload)" % (self.device, type(e).__name__, op))

    def send(self, cmd, args = None):
        try:
            self.conn.send((cmd, args))
        except (EOFError, BrokenPipeError, ConnectionResetError) as e:
            raise self._pipe_died("send '%s'" % cmd, e) from e

    def recv(self):
        try:
            status, payload = self.conn.recv()
        except (EOFError, BrokenPipeError, ConnectionResetError) as e:
            raise self._pipe_died("recv", e) from e
        if status == "error":
            raise RuntimeError("TP worker %d failed:\n%s" % (self.device, payload))
        return payload

    def call(self, cmd, args = None):
        self.send(cmd, args)
        return self.recv()

    def close(self):
        try:
            self.conn.send("quit")
        except Exception:
            pass
        self.join_and_escalate()

    def join_and_escalate(self):
        self.proc.join(timeout = 5)
        if self.proc.is_alive():
            self.proc.terminate()
            self.proc.join(timeout = 5)
        if self.proc.is_alive():
            # BUG 92: a worker parked inside an NCCL collective may not exit on
            # SIGTERM either; escalate so close() never leaves a VRAM-holding
            # process behind.
            os.kill(self.proc.pid, signal.SIGKILL)
            self.proc.join(timeout = 5)
        try:
            self.conn.close()
        except Exception:
            pass


from exllamav2.mtp_mp import MTPMPDriver   # MTP driver for the MP backend


def _fanout_drain(fn):
    """Wrap a TP fanout so ANY exception drains undrained worker replies before
    re-raising. A fanout whose master-side step raises AFTER send() but BEFORE its
    recv() loop leaves the workers' ("ok", None) acks in the pipe; a later
    result-using fanout (draft_head_rows_assist) then unpacks a stale None -- the
    worker-pipe desync crash. Draining on the error path keeps the pipe aligned.
    Happy path is untouched (no extra recv/poll); a worker blocked mid-NCCL holds
    no reply, so the bounded drain poll times out harmlessly. See
    _drain_pending_replies. Applied to every fanout that sends to workers."""
    @functools.wraps(fn)
    def wrapper(self, *a, **k):
        try:
            return fn(self, *a, **k)
        except Exception:
            self._drain_pending_replies()
            # The master dispatched to workers then raised mid-rendezvous (e.g. a
            # prefill OOM): the group's collective state is desynced and cannot be
            # repaired by draining pipe bytes. Declare it failed so the owner's
            # workers_alive() gate triggers a full reload instead of reusing the
            # poisoned group (which wedges the next forward in blocking NCCL until
            # the watchdog SIGABRTs the workers -- the 2026-12-20 zombie cascade).
            self._group_failed = True
            raise
    return wrapper


class TPProcessGroup:
    """
    Spawns and owns one worker process per GPU.

    `master_device` stays in the parent process so the logits are already local and the
    sampling step needs no extra hop.
    """

    def __init__(self, model_dir, gpu_split, max_seq_len, cache_tokens, cache_base_name,
                 master_device = 0, verbose = False, max_batch = 1, max_input_len = 2048):
        import multiprocessing
        multiprocessing.set_start_method("spawn", force = True)
        torch.multiprocessing.set_sharing_strategy("file_system")

        self.model_dir = model_dir
        self.gpu_split = gpu_split
        self.max_seq_len = max_seq_len
        self.max_input_len = max_input_len
        self.cache_tokens = cache_tokens
        self.cache_base_name = cache_base_name
        self.master_device = master_device
        self.verbose = verbose
        # Multi-batch (slot scheduler): number of independent cache rows. The KV cache
        # and the MTP shadows scale linearly with this; 1 keeps the verified single-
        # sequence path untouched.
        self.max_batch = max(1, int(max_batch))
        self.workers: dict[int, TPWorkerHandle] = {}
        # Set when a fanout's master-side step raises after dispatching to workers:
        # the collective rendezvous is desynced (workers wait mid-NCCL for ops the
        # master will never issue). The pipe drain keeps bytes aligned but cannot
        # repair that, so the group must be rebuilt (model reload) rather than reused
        # -- reusing it wedges the next forward in a blocking NCCL collective.
        self._group_failed = False
        self.master_ctx = None
        self.model = None
        self.cache = None
        # MTP: drafter (single-device, parent process) + its draft window. See
        # exllamav2/mtp_mp.py (MTPMPDriver) for the round protocol.
        self.mtp_drafter = None
        self.num_speculative_tokens = 6
        self._mtp_kv = None
        # RoPE-table shims for drafters on NON-master devices (get_device_context).
        self._rope_ctx_shims = {}
        self._init_method = None
        self._world_size = len(gpu_split)
        # Client-disconnect abort: set by the API layer (job.cancel), polled by
        # model.forward at every prefill chunk boundary on the master rank and
        # broadcast to the workers with a MAX all_reduce (same-boundary abort).
        self.abort_flag = multiprocessing.Event()
        # Prompt-boundary ring snapshot (prompt cache restore path): every rank's
        # SWA ring at the end of the lineage's first prompt, ~ring x kv heads x hd
        # x 2 x 2B x n_swa_layers per rank (~262 MB for Gemma-4 on 4 GPUs).
        self._ring_backup_local = None
        self._ring_backup_seq = -1
        self._ring_backup_wb = 0

    def start(self):
        port = _find_free_port()
        self._init_method = "tcp://127.0.0.1:%d" % port
        uuid_hex = uuid.uuid4().hex
        _hd = os.environ.get("EXL2_HANG_DUMP")
        if _hd:
            import faulthandler
            faulthandler.dump_traceback_later(float(_hd), exit = True)

        for rank, device in enumerate(range(len(self.gpu_split))):
            if device == self.master_device:
                continue
            parent_conn, child_conn = Pipe()
            proc = Process(
                target = mp_worker,
                args = (child_conn, device, self._world_size, rank, self._init_method,
                        uuid_hex, self.model_dir, self.gpu_split, self.max_seq_len,
                        self.max_seq_len * self.max_batch, self.cache_base_name,
                        self.max_batch, self.max_input_len),
                daemon = True,
            )
            proc.start()
            self.workers[device] = TPWorkerHandle(device, parent_conn, proc)

        # The master also joins the process group, so collectives work.
        self.master_ctx = _init_pg(self.master_device, self._world_size,
                                  self.master_device, self._init_method, uuid_hex)

        # The master loads its own shard in-process, exactly as the workers do. It keeps
        # lm_head, so the logits are already local and sampling needs no extra hop.
        from exllamav2 import ExLlamaV2, ExLlamaV2Config
        from exllamav2 import cache as _cache_mod
        from exllamav2.cache import ExLlamaV2Cache_SWA, tp_rank_cache

        cfg = ExLlamaV2Config()
        cfg.model_dir = self.model_dir
        cfg.prepare()
        cfg.arch_compat_overrides()
        cfg.max_seq_len = self.max_seq_len
        cfg.max_input_len = self.max_input_len

        _cache_base = getattr(_cache_mod, self.cache_base_name, None) or ExLlamaV2Cache_SWA

        model = ExLlamaV2(cfg)
        # VRAM reservation must match the actual cache (tp_rank_cache allocates
        # max_seq_len per row x max_batch). cache_tokens is the paged cache_size, which
        # ALREADY spans all batch rows -- multiplying it by max_batch again double-counts
        # batch and zeroes the split (ZeroDivisionError in integer_split).
        model.load_tp_rank(self.master_device, self.gpu_split,
                           expect_cache_tokens = self.max_seq_len * self.max_batch,
                           expect_cache_base = _cache_base,
                           load_head = True,
                           max_batch = self.max_batch)
        cache = tp_rank_cache(model, self.master_device, base = _cache_base,
                              max_seq_len = self.max_seq_len, batch_size = self.max_batch)

        self.model = model
        self.cache = cache
        # _worker_forward() reads the model and cache out of the ctx dict, so the master's
        # copies have to live there too, not just on this object.
        self.master_ctx["model"] = model
        self.master_ctx["cfg"] = cfg
        self.master_ctx["cache"] = cache
        # Abortable prefill: only the master polls the API-layer event; the workers
        # contribute 0 to the per-chunk MAX all_reduce (see model.forward).
        model.tp_context.abort_flag = self.abort_flag

        # Wait for every worker to finish loading.
        for device, w in sorted(self.workers.items()):
            w.recv()

    # ------------------------------------------------------------------ MTP
    @property
    def config(self):
        return self.model.config

    @property
    def modules(self):
        return self.model.modules

    @property
    def head_layer_idx(self):
        return self.model.head_layer_idx

    def get_device_context(self, device_idx, scratch = True):
        if device_idx == -1:
            return None
        if device_idx == self.master_device:
            return self.model.get_device_context(device_idx, scratch)
        # Drafter on a WORKER GPU (draft_device != master): the master model's
        # device_context list is [None] * devs with a real context only at its own
        # rank (load_tp_rank), so forwarding would return None (fix.txt crash).
        # The only consumer is the MTP drafter's _get_rope (scratch=False), which
        # needs ctx.sin/cos on the drafter device. Borrow the owning worker's
        # tables via CUDA IPC -- zero-copy (the fork already pipes CUDA tensors
        # for states); they live in the worker's persistent device context, so
        # the mappings stay valid for the group's lifetime. No extra VRAM.
        shim = self._rope_ctx_shims.get(device_idx)
        if shim is None:
            import types
            sin, cos = self.workers[device_idx].call("rope-tables")
            shim = types.SimpleNamespace(sin = sin, cos = cos, ready = True)
            self._rope_ctx_shims[device_idx] = shim
        return shim

    def enable_mtp(self, drafter, num_draft_tokens = 6):
        """Attach the MTP drafter so :meth:`forward_state` / :meth:`gather_kv_mtp`
        serve the draft-verify loop. The drafter is a parent-process, single-device
        model; it reads the target's sharded K/V via :meth:`gather_kv_mtp`.

        DFlash drafters (is_dflash) take a different wiring: no K/V shadow (the
        draft KV is derived from target hidden states, owned by the drafter),
        aux-tap capture configured on every rank, and a full lm_head copy
        assembled from the vocab shards for the draft logits GEMM."""
        self.mtp_drafter = drafter
        self.num_speculative_tokens = int(num_draft_tokens)
        if os.environ.get("EXL2_VRAM_TRACE", "1") != "0":
            self._vram_breakdown()
        if getattr(drafter, "is_dflash", False):
            self._enable_dflash(drafter)
            return
        if getattr(drafter, "is_builtin", False):
            # Built-in MTP (Qwen3.5 / Qwen4-Exp): the drafter keeps its OWN KV and
            # borrows the target's embed/head; no joined target-KV shadow exists.
            self._mtp_kv = None
            self._enable_builtin_mtp(drafter)
            return
        # INT8-primary target KV: the drafter's joined full-layer shadow goes INT8
        # too (the gather pipes INT8 directly -- half the bytes, no fp16 full-depth
        # shadow on the drafter device). The P10 INT8 drafter attention path serves
        # it; GQA-incompatible drafters keep fp16 via worker-side dequant ("deq").
        if getattr(self.cache, "kv_modes_full", (16, 16)) == (8, 8) \
                and getattr(self.cache, "kv_modes_swa", (16, 16)) == (16, 16) \
                and drafter.num_q_heads % drafter.num_global_kv_heads == 0:
            drafter._int8_kv = True
        # NO SHADOW: the drafter cross-attention reads each rank's NATIVE target-cache
        # KV slice via the distributed draft_cross_attn collective (no gathered copy on
        # the master). The joined KV shadow is not allocated -- reclaiming ~1.9 GB on the
        # draft device at B=4/102400 (the drafter-init OOM). gather_kv_mtp supplies only
        # the per-row lengths the drafter needs.
        self._mtp_kv = None
        # Map peer source-layer KV via IPC so the drafter attends in place via P2P
        # (graph-safe, no gathered shadow, no per-step pipe).
        self.setup_xattn_ipc(drafter)
        # TP head: load the assistant head shards on every rank (master keeps none).
        if getattr(drafter, "_tp_head", False):
            self.load_draft_head_shards(drafter.draft_dir)
        if os.environ.get("EXL2_VRAM_TRACE", "1") != "0":
            self._vram_breakdown()

        # Cold-start fix (results.md, 2026-11-20): FlashInfer JIT-compiles each kernel
        # geometry on FIRST use. The first server run paid ~33 s in prefill (1315 tokens
        # at 40 T/s) plus ~19.4 s inside the first draft phase (the running draft average
        # fits C/N + 11.9 ms with C ≈ 19.4 s at every checkpoint) -- about a minute to
        # first text. The second run started fast ONLY because the JIT disk cache was
        # warm, not because of EXL2_TP_SEQPAR. Compile at LOAD time instead: a 2-token
        # dummy prefill (target FI prefill kernels) + one draft step (drafter hd512/hd256
        # single_decode kernels), then reset the cache. EXL2_MTP_WARMUP=0 skips; failure
        # is non-fatal (the first request would just pay the JIT as before).
        if os.environ.get("EXL2_MTP_WARMUP", "1") != "0":
            try:
                import time as _time
                _t0 = _time.perf_counter()
                print("[mtp] warmup: pre-compiling FlashInfer kernels "
                      "(slow only on the very first load)...", flush=True)
                dummy = torch.tensor([[0, 0]], dtype = torch.long)
                _logits, _state = self.forward_state(dummy, last_id_only = True,
                                                     cpu_logits = True)
                if self.max_batch == 1:
                    drafter.gather_target(self)
                    # last_state is (1, q_len, H) from the eager multi-token prefill -- the
                    # drafter consumes only the LAST row (same slice mtp_mp.begin() applies).
                    drafter.draft_window(torch.tensor([[0]], dtype = torch.long),
                                         _state[:, -1:, :].float().cpu(), 2, 1)
                # At max_batch > 1 the joined shadow is 4-D (per-row); the scalar
                # gather/draft above assumes the 3-D layout. The batch warmup below
                # compiles the drafter kernels through the batched path instead.
                self.mtp_reset_cache()
                print(f"[mtp] warmup done in {_time.perf_counter() - _t0:.1f}s", flush=True)
            except Exception as e:
                print(f"[mtp] warmup skipped ({type(e).__name__}: {e}); first request "
                      f"will pay FlashInfer JIT", flush=True)
                try:
                    self.mtp_reset_cache()
                except Exception:
                    pass

        # Multi-batch warmup: pre-capture EVERY batch size's decode + verify graphs
        # and JIT the batched drafter kernels at load, so the first concurrent request
        # doesn't pay for them. With EXL2_MTP_DRAFT_GRAPH=1 the whole-window batch
        # draft graph is captured here too (kv-length-safe: replanned per round).
        if self.max_batch > 1 and os.environ.get("EXL2_MTP_WARMUP", "1") != "0":
            try:
                import time as _time
                _t0 = _time.perf_counter()
                print("[mtp] batch warmup: pre-compiling multi-batch kernels "
                      f"(B=1..{self.max_batch})...", flush=True)
                W = self.num_speculative_tokens
                draft_graph = os.environ.get("EXL2_MTP_DRAFT_GRAPH", "1") == "1"
                for B in range(1, self.max_batch + 1):
                    dummy = torch.zeros((B, 1), dtype = torch.long)
                    self.forward_batch(dummy, [0] * B, list(range(B)), last_id_only = True)
                    # Verify shape (B, W+1) with per-row states: captures the round
                    # graph and JITs the q_len>1 attention kernels (paged prefill +
                    # batched SWA decode-rows).
                    self.forward_batch(torch.zeros((B, W + 1), dtype = torch.long),
                                       [1] * B, list(range(B)), last_id_only = False,
                                       graph_verify = True, return_row_states = True)
                    self.mtp_set_seq_lens([1] * B + [0] * (self.max_batch - B))
                    self.gather_kv_mtp_batch(list(range(B)))
                    drafter.gather_target_batch(list(range(B)))
                    drafter.draft_window_batch(
                        torch.zeros((B, 1), dtype = torch.long),
                        torch.zeros((B, 1, drafter.backbone_hidden_size)),
                        [1] * B, 1)
                    if os.environ.get("EXL2_EAGLE_TP_DEBUG", "0") != "0":
                        print(f"[eagle-warmup] B={B} draft_graph={int(draft_graph)} "
                              f"tp={int(getattr(drafter, '_tp_enabled', False))} "
                              f"graphs={list(getattr(drafter, '_draft_graphs', {}))} "
                              f"extra_window={int(draft_graph)}", flush=True)
                    if draft_graph:
                        drafter.draft_window_batch(
                            torch.zeros((B, 1), dtype = torch.long),
                            torch.zeros((B, 1, drafter.backbone_hidden_size)),
                            [1] * B, W)
                    for r in range(B):
                        self.mtp_reset_row(r)
                print(f"[mtp] batch warmup done in {_time.perf_counter() - _t0:.1f}s",
                      flush=True)
            except Exception as e:
                print(f"[mtp] batch warmup skipped ({type(e).__name__}: {e}); first "
                      f"concurrent request will pay the capture/JIT", flush=True)
                try:
                    for r in range(self.max_batch):
                        self.mtp_reset_row(r)
                except Exception:
                    pass

    def _enable_builtin_mtp(self, drafter):
        """Built-in MTP wiring: no target-KV shadow, no aux taps. Just a load-time
        warmup of the target's eager hybrid forward + one drafter window, then a
        full cache reset. Failure is non-fatal (first request pays the cost)."""
        # EAGLE verification warmup (EXL2_EAGLE_VERIFY=1): on the loaded server,
        # distinguish an implementation fault from finetune incompatibility using
        # the target's OWN output as the reference. Independent of the JIT warmup.
        if os.environ.get("EXL2_EAGLE_VERIFY", "0") != "0":
            _d = getattr(drafter, "d", drafter)
            if hasattr(_d, "verify_warmup"):
                try:
                    _d.verify_warmup(self)
                except Exception as e:
                    print(f"[eagle-verify] skipped ({type(e).__name__}: {e})", flush=True)
                    try:
                        self.mtp_reset_cache()
                    except Exception:
                        pass
        if os.environ.get("EXL2_MTP_WARMUP", "1") == "0":
            return
        try:
            import time as _time
            _t0 = _time.perf_counter()
            print("[mtp] built-in warmup: target forward + drafter window...", flush=True)
            dummy = torch.tensor([[0, 0]], dtype=torch.long)
            _logits, _state = self.forward_state(dummy, last_id_only=True, cpu_logits=True)
            drafter.gather_target(self)
            drafter.draft_window(torch.tensor([[0]], dtype=torch.long),
                                 _state[:, -1:, :].float().cpu(), 2, 1)
            self.mtp_reset_cache()
            print(f"[mtp] built-in warmup done in {_time.perf_counter() - _t0:.1f}s", flush=True)
        except Exception as e:
            print(f"[mtp] built-in warmup skipped ({type(e).__name__}: {e})", flush=True)
            try:
                self.mtp_reset_cache()
            except Exception:
                pass

    @_fanout_drain
    def disable_mtp(self):
        """Tear down drafter wiring and FREE its device memory. Called when drafter
        init fails (e.g. DFlash alloc_kv OOM): enable_mtp sets self.mtp_drafter and
        _enable_dflash assembles the full lm_head copy + drafter weights on the master
        GPU BEFORE the KV allocation that OOMs. Without this cleanup those several GiB
        stay resident (tp_group still references the drafter even after the owner drops
        its own handle), leaving <200 MiB free on GPU0 -> the first long prefill OOMs
        mid-collective and desyncs the TP group (the 2026-12-20 dead-worker zombie
        cascade). The owner must also drop its own mtp_drafter reference."""
        drafter = self.mtp_drafter
        self.mtp_drafter = None
        self._mtp_kv = None
        if self.model is not None:
            self.model._dflash_aux_taps = None
        # Clear aux taps on every rank (empty list; the capture is collective).
        for _, w in sorted(self.workers.items()):
            try:
                w.send("set-aux-taps", ([],))
                w.recv()
            except Exception:
                pass
        del drafter
        import gc
        gc.collect()
        torch.cuda.empty_cache()

    def _enable_dflash(self, drafter):
        """DFlash wiring: aux taps on every rank, the full lm_head copy (vocab
        shards gathered), the drafter's KV allocation, and load-time warmup of
        the aux path + the drafter's FlashInfer prefill kernels."""
        # Aux taps: decoder layer L's output is the residual BEFORE the first
        # module of layer L+1 runs. Derive the indices from the module keys --
        # Gemma-4 uses THREE modules per layer (attn, mlp, layer_scalar), so a
        # fixed stride would tap the wrong stream. tap = last module of L, + 1.
        import re
        last_of_layer = {}
        for i, m in enumerate(self.model.modules[: self.model.head_layer_idx]):
            mt = re.search(r"\.layers\.(\d+)(?:\.|$)", m.key)
            if mt:
                last_of_layer[int(mt.group(1))] = i
        assert all(L in last_of_layer for L in drafter.target_layer_ids), \
            "DFlash aux taps: target layer modules not found"
        taps = [last_of_layer[L] + 1 for L in drafter.target_layer_ids]
        self.model._dflash_aux_taps = taps
        for device, w in sorted(self.workers.items()):
            w.send("set-aux-taps", (taps,))
        for device, w in sorted(self.workers.items()):
            w.recv()

        # Full lm_head for the draft logits GEMM. Vocab-parallel head: gather every
        # rank's shard (the VC split assigns contiguous rank-ordered row ranges);
        # replicated head (EXL2_TP_VOCAB_HEAD=0): the master already holds it all.
        head_mod = self.model.modules[self.model.head_layer_idx]
        # Weight-only quantized head (EXL2_HEAD_WEIGHTS int8/q6/int4): linear.weight
        # holds the PACKED codes, not weights -- dequantize before assembly (the
        # head-shard workers already do). Casting packed codes to fp16 puts ~1000x
        # magnitude garbage rows in the drafter's borrowed head, so every draft
        # argmax lands in the corrupted vocab range: draft_agree 0, acc 0, bypass.
        _hw = (head_mod.head_int8_dequant() if getattr(head_mod, "_head_int8", False)
               else head_mod.linear.weight)
        if getattr(head_mod, "_tp_vocab_parallel", False):
            shards = [_hw.detach().cpu()]
            for device, w in sorted(self.workers.items()):
                shards.append(w.call("head-shard"))
            weight = torch.cat(shards, dim = 0)
        else:
            weight = _hw.detach().clone()
        drafter.set_head(weight, head_mod.padding)

        # Draft KV at LOAD time with a clean allocator (the _alloc_mtp_kv lesson:
        # lazy allocation after a long prefill OOMs on a fragmented allocator).
        # Row-indexed for the batch driver (one draft context per cache row). The
        # per-row depth is bounded by the per-row cache share (cache_tokens split
        # across max_batch rows), NOT the full max_seq_len times every row -- the
        # latter allocated max_batch x full-depth KV and OOMed the master at B>1
        # (max_seq_len defaults to cache_size when unset, so B=4 tried ~25 GB).
        _draft_depth = min(self.max_seq_len, self.cache_tokens // self.max_batch)
        drafter.alloc_kv(_draft_depth, max_batch=self.max_batch)
        self._mtp_kv = None   # DFlash keeps no MTP gather shadow
        # TP-sharded drafter (EXL2_DFLASH_TP=1, opt-in): shard weights + KV across the
        # ranks, drop the borrowed head (reuse target vocab shards). No-op when disabled
        # or requirements unmet (master-only path byte-unchanged).
        drafter.setup_tp(self)
        if os.environ.get("EXL2_VRAM_TRACE", "1") != "0":
            self._vram_breakdown()

        # VRAM fit check: the drafter stack (~6.4 GB @32k cache) is master-only by
        # default. On 2-GPU splits the doubled weight shard leaves <1 GB on the
        # master for prefill transients -> first-chunk OOM. The drafter is fully
        # device-parameterized; a worker GPU usually has the room. Warn, don't
        # auto-move (placement stays the user's knob).
        free_b, _ = torch.cuda.mem_get_info(drafter.dev)
        if free_b < 1536 * 2**20:
            best = max(range(torch.cuda.device_count()),
                       key = lambda i: torch.cuda.mem_get_info(i)[0])
            best_free = torch.cuda.mem_get_info(best)[0]
            print(f"[dflash] WARNING: only {free_b / 2**20:.0f} MiB free on "
                  f"cuda:{drafter.device} after drafter allocation -- prefill may "
                  f"OOM. Consider draft_device: {best} "
                  f"({best_free / 2**20:.0f} MiB free there).", flush = True)

        # Cold-start fix (same pattern as MTP): FlashInfer JIT-compiles each kernel
        # geometry on first use; pay it at load, not inside the first request.
        if os.environ.get("EXL2_MTP_WARMUP", "1") != "0":
            try:
                import time as _time
                _t0 = _time.perf_counter()
                print("[dflash] warmup: pre-compiling FlashInfer kernels "
                      "(slow only on the very first load)...", flush=True)
                dummy = torch.tensor([[0, 0]], dtype = torch.long)
                _logits, _state, _aux = self.forward_state(
                    dummy, last_id_only = True, cpu_logits = True, return_row_aux = True)
                drafter.feed_context(_aux, 0)
                drafter.draft_window(torch.tensor([[0]], dtype = torch.long), None, 2, 1)
                self.mtp_reset_cache()
                print(f"[dflash] warmup done in {_time.perf_counter() - _t0:.1f}s", flush=True)
            except Exception as e:
                print(f"[dflash] warmup skipped ({type(e).__name__}: {e}); first request "
                      f"will pay FlashInfer JIT", flush=True)
                try:
                    self.mtp_reset_cache()
                except Exception:
                    pass

    @_fanout_drain
    def forward_state(self, input_ids, last_id_only = True, cpu_logits = True,
                      return_row_aux = False):
        """Distributed forward that returns ``(logits, last_state)``.

        ``last_state`` is the pre-final-norm hidden state of the last processed
        token (what the MTP drafter consumes as its round base). Every rank runs
        the collective; only the master produces the value.

        DFlash (return_row_aux=True): returns ``(logits, last_state, aux)`` where
        ``aux`` is (rows, n_features * hidden) on CPU -- the ranks' seqpar shards
        joined along the hidden dim (prefill), or the master's full-width states
        (decode-shaped steps). Consumed by DFlashDrafter.feed_context.
        """
        for device, w in sorted(self.workers.items()):
            w.send("forward-state", (input_ids, last_id_only, cpu_logits, return_row_aux))
        with torch.cuda.stream(_compute_stream(self.master_ctx["device"])):
            out = _worker_forward_state(self.master_ctx, input_ids, last_id_only, cpu_logits,
                                        return_row_aux)
        worker_aux = [w.recv() for _, w in sorted(self.workers.items())]
        if return_row_aux and out is not None:
            logits, state, aux0 = out
            aux = _join_aux(aux0, worker_aux, len(self.model._dflash_aux_taps),
                            self.config.hidden_size)
            return logits, state, aux
        return out

    @_fanout_drain
    def draft_head_logits(self, hidden):
        """Multi-GPU drafter: full-head logits via the target's vocab-parallel head
        shards (no full head copy on the master). hidden (B, H) -> (B, vocab) on
        the master device. Every rank runs the raw shard GEMV + VC allgather."""
        hc = hidden.detach().cpu()
        for device, w in sorted(self.workers.items()):
            w.send("draft-head", (hc,))
        with torch.cuda.stream(_compute_stream(self.master_ctx["device"])):
            out = _worker_draft_head(self.master_ctx, hidden)
            torch.cuda.current_stream().synchronize()
        for _, w in sorted(self.workers.items()):
            w.recv()
        return out

    @_fanout_drain
    def draft_head_rows(self, ids):
        """Gather head rows for global vocab ids from the ranks' shards (drafter
        sparse-head rebuild). ids sorted ascending -> (len(ids), H) fp16 on master."""
        ids_cpu = ids.detach().cpu().long()
        for device, w in sorted(self.workers.items()):
            w.send("head-rows", (ids_cpu,))
        parts = [_worker_head_rows(self.master_ctx, ids_cpu)]
        for _, w in sorted(self.workers.items()):
            parts.append(w.recv())
        # Logical hidden width, NOT the packed storage width: q6 head weights are
        # (N, K*3/4) and int4 (N, K/2); workers return DEQUANTIZED fp16 (ids, K)
        # rows. int8/fp16 widths equal K, which masked this for those modes.
        head = self.model.modules[self.model.head_layer_idx]
        H = head.linear.weight.shape[1]
        if getattr(head, "_head_int8", False):
            _bits = getattr(head, "_head_bits", 8)
            if _bits == 6:
                H = H * 4 // 3
            elif _bits == 4:
                H = H * 2
        out = torch.empty(ids_cpu.numel(), H, dtype=torch.half)
        for gids, rows in parts:
            if gids.numel() == 0:
                continue
            out[torch.searchsorted(ids_cpu, gids)] = rows
        return out.to(self.master_ctx["device"])

    # ---------------------------------------------- assistant drafter TP head
    # The Gemma-4 assistant head is its OWN tied embed (assistant-hidden dim), not
    # the target lm_head, so it is sharded from the assistant checkpoint over the
    # same VC vocab ranges and fanned out separately from draft_head_logits.

    @_fanout_drain
    def load_draft_head_shards(self, draft_dir):
        # Each rank computes its OWN VC range (geometry is rank-local at this point).
        for device, w in sorted(self.workers.items()):
            w.send("load-draft-head", (draft_dir,))
        _worker_load_draft_head(self.master_ctx, draft_dir)
        for _, w in sorted(self.workers.items()):
            w.recv()

    def _drain_pending_replies(self, timeout=0.5):
        """Discard undrained worker replies after a fanout's master-side step raised
        BEFORE its recv() loop. Left in the pipe, a stale ('ok', None) desyncs every
        later fanout: a discard-style recv (draft_head_logits_assist / cross_attn_dist)
        silently absorbs it, shifting the pipe until a result-using fanout
        (draft_head_rows_assist) unpacks None -- the 2026-12-10 TypeError crash. Poll
        each worker with a short timeout; a worker blocked mid-NCCL rendezvous holds no
        reply (poll times out) and the group is already deadlocked, so skipping loses
        nothing. Never raises."""
        for _, w in sorted(self.workers.items()):
            try:
                # Wait briefly for the worker's reply (it may still be completing), then
                # drain any further immediately-available replies without waiting. A
                # silent/blocked worker costs one timeout; a replied worker drains fast.
                if w.conn.poll(timeout):
                    w.conn.recv()
                    while w.conn.poll(0):
                        w.conn.recv()
            except Exception:
                pass

    def draft_head_logits_assist(self, hidden):
        hc = hidden.detach().cpu()
        for device, w in sorted(self.workers.items()):
            w.send("draft-head-assist", (hc,))
        try:
            with torch.cuda.stream(_compute_stream(self.master_ctx["device"])):
                out = _worker_draft_head_assist(self.master_ctx, hidden)
                torch.cuda.current_stream().synchronize()
            for _, w in sorted(self.workers.items()):
                w.recv()
        except Exception:
            self._drain_pending_replies()
            raise
        return out

    def draft_head_rows_assist(self, ids):
        ids_cpu = ids.detach().cpu().long()
        for device, w in sorted(self.workers.items()):
            w.send("head-rows-assist", (ids_cpu,))
        try:
            parts = [_worker_head_rows_assist(self.master_ctx, ids_cpu)]
            for _, w in sorted(self.workers.items()):
                parts.append(w.recv())
        except Exception:
            self._drain_pending_replies()
            raise
        # Desync guard: every part must be a (gids, rows) pair. A None or wrong-type
        # part means a stale reply from an earlier interrupted fanout leaked into this
        # one. Fail loudly WITH the breadcrumb trail (localizes the originating fanout)
        # instead of a cryptic TypeError unpacking None.
        if any(not isinstance(p, (tuple, list)) or len(p) != 2 for p in parts):
            from exllamav2 import crash_debug
            crash_debug.crumb("head-rows:DESYNC", "malformed part types=%s (stale worker reply)"
                              % [type(p).__name__ for p in parts])
            crash_debug.dump(header="draft_head_rows_assist pipe desync (malformed part)")
            self._drain_pending_replies()
            raise RuntimeError(
                "draft_head_rows_assist: worker pipe desync (malformed part) -- an earlier "
                "fanout left an undrained reply; see [crash-dbg] trail above")
        H = self.master_ctx["draft_head_shard"].shape[1]
        out = torch.empty(ids_cpu.numel(), H, dtype=torch.half)
        for gids, rows in parts:
            if gids.numel() == 0:
                continue
            out[torch.searchsorted(ids_cpu, gids)] = rows
        return out.to(self.master_ctx["device"])

    @_fanout_drain
    def fanout_eagle_tp_draft(self, tok, h, slots, W):
        """TP-sharded EAGLE draft: send the seed to the workers (they run the
        matching W-step eagle_tp_step loop in NCCL lockstep on draft_group). The
        master runs its own loop in the caller, then recv()s each worker. Mirrors
        draft_cross_attn_dist's fan-out; the collectives rendezvous master+workers."""
        tc = tok.detach().cpu()
        hc = h.detach().cpu()
        args = (tc, hc, list(slots), W)
        for device, w in sorted(self.workers.items()):
            w.send("eagle-tp-draft", args)

    # ---------------------------------------------- TP-sharded DFlash2 drafter fanout
    # Fire-and-forget sends; the caller (DFlashDrafter.*_tp) runs the master's share
    # in the same NCCL lockstep then recv()s each worker's ack. Mirrors
    # fanout_eagle_tp_draft.
    @_fanout_drain
    def fanout_dflash_tp_draft(self, row, anchor, pos, window):
        for device, w in sorted(self.workers.items()):
            w.send("dflash-tp-draft", (row, anchor, pos, window))

    @_fanout_drain
    def fanout_dflash_tp_feed(self, row, p0, rows):
        for device, w in sorted(self.workers.items()):
            w.send("dflash-tp-feed", (row, p0, rows))

    @_fanout_drain
    def fanout_dflash_tp_clone(self, src, dst, n):
        for device, w in sorted(self.workers.items()):
            w.send("dflash-tp-clone", (src, dst, n))

    @_fanout_drain
    def fanout_dflash_tp_export(self, row, n):
        for device, w in sorted(self.workers.items()):
            w.send("dflash-tp-export", (row, n))

    @_fanout_drain
    def fanout_dflash_tp_reset(self, row):
        for device, w in sorted(self.workers.items()):
            w.send("dflash-tp-reset", (row,))

    @_fanout_drain
    def fanout_dflash_tp_trim(self, row, n):
        for device, w in sorted(self.workers.items()):
            w.send("dflash-tp-trim", (row, n))

    def draft_head_logits_from_shard(self, hl):
        """Master side of the TP drafter's vocab-head allgather: combine this
        rank's precomputed shard logits with the workers' (their matching
        all_gather runs inside their draft loop). No pipe fan-out -- the workers
        are already in lockstep. Returns full (B, vocab) on the master device."""
        from exllamav2.eagle_drafter import _eagle_tp_head_gather
        from exllamav2.tensor_p import BROADCAST_VC
        split = sorted(self.model.tp_context.get_split_full(BROADCAST_VC), key=lambda t: t[0])
        return _eagle_tp_head_gather(hl, self.master_ctx["draft_group"], split,
                                     self.config.vocab_size, hl.device)

    @_fanout_drain
    def setup_xattn_ipc(self, drafter):
        """No-shadow graph-safe cross-attn: map every rank's source-layer KV buffers via
        IPC so the master can attend them IN PLACE via P2P (no gathered copy, no per-step
        pipe). Stores self._xattn_peer_kv[layer] = per-rank dict of wrapped KV tensors."""
        from exllamav2.ext import exllamav2_ext as ext_c
        layers = [drafter.t_last_full, drafter.t_last_swa]
        for dev, w in sorted(self.workers.items()):
            w.send("kv-ipc", (layers,))
        peer = {dev: w.recv() for dev, w in sorted(self.workers.items())}
        mc = self.cache
        i8p = getattr(mc, "int8_primary", False)

        _dt = {"torch.half": torch.half, "torch.float16": torch.half,
               "torch.int8": torch.int8, "torch.uint8": torch.uint8}

        def wrap(ent, exemplar):
            sh = ent["shape"]
            dev = exemplar.device
            # Each side carries its OWN dtype + packed width (fp16 / int8 / q6 /
            # int4) and scale granularity, so the peer pointer is wrapped with the
            # metadata that travelled with the handle -- never a single exemplar
            # (which would tag the fp16 scales int8, or a packed stripe fp16).
            half_ex = torch.empty(0, dtype=torch.half, device=dev)
            d = {}
            for key in ("k", "v", "k8", "v8", "ks", "vs"):
                h = ent.get(key)
                if not h:
                    continue
                ptr = ext_c.p2p_ipc_open(bytes.fromhex(h))
                if key in ("k8", "v8"):
                    _s = ent.get("kshape" if key == "k8" else "vshape") or sh
                    _d = _dt[ent["kdtype" if key == "k8" else "vdtype"]]
                    ex = torch.empty(0, dtype=_d, device=dev)
                elif key in ("ks", "vs"):
                    _s = ent.get("sshape" if key == "ks" else "vsshape")
                    if _s is None:
                        continue
                    ex = half_ex
                else:
                    _s, ex = sh, half_ex
                d[key] = ext_c.p2p_wrap_ptr(ptr, _s, ex)
            if ent.get("paged"):
                _pth = ent.get("pt")
                if _pth:
                    _ptr = ext_c.p2p_ipc_open(bytes.fromhex(_pth))
                    _ex = torch.empty(0, dtype=torch.int32, device=dev)
                    d["pt"] = ext_c.p2p_wrap_ptr(_ptr, ent["ptshape"], _ex)
            return d

        self._xattn_peer_kv = {}
        self._xattn_meta = {}
        for li in layers:
            lk = mc.key_states[li]; lv = mc.value_states[li]
            li8 = mc.kv_i8.get(li)
            exemplar = lk if lk is not None else li8[0]
            local = {}
            if lk is not None:
                local["k"], local["v"] = lk, lv
            if li8 is not None:
                local["k8"], local["v8"], local["ks"], local["vs"] = li8
            _paged = getattr(mc, "paged", False)
            if _paged:
                _grp = "swa" if mc.is_swa_layer[li] else "full"
                local["pt"] = mc.pt_swa_dev if _grp == "swa" else mc.pt_full_dev
                self._xattn_meta[li] = {
                    "paged": True,
                    "npages": mc.num_pages_swa if _grp == "swa" else mc.num_pages_full,
                    "page": mc.page_size,
                }
            else:
                self._xattn_meta[li] = {"paged": False}
            ranks = [local]
            # Open the peer IPC handles with the MASTER device current so the mapping
            # is valid for master-side P2P access (cudaIpcMemLazyEnablePeerAccess).
            with torch.cuda.device(exemplar.device):
                for dev, w in sorted(self.workers.items()):
                    ranks.append(wrap(peer[dev][li], exemplar))
            self._xattn_peer_kv[li] = ranks

    @staticmethod
    def _ipc_kv_attn(q, kv, o, po, pl, kvl, B, nq_r, kvh_r, splits, hd, rm, window=0,
                     page_table=None, pt_stride=0, max_seq_len=0):
        """Attention over one rank's IPC-mapped quantized KV slice. The legacy
        symmetric-int8 case keeps the verified int8_decode kernel; any other
        per-side precision (q6/int4/mixed) takes the generic quantized kernel.
        page_table: unified-pool batch-row-indexed mapping (arena storage)."""
        from exllamav2.ext import exllamav2_ext as ext_c, none_tensor
        from exllamav2.cache import kv_pair_bits, kvq_attn, kv_i8_group
        kq, vq = kv["k8"], kv["v8"]
        ks, vs = kv.get("ks"), kv.get("vs")
        _rm = rm if rm is not None else none_tensor
        _pt = page_table if page_table is not None else none_tensor
        if not window and kv_pair_bits((kq, vq, ks, vs), hd) == (8, 8):
            ext_c.int8_decode(q, kq, vq, ks, vs, o, po, pl, kvl, B, nq_r, kvh_r,
                              splits, 1.0, hd, _rm, kv_i8_group(ks, hd, kq),
                              _pt, pt_stride, max_seq_len)
        else:
            kvq_attn(q, kq, vq, ks, vs, o, po, pl, kvl, B, 1, nq_r, kvh_r,
                     splits, 1.0, hd, _rm, window=window,
                     page_table=page_table, pt_stride=pt_stride, max_seq_len=max_seq_len)

    def draft_cross_attn_ipc(self, q, layer_idx, kv_lens, window_left, nq_global, total_kvh, row_map=None):
        """Graph-safe no-shadow cross-attn: master attends each rank's IPC-mapped KV slice
        in place (int8_decode over peer INT8 KV, or FI over fp16), head-partitioned by the
        rank's kv-head shard; partial outputs concatenated. No pipe, no gathered copy."""
        from exllamav2.ext import exllamav2_ext as ext_c, none_tensor
        from exllamav2.cache import kv_i8_group
        ranks = self._xattn_peer_kv[layer_idx]
        meta = self._xattn_meta.get(layer_idx, {"paged": False})
        _paged = meta.get("paged", False)
        world = len(ranks)
        dev = q.device
        B, _, hd = q.shape
        g = nq_global // total_kvh
        depth = meta["npages"] * meta["page"] if _paged else \
            (ranks[0]["k8"].shape[1] if "k8" in ranks[0] else ranks[0]["k"].shape[1])
        splits = max(8, min(256, depth // 512))
        outs = []
        # TP shards kv heads with largest-remainder integer_split, so ranks hold DIFFERENT
        # widths (Gemma-4 SWA kv 16 -> 6/5/5 on 3 GPUs). Use each rank's OWN width and a
        # cumulative q-head offset (shards are contiguous in device order) -- a uniform
        # ranks[0] width mis-partitions the query and breaks GQA divisibility on the ranks
        # whose shard differs (num_qo_heads % num_kv_heads != 0).
        q_off = 0
        for r in range(world):
            kv = ranks[r]
            kvh_r = kv["k8"].shape[2] if "k8" in kv else kv["k"].shape[2]
            if kvh_r == 0:
                continue
            nq_r = g * kvh_r
            q_loc = q[:, q_off:q_off + nq_r, :].contiguous()
            q_off += nq_r
            ro = []
            for b in range(B):
                rr = int(row_map[b]) if row_map is not None else b
                kl = max(1, int(kv_lens[b]))
                if "k8" in kv:
                    o = torch.empty(1, nq_r, hd, device=dev, dtype=torch.half)
                    kvl = torch.tensor([kl], dtype=torch.int32, device=dev)
                    po = torch.empty(1, splits, nq_r, hd, device=dev, dtype=torch.float32)
                    pl = torch.empty(1, splits, nq_r, 2, device=dev, dtype=torch.float32)
                    if _paged:
                        self._ipc_kv_attn(q_loc[b:b + 1], kv,
                                          o, po, pl, kvl, 1, nq_r, kvh_r, splits, hd, None,
                                          window=max(0, window_left),
                                          page_table=kv["pt"][rr:rr + 1],
                                          pt_stride=kv["pt"].shape[1], max_seq_len=depth)
                    else:
                        self._ipc_kv_attn(q_loc[b:b + 1],
                                          {"k8": kv["k8"][rr:rr + 1], "v8": kv["v8"][rr:rr + 1],
                                           "ks": kv["ks"][rr:rr + 1] if kv.get("ks") is not None else None,
                                           "vs": kv["vs"][rr:rr + 1] if kv.get("vs") is not None else None},
                                          o, po, pl, kvl, 1, nq_r, kvh_r, splits, hd, None,
                                          window=max(0, window_left))
                    ro.append(o[0])
                else:
                    import flashinfer
                    if _paged:
                        # Gather the slot's logical fp16 prefix out of the arena pages.
                        _pg = meta["page"]
                        _np = (kl + _pg - 1) // _pg
                        _ids = kv["pt"][rr, :_np].long()
                        kk = kv["k"][_ids].reshape(-1, kvh_r, hd)[:kl]
                        vv = kv["v"][_ids].reshape(-1, kvh_r, hd)[:kl]
                    else:
                        kk = kv["k"][rr, :kl]; vv = kv["v"][rr, :kl]
                    o = flashinfer.single_decode_with_kv_cache(
                        q_loc[b], kk, vv, kv_layout="NHD", pos_encoding_mode="NONE",
                        window_left=window_left, sm_scale=1.0)
                    ro.append(o)
            outs.append(torch.stack(ro))
        return torch.cat(outs, dim=1)

    def draft_cross_attn_ipc_graph(self, q, layer_idx, kvl_dev, nq_global, total_kvh, row0=0):
        """Graph-safe IPC cross-attn: int8_decode over peer INT8 KV with the kv length read
        from a PERSISTENT device buffer (kvl_dev) -- no host tensor creation, capturable.
        Scalar graph (B=1), physical row row0. Head-partitioned by kv-head shard."""
        from exllamav2.ext import exllamav2_ext as ext_c, none_tensor
        from exllamav2.cache import kv_i8_group
        ranks = self._xattn_peer_kv[layer_idx]
        meta = self._xattn_meta.get(layer_idx, {"paged": False})
        _paged = meta.get("paged", False)
        dev = q.device
        _, _, hd = q.shape
        g = nq_global // total_kvh
        depth = meta["npages"] * meta["page"] if _paged else ranks[0]["k8"].shape[1]
        splits = max(8, min(256, depth // 512))
        outs = []
        q_off = 0   # per-rank kv-head widths differ (integer_split); cumulative q offset
        for r in range(len(ranks)):
            kv = ranks[r]
            kvh_r = kv["k8"].shape[2]
            if kvh_r == 0:
                continue
            nq_r = g * kvh_r
            q_loc = q[:, q_off:q_off + nq_r, :].contiguous()
            q_off += nq_r
            o = torch.empty(1, nq_r, hd, device=dev, dtype=torch.half)
            po = torch.empty(1, splits, nq_r, hd, device=dev, dtype=torch.float32)
            pl = torch.empty(1, splits, nq_r, 2, device=dev, dtype=torch.float32)
            if _paged:
                # Arena storage + slot row0's page table (batch-row 0 of the (1,stride) view).
                self._ipc_kv_attn(q_loc, kv, o, po, pl, kvl_dev, 1, nq_r, kvh_r,
                                  splits, hd, None,
                                  page_table=kv["pt"][row0:row0 + 1],
                                  pt_stride=kv["pt"].shape[1], max_seq_len=depth)
            else:
                self._ipc_kv_attn(q_loc,
                                  {"k8": kv["k8"][row0:row0 + 1], "v8": kv["v8"][row0:row0 + 1],
                                   "ks": kv["ks"][row0:row0 + 1] if kv.get("ks") is not None else None,
                                   "vs": kv["vs"][row0:row0 + 1] if kv.get("vs") is not None else None},
                                  o, po, pl, kvl_dev, 1, nq_r, kvh_r, splits, hd, None)
            outs.append(o)
        return torch.cat(outs, dim=1)

    def draft_cross_attn_ipc_graph_b(self, q, layer_idx, kvl_dev, rowmap_dev,
                                     nq_global, total_kvh, B):
        """Graph-safe batched IPC cross-attn: int8_decode over peer INT8 KV with per-row
        kv lengths (kvl_dev, (B,)) and logical->physical row map (rowmap_dev, (B,)) read
        from PERSISTENT device buffers -- capturable, no host work, no gathered shadow.
        q (B, nq_global, hd) RoPE'd; head-partitioned by the rank's kv-head shard."""
        from exllamav2.ext import exllamav2_ext as ext_c
        from exllamav2.cache import kv_i8_group
        ranks = self._xattn_peer_kv[layer_idx]
        meta = self._xattn_meta.get(layer_idx, {"paged": False})
        _paged = meta.get("paged", False)
        dev = q.device
        _, _, hd = q.shape
        g = nq_global // total_kvh
        depth = meta["npages"] * meta["page"] if _paged else ranks[0]["k8"].shape[1]
        splits = max(8, min(256, depth // 512))
        outs = []
        q_off = 0   # per-rank kv-head widths differ (integer_split); cumulative q offset
        for r in range(len(ranks)):
            kv = ranks[r]
            kvh_r = kv["k8"].shape[2]
            if kvh_r == 0:
                continue
            nq_r = g * kvh_r
            q_loc = q[:, q_off:q_off + nq_r, :].contiguous()
            q_off += nq_r
            o = torch.empty(B, nq_r, hd, device=dev, dtype=torch.half)
            po = torch.empty(B, splits, nq_r, hd, device=dev, dtype=torch.float32)
            pl = torch.empty(B, splits, nq_r, 2, device=dev, dtype=torch.float32)
            if _paged:
                # The paged kernels index pt by BATCH row; gather the active slots'
                # tables through rowmap_dev into a stable buffer (capturable).
                _key = (layer_idx, r, B)
                _ptb = getattr(self, "_xattn_pt_buf", {}).get(_key)
                if _ptb is None:
                    if not hasattr(self, "_xattn_pt_buf"):
                        self._xattn_pt_buf = {}
                    _ptb = torch.empty(B, kv["pt"].shape[1], dtype=torch.int32, device=dev)
                    self._xattn_pt_buf[_key] = _ptb
                torch.index_select(kv["pt"], 0, rowmap_dev, out=_ptb)
                self._ipc_kv_attn(q_loc, kv, o, po, pl, kvl_dev, B, nq_r, kvh_r,
                                  splits, hd, None,
                                  page_table=_ptb, pt_stride=_ptb.shape[1], max_seq_len=depth)
            else:
                self._ipc_kv_attn(q_loc, kv, o, po, pl, kvl_dev, B, nq_r, kvh_r,
                                  splits, hd, rowmap_dev)
            outs.append(o)
        return torch.cat(outs, dim=1)

    # ---- fp16 SWA source layer: graph-safe FI paged decode over IPC-mapped peer KV ----
    # The target's SWA layers are never INT8 (cache skips them), so the drafter's SWA
    # cross-attention reads fp16 peer rings. single_decode over dynamic slices is not
    # capturable; a graph-mode paged wrapper with fixed metadata buffers (BUG 103
    # contract) replanned per round OUTSIDE the graph is. Head-partitioned per rank.

    def build_xattn_swa_graph(self, layer_idx, nq_global, total_kvh, dev, workspace, B, page=128):
        import flashinfer
        ranks = self._xattn_peer_kv[layer_idx]
        meta = self._xattn_meta.get(layer_idx, {"paged": False})
        _paged = meta.get("paged", False)
        g = nq_global // total_kvh
        ents = []
        for r in range(len(ranks)):
            kv = ranks[r]
            if _paged:
                # Arena fp16 pages (npages, page, kvh_local, hd); the slot page table
                # supplies the physical page ids at plan time.
                kpages, vpages = kv["k"], kv["v"]
                _npages_arena, _pg, kvh_local, hd = kpages.shape
                if kvh_local == 0:
                    continue
                nq_loc = g * kvh_local
                npages_row = meta["npages"]      # arena page count (per-slot upper bound)
                indptr = torch.zeros(B + 1, dtype=torch.int32, device=dev)
                indices = torch.empty(B * npages_row, dtype=torch.int32, device=dev)
                lpl = torch.zeros(B, dtype=torch.int32, device=dev)
                wrap = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
                    workspace, "NHD", use_cuda_graph=True, backend="fa2",
                    paged_kv_indptr_buffer=indptr,
                    paged_kv_indices_buffer=indices,
                    paged_kv_last_page_len_buffer=lpl)
                ents.append({
                    "wrapper": wrap, "indptr": indptr, "indices": indices, "lpl": lpl,
                    "kpages": kpages, "vpages": vpages, "pt": kv["pt"],
                    "nq_loc": nq_loc, "kvh_local": kvh_local, "hd": hd,
                    "npages_row": npages_row, "paged": True,
                })
                continue
            k, v = kv["k"], kv["v"]                 # (rows, ring, kvh_local, hd) fp16
            rows, ring, kvh_local, hd = k.shape
            if kvh_local == 0:
                continue                            # rank holds no heads of this geometry
            if ring % page:
                raise RuntimeError(f"SWA ring depth {ring} not page-aligned")
            nq_loc = g * kvh_local
            npages_row = ring // page
            indptr = torch.zeros(B + 1, dtype=torch.int32, device=dev)
            indices = torch.empty(B * npages_row, dtype=torch.int32, device=dev)
            lpl = torch.zeros(B, dtype=torch.int32, device=dev)
            wrap = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
                workspace, "NHD", use_cuda_graph=True, backend="fa2",
                paged_kv_indptr_buffer=indptr,
                paged_kv_indices_buffer=indices,
                paged_kv_last_page_len_buffer=lpl)
            ents.append({
                "wrapper": wrap, "indptr": indptr, "indices": indices, "lpl": lpl,
                "page_ids": torch.arange(rows * npages_row, dtype=torch.int32, device=dev),
                "kpages": k.view(-1, page, kvh_local, hd),
                "vpages": v.view(-1, page, kvh_local, hd),
                "nq_loc": nq_loc, "kvh_local": kvh_local, "hd": hd,
                "npages_row": npages_row,
            })
        return ents

    def plan_xattn_swa_graph(self, ents, swa_lens, rows, window_left, page=128):
        """Host-side per-round plan (OUTSIDE the graph). swa_lens/rows are per logical
        batch row; rows maps logical -> physical cache row (page base = row*npages_row)."""
        for e in ents:
            npr = e["npages_row"]
            _paged = e.get("paged", False)
            indptr = [0]
            indices = []
            lpl = []
            for b, l in enumerate(swa_lens):
                l = max(1, int(l))
                pv = (l + page - 1) // page
                if _paged:
                    # Physical page ids from the slot's device page table (P2P-mapped).
                    indices.extend(e["pt"][int(rows[b]), :pv].cpu().tolist())
                else:
                    base = int(rows[b]) * npr
                    indices.extend(range(base, base + pv))
                indptr.append(indptr[-1] + pv)
                lpl.append(l - (pv - 1) * page)
            e["indptr"].copy_(torch.tensor(indptr, dtype=torch.int32))
            e["indices"][:len(indices)].copy_(torch.tensor(indices, dtype=torch.int32))
            e["lpl"].copy_(torch.tensor(lpl, dtype=torch.int32))
            e["wrapper"].plan(
                indptr=e["indptr"], indices=e["indices"][:len(indices)], last_page_len=e["lpl"],
                num_qo_heads=e["nq_loc"], num_kv_heads=e["kvh_local"], head_dim=e["hd"],
                page_size=page, pos_encoding_mode="NONE", window_left=window_left,
                logits_soft_cap=None, sm_scale=1.0,
                q_data_type=torch.half, kv_data_type=torch.half)

    def draft_cross_attn_ipc_graph_swa(self, q, ents, nq_global, total_kvh):
        """Capturable SWA cross-attn: per-rank FI paged-decode run over the peer fp16
        ring pages, head-partitioned; partials concatenated. q (B, nq_global, hd)."""
        B = q.shape[0]
        outs = []
        q_off = 0   # per-rank kv-head widths differ (integer_split); cumulative q offset
        for r, e in enumerate(ents):
            nq_loc = e["nq_loc"]
            if nq_loc == 0:
                continue
            q_loc = q[:, q_off:q_off + nq_loc, :].contiguous()
            q_off += nq_loc
            out = e["wrapper"].run(q_loc.view(B, nq_loc, e["hd"]), (e["kpages"], e["vpages"]))
            outs.append(out.view(B, nq_loc, e["hd"]))
        return torch.cat(outs, dim=1)

    def draft_cross_attn_dist(self, q, layer_idx, kv_lens, window_left, nq_global, total_kvh, row_map=None):
        """vLLM-style distributed cross-attn (eager fan-out): master broadcasts q, every rank
        attends its LOCAL KV shard, NCCL allreduce combines tiny partials. No peer KV over
        P2P. Mirrors forward_batch: fan out the command, run the same function on the master,
        recv worker completion. The graph path uses the same NCCL ops captured per-rank."""
        B = q.shape[0]
        qm = q.to(self.master_ctx["device"]).contiguous()
        args = (qm, layer_idx, list(kv_lens), window_left,
                None if row_map is None else list(row_map), nq_global, total_kvh, B)
        for device, w in sorted(self.workers.items()):
            w.send("draft-xattn-dist", args)
        try:
            with torch.cuda.stream(_compute_stream(self.master_ctx["device"])):
                out = _worker_draft_xattn_dist(self.master_ctx, *args)
            for device, w in sorted(self.workers.items()):
                w.recv()
        except Exception:
            self._drain_pending_replies()
            raise
        return out.to(q.device)

    def draft_cross_attn_dist_graph(self, q, layer_idx, q_buf, p_buf, kvl, rmap,
                                    nq_global, total_kvh, B, window_left):
        """Graph-safe distributed cross-attn for the master draft graph (Phase 1b). NCCL
        broadcast q (workers receive), master attends its LOCAL rank-0 KV shard into the
        zero-padded partial, NCCL allreduce SUM combines with the workers' partials (their
        matching graph rendezvous here). q_buf/p_buf/kvl/rmap are stable graph-baked buffers.
        Returns the combined (B, nq_global, hd). No peer KV over P2P."""
        import torch.distributed as dist
        from exllamav2.ext import exllamav2_ext as ext_c, none_tensor
        from exllamav2.cache import kv_i8_group
        from exllamav2 import attn_backend
        dev = q.device
        cache = self.cache
        hd = q.shape[-1]
        q_buf.copy_(q.view(B, nq_global, hd))
        dist.broadcast(q_buf, src=0, group=self.master_ctx["draft_group"])
        p_buf.zero_()
        geo = self.config.get_layer_attn_geometry(layer_idx)
        split = self.model.tp_context.geometry_splits[geo]["kv"][0]
        a = b = 0
        for d, aa, bb in split:
            if d == 0:
                a, b = aa, bb
                break
        kvh_local = b - a
        if kvh_local > 0:
            g = nq_global // total_kvh
            nq_loc = (b - a) * g
            q_loc = q_buf[:, a * g:b * g, :].contiguous()
            i8 = layer_idx in getattr(cache, "kv_i8", {})
            _paged = getattr(cache, "paged", False)
            if i8:
                ki, vi, ks, vs = cache.kv_i8[layer_idx]
                if _paged:
                    _grp = "swa" if cache.is_swa_layer[layer_idx] else "full"
                    _pt_buf = cache.pt_swa_dev if _grp == "swa" else cache.pt_full_dev
                    depth = cache._arena_depth(_grp)
                else:
                    depth = ki.shape[1]
                splits = max(8, min(256, depth // 512))
                o = torch.empty(B, nq_loc, hd, device=dev, dtype=torch.half)
                po = torch.empty(B, splits, nq_loc, hd, device=dev, dtype=torch.float32)
                pl = torch.empty(B, splits, nq_loc, 2, device=dev, dtype=torch.float32)
                if _paged:
                    _key = ("distg", layer_idx, B)
                    if not hasattr(self, "_xattn_pt_buf"):
                        self._xattn_pt_buf = {}
                    _ptb = self._xattn_pt_buf.get(_key)
                    if _ptb is None:
                        _ptb = torch.empty(B, _pt_buf.shape[1], dtype=torch.int32, device=dev)
                        self._xattn_pt_buf[_key] = _ptb
                    torch.index_select(_pt_buf, 0, rmap, out=_ptb)
                    _kv_attn_slice(q_loc, ki, vi, ks, vs, o, po, pl, kvl,
                                   B, nq_loc, kvh_local, splits, hd, None,
                                   window=max(0, window_left),
                                   page_table=_ptb, pt_stride=_ptb.shape[1], max_seq_len=depth)
                else:
                    _kv_attn_slice(q_loc, ki, vi, ks, vs, o, po, pl, kvl,
                                   B, nq_loc, kvh_local, splits, hd, rmap,
                                   window=max(0, window_left))
                p_buf[:, a * g:b * g] = o
            else:
                # fp16 SWA: graph-mode FI paged wrapper over the LOCAL ring (master rank 0).
                ent = self._dist_swa_wrap.get((layer_idx, B))
                out = ent["wrap"].run(q_loc.view(B, nq_loc, hd), (ent["kpages"], ent["vpages"]))
                p_buf[:, a * g:b * g] = out.view(B, nq_loc, hd)
        dist.all_reduce(p_buf, op=dist.ReduceOp.SUM, group=self.master_ctx["draft_group"])
        return p_buf

    def build_dist_swa_wrap(self, layer_idx, nq_global, total_kvh, dev, workspace, B, page=128):
        """Master rank-0 graph-mode FI paged wrapper over its LOCAL fp16 SWA ring (Phase 1b)."""
        import flashinfer
        if not hasattr(self, "_dist_swa_wrap"):
            self._dist_swa_wrap = {}
        k = self.cache.key_states[layer_idx]; v = self.cache.value_states[layer_idx]
        _paged = getattr(self.cache, "paged", False)
        geo = self.config.get_layer_attn_geometry(layer_idx)
        split = self.model.tp_context.geometry_splits[geo]["kv"][0]
        a = b = 0
        for d, aa, bb in split:
            if d == 0:
                a, b = aa, bb
                break
        g = nq_global // total_kvh
        nq_loc = (b - a) * g
        if _paged:
            # Arena fp16 pages (npages, page, kvh_local, hd); slot page table at plan.
            _npages_arena, _pg, _kvh, hd = k.shape
            npages_row = self.cache.num_pages_swa
            kpages, vpages = k, v
            _pt = self.cache.pt_swa_dev
        else:
            rows, ring, kvh_local, hd = k.shape
            npages_row = ring // page
            kpages = k.view(-1, page, b - a, hd)
            vpages = v.view(-1, page, b - a, hd)
            _pt = None
        indptr = torch.zeros(B + 1, dtype=torch.int32, device=dev)
        indices = torch.empty(B * npages_row, dtype=torch.int32, device=dev)
        lpl = torch.zeros(B, dtype=torch.int32, device=dev)
        wrap = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
            workspace, "NHD", use_cuda_graph=True, backend="fa2",
            paged_kv_indptr_buffer=indptr, paged_kv_indices_buffer=indices,
            paged_kv_last_page_len_buffer=lpl)
        ent = {"wrap": wrap, "indptr": indptr, "indices": indices, "lpl": lpl,
               "page_ids": torch.arange(npages_row, dtype=torch.int32, device=dev),
               "kpages": kpages, "vpages": vpages,
               "npages_row": npages_row, "nq_loc": nq_loc, "kvh_local": b - a, "hd": hd,
               "a": a, "b": b, "g": g, "paged": _paged, "pt": _pt}
        self._dist_swa_wrap[(layer_idx, B)] = ent
        return ent

    def plan_dist_swa_wrap(self, layer_idx, swa_lens, row_map, window_left, page=128):
        ent = self._dist_swa_wrap[(layer_idx, len(swa_lens))]
        npr = ent["npages_row"]
        _paged = ent.get("paged", False)
        indptr = [0]; indices = []; lpl = []
        for b2 in range(len(swa_lens)):
            l = max(1, int(swa_lens[b2]))
            pv = (l + page - 1) // page
            if _paged:
                indices.extend(ent["pt"][int(row_map[b2]), :pv].tolist())
            else:
                base = int(row_map[b2]) * npr
                indices.extend(range(base, base + pv))
            indptr.append(indptr[-1] + pv)
            lpl.append(l - (pv - 1) * page)
        ent["indptr"].copy_(torch.tensor(indptr, dtype=torch.int32))
        ent["indices"][:len(indices)].copy_(torch.tensor(indices, dtype=torch.int32))
        ent["lpl"].copy_(torch.tensor(lpl, dtype=torch.int32))
        ent["wrap"].plan(
            indptr=ent["indptr"], indices=ent["indices"][:len(indices)], last_page_len=ent["lpl"],
            num_qo_heads=ent["nq_loc"], num_kv_heads=ent["kvh_local"], head_dim=ent["hd"],
            page_size=page, pos_encoding_mode="NONE", window_left=window_left,
            logits_soft_cap=None, sm_scale=1.0, q_data_type=torch.half, kv_data_type=torch.half)

    @_fanout_drain
    def draft_cross_attn(self, q, layer_idx, kv_lens, window_left, nq_global, total_kvh, row_map=None):
        """No-shadow distributed drafter cross-attention. q (B, nq_global, hd) RoPE'd on
        the drafter device; each rank attends its native target-cache KV slice for its
        kv-head group; partials concatenated along the head axis -> (B, nq_global, hd).
        No gathered KV shadow exists."""
        qc = q.detach().cpu()
        rm = row_map.detach().cpu() if row_map is not None else None
        kl = list(kv_lens)
        for device, w in sorted(self.workers.items()):
            w.send("draft-xattn", (qc, layer_idx, kl, window_left, nq_global, total_kvh, rm))
        parts = [_worker_draft_xattn(self.master_ctx, q, layer_idx, kl, window_left,
                                     nq_global, total_kvh, row_map)]
        for _, w in sorted(self.workers.items()):
            parts.append(w.recv())
        return torch.cat(parts, dim=1).to(q.device)

    @_fanout_drain
    def mtp_set_seq_len(self, n):
        """Distributed rewind: moves the master cache AND every worker cache to ``n``.
        The SWA ring shift is a deterministic function of ``current_seq_len`` (BUG 94),
        so moving all ranks in lockstep keeps every ring in sync with no extra traffic."""
        # Send to every worker first, then collect: the per-rank GDN rewind overlaps
        # instead of serializing three send/recv round-trips (the rewind is pipe-bound).
        for device, w in sorted(self.workers.items()):
            w.send("set-seqlen", (n,))
        # Master rank's own hybrid state restores HERE, overlapping the workers'
        # restore + pipe acks (was after recv -> master restore on the critical path).
        if hasattr(self.cache, "gdn_staging"):
            if n == 0:
                self.cache.reset()
            elif getattr(self.cache, "gdn_stage", None) or getattr(self.cache, "ple_stage", None):
                self.model.gdn_rewind_to(self.cache, n)
        for device, w in sorted(self.workers.items()):
            w.recv()
        self.cache.current_seq_len = n
        # DFlash: the draft context length tracks the committed target length.
        # Round rewinds land at or above ctx_len (no-op); external trims shrink it.
        if getattr(self.mtp_drafter, "is_dflash", False):
            self.mtp_drafter.trim(n)
        # Built-in MTP adapter: track the committed length / handle external trims.
        if hasattr(self.mtp_drafter, "trim") and not getattr(self.mtp_drafter, "is_dflash", False):
            self.mtp_drafter.trim(n)

    @_fanout_drain
    def snapshot_prompt_ring(self):
        """Save every rank's SWA ring + window_beg at the current position (the end
        of a fresh prompt prefill). Enables exact restore to this prompt boundary
        when a later request re-renders the generated history differently (e.g. a
        client stripping thought channels): the full-layer K/V prefix stays live,
        the ring is copied back, and only the re-rendered tail is prefilled."""
        seq = self.cache.current_seq_len
        for device, w in sorted(self.workers.items()):
            w.send("ring-snapshot", None)
        self._ring_backup_local = _clone_swa_ring(self.cache)
        self._ring_backup_wb = self.cache.window_beg
        if getattr(self.cache, "gdn_conv_states", None):
            if getattr(self, "_gdn_backup_rows", None) is None:
                self._gdn_backup_rows = {}
            self._gdn_backup_rows[0] = (seq, _clone_gdn_snapshot(self.cache, 0))
        for device, w in sorted(self.workers.items()):
            w.recv()
        self._ring_backup_seq = seq

    @_fanout_drain
    def restore_prompt_ring(self, seq):
        """Rewind every rank to the snapshot position and copy the saved rings back.
        Returns False if no snapshot exists for exactly this position."""
        # Hybrid GDN/PLE recurrent state is destructive and is NOT covered by the
        # ring snapshot: a boundary rewind would leave it ahead of seq_len. Refuse
        # so the caller falls back to full reset + re-prefill (hybrid contract).
        if hasattr(self.cache, "gdn_conv_states"):
            return False
        if self._ring_backup_local is None or self._ring_backup_seq != seq:
            return False
        for device, w in sorted(self.workers.items()):
            w.send("ring-restore", seq)
        _restore_swa_ring(self.cache, self._ring_backup_local, seq, self._ring_backup_wb)
        for device, w in sorted(self.workers.items()):
            w.recv()
        # the drafter's incremental gather shadow is stale after a rewind -- reset the
        # bookkeeping and re-zero, but KEEP the buffers (post-prefill realloc OOMs)
        self._reset_mtp_kv()
        # DFlash: the draft KV for the restored prefix is still valid (same lineage,
        # written when those tokens were first committed); only trim the length.
        if getattr(self.mtp_drafter, "is_dflash", False):
            self.mtp_drafter.trim(seq)
        return True

    @_fanout_drain
    def mtp_reset_cache(self):
        """Distributed full cache reset (current_seq_len = window_beg = 0 on every rank).
        Used by the same-process validation to re-prefill cleanly between runs."""
        for device, w in sorted(self.workers.items()):
            w.send("reset-cache", None)
            w.recv()
        # Hybrid: zero the GDN/PLE recurrent state too (workers did the same).
        if hasattr(self.cache, "gdn_staging"):
            self.cache.reset()
        self.cache.current_seq_len = 0
        self.cache.window_beg = 0
        if getattr(self.cache, "paged", False):
            self.cache.reset()   # unbind all lineages, free pages on the master too
        if hasattr(self.cache, "end_prefill_staging"):
            self.cache.end_prefill_staging()
        # reset the MTP gather shadow so the next gather starts fresh -- keep the
        # buffers allocated (freeing them forces a post-prefill realloc; debug10.txt)
        self._reset_mtp_kv()
        # DFlash: new lineage -- drop the draft context (buffers kept).
        if getattr(self.mtp_drafter, "is_dflash", False):
            self.mtp_drafter.reset()
        # a stale disconnect abort from a previous job must not kill this one
        self.abort_flag.clear()

    def _vram_breakdown(self):
        """One-time load-time VRAM accounting (EXL2_VRAM_TRACE=0 disables). Prints the
        master process's per-device torch footprint and the big opt-in component sizes
        (o_rs fp16 shards, MTP KV shadow, drafter weights, KV cache) so an OOM can be
        attributed to a specific component instead of guessed at."""
        try:
            from exllamav2.attn import ExLlamaV2Attention
            m = self.model
            mb = lambda n: n / 1024 ** 2
            o_rs = sum(a._o_fp16_row.numel() * a._o_fp16_row.element_size()
                       for a in m.modules if isinstance(a, ExLlamaV2Attention)
                       and getattr(a, "_o_fp16_row", None) is not None)
            shadow = sum(t.numel() * t.element_size() for t in self._mtp_kv.values()
                         if torch.is_tensor(t)) if self._mtp_kv is not None else 0
            draft = 0
            d = self.mtp_drafter
            d = getattr(d, "d", d)  # unwrap BuiltinMTPMPAdapter
            seen_ptrs = set()

            def _count(t):
                nonlocal draft
                # CUDA only: the drafter also holds a full CPU embedding copy
                # (DFlash/MTP), which must not inflate the GPU attribution.
                # data_ptr dedup: sparse.full aliases _full_head, _w8 may share.
                if torch.is_tensor(t) and t.is_cuda and t.data_ptr() not in seen_ptrs:
                    seen_ptrs.add(t.data_ptr())
                    draft += t.numel() * t.element_size()

            for obj in ([d] + list(getattr(d, "layers", []))) if d is not None else []:
                for v in vars(obj).values():
                    if torch.is_tensor(v):
                        _count(v)
                    elif isinstance(v, dict):
                        for x in v.values():
                            if isinstance(x, (tuple, list)):
                                for y in x:
                                    _count(y)
                            else:
                                _count(x)
            sp = getattr(d, "sparse", None)
            if sp is not None:
                for v in vars(sp).values():
                    _count(v)
            dflash_kv = 0
            if getattr(d, "is_dflash", False) and d.k_cache is not None:
                dflash_kv = sum(t.numel() * t.element_size()
                                for t in d.k_cache + d.v_cache)
                draft += dflash_kv
            kv = 0
            for ks in (self.cache.key_states, self.cache.value_states):
                for t in ks:
                    if torch.is_tensor(t):
                        kv += t.numel() * t.element_size()
                    elif isinstance(t, (list, tuple)):
                        kv += sum(x.numel() * x.element_size() for x in t if torch.is_tensor(x))
            for pair in getattr(self.cache, "kv_i8", {}).values():
                kv += sum(t.numel() * t.element_size() for t in pair)
            ndev = torch.cuda.device_count()
            per = " ".join(f"dev{i}={mb(torch.cuda.memory_allocated(i)):.0f}" for i in range(ndev))
            print(f"[vram] master torch alloc MiB: {per} (reserved dev0="
                  f"{mb(torch.cuda.memory_reserved(0)):.0f})", flush=True)
            print(f"[vram] components MiB: o_rs_fp16={mb(o_rs):.0f} mtp_shadow={mb(shadow):.0f} "
                  f"drafter={mb(draft):.0f} dflash_kv={mb(dflash_kv):.0f} "
                  f"kv_cache={mb(kv):.0f}", flush=True)
        except Exception as e:
            print(f"[vram] breakdown skipped ({type(e).__name__}: {e})", flush=True)

    def _alloc_mtp_kv(self):
        """Allocate the drafter's joined KV shadow (fixed-size, zero-initialized).

        Called at LOAD time (enable_mtp): the 2x626 MiB full-KV buffers must come from
        a clean allocator. The old lazy path allocated them on the first gather AFTER
        a long prefill, when the caching allocator was full and fragmented -- the V
        buffer's 626 MiB request OOMed the master with 387 MiB free (debug10.txt).
        Resets REUSE these buffers (_reset_mtp_kv) instead of freeing/reallocating.

        Change98: zero-init (not empty). The draft graph's attention matmul reads the
        FULL buffer depth; unwritten tail rows must be finite (0) or NaN/inf garbage
        poisons the softmax. Zero rows score 0 and get masked out.
        """
        d = self.mtp_drafter
        mc = self.cache
        dev = d.dev
        # Page-align the full-layer shadow depth: the drafter's graphed FI attention
        # page-views these buffers (depth % 128 == 0 required, same as the cache).
        sdepth = ((self.max_seq_len + 127) // 128) * 128
        # inference_mode(FALSE): enable_mtp runs under the loader's InferenceMode, but
        # gather_kv_mtp mutates these buffers IN PLACE on the job thread OUTSIDE it
        # (ring-shift mirror copy_, delta H2D copy_). Inference tensors forbid that
        # (debug11.txt); the old lazy allocation created them outside InferenceMode as
        # normal tensors -- preserve exactly that semantics here at load time.
        with torch.inference_mode(False):
            if self.max_batch > 1:
                # Multi-batch: one shadow row per cache slot (4-D). VRAM scales linearly
                # with max_batch (~1.25 GB/row at 160k for Gemma-4's joined source layers);
                # preallocated here at load with a clean allocator, never lazily.
                B = self.max_batch
                self._mtp_kv = {
                    "fl": 0, "sl": 0, "wb": 0,   # legacy scalar keys (unused at B > 1)
                    "fls": [0] * B,              # per-row full-layer gather frontier
                    "sls": [0] * B,              # per-row absolute seq_len at last SWA gather
                    "wbs": [0] * B,              # per-row window_beg at last SWA gather
                    "kf": torch.zeros((B, sdepth, d.num_global_kv_heads, d.global_head_dim),
                                      dtype = torch.half, device = dev),
                    "vf": torch.zeros((B, sdepth, d.num_global_kv_heads, d.global_head_dim),
                                      dtype = torch.half, device = dev),
                    "ks": torch.zeros((B, mc.kv_state_size, d.num_kv_heads, d.head_dim),
                                      dtype = torch.half, device = dev),
                    "vs": torch.zeros((B, mc.kv_state_size, d.num_kv_heads, d.head_dim),
                                      dtype = torch.half, device = dev),
                }
                if getattr(d, "_int8_kv", False):
                    self._mtp_kv.update(self._alloc_int8_shadow(
                        B, sdepth, d.num_global_kv_heads, d.global_head_dim, dev))
                    self._make_i8_primary(B, d, dev)
            else:
                self._mtp_kv = {
                    "fl": 0,
                    "sl": 0,      # absolute seq_len at the last SWA gather
                    "wb": 0,      # window_beg at the last SWA gather
                    # 3-D (S, kvh, hd) -- identical layout to the single-process drafter.
                    "kf": torch.zeros((sdepth, d.num_global_kv_heads, d.global_head_dim),
                                      dtype = torch.half, device = dev),
                    "vf": torch.zeros((sdepth, d.num_global_kv_heads, d.global_head_dim),
                                      dtype = torch.half, device = dev),
                    "ks": torch.zeros((mc.kv_state_size, d.num_kv_heads, d.head_dim),
                                      dtype = torch.half, device = dev),
                    "vs": torch.zeros((mc.kv_state_size, d.num_kv_heads, d.head_dim),
                                      dtype = torch.half, device = dev),
                }
                if getattr(d, "_int8_kv", False):
                    self._mtp_kv.update(self._alloc_int8_shadow(
                        1, sdepth, d.num_global_kv_heads, d.global_head_dim, dev))
                    self._make_i8_primary(1, d, dev)
        return self._mtp_kv

    # INT8-primary MTP shadow: the full-layer fp16 buffers shrink to a small gather
    # STAGING depth; the INT8 copy is the only full-depth storage the drafter reads
    # (VRAM ~halved vs fp16, and the int8 kernel reads half the bytes). SWA rings
    # stay fp16 (small). The drafter's full-layer attention ALWAYS uses the int8
    # kernel in this mode -- there is no fp16 full-depth fallback.
    _I8_STAGE = 4096

    def _make_i8_primary(self, B, d, dev):
        st = self._mtp_kv
        with torch.inference_mode(False):
            st["kf"] = torch.zeros((B, self._I8_STAGE, d.num_global_kv_heads,
                                    d.global_head_dim), dtype = torch.half, device = dev)
            st["vf"] = torch.zeros((B, self._I8_STAGE, d.num_global_kv_heads,
                                    d.global_head_dim), dtype = torch.half, device = dev)
        st["i8p"] = True

    def _stage_full_delta(self, row, fl0, cpu_k, cpu_v):
        """Copy a joined fp16 full-layer delta (CPU) into the INT8 primary shadow via
        the small staging buffer, chunk by chunk (the first gather / re-pull can be
        the whole context; steady-state deltas are a few rows)."""
        st = self._mtp_kv
        from exllamav2.ext import exllamav2_ext as ext_c
        n = cpu_k.shape[0]
        kvh, hd = cpu_k.shape[1], cpu_k.shape[2]
        sk = st["kf"][row] if row is not None else st["kf"][0]
        sv = st["vf"][row] if row is not None else st["vf"][0]
        k8 = st["kf8"][row:row + 1] if row is not None else st["kf8"]
        v8 = st["vf8"][row:row + 1] if row is not None else st["vf8"]
        ks = st["kfs"][row:row + 1] if row is not None else st["kfs"]
        vs = st["vfs"][row:row + 1] if row is not None else st["vfs"]
        from exllamav2.cache import kv_i8_group
        _g = kv_i8_group(ks, hd, k8)
        for i in range(0, n, self._I8_STAGE):
            c = min(self._I8_STAGE, n - i)
            sk[:c].copy_(cpu_k[i:i + c])
            sv[:c].copy_(cpu_v[i:i + c])
            ext_c.kv_quant_chunk(sk[:c], sv[:c], k8, v8, ks, vs,
                                 fl0 + i, c, kvh, hd, _g)

    def _alloc_int8_shadow(self, B, sdepth, kvh, hd, dev):
        """INT8 copy of the FULL-layer joined shadow (opt-in EXL2_MTP_INT8_KV): the
        drafter's int8 flash-decode reads half the bytes at long context. SWA rings
        stay fp16 (small). Same symmetric scheme as the target's EXL2_KV_INT8 shadow;
        quantized on gather/clone/restore, never read past the gather frontier.

        Scale granularity MATCHES the target: in "i8" gather mode the shadow receives
        the target's INT8 bytes + scales verbatim (no re-quantize), so per-group target
        scales (EXL2_KV_INT8_GROUP) require a 4-D shadow scale layout. When the target
        is fp16 the shadow is re-quantized per-head here -> 3-D."""
        from exllamav2.cache import kv_i8_group
        g = 0
        mc = self.cache
        lf = getattr(self.mtp_drafter, "t_last_full", None)
        if getattr(mc, "int8_primary", False) and lf is not None \
                and lf in getattr(mc, "kv_i8", {}):
            g = kv_i8_group(mc.kv_i8[lf][2], hd, mc.kv_i8[lf][0])
        ss = (B, sdepth, kvh, hd // g) if g else (B, sdepth, kvh)
        with torch.inference_mode(False):
            return {
                "kf8": torch.zeros((B, sdepth, kvh, hd), dtype = torch.int8, device = dev),
                "vf8": torch.zeros((B, sdepth, kvh, hd), dtype = torch.int8, device = dev),
                "kfs": torch.zeros(ss, dtype = torch.half, device = dev),
                "vfs": torch.zeros(ss, dtype = torch.half, device = dev),
            }

    def _quant_shadow_range(self, row, start, end):
        """Quantize full-layer shadow rows [start, end) of one row (None = scalar 3-D
        shadow) into the INT8 copy. Eager (gather/clone/restore run between rounds)."""
        st = self._mtp_kv
        if st is None or "kf8" not in st or end <= start:
            return
        from exllamav2.ext import exllamav2_ext as ext_c, none_tensor
        if row is None:
            kf, vf = st["kf"].unsqueeze(0), st["vf"].unsqueeze(0)
            kf8, vf8 = st["kf8"], st["vf8"]
            kfs, vfs = st["kfs"], st["vfs"]
        else:
            kf, vf = st["kf"][row:row + 1], st["vf"][row:row + 1]
            kf8, vf8 = st["kf8"][row:row + 1], st["vf8"][row:row + 1]
            kfs, vfs = st["kfs"][row:row + 1], st["vfs"][row:row + 1]
        pos = torch.tensor([start], dtype = torch.int32, device = kf.device)
        ext_c.kv_quant_shadow(kf, vf, kf8, vf8, kfs, vfs, pos,
                              1, end - start, kf.shape[2], kf.shape[3], none_tensor)

    def _reset_mtp_kv(self):
        """Reset the gather bookkeeping and re-zero the shadow, KEEPING the buffers.
        Freeing them here (the old `_mtp_kv = None`) forced a post-prefill reallocation
        of 1.25 GB at the worst possible allocator state (debug10.txt OOM). Re-zeroing
        ~1.3 GB costs ~1.5 ms per job -- nothing against seconds of prefill."""
        st = self._mtp_kv
        if st is None:
            return
        with torch.inference_mode():
            for _k in ("kf", "vf", "ks", "vs"):
                st[_k].zero_()
            for _k in ("kf8", "vf8", "kfs", "vfs"):
                if _k in st:
                    st[_k].zero_()
        st["fl"] = 0
        st["sl"] = 0
        st["wb"] = 0
        if "fls" in st:
            B = len(st["fls"])
            st["fls"] = [0] * B
            st["sls"] = [0] * B
            st["wbs"] = [0] * B

    def _reset_mtp_kv_row(self, r):
        """Re-zero ONE slot's shadow rows + bookkeeping (slot lineage reset). Keeps the
        buffers allocated; other slots' gathered K/V is untouched."""
        st = self._mtp_kv
        if st is None or "fls" not in st:
            return
        with torch.inference_mode():
            for _k in ("kf", "vf", "ks", "vs"):
                st[_k][r].zero_()
            for _k in ("kf8", "vf8", "kfs", "vfs"):
                if _k in st:
                    st[_k][r].zero_()
        st["fls"][r] = 0
        st["sls"][r] = 0
        st["wbs"][r] = 0

    def _kv_head_widths(self, layer_idx):
        """Per-rank KV head counts for one layer, from the target's geometry split.

        The TP cache shards KV heads with integer_split (largest-remainder), so on
        non-power-of-two GPU counts the ranks hold DIFFERENT widths (Gemma-4 on 3
        GPUs: full kv 4 -> 2/1/1, SWA kv 16 -> 6/5/5). The MTP gather joins the
        ranks' actual slices along the head axis, so it must unpack each rank's real
        width -- not total // world (which only matched when every rank held the
        same count). A rank absent from the split holds 0 heads of that geometry
        (e.g. full kv 4 across 5 GPUs -> 1/1/1/1/0); callers use .get(dev, 0)."""
        hd, qh, kvh, full = self.config.get_layer_attn_geometry(layer_idx)
        split = self.model.tp_context.geometry_splits[(hd, qh, kvh, full)]["kv"][0]
        return {dev: b - a for dev, a, b in split}

    @_fanout_drain
    def gather_kv_mtp(self):
        """Give the drafter the target's last full (59) and sliding (58) K/V, joined
        along the kv-head axis, on the drafter's device.

        Returns ``(k_full, v_full, k_swa, v_swa, seq_len, window_beg)``.

        INCREMENTAL: the full-attention cache is append-only, so after the first
        (full-length) gather only the NEW rows since the previous gather are pulled
        from each rank (a handful of rows per round, not the whole 128k context).
        Change98: the SWA ring is incremental too. The ring shift is a physical
        left-copy of whole pages (cache.shift_ring), so the parent mirrors the same
        shift on its joined shadow buffers (a cheap device copy) and then pulls only
        the rows appended since the last gather -- a handful of rows per round
        instead of re-pulling the whole ~10 MB/rank valid prefix. A full rotation
        (shift == ring) leaves the ring data unchanged and forces a prefix re-pull;
        non-monotonic bookkeeping (not expected in the round protocol) also falls
        back to a full re-pull. All pipe requests are issued up front and all
        replies collected afterwards, so the workers' GPU->CPU copies overlap
        instead of serialising.
        """
        import torch
        assert self.mtp_drafter is not None, "call enable_mtp(drafter) first"
        d = self.mtp_drafter
        lf, ls = d.t_last_full, d.t_last_swa
        mc = self.cache
        dev = d.dev
        seq_len = mc.current_seq_len
        window_beg = getattr(mc, "window_beg", 0)
        swa_len = max(0, min(seq_len - window_beg, mc.kv_state_size))

        st = self._mtp_kv
        if st is None:
            # No-shadow mode: the distributed draft_cross_attn reads native per-rank KV;
            # the gather supplies only the lengths the drafter needs (no joined buffers).
            return None, None, None, None, seq_len, window_beg

        # Opt-in sub-phase cost trace (EXL2_MTP_COST_TRACE=1): separates the mirror
        # device copy, the master D2H + pipe sends, the worker-reply wait (worker pack
        # + stream sync), and the shadow H2D -- pins where the long-ctx gather cost
        # lives. No overhead when unset.
        _trace = os.environ.get("EXL2_MTP_COST_TRACE", "0") == "1"
        if _trace:
            import time as _time
            _tc = _time.perf_counter
            _t0 = _tc()
            _tm = {}

        # ---- SWA ring: mirror the page shift on the shadow, pull only new rows ----
        ring = mc.kv_state_size
        swa_shift = window_beg - st["wb"]
        swa_start = max(st["sl"], window_beg) - window_beg   # ring slot of first new row
        if swa_shift < 0 or seq_len < st["sl"] or swa_start > swa_len:
            # Defensive full re-pull: bookkeeping moved backwards (not expected in the
            # round protocol -- the committed seq_len advances by m_acc + 1 >= 1 per
            # round, and window_beg is monotonic within a sequence).
            swa_shift = 0
            swa_start = 0
        if 0 < swa_shift < ring:
            # Mirror cache.shift_ring's physical left-copy on the joined shadow.
            st["ks"][:ring - swa_shift].copy_(st["ks"][swa_shift:].clone())
            st["vs"][:ring - swa_shift].copy_(st["vs"][swa_shift:].clone())
        # swa_shift == ring is a full rotation: the ring data is unchanged and the valid
        # prefix consists only of rows written after it (window_beg > st["sl"] forces
        # swa_start == 0), so the delta pull below re-covers the whole prefix.
        if _trace:
            _tm["mirror"] = _tc() - _t0
            _t0 = _tc()

        # ---- packed pull: ONE message per worker (was 2 commands + 2 replies each) ----
        # Each worker packs [K_full | V_full | K_swa | V_swa] deltas into one pinned CPU
        # tensor (async D2H + single sync); the parent unpacks zero-copy views, joins the
        # ranks along the kv-head axis on CPU (a few KB), and copies straight into the
        # device shadow -- 4 H2D total instead of 8 H2D + 4 device cats + 4 assigns.
        # Per-rank KV head widths (uneven splits on 3/5 GPUs: integer_split gives e.g.
        # full kv 4 -> 2/1/1, SWA kv 16 -> 6/5/5). The worker packs its ACTUAL slice;
        # the parent must unpack each rank's real width and join in device order, not
        # assume total // world. The master (device 0) slice is appended directly.
        fw = self._kv_head_widths(lf)
        sw = self._kv_head_widths(ls)
        df = seq_len - st["fl"]
        ds = swa_len - swa_start
        mode = _i8_gather_mode(self.master_ctx, getattr(d, "_int8_kv", False),
                               getattr(d, "t_last_full", None), getattr(d, "t_last_swa", None))
        # issue every request first (workers copy in parallel), then collect
        for device, w in sorted(self.workers.items()):
            w.send("kv-pack", (lf, st["fl"], seq_len, ls, swa_start, swa_len, mode))
        # master's own slices, on CPU like the workers' so the join is uniform
        if mode == "i8":
            _ki, _vi, _ks, _vs = mc.kv_i8[lf]
            full_k = [_ki[0, st["fl"]:seq_len].detach().cpu()]
            full_v = [_vi[0, st["fl"]:seq_len].detach().cpu()]
            full_ks = [_ks[0, st["fl"]:seq_len].detach().cpu()]
            full_vs = [_vs[0, st["fl"]:seq_len].detach().cpu()]
        elif mode == "deq":
            _mk, _mv = _dequant_full_slice(self.master_ctx, lf, 0, st["fl"], seq_len)
            full_k = [_mk.cpu()]
            full_v = [_mv.cpu()]
        else:
            full_k = [mc.key_states[lf][0, st["fl"]:seq_len].detach().cpu()]
            full_v = [mc.value_states[lf][0, st["fl"]:seq_len].detach().cpu()]
        swa_k = [mc.key_states[ls][0, swa_start:swa_len].detach().cpu()]
        swa_v = [mc.value_states[ls][0, swa_start:swa_len].detach().cpu()]
        if _trace:
            _tm["cpu"] = _tc() - _t0
            _t0 = _tc()
        for device, w in sorted(self.workers.items()):
            flat = w.recv()
            fkh, skh = fw.get(device, 0), sw.get(device, 0)
            if mode == "i8":
                k8, ksvs, swa = flat
                _ng = mc.kv_i8[lf][2].shape[3] if mc.kv_i8[lf][2].dim() == 4 else 1
                o = 0
                for rows, kh, hd, acc in ((df, fkh, d.global_head_dim, full_k),
                                          (df, fkh, d.global_head_dim, full_v)):
                    n = rows * kh * hd
                    acc.append(k8[o:o + n].view(torch.int8).view(rows, kh, hd))
                    o += n
                o = 0
                for rows, kh, acc in ((df, fkh, full_ks), (df, fkh, full_vs)):
                    n = rows * kh * _ng
                    acc.append(ksvs[o:o + n].view(rows, kh, _ng) if _ng > 1
                               else ksvs[o:o + n].view(rows, kh))
                    o += n
                o = 0
                for rows, kh, hd, acc in ((ds, skh, d.head_dim, swa_k),
                                          (ds, skh, d.head_dim, swa_v)):
                    n = rows * kh * hd
                    acc.append(swa[o:o + n].view(rows, kh, hd))
                    o += n
            else:
                o = 0
                for rows, kh, hd, acc in ((df, fkh, d.global_head_dim, full_k),
                                          (df, fkh, d.global_head_dim, full_v),
                                          (ds, skh, d.head_dim, swa_k),
                                          (ds, skh, d.head_dim, swa_v)):
                    n = rows * kh * hd
                    acc.append(flat[o:o + n].view(rows, kh, hd))
                    o += n
        if _trace:
            _tm["recv"] = _tc() - _t0
            _t0 = _tc()
        if df > 0:
            if mode == "i8":
                # INT8 crosses the pipe directly: join along the kv-head axis and
                # copy into the drafter's INT8 primary shadow -- no re-quantize.
                st["kf8"][0, st["fl"]:seq_len].copy_(torch.cat(full_k, dim = 1))
                st["vf8"][0, st["fl"]:seq_len].copy_(torch.cat(full_v, dim = 1))
                st["kfs"][0, st["fl"]:seq_len].copy_(torch.cat(full_ks, dim = 1))
                st["vfs"][0, st["fl"]:seq_len].copy_(torch.cat(full_vs, dim = 1))
            elif st.get("i8p"):
                self._stage_full_delta(None, st["fl"],
                                       torch.cat(full_k, dim = 1), torch.cat(full_v, dim = 1))
            else:
                st["kf"][st["fl"]:seq_len].copy_(torch.cat(full_k, dim = 1))
                st["vf"][st["fl"]:seq_len].copy_(torch.cat(full_v, dim = 1))
        # (after a rewind, st["fl"] < seq_len and the delta above re-writes from there)
        st["fl"] = seq_len

        if ds > 0:
            st["ks"][swa_start:swa_len].copy_(torch.cat(swa_k, dim = 1))
            st["vs"][swa_start:swa_len].copy_(torch.cat(swa_v, dim = 1))
        st["sl"] = seq_len
        st["wb"] = window_beg

        if _trace:
            _tm["h2d"] = _tc() - _t0
            tr = getattr(self, "_kv_trace", None)
            if tr is None:
                tr = self._kv_trace = {"n": 0, "mirror": 0.0, "cpu": 0.0,
                                       "recv": 0.0, "h2d": 0.0, "df": 0, "ds": 0,
                                       "shifts": 0, "repulls": 0}
            tr["n"] += 1
            for _k in ("mirror", "cpu", "recv", "h2d"):
                tr[_k] += _tm[_k]
            tr["df"] += df
            tr["ds"] += ds
            tr["shifts"] += 1 if swa_shift > 0 else 0
            tr["repulls"] += 1 if (swa_start == 0 and ds == swa_len and swa_len > 0) else 0
            if tr["n"] % 50 == 0:
                _n = tr["n"]
                print(f"[kv-trace] {_n} gathers ctx={seq_len} ms/gather "
                      f"mirror={tr['mirror']/_n*1000:.2f} cpu={tr['cpu']/_n*1000:.2f} "
                      f"recv={tr['recv']/_n*1000:.2f} h2d={tr['h2d']/_n*1000:.2f} "
                      f"avg_df={tr['df']/_n:.1f} avg_ds={tr['ds']/_n:.1f} "
                      f"shifts={tr['shifts']} repulls={tr['repulls']}", flush=True)

        if st.get("i8p"):
            return (None, None, st["ks"][:swa_len], st["vs"][:swa_len],
                    seq_len, window_beg)
        return (st["kf"][:seq_len], st["vf"][:seq_len],
                st["ks"][:swa_len], st["vs"][:swa_len],
                seq_len, window_beg)

    @_fanout_drain
    def gather_kv_mtp_batch(self, rows):
        """Multi-batch incremental gather: refresh the joined shadow rows for ``rows``
        (the active verify batch). Same delta protocol as gather_kv_mtp, per row: mirror
        each row's SWA page shift on its shadow, pull only the new full/SWA rows, ONE
        packed pipe message per worker covering every row. The drafter then reads the
        4-D shadows directly (gather_target_batch)."""
        assert self.mtp_drafter is not None, "call enable_mtp(drafter) first"
        d = self.mtp_drafter
        lf, ls = d.t_last_full, d.t_last_swa
        mc = self.cache
        st = self._mtp_kv
        if st is None:
            # No-shadow: distributed cross-attn reads native per-rank KV; the drafter
            # gets per-row lengths from gather_target_batch (cache.seq_lens). No gather.
            return
        assert st["kf"].dim() == 4, "batch gather needs max_batch > 1"
        ring = mc.kv_state_size
        # Per-rank KV head widths (uneven splits on 3/5 GPUs); see gather_kv_mtp.
        fw = self._kv_head_widths(lf)
        sw = self._kv_head_widths(ls)

        specs, meta = [], []
        for r in rows:
            seq_len = mc.seq_lens[r]
            # Fail loudly at the source if a row ever runs past the cache depth: the
            # worker's pack clamps to the buffer width while the parent's delta math
            # doesn't, so an overflow desyncs the flat layout (cryptic view error).
            assert seq_len <= mc.max_seq_len, \
                f"gather_kv_mtp_batch: row {r} position {seq_len} exceeds cache depth " \
                f"{mc.max_seq_len} (generation must be capped at admission)"
            wb = mc.window_begs[r]
            swa_len = max(0, min(seq_len - wb, ring))
            swa_shift = wb - st["wbs"][r]
            swa_start = max(st["sls"][r], wb) - wb
            if swa_shift < 0 or seq_len < st["sls"][r] or swa_start > swa_len:
                # Defensive full re-pull for this row (bookkeeping moved backwards).
                swa_shift = 0
                swa_start = 0
            if 0 < swa_shift < ring:
                st["ks"][r, :ring - swa_shift].copy_(st["ks"][r, swa_shift:].clone())
                st["vs"][r, :ring - swa_shift].copy_(st["vs"][r, swa_shift:].clone())
            df = seq_len - st["fls"][r]
            fl0 = st["fls"][r]
            if df < 0:
                # Row reused for a SHORTER prompt than its last gather (slot reset /
                # mid-prefill preemption): re-pull the full layer from 0, mirroring the
                # SWA backward guard above. Without this, view(df<0, ...) crashes.
                fl0 = 0
                df = seq_len
            ds = swa_len - swa_start
            specs.append((r, fl0, seq_len, swa_start, swa_len))
            meta.append((seq_len, swa_len, swa_start, df, ds))

        mode = _i8_gather_mode(self.master_ctx, getattr(d, "_int8_kv", False),
                               getattr(d, "t_last_full", None), getattr(d, "t_last_swa", None))
        for device, w in sorted(self.workers.items()):
            w.send("kv-pack-batch", (lf, ls, specs, mode))

        parts = []
        for (r, fl0, fl1, sl0, sl1) in specs:
            if mode == "i8":
                _ki, _vi, _ks, _vs = mc.kv_i8[lf]
                parts.append([
                    [_ki[r, fl0:fl1].detach().cpu()],
                    [_vi[r, fl0:fl1].detach().cpu()],
                    [mc.key_states[ls][r, sl0:sl1].detach().cpu()],
                    [mc.value_states[ls][r, sl0:sl1].detach().cpu()],
                    [_ks[r, fl0:fl1].detach().cpu()],
                    [_vs[r, fl0:fl1].detach().cpu()],
                ])
            elif mode == "deq":
                _mk, _mv = _dequant_full_slice(self.master_ctx, lf, r, fl0, fl1)
                parts.append([
                    [_mk.cpu()], [_mv.cpu()],
                    [mc.key_states[ls][r, sl0:sl1].detach().cpu()],
                    [mc.value_states[ls][r, sl0:sl1].detach().cpu()],
                ])
            else:
                parts.append([
                    [mc.key_states[lf][r, fl0:fl1].detach().cpu()],
                    [mc.value_states[lf][r, fl0:fl1].detach().cpu()],
                    [mc.key_states[ls][r, sl0:sl1].detach().cpu()],
                    [mc.value_states[ls][r, sl0:sl1].detach().cpu()],
                ])
        for device, w in sorted(self.workers.items()):
            flat = w.recv()
            fkh, skh = fw.get(device, 0), sw.get(device, 0)
            if mode == "i8":
                k8, ksvs, swa = flat
                _ng = mc.kv_i8[lf][2].shape[3] if mc.kv_i8[lf][2].dim() == 4 else 1
                o8 = os_ = osw = 0
                for bi in range(len(specs)):
                    df, ds = meta[bi][3], meta[bi][4]
                    for rows_n, kh, hd, acc in ((df, fkh, d.global_head_dim, parts[bi][0]),
                                                (df, fkh, d.global_head_dim, parts[bi][1])):
                        n = rows_n * kh * hd
                        acc.append(k8[o8:o8 + n].view(torch.int8).view(rows_n, kh, hd))
                        o8 += n
                    for rows_n, kh, acc in ((df, fkh, parts[bi][4]), (df, fkh, parts[bi][5])):
                        n = rows_n * kh * _ng
                        acc.append(ksvs[os_:os_ + n].view(rows_n, kh, _ng) if _ng > 1
                                   else ksvs[os_:os_ + n].view(rows_n, kh))
                        os_ += n
                    for rows_n, kh, hd, acc in ((ds, skh, d.head_dim, parts[bi][2]),
                                                (ds, skh, d.head_dim, parts[bi][3])):
                        n = rows_n * kh * hd
                        acc.append(swa[osw:osw + n].view(rows_n, kh, hd))
                        osw += n
            else:
                o = 0
                for bi in range(len(specs)):
                    df, ds = meta[bi][3], meta[bi][4]
                    for rows_n, kh, hd, acc in ((df, fkh, d.global_head_dim, parts[bi][0]),
                                                (df, fkh, d.global_head_dim, parts[bi][1]),
                                                (ds, skh, d.head_dim, parts[bi][2]),
                                                (ds, skh, d.head_dim, parts[bi][3])):
                        n = rows_n * kh * hd
                        acc.append(flat[o:o + n].view(rows_n, kh, hd))
                        o += n
        for bi, r in enumerate(rows):
            seq_len, swa_len, swa_start, df, ds = meta[bi]
            fl0 = specs[bi][1]
            if df > 0:
                if mode == "i8":
                    st["kf8"][r, fl0:seq_len].copy_(torch.cat(parts[bi][0], dim = 1))
                    st["vf8"][r, fl0:seq_len].copy_(torch.cat(parts[bi][1], dim = 1))
                    st["kfs"][r, fl0:seq_len].copy_(torch.cat(parts[bi][4], dim = 1))
                    st["vfs"][r, fl0:seq_len].copy_(torch.cat(parts[bi][5], dim = 1))
                elif st.get("i8p"):
                    self._stage_full_delta(r, fl0,
                                           torch.cat(parts[bi][0], dim = 1),
                                           torch.cat(parts[bi][1], dim = 1))
                else:
                    st["kf"][r, fl0:seq_len].copy_(torch.cat(parts[bi][0], dim = 1))
                    st["vf"][r, fl0:seq_len].copy_(torch.cat(parts[bi][1], dim = 1))
            st["fls"][r] = seq_len
            if ds > 0:
                st["ks"][r, swa_start:swa_len].copy_(torch.cat(parts[bi][2], dim = 1))
                st["vs"][r, swa_start:swa_len].copy_(torch.cat(parts[bi][3], dim = 1))
            st["sls"][r] = seq_len
            st["wbs"][r] = mc.window_begs[r]
        return st

    @_fanout_drain
    def forward(self, input_ids, past_len, seq_len, batch_size, last_id_only,
                graph_verify = False, return_row_states = False, return_row_aux = False,
                row = None):
        """
        Fan out the step, then run the master's own share.

        Every worker is given the command BEFORE the master runs its slice, so the workers'
        work overlaps the master's instead of following it. That overlap is the point of the
        whole exercise: four dispatch threads instead of one.

        ``graph_verify=True`` marks the MTP verify window (fixed q_len) as graph-capturable
        on every rank (Change98).

        ``return_row_states=True`` (bonus-forward elimination) returns ``(logits, row_states)``
        from the master: the pre-final-norm hidden state of every processed row. Only the
        master produces a value (workers return None), so no CUDA tensor crosses a pipe.
        The states are the verify graph's static buffer -- consume them before the next
        replay (the driver copies them to CPU immediately).

        ``row`` (multi-row paged cache): the physical cache slot this scalar step belongs
        to. Scopes the page tables / SWA ring prep to that slot for the duration of the
        forward (None = legacy single-sequence behaviour, byte-unchanged).
        """
        for device, w in sorted(self.workers.items()):
            w.send("forward", (input_ids, past_len, seq_len, batch_size, last_id_only,
                               graph_verify, return_row_states, return_row_aux, row))

        # Master's own share, overlapped with the workers.
        with torch.cuda.stream(_compute_stream(self.master_ctx["device"])):
            logits = _worker_forward(self.master_ctx, input_ids, past_len, seq_len,
                                     batch_size, last_id_only, graph_verify, return_row_states,
                                     return_row_aux, row)

        # Collect the workers' replies so their errors surface here rather than as a hang.
        worker_out = [w.recv() for _, w in sorted(self.workers.items())]

        if return_row_aux and logits is not None:
            # DFlash verify: (logits, aux) with the ranks' shards joined when the
            # step ran seqpar-sharded (decode_repl off); normally full-width from
            # the master alone. aux is the verify graph's STATIC buffer, already
            # copied to CPU by the worker wrapper -- consume before next replay.
            lg, aux0 = logits
            aux = _join_aux(aux0, worker_out, len(self.model._dflash_aux_taps),
                            self.config.hidden_size)
            return lg, aux

        return logits

    # ------------------------------------------------------------------ multi-batch

    def row_view(self, row):
        """Persistent row-scoped cache facade (eager prefill / solo streaming runs)."""
        return self.cache.row_view(row)

    @_fanout_drain
    def forward_batch(self, input_ids, seq_lens, row_map, last_id_only = True,
                      graph_verify = False, return_row_states = False,
                      return_row_aux = False):
        """One graphed multi-batch step. ``seq_lens``/``row_map`` are per-BATCH-ROW
        (length B = the round's active subset, which may be smaller than max_batch);
        ``row_map[b]`` names batch row b's cache row. Every rank adopts the values into
        those cache rows only -- other slots' bookkeeping is untouched. The ring prep
        inside forward_tp_batch persists its shifts into cache.window_begs[r] on every
        rank (deterministic, no extra traffic). Returns the master's logits (and
        row_states when requested); workers return None."""
        seq_lens = list(seq_lens)
        row_map = list(row_map)
        wb_rows = [self.cache.window_begs[r] for r in row_map]
        for b, r in enumerate(row_map):
            self.cache.seq_lens[r] = seq_lens[b]
        for device, w in sorted(self.workers.items()):
            w.send("forward-batch", (input_ids, seq_lens, list(wb_rows), row_map,
                                     last_id_only, graph_verify, return_row_states,
                                     return_row_aux))
        with torch.cuda.stream(_compute_stream(self.master_ctx["device"])):
            out = _worker_forward_batch(self.master_ctx, input_ids, seq_lens,
                                        wb_rows, row_map,
                                        last_id_only, graph_verify, return_row_states,
                                        return_row_aux)
        for device, w in sorted(self.workers.items()):
            w.recv()
        # return_row_aux (DFlash batched verify): the verify window runs decode_repl
        # full-width, so the aux (B, q_len, taps*H) is master-only -- workers return
        # None and out is already (logits, aux). No seqpar join needed.
        return out

    @_fanout_drain
    def load_lora(self, directory: str, scaling: float = 1.0) -> int:
        """Load an adapter on EVERY rank (theplan.md §13). Returns the 1-based
        lora_id used for per-row routing (0 = base). Load order must match across
        ranks -- the id is the adapter's position in the load sequence."""
        from exllamav2.lora import ExLlamaV2Lora
        for device, w in sorted(self.workers.items()):
            w.send("load-lora", (directory, scaling))
        ids = []
        for device, w in sorted(self.workers.items()):
            ids.append(w.recv())
        # Mask buffers cover the cache's batch capacity (cfg.max_batch_size is not
        # reliably set by the serving layer).
        self.model._lora_mask_cap = self.cache.batch_size
        lora = ExLlamaV2Lora.from_directory(self.model, directory, scaling)
        if not hasattr(self, "_loras"):
            self._loras = []
        self._loras.append(lora)
        lid = len(self._loras)
        assert all(i == lid for i in ids), "LoRA load order desync across ranks"
        return lid

    @_fanout_drain
    def unload_loras(self):
        for device, w in sorted(self.workers.items()):
            w.send("unload-loras", ())
        for device, w in sorted(self.workers.items()):
            w.recv()
        for l in getattr(self, "_loras", []):
            l.unload()
        self._loras = []
        lids = getattr(self.cache, "lora_ids", None)
        if lids:
            for r in range(len(lids)):
                self.set_row_lora(r, 0)

    @_fanout_drain
    def requantize_layers(self, spec: dict) -> dict:
        """Runtime on-demand requant on EVERY rank (master + workers). Each rank
        requantizes its own shard with the identical spec and releases its TP graphs
        (recapture at the new weight addresses). Must be called while idle. Returns
        the master's report; worker reports are checked for requant-count agreement."""
        for device, w in sorted(self.workers.items()):
            w.send("requant", spec)
        reports = []
        for device, w in sorted(self.workers.items()):
            reports.append(w.recv())
        master = self.model.requantize_layers(spec)
        for r in reports:
            if isinstance(r, dict) and r.get("requanted") != master["requanted"]:
                print(f"[requant] WARNING: rank requant count {r.get('requanted')} != "
                      f"master {master['requanted']} (shard geometry differs)", flush=True)
        return master

    @_fanout_drain
    def set_row_lora(self, row: int, lora_id: int):
        """Assign a cache row's adapter identity on every rank. The scheduler calls
        this at job admission / reset / clone / cold-restore; reuse matching must
        compare row_lora(row) against the incoming job's adapter (§13: K/V differs
        across LoRA states, lineages never cross identities)."""
        if not hasattr(self.cache, "lora_ids"):
            self.cache.lora_ids = [0] * self.cache.batch_size
        self.cache.lora_ids[row] = lora_id
        for device, w in sorted(self.workers.items()):
            w.send("set-lora-row", (row, lora_id))
        for device, w in sorted(self.workers.items()):
            w.recv()

    def row_lora(self, row: int) -> int:
        lids = getattr(self.cache, "lora_ids", None)
        return lids[row] if lids else 0

    @_fanout_drain
    def prefill_staging_begin(self, row, needed):
        """INT8-primary batch prefill: open the fp16 staging for row ``row`` on
        every rank (depth >= needed = the position this prefill will reach).
        The scheduler calls this once before its chunk loop; the per-chunk KV
        write quantizes into the INT8 primary, so decode rounds interleaved
        between chunks read consistent INT8 for every committed row."""
        if not (getattr(self.cache, "int8_primary", False)
                or getattr(self.cache, "swa_quant", False)):
            return
        for device, w in sorted(self.workers.items()):
            w.send("i8-stage-begin", (row, needed))
        self.cache.begin_prefill_staging(needed, row = row)
        for device, w in sorted(self.workers.items()):
            w.recv()

    @_fanout_drain
    def prefill_staging_begin_batch(self, needed, rows=None):
        """Open fp16 prefill staging for BATCHED PREFILL on every rank. With ``rows``
        (the prefilling cache rows) and lazy staging on, each rank opens the SAME
        per-row lazy staging the serial path uses -- full layers materialize one at a
        time on demand in the attention write path, so the transient stays at serial
        levels instead of a whole-cache batch-width allocation that OOMs deep batched
        prefills. ``rows=None`` keeps the legacy whole-cache batch-width staging."""
        if not (getattr(self.cache, "int8_primary", False)
                or getattr(self.cache, "swa_quant", False)):
            return
        for device, w in sorted(self.workers.items()):
            w.send("i8-stage-begin", (None, needed, rows))
        self.cache.begin_prefill_staging(needed, row=None, rows=rows)
        for device, w in sorted(self.workers.items()):
            w.recv()

    @_fanout_drain
    def prefill_staging_end_batch(self):
        """Free the whole-cache batched staging (row=None)."""
        if not (getattr(self.cache, "int8_primary", False)
                or getattr(self.cache, "swa_quant", False)):
            return
        for device, w in sorted(self.workers.items()):
            w.send("i8-stage-end", (None,))
        self.cache.end_prefill_staging(row=None)
        for device, w in sorted(self.workers.items()):
            w.recv()

    @_fanout_drain
    def prefill_staging_end(self, row):
        """Close the row's fp16 staging (frees the full-depth fp16 buffers once
        no row is prefilling). Safe to call when staging was never opened."""
        if not (getattr(self.cache, "int8_primary", False)
                or getattr(self.cache, "swa_quant", False)):
            return
        for device, w in sorted(self.workers.items()):
            w.send("i8-stage-end", (row,))
        self.cache.end_prefill_staging(row = row)
        for device, w in sorted(self.workers.items()):
            w.recv()

    @_fanout_drain
    def forward_row(self, row, input_ids, last_id_only = True, preprocess_only = False):
        """Eager prefill chunk into one cache row (the scheduler drives the chunk loop
        so decode rounds can interleave between chunks). Returns the master's logits
        (None when preprocess_only)."""
        for device, w in sorted(self.workers.items()):
            w.send("forward-row", (row, input_ids, last_id_only, preprocess_only))
        out = _worker_forward_row(self.master_ctx, row, input_ids, last_id_only,
                                  preprocess_only)
        for device, w in sorted(self.workers.items()):
            w.recv()
        return out

    @_fanout_drain
    def forward_prefill_batch(self, input_ids, seq_lens, window_begs, row_map,
                              return_row_states = False, preprocess_only = False,
                              last_id_only = True):
        """Eager BATCHED PREFILL across B>1 cache rows (master + workers lockstep).
        input_ids (B, q_len); per-row seq_lens/window_begs/row_map. Each rank runs the
        same deterministic per-row SWA ring prep + eager module loop, so collectives
        stay in lockstep. Returns the master's logits (or (logits, row_states)); workers
        return None. The caller owns per-row bookkeeping; read cache.window_begs[r] /
        seq_lens[r] after the call for the ring-shifted origins. Open per-row fp16
        staging (prefill_staging_begin) before the chunk loop, close after."""
        args = (input_ids, list(seq_lens), list(window_begs), list(row_map),
                return_row_states, preprocess_only, last_id_only)
        for device, w in sorted(self.workers.items()):
            w.send("forward-prefill-batch", args)
        with torch.cuda.stream(_compute_stream(self.master_ctx["device"])):
            out = _worker_forward_prefill_batch(self.master_ctx, *args)
            torch.cuda.current_stream().synchronize()
        for device, w in sorted(self.workers.items()):
            w.recv()
        return out

    @_fanout_drain
    def forward_state_row(self, row, input_ids, last_id_only = True, return_row_aux = False):
        """Solo decode-shaped forward on one row returning (logits, last_state) — the
        MTP heal / recommit path. Eager on every rank (no row-view graph captures).
        return_row_aux (DFlash): also returns the per-row aux taps (3-tuple)."""
        for device, w in sorted(self.workers.items()):
            w.send("forward-state-row", (row, input_ids, last_id_only, return_row_aux))
        out = _worker_forward_state_row(self.master_ctx, row, input_ids, last_id_only,
                                        return_row_aux)
        for device, w in sorted(self.workers.items()):
            w.recv()
        return out

    @_fanout_drain
    def set_mm_embeddings(self, indexed_embeddings):
        """Publish the active jobs' multimodal indexed embeddings on EVERY rank's
        model (master + workers). The embedding module reads them on any prefill
        forward; decode ids never match the placeholder ranges so this is inert on
        decode/graphs. Pass None to clear. Called on the scheduler thread at vision
        job admission / finish (the union of active jobs' embeddings).

        Only the picklable payload (first_index / length / embeddings tensor) crosses
        the pipe -- NOT the ExLlamaV2MMEmbedding object itself, which holds a reference
        to the whole model and fails to pickle (ArchParams local class)."""
        refs = None
        if indexed_embeddings:
            refs = [_MMEmbeddingRef(ie.first_index, ie.length, ie.embeddings)
                    for ie in indexed_embeddings]
        self.model._mm_indexed_embeddings = refs
        for device, w in sorted(self.workers.items()):
            w.send("set-mm-embeddings", (refs,))
        for device, w in sorted(self.workers.items()):
            w.recv()

    @_fanout_drain
    def forward_row_states(self, row, input_ids):
        """Eager prefill chunk on one row returning (logits, row_states) where
        row_states is (1, T, H) pre-final-norm state per position. Built-in MTP
        drafter prefill needs the target's per-position states over the prompt."""
        for device, w in sorted(self.workers.items()):
            w.send("forward-row-states", (row, input_ids))
        # BUG 114 same-stream contract: run the master's row-state forward on the
        # compute/TP stream (matches forward_state / forward-batch). The seqpar
        # gather_residual returns a shared cached collective buffer; on the legacy
        # default stream it races the workers and corrupts the prefill row states
        # the EAGLE/built-in drafter seeds from (whitespace-attractor collapse).
        with torch.cuda.stream(_compute_stream(self.master_ctx["device"])):
            out = _worker_forward_row_states(self.master_ctx, row, input_ids)
            torch.cuda.current_stream().synchronize()
        for device, w in sorted(self.workers.items()):
            w.recv()
        return out

    @_fanout_drain
    def mtp_set_seq_lens(self, seq_lens):
        """Distributed per-row rewind: replace every rank's seq_lens list at once."""
        seq_lens = list(seq_lens)
        for device, w in sorted(self.workers.items()):
            w.send("set-seqlens", (seq_lens,))
        # Master rank's own GDN shard rewinds HERE, overlapping the workers' restore
        # + pipe acks (it was after recv, putting the master's 48-module restore on
        # the critical path). Independent of the workers' shards -- safe to overlap.
        if hasattr(self.cache, "gdn_staging") and getattr(self.cache, "gdn_staging", False):
            self.model.gdn_rewind_to_rows(self.cache, seq_lens)
        for device, w in sorted(self.workers.items()):
            w.recv()
        self.cache.seq_lens[:] = seq_lens

    @_fanout_drain
    def mtp_set_seq_len_row(self, row, n):
        for device, w in sorted(self.workers.items()):
            w.send("set-seqlen-row", (row, n))
        for device, w in sorted(self.workers.items()):
            w.recv()
        self.cache.seq_lens[row] = n
        d = getattr(self, "mtp_drafter", None)
        if d is not None and getattr(d, "is_builtin", False) and hasattr(d, "trim_row"):
            d.trim_row(row, n)

    @_fanout_drain
    def mtp_gdn_trim(self, n):
        """Job-end hybrid trim (scalar): rewind the GDN recurrent state to the
        emitted frontier using the last verify window, on every rank. The caller
        bounds-checks n against the preserved window first."""
        for device, w in sorted(self.workers.items()):
            w.send("gdn-trim", (n,))
        for device, w in sorted(self.workers.items()):
            w.recv()
        c = self.cache
        if getattr(c, "gdn_stage", None) and c.gdn_stage_len > 0:
            c.gdn_staging = True
            self.model.gdn_rewind_to(c, n)
        c.current_seq_len = n
        d = getattr(self, "mtp_drafter", None)
        if d is not None and getattr(d, "is_builtin", False):
            d.trim(n)

    @_fanout_drain
    def mtp_gdn_trim_row(self, row, n):
        """Job-end hybrid trim (batch): one row; other rows rewind to their own
        current positions (no-op replays / skipped by the row-rewind bounds)."""
        for device, w in sorted(self.workers.items()):
            w.send("gdn-trim-row", (row, n))
        for device, w in sorted(self.workers.items()):
            w.recv()
        c = self.cache
        if getattr(c, "gdn_stage", None) and c.gdn_stage_len > 0:
            seq_lens = list(c.seq_lens)
            seq_lens[row] = n
            c.gdn_staging = True
            self.model.gdn_rewind_to_rows(c, seq_lens)
        c.seq_lens[row] = n
        d = getattr(self, "mtp_drafter", None)
        if d is not None and getattr(d, "is_builtin", False) and hasattr(d, "trim_row"):
            d.trim_row(row, n)

    @_fanout_drain
    def mtp_reset_row(self, row):
        """Full reset of one slot (new lineage): position + ring origin + shadow row.
        Other slots are untouched; a stale disconnect abort must not leak across jobs."""
        for device, w in sorted(self.workers.items()):
            w.send("reset-row", (row,))
            w.recv()
        self.cache.seq_lens[row] = 0
        self.cache.window_begs[row] = 0
        if getattr(self.cache, "gdn_conv_states", None):
            _reset_gdn_row(self.cache, row)
        if getattr(self.cache, "paged", False):
            self.cache.reset_slot(row)   # unbind lineage, free pages
        self._reset_mtp_kv_row(row)
        self.abort_flag.clear()
        self.set_row_lora(row, 0)  # new lineage starts at base identity (§13)

    @_fanout_drain
    def pool_set_identity(self, row, salt, lora_id, ids_cpu=None):
        """Unified pool: set slot ``row``'s tenant identity (salt/lora) + lineage ids
        on EVERY rank before admission, so the paged bind tags pages with the real
        identity (cross-tenant isolation). ids_cpu is a 1-D CPU tensor or None."""
        if not getattr(self.cache, "paged", False):
            return
        ids = None if ids_cpu is None else [int(x) for x in ids_cpu.view(-1).tolist()]
        for device, w in sorted(self.workers.items()):
            w.send("pool-identity", (row, salt, lora_id, ids))
            w.recv()
        self.cache.set_slot_identity(row, salt, lora_id, ids)

    @_fanout_drain
    def clone_row(self, src, dst, p):
        """Shared-prefix prompt cache: copy slot ``src``'s committed K/V state at
        position ``p`` into slot ``dst`` on EVERY rank (full layers [0, p), SWA ring
        prefix at src's window origin), then clone the drafter's joined shadow row.
        A physical copy -- slots never share live K/V afterwards, so the isolation
        invariant holds. The caller (slot scheduler) runs between rounds, so src's
        [0, p) prefix is committed and stable.

        The shadow lags the cache by the last round's accepted drafts (gather runs
        at the pre-verify frontier): clone only up to src's gather frontier and let
        the next gather_kv_mtp_batch pull the small delta through the normal
        incremental protocol -- no full-length re-pull across the pipes."""
        mc = self.cache
        assert 0 < p <= mc.seq_lens[src], f"clone_row: bad position {p}"
        wb = mc.window_begs[src]
        assert p >= wb, f"clone_row: prefix {p} below src ring origin {wb}"
        for device, w in sorted(self.workers.items()):
            w.send("clone-row", (src, dst, p))
        _i8m = getattr(mc, "kv_i8", {})
        _is_swa_m = getattr(mc, "is_swa_layer", None)
        with torch.inference_mode():
            for l in range(len(mc.key_states)):
                if l in _i8m:
                    continue
                kc, vc = mc.key_states[l], mc.value_states[l]
                if kc is None:
                    continue
                if kc.shape[1] == getattr(mc, "kv_state_size", 0):
                    n = p - wb
                    kc[dst, :n].copy_(kc[src, :n])
                    vc[dst, :n].copy_(vc[src, :n])
                else:
                    kc[dst, :p].copy_(kc[src, :p])
                    vc[dst, :p].copy_(vc[src, :p])
            # Quantized primary: copy each side at its own precision (a fp16 side
            # has no scale tensor). SWA rings copy the ring-relative prefix.
            for l, pair in _i8m.items():
                rows = (p - wb) if (_is_swa_m is not None and _is_swa_m[l]) else p
                for t in pair:
                    if t is not None:
                        t[dst, :rows].copy_(t[src, :rows])
        mc.seq_lens[dst] = p
        mc.window_begs[dst] = wb
        # LoRA identity travels with the cloned lineage (§13).
        self.set_row_lora(dst, self.row_lora(src))
        if getattr(mc, "gdn_conv_states", None):
            snap = getattr(self, "_gdn_backup_rows", {}).get(src)
            assert snap is not None and snap[0] == p, \
                "hybrid clone: no GDN prompt-boundary snapshot at clone position"
            _restore_gdn_snapshot(mc, dst, snap[1])
        # Built-in MTP: the drafter's own KV is lineage state too -- clone the
        # source row's committed prefix (truncated to p) into the destination.
        d = getattr(self, "mtp_drafter", None)
        if d is not None and getattr(d, "is_builtin", False):
            d.import_row(dst, d.export_row(src), p)
        st = self._mtp_kv
        if st is not None and "fls" in st:
            # Re-zero dst's shadow first (its tail may hold a stale lineage; the
            # zero-init contract keeps unwritten rows finite), then copy the source's
            # valid prefix up to its gather frontier.
            self._reset_mtp_kv_row(dst)
            f = min(p, st["fls"][src])
            swb = st["wbs"][src]
            n = max(0, min(f - swb, st["ks"].shape[1]))
            with torch.inference_mode():
                if not st.get("i8p"):
                    st["kf"][dst, :f].copy_(st["kf"][src, :f])
                    st["vf"][dst, :f].copy_(st["vf"][src, :f])
                if "kf8" in st:
                    st["kf8"][dst, :f].copy_(st["kf8"][src, :f])
                    st["vf8"][dst, :f].copy_(st["vf8"][src, :f])
                    st["kfs"][dst, :f].copy_(st["kfs"][src, :f])
                    st["vfs"][dst, :f].copy_(st["vfs"][src, :f])
                if n > 0:
                    st["ks"][dst, :n].copy_(st["ks"][src, :n])
                    st["vs"][dst, :n].copy_(st["vs"][src, :n])
            st["fls"][dst] = f
            st["sls"][dst] = f
            st["wbs"][dst] = swb
        for device, w in sorted(self.workers.items()):
            w.recv()

    @_fanout_drain
    def truncate_row(self, row, p):
        """Partial prefix reuse: rewind slot ``row`` to position ``p`` on every rank,
        keeping its K/V (full layers ignore rows >= p via seq_len; the SWA ring's valid
        fill shrinks to p - window_beg). The drafter shadow's gather frontiers truncate
        the same way -- its gathered prefix [0, min(fls, p)) stays valid, so the next
        gather pulls only the suffix delta. No copies, no ring shift; p must sit inside
        the live ring (>= window_beg)."""
        mc = self.cache
        assert mc.window_begs[row] <= p <= mc.seq_lens[row], \
            f"truncate_row: bad position {p}"
        for device, w in sorted(self.workers.items()):
            w.send("truncate-row", (row, p))
        mc.seq_lens[row] = p
        st = self._mtp_kv
        if st is not None and "fls" in st:
            st["fls"][row] = min(st["fls"][row], p)
            st["sls"][row] = min(st["sls"][row], p)
        for device, w in sorted(self.workers.items()):
            w.recv()

    @_fanout_drain
    def truncate_cache(self, p):
        """Scalar (batch-1) partial prefix reuse: rewind to ``p`` on every rank,
        keeping the K/V. The scalar current_seq_len / window_beg fields are the
        batch-1 path's authoritative bookkeeping (the per-row lists are not
        maintained by the scalar forwards), so this moves those -- not the rows.
        p must sit inside the live ring (>= window_beg); the ring is untouched
        (its valid fill shrinks to p - window_beg). The scalar shadow frontiers
        truncate so the next gather pulls only the suffix delta."""
        mc = self.cache
        assert mc.window_beg <= p <= mc.current_seq_len, \
            f"truncate_cache: bad position {p}"
        for device, w in sorted(self.workers.items()):
            w.send("set-seqlen", (p,))
            w.recv()
        mc.current_seq_len = p
        st = self._mtp_kv
        if st is not None and "fls" not in st:
            st["fl"] = min(st["fl"], p)
            st["sl"] = min(st["sl"], p)

    @_fanout_drain
    def snapshot_prompt_ring_row(self, row):
        """Per-slot prompt-boundary ring snapshot (pinned CPU on every rank)."""
        seq = self.cache.seq_lens[row]
        for device, w in sorted(self.workers.items()):
            w.send("ring-snapshot-row", (row,))
        backups = getattr(self, "_ring_backup_rows", None)
        if backups is None:
            backups = self._ring_backup_rows = {}
            self._ring_backup_rows_wb = {}
            self._ring_backup_rows_seq = {}
        backups[row] = _clone_swa_ring(self.row_view(row))
        self._ring_backup_rows_wb[row] = self.cache.window_begs[row]
        if getattr(self.cache, "gdn_conv_states", None):
            if getattr(self, "_gdn_backup_rows", None) is None:
                self._gdn_backup_rows = {}
            self._gdn_backup_rows[row] = (seq, _clone_gdn_snapshot(self.cache, row))
        for device, w in sorted(self.workers.items()):
            w.recv()
        self._ring_backup_rows_seq[row] = seq

    @_fanout_drain
    def restore_prompt_ring_row(self, row, seq):
        """Restore slot ``row`` to its snapshot position (exact ring copy-back).
        Returns False if no snapshot exists for exactly this position."""
        # Hybrid: see restore_prompt_ring -- recurrent state is not snapshotted.
        if hasattr(self.cache, "gdn_conv_states"):
            return False
        backups = getattr(self, "_ring_backup_rows", None)
        if backups is None or row not in backups or self._ring_backup_rows_seq[row] != seq:
            return False
        for device, w in sorted(self.workers.items()):
            w.send("ring-restore-row", (row, seq))
        _restore_swa_ring(self.row_view(row), backups[row], seq,
                          self._ring_backup_rows_wb[row])
        for device, w in sorted(self.workers.items()):
            w.recv()
        self._reset_mtp_kv_row(row)
        return True

    def ring_snapshot_meta(self, row=None):
        """(seq, window_beg) of the prompt-boundary ring snapshot for a row
        (row=None = the scalar row-0 backup), or None when no snapshot exists.
        Lets the prompt-cache decision test whether restoring the snapshot would
        cover a prefix point BELOW the live ring origin (a regenerate/edit whose
        divergence generation shifted the live SWA ring past) without performing
        the restore. The full-attn K/V prefix stays live regardless; only the SWA
        ring needs the rewind."""
        if row is None:
            if self._ring_backup_local is None:
                return None
            return (self._ring_backup_seq, self._ring_backup_wb)
        backups = getattr(self, "_ring_backup_rows", None)
        if backups is None or row not in backups:
            return None
        return (self._ring_backup_rows_seq[row], self._ring_backup_rows_wb[row])

    @_fanout_drain
    def restore_prompt_gdn_row(self, row, seq):
        """Hybrid prompt-boundary restore: copy the row's GDN prompt-boundary
        snapshot back into the live recurrent state on every rank and rewind the
        position bookkeeping to seq (full-attn K/V above seq is ignored via
        seq_lens; the drafter's own KV trims to seq). Returns False when no
        snapshot exists for exactly this position. The analogue of
        restore_prompt_ring_row for recurrent backbones."""
        backups = getattr(self, "_gdn_backup_rows", None)
        if backups is None or row not in backups or backups[row][0] != seq:
            return False
        for device, w in sorted(self.workers.items()):
            w.send("gdn-restore-row", (row, seq))
        _restore_gdn_snapshot(self.cache, row, backups[row][1])
        self.cache.seq_lens[row] = seq
        if self.cache.batch_size == 1:
            self.cache.current_seq_len = seq
        d = getattr(self, "mtp_drafter", None)
        if d is not None and getattr(d, "is_builtin", False) and hasattr(d, "trim_row"):
            d.trim_row(row, seq)
        for device, w in sorted(self.workers.items()):
            w.recv()
        return True

    # ------------------------------------------------------------------ prompt-cache RAM offload

    @_fanout_drain
    def offload_row(self, row, pos = None, wb = None, entry_id = None,
                    prompt_boundary = None):
        """Offload ONE idle row's committed K/V state to host RAM (opt-in prompt
        cache tiering). Returns a bundle dict the scheduler stores; the KV slices
        stay rank-local (workers keep theirs in ctx["cold_bundles"], the master's
        flat copy is in the bundle), so nothing large crosses the pipe. The MTP
        drafter's joined shadow row and the prompt-boundary ring snapshot travel
        with the lineage. Returns None when host allocation fails anywhere (the
        caller skips the offload; any partial worker storage is cleaned up).

        pos/wb default to the row's batch bookkeeping; the scalar batch-1 path
        passes cache.current_seq_len / window_beg explicitly (it owns those).
        NEVER allocates device memory -- VRAM cannot OOM from this path."""
        mc = self.cache
        if pos is None:
            pos = mc.seq_lens[row]
        if wb is None:
            wb = mc.window_begs[row]
        assert 0 < pos <= mc.max_seq_len and 0 <= wb <= pos, \
            f"offload_row: bad position {pos} / window origin {wb}"
        if entry_id is None:
            entry_id = uuid.uuid4().hex
        # Phase instrumentation: a stall in this call wedges the whole scheduler
        # thread (2026-12-05 11:19 freeze: eviction logged, "lineage -> RAM" never
        # did). EXL2_OFFLOAD_DEBUG=1 prints every phase boundary so a hang shows
        # the last phase reached; without it, phases >5 s still warn on completion.
        import time
        _dbg = os.environ.get("EXL2_OFFLOAD_DEBUG", "0") == "1"
        _t0 = time.perf_counter()

        def _phase(name):
            _dt = time.perf_counter() - _t0
            if _dbg:
                print(f"[offload-dbg] row {row} pos {pos}: {name} (+{_dt:.2f}s)",
                      flush=True)
            elif _dt > 5.0:
                print(f"[offload-slow] row {row} pos {pos}: {name} took {_dt:.2f}s",
                      flush=True)

        for device, w in sorted(self.workers.items()):
            w.send("offload-row", (row, pos, wb, entry_id))
        _phase("sent to workers")
        try:
            flat, meta = _pack_row_offload(self.master_ctx, row, pos, wb)
            # Pageable, not a pinned clone: eviction must return RAM to the OS
            # (see the worker offload-row handler).
            master_flat = torch.empty(flat.shape, dtype = flat.dtype)
            master_flat.copy_(flat)
            del flat
        except Exception as _e:
            if _dbg:
                print(f"[offload-dbg] row {row} MASTER PACK FAILED: "
                      f"{type(_e).__name__}: {_e}\n{traceback.format_exc()}",
                      flush=True)
            master_flat = None
        _phase("master packed")
        metas = {}
        nbytes = 0
        snap_bytes = 0
        failed = master_flat is None
        for device, w in sorted(self.workers.items()):
            r = w.recv()
            if r is None:
                failed = True
                continue
            wmeta, wn, wsn = r
            metas[device] = wmeta
            nbytes += wn
            snap_bytes += wsn
        _phase("workers replied")
        if failed:
            self.drop_offload_bundle({"entry_id": entry_id})
            return None
        nbytes += master_flat.numel() * master_flat.element_size()

        # Master's own ring snapshot (kept on the pg object, not master_ctx).
        local_snap = None
        local_snap_bytes = 0
        backups = getattr(self, "_ring_backup_rows", None)
        if backups is not None and row in backups:
            backup = backups.pop(row)
            local_snap = (backup, self._ring_backup_rows_wb.pop(row),
                          self._ring_backup_rows_seq.pop(row))
        elif self.max_batch == 1 and self._ring_backup_local is not None:
            local_snap = (self._ring_backup_local, self._ring_backup_wb,
                          self._ring_backup_seq)
            self._ring_backup_local = None
            self._ring_backup_seq = -1
        if local_snap is not None:
            local_snap_bytes = sum(
                k.numel() * k.element_size() + v.numel() * v.element_size()
                for k, v in local_snap[0].values())
        # Hybrid GDN prompt-boundary snapshot travels with the lineage too.
        local_gdn = None
        local_gdn_bytes = 0
        gbackups = getattr(self, "_gdn_backup_rows", None)
        if gbackups is not None and row in gbackups:
            local_gdn = gbackups.pop(row)
            local_gdn_bytes = sum(
                c.numel() * c.element_size() + s.numel() * s.element_size()
                for c, s in local_gdn[1].values())

        shadow = self._save_shadow_row(row)
        shadow_bytes = 0
        if shadow is not None:
            shadow_bytes = sum(t.numel() * t.element_size()
                               for t in shadow.values() if torch.is_tensor(t))
        _phase("shadow saved")
        # Built-in MTP: the drafter's own KV row travels with the lineage (master-
        # local, like the ring snapshot -- the drafter runs on the master alone).
        builtin = None
        builtin_bytes = 0
        d = getattr(self, "mtp_drafter", None)
        if d is not None and getattr(d, "is_builtin", False):
            # prompt_boundary: EAGLE carries the boundary frontier hiddens so a
            # cold restore + boundary rewind can seed its append prefill.
            builtin = d.export_row(row, prompt_boundary)
            if builtin is not None:
                builtin_bytes = sum(t.numel() * t.element_size()
                                    for t in builtin.values() if torch.is_tensor(t))
        # DFlash: the drafter's aux-fed draft context row travels with the lineage
        # (master-local, like the built-in row). Packing it lets a cold restore
        # resume drafting WITHOUT a full re-prefill to rebuild the aux context.
        dflash = None
        dflash_bytes = 0
        if d is not None and getattr(d, "is_dflash", False):
            dflash = d.export_row(row)
            if dflash is not None:
                dflash_bytes = sum(t.numel() * t.element_size()
                                   for t in dflash.values() if torch.is_tensor(t))
                dflash_bytes += sum(t.numel() * t.element_size()
                                    for lst in (dflash.get("k", []), dflash.get("v", []),
                                                dflash.get("ks", []), dflash.get("vs", []))
                                    for t in lst)
        return {
            "entry_id": entry_id,
            "ranks": metas,
            "master_flat": master_flat,
            "master_meta": meta,
            "pos": pos,
            "wb": wb,
            "lora_id": self.row_lora(row),
            "local_snap": local_snap,
            "local_gdn": local_gdn,
            "shadow": shadow,
            "builtin": builtin,
            "dflash": dflash,
            "bytes": nbytes + snap_bytes + local_snap_bytes + local_gdn_bytes
                     + shadow_bytes + builtin_bytes + dflash_bytes,
        }

    @_fanout_drain
    def restore_row(self, row, bundle, p = None, attach_snapshot = False):
        """Restore an offloaded lineage into ONE idle row at position p (default:
        the bundle's full committed position). p must sit inside the bundle's ring
        (>= bundle wb). Every rank H2Ds its own stored slice; the master restores
        its slice + the MTP shadow row; attach_snapshot=True also moves the
        prompt-boundary ring snapshot back to the row (full-lineage adoption --
        partial prefixes keep it in cold storage). Copies target preallocated
        buffers only: no device allocation, no graph interaction (runs between
        rounds, like clone_row). Raises on worker failure -- the caller drops the
        bundle and falls back to a full re-prefill."""
        if p is None:
            p = bundle["pos"]
        wb = bundle["wb"]
        assert wb <= p <= bundle["pos"], \
            f"restore_row: bad position {p} (wb {wb}, pos {bundle['pos']})"
        eid = bundle["entry_id"]
        for device, w in sorted(self.workers.items()):
            w.send("restore-row", (row, eid, p, wb, attach_snapshot))
        _restore_row_offload(self.cache, row, bundle["master_flat"],
                             bundle["master_meta"], p, wb, entry_id=eid)
        # Cold-restore adopts the offloaded lineage's adapter identity (§13).
        self.set_row_lora(row, bundle.get("lora_id", 0))
        if attach_snapshot and bundle.get("local_snap") is not None:
            backup, swb, sseq = bundle["local_snap"]
            if self.max_batch > 1:
                self._ring_backup_rows[row] = backup
                self._ring_backup_rows_wb[row] = swb
                if sseq is not None:
                    self._ring_backup_rows_seq[row] = sseq
            else:
                self._ring_backup_local = backup
                self._ring_backup_wb = swb
                self._ring_backup_seq = sseq if sseq is not None else -1
            bundle["local_snap"] = None   # ownership moved to the row
        if attach_snapshot and bundle.get("local_gdn") is not None:
            if getattr(self, "_gdn_backup_rows", None) is None:
                self._gdn_backup_rows = {}
            self._gdn_backup_rows[row] = bundle["local_gdn"]
            bundle["local_gdn"] = None
        self._restore_shadow_row(row, bundle.get("shadow"), p)
        d = getattr(self, "mtp_drafter", None)
        if d is not None and getattr(d, "is_builtin", False):
            d.import_row(row, bundle.get("builtin"), p)
        if d is not None and getattr(d, "is_dflash", False):
            d.import_row(row, bundle.get("dflash"), p)
        for device, w in sorted(self.workers.items()):
            w.recv()
        return True

    @_fanout_drain
    def drop_offload_bundle(self, bundle):
        """Free an offloaded lineage: worker-local KV storage + detached ring
        snapshots on every rank, then the parent's own tensors (GC). Idempotent;
        safe on partially-created bundles (offload failure cleanup)."""
        eid = bundle.get("entry_id")
        if eid is not None:
            for device, w in sorted(self.workers.items()):
                try:
                    w.send("drop-cold-bundle", (eid,))
                except Exception:
                    pass
            for device, w in sorted(self.workers.items()):
                try:
                    w.recv()
                except Exception:
                    pass
        bundle["master_flat"] = None
        bundle["local_snap"] = None
        bundle["local_gdn"] = None
        bundle["shadow"] = None
        bundle["builtin"] = None
        bundle["dflash"] = None

    # ------------------------------------------------------------------ disk tier

    @_fanout_drain
    def disk_save_bundle(self, bundle, directory):
        """Persist an offloaded lineage to the DISK prompt-cache tier: every rank
        writes its OWN shard file in parallel (the KV never crosses the pipe), the
        master writes its slice + snapshots + MTP shadow. The caller frees the host
        copies (drop_offload_bundle) after a successful save. Returns True on
        success; on ANY failure partial files are removed and False returned (the
        caller drops the bundle -- failure-soft, never a failed job)."""
        eid = bundle["entry_id"]
        mpath = os.path.join(directory, f"{eid}.m.pt")
        for dev, w in sorted(self.workers.items()):
            w.send("disk-save-cold-bundle",
                   (eid, os.path.join(directory, f"{eid}.r{dev}.pt")))
        ok = True
        try:
            payload = {
                "master_flat": bundle["master_flat"],
                "master_meta": bundle["master_meta"],
                "local_snap": bundle.get("local_snap"),
                "local_gdn": bundle.get("local_gdn"),
                "shadow": bundle.get("shadow"),
                "builtin": bundle.get("builtin"),
                "dflash": bundle.get("dflash"),
                "pos": bundle["pos"], "wb": bundle["wb"],
                "lora_id": bundle.get("lora_id", 0),
            }
            tmp = mpath + ".tmp"
            torch.save(payload, tmp)
            os.replace(tmp, mpath)
        except Exception:
            ok = False
            try:
                os.remove(mpath + ".tmp")
            except Exception:
                pass
        for dev, w in sorted(self.workers.items()):
            if w.recv() is None:
                ok = False
        if not ok:
            self.disk_delete_files(eid, directory)
        return ok

    @_fanout_drain
    def disk_load_bundle(self, eid, directory, rec):
        """Materialize a DISK-tier lineage back into host RAM: every rank reads its
        shard file in parallel, the master reads its own; returns a bundle dict
        ready for restore_row, or None on any failure (the caller drops the entry
        and degrades to a full re-prefill). rec carries the index metadata."""
        mpath = os.path.join(directory, f"{eid}.m.pt")
        for dev, w in sorted(self.workers.items()):
            w.send("disk-load-cold-bundle",
                   (eid, os.path.join(directory, f"{eid}.r{dev}.pt")))
        bundle = None
        try:
            p = torch.load(mpath, map_location = "cpu", weights_only = True)
            bundle = {
                "entry_id": eid, "ranks": {},
                "master_flat": p["master_flat"], "master_meta": p["master_meta"],
                "pos": p["pos"], "wb": p["wb"], "lora_id": p.get("lora_id", 0),
                "local_snap": p.get("local_snap"), "local_gdn": p.get("local_gdn"),
                "shadow": p.get("shadow"), "builtin": p.get("builtin"),
                "dflash": p.get("dflash"),
                "bytes": rec["bytes"],
            }
        except Exception:
            bundle = None
        ok = bundle is not None
        for dev, w in sorted(self.workers.items()):
            if w.recv() is None:
                ok = False
        if not ok:
            if bundle is not None:
                self.drop_offload_bundle(bundle)
            return None
        return bundle

    def disk_delete_files(self, eid, directory):
        """Remove every file of one disk-tier lineage (idempotent, best-effort)."""
        import glob as _glob
        for p in _glob.glob(os.path.join(directory, f"{eid}.*")):
            try:
                os.remove(p)
            except Exception:
                pass

    def _save_shadow_row(self, row):
        """D2H the MTP drafter's joined shadow prefix for one row (the gathered
        K/V of its two source layers) + the gather frontiers. Restoring these lets
        the next gather pull only the small post-restore delta instead of a full
        context re-pull through the pipes. None when there is no shadow (DFlash)."""
        st = self._mtp_kv
        if st is None:
            return None
        ring = self.cache.kv_state_size
        batched = "fls" in st
        if batched:
            fl, sl, wb = st["fls"][row], st["sls"][row], st["wbs"][row]
            n = max(0, min(sl - wb, ring))
            out = {
                "ks": st["ks"][row, :n].detach().cpu(),
                "vs": st["vs"][row, :n].detach().cpu(),
            }
            if st.get("i8p"):
                out.update(kf8 = st["kf8"][row, :fl].detach().cpu(),
                           vf8 = st["vf8"][row, :fl].detach().cpu(),
                           kfs = st["kfs"][row, :fl].detach().cpu(),
                           vfs = st["vfs"][row, :fl].detach().cpu())
            else:
                out.update(kf = st["kf"][row, :fl].detach().cpu(),
                           vf = st["vf"][row, :fl].detach().cpu())
        else:
            fl, sl, wb = st["fl"], st["sl"], st["wb"]
            n = max(0, min(sl - wb, ring))
            out = {
                "ks": st["ks"][:n].detach().cpu(),
                "vs": st["vs"][:n].detach().cpu(),
            }
            if st.get("i8p"):
                out.update(kf8 = st["kf8"][0, :fl].detach().cpu(),
                           vf8 = st["vf8"][0, :fl].detach().cpu(),
                           kfs = st["kfs"][0, :fl].detach().cpu(),
                           vfs = st["vfs"][0, :fl].detach().cpu())
            else:
                out.update(kf = st["kf"][:fl].detach().cpu(),
                           vf = st["vf"][:fl].detach().cpu())
        out.update(fl = fl, sl = sl, wb = wb, batched = batched, i8p = bool(st.get("i8p")))
        return out

    def _restore_shadow_row(self, row, shadow, p):
        """H2D a saved shadow prefix back, truncated to position p (the clone_row
        frontier contract: gather frontiers land at min(p, fl), the next gather
        pulls the delta). Re-zeros the row first -- the zero-init contract keeps
        unwritten tail rows finite for the drafter's full-depth attention reads."""
        st = self._mtp_kv
        if st is None or shadow is None:
            return
        ring = self.cache.kv_state_size
        f = min(p, shadow["fl"])
        n = max(0, min(f - shadow["wb"], ring))
        if shadow["batched"]:
            self._reset_mtp_kv_row(row)
        else:
            self._reset_mtp_kv()
        with torch.inference_mode():
            if n > 0:
                if shadow["batched"]:
                    st["ks"][row, :n].copy_(shadow["ks"][:n])
                    st["vs"][row, :n].copy_(shadow["vs"][:n])
                else:
                    st["ks"][:n].copy_(shadow["ks"][:n])
                    st["vs"][:n].copy_(shadow["vs"][:n])
        if f > 0:
            if "kf8" in shadow:
                with torch.inference_mode():
                    if shadow["batched"]:
                        st["kf8"][row, :f].copy_(shadow["kf8"][:f])
                        st["vf8"][row, :f].copy_(shadow["vf8"][:f])
                        st["kfs"][row, :f].copy_(shadow["kfs"][:f])
                        st["vfs"][row, :f].copy_(shadow["vfs"][:f])
                    else:
                        st["kf8"][0, :f].copy_(shadow["kf8"][:f])
                        st["vf8"][0, :f].copy_(shadow["vf8"][:f])
                        st["kfs"][0, :f].copy_(shadow["kfs"][:f])
                        st["vfs"][0, :f].copy_(shadow["vfs"][:f])
            elif st.get("i8p"):
                self._stage_full_delta(row if shadow["batched"] else None, 0,
                                       shadow["kf"][:f], shadow["vf"][:f])
            else:
                with torch.inference_mode():
                    if shadow["batched"]:
                        st["kf"][row, :f].copy_(shadow["kf"][:f])
                        st["vf"][row, :f].copy_(shadow["vf"][:f])
                    else:
                        st["kf"][:f].copy_(shadow["kf"][:f])
                        st["vf"][:f].copy_(shadow["vf"][:f])
        if shadow["batched"]:
            st["fls"][row] = f
            st["sls"][row] = f
            st["wbs"][row] = shadow["wb"]
        else:
            st["fl"] = f
            st["sl"] = f
            st["wb"] = shadow["wb"]

    def workers_alive(self):
        """False once any worker process has died (OOM-kill, native crash) or its
        pipe hit EOF. A dead group cannot be revived by a new scheduler -- the
        owner must rebuild it (full model reload)."""
        if self._group_failed:
            return False
        return all(not w.dead and w.proc.is_alive()
                   for w in self.workers.values())

    def close(self):
        # Stop any in-flight prefill at its next chunk boundary so workers reach the
        # quit command promptly instead of finishing a multi-minute job first.
        try:
            self.abort_flag.set()
        except Exception:
            pass
        # Broadcast quit to ALL workers BEFORE joining any. The old sequential
        # quit/join left worker 1 blocked in NCCL teardown waiting for peers that
        # had not been told to quit yet -- every shutdown paid the full timeout
        # escalation per worker, and a stuck teardown froze the whole exit.
        for w in self.workers.values():
            try:
                w.conn.send("quit")
            except Exception:
                pass
        # Coordinated NCCL teardown WITH the workers (each barriers + destroys on
        # quit, then os._exits). Destroying while every rank is still alive avoids
        # the ProcessGroupNCCL watchdog SIGABRT (EXIT 134) that destroying AFTER
        # the workers exited used to trigger at harness teardown. BUG 92: run on a
        # daemon thread with a bounded join so a crashed peer that never reaches
        # the barrier can't hang close(); join_and_escalate below reaps any stuck
        # worker, and CUDA context teardown at process exit releases the VRAM.
        def _destroy():
            try:
                if dist.is_initialized():
                    dist.barrier()
                    dist.destroy_process_group()
            except Exception:
                pass
        t = threading.Thread(target = _destroy, daemon = True)
        t.start()
        t.join(timeout = 8)
        for w in self.workers.values():
            w.join_and_escalate()
        self.workers = {}

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *a):
        self.close()


def _find_free_port():
    import socket
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port
