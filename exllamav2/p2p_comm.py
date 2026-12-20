"""
Low-latency PCIe P2P collectives for the MP decode path (EXL2_TP_P2P, default on).

NCCL small-message latency (~70 us/op over PXB, no NVLink) dominates base decode:
~240 collectives/token after decode-repl. This module replaces the SMALL ones
(<= 1 MB: decode allgathers, post-norm stat all-reduces, embedding all-reduce)
with one-sided P2P writes into IPC-shared peer arenas + system-scope flag spins
(~10-20 us). Large prefill collectives stay on NCCL (bandwidth-bound, NCCL wins).

NOT a hard requirement: every step is probed and agreed across ranks; any failure
(no P2P capability, IPC blocked, probe mismatch) disables the path and everything
falls back to NCCL. EXL2_TP_P2P=0 forces NCCL. Single-node only by construction
(cudaDeviceCanAccessPeer fails across hosts).

Graph safety: all protocol state (peer pointers, flags, round counter) lives in
the fixed arena; the round counter is device-incremented, so capture/replay needs
no host state. Per-call tensor pointers are graph-pool-stable, exactly like the
captured NCCL ops they replace. All ranks execute the same collective sequence in
lockstep on one stream (the TP forward contract).
"""

import os
import torch


class P2PComm:
    SLOT_BYTES = 1 << 20
    # Allreduce scratch slot: the AR tensors are decode_repl row-parallel partials
    # (rows <= max_batch, hidden) in fp16 -- ~43 KB at B=4/H=5376, far below the 1 MB
    # allgather slot. Right-sizing the AR slot lets the per-(epoch,key) AR region budget
    # cover MANY more call sites at the SAME arena VRAM. DOWN_RS adds a second AR key
    # ("__down_rs__") per decode epoch alongside "o_proj"; with the old 1 MB slot and
    # _ar_nkeys=8 the budget exhausted at the B=4 decode capture (5 epochs x 2 keys = 10
    # > 8), silently falling back to NCCL MID-GRAPH -> NCCL/P2P rendezvous deadlock (all
    # GPUs pinned 100% during load). 256 KB slot x 32 keys = the same 64 MB as 1 MB x 8.
    AR_SLOT_BYTES = 1 << 18
    # 32 double-buffered slots (32 MB arena). The model uses ~14; headroom avoids
    # silent slot-exhaustion fallback (which would drop a collective to NCCL mid-graph).
    # 64 slots: eager (~12) + each captured graph gets its OWN permanent slot region
    # (~12/graph x decode/verify/bonus + shape variants). Per-graph isolation is what
    # makes in-graph P2P safe -- shared keys across persistent graphs otherwise bake
    # overlapping slots and clobber each other on replay (the gibberish bug).
    NSLOTS = 64

    def __init__(self, rank: int, world: int, n_slots: int = 64):
        self.rank = rank
        self.world = world
        # Multi-batch captures more persistent graphs (decode/verify per batch size),
        # each owning a permanent slot region; the caller raises this above the default
        # 64 when max_batch > 1 so later graphs don't exhaust the arena and silently
        # fall back to NCCL collectives mid-capture.
        self.NSLOTS = int(n_slots)
        self.enabled = False
        self.arena = None
        self.peer_ptrs = None
        self._slots: dict = {}
        self._alt: dict = {}
        self._next_slot = 0
        # Slot epoch: 0 = eager; each graph capture bumps to a fresh permanent region.
        self._epoch = 0
        # Persistent epoch allocator: end_graph() resets the LIVE epoch to 0 (eager),
        # so a fresh shape must draw a NEW unique epoch from this monotonic counter --
        # otherwise every graph would reuse epoch 1 and share one protocol block /
        # slot region (defeating the per-graph isolation the rendezvous relies on).
        self._epoch_next = 0

        if os.environ.get("EXL2_TP_P2P", "1") == "0":
            return
        if world < 2:
            return
        import torch.distributed as dist
        from exllamav2.ext import ext_c
        if not (dist.is_available() and dist.is_initialized()):
            return

        def _agree(ok: bool, why: str) -> bool:
            # Group-wide MIN agreement over NCCL: either EVERY rank enables P2P or
            # NONE does. Asymmetric enablement would deadlock the flag protocol.
            t = torch.tensor([1 if ok else 0], dtype = torch.int32, device = rank)
            dist.all_reduce(t, op = dist.ReduceOp.MIN)
            if t.item() != 1:
                if not ok:
                    print(f"[p2p] rank {rank}: {why}, NCCL fallback", flush = True)
                return False
            return True

        # 1) Capability check + agreement BEFORE any P2P kernel runs.
        try:
            local_ok = ext_c.p2p_enable_peer_access(rank, world)
        except Exception as e:
            local_ok = False
            print(f"[p2p] rank {rank}: peer access check failed ({e})", flush = True)
        if not _agree(local_ok, "peer access unavailable"):
            return

        # 2) Arena + IPC handle exchange. Handles are HEX strings: the TCPStore
        # utf-8-decodes values, so raw binary handles raise UnicodeDecodeError.
        setup_ok = True
        try:
            self.ar_off = self.NSLOTS * self.SLOT_BYTES
            # Per-key double-buffered AR scratch (2 regions x world x SLOT_BYTES per key),
            # mirroring the allgather _slot contract: each AR call site (key) owns a pair
            # of regions and alternates between them, so a peer's round-r+1 contribution
            # cannot clobber a still-unread round-r region of the SAME key -> the per-op
            # ack spin can be deferred inside graphs (graph-start barrier covers the
            # cross-replay hazard). A GLOBAL counter would alias distinct keys onto the
            # same region across capture warmup vs capture (the ROW_REPL parity bug).
            self.ar_region_bytes = world * self.AR_SLOT_BYTES
            self._ar_nkeys = 32
            # Per-epoch protocol blocks: each graph epoch (and eager epoch 0) owns its
            # OWN counter + flags + acks. A capture retry or op-count divergence in one
            # graph can then never poison another graph's rendezvous -- the global-counter
            # deadlock behind the DOWN_RS / ROW_REPL_O / ROW_REPL_DOWN sub-fusion stalls
            # (a failed capture re-runs warmup on one rank, advancing the shared counter
            # past its peers; the next graph-start barrier spins forever). Block layout:
            #   counter (8B) | flags (world*8B) | acks (world*8B).
            self.MAX_EPOCHS = 256
            self._proto_block = 8 + world * 16
            self._proto_off = self.ar_off + self._ar_nkeys * 2 * self.ar_region_bytes
            self.ptrs_off = self._proto_off + self.MAX_EPOCHS * self._proto_block
            total = self.ptrs_off + world * 8
            # Eager (epoch 0) block offsets; _proto() selects the live epoch per call.
            self.counter_off = self._proto_off
            self.flags_off = self._proto_off + 8
            self.acks_off = self._proto_off + 8 + world * 8
            self._ar_slots = {}
            self._ar_alt = {}
            self._ar_next = 0
            self.arena = torch.empty(total, dtype = torch.uint8, device = rank)
            self.arena.zero_()
            torch.cuda.synchronize(rank)

            handle = ext_c.p2p_ipc_handle(self.arena)
            store = dist.distributed_c10d._get_default_store()
            store.set(f"exl2_p2p_h_{rank}", handle.hex())
            dist.barrier()
            peers = []
            for p in range(world):
                if p == rank:
                    peers.append(self.arena.data_ptr())
                else:
                    v = store.get(f"exl2_p2p_h_{p}")
                    if isinstance(v, bytes):
                        v = v.decode("ascii")
                    peers.append(ext_c.p2p_ipc_open(bytes.fromhex(v)))
            self.peer_ptrs = torch.tensor(peers, dtype = torch.int64, device = rank)
            self.peer_ptrs_dev = self.peer_ptrs.to(rank)
            if os.environ.get("EXL2_P2P_PROBE_DBG") == "1":
                torch.cuda.synchronize(rank)
                print(f"[p2p-dbg] rank {rank}: IPC open OK ptrs={[hex(int(p)) for p in peers]}", flush=True)
        except Exception as e:
            setup_ok = False
            print(f"[p2p] rank {rank}: arena/IPC setup failed ({type(e).__name__}: {e})",
                  flush = True)
        # Agree BEFORE the probe: a rank with no arena must not be waited on by
        # the others' probe kernels (flag-spin deadlock).
        if not _agree(setup_ok, "arena/IPC setup failed"):
            return

        # 3) Correctness probe (eager, outside any graph), then final agreement.
        try:
            probe_ok = self._probe()
        except Exception as e:
            probe_ok = False
            print(f"[p2p] rank {rank}: probe failed ({type(e).__name__}: {e})", flush = True)
        if not _agree(probe_ok, "probe mismatch"):
            return

        self.enabled = True
        print(f"[p2p] rank {rank}: PCIe P2P collectives ENABLED "
              f"({self.NSLOTS} x 1 MB slots, world {world})", flush = True)

    def _proto(self):
        """(counter_off, flags_off, acks_off) for the LIVE epoch. Each graph epoch
        owns a private protocol block, so a counter divergence in one graph can never
        deadlock another graph's barrier (the global-counter stall behind the
        DOWN_RS / ROW_REPL sub-fusions)."""
        e = self._epoch
        if e >= self.MAX_EPOCHS:
            e = self.MAX_EPOCHS - 1
        base = self._proto_off + e * self._proto_block
        return base, base + 8, base + 8 + self.world * 8

    def begin_graph(self, epoch: int | None = None) -> int:
        """Start a permanent slot region for a graph capture (warmup + capture
        share it). Slots are NEVER reused across epochs, so persistent graphs can't
        clobber each other's baked arena addresses on replay.

        A caller recapturing the SAME graph shape passes that shape's stable epoch:
        the released graph no longer references the region, and the recapture's
        collective keys map to the same slots, so the region is safely reused.
        Without this every recapture leaks a fresh region and a multi-batch server
        (envelope recaptures at job boundaries) exhausts the arena -- _slot returns
        None and collectives silently drop to NCCL mid-capture.

        Also RESETS this epoch's protocol block (counter/flags/acks) so every capture
        attempt starts aligned at 0. Called in lockstep by all ranks (the forward
        fan-out) and paired with the group-agreed capture retry in model.py, this keeps
        the per-epoch counters identical across ranks even when a capture fails and
        retries -- the fix for the sub-fusion capture-rendezvous deadlock."""
        if epoch is None:
            self._epoch_next += 1
            self._epoch = self._epoch_next
        else:
            self._epoch = int(epoch)
        if self.arena is not None:
            e = min(self._epoch, self.MAX_EPOCHS - 1)
            base = self._proto_off + e * self._proto_block
            self.arena[base : base + self._proto_block].zero_()
            torch.cuda.synchronize(self.rank)
            # Group rendezvous AFTER zeroing, BEFORE any rank enters the epoch's
            # collectives. The zeroing is rank-local: without a barrier a fast rank
            # can run its round-1 collective and write its flag into a peer's block
            # that the peer is about to zero (or has not zeroed yet), so the peer's
            # round-1 flag wait sees 0 and the graph-start rendezvous stalls (the
            # B=1..4 warmup hang at splits!=256 geometry). All ranks call begin_graph
            # in lockstep (forward fan-out + group-agreed capture retry) and P2P
            # enablement is group-agreed, so this barrier is symmetric.
            import torch.distributed as _dist
            if _dist.is_available() and _dist.is_initialized():
                _dist.barrier(device_ids = [self.rank])
        return self._epoch

    def end_graph(self):
        self._epoch = 0

    def _slot(self, key) -> int | None:
        # Double-buffered pairs, mirroring the NCCL _ag_cache aliasing contract:
        # a caller may still be reading the previous result of the SAME key when
        # the next gather runs. Alternate between the pair's two slots.
        # Keyed by (epoch, key): each captured graph owns a distinct slot region.
        k = (self._epoch, key)
        s = self._slots.get(k)
        if s is None:
            if self._next_slot + 2 > self.NSLOTS:
                return None
            s = self._next_slot
            self._next_slot += 2
            self._slots[k] = s
            self._alt[k] = 0
        self._alt[k] ^= 1
        return s + self._alt[k]

    def _probe(self) -> bool:
        # Uses the UNGATED raw paths: self.enabled is still False here (it is set
        # only after this probe passes) -- the public wrappers would short-circuit.
        _pdb = os.environ.get("EXL2_P2P_PROBE_DBG") == "1"
        n = 16
        shard = torch.full((n,), float(self.rank + 1), dtype = torch.half, device = self.rank)
        out = self._ag_raw(shard, ("__probe_ag__",), (n * self.world,))
        if out is None:
            print(f"[p2p] rank {self.rank}: probe AG slot unavailable", flush = True)
            return False
        torch.cuda.synchronize(self.rank)
        if _pdb:
            print(f"[p2p-dbg] rank {self.rank}: probe AG sync OK", flush=True)
        expect = torch.cat([torch.full((n,), float(p + 1), dtype = torch.half,
                                       device = self.rank) for p in range(self.world)])
        if not torch.equal(out, expect):
            print(f"[p2p] rank {self.rank}: probe AG mismatch: got {out[:8].tolist()} "
                  f"expect {expect[:8].tolist()}", flush = True)
            return False
        t = torch.ones(n, dtype = torch.float32, device = self.rank)
        if not self._ar_raw(t):
            print(f"[p2p] rank {self.rank}: probe AR refused", flush = True)
            return False
        torch.cuda.synchronize(self.rank)
        if _pdb:
            print(f"[p2p-dbg] rank {self.rank}: probe AR sync OK", flush=True)
        ok = bool(torch.equal(t, torch.full((n,), float(self.world),
                                            dtype = torch.float32, device = self.rank)))
        if not ok:
            print(f"[p2p] rank {self.rank}: probe AR mismatch: got {t[:4].tolist()} "
                  f"expect {float(self.world)}", flush = True)
        return ok

    def barrier(self):
        """Graph-start rendezvous of the deferred-ack protocol: wait until every peer
        has acked the round counter's current value (the previous replay's last
        collective) before this replay's first one-sided write. Captured as the first
        P2P node of every graph and run before each warmup iteration; reads the device
        counter at replay time, so one captured node serves every replay."""
        if not self.enabled:
            return
        from exllamav2.ext import exllamav2_ext as ext_c
        c_off, f_off, a_off = self._proto()
        ext_c.p2p_barrier(self.arena.data_ptr(), self.peer_ptrs_dev.data_ptr(),
                          a_off, c_off, self.world, self.rank)

    def allgather(self, shard: torch.Tensor, key, full_shape, widths_bytes=None):
        """
        Allgather of ``shard`` (this rank's contiguous slice) into a full-width
        tensor. Equal splits by default; ``widths_bytes`` (per-rank row byte
        widths) enables UNEVEN splits (VRAM-proportional RS widths). Returns a
        view of the arena slot (consumed before the next collective on the same
        stream, same contract as the NCCL buffers), or None if the shape does
        not fit a slot / alignment (caller falls back to NCCL).
        """
        if not self.enabled:
            return None
        return self._ag_raw(shard, key, full_shape, widths_bytes)

    def _layout(self, key, widths_bytes):
        """Cached device int32[world+1] of cumulative byte offsets (graph-stable:
        built once per key at first eager use, never freed or mutated)."""
        cache = getattr(self, "_layout_cache", None)
        if cache is None:
            cache = self._layout_cache = {}
        ent = cache.get(key)
        if ent is None:
            offs = [0]
            for wb in widths_bytes:
                offs.append(offs[-1] + wb)
            ent = torch.tensor(offs, dtype=torch.int32, device=self.rank)
            cache[key] = ent
        return ent

    def _ag_raw(self, shard: torch.Tensor, key, full_shape, widths_bytes=None):
        from exllamav2.ext import ext_c
        shard_bytes = shard.numel() * shard.element_size()
        full_numel = 1
        for d in full_shape:
            full_numel *= d
        rows = full_shape[0] if len(full_shape) > 1 else 1
        if rows < 1:
            return None
        layout_ptr = 0
        if widths_bytes is not None:
            # Uneven splits: every cumulative byte offset must be 16-aligned for
            # the int4 P2P writes; zero-width ranks are not supported here.
            off = 0
            for wb in widths_bytes:
                if wb <= 0 or wb % 16 or off % 16:
                    return None
                off += wb
            full_row_bytes = off
            if full_row_bytes * rows > self.SLOT_BYTES:
                return None
            row_bytes = widths_bytes[self.rank]
            if shard_bytes != row_bytes * rows:
                return None
            layout_ptr = self._layout(key, widths_bytes).data_ptr()
        else:
            if shard_bytes * self.world > self.SLOT_BYTES or shard_bytes == 0:
                return None
            if shard_bytes % rows != 0:
                return None
            row_bytes = shard_bytes // rows
        slot = self._slot(key)
        if slot is None:
            return None
        if not shard.is_contiguous():
            shard = shard.contiguous()
        # NCCL all_gather(dim=1) layout: result row i interleaves the ranks' row i
        # ([rank0_row_i | rank1_row_i | ...]). row_bytes is one row of this rank's
        # (rows, width) shard; the kernel scatters it at the rank's row offset.
        # A 1-D shard (the probe) is a single row. rows == 1 reduces to the old
        # contiguous rank-block write, so decode is byte-identical; multi-row
        # verify windows were row-scrambled by the rank-block layout (gibberish).
        # Eager ops (epoch 0) keep the full per-op ack rendezvous; graphed ops skip
        # the ack spin -- the graph-start barrier() covers the cross-replay hazard
        # (see the deferred-ack comment in p2p.cu).
        c_off, f_off, a_off = self._proto()
        ext_c.p2p_allgather(
            self.arena.data_ptr(), self.peer_ptrs_dev.data_ptr(), shard.data_ptr(),
            slot * self.SLOT_BYTES, shard_bytes, row_bytes, self.world, self.rank,
            f_off, a_off, c_off,
            1 if self._epoch == 0 else 0,
            layout_ptr)
        off = slot * self.SLOT_BYTES
        nbytes = full_numel * shard.element_size()
        return self.arena[off:off + nbytes].view(shard.dtype).reshape(full_shape)

    def ag_norm_res(self, shard: torch.Tensor, key, full_shape, weight, residual, out, eps,
                    widths_bytes=None):
        """
        Fused allgather + RMSNorm + residual add for the decode_repl block tail. Gathers
        this rank's RS output shard to full width (same arena slot/protocol as allgather),
        then out = RMSNorm(gathered, weight, eps) + residual in ONE kernel. ``out`` is a
        caller-owned graph-stable (rows, hidden) fp16 buffer. ``widths_bytes`` enables
        uneven RS splits. Returns ``out`` or None if the shape/dtype does not fit
        (caller falls back to the unfused AG+norm+add).
        """
        if not self.enabled:
            return None
        from exllamav2.ext import exllamav2_ext as ext_c
        if shard.dtype != torch.half or weight.dtype != torch.half \
                or residual.dtype != torch.half or out.dtype != torch.half:
            return None
        shard_bytes = shard.numel() * shard.element_size()
        full_numel = 1
        for d in full_shape:
            full_numel *= d
        rows = full_shape[0] if len(full_shape) > 1 else 1
        if rows < 1:
            return None
        layout_ptr = 0
        if widths_bytes is not None:
            off = 0
            for wb in widths_bytes:
                if wb <= 0 or wb % 16 or off % 16:
                    return None
                off += wb
            if off * rows > self.SLOT_BYTES:
                return None
            row_bytes = widths_bytes[self.rank]
            if shard_bytes != row_bytes * rows:
                return None
            layout_ptr = self._layout(key, widths_bytes).data_ptr()
        else:
            if shard_bytes * self.world > self.SLOT_BYTES or shard_bytes == 0:
                return None
            if shard_bytes % rows != 0:
                return None
            row_bytes = shard_bytes // rows
        slot = self._slot(key)
        if slot is None:
            return None
        if not shard.is_contiguous():
            shard = shard.contiguous()
        hidden = full_shape[-1]
        if not weight.is_contiguous():
            weight = weight.contiguous()
        if not residual.is_contiguous():
            residual = residual.contiguous()
        c_off, f_off, a_off = self._proto()
        ext_c.p2p_ag_norm_res(
            self.arena.data_ptr(), self.peer_ptrs_dev.data_ptr(), shard.data_ptr(),
            slot * self.SLOT_BYTES, shard_bytes, row_bytes, self.world, self.rank,
            f_off, a_off, c_off,
            1 if self._epoch == 0 else 0,
            weight, residual, out, rows, hidden, eps,
            layout_ptr)
        return out

    def allreduce(self, t: torch.Tensor, key="__ar__") -> bool:
        """
        In-place SUM all-reduce of a small half/float32 tensor. Returns False if
        the tensor is too large or unsupported (caller falls back to NCCL). ``key``
        identifies the call site for the per-key double-buffered scratch (graph-safe).
        """
        if not self.enabled:
            return False
        return self._ar_raw(t, key)

    def _ar_raw(self, t: torch.Tensor, key="__ar__") -> bool:
        from exllamav2.ext import ext_c
        dbg = os.environ.get("EXL2_P2P_DEBUG", "0") != "0"

        def _reject(reason):
            if dbg and self._epoch != 0:
                print(f"[p2p-ar] rank {self.rank} REJECT key={key!r} epoch={self._epoch} "
                      f"reason={reason} shape={tuple(t.shape)} dtype={t.dtype} "
                      f"contig={t.is_contiguous()} -> NCCL fallback MID-GRAPH", flush = True)
            return False

        if t.dtype == torch.half:
            dtype = 0
        elif t.dtype == torch.float32:
            dtype = 1
        else:
            return _reject("dtype")
        elems = t.numel()
        if elems * t.element_size() > self.AR_SLOT_BYTES or elems == 0:
            return _reject(f"size {elems * t.element_size()} > {self.AR_SLOT_BYTES}")
        if not t.is_contiguous():
            return _reject("noncontig")
        # Per-key double-buffered region (epoch-scoped like the AG slots): each captured
        # graph owns distinct regions; alternate the pair per call for deferred-ack safety.
        k = (self._epoch, key)
        s = self._ar_slots.get(k)
        if s is None:
            if self._ar_next >= self._ar_nkeys:
                # Exhaustion mid-graph would silently drop this AR to NCCL and deadlock
                # against the P2P spin rendezvous. Surface it loudly (the budget should
                # be sized so this never fires in a supported config).
                if not getattr(self, "_ar_exhaust_warned", False):
                    self._ar_exhaust_warned = True
                    print(f"[p2p] rank {self.rank}: AR region budget exhausted "
                          f"({self._ar_nkeys} keys); falling back to NCCL for key {key!r} "
                          f"epoch {self._epoch} -- mid-graph this DEADLOCKS", flush = True)
                return False
            s = self._ar_next
            self._ar_next += 1
            self._ar_slots[k] = s
            self._ar_alt[k] = 0
        self._ar_alt[k] ^= 1
        scratch_off = self.ar_off + (s * 2 + self._ar_alt[k]) * self.ar_region_bytes
        c_off, f_off, a_off = self._proto()
        ext_c.p2p_allreduce(
            self.arena.data_ptr(), self.peer_ptrs_dev.data_ptr(), t.data_ptr(),
            scratch_off, self.AR_SLOT_BYTES // t.element_size(), elems,
            self.world, self.rank, f_off, a_off, c_off, dtype,
            1 if self._epoch == 0 else 0)
        return True

    # ------------------------------------------------------------------ bulk
    # Large eager-prefill collectives (theplan §6.2): copy-engine P2P DMA over
    # IPC-shared grow-only arenas + ONE small flag rendezvous per op. Replaces
    # NCCL ring / batched-isend protocol overhead (~2-3 GB/s effective) with
    # near-raw PCIe one-sided writes. Eager-only (stream-ordered sequential
    # callers); double-buffered arenas so a peer's next-op writes can never
    # clobber this op's still-in-flight copy-out. EXL2_TP_P2P_LARGE=0 disables.

    LARGE_CAP = 256 * (1 << 20)   # per-buffer cap; bigger shapes fall back to NCCL

    def _large_init(self):
        if getattr(self, "_large", None) is None:
            self._large = [None, None]
            self._large_bytes = [0, 0]
            self._peer_large = [None, None]      # host ptr lists
            self._peer_large_dev = [None, None]
            self._large_alt = 0
            self._large_gen = 0
            self._large_flag = torch.zeros(1, dtype=torch.half, device=self.rank)

    def _ensure_large(self, buf, need):
        """Grow-only double-buffered IPC arena. Collective: every rank computes
        the same `need` from the same shapes, so the grow decision is symmetric.
        Returns True on success; False -> caller falls back to NCCL."""
        import torch.distributed as dist
        from exllamav2.ext import exllamav2_ext as ext_c
        self._large_init()
        if self._large_bytes[buf] >= need:
            return True
        if need > self.LARGE_CAP:
            return False
        new_size = max(need, 2 * self._large_bytes[buf], 48 * (1 << 20))
        new_size = (new_size + (1 << 21) - 1) & ~((1 << 21) - 1)
        ok = True
        try:
            # Raw cudaMalloc base pointer (NOT torch.empty): the large arena is
            # allocated lazily during prefill, after the DFlash drafter has
            # fragmented the caching allocator. A torch.empty arena can be
            # sub-allocated inside a segment, so its data_ptr is not a cudaMalloc
            # base -> cudaIpcGetMemHandle fails on the drafter-bearing rank only,
            # making the grow/fallback rank-asymmetric and corrupting the gather
            # (Muse-Glimmer BUG #4: long-prefill garble with the drafter loaded).
            t = ext_c.p2p_alloc_arena(new_size, self._large_flag)
        except Exception:
            ok = False
            t = None
        a = torch.tensor([1 if ok else 0], dtype=torch.int32, device=self.rank)
        dist.all_reduce(a, op=dist.ReduceOp.MIN)
        if a.item() != 1:
            return False
        gen = self._large_gen
        self._large_gen += 1
        try:
            handle = ext_c.p2p_ipc_handle(t)
            store = dist.distributed_c10d._get_default_store()
            store.set(f"exl2_p2p_L_{gen}_{self.rank}", handle.hex())
            dist.barrier()
            peers = []
            for p in range(self.world):
                if p == self.rank:
                    peers.append(t.data_ptr())
                else:
                    v = store.get(f"exl2_p2p_L_{gen}_{p}")
                    if isinstance(v, bytes):
                        v = v.decode("ascii")
                    peers.append(ext_c.p2p_ipc_open(bytes.fromhex(v)))
        except Exception as e:
            print(f"[p2p] rank {self.rank}: large arena IPC failed ({e})", flush=True)
            dist.barrier()
            return False
        old = self._large[buf]
        old_peers = self._peer_large[buf]
        self._large[buf] = t
        self._large_bytes[buf] = new_size
        self._peer_large[buf] = peers
        self._peer_large_dev[buf] = torch.tensor(peers, dtype=torch.int64, device=self.rank)
        if old is not None:
            for p in range(self.world):
                if p != self.rank and old_peers:
                    try:
                        ext_c.p2p_ipc_close(old_peers[p])
                    except Exception:
                        pass
        dist.barrier()
        return True

    def _large_fence(self):
        """One small eager P2P allgather: every rank's flag write is stream-ordered
        AFTER its bulk memcpys, so waiting all peers' flags proves every peer's
        writes landed. Full eager acks (epoch 0)."""
        self._ag_raw(self._large_flag, ("__large_fence__",), (self.world,))

    def ag_large(self, local, rows, widths):
        """Bulk allgather of (rows, widths[rank]) fp16 shard -> fresh (rows,
        sum(widths)) tensor. Returns None when disabled / too large / setup
        failed (caller falls back). Eager-only."""
        if not self.enabled or os.environ.get("EXL2_TP_P2P_LARGE", "1") == "0":
            return None
        from exllamav2.ext import exllamav2_ext as ext_c
        _dbg = os.environ.get("EXL2_P2P_LARGE_DEBUG", "0") != "0"

        def _rej(why):
            if _dbg:
                print(f"[p2p-large] rank {self.rank} AG REJECT {why} "
                      f"shape={tuple(local.shape)} epoch={self._epoch}", flush=True)
            return None
        if local.dtype not in (torch.half, torch.float32) or self._epoch != 0:
            return _rej(f"dtype/epoch {local.dtype} e{self._epoch}")
        self._large_init()
        es = local.element_size()
        wb = [w * es for w in widths]
        if any(w <= 0 for w in wb):
            return _rej("zero width")
        full_bytes = rows * sum(wb)
        my_bytes = rows * wb[self.rank]
        if local.numel() * es != my_bytes:
            return _rej(f"numel {local.numel() * es} != {my_bytes}")
        buf = self._large_alt
        # Grow decision must be rank-symmetric: with uneven widths my_bytes
        # differs per rank, so a rank-local need can fit the smallest rank's
        # arena while larger ranks enter the collective grow -- the small rank
        # skips to the P2P fence and spins while peers hang in the grow
        # all_reduce (live NCCL-watchdog crash 2026-12-11). Size every arena
        # for the worst rank: full gather + largest staging block.
        need = full_bytes + rows * max(wb)
        if not self._ensure_large(buf, need):
            return _rej(f"ensure_large need={need}")
        if not local.is_contiguous():
            local = local.contiguous()
        base = self._large[buf].data_ptr()
        peers = self._peer_large[buf]
        staging = base + self._large_bytes[buf] - my_bytes
        ext_c.p2p_memcpy(staging, local.data_ptr(), my_bytes)
        prefix = [0]
        for w in wb:
            prefix.append(prefix[-1] + w)
        my_off = prefix[self.rank]
        # Row-interleaved (NCCL dim=1) layout: row i of the output holds every
        # rank's row i. One strided 2-D copy-engine call per peer; a contiguous
        # rank-major block write is only correct for rows == 1.
        my_row = wb[self.rank]
        full_row = sum(wb)
        for p in range(self.world):
            ext_c.p2p_memcpy2d(peers[p] + my_off, full_row, staging, my_row,
                               my_row, rows)
        self._large_fence()
        out = torch.empty(rows, sum(widths), dtype=local.dtype, device=local.device)
        out.copy_(self._large[buf][:full_bytes].view(local.dtype).reshape(rows, sum(widths)))
        self._large_alt ^= 1
        return out

    def rs_large(self, partial, rows, widths):
        """True uneven reduce-scatter of a (rows, sum(widths)) fp16 row-parallel
        partial -> this rank's (rows, widths[rank]) summed shard. Slice-exchange
        via P2P DMA + local sum; replaces the full-allreduce+slice fallback
        (2x the wire bytes). Eager-only; None -> caller falls back."""
        if not self.enabled or os.environ.get("EXL2_TP_P2P_LARGE", "1") == "0":
            return None
        from exllamav2.ext import exllamav2_ext as ext_c
        if partial.dtype != torch.half or self._epoch != 0:
            return None
        self._large_init()
        es = partial.element_size()
        wb = [w * es for w in widths]
        if any(w <= 0 for w in wb):
            return None
        hidden = sum(widths)
        if partial.shape != (rows, hidden):
            return None
        full_bytes = rows * sum(wb)
        my_bytes = rows * wb[self.rank]
        buf = self._large_alt
        # Receive layout: world contiguous blocks of MY slice width, block q =
        # rank q's partial sliced to my range. (Sender-width prefix spacing would
        # overlap when widths differ.)
        # Rank-symmetric grow decision (see ag_large): worst-case slice width.
        if not self._ensure_large(buf, self.world * rows * max(wb)):
            return None
        if not partial.is_contiguous():
            partial = partial.contiguous()
        base = self._large[buf].data_ptr()
        peers = self._peer_large[buf]
        a = [0]
        for w in widths:
            a.append(a[-1] + w)
        # Send slice p of my partial to peer p at MY block offset in p's arena
        # (p's slice width), row-strided straight from the partial.
        for p in range(self.world):
            if p == self.rank:
                continue
            ext_c.p2p_memcpy2d(peers[p] + self.rank * rows * wb[p], wb[p],
                               partial.data_ptr() + a[p] * es, hidden * es,
                               wb[p], rows)
        self._large_fence()
        out = partial[:, a[self.rank]:a[self.rank + 1]].clone()
        arena = self._large[buf]
        for q in range(self.world):
            if q == self.rank:
                continue
            out += arena[q * my_bytes:(q + 1) * my_bytes].view(torch.half).reshape(
                rows, widths[self.rank])
        self._large_alt ^= 1
        return out