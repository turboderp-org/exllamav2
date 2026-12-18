"""Unified paged KV pool — page allocator + lineage registry (pure Python).

Bookkeeping for the vLLM-style shared KV pool: one physical page arena per
(layer, side, precision) instead of static per-slot rows. Active jobs take only
the pages they need; freed capacity holds idle lineages GPU-resident, attachable
by ANY slot of the same tenant.

SECURITY INVARIANT (strict salt isolation): every page carries an ownership tag
(lineage_id, salt, lora_id). A slot's page table is built ONLY from pages of a
lineage whose (salt, lora_id) EXACTLY matches the slot's identity — there is no
API to reference another tenant's pages, and cross-tenant token comparison never
happens (match filters identity BEFORE comparing tokens, so no timing oracle).
No cross-salt dedup: the TTFT probing side-channel stays closed. Freed pages
keep their last tenant tag; reallocation to a DIFFERENT tenant reports the page
as dirty so the GPU side zeroes it before use (defense in depth).

This module owns NO tensors — the paged cache (cache.py) owns the GPU arenas and
zeroes dirty pages; the scheduler (tabby fork_generator) drives attach/evict.
Pure Python so the isolation proofs run GPU-free (tests/test_kv_pool.py).

Opt-in: EXL2_KV_POOL=1 / model.unified_kv_cache (default OFF; the legacy
row-per-slot path is untouched).
"""

import os
import time

PAGE_SIZE = 128


def pool_enabled() -> bool:
    return os.environ.get("EXL2_KV_POOL", "0") == "1"


class PoolError(Exception):
    pass


class IsolationError(PoolError):
    """Cross-tenant attach/lookup attempt — always a bug or an attack, never a miss."""


def _default_match(a, b, m):
    """Shared prefix length of two sequences capped at m (pure Python fallback;
    production injects the torch-based _prefix_match_len)."""
    n = 0
    while n < m and a[n] == b[n]:
        n += 1
    return n


class PageArena:
    """One physical page arena. Geometry-agnostic: pages are integer ids; the
    GPU tensor layout (num_pages, page_size, kvh, hd) lives in the paged cache."""

    def __init__(self, key, num_pages, page_size=PAGE_SIZE):
        self.key = key
        self.num_pages = int(num_pages)
        self.page_size = int(page_size)
        self._free = list(range(self.num_pages))
        self.owner = [None] * self.num_pages      # lineage_id
        self.refs = [0] * self.num_pages
        self._last_salt = [None] * self.num_pages  # retained across free for dirty detection
        self._last_lora = [None] * self.num_pages

    @property
    def free_pages(self):
        return len(self._free)

    @property
    def used_pages(self):
        return self.num_pages - len(self._free)

    def alloc(self, n, lineage_id, salt, lora_id):
        """Allocate n pages owned by lineage_id. Returns (pages, dirty) or None
        if insufficient (no partial allocation). dirty = pages whose previous
        tenant differs — the GPU side MUST zero them before writing."""
        if n < 0:
            raise PoolError("negative page count")
        if n > len(self._free):
            return None
        pages = [self._free.pop() for _ in range(n)]
        dirty = []
        for p in pages:
            if self.owner[p] is not None or self.refs[p] != 0:
                raise PoolError(f"free list corrupted: page {p} still owned")
            if self._last_salt[p] is not None and (
                self._last_salt[p] != salt or self._last_lora[p] != lora_id
            ):
                dirty.append(p)
            self.owner[p] = lineage_id
            self.refs[p] = 1
            self._last_salt[p] = salt
            self._last_lora[p] = lora_id
        return pages, dirty

    def incref(self, pages):
        for p in pages:
            if self.owner[p] is None:
                raise PoolError(f"incref of unowned page {p}")
            self.refs[p] += 1

    def decref(self, pages):
        for p in pages:
            if self.owner[p] is None or self.refs[p] <= 0:
                raise PoolError(f"decref of unowned page {p} (double free?)")
            self.refs[p] -= 1
            if self.refs[p] == 0:
                self.owner[p] = None
                self._free.append(p)

    def check_owned(self, pages, lineage_id):
        for p in pages:
            if self.owner[p] != lineage_id:
                raise IsolationError(f"page {p} not owned by lineage {lineage_id}")


class Lineage:
    """A cached prompt lineage: token ids + frontier + owned pages per arena.
    Identity = (salt, lora_id); K/V meaning additionally depends on the model
    fingerprint (enforced by the cold store / registry owner, not here)."""

    __slots__ = (
        "id", "ids", "pos", "salt", "lora_id", "pages", "window_beg",
        "prompt_boundary", "last_used", "hits", "attached", "meta",
    )

    def __init__(self, lid, ids, pos, salt, lora_id, pages, window_beg=0,
                 prompt_boundary=0, meta=None, clock=None):
        self.id = lid
        self.ids = ids
        self.pos = int(pos)
        self.salt = salt
        self.lora_id = lora_id
        self.pages = pages            # {arena_key: [page ids]}
        self.window_beg = int(window_beg)
        self.prompt_boundary = int(prompt_boundary)
        self.last_used = clock() if clock else time.monotonic()
        self.hits = 0
        self.attached = set()         # slot ids currently referencing this lineage
        self.meta = meta or {}        # ring/GDN snapshot refs, shadow refs, ...

    @property
    def idle(self):
        return not self.attached


class LineageRegistry:
    """Salt-gated lineage lookup + attach/detach + LRU eviction order over a set
    of PageArenas. The scheduler owns policy (when to evict/offload); the
    registry enforces the isolation and refcount invariants."""

    def __init__(self, arenas, match_fn=None, clock=None):
        self.arenas = dict(arenas)    # {key: PageArena}
        self.lineages = {}
        self._match = match_fn or _default_match
        self._clock = clock or time.monotonic

    # ---------------------------------------------------------------- create

    def create(self, lid, ids, pos, salt, lora_id, pages_needed,
               window_beg=0, prompt_boundary=0, meta=None):
        """Atomically allocate pages across arenas and register the lineage.
        Returns the Lineage, or None if any arena lacks capacity (nothing
        allocated). Caller evicts idle lineages and retries."""
        if lid in self.lineages:
            raise PoolError(f"duplicate lineage id {lid}")
        for key, n in pages_needed.items():
            arena = self.arenas.get(key)
            if arena is None:
                raise PoolError(f"unknown arena {key}")
            if n > arena.free_pages:
                return None
        alloced = {}
        dirty = {}
        for key, n in pages_needed.items():
            res = self.arenas[key].alloc(n, lid, salt, lora_id)
            if res is None:  # raced by another alloc — rollback
                for k2, (ps, _) in alloced.items():
                    self.arenas[k2].decref(ps)
                return None
            alloced[key] = res
            if res[1]:
                dirty[key] = res[1]
        lin = Lineage(lid, ids, pos, salt, lora_id,
                      {k: ps for k, (ps, _) in alloced.items()},
                      window_beg, prompt_boundary, meta, clock=self._clock)
        lin.meta["dirty_pages"] = dirty
        self.lineages[lid] = lin
        return lin

    # ---------------------------------------------------------------- lookup

    def match(self, ids, salt, lora_id, min_len=1, n=None):
        """Best (lineage, shared_prefix_len) for the job identity. HARD gate:
        only lineages with the exact same (salt, lora_id) are even compared —
        cross-tenant tokens are never touched. Longest prefix wins; ties prefer
        the most recently used. Returns (None, 0) on no match."""
        best, best_len = None, 0
        for lin in self.lineages.values():
            if lin.salt != salt or lin.lora_id != lora_id:
                continue
            m = min(len(lin.ids), len(ids), lin.pos) if n is None else min(n, lin.pos)
            if m < min_len:
                continue
            ml = self._match(ids, lin.ids, m)
            if ml >= min_len and (ml > best_len or (
                ml == best_len and best is not None and lin.last_used > best.last_used
            )):
                best, best_len = lin, ml
        return best, best_len

    # ---------------------------------------------------------------- attach

    def attach(self, lid, slot_id, salt, lora_id):
        """Bind a slot to a lineage. IsolationError on any identity mismatch.
        Idempotent per slot. Increments every owned page's refcount."""
        lin = self.lineages.get(lid)
        if lin is None:
            raise PoolError(f"unknown lineage {lid}")
        if lin.salt != salt or lin.lora_id != lora_id:
            raise IsolationError(
                f"slot {slot_id} (salt={salt!r}, lora={lora_id}) cannot attach "
                f"lineage {lid} (salt={lin.salt!r}, lora={lin.lora_id})")
        if slot_id in lin.attached:
            return lin
        for arena in self.arenas.values():
            ps = lin.pages.get(arena.key)
            if ps:
                arena.check_owned(ps, lid)
                arena.incref(ps)
        lin.attached.add(slot_id)
        lin.last_used = self._clock()
        return lin

    def detach(self, lid, slot_id):
        lin = self.lineages.get(lid)
        if lin is None or slot_id not in lin.attached:
            return
        for arena in self.arenas.values():
            ps = lin.pages.get(arena.key)
            if ps:
                arena.decref(ps)
        lin.attached.discard(slot_id)

    def touch(self, lid):
        lin = self.lineages.get(lid)
        if lin is not None:
            lin.last_used = self._clock()
            lin.hits += 1

    # ---------------------------------------------------------------- eviction

    def eviction_order(self):
        """Idle lineages coldest-first: (last_used, hits). Active (attached)
        lineages are NEVER eviction candidates — the free-slot invariant."""
        return sorted(
            (l for l in self.lineages.values() if l.idle),
            key=lambda l: (l.last_used, l.hits),
        )

    def remove(self, lid):
        """Free a lineage's pages (after the caller offloaded it to the cold
        store). Refuses while any slot is attached."""
        lin = self.lineages.get(lid)
        if lin is None:
            return
        if lin.attached:
            raise PoolError(f"lineage {lid} still attached to {sorted(lin.attached)}")
        for arena in self.arenas.values():
            ps = lin.pages.get(arena.key)
            if ps:
                arena.check_owned(ps, lid)
                arena.decref(ps)
        del self.lineages[lid]

    # ---------------------------------------------------------------- COW

    def cow(self, lid, arena_key, old_page, salt, lora_id):
        """Copy-on-write bookkeeping for a divergent write into a shared page.
        Returns (new_page, dirty): the caller GPU-copies old→new, swaps the
        slot's page-table entry, then calls cow_finish(old_page). The new page
        is private to the lineage (refs=1) and keeps its identity."""
        lin = self.lineages.get(lid)
        if lin is None:
            raise PoolError(f"unknown lineage {lid}")
        if lin.salt != salt or lin.lora_id != lora_id:
            raise IsolationError("COW identity mismatch")
        arena = self.arenas[arena_key]
        if old_page not in lin.pages.get(arena_key, []):
            raise IsolationError(f"page {old_page} not in lineage {lid}")
        if arena.refs[old_page] <= 1:
            return old_page, []  # already private — write in place
        res = arena.alloc(1, lid, salt, lora_id)
        if res is None:
            raise PoolError("COW failed: no free page (evict first)")
        return res[0][0], res[1]

    def cow_finish(self, lid, arena_key, old_page, new_page):
        """After the GPU copy + page-table swap: replace old with new in the
        lineage's page list and drop the lineage's reference to the old page."""
        lin = self.lineages[lid]
        ps = lin.pages[arena_key]
        idx = ps.index(old_page)
        ps[idx] = new_page
        self.arenas[arena_key].decref([old_page])

    # ---------------------------------------------------------------- views

    def page_table(self, lid, arena_key):
        """A COPY of the lineage's physical page list (logical page i → physical
        page id). The caller stages it into the slot's device page-table buffer."""
        lin = self.lineages.get(lid)
        if lin is None:
            raise PoolError(f"unknown lineage {lid}")
        return list(lin.pages.get(arena_key, []))

    def stats(self):
        return {
            "lineages": len(self.lineages),
            "idle": sum(1 for l in self.lineages.values() if l.idle),
            "arenas": {
                k: {"used": a.used_pages, "free": a.free_pages, "total": a.num_pages}
                for k, a in self.arenas.items()
            },
        }
