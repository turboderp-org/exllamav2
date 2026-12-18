"""Unified paged KV pool (P0) — allocator + lineage registry proofs.

GPU-free: the registry owns no tensors; these tests prove the SECURITY
invariants (cross-salt/cross-lora attach refused, cross-tenant tokens never
compared, freed pages unreachable, COW privacy) plus allocator atomicity,
refcounts, dirty-page reporting and LRU eviction order.

Run with:  python tests/test_kv_pool.py   (also pytest-collectable)
No CUDA needed.
"""

import sys, os, importlib.util

# Load kv_pool directly from its file: the exllamav2 package __init__ JIT-loads
# the CUDA extension, and these proofs must run GPU-free on any machine.
_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_spec = importlib.util.spec_from_file_location("kv_pool", os.path.join(_root, "exllamav2", "kv_pool.py"))
_kv = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_kv)
PageArena, LineageRegistry = _kv.PageArena, _kv.LineageRegistry
PoolError, IsolationError, PAGE_SIZE = _kv.PoolError, _kv.IsolationError, _kv.PAGE_SIZE

_pass = _fail = 0


def check(name, cond, detail=""):
    global _pass, _fail
    print(f"{'PASS' if cond else 'FAIL'}  {name}" + (f"  [{detail}]" if detail else ""))
    if cond:
        _pass += 1
    else:
        _fail += 1


def raises(exc, fn, *a, **kw):
    try:
        fn(*a, **kw)
        return False
    except exc:
        return True
    except Exception:
        return False


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        self.t += 1.0
        return self.t


def reg(arenas=None, clock=None):
    a = arenas if arenas is not None else {"full": PageArena("full", 16), "swa": PageArena("swa", 8)}
    return LineageRegistry(a, clock=clock or Clock())


# ---------------------------------------------------------------- arena basics

def test_arena_alloc_free():
    a = PageArena("full", 4)
    pages, dirty = a.alloc(2, "L1", "saltA", 0)
    check("alloc returns n pages", len(pages) == 2 and len(set(pages)) == 2)
    check("first use not dirty (buffers zeroed at load)", dirty == [])
    check("used/free accounting", a.used_pages == 2 and a.free_pages == 2)
    check("ownership tagged", all(a.owner[p] == "L1" and a.refs[p] == 1 for p in pages))
    a.decref(pages)
    check("free clears owner + returns pages", all(a.owner[p] is None for p in pages) and a.free_pages == 4)
    check("insufficient alloc returns None", a.alloc(5, "L2", "saltA", 0) is None)
    check("double free raises", raises(PoolError, a.decref, pages))


def test_dirty_cross_tenant_realloc():
    a = PageArena("full", 2)
    p1, _ = a.alloc(2, "L1", "saltA", 0)
    a.decref(p1)
    p2, dirty = a.alloc(2, "L2", "saltB", 0)
    check("cross-salt realloc reports ALL pages dirty", sorted(dirty) == sorted(p2))
    a.decref(p2)
    p3, dirty3 = a.alloc(2, "L3", "saltB", 0)
    check("same-salt realloc not dirty", dirty3 == [])
    a.decref(p3)
    p4, dirty4 = a.alloc(1, "L4", "saltB", 1)
    check("cross-lora realloc dirty (K/V differs across adapters)", len(dirty4) == 1)


# ---------------------------------------------------------------- creation

def test_create_atomic():
    r = reg()
    lin = r.create("L1", list(range(100)), 100, "saltA", 0, {"full": 4, "swa": 2})
    check("create allocates across arenas", lin is not None and len(lin.pages["full"]) == 4 and len(lin.pages["swa"]) == 2)
    big = r.create("L2", list(range(10)), 10, "saltA", 0, {"full": 4, "swa": 99})
    check("create fails atomically when one arena short", big is None)
    check("failed create allocated nothing", r.arenas["full"].used_pages == 4 and "L2" not in r.lineages)
    check("duplicate id raises", raises(PoolError, r.create, "L1", [], 0, "saltA", 0, {}))
    check("unknown arena raises", raises(PoolError, r.create, "LX", [], 0, "saltA", 0, {"nope": 1}))


# ---------------------------------------------------------------- isolation

def test_match_identity_gate():
    r = reg()
    ids = list(range(200))
    r.create("LA", ids, 200, "saltA", 0, {"full": 2})
    r.create("LB", ids, 200, "saltB", 0, {"full": 2})   # IDENTICAL tokens, other tenant
    r.create("LC", ids, 200, "saltA", 1, {"full": 2})   # other adapter
    lin, ml = r.match(ids, "saltA", 0, min_len=64)
    check("match hits own lineage", lin is not None and lin.id == "LA" and ml == 200)
    linB, mlB = r.match(ids, "saltB", 0, min_len=64)
    check("other tenant matches only its own", linB is not None and linB.id == "LB")
    linC, _ = r.match(ids, "saltA", 1, min_len=64)
    check("lora identity gated", linC is not None and linC.id == "LC")
    none, ml0 = r.match(ids, "saltZ", 0, min_len=64)
    check("unknown salt: no match (never compares tokens)", none is None and ml0 == 0)


def test_attach_isolation():
    r = reg()
    r.create("LA", list(range(100)), 100, "saltA", 0, {"full": 2})
    check("cross-salt attach raises IsolationError",
          raises(IsolationError, r.attach, "LA", "slot0", "saltB", 0))
    check("cross-lora attach raises IsolationError",
          raises(IsolationError, r.attach, "LA", "slot0", "saltA", 1))
    lin = r.attach("LA", "slot0", "saltA", 0)
    check("own attach succeeds", lin is not None and "slot0" in lin.attached)
    check("attach increfs pages", all(r.arenas["full"].refs[p] == 2 for p in lin.pages["full"]))
    r.attach("LA", "slot0", "saltA", 0)
    check("attach idempotent per slot", all(r.arenas["full"].refs[p] == 2 for p in lin.pages["full"]))
    check("remove refuses while attached", raises(PoolError, r.remove, "LA"))
    r.detach("LA", "slot0")
    check("detach decrefs", all(r.arenas["full"].refs[p] == 1 for p in lin.pages["full"]))
    r.remove("LA")
    check("remove frees pages", r.arenas["full"].free_pages == 16 and "LA" not in r.lineages)


def test_page_table_only_own_pages():
    r = reg()
    la = r.create("LA", list(range(100)), 100, "saltA", 0, {"full": 2})
    lb = r.create("LB", list(range(100)), 100, "saltB", 0, {"full": 2})
    ta = r.page_table("LA", "full")
    check("page tables disjoint across tenants", not (set(ta) & set(lb.pages["full"])))
    ta.append(999)
    check("page_table returns a copy (caller cannot mutate registry)", 999 not in r.lineages["LA"].pages["full"])
    check("cow on foreign page raises", raises(IsolationError, r.cow, "LA", "full", lb.pages["full"][0], "saltA", 0))
    check("cow identity mismatch raises", raises(IsolationError, r.cow, "LA", "full", la.pages["full"][0], "saltB", 0))


# ---------------------------------------------------------------- prefix match

def test_prefix_match_longest():
    r = reg()
    base = list(range(300))
    r.create("short", base[:100], 100, "s", 0, {"full": 1})
    r.create("long", base[:250], 250, "s", 0, {"full": 1})
    lin, ml = r.match(base, "s", 0, min_len=64)
    check("longest prefix wins", lin.id == "long" and ml == 250)
    divergent = base[:150] + [9999] + base[151:200]
    lin2, ml2 = r.match(divergent, "s", 0, min_len=64)
    check("divergence at token 150 measured exactly", lin2.id == "long" and ml2 == 150)
    _, ml3 = r.match(base[:32], "s", 0, min_len=64)
    check("min_len gate", ml3 == 0)


# ---------------------------------------------------------------- COW

def test_cow_privacy():
    r = reg()
    lin = r.create("L", list(range(300)), 300, "s", 0, {"full": 3})
    shared = lin.pages["full"][1]
    r.attach("L", "slot0", "s", 0)   # refs=2 → shared
    new, dirty = r.cow("L", "full", shared, "s", 0)
    check("cow allocates a fresh private page", new != shared and r.arenas["full"].refs[new] == 1)
    check("cow keeps lineage ownership", r.arenas["full"].owner[new] == "L")
    r.cow_finish("L", "full", shared, new)
    check("cow_finish swaps page list + drops old ref",
          new in lin.pages["full"] and shared not in lin.pages["full"] and r.arenas["full"].refs[shared] == 1)
    priv, _ = r.cow("L", "full", new, "s", 0)
    check("private page written in place (no copy)", priv == new)
    check("cow with no free page raises", raises(PoolError, _exhaust_cow, r))


def _exhaust_cow(r):
    a = r.arenas["full"]
    while a.free_pages:
        a.alloc(1, "filler", "s", 0)
    lin = r.lineages["L"]
    r.attach("L", "slot1", "s", 0)  # make a page shared again
    shared = lin.pages["full"][0]
    r.cow("L", "full", shared, "s", 0)


# ---------------------------------------------------------------- eviction

def test_eviction_order():
    clock = Clock()
    r = reg(clock=clock)
    r.create("old", list(range(100)), 100, "s", 0, {"full": 1})
    r.create("new", list(range(100)), 100, "s", 0, {"full": 1})
    r.create("active", list(range(100)), 100, "s", 0, {"full": 1})
    r.attach("active", "slot0", "s", 0)
    r.touch("new")
    order = [l.id for l in r.eviction_order()]
    check("eviction coldest-first", order == ["old", "new"])
    check("attached lineage never an eviction candidate", "active" not in order)
    r.detach("active", "slot0")
    check("detached lineage becomes evictable", "active" in [l.id for l in r.eviction_order()])


def test_stats():
    r = reg()
    r.create("L", list(range(100)), 100, "s", 0, {"full": 4, "swa": 2})
    r.attach("L", "slot0", "s", 0)
    s = r.stats()
    check("stats reflect occupancy", s["lineages"] == 1 and s["idle"] == 0
          and s["arenas"]["full"]["used"] == 4 and s["arenas"]["swa"]["free"] == 6)


def test_page_size():
    check("page size is 128 (FI contract)", PAGE_SIZE == 128)


if __name__ == "__main__":
    for name, fn in sorted(list(globals().items())):
        if name.startswith("test_") and callable(fn):
            print(f"\n[{name}]")
            fn()
    print(f"\nkv_pool: {_pass} passed, {_fail} failed")
    sys.exit(1 if _fail else 0)
