#ifndef _kv_paged_cuh
#define _kv_paged_cuh

// Unified KV pool (EXL2_KV_POOL): logical key index -> storage key index.
//
// Row mode (pt == nullptr): rowoff + key — the legacy addressing, unchanged.
// Paged mode: the slot's device page table maps logical page key/128 to a
// physical arena page; storage index = phys*128 + key%128. The table buffer
// has a stable address and its CONTENT is refreshed per step outside the
// graph, so captured replays read the current mapping (same contract as
// pos/row_map). Page size is fixed at 128 (FI page contract); shifts/masks
// keep the inner-loop cost to one cached table load per key.
//
// The branch is uniform across the whole launch (pt is null or not for every
// thread), so row-mode codegen keeps the identical arithmetic path.

__device__ __forceinline__ long kv_paged_key
(
    const int* pt,
    int pt_stride,
    int b,
    int key,
    long rowoff
)
{
    if (pt)
    {
        const int phys = pt[b * pt_stride + (key >> 7)];
        return ((long)phys << 7) + (key & 127);
    }
    return rowoff + key;
}

#endif
