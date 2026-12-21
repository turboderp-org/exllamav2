from __future__ import annotations

import os
import torch
from exllamav2.ext import exllamav2_ext as ext_c, none_tensor
from exllamav2.tensor_p import BROADCAST_KV
from exllamav2.kv_pool import PoolError

from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from exllamav2.model import ExLlamaV2
    from exllamav2 import ExLlamaV2Tokenizer


def kv_i8_group_env(hd: int) -> int:
    """EXL2_KV_INT8_GROUP (default 0 = legacy per-(token,head)): per-group INT8 KV
    scale granularity along head_dim for the TARGET cache. 32 mirrors the drafter's
    EXL2_EAGLE_KV_GROUP fix -- one scale per 32 dims keeps outlier-heavy K/V rows
    (Mistral-class activations) from quantizing coarsely under a single hd-wide
    scale, which accumulates error over a long context. Requires hd % group == 0."""
    g = int(os.environ.get("EXL2_KV_INT8_GROUP", "0"))
    if g <= 0 or g >= hd or hd % g:
        return 0
    return g


def kv_i8_group(ks: torch.Tensor | None, hd: int, kq: torch.Tensor | None = None) -> int:
    """INT8 KV scale granularity derived from the scale tensor layout:
    per-(token,head) scales have one FEWER dim than the storage tensor; per-group
    scales (..., ng) have the SAME rank, at ANY view rank -- full (B, depth, kvh, ng)
    vs (B, depth, kvh, packed), row view (depth, kvh, ng) vs (depth, kvh, packed).
    The tensor shape is the single source of truth, so clone / offload / IPC /
    gather paths carry the layout with the data -- every quant / dequant / attention
    call derives its group_size from the scales it is handed, never from a
    separately-plumbed flag that could drift out of sync. Pass the storage `kq`
    whenever it is available: a fixed dim==4 test misreads 3-D row-view per-group
    scales (restore staging / gather / EAGLE own-KV) as per-head."""
    if ks is None:
        return 0
    if kq is not None:
        if ks.dim() == kq.dim():
            ng = int(ks.shape[-1])
            if ng > 1 and hd % ng == 0:
                return hd // ng
        return 0
    if ks.dim() == 4:
        ng = int(ks.shape[3])
        if ng > 1 and hd % ng == 0:
            return hd // ng
    return 0


def kv_i8_scale_shape(batch: int, depth: int, kvh: int, hd: int) -> tuple:
    """Scale tensor shape for a freshly allocated INT8-primary layer: 4-D per-group
    when EXL2_KV_INT8_GROUP divides hd, else the legacy 3-D per-(token,head)."""
    g = kv_i8_group_env(hd)
    return (batch, depth, kvh, hd // g) if g else (batch, depth, kvh)


# ------------------------------------------------------------------ kv precision
# Per-side KV precision. K and V are quantized INDEPENDENTLY (e.g. K fp16 + V int8),
# and the sliding-window layers have their own setting, separate from the
# full-attention layers. Supported: fp16 (16), int8/q8 (8), q6 (6), int4/q4 (4).

KV_PRECISION_BITS = {
    "fp16": 16, "f16": 16, "float16": 16, "half": 16,
    "int8": 8, "q8": 8, "i8": 8,
    "q6": 6, "int6": 6, "i6": 6,
    "int4": 4, "q4": 4, "i4": 4,
}


def kv_precision_bits(name: str | None, default: int = 16) -> int:
    if name is None:
        return default
    s = str(name).strip().lower()
    if not s:
        return default
    if s not in KV_PRECISION_BITS:
        raise ValueError(
            f"Unknown KV cache precision '{name}'. "
            f"Supported: fp16, int8 (q8), q6, int4 (q4)."
        )
    return KV_PRECISION_BITS[s]


def kv_group_env(bits: int, hd: int) -> int:
    """Scale granularity along head_dim for one quantized side. int8 keeps the
    legacy EXL2_KV_INT8_GROUP (default 0 = per-(token,head)); q6/int4 default to
    per-group(32) via EXL2_KV_Q_GROUP -- a +-31 / +-7 range needs a finer scale
    than a whole head to stay faithful. The group must be a multiple of the
    attention kernel's per-lane dim stripe (hd/32) so one lane never straddles
    two scale groups."""
    if bits == 16:
        return 0
    if bits == 8:
        return kv_i8_group_env(hd)
    g = int(os.environ.get("EXL2_KV_Q_GROUP", "32"))
    stripe = max(1, hd // 32)
    if g <= 0 or g >= hd or hd % g or g % stripe:
        return 0
    return g


def kv_scale_shape(batch: int, depth: int, kvh: int, hd: int, bits: int) -> tuple | None:
    """fp16 scale tensor shape for one side, or None for fp16 (no scales)."""
    if bits == 16:
        return None
    g = kv_group_env(bits, hd)
    return (batch, depth, kvh, hd // g) if g else (batch, depth, kvh)


def kv_storage_shape(batch: int, depth: int, kvh: int, hd: int, bits: int) -> tuple:
    """Per-side KV storage shape. bits 8 keeps the legacy INT8 layout exactly;
    6/4 pack into uint8 stripes (4 values / 3 bytes, 2 values / byte)."""
    if bits == 16:
        return (batch, depth, kvh, hd)
    if bits == 8:
        return (batch, depth, kvh, hd)
    if bits == 6:
        return (batch, depth, kvh, hd * 3 // 4)
    return (batch, depth, kvh, hd // 2)


def kv_storage_dtype(bits: int) -> torch.dtype:
    if bits == 16:
        return torch.half
    if bits == 8:
        return torch.int8
    return torch.uint8


def kv_side_bits(t: torch.Tensor | None, hd: int) -> int:
    """Precision of one stored side, derived from the tensor itself (dtype +
    packed width). The data carries its own layout, so clone / offload / IPC /
    gather paths never need a separate mode flag."""
    if t is None:
        return 16
    if t.dtype == torch.half:
        return 16
    if t.dtype == torch.int8:
        return 8
    last = int(t.shape[-1])
    if last * 2 == hd:
        return 4
    if last * 4 == hd * 3:
        return 6
    return 8


def kv_pair_bits(pair, hd: int) -> tuple:
    """(k_bits, v_bits) of a kv_i8 entry."""
    if pair is None:
        return (16, 16)
    return (kv_side_bits(pair[0], hd), kv_side_bits(pair[1], hd))


def kv_resolve_modes(full_env: str, swa_env: str, legacy_int8: bool) -> tuple:
    """Resolve (full_bits, swa_bits) = ((kb, vb), (kb, vb)) from the environment.

    EXL2_KV / EXL2_KV_SWA set both sides of a layer class; EXL2_KV_K / EXL2_KV_V
    (and the _SWA_ variants) override one side. The legacy EXL2_KV_INT8=1 flag
    still means int8/int8 on the full layers when nothing explicit is set, so
    existing configs behave exactly as before. SWA defaults to fp16."""
    def _side(base: str, side: str, default: int) -> int:
        both = os.environ.get(base)
        one = os.environ.get(f"{base}_{side}")
        if one is not None and str(one).strip():
            return kv_precision_bits(one)
        if both is not None and str(both).strip():
            return kv_precision_bits(both)
        return default

    legacy = 8 if legacy_int8 else 16
    full = (_side(full_env, "K", legacy), _side(full_env, "V", legacy))
    swa = (_side(swa_env, "K", 16), _side(swa_env, "V", 16))
    return full, swa


def kv_quant_pair(kq, vq, ks, vs, hd: int):
    """True when the pair needs the generic kvq kernels rather than the legacy
    symmetric-INT8 ones. The legacy int8/int8 case keeps the verified fast path
    (including the HMMA/FA2 tensor-core verify kernels) byte-for-byte."""
    return kv_pair_bits((kq, vq, ks, vs), hd) != (8, 8)


def kvq_quant_new(src_k, src_v, kq, vq, ks, vs, pos, batch_size, q_len,
                  kv_heads, head_dim, row_map=None,
                  page_table=None, pt_stride=0, max_seq_len=0):
    """Graph-safe write of new projection rows into quantized KV storage.
    page_table (device int32 [batch, pt_stride]) selects unified-pool addressing;
    max_seq_len is the logical depth cap (arenas' size(1) is the page size)."""
    from exllamav2.ext import exllamav2_ext as ext_c
    _pt = page_table if page_table is not None else none_tensor
    if not kv_quant_pair(kq, vq, ks, vs, head_dim):
        # Legacy symmetric-INT8 binding takes NO page-table args; the paged
        # variant is the separate kv_quant_new_paged entry (P2). Row mode keeps
        # the verified kv_quant_new byte-for-byte.
        if page_table is None:
            ext_c.kv_quant_new(src_k, src_v, kq, vq, ks, vs, pos, batch_size, q_len,
                               kv_heads, head_dim,
                               row_map if row_map is not None else none_tensor,
                               kv_i8_group(ks, head_dim, kq))
        else:
            ext_c.kv_quant_new_paged(src_k, src_v, kq, vq, ks, vs, pos,
                                     page_table, pt_stride, 128, batch_size, q_len,
                                     kv_heads, head_dim, max_seq_len,
                                     kv_i8_group(ks, head_dim, kq))
    else:
        ext_c.kvq_quant_new(src_k, src_v, kq, vq,
                            ks if ks is not None else none_tensor,
                            vs if vs is not None else none_tensor,
                            pos, batch_size, q_len, kv_heads, head_dim,
                            row_map if row_map is not None else none_tensor,
                            _pt, pt_stride, max_seq_len)


def kvq_quant_chunk(src_k, src_v, kq, vq, ks, vs, dst_row, n, kv_heads, head_dim):
    from exllamav2.ext import exllamav2_ext as ext_c
    if not kv_quant_pair(kq, vq, ks, vs, head_dim):
        ext_c.kv_quant_chunk(src_k, src_v, kq, vq, ks, vs, dst_row, n,
                             kv_heads, head_dim, kv_i8_group(ks, head_dim, kq))
    else:
        ext_c.kvq_quant_chunk(src_k, src_v, kq, vq,
                              ks if ks is not None else none_tensor,
                              vs if vs is not None else none_tensor,
                              dst_row, n, kv_heads, head_dim)


def kv_write_paged(src_k, src_v, cache_k, cache_v, pos, page_table, pt_stride,
                   batch_size, q_len, kv_heads, head_dim, max_seq_len, page_size=128):
    """Unified-pool fp16 write: arena [num_pages, page_size, kvh, hd], logical->
    physical via the slot's device page table (graph-safe: pos AND table content
    read at replay). Row-path kv_write is untouched."""
    from exllamav2.ext import exllamav2_ext as ext_c
    ext_c.kv_write_paged(src_k, src_v, cache_k, cache_v, pos, page_table,
                         pt_stride, page_size, batch_size, q_len, kv_heads,
                         head_dim, max_seq_len)


def kv_quant_new_paged(src_k, src_v, kq, vq, ks, vs, pos, page_table, pt_stride,
                       batch_size, q_len, kv_heads, head_dim, max_seq_len,
                       group_size=0, page_size=128):
    """Unified-pool INT8-primary write (legacy symmetric int8/int8 pair). Same
    quantization math as kv_quant_new; stripes+scales land via the page table."""
    from exllamav2.ext import exllamav2_ext as ext_c
    ext_c.kv_quant_new_paged(src_k, src_v, kq, vq, ks, vs, pos, page_table,
                             pt_stride, page_size, batch_size, q_len, kv_heads,
                             head_dim, max_seq_len, group_size)


def kvq_dequant(kq, vq, ks, vs, dst_k, dst_v, start, n, kv_heads, head_dim,
                page_table=None, pt_stride=0):
    from exllamav2.ext import exllamav2_ext as ext_c
    _pt = page_table if page_table is not None else none_tensor
    if not kv_quant_pair(kq, vq, ks, vs, head_dim):
        ext_c.kv_dequant(kq, vq, ks, vs, dst_k, dst_v, start, n,
                         kv_heads, head_dim, kv_i8_group(ks, head_dim, kq),
                         _pt, pt_stride)
    else:
        ext_c.kvq_dequant(kq, vq,
                          ks if ks is not None else none_tensor,
                          vs if vs is not None else none_tensor,
                          dst_k, dst_v, start, n, kv_heads, head_dim,
                          _pt, pt_stride)


def kvq_decode(q, kq, vq, ks, vs, o, po, pl, kv_len_dev, batch_size,
               num_qo_heads, num_kv_heads, num_splits, sm_scale, head_dim,
               row_map=None, window=0, page_table=None, pt_stride=0, max_seq_len=0):
    """q_len=1 decode. Legacy symmetric int8 keeps the verified int8_decode
    kernel; any other precision / a sliding window takes the generic kernel.
    page_table selects unified-pool addressing (both dispatches)."""
    from exllamav2.ext import exllamav2_ext as ext_c
    _rm = row_map if row_map is not None else none_tensor
    _pt = page_table if page_table is not None else none_tensor
    if not window and not kv_quant_pair(kq, vq, ks, vs, head_dim):
        ext_c.int8_decode(q, kq, vq, ks, vs, o, po, pl, kv_len_dev, batch_size,
                          num_qo_heads, num_kv_heads, num_splits, sm_scale,
                          head_dim, _rm, kv_i8_group(ks, head_dim, kq),
                          _pt, pt_stride, max_seq_len)
    else:
        kvq_attn(q, kq, vq, ks, vs, o, po, pl, kv_len_dev, batch_size, 1,
                 num_qo_heads, num_kv_heads, num_splits, sm_scale, head_dim,
                 _rm, window=window, page_table=_pt, pt_stride=pt_stride,
                 max_seq_len=max_seq_len)


def kvq_attn(q, kq, vq, ks, vs, o, po, pl, kv_len_dev, batch_size, q_len,
             num_qo_heads, num_kv_heads, num_splits, sm_scale, head_dim,
             row_map=None, window=0, page_table=None, pt_stride=0, max_seq_len=0):
    """Split-KV attention over quantized K/V (decode q_len=1, verify q_len>1).
    Symmetric int8/int8 without a window dispatches to the legacy fast kernel;
    every other combination (q6, int4, mixed precision, SWA ring) uses kvq.
    page_table selects unified-pool addressing (both dispatches)."""
    from exllamav2.ext import exllamav2_ext as ext_c
    _rm = row_map if row_map is not None else none_tensor
    _pt = page_table if page_table is not None else none_tensor
    if not window and not kv_quant_pair(kq, vq, ks, vs, head_dim):
        ext_c.int8_attn_fast(q, kq, vq, ks, vs, o, po, pl, kv_len_dev,
                             batch_size, q_len, num_qo_heads, num_kv_heads,
                             num_splits, sm_scale, head_dim, _rm,
                             kv_i8_group(ks, head_dim, kq),
                             _pt, pt_stride, max_seq_len)
    else:
        ext_c.kvq_attn(q, kq, vq,
                       ks if ks is not None else none_tensor,
                       vs if vs is not None else none_tensor,
                       o, po, pl, kv_len_dev, batch_size, q_len,
                       num_qo_heads, num_kv_heads, num_splits, sm_scale,
                       head_dim, _rm, window, _pt, pt_stride, max_seq_len)


class ExLlamaV2CacheBase:

    model = None
    max_seq_len: int
    batch_size: int

    current_seq_len: int

    key_states: list[torch.Tensor | None]
    value_states: list[torch.Tensor | None]
    key_scales: list[torch.Tensor | None]
    value_scales: list[torch.Tensor | None]
    num_key_value_heads: int
    num_hidden_layers: int
    head_dim: int

    dtype: torch.dtype
    weights_per_element_k: int
    weights_per_element_v: int
    has_scales: bool
    fixed_device: int | None


    def __init__(
        self,
        model: ExLlamaV2,
        batch_size: int,
        max_seq_len: int,
        dtype: torch.dtype,
        weights_per_element_k: int,
        weights_per_element_v: int,
        has_scales: bool,
        num_key_value_heads: int | None = None,
        fixed_device: int | None = None
    ):

        self.model = model
        self.max_seq_len = max_seq_len if max_seq_len != -1 else self.model.config.max_seq_len
        self.batch_size = batch_size
        self.dtype = dtype
        self.weights_per_element_k = weights_per_element_k
        self.weights_per_element_v = weights_per_element_v
        self.has_scales = has_scales

        self.key_states = []
        self.value_states = []
        self.key_scales = []
        self.value_scales = []

        self.num_key_value_heads = num_key_value_heads or self.model.config.num_key_value_heads
        self.num_hidden_layers = self.model.config.num_hidden_layers
        self.head_dim = self.model.config.head_dim

        self.current_seq_len = 0

        # Per-layer attention geometry.
        #
        # exl2 previously built one `shape_basic` from `config.head_dim` and reused it for every
        # layer. Gemma-4 mixes head_dim 256 (sliding) and 512 (global) in one model, so the shapes
        # must be per layer or the 512-dim layers index out of bounds / read garbage.
        # PLAN.md §2.2 / §8 trap 3.
        #
        # `shape_basic` is kept as the *uniform* shape for backwards compatibility with callers that
        # assume it; `layer_shapes` is the authoritative per-layer list.
        self.layer_head_dims: list[int] = []
        self.layer_num_kv_heads: list[int] = []
        self.layer_shapes_basic: list[tuple] = []
        self.layer_shapes_wk: list[tuple] = []
        self.layer_shapes_wv: list[tuple] = []
        self.layer_shapes_s: list[tuple] = []

        for i in range(self.num_hidden_layers):
            if num_key_value_heads is not None:
                # Explicit override (e.g. TP sharding): uniform across layers.
                hd = self.head_dim
                kvh = num_key_value_heads
            else:
                hd, _, kvh, _ = self.model.config.get_layer_attn_geometry(i)
            self.layer_head_dims.append(hd)
            self.layer_num_kv_heads.append(kvh)
            self.layer_shapes_basic.append((self.batch_size, self.max_seq_len, kvh, hd))
            self.layer_shapes_wk.append((self.batch_size, self.max_seq_len, kvh, hd // self.weights_per_element_k))
            self.layer_shapes_wv.append((self.batch_size, self.max_seq_len, kvh, hd // self.weights_per_element_v))
            self.layer_shapes_s.append((self.batch_size, self.max_seq_len, kvh, hd // 32))

        # Uniform shapes, retained for callers that still assume a single geometry. These describe
        # the *first* layer and are only correct for uniform-geometry models.
        self.shape_basic = self.layer_shapes_basic[0]
        self.shape_wk = self.layer_shapes_wk[0]
        self.shape_wv = self.layer_shapes_wv[0]
        self.shape_s = self.layer_shapes_s[0]

        self.q_block = 0
        self.fixed_device = fixed_device


    def create_state_tensors(
        self,
        copy_from: ExLlamaV2CacheBase | None,
        lazy = False
    ):
        assert copy_from is None or lazy == False, "Cannot use lazy cache initialization while copying"

        if copy_from:
            self.current_seq_len = copy_from.current_seq_len

        if not lazy:

            for i in range(self.num_hidden_layers):

                if copy_from is None:
                    device = self.model.cache_map.get(i, self.fixed_device)
                    p_key_states = torch.zeros(self.layer_shapes_wk[i], dtype = self.dtype, device = device).contiguous()
                    p_value_states = torch.zeros(self.layer_shapes_wv[i], dtype = self.dtype, device = device).contiguous()
                    if self.has_scales:
                        p_key_scales = torch.zeros(self.layer_shapes_s[i], dtype = torch.float16, device = device).contiguous()
                        p_value_scales = torch.zeros(self.layer_shapes_s[i], dtype = torch.float16, device = device).contiguous()
                else:
                    p_key_states = copy_from.key_states[i].clone()
                    p_value_states = copy_from.value_states[i].clone()
                    if self.has_scales:
                        p_key_scales = copy_from.key_scales[i].clone()
                        p_value_scales = copy_from.value_scales[i].clone()

                self.key_states.append(p_key_states)
                self.value_states.append(p_value_states)
                if self.has_scales:
                    self.key_scales.append(p_key_scales)
                    self.value_scales.append(p_value_scales)

        else:

            for i in range(self.num_hidden_layers):

                self.key_states.append(None)
                self.value_states.append(None)
                if self.has_scales:
                    self.key_scales.append(None)
                    self.value_scales.append(None)


    def update_cache_tensors(self):

        for k, v in self.model.cache_map.items():

            self.touch_device(v)

            if self.key_states[k] is not None:

                if str(self.key_states[k].device) == v: continue
                self.key_states[k] = None
                self.value_states[k] = None

            p_key_states = torch.zeros(self.layer_shapes_wk[k], dtype = self.dtype, device = v).contiguous()
            p_value_states = torch.zeros(self.layer_shapes_wv[k], dtype = self.dtype, device = v).contiguous()
            self.key_states[k] = p_key_states
            self.value_states[k] = p_value_states
            if self.has_scales:
                p_key_scales = torch.zeros(self.layer_shapes_s[k], dtype = torch.float16, device = v).contiguous()
                p_value_scales = torch.zeros(self.layer_shapes_s[k], dtype = torch.float16, device = v).contiguous()
                self.key_scales[k] = p_key_scales
                self.value_scales[k] = p_value_scales


    def roll_left(self):

        # NOTE: this is the *non-paged* full-cache roll. It must not be used for the SWA ring, which
        # needs a page-granular shift and its own position bookkeeping. PLAN.md §8 trap 15.
        for i in range(self.model.config.num_hidden_layers):

            self.key_states[i] = torch.roll(self.key_states[i], shifts = -1, dims = 2)
            self.value_states[i] = torch.roll(self.value_states[i], shifts = -1, dims = 2)

        self.current_seq_len -= 1


    def get_kv_state(
        self,
        layer_idx: int,
        batch_size: int,
        offset: int,
        width: int,
        page_size: int = 0,
        cache_seqlens: torch.Tensor | None = None,
        block_table: torch.Tensor | None = None
    ) -> (torch.Tensor, torch.Tensor):
        raise NotImplementedError


    def store_kv_state(
        self,
        layer_idx: int,
        batch_size: int,
        offset: int,
        width: int,
        page_size: int = 0,
        cache_seqlens: torch.Tensor | None = None,
        block_table: torch.Tensor | None = None
    ):
        raise NotImplementedError


    @torch.inference_mode
    def copy_states(
        self,
        target: ExLlamaV2CacheBase,
        from_column: int,
        from_columns: int,
        to_column: int,
        to_columns: int,
        from_row: int,
        from_rows: int,
        to_row: int,
        to_rows: int
    ):
        assert from_rows == 1
        assert from_columns == to_columns
        assert to_column + to_columns <= target.max_seq_len
        assert from_column + from_columns <= self.max_seq_len

        num_hidden_layers = self.model.config.num_hidden_layers

        tensors = [
            (self.key_states, target.key_states),
            (self.value_states, target.value_states),
        ]
        if self.has_scales:
            tensors += [
                (self.key_scales, target.key_scales),
                (self.value_scales, target.value_scales),
            ]

        for i in range(num_hidden_layers):
            for (src, dst) in tensors:
                src_view = src[i].narrow(0, from_row, from_rows).narrow(1, from_column, from_columns)
                dst_view = dst[i].narrow(0, to_row, to_rows).narrow(1, to_column, to_columns)
                if to_rows > 1:
                    src_view = src_view.expand_as(dst_view)
                dst_view.copy_(src_view, non_blocking = True)


    def touch_device(self, device):
        pass


    def all_tensors(self):
        raise NotImplementedError()


    def reset(self):
        self.current_seq_len = 0


class ExLlamaV2Cache(ExLlamaV2CacheBase):
    """
    FP16 cache
    """

    def __init__(
        self,
        model: ExLlamaV2,
        batch_size: int = 1,
        max_seq_len: int = -1,
        copy_from: ExLlamaV2Cache | None = None,
        lazy: bool = False,
        num_key_value_heads: int | None = None,
        fixed_device: int | None = None
    ):
        super().__init__(
            model,
            batch_size,
            max_seq_len,
            torch.half,
            1, 1,
            False,
            num_key_value_heads,
            fixed_device
        )

        self.create_state_tensors(copy_from, lazy)


    def get_kv_state(
        self,
        layer_idx: int,
        batch_size: int,
        offset: int,
        width: int,
        page_size: int = 0,
        cache_seqlens: torch.Tensor | None = None,
        block_table: torch.Tensor | None = None
    ) -> (torch.Tensor, torch.Tensor):

        return self.key_states[layer_idx], self.value_states[layer_idx]


    def store_kv_state(
        self,
        layer_idx: int,
        batch_size: int,
        offset: int,
        width: int,
        page_size: int = 0,
        cache_seqlens: torch.Tensor | None = None,
        block_table: torch.Tensor | None = None
    ):
        pass


    def footprint(self):

        fp = []
        for layer in self.key_states + self.value_states:
            dev = layer.device.index
            while len(fp) <= dev: fp.append(0)
            fp[dev] += layer.numel() * 2
        return fp


    def clone(self):

        new = ExLlamaV2Cache(self.model, self.batch_size, self.max_seq_len, self)
        return new


    def all_tensors(self):
        return self.key_states + self.value_states


class ExLlamaV2Cache_SWA(ExLlamaV2Cache):
    """
    FP16 cache with per-layer ring buffers for sliding-window attention layers.

    Without this, Gemma-4-31B allocates a full ``max_seq_len`` KV buffer for all 60 layers, including
    the 50 sliding layers that can only ever attend to the last 1024 tokens. At 256k context that is
    ~236 GB; with the ring it is ~22.5 GB. This is not an optimization, it is the difference between
    the model running and not running. PLAN.md §4.0.

    Ring size per sliding layer:

        kv_state_size = ceil((sliding_window + overp) / page_size) * page_size

    With page_size 128, sliding_window 1024, overp 256: ``ceil(1280/128)*128 = 1280`` tokens.

    Full-attention layers keep the ordinary full-length buffer. ``key_states`` / ``value_states`` are
    therefore a list of differently-shaped tensors, which is why the per-layer shapes in
    ``ExLlamaV2CacheBase`` matter.

    The ring is a *separate allocation* from the paged cache: it is per-layer same-size, whereas the
    page table is one table covering all layers. Do not try to fit it into ``allocated_pages``.
    PLAN.md §8 trap 16.

    Speculative-decoding rollback (``rewind`` / ``stash`` / ``unstash``) is deliberately NOT
    implemented: speculative decoding is hard-blocked (§5), so §4.4 rules it out of scope.
    """

    def __init__(
        self,
        model: ExLlamaV2,
        batch_size: int = 1,
        max_seq_len: int = -1,
        copy_from: ExLlamaV2Cache | None = None,
        lazy: bool = False,
        page_size: int = 128,
        fixed_device: int | None = None
    ):
        cfg = model.config

        self.page_size = page_size
        # Full-attention KV depth must be a whole number of pages: the graphed FI verify
        # wrappers guard depth % page == 0 and silently fall back to torch attention on
        # unaligned depths. The ring depth is already page-rounded below; round the full
        # depth here too (<= page-1 extra rows, negligible VRAM).
        if max_seq_len == -1:
            max_seq_len = cfg.max_seq_len
        max_seq_len = ((max_seq_len + page_size - 1) // page_size) * page_size
        self.sliding_window = cfg.sliding_window

        overp = cfg.sliding_window_overp
        if overp is None:
            # The ring must hold the sliding window PLUS a full prefill chunk: the chunk
            # loop shifts the ring so the new chunk fits, and after the shift the retained
            # prefix is ring - chunk. With overp < chunk that prefix is shorter than the
            # window, silently truncating SWA attention for the first (window - prefix)
            # rows of every chunk (chunk_size == ring was the worst case: NO prefix at
            # all). Default overp = max_input_len keeps the full window for every row at
            # the configured chunk size; model.forward additionally caps the chunk at
            # ring - window + 1 so an explicit small overp can never truncate.
            overp = max(2 * page_size, cfg.max_input_len)
        self.sliding_window_overp = overp

        # Ring size, rounded up to a whole number of pages. This is required: the shift must move a
        # whole number of pages or the block table silently points at the wrong slots.
        # PLAN.md §8 trap 13 / trap 17.
        raw = self.sliding_window + overp
        self.kv_state_size = ((raw + page_size - 1) // page_size) * page_size
        assert self.kv_state_size % page_size == 0, \
            f"kv_state_size {self.kv_state_size} must be a multiple of page_size {page_size}"

        # Allocate lazily: the base class would otherwise create a full max_seq_len buffer for
        # every layer, and only afterwards would the sliding layers' buffers be replaced by rings.
        # At 64k that transient peak is ~59 GB. `_allocate_rings()` below creates the rings, and
        # `create_state_tensors()` is called afterwards for the full-attention layers only.
        super().__init__(
            model,
            batch_size,
            max_seq_len,
            copy_from,
            True,
            None,
            fixed_device,
        )

        # Replace the sliding layers' full-length buffers with rings.
        self.is_swa_layer: list[bool] = []
        for i in range(self.num_hidden_layers):
            _, _, _, is_full = cfg.get_layer_attn_geometry(i)
            self.is_swa_layer.append(not is_full and self.sliding_window > 0)

        # BUG 94: absolute position of the ring's first slot. The streaming/TP path
        # (model.forward chunk loop + forward_tp_old) shifts the ring by this amount
        # so a chunk that would overflow it is shifted first, mirroring the paged
        # generator's window_beg protocol. Zero at construction and on reset.
        self.window_beg = 0

        # Quantized KV PRIMARY: symmetric per-group quantization is the ONLY
        # full-depth KV storage for a quantized side -- no fp16 copy is kept
        # alongside (the old "shadow" design added +50% KV VRAM; primary halves
        # it). fp16 full-depth buffers exist only as transient PREFILL staging
        # (begin/end_prefill_staging): prefill attention kernels read fp16, each
        # chunk is quantized into the primary as it lands, and the staging is
        # freed when prefill ends. Decode/verify read the quantized storage
        # directly. K and V are resolved INDEPENDENTLY, and the sliding-window
        # rings have their own setting separate from the full-attention layers.
        # `int8_shadow` is kept as an alias -- existing presence checks gate on it.
        self.kv_i8: dict = {}
        self.kv_bits: dict = {}
        # layer -> (K is persistent fp16 storage, V is persistent fp16 storage).
        # A quantized side's fp16 buffer is transient prefill staging instead.
        self._kv_persist: dict = {}

        _legacy_i8 = os.environ.get("EXL2_KV_INT8", "0") != "0"
        _full, _swa = kv_resolve_modes("EXL2_KV", "EXL2_KV_SWA", _legacy_i8)
        _quant = (_full != (16, 16)) or (_swa != (16, 16))
        if _quant and getattr(cfg, "attn_logit_softcapping", None):
            # The quantized attention kernels do not apply logit softcapping.
            print("[kv-q] quantized KV ignored: model uses attn_logit_softcapping", flush=True)
            _full = _swa = (16, 16)
        if _quant:
            # The fused (non-per-layer-geometry) TP attention kernel reads fp16 KV
            # directly; quantized dispatch lives in forward_tp_old. Models that
            # take the fused path (uniform hd 256/512, no qk_norm, no per-layer
            # geometry) cannot use quantized KV; everything else (Gemma-4 per-layer,
            # Mistral/Llama/Qwen3 hd128 on forward_tp_old) can.
            _per_layer_geo = bool(getattr(cfg.arch.lm, "tp_per_layer_geometry", False))
            _fused_fp16 = (not _per_layer_geo and cfg.head_dim in (256, 512)
                           and not cfg.use_qk_norm)
            if _fused_fp16:
                print("[kv-q] quantized KV ignored: fused fp16 TP attention path", flush=True)
                _full = _swa = (16, 16)

        self.kv_modes_full = _full
        self.kv_modes_swa = _swa
        self.int8_primary = (_full != (16, 16))
        self.int8_shadow = self.int8_primary
        self.swa_quant = (_swa != (16, 16))

        _bad_hd = {self.layer_head_dims[i] for i in range(self.num_hidden_layers)
                   if self.layer_num_kv_heads[i] > 0}
        _bad_hd -= {64, 128, 256, 512}
        if _bad_hd and (_quant):
            print(f"[kv-q] layers with head_dim {sorted(_bad_hd)} stay fp16 "
                  f"(quantized KV kernels serve hd 64/128/256/512)", flush=True)
        if _full != (16, 16) or _swa != (16, 16):
            _nm = {16: "fp16", 8: "int8", 6: "q6", 4: "int4"}
            print(f"[kv-q] full layers K={_nm[_full[0]]} V={_nm[_full[1]]}; "
                  f"SWA layers K={_nm[_swa[0]]} V={_nm[_swa[1]]}", flush=True)
            _g = int(os.environ.get("EXL2_KV_INT8_GROUP", "0"))
            if _g > 0 and 8 in _full + _swa:
                print(f"[kv-q] int8 per-group scales: EXL2_KV_INT8_GROUP={_g}", flush=True)
            _gq = int(os.environ.get("EXL2_KV_Q_GROUP", "32"))
            if _gq > 0 and (6 in _full + _swa or 4 in _full + _swa):
                _qm = "/".join(sorted({_nm[b] for b in _full + _swa if b in (4, 6)}))
                print(f"[kv-q] {_qm} per-group scales: EXL2_KV_Q_GROUP={_gq}", flush=True)

        # Per-row count of valid fp16 staging rows (prefill bookkeeping).
        self._i8_stage_fill = [0] * batch_size
        self._i8_stage_rows: set = set()
        # Per-row fp16 staging (multi-batch): row -> {layer_idx: (1, depth, kvh, hd)}.
        # Prefill is serialized per slot, so staging only the rows actually prefilling
        # (instead of a full batch-width buffer) cuts the dominant deep-context
        # transient ~B-fold. The row view hands each row's tensor straight to the
        # eager attention (same (1, depth, ...) shape it already narrows to).
        self._i8_stage_k: dict = {}
        self._i8_stage_v: dict = {}
        # Lazy per-layer staging (EXL2_KV_LAZY_STAGING, default ON): materialize
        # one full layer's fp16 prefix at a time instead of all layers upfront.
        self._lazy_staging = os.environ.get("EXL2_KV_LAZY_STAGING", "1") != "0"
        self._i8_stage_depth: dict = {}
        # Rows whose quantized SWA rings have been restored into fp16 staging this
        # prefill phase (the ring is restored whole, once per allocation).
        self._swa_stage_done: set = set()

        if not lazy:
            self._allocate_rings()
            # Now allocate the full-length buffers for the non-sliding layers only.
            self._allocate_full_attention()

    def _layer_kv_bits(self, i: int) -> tuple:
        """Resolved (k_bits, v_bits) for one layer, after the head-dim gate."""
        if self.layer_num_kv_heads[i] <= 0:
            return (16, 16)
        if self.layer_head_dims[i] not in (64, 128, 256, 512):
            return (16, 16)
        return self.kv_modes_swa if self.is_swa_layer[i] else self.kv_modes_full

    def _alloc_quant_layer(self, i: int, depth: int, device):
        """Allocate one layer's per-side KV storage at `depth`. A fp16 side is
        persistent storage (also published as key_states/value_states); a
        quantized side is the primary, with fp16 staging created on demand.
        Allocated at load and NEVER reallocated: CUDA graphs bake these addresses."""
        kb, vb = self.kv_bits[i]
        kvh = self.layer_num_kv_heads[i]
        hd = self.layer_head_dims[i]
        kq = torch.zeros(kv_storage_shape(self.batch_size, depth, kvh, hd, kb),
                         dtype = kv_storage_dtype(kb), device = device).contiguous()
        vq = torch.zeros(kv_storage_shape(self.batch_size, depth, kvh, hd, vb),
                         dtype = kv_storage_dtype(vb), device = device).contiguous()
        kss = kv_scale_shape(self.batch_size, depth, kvh, hd, kb)
        vss = kv_scale_shape(self.batch_size, depth, kvh, hd, vb)
        ks = torch.zeros(kss, dtype = torch.half, device = device).contiguous() if kss else None
        vs = torch.zeros(vss, dtype = torch.half, device = device).contiguous() if vss else None
        self.kv_i8[i] = (kq, vq, ks, vs)
        self._kv_persist[i] = (kb == 16, vb == 16)
        if kb == 16:
            self.key_states[i] = kq
        if vb == 16:
            self.value_states[i] = vq

    def _stage_sides(self, i: int) -> tuple:
        """(stage_k, stage_v): which sides of layer i need transient fp16 staging."""
        pk, pv = self._kv_persist.get(i, (True, True))
        return (not pk, not pv)

    def _allocate_int8_shadow(self):
        """Quantized PRIMARY tensors for the full-attention layers. K and V are
        allocated independently at their own precision. Allocated at load and
        NEVER reallocated: CUDA graphs bake these addresses."""
        for i in range(self.num_hidden_layers):
            if self.is_swa_layer[i] or self.layer_num_kv_heads[i] <= 0:
                continue
            bits = self._layer_kv_bits(i)
            if bits == (16, 16):
                continue
            self.kv_bits[i] = bits
            device = self.model.cache_map.get(i, self.fixed_device)
            depth = self.layer_shapes_wk[i][1]
            self._alloc_quant_layer(i, depth, device)

    # ------------------------------------------------------------------ INT8-primary
    # fp16 prefill staging. The full-depth fp16 buffers live ONLY between
    # begin_prefill_staging and end_prefill_staging; every committed chunk is
    # quantized into kv_i8 by the attention write path, so the INT8 primary is
    # always consistent with the staging content at chunk boundaries.

    def _staging_active(self) -> bool:
        return bool(getattr(self, "int8_primary", False) or getattr(self, "swa_quant", False))

    def _stage_depth(self, i: int, depth: int) -> int:
        """Staging depth for one layer: the ring depth for sliding layers (the
        ring is a fixed-size window, never the full context), else the requested
        full-attention depth."""
        return self.kv_state_size if self.is_swa_layer[i] else depth

    def _stage_dequant(self, i: int, r: int, fill: int, seq: int, kdst, vdst):
        """Restore staging rows [fill, seq) of layer i from the quantized primary.
        A persistent fp16 side is its own source (the kernel's bits=16 path is a
        straight copy), so mixed-precision layers restore only the quantized side
        in practice."""
        ki, vi, ks, vs = self.kv_i8[i]
        kvh = self.layer_num_kv_heads[i]
        hd = self.layer_head_dims[i]
        kvq_dequant(ki[r], vi[r],
                    ks[r] if ks is not None else None,
                    vs[r] if vs is not None else None,
                    kdst, vdst, fill, seq - fill, kvh, hd)

    def invalidate_swa_staging(self):
        """The quantized SWA primary was rewritten underneath any live fp16
        staging ring (prompt-boundary ring restore, offload restore, row clone).
        Drop the restored-once marker and refresh every live staging ring, so a
        prefill chunk cannot attend the ring's PREVIOUS content. No-op when the
        SWA rings are fp16 (they are their own staging) or nothing is staged."""
        if not getattr(self, "swa_quant", False):
            return
        self._swa_stage_done.clear()
        depth = self.kv_state_size
        with torch.inference_mode():
            for i in range(self.num_hidden_layers):
                if not self.is_swa_layer[i] or i not in self.kv_i8:
                    continue
                stage_k, stage_v = self._stage_sides(i)
                if not (stage_k or stage_v):
                    continue
                kb, vb = self.key_states[i], self.value_states[i]
                if kb is not None and vb is not None and kb.shape[1] >= depth:
                    for r in range(self.batch_size):
                        self._stage_dequant(i, r, 0, depth, kb[r], vb[r])
                for r, sk in self._i8_stage_k.items():
                    sv = self._i8_stage_v.get(r, {})
                    if i in sk and i in sv:
                        self._stage_dequant(i, r, 0, depth, sk[i][0], sv[i][0])

    def begin_prefill_staging(self, needed: int, row: int | None = None,
                              rows: list | None = None):
        """Allocate (or grow) the fp16 prefill staging for the quantized sides and
        fill the prefix [0, current_seq_len) of the prefilled row(s) from the
        primary (continuation prefill). `needed` = past_len + prompt_len (the
        depth this prefill will reach); staging is page-rounded and grow-only
        within a prefill phase, so short prompts never pay full-depth VRAM.
        Sliding-window rings are restored whole (they are small and their valid
        frontier moves with every ring shift)."""
        if not self._staging_active():
            return
        page = self.page_size
        # Coarse allocation grid: round the staging depth to a large stride so
        # consecutive continuation prefills (past_len grows every turn) REUSE the
        # same freed buffer instead of allocating a strictly-larger block each turn.
        # The 128-token page grid produced a ladder of distinct sizes the caching
        # allocator could not reuse -> reserved VRAM ratcheted toward an OOM over a
        # long multi-turn session while live tensors stayed flat (fragmentation).
        grid = max(page, 4096)
        depth = ((max(needed, page) + grid - 1) // grid) * grid
        depth = min(depth, self.max_seq_len)
        # Explicit row = the batch scheduler's per-slot staging: allocate ONLY this
        # row's fp16 buffer (width 1), not a full batch-width tensor. Prefill is
        # serialized per slot, so this cuts the deep-context transient ~B-fold.
        if row is not None:
            self._begin_prefill_staging_row(row, depth)
            return
        # Batched prefill (row=None) with the prefilling rows supplied: reuse the
        # serial path's PER-ROW lazy staging -- each row's full layers materialize one
        # at a time on demand in the attention write path (_stage_layer_lazy), exactly
        # like a serial prefill. The old whole-cache batch-width allocation staged every
        # full layer for ALL batch rows at once (~num_full_layers * batch_size * depth
        # fp16), which OOMs deep batched prefills on a tightly-packed TP rig even though
        # the identical job prefills fine serially. Per-row lazy keeps the transient at
        # serial levels; SWA rings are restored per row by the same helper.
        if rows is not None and self._lazy_staging:
            for _r in rows:
                self._begin_prefill_staging_row(_r, depth)
            return
        # row=None is the scalar (batch-1 logical) path: row 0, current_seq_len.
        rows = set([0])
        _devs = set()
        _grew = False
        with torch.inference_mode():
            for i in range(self.num_hidden_layers):
                if i not in self.kv_i8:
                    continue
                stage_k, stage_v = self._stage_sides(i)
                if not (stage_k or stage_v):
                    continue
                _devs.add(self.kv_i8[i][0].device.index)
                idepth = self._stage_depth(i, depth)
                device = self.model.cache_map.get(i, self.fixed_device)
                kvh = self.layer_num_kv_heads[i]
                hd = self.layer_head_dims[i]
                shape = (self.batch_size, idepth, kvh, hd)
                _fresh = False
                if stage_k:
                    cur = self.key_states[i]
                    if cur is None or cur.shape[1] < idepth:
                        _grew = True
                        _fresh = True
                        self.key_states[i] = torch.zeros(shape, dtype = self.dtype, device = device).contiguous()
                if stage_v:
                    cur = self.value_states[i]
                    if cur is None or cur.shape[1] < idepth:
                        _grew = True
                        _fresh = True
                        self.value_states[i] = torch.zeros(shape, dtype = self.dtype, device = device).contiguous()
                if _fresh and not self.is_swa_layer[i]:
                    # Fresh buffer: EVERY active staging row lost its fp16 content;
                    # the primary (committed per chunk) is the authoritative prefix
                    # source -- restore all of them, not just this call's row (a
                    # nested short-prompt prefill may grow the buffer mid-way
                    # through another row's long prefill).
                    self._i8_stage_fill = [0] * self.batch_size
                    rows |= self._i8_stage_rows
                if self.is_swa_layer[i]:
                    # Ring: restore the whole window once per staging allocation.
                    # Its valid frontier moves with every shift, and the staging
                    # ring shifts alongside the primary (shift_ring).
                    if _fresh or 0 not in self._swa_stage_done:
                        self._stage_dequant(i, 0, 0, idepth,
                                            self.key_states[i][0], self.value_states[i][0])
                        self._swa_stage_done.add(0)
                    self._i8_stage_rows.add(0)
                    continue
                for r in rows:
                    seq = self.current_seq_len
                    seq = min(seq, idepth)
                    fill = self._i8_stage_fill[r]
                    if seq > fill:
                        self._stage_dequant(i, r, fill, seq,
                                            self.key_states[i][r, fill:seq],
                                            self.value_states[i][r, fill:seq])
                    self._i8_stage_fill[r] = max(fill, seq)
                    self._i8_stage_rows.add(r)
        # The dequant runs on each device's CURRENT stream; the prefill attention
        # runs on the TP streams. Sync every affected device so no TP-stream read
        # races the dequant (eager-only path; cheap against a prefill).
        for _d in _devs:
            torch.cuda.synchronize(_d)
        # A grow freed the previous (smaller) staging tier. Return those blocks to
        # the driver: the caching allocator otherwise holds every distinct tier of
        # the grow-only depth ladder as reserved-but-unallocated, and reserved
        # ratchets with the deepest context seen until OOM (live tensors flat).
        # Prefill-only path -- never runs in the decode/graph hot loop.
        if _grew:
            for _d in _devs:
                with torch.cuda.device(_d):
                    torch.cuda.empty_cache()

    def _begin_prefill_staging_row(self, row: int, depth: int):
        """Allocate/grow ONE row's fp16 staging (width 1) and dequant-fill its
        committed prefix from the primary. Independent per row: a grow only
        re-fills this row, never disturbing another slot's active staging.
        A persistent fp16 side (mixed precision) uses a row view of its storage
        instead of a staging allocation."""
        sk = self._i8_stage_k.setdefault(row, {})
        sv = self._i8_stage_v.setdefault(row, {})
        _devs = set()
        _grew = False
        if self._lazy_staging:
            # Record the depth cap; full layers materialize one at a time in
            # _RowCacheView.get_kv_state. Clear any stale prefix (rewind/restore).
            self._i8_stage_depth[row] = depth
            self._i8_stage_k[row] = {}
            self._i8_stage_v[row] = {}
            self._i8_stage_rows.add(row)
            self._i8_stage_fill[row] = 0
            if not any(self.is_swa_layer):
                return
        # An external rewind (prompt-boundary restore / overshoot trim / clone)
        # moves seq_lens BELOW the staged fill marker. The staged fp16 prefix may
        # then predate the row rewrite, so the fill marker is no longer a valid
        # "already dequantized" watermark: re-dequantize every layer's prefix from
        # the authoritative primary instead of attending stale staging.
        _rewound = self.seq_lens[row] < (
            self._i8_stage_fill[row] if row < len(self._i8_stage_fill) else 0)
        with torch.inference_mode():
            for i in range(self.num_hidden_layers):
                if i not in self.kv_i8:
                    continue
                if self._lazy_staging and not self.is_swa_layer[i]:
                    continue
                stage_k, stage_v = self._stage_sides(i)
                if not (stage_k or stage_v):
                    continue
                _devs.add(self.kv_i8[i][0].device.index)
                idepth = self._stage_depth(i, depth)
                device = self.model.cache_map.get(i, self.fixed_device)
                kvh = self.layer_num_kv_heads[i]
                hd = self.layer_head_dims[i]
                shape = (1, idepth, kvh, hd)
                _fresh = False
                if stage_k:
                    cur = sk.get(i)
                    if cur is None or cur.shape[1] < idepth:
                        _grew = True
                        _fresh = True
                        sk[i] = torch.zeros(shape, dtype = self.dtype, device = device).contiguous()
                else:
                    sk[i] = self.key_states[i][row:row + 1]
                if stage_v:
                    cur = sv.get(i)
                    if cur is None or cur.shape[1] < idepth:
                        _grew = True
                        _fresh = True
                        sv[i] = torch.zeros(shape, dtype = self.dtype, device = device).contiguous()
                else:
                    sv[i] = self.value_states[i][row:row + 1]
                if self.is_swa_layer[i]:
                    if _fresh or row not in self._swa_stage_done:
                        self._stage_dequant(i, row, 0, idepth, sk[i][0], sv[i][0])
                        self._swa_stage_done.add(row)
                    self._i8_stage_rows.add(row)
                    continue
                if _fresh:
                    # Fresh buffer lost this row's fp16 content; the primary is the
                    # authoritative prefix source -- re-dequant from 0.
                    self._i8_stage_fill[row] = 0
                seq = min(self.seq_lens[row], idepth)
                fill = 0 if _rewound else self._i8_stage_fill[row]
                if seq > fill:
                    self._stage_dequant(i, row, fill, seq,
                                        sk[i][0, fill:seq], sv[i][0, fill:seq])
                self._i8_stage_fill[row] = max(fill, seq)
                self._i8_stage_rows.add(row)
        for _d in _devs:
            torch.cuda.synchronize(_d)
        # Return the freed smaller tier to the driver (reserved-ratchet guard).
        if _grew:
            for _d in _devs:
                with torch.cuda.device(_d):
                    torch.cuda.empty_cache()

    def _stage_layer_lazy(self, row, i):
        _lazy_stage_layer(self, row, i, self._stage_dequant)

    def end_prefill_staging(self, row: int | None = None):
        """Release the fp16 staging once no row is prefilling. The quantized
        primary already holds every committed row (per-chunk quantize), so this is
        a pure free -- steady-state KV VRAM is quantized-only. Persistent fp16
        sides (mixed precision) are storage and are NEVER freed here."""
        if not self._staging_active():
            return
        if row is not None:
            # Per-row staging: free just this row's buffers (other slots keep theirs).
            self._i8_stage_rows.discard(row)
            self._i8_stage_k.pop(row, None)
            self._i8_stage_v.pop(row, None)
            self._i8_stage_depth.pop(row, None)
            self._swa_stage_done.discard(row)
            self._i8_stage_fill[row] = 0
            for _d in {t[0].device.index for t in self.kv_i8.values()}:
                with torch.cuda.device(_d):
                    torch.cuda.empty_cache()
            return
        else:
            self._i8_stage_rows.clear()
            # Whole-cache free (reset / close): drop every per-row staging buffer too.
            self._i8_stage_k.clear()
            self._i8_stage_v.clear()
        self._swa_stage_done.clear()
        _devs = {t[0].device.index for t in self.kv_i8.values()}
        with torch.inference_mode():
            for i in range(self.num_hidden_layers):
                if i not in self.kv_i8:
                    continue
                stage_k, stage_v = self._stage_sides(i)
                if stage_k:
                    self.key_states[i] = None
                if stage_v:
                    self.value_states[i] = None
        self._i8_stage_fill = [0] * self.batch_size
        # Last staging row done: the full-depth fp16 buffers are freed. Return them
        # to the driver so the next prefill re-allocates at ITS depth instead of
        # stacking another tier on top of the held ladder (reserved ratchet -> OOM
        # under continuous heavy load, e.g. LoRA + cache-miss re-prefills).
        for _d in _devs:
            with torch.cuda.device(_d):
                torch.cuda.empty_cache()

    def i8_staging_active(self, row: int | None = None) -> bool:
        if not self._staging_active():
            return False
        if row is not None:
            return row in self._i8_stage_rows
        return bool(self._i8_stage_rows)

    def get_kv_i8(self, layer_idx: int):
        """Per-device quantized primary tensors for one layer: a list aligned with
        the TP split (one element per rank cache). None when the layer has no
        quantized storage (fp16 mode). Each side carries its own precision."""
        return [self.kv_i8.get(layer_idx)]

    def note_i8_fill(self, row: int, end: int):
        """The attention write path quantized staging rows [.., end) into the
        primary -- advance the row's valid fp16 staging frontier."""
        if self._staging_active() and end > self._i8_stage_fill[row]:
            self._i8_stage_fill[row] = end

    def _allocate_rings(self):

        for i in range(self.num_hidden_layers):
            if not self.is_swa_layer[i]:
                continue

            device = self.model.cache_map.get(i, self.fixed_device)
            bits = self._layer_kv_bits(i)
            if bits != (16, 16):
                # Quantized ring: the packed stripe IS the storage. A fp16 side
                # is published as key_states/value_states; a quantized side's
                # fp16 ring exists only as transient prefill staging.
                self.kv_bits[i] = bits
                self._alloc_quant_layer(i, self.kv_state_size, device)
                continue

            kvh = self.layer_num_kv_heads[i]
            hd = self.layer_head_dims[i]

            self.key_states[i] = torch.zeros(
                (self.batch_size, self.kv_state_size, kvh, hd),
                dtype = self.dtype, device = device
            ).contiguous()
            self.value_states[i] = torch.zeros(
                (self.batch_size, self.kv_state_size, kvh, hd),
                dtype = self.dtype, device = device
            ).contiguous()

    def update_cache_tensors(self):
        """
        Lazy/autosplit allocation: the base implementation allocates full-depth buffers
        for every layer, which defeats the ring (and crashes shift_ring, whose copy
        shapes assume ring-depth buffers). Allocate rings for sliding layers and
        full-length buffers for the rest, mirroring _allocate_rings/_allocate_full_attention.
        """

        for k, v in self.model.cache_map.items():

            self.touch_device(v)

            if self.key_states[k] is not None:
                if str(self.key_states[k].device) == v:
                    continue
                self.key_states[k] = None
                self.value_states[k] = None

            bits = self._layer_kv_bits(k)
            if bits != (16, 16):
                # Quantized primary: the packed tensors ARE the storage. Keep
                # existing ones (graph-baked addresses) unless the layer moved.
                if k in self.kv_i8 and str(self.kv_i8[k][0].device) == str(v):
                    continue
                depth = self.kv_state_size if self.is_swa_layer[k] \
                    else self.layer_shapes_wk[k][1]
                self.kv_bits[k] = bits
                self._alloc_quant_layer(k, depth, v)
            elif self.is_swa_layer[k]:
                kvh = self.layer_num_kv_heads[k]
                hd = self.layer_head_dims[k]
                self.key_states[k] = torch.zeros(
                    (self.batch_size, self.kv_state_size, kvh, hd),
                    dtype = self.dtype, device = v
                ).contiguous()
                self.value_states[k] = torch.zeros(
                    (self.batch_size, self.kv_state_size, kvh, hd),
                    dtype = self.dtype, device = v
                ).contiguous()
            else:
                self.key_states[k] = torch.zeros(
                    self.layer_shapes_wk[k], dtype = self.dtype, device = v
                ).contiguous()
                self.value_states[k] = torch.zeros(
                    self.layer_shapes_wv[k], dtype = self.dtype, device = v
                ).contiguous()

    def _allocate_full_attention(self):
        """Allocate full-length KV storage for the non-sliding layers only.
        INT8-primary mode: the INT8 tensors ARE the storage (fp16 stays None
        until prefill staging); fp16 mode: full-depth fp16 buffers as before."""
        if getattr(self, "int8_primary", False) or getattr(self, "swa_quant", False):
            self._allocate_int8_shadow()
        for i in range(self.num_hidden_layers):
            if self.is_swa_layer[i]:
                continue
            if i in self.kv_i8:
                # Quantized primary (or a mixed layer whose fp16 side was already
                # published by _alloc_quant_layer).
                continue
            device = self.model.cache_map.get(i, self.fixed_device)
            kvh = self.layer_num_kv_heads[i]
            hd = self.layer_head_dims[i]
            self.key_states[i] = torch.zeros(
                self.layer_shapes_wk[i], dtype = self.dtype, device = device
            ).contiguous()
            self.value_states[i] = torch.zeros(
                self.layer_shapes_wv[i], dtype = self.dtype, device = device
            ).contiguous()

    def all_tensors(self):
        ts = [t for t in self.key_states + self.value_states if t is not None]
        seen = {id(t) for t in ts}
        for pair in self.kv_i8.values():
            for t in pair:
                if t is not None and id(t) not in seen:
                    seen.add(id(t))
                    ts.append(t)
        return ts

    def reset(self):
        self.current_seq_len = 0
        self.window_beg = 0
        if self._staging_active():
            self.end_prefill_staging()

    def ring_size(self, layer_idx: int) -> int:
        """Number of tokens the ring for this layer can hold (0 for full-attention layers)."""
        return self.kv_state_size if self.is_swa_layer[layer_idx] else 0

    def _ring_shift_tensors(self, layer_idx: int) -> list:
        """Every tensor that participates in a ring shift: the quantized primary
        (packed stripes + scales) and any fp16 staging ring. A persistent fp16
        side IS the primary tensor, so it is listed only once. Packing lives on
        the last dim, so a token-axis shift is a plain copy at any precision."""
        out = []
        pair = self.kv_i8.get(layer_idx)
        if pair is not None:
            out += [t for t in pair if t is not None]
        k, v = self.key_states[layer_idx], self.value_states[layer_idx]
        if k is not None and (pair is None or k is not pair[0]):
            out.append(k)
        if v is not None and (pair is None or v is not pair[1]):
            out.append(v)
        return out

    @torch.inference_mode()
    def shift_ring(self, layer_idx: int, shift_tokens: int):
        """
        Shift the ring left by ``shift_tokens``, which MUST be a whole number of pages.

        Mirrors ``_decode_state_prep`` in ``exllamav3/modules/sliding_attn.py:929-941``.

        Shifting by a non-page-aligned token count makes the block table point at the wrong slots and
        degrades output gradually rather than failing loudly, so this asserts.
        PLAN.md §8 trap 13.
        """

        assert self.is_swa_layer[layer_idx], f"Layer {layer_idx} is not a sliding layer"
        assert shift_tokens > 0, "shift_tokens must be positive"
        assert shift_tokens % self.page_size == 0, \
            f"Ring shift must be a whole number of pages, got {shift_tokens} tokens " \
            f"with page_size {self.page_size}"
        assert shift_tokens < self.kv_state_size, \
            f"Cannot shift the ring by {shift_tokens} of {self.kv_state_size} tokens"

        n = self.kv_state_size
        for t in self._ring_shift_tensors(layer_idx):
            t[:, :n - shift_tokens].copy_(t[:, shift_tokens:].clone())

    @torch.inference_mode()
    def shift_ring_row(self, layer_idx: int, row: int, shift_tokens: int):
        """Multi-batch: shift ONE sequence's ring (batch row ``row``) left by a whole
        number of pages. Same contract as shift_ring, scoped to a single row so slots
        at different sequence lengths shift independently. Every TP rank computes the
        same per-row shift from the shared (seq_lens, window_begs) bookkeeping, so the
        rings stay in lockstep with no cross-rank communication (BUG 94 protocol)."""

        assert self.is_swa_layer[layer_idx], f"Layer {layer_idx} is not a sliding layer"
        assert shift_tokens > 0, "shift_tokens must be positive"
        assert shift_tokens % self.page_size == 0, \
            f"Ring shift must be a whole number of pages, got {shift_tokens} tokens " \
            f"with page_size {self.page_size}"
        assert shift_tokens < self.kv_state_size, \
            f"Cannot shift the ring by {shift_tokens} of {self.kv_state_size} tokens"

        n = self.kv_state_size
        from exllamav2 import crash_debug as _cd
        _cd.crumb("ring-shift", "L%s row=%s shift=%s ring=%s seq=%s wb=%s"
                  % (layer_idx, row, shift_tokens, n, self.seq_lens[row], self.window_begs[row]))
        for t in self._ring_shift_tensors(layer_idx):
            t = t[row]
            t[:n - shift_tokens].copy_(t[shift_tokens:].clone())

    @torch.inference_mode()
    def reset_rings(self):
        """Clear every ring. Called on sequence reset. PLAN.md §4.3 Phase 3E item 3."""
        for i in range(self.num_hidden_layers):
            if not self.is_swa_layer[i]:
                continue
            for t in self._ring_shift_tensors(i):
                t.zero_()

    def footprint(self):

        # Sum actual per-layer tensor sizes rather than assuming a uniform shape.
        # PLAN.md §4.3 Phase 3A item 3.
        fp = []
        for layer in self.all_tensors():
            dev = layer.device.index
            while len(fp) <= dev: fp.append(0)
            fp[dev] += layer.numel() * layer.element_size()
        return fp

    def clone(self):
        return ExLlamaV2Cache_SWA(
            self.model,
            self.batch_size,
            self.max_seq_len,
            self,
            page_size = self.page_size,
        )

    def roll_left(self):
        """
        Full-cache roll for the non-paged path. SWA layers are rolled by one token like the rest, but
        the paged path must NOT use this for the ring: the ring needs a page-granular shift and its own
        position bookkeeping. PLAN.md §8 trap 15.

        In-place on every storage tensor (packed primary, scales, fp16 staging):
        replacing a quantized primary would free an address a captured graph baked.
        """
        for i in range(self.num_hidden_layers):
            for t in self._ring_shift_tensors(i):
                t.copy_(torch.roll(t, shifts = -1, dims = 1))
        self.current_seq_len -= 1


class ExLlamaV2Cache_Hybrid(ExLlamaV2Cache):
    """
    Cache for hybrid linear-attention backbones (Qwen3.5 / Qwen3.8, newplan.md P6).

    Full-attention layers keep ordinary FP16 K/V. Linear-attention (gated delta
    net) layers have NO K/V; they carry a depthwise short-conv state (last K-1
    raw inputs per channel, fp16) and a per-value-head recurrent state (fp32),
    plus a one-deep backup of both for the single-token rewind protocol (token
    healing / speculative rejection). The backup is stashed before the last
    token of every forward; rewinding current_seq_len to gdn_backup_pos restores
    it on the next forward (see gdn.py::_local_state).

    Recurrent state is destructive, so arbitrary truncation below the snapshot
    is not possible: prompt-cache reuse must extend the cached lineage or fully
    reset (the fork generator's non-MP path always resets).

    gdn_v_range: (a, b) value-head slice owned by this cache in MP rank-local
    mode; None allocates the full head set (single-GPU, or per-device caches in
    single-process TP where each device slices its own range at forward time).
    """

    def __init__(
        self,
        model: ExLlamaV2,
        batch_size: int = 1,
        max_seq_len: int = -1,
        copy_from: ExLlamaV2Cache | None = None,
        lazy: bool = False,
        num_key_value_heads: int | None = None,
        fixed_device: int | None = None,
        gdn_v_range: tuple | None = None,
    ):
        self.gdn_v_range = gdn_v_range
        self.gdn_conv_states = []
        self.gdn_ssm_states = []
        self.gdn_conv_backup = []
        self.gdn_ssm_backup = []
        # Per-layer backup position (dict layer_idx -> pos). MUST be per-layer:
        # a cache-wide scalar makes layer N's decode see layer N-1's just-stashed
        # position and wrongly restore its pre-step backup (state one token behind).
        self.gdn_backup_pos = {}
        # MTP verify staging (newplan.md P6). When gdn_staging is set, a multi-token
        # forward records its per-token scan inputs + conv history + a base-state
        # snapshot so gdn_rewind_to() can restore the state to any accepted prefix.
        self.gdn_staging = False
        self.gdn_stage_start = -1
        self.gdn_stage_len = 0
        self.gdn_stage = {}
        # INT8-primary KV for the full-attention layers (opt-in EXL2_KV_INT8).
        # Set BEFORE super().__init__: create_state_tensors reads int8_primary to
        # decide fp16 vs INT8 storage. The hybrid full-attn layers carry qk_norm,
        # so attn.py dispatches them through forward_tp_old (the INT8-capable
        # per-layer path), NOT the fused fp16 kernel -- no tp_per_layer_geometry
        # requirement. GDN layers have no KV (kv_heads 0) and are skipped.
        self.page_size = 128
        self.int8_primary = os.environ.get("EXL2_KV_INT8", "0") != "0"
        if self.int8_primary and getattr(model.config, "attn_logit_softcapping", None):
            print("[kv-i8] EXL2_KV_INT8 ignored: model uses attn_logit_softcapping", flush=True)
            self.int8_primary = False
        self.int8_shadow = self.int8_primary
        if self.int8_primary and int(os.environ.get("EXL2_KV_INT8_GROUP", "0")) > 0:
            print(f"[kv-i8] per-group KV scales: EXL2_KV_INT8_GROUP="
                  f"{os.environ.get('EXL2_KV_INT8_GROUP')} (applied per layer where it "
                  f"divides head_dim)", flush=True)
        self.kv_i8: dict = {}
        super().__init__(model, batch_size, max_seq_len, copy_from, lazy,
                         num_key_value_heads, fixed_device)
        # No sliding layers in the hybrid backbone; the INT8 staging loops gate on
        # is_swa_layer / kv_i8 membership, so GDN layers (absent from kv_i8) skip.
        self.is_swa_layer = [False] * self.num_hidden_layers
        self._i8_stage_fill = [0] * self.batch_size
        self._i8_stage_rows: set = set()
        self._i8_stage_k: dict = {}
        self._i8_stage_v: dict = {}
        self._lazy_staging = os.environ.get("EXL2_KV_LAZY_STAGING", "1") != "0"
        self._i8_stage_depth: dict = {}

    def _gdn_local_dims(self):
        cfg = self.model.config
        nk, nv = cfg.linear_num_key_heads, cfg.linear_num_value_heads
        dk, dv = cfg.linear_key_head_dim, cfg.linear_value_head_dim
        group = nv // nk
        if self.gdn_v_range is not None:
            a, b = self.gdn_v_range
            nv = b - a
            nk = nv // group
        conv_dim = 2 * nk * dk + nv * dv
        return nk, nv, dk, dv, conv_dim

    def build_layer_shapes(self):
        super().build_layer_shapes()
        cfg = self.model.config
        for li in range(self.num_hidden_layers):
            if cfg.layer_types[li] == "linear_attention":
                self.layer_num_kv_heads[li] = 0
                self.layer_shapes_basic[li] = (self.batch_size, self.max_seq_len, 0, self.layer_head_dims[li])
                self.layer_shapes_wk[li] = (self.batch_size, self.max_seq_len, 0, self.layer_head_dims[li])
                self.layer_shapes_wv[li] = (self.batch_size, self.max_seq_len, 0, self.layer_head_dims[li])
                self.layer_shapes_s[li] = (self.batch_size, self.max_seq_len, 0, self.layer_head_dims[li] // 32)

    def create_state_tensors(self, copy_from: ExLlamaV2Cache | None, lazy: bool):
        cfg = self.model.config
        self.key_states = []
        self.value_states = []
        self.key_scales = []
        self.value_scales = []
        self.gdn_conv_states = []
        self.gdn_ssm_states = []
        self.gdn_conv_backup = []
        self.gdn_ssm_backup = []
        self.gdn_backup_pos = {}

        nk, nv, dk, dv, conv_dim = self._gdn_local_dims()
        K = cfg.linear_conv_kernel_dim

        for i in range(self.num_hidden_layers):
            if cfg.layer_types[i] == "linear_attention":
                self.key_states.append(None)
                self.value_states.append(None)
                self.key_scales.append(None)
                self.value_scales.append(None)
                if lazy:
                    self.gdn_conv_states.append(None)
                    self.gdn_ssm_states.append(None)
                    self.gdn_conv_backup.append(None)
                    self.gdn_ssm_backup.append(None)
                else:
                    dev = self.fixed_device if self.fixed_device is not None \
                        else self.model.cache_map.get(i, None)
                    self.gdn_conv_states.append(torch.zeros((self.batch_size, conv_dim, K - 1), dtype=torch.half, device=dev))
                    self.gdn_ssm_states.append(torch.zeros((self.batch_size, nv, dk, dv), dtype=torch.float32, device=dev))
                    self.gdn_conv_backup.append(torch.zeros((self.batch_size, conv_dim, K - 1), dtype=torch.half, device=dev))
                    self.gdn_ssm_backup.append(torch.zeros((self.batch_size, nv, dk, dv), dtype=torch.float32, device=dev))
                continue

            # GDN state lists are indexed by LAYER idx (None on full-attn layers).
            self.gdn_conv_states.append(None)
            self.gdn_ssm_states.append(None)
            self.gdn_conv_backup.append(None)
            self.gdn_ssm_backup.append(None)
            if lazy:
                self.key_states.append(None)
                self.value_states.append(None)
                self.key_scales.append(None)
                self.value_scales.append(None)
                continue
            dev = self.fixed_device if self.fixed_device is not None else self.model.cache_map.get(i, None)
            kvh = self.layer_num_kv_heads[i]
            hd = self.layer_head_dims[i]
            _i8 = self.int8_primary and kvh > 0 and hd in (64, 128, 256, 512)
            if _i8:
                # INT8 primary: the INT8 tensors ARE the full-depth storage; fp16
                # key_states stays None until transient prefill staging.
                self.key_states.append(None)
                self.value_states.append(None)
                self.key_scales.append(None)
                self.value_scales.append(None)
                depth = self.layer_shapes_wk[i][1]
                if copy_from is None:
                    ss = kv_i8_scale_shape(self.batch_size, depth, kvh, hd)
                    self.kv_i8[i] = (
                        torch.zeros((self.batch_size, depth, kvh, hd), dtype=torch.int8, device=dev),
                        torch.zeros((self.batch_size, depth, kvh, hd), dtype=torch.int8, device=dev),
                        torch.zeros(ss, dtype=torch.half, device=dev),
                        torch.zeros(ss, dtype=torch.half, device=dev),
                    )
                else:
                    self.kv_i8[i] = tuple(t.clone() for t in copy_from.kv_i8[i])
            elif copy_from is None:
                p = self.layer_shapes_basic[i]
                self.key_states.append(torch.zeros(p, dtype=self.dtype, device=dev))
                self.value_states.append(torch.zeros(p, dtype=self.dtype, device=dev))
                self.key_scales.append(None)
                self.value_scales.append(None)
            else:
                self.key_states.append(copy_from.key_states[i].clone())
                self.value_states.append(copy_from.value_states[i].clone())
                self.key_scales.append(None)
                self.value_scales.append(None)

        if copy_from is not None and isinstance(copy_from, ExLlamaV2Cache_Hybrid):
            for i in range(self.num_hidden_layers):
                if cfg.layer_types[i] != "linear_attention":
                    continue
                if lazy:
                    continue
                self.gdn_conv_states[i] = copy_from.gdn_conv_states[i].clone()
                self.gdn_ssm_states[i] = copy_from.gdn_ssm_states[i].clone()
                self.gdn_conv_backup[i] = copy_from.gdn_conv_backup[i].clone()
                self.gdn_ssm_backup[i] = copy_from.gdn_ssm_backup[i].clone()
            self.gdn_backup_pos = dict(copy_from.gdn_backup_pos)

    def _allocate_hybrid(self):
        """Materialise KV (full layers) + GDN state after lazy construction
        (tp_narrow_cache_to_rank pattern, mirrors SWA's _allocate_rings)."""
        cfg = self.model.config
        nk, nv, dk, dv, conv_dim = self._gdn_local_dims()
        K = cfg.linear_conv_kernel_dim
        for i in range(self.num_hidden_layers):
            dev = self.fixed_device if self.fixed_device is not None else self.model.cache_map.get(i, None)
            if cfg.layer_types[i] == "linear_attention":
                if self.gdn_conv_states[i] is None:
                    self.gdn_conv_states[i] = torch.zeros((self.batch_size, conv_dim, K - 1), dtype=torch.half, device=dev)
                    self.gdn_ssm_states[i] = torch.zeros((self.batch_size, nv, dk, dv), dtype=torch.float32, device=dev)
                    self.gdn_conv_backup[i] = torch.zeros((self.batch_size, conv_dim, K - 1), dtype=torch.half, device=dev)
                    self.gdn_ssm_backup[i] = torch.zeros((self.batch_size, nv, dk, dv), dtype=torch.float32, device=dev)
            else:
                kvh = self.layer_num_kv_heads[i]
                hd = self.layer_head_dims[i]
                if self.int8_primary and kvh > 0 and hd in (64, 128, 256, 512):
                    if i not in self.kv_i8:
                        depth = self.layer_shapes_wk[i][1]
                        ss = kv_i8_scale_shape(self.batch_size, depth, kvh, hd)
                        self.kv_i8[i] = (
                            torch.zeros((self.batch_size, depth, kvh, hd), dtype=torch.int8, device=dev),
                            torch.zeros((self.batch_size, depth, kvh, hd), dtype=torch.int8, device=dev),
                            torch.zeros(ss, dtype=torch.half, device=dev),
                            torch.zeros(ss, dtype=torch.half, device=dev),
                        )
                elif self.key_states[i] is None:
                    p = self.layer_shapes_basic[i]
                    self.key_states[i] = torch.zeros(p, dtype=self.dtype, device=dev)
                    self.value_states[i] = torch.zeros(p, dtype=self.dtype, device=dev)

    # ---------------------------------------------------------------- INT8 primary
    # Same interface as ExLlamaV2Cache_SWA's INT8-primary path (the MP rank/row
    # views, tp_mp staging hooks and attn.py forward_tp_old read/write through
    # these methods generically). GDN layers are absent from kv_i8 and skip.

    def get_kv_i8(self, layer_idx: int):
        return [self.kv_i8.get(layer_idx)]

    def note_i8_fill(self, row: int, end: int):
        if self.int8_primary and end > self._i8_stage_fill[row]:
            self._i8_stage_fill[row] = end

    def i8_staging_active(self, row: int | None = None) -> bool:
        if not self.int8_primary:
            return False
        if row is not None:
            return row in self._i8_stage_rows
        return bool(self._i8_stage_rows)

    def begin_prefill_staging(self, needed: int, row: int | None = None):
        if not self.int8_primary:
            return
        from exllamav2.ext import exllamav2_ext as ext_c
        page = self.page_size
        grid = max(page, 4096)
        depth = ((max(needed, page) + grid - 1) // grid) * grid
        depth = min(depth, self.max_seq_len)
        if row is not None:
            self._begin_prefill_staging_row(row, depth)
            return
        rows = set([0])
        _devs = set()
        _grew = False
        with torch.inference_mode():
            for i in range(self.num_hidden_layers):
                if self.is_swa_layer[i] or i not in self.kv_i8:
                    continue
                _devs.add(self.kv_i8[i][0].device.index)
                cur = self.key_states[i]
                if cur is None or cur.shape[1] < depth:
                    _grew = True
                    device = self.model.cache_map.get(i, self.fixed_device)
                    shape = (self.batch_size, depth) + tuple(self.layer_shapes_wk[i][2:])
                    self.key_states[i] = torch.zeros(shape, dtype=self.dtype, device=device).contiguous()
                    self.value_states[i] = torch.zeros(shape, dtype=self.dtype, device=device).contiguous()
                    self._i8_stage_fill = [0] * self.batch_size
                    rows |= self._i8_stage_rows
                ki, vi, ks, vs = self.kv_i8[i]
                kvh, hd = ki.shape[2], ki.shape[3]
                for r in rows:
                    seq = self.seq_lens[r] if (row is not None and hasattr(self, "seq_lens")) \
                        else self.current_seq_len
                    seq = min(seq, depth)
                    # Rewind (restore/trim/clone) invalidates the fill watermark:
                    # re-dequantize the prefix from the primary, not stale staging.
                    fill = 0 if seq < self._i8_stage_fill[r] else self._i8_stage_fill[r]
                    if seq > fill:
                        ext_c.kv_dequant(ki[r], vi[r], ks[r], vs[r],
                                         self.key_states[i][r, fill:seq],
                                         self.value_states[i][r, fill:seq],
                                         fill, seq - fill, kvh, hd,
                                         kv_i8_group(ks[r], hd, ki[r]))
                    self._i8_stage_fill[r] = max(fill, seq)
                    self._i8_stage_rows.add(r)
        for _d in _devs:
            torch.cuda.synchronize(_d)
        if _grew:
            for _d in _devs:
                with torch.cuda.device(_d):
                    torch.cuda.empty_cache()

    def _begin_prefill_staging_row(self, row: int, depth: int):
        from exllamav2.ext import exllamav2_ext as ext_c
        sk = self._i8_stage_k.setdefault(row, {})
        sv = self._i8_stage_v.setdefault(row, {})
        _devs = set()
        _grew = False
        if self._lazy_staging:
            self._i8_stage_depth[row] = depth
            self._i8_stage_k[row] = {}
            self._i8_stage_v[row] = {}
            self._i8_stage_rows.add(row)
            self._i8_stage_fill[row] = 0
            return
        with torch.inference_mode():
            for i in range(self.num_hidden_layers):
                if self.is_swa_layer[i] or i not in self.kv_i8:
                    continue
                _devs.add(self.kv_i8[i][0].device.index)
                cur = sk.get(i)
                if cur is None or cur.shape[1] < depth:
                    _grew = True
                    device = self.model.cache_map.get(i, self.fixed_device)
                    shape = (1, depth) + tuple(self.layer_shapes_wk[i][2:])
                    sk[i] = torch.zeros(shape, dtype=self.dtype, device=device).contiguous()
                    sv[i] = torch.zeros(shape, dtype=self.dtype, device=device).contiguous()
                    self._i8_stage_fill[row] = 0
                ki, vi, ks, vs = self.kv_i8[i]
                kvh, hd = ki.shape[2], ki.shape[3]
                seq = min(self.seq_lens[row], depth)
                fill = self._i8_stage_fill[row]
                if seq > fill:
                    ext_c.kv_dequant(ki[row], vi[row], ks[row], vs[row],
                                     sk[i][0, fill:seq], sv[i][0, fill:seq],
                                     fill, seq - fill, kvh, hd,
                                     kv_i8_group(ks[row], hd, ki[row]))
                self._i8_stage_fill[row] = max(fill, seq)
                self._i8_stage_rows.add(row)
        for _d in _devs:
            torch.cuda.synchronize(_d)
        if _grew:
            for _d in _devs:
                with torch.cuda.device(_d):
                    torch.cuda.empty_cache()

    def _stage_layer_lazy(self, row, i):
        from exllamav2.ext import exllamav2_ext as ext_c

        def _dq(ii, rr, a, b, kdst, vdst):
            ki, vi, ks, vs = self.kv_i8[ii]
            kvh, hd = ki.shape[2], ki.shape[3]
            ext_c.kv_dequant(ki[rr], vi[rr], ks[rr], vs[rr], kdst, vdst,
                             a, b - a, kvh, hd, kv_i8_group(ks[rr], hd, ki[rr]))
        _lazy_stage_layer(self, row, i, _dq)

    def end_prefill_staging(self, row: int | None = None):
        if not self.int8_primary:
            return
        if row is not None:
            self._i8_stage_rows.discard(row)
            self._i8_stage_k.pop(row, None)
            self._i8_stage_v.pop(row, None)
            self._i8_stage_depth.pop(row, None)
            self._i8_stage_fill[row] = 0
            for _d in {t[0].device.index for t in self.kv_i8.values()}:
                with torch.cuda.device(_d):
                    torch.cuda.empty_cache()
            return
        self._i8_stage_rows.clear()
        self._i8_stage_k.clear()
        self._i8_stage_v.clear()
        _devs = {t[0].device.index for t in self.kv_i8.values()}
        with torch.inference_mode():
            for i in range(self.num_hidden_layers):
                if self.is_swa_layer[i] or i not in self.kv_i8:
                    continue
                self.key_states[i] = None
                self.value_states[i] = None
        self._i8_stage_fill = [0] * self.batch_size
        for _d in _devs:
            with torch.cuda.device(_d):
                torch.cuda.empty_cache()

    def _gdn_tensors(self):
        out = []
        for lst in (self.gdn_conv_states, self.gdn_ssm_states,
                    self.gdn_conv_backup, self.gdn_ssm_backup):
            out += [t for t in lst if t is not None]
        return out

    def footprint(self) -> int:
        fp = 0
        for k, v in zip(self.key_states, self.value_states):
            if k is not None:
                fp += k.numel() * k.element_size()
            if v is not None:
                fp += v.numel() * v.element_size()
        for pair in self.kv_i8.values():
            for t in pair:
                fp += t.numel() * t.element_size()
        for t in self._gdn_tensors():
            fp += t.numel() * t.element_size()
        return fp

    def all_tensors(self):
        out = []
        for k, v, ks, vs in zip(self.key_states, self.value_states, self.key_scales, self.value_scales):
            if k is not None: out.append(k)
            if v is not None: out.append(v)
            if ks is not None: out.append(ks)
            if vs is not None: out.append(vs)
        for pair in self.kv_i8.values():
            out += list(pair)
        out += self._gdn_tensors()
        return out

    def clone(self):
        c = ExLlamaV2Cache_Hybrid(
            self.model, self.batch_size, self.max_seq_len,
            copy_from=self, lazy=False, fixed_device=self.fixed_device,
            gdn_v_range=self.gdn_v_range,
        )
        c.current_seq_len = self.current_seq_len
        return c

    @torch.inference_mode
    def copy_states(self, target, from_column, from_columns, to_column, to_columns,
                    from_row=0, from_rows=-1, to_row=0, to_rows=-1):
        if from_rows < 0: from_rows = self.batch_size
        if to_rows < 0: to_rows = target.batch_size
        # Recurrent state cannot be truncated to a prefix: only full-width copies
        # (clones) are valid. The hybrid prompt-cache protocol resets instead.
        if self.gdn_conv_states and self.gdn_conv_states[0] is not None:
            assert from_column == 0 and to_column == 0 and \
                from_columns == self.max_seq_len and to_columns == target.max_seq_len, \
                "Hybrid cache: recurrent state only supports full-width copies"
        for k, v, tk, tv in zip(self.key_states, self.value_states, target.key_states, target.value_states):
            if k is None:
                continue
            source_view = k[from_row:from_row + from_rows, from_column:from_column + from_columns]
            target_view = tk[to_row:to_row + to_rows, to_column:to_column + to_columns]
            target_view.copy_(source_view)
            source_view = v[from_row:from_row + from_rows, from_column:from_column + from_columns]
            target_view = tv[to_row:to_row + to_rows, to_column:to_column + to_columns]
            target_view.copy_(source_view)
        if isinstance(target, ExLlamaV2Cache_Hybrid):
            # INT8-primary full layers keep no fp16 buffer (skipped above); copy
            # the INT8 storage + scales full-width (hybrid clones are full-width).
            for i, pair in self.kv_i8.items():
                tp = target.kv_i8.get(i)
                if tp is None:
                    continue
                for src, dst in zip(pair, tp):
                    dst.copy_(src)
            for i in range(self.num_hidden_layers):
                if self.gdn_conv_states[i] is None:
                    continue
                target.gdn_conv_states[i].copy_(self.gdn_conv_states[i])
                target.gdn_ssm_states[i].copy_(self.gdn_ssm_states[i])
                target.gdn_conv_backup[i].copy_(self.gdn_conv_backup[i])
                target.gdn_ssm_backup[i].copy_(self.gdn_ssm_backup[i])
            target.gdn_backup_pos = dict(self.gdn_backup_pos)

    def reset(self):
        super().reset()
        self.end_prefill_staging()
        self.gdn_backup_pos = {}
        self.gdn_staging = False
        self.gdn_stage_start = -1
        self.gdn_stage_len = 0
        self.gdn_stage = {}
        for t in self._gdn_tensors():
            t.zero_()

    def update_cache_tensors(self):
        # Autosplit builds the cache lazily; materialise KV + GDN state on first use.
        if self.gdn_conv_states and self.gdn_conv_states[0] is None:
            self._allocate_hybrid()
        for i in range(self.num_hidden_layers):
            if self.key_states[i] is None:
                continue
            dev = self.model.cache_map.get(i, None)
            self.key_states[i] = self.key_states[i].to(dev)
            self.value_states[i] = self.value_states[i].to(dev)
        for i, pair in list(self.kv_i8.items()):
            dev = self.model.cache_map.get(i, self.fixed_device)
            if str(pair[0].device) != str(dev):
                self.kv_i8[i] = tuple(t.to(dev) for t in pair)
        for lst in (self.gdn_conv_states, self.gdn_ssm_states,
                    self.gdn_conv_backup, self.gdn_ssm_backup):
            for i, t in enumerate(lst):
                if t is not None:
                    lst[i] = t.to(self.model.cache_map.get(i, None))

    def roll_left(self):
        raise NotImplementedError("Hybrid cache has no sliding window; roll_left is invalid")


class ExLlamaV2Cache_Qwen4Exp(ExLlamaV2Cache_Hybrid):
    """
    Qwen3.8-Flash-Next cache: hybrid GDN state + per-full-layer raw indexer keys
    (un-roped, 1 head x indexer_head_dim) + the PLE dilated/short conv states.
    The PLE conv inputs depend on the hidden state, so rewinds replay staged
    inputs (ple_stage) exactly like the GDN scan staging.
    """

    def __init__(self, model, batch_size = 1, max_seq_len = -1, copy_from = None,
                 lazy = False, num_key_value_heads = None, fixed_device = None,
                 gdn_v_range = None):
        self.idx_k_states = []
        self.ple_conv_state = None
        self.ple_backup_conv = None
        self.ple_backup_prev2 = None
        self.ple_backup_pos = -1
        self.ple_prev2 = None
        self.ple_stage = None
        self._ple_ids = None
        super().__init__(model, batch_size, max_seq_len, copy_from, lazy,
                         num_key_value_heads, fixed_device, gdn_v_range)
        self._allocate_qwen4exp(lazy)
        if copy_from is not None and isinstance(copy_from, ExLlamaV2Cache_Qwen4Exp):
            for i in range(self.num_hidden_layers):
                if self.idx_k_states[i] is not None and copy_from.idx_k_states[i] is not None:
                    self.idx_k_states[i].copy_(copy_from.idx_k_states[i])
            if self.ple_conv_state is not None and copy_from.ple_conv_state is not None:
                self.ple_conv_state.copy_(copy_from.ple_conv_state)
                self.ple_prev2 = copy_from.ple_prev2.clone()
                self.ple_backup_pos = copy_from.ple_backup_pos

    def _ple_layer_idx(self):
        cfg = self.model.config
        ids = getattr(cfg, "ple_layer_ids", None) or []
        return ids[0] - 1 if ids else None

    def _allocate_qwen4exp(self, lazy = False):
        cfg = self.model.config
        dev = self.fixed_device if self.fixed_device is not None else None
        # Indexer keys are small (1 head x indexer_head_dim per token) -- always
        # allocate eagerly, even when the KV cache itself is lazy.
        for i in range(self.num_hidden_layers):
            if cfg.layer_types[i] == "full_attention":
                d = dev if dev is not None else self.model.cache_map.get(i, None)
                self.idx_k_states.append(torch.zeros(
                    (self.batch_size, self.max_seq_len, cfg.indexer_head_dim),
                    dtype=torch.half, device=d))
            else:
                self.idx_k_states.append(None)
        # PLE conv state is tiny (one layer) -- always allocate, even lazy.
        pl = self._ple_layer_idx()
        if pl is not None:
            d = dev if dev is not None else self.model.cache_map.get(pl, None)
            H = cfg.hidden_size * cfg.hc_count
            sl = (cfg.ple_conv_kernel_size - 1) * cfg.ngram_size
            self.ple_conv_state = torch.zeros((self.batch_size, H, sl), dtype=torch.half, device=d)
            self.ple_backup_conv = torch.zeros_like(self.ple_conv_state)
            self.ple_prev2 = torch.full((self.batch_size, 2),
                                        self.model.config.eos_token_id if isinstance(self.model.config.eos_token_id, int)
                                        else self.model.config.eos_token_id[0], dtype=torch.long)

    def _q4_tensors(self):
        out = [t for t in self.idx_k_states if t is not None]
        for t in (self.ple_conv_state, self.ple_backup_conv):
            if t is not None:
                out.append(t)
        return out

    def footprint(self):
        return super().footprint() + sum(t.numel() * t.element_size() for t in self._q4_tensors())

    def all_tensors(self):
        return super().all_tensors() + self._q4_tensors()

    def reset(self):
        super().reset()
        self.ple_backup_pos = -1
        self.ple_stage = None
        self._ple_ids = None
        for t in self._q4_tensors():
            t.zero_()
        if self.ple_prev2 is not None:
            eos = self.model.config.eos_token_id
            self.ple_prev2.fill_(eos if isinstance(eos, int) else eos[0])

    def update_cache_tensors(self):
        super().update_cache_tensors()
        cfg = self.model.config
        for i, t in enumerate(self.idx_k_states):
            if cfg.layer_types[i] != "full_attention":
                continue
            d = self.model.cache_map.get(i, self.fixed_device)
            if t is None:
                self.idx_k_states[i] = torch.zeros(
                    (self.batch_size, self.max_seq_len, cfg.indexer_head_dim),
                    dtype=torch.half, device=d)
            else:
                self.idx_k_states[i] = t.to(d)
        pl = self._ple_layer_idx()
        if pl is not None:
            d = self.model.cache_map.get(pl, None)
            for attr in ("ple_conv_state", "ple_backup_conv"):
                t = getattr(self, attr)
                if t is not None and d is not None:
                    setattr(self, attr, t.to(d))

    def clone(self):
        c = ExLlamaV2Cache_Qwen4Exp(
            self.model, self.batch_size, self.max_seq_len,
            copy_from=self, lazy=False, fixed_device=self.fixed_device,
            gdn_v_range=self.gdn_v_range)
        c.current_seq_len = self.current_seq_len
        return c


class ExLlamaV2Cache_Nemo(ExLlamaV2Cache_Qwen4Exp):
    """NemoChonk cache: hybrid GDP state (Householder-expanded conv channels) +
    per-DSA-layer indexer keys. Reuses the Qwen4Exp indexer/PLE machinery (PLE
    absent here). GDP conv_dim = q + k*hh + v*hh (vs GDN's 2k + v)."""

    def _gdn_local_dims(self):
        cfg = self.model.config
        nk, nv = cfg.linear_num_key_heads, cfg.linear_num_value_heads
        dk, dv = cfg.linear_key_head_dim, cfg.linear_value_head_dim
        hh = cfg.nemo_householder
        group = nv // nk
        if self.gdn_v_range is not None:
            a, b = self.gdn_v_range
            nv = b - a
            nk = nv // group
        conv_dim = nk * dk + nk * dk * hh + nv * dv * hh
        return nk, nv, dk, dv, conv_dim

    def clone(self):
        c = ExLlamaV2Cache_Nemo(
            self.model, self.batch_size, self.max_seq_len,
            copy_from=self, lazy=False, fixed_device=self.fixed_device,
            gdn_v_range=self.gdn_v_range)
        c.current_seq_len = self.current_seq_len
        return c


class ExLlamaV2Cache_8bit(ExLlamaV2CacheBase):
    """
    8-bit cache. Keys and values are compressed to FP8 (e5m2) format by truncation.
    """

    def __init__(
        self,
        model: ExLlamaV2,
        batch_size: int = 1,
        max_seq_len: int = -1,
        copy_from: ExLlamaV2Cache_8bit | None = None,
        lazy: bool = False,
        num_key_value_heads: int | None = None,
        fixed_device: int | None = None
    ):

        super().__init__(
            model,
            batch_size,
            max_seq_len,
            torch.uint8,
            1, 1,
            False,
            num_key_value_heads,
            fixed_device
        )

        self.create_state_tensors(copy_from, lazy)

        # Create temp FP16 tensors for accessing FP8 layers

        self.temp_tensors = {}
        if not lazy:
            devs = self.model.get_cache_devices() if self.fixed_device is None else [self.fixed_device]
            for device in devs: self.touch_device(device)


    def touch_device(self, device):

        if device in self.temp_tensors: return
        k = torch.zeros(self.shape_basic, dtype = torch.float16, device = device).contiguous()
        v = torch.zeros(self.shape_basic, dtype = torch.float16, device = device).contiguous()
        self.temp_tensors[device] = (k, v)


    def get_kv_state(
        self,
        layer_idx: int,
        batch_size: int,
        offset: int,
        width: int,
        page_size: int = 0,
        cache_seqlens: torch.Tensor | None = None,
        block_table: torch.Tensor | None = None
    ) -> (torch.Tensor, torch.Tensor):

        device = self.model.cache_map.get(layer_idx, self.fixed_device)

        temp_key_state, temp_value_state = self.temp_tensors[device]
        if width > 0: ext_c.fp8_to_fp16(self.key_states[layer_idx], temp_key_state, batch_size, offset, width)
        if width > 0: ext_c.fp8_to_fp16(self.value_states[layer_idx], temp_value_state, batch_size, offset, width)
        return temp_key_state, temp_value_state


    def store_kv_state(
        self,
        layer_idx: int,
        batch_size: int,
        offset: int,
        width: int,
        page_size: int = 0,
        cache_seqlens: torch.Tensor | None = None,
        block_table: torch.Tensor | None = None
    ):
        device = self.model.cache_map.get(layer_idx, self.fixed_device)

        temp_key_state, temp_value_state = self.temp_tensors[device]
        if width > 0: ext_c.fp16_to_fp8(temp_key_state, self.key_states[layer_idx], batch_size, offset, width)
        if width > 0: ext_c.fp16_to_fp8(temp_value_state, self.value_states[layer_idx], batch_size, offset, width)


    def footprint(self) -> list[int]:

        fp = []
        for layer in self.key_states + self.value_states:
            dev = layer.device.index
            while len(fp) <= dev: fp.append(0)
            fp[dev] += layer.numel() * 1
        for temp_k, temp_v in self.temp_tensors.values():
            fp[temp_k.device.index] += temp_k.numel() * 2
            fp[temp_v.device.index] += temp_v.numel() * 2
        return fp


    def clone(self) -> ExLlamaV2Cache_8bit:
        new = ExLlamaV2Cache_8bit(self.model, self.batch_size, self.max_seq_len, self)
        return new


    def all_tensors(self):
        return self.key_states + self.value_states


class ExLlamaV2Cache_Q(ExLlamaV2CacheBase):
    """
    Q cache. Uses grouped RTN quantization for keys/values
    """

    wbits: int

    def __init__(
        self,
        model: ExLlamaV2,
        batch_size: int = 1,
        max_seq_len: int = -1,
        copy_from: ExLlamaV2Cache_Q4 | None = None,
        lazy: bool = False,
        weights_per_byte_k: int = -1,
        weights_per_byte_v: int = -1,
        num_key_value_heads: int | None = None,
        fixed_device: int | None = None
    ):
        super().__init__(
            model,
            batch_size,
            max_seq_len,
            torch.uint8,
            weights_per_byte_k,
            weights_per_byte_v,
            True,
            num_key_value_heads,
            fixed_device
        )
        cfg = self.model.config

        self.create_state_tensors(copy_from, lazy)

        # Models with odd key/value dims need to quantize/dequantize in multi-token blocks. Make sure the quant
        # blocksize aligns with a whole number of tokens

        if not num_key_value_heads:
            num_key_value_heads = cfg.num_key_value_heads

        Q_CACHE_BLOCKSIZE_Q = 512
        kv_dim = num_key_value_heads * cfg.head_dim
        self.q_block = 1
        while (kv_dim * self.q_block) % Q_CACHE_BLOCKSIZE_Q:
            self.q_block += 1
        self.max_seq_len = (self.max_seq_len + self.q_block - 1) // self.q_block * self.q_block

        # Create temp FP16 tensors for accessing Q4 layers

        self.temp_tensors = {}
        if not lazy:
            devs = self.model.get_cache_devices() if self.fixed_device is None else [self.fixed_device]
            for device in devs: self.touch_device(device)


    def touch_device(self, device):

        if device in self.temp_tensors: return
        k = torch.zeros(self.shape_basic, dtype = torch.float16, device = device).contiguous()
        v = torch.zeros(self.shape_basic, dtype = torch.float16, device = device).contiguous()
        self.temp_tensors[device] = (k, v)


    def get_kv_state(
        self,
        layer_idx: int,
        batch_size: int,
        offset: int,
        width: int,
        page_size: int = 0,
        cache_seqlens: torch.Tensor | None = None,
        block_table: torch.Tensor | None = None
    ) -> (torch.Tensor, torch.Tensor):

        device = self.model.cache_map.get(layer_idx, self.fixed_device)

        temp_key_state, temp_value_state = self.temp_tensors[device]
        if width == 0: return temp_key_state, temp_value_state

        if self.q_block > 1 and not page_size:
            a = offset
            b = offset + width
            a = a // self.q_block * self.q_block
            b = (b + self.q_block - 1) // self.q_block * self.q_block
            offset = a
            width = b - a

        ext_c.q_to_fp16_kv(
            self.key_states[layer_idx],
            temp_key_state,
            self.key_scales[layer_idx],
            self.value_states[layer_idx],
            temp_value_state,
            self.value_scales[layer_idx],
            batch_size,
            offset,
            width,
            page_size,
            cache_seqlens if cache_seqlens is not None else none_tensor,
            block_table if block_table is not None else none_tensor,
            # none_tensor,
            # none_tensor
            self.wbits
        )

        return temp_key_state, temp_value_state


    def store_kv_state(
        self,
        layer_idx: int,
        batch_size: int,
        offset: int,
        width: int,
        page_size: int = 0,
        cache_seqlens: torch.Tensor | None = None,
        block_table: torch.Tensor | None = None
    ):
        if width == 0: return

        if self.q_block > 1 and not page_size:
            a = offset
            b = offset + width
            a = a // self.q_block * self.q_block
            b = (b + self.q_block - 1) // self.q_block * self.q_block
            offset = a
            width = b - a

        device = self.model.cache_map.get(layer_idx, self.fixed_device)
        temp_key_state, temp_value_state = self.temp_tensors[device]

        ext_c.fp16_to_q_kv(
            temp_key_state,
            self.key_states[layer_idx],
            self.key_scales[layer_idx],
            temp_value_state,
            self.value_states[layer_idx],
            self.value_scales[layer_idx],
            batch_size,
            offset,
            width,
            page_size,
            cache_seqlens if cache_seqlens is not None else none_tensor,
            block_table if block_table is not None else none_tensor,
            # none_tensor,
            # none_tensor
            self.wbits
        )


    def footprint(self) -> list[int]:

        fp = []
        for layer in self.key_states + self.value_states:
            dev = layer.device.index
            while len(fp) <= dev: fp.append(0)
            fp[dev] += layer.numel() * 1
        for layer in self.key_scales + self.value_scales:
            dev = layer.device.index
            while len(fp) <= dev: fp.append(0)
            fp[dev] += layer.numel() * 2
        for temp_k, temp_v in self.temp_tensors.values():
            fp[temp_k.device.index] += temp_k.numel() * 2
            fp[temp_v.device.index] += temp_v.numel() * 2
        return fp


    def clone(self) -> ExLlamaV2Cache_Q4:
        new = ExLlamaV2Cache_Q4(self.model, self.batch_size, self.max_seq_len, self)
        return new

    def all_tensors(self):
        return self.key_states + self.value_states + self.key_scales + self.value_scales


class ExLlamaV2Cache_Q4(ExLlamaV2Cache_Q):

    def __init__(
        self,
        model: ExLlamaV2,
        batch_size: int = 1,
        max_seq_len: int = -1,
        copy_from: ExLlamaV2Cache_Q4 | None = None,
        lazy: bool = False,
        num_key_value_heads: int | None = None,
        fixed_device: int | None = None
    ):
        super().__init__(
            model,
            batch_size,
            max_seq_len,
            copy_from,
            lazy,
            2, 2,
            num_key_value_heads,
            fixed_device
        )
        self.wbits = 4


class ExLlamaV2Cache_Q6(ExLlamaV2Cache_Q):

    def __init__(
        self,
        model: ExLlamaV2,
        batch_size: int = 1,
        max_seq_len: int = -1,
        copy_from: ExLlamaV2Cache_Q6 | None = None,
        lazy: bool = False,
        num_key_value_heads: int | None = None,
        fixed_device: int | None = None
    ):
        super().__init__(
            model,
            batch_size,
            max_seq_len,
            copy_from,
            lazy,
            1, 2,
            num_key_value_heads,
            fixed_device
        )
        self.wbits = 6


class ExLlamaV2Cache_Q8(ExLlamaV2Cache_Q):

    def __init__(
        self,
        model: ExLlamaV2,
        batch_size: int = 1,
        max_seq_len: int = -1,
        copy_from: ExLlamaV2Cache_Q8 | None = None,
        lazy: bool = False,
        num_key_value_heads: int | None = None,
        fixed_device: int | None = None
    ):
        super().__init__(
            model,
            batch_size,
            max_seq_len,
            copy_from,
            lazy,
            1, 1,
            num_key_value_heads,
            fixed_device
        )
        self.wbits = 8


def tp_narrow_cache_to_rank(cache: ExLlamaV2CacheBase, tp_context, rank: int):
    """
    Narrow an already-constructed cache to one rank's slice of the KV split, in place.

    A cache built from ``model.config`` has the FULL per-layer KV head count, so on a worker it
    would allocate the whole model's KV rather than its share. This rewrites each layer's head
    count and shapes to the slice ``rank`` owns under that layer's own geometry, then rebuilds the
    state tensors.

    Per-layer geometry matters: Gemma-4's sliding layers have 16 kv heads and split 8/8 on two
    devices, while its full-attention layers have only 4 and split 2/2. A single split cannot
    serve both -- device 1 would get 0 heads on the 4-head layers and end up with a zero-width
    buffer.

    The state tensors are rebuilt lazily and then only the rings and full-attention buffers are
    allocated. Calling ``create_state_tensors(lazy = False)`` here would transiently allocate a full
    ``max_seq_len`` buffer for every layer, including the sliding ones, which OOMs at 64k.

    :param cache:
        Cache to narrow. Must have been built with ``lazy = True`` so nothing is allocated yet.

    :param tp_context:
        The model's TPContext, used for the per-geometry KV splits.

    :param rank:
        Device index this cache belongs to.
    """
    _cfg = cache.model.config
    _kv_repl_all = bool(getattr(_cfg.arch.lm, "tp_kv_replicate", False))
    for li in range(cache.num_hidden_layers):
        kvh = cache.layer_num_kv_heads[li]
        if kvh <= 0:
            continue
        # Replicated-attention layers (fewer KV heads than ranks, or tp_kv_replicate
        # arch) keep the FULL head count on every rank -- mirrors attn.tp_load_rank.
        if _kv_repl_all or kvh < tp_context.num_devices:
            continue
        geo = tp_context.geometry_keys[li]
        sp = tp_context.geometry_splits[geo]["kv"][0]
        la = lb = 0
        for d, a, b in sp:
            if d == rank:
                la, lb = a, b
                break
        n = max(0, lb - la)
        cache.layer_num_kv_heads[li] = n
        hd = cache.layer_head_dims[li]
        cache.layer_shapes_basic[li] = (cache.batch_size, cache.max_seq_len, n, hd)
        cache.layer_shapes_wk[li] = (cache.batch_size, cache.max_seq_len, n,
                                     hd // cache.weights_per_element_k)
        cache.layer_shapes_wv[li] = (cache.batch_size, cache.max_seq_len, n,
                                     hd // cache.weights_per_element_v)
        cache.layer_shapes_s[li] = (cache.batch_size, cache.max_seq_len, n, hd // 32)

    cache.key_states = []
    cache.value_states = []
    cache.key_scales = []
    cache.value_scales = []
    cache.create_state_tensors(None, True)
    if hasattr(cache, "_allocate_rings"):
        cache._allocate_rings()
        cache._allocate_full_attention()
    if hasattr(cache, "_allocate_hybrid"):
        cache._allocate_hybrid()
    return cache


def _lazy_stage_layer(cache, row, i, dequant):
    """Materialize ONE full-attention layer's fp16 prefill staging prefix from
    the quantized primary, freeing every OTHER full layer's staging for this
    row. Eager prefill writes/attends layers sequentially, so only one layer's
    fp16 prefix need exist at a time: peak staging VRAM drops from
    num_layers * depth * kvh * hd * 2 sides * 2 B (~5.5 GiB at 65k on a 128B /
    4-rank shard -- the transient that caps deep-context prefill) to a single
    layer's (~64 MiB). Numerics are identical to eager full staging: same
    primary dequant, same fresh-chunk fp16 write, same attention kernels; only
    the allocation lifetime changes. SWA rings (bounded) and persistent fp16
    sides keep their eager staging/storage. `dequant(i, row, a, b, kdst, vdst)`
    restores rows [a, b) from the primary. EXL2_KV_LAZY_STAGING=0 restores the
    eager all-layers staging."""
    from exllamav2 import crash_debug as _cd
    sk = cache._i8_stage_k.setdefault(row, {})
    sv = cache._i8_stage_v.setdefault(row, {})
    depth = cache._i8_stage_depth.get(row, cache.max_seq_len)
    idepth = cache._stage_depth(i, depth) if hasattr(cache, "_stage_depth") else depth
    device = cache.model.cache_map.get(i, cache.fixed_device)
    shape = (1, idepth, cache.layer_num_kv_heads[i], cache.layer_head_dims[i])
    seq = min(cache.seq_lens[row], idepth)
    stage_k, stage_v = (cache._stage_sides(i) if hasattr(cache, "_stage_sides")
                        else (True, True))
    fresh = False
    _cd.crumb("stage:enter", "L%s row=%s dev=%s idepth=%s seq=%s fill=%s sides=(%s,%s) swa=%s"
              % (i, row, device, idepth, seq, cache._i8_stage_fill[row]
                 if row < len(cache._i8_stage_fill) else "?", stage_k, stage_v,
                 cache.is_swa_layer[i]))
    # Drain this device BEFORE allocating/freeing staging. Under deep-cache VRAM
    # pressure the caching allocator satisfies torch.zeros by recycling freed
    # blocks; if an async kernel on ANY stream (compute/attention/offload) still
    # reads a block, recycling it corrupts that kernel -> cudaErrorLaunchFailure
    # mid-prefill. A full-device sync here makes every recycle safe (the later
    # per-free and pre-dequant syncs only covered subsets of this).
    _cd.crumb("stage:pre-alloc-sync", "L%s row=%s dev=%s" % (i, row, device))
    torch.cuda.synchronize(device)
    with torch.inference_mode():
        if stage_k:
            cur = sk.get(i)
            if cur is None or cur.shape[1] < idepth:
                sk[i] = torch.zeros(shape, dtype=cache.dtype, device=device).contiguous()
                fresh = True
        else:
            sk[i] = cache.key_states[i][row:row + 1]
        if stage_v:
            cur = sv.get(i)
            if cur is None or cur.shape[1] < idepth:
                sv[i] = torch.zeros(shape, dtype=cache.dtype, device=device).contiguous()
                fresh = True
        else:
            sv[i] = cache.value_states[i][row:row + 1]
        _cd.crumb("stage:alloc", "L%s row=%s fresh=%s shape=%s" % (i, row, fresh, shape))
        # Free every OTHER full layer's transient staging for this row. SWA
        # rings stay (bounded, restored whole); persistent fp16 sides are
        # storage views, cheap to drop and re-create on next access.
        #
        # The attention kernel that consumed a staging buffer runs ASYNC on its
        # device's compute stream. Dropping the last reference here hands the block
        # back to the caching allocator at once; under VRAM pressure (deep
        # cache_size) the next allocation reuses it while that kernel still reads
        # it -> cudaErrorLaunchFailure mid-prefill. The trailing synchronize below
        # only covers THIS layer's device, not the freed layers' devices, so drain
        # each freed buffer's device BEFORE releasing it.
        _free_devs = set()
        for l in sk.keys():
            if l != i and not cache.is_swa_layer[l]:
                _free_devs.add(cache.model.cache_map.get(l, cache.fixed_device))
        for _d in _free_devs:
            torch.cuda.synchronize(_d)
        _freed = [l for l in sk.keys() if l != i and not cache.is_swa_layer[l]]
        for l in list(sk.keys()):
            if l != i and not cache.is_swa_layer[l]:
                sk.pop(l, None)
                sv.pop(l, None)
        _cd.crumb("stage:freed", "L%s row=%s freed=%s devs=%s" % (i, row, _freed, sorted(_free_devs)))
        if fresh and seq > 0:
            # The prefix being restored was quantized into the primary by the
            # PREVIOUS chunk's KV-write, which runs async on the compute stream.
            # Drain this device before the dequant reads the primary, so a chunk-2
            # restore cannot read primary bytes the chunk-1 quantize has not
            # committed yet (deterministic mid-prefill launch failure at the first
            # chunk that restores a non-empty prefix).
            torch.cuda.synchronize(device)
            _cd.crumb("stage:dequant-begin", "L%s row=%s seq=%s dev=%s" % (i, row, seq, device))
            dequant(i, row, 0, seq, sk[i][0, :seq], sv[i][0, :seq])
            cache._i8_stage_fill[row] = seq
            _cd.crumb("stage:dequant-end", "L%s row=%s seq=%s" % (i, row, seq))
    torch.cuda.synchronize(device)
    _cd.crumb("stage:exit", "L%s row=%s fill=%s" % (i, row, cache._i8_stage_fill[row]
              if row < len(cache._i8_stage_fill) else "?"))


class _RankCacheView(ExLlamaV2CacheBase):
    """
    Thin wrapper making a single-rank cache look like ExLlamaV2Cache_TP.

    The TP forward paths index the KV state per device (``k_cache[idx]``). A rank-local worker
    has exactly one device, so the underlying cache's bare (k, v) tensors are wrapped in a
    one-element list. BUG 69.

    BUG 96: must subclass ExLlamaV2CacheBase, otherwise model.forward takes the no-cache
    branch and skips the chunked streaming path (and BUG 94's SWA ring handling); prefills
    longer than config.max_input_len (2048) then trip the "Maximum input length exceeded"
    assert. The 1k MP bench only passed because 1028 <= 2048. Attribute access delegates to
    the wrapped cache via __getattr__; the base class adds no instance attributes, so nothing
    is shadowed.
    """

    def __init__(self, cache):
        self._cache = cache
        # Multi-batch bookkeeping (MP slot scheduler): per-row sequence length and SWA
        # ring origin. The scalar current_seq_len / window_beg fields remain for the
        # verified batch-1 path; batched forwards read these lists instead.
        cache.seq_lens = [0] * cache.batch_size
        cache.window_begs = [0] * cache.batch_size
        cache._row_views = {}

    def __getattr__(self, name):
        return getattr(self._cache, name)

    def get_kv_state(self, layer_idx, batch_size, offset, width, page_size = 0,
                     cache_seqlens = None, block_table = None):
        k, v = self._cache.get_kv_state(layer_idx, batch_size, offset, width,
                                        page_size, cache_seqlens, block_table)
        return [k], [v]

    def row_view(self, row: int):
        """Persistent row-scoped facade (stable identity for graph-cache checks)."""
        v = self._row_views.get(row)
        if v is None:
            v = self._row_views[row] = _RowCacheView(self, row)
        return v


class _RowCacheView(ExLlamaV2CacheBase):
    """
    One batch row of a rank cache, presented as a batch-1 cache.

    The verified scalar paths (eager prefill chunk loop, streaming generator, ring
    snapshot/restore) read ``current_seq_len`` / ``window_beg`` and slice KV with
    ``[:batch_size]``. Narrowing every state tensor to row ``r`` and mapping the
    bookkeeping to ``seq_lens[r]`` / ``window_begs[r]`` lets all of that code run
    unchanged on a single slot of a multi-batch cache, with zero cross-slot writes:
    every view shares storage with the parent but only ever touches row r.
    """

    def __init__(self, rank_cache, row: int):
        self._rc = rank_cache
        self._row = row

    def __getattr__(self, name):
        return getattr(self._rc, name)

    @property
    def batch_size(self):
        return 1

    @property
    def current_seq_len(self):
        return self._rc.seq_lens[self._row]

    @current_seq_len.setter
    def current_seq_len(self, value):
        self._rc.seq_lens[self._row] = int(value)

    @property
    def window_beg(self):
        return self._rc.window_begs[self._row]

    @window_beg.setter
    def window_beg(self, value):
        self._rc.window_begs[self._row] = int(value)

    @property
    def key_states(self):
        return [t[self._row:self._row + 1] if t is not None else None
                for t in self._rc.key_states]

    @property
    def value_states(self):
        return [t[self._row:self._row + 1] if t is not None else None
                for t in self._rc.value_states]

    @property
    def kv_i8(self):
        # Row-narrowed quantized primary: the eager row-view paths (prefill chunks,
        # heal decode) address row 0 of their (narrowed) tensors, which must be
        # this slot's physical row -- same contract as key_states above. A fp16
        # side has no scale tensor (None passes through).
        return {l: tuple(t[self._row:self._row + 1] if t is not None else None
                         for t in pair)
                for l, pair in self._rc.kv_i8.items()}

    # Hybrid GDN recurrent state: narrow each per-layer tensor to this slot so the
    # eager row-view prefill/heal advances THIS row's state (not row 0's). The views
    # share storage with the parent; the GDN scan writes row 0 of the narrowed view
    # = physical row r. gdn_backup_pos stays cache-global (eager row forwards are
    # sequential per slot; the batched verify graph skips the restore branch).
    @property
    def gdn_conv_states(self):
        return [t[self._row:self._row + 1] if t is not None else None
                for t in self._rc.gdn_conv_states]

    @property
    def gdn_ssm_states(self):
        return [t[self._row:self._row + 1] if t is not None else None
                for t in self._rc.gdn_ssm_states]

    @property
    def gdn_conv_backup(self):
        return [t[self._row:self._row + 1] if t is not None else None
                for t in self._rc.gdn_conv_backup]

    @property
    def gdn_ssm_backup(self):
        return [t[self._row:self._row + 1] if t is not None else None
                for t in self._rc.gdn_ssm_backup]

    def begin_prefill_staging(self, needed, row = None):
        self._rc.begin_prefill_staging(needed, row = self._row)

    def end_prefill_staging(self, row = None):
        self._rc.end_prefill_staging(row = self._row)

    def i8_staging_active(self, row = None):
        return self._rc.i8_staging_active(row = self._row)

    def get_kv_i8(self, layer_idx):
        pair = self._rc.kv_i8.get(layer_idx)
        if pair is None:
            return [None]
        return [tuple(t[self._row:self._row + 1] if t is not None else None
                      for t in pair)]

    def note_i8_fill(self, row, end):
        self._rc.note_i8_fill(self._row, end)

    def get_kv_state(self, layer_idx, batch_size, offset, width, page_size = 0,
                     cache_seqlens = None, block_table = None):
        # Per-row fp16 staging (INT8-primary full layers): hand this row's own
        # (1, depth, ...) buffer to the eager prefill attention -- the same shape
        # the old full-batch staging narrowed to, so the kernels are unchanged.
        if getattr(self._rc, "int8_primary", False):
            _sk = self._rc._i8_stage_k.get(self._row)
            if _sk is not None and layer_idx in _sk:
                return [_sk[layer_idx]], [self._rc._i8_stage_v[self._row][layer_idx]]
            # Lazy per-layer staging: materialize this full layer's fp16 prefix
            # on demand (one layer alive at a time) instead of all layers upfront.
            if (getattr(self._rc, "_lazy_staging", False)
                    and self._row in getattr(self._rc, "_i8_stage_depth", {})
                    and layer_idx in self._rc.kv_i8
                    and not self._rc.is_swa_layer[layer_idx]):
                self._rc._stage_layer_lazy(self._row, layer_idx)
                _sk = self._rc._i8_stage_k.get(self._row)
                if _sk is not None and layer_idx in _sk:
                    return [_sk[layer_idx]], [self._rc._i8_stage_v[self._row][layer_idx]]
        ks, vs = self._rc.get_kv_state(layer_idx, batch_size, offset, width,
                                       page_size, cache_seqlens, block_table)
        r = self._row
        # INT8-primary full layers (hd256/512) keep NO fp16 buffer -- key_states is
        # None and the INT8 tensors are the storage (get_kv_i8). The eager row-view
        # heal/admit forward must tolerate None exactly like the normal rank path;
        # the attention INT8 branch reads get_kv_i8, never these None slots.
        return [None if k is None else k[r:r + 1] for k in ks], \
               [None if v is None else v[r:r + 1] for v in vs]

    def shift_ring(self, layer_idx, shift_tokens):
        self._rc.shift_ring_row(layer_idx, self._row, shift_tokens)

    def reset(self):
        self._rc.seq_lens[self._row] = 0
        self._rc.window_begs[self._row] = 0


def tp_rank_cache(
    model,
    rank: int,
    base: type = None,
    batch_size: int = 1,
    max_seq_len: int = -1,
    pool_tokens: int = -1,
    idle_lineages: int = 2,
):
    """
    Build the KV cache for a single rank, for a rank-local worker process.

    This is the per-device slice of what ``ExLlamaV2Cache_TP`` would build, without constructing
    the other devices' caches.

    :param model:
        Model whose ``tp_context`` describes the split. The model does not have to be fully loaded --
        only ``tp_context`` and ``config`` are read.

    :param rank:
        Device index this worker owns.

    :param base:
        Cache class to use. Defaults to ``ExLlamaV2Cache_SWA`` when the config has a sliding
        window, otherwise ``ExLlamaV2Cache``.

    :param batch_size:
        Batch size.

    :param max_seq_len:
        Cache length in tokens.

    :return:
        A cache holding only this rank's KV slice, pinned to ``rank``.
    """
    assert model.tp_context is not None, \
        "tp_rank_cache requires a model loaded with a TP context"

    cfg = model.config

    # Unified paged pool (EXL2_KV_POOL, opt-in): one shared page arena per rank
    # instead of per-slot full-depth rows. Hybrid GDN / Qwen4-Exp backbones keep
    # the row path (their recurrent state is not pooled yet).
    if os.environ.get("EXL2_KV_POOL", "0") != "0" \
            and not getattr(cfg, "hybrid_linear_attn", False) \
            and not getattr(cfg.arch.lm, "hc_residual", False):
        _idle = int(os.environ.get("EXL2_KV_POOL_IDLE", str(idle_lineages)))
        return ExLlamaV2Cache_Paged(
            model, batch_size = batch_size, max_seq_len = max_seq_len,
            pool_tokens = pool_tokens, idle_lineages = _idle,
            fixed_device = rank, tp_context = model.tp_context, rank = rank)

    if base is None:
        if getattr(cfg.arch.lm, "nemochonk", False):
            base = ExLlamaV2Cache_Nemo
        elif getattr(cfg.arch.lm, "hc_residual", False):
            base = ExLlamaV2Cache_Qwen4Exp
        elif getattr(cfg, "hybrid_linear_attn", False):
            base = ExLlamaV2Cache_Hybrid
        else:
            base = ExLlamaV2Cache_SWA
    elif base is ExLlamaV2Cache:
        # The MP rank cache must be the SWA base even for non-sliding models
        # (Mistral/Llama/Qwen3): it derives per-layer geometry, allocates on
        # demand (lazy=True leaves the plain cache's k_cache None -> FA2 crash),
        # and hosts the INT8-primary buffers. With sliding_window 0 every layer
        # is a full-attention layer, so it subsumes the plain cache.
        base = ExLlamaV2Cache_SWA

    per_layer_geo = bool(getattr(cfg.arch.lm, "tp_per_layer_geometry", False))

    kwargs = dict(
        model = model,
        batch_size = batch_size,
        max_seq_len = max_seq_len,
        copy_from = None,
        lazy = True,
        fixed_device = rank,
    )
    if getattr(cfg, "hybrid_linear_attn", False):
        # Rank-local GDN state: only this rank's value-head shard.
        from exllamav2.tensor_p import BROADCAST_GDN_V
        va = vb = 0
        for d, a, b in model.tp_context.get_split(BROADCAST_GDN_V):
            if d == rank:
                va, vb = a, b
                break
        kwargs["gdn_v_range"] = (va, vb)
    if not per_layer_geo and base is not ExLlamaV2Cache_SWA:
        # Uniform geometry: pass the narrowed head count directly. The SWA cache takes
        # no num_key_value_heads (it derives per-layer geometry itself) -- mirrors
        # ExLlamaV2Cache_TP. Without this guard, non-Gemma TP archs (Qwen3MoE, Qwen3,
        # Llama) crash here because the MP path always builds an SWA base cache.
        if bool(getattr(cfg.arch.lm, "tp_kv_replicate", False)):
            # Replicated attention: every rank keeps the full KV head count.
            kwargs["num_key_value_heads"] = cfg.num_key_value_heads
        else:
            sp = model.tp_context.get_split(BROADCAST_KV)
            n = 0
            for d, a, b in sp:
                if d == rank:
                    n = b - a
                    break
            kwargs["num_key_value_heads"] = n

    cache = base(**kwargs)
    tp_narrow_cache_to_rank(cache, model.tp_context, rank)
    return _RankCacheView(cache)

class ExLlamaV2Cache_TP(ExLlamaV2CacheBase):

    caches: list[ExLlamaV2CacheBase]

    max_seq_len: int
    batch_size: int

    current_seq_len: int

    def __init__(
        self,
        model: ExLlamaV2,
        base: type = ExLlamaV2Cache,
        batch_size: int = 1,
        max_seq_len: int = -1
    ):
        super().__init__(model, batch_size, max_seq_len, torch.half, 1, 1, False, None)

        assert model.tp_context is not None, \
            "Cannot create TP cache unless model is loaded with load_tp()"

        # Hybrid backbones need the GDN-state cache as the per-device base.
        if base is ExLlamaV2Cache and getattr(model.config, "hybrid_linear_attn", False):
            if getattr(model.config.arch.lm, "nemochonk", False):
                base = ExLlamaV2Cache_Nemo
            elif getattr(model.config.arch.lm, "hc_residual", False):
                base = ExLlamaV2Cache_Qwen4Exp
            else:
                base = ExLlamaV2Cache_Hybrid

        # `num_key_value_heads` is only passed when the model has a single attention geometry.
        # For a per-layer-geometry model (Gemma-4: 16 kv heads on sliding layers, 4 on full
        # layers) the per-device head count differs per layer, so the cache must derive it from
        # get_layer_attn_geometry() and then narrow it to this device's slice.
        per_layer_geo = bool(getattr(model.config.arch.lm, "tp_per_layer_geometry", False))

        self.caches = []
        for idx, a, b in model.tp_context.get_split(BROADCAST_KV):
            if b - a <= 0:
                self.caches.append(None)
                continue
            # ExLlamaV2Cache_SWA takes no num_key_value_heads (it derives per-layer geometry
            # itself); the plain caches do. Pass it only where it is accepted.
            _kwargs = dict(
                model = model,
                batch_size = batch_size,
                max_seq_len = max_seq_len,
                copy_from = None,
                lazy = False,
                fixed_device = idx,
            )
            if not per_layer_geo:
                _kwargs["num_key_value_heads"] = b - a
            cache = base(**_kwargs)
            if per_layer_geo:
                # Narrow each layer's KV head count to this device's slice, using THAT
                # layer's own geometry split. A single split cannot serve both geometries:
                # the sliding layers split 16 kv heads 8/8 while the full-attention layers
                # have only 4 kv heads, so device 1 would get 0 heads on those layers and
                # end up with a zero-width KV buffer.
                for li in range(cache.num_hidden_layers):
                    kvh = cache.layer_num_kv_heads[li]
                    if kvh <= 0:
                        continue
                    _geo = model.tp_context.geometry_keys[li]
                    _sp = model.tp_context.geometry_splits[_geo]["kv"][0]
                    la = lb = 0
                    for _d, _a, _b in _sp:
                        if _d == idx:
                            la, lb = _a, _b
                            break
                    n = max(0, lb - la)
                    cache.layer_num_kv_heads[li] = n
                    hd = cache.layer_head_dims[li]
                    cache.layer_shapes_basic[li] = (cache.batch_size, cache.max_seq_len, n, hd)
                    cache.layer_shapes_wk[li] = (cache.batch_size, cache.max_seq_len, n, hd // cache.weights_per_element_k)
                    cache.layer_shapes_wv[li] = (cache.batch_size, cache.max_seq_len, n, hd // cache.weights_per_element_v)
                    cache.layer_shapes_s[li] = (cache.batch_size, cache.max_seq_len, n, hd // 32)
                # Rebuild the state tensors with the narrowed shapes. Allocate lazily and
                # then build rings + full-attention buffers only: calling create_state_tensors
                # with lazy=False here would transiently allocate a full max_seq_len buffer for
                # every layer, including the sliding ones, which OOMs at 64k.
                cache.key_states = []
                cache.value_states = []
                cache.key_scales = []
                cache.value_scales = []
                cache.create_state_tensors(None, True)
                if hasattr(cache, "_allocate_rings"):
                    cache._allocate_rings()
                    cache._allocate_full_attention()
            self.caches.append(cache)

        # for idx, cache in enumerate(self.caches):
        #     if cache is None: continue
        #     cache.fixed_device = idx
        #     cache.create_state_tensors(copy_from = None, lazy = False)


        # BUG 94: SWA ring bookkeeping (see ExLlamaV2Cache_SWA.window_beg).
        self.window_beg = 0

    @property
    def int8_primary(self):
        return any(getattr(c, "int8_primary", False) for c in self.caches if c is not None)

    @property
    def int8_shadow(self):
        return self.int8_primary

    @property
    def swa_quant(self):
        return any(getattr(c, "swa_quant", False) for c in self.caches if c is not None)

    @property
    def kv_bits(self):
        for c in self.caches:
            if c is not None:
                return getattr(c, "kv_bits", {})
        return {}

    def get_kv_i8(self, layer_idx: int):
        return [c.kv_i8.get(layer_idx) if c is not None else None for c in self.caches]

    def begin_prefill_staging(self, needed: int, row = None):
        for c in self.caches:
            if c is not None:
                c.begin_prefill_staging(needed, row = row)

    def end_prefill_staging(self, row = None):
        for c in self.caches:
            if c is not None:
                c.end_prefill_staging(row = row)

    def i8_staging_active(self, row = None):
        return any(c.i8_staging_active(row = row) for c in self.caches if c is not None)

    def note_i8_fill(self, row, end):
        for c in self.caches:
            if c is not None:
                c.note_i8_fill(row, end)

    def shift_ring(self, layer_idx: int, shift_tokens: int):
        """BUG 94: shift every per-device ring slice (see ExLlamaV2Cache_SWA.shift_ring)."""
        for cache in self.caches:
            if cache is not None:
                cache.shift_ring(layer_idx, shift_tokens)

    def roll_left(self):
        for cache in self.caches:
            cache.roll_left()


    def get_kv_state(
        self,
        layer_idx: int,
        batch_size: int,
        offset: int,
        width: int,
        page_size: int = 0,
        cache_seqlens: torch.Tensor | list[torch.Tensor] | None = None,
        block_table: torch.Tensor | list[torch.Tensor] | None = None
    ) -> (torch.Tensor, torch.Tensor):

        kc, vc = [], []
        for idx, cache in enumerate(self.caches):
            k, v = cache.get_kv_state(
                layer_idx,
                batch_size,
                offset,
                width,
                page_size,
                cache_seqlens[idx] if cache_seqlens else None,
                block_table[idx] if block_table else None
            )
            kc.append(k)
            vc.append(v)
        return kc, vc


    def store_kv_state(
        self,
        layer_idx: int,
        batch_size: int,
        offset: int,
        width: int,
        page_size: int = 0,
        cache_seqlens: torch.Tensor | list[torch.Tensor] | None = None,
        block_table: torch.Tensor | list[torch.Tensor] | None = None
    ):
        for idx, cache in enumerate(self.caches):
            cache.store_kv_state(
                layer_idx,
                batch_size,
                offset,
                width,
                page_size,
                cache_seqlens[idx] if cache_seqlens else None,
                block_table[idx] if block_table else None
            )


    @torch.inference_mode
    def copy_states(
        self,
        target: ExLlamaV2Cache_TP,
        from_column: int,
        from_columns: int,
        to_column: int,
        to_columns: int,
        from_row: int,
        from_rows: int,
        to_row: int,
        to_rows: int
    ):
        for cache, tcache in zip(self.caches, target.caches):
            cache.copy_states(
                tcache,
                from_column,
                from_columns,
                to_column,
                to_columns,
                from_row,
                from_rows,
                to_row,
                to_rows
            )


    def touch_device(self, device):
        raise NotImplementedError()


    def all_tensors(self):
        tensors = []
        for cache in self.caches:
            tensors += cache.all_tensors()
        return tensors


    def reset(self):
        self.current_seq_len = 0
        self.window_beg = 0
        self.end_prefill_staging()


# ===================================================================== unified
# paged KV pool (EXL2_KV_POOL / model.unified_kv_cache, opt-in).
#
# One shared physical page pool replaces the static per-slot rows: arenas of
# (num_pages, 128, kvh, hd) per (layer, side) at the configured precision, and
# per-slot logical->physical page tables. Idle lineages stay GPU-resident in
# the pool, attachable by ANY slot of the same tenant (kv_pool.LineageRegistry
# enforces salt + LoRA isolation; pages carry ownership tags, freed pages are
# zeroed on cross-tenant realloc).
#
# Arena groups: "full" (full-attention layers, pool_tokens capacity) and "swa"
# (sliding layers, ring geometry x (max_batch + idle lineage cap)). All layers
# in a group share ONE logical page id space (allocated in lockstep), so one
# page table per slot per group serves every layer of that group.
#
# Graph contract: arena tensors + device page-table buffers are allocated ONCE
# at load and never reallocated (captured kernels bake their addresses); page
# table CONTENT is refreshed per step on the TP stream (proven by
# mtp/paged_kv_test.py: scattered ids + growth + reshuffle across replays).
# =====================================================================

class ExLlamaV2Cache_Paged(ExLlamaV2CacheBase):
    """Unified paged KV cache. Interface mirrors the row caches' consumption
    surface (key_states/value_states/kv_i8/seq_lens/window_begs) so the TP and
    attention paths can branch on `cache.paged` with minimal churn.

    Subclasses ExLlamaV2CacheBase so model.forward takes the chunked streaming
    path (the BUG 96 contract); the base's row-linear state tensors are NOT
    allocated -- the per-layer arenas below are the storage."""

    paged = True

    def __init__(
        self,
        model: ExLlamaV2,
        batch_size: int = 1,
        max_seq_len: int = -1,
        pool_tokens: int = -1,
        idle_lineages: int = 8,
        page_size: int = 128,
        fixed_device: int | None = None,
        tp_context = None,
        rank: int | None = None,
    ):
        from exllamav2.kv_pool import PageArena, LineageRegistry, PoolError

        cfg = model.config
        # Base-class bookkeeping only (no row-linear tensors): dtype/shape attrs
        # that generic callers read. The arenas below are the real storage.
        super().__init__(model, batch_size, max_seq_len, torch.half, 1, 1, False,
                         None, fixed_device)
        self.model = model
        self.page_size = page_size
        self.batch_size = batch_size
        self.fixed_device = fixed_device
        dev = fixed_device if fixed_device is not None else 0
        self.device = dev

        if max_seq_len == -1:
            max_seq_len = cfg.max_seq_len
        self.max_seq_len = ((max_seq_len + page_size - 1) // page_size) * page_size
        # Pool capacity = the TOTAL token budget (row mode: max_seq_len*batch).
        self.pool_tokens = pool_tokens if pool_tokens > 0 else self.max_seq_len * batch_size
        self.pool_tokens = ((self.pool_tokens + page_size - 1) // page_size) * page_size
        self.idle_lineages = idle_lineages

        self.sliding_window = cfg.sliding_window
        overp = cfg.sliding_window_overp
        if overp is None:
            overp = max(2 * page_size, cfg.max_input_len)
        self.sliding_window_overp = overp
        raw = self.sliding_window + overp
        self.kv_state_size = ((raw + page_size - 1) // page_size) * page_size

        self.num_hidden_layers = cfg.num_hidden_layers
        self.layer_head_dims = []
        self.layer_num_kv_heads = []
        self.is_swa_layer = []
        for i in range(self.num_hidden_layers):
            hd, _, kvh, is_full = cfg.get_layer_attn_geometry(i)
            self.layer_head_dims.append(hd)
            self.layer_num_kv_heads.append(kvh)
            self.is_swa_layer.append(not is_full and self.sliding_window > 0)

        # TP rank narrowing: each rank owns only its slice of the KV heads, under
        # each layer's own geometry (mirrors tp_narrow_cache_to_rank). Applied
        # BEFORE arena allocation so a worker allocates its share, not the whole
        # model's KV. Replicated-attention layers keep the full head count.
        if tp_context is not None and rank is not None:
            _kv_repl_all = bool(getattr(cfg.arch.lm, "tp_kv_replicate", False))
            for li in range(self.num_hidden_layers):
                kvh = self.layer_num_kv_heads[li]
                if kvh <= 0:
                    continue
                if _kv_repl_all or kvh < tp_context.num_devices:
                    continue
                geo = tp_context.geometry_keys[li]
                sp = tp_context.geometry_splits[geo]["kv"][0]
                la = lb = 0
                for d, a, b in sp:
                    if d == rank:
                        la, lb = a, b
                        break
                self.layer_num_kv_heads[li] = max(0, lb - la)
        # Rebuild the base-class per-layer shape lists to the narrowed geometry
        # (callers that read them see this rank's slice, not the full model's).
        self.layer_shapes_basic = []
        self.layer_shapes_wk = []
        self.layer_shapes_wv = []
        self.layer_shapes_s = []
        for li in range(self.num_hidden_layers):
            kvh = self.layer_num_kv_heads[li]
            hd = self.layer_head_dims[li]
            self.layer_shapes_basic.append((batch_size, self.max_seq_len, kvh, hd))
            self.layer_shapes_wk.append((batch_size, self.max_seq_len, kvh, hd))
            self.layer_shapes_wv.append((batch_size, self.max_seq_len, kvh, hd))
            self.layer_shapes_s.append((batch_size, self.max_seq_len, kvh, hd // 32))
        self.shape_basic = self.layer_shapes_basic[0]
        self.shape_wk = self.layer_shapes_wk[0]
        self.shape_wv = self.layer_shapes_wv[0]
        self.shape_s = self.layer_shapes_s[0]

        # Precision resolution: identical rules to ExLlamaV2Cache_SWA.
        _legacy_i8 = os.environ.get("EXL2_KV_INT8", "0") != "0"
        _full, _swa = kv_resolve_modes("EXL2_KV", "EXL2_KV_SWA", _legacy_i8)
        _quant = (_full != (16, 16)) or (_swa != (16, 16))
        if _quant and getattr(cfg, "attn_logit_softcapping", None):
            _full = _swa = (16, 16)
        if _quant:
            _per_layer_geo = bool(getattr(cfg.arch.lm, "tp_per_layer_geometry", False))
            _fused_fp16 = (not _per_layer_geo and cfg.head_dim in (256, 512)
                           and not cfg.use_qk_norm)
            if _fused_fp16:
                _full = _swa = (16, 16)
        self.kv_modes_full = _full
        self.kv_modes_swa = _swa
        self.int8_primary = (_full != (16, 16))
        self.int8_shadow = self.int8_primary
        self.swa_quant = (_swa != (16, 16))

        self.kv_bits = {}
        self.kv_i8 = {}
        self._kv_persist = {}
        self.key_states = [None] * self.num_hidden_layers
        self.value_states = [None] * self.num_hidden_layers

        # Arena page counts. Full group: the whole pool. SWA group: ring depth
        # per active slot + per retained idle lineage (windows are shallow).
        self.max_pages_seq = self.max_seq_len // page_size
        self.ring_pages = self.kv_state_size // page_size
        self.num_pages_full = self.pool_tokens // page_size
        self.num_pages_swa = self.ring_pages * (batch_size + idle_lineages)

        # ---- Load-time prefill headroom guard (2026-12-20 zombie-crash fix) ----
        # The full-group arena scales with num_pages_full and is the dominant VRAM
        # consumer on the master rank (replicated KV keeps the whole pool on every
        # rank). If it consumes all free VRAM, the first long prefill OOMs mid-
        # collective, desyncing the TP group -> NCCL watchdog SIGABRT -> dead-worker
        # cascade -> wedged recovery. Reserve prefill activation headroom by capping
        # the pool depth to what fits, MIN-agreed across ranks so replicated/sharded
        # pools stay consistent. Opt out / tune via EXL2_TP_PREFILL_HEADROOM_MB.
        if self.num_pages_full > 0 and os.environ.get("EXL2_TP_HEADROOM_GUARD", "1") != "0":
            def _nbytes(shape, dtype):
                if not shape:
                    return 0
                n = 1
                for s in shape:
                    n *= s
                return n * torch.empty(0, dtype=dtype).element_size()

            _full_bpp = 0   # full-group bytes per page (scales with num_pages_full)
            _swa_fixed = 0  # SWA-group bytes (fixed; independent of num_pages_full)
            for i in range(self.num_hidden_layers):
                kvh = self.layer_num_kv_heads[i]
                if kvh <= 0:
                    continue
                hd = self.layer_head_dims[i]
                bits = self.kv_modes_swa if self.is_swa_layer[i] else self.kv_modes_full
                if hd not in (64, 128, 256, 512):
                    bits = (16, 16)
                kb, vb = bits
                _np = self.num_pages_swa if self.is_swa_layer[i] else 1
                _b = (_nbytes(kv_storage_shape(_np, page_size, kvh, hd, kb), kv_storage_dtype(kb))
                      + _nbytes(kv_storage_shape(_np, page_size, kvh, hd, vb), kv_storage_dtype(vb))
                      + _nbytes(kv_scale_shape(_np, page_size, kvh, hd, kb), torch.half)
                      + _nbytes(kv_scale_shape(_np, page_size, kvh, hd, vb), torch.half))
                if self.is_swa_layer[i]:
                    _swa_fixed += _b
                else:
                    _full_bpp += _b

            if _full_bpp > 0:
                _free, _total = torch.cuda.mem_get_info(dev)
                _hidden = getattr(cfg, "hidden_size", 4096)
                _chunk = getattr(cfg, "max_input_len", 2048)
                # fp32 residual + post-norm + MLP intermediates live during a prefill
                # chunk; ~8x the fp32 residual covers the transient peak, plus a fixed
                # margin for fragmentation / NCCL / allocator overhead.
                _def_mb = (_chunk * _hidden * 4 * 8) // (1024 ** 2) + 384
                _head_mb = int(os.environ.get("EXL2_TP_PREFILL_HEADROOM_MB",
                                              str(max(_def_mb, 512))))
                _H = _head_mb * 1024 ** 2
                _affordable = max(1, (_free - _swa_fixed - _H) // _full_bpp)
                _capped = min(self.num_pages_full, _affordable)
                _world = tp_context.num_devices if tp_context is not None else 1
                if _world > 1:
                    import torch.distributed as dist
                    if dist.is_available() and dist.is_initialized():
                        _t = torch.tensor([_capped], dtype=torch.int64, device=dev)
                        dist.all_reduce(_t, op=dist.ReduceOp.MIN)
                        _capped = int(_t.item())
                if _capped < self.num_pages_full:
                    _old_tokens = self.pool_tokens
                    self.num_pages_full = _capped
                    self.pool_tokens = _capped * page_size
                    self.max_pages_seq = min(self.max_pages_seq, _capped)
                    self.max_seq_len = self.max_pages_seq * page_size
                    # Rebuild per-layer shape bookkeeping to the capped depth.
                    for li in range(self.num_hidden_layers):
                        kvh = self.layer_num_kv_heads[li]
                        hd = self.layer_head_dims[li]
                        self.layer_shapes_basic[li] = (batch_size, self.max_seq_len, kvh, hd)
                        self.layer_shapes_wk[li] = (batch_size, self.max_seq_len, kvh, hd)
                        self.layer_shapes_wv[li] = (batch_size, self.max_seq_len, kvh, hd)
                        self.layer_shapes_s[li] = (batch_size, self.max_seq_len, kvh, hd // 32)
                    self.shape_basic = self.layer_shapes_basic[0]
                    self.shape_wk = self.layer_shapes_wk[0]
                    self.shape_wv = self.layer_shapes_wv[0]
                    self.shape_s = self.layer_shapes_s[0]
                    print(f"[kv-headroom] rank {rank} capped KV pool {_old_tokens}->"
                          f"{self.pool_tokens} tokens (max_seq_len {self.max_seq_len}); "
                          f"free {_free // 1024 ** 2} MiB, reserving {_head_mb} MiB prefill headroom")

        self.arenas = {
            "full": PageArena("full", self.num_pages_full, page_size),
            "swa": PageArena("swa", self.num_pages_swa, page_size),
        }
        self.registry = LineageRegistry(self.arenas)

        # Per-layer arena tensors (stable addresses; never reallocated). Normal
        # tensors (exit the loader's InferenceMode): grow/zero_dirty zero dirty
        # pages in-place from the scheduler thread outside InferenceMode.
        with torch.inference_mode(False):
            for i in range(self.num_hidden_layers):
                kvh = self.layer_num_kv_heads[i]
                if kvh <= 0:
                    self.kv_bits[i] = (16, 16)
                    continue
                hd = self.layer_head_dims[i]
                bits = self.kv_modes_swa if self.is_swa_layer[i] else self.kv_modes_full
                if hd not in (64, 128, 256, 512):
                    bits = (16, 16)
                self.kv_bits[i] = bits
                npages = self.num_pages_swa if self.is_swa_layer[i] else self.num_pages_full
                kb, vb = bits
                kq = torch.zeros(kv_storage_shape(npages, page_size, kvh, hd, kb),
                                 dtype=kv_storage_dtype(kb), device=dev).contiguous()
                vq = torch.zeros(kv_storage_shape(npages, page_size, kvh, hd, vb),
                                 dtype=kv_storage_dtype(vb), device=dev).contiguous()
                kss = kv_scale_shape(npages, page_size, kvh, hd, kb)
                vss = kv_scale_shape(npages, page_size, kvh, hd, vb)
                ks = torch.zeros(kss, dtype=torch.half, device=dev).contiguous() if kss else None
                vs = torch.zeros(vss, dtype=torch.half, device=dev).contiguous() if vss else None
                self.kv_i8[i] = (kq, vq, ks, vs)
                self._kv_persist[i] = (kb == 16, vb == 16)
                if kb == 16:
                    self.key_states[i] = kq
                if vb == 16:
                    self.value_states[i] = vq

        # Per-slot bookkeeping (same surface as _RankCacheView).
        self.seq_lens = [0] * batch_size
        self.window_begs = [0] * batch_size
        self.current_seq_len = 0
        self.window_beg = 0
        self.lora_ids = [0] * batch_size
        self._slot_lineage = [None] * batch_size   # lineage id bound per slot
        self._slot_salt = [""] * batch_size
        self._slot_lora = [0] * batch_size
        self._slot_ids = [None] * batch_size       # pending lineage ids (scheduler-set)
        self._row_views = {}
        # Host page tables: logical page -> physical page id, per slot/group.
        self.pt_full = [[] for _ in range(batch_size)]
        self.pt_swa = [[] for _ in range(batch_size)]
        # Device page-table buffers (stable addresses; kernels read at replay).
        # Allocate as NORMAL tensors (exit the loader's InferenceMode): the scheduler
        # thread refreshes them in-place (_sync_device_tables) outside InferenceMode
        # on bind/grow/reset, which an inference tensor forbids.
        with torch.inference_mode(False):
            self.pt_full_dev = torch.zeros((batch_size, self.max_pages_seq), dtype=torch.int32, device=dev)
            self.pt_swa_dev = torch.zeros((batch_size, self.ring_pages), dtype=torch.int32, device=dev)

        # Quantized-write scratch: one bounded row per (layer, side) reused by
        # kvq_quant_new (the verified row-linear quantizer), then scattered to
        # arena pages. P2 fuses this into a page-aware kernel.
        self._q_scratch_depth = max(page_size, getattr(cfg, "max_input_len", 2048)) + page_size
        self._q_scratch = {}

        # Per-slot fp16 prefill staging for quantized sides (transient), same
        # contract as the SWA cache: row -> {layer: (1, depth, kvh, hd)}.
        self._i8_stage_k = {}
        self._i8_stage_v = {}
        self._i8_stage_fill = [0] * batch_size
        self._i8_stage_rows = set()
        self._i8_stage_depth = {}
        self._swa_stage_done = set()
        self._lazy_staging = os.environ.get("EXL2_KV_LAZY_STAGING", "1") != "0"

    # ---------------------------------------------------------------- lineage

    def group_of(self, layer: int) -> str:
        return "swa" if self.is_swa_layer[layer] else "full"

    def pages_for(self, n_tokens: int, group: str) -> int:
        depth = self.kv_state_size if group == "swa" else self.pool_tokens
        return min((n_tokens + self.page_size - 1) // self.page_size, depth // self.page_size)

    def set_slot_identity(self, slot: int, salt: str, lora_id: int, ids=None):
        """Scheduler-set pending tenant identity for a slot. Used by _pool_prepare
        when it binds the slot's lineage, so pages carry the real (salt, lora) tag
        and cross-tenant isolation holds. ids (prompt tokens) feed the registry for
        prefix matching. Deterministic: the scheduler fans the same identity to
        every rank."""
        self._slot_salt[slot] = salt
        self._slot_lora[slot] = lora_id
        if ids is not None:
            self._slot_ids[slot] = ids

    def bind_lineage(self, slot: int, lid, ids, pos, salt, lora_id,
                     window_beg: int = 0, prompt_boundary: int = 0, meta=None):
        """Create (or attach) a lineage and bind it to a slot. The slot's page
        tables are built ONLY from the lineage's owned pages (salt+lora gated
        by the registry). Returns the lineage, or None on capacity shortfall."""
        lin = self.registry.lineages.get(lid)
        if lin is None:
            n_full = self.pages_for(pos, "full")
            n_swa = self.pages_for(max(0, pos - window_beg), "swa") if self.sliding_window > 0 else 0
            lin = self.registry.create(lid, ids, pos, salt, lora_id,
                                       {"full": n_full, "swa": n_swa},
                                       window_beg, prompt_boundary, meta)
            if lin is None:
                return None
            self.zero_dirty(lin)
        self.registry.attach(lid, slot, salt, lora_id)
        self._slot_lineage[slot] = lid
        self._slot_salt[slot] = salt
        self._slot_lora[slot] = lora_id
        self.seq_lens[slot] = pos
        self.window_begs[slot] = window_beg
        self.lora_ids[slot] = lora_id
        self._refresh_tables(slot)
        return lin

    def grow(self, slot: int, new_pos: int):
        """Extend the bound lineage's page allocation to cover new_pos (and the
        SWA window fill). On-demand pool allocation — the replacement for the
        row cache's preallocated full depth. Raises on capacity shortfall (the
        scheduler evicts idle lineages first)."""
        lid = self._slot_lineage[slot]
        if lid is None:
            raise PoolError("grow on unbound slot")
        lin = self.registry.lineages[lid]
        for group, need in (
            ("full", self.pages_for(new_pos, "full")),
            ("swa", self.pages_for(min(max(0, new_pos - self.window_begs[slot]),
                                       self.kv_state_size), "swa")
             if self.sliding_window > 0 else 0),
        ):
            have = len(lin.pages.get(group, []))
            if need <= have:
                continue
            arena = self.arenas[group]
            res = arena.alloc(need - have, lid, lin.salt, lin.lora_id)
            if res is None:
                raise PoolError(f"pool capacity exhausted growing {group} "
                                f"({need - have} pages); evict idle lineages")
            ps, dirty = res
            if dirty:
                idx = torch.tensor(dirty, dtype=torch.long, device=self.device)
                for i in range(self.num_hidden_layers):
                    if self.layer_num_kv_heads[i] > 0 and self.group_of(i) == group:
                        for t in self.kv_i8[i]:
                            if t is not None:
                                t.index_fill_(0, idx, 0)
            for _ in lin.attached:
                arena.incref(ps)
            lin.pages.setdefault(group, []).extend(ps)
        lin.pos = new_pos
        self.seq_lens[slot] = new_pos
        self._refresh_tables(slot)

    def unbind_slot(self, slot: int, keep_lineage: bool = True):
        lid = self._slot_lineage[slot]
        if lid is not None:
            self.registry.detach(lid, slot)
            if not keep_lineage:
                self.registry.remove(lid)
        self._slot_lineage[slot] = None
        self.pt_full[slot] = []
        self.pt_swa[slot] = []
        self.seq_lens[slot] = 0
        self.window_begs[slot] = 0
        self._sync_device_tables(slot)

    def zero_dirty(self, lin):
        """Zero pages reported dirty by the allocator (cross-tenant realloc).
        Defense in depth: a freed page's old tenant bytes never become readable
        by a new tenant even through a stale-reference bug."""
        for key, pages in lin.meta.get("dirty_pages", {}).items():
            if not pages:
                continue
            idx = torch.tensor(pages, dtype=torch.long, device=self.device)
            for i in range(self.num_hidden_layers):
                if self.layer_num_kv_heads[i] <= 0 or self.group_of(i) != key:
                    continue
                for t in self.kv_i8[i]:
                    if t is not None:
                        t.index_fill_(0, idx, 0)
        lin.meta["dirty_pages"] = {}

    def _refresh_tables(self, slot: int):
        lid = self._slot_lineage[slot]
        if lid is None:
            self.pt_full[slot] = []
            self.pt_swa[slot] = []
        else:
            self.pt_full[slot] = self.registry.page_table(lid, "full")
            self.pt_swa[slot] = self.registry.page_table(lid, "swa")
        self._sync_device_tables(slot)

    def _sync_device_tables(self, slot: int):
        for host, dev_buf in ((self.pt_full[slot], self.pt_full_dev),
                              (self.pt_swa[slot], self.pt_swa_dev)):
            n = min(len(host), dev_buf.shape[1])
            dev_buf[slot].zero_()
            if n:
                dev_buf[slot, :n].copy_(torch.tensor(host[:n], dtype=torch.int32,
                                                     device=self.device))

    def sync_all_device_tables(self):
        for r in range(self.batch_size):
            self._sync_device_tables(r)

    # ---------------------------------------------------------------- writes

    def _scatter_range(self, arena: torch.Tensor, table: list, start: int, n: int,
                       src: torch.Tensor):
        """Copy src[0, :n] (contiguous logical tokens) into arena pages via the
        slot's page table. Page-granular chunks; tail partial page masked by n."""
        page = self.page_size
        done = 0
        while done < n:
            lp = (start + done) // page
            off = (start + done) % page
            take = min(page - off, n - done)
            phys = table[lp]
            arena[phys, off:off + take].copy_(src[0, done:done + take])
            done += take

    def _gather_range(self, arena: torch.Tensor, table: list, start: int, n: int,
                       dst: torch.Tensor):
        page = self.page_size
        done = 0
        while done < n:
            lp = (start + done) // page
            off = (start + done) % page
            take = min(page - off, n - done)
            phys = table[lp]
            dst[0, done:done + take].copy_(arena[phys, off:off + take])
            done += take

    def _q_scratch_for(self, i: int):
        """Bounded paired scratch row (both sides at their configured bits) for
        the verified row-linear quantizer; written at offset 0, then scattered
        to arena pages. P2 fuses quantize+scatter into one page-aware kernel."""
        s = self._q_scratch.get(i)
        if s is None:
            kb, vb = self.kv_bits[i]
            kvh, hd = self.layer_num_kv_heads[i], self.layer_head_dims[i]
            d = self._q_scratch_depth
            def side(bits):
                q = torch.zeros(kv_storage_shape(1, d, kvh, hd, bits),
                                dtype=kv_storage_dtype(bits), device=self.device)
                ss = kv_scale_shape(1, d, kvh, hd, bits)
                sc = torch.zeros(ss, dtype=torch.half, device=self.device) if ss else None
                return q, sc
            s = (*side(kb), *side(vb))
            self._q_scratch[i] = s
        return s

    def write_kv(self, slot: int, layer: int, k: torch.Tensor, v: torch.Tensor,
                 pos: int, q_len: int):
        """Eager K/V write for one slot's chunk. fp16 sides scatter directly;
        quantized layers quantize through the verified row-linear kernel into a
        bounded scratch (one paired call, exactly the production write path),
        then scatter stripes+scales to the slot's pages."""
        group = self.group_of(layer)
        table = self.pt_swa[slot] if group == "swa" else self.pt_full[slot]
        rel = pos - self.window_begs[slot] if group == "swa" else pos
        kq, vq, ks, vs = self.kv_i8[layer]
        pk, pv = self._kv_persist[layer]
        if pk and pv:
            self._scatter_range(kq, table, rel, q_len, k)
            self._scatter_range(vq, table, rel, q_len, v)
            return
        sqk, ssk, sqv, ssv = self._q_scratch_for(layer)
        kvq_quant_new(k, v, sqk, sqv, ssk, ssv,
                      torch.tensor([0], dtype=torch.int32, device=self.device),
                      1, q_len, self.layer_num_kv_heads[layer], self.layer_head_dims[layer],
                      None)
        self._scatter_range(kq, table, rel, q_len, sqk)
        if ssk is not None:
            self._scatter_range(ks, table, rel, q_len, ssk)
        self._scatter_range(vq, table, rel, q_len, sqv)
        if ssv is not None:
            self._scatter_range(vs, table, rel, q_len, ssv)

    def gather_kv(self, slot: int, layer: int, start: int, n: int):
        """Gather a logical range into a fresh contiguous (1, n, kvh, hd) tensor
        (fp16 side) or (stripes, scales) tuple at storage precision. Transient
        eager path — graph mode reads arenas directly via page tables (P2)."""
        group = self.group_of(layer)
        table = self.pt_swa[slot] if group == "swa" else self.pt_full[slot]
        rel = start - self.window_begs[slot] if group == "swa" else start
        kq, vq, ks, vs = self.kv_i8[layer]
        kvh, hd = self.layer_num_kv_heads[layer], self.layer_head_dims[layer]
        kb, vb = self.kv_bits[layer]
        out = []
        for q, s, bits in ((kq, ks, kb), (vq, vs, vb)):
            t = torch.empty(kv_storage_shape(1, n, kvh, hd, bits),
                            dtype=kv_storage_dtype(bits), device=self.device)
            self._gather_range(q, table, rel, n, t)
            if s is not None:
                sc = torch.empty(kv_scale_shape(1, n, kvh, hd, bits),
                                 dtype=torch.half, device=self.device)
                self._gather_range(s, table, rel, n, sc)
                out.append((t, sc))
            else:
                out.append(t)
        return out[0], out[1]

    def snapshot_swa_ring_paged(self, slot: int):
        """Pinned-host snapshot of ONE slot's bounded SWA ring (prompt-boundary
        rewind). Pool mode stores SWA in a SHARED arena (num_pages_swa = ring_pages
        × (batch + idle)); cloning the arena tensors whole (the row-mode path) pins
        the entire multi-lineage arena per slot on every rank -> host OOM, and a
        whole-arena copy-back would clobber other slots. Gather only this slot's
        valid ring [window_beg, seq) through its page table into bounded host
        buffers. Returns (backup, seq, wb, n); backup maps layer -> tuple of pinned
        tensors aligned with kv_i8[layer] (stripes+scales or fp16)."""
        seq = int(self.seq_lens[slot]); wb = int(self.window_begs[slot])
        n = max(0, min(seq - wb, self.kv_state_size))
        table = list(self.pt_swa[slot])
        backup = {}
        with torch.inference_mode():
            for l in range(self.num_hidden_layers):
                if not self.is_swa_layer[l]:
                    continue
                ts = [t for t in self.kv_i8.get(l, ()) if t is not None]
                if not ts:
                    ts = [self.key_states[l], self.value_states[l]]
                snaps = []
                for t in ts:
                    g = torch.empty((1, n) + tuple(t.shape[2:]), dtype=t.dtype, device=t.device)
                    if n:
                        self._gather_range(t, table, 0, n, g)
                    s = torch.empty(g.shape, dtype=g.dtype, pin_memory=True)
                    s.copy_(g, non_blocking=True)
                    snaps.append(s)
                backup[l] = tuple(snaps)
            torch.cuda.synchronize()
        return backup, seq, wb, n

    def restore_swa_ring_paged(self, slot: int, backup, seq: int, wb: int, n: int):
        """Scatter a bounded slot ring snapshot back into this slot's pages and
        rewind its frontier to (seq, wb). Rebinds/grows the lineage to seq so the
        slot owns ring_pages covering the restored window, then writes the saved
        ring at ring-relative [0, n) through the refreshed page table."""
        lid = self._slot_lineage[slot]
        if lid is None:
            self.bind_lineage(slot, ("slot", slot), self._slot_ids[slot] or [], 0,
                              self._slot_salt[slot], self._slot_lora[slot], window_beg=wb)
        self.window_begs[slot] = wb
        self.grow(slot, seq)
        table = list(self.pt_swa[slot])
        with torch.inference_mode():
            for l, snaps in backup.items():
                ts = [t for t in self.kv_i8.get(l, ()) if t is not None]
                if not ts:
                    ts = [self.key_states[l], self.value_states[l]]
                for t, s in zip(ts, snaps):
                    if n:
                        g = s.to(t.device, non_blocking=True)
                        self._scatter_range(t, table, 0, n, g)
            torch.cuda.synchronize()
        self.seq_lens[slot] = seq
        if self.batch_size == 1:
            self.current_seq_len = seq
        if hasattr(self, "invalidate_swa_staging"):
            self.invalidate_swa_staging()

    # ---------------------------------------------------------------- consumption surface
    # The TP / attention paths branch on cache.paged. These methods mirror the
    # row caches' surface (get_kv_state / get_kv_i8 / staging / row_view) so the
    # forward paths can consume the pool with minimal churn.

    def _pt_dev_row(self, slot: int, group: str):
        """One slot's device page table as a (1, stride) view (kernel batch=1)."""
        buf = self.pt_swa_dev if group == "swa" else self.pt_full_dev
        return buf[slot:slot + 1]

    def _arena_depth(self, group: str) -> int:
        return (self.num_pages_swa if group == "swa" else self.num_pages_full) * self.page_size

    def get_kv_i8(self, layer_idx: int):
        """Rank-local quantized primary: one-element list (the arena tuple). The
        graph/eager INT8 branches read [idx] with idx=0 on a rank-local cache."""
        return [self.kv_i8.get(layer_idx)]

    def get_kv_state(self, layer_idx, batch_size, offset, width, page_size=0,
                     cache_seqlens=None, block_table=None):
        """fp16 sides expose their arena (paged FI plans/wrappers read it via the
        page tables); quantized sides expose None (the INT8 branch reads
        get_kv_i8). During INT8-primary prefill the full layers expose their
        contiguous fp16 staging so the eager FI prefill attention is unchanged."""
        i = layer_idx
        if i not in self.kv_i8:
            return [None], [None]
        # INT8-primary full layer with live staging: hand the staging buffer to
        # the eager prefill attention (same contract as _RowCacheView).
        if (not self.is_swa_layer[i] and self.int8_primary and self._i8_stage_rows):
            sk = self._i8_stage_k.get(0, {})
            if i in sk:
                return [sk[i]], [self._i8_stage_v[0][i]]
        kq, vq, ks, vs = self.kv_i8[i]
        pk, pv = self._kv_persist[i]
        return ([kq if pk else None], [vq if pv else None])

    # -- INT8-primary fp16 prefill staging (paged dequant from the arena) --

    def _staging_active(self) -> bool:
        return bool(self.int8_primary or self.swa_quant)

    def _stage_sides(self, i: int):
        pk, pv = self._kv_persist.get(i, (True, True))
        return (not pk, not pv)

    def _stage_depth(self, i: int, depth: int) -> int:
        return self.kv_state_size if self.is_swa_layer[i] else depth

    def _stage_dequant(self, i: int, r: int, fill: int, seq: int, kdst, vdst):
        """Restore staging [fill, seq) of layer i from the paged primary via the
        page-aware dequant kernel (logical positions; SWA staging is already in
        ring-relative coordinates)."""
        if seq <= fill:
            return
        group = self.group_of(i)
        kq, vq, ks, vs = self.kv_i8[i]
        kvh = self.layer_num_kv_heads[i]
        hd = self.layer_head_dims[i]
        pt = self._pt_dev_row(r, group)
        kvq_dequant(kq, vq, ks, vs, kdst, vdst, fill, seq - fill, kvh, hd,
                    page_table=pt, pt_stride=pt.shape[1])

    def _stage_layer_lazy(self, row, i):
        _lazy_stage_layer(self, row, i, self._stage_dequant)

    def begin_prefill_staging(self, needed: int, row: int | None = None,
                              rows: list | None = None):
        if not self._staging_active():
            return
        page = self.page_size
        grid = max(page, 4096)
        depth = ((max(needed, page) + grid - 1) // grid) * grid
        depth = min(depth, self.max_seq_len)
        if row is not None:
            self._begin_prefill_staging_row(row, depth)
            return
        if rows is not None and self._lazy_staging:
            for _r in rows:
                self._begin_prefill_staging_row(_r, depth)
            return
        self._begin_prefill_staging_row(0, depth)

    def _begin_prefill_staging_row(self, row: int, depth: int):
        sk = self._i8_stage_k.setdefault(row, {})
        sv = self._i8_stage_v.setdefault(row, {})
        _grew = False
        if self._lazy_staging:
            self._i8_stage_depth[row] = depth
            self._i8_stage_k[row] = {}
            self._i8_stage_v[row] = {}
            self._i8_stage_rows.add(row)
            self._i8_stage_fill[row] = 0
            if not any(self.is_swa_layer):
                return
        _rewound = self.seq_lens[row] < self._i8_stage_fill[row]
        with torch.inference_mode():
            for i in range(self.num_hidden_layers):
                if i not in self.kv_i8:
                    continue
                if self._lazy_staging and not self.is_swa_layer[i]:
                    continue
                stage_k, stage_v = self._stage_sides(i)
                if not (stage_k or stage_v):
                    continue
                idepth = self._stage_depth(i, depth)
                kvh = self.layer_num_kv_heads[i]
                hd = self.layer_head_dims[i]
                shape = (1, idepth, kvh, hd)
                _fresh = False
                if stage_k:
                    cur = sk.get(i)
                    if cur is None or cur.shape[1] < idepth:
                        _grew = True
                        _fresh = True
                        sk[i] = torch.zeros(shape, dtype=self.dtype, device=self.device).contiguous()
                else:
                    sk[i] = self.key_states[i]
                if stage_v:
                    cur = sv.get(i)
                    if cur is None or cur.shape[1] < idepth:
                        _grew = True
                        _fresh = True
                        sv[i] = torch.zeros(shape, dtype=self.dtype, device=self.device).contiguous()
                else:
                    sv[i] = self.value_states[i]
                if self.is_swa_layer[i]:
                    if _fresh or row not in self._swa_stage_done:
                        self._stage_dequant(i, row, 0, idepth, sk[i][0], sv[i][0])
                        self._swa_stage_done.add(row)
                    self._i8_stage_rows.add(row)
                    continue
                if _fresh:
                    self._i8_stage_fill[row] = 0
                seq = min(self.seq_lens[row], idepth)
                fill = 0 if _rewound else self._i8_stage_fill[row]
                if seq > fill:
                    self._stage_dequant(i, row, fill, seq, sk[i][0, fill:seq], sv[i][0, fill:seq])
                self._i8_stage_fill[row] = max(fill, seq)
                self._i8_stage_rows.add(row)
        torch.cuda.synchronize(self.device)
        if _grew:
            with torch.cuda.device(self.device):
                torch.cuda.empty_cache()

    def end_prefill_staging(self, row: int | None = None):
        if not self._staging_active():
            return
        if row is not None:
            self._i8_stage_rows.discard(row)
            self._i8_stage_k.pop(row, None)
            self._i8_stage_v.pop(row, None)
            self._i8_stage_depth.pop(row, None)
            self._swa_stage_done.discard(row)
            if row < len(self._i8_stage_fill):
                self._i8_stage_fill[row] = 0
        else:
            self._i8_stage_rows.clear()
            self._i8_stage_k.clear()
            self._i8_stage_v.clear()
            self._swa_stage_done.clear()
            self._i8_stage_fill = [0] * self.batch_size
        with torch.cuda.device(self.device):
            torch.cuda.empty_cache()

    def i8_staging_active(self, row: int | None = None) -> bool:
        if not self._staging_active():
            return False
        if row is not None:
            return row in self._i8_stage_rows
        return bool(self._i8_stage_rows)

    def note_i8_fill(self, row: int, end: int):
        if self._staging_active() and row < len(self._i8_stage_fill) \
                and end > self._i8_stage_fill[row]:
            self._i8_stage_fill[row] = end

    def invalidate_swa_staging(self):
        if not self.swa_quant:
            return
        self._swa_stage_done.clear()

    def row_view(self, row: int):
        v = self._row_views.get(row)
        if v is None:
            v = self._row_views[row] = _PagedRowView(self, row)
        return v

    def shift_ring(self, layer_idx: int, shift_tokens: int):
        # Paged SWA rotation is whole-slot (all SWA layers share one logical page
        # space) and is driven ONCE by the ring-prep call sites via swa_shift.
        # The per-layer row-path calls are no-ops here.
        pass

    def shift_ring_row(self, layer_idx: int, row: int, shift_tokens: int):
        pass

    def truncate_row(self, row: int, pos: int):
        self.truncate(row, pos)

    # ---------------------------------------------------------------- SWA ring

    def swa_shift(self, slot: int, shift: int):
        """Page-granular ring rotation: drop the oldest shift/page_size window
        pages, append fresh ones, rotate the page table. Replaces the row
        cache's physical memmove (shift_ring_row) with O(pages) table work.
        Deterministic per rank (same inputs -> same table), zero traffic."""
        page = self.page_size
        assert shift % page == 0 and 0 < shift < self.kv_state_size
        lid = self._slot_lineage[slot]
        lin = self.registry.lineages[lid]
        sp = shift // page
        old = lin.pages["swa"]
        dropped, kept = old[:sp], old[sp:]
        arena = self.arenas["swa"]
        res = arena.alloc(sp, lid, lin.salt, lin.lora_id)
        if res is None:
            raise RuntimeError("SWA rotation: no free window pages (evict idle lineages)")
        fresh, dirty = res
        if dirty:
            idx = torch.tensor(dirty, dtype=torch.long, device=self.device)
            for i in range(self.num_hidden_layers):
                if self.layer_num_kv_heads[i] > 0 and self.is_swa_layer[i]:
                    for t in self.kv_i8[i]:
                        if t is not None:
                            t.index_fill_(0, idx, 0)
        lin.pages["swa"] = kept + fresh
        # Refs: the lineage base ref + one per attached slot. Fresh pages were
        # allocated with the base ref only; attached slots gain theirs here.
        n_attached = len(lin.attached)
        for _ in range(1 + n_attached):
            arena.decref(dropped)
        for _ in range(n_attached):
            arena.incref(fresh)
        self.window_begs[slot] += shift
        self._refresh_tables(slot)

    # ---------------------------------------------------------------- bookkeeping

    def truncate(self, slot: int, pos: int):
        """Bookkeeping-only rewind (unread tail ignored via seq_len), same
        contract as truncate_row. Pages stay owned (the lineage may extend)."""
        self.seq_lens[slot] = pos
        if self.sliding_window > 0:
            self.window_begs[slot] = min(self.window_begs[slot], pos)
        lid = self._slot_lineage[slot]
        if lid is not None:
            self.registry.lineages[lid].pos = pos

    def reset_slot(self, slot: int):
        self.unbind_slot(slot, keep_lineage=False)

    def reset(self):
        for r in range(self.batch_size):
            self.reset_slot(r)
        self.current_seq_len = 0
        self.window_beg = 0

    def all_tensors(self):
        ts = [self.pt_full_dev, self.pt_swa_dev]
        for i in range(self.num_hidden_layers):
            ts += [t for t in self.kv_i8.get(i, ()) if t is not None]
        return ts

    def footprint(self):
        return sum(t.numel() * t.element_size() for t in self.all_tensors())

    def stats(self):
        s = self.registry.stats()
        s["pool_tokens"] = self.pool_tokens
        s["max_seq_len"] = self.max_seq_len
        return s


class _PagedRowView(ExLlamaV2CacheBase):
    """One slot of a paged cache presented as a batch-1 cache (the eager scalar
    prefill / batched eager fallback contract). Unlike _RowCacheView there is no
    row-linear storage to narrow: the arenas are shared and every read goes
    through the slot's page table, so the view only remaps bookkeeping and hands
    the paged attention path the slot index."""

    def __init__(self, paged_cache, row: int):
        self._rc = paged_cache
        self._row = row

    def __getattr__(self, name):
        return getattr(self._rc, name)

    @property
    def batch_size(self):
        return 1

    @property
    def current_seq_len(self):
        return self._rc.seq_lens[self._row]

    @current_seq_len.setter
    def current_seq_len(self, value):
        self._rc.seq_lens[self._row] = int(value)

    @property
    def window_beg(self):
        return self._rc.window_begs[self._row]

    @window_beg.setter
    def window_beg(self, value):
        self._rc.window_begs[self._row] = int(value)

    def get_kv_i8(self, layer_idx):
        return [self._rc.kv_i8.get(layer_idx)]

    def get_kv_state(self, layer_idx, batch_size, offset, width, page_size=0,
                     cache_seqlens=None, block_table=None):
        i = layer_idx
        if i not in self._rc.kv_i8:
            return [None], [None]
        if (not self._rc.is_swa_layer[i] and self._rc.int8_primary
                and self._row in self._rc._i8_stage_rows):
            sk = self._rc._i8_stage_k.get(self._row, {})
            if i in sk:
                return [sk[i]], [self._rc._i8_stage_v[self._row][i]]
            if (self._rc._lazy_staging and self._row in self._rc._i8_stage_depth
                    and not self._rc.is_swa_layer[i]):
                self._rc._stage_layer_lazy(self._row, i)
                sk = self._rc._i8_stage_k.get(self._row, {})
                if i in sk:
                    return [sk[i]], [self._rc._i8_stage_v[self._row][i]]
        kq, vq, ks, vs = self._rc.kv_i8[i]
        pk, pv = self._rc._kv_persist[i]
        return ([kq if pk else None], [vq if pv else None])

    def begin_prefill_staging(self, needed, row=None):
        self._rc.begin_prefill_staging(needed, row=self._row)

    def end_prefill_staging(self, row=None):
        self._rc.end_prefill_staging(row=self._row)

    def i8_staging_active(self, row=None):
        return self._rc.i8_staging_active(self._row)

    def note_i8_fill(self, row, end):
        self._rc.note_i8_fill(self._row, end)

    def shift_ring(self, layer_idx, shift_tokens):
        pass  # whole-slot rotation driven by the ring-prep call site

    def reset(self):
        self._rc.seq_lens[self._row] = 0
        self._rc.window_begs[self._row] = 0
