from __future__ import annotations
import os
import torch
import torch.nn as nn
from exllamav2.config import ExLlamaV2Config
from exllamav2.stloader import STFile
from exllamav2.compat import safe_move_tensor

from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from exllamav2.model import ExLlamaV2
    from exllamav2.lora import ExLlamaV2Lora

def _torch_device(idx: int) -> str:
    if idx == -1: return "cpu"
    return f"cuda:{idx}"


class ExLlamaV2Module:

    config: ExLlamaV2Config
    key: str
    alt_key: str | None
    device_idx: int | list
    footprint: int
    submodules: list[ExLlamaV2Module]
    assumed_footprint: int

    def __init__(
        self,
        model: ExLlamaV2,
        key: str,
        archparams = None,
    ):

        if archparams is None:
            archparams = model.config.arch.lm
        self.archparams = archparams

        self.model = model
        self.key = key
        self.alt_key = None
        self.footprint = -1
        self.submodules = []


    def numel(self): raise(NotImplementedError())
    def load(self, device_context: bool): raise(NotImplementedError())
    def unload(self): raise(NotImplementedError())
    def scratch_space_fixed(self): raise(NotImplementedError())
    def scratch_space_tp(self): raise(NotImplementedError())
    def scratch_space(self): raise(NotImplementedError())

    def forward(self,
                hidden_states,
                cache = None,
                attn_params = None,
                past_len = None,
                intermediates = None,
                loras = None):
        raise(NotImplementedError())


    def device(self) -> str:
        return _torch_device(self.device_idx)


    def load_multi(self,
                   key: str,
                   keys: list[str],
                   measure: bool = False,
                   cpu: bool = False) -> int | dict[str: torch.Tensor]:

        tensors = {}
        submap = {}
        submap_i = {}
        size = 0

        # key = self.key if override_key is None else override_key

        for k in keys:
            ck = key + "." + k
            if ck in self.model.config.tensor_file_map:
                submap[k] = self.model.config.tensor_file_map[ck]

        for k, v in submap.items():
            if v not in submap_i:
                submap_i[v] = []
            submap_i[v].append(k)

        for v, ks in submap_i.items():
            stfile = STFile.open(v, keymap = self.model.config.arch.keymap)
            for k in ks:
                if measure:
                    size += stfile.measure(key + "." + k)
                else:
                    tensors[k] = stfile.get_tensor(key + "." + k, device = self.device() if not cpu else "cpu")

        return size if measure else tensors


    def load_weight(
        self,
        override_key: str | None = None,
        cpu: bool = False
    ):

        if override_key is not None:
            keys = [override_key]
        else:
            keys = [self.key]
            if self.alt_key is not None:
                keys += [self.alt_key]

        for key in keys:

            # EXL2

            if key + ".q_weight" in self.model.config.tensor_file_map:
                qtensors = self.load_multi(key, ["q_weight", "q_invperm", "q_scale", "q_scale_max", "q_groups", "q_perm", "bias",
                                                 "q_uniform_bits", "q_group_size", "q_hadamard", "q_awq_scale"], cpu = cpu)
                if os.environ.get("EXL2_LOAD_DEBUG"):
                    _ip = qtensors["q_invperm"]
                    print(f"[load_weight] {key} invperm shape={tuple(_ip.shape)} dtype={_ip.dtype} dev={_ip.device}", flush = True)
                    if _ip.device.type == "cuda":
                        torch.cuda.synchronize(_ip.device)
                qtensors["q_perm"] = torch.argsort(qtensors["q_invperm"]).to(torch.int)
                return qtensors

            # GPTQ

            if key + ".qweight" in self.model.config.tensor_file_map:
                qtensors = self.load_multi(key, ["qweight", "qzeros", "scales", "g_idx", "bias"], cpu = cpu)
                if "bias" in qtensors and torch.all(qtensors["bias"].eq(0)):
                    del qtensors["bias"]
                qtensors["scales"] = qtensors["scales"].half()
                return qtensors

            # Torch

            if key + ".weight" in self.model.config.tensor_file_map:
                if key + ".bias" in self.model.config.tensor_file_map:
                    tensors = self.load_multi(key, ["weight", "bias"], cpu = cpu)
                    tensor = tensors["weight"].half()
                    bias = tensors["bias"].half()
                    if self.model.config.arch.orig_weights_transposed and len(tensor.shape) == 2:
                        tensor = tensor.T
                    return nn.Parameter(tensor, requires_grad = False), nn.Parameter(bias, requires_grad = False)
                else:
                    tensors = self.load_multi(key, ["weight"], cpu = cpu)
                    tensor = tensors["weight"].half()
                    # if self.model.config.arch.orig_weights_transposed:
                    #     tensor = tensor.T
                    tensor = self._maybe_fuse_gate(tensor, cpu = cpu)
                    return nn.Parameter(tensor, requires_grad = False)

            # No weights found for key

        return None


    def _maybe_fuse_gate(self, tensor: torch.Tensor, cpu: bool = False) -> torch.Tensor:
        """
        Muse-Glimmer: interleave the separate ``self_attn.gate_proj`` weight into q_proj so
        the output gate rides the Qwen3.5 fused-gate path. q_proj is (nq*hd, H); gate_proj is
        (nq*hd, H). The fused layout is per-head [q(hd), gate(hd)] rows, matching the
        ``view(rows, nq, 2*hd)`` peel in attn.py. Only the fp16/BF16 load path needs this --
        the EXL2.5 converter quantizes the already-fused weight, so quantized checkpoints
        carry the fused q_proj directly.
        """
        gk = getattr(self, "_gate_fuse_key", None)
        if gk is None or gk + ".weight" not in self.model.config.tensor_file_map:
            return tensor
        gate = self.load_multi(gk, ["weight"], cpu = cpu)["weight"].half()
        nq, hd = self._gate_fuse_heads, self._gate_fuse_hd
        q = tensor.view(nq, hd, -1)
        g = gate.view(nq, hd, -1)
        fused = torch.stack((q, g), dim = 1).reshape(nq * 2 * hd, -1)
        return fused.contiguous()


    def load_weight_fused(
        self,
        f_key: str,
        f_beg: int,
        f_end: int,
        in_feat: int,
        out_feat: int,
        altpack_qkv: bool
    ):
        res = []
        for key in [f_key, f_key + ".weight", f_key + ".bias"]:

            cfg = self.model.config
            filename = cfg.tensor_file_map.get(key)
            if not filename: continue

            stfile = STFile.open(filename, keymap = cfg.arch.keymap)

            # Fused 3D expert tensors (Qwen4-Exp / Gemma-4 MoE: gate_up_proj
            # [E, 2I, H], down_proj [E, H, I]) slice along the FLATTENED row axis.
            # Read ONLY the expert's rows: materialising the full [E, ...] tensor
            # per expert is O(E^2) I/O (512 experts x 3.4 GB reads never finishes).
            shape = stfile.header[key]["shape"]
            if len(shape) == 3 and not altpack_qkv and not cfg.arch.orig_weights_transposed:
                tensor = stfile.get_tensor_slice(key, device = "cpu", start = f_beg, end = f_end, out_dtype = torch.half)
            else:
                tensor = stfile.get_tensor(key, device = "cpu", out_dtype = torch.half)

                if cfg.arch.orig_weights_transposed and len(tensor.shape) == 2:
                    tensor = tensor.T

                if len(tensor.shape) == 3:
                    tensor = tensor.reshape(-1, tensor.shape[-1])

                if altpack_qkv:
                    ts = tensor.shape
                    h, gs, d = cfg.num_key_value_heads, cfg.num_key_value_groups + 2, cfg.head_dim
                    tensor = tensor.view(h, gs, d, -1).transpose(0, 1).reshape(ts)

                tensor = tensor[f_beg:f_end]

                if altpack_qkv:
                    ts = tensor.shape
                    h, gs, d = cfg.num_key_value_heads, (f_end - f_beg) // cfg.num_key_value_heads // cfg.head_dim, cfg.head_dim
                    tensor = tensor.view(gs, h, d, -1).transpose(0, 1).reshape(ts)

            if not key.endswith(".bias"):
                if in_feat != out_feat and \
                    tensor.shape[1] == out_feat and \
                    tensor.shape[0] == in_feat:
                    tensor = tensor.T

            tensor = safe_move_tensor(tensor.contiguous(), self.device())
            res.append(nn.Parameter(tensor, requires_grad = False))

        if len(res) == 2: return res[0], res[1]
        if len(res) == 1: return res[0]
        return None


    def weight_footprint(self) -> int:

        if self.footprint == -1:

            keys = [self.key]
            if self.alt_key is not None:
                keys += [self.alt_key]

            for key in keys:

                # EXL2

                if key + ".q_weight" in self.model.config.tensor_file_map:
                    self.footprint = self.load_multi(key, ["q_weight", "q_invperm", "q_scale", "q_scale_max", "q_groups", "q_perm", "q_perm", "bias"], measure = True)

                # GPTQ

                elif key + ".qweight" in self.model.config.tensor_file_map:
                    self.footprint = self.load_multi(key, ["qweight", "qzeros", "scales", "g_idx", "bias"], measure = True)

                # Torch

                elif key + ".weight" in self.model.config.tensor_file_map:
                    self.footprint = self.load_multi(key, ["weight", "bias"], measure = True)
                    # Muse-Glimmer: the fused gate_proj rides inside q_proj's footprint.
                    gk = getattr(self, "_gate_fuse_key", None)
                    if gk is not None and gk + ".weight" in self.model.config.tensor_file_map:
                        self.footprint += self.load_multi(gk, ["weight"], measure = True)

                if self.footprint != -1: break

            # Error

            if self.footprint == -1:
                # raise ValueError("Unknown tensor type: " + self.key)
                return self.assumed_footprint

        return self.footprint


    def set_device_idx(self, idx: int | None):
        self.device_idx = idx


    def is_quant(self) -> bool:
        return False


    def reload(self):
        self.unload()
        self.load()


class Intervention(ExLlamaV2Module):

    inner: ExLlamaV2Module

    def __init__(self, inner: ExLlamaV2Module, pre_forward = None, post_forward = None):
        super().__init__(inner.model, inner.key)

        self.inner = inner
        self.pre_forward = pre_forward
        self.post_forward = post_forward

        self.device_idx = self.inner.device_idx
        if hasattr(self.inner, "padding"): self.padding = self.inner.padding

    def numel(self): return self.inner.numel()
    def load(self): return self.inner.load()
    def unload(self): return self.inner.unload()
    def scratch_space_fixed(self): return self.inner.scratch_space_fixed()
    def scratch_space_tp(self): return self.inner.scratch_space_fixed()
    def scratch_space(self): return self.inner.scratch_space()
    def device(self): return self.inner.device()
    def set_device_idx(self, idx: int): raise NotImplementedError()
    def weight_footprint(self): return self.inner.weight_footprint()
    def reload(self): return self.inner.reload()
    def is_quant(self): return self.inner.is_quant()

    def forward(self, hidden_states, *args, **kwargs):

        if self.pre_forward:
            dev = hidden_states.device
            hidden_states = self.pre_forward(hidden_states, *args, **kwargs)
            hidden_states = safe_move_tensor(hidden_states, dev)

        hidden_states = self.inner.forward(hidden_states, *args, **kwargs)

        if self.post_forward:
            dev = hidden_states.device
            hidden_states = self.post_forward(hidden_states, *args, **kwargs)
            hidden_states = safe_move_tensor(hidden_states, dev)

        return hidden_states
