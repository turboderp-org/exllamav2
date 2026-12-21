from exllamav2.model import \
(
    ExLlamaV2Embedding,
    ExLlamaV2PosEmbedding,
    ExLlamaV2Attention,
    ExLlamaV2GatedDeltaNet,
    ExLlamaV2MLP,
    ExLlamaV2MoEMLP,
    ExLlamaV2ParallelDecoder,
    ExLlamaV2Linear,
    ExLlamaV2RMSNorm,
    ExLlamaV2LayerNorm
)
from exllamav2.layer_scalar import ExLlamaV2LayerScalar
from exllamav2.qwen4_exp import (
    ExLlamaV2HyperConnection,
    ExLlamaV2QSAAttention,
    ExLlamaV2Qwen4MoE,
    ExLlamaV2PLELayer,
)
from exllamav2.gemma4_moe import ExLlamaV2Gemma4MoEBlock

from exllamav2.version import __version__

import torch
import os, glob, shutil, json
from safetensors import safe_open
from safetensors.torch import save_file
from exllamav2.conversion.bot_status import print_stage
from safetensors import SafetensorError

def _tsize(t):

    return t.nelement() * t.element_size()

def _dsize(d):

    size = 0
    for _, v in d.items(): size += _tsize(v)
    return size


def get_f_module(job, module):

    if module is None: return None

    mod_dict = {}
    module.load()
    w = module.get_weight()

    # Unweighted head norms (Gemma-4 `v_norm`) have no tensor to save at all.
    if w is None:
        return None

    # Compile unloads each module right after extraction, so these pass-through
    # weights must be independent CPU copies — not views of the loaded module.
    # Layer scalars are stored under their own name, not `<key>.weight`.
    if isinstance(module, ExLlamaV2LayerScalar):
        mod_dict[module.key] = w.detach().to("cpu", copy = True)
        return mod_dict

    if isinstance(w, tuple):
        mod_dict[module.key + ".weight"] = w[0].detach().to("cpu", copy = True)
        mod_dict[module.key + ".bias"] = w[1].detach().to("cpu", copy = True)
    else:
        mod_dict[module.key + ".weight"] = w.detach().to("cpu", copy = True)

    return mod_dict


def get_q_module(job, module):

    mod_dict = {}
    filename = os.path.join(job["out_dir"], "out_tensor/" + module.key + ".safetensors")
    with safe_open(filename, framework = "pt", device = "cpu") as f:
        for k in f.keys():
            mod_dict[k] = f.get_tensor(k)
    return mod_dict


@torch.inference_mode()
def compile_model(job, save_fn, model):

    cfg = model.config

    # Compile only reads weights (quantized tensors from disk via get_q_module,
    # fp16 pass-through from the working checkpoint) and writes shards — no GPU
    # compute is needed. Drop any weights the quant phase left resident, then
    # load/unload one module at a time (below) so a large MoE model never
    # accumulates on a single GPU. NemoChonk's 512-expert fused blocks OOMed
    # GPU 0 here when the quant model stayed resident and blocks piled up.
    for m in model.modules:
        m.unload()
    torch.cuda.empty_cache()

    out_dict = {}
    current_size = 0
    file_index = 1
    index = 0
    shard_bytes = job["shard_size"] * 1024 ** 2

    extra_tensors = []
    if cfg.arch.mmp_prefix:
        extra_tensors += [k for k in cfg.tensor_file_map.keys() if k.startswith(cfg.arch.mmp_prefix)]
    if cfg.arch.vt_prefix:
        extra_tensors += [k for k in cfg.tensor_file_map.keys() if k.startswith(cfg.arch.vt_prefix)]
    # Built-in MTP drafter tensors (Qwen3.5 mtp.*): copied through unquantized (fp16)
    # for the built-in drafter (mtp_qwen35.py). newplan.md P6.
    if getattr(cfg.arch, "mtp_prefix", ""):
        extra_tensors += [k for k in cfg.tensor_file_map.keys() if k.startswith(cfg.arch.mtp_prefix)]
    extra_tensors_size = 0

    # Track which keys land in each temp shard so a correct index can be written
    # after the shards are renamed (the source HF index maps the ORIGINAL fp16
    # names to the ORIGINAL shard count -- copying it verbatim is bogus).
    shard_keys = {}
    total_size = 0

    while index < len(model.modules) or len(extra_tensors):

        if index < len(model.modules):

            module = model.modules[index]

            if isinstance(module, ExLlamaV2Embedding):

                d = get_f_module(job, module); out_dict.update(d); current_size += _dsize(d)

            if isinstance(module, ExLlamaV2PosEmbedding):

                d = get_f_module(job, module); out_dict.update(d); current_size += _dsize(d)

            if isinstance(module, ExLlamaV2Attention):

                d = get_f_module(job, module.pre_layernorm)
                if d: out_dict.update(d); current_size += _dsize(d)
                d = get_f_module(job, module.post_layernorm)
                if d: out_dict.update(d); current_size += _dsize(d)
                d = get_q_module(job, module.q_proj); out_dict.update(d); current_size += _dsize(d)
                d = get_q_module(job, module.k_proj); out_dict.update(d); current_size += _dsize(d)
                # v_proj is None for attention_k_eq_v layers (Gemma-4 full attention). PLAN.md §2.5.
                if module.v_proj is not None:
                    d = get_q_module(job, module.v_proj); out_dict.update(d); current_size += _dsize(d)
                d = get_q_module(job, module.o_proj); out_dict.update(d); current_size += _dsize(d)
                d = get_f_module(job, module.q_norm)
                if d: out_dict.update(d); current_size += _dsize(d)
                d = get_f_module(job, module.k_norm)
                if d: out_dict.update(d); current_size += _dsize(d)
                # Unweighted v_norm has no tensor; get_f_module returns None for it.
                d = get_f_module(job, module.v_norm)
                if d: out_dict.update(d); current_size += _dsize(d)

                # QSA indexer (Qwen4-Exp): fp16 pass-through, checkpoint layout.
                if isinstance(module, ExLlamaV2QSAAttention):
                    module.load()
                    ik = module.key + ".self_attn.indexer"
                    raw = {
                        ik + ".index_qk_proj.weight": module.index_qk_w.half(),
                        ik + ".q_layernorm.weight": module.index_q_norm_w.half(),
                        ik + ".k_layernorm.weight": module.index_k_norm_w.half(),
                    }
                    out_dict.update(raw); current_size += _dsize(raw)

            if isinstance(module, ExLlamaV2GatedDeltaNet):

                # Qwen3.5 gated delta net (newplan.md P6). q/k/v/z/out quantized;
                # b/a fp16; conv1d/A_log/dt_bias/norm copied in checkpoint layout.
                module.load()
                d = get_f_module(job, module.pre_layernorm)
                if d: out_dict.update(d); current_size += _dsize(d)
                for proj in (module.in_proj_q, module.in_proj_k, module.in_proj_v,
                             module.in_proj_z, module.out_proj):
                    d = get_q_module(job, proj); out_dict.update(d); current_size += _dsize(d)
                for proj in (module.in_proj_b, module.in_proj_a):
                    d = get_f_module(job, proj)
                    if d: out_dict.update(d); current_size += _dsize(d)
                lk = module.key + ".linear_attn"
                raw = {
                    lk + ".conv1d.weight": module.conv1d_weight.view(module.conv_dim, 1, module.conv_kernel).half(),
                    lk + ".A_log": module.A_log.half(),
                    lk + ".dt_bias": module.dt_bias.half(),
                    lk + ".norm.weight": module.norm_weight.half(),
                }
                out_dict.update(raw); current_size += _dsize(raw)

            if isinstance(module, ExLlamaV2MLP):

                has_gate = model.config.arch.lm.mlp_gate
                d = get_f_module(job, module.pre_layernorm)
                if d: out_dict.update(d); current_size += _dsize(d)
                d = get_f_module(job, module.post_layernorm)
                if d: out_dict.update(d); current_size += _dsize(d)
                if has_gate: d = get_q_module(job, module.gate_proj); out_dict.update(d); current_size += _dsize(d)
                d = get_q_module(job, module.up_proj); out_dict.update(d); current_size += _dsize(d)
                d = get_q_module(job, module.down_proj); out_dict.update(d); current_size += _dsize(d)

            if isinstance(module, ExLlamaV2MoEMLP):

                d = get_f_module(job, module.post_attention_layernorm)
                if d: out_dict.update(d); current_size += _dsize(d)
                d = get_f_module(job, module.gate); out_dict.update(d); current_size += _dsize(d)
                for i in range(model.config.num_experts):
                    d = get_q_module(job, module.w1[i]); out_dict.update(d); current_size += _dsize(d)
                    d = get_q_module(job, module.w3[i]); out_dict.update(d); current_size += _dsize(d)
                    d = get_q_module(job, module.w2[i]); out_dict.update(d); current_size += _dsize(d)

                # Qwen4-Exp shared expert + sigmoid gate: fp16 pass-through.
                if isinstance(module, ExLlamaV2Qwen4MoE):
                    for m in (module.shared_w1, module.shared_w2, module.shared_w3, module.shared_gate):
                        d = get_f_module(job, m)
                        if d: out_dict.update(d); current_size += _dsize(d)

            if isinstance(module, ExLlamaV2Gemma4MoEBlock):

                # Dense branch + router + norms: fp16 pass-through.
                for m in (module.dense.pre_layernorm, module.dense.post_layernorm,
                          module.dense.gate_proj, module.dense.up_proj, module.dense.down_proj,
                          module.pre_ffn_2, module.post_ffn_2, module.post_ffn,
                          module.router_proj):
                    d = get_f_module(job, m)
                    if d: out_dict.update(d); current_size += _dsize(d)
                module.load()
                raw = {
                    module.key + ".router.scale": module.router_scale.half(),
                    module.key + ".router.per_expert_scale": module.per_expert_scale.half(),
                }
                out_dict.update(raw); current_size += _dsize(raw)
                for i in range(model.config.num_experts):
                    d = get_q_module(job, module.w1[i]); out_dict.update(d); current_size += _dsize(d)
                    d = get_q_module(job, module.w3[i]); out_dict.update(d); current_size += _dsize(d)
                    d = get_q_module(job, module.w2[i]); out_dict.update(d); current_size += _dsize(d)

            if type(module).__name__ == "ExLlamaV2NemoBlock":

                # NemoChonk block (nemochonk-plan.md P2): quantized mixer + MoE/dense
                # projections; norms, connection logits, conv/A_log/dt_bias/o_norm,
                # indexer, router/bias copied through in native checkpoint layout.
                from exllamav2.nemochonk import ExLlamaV2GDPAttention
                module.load()
                mx = module.mixer
                is_gdp = isinstance(mx, ExLlamaV2GDPAttention)
                for nm in ("wq", "wk", "wv", "wo"):
                    d = get_q_module(job, getattr(mx, nm)); out_dict.update(d); current_size += _dsize(d)
                if is_gdp:
                    d = get_q_module(job, mx.wo_gate); out_dict.update(d); current_size += _dsize(d)
                    for proj in (mx.w_decay, mx.w_beta):
                        d = get_f_module(job, proj); out_dict.update(d); current_size += _dsize(d)
                d = get_f_module(job, module.attn_norm); out_dict.update(d); current_size += _dsize(d)
                if module.ffn_norm is not None:
                    d = get_f_module(job, module.ffn_norm); out_dict.update(d); current_size += _dsize(d)
                if module.ffn_type == "moe":
                    moe = module.moe
                    d = get_f_module(job, moe.gate); out_dict.update(d); current_size += _dsize(d)
                    for e in range(moe.num_experts):
                        d = get_q_module(job, moe.w1[e]); out_dict.update(d); current_size += _dsize(d)
                        d = get_q_module(job, moe.w2[e]); out_dict.update(d); current_size += _dsize(d)
                    for nm in ("down_proj", "up_proj", "shared_w1", "shared_w2"):
                        d = get_q_module(job, getattr(moe, nm)); out_dict.update(d); current_size += _dsize(d)
                elif module.ffn_type == "dense":
                    d = get_q_module(job, module.dense_w1); out_dict.update(d); current_size += _dsize(d)
                    d = get_q_module(job, module.dense_w2); out_dict.update(d); current_size += _dsize(d)

                raw = {}
                ak = module.key + ".attention_connection"
                raw[ak + ".reader.read_logit"] = module.attn_read.half()
                raw[ak + ".writer.write_logit"] = module.attn_write.half()
                raw[ak + ".writer.discount.retention_logit"] = module.attn_retention.half()
                if module.ffn_type != "none":
                    fk = module.ffn_key + ".ffn_connection"
                    raw[fk + ".reader.read_logit"] = module.ffn_read.half()
                    raw[fk + ".writer.write_logit"] = module.ffn_write.half()
                    raw[fk + ".writer.discount.retention_logit"] = module.ffn_retention.half()
                if is_gdp:
                    ck = module.key + ".attention"
                    cw = mx.conv1d_weight.view(mx.conv_dim, mx.conv_kernel)
                    kd = mx.kd
                    raw[ck + ".q_conv1d.weight"] = cw[:kd].half()
                    raw[ck + ".k_conv1d.weight"] = cw[kd:kd + kd * mx.hh].half()
                    raw[ck + ".v_conv1d.weight"] = cw[kd + kd * mx.hh:].half()
                    raw[ck + ".decay.A_log"] = mx.A_log.half()
                    raw[ck + ".decay.dt_bias"] = mx.dt_bias.half()
                    raw[ck + ".o_norm.weight"] = mx.o_norm_w.half()
                else:
                    ik = module.key + ".attention.indexer"
                    for short in ("wq_b.weight", "wk.weight", "weights_proj.weight",
                                  "k_norm.weight", "k_norm.bias",
                                  "q_input_norm.weight", "q_input_norm.bias"):
                        raw[ik + "." + short] = mx.index_w[short].half()
                if module.ffn_type == "moe":
                    fk = module.ffn_key
                    raw[fk + ".router_biases"] = moe.router_biases.float()
                    raw[fk + ".routed_expert_norm.weight"] = moe.routed_norm_w.half()
                    raw[fk + ".shortcut_moe_pre_norm.weight"] = moe.shortcut_norm_w.half()
                    raw[fk + ".shortcut_moe_reader.read_logit"] = module.shortcut_read.half()
                out_dict.update(raw); current_size += _dsize(raw)

            if type(module).__name__ == "ExLlamaV2NemoReadout":

                module.load()
                d = get_f_module(job, module.norm); out_dict.update(d); current_size += _dsize(d)
                raw = {"wide_residual_readout.read_logit": module.read_logit.half()}
                out_dict.update(raw); current_size += _dsize(raw)

            if isinstance(module, ExLlamaV2HyperConnection):

                # Hyper-connection weights: fp16 pass-through in checkpoint layout.
                if module.mode != "expand":
                    module.load()
                    raw = {
                        module.key + ".hc_norm.weight": module.hc_norm_w.half(),
                        module.key + ".input_mix_weight_down.weight": module.down_w.half(),
                        module.key + ".input_mix_weight_up.weight": module.up_w.half(),
                    }
                    if module.mode == "mix":
                        raw[module.key + ".block_inject_weight.weight"] = module.inject_w.half()
                    out_dict.update(raw); current_size += _dsize(raw)

            if isinstance(module, ExLlamaV2PLELayer):

                # PLE projections/norms/conv: fp16 pass-through. The n-gram table
                # itself is converted separately (convert_ngram.py) and never
                # passes through the quantizer.
                module.load_raw()
                pk = module.key
                raw = {
                    pk + ".key_proj.weight": module.key_proj_w.half(),
                    pk + ".value_proj.weight": module.value_proj_w.half(),
                    pk + ".norm_key.weight": module.norm_key_w.half(),
                    pk + ".norm_query.weight": module.norm_query_w.half(),
                    pk + ".norm_conv.weight": module.norm_conv_w.half(),
                    pk + ".conv1d.weight": module.conv1d_w.view(module.hc_hidden, 1, module.conv_kernel).half(),
                }
                out_dict.update(raw); current_size += _dsize(raw)

            if isinstance(module, ExLlamaV2ParallelDecoder):

                has_gate = model.config.arch.lm.mlp_gate
                has_qk_norm = model.config.use_qk_norm
                d = get_f_module(job, module.input_layernorm); out_dict.update(d); current_size += _dsize(d)
                d = get_q_module(job, module.attn.q_proj); out_dict.update(d); current_size += _dsize(d)
                d = get_q_module(job, module.attn.k_proj); out_dict.update(d); current_size += _dsize(d)
                d = get_q_module(job, module.attn.v_proj); out_dict.update(d); current_size += _dsize(d)
                d = get_q_module(job, module.attn.o_proj); out_dict.update(d); current_size += _dsize(d)
                if has_qk_norm:
                    d = get_f_module(job, module.attn.q_norm); out_dict.update(d); current_size += _dsize(d)
                    d = get_f_module(job, module.attn.k_norm); out_dict.update(d); current_size += _dsize(d)
                if has_gate:
                    d = get_q_module(job, module.mlp.gate_proj); out_dict.update(d); current_size += _dsize(d)
                d = get_q_module(job, module.mlp.up_proj); out_dict.update(d); current_size += _dsize(d)
                d = get_q_module(job, module.mlp.down_proj); out_dict.update(d); current_size += _dsize(d)

            if isinstance(module, ExLlamaV2RMSNorm) or isinstance(module, ExLlamaV2LayerNorm):

                d = get_f_module(job, module); out_dict.update(d); current_size += _dsize(d)

            if isinstance(module, ExLlamaV2LayerScalar):

                # 1-element pass-through tensor, never quantized. PLAN.md §2.7.
                d = get_f_module(job, module); out_dict.update(d); current_size += _dsize(d)

            if isinstance(module, ExLlamaV2Linear):

                assert module.key == cfg.arch.lm_prefix + "lm_head"
                if job["head_bits"] == 16:
                    # Head left unquantized: copy the fp16 tensor through instead of reading a
                    # quantized shard that was never written. PLAN.md §2.7 step 3.
                    d = get_f_module(job, module)
                else:
                    d = get_q_module(job, module)
                out_dict.update(d); current_size += _dsize(d)

            # Free this module before loading the next: out_dict holds only
            # independent CPU copies, so the GPU/RAM footprint stays at a single
            # module instead of accumulating across the whole model.
            module.unload()
            index += 1

        else:

            key = extra_tensors[0]
            extra_tensors = extra_tensors[1:]
            file = cfg.tensor_file_map[key]

            lkey = key
            if cfg.arch.compile_fix_keymap is not None:
                km = cfg.arch.compile_fix_keymap
                for (a, b) in km:
                    if key.endswith(b):
                        lkey = key[:-len(b)] + a
                        break

            with safe_open(file, framework = "pt") as f:
                tensor = f.get_tensor(lkey)

            out_dict.update({key: tensor})
            extra_tensors_size += _tsize(tensor)

        # Save shard

        if current_size > shard_bytes or (index == len(model.modules) and len(extra_tensors) == 0):

            print_stage(job, "Compiling", index, len(model.modules))

            save_dict = {}
            dont_save_dict = {}
            this_shard_size = 0
            for k, v in out_dict.items():
                tsize = _tsize(v)
                if this_shard_size + tsize <= shard_bytes:
                    this_shard_size += tsize
                    current_size -= tsize
                    save_dict[k] = v.contiguous()
                else:
                    dont_save_dict[k] = v

            if len(save_dict) == 0:

                print(f" ## Error: Unable to fit output tensor in single shard.")
                os._exit(1)

            while True:

                print(f" -- Writing shard {file_index}...")

                out_dir = job["out_dir"]
                if job["compile_full"] is not None: out_dir = job["compile_full"]
                if not os.path.exists(out_dir):
                    print(f" -- Creating directory {out_dir}")
                    os.makedirs(out_dir)

                out_filename = os.path.join(out_dir, f"output_temp_{file_index}.safetensors")
                save_file(save_dict, out_filename)
                shard_keys[file_index] = list(save_dict.keys())
                total_size += _dsize(save_dict)
                file_index += 1

                out_dict = dont_save_dict

                if index == len(model.modules) and len(extra_tensors) == 0 and len(out_dict) > 0:
                    save_dict = dont_save_dict
                    dont_save_dict = {}
                    continue

                break

    num_files = file_index - 1
    if num_files == 1:

        final_filename = os.path.join(out_dir, "output.safetensors")
        os.rename(out_filename, final_filename)

        filesize = os.path.getsize(final_filename) // (1024 ** 2)
        print(f" --   {final_filename} ({filesize:,} MB)")

    else:

        print(f" -- Saved model weights:")

        for i in range(num_files):
            temp_filename = os.path.join(out_dir, f"output_temp_{i + 1}.safetensors")
            final_filename = os.path.join(out_dir, f"output-{i + 1:05}-of-{num_files:05}.safetensors")
            os.rename(temp_filename, final_filename)

            filesize = os.path.getsize(final_filename) // (1024 ** 2)
            print(f" --   {final_filename} ({filesize:,} MB)")

    if extra_tensors_size:
        print(f" -- Tensors copied (MM components): {extra_tensors_size // (1024 ** 2):,} MB")

    # Write a correct index for the COMPILED output: quantized keys mapped to the
    # actual output shard names. The source HF index (original fp16 keys, original
    # shard count) is stale and must not be used -- it is skipped in the copy below.
    out_dir = job["out_dir"]
    if job["compile_full"] is not None: out_dir = job["compile_full"]
    weight_map = {}
    for i in range(num_files):
        if num_files == 1:
            shard_name = "output.safetensors"
        else:
            shard_name = f"output-{i + 1:05}-of-{num_files:05}.safetensors"
        for k in shard_keys.get(i + 1, []):
            weight_map[k] = shard_name
    index_json = os.path.join(out_dir, "model.safetensors.index.json")
    with open(index_json, "w", encoding = "utf8") as f:
        json.dump({ "metadata": { "total_size": total_size }, "weight_map": weight_map }, f, indent = 2)
    print(f" -- Wrote index {index_json} ({len(weight_map)} tensors, {num_files} shards)")

    # Copy all non-tensor files from the model's directory if compiling a full model

    if job["compile_full"] is not None:

        print(f" -- Copying non-tensor files to output directory {out_dir}")

        input_dir = model.config.model_dir
        all_files = [f for f in os.listdir(input_dir) if os.path.isfile(os.path.join(input_dir, f))]
        tensor_files = glob.glob(os.path.join(input_dir, "*.safetensors"))
        tensor_files_set = set(tensor_files)
        bin_files = glob.glob(os.path.join(input_dir, "*.bin"))
        if len(bin_files) > 0:
            print(f" !! Ignoring *.bin files in source dir")
            tensor_files_set.update(bin_files)
        non_tensor_files = [f for f in all_files
                            if os.path.join(input_dir, f) not in tensor_files_set
                            and f != "model.safetensors.index.json"]

        for f in non_tensor_files:
            print(f" --   {f}")
            source_file_path = os.path.join(input_dir, f)
            target_file_path = os.path.join(out_dir, f)
            shutil.copy(source_file_path, target_file_path)

    # Add signature to config.json

    if job["compile_full"] is not None:

        ds = job["cal_dataset"]
        if ds is not None: qcfg_ds = os.path.split(ds)[1]
        else: qcfg_ds = "(default)"

        qcfg = {
            "quant_method": "exl2",
            "version": __version__,
            "bits": job["bits"],
            "head_bits": job["head_bits"],
            "calibration": {
                "rows": job["dataset_rows"],
                "length": job["length"],
                "dataset": qcfg_ds
            },
        }

        config_json = os.path.join(out_dir, "config.json")
        with open(config_json, "r") as f:
            config_dict = json.load(f)

        config_dict["quantization_config"] = qcfg

        with open(config_json, "w") as f:
            f.write(json.dumps(config_dict, indent = 4))

    print_stage(job, "Compiling", len(model.modules), len(model.modules))