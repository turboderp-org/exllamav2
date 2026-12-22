# ReadyArt ExLlamaV2

**Tensor-parallel, speculative-decoding ExLlamaV2 for multi-GPU rigs** — with the **EXL2.5**
quantization format (fast-path GEMM + Hadamard/AWQ quality upgrades).

ReadyArt ExLlamaV2 is a performance-focused fork of [ExLlamaV2](https://github.com/turboderp/exllamav2)
that adds **multi-GPU tensor parallelism**, **MTP (multi-token prediction) speculative decoding**,
and first-class **Gemma-4-31B** support — so a 31B-class model runs fast across several consumer
GPUs (e.g. 4× RTX 3090) instead of being squeezed onto one card. It keeps everything upstream
ExLlamaV2 is good at (EXL2 quantization, the dynamic generator with batching / prompt caching /
K/V dedup, paged attention) and builds on it.

**Run it as an OpenAI-compatible server:** pair this fork with
**[ReadyArt/tabbyAPI-Fork](https://github.com/Ready-Art/tabbyAPI-Fork)** (branch `ReadyArt`) — it adds
SP/MP backend selection, MTP drafting, CUDA-graph/FlashInfer controls and Gemma-4 thinking/tool-call
handling. See [OpenAI-compatible server](#openai-compatible-server-tabbyapi).

Licensed under the same MIT license as upstream; all original credit to
[turboderp](https://github.com/turboderp) and contributors.

---

## Release status — alpha/beta proof of concept

> **This is an early alpha/beta release, intended as a proof of concept.** Expect rough edges and
> APIs that may change. It is shared to demonstrate the approach and invite feedback, not as a
> finished, tuned product.

- **Model compatibility:** built and tested end-to-end on
  **[Gemma-4-31B-IT](https://huggingface.co/ReadyArt/Gemma-4-31B-IT-EXL2-6.0BPW-HB16)** and
  **[Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B)** (hybrid gated-delta-net backbone).
  Qwen3.8-27B is **fully supported** on the primary MP path: fused GDN delta-scan CUDA kernel,
  hybrid CUDA graphs, built-in MTP with batch 1–4, INT8 KV (target + drafter), INT8 drafter
  weights, sparse draft head, prompt-cache RAM offload, and the priority scheduler with
  mid-prefill preemption — all verified on a real EXL2.5 quantized checkpoint (greedy parity
  vs plain decode at B=1; see [Qwen3.8-27B](#qwen38-27b--qwen35-hybrid-backbone)).
  **Behemoth-128B-v3** (Mistral Medium 3.5 architecture — dense 128B, 96 query / 8 KV heads,
  head_dim 128, YaRN rope) is **supported on EXL2.5**: conversion (`-x25u` uniform fast lane),
  MP tensor parallel, and INT8 KV cache are verified on a real
  `Behemoth-128B-v3-EXL25-4U-HAD-AWQ-HB16` checkpoint on 4× RTX 3090 — YaRN bit-exact against
  transformers, single-GPU parity vs HF fp32, and MP 2/4-rank greedy parity. The
  **EAGLE drafter** (`draft_mode: eagle`, Mistral-native fp8 checkpoint) loads and runs on the
  MP path, but its speculative acceptance on this finetune is **still being debugged** — expect
  base-decode speed, not a speedup, until that lands.
  **[Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next)** and
  **[Gemma-4-26B-A4B-it](https://huggingface.co/google/gemma-4-26B-A4B-it)** are **not yet
  implemented** (planned for a future release). Other EXL2 models *should* work; other
  architectures are untested here — verify correctness yourself.
- **Hardware:** built and tested on **SM86 (Ampere — RTX 3090)** only. The kernel build targets
  `TORCH_CUDA_ARCH_LIST="8.6"`. Other architectures may work but are untested.
- **Primary path:** the majority of development and optimization goes into
  **MP (multiprocess TP) + CUDA graphs + MTP**, including a custom in-graph **PCIe P2P collective
  kernel** that replaces NCCL for the small decode/verify all-gathers/all-reduces on no-NVLink
  rigs. Single-process TP (`sp`), the `native` paged backend, non-MTP decoding and other model
  families are functional but secondary — they will not match the primary path's performance.
- **Test rig:** 4× RTX 3090 on a PCI switch with P2P enabled (`NCCL_P2P_LEVEL=PXB`), no NVLink,
  **power-limited to 200 W each** via [LACT](https://github.com/ilya-zlobintsev/LACT) (stock 350 W).
  **Every performance number in these docs is a 200 W-cap lower bound — full-powered GPUs are
  significantly faster.**

---

## Quickstart

Tested combination: **Ubuntu 26.10, Python 3.12.15, torch 2.15.0+cu132, CUDA toolkit 13.5
(`nvcc` on `PATH`), FlashInfer 0.7.4, flash-attn 2.8.3**, 4× RTX 3090 (sm86).

Requirements:

- **Python 3.12** and a CUDA build of [PyTorch](https://pytorch.org/get-started/locally/).
  Install torch **before** building the fork — `setup.py` compiles the CUDA extension against it.
- **FlashInfer ≥ 0.7.4** — a hard dependency **on Linux** (the import gate raises if it is
  missing or older). It serves head_dim 512 on sm86, which Flash-Attention's paged kernel
  refuses. On Windows it is skipped (Linux-only wheels) and attention falls back to
  flash-attn / pure-torch paths — see [Windows](#windows-single-gpu) below.
- **Flash-Attention 2 — still required alongside FlashInfer** (the TP and dynamic-generator paths
  call flash-attn kernels directly; phasing it out is in progress).

```sh
# uv + Python 3.12 environment (uv installs Python itself)
curl -LsSf https://astral.sh/uv/install.sh | sh
uv python install 3.12
uv venv venv --python 3.12
source venv/bin/activate

# CUDA 13.2 torch — install BEFORE building the fork
uv pip install torch==2.15.0+cu132 --index-url https://download.pytorch.org/whl/cu132

# Fork + CUDA extension ("8.6" = RTX 3090; use your arch, e.g. "8.9" for RTX 4090)
git clone https://github.com/Ready-Art/exllamav2-Fork
cd exllamav2-Fork
uv pip install -r requirements.txt
TORCH_CUDA_ARCH_LIST="8.6" uv pip install . --no-build-isolation

# FlashInfer kernels (hard requirement; re-run after every FlashInfer upgrade)
uv pip install "flashinfer-python>=0.7.4"
flashinfer download-kernels

# Flash-Attention 2 — wheel must match your Python/torch/CUDA combination.
# This one is Python 3.12 / torch 2.15 / CUDA 13.2; others:
# https://github.com/mjun0812/flash-attention-prebuild-wheels/releases
uv pip install "https://github.com/mjun0812/flash-attention-prebuild-wheels/releases/download/v1.5.0/flash_attn-2.8.3+cu132torch2.15-cp312-cp312-linux_x86_64.whl"

# single-GPU sanity check
python test_inference.py -m <path_to_model> -p "Once upon a time,"

# multi-GPU inference (tensor parallel)
python test_inference.py -m <path_to_model> -p "Once upon a time," --gpu_split auto
```

For other torch/CUDA versions, install the matching torch build from the
[PyTorch wheel index](https://download.pytorch.org/whl/) and a matching flash-attn wheel; the
extension compiles against whatever torch is installed.

### Windows (single-GPU)

The fork installs and runs on Windows for **single-GPU inference** (including MTP drafting
and INT8 KV). FlashInfer ships Linux-only wheels — its `nccl-extensions` dependency has no
Windows distribution — so on Windows it is skipped automatically and attention uses the
flash-attn / pure-torch fallbacks. **Multi-GPU tensor parallelism (MP/TP), PCIe P2P, DFlash
and the MTP draft CUDA graphs are Linux-only** (NCCL and CUDA IPC do not exist on Windows).

Prerequisites: Python 3.12, Visual Studio 2022 Build Tools (C++ workload), a CUDA toolkit
matching your torch build (`nvcc` on `PATH`).
For native Windows JIT builds, the C++ toolchain must support C++17 (the thread pool uses
`std::invoke_result_t`). Install the MSVC x64 C++ build tools and Windows SDK, and initialize
an x64 Developer Command Prompt before building. The following combination was tested for
single-GPU EXL2.5 quantization on Blackwell (RTX PRO 6000, SM 12.0): Visual Studio 2022
17.11.4 / MSVC v143 14.41.34120, Python 3.11, PyTorch 2.13.0+cu130, CUDA Toolkit 13.0,
and `TORCH_CUDA_ARCH_LIST=12.0`. This is a known-working combination, not a minimum version
requirement. VS 2026's newer toolset produced an NVCC host compiler crash in this test;
use a CUDA-supported host compiler instead. Do not reuse an Ampere-only architecture list
for Blackwell.


```powershell
# CUDA torch for Windows — pinned to match the flash-attn wheel below
pip install torch==2.9.0+cu128 --index-url https://download.pytorch.org/whl/cu128

git clone https://github.com/Ready-Art/exllamav2-Fork
cd exllamav2-Fork
pip install -r requirements.txt
set TORCH_CUDA_ARCH_LIST=8.6
pip install . --no-build-isolation

# Flash-Attention 2 (Windows wheel; must match Python/torch/CUDA). Without it,
# attention falls back to slower pure-torch kernels. Other combinations:
# https://github.com/mjun0812/flash-attention-prebuild-wheels/releases
pip install "https://github.com/mjun0812/flash-attention-prebuild-wheels/releases/download/v0.7.6/flash_attn-2.8.3+cu128torch2.9-cp312-cp312-win_amd64.whl"

python test_inference.py -m <path_to_model> -p "Once upon a time,"
```

Notes: head_dim-512 layers (Gemma-4 global attention) use the pure-torch fallback on
Windows (flash-attn caps at head_dim 256); expect slower prefill/decode there than the
Linux FlashInfer path. MTP drafting runs eagerly (no draft CUDA graph). The tabbyAPI
fork's Windows install is documented in its README.

**Model:** pre-quantized Gemma-4-31B-IT EXL2 weights (6.0 bpw, fp16 head):
[ReadyArt/Gemma-4-31B-IT-EXL2-6.0BPW-HB16](https://huggingface.co/ReadyArt/Gemma-4-31B-IT-EXL2-6.0BPW-HB16).
MTP drafter (939 MB): [google/gemma-4-31B-it-assistant](https://huggingface.co/google/gemma-4-31B-it-assistant).

---

## What this fork adds

| Feature | What it gives you |
|---|---|
| **Multi-GPU tensor parallelism (TP)** | Shard one model across GPUs. Single-process TP (`load_tp`, `--gpu_split`) for simplicity. |
| **Multiprocess backend (MP)** | One worker process per GPU (`TPProcessGroup`) so dispatch overlaps across devices — higher decode throughput than single-process TP. |
| **MTP speculative decoding** | A Gemma-4 *assistant* drafter proposes a window of tokens; the target verifies them in one forward. Works with TP and MP, greedy and sampled. |
| **EXL2.5 quantization format** | Per-tensor opt-in upgrades: uniform-bit fast-path GEMM (Ampere-optimized, 16-row cap), Hadamard incoherence + AWQ channel protection for lower quant error at the same bpw. Plain EXL2 models run unchanged. See [EXL2.5](#exl25-quantization-format). |
| **Gemma-4-31B-IT support** | Text-only. Two attention geometries (head_dim 256 sliding / 512 full), `k_eq_v` layers, proportional RoPE, per-layer norms. |
| **Qwen3.8-27B support** | Text-only hybrid backbone: gated delta net (linear attention) + output-gated full attention, TP/MP. **Fully supported**: fused GDN delta-scan CUDA kernel, hybrid MP CUDA graphs, built-in MTP with batch 1–4, INT8 KV (target + drafter), INT8 drafter weights, sparse draft head, prompt-cache RAM offload with hybrid GDN state, priority scheduler + mid-prefill preemption. Verified on a real EXL2.5 checkpoint (B=1 greedy parity vs plain decode). See [Qwen3.8-27B](#qwen38-27b--qwen35-hybrid-backbone). |
| **Qwen3.8-Flash-Next support (not yet implemented)** | Planned: text-only `qwen4_exp` — 4-stream hyper-connections, gated delta net + QSA indexed sparse attention, 512-expert MoE + sigmoid shared expert, PLE hashed n-gram embeddings, built-in MTP. **Not yet implemented in this release.** |
| **Gemma-4-26B-A4B support (not yet implemented)** | Planned: Gemma-4 attention (SWA hd256 / full hd512 `k_eq_v`) plus a parallel per-layer MoE block (128 experts top-8, dense MLP branch). **Not yet implemented in this release.** |
| **Behemoth-128B-v3 support (Mistral Medium 3.5)** | Text-only dense 128B `MistralForCausalLM`: 96 query / 8 KV heads, head_dim 128, YaRN rope (`rope_parameters`, factor 64, beta_fast 4). **Supported on EXL2.5** — conversion (`-x25u` uniform fast lane), MP tensor parallel, INT8 KV cache at head_dim 128. Verified on a real `Behemoth-128B-v3-EXL25-4U-HAD-AWQ-HB16` checkpoint (4× RTX 3090): YaRN bit-exact vs transformers, single-GPU parity vs HF fp32, MP 2/4-rank greedy parity. EAGLE drafter (`draft_mode: eagle`) loads and runs; speculative acceptance on this finetune is still being debugged. |
| **Muse-Glimmer-1.5-30B support** | Text-only port of `MuseGlimmerForConditionalGeneration` (vision tower skipped, Gemma-4 policy). Gemma-style sandwich norms (centered `1+w`) + SWA-2048 in a 3:1 sliding:full pattern, with Muse twists: **scaleless QK-norm** + `qk_scale_factor`, a **sigmoid output gate** from a separate `gate_proj` (fused into `q_proj` at load), **NoPE full-attention layers** (proportional RoPE factor 0), a weightless embedding RMSNorm, and `output_multiplier`→softcap-20 logits. MP tensor parallel with replicated attention (2 KV heads). **DFlash2 assistant** (`Muse-Glimmer-1.5-30B-assistant`) supported via `draft_mode: dflash` (auto-detected). Verified: real-checkpoint logits parity vs HF (cos 0.99996, argmax + top-20 match). |
| **Built-in MTP on MP** | The built-in drafters (Qwen3.5/3.8 and Flash-Next) run on the MP path through `BuiltinMTPMPAdapter`: own draft KV on the master rank, target GDN/PLE verify state staged and restored by the distributed rewind. Greedy chain; sampled acceptance resamples from verified target logits. Qwen3.8-27B: **batch 1–4** (per-row draft KV + per-row GDN staging/rewind, batched FlashInfer drafter decode), with `sparse_draft_head`, `mtp_int8_weights` and `mtp_int8_kv` all supported. Flash-Next stays single-sequence. |
| **Sliding-window + TP KV cache** | Ring buffers for sliding layers make long context fit (≈22.5 GB instead of ≈236 GB at 256k for Gemma-4-31B). |
| **TP CUDA graphs** | Whole-step decode/verify graphs remove per-op launch latency on the tensor-parallel path. |
| **FlashInfer attention** | head_dim 512 on every path on sm86 — paged decode (incl. CUDA-graph mode), single-token decode, prefill. |
| **Multi-batch (experimental)** | Slot-based concurrency on MP + MTP, validated at batch 4. See [Experimental features](#experimental-features). |
| **Prompt-cache RAM offload (experimental)** | Tier idle conversations to host RAM under a whole-server cap. See [Experimental features](#experimental-features). |
| **Quantized KV cache (opt-in)** | Per-side **fp16 / int8 / q6 / int4** K/V with custom split-KV attention. K and V are independent (e.g. K fp16 + V q6), and **sliding-window layers have their own setting**. The quantized copy is primary — no fp16 shadow alongside. Default fp16. See [Quantized KV cache](#quantized-kv-cache-opt-in-default-fp16). |
| **Weight-only quantized head / drafter (opt-in)** | `lm_head`, MTP drafter and sparse draft head at **fp16 / int8 / q6 / int4**, per-group scales, fp16 originals dropped. Default fp16. The sparse-head subset has its own precision knob (`sparse_weights` / `EXL2_SPARSE_WEIGHTS`), independent of the drafter layers. |
| **LoRA on tensor parallel + MTP** | Adapters apply on every TP layout including row-parallel `down_proj` (`DOWN_RS` / `ROW_REPL_DOWN`), with per-row adapter masks in multi-batch. |
| **EAGLE drafter** | `draft_mode: eagle` — EAGLE-1 feature-recurrence drafter, TP-sharded head, INT8/Q6/INT4 weights, per-side own-KV precision, whole-window CUDA graph (scalar B=1 and batch). |
| **Structured output on MP + MTP** | Grammar / JSON-schema filters apply on the multiprocess speculative path, not just single-process. |
| **Regex pattern banning (`ban_regex`)** | Antislop-style regex banlists enforced by proactive logit masking — no backtracking, works on MP + MTP + multi-batch. Configured in tabbyAPI (`sampling.ban_regex`, per-request override). See [Regex pattern banning](#regex-pattern-banning-ban_regex-opt-in). |
| **Priority scheduler (opt-in)** | Shortest-first admission + reprocess-abuse penalty for shared-API serving. |
| **DFlash / DFlash2 drafting (experimental)** | Block-diffusion drafter: a whole block in one parallel pass. **DFlash2** (Muse-Glimmer assistant) adds a two-tap dynamic grouped conv around each sublayer and a low-rank pairwise candidate selector (greedy path walk); auto-detected from the checkpoint's `dflash_config`. See [Experimental features](#experimental-features). |
| **Multi-GPU quantization** | `convert.py -d 0,1,2,3 -crs on` spreads conversion across GPUs; run several conversions in parallel on separate GPUs. See [doc/convert.md](doc/convert.md). |

---

## Performance

Measured on the test rig (4× RTX 3090 sm86, PCIe P2P, **200 W cap per card** — see
[Release status](#release-status--alphabeta-proof-of-concept)), Gemma-4-31B EXL2 6.0 bpw,
through TabbyAPI. Judge MTP by **total emitted tokens/s**, not base decode speed.

| Mode | Throughput | Conditions |
|---|---:|---|
| **MTP (MP), temp-1 sampling** | **~68 tok/s** | ~1.3k context prose, `draft_num_tokens: 3`, draft CUDA graph ON |
| Plain decode (MP) | ~28.9 tok/s | 122k context |
| Prefill | 64k tokens in ~97 s | chunk 2048, `EXL2_TP_O_RS=1` (default) |
| Multi-batch B=4 (experimental) | ~85–110 tok/s aggregate | 4 concurrent streams, temp 0.7, W=3, cache 32768 |
| DFlash (experimental) | ~51 tok/s | W=3, ~1.3k context, 4 GPUs |

The recommended launch (the ~68 tok/s recipe):

```bash
NCCL_P2P_LEVEL=PXB EXL2_MTP_DRAFT_GRAPH=1 python main.py   # in tabbyAPI-Fork
```

with `gpu_split: [22, 22, 22, 22]`, `cache_size: 32768`, `chunk_size: 2048`,
`draft_num_tokens: 3`, `max_batch_size: 1`. `NCCL_P2P_LEVEL=PXB` enables PCIe peer-to-peer across
the PCI switch on the tested box — **the right value depends on your topology** (not needed on
NVLink). The fork's P2P kernel probes `canAccessPeer` and falls back to NCCL automatically.
**Machines without P2P are supported:** forcing `EXL2_TP_P2P=0` (pure NCCL collectives) runs
the MP path correctly — plain decode and MTP, short and long context, verified coherent
(throughput is lower than the P2P kernel, but it works).

Caveats:

- **Acceptance-dependent.** MTP speed scales with how many drafted tokens the target accepts
  (≈2.7 tokens/round on mixed prose, ≈3.9 on structured prompts, up to 5–6 on arithmetic).
  Predictable content and low temperature run faster.
- **Short context:** at ~512 tokens, MP MTP greedy can run slower than plain MP decode — the
  per-round fixed costs (K/V gather/rewind round trips, verify-window attention) dominate when
  there is little context to amortize them over. This is inherent to the fork's round protocol.
- **SP sampling:** on single-process TP, every sampled deviation from the draft costs a
  rewind-and-recommit (correctness guarantee), so sampled MTP throughput drops toward plain
  decode at short context. **MP** uses probabilistic speculative acceptance instead — accepted
  drafts keep the correct target probability, deviations resample from the target's residual
  distribution — no recommit cost. Every emitted token on both backends comes from the target's
  verified logits: the output distribution is exactly target-autoregressive.

### Diagnosing prefill: transfer-bound vs stall-bound

Prefill on PCIe TP is dominated by collectives, but **a large "coll" number is not proof
of a bandwidth bottleneck**: a NCCL kernel's duration includes time spent spinning for
peers to arrive. Rank imbalance or a rendezvous stall therefore shows up as "coll" too,
and a faster transport kernel cannot fix it.

`EXL2_PREFILL_TRACE=1` (default) prints two lines per chunk on **every rank**:

```
[prefill] 2048/65536 (2361 ms/chunk; coll 1780 attn 310 gemm+other 271)
[prefill-coll] rank 0 n=180 min 0.4 max 41.2 ms payload 1830 MB rate 1.0 GB/s | ag:980ms/900MB rs:600ms/700MB ar_hidden:200ms/230MB
```

Read it as:

- **`rate` near the PCIe floor on every rank** → genuinely transfer-bound. A faster
  transport (P2P reduce-scatter / allgather) pays.
- **`rate` far below the floor** → the time is wait, not wire. Look for the imbalance or
  stall instead; new kernels will not help.
- **large spread between ranks' `max`/`sum`** → the early arriver is waiting on a late
  one. Compare the per-rank lines to find which rank is late.
- **the per-kind split** (`ag` allgather, `ag_pad` padded/uneven allgather, `rs`
  reduce-scatter, `ar_rs` its allreduce fallback, `ar_hidden` the row-parallel allreduce)
  names which collective to attack.

`min`/`max` are the least- and most-contended single calls within the chunk. `payload` is
the per-rank bytes the calls operate on (local shard for an allgather, full partial for a
reduce-scatter/all-reduce), not the raw ring wire volume — compare like with like across
ranks.

---

## Multi-GPU inference

**Single-process tensor parallelism** — the simplest way to spread a model over GPUs:

```python
from exllamav2 import ExLlamaV2, ExLlamaV2Config, ExLlamaV2Tokenizer
from exllamav2.cache import ExLlamaV2Cache_TP, ExLlamaV2Cache_SWA

config = ExLlamaV2Config(); config.model_dir = "<model>"; config.prepare()
model = ExLlamaV2(config)
model.load_tp([20, 20, 20, 20],                       # VRAM (GiB) per GPU
              expect_cache_tokens=config.max_seq_len,
              expect_cache_base=ExLlamaV2Cache_SWA)    # SWA ring cache for Gemma-4
cache = ExLlamaV2Cache_TP(model, base=ExLlamaV2Cache_SWA, max_seq_len=config.max_seq_len)
```

**Multiprocess backend (MP)** — one worker per GPU for higher decode throughput:

```python
from exllamav2.tp_mp import TPProcessGroup
pg = TPProcessGroup("<model>", [20.0]*4, max_seq_len, max_seq_len, "ExLlamaV2Cache_SWA")
pg.start()
logits = pg.forward(input_ids, 0, n_prompt, 1, True)   # prefill
# ... decode with pg.forward(...) / pg.forward_state(...)
pg.close()
```

> **MP requires an fp16 lm_head (HB16).** The multiprocess head is vocab-parallel:
> each rank shards contiguous fp16 head rows and the logits shards are allgathered
> in `forward`. A quantized head (`-hb 8`/`-hb 6`, an `...-HB8` checkpoint) cannot be
> vocab-sharded (EXL2's `q_perm` output-channel ordering means contiguous row slices
> are not vocab slices), and the replicated fallback `EXL2_TP_VOCAB_HEAD=0` fails to
> load (dequantization scratch undersized). **Quantize with `-hb 16` for the MP
> backend.** HB16 is also required for EXL2.5 Hadamard (see below).

**MTP speculative decoding** — through the streaming generator (SP) or the MP driver:

```python
from exllamav2.generator import ExLlamaV2StreamingGenerator
from exllamav2.mtp_drafter import Gemma4AssistantDrafter

drafter = Gemma4AssistantDrafter(model, "<gemma-4-assistant-drafter-dir>",
                                 device=0, num_draft_tokens=6)
gen = ExLlamaV2StreamingGenerator(model, cache, tokenizer,
                                  mtp_drafter=drafter, num_speculative_tokens=6)
gen.begin_stream(input_ids, settings, token_healing=True)
```

For MP use `MTPMPDriver` (`exllamav2/mtp_mp.py`); runnable benchmarks and examples are in
[`mtp/`](mtp/). Greedy MTP matches plain autoregressive output except for rare fp16 near-tie
flips between the verify-window and single-token decode attention kernels on long prose.

### GPU count (2 / 3 / 4 validated; 5+ head-count limit)

TP shards the KV heads with a largest-remainder integer split, so **uneven GPU counts work**.
On Gemma-4-31B the two attention geometries split independently (e.g. on **3 GPUs**: sliding
kv 16 → 6/5/5, full-attention kv 4 → 2/1/1). The MP path is validated at **2, 3 and 4 GPUs**
(load + MTP + multi-batch + prompt-cache offload, coherent and corruption-free).

**5+ GPUs are limited by the model's KV-head count:** every rank must hold at least one KV head
on every layer. Gemma-4's full-attention layers have only **4** KV heads, so a fifth rank would
hold zero full-layer heads — there is no KV-head replication, so **5 GPUs is not supported for
Gemma-4**. A model with ≥ `world_size` KV heads on every layer can use 5+.

### VRAM stability under multi-turn prompt-cache load

Collective destination buffers are cached for reuse, and the cache key includes the **row
count**. That is required for CUDA graphs (a captured graph bakes buffer addresses), but a
prompt-cache continuation prefill has a *different* tail length on every turn, so caching
those shapes pinned a new ~0.5 GB entry per turn on every rank until the master OOMed
mid-prefill. Large **eager** shapes (`rows > 32` outside graph mode) therefore use fresh
uncached buffers that the caching allocator recycles — the same rule the per-module GEMM/norm
outputs already follow. Graph mode and decode/verify-sized rows keep the stable-address
cache. Prefill is bandwidth-bound, so it loses nothing from the reuse (measured ~1.6%, noise).

If VRAM still climbs on a long session, `EXL2_VRAM_WATCH=1` + `EXL2_VRAM_CENSUS=1` (tabbyAPI)
prints a live-tensor census with per-category deltas, and `EXL2_VRAM_REFS=1` names the object
holding each growing category.

---

## EXL2.5 quantization format

**EXL2.5** is this fork's next-generation quant format: the same EXL2 file container, plus
per-tensor opt-in upgrades for **speed** (a branchless fast-path GEMM built for Ampere / RTX 3090,
with a 16-row cap so batch-4 MTP verify reads the weights once) and **quality** (Hadamard
incoherence rotation + AWQ channel protection + Hessian-guided rounding at the same
bits-per-weight). Plain EXL2 models keep loading and running exactly as before.

### The one rule to understand (please read)

> **EXL2.5's new features require the EXL2.5 fast path. Mixed-bpw tensors revert to EXL2.**

Spelled out:

- A tensor converted **with** `--exl25_uniform_bits N` is an **EXL2.5 tensor**: one bit-width for
  the whole tensor, uniform groups, served by the new fast-path kernel. Hadamard
  (`--exl25_hadamard`) and AWQ (`--exl25_awq`) **only work on such tensors** — the fast path is
  what applies their activation transforms, and the loader refuses (loudly) to run them anywhere
  else.
- A tensor converted **without** `--exl25_uniform_bits` is a **classic mixed-bpw EXL2 tensor** and
  runs on the **original EXL2 kernel**, byte-for-byte unchanged. Nothing about EXL2.5 slows it
  down or changes its output.
- You can **mix both kinds in one model**. You still choose any model-wide BPW you like: either
  classic per-tensor mixed-bit allocation (EXL2 path), or different uniform bit-widths per
  tensor/type (EXL2.5 path), e.g. attention 6-bit + MLP 4-bit + fp16 head. What you cannot do is
  put Hadamard/AWQ on a mixed-bpw tensor — those require the uniform fast path by design.
- `EXL2_EXL25=0` is an A/B kill switch: it serves **plain uniform** tensors with the legacy kernel
  (same weights, slower) so you can measure the speedup. Hadamard/AWQ tensors are exempt — they
  always use the fast path, because the legacy kernel cannot produce correct results for them.
- **Tensor-core dot (default ON).** For 16-row batches (`m ≥ 16` — B=4 MTP verify windows,
  batched decode, 16-row prefill tails) the fast path dequantizes weights into fp16
  shared-memory tiles and runs the matmul on tensor-core MMA (`mma.m16n8k16`, fp32
  accumulation) instead of CUDA-core `hfma2` partials — measured 1.2–1.6× per GEMM on the
  large projections (sm86, 200 W). Same format, same Hadamard/AWQ transforms, same output
  contract — only the dot changes. Smaller batches keep the original `hfma2` lane: the MMA's
  fixed 16-row tile costs more than an exact-`m` `hfma2` dot below 16 rows (measured 0.3–0.7×
  at `m = 4`), and single-row decode is bandwidth-bound anyway. `EXL2_EXL25_TC=0` is the A/B
  kill switch back to the `hfma2` dot at every `m`.

### Hadamard requires an fp16 head (HB16)

> **With `--exl25_hadamard`, use `-hb 16`.** If you quantize the head (`-hb 6` etc.), the converter
> **skips Hadamard on the lm_head tensor** (prints a warning; the head is quantized unrotated).
> The output head is the most quality-sensitive tensor in the model; keep it fp16 when using
> Hadamard.

### Converting to EXL2.5

```sh
# Uniform 6-bit fast path + Hadamard + AWQ, fp16 head (recommended quality preset)
python convert.py -i <hf_fp16_model> -o <work_dir> -cf <out_dir> \
    -b 6.0 -hb 16 -x25u 6 -x25h -x25a -d 0,1,2,3 -crs on

# Uniform 4-bit fast path (speed/size preset), no rotation
python convert.py -i <hf_fp16_model> -o <work_dir> -cf <out_dir> \
    -b 4.0 -hb 16 -x25u 4
```

| Flag | Meaning |
|---|---|
| `-x25u / --exl25_uniform_bits N` | EXL2.5 uniform fast path at N bits (2/3/4/5/6/8). 0/absent = classic EXL2. |
| `-x25g / --exl25_group_size G` | Uniform group size along K (32/64/128/256; K must divide). Default 128. Hadamard/AWQ tensors use ≤128. |
| `-x25h / --exl25_hadamard` | K-side Hadamard incoherence: weights pre-rotated at conversion, activations rotated inside the GEMM (free at inference). Lower quant error at the same bpw. Requires `-x25u` and `-hb 16`. |
| `-x25a / --exl25_awq` | AWQ-style per-channel protection from calibration data. Requires `-x25u`. |

The converted model runs on the normal load path — tags are self-describing in the safetensors,
no config switch needed (TabbyAPI picks it up automatically; the fork's CUDA extension must be
built from this branch). MoE expert tensors get the same treatment automatically (the fused MoE
kernel serves EXL2.5 experts with routing weights). Engram (hashed n-gram) tables have their own
scalar row format + converter (`python -m exllamav2.conversion.convert_ngram`) and module
(`exllamav2.ngram_embedding`), RAM-resident or disk-streaming — no trellis, Ampere-friendly.

**Conversion notes:**

- Use a **fresh work directory** for each job (`-o`, or `-nr` to clear an existing one). Do not
  resume a job across converter code changes — the calibration trajectory in the work dir must
  match the code that produced it.
- Several conversions can run **in parallel on separate GPUs from one venv** — see
  [doc/convert.md](doc/convert.md#running-several-conversions-in-parallel).
- After conversion, check the final `calibration perplexity (quant)` line: single/low-double
  digits is healthy; thousands or more means the conversion failed (see doc/convert.md).

Validation harnesses (developer): `mtp/exl25_gemm_test.py` (parity m=1..16 + cuBLAS path, quality
A/B, speed A/B vs legacy, CUDA-graph capture/replay), `mtp/exl25_moe_test.py` (fused MoE parity),
`mtp/exl25_ngram_test.py` (engram converter/kernel/hashing parity).

### EXL2.5 validation status (2026-11-22, RTX 3090 / sm86)

- **Kernel correctness: ALL PASS** — GEMM parity m=1..16 + prefill cuBLAS+transform path (fp32
  oracle, fp16 noise floor), CUDA-graph capture/replay m=1/4/16, fused MoE with EXL2.5 experts
  (plain + Hadamard/AWQ, rows 1/2/4), engram converter/kernel/hashing (RAM + disk-streaming,
  4/8-bit).
- **Real-weight verification:** compiled-checkpoint tensors reconstructed through the runtime
  kernels match the fp16 base at normal 6-bit quant error (rel_l2 ≈ 0.03–0.08), on both the fast
  lane and the prefill path, with real-magnitude calibration activations.
- **Kernel numerics + speed (2026-11-23):** the Hadamard activation rotation accumulates in
  fp32 (fp16 partial sums overflow on large-magnitude activations). The fast-lane dot uses
  fast `hfma2` partials with an **exact power-of-two overflow guard**: activations are
  pre-scaled by 2⁻¹² and the group scale carries 2¹², so a 16-term partial of raw codes is
  bounded ≤ 32768 for *any* fp16 activation — no overflow, no fp32-FMA cost. Parity ALL PASS,
  real-activation canary clean. Same-session greedy A/B on the test rig (4× RTX 3090, 200 W,
  MP + MTP W=3): **EXL2.5 vs EXL2-6.0 ≈ +19% total tok/s at 100k context (70.9 vs 59.4) and
  +13% at 1.3k (96.6 vs 85.7)**; verify round phase 31.6 vs 35.3 ms (100k), 23.2 vs 26.1 ms
  (1.3k). Acceptance is also higher at equal bpw (Hadamard/AWQ quality).
- **Load-path fixes:** the TP loaders retain the AWQ scale for the QMatrix's lifetime
  (user-confirmed coherent on MP + MTP); the o_proj prefill shortcut and the GPTQ loaders
  pass the full EXL2.5-era `make_q_matrix` signature (plain EXL2 / GPTQ MP loads crashed
  with a TypeError before this).
- **Experimental hd512 verify kernel (default OFF):** `EXL2_VERIFY_HD512_SPLIT=1` enables a
  rewritten split-KV small-q GQA attention kernel (register-resident GQA group, cp.async
  double-buffered KV; parity ALL PASS vs fp32 at kv up to 79k). Measured ~60 GB/s — it
  matches FlashInfer's *ragged* prefill but loses to the *paged* prefill the live verify
  path uses (verify 64.9 vs 31.6 ms at 100k), so it stays opt-in/dormant pending a better
  small-q design.
- **Converter fixes:** the Hessian is Hadamard-rotated exactly once (a double rotation had
  cancelled itself, leaving GPTQ error compensation in the wrong space), and tensors that share
  a Hessian (q/k/v, gate/up) now share the AWQ protection scale too. A module-by-module replay
  of the quant pass tracks the fp16 trajectory at cosine ≥ 0.99999 with both single- and
  multi-GPU quantization; per-module reconstruction error improved ~3× vs the original run.
- **Quality (same bpw, synthetic outlier stress test):** Hadamard+AWQ cuts quantization rel_l2
  ~30–45% (e.g. 6-bit 0.0236 → 0.0133; 4-bit 0.095 → 0.054).
- **Kernel speed vs legacy (plain uniform, identical weights, 200 W, same session):** decode
  m=1 **≈1.0–1.28×**, m=4 up to **2.27×** (6-bit down); m=8 mixed by shape (0.5–2.8×); m=16
  still **0.5–0.8×** (occupancy/register tuning is the next lever; the 16-row one-pass design
  is in place, graph capture/replay PASS). Hadamard/AWQ add an in-kernel butterfly cost on
  top (quality feature); at m=4 the transform amortizes and had+awq ≈ plain.
- **TP loader fix (user-confirmed 2026-11-23):** the tensor-parallel loaders stored the AWQ
  scale only in a local variable while the QMatrix kept a raw device pointer to it — the
  scale was freed on return and the GEMMs read recycled memory (gibberish, zero MTP
  acceptance on the MP backend). All five TP construction paths now retain the exact scale
  tensor for the handle's lifetime. A freshly converted checkpoint runs **coherent on
  MP + MTP** after this fix.
- **First checkpoint invalid:** the first EXL2.5 conversion was interrupted by a converter bug
  and resumed; its calibration trajectory was corrupted (composed perplexity ~1e18 while every
  per-module check stayed small), so its weights were rounded against garbage activations.
  Always convert with a **fresh work dir** using the fixed converter. Throughput A/B numbers
  vs EXL2-6.0 are still being measured. EXL2.5 is opt-in per tensor; existing EXL2 models and
  the legacy kernel are untouched.

---

## Experimental features

All three are opt-in on the **MP + MTP** path and validated on the test rig; the default
(batch size 1, no offload, MTP drafting) is the verified single-job path. Configuration details
live in the [TabbyAPI fork docs](https://github.com/Ready-Art/tabbyAPI-Fork/blob/ReadyArt/docs/11.-ReadyArt-ExLlamaV2-Fork.md).

### Qwen3.8-27B / Qwen3.5 hybrid backbone

Support for **[Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B)** (architecture
`Qwen3_5ForConditionalGeneration`, text-only). This is a **hybrid linear-attention backbone**,
structurally different from Gemma-4:

- **64 layers**: 3× *gated delta net* (linear attention) then 1× output-gated full attention,
  repeating (16 full-attention layers). The delta-net layers carry **no K/V cache** — a depthwise
  short-conv state (last 3 raw inputs/channel) plus a fp32 recurrent state per value head
  (`ExLlamaV2GatedDeltaNet`, `exllamav2/gdn.py`). The delta-rule scan was ported from the HF
  Qwen3.5/Qwen3-Next reference and cross-checked bit-exact against it; **no Triton, no trellis**.
  Decode/verify runs a **fused CUDA C++ delta-scan kernel** (`exllamav2_ext/cuda/gdn_scan.cu`,
  one block per (batch, value-head), state column in registers, in-kernel l2norm; ~29× the torch
  scan at T=4). Chunked torch remains for long prefill (T>64) and as the `EXL2_GDN_CUDA=0`
  fallback.
- **Full-attention layers**: output-gated q (`q_proj` 2× wide, sigmoid gate), per-head q/k RMSNorm
  (zero-centered `1+w`), partial NEOX RoPE (64 of 256 dims, theta 1e7).
- **Hybrid cache** (`ExLlamaV2Cache_Hybrid`): FP16 K/V on full layers + conv/recurrent state on
  linear layers, with a one-deep backup for single-token rewinds (token healing) and verify
  staging for speculative rejection.
- **TP/MP**: the delta net shards by value-head groups (the recurrence is per-head independent, so
  ranks never exchange recurrent state); q/k shard by key heads, `out_proj` is row-parallel. The
  multiprocess (`mp`) backend runs with a replicated residual (`tp_no_seqpar`); layers whose KV-head
  count is below the world size replicate on every rank. **Hybrid MP CUDA graphs are enabled**
  (decode + verify): the GDN reset/restore branches are host-decided outside the captured region,
  capture warmup snapshots/restores the cumulative recurrent state, and restore-needed rounds run
  eager. Single-process (`sp`) TP is not wired for the hybrid backbone.
- **Built-in MTP on MP** (`exllamav2/mtp_qwen35.py` + `mtp_builtin_mp.py`): the drafter is a single
  decoder layer shipped inside the checkpoint (`mtp.*`). Enable with `draft_model.draft_mode: mtp`
  and **no** `draft_model_name`. On MP it runs on the master rank behind `BuiltinMTPMPAdapter`;
  the target's GDN verify state is staged on every rank and restored exactly by the distributed
  rewind. Greedy draft chain (sampled acceptance resamples from verified target logits).
  **Batch 1–4**: per-row draft KV, per-row GDN staging/rewind, and one batched FlashInfer
  decode per draft step across all rows. The drafter honors `draft_model.sparse_draft_head`
  (frequency-subset vocab columns; scalar + batch), `draft_model.mtp_weights` (INT8/INT4 GEMVs,
  m≤8; legacy `mtp_int8_weights: true` = int8) and `draft_model.mtp_int8_kv` (INT8 copy of its own KV read by the int8 flash-decode
  kernel on T=1 steps). The converter copies `mtp.*` through unquantized (fp16).
- **Converter**: `convert_exl2.py` handles the delta-net projections (`in_proj_q/k/v/z`, `out_proj`
  quantized; `in_proj_b/a` fp16), the raw conv/`A_log`/`dt_bias`/norm tensors, and the `mtp.*`
  passthrough. EXL2.5 (uniform bits, no trellis) is the intended quant format. Vision tower
  (`model.visual.*`) is skipped, same policy as Gemma-4.

**Status: fully supported on the MP path.** Delta-rule math is bit-exact vs HF; real-checkpoint
decoding is coherent (single-GPU/autosplit and TP/MP, FP16 and INT8 KV; per-position logit parity
cos ≈0.999 vs HF). Verified on a real EXL2.5 6-bit quantized checkpoint
(`Qwen3.8-27B-EXL25-6U-HAD-AWQ-HB16`, 4× RTX 3090, 200 W cap):

- **Built-in MTP, batch 1–4.** B=1 greedy output matches plain decode token-for-token (200/200)
  with `kv_cache_int8`, `mtp_int8_weights`, `mtp_int8_kv` and `sparse_draft_head` all enabled;
  B=2/3/4 concurrent streams are coherent (B=3 greedy-exact; B=2/4 show occasional late
  near-tie token cascades from fp16/INT8 batch rounding — the sampling distribution stays
  target-exact). Sampled (temp>0) generation works via probabilistic acceptance.
- **Prompt cache + RAM offload.** Continuations reuse the cached prefix (no re-prefill);
  cross-slot clones share a long prompt via the GDN prompt-boundary snapshot; idle lineages
  tier to host RAM and cold-restore, including thought-stripped / re-rendered continuations
  (boundary rewind). The recurrent state cannot be truncated, so prompts diverging *inside*
  the cached prompt reset and re-prefill (correctness-first).
- **Priority scheduler + mid-prefill preemption** verified under contention (long multi-chunk
  prefill + short arrivals admitted between chunks; per-row GDN staging keeps every row exact).

Remaining perf headroom is structural: the verify forward (quant GEMM + collectives + attention)
dominates the MTP round at long context. Quantize with `convert_exl2.py` (e.g. EXL2.5 uniform
bits, fp16 head — the MP path requires an fp16 `lm_head`, HB16).

### Qwen3.8-Flash-Next (NOT YET IMPLEMENTED — planned)

> **Not yet implemented in this release.** Qwen3.8-Flash-Next support is planned for a future
> update; the architecture below describes the intended design.

Support for **[Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next)**
(architecture `Qwen4ExpForConditionalGeneration`, text-only; `exllamav2/qwen4_exp.py`). 125B total /
~6B active + a 51B hashed n-gram table + a 4B built-in MTP module:

- **Hyper-connections**: the residual stream is 4× hidden. Each block is wrapped by a mix
  (grouped `(1+w)` RMSNorm → `silu(down/hc)` → `sigmoid(up)` per-dim stream weights → weighted
  mean) and an inject (`hyper + block_out × 2·sigmoid(inject/hc)`). A global mixer replaces the
  final model norm; the head is untied (top-level `lm_head`, remapped by the Google keymap).
- **GDN hybrid**: same gated delta net as Qwen3.8-27B, but the gated-norm activation is **sigmoid**
  (`output_gate_type`). 36 linear + 12 full-attention layers.
- **QSA indexed attention**: the full layers score 4-token key blocks with a small MQA indexer
  (raw un-roped keys cached; pooled block keys normed + roped at block start; per-head relu
  scores), keep the top-512 blocks (2048 tokens) plus the always-visible incomplete tail, and
  gather+attend beyond the budget. Within the budget the dense path is exact.
- **MoE**: 512 routed experts (top-10, renormalised softmax) + one sigmoid-gated shared expert on
  every layer, stored as fused 3D tensors (`gate_up_proj [E,2I,H]`, `down_proj [E,H,I]`) and
  sliced per expert through the ordinary EXL2/EXL2.5 quantizer.
- **PLE n-grams** (layer index 1): hashed n-gram embeddings from the engram machinery
  (`ngram_embedding.py`, disk/RAM/hybrid host storage — never VRAM), key/value projections,
  signed-sqrt gate, one dilated depthwise conv. Convert the table with
  `python -m exllamav2.conversion.convert_ngram` (streams to disk; the 320M-row table does not
  fit RAM). On MP the lookup runs replicated on every rank from the same host table.
- **MP**: seqpar off; attention/HC/PLE replicate (2 KV heads); GDN shards by value heads; MoE
  follows `EXL2_MOE_OFFLOAD` / `EXL2_MOE_TP_SHARD`. Built-in MTP works on MP (below).

**Verified:** single-GPU vs HF fp32 reference cos 0.99996 (40-token + decode, and 300-token
prefill through the sparse indexer); MP2 teacher-forced cos 0.99993; converter end-to-end on a
synthetic checkpoint. Real-checkpoint validation pending.

### Gemma-4-26B-A4B-it (NOT YET IMPLEMENTED — planned)

> **Not yet implemented in this release.** Gemma-4-26B-A4B-it support is planned for a future
> update; the architecture below describes the intended design.

Support for **[google/gemma-4-26B-A4B-it](https://huggingface.co/google/gemma-4-26B-A4B-it)**
(`Gemma4ForConditionalGeneration` with `enable_moe_block`; `exllamav2/gemma4_moe.py`). Same
attention as Gemma-4-31B (SWA hd256 / full hd512 `k_eq_v`, proportional RoPE), plus a **parallel
per-layer MoE block**: dense MLP branch (`pre_ffn → mlp → post_ffn_1`) and a routed branch
(router = unweighted-RMSNorm × `scale` × H^-0.5 → proj → softmax → top-8 → renorm ×
`per_expert_scale`; 128 experts, gelu-tanh, `pre_ffn_2 → experts → post_ffn_2`), summed →
`post_ffn` → residual → `layer_scalar`. Fused-3D expert tensors quantize normally.

**MP:** the 2-KV-head full layers replicate on every rank (sliding layers shard normally); the
MoE block replicates by default, `EXL2_MOE_TP_SHARD` / `EXL2_MOE_OFFLOAD` supported. CUDA graphs
are disabled for the MoE block (data-dependent torch routing); a fused router kernel is the
follow-up perf lever.

**Verified:** block math vs an fp32 torch reference cos 1.000000 on every layer; MP2 greedy
token equivalence 100%. Real-checkpoint validation pending.

### Built-in MTP on MP (Qwen3.8 family)

Checkpoints that ship an `mtp.*` module (Qwen3.8-27B, Qwen3.8-Flash-Next) draft on the MP path
without a separate drafter model: `draft_model.draft_mode: mtp`, empty `draft_model_name`.
`BuiltinMTPMPAdapter` exposes the drafter to `MTPMPDriver` (own draft KV on the master rank;
`prefill_target` / `commit_accepted` / `commit_bonus` hooks). The target's GDN/PLE recurrent
state is staged during the verify window on every rank and restored exactly by the distributed
rewind, so rejected drafts never corrupt the backbone. The drafters load private full
embedding/head tables when the master's are vocab-sharded. Single-sequence; prompt-cache RAM
offload is disabled for built-in MTP. Verified: Flash-Next 24-token greedy equivalence on MP2
(exact match vs plain decode, real draft acceptance). **Qwen3.8-27B: built-in MTP does not work
yet on the real checkpoint** — the verify/rewind corrupts the recurrent state over long
generations and the output degenerates (short outputs are fine). Disable drafting
(`draft_mode: disabled`) for coherent output; a fix is planned. See
`mtp/synth_newmodels_test.py qwen35_mtp`.

### Multi-batch (MP + MTP)

`TPProcessGroup(..., max_batch=N)` + `MTPMPBatchDriver` run several jobs concurrently, one cache
row (slot) per job. Validated under true concurrent load at **batch 4** (mixed context lengths,
greedy and sampled) for the assistant-drafter MTP path. **Not yet working for the hybrid
backbone (Qwen3.8-27B / Flash-Next) or built-in MTP** — those are single-sequence only
(`max_batch_size: 1`); multi-batch support for them is planned. Highlights:

- Batched graphed verify rounds (`(B, W+1)` rows, one CUDA graph per batch size) with per-row
  acceptance/rewind/sampling; every round runs at the full active batch size (burst-drain
  scheduling — staggered admissions cannot desync rows into solo rounds).
- **Per-slot append-only prompt cache** (strict-prefix continuations, prompt-boundary ring
  restore, partial-prefix reuse for edited turns) plus **cross-slot shared-prefix KV cloning**
  (physical copies — slots never share live K/V, so conversations cannot cross-contaminate).
- Batched drafter with whole-window CUDA graphs (`EXL2_MTP_DRAFT_GRAPH=1`), sparse draft head,
  threaded acceptance (same kernels, same draw order, same distribution).
- VRAM scales per slot (~5 GB/row at 160k context on 4 GPUs; ~1.2 GB/row at 32k). Batch 4 fits
  24 GB cards at `cache_size: 32768` on 4 GPUs; on 2 GPUs halve the per-slot budget again.
- Through TabbyAPI: `model.max_batch_size`. Measured ~85–110 tok/s aggregate across 4 concurrent
  essay streams at temp 0.7 (acceptance-dependent).

### Prompt-cache RAM offload (MP + MTP)

Tier idle prompt-cache lineages to host RAM so the VRAM context budget is not a hard cap on how
many conversations stay cached (e.g. when sharing the API). Each rank stores its own K/V slice
worker-locally (K/V never crosses the process pipe); restores are byte-identical and run between
rounds — **no VRAM allocation, no graph disturbance**. The RAM cap is **global to the whole
server** (master + all workers), enforced by the scheduler's cold store with LRU eviction.
Thought-stripped and long conversations restore their document via the prompt-boundary ring
snapshot. Failure-soft: a failed restore drops the entry and re-prefills.
**Duplicate lineages are never stored twice** (RAM or disk tier): an offload identical to an
already-cached sequence — same tokens, LoRA identity and cache state — is skipped and the
existing entry's LRU clock refreshed, so greedy retries / identical concurrent prompts don't
burn 2× cold-tier space; a same prompt with a different generation is a distinct lineage and
is kept.

**Built-in Qwen3.5/Qwen3.8 MTP is supported**: the bundle carries the drafter's own-KV row
and, for hybrid GDN backbones, the recurrent state (live frontier + prompt-boundary
snapshot) on every rank. Hybrid lineages restore at their full committed position or rewind
to the prompt-boundary GDN snapshot (drift-robust continuations); the recurrent state cannot
be truncated, so prompts diverging inside the cached prompt reset and re-prefill. DFlash
drafting is not supported.

Through TabbyAPI: `model.prompt_cache_offload: true` + `model.prompt_cache_ram_limit_mb`.
Kill switch `EXL2_PROMPT_OFFLOAD=0`; decision logging `EXL2_OFFLOAD_DEBUG=1`. `cache_size` stays
the per-row VRAM depth — RAM extends the *number* of cached lineages, not a single
conversation's attendable depth.

### Prompt-cache DISK tier (MP + MTP)

An NVMe/SSD tier under the RAM cold store, in a **user-configured directory**
(`model.prompt_cache_disk_path` + `model.prompt_cache_disk_limit_mb`, hard byte cap,
default 100 GB). Works as **VRAM+DISK** (`prompt_cache_offload: false`) or
**VRAM+RAM+DISK** (both; RAM-cap evictions tier the coldest lineage to disk instead of
dropping it). Same LRU semantics as the RAM tier at both levels; the disk never overfills
past the cap.

Each rank writes/reads its **own shard files in parallel** (`disk-save-cold-bundle` /
`disk-load-cold-bundle` worker commands; `disk_save_bundle` / `disk_load_bundle` /
`disk_delete_files` on `TPProcessGroup`) — the KV never crosses the process pipes.
Prompts are identified from a tiny in-RAM index (token ids + metadata), **never by reading
the multi-GB payloads**. The disk cache is **ephemeral**: wiped on server restart and model
change. Failure-soft like the RAM tier. Env: `EXL2_PROMPT_DISK_PATH`,
`EXL2_PROMPT_DISK_LIMIT_MB`, `EXL2_PROMPT_RAM_LIMIT_MB` (0 ⇒ VRAM+DISK); kill switch
`EXL2_PROMPT_DISK=0`. DFlash excluded; hybrid GDN + built-in MTP supported.

**Both tiers store the KV at its live precision.** The same packed bundle feeds RAM and
disk: full-attention layers carry their quantized stripes + per-side scales when
`kv_cache*` is set (fp16 otherwise), sliding-window rings carry their own `swa_kv_cache*`
precision, and GDN state is conv fp16 / ssm fp32. Quantizing the cache therefore shrinks
the cold tiers too. Bundles are precision-agnostic — packed width, dtype and scale rank
travel with the tensors, so a bundle restores byte-exactly at any K/V combination.

### Quantized KV cache (opt-in, default fp16)

Ampere has no FP8, so K/V are quantized to symmetric **per-group integer + fp16 scales**
and read by custom split-KV attention kernels (GQA, graph-safe, per-row kv_lens +
row_map). Four precisions are available, **chosen independently for K and V**, and
**separately for the sliding-window layers**:

| Precision | Storage | KV VRAM vs fp16 | Notes |
|---|---|---:|---|
| `fp16` | 16-bit | — | default, no quantization |
| `int8` (`q8`) | 1 byte/value | ~−50% | the original INT8-primary mode; fastest quantized path |
| `q6` | 4 values / 3 bytes | ~−62% | between int8 and fp16 in accuracy |
| `int4` (`q4`) | 2 nibbles / byte | ~−75% | coarsest; A/B against q6/int8 |

Scale granularity: `int8` defaults to one scale per (token, head)
(`EXL2_KV_INT8_GROUP=0`); `q6`/`int4` default to **per-group(32)** along head_dim
(`EXL2_KV_Q_GROUP`) — a ±31 / ±7 range needs a finer scale than a whole head to stay
faithful. The group must divide head_dim and be a multiple of the kernel's per-lane dim
stripe (`head_dim/32`); illegal values fall back to per-head.

**Configuration** (TabbyAPI `model:` keys → env):

| Config key | Env | Scope |
|---|---|---|
| `kv_cache` | `EXL2_KV` | full-attention layers, both K and V |
| `kv_cache_k` / `kv_cache_v` | `EXL2_KV_K` / `EXL2_KV_V` | one side, overrides `kv_cache` |
| `swa_kv_cache` | `EXL2_KV_SWA` | sliding-window layers, both sides |
| `swa_kv_cache_k` / `swa_kv_cache_v` | `EXL2_KV_SWA_K` / `EXL2_KV_SWA_V` | one side of the SWA rings |
| `kv_cache_int8: true` | `EXL2_KV_INT8=1` | legacy alias for `kv_cache: int8` |

```yaml
model:
  kv_cache_k: fp16      # K exact — it carries most of the attention-logit error
  kv_cache_v: q6        # V compressed
  swa_kv_cache: int4    # sliding-window rings, separate budget
```

An explicit `kv_cache*` key overrides the legacy `kv_cache_int8` bool. A launch-time
`EXL2_KV*` env var survives when the corresponding config key is absent.

**Why SWA is separate:** on a hybrid model (Gemma-4-31B: 50 of 60 layers sliding) the
rings are the majority of layers, so quantizing them is often the bigger VRAM win. Their
error is also bounded by the window — it cannot accumulate over the whole context — which
makes them more tolerant of coarse precision than full-attention layers. Rings are
depth-bounded, so at long context the full layers still dominate total bytes.

**Kernel dispatch.** Symmetric `int8`/`int8` keeps the original verified kernels:
**decode** uses a multi-warp CUDA-core kernel (`int8_attn_fast`), and **MTP verify** on
hd512 windows whose per-kv-head query count is 16/32 (Gemma-4 W=1/W=3) uses an
**FA2-style pipelined tensor-core kernel** (`int8_attn_fa2`, `mma.m16n8k16` + `cp.async`);
other verify geometries fall back to the warp kernel. Every other combination — q6, int4,
mixed K/V, quantized SWA rings — is served by the generic `kvq_attn` kernel
(`cuda/kvq.cu`, templated head_dim × K-bits × V-bits, optional sliding-window clamp).
**q6/int4 verify therefore runs on CUDA cores, not the tensor-core FA2 path** — measure
total MTP tok/s, not just VRAM, before choosing them at hd512.

The FA2 kernel exists because both earlier INT8 verify kernels lost to FlashInfer's fp16
paged prefill at long context — halving the KV bytes does not help when the kernel is
compute-bound per key. The warp kernel is CUDA-core bound (~35 GB/s effective); the HMMA
kernel (`int8_attn_hmma`, `nvcuda::wmma` m16n16k16, HD split across warps) ran QK^T on only
the `hs==0` warp of each query tile, so 6 of 8 warps idled through QK and the phase was ~4x
longer than the PV that followed. `int8_attn_fa2` balances both phases: every warp does QK
for its 8-key sub-tile **and** PV for its 128-column HD slice, K/V stream through
double-buffered `cp.async` INT8 smem tiles and are dequantized to half in registers at
fragment-load time (no half smem tiles — that is what fits hd512 in sm86's 101376 B block
limit), and the cross-warp online softmax reduces only per-row m/l partials, never the full
score tile. `sm_scale*log2(e)` is applied to the fp32 accumulator, not pre-scaled into Q.

Measured same-session on 4x3090, live per-rank geometry (nq8/kvh1, q_len 4), against the
**live** FI fp16 paged-prefill path (not ragged): at kv=100k **0.544 ms vs FI 0.796 ms
(1.46x)**, vs HMMA 2.440 ms (4.49x) and the warp kernel 2.893 ms (5.32x); parity cos
0.99997 including batched row_map. The crossover matters: at kv=25.6k it is still 0.69x FI,
and at 4k roughly parity — the win is in the long-context regime where the KV read dominates.

Kill switches / A-B: `EXL2_INT8_FA2=0` falls back to HMMA, `EXL2_INT8_HMMA=0` then falls back
to the warp kernel. Harness: `mtp/int8_fa2_test.py`.
**Primary storage, no shadow.** A quantized side is the **only** full-depth storage for
that side — no fp16 copy is kept alongside, so the VRAM saving is real and the
decode/verify KV read shrinks with it. fp16 full-depth buffers exist only as **transient
prefill staging** (prefill kernels read fp16): allocated per prefill, each chunk quantized
into the primary as it lands, freed when prefill ends; continuation prefills dequantize the
committed prefix back into staging. A **fp16 side of a mixed-precision layer is persistent
storage**, not staging — only the quantized side is packed and staged. Quantized SWA rings
shift page-aligned over the packed stripes *and* their scales, and the staging ring shifts
alongside them.

Batch-safe (per-row kv_lens + row_map). Row clone, prompt-boundary ring snapshot/restore,
and the RAM **and** disk offload tiers are precision-agnostic: the packed width, dtype and
scale rank travel with the tensors, so a bundle restores byte-exactly at any precision
combination. With MTP, symmetric-int8 full layers + fp16 SWA rings still pipe INT8
directly to the drafter's shadow (half the pipe bytes); **any other combination gathers as
fp16** ("deq" mode) into the drafter's fp16 shadow — correct, but more pipe bytes.

Supported head_dim: **64 / 128 / 256 / 512** (per layer — a layer with another head_dim
stays fp16). Models with attention logit softcapping stay fp16. Quantized KV is served on
the **TP/MP path**; the single-process scalar forward still reads fp16 rings.

### INT8/Q6/INT4 weight-only lm_head (opt-in, default fp16)

`EXL2_HEAD_WEIGHTS=int8|q6|int4` (TabbyAPI `model.head_weights: int8|q6|int4`; legacy
`EXL2_HEAD_INT8=1` / `model.head_int8: true` = int8) quantizes the **fp16 (HB16)
lm_head** at load to symmetric per-group weight-only quant + fp16 scales and
**drops the fp16 copy** — the quantized copy is primary, no shadow.

| Mode | Group | Packing | Head VRAM (vocab-parallel Gemma-4-31B) |
|---|---:|---|---|
| `int8` | 128 | 1 byte/weight | 672 → 336 MB/rank (~−50%) |
| `q6` | 32 | 4 weights / 3 bytes | 672 → ~252 MB/rank (~−62%) |
| `int4` | 32 | 2 nibbles / byte | 672 → ~189 MB/rank (~−72%) |

The logits GEMV weight traffic drops accordingly: decode, MTP verify (B×(W+1)
rows, kernel m≤16) and prefill last-token logits run the weight-only kernel
(`mtp_int8_gemm` / `mtp_q6_gemm` / `mtp_int4_gemm`, fp32 accumulate, graph-capturable).
Built-in MTP draft-head logits read the same shard; the sparse-head rebuild and DFlash
head assembly dequantize only on those cold paths. LoRA replacement heads stay
fp16. HB8/HB6 quantized heads are untouched (still unsupported on MP — use
`-hb 16`). Coarser logits move MTP/EAGLE acceptance more: **q6 sits between int8 and
int4** — A/B against int8 on your workload. Harnesses: `mtp/head_int8_test.py`,
`mtp/int4_weight_test.py`. Default fp16.

### INT8/Q6/INT4 MTP drafter (opt-in, default fp16)

Two independent gates for the MTP drafter — the assistant drafter, **the built-in
Qwen3.5/Qwen3.8 drafter** (`mtp_qwen35.py`) and the EAGLE drafter:

- **`EXL2_MTP_WEIGHTS=int8|q6|int4`** (legacy `EXL2_MTP_INT8_W=1` = int8) — weight-only
  quantized GEMVs (custom warp-per-row CUDA kernels; no Triton). INT8: per-output-row
  symmetric + fp16 scales on the assistant/built-in drafters, per-group(128) on EAGLE;
  halves the drafter's weight-read bandwidth. Q6: per-group(32), 4 weights / 3 bytes
  (~62% weight VRAM) — between int8 and int4. INT4: per-group(32) symmetric, packed
  nibbles (~72% weight VRAM, ~4× less weight traffic than fp16); the finer groups keep
  outlier-dominated rows accurate (per-row quant collapsed EAGLE drafts at serving
  activation magnitudes). Kernel parity rel_L2 ≈ 4e-4 (INT8) / ~2e-3 (INT4) vs the
  dequantized reference. Measured INT8 at 25k ctx (4×3090, 200 W, temp 1, W=3): head
  GEMV 1.66× faster, draft phase −31%, acceptance-normalized generation **+12%**.
  Coarser draft tokens shift more — speculative acceptance keeps the OUTPUT
  distribution exact; only the acceptance rate can move. A/B against int8.
  Applies to **all** drafters (assistant, built-in Qwen3.5/3.8, EAGLE, DFlash) and to
  the sparse draft head's subset GEMM. DFlash uses per-group schemes (INT8 group 128,
  Q6/INT4 group 32) on `fc` + the layer projections + `fused_kv`; the per-round draft
  block (m ≤ 16) runs the fused `mtp_*_gemm` kernel and large-m context-feed chunks use
  block-dequant + cuBLAS. The conv / selector codebooks / norms stay fp16. Before this
  was wired, DFlash honored only `q6`/`fp16` and silently fell back to fp16 for
  `int8`/`int4` (a ~5 GB GPU0 footprint at Muse vocab); `mtp_weights: int4` now quantizes
  as documented (~2.75 GB GPU0 relief vs fp16, acceptance agree 0.51 vs 0.55).
- **`EXL2_MTP_INT8_KV`** — **INT8-primary** gathered K/V shadow for the full-attention
  layers: the full-depth fp16 shadow is *replaced* by INT8 + fp16 scales (**~−40% shadow
  VRAM**), gather deltas quantize through a small staging buffer, and clone / RAM-offload
  / restore move INT8. The drafter's cross-attention reads it with the split-KV INT8
  flash-decode kernel (graph-safe, per-row device kv_lens, logical→physical row map for
  batched slot subsets). This direct INT8 pipe applies to symmetric-int8 full layers with
  fp16 SWA rings; other target precisions gather as fp16 (see
  [Quantized KV cache](#quantized-kv-cache-opt-in-default-fp16)). At 25k the INT8 attention
  kernel is currently a touch slower than FlashInfer fp16 (−3% generation; kernel tuning
  pending) — the long-context payoff is the halved KV read. **Both gates together: +9.5%**
  acceptance-normalized at 25k.

**Built-in drafter semantics:** `mtp_weights` quantizes the `mtp.*` matrices + the
full head (prefill passes with >8 rows stay fp16); `mtp_int8_kv` keeps an INT8 copy of the
drafter's **own** KV (quantized on every write, read by `int8_decode` on the T=1 draft
steps; multi-token prefill/commit attention stays fp16) — it *adds* ~50% of the own-KV
VRAM, unlike the assistant's gathered-shadow replacement. Both work scalar and batched,
and compose with `sparse_draft_head` (the subset GEMM goes INT8/INT4 too).

**EAGLE drafter semantics:** the fp16 layer originals are DROPPED (the 128B target
leaves no GPU room for both); quantization runs on CPU at load. m≤16 runs the
weight-only kernel; prefill (m>16) block-dequantizes to fp16 + cuBLAS GEMM (W8A16).
EAGLE is **EAGLE-1** (single final hidden state, feature recurrence, chain drafts).

**EAGLE own-KV precision** — `EXL2_EAGLE_KV` / `EXL2_EAGLE_KV_K` / `EXL2_EAGLE_KV_V`
(TabbyAPI `draft_model.mtp_kv_cache` / `mtp_kv_cache_k` / `mtp_kv_cache_v`), same
`fp16|int8|q6|int4` options as the target cache, K and V independent. The quantized copy
is primary; fp16 buffers exist only as transient prefill staging. `int8` keeps
`EXL2_EAGLE_KV_GROUP` (default **32** — EAGLE's `fc_in` amplifies activation outliers, so
a single per-head scale over 128 dims saturates attention and collapses drafts);
`q6`/`int4` use `EXL2_EAGLE_KV_Q_GROUP` (default 32). Legacy `mtp_int8_kv: true` = int8/int8.

> The Gemma-4 **assistant** drafter has no own KV — it cross-attends to the target's live
> KV. For it, the target's `kv_cache` / `swa_kv_cache` settings are what matter.

**EAGLE diagnostics** (all default off):

| Variable | Purpose |
|---|---|
| `EXL2_EAGLE_VERIFY=1` | Load-time verify warmup — separates an implementation fault from a drafter/finetune feature mismatch |
| `EXL2_EAGLE_DEBUG_TOKENS=1` | Per-round draft-vs-target token comparison (scalar + batch MP drivers), plus prefill state / own-KV RMS fingerprints |
| `EXL2_EAGLE_TORCH_ATTN=1` | A/B: torch-reference draft attention instead of the INT8 decode kernel |
| `EXL2_EAGLE_HEAD_CHECK=1` | Periodic draft/head top-5 + own-KV RMS dump |

**Draft CUDA graph:** the whole-window drafter graph covers **scalar B=1 as well as
batch** (the scalar `draft_window` previously had no graph path at all and always ran
eager). Under `mtp_tp` the graph captures from the first prompt because the sparse head
activates early (see below).

Through TabbyAPI: `draft_model.mtp_weights: int8|q6|int4` (legacy
`draft_model.mtp_int8_weights: true` = int8) / `draft_model.mtp_int8_kv: true` /
`draft_model.mtp_kv_cache[_k|_v]`.
All default fp16/off; fp16 paths are unchanged when disabled.

### Sparse draft head (opt-in)

`EXL2_SPARSE_DRAFT_HEAD=N` (TabbyAPI `draft_model.sparse_draft_head: N`) restricts the
drafter's vocab head to the N most-frequent observed tokens, shrinking the draft GEMV.
The target's full head still verifies, so the output distribution is unchanged.

- **Early activation:** the head activates after **256** observed tokens
  (`EXL2_SPARSE_MIN_OBSERVED`, was 4096). The old threshold meant a cold server never
  activated it on short prompts, which also kept the TP draft graph from capturing.
- **Miss-gate validation:** a bad cold subset is caught in the **first reply** — if the
  target's chosen token falls outside the subset too often, the head disables itself and
  re-enables after a cooldown (`EXL2_SPARSE_REENABLE_TOKENS`, default 8192).
- **Subset weight precision:** `EXL2_SPARSE_WEIGHTS` (TabbyAPI `draft_model.sparse_weights`)
  sets the subset GEMV precision — **fp16 / int8 / q6 / int4**, independent of the drafter
  layer precision (`mtp_weights`); unset follows `mtp_weights`. The subset is re-quantized
  from fp16 head rows on every rebuild, so any combination is legal (e.g. drafter int8 +
  subset fp16 for maximum draft fidelity, or subset int4/q6 for a smaller/faster
  master-local GEMV). INT8 uses per-group(128) scales (per-row fallback), INT4/Q6
  per-group(32). Verification always uses the target's full head — only the acceptance
  rate can move, never the output distribution.

### LoRA on tensor parallel + MTP

Adapters work on every TP layout, including the row-parallel `down_proj` paths
(`EXL2_TP_DOWN_RS=1`, `EXL2_TP_ROW_REPL_DOWN`). Each rank computes its shard's LoRA delta
`(x_shard @ A[a:b]) @ B` and adds it to the full-hidden partial **before** the
reduce-scatter (prefill) / all-reduce (decode), so the collective sums every rank's
contribution exactly once. Previously any LoRA raised `NotImplementedError` on those
layouts, forcing `DOWN_RS=0` on MP+MTP batch.

Multi-batch applies a **per-row adapter mask**, so different slots can carry different
adapters (or none) in the same batch. LoRA identity travels with a cloned lineage.
LoRA replacement `lm_head`s stay fp16 (the weight-only head quantization is skipped).

### Reasoning budget (opt-in, default off)

Caps the tokens a model may spend inside its thought/reasoning channel, then makes it
answer. Set on `ExLlamaV2Sampler.Settings`:

| Setting | Default | Meaning |
|---|---|---|
| `reasoning_budget_tokens` | 0 | Reasoning-token cap; 0 = unlimited (feature off) |
| `reasoning_budget_message` | `""` | Text forced after the closer when the cap is hit |
| `reasoning_start_tag` / `reasoning_end_tag` | None | Channel tags (model/template specific) |
| `reasoning_suppress_header` | None | Header stripped from the channel (e.g. `thought\n`) |
| `reasoning_budget_start_open` | False | Prompt already opened the channel → count immediately |

Once the cap is reached, the closer tag followed by the message is **forced into the
stream one token per step**, then normal sampling resumes on the answer. Forcing happens
at the token-accept point (`ExLlamaV2ReasoningBudget` in `generator/hooks.py`), so the KV
advances normally — **no re-prefill, no second request**, and the forced text is part of
the sequence the model continues from. If the model closes the channel itself before the
cap, nothing is forced.

```python
settings.reasoning_budget_tokens = 512
settings.reasoning_budget_message = "\n\nI have reached my reasoning limit. Final answer:"
settings.reasoning_start_tag = "<|channel>"     # Gemma-4
settings.reasoning_end_tag = "<channel|>"
settings.reasoning_suppress_header = "thought\n"
```

**MTP cost is confined to the forcing window.** While the budget is merely *counting* it
never alters a token, so MTP **probabilistic speculative acceptance stays enabled** and
runs at full speed for all the reasoning tokens and the whole answer. Only the handful of
injected closer/message tokens override the sampled token; each such override clears
`mtp_pending_decided` so the existing deviation/resync path rewinds and recommits (the
cached draft rows were conditioned on the overridden prefix). The gate is on `forcing`,
not `enabled` — the budget costs a few resyncs, not a slower request.

**Limitation:** built-in MTP (Qwen3.5/3.8) is greedy-only and cannot rewind its GDN
recurrent state across a forced deviation, so the budget is skipped there with a logged
notice. With the budget off there is no tracking and no behaviour change.

Through TabbyAPI: `model.reasoning_budget_tokens` / `model.reasoning_budget_message`, with
per-request overrides of the same names on chat completions.

### Regex pattern banning (`ban_regex`, opt-in)

Hard-ban regex patterns (antislop banlists, e.g. "not X but Y" constructions) from the
generated text. Implemented as `RegexBanFilter`
(`exllamav2/generator/filters/regex_ban.py`): **proactive logit masking**, not
detect-and-rewind — at every sampling position the tokens that would complete a banned
pattern against the generated tail are masked before sampling, so nothing is ever
regenerated. The mask applies to the target's verify logits per position, which means it
rides **MP + MTP + multi-batch** through the normal speculative-acceptance math (a banned
draft token is simply rejected), keeps the parallel acceptance-precompute fast path, and
composes with grammar filters. Requires the `regex` Python module (partial matching).

- Patterns compile with `IGNORECASE | MULTILINE | DOTALL`; typographic apostrophes fold
  to `'`. Enforcement window: the last 512 characters of generated text.
- Unarmed steps cost tens of microseconds; armed steps use precomputed literal indexes
  (only 262 of 262144 Gemma tokens contain "but"), signature prefilters, and vectorized
  first-character class bans.
- Correctness gate: `mtp/regex_ban_test.py` — brute-force ban-set parity on random states,
  speculative-clone contract, real-vocab checks, perf budgets.

Through TabbyAPI: `sampling.ban_regex` (list of patterns) in `config.yml`, with a
per-request `ban_regex` override. Default off — no behaviour change when unset.

### MoE expert CPU/RAM offload (opt-in, by expert count)

`EXL2_MOE_OFFLOAD=N` (TabbyAPI: `model.moe_offload_experts: N`) keeps the **last N
experts of every MoE layer in pinned host RAM**; `N >= num_experts` offloads them all.
One GPU staging slot per projection is **shared** across the offloaded experts of a
layer (all same-shape), H2D-filled on demand when routing selects a cold expert — so
GPU holds one expert's data, not N. Small per-expert constants (permutations, scale
metadata) stay GPU-resident; the `q_handle` is built against the staging slot once.
Offload forces the per-expert torch loop (the fused `q_moe_mlp` kernel needs every
expert resident): slower decode, much lower VRAM — the trade-off for fitting large MoE
models on small cards. Default 0 = off.

**MP tensor-parallel:** MoE runs on the MP path with **replicated experts** (every rank
holds the full MoE and runs it identically; the residual is gathered/sharded around the
block). Offload moves cold experts to pinned RAM on *each* rank. Resident experts use the
graph-safe fused kernel (TP graphs stay on); offloaded MoE runs eager because its
data-dependent routing + H2D staging cannot be baked into a replayed graph. Verified on a
synthetic Qwen3MoE across 4 GPUs (N=0/4/8 greedy ids identical). Expert column/row TP
*sharding* (less VRAM than replication) is future work.

**Multi-model MP:** the fused TP attention kernel only covers head_dim 256/512 without
qk_norm; other families (Qwen3/Qwen3MoE with qk_norm, Llama head_dim 128, …) automatically
take the generic eager TP attention path (FlashInfer/SDPA, qk_norm-aware). KV-head count
must be ≥ the TP world size (a rank owning zero KV heads is unsupported, as for Gemma-4).
The `head_norm` kernel now supports head_dim < 64 (Qwen3's head_dim 32): it pads the
reduction to a full warp so the shuffle sum is correct (previously half-warp launches
corrupted qk_norm). Verified vs torch RMSNorm for hd 32/64/128/256/512.

**Expert TP sharding (EXPERIMENTAL, opt-in):** `EXL2_MOE_TP_SHARD=1` (default 0 =
replicate) splits each expert's FFN across ranks (column-parallel w1/w3, row-parallel w2)
like a dense MLP — ~world× less expert VRAM/RAM per rank and ~world× less offload PCIe
traffic; works on 2/3/4 GPUs (uneven splits). **Caveat:** a Qwen3-family MP attention
parity gap (prefill logits cos ~0.83 vs single-device, present in replicated MP too) is
still open, so sharded Qwen3 output is not yet verified coherent — keep it opt-in until
that attention bug is fixed (see `newplan.md`). Gemma-4 (the tested family) is unaffected.

### Quantization & offload — quick configuration

All INT8/offload features are **opt-in, default off**; the fp16 paths are byte-identical
when disabled. Each is independent — enable any combination.

| Feature | TabbyAPI option | Env var | Effect | VRAM |
|---|---|---|---|---|
| Target KV INT8 **primary** | `model.kv_cache_int8: true` or `kv_cache: int8` | `EXL2_KV_INT8=1` / `EXL2_KV=int8` | decode + verify read INT8 (full layers) | **−~50% KV** (no fp16 shadow) |
| Target KV **q6 / int4** | `model.kv_cache: q6` \| `int4` | `EXL2_KV=q6` \| `int4` | finer VRAM/quality trade; CUDA-core verify | **−~62% / −~75% KV** |
| **Per-side** K/V precision | `model.kv_cache_k: fp16` + `kv_cache_v: q6` | `EXL2_KV_K` / `EXL2_KV_V` | K exact, V compressed | mixed |
| **SWA-ring** precision (separate) | `model.swa_kv_cache[_k\|_v]` | `EXL2_KV_SWA[_K\|_V]` | sliding layers quantized independently | **−50…75% ring KV** |
| INT8 weight-only **lm_head** (HB16) | `model.head_weights: int8` (legacy `head_int8: true`) | `EXL2_HEAD_WEIGHTS=int8` | ~2× logits GEMV (decode + verify) | **−~50% head** (fp16 dropped) |
| Q6 weight-only **lm_head** (HB16) | `model.head_weights: q6` | `EXL2_HEAD_WEIGHTS=q6` | between int8 and int4 | **−~62% head** |
| INT4 weight-only **lm_head** (HB16) | `model.head_weights: int4` | `EXL2_HEAD_WEIGHTS=int4` | ~4× logits GEMV; coarser logits — A/B acceptance | **−~72% head** (fp16 dropped) |
| MTP drafter INT8 **weights** | `draft_model.mtp_weights: int8` (legacy `mtp_int8_weights: true`) | `EXL2_MTP_WEIGHTS=int8` | +12% gen @25k | ~neutral |
| MTP drafter Q6/INT4 **weights** | `draft_model.mtp_weights: q6` \| `int4` | `EXL2_MTP_WEIGHTS=q6` \| `int4` | less draft weight traffic; A/B acceptance | **−~62% / −~72% drafter weights** |
| MTP KV INT8 **primary** | `draft_model.mtp_int8_kv: true` | `EXL2_MTP_INT8_KV=1` | halved long-ctx draft KV read | **−~40% MTP shadow** |
| EAGLE **own-KV** precision | `draft_model.mtp_kv_cache[_k\|_v]` | `EXL2_EAGLE_KV[_K\|_V]` | fp16/int8/q6/int4, per side | **−50…75% own KV** |
| MoE expert offload | `model.moe_offload_experts: N` | `EXL2_MOE_OFFLOAD=N` | fit big MoE on small cards | experts → host RAM |
| MoE expert TP sharding (experimental) | — | `EXL2_MOE_TP_SHARD=1` | split experts across ranks | ~world× less expert VRAM/RAM |

Example `config.yml` (MP + MTP, all INT8 features on, MoE offload for a MoE model):

```yaml
model:
  model_name: Gemma-4-31B-IT-EXL25-6U-HAD-AWQ-HB16
  backend: exllamav2
  tensor_parallel: true
  tensor_parallel_backend: mp
  gpu_split: [22, 22, 22, 22]
  cache_size: 160000
  kv_cache_int8: true          # target INT8-primary KV (decode + verify; −KV VRAM)
  # moe_offload_experts: 8     # for MoE models: last 8 experts/layer -> pinned RAM
draft_model:
  draft_mode: mtp
  draft_model_name: gemma-4-31B-it-assistant
  draft_num_tokens: 3
  mtp_draft_graph: true
  mtp_int8_weights: true       # drafter INT8 GEMVs (+12% gen)
  mtp_int8_kv: true            # drafter INT8-primary KV shadow (-40% shadow VRAM)
```

Or purely via environment (no TabbyAPI): `EXL2_KV_INT8=1 EXL2_MTP_INT8_W=1
EXL2_MTP_INT8_KV=1 EXL2_MOE_OFFLOAD=8`.

**Which KV mode to pick:** both the *target* cache (`kv_cache_int8` / `kv_cache`) and the
*MTP* shadow (`mtp_int8_kv`) are **PRIMARY** — the quantized copy replaces the fp16 one,
so both **reduce** VRAM (target ~−50% at int8, MTP shadow ~−40%). Neither keeps an fp16
shadow alongside. (The old "target INT8 is speed-only and adds ~50% VRAM" design was
replaced on 2026-11-24; fp16 full-depth buffers now exist only as transient prefill
staging.)

For a finer VRAM/quality trade than int8, use `kv_cache: q6` (~−62%) or `int4` (~−75%),
and set the sliding-window rings separately with `swa_kv_cache`. K and V can differ —
`kv_cache_k: fp16` + `kv_cache_v: q6` keeps the attention logits exact while compressing
the value read. See [Quantized KV cache](#quantized-kv-cache-opt-in-default-fp16) for the
kernel-dispatch caveat (q6/int4 verify runs on CUDA cores, not the tensor-core FA2 path).

### Priority prompt scheduler (opt-in, MP + MTP multi-batch)

Shortest-prompt-first admission with a small micro-batch window, so short requests are not
stuck behind multi-second long prefills. Includes a **reprocess-abuse penalty**: long prompts
that repeatedly FULLY re-prefill from scratch (tracked by prompt fingerprint — prefix hash +
length bucket, no API-key tracking) are deprioritized and held briefly; re-rendered last
replies take the partial-reuse paths and never count. Aging bounds starvation. Through
TabbyAPI: `model.priority_queue: true` (+ `batch_window_ms`, `reprocess_*` options). Default
off. Mid-prefill preemption (`priority_preempt`, alias `prompt_preempt`, **default off**,
opt-in) admits short jobs between the chunks of a running long prefill; the earlier slot-reuse
crash chain is fixed (a slot is free only when it holds no job) and verified under contention —
including the hybrid Qwen3.8-27B backbone with built-in MTP (per-row GDN staging keeps every
row's recurrent state exact across nested admissions).

**Hard full-prefill cap** (`model.max_reprocess_tokens`, default 0 = off; env
`EXL2_MAX_REPROCESS_TOKENS`): ANY prompt over the cap that would prefill from scratch —
brand-new or a full re-process of cached context — is rejected with HTTP 400
(`full_reprocess_disabled`) before prefill. Partial re-processing is never gated:
conversations grow past the cap naturally through continuations, and edits to recent
history keep working. Rejected requests preserve the cached lineage (no retry bypass).

### Engram (n-gram) table storage modes

For models with hashed n-gram embedding tables (e.g. Qwen3.8-Flash-Next): `EXL2_NGRAM_MODE` =
`disk` (pread per lookup from SSD/NVMe, default), `ram` (full table in host RAM), or `hybrid`
(disk + bounded LRU row cache, `EXL2_NGRAM_HYBRID_MB`, default 1024). Never VRAM-resident.
Through TabbyAPI: `model.ngram_mode` / `model.ngram_hybrid_mb`.

### DFlash block-diffusion drafting (MP, batch 1)

[DFlash](https://huggingface.co/z-lab/gemma-4-31B-it-DFlash) (z-lab,
[paper](https://arxiv.org/abs/2602.06036)) denoises a whole block — one anchor token plus up to
15 mask tokens — in **one parallel forward**, conditioned on the target's residual streams at
six layers. Draft cost is ~flat in window width, which is where DFlash wins over MTP at large
windows. Same verify/accept protocol as MP MTP (every emitted token comes from the target's
verified distribution). First end-to-end runs verified (~51 tok/s at W=3); long-context and
tool-loop validation in progress.

Through TabbyAPI: `draft_model.draft_mode: dflash` (auto-detected for DFlash checkpoints under
`mtp` mode). The drafter needs ~6.6 GB extra on its device at 32k cache (~9.2 GB at 160k) — on
2-GPU splits set `draft_device` to a worker GPU. exllamav2 side: `DFlashDrafter`
(`exllamav2/dflash_drafter.py`); greedy parity harness `mtp/dflash_test.py`.

---

## Environment variables reference (complete)

All `EXL2_*` knobs across both forks, with code defaults. TabbyAPI config keys
that set an env var are noted; **env wins over config** where both exist.
Feature flags default to the shipped behavior — change only for A/B or debugging.
The same reference lives in
[tabbyAPI's fork docs](https://github.com/Ready-Art/tabbyAPI-Fork/blob/ReadyArt/docs/11.-ReadyArt-ExLlamaV2-Fork.md).

**TP collectives / parallelism:**

| Variable | Default | Purpose |
|---|---|---|
| `EXL2_TP_P2P` | 1 | In-graph PCIe P2P kernels for small MP decode collectives; 0 = pure NCCL |
| `EXL2_TP_SEQPAR` | 1 | Sequence-parallel prefill; 0 = replicated prefill (A/B) |
| `EXL2_TP_DECODE_REPLICATED` | 1 | Full-width residual decode (q_len ≤ 32); skips tiny post-norm stat allreduces |
| `EXL2_TP_VOCAB_HEAD` | 1 | Vocab-parallel lm_head + logits allgather |
| `EXL2_TP_VOCAB_EMBED` | 1 | Vocab-parallel embedding + SUM-reduce |
| `EXL2_TP_O_RS` | 1 | o_proj reduce-scatter variant (2 = all-layer host-resident shards, opt-in) |
| `EXL2_O_RS_CPU` | 1 | Pinned-host o-RS shards staged per layer into a shared GPU pool (VRAM fix) |
| `EXL2_TP_DOWN_RS` | 1 | down_proj row-parallel + reduce-scatter (default ON; capture stall fixed 2026-12-03) |
| `EXL2_TP_ROW_REPL` | 1 | ROW_REPL master switch |
| `EXL2_TP_ROW_REPL_O` | 1 | o_proj fp16 row-parallel fusion (default ON, user-confirmed) |
| `EXL2_TP_ROW_REPL_DOWN` | 0 | fp16 down row-path (off — VRAM-prohibitive ~3.4 GB/rank; DOWN_RS covers down) |
| `EXL2_TP_FUSE_AGNR` | auto | Allgather+norm-stat fusion threshold mode |
| `EXL2_TP_FUSE_AGNR_KV` | 8192 | Row threshold for the KV allgather+norm fusion |
| `EXL2_TP_GRAPH_KV_ENVELOPE` | 2048 | Graph-replay KV envelope; steps outside it trigger recapture |
| `EXL2_TP_GRAPHS` | via tabby `tp_graphs` | TP whole-step CUDA graphs |
| `EXL2_X25_SHARE` | 1 | EXL2.5: shared AWQ+Hadamard input transform applied once per block instead of per GEMM |

**MTP drafting:**

| Variable | Default | Purpose |
|---|---|---|
| `EXL2_MTP_DIST_XATTN` | 1 | Distributed drafter cross-attn (local KV shard + NCCL partials); 0 = IPC peer-read |
| `EXL2_MTP_TP` | 0 (tabby `mtp_tp: true` sets 1) | TP-sharded drafter vocab head |
| `EXL2_MTP_DRAFT_GRAPH` | 1 (tabby `mtp_draft_graph`) | Whole-window drafter CUDA graph |
| `EXL2_MTP_BONUS_ELIM` | 1 | Eliminate the separate 1-token bonus forward; 0 = old protocol |
| `EXL2_MTP_TARGET_NORM` | 1 | Built-in drafter: apply the target's final norm to piped states |
| `EXL2_MTP_WARMUP` | 1 | Pre-compile FlashInfer kernels at load (dummy prefill + draft step) |
| `EXL2_MTP_WEIGHTS` | fp16 (tabby `mtp_weights`) | Drafter weight precision: fp16/int8/q6/int4 (overrides `EXL2_MTP_INT8_W`) |
| `EXL2_MTP_INT8_W` | 0 (tabby `mtp_int8_weights`) | Legacy INT8 drafter GEMV weights (= `EXL2_MTP_WEIGHTS=int8`) |
| `EXL2_MTP_INT8_KV` | 0 (tabby `mtp_int8_kv`) | INT8-primary gathered shadow / built-in own-KV / legacy EAGLE own-KV int8 |
| `EXL2_EAGLE_KV` | unset (tabby `mtp_kv_cache`) | EAGLE own-KV precision, both sides: fp16/int8/q6/int4 |
| `EXL2_EAGLE_KV_K` / `EXL2_EAGLE_KV_V` | unset (tabby `mtp_kv_cache_k` / `_v`) | One side of EAGLE's own KV, overrides `EXL2_EAGLE_KV` |
| `EXL2_EAGLE_KV_GROUP` | 32 | EAGLE int8 own-KV scale group along head_dim (0 = per-head) |
| `EXL2_EAGLE_KV_Q_GROUP` | 32 | EAGLE q6/int4 own-KV scale group |
| `EXL2_EAGLE_VERIFY` | 0 | Load-time EAGLE verify warmup (implementation-fault vs finetune-mismatch localizer) |
| `EXL2_EAGLE_DEBUG_TOKENS` | 0 | Per-round draft-vs-target token log + prefill state / own-KV RMS fingerprints |
| `EXL2_EAGLE_TORCH_ATTN` | 0 | A/B: torch-reference draft attention instead of the INT8 decode kernel |
| `EXL2_EAGLE_HEAD_CHECK` | 0 | Periodic draft/head top-5 + own-KV RMS dump |
| `EXL2_EAGLE_TP` | 0 | TP-shard the EAGLE drafter's weights + own-KV across the MP ranks (Megatron col/row parallel, NCCL `draft_group` lockstep, vocab-head shard allgather). Cuts the per-round draft weight read ~world×. Opt-in, eager; needs MP + INT8 weights + vocab-parallel head + heads divisible by world. Master keeps full weights/KV for prefill/commit; bypasses the master-only draft graph while active |
| `EXL2_DFLASH_TP` | 1 | TP-shard the **DFlash2** drafter across the MP ranks to cut master-GPU VRAM (~3 GB at int4 / ~5.7 GB at fp16 on Muse TP4). Megatron col-parallel q/k/v/gate/up + row-parallel o/down (group-aligned packed slices) + head-aligned `fused_kv` shard + head-local KV ring; conv/selector codebooks/norms/rope/fc replicated full-H; the borrowed head is **dropped** — draft logits reuse the target's resident vocab-parallel shards (raw `head_int8_matmul` + `draft_group` allgather, PR-803). Feed broadcasts the joined aux to the ranks (replicated fc). Eager (DFlash drafts eagerly), 2 fp32-partial allreduces/layer on `draft_group`. `setup_tp` falls back to master-only (byte-unchanged) unless: DFlash2 + quantized weights (int8/int4/q6) + nq/nkv divisible by world + vocab-parallel head + no LoRA head + group-aligned row shards. `=0` forces master-only. Gates: `mtp/dflash_tp_cpu_test.py` (shard layout), `mtp/dflash_tp_parity.py` (greedy TP-on/off emitted-id parity) |
| `EXL2_VERIFY_PREFILL` | 1 | hd512 verify via single-pass paged prefill; 0 = per-row split-KV decode (slower at long ctx) |
| `EXL2_VERIFY_HD512_SPLIT` | 0 | Custom hd512 split-KV verify kernel (A/B; measured slower than FI) |
| `EXL2_BATCH_DRAFT_PERROW` | 0 | A/B: per-row batch draft FI wrappers |
| `EXL2_BATCH_DRAFT_XCHECK` | 0 | Debug: batch vs scalar/target draft cross-check every 25 rounds |
| `EXL2_BATCH_THINK_DBG` | 0 | Debug: batch think-channel state dumps |

**Sparse draft head:**

| Variable | Default | Purpose |
|---|---|---|
| `EXL2_SPARSE_DRAFT_HEAD` | 0 (tabby `sparse_draft_head` sets it) | Sparse vocab-subset size for the draft head |
| `EXL2_SPARSE_WEIGHTS` | unset = follow `EXL2_MTP_WEIGHTS` (tabby `sparse_weights`) | Sparse-head subset precision: fp16/int8/q6/int4, independent of the drafter layers |
| `EXL2_SPARSE_MIN_OBSERVED` | 256 | Observed-token threshold before the head activates (was 4096; lower it for very short prompts) |
| `EXL2_SPARSE_REENABLE_TOKENS` | 8192 | New-token cooldown before a miss-gate-disabled head re-enables |
| `EXL2_SPARSE_REBUILD_MIN_CHANGE` | 0.02 | Min frequency-subset change to trigger a rebuild |

**Attention / FlashInfer / KV:**

| Variable | Default | Purpose |
|---|---|---|
| `EXL2_KV_INT8` | 0 (tabby `kv_cache_int8`) | Legacy INT8-primary target KV (= `EXL2_KV=int8` when nothing explicit is set) |
| `EXL2_KV` | unset (tabby `kv_cache`) | Full-attention KV precision, both sides: fp16/int8/q6/int4 |
| `EXL2_KV_K` / `EXL2_KV_V` | unset (tabby `kv_cache_k` / `_v`) | One side of the full-attention KV, overrides `EXL2_KV` |
| `EXL2_KV_SWA` | unset (tabby `swa_kv_cache`) | Sliding-window ring precision, both sides (default fp16) |
| `EXL2_KV_SWA_K` / `EXL2_KV_SWA_V` | unset (tabby `swa_kv_cache_k` / `_v`) | One side of the SWA rings, overrides `EXL2_KV_SWA` |
| `EXL2_KV_INT8_GROUP` | 0 | Target int8 KV scale group along head_dim (0 = per-(token,head)) |
| `EXL2_KV_Q_GROUP` | 32 | Target q6/int4 KV scale group (must divide hd and be a multiple of hd/32) |
| `EXL2_HEAD_WEIGHTS` | fp16 (tabby `head_weights`) | lm_head weight precision: fp16/int8/q6/int4 (HB16; overrides `EXL2_HEAD_INT8`) |
| `EXL2_HEAD_INT8` | 0 (tabby `head_int8`) | Legacy INT8 weight-only lm_head (= `EXL2_HEAD_WEIGHTS=int8`; load-time quantize, fp16 dropped) |
| `EXL2_INT8_FA2` | 1 | FA2-style INT8 verify kernel dispatch gate (shape-gated); 0 disables the stage |
| `EXL2_INT8_HMMA` | 1 | HMMA INT8 verify kernel dispatch gate; 0 disables the stage |
| `EXL2_FI_GUARD` | 0 | FlashInfer buffer-integrity guard (only active at kv > 20000 when enabled) |
| `EXL2_FI_SPLITKV` | 1 | Split-KV in FI verify; 0 restores the `disable_split_kv` stopgap |
| `EXL2_FI_DECODE_SPLITKV` | 0 | 1 restores dynamic split-KV in FI decode (A/B) |
| `EXL2_PREFILL_CUDNN` | 1 | cuDNN FI prefill backend; 0 disables |
| `EXL2_PREFILL_HD512_CUDA` | 1 | Experimental hd512 wmma prefill kernel; 0 = fa2 |
| `EXL2_GDN_CUDA` | 1 | Fused GDN delta-scan CUDA kernel (hybrid backbones) |
| `EXL2_GDN_KERNEL_MAX_T` | 64 | Max tokens per GDN kernel launch |
| `EXL2_MOE_TP_SHARD` | 0 | MoE expert TP sharding (parity bug open — opt-in) |
| `EXL2_MOE_OFFLOAD` | 0 (tabby `moe_offload_experts`) | Last-N-experts pinned-host offload |

**Prefill / prompt cache / scheduler (tabbyAPI side unless noted):**

| Variable | Default | Purpose |
|---|---|---|
| `EXL2_PREFILL_TRACE` | 1 | Per-chunk `[prefill]` coll/attn/gemm trace + `[prefill-coll]` transfer-vs-stall discriminator (exllamav2) |
| `EXL2_PREFILL_DECODE_INTERLEAVE` | 512 | Batch prefill step cap so decode rounds interleave; 0 = full chunks |
| `EXL2_ADMIT_VRAM_HEADROOM_MB` | 1500 | Batch-admission VRAM headroom gate; 0 disables |
| `EXL2_OFFLOAD_RAM_MARGIN_MB` | 8192 | MemAvailable margin required before an offload |
| `EXL2_BATCH_CLONE_MIN` | 512 | Min shared prefix for clone / partial / cold match |
| `EXL2_BATCH_KV_CLONE` | 1 | Cross-slot KV cloning |
| `EXL2_PROMPT_REUSE` | 1 | 0 forces a full reset + re-prefill every turn (A/B isolation) |
| `EXL2_PROMPT_OFFLOAD` | 1 | 0 kills BOTH cold tiers (RAM + disk) |
| `EXL2_PROMPT_DISK` | 1 | 0 kills the disk tier only |
| `EXL2_PROMPT_DISK_PATH` | config `prompt_cache_disk_path` | Disk-tier directory override |
| `EXL2_PROMPT_DISK_LIMIT_MB` | config `prompt_cache_disk_limit_mb` | Disk-tier hard cap override |
| `EXL2_PROMPT_RAM_LIMIT_MB` | config `prompt_cache_ram_limit_mb` | RAM-tier cap override (0 ⇒ VRAM+DISK) |
| `EXL2_MAX_REPROCESS_TOKENS` | config `max_reprocess_tokens` | Hard full-prefill cap override |
| `EXL2_SCHED_DEBUG` | 0 | Effective scheduler state, priority reorders, preemption admissions |
| `EXL2_PROMPT_CACHE_DEBUG` | 0 | Every prompt-cache decision (`[pcache]` branch + bookkeeping) |
| `EXL2_OFFLOAD_DEBUG` | 0 | Cold-match decision detail (match/boundary/ring origins) |

**VRAM accounting / debug dumps (diagnostics only):**

| Variable | Default | Purpose |
|---|---|---|
| `EXL2_VRAM_TRACE` | 1 | Load-time `[vram]` component accounting |
| `EXL2_VRAM_WATCH` | 0 | Periodic per-device VRAM + graph/wrapper/cold-store accounting |
| `EXL2_VRAM_CENSUS` | 0 | Live-tensor census with deltas (with VRAM_WATCH) |
| `EXL2_VRAM_REFS` | 0 | Reference chains for census deltas |
| `EXL2_MTP_COST_TRACE` | 0 | MTP round-cost decomposition |
| `EXL2_TP_DEBUG`, `EXL2_TP_DUMP`, `EXL2_TRACE_X`, `EXL2_ATTN_DBG`, `EXL2_MLP_DUMP`, `EXL2_L0_POST`, `EXL2_MOE_DBG`, `EXL2_P2P_DEBUG`, `EXL2_TP_GRAPH_DEBUG` | unset | Dev tensor/plan dumps + assertions (set to a path or `sd`) |

**Test / quantization harness:**

| Variable | Default | Purpose |
|---|---|---|
| `EXL2_CAL_DATASET` | "" | Calibration dataset override for quantization |
| `EXL2_RUN_M3_PROBES` | unset | 1 enables the m3 probe tests |
| `EXL2_GDN_HF_DIR` | unset | Flash-Next HF checkpoint path for conversion tests |

---

## Gemma-4-31B-IT

`Gemma4ForConditionalGeneration` is supported for **text only** (vision tensors are skipped;
passing an image raises a clear error). The model mixes two attention geometries, which is why
several internals are per-layer:

| | sliding layers (50) | full layers (10) |
|---|---|---|
| `head_dim` | 256 | 512 |
| kv heads | 16 | 4 |
| RoPE | default, theta 10000 | proportional, 0.25, theta 1e6 |
| `v_proj` | present | absent (`attention_k_eq_v`: V is K) |
| KV cache | ring buffer, 1280 tokens | full `max_seq_len` |

Both geometries run on FlashInfer on sm86: the hd512 full layers use the paged decode wrapper
(including CUDA-graph mode) and FlashInfer prefill; the sliding layers use its windowed kernels.

Use the `gemma4` prompt format:
```
<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n
```

**Untied-head finetunes are supported:** the head loader prefers a distinct `lm_head.weight`
over the tied `embed_tokens` fallback, and head shards stored with a bare `lm_head.weight` key
(some community finetunes) are remapped automatically. Budget ~2.8 GB extra VRAM on the
head-owning rank for an fp16 untied head.

MTP speculative decoding is supported on both TP and MP — the assistant drafter cross-attends to
the target's K/V, which the TP/MP cache layers gather onto the drafter device.

---

## OpenAI-compatible server (TabbyAPI)

**[ReadyArt/tabbyAPI-Fork](https://github.com/Ready-Art/tabbyAPI-Fork)** (branch `ReadyArt`)
integrates this fork into [TabbyAPI](https://github.com/theroyallab/tabbyAPI), so Gemma-4-31B-IT
runs behind an OpenAI-compatible API with:

- `tensor_parallel_backend: sp` (single-process TP) or `mp` (one worker per GPU),
- MTP drafting via `draft_model.draft_mode: mtp` + the
  [gemma-4-31B-it-assistant](https://huggingface.co/google/gemma-4-31B-it-assistant) drafter
  (full sampler on both SP and MP),
- TP CUDA graphs (`tp_graphs`) and FlashInfer controls,
- Gemma-4 **thinking** (thought-channel `reasoning_content`) and **tool calls** (`gemma4` tool
  format), plus `reasoning_effort` on chat completions,
- **structured output** (grammar / JSON schema) on the MP + MTP speculative path, not just
  single-process,
- per-side / per-layer-class **KV precision**, weight-only head/drafter quantization, LoRA,
- **built-in [BeaverNet](https://net.beaverai.org) sharing** (opt-in `beavernet:` config):
  serve your model to the community compute pool over one outgoing WebSocket — no public URL,
  tunnel or open port; API-key-only, never the admin key. Implemented against agent protocol v1
  and mock-server tested, but **untested against the live BeaverNet service** — it should be
  wired in right; see the TabbyAPI fork's
  [Sharing docs](https://github.com/Ready-Art/tabbyAPI-Fork/blob/ReadyArt/docs/06.-Sharing.md),
- the experimental features above (multi-batch, prompt-cache RAM + disk offload, DFlash).

See the TabbyAPI repo's
[docs/11.-ReadyArt-ExLlamaV2-Fork.md](https://github.com/Ready-Art/tabbyAPI-Fork/blob/ReadyArt/docs/11.-ReadyArt-ExLlamaV2-Fork.md)
for configuration and limitations.

## Conversion & quantization

Quantize to EXL2 or EXL2.5 with `convert.py`; spread the work across GPUs with `-d` (device list)
and `-crs on` (shard calibration rows), or run several conversions in parallel on separate GPUs:

```sh
python convert.py -i <hf_fp16_model> -o <work_dir> -cf <out_dir> \
    -b 6.0 -hb 16 -d 0,1,2,3 -crs on
```

**Multi-GPU quantization** (`-d 0,1,2,3`) distributes *independent tensors* across devices
— tensors are never split. The first entry is the primary. Quantization workers release the
GIL so the devices actually run concurrently (they previously serialized on it), and
Hessian inversion is sharded by group across the `-d` devices instead of running entirely on
the primary. `-crs on` additionally shards *calibration rows* across devices (one module
replica each); it is **off by default** because it needs VRAM for a replica per device, and
a device that cannot hold one is dropped.

**Very large models (e.g. 128B):** split measurement from quantization so the measurement
pass does not have to co-reside with the quant working set:

```sh
python convert.py -i <hf_model> -o <work> -om measurement.json ...   # pass 1: measure only
python convert.py -i <hf_model> -o <work> -cf <out> -m measurement.json ...  # pass 2: quantize
```

See **[doc/convert.md](doc/convert.md)** for all arguments, the multi-GPU process, parallel
conversions, hardware requirements, and how to run the converted model tensor-parallel.

## Upstream features

The dynamic generator (batching, smart prompt caching, K/V dedup, simplified API), sampling
filters, Q4 cache, and the rest of upstream ExLlamaV2 are retained. See
[doc/dynamic.md](doc/dynamic.md) and the [examples/](examples/) directory. Upstream docs:
[ExLlamaV2 wiki](https://github.com/turboderp/exllamav2/wiki).

## Feedback & contributions

- **Want a change?** Open a [GitHub issue](https://github.com/Ready-Art/exllamav2-Fork/issues) —
  bug reports, feature requests, and performance observations are all welcome. For perf reports,
  include your hardware/topology and the numbers you measured.
- **Pull requests are welcome.** Open a [PR](https://github.com/Ready-Art/exllamav2-Fork/pulls)
  against the `ReadyArt` branch with a clear description of what you're changing and why.

## License

MIT, as upstream ExLlamaV2. See [LICENSE](LICENSE). This fork is not affiliated with the original
ExLlamaV2 authors; all original credit belongs to them.
