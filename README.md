# llama-of-vega.cpp

## A quick overview
_Human-drafted_

Agent optimized llama.cpp (and Unsloth llama.cpp) fork with many optimizations focused on a relatively narrow set of frontier open models that can run on 2x32GB. 
It's hyper optimized for a pair of MI60 and MI50 Radeon datacenter cards with incredibly fast memory (HBM2) but fairly dated compute (no tensor cores etc.). I use this stack regularly and it's surprisingly power and cost effective for local inferencing.

A few notes:
- I care a fair bit about getting high quality inferencing results, so you won't see Strata style tricks to get fast tokens at the cost of accuracy (KV caches kept at FP16 typically, no experts ablated etc.)
- As much as possible, we'll try and inference with Q8 weights, both for accuracy and because packing / unpacking tinier quants can be surprising overhead on these GPUs  
- My current server doesn't have a great PCI topology so I'm not optimizing for RCCL at this stage
- The GPUs are power limited (170W for MI50, 220 for MI60)
- By request I've added a [dockerized version](https://github.com/kinchahoy/llama-of-vega.cpp/tree/main/docker)

I've pulled a lot of optimization ideas from many gfx906 focused repos (I've tried to have agents attribute the sources below). The few original ideas here (if any) are around setting the focus and encouraging agents to rebalance compute onto the faster card and leverage the slower card for its equally fast memory

## Agent overview
_AI-drafted_

**Status datestamp: 2026-12-06** | Upstream base: [`ggml-org/llama.cpp` `16daf82ee2`](https://github.com/ggml-org/llama.cpp/commit/16daf82ee2)

**Docs:** [gfx906 Guide](gfx906/README.md) | [Docker Setup](docker/README.md) | [Server Presets](gfx906/server/models.ini) | [27B Optimization Journey](gfx906/27B-JOURNEY.md) | [Upstream README](README.llama.cpp.md)

`llama-of-vega.cpp` is a community fork of [llama.cpp](https://github.com/ggml-org/llama.cpp) tuned for long-context (50-100K+ token), 1-4 parallel slot agentic inference on legacy AMD **Vega 20 / gfx906** GPUs (**Radeon Instinct MI60 / MI50**, 32 GiB HBM2 each, no matrix units / MFMA). It is not affiliated with or endorsed by the upstream llama.cpp project; the full upstream README is preserved in [README.llama.cpp.md](README.llama.cpp.md).

- **Target workload**: Long-context agentic inference (**50-100K+ tokens**, where both prompt processing and token generation matter) across **1-4 parallel slots** on legacy 32 GiB AMD gfx906 hardware.
- **Approach**: Prioritize reusable, model-independent kernel and architecture wins (attention, GDN/SSM, MoE, repacked mat-vec/GEMM, multi-slot scaling) over fragile parameter tuning, while staying close to upstream for catch-up merges.
- **Quality & accuracy first**:
  - **No KV cache quantization**: All benchmarks and presets keep **F16 KV cache** by default.
  - **Full model fidelity**: No lossy expert dropping or approximation hacks; speculative decoding (MTP / DFlash2 / DSpark) preserves exact target-model output.
  - **Verification**: Kernel changes are checked with CPU-reference unit tests (`test-backend-ops`) and logit-level KL-divergence (`llama-perplexity --kl-divergence`), not just greedy text smoke tests.

## Current state & performance (2026-12-06)

_AI-drafted_

Measured on **2x gfx906 (MI60 + MI50)**, TheRock ROCm (`10.3.0a20261110`), F16 KV cache (no KV quantization), `-fa on`, `HIP_FORCE_DEV_KERNARG=1` (`llama-bench` / `llama-server`):

| Model | Hardware & Mode | PP2048 | TG128 / Serving | Notes |
| --- | --- | ---: | ---: | --- |
| **Qwen4-35B-A3B Q8_0** | 2 GPUs, `-sm tensor`, `ub 512` | **~1,288-1,349** | **84.7** plain (**86.5** peak) | 75.3 t/s @ 8K ctx; DFlash2-3 pooled **92.5 t/s** (115.1 code / 101.7 math) |
| **Qwen3.8-27B Q8_0** | 2 GPUs, `-sm tensor`, `ub 2048` | **704.0** | **39.3** plain | MTP2 ~56-61 t/s (4 users ~98 total); DFlash2-5 **63.4** short / **47.8** @ 60K |
| **Qwen3.8 Flash Next UD-IQ3_XXS** | 2 GPUs, `-sm tensor`, `ub 512` | **672.8** | **56.8** plain | DFlash2-3 **53.6** short / **55.2** @ 60K (Q8_0 draft on ROCm1) |
| **Inkling 2 Mini NVFP4 + Q8_0** | 1 GPU (MI60), `ub 512` (`ub 2048`) | **835.7** (1081) | **47.0** plain | DSpark2 (repacked) **57.8** short / **46.6** @ 68K (+36% vs plain) |

What to expect from the `llama-server` presets in [gfx906/server/models.ini](gfx906/server/models.ini) (generation t/s, F16 KV, greedy unless noted; see [Running & replicating the benchmarks](#running--replicating-the-benchmarks)):

| Preset (`models.ini`) | Model & mode | 1 user, short prompt | 1 user, long context | 2-4 users at once |
| --- | --- | ---: | ---: | --- |
| `qwen435B` | Qwen4-35B-A3B Q8_0, DFlash2-3, 65K / 1 slot | **~92.5** (up to 115 code) | 75.3 @ 8K (plain) | 1 slot |
| `qwen27b` | Qwen3.8-27B Q8_0, MTP2, 262K pool / 4 slots | **56-61** | **37.6** @ 100K | 2 users ~39 each; 4 users ~23 each (**~98 total**) |
| `qwen27b-dflash` | Qwen3.8-27B Q8_0, DFlash2-5, 131K / 1 slot | **63.4** | **47.8** @ 60K | 1 slot |
| `flashnext` | Flash Next UD-IQ3_XXS, DFlash2-3, 90K / 1 slot | **53.6** | **55.2** @ 60K | 1 slot |
| `flashnext-long` | Flash Next UD-IQ3_XXS, no draft, 131K / 4 slots | ~48 | ~29 @ 120K | 4 users ~41 total |
| `inkling` | Inkling 2 Mini NVFP4+Q8_0, DSpark2, 262K / 4 slots (ROCm0) | **57.8** (47.4 @ T=1.0) | **46.6** @ 68K | 4 slots on 1 GPU |
| `gemma4` / `gemma4-mtp` | Gemma 4 31B-it Q8_0, plain or MTP2 | ~33 (plain) | - | up to 3 slots (`gemma4-mtp`) |

Additional presets (`qwen27b-xhigh`, `qwen27b-no-reasoning`, `gpt-oss-120b`) are also included in [gfx906/server/models.ini](gfx906/server/models.ini). The context size is one unified KV pool shared by all slots; while one user prefills a long prompt, other slots wait until that prefill finishes.

### Key additions over upstream `16daf82ee2`

- **gfx906 repacked weight path (`ggml/src/ggml-cuda/q8_repack/`)**: 10 weight formats (`Q8_0`, `MXFP4`, `IQ4_NL`, `IQ4_XS`, `NVFP4`, `Q5_0`, `Q5_1`, `Q4_K`, `Q5_K`, `Q6_K`) tuned for GCN `v_dot4` without MFMA, narrow multi-column decode/verify mat-vec (including 9-16 token split passes), and fused gate+up+SwiGLU.
- **Host-staged duplex & slab-overlapped AllReduce (`ggml/src/ggml-cuda/allreduce.cu`)**: Default HIP tensor-parallel path for PCIe boards without P2P/RCCL (`-DGGML_HIP_RCCL=OFF`), whole-token HIP graph replay (with startup graph-churn protection), and exact TP shard-local greedy argmax (`LLAMA_TP_SHARD_LOGITS`).
- **FlashAttention & sparse QSA on gfx906**: Direct F16 sparse QSA indices with LDS-sorted pool IDs (zero dense mask VRAM at 32-64K), unified-KV `kv_rows` tile FA, non-power-of-2 GQA head-group padding, and HIP `(128, 4)` occupancy launch bounds on `flash_attn_ext_vec`.
- **Fused GCN kernels & MoE/GDN speedups**: Fused GDN conv+qk-norm, gates, gated-norm, and MoE shared-expert glue (`GGML_CUDA_GDN_FUSE`), optimized `dsv4-hc` hyper-connections (`GGML_CUDA_DSV4_HC_OPT`), small-M tiled split-K F32 GEMM, word-op IQ sign handling, one-wave `topk_moe_wave_cuda`, grouped MoE verify (`flashnext-moe.cuh`), two-launch wide reductions, Inkling 2 fused ops, and per-file `GGML_HIP_MAX_ILP=ON` scheduling.
- **Speculative decoding & serving**: Multi-slot recurrent state rollback (`snapshot_ring`), single-GPU DFlash2/MTP sidecar support, Qwen4 DFlash2 feature taps, repacked Inkling 2 DSpark (`LLAMA_DSPARK_REPACK=1` default), and `/models` status telemetry (`active_requests`, `idle_ms`).

### Known caveats (2026-12-06)

- Tested primarily on **gfx906 (MI50 / MI60)** with TheRock ROCm (`-DGGML_HIP_RCCL=OFF`). Non-gfx906 targets are not regularly benchmarked here.
- On systems with an MI50 on chipset PCIe lanes, set `HIP_FORCE_DEV_KERNARG=1` (exported automatically by `gfx906/server/serve.sh`) to avoid host-RAM kernarg fetch overhead on graph replay.

## ROCm / TheRock toolchain setup (gfx906)

_AI-drafted_

Standard distribution ROCm packages have dropped or degraded legacy `gfx906` (MI50 / MI60) support. `llama-of-vega.cpp` is built and tested using AMD's **TheRock** nightly Python SDK wheels (`rocm 10.3.0a20261110`, AMD Clang 24.0.0) in a standalone Python virtual environment on Linux (`7.0.0` in-tree `amdgpu` kernel driver, no system-wide ROCm install required):

```bash
# 1. Create a Python >= 3.13 venv and install TheRock ROCm SDK with gfx906 device libraries
#    (tested with 10.3.0a20261110; omit ==10.3.0a20261110 to track the latest nightly)
python3 -m venv therock-venv
source therock-venv/bin/activate
pip install --pre --index-url https://nightly.repo.amd.com/rocm/whl-next/ \
  "rocm[devel,device-gfx906,libraries]==10.3.0a20261110" \
  rocm-sdk-core==10.3.0a20261110 \
  rocm-sdk-devel==10.3.0a20261110 \
  rocm-sdk-libraries==10.3.0a20261110 \
  rocm-sdk-device-gfx906==10.3.0a20261110
```

Save an environment helper (e.g. `therock.sh`) and source it before building or running (or point `THEROCK_ENV=/path/to/therock.sh` when using `gfx906/server/serve.sh`):

```bash
#!/usr/bin/env bash
source /path/to/therock-venv/bin/activate
export ROCM_PATH="$(rocm-sdk path --root)"
export HIP_PATH="${ROCM_PATH}"
export HIP_PLATFORM=amd
export HIP_DEVICE_LIB_PATH="${ROCM_PATH}/amdgcn/bitcode"
export CMAKE_HIP_ARCHITECTURES=gfx906
export ROCBLAS_USE_HIPBLASLT=0
export CMAKE_PREFIX_PATH="${ROCM_PATH}:${CMAKE_PREFIX_PATH:-}"
export PATH="${ROCM_PATH}/bin:${ROCM_PATH}/llvm/bin:${PATH}"
export LD_LIBRARY_PATH="${ROCM_PATH}/lib:${ROCM_PATH}/lib64:${ROCM_PATH}/llvm/lib:${LD_LIBRARY_PATH:-}"
```

Verify the toolchain sees `gfx906` before compiling: `rocm-sdk version` (`10.3.0a20261110`) and `rocm-sdk targets | grep gfx906`.

## Build & documentation

_AI-drafted_

```bash
# Source your ROCm / TheRock environment first (see above)
# GGML_HIP_MAX_ILP=ON is enabled by default per file (skipping mmvq.cu)
cmake -S . -B build-gfx906 \
  -DGGML_HIP=ON -DGGML_HIP_GRAPHS=ON -DGGML_HIP_RCCL=OFF \
  -DGGML_HIP_NO_VMM=ON -DGGML_HIP_MMQ_MFMA=ON \
  -DLLAMA_OPENSSL=ON -DLLAMA_BUILD_GFX906_TESTS=ON \
  -DAMDGPU_TARGETS=gfx906 -DCMAKE_BUILD_TYPE=Release \
  -DHIP_COMPILER=clang -DCMAKE_PREFIX_PATH="$(rocm-sdk path --cmake)" \
  -DCMAKE_CXX_FLAGS="-O3 -Wno-unused-command-line-argument"
cmake --build build-gfx906 --target llama-cli llama-server llama-bench llama-batched-bench gfx906-test-tp gfx906-test-flashnext-moe -j 8
```

Additional fork docs:
- [gfx906/README.md](gfx906/README.md) - build, quickstart, server presets, and tooling index
- [gfx906/27B-JOURNEY.md](gfx906/27B-JOURNEY.md) - explainer: how Qwen3.8-27B got fast on gfx906 (hardware, theory, kernels)
- [docker/README.md](docker/README.md) - Docker setup and compose guide

## Credits & prior art

_AI-drafted_

`llama-of-vega.cpp` builds directly on upstream `llama.cpp` and borrows ideas, reference implementations, or benchmarks from the wider open-source inference community:

- **[ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp)** - upstream inference engine, HIP/CUDA backends, GDN/FlashAttention/speculative infrastructure, and PR `#32218` (DSpark).
- **[unslothai/llama.cpp](https://github.com/unslothai/llama.cpp)** - PR `#264` (device counting sort for MoE IDs), PR `#386` (Inkling 2 banded relative-bias attention interface), and dynamic GGUF quantizations.
- **[mixa3607/mx-llama.cpp](https://github.com/mixa3607/mx-llama.cpp)** & **[mixa3607/ML-gfx906](https://github.com/mixa3607/ML-gfx906)** - gfx906 tensor-parallelism, whole-token HIP graph replay, weight-repack lineage, and `-mllvm -amdgpu-sched-strategy=max-ilp` toolchain tuning.
- **[iacopPBK/llama.cpp-gfx906](https://github.com/iacopPBK/llama.cpp-gfx906)** - early `q8_repack` gfx906 kernel lineage.
- **[Niko1221/Strata](https://github.com/Niko1221/Strata)** - gfx906 IQ sign-handling word-op ideas (`S2`) and MoE roofline observations.
- **[thejacer/slop.cpp](https://github.com/thejacer/slop.cpp)** - Inkling 2 Mini gfx906 tensor parallelism, load-time weight folding, fused ops, and async input-upload ring ideas.
- **[alex4300/llama.cpp-gfx906-opt](https://github.com/alex4300/llama.cpp-gfx906-opt)** & **[milpster/gfx906-llama-cpp](https://github.com/milpster/gfx906-llama-cpp)** - gfx906 multi-column LDS-staged GEMV, GCN `DKQ=256` FlashAttention tuning, and Vega 20 MMQ/word-op ideas.

## Running & replicating the benchmarks

_AI-drafted_

**Run the server.** [gfx906/server/serve.sh](gfx906/server/serve.sh) starts a router `llama-server` with the tuned presets in [gfx906/server/models.ini](gfx906/server/models.ini) (`qwen435B`, `qwen27b`, `qwen27b-dflash`, `flashnext`, `flashnext-long`, `inkling`, `gemma4`, and more). Two optional gitignored files override it per machine: `gfx906/server/env.local.sh` (sourced first, e.g. your TheRock env) and `gfx906/server/models.local.ini` (copy of `models.ini` with local model paths).

```bash
BUILD=$PWD/build-gfx906 gfx906/server/serve.sh   # port 8080, loads requested preset on demand
curl http://127.0.0.1:8080/v1/chat/completions -d '{"model": "qwen27b", "messages": [{"role": "user", "content": "hi"}]}'
```

Pick a preset per request with `"model"`; only one model is loaded at a time. The context size in each preset is one unified KV pool shared by all slots (e.g. `qwen27b`: 262144 tokens across 4 slots).

**Replicate the benchmark.** With the server running, [gfx906/scripts/bench_serve.py](gfx906/scripts/bench_serve.py) sends N concurrent requests built from repo text and prints per-user and total generation t/s and draft acceptance:

```bash
python3 -I gfx906/scripts/bench_serve.py --url http://127.0.0.1:8080 --model qwen27b --users 1 --ctx-tokens 1500
python3 -I gfx906/scripts/bench_serve.py --url http://127.0.0.1:8080 --model qwen27b --users 4 --ctx-tokens 1500
python3 -I gfx906/scripts/bench_serve.py --url http://127.0.0.1:8080 --model qwen27b --users 1 --ctx-tokens 100000
python3 -I gfx906/scripts/bench_serve.py --url http://127.0.0.1:8080 --model qwen27b --users 4 --ctx-tokens 50000
```

Defaults are greedy with 384 generated tokens (`--temp 0.7` lowers MTP acceptance from ~0.68 to ~0.52). Start runs with both GPUs below 60 C; hot cards run 15-30% slower. Results are in the table above.

---

For full upstream documentation, build options, supported models, and license information, see **[README.llama.cpp.md](README.llama.cpp.md)** (and [LICENSE](LICENSE), MIT).
