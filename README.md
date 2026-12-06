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

## Current state & performance (2026-12-06)
_AI-drafted_

**Upstream base:** [`ggml-org/llama.cpp` `16daf82ee2`](https://github.com/ggml-org/llama.cpp/commit/16daf82ee2) | **Docs:** [Docker](docker/README.md) | [gfx906 Guide](gfx906/README.md) | [Server Presets](gfx906/server/models.ini) | [27B Journey](gfx906/27B-JOURNEY.md) | [Upstream README](README.llama.cpp.md)

What this fork achieves on **2x legacy gfx906 (MI60 + MI50, 64 GiB HBM2 total, no tensor cores)** - without cutting quality corners (**Q8_0 weights** where they fit, **unquantized F16 KV cache**, **no expert dropping**, **lossless speculative decoding**, and **host-staged tensor parallelism** with no P2P/RCCL, `-fa on`, `HIP_FORCE_DEV_KERNARG=1`):

- **Qwen4-35B-A3B Q8_0:** **~1,300+ t/s** prompt processing, **84.7 t/s** plain decode (**86.5** peak), and **92.5 t/s** pooled with DFlash2-3 (**115 t/s** code / **102 t/s** math).
- **Qwen3.8-27B Q8_0:** **704 t/s** prompt processing, **39.3 t/s** plain decode, **63.4 t/s** single-user DFlash2-5 (**47.8 t/s** at 60K context), and **~98 t/s aggregate** across 4 concurrent users with MTP2 (262K shared KV pool).
- **Qwen3.8 Flash Next UD-IQ3_XXS:** **673 t/s** prompt processing, **56.8 t/s** plain decode, and **55.2 t/s** at 60K context with DFlash2-3.
- **Inkling 2 Mini NVFP4 + Q8_0 (single MI60):** **1,081 t/s** prompt processing (`ub 2048`), **57.8 t/s** short-context / **46.6 t/s** at 68K context with repacked DSpark2.

`llama-of-vega.cpp` is an independent community fork of [llama.cpp](https://github.com/ggml-org/llama.cpp) focused on long-context (50-100K+ token), 1-4 slot agentic inference on AMD Vega 20 (`gfx906`, no MFMA matrix units). All kernel changes are validated against CPU references (`test-backend-ops`) and logit-level KL-divergence (`llama-perplexity --kl-divergence`).

### Full benchmark breakdown

Measured on **2x gfx906 (MI60 + MI50)**, TheRock ROCm (`10.3.0a20261110`), F16 KV cache, `-fa on`, `HIP_FORCE_DEV_KERNARG=1`:

| Model | Mode | PP2048 | TG128 (plain) | Speculative / serving notes |
| --- | --- | ---: | ---: | --- |
| **Qwen4-35B-A3B Q8_0** | 2 GPUs, `-sm tensor`, `ub 512` | **~1,288-1,349** | **84.7** (**86.5** peak) | 75.3 t/s @ 8K ctx; DFlash2-3 pooled **92.5 t/s** (115.1 code / 101.7 math) |
| **Qwen3.8-27B Q8_0** | 2 GPUs, `-sm tensor`, `ub 2048` | **704.0** | **39.3** | MTP2 ~56-61 t/s (4 users ~98 total); DFlash2-5 **63.4** short / **47.8** @ 60K |
| **Qwen3.8 Flash Next UD-IQ3_XXS** | 2 GPUs, `-sm tensor`, `ub 512` | **672.8** | **56.8** | DFlash2-3 **53.6** short / **55.2** @ 60K (Q8_0 draft on ROCm1) |
| **Inkling 2 Mini NVFP4 + Q8_0** | 1 GPU (MI60), `ub 512` (`ub 2048`) | **835.7** (1081) | **47.0** | DSpark2 (repacked) **57.8** short / **46.6** @ 68K (+36% vs plain) |

### Server presets ([gfx906/server/models.ini](gfx906/server/models.ini))

Generation t/s with F16 KV (greedy unless noted). Each preset's context size is one unified KV pool shared across slots; while one slot prefills a long prompt, other slots wait until it finishes.

| Preset | Model & mode | 1 user (short) | 1 user (long ctx) | Multi-user |
| --- | --- | ---: | ---: | --- |
| `qwen435B` | Qwen4-35B-A3B Q8_0, DFlash2-3, 65K / 1 slot | **~92.5** (up to 115 code) | 75.3 @ 8K (plain) | 1 slot |
| `qwen27b` | Qwen3.8-27B Q8_0, MTP2, 262K / 4 slots | **56-61** | **37.6** @ 100K | 2 users ~39 ea; 4 users ~23 ea (**~98 total**) |
| `qwen27b-dflash` | Qwen3.8-27B Q8_0, DFlash2-5, 131K / 1 slot | **63.4** | **47.8** @ 60K | 1 slot |
| `flashnext` | Flash Next UD-IQ3_XXS, DFlash2-3, 90K / 1 slot | **53.6** | **55.2** @ 60K | 1 slot |
| `flashnext-long` | Flash Next UD-IQ3_XXS, plain, 131K / 4 slots | ~48 | ~29 @ 120K | 4 users ~41 total |
| `inkling` | Inkling 2 Mini NVFP4+Q8_0, DSpark2, 262K / 4 slots (ROCm0) | **57.8** (47.4 @ T=1.0) | **46.6** @ 68K | 4 slots on 1 GPU |
| `gemma4` / `gemma4-mtp` | Gemma 4 31B-it Q8_0, plain or MTP2 | ~33 (plain) | - | up to 3 slots (`gemma4-mtp`) |

Additional presets (`qwen27b-xhigh`, `qwen27b-no-reasoning`, `gpt-oss-120b`) are also defined in [gfx906/server/models.ini](gfx906/server/models.ini).

## Quick start
_AI-drafted_

### Option A: Docker

See **[docker/README.md](docker/README.md)** for the containerized build and `docker compose` setup.

### Option B: Build from source (TheRock ROCm)

Standard distro ROCm packages have dropped or degraded legacy `gfx906` support. This fork is built against AMD's **TheRock** nightly Python SDK wheels (`rocm 10.3.0a20261110`, AMD Clang 24.0.0) in a standalone Python venv on Linux (no system-wide ROCm install required).

<details>
<summary>TheRock ROCm venv & environment setup (therock.sh)</summary>

```bash
# Python >= 3.13 venv with gfx906 device libraries
# (omit ==10.3.0a20261110 to track the latest nightly)
python3 -m venv therock-venv
source therock-venv/bin/activate
pip install --pre --index-url https://nightly.repo.amd.com/rocm/whl-next/ \
  "rocm[devel,device-gfx906,libraries]==10.3.0a20261110" \
  rocm-sdk-core==10.3.0a20261110 \
  rocm-sdk-devel==10.3.0a20261110 \
  rocm-sdk-libraries==10.3.0a20261110 \
  rocm-sdk-device-gfx906==10.3.0a20261110
```

Save an environment helper (e.g. `therock.sh`) and source it before building or running (or set `THEROCK_ENV=/path/to/therock.sh` for `serve.sh`):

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

Verify before compiling: `rocm-sdk version` and `rocm-sdk targets | grep gfx906`.

</details>

```bash
# Source your ROCm / TheRock environment first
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

### Run the server & replicate benchmarks

[gfx906/server/serve.sh](gfx906/server/serve.sh) launches router `llama-server` with `HIP_FORCE_DEV_KERNARG=1` and the presets in [gfx906/server/models.ini](gfx906/server/models.ini). Two optional gitignored files override it per machine: `gfx906/server/env.local.sh` (sourced first) and `gfx906/server/models.local.ini` (custom/local model paths).

```bash
BUILD=$PWD/build-gfx906 gfx906/server/serve.sh   # port 8080, loads requested preset on demand
curl http://127.0.0.1:8080/v1/chat/completions -d '{"model": "qwen27b", "messages": [{"role": "user", "content": "hi"}]}'
```

With the server running, [gfx906/scripts/bench_serve.py](gfx906/scripts/bench_serve.py) benchmarks N concurrent requests at a chosen context length (start with both GPUs below 60 C; hot cards throttle 15-30%):

```bash
python3 -I gfx906/scripts/bench_serve.py --url http://127.0.0.1:8080 --model qwen27b --users 1 --ctx-tokens 1500
python3 -I gfx906/scripts/bench_serve.py --url http://127.0.0.1:8080 --model qwen27b --users 4 --ctx-tokens 1500
python3 -I gfx906/scripts/bench_serve.py --url http://127.0.0.1:8080 --model qwen27b --users 1 --ctx-tokens 100000
```

## Key additions over upstream `16daf82ee2`
_AI-drafted_

- **gfx906 repacked weight path (`ggml/src/ggml-cuda/q8_repack/`)**: 10 weight formats (`Q8_0`, `MXFP4`, `IQ4_NL`, `IQ4_XS`, `NVFP4`, `Q5_0`, `Q5_1`, `Q4_K`, `Q5_K`, `Q6_K`) tuned for GCN `v_dot4` without MFMA, narrow multi-column decode/verify mat-vec (including 9-16 token split passes), and fused gate+up+SwiGLU.
- **Host-staged duplex & slab-overlapped AllReduce (`ggml/src/ggml-cuda/allreduce.cu`)**: Default HIP tensor-parallel path for PCIe boards without P2P/RCCL (`-DGGML_HIP_RCCL=OFF`), whole-token HIP graph replay (with startup graph-churn protection), and exact TP shard-local greedy argmax (`LLAMA_TP_SHARD_LOGITS`).
- **FlashAttention & sparse QSA on gfx906**: Direct F16 sparse QSA indices with LDS-sorted pool IDs (zero dense mask VRAM at 32-64K), unified-KV `kv_rows` tile FA, non-power-of-2 GQA head-group padding, and HIP `(128, 4)` occupancy launch bounds on `flash_attn_ext_vec`.
- **Fused GCN kernels & MoE/GDN speedups**: Fused GDN conv+qk-norm, gates, gated-norm, and MoE shared-expert glue (`GGML_CUDA_GDN_FUSE`), optimized `dsv4-hc` hyper-connections (`GGML_CUDA_DSV4_HC_OPT`), small-M tiled split-K F32 GEMM, word-op IQ sign handling, one-wave `topk_moe_wave_cuda`, grouped MoE verify (`flashnext-moe.cuh`), two-launch wide reductions, Inkling 2 fused ops, and per-file `GGML_HIP_MAX_ILP=ON` scheduling.
- **Speculative decoding & serving**: Multi-slot recurrent state rollback (`snapshot_ring`), single-GPU DFlash2/MTP sidecar support, Qwen4 DFlash2 feature taps, repacked Inkling 2 DSpark (`LLAMA_DSPARK_REPACK=1` default), and `/models` status telemetry (`active_requests`, `idle_ms`).

**Notes:** Tested primarily on **gfx906 (MI50 / MI60)** with TheRock ROCm (`-DGGML_HIP_RCCL=OFF`); non-gfx906 targets are not regularly benchmarked here. On systems with an MI50 on chipset PCIe lanes, set `HIP_FORCE_DEV_KERNARG=1` (exported automatically by `serve.sh`) to avoid host-RAM kernarg fetch overhead on graph replay.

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

---

For full upstream documentation, build options, supported models, and license information, see **[README.llama.cpp.md](README.llama.cpp.md)** (and [LICENSE](LICENSE), MIT).
