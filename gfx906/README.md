# gfx906/ - llama-of-vega.cpp Guide

`llama-of-vega.cpp` (`main` branch, upstream base `927f2a29a`) tuned for two 32 GiB AMD gfx906 GPUs (**ROCm0 = MI60**, **ROCm1 = MI50**). Primary targets: Qwen4-35B-A3B, Qwen3.8-27B Q8_0, Qwen3.8 Flash Next, Muse Glimmer 1.5, Mistral 5 Nano, and Gemma 4 at long context and 1-4 parallel slots.

## Code layout

The folder says where the code was tuned and tested, the guard in the code says where it can run.

| Path | Contents |
| --- | --- |
| `ggml/src/ggml-cuda/gfx906/repack/` | repacked weights and their kernels (gfx906 only) |
| `ggml/src/ggml-cuda/gfx906/{attention,gdn,moe,gemm,ops}/` | attention tile kernel, delta-net, MoE routing, F32 GEMM, fusion and small ops |
| `ggml/src/ggml-cuda/gfx906/inkling/` | Inkling 2 fused ops, dispatch in `inkling.cuh`; `-DGGML_GFX906_INKLING=OFF` leaves them out |
| `ggml/src/ggml-cuda/tp/` | tensor-parallel parts of the CUDA backend, not specific to gfx906 |
| `ggml/src/fork/`, `src/fork/`, `common/fork/` | host code of the fork: meta backend, allocator, accum ring, draft replay, Inkling op builders |

- A file `x.inc` or `x.cuh` that starts with "part of y, included there" is compiled as part of y. The include line is the only thing left in the upstream file.
- `fattn-tile.cuh`, `gated_delta_net.cu` and `top-k.cu` hold the unchanged upstream text for CUDA and include our copy for HIP. Upstream changes to them merge without a conflict but have no effect on HIP. Run `gfx906/scripts/check_copies.sh <upstream-commit> -p` after each merge and port what is useful.
- Put new fork code in these folders and keep only the call in the upstream file.

## Build

Use a TheRock ROCm environment with `GGML_HIP_MAX_ILP=ON` (default; applies `max-ilp` per file except `mmvq.cu`, where it slows unrepacked Inkling - do not pass it globally in `CMAKE_HIP_FLAGS`). Never rename a build directory (`RUNPATH` is absolute); point `build-current` / `build-previous` symlinks instead.

```bash
# Optional: source your ROCm / TheRock environment if not on PATH
# source "${THEROCK_ENV:-/path/to/therock.sh}"
cmake -S . -B build-gfx906 \
  -DGGML_HIP=ON -DGGML_HIP_GRAPHS=ON -DGGML_HIP_RCCL=OFF \
  -DGGML_HIP_NO_VMM=ON -DGGML_HIP_MMQ_MFMA=ON \
  -DLLAMA_OPENSSL=ON -DLLAMA_BUILD_GFX906_TESTS=ON \
  -DAMDGPU_TARGETS=gfx906 -DCMAKE_BUILD_TYPE=Release \
  -DHIP_COMPILER=clang -DCMAKE_PREFIX_PATH="$(rocm-sdk path --cmake)" \
  -DCMAKE_CXX_FLAGS="-O3 -Wno-unused-command-line-argument"
cmake --build build-gfx906 --target llama-cli llama-completion llama-server llama-bench llama-batched-bench gfx906-test-tp gfx906-test-flashnext-moe -j 8
```

## Quick run & server

Use `-hf` and `-hfd` (or `hf-repo` and `hf-repo-draft` in server presets) with the default Hugging Face cache. Keep HIP graphs on, RCCL off on boards without direct P2P (default host-staged AllReduce runs with no env switch), and set `HIP_FORCE_DEV_KERNARG=1` (exported automatically by `serve.sh`) to avoid chipset-PCIe host kernarg fetch overhead on MI50.

```bash
# Single-request CLI (Qwen3.8-27B Q8_0, 50/50 TP; add --spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-backend-sampling for MTP2)
HIP_FORCE_DEV_KERNARG=1 ./build-current/bin/llama-cli \
  -hf unsloth/Qwen3.8-27B-GGUF:Q8_0 --offline \
  -ngl 999 -dev ROCm0,ROCm1 -sm tensor -ts 1,1 -fa on \
  -b 2048 -ub 2048 -c 32768 -t 20 -tb 20 --temp 0 --top-k 1 -s 42

# Router server (serves presets from gfx906/server/models.local.ini if present, else models.ini)
gfx906/server/serve.sh
```

## Benchmarks & presets

Detailed server-preset measurements on **2x gfx906 (MI60 + MI50)**, F16 KV cache, `-fa on`, `HIP_FORCE_DEV_KERNARG=1` (greedy unless noted). Context size in [server/models.ini](server/models.ini) is one unified KV pool shared across slots; while one slot prefills a long prompt, other slots wait until it finishes.

| Preset (`models.ini`) | Model & mode | 1 user (short) | 1 user (long ctx) | Multi-user |
| --- | --- | ---: | ---: | --- |
| `qwen435B` | Qwen4-35B-A3B Q8_0, DFlash2-3, 65K / 1 slot | **92.5** (115 code / 102 math) | 75.3 @ 8K (plain) | 1 slot |
| `qwen27b` | Qwen3.8-27B Q8_0, MTP2, 262K / 4 slots | **56-61** | **37.6** @ 100K | 2 users ~39 ea; 4 users ~23 ea (**~98 total**) |
| `qwen27b-dflash` | Qwen3.8-27B Q8_0, DFlash2-5, 131K / 1 slot | **63.4** | **47.8** @ 60K | 1 slot |
| `flashnext` | Flash Next UD-IQ3_XXS, DFlash2-3, 90K / 1 slot | **53.6** | **55.2** @ 60K | 1 slot |
| `flashnext-long` | Flash Next UD-IQ3_XXS, plain, 131K / 4 slots | ~48 | ~29 @ 120K | 4 users ~41 total |
| `inkling` | Inkling 2 Mini NVFP4+Q8_0, DSpark2, 262K / 4 slots (ROCm0) | **57.8** (47.4 @ T=1.0) | **46.6** @ 68K | 4 slots on 1 GPU |
| `muse` | Muse Glimmer 1.5 30B Q8_0, plain, 262K / 4 slots | 39.7 (TG128, llama-bench) | - | not measured |
| `mistral-nano` | Mistral 5 Nano 95B-A7B Q2_K, plain, 131K / 1 slot, `-sm layer` | 62.4 (TG128, llama-bench) | - | 1 slot |
| `gemma4` / `gemma4-mtp` | Gemma 4 31B-it Q8_0, plain or MTP2 | ~33 (plain) | - | up to 3 slots in 235K pool |

Additional presets in [server/models.ini](server/models.ini): `qwen27b-xhigh`, `qwen27b-no-reasoning`, `gpt-oss-120b`.

## Directory map

| Path | Purpose |
| --- | --- |
| [27B-JOURNEY.md](27B-JOURNEY.md) | Technical explainer: how Qwen3.8-27B Q8_0 got from upstream to current speed on gfx906 |
| [server/serve.sh](server/serve.sh) | Router `llama-server` launcher (uses `build-current`, `models.ini`, and `HIP_FORCE_DEV_KERNARG=1`) |
| [server/models.ini](server/models.ini) | Validated router presets (`qwen27b`, `qwen435B`, `qwen27b-dflash`, `flashnext`, `flashnext-long`, `gemma4`, `inkling`, `muse`, `mistral-nano`, and more) |
| [scripts/bench_serve.py](scripts/bench_serve.py) | N concurrent requests at a chosen context against a running `llama-server`: per-user and total generation t/s, draft acceptance |
| [scripts/bench_multiuser.sh](scripts/bench_multiuser.sh) | Cool-start `<60 C` 4x16K unified-KV + 4-way TG comparison for 27B and Flash Next |
| [scripts/spec_accept.sh](scripts/spec_accept.sh) / [scripts/spec_accept.py](scripts/spec_accept.py) | 5-prompt `llama-server` speculative A/B reporting acceptance and ms/verify step |
| [scripts/kernel_budget.py](scripts/kernel_budget.py) | Anchor-segmented `rocprofv3` SQLite analyzer for steady kernel counts and occupancy |
| [bench/](bench/) | Standalone gfx906 microbenchmarks (occupancy, HBM2 streaming, host-staged DMA exchange, launch floor) |
| [test-gfx906-tp.cpp](test-gfx906-tp.cpp) | Focused AllReduce / TP smoke test (`gfx906-test-tp --n 1 --check` and `--n 2048 --check`) |
| [test-flashnext-moe.cpp](test-flashnext-moe.cpp) | Focused grouped-MoE CPU-reference test (`gfx906-test-flashnext-moe`) |
