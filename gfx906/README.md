# gfx906/ - llama-of-vega.cpp Guide

`llama-of-vega.cpp` (`main` branch, upstream base `16daf82ee2`) tuned for two 32 GiB AMD gfx906 GPUs (**ROCm0 = MI60**, **ROCm1 = MI50**). Primary targets: Qwen4-35B-A3B, Qwen3.8-27B Q8_0, Qwen3.8 Flash Next, Inkling 2 Mini, and Gemma 4 at long context and 1-4 parallel slots.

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

## Directory map

| Path | Purpose |
| --- | --- |
| [27B-JOURNEY.md](27B-JOURNEY.md) | Technical explainer: how Qwen3.8-27B Q8_0 got from upstream to current speed on gfx906 |
| [server/serve.sh](server/serve.sh) | Router `llama-server` launcher (uses `build-current`, `models.ini`, and `HIP_FORCE_DEV_KERNARG=1`) |
| [server/models.ini](server/models.ini) | Validated router presets (`qwen27b`, `qwen435B`, `qwen27b-dflash`, `flashnext`, `flashnext-long`, `gemma4`, `inkling`, and more) |
| [scripts/bench_serve.py](scripts/bench_serve.py) | N concurrent requests at a chosen context against a running `llama-server`: per-user and total generation t/s, draft acceptance |
| [scripts/bench_multiuser.sh](scripts/bench_multiuser.sh) | Cool-start `<60 C` 4x16K unified-KV + 4-way TG comparison for 27B and Flash Next |
| [scripts/spec_accept.sh](scripts/spec_accept.sh) / [scripts/spec_accept.py](scripts/spec_accept.py) | 5-prompt `llama-server` speculative A/B reporting acceptance and ms/verify step |
| [scripts/kernel_budget.py](scripts/kernel_budget.py) | Anchor-segmented `rocprofv3` SQLite analyzer for steady kernel counts and occupancy |
| [bench/](bench/) | Standalone gfx906 microbenchmarks (occupancy, HBM2 streaming, host-staged DMA exchange, launch floor) |
| [test-gfx906-tp.cpp](test-gfx906-tp.cpp) | Focused AllReduce / TP smoke test (`gfx906-test-tp --n 1 --check` and `--n 2048 --check`) |
| [test-flashnext-moe.cpp](test-flashnext-moe.cpp) | Focused grouped-MoE CPU-reference test (`gfx906-test-flashnext-moe`) |
