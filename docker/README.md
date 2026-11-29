# Docker for `llama-of-vega.cpp` (AMD gfx906 / MI50 / MI60)

Run `llama-of-vega.cpp` on AMD **gfx906** GPUs (MI50, MI60, Radeon VII) inside Docker with **no host ROCm installation required** -- only the standard Linux `amdgpu` kernel driver (`/dev/kfd` and `/dev/dri`).

Two workflows are supported from the same multi-stage [`Dockerfile`](Dockerfile):

1. **Build from source (recommended for most users):** compiles `llama-of-vega.cpp` inside Docker using AMD's TheRock ROCm SDK, then copies only the compiled binaries and slim runtime libraries into the final image.
2. **Fast local-build packaging (for developers / Dockge operators):** repackages an already-compiled host build (such as `build-current`) into the slim runtime image in seconds via [`build-local.sh`](build-local.sh).

---

## Prerequisites (Host)

- Linux with the in-tree `amdgpu` kernel driver exposing `/dev/kfd` and `/dev/dri`.
- Docker Engine with BuildKit (`docker buildx` / Compose v2).
- Check your host's `video` and `render` group IDs:
  ```bash
  getent group video render
  ```

---

## Quick Start (Build from Source, Zero Host ROCm)

```bash
cp docker/.env.example docker/.env
# Edit docker/.env if your UID/GID or video/render GIDs differ from 1000 / 44 / 992

docker compose -f docker/compose.yml up -d --build
```

By default, the container runs `llama-server` in **router mode** on `http://localhost:8080`, using [`gfx906/server/models.ini`](../gfx906/server/models.ini) (or `models.local.ini` if present).

Verify GPU detection and health:
```bash
docker exec llama-of-vega llama-server --list-devices
curl -fsS http://127.0.0.1:8080/health
```

### Single-GPU or Single-Model Mode

The presets in `gfx906/server/models.ini` assume 2x32 GiB gfx906 (`-sm tensor`) except `[inkling]` (1x32 GiB ROCm0). For a **single-GPU** card or quick one-off model test, pass explicit `llama-server` arguments directly:

```bash
docker run --rm -it \
  --device /dev/kfd --device /dev/dri \
  --group-add 44 --group-add 992 \
  --ulimit memlock=-1:-1 \
  -p 8080:8080 \
  -v "${HOME}/.cache/huggingface:/home/llama/.cache/huggingface" \
  llama-of-vega:gfx906 \
  -hf unsloth/Qwen3.8-27B-GGUF:Q4_K_M \
  -ngl 999 -fa on -c 32768 --host 0.0.0.0 --port 8080
```

### Running `llama-bench` or Tests Inside the Container

All built binaries (`llama-server`, `llama-cli`, `llama-completion`, `llama-bench`, `llama-batched-bench`, `llama-perplexity`, `gfx906-test-tp`, `gfx906-test-flashnext-moe`) are on `PATH` inside `/opt/llama/bin`:

```bash
# Verify 2-GPU host-staged AllReduce / TP
docker compose -f docker/compose.yml run --rm --entrypoint gfx906-test-tp llama-of-vega --n 1 --check

# Run llama-bench
docker compose -f docker/compose.yml run --rm --entrypoint llama-bench llama-of-vega \
  -hf unsloth/Qwen3.8-27B-GGUF:Q8_0 --offline \
  -ngl 999 -dev ROCm0/ROCm1 -sm tensor -ts 1/1 -fa on -b 2048 -ub 512 -p 2048 -n 128 -r 1
```

---

## Operator / Local-Build Workflow (Dockge & Fast Iteration)

If you already compile locally with TheRock (e.g. `build-current`), repackage your host binaries without recompiling inside Docker:

```bash
# 1. Repackage build-current into llama-of-vega:gfx906 (~10s once TheRock base is cached)
./docker/build-local.sh ./build-current

# 2. Optional: create gitignored local override (offline mode, :ro HF cache, local /models)
cp docker/compose.local.yml.example docker/compose.local.yml
# Edit docker/compose.local.yml paths as needed (note: paths inside models.local.ini
# must match container mount points, e.g. /models/...)

# 3. Start or redeploy
docker compose -f docker/compose.yml -f docker/compose.local.yml up -d
```

**Notes for Dockge / production stacks:**
- `compose.yml` mounts the preset **directory** (`/etc/llama:ro`), not a single file, so editing `models.local.ini` with atomic-save editors will not break the bind mount inode.
- Keep `pull_policy: never` in `compose.local.yml` (or your Dockge stack) so redeploys use your locally built image.
- To update TheRock, override `THEROCK_VERSION` in `docker/.env` (or pass `THEROCK_VERSION=` empty to track latest nightly).

---

## Key Design Notes

- **Pinned TheRock runtime:** Defaults to tested `10.3.0a20261110` from `https://nightly.repo.amd.com/rocm/whl-next/` (runtime-only wheels in the final stage; Clang/devel stays in the builder stage).
- **No legacy env knobs:** Default host-staged HIP AllReduce (`GGML_HIP_RCCL=OFF`) runs out of the box without `GGML_CUDA_TP_OVERLAP` or `GGML_ENABLE_CUSTOM_AR`.
- **Pinned host memory (`ulimits.memlock: -1`):** Prevents `hipHostMalloc` failures or pageable fallbacks on host-staged AllReduce and async weight repack uploads.
