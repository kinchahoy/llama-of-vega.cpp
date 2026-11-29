# syntax=docker/dockerfile:1.7

# Multi-stage gfx906 (MI50 / MI60 / Radeon VII) container for llama-of-vega.cpp.
#
# Targets:
#   runtime       (default) - compiles llama-of-vega.cpp from source with TheRock ROCm
#   runtime-local           - fast repackage of an existing host build via named context `llama_build`

FROM ghcr.io/astral-sh/uv:latest AS uv

# ---------------------------------------------------------------------------
# Stage 1: Slim runtime base (Ubuntu 26.04 LTS + TheRock gfx906 runtime libs)
# ---------------------------------------------------------------------------
FROM ubuntu:26.04 AS base

ARG THEROCK_INDEX_URL=https://nightly.repo.amd.com/rocm/whl-next/
ARG THEROCK_VERSION=10.3.0a20261110
ARG THEROCK_REFRESH=pinned
ARG LLAMA_BUILD_REVISION=unknown

LABEL org.opencontainers.image.title="llama-of-vega.cpp (gfx906)" \
      org.opencontainers.image.description="gfx906-tuned llama.cpp with TheRock ROCm runtime for AMD MI50/MI60" \
      org.opencontainers.image.source="https://github.com/kinchahoy/llama-of-vega.cpp" \
      org.opencontainers.image.revision="${LLAMA_BUILD_REVISION}"

COPY --from=uv /uv /usr/local/bin/uv

RUN rm -f /etc/apt/apt.conf.d/docker-clean && \
    echo 'Binary::apt::APT::Keep-Downloaded-Packages "true";' > /etc/apt/apt.conf.d/keep-cache

RUN --mount=type=cache,target=/var/cache/apt,sharing=locked \
    --mount=type=cache,target=/var/lib/apt,sharing=locked \
    mkdir -p /var/cache/apt/archives/partial && \
    apt-get update && \
    apt-get install -y --no-install-recommends \
      ca-certificates \
      curl \
      libomp5 \
      libssl3t64 \
      python3 \
      python3-venv \
      tini && \
    rm -rf /var/lib/apt/lists/*

# Install TheRock runtime libraries only (no Clang/LLVM compiler toolchain in runtime).
RUN --mount=type=cache,target=/root/.cache/uv \
    uv venv --python /usr/bin/python3 /opt/therock && \
    echo "TheRock refresh=${THEROCK_REFRESH} version=${THEROCK_VERSION:-latest}" && \
    if [ -n "${THEROCK_VERSION}" ]; then \
      uv pip install \
        --python /opt/therock/bin/python \
        --index-url "${THEROCK_INDEX_URL}" \
        --prerelease allow \
        --link-mode copy \
        "rocm[libraries,device-gfx906]==${THEROCK_VERSION}" \
        "rocm-sdk-core==${THEROCK_VERSION}" \
        "rocm-sdk-libraries==${THEROCK_VERSION}" \
        "rocm-sdk-device-gfx906==${THEROCK_VERSION}"; \
    else \
      uv pip install \
        --python /opt/therock/bin/python \
        --index-url "${THEROCK_INDEX_URL}" \
        --prerelease allow \
        --link-mode copy \
        --upgrade \
        "rocm[libraries,device-gfx906]"; \
    fi && \
    site_packages="$(/opt/therock/bin/python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')" && \
    ln -s "${site_packages}/_rocm_sdk_core" /opt/rocm-core && \
    ln -s "${site_packages}/_rocm_sdk_libraries" /opt/rocm-libraries && \
    /opt/therock/bin/python -c 'from importlib.metadata import version; print(version("rocm"))' > /opt/therock/VERSION

RUN printf '%s\n' \
      /opt/llama/bin \
      /opt/rocm-libraries/lib \
      /opt/rocm-core/lib \
      /opt/rocm-core/lib/llvm/lib \
      /opt/rocm-core/lib/rocm_sysdeps/lib \
      > /etc/ld.so.conf.d/llama-gfx906.conf && \
    ldconfig

RUN if getent passwd 1000 >/dev/null; then userdel --remove "$(getent passwd 1000 | cut -d: -f1)"; fi && \
    if ! getent group video >/dev/null; then groupadd --gid 44 video; fi && \
    if ! getent group render >/dev/null; then groupadd --gid 992 render; fi && \
    if getent group 1000 >/dev/null; then \
      groupmod --new-name llama "$(getent group 1000 | cut -d: -f1)"; \
    else \
      groupadd --gid 1000 llama; \
    fi && \
    useradd --uid 1000 --gid 1000 --groups video,render --create-home --shell /bin/bash llama && \
    install -d -o llama -g llama \
      /home/llama/.cache/huggingface \
      /home/llama/.cache/llama.cpp \
      /etc/llama

COPY docker/entrypoint.sh /usr/local/bin/entrypoint.sh
RUN chmod 0755 /usr/local/bin/entrypoint.sh

ENV HOME=/home/llama \
    PATH=/opt/llama/bin:/opt/rocm-core/bin:/opt/therock/bin:$PATH \
    LD_LIBRARY_PATH=/opt/llama/bin:/opt/rocm-libraries/lib:/opt/rocm-core/lib:/opt/rocm-core/lib/llvm/lib:/opt/rocm-core/lib/rocm_sysdeps/lib \
    ROCM_PATH=/opt/rocm-core \
    HIP_PATH=/opt/rocm-core \
    HIP_DEVICE_LIB_PATH=/opt/rocm-core/lib/llvm/amdgcn/bitcode \
    ROCBLAS_USE_HIPBLASLT=0 \
    HF_HOME=/home/llama/.cache/huggingface \
    LLAMA_PORT=8080

# ---------------------------------------------------------------------------
# Stage 2: Source builder (adds TheRock devel toolchain + CMake/Ninja)
# ---------------------------------------------------------------------------
FROM base AS builder

ARG THEROCK_INDEX_URL=https://nightly.repo.amd.com/rocm/whl-next/
ARG THEROCK_VERSION=10.3.0a20261110
ARG BUILD_JOBS=8
ARG GGML_HIP_RCCL=OFF

RUN --mount=type=cache,target=/var/cache/apt,sharing=locked \
    --mount=type=cache,target=/var/lib/apt,sharing=locked \
    mkdir -p /var/cache/apt/archives/partial && \
    apt-get update && \
    apt-get install -y --no-install-recommends \
      cmake \
      git \
      libcurl4-openssl-dev \
      libssl-dev \
      ninja-build \
      pkg-config && \
    rm -rf /var/lib/apt/lists/*

RUN --mount=type=cache,target=/root/.cache/uv \
    if [ -n "${THEROCK_VERSION}" ]; then \
      uv pip install \
        --python /opt/therock/bin/python \
        --index-url "${THEROCK_INDEX_URL}" \
        --prerelease allow \
        --link-mode copy \
        "rocm[devel]==${THEROCK_VERSION}" \
        "rocm-sdk-devel==${THEROCK_VERSION}"; \
    else \
      uv pip install \
        --python /opt/therock/bin/python \
        --index-url "${THEROCK_INDEX_URL}" \
        --prerelease allow \
        --link-mode copy \
        --upgrade \
        "rocm[devel]"; \
    fi

WORKDIR /src
COPY . /src

RUN rocm_root="$(/opt/therock/bin/rocm-sdk path --root)" && \
    rocm_cmake="$(/opt/therock/bin/rocm-sdk path --cmake)" && \
    export ROCM_PATH="${rocm_root}" \
           HIP_PATH="${rocm_root}" \
           HIP_PLATFORM=amd \
           HIP_DEVICE_LIB_PATH="${rocm_root}/amdgcn/bitcode" \
           PATH="${rocm_root}/bin:${rocm_root}/llvm/bin:${PATH}" \
           LD_LIBRARY_PATH="${rocm_root}/lib:${rocm_root}/lib64:${rocm_root}/llvm/lib:${LD_LIBRARY_PATH}" && \
    cmake -S /src -B /tmp/build -G Ninja \
      -DGGML_HIP=ON \
      -DGGML_HIP_GRAPHS=ON \
      -DGGML_HIP_RCCL="${GGML_HIP_RCCL}" \
      -DGGML_HIP_NO_VMM=ON \
      -DGGML_HIP_MMQ_MFMA=ON \
      -DLLAMA_OPENSSL=ON \
      -DLLAMA_BUILD_GFX906_TESTS=ON \
      -DAMDGPU_TARGETS=gfx906 \
      -DCMAKE_BUILD_TYPE=Release \
      -DHIP_COMPILER=clang \
      -DCMAKE_PREFIX_PATH="${rocm_cmake}" \
      -DCMAKE_BUILD_RPATH='$ORIGIN' \
      -DCMAKE_CXX_FLAGS="-O3 -Wno-unused-command-line-argument" && \
    cmake --build /tmp/build --target \
      llama-server \
      llama-cli \
      llama-completion \
      llama-bench \
      llama-batched-bench \
      llama-perplexity \
      gfx906-test-tp \
      gfx906-test-flashnext-moe \
      -j "${BUILD_JOBS}" && \
    mkdir -p /opt/llama/bin && \
    cp -a /tmp/build/bin/* /opt/llama/bin/ && \
    rm -rf /tmp/build

# ---------------------------------------------------------------------------
# Stage 3a: Default slim runtime (from-source build)
# ---------------------------------------------------------------------------
FROM base AS runtime

COPY --from=builder /opt/llama/bin/ /opt/llama/bin/

RUN ldconfig && \
    test -x /opt/llama/bin/llama-server && \
    ldd /opt/llama/bin/llama-server > /tmp/llama-server.ldd && \
    ! grep -q 'not found' /tmp/llama-server.ldd && \
    /opt/llama/bin/llama-server --version && \
    rm /tmp/llama-server.ldd

USER llama
WORKDIR /home/llama
EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=5 \
  CMD curl -fsS "http://127.0.0.1:${LLAMA_PORT:-8080}/health" || exit 1

ENTRYPOINT ["/usr/bin/tini", "--", "/usr/local/bin/entrypoint.sh"]

# ---------------------------------------------------------------------------
# Stage 3b: Fast local-build runtime (copies host build via --build-context llama_build=...)
# ---------------------------------------------------------------------------
FROM base AS runtime-local

COPY --from=llama_build /bin/ /opt/llama/bin/

RUN ldconfig && \
    test -x /opt/llama/bin/llama-server && \
    ldd /opt/llama/bin/llama-server > /tmp/llama-server.ldd && \
    ! grep -q 'not found' /tmp/llama-server.ldd && \
    /opt/llama/bin/llama-server --version && \
    rm /tmp/llama-server.ldd

USER llama
WORKDIR /home/llama
EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=5 \
  CMD curl -fsS "http://127.0.0.1:${LLAMA_PORT:-8080}/health" || exit 1

ENTRYPOINT ["/usr/bin/tini", "--", "/usr/local/bin/entrypoint.sh"]
