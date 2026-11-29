#!/usr/bin/env bash
# Fast-path local image builder: packages an existing host CMake build directory
# (default: <repo>/build-current) into the slim TheRock gfx906 runtime image
# without recompiling llama-of-vega.cpp inside Docker.
#
# Usage: ./docker/build-local.sh [BUILD_DIR]
set -euo pipefail

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo_dir=$(cd "${here}/.." && pwd)
build_dir=${1:-${LLAMA_BUILD_DIR:-${repo_dir}/build-current}}
image_name=${IMAGE_NAME:-llama-of-vega:gfx906}
therock_version=${THEROCK_VERSION:-10.3.0a20261110}
therock_index=${THEROCK_INDEX_URL:-https://nightly.repo.amd.com/rocm/whl-next/}

if (( $# > 1 )); then
    printf 'Usage: %s [BUILD_DIR]\n' "$0" >&2
    exit 2
fi

build_dir=$(realpath "$build_dir")
cache_file="${build_dir}/CMakeCache.txt"
server_bin="${build_dir}/bin/llama-server"

if [[ ! -f "$cache_file" || ! -x "$server_bin" ]]; then
    printf 'Expected CMakeCache.txt and executable bin/llama-server under %s\n' "$build_dir" >&2
    exit 1
fi

require_cache() {
    local pattern=$1
    local msg=$2
    if ! grep -Eq "$pattern" "$cache_file"; then
        printf 'Build validation failed: %s\n' "$msg" >&2
        exit 1
    fi
}

require_cache '^GGML_HIP:BOOL=ON$' 'GGML_HIP must be ON'
require_cache '^(CMAKE_HIP_ARCHITECTURES|AMDGPU_TARGETS|GPU_TARGETS):[^=]*=.*gfx906' 'HIP target must include gfx906'

revision=unknown
if git -C "$repo_dir" rev-parse --is-inside-work-tree >/dev/null 2>&1; then
    revision=$(git -C "$repo_dir" describe --always --dirty)
fi

printf 'Image:          %s\n' "$image_name"
printf 'Build dir:      %s\n' "$build_dir"
printf 'Git revision:   %s\n' "$revision"
printf 'TheRock:        %s\n' "${therock_version:-latest nightly}"

docker buildx build \
    --load \
    --target runtime-local \
    --file "${here}/Dockerfile" \
    --tag "$image_name" \
    --build-context "llama_build=${build_dir}" \
    --build-arg "LLAMA_BUILD_REVISION=${revision}" \
    --build-arg "THEROCK_VERSION=${therock_version}" \
    --build-arg "THEROCK_INDEX_URL=${therock_index}" \
    "$repo_dir"

printf '\nImage verification:\n'
docker run --rm --entrypoint /opt/therock/bin/python "$image_name" \
    -c 'from importlib.metadata import version; print("TheRock", version("rocm"))'
docker run --rm --entrypoint /opt/llama/bin/llama-server "$image_name" --version
