#!/usr/bin/env bash
set -euo pipefail

# Never leak removed/deprecated legacy knobs into the runtime.
unset GGML_CUDA_TP_OVERLAP GGML_CUDA_TP_OVERLAP_BF16 GGML_CUDA_PEER_AR

# If explicit arguments are passed (e.g. single-model `-hf ...` or `-m ...`),
# invoke llama-server directly with host/port defaults unless overridden.
if [ "$#" -gt 0 ]; then
    exec /opt/llama/bin/llama-server "$@"
fi

# Default: router mode mirroring gfx906/server/serve.sh.
# Pick models.local.ini if present in the mounted preset directory, else models.ini.
if [ -n "${LLAMA_MODELS_PRESET:-}" ]; then
    preset="${LLAMA_MODELS_PRESET}"
elif [ -f /etc/llama/models.local.ini ]; then
    preset=/etc/llama/models.local.ini
else
    preset=/etc/llama/models.ini
fi

args=(
    --models-preset "${preset}"
    --models-max "${LLAMA_MODELS_MAX:-1}"
    --host "${LLAMA_HOST:-0.0.0.0}"
    --port "${LLAMA_PORT:-8080}"
)

if [ "${LLAMA_OFFLINE:-0}" = "1" ]; then
    args+=(--offline)
fi

if [ -n "${LLAMA_EXTRA_ARGS:-}" ]; then
    # shellcheck disable=SC2206
    extra=( ${LLAMA_EXTRA_ARGS} )
    args+=("${extra[@]}")
fi

exec /opt/llama/bin/llama-server "${args[@]}"
