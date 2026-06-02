#!/usr/bin/env bash
# Wrapper for running commands inside the TRT-LLM container.
#
# Usage:
#   ./docker/run.sh                    # interactive shell
#   ./docker/run.sh <cmd...>           # one-shot command
#   ./docker/run.sh -d <cmd...>        # detached one-shot
#
# Mounts:
#   ./workspace      -> /workspace          (models, checkpoints, engines)
#   ./bench          -> /bench              (host benchmark scripts)
#   ./configs        -> /configs
#   ./results        -> /results
#   ~/.cache/huggingface -> /root/.cache/huggingface  (re-use HF downloads)
set -euo pipefail

# 1.3.0rc16: first release with Gemma 4 (E4B) support. RC-quality; rollback
# target if unstable is 1.2.0 (which lacks Gemma 4). Override with TRTLLM_IMAGE.
IMAGE="${TRTLLM_IMAGE:-nvcr.io/nvidia/tensorrt-llm/release:1.3.0rc16}"
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

DETACH=""
if [[ "${1:-}" == "-d" ]]; then
  DETACH="-d"
  shift
fi

# Interactive only if no command and stdin is a TTY
TTY_FLAGS="-i"
if [[ $# -eq 0 ]] && [[ -t 0 ]]; then
  TTY_FLAGS="-it"
fi

docker run --rm $DETACH $TTY_FLAGS \
  --gpus all \
  --ipc=host \
  --ulimit memlock=-1 \
  --ulimit stack=67108864 \
  --shm-size=16g \
  -v "${PROJECT_DIR}/workspace:/workspace" \
  -v "${PROJECT_DIR}/bench:/bench" \
  -v "${PROJECT_DIR}/configs:/configs" \
  -v "${PROJECT_DIR}/results:/results" \
  -v "${HOME}/.cache/huggingface:/root/.cache/huggingface" \
  -e HF_HOME=/root/.cache/huggingface \
  -w /workspace \
  "$IMAGE" \
  "$@"
