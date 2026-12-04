#!/bin/bash
# activate_rocm.sh — Source this in each new shell to configure the ROCm environment.
# Usage: source scripts/activate_rocm.sh
#
# The ROCm environment is installed from scripts/deployment/rocm/pyproject.toml.
# A plain `uv run` in the repo root would sync the repo-root lock (CUDA torch,
# flash-attn and TensorRT wheels) over it, so tell uv to use the environment as
# installed. Docker users don't need this — docker/Dockerfile.rocm sets it.
export UV_NO_SYNC=1

echo "ROCm environment configured."
echo "  UV_NO_SYNC=${UV_NO_SYNC}"
