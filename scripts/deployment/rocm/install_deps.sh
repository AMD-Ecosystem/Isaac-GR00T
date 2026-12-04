#!/bin/bash
# install_deps.sh — One-time install of GR00T deps on AMD GPUs (x86_64, ROCm 7.0, Python 3.10)
# Requires an AMD GPU with the amdgpu driver installed; PyTorch's ROCm wheels bundle
# the ROCm runtime libraries.
# Used by both bare metal and docker/Dockerfile.rocm.
# After install, use `source scripts/activate_rocm.sh` in each new shell.
#
# Optional: GR00T_ROCM_FLASH_ATTN=1 also builds flash-attn's ROCm (Composable
# Kernel) backend for the detected GPU. It needs a ROCm toolkit with hipcc
# (ROCM_HOME, default /opt/rocm) and supports MI200/MI300/MI350 (gfx90a, gfx942,
# gfx950; set GPU_ARCHS to build for one without a GPU present). Without it the
# VLM backbone uses PyTorch SDPA.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"

# Use sudo only when not already root
SUDO=""
if [ "$(id -u)" -ne 0 ]; then
    SUDO="sudo"
fi

# Validate platform
ARCH=$(uname -m)
if [ "$ARCH" != "x86_64" ]; then
    echo "ERROR: This script is intended for x86_64 hosts with an AMD GPU. Detected: $ARCH"
    exit 1
fi

# ──────────────────────────────────────────────────────────────────────────────
# System dependencies
# ──────────────────────────────────────────────────────────────────────────────

# FFmpeg runtime libs — required by torchcodec at runtime
# libaio-dev — required by deepspeed async I/O ops
if ! dpkg -s ffmpeg libaio-dev &>/dev/null; then
    echo "Installing system dependencies..."
    $SUDO apt-get update -qq
    $SUDO apt-get install -y --no-install-recommends ffmpeg libaio-dev
else
    echo "System dependencies already installed."
fi

# ──────────────────────────────────────────────────────────────────────────────
# Python environment
# ──────────────────────────────────────────────────────────────────────────────

# Install uv if not present
if ! command -v uv &> /dev/null; then
    echo "Installing uv..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
fi

# Install the ROCm deps from the ROCm pyproject without mutating the repo-root
# pyproject.toml / uv.lock (same pattern as the Spark/Thor/Orin installers).
# Respect a pre-set UV_PROJECT_ENVIRONMENT (docker/Dockerfile.rocm);
# fall back to $REPO_ROOT/.venv on bare metal.
export UV_PROJECT_ENVIRONMENT="${UV_PROJECT_ENVIRONMENT:-$REPO_ROOT/.venv}"
echo "Running uv sync with the ROCm pyproject at $SCRIPT_DIR (venv: $UV_PROJECT_ENVIRONMENT)..."
uv sync --project "$SCRIPT_DIR" --no-install-project --extra dev

VENV_PYTHON="$UV_PROJECT_ENVIRONMENT/bin/python"

echo "Installing gr00t in editable mode from the repo root (--no-deps)..."
uv pip install --python "$VENV_PYTHON" --no-deps -e "$REPO_ROOT"

# ──────────────────────────────────────────────────────────────────────────────
# flash-attn (optional) — ROCm Composable Kernel backend, source build
#
# Priority: 1) cached wheel under GROOT_CACHE_DIR  2) source build
# ──────────────────────────────────────────────────────────────────────────────
if [ "${GR00T_ROCM_FLASH_ATTN:-0}" = "1" ]; then
    # GPU_ARCHS selects the target without a GPU present (e.g. docker build).
    GPU_ARCH="${GPU_ARCHS:-$("$VENV_PYTHON" -c 'import torch; print(torch.cuda.get_device_properties(0).gcnArchName.split(":")[0])')}"
    case "$GPU_ARCH" in
        gfx90a|gfx942|gfx950) ;;
        *)
            echo "ERROR: flash-attn's ROCm backend supports gfx90a, gfx942 and gfx950. Detected: $GPU_ARCH"
            echo "  Install without GR00T_ROCM_FLASH_ATTN=1 to use PyTorch SDPA."
            exit 1
            ;;
    esac

    FLASH_ATTN_WHL=""
    if [ -n "${GROOT_CACHE_DIR:-}" ]; then
        FLASH_ATTN_WHL=$(find "${GROOT_CACHE_DIR}/wheels/rocm-${GPU_ARCH}" -name 'flash_attn-*.whl' -print -quit 2>/dev/null || true)
    fi

    if [ -n "$FLASH_ATTN_WHL" ]; then
        echo "Installing flash-attn from cached wheel: $FLASH_ATTN_WHL"
        uv pip install --python "$VENV_PYTHON" --force-reinstall --no-deps "$FLASH_ATTN_WHL"
    else
        export ROCM_HOME="${ROCM_HOME:-/opt/rocm}"
        if [ ! -x "$ROCM_HOME/bin/hipcc" ]; then
            echo "ERROR: building flash-attn needs a ROCm toolkit; hipcc not found under ROCM_HOME=$ROCM_HOME"
            exit 1
        fi
        echo "Building flash-attn for $GPU_ARCH from source (this takes 20-60 min)..."
        uv pip install --python "$VENV_PYTHON" pip ninja packaging wheel
        export MAX_JOBS="${MAX_JOBS:-$(nproc)}"
        export GPU_ARCHS="$GPU_ARCH"
        FLASH_ATTN_SRC="${TMPDIR:-/tmp}/flash-attn"
        rm -rf "$FLASH_ATTN_SRC"
        git clone --depth 1 --branch v2.8.3 --recurse-submodules --shallow-submodules \
            https://github.com/Dao-AILab/flash-attention.git "$FLASH_ATTN_SRC"
        (cd "$FLASH_ATTN_SRC" && "$VENV_PYTHON" -m pip wheel --no-build-isolation --no-deps -w dist .)
        BUILT_WHL=$(find "$FLASH_ATTN_SRC/dist" -name 'flash_attn-*.whl' -print -quit)
        uv pip install --python "$VENV_PYTHON" --force-reinstall --no-deps "$BUILT_WHL"
        if [ -n "${GROOT_CACHE_DIR:-}" ]; then
            mkdir -p "${GROOT_CACHE_DIR}/wheels/rocm-${GPU_ARCH}"
            cp "$BUILT_WHL" "${GROOT_CACHE_DIR}/wheels/rocm-${GPU_ARCH}/"
            echo "Cached built wheel to ${GROOT_CACHE_DIR}/wheels/rocm-${GPU_ARCH}/"
        fi
        rm -rf "$FLASH_ATTN_SRC"
    fi
fi

echo ""
echo "Install complete! In each new shell, activate with:"
echo "  source .venv/bin/activate"
echo "  source scripts/activate_rocm.sh"
