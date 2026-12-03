# Source from the repository root. Keep every writable cache in authorized storage.
demosaic_cache_root="$PWD/.cache"
# A link to the parent lets tools remove and recreate their own cache directories.
if [ -L "$demosaic_cache_root/tool-cache" ]; then
    demosaic_cache_root="$demosaic_cache_root/tool-cache"
fi
export UV_CACHE_DIR="$demosaic_cache_root/uv"
export UV_PYTHON_INSTALL_DIR="$demosaic_cache_root/python"
export HF_HOME="$demosaic_cache_root/huggingface"
export TORCH_HOME="$demosaic_cache_root/torch"
export TORCHINDUCTOR_CACHE_DIR="$demosaic_cache_root/inductor"
export TRITON_CACHE_DIR="$demosaic_cache_root/triton"
export XDG_CACHE_HOME="$demosaic_cache_root"
export XDG_CONFIG_HOME="$PWD/.cache/config"
export MPLCONFIGDIR="$PWD/.cache/matplotlib"
export CUDA_CACHE_PATH="$demosaic_cache_root/cuda"
export TMPDIR="$demosaic_cache_root/tmp"
export PYTHONDONTWRITEBYTECODE=1
unset demosaic_cache_root
mkdir -p "$TMPDIR"
