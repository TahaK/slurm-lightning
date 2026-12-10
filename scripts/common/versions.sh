# Pinned versions shared by every cluster's setup_env.sh. Bump them here, in one place.
# shellcheck disable=SC2034  # these variables are read by the scripts that source this file
SL_UV_VERSION=0.13.13
SL_PYTHON_VERSION=3.12
SL_TORCH_VERSION=2.14.1
SL_TORCHVISION_VERSION=0.29.1
# CUDA 12.6 wheels run on any driver >= 525 (CUDA minor-version compatibility).
# Use cu130 only if `nvidia-smi` on the GPU nodes reports CUDA >= 13.0.
SL_TORCH_INDEX=${SL_TORCH_INDEX:-https://download.pytorch.org/whl/cu126}
SL_LIGHTNING_VERSION=2.6.6
