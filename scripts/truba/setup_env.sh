#!/bin/bash
# One-time setup on TRUBA: builds the software environment on scratch and downloads CIFAR-10.
#
#   cd /arf/scratch/$USER && git clone https://github.com/TahaK/slurm-lightning && cd slurm-lightning
#   bash scripts/truba/setup_env.sh                       # Apptainer image (default, recommended)
#   SL_ENV_MODE=venv bash scripts/truba/setup_env.sh      # or: uv venv on scratch
#
# TRUBA asks you not to build containers on the login nodes. Run this inside a short interactive job:
#   srun -p kolyoz-cuda -A tbag197 -N 1 -n 1 -c 16 --gres=gpu:1 -C H100 -t 00:45:00 --pty \
#        bash scripts/truba/setup_env.sh
# If the compute node has no internet, the build step fails while downloading. In that case run it on
# cuda-ui instead (it is a one-off, mostly network-bound step).
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
source "$here/../common/versions.sh"
source "$here/env.sh"
mkdir -p "$SL_SCRATCH" "$SL_DATA_DIR"
echo "== mode=$SL_ENV_MODE scratch=$SL_SCRATCH repo=$SL_REPO"

if [ "$SL_ENV_MODE" = container ]; then
  # The layer cache is kept on scratch so later builds skip the download.
  export APPTAINER_CACHEDIR=${APPTAINER_CACHEDIR:-$SL_SCRATCH/.apptainer/cache}
  # The build unpacks several GB of layers. On Lustre that takes ~8 min, on a compute node's local
  # NVMe (/tmp on kolyoz) much less. So: node-local disk inside a job, scratch on the login node.
  if [ -n "${SLURM_JOB_ID:-}" ]; then
    export APPTAINER_TMPDIR=${APPTAINER_TMPDIR:-${TMPDIR:-/tmp}/apptainer-$SLURM_JOB_ID}
  else
    export APPTAINER_TMPDIR=${APPTAINER_TMPDIR:-$SL_SCRATCH/.apptainer/tmp}
  fi
  mkdir -p "$APPTAINER_CACHEDIR" "$APPTAINER_TMPDIR" "$(dirname "$SL_SIF")"
  if [ -f "$SL_SIF" ] && [ "${SL_REBUILD:-0}" != 1 ]; then
    echo "== $SL_SIF exists (SL_REBUILD=1 to rebuild)"
  else
    apptainer build --force --fakeroot "$SL_SIF" "$SL_REPO/scripts/apptainer/slurm-lightning.def"
    if [ -n "${SLURM_JOB_ID:-}" ]; then rm -rf "$APPTAINER_TMPDIR"; fi
  fi
else
  # uv and its caches/Python builds all live on scratch.
  export UV_CACHE_DIR=${UV_CACHE_DIR:-$SL_SCRATCH/.cache/uv}
  export UV_PYTHON_INSTALL_DIR=${UV_PYTHON_INSTALL_DIR:-$SL_SCRATCH/.local/share/uv/python}
  uv_bin=$SL_SCRATCH/.local/bin
  if ! command -v uv >/dev/null && [ ! -x "$uv_bin/uv" ]; then
    curl -LsSf "https://astral.sh/uv/$SL_UV_VERSION/install.sh" | env UV_INSTALL_DIR="$uv_bin" UV_NO_MODIFY_PATH=1 sh
  fi
  export PATH="$uv_bin:$PATH"
  uv venv --python "$SL_PYTHON_VERSION" --allow-existing "$SL_VENV"
  # The CUDA build of torch first, from the PyTorch index; then this repo and its other dependencies.
  uv pip install --python "$SL_VENV/bin/python" --index-url "$SL_TORCH_INDEX" \
      "torch==$SL_TORCH_VERSION" "torchvision==$SL_TORCHVISION_VERSION"
  uv pip install --python "$SL_VENV/bin/python" -e "$SL_REPO" "lightning==$SL_LIGHTNING_VERSION" wandb
fi

echo "== downloading CIFAR-10 to $SL_DATA_DIR"
"${SL_PY[@]}" -m slurm_lightning.data --data-dir "$SL_DATA_DIR"
"${SL_PY[@]}" -c "import torch, lightning; print('torch', torch.__version__, 'cuda', torch.version.cuda, '| lightning', lightning.__version__, '| GPU visible:', torch.cuda.is_available())"
echo "== setup done. Next: sbatch scripts/truba/sanity.sbatch"
