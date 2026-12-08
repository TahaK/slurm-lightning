# TRUBA (ARF, kolyoz-cuda) runtime environment. Sourced by setup_env.sh and every sbatch script.
# shellcheck disable=SC2034  # these variables are read by the scripts that source this file
# Override any SL_* variable by exporting it before you run sbatch (sbatch passes your environment on).
#
# Storage rules on ARF: run jobs from /arf/scratch/$USER and keep Slurm logs there. Do not create
# conda/pip environments under /arf/home (no backup, small-file limits). That is why the default
# here is an Apptainer image on scratch.

SL_REPO=${SL_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}
SL_SCRATCH=${SL_SCRATCH:-/arf/scratch/$USER}
SL_ENV_MODE=${SL_ENV_MODE:-container}                 # container | venv
SL_SIF=${SL_SIF:-$SL_SCRATCH/containers/slurm-lightning.sif}
SL_VENV=${SL_VENV:-$SL_SCRATCH/envs/slurm-lightning}
export SL_DATA_DIR=${SL_DATA_DIR:-$SL_SCRATCH/data}   # read by slurm_lightning.data

export PYTHONPATH="$SL_REPO${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}   # one DDP process per GPU; dataloader workers do the CPU work
export NCCL_DEBUG=${NCCL_DEBUG:-WARN}          # set to INFO when debugging multi-node hangs

# SL_PY is the "python" command for this cluster, as an array: "${SL_PY[@]}" -m slurm_lightning.cli ...
case "$SL_ENV_MODE" in
  container)
    # --nv exposes the GPUs and driver; scratch is bound so data, repo and runs are visible inside.
    SL_PY=(apptainer exec --nv --bind "$SL_SCRATCH" "$SL_SIF" python3) ;;
  venv)
    SL_PY=("$SL_VENV/bin/python") ;;
  *) echo "SL_ENV_MODE must be 'container' or 'venv', got '$SL_ENV_MODE'" >&2; return 1 ;;
esac
