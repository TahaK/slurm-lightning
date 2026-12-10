# UHeM (Altay) runtime environment. Sourced by setup_env.sh and every sbatch script.
# shellcheck disable=SC2034  # these variables are read by the scripts that source this file
#
# UNVERIFIED: these defaults come from UHeM's public wiki (wiki.uhem.itu.edu.tr, Dec 2026), not from
# a test on the cluster. Altay replaced Sarıyer on 1 Aug 2026. User files live under /ari/users;
# a100q nodes also have a per-job local disk at /YEREL that is wiped when the job ends.
# Override any SL_* variable by exporting it before you run sbatch.

SL_REPO=${SL_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}
SL_SCRATCH=${SL_SCRATCH:-/ari/users/$USER}
SL_ENV_MODE=${SL_ENV_MODE:-venv}                      # venv | container (Apptainer on Altay: unverified)
SL_SIF=${SL_SIF:-$SL_SCRATCH/containers/slurm-lightning.sif}
SL_VENV=${SL_VENV:-$SL_SCRATCH/envs/slurm-lightning}
export SL_DATA_DIR=${SL_DATA_DIR:-$SL_SCRATCH/data}

export PYTHONPATH="$SL_REPO${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONNOUSERSITE=1
# UHeM emails you if a job oversubscribes its node (too many threads per process). Keep it at 1.
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export NCCL_DEBUG=${NCCL_DEBUG:-WARN}

case "$SL_ENV_MODE" in
  container) SL_PY=(apptainer exec --nv --bind "$SL_SCRATCH" "$SL_SIF" python3) ;;
  venv)      SL_PY=("$SL_VENV/bin/python") ;;
  *) echo "SL_ENV_MODE must be 'container' or 'venv', got '$SL_ENV_MODE'" >&2; return 1 ;;
esac
