#!/bin/bash
# Train with DDP on UHeM Altay. UNVERIFIED on the cluster (see the UHeM cheat sheet in the guide).
#   sbatch scripts/uhem/train.sbatch                 # 1 node x 1 A100 (a100q)
#   sbatch -N 4 scripts/uhem/train.sbatch            # 4 nodes x 1 A100
#   sbatch -p a100x4q -N 2 --ntasks-per-node=4 --gres=gpu:4 --cpus-per-task=16 scripts/uhem/train.sbatch
#SBATCH --job-name=sl-train
#SBATCH --account=oee001
#SBATCH --partition=a100q
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=64
#SBATCH --time=01:00:00
#SBATCH --signal=B:USR1@120
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=slurm-%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source scripts/uhem/env.sh
source scripts/common/lib.sh
sl_banner

RUN_DIR=runs/${SLURM_JOB_NAME}-${SLURM_JOB_ID}
sl_run_with_requeue "$RUN_DIR" \
  srun --kill-on-bad-exit=1 "${SL_PY[@]}" -m slurm_lightning.cli fit \
    --config configs/default.yaml \
    --trainer.num_nodes="$SLURM_NNODES" \
    --trainer.devices="$SLURM_NTASKS_PER_NODE" \
    --trainer.default_root_dir="$RUN_DIR" \
    --data.num_workers=$(( SLURM_CPUS_PER_TASK > 16 ? 16 : SLURM_CPUS_PER_TASK - 2 )) \
    "$@"
