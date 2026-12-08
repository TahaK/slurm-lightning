#!/bin/bash
# Train with DDP on 1..N nodes. Lightning reads the layout from Slurm; we pass the same numbers to
# the Trainer so that num_nodes == --nodes and devices == --ntasks-per-node.
#   sbatch scripts/truba/train.sbatch                                         # 1 node x 1 GPU
#   sbatch -N 2 --ntasks-per-node=4 --gres=gpu:4 scripts/truba/train.sbatch   # 2 nodes x 4 GPUs
#   sbatch scripts/truba/train.sbatch --trainer.max_epochs=30                 # extra args go to the CLI
#SBATCH --job-name=sl-train
#SBATCH --account=tbag197
#SBATCH --partition=kolyoz-cuda
#SBATCH --qos=normal
#SBATCH --constraint=H100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --time=01:00:00
#SBATCH --signal=B:USR1@120          # warn this script 2 min before the limit -> checkpoint + requeue
#SBATCH --requeue
#SBATCH --open-mode=append           # a requeued job appends to the same log
#SBATCH --output=slurm-%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source scripts/truba/env.sh
source scripts/common/lib.sh
sl_banner

RUN_DIR=runs/${SLURM_JOB_NAME}-${SLURM_JOB_ID}   # same id after a requeue -> resumes from hpc_ckpt
sl_run_with_requeue "$RUN_DIR" \
  srun --kill-on-bad-exit=1 "${SL_PY[@]}" -m slurm_lightning.cli fit \
    --config configs/default.yaml \
    --trainer.num_nodes="$SLURM_NNODES" \
    --trainer.devices="$SLURM_NTASKS_PER_NODE" \
    --trainer.default_root_dir="$RUN_DIR" \
    --data.num_workers=$(( SLURM_CPUS_PER_TASK - 2 )) \
    "$@"
