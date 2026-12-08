#!/bin/bash
# Sanity check: every rank prints host/rank/GPU and joins one NCCL all-reduce. Takes about a minute.
#   sbatch scripts/truba/sanity.sbatch                                   # 1 node x 1 GPU
#   sbatch -N 2 scripts/truba/sanity.sbatch                              # 2 nodes x 1 GPU
#   sbatch -N 2 --ntasks-per-node=4 --gres=gpu:4 scripts/truba/sanity.sbatch   # 2 full H100 nodes
#SBATCH --job-name=sl-sanity
#SBATCH --account=tbag197            # your TRUBA account
#SBATCH --partition=kolyoz-cuda
#SBATCH --qos=normal
#SBATCH --constraint=H100            # kolyoz-cuda requires an explicit GPU type: H100 or H200
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1          # one task (process) per GPU ...
#SBATCH --gres=gpu:1                 # ... so these two numbers are always equal
#SBATCH --cpus-per-task=16           # TRUBA rule: 16 CPU cores per GPU
#SBATCH --time=00:10:00
#SBATCH --output=slurm-%x-%j.out     # submit from /arf/scratch: logs must live on scratch
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source scripts/truba/env.sh
source scripts/common/lib.sh
sl_banner
srun --kill-on-bad-exit=1 "${SL_PY[@]}" -m slurm_lightning.sanity_check
