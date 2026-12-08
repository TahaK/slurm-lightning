#!/bin/bash
# Sanity check on UHeM Altay: every rank prints host/rank/GPU and joins one NCCL all-reduce.
# UNVERIFIED on the cluster (see the UHeM cheat sheet in the guide).
#   sbatch scripts/uhem/sanity.sbatch          # 1 node x 1 A100 (a100q)
#   sbatch -N 2 scripts/uhem/sanity.sbatch     # 2 nodes x 1 A100
#   sbatch -p a100x4q --ntasks-per-node=4 --gres=gpu:4 --cpus-per-task=16 scripts/uhem/sanity.sbatch
#SBATCH --job-name=sl-sanity
#SBATCH --account=oee001             # your UHeM project: list yours with `projelerim`
#SBATCH --partition=a100q            # a100q: 1x A100 80GB per node; a100x4q: 4x A100 per node
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1          # one task per GPU
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=64           # Altay allocates whole 64-core nodes; give them to the task(s)
#SBATCH --time=00:10:00
#SBATCH --output=slurm-%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source scripts/uhem/env.sh
source scripts/common/lib.sh
sl_banner
srun --kill-on-bad-exit=1 "${SL_PY[@]}" -m slurm_lightning.sanity_check
