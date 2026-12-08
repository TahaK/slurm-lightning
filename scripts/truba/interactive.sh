#!/bin/bash
# Get a shell on a kolyoz-cuda GPU node for debugging (1 GPU, 30 minutes):
#   bash scripts/truba/interactive.sh
# The job name "interactive" tells Lightning not to treat the shell as a Slurm-launched DDP job,
# so you can run `python ...` directly for single-GPU experiments.
exec srun --job-name=interactive -p kolyoz-cuda -A "${SL_ACCOUNT:-tbag197}" --qos=normal -C "${SL_GPU_TYPE:-H100}" \
     -N 1 -n 1 -c 16 --gres=gpu:1 -t "${SL_TIME:-00:30:00}" --pty bash -l
