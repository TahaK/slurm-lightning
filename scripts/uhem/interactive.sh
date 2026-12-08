#!/bin/bash
# Get a shell on an Altay a100q node for debugging (UNVERIFIED on the cluster).
#   bash scripts/uhem/interactive.sh
exec srun --job-name=interactive -A "${SL_ACCOUNT:-oee001}" -p "${SL_PARTITION:-a100q}" \
     -N 1 -n 1 -c 64 --gres=gpu:1 -t "${SL_TIME:-00:30:00}" --pty bash -l
