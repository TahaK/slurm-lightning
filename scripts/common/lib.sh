# Helpers sourced by the sbatch scripts (bash). Cluster-specific settings live in scripts/<cluster>/env.sh.

# Print where and what we are running. Goes to the top of every job log.
sl_banner() {
  echo "=== $(date -Is) job ${SLURM_JOB_ID:-?} (${SLURM_JOB_NAME:-?}) restart=${SLURM_RESTART_COUNT:-0}"
  echo "=== nodes=${SLURM_NNODES:-?} [${SLURM_JOB_NODELIST:-?}] ntasks=${SLURM_NTASKS:-?}" \
       "ntasks/node=${SLURM_NTASKS_PER_NODE:-?} cpus/task=${SLURM_CPUS_PER_TASK:-?} gpus/node=${SLURM_GPUS_ON_NODE:-?}"
  echo "=== env mode=${SL_ENV_MODE} repo=${SL_REPO} data=${SL_DATA_DIR}"
}

# Run "$@" (an srun command) so the job checkpoints and requeues itself before the time limit.
#
# Needs in the sbatch header:   #SBATCH --signal=B:USR1@120   and   #SBATCH --requeue
# Slurm sends USR1 to this batch shell 120 s before the limit. We pass it on to the training
# processes (`scancel --signal=USR1`). Lightning's SLURMEnvironment then writes
# <run_dir>/hpc_ckpt_N.ckpt and tries `scontrol requeue`. Inside an Apptainer container `scontrol`
# is not available, so once the checkpoint appears we also requeue from here. Requeueing twice is
# harmless: the second call just reports that the job is already pending.
# The requeued job keeps its job id, so it gets the same run_dir and Lightning resumes from hpc_ckpt.
sl_run_with_requeue() {
  local run_dir=$1; shift
  "$@" &
  local pid=$!
  # shellcheck disable=SC2064  # expand run_dir now, on purpose
  trap "_sl_on_usr1 '$run_dir'" USR1
  local rc=0
  # `wait` returns early (status > 128) whenever the trap fires, so keep waiting until srun exits.
  # `|| rc=$?` also keeps `set -e` from killing the script at that point.
  while kill -0 "$pid" 2>/dev/null; do rc=0; wait "$pid" || rc=$?; done
  trap - USR1
  return "$rc"
}

# Number of hpc_ckpt_*.ckpt files in $1 (no `ls | wc`: under `set -eo pipefail` a failed ls would end the job).
_sl_count_hpc() {
  local n=0 f
  for f in "$1"/hpc_ckpt_*.ckpt; do [ -e "$f" ] && n=$((n + 1)); done
  echo "$n"
}

# Everything in this handler must tolerate failure: with `set -e`, one failing command here would
# end the batch script and Slurm would kill the training without requeueing it.
_sl_on_usr1() {
  local run_dir=$1 before
  before=$(_sl_count_hpc "$run_dir")
  echo "=== $(date -Is) USR1: time limit is close; asking ranks to checkpoint"
  scancel --signal=USR1 "$SLURM_JOB_ID" || echo "=== scancel --signal failed"
  for _ in $(seq 1 90); do
    [ "$(_sl_count_hpc "$run_dir")" -gt "$before" ] && break
    sleep 1
  done
  sleep 5  # let rank 0 finish writing the file
  echo "=== $(date -Is) requeueing job $SLURM_JOB_ID"
  scontrol requeue "$SLURM_JOB_ID" || echo "=== scontrol requeue failed (already requeued?)"
}
