---
title: 8. Debugging and the failure index
description: A debugging routine, then symptom → cause → fix for the errors you will actually hit
---

## A routine that finds most problems

1. **Read the whole Slurm log**, not just the end: `less slurm-<name>-<jobid>.out`. With several
   ranks, the first error is usually the real one and the rest are consequences.
2. **Ask Slurm what happened**:
   `sacct -j <jobid> --format=JobID,JobName,State,ExitCode,Elapsed,NodeList,MaxRSS`.
   `State` = `TIMEOUT`, `OUT_OF_MEMORY`, `FAILED`, `NODE_FAIL`, `CANCELLED` already narrows it down.
3. **Run the sanity check with the same shape** (`sbatch -N 2 scripts/truba/sanity.sbatch`). If it
   fails, the problem is the environment or the network, not your model.
4. **Make it smaller**: 1 node × 1 GPU, `--config configs/short_gpu.yaml`. Does it work there?
5. **Reproduce the Slurm logic on your laptop** with `python -m slurm_lightning.fake_srun ...`
   ([Chapter 2](02_lightning_on_slurm.ipynb)).
6. **Get a shell on a GPU node** (`bash scripts/truba/interactive.sh`) and poke at it with
   `nvidia-smi`, `python -c "import torch; print(torch.cuda.is_available())"`, etc.

For multi-node hangs, export `NCCL_DEBUG=INFO` before `sbatch`. NCCL then logs which network
interface and transport each rank chose, and where it stopped.

## Failure index

Find your symptom; each row links the cause to the fix. Messages are quoted as Lightning/PyTorch/Slurm
print them. Cluster-specific messages are paraphrased where we couldn't capture the exact text.

### Submission and scheduling

| Symptom | Cause | Fix |
|---|---|---|
| `sbatch: error: Batch job submission failed: Invalid account or account/partition combination specified` | Wrong `--account`, or the account may not use that partition | Check `sacctmgr show assoc user=$USER format=account,partition,qos`; on UHeM run `projelerim` |
| TRUBA rejects the job and mentions CPUs per GPU, or the GPU type | `kolyoz-cuda` needs 16 cores per GPU and an explicit `-C H100`/`-C H200` | Keep `--cpus-per-task=16` with one task per GPU; set `--constraint` |
| `sbatch: error: ... Disk quota exceeded` | Home/project quota full (UHeM checks it at submit time) | Clean old `runs/`, caches (`~/.cache`, Apptainer cache); check quota |
| Job stays `PD` with reason `Priority` or `Resources` | Normal queueing | Shorter `--time`, smaller shape; `squeue --me --start` for an estimate |
| Reason `QOSMaxGRESPerUser`, `AssocGrpGRES`, `QOSMaxJobsPerUserLimit` | You hit a per-user/account limit | Wait for your other jobs, or ask for fewer GPUs |
| Reason `ReqNodeNotAvail` / `PartitionTimeLimit` | Nodes down/reserved, or `--time` > the partition max | Check `sinfo -p <partition>`; lower `--time` (kolyoz-cuda: 3 days) |
| Your process on the login node gets killed | Login nodes have CPU/memory/time limits for user processes | Run it as a job (`sbatch`, or `interactive.sh`) |

### Launching and rendezvous

| Symptom | Cause | Fix |
|---|---|---|
| Job prints `Initializing distributed: GLOBAL_RANK: 0, MEMBER: 1/N` and then hangs until the time limit | Ranks never all started: `python` without `srun`, or `srun` with fewer tasks than the Trainer expects | Launch with `srun`; use the repo's scripts, which pass `$SLURM_NNODES`/`$SLURM_NTASKS_PER_NODE` |
| Warning: `The srun command is available on your system but is not used` | Same as above | Prefix the command with `srun` |
| `ValueError: You set devices=1 in Lightning, but the number of tasks per node configured in SLURM --ntasks-per-node=4 does not match` | Trainer and sbatch disagree | `--trainer.devices=$SLURM_NTASKS_PER_NODE` (the scripts do this) |
| `ValueError: You set num_nodes=1 in Lightning, but the number of nodes configured in SLURM --nodes=2 does not match` | Same, for nodes | `--trainer.num_nodes=$SLURM_NNODES` |
| `RuntimeError: You set --ntasks=8 in your SLURM bash script, but this variable is not supported` | `--ntasks` without `--ntasks-per-node` | Use `--nodes` + `--ntasks-per-node` |
| In an `srun --pty bash` shell, `python train.py` behaves like one rank of a bigger job | Lightning sees `SLURM_NTASKS` and assumes it was launched by `srun` | Start the shell with `--job-name=interactive` (`scripts/*/interactive.sh` does) |
| `RuntimeError: ... EADDRINUSE` / `address already in use` on the master port | Another job on the same node got the same port (ids end in the same 4 digits) | `export MASTER_PORT=<free port>` before `sbatch` |
| `ModuleNotFoundError: No module named 'slurm_lightning'` | Job not started from the repo root, so `env.sh` set the wrong `PYTHONPATH` | `cd` to the repo root before `sbatch` (the scripts `cd $SLURM_SUBMIT_DIR`) |

### GPUs, CUDA and NCCL

| Symptom | Cause | Fix |
|---|---|---|
| `torch.cuda.is_available()` is `False` in the job | No `--gres=gpu:N`; or `apptainer exec` without `--nv` | Request GPUs; keep `--nv` (in `env.sh`) |
| `The NVIDIA driver on your system is too old` / `CUDA driver version is insufficient` | PyTorch built for a newer CUDA than the node's driver | Use the cu126 wheels/image from `versions.sh` (driver ≥ 525); check `nvidia-smi` |
| `CUDA error: no kernel image is available for execution on the device` | PyTorch build lacks your GPU's architecture (old builds on H100/H200) | Use a current PyTorch (≥ 2.x with CUDA 12) |
| `undefined symbol` / `libcudnn` load errors | A `module load cuda` puts other CUDA libraries in front of PyTorch's | Don't load CUDA modules for PyTorch jobs; `module purge` |
| All ranks use GPU 0; OOM on GPU 0 only | Your own code does `.to("cuda")` instead of using the rank's device | Inside Lightning use `self.device`; elsewhere `torch.cuda.set_device(int(os.environ["SLURM_LOCALID"]))` |
| `torch.distributed.DistBackendError: NCCL error ... unhandled system error` or `remote process exited` | One rank died (OOM, exception), or a network problem | Find the **first** traceback in the log (any rank); rerun the sanity check with `NCCL_DEBUG=INFO` |
| `Watchdog caught collective operation timeout` after ~10–30 min | Ranks out of step: one waits in a collective the others never reach (rank-dependent `if`, uneven data, a hung dataloader) | Make every rank run the same collectives; `sync_dist=True` only in code all ranks execute; check `limit_*_batches` per rank |
| Multi-node training works but is very slow; `NCCL_DEBUG=INFO` shows `NET/Socket` | NCCL can't use InfiniBand (container without `libibverbs`) or picks Ethernet | Use the repo's Apptainer image (installs IB libs) or the venv; set `NCCL_SOCKET_IFNAME` |
| `NCCL WARN ... Connect to <ip> failed: No route to host` | Wrong interface for bootstrap (docker0, a management NIC) | `export NCCL_SOCKET_IFNAME=ib0` (or `^lo,docker0`) and retry |

### Data and memory

| Symptom | Cause | Fix |
|---|---|---|
| `FileNotFoundError: CIFAR-10 not found under ...` | Dataset not downloaded; compute nodes have no internet | `sl-download --data-dir $SL_DATA_DIR` on the login node (`setup_env.sh` does it) |
| A job "hangs" at `prepare_data`/download, then times out | Code tried to download from a compute node | Download on the login node; don't use `download=True` in jobs |
| `slurmstepd: error: Detected 1 oom_kill event` / `State=OUT_OF_MEMORY` | Host RAM limit (not GPU): too many dataloader workers, big in-memory dataset | Fewer `--data.num_workers`, or ask for memory with `--mem`/`--mem-per-cpu` |
| `CUDA out of memory` | Batch too large per GPU | Lower `--data.batch_size`, use `bf16-mixed`, `accumulate_grad_batches` |
| `DataLoader worker ... is killed by signal: Bus error` | Shared memory (`/dev/shm`) too small for worker IPC | Fewer workers; smaller batches; ask admins about `/dev/shm` |
| GPU utilization low, epoch slow | Input pipeline is the bottleneck, or many small files on a shared FS | More workers (match `--cpus-per-task`), pack data into shards, copy to node-local disk |
| Minutes pass before the first step with many ranks | Thousands of Python files imported from a venv on the shared FS | Use the Apptainer image (one file) |

### Time limits, checkpoints and requeue

| Symptom | Cause | Fix |
|---|---|---|
| `State=TIMEOUT` and no `hpc_ckpt_*.ckpt` | No `--signal`, or signal too close to the limit | `#SBATCH --signal=B:USR1@120`; more lead time for big models |
| Log shows `USR1: time limit is close` but no requeue | Requeue disabled on the cluster, or `--requeue` missing | Add `--requeue`; otherwise resubmit with `--ckpt_path=runs/<job>/hpc_ckpt_N.ckpt` |
| A new job resumes from an unrelated old checkpoint | Several jobs share one `default_root_dir` containing `hpc_ckpt_*` | Keep `default_root_dir=runs/<name>-<jobid>` (the scripts do) |
| Requeued job starts from scratch | `default_root_dir` changed between runs (e.g. includes a timestamp) | Make it depend only on `$SLURM_JOB_ID` |
| `/bin/sh: 1: scontrol: not found` + `Requeuing SLURM job ... failed with error code 127` | Lightning's own requeue, run inside the container where `scontrol` doesn't exist | Nothing to fix: expected with Apptainer. The batch shell requeues a few seconds later (`requeueing job ...`). Seen on TRUBA job 1694157 |

### Environment setup

| Symptom | Cause | Fix |
|---|---|---|
| `FATAL: could not use fakeroot: no mapping entry found in /etc/subuid` | Fakeroot not enabled for your user | Ask the admins, build the `.sif` elsewhere and copy it, or use `SL_ENV_MODE=venv` |
| `apptainer build` fails while downloading layers | The node has no internet | Run `setup_env.sh` on the login node (cuda-ui) instead |
| Home or scratch quota fills up during setup | Apptainer/uv caches in `~/.cache` or `~/.apptainer` | `setup_env.sh` puts caches on scratch; `apptainer cache clean`, `uv cache clean` |
| Slurm log is hundreds of MB | Progress bar updates written to a file | `enable_progress_bar: false` (default here) |

If you hit something that isn't here, add it. The source is `ship/08_debugging.md` in the repo.
