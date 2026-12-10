# Verifying the scripts on a real cluster

CI tests the Python code and runs the sbatch scripts end to end on CPU through a fake `srun`. What
CI cannot test: the real scheduler, GPUs, NCCL over InfiniBand, Apptainer on the cluster, and the
site's account rules. This file lists the exact steps for checking those. Every job is small and
short (≤ 15 min, ≤ 2 GPUs).

Report back on the PR with **the commit you tested, the job IDs, the `sacct` lines and the log files**
(see [What to report](#what-to-report)).

## Verification record

| Cluster | Date | Commit | Env mode | Result |
|---|---|---|---|---|
| TRUBA (`kolyoz-cuda`, H100) | 2026-12-09 | `608d425` | container | **passed**, steps 1–4 ([full record](https://github.com/TahaK/slurm-lightning/pull/2#issuecomment-7539163069)) |
| UHeM (Altay) | — | — | — | not verified (optional) |

| Step | Job | State | Elapsed | Nodes | Notes |
|---|---|---|---|---|---|
| 1 setup | 1694059 | COMPLETED 0:0 | 00:11:29 | kolyoz1 | Apptainer image built in the job; base-image layers were already cached on scratch |
| 2 sanity 1×1 | 1694060 | COMPLETED 0:0 | 00:00:29 | kolyoz1 | `SANITY CHECK PASSED: 1 ranks`, NCCL 2.29.3 |
| 3 DDP 2×1 | 1694156 | COMPLETED 0:0 | 00:00:47 | kolyoz[23-24] | 2 ranks on 2 nodes, NCCL `via NET/IB`, `max_epochs=2 reached` |
| 4 requeue | 1694157 | REQUEUED, then cancelled | 00:02:02 + 00:01:16 | kolyoz23 | `hpc_ckpt_1.ckpt` written, `restart=1`, resumed from it |

The steps below are what was run. Since `608d425`, the cluster scripts (`scripts/`) are unchanged. The one runtime change is that `sanity_check.py` now passes `device_id` to `init_process_group`, which removes a `barrier()` warning; it is tested on CPU in CI but not yet on a GPU.

## TRUBA (ARF, `kolyoz-cuda`)

Prerequisites: OpenVPN up, logged in to **cuda-ui** (`172.16.6.16`), with access to account `tbag197`.

### 0. Get the code (on scratch)

```bash
cd /arf/scratch/$USER
git clone https://github.com/TahaK/slurm-lightning && cd slurm-lightning
git checkout refik/renew-guide        # until the PR is merged; afterwards stay on main
git rev-parse --short HEAD            # report this
```

### 1. Environment setup (once, ≤ 45 min)

TRUBA asks for container builds to run on a compute node, so run the setup inside a short interactive
GPU job:

```bash
srun -p kolyoz-cuda -A tbag197 --qos=normal -N1 -n1 -c16 --gres=gpu:1 -C H100 -t 00:45:00 --pty \
     bash scripts/truba/setup_env.sh 2>&1 | tee setup-container.log
```

Expected at the end:

```text
CIFAR-10 ready at /arf/scratch/<user>/data/cifar-10-batches-py
torch 2.14.1+cu126 cuda 12.6 | lightning 2.6.6 | GPU visible: True     (the "+cu126" suffix may be missing in the container)
== setup done. Next: sbatch scripts/truba/sanity.sbatch
```

The image is at `/arf/scratch/$USER/containers/slurm-lightning.sif`.

If the build fails, note the error and try these fallbacks in order. Report which one worked.

| Failure | Fallback |
|---|---|
| Download errors while pulling `docker://pytorch/pytorch...` or running `pip install` (no internet on the compute node) | Run the same command on cuda-ui without `srun`: `bash scripts/truba/setup_env.sh` |
| `could not use fakeroot` / `/etc/subuid` errors | Use the venv instead: `SL_ENV_MODE=venv bash scripts/truba/setup_env.sh`, then prefix **every** `sbatch` below with `SL_ENV_MODE=venv` |

### 2. Sanity check, 1 node × 1 GPU (≤ 10 min)

```bash
sbatch scripts/truba/sanity.sbatch
# -> Submitted batch job <ID1>
squeue --me                                # wait until it's gone
cat slurm-sl-sanity-<ID1>.out
sacct -j <ID1> --format=JobID,JobName,State,ExitCode,Elapsed,NodeList
```

Expected in the log:

```text
=== nodes=1 [kolyozNN] ntasks=1 ntasks/node=1 cpus/task=16 gpus/node=1
[rank 0/1] host=kolyozNN ... env=SLURMEnvironment gpu=cuda:0 NVIDIA H100 80GB HBM3 79GiB (visible: 1)
[rank 0/1] versions: {... 'torch': '2.14.1...', 'torch.cuda': '12.6', 'lightning': '2.6.6', ...}
[rank 0/1] init_process_group backend=nccl MASTER_ADDR=kolyozNN MASTER_PORT=1....
[rank 0/1] all_reduce sum=1 expected=1 -> OK
SANITY CHECK PASSED: 1 ranks
```

and `sacct` shows `COMPLETED 0:0`.

### 3. Short DDP training, 2 nodes × 1 GPU (≤ 15 min)

With `NCCL_DEBUG=INFO`, so we can also see whether NCCL uses InfiniBand:

```bash
NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,NET \
  sbatch -N 2 --time=00:15:00 scripts/truba/train.sbatch --config configs/short_gpu.yaml
# -> Submitted batch job <ID2>
cat slurm-sl-train-<ID2>.out | grep -vE "^\s*$" | head -80
grep -E "NET/(IB|Socket)" slurm-sl-train-<ID2>.out | sort -u | head
sacct -j <ID2> --format=JobID,JobName,State,ExitCode,Elapsed,NodeList
ls runs/sl-train-<ID2>/checkpoints/
tail -3 runs/sl-train-<ID2>/csv/version_0/metrics.csv
```

Expected:

- `=== nodes=2 [kolyoz[..]] ntasks=2 ntasks/node=1 ...`
- Two lines `[rank 0/2] host=kolyozAA ... device=cuda:0 env=SLURMEnvironment` and
  `[rank 1/2] host=kolyozBB ...` on **two different hosts**.
- `All distributed processes registered. Starting with 2 processes`
- `` `Trainer.fit` stopped: `max_epochs=2` reached. ``
- `sacct`: `COMPLETED 0:0`, well under 15 minutes.
- `checkpoints/` contains `last.ckpt` and one `epoch=...ckpt`. `metrics.csv` has a `val/acc` column
  with values clearly above chance (0.1).
- NCCL lines show `NET/IB` (good) or `NET/Socket` (works, but report it; it means no InfiniBand
  from inside the container).

### 4. Optional: requeue cycle (≤ 10 min, 1 GPU)

This checks the `--signal` / requeue / auto-resume path from Chapter 6. The time limit is set so the
warning signal arrives about 2 minutes into the job:

```bash
sbatch --time=00:05:00 --signal=B:USR1@180 scripts/truba/train.sbatch \
       --config configs/short_gpu.yaml --trainer.max_epochs=1000
# -> Submitted batch job <ID3>; after ~3 min:
grep -E "USR1|requeue|Requeu|hpc_ckpt|restart=" slurm-sl-train-<ID3>.out
ls runs/sl-train-<ID3>/
```

Expected: `USR1: time limit is close`, an `hpc_ckpt_1.ckpt` in the run directory, `requeueing job
<ID3>`. Then, once the job has started again (same ID, `restart=1` in the banner),
`Restoring states from the checkpoint path at runs/sl-train-<ID3>/hpc_ckpt_1.ckpt`.
**Then cancel it**, otherwise it keeps requeueing: `scancel <ID3>`.

In container mode the log also shows `/bin/sh: 1: scontrol: not found` and
`Requeuing SLURM job <ID3> failed with error code 127`, right before the batch script's own
`requeueing job <ID3>` line. This is expected and harmless: Lightning tries to requeue from inside the
container, where `scontrol` doesn't exist, and the batch script then does the actual requeue
(Chapter 6).

### Cleanup

```bash
scancel --me                                 # if anything is still queued
rm -rf runs/sl-train-* slurm-sl-*.out        # after copying what you report
```

Keep the `.sif` and the data; they're reused.

## UHeM (Altay): optional, not part of this PR

**Not verified.** TRUBA comes first; UHeM is an optional extra for later and needs an account and
VPN access. Same steps with `scripts/uhem/...` and
`-A <project from projelerim>`. First answer the open questions in the guide's UHeM cheat sheet
(chapter 9): whether `--ntasks-per-node=1 --cpus-per-task=64` is accepted on `a100q`, whether
`--gres` is required, and whether compute nodes have internet and `apptainer`.

## What to report

Post one PR comment per run:

```text
Cluster: TRUBA   Commit: <git rev-parse --short HEAD>   Env mode: container | venv
Step 1 setup:     OK | FAILED (+ which fallback)
Step 2 sanity:    job <ID1>  <sacct State/ExitCode/Elapsed/NodeList>
Step 3 2x1 DDP:   job <ID2>  <sacct ...>   NCCL transport: IB | Socket
Step 4 requeue:   job <ID3>  resumed: yes | no | skipped
```

Attach the full `slurm-*.out` files and `setup-container.log`, or paste them in `<details>` blocks.
Don't include tokens, API keys or `~/.netrc` contents.
