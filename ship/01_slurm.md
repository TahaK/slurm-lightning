---
title: 1. The Slurm mental model
description: Login nodes, compute nodes, partitions, accounts, QoS and storage, and why each one matters to you
---

A cluster is not a big computer you log in to. It is a lot of computers that a scheduler (Slurm)
rents out to everybody in small time slots. Most of the problems people hit in their first week come
from treating the login node like a workstation. This chapter gives you the picture to avoid that.

## Login nodes and compute nodes

```text
                 ┌──────────────── the cluster ─────────────────────────────────────┐
 you ──VPN+ssh──►│ login node (TRUBA: cuda-ui · UHeM: altay)                        │
                 │   edit files, git, setup scripts, sbatch / squeue / sacct        │
                 │        │ sbatch job.sbatch                                       │
                 │        ▼                                                         │
                 │   Slurm controller ── queue ── decides when and where you run   │
                 │        │                                                         │
                 │        ▼ (minutes or hours later)                                │
                 │   compute nodes: kolyoz07, kolyoz31, ... each 4 GPUs, 64 cores   │
                 │   your job runs here; usually no internet                        │
                 │                                                                  │
                 │   shared file systems (/arf/scratch, /ari/users) visible from all│
                 └──────────────────────────────────────────────────────────────────┘
```

- **Login node**: shared by every user. Use it to edit, install, submit and monitor. Do **not** train,
  preprocess big datasets or run long Python processes there; admins kill them and people get annoyed.
- **Compute nodes**: where jobs run. You only get onto one through Slurm (`sbatch`, or `srun` for an
  interactive shell). They usually **cannot reach the internet**, so anything your job needs (packages,
  datasets, pretrained weights) must already be on the shared file system before it starts.
- **Shared file systems**: the same paths exist on the login node and every compute node. That's how
  your code, data and checkpoints get from one to the other.

## Jobs, steps and tasks

You hand Slurm a **batch script** with `sbatch`. The script's `#SBATCH` lines are the resource
request; the rest is an ordinary bash script that runs **once**, on the first node of the allocation.

Inside it, `srun` starts a **job step**: it launches *n* copies (**tasks**) of a command across the
allocated nodes and tells each copy who it is through environment variables (`SLURM_PROCID`,
`SLURM_LOCALID`, `SLURM_NODEID`, ...). For distributed training we want **one task per GPU**, and
[Chapter 2](02_lightning_on_slurm.ipynb) shows how Lightning reads those variables.

```bash
#SBATCH --nodes=2              # 2 machines
#SBATCH --ntasks-per-node=4    # 4 tasks (processes) on each
#SBATCH --gres=gpu:4           # 4 GPUs on each
#SBATCH --cpus-per-task=16     # 16 cores for each task (its dataloader workers)
#SBATCH --time=12:00:00        # wall-clock limit; the job is killed when it runs out
srun python train.py           # 8 copies of train.py: ranks 0..7
```

## Partitions, accounts and QoS

| Term | What it is | TRUBA | UHeM (unverified) |
|---|---|---|---|
| **Partition** (`-p`) | A pool of similar nodes with its own limits | `kolyoz-cuda` (H100/H200), 3-day max | `a100q` (1× A100/node), `a100x4q` (4× A100/node) |
| **Account** (`-A`) | Who pays for the hours | your project, e.g. `tbag197` | your project; list with `projelerim` |
| **QoS** (`--qos`) | Priority and limits tier | `normal` | — |
| **Constraint** (`-C`) | A node feature you require | `H100` or `H200` (required) | — |
| **GRES** (`--gres`) | Generic resources: GPUs per node | `gpu:1`–`gpu:4` | `gpu:1` (a100q), `gpu:4` (a100x4q) |

Partition limits change. Check them on the cluster:

```bash
sinfo -s                                  # partitions, node counts and states
scontrol show partition kolyoz-cuda       # MaxTime, MaxNodes, ...
sacctmgr show assoc user=$USER format=account,partition,qos   # what you're allowed to use
```

## The queue: why your job is PENDING

Slurm runs jobs by priority (fair share, age, size) and fills gaps with jobs that fit (backfill).
Two things make a job start sooner:

1. **Ask for what you need, not the maximum.** A 2-hour request fits into backfill gaps that a
   3-day request never will. Short jobs plus automatic requeue ([Chapter 6](06_checkpoints.ipynb))
   beat one huge job.
2. **Smaller shapes are easier to place.** Two nodes with one GPU each can start long before two
   full nodes are free.

```bash
squeue --me                               # your jobs; the REASON column explains PENDING
squeue --me --start                       # Slurm's (rough) start-time estimate
sacct -j <jobid> --format=JobID,State,Elapsed,ExitCode,NodeList   # after it ran
scancel <jobid>
```

## Storage: where things go

| What | TRUBA | UHeM (unverified) | Why |
|---|---|---|---|
| Code (this repo) | `/arf/scratch/$USER/slurm-lightning` | `/ari/users/$USER/slurm-lightning` | Jobs read it, logs are written next to it |
| Environment | Apptainer `.sif` or venv on `/arf/scratch/$USER` | venv on `/ari/users/$USER` | Many small files; not in home |
| Datasets | `/arf/scratch/$USER/data` | `/ari/users/$USER/data` (or copy to `/YEREL` per job) | Shared FS, visible from all nodes |
| Slurm logs, checkpoints | `/arf/scratch/$USER/...` | `/ari/users/$USER/...` | TRUBA requires job output on scratch |
| Node-local disk | `/tmp` (≈7 TB NVMe per kolyoz node) | `/YEREL` (wiped when the job ends) | Fast, but per node and temporary |

:::{.callout-warning}
## Home is not for environments, and scratch is not a backup
On TRUBA, `/arf/home` has **no backup**, and TRUBA asks users not to put conda/pip environments
there (millions of small files hurt the parallel file system). Keep environments, data and runs on
`/arf/scratch/$USER`. Scratch isn't backed up either, so copy results you care about off the cluster.
:::

**Next:** [Chapter 2](02_lightning_on_slurm.ipynb) looks at what `srun` actually gives your Python
process, and how Lightning turns that into distributed training.
