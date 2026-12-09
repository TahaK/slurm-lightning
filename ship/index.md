---
title: Slurm × Lightning
description: From zero to a multi-node PyTorch Lightning DDP job on TRUBA
---

This guide is for students who already know [PyTorch Lightning](https://lightning.ai/docs/pytorch/stable/)
and want to train on a university HPC cluster. By the end you will have run the same training code
on one GPU, then on several GPUs across several nodes, on **TRUBA** (ULAKBİM, ARF `kolyoz-cuda`),
with checkpoints that survive the time limit and logs you can read afterwards.

Everything here comes from a working template repository:
[github.com/TahaK/slurm-lightning](https://github.com/TahaK/slurm-lightning). Clone it and follow along.

## What you'll build

```text
 your laptop ──ssh/VPN──► login node ──sbatch──► Slurm ──srun──► N nodes × G GPUs
                          (cuda-ui, altay)                       one Python process per GPU,
                          edit, setup, submit                    all joined by NCCL (DDP)
```

1. A small CIFAR-10 classifier written as a `LightningModule`, configured with
   [`LightningCLI`](https://lightning.ai/docs/pytorch/stable/cli/lightning_cli.html) and YAML files.
2. A one-time **environment setup** for each cluster: an Apptainer image or a `uv` virtualenv, on scratch storage.
3. A **sanity check** job that proves every GPU in the allocation can talk to every other one before
   you spend hours training.
4. **sbatch templates** for 1 GPU and for many nodes, where the Slurm layout and the Lightning `Trainer`
   can't get out of sync.
5. **Automatic checkpoint and requeue** shortly before the time limit, with resume in the next allocation.
6. CSV and TensorBoard logs by default, and optional Weights & Biases in offline mode.

## How to read this guide

| Chapter | You'll learn |
|---|---|
| [1. The Slurm mental model](01_slurm.md) | Login vs compute nodes, partitions, accounts, QoS, storage |
| [2. How Lightning maps onto Slurm](02_lightning_on_slurm.ipynb) | `SLURMEnvironment`, `num_nodes`/`devices` ↔ `--nodes`/`--ntasks-per-node`, why `srun` |
| [3. Setting up your environment](03_environment.ipynb) | Apptainer or `uv` venv, data on scratch, per cluster |
| [4. Your first GPU job](04_first_job.ipynb) | The model, the configs, the sanity check, `sbatch`/`squeue`/`sacct` |
| [5. Multi-node DDP](05_multinode.ipynb) | Scaling out, batch size and learning rate, NCCL and InfiniBand |
| [6. Checkpoints, time limits and requeue](06_checkpoints.ipynb) | `last.ckpt`, SIGUSR1, `--signal`, auto-resume |
| [7. Logging and experiment tracking](07_logging.ipynb) | CSV, TensorBoard over SSH, W&B offline + sync |
| [8. Debugging and the failure index](08_debugging.md) | Symptom → cause → fix for the errors you will actually hit |
| [9. Cluster cheat sheets](09_cheatsheets.md) | TRUBA and UHeM on one page each |

Chapters 2–7 are Jupyter notebooks, and every Python cell in them runs in CI on a CPU. Shell commands and
sbatch scripts are shown but never run in CI. Those parts are checked on the real clusters; see
[`docs/VERIFY.md`](https://github.com/TahaK/slurm-lightning/blob/main/docs/VERIFY.md).

:::{.callout-note}
## What has been tested where
The Python code, configs and the shell logic of the scripts are tested on every commit. The scripts
run end to end on CPU through a fake `srun`. **TRUBA** scripts were verified on the cluster on
2026-12-09: setup, 1-GPU sanity, 2-node DDP over InfiniBand, and checkpoint/requeue/resume. The
job IDs and logs are in [`docs/VERIFY.md`](https://github.com/TahaK/slurm-lightning/blob/main/docs/VERIFY.md). **Other clusters (e.g. UHeM, İTÜ): planned.** The repo has draft UHeM scripts and a cheat
sheet built from UHeM's public wiki. They are optional, **not** tested on Altay, and marked
*unverified* wherever they appear.
:::

## Quick start (if you've done this before)

```bash
# on TRUBA's GPU login node (cuda-ui, VPN), in scratch
cd /arf/scratch/$USER
git clone https://github.com/TahaK/slurm-lightning && cd slurm-lightning
srun -p kolyoz-cuda -A tbag197 -N1 -n1 -c16 --gres=gpu:1 -C H100 -t 00:45:00 --pty \
     bash scripts/truba/setup_env.sh                      # once: Apptainer image + CIFAR-10
sbatch scripts/truba/sanity.sbatch                         # 1 GPU: all-reduce check
sbatch -N 2 scripts/truba/train.sbatch                     # 2 nodes × 1 GPU DDP training
```

To check the Slurm logic on your laptop first, without any cluster:

```bash
pip install -e ".[dev]"
python -m slurm_lightning.fake_srun --nodes 2 --ntasks-per-node 1 -- python -m slurm_lightning.sanity_check
```
