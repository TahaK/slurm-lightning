---
title: 9. Cluster cheat sheets
description: TRUBA and UHeM on one page each
---

## TRUBA (ULAKBİM): ARF, `kolyoz-cuda`

*Status: the scripts were **verified on TRUBA on 2026-12-09**: setup, sanity, 2×1 DDP over InfiniBand, and requeue (jobs 1694059–1694157; see `docs/VERIFY.md`). Facts marked ✔ were checked on the cluster on 2026-12-08. The rest comes from
[docs.truba.gov.tr](https://docs.truba.gov.tr). The scripts are verified with short jobs; see
`docs/VERIFY.md`.*

| | |
|---|---|
| Access | OpenVPN, then `ssh <user>@172.16.6.16`: **cuda-ui**, the login node for the GPU cluster ✔ |
| GPU partition | `kolyoz-cuda` ✔: 59 nodes ✔, 3-day limit ✔ |
| Nodes | 4× H100 80GB (kolyoz1–24) or 4× H200 141GB (newer nodes); 64 cores, 1 TB RAM, 4× NDR 200 Gb/s InfiniBand, ~7 TB NVMe at `/tmp` |
| Account / QoS | `-A tbag197` ✔ (lab account; yours may differ), `--qos=normal` ✔ |
| Required | **16 CPU cores per GPU** ✔, **`-C H100` or `-C H200`** ✔, `--gres=gpu:N` (N ≤ 4 per node) ✔ |
| Storage | `/arf/home/$USER` (no backup ✔, no envs there ✔); `/arf/scratch/$USER`: jobs, logs, envs, data. Docs list quotas of 2 TB and 500K files on each |
| Modules ✔ | `lib/cuda/{11.8,12.4,12.6,13.0}`, `comp/python/3.12.0`, `comp/python/miniconda3`, `lib/openmpi/5.0.4-cuda-12.4`, `comp/gcc/{12.3.0,14.1.0}`. Not needed for this template |
| Containers | `apptainer` in `/usr/bin` ✔. Docs ask you to build containers on a compute node, not the login node |
| `uv` | Not installed ✔: `setup_env.sh` installs it under scratch |

```bash
# connect (VPN up)
ssh <user>@172.16.6.16
cd /arf/scratch/$USER && git clone https://github.com/TahaK/slurm-lightning && cd slurm-lightning

# one-time setup (Apptainer image + CIFAR-10), in a short GPU job as TRUBA asks
srun -p kolyoz-cuda -A tbag197 -N1 -n1 -c16 --gres=gpu:1 -C H100 -t 00:45:00 --pty bash scripts/truba/setup_env.sh

# jobs
sbatch scripts/truba/sanity.sbatch                                         # 1 × 1 check
sbatch -N 2 scripts/truba/sanity.sbatch                                    # 2 × 1 check
sbatch scripts/truba/train.sbatch                                          # 1 × 1 training
sbatch -N 2 --ntasks-per-node=4 --gres=gpu:4 scripts/truba/train.sbatch    # 2 × 4 = 8 H100s
sbatch -C H200 scripts/truba/train.sbatch                                  # H200 nodes instead

# monitoring
squeue --me ; squeue --me --start ; sacct -j <id> ; scancel <id>
sinfo -p kolyoz-cuda ; scontrol show partition kolyoz-cuda
bash scripts/truba/interactive.sh                                          # 30 min GPU shell
```

:::{.callout-warning}
## pip/conda on `/arf`
TRUBA's Python guide asks users not to install conda or pip environments anywhere on `/arf`
(millions of small files slow down the file system). It suggests the central
`comp/python/ai-tools-kolyoz-1.0` module or a container instead. This template therefore defaults
to an **Apptainer image** on scratch. The `SL_ENV_MODE=venv` option is there for quick
experiments; keep it on scratch and delete it when you're done.
:::

Sources: [ARF-ACC connection](https://docs.truba.gov.tr/1-kaynaklar/arf_acc/arf_acc_baglanti.html),
[ARF-ACC queues](https://docs.truba.gov.tr/1-kaynaklar/arf_acc/arf_acc_kuyruk_bilgisi.html),
[GPU guide](https://docs.truba.gov.tr/2-temel_bilgiler/gpu.html),
[ARF storage](https://docs.truba.gov.tr/1-kaynaklar/arf/arf_depolama_kaynaklari.html),
[Python](https://docs.truba.gov.tr/2-temel_bilgiler/uygulamalar/Python/python.html),
[containers](https://docs.truba.gov.tr/2-temel_bilgiler/konteyner_kullanimi.html),
[distributed PyTorch tutorial](https://docs.truba.gov.tr/3-egitim_seminerler/pytorch/dist.html).

## UHeM (İTÜ): Altay (optional, planned)

*Status: **unverified.** Everything below comes from UHeM's public wiki (read in December 2026). The
scripts have not run on Altay yet, pending an account. Treat every value as a starting point and
check it with the commands shown.*

| | |
|---|---|
| Access | UHeM VPN, then `ssh <user>@altay.uhem.itu.edu.tr` (VPN guide also gives `10.128.2.40`). Sarıyer was retired on 2026-08-01 |
| GPU partitions | `a100q`: 30 nodes, **1× A100 80GB PCIe**, 64 cores (Xeon 8362), 512 GB, 200 Gb/s InfiniBand, 10-day limit. `a100x4q`: 10 nodes, **4× A100 80GB NVLink**, 64 cores (EPYC 7543), 1 TB |
| Allocation | Whole nodes: you are charged for all 64 cores of each node; UHeM's own examples use `-n 64` per node |
| Account | `-A <project>`; list yours with `projelerim` (also shows limits and disk use). The old course project was `oee001`. `bosmakinalar` shows free nodes |
| Storage | `/ari/users/$USER` (shared); `/YEREL` on a100 nodes: fast local disk, **wiped at job end**, per node |
| Modules | Check `module avail`. The previous template used `cuda/cuda-12.1-a100q` and `ANACONDA/Anaconda3-2023.03-python-3.9` (Sarıyer era). This template doesn't need them |
| Containers | Not documented on the wiki: check `which apptainer singularity` |
| Oversubscription | UHeM emails you if a job runs more threads than cores. Keep `OMP_NUM_THREADS=1` (set in `env.sh`) |

```bash
# connect (UHeM VPN up)
ssh <user>@altay.uhem.itu.edu.tr
projelerim                                   # your project name(s) -> use as -A
module avail 2>&1 | grep -iE "cuda|python|anaconda|apptainer|singularity"
sinfo -s ; bosmakinalar

cd /ari/users/$USER && git clone https://github.com/TahaK/slurm-lightning && cd slurm-lightning
bash scripts/uhem/setup_env.sh               # uv venv + CIFAR-10, on the login node
sbatch -A <project> scripts/uhem/sanity.sbatch
sbatch -A <project> -N 2 scripts/uhem/train.sbatch
```

Open questions to settle on the first login (please report back in the repo's issues):

1. Does Altay accept `--ntasks-per-node=1 --cpus-per-task=64` on `a100q`, or must the request be
   written as `-n 64` per node? If the latter, use `#SBATCH -n 64` and launch with
   `srun --ntasks-per-node=1 --cpus-per-task=64 ...`. In that case pass
   `--trainer.devices=1` explicitly, since `$SLURM_NTASKS_PER_NODE` would be 64.
2. Is `--gres=gpu:1` required, or implied by the partition?
3. Is there internet on compute nodes, and is `apptainer` installed?
4. Does NCCL pick InfiniBand between a100q nodes (`NCCL_DEBUG=INFO`, see [Chapter 5](05_multinode.ipynb))?

Sources: [Altay user guide](https://wiki.uhem.itu.edu.tr/w/index.php?title=Altay_sistemine_i%C5%9F_vermek),
[Sarıyer guide (still the most complete)](https://wiki.uhem.itu.edu.tr/w/index.php/Sar%C4%B1yer_sistemine_i%C5%9F_vermek),
[login servers](https://wiki.uhem.itu.edu.tr/w/index.php?title=Login_Sunucular%C4%B1na_Eri%C5%9Fim_K%C4%B1lavuzu),
[VPN](https://wiki.uhem.itu.edu.tr/w/index.php?title=VPN_Kullan%C4%B1m_K%C4%B1lavuzu),
[sbatch errors](https://wiki.uhem.itu.edu.tr/w/index.php?title=Sbatch_hata_mesajlar%C4%B1).

## Slurm commands on one card

| Task | Command |
|---|---|
| Submit | `sbatch script.sbatch [args for the script]` |
| Override a header line | `sbatch -N 2 --time=02:00:00 script.sbatch` |
| Your jobs / start estimate | `squeue --me` / `squeue --me --start` |
| Cancel | `scancel <id>`; all yours: `scancel --me` |
| After it ran | `sacct -j <id> --format=JobID,State,ExitCode,Elapsed,MaxRSS,NodeList` |
| Efficiency | `seff <id>` |
| Everything about a job | `scontrol show job <id>` |
| Partitions and nodes | `sinfo -s`, `sinfo -p <partition> -N -l` |
| Your accounts and QoS | `sacctmgr show assoc user=$USER format=account,partition,qos` |
| Interactive GPU shell | `srun --job-name=interactive -p <part> -A <acct> -N1 -n1 -c16 --gres=gpu:1 -t 00:30:00 --pty bash` |

| Variable (inside a job) | Meaning |
|---|---|
| `SLURM_JOB_ID`, `SLURM_JOB_NAME` | job id / name |
| `SLURM_NNODES`, `SLURM_JOB_NODELIST` | number of nodes / their names (`kolyoz[07,31]`) |
| `SLURM_NTASKS`, `SLURM_NTASKS_PER_NODE` | world size / processes per node |
| `SLURM_PROCID`, `SLURM_LOCALID`, `SLURM_NODEID` | global rank / local rank / node rank (per task, set by `srun`) |
| `SLURM_CPUS_PER_TASK`, `SLURM_GPUS_ON_NODE` | cores per task / GPUs on this node |
| `SLURM_SUBMIT_DIR` | directory you ran `sbatch` from |
| `SLURM_RESTART_COUNT` | how often this job was requeued |
