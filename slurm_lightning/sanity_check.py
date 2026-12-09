"""Check a Slurm allocation before you spend GPU hours on training.

Launch it exactly like training (`srun python -m slurm_lightning.sanity_check`, or `sl-sanity`).
Every rank prints its host, ranks, GPU and package versions. Then all ranks join one process group
through Lightning's own `SLURMEnvironment`, the same code path the Trainer uses, and all-reduce
`rank + 1`. With N ranks the sum must be N(N+1)/2. If it isn't, or the job hangs here, training
would have failed the same way.
"""
import os
import platform
import socket
import sys
from datetime import timedelta

import torch
import torch.distributed as dist
from lightning.fabric.plugins.environments import LightningEnvironment, SLURMEnvironment

__all__ = ["slurm_vars", "get_environment", "versions", "gpu_info", "run", "main"]

SLURM_KEYS = ("SLURM_JOB_ID", "SLURM_JOB_NAME", "SLURM_NNODES", "SLURM_NTASKS", "SLURM_NTASKS_PER_NODE",
              "SLURM_PROCID", "SLURM_LOCALID", "SLURM_NODEID", "SLURM_NODELIST", "SLURM_CPUS_PER_TASK",
              "SLURM_GPUS_ON_NODE", "CUDA_VISIBLE_DEVICES")


def slurm_vars() -> dict[str, str]:
    "The Slurm variables Lightning reads, as seen by this process."
    return {k: os.environ[k] for k in SLURM_KEYS if k in os.environ}


def get_environment():
    "`SLURMEnvironment` when launched by `srun` (what the Trainer would pick), else a single-process fallback."
    return SLURMEnvironment() if SLURMEnvironment.detect() else LightningEnvironment()


def versions() -> dict[str, str]:
    import lightning, torchvision
    import slurm_lightning
    return {"python": platform.python_version(), "torch": torch.__version__, "torch.cuda": str(torch.version.cuda),
            "nccl": ".".join(map(str, torch.cuda.nccl.version())) if torch.cuda.is_available() else "-",
            "lightning": lightning.__version__, "torchvision": torchvision.__version__,
            "slurm_lightning": slurm_lightning.__version__}


def gpu_info(local_rank: int) -> str:
    if not torch.cuda.is_available(): return "none (CPU only)"
    n = torch.cuda.device_count()
    # Slurm usually restricts CUDA_VISIBLE_DEVICES to the GPUs of this job, so index by local rank.
    idx = local_rank % n
    p = torch.cuda.get_device_properties(idx)
    return f"cuda:{idx} {p.name} {p.total_memory / 2**30:.0f}GiB (visible: {n})"


def run(timeout_s: int = 300) -> bool:
    "Print the report for this rank and run the all-reduce. Returns `True` when the sum matches."
    env = get_environment()
    rank, local_rank, world = env.global_rank(), env.local_rank(), env.world_size()
    tag = f"[rank {rank}/{world}]"
    print(f"{tag} host={socket.gethostname()} node_rank={env.node_rank()} local_rank={local_rank} "
          f"env={type(env).__name__} gpu={gpu_info(local_rank)}", flush=True)
    if rank == 0:
        print(f"{tag} versions: {versions()}", flush=True)
        print(f"{tag} slurm: {slurm_vars()}", flush=True)
    use_cuda = torch.cuda.is_available()
    if use_cuda: torch.cuda.set_device(local_rank % torch.cuda.device_count())
    backend = "nccl" if use_cuda else "gloo"
    # Same rendezvous the Trainer uses: MASTER_ADDR = first host in SLURM_NODELIST, port from the job id.
    addr, port = env.main_address, env.main_port
    if rank == 0: print(f"{tag} init_process_group backend={backend} MASTER_ADDR={addr} MASTER_PORT={port}", flush=True)
    # device_id binds NCCL to this rank's GPU (and stops barrier() from warning about guessing it).
    dev = torch.device("cuda", torch.cuda.current_device()) if use_cuda else None
    dist.init_process_group(backend, init_method=f"tcp://{addr}:{port}", rank=rank, world_size=world,
                            timeout=timedelta(seconds=timeout_s), device_id=dev)
    try:
        t = torch.tensor([rank + 1.0], device=f"cuda:{torch.cuda.current_device()}" if use_cuda else "cpu")
        dist.all_reduce(t)
        got, want = int(t.item()), world * (world + 1) // 2
        ok = got == want
        print(f"{tag} all_reduce sum={got} expected={want} -> {'OK' if ok else 'MISMATCH'}", flush=True)
        dist.barrier()
    finally:
        dist.destroy_process_group()
    if rank == 0 and ok: print(f"SANITY CHECK PASSED: {world} ranks", flush=True)
    return ok


def main():
    sys.exit(0 if run(int(os.environ.get("SL_SANITY_TIMEOUT", "300"))) else 1)


if __name__ == "__main__": main()
