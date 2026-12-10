"""Imitate `srun` on one machine, so you can test the Slurm code path without a cluster.

`srun` starts `nodes × ntasks_per_node` copies of your command and gives each one a few environment
variables. Lightning's `SLURMEnvironment` reads exactly those variables. `fake_srun` does the same
with local processes: it sets `SLURM_NTASKS`, `SLURM_PROCID`, `SLURM_LOCALID`, `SLURM_NODEID`,
`SLURM_NODELIST`, ... and runs every "node" on localhost. Use the CPU (gloo) backend.

    python -m slurm_lightning.fake_srun --nodes 2 --ntasks-per-node 1 -- \\
        python -m slurm_lightning.sanity_check
"""
import argparse
import os
import random
import signal
import subprocess
import sys
import threading
from dataclasses import dataclass

__all__ = ["fake_slurm_env", "fake_srun", "TaskResult", "main"]


def fake_slurm_env(procid: int, nodes: int, ntasks_per_node: int, job_id: int = 4242,
                   job_name: str = "fake-srun", port: int | None = None) -> dict[str, str]:
    "The variables `srun` would set for global task `procid` (tasks fill node 0 first, like `--distribution=block`)."
    nodeid, localid = divmod(procid, ntasks_per_node)
    env = dict(
        SLURM_JOB_ID=str(job_id), SLURM_JOB_NAME=job_name,
        SLURM_NNODES=str(nodes), SLURM_JOB_NUM_NODES=str(nodes),
        SLURM_NTASKS=str(nodes * ntasks_per_node), SLURM_NTASKS_PER_NODE=str(ntasks_per_node),
        SLURM_PROCID=str(procid), SLURM_LOCALID=str(localid), SLURM_NODEID=str(nodeid),
        # Every "node" is this machine. Lightning takes the first entry as MASTER_ADDR.
        SLURM_NODELIST=",".join(["127.0.0.1"] * nodes), SLURM_CPUS_PER_TASK="1",
    )
    if port is not None: env["MASTER_PORT"] = str(port)
    return env


@dataclass
class TaskResult:
    procid: int
    returncode: int
    output: str


def fake_srun(cmd: list[str], nodes: int = 1, ntasks_per_node: int = 2, timeout: float = 300,
              port: int | None = None, cwd: str | None = None, extra_env: dict | None = None) -> list[TaskResult]:
    "Run `cmd` as `nodes × ntasks_per_node` fake Slurm tasks and collect each task's output."
    port = port or random.randint(20000, 40000)
    base = {**os.environ, **(extra_env or {})}
    # Inside a (fake) batch job, keep its job id/name, as the real srun does.
    job = dict(job_id=int(base.get("SLURM_JOB_ID", 4242)), job_name=base.get("SLURM_JOB_NAME", "fake-srun"))
    # Never inherit a real allocation's variables from the calling shell.
    for k in [k for k in base if k.startswith("SLURM_") or k in ("MASTER_ADDR", "MASTER_PORT")]: del base[k]
    base.setdefault("CUDA_VISIBLE_DEVICES", "")  # gloo on CPU: keep GPUs out of the simulation
    n = nodes * ntasks_per_node
    procs = [subprocess.Popen(cmd, env={**base, **fake_slurm_env(i, nodes, ntasks_per_node, port=port, **job)},
                              cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) for i in range(n)]
    # Like srun, pass SIGUSR1/SIGTERM on to every task (this is how a requeue signal reaches Lightning).
    def forward(signum, _):
        for p in procs:
            if p.poll() is None: p.send_signal(signum)
    main = threading.current_thread() is threading.main_thread()  # signal handlers only work there
    old = {s: signal.signal(s, forward) for s in (signal.SIGUSR1, signal.SIGTERM)} if main else {}
    results = []
    try:
        for i, p in enumerate(procs):
            out, _ = p.communicate(timeout=timeout)
            results.append(TaskResult(i, p.returncode, out))
    finally:
        for s, h in old.items(): signal.signal(s, h)
        for p in procs:
            if p.poll() is None: p.kill()
    return results


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--nodes", "-N", type=int, default=1)
    p.add_argument("--ntasks-per-node", type=int, default=2)
    p.add_argument("--timeout", type=float, default=600)
    p.add_argument("cmd", nargs=argparse.REMAINDER, help="command to run, after `--`")
    a = p.parse_args(argv)
    cmd = a.cmd[1:] if a.cmd[:1] == ["--"] else a.cmd
    if not cmd: p.error("give a command after --")
    res = fake_srun(cmd, a.nodes, a.ntasks_per_node, timeout=a.timeout)
    for r in res:
        for line in r.output.splitlines(): print(f"{r.procid}: {line}")
    sys.exit(max(r.returncode for r in res))


if __name__ == "__main__": main()
