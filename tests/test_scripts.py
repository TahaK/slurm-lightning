"""Checks for the shell side: syntax, #SBATCH headers, and the real sbatch scripts run end-to-end
on CPU through stub `srun`/`scancel`/`scontrol` commands (srun -> slurm_lightning.fake_srun)."""
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from conftest import ROOT

SCRIPTS = ROOT / "scripts"
SBATCH = sorted(SCRIPTS.glob("*/*.sbatch"))
SHELL = sorted(SCRIPTS.glob("*/*.sh"))


def sbatch_opts(path: Path) -> dict[str, str]:
    "Parse `#SBATCH --key=value  # comment` lines into a dict."
    opts = {}
    for line in path.read_text().splitlines():
        if m := re.match(r"#SBATCH\s+--([\w-]+)(?:=(\S+))?", line): opts[m[1]] = m[2] or ""
    return opts


@pytest.mark.parametrize("path", SBATCH + SHELL, ids=lambda p: str(p.relative_to(SCRIPTS)))
def test_bash_syntax(path):
    subprocess.run(["bash", "-n", str(path)], check=True)


@pytest.mark.parametrize("path", SBATCH, ids=lambda p: str(p.relative_to(SCRIPTS)))
def test_sbatch_headers(path):
    o = sbatch_opts(path)
    gpus = int(o["gres"].split(":")[-1])
    # Lightning needs exactly one task per GPU (devices == --ntasks-per-node).
    assert int(o["ntasks-per-node"]) == gpus
    assert {"account", "partition", "nodes", "time", "output", "cpus-per-task"} <= o.keys()
    assert "ntasks" not in o, "use --ntasks-per-node; Lightning rejects a bare --ntasks"
    cluster = path.parent.name
    if cluster == "truba":
        assert o["partition"] == "kolyoz-cuda" and o["constraint"] in ("H100", "H200")
        assert int(o["cpus-per-task"]) == 16  # TRUBA: 16 cores per GPU, one GPU per task
    if cluster == "uhem":
        assert o["partition"] in ("a100q", "a100x4q")
    text = path.read_text()
    assert "srun --kill-on-bad-exit=1" in text
    if path.stem == "train":
        assert o["signal"].startswith("B:USR1@") and "requeue" in o
        assert '--trainer.num_nodes="$SLURM_NNODES"' in text and '--trainer.devices="$SLURM_NTASKS_PER_NODE"' in text


def signal_fake_srun(sig: str, cwd: Path | None = None, everything: bool = False):
    """Send SIG<sig> to running fake_srun processes (a portable `pkill -f`), limited to those whose working
    directory is `cwd` (one fake job; other tests and notebooks may run their own at the same time).
    With `everything`, signal every process in `cwd`, tasks included."""
    for d in Path("/proc").glob("[0-9]*"):
        try:
            hit = ((cwd is None or Path(os.readlink(d / "cwd")) == Path(cwd).resolve())
                   and (everything or b"slurm_lightning.fake_srun" in (d / "cmdline").read_bytes()))
        except OSError: continue
        if hit and int(d.name) != os.getpid():
            try: os.kill(int(d.name), getattr(signal, f"SIG{sig}"))
            except ProcessLookupError: pass


def _sandbox(tmp_path: Path, job_id: int, nodes: int, tpn: int) -> dict:
    "A fake submit dir + PATH with stub srun/scancel/scontrol, and the env a batch script would see."
    sub = tmp_path / "submit"; sub.mkdir(exist_ok=True)
    for d in ("scripts", "configs", "slurm_lightning"):
        if not (sub / d).exists(): (sub / d).symlink_to(ROOT / d)
    bindir = tmp_path / "bin"; bindir.mkdir(exist_ok=True)
    py = sys.executable
    stubs = {
        # srun [--options] cmd...  ->  fake_srun with the job's layout
        "srun": f'#!/bin/bash\nwhile [[ "$1" == --* ]]; do shift; done\n'
                f'exec {py} -m slurm_lightning.fake_srun --nodes "$SLURM_NNODES" '
                f'--ntasks-per-node "$SLURM_NTASKS_PER_NODE" -- "$@"\n',
        # scancel --signal=USR1 JOB  ->  signal fake srun, which forwards it to the tasks
        "scancel": f'#!/bin/bash\nexec {py} {Path(__file__).resolve()} "${{1#--signal=}}" "$SLURM_SUBMIT_DIR"\n',
        "scontrol": f'#!/bin/bash\necho "$@" >> {tmp_path}/scontrol.log\n',
    }
    for name, body in stubs.items():
        (bindir / name).write_text(body); (bindir / name).chmod(0o755)
    venv = tmp_path / "venv" / "bin"; venv.mkdir(parents=True, exist_ok=True)
    (venv / "python").write_text(f'#!/bin/sh\nexec {py} "$@"\n'); (venv / "python").chmod(0o755)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("SLURM_", "SL_"))}
    env.update(PATH=f"{bindir}{os.pathsep}{env['PATH']}", CUDA_VISIBLE_DEVICES="",
               SLURM_JOB_ID=str(job_id), SLURM_JOB_NAME="sl-test", SLURM_NNODES=str(nodes),
               SLURM_NTASKS_PER_NODE=str(tpn), SLURM_CPUS_PER_TASK="4", SLURM_SUBMIT_DIR=str(sub),
               SL_ENV_MODE="venv", SL_VENV=str(tmp_path / "venv"), SL_SCRATCH=str(tmp_path / "scratch"))
    return env


@pytest.mark.parametrize("cluster", ["truba", "uhem"])
def test_sanity_sbatch_runs_two_nodes(tmp_path, cluster):
    env = _sandbox(tmp_path, job_id=81001, nodes=2, tpn=1)
    r = subprocess.run(["bash", str(SCRIPTS / cluster / "sanity.sbatch")], env=env, cwd=tmp_path,
                       capture_output=True, text=True, timeout=180)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    assert "SANITY CHECK PASSED: 2 ranks" in r.stdout
    assert "=== nodes=2" in r.stdout


SMOKE = ["--config", "configs/smoke_cpu.yaml", "--trainer.accelerator=cpu"]


def test_train_sbatch_requeue_cycle(tmp_path):
    "USR1 to the batch shell -> ranks write hpc_ckpt -> requeue -> same job id resumes from it."
    job = 81234
    # One task: this tests the batch-shell trap. Multi-rank DDP is covered in test_slurm_ddp.py. With two
    # CPU ranks on a busy CI runner, the signal can reach the ranks at different moments, and the
    # collective checkpoint save then deadlocks against a gradient all-reduce. That made the test flaky.
    env = _sandbox(tmp_path, job_id=job, nodes=1, tpn=1)
    run_dir = tmp_path / "submit" / "runs" / f"sl-test-{job}"
    script = str(SCRIPTS / "truba" / "train.sbatch")
    log = tmp_path / "scontrol.log"
    p = subprocess.Popen(["bash", script, *SMOKE, "--trainer.max_epochs=10000"], env=env, cwd=tmp_path,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        end = time.time() + 180
        while not (run_dir / "checkpoints" / "last.ckpt").exists():
            assert time.time() < end and p.poll() is None, "training never started"
            time.sleep(0.5)
        p.send_signal(signal.SIGUSR1)  # what `#SBATCH --signal=B:USR1@120` does near the time limit
        end = time.time() + 300  # generous: CI runs this next to the notebooks on a few cores
        # Lightning (rank 0) and the batch shell both ask for a requeue.
        while not (log.exists() and log.read_text().count("requeue") >= 2):
            if time.time() > end: break
            time.sleep(0.5)
    finally:
        # The stub scontrol doesn't end the job like a real requeue does, so stop it ourselves.
        signal_fake_srun("KILL", cwd=tmp_path / "submit", everything=True)
        out = p.communicate(timeout=60)[0]
    assert log.exists() and log.read_text().count("requeue") >= 2, "no requeue requested:\n" + out[-4000:]
    assert set(log.read_text().split()) == {"requeue", str(job)}, out[-3000:]
    assert list(run_dir.glob("hpc_ckpt_*.ckpt")), out[-3000:]

    import torch
    epoch = torch.load(next(run_dir.glob("hpc_ckpt_*.ckpt")), weights_only=False)["epoch"]
    r = subprocess.run(["bash", script, *SMOKE, f"--trainer.max_epochs={epoch + 2}"], env=env, cwd=tmp_path,
                       capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    assert "hpc_ckpt_1.ckpt" in r.stdout + r.stderr


if __name__ == "__main__": signal_fake_srun(sys.argv[1], cwd=sys.argv[2])  # used by the scancel stub
