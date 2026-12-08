"""SIGUSR1 -> Lightning saves hpc_ckpt_N.ckpt and asks Slurm to requeue; the requeued job resumes from it."""
import os
import signal
import subprocess
import time

from slurm_lightning.fake_srun import fake_slurm_env
from conftest import fit_cmd


def _wait_for(pred, timeout=120):
    end = time.time() + timeout
    while time.time() < end:
        if pred(): return True
        time.sleep(0.5)
    return False


def test_sigusr1_saves_hpc_ckpt_and_resumes(tmp_path, py_env):
    # A stand-in `scontrol` that just records how Lightning called it.
    bindir = tmp_path / "bin"; bindir.mkdir()
    log = tmp_path / "scontrol.log"
    (bindir / "scontrol").write_text(f'#!/bin/sh\necho "$@" >> {log}\n')
    (bindir / "scontrol").chmod(0o755)
    env = {**py_env, **fake_slurm_env(0, nodes=1, ntasks_per_node=1, job_id=777001, port=29511),
           "PATH": f"{bindir}{os.pathsep}{py_env['PATH']}"}
    root = tmp_path / "runs" / "job-777001"

    # 1st "allocation": a long run that we signal once it has started training.
    p = subprocess.Popen(fit_cmd(root, "--trainer.max_epochs=10000"), env=env, cwd=tmp_path,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        assert _wait_for(lambda: (root / "checkpoints" / "last.ckpt").exists()), "training never started"
        p.send_signal(signal.SIGUSR1)
        assert _wait_for(lambda: list(root.glob("hpc_ckpt_*.ckpt"))), "no hpc checkpoint written"
        assert _wait_for(lambda: log.exists() and log.read_text().strip())
    finally:
        p.terminate(); out = p.communicate(timeout=60)[0]
    assert log.read_text().split() == ["requeue", "777001"], out[-3000:]

    # 2nd "allocation" with the same job id: no --ckpt_path, Lightning finds hpc_ckpt_1.ckpt by itself.
    import torch
    saved_epoch = torch.load(next(root.glob("hpc_ckpt_*.ckpt")), weights_only=False)["epoch"]
    r = subprocess.run(fit_cmd(root, f"--trainer.max_epochs={saved_epoch + 2}"), env=env, cwd=tmp_path,
                       capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    assert "hpc_ckpt_1.ckpt" in r.stdout + r.stderr
