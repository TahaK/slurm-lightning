"""Run real multi-process DDP (gloo, CPU) through Lightning's SLURMEnvironment, using fake srun variables."""
import sys

import pytest

from slurm_lightning.fake_srun import fake_slurm_env, fake_srun
from conftest import ROOT, fit_cmd


def test_fake_env_layout():
    envs = [fake_slurm_env(i, nodes=2, ntasks_per_node=2) for i in range(4)]
    assert [(e["SLURM_NODEID"], e["SLURM_LOCALID"]) for e in envs] == [("0", "0"), ("0", "1"), ("1", "0"), ("1", "1")]
    assert {e["SLURM_NTASKS"] for e in envs} == {"4"}


def test_lightning_reads_fake_env(monkeypatch):
    from lightning.fabric.plugins.environments import SLURMEnvironment
    for k, v in fake_slurm_env(3, nodes=2, ntasks_per_node=2, job_id=123456).items(): monkeypatch.setenv(k, v)
    monkeypatch.delenv("MASTER_PORT", raising=False)
    assert SLURMEnvironment.detect()
    env = SLURMEnvironment()
    assert (env.world_size(), env.global_rank(), env.local_rank(), env.node_rank()) == (4, 3, 1, 1)
    assert env.main_port == 15000 + 3456  # Lightning derives the port from the last 4 digits of the job id
    with pytest.raises(ValueError, match="ntasks-per-node"): env.validate_settings(num_devices=1, num_nodes=2)


def test_sanity_check_two_nodes(py_env):
    res = fake_srun([sys.executable, "-m", "slurm_lightning.sanity_check"], nodes=2, ntasks_per_node=1,
                    cwd=str(ROOT), extra_env=py_env, timeout=120)
    out = "\n".join(r.output for r in res)
    assert all(r.returncode == 0 for r in res), out
    assert "SANITY CHECK PASSED: 2 ranks" in out
    assert out.count("all_reduce sum=3 expected=3 -> OK") == 2
    assert "env=SLURMEnvironment" in out


@pytest.mark.parametrize("nodes,tpn", [(1, 2), (2, 1)])
def test_ddp_fit_through_slurm_env(tmp_path, py_env, nodes, tpn):
    cmd = fit_cmd(tmp_path / "run", "--trainer.accelerator=cpu", f"--trainer.num_nodes={nodes}", f"--trainer.devices={tpn}")
    res = fake_srun(cmd, nodes=nodes, ntasks_per_node=tpn, cwd=str(tmp_path), extra_env=py_env, timeout=300)
    out = "\n".join(r.output for r in res)
    assert all(r.returncode == 0 for r in res), out[-4000:]
    for rank in range(2):
        assert f"[rank {rank}/2]" in out and f"GLOBAL_RANK: {rank}, MEMBER: {rank + 1}/2" in out
    assert out.count("env=SLURMEnvironment") == 2
    assert (tmp_path / "run" / "checkpoints" / "last.ckpt").is_file()


def test_mismatched_devices_fails_fast(tmp_path, py_env):
    "devices must equal --ntasks-per-node; Lightning refuses to start otherwise."
    cmd = fit_cmd(tmp_path / "run", "--trainer.accelerator=cpu", "--trainer.devices=1")
    res = fake_srun(cmd, nodes=1, ntasks_per_node=2, cwd=str(tmp_path), extra_env=py_env, timeout=120)
    assert all(r.returncode != 0 for r in res)
    assert "HINT: Set `devices=2`" in res[0].output
