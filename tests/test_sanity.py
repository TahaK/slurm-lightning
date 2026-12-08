import sys
import subprocess

from conftest import ROOT


def test_sanity_check_without_slurm(py_env):
    "Outside Slurm the check still runs as a 1-process world (useful on a laptop or login node)."
    r = subprocess.run([sys.executable, "-m", "slurm_lightning.sanity_check"], env={**py_env, "MASTER_PORT": "29533"},
                       cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "SANITY CHECK PASSED: 1 ranks" in r.stdout
    assert "env=LightningEnvironment" in r.stdout
