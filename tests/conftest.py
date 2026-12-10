import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"


@pytest.fixture
def py_env():
    "Environment for subprocesses: the repo importable, no real Slurm variables leaking in."
    env = {k: v for k, v in os.environ.items() if not k.startswith("SLURM_")}
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT), env.get("PYTHONPATH", "")])
    env["CUDA_VISIBLE_DEVICES"] = ""
    return env


def fit_cmd(root_dir, *extra):
    return [sys.executable, "-m", "slurm_lightning.cli", "fit", "--config", str(CONFIGS / "default.yaml"),
            "--config", str(CONFIGS / "smoke_cpu.yaml"), f"--trainer.default_root_dir={root_dir}", *extra]
