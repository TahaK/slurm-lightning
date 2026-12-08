# slurm-lightning

A guide and template for running **multi-node PyTorch Lightning (DDP)** jobs on Slurm clusters,
written for the [Autonomous Agents Lab](https://github.com/TahaK) at Boğaziçi University.
It targets **TRUBA** (ARF, `kolyoz-cuda`). Draft scripts for UHeM (Altay) are included but optional and unverified.

📖 **Read the guide: <https://tahak.github.io/slurm-lightning>**

What's in the repo:

| Path | What it is |
|---|---|
| `slurm_lightning/` | Small Lightning 2.x example (`LightningCLI`), `sanity_check.py`, `fake_srun.py` |
| `configs/` | YAML configs: GPU default, CPU smoke test, short GPU run, W&B offline |
| `scripts/truba/`, `scripts/uhem/` | `setup_env.sh`, `env.sh` and `sbatch` templates for each cluster |
| `ship/` | The guide's chapters (built with [fastship](https://ship.fast.ai)) |
| `tests/` | CPU tests, including multi-process DDP through Lightning's `SLURMEnvironment` |
| `docs/VERIFY.md` | Steps for checking the scripts on a real cluster |

Quick local check (CPU, no cluster needed):

```sh
pip install -e ".[dev]"
pytest
python -m slurm_lightning.fake_srun --nodes 2 --ntasks-per-node 1 -- python -m slurm_lightning.sanity_check
```
