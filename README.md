# slurm-lightning

A guide and template for running **multi-node PyTorch Lightning (DDP)** jobs on Slurm clusters,
written for the [Autonomous Agents Lab](https://github.com/TahaK) at Boğaziçi University.
It targets **TRUBA** (ARF, `kolyoz-cuda`). Draft scripts for UHeM (Altay) are included but optional and unverified.

📖 **Read the guide: <https://tahak.github.io/slurm-lightning>** · Türkçe: <https://tahak.github.io/slurm-lightning/tr/>

What's in the repo:

| Path | What it is |
|---|---|
| `slurm_lightning/` | Small Lightning 2.x example (`LightningCLI`), `sanity_check.py`, `fake_srun.py` |
| `configs/` | YAML configs: GPU default, CPU smoke test, short GPU run, W&B offline |
| `scripts/truba/`, `scripts/uhem/` | `setup_env.sh`, `env.sh` and `sbatch` templates for each cluster |
| `ship/` | The guide's chapters (built with [fastship](https://ship.fast.ai)) |
| `ship/tr/`, `tools/i18n.py` | The Turkish edition of the guide, and the script that builds and checks it |
| `tests/` | CPU tests, including multi-process DDP through Lightning's `SLURMEnvironment` |
| `docs/VERIFY.md` | Steps for checking the scripts on a real cluster |

Quick local check (CPU, no cluster needed):

```sh
pip install -e ".[dev]"
pytest
python -m slurm_lightning.fake_srun --nodes 2 --ntasks-per-node 1 -- python -m slurm_lightning.sanity_check
```

## Translations

The Turkish edition in `ship/tr/` has one file for each chapter in `ship/`, with the same name, plus a
glossary (`sozluk.md`). Only the prose is translated. Code cells (with their outputs), fenced code blocks,
commands and log excerpts are byte-identical to the English chapter, and `tests/test_translations.py`
(part of `ship-test`) fails if they drift. Each Turkish chapter also records a hash of the English
version it was translated from (`en-sha256` in the front matter, `metadata.translation` in notebooks),
so the same test flags a translation as stale when its English chapter changes.

When you change an English chapter:

1. Run `python tools/i18n.py check` to see which Turkish chapters are affected.
2. Copy code changes across unchanged. For notebooks, `python tools/i18n.py sync ship/tr/<nb>` copies all
   code cells and outputs from the English notebook, as long as both have the same cells in the same order.
3. Translate the changed prose (`git diff ship/<chapter>` shows what changed). Follow the terms in
   `ship/tr/sozluk.md`, and give the English term in parentheses the first time it appears in a chapter.
4. Run `python tools/i18n.py stamp ship/tr/<chapter>` to record the new English version, then `ship-test`.

If you can't translate the change yourself, copy the code across (step 2), don't `stamp`, and say in your
PR which chapters need a Turkish speaker. CI stays red on those chapters until someone translates them.

`ship-docs` builds both languages: the English site into `_docs/`, then (its `post-docs` step)
`tools/i18n.py build` builds `ship/tr` into `_docs/tr/` with the settings in `ship/tr/ship.toml`, adds the
EN | TR switch to every page, and gives the Turkish pages `lang="tr"` and their own search index.
