"""The Turkish chapters in ship/tr must keep the English code, and say which English version they translate.

How to fix a failure: see "Translations" in README.md.
"""
import importlib.util
import json

import pytest

from conftest import ROOT

_spec = importlib.util.spec_from_file_location("i18n", ROOT / "tools" / "i18n.py")
i18n = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(i18n)

CHAPTERS = i18n.chapters()


def test_every_chapter_is_translated():
    missing = [p.name for p in CHAPTERS if not (i18n.TR_DIR / p.name).exists()]
    extra = [p.name for p in i18n.chapters(i18n.TR_DIR) if not (i18n.EN_DIR / p.name).exists()]
    assert not missing, f"no Turkish version in ship/tr: {missing}"
    assert not extra, f"Turkish chapters without an English source: {extra}"


@pytest.mark.parametrize("en", CHAPTERS, ids=lambda p: p.name)
def test_code_matches_english(en):
    "Code cells (with outputs) and fenced code blocks are byte-identical to ship/. Fix: copy them from the English file."
    assert (problem := i18n.drift(i18n.TR_DIR / en.name)) is None, problem


@pytest.mark.parametrize("en", CHAPTERS, ids=lambda p: p.name)
def test_translation_not_stale(en):
    "The English source hasn't changed since translation. Fix: update the prose, then `python tools/i18n.py stamp`."
    assert (problem := i18n.stale(i18n.TR_DIR / en.name)) is None, problem


@pytest.mark.parametrize("nb", [p for p in CHAPTERS if p.suffix == ".ipynb"], ids=lambda p: p.name)
def test_notebooks_have_same_cell_layout(nb):
    "Same cells in the same order, so `tools/i18n.py sync` can copy code cells across."
    types = lambda p: [c["cell_type"] for c in json.loads(p.read_text())["cells"]]
    assert types(i18n.TR_DIR / nb.name) == types(nb)


def test_fenced_blocks():
    md = "a\n```bash\necho 1\n```\n\n  ~~~~text\n  x\n  ```\n  ~~~~\nend\n````\nopen"
    assert i18n.fenced_blocks(md) == ["```bash\necho 1\n```", "  ~~~~text\n  x\n  ```\n  ~~~~", "````\nopen"]


def test_drift_and_stale_are_detected(tmp_path, monkeypatch):
    en, tr = tmp_path / "en", tmp_path / "en" / "tr"
    tr.mkdir(parents=True)
    (en / "01_x.md").write_text("---\ntitle: X\n---\nHello\n```bash\nsbatch job.sbatch\n```\n")
    (tr / "01_x.md").write_text("---\ntitle: X\n---\nMerhaba\n```bash\nsbatch job.sbatch\n```\n")
    monkeypatch.setattr(i18n, "EN_DIR", en)
    monkeypatch.setattr(i18n, "TR_DIR", tr)
    assert i18n.drift(tr / "01_x.md") is None
    assert "no en-sha256" in i18n.stale(tr / "01_x.md")
    i18n.stamp(tr / "01_x.md")
    assert i18n.check() == {}
    assert "en-source: ship/01_x.md" in (tr / "01_x.md").read_text()
    (en / "01_x.md").write_text((en / "01_x.md").read_text().replace("Hello", "Hello there"))
    assert "stale" in i18n.stale(tr / "01_x.md") and i18n.drift(tr / "01_x.md") is None
    (tr / "01_x.md").write_text((tr / "01_x.md").read_text().replace("job.sbatch", "is.sbatch"))
    assert "first difference at item 0" in i18n.drift(tr / "01_x.md")
