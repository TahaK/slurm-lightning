"""The chapters store their cell outputs. These checks keep them honest."""
import contextlib
import io
import json
import re

import pytest

from slurm_lightning.nbutils import show_file
from conftest import ROOT

NOTEBOOKS = sorted((ROOT / "ship").glob("*.ipynb"))


def _cells(nb_path):
    return [c for c in json.loads(nb_path.read_text())["cells"] if c["cell_type"] == "code"]


def _stdout(cell):
    return "".join("".join(o.get("text", "")) for o in cell["outputs"] if o.get("name") == "stdout")


@pytest.mark.parametrize("nb", NOTEBOOKS, ids=lambda p: p.name)
def test_included_files_are_current(nb):
    "Rendered `show_file(...)` outputs must match the file today. Fix: `ship-test ship/<nb> --save`."
    for cell in _cells(nb):
        src = "".join(cell["source"])
        if m := re.search(r"^show_file\((.*)\)\s*$", src, re.M):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf): eval(f"show_file({m[1]})")
            assert _stdout(cell) == buf.getvalue(), f"{nb.name}: stale output for show_file({m[1]})"


@pytest.mark.parametrize("nb", NOTEBOOKS, ids=lambda p: p.name)
def test_outputs_saved_and_clean(nb):
    cells = _cells(nb)
    assert any(c["outputs"] for c in cells), f"{nb.name} has no saved outputs; run `ship-test ship/{nb.name} --save`"
    for c in cells:
        for o in c["outputs"]:
            text = "".join(o.get("text", "")) + json.dumps(o.get("data", {}))
            assert not re.search(r"/home/\w|/Users/\w", text), f"{nb.name}: local path in an output"
            assert o.get("output_type") != "error", f"{nb.name}: saved an error output"
