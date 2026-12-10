"""Small helpers for the guide's notebooks."""
from pathlib import Path

__all__ = ["repo_root", "show_file"]

_LANGS = {".sh": "bash", ".sbatch": "bash", ".py": "python", ".yaml": "yaml", ".def": "singularity"}


def repo_root() -> Path:
    "The repository root (the directory that contains `pyproject.toml`)."
    return Path(__file__).resolve().parents[1]


def show_file(path: str, lang: str | None = None, start: str | None = None, end: str | None = None) -> None:
    """Print a repo file as a fenced code block. Use it in a cell marked `#| output: asis`, so the guide
    always shows the real script instead of a copy that can drift. `start`/`end` cut out a section:
    from the first line containing `start` up to, but not including, the next line containing `end`."""
    p = repo_root() / path
    lines = p.read_text().rstrip("\n").split("\n")
    if start: lines = lines[next(i for i, l in enumerate(lines) if start in l):]
    if end: lines = lines[:next((i for i, l in enumerate(lines) if i and end in l), len(lines))]
    lang = lang or _LANGS.get(p.suffix, "")
    print(f"`{path}`\n\n```{lang}\n" + "\n".join(lines) + "\n```")
