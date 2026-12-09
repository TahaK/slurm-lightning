"""The Turkish edition of the guide: `ship/tr/` mirrors `ship/`, and is published under `/tr/`.

fastship 0.1.31 has no i18n and builds one tree per site, so `ship-docs` builds the English site
(with `ship/tr` excluded) and then runs `build` below as its `post-docs` step.

    python tools/i18n.py build [OUT]           # build ship/tr into OUT/tr (OUT defaults to _docs), add the EN | TR switch
    python tools/i18n.py check                 # code drift and stale translations (tests/test_translations.py runs this)
    python tools/i18n.py stamp ship/tr/X...    # record that a translation matches the current English source
    python tools/i18n.py sync ship/tr/X.ipynb  # copy the code cells (with outputs) from the English notebook

Each Turkish chapter records the English source it was translated from: `en-source`/`en-sha256` in the
front matter of `.md` files, `metadata.translation` in notebooks. `en-sha256` hashes the English cells
(type, source, outputs) or Markdown text, so re-running a notebook without changes doesn't make it stale.
"""
import asyncio
import hashlib
import json
import os
import re
import shutil
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EN_DIR, TR_DIR = ROOT / "ship", ROOT / "ship" / "tr"
TR_ONLY = {"sozluk.md"}  # Turkish pages with no English source
SITE_URL = "https://tahak.github.io/slurm-lightning"


# ---------------------------------------------------------------- source tracking

def chapters(d=None):
    return sorted(p for p in (d or EN_DIR).iterdir() if p.suffix in (".md", ".ipynb") and p.name not in TR_ONLY)


def _cells(path): return json.loads(path.read_text(encoding="utf-8"))["cells"]
def _src(cell): return "".join(cell["source"])


def source_digest(en_path):
    "Short hash of what a translation depends on: the cells of a notebook, or the text of a Markdown file."
    if en_path.suffix == ".ipynb":
        data = json.dumps([(c["cell_type"], _src(c), c.get("outputs", [])) for c in _cells(en_path)],
                          sort_keys=True, ensure_ascii=False)
    else: data = en_path.read_text(encoding="utf-8")
    return hashlib.sha256(data.encode()).hexdigest()[:16]


FM_HASH = re.compile(r"^en-sha256:\s*(\S+)\s*$", re.M)


def recorded_digest(tr_path):
    if tr_path.suffix == ".ipynb":
        return json.loads(tr_path.read_text(encoding="utf-8"))["metadata"].get("translation", {}).get("en_sha256")
    fm = re.match(r"---\n(.*?)\n---\n", tr_path.read_text(encoding="utf-8"), re.S)
    return (m := fm and FM_HASH.search(fm[1])) and m[1]


def stamp(tr_path):
    "Record the current English source digest in `tr_path`."
    tr_path = Path(tr_path).resolve()
    en, digest = EN_DIR / tr_path.name, source_digest(EN_DIR / tr_path.name)
    if tr_path.suffix == ".ipynb":
        nb = json.loads(tr_path.read_text(encoding="utf-8"))
        nb["metadata"]["translation"] = {"lang": "tr", "en_source": f"ship/{en.name}", "en_sha256": digest}
        tr_path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        return
    txt = tr_path.read_text(encoding="utf-8")
    fm = re.match(r"---\n(.*?)\n---\n", txt, re.S)
    if not fm: raise SystemExit(f"{tr_path}: needs YAML front matter")
    meta = re.sub(r"^en-(source|sha256):.*\n?", "", fm[1] + "\n", flags=re.M).rstrip("\n")
    meta += f"\nen-source: ship/{en.name}\nen-sha256: {digest}"
    tr_path.write_text(f"---\n{meta}\n---\n" + txt[fm.end():], encoding="utf-8")


# ---------------------------------------------------------------- code drift

FENCE = re.compile(r"^\s*(`{3,}|~{3,})")


def fenced_blocks(md):
    "Fenced code blocks in Markdown `md`, each with its fence lines and indentation."
    blocks, cur, fence = [], None, ""
    for line in md.splitlines(keepends=True):
        if cur is None:
            if m := FENCE.match(line): cur, fence = [line], m[1]
            continue
        cur.append(line)
        s = line.strip()
        if s and set(s) == {fence[0]} and len(s) >= len(fence):
            blocks.append("".join(cur).rstrip("\n")); cur = None
    if cur is not None: blocks.append("".join(cur).rstrip("\n"))
    return blocks


def code_items(path):
    "Everything in a chapter that must not be translated: code cells (with outputs) and fenced code blocks."
    if path.suffix != ".ipynb": return [("fence", b) for b in fenced_blocks(path.read_text(encoding="utf-8"))]
    res = []
    for c in _cells(path):
        if c["cell_type"] == "code": res.append(("code", _src(c), json.dumps(c.get("outputs", []), sort_keys=True)))
        else: res += [("fence", b) for b in fenced_blocks(_src(c))]
    return res


def _first_diff(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y: return i, x, y
    i = min(len(a), len(b))
    return i, a[i] if i < len(a) else None, b[i] if i < len(b) else None


def _show(item): return "(missing)" if item is None else f"{item[0]}: {item[1][:300]!r}"


def drift(tr_path):
    "Problem description if the code in `tr_path` differs from its English source, else None."
    en = EN_DIR / tr_path.name
    a, b = code_items(en), code_items(tr_path)
    if a == b: return None
    i, x, y = _first_diff(a, b)
    return (f"code differs from ship/{en.name} ({len(a)} code items in EN, {len(b)} in TR); first difference at item {i}:\n"
            f"    EN {_show(x)}\n    TR {_show(y)}")


def stale(tr_path):
    "Problem description if `tr_path` was translated from an older English source, else None."
    have, want = recorded_digest(tr_path), source_digest(EN_DIR / tr_path.name)
    if have == want: return None
    if not have: return "no en-sha256 recorded; translate it, then `python tools/i18n.py stamp` it"
    return (f"stale: ship/{tr_path.name} changed since it was translated (recorded {have}, now {want}). "
            f"Update the translation (`git diff` the English file), then `python tools/i18n.py stamp ship/tr/{tr_path.name}`")


def check():
    "All translation problems, as `{tr file: [problems]}`."
    res = {}
    for en in chapters():
        tr = TR_DIR / en.name
        probs = [p for p in (drift(tr), stale(tr)) if p] if tr.exists() else ["missing translation"]
        if probs: res[f"ship/tr/{en.name}"] = probs
    for tr in chapters(TR_DIR):
        if not (EN_DIR / tr.name).exists(): res[f"ship/tr/{tr.name}"] = ["no English source in ship/"]
    return res


def sync(tr_path):
    "Replace the code cells of a Turkish notebook with those of its English source, in order."
    tr_path = Path(tr_path)
    en_code = [c for c in _cells(EN_DIR / tr_path.name) if c["cell_type"] == "code"]
    nb = json.loads(tr_path.read_text(encoding="utf-8"))
    idx = [i for i, c in enumerate(nb["cells"]) if c["cell_type"] == "code"]
    if len(idx) != len(en_code):
        raise SystemExit(f"{tr_path}: {len(idx)} code cells, English has {len(en_code)}; add or remove cells by hand first")
    for i, c in zip(idx, en_code): nb["cells"][i] = {**c, "id": nb["cells"][i].get("id", c.get("id"))}
    tr_path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


# ---------------------------------------------------------------- site build

# fastship's built-in labels, on Turkish pages
TR_LABELS = {"<summary>Site navigation</summary>": "<summary>Site gezintisi</summary>",
             "<summary>On this page</summary>": "<summary>Bu sayfada</summary>",
             'aria-label="On this page"': 'aria-label="Bu sayfada"',
             "<summary>Menu</summary>": "<summary>Menü</summary>",
             ">View as Markdown<": ">Markdown olarak görüntüle<"}


def _switch(lang, here, other):
    en, tr = (here, other) if lang == "en" else (other, here)
    def a(code, href):
        cur = ' aria-current="true"' if code == lang else ""
        return f'<a href="{href}" lang="{code}" hreflang="{code}"{cur}>{code.upper()}</a>'
    return (f'<span class="lang-switch" role="group" aria-label="Language / Dil">'
            f'{a("en", en)}<span aria-hidden="true">|</span>{a("tr", tr)}</span>')


def localize(out):
    "Add the EN | TR switch and hreflang links to every page, and Turkish labels and `lang` to `out/tr`."
    out, tr = Path(out), Path(out) / "tr"
    en_pages = {p.relative_to(out).as_posix() for p in out.rglob("*.html") if tr not in p.parents}
    tr_pages = {p.relative_to(tr).as_posix() for p in tr.rglob("*.html")}
    for lang, base, pages, other, other_pages in (("en", out, en_pages, tr, tr_pages), ("tr", tr, tr_pages, out, en_pages)):
        for rel in pages:
            path, twin = base / rel, rel if rel in other_pages else "index.html"
            here = os.path.basename(rel)
            href = os.path.relpath(other / twin, path.parent)
            html = path.read_text(encoding="utf-8")
            if 'class="lang-switch"' in html: continue  # already done (an earlier `build` into the same site)
            html = html.replace("<pagefind-modal-trigger", _switch(lang, here, href) + "<pagefind-modal-trigger", 1)
            en_url, tr_url = (f"{SITE_URL}/{rel}", f"{SITE_URL}/tr/{twin}") if lang == "en" else (f"{SITE_URL}/{twin}", f"{SITE_URL}/tr/{rel}")
            alts = "".join(f'<link rel="alternate" hreflang="{l}" href="{u}">' for l, u in (("en", en_url), ("tr", tr_url)))
            html = html.replace("</head>", alts + "\n</head>", 1)
            if lang == "tr":
                html = html.replace("<html>", '<html lang="tr">', 1)
                for k, v in TR_LABELS.items(): html = html.replace(k, v)
            path.write_text(html, encoding="utf-8")


async def _index(site_dir):
    "Pagefind index of one language's pages only (Turkish stemming comes from `<html lang>`)."
    from pagefind.index import IndexConfig, PagefindIndex
    shutil.rmtree(site_dir / "pagefind", ignore_errors=True)
    async with PagefindIndex(config=IndexConfig(root_selector="main", output_path=str(site_dir / "pagefind"))) as idx:
        return await idx.add_directory(str(site_dir))


def build(out=ROOT / "_docs"):
    "Build `ship/tr` into `out/tr` with the English site's settings, overridden by `ship/tr/ship.toml`."
    from fastship.config import snake_keys
    from fastship.site import SiteSource
    out = Path(out).resolve()
    if not (out / "index.html").exists(): raise SystemExit(f"{out} has no English site; run `ship-docs` (this runs as its post-docs step)")
    src = SiteSource(ROOT)
    src.docs = TR_DIR  # same project and notebook processing as the English site, other content directory
    settings = snake_keys(tomllib.loads((TR_DIR / "ship.toml").read_text(encoding="utf-8")))
    site = src.read(exclude=[], **settings)
    if miss := site.build(out / "tr"): print("Turkish site, unresolved links:", miss)
    for name in settings.get("css", []) if isinstance(settings.get("css"), list) else [settings.get("css")]:
        if name and not (out / "tr" / name).exists(): shutil.copy2(EN_DIR / name, out / "tr" / name)
    (out / "tr" / "robots.txt").unlink(missing_ok=True)  # only the site root's robots.txt counts
    localize(out)
    asyncio.run(_index(out / "tr"))
    print(f"Turkish site: {len(list((out / 'tr').glob('*.html')))} pages in {out / 'tr'}")


def main(argv):
    cmd, args = (argv[0] if argv else "help"), argv[1:]
    if cmd == "build": build(*(Path(a) for a in args[:1]))
    elif cmd == "check":
        if probs := check():
            for f, ps in probs.items(): print(f"{f}:\n  " + "\n  ".join(ps))
            raise SystemExit(1)
        print(f"{len(chapters())} Turkish chapters match their English sources")
    elif cmd == "stamp":
        for a in args: stamp(a)
    elif cmd == "sync":
        for a in args: sync(a)
    else: print(__doc__)


if __name__ == "__main__": main(sys.argv[1:])
