"""Run every worked example of catrina.examples and record its real output for the manual.

    python tools/run_examples.py [--work DIR] [--only id,id] [--force] [--skip-slow]

Each example runs in DIR/<id> (default build/examples). For each one the script writes
docs/generated/examples/<id>.json with the command, return code, wall time, the output lines shown in the
manual (SCF iterations thinned to the first and the last), the first lines of the files listed in ``show``,
and the output files that were produced. tools/make_examples_chapter.py turns these into the manual chapter.
"""
from __future__ import annotations

import argparse
import datetime
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from catrina import examples as X  # noqa: E402

OUT = ROOT / "docs" / "generated" / "examples"
# the manual is set with pdflatex, whose fonts lack the box-drawing and block characters of the logs: the
# programs print their ASCII design (catrina.log_beauty, CATRINA_ASCII=1) for the recorded excerpts
import os  # noqa: E402
os.environ.setdefault("CATRINA_ASCII", "1")
ITER = re.compile(r"(native .* it +\d+ |^\s*it(er)? +\d+ .*E ?=|cycle +\d+ .*E=)")


def excerpt(ex, text, limit=45, folder=None):
    if folder is not None:
        text = text.replace(str(Path(folder).resolve()) + "/", "").replace(str(Path(folder).resolve()), ".")
    lines = [l.rstrip() for l in text.splitlines()
             if l.strip() and not l.startswith("@@CATRINA") and "\x1b[" not in l]
    if ex.keep:
        pats = [re.compile(p) for p in ex.keep]
        sel = [l for l in lines if any(p.search(l) for p in pats)]
    else:
        it = [i for i, l in enumerate(lines) if ITER.search(l)]
        drop = set(it[1:-1])
        sel = []
        for i, l in enumerate(lines):
            if i in drop:
                if i == it[1]:
                    sel.append(f"   ... {len(it) - 2} more SCF iterations ...")
                continue
            sel.append(l)
    sel = [l if len(l) <= 160 else l[:157] + "..." for l in sel]
    if len(sel) > limit:
        sel = sel[:limit - 8] + [f"   ... ({len(sel) - limit + 1} lines omitted) ..."] + sel[-7:]
    return sel


def order(exs):
    done, out = set(), []
    def add(e):
        if e.id in done:
            return
        for n in e.needs:
            add(X.BY_ID[n])
        done.add(e.id); out.append(e)
    for e in exs:
        add(e)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default=str(ROOT / "build" / "examples"))
    ap.add_argument("--only", default="")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--skip-slow", action="store_true")
    ap.add_argument("--reexcerpt", action="store_true", help="rebuild the excerpts from the saved output.log files")
    a = ap.parse_args(argv)
    if a.reexcerpt:
        for rec in OUT.glob("*.json"):
            d = json.loads(rec.read_text())
            log = Path(a.work) / d["id"] / "output.log"
            if log.exists() and d["id"] in X.BY_ID:
                ex = X.BY_ID[d["id"]]
                d["excerpt"] = excerpt(ex, log.read_text(), folder=log.parent)
                d["shown"] = {n: (log.parent / n).read_text().splitlines()[:20] for n in ex.show
                              if (log.parent / n).exists()}
                d["command"] = X.BY_ID[d["id"]].command
                rec.write_text(json.dumps(d, indent=1))
        return 0
    OUT.mkdir(parents=True, exist_ok=True)
    exs = [X.BY_ID[i] for i in a.only.split(",")] if a.only else list(X.EXAMPLES)
    if a.skip_slow:
        exs = [e for e in exs if not e.slow]
    for ex in order(exs):
        rec = OUT / f"{ex.id}.json"
        if rec.exists() and not a.force and json.loads(rec.read_text()).get("returncode") == 0:
            print(f"{ex.id}: recorded, skipped"); continue
        folder = Path(a.work) / ex.id
        before = set(folder.rglob("*")) if folder.exists() else set()
        t0 = time.time()
        rc, text = X.run(ex, folder)
        dt = time.time() - t0
        (folder / "output.log").write_text(text)
        shown = {}
        for name in ex.show:
            f = folder / name
            if f.exists():
                shown[name] = f.read_text().splitlines()[:20]
        produced = sorted(str(p.relative_to(folder)) for p in folder.iterdir()
                          if p.name not in ex.files and p.name != "output.log")
        rec.write_text(json.dumps({"id": ex.id, "command": ex.command, "returncode": rc, "seconds": round(dt, 1),
                                   "date": datetime.date.today().isoformat(), "excerpt": excerpt(ex, text, folder=folder),
                                   "shown": shown, "produced": produced}, indent=1))
        print(f"{ex.id}: rc={rc} {dt:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
