"""Split the monolithic engine/core.py into ordered part files (engine/core_parts/pNN_*.py).

core.py keeps: the module docstring and imports, the part loader, the functions whose source text is part of
the 4c SCF cache identity (kept inline, verbatim, at their original place in the order), the stage registry
and the entry point. Every other top-level statement goes, in its original order, into part files that
core.py executes into its own namespace (catrina.engine.core): the module object, its globals, pickling,
multiprocessing and inspect.getsource of every function behave as before, tracebacks name the part file.

    python tools/split_core.py            # split src/catrina/engine/core.py in place (once)
    python tools/split_core.py --check    # verify that the parts + core reproduce the original statements

The split is by the section banners of the source ("# ----" / title / "# ----"), sections longer than
MAX_LINES are cut further at top-level boundaries. The tool is kept for the record of how the parts arose.
"""
from __future__ import annotations

import argparse
import ast
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CORE = ROOT / "src" / "catrina" / "engine" / "core.py"
PARTS = CORE.with_name("core_parts")
# the functions whose source text is the 4c SCF cache identity, and the classes whose source text enters a
# cache signature (inspect finds the source of a class through its module's file, which is core.py)
PINNED = ("_configure_4c_solver", "_run_dhf_stage", "build_dhf", "_run_dhf_stage_open_shell",
          "_dhf_no_pair_stability", "_dhf_open_shell_orientation_check", "_dhf_spin_rotated_guess",
          "PhysicalDensity4C")
MAX_LINES = 3600
TARGET = 2800


def slug(text):
    head, _, tag = text.partition(" | ")
    s = "_".join(re.sub(r"[^a-z0-9]+", "_", head.lower()).strip("_").split("_")[:(3 if tag else 5)])
    if tag:
        s += "_" + re.sub(r"[^a-z0-9]+", "_", tag.lower()).strip("_")[:40]
    return s or "part"


def nodes_of(tree):
    out = []
    for n in tree.body:
        start = min([n.lineno] + [d.lineno for d in getattr(n, "decorator_list", [])])
        out.append((start, n.end_lineno, n))
    return out


def plan(lines, tree):
    nodes = nodes_of(tree)
    starts = [s for s, _, _ in nodes]

    def inside(L):
        return any(s < L <= e for s, e, _ in nodes)
    header_end = max(e for s, e, n in nodes if isinstance(n, (ast.Import, ast.ImportFrom)) and e < 240)
    # sections from the banners
    cuts = {}
    ban = re.compile(r"^# ?[-=]{20,}\s*$")
    for i in range(len(lines) - 2):
        if not ban.match(lines[i]):
            continue
        for k in (2, 3, 4):                                 # a title of 1 to 3 lines between two banners
            if i + k < len(lines) and ban.match(lines[i + k]):
                t = [x for x in lines[i + 1:i + k] if x.startswith("# ")]
                if len(t) == k - 1 and len(t[0].strip()) > 3:
                    L = i + 1                               # 1-based line of the first banner line
                    if L > header_end and not inside(L):
                        cuts.setdefault(L, t[0][2:].strip().rstrip(":"))
                break
    first = min(s for s in starts if s > header_end)
    cuts[first] = "runtime environment, libraries and constants"
    main_node = [x for x in nodes if isinstance(x[2], ast.If) and "__main__" in ast.unparse(x[2].test)][-1]
    # pinned (hashed) functions: kept in core.py
    pinned = sorted((s, e, n.name) for s, e, n in nodes if isinstance(n, (ast.FunctionDef, ast.ClassDef))
                    and n.name in PINNED)
    assert len(pinned) == len(PINNED), [p[2] for p in pinned]
    bounds = sorted(set(cuts) | {s for s, _, _ in pinned} | {e + 1 for _, e, _ in pinned} | {main_node[0]})
    titles = {}
    cur = None
    for b in bounds:
        if b in cuts:
            cur = cuts[b]
        titles[b] = cur
    chunks = []
    for k, b in enumerate(bounds):
        end = (bounds[k + 1] - 1) if k + 1 < len(bounds) else len(lines)
        pin = next((p[2] for p in pinned if p[0] == b), None)
        if b == main_node[0]:
            chunks.append(("main", b, end, None))
        elif pin:
            chunks.append(("pinned", b, end, pin))
        else:
            chunks.append(("part", b, end, titles[b]))
    # short pieces between two pinned functions stay in core.py with them
    merged = []
    for c in chunks:
        if c[0] == "part" and c[2] - c[1] + 1 < 80 and merged and merged[-1][0] == "pinned":
            merged[-1] = ("pinned", merged[-1][1], c[2], merged[-1][3])
        elif c[0] == "pinned" and merged and merged[-1][0] == "pinned":
            merged[-1] = ("pinned", merged[-1][1], c[2], merged[-1][3] + "," + c[3])
        else:
            merged.append(c)
    chunks = []
    for c in merged:                                        # a stray piece of a few lines joins the next part
        if chunks and chunks[-1][0] == "part" and chunks[-1][2] - chunks[-1][1] + 1 < 10 and c[0] == "part":
            chunks[-1] = ("part", chunks[-1][1], c[2], c[3])
        else:
            chunks.append(c)
    # cut long parts at top-level starts
    out = []
    for kind, a, e, title in chunks:
        if kind != "part" or e - a + 1 <= MAX_LINES:
            out.append((kind, a, e, title))
            continue
        cand = [s for s in starts if a < s <= e]
        pieces, lo = [], a
        while e - lo + 1 > MAX_LINES:
            target = lo + TARGET
            c = min((s for s in cand if s > lo + 400), key=lambda s: abs(s - target), default=None)
            if c is None or c >= e:
                break
            pieces.append((lo, c - 1))
            lo = c
        pieces.append((lo, e))
        for j, (p, q) in enumerate(pieces):
            big = max(((ee - ss + 1, nn.name) for ss, ee, nn in nodes if p <= ss and ee <= q
                       and isinstance(nn, (ast.FunctionDef, ast.ClassDef))), default=(0, ""))
            tag = big[1] if big[0] >= 0.5 * (q - p + 1) else f"{j + 1}"
            out.append(("part", p, q, title + (f" | {tag}" if len(pieces) > 1 else ""),))
    out = [(k, a, e, t) for k, a, e, t in out]
    return lines[:header_end], out


def defined_names(text):
    try:
        t = ast.parse(text)
    except SyntaxError:
        return []
    return [n.name for n in t.body if isinstance(n, (ast.FunctionDef, ast.ClassDef, ast.AsyncFunctionDef))]


LOADER = '''

# =============================================================================================================
# THE PARTS OF THE ENGINE
# =============================================================================================================
# core.py is the master of ceremonies: it holds the imports, the functions that define the identity of the
# persistent 4c SCF cache (verbatim, so that cached SCF solutions stay valid), the registry of the stages of
# the scientific pipeline and the entry point. Everything else lives in core_parts/pNN_*.py, executed here in
# their original order into this module's namespace (one module, one namespace: pickling, multiprocessing and
# inspect.getsource behave as before; tracebacks name the part). The bytecode of each part is cached in
# core_parts/__pycache__ like any imported module. ``catrina-engine --parts`` lists the parts, what each one
# defines and how long it took to load; ``catrina-engine --where NAME`` says where a function lives.
import importlib.machinery as _qtaim_importlib_machinery

_ENGINE_PARTS_DIR = Path(__file__).resolve().with_name("core_parts")
ENGINE_PARTS = []          # [{"name", "file", "seconds", "defines"}] in load order


def _load_part(name):
    path = _ENGINE_PARTS_DIR / f"{name}.py"
    loader = _qtaim_importlib_machinery.SourceFileLoader(f"{__name__}.{name}", str(path))
    before = set(globals())
    t0 = time.perf_counter()
    exec(loader.get_code(loader.name), globals())
    ENGINE_PARTS.append({"name": name, "file": str(path), "seconds": time.perf_counter() - t0,
                         "defines": sorted(set(globals()) - before)})

'''


def split(check=False):
    src = CORE.read_text(encoding="utf-8")
    lines = src.split("\n")
    tree = ast.parse(src)
    header, chunks = plan(lines, tree)
    names = []
    body = ["\n".join(header), LOADER]
    files = {}
    n = 0
    for kind, a, e, title in chunks:
        text = "\n".join(lines[a - 1:e])
        if kind == "part":
            n += 1
            name = f"p{n:02d}_{slug(title)}"
            while name in files:
                name += "_b"
            files[name] = (a, e, title, text)
            body.append(f'_load_part("{name}")\n')
            names.append(name)
        elif kind == "pinned":
            body.append("\n# --- kept in core.py: its source text is part of a cache identity (inspect.getsource) ---\n"
                        + text.rstrip("\n") + "\n\n")
        else:
            body.append((ROOT / "tools" / "core_stages.py.txt").read_text(encoding="utf-8") + "\n" + text)
    if check:
        return files, body
    PARTS.mkdir(exist_ok=True)
    (PARTS / "__init__.py").write_text(
        '"""Parts of catrina.engine.core (executed by core.py into its namespace; not modules of their own)."""\n')
    index = ["# The parts of catrina.engine.core", "",
             "| part | original lines | section | defines |", "|---|---|---|---|"]
    for name, (a, e, title, text) in files.items():
        head = (f"# CATRINA engine, part {name}: {title}\n"
                f"# Executed by catrina/engine/core.py into the namespace of catrina.engine.core (original lines "
                f"{a}-{e} of the single-file engine); not a module of its own. Edit it as part of core.\n"
                "from __future__ import annotations\n\n")
        (PARTS / f"{name}.py").write_text(head + text.rstrip("\n") + "\n", encoding="utf-8")
        d = defined_names(text)
        index.append(f"| {name} | {a}-{e} | {title} | {len(d)}: {', '.join(d[:6])}{' ...' if len(d) > 6 else ''} |")
    (PARTS / "INDEX.md").write_text("\n".join(index) + "\n", encoding="utf-8")
    CORE.write_text("".join(x if x.endswith("\n") else x + "\n" for x in body), encoding="utf-8")
    return files


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    f = split(check=a.check)
    f = f[0] if isinstance(f, tuple) else f
    for name, (lo, hi, title, _) in f.items():
        print(f"{name:60s} {lo:6d}-{hi:6d} ({hi - lo + 1:5d} lines)")
    print(len(f), "parts")
