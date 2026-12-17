"""AIMAll-style programs: a driver, a graphical studio and the summary/extraction/integration/utility tools.

AIMAll ships ``aimqb`` (the driver that runs the whole analysis and, by default, opens ``aimstudio`` when it is
done; ``-nogui`` keeps it headless), ``aimstudio`` (the graphical interface), ``aimsum`` (the summary of a finished
calculation), ``aimext`` (critical points), ``aimint`` (atomic integration) and ``aimutil`` (utilities). CATRINA
offers the same family of commands, on top of its own engine:

* ``catrina-qb``      runs ``catrina-engine`` on a file and opens the graphical interface on the results when it
                      is done; ``-nogui`` keeps it headless; with no file it opens the interface. The interface
                      opens only when a graphical display exists (an X11/Wayland session, also through ``ssh -X``);
                      on a machine without one it runs headless and says so;
* ``catrina-studio``  the graphical interface (also ``catrina``); opens result folders and input files;
* ``catrina-sum``     writes the AIMAll-style summary (``<name>.sum``) of a finished run, without recomputing;
* ``catrina-ext``     prints the critical points, bond paths and angles of a finished run;
* ``catrina-int``     prints the atomic integration data (populations, LI/DI, dipoles, ...) of a finished run;
* ``catrina-util``    the conversion/geometry/ORCA-file utilities (``catrina-util convert|geom|gbw|examples ...``).

``catrina-sum``, ``catrina-ext`` and ``catrina-int`` read the artifacts of the run; they do not recompute anything.
"""
from __future__ import annotations

import glob
import os
import subprocess
import sys
from pathlib import Path


def has_display() -> bool:
    """True when a graphical session can be opened from this process (never on a bare ssh/headless login)."""
    if os.environ.get("CATRINA_NO_GUI") == "1":
        return False
    if sys.platform.startswith("linux") or sys.platform.startswith("freebsd"):
        return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
    if sys.platform in ("win32", "darwin"):
        return not (os.environ.get("SSH_CONNECTION") and not os.environ.get("DISPLAY"))
    return bool(os.environ.get("DISPLAY"))


def open_gui(args=()) -> int:
    """Open the graphical interface; returns its exit code (2 when there is no display or Qt is missing)."""
    if not has_display():
        sys.stderr.write("CATRINA: no graphical display found (DISPLAY/WAYLAND_DISPLAY is not set). Use an X11 "
                         "session (for instance ssh -X), or run without the interface (catrina-qb -nogui, "
                         "catrina-engine, catrina-scf).\n")
        return 2
    try:
        from catrina.gui.app import main as gui_main
    except Exception as exc:  # PySide6 missing
        sys.stderr.write(f"CATRINA: the graphical interface cannot be loaded ({type(exc).__name__}: {exc}).\n")
        return 2
    return int(gui_main(["catrina"] + [str(a) for a in args]) or 0)


def studio(argv=None) -> int:
    """``catrina-studio``: the graphical interface."""
    a = list(sys.argv[1:] if argv is None else argv)
    if a and a[0] in ("-h", "--help"):
        print("usage: catrina-studio [input file | results folder ...]\nOpens the graphical interface "
              "(needs a display; run with ssh -X or from the desktop).")
        return 0
    return open_gui(a)


def _newest_artifacts(near: Path, since: float = 0.0, stem: str = "*"):
    c = [Path(p) for p in glob.glob(str(near / f"{glob.escape(stem) if stem != '*' else '*'}_catrina_*_artifacts"))]
    c = [p for p in c if p.is_dir() and p.stat().st_mtime >= since - 2]
    return max(c, key=lambda p: p.stat().st_mtime) if c else None


def qb(argv=None) -> int:
    """``catrina-qb``: run the analysis on a file and open the interface on the result (``-nogui`` to avoid it)."""
    import time
    a = list(sys.argv[1:] if argv is None else argv)
    nogui = False
    rest = []
    for x in a:
        if x in ("-nogui", "--nogui"):
            nogui = True
        else:
            rest.append(x)
    if "-h" in rest or "--help" in rest:
        print("usage: catrina-qb [-nogui] input [catrina-engine options]\n\n"
              "Runs catrina-engine on the input (the same options), writes the .log/.err/.bibtex files and, when\n"
              "the run is done and a graphical display exists, opens the interface on the results.\n"
              "  -nogui   do not open the interface (also CATRINA_NO_GUI=1)\n"
              "With no input, opens the interface. See catrina-engine --help for every analysis option.")
        return 0
    inputs = [x for x in rest if not x.startswith("-")]
    if not inputs:
        return open_gui([])
    if not nogui and not has_display():
        print("CATRINA: no graphical display found: running as -nogui")
        nogui = True
    inp = None
    for x in inputs:
        if Path(x).exists() or x.startswith("smiles:"):
            inp = x
            break
    t0 = time.time()
    rc = subprocess.call([sys.executable, "-c", "from catrina.engine.core import main; main()"] + rest)
    if rc != 0:
        return rc
    if nogui:
        return 0
    near = Path(inp).resolve().parent if inp and not str(inp).startswith("smiles:") else Path.cwd()
    outdir = None
    for i, x in enumerate(rest):
        if x == "--outdir" and i + 1 < len(rest):
            outdir = Path(rest[i + 1])
    art = _newest_artifacts(outdir or near, t0)
    return open_gui([art] if art else [])


# ---------------------------------------------------------------------------------- readers of finished runs
def find_run(path):
    """(artifacts dir, state dir, stem, input) for a path given by the user: an artifacts or state folder, an
    input file, or the stem of the files that a run left."""
    p = Path(path)
    if p.is_file() or not p.exists():
        stem = p.stem if p.suffix else p.name
        base = p.parent if str(p.parent) else Path(".")
        art = _newest_artifacts(base, stem=stem)
        if art is None:
            raise FileNotFoundError(f"no CATRINA results for '{stem}' next to {path} (a {stem}_catrina_*_artifacts folder)")
        inp = p if p.is_file() else None
        return art, None, stem, inp
    if (p / "molecular_graph.json").exists():
        return p.parent, p, p.parent.name.split("_catrina_")[0], None
    if p.name.endswith("_artifacts") or any(p.glob("qtaim_*")):
        return p, None, p.name.split("_catrina_")[0], None
    art = _newest_artifacts(p)
    if art is None:
        raise FileNotFoundError(f"no CATRINA results in {path}")
    return art, None, art.name.split("_catrina_")[0], None


def _states(art: Path):
    from catrina.results import find_state_dirs
    return find_state_dirs(art)


def _summary_lines(path, only=None, state=None):
    from catrina import aim_summary as AS
    from catrina import engine_report as ER
    import catrina
    art, sd, stem, _ = find_run(path)
    rows = ER._parse_log(art / f"{stem}_execution.log") or ER._parse_log(next(iter(art.glob("*_execution.log")), None))
    energy = ER.final_energy(rows)
    states = [sd] if sd else _states(art)
    if state:
        states = [s for s in states if state in s.name] or states
    if not states:
        raise FileNotFoundError(f"{art} holds no QTAIM state (qtaim_*/molecular_graph.json)")
    text = " ".join(r[2] for r in rows).upper()
    feats = {"dcb": "BREIT" in text or "TRANSVERSE" in text}
    out = []
    for s in states:
        if len(states) > 1:
            out += ["=" * 100, f"STATE {s.name}", "=" * 100, ""]
        out += AS.build(art, s, stem, rows=rows, energy=energy, features=feats, version=catrina.__version__,
                        program="CATRINA", only=only)
    return out, art, stem


def _reader(argv, prog, only, what, write=False):
    import argparse
    ap = argparse.ArgumentParser(prog=prog, description=what)
    ap.add_argument("path", help="results folder (*_artifacts or qtaim_* state), input file or run name")
    ap.add_argument("-o", "--output", help="output file" + (" (default: <name>.sum next to the artifacts)" if write else ""))
    ap.add_argument("--state", help="only the state whose folder name contains this text")
    ap.add_argument("--stdout", action="store_true", help="print instead of writing a file")
    ns = ap.parse_args(argv)
    try:
        lines, art, stem = _summary_lines(ns.path, only, ns.state)
    except Exception as exc:
        sys.stderr.write(f"{prog}: {exc}\n")
        return 1
    text = "\n".join(lines) + "\n"
    if write and not ns.stdout:
        out = Path(ns.output) if ns.output else art.parent / f"{stem}.sum"
        out.write_text(text, encoding="utf-8")
        print(f"{prog}: wrote {out}")
    elif ns.output:
        Path(ns.output).write_text(text, encoding="utf-8")
        print(f"{prog}: wrote {ns.output}")
    else:
        sys.stdout.write(text)
    return 0


def sum_(argv=None) -> int:
    """``catrina-sum``: the AIMAll-style summary (.sum) of a finished run."""
    return _reader(list(sys.argv[1:] if argv is None else argv), "catrina-sum", None,
                   "Write the AIMAll-style QTAIM summary (<name>.sum) of a finished catrina-engine run.", write=True)


def ext(argv=None) -> int:
    """``catrina-ext``: critical points, bond paths and angles of a finished run."""
    from catrina import aim_summary as AS
    return _reader(list(sys.argv[1:] if argv is None else argv), "catrina-ext", AS.GROUPS["ext"],
                   "Print the critical points, bond paths and bond path angles of a finished catrina-engine run.")


def int_(argv=None) -> int:
    """``catrina-int``: atomic integration data of a finished run."""
    from catrina import aim_summary as AS
    return _reader(list(sys.argv[1:] if argv is None else argv), "catrina-int", AS.GROUPS["int"],
                   "Print the atomic integration data (populations, LI/DI, dipoles, ...) of a finished run.")


def util(argv=None) -> int:
    """``catrina-util``: conversion, geometry and ORCA-file utilities."""
    a = list(sys.argv[1:] if argv is None else argv)
    tools = {"convert": "catrina.convert_cli", "geom": "catrina.geom_cli", "gbw": "catrina.orca_gbw",
             "examples": "catrina.examples"}
    if not a or a[0] in ("-h", "--help") or a[0] not in tools:
        print("usage: catrina-util {convert|geom|gbw|examples} ...\n"
              "  convert   say what a file holds / convert it (Gaussian, GAMESS, ORCA, Molden, ...)\n"
              "  geom      analyse a geometry (formula, point group, bonds, angles)\n"
              "  gbw       read an ORCA .gbw\n  examples  copy the bundled examples")
        return 0 if not a or a[0] in ("-h", "--help") else 2
    import importlib
    sys.argv = ["catrina-" + a[0]] + a[1:]
    return int(importlib.import_module(tools[a[0]]).main() or 0)
