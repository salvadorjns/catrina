"""Every CATRINA program by name, and how to start it with the Python that runs CATRINA.

    python -m catrina.programs catrina-engine water.gbw --post-hf gccsd

is the same as the ``catrina-engine`` command; the portable installation and the cluster job scripts start the
programs this way, so they never depend on console scripts or on a PATH.
"""
from __future__ import annotations

import importlib
import sys

ENTRY = {
    "catrina": ("catrina.programs", "catrina_main"),
    "catrina-studio": ("catrina.launchers", "studio"),
    "catrina-engine": ("catrina.engine.core", "main"),
    "catrina-scf": ("catrina.scf_cli", "main"),
    "catrina-geom": ("catrina.geom_cli", "main"),
    "catrina-view": ("catrina.viewer_vtk", "main"),
    "catrina-plot": ("catrina.plot_studio", "main"),
    "catrina-campaign": ("catrina.campaign", "main"),
    "catrina-examples": ("catrina.examples", "main"),
    "catrina-capabilities": ("catrina.capabilities", "main"),
    "catrina-ts": ("catrina.ts", "main"),
    "catrina-ga": ("catrina.ga", "main"),
    "catrina-dock": ("catrina.dock", "main"),
    "catrina-atlas": ("catrina.atlas", "main"),
    "catrina-validate": ("catrina.validation_suite", "main"),
    "catrina-et": ("catrina.electron_transfer", "main"),
    "catrina-tunnel": ("catrina.tunnelling", "main"),
    "catrina-benchsets": ("catrina.benchsets", "main"),
    "catrina-mpi": ("catrina.mpi_scf", "main"),
    "catrina-f12": ("catrina.f12", "main"),
    "catrina-platform-check": ("catrina.platform_check", "main"),
    "catrina-cbs": ("catrina.cbs", "main"),
    "catrina-cp": ("catrina.counterpoise", "main"),
    "catrina-rate": ("catrina.kinetics", "main"),
    "catrina-reactivity": ("catrina.reaction_path", "main"),
    "catrina-rt": ("catrina.rt_tddft", "main"),
    "catrina-methods": ("catrina.methods_extra", "main"),
    "catrina-periodic": ("catrina.periodic", "main"),
    "catrina-network": ("catrina.network", "main"),
    "catrina-quantum": ("catrina.quantum", "main"),
    "catrina-qdyn": ("catrina.qdynamics", "main"),
    "catrina-ml": ("catrina.ml_potential", "main"),
    "catrina-multiscale": ("catrina.multiscale", "main"),
    "catrina-vtst": ("catrina.vtst", "main"),
    "catrina-gsm": ("catrina.gsm", "main"),
    "catrina-gbw": ("catrina.orca_gbw", "main"),
    "catrina-convert": ("catrina.convert_cli", "main"),
    "catrina-qb": ("catrina.launchers", "qb"),
    "catrina-sum": ("catrina.launchers", "sum_"),
    "catrina-ext": ("catrina.launchers", "ext"),
    "catrina-int": ("catrina.launchers", "int_"),
    "catrina-util": ("catrina.launchers", "util"),
    "catrina-job": ("catrina.inputfile", "main"),
    "catrina-external": ("catrina.external", "main"),
    "catrina-submit": ("catrina.cluster", "submit_main"),
    "catrina-run": ("catrina.cluster", "run_main"),
    "catrina-pack": ("catrina.cluster", "pack_main"),
    "catrina-field": ("catrina.fieldops", "main"),
    "catrina-ldm": ("catrina.ldm", "main"),
    "catrina-benchmark": ("catrina.benchmark", "main"),
    "catrina-render": ("catrina.render.cli", "main"),
}

# programs that compute (allowed in a job card) - the interface and viewers need a display
BATCH = [k for k in ENTRY if k not in ("catrina", "catrina-studio", "catrina-view", "catrina-submit", "catrina-pack")]


INPUT_SUFFIXES = (".cin", ".inp", ".in", ".com", ".gjf", ".txt", ".cin.yaml", ".cin.yml", ".cin.json")


def catrina_main():
    """``catrina h2.cin`` runs an input file (like ``orca h2.inp``); ``catrina`` alone opens the interface.
    On CATRINA-cluster (no interface installed) ``catrina`` only runs input files."""
    args = sys.argv[1:]
    if args and args[0] in ("-h", "--help"):
        print("usage: catrina [job.cin]      run a CATRINA input file (like 'orca job.inp'); output on the screen,\n"
              "                              or 'catrina job.cin > job.log'\n"
              "       catrina [files...]     open the window (CATRINA-desktop) with these files\n"
              "       catrina --edit job.cin open the input file in the input-file window\n"
              "Every program: catrina-job, catrina-scf, catrina-engine, catrina-submit, ... (--help on each)")
        return 0
    files = [a for a in args if not a.startswith("-")]
    if files and "--edit" not in args and (files[0].lower().endswith(INPUT_SUFFIXES) or _looks_like_input(files[0])):
        from catrina import inputfile
        return inputfile.main(args)
    try:
        import PySide6  # noqa: F401
    except ImportError:
        print("This is CATRINA-cluster (no graphical interface). Run an input file:\n"
              "    catrina job.cin > job.log\n"
              "or any program: catrina-scf, catrina-engine, ... (catrina-job --example prints an input).",
              file=sys.stderr)
        return 2
    from catrina.gui import app
    return app.main([sys.argv[0], *args])


def _looks_like_input(path):
    from pathlib import Path
    p = Path(path)
    if not p.is_file() or p.stat().st_size > 2_000_000:
        return False
    try:
        head = p.read_text(errors="replace").splitlines()[:300]
    except OSError:
        return False
    return any(l.lstrip().startswith("!") for l in head) and any(l.lstrip().startswith("*") for l in head)


def command(program, argv, python=None):
    """argv list that starts ``program`` with ``python`` (default: this interpreter)."""
    if program not in ENTRY:
        raise KeyError(f"'{program}' is not a CATRINA program ({', '.join(sorted(ENTRY))})")
    return [python or sys.executable, "-X", "utf8", "-m", "catrina.programs", program, *[str(a) for a in argv]]


def run(program, argv):
    mod, fn = ENTRY[program]
    sys.argv = [program, *argv]
    if program not in ("catrina", "catrina-studio", "catrina-view", "catrina-plot"):
        from catrina import memguard
        memguard.install(program)
    r = getattr(importlib.import_module(mod), fn)()
    return r if isinstance(r, int) else 0


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__.strip() + "\n\nPrograms: " + ", ".join(ENTRY))
        return 0
    return run(argv[0], argv[1:])


if __name__ == "__main__":
    sys.exit(main())
