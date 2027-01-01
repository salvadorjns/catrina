"""CATRINA: Chemical Atoms via Topology: Relativistic Integration and Numerical Analysis.

Relativistic (four-component Dirac-Coulomb-Breit) Quantum Theory of Atoms in Molecules,
with a graphical interface for running calculations, following their progress and
exploring the results (molecular graphs, atomic Laplacian critical points, property maps
on planes and isosurfaces).
"""

import os as _os
import sys as _sys

# Numba's compiled-kernel cache goes to a per-user cache folder, not into the installed package: site-packages may
# be read-only, and files written there would survive "pip uninstall catrina". Respect a user setting.
if "NUMBA_CACHE_DIR" not in _os.environ:
    if _sys.platform == "win32":
        _base = _os.environ.get("LOCALAPPDATA") or _os.path.expanduser("~")
    else:
        _base = _os.environ.get("XDG_CACHE_HOME") or _os.path.join(_os.path.expanduser("~"), ".cache")
    _os.environ["NUMBA_CACHE_DIR"] = _os.path.join(_base, "catrina", "numba")

__version__ = "1.0.0"
NAME = "CATRINA"
MEANING = "Chemical Atoms via Topology: Relativistic Integration and Numerical Analysis"
TAGLINE = "Relativistic quantum chemistry, elegantly drawn"
ENGINE_REVISION = "118.2.2"

DESCRIPTION = (
    "CATRINA computes the electron density of a molecule with the four-component "
    "Dirac-Hartree-Fock method (Dirac-Coulomb-Breit Hamiltonian, spin-orbit coupling "
    "included), isolates its electronic part by an exact two-component decoupling, and "
    "analyses it with the Quantum Theory of Atoms in Molecules: critical points, bond "
    "paths and the molecular graph, atomic basins and their charges, localization and "
    "delocalization indices, and the Laplacian of the density, which shows where "
    "electronic charge concentrates and where it is depleted. It is built for heavy, "
    "superheavy and unusual molecules, where relativity changes the chemistry."
)

NAME_STORY = (
    "La Calavera Catrina, the elegant skeleton etched by José Guadalupe Posada and named "
    "by Diego Rivera, is one of the best-known images of Mexico. A molecular graph is the "
    "skeleton of a molecule: its atoms joined by bond paths. CATRINA dresses that skeleton "
    "with the full relativistic electron density."
)

# Every CATRINA command-line program runs under the memory guard (catrina.memguard): an orderly stop with a
# diagnostic instead of the kernel's out-of-memory killer. Not for the graphical programs, not when imported as a
# library, and not with CATRINA_MEMGUARD=0.
_prog = _os.path.basename(_sys.argv[0] if _sys.argv and _sys.argv[0] else "")
# --force-memory (any CATRINA program, the job cards and the interface): run although the memory estimate says
# the job does not fit. Taken off the command line here so that every program accepts it; it reaches child
# processes as CATRINA_FORCE_MEMORY=1 (catrina.memguard).
if _prog.startswith("catrina") and "--force-memory" in _sys.argv[1:]:
    _sys.argv = [a for a in _sys.argv if a != "--force-memory"]
    _os.environ["CATRINA_FORCE_MEMORY"] = "1"
if _prog.endswith(".exe"):
    _prog = _prog[:-4]
# "catrina job.cin" (the umbrella program with a job file) is a computation too; "catrina" alone opens the interface
_job = _prog == "catrina" and len(_sys.argv) > 1 and not _sys.argv[1].startswith("-") and \
    _sys.argv[1].lower().endswith((".cin", ".inp", ".yaml", ".yml", ".json", ".in"))
if (_prog.startswith("catrina-") and _prog not in ("catrina-studio", "catrina-view", "catrina-plot")) or _job:
    # Cores and memory for every program, not only catrina-scf: threads (OMP/BLAS/numba), PySCF's max_memory and
    # the scratch folder from --nprocs/--memory (taken off the command line for the programs that do not parse
    # them), the scheduler allocation, CATRINA_NPROCS/CATRINA_MEMORY, or the whole machine. PySCF is not imported
    # here: it reads the exported variables when it loads.
    try:
        from catrina import resources as _rs
        _own = ("catrina-scf", "catrina-engine", "catrina-submit", "catrina-run", "catrina-pack", "catrina-ext",
                "catrina-job", "catrina")
        _np, _mem, _rest, _i = None, None, [], 1
        while _i < len(_sys.argv):
            _a = _sys.argv[_i]
            _key = _a.split("=", 1)[0]
            if _key in ("--nprocs", "--cores", "--memory", "--ram") and _prog not in _own:
                _val = _a.split("=", 1)[1] if "=" in _a else (_sys.argv[_i + 1] if _i + 1 < len(_sys.argv) else "")
                _i += 1 if "=" in _a else 2
                if _key in ("--nprocs", "--cores"):
                    _np = int(_val)
                else:
                    _mem = _val
                continue
            _rest.append(_a)
            _i += 1
        if _prog not in _own:
            _sys.argv = [_sys.argv[0], *_rest]
        _rs.apply(_np, _mem, pyscf=False)
    except Exception as _e:                      # noqa: BLE001 - never silent
        _sys.stderr.write(f"[catrina resources] not applied for {_prog}: {_e!r}\n")
    try:
        from catrina import memguard as _mg
        _mg.install(_prog)
    except Exception as _e:                      # never silent: a program without its guard says so
        _sys.stderr.write(f"[catrina memory guard] NOT installed for {_prog}: {_e!r}\n")
