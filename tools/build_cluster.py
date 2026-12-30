#!/usr/bin/env python3
"""Build the folder catrina-cluster/: CATRINA with its own Python and every library, for Linux clusters.

Run by the CATRINA-cluster installer (CATRINA_v<version>_cluster.sh) with the Python it has just downloaded;
it can also be run by hand:

    python build_cluster.py --source CATRINA_SOURCE --dest catrina-cluster [--wheels DIR] [--pack]

Everything is downloaded here, as native binaries for x86-64 Linux with glibc >= 2.17 (manylinux2014: CentOS 7
and newer): CPython 3.12 (python-build-standalone, the one running this script), NumPy, SciPy, PySCF, h5py,
JAX, Numba, RDKit, matplotlib, scikit-image, Basis Set Exchange (all basis sets, offline), cclib, block2 (DMRG)
with Intel MKL, the precompiled zquatev, and CATRINA itself. No graphical interface (PySide6, VTK): on a
cluster CATRINA runs input files and programs. The folder is relocatable: copy it to the cluster
(scp -r, rsync, or the .tar.gz made with --pack) and use it from any path.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

PY = "3.12"
CORE = ["numpy>=1.24,<3", "scipy>=1.10,<2", "pyscf>=2.5,<2.16", "h5py>=3.8,<4", "psutil>=5.9,<8",
        "threadpoolctl>=3.1,<4", "matplotlib>=3.7,<4", "scikit-image>=0.20,<0.27", "rdkit>=2023.3",
        "numba>=0.59,<0.69", "basis_set_exchange>=0.11,<0.13", "jax>=0.4.30,<0.13", "cclib>=1.8,<2",
        "scipy-openblas32", "PyYAML>=6,<7", "ase>=3.22,<4", "pytest>=7",
        "pyscf-dispersion>=1.0,<2", "imageio-ffmpeg>=0.4,<0.8"]
EXTRA = ["block2>=0.5.3,<0.6", "mkl==2024.2.2", "tbb>=2021,<2022", "intel-openmp>=2024,<2025"]
P2014 = ["--platform", "manylinux2014_x86_64", "--platform", "manylinux_2_17_x86_64"]

WRAPPER = '''#!/bin/sh
# CATRINA-cluster program {prog}: runs with the Python of this folder only (no modules, no system Python)
HERE=$(cd "$(dirname "$0")/.." && pwd)
export CATRINA_HOME="$HERE"
export PYTHONNOUSERSITE=1
export MPLBACKEND=Agg QT_QPA_PLATFORM=offscreen CATRINA_NO_GUI=1
exec "$HERE/python/bin/python3" -E -s -X utf8 -m catrina.programs {prog} "$@"
'''

ENV = '''# source this file to use CATRINA-cluster:   source /path/to/catrina-cluster/catrina-env.sh
CATRINA_HOME=$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)
export CATRINA_HOME
case ":$PATH:" in *":$CATRINA_HOME/bin:"*) ;; *) export PATH="$CATRINA_HOME/bin:$PATH" ;; esac
'''

MIZTLI_SH = '''#!/bin/bash
# CATRINA on Miztli (UNAM, LSF).  Submit with:   bsub < h2_miztli.sh
#BSUB -J h2
#BSUB -o h2.%J.out
#BSUB -e h2.%J.err
#BSUB -q q_residual
#BSUB -n 8
#BSUB -R "span[ptile=8]"
#BSUB -M 59186176     # 57.8 GB for the job. Miztli's LSF counts -M in KB (lsf.conf has no LSF_UNIT_FOR_LIMITS)
#BSUB -wa USR1        # 5 minutes before the time limit CATRINA saves its checkpoints and stops cleanly
#BSUB -wt 5

cd $LS_SUBCWD         # must be under /tmpu: the compute nodes do not see /baul1

# No 'module load': CATRINA-cluster brings its own Python, libraries and binaries
source $HOME/catrina-cluster/catrina-env.sh

# cores and memory of every step (LSF gives the cores; the memory is told here: ~90% of -M)
export CATRINA_NPROCS=8
export CATRINA_MEMORY=52GB

echo "Starting CATRINA at $(date) on $(hostname)"
exec catrina h2.cin > h2.log
'''

NIBI_SH = '''#!/bin/bash
# CATRINA on Nibi (Alliance Canada, Slurm).  Submit with:   sbatch h2_nibi.sh
#SBATCH --job-name=h2
#SBATCH --account=def-yourpi          # your Alliance account
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G                     # always explicit: the default is 256 MB per core
#SBATCH --time=12:00:00
#SBATCH --output=h2.%j.out
#SBATCH --error=h2.%j.err
#SBATCH --signal=B:USR1@300           # 5 minutes before the time limit CATRINA saves and stops cleanly

cd $SLURM_SUBMIT_DIR

# No 'module load': CATRINA-cluster brings its own Python, libraries and binaries
source $HOME/catrina-cluster/catrina-env.sh

# cores and memory come from Slurm (--cpus-per-task, --mem) automatically
echo "Starting CATRINA at $(date) on $(hostname)"
exec catrina h2.cin > h2.log
'''

H2_CIN = '''# H2 test for the cluster: PBE0 optimization + frequencies + thermochemistry, then CCSD(T) with the DKH2 Hamiltonian, MP2 natural orbitals
! PBE0 cc-pVTZ Opt Freq TightSCF
* xyz 0 1
  H  0.0  0.0  0.00
  H  0.0  0.0  0.74
*

$new_job
! HF CCSD(T) DKH2 cc-pVTZ-DK
* read

$new_job
! HF MP2 NatOrbs cc-pVTZ
* read
'''

H2_ORCA_CIN = """# CATRINA as master of ceremonies: the cluster's ORCA optimizes (DKH2), CATRINA does QTAIM on ORCA's .gbw and
# a four-component FCI with Gaunt and vacuum polarization (QED) at ORCA's geometry
%orca
  ! HF DKH2 DKH-def2-SVP TightSCF Opt
  # Miztli: ORCA needs these modules (as in the ORCA job scripts there); on Nibi leave this line out
  # @load intel/2017_update4 mpi/openmpi-4.1.1-intel orca/6
end
! QTAIM
* xyz 0 1
  H  0.0  0.0  0.00
  H  0.0  0.0  0.74
*

$new_job
! DHF sto-3g Gaunt QED FCI
* read
"""

README = '''CATRINA-cluster @VERSION@ (build @BUILD@)
==========================================

This folder is CATRINA with its own Python and every library. Keep it where the compute nodes can read it
(Miztli: under /tmpu, never /baul1; Nibi: $HOME, $PROJECT or $SCRATCH). No root, no 'module load'.

1. Once, on the cluster:
       echo 'source $HOME/catrina-cluster/catrina-env.sh' >> ~/.bashrc
       source $HOME/catrina-cluster/catrina-env.sh
       catrina-pack                 # shows what is installed and the cores/memory it sees

2. Every calculation: an input file and a job script, as with ORCA.
       examples/h2.cin              an input (catrina-job --example prints another)
       examples/h2_miztli.sh        LSF script for Miztli:   bsub < h2_miztli.sh
       examples/h2_nibi.sh          Slurm script for Nibi:   sbatch h2_nibi.sh
   The script only says:   exec catrina h2.cin > h2.log

   Or let CATRINA write and submit the script:
       catrina-submit h2.cin --cluster miztli --queue q_residual --cores 8 --memory 56GB --time 24:00:00
       catrina-submit h2.cin --cluster nibi --account def-yourpi --cores 16 --memory 64GB --time 12:00:00

3. Results: h2.log, and per step <name>_stepN_<method>.log / _scf.json / .cchk (checkpoint to restart).
   Submitting the same input again reuses the finished steps and continues an interrupted optimization.

Manual: chapters "Input files, chained steps and checkpoints" and "CATRINA on a cluster".
'''


# pip must not read the cluster's own pip configuration: some clusters (the Alliance ones, Nibi included) point pip
# to a local wheelhouse with placeholder packages ("rdkit-noinstall") that tell you to 'module load' instead
PIP_ENV = {k: v for k, v in os.environ.items() if not k.startswith(("PIP_", "PYTHON"))}
PIP_ENV.update(PIP_CONFIG_FILE=os.devnull, PIP_NO_INPUT="1", PIP_DISABLE_PIP_VERSION_CHECK="1")


def run(cmd, check=True, **kw):
    print("+", " ".join(map(str, cmd)), flush=True)
    kw.setdefault("env", PIP_ENV)
    return subprocess.run(list(map(str, cmd)), check=check, **kw)


# --------------------------------------------------------------------------------------------- module mode
# What CATRINA needs: (import name, pip requirement, needed?). Anything the cluster's modules already provide in a
# suitable version is used as it is; only the rest is installed.
NEEDS = [("numpy", "numpy>=1.24,<3", True), ("scipy", "scipy>=1.10,<2", True), ("h5py", "h5py>=3.8,<4", True),
         ("pyscf", "pyscf>=2.5,<2.16", True), ("basis_set_exchange", "basis_set_exchange>=0.11,<0.13", True),
         ("psutil", "psutil>=5.9,<8", True), ("threadpoolctl", "threadpoolctl>=3.1,<4", True),
         ("matplotlib", "matplotlib>=3.7,<4", True), ("yaml", "PyYAML>=6,<7", True),
         ("numba", "numba>=0.59,<0.69", True), ("cclib", "cclib>=1.8,<2", True),
         ("scipy_openblas32", "scipy-openblas32", True),
         ("pyscf.dispersion", "pyscf-dispersion>=1.0,<2", False),
         ("jax", "jax>=0.4.30,<0.13", False), ("block2", "block2>=0.5.3,<0.6", False), ("rdkit", "rdkit>=2023.3", False),
         ("imageio_ffmpeg", "imageio-ffmpeg>=0.4,<0.8", False), ("ase", "ase>=3.22,<4", True),
         ("pytest", "pytest>=7", False)]
# modules to look for, in order of preference (the first one of each group that loads is used)
MODULE_GROUPS = [["python/3.12", "python/3.11", "python/3.13", "python/3.10"],     # the interpreter
                 ["scipy-stack"],                                                  # Alliance: numpy/scipy/matplotlib
                 ["rdkit"]]                                                        # Alliance: SMILES (optional)

MOD_ENV = """# modules of this cluster that CATRINA uses (written by the CATRINA-cluster installer)
if ! type module >/dev/null 2>&1; then
    for f in /etc/profile.d/lmod.sh /etc/profile.d/modules.sh /usr/share/Modules/init/bash \\
             /usr/share/lmod/lmod/init/bash /cvmfs/soft.computecanada.ca/config/profile/bash.sh; do
        [ -r "$f" ] && . "$f" >/dev/null 2>&1 && type module >/dev/null 2>&1 && break
    done
fi
@LOADS@
export CATRINA_MODULES_LOADED=1
"""

WRAPPER_MOD = """#!/bin/bash
# CATRINA-cluster program {prog}: the cluster's own modules (catrina-modules.sh) + the libraries CATRINA added
HERE=$(cd "$(dirname "$0")/.." && pwd)
[ -n "${{CATRINA_MODULES_LOADED:-}}" ] || . "$HERE/catrina-modules.sh"
export CATRINA_HOME="$HERE"
# the MKL that block2 (DMRG) was built with, before the cluster's own MKL module: mixing the two gave
# "libmkl_intel_lp64.so.2: undefined symbol: mkl_lapack_clatrs3" on Nibi
if [ -e "$HERE/venv/lib/libmkl_core.so.2" ]; then
    case ":${{LD_LIBRARY_PATH:-}}:" in *":$HERE/venv/lib:"*) ;; *) export LD_LIBRARY_PATH="$HERE/venv/lib${{LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}}" ;; esac
fi
export MPLBACKEND=Agg QT_QPA_PLATFORM=offscreen CATRINA_NO_GUI=1
exec "$HERE/venv/bin/python" -s -X utf8 -m catrina.programs {prog} "$@"
"""

CHECK = """import importlib, json, sys
out = {}
for n in sys.argv[1:]:
    try:
        m = importlib.import_module(n)
        out[n] = str(getattr(m, '__version__', 'ok'))
    except Exception:
        out[n] = None
print(json.dumps(out))
"""


def _sh(cmd, loads=(), timeout=900):
    """Run cmd in a login bash (where 'module' exists) after loading the given modules."""
    pre = "".join(f"module load {m} >/dev/null 2>&1 || exit 97; " for m in loads)
    return subprocess.run(["bash", "-lc", pre + cmd], capture_output=True, text=True, timeout=timeout,
                          env={k: v for k, v in os.environ.items() if not k.startswith("PYTHON")})


def _available_modules():
    p = _sh("type module >/dev/null 2>&1 || exit 98; module -t avail 2>&1")
    if p.returncode == 98:
        return None
    names = set()
    for line in (p.stdout + p.stderr).splitlines():
        t = line.strip().split()[0] if line.strip() else ""
        t = t.replace("(default)", "").replace("(D)", "").strip()
        if "/" in t and not t.endswith((":", "/")) and not t.startswith("/"):
            names.add(t)
    return names


def _pick(avail, prefix):
    """Newest module that matches prefix (python/3.12 -> python/3.12.10; scipy-stack -> scipy-stack/2026a)."""
    import re as _re
    if "/" in prefix:
        cands = [m for m in avail if m == prefix or m.startswith(prefix + ".")]
    else:
        cands = [m for m in avail if m.split("/")[0] == prefix]
    key = lambda m: [(0, int(x), "") if x.isdigit() else (1, 0, x) for x in _re.split(r"[./_-]", m.split("/", 1)[-1])]
    return sorted(cands, key=key)[-1] if cands else None


def _version_ok(req, v):
    if v is None:
        return False
    if v == "ok":
        return True
    try:
        from pip._vendor.packaging.requirements import Requirement
        return Requirement(req).specifier.contains(v, prereleases=True)
    except Exception:
        return True


def module_build(a, src, dest):
    """Use the cluster's modules; install only what is missing. Returns True, or False to fall back."""
    avail = _available_modules()
    if avail is None:
        print("no 'module' command here: building the self-contained folder", flush=True)
        return False
    loads = []
    for group in MODULE_GROUPS:
        for prefix in group:
            m = _pick(avail, prefix)
            if m and _sh("true", loads + [m]).returncode == 0:
                loads.append(m)
                break
    if not any(m.startswith("python/") for m in loads):
        print("no Python >= 3.10 among the modules of this cluster: building the self-contained folder", flush=True)
        return False
    print("modules of this cluster that CATRINA will use: " + "  ".join(loads), flush=True)
    dest.mkdir(parents=True)
    venv = dest / "venv"
    mk = f"python3 -m venv --system-site-packages '{venv}' 2>&1 || virtualenv --system-site-packages '{venv}' 2>&1"
    p = _sh(mk, loads)
    vpy = venv / "bin" / "python"
    # a Python module that needs another module for its own libraries (Miztli: python/3.12.10 needs libssl.so.1.1
    # from an openssl module): find that module by the name of the missing library and load it too
    import re as _re
    for _ in range(3):
        m = _re.search(r"error while loading shared libraries: lib([A-Za-z0-9_+]+?)[.]so", p.stdout)
        if not m or vpy.exists():
            break
        lib = m.group(1).lower()
        cands = {"ssl": ["openssl"], "crypto": ["openssl"], "z": ["zlib"], "ffi": ["libffi"],
                 "sqlite3": ["sqlite"], "lzma": ["xz"], "bz2": ["bzip2"]}.get(lib, [lib])
        extra = next((_pick(avail, c) for c in cands if _pick(avail, c)), None)
        if not extra or extra in loads:
            break
        print(f"  the Python module needs lib{lib}: loading {extra} too", flush=True)
        shutil.rmtree(venv, ignore_errors=True)
        loads.insert(loads.index(next(x for x in loads if x.startswith("python/"))), extra)
        p = _sh(mk, loads)
    if p.returncode != 0 or not vpy.exists():
        print("could not create a Python environment from the modules:\n" + p.stdout[-800:], flush=True)
        shutil.rmtree(dest, ignore_errors=True)
        return False
    (dest / ".check.py").write_text(CHECK)

    def have():
        r = _sh(f"'{vpy}' -s '{dest / '.check.py'}' " + " ".join(n for n, _, _ in NEEDS), loads)
        try:
            return json.loads(r.stdout.strip().splitlines()[-1])
        except Exception:
            return {}
    got = have()
    missing = []
    for name, req, needed in NEEDS:
        ok = _version_ok(req, got.get(name))
        print(f"  {name:20s} " + (f"from the cluster ({got.get(name)})" if ok else f"to install ({req})"), flush=True)
        if not ok:
            missing.append((name, req, needed))
    # install only what is missing: the cluster's own wheels first (its pip configuration), then PyPI
    for name, req, needed in missing:
        r = _sh(f"'{vpy}' -m pip install --disable-pip-version-check -q '{req}' 2>&1", loads, timeout=3600)
        ok = r.returncode == 0 and "noinstall" not in r.stdout.lower() and have().get(name) is not None
        if not ok:
            r = _sh(f"PIP_CONFIG_FILE=/dev/null '{vpy}' -m pip install --disable-pip-version-check -q "
                    f"--only-binary=:all: '{req}' 2>&1", loads, timeout=3600)
            ok = r.returncode == 0 and have().get(name) is not None
        print(f"  {name:20s} " + ("installed" if ok else "NOT installed: " + r.stdout.strip()[-240:]), flush=True)
        if not ok and needed:
            shutil.rmtree(dest, ignore_errors=True)
            return False
    zq = src / "installer" / "wheels" / "zquatev-0.2.2-py3-none-manylinux2014_x86_64.whl"
    _sh(f"PIP_CONFIG_FILE=/dev/null '{vpy}' -m pip install -q --no-deps --no-index '{zq}' 2>&1", loads)
    for mod_, pat_ in (("pyscf.dispersion", "pyscf_dispersion-*manylinux*x86_64*.whl"),   # D3/D4
                       ("pyscf.prop", "pyscf_properties-*.whl")):       # NMR, magnetizability, hyperfine
        if have().get(mod_) is None:                                    # the wheels in the package (offline)
            for w in sorted((src / "installer" / "wheels").glob(pat_))[-1:]:
                _sh(f"PIP_CONFIG_FILE=/dev/null '{vpy}' -m pip install -q --no-deps --no-index '{w}' 2>&1", loads)
    site = next((venv / "lib").glob("python3*/site-packages"))
    shutil.copytree(src / "src" / "catrina", site / "catrina", dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "CATRINA_manual.pdf"))
    (dest / "catrina-modules.sh").write_text(MOD_ENV.replace("@LOADS@", "\n".join(
        f"module load {m} >/dev/null 2>&1 || echo 'CATRINA: module {m} could not be loaded' >&2" for m in loads)))
    (dest / ".check.py").unlink()
    _finish(a, src, dest, WRAPPER_MOD, extra_env='. "$CATRINA_HOME/catrina-modules.sh"\n')
    return True


def _finish(a, src, dest, wrapper, extra_env=""):
    (dest / "bin").mkdir(exist_ok=True)
    sys.path.insert(0, str(src / "src"))
    from catrina import programs
    skip = {"catrina-studio", "catrina-view"}                         # need a display
    for prog in programs.ENTRY:
        if prog in skip:
            continue
        w = dest / "bin" / prog
        w.write_text(wrapper.format(prog=prog))
        w.chmod(0o755)
    (dest / "catrina-env.sh").write_text(ENV + extra_env)
    ex = dest / "examples"
    ex.mkdir(exist_ok=True)
    (ex / "h2.cin").write_text(H2_CIN)
    (ex / "h2_orca.cin").write_text(H2_ORCA_CIN)
    for n, t in (("h2_miztli.sh", MIZTLI_SH), ("h2_nibi.sh", NIBI_SH)):
        (ex / n).write_text(t.replace("$HOME/catrina-cluster", str(dest)))
        (ex / n).chmod(0o755)
    shutil.copy2(src / "validation" / "h2.gbw", ex / "h2.gbw")
    _validation_suite(src, dest)
    import catrina
    (dest / "README.txt").write_text(README.replace("@VERSION@", catrina.__version__).replace("@BUILD@", a.build)
                                     .replace("$HOME/catrina-cluster", str(dest)))
    if (dest / "venv").exists():
        env = {k: v for k, v in os.environ.items() if not k.startswith("PYTHON")}
        print("\nChecking that every library loads ...", flush=True)
        subprocess.run([str(dest / "bin" / "catrina-pack")], env=env, check=False)
        print(f"\ncatrina-cluster ready: {dest}  (uses the cluster's modules: see {dest}/catrina-modules.sh)")


def _validation_suite(src, dest):
    """dest/source: the test suite and its reference data, so that catrina-validate and catrina-atlas --verify
    reproduce the atlas evidence on the cluster. src/catrina points to the installed package (tested as installed)."""
    out = dest / "source"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir()
    ign = shutil.ignore_patterns("__pycache__", "*.pyc", "bundles", "state")
    for d in ("tests", "tools", "validation", "constraints"):
        if (src / d).is_dir():
            shutil.copytree(src / d, out / d, ignore=ign)
    for f in ("pyproject.toml", "CITATION.cff", ".zenodo.json", "LICENSE"):
        if (src / f).exists():
            shutil.copy2(src / f, out / f)
    sites = sorted((dest / "venv" / "lib").glob("python3*/site-packages")) + \
        sorted((dest / "python" / "lib").glob("python3*/site-packages"))
    if sites:
        (out / "src").mkdir()
        os.symlink(os.path.relpath(sites[0] / "catrina", out / "src"), out / "src" / "catrina")
    vpy = next((p for p in (dest / "venv" / "bin" / "python", dest / "python" / "bin" / "python3") if p.exists()), None)
    if vpy is not None:
        env = {k: v for k, v in os.environ.items() if not k.startswith("PYTHON")}
        r = subprocess.run([str(vpy), "-c", "import pytest"], env=env, capture_output=True)
        if r.returncode != 0:
            r = subprocess.run([str(vpy), "-m", "pip", "install", "--disable-pip-version-check", "-q", "pytest>=7"],
                               env=env, capture_output=True, text=True)
            print("  pytest (catrina-validate) " + ("installed" if r.returncode == 0 else
                                                     "NOT installed: catrina-validate will say how to add it"))
        r = subprocess.run([str(vpy), "-c", "import trexio, qcelemental, ipie"], env=env, capture_output=True)
        if r.returncode != 0:
            r = subprocess.run([str(vpy), "-m", "pip", "install", "--disable-pip-version-check", "-q", "--prefer-binary",
                                "trexio>=2.4", "qcelemental>=0.25", "ipie>=0.7", "mcfun>=0.3"], env=env, capture_output=True, text=True)
            print("  trexio, qcelemental (catrina-convert --trexio/--qcschema) " +
                  ("installed" if r.returncode == 0 else "NOT installed (optional)"))
        r = subprocess.run([str(vpy), "-c", "import pyscf.lno"], env=env, capture_output=True)
        if r.returncode != 0:
            r = subprocess.run([str(vpy), "-m", "pip", "install", "--disable-pip-version-check", "-q", "pyscf-forge>=1.1"],
                               env=env, capture_output=True, text=True)
            print("  pyscf-forge (lno-ccsd(t)) " + ("installed" if r.returncode == 0 else
                                                   "NOT installed (needs BLAS and CMake to build; optional)"))
        r = subprocess.run([str(vpy), "-m", "catrina.f12", "build"], env=env, capture_output=True, text=True)
        print("  libcint with F12 integrals (mp2-f12) " + ("built" if r.returncode == 0 else
                                                          "NOT built (needs git and cmake; run catrina-f12 build)"))


def update(a, src, dest, t0):
    """New CATRINA in an existing CATRINA-cluster folder: the package, the program wrappers and the examples are
    replaced; the Python and the libraries (the 3 GB) stay. Seconds, and no extra disk."""
    if not (dest / "catrina-env.sh").exists():
        sys.exit(f"{dest} is not a CATRINA-cluster folder (no catrina-env.sh)")
    sites = list((dest / "venv" / "lib").glob("python3*/site-packages")) + \
        list((dest / "python" / "lib").glob("python3*/site-packages"))
    if not sites:
        sys.exit(f"{dest}: no Python inside (python/ or venv/); build it again with --force")
    site = sites[0]
    old = "unknown"
    try:
        txt = (site / "catrina" / "_build.py").read_text()
        import re as _re
        m = _re.search(r'_COMMIT = "([^"$]+)"', txt)
        old = m.group(1) if m else old
    except OSError:
        pass
    print(f"updating CATRINA in {dest} (build {old} -> {a.build}); its Python and libraries stay", flush=True)
    tmp = site / "catrina.new"
    shutil.rmtree(tmp, ignore_errors=True)
    shutil.copytree(src / "src" / "catrina", tmp, ignore=shutil.ignore_patterns("__pycache__", "*.pyc",
                                                                                "CATRINA_manual.pdf"))
    shutil.rmtree(site / "catrina", ignore_errors=True)
    tmp.rename(site / "catrina")
    modules = (dest / "venv").exists()
    # libraries that newer builds need and an older folder may lack (installed from the wheels in the package,
    # offline): pyscf-dispersion (D3/D4) since build 2026-12-19
    vpy = (dest / "venv" / "bin" / "python") if modules else (dest / "python" / "bin" / "python3")
    pre = f". '{dest / 'catrina-modules.sh'}' >/dev/null 2>&1; " if modules else ""
    env0 = {k: v for k, v in os.environ.items() if not k.startswith("PYTHON")}
    for mod, pat in (("pyscf.dispersion", "pyscf_dispersion-*manylinux*x86_64*.whl"),
                     ("pyscf.prop", "pyscf_properties-*.whl")):
        chk = subprocess.run(["bash", "-c", pre + f"'{vpy}' -s -c 'import {mod}'"], env=env0, capture_output=True)
        if chk.returncode == 0:
            continue
        whl = sorted((src / "installer" / "wheels").glob(pat))
        if not whl:
            print(f"  {mod}: not installed and no wheel in the package (the options that need it will say so)")
            continue
        r = subprocess.run(["bash", "-c", pre + f"PIP_CONFIG_FILE=/dev/null '{vpy}' -m pip install -q --no-deps "
                            f"--no-index '{whl[-1]}' 2>&1"], env=env0, capture_output=True, text=True)
        print(f"  {mod}: " + ("installed (new in this build)" if r.returncode == 0 else
                              "could not be installed: " + r.stdout.strip()[-200:]), flush=True)
    # FFmpeg for the films (imageio-ffmpeg, from PyPI) since build 2026-12-25
    chk = subprocess.run(["bash", "-c", pre + f"'{vpy}' -s -c 'import imageio_ffmpeg'"], env=env0, capture_output=True)
    if chk.returncode != 0:
        r = subprocess.run(["bash", "-c", pre + f"PIP_CONFIG_FILE=/dev/null '{vpy}' -m pip install -q --only-binary=:all: "
                            f"'imageio-ffmpeg>=0.4,<0.8' 2>&1"], env=env0, capture_output=True, text=True)
        print("  imageio_ffmpeg: " + ("installed (FFmpeg for the films)" if r.returncode == 0 else
                                      "not installed (the films stay as PNG frames): " + r.stdout.strip()[-200:]),
              flush=True)
    _finish(a, src, dest, WRAPPER_MOD if modules else WRAPPER,
            extra_env='. "$CATRINA_HOME/catrina-modules.sh"\n' if modules else "")
    if not modules:
        env = {k: v for k, v in os.environ.items() if not k.startswith("PYTHON")}
        print("\nChecking that every library loads ...", flush=True)
        subprocess.run([str(dest / "bin" / "catrina-pack")], env=env, check=False)
    print(f"\ncatrina-cluster updated: {dest}  (build {a.build}, {time.time() - t0:.0f} s)")
    return 0


def main(argv=None):
    try:
        return _main(argv)
    except OSError as exc:
        if exc.errno == 122 or "quota" in str(exc).lower():
            sys.exit(f"\nDisk quota exceeded ({exc}).\nCATRINA-cluster needs about 3 GB: build it on a file system with room, "
                     f"e.g.  --dir /tmpu/<group>/<user>/catrina-cluster  (Miztli: /tmpu, which the compute nodes see; /baul1 they do not)  or  --dir $PROJECT/catrina-cluster")
        raise
    except shutil.Error as exc:
        if "quota" in str(exc).lower():
            sys.exit("\nDisk quota exceeded. CATRINA-cluster needs about 3 GB: use --dir on a file system with room "
                     "(e.g. /tmpu/<group>/<user>/catrina-cluster on Miztli (not /baul1: the compute nodes do not see it), $PROJECT or $SCRATCH on Nibi)")
        raise


def _main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True, help="CATRINA source tree (with pyproject.toml)")
    ap.add_argument("--dest", default="catrina-cluster")
    ap.add_argument("--python-home", default="", help="python-build-standalone folder to copy (default: this one)")
    ap.add_argument("--wheels", default="", help="folder to keep/reuse the downloaded wheels (offline rebuilds)")
    ap.add_argument("--build", default="source")
    ap.add_argument("--pack", action="store_true", help="also write catrina-cluster.tar.gz (one file to upload)")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--mode", choices=["auto", "modules", "standalone"], default="auto",
                    help="auto: use the cluster's modules when they have a suitable Python (install only what is "
                         "missing), else the self-contained folder")
    ap.add_argument("--update", action="store_true",
                    help="dest is a CATRINA-cluster folder: replace only CATRINA itself (its Python and libraries stay)")
    a = ap.parse_args(argv)
    t0 = time.time()
    src = Path(a.source).resolve()
    dest = Path(a.dest).resolve()
    if a.update:
        return update(a, src, dest, t0)
    if dest.exists():
        if not a.force:
            sys.exit(f"{dest} exists; use --force to replace it")
        shutil.rmtree(dest)
    if a.pack and a.mode == "auto":
        a.mode = "standalone"                  # a folder to copy elsewhere must carry everything
    if a.mode != "standalone":
        if module_build(a, src, dest):
            return 0
        if a.mode == "modules":
            sys.exit("the cluster's modules are not enough (see above); run with --mode standalone")
        print("building the self-contained folder instead", flush=True)
    home = Path(a.python_home or sys.base_prefix).resolve()
    shutil.copytree(home, dest / "python", symlinks=True)
    py = dest / "python" / "bin" / "python3"
    for m in (dest / "python" / "lib").glob("python*/EXTERNALLY-MANAGED"):
        m.unlink()
    wh = Path(a.wheels).resolve() if a.wheels else dest / ".wheels"
    (wh / "core").mkdir(parents=True, exist_ok=True)
    (wh / "extra").mkdir(parents=True, exist_ok=True)
    dl = [py, "-m", "pip", "download", "--only-binary=:all:", "--python-version", PY, "--implementation", "cp",
          "--disable-pip-version-check", "-q"]
    print("Downloading the libraries (native x86-64 Linux binaries, glibc >= 2.17) ...", flush=True)
    run(dl + P2014 + ["-d", wh / "core"] + CORE)
    run(dl + P2014 + ["--platform", "manylinux_2_28_x86_64", "--no-deps", "-d", wh / "extra"] + EXTRA)
    fake = [w.name for w in wh.rglob("*") if "noinstall" in w.name.lower() or w.suffix in (".gz", ".zip")]
    if fake:
        sys.exit(f"placeholder or source packages were downloaded ({', '.join(fake)}): the pip configuration of this "
                 f"computer redirects downloads; delete {wh} and run again")
    pip = [py, "-m", "pip", "install", "--no-index", "--no-warn-script-location", "--disable-pip-version-check",
           "--root-user-action=ignore", "-q"]
    print("Installing ...", flush=True)
    run(pip + ["--find-links", wh / "core"] + CORE)
    run(pip + ["--no-deps", "--find-links", wh / "extra"] + EXTRA)
    zq = src / "installer" / "wheels" / "zquatev-0.2.2-py3-none-manylinux2014_x86_64.whl"
    run(pip + ["--no-deps", zq])
    for w in sorted((src / "installer" / "wheels").glob("pyscf_properties-*.whl"))[-1:]:
        run(pip + ["--no-deps", w])                                 # NMR, magnetizability, hyperfine (offline)
    # CATRINA itself: the package is copied (no build tools needed on this computer)
    site = next((dest / "python" / "lib").glob("python3*/site-packages"))
    shutil.copytree(src / "src" / "catrina", site / "catrina", dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "CATRINA_manual.pdf"))
    _finish(a, src, dest, WRAPPER)
    # not needed to run: static libraries, headers, the Python test suite, the wheel cache
    lib = dest / "python" / "lib"
    for pat in ("*.a", "*.dbg"):
        for p in lib.glob(pat):
            p.unlink()
    for d in ("cmake", "pkgconfig"):
        shutil.rmtree(lib / d, ignore_errors=True)
    shutil.rmtree(lib / f"python{PY}" / "test", ignore_errors=True)
    if not a.wheels:
        shutil.rmtree(wh, ignore_errors=True)
    run([py, "-W", "ignore", "-m", "compileall", "-q", "-j", "0", lib], check=False,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    env = {k: v for k, v in os.environ.items() if not k.startswith("PYTHON")}
    print("\nChecking that every library loads (each one has 3 minutes; a slow shared disk can take a while) ...",
          flush=True)
    if run([dest / "bin" / "catrina-pack"], env=env, check=False).returncode != 0:
        print("catrina-pack reported a problem (see above); the folder is complete, the check can be repeated with "
              f"{dest}/bin/catrina-pack")
    size = sum(f.stat().st_size for f in dest.rglob("*") if f.is_file() and not f.is_symlink())
    print(f"\ncatrina-cluster ready: {dest}  ({size / 1e9:.2f} GB, {time.time() - t0:.0f} s)")
    if a.pack:
        tgz = dest.parent / "catrina-cluster.tar.gz"
        with tarfile.open(tgz, "w:gz", compresslevel=6) as t:
            t.add(dest, arcname="catrina-cluster")
        print(f"one file to upload: {tgz}  ({tgz.stat().st_size / 1e6:.0f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
