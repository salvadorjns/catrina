#!/usr/bin/env python3
"""Build the portable CATRINA for Linux x86_64: one self-extracting file with its own Python and every library.

    python tools/make_portable.py [--out DIR] [--wheels DIR] [--level 9]

The result, CATRINA_v<version>_portable_linux-x86_64.sh, needs on the target computer only a shell, tar and xz
(present on every Linux cluster): no root, no internet, no system Python, no compilers, no modules.

    bash CATRINA_v1.0_portable_linux-x86_64.sh               # installs in ~/catrina
    bash CATRINA_v1.0_portable_linux-x86_64.sh --prefix $PROJECT/catrina
    source ~/catrina/catrina-env.sh                          # puts the catrina-* commands on the PATH

Inside: a relocatable CPython 3.12 (python-build-standalone, glibc >= 2.17), the CATRINA source and every
dependency installed from manylinux2014 wheels (glibc 2.17: CentOS 7 and newer), the interface (PySide6, which
needs glibc 2.28) and VTK, block2 (DMRG) with MKL, and one small wrapper per program in bin/ that starts the
program with that Python only (-E -s: the PYTHONPATH, PYTHONHOME and ~/.local of the cluster are ignored).
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = "3.12"
CORE = ["numpy>=1.24,<3", "scipy>=1.10,<2", "pyscf>=2.5,<2.16", "h5py>=3.8,<4", "psutil>=5.9,<8",
        "threadpoolctl>=3.1,<4", "matplotlib>=3.7,<4", "scikit-image>=0.20,<0.27", "rdkit>=2023.3",
        "numba>=0.59,<0.69", "basis_set_exchange>=0.11,<0.13", "jax>=0.4.30,<0.13", "cclib>=1.8,<2",
        "scipy-openblas32"]                    # BLAS of the precompiled zquatev
EXTRA = ["PySide6-Essentials>=6.5,<7", "shiboken6", "vtk>=9.2,<10", "block2>=0.5.3,<0.6", "PyYAML>=6,<7",
         "mkl==2024.2.2", "tbb>=2021,<2022", "intel-openmp>=2024,<2025"]    # block2 needs mkl<=2024.2.2
P2014 = ["--platform", "manylinux2014_x86_64", "--platform", "manylinux_2_17_x86_64"]
P228 = P2014 + ["--platform", "manylinux_2_28_x86_64"]


def run(cmd, check=True, **kw):
    print("+", " ".join(map(str, cmd)), flush=True)
    subprocess.run(list(map(str, cmd)), check=check, **kw)


HEADER = r'''#!/bin/sh
# CATRINA @VERSION@ (build @BUILD@) - portable installation for Linux x86_64.
# Needs only sh, tar and xz. No root, no internet, no Python of the system.
#   sh THIS_FILE [--prefix DIR] [--force]       (default DIR: $HOME/catrina)
set -e
PREFIX="$HOME/catrina"; FORCE=0
while [ $# -gt 0 ]; do
  case "$1" in
    --prefix) PREFIX="$2"; shift 2 ;;
    --prefix=*) PREFIX="${1#--prefix=}"; shift ;;
    --force) FORCE=1; shift ;;
    -h|--help) sed -n '2,5p' "$0"; exit 0 ;;
    *) echo "unknown option $1"; exit 2 ;;
  esac
done
case "$(uname -m)" in x86_64|amd64) ;; *) echo "This file is for x86_64 Linux; this is $(uname -m)."; exit 1 ;; esac
command -v xz >/dev/null 2>&1 || { echo "xz is needed to unpack (it is on every Linux; try 'module load xz')"; exit 1; }
GLIBC=$(getconf GNU_LIBC_VERSION 2>/dev/null | awk '{print $2}')
echo "CATRINA @VERSION@: installing in $PREFIX (glibc ${GLIBC:-unknown})"
if [ -e "$PREFIX/bin/catrina-engine" ] && [ "$FORCE" != 1 ]; then
  echo "$PREFIX already holds CATRINA; use --force to replace it or --prefix for another folder"; exit 1
fi
mkdir -p "$PREFIX"
LINE=$(awk '/^__CATRINA_PORTABLE_PAYLOAD__$/{print NR + 1; exit 0}' "$0")
tail -n +"$LINE" "$0" | xz -dc | tar -xf - -C "$PREFIX"
cat > "$PREFIX/catrina-env.sh" <<EOF
# source this file to use CATRINA: puts the catrina-* commands on the PATH
export CATRINA_HOME="$PREFIX"
case ":\$PATH:" in *":$PREFIX/bin:"*) ;; *) export PATH="$PREFIX/bin:\$PATH" ;; esac
EOF
"$PREFIX/bin/catrina-pack" || { echo "the installation could not start its Python"; exit 1; }
echo
echo "Done. To use CATRINA in this shell and in your jobs:"
echo "    source $PREFIX/catrina-env.sh"
echo "(add that line to ~/.bashrc to have it always). Test: catrina-engine --self-test"
exit 0
__CATRINA_PORTABLE_PAYLOAD__
'''

WRAPPER = '''#!/bin/sh
# CATRINA program {prog}: runs with the Python of this installation only
HERE=$(cd "$(dirname "$0")/.." && pwd)
export CATRINA_HOME="$HERE"
export PYTHONNOUSERSITE=1
exec "$HERE/python/bin/python3" -E -s -X utf8 -m catrina.programs {prog} "$@"
'''


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT.parent / "out"))
    ap.add_argument("--wheels", default="", help="folder to keep/reuse the downloaded wheels")
    ap.add_argument("--level", type=int, default=9, help="xz compression level (9 = smallest)")
    ap.add_argument("--keep-tree", default="", help="also keep the unpacked tree in this folder (for tests)")
    a = ap.parse_args()
    sys.path.insert(0, str(ROOT / "src"))
    import catrina
    version = ".".join(catrina.__version__.split(".")[:2])
    commit = subprocess.check_output(["git", "-C", str(ROOT), "log", "-1", "--format=%h"], text=True).strip()
    work = Path(tempfile.mkdtemp(prefix="catrina_portable_"))
    wh = Path(a.wheels) if a.wheels else work / "wheels"
    (wh / "core").mkdir(parents=True, exist_ok=True); (wh / "extra").mkdir(parents=True, exist_ok=True)
    tree = work / "catrina"
    try:
        # 1. Python: a relocatable python-build-standalone CPython (glibc >= 2.17)
        pydir = work / "pythons"
        run(["uv", "python", "install", PY, "--install-dir", pydir, "--no-bin"])
        src = next(p for p in pydir.iterdir() if p.is_dir() and p.name.startswith("cpython-" + PY))
        shutil.copytree(src, tree / "python", symlinks=True)
        py = tree / "python" / "bin" / "python3"
        for m in (tree / "python" / "lib").glob("python*/EXTERNALLY-MANAGED"):
            m.unlink()                      # this Python belongs to CATRINA: pip may install into it
        # 2. wheels: the core at manylinux2014 (glibc 2.17); interface/VTK/DMRG as published
        dl = [py, "-m", "pip", "download", "--only-binary=:all:", "--python-version", PY,
              "--implementation", "cp", "-q"]
        run(dl + P2014 + ["-d", wh / "core"] + CORE)
        run(dl + P228 + ["--no-deps", "-d", wh / "extra"] + EXTRA)
        # 3. install: core with its dependencies from the local wheels only, extras without touching the core
        pip = [py, "-m", "pip", "install", "--no-index", "--no-warn-script-location", "--disable-pip-version-check",
               "--root-user-action=ignore", "-q"]
        run(pip + ["--find-links", wh / "core"] + CORE)
        run(pip + ["--no-deps", "--find-links", wh / "extra"] + EXTRA)
        zq = ROOT / "installer" / "wheels" / "zquatev-0.2.2-py3-none-manylinux2014_x86_64.whl"
        run(pip + ["--no-deps", zq])
        srcdir = work / "src"; srcdir.mkdir()
        arch = subprocess.check_output(["git", "-C", str(ROOT), "archive", "--format=tar", "HEAD"])
        with tarfile.open(fileobj=__import__("io").BytesIO(arch)) as t:
            t.extractall(srcdir, filter="data")
        for f in srcdir.rglob("*.py"):
            t = f.read_text(errors="ignore")
            if "@BUILD@" in t:
                f.write_text(t.replace("@BUILD@", commit))
        run([py, "-m", "pip", "install", "-q", "--no-deps", "--no-warn-script-location", srcdir])
        # docs, examples and the validation file next to the programs
        for d in ("docs/CATRINA_manual.pdf", "validation", "examples", "README.md", "LICENSE"):
            s = srcdir / d
            if s.is_dir():
                shutil.copytree(s, tree / "share" / Path(d).name)
            elif s.exists():
                (tree / "share").mkdir(exist_ok=True); shutil.copy2(s, tree / "share" / Path(d).name)
        # 4. wrappers: one per program, relative paths only (the folder can be moved or copied)
        (tree / "bin").mkdir()
        from catrina import programs
        for prog in programs.ENTRY:
            w = tree / "bin" / prog
            w.write_text(WRAPPER.format(prog=prog)); w.chmod(0o755)
        # 5. cleanup (static libraries, debug symbols, headers: not needed to run) and byte-compilation
        lib = tree / "python" / "lib"
        for pat in ("*.a", "*.dbg"):
            for p in lib.glob(pat):
                p.unlink()
        for d in ("cmake", "pkgconfig"):
            shutil.rmtree(lib / d, ignore_errors=True)
        shutil.rmtree(tree / "python" / "lib" / f"python{PY}" / "test", ignore_errors=True)
        # (a few files of third-party test suites do not compile; they are not used)
        run([py, "-W", "ignore", "-m", "compileall", "-q", "-j", "0", tree / "python" / "lib"], check=False,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        run([tree / "bin" / "catrina-pack"])
        if a.keep_tree:
            dst = Path(a.keep_tree)
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(tree, dst, symlinks=True)
        # 6. one file: header + tar.xz
        out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
        dest = out / f"CATRINA_v{version}_portable_linux-x86_64.sh"
        payload = work / "payload.tar.xz"
        run(["sh", "-c", f"tar -C {tree} -cf - . | xz -T0 -{a.level} > {payload}"])
        with open(dest, "wb") as fh:
            fh.write(HEADER.replace("@VERSION@", version).replace("@BUILD@", commit).encode())
            with open(payload, "rb") as pf:
                shutil.copyfileobj(pf, fh)
        dest.chmod(0o755)
        size_tree = sum(f.stat().st_size for f in tree.rglob("*") if f.is_file() and not f.is_symlink())
        print(f"{dest}  ({dest.stat().st_size / 1e6:.0f} MB; {size_tree / 1e9:.2f} GB unpacked; build {commit})")
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
