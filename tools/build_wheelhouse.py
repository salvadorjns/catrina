"""Build an offline wheelhouse for CATRINA: the CATRINA wheel and every dependency (and optional extras) as
binary wheels for a target platform and Python version, with SHA-256 checksums and a frozen requirements list.

    python tools/build_wheelhouse.py --dest wheelhouse [--extras viz,mpi] [--platform manylinux2014_x86_64
                                     --python-version 3.12]

Copy the folder to the computer without internet access and install with
    bash installer/install_linux.sh --offline wheelhouse          (Linux, WSL)
    installer\\install_windows.bat /offline wheelhouse              (Windows)
which runs  pip install --no-index --find-links wheelhouse catrina[extras]  (no network contact). Run on a
computer with internet access and the same operating system family as the target (or pass --platform and
--python-version; packages without binary wheels for that target are reported and must be built there).
"""
from __future__ import annotations

import argparse
import hashlib
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_checksums(dest):
    dest = Path(dest)
    lines = [f"{sha256(w)}  {w.name}" for w in sorted(dest.glob("*.whl"))]
    (dest / "SHA256SUMS").write_text("\n".join(lines) + "\n")
    return len(lines)


def verify(dest):
    """Check every wheel against SHA256SUMS; returns the list of mismatches."""
    dest = Path(dest)
    bad = []
    for line in (dest / "SHA256SUMS").read_text().splitlines():
        if not line.strip():
            continue
        h, name = line.split(None, 1)
        if not (dest / name).exists() or sha256(dest / name) != h:
            bad.append(name)
    return bad


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dest", default="wheelhouse")
    p.add_argument("--extras", default="viz", help="comma-separated extras (viz, mpi, dmrg, gpu)")
    p.add_argument("--platform", default=None)
    p.add_argument("--python-version", default=None)
    p.add_argument("--no-deps", action="store_true", help="only the CATRINA wheel (testing)")
    p.add_argument("--constraints", default=str(ROOT / "constraints" / "tested-versions.txt"),
                   help="pip constraints file (default: the tested versions; pass '' for the newest allowed versions)")
    p.add_argument("--verify", action="store_true", help="only verify an existing wheelhouse")
    a = p.parse_args(argv)
    dest = Path(a.dest).resolve()
    if a.verify:
        bad = verify(dest)
        print("wheelhouse OK" if not bad else f"checksum mismatch: {bad}")
        return 1 if bad else 0
    dest.mkdir(parents=True, exist_ok=True)
    subprocess.check_call([sys.executable, "-m", "pip", "wheel", "--no-deps", "-w", str(dest), str(ROOT)])
    if not a.no_deps:
        extras = f"[{a.extras}]" if a.extras else ""
        # installer/wheels: pyscf-properties (built from github, PyPI has only an older sdist) and zquatev
        cmd = [sys.executable, "-m", "pip", "download", "--only-binary=:all:", "-d", str(dest),
               "--find-links", str(ROOT / "installer" / ("windows_wheels" if (a.platform or "").startswith("win")
                                                         else "wheels"))]
        if a.constraints:
            cmd += ["-c", a.constraints]
        if a.platform:
            cmd += ["--platform", a.platform]
        if a.python_version:
            cmd += ["--python-version", a.python_version]
        wheel = next(dest.glob("catrina-*.whl"))
        subprocess.check_call(cmd + [f"{wheel}{extras}"])
    if a.platform and a.platform.startswith("win"):
        import shutil
        for w in (ROOT / "installer" / "windows_wheels").glob("*.whl"):    # zquatev for Windows (not on PyPI)
            shutil.copy(w, dest)
    import shutil
    for f in ("LICENSE", "THIRD_PARTY_LICENSES.md", "sbom.cdx.json", "constraints/tested-versions.txt"):
        if (ROOT / f).exists():
            shutil.copy(ROOT / f, dest / Path(f).name)        # licences and SBOM travel with the wheels
    n = write_checksums(dest)
    (dest / "requirements-frozen.txt").write_text(
        "\n".join(sorted(w.name.split("-")[0] + "==" + w.name.split("-")[1] for w in dest.glob("*.whl"))) + "\n")
    print(f"{n} wheels in {dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
