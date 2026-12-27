"""catrina-render: the Blender renderer of CATRINA (engine of ALEBRIJE).

    catrina-render check [--test]          which Blender is used (and a test render with --test)
    catrina-render install [--dest DIR]    a render environment: Python 3.13 + the bpy module (Blender 5.3)
    catrina-render cubes FILE.cube ...     ray-traced isosurfaces of cube files (as catrina-field render --engine blender)
    catrina-render cite                    what to cite when these images are used

Every image made with --render blender (catrina-scf), --formats blender (catrina-field cube) or this program
comes from the Blender engine of ALEBRIJE; please cite

    Y. Barrera, C. A. S. Jimenez-Rosas, J. I. Salazar-Barrientos, T. Rocha-Rinza, J. S. M. Anderson,
    "ALEBRIJE: Watching Where Molecules React as Electrons Flow In and Out", J. Comput. Chem. (submitted, 2026),

Blender (Blender Foundation) and blmol (C. S. Hartley, github.com/scotthartley/blmol).
"""
from __future__ import annotations

import argparse
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

BPY_VERSION = "5.3.1"           # the bpy wheel of PyPI tested with CATRINA (needs Python 3.13, glibc >= 2.28)
BPY_PYTHON = "3.13"


def _glibc():
    try:
        v = platform.libc_ver()[1]
        return tuple(int(x) for x in v.split(".")[:2]) if v else None
    except ValueError:
        return None


def check(test=False, log=print):
    from catrina import render as R
    b = R.find_blender(refresh=True)
    if b is None:
        log("Blender: not found")
        for t in R.tried_candidates():
            log(f"  tried {t['cmd']} ({t['source']}, {t['kind']}): {t['why']}")
        log("  install: catrina-render install   (or blender.org; then CATRINA_BLENDER=/path/to/blender)")
        return 1
    log(f"Blender {b['version']}: {b['cmd']}  ({b['kind']}; found by: {b['source']})")
    log(f"render threads: {R.threads_default()}")
    if test:
        import numpy as np
        import tempfile
        d = Path(tempfile.mkdtemp(prefix="catrina_render_test_"))
        job = R.Job(d, "320x180", samples=8, threads=min(4, R.threads_default()))
        mol = R.molecule_spec([1, 1], np.array([[0, 0, -0.7], [0, 0, 0.7]]))
        g = np.linspace(-3, 3, 24)
        X, Y, Z = np.meshgrid(g, g, g, indexing="ij")
        V = np.exp(-np.sqrt(X ** 2 + Y ** 2 + (Z - 0.7) ** 2)) + np.exp(-np.sqrt(X ** 2 + Y ** 2 + (Z + 0.7) ** 2))
        vf = R.iso_mesh(V, (-3, -3, -3), np.eye(3) * (g[1] - g[0]), 0.4)
        job.scene("test", d / "test.png", molecule=mol,
                  surfaces=[{"verts": vf[0], "faces": vf[1], "color": R.TEAL, "roughness": 0.2, "metallic": 0.5}])
        t0 = time.time()
        try:
            out = job.run(log=lambda *a: None)
        except Exception as exc:
            log(f"test render: FAILED ({exc}); see {d}/blender_render.log")
            return 2
        if "test" not in out:
            log(f"test render: FAILED; see {d}/blender_render.log")
            return 2
        log(f"test render: OK ({time.time() - t0:.1f} s, {out['test']})")
    return 0


def install(dest=None, log=print):
    """Python 3.13 with bpy in DEST/venv (uv when it is on the PATH or in CATRINA-cluster, else python3.13 -m venv)."""
    home = os.environ.get("CATRINA_HOME")
    dest = Path(dest or (Path(home) / "blender" if home else Path.home() / ".local" / "share" / "catrina" / "blender"))
    g = _glibc()
    if sys.platform.startswith("linux") and g is not None and g < (2, 28):
        log(f"this system has glibc {g[0]}.{g[1]}; the bpy module of PyPI needs glibc >= 2.28. Use a Blender 3.3 LTS "
            "executable (blender.org: it runs on glibc 2.17) and point CATRINA_BLENDER to it.")
        return 2
    dest.mkdir(parents=True, exist_ok=True)
    venv = dest / "venv"
    uv = shutil.which("uv") or next((str(p) for p in [Path(home or "/nonexistent") / "bin" / "uv",
                                                       Path(home or "/nonexistent") / "tools" / "uv"] if p.exists()), None)
    py = venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not py.exists():
        if uv:
            env = dict(os.environ, UV_PYTHON_INSTALL_DIR=str(dest / "python"))
            subprocess.check_call([uv, "python", "install", BPY_PYTHON], env=env)
            subprocess.check_call([uv, "venv", "--python", BPY_PYTHON, str(venv)], env=env)
        else:
            p13 = shutil.which("python3.13") or shutil.which("py")
            if not p13:
                log("needs uv (https://docs.astral.sh/uv) or a python3.13 on the PATH")
                return 2
            cmd = [p13] + (["-3.13"] if p13.endswith("py") or p13.endswith("py.exe") else []) + ["-m", "venv", str(venv)]
            subprocess.check_call(cmd)
    log(f"installing bpy {BPY_VERSION} (about 430 MB) into {venv}")
    if uv:
        subprocess.check_call([uv, "pip", "install", "--python", str(py), f"bpy=={BPY_VERSION}", "numpy"])
    else:
        subprocess.check_call([str(py), "-m", "pip", "install", f"bpy=={BPY_VERSION}", "numpy"])
    v = subprocess.run([str(py), "-c", "import bpy; print(bpy.app.version_string)"], capture_output=True, text=True)
    if v.returncode != 0:
        log("bpy does not import:\n" + v.stderr[-2000:])
        return 2
    log(f"Blender {v.stdout.strip()} ready: {py}")
    if not home or Path(home) not in dest.parents:
        log(f"tell CATRINA where it is (add it to your shell profile):  export CATRINA_BLENDER={py}")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(prog="catrina-render", description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check", help="which Blender is used")
    c.add_argument("--test", action="store_true", help="also render a small test image")
    i = sub.add_parser("install", help="Python 3.13 + bpy (Blender as a module)")
    i.add_argument("--dest", default=None)
    k = sub.add_parser("cubes", help="ray-traced isosurfaces of cube files")
    k.add_argument("files", nargs="+")
    k.add_argument("--resolution", default="4k")
    k.add_argument("--samples", type=int, default=None)
    sub.add_parser("cite", help="what to cite")
    a = ap.parse_args(argv)
    if a.cmd == "check":
        return check(a.test)
    if a.cmd == "install":
        return install(a.dest)
    if a.cmd == "cubes":
        from catrina.fieldops import _render_blender
        return _render_blender(a.files, a.resolution, a.samples)
    if a.cmd == "cite":
        from catrina import render as R
        print(R.CITE_NOTE)
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
