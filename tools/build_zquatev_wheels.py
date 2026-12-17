"""Build portable zquatev wheels for Linux (x86_64, aarch64) and macOS (arm64, x86_64), so that CATRINA
installs on any computer without a compiler, CMake or system BLAS/LAPACK.

    python tools/build_zquatev_wheels.py --src <zquatev source folder> --dest installer/wheels

* compiler: zig (pip package 'ziglang'), cross-compiling for glibc 2.17 (manylinux2014) and macOS 11;
  libc++ and the compiler runtime are linked statically;
* BLAS/LAPACK: the OpenBLAS of the 'scipy-openblas32' wheels (the library SciPy and NumPy use), whose
  symbols carry the prefix 'scipy_': the 11 BLAS/LAPACK routines zquatev calls are renamed at compile time;
  the wheel depends on scipy-openblas32 and zquatev.py loads that library before libzquatev;
* the wheel is 'py3-none-<platform>' (the library is loaded with ctypes, no Python ABI), so one wheel per
  platform serves every Python version.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

ROUTINES = ["zaxpy", "zgemm", "zgemv", "zgerc", "zgeru", "zhbev", "zlarfg", "zlartg", "zrot", "zscal", "ztrmv"]
SOURCES = ["zquatev.cc", "blocked.cc", "unblocked.cc", "transpose.cc", "wrapper.cc"]
VERSION = "0.2.2"
TARGETS = {
    # wheel platform tag: (zig target, pip platform of scipy-openblas32, library name, output name)
    "manylinux2014_x86_64": ("x86_64-linux-gnu.2.17", "manylinux2014_x86_64", "libscipy_openblas.so", "libzquatev.so"),
    "manylinux2014_aarch64": ("aarch64-linux-gnu.2.17", "manylinux2014_aarch64", "libscipy_openblas.so",
                              "libzquatev.so"),
    "macosx_11_0_arm64": ("aarch64-macos.11.0", "macosx_11_0_arm64", "libscipy_openblas.dylib", "libzquatev.dylib"),
    "macosx_11_0_x86_64": ("x86_64-macos.11.0", "macosx_10_9_x86_64", "libscipy_openblas.dylib",
                           "libzquatev.dylib"),
}

LOADER = """# portable build (CATRINA): BLAS/LAPACK from the scipy-openblas32 wheel, loaded first so that the
# dependency of libzquatev is found wherever pip put that wheel
try:
    import scipy_openblas32 as _sob
    for _n in ('libscipy_openblas.so', 'libscipy_openblas.dylib'):
        _p = os.path.join(_sob.get_lib_dir(), _n)
        if os.path.exists(_p):
            ctypes.CDLL(_p, mode=ctypes.RTLD_GLOBAL)
except Exception:
    pass
"""


def openblas_lib(pip_platform, work):
    d = Path(work) / pip_platform
    d.mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.executable, "-m", "pip", "download", "--no-deps", "--only-binary", ":all:", "--platform",
                    pip_platform, "--python-version", "3.12", "scipy-openblas32", "-d", str(d)], check=True)
    whl = next(d.glob("scipy_openblas32-*.whl"))
    with zipfile.ZipFile(whl) as z:
        z.extractall(d / "x")
    return d / "x" / "scipy_openblas32" / "lib"


def build(src, tag, work):
    zt, pp, libname, out = TARGETS[tag]
    lib = openblas_lib(pp, work)
    defs = [f"-D{r}_=scipy_{r}_" for r in ROUTINES]
    o = Path(work) / tag / out
    cmd = [sys.executable, "-m", "ziglang", "c++", "-target", zt, "-O2", "-fPIC", "-shared", "-std=c++11", *defs,
           *[str(Path(src) / "src" / s) for s in SOURCES], f"-I{Path(src) / 'src'}", f"-L{lib}", "-lscipy_openblas",
           "-o", str(o)]
    if "linux" in zt:
        cmd.append("-Wl,-rpath,$ORIGIN/../scipy_openblas32/lib")
    else:
        cmd += ["-Wl,-rpath,@loader_path/../scipy_openblas32/lib"]
    print(" ".join(cmd[:6]), "...", flush=True)
    subprocess.run(cmd, check=True)
    return o


def _record_line(path, data):
    h = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
    return f"{path},sha256={h},{len(data)}"


def wheel(src, tag, libfile, dest):
    py = (Path(src) / "zquatev" / "zquatev.py").read_text()
    marker = "libzquatev = ctypes.CDLL("
    py = py.replace(marker, LOADER + marker, 1)
    files = {
        "zquatev/__init__.py": (Path(src) / "zquatev" / "__init__.py").read_bytes(),
        "zquatev/zquatev.py": py.encode(),
        f"zquatev/{libfile.name}": libfile.read_bytes(),
    }
    lic = next((p for p in (Path(src) / "LICENSE", Path(src) / "zquatev" / "LICENSE") if p.exists()), None)
    if lic:
        files["zquatev/LICENSE"] = lic.read_bytes()
    di = f"zquatev-{VERSION}.dist-info"
    files[f"{di}/METADATA"] = (f"Metadata-Version: 2.1\nName: zquatev\nVersion: {VERSION}\n"
                               "Summary: Quaternionic matrix diagonalization (portable build for CATRINA)\n"
                               "Home-page: https://github.com/sunqm/zquatev\nLicense: BSD-2-Clause\n"
                               "Requires-Dist: numpy\nRequires-Dist: scipy-openblas32\n").encode()
    files[f"{di}/WHEEL"] = (f"Wheel-Version: 1.0\nGenerator: catrina-build-zquatev\nRoot-Is-Purelib: false\n"
                            f"Tag: py3-none-{tag}\n").encode()
    files[f"{di}/top_level.txt"] = b"zquatev\n"
    rec = [_record_line(k, v) for k, v in files.items()] + [f"{di}/RECORD,,"]
    files[f"{di}/RECORD"] = ("\n".join(rec) + "\n").encode()
    out = Path(dest) / f"zquatev-{VERSION}-py3-none-{tag}.whl"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for k, v in files.items():
            zi = zipfile.ZipInfo(k, date_time=(2026, 12, 9, 0, 0, 0))
            zi.external_attr = (0o755 if k.endswith((".so", ".dylib")) else 0o644) << 16
            z.writestr(zi, v, zipfile.ZIP_DEFLATED)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dest", default=str(Path(__file__).resolve().parents[1] / "installer" / "wheels"))
    ap.add_argument("--targets", default=",".join(TARGETS))
    a = ap.parse_args()
    Path(a.dest).mkdir(parents=True, exist_ok=True)
    work = tempfile.mkdtemp()
    for tag in a.targets.split(","):
        (Path(work) / tag).mkdir(parents=True, exist_ok=True)
        lib = build(a.src, tag, work)
        print("wheel:", wheel(a.src, tag, lib, a.dest))
    shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
