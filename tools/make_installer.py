"""Build the two light installers of CATRINA from the committed source (git HEAD).

    python tools/make_installer.py [--out DIR]

CATRINA-desktop - the interface on any computer:
    CATRINA_v<version>_desktop.sh           Linux and macOS (installer/install_catrina.sh + source)
    CATRINA_v<version>_desktop_windows.bat  Windows
CATRINA-cluster - the folder catrina-cluster/ for Linux clusters:
    CATRINA_v<version>_cluster.sh           (installer/install_cluster.sh + source)

Each carries only the CATRINA source it needs (a few MB); Python and every library are downloaded when the
installer runs, for that computer (desktop) or as native Linux binaries for clusters (cluster).
"""
import argparse
import io
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
UV_EMBED = []                    # uv is downloaded by the installers (keeps them light)
# not needed by an installed CATRINA: the manual sources and figures, validation bundles. The tests and tools
# ARE shipped (0.7 MB): catrina-validate and catrina-atlas --verify reproduce the atlas evidence from them.
COMMON_SKIP = ("docs/", "validation/bundles/", "examples/screenshots/", ".github/")
SKIP = {"desktop": COMMON_SKIP + ("installer/windows_wheels/",),
        "windows": COMMON_SKIP + ("installer/wheels/",),
        "cluster": COMMON_SKIP + ("installer/windows_wheels/", "examples/", "src/catrina/resources/CATRINA_manual.pdf",
                                  "installer/wheels/zquatev-0.2.2-py3-none-manylinux2014_aarch64.whl")}
KEEP = {"cluster": ("tools/build_cluster.py",)}


def _keep(name, kind):
    if any(name == k or name.startswith(k) for k in KEEP.get(kind, ())):
        return True
    return not any(name == s.rstrip("/") or name.startswith(s) for s in SKIP[kind])


def _payload(tar_bytes, kind, prefix=""):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz", compresslevel=9) as out, \
            tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:") as src:
        for m in src.getmembers():
            if _keep(m.name, kind):
                out.addfile(m, src.extractfile(m) if m.isfile() else None)
    return buf.getvalue()
UV_VERSION = "0.13.13"           # tested; the installer downloads this same version for the other platforms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT.parent / "out"))
    ap.add_argument("--uv-dir", default="", help="folder with uv-<target>.tar.gz to embed (else downloaded)")
    a = ap.parse_args()
    sys.path.insert(0, str(ROOT / "src"))
    import catrina
    version = ".".join(catrina.__version__.split(".")[:2])
    commit = subprocess.check_output(["git", "-C", str(ROOT), "log", "-1", "--format=%h"], text=True).strip()
    tar_bytes = subprocess.check_output(["git", "-C", str(ROOT), "archive", "--format=tar", "HEAD"])
    payload = _payload(tar_bytes, "desktop")
    head = (ROOT / "installer" / "install_catrina.sh").read_text().replace("@BUILD@", commit).replace("@VERSION@",
                                                                                                    version).replace("@UV_VERSION@", UV_VERSION)
    assert head.rstrip().endswith("__CATRINA_PAYLOAD_BELOW__")
    dest = Path(a.out) / f"CATRINA_v{version}_desktop.sh"
    dest.parent.mkdir(parents=True, exist_ok=True)
    with open(dest, "wb") as fh:
        fh.write(head.rstrip("\n").encode() + b"\n")
        fh.write(payload)
    dest.chmod(0o755)
    print(f"{dest}  ({dest.stat().st_size / 1e6:.1f} MB, build {commit})")
    # cluster
    head = (ROOT / "installer" / "install_cluster.sh").read_text().replace("@BUILD@", commit).replace(
        "@VERSION@", version).replace("@UV_VERSION@", UV_VERSION)
    cdest = Path(a.out) / f"CATRINA_v{version}_cluster.sh"
    with open(cdest, "wb") as fh:
        fh.write(head.rstrip("\n").encode() + b"\n")
        fh.write(_payload(tar_bytes, "cluster"))
    cdest.chmod(0o755)
    print(f"{cdest}  ({cdest.stat().st_size / 1e6:.1f} MB, build {commit})")
    # Windows: a .bat with the ZIP of the source tree in base64 after the marker line (cmd stops at 'exit /b'
    # before reaching it; PowerShell decodes it and runs installer\install_windows.bat of the unpacked tree)
    import base64
    import zipfile
    zbuf = io.BytesIO()
    with zipfile.ZipFile(zbuf, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z, \
            tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:") as src:
        for m in src.getmembers():
            if m.isfile() and _keep(m.name, "windows"):
                zi = zipfile.ZipInfo(f"CATRINA_v{version}/{m.name}", time.localtime(m.mtime)[:6])
                zi.external_attr = (m.mode & 0xFFFF) << 16
                zi.compress_type = zipfile.ZIP_DEFLATED
                z.writestr(zi, src.extractfile(m).read())
    zip_bytes = zbuf.getvalue()
    bat = (ROOT / "installer" / "install_catrina_windows.bat").read_text().replace("@BUILD@", commit).replace(
        "@VERSION@", version)
    b64 = base64.encodebytes(zip_bytes)  # 76-character lines; FromBase64String ignores the line breaks
    wdest = Path(a.out) / f"CATRINA_v{version}_desktop_windows.bat"
    with open(wdest, "wb") as fh:
        fh.write(bat.rstrip("\n").replace("\r\n", "\n").replace("\n", "\r\n").encode() + b"\r\n")
        fh.write(b"__CATRINA_PAYLOAD_BELOW__\r\n")
        fh.write(b64)
    print(f"{wdest}  ({wdest.stat().st_size / 1e6:.1f} MB, build {commit})")


if __name__ == "__main__":
    main()
