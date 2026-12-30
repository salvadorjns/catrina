"""CATRINA 1.0 - second stage of the Windows installer (run by install_windows.bat).

The batch file only finds or downloads a private Python; everything else happens here, in Python,
so that every step is logged, every failure is explained and the same code can be tested:

  1. checks Windows (64-bit, Windows 10 1809 or newer) and the free disk space;
  2. creates the CATRINA environment  %LOCALAPPDATA%\\CATRINA\\venv  (re-created if broken);
  3. installs CATRINA and all its libraries with pip (two retries), then the Windows build of
     zquatev shipped in installer\\windows_wheels;
  4. checks that every module imports, that Qt can open a window and draw, and runs the
     analysis self-test;
  5. creates the shortcuts (desktop and Start menu); if Windows does not allow it, a
     CATRINA.bat launcher is put on the desktop instead;
  6. writes "CATRINA diagnose.bat", which collects a report for the developers.

Usage:  python windows_setup.py --src <CATRINA folder> [--root <install folder>] [--no-shortcut]
Log:    <root>\\install.log  (appended)
"""
from __future__ import annotations

import argparse
import os
import platform
import shutil
import subprocess
import sys
import textwrap
import time
from pathlib import Path

LOG = None


def log(msg: str = "", level: str = "") -> None:
    line = f"{level}{msg}"
    print(line, flush=True)
    if LOG is not None:
        try:
            with open(LOG, "a", encoding="utf-8") as fh:
                fh.write(time.strftime("%H:%M:%S ") + line + "\n")
        except OSError:
            pass


def step(n: int, title: str) -> None:
    log()
    log(f"==> Step {n}: {title}")


def fail(msg: str, hint: str = "") -> None:
    log()
    log("ERROR: " + msg)
    if hint:
        for ln in textwrap.wrap(hint, 92):
            log("       " + ln)
    log(f"The full log is in {LOG}")
    sys.exit(1)


def run(cmd: list[str], what: str, retries: int = 0, env=None) -> int:
    """Run a command, stream its output to the console and the log, return its exit code."""
    code = 1
    for attempt in range(retries + 1):
        if attempt:
            log(f"    retrying ({attempt}/{retries}) ...")
            time.sleep(5)
        log("    $ " + " ".join(f'"{c}"' if " " in c else c for c in cmd))
        try:
            p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env,
                                 creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except OSError as exc:
            log(f"    could not start: {exc}")
            continue
        for raw in p.stdout:
            log("    " + raw.decode("utf-8", errors="replace").rstrip())
        p.wait()
        code = p.returncode
        if code == 0:
            return 0
        log(f"    {what} failed with exit code {code}")
    return code


def under_wine() -> bool:
    try:
        import winreg
        winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\Wine").Close()
        return True
    except Exception:
        return False


CHECK = r'''
import importlib, os, sys
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
bad = []
for m in ["numpy", "scipy", "h5py", "psutil", "pyscf", "zquatev", "matplotlib", "skimage", "rdkit",
          "catrina", "catrina.engine.core"]:
    try:
        importlib.import_module(m)
    except Exception as exc:
        bad.append("%s: %s: %s" % (m, type(exc).__name__, exc))
if bad:
    print("MODULES-FAILED"); print("\n".join(bad)); sys.exit(1)
print("modules: all import")
try:
    from PySide6.QtWidgets import QApplication, QLabel
    from PySide6.QtSvg import QSvgRenderer
    app = QApplication(["catrina-check"])
    w = QLabel("CATRINA"); w.resize(120, 40)
    ok = not w.grab().isNull()
    from catrina.gui.main_window import MainWindow   # imports every window of the interface
    print("Qt: window drawn" if ok else "Qt: grab failed")
except Exception as exc:
    print("QT-FAILED %s: %s" % (type(exc).__name__, exc)); sys.exit(3)
from catrina.engine import core
r = core._catrina_analysis_selftest(strict=False)
print("analysis self-test:", r["status"])
sys.exit(0 if r["status"] == "PASS" else 2)
'''


def make_shortcuts(root: Path, venv: Path, src: Path) -> None:
    pyw = venv / "Scripts" / "pythonw.exe"
    pyc = venv / "Scripts" / "python.exe"
    ico = root / "catrina.ico"
    shutil.copyfile(src / "src" / "catrina" / "resources" / "catrina.ico", ico)
    home = Path(os.environ.get("USERPROFILE", str(Path.home())))
    desktop = _known_folder("Desktop") or home / "Desktop"
    programs = _known_folder("Programs") or Path(os.environ.get("APPDATA", "")) / "Microsoft/Windows/Start Menu/Programs"
    docs = _known_folder("MyDocuments") or home / "Documents"
    def q(path):                      # a path inside a single-quoted PowerShell string
        return str(path).replace("'", "''")

    desktop_q, programs_q, docs_q, pyw_q, pyc_q, ico_q = map(q, (desktop, programs, docs, pyw, pyc, ico))
    ps = textwrap.dedent(f"""
        $ErrorActionPreference = 'Stop'
        $s = New-Object -ComObject WScript.Shell
        foreach ($d in @('{desktop_q}', '{programs_q}')) {{
          if (-not (Test-Path -LiteralPath $d)) {{ continue }}
          $l = $s.CreateShortcut((Join-Path $d 'CATRINA.lnk'))
          $l.TargetPath = '{pyw_q}'; $l.Arguments = '-X utf8 -m catrina'; $l.WorkingDirectory = '{docs_q}'
          $l.IconLocation = '{ico_q},0'; $l.Description = 'CATRINA - relativistic QTAIM'; $l.Save()
        }}
        if (Test-Path -LiteralPath '{programs_q}') {{
          $l = $s.CreateShortcut((Join-Path '{programs_q}' 'CATRINA (with console).lnk'))
          $l.TargetPath = '{pyc_q}'; $l.Arguments = '-X utf8 -m catrina'; $l.WorkingDirectory = '{docs_q}'
          $l.IconLocation = '{ico_q},0'; $l.Save()
        }}
        """)
    code = 1
    try:
        code = subprocess.call(["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", ps],
                               creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except OSError as exc:
        log(f"    PowerShell not available: {exc}")
    if code == 0 and (desktop / "CATRINA.lnk").exists():
        log(f"    shortcut: {desktop / 'CATRINA.lnk'}")
        log(f"    shortcut: {programs / 'CATRINA.lnk'}  (and 'CATRINA (with console)')")
        return
    # fallback: a launcher that needs nothing but cmd.exe
    bat = desktop / "CATRINA.bat"
    try:
        desktop.mkdir(parents=True, exist_ok=True)
        bat.write_text(f'@echo off\r\nstart "" "{pyw}" -X utf8 -m catrina %*\r\n', encoding="ascii", errors="replace")
        log(f"    Windows did not allow .lnk shortcuts; created the launcher {bat}")
    except OSError as exc:
        log(f"    could not create a launcher on the desktop ({exc}); start CATRINA with:  \"{pyw}\" -m catrina")


def _known_folder(name: str):
    """Desktop / Programs / Documents, also when they were moved (OneDrive, other drive)."""
    try:
        import winreg
        key = winreg.OpenKey(winreg.HKEY_CURRENT_USER,
                             r"Software\Microsoft\Windows\CurrentVersion\Explorer\User Shell Folders")
        reg = {"Desktop": "Desktop", "Programs": "Programs", "MyDocuments": "Personal"}[name]
        val, _ = winreg.QueryValueEx(key, reg)
        return Path(os.path.expandvars(val))
    except Exception:
        return None


def write_diagnose(root: Path, venv: Path) -> Path:
    bat = root / "CATRINA diagnose.bat"
    bat.write_text("@echo off\r\n"
                   f'"{venv / "Scripts" / "python.exe"}" -X utf8 -m catrina.diagnose\r\n'
                   "pause\r\n", encoding="ascii", errors="replace")
    # the evidence this Windows installation can produce about itself, in one zip to send to the developers
    chk = root / "CATRINA platform check.bat"
    chk.write_text("@echo off\r\n"
                   "cd /d \"%USERPROFILE%\\Desktop\"\r\n"
                   f'"{venv / "Scripts" / "python.exe"}" -X utf8 -m catrina.platform_check --quick\r\n'
                   "echo.\r\necho Send the catrina_platform_*.zip file on your Desktop to the developers.\r\n"
                   "pause\r\n", encoding="ascii", errors="replace")
    return bat


def gpu_optional(vpy, env):
    """NVIDIA card present: install CuPy (optional; CATRINA validates it before using it). Never fatal."""
    import shutil as _sh
    smi = _sh.which("nvidia-smi")
    if not smi:
        log("    no NVIDIA card found: CATRINA will use the processor only (that is fine)")
        return
    try:
        out = subprocess.run([smi], capture_output=True, text=True, timeout=15,
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout
    except Exception:
        out = ""
    import re as _re
    m = _re.search(r"CUDA Version:\s*(\d+)", out)
    major = int(m.group(1)) if m else 0
    pkg = "cupy-cuda12x" if major >= 12 else ("cupy-cuda11x" if major == 11 else "")
    if not pkg:
        log("    NVIDIA card found but its driver is too old for CuPy (CUDA 11 or newer); processor only")
        return
    log(f"    NVIDIA card found (CUDA {major}): installing {pkg} for GPU acceleration (optional)")
    if run([str(vpy), "-m", "pip", "install", "--prefer-binary", pkg], f"{pkg} (optional)", retries=1, env=env) != 0:
        log("    CuPy could not be installed: CATRINA will use the processor only (nothing else changes)")

def install_online(vpy, src, root, env, win):
    step(3, "installing CATRINA and its libraries (about 1 GB; 5-20 minutes)")
    code = run([str(vpy), "-m", "pip", "install", "--prefer-binary", "--upgrade", "--log", str(root / "pip.log"),
                str(src)], "pip install", retries=2, env=env)
    if code != 0:
        fail("pip could not install CATRINA (see the messages above and pip.log).",
             "Most often: no internet or a proxy (see above), an antivirus blocking files, or a user folder "
             "path that is too long; in that case run:  install_windows.bat --root C:\\CATRINA")
    # same version number as a copy already installed: force the files of THIS package in place
    if run([str(vpy), "-m", "pip", "install", "--no-deps", "--force-reinstall", str(src)],
           "CATRINA files of this package", env=env) != 0:
        fail("pip could not replace the installed CATRINA files (close CATRINA and run the installer again).")
    wheels = sorted((src / "installer" / "windows_wheels").glob("zquatev-*-win_amd64.whl"))
    if win and not wheels:
        fail("installer\\windows_wheels\\zquatev-*.whl is missing from the package.")
    if win and run([str(vpy), "-m", "pip", "install", "--no-deps", "--force-reinstall", str(wheels[-1])],
                   "zquatev") != 0:
        fail("could not install zquatev.")
    run([str(vpy), "-m", "pip", "install", "--prefer-binary", "pytest>=7"], "pytest (catrina-validate)", retries=1)
    run([str(vpy), "-m", "pip", "install", "--prefer-binary", "trexio>=2.4", "qcelemental>=0.25", "ipie>=0.7", "mcfun>=0.3"],
        "trexio and qcelemental (catrina-convert --trexio / --qcschema)", retries=1)
    if shutil.which("cmake") and shutil.which("git") and (shutil.which("cl") or shutil.which("gcc")):
        run([str(vpy), "-m", "catrina.f12", "build"], "libcint with F12 integrals (--correlation mp2-f12)", retries=0)
    else:
        print("MP2-F12 needs libcint built with its F12 integrals: install Git, CMake and a C compiler (Visual "
              "Studio Build Tools or MSYS2 gcc) and run  catrina-f12 build  (untested on Windows).")
    # pyscf-properties built from github pyscf/properties 4eee5a4: PyPI's 0.1.0 predates PySCF 2.15's CPHF solver
    pp = sorted((src / "installer" / "windows_wheels").glob("pyscf_properties-*.whl"))
    if pp:
        run([str(vpy), "-m", "pip", "install", "--no-deps", "--force-reinstall", str(pp[-1])], "pyscf-properties")
    if run([str(vpy), "-m", "pip", "install", "--prefer-binary", "block2>=0.5.3"], "block2 (optional DMRG)") != 0:
        print("block2 could not be installed: DMRG will be unavailable; everything else works.")
    gpu_optional(vpy, env)
    if run([str(vpy), "-m", "pip", "install", "--prefer-binary", "vtk>=9.2", "Pillow"], "VTK viewer (optional)") != 0:
        print("VTK could not be installed: CATRINA's own 3D viewer is used.")
    # Blender for the 3D images (renderer of ALEBRIJE): the one installed on this computer (Program Files) is
    # used; without it, the bpy module goes into <root>\blender (Python 3.13, about 1 GB) when uv is available
    chk = subprocess.run([str(vpy), "-m", "catrina.programs", "catrina-render", "check"], capture_output=True, text=True,
                         env=env)
    if chk.stdout.startswith("Blender "):
        log("    " + chk.stdout.splitlines()[0])
    elif run([str(vpy), "-m", "catrina.programs", "catrina-render", "install", "--dest", str(root / "blender")],
             "Blender (bpy, optional)", env=env) != 0:
        print("Blender was not installed: the 3D images use matplotlib. Install Blender from blender.org (CATRINA "
              "finds it in Program Files) or run:  catrina-render install")


def main() -> None:
    global LOG
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--root", default=str(Path(os.environ.get("LOCALAPPDATA", Path.home())) / "CATRINA"))
    ap.add_argument("--no-shortcut", action="store_true")
    ap.add_argument("--offline", default="", help="wheelhouse made with tools/build_wheelhouse.py (no network)")
    a = ap.parse_args()
    src, root = Path(a.src).resolve(), Path(a.root)
    root.mkdir(parents=True, exist_ok=True)
    LOG = root / "install.log"
    log("=" * 78)
    log(f"CATRINA 1.0 installation  {time.strftime('%Y-%m-%d %H:%M:%S')}")
    log(f"package folder: {src}")
    log(f"install folder: {root}")
    log(f"Python: {sys.executable}  {sys.version.split()[0]}")

    step(1, "checking Windows")
    wine = under_wine()
    try:
        wv = sys.getwindowsversion()
        log(f"    Windows {wv.major}.{wv.minor} build {wv.build}{' (Wine)' if wine else ''}, {platform.machine()}")
        if not wine and (wv.major < 10 or wv.build < 17763):
            fail("CATRINA needs Windows 10 version 1809 (October 2018) or newer.",
                 "Run Windows Update and try again. Qt 6, used for the interface, does not run on older Windows.")
    except AttributeError:
        log("    not Windows: this script is meant for Windows")
    if sys.maxsize < 2 ** 32:
        fail("this Python is 32-bit; CATRINA needs a 64-bit Windows and a 64-bit Python.")
    if not (src / "pyproject.toml").is_file():
        fail(f"{src} is not the CATRINA folder (pyproject.toml is missing).",
             "Extract the whole ZIP file (right click > Extract All) and run installer\\install_windows.bat from there.")
    free = shutil.disk_usage(root).free / 1e9
    log(f"    free disk space: {free:.1f} GB")
    if free < 2.5:
        fail(f"only {free:.1f} GB free on the disk of {root}; about 2.5 GB are needed.",
             "Free some space (Disk Cleanup) and run the installer again.")

    step(2, "creating the CATRINA environment")
    venv = root / "venv"
    win = sys.platform == "win32"
    vpy = venv / "Scripts" / "python.exe" if win else venv / "bin" / "python"   # non-Windows: for testing
    if vpy.exists() and subprocess.call([str(vpy), "-c", "import sys"],
                                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)) != 0:
        log("    the existing environment is broken: re-creating it")
        shutil.rmtree(venv, ignore_errors=True)
    if not vpy.exists():
        if run([sys.executable, "-m", "venv", str(venv)], "venv") != 0:
            fail("could not create the Python environment.",
                 "An antivirus may be blocking python.exe; allow it, or install into another folder with "
                 "install_windows.bat --root D:\\CATRINA.")
    env = dict(os.environ, PIP_DISABLE_PIP_VERSION_CHECK="1", PYTHONUTF8="1", PIP_NO_INPUT="1")
    if a.offline:
        step(3, "offline installation from the wheelhouse")
        wh = Path(a.offline).resolve()
        sys.path.insert(0, str(src / "tools"))
        from build_wheelhouse import verify
        bad = verify(wh)
        if bad:
            fail(f"wheelhouse checksum mismatch: {bad}", "Copy the wheelhouse folder again.")
        if run([str(vpy), "-m", "pip", "install", "--no-index", "--find-links", str(wh), "catrina[viz]"],
               "pip install (offline)", env=env) != 0 and \
                run([str(vpy), "-m", "pip", "install", "--no-index", "--find-links", str(wh), "catrina"],
                    "pip install (offline)", env=env) != 0:
            fail("offline installation failed.", "The wheelhouse must be built for Windows (tools/build_wheelhouse.py "
                 "--platform win_amd64 --python-version 3.12).")
    elif run([str(vpy), "-m", "pip", "install", "--upgrade", "pip", "setuptools", "wheel"], "pip update",
           retries=2, env=env) != 0:
        fail("pip could not reach the Python package index (https://pypi.org).",
             "Check the internet connection. Behind a proxy (university networks), set it first in a command "
             "window:  set HTTPS_PROXY=http://proxy.address:port  and run the installer from that window.")

    if not a.offline:
        install_online(vpy, src, root, env, win)

    step(4, "checking the installation")

    p = subprocess.run([str(vpy), "-X", "utf8", "-c", CHECK], capture_output=True, text=True, encoding="utf-8",
                       errors="replace", env=env, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    for ln in (p.stdout + p.stderr).splitlines():
        log("    " + ln)
    if p.returncode == 1:
        fail("some libraries do not import (see above).", "Run the installer again; if it persists send install.log.")
    if p.returncode == 3:
        if wine:
            log("    (Wine: Qt is not tested here)")
        else:
            fail("Qt (the interface library) cannot open a window on this computer.",
                 "Update the graphics driver and Windows. On remote desktops this usually works; please send "
                 "install.log to the developers.")
    if p.returncode == 2:
        log("    WARNING: the analysis self-test did not pass; please send install.log to the developers.")

    step(5, "shortcuts")
    if a.no_shortcut or not win:
        log("    skipped" + (" (--no-shortcut)" if a.no_shortcut else " (not Windows)"))
    else:
        make_shortcuts(root, venv, src)
    diag = write_diagnose(root, venv)
    log(f"    diagnosis tool: {diag}")

    log()
    log("CATRINA is installed. Start it from the CATRINA icon on the desktop or in the Start menu.")
    log(f"To check this installation and send the evidence: {root / 'CATRINA platform check.bat'}")
    log(f"Command line:  \"{vpy}\" -m catrina.engine molecule.gbw")
    log("ORCA (to make .gbw files): install it from https://orcaforum.kofo.mpg.de and choose its folder in")
    log("CATRINA > File > Settings.")


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except BaseException as exc:      # never die silently
        import traceback
        log("".join(traceback.format_exception(type(exc), exc, exc.__traceback__)))
        fail(f"unexpected problem: {type(exc).__name__}: {exc}")
