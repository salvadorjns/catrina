"""python -m catrina.diagnose : a report of this installation for the developers.

It lists the system, Python and library versions, tries to open a Qt window, runs the analysis
self-test, finds ORCA, and writes everything to catrina_diagnose.txt (in %LOCALAPPDATA%\\CATRINA
on Windows, ~/.catrina elsewhere) together with the end of crash.log and install.log."""
from __future__ import annotations

import importlib
import os
import platform
import sys
import time
import traceback
from pathlib import Path


def _dir() -> Path:
    base = os.environ.get("LOCALAPPDATA") if sys.platform == "win32" else None
    d = Path(base) / "CATRINA" if base else Path.home() / ".catrina"
    d.mkdir(parents=True, exist_ok=True)
    return d


def report() -> str:
    out = [f"CATRINA diagnosis  {time.strftime('%Y-%m-%d %H:%M:%S')}",
           f"platform: {platform.platform()}  machine: {platform.machine()}",
           f"python: {sys.executable}  {sys.version}",
           f"cwd: {os.getcwd()}  encoding: {sys.getfilesystemencoding()} utf8_mode={sys.flags.utf8_mode}"]
    for m in ("catrina", "numpy", "scipy", "pyscf", "zquatev", "h5py", "psutil", "matplotlib", "PySide6", "skimage",
              "rdkit"):
        try:
            mod = importlib.import_module(m)
            out.append(f"  {m:10s} {getattr(mod, '__version__', '?')}  {getattr(mod, '__file__', '')}")
        except Exception as exc:
            out.append(f"  {m:10s} FAILED: {type(exc).__name__}: {exc}")
    try:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication, QLabel
        app = QApplication.instance() or QApplication(["diag"])
        w = QLabel("x"); w.resize(50, 20)
        out.append(f"Qt: grab ok={not w.grab().isNull()}  platform={app.platformName()}")
        importlib.import_module("catrina.gui.main_window")
        out.append("Qt: interface modules import")
    except Exception:
        out.append("Qt: FAILED\n" + traceback.format_exc())
    try:
        from catrina.engine import core
        r = core._catrina_analysis_selftest(strict=False)
        out.append(f"analysis self-test: {r['status']}  {r['checks']}")
    except Exception:
        out.append("analysis self-test: FAILED\n" + traceback.format_exc())
    try:
        from catrina import orca
        from catrina.settings import Settings
        out.append(f"ORCA: {orca.find_orca(Settings().orca_dir)}")
    except Exception as exc:
        out.append(f"ORCA lookup failed: {exc}")
    for name in ("crash.log", "install.log"):
        f = _dir() / name
        if f.exists():
            txt = f.read_text(encoding="utf-8", errors="replace").splitlines()[-60:]
            out.append(f"----- last lines of {f} -----")
            out += txt
    return "\n".join(out)


def main() -> None:
    txt = report()
    f = _dir() / "catrina_diagnose.txt"
    f.write_text(txt, encoding="utf-8")
    print(txt)
    print(f"\nThe report was saved in {f}. Please send it to the developers.")


if __name__ == "__main__":
    main()
