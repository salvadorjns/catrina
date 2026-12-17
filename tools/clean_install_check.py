"""Clean offline installation check (audit item: wheelhouse → empty environment → use → uninstall).

    python tools/clean_install_check.py [--wheelhouse DIR] [--report FILE]

1. builds a complete wheelhouse with tools/build_wheelhouse.py (CATRINA, every dependency and the viz extra, at
   the tested versions) unless --wheelhouse points to an existing one, and verifies its SHA-256 sums;
2. creates a virtual environment WITHOUT system site packages;
3. installs with  pip install --no-index --find-links WHEELHOUSE catrina[viz]  and with the network blocked for
   pip (PIP_NO_INDEX, an unreachable proxy), so nothing can come from outside the wheelhouse;
4. runs: import of every public module, catrina-engine --self-test, a short catrina-scf calculation (H2 RHF,
   energy compared with the reference value), the GUI import (Qt offscreen) and the VTK viewer import;
5. uninstalls CATRINA and checks that the package and its entry points are gone.
Writes a JSON report (default validation/install/clean_install_report.json).
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
H2_RHF_STO3G = -1.1167593073964   # H2, R = 0.74 Å, RHF/STO-3G (PySCF 2.15)


def run(cmd, env=None, cwd=None, timeout=3600):
    t0 = time.time()
    p = subprocess.run(cmd, env=env, cwd=cwd, capture_output=True, text=True, timeout=timeout)
    return {"command": " ".join(map(str, cmd)), "returncode": p.returncode, "seconds": round(time.time() - t0, 1),
            "stdout_tail": p.stdout[-1500:], "stderr_tail": p.stderr[-1500:]}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--wheelhouse", default=None)
    ap.add_argument("--report", default=str(ROOT / "validation" / "install" / "clean_install_report.json"))
    ap.add_argument("--keep", action="store_true", help="keep the temporary environment")
    a = ap.parse_args(argv)
    work = Path(tempfile.mkdtemp(prefix="catrina_clean_"))
    steps, ok = {}, True
    wh = Path(a.wheelhouse) if a.wheelhouse else work / "wheelhouse"
    if not a.wheelhouse:
        steps["build_wheelhouse"] = run([sys.executable, str(ROOT / "tools" / "build_wheelhouse.py"), "--dest", str(wh),
                                         "--extras", "viz"])
    steps["verify_wheelhouse"] = run([sys.executable, str(ROOT / "tools" / "build_wheelhouse.py"), "--dest", str(wh),
                                      "--verify"])
    venv = work / "venv"
    steps["venv"] = run([sys.executable, "-m", "venv", str(venv)])
    py = venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    bindir = py.parent
    offline = {k: v for k, v in os.environ.items() if not k.upper().endswith("_PROXY") and k != "PYTHONPATH"}
    offline.update({"XDG_CACHE_HOME": str(work / "cache"), "PIP_NO_INDEX": "1", "HTTPS_PROXY": "http://127.0.0.1:9", "HTTP_PROXY": "http://127.0.0.1:9",
                    "PIP_DISABLE_PIP_VERSION_CHECK": "1", "QT_QPA_PLATFORM": "offscreen"})
    steps["install"] = run([str(py), "-m", "pip", "install", "--no-index", "--find-links", str(wh), "catrina[viz]"],
                           env=offline)
    cwd = work / "run"
    cwd.mkdir()
    imports = ("import catrina, catrina.scf_native, catrina.scf_dirac, catrina.electronic_state, catrina.response, "
               "catrina.caspt2, catrina.epr, catrina.embedding, catrina.dynamics, catrina.campaign, "
               "catrina.plot_studio, catrina.engine.core; print(catrina.__version__, catrina.__file__)")
    steps["import"] = run([str(py), "-c", imports], env=offline, cwd=cwd)
    steps["self_test"] = run([str(bindir / "catrina-engine"), "--self-test"], env=offline, cwd=cwd)
    (cwd / "h2.xyz").write_text("2\n\nH 0 0 0\nH 0 0 0.74\n")
    steps["short_calculation"] = run([str(bindir / "catrina-scf"), "h2.xyz", "--basis", "sto-3g", "--method", "rhf",
                                      "--outdir", "."], env=offline, cwd=cwd)
    try:
        e = json.loads((cwd / "h2_rhf_scf.json").read_text())["e_tot"]
        steps["short_calculation"]["e_tot"] = e
        steps["short_calculation"]["matches_reference"] = abs(e - H2_RHF_STO3G) < 1e-8
    except Exception as exc:  # noqa: BLE001
        steps["short_calculation"]["matches_reference"] = False
        steps["short_calculation"]["error"] = str(exc)
    steps["gui_import"] = run([str(py), "-c", "from PySide6 import QtWidgets; app = QtWidgets.QApplication([]); "
                               "import catrina.gui.run_dialog, catrina.viewer_vtk as v; print('vtk', v.available())"],
                              env=offline, cwd=cwd)
    steps["uninstall"] = run([str(py), "-m", "pip", "uninstall", "-y", "catrina"], env=offline)
    gone = run([str(py), "-c", "import importlib.util, sys; s = importlib.util.find_spec('catrina'); print(s); sys.exit(s is not None)"],
               env=offline, cwd=cwd)
    steps["uninstall"]["package_removed"] = gone["returncode"] == 0
    steps["uninstall"]["find_spec"] = gone["stdout_tail"].strip()
    site = list(venv.glob("lib/python3*/site-packages/catrina")) + list(venv.glob("Lib/site-packages/catrina"))
    steps["uninstall"]["leftover_files"] = sorted(str(p.relative_to(venv)) for d in site for p in d.rglob("*")
                                                  if p.is_file())[:20]
    steps["uninstall"]["entry_points_removed"] = not any((bindir / e).exists() for e in
                                                         ("catrina-scf", "catrina-engine", "catrina-view"))
    for k, s in steps.items():
        good = s["returncode"] == 0 and s.get("matches_reference", True) and s.get("package_removed", True) \
            and s.get("entry_points_removed", True)
        s["pass"] = bool(good)
        ok &= good
    wheels = sorted(p.name for p in wh.glob("*.whl"))
    report = {"date": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
              "python": sys.version.split()[0], "platform": platform.platform(), "machine": platform.machine(),
              "wheelhouse_wheels": len(wheels), "wheels": wheels,
              "wheelhouse_size_MB": round(sum(p.stat().st_size for p in wh.glob("*.whl")) / 2 ** 20, 1),
              "status": "PASS" if ok else "FAIL", "steps": steps,
              "note": "pip ran with --no-index and an unreachable proxy: every package came from the wheelhouse. "
                      "Only this platform was tested; a Windows wheelhouse must be built and checked on Windows."}
    Path(a.report).parent.mkdir(parents=True, exist_ok=True)
    Path(a.report).write_text(json.dumps(report, indent=1))
    print(f"clean offline installation: {report['status']} ({len(wheels)} wheels, {report['wheelhouse_size_MB']} MB)")
    for k, s in steps.items():
        print(f"  {k}: {'PASS' if s['pass'] else 'FAIL'} ({s['seconds']} s)")
    if not a.keep:
        shutil.rmtree(work, ignore_errors=True)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
