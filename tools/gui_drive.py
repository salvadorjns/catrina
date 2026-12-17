#!/usr/bin/env python3
"""Drive CATRINA's interface like a person, on one molecule, and film it.

    xvfb-run -s "-screen 0 1600x1000x24" python tools/gui_drive.py --gbw validation/h2.gbw --out gui_drive

Opens the real CATRINA window and, one by one:
  1. every menu action of the main window (each dialog or window it opens is filmed and closed again);
  2. every calculation of the Calculations hub: the form is filled with the molecule, Run is clicked, the
     calculation runs to the end, and the result file is checked: the property the button promises must be in
     it, and no property of another button may be (nothing is computed that was not selected);
  3. every control of the Run QTAIM dialog: each check box, list and number must change the engine command, and
     putting it back must restore it; then a QTAIM run started from the dialog goes through the real job queue
     and the states it writes are exactly the ones that were selected;
  4. the cluster window: its commands contain the chosen cores, memory and calculations only, and "Submit now"
     really submits (to a test Slurm on this computer) and the job runs.
Every step is filmed (gui_drive.mp4) and written to gui_drive.json / gui_drive.md with PASS / FAIL.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("CATRINA_NO_SPLASH", "1")
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ["PATH"] = str(ROOT / "tests" / "fake_scheduler") + os.pathsep + os.environ.get("PATH", "")
os.environ["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + os.environ.get("PYTHONPATH", "")

from PySide6.QtCore import QEventLoop, QRect, Qt, QTimer  # noqa: E402
from PySide6.QtGui import QColor, QFont, QPainter, QPixmap  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import (QAbstractButton, QApplication, QCheckBox, QComboBox, QDialog,  # noqa: E402
                               QDoubleSpinBox, QLineEdit, QSpinBox, QWidget)

# property keys that each button of the hub promises (in <name>_<method>_scf.json); every other key of this
# list must be absent from that file
PROMISES = {
    "props-nmr": {"nmr_shielding_ppm"}, "props-pol": {"polarizability_au"}, "props-efg": {"efg"},
    "props-pauli": {"pauli_first_order"}, "props-field": {"external_perturbation"},
    "spectra-uvvis": {"excited_states"}, "analysis-fukui": {"fukui"}, "analysis-ibo": {"ibo"},
    "analysis-elf": {"elf_topology"}, "analysis-arom": {"aromaticity"}, "iqa-scf": {"iqa"},
    "iqa-correlated": {"iqa"}, "md-bomd": {"md"}, "env-pcm": {"solvation"},
    "env-charges": {"external_perturbation"}, "dirac-gtensor": {"g_tensor"}, "dirac-hyperfine": {"hyperfine"},
    "geom-opt": {"geometry"}, "geom-freq": {"geometry"}, "geom-raman": {"geometry"},
    "rel-nucleus": {"nuclear_model_qed"},
    "scf-energy": set(), "scf-smiles": set(), "scf-open-shell": set(), "rel-scalar": set(), "rel-so": set(),
    "dirac-scf": set(),
}
ALL_PROPERTY_KEYS = set().union(*PROMISES.values())
FIELD_SETTINGS = {
    "dirac-gtensor": {"--charge": "1"}, "dirac-hyperfine": {"--charge": "1"}, "analysis-arom": {"--aromaticity": "1,2"},
    "md-bomd": {"--md": "3"}, "spectra-uvvis": {"--excited": "3"},
}


class Film:
    def __init__(self, folder: Path):
        self.dir = folder / "frames"; self.dir.mkdir(parents=True, exist_ok=True)
        self.frames = []

    def shot(self, widget, caption, status="", seconds=1.6):
        app = QApplication.instance()
        for _ in range(3):
            app.processEvents()
        try:
            pm = widget.grab()
        except Exception:
            return
        if pm.isNull() or pm.width() < 10:
            return
        W = max(1280, pm.width()); H = pm.height() + 64
        canvas = QPixmap(W, H); canvas.fill(QColor("#1e1e24"))
        p = QPainter(canvas)
        p.drawPixmap((W - pm.width()) // 2, 0, pm)
        col = {"PASS": "#3fb950", "FAIL": "#f85149", "RUN": "#d29922"}.get(status, "#8b949e")
        p.fillRect(QRect(0, H - 64, W, 64), QColor("#0d1117"))
        p.fillRect(QRect(0, H - 64, 10, 64), QColor(col))
        f = QFont("DejaVu Sans", 13); p.setFont(f); p.setPen(QColor("#e6edf3"))
        p.drawText(QRect(24, H - 60, W - 200, 56), Qt.AlignVCenter | Qt.TextWordWrap, caption)
        if status:
            f.setBold(True); p.setFont(f); p.setPen(QColor(col))
            p.drawText(QRect(W - 170, H - 60, 160, 56), Qt.AlignVCenter | Qt.AlignRight, status)
        p.end()
        fn = self.dir / f"{len(self.frames):05d}.png"
        canvas.save(str(fn))
        self.frames.append((fn, seconds))

    def video(self, out: Path):
        if not self.frames:
            return None
        lst = self.dir / "list.txt"
        with open(lst, "w") as fh:
            for fn, d in self.frames:
                fh.write(f"file '{fn.name}'\nduration {d}\n")
            fh.write(f"file '{self.frames[-1][0].name}'\n")
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(lst), "-vf",
               "scale=1280:-2:force_original_aspect_ratio=decrease,pad=1280:ceil(ih/2)*2:(ow-iw)/2:0:color=0x1e1e24,"
               "format=yuv420p", "-r", "10", "-c:v", "libx264", "-preset", "veryfast", "-crf", "26", str(out)]
        subprocess.run(cmd, check=False)
        return out if out.exists() else None


def pump(seconds):
    app = QApplication.instance(); t = time.time()
    while time.time() - t < seconds:
        app.processEvents(QEventLoop.AllEvents, 50); time.sleep(0.02)


def wait_for(cond, timeout, step=0.1):
    app = QApplication.instance(); t = time.time()
    while time.time() - t < timeout:
        app.processEvents(QEventLoop.AllEvents, 50)
        if cond():
            return True
        time.sleep(step)
    return False


class Results:
    def __init__(self):
        self.rows = []

    def add(self, part, item, ok, detail=""):
        self.rows.append({"part": part, "item": item, "status": "PASS" if ok else "FAIL", "detail": str(detail)[:400]})
        print(f"[gui] {part:10s} {item:48s} {'PASS' if ok else 'FAIL'} {str(detail)[:150]}", flush=True)
        return ok


# --------------------------------------------------------------------------------------------- part 1
def drive_menus(win, film, res, skip=("Quit", "Exit", "Close", "Check for updates")):
    app = QApplication.instance()
    acts = []
    for menu_action in win.menuBar().actions():
        m = menu_action.menu()
        if m is None:
            continue
        stack = [(menu_action.text().replace("&", ""), m)]
        while stack:
            path, mm = stack.pop(0)
            for a in mm.actions():
                if a.isSeparator():
                    continue
                if a.menu() is not None:
                    stack.append((path + " > " + a.text().replace("&", ""), a.menu())); continue
                acts.append((path + " > " + a.text().replace("&", ""), a))
    print(f"[gui] {len(acts)} menu actions")
    for name, a in acts:
        if any(s.lower() in name.lower() for s in skip) or not a.isEnabled():
            continue
        before = {w for w in app.topLevelWidgets() if w.isVisible()}
        captured = {"modal": None, "err": None}

        def closer():
            w = app.activeModalWidget()
            if w is not None:
                captured["modal"] = w.windowTitle() or type(w).__name__
                film.shot(w, f"Menu {name}: opens “{captured['modal']}”", "PASS", 1.2)
                try:
                    w.reject() if isinstance(w, QDialog) else w.close()
                except Exception:
                    w.close()
        t = QTimer(); t.setInterval(700); t.timeout.connect(closer); t.start()
        old_hook = sys.excepthook
        sys.excepthook = lambda *e: captured.__setitem__("err", "".join(traceback.format_exception(*e))[-300:])
        try:
            a.trigger()
            pump(1.0)
        except Exception as exc:
            captured["err"] = repr(exc)
        finally:
            sys.excepthook = old_hook
            t.stop()
        after = [w for w in app.topLevelWidgets() if w.isVisible() and w not in before and w is not win]
        opened = captured["modal"] or ", ".join((w.windowTitle() or type(w).__name__) for w in after)
        for w in after:
            film.shot(w, f"Menu {name}: opens “{w.windowTitle() or type(w).__name__}”", "PASS", 1.2)
            w.close()
        effect = bool(opened) or a.isCheckable()
        if not effect:
            film.shot(win, f"Menu {name}", "PASS" if not captured["err"] else "FAIL", 0.8)
        res.add("menu", name, captured["err"] is None, captured["err"] or (opened or ("toggled" if a.isCheckable()
                                                                                      else "action run")))
        pump(0.2)


# --------------------------------------------------------------------------------------------- part 2
def drive_hub(win, film, res, gbw: Path, out: Path, only=None):
    from catrina import calculations as K
    from catrina.gui.calculations_hub import CalculationsHub, _is_dialog
    hub = CalculationsHub(win, base=out / "hub")
    hub.resize(1400, 900); hub.show(); pump(0.5)
    film.shot(hub, "The Calculations hub: one button per calculation", "", 2.0)
    done = {}
    order = [c for c in K.CALCS if c.program and not c.action and not _is_dialog(c)
             and c.program not in ("catrina-view", "catrina-plot", "catrina-campaign")]
    tools = [c for c in K.CALCS if c.program in ("catrina-view", "catrina-plot", "catrina-campaign")]
    for calc in order + tools:
        if only and calc.id not in only:
            continue
        hub.open_calc(calc.id); pump(0.3)
        vals_set = dict(FIELD_SETTINGS.get(calc.id, {}))
        for k, ed in hub.editors.items():
            if ed.f.kind == "file" and k in ("structure", "file"):
                ed.set_value(str(gbw))
            if ed.f.kind == "save" and not ed.value():
                ed.set_value(str(out / f"{calc.id}_{k.strip('-')}.png"))
        if calc.id == "env-charges":
            pc = out / "charges.pc"; pc.write_text("2\n0.5 0.0 5.0 0.0\n-0.5 0.0 -5.0 0.0\n")
            vals_set["--point-charges"] = str(pc)
        if calc.id == "env-fde":
            env = out / "h2_env.xyz"; env.write_text("2\nenv\nH 0 4.0 0\nH 0 4.0 0.74\n")
            vals_set["--fde"] = str(env)
        if calc.id == "tool-plot" and "spectra-uvvis" in done:
            vals_set["results"] = [glob.glob(str(done["spectra-uvvis"] / "*_scf.json"))[0]]
        if calc.id == "tool-mode" and "geom-freq" in done:
            vals_set["--frequencies-json"] = glob.glob(str(done["geom-freq"] / "*_scf.json"))[0]
        if calc.id == "tool-cube":
            cubes = glob.glob(str(out / "**" / "*.cube"), recursive=True)
            if cubes:
                vals_set["--cube"] = cubes[0]
        if calc.id == "tool-campaign":
            camp = out / "campaign.json"
            camp.write_text(json.dumps({"name": "gui", "workdir": "runs", "jobs": [
                {"id": "rhf", "command": ["catrina-scf", gbw.name, "--method", "rhf", "--basis", "sto-3g"]}]}))
            vals_set["campaign"] = str(camp)
        for k, v in vals_set.items():
            if k in hub.editors:
                hub.editors[k].set_value(v)
        hub._update_cmd(); pump(0.2)
        film.shot(hub, f"{calc.title}: the form, filled with {gbw.name}. Command: {hub.cmd.text()[:150]}", "", 1.6)
        if not hub.b_run.isEnabled():
            res.add("hub", calc.id, False, "Run is disabled: " + hub.problems.text()); continue
        QTest.mouseClick(hub.b_run, Qt.LeftButton)
        t0 = time.time(); next_shot = 4.0
        while hub.proc is not None and time.time() - t0 < 1500:
            pump(0.5)
            if time.time() - t0 > next_shot:
                film.shot(hub, f"{calc.title}: running ({time.time() - t0:.0f} s)", "RUN", 0.8); next_shot += 20.0
        log = hub.log.toPlainText()
        ok_rc = "return code 0" in log
        folder = Path(hub.folder.text()); done[calc.id] = folder
        detail = "return code 0" if ok_rc else ([l for l in log.splitlines() if "Error" in l or "error" in l] or
                                                 [log[-200:]])[-1]
        ok = ok_rc
        if ok_rc and calc.id in PROMISES:
            js = sorted(folder.glob("*_scf.json"))
            if not js:
                ok = False; detail = "no result file"
            else:
                keys = set(json.loads(js[-1].read_text()).keys())
                want = PROMISES[calc.id]; extra = (keys & ALL_PROPERTY_KEYS) - want
                missing = want - keys
                ok = not missing and not extra
                detail = (f"computed {sorted(want) or 'energy/density only'}" if ok else
                          f"missing {sorted(missing)} / not selected but computed {sorted(extra)}")
        film.shot(hub, f"{calc.title}: {detail}", "PASS" if ok else "FAIL", 1.8)
        res.add("hub", calc.id, ok, detail)
    hub.close()
    return done


# --------------------------------------------------------------------------------------------- part 3
def _label(w):
    """The text a person sees next to a control: its own text or its row label in the form."""
    from PySide6.QtWidgets import QFormLayout
    if isinstance(w, QAbstractButton) and w.text():
        return w.text()
    p = w
    while p is not None and p.parentWidget() is not None:
        lay = p.parentWidget().layout()
        if isinstance(lay, QFormLayout):
            lab = lay.labelForField(p)
            if lab is not None and hasattr(lab, "text") and lab.text():
                return lab.text()
        p = p.parentWidget()
    return w.toolTip()[:40] or type(w).__name__


def drive_run_dialog(win, film, res, gbw: Path, out: Path, run_engine=True):
    from catrina.gui.run_dialog import RunDialog
    from catrina.jobs import RunOptions
    d = RunDialog(win, files=[str(gbw)], options=RunOptions()); d.resize(1100, 820); d.show(); pump(0.5)
    base = d.options().to_args()
    tabs = d.findChild(__import__("PySide6.QtWidgets", fromlist=["QTabWidget"]).QTabWidget)
    for i in range(tabs.count() if tabs else 0):
        tabs.setCurrentIndex(i); pump(0.2)
        film.shot(d, f"Run QTAIM dialog, tab “{tabs.tabText(i)}”", "", 1.4)
    def try_controls(widgets, base, note=""):
        for w in widgets:
            if not w.isEnabled():
                continue
            if isinstance(w, QCheckBox):
                w.setChecked(not w.isChecked()); pump(0.02)
                changed = d.options().to_args() != base
                w.setChecked(not w.isChecked()); pump(0.02)
                back = d.options().to_args() == base
                res.add("dialog", f"check box “{_label(w)[:40]}”{note}", changed and back,
                        "changes the command and back" if changed and back else f"changed={changed} restored={back}")
            elif isinstance(w, QComboBox):
                if w.count() < 2:
                    continue
                i0 = w.currentIndex(); seen = set()
                for j in range(w.count()):
                    w.setCurrentIndex(j); pump(0.01); seen.add(tuple(d.options().to_args()))
                w.setCurrentIndex(i0); pump(0.01)
                res.add("dialog", f"list “{_label(w)[:40]}”{note}",
                        len(seen) == w.count() and d.options().to_args() == base,
                        f"{len(seen)} different commands for {w.count()} choices")
            else:
                v0 = w.value()
                w.setValue(v0 + w.singleStep() if v0 + w.singleStep() <= w.maximum() else v0 - w.singleStep())
                pump(0.01); changed = d.options().to_args() != base
                w.setValue(v0); pump(0.01)
                res.add("dialog", f"number field “{_label(w)[:40]}”{note}",
                        changed and d.options().to_args() == base, f"changed={changed}")

    controls = (d.findChildren(QCheckBox) + d.findChildren(QComboBox) + d.findChildren(QSpinBox)
                + d.findChildren(QDoubleSpinBox))
    greyed = [w for w in controls if not w.isEnabled()]
    try_controls(controls, base)
    # greyed-out controls: they must wake up when what they depend on is chosen, and then act
    for k in ("casci", "cis"):
        d.corr_checks[k].setChecked(True)
    next(iter(d.amf_checks.values())).setChecked(True)
    next(iter(d.cube_checks.values())).setChecked(True)
    d.corr_roots.setValue(2); pump(0.1)
    film.shot(d, "Greyed-out options wake up once the method they belong to is ticked", "", 1.6)
    base2 = d.options().to_args()
    still = [w for w in greyed if not w.isEnabled()]
    res.add("dialog", "greyed-out options wake up with their method", not still,
            f"{len(greyed)} greyed out; still greyed: {[_label(w)[:30] for w in still]}")
    try_controls([w for w in greyed if w.isEnabled()], base2, " (with its method on)")
    for k in ("casci", "cis"):
        d.corr_checks[k].setChecked(False)
    next(iter(d.amf_checks.values())).setChecked(False)
    next(iter(d.cube_checks.values())).setChecked(False)
    d.corr_roots.setValue(1); pump(0.1)
    # cores and RAM reach the engine command
    d.threads.setValue(1); d.ram.setValue(3.0); pump(0.05)
    a = d.options().to_args()
    res.add("dialog", "cores and RAM", "--nprocs" in a and a[a.index("--nprocs") + 1] == "1" and "--memory" in a
            and a[a.index("--memory") + 1] == "3GB", " ".join(a[a.index("--nprocs"):a.index("--nprocs") + 4]))
    # cluster window from the dialog
    from catrina.gui.cluster_dialog import ClusterDialog
    cd = ClusterDialog(d, files=[str(gbw)], options=d.options()); cd.resize(1300, 820); cd.show(); pump(0.5)
    cd.cluster.setCurrentIndex([cd.cluster.itemData(i)[0] for i in range(cd.cluster.count())].index("slurm"))
    cd.cores.setValue(1); cd.ram.setValue(3); cd.walltime.setText("1:00:00"); cd.folder.setText(str(out / "cluster"))
    cd._check_all(False)
    for i in range(cd.calcs.count()):
        if cd.calcs.item(i).data(Qt.UserRole) in ("scf-energy", "props-nmr"):
            cd.calcs.item(i).setCheckState(Qt.Checked)
    pump(0.2)
    txt = cd.text.toPlainText()
    sub = [l for l in txt.splitlines() if l.startswith("catrina-submit")]
    ok = len(sub) == 2 and all("--cores 1" in l and "--memory 3GB" in l for l in sub) and "--nmr" in sub[1]
    film.shot(cd, "Cluster window: two calculations selected -> exactly two submit lines with 1 core and 3 GB",
              "PASS" if ok else "FAIL", 2.5)
    res.add("cluster", "commands of the selected calculations only", ok, f"{len(sub)} submit lines")
    work = out / "cluster_input"; work.mkdir(exist_ok=True); shutil.copy(gbw, work / gbw.name)
    cd.input.setText(str(work / gbw.name)); pump(0.1)
    t = QTimer(); t.setInterval(500)
    t.timeout.connect(lambda: (QApplication.activeModalWidget() and (film.shot(QApplication.activeModalWidget(),
                      "Submit now: the test Slurm accepted and ran the jobs", "PASS", 2.0),
                      QApplication.activeModalWidget().accept())))
    t.start(); QTest.mouseClick(cd.run_button, Qt.LeftButton); t.stop()
    logs = sorted(work.glob("*.catrina_job.log"))
    ok = len(logs) == 2 and all("finished" in p.read_text() for p in logs)
    res.add("cluster", "Submit now runs the jobs", ok, f"{len(logs)} job logs: " + ", ".join(p.name for p in logs))
    keys = {p.name: set(json.loads(p.read_text())) for p in work.glob("*_scf.json")}
    ok = len(keys) == 2 and sum("nmr_shielding_ppm" in k for k in keys.values()) == 1
    res.add("cluster", "only the job with NMR computed NMR", ok,
            {n: sorted(k & ALL_PROPERTY_KEYS) for n, k in keys.items()})
    cd.close()
    # a QTAIM run from the dialog through the real job queue: only the selected correlated state is computed
    if run_engine:
        d.threads.setValue(0); d.ram.setValue(0)
        for k, c in d.corr_checks.items():
            c.setChecked(k == "gcisd")
        d.integration.setCurrentIndex(2)       # promega1: fast for the film
        opts = d.options()
        film.shot(d, "Run QTAIM: GCISD selected, Promega 1st order; Run", "", 1.6)
        d.close()
        work = out / "engine"; work.mkdir(exist_ok=True); shutil.copy(gbw, work / gbw.name)
        win.queue.add(str(work / gbw.name), opts); win.show_progress(); pump(1.0)
        job = win.queue.jobs[-1] if hasattr(win.queue, "jobs") else None
        t0 = time.time()
        while time.time() - t0 < 1800:
            pump(2.0)
            st = getattr(job, "status", "")
            if int(time.time() - t0) % 30 < 2 and win.progress is not None:
                film.shot(win.progress, f"Progress window: QTAIM of {gbw.name} ({time.time() - t0:.0f} s)", "RUN", 0.6)
            if st in ("done", "failed", "error", "cancelled"):
                break
        arts = sorted(work.glob("*_artifacts"))
        states = sorted(p.name for p in arts[0].glob("qtaim_*") if p.is_dir()) if arts else []
        corr = [s for s in states if s != "qtaim_x2c_projected_dhf"]
        ok = getattr(job, "status", "") == "done" and len(corr) == 1 and "cisd" in corr[0]
        if win.progress is not None:
            film.shot(win.progress, f"QTAIM finished: states {states}", "PASS" if ok else "FAIL", 2.5)
        res.add("engine", "QTAIM from the dialog computes the selected state only", ok,
                f"status={getattr(job, 'status', '?')} states={states}")


# --------------------------------------------------------------------------------------------- part 4
def drive_input_editor(win, film, res, out: Path):
    """The input-file window: a two-step ORCA-style input typed, checked, saved and run with the Run button."""
    d = win.input_window()
    d.resize(1300, 820); pump(0.5)
    film.shot(d, "Run > Input file: ORCA/Gaussian-style input with templates", "", 2.0)
    d.edit.setPlainText("! HF sto-3g Banana\n* xyz 0 1\nH 0 0 0\nH 0 0 0.74\n*\n"); d.check(); pump(0.2)
    bad = "Banana" in d.status.text() and not d.b_run.isEnabled()
    film.shot(d, "A wrong keyword is reported at once and Run is disabled", "PASS" if bad else "FAIL", 1.8)
    res.add("input", "a wrong keyword is reported and blocks Run", bad, d.status.text()[-120:])
    text = ("# H2: optimize, then MP2 natural orbitals and NMR at the optimized geometry\n"
            "! HF sto-3g Opt\n%pal nprocs 1 end\n* xyz 0 1\n  H 0 0 0\n  H 0 0 0.90\n*\n\n"
            "$new_job\n! HF MP2 NatOrbs NMR sto-3g\n* read\n")
    d.edit.setPlainText(text); d.check(); pump(0.2)
    d.save(out / "h2.cin")
    film.shot(d, "A two-step input: what each step will run is shown below", "PASS" if d.ok else "FAIL", 2.0)
    QTest.mouseClick(d.b_run, Qt.LeftButton)
    t0 = time.time()
    while d.proc is not None and time.time() - t0 < 900:
        pump(0.5)
    film.shot(d, "Run: the job ran here; output h2.out", "", 2.0)
    o = (out / "h2.out").read_text() if (out / "h2.out").exists() else ""
    js = out / "h2_step2_rhf_scf.json"
    keys = set(json.loads(js.read_text())) if js.exists() else set()
    ok = ("CATRINA TERMINATED NORMALLY" in o and "natural_orbitals" in keys and "nmr_shielding_ppm" in keys
          and not (keys & (ALL_PROPERTY_KEYS - {"nmr_shielding_ppm"})) and (out / "h2_step1_rhf.cchk").exists())
    res.add("input", "two-step input runs: Opt -> natural orbitals + NMR only", ok,
            f"computed {sorted(keys & (ALL_PROPERTY_KEYS | {'natural_orbitals'}))}")
    d.close()


def write_tex(rows, molecule, path):
    """Summary of the drive for the manual (Validation chapter)."""
    def t(x):
        return (str(x).replace("\\", "/").replace("_", "\\_").replace("%", "\\%").replace("&", "\\&")
                .replace("#", "\\#").replace("$", "\\$").replace("{", "(").replace("}", ")")
                .replace("“", "``").replace("”", "''").replace("->", "$\\to$"))
    parts = {}
    for r in rows:
        parts.setdefault(r["part"], [0, 0])
        parts[r["part"]][0] += r["status"] == "PASS"
        parts[r["part"]][1] += 1
    names = {"menu": "menu actions of the main window", "hub": "calculations of the hub (Run button)",
             "dialog": "controls of the Run QTAIM dialog", "cluster": "cluster window", "engine":
             "QTAIM run from the dialog through the job queue", "input": "input-file window", "driver": "driver"}
    L = ["% generated by tools/gui_drive.py -- do not edit", "\\begin{center}\\begin{tabular}{lr}\\toprule",
         "Part & checks passed\\\\ \\midrule"]
    L += [f"{t(names.get(k, k))} & {a}/{b}\\\\" for k, (a, b) in parts.items()]
    L += ["\\bottomrule\\end{tabular}\\end{center}", "",
          "{\\footnotesize\\begin{longtable}{@{}p{0.14\\linewidth}p{0.62\\linewidth}p{0.16\\linewidth}@{}}",
          "\\toprule Calculation & What the result file contains & Result\\\\ \\midrule\\endhead"]
    for r in rows:
        if r["part"] in ("hub", "engine", "input", "cluster"):
            L.append(f"\\cli{{{t(r['item'])}}} & {t(r['detail'])[:160]} & {r['status']}\\\\")
    L += ["\\bottomrule\\end{longtable}}", ""]
    path.write_text("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gbw", default=str(ROOT / "validation" / "h2.gbw"))
    ap.add_argument("--out", default="gui_drive")
    ap.add_argument("--parts", default="menus,hub,dialog,input")
    ap.add_argument("--only", default="", help="hub calculations to run (default: all)")
    ap.add_argument("--no-engine", action="store_true")
    a = ap.parse_args()
    out = Path(a.out).resolve()
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    gbw = out / Path(a.gbw).name
    shutil.copy(a.gbw, gbw)
    app = QApplication([sys.argv[0]])
    from catrina.gui import theme
    from catrina.settings import Settings
    theme.apply_theme(app, Settings().theme)
    from catrina.gui.main_window import MainWindow
    win = MainWindow(); win.resize(1400, 900); win.show(); pump(1.0)
    film = Film(out); res = Results()
    film.shot(win, "CATRINA opens", "", 2.0)
    parts = set(a.parts.split(","))
    try:
        if "menus" in parts:
            drive_menus(win, film, res)
        if "hub" in parts:
            drive_hub(win, film, res, gbw, out, only=set(a.only.split(",")) if a.only else None)
        if "dialog" in parts:
            drive_run_dialog(win, film, res, gbw, out, run_engine=not a.no_engine)
        if "input" in parts:
            drive_input_editor(win, film, res, out)
    except Exception:
        res.add("driver", "unexpected error", False, traceback.format_exc()[-400:])
    npass = sum(r["status"] == "PASS" for r in res.rows)
    film.shot(win, f"Done: {npass} of {len(res.rows)} checks pass", "PASS" if npass == len(res.rows) else "FAIL", 3)
    (out / "gui_drive.json").write_text(json.dumps(res.rows, indent=1))
    md = [f"# CATRINA interface driven on {gbw.name}", "", f"{npass}/{len(res.rows)} checks pass.", "",
          "| part | item | result | detail |", "|---|---|---|---|"]
    md += [f"| {r['part']} | {r['item']} | {r['status']} | {r['detail'].replace('|', '/')[:200]} |" for r in res.rows]
    (out / "gui_drive.md").write_text("\n".join(md) + "\n")
    write_tex(res.rows, gbw.name, ROOT / "docs" / "generated" / "gui_drive.tex")
    v = film.video(out / "gui_drive.mp4")
    print(f"[gui] {npass}/{len(res.rows)} pass; film {v}; report {out / 'gui_drive.md'}")
    win.close()
    sys.stdout.flush()
    os._exit(0 if npass == len(res.rows) else 1)
    return 0 if npass == len(res.rows) else 1


if __name__ == "__main__":
    sys.exit(main())
