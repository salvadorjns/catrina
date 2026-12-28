"""CATRINA main window: home, 3D viewer with its panels, plane maps, calculations."""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

from PySide6.QtCore import QSize, Qt, QUrl
from PySide6.QtGui import QAction, QColor, QDesktopServices, QGuiApplication, QKeySequence, QPixmap
from PySide6.QtWidgets import (QComboBox, QDialog, QDialogButtonBox, QDockWidget, QFileDialog,
                               QFormLayout, QHBoxLayout, QLabel, QLineEdit, QMainWindow, QMessageBox, QPushButton,
                               QSizePolicy, QSystemTrayIcon, QTabWidget, QToolBar, QWidget)

import catrina
from catrina import orca
from catrina.analysis import AnalysisServer
from catrina.gui import theme
from catrina.gui.icons import icon
from catrina.gui.generate_dialog import GenerateDialog
from catrina.gui.canvas3d import MoleculeView
from catrina.gui.cite_dialog import CiteDialog
from catrina.gui.display_panel import AppearanceDialog, DisplayPanel
from catrina.gui.iso_panel import IsoPanel
from catrina.gui.lcp_panel import LaplacianCPPanel
from catrina.gui.maps_panel import MapsPanel
from catrina.gui.progress_window import ProgressWindow
from catrina.gui.run_dialog import RunDialog
from catrina.gui.selection_panel import SelectionPanel
from catrina.gui.welcome import WelcomePage
from catrina.jobs import JobQueue, RunOptions
from catrina.results import find_results_for_input, find_state_dirs, load_results
from catrina.settings import Settings



class SettingsDialog(QDialog):
    def __init__(self, settings: Settings, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Settings — CATRINA")
        self.settings = settings
        f = QFormLayout(self)
        h = QHBoxLayout()
        self.orca = QLineEdit(settings.orca_dir)
        self.orca.setPlaceholderText("folder that contains orca and orca_2json")
        b = QPushButton("Browse…")
        b.clicked.connect(lambda: self.orca.setText(QFileDialog.getExistingDirectory(self, "ORCA folder") or self.orca.text()))
        h.addWidget(self.orca, 1); h.addWidget(b)
        f.addRow("ORCA folder", h)
        found = orca.find_orca(settings.orca_dir)
        lab = QLabel(f"found: {found}" if found else "ORCA not found yet")
        lab.setProperty("role", "hint")
        f.addRow("", lab)
        self.theme = QComboBox(); self.theme.addItems(["dark", "light"]); self.theme.setCurrentText(settings.theme)
        f.addRow("Theme (after restart)", self.theme)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self._ok); bb.rejected.connect(self.reject)
        f.addRow(bb)

    def _ok(self):
        self.settings.orca_dir = self.orca.text().strip()
        self.settings.theme = self.theme.currentText()
        self.accept()


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.settings = Settings()
        self.setWindowTitle(f"{catrina.NAME} {catrina.__version__} — {catrina.MEANING}")
        self.setWindowIcon(theme.app_icon())
        self.resize(1480, 920)
        self.queue = JobQueue(self)
        self.queue.job_finished.connect(self._job_finished)
        self.progress = None
        self.results = None
        self.server = AnalysisServer(self)
        self.server.ready.connect(self._server_ready)
        self.server.failed.connect(self._server_failed)
        self.server.stopped.connect(lambda: self._server_status("stopped"))

        self.tabs = QTabWidget()
        self.tabs.setDocumentMode(True)
        self.setCentralWidget(self.tabs)
        self.welcome = WelcomePage(self.settings.recent)
        self.welcome.generate.connect(self.generate)
        self.welcome.run.connect(self.run_dialog)
        self.welcome.open_results.connect(self.open_results_dialog)
        self.welcome.open_recent.connect(self.open_results)
        self.welcome.cite.connect(lambda: CiteDialog(self).exec())
        self.welcome.examples.connect(self.examples)
        self.welcome.calculations.connect(self.calculations)
        self.tabs.addTab(self.welcome, "Home")

        self.viewer = MoleculeView()
        self.viewer.style.update({k: v for k, v in self.settings.view_style.items() if k in self.viewer.style})
        self.viewer.message.connect(lambda m: self.statusBar().showMessage(m, 6000))
        self.tabs.addTab(self.viewer, "3D Viewer")
        self.maps = MapsPanel()
        self.maps.call = self.call
        self.maps.status.connect(lambda m: self.statusBar().showMessage(m, 8000))
        self.viewer.plane_point.connect(self._plane_point)
        self.maps.show_plane.connect(self._plane_to_3d)
        self.tabs.addTab(self.maps, "Plane maps")

        # the Explore dock of the 3D view: what is shown, and the selected object
        self.display = DisplayPanel(self.viewer)
        self.display.save_image.connect(self.save_view_image)
        self.selection = SelectionPanel()
        self.selection.plane_point.connect(self._plane_point)
        self.viewer.selected.connect(self._selected)
        side = QTabWidget()
        side.addTab(self.display, "Display")
        side.addTab(self.selection, "Selection")
        self.side_tabs = side
        self.explore_dock = self._dock("Explore", side, "explore")
        # tool docks, opened from the toolbar (one place for each tool)
        self.lcp = LaplacianCPPanel(self.call)
        self.lcp.show_cps.connect(self._show_lcps)
        self.lcp.filter_changed.connect(self._lcp_filter)
        self.lcp.pick.connect(lambda cid: self._pick_from_table("laplacian_cp", cid))
        self.lcp.status.connect(lambda m: self.statusBar().showMessage(m, 6000))
        self.iso = IsoPanel(lambda: self.viewer, self.call)
        self.iso.status.connect(lambda m: self.statusBar().showMessage(m, 8000))
        self.lcp_dock = self._dock("Atomic Laplacian critical points", self.lcp, "lcp", closable=True)
        self.iso_dock = self._dock("Isosurfaces", self.iso, "iso", closable=True)
        self.tabifyDockWidget(self.explore_dock, self.lcp_dock)
        self.tabifyDockWidget(self.explore_dock, self.iso_dock)
        self.lcp_dock.hide(); self.iso_dock.hide()
        self.table_win = None      # Tables window, made when first opened
        self.tabs.currentChanged.connect(self._tab_changed)
        self.explore_dock.setVisible(False)
        self._pending_calls = []

        self._menus()
        self._toolbar()
        self.server_label = QLabel("analysis engine: off")
        self.server_label.setProperty("role", "muted")
        self.statusBar().addPermanentWidget(self.server_label)
        from catrina._build import build as _build
        self.statusBar().showMessage(f"{catrina.NAME} {catrina.__version__} (build {_build()}) ready")
        self.tray = QSystemTrayIcon(theme.app_icon(), self) if QSystemTrayIcon.isSystemTrayAvailable() else None
        if self.tray:
            self.tray.show()

    # ------------------------------------------------------------------ UI pieces
    def _dock(self, title, widget, name, closable=False):
        d = QDockWidget(title, self)
        d.setObjectName(name)
        d.setWidget(widget)
        feats = QDockWidget.DockWidgetMovable | QDockWidget.DockWidgetFloatable
        if closable:
            feats |= QDockWidget.DockWidgetClosable
        d.setFeatures(feats)
        d.setMinimumWidth(390)
        self.addDockWidget(Qt.RightDockWidgetArea, d)
        return d

    def _tab_changed(self, i):
        on_view = self.tabs.widget(i) is self.viewer
        self.explore_dock.setVisible(on_view)
        if not on_view:
            self.lcp_dock.hide(); self.iso_dock.hide()

    def _tool(self, which):
        self.tabs.setCurrentWidget(self.viewer)
        d = {"lcp": self.lcp_dock, "iso": self.iso_dock}[which]
        d.show(); d.raise_()

    def _selected(self, o):
        self.selection.show_object(o)
        if o is not None:
            self.explore_dock.show(); self.explore_dock.raise_()
            self.side_tabs.setCurrentWidget(self.selection)

    def _pick_from_table(self, kind, label):
        if not self.viewer.select_label(kind, label):
            self.statusBar().showMessage(f"{label} is hidden in the 3D view (see Display)", 5000)

    def _menus(self):
        mb = self.menuBar()
        c = theme.colors()
        fm = mb.addMenu("&File")
        self.act_open = QAction(icon("open", c), "Open results…", self)
        self.act_open.setShortcut(QKeySequence.Open)
        self.act_open.triggered.connect(self.open_results_dialog)
        fm.addAction(self.act_open)
        a = QAction("Open the results of a .gbw…", self)
        a.triggered.connect(self.open_gbw_results)
        fm.addAction(a)
        a = QAction("Open a plane map or cube file in the 3D viewer…", self)
        a.triggered.connect(self.open_plane_in_viewer)
        fm.addAction(a)
        fm.addSeparator()
        a = QAction("Settings…", self)
        a.triggered.connect(lambda: SettingsDialog(self.settings, self).exec())
        fm.addAction(a)
        fm.addSeparator()
        a = QAction("Quit", self)
        a.setShortcut(QKeySequence.Quit)
        a.triggered.connect(self.close)
        fm.addAction(a)
        gm = mb.addMenu("&Generate")
        self.act_gen = QAction(icon("generate", c), "From XYZ coordinates (ORCA)…", self)
        self.act_gen.triggered.connect(self.generate)
        gm.addAction(self.act_gen)
        self._calculate_menu(mb, c)
        rm = mb.addMenu("&Run")
        self.act_run = QAction(icon("run", c), "Run QTAIM…", self)
        self.act_run.setShortcut("Ctrl+R")
        self.act_run.triggered.connect(self.run_dialog)
        rm.addAction(self.act_run)
        self.act_prog = QAction(icon("calc", c), "Progress of the QTAIM runs", self)
        self.act_prog.triggered.connect(self.show_progress)
        rm.addAction(self.act_prog)
        rm.addSeparator()
        self.act_cluster = QAction(icon("run", c), "CATRINA on a cluster (commands)…", self)
        self.act_cluster.setToolTip("Use Nibi, Miztli or any Slurm/LSF/PBS cluster as CATRINA's brain: every command "
                                    "to install CATRINA there and to send it any calculation")
        self.act_cluster.triggered.connect(self.cluster_window)
        rm.addAction(self.act_cluster)
        self.act_input = QAction(icon("run", c), "Input file (ORCA/Gaussian style)…", self)
        self.act_input.setShortcut("Ctrl+I")
        self.act_input.setToolTip("Write, check and run a CATRINA input file: ! keywords, %blocks, * xyz, $new_job "
                                  "steps; the same file runs in a terminal (catrina-job) or on a cluster (catrina-submit)")
        self.act_input.triggered.connect(self.input_window)
        rm.addAction(self.act_input)
        vm = mb.addMenu("&View")
        a = QAction("Appearance (sizes, background, axes)…", self)
        a.setShortcut("Ctrl+Shift+A")
        a.triggered.connect(self.appearance)
        vm.addAction(a)
        vm.addSeparator()
        self.view_toggles = {}
        for key, text in (("cart_axes", "Cartesian axes x, y, z (Å)"), ("triad", "Orientation axes in the corner"),
                          ("labels", "Atom labels"), ("cp_labels", "Names of the critical points")):
            a = QAction(text, self, checkable=True)
            a.setChecked(bool(self.viewer.show.get(key)))
            a.toggled.connect(lambda on, k=key: (self.viewer.set_show(k, on), self.display.rebuild()))
            vm.addAction(a)
            self.view_toggles[key] = a
        a = QAction("Perspective", self, checkable=True)
        a.setChecked(bool(self.viewer.style.get("perspective", True)))
        a.toggled.connect(lambda on: self.viewer.set_style("perspective", on))
        vm.addAction(a)
        vm.addSeparator()
        for w, t in (("x", "Look along x"), ("y", "Look along y"), ("z", "Look along z"), ("iso", "Isometric view"),
                     ("reset", "Reset view")):
            a = QAction(t, self)
            a.triggered.connect(lambda _=False, w=w: self.viewer.set_view(w))
            vm.addAction(a)
        vm.addSeparator()
        a = QAction("Save image (high resolution)…", self)
        a.setShortcut("Ctrl+S")
        a.triggered.connect(self.save_view_image)
        vm.addAction(a)
        a = QAction("Copy image", self)
        a.triggered.connect(lambda: QGuiApplication.clipboard().setImage(self.viewer.grab_image(2.0)))
        vm.addAction(a)
        tm = mb.addMenu("&Tools")
        self.act_view = QAction(icon("viewer", c), "3D viewer", self)
        self.act_view.triggered.connect(lambda: self.tabs.setCurrentWidget(self.viewer))
        self.act_maps = QAction(icon("maps", c), "Contour maps on a plane", self)
        self.act_maps.triggered.connect(lambda: self._maps(False))
        self.act_vec = QAction(icon("vectors", c), "Vector maps on a plane (gradient paths)", self)
        self.act_vec.triggered.connect(lambda: self._maps(True))
        self.act_iso = QAction(icon("iso", c), "Isosurfaces and cube files", self)
        self.act_iso.triggered.connect(lambda: self._tool("iso"))
        self.act_lcp = QAction(icon("laplacian", c), "Atomic Laplacian critical points", self)
        self.act_lcp.triggered.connect(lambda: self._tool("lcp"))
        self.act_table = QAction(icon("table", c), "Tables of atoms, critical points and pairs…", self)
        self.act_table.setShortcut("Ctrl+T")
        self.act_table.triggered.connect(self.show_tables)
        for a in (self.act_view, self.act_maps, self.act_vec, self.act_iso, self.act_lcp, self.act_table):
            tm.addAction(a)
        tm.addSeparator()
        a = QAction("VTK viewer (volumes, isosurfaces, mode animation)…", self)
        a.triggered.connect(self._vtk_viewer)
        tm.addAction(a)
        a = QAction("Plot Studio (spectra, convergence, MD)…", self)
        a.triggered.connect(self._plot_studio)
        tm.addAction(a)
        tm.addSeparator()
        a = QAction("Stop the analysis engine", self)
        a.triggered.connect(self.server.stop)
        tm.addAction(a)
        hm = mb.addMenu("&Help")
        a = QAction("User manual (PDF)", self)
        a.setShortcut("F1")
        a.triggered.connect(self.open_manual)
        hm.addAction(a)
        self.act_examples = QAction(icon("run", c), "Examples gallery (every calculation, ready to run)…", self)
        self.act_examples.setShortcut("F2")
        self.act_examples.triggered.connect(self.examples)
        hm.addAction(self.act_examples)
        self.act_cite = QAction(icon("cite", c), "How to cite CATRINA (BibTeX / APA)…", self)
        self.act_cite.triggered.connect(lambda: CiteDialog(self).exec())
        hm.addAction(self.act_cite)
        a = QAction("Diagnose this installation (report for support)…", self)
        a.triggered.connect(self.diagnose)
        hm.addAction(a)
        a = QAction(icon("skull", c), "Calaveritas: Mexican scientists…", self)
        a.triggered.connect(self.calaveritas)
        hm.addAction(a)
        a = QAction(f"About {catrina.NAME}", self)
        a.triggered.connect(self.about)
        hm.addAction(a)

    def _toolbar(self):
        tb = QToolBar("Main")
        tb.setObjectName("main")
        tb.setMovable(False)
        tb.setIconSize(QSize(26, 26))
        tb.setToolButtonStyle(Qt.ToolButtonTextUnderIcon)
        for a, text in ((self.act_calc, "Calculate"), (None, None), (self.act_gen, "Generate"), (self.act_run, "Run"), (self.act_open, "Open"), (None, None),
                        (self.act_view, "Viewer"), (self.act_maps, "Contour maps"), (self.act_vec, "Vector maps"),
                        (self.act_iso, "Isosurfaces"),
                        (self.act_lcp, "Laplacian CPs"), (self.act_table, "Tables"), (None, None), (self.act_prog, "Progress"),
                        (self.act_examples, "Examples"), (self.act_cite, "Cite")):
            if a is None:
                tb.addSeparator()
                continue
            act = QAction(a.icon(), text, self)
            act.setToolTip(a.text())
            act.triggered.connect(a.trigger)
            tb.addAction(act)
        tb.addSeparator()
        st = QLabel(" State ")
        st.setStyleSheet("background: transparent;")
        tb.addWidget(st)
        self.state_combo = QComboBox()
        self.state_combo.setMinimumWidth(260)
        self.state_combo.setToolTip("Analysed state of these results: the DHF state and every correlated, "
                                    "multiconfigurational or excited state of the run (maps, cubes and tables follow it)")
        self.state_combo.activated.connect(self._state_chosen)
        tb.addWidget(self.state_combo)
        spacer = QWidget()
        spacer.setStyleSheet("background: transparent;")
        spacer.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        tb.addWidget(spacer)
        logo = QLabel()
        logo.setPixmap(QPixmap(str(theme.RESOURCES / "catrina_64.png")).scaled(34, 34, Qt.KeepAspectRatio,
                                                                               Qt.SmoothTransformation))
        name = QLabel(f"<b style='letter-spacing:2px'>{catrina.NAME}</b>&nbsp;&nbsp;")
        logo.setStyleSheet("background: transparent;")
        name.setStyleSheet("background: transparent;")
        tb.addWidget(logo)
        tb.addWidget(name)
        self.addToolBar(tb)

    # ------------------------------------------------------------------ actions
    def generate(self):
        d = GenerateDialog(self.settings, self)
        d.gbw_ready.connect(lambda f: self.run_dialog([f]))
        d.exec()

    def run_dialog(self, files=None, preset=None):
        opts = RunOptions.from_dict(self.settings.run_options)
        for k, v in (preset or {}).items():
            if hasattr(opts, k):
                setattr(opts, k, v)
        dlg = RunDialog(self, files=files if isinstance(files, list) else None, options=opts)
        if dlg.exec() != QDialog.Accepted:
            return
        opts = dlg.options()
        self.settings.run_options = opts.to_dict()
        self._engine_path_env()
        for f in dlg.selected_files():
            self.queue.add(f, opts)
        self.show_progress()

    def input_window(self, path=None):
        from catrina.gui.input_editor import InputEditor
        d = InputEditor(self, path=path if isinstance(path, (str, os.PathLike)) else None)
        d.show()
        self._input_windows = getattr(self, "_input_windows", []) + [d]
        return d

    def cluster_window(self, files=None):
        from catrina.gui.cluster_dialog import ClusterDialog
        d = ClusterDialog(self, files=files if isinstance(files, list) else None)
        d.exec()

    def _engine_path_env(self):
        exe = orca.find_orca(self.settings.orca_dir)
        if exe is not None and str(exe.parent) not in os.environ.get("PATH", ""):
            os.environ["PATH"] = str(exe.parent) + os.pathsep + os.environ.get("PATH", "")

    def show_progress(self):
        if self.progress is None:
            self.progress = ProgressWindow(self.queue)
            self.progress.open_results.connect(self.open_results)
        self.progress.show()
        self.progress.raise_()
        self.progress.activateWindow()

    def _job_finished(self, job):
        ok = job.status == "done"
        msg = f"{job.name}: {'finished — ' + (job.final or '') if ok else 'failed — ' + (job.error or '')}"
        self.statusBar().showMessage(msg, 15000)
        if self.tray:
            self.tray.showMessage("CATRINA", msg, QSystemTrayIcon.Information if ok else QSystemTrayIcon.Warning, 8000)
        QApplication_beep()

    def open_results_dialog(self):
        d = QFileDialog.getExistingDirectory(self, "Results folder (…_catrina_v1.0.0_artifacts)")
        if d:
            self.open_results(d)

    def open_gbw_results(self):
        from catrina import wavefunction_io as _W
        fn, _ = QFileDialog.getOpenFileName(self, "Input of a calculation", "", _W.ALL_FILTER + ";;All files (*)")
        if not fn:
            return
        found = find_results_for_input(Path(fn))
        if not found:
            if QMessageBox.question(self, "No results yet", f"{Path(fn).name} has no CATRINA results yet. "
                                    "Run the calculation now?") == QMessageBox.Yes:
                self.run_dialog([fn])
            return
        self.open_results(str(found[-1]))

    def open_results(self, path: str):
        dirs = find_state_dirs(Path(path))
        if not dirs:
            QMessageBox.warning(self, "Open results", f"No CATRINA results (molecular_graph.json) in\n{path}")
            return
        state = dirs[0]
        try:
            res = load_results(state)
        except Exception as exc:
            QMessageBox.warning(self, "Open results", f"The results could not be read:\n{exc}")
            return
        if self.results is not None and self.server.running and self.results.state_dir != res.state_dir:
            self.server.stop()
        self.results = res
        self.viewer.load(res)
        self.selection.set_results(res)
        self.selection.show_object(None)
        self.maps.set_results(res, self.server)
        self.maps.set_lcps(res.laplacian_cps)
        self.lcp.set_results(res)
        self.iso.set_results(res)
        if self.table_win is not None:
            self.table_win.set_results(res)
        self.display.rebuild()
        try:
            from catrina import citation
            hc = res.state_dir.parent / "HOW_TO_CITE.txt"
            if not hc.exists():
                hc.write_text(citation.text_file(), encoding="utf-8")
        except OSError:
            pass
        self._fill_states(res.state_dir)
        self.settings.add_recent(str(state))
        self.welcome.set_recent(self.settings.recent)
        self.setWindowTitle(f"{catrina.NAME} — {res.name}")
        self.tabs.setCurrentWidget(self.viewer)
        self.statusBar().showMessage(f"Opened {res.name}: {', '.join(res.summary_lines())}", 10000)

    def _fill_states(self, state_dir):
        from catrina.results import state_label
        dirs = find_state_dirs(Path(state_dir).parent)
        self.state_combo.blockSignals(True)
        self.state_combo.clear()
        for d in dirs:
            self.state_combo.addItem(state_label(d), str(d))
            if Path(d) == Path(state_dir):
                self.state_combo.setCurrentIndex(self.state_combo.count() - 1)
        self.state_combo.blockSignals(False)

    def _state_chosen(self, idx):
        d = self.state_combo.itemData(idx)
        if d and (self.results is None or Path(d) != Path(self.results.state_dir)):
            self.open_results(d)

    def call(self, route, payload, done, fail, what="request"):
        """Send a request to the analysis engine, starting it first if needed (the request waits)."""
        if self.results is None:
            fail("Open a result first (File ▸ Open results).")
            return
        if self.server.running:
            self.statusBar().showMessage(f"Computing {what}…", 4000)
            self.server.request(route, payload, done, fail)
            return
        self._pending_calls.append((route, payload, done, fail, what))
        self.statusBar().showMessage(f"Starting the analysis engine for the {what} (it reuses the cached "
                                     "calculation; 10–60 s)…", 15000)
        self.ensure_server()

    def ensure_server(self):
        if self.results is None:
            return
        if self.server.running or self.server.proc is not None:
            return
        gbw = self.results.input_path
        if gbw is None:
            QMessageBox.warning(self, "Analysis engine", "The .gbw of these results was not found next to the "
                                "results folder; maps and cubes need it.")
            return
        self._engine_path_env()
        sd = Path(self.results.state_dir).name
        extra = [] if sd == "qtaim_x2c_projected_dhf" else ["--analysis-state", sd]
        self.server.start(gbw, self.results.hamiltonian, extra)
        self._server_status("starting")
        self.statusBar().showMessage("Starting the analysis engine (it reuses the cached calculation)…", 10000)

    def _server_status(self, s):
        c = theme.colors()
        col = {"starting": c["warn"], "ready": c["success"], "stopped": c["muted"], "failed": c["error"]}[s]
        self.server_label.setText(f"<span style='color:{col}'>●</span> analysis engine: {s}")

    def _server_ready(self, port):
        self._server_status("ready")
        self.statusBar().showMessage("Analysis engine ready", 5000)
        pend, self._pending_calls = self._pending_calls, []
        for route, payload, done, fail, what in pend:
            self.statusBar().showMessage(f"Computing {what}…", 4000)
            self.server.request(route, payload, done, fail)

    def _server_failed(self, msg):
        self._server_status("failed")
        pend, self._pending_calls = self._pending_calls, []
        for *_x, fail, _what in pend:
            fail(f"the analysis engine could not start: {msg}")
        QMessageBox.warning(self, "Analysis engine", f"The analysis engine could not start:\n{msg}")

    def _plane_point(self, k, xyz):
        self.maps.set_point(k, xyz)
        self.statusBar().showMessage(f"Plane point {k} set to {xyz[0]:.4f}, {xyz[1]:.4f}, {xyz[2]:.4f} Å", 6000)

    def _show_lcps(self, data):
        self.viewer.set_laplacian_cps(data)
        self.viewer.set_show("laplacian_cps", True)
        self.maps.set_lcps(data)

    def _lcp_filter(self, atoms):
        self.viewer.lcp_atoms = set(atoms)
        self.viewer.update()
        self.display.rebuild()
        self.maps.set_lcp_atoms(atoms)

    def appearance(self):
        if getattr(self, "_appearance", None) is None:
            self._appearance = AppearanceDialog(self.viewer, self.settings, self)
        self._appearance.show(); self._appearance.raise_()

    def _plane_to_3d(self, data, rgba, name, prop):
        self.viewer.add_plane(data, rgba, name, prop)
        self.tabs.setCurrentWidget(self.viewer)
        if data.get("u") is not None:
            self.viewer.face_plane(data["u"], data["v"])
            self.viewer.R = __import__("catrina.gui.canvas3d", fromlist=["_rot"])._rot("x", -0.55) @ self.viewer.R
            self.viewer.update()
        self.statusBar().showMessage("Plane map placed in the 3D view: click on it for the values at any point; "
                                     "Display ▸ Plane maps to hide it", 10000)

    def open_plane_in_viewer(self):
        """File ▸ Open a plane map or cube file in the 3D viewer."""
        from catrina import planeio
        start = str(self.results.state_dir.parent) if self.results is not None else ""
        fn, _ = QFileDialog.getOpenFileName(self, "Open a plane map or a cube file", start,
                                            "Plane maps and cubes (*.cplane.npz *.npz *.cube *.cub);;All files (*)")
        if not fn:
            return
        if self.results is None:
            QMessageBox.information(self, "Open", "Open the results of the molecule first (File ▸ Open results); the "
                                    "map is then placed in its plane around the molecule.")
            return
        if fn.lower().endswith((".cube", ".cub")):
            try:
                org, axes, V, _a, _t = planeio.read_cube(fn)
            except Exception as exc:
                QMessageBox.warning(self, "Open", f"{Path(fn).name} could not be read:\n{exc}")
                return
            if min(V.shape) > 1:      # a 3D cube: isosurfaces
                self._tool("iso")
                self.iso.load_cube_file(fn)
                return
        try:
            data = planeio.load(fn)
        except Exception as exc:
            QMessageBox.warning(self, "Open", f"{Path(fn).name} could not be read:\n{exc}")
            return
        self.maps.load_plane_data(data)
        self.maps.send_to_3d()

    def _vtk_viewer(self):
        from catrina.gui.vtk_view import VTKViewerWindow
        self._vtkw = VTKViewerWindow()
        self._vtkw.resize(1200, 850)
        self._vtkw.show()

    def _plot_studio(self, path=None):
        from catrina.gui.plot_studio import PlotStudio
        self._plotw = PlotStudio()
        self._plotw.resize(1000, 700)
        self._plotw.show()
        if isinstance(path, str) and path:
            self._plotw.open(path)

    def _calculate_menu(self, mb, c):
        """Calculate menu: every calculation of the catalog, by category, plus the hub (Ctrl+K)."""
        from catrina import calculations as K
        cm = mb.addMenu("&Calculate")
        self.act_calc = QAction(icon("calculate", c), "All calculations (hub)…", self)
        self.act_calc.setShortcut("Ctrl+K")
        self.act_calc.setToolTip("One button for every calculation CATRINA can do (Ctrl+K)")
        self.act_calc.triggered.connect(lambda: self.calculations())
        cm.addAction(self.act_calc)
        cm.addSeparator()
        for key, title, desc, colour, calcs in K.by_category():
            sub = cm.addMenu(title)
            sub.setToolTipsVisible(True)
            for calc in calcs:
                a = QAction(calc.title + ("…" if not calc.action else ""), self)
                a.setToolTip(calc.summary)
                a.setStatusTip(calc.summary)
                a.triggered.connect(lambda _=False, i=calc.id: self.calculations(i))
                sub.addAction(a)

    def calculations(self, calc_id=None):
        """The calculations hub; with an id, its form opens directly."""
        from catrina.gui.calculations_hub import CalculationsHub
        hub = getattr(self, "_hubw", None)
        if hub is None:
            hub = self._hubw = CalculationsHub(self)
            hub.open_results.connect(self.open_results)
            hub.plot_results.connect(self._plot_studio)
            hub.run_qtaim.connect(self._run_qtaim_preset)
            hub.action.connect(self._hub_action)
        if isinstance(calc_id, str) and calc_id:
            from catrina import calculations as K
            if K.BY_ID[calc_id].action:
                self._hub_action(K.BY_ID[calc_id].action)
                return
            hub.open_calc(calc_id)
        else:
            hub.show_cards()
        hub.show()
        hub.raise_()
        hub.activateWindow()

    def _hub_action(self, name):
        {"generate": self.generate, "plot_studio": self._plot_studio, "vtk": self._vtk_viewer,
         "examples": self.examples}[name]()

    def _run_qtaim_preset(self, files, preset):
        self.run_dialog(files or None, preset=preset)

    def calaveritas(self):
        """Help > Calaveritas: the animated calaveritas and the list of the Mexican scientists they honour."""
        from catrina.gui.calavera import gallery
        self._calw = gallery(self, theme.colors())
        self._calw.show()

    def examples(self, ex_id=None):
        """The examples gallery: every calculation as a ready-to-run example (Help > Examples gallery)."""
        from catrina.gui.examples_dialog import ExamplesDialog
        self._examplesw = ExamplesDialog(self)
        self._examplesw.open_results.connect(self.open_results)
        self._examplesw.plot_results.connect(self._plot_studio)
        if isinstance(ex_id, str):
            self._examplesw.select(ex_id)
        self._examplesw.show()

    def show_tables(self):
        if self.results is None:
            QMessageBox.information(self, "Tables", "Open a result first (File ▸ Open results).")
            return
        if self.table_win is None:
            from catrina.gui.table_window import TableWindow
            self.table_win = TableWindow(lambda: dict(self.lcp.data), self)
            self.viewer.selected.connect(self.table_win.toggle_from_view)
            self.lcp.show_cps.connect(lambda _d: self.table_win.refresh_objects())
            self.table_win.set_results(self.results)
        self.table_win.show(); self.table_win.raise_(); self.table_win.activateWindow()

    def _maps(self, vector: bool):
        self.maps.set_map_type(vector)
        self.tabs.setCurrentWidget(self.maps)

    def save_view_image(self):
        if self.results is None:
            return
        p = self.results.images_dir / f"{self.results.name}_3d_{time.strftime('%Y%m%d_%H%M%S')}.png"
        if self.viewer.screenshot(p, scale=3.0):
            self.statusBar().showMessage(f"Saved {p} (3× screen resolution, 300 dpi)", 10000)
        else:
            QMessageBox.warning(self, "Save image", f"Could not write {p}")

    def open_manual(self):
        for p in (Path(catrina.__file__).parent / "resources" / "CATRINA_manual.pdf",
                  Path(sys.prefix) / "share" / "catrina" / "CATRINA_manual.pdf"):
            if p.exists():
                QDesktopServices.openUrl(QUrl.fromLocalFile(str(p)))
                return
        QMessageBox.information(self, "Manual", "The manual (CATRINA_manual.pdf) is in the docs folder of the package.")

    def diagnose(self):
        from catrina import diagnose
        try:
            text = diagnose.report()
            path = diagnose._dir() / "catrina_diagnose.txt"
            path.write_text(text, encoding="utf-8")
        except Exception as exc:
            QMessageBox.warning(self, "Diagnose", f"The report could not be written:\n{exc}")
            return
        QGuiApplication.clipboard().setText(text)
        QMessageBox.information(self, "Diagnose", f"The report was written to\n{path}\nand copied to the clipboard. "
                                "Send it (with crash.log and install.log from the same folder, if present) when "
                                "you report a problem.")

    def about(self):
        c = theme.colors()
        badge = ""
        try:
            from catrina.gui import hecho_en_mexico
            import base64
            from PySide6.QtCore import QBuffer, QByteArray, QIODevice
            ba = QByteArray()
            buf = QBuffer(ba)
            buf.open(QIODevice.WriteOnly)
            bg = QColor(c.get("bg0", c.get("bg", "#14121C")))
            hecho_en_mexico.image(480, dark=bg.lightness() < 128).save(buf, "PNG")
            badge = (f"<p><img width='240' src='data:image/png;base64,{base64.b64encode(bytes(ba)).decode()}'/></p>")
        except Exception:
            pass
        QMessageBox.about(self, f"About {catrina.NAME}",
                          f"<h2>{catrina.NAME} {catrina.__version__}</h2>{badge}<p>build {__import__('catrina._build', fromlist=['build']).build()}</p>"
                          f"<p style='color:{c['accent']}'><b>{catrina.MEANING}</b></p>"
                          f"<p><i>{catrina.TAGLINE}</i></p><p>{catrina.DESCRIPTION}</p>"
                          f"<p style='color:{c['muted']}'>{catrina.NAME_STORY}</p>"
                          f"<p>Engine revision {catrina.ENGINE_REVISION}. Built with PySCF, zquatev, Qt (PySide6), matplotlib, "
                          f"scikit-image and RDKit.</p><p><b>How to cite:</b> {citation_apa()}</p>")

    def closeEvent(self, ev):
        if self.queue.current is not None:
            r = QMessageBox.question(self, "Calculations running",
                                     "A calculation is running. Stop it and quit?")
            if r != QMessageBox.Yes:
                ev.ignore()
                return
            self.queue.stop_current()
        self.server.stop()
        if self.progress is not None:
            self.progress.close()
        super().closeEvent(ev)


def citation_apa():
    from catrina import citation
    return citation.apa()


def QApplication_beep():
    from PySide6.QtWidgets import QApplication
    QApplication.beep()

