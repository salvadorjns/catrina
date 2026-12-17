"""Progress window: the queue, the stages of the running job and its live log."""
from __future__ import annotations

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QColor, QTextCharFormat, QTextCursor
from PySide6.QtWidgets import (QCheckBox, QHBoxLayout, QLabel, QListWidget, QListWidgetItem, QPlainTextEdit,
                               QProgressBar, QPushButton, QSplitter, QVBoxLayout, QWidget)

from catrina.gui import theme
from catrina.jobs import STAGES, Job, JobQueue, LogParser

ICON = {"pending": "○", "running": "◐", "done": "●", "skipped": "–", "failed": "✕"}
LEVEL_COLOR = {"FATAL": "error", "WARN": "warn", "SUCCESS": "success", "OK": "success", "STATE": "info",
               "QTAIM": "text", "CHECKPOINT": "muted", "CACHE": "muted", "RESOURCE": "muted", "SYSTEM": "muted",
               "PROVENANCE": "muted", "CHECK": "muted", "INFO": "muted"}


def _fmt_time(s: float) -> str:
    s = int(s)
    return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}" if s >= 3600 else f"{s // 60}:{s % 60:02d}"


class StageRow(QWidget):
    def __init__(self, title, explanation, parent=None):
        super().__init__(parent)
        h = QHBoxLayout(self)
        h.setContentsMargins(4, 3, 4, 3)
        self.icon = QLabel(ICON["pending"])
        self.icon.setFixedWidth(22)
        self.icon.setAlignment(Qt.AlignCenter)
        v = QVBoxLayout()
        v.setSpacing(0)
        self.title = QLabel(title)
        self.title.setToolTip(explanation)
        self.detail = QLabel("")
        self.detail.setProperty("role", "hint")
        self.detail.setWordWrap(True)
        v.addWidget(self.title)
        v.addWidget(self.detail)
        h.addWidget(self.icon)
        h.addLayout(v, 1)
        self.set("pending", "")

    def set(self, status, detail):
        c = theme.colors()
        col = {"pending": c["muted"], "running": c["accent"], "done": c["success"], "skipped": c["muted"],
               "failed": c["error"]}[status]
        self.icon.setText(ICON[status])
        self.icon.setStyleSheet(f"color:{col}; font-size:15pt;")
        weight = "600" if status == "running" else "400"
        self.title.setStyleSheet(f"color:{c['text'] if status != 'skipped' else c['muted']}; font-weight:{weight};")
        self.detail.setText(detail or "")
        self.detail.setVisible(bool(detail))


class ProgressWindow(QWidget):
    open_results = Signal(str)

    def __init__(self, queue: JobQueue, parent=None):
        super().__init__(parent, Qt.Window)
        self.setWindowTitle("CATRINA — calculations")
        self.setWindowIcon(theme.app_icon())
        self.resize(1080, 720)
        self.queue = queue
        self.job_items: dict[int, QListWidgetItem] = {}
        self.shown_job: Job | None = None
        split = QSplitter(Qt.Horizontal, self)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(10, 10, 10, 10)
        head = QHBoxLayout()
        self.headline = QLabel("No calculation running")
        self.headline.setProperty("role", "subtitle")
        self.elapsed = QLabel("")
        self.elapsed.setProperty("role", "muted")
        head.addWidget(self.headline, 1)
        head.addWidget(self.elapsed)
        lay.addLayout(head)
        self.bar = QProgressBar()
        self.bar.setRange(0, len(STAGES))
        self.bar.setFormat("%v of %m stages")
        lay.addWidget(self.bar)
        lay.addWidget(split, 1)

        left = QWidget(); lv = QVBoxLayout(left); lv.setContentsMargins(0, 0, 0, 0)
        lab = QLabel("Queue"); lab.setProperty("role", "subtitle")
        lv.addWidget(lab)
        self.joblist = QListWidget()
        self.joblist.currentItemChanged.connect(self._job_selected)
        lv.addWidget(self.joblist, 1)
        lab2 = QLabel("Stages"); lab2.setProperty("role", "subtitle")
        lv.addWidget(lab2)
        self.rows = {}
        for sid, title, expl, *_ in STAGES:
            r = StageRow(title, expl)
            self.rows[sid] = r
            lv.addWidget(r)
        split.addWidget(left)

        right = QWidget(); rv = QVBoxLayout(right); rv.setContentsMargins(0, 0, 0, 0)
        tb = QHBoxLayout()
        lab3 = QLabel("Log"); lab3.setProperty("role", "subtitle")
        self.verbose = QCheckBox("Show all lines")
        self.verbose.setChecked(False)
        tb.addWidget(lab3); tb.addStretch(1); tb.addWidget(self.verbose)
        rv.addLayout(tb)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(20000)
        self.log.setStyleSheet("font-family: 'JetBrains Mono','DejaVu Sans Mono',monospace; font-size: 9pt;")
        rv.addWidget(self.log, 1)
        bh = QHBoxLayout()
        self.stop_btn = QPushButton("Stop this calculation")
        self.stop_btn.setProperty("role", "danger")
        self.stop_btn.clicked.connect(self.queue.stop_current)
        self.open_btn = QPushButton("Open results")
        self.open_btn.setProperty("role", "primary")
        self.open_btn.clicked.connect(self._open)
        self.open_btn.setEnabled(False)
        bh.addWidget(self.stop_btn); bh.addStretch(1); bh.addWidget(self.open_btn)
        rv.addLayout(bh)
        split.addWidget(right)
        split.setSizes([360, 720])

        queue.job_added.connect(self._added)
        queue.job_started.connect(self._started)
        queue.job_event.connect(self._event)
        queue.job_finished.connect(self._finished)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)
        self.timer.start(1000)
        for j in queue.jobs:
            self._added(j)

    # ------------------------------------------------------------------
    def _job_text(self, job: Job) -> str:
        st = {"queued": "waiting", "running": "running", "done": "finished", "failed": "failed",
              "stopped": "stopped"}[job.status]
        extra = f" — {job.final}" if job.final else ""
        return f"{job.name}   [{st}{extra}]"

    def _added(self, job: Job):
        it = QListWidgetItem(self._job_text(job))
        it.setData(Qt.UserRole, id(job))
        it.setToolTip(str(job.input))
        self.joblist.addItem(it)
        self.job_items[id(job)] = it
        if self.shown_job is None:
            self.joblist.setCurrentItem(it)

    def _find(self, jid):
        for j in self.queue.jobs:
            if id(j) == jid:
                return j
        return None

    def _job_selected(self, cur, prev):
        if cur is None:
            return
        job = self._find(cur.data(Qt.UserRole))
        if job is None:
            return
        self.shown_job = job
        for sid, *_ in STAGES:
            self.rows[sid].set(job.parser.status[sid], job.parser.detail[sid])
        self._update_bar()
        self.log.clear()
        if job.log_path and job.log_path.exists():
            for ln in job.log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-4000:]:
                for ev in LogParser().feed(ln):
                    if ev[0] == "log":
                        self._append_log(ev[1], ev[2])
        self._update_head()

    def _started(self, job: Job):
        it = self.job_items.get(id(job))
        if it:
            it.setText(self._job_text(job))
            self.joblist.setCurrentItem(it)

    def _event(self, job: Job, ev):
        if job is not self.shown_job:
            return
        if ev[0] == "stage":
            self.rows[ev[1]].set(ev[2], ev[3])
            self._update_bar()
            self._update_head()
        elif ev[0] == "log":
            self._append_log(ev[1], ev[2])
        elif ev[0] == "final":
            self._update_head()

    _QUIET_LEVELS = ("RESOURCE", "CACHE", "CHECKPOINT", "SYSTEM", "PROVENANCE", "CHECK", "DEBUG", "TIMING")

    def _append_log(self, level, text):
        if level in self._QUIET_LEVELS and not self.verbose.isChecked():
            return
        important = level in ("FATAL", "WARN", "SUCCESS", "STATE", "INIT", "X2C", "CORRELATION") or any(
            k in text for k in ("START", "COMPLETE", "MOLECULAR GRAPH", "LAPLACIAN MAP", "cycle", "converged",
                                "topology preflight", "ATOMIC LAPLACIAN", "CUBE", "WAVEFUNCTION", "LABEL-PROAIM level",
                                "FINAL", "Gate E", "SCF CACHE"))
        if not important and not self.verbose.isChecked():
            return
        c = theme.colors()
        fmt = QTextCharFormat()
        fmt.setForeground(QColor(c.get(LEVEL_COLOR.get(level, "text"), c["text"])))
        cur = self.log.textCursor()
        cur.movePosition(QTextCursor.End)
        cur.insertText(f"[{level}] {text[:600]}\n", fmt)
        self.log.setTextCursor(cur)
        self.log.ensureCursorVisible()

    def _finished(self, job: Job):
        it = self.job_items.get(id(job))
        if it:
            it.setText(self._job_text(job))
            col = theme.colors()["success" if job.status == "done" else "error"]
            it.setForeground(QColor(col))
        if job is self.shown_job:
            for sid, *_ in STAGES:
                self.rows[sid].set(job.parser.status[sid], job.parser.detail[sid])
            self._update_head()

    def _update_bar(self):
        job = self.shown_job
        if job is None:
            return
        n = sum(1 for s in job.parser.status.values() if s in ("done", "skipped"))
        self.bar.setValue(n)

    def _update_head(self):
        job = self.shown_job
        if job is None:
            return
        running = [STAGES[i][1] for i, sid in enumerate(job.parser.status) if job.parser.status[sid] == "running"]
        if job.status == "running":
            self.headline.setText(f"{job.name}: {running[0] if running else 'starting…'}")
        elif job.status == "queued":
            self.headline.setText(f"{job.name}: waiting for the previous calculation")
        elif job.status == "done":
            self.headline.setText(f"{job.name}: finished — {job.final or 'done'}")
        elif job.status == "stopped":
            self.headline.setText(f"{job.name}: stopped by the user")
        else:
            self.headline.setText(f"{job.name}: failed — {(job.error or '')[:160]}")
        self.open_btn.setEnabled(bool(job.outdir) and job.status in ("done", "failed", "stopped"))
        self.stop_btn.setEnabled(job.status == "running")

    def _tick(self):
        job = self.shown_job
        if job is not None and job.started:
            self.elapsed.setText(f"elapsed {_fmt_time(job.elapsed())}")

    def _open(self):
        job = self.shown_job
        if job is not None and job.outdir:
            self.open_results.emit(job.outdir)
