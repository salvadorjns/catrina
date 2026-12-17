"""The analysis server: an engine process that keeps one density in memory.

Maps on planes, cube files, atomic Laplacian critical points and point probes are computed
by ``catrina-engine <file>.gbw --analysis-server`` (it reuses the cached SCF and critical
points of a previous run).  This module starts that process, waits for its port and sends
requests from a worker thread so the interface never freezes.
"""
from __future__ import annotations

import json
import urllib.request
from pathlib import Path

from PySide6.QtCore import QObject, QProcess, QRunnable, QThreadPool, Signal

from catrina.jobs import engine_command, engine_environment

_NO_PROXY = urllib.request.build_opener(urllib.request.ProxyHandler({}))


class _Request(QRunnable):
    def __init__(self, url, payload, done, fail, timeout):
        super().__init__()
        self.url, self.payload, self.done, self.fail, self.timeout = url, payload, done, fail, timeout

    def run(self):
        try:
            data = None if self.payload is None else json.dumps(self.payload).encode("utf-8")
            req = urllib.request.Request(self.url, data=data, method="GET" if data is None else "POST",
                                         headers={"Content-Type": "application/json"})
            with _NO_PROXY.open(req, timeout=self.timeout) as resp:
                res = json.loads(resp.read().decode("utf-8"))
            if res.get("ok"):
                self.done(res)
            else:
                self.fail(str(res.get("error", "unknown error")))
        except Exception as exc:                      # network or JSON problems
            self.fail(f"{type(exc).__name__}: {exc}")


class _Relay(QObject):
    ok = Signal(object, object)       # callback, result
    err = Signal(object, str)


class AnalysisServer(QObject):
    """One engine process serving one molecule (one results folder)."""

    ready = Signal(int)              # port
    failed = Signal(str)
    log_line = Signal(str)
    stopped = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.proc: QProcess | None = None
        self.port: int | None = None
        self.input: Path | None = None
        self.state_dir: str | None = None
        self.status: dict = {}
        self._buf = ""
        self._relay = _Relay()
        self._relay.ok.connect(lambda cb, res: cb(res))
        self._relay.err.connect(lambda cb, msg: cb(msg))
        self.pool = QThreadPool.globalInstance()

    @property
    def running(self) -> bool:
        return self.proc is not None and self.port is not None

    def start(self, gbw: Path, hamiltonian: str = "breit", extra: list | None = None):
        self.stop()
        self.input = Path(gbw).resolve()
        args = [str(self.input), "--analysis-server", "--viewer-port", "0", "--dhf-interaction", hamiltonian,
                "--no-wavefunction-export", *(extra or [])]
        p = QProcess(self)
        p.setProcessEnvironment(engine_environment())
        p.setWorkingDirectory(str(self.input.parent))
        p.setProcessChannelMode(QProcess.MergedChannels)
        p.readyReadStandardOutput.connect(self._read)
        p.finished.connect(self._finished)
        self.proc = p
        self.port = None
        self._buf = ""
        cmd = engine_command(args)
        p.start(cmd[0], cmd[1:])

    def _read(self):
        if self.proc is None:
            return
        self._buf += bytes(self.proc.readAllStandardOutput()).decode("utf-8", errors="replace")
        lines = self._buf.split("\n")
        self._buf = lines.pop()
        for ln in lines:
            if ln.startswith("@@CATRINA "):
                try:
                    ev = json.loads(ln[10:])
                except Exception:
                    continue
                if ev.get("event") == "server_ready":
                    self.port = int(ev["port"])
                    self.state_dir = ev.get("state_dir")
                    self.ready.emit(self.port)
                continue
            self.log_line.emit(ln)
            if ln.startswith("FATAL") or "][FATAL]" in ln:
                self.failed.emit(ln.split("FATAL", 1)[-1].strip(" :]"))

    def _finished(self, code, status):
        was_ready = self.port is not None
        self.proc = None
        self.port = None
        if not was_ready:
            self.failed.emit("The analysis engine stopped before it was ready (see the log).")
        self.stopped.emit()

    def request(self, route: str, payload: dict | None, on_done, on_fail, timeout: float = 3600.0):
        if not self.running:
            on_fail("The analysis engine is not running.")
            return
        url = f"http://127.0.0.1:{self.port}{route}"
        self.pool.start(_Request(url, payload, lambda res: self._relay.ok.emit(on_done, res),
                                 lambda msg: self._relay.err.emit(on_fail, msg), timeout))

    def stop(self):
        if self.proc is not None:
            if self.port is not None:
                try:
                    req = urllib.request.Request(f"http://127.0.0.1:{self.port}/api/shutdown", data=b"{}",
                                                 method="POST", headers={"Content-Type": "application/json"})
                    _NO_PROXY.open(req, timeout=3).read()
                except Exception:
                    pass
            if not self.proc.waitForFinished(8000):
                self.proc.kill()
                self.proc.waitForFinished(3000)
        self.proc = None
        self.port = None
