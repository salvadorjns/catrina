"""Calculation jobs: building engine command lines, a sequential queue and log parsing.

Every job is one ORCA ``.gbw`` file analysed by the engine in its own subprocess; jobs run
one after another.  The engine log is parsed into stages (with their status and a short
detail) so the interface can show what is happening at every moment.
"""
from __future__ import annotations

import json
import re
import shlex
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

from PySide6.QtCore import QObject, QProcess, QProcessEnvironment, Signal

# --------------------------------------------------------------------------------------
# options -> command line
# --------------------------------------------------------------------------------------

QUALITY_PRESETS = {
    "topology": {"label": "Topology only (fast)",
                 "help": "Critical points, molecular graph, maps and Laplacian critical points; no basin integration.",
                 "args": ["--stop-after", "topology"]},
    "standard": {"label": "Standard (certified)",
                 "help": "Production integration with the engine's adaptive, certified grids (recommended).",
                 "args": []},
    "fine": {"label": "Fine",
             "help": "Starts on a finer grid and allows two more refinement levels (slower).",
             "args": ["--grid-level", "7", "--grid-convergence-max-level", "11", "--grid-convergence-auto-extend"]},
}

HAMILTONIANS = {
    "breit": "Dirac-Coulomb-Breit (Gaunt + gauge term) - recommended",
    "gaunt": "Dirac-Coulomb-Gaunt",
    "coulomb": "Dirac-Coulomb",
}

# Correlated densities analysed in addition to the 4c Dirac-Hartree-Fock state (one QTAIM state each).
CORRELATED_METHODS = {
    "gmp2": "MP2",
    "gcisd": "CISD",
    "gccsd": "CCSD",
    "gccsd_t": "CCSD(T)",
    "cis": "CIS (excited states)",
    "casci": "CASCI",
    "casscf": "CASSCF",
    "mrcisd": "MRCISD",
    "fci": "Full CI",
    "dmrg": "DMRG",
}
CAS_METHODS = {"casci", "casscf", "mrcisd", "dmrg"}

TWO_COMPONENT_HAMILTONIANS = {
    "x2c1e": "X2C-1e",
    "amfi": "X2C-1e + AMFI",
    "x2camf": "X2CAMF",
    "amfx2c": "amfX2C",
    "eamfx2c": "eamfX2C",
}

CORRELATION_REFERENCES = {
    "nopair4c": "4c no-pair (all four components) - recommended",
    "mmf2c": "Molecular mean-field X2C (large components; cheaper)",
    "x2c1e": "X2C-1e GHF (legacy; only for ORCA .gbw inputs)",
}

SHARING_MODES = {
    "2rdm": "Exact, from the pair density - recommended",
    "muller": "Mueller approximation (natural spinors)",
    "1rdm": "Single-determinant formula on the correlated 1-RDM",
}

PLANE_PROPERTIES = ["rho", "laplacian", "neg_laplacian", "grad_norm", "G", "K", "V", "H", "ELF"]


@dataclass
class RunOptions:
    hamiltonian: str = "breit"
    basis: str = "dyall-v2z"                # native calculations from a structure (Basis Set Exchange name)
    charge: str = ""                        # native: "" = from the file / neutral
    import_mode: str = "auto"               # files of other programs: auto / orbitals / geometry
    multiplicity: str = ""                  # native: "" = lowest compatible
    density: str = "none"                   # none, or correlated methods separated by commas
    correlation_reference: str = "nopair4c"
    correlation_frozen: int = 0             # frozen core spinors (2 per closed shell)
    correlation_cas: str = ""               # electrons,spinors for CASCI
    correlated_sharing: str = "2rdm"
    correlation_roots: int = 1               # electronic states (ground + excited)
    correlation_state_analysis: str = "manifold"
    correlation_active_spinors: str = ""
    amf_comparison: str = ""                 # comma list of TWO_COMPONENT_HAMILTONIANS
    amf_qtaim: bool = False
    scf_states: str = ""                     # CATRINA SCF states analysed with the DHF one, e.g. "rks/b3lyp,dks/pbe0"
    quality: str = "standard"
    integration: str = "auto"               # AIMAll basin integration: auto / proaim / promega1 / promega5
    detail_atoms: str = "all"               # atoms with basin paths/envelopes
    laplacian_cps_atoms: str = "all"        # atomic Laplacian CPs: all / none / list
    laplacian_cps_core: bool = False
    laplacian_maps: bool = True
    extra_planes: list = field(default_factory=list)
    cubes: list = field(default_factory=list)
    cube_spacing: float = 0.2
    wavefunction_export: bool = True
    threads: int = 0                        # CPU cores (--nprocs); 0 = automatic
    memory_gb: float = 0.0                  # RAM for the run (--memory); 0 = automatic
    memory_fraction: float = 0.8
    cleanup: str = "auto"
    gpu: str = "auto"                       # auto / on / off (CUDA graphics card through CuPy)
    priority: str = "low"                   # low / idle / normal (keeps the desktop responsive)
    extra_args: str = ""

    def to_args(self) -> list[str]:
        a: list[str] = ["--dhf-interaction", self.hamiltonian]
        if str(self.basis or "").strip():
            a += ["--basis", str(self.basis).strip()]     # used only for structure inputs (native set-up)
        if str(self.charge or "").strip():
            a += ["--charge", str(self.charge).strip()]
        if str(self.import_mode or "auto") != "auto":
            a += ["--import-mode", str(self.import_mode)]
        if str(self.multiplicity or "").strip():
            a += ["--multiplicity", str(self.multiplicity).strip()]
        methods = [m for m in str(self.density or "none").split(",") if m and m != "none"]
        if methods:
            a += ["--post-hf", ",".join(methods), "--post-hf-reference", self.correlation_reference or "nopair4c",
                  "--qtaim-correlated-sharing", self.correlated_sharing or "2rdm"]
            if int(self.correlation_frozen or 0) > 0:
                a += ["--post-hf-frozen", str(int(self.correlation_frozen))]
            if any(m in CAS_METHODS for m in methods) and str(self.correlation_cas or "").strip():
                a += ["--post-hf-cas", str(self.correlation_cas).replace(" ", "")]
                if str(self.correlation_active_spinors or "").strip():
                    a += ["--post-hf-active-spinors", str(self.correlation_active_spinors).replace(" ", "")]
            if int(self.correlation_roots or 1) > 1:
                a += ["--post-hf-roots", str(int(self.correlation_roots)),
                      "--post-hf-state-analysis", self.correlation_state_analysis or "manifold"]
        amf = [h for h in str(self.amf_comparison or "").split(",") if h]
        if amf:
            a += ["--x2c-amf-comparison", ",".join(amf)]
            if self.amf_qtaim:
                a += ["--x2c-amf-qtaim"]
        if str(self.scf_states or "").strip():
            a += ["--scf-states", str(self.scf_states).replace(" ", "")]
        a += list(QUALITY_PRESETS.get(self.quality, QUALITY_PRESETS["standard"])["args"])
        if str(self.integration or "auto") != "auto":
            a += ["--qtaim-integration", str(self.integration)]
        if self.detail_atoms and self.detail_atoms != "all":
            a += ["--qtaim-flow-atoms", self.detail_atoms]
        a += ["--laplacian-cps-atoms", self.laplacian_cps_atoms or "none"]
        if self.laplacian_cps_core:
            a += ["--laplacian-cps-include-core"]
        a += ["--laplacian-maps" if self.laplacian_maps else "--no-laplacian-maps"]
        for spec in self.extra_planes:
            a += ["--laplacian-plane", spec]
        if self.cubes:
            a += ["--cube-properties", ",".join(self.cubes), "--cube-spacing", f"{self.cube_spacing:g}"]
        a += ["--wavefunction-export" if self.wavefunction_export else "--no-wavefunction-export"]
        if self.threads > 0:
            a += ["--nprocs", str(self.threads)]
        if float(self.memory_gb or 0) > 0:
            a += ["--memory", f"{float(self.memory_gb):g}GB"]
        a += ["--qtaim-memory-fraction", f"{self.memory_fraction:g}", "--qtaim-cleanup", self.cleanup]
        a += ["--gpu", self.gpu or "auto", "--process-priority", self.priority or "low"]
        if self.extra_args.strip():
            a += shlex.split(self.extra_args)
        return a

    def to_dict(self) -> dict:
        return dict(self.__dict__)

    @classmethod
    def from_dict(cls, d: dict) -> "RunOptions":
        o = cls()
        for k, v in (d or {}).items():
            if hasattr(o, k):
                setattr(o, k, v)
        return o


def engine_python() -> str:
    """The Python of the engine: the interface's own.  On Windows pythonw.exe is used so that no
    console window opens (the output still reaches CATRINA through the pipes of QProcess)."""
    exe = Path(sys.executable)
    if sys.platform == "win32" and exe.name.lower() == "python.exe":
        w = exe.with_name("pythonw.exe")
        if w.is_file():
            return str(w)
    return str(exe)


def engine_command(extra: list[str]) -> list[str]:
    """The engine runs in the same Python environment as the interface."""
    return [engine_python(), "-X", "utf8", "-u", "-m", "catrina.engine", *extra]


def engine_environment() -> QProcessEnvironment:
    """Environment of an engine subprocess: unbuffered output and this package importable."""
    import os
    env = QProcessEnvironment.systemEnvironment()
    env.insert("PYTHONUNBUFFERED", "1")
    env.insert("PYTHONUTF8", "1")            # UTF-8 files and pipes also on Windows
    env.insert("PYTHONIOENCODING", "utf-8")
    env.insert("CATRINA_GUI", "1")
    if os.environ.get("ORCA_DIR"):
        env.insert("ORCA_DIR", os.environ["ORCA_DIR"])
    env.insert("PATH", os.environ.get("PATH", env.value("PATH", "")))
    src = str(Path(__file__).resolve().parents[1])
    old = env.value("PYTHONPATH", "")
    env.insert("PYTHONPATH", src + (os.pathsep + old if old else ""))
    return env


# --------------------------------------------------------------------------------------
# log parsing
# --------------------------------------------------------------------------------------

STAGES = [
    # id, title, explanation, start pattern, done pattern
    ("setup", "Reading the input",
     "Structure, basis set and reference orbitals: a native set-up (structure file, Basis Set Exchange basis, "
     "reference SCF inside CATRINA) or an ORCA .gbw (read directly, or exported with orca_2json when ORCA is installed).",
     r"Starting CATRINA|\"run_start\"|Native set-up", r"Basis/AO audit PASS"),
    ("transfer", "Transferring the orbitals",
     "The reference orbitals are mapped onto the four-component basis and checked (gates A-E).",
     r"Molecule built|Gate E occupied", r"4c kinetic balance|4c backend preflight"),
    ("dhf", "Four-component Dirac-Hartree-Fock",
     "Self-consistent field with the Dirac-Coulomb(-Breit) Hamiltonian; reused from the cache when possible.",
     r"4c backend preflight", r"4c DCB density completeness|SCF CACHE HIT|converged on two full Fock builds|STOP_AFTER_DHF"),
    ("x2c", "Electronic density (X2C decoupling)",
     "The positive-energy (electronic) part of the 4c state is isolated and checked.",
     r"4c DCB density completeness", r"DHF -> X2C decoupled representation built|STOP_AFTER_X2C"),
    ("wavefunction", "Wavefunction folder",
     "WFX/Molden files and spinors written next to the input.",
     r"QTAIM density contract", r"WAVEFUNCTION folder|Wavefunction folder up to date|STOP_AFTER_WAVEFUNCTION"),
    ("topology", "Critical points and molecular graph",
     "Search of all critical points of the density, bond paths and the molecular graph.",
     r"QTAIM\[[^\]]+\] START", r"QTAIM MOLECULAR GRAPH:"),
    ("maps", "Maps, Laplacian critical points and cubes",
     "Laplacian maps of the requested planes, atomic Laplacian critical points and cube files.",
     r"QTAIM MOLECULAR GRAPH:", r"EFFECTIVE BASIN BACKEND|STOP_AFTER_TOPOLOGY|ANALYSIS SERVER|STOP_AFTER_VIEWER"),
    ("integration", "Atomic basins",
     "Interatomic surfaces and integration of every atomic basin (charges, LI/DI, moments).",
     r"EFFECTIVE BASIN BACKEND", r"QTAIM\[[^\]]+\] COMPLETE"),
    ("correlation", "Correlated densities",
     "MP2/CISD/CCSD/CCSD(T)/CASCI on the 4c spinors; each density is analysed as an additional QTAIM state "
     "(only when requested).",
     r"^Correlated states |^X2C correlated", r"(?!)"),
    ("final", "Final quality checks",
     "Electron count, Laplacian and kinetic-energy sum rules, final status.",
     r"QTAIM FINAL SCIENTIFIC QC LEDGER", r"FINAL SCIENTIFIC STATUS"),
]
STAGE_IDS = [s[0] for s in STAGES]
_START = {s[0]: re.compile(s[3]) for s in STAGES}
_DONE = {s[0]: re.compile(s[4]) for s in STAGES}
_LEVEL = re.compile(r"\[(\w+)\]")
_CYCLE = re.compile(r"cycle (\d+)[^:]*: E=([-\d.]+) dE=([-+\d.eE]+)")
_LABEL_LEVEL = re.compile(r"LABEL-PROAIM level (\d+)/(\d+)")
_IAS_LEVEL = re.compile(r"IAS-FIRST basin: level=(\d+)")
_FINAL = re.compile(r"FINAL SCIENTIFIC STATUS:\s*(\S+)")
_STOP = re.compile(r"STOP_AFTER_(\w+)")


class LogParser:
    """Turns engine output lines into stage updates.

    ``feed(line)`` returns a list of events: ("stage", id, status, detail),
    ("log", level, text), ("event", dict) for @@CATRINA lines, ("final", status).
    """

    def __init__(self):
        self.status = {sid: "pending" for sid in STAGE_IDS}
        self.detail = {sid: "" for sid in STAGE_IDS}
        self.final = None
        self.outdir = None
        self.fatal = None

    def _set(self, sid, st, detail=None, out=None):
        if self.status[sid] == st and detail is None:
            return
        self.status[sid] = st
        if detail is not None:
            self.detail[sid] = detail
        if out is not None:
            out.append(("stage", sid, st, self.detail[sid]))

    def _start(self, sid, out):
        k = STAGE_IDS.index(sid)
        for prev in STAGE_IDS[:k]:
            if self.status[prev] == "running":
                self._set(prev, "done", out=out)
            elif self.status[prev] == "pending":
                self._set(prev, "skipped", out=out)
        if self.status[sid] in ("pending", "skipped"):
            self._set(sid, "running", out=out)

    def feed(self, line: str) -> list:
        out: list = []
        line = line.rstrip("\n")
        if not line.strip():
            return out
        if line.startswith("@@CATRINA "):
            try:
                ev = json.loads(line[10:])
            except Exception:
                return out
            if ev.get("event") == "run_start":
                self.outdir = ev.get("outdir")
                self._start("setup", out)
            out.append(("event", ev))
            return out
        m = _LEVEL.search(line[:40])
        level = m.group(1) if m else "INFO"
        text = line.split("] ", 1)[1] if "] " in line[:40] else line
        out.append(("log", level, text))
        if text.startswith("FATAL") or level == "FATAL" or line.startswith("FATAL"):
            self.fatal = text
            for sid in STAGE_IDS:
                if self.status[sid] == "running":
                    self._set(sid, "failed", detail=text[:300], out=out)
            return out
        for sid in STAGE_IDS:
            if _START[sid].search(text) and self.status[sid] in ("pending", "skipped"):
                self._start(sid, out)
            if _DONE[sid].search(text) and self.status[sid] in ("pending", "running", "skipped"):
                if self.status[sid] != "running":
                    self._start(sid, out)
                self._set(sid, "done", out=out)
        m = _CYCLE.search(text)
        if m and self.status["dhf"] == "running":
            self._set("dhf", "running", detail=f"cycle {m.group(1)}: E = {float(m.group(2)):.10f} Ha, "
                                               f"dE = {float(m.group(3)):.1e}", out=out)
        m = _LABEL_LEVEL.search(text) or _IAS_LEVEL.search(text)
        if m and self.status["integration"] == "running":
            lvl = f"level {m.group(1)}" + (f" of {m.group(2)}" if m.lastindex and m.lastindex > 1 else "")
            self._set("integration", "running", detail=f"integration grid {lvl}", out=out)
        if "LAPLACIAN MAP" in text or "ATOMIC LAPLACIAN CPs" in text or text.startswith("CUBE "):
            short = re.sub(r"(?:[A-Za-z]:)?(?:[\\/][^\s\\/,;:]+)+[\\/]([^\s\\/,;:]+)", r"\1", text)
            self._set("maps", self.status["maps"], detail=short[:140], out=out)
        if self.status["correlation"] == "running":
            m2 = re.match(r"(MP2|CISD|CCSD\(T\)|CCSD|CASCI) \(\w+\): (E_corr = \S+ Eh)", text)
            if m2:
                self._set("correlation", "running", detail=f"{m2.group(1)}: {m2.group(2)}", out=out)
            m2 = re.search(r"QTAIM\[(x2c_\w+)\] START", text)
            if m2:
                self._set("correlation", "running", detail=f"QTAIM of state {m2.group(1)}", out=out)
        if "topology preflight PASS" in text and self.status["correlation"] != "running":
            m2 = re.search(r"counts=(\{[^}]*\})", text)
            self._set("topology", "running", detail=f"critical points {m2.group(1) if m2 else ''}", out=out)
        m = _FINAL.search(text)
        if m:
            self.final = m.group(1)
            for sid in STAGE_IDS:
                if self.status[sid] == "running":
                    self._set(sid, "done", out=out)
                elif self.status[sid] == "pending":
                    self._set(sid, "skipped", out=out)
            out.append(("final", self.final))
        m = _STOP.search(text)
        if m and text.startswith("STOP_AFTER"):
            self.final = f"STOPPED_AFTER_{m.group(1)}"
            for sid in STAGE_IDS:
                if self.status[sid] == "running":
                    self._set(sid, "done", out=out)
                elif self.status[sid] == "pending":
                    self._set(sid, "skipped", out=out)
            out.append(("final", self.final))
        return out


# --------------------------------------------------------------------------------------
# jobs and the queue
# --------------------------------------------------------------------------------------

@dataclass
class Job:
    input: Path
    options: RunOptions
    status: str = "queued"          # queued, running, done, failed, stopped
    final: str | None = None
    outdir: str | None = None
    started: float | None = None
    finished: float | None = None
    log_path: Path | None = None
    parser: LogParser = field(default_factory=LogParser)
    error: str | None = None

    @property
    def name(self) -> str:
        return Path(self.input).stem

    def command(self) -> list[str]:
        return engine_command([str(self.input), *self.options.to_args()])

    def elapsed(self) -> float:
        if not self.started:
            return 0.0
        return (self.finished or time.time()) - self.started


class JobQueue(QObject):
    """Runs jobs one after another; each job is an engine subprocess."""

    job_added = Signal(object)
    job_started = Signal(object)
    job_event = Signal(object, object)      # job, parser event tuple
    job_finished = Signal(object)
    queue_idle = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.jobs: list[Job] = []
        self.current: Job | None = None
        self.proc: QProcess | None = None
        self._buf = ""
        self._logfh = None

    def add(self, input_path, options: RunOptions) -> Job:
        job = Job(Path(input_path).resolve(), options)
        self.jobs.append(job)
        self.job_added.emit(job)
        if self.current is None:
            self._next()
        return job

    def _next(self):
        for job in self.jobs:
            if job.status == "queued":
                self._start(job)
                return
        self.current = None
        self.queue_idle.emit()

    def _start(self, job: Job):
        self.current = job
        job.status = "running"
        job.started = time.time()
        logdir = job.input.parent / f"{job.name}_catrina_logs"
        logdir.mkdir(parents=True, exist_ok=True)
        job.log_path = logdir / time.strftime(f"{job.name}_%Y%m%d_%H%M%S.log")
        self._logfh = open(job.log_path, "w", encoding="utf-8", errors="replace")
        self._logfh.write("# " + " ".join(shlex.quote(x) for x in job.command()) + "\n")
        p = QProcess(self)
        p.setProcessEnvironment(engine_environment())
        p.setWorkingDirectory(str(job.input.parent))
        p.setProcessChannelMode(QProcess.MergedChannels)
        p.readyReadStandardOutput.connect(self._read)
        p.finished.connect(self._done)
        p.errorOccurred.connect(self._error)
        self.proc = p
        self._buf = ""
        cmd = job.command()
        p.start(cmd[0], cmd[1:])
        self.job_started.emit(job)

    def _read(self):
        if self.proc is None or self.current is None:
            return
        data = bytes(self.proc.readAllStandardOutput()).decode("utf-8", errors="replace")
        self._buf += data.replace("\r", "\n")
        lines = self._buf.split("\n")
        self._buf = lines.pop()
        for ln in lines:
            if self._logfh:
                self._logfh.write(ln + "\n")
            for ev in self.current.parser.feed(ln):
                if ev[0] == "event" and ev[1].get("event") == "run_start":
                    self.current.outdir = ev[1].get("outdir")
                self.job_event.emit(self.current, ev)
        if self._logfh:
            self._logfh.flush()

    def _error(self, err):
        if self.current is not None and err == QProcess.FailedToStart:
            self.current.error = "The engine could not be started (is CATRINA installed in this Python?)."
            self._finish(failed=True)

    def _done(self, code, status):
        self._read()
        failed = (code != 0) or (status != QProcess.NormalExit)
        self._finish(failed=failed)

    def _finish(self, failed: bool):
        job = self.current
        if job is None:
            return
        job.finished = time.time()
        job.final = job.parser.final
        if job.status == "stopped":
            pass
        elif failed and not (job.final or "").startswith(("PASS", "STOPPED")):
            job.status = "failed"
            job.error = job.error or job.parser.fatal or "The engine stopped with an error (see the log)."
        else:
            job.status = "done"
        if self._logfh:
            self._logfh.close()
            self._logfh = None
        self.proc = None
        self.current = None
        self.job_finished.emit(job)
        self._next()

    def stop_current(self):
        if self.proc is not None and self.current is not None:
            self.current.status = "stopped"
            self.proc.terminate()
            if not self.proc.waitForFinished(5000):
                self.proc.kill()

    def remove_queued(self, job: Job):
        if job.status == "queued":
            self.jobs.remove(job)
