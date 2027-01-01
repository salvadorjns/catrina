"""Cores and memory that a CATRINA run may use.

Every CATRINA program accepts ``--nprocs N`` and ``--memory SIZE`` (e.g. ``16GB``, ``4000MB``, ``0.5TB``).
Without them the limits come, in this order, from the environment variables ``CATRINA_NPROCS`` and
``CATRINA_MEMORY`` (set by the job scripts of ``catrina-submit``), from the allocation of the batch scheduler
(Slurm, LSF, PBS/Torque, SGE), from the CPU affinity / cgroup of the process, and finally from the machine.

``apply()`` exports the result so that every library and every worker process stays inside it:
OMP/MKL/OpenBLAS thread variables, PySCF's thread count and ``max_memory``, and ``CATRINA_NPROCS`` /
``CATRINA_MEMORY_MB`` for the CATRINA engine (its QTAIM worker pool and RAM guard read them).
"""
from __future__ import annotations

import os
import sys
import re

_UNITS = {"": 1.0, "B": 1.0 / 2**20, "K": 1.0 / 1024, "KB": 1.0 / 1024, "KIB": 1.0 / 1024, "M": 1.0, "MB": 1.0,
          "MIB": 1.0, "G": 1024.0, "GB": 1024.0, "GIB": 1024.0, "T": 1024.0**2, "TB": 1024.0**2, "TIB": 1024.0**2}


def parse_memory(text, default_unit="MB"):
    """'16GB' -> 16384.0 (MB). A bare number is read in ``default_unit``. Returns None for empty input."""
    if text is None:
        return None
    if isinstance(text, (int, float)):
        return float(text) * _UNITS[default_unit.upper()]
    s = str(text).strip().upper().replace(" ", "")
    if not s:
        return None
    m = re.fullmatch(r"([0-9]*\.?[0-9]+)([A-Z]*)", s)
    if not m or m.group(2) not in _UNITS:
        raise ValueError(f"memory '{text}' not understood (examples: 16GB, 4000MB, 0.5TB)")
    unit = m.group(2) or default_unit.upper()
    return float(m.group(1)) * _UNITS[unit]


def format_memory(mb):
    mb = float(mb)
    return f"{mb / 1024:.4g} GB" if mb >= 1024 else f"{mb:.0f} MB"


def scheduler_grant(environ=None):
    """Cores and memory granted by a batch scheduler to this job, from its environment variables."""
    env = os.environ if environ is None else environ
    g = {"scheduler": None, "cores": None, "memory_mb": None}

    def _int(k):
        v = str(env.get(k, "")).strip()
        m = re.match(r"^(\d+)", v)
        return int(m.group(1)) if m else None

    if env.get("SLURM_JOB_ID"):
        g["scheduler"] = "slurm"
        cpt = _int("SLURM_CPUS_PER_TASK")
        ntasks = _int("SLURM_NTASKS") or 1
        g["cores"] = (cpt * ntasks) if cpt else (_int("SLURM_CPUS_ON_NODE") or _int("SLURM_JOB_CPUS_PER_NODE"))
        if _int("SLURM_MEM_PER_NODE"):
            g["memory_mb"] = float(_int("SLURM_MEM_PER_NODE"))
        elif _int("SLURM_MEM_PER_CPU") and g["cores"]:
            g["memory_mb"] = float(_int("SLURM_MEM_PER_CPU")) * g["cores"]
    elif env.get("LSB_JOBID"):
        g["scheduler"] = "lsf"
        g["cores"] = _int("LSB_DJOB_NUMPROC") or _int("LSB_MAX_NUM_PROCESSORS")
    elif env.get("PBS_JOBID"):
        g["scheduler"] = "pbs"
        g["cores"] = _int("PBS_NP") or _int("NCPUS") or _int("PBS_NUM_PPN")
        mem = env.get("PBS_RESC_MEM") or env.get("PBS_RESC_TOTAL_MEM")
        if mem:
            try:
                g["memory_mb"] = parse_memory(str(mem).lower().replace("b", "B").upper(), "B")
            except ValueError:
                pass
    elif env.get("JOB_ID") and env.get("NSLOTS"):
        g["scheduler"] = "sge"
        g["cores"] = _int("NSLOTS")
    elif env.get("OAR_JOB_ID"):
        g["scheduler"] = "oar"
        try:                                          # one line per core given to the job
            g["cores"] = len([l for l in open(env.get("OAR_NODEFILE", "")).read().split() if l]) or None
        except OSError:
            pass
    elif env.get("_CONDOR_JOB_AD"):
        g["scheduler"] = "htcondor"
        try:
            ad = open(env["_CONDOR_JOB_AD"]).read()
            m = re.search(r"^RequestCpus\s*=\s*(\d+)", ad, re.M)
            g["cores"] = int(m.group(1)) if m else None
            m = re.search(r"^RequestMemory\s*=\s*(\d+)", ad, re.M)
            g["memory_mb"] = float(m.group(1)) if m else None
        except OSError:
            pass
    elif env.get("FLUX_JOB_ID"):
        g["scheduler"] = "flux"                       # cores: the CPU affinity Flux gives the job
    return g


def machine():
    """Logical CPUs usable by this process and memory (MB) of the machine or of its cgroup."""
    try:
        cpus = len(os.sched_getaffinity(0))
    except Exception:
        cpus = os.cpu_count() or 1
    total = avail = None
    try:
        import psutil
        vm = psutil.virtual_memory()
        total, avail = vm.total / 2**20, vm.available / 2**20
    except Exception:
        pass
    # the cgroup of this process (v1/v2, nested, every ancestor): its limit and the headroom left in it
    cg = {}
    try:
        from catrina import cgroups
        cg = cgroups.memory()
        if cg.get("limit_mb"):
            total = cg["limit_mb"] if total is None else min(total, cg["limit_mb"])
        if cg.get("headroom_mb") is not None:
            avail = cg["headroom_mb"] if avail is None else min(avail, cg["headroom_mb"])
        q = cgroups.cpu_quota()
        if q:
            cpus = min(cpus, max(1, int(q)))
    except Exception:
        pass
    return {"cores": max(1, int(cpus)), "memory_mb": total, "available_mb": avail,
            "cgroup": {k: cg.get(k) for k in ("version", "path", "limit_mb", "headroom_mb", "oom_kills")} if cg else None}


def resolve(nprocs=None, memory=None, environ=None):
    """Return {'cores', 'memory_mb', 'source'}: explicit options, CATRINA_* variables, scheduler, machine."""
    env = os.environ if environ is None else environ
    mach = machine()
    grant = scheduler_grant(env)
    cs, ms = [], []
    if nprocs not in (None, "", 0, "0"):
        cores = int(nprocs); cs.append("--nprocs")
    elif str(env.get("CATRINA_NPROCS", "")).strip().isdigit() and int(env["CATRINA_NPROCS"]) > 0:
        cores = int(env["CATRINA_NPROCS"]); cs.append("CATRINA_NPROCS")
    elif grant["cores"]:
        cores = int(grant["cores"]); cs.append(f"{grant['scheduler']} allocation")
    else:
        cores = mach["cores"]; cs.append("machine")
    if cores > mach["cores"]:
        cores = mach["cores"]; cs.append(f"clamped to the {mach['cores']} usable CPUs")
    mem = None
    if memory not in (None, "", 0, "0"):
        mem = parse_memory(memory, "MB"); ms.append("--memory")
    elif env.get("CATRINA_MEMORY"):
        mem = parse_memory(env["CATRINA_MEMORY"], "MB"); ms.append("CATRINA_MEMORY")
    elif str(env.get("CATRINA_MEMORY_MB", "")).strip():
        mem = float(env["CATRINA_MEMORY_MB"]); ms.append("CATRINA_MEMORY_MB")
    elif grant["memory_mb"]:
        mem = float(grant["memory_mb"]); ms.append(f"{grant['scheduler']} allocation")
    else:
        mem = mach["memory_mb"]; ms.append("machine")
    if mem and mach["memory_mb"] and mem > mach["memory_mb"]:
        mem = mach["memory_mb"]; ms.append(f"clamped to the {format_memory(mach['memory_mb'])} of the machine")
    return {"cores": int(max(1, cores)), "memory_mb": float(mem) if mem else None,
            "source": f"cores: {', '.join(cs)}; memory: {', '.join(ms)}", "memory_source": ms[0],
            "scheduler": grant["scheduler"]}


def apply(nprocs=None, memory=None, environ=None, pyscf=True, force=False):
    """Resolve the limits and export them (environment of this process and of its children, PySCF)."""
    env = os.environ if environ is None else environ
    r = resolve(nprocs, memory, env)
    if force:
        env["CATRINA_FORCE_MEMORY"] = "1"
    n = str(r["cores"])
    explicit = nprocs not in (None, "", 0, "0") or bool(env.get("CATRINA_NPROCS"))
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
        if explicit or not env.get(k):
            env[k] = n
    env["CATRINA_NPROCS"] = n
    arrays_mb = None
    if r["memory_mb"] and r["memory_source"] != "machine":
        env["CATRINA_MEMORY_MB"] = f"{r['memory_mb']:.0f}"
        try:
            from catrina import memguard
            if environ is None:
                memguard.update_budget(r["memory_mb"], r["memory_source"])
            arrays_mb = memguard.headroom_mb(r["memory_mb"])
        except Exception:
            arrays_mb = 0.85 * r["memory_mb"]
        r["arrays_mb"] = arrays_mb
        # PySCF reads PYSCF_MAX_MEMORY (MB) for the default Mole.max_memory: the budget minus what the interpreter
        # and the libraries already hold, so that the process as a whole stays inside the budget
        env["PYSCF_MAX_MEMORY"] = f"{arrays_mb:.0f}"
    elif not env.get("PYSCF_MAX_MEMORY"):
        # no explicit limit: the guard's budget (85 % of what the machine and its cgroup still offer), not PySCF's
        # fixed 4000 MB default, which wastes a large node and overcommits a small one
        try:
            from catrina import memguard
            b, _ = memguard.budget_mb(env)
            if b:
                arrays_mb = memguard.headroom_mb(b)
                r["arrays_mb"] = arrays_mb
                env["PYSCF_MAX_MEMORY"] = f"{arrays_mb:.0f}"
        except Exception:                                  # noqa: BLE001
            pass
    if environ is None:
        scratch_dir(env)                     # every temporary file of this run in one folder, removed at the end
    elif not env.get("PYSCF_TMPDIR"):
        env["PYSCF_TMPDIR"] = os.getcwd()
    if environ is None:
        _limit_loaded_pools(r["cores"])
    if pyscf:
        try:
            from pyscf import lib
            lib.num_threads(r["cores"])
            lib.param.TMPDIR = env["PYSCF_TMPDIR"]
            if arrays_mb:
                lib.param.MAX_MEMORY = int(arrays_mb)
                from pyscf import __config__, gto
                __config__.MAX_MEMORY = int(arrays_mb)
                gto.Mole.max_memory = int(arrays_mb)    # class default read when a Mole is built
        except Exception:
            pass
    return r


def _limit_loaded_pools(n):
    """The thread variables above reach child processes and libraries loaded later; BLAS and OpenMP pools that
    numpy/scipy already started read them at load time only. threadpoolctl resizes those (a job given 8 cores on a
    shared 40-core node must not run 40 BLAS threads); numba, if loaded, gets set_num_threads."""
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(limits=int(n))
    except Exception:                                  # noqa: BLE001 - optional at run time
        pass
    nb = sys.modules.get("numba")
    if nb is not None:
        try:
            nb.set_num_threads(min(int(n), nb.config.NUMBA_NUM_THREADS))
        except Exception:                              # noqa: BLE001
            pass


_SCRATCH = {}


def scratch_dir(env=None):
    """The scratch folder of this process: <base>/catrina_scratch_<host>_<pid>, base = CATRINA_SCRATCH or the
    working folder (on cluster nodes /tmp is small: Miztli "Errno 28 ... file write failed" in GHF QCISD(T) of
    PbH4). PySCF's files (CC/CI/ao2mo h5), Cholesky/DF integral stores, DMRG and optimizer scratch and every
    tempfile.mkdtemp() of CATRINA go there (TMPDIR, PYSCF_TMPDIR, tempfile.tempdir). The folder is removed when
    the program ends - normally, by an exception, or by SIGTERM/SIGHUP/SIGINT (converted to an orderly exit) -
    so no integral file stays behind. A folder left by a process killed with SIGKILL (LSF memory limit, node
    failure) is removed by the next CATRINA run in the same folder once that process no longer exists on this
    host. CATRINA_KEEP_SCRATCH=1 keeps it (debugging)."""
    import atexit
    import shutil
    import signal
    import socket
    import tempfile
    env = os.environ if env is None else env
    if _SCRATCH.get("path") and _SCRATCH.get("pid") == os.getpid():
        return _SCRATCH["path"]
    base = env.get("CATRINA_SCRATCH") or os.getcwd()
    host = socket.gethostname().split(".")[0]
    _remove_stale_scratch(base, host)
    path = os.path.join(base, f"catrina_scratch_{host}_{os.getpid()}")
    try:
        os.makedirs(path, exist_ok=True)
    except OSError:
        path = tempfile.mkdtemp(prefix="catrina_scratch_")
    me = os.getpid()
    _SCRATCH.update(path=path, pid=me)
    for k in ("PYSCF_TMPDIR", "TMPDIR", "TMP", "TEMP"):
        env[k] = path
    tempfile.tempdir = path

    def _clean():
        if os.getpid() != me or env.get("CATRINA_KEEP_SCRATCH") == "1":
            return
        shutil.rmtree(path, ignore_errors=True)
    atexit.register(_clean)

    def _orderly(signum, frame):
        raise SystemExit(128 + signum)
    import threading
    if threading.current_thread() is threading.main_thread():
        for sig in (signal.SIGTERM, signal.SIGHUP):
            try:
                if signal.getsignal(sig) in (signal.SIG_DFL, None):
                    signal.signal(sig, _orderly)
            except (ValueError, OSError, AttributeError):
                pass
    return path


def _remove_stale_scratch(base, host):
    """Remove catrina_scratch_<host>_<pid> folders of processes that no longer exist on this host."""
    import glob
    import shutil
    for d in glob.glob(os.path.join(base, f"catrina_scratch_{host}_*")):
        try:
            pid = int(d.rsplit("_", 1)[1])
        except ValueError:
            continue
        if pid == os.getpid():
            continue
        try:
            os.kill(pid, 0)
            continue                                   # still running
        except ProcessLookupError:
            shutil.rmtree(d, ignore_errors=True)
        except PermissionError:
            continue


def memory_cap_mb(environ=None):
    """The CATRINA memory budget in MB (CATRINA_MEMORY_MB), or None."""
    env = os.environ if environ is None else environ
    try:
        v = float(env.get("CATRINA_MEMORY_MB", "") or 0)
        return v if v > 0 else None
    except ValueError:
        return None


def add_arguments(parser):
    """--nprocs and --memory for an argparse parser."""
    parser.add_argument("--nprocs", "--cores", dest="nprocs", type=int, default=None,
                        help="CPU cores to use (default: the scheduler allocation, CATRINA_NPROCS, or all the cores "
                             "this process may use)")
    parser.add_argument("--memory", "--ram", dest="memory", default=None,
                        help="memory to use, e.g. 16GB or 4000MB (default: the scheduler allocation, CATRINA_MEMORY, "
                             "or the memory of the machine)")
    parser.add_argument("--force-memory", action="store_true",
                        help="run although the memory estimate says the job does not fit (the suggestion is printed; "
                             "the guard still stops the program before the machine itself runs out of memory)")
    return parser
