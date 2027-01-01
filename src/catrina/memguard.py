"""Memory guard: a CATRINA program stops in an orderly way, with a diagnostic, before it can exhaust the memory of
the machine (or of its scheduler allocation) - it is never killed by the kernel's out-of-memory killer and never
takes the machine down with it.

Layers 1 and 3 are installed once when a CATRINA program starts (catrina.programs, every console script):

1. Budget: the explicit --memory / CATRINA_MEMORY_MB / scheduler grant, else 85 % of the memory available when the
   program starts (on a 2-core, 8 GB laptop with 6 GB free: 5.1 GB). Sub-libraries are told the budget
   (PySCF max_memory, CATRINA's estimator and out-of-core switches: catrina.resources).
2. Hard limit (opt-in, CATRINA_MEMGUARD_HARD=1; Linux, macOS): RLIMIT_DATA of this process and its children at
   the size of the machine (92 % of the physical memory, or the scheduler grant). It is off by default because
   RLIMIT_DATA counts reserved virtual memory, not memory in use: in testing, a long validation run (one pytest
   process, many PySCF calculations) passed 7.4 GB of reserved data on an 8 GB machine while holding about 2 GB,
   and a PySCF C routine whose malloc then failed ended the process with exit(1); with a limit at the budget, a
   working benzene CCSD became a segmentation fault (the direct J/K driver reserves buffers it never fills and
   does not check malloc). Memory in use is what exhausts a machine, and that is what layer 3 watches.
3. Watchdog thread: every 0.5 s (0.05 s near a limit) the resident memory of this process and of all its children
   is compared with the budget, and the memory left to it - the smaller of the machine's available memory and the
   headroom of its cgroup at every level (catrina.cgroups) - with a floor (10 % of the machine or cgroup, at least
   256 MB). Past either, the largest
   child is terminated, the main thread is interrupted, a diagnostic <program>_memory_abort.json is written
   (peak, budget, what was running) and the program exits with status 75 (EX_TEMPFAIL: rerun with more memory or a
   smaller job). Checkpoints already written stay (SCF .cchk, campaign state).

Admission (memguard.admit): before a stage whose estimated memory exceeds the budget, the program stops with the
estimate, the memory it suggests (--memory) and how to run anyway: --force-memory on any command line,
ForceMemory in a job card, "Run even if the memory estimate does not fit" in the interface. Forced, the stage runs
and the watchdog no longer enforces the budget; the floor on the machine's free memory still stops the program
before the machine runs out (that protection cannot be switched off from a card).

CATRINA_MEMGUARD=0 switches all of it off (for debugging); CATRINA_MEMGUARD_INTERVAL changes the polling period."""
from __future__ import annotations

import json
import os
import sys
import threading
import time
from pathlib import Path

EXIT_MEMORY = 75
_STATE = {"installed": False, "budget_mb": None, "peak_mb": 0.0, "tripped": None, "program": "catrina"}
MB = 2.0 ** 20


def _psutil():
    try:
        import psutil
        return psutil
    except Exception:
        return None


def budget_mb(environ=None):
    env = os.environ if environ is None else environ
    try:
        from catrina.resources import memory_cap_mb, scheduler_grant
        cap = memory_cap_mb(env)
        if cap:
            return float(cap), "explicit limit (CATRINA_MEMORY_MB)"
        g = scheduler_grant(env)
        if g.get("memory_mb"):
            return float(g["memory_mb"]), f"{g['scheduler']} allocation"
    except Exception:
        pass
    avail = available_mb()
    if avail is not None:
        return 0.85 * avail, "85 % of the memory available at start (machine and cgroup)"
    return None, "unknown"


def available_mb():
    """Memory this process can still take (MB): the smaller of the machine's available memory and the headroom of
    its cgroup (catrina.cgroups: limit - use at every level up to the root), or None."""
    ps = _psutil()
    avail = None
    if ps is not None:
        avail = ps.virtual_memory().available / MB
    else:
        try:
            avail = os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / MB
        except (ValueError, OSError, AttributeError):
            avail = None
    try:
        from catrina import cgroups
        h = cgroups.memory().get("headroom_mb")
        if h is not None:
            avail = h if avail is None else min(avail, h)
    except Exception:
        pass
    return avail


def total_mb():
    """Memory of the machine or of the cgroup limit, whichever is smaller (MB), or None."""
    ps = _psutil()
    tot = ps.virtual_memory().total / MB if ps is not None else None
    try:
        from catrina import cgroups
        lim = cgroups.memory().get("limit_mb")
        if lim:
            tot = lim if tot is None else min(tot, lim)
    except Exception:
        pass
    return tot


def set_hard_limit(mb):
    """RLIMIT_DATA soft limit = mb (never above the hard limit). Returns the limit set, or None."""
    try:
        import resource
    except ImportError:                                  # Windows: the watchdog alone
        return None
    lim = int(mb * MB)
    try:
        soft, hard = resource.getrlimit(resource.RLIMIT_DATA)
        if hard != resource.RLIM_INFINITY:
            lim = min(lim, hard)
        if soft != resource.RLIM_INFINITY and soft <= lim:
            return soft / MB
        resource.setrlimit(resource.RLIMIT_DATA, (lim, hard))
        return lim / MB
    except (ValueError, OSError):
        return None


def tree_rss_mb(proc=None):
    ps = _psutil()
    if ps is None:
        return None, []
    p = proc or ps.Process()
    try:
        kids = p.children(recursive=True)
    except Exception:
        kids = []
    tot, rows = 0.0, []
    for q in [p] + kids:
        try:
            r = q.memory_info().rss / MB
        except Exception:
            continue
        tot += r
        rows.append((r, q))
    return tot, rows


def _diagnostic(reason, used, budget, avail):
    d = {"program": _STATE["program"], "argv": sys.argv, "reason": reason, "time": time.strftime("%F %T"),
         "resident_mb": round(used or 0.0, 1), "peak_mb": round(max(_STATE["peak_mb"], used or 0.0), 1),
         "budget_mb": round(budget or 0.0, 1), "budget_source": _STATE.get("source"),
         "machine_available_mb": None if avail is None else round(avail, 1),
         "cgroup": _cgroup_summary(),
         "suggested_memory": f"{suggest_mb(max(_STATE['peak_mb'], used or 0.0)) / 1024:.0f}GB",
         "advice": f"rerun with more memory (--memory {suggest_mb(max(_STATE['peak_mb'], used or 0.0)) / 1024:.0f}GB "
                   "or more, a larger node), or with --force-memory to go past the budget (the machine's own limit "
                   "still applies), or with a smaller basis or active space, density fitting (--eri df) or a "
                   "frozen-core / virtual cutoff; catrina-scf --estimate prints what each stage needs. Checkpoints "
                   "written so far are kept."}
    try:
        p = Path.cwd() / f"{_STATE['program']}_memory_abort.json"
        p.write_text(json.dumps(d, indent=1), encoding="utf-8")
        d["file"] = str(p)
    except OSError:
        pass
    return d


def _cgroup_summary():
    try:
        from catrina import cgroups
        m = cgroups.memory()
        return {k: (round(v, 1) if isinstance(v, float) else v) for k, v in m.items() if k != "levels"}
    except Exception:
        return None


def _trip(reason, used, budget, avail, rows):
    if _STATE["tripped"]:
        return
    _STATE["tripped"] = _diagnostic(reason, used, budget, avail)
    me = os.getpid()
    kids = sorted((r for r in rows if r[1].pid != me), key=lambda t: -t[0])
    for _, q in kids:
        try:
            q.terminate()
        except Exception:
            pass
    sys.stderr.write(f"\n[catrina memory guard] {reason}: {used:.0f} MB resident (budget {budget:.0f} MB). "
                     f"Stopping in order; diagnostic: {_STATE['tripped'].get('file', '-')}\n")
    sys.stderr.flush()
    import _thread
    _thread.interrupt_main()
    # a main thread stuck in one long C call cannot be interrupted: give it a few seconds, then leave with the status
    threading.Timer(float(os.environ.get("CATRINA_MEMGUARD_GRACE", 5.0)), lambda: os._exit(EXIT_MEMORY)).start()


def _emergency(avail, floor):
    """After the trip the main thread may still be allocating inside a C routine: if the memory left keeps falling
    below half the floor, leave at once (the diagnostic is already on disk; checkpoints stay)."""
    sys.stderr.write(f"[catrina memory guard] {avail:.0f} MB left (below {0.5 * floor:.0f} MB) while stopping: "
                     "immediate exit before the kernel's out-of-memory killer\n")
    sys.stderr.flush()
    os._exit(EXIT_MEMORY)


def floor_mb(total):
    """Free-memory floor: 10 % of the machine or cgroup, at least 256 MB, at most 2 GB. Within one poll a C routine
    can take a few hundred MB (measured: 400 MB/s in the MP2 IQA grid arrays), so the floor has to hold that."""
    return min(max(256.0, 0.10 * total), 2048.0)


def _watch(budget0, interval):
    ps = _psutil()
    if ps is None:
        return
    me = ps.Process()
    total = total_mb() or ps.virtual_memory().total / MB
    floor = floor_mb(total)
    _STATE["floor_mb"] = floor
    while True:
        budget = None if forced() else (_STATE["budget_mb"] or budget0)
        used, rows = tree_rss_mb(me)
        wait = interval
        if used is not None:
            _STATE["peak_mb"] = max(_STATE["peak_mb"], used)
            avail = available_mb()
            if avail is None:
                avail = ps.virtual_memory().available / MB
            if _STATE["tripped"]:
                if avail < 0.5 * floor:
                    _emergency(avail, floor)
                wait = 0.02
            elif budget and used > budget:
                _trip("resident memory above the budget", used, budget, avail, rows)
                wait = 0.02
            elif avail < floor:
                _trip(f"only {avail:.0f} MB left to this process in the machine or its cgroup (floor {floor:.0f} MB)",
                      used, budget or 0.0, avail, rows)
                wait = 0.02
            elif avail < 4 * floor or (budget and used > 0.8 * budget):
                # close to a limit a large allocation can cross it between two polls: poll much faster there
                wait = min(interval, 0.05)
        time.sleep(wait)


def _excepthook(kind, value, tb, _old=sys.excepthook):
    if issubclass(kind, MemoryError) or (issubclass(kind, KeyboardInterrupt) and _STATE["tripped"]):
        d = _STATE["tripped"] or _diagnostic(f"allocation refused ({value or 'MemoryError'})", tree_rss_mb()[0],
                                             _STATE["budget_mb"], None)
        sys.stderr.write(f"\n[catrina memory guard] the calculation needs more memory than its budget "
                         f"({_STATE['budget_mb'] or 0:.0f} MB, {_STATE.get('source')}); it stopped cleanly. "
                         f"{d['advice']}\n")
        sys.stderr.flush()
        os._exit(EXIT_MEMORY)
    _old(kind, value, tb)


def install(program=None, environ=None, interval=None):
    """Install the three layers (idempotent). Returns the state dict."""
    env = os.environ if environ is None else environ
    if _STATE["installed"] or str(env.get("CATRINA_MEMGUARD", "1")).strip() in ("0", "off", "no", "false"):
        return _STATE
    _STATE["program"] = program or Path(sys.argv[0] or "catrina").stem or "catrina"
    b, src = budget_mb(env)
    _STATE.update(budget_mb=b, source=src, installed=True)
    if b:
        env.setdefault("CATRINA_MEMGUARD_BUDGET_MB", f"{b:.0f}")
        if str(env.get("CATRINA_MEMGUARD_HARD", "")).strip().lower() in ("1", "yes", "on", "true"):
            _STATE["hard_limit_mb"] = set_hard_limit(machine_limit_mb(b, env))
    sys.excepthook = _excepthook
    iv = float(interval or env.get("CATRINA_MEMGUARD_INTERVAL", 0.5))
    t = threading.Thread(target=_watch, args=(b, iv), name="catrina-memguard", daemon=True)
    t.start()
    if str(env.get("CATRINA_MEMGUARD_PROBE", "")).strip() == "1":
        # integration tests: every program reports that the guard is on before it computes anything
        sys.stderr.write(f"[catrina memory guard] installed for {_STATE['program']}: budget "
                         f"{(b or 0):.0f} MB ({src})\n")
        sys.stderr.flush()
    return _STATE


def machine_limit_mb(budget, environ=None):
    """The hard limit: the scheduler grant if there is one, else 92 % of the physical memory; never below the
    budget (+ 2 % + 64 MB)."""
    env = os.environ if environ is None else environ
    lim = None
    try:
        from catrina.resources import scheduler_grant
        g = scheduler_grant(env)
        if g.get("memory_mb"):
            lim = float(g["memory_mb"])
    except Exception:
        pass
    if lim is None:
        ps = _psutil()
        if ps is not None:
            lim = 0.92 * ps.virtual_memory().total / MB
    floor = (budget or 0.0) * 1.02 + 64
    return max(lim or floor, floor)


def forced(environ=None):
    env = os.environ if environ is None else environ
    return str(env.get("CATRINA_FORCE_MEMORY", "")).strip().lower() in ("1", "yes", "on", "true")


def suggest_mb(need_mb):
    """Memory to ask for: the estimate plus 25 % and the interpreter, rounded up to whole GB."""
    import math
    return 1024.0 * math.ceil((1.25 * float(need_mb) + 600.0) / 1024.0)


def admit(what, need_mb, have_mb, advice="", log=None):
    """Memory admission of one stage. need_mb, have_mb: estimate and budget (MB). Fits -> returns True. Does not
    fit -> without --force-memory stops (SystemExit) with the estimate, the suggested --memory and how to force;
    with it, warns and returns False."""
    if not have_mb or need_mb <= have_mb:
        return True
    sug = suggest_mb(need_mb)
    msg = (f"{what}: estimated {need_mb / 1024:.1f} GB, budget {have_mb / 1024:.1f} GB. Suggested: run with "
           f"--memory {sug / 1024:.0f}GB (or on a node with that much)" + (f"; or {advice}" if advice else "") + ".")
    if forced():
        (log or (lambda t: sys.stderr.write(t + "\n")))(
            "[catrina memory] FORCED (--force-memory): " + msg + " Running anyway; the guard still stops the "
            "program before the machine itself runs out of memory.")
        return False
    raise SystemExit(msg + " To run anyway: --force-memory on the command line, ForceMemory in a job card, or "
                           "'Run even if the memory estimate does not fit' in the interface.")


def update_budget(mb, source):
    """A program that learns its budget after start (--memory) tightens the watchdog (the hard limit stays at the
    machine's size, see the module notes)."""
    if not _STATE["installed"] or not mb:
        return
    _STATE["budget_mb"], _STATE["source"] = float(mb), source
    os.environ["CATRINA_MEMGUARD_BUDGET_MB"] = f"{float(mb):.0f}"


def headroom_mb(mb):
    """Memory left for the arrays of a calculation within a budget of mb: what this process already holds
    (interpreter, libraries) is not available to PySCF's max_memory or CATRINA's out-of-core switches."""
    used = tree_rss_mb()[0] or 0.0
    return max(0.85 * (float(mb) - used), 0.3 * float(mb))


def guarded(fn, program=None):
    """Run fn() under the guard, turning MemoryError into the orderly exit (status 75)."""
    install(program)
    try:
        return fn()
    except MemoryError as e:
        _excepthook(MemoryError, e, None)
    except KeyboardInterrupt:
        if _STATE["tripped"]:
            _excepthook(KeyboardInterrupt, None, None)
        raise
