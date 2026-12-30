"""catrina-platform-check: the evidence an installation can produce about itself, in one archive to send back.

It runs, on the computer where CATRINA is installed (Windows, macOS, Linux, a cluster login node or, through a
job script, a compute node):

1. catrina-atlas --verify (every atlas command parses and passes its gate; seconds);
2. catrina-engine --self-test (SCF, CCSD and 59 QTAIM contracts; about 3 minutes on 2 cores);
3. catrina-validate on a family or on everything (--quick: the scf family only, about 15 minutes on 2 cores; --full: every atlas
   test file, about half an hour on 2 cores);
4. the environment: platform, CPU count, memory, Python and library versions, MPI/scheduler commands found
   (bsub, sbatch, mpirun), GPU (nvidia-smi), the folders CATRINA uses;
5. optionally a scheduler round trip (--scheduler lsf|slurm): a tiny CATRINA job submitted through catrina-submit
   and its result collected.

Everything goes to catrina_platform_<host>_<date>.zip (reports, logs, JSON) with a SUMMARY.md on top. Nothing is
uploaded anywhere: the user sends the archive.

    catrina-platform-check --quick
    catrina-platform-check --full --scheduler slurm --account def-ayers_cpu
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import platform
import shutil
import socket
import subprocess
import sys
import time
import zipfile
from pathlib import Path


def _cmd(name):
    exe = Path(sys.executable).with_name(name + (".exe" if os.name == "nt" else ""))
    if exe.exists():
        return [str(exe)]
    return [sys.executable, "-m", "catrina.programs", name]


def _run(argv, log, timeout):
    t0 = time.time()
    try:
        r = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
        code, out = r.returncode, (r.stdout or "") + (r.stderr or "")
    except subprocess.TimeoutExpired as exc:
        code, out = -999, f"TIMEOUT after {timeout} s\n{exc.stdout or ''}"
    except OSError as exc:
        code, out = -998, f"could not start: {exc}"
    log.write_text(out)
    return code, time.time() - t0, out


def _memory_gb():
    try:
        if os.name == "nt":
            import ctypes

            class M(ctypes.Structure):
                _fields_ = [("l", ctypes.c_ulong), ("load", ctypes.c_ulong), ("tot", ctypes.c_ulonglong),
                            ("av", ctypes.c_ulonglong), ("a", ctypes.c_ulonglong), ("b", ctypes.c_ulonglong),
                            ("c", ctypes.c_ulonglong), ("d", ctypes.c_ulonglong), ("e", ctypes.c_ulonglong)]
            m = M()
            m.l = ctypes.sizeof(M)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
            return round(m.tot / 1e9, 1)
        return round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9, 1)
    except Exception:                                        # noqa: BLE001
        return None


def environment():
    env = {"host": socket.gethostname(), "date": datetime.datetime.now().isoformat(timespec="seconds"),
           "platform": platform.platform(), "machine": platform.machine(), "python": platform.python_version(),
           "executable": sys.executable, "cpus": os.cpu_count(), "memory_gb": _memory_gb(),
           "commands_found": {c: shutil.which(c) for c in ("bsub", "bjobs", "sbatch", "squeue", "mpirun", "srun",
                                                             "nvidia-smi", "blender", "git")}}
    try:
        from catrina import __version__
        from catrina._build import build
        env["catrina"] = f"{__version__} (build {build()})"
    except Exception as exc:                                 # noqa: BLE001
        env["catrina"] = f"? ({exc})"
    for k in ("OMP_NUM_THREADS", "CATRINA_HOME", "LSB_JOBID", "SLURM_JOB_ID", "SLURM_CPUS_PER_TASK"):
        if os.environ.get(k):
            env.setdefault("variables", {})[k] = os.environ[k]
    if shutil.which("nvidia-smi"):
        try:
            env["gpu"] = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=20).stdout
        except Exception:                                    # noqa: BLE001
            pass
    return env


def main(argv=None):
    ap = argparse.ArgumentParser(prog="catrina-platform-check", description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--quick", action="store_true", help="validation of the scf family only (about 15 min on 2 cores)")
    g.add_argument("--full", action="store_true", help="every atlas test file (about half an hour on 2 cores)")
    ap.add_argument("--no-self-test", action="store_true")
    ap.add_argument("--family", default="", help="validate only this atlas family (overrides --quick)")
    ap.add_argument("--scheduler", default=None, metavar="CLUSTER",
                    help="also submit a tiny job through catrina-submit and wait for it: nibi, miztli, slurm, lsf, ... or local")
    ap.add_argument("--account", default="", help="--scheduler slurm: the account (e.g. def-ayers_cpu)")
    ap.add_argument("--queue", default="", help="--scheduler: queue or partition")
    ap.add_argument("--out", default="", help="folder of the work files (default: a new folder here)")
    a = ap.parse_args(argv)
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M")
    host = socket.gethostname().split(".")[0]
    work = Path(a.out or f"catrina_platform_{host}_{stamp}").resolve()
    work.mkdir(parents=True, exist_ok=True)
    rows = []
    env = environment()
    (work / "environment.json").write_text(json.dumps(env, indent=1))
    print(f"CATRINA platform check on {env['host']} ({env['platform']}, {env['cpus']} CPUs, "
          f"{env['memory_gb']} GB): {env['catrina']}")

    def step(name, argv, timeout, ok_text=None):
        print(f"  {name} ...", flush=True)
        code, sec, out = _run(argv, work / f"{name}.log", timeout)
        ok = code == 0 and (ok_text is None or ok_text in out)
        rows.append({"step": name, "exit": code, "seconds": round(sec, 1), "ok": ok,
                     "last_line": out.strip().splitlines()[-1] if out.strip() else ""})
        print(f"    {'OK' if ok else 'FAILED'} ({sec:.0f} s){'' if ok else ': ' + rows[-1]['last_line'][:150]}")
        return ok
    step("atlas_verify", _cmd("catrina-atlas") + ["--verify"], 600, "0 problems")
    if not a.no_self_test:
        step("engine_self_test", _cmd("catrina-engine") + ["--self-test"], 3600, "PASS_SELF_TEST")
    val = _cmd("catrina-validate") + ["--out", str(work / "validation")]
    if a.family:
        val += ["--family", a.family]
    elif a.quick or not a.full:
        val += ["--family", "scf"]
    step("validate", val, 6 * 3600)
    if a.scheduler:
        job = work / "job"
        job.mkdir(exist_ok=True)
        (job / "h2.xyz").write_text("2\nH2\nH 0 0 0\nH 0 0 0.74\n")
        card = job / "check.cjob"
        card.write_text("%job\n  name      catrina_check\n  cluster   " + a.scheduler + "\n"
                        + (f"  account   {a.account}\n" if a.account else "")
                        + (f"  queue     {a.queue}\n" if a.queue else "")
                        + "  cores     1\n  memory    2GB\n  walltime  00:30:00\nend\n%files\n  h2.xyz\nend\n"
                        "%run\n  catrina-scf h2.xyz --method rhf --basis sto-3g\nend\n")
        cwd = os.getcwd()
        os.chdir(job)
        try:
            ok = step("scheduler_submit", _cmd("catrina-submit") + [card.name], 600)
            t0 = time.time()
            while ok and time.time() - t0 < 4 * 3600 and not list(job.rglob("*_scf.json")):
                time.sleep(30)
                _run(_cmd("catrina-submit") + [card.name, "--status"], work / "scheduler_status.log", 120)
            found = bool(list(job.rglob("*_scf.json")))
            rows.append({"step": "scheduler_result", "exit": 0 if found else 1, "seconds": round(time.time() - t0),
                         "ok": found, "last_line": "result of the job found" if found else "no result after waiting"})
        finally:
            os.chdir(cwd)
    L = [f"# CATRINA platform check: {env['host']}", "", f"- {env['catrina']}", f"- {env['platform']}, "
         f"{env['machine']}, Python {env['python']}, {env['cpus']} CPUs, {env['memory_gb']} GB", "",
         "| step | ok | exit | s | last line |", "|---|---|---|---|---|"]
    L += [f"| {r['step']} | {'yes' if r['ok'] else 'NO'} | {r['exit']} | {r['seconds']} | {r['last_line'][:100]} |"
          for r in rows]
    vr = work / "validation" / "report.md"
    if vr.exists():
        L += ["", "Validation report: validation/report.md"]
    (work / "SUMMARY.md").write_text("\n".join(L) + "\n")
    (work / "steps.json").write_text(json.dumps(rows, indent=1))
    zpath = work.with_suffix(".zip")
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for p in work.rglob("*"):
            if p.is_file() and p.stat().st_size < 50e6:
                z.write(p, p.relative_to(work.parent))
    print(f"\n{'ALL STEPS OK' if all(r['ok'] for r in rows) else 'SOME STEPS FAILED'}; send this file: {zpath}")
    return 0 if all(r["ok"] for r in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
