"""Stress test of CATRINA's memory guard under real cgroup limits (Linux, cgroup v1 or v2, a writable cgroup).

    python tools/cgroup_stress.py --limits 4096,2048,1024 --out validation/memory/cgroup_stress.json

Every case runs a CATRINA command inside a child cgroup of this process's cgroup with memory.limit_in_bytes
(v1) or memory.max (v2) set to the limit, and records: exit status (0 finished, 75 orderly stop by the guard,
137/-9 killed by the kernel), the cgroup's oom_kill counter, its peak use, and the guard's diagnostic file.
The pass criterion is "never killed by the kernel": status 0 or 75 (or the admission refusal, status 1 with the
suggested memory), and oom_kill = 0."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from catrina import cgroups  # noqa: E402

CASES = [
    ("scf-fci-forced", "catrina-scf w.xyz --method rhf --basis cc-pvdz --correlation fci --force-memory"),
    ("scf-fci-admission", "catrina-scf w.xyz --method rhf --basis cc-pvdz --correlation fci"),
    ("ccsdt-growing", "catrina-scf bz.xyz --method rhf --basis cc-pvdz --correlation 'ccsd(t)' --force-memory"),
    ("iqa-mp2", "catrina-scf e.xyz --method rhf --basis cc-pvdz --iqa qtaim --iqa-wavefunction mp2 --force-memory"),
    ("thc-large", "catrina-methods thc-ccsd w.xyz --basis aug-cc-pvtz --frozen-core --force-memory"),
]
GEOM = {
    "w.xyz": "3\n\nO 0 0 0.117\nH 0 0.757 -0.467\nH 0 -0.757 -0.467\n",
    "e.xyz": "6\n\nC 0 0 0.6695\nC 0 0 -0.6695\nH 0 0.9289 1.2321\nH 0 -0.9289 1.2321\nH 0 0.9289 -1.2321\n"
             "H 0 -0.9289 -1.2321\n",
    "bz.xyz": "12\n\nC 0.000 1.396 0\nC 1.209 0.698 0\nC 1.209 -0.698 0\nC 0.000 -1.396 0\nC -1.209 -0.698 0\n"
              "C -1.209 0.698 0\nH 0.000 2.479 0\nH 2.147 1.240 0\nH 2.147 -1.240 0\nH 0.000 -2.479 0\n"
              "H -2.147 -1.240 0\nH -2.147 1.240 0\n",
}


def own_cgroup():
    m = cgroups.membership()
    if m["v2"] is not None and os.path.exists("/sys/fs/cgroup/cgroup.controllers"):
        return 2, os.path.join("/sys/fs/cgroup", m["v2"].strip("/"))
    if m["memory"] is not None:
        return 1, os.path.join("/sys/fs/cgroup/memory", m["memory"].strip("/"))
    raise SystemExit("no memory cgroup")


def run_case(version, parent, name, cmd, limit_mb, workdir, timeout):
    cg = os.path.join(parent, f"catrina_stress_{os.getpid()}_{name}_{limit_mb}")
    os.makedirs(cg, exist_ok=True)
    lim = str(int(limit_mb * 2 ** 20))
    if version == 1:
        open(os.path.join(cg, "memory.limit_in_bytes"), "w").write(lim)
    else:
        open(os.path.join(cg, "memory.max"), "w").write(lim)
        open(os.path.join(cg, "memory.swap.max"), "w").write("0")
    t0 = time.time()
    shell = f"echo $$ > {cg}/cgroup.procs && cd {workdir} && exec {cmd}"
    try:
        p = subprocess.run(["bash", "-c", shell], capture_output=True, text=True, timeout=timeout,
                           env=dict(os.environ, OMP_NUM_THREADS="2"))
        status, tail = p.returncode, (p.stdout + p.stderr)[-1500:]
    except subprocess.TimeoutExpired as e:
        status, tail = "timeout", str(e)[-500:]
    dt = time.time() - t0
    if version == 1:
        oc = cgroups._stat(os.path.join(cg, "memory.oom_control"))
        peak = cgroups._int(cgroups._read(os.path.join(cg, "memory.max_usage_in_bytes")))
        ooms = oc.get("oom_kill", 0)
    else:
        ev = cgroups._stat(os.path.join(cg, "memory.events"))
        peak = cgroups._int(cgroups._read(os.path.join(cg, "memory.peak")))
        ooms = ev.get("oom_kill", 0)
    diag = None
    for f in os.listdir(workdir):
        if f.endswith("_memory_abort.json"):
            diag = json.load(open(os.path.join(workdir, f)))
            os.remove(os.path.join(workdir, f))
    try:
        os.rmdir(cg)
    except OSError:
        pass
    killed = status in (137, -9) or ooms > 0
    return {"case": name, "command": cmd, "limit_mb": limit_mb, "status": status, "seconds": round(dt, 1),
            "oom_kill": ooms, "peak_mb": None if peak is None else round(peak / 2 ** 20, 1),
            "killed_by_kernel": bool(killed), "guard_reason": (diag or {}).get("reason"),
            "guard_cgroup": (diag or {}).get("cgroup"), "tail": tail[-600:]}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--limits", default="4096,2048,1024")
    ap.add_argument("--cases", default=",".join(c[0] for c in CASES))
    ap.add_argument("--out", default="cgroup_stress.json")
    ap.add_argument("--timeout", type=float, default=1800)
    a = ap.parse_args(argv)
    version, parent = own_cgroup()
    work = tempfile.mkdtemp(prefix="catrina_stress_")
    for k, v in GEOM.items():
        open(os.path.join(work, k), "w").write(v)
    rows = []
    want = set(a.cases.split(","))
    for lim in (float(x) for x in a.limits.split(",")):
        for name, cmd in CASES:
            if name not in want:
                continue
            r = run_case(version, parent, name, cmd, lim, work, a.timeout)
            rows.append(r)
            print(f"{name:20s} limit {lim:6.0f} MB: status {r['status']}, oom_kill {r['oom_kill']}, peak "
                  f"{r['peak_mb']} MB, {r['seconds']} s, guard: {r['guard_reason']}", flush=True)
    shutil.rmtree(work, ignore_errors=True)
    out = {"cgroup_version": version, "parent": parent, "rows": rows,
           "passed": all(not r["killed_by_kernel"] for r in rows)}
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    print("PASSED" if out["passed"] else "FAILED: the kernel killed at least one case")
    return 0 if out["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
