#!/usr/bin/env python3
"""A small asynchronous LSF for testing the self-test controller on any Linux computer.

bsub < job.sh   runs the script in the background (its own process group) with LSB_JOBID and LS_SUBCWD set,
                #BSUB -o/-e honoured (%J replaced), and prints "Job <N> is submitted to queue <Q>."
bjobs [-a] [-w] the jobs with their state (RUN while running, DONE/EXIT after); -p -l <id> prints a reason
bkill <id>      kills the job's process group (state EXIT)
bqueues -l Q    prints MEMLIMIT (FAKE_LSF_MEM, default "8 G")
lshosts, bmgroup  minimal answers
State: $FAKE_LSF_DIR (default /tmp/fake_lsf_<user>). FAKE_LSF_SLOTS limits running jobs (others PEND)."""
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

D = Path(os.environ.get("FAKE_LSF_DIR", f"/tmp/fake_lsf_{os.environ.get('USER', 'u')}"))
D.mkdir(parents=True, exist_ok=True)
SLOTS = int(os.environ.get("FAKE_LSF_SLOTS", "4"))


def jobs():
    out = {}
    for f in D.glob("*.json"):
        try:
            out[int(f.stem)] = json.loads(f.read_text())
        except Exception:
            pass
    return out


def save(j):
    (D / f"{j['id']}.json").write_text(json.dumps(j))


def alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def refresh():
    """Update states; start pending jobs when slots are free."""
    js = jobs()
    running = 0
    for j in sorted(js.values(), key=lambda x: x["id"]):
        if j["stat"] == "RUN":
            rc = D / f"{j['id']}.rc"
            if rc.exists():
                j["stat"] = "DONE" if rc.read_text().strip() == "0" else "EXIT"
                save(j)
            elif not alive(j["pid"]):
                j["stat"] = "EXIT"; save(j)
            else:
                running += 1
    for j in sorted(js.values(), key=lambda x: x["id"]):
        if j["stat"] == "PEND" and running < SLOTS:
            start(j); running += 1
    return jobs()


def start(j):
    env = {**os.environ, "LSB_JOBID": str(j["id"]), "LS_SUBCWD": j["cwd"], "LSB_QUEUE": j["queue"]}
    out = open(j["out"], "w") if j["out"] else subprocess.DEVNULL
    err = open(j["err"], "w") if j["err"] else subprocess.STDOUT
    rc = D / f"{j['id']}.rc"
    p = subprocess.Popen(["bash", "-c", f'bash "{j["script"]}"; echo $? > "{rc}"'], cwd=j["cwd"], env=env,
                         stdout=out, stderr=err, stdin=subprocess.DEVNULL, start_new_session=True)
    j["pid"], j["stat"], j["start"] = p.pid, "RUN", time.time()
    save(j)


def bsub(argv):
    text = sys.stdin.read()
    n = max(jobs(), default=0) + 1
    opts = dict(re.findall(r"^#BSUB\s+-(\w+)\s+(.*?)\s*(?:#.*)?$", text, re.M))
    cwd = os.getcwd()
    fix = lambda s: os.path.join(cwd, s.replace("%J", str(n))) if s else ""
    script = D / f"{n}.sh"
    script.write_text(text)
    j = {"id": n, "name": opts.get("J", "job"), "queue": opts.get("q", "normal"), "cwd": cwd,
         "out": fix(opts.get("o", "")), "err": fix(opts.get("e", "")), "script": str(script), "stat": "PEND",
         "pid": 0, "submit": time.time()}
    save(j)
    refresh()
    print(f"Job <{n}> is submitted to queue <{j['queue']}>.")


def bjobs(argv):
    js = refresh()
    if "-l" in argv:
        jid = int(argv[-1])
        print(f"Job <{jid}>, PENDING REASONS: (fake LSF) waiting for a free slot")
        return
    show_all = "-a" in argv
    rows = [j for j in js.values() if show_all or j["stat"] in ("RUN", "PEND")]
    if not rows:
        print("No unfinished job found" if not show_all else "No job found", file=sys.stderr)
        return
    print("JOBID   USER    STAT  QUEUE      FROM_HOST   EXEC_HOST   JOB_NAME   SUBMIT_TIME")
    for j in sorted(rows, key=lambda x: x["id"]):
        print(f"{j['id']:<7d} {os.environ.get('USER', 'u'):<7s} {j['stat']:<5s} {j['queue']:<10s} login1      "
              f"{'node1' if j['stat'] != 'PEND' else '-':<11s} {j['name']:<10s} Dec 17 08:00")


def bkill(argv):
    for a in argv:
        if a.isdigit():
            js = jobs()
            j = js.get(int(a))
            if j:
                if j["pid"]:
                    try:
                        os.killpg(j["pid"], signal.SIGKILL)
                    except OSError:
                        pass
                j["stat"] = "EXIT"; save(j)
                print(f"Job <{a}> is being terminated")


def bqueues(argv):
    q = argv[-1] if argv else "normal"
    print(f"QUEUE: {q}\n  -- fake queue\nMEMLIMIT\n {os.environ.get('FAKE_LSF_MEM', '8 G')}\nHOSTS:  all")


def lshosts(argv):
    print("HOST_NAME  type  model  cpuf ncpus maxmem maxswp server RESOURCES\nnode1 X86_64 x 1.0 8 8G 1G Yes ()")


def bmgroup(argv):
    print("GROUP_NAME HOSTS\nall node1")


if __name__ == "__main__":
    {"bsub": bsub, "bjobs": bjobs, "bkill": bkill, "bqueues": bqueues, "lshosts": lshosts,
     "bmgroup": bmgroup}[Path(sys.argv[0]).name](sys.argv[1:])
