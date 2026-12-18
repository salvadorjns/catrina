#!/usr/bin/env python3
"""Self-test report and the logs/ folder.

    report.py ROOT              REPORT.txt, report.csv, report.json; logs/ and the bundle to send
    report.py ROOT --collect ID copy the relevant files of one finished run into logs/ (called by the daemon)

logs/ keeps, for every finished case, only what matters (input, job log, errors, LSF output, status, and for a
failure FAILURE.txt and the step outputs), in logs/PASS/<id>/ or logs/FAIL/<id>/. logs/SUMMARY.txt is the short
summary; catrina-selftest-logs.tar.gz packs SUMMARY.txt, REPORT.txt, report.csv and logs/FAIL (all the failures)
plus the job logs of the passed cases cut to their summary, small enough to send. Python >= 3.6, standard library."""
import csv
import glob
import io
import json
import os
import re
import shutil
import sys
import tarfile
import time

MAX_COPY = 3 * 1024 * 1024          # bytes copied per file into logs/ (the end of the file when longer)


def load(path, default=None):
    try:
        with open(path) as fh:
            return json.load(fh)
    except Exception:
        return default


def state_of(root, cid):
    st = load(os.path.join(root, "runs", cid, "status.json"))
    if st:
        return st
    sdir = os.path.join(root, "state")
    s = {"id": cid, "status": "QUEUED"}
    if os.path.exists(os.path.join(sdir, cid + ".jobid")):
        with open(os.path.join(sdir, cid + ".jobid")) as fh:
            s["jobid"] = fh.read().strip()
        lsf = ""
        if os.path.exists(os.path.join(sdir, cid + ".lsf")):
            with open(os.path.join(sdir, cid + ".lsf")) as fh:
                lsf = fh.read().strip()
        s["status"] = {"PEND": "PENDING", "RUN": "RUNNING", "PSUSP": "SUSPENDED", "USUSP": "SUSPENDED",
                       "SSUSP": "SUSPENDED", "PENDING": "PENDING", "RUNNING": "RUNNING", "COMPLETING": "RUNNING",
                       "CONFIGURING": "RUNNING", "SUSPENDED": "SUSPENDED", "REQUEUED": "PENDING"}.get(lsf, "SUBMITTED")
    return s


def copy_tail(src, dst):
    size = os.path.getsize(src)
    if size <= MAX_COPY:
        shutil.copy2(src, dst)
        return
    with open(src, "rb") as fh:
        fh.seek(size - MAX_COPY)
        data = fh.read()
    with open(dst, "wb") as out:
        out.write(("[... first %d bytes left out; full file: %s ...]\n" % (size - MAX_COPY, src)).encode())
        out.write(data)


def collect(root, cid):
    """Copy the relevant files of a finished run into logs/PASS/<id> or logs/FAIL/<id>."""
    run = os.path.join(root, "runs", cid)
    st = load(os.path.join(run, "status.json"), {})
    verdict = st.get("status") if st.get("status") in ("PASS", "GAP", "TIMEOUT") else "FAIL"
    for v in ("PASS", "FAIL", "GAP", "TIMEOUT"):                                       # a rerun may change the verdict
        old = os.path.join(root, "logs", v, cid)
        if os.path.isdir(old):
            shutil.rmtree(old)
    dst = os.path.join(root, "logs", verdict, cid)
    os.makedirs(dst)
    pats = ["card.cin", "card.log", "card.err", "status.json", "FAILURE.txt", "job.*.out", "job.*.err", "card_first.log",
            "slurm-*.out", "sched.txt", "run.sh", "attempts.txt"]
    if verdict == "FAIL":
        pats += ["*.scf.out", "*.engine.out", "*_orca.out", "*_gaussian.log", "card_step*_*.log", "*.err", "step*.out"]
    done = set()
    for p in pats:
        for f in sorted(glob.glob(os.path.join(run, p))):
            b = os.path.basename(f)
            if b not in done and os.path.isfile(f):
                done.add(b)
                copy_tail(f, os.path.join(dst, b))
    return verdict


def summary_lines(root, man, states):
    n = sum(1 for s in states.values() if s["status"] != "NOT SELECTED")
    count = {}
    for s in states.values():
        count[s["status"]] = count.get(s["status"], 0) + 1
    fin = sum(count.get(k, 0) for k in ("PASS", "FAIL", "GAP", "TIMEOUT", "NOT RUN"))
    hb = os.path.join(root, "state", "heartbeat")
    alive = ""
    if os.path.exists(os.path.join(root, "state", "FINISHED")):
        alive = "controller finished (every case done)"
    elif os.path.exists(os.path.join(root, "PROBLEM.txt")):
        with open(os.path.join(root, "PROBLEM.txt")) as fh:
            alive = "CONTROLLER STOPPED BY A PROBLEM: " + " ".join(fh.read().split("\n")[2:]).strip()
    elif os.path.exists(os.path.join(root, "state", "STOPPED")):
        alive = "controller STOPPED (./self-test.sh to continue)"
    elif os.path.exists(hb):
        age = time.time() - os.path.getmtime(hb)
        alive = "controller alive (last beat %d s ago)" % age if age < 900 else "CONTROLLER NOT RUNNING (last beat %d min ago)" % (age // 60)
    L = ["CATRINA SELF-TEST  -  %s" % time.strftime("%Y-%m-%d %H:%M:%S"),
         "built %s from CATRINA %s   queue %s, %s cores, %s MB per job, at most %s jobs in the queue" % (
             man.get("built", "?"), man.get("catrina_build", "?"),
             load(os.path.join(root, "state", "config.json"), {}).get("queue", man.get("queue", "q_residual")),
             man.get("cores", 8), load(os.path.join(root, "state", "config.json"), {}).get("mem_mb", "?"),
             load(os.path.join(root, "state", "config.json"), {}).get("max_active", 8)),
         "%d cases: %d finished (%d PASS, %d FAIL, %d GAP = not implemented yet, %d TIMEOUT = too slow, %d NOT RUN by "
         "the deadline), %d running, %d pending in the queue, %d waiting to be sent.  %s" % (
             n, fin, count.get("PASS", 0), count.get("FAIL", 0), count.get("GAP", 0), count.get("TIMEOUT", 0),
             count.get("NOT RUN", 0), count.get("RUNNING", 0),
             count.get("PENDING", 0) + count.get("SUBMITTED", 0) + count.get("SUSPENDED", 0), count.get("QUEUED", 0), alive)]
    bar = int(40 * fin / max(n, 1))
    L.append("[" + "#" * bar + "." * (40 - bar) + "] %d%%" % (100 * fin // max(n, 1)))
    return L


def selected(root, man):
    try:
        with open(os.path.join(root, "state", "todo.txt")) as fh:
            ids = set(l.strip() for l in fh if l.strip())
        return ids or set(c["id"] for c in man["cases"])
    except (OSError, IOError):
        return set(c["id"] for c in man["cases"])


def report(root):
    man = load(os.path.join(root, "manifest.json"))
    sel = selected(root, man)
    states = {}
    for c in man["cases"]:
        st = state_of(root, c["id"])
        if c["id"] not in sel and st["status"] == "QUEUED":
            st["status"] = "NOT SELECTED"
        states[c["id"]] = st
    head = summary_lines(root, man, states)
    L = list(head) + [""]
    cats = []
    for c in man["cases"]:
        if c["cat"] not in cats:
            cats.append(c["cat"])
    L.append("%-44s %5s %5s %5s %5s %5s %5s" % ("CATEGORY", "PASS", "FAIL", "GAP", "SLOW", "RUN", "WAIT"))
    for cat in cats:
        ids = [c["id"] for c in man["cases"] if c["cat"] == cat]
        k = [states[i]["status"] for i in ids if states[i]["status"] != "NOT SELECTED"]
        if not k:
            continue
        slow = k.count("TIMEOUT") + k.count("NOT RUN")
        n = (k.count("PASS"), k.count("FAIL"), k.count("GAP"), slow, k.count("RUNNING"))
        L.append("%-44s %5d %5d %5d %5d %5d %5d" % ((cat[:44],) + n + (len(k) - sum(n),)))
    L.append("(SLOW = TIMEOUT or NOT RUN by the deadline; WAIT = in the queue or not sent yet)")
    fails = [c for c in man["cases"] if states[c["id"]]["status"] == "FAIL"]
    L += ["", "FAILURES (%d)  -  every file is in logs/FAIL/<id>/; FAILURE.txt explains each one" % len(fails), "-" * 78]
    for c in fails:
        s = states[c["id"]]
        L.append("%s   [%s]  %s" % (c["id"], c["cat"], c["title"]))
        for r in s.get("reasons", []):
            L.append("    - " + r)
    slow = [c for c in man["cases"] if states[c["id"]]["status"] in ("TIMEOUT", "NOT RUN")]
    if slow:
        L += ["", "TOO SLOW OR NOT REACHED BY THE DEADLINE (%d)" % len(slow), "-" * 78]
        for c in slow:
            L.append("%s   [%s]  %s" % (c["id"], states[c["id"]]["status"], c["title"]))
    gaps = [c for c in man["cases"] if states[c["id"]]["status"] == "GAP"]
    if gaps:
        L += ["", "NOT IMPLEMENTED YET (%d)  -  CATRINA stops with a clear message" % len(gaps), "-" * 78]
        for c in gaps:
            L.append("%s   %s" % (c["id"], c["title"]))
            L.append("    - " + states[c["id"]].get("message", ""))
    L += ["", "ALL CASES", "-" * 78,
          "%-34s %-8s %9s %20s %10s  %s" % ("id", "status", "time(s)", "final energy (Eh)", "vs ref", "host / job")]
    rows = []
    for c in man["cases"]:
        s = states[c["id"]]
        e = s.get("energy")
        d = s.get("diff")
        L.append("%-34s %-8s %9s %20s %10s  %s %s" % (
            c["id"][:34], s["status"], "%.0f" % s["seconds"] if s.get("seconds") else "",
            "%.10f" % e if isinstance(e, float) else "", "%.1e" % d if isinstance(d, float) else "",
            s.get("host") or "", s.get("jobid") or ""))
        rows.append([c["id"], c["cat"], c["title"], s["status"], s.get("seconds") or "", e if e is not None else "",
                     d if d is not None else "", s.get("host") or "", s.get("jobid") or "",
                     " | ".join(s.get("reasons", []) or s.get("notes", []) or ([s["message"]] if s.get("message") else []))])
    with open(os.path.join(root, "REPORT.txt"), "w") as fh:
        fh.write("\n".join(L) + "\n")
    with open(os.path.join(root, "report.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "category", "title", "status", "seconds", "energy_Eh", "diff_vs_reference_Eh", "host",
                    "job", "reasons_or_notes"])
        w.writerows(rows)
    with open(os.path.join(root, "report.json"), "w") as fh:
        json.dump({"summary": head, "cases": states}, fh, indent=1)
    os.makedirs(os.path.join(root, "logs"), exist_ok=True)
    with open(os.path.join(root, "logs", "SUMMARY.txt"), "w") as fh:
        fh.write("\n".join(head + [""] + L[len(head) + 1:L.index("ALL CASES") - 1]) + "\n")
    bundle(root, man, states)
    return head


def bundle(root, man, states):
    """catrina-selftest-logs.tar.gz: what to send back - summary, report, every failure, short logs of the rest."""
    out = os.path.join(root, "catrina-selftest-logs.tar.gz")
    tmp = out + ".tmp"
    with tarfile.open(tmp, "w:gz") as tar:
        for f in ("logs/SUMMARY.txt", "REPORT.txt", "report.csv"):
            p = os.path.join(root, f)
            if os.path.exists(p):
                tar.add(p, arcname="catrina-selftest/" + f)
        for v in ("FAIL", "GAP", "TIMEOUT"):
            fdir = os.path.join(root, "logs", v)
            if os.path.isdir(fdir):
                tar.add(fdir, arcname="catrina-selftest/logs/" + v)
        for c in man["cases"]:
            if states[c["id"]]["status"] != "PASS":
                continue
            log = os.path.join(root, "logs", "PASS", c["id"], "card.log")
            if not os.path.exists(log):
                continue
            with open(log, errors="replace") as fh:
                txt = fh.read()
            i = txt.rfind("SUMMARY OF THE STEPS")
            short = txt[i - 100:] if i > 0 else txt[-4000:]
            data = ("%s  PASS  (%s)\n\n" % (c["id"], c["title"]) + short).encode()
            ti = tarfile.TarInfo("catrina-selftest/logs/PASS/%s.summary.txt" % c["id"])
            ti.size, ti.mtime = len(data), int(time.time())
            tar.addfile(ti, io.BytesIO(data))
    os.replace(tmp, out)


def main(argv):
    root = os.path.abspath(argv[1])
    if len(argv) > 3 and argv[2] == "--collect":
        print(collect(root, argv[3]))
        return 0
    for l in report(root):
        print(l)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
