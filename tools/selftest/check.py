#!/usr/bin/env python3
"""Check one self-test run and write runs/<id>/status.json and, when it failed, runs/<id>/FAILURE.txt.

    check.py ROOT ID RC T_START T_END HOST JOBID        (called at the end of every job)
    check.py ROOT ID --post-mortem                       (the job ended without checking itself)

Only the standard library; runs with Python >= 3.6 (the system Python of CentOS 7 is enough)."""
import glob
import json
import math
import os
import re
import sys
import time

OK_MARK = "CATRINA TERMINATED NORMALLY"


def read(path, limit=None):
    try:
        with open(path, "r", errors="replace") as fh:
            txt = fh.read()
    except (OSError, IOError):
        return ""
    if limit and len(txt) > limit:
        return txt[-limit:]
    return txt


def tail(path, n=25):
    lines = read(path, 400000).splitlines()
    return lines[-n:]


def python_errors(text):
    """Every Python exception of a text: (exception line, 'File ..., line N' just before it)."""
    out = []
    lines = text.splitlines()
    for k, l in enumerate(lines):
        if l.startswith("Traceback (most recent call last)"):
            where, exc = "", ""
            for j in range(k + 1, min(k + 400, len(lines))):
                m = lines[j]
                if m.strip().startswith("File "):
                    where = m.strip()
                elif m and not m.startswith(" ") and re.match(r"^[\w.]+(Error|Exception|Exit|Interrupt|Warning)?\b.*", m):
                    exc = m.strip()
                    break
            out.append((exc or "(exception text not found)", where))
    return out


def lsf_reason(run):
    """What LSF says about a job that ended: TERM_* codes, exit code, memory and time used."""
    info = {}
    for f in sorted(glob.glob(os.path.join(run, "job.*.out"))):
        t = read(f)
        m = re.findall(r"(TERM_[A-Z_]+): ([^\n]*)", t)
        if m:
            info["term"] = ["%s: %s" % x for x in m]
        m = re.search(r"Exited with exit code (\d+)", t)
        if m:
            info["exit_code"] = int(m.group(1))
        if "Successfully completed" in t:
            info["completed"] = True
        for key, rx in (("max_memory", r"Max Memory :\s*([^\n]+)"), ("cpu_time", r"CPU time :\s*([^\n]+)"),
                        ("run_time", r"Run time :\s*([^\n]+)"), ("requested_memory", r"Total Requested Memory :\s*([^\n]+)")):
            m = re.search(rx, t)
            if m:
                info[key] = m.group(1).strip()
        info["file"] = os.path.basename(f)
    # Slurm (Nibi): sched.txt written by the controller from sacct, and the job's slurm-<id>.out
    sched = read(os.path.join(run, "sched.txt")).strip()
    if sched:
        p = (sched.splitlines()[-1].split("|") + [""] * 7)[:7]
        info.update(scheduler="slurm", state=p[0], exit_code_slurm=p[1], run_time=p[2] or info.get("run_time"),
                    max_memory=p[3] or info.get("max_memory"), requested_memory=p[4] or info.get("requested_memory"),
                    node=p[5])
        why = {"TIMEOUT": "SLURM TIMEOUT: the job reached its --time limit (RUNLIMIT)",
               "OUT_OF_MEMORY": "SLURM OUT_OF_MEMORY: the job used more than its --mem (%s, peak %s)" % (p[4], p[3]),
               "NODE_FAIL": "SLURM NODE_FAIL: the compute node failed", "PREEMPTED": "SLURM PREEMPTED",
               "CANCELLED": "SLURM CANCELLED: removed with scancel (or by the administrators)",
               "BOOT_FAIL": "SLURM BOOT_FAIL", "DEADLINE": "SLURM DEADLINE"}.get(p[0].split()[0] if p[0] else "")
        if why:
            info["term"] = info.get("term", []) + [why]
        if p[0].startswith("COMPLETED"):
            info["completed"] = True
        m = re.match(r"(\d+):(\d+)", p[1])
        if m and "exit_code" not in info:
            info["exit_code"] = int(m.group(1))
    for f in sorted(glob.glob(os.path.join(run, "slurm-*.out"))):
        t = read(f, 200000)
        info["file"] = os.path.basename(f)
        for rx, msg in ((r"DUE TO TIME LIMIT", "SLURM TIMEOUT: the job reached its --time limit (RUNLIMIT)"),
                        (r"(?i)oom.kill|out.of.memory|Exceeded job memory limit",
                         "SLURM OUT_OF_MEMORY: the job was killed for using more than its --mem"),
                        (r"DUE TO NODE FAILURE", "SLURM NODE_FAIL: the compute node failed")):
            if re.search(rx, t) and msg not in info.get("term", []):
                info["term"] = info.get("term", []) + [msg]
    return info


def final_energy(log):
    """Energy of the last step in the SUMMARY OF THE STEPS (correlated, optimized or SCF)."""
    i = log.rfind("SUMMARY OF THE STEPS")
    if i < 0:
        return None
    vals = re.findall(r"E = (-?\d+\.\d+) Eh", log[i:])
    return float(vals[-1]) if vals else None


def json_has(run, step, dotted):
    files = sorted(glob.glob(os.path.join(run, "card_step%s_*_scf.json" % step)))
    if not files:
        return False, "no results file card_step%s_*_scf.json" % step
    try:
        with open(files[0]) as fh:
            d = json.load(fh)
    except Exception as exc:
        return False, "cannot read %s: %s" % (os.path.basename(files[0]), exc)
    for k in dotted.split("."):
        if not isinstance(d, dict) or k not in d:
            return False, "%s has no '%s'" % (os.path.basename(files[0]), dotted)
        d = d[k]
    if d is None or (isinstance(d, float) and (math.isnan(d) or math.isinf(d))):
        return False, "%s: '%s' is %r" % (os.path.basename(files[0]), dotted, d)
    return True, ""


def check(root, case, rc, t0, t1, host, jobid, post_mortem=False):
    run = os.path.join(root, "runs", case["id"])
    log = read(os.path.join(run, "card.log"))
    err = read(os.path.join(run, "card.err"))
    reasons, notes = [], []
    st = {"id": case["id"], "cat": case["cat"], "title": case["title"], "rc": rc, "host": host, "jobid": jobid,
          "seconds": (t1 - t0) if (t0 and t1) else None, "checked": time.strftime("%Y-%m-%d %H:%M:%S")}
    lsf = lsf_reason(run)
    if lsf:
        st["lsf"] = lsf
    if post_mortem:
        st["rc"] = rc = lsf.get("exit_code", rc)
        if lsf.get("term"):
            reasons.append("LSF stopped the job: " + "; ".join(lsf["term"]) +
                           (" (memory used %s)" % lsf["max_memory"] if lsf.get("max_memory") else ""))
        elif not lsf:
            reasons.append("the job ended without checking itself and the scheduler left no output "
                           "(killed, node failure, or removed with bkill/scancel)")
        else:
            reasons.append("the job ended without checking itself (exit code %s)" % lsf.get("exit_code", "?"))
    # ---- cases that CATRINA must refuse with a clear message
    if case.get("error"):
        txt = log + "\n" + err
        m = re.search(case["error"], txt)
        if rc not in (0, None) and m:
            st["status"] = "PASS"
            st["kind"] = "rejected as expected"
            line = [l for l in txt.splitlines() if re.search(case["error"], l)]
            st["message"] = (line[0] if line else m.group(0)).strip()[:300]
        else:
            st["status"] = "FAIL"
            if rc == 0:
                reasons.append("CATRINA should have refused this input with a clear message, but it ran and exited 0")
            if not m:
                reasons.append("the expected message /%s/ is not in card.log or card.err" % case["error"])
            pe = python_errors(txt)
            if pe:
                reasons.append("instead it stopped with a Python exception: %s  %s" % pe[-1])
        st["reasons"] = reasons
        return st, log, err
    # ---- normal cases
    allow = set(case.get("allow_rc", [])) | {0}
    if rc not in allow and rc is not None:
        reasons.append("catrina exited with code %s" % rc)
    checking_only = "--check" in case.get("cmd", "")
    if not checking_only and not case.get("allow_rc") and OK_MARK not in log:
        if not log.strip():
            reasons.append("card.log is empty: CATRINA did not start (see card.err and job.*.err)")
        else:
            reasons.append("card.log does not end with '%s'" % OK_MARK)
    if "CATRINA TERMINATED WITH ERRORS" in log and not case.get("allow_rc"):
        reasons.append("the job log says CATRINA TERMINATED WITH ERRORS")
    prog = "?"
    for l in log.splitlines():
        if l.startswith("$ "):
            prog = l[2:].split()[0] if l[2:].split() else "?"
        m = re.match(r"\s*-> return code (-?\d+) in [\d.]+ s; output (\S+)", l)
        if m and m.group(1).startswith("-"):
            sig = -int(m.group(1))
            name = {9: "SIGKILL", 15: "SIGTERM", 11: "SIGSEGV", 6: "SIGABRT", 7: "SIGBUS"}.get(sig, "signal %d" % sig)
            reasons.append("step program %s was killed by %s%s (output %s)" % (
                prog, name, ": almost always the memory limit (of the job or of the node)" if sig == 9 else
                (": a crash inside a compiled library" if sig in (11, 6, 7) else ""), m.group(2)))
            continue
        if m and m.group(1) != "0":
            txt = read(os.path.join(run, m.group(2)))
            pe = python_errors(txt)
            last = [x.strip() for x in txt.splitlines() if x.strip()]
            reasons.append("step program %s returned %s (output %s): %s" % (
                prog, m.group(1), m.group(2), (pe[-1][0] + "  " + pe[-1][1]) if pe else
                ("its last line: " + last[-1][:300] if last else "no output")))
    for m in re.finditer(r"STEP (\d+) OF \d+.*?(?=STEP \d+ OF|\Z)", log, re.S):
        if re.search(r"converged: False", m.group(0)):
            reasons.append("the SCF of step %s did not converge (converged: False)" % m.group(1))
    if re.search(r"(?i)E\s*=\s*nan|ENERGY\s+nan\b", log):
        reasons.append("an energy is NaN in card.log")
    seen, seen_exc = set(), set()
    for f in [os.path.join(run, "card.err"), os.path.join(run, "card.log")] + \
            sorted(glob.glob(os.path.join(run, "*.scf.out"))) + sorted(glob.glob(os.path.join(run, "*.engine.out"))) + \
            sorted(glob.glob(os.path.join(run, "*.err"))):
        if f in seen:
            continue
        seen.add(f)
        for exc, where in python_errors(read(f, 2000000)):
            if exc.startswith("KeyboardInterrupt") and case.get("allow_rc"):
                continue
            if (exc, where) in seen_exc:
                continue
            seen_exc.add((exc, where))
            reasons.append("Python exception in %s: %s  %s" % (os.path.basename(f), exc, where))
    for e in case.get("expect", []):
        if e.startswith("json:"):
            _, step, key = e.split(":", 2)
            ok, why = json_has(run, step, key)
            if not ok:
                reasons.append("expected result missing: " + why)
        elif not re.search(e, log):
            reasons.append("expected in card.log but not found: /%s/" % e)
    if case.get("extern"):
        prog = case["extern"]
        ext_outs = sorted(glob.glob(os.path.join(run, "*_%s.out" % prog))) + sorted(glob.glob(os.path.join(run, "*.scf.out")))
        txt = "\n".join(read(f, 200000) for f in ext_outs)
        if re.search(r"(?i)(command not found|not found on this machine|no %s|%s not found|unable to locate)" % (prog, prog), txt + err):
            notes.append("%s does not seem to be available on the node (module or PATH)" % prog.upper())
    e = final_energy(log)
    st["energy"] = e
    ref = case.get("reference")
    if e is not None and ref is not None:
        st["reference"] = ref
        st["diff"] = e - ref
        tol = case.get("tolerance", 1e-5)
        if case.get("lower_ok") and e < ref - tol:
            notes.append("found a lower CASSCF solution than the reference (%.10f vs %.10f Eh): CASSCF has several "
                         "stationary points; the lower one is the better answer" % (e, ref))
        elif abs(e - ref) > tol:
            reasons.append("final energy %.10f Eh differs from the reference %.10f Eh (built when the test was "
                           "made, same input) by %.2e Eh > %.0e" % (e, ref, e - ref, tol))
    uniq = []
    for r in reasons:                       # the same exception is often in card.log and in the step output
        if r not in uniq:
            uniq.append(r)
    reasons = uniq
    st["status"] = "FAIL" if reasons else "PASS"
    if reasons and not case.get("allow_rc") and (
            "INTERRUPTED by SIGUSR1" in log or any("RUNLIMIT" in t or "TIMEOUT" in t for t in lsf.get("term", []))):
        st["status"] = "TIMEOUT"
        reasons = ["the case did not finish within its run limit (%s); CATRINA saved its checkpoints and stopped "
                   "cleanly where it could. It is too slow for this test, not wrong" % (
                       "; ".join(lsf.get("term", [])) or "warning signal USR1 before the time limit")] + reasons[:2]
    if reasons and case.get("gap"):
        allt = log + "\n" + err + "\n".join(read(f, 200000) for f in glob.glob(os.path.join(run, "*.scf.out")))
        m = re.search(case["gap"], allt)
        if m:
            line = [l for l in allt.splitlines() if re.search(case["gap"], l)]
            st["status"] = "GAP"
            st["message"] = (line[0] if line else m.group(0)).strip()[:300]
            reasons = ["not implemented in CATRINA yet (it says so and stops): " + st["message"]]
    st["reasons"] = reasons + (["note: " + n for n in notes] if reasons else [])
    if notes and not reasons:
        st["notes"] = notes
    return st, log, err


def write_failure(root, st, case):
    run = os.path.join(root, "runs", case["id"])
    L = ["CATRINA self-test FAILURE: %s" % case["id"], "=" * 78, "title    : " + case["title"],
         "category : " + case["cat"], "host     : %s   LSF job %s   exit code %s   %s s" % (
             st.get("host"), st.get("jobid"), st.get("rc"), "%.0f" % st["seconds"] if st.get("seconds") else "?"), "",
         "WHAT FAILED:"]
    L += ["  - " + r for r in st.get("reasons", [])]
    if st.get("lsf"):
        L += ["", "LSF: " + json.dumps(st["lsf"])]
    L += ["", "THE INPUT CARD (card.cin):"] + ["  | " + l for l in read(os.path.join(run, "card.cin")).splitlines()]
    for name in ["card.log", "card.err"] + [os.path.basename(f) for f in sorted(glob.glob(os.path.join(run, "*.scf.out")))
                                             + sorted(glob.glob(os.path.join(run, "job.*.err")))]:
        t = tail(os.path.join(run, name), 40)
        if t:
            L += ["", "LAST LINES OF %s:" % name] + ["  | " + l for l in t]
    with open(os.path.join(run, "FAILURE.txt"), "w") as fh:
        fh.write("\n".join(L) + "\n")


def main(argv):
    root, cid = argv[1], argv[2]
    with open(os.path.join(root, "manifest.json")) as fh:
        man = json.load(fh)
    case = [c for c in man["cases"] if c["id"] == cid][0]
    if len(argv) > 3 and argv[3] == "--post-mortem":
        st, _, _ = check(root, case, None, None, None, None, None, post_mortem=True)
        old = os.path.join(root, "runs", cid, "status.json")
        try:
            with open(old) as fh:
                prev = json.load(fh)
            st.update({k: prev[k] for k in ("host", "jobid", "seconds") if prev.get(k)})
        except Exception:
            pass
    else:
        rc = int(argv[3])
        st, _, _ = check(root, case, rc, float(argv[4]), float(argv[5]), argv[6], argv[7])
    run = os.path.join(root, "runs", cid)
    with open(os.path.join(run, "status.json"), "w") as fh:
        json.dump(st, fh, indent=1)
    if st["status"] != "PASS":
        write_failure(root, st, case)
    elif os.path.exists(os.path.join(run, "FAILURE.txt")):
        os.remove(os.path.join(run, "FAILURE.txt"))
    print("%s %s%s" % (cid, st["status"], "" if st["status"] == "PASS" else ": " + "; ".join(st["reasons"])[:500]))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
