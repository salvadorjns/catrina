#!/usr/bin/env python3
"""Controller of the bond formation/breaking campaign on Miztli (LSF).

    controller.py run ROOT        the loop (catrina-dimers.sh starts it with nohup; cron restarts it)
    controller.py once ROOT       one cycle and leave (for tests)
    controller.py report ROOT     rewrite INVENTORY.csv and REPORT.txt now
    controller.py retry ROOT      failed jobs: their failed steps are tried again (archives are opened again)
    controller.py upgrade ROOT B  a new CATRINA build B is installed: jobs in LSF are left alone, failed jobs are
                                  sent again, waiting jobs get the new run.sh

What a cycle does (every POLL seconds, 600 by default):
  1. reads bjobs -a -w and finds the jobs of the campaign that left LSF;
  2. a job that left: preempted (TERM_PREEMPT) -> sent again, the step it was in is not counted; finished with
     every step done -> done; with steps not done yet (killed: memory, time, node, removed) -> sent again (it goes on
     from its last finished step and from CATRINA's checkpoints); with steps that failed twice -> failed (its logs are
     kept);
  3. a finished reference optimization -> writes the 8 points of that system (frozen geometries) and their jobs;
  4. a point whose jobs are all finished -> its small result files are copied to results/ and the folder is
     compressed (tar.xz -9e) into archive/ (failed jobs included, so nothing is lost) and removed;
  5. sends the next jobs (priority: optimizations, then light systems first) while fewer than MAX_ACTIVE are in LSF;
  6. rewrites state/jobs.json (memory of what was sent), INVENTORY.csv and REPORT.txt.
Python >= 3.6, standard library only."""
import csv
import json
import math
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import campaign as CP  # noqa: E402
import systems as SY  # noqa: E402

KB_FIX_EPOCH = int(os.environ.get("CATRINA_DIMERS_KB_EPOCH", "1798045477"))        # 2026-12-23 11:04:37 -06:00: catrina-scf repairs the 4c kinetic balance (49d9f84)
ACTIVE = ("PEND", "RUN", "PSUSP", "USUSP", "SSUSP", "WAIT", "PROV")


def _dump(obj, path, indent=1):
    """json.dump to a temporary file and os.replace: a job killed by its time limit never leaves a cut JSON
    (the energies of a scan, the job list) behind."""
    tmp = "%s.tmp%d" % (path, os.getpid())
    with open(tmp, "w") as fh:
        json.dump(obj, fh, indent=indent)
    os.replace(tmp, path)


def build_mismatch(root):
    """The installed CATRINA build when it is not the one this campaign was made for (BUILD), else None. The
    controller then sends nothing: jobs written for a newer CATRINA would fail in an older one."""
    if os.environ.get("ALLOW_OLD_BUILD") == "1":
        return None
    try:
        want = open(os.path.join(root, "BUILD")).read().strip()
        from catrina._build import build
        inst = build().split()[0]
    except Exception:
        return None
    return inst if want and inst and inst != "unknown" and inst != want else None

def lsf_usage(path):
    """Max Memory (MB), run time (s), host and end of one LSF output file (job.<id>.out), as far as it says."""
    out = {}
    try:
        txt = open(path, errors="replace").read()
    except OSError:
        return out
    m = re.findall(r"Max Memory\s*:\s*([\d.]+)\s*([KMGT]?B)", txt)
    if m:
        v, u = m[-1]
        out["max_mb"] = float(v) * {"KB": 1 / 1024.0, "MB": 1.0, "GB": 1024.0, "TB": 1024.0 ** 2}.get(u, 1.0)
    m = re.findall(r"Run time\s*:\s*([\d.]+)\s*sec", txt)
    if m:
        out["run_s"] = float(m[-1])
    m = re.findall(r"Job was executed on host\(s\) <(?:\d+\*)?([^>]+)>", txt)
    if m:
        out["host"] = m[-1]
    if "Successfully completed" in txt:
        out["end"] = "completed"
    else:
        t = re.findall(r"TERM_[A-Z_]+", txt)
        e = re.findall(r"Exited with exit code (\d+)", txt)
        out["end"] = t[-1] if t else ("exit %s" % e[-1] if e else "")
    return out


# what a failed step says, from the most to the least specific; the third field: does sending it again with the
# same input help (infrastructure) or not (the method did not converge or the input is wrong)
CAUSES = [
    # (cause, regular expression, retry helps, case-insensitive)
    ("LSF memory limit", r"TERM_MEMLIMIT", True, False),
    ("LSF time limit", r"TERM_RUNLIMIT|TERM_CPULIMIT|TERM_DEADLINE", True, False),
    ("killed (memory of the node or a signal)", r"\bKilled\b|Out of memory|oom-kill|TERM_OWNER|TERM_ADMIN|"
                                              r"Segmentation fault|Bus error", True, False),
    ("not enough memory (allocation)", r"MemoryError|Cannot allocate memory|std::bad_alloc|Unable to allocate|"
                                       r"_ArrayMemoryError|exceeds the memory", True, False),
    ("disk / quota", r"No space left on device|Disk quota exceeded|Errno 28|Errno 122", True, False),
    ("CPHF did not converge", r"CPHFNotConverged|CPHF not converged", False, False),
    ("CC Lambda equations did not converge", r"Lambda equations did not converge", False, False),
    ("coupled cluster did not converge", r"(CCSD|CC2|CC3|coupled[- ]cluster|amplitude)[^\n]{0,80}(did not converge|"
                                         r"not converged|diverg)", False, True),
    ("CASSCF / MCSCF did not converge", r"(CASSCF|MCSCF|mcscf|CASCI|macro)[^\n]{0,80}(did not converge|not converged|"
                                        r"diverg)", False, True),
    ("CI / Davidson did not converge", r"Davidson[^\n]{0,60}(did not converge|not converged)", False, True),
    ("SCF did not converge", r"SCF[^\n]{0,80}(did not converge|not converged|diverg)", False, True),
    ("file missing (an earlier step did not write it)", r"No such file or directory|FileNotFoundError", False, False),
    ("linear dependence / not positive definite", r"linear(ly)? dependen|LinAlgError|not positive definite|"
                                                  r"singular matrix", False, True),
    ("non-finite numbers (NaN/inf)", r"non-finite|\bNaN\b|overflow encountered", False, False),
    ("CATRINA error", r"^CATRINA failed: .*$|Traceback \(most recent call last\)", False, False),
]


def _strip_script(text):
    """The LSF output repeats the job script (# LSBATCH: User input ... -----): its comments are not errors."""
    return re.sub(r"# LSBATCH: User input.*?\n-{20,}\n", "\n", text, flags=re.S)


def classify(text, lsf=""):
    """(cause, retry helps, the line that shows it) of the output of a failed step (and of its LSF output)."""
    for src in (text, _strip_script(lsf)):
        for name, rx, retry, ci in CAUSES:
            m = re.search(rx, src, re.M | (re.I if ci else 0))
            if m:
                exc = re.findall(r"^(?:CATRINA failed: )?(\w+(?:Error|Exception|NotConverged)\b:.*)$", src, re.M)
                end = src.find("\n", m.end())
                line = src[src.rfind("\n", 0, m.start()) + 1:end if end > 0 else len(src)].strip()
                return name, retry, (exc[-1] if exc else line)[:300]
    last = [x for x in text.strip().splitlines() if x.strip()]
    return "unknown (see the log)", True, (last[-1] if last else "(the step wrote nothing)")[:300]


class Ctl:
    def __init__(self, root):
        self.root = os.path.abspath(root)
        self.st_dir = os.path.join(self.root, "state")
        self.cfg = json.load(open(os.path.join(self.st_dir, "config.json")))
        self.settings = CP.settings(self.root)
        self.cfg.setdefault("max_tries_step", self.settings["max_tries_step"])
        self.cfg["lib"] = HERE
        self.db_p = os.path.join(self.st_dir, "jobs.json")
        self.db = json.load(open(self.db_p)) if os.path.exists(self.db_p) else {"jobs": {}, "groups": {}, "points": {}}
        if (self.db.get("blender") or {}).get("ok") is False and (self.settings.get("render") or {}).get("engine") == "blender":
            self.settings["render"] = dict(self.settings["render"], engine="matplotlib")   # until an upgrade finds it
        self.bj = {}
        self.bj_ok = False

    # ------------------------------------------------------------------ utilities
    def say(self, s):
        with open(os.path.join(self.st_dir, "controller.log"), "a") as fh:
            fh.write("%s %s\n" % (time.strftime("%F %T"), s))

    def save(self):
        _dump(self.db, self.db_p)

    def jdir(self, jid):
        return os.path.join(self.root, jid)

    def add_job(self, jdir, kind, sysd, prio, **kw):
        jid = os.path.relpath(jdir, self.root)
        if jid in self.db["jobs"]:
            return
        rec = {"kind": kind, "system": sysd["name"], "state": "waiting", "lsf": None, "submits": 0, "preempts": 0,
               "refused": 0, "reasons": [], "prio": prio, "submitted": 0}
        rec.update(kw)
        self.db["jobs"][jid] = rec

    # ------------------------------------------------------------------ setup of the campaign
    def init(self):
        """The optimization jobs of every system (once)."""
        if self.db.get("initialized"):
            return
        for i, s in enumerate(SY.systems()):
            only = self.cfg.get("only") or ""
            if only and not re.search(only, s["name"]):
                continue
            d = CP.write_opt_job(self.root, self.cfg, s)
            self.add_job(d, "opt", s, [0, i], point="opt", basis="", level="optimization")
        self.db["initialized"] = time.strftime("%F %T")
        self.db["kb1"] = "new campaign"                 # made with the kinetic-balance-safe 4c basis from the start
        self.save()
        self.say("campaign created: %d reference optimizations" % len(self.db["jobs"]))

    def make_points(self, name, ref=None):
        sysd = CP.sysdict(name)
        si = [s["name"] for s in SY.systems()].index(name)
        if ref is None:
            ref = json.load(open(os.path.join(self.root, name, "%s-opt" % name, "optimization", "reference.json")))
        CP.make_points(self.root, name, ref)
        levs = CP.levels()
        n = 0
        for pi, d in enumerate(self.settings["stretches"]):
            lab = CP.point_label(d)
            grp = "%s/%s-%s" % (name, name, lab)
            self.db["groups"].setdefault(grp, {"state": "open"})
            for bi, bkey in enumerate(sorted(self.settings["bases"], key=lambda k: ["dz", "tz", "qz"].index(k)
                                             if k in ("dz", "tz", "qz") else 9)):
                for li, lev in enumerate(levs):
                    jd = CP.write_level_job(self.root, self.cfg, self.settings, sysd, lab, bkey, lev)
                    self.add_job(jd, "level", sysd, [1, si, pi, bi, li], point=lab, basis=bkey, level=lev[0],
                                 group=grp)
                    self.db["jobs"][os.path.relpath(jd, self.root)]["render_engine"] = (
                        self.settings.get("render") or {}).get("engine", "matplotlib")
                    n += 1
        self.db["points"][name] = {"made": time.strftime("%F %T"), "reference": ref}
        self.say("%s: reference %s (%s%s) -> %d jobs in %d points" % (
            name, ref["q"], ref["level"], ", basis %s" % ref["basis"] if ref.get("basis") else "", n,
            len(self.settings["stretches"])))
        self.save()

    # ------------------------------------------------------------------ LSF
    def bjobs(self):
        try:
            p = subprocess.run(["bjobs", "-a", "-w"], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                               universal_newlines=True, timeout=300)
        except Exception as exc:
            self.bj_ok = False
            self.say("bjobs did not answer: %s" % exc)
            return
        self.bj = {}
        for line in p.stdout.splitlines()[1:]:
            f = line.split()
            if len(f) >= 3 and f[0].isdigit():
                self.bj[f[0]] = f[2]
        self.bj_ok = p.returncode == 0 or re.search(r"no (unfinished )?job found", p.stderr, re.I) is not None

    def measured_mb(self, rec):
        """Peak memory (MB) that finished jobs of the same system, basis and level used (LSF Max Memory), or of
        the same level family (4c-*, 2c-*, scalar-*) when fewer than two of the exact level have finished."""
        idx = getattr(self, "_peaks", None)
        if idx is None:
            idx = {}
            for r in self.db["jobs"].values():
                if r.get("kind") != "level" or r.get("state") != "done" or not r.get("peak_mb"):
                    continue
                lev = r.get("level", "")
                idx.setdefault((r["system"], r.get("basis"), lev), []).append(r["peak_mb"])
                idx.setdefault((r["system"], r.get("basis"), lev.split("-")[0] + "-*"), []).append(r["peak_mb"])
            self._peaks = idx
        lev = rec.get("level", "")
        same = idx.get((rec["system"], rec.get("basis"), lev), [])
        family = idx.get((rec["system"], rec.get("basis"), lev.split("-")[0] + "-*"), [])
        use = same if len(same) >= 2 else family if len(family) >= 3 else []
        return max(use) if use else None

    def route(self, rec):
        """(target, mem_mb or None) of a level job. The ordinary jobs keep the configured limit (no reservation)
        and go to the large-memory hosts only after a memory kill. The large-memory jobs (bigmem_levels/bases)
        reserve, with auto_memory, what jobs of their kind used (1.5 x peak + 4 GB, doubled per memory kill), and
        leave the large-memory hosts when that fits an ordinary node."""
        st = self.settings
        t = CP.level_target(st, rec.get("basis"), rec.get("level", ""))
        boost = 2 ** int(rec.get("mem_boost", 0))
        big = bool((st.get("bigmem") or {}).get("queue"))
        if t != "bigmem":
            return ("bigmem", None) if boost > 1 and big else (t, None)
        if not st.get("auto_memory", True):
            return t, None
        peak = self.measured_mb(rec)
        if peak is None:
            return t, None
        cap = int(CP.target_cfg(self.cfg, st, t)["mem_mb"])
        mem = max(int(st.get("auto_memory_min_mb", 16000)), int(1.5 * peak + 4096)) * boost
        if mem >= cap:
            return t, None
        if mem <= 0.8 * float(self.cfg["mem_mb"]):
            return "points", mem                       # fits an ordinary node: any host of the queue
        return t, mem

    def pick_target(self, jid, rec):
        """Optimizations: opt_queue or the large-memory hosts, whichever has fewer of ours waiting. Points: the
        routing of route() (large-memory hosts for the high-level ones, measured memory once known). The job
        script is written again for the target chosen."""
        st = self.settings
        sysd = CP.sysdict(rec["system"])
        if rec["kind"] == "opt":
            if not (st.get("bigmem") or {}).get("queue"):
                return
            pend = {"opt": 0, "bigmem": 0}
            for r in self.db["jobs"].values():
                if r["state"] == "queued" and self.bj.get(r.get("lsf"), "PEND") == "PEND" and \
                        r.get("target", "opt" if r["kind"] == "opt" else "points") in pend:
                    pend[r.get("target", "opt")] += 1
            # opt_queue (q_16p_256g: two jobs at a time on Miztli) gets one waiting optimization at most; the rest
            # wait for the large-memory hosts of q_residual, which are many more
            t = "opt" if st.get("opt_queue") and pend["opt"] == 0 and not rec.get("rerouted") else "bigmem"
            CP.write_opt_job(self.root, self.cfg, sysd, target=t)
            rec["target"] = t
            return
        lev = [l for l in CP.levels() if l[0] == rec["level"]]
        if not lev or rec.get("basis") not in st["bases"]:
            return
        t, mem = self.route(rec)
        if t == rec.get("target", "points") and mem == rec.get("mem_mb") and not rec.get("regen"):
            return
        CP.write_level_job(self.root, self.cfg, st, sysd, rec["point"], rec["basis"], lev[0], target=t, mem_mb=mem)
        rec["render_engine"] = (st.get("render") or {}).get("engine", "matplotlib")
        rec["target"] = t
        if mem:
            rec["mem_mb"] = mem
        else:
            rec.pop("mem_mb", None)

    def submit(self, jid, rec):
        bad = build_mismatch(self.root)
        if bad:
            if not getattr(self, "_build_said", False):
                self.say("nothing sent: CATRINA-cluster is build %s, this campaign needs %s (update CATRINA-cluster, "
                         "then upgrade)" % (bad, open(os.path.join(self.root, "BUILD")).read().strip()))
                self._build_said = True
            return False
        d = self.jdir(jid)
        if rec.get("regen"):
            # marked by an upgrade: run.sh written now, with this version (an upgrade does not rewrite thousands
            # of folders at once on the login node)
            self.unarchive(rec)
            if rec.get("render_pass") or rec.get("regen_reset"):
                self.reset_failed_steps(jid, rec)
            self.regenerate(jid, rec)
            if rec.pop("render_pass", None) and CP.job_state(d, self.cfg["max_tries_step"])[0] == "done":
                rec["state"] = "done"                  # nothing left for the new build to add
                rec.pop("regen", None)
                return True
            rec.pop("regen", None)
            rec.pop("regen_reset", None)
        try:
            self.pick_target(jid, rec)
        except Exception as exc:                      # never block a submission on the routing
            self.say("%s: could not choose the queue (%s); sent as written" % (jid, exc))
        try:
            p = subprocess.run("bsub < run.sh", shell=True, cwd=d, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               universal_newlines=True, timeout=300)
            out = p.stdout
        except Exception as exc:
            out = str(exc)
        m = re.search(r"Job <(\d+)>", out)
        if not m:
            rec["refused"] += 1
            self.say("bsub did not accept %s (try %d of 3): %s" % (jid, rec["refused"], " ".join(out.split())[:300]))
            if rec["refused"] >= 3:
                rec["state"] = "failed"
                rec["reasons"].append("LSF refused the job 3 times: " + " ".join(out.split())[:300])
            return False
        rec.update(state="queued", lsf=m.group(1), submitted=int(time.time()))
        rec["submits"] += 1
        for f in ("status.json",):
            try:
                os.remove(os.path.join(d, f))
            except OSError:
                pass
        self.say("sent %s as LSF job %s (submission %d%s)" % (jid, rec["lsf"], rec["submits"],
                                                            ", large-memory hosts" if rec.get("target") == "bigmem" else ""))
        return True

    def term_reason(self, d, lsf):
        p = os.path.join(d, "job.%s.out" % lsf)
        if not os.path.exists(p):
            return ""
        try:
            txt = open(p, errors="replace").read()
        except OSError:
            return ""
        m = re.findall(r"TERM_[A-Z_]+", txt)
        if m:
            return m[-1]
        if "Exited with exit code" in txt:
            return "exit code " + re.findall(r"Exited with exit code (\d+)", txt)[-1]
        return ""

    def ended(self, jid, rec):
        d = self.jdir(jid)
        why = self.term_reason(d, rec["lsf"])
        running = os.path.join(d, ".running")
        u = lsf_usage(os.path.join(d, "job.%s.out" % rec["lsf"]))
        if u.get("max_mb"):
            rec["peak_mb"] = max(int(rec.get("peak_mb") or 0), int(u["max_mb"]))
        if u.get("run_s"):
            rec["run_s"] = int(rec.get("run_s") or 0) + int(u["run_s"])
        if u.get("host"):
            rec["host"] = u["host"]
        if why == "TERM_MEMLIMIT":
            rec["mem_boost"] = int(rec.get("mem_boost", 0)) + 1
            self.say("%s: killed by LSF for memory (used %s MB): sent again with %dx the memory" %
                     (jid, u.get("max_mb", "?"), 2 ** rec["mem_boost"]))
        if why == "TERM_PREEMPT" or (why == "TERM_MEMLIMIT" and rec["mem_boost"] <= 3):
            rec["preempts"] += 1 if why == "TERM_PREEMPT" else 0
            if os.path.exists(running):            # the step that was preempted does not lose an attempt
                n = open(running).read().strip()
                tp = os.path.join(d, ".tries_" + n)
                if os.path.exists(tp):
                    t = int(open(tp).read().strip() or 1)
                    open(tp, "w").write("%d\n" % max(0, t - 1))
            if why == "TERM_PREEMPT":
                rec["submits"] -= 1
        if os.path.exists(running):
            n = open(running).read().strip()
            if why and why not in ("TERM_PREEMPT", "TERM_MEMLIMIT"):
                rec["reasons"].append("%s: step %s killed by LSF (%s)" % (time.strftime("%F %T"), n, why))
            os.remove(running)
        state, steps = CP.job_state(d, self.cfg["max_tries_step"])
        if rec.get("upgrade_pending") and state == "done" and self.needs_render(rec):
            self.regenerate(jid, rec)                  # finished with the old build: its Blender steps now
            state, steps = CP.job_state(d, self.cfg["max_tries_step"])
        if rec.get("upgrade_pending") and state != "done":
            # it ran with the build that was installed before the upgrade: what failed gets one new chance
            self.reset_failed_steps(jid, rec)
            self.regenerate(jid, rec)
            rec["reasons"].append("%s: left LSF after the upgrade to build %s: failed or interrupted steps sent again "
                                  "with the new build" % (time.strftime("%F %T"), rec["upgrade_pending"]))
            rec.pop("upgrade_pending", None)
            state, steps = CP.job_state(d, self.cfg["max_tries_step"])
        rec.pop("upgrade_pending", None) if state == "done" else None
        rec["steps"] = steps
        if state in ("done", "failed"):
            # results/ follows every job as it ends (not only when its whole point is compressed): the numbers,
            # the .sum files and the CATRINA outputs (.log/.err) of every step can be looked at at once
            try:
                CP.harvest(self.root, d)
            except Exception as exc:
                self.say("%s: could not copy its results (%s)" % (jid, exc))
        if state == "done":
            rec["state"] = "done"
            self.say("finished %s: done" % jid)
        elif state == "failed":
            rec["state"] = "failed"
            bad = [k for k, v in steps.items() if v == "failed"]
            rec["reasons"].append("%s: steps that failed twice: %s%s" % (time.strftime("%F %T"), ",".join(bad),
                                                                         " (%s)" % why if why else ""))
            self.say("finished %s: FAILED steps %s (logs kept: <step>.log/.err)" % (jid, ",".join(bad)))
        elif rec["submits"] >= int(self.settings["max_submits"]):
            rec["state"] = "failed"
            rec["reasons"].append("%s: gave up after %d submissions (%s)" % (time.strftime("%F %T"), rec["submits"],
                                                                             why or "no reason in the LSF output"))
            self.say("finished %s: FAILED, %d submissions" % (jid, rec["submits"]))
        else:
            rec["state"] = "waiting"
            self.say("%s left LSF unfinished (%s): sent again, it goes on from its last finished step" %
                     (jid, why or "no reason in the LSF output"))

    # ------------------------------------------------------------------ the probe job
    def probe(self):
        ok = os.path.join(self.st_dir, "probe.ok")
        if os.path.exists(ok):
            return True
        pj = os.path.join(self.st_dir, "probe.jid")
        res = os.path.join(self.st_dir, "probe.result")
        if not os.path.exists(pj):
            ch, py = self.cfg["catrina_home"], self.cfg["py"]
            txt = """#!/bin/bash
#BSUB -J cd_probe
#BSUB -q {q}
#BSUB -n {n}
#BSUB -R "span[ptile={n}]"
#BSUB -M {m}
#BSUB -W 15
#BSUB -o {st}/probe.%J.out
#BSUB -e {st}/probe.%J.err
P=""
for f in "{ch}/catrina-env.sh" "{lib}/campaign.py" "{py}"; do [ -r "$f" ] || P="$P cannot-read:$f"; done
touch "{root}/.probe_write" 2>/dev/null || P="$P cannot-write:{root}"
. "{ch}/catrina-env.sh" 2>/dev/null && catrina-scf --help > /dev/null 2>&1 || P="$P catrina-scf-does-not-start"
catrina-field --help > /dev/null 2>&1 || P="$P catrina-field-does-not-start"
"{py}" -c 1 2>/dev/null || P="$P python-does-not-run:{py}"
echo "host=$(hostname) problems=${{P:-none}}" > "{res}"
""".format(q=self.cfg["queue"], n=self.cfg["cores"], m=self.cfg["mem_limit"], st=self.st_dir, ch=ch, py=py,
           lib=HERE, root=self.root, res=res)
            open(os.path.join(self.st_dir, "probe.sh"), "w").write(txt)
            p = subprocess.run("bsub < probe.sh", shell=True, cwd=self.st_dir, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, universal_newlines=True)
            m = re.search(r"Job <(\d+)>", p.stdout)
            if not m:
                self.say("bsub did not accept the probe job: %s" % " ".join(p.stdout.split())[:300])
                return False
            open(pj, "w").write(m.group(1))
            open(pj + ".t", "w").write(str(int(time.time())))
            self.say("sent the probe job %s: a compute node checks CATRINA and this folder before the campaign goes"
                     % m.group(1))
            return False
        j = open(pj).read().strip()
        if self.bj.get(j) in ACTIVE:
            return False
        if j not in self.bj and time.time() - int(open(pj + ".t").read()) < 120:
            return False
        if os.path.exists(res) and "problems=none" in open(res).read():
            open(ok, "w").write(open(res).read())
            self.say("probe OK: %s" % open(res).read().strip())
            return True
        msg = ("The probe job %s found: %s. The compute nodes must see CATRINA-cluster and this folder (on Miztli "
               "under /tmpu, not /baul1)." % (j, open(res).read().strip() if os.path.exists(res) else
                                               "no result (the job could not write here or died at once)"))
        self.stop(msg)

    def stop(self, msg):
        self.say("STOPPED: " + msg)
        open(os.path.join(self.root, "PROBLEM.txt"), "w").write("Campaign stopped %s\n\n%s\n" % (time.strftime("%F %T"), msg))
        open(os.path.join(self.st_dir, "STOPPED"), "w").write(msg + "\n")
        self.report()
        sys.exit(0)

    # ------------------------------------------------------------------ compression
    def archive_ready(self, budget=1):
        done_groups = 0
        for grp, g in sorted(self.db["groups"].items()):
            if g["state"] != "open":
                continue
            js = [(j, r) for j, r in self.db["jobs"].items() if r.get("group") == grp]
            if grp.endswith("-opt"):
                js += [(j, r) for j, r in self.db["jobs"].items() if r["kind"] == "opt" and
                       r["system"] == grp.split("/")[0]]
            if not js or any(r["state"] not in ("done", "failed") for _, r in js):
                continue
            if done_groups >= budget:
                break
            src = os.path.join(self.root, grp)
            if not os.path.isdir(src):
                g["state"] = "archived"
                continue
            for j, _ in js:
                if os.path.isdir(self.jdir(j)):
                    CP.harvest(self.root, self.jdir(j))
            dst = os.path.join(self.root, "archive", grp + ".tar.xz")
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            env = dict(os.environ, XZ_OPT="-9e -T2")
            t0 = time.time()
            rc = subprocess.call(["nice", "-n", "19", "tar", "--exclude=catrina_scratch_*", "-cJf", dst + ".part", "-C", os.path.dirname(src),
                                  os.path.basename(src)], env=env)
            if rc == 0:
                rc = subprocess.call(["tar", "-tJf", dst + ".part"], stdout=subprocess.DEVNULL)
            if rc != 0:
                self.say("could not compress %s (tar rc %s): the folder is kept, next cycle again" % (grp, rc))
                try:
                    os.remove(dst + ".part")
                except OSError:
                    pass
                continue
            os.replace(dst + ".part", dst)
            size = sum(os.path.getsize(os.path.join(dp, f)) for dp, _, fn in os.walk(src) for f in fn)
            shutil.rmtree(src)
            g.update(state="archived", archive=os.path.relpath(dst, self.root), bytes_in=size,
                     bytes_out=os.path.getsize(dst), when=time.strftime("%F %T"))
            for j, r in js:
                r["archived"] = g["archive"]
            n_bad = sum(1 for _, r in js if r["state"] == "failed")
            self.say("compressed %s: %d jobs (%d failed, kept), %.1f MB -> %.1f MB in %.0f s" % (
                grp, len(js), n_bad, size / 2 ** 20, g["bytes_out"] / 2 ** 20, time.time() - t0))
            done_groups += 1
            self.save()

    # ------------------------------------------------------------------ inventory and report
    def report(self):
        rows = []
        for j, r in sorted(self.db["jobs"].items(), key=lambda kv: kv[1]["prio"]):
            steps = r.get("steps") or {}
            rows.append([j, r["system"], r.get("point", ""), r.get("basis", ""), r.get("level", ""),
                         r["state"] + (" (archived)" if r.get("archived") else ""), r.get("lsf") or "",
                         r["submits"], r["preempts"], sum(1 for v in steps.values() if v == "done"),
                         ",".join(k for k, v in steps.items() if v == "failed"),
                         (r["reasons"][-1] if r["reasons"] else "")[:200], r.get("archived", "")])
        with open(os.path.join(self.root, "INVENTORY.csv"), "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["job", "system", "point", "basis", "level", "state", "lsf_job", "submissions", "preemptions",
                        "steps_done", "steps_failed", "last_reason", "archive"])
            w.writerows(rows)
        cnt = {}
        for r in self.db["jobs"].values():
            cnt[r["state"]] = cnt.get(r["state"], 0) + 1
        if not self.bj:
            self.bjobs()
        run_c = pend_n = run_n = 0
        for r in self.db["jobs"].values():
            if r["state"] == "queued":
                stt = self.bj.get(r.get("lsf"))
                cores = int(self.settings.get("opt_cores") or self.cfg["cores"]) if r.get("target") == "opt" else \
                    int(self.cfg["cores"])
                if stt == "RUN":
                    run_n += 1
                    run_c += cores
                elif stt == "PEND":
                    pend_n += 1
        lines = ["CATRINA bond formation/breaking campaign - %s" % time.strftime("%F %T"),
                 "folder %s, queue %s, %s cores and %s MB per job, at most %s jobs at a time" % (
                     self.root, self.cfg["queue"], self.cfg["cores"], self.cfg["mem_mb"], self.cfg["max_active"]), "",
                 "jobs: %d known  " % len(self.db["jobs"]) + "  ".join("%s %d" % kv for kv in sorted(cnt.items())),
                 "in LSF now: %d running (%d cores), %d pending; limit %s point jobs (%d cores; "
                 "./catrina-dimers.sh cores N changes it)" % (run_n, run_c, pend_n, self.cfg["max_active"],
                                                              int(self.cfg["max_active"]) * int(self.cfg["cores"])),
                 "points compressed: %d of %d" % (sum(1 for g in self.db["groups"].values() if g["state"] == "archived"),
                                                   len(self.db["groups"])), "",
                 "%-8s %-28s %-14s %s" % ("system", "reference", "jobs done/all", "failed")]
        for s in SY.systems():
            js = [r for r in self.db["jobs"].values() if r["system"] == s["name"]]
            if not js:
                continue
            ref = (self.db["points"].get(s["name"]) or {}).get("reference")
            if ref:
                k = "R" if "R" in ref["q"] else "rCC"
                if ref.get("provisional") and str(ref.get("note", "")).startswith("the optimization failed"):
                    tag = "(start value: its optimization FAILED; see failures)"
                elif ref.get("provisional"):
                    opt = [r for r in js if r["kind"] == "opt"]
                    tag = "(provisional; opt %s)" % (opt[0]["state"] if opt else "?")
                elif ref.get("fallback"):
                    tag = "(NOT OPTIMIZED: literature start value, every 4c CCSD(T) level failed)"
                else:
                    tag = "(%s)" % (ref.get("basis") or "")
                rtxt = "%s=%.4f A %s" % (k, ref["q"][k], tag)
            else:
                opt = [r for r in js if r["kind"] == "opt"]
                rtxt = "optimizing (%s)" % (opt[0]["state"] if opt else "?")
            lines.append("%-8s %-28s %5d/%-8d %d" % (s["name"], rtxt, sum(1 for r in js if r["state"] == "done"),
                                                    len(js), sum(1 for r in js if r["state"] == "failed")))
        bad = [(j, r) for j, r in self.db["jobs"].items() if r["state"] == "failed"]
        if bad:
            lines += ["", "failed jobs (logs in the folder or in its archive; ./catrina-dimers.sh retry sends them again):"]
            lines += ["  %s: %s" % (j, (r["reasons"][-1] if r["reasons"] else "")[:160]) for j, r in bad[:200]]
        lines += ["", "INVENTORY.csv: every job; results/: small result files (JSON, .sum, logs); archive/: one .tar.xz "
                      "per point (all files, wave functions included)"]
        open(os.path.join(self.root, "REPORT.txt"), "w").write("\n".join(lines) + "\n")

    # ------------------------------------------------------------------ one cycle
    def cycle(self):
        self.init()
        self._peaks = None                            # the memory measured so far, indexed once per cycle
        try:                                          # `catrina-dimers.sh cores N` changes it while running
            self.cfg["max_active"] = json.load(open(os.path.join(self.st_dir, "config.json")))["max_active"]
        except (OSError, ValueError, KeyError):
            pass
        self.bjobs()
        now = time.time()
        active = 0
        pend = {}
        for jid, rec in self.db["jobs"].items():
            if rec["state"] != "queued":
                continue
            s = self.bj.get(rec["lsf"])
            if s in ("DONE", "EXIT"):
                self.ended(jid, rec)
            elif s is None:
                own = os.path.join(self.jdir(jid), "status.json")
                mine = os.path.exists(own) and json.load(open(own)).get("jobid") == rec["lsf"]
                if mine or (self.bj_ok and now - rec["submitted"] > 900):
                    self.ended(jid, rec)
                else:
                    active += 0 if rec["kind"] == "opt" else 1
            else:
                active += 0 if rec["kind"] == "opt" else 1
                if s == "PEND" and rec["kind"] != "opt":
                    pend[rec.get("target", "points")] = pend.get(rec.get("target", "points"), 0) + 1
                hours = float(self.settings.get("reroute_pending_opt_hours", 6) or 0)
                if s == "PEND" and rec["kind"] == "opt" and hours > 0 and now - rec["submitted"] > hours * 3600 \
                        and rec.get("target", "opt") == "opt" and not rec.get("rerouted") \
                        and (self.settings.get("bigmem") or {}).get("queue"):
                    subprocess.run(["bkill", str(rec["lsf"])], stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
                    rec.update(state="waiting", rerouted=True)
                    rec["submits"] = max(0, rec.get("submits", 1) - 1)
                    rec["reasons"].append("%s: pending %.0f h in %s: taken back and sent to the large-memory hosts"
                                          % (time.strftime("%F %T"), (now - rec["submitted"]) / 3600,
                                             self.settings.get("opt_queue")))
                    self.say("%s (job %s) pending %.0f h: sent again to the large-memory hosts" %
                             (jid, rec["lsf"], (now - rec["submitted"]) / 3600))
                    continue
                if s == "PEND" and now - rec["submitted"] > 6 * 3600 and not rec.get("pendwarn"):
                    rec["pendwarn"] = True
                    self.say("WARNING %s (job %s) pending for more than 6 h" % (jid, rec["lsf"]))
        self.save()
        for jid, rec in list(self.db["jobs"].items()):
            if rec["kind"] == "opt" and rec["state"] == "done" and rec["system"] in self.db["points"]:
                # a reference that the points have not seen yet (provisional points, or points made before an
                # optimization that was sent again): keep them if it moved <= tolerance, else make them again
                rp = os.path.join(self.root, rec["system"], "%s-opt" % rec["system"], "optimization", "reference.json")
                if os.path.exists(rp) and \
                        self.db["points"][rec["system"]]["reference"].get("seen_mtime") != os.path.getmtime(rp):
                    self.settle_provisional(rec["system"])
            if rec["kind"] == "opt" and rec["state"] in ("waiting", "queued") and \
                    rec["system"] not in self.db["points"] and self.settings.get("provisional_points", True):
                ref = CP.provisional_reference(self.root, rec["system"])
                self.say("%s: optimization still running: points made now from the %s" % (rec["system"], ref["level"]))
                self.make_points(rec["system"], ref)
            if rec["kind"] == "opt" and rec["state"] == "done" and rec["system"] not in self.db["points"]:
                self.make_points(rec["system"])
            if rec["kind"] == "opt" and rec["state"] == "failed" and rec["system"] not in self.db["points"]:
                # the optimization job itself broke down: the starting geometry is the reference, with a note
                d = self.jdir(jid)
                sysd = CP.sysdict(rec["system"])
                json.dump({"system": sysd["name"], "q": sysd["q0"], "level": "none: the optimization job failed",
                           "basis": None, "energy": None, "fallback": True,
                           "note": "reference geometry = starting value from %s" % sysd["source"]},
                          open(os.path.join(d, "reference.json"), "w"), indent=1)
                self.make_points(rec["system"])
        self.archive_ready()
        try:
            self.blender_compute_probe()
        except Exception as exc:                      # never block the campaign on the renderer
            self.say("Blender probe: %s" % exc)
        if self.probe():
            todo = sorted((r["prio"], j) for j, r in self.db["jobs"].items() if r["state"] == "waiting")
            cap = int(self.settings.get("max_pending_per_target", 16) or 10 ** 6)
            full = set()
            for n_done, (_, jid) in enumerate(todo):
                rec = self.db["jobs"][jid]
                opt = rec["kind"] == "opt"
                if active >= int(self.cfg["max_active"]) and not opt:
                    continue                          # optimizations go to their own queue and do not count
                if not opt:
                    t = self.route(rec)[0]
                    if t in full:
                        continue                      # that target has enough of ours waiting: the next kind
                    if pend.get(t, 0) >= cap:
                        full.add(t)
                        continue
                if self.submit(jid, rec):
                    if not opt and rec["state"] == "queued":
                        active += 1
                        t = rec.get("target", "points")
                        pend[t] = pend.get(t, 0) + 1   # it starts as PEND
                    if n_done % 50 == 49:
                        self.save()
                elif rec["state"] == "waiting":
                    break
        self.save()
        self.report()
        allj = self.db["jobs"].values()
        opts_left = any(r["kind"] == "opt" and r["system"] not in self.db["points"] for r in allj)
        if allj and not opts_left and all(r["state"] in ("done", "failed") for r in allj) and \
                all(g["state"] == "archived" for g in self.db["groups"].values()):
            self.say("every job finished and every point compressed: see REPORT.txt, INVENTORY.csv, archive/")
            open(os.path.join(self.st_dir, "FINISHED"), "w").write(time.strftime("%F %T\n"))
            return False
        return True

    def _failed_texts(self, jid, rec, lines=400):
        """{file name: last lines} of the failed steps of one job (.log, .err), its LSF output and job.json,
        from the job folder or, when its point is compressed, from the archive."""
        import tarfile
        d = self.jdir(jid)
        files = {}
        want = lambda n: n.endswith((".log", ".err"))                  # noqa: E731
        if os.path.isdir(d):
            bad = [f[len(".fail_"):] for f in os.listdir(d) if f.startswith(".fail_")]
            bad += [k for k, v in (rec.get("steps") or {}).items() if v == "failed" and k not in bad]
            for n in bad:
                for ext in (".err", ".log"):
                    p = os.path.join(d, n + ext)
                    if os.path.exists(p):
                        files[n + ext] = open(p, errors="replace").read().splitlines()[-lines:]
            outs = sorted((f for f in os.listdir(d) if f.startswith("job.") and f.endswith(".out")),
                          key=lambda f: os.path.getmtime(os.path.join(d, f)))
            if outs:
                files[outs[-1]] = open(os.path.join(d, outs[-1]), errors="replace").read().splitlines()[-80:]
            for f in ("job.json", ".running"):
                if os.path.exists(os.path.join(d, f)):
                    files[f] = open(os.path.join(d, f), errors="replace").read().splitlines()[:60]
        elif rec.get("archived") and os.path.exists(os.path.join(self.root, rec["archived"])):
            try:
                with tarfile.open(os.path.join(self.root, rec["archived"])) as tf:
                    pre = os.path.relpath(d, os.path.dirname(os.path.join(self.root, rec["group"])))
                    names = tf.getnames()
                    bad = [os.path.basename(x)[len(".fail_"):] for x in names if x.startswith(pre + "/.fail_")]
                    for n in bad:
                        for ext in (".err", ".log"):
                            m = pre + "/" + n + ext
                            if m in names:
                                files[n + ext] = tf.extractfile(m).read().decode(errors="replace").splitlines()[-lines:]
            except Exception as exc:
                files["(archive)"] = ["not readable: %s" % exc]
        return files

    def failures(self, out=None, lines=400, pack=True):
        """FAILURES_SUMMARY.txt (the failures grouped by cause, with what to do), FAILURES.txt (every failed job:
        its history, LSF end, memory and run time, and the last lines of each failed step) and
        failures-<date>.tar.gz with both and the logs, small enough to download and look at elsewhere."""
        import tarfile
        stamp = time.strftime("%Y%m%d-%H%M")
        out = out or os.path.join(self.root, "FAILURES.txt")
        L = ["failed jobs of the campaign, %s" % time.strftime("%F %T"), ""]
        groups = {}
        work = os.path.join(self.st_dir, "failures-" + stamp)
        os.makedirs(work, exist_ok=True)
        n = 0
        # optimizations that ended with every level failed (the job is 'done', its reference is the start value)
        for jid, rec in sorted(self.db["jobs"].items()):
            if rec["kind"] != "opt" or rec["state"] != "done":
                continue
            d = self.jdir(jid)
            try:
                ref = json.load(open(os.path.join(d, "reference.json")))
            except (OSError, ValueError):
                continue
            if not ref.get("fallback"):
                continue
            n += 1
            files = {}
            for f in ("optimization.log", "levels.json"):
                if os.path.exists(os.path.join(d, f)):
                    files[f] = open(os.path.join(d, f), errors="replace").read().splitlines()[-200:]
            pts = os.path.join(d, "points")
            if os.path.isdir(pts):
                recent = sorted((os.path.join(pts, x) for x in os.listdir(pts)), key=os.path.getmtime)[-3:]
                for e in recent:
                    for f in ("run.err", "run.log"):
                        if os.path.exists(os.path.join(e, f)):
                            files["points_%s_%s" % (os.path.basename(e), f)] = \
                                open(os.path.join(e, f), errors="replace").read().splitlines()[-150:]
            whys = ["%s: %s" % (k, v.get("why", "")) for k, v in (ref.get("levels") or {}).items()]
            text = "\n".join(whys) + "\n" + "\n".join("\n".join(v) for k, v in files.items() if k.startswith("points_"))
            cause, retry, line = classify(text)
            L += ["=" * 110, jid, "  the optimization failed at every level: the points use the starting geometry "
                                  "(%s)" % ref.get("note", "")] + ["  level " + w for w in whys]
            L.append("  cause: %s; says: %s" % (cause, line))
            for name, txt in sorted(files.items()):
                L += ["  --- %s (last %d lines)" % (name, len(txt))] + ["    " + x for x in txt[-60:]]
            L.append("")
            g = groups.setdefault(("optimization", cause), {"jobs": [], "retry": retry, "example": line})
            g["jobs"].append(jid)
            jd = os.path.join(work, jid.replace("/", "__"))
            os.makedirs(jd, exist_ok=True)
            for name, txt in files.items():
                with open(os.path.join(jd, name), "w") as fh:
                    fh.write("\n".join(txt) + "\n")
        for jid, rec in sorted(self.db["jobs"].items()):
            if rec["state"] != "failed":
                continue
            n += 1
            files = self._failed_texts(jid, rec, lines)
            steps_failed = [k for k, v in (rec.get("steps") or {}).items() if v == "failed"] or ["?"]
            per_step = {}
            for st_name in steps_failed:
                txt = "\n".join(files.get(st_name + ".err", []) + files.get(st_name + ".log", []))
                lsf = "\n".join(v for k, v in ((k, "\n".join(v)) for k, v in files.items()) if k.startswith("job."))
                per_step[st_name] = classify(txt, lsf)
            u = {"peak_mb": rec.get("peak_mb"), "run_h": round((rec.get("run_s") or 0) / 3600.0, 2),
                 "host": rec.get("host")}
            L += ["=" * 110, jid,
                  "  system %s, point %s, basis %s, level %s, LSF job %s, submissions %s, host %s, peak %s MB, run %s h"
                  % (rec["system"], rec.get("point"), rec.get("basis"), rec.get("level"), rec.get("lsf"),
                     rec.get("submits"), u["host"], u["peak_mb"], u["run_h"])]
            L += ["  history:"] + ["    " + x for x in rec.get("reasons", [])[-8:]]
            for st_name, (cause, retry, line) in per_step.items():
                L.append("  step %-10s cause: %s%s" % (st_name, cause, "" if retry else "  (sending it again unchanged "
                                                                                       "will fail the same way)"))
                L.append("             says : %s" % line)
                key = (st_name, cause)
                g = groups.setdefault(key, {"jobs": [], "retry": retry, "example": line})
                g["jobs"].append(jid)
            for name, txt in sorted(files.items()):
                L += ["  --- %s (last %d lines)" % (name, len(txt))] + ["    " + x for x in txt[-60:]]
            L.append("")
            jd = os.path.join(work, jid.replace("/", "__"))
            os.makedirs(jd, exist_ok=True)
            for name, txt in files.items():
                with open(os.path.join(jd, name.replace("/", "_").lstrip(".") or "file"), "w") as fh:
                    fh.write("\n".join(txt) + "\n")
        S = ["FAILURES BY CAUSE - %s - %d failed jobs" % (time.strftime("%F %T"), n), "",
             "%-11s %-45s %5s  %-6s %s" % ("step", "cause", "jobs", "retry?", "systems / points / levels")]
        for (st_name, cause), g in sorted(groups.items(), key=lambda kv: -len(kv[1]["jobs"])):
            recs = [self.db["jobs"][j] for j in g["jobs"]]
            sy = sorted({r["system"] for r in recs})
            pt = sorted({str(r.get("point")) for r in recs})
            lv = sorted({"%s %s" % (r.get("basis"), r.get("level")) for r in recs})
            S.append("%-11s %-45s %5d  %-6s %s | %s | %s" % (st_name, cause[:45], len(g["jobs"]),
                                                            "yes" if g["retry"] else "NO", ",".join(sy),
                                                            ",".join(pt), ",".join(lv)))
            S.append("%-11s   e.g. %s: %s" % ("", g["jobs"][0], g["example"][:160]))
        S += ["", "retry? yes: infrastructure (memory, time, a killed node): ./catrina-dimers.sh retry sends them",
              "again (memory doubled after a memory kill). NO: the method did not converge or an input is missing:",
              "the same input fails again; send these logs (failures-%s.tar.gz) to have them looked at." % stamp,
              "Only some: ./catrina-dimers.sh retry 'REGEX' (matched against the job name, e.g. 'C2-0.4/dz')."]
        open(os.path.join(self.root, "FAILURES_SUMMARY.txt"), "w").write("\n".join(S) + "\n")
        open(out, "w").write("\n".join(L) + "\n")
        shutil.copy(out, os.path.join(work, "FAILURES.txt"))
        shutil.copy(os.path.join(self.root, "FAILURES_SUMMARY.txt"), os.path.join(work, "FAILURES_SUMMARY.txt"))
        for f in ("REPORT.txt", "INVENTORY.csv", "USAGE.txt", "PRODUCTS.txt"):
            if os.path.exists(os.path.join(self.root, f)):
                shutil.copy(os.path.join(self.root, f), os.path.join(work, f))
        tail = os.path.join(self.st_dir, "controller.log")
        if os.path.exists(tail):
            open(os.path.join(work, "controller.log.tail"), "w").write(
                "\n".join(open(tail, errors="replace").read().splitlines()[-3000:]) + "\n")
        tgz = os.path.join(self.root, "failures-%s.tar.gz" % stamp)
        if pack:
            with tarfile.open(tgz, "w:gz") as tf:
                tf.add(work, arcname="failures-" + stamp)
        shutil.rmtree(work, ignore_errors=True)
        print("\n".join(S))
        print("\n%s, %s%s written" % (os.path.join(self.root, "FAILURES_SUMMARY.txt"), out,
                                      ", " + tgz if pack else ""))
        return tgz

    def usage(self):
        """USAGE.txt: memory and time that the jobs used (LSF Max Memory and Run time of every job.<id>.out),
        by system, basis and level, with what auto_memory would ask for next."""
        n = 0
        for jid, rec in self.db["jobs"].items():
            d = self.jdir(jid)
            if not os.path.isdir(d):
                continue
            peaks, run = [], 0.0
            for f in os.listdir(d):
                if f.startswith("job.") and f.endswith(".out"):
                    u = lsf_usage(os.path.join(d, f))
                    if u.get("max_mb"):
                        peaks.append(u["max_mb"])
                    run += u.get("run_s", 0.0)
                    if u.get("host"):
                        rec["host"] = u["host"]
            if peaks:
                rec["peak_mb"] = int(max(peaks))
                rec["run_s"] = int(run)
                n += 1
        self.save()
        self._peaks = None
        rows = {}
        for jid, rec in self.db["jobs"].items():
            if rec.get("peak_mb"):
                k = (rec["system"], rec.get("basis", ""), rec.get("level", "optimization"))
                rows.setdefault(k, []).append((rec["peak_mb"], rec.get("run_s", 0), rec["state"]))
        L = ["memory and time used, %s (%d jobs with an LSF record)" % (time.strftime("%F %T"), n), "",
             "%-7s %-4s %-20s %4s %10s %10s %9s %9s %s" % ("system", "bas", "level", "n", "max MB", "median MB",
                                                         "max h", "mean h", "next request")]
        for k in sorted(rows):
            v = rows[k]
            mm = sorted(x[0] for x in v)
            hh = [x[1] / 3600.0 for x in v]
            nxt = ""
            if k[2] != "optimization":
                t, mem = self.route({"system": k[0], "basis": k[1], "level": k[2], "kind": "level"})
                nxt = "%s, %s" % (t, ("%d MB" % mem) if mem else "configured memory")
            L.append("%-7s %-4s %-20s %4d %10d %10d %9.1f %9.1f %s" % (k[0], k[1], k[2], len(v), mm[-1],
                                                                     mm[len(mm) // 2], max(hh), sum(hh) / len(hh), nxt))
        open(os.path.join(self.root, "USAGE.txt"), "w").write("\n".join(L) + "\n")
        print("\n".join(L[:80]))
        print("\nUSAGE.txt written")

    def products(self):
        """PRODUCTS.txt: what the finished level jobs wrote: plane images, Blender (or matplotlib) 3D images,
        orbital images, current films, wave-function files; and which finished jobs lack them."""
        kinds = ("planes", "blender3d", "mpl3d", "orbitals", "film", "wfx", "blender_log", "no_blender_msg")
        tot = dict.fromkeys(kinds, 0)
        per = {}
        lacking = []
        archived = 0
        for jid, rec in sorted(self.db["jobs"].items()):
            if rec["kind"] != "level" or rec["state"] != "done":
                continue
            d = self.jdir(jid)
            if not os.path.isdir(d):
                archived += 1
                continue
            c = dict.fromkeys(kinds, 0)
            for dp, _dn, fn in os.walk(d):
                for f in fn:
                    if f.endswith("_blender.png"):
                        c["blender3d"] += 1
                    elif f.endswith("_3d.png"):
                        c["mpl3d"] += 1
                    elif f.endswith("_plane.png"):
                        c["orbitals"] += 1
                    elif f.endswith(".png") and os.path.basename(dp) == "fields" and "_xz" in f:
                        c["planes"] += 1
                    elif f.endswith("_current_film.mp4"):
                        c["film"] += 1
                    elif f.endswith((".wfx", ".wfx.gz")):
                        c["wfx"] += 1
                    elif f == "blender_render.log":
                        c["blender_log"] += 1
                    elif f.endswith(".log") and dp == d:
                        try:
                            t = open(os.path.join(dp, f), errors="replace").read()
                        except OSError:
                            t = ""
                        if re.search(r"Blender (was )?not found|falls? back to matplotlib|Blender NOT available", t):
                            c["no_blender_msg"] += 1
            for k in kinds:
                tot[k] += c[k]
            p = per.setdefault(rec["system"], dict.fromkeys(kinds + ("jobs",), 0))
            p["jobs"] += 1
            for k in kinds:
                p[k] += 1 if c[k] else 0
            want_film = False
            try:
                want_film = bool(json.load(open(os.path.join(d, "job.json"))).get("film")) and \
                    rec.get("level") in ("scalar-nr", "scalar-sfx2c1e", "scalar-dkh2", "scalar-dkh4")
            except (OSError, ValueError):
                pass
            miss = [k for k, ok in (("planes", c["planes"]), ("3D", c["blender3d"] + c["mpl3d"]),
                                    ("Blender 3D", c["blender3d"] or rec.get("render_engine") != "blender"),
                                    ("film", c["film"] or not want_film)) if not ok]
            if miss:
                lacking.append("  %-45s lacks: %s%s" % (jid, ", ".join(miss),
                                                        " (the job log says Blender was not found)"
                                                        if c["no_blender_msg"] else ""))
        L = ["products of the finished level jobs, %s (%d more are compressed in archive/)" %
             (time.strftime("%F %T"), archived), "",
             "%-7s %5s %7s %9s %7s %8s %5s %5s" % ("system", "jobs", "planes", "Blender3D", "mpl3D", "orbitals",
                                                   "film", "wfx")]
        for sname, p in per.items():
            L.append("%-7s %5d %7d %9d %7d %8d %5d %5d" % (sname, p["jobs"], p["planes"], p["blender3d"], p["mpl3d"],
                                                          p["orbitals"], p["film"], p["wfx"]))
        L += ["", "(columns: number of finished jobs that have at least one file of that kind)",
              "files: %d plane images, %d Blender 3D images, %d matplotlib 3D images, %d orbital images, %d films, "
              "%d .wfx" % (tot["planes"], tot["blender3d"], tot["mpl3d"], tot["orbitals"], tot["film"], tot["wfx"]),
              "Blender: %s" % json.dumps(self.db.get("blender") or {})[:400], ""]
        L += ["finished jobs that lack something (%d):" % len(lacking)] + lacking[:400]
        open(os.path.join(self.root, "PRODUCTS.txt"), "w").write("\n".join(L) + "\n")
        print("\n".join(L[:60]))
        print("\nPRODUCTS.txt written")

    def geometry(self):
        """GEOMETRY.txt: the bond length in every point's geometry.xyz against reference + stretch, and the rigid
        C-H fragments of the hydrocarbons (each H stays at r_CH from its carbon)."""
        L = ["geometry of every point, %s" % time.strftime("%F %T"), "",
             "%-8s %-6s %10s %10s %10s %10s  %s" % ("system", "point", "R ref", "stretch", "R file", "expected",
                                                    "check")]
        bad = 0
        for name, pinfo in sorted(self.db.get("points", {}).items()):
            ref = pinfo.get("reference") or {}
            for d in self.settings["stretches"]:
                lab = CP.point_label(d)
                gp = os.path.join(self.root, name, "%s-%s" % (name, lab), "geometry.xyz")
                if not os.path.exists(gp):
                    L.append("%-8s %-6s (no geometry.xyz)" % (name, lab))
                    continue
                at = []
                for line in open(gp).read().splitlines()[2:]:
                    f = line.split()
                    if len(f) >= 4:
                        at.append((f[0], [float(x) for x in f[1:4]]))
                dist = lambda a, b: math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))   # noqa: E731
                R = dist(at[0][1], at[1][1])
                k = "R" if "R" in (ref.get("q") or {}) else "rCC"
                R0 = float((ref.get("q") or {}).get(k, float("nan")))
                ok = abs(R - (R0 + d)) < 1e-5
                note = "ok" if ok else "MISMATCH"
                if len(at) > 2 and "rCH" in (ref.get("q") or {}):
                    ch = [min(dist(a[1], at[0][1]), dist(a[1], at[1][1])) for a in at[2:]]
                    okh = all(abs(x - ref["q"]["rCH"]) < 1e-5 for x in ch)
                    note += ", C-H %.4f A %s" % (ch[0], "ok" if okh else "MISMATCH")
                    ok = ok and okh
                bad += 0 if ok else 1
                L.append("%-8s %-6s %10.4f %10.1f %10.4f %10.4f  %s%s" % (name, lab, R0, d, R, R0 + d, note,
                                                                       " (provisional reference)"
                                                                       if ref.get("provisional") else ""))
        L += ["", "%d mismatches" % bad]
        open(os.path.join(self.root, "GEOMETRY.txt"), "w").write("\n".join(L) + "\n")
        print("\n".join(L))

    def rebalance(self):
        """Jobs still waiting in LSF (PEND) that the routing would now send elsewhere: the optimizations (spread
        between opt_queue and the large-memory hosts) and the high-level points (large-memory hosts). They are
        killed while pending (nothing is lost) and sent again by the next check."""
        self.bjobs()
        n = 0
        for jid, rec in self.db["jobs"].items():
            if rec["state"] != "queued" or self.bj.get(rec.get("lsf")) != "PEND":
                continue
            if rec["kind"] == "opt":
                move = True
            else:
                move = CP.level_target(self.settings, rec.get("basis"), rec.get("level", "")) != \
                    rec.get("target", "points")
            if not move:
                continue
            subprocess.run(["bkill", str(rec["lsf"])], stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            rec["state"] = "waiting"
            rec["submits"] = max(0, rec.get("submits", 1) - 1)
            rec.setdefault("reasons", []).append("%s: pending job %s taken back to choose its queue again"
                                                 % (time.strftime("%F %T"), rec["lsf"]))
            n += 1
        self.save()
        self.say("rebalance: %d pending jobs taken back; the next check sends them to their queues" % n)
        print("%d pending jobs taken back; the next check sends them to their queues" % n)

    def regenerate(self, jid, rec):
        """Write run.sh (and job.json) of a job again with this version of the campaign; the step markers
        (.done_, .tries_, .fail_) and every result already in the folder stay."""
        sysd = CP.sysdict(rec["system"])
        if rec["kind"] == "opt":
            CP.write_opt_job(self.root, self.cfg, sysd)
            return
        lev = [l for l in CP.levels() if l[0] == rec["level"]]
        if not lev or rec.get("basis") not in self.settings["bases"]:
            return
        CP.write_level_job(self.root, self.cfg, self.settings, sysd, rec["point"], rec["basis"], lev[0])
        rec["render_engine"] = (self.settings.get("render") or {}).get("engine", "matplotlib")

    def settle_provisional(self, name):
        """The reference of a system whose points were made from a provisional geometry has arrived: kept if it
        moved less than provisional_tolerance_A, else the points are made again from it."""
        rp = os.path.join(self.root, name, "%s-opt" % name, "optimization", "reference.json")
        ref = json.load(open(rp))
        mt = os.path.getmtime(rp)
        old = self.db["points"][name]["reference"]
        if not ref.get("fallback") and old.get("q") == ref.get("q") and not old.get("provisional"):
            old["seen_mtime"] = mt                      # the points were made from this very reference
            return
        tol = float(self.settings.get("provisional_tolerance_A", 0.01))
        if ref.get("fallback"):
            self.db["points"][name]["reference"] = dict(old, settled=True, seen_mtime=mt,
                                                        note="the optimization failed: the provisional geometry stays")
            self.say("%s: the optimization failed; its points stay at the provisional geometry" % name)
            return
        dev = max(abs(ref["q"][k] - old["q"].get(k, ref["q"][k])) for k in ref["q"] if k.startswith("r") or k == "R")
        if dev <= tol:
            self.db["points"][name]["reference"] = dict(ref, provisional_used=old, deviation_A=dev, seen_mtime=mt)
            self.say("%s: reference arrived, %.4f A from the provisional geometry (<= %.3f A): the points stay" % (name, dev, tol))
            return
        self.say("%s: reference arrived %.4f A from the provisional geometry (> %.3f A): its points are made again" % (name, dev, tol))
        self.supersede_points(name, "provisional-geometry")
        self.make_points(name)
        self.db["points"][name]["reference"]["seen_mtime"] = mt

    def supersede_points(self, name, why):
        stamp = time.strftime("%Y%m%d-%H%M%S")
        sup = os.path.join(self.root, "superseded", "%s-%s-%s" % (name, why, stamp))
        os.makedirs(sup, exist_ok=True)
        kill = []
        gone = [j for j, r in self.db["jobs"].items() if r["system"] == name and r["kind"] != "opt"]
        for jid in gone:
            r = self.db["jobs"].pop(jid)
            if r["state"] == "queued" and r.get("lsf"):
                kill.append(str(r["lsf"]))
        if kill:
            subprocess.call(["bkill"] + kill, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for g in [g for g in self.db["groups"] if g.startswith(name + "/") and not g.endswith("-opt")]:
            gr = self.db["groups"].pop(g)
            if gr.get("archive") and os.path.exists(os.path.join(self.root, gr["archive"])):
                shutil.move(os.path.join(self.root, gr["archive"]), sup)
        for e in sorted(os.listdir(os.path.join(self.root, name))):
            if e != "%s-opt" % name:
                shutil.move(os.path.join(self.root, name, e), sup)
        optp = os.path.join(self.root, name, "%s-opt" % name)
        for e in sorted(os.listdir(optp)) if os.path.isdir(optp) else []:
            if e != "optimization":
                shutil.move(os.path.join(optp, e), sup)
        self.db["points"].pop(name, None)
        self.say("%s: %d point jobs (%d in LSF, killed) moved to %s" % (name, len(gone), len(kill), os.path.relpath(sup, self.root)))

    def redo_references(self, regex=""):
        """Systems whose reference is the starting value (every optimization level failed): the optimization runs
        again (with the large-memory queue of settings.json), and their points made from the starting geometry
        are taken out of the campaign: jobs in LSF are killed, folders and archives move to superseded/ (kept,
        not deleted). When the new reference is ready, the points are made again from it."""
        n = 0
        stamp = time.strftime("%Y%m%d-%H%M%S")
        for name in [s["name"] for s in SY.systems()]:
            if regex and not re.search(regex, name):
                continue
            opt_id = "%s/%s-opt/optimization" % (name, name)
            od = self.jdir(opt_id)
            rp = os.path.join(od, "reference.json")
            pref = (self.db["points"].get(name) or {}).get("reference") or {}
            fref = json.load(open(rp)) if os.path.exists(rp) else {}
            if not (pref.get("fallback") or fref.get("fallback")):
                continue
            # the points already made stay and go on (the starting value is the provisional geometry); when the
            # new reference arrives they are kept if it moved <= provisional_tolerance_A, else made again
            keep_points = name in self.db["points"]
            if keep_points:
                self.db["points"][name]["reference"] = dict(pref, provisional=True, fallback=False,
                                                            level="provisional: starting value (the optimization runs again)")
            og = self.db["groups"].get("%s/%s-opt" % (name, name))
            if not os.path.isdir(od) and og and og.get("archive") and os.path.exists(os.path.join(self.root, og["archive"])):
                # the optimization folder was compressed with its point: bring it back (the archive stays a copy)
                subprocess.check_call(["tar", "-xJf", os.path.join(self.root, og["archive"]), "-C",
                                       os.path.join(self.root, name)])
            if not os.path.isdir(od) or opt_id not in self.db["jobs"]:
                print("%s: the optimization folder is not here: skipped" % name)
                continue
            sup = os.path.join(self.root, "superseded", "%s-start-geometry-%s" % (name, stamp))
            if not keep_points:
                os.makedirs(sup, exist_ok=True)
            kill = []
            gone = [] if keep_points else \
                [j for j, r in self.db["jobs"].items() if r["system"] == name and r["kind"] != "opt"]
            for jid in gone:
                r = self.db["jobs"].pop(jid)
                if r["state"] == "queued" and r.get("lsf"):
                    kill.append(str(r["lsf"]))
            if kill:
                subprocess.call(["bkill"] + kill, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            for g in ([] if keep_points else [g for g in self.db["groups"] if g.startswith(name + "/")]):
                gr = self.db["groups"].pop(g)
                if gr.get("archive") and os.path.exists(os.path.join(self.root, gr["archive"])):
                    shutil.move(os.path.join(self.root, gr["archive"]), sup)
            for e in ([] if keep_points else sorted(os.listdir(os.path.join(self.root, name)))):
                if e != "%s-opt" % name:
                    shutil.move(os.path.join(self.root, name, e), sup)
            optp = os.path.join(self.root, name, "%s-opt" % name)
            for e in ([] if keep_points else sorted(os.listdir(optp))):
                if e != "optimization":
                    shutil.move(os.path.join(optp, e), sup)
            for f in ("reference.json", "levels.json"):
                if os.path.exists(os.path.join(od, f)):
                    shutil.move(os.path.join(od, f), os.path.join(od, f.replace(".json", ".fallback-%s.json" % stamp)))
            for f in os.listdir(od):
                if f.startswith((".tries_", ".fail_", ".done_")) or f == "status.json":
                    os.remove(os.path.join(od, f))
            if not keep_points:
                self.db["points"].pop(name, None)
            else:
                self.db["points"][name]["reference"].pop("settled", None)
            rec = self.db["jobs"][opt_id]
            rec.update(state="waiting", submits=0, refused=0, lsf=None)
            rec["reasons"].append("%s: optimization run again (its reference was the starting value)" % stamp)
            self.regenerate(opt_id, rec)
            self.say("%s: reference optimization sent again; %d point jobs (%d of them in LSF, killed) moved to %s" % (
                name, len(gone), len(kill), os.path.relpath(sup, self.root)))
            n += 1
        self.save()
        print("%d systems: their reference optimization runs again" % n)
        return n

    def reset_failed_steps(self, jid, rec):
        d = self.jdir(jid)
        _, steps = CP.job_state(d, self.cfg["max_tries_step"])
        for k, v in steps.items():
            if v in ("failed", "error", "interrupted"):
                for f in (".tries_" + k, ".fail_" + k):
                    try:
                        os.remove(os.path.join(d, f))
                    except OSError:
                        pass

    def unarchive(self, rec):
        g = rec.get("group") or ("%s/%s-opt" % (rec["system"], rec["system"]))
        gr = self.db["groups"].get(g)
        if gr and gr["state"] == "archived" and gr.get("archive"):
            dst = os.path.join(self.root, gr["archive"])
            if os.path.exists(dst):
                subprocess.check_call(["tar", "-xJf", dst, "-C", os.path.dirname(os.path.join(self.root, g))])
                os.remove(dst)
            gr["state"] = "open"
            for r2 in self.db["jobs"].values():
                if r2.get("archived") == gr.get("archive"):
                    r2.pop("archived", None)

    def kinetic_balance_migration(self, build):
        """Once, with the first build whose 4c SCF repairs kinetic balance (contracted shell sets of atoms beyond Zn
        replaced by their primitives): the four-component jobs of those systems made with the contracted basis
        (energies tens of hartree too low) are made again, and their optimizations still in LSF start again (a
        running optimization would mix the two bases). The old folders go to superseded/kb1/."""
        stamp = time.strftime("%Y%m%d-%H%M%S")
        n_lev = n_opt = n_kept = 0
        for jid, rec in self.db["jobs"].items():
            sysd = CP.sysdict(rec["system"])
            if not CP.kb_tag(sysd):
                continue
            if rec["kind"] == "opt":
                ep = os.path.join(self.jdir(jid), "energies.json")
                try:
                    safe = any(k.startswith("kb1|") for k in json.load(open(ep)))
                except (OSError, ValueError):
                    safe = False
                if safe:
                    n_kept += 1                        # its energies were already made with the repaired basis
                    continue
                if rec["state"] == "queued" and rec.get("lsf"):
                    subprocess.run(["bkill", str(rec["lsf"])], stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
                    rec.update(state="waiting", submits=0, refused=0)
                    rec["reasons"].append("%s: optimization started again with the kinetic-balance-safe 4c basis "
                                          "(build %s)" % (stamp, build))
                    n_opt += 1
                continue
            if not str(rec.get("level", "")).startswith("4c-") or rec["state"] == "waiting":
                continue
            if int(rec.get("submitted") or 0) >= KB_FIX_EPOCH:
                n_kept += 1                            # sent after the repair (catrina-scf of 23 Dec 2026)
                continue
            if rec["state"] == "queued" and rec.get("lsf"):
                subprocess.run(["bkill", str(rec["lsf"])], stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            self.unarchive(rec)
            d = self.jdir(jid)
            if os.path.isdir(d):
                dst = os.path.join(self.root, "superseded", "kb1-" + stamp, os.path.relpath(d, self.root))
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                shutil.move(d, dst)
            self.regenerate(jid, rec)
            rec.update(state="waiting", submits=0, refused=0)
            rec["reasons"].append("%s: made again with the kinetic-balance-safe 4c basis (build %s); the contracted-"
                                  "basis result is in superseded/kb1-%s" % (stamp, build, stamp))
            n_lev += 1
        self.db["kb1"] = stamp
        if n_kept:
            self.say("kinetic balance: %d jobs of systems beyond Zn kept (made with the repaired basis)" % n_kept)
        self.save()
        self.say("kinetic balance: %d four-component point jobs of systems beyond Zn made again and %d of their "
                 "optimizations started again (contracted 4c bases put the core tens of hartree too low)" % (n_lev, n_opt))
        print("kinetic balance: %d four-component point jobs made again, %d optimizations started again" % (n_lev, n_opt))

    def upgrade(self, build):
        """A new CATRINA build (and campaign version) is installed while the campaign runs:
        - jobs still in LSF (queued/running) are NOT touched or sent again; when one of them leaves LSF, the
          steps that failed or were interrupted get one new chance with the new version (run.sh rewritten);
        - failed jobs are opened again (their point is extracted from its archive if it was compressed), their
          failed steps are reset and they are sent again with the new version;
        - jobs waiting to be sent get their run.sh rewritten;
        - finished jobs stay as they are."""
        if not self.db.get("kb1"):
            self.kinetic_balance_migration(build)
        # Blender is checked by catrina-dimers.sh before this (check-blender, its own process with a time limit).
        # Nothing heavy here: the job folders are rewritten when each job is sent (regen), so an upgrade of
        # thousands of jobs takes seconds on the login node and can be run again safely if it is interrupted
        cnt = {"in_lsf": 0, "failed_resent": 0, "waiting_rewritten": 0, "done_kept": 0, "done_render": 0}
        for jid, rec in self.db["jobs"].items():
            st = rec["state"]
            if st == "queued":
                rec["upgrade_pending"] = build
                cnt["in_lsf"] += 1
            elif st == "failed":
                rec.update(state="waiting", submits=0, refused=0, regen=build, regen_reset=True)
                rec["reasons"].append("%s: sent again with CATRINA build %s (upgrade)" % (time.strftime("%F %T"), build))
                cnt["failed_resent"] += 1
            elif st == "waiting":
                rec["regen"] = build
                cnt["waiting_rewritten"] += 1
            elif self.needs_render(rec):
                rec.update(state="waiting", submits=0, refused=0, regen=build, render_pass=True)
                rec["reasons"].append("%s: sent again with build %s for the Blender images, magnetic properties "
                                      "and current film (finished steps kept)" % (time.strftime("%F %T"), build))
                cnt["done_render"] += 1
            else:
                cnt["done_kept"] += 1
        self.db.setdefault("upgrades", []).append({"when": time.strftime("%F %T"), "build": build, **cnt})
        self.save()
        self.say("upgrade to CATRINA build %s: %d jobs in LSF left alone (a failed step of theirs gets one new chance "
                 "with the new build), %d failed jobs sent again, %d waiting jobs rewritten, %d finished jobs kept"
                 % (build, cnt["in_lsf"], cnt["failed_resent"], cnt["waiting_rewritten"], cnt["done_kept"]))
        print("upgrade to build %s: %d jobs in LSF left alone, %d failed jobs will be sent again, %d waiting jobs "
              "rewritten, %d finished jobs kept" % (build, cnt["in_lsf"], cnt["failed_resent"],
                                                    cnt["waiting_rewritten"], cnt["done_kept"]))
        if cnt["done_render"]:
            print("%d finished jobs sent again for their Blender images, magnetic properties and current film only "
                  "(their results stay)" % cnt["done_render"])

    def check_blender(self):
        """Is Blender usable by CATRINA-cluster? Checked here (catrina-render check --test) and, when it does not
        start on the login node, on a compute node by a short LSF job (login nodes limit the threads a user may
        start: Blender 3.3 stopped with 'std::system_error: Resource temporarily unavailable' on Miztli's).
        Until one of them says yes the jobs are written with matplotlib 3D images (settings.json render.engine
        stays 'blender'); when the compute node says yes, the waiting jobs are written with Blender and the
        finished ones get their Blender steps (see blender_compute_probe)."""
        r = dict(CP.settings(self.root).get("render") or {})        # what settings.json asks for
        if r.get("engine") != "blender":
            return True
        exe = os.path.join(self.cfg["catrina_home"], "bin", "catrina-render")
        ok = False
        env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                   NUMBA_NUM_THREADS="1", CATRINA_RENDER_THREADS="1")
        try:
            p = subprocess.run([exe, "check", "--test"], capture_output=True, text=True, timeout=900, env=env)
            ok = p.returncode == 0
            msg = (p.stdout + p.stderr).strip()
        except (OSError, subprocess.SubprocessError) as exc:
            msg = str(exc)
        for f in ("blender_probe.jid", "blender_probe.result"):          # a new check: a new compute-node probe
            try:
                os.remove(os.path.join(self.st_dir, f))
            except OSError:
                pass
        if ok:
            self.db["blender"] = {"ok": True, "checked": time.strftime("%F %T"), "where": "login node",
                                  "message": msg[-600:]}
            print("Blender: " + msg.splitlines()[0])
            self.settings["render"] = r
        else:
            self.db["blender"] = {"ok": False, "checked": time.strftime("%F %T"), "where": "login node",
                                  "message": msg[-600:], "compute_probe": "to send"}
            print("Blender does not start on this login node (%s).\n  A short LSF job checks it on a compute node at "
                  "the next check of the controller; meanwhile the jobs are written with matplotlib 3D images."
                  % (msg.splitlines()[-1] if msg else "no answer"))
            self.settings["render"] = dict(r, engine="matplotlib")
        return ok

    def blender_compute_probe(self):
        """The Blender check on a compute node (see check_blender); called every cycle, does something only
        while db['blender']['compute_probe'] is 'to send' or 'sent'."""
        b = self.db.get("blender") or {}
        stage = b.get("compute_probe")
        if stage not in ("to send", "sent"):
            return
        pj = os.path.join(self.st_dir, "blender_probe.jid")
        res = os.path.join(self.st_dir, "blender_probe.result")
        if stage == "to send":
            txt = """#!/bin/bash
#BSUB -J cd_blender_probe
#BSUB -q {q}
#BSUB -n {n}
#BSUB -R "span[ptile={n}]"
#BSUB -M {m}
#BSUB -W 30
#BSUB -o {st}/blender_probe.%J.out
. "{ch}/catrina-env.sh" 2>/dev/null
export CATRINA_RENDER_THREADS={n}
"{ch}/bin/catrina-render" check --test > "{res}.part" 2>&1
echo "rc=$? host=$(hostname)" >> "{res}.part"
mv "{res}.part" "{res}"
""".format(q=self.cfg["queue"], n=self.cfg["cores"], m=self.cfg["mem_limit"], st=self.st_dir,
                ch=self.cfg["catrina_home"], res=res)
            open(os.path.join(self.st_dir, "blender_probe.sh"), "w").write(txt)
            p = subprocess.run("bsub < blender_probe.sh", shell=True, cwd=self.st_dir, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, universal_newlines=True)
            m = re.search(r"Job <(\d+)>", p.stdout)
            if not m:
                self.say("bsub did not accept the Blender probe: %s" % " ".join(p.stdout.split())[:300])
                return
            open(pj, "w").write(m.group(1))
            b.update(compute_probe="sent", probe_job=m.group(1), probe_sent=int(time.time()))
            self.say("sent the Blender probe %s: a compute node tries catrina-render check --test" % m.group(1))
            return
        if not os.path.exists(res):
            if b.get("probe_job") not in self.bj and time.time() - b.get("probe_sent", 0) > 3600:
                b.update(compute_probe="failed", compute_message="the probe job left no result")
                self.say("Blender probe %s left no result: 3D images stay with matplotlib" % b.get("probe_job"))
            return
        out = open(res, errors="replace").read()
        if "test render: OK" in out:
            r = dict(CP.settings(self.root).get("render") or {})
            self.db["blender"] = {"ok": True, "checked": time.strftime("%F %T"), "where": "compute node",
                                  "message": out[-600:], "login_message": b.get("message", "")[-300:]}
            self.settings["render"] = r
            n_w = n_d = 0
            for jid, rec in self.db["jobs"].items():
                if rec.get("kind") != "level":
                    continue
                if rec["state"] == "waiting":
                    rec["regen"] = "blender"
                    n_w += 1
                elif rec["state"] == "done" and self.needs_render(rec):
                    rec.update(state="waiting", submits=0, refused=0, regen="blender", render_pass=True)
                    rec["reasons"].append("%s: Blender works on the compute nodes: sent again for its Blender images, "
                                          "magnetic properties and current film (finished steps kept)"
                                          % time.strftime("%F %T"))
                    n_d += 1
            self.say("Blender works on the compute nodes (%s): %d waiting jobs will be written with Blender, %d "
                     "finished jobs go again for their Blender steps only" % (out.strip().splitlines()[-1], n_w, n_d))
        else:
            b.update(compute_probe="failed", compute_message=out[-600:])
            self.say("Blender does not work on the compute nodes either: %s; 3D images stay with matplotlib"
                     % " | ".join(out.strip().splitlines()[-3:])[:400])

    def needs_render(self, rec):
        """A finished level job made before Blender (render_engine not blender) and Blender is on."""
        r = self.settings.get("render") or {}
        return (rec.get("kind") != "opt" and r.get("engine") == "blender" and r.get("redo_finished", True)
                and rec.get("render_engine") != "blender")

    def send_for_render(self, jid, rec, build):
        self.unarchive(rec)
        if not os.path.isdir(self.jdir(jid)):
            return
        self.regenerate(jid, rec)
        state, steps = CP.job_state(self.jdir(jid), self.cfg["max_tries_step"])
        if state != "done":
            rec.update(state="waiting", submits=0, refused=0)
            rec["reasons"].append("%s: sent again with build %s for the Blender images, magnetic properties and "
                                  "current film (finished steps kept)" % (time.strftime("%F %T"), build))

    def retry(self, regex=""):
        """Failed jobs sent again (only those whose name or last reason matches REGEX, when given)."""
        n = 0
        for jid, rec in self.db["jobs"].items():
            if rec["state"] != "failed":
                continue
            if regex and not (re.search(regex, jid) or re.search(regex, (rec.get("reasons") or [""])[-1])):
                continue
            g = rec.get("group") or ("%s/%s-opt" % (rec["system"], rec["system"]))
            gr = self.db["groups"].get(g)
            if gr and gr["state"] == "archived":
                dst = os.path.join(self.root, gr["archive"])
                subprocess.check_call(["tar", "-xJf", dst, "-C", os.path.dirname(os.path.join(self.root, g))])
                os.remove(dst)
                gr["state"] = "open"
                for r2 in self.db["jobs"].values():
                    if r2.get("archived") == gr.get("archive"):
                        r2.pop("archived", None)
            d = self.jdir(jid)
            for k, v in (rec.get("steps") or {}).items():
                if v == "failed":
                    for f in (".tries_" + k, ".fail_" + k):
                        try:
                            os.remove(os.path.join(d, f))
                        except OSError:
                            pass
            rec.update(state="waiting", submits=0, refused=0)
            rec["reasons"].append("%s: sent again by retry" % time.strftime("%F %T"))
            n += 1
        self.save()
        print("%d failed jobs will be sent again" % n)


def run(root, once=False):
    c = Ctl(root)
    st = c.st_dir
    hb = os.path.join(st, "heartbeat")
    pidf = os.path.join(st, "controller.pid")
    me = "%s %d" % (socket.gethostname(), os.getpid())
    poll = int(c.cfg.get("poll", 600))
    if not once:
        if os.path.exists(pidf) and os.path.exists(hb) and time.time() - os.path.getmtime(hb) < 2 * poll + 60 \
                and open(pidf).read().strip() != me:
            print("a controller is already running: %s" % open(pidf).read().strip())
            return 0
        open(pidf, "w").write(me)
        c.say("controller started on %s: at most %s jobs in %s, %s cores and %s MB each, every %d s" % (
            me, c.cfg["max_active"], c.cfg["queue"], c.cfg["cores"], c.cfg["mem_mb"], poll))
        def _term(*a):
            c.say("controller stopped (signal)")
            sys.exit(0)
        signal.signal(signal.SIGTERM, _term)
        signal.signal(signal.SIGHUP, signal.SIG_IGN)
    while True:
        open(hb, "w").write(me)
        if os.path.exists(os.path.join(st, "STOPPED")):
            c.say("controller stopped (catrina-dimers.sh stop)")
            for f in (pidf, hb):                     # a controller that left is not taken for a live one
                try:
                    if f == hb or open(f).read().strip() == me:
                        os.remove(f)
                except OSError:
                    pass
            return 0
        try:
            go = c.cycle()
        except SystemExit:
            raise
        except Exception as exc:                       # never die on one bad cycle: log it and try again later
            import traceback
            c.say("cycle error: %s: %s\n%s" % (type(exc).__name__, exc, traceback.format_exc()))
            go = True
        if once or not go:
            return 0
        time.sleep(poll)


def main(argv):
    if len(argv) < 3:
        print(__doc__)
        return 1
    if argv[1] == "run":
        return run(argv[2])
    if argv[1] == "once":
        return run(argv[2], once=True)
    if argv[1] == "report":
        Ctl(argv[2]).report()
        return 0
    if argv[1] == "retry":
        Ctl(argv[2]).retry(argv[3] if len(argv) > 3 else "")
        return 0
    if argv[1] in ("usage", "products", "geometry"):
        getattr(Ctl(argv[2]), argv[1])()
        return 0
    if argv[1] == "cores":
        c = Ctl(argv[2])
        n = max(1, int(argv[3]) // int(c.cfg["cores"]))
        p = os.path.join(c.st_dir, "config.json")
        cfg = json.load(open(p))
        old = cfg.get("max_active")
        cfg["max_active"] = n
        _dump(cfg, p)
        print("at most %d jobs of %s cores at a time (%d cores; before: %s jobs); the running controller takes it "
              "at its next check" % (n, c.cfg["cores"], n * int(c.cfg["cores"]), old))
        return 0
    if argv[1] == "upgrade":
        Ctl(argv[2]).upgrade(argv[3] if len(argv) > 3 else "?")
        return 0
    if argv[1] == "redo-references":
        Ctl(argv[2]).redo_references(argv[3] if len(argv) > 3 else "")
        return 0
    if argv[1] == "rebalance":
        Ctl(argv[2]).rebalance()
        return 0
    if argv[1] == "failures":
        Ctl(argv[2]).failures()
        return 0
    if argv[1] == "images":
        # the images of the planes and cubes that finished jobs wrote before the build that draws them
        c = Ctl(argv[2])
        n = 0
        for jid, rec in sorted(c.db["jobs"].items()):
            d = c.jdir(jid)
            if rec["state"] not in ("done", "failed") or not os.path.isdir(os.path.join(d, "fields")):
                continue
            todo = []
            for f in sorted(os.listdir(os.path.join(d, "fields"))):
                p = os.path.join(d, "fields", f)
                stem = p[:-len(".cplane.npz")] if f.endswith(".cplane.npz") else p[:-len(".cube")]
                if f.endswith(".cplane.npz") and not any(x.startswith(os.path.basename(stem) + "_") and x.endswith(".png")
                                                         for x in os.listdir(os.path.dirname(p))):
                    todo.append(p)
                elif f.endswith(".cube") and "_grid_" in f and not os.path.exists(stem + "_3d.png") \
                        and not f.endswith("_rdg.cube"):
                    todo.append(p)
            if todo:
                exe = shutil.which("catrina-field")
                cmd = [exe, "render"] if exe else [sys.executable, "-m", "catrina.programs", "catrina-field", "render"]
                subprocess.call(["nice", "-n", "19"] + cmd + todo, stdout=subprocess.DEVNULL)
                CP.harvest(c.root, d)
                n += 1
                print("%s: %d files drawn" % (jid, len(todo)))
        print("images made in %d job folders" % n)
        return 0
    if argv[1] == "check-blender":
        c = Ctl(argv[2])
        ok = c.check_blender()
        c.save()
        return 0 if ok else 1
    if argv[1] == "renders":
        # finished jobs made before Blender: sent again for their render, magnetic and film steps only
        c = Ctl(argv[2])
        if not c.check_blender():
            return 1
        n = 0
        for jid, rec in c.db["jobs"].items():
            if rec["state"] == "done" and c.needs_render(rec):
                c.send_for_render(jid, rec, "renders")
                n += 1
        c.save()
        print("%d finished jobs sent again for their Blender images" % n)
        return 0
    if argv[1] == "harvest-all":
        c = Ctl(argv[2])
        n = 0
        for jid, rec in c.db["jobs"].items():
            if rec["state"] in ("done", "failed") and os.path.isdir(c.jdir(jid)):
                try:
                    CP.harvest(c.root, c.jdir(jid))
                    n += 1
                except Exception as exc:
                    print("%s: %s" % (jid, exc))
        print("results/ brought up to date from %d finished job folders" % n)
        return 0
    print(__doc__)
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
