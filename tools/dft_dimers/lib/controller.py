#!/usr/bin/env python3
"""Controller of the DFT bond formation/breaking campaign on Nibi (Slurm).

    controller.py cycle ROOT       one check (what the login-node loop and the keeper jobs run every POLL)
    controller.py report ROOT      rewrite INVENTORY.csv and REPORT.txt
    controller.py retry ROOT       failed jobs are sent again (their failed steps reset)
    controller.py upgrade ROOT B   a new CATRINA build B is installed: jobs in Slurm are left alone (a failed step of
                                   theirs gets one new chance with the new build), failed jobs are sent again
    controller.py plan ROOT        number of jobs, what each one does

What a check does:
  1. reads squeue (this campaign's jobs: names cdft_*) and, for the jobs that left Slurm, sacct;
  2. a job that left: every step done -> done (its small files go to results/, the folder to archive/ as .tar.xz);
     out of memory (a step's MemoryError, Slurm's OUT_OF_MEMORY) -> sent again with 8 GB more per core
     (8 -> 16 -> 24 -> 32 GB per core, 256 GB in total), the attempt not counted; time limit, node failure,
     preemption -> sent again, it goes on from its last finished step; a step that failed twice -> failed;
  3. a reference job that finished -> the DFT jobs of that system can go;
  4. sends the next jobs, in order (references first; then system by system, Hamiltonian by Hamiltonian, the
     functionals in the order of the list) while fewer than MAX_ACTIVE (32) of this campaign are in Slurm;
  5. rewrites state/jobs.json, INVENTORY.csv and REPORT.txt.
Python >= 3.6, standard library only."""
import csv
import json
import os
import re
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import campaign as CP  # noqa: E402
import systems as SY  # noqa: E402
import functionals as FN  # noqa: E402

PREFIX = "cdft_"
GONE_OK = ("COMPLETED",)
MEM_STATES = ("OUT_OF_MEMORY",)


def _dump(obj, path, indent=1):
    """json.dump to a temporary file and os.replace: a job killed by its time limit never leaves a cut JSON
    (the energies of a scan, the job list) behind."""
    tmp = "%s.tmp%d" % (path, os.getpid())
    with open(tmp, "w") as fh:
        json.dump(obj, fh, indent=indent)
    os.replace(tmp, path)


def sh(cmd, timeout=300, cwd=None):
    try:
        p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True,
                           timeout=timeout, cwd=cwd)
        return p.returncode, p.stdout, p.stderr
    except Exception as exc:
        return 255, "", str(exc)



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

class Ctl:
    def __init__(self, root):
        self.root = os.path.abspath(root)
        self.st_dir = os.path.join(self.root, "state")
        self.cfg = json.load(open(os.path.join(self.st_dir, "config.json")))
        self.settings = CP.settings(self.root)
        self.cfg.setdefault("max_tries_step", self.settings["max_tries_step"])
        self.cfg["mem_ladder"] = [int(x) for x in self.settings["mem_per_core_gb"]]
        self.cfg["lib"] = HERE
        self.db_p = os.path.join(self.st_dir, "jobs.json")
        self.db = json.load(open(self.db_p)) if os.path.exists(self.db_p) else {"jobs": {}, "refs": {}}
        if (self.db.get("blender") or {}).get("ok") is False and (self.settings.get("render") or {}).get("engine") == "blender":
            self.settings["render"] = dict(self.settings["render"], engine="matplotlib")   # until an upgrade finds it
        self.sq = {}
        self.sq_ok = False

    def say(self, s):
        with open(os.path.join(self.st_dir, "controller.log"), "a") as fh:
            fh.write("%s %s\n" % (time.strftime("%F %T"), s))

    def save(self):
        _dump(self.db, self.db_p, indent=None)

    # ------------------------------------------------------------------ the list of jobs
    def systems(self):
        only = self.cfg.get("only") or ""
        return [s for s in SY.systems() if not only or re.search(only, s["name"])]

    def init(self):
        if self.db.get("initialized"):
            return
        st = self.settings
        sup = CP.support(self.root)
        fun = [f for f in FN.functionals() if not st.get("only_functionals") or re.search(st["only_functionals"], f["id"])]
        levs = [l for l in CP.levels() if not st.get("only_levels") or re.search(st["only_levels"], l[0])]
        n = na = 0
        for si, s in enumerate(self.systems()):
            self.db["refs"].setdefault(s["name"], {"state": "missing"})
            for li, lev in enumerate(levs):
                for fi, f in enumerate(fun):
                    jid = "%s/%s/%s" % (s["name"], FN.slug(f["id"]), lev[0])
                    ok = CP.functional_ok(sup, f["id"], lev[1])
                    self.db["jobs"][jid] = {"kind": "dft", "system": s["name"], "functional": f["id"],
                                            "level": lev[0], "state": "waiting" if ok else "not_available",
                                            "slurm": None, "submits": 0, "mem": 0, "reasons": [] if ok else
                                            ["the functional is not available for this Hamiltonian in CATRINA "
                                             "(support table)"], "prio": [1, si, li, fi]}
                    n += 1
                    na += 0 if ok else 1
        self.db["initialized"] = time.strftime("%F %T")
        self.db["kb1"] = "new campaign"                 # made with the kinetic-balance-safe 4c basis from the start
        self.save()
        self.say("campaign created: %d DFT jobs (%d not available for their Hamiltonian), %d systems"
                 % (n, na, len(self.systems())))

    def references(self):
        """Imported references (references/<system>/reference.json) or a reference job per missing system."""
        for si, s in enumerate(self.systems()):
            r = self.db["refs"][s["name"]]
            p = os.path.join(self.root, "references", s["name"], "reference.json")
            if r["state"] == "ready" and r.get("provisional") and os.path.exists(p):
                self.settle(s["name"], json.load(open(p)))
                continue
            if r["state"] == "ready":
                continue
            if os.path.exists(p):
                ref = json.load(open(p))
                rj = self.db["jobs"].get("references/" + s["name"])
                if rj and rj["state"] in ("waiting", "queued") and ref.get("source") == "miztli":
                    # imported while its own optimization was waiting or running here: that one is not needed
                    if rj["state"] == "queued" and rj.get("slurm"):
                        sh(["scancel", str(rj["slurm"])])
                    rj["state"] = "not_needed"
                    rj["reasons"].append("%s: reference imported from Miztli" % time.strftime("%F %T"))
                r.update(state="ready", reference=ref, when=time.strftime("%F %T"))
                key = "R" if "R" in ref["q"] else "rCC"
                self.say("%s: reference %s = %.5f A (%s%s)" % (s["name"], key, ref["q"][key], ref.get("source", "?"),
                                                              ", FALLBACK to the starting value" if ref.get("fallback") else ""))
                continue
            jid = "references/" + s["name"]
            if jid not in self.db["jobs"]:
                self.db["jobs"][jid] = {"kind": "ref", "system": s["name"], "functional": "", "level": "4c CCSD(T) opt",
                                        "state": "waiting", "slurm": None, "submits": 0, "mem": 0, "reasons": [],
                                        "prio": [0, si]}
                r["state"] = "optimizing"
            rec = self.db["jobs"][jid]
            if r["state"] != "ready" and self.settings.get("provisional_points", True) and rec["state"] != "failed":
                # do not wait for the optimization: the DFT jobs start from the best geometry known; when the
                # reference arrives they are kept if it moved <= provisional_tolerance_A, else sent again
                prov = CP.provisional_reference(self.root, s["name"])
                r.update(state="ready", provisional=True, reference=prov, when=time.strftime("%F %T"))
                self.say("%s: optimization still running: DFT jobs start from the %s" % (s["name"], prov["level"]))
                continue
            if rec["state"] == "failed" and r["state"] != "ready":
                sysd = CP.sysdict(s["name"])
                ref = {"system": s["name"], "q": sysd["q0"], "level": "none: the reference job failed", "basis": None,
                       "fallback": True, "source": "nibi", "note": "reference = starting value from %s" % sysd["source"]}
                os.makedirs(os.path.dirname(p), exist_ok=True)
                _dump(ref, p)

    def settle(self, name, ref):
        """The 4c CCSD(T) reference of a system whose DFT jobs used a provisional geometry has arrived."""
        r = self.db["refs"][name]
        old = r["reference"]
        rj = self.db["jobs"].get("references/" + name)
        if rj and rj["state"] in ("waiting", "queued") and ref.get("source") == "miztli":
            if rj["state"] == "queued" and rj.get("slurm"):
                sh(["scancel", str(rj["slurm"])])
            rj["state"] = "not_needed"
            rj["reasons"].append("%s: reference imported from Miztli" % time.strftime("%F %T"))
        if ref.get("fallback"):
            r.update(provisional=False, reference=dict(old, note="the optimization failed: the provisional geometry stays"))
            self.say("%s: the optimization failed; its DFT jobs stay at the provisional geometry" % name)
            return
        dev = max(abs(ref["q"][k] - old["q"].get(k, ref["q"][k])) for k in ref["q"] if k.startswith("r") or k == "R")
        tol = float(self.settings.get("provisional_tolerance_A", 0.01))
        r.update(provisional=False, reference=dict(ref, provisional_used=old, deviation_A=dev))
        if dev <= tol:
            self.say("%s: reference arrived %.4f A from the provisional geometry (<= %.3f A): its DFT jobs stay" % (name, dev, tol))
            return
        stamp = time.strftime("%Y%m%d-%H%M%S")
        sup = os.path.join(self.root, "superseded", "%s-provisional-%s" % (name, stamp))
        n = 0
        for jid, rec in self.db["jobs"].items():
            if rec["system"] != name or rec["kind"] != "dft" or rec["state"] in ("not_available", "waiting"):
                continue
            if rec["state"] == "queued" and rec.get("slurm"):
                sh(["scancel", str(rec["slurm"])])
            for src in [self.jdir(jid)] + ([os.path.join(self.root, rec["archived"])] if rec.get("archived") else []):
                if os.path.exists(src):
                    dst = os.path.join(sup, os.path.relpath(src, self.root))
                    os.makedirs(os.path.dirname(dst), exist_ok=True)
                    shutil.move(src, dst)
            rec.update(state="waiting", submits=0, mem=rec.get("mem", 0), slurm=None)
            rec.pop("archived", None)
            rec["reasons"].append("%s: sent again at the 4c CCSD(T) reference (it moved %.4f A)" % (stamp, dev))
            n += 1
        self.say("%s: reference arrived %.4f A from the provisional geometry (> %.3f A): %d DFT jobs sent again; the "
                 "old ones are in %s" % (name, dev, tol, n, os.path.relpath(sup, self.root)))

    def mirror(self):
        """results/, archive/, the reports and the job list copied to settings mirror_dir (e.g. $PROJECT): the
        campaign can live in $SCRATCH (purged after 60 days) without losing what is finished."""
        dst = (self.settings.get("mirror_dir") or "").strip()
        if not dst:
            return
        dst = os.path.expandvars(os.path.expanduser(dst))
        os.makedirs(dst, exist_ok=True)
        for item in ("results", "archive", "references", "REPORT.txt", "INVENTORY.csv", "state/jobs.json"):
            src = os.path.join(self.root, item)
            if os.path.exists(src):
                d = os.path.join(dst, os.path.dirname(item))
                os.makedirs(d, exist_ok=True)
                sh(["rsync", "-a", src, d + "/"], timeout=1800)

    # ------------------------------------------------------------------ Slurm
    def squeue(self):
        user = os.environ.get("USER") or os.environ.get("LOGNAME") or ""
        rc, out, err = sh(["squeue", "-u", user, "-h", "-o", "%i|%j|%T"])
        self.sq_ok = rc == 0
        self.sq = {}
        if rc != 0:
            self.say("squeue did not answer (%s): this check does not decide about jobs" % " ".join(err.split())[:200])
            return
        for line in out.splitlines():
            f = line.strip().split("|")
            if len(f) >= 3 and f[1].startswith(PREFIX):
                self.sq[f[0]] = f[2]

    def sacct(self, jobid):
        rc, out, _ = sh(["sacct", "-n", "-P", "-X", "-j", str(jobid), "-o", "JobID,State,ExitCode,Elapsed"])
        for line in out.splitlines():
            f = line.split("|")
            if f and f[0].strip() == str(jobid):
                return f[1].split()[0] if len(f) > 1 and f[1] else "", (f[2] if len(f) > 2 else ""), \
                    (f[3] if len(f) > 3 else "")
        return "", "", ""

    def jdir(self, jid):
        return os.path.join(self.root, jid)

    def write(self, jid, rec):
        sysd = CP.sysdict(rec["system"])
        mem = self.cfg["mem_ladder"][min(rec["mem"], len(self.cfg["mem_ladder"]) - 1)]
        if rec["kind"] == "ref":
            return CP.write_opt_job(self.root, self.cfg, sysd, mem)
        lev = [l for l in CP.levels() if l[0] == rec["level"]][0]
        ref = self.db["refs"][rec["system"]]["reference"]
        return CP.write_job(self.root, self.cfg, self.settings, sysd, rec["functional"], lev, ref, mem)

    def submit(self, jid, rec):
        bad = build_mismatch(self.root)
        if bad:
            if not getattr(self, "_build_said", False):
                self.say("nothing sent: CATRINA-cluster is build %s, this campaign needs %s (update CATRINA-cluster, "
                         "then upgrade)" % (bad, open(os.path.join(self.root, "BUILD")).read().strip()))
                self._build_said = True
            return False
        d = self.write(jid, rec)
        rc, out, err = sh(["sbatch", "--parsable", "run.sh"], cwd=d)
        m = re.match(r"\s*(\d+)", out or "")
        if rc != 0 or not m:
            rec["refused"] = rec.get("refused", 0) + 1
            self.say("sbatch did not accept %s (try %d of 3): %s" % (jid, rec["refused"], " ".join((out + err).split())[:300]))
            if rec["refused"] >= 3:
                rec["state"] = "failed"
                rec["reasons"].append("Slurm refused the job 3 times: " + " ".join((out + err).split())[:300])
            return False
        rec.update(state="queued", slurm=m.group(1), submitted=int(time.time()), refused=0)
        rec["submits"] += 1
        try:
            os.remove(os.path.join(d, "status.json"))
        except OSError:
            pass
        self.say("sent %s as Slurm job %s (%d GB per core, submission %d)" % (
            jid, rec["slurm"], self.cfg["mem_ladder"][min(rec["mem"], len(self.cfg["mem_ladder"]) - 1)], rec["submits"]))
        return True

    def ended(self, jid, rec):
        d = self.jdir(jid)
        state, code, elapsed = self.sacct(rec["slurm"])
        running = os.path.join(d, ".running")
        need = os.path.exists(os.path.join(d, ".need_more_memory"))
        oom = need or state in MEM_STATES
        step = open(running).read().strip() if os.path.exists(running) else None
        if oom or state in ("PREEMPTED", "NODE_FAIL", "BOOT_FAIL"):
            # the step that was killed does not lose an attempt
            if step:
                tp = os.path.join(d, ".tries_" + step)
                if os.path.exists(tp):
                    t = int(open(tp).read().strip() or 1)
                    open(tp, "w").write("%d\n" % max(0, t - 1))
        if os.path.exists(running):
            os.remove(running)
        top = len(self.cfg["mem_ladder"]) - 1
        if oom:
            try:
                os.remove(os.path.join(d, ".need_more_memory"))
            except OSError:
                pass
            if rec["mem"] < top:
                rec["mem"] += 1
                rec["submits"] = max(0, rec["submits"] - 1)
                rec["state"] = "waiting"
                rec["reasons"].append("%s: out of memory (%s%s) -> %d GB per core" % (
                    time.strftime("%F %T"), state or "MemoryError", ", step %s" % step if step else "",
                    self.cfg["mem_ladder"][rec["mem"]]))
                self.say("%s out of memory: sent again with %d GB per core" % (jid, self.cfg["mem_ladder"][rec["mem"]]))
                return
            rec["reasons"].append("%s: out of memory at %d GB per core (the top): the step counts as failed" % (
                time.strftime("%F %T"), self.cfg["mem_ladder"][top]))
            if step:
                tp = os.path.join(d, ".tries_" + step)
                t = int(open(tp).read().strip() or 0) if os.path.exists(tp) else 0
                open(tp, "w").write("%d\n" % (t + 1))
        if state == "PREEMPTED":
            rec["submits"] = max(0, rec["submits"] - 1)
        js, steps = CP.job_state(d, self.cfg["max_tries_step"])
        if rec.get("upgrade_pending") and js == "done" and self.needs_render(rec):
            self.write(jid, rec)                       # finished with the old build: its Blender steps now
            js, steps = CP.job_state(d, self.cfg["max_tries_step"])
        if rec.get("upgrade_pending") and js != "done":
            self.reset_failed_steps(jid)
            rec["reasons"].append("%s: left Slurm after the upgrade to build %s: failed steps sent again with it" % (
                time.strftime("%F %T"), rec["upgrade_pending"]))
            js, steps = CP.job_state(d, self.cfg["max_tries_step"])
        rec.pop("upgrade_pending", None)
        rec["steps_done"] = sum(1 for v in steps.values() if v == "done")
        rec["steps_total"] = len(steps)
        rec["steps_failed"] = [k for k, v in steps.items() if v == "failed"]
        rec["elapsed"] = elapsed
        if js == "done":
            rec["state"] = "done"
            if rec["kind"] == "ref":
                self.say("reference of %s finished" % rec["system"])
            else:
                self.say("finished %s (%s)" % (jid, elapsed))
        elif js == "failed":
            rec["state"] = "failed"
            rec["reasons"].append("%s: steps that failed twice: %s (%s)" % (time.strftime("%F %T"),
                                                                           ",".join(rec["steps_failed"]), state))
            self.say("finished %s: FAILED steps %s" % (jid, ",".join(rec["steps_failed"])))
        elif rec["submits"] >= int(self.settings["max_submits"]) * (3 if rec["kind"] == "ref" else 1):
            rec["state"] = "failed"
            rec["reasons"].append("%s: gave up after %d submissions (last: %s)" % (time.strftime("%F %T"),
                                                                                  rec["submits"], state))
        else:
            rec["state"] = "waiting"
            if state:
                rec["reasons"].append("%s: left Slurm unfinished (%s): sent again" % (time.strftime("%F %T"), state))
            self.say("%s left Slurm unfinished (%s): sent again, it goes on from its last finished step" % (jid, state))

    # ------------------------------------------------------------------ archive
    def archive(self, seconds=240):
        t0 = time.time()
        for jid, rec in sorted(self.db["jobs"].items()):
            if time.time() - t0 > seconds:
                break
            if rec["kind"] != "dft" or rec["state"] not in ("done", "failed") or rec.get("archived"):
                continue
            src = self.jdir(jid)
            if not os.path.isdir(src):
                continue
            CP.harvest(self.root, src)
            dst = os.path.join(self.root, "archive", jid + ".tar.xz")
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            env = dict(os.environ, XZ_OPT="-9e -T2")
            rc = subprocess.call(["nice", "-n", "19", "tar", "--exclude=catrina_scratch_*", "-cJf", dst + ".part",
                                  "-C", os.path.dirname(src), os.path.basename(src)], env=env)
            if rc == 0:
                rc = subprocess.call(["tar", "-tJf", dst + ".part"], stdout=subprocess.DEVNULL)
            if rc != 0:
                self.say("could not compress %s (tar rc %s): kept, next check again" % (jid, rc))
                try:
                    os.remove(dst + ".part")
                except OSError:
                    pass
                continue
            os.replace(dst + ".part", dst)
            shutil.rmtree(src)
            rec["archived"] = os.path.relpath(dst, self.root)

    # ------------------------------------------------------------------ report
    def report(self):
        rows = []
        for jid, r in sorted(self.db["jobs"].items(), key=lambda kv: kv[1]["prio"]):
            rows.append([jid, r["kind"], r["system"], r["functional"], r["level"], r["state"], r.get("slurm") or "",
                         self.cfg["mem_ladder"][min(r["mem"], len(self.cfg["mem_ladder"]) - 1)], r["submits"],
                         "%s/%s" % (r.get("steps_done", ""), r.get("steps_total", "")),
                         ",".join(r.get("steps_failed", []) or []), (r["reasons"][-1] if r["reasons"] else "")[:200],
                         r.get("archived", "")])
        with open(os.path.join(self.root, "INVENTORY.csv"), "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["job", "kind", "system", "functional", "level", "state", "slurm_job", "gb_per_core",
                        "submissions", "steps_done", "steps_failed", "last_reason", "archive"])
            w.writerows(rows)
        cnt = {}
        for r in self.db["jobs"].values():
            cnt[r["state"]] = cnt.get(r["state"], 0) + 1
        lines = ["CATRINA DFT bond formation/breaking campaign (Nibi) - %s" % time.strftime("%F %T"),
                 "folder %s, account %s, %s cores per job, memory ladder %s GB per core, time %s, at most %s jobs "
                 "at a time" % (self.root, self.cfg["account"], self.cfg["cores"], self.cfg["mem_ladder"],
                                self.cfg["wall"], self.cfg["max_active"]), "",
                 "jobs: %d  " % len(self.db["jobs"]) + "  ".join("%s %d" % kv for kv in sorted(cnt.items())), "",
                 "%-8s %-34s %s" % ("system", "reference", "DFT jobs done / available (failed)")]
        for s in self.systems():
            ref = self.db["refs"].get(s["name"], {})
            if ref.get("state") == "ready":
                q = ref["reference"]["q"]
                k = "R" if "R" in q else "rCC"
                rt = "%s=%.4f A %s" % (k, q[k], "(provisional)" if ref.get("provisional") else
                                        "(start value!)" if ref["reference"].get("fallback") else
                                        "(%s)" % ref["reference"].get("source", ""))
            else:
                rt = ref.get("state", "?")
            js = [r for r in self.db["jobs"].values() if r["system"] == s["name"] and r["kind"] == "dft"]
            av = [r for r in js if r["state"] != "not_available"]
            lines.append("%-8s %-34s %6d / %-6d (%d)" % (s["name"], rt, sum(1 for r in av if r["state"] == "done"),
                                                         len(av), sum(1 for r in av if r["state"] == "failed")))
        bad = [(j, r) for j, r in self.db["jobs"].items() if r["state"] == "failed"]
        if bad:
            lines += ["", "failed jobs (./catrina-dft-dimers.sh retry sends them again):"]
            lines += ["  %s: %s" % (j, (r["reasons"][-1] if r["reasons"] else "")[:160]) for j, r in bad[:300]]
        lines += ["", "INVENTORY.csv: every job; results/: small result files (JSON with energies, charges, QTAIM, ...);",
                  "archive/: one .tar.xz per finished job (wave functions, planes, cubes)"]
        open(os.path.join(self.root, "REPORT.txt"), "w").write("\n".join(lines) + "\n")

    # ------------------------------------------------------------------ one check
    def cycle(self):
        self.init()
        self.references()
        self.squeue()
        if not self.sq_ok:
            self.save()
            return True
        now = time.time()
        active = 0
        for jid, rec in self.db["jobs"].items():
            if rec["state"] != "queued":
                continue
            if rec["slurm"] in self.sq:
                active += 0 if rec["kind"] == "ref" else 1    # optimizations do not count against the limit
                continue
            own = os.path.join(self.jdir(jid), "status.json")
            mine = os.path.exists(own) and json.load(open(own)).get("jobid") == rec["slurm"]
            term = self.sacct(rec["slurm"])[0] in ("COMPLETED", "FAILED", "TIMEOUT", "OUT_OF_MEMORY", "CANCELLED",
                                                   "NODE_FAIL", "PREEMPTED", "BOOT_FAIL", "DEADLINE")
            if mine or term or now - rec.get("submitted", 0) > 600:
                self.ended(jid, rec)
            else:
                active += 0 if rec["kind"] == "ref" else 1    # just sent: squeue may not list it yet
        self.save()
        self.references()
        ready = {n for n, r in self.db["refs"].items() if r["state"] == "ready"}
        todo = sorted((r["prio"], j) for j, r in self.db["jobs"].items() if r["state"] == "waiting" and
                      (r["kind"] == "ref" or r["system"] in ready))
        for _, jid in todo:
            ref = self.db["jobs"][jid]["kind"] == "ref"
            if active >= int(self.cfg["max_active"]) and not ref:
                continue
            if self.submit(jid, self.db["jobs"][jid]):
                active += 0 if ref else 1
            elif self.db["jobs"][jid]["state"] == "waiting":
                break
        self.save()
        self.archive()
        self.save()
        self.report()
        self.mirror()
        allj = list(self.db["jobs"].values())
        if allj and all(r["state"] in ("done", "failed", "not_available", "not_needed") for r in allj) and \
                all(r["state"] == "ready" for r in self.db["refs"].values()) and \
                all(r.get("archived") or r["kind"] == "ref" or r["state"] in ("not_available", "not_needed") for r in allj):
            self.say("every job finished: REPORT.txt, INVENTORY.csv, results/, archive/")
            open(os.path.join(self.st_dir, "FINISHED"), "w").write(time.strftime("%F %T\n"))
            return False
        return True

    # ------------------------------------------------------------------ maintenance
    def reset_failed_steps(self, jid):
        d = self.jdir(jid)
        if not os.path.exists(os.path.join(d, "job.json")):
            return
        _, steps = CP.job_state(d, self.cfg["max_tries_step"])
        for k, v in steps.items():
            if v in ("failed", "error", "interrupted"):
                for f in (".tries_" + k, ".fail_" + k):
                    try:
                        os.remove(os.path.join(d, f))
                    except OSError:
                        pass

    def unarchive(self, jid, rec):
        if rec.get("archived"):
            dst = os.path.join(self.root, rec["archived"])
            if os.path.exists(dst):
                subprocess.check_call(["tar", "-xJf", dst, "-C", os.path.dirname(self.jdir(jid))])
                os.remove(dst)
            rec.pop("archived", None)

    def retry(self, build=None):
        n = 0
        for jid, rec in self.db["jobs"].items():
            if rec["state"] != "failed":
                continue
            self.unarchive(jid, rec)
            self.reset_failed_steps(jid)
            rec.update(state="waiting", submits=0)
            rec["reasons"].append("%s: sent again%s" % (time.strftime("%F %T"), " with build %s" % build if build else ""))
            n += 1
        self.save()
        return n

    def kinetic_balance_migration(self, build):
        """Once, with the first build whose 4c SCF repairs kinetic balance (contracted shell sets of atoms beyond Zn
        replaced by their primitives): the 4c DKS jobs of those systems made with the contracted basis are made
        again, and their 4c CCSD(T) optimizations in Slurm start again (energies tens of hartree too low; a running
        optimization would mix the two bases). Old folders and archives go to superseded/kb1-*/."""
        stamp = time.strftime("%Y%m%d-%H%M%S")
        sup = os.path.join(self.root, "superseded", "kb1-" + stamp)
        n_dft = n_ref = 0
        for jid, rec in self.db["jobs"].items():
            sysd = CP.sysdict(rec["system"])
            if not CP.kb_tag(sysd):
                continue
            if rec["kind"] == "ref":
                if rec["state"] == "queued" and rec.get("slurm"):
                    sh(["scancel", str(rec["slurm"])])
                    rec.update(state="waiting", submits=0, slurm=None)
                    rec["reasons"].append("%s: optimization started again with the kinetic-balance-safe 4c basis "
                                          "(build %s)" % (stamp, build))
                    n_ref += 1
                continue
            if not str(rec.get("level", "")).startswith("4c-") or rec["state"] in ("waiting", "not_available"):
                continue
            if rec["state"] == "queued" and rec.get("slurm"):
                sh(["scancel", str(rec["slurm"])])
            for src in [self.jdir(jid)] + ([os.path.join(self.root, rec["archived"])] if rec.get("archived") else []):
                if os.path.exists(src):
                    dst = os.path.join(sup, os.path.relpath(src, self.root))
                    os.makedirs(os.path.dirname(dst), exist_ok=True)
                    shutil.move(src, dst)
            rec.update(state="waiting", submits=0, slurm=None)
            rec.pop("archived", None)
            rec["reasons"].append("%s: made again with the kinetic-balance-safe 4c basis (build %s)" % (stamp, build))
            n_dft += 1
        self.db["kb1"] = stamp
        self.save()
        msg = ("kinetic balance: %d 4c DFT jobs of systems beyond Zn made again, %d of their optimizations started "
               "again (contracted 4c bases put the core tens of hartree too low)" % (n_dft, n_ref))
        self.say(msg)
        print(msg)

    def check_blender(self):
        """Is Blender usable by CATRINA? If not the jobs are written with matplotlib images until an upgrade finds
        it (settings.json render.engine stays 'blender')."""
        r = dict(CP.settings(self.root).get("render") or {})
        if r.get("engine") != "blender":
            return True
        exe = os.path.join(self.cfg["catrina_home"], "bin", "catrina-render")
        ok, msg = False, ""
        try:
            p = subprocess.run([exe, "check", "--test"], capture_output=True, text=True, timeout=900)
            ok, msg = p.returncode == 0, (p.stdout + p.stderr).strip()
        except (OSError, subprocess.SubprocessError) as exc:
            msg = str(exc)
        self.db["blender"] = {"ok": ok, "checked": time.strftime("%F %T"), "message": msg[-600:]}
        if ok:
            self.settings["render"] = r
            print("Blender: " + msg.splitlines()[0])
        else:
            self.settings["render"] = dict(r, engine="matplotlib")
            print("Blender NOT available (%s).\n  The jobs keep matplotlib 3D images until it is: install CATRINA "
                  "again (bash CATRINA_v1.0_cluster.sh installs catrina-cluster/blender) and run upgrade again."
                  % (msg.splitlines()[-1] if msg else "no answer"))
        return ok

    def needs_render(self, rec):
        r = self.settings.get("render") or {}
        if rec.get("kind") != "dft" or r.get("engine") != "blender" or not r.get("redo_finished", True):
            return False
        try:
            return json.load(open(os.path.join(self.jdir(self.jid_of(rec)), "job.json"))).get("render_engine") != "blender"
        except (OSError, ValueError, KeyError):
            return rec.get("render_engine") != "blender"

    def jid_of(self, rec):
        for k, v in self.db["jobs"].items():
            if v is rec:
                return k
        raise KeyError("job")

    def send_for_render(self, jid, rec, build):
        self.unarchive(jid, rec)
        if not os.path.isdir(self.jdir(jid)):
            return False
        self.write(jid, rec)
        js, _steps = CP.job_state(self.jdir(jid), self.cfg["max_tries_step"])
        if js != "done":
            rec.update(state="waiting", submits=0)
            rec["render_engine"] = "blender"
            rec["reasons"].append("%s: sent again with build %s for the Blender images, magnetic properties and "
                                  "current film (finished steps kept)" % (time.strftime("%F %T"), build))
            return True
        return False

    def renders(self, build="renders"):
        n = 0
        for jid, rec in self.db["jobs"].items():
            if rec["state"] == "done" and self.needs_render(rec):
                n += bool(self.send_for_render(jid, rec, build))
        self.save()
        return n

    def upgrade(self, build):
        if not self.db.get("kb1"):
            self.kinetic_balance_migration(build)
        blender_ok = self.check_blender()
        q = 0
        for rec in self.db["jobs"].values():
            if rec["state"] == "queued":
                rec["upgrade_pending"] = build
                q += 1
        n = self.retry(build)
        # functionals that a newer build supports: their jobs become available
        sup = CP.support(self.root)
        av = 0
        for rec in self.db["jobs"].values():
            if rec["state"] == "not_available" and rec["kind"] == "dft":
                lev = [l for l in CP.levels() if l[0] == rec["level"]][0]
                if CP.functional_ok(sup, rec["functional"], lev[1]):
                    rec["state"] = "waiting"
                    av += 1
        nr = self.renders(build) if blender_ok else 0
        if nr:
            print("%d finished jobs sent again for their Blender images, magnetic properties and current film only "
                  "(their results stay)" % nr)
        self.db.setdefault("upgrades", []).append({"when": time.strftime("%F %T"), "build": build, "in_slurm": q,
                                                   "failed_resent": n, "now_available": av, "done_render": nr})
        self.save()
        msg = ("upgrade to build %s: %d jobs in Slurm left alone (their failed steps get one new chance), %d failed "
               "jobs sent again, %d jobs that the new build makes available" % (build, q, n, av))
        self.say(msg)
        print(msg)

    def redo_references(self, regex=""):
        """References that fell back to the starting value: the 4c CCSD(T) optimization runs again (failed levels
        forgotten, energies already computed kept); the DFT jobs go on at the current geometry as provisional ones."""
        n = 0
        stamp = time.strftime("%Y%m%d-%H%M%S")
        for s in self.systems():
            name = s["name"]
            if regex and not re.search(regex, name):
                continue
            r = self.db["refs"].get(name, {})
            d = os.path.join(self.root, "references", name)
            p = os.path.join(d, "reference.json")
            ref = json.load(open(p)) if os.path.exists(p) else r.get("reference") or {}
            if not ref.get("fallback"):
                continue
            for f in ("reference.json", "levels.json"):
                if os.path.exists(os.path.join(d, f)):
                    shutil.move(os.path.join(d, f), os.path.join(d, f.replace(".json", ".fallback-%s.json" % stamp)))
            for f in os.listdir(d) if os.path.isdir(d) else []:
                if f.startswith((".tries_", ".fail_", ".done_", ".need_more_memory")) or f == "status.json":
                    os.remove(os.path.join(d, f))
            jid = "references/" + name
            rec = self.db["jobs"].setdefault(jid, {"kind": "ref", "system": name, "functional": "",
                                                   "level": "4c CCSD(T) opt", "slurm": None, "mem": 0, "reasons": [],
                                                   "prio": [0, [x["name"] for x in SY.systems()].index(name)]})
            rec.update(state="waiting", submits=0, slurm=None)
            rec["reasons"].append("%s: optimization sent again (its reference was the starting value)" % stamp)
            prov = CP.provisional_reference(self.root, name)
            if r.get("state") == "ready":
                prov["q"] = (r.get("reference") or {}).get("q", prov["q"])
            self.db["refs"][name] = {"state": "ready", "provisional": True, "reference": prov,
                                     "when": time.strftime("%F %T")}
            self.say("%s: 4c CCSD(T) optimization sent again; its DFT jobs go on at the current geometry" % name)
            n += 1
        self.save()
        print("%d systems: their reference optimization runs again" % n)

    def plan(self):
        st = self.settings
        n_f = len(FN.functionals())
        n_l = len(CP.levels())
        n_s = len(self.systems())
        print("systems %d x functionals %d (100 + 20 with dispersion) x Hamiltonians %d = %d jobs" % (
            n_s, n_f, n_l, n_s * n_f * n_l))
        print("every job: %d bases x %d points = %d Kohn-Sham calculations with charges (7 schemes), QTAIM, "
              "bond analysis, planes and cubes" % (len(st["bases"]), len(st["stretches"]),
                                                    len(st["bases"]) * len(st["stretches"])))


def _hold_lock(root, wait=900):
    """The lock of the checks, for commands that change the job list (retry, upgrade, redo-references): they
    wait for a running check instead of writing over it."""
    lock = os.path.join(root, "state", "cycle.lock")
    t0 = time.time()
    while True:
        try:
            os.mkdir(lock)
            return lock
        except FileExistsError:
            if time.time() - os.path.getmtime(lock) > 3600:
                shutil.rmtree(lock, ignore_errors=True)
            elif time.time() - t0 > wait:
                raise SystemExit("a check has held the lock for %d s: try again later" % wait)
            time.sleep(5)


def main(argv):
    if len(argv) < 3:
        print(__doc__)
        return 1
    if argv[1] in ("retry", "upgrade", "redo-references", "renders"):
        lock = _hold_lock(argv[2])
        try:
            return _main(argv)
        finally:
            shutil.rmtree(lock, ignore_errors=True)
    return _main(argv)


def _main(argv):
    c = Ctl(argv[2])
    if argv[1] == "cycle":
        lock = os.path.join(c.st_dir, "cycle.lock")
        try:
            os.mkdir(lock)
        except FileExistsError:
            if time.time() - os.path.getmtime(lock) < 3600:
                return 0                                  # another check is running (keeper or login loop)
            shutil.rmtree(lock, ignore_errors=True)
            os.mkdir(lock)
        try:
            open(os.path.join(c.st_dir, "heartbeat"), "w").write(time.strftime("%F %T"))
            if os.path.exists(os.path.join(c.st_dir, "STOPPED")):
                return 0
            try:
                c.cycle()
            except Exception as exc:
                import traceback
                c.say("check error: %s: %s\n%s" % (type(exc).__name__, exc, traceback.format_exc()))
        finally:
            shutil.rmtree(lock, ignore_errors=True)
        return 0
    if argv[1] == "report":
        c.report()
        return 0
    if argv[1] == "retry":
        print("%d failed jobs will be sent again" % c.retry())
        return 0
    if argv[1] == "upgrade":
        c.upgrade(argv[3] if len(argv) > 3 else "?")
        return 0
    if argv[1] == "plan":
        c.plan()
        return 0
    if argv[1] == "check-blender":
        ok = c.check_blender()
        c.save()
        return 0 if ok else 1
    if argv[1] == "renders":
        if not c.check_blender():
            c.save()
            return 1
        print("%d finished jobs sent again for their Blender images" % c.renders())
        return 0
    if argv[1] == "redo-references":
        c.redo_references(argv[3] if len(argv) > 3 else "")
        return 0
    print(__doc__)
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
