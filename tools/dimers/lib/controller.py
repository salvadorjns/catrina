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

    def pick_target(self, jid, rec):
        """Optimizations: opt_queue or the large-memory hosts, whichever has fewer of ours waiting. Points: the
        high-level ones on the large-memory hosts. The job script is written again for the target chosen."""
        st = self.settings
        if not (st.get("bigmem") or {}).get("queue"):
            return
        sysd = CP.sysdict(rec["system"])
        if rec["kind"] == "opt":
            pend = {"opt": 0, "bigmem": 0}
            for r in self.db["jobs"].values():
                if r["state"] == "queued" and self.bj.get(r.get("lsf"), "PEND") == "PEND" and \
                        r.get("target", "opt" if r["kind"] == "opt" else "points") in pend:
                    pend[r.get("target", "opt")] += 1
            # opt_queue (q_16p_256g: two jobs at a time on Miztli) gets one waiting optimization at most; the rest
            # wait for the large-memory hosts of q_residual, which are many more
            t = "opt" if st.get("opt_queue") and pend["opt"] == 0 else "bigmem"
            CP.write_opt_job(self.root, self.cfg, sysd, target=t)
        else:
            lev = [l for l in CP.levels() if l[0] == rec["level"]]
            if not lev or rec.get("basis") not in st["bases"]:
                return
            t = CP.level_target(st, rec["basis"], rec["level"])
            if t == rec.get("target", "points"):
                return
            CP.write_level_job(self.root, self.cfg, st, sysd, rec["point"], rec["basis"], lev[0], target=t)
            rec["render_engine"] = (st.get("render") or {}).get("engine", "matplotlib")
        rec["target"] = t

    def submit(self, jid, rec):
        bad = build_mismatch(self.root)
        if bad:
            if not getattr(self, "_build_said", False):
                self.say("nothing sent: CATRINA-cluster is build %s, this campaign needs %s (update CATRINA-cluster, "
                         "then upgrade)" % (bad, open(os.path.join(self.root, "BUILD")).read().strip()))
                self._build_said = True
            return False
        d = self.jdir(jid)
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
        if why == "TERM_PREEMPT":
            rec["preempts"] += 1
            if os.path.exists(running):            # the step that was preempted does not lose an attempt
                n = open(running).read().strip()
                tp = os.path.join(d, ".tries_" + n)
                if os.path.exists(tp):
                    t = int(open(tp).read().strip() or 1)
                    open(tp, "w").write("%d\n" % max(0, t - 1))
            rec["submits"] -= 1
        if os.path.exists(running):
            n = open(running).read().strip()
            if why and why != "TERM_PREEMPT":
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
        lines = ["CATRINA bond formation/breaking campaign - %s" % time.strftime("%F %T"),
                 "folder %s, queue %s, %s cores and %s MB per job, at most %s jobs at a time" % (
                     self.root, self.cfg["queue"], self.cfg["cores"], self.cfg["mem_mb"], self.cfg["max_active"]), "",
                 "jobs: %d known  " % len(self.db["jobs"]) + "  ".join("%s %d" % kv for kv in sorted(cnt.items())),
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
                if ref.get("provisional"):
                    opt = [r for r in js if r["kind"] == "opt"]
                    tag = "(provisional; opt %s)" % (opt[0]["state"] if opt else "?")
                elif ref.get("fallback"):
                    tag = "(start value)"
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
        self.bjobs()
        now = time.time()
        active = 0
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
        if self.probe():
            todo = sorted((r["prio"], j) for j, r in self.db["jobs"].items() if r["state"] == "waiting")
            for _, jid in todo:
                opt = self.db["jobs"][jid]["kind"] == "opt"
                if active >= int(self.cfg["max_active"]) and not opt:
                    continue                          # optimizations go to their own queue and do not count
                if self.submit(jid, self.db["jobs"][jid]):
                    active += 0 if opt else 1
                elif self.db["jobs"][jid]["state"] == "waiting":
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

    def failures(self, out=None, lines=60):
        """FAILURES.txt: for every failed job, the reason and the last lines of the output (.log/.err) of each
        failed step, read from the job folder or, if it is compressed, from its archive."""
        out = out or os.path.join(self.root, "FAILURES.txt")
        L = ["failed jobs of the campaign, %s" % time.strftime("%F %T"), ""]
        import tarfile
        for jid, rec in sorted(self.db["jobs"].items()):
            if rec["state"] != "failed":
                continue
            L += ["=" * 100, jid, "  " + (rec["reasons"][-1] if rec.get("reasons") else "")]
            d = self.jdir(jid)
            files = {}
            if os.path.isdir(d):
                bad = [f[len(".fail_"):] for f in os.listdir(d) if f.startswith(".fail_")]
                for n in bad:
                    for ext in (".err", ".log"):
                        p = os.path.join(d, n + ext)
                        if os.path.exists(p):
                            files[n + ext] = open(p, errors="replace").read().splitlines()[-lines:]
            elif rec.get("archived") and os.path.exists(os.path.join(self.root, rec["archived"])):
                try:
                    with tarfile.open(os.path.join(self.root, rec["archived"])) as tf:
                        pre = os.path.relpath(d, os.path.dirname(os.path.join(self.root, rec["group"])))
                        names = tf.getnames()
                        bad = [os.path.basename(x)[len(".fail_"):] for x in names
                               if x.startswith(pre + "/.fail_")]
                        for n in bad:
                            for ext in (".err", ".log"):
                                m = pre + "/" + n + ext
                                if m in names:
                                    files[n + ext] = tf.extractfile(m).read().decode(errors="replace").splitlines()[-lines:]
                except Exception as exc:
                    L.append("  (archive not readable: %s)" % exc)
            for name, txt in sorted(files.items()):
                L += ["  --- %s (last %d lines)" % (name, lines)] + ["    " + x for x in txt]
            L.append("")
        open(out, "w").write("\n".join(L) + "\n")
        print("%s written" % out)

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
        n_lev = n_opt = 0
        for jid, rec in self.db["jobs"].items():
            sysd = CP.sysdict(rec["system"])
            if not CP.kb_tag(sysd):
                continue
            if rec["kind"] == "opt":
                if rec["state"] == "queued" and rec.get("lsf"):
                    subprocess.run(["bkill", str(rec["lsf"])], stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
                    rec.update(state="waiting", submits=0, refused=0)
                    rec["reasons"].append("%s: optimization started again with the kinetic-balance-safe 4c basis "
                                          "(build %s)" % (stamp, build))
                    n_opt += 1
                continue
            if not str(rec.get("level", "")).startswith("4c-") or rec["state"] == "waiting":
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
        self.check_blender()
        cnt = {"in_lsf": 0, "failed_resent": 0, "waiting_rewritten": 0, "done_kept": 0, "done_render": 0}
        for jid, rec in self.db["jobs"].items():
            st = rec["state"]
            if st == "queued":
                rec["upgrade_pending"] = build
                cnt["in_lsf"] += 1
            elif st == "failed":
                self.unarchive(rec)
                self.reset_failed_steps(jid, rec)
                self.regenerate(jid, rec)
                rec.update(state="waiting", submits=0, refused=0)
                rec["reasons"].append("%s: sent again with CATRINA build %s (upgrade)" % (time.strftime("%F %T"), build))
                cnt["failed_resent"] += 1
            elif st == "waiting":
                if os.path.isdir(self.jdir(jid)):
                    self.regenerate(jid, rec)
                cnt["waiting_rewritten"] += 1
            elif self.needs_render(rec):
                self.send_for_render(jid, rec, build)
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
        """Is Blender usable by CATRINA-cluster? If not the jobs are written with matplotlib images until an
        upgrade finds it (settings.json render.engine stays 'blender')."""
        r = dict(CP.settings(self.root).get("render") or {})        # what settings.json asks for
        if r.get("engine") != "blender":
            return True
        exe = os.path.join(self.cfg["catrina_home"], "bin", "catrina-render")
        ok = False
        try:
            p = subprocess.run([exe, "check", "--test"], capture_output=True, text=True, timeout=900)
            ok = p.returncode == 0
            msg = (p.stdout + p.stderr).strip()
        except (OSError, subprocess.SubprocessError) as exc:
            msg = str(exc)
        self.db["blender"] = {"ok": ok, "checked": time.strftime("%F %T"), "message": msg[-600:]}
        if ok:
            print("Blender: " + msg.splitlines()[0])
            self.settings["render"] = r
        else:
            print("Blender NOT available (%s).\n  The jobs keep matplotlib 3D images until it is: install CATRINA-cluster "
                  "again (bash CATRINA_v1.0_cluster.sh installs catrina-cluster/blender) and run upgrade again."
                  % msg.splitlines()[-1] if msg else "no answer")
            self.settings["render"] = dict(r, engine="matplotlib")
        return ok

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

    def retry(self):
        n = 0
        for jid, rec in self.db["jobs"].items():
            if rec["state"] != "failed":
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
        signal.signal(signal.SIGTERM, lambda *a: (c.say("controller stopped (signal)"), sys.exit(0)))
        signal.signal(signal.SIGHUP, signal.SIG_IGN)
    while True:
        open(hb, "w").write(me)
        if os.path.exists(os.path.join(st, "STOPPED")):
            c.say("controller stopped (catrina-dimers.sh stop)")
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
        Ctl(argv[2]).retry()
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
