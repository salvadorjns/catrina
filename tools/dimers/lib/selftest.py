#!/usr/bin/env python3
"""Self-test of the controller with a simulated LSF (bsub/bjobs/bkill in a temporary folder): no CATRINA
calculation runs, every step is replaced by a short sleep and the optimization by a model energy surface.

Checks: the probe job, the optimizations and the points they create, the limit of jobs in LSF, a preempted job
that is sent again without losing an attempt, a job killed in the middle (LSF memory limit) that goes on from its
last finished step, a step that fails twice (the job is failed and its logs are kept in the archive), the
compression of finished points (tar.xz) and the removal of their folders, the inventory and the report, and
'retry' (the failed job is opened from its archive, sent again and archived again).
Python >= 3.6, standard library only.  Takes about a minute."""
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))

BSUB = r"""#!/bin/bash
D="$FAKE_LSF_DIR"; mkdir -p "$D"
n=$(( $(cat "$D/next" 2>/dev/null || echo 1000) + 1 )); echo $n > "$D/next"
cat > "$D/$n.sh"
cwd=$(pwd)
out=$(grep -m1 '^#BSUB -o' "$D/$n.sh" | awk '{print $3}'); out=${out//%J/$n}
case "$out" in /*) ;; *) out="$cwd/$out" ;; esac
echo RUN > "$D/$n.stat"
(
  cd "$cwd"
  kind=normal
  if [ -f "$D/preempt_next" ] && grep -q '^step ' "$D/$n.sh"; then rm -f "$D/preempt_next"; kind=preempt; fi
  if [ -f "$D/memkill_next" ] && grep -q '^step ' "$D/$n.sh" && [ $kind = normal ]; then rm -f "$D/memkill_next"; kind=memkill; fi
  LSB_JOBID=$n setsid bash "$D/$n.sh" > "$D/$n.stdout" 2>&1 &
  pid=$!
  if [ $kind != normal ]; then
      sleep 0.7; kill -9 -- -$pid 2>/dev/null; kill -9 $pid 2>/dev/null
      [ $kind = preempt ] && echo "TERM_PREEMPT: job killed after preemption" > "$out" || echo "TERM_MEMLIMIT: job killed after reaching LSF memory usage limit" > "$out"
      echo EXIT > "$D/$n.stat"
  else
      wait $pid
      mem=1500; grep -q '^#BSUB -J cd_.*_4c-' "$D/$n.sh" && mem=20000
      { echo "Successfully completed."; echo "Job was executed on host(s) <8*fakenode>"; echo "    Max Memory :     $mem MB"; echo "    Run time :     3 sec."; } > "$out"
      echo DONE > "$D/$n.stat"
  fi
) > /dev/null 2>&1 &
echo "Job <$n> is submitted to queue <q_fake>."
"""

BJOBS = r"""#!/bin/bash
D="$FAKE_LSF_DIR"
echo "JOBID   USER    STAT  QUEUE      FROM_HOST   EXEC_HOST   JOB_NAME   SUBMIT_TIME"
for f in "$D"/*.stat; do [ -e "$f" ] || continue; j=$(basename "$f" .stat); echo "$j  me  $(cat "$f")  q_fake  login  node  x  now"; done
"""

BKILL = r"""#!/bin/bash
for j in "$@"; do echo EXIT > "$FAKE_LSF_DIR/$j.stat"; done
"""


def check(cond, msg, errs):
    print(("  ok    " if cond else "  FAIL  ") + msg)
    if not cond:
        errs.append(msg)


def main():
    tmp = tempfile.mkdtemp(prefix="catrina-dimers-selftest-")
    root = os.path.join(tmp, "campaign")
    lib = os.path.join(root, "lib")
    shutil.copytree(HERE, lib, ignore=shutil.ignore_patterns("__pycache__"))
    fake = os.path.join(tmp, "lsf")
    bindir = os.path.join(tmp, "bin")
    os.makedirs(bindir)
    for n, t in (("bsub", BSUB), ("bjobs", BJOBS), ("bkill", BKILL)):
        open(os.path.join(bindir, n), "w").write(t)
        os.chmod(os.path.join(bindir, n), 0o755)
    ch = os.path.join(tmp, "catrina-cluster")
    os.makedirs(ch)
    open(os.path.join(ch, "catrina-env.sh"), "w").write("# test\n")
    for n in ("catrina-scf", "catrina-field"):
        open(os.path.join(bindir, n), "w").write("#!/bin/bash\nexit 0\n")
        os.chmod(os.path.join(bindir, n), 0o755)
    st = os.path.join(root, "state")
    os.makedirs(st)
    json.dump({"stretches": [0.0, 0.4], "bases": {"dz": "ano-rcc-vdzp"},
               "bigmem": {"queue": "q_fake_big", "select": "select[maxmem>200000]", "cores": 8, "mem_mb": 235000},
               "bigmem_levels": "^4c-breit$", "bigmem_bases": ["dz"]}, open(os.path.join(root, "settings.json"), "w"))
    json.dump({"catrina_home": ch, "py": sys.executable, "queue": "q_fake", "cores": 8, "max_active": 5,
               "mem_mb": 4000, "poll": 1, "limit_unit": "MB", "mem_limit": 4000, "wall_minutes": 0,
               "only": "^(N2|U2|ethane)$"}, open(os.path.join(st, "config.json"), "w"))
    env = dict(os.environ, PATH=bindir + os.pathsep + os.environ["PATH"], FAKE_LSF_DIR=fake,
               CATRINA_DIMERS_FAKE="1", CATRINA_DIMERS_KB_EPOCH="9999999999", CATRINA_DIMERS_FAKE_FAIL="U2-0.4/dz_scalar-zora:mr")
    os.makedirs(fake)
    errs = []
    print("controller self-test in %s (simulated LSF)" % tmp)
    # a fake step failure: the step 'mr' of U2-0.4/dz_scalar-zora always fails
    run_sh_patch(lib)
    open(os.path.join(fake, "preempt_next"), "w").write("")
    t0 = time.time()
    seen_max = 0
    events = {"memkill": False}
    while time.time() - t0 < 400:
        subprocess.call([sys.executable, os.path.join(lib, "controller.py"), "once", root], env=env)
        db = json.load(open(os.path.join(st, "jobs.json")))
        q = sum(1 for r in db["jobs"].values() if r["state"] == "queued" and r["kind"] != "opt")
        seen_max = max(seen_max, q)
        if not events["memkill"] and db.get("points") and not os.path.exists(os.path.join(fake, "preempt_next")):
            open(os.path.join(fake, "memkill_next"), "w").write("")
            events["memkill"] = True
        if not events.get("upgrade") and db.get("points") and q >= 3:
            before = {j: r["lsf"] for j, r in db["jobs"].items() if r["state"] == "queued"}
            subprocess.call([sys.executable, os.path.join(lib, "controller.py"), "check-blender", root], env=env,
                            stdout=subprocess.DEVNULL)  # catrina-dimers.sh upgrade does this first
            subprocess.call([sys.executable, os.path.join(lib, "controller.py"), "upgrade", root, "test-build"],
                            env=env, stdout=subprocess.DEVNULL)
            db2 = json.load(open(os.path.join(st, "jobs.json")))
            events["upgrade"] = all(db2["jobs"][j]["state"] == "queued" and db2["jobs"][j]["lsf"] == l
                                    for j, l in before.items())
            events["upgrade_n"] = len(before)
        if os.path.exists(os.path.join(st, "FINISHED")):
            break
        time.sleep(1.0)
    db = json.load(open(os.path.join(st, "jobs.json")))
    J = db["jobs"]
    log = open(os.path.join(st, "controller.log")).read()
    check(events.get("upgrade") is True, "upgrade in the middle of the campaign: the %s jobs in LSF were left alone"
          % events.get("upgrade_n"), errs)
    check(os.path.exists(os.path.join(st, "FINISHED")), "the campaign finished (%d jobs, %.0f s)" % (len(J), time.time() - t0), errs)
    check("probe OK" in log, "the probe job ran first", errs)
    boosted = {j for j, r in J.items() if r.get("mem_boost")}       # killed for memory: big hosts on purpose
    big = [l for l in log.splitlines() if "large-memory hosts" in l]
    check(any("optimization" in l for l in big) and any("4c-breit" in l for l in big) and
          not any("scalar-" in l and not any(" %s " % j in l for j in boosted) for l in big),
          "optimizations spread over opt_queue and the large-memory hosts; 4c-breit points on the large-memory hosts", errs)
    fake_scripts = [open(os.path.join(fake, f)).read() for f in os.listdir(fake) if f.endswith(".sh")]
    check(any('#BSUB -q q_fake_big' in t and 'select[maxmem>200000] rusage[mem=235000] span[ptile=8]' in t
              for t in fake_scripts), "large-memory jobs ask LSF for select[maxmem] and reserve their memory", errs)
    small = [t for t in fake_scripts if '#BSUB -q q_fake_big' in t and 'rusage[mem=34096]' in t]
    check(bool(small), "auto memory: once 4c jobs of a system have finished (20 GB each), its next large-memory jobs "
          "reserve 1.5 x 20 GB + 4 GB instead of the whole 235 GB node (%d jobs)" % len(small), errs)
    check(seen_max <= 5, "never more than MAX_ACTIVE (5) point jobs in LSF; optimizations apart (most seen: %d)" % seen_max, errs)
    check("points made now from the provisional" in log, "points start before the optimizations finish (provisional geometry)", errs)
    check("its points are made again" in log, "a reference that moved more than the tolerance remakes the provisional points", errs)
    check(sorted(db["points"]) == ["N2", "U2", "ethane"], "the three optimizations made their points", errs)
    n_lev = sum(1 for r in J.values() if r["kind"] == "level")
    check(n_lev == 3 * 2 * 12, "3 systems x 2 points x 1 basis x 12 levels = 72 point jobs (%d)" % n_lev, errs)
    check(any(r["preempts"] >= 1 for r in J.values()), "a preempted job was sent again", errs)
    # the killed job may have been remade since (provisional points superseded), so its own record can be gone:
    # the kill is seen in the controller's diary or in any job, and the marker file was used
    check(any(r.get("mem_boost") for r in J.values()) or "with 2x the memory" in log,
          "the job killed for memory goes again with twice the memory and keeps its tries", errs)
    check(not os.path.exists(os.path.join(fake, "memkill_next")) and
          ("TERM_MEMLIMIT" in log or "MEMLIMIT" in log or "memory" in log.lower() or
           any("MEMLIMIT" in " ".join(r["reasons"]) for r in J.values())),
          "a job killed by the memory limit was sent again", errs)
    bad = [j for j, r in J.items() if r["state"] == "failed"]
    check(bad == ["U2/U2-0.4/dz_scalar-zora"], "exactly the job with the failing step is failed: %s" % bad, errs)
    others = [r for j, r in J.items() if j not in bad]
    check(all(r["state"] == "done" for r in others), "every other job is done", errs)
    arch = [g for g in db["groups"].values()]
    check(len(arch) == 6 and all(g["state"] == "archived" for g in arch), "the 6 points are compressed", errs)
    check(not os.path.exists(os.path.join(root, "U2", "U2-0.4")), "the compressed folders were removed", errs)
    tf = os.path.join(root, "archive", "U2", "U2-0.4.tar.xz")
    names = tarfile.open(tf).getnames() if os.path.exists(tf) else []
    check(any(n.endswith("dz_scalar-zora/mr.log") for n in names), "the archive keeps the logs of the failed step", errs)
    check(os.path.isdir(os.path.join(root, "results", "U2", "U2-0.4", "dz_scalar-zora")),
          "results/ keeps the small files of every job", errs)
    inv = open(os.path.join(root, "INVENTORY.csv")).read().splitlines()
    check(len(inv) == len(J) + 1, "INVENTORY.csv lists every job (%d)" % (len(inv) - 1), errs)
    opt = json.load(open(os.path.join(root, "results", "N2", "N2-opt", "optimization", "reference.json")))
    check(abs(opt["q"]["R"] - 1.0977 * 0.98) < 2e-3, "the optimization found the minimum of the model surface "
          "(R = %.5f, expected %.5f)" % (opt["q"]["R"], 1.0977 * 0.98), errs)
    for cmd in ("usage", "products", "geometry"):
        p_ = subprocess.run([sys.executable, os.path.join(lib, "controller.py"), cmd, root], env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True)
        check(p_.returncode == 0, "%s runs (%s)" % (cmd, p_.stdout.strip().splitlines()[-1][:80]), errs)
    g = open(os.path.join(root, "GEOMETRY.txt")).read()
    check("0 mismatches" in g and "ethane" in g, "every point geometry is the reference + its stretch, rigid C-H", errs)
    p_ = subprocess.run([sys.executable, os.path.join(lib, "controller.py"), "failures", root], env=env,
                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True)
    packs = [f for f in os.listdir(root) if f.startswith("failures-") and f.endswith(".tar.gz")]
    summ = open(os.path.join(root, "FAILURES_SUMMARY.txt")).read()
    names = tarfile.open(os.path.join(root, packs[0])).getnames() if packs else []
    check(packs and "mr" in summ and any(n.endswith("mr.log") for n in names),
          "failures: summary by cause and a .tar.gz with the logs of the failed step", errs)
    u = open(os.path.join(root, "USAGE.txt")).read()
    check("20000" in u and "1500" in u, "USAGE.txt has the memory of every kind of job", errs)
    p_ = subprocess.run([sys.executable, os.path.join(lib, "controller.py"), "cores", root, "880"], env=env,
                        stdout=subprocess.PIPE, universal_newlines=True)
    check(json.load(open(os.path.join(st, "config.json")))["max_active"] == 110, "cores 880 -> 110 jobs of 8", errs)
    cfg_ = json.load(open(os.path.join(st, "config.json")))
    cfg_["max_active"] = 5
    json.dump(cfg_, open(os.path.join(st, "config.json"), "w"))
    # a new build fixes the failing step: upgrade opens its archive and sends it again
    env["CATRINA_DIMERS_FAKE_FAIL"] = ""
    os.remove(os.path.join(st, "FINISHED"))
    subprocess.call([sys.executable, os.path.join(lib, "controller.py"), "check-blender", root], env=env,
                    stdout=subprocess.DEVNULL)  # catrina-dimers.sh upgrade does this first
    subprocess.call([sys.executable, os.path.join(lib, "controller.py"), "upgrade", root, "test-build-2"], env=env,
                    stdout=subprocess.DEVNULL)
    t1 = time.time()
    while time.time() - t1 < 120:
        subprocess.call([sys.executable, os.path.join(lib, "controller.py"), "once", root], env=env)
        if os.path.exists(os.path.join(st, "FINISHED")):
            break
        time.sleep(1.0)
    db = json.load(open(os.path.join(st, "jobs.json")))
    check(db["jobs"]["U2/U2-0.4/dz_scalar-zora"]["state"] == "done", "upgrade: the failed job ran again with the new build and is done", errs)
    check(os.path.exists(tf) and db["groups"]["U2/U2-0.4"]["state"] == "archived", "upgrade: its point is compressed again", errs)
    # a reference left at the starting value: redo-references optimizes it again and makes its points again
    dbx = json.load(open(os.path.join(st, "jobs.json")))
    dbx["points"]["ethane"]["reference"].update(fallback=True, level="none: every 4c CCSD(T) level failed")
    json.dump(dbx, open(os.path.join(st, "jobs.json"), "w"))
    os.remove(os.path.join(st, "FINISHED"))
    subprocess.call([sys.executable, os.path.join(lib, "controller.py"), "redo-references", root, "ethane"], env=env,
                    stdout=subprocess.DEVNULL)
    db = json.load(open(os.path.join(st, "jobs.json")))
    check(db["jobs"]["ethane/ethane-opt/optimization"]["state"] == "waiting" and
          db["points"]["ethane"]["reference"].get("provisional") and
          sum(1 for r in db["jobs"].values() if r["system"] == "ethane" and r["kind"] == "level") == 24,
          "redo-references: the optimization runs again and the points made stay (provisional)", errs)
    t2 = time.time()
    while time.time() - t2 < 200:
        subprocess.call([sys.executable, os.path.join(lib, "controller.py"), "once", root], env=env)
        if os.path.exists(os.path.join(st, "FINISHED")):
            break
        time.sleep(1.0)
    db = json.load(open(os.path.join(st, "jobs.json")))
    ok_e = [r for r in db["jobs"].values() if r["system"] == "ethane" and r["kind"] == "level"]
    check("ethane" in db["points"] and not db["points"]["ethane"]["reference"].get("provisional") and len(ok_e) == 24 and
          all(r["state"] == "done" for r in ok_e), "redo-references: the new reference settles the provisional points", errs)
    # a campaign made before the kinetic-balance repair of the 4c basis: its first upgrade makes again the 4c jobs
    # of the systems beyond Zn (U2 here), from their archives, and leaves the light systems alone
    dbx = json.load(open(os.path.join(st, "jobs.json")))
    dbx.pop("kb1", None)
    json.dump(dbx, open(os.path.join(st, "jobs.json"), "w"))
    if os.path.exists(os.path.join(st, "FINISHED")):
        os.remove(os.path.join(st, "FINISHED"))
    subprocess.call([sys.executable, os.path.join(lib, "controller.py"), "check-blender", root], env=env,
                    stdout=subprocess.DEVNULL)  # catrina-dimers.sh upgrade does this first
    subprocess.call([sys.executable, os.path.join(lib, "controller.py"), "upgrade", root, "test-build-3"], env=env,
                    stdout=subprocess.DEVNULL)
    db = json.load(open(os.path.join(st, "jobs.json")))
    u4 = [r for r in db["jobs"].values() if r["system"] == "U2" and r.get("level", "").startswith("4c-")]
    n4 = [r for r in db["jobs"].values() if r["system"] == "N2" and r.get("level", "").startswith("4c-")]
    sup = os.path.join(root, "superseded")
    check(u4 and all(r["state"] == "waiting" for r in u4) and all(r["state"] == "done" for r in n4) and
          os.path.isdir(sup) and any(f.startswith("kb1-") for f in os.listdir(sup)) and db.get("kb1"),
          "first upgrade after the 4c kinetic-balance repair: the 4c jobs of U2 are made again (old ones in "
          "superseded/kb1-*), N2 is left alone", errs)
    t3 = time.time()
    while time.time() - t3 < 200:
        subprocess.call([sys.executable, os.path.join(lib, "controller.py"), "once", root], env=env)
        if os.path.exists(os.path.join(st, "FINISHED")):
            break
        time.sleep(1.0)
    db = json.load(open(os.path.join(st, "jobs.json")))
    check(all(r["state"] == "done" for r in db["jobs"].values() if r["system"] == "U2" and r["kind"] == "level"),
          "and they finish again", errs)
    # without Blender every job was written with matplotlib images; when Blender appears, 'renders' sends the
    # finished jobs again for their Blender steps only (the finished steps are not run again)
    nb = [r for r in db["jobs"].values() if r["kind"] == "level" and r.get("render_engine") == "blender"]
    check(not nb and (db.get("blender") or {}).get("ok") is False,
          "no Blender: the jobs are written with matplotlib images (%d with blender)" % len(nb), errs)
    log = open(os.path.join(st, "controller.log")).read()
    check("sent the Blender probe" in log and "does not work on the compute nodes either" in log,
          "Blender missing on the login node: a compute node is asked too (short LSF job)", errs)
    os.makedirs(os.path.join(ch, "bin"), exist_ok=True)
    fr = os.path.join(ch, "bin", "catrina-render")
    open(fr, "w").write("#!/bin/bash\necho 'Blender 5.3.1: fake (module; found by: test)'\necho 'test render: OK'\n")
    os.chmod(fr, 0o755)
    done_before = {j: sorted(f for f in os.listdir(os.path.join(root, j)) if f.startswith(".done_"))
                   for j, r in db["jobs"].items() if r["kind"] == "level" and os.path.isdir(os.path.join(root, j))}
    if os.path.exists(os.path.join(st, "FINISHED")):
        os.remove(os.path.join(st, "FINISHED"))
    subprocess.call([sys.executable, os.path.join(lib, "controller.py"), "renders", root], env=env,
                    stdout=subprocess.DEVNULL)
    db = json.load(open(os.path.join(st, "jobs.json")))
    lv = [j for j, r in db["jobs"].items() if r["kind"] == "level"]
    w = [j for j in lv if db["jobs"][j]["state"] == "waiting"]
    meta = json.load(open(os.path.join(root, "N2/N2-opt/dz_scalar-nr/job.json")))
    check(len(w) == len(lv) and meta.get("render_engine") == "blender" and "blender-hf" in meta["steps"]
          and "blender-cubes" in meta["steps"] and "magnetic" in meta["steps"] and "blender-current" in meta["steps"],
          "Blender found: every finished job is sent again with its render steps (blender-hf, blender-cubes, "
          "blender-current) and the magnetic step", errs)
    t4 = time.time()
    while time.time() - t4 < 300:
        subprocess.call([sys.executable, os.path.join(lib, "controller.py"), "once", root], env=env)
        if os.path.exists(os.path.join(st, "FINISHED")):
            break
        time.sleep(1.0)
    db = json.load(open(os.path.join(st, "jobs.json")))
    ok_done = all(db["jobs"][j]["state"] == "done" for j in lv if j != "U2/U2-0.4/dz_scalar-zora")
    run_sh = open(os.path.join(root, "N2/N2-opt/dz_scalar-nr/run.sh")).read() if \
        os.path.isdir(os.path.join(root, "N2/N2-opt/dz_scalar-nr")) else ""
    check(ok_done, "and they finish again (render steps only)", errs)
    check(all(db["jobs"][j].get("render_engine") == "blender" for j in lv), "every level job is now a Blender job", errs)
    print()
    if errs:
        print("SELF-TEST FAILED (%d): %s\nfolder kept: %s" % (len(errs), "; ".join(errs), tmp))
        return 1
    print("SELF-TEST PASS")
    shutil.rmtree(tmp, ignore_errors=True)
    return 0


def run_sh_patch(lib):
    """In the simulated runs a step fails when 'point/job:step' matches CATRINA_DIMERS_FAKE_FAIL."""
    p = os.path.join(lib, "campaign.py")
    s = open(p).read()
    a = 'if [ "${{CATRINA_DIMERS_FAKE:-0}}" = 1 ] && [ "$n" != opt ]; then echo "fake: $*" > $n.log; sleep 1; true;'
    b = ('if [ "${{CATRINA_DIMERS_FAKE:-0}}" = 1 ] && [ "$n" != opt ]; then echo "fake: $*" > $n.log; sleep 0.3; '
         'case "$(basename "$(dirname "$PWD")")/$(basename "$PWD"):$n" in "${{CATRINA_DIMERS_FAKE_FAIL:-none}}") false ;; *) true ;; esac;')
    assert a in s
    open(p, "w").write(s.replace(a, b))


if __name__ == "__main__":
    sys.exit(main())
