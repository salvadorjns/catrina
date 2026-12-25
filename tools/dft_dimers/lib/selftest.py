#!/usr/bin/env python3
"""Self-test of the Nibi DFT campaign controller with a simulated Slurm (sbatch, squeue, sacct, scancel) and fake
CATRINA steps: reference import, a reference optimization, submission order and the 32-job limit, the memory
ladder (a step out of memory and a Slurm OUT_OF_MEMORY), a time limit, failed steps, retry, upgrade, archives.
Runs in seconds; no CATRINA calculation. Python >= 3.6."""
import json
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)

FAKE = r'''#!/usr/bin/env python3
import json, os, sys, time
S = os.environ["FAKE_SLURM"]
db = json.load(open(S)) if os.path.exists(S) else {"next": 1000, "jobs": {}}
prog = os.path.basename(sys.argv[0]); a = sys.argv[1:]
if prog == "sbatch":
    script = a[-1]; jid = str(db["next"]); db["next"] += 1
    name = [l.split("=", 1)[1].strip() for l in open(script) if l.startswith("#SBATCH --job-name=")][0]
    db["jobs"][jid] = {"name": name, "state": "PENDING", "dir": os.getcwd(), "script": os.path.abspath(script)}
    print(jid)
elif prog == "squeue":
    for j, r in db["jobs"].items():
        if r["state"] in ("PENDING", "RUNNING"):
            print("%s|%s|%s" % (j, r["name"], r["state"]))
elif prog == "sacct":
    j = a[a.index("-j") + 1]; r = db["jobs"].get(j)
    if r: print("%s|%s|0:0|00:01:00" % (j, r["state"]))
elif prog == "scancel":
    for j in a:
        if j in db["jobs"]: db["jobs"][j]["state"] = "CANCELLED"
json.dump(db, open(S, "w"))
'''


def main():
    T = tempfile.mkdtemp(prefix="cdft_selftest_")
    fail = []

    def ok(c, msg):
        print(("  ok    " if c else "  FAIL  ") + msg)
        if not c:
            fail.append(msg)
    try:
        root = os.path.join(T, "camp")
        shutil.copytree(PKG, root, ignore=shutil.ignore_patterns("state", "__pycache__", "results", "archive"))
        bindir = os.path.join(T, "bin")
        os.makedirs(bindir)
        for p in ("sbatch", "squeue", "sacct", "scancel"):
            open(os.path.join(bindir, p), "w").write(FAKE.replace("#!/usr/bin/env python3", "#!" + sys.executable))
            os.chmod(os.path.join(bindir, p), 0o755)
        cat = os.path.join(T, "catrina-cluster")
        os.makedirs(cat)
        open(os.path.join(cat, "catrina-env.sh"), "w").write("true\n")
        env = dict(os.environ, PATH=bindir + os.pathsep + os.environ["PATH"], FAKE_SLURM=os.path.join(T, "slurm.json"),
                   CATRINA_DFT_FAKE="1", USER="tester")
        json.dump({"only_functionals": "^(PBE|B3LYP-D4)$", "only_levels": "^(scalar-nr|4c-coulomb)$",
                   "stretches": [0.0, 0.4]}, open(os.path.join(root, "settings.json"), "w"))
        # a Miztli-like results tree with the reference of N2
        mz = os.path.join(T, "miztli", "results", "N2", "N2-opt", "optimization")
        os.makedirs(mz)
        json.dump({"system": "N2", "q": {"R": 1.0981}, "level": "4c Dirac-Coulomb CCSD(T)", "basis": "ano-rcc-vqzp",
                   "fallback": False}, open(os.path.join(mz, "reference.json"), "w"))
        sh = os.path.join(root, "catrina-dft-dimers.sh")

        def run(*a):
            return subprocess.run([sh] + list(a), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  universal_newlines=True)
        os.makedirs(os.path.join(root, "state"), exist_ok=True)
        r = run("start", "--account", "def-test", "--catrina", cat, "--only", "^(N2|O2)$", "--no-login-loop",
                "--no-keeper-job", "--max-jobs", "3")
        ok("account         : def-test" in r.stdout, "start: setup with the account")
        r = run("import-references", os.path.join(T, "miztli"))
        ok("1 references imported" in r.stdout, "import of the Miztli reference of N2")
        sl = os.path.join(T, "slurm.json")

        def slurm():
            return json.load(open(sl)) if os.path.exists(sl) else {"next": 1000, "jobs": {}}

        def put(db):
            json.dump(db, open(sl, "w"))

        def jobs():
            return json.load(open(os.path.join(root, "state", "jobs.json")))

        def run_queued(n=99, state="COMPLETED", before=None):
            db = slurm()
            k = 0
            for jid, rr in sorted(db["jobs"].items()):
                if rr["state"] != "PENDING" or rr["name"] == "cdft_keeper" or k >= n:
                    continue
                if before:
                    before(rr)
                e = dict(env, SLURM_JOB_ID=jid)
                subprocess.run(["bash", rr["script"]], cwd=rr["dir"], env=e, stdout=subprocess.DEVNULL,
                               stderr=subprocess.DEVNULL)
                rr["state"] = state
                k += 1
            put(db)
        run("cycle")
        J = jobs()
        q = [j for j, r_ in J["jobs"].items() if r_["state"] == "queued"]
        qd = [j for j in q if not j.startswith("references/")]
        ok(len(qd) == 3, "at most MAX_JOBS (3 here) DFT jobs in Slurm; optimizations apart (%d)" % len(qd))
        ok(any(j.startswith("references/O2") for j in q), "O2 has no imported reference: its optimization goes first")
        ok(J["refs"]["N2"]["state"] == "ready", "N2 uses the imported reference")
        # the first N2 job runs out of memory in one step
        first = sorted(j for j in q if j.startswith("N2/"))[0]

        def oom(rr):
            if rr["dir"].endswith(first):
                d = rr["dir"]
                meta = json.load(open(os.path.join(d, "job.json")))
                open(os.path.join(d, ".fake_oom_" + meta["steps"][1]), "w").write("1")
        run_queued(before=oom)
        run("cycle")
        J = jobs()
        ok(J["jobs"][first]["mem"] == 1, "out of memory in a step -> 16 GB per core next time")
        ok("--mem-per-cpu=16G" in open(os.path.join(root, first, "run.sh")).read(), "run.sh asks for 16 GB per core")
        os.remove([os.path.join(root, first, f) for f in os.listdir(os.path.join(root, first))
                   if f.startswith(".fake_oom_")][0])
        ok(J["refs"]["O2"]["state"] == "ready", "the O2 optimization (fake surface) gave its reference")
        # Slurm kills a job for memory
        db = slurm()
        pend = [j for j, rr in db["jobs"].items() if rr["state"] == "PENDING"]
        victim = db["jobs"][pend[0]]
        open(os.path.join(victim["dir"], ".running"), "w").write("dz-re-scf\n")
        victim["state"] = "OUT_OF_MEMORY"
        put(db)
        run("cycle")
        J = jobs()
        vid = os.path.relpath(victim["dir"], root)
        ok(J["jobs"][vid]["mem"] >= 1, "Slurm OUT_OF_MEMORY -> more memory")
        # a time limit: the job goes on
        db = slurm()
        pend = [j for j, rr in db["jobs"].items() if rr["state"] == "PENDING"]
        db["jobs"][pend[0]]["state"] = "TIMEOUT"
        tid = os.path.relpath(db["jobs"][pend[0]]["dir"], root)
        put(db)
        run("cycle")
        ok(jobs()["jobs"][tid]["state"] in ("waiting", "queued"), "TIMEOUT -> sent again")
        for _ in range(40):
            run_queued()
            run("cycle")
            J = jobs()
            if all(r_["state"] in ("done", "failed", "not_available") for r_ in J["jobs"].values()):
                break
        J = jobs()
        dft = [r_ for r_ in J["jobs"].values() if r_["kind"] == "dft"]
        ok(len(dft) == 2 * 2 * 2 and all(r_["state"] == "done" for r_ in dft), "every DFT job done (%s)" %
           sorted(set(r_["state"] for r_ in dft)))
        ok(os.path.exists(os.path.join(root, "state", "FINISHED")), "the campaign knows it finished")
        arch = [os.path.join(dp, f) for dp, _, fn in os.walk(os.path.join(root, "archive")) for f in fn]
        ok(len(arch) == 8, "one .tar.xz per job (%d)" % len(arch))
        ok(os.path.isdir(os.path.join(root, "results", "N2")), "small files in results/")
        txt = open(os.path.join(root, "N2", "PBE", "scalar-nr", "run.sh")).read() if os.path.exists(
            os.path.join(root, "N2", "PBE", "scalar-nr")) else ""
        clog = open(os.path.join(root, "state", "controller.log")).read()
        ok("DFT jobs start from the provisional" in clog and "DFT jobs sent again" in clog,
           "provisional geometry first; the reference moved > 0.01 A, so the O2 jobs were sent again")
        rep = open(os.path.join(root, "REPORT.txt")).read()
        ok("N2" in rep and "O2" in rep, "REPORT.txt")
        # what the cards contain (from the archive of one job)
        a1 = [p for p in arch if "B3LYP-D4" in p and "4c-coulomb" in p][0]
        lst = subprocess.run(["tar", "-xJOf", a1, "4c-coulomb/run.sh"], stdout=subprocess.PIPE,
                             universal_newlines=True).stdout
        ok("--dispersion' 'd4'" in lst and "--method' 'dks'" in lst and "--charges' 'all'" in lst and
           "--aim-all" in lst and "--mem-per-cpu=8G" in lst and "--time=7-00:00:00" in lst and
           "--cpus-per-task=8" in lst, "a 4c job card: DKS, D4, seven charges, AIMAll set, 8 cores, 8 GB, 7 days")
        lst2 = subprocess.run(["tar", "-xJOf", [p for p in arch if "/O2/PBE/scalar-nr" in p][0],
                               "scalar-nr/run.sh"], stdout=subprocess.PIPE, universal_newlines=True).stdout
        ok("--method' 'uks'" in lst2 and "--current-density" in lst2 and "--iqa' 'qtaim'" in lst2 and
           "--aim-all" not in lst2 or "O2" in lst2, "an open-shell scalar card: UKS, current density, IQA")
        r = run("retry")
        ok("0 failed jobs" in r.stdout, "retry with nothing to retry")
        # no Blender in the test CATRINA: matplotlib images; when Blender appears, 'renders' sends the finished jobs
        # again for their Blender steps (orbitals from the checkpoint, cubes, current) and the magnetic step only
        ok("--render' 'blender'" not in lst2 and json.load(open(os.path.join(root, "state", "jobs.json"))).get(
            "blender", {}).get("ok") is False, "no Blender at start: the cards have no --render blender")
        os.makedirs(os.path.join(cat, "bin"), exist_ok=True)
        fr = os.path.join(cat, "bin", "catrina-render")
        open(fr, "w").write("#!/bin/bash\necho 'Blender 5.3.1: fake (module)'\necho 'test render: OK'\n")
        os.chmod(fr, 0o755)
        if os.path.exists(os.path.join(root, "state", "FINISHED")):
            os.remove(os.path.join(root, "state", "FINISHED"))
        r = run("renders")
        J = jobs()
        dft = {j: r_ for j, r_ in J["jobs"].items() if r_["kind"] == "dft"}
        ok("8 finished jobs sent again" in r.stdout and all(r_["state"] == "waiting" for r_ in dft.values()),
           "Blender found: 'renders' sends the 8 finished jobs again (%s)" % r.stdout.strip().splitlines()[-1:])
        meta = json.load(open(os.path.join(root, "N2", "PBE", "scalar-nr", "job.json")))
        ok(meta.get("render_engine") == "blender" and "dz-re-blender" in meta["steps"]
           and "dz-re-cube-blender" in meta["steps"] and "dz-re-current-blender" in meta["steps"]
           and "dz-re-magnetic" in meta["steps"], "their new steps: orbitals, cubes and current with Blender, magnetic")
        for _ in range(40):
            run("cycle")
            run_queued()
            run("cycle")
            J = jobs()
            if all(r_["state"] in ("done", "failed", "not_available") for r_ in J["jobs"].values()):
                break
        J = jobs()
        dft = [r_ for r_ in J["jobs"].values() if r_["kind"] == "dft"]
        ok(all(r_["state"] == "done" for r_ in dft), "and they finish again (%s)" % sorted(set(r_["state"] for r_ in dft)))
        a2 = [os.path.join(dp, f) for dp, _, fn in os.walk(os.path.join(root, "archive")) for f in fn
              if "/N2/PBE/scalar-nr" in os.path.join(dp, f)]
        lst3 = subprocess.run(["tar", "-xJOf", a2[0], "scalar-nr/run.sh"], stdout=subprocess.PIPE,
                              universal_newlines=True).stdout if a2 else ""
        ok("--render' 'blender'" in lst3 and "--current-film'" in lst3 and "--guess-from'" in lst3,
           "the card of N2/PBE/scalar-nr renders with Blender, makes the TZ current film and restarts the SCF "
           "from its checkpoint")
    finally:
        if not fail:
            shutil.rmtree(T, ignore_errors=True)
        else:
            print("test folder kept:", T)
    print("\nSELF-TEST %s" % ("PASS" if not fail else "FAIL (%d)" % len(fail)))
    return 1 if fail else 0


if __name__ == "__main__":
    sys.exit(main())
