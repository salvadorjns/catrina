#!/usr/bin/env python3
"""Build the CATRINA self-test packages (test-catrina.zip, test-catrina-pbh4.zip).

The cases are data: every set is a folder of input cards, tools/selftest_sets/<set>_cards/<id>/card.cin (plus the
files a card reads, e.g. a .xyz), and a manifest, tools/selftest_sets/<set>_manifest.json, with one entry per case:

    {"id": ..., "cat": "11 Correlation", "title": ..., "expect": [regex, ...],   # must be in card.log
     "reference": -76.02675931,          # final energy (Eh) of the same card computed when the set was built
     "error": "(?i)active space",        # the case must be REFUSED with this message (category 18/19)
     "gap": "(?i)NEVPT2 is available"}   # a combination CATRINA does not do yet: passes when refused like this

Cases for new features live in tools/selftest_cases_new.py (NEW_CASES[set] = list of (case, card text)) and are
merged by ``--add-new``. The controller and the checks (tools/selftest: self-test.sh, daemon.sh, mkjob.py,
check.py, report.py) are copied unchanged into the package.

    python tools/make_selftest.py --set water --zip                 # dist/test-catrina.zip
    python tools/make_selftest.py --set pbh4 --zip                  # dist/test-catrina-pbh4.zip
    python tools/make_selftest.py --set water --check               # every card passes catrina-job --check
    python tools/make_selftest.py --set water --refs [--only RE] [--jobs 2] [--timeout 1800]
                                  # run the cards here and store their final energies as references
    python tools/make_selftest.py --set water --add-new             # merge the cases of selftest_cases_new.py
    python tools/make_selftest.py --set water --list

History: the original generator (written 14-16 Dec 2026, which built the cards from Python tables) was lost with
the build machine; the packages it produced were recovered from the zips sent to Miztli and are now the source.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import datetime as _dt
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SETS = REPO / "tools" / "selftest_sets"
CTRL = REPO / "tools" / "selftest"
SET_INFO = {
    "water": {"package": "test-catrina", "molecule": "water",
              "headline": "water (the cation for open shells, benzene for aromaticity)"},
    "sbh3": {"package": "test-catrina-sbh3-nibi", "molecule": "SbH3, SbH3+ and SbH",
             "headline": "stibine SbH3, its cation and SbH: every calculation of CATRINA, on Nibi (Slurm)",
             "scheduler": "slurm"},
    "pbh4": {"package": "test-catrina-pbh4", "molecule": "PbH4 and the PbH radical: a heavy atom",
             "headline": "PbH4 and the PbH radical: a heavy atom"},
}
ENERGY_RE = [re.compile(r"FINAL (?:CORRELATED |SINGLE POINT )?ENERGY[^-\d]*(-?\d+\.\d+)"),
             re.compile(r"step\s+\d+\s+.*E =\s*(-?\d+\.\d+)\s*Eh")]


def build_id():
    try:
        sys.path.insert(0, str(REPO / "src"))
        from catrina import _build
        return _build.build().split()[0]
    except Exception:
        try:
            return subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], capture_output=True,
                                  text=True).stdout.strip() or "unknown"
        except Exception:
            return "unknown"


def load(set_):
    man = json.loads((SETS / f"{set_}_manifest.json").read_text())
    cards = SETS / f"{set_}_cards"
    return man, cards


def save(set_, man):
    (SETS / f"{set_}_manifest.json").write_text(json.dumps(man, indent=1) + "\n")


def validate(man, cards):
    """Every case has a card, ids are unique and the regexes compile. Returns a list of problems."""
    probs, seen = [], set()
    for c in man["cases"]:
        cid = c["id"]
        if cid in seen:
            probs.append(f"duplicate id {cid}")
        seen.add(cid)
        if not (cards / cid / "card.cin").is_file():
            probs.append(f"{cid}: no card.cin")
        for key in ("error", "gap"):
            if c.get(key):
                try:
                    re.compile(c[key])
                except re.error as exc:
                    probs.append(f"{cid}: bad {key} regex: {exc}")
        for e in c.get("expect", []):
            try:
                re.compile(e)
            except re.error as exc:
                probs.append(f"{cid}: bad expect regex {e!r}: {exc}")
        if not c.get("cat") or not c.get("title"):
            probs.append(f"{cid}: missing cat/title")
    for d in cards.iterdir():
        if d.is_dir() and d.name not in seen:
            probs.append(f"card folder {d.name} has no manifest entry")
    return probs


def check_cards(man, cards, only=None):
    """catrina-job --check on every card (errors cases must be rejected at check time or at run time)."""
    bad, n = [], 0
    for c in man["cases"]:
        if only and not re.search(only, c["id"]):
            continue
        n += 1
        if (c.get("cmd") and "run.sh" in c["cmd"]) or c.get("check") is False:
            continue                                  # a script of several programs: checked when it runs
        with tempfile.TemporaryDirectory() as td:
            shutil.copytree(cards / c["id"], td, dirs_exist_ok=True)
            r = subprocess.run([sys.executable, "-m", "catrina.inputfile", "card.cin", "--check"], cwd=td,
                               capture_output=True, text=True, timeout=300,
                               env={**os.environ, "PYTHONPATH": str(REPO / "src")})
        ok = r.returncode == 0
        if c.get("error"):
            if not ok and not re.search(c["error"], r.stdout + r.stderr):
                bad.append((c["id"], "rejected, but not with /%s/" % c["error"]))
            continue
        if not ok:
            bad.append((c["id"], (r.stdout + r.stderr).strip().splitlines()[-1:] or ["?"]))
    return bad, n


def final_energy(log_text):
    """The energy the checker of the package compares (tools/selftest/check.py): the last 'E = ... Eh' of the
    SUMMARY OF THE STEPS (the last step of a chain), else the last FINAL ... ENERGY line."""
    i = log_text.rfind("SUMMARY OF THE STEPS")
    if i >= 0:
        vals = re.findall(r"E = (-?\d+\.\d+) Eh", log_text[i:])
        if vals:
            return float(vals[-1])
    for rx in ENERGY_RE:
        m = rx.findall(log_text)
        if m:
            return float(m[-1])
    return None


def run_reference(case, cards, timeout):
    with tempfile.TemporaryDirectory() as td:
        shutil.copytree(cards / case["id"], td, dirs_exist_ok=True)
        try:
            with open(Path(td) / "card.log", "w") as fh:
                r = subprocess.run([sys.executable, "-m", "catrina.inputfile", "card.cin"], cwd=td, stdout=fh,
                                   stderr=subprocess.STDOUT, timeout=timeout,
                                   env={**os.environ, "PYTHONPATH": str(REPO / "src")})
            text = (Path(td) / "card.log").read_text(errors="replace")
        except subprocess.TimeoutExpired:
            return case["id"], None, "timeout"
    if r.returncode != 0 or "TERMINATED NORMALLY" not in text:
        return case["id"], None, "failed"
    return case["id"], final_energy(text), "ok"


def write_package(set_, man, cards, out_dir: Path, only=None):
    info = SET_INFO[set_]
    pkg = info["package"]
    tmp = Path(tempfile.mkdtemp())
    root = tmp / pkg
    (root / "selftest").mkdir(parents=True)
    if only:
        man = dict(man, cases=[c for c in man["cases"] if re.search(only, c["id"])])
        (root / "cards").mkdir()
        for c in man["cases"]:
            shutil.copytree(cards / c["id"], root / "cards" / c["id"])
    else:
        shutil.copytree(cards, root / "cards")
    if info.get("scheduler") == "slurm":            # Nibi (Alliance Canada): Slurm controller
        for f in ("check.py", "report.py"):
            shutil.copy2(CTRL / f, root / "selftest" / f)
        shutil.copy2(REPO / "tools" / "selftest_nibi" / "mkjob_slurm.py", root / "selftest" / "mkjob_slurm.py")
        shutil.copy2(REPO / "tools" / "selftest_nibi" / "catrina-nibi-test.sh", root / "catrina-nibi-test.sh")
    else:
        for f in ("check.py", "daemon.sh", "mkjob.py", "report.py"):
            shutil.copy2(CTRL / f, root / "selftest" / f)
        shutil.copy2(CTRL / "self-test.sh", root / "self-test.sh")
    man = dict(man)
    man["built"] = _dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    man["catrina_build"] = build_id()
    (root / "manifest.json").write_text(json.dumps(man, indent=1) + "\n")
    nref = sum(1 for c in man["cases"] if c.get("reference") is not None)
    (root / "README.txt").write_text((README_NIBI if info.get("scheduler") == "slurm" else README).format(n=len(man["cases"]), headline=info["headline"], pkg=pkg,
                                                   built=man["built"], build=man["catrina_build"], nref=nref))
    out_dir.mkdir(parents=True, exist_ok=True)
    zpath = out_dir / f"{pkg}.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(root.rglob("*")):
            arc = str(p.relative_to(tmp))
            zi = zipfile.ZipInfo(arc + ("/" if p.is_dir() else ""), (1980, 1, 1, 0, 0, 0))
            if p.is_dir():
                zi.external_attr = 0o40755 << 16
                z.writestr(zi, "")
            else:
                zi.external_attr = (0o755 if p.suffix in (".sh", ".py") else 0o644) << 16
                zi.compress_type = zipfile.ZIP_DEFLATED
                z.writestr(zi, p.read_bytes())
    shutil.rmtree(tmp)
    return zpath


README = """CATRINA SELF-TEST  ({n} cases, {headline})
==========================================================================================

Every combination of what CATRINA computes, as input cards (cards/<id>/card.cin), each run as its own LSF job
in q_residual with 8 cores and the most memory a node of the queue has. At most 8 jobs are in the queue at any
time: a controller sends the next case as soon as one ends, checks it, copies its files into logs/ and rewrites
the report, day and night, until every case is done.

ON MIZTLI  (everything under /tmpu: the compute nodes do not see /baul1)
    cd /tmpu/<group>/<user>/catrina-cluster && ./CATRINA_v1.0_cluster.sh     # CATRINA of the same build, in /tmpu
    cd /tmpu/<group>/<user> && unzip -q {pkg}.zip && cd {pkg}
    ./self-test.sh                 # start (CATRINA-cluster is found by itself; or CATRINA_HOME=/path ./self-test.sh)
    ./self-test.sh watch           # live view: progress bar, jobs in the queue, last results (Ctrl+C leaves)
    ./self-test.sh status          # summary now

    ./self-test.sh only 'corr_|qed_'   # only some cases (regular expression on the ids)
    ./self-test.sh retry-failed        # send the failed ones again (e.g. after an update)
    ./self-test.sh stop [--kill]       # stop the controller (--kill also removes the jobs from LSF)
    ./self-test.sh list                # every case, by category
    DEADLINE=06:45 WALL_CAP=120 ./self-test.sh    # everything finished and reported by 06:45, at most 120 min a card

THE FIRST JOB IS A PROBE
    One short job checks on a compute node that it sees CATRINA-cluster and this folder. If not, nothing else is
    sent and PROBLEM.txt says why. q_residual is preemptable: a preempted case is simply sent again.

WHAT KEEPS IT GOING
    selftest/daemon.sh runs in the background (nohup) and beats every minute (state/heartbeat). A cron entry checks
    it every 10 minutes and starts it again if it stopped (login node restart, logout). It removes its cron entry
    when everything is finished. Its diary: state/controller.log.

RESULTS
    REPORT.txt                 summary by category, every failure with its reasons, every case with time and energy
    report.csv / report.json   the same, for a spreadsheet or a script
    logs/SUMMARY.txt           the short summary
    logs/PASS/<id>/  logs/FAIL/<id>/ (with FAILURE.txt)  logs/GAP/<id>/  logs/TIMEOUT/<id>/
    catrina-selftest-logs.tar.gz   SUMMARY + REPORT + all of logs/FAIL + the summary of every passed job:
                               small, the file to send back
    runs/<id>/                 the complete run folder of every case (everything CATRINA wrote)

A CASE PASSES WHEN
    catrina exits 0 and its log ends with CATRINA TERMINATED NORMALLY; no step program returned an error; no SCF
    reports converged: False; no Python exception in any output; no NaN energy; what the case must produce is
    there; and the final energy agrees within 1e-5 Eh with the reference computed when this test was built (same
    input, same CATRINA). Cases with an expected error pass when CATRINA stops with that clear message; GAP cases
    (combinations not implemented yet) pass as GAP when CATRINA refuses them with their message.

Built {built} from CATRINA build {build}. References: {nref} of {n} cases.
"""


README_NIBI = """CATRINA VALIDATION ON NIBI  ({n} cases, {headline})
==========================================================================================

Every calculation CATRINA offers, as input cards (cards/<id>/card.cin, or run.sh for the cases that use several
programs), each one its own Slurm job: 8 cores and 256 GB, account def-ayers, at most 15 jobs in the queue at a
time. Every 10 minutes a check sends the next case as soon as one ends, decides PASS / FAIL / GAP / TIMEOUT with
the reasons, copies its files into logs/ and rewrites REPORT.txt. When every case is finished, one job packs
everything into a single .tar.xz (xz -9e, verified) and removes the loose files.

ON NIBI   (in /scratch or /project; /home is too small for the outputs)
    # 1. CATRINA-cluster of the same build (once; it uses Nibi's modules where it can):
    cd $PROJECT/$USER && bash CATRINA_v1.0_cluster.sh            # -> $PROJECT/$USER/catrina-cluster
    # 2. this test:
    cd $SCRATCH && unzip -q {pkg}.zip && cd {pkg}
    ./catrina-nibi-test.sh self-test          # the controller with a fake Slurm (seconds; optional)
    ./catrina-nibi-test.sh start --catrina $PROJECT/$USER/catrina-cluster
    # (options: --account def-ayers --max-jobs 15 --cores 8 --mem 256G --poll 10 --wall-factor 1 --keep-files)
    ./catrina-nibi-test.sh status             # summary now;   watch = live view (Ctrl-C leaves it)

    You can close the terminal: a loop on the login node (nohup) and a small keeper job in Slurm (1 core, 2 GB,
    20 min, every 10 min) each run the checks; either one alone is enough (a lock makes them take turns).

    ./catrina-nibi-test.sh only 'corr_dhf|qtaim_'   # only some cases (regular expression on the ids)
    ./catrina-nibi-test.sh retry-failed             # send the FAIL/TIMEOUT cases again (after an update)
    ./catrina-nibi-test.sh stop [--kill]            # stop the checks (--kill: also scancel the jobs)
    ./catrina-nibi-test.sh list                     # every case, with its run limit

THE FIRST JOB IS A PROBE
    A 20-minute job checks on a compute node that CATRINA starts and that it can write here. If not, nothing
    else is sent and PROBLEM.txt says why.

WHAT HAPPENS TO A JOB
    PASS      catrina exits 0, its log ends with CATRINA TERMINATED NORMALLY, no step failed, no SCF reports
              converged: False, no Python exception in any output, no NaN, and what the case must produce exists
    FAIL      with every reason (logs/FAIL/<id>/FAILURE.txt: the reasons, the card, the last lines of each output,
              Slurm's state, exit code, elapsed time and peak memory from sacct)
    GAP       a combination CATRINA does not do yet, refused with its clear message
    TIMEOUT   the run limit was reached: the case is sent once more with twice the time (at most 7 days); 10 min
              before the limit CATRINA is told (USR1) to save its checkpoints and stop cleanly
    Cases that CATRINA must refuse (category 21, impossible FCI, IQA with relativity, ...) pass when it stops
    with the expected message. NODE_FAIL / PREEMPTED jobs are simply sent again (up to 3 times).

RESULTS
    REPORT.txt, report.csv, report.json      summary by category, every failure with its reasons, every case
    catrina-validation-<folder>-<date>.tar.xz  EVERYTHING the cases wrote (runs/), logs/, reports, the diary
    ARCHIVE.txt                              size, sha256 and file count of the archive
    catrina-selftest-logs.tar.gz             small: summary, report and the failures (the file to send back)
    state/controller.log                     the diary of the checks

Built {built} from CATRINA build {build}.
"""


def add_new(set_, man, cards):
    sys.path.insert(0, str(REPO / "tools"))
    import selftest_cases_new as N
    added = 0
    ids = {c["id"] for c in man["cases"]}
    for case, card, extra in N.NEW_CASES.get(set_, []):
        d = cards / case["id"]
        d.mkdir(exist_ok=True)
        (d / "card.cin").write_text(card)
        for name, text in (extra or {}).items():
            (d / name).write_text(text)
        if case["id"] in ids:
            man["cases"] = [case if c["id"] == case["id"] else c for c in man["cases"]]
        else:
            man["cases"].append(case)
            added += 1
    return added


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", default="water", choices=sorted(SET_INFO))
    ap.add_argument("--zip", action="store_true")
    ap.add_argument("--out", default=str(REPO / "dist"))
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--refs", action="store_true")
    ap.add_argument("--only", default=None)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--timeout", type=int, default=1800)
    ap.add_argument("--add-new", action="store_true")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args(argv)
    man, cards = load(a.set)
    if a.add_new:
        print(f"added {add_new(a.set, man, cards)} new cases")
        save(a.set, man)
    probs = validate(man, cards)
    if probs:
        print("\n".join(probs))
        return 1
    if a.list:
        cat = None
        for c in sorted(man["cases"], key=lambda c: (int(c["cat"].split()[0]), c["id"])):
            if c["cat"] != cat:
                cat = c["cat"]; print(f"\n{cat}")
            print(f"  {c['id']:<36s} {c['title']}")
    if a.check:
        bad, n = check_cards(man, cards, a.only)
        for cid, why in bad:
            print(f"CHECK FAILED {cid}: {why}")
        print(f"{n - len(bad)} of {n} cards pass catrina-job --check")
        if bad:
            return 1
    if a.refs:
        todo = [c for c in man["cases"] if not c.get("error") and not c.get("gap")
                and (not a.only or re.search(a.only, c["id"]))]
        with cf.ThreadPoolExecutor(max_workers=a.jobs) as ex:
            for cid, e, st in ex.map(lambda c: run_reference(c, cards, a.timeout), todo):
                for c in man["cases"]:
                    if c["id"] == cid:
                        old = c.get("reference")
                        if e is not None:
                            c["reference"] = e
                        elif st == "failed":
                            c.pop("reference", None)
                        # a timeout keeps the earlier reference (the case is only too slow for this machine)
                        d = f"  (was {old:.10f}, change {e - old:+.2e})" if (e is not None and old is not None
                                                                              and abs(e - old) > 1e-8) else ""
                print(f"{cid:<36s} {st:8s} {e if e is not None else ''}{d if e is not None else ''}", flush=True)
                save(a.set, man)                     # after every case: an interrupted run keeps what it did
    if a.zip:
        print("written", write_package(a.set, man, cards, Path(a.out), only=a.only))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except BrokenPipeError:
        sys.exit(0)
