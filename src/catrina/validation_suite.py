"""catrina-validate: reproduce, on this installation, the evidence the capability atlas claims.

    catrina-validate                 the quick battery (every atlas test file, slow end-to-end runs skipped)
    catrina-validate --full          also the slow end-to-end engine runs (hours)
    catrina-validate --family spectroscopy --entry phosph
    catrina-validate --out validation-report

For every atlas entry the report keeps four questions apart, as an independent audit asked:

  command   the command of the entry exists and its options parse (no calculation)
  ran       the test files of the entry ran to completion here
  identity  E2 claims: the internal identities / consistency checks of those tests passed here
  reference E3 claims: the comparisons with an independent program, published value or exact solution passed here

An entry is "reproduced" only when every test of its files passed; a file with a skipped test (a missing optional
program, the slow mark, data that may not be redistributed) makes the entry "partly reproduced", and the reason is
written down. Granularity is the test file, not the single assertion: one file can carry the evidence of several
entries, and the atlas names the files. The tests run against the installed CATRINA package, not the source copy.

The report (report.json, report.md) also records the platform, Python, the CATRINA build and the versions of the
libraries next to the tested set of constraints/tested-versions.txt, with every difference listed.
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import platform
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

SMOKE_FILES = {
    "mol.xyz": "3\nwater\nO 0 0 0.117\nH 0 0.757 -0.467\nH 0 -0.757 -0.467\n",
    "mol_m2.xyz": "2\nOH radical\nO 0 0 0\nH 0 0 0.97\n",
    "mol_m3.xyz": "2\nO2 triplet\nO 0 0 0\nO 0 0 1.21\n",
    "benzene.xyz": "12\nbenzene\nC 1.3900 0.0000 0\nC 0.6950 1.2038 0\nC -0.6950 1.2038 0\nC -1.3900 0.0000 0\nC -0.6950 -1.2038 0\nC 0.6950 -1.2038 0\nH 2.4700 0.0000 0\nH 1.2350 2.1391 0\nH -1.2350 2.1391 0\nH -2.4700 0.0000 0\nH -1.2350 -2.1391 0\nH 1.2350 -2.1391 0\n",
    "h6.xyz": "6\nH6 chain\nH 0 0 0\nH 0 0 1\nH 0 0 2\nH 0 0 3\nH 0 0 4\nH 0 0 5\n",
    "lih.xyz": "2\nLiH\nLi 0 0 0\nH 0 0 1.6\n",
    "h2.xyz": "2\nH2\nH 0 0 0\nH 0 0 0.74\n",
    "cl.xyz": "1\nCl atom\nCl 0 0 0\n",
    "dimer.xyz": "6\nwater dimer\nO -1.551 -0.115 0\nH -1.934 0.763 0\nH -0.600 0.041 0\n"
                 "O 1.351 0.111 0\nH 1.680 -0.374 -0.759\nH 1.680 -0.374 0.759\n",
    "water.xyz": "3\nwater\nO 0 0 0.117\nH 0 0.757 -0.467\nH 0 -0.757 -0.467\n",
    "solute.xyz": "6\nmethanol\nC -0.046 0.663 0\nO -0.046 -0.756 0\nH -1.087 0.975 0\nH 0.433 1.070 0.890\n"
                  "H 0.433 1.070 -0.890\nH 0.869 -1.053 0\n",
    "h2.cin": "! RHF STO-3G\n* xyz 0 1\nH 0 0 0\nH 0 0 0.74\n*\n",
}


def _classify_failure(code, text):
    """'refused' = the program stopped by itself with a stated reason (an argparse error, a size or memory guard,
    a capability gate: exit 1 or 2 with no Python traceback and no CATRINA error report); 'killed' = signal
    (out of memory); 'FAILED' = anything else (a traceback or error report: a defect to repair)."""
    if code < 0:
        return f"killed (signal {-code})"
    if code == 75:
        return "stopped by the memory guard"
    crashed = "Traceback (most recent call last)" in text or "CATRINA ERROR REPORT" in text or \
        "details: " in text and ".err" in text
    if code in (1, 2) and not crashed:
        return "refused (stated reason)"
    return f"FAILED (exit {code})"


def smoke(entries, out, timeout=900, log=print):
    """Run every atlas route on small molecules (water; OH or O2 for doublet/triplet routes; H2; a Cl atom; the
    water dimer; methanol in water): the 'it runs to the end' level. Routes that need outputs of earlier runs
    (.gbw, ts.json, ...) are listed as not smoke-tested."""
    import shlex
    import time
    work = out / "smoke"
    work.mkdir(parents=True, exist_ok=True)
    res = {}
    for x in entries:
        if not x["route"] or x["status"] == "absent" or x["route"].startswith("catrina-validate"):
            continue
        argv = shlex.split(x["route"].replace("...", "mol.xyz"))
        files = [t for t in argv[1:] if "." in t and not t.startswith("-") and t.split(".")[-1] in
                 ("xyz", "cin", "json", "yaml", "gbw", "txt", "molden", "wfx", "fchk", "cube", "npz")]
        mult = argv[argv.index("--multiplicity") + 1] if "--multiplicity" in argv else "1"
        if any(f not in SMOKE_FILES for f in files):
            res[x["item"]] = {"state": "needs prepared inputs", "inputs": files}
            continue
        d = work / f"e{len(res):03d}"
        d.mkdir(exist_ok=True)
        for f in files:
            key = {"2": "mol_m2.xyz", "3": "mol_m3.xyz"}.get(mult, f) if f == "mol.xyz" else f
            (d / f).write_text(SMOKE_FILES[key])
        exe = Path(sys.executable).with_name(argv[0])
        cmd = ([str(exe)] if exe.exists() else [sys.executable, "-m", "catrina.programs", argv[0]]) + argv[1:]
        # a one-line wrapper reports the peak resident memory of the command's process tree (getrusage of its
        # waited children), so the report shows what each route needs on this machine
        peakf = d / ".peak_rss_kb"
        wrap = [sys.executable, "-c", "import resource,subprocess,sys;r=subprocess.run(sys.argv[2:]);"
                "open(sys.argv[1],'w').write(str(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss));"
                "sys.exit(r.returncode)", str(peakf)] if os.name != "nt" else []
        t0 = time.time()
        try:
            r = subprocess.run(wrap + cmd, cwd=d, capture_output=True, text=True, timeout=timeout,
                               env=dict(os.environ, MPLBACKEND="Agg", QT_QPA_PLATFORM="offscreen"))
            tail = (r.stdout + r.stderr).strip().splitlines()[-3:]
            state = "ran" if r.returncode == 0 else _classify_failure(r.returncode, r.stdout + r.stderr)
        except subprocess.TimeoutExpired:
            state, tail = f"timeout ({timeout} s)", []
        try:
            peak = round(float(peakf.read_text()) / 1024.0, 1) if sys.platform != "darwin" else \
                round(float(peakf.read_text()) / 2 ** 20, 1)
        except (OSError, ValueError):
            peak = None
        res[x["item"]] = {"state": state, "seconds": round(time.time() - t0, 1), "peak_mb": peak,
                          "command": " ".join(argv), "tail": tail if not state == "ran" else []}
        log(f"  {state:24s} {time.time() - t0:7.1f} s  {peak or 0:8.0f} MB  {x['route'][:90]}")
        (work / "partial.json").write_text(json.dumps(res, indent=1))       # survives an interrupted run
    return res


LEVEL_TEXT = {"E0": "no evidence", "E1": "runs", "E2": "internal identity", "E3": "independent reference",
              "E4": "independent reference; the benchmark campaign is a separate tool"}


def source_root():
    """The folder holding tests/ for this installation: the source checkout (development), the source copy next to
    the environment (desktop and Windows installers: <prefix>/source; CATRINA-cluster: catrina-cluster/source), or
    $CATRINA_SOURCE."""
    here = Path(__file__).resolve()
    cands = []
    if os.environ.get("CATRINA_SOURCE"):
        cands.append(Path(os.environ["CATRINA_SOURCE"]))
    cands += [here.parents[2], Path(sys.prefix).resolve().parent / "source", Path(sys.prefix).parent / "source"]
    if os.environ.get("CATRINA_HOME"):
        cands.append(Path(os.environ["CATRINA_HOME"]) / "source")
    for c in cands:
        if (c / "tests" / "unit").is_dir():
            return c
    return None


def test_file(root, name):
    for f in (root / "tests" / "unit" / f"{name}.py", root / "tests" / f"{name}.py"):
        if f.exists():
            return f
    return None


def environment(root):
    import importlib.metadata as md
    env = {"date": datetime.datetime.now().isoformat(timespec="seconds"), "platform": platform.platform(),
           "machine": platform.machine(), "python": platform.python_version(), "executable": sys.executable,
           "source_root": str(root) if root else None}
    try:
        from catrina import __version__
        from catrina._build import build
        env["catrina"] = f"{__version__} (build {build()})"
    except Exception as exc:                                   # noqa: BLE001
        env["catrina"] = f"? ({exc})"
    tested = {}
    cfile = (root / "constraints" / "tested-versions.txt") if root else None
    if cfile and cfile.exists():
        for line in cfile.read_text().splitlines():
            line = line.split("#")[0].strip()
            if "==" in line:
                k, v = line.split("==", 1)
                tested[k.strip().lower().replace("_", "-")] = v.strip()
    have, diff = {}, []
    for k, v in sorted(tested.items()):
        try:
            have[k] = md.version(k)
        except md.PackageNotFoundError:
            have[k] = None
        if have[k] != v:
            diff.append({"package": k, "tested": v, "installed": have[k]})
    for k in ("pytest", "block2", "cupy-cuda12x", "gpu4pyscf-cuda12x", "mpi4py"):
        try:
            have.setdefault(k, md.version(k))
        except md.PackageNotFoundError:
            have.setdefault(k, None)
    env["libraries"] = have
    env["differences_from_tested_set"] = diff
    return env


def _junit(path):
    """{file stem: {"passed": n, "failed": n, "skipped": n, "skips": [reasons], "failures": [names]}}"""
    out = {}
    for case in ET.parse(path).getroot().iter("testcase"):
        stem = (case.get("file") or case.get("classname", "").replace(".", "/")).split("/")[-1]
        stem = stem[:-3] if stem.endswith(".py") else stem.split(".")[-1] if "." in stem else stem
        cls = case.get("classname", "")
        if not stem.startswith("test_"):
            stem = next((p for p in cls.split(".") if p.startswith("test_")), stem)
        r = out.setdefault(stem, {"passed": 0, "failed": 0, "skipped": 0, "skips": [], "failures": []})
        if case.find("failure") is not None or case.find("error") is not None:
            r["failed"] += 1
            r["failures"].append(case.get("name"))
        elif case.find("skipped") is not None:
            r["skipped"] += 1
            msg = (case.find("skipped").get("message") or "").strip()
            if msg and msg not in r["skips"]:
                r["skips"].append(msg[:160])
        else:
            r["passed"] += 1
    return out


def judge(entry, files, results, route_ok):
    """The four questions for one atlas entry."""
    ev = entry["evidence"]
    if entry["status"] == "absent":
        return {"verdict": "absent (nothing to reproduce)", "command": None, "ran": None, "identity": None,
                "reference": None}
    rs = [results.get(t) for t in entry["tests"]]
    missing = [t for t, f in zip(entry["tests"], files) if f is None]
    if not entry["tests"]:
        verdict = "no test named in the atlas" + (" (evidence " + ev + " is then a claim only)" if ev != "E0" else "")
        return {"verdict": verdict, "command": route_ok, "ran": None, "identity": None, "reference": None}
    if missing:
        return {"verdict": "test file missing: " + ", ".join(missing), "command": route_ok, "ran": False,
                "identity": None, "reference": None}
    if any(r is None for r in rs):
        return {"verdict": "not run", "command": route_ok, "ran": None, "identity": None, "reference": None}
    failed = sum(r["failed"] for r in rs)
    passed = sum(r["passed"] for r in rs)
    skipped = sum(r["skipped"] for r in rs)
    ok = failed == 0 and passed > 0
    v = {"command": route_ok, "ran": failed == 0 and passed > 0,
         "identity": ok if ev in ("E2", "E3", "E4") else None, "reference": ok if ev in ("E3", "E4") else None,
         "passed": passed, "failed": failed, "skipped": skipped,
         "skip_reasons": sorted({s for r in rs for s in r["skips"]}),
         "failures": [f for r in rs for f in r["failures"]]}
    if failed:
        v["verdict"] = f"FAILED ({failed} test(s))"
    elif passed == 0:
        v["verdict"] = "not reproduced (all tests skipped)"
    elif skipped:
        v["verdict"] = f"partly reproduced ({ev}: {passed} passed, {skipped} skipped)"
    else:
        v["verdict"] = f"reproduced ({ev}: {LEVEL_TEXT[ev]})"
    return v


def markdown(rep):
    L = [f"# CATRINA validation report", "", f"- date: {rep['environment']['date']}",
         f"- CATRINA: {rep['environment']['catrina']}", f"- platform: {rep['environment']['platform']}",
         f"- Python: {rep['environment']['python']}", f"- mode: {rep['mode']}", ""]
    s = rep["summary"]
    L += ["## Summary", "", "| verdict | entries |", "|---|---|"]
    L += [f"| {k} | {v} |" for k, v in s.items()]
    d = rep["environment"]["differences_from_tested_set"]
    L += ["", "## Libraries that differ from the tested set (constraints/tested-versions.txt)", ""]
    L += [f"- {x['package']}: tested {x['tested']}, installed {x['installed']}" for x in d] or ["- none"]
    L += ["", "## Entries", "", "| family | item | status | claimed | command | verdict |", "|---|---|---|---|---|---|"]
    for e in rep["entries"]:
        c = {True: "parses", False: "BROKEN", None: "-"}[e["command"]]
        L.append(f"| {e['family']} | {e['item']} | {e['status']} | {e['evidence']} | {c} | {e['verdict']} |")
    skipped = [e for e in rep["entries"] if e.get("skip_reasons")]
    if skipped:
        L += ["", "## Why tests were skipped", ""]
        for e in skipped:
            L.append(f"- {e['item']}: " + "; ".join(e["skip_reasons"]))
    failed = [e for e in rep["entries"] if e.get("failures")]
    if failed:
        L += ["", "## Failures", ""]
        for e in failed:
            L.append(f"- {e['item']}: " + ", ".join(e["failures"]))
    L += ["", "What this report does and does not show: a reproduced E3 entry means the named tests, with their "
          "systems, basis sets and Hamiltonians, agreed with their independent references on this computer. It does "
          "not certify the method for every element, spin state, Hamiltonian or size."]
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(prog="catrina-validate", description=__doc__.split("\n\n")[0])
    ap.add_argument("--full", action="store_true", help="also the slow end-to-end runs (--run-slow)")
    ap.add_argument("--family", default="", help="only the atlas entries of this family")
    ap.add_argument("--entry", default="", help="only atlas entries whose item contains this text")
    ap.add_argument("--out", default="catrina-validation", help="report folder")
    ap.add_argument("--list", action="store_true", help="show which test files would run, and stop")
    ap.add_argument("--smoke", action="store_true", help="instead of the tests: run every atlas route on small "
                    "molecules ('runs to the end' level; about an hour)")
    ap.add_argument("--timeout", type=int, default=900, help="seconds per route in --smoke")
    a = ap.parse_args(argv)
    from catrina import atlas
    root = source_root()
    entries = [x for x in atlas.A if (not a.family or x["family"] == a.family)
               and (not a.entry or a.entry.lower() in x["item"].lower())]
    if root is None:
        print("The CATRINA test suite was not found (looked in the source checkout, <prefix>/source next to the "
              "Python environment, $CATRINA_HOME/source and $CATRINA_SOURCE). Installers from build 1.0 after "
              "7c23733 ship it; set CATRINA_SOURCE to a source checkout otherwise.")
        return 2
    files = {t: test_file(root, t) for x in entries for t in x["tests"]}
    run = sorted({str(f) for f in files.values() if f})
    print(f"CATRINA validation: {len(entries)} atlas entries, {len(run)} test files from {root}")
    if a.list:
        print("\n".join(run))
        return 0
    if a.smoke:
        out = Path(a.out).resolve()
        res = smoke(entries, out, a.timeout)
        summ = {}
        for v in res.values():
            k = v["state"].split(" (")[0]
            summ[k] = summ.get(k, 0) + 1
        (out / "smoke.json").write_text(json.dumps({"environment": environment(root), "summary": summ,
                                                     "routes": res}, indent=1))
        L = ["# CATRINA smoke run: every atlas route on small molecules", "", f"- {environment(root)['catrina']}", ""]
        L += [f"- {k}: {v}" for k, v in summ.items()] + ["", "| entry | state | s | peak MB | command |", "|---|---|---|---|---|"]
        L += [f"| {k} | {v['state']} | {v.get('seconds', '')} | {v.get('peak_mb') or ''} | "
              f"`{v.get('command', ', '.join(v.get('inputs', [])))}` |"
              for k, v in res.items()]
        bad = {k: v for k, v in res.items() if v["state"].startswith(("FAILED", "timeout", "killed"))}
        if bad:
            L += ["", "## Failures", ""] + [f"- {k}: " + " / ".join(v["tail"]) for k, v in bad.items()]
        (out / "smoke.md").write_text("\n".join(L) + "\n")
        print("\nSmoke summary:", summ, f"\nReport: {out / 'smoke.md'}")
        return 0 if not bad else 1
    try:
        import pytest  # noqa: F401
    except ImportError:
        print("pytest is not installed in this environment; install it with:  "
              f"{sys.executable} -m pip install 'pytest>=7'")
        return 2
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    problems, _ = atlas.verify(entries)
    broken = {p.split("]", 1)[1].split(":")[0].strip() for p in problems if "route does not parse" in p
              or "does not exist" in p and "program" in p}
    junit = out / "junit.xml"
    cmd = [sys.executable, "-m", "pytest", "-q", "-rs", "-p", "no:cacheprovider", f"--junitxml={junit}",
           "-o", "junit_family=xunit1"] + (["--run-slow"] if a.full else []) + run
    env = dict(os.environ, CATRINA_TEST_INSTALLED="1", MPLBACKEND="Agg", QT_QPA_PLATFORM="offscreen")
    print("running:", " ".join(cmd[:8]), f"... ({len(run)} files)")
    with open(out / "pytest.log", "w") as log:
        proc = subprocess.Popen(cmd, cwd=str(root), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True)
        for line in proc.stdout:
            log.write(line)
            sys.stdout.write(line)
        proc.wait()
    results = _junit(junit) if junit.exists() else {}
    rep_entries = []
    for x in entries:
        fs = [files.get(t) for t in x["tests"]]
        route_ok = (x["item"] not in broken) if x["route"] else None
        v = judge(x, fs, results, route_ok)
        rep_entries.append({"family": x["family"], "item": x["item"], "status": x["status"],
                            "evidence": x["evidence"], "tests": x["tests"], **v})
    summ = {}
    for e in rep_entries:
        k = e["verdict"].split(" (")[0]
        summ[k] = summ.get(k, 0) + 1
    rep = {"mode": "full" if a.full else "quick (slow end-to-end runs skipped)", "environment": environment(root),
           "summary": summ, "atlas_problems": problems, "entries": rep_entries,
           "pytest_returncode": proc.returncode}
    (out / "report.json").write_text(json.dumps(rep, indent=1))
    (out / "report.md").write_text(markdown(rep))
    print("\nSummary:")
    for k, v in summ.items():
        print(f"  {v:4d}  {k}")
    if rep["environment"]["differences_from_tested_set"]:
        print(f"  libraries differing from the tested set: {len(rep['environment']['differences_from_tested_set'])}"
              " (listed in the report)")
    print(f"Report: {out / 'report.md'}  and  {out / 'report.json'}")
    return 0 if not any(e["verdict"].startswith("FAILED") for e in rep_entries) else 1


if __name__ == "__main__":
    sys.exit(main())
