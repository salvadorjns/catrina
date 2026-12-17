"""Reproducible benchmark bundles (schema catrina-benchmark-bundle-v2).

A bundle is a folder validation/bundles/<name>/ that holds everything needed to repeat a benchmark:

    input/run.py            the calculation (or input/run.sh for an engine run); reads nothing outside the bundle
    input/*                 structures and other inputs
    run/run.out             complete stdout+stderr of the run
    run/artifacts/          result files of an engine run (JSON/CSV, small files only)
    oracle/oracle.json      reference values, their source and the independence note
    results/results.json    CATRINA's values
    manifest.json           comparisons (value, reference, |error|, tolerance, unit, PASS/FAIL), wall time, status
    environment.lock        Python, platform, CPU, versions of all installed distributions
    source_hashes.json      SHA-256 of every file of src/catrina used for the run
    checksums.sha256        SHA-256 of every file of the bundle (except itself)

A run.py script ends by printing one line   @@BUNDLE {json}   with the keys
    results, oracle (dict with "values", "source", "independence"), comparisons (list of
    {"name", "value", "reference", "tol", "unit"}), system, observable.

    python tools/benchmark_bundle.py list
    python tools/benchmark_bundle.py run [NAME ...]        # all script bundles when no name is given
    python tools/benchmark_bundle.py verify [NAME ...]     # checksums, and whether src/ is unchanged since the run
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "catrina"
BUNDLES = ROOT / "validation" / "bundles"
SCHEMA = "catrina-benchmark-bundle-v2"


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def environment_lock():
    lines = [f"python {sys.version.split()[0]}", f"platform {platform.platform()}",
             f"machine {platform.machine()}", f"processor {platform.processor() or 'unknown'}",
             f"cpus {os.cpu_count()}", ""]
    dists = sorted({(d.metadata["Name"] or "").lower(): d.version for d in metadata.distributions()
                    if d.metadata["Name"]}.items())
    lines += [f"{n}=={v}" for n, v in dists]
    try:
        import numpy as np
        cfg = np.show_config(mode="dicts")
        blas = cfg.get("Build Dependencies", {}).get("blas", {})
        lines += ["", f"# numpy BLAS: {blas.get('name')} {blas.get('version')}"]
    except Exception:
        pass
    return "\n".join(lines) + "\n"


def source_hashes():
    return {str(p.relative_to(SRC)): sha(p) for p in sorted(SRC.rglob("*.py")) if "__pycache__" not in p.parts}


def write_checksums(d):
    files = sorted(p for p in d.rglob("*") if p.is_file() and p.name != "checksums.sha256"
                   and "__pycache__" not in p.parts)
    (d / "checksums.sha256").write_text("".join(f"{sha(p)}  {p.relative_to(d)}\n" for p in files))


def run_bundle(name):
    d = BUNDLES / name
    inp = d / "input"
    script = inp / "run.py" if (inp / "run.py").exists() else inp / "run.sh"
    for sub in ("run", "oracle", "results"):
        if (d / sub).exists():
            shutil.rmtree(d / sub)
        (d / sub).mkdir(parents=True)
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "QT_QPA_PLATFORM": "offscreen", "PYTHONHASHSEED": "0",
           "CATRINA_BUNDLE_RUN": str(d / "run")}
    cmd = [sys.executable, str(script)] if script.suffix == ".py" else ["bash", str(script)]
    t0 = time.time()
    p = subprocess.run(cmd, cwd=d / "run", env=env, capture_output=True, text=True)
    wall = time.time() - t0
    (d / "run" / "run.out").write_text(p.stdout + ("\n--- stderr ---\n" + p.stderr if p.stderr else ""))
    payload = None
    for line in p.stdout.splitlines()[::-1]:
        if line.startswith("@@BUNDLE "):
            payload = json.loads(line[len("@@BUNDLE "):])
            break
    comps, status = [], "FAILED_TO_RUN"
    if payload is not None and p.returncode == 0:
        for c in payload["comparisons"]:
            err = abs(float(c["value"]) - float(c["reference"]))
            comps.append({**c, "abs_error": err, "pass": err <= float(c["tol"])})
        status = "PASS" if all(c["pass"] for c in comps) else "FAIL"
        (d / "results" / "results.json").write_text(json.dumps(payload["results"], indent=1, default=float))
        (d / "oracle" / "oracle.json").write_text(json.dumps(payload["oracle"], indent=1, default=float))
    manifest = {"schema": SCHEMA, "name": name, "created": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                "command": " ".join(Path(c).name if i == 0 else str(Path(c).relative_to(d)) if str(c).startswith(str(d)) else c
                                    for i, c in enumerate(cmd)),
                "returncode": p.returncode, "wall_seconds": round(wall, 2), "status": status,
                "system": (payload or {}).get("system"), "observable": (payload or {}).get("observable"),
                "independence": ((payload or {}).get("oracle") or {}).get("independence"),
                "comparisons": comps,
                "note": "PASS means agreement with the stated oracle within the stated tolerance; see the independence "
                        "note for what the oracle shares with CATRINA."}
    (d / "manifest.json").write_text(json.dumps(manifest, indent=1, default=float))
    (d / "environment.lock").write_text(environment_lock())
    (d / "source_hashes.json").write_text(json.dumps(source_hashes(), indent=1))
    for old in ("bundle.json", "record.json"):
        if (d / old).exists():
            (d / old).unlink()
    write_checksums(d)
    print(f"{name}: {status} ({wall:.0f} s)", flush=True)
    return status


def verify(name):
    d = BUNDLES / name
    if not (d / "checksums.sha256").exists():
        print(f"{name}: not run (no checksums; no evidence package yet)")
        return None, []
    bad = []
    for line in (d / "checksums.sha256").read_text().splitlines():
        h, rel = line.split("  ", 1)
        if not (d / rel).exists() or sha(d / rel) != h:
            bad.append(rel)
    recorded = json.loads((d / "source_hashes.json").read_text())
    now = source_hashes()
    changed = sorted(k for k in set(recorded) | set(now) if recorded.get(k) != now.get(k))
    man = json.loads((d / "manifest.json").read_text())
    print(f"{name}: status {man['status']}; files {'OK' if not bad else 'MODIFIED ' + str(bad)}; "
          f"source {'identical to the run' if not changed else f'{len(changed)} files changed since the run'}")
    return not bad, changed


def names():
    return sorted(p.name for p in BUNDLES.iterdir() if (p / "input").is_dir())


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    r = sub.add_parser("run"); r.add_argument("names", nargs="*")
    r.add_argument("--skip-engine", action="store_true", help="skip bundles whose input is an engine run (run.sh)")
    v = sub.add_parser("verify"); v.add_argument("names", nargs="*")
    a = ap.parse_args(argv)
    if a.cmd == "list":
        for n in names():
            m = BUNDLES / n / "manifest.json"
            print(n, json.loads(m.read_text())["status"] if m.exists() else "not run")
        return 0
    if a.cmd == "run":
        todo = a.names or [n for n in names() if not (a.skip_engine and (BUNDLES / n / "input" / "run.sh").exists())]
        res = {n: run_bundle(n) for n in todo}
        idx = BUNDLES / "index.json"
        allres = json.loads(idx.read_text()) if idx.exists() else {}
        allres = {k: v for k, v in allres.items() if isinstance(v, str)}
        allres.update(res)
        idx.write_text(json.dumps(dict(sorted(allres.items())), indent=1))
        return 0 if all(s == "PASS" for s in res.values()) else 1
    res = {n: verify(n)[0] for n in (a.names or names())}
    unrun = [n for n, v in res.items() if v is None]
    print(f"verified {sum(v is True for v in res.values())}, failed {sum(v is False for v in res.values())}, "
          f"not run {len(unrun)}" + (f" ({', '.join(unrun)})" if unrun else ""))
    # an explicitly named bundle that was never run is a failure; in a general verify it is only reported
    if a.names and unrun:
        return 1
    return 0 if not any(v is False for v in res.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
