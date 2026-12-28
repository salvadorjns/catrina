"""Campaign workflows: a directed acyclic graph of CATRINA jobs (catrina-scf, catrina-engine, catrina-view,
catrina-plot or any command) with dependencies, parallel execution, content-addressed caching and a manifest.

Campaign file (JSON, or YAML when PyYAML is installed):

    {"name": "water-ladder",
     "workdir": "runs",
     "jobs": [
        {"id": "nr",  "command": ["catrina-scf", "water.xyz", "--method", "rhf", "--basis", "cc-pVDZ"]},
        {"id": "x2c", "command": ["catrina-scf", "water.xyz", "--method", "ghf", "--hamiltonian", "x2c1e"]},
        {"id": "fig", "command": ["catrina-plot", "../x2c/water_ghf_scf.json", "--kind", "convergence"],
         "after": ["x2c"]}]}

Each job runs in workdir/<id>.  An input file named by a relative path that exists next to the campaign file
(and not in the job folder) is copied into the job folder before the job starts, so the outputs of programs
that write next to their input (catrina-scf) stay in workdir/<id>; results of another job are reached with
../<id>/...  ``{campaign}`` in a command expands to the campaign file's directory. A job's cache key is the SHA-256 of its
command, environment overrides and the keys of its dependencies; a job whose key matches a successful earlier
run is skipped. Failed jobs mark their dependents as skipped. Independent jobs run concurrently (threads
launching processes; ``--workers``), or across MPI ranks with mpi4py (``--mpi``; optional dependency). MPI here
distributes whole jobs over ranks (task-level parallelism); a single calculation is never split across ranks.

Batch systems (``--scheduler slurm|lsf|pbs|pbspro|torque|sge|oar|flux|auto|<site profile>``): instead of running the jobs, CATRINA writes one batch script per job
(workdir/<id>/job.sh with #SBATCH or #PBS directives) and workdir/submit.sh, which submits them in topological
order with the dependencies expressed to the scheduler (sbatch --dependency=afterok:..., qsub -W
depend=afterok:...). ``--submit`` runs submit.sh. Each job script records its exit code in workdir/<id>/exitcode;
``--collect`` reads those files into the manifest, so cached jobs are skipped by the next submission. Resources
per job (or campaign-wide under "resources"): cpus, mem (e.g. "8G"), time (e.g. "02:00:00"), partition/queue,
account, and "setup" (shell lines run before the command, e.g. module loads).
"""
from __future__ import annotations

import hashlib
import json
import os
import shlex
import subprocess
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

ENTRY = {"catrina-scf": "catrina.scf_cli", "catrina-engine": "catrina.engine.core", "catrina-view": "catrina.viewer_vtk",
         "catrina-plot": "catrina.plot_studio", "catrina-benchmark": "catrina.benchmark",
         "catrina-field": "catrina.fieldops", "catrina-geom": "catrina.geom_cli"}


def load(path):
    p = Path(path)
    txt = p.read_text()
    if p.suffix.lower() in (".yml", ".yaml"):
        import yaml
        spec = yaml.safe_load(txt)
    else:
        spec = json.loads(txt)
    spec["_dir"] = str(p.resolve().parent)
    return spec


def topological_order(jobs):
    ids = [j["id"] for j in jobs]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate job ids")
    deps = {j["id"]: list(j.get("after", [])) for j in jobs}
    for k, d in deps.items():
        for x in d:
            if x not in deps:
                raise ValueError(f"job {k} depends on unknown job {x}")
    order, state = [], {}

    def visit(k, stack):
        if state.get(k) == 1:
            raise ValueError("dependency cycle: " + " -> ".join(stack + [k]))
        if state.get(k) == 2:
            return
        state[k] = 1
        for x in deps[k]:
            visit(x, stack + [k])
        state[k] = 2
        order.append(k)
    for k in ids:
        visit(k, [])
    return order


def _command(job, campaign_dir):
    cmd = job["command"]
    cmd = shlex.split(cmd) if isinstance(cmd, str) else list(cmd)
    cmd = [c.replace("{campaign}", campaign_dir) for c in cmd]
    if cmd and cmd[0] in ENTRY:
        cmd = [sys.executable, "-m", ENTRY[cmd[0]]] + cmd[1:]
    return cmd


def cache_key(job, dep_keys):
    h = hashlib.sha256()
    h.update(json.dumps({"command": job["command"], "env": job.get("env", {}), "deps": dep_keys},
                        sort_keys=True).encode())
    return h.hexdigest()


def _stage_inputs(cmd, campaign_dir, wd):
    """Copy relative input files that live next to the campaign file into the job folder (see the module doc)."""
    wd = Path(wd); wd.mkdir(parents=True, exist_ok=True)
    out = []
    for c in cmd:
        try:
            if (c and not c.startswith("-") and not os.path.isabs(c) and not (wd / c).exists()
                    and (Path(campaign_dir) / c).is_file()):
                import shutil
                shutil.copy2(Path(campaign_dir) / c, wd / Path(c).name)
                c = Path(c).name
        except OSError:
            pass
        out.append(c)
    return out


def _run_one(job, cmd, wd, env):
    wd.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with open(wd / "stdout.log", "w") as out, open(wd / "stderr.log", "w") as err:
        rc = subprocess.call(cmd, cwd=wd, stdout=out, stderr=err, env=env)
    return rc, time.time() - t0


def run(spec, workers=2, force=False, log=print, use_mpi=False):
    jobs = {j["id"]: j for j in spec["jobs"]}
    order = topological_order(spec["jobs"])
    cdir = spec.get("_dir", os.getcwd())
    work = Path(cdir) / spec.get("workdir", "campaign_runs")
    work.mkdir(parents=True, exist_ok=True)
    man_path = work / "manifest.json"
    manifest = json.loads(man_path.read_text()) if man_path.exists() else {}
    keys = {}
    for k in order:
        keys[k] = cache_key(jobs[k], [keys[d] for d in jobs[k].get("after", [])])
    status = {}
    pending = list(order)
    env_base = dict(os.environ)
    src = str(Path(__file__).resolve().parents[1])
    env_base["PYTHONPATH"] = src + os.pathsep + env_base.get("PYTHONPATH", "")
    if use_mpi:
        from mpi4py.futures import MPIPoolExecutor as Pool
        pool = Pool()
    else:
        pool = ThreadPoolExecutor(max_workers=max(1, workers))
    running = {}
    try:
        while pending or running:
            for k in list(pending):
                if len(running) >= max(1, workers) and not use_mpi:
                    break                                   # start a job only when a worker is free
                deps = jobs[k].get("after", [])
                if any(status.get(d) in ("failed", "skipped") for d in deps):
                    status[k] = "skipped"; pending.remove(k)
                    manifest[k] = {"status": "skipped", "key": keys[k], "reason": "a dependency failed"}
                    log(f"[campaign] {k}: skipped (dependency failed)")
                    continue
                if not all(status.get(d) in ("done", "cached") for d in deps):
                    continue
                prev = manifest.get(k, {})
                if not force and prev.get("status") in ("done", "cached") and prev.get("key") == keys[k]:
                    status[k] = "cached"; pending.remove(k)
                    manifest[k]["status"] = "cached"
                    log(f"[campaign] {k}: cached")
                    continue
                env = dict(env_base); env.update({a: str(b) for a, b in jobs[k].get("env", {}).items()})
                cmd = _stage_inputs(_command(jobs[k], cdir), cdir, work / k)
                running[pool.submit(_run_one, jobs[k], cmd, work / k, env)] = k
                pending.remove(k)
                log(f"[campaign] {k}: started")
            if not running:
                if pending:
                    raise RuntimeError(f"campaign stalled with pending jobs {pending}")
                break
            done, _ = wait(list(running), return_when=FIRST_COMPLETED)
            for f in done:
                k = running.pop(f)
                rc, dt = f.result()
                status[k] = "done" if rc == 0 else "failed"
                manifest[k] = {"status": status[k], "key": keys[k], "returncode": rc, "seconds": round(dt, 3),
                               "command": jobs[k]["command"], "workdir": str(work / k)}
                log(f"[campaign] {k}: {status[k]} ({dt:.1f} s)")
                man_path.write_text(json.dumps(manifest, indent=1))
    finally:
        pool.shutdown()
    man_path.write_text(json.dumps(manifest, indent=1))
    return status, manifest


def _backend_job(name, res, wd):
    """The job description of catrina.schedulers from a campaign's resources."""
    from catrina import cluster, resources
    mem = res.get("mem")
    mb = resources.parse_memory(str(mem), "MB") if mem else 2048.0 * int(res.get("cpus", 1))
    return {"name": name, "cores": int(res.get("cpus", 1)), "memory_mb": mb,
            "minutes": cluster.walltime_minutes(res.get("time", "")) or 24 * 60,
            "queue": res.get("partition") or res.get("queue"), "account": res.get("account"),
            "out": f"{wd}/stdout.log", "err": f"{wd}/stderr.log", "gpus": res.get("gpus", 0)}


def _directives(kind, name, res, wd):
    if kind not in ("slurm", "pbs", "lsf"):
        from catrina import schedulers
        return schedulers.get(kind).directives(_backend_job(name, res, wd))
    cpus, mem, tim = res.get("cpus", 1), res.get("mem"), res.get("time")
    part, acct = res.get("partition") or res.get("queue"), res.get("account")
    if kind == "slurm":
        d = [f"#SBATCH --job-name={name}", "#SBATCH --nodes=1", "#SBATCH --ntasks=1", f"#SBATCH --cpus-per-task={cpus}",
             f"#SBATCH --output={wd}/stdout.log", f"#SBATCH --error={wd}/stderr.log"]
        d += [f"#SBATCH --mem={mem}"] if mem else []
        d += [f"#SBATCH --time={tim}"] if tim else []
        d += [f"#SBATCH --partition={part}"] if part else []
        d += [f"#SBATCH --account={acct}"] if acct else []
    elif kind == "lsf":
        d = [f"#BSUB -J {name}", f"#BSUB -n {cpus}", '#BSUB -R "span[hosts=1]"', f"#BSUB -o {wd}/stdout.log",
             f"#BSUB -e {wd}/stderr.log"]
        if mem:                                                     # LSF rusage in MB
            m = str(mem).upper().rstrip("B")
            mb = int(float(m[:-1]) * {"K": 1 / 1024, "M": 1, "G": 1024, "T": 1048576}[m[-1]]) if m[-1] in "KMGT" \
                else int(float(m))
            d.append(f'#BSUB -R "rusage[mem={mb}]"')
        if tim:                                                     # hh:mm[:ss] -> [hh:]mm
            t = str(tim).split(":")
            d.append(f"#BSUB -W {t[0]}:{t[1]}" if len(t) >= 2 else f"#BSUB -W {t[0]}")
        d += [f"#BSUB -q {part}"] if part else []
        d += [f"#BSUB -P {acct}"] if acct else []
    else:
        sel = f"select=1:ncpus={cpus}" + (f":mem={mem.lower().rstrip('b')}b" if mem else "")
        d = [f"#PBS -N {name[:15]}", f"#PBS -l {sel}", f"#PBS -o {wd}/stdout.log", f"#PBS -e {wd}/stderr.log"]
        d += [f"#PBS -l walltime={tim}"] if tim else []
        d += [f"#PBS -q {part}"] if part else []
        d += [f"#PBS -A {acct}"] if acct else []
    return d


def write_batch(spec, kind, force=False, log=print):
    """Write job scripts and submit.sh for a batch scheduler (slurm or pbs); returns the path of submit.sh and the
    list of job ids that will be submitted (jobs cached in the manifest are left out)."""
    from catrina import schedulers
    if kind not in ("slurm", "pbs", "lsf"):
        be = schedulers.get(kind)                         # raises for an unknown name
        if not be.supports_dependencies and any(j.get("after") for j in spec["jobs"]):
            raise ValueError(f"{be.title} has no job dependencies; run this campaign without --scheduler or "
                             f"with another scheduler")
    jobs = {j["id"]: j for j in spec["jobs"]}
    order = topological_order(spec["jobs"])
    cdir = spec.get("_dir", os.getcwd())
    work = (Path(cdir) / spec.get("workdir", "campaign_runs")).resolve()
    work.mkdir(parents=True, exist_ok=True)
    man_path = work / "manifest.json"
    manifest = json.loads(man_path.read_text()) if man_path.exists() else {}
    keys = {}
    for k in order:
        keys[k] = cache_key(jobs[k], [keys[d] for d in jobs[k].get("after", [])])
    src = str(Path(__file__).resolve().parents[1])
    todo = [k for k in order if force or not (manifest.get(k, {}).get("status") in ("done", "cached")
                                               and manifest[k].get("key") == keys[k])]
    sub = ["#!/bin/bash", "# generated by catrina-campaign; submits the jobs with their dependencies", "set -e",
           f"cd {shlex.quote(str(work))}"]
    for k in todo:
        wd = work / k
        wd.mkdir(parents=True, exist_ok=True)
        res = {**spec.get("resources", {}), **jobs[k].get("resources", {})}
        cmd = " ".join(shlex.quote(c) for c in _stage_inputs(_command(jobs[k], cdir), cdir, wd))
        env = "".join(f"export {a}={shlex.quote(str(b))}\n" for a, b in jobs[k].get("env", {}).items())
        body = ["#!/bin/bash"] + _directives(kind, f"{spec.get('name', 'catrina')}-{k}", res, wd) + [
            f"cd {shlex.quote(str(wd))}", f"export PYTHONPATH={shlex.quote(src)}${{PYTHONPATH:+:$PYTHONPATH}}",
            f"export OMP_NUM_THREADS={res.get('cpus', 1)}"]
        body += [str(x) for x in (res.get("setup") or [])]
        body += [env.rstrip("\n")] if env else []
        body += ["rm -f exitcode", f"{cmd}", "rc=$?", "echo $rc > exitcode", f"echo {keys[k]} > cachekey", "exit $rc"]
        (wd / "job.sh").write_text("\n".join(body) + "\n")
        os.chmod(wd / "job.sh", 0o755)                      # OAR and HTCondor execute the script itself
        if kind not in ("slurm", "pbs", "lsf"):
            schedulers.get(kind).wrap(wd / "job.sh", _backend_job(f"{spec.get('name', 'catrina')}-{k}", res, wd))
        deps = [d for d in jobs[k].get("after", []) if d in todo]
        var = "J_" + "".join(ch if ch.isalnum() else "_" for ch in k)
        dvars = ":".join("${J_" + "".join(ch if ch.isalnum() else "_" for ch in d) + "}" for d in deps)
        if kind not in ("slurm", "pbs", "lsf"):
            dnames = ["J_" + "".join(ch if ch.isalnum() else "_" for ch in d) for d in deps]
            sub.append(schedulers.get(kind).submit_line(var, str(wd / "job.sh"), dnames, ok_only=True))
        elif kind == "slurm":
            dep = f" --dependency=afterok:{dvars}" if deps else ""
            sub.append(f"{var}=$(sbatch --parsable{dep} {shlex.quote(str(wd / 'job.sh'))} | cut -d';' -f1)")
        elif kind == "lsf":
            cond = " && ".join("done(${J_" + "".join(ch if ch.isalnum() else "_" for ch in d) + "})" for d in deps)
            dep = f' -w "{cond}"' if deps else ""
            sub.append(f"{var}=$(bsub{dep} < {shlex.quote(str(wd / 'job.sh'))} | sed -E 's/^Job <([0-9]+)>.*/\\1/')")
        else:
            dep = f" -W depend=afterok:{dvars}" if deps else ""
            sub.append(f"{var}=$(qsub{dep} {shlex.quote(str(wd / 'job.sh'))})")
        sub.append(f'echo "{k} -> ${var}"')
    (work / "submit.sh").write_text("\n".join(sub) + "\n")
    os.chmod(work / "submit.sh", 0o755)
    for k in todo:
        manifest[k] = {"status": "submitted-script", "key": keys[k], "command": jobs[k]["command"],
                       "workdir": str(work / k), "scheduler": kind}
    man_path.write_text(json.dumps(manifest, indent=1))
    log(f"[campaign] wrote {len(todo)} {kind} job scripts and {work / 'submit.sh'}"
        + (f"; {len(order) - len(todo)} cached jobs left out" if len(todo) < len(order) else ""))
    return work / "submit.sh", todo


def collect(spec, log=print):
    """Read the exit codes written by batch job scripts into the manifest."""
    cdir = spec.get("_dir", os.getcwd())
    work = (Path(cdir) / spec.get("workdir", "campaign_runs")).resolve()
    man_path = work / "manifest.json"
    manifest = json.loads(man_path.read_text()) if man_path.exists() else {}
    status = {}
    for j in spec["jobs"]:
        k = j["id"]
        f = work / k / "exitcode"
        if f.exists():
            rc = int(f.read_text().split()[0])
            key = (work / k / "cachekey").read_text().strip() if (work / k / "cachekey").exists() else None
            manifest[k] = {**manifest.get(k, {}), "status": "done" if rc == 0 else "failed", "returncode": rc,
                           "key": key or manifest.get(k, {}).get("key")}
        status[k] = manifest.get(k, {}).get("status", "not run")
        log(f"[campaign] {k}: {status[k]}")
    man_path.write_text(json.dumps(manifest, indent=1))
    return status


def main(argv=None):
    """catrina-campaign: run a DAG of CATRINA jobs."""
    import argparse
    p = argparse.ArgumentParser(prog="catrina-campaign", description=main.__doc__)
    p.add_argument("campaign", help="campaign file (.json, .yaml)")
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    p.add_argument("--force", action="store_true", help="ignore the cache")
    p.add_argument("--mpi", action="store_true", help="distribute jobs over MPI ranks (mpi4py.futures)")
    p.add_argument("--dry-run", action="store_true", help="print the execution order and cache keys")
    p.add_argument("--scheduler", metavar="NAME",
                   help="write batch scripts with dependencies instead of running: slurm, lsf, pbs, pbspro, torque, "
                        "sge, oar, flux, htcondor (no dependencies), auto, or a site profile (catrina-submit "
                        "--clusters)")
    p.add_argument("--submit", action="store_true", help="with --scheduler: also run the generated submit.sh")
    p.add_argument("--collect", action="store_true", help="read the exit codes of batch jobs into the manifest")
    a = p.parse_args(argv)
    spec = load(a.campaign)
    if a.collect:
        st = collect(spec)
        return 0 if all(s in ("done", "cached") for s in st.values()) else 1
    if a.scheduler:
        path, _ = write_batch(spec, a.scheduler, a.force)
        if a.submit:
            return subprocess.call(["bash", str(path)])
        return 0
    if a.dry_run:
        for k in topological_order(spec["jobs"]):
            print(k)
        return 0
    status, _ = run(spec, a.workers, a.force, use_mpi=a.mpi)
    return 0 if all(s in ("done", "cached") for s in status.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
