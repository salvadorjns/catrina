"""CATRINA on a cluster: job cards, batch scripts, submission, and the job runner ("the brain").

A *job card* (``*.cjob``) says what CATRINA must compute and with which resources::

    %job
      name      al3_dcb
      cluster   nibi            # nibi | miztli | slurm | lsf | pbs | local
      account   def-myprof      # Slurm account (Alliance: def-<PI>, rrg-..., ...)
      queue     q_hpc           # LSF queue / Slurm partition / PBS queue (optional on Slurm)
      cores     32
      memory    120GB           # whole job; or  memory_per_core 4GB
      walltime  24:00:00
      scratch   auto            # auto, a folder, or none
      email     me@example.org  # optional
    end
    %files
      al3.gbw
    end
    %run
      catrina-engine al3.gbw --dhf-interaction breit --post-hf gccsd
      catrina-sum al3_catrina_v1.0.0_artifacts
    end

``catrina-submit job.cjob`` checks the card (every program and option, every input file), writes the batch script
for the cluster's scheduler (Slurm, LSF or PBS) and submits it; ``--dry-run`` only writes it, ``--local`` runs the
card now on this computer.  Inside the job the script calls ``catrina-run job.cjob``: it fixes the cores and the
memory of every step (``CATRINA_NPROCS``, ``CATRINA_MEMORY``), copies the inputs to the scratch folder, runs the
steps one after the other with the CATRINA installation, copies everything back and writes
``<name>.catrina_job.log``.  From a desktop, ``catrina-submit job.cjob --remote user@host:folder`` copies the card
and its files with ssh/scp, submits on the cluster and ``--fetch`` brings the results back.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

from catrina import programs, resources

PROFILES = {
    # Digital Research Alliance of Canada, Nibi: Slurm, an account is mandatory, $SCRATCH for jobs; the default
    # memory is only 256 MB per core, so the card's memory is always requested explicitly.
    "nibi": {"scheduler": "slurm", "need_account": True, "scratch": "$SCRATCH", "host": "nibi.alliancecan.ca",
             "default_queue": "", "notes": "Alliance Canada (Nibi): Slurm; --account def-<PI> required"},
    # UNAM, Miztli: LSF (bsub), queues q_htc / q_hpc / q_residual / q_gpu / q_16p_256g / q_32p_256g;
    # jobs may only use $TMPU (Lustre, purged periodically); one node for shared-memory programs.
    "miztli": {"scheduler": "lsf", "need_account": False, "scratch": "$TMPU", "host": "",
               "default_queue": "q_htc", "notes": "UNAM (Miztli): LSF; run from $TMPU, results copied back"},
    "slurm": {"scheduler": "slurm", "need_account": False, "scratch": "", "host": "", "default_queue": ""},
    "lsf": {"scheduler": "lsf", "need_account": False, "scratch": "", "host": "", "default_queue": ""},
    "pbs": {"scheduler": "pbs", "need_account": False, "scratch": "", "host": "", "default_queue": ""},
    "local": {"scheduler": "local", "need_account": False, "scratch": "", "host": "", "default_queue": ""},
}

JOB_KEYS = {"name", "cluster", "account", "queue", "partition", "cores", "memory", "memory_per_core", "walltime",
            "scratch", "email", "catrina", "modules", "stop_on_error", "nodes", "gpus", "exclusive", "extra"}


class CardError(ValueError):
    pass


# ----------------------------------------------------------------------------------------------- card
def parse_card(text, origin="card"):
    """Return {'job': {...}, 'files': [...], 'run': [[prog, args...], ...], 'setup': [...]}."""
    job, files, run, setup = {}, [], [], []
    block = None
    for n, raw in enumerate(text.splitlines(), 1):
        s = raw.strip()
        if not s or s.startswith("#"):
            continue
        s = s.split("#", 1)[0].strip() if block in (None, "job", "files") else re.sub(r"\s+#.*$", "", s)
        if not s:
            continue
        low = s.lower()
        if low.startswith("%"):
            name = low[1:].split()[0]
            if name not in ("job", "files", "run", "setup"):
                raise CardError(f"{origin}:{n}: unknown block %{name} (use %job, %files, %setup, %run)")
            block = name
            continue
        if low == "end":
            block = None
            continue
        if block == "job":
            parts = s.split(None, 1)
            k = parts[0].lower().replace("-", "_")
            k = {"time": "walltime", "ram": "memory", "nprocs": "cores", "cpus": "cores",
                 "mem": "memory", "mem_per_cpu": "memory_per_core"}.get(k, k)
            if k not in JOB_KEYS:
                raise CardError(f"{origin}:{n}: unknown %job key '{parts[0]}' ({', '.join(sorted(JOB_KEYS))})")
            job[k] = parts[1].strip() if len(parts) > 1 else ""
        elif block == "files":
            files += shlex.split(s)
        elif block == "run":
            toks = shlex.split(s)
            if toks:
                run.append(toks)
        elif block == "setup":
            setup.append(s)
        else:
            raise CardError(f"{origin}:{n}: text outside a block: '{s}'")
    # 'end' is optional: a new %block or the end of the file closes a block
    if not run:
        raise CardError(f"{origin}: the %run block is empty - nothing to compute")
    return {"job": job, "files": files, "run": run, "setup": setup}


def walltime_minutes(text):
    s = str(text).strip()
    if not s:
        return None
    m = re.fullmatch(r"(?:(\d+)-)?(\d+):(\d{1,2})(?::(\d{1,2}))?", s)
    if m:
        d, h, mi, se = (int(x) if x else 0 for x in m.groups())
        if m.group(4) is None:      # H:MM
            return d * 1440 + h * 60 + mi
        return d * 1440 + h * 60 + mi + (1 if se else 0)
    m = re.fullmatch(r"(\d+(?:\.\d+)?)\s*([hmd])", s.lower())
    if m:
        v = float(m.group(1)); return int(round(v * {"h": 60, "m": 1, "d": 1440}[m.group(2)]))
    raise CardError(f"walltime '{text}' not understood (examples: 24:00:00, 2-00:00:00, 90m, 12h)")


def resolved_job(card):
    """Defaults and derived values of the %job block (cores, memory in MB, minutes, scheduler, scratch)."""
    j = dict(card["job"])
    cl = (j.get("cluster") or "local").lower()
    if cl not in PROFILES:
        raise CardError(f"cluster '{cl}' unknown ({', '.join(PROFILES)})")
    prof = PROFILES[cl]
    out = {"name": re.sub(r"[^A-Za-z0-9_.-]", "_", j.get("name") or "catrina_job"), "cluster": cl,
           "scheduler": prof["scheduler"], "account": j.get("account", ""),
           "queue": j.get("queue") or j.get("partition") or prof.get("default_queue", ""),
           "email": j.get("email", ""), "modules": j.get("modules", ""), "extra": j.get("extra", ""),
           "stop_on_error": str(j.get("stop_on_error", "yes")).lower() not in ("no", "false", "0"),
           "catrina": j.get("catrina", ""), "gpus": int(j.get("gpus", 0) or 0),
           "exclusive": str(j.get("exclusive", "no")).lower() in ("yes", "true", "1")}
    try:
        out["cores"] = int(j.get("cores", 1))
    except ValueError:
        raise CardError(f"cores '{j.get('cores')}' is not a whole number")
    if out["cores"] < 1:
        raise CardError("cores must be at least 1")
    if j.get("memory") and j.get("memory_per_core"):
        raise CardError("give memory (whole job) or memory_per_core, not both")
    try:
        if j.get("memory"):
            out["memory_mb"] = resources.parse_memory(j["memory"], "MB")
        elif j.get("memory_per_core"):
            out["memory_mb"] = resources.parse_memory(j["memory_per_core"], "MB") * out["cores"]
        else:
            out["memory_mb"] = 2048.0 * out["cores"]      # 2 GB per core when the card says nothing
            out["memory_default"] = True
    except ValueError as exc:
        raise CardError(str(exc))
    out["minutes"] = walltime_minutes(j.get("walltime", "")) or (24 * 60)
    sc = j.get("scratch", "auto").strip()
    out["scratch"] = prof["scratch"] if sc.lower() == "auto" else ("" if sc.lower() in ("none", "no") else sc)
    if prof["need_account"] and not out["account"]:
        raise CardError(f"cluster {cl}: 'account' is required (e.g. account def-yourPI)")
    if prof["scheduler"] == "lsf" and not out["queue"]:
        raise CardError("LSF clusters need a queue (e.g. queue q_hpc)")
    # CATRINA itself keeps 10 % of the memory free so that the scheduler never kills the job at the limit
    out["catrina_memory_mb"] = int(0.90 * out["memory_mb"])
    return out


# ----------------------------------------------------------------------------------------------- checks
def _parser_for(program):
    if program == "catrina-engine":
        from catrina.engine.cli_parser import parser
        return parser()
    if program == "catrina-scf":
        from catrina.scf_cli import build_parser
        return build_parser()
    if program == "catrina-job":
        return _JobParser()
    return None


def _is_input_file(path):
    p = Path(path)
    if not p.is_file() or p.suffix.lower() == ".cjob":
        return False
    if p.suffix.lower() == ".cin":
        return True
    try:
        return any(l.lstrip().startswith("!") for l in p.read_text(errors="replace").splitlines()[:200])
    except Exception:
        return False


def _input_defaults(path: Path):
    """Cores, memory, cluster settings and the extra files of a CATRINA input file."""
    from catrina import inputfile
    steps = inputfile.parse(path.read_text(errors="replace"), path.name)
    r = inputfile.resolve(steps, path.parent.resolve(), path.stem)
    files = []
    for st in steps:
        g = st.geometry or {}
        if g.get("kind") == "file":
            files.append(g["file"])
        for k in ("moinp", "pointcharges"):
            for v in st.blocks.get(k, [])[:1]:
                files.append(inputfile._unq(v))
        for blk in ("fde", "embedding"):
            for k, v in inputfile._kv(st.blocks.get(blk, [])):
                if k in ("environment", "env"):
                    files.append(v)
        for x in st.scf_args:
            if x.startswith("file:") or "file:" in x:
                for part in x.split(";"):
                    part = part.strip()
                    if "file:" in part:
                        f = Path(part.split("file:", 1)[1])
                        files.append(str(f.relative_to(path.parent.resolve())) if f.is_absolute() and
                                     f.is_relative_to(path.parent.resolve()) else str(f))
    return {"cores": r.get("cores"), "memory_mb": r.get("memory_mb"), "cluster_keys": r.get("cluster", {}),
            "files": [f for f in dict.fromkeys(files) if (path.parent / f).exists() or Path(f).exists()]}


class _JobParser:
    """Checks a catrina-job step of a card: options, and the input file itself when it is there."""
    def parse_args(self, args):
        import argparse
        from catrina import inputfile
        ap = argparse.ArgumentParser(prog="catrina-job")
        ap.add_argument("input")
        ap.add_argument("--check", action="store_true")
        ap.add_argument("--nprocs", "--cores", type=int)
        ap.add_argument("--memory", "--ram")
        a = ap.parse_args(args)
        f = Path(a.input)
        if f.is_file():
            try:
                steps = inputfile.parse(f.read_text(errors="replace"), f.name)
                inputfile.resolve(steps, f.parent.resolve(), f.stem)
            except inputfile.InputError as exc:
                print(f"catrina-job: {exc}", file=sys.stderr)
                raise SystemExit(2)
        return a


def check_card(card, base: Path):
    """Problems found before anything is queued: unknown programs, wrong options, missing inputs."""
    problems = []
    names = set(card["files"])
    for f in card["files"]:
        if not (base / f).exists() and not Path(f).is_absolute():
            problems.append(f"%files: {f} not found in {base}")
    produced = set()
    for i, toks in enumerate(card["run"], 1):
        prog, args = toks[0], toks[1:]
        if prog not in programs.ENTRY:
            problems.append(f"%run step {i}: '{prog}' is not a CATRINA program")
            continue
        if prog not in programs.BATCH:
            problems.append(f"%run step {i}: {prog} needs a display and cannot run in a batch job")
            continue
        p = _parser_for(prog)
        if p is not None:
            import contextlib, io
            err = io.StringIO()
            try:
                with contextlib.redirect_stderr(err):
                    p.parse_args(args)
            except SystemExit:
                msg = err.getvalue().strip().splitlines()
                problems.append(f"%run step {i} ({prog}): {msg[-1] if msg else 'invalid options'}")
        # the first positional argument is usually the input file of the step
        pos = [a for a in args if not a.startswith("-")]
        if pos and prog in ("catrina-engine", "catrina-scf", "catrina-qb"):
            f = pos[0]
            if not f.startswith("smiles:") and f not in names and not (base / f).exists() and f not in produced:
                problems.append(f"%run step {i}: input {f} is neither in %files nor next to the card")
        produced.update(pos)
    return problems


# ----------------------------------------------------------------------------------------------- scripts
def _hhmmss(minutes):
    return f"{minutes // 60:d}:{minutes % 60:02d}:00"


def _lsf_memory_limit(mb):
    """(value, unit) for '#BSUB -M': LSF counts -M in LSF_UNIT_FOR_LIMITS of lsf.conf, and in KB when the
    setting is absent (LSF 9.1 on Miztli: 'bsub -M 64000' is 62 MB, not 64 GB). CATRINA_LSF_UNIT overrides."""
    unit = os.environ.get("CATRINA_LSF_UNIT", "").upper()
    if not unit:
        unit = "KB"
        confs = [Path(os.environ["LSF_ENVDIR"]) / "lsf.conf"] if os.environ.get("LSF_ENVDIR") else []
        confs += [Path("/usr/share/lsf/conf/lsf.conf"), Path("/etc/lsf.conf")]
        for c in confs:
            try:
                for line in c.read_text(errors="replace").splitlines():
                    m = re.match(r"\s*LSF_UNIT_FOR_LIMITS\s*=\s*\"?(\w+)", line)
                    if m:
                        unit = m.group(1).upper()
                break
            except OSError:
                continue
    factor = {"KB": 1024, "MB": 1, "GB": 1 / 1024, "TB": 1 / 1024 ** 2}.get(unit, 1024)
    return max(1, int(mb * factor)), unit


def render_script(card, card_name, catrina_home, job=None):
    """The batch script (bash) for the card's scheduler."""
    j = job or resolved_job(card)
    name, cores, mem = j["name"], j["cores"], int(round(j["memory_mb"]))
    L = ["#!/bin/bash"]
    if j["scheduler"] == "slurm":
        L += [f"#SBATCH --job-name={name}", "#SBATCH --nodes=1", "#SBATCH --ntasks=1",
              f"#SBATCH --cpus-per-task={cores}", f"#SBATCH --mem={mem}M", f"#SBATCH --time={_hhmmss(j['minutes'])}",
              f"#SBATCH --output={name}-%j.out", f"#SBATCH --error={name}-%j.err",
              "#SBATCH --signal=B:USR1@300"]          # 5 min before the time limit: save and copy the results back
        if j["account"]:
            L.append(f"#SBATCH --account={j['account']}")
        if j["queue"]:
            L.append(f"#SBATCH --partition={j['queue']}")
        if j["gpus"]:
            L.append(f"#SBATCH --gpus-per-node={j['gpus']}")
        if j["exclusive"]:
            L.append("#SBATCH --exclusive")
        if j["email"]:
            L += [f"#SBATCH --mail-user={j['email']}", "#SBATCH --mail-type=END,FAIL"]
    elif j["scheduler"] == "lsf":
        per_core = max(1, int(mem / cores))
        if j["cluster"] == "miztli":
            # as in the ORCA scripts that run on Miztli: all cores on one node (ptile) and -M = memory of the node
            L += [f"#BSUB -J {name}", f"#BSUB -q {j['queue']}", f"#BSUB -n {cores}",
                  f'#BSUB -R "span[ptile={cores}]"',
                  "#BSUB -M {}        # {} MB for the whole job, in the unit of lsf.conf ({})".format(
                      _lsf_memory_limit(mem)[0], mem, _lsf_memory_limit(mem)[1]),
                  f"#BSUB -W {j['minutes'] // 60:d}:{j['minutes'] % 60:02d}",
                  f"#BSUB -o {name}.%J.out", f"#BSUB -e {name}.%J.err", "#BSUB -wa USR1", "#BSUB -wt 5"]
        else:
            L += [f"#BSUB -J {name}", f"#BSUB -q {j['queue']}", f"#BSUB -n {cores}", '#BSUB -R "span[hosts=1]"',
                  f'#BSUB -R "rusage[mem={per_core}]"', f"#BSUB -W {j['minutes'] // 60:d}:{j['minutes'] % 60:02d}",
                  f"#BSUB -oo {name}.out", f"#BSUB -eo {name}.err", "#BSUB -wa USR1", "#BSUB -wt 5"]
        if j["email"]:
            L += [f"#BSUB -u {j['email']}", "#BSUB -N"]
        if j["exclusive"]:
            L.append("#BSUB -x")
    elif j["scheduler"] == "pbs":
        L += [f"#PBS -N {name}", f"#PBS -l nodes=1:ppn={cores}", f"#PBS -l mem={mem}mb",
              f"#PBS -l walltime={_hhmmss(j['minutes'])}", f"#PBS -o {name}.out", f"#PBS -e {name}.err"]
        if j["queue"]:
            L.append(f"#PBS -q {j['queue']}")
        if j["account"]:
            L.append(f"#PBS -A {j['account']}")
        if j["email"]:
            L += [f"#PBS -M {j['email']}", "#PBS -m ae"]
    if j["extra"]:
        L.append(j["extra"])
    L += ["", f"# written by catrina-submit {_dt.datetime.now():%Y-%m-%d %H:%M} from {card_name}",
          "set -u",
          'cd "${SLURM_SUBMIT_DIR:-${LS_SUBCWD:-${PBS_O_WORKDIR:-$PWD}}}"',
          f'export CATRINA_HOME="{catrina_home}"',
          f"export CATRINA_NPROCS={cores}",
          f"export CATRINA_MEMORY={j['catrina_memory_mb']}MB",
          "export CATRINA_NO_GUI=1 MPLBACKEND=Agg QT_QPA_PLATFORM=offscreen"]
    if j["modules"]:
        L.append(f"module load {j['modules']} 2>/dev/null || true")
    for s in card.get("setup", []):
        L.append(s)
    if os.environ.get("PYTHONPATH") and not (Path(catrina_home) / "bin" / "catrina-run").exists():
        L.append(f'export PYTHONPATH="{os.environ["PYTHONPATH"]}"')
    # exec: the runner itself receives the scheduler's warning signal (USR1/TERM) and copies the results back
    L += [f'exec {runner_command(catrina_home)} "{card_name}"', ""]
    return "\n".join(L)


def catrina_home():
    """Folder of this installation that holds bin/catrina-run (portable bundle, venv or source tree)."""
    env = os.environ.get("CATRINA_HOME")
    if env and (Path(env) / "bin" / "catrina-run").exists():
        return Path(env)
    exe = Path(sys.executable).resolve()
    for cand in (exe.parent.parent, exe.parent.parent.parent, Path(sys.prefix)):
        if (cand / "bin" / "catrina-run").exists():
            return cand
    return Path(sys.prefix)


def runner_command(home: Path):
    """How the batch script starts catrina-run: the installation's bin/catrina-run, else this Python."""
    if (Path(home) / "bin" / "catrina-run").exists():
        return '"$CATRINA_HOME/bin/catrina-run"'
    return f'"{sys.executable}" -X utf8 -m catrina.programs catrina-run'


# ----------------------------------------------------------------------------------------------- submit
def _submit_command(sched, script, after=""):
    """The submission command; after = job id(s) (comma list) that must end first (any exit state), so jobs
    run one after the other: Slurm --dependency=afterany, LSF -w ended(), PBS -W depend=afterany."""
    ids = [x.strip() for x in str(after or "").replace(":", ",").split(",") if x.strip()]
    if sched == "slurm":
        return ["sbatch"] + (["--dependency=afterany:" + ":".join(ids)] if ids else []) + [script]
    if sched == "lsf":
        w = (" -w " + shlex.quote(" && ".join(f"ended({i})" for i in ids))) if ids else ""
        return ["sh", "-c", f"bsub{w} < {shlex.quote(script)}"]
    return ["qsub"] + (["-W", "depend=afterany:" + ":".join(ids)] if ids else []) + [script]


def _job_id(sched, out):
    pats = {"slurm": r"Submitted batch job (\d+)", "lsf": r"Job <(\d+)>", "pbs": r"^(\S+)"}
    m = re.search(pats[sched], out.strip(), re.M)
    return m.group(1) if m else None


def submit(card_path, dry_run=False, local=False, log=print, after=""):
    card_path = Path(card_path).resolve()
    base = card_path.parent
    card = parse_card(card_path.read_text(), card_path.name)
    j = resolved_job(card)
    probs = check_card(card, base)
    if probs:
        raise CardError("the card has problems, nothing was submitted:\n  " + "\n  ".join(probs))
    if j.get("memory_default"):
        log(f"[catrina-submit] no memory in the card: {resources.format_memory(j['memory_mb'])} "
            f"(2 GB per core) requested")
    if local or j["scheduler"] == "local":
        log(f"[catrina-submit] running {card_path.name} here ({j['cores']} cores, "
            f"{resources.format_memory(j['catrina_memory_mb'])})")
        return {"job_id": None, "status": "ran locally", "rc": run_card(card_path)}
    home = Path(j["catrina"]) if j["catrina"] else catrina_home()
    script = base / f"{j['name']}.job.sh"
    script.write_text(render_script(card, card_path.name, home, j))
    script.chmod(0o755)
    log(f"[catrina-submit] {j['scheduler']} script: {script}")
    if dry_run:
        return {"job_id": None, "status": "dry run", "script": str(script)}
    if str(after).strip().lower() == "last":
        after = _last_job_id(base)
    sub = _submit_command(j["scheduler"], script.name, after)
    if shutil.which(sub[0] if sub[0] != "sh" else "bsub") is None:
        raise CardError(f"{sub[0] if sub[0] != 'sh' else 'bsub'} not found: run catrina-submit on a login node of "
                        f"the cluster, or use --remote user@host from your computer")
    p = subprocess.run(sub, cwd=base, capture_output=True, text=True)
    if p.returncode != 0:
        raise CardError(f"the scheduler refused the job: {(p.stderr or p.stdout).strip()}")
    jid = _job_id(j["scheduler"], p.stdout)
    rec = {"job_id": jid, "scheduler": j["scheduler"], "cluster": j["cluster"], "card": card_path.name,
           "script": script.name, "submitted": _dt.datetime.now().isoformat(timespec="seconds"),
           "cores": j["cores"], "memory_mb": j["memory_mb"], "minutes": j["minutes"]}
    (base / f"{j['name']}.submitted.json").write_text(json.dumps(rec, indent=1))
    log(f"[catrina-submit] job {jid} submitted ({j['cores']} cores, {resources.format_memory(j['memory_mb'])}, "
        f"{_hhmmss(j['minutes'])})" + (f"; it starts after job(s) {after} end" if after else ""))
    try:
        (Path.home() / ".catrina_last_job").write_text(f"{jid}\n")
    except OSError:
        pass
    return rec


def _last_job_id(base):
    """The job this user submitted last with catrina-submit (for --after last)."""
    p = Path.home() / ".catrina_last_job"
    if not p.exists():
        raise CardError("--after last: no job submitted before with catrina-submit")
    return p.read_text().strip()


def status(card_or_id, cancel=False):
    rec = None
    p = Path(card_or_id)
    if p.exists() and p.suffix == ".json":
        rec = json.loads(p.read_text())
    elif p.exists():
        card = parse_card(p.read_text(), p.name)
        j = resolved_job(card)
        f = p.parent / f"{j['name']}.submitted.json"
        rec = json.loads(f.read_text()) if f.exists() else None
    if rec is None:
        sched = "slurm" if shutil.which("squeue") else "lsf" if shutil.which("bjobs") else "pbs"
        rec = {"job_id": str(card_or_id), "scheduler": sched}
    jid, s = rec["job_id"], rec["scheduler"]
    if cancel:
        cmd = {"slurm": ["scancel", jid], "lsf": ["bkill", jid], "pbs": ["qdel", jid]}[s]
    else:
        cmd = {"slurm": ["squeue", "-j", jid, "-o", "%i %T %M %l %C %m %R"], "lsf": ["bjobs", jid],
               "pbs": ["qstat", jid]}[s]
        if s == "slurm" and shutil.which("sacct"):
            cmd = ["sacct", "-j", jid, "--format=JobID,State,Elapsed,Timelimit,AllocCPUS,ReqMem,MaxRSS", "-X"]
    p = subprocess.run(cmd, capture_output=True, text=True)
    return (p.stdout + p.stderr).strip()


# ----------------------------------------------------------------------------------------------- remote
def _ssh(host, cmd, check=True):
    p = subprocess.run(["ssh", "-o", "BatchMode=yes", host, cmd], capture_output=True, text=True)
    if check and p.returncode != 0:
        raise CardError(f"ssh {host}: {(p.stderr or p.stdout).strip()}")
    return p.stdout


def remote_submit(card_path, target, remote_catrina="", dry_run=False, log=print):
    """Copy the card and its files to user@host:folder, then run catrina-submit there."""
    card_path = Path(card_path).resolve()
    card = parse_card(card_path.read_text(), card_path.name)
    resolved_job(card)
    probs = check_card(card, card_path.parent)
    if probs:
        raise CardError("the card has problems, nothing was copied:\n  " + "\n  ".join(probs))
    host, _, folder = target.partition(":")
    folder = folder or f"catrina_jobs/{resolved_job(card)['name']}"
    files = [card_path] + [card_path.parent / f for f in card["files"]]
    sub = (f"{remote_catrina.rstrip('/')}/bin/catrina-submit" if remote_catrina else "catrina-submit")
    cmds = [["ssh", host, f"mkdir -p {shlex.quote(folder)}"],
            ["scp", "-q", *map(str, files), f"{host}:{folder}/"],
            ["ssh", host, f"cd {shlex.quote(folder)} && {sub} {shlex.quote(card_path.name)}"
             + (" --dry-run" if dry_run else "")]]
    out = []
    for c in cmds:
        log("[catrina-submit] " + " ".join(shlex.quote(x) for x in c))
        p = subprocess.run(c, capture_output=True, text=True)
        out.append(p.stdout)
        if p.returncode != 0:
            raise CardError(f"{c[0]} failed: {(p.stderr or p.stdout).strip()}")
    (card_path.parent / f"{resolved_job(card)['name']}.remote.json").write_text(json.dumps(
        {"host": host, "folder": folder, "catrina": remote_catrina}, indent=1))
    return "".join(out)


def remote_fetch(card_path, log=print):
    card_path = Path(card_path).resolve()
    card = parse_card(card_path.read_text(), card_path.name)
    name = resolved_job(card)["name"]
    rec = json.loads((card_path.parent / f"{name}.remote.json").read_text())
    dest = card_path.parent / f"{name}_results"
    dest.mkdir(exist_ok=True)
    if shutil.which("rsync"):
        c = ["rsync", "-a", f"{rec['host']}:{rec['folder']}/", str(dest) + "/"]
    else:
        c = ["scp", "-q", "-r", f"{rec['host']}:{rec['folder']}/.", str(dest)]
    log("[catrina-submit] " + " ".join(c))
    p = subprocess.run(c, capture_output=True, text=True)
    if p.returncode != 0:
        raise CardError(f"{c[0]} failed: {(p.stderr or p.stdout).strip()}")
    return dest


# ----------------------------------------------------------------------------------------------- the runner
def run_card(card_path):
    """Execute the %run steps of a card (inside the batch job, or with --local)."""
    card_path = Path(card_path).resolve()
    base = card_path.parent
    card = parse_card(card_path.read_text(), card_path.name)
    j = resolved_job(card)
    r = resources.apply(int(os.environ.get("CATRINA_NPROCS") or j["cores"]),
                        os.environ.get("CATRINA_MEMORY") or f"{j['catrina_memory_mb']}MB", pyscf=False)
    jobid = os.environ.get("SLURM_JOB_ID") or os.environ.get("LSB_JOBID") or os.environ.get("PBS_JOBID") or "local"
    work = base
    scratch = os.path.expandvars(j["scratch"]) if j["scratch"] else ""
    if scratch and "$" not in scratch and Path(scratch).is_dir():
        work = Path(scratch) / "catrina_jobs" / f"{j['name']}_{jobid}"
        work.mkdir(parents=True, exist_ok=True)
        for f in [card_path.name] + card["files"]:
            src = base / f
            if src.is_dir():
                shutil.copytree(src, work / f, dirs_exist_ok=True)
            elif src.exists():
                shutil.copy2(src, work / f)
    logp = base / f"{j['name']}.catrina_job.log"
    t_all = time.time()
    rows = []
    with open(logp, "a", encoding="utf-8") as L:
        def w(s):
            L.write(s + "\n"); L.flush(); print(s, flush=True)
        w("=" * 78)
        w(f" CATRINA job {j['name']}  ({j['cluster']}, {j['scheduler']} job {jobid})")
        w(f" started {_dt.datetime.now():%Y-%m-%d %H:%M:%S} on {os.uname().nodename}")
        w(f" cores {r['cores']}   memory for CATRINA {resources.format_memory(r['memory_mb'] or 0)}   "
          f"({r['source']})")
        w(f" working folder {work}")
        w("=" * 78)
        rc_all = 0
        import signal as _sig
        state = {"child": None, "copied": False}

        def copy_back():
            if work == base or state["copied"]:
                return
            state["copied"] = True
            for item in work.iterdir():
                dst = base / item.name
                try:
                    if item.is_dir():
                        shutil.copytree(item, dst, dirs_exist_ok=True)
                    elif item.name != card_path.name:
                        shutil.copy2(item, dst)
                except OSError as exc:
                    w(f"[job] could not copy {item.name} back: {exc}")
            w(f"[job] results copied from {work} to {base}")

        def on_signal(signum, _frame):
            # the time limit is near (Slurm --signal, LSF -wa) or the job is being cancelled: stop the running
            # step (its checkpoint is already on disk), copy everything back, and leave a restartable job
            name_ = _sig.Signals(signum).name
            w(f"[job] received {name_}: stopping the running step and saving the results")
            ch = state["child"]
            if ch is not None and ch.poll() is None:
                try:
                    os.killpg(ch.pid, _sig.SIGTERM)          # the step and every program it started
                except Exception:
                    ch.terminate()
                try:
                    ch.wait(timeout=60)
                except Exception:
                    try:
                        os.killpg(ch.pid, _sig.SIGKILL)
                    except Exception:
                        ch.kill()
            copy_back()
            w("[job] INTERRUPTED - submit the same job again to continue (finished steps are reused and an "
              "optimization continues from its last geometry)")
            (base / f"{j['name']}.catrina_job.json").write_text(json.dumps(
                {"job": j, "job_id": jobid, "steps": rows, "rc": 143, "interrupted_by": name_, "resources": r},
                indent=1, default=str))
            os._exit(143)
        for sg in (_sig.SIGTERM, _sig.SIGUSR1, _sig.SIGINT, _sig.SIGXCPU):
            try:
                _sig.signal(sg, on_signal)
            except (ValueError, OSError):
                pass
        for i, toks in enumerate(card["run"], 1):
            prog, args = toks[0], toks[1:]
            cmd = programs.command(prog, args)
            w(f"[step {i}/{len(card['run'])}] {' '.join(shlex.quote(t) for t in toks)}")
            t0 = time.time()
            out = work / f"{j['name']}.step{i:02d}.out"
            with open(out, "w") as fo:
                p = subprocess.Popen(cmd, cwd=work, stdout=fo, stderr=subprocess.STDOUT, start_new_session=True)
                state["child"] = p
                p.wait()
                state["child"] = None
            dt = time.time() - t0
            rows.append({"step": i, "command": toks, "rc": p.returncode, "seconds": round(dt, 1)})
            w(f"[step {i}] exit code {p.returncode} after {dt:.1f} s (output: {out.name})")
            if p.returncode != 0:
                rc_all = p.returncode
                try:
                    tail = out.read_text(errors="replace").strip().splitlines()[-5:]
                    for t in tail:
                        w("    | " + t)
                except Exception:
                    pass
                if j["stop_on_error"]:
                    w("[job] stop_on_error: the remaining steps are not run")
                    break
        copy_back()
        w(f"[job] {'finished' if rc_all == 0 else 'FAILED'} after {time.time() - t_all:.1f} s")
    (base / f"{j['name']}.catrina_job.json").write_text(json.dumps(
        {"job": j, "job_id": jobid, "steps": rows, "rc": rc_all, "resources": r}, indent=1, default=str))
    return rc_all


# ----------------------------------------------------------------------------------------------- bundle
def pack_main(argv=None):
    """catrina-pack: describe this installation (used by the portable bundle and the manual)."""
    ap = argparse.ArgumentParser(prog="catrina-pack", description="Show what this CATRINA installation contains.")
    ap.parse_args(argv)
    import platform
    home = catrina_home()
    print(f"CATRINA installation : {home}")
    print(f"Python               : {sys.version.split()[0]} ({sys.executable})")
    print(f"glibc                : {' '.join(platform.libc_ver())}")
    # every library is loaded in its own process with a time limit: a library that hangs on this machine is
    # reported (with the place where it hangs) instead of freezing the check
    timeout = float(os.environ.get("CATRINA_PACK_TIMEOUT", "180"))
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               NUMBA_NUM_THREADS="1", MPLBACKEND="Agg", QT_QPA_PLATFORM="offscreen")
    probe = ("import faulthandler, sys, time; faulthandler.dump_traceback_later({t}, exit=True); t0 = time.time(); "
             "m = __import__(sys.argv[1]); print(getattr(m, '__version__', 'ok'), '%.1f s' % (time.time() - t0))")
    for mod in ("numpy", "scipy", "pyscf", "h5py", "zquatev", "jax", "numba", "rdkit", "PySide6", "block2", "vtk"):
        print(f"  {mod:12s} ", end="", flush=True)
        try:
            flags = ["-E", "-s"] if sys.flags.ignore_environment else []
            p = subprocess.run([sys.executable, *flags, "-c", probe.format(t=timeout), mod], env=env,
                               capture_output=True, text=True, timeout=timeout + 30)
        except subprocess.TimeoutExpired:
            print(f"HUNG for more than {timeout:.0f} s while loading")
            continue
        if p.returncode == 0:
            print(p.stdout.strip())
        else:
            err = (p.stderr or "").strip().splitlines()
            if "Timeout" in (p.stderr or "") or "Thread" in (p.stderr or "")[:200]:
                print(f"HUNG for more than {timeout:.0f} s while loading; where it was:")
                for l in err[-12:]:
                    print("      " + l)
            else:
                last = err[-1] if err else f"exit code {p.returncode}"
                print(f"not available ({last[:110]})")
    r = resources.resolve()
    print(f"Resources now        : {r['cores']} cores, "
          f"{resources.format_memory(r['memory_mb']) if r['memory_mb'] else '?'} ({r['source']})")
    return 0


# ----------------------------------------------------------------------------------------------- CLIs
EXAMPLE = """%job
  name      h2_test
  cluster   nibi            # nibi | miztli | slurm | lsf | pbs | local
  account   def-yourpi
  cores     8
  memory    16GB
  walltime  02:00:00
end
%files
  h2.gbw
end
%run
  catrina-engine h2.gbw --post-hf gccsd
  catrina-sum h2_catrina_v1.0.0_artifacts
end
"""


def card_from_command(command, *, cluster="local", account="", queue="", cores=1, memory="", memory_per_core="",
                      walltime="24:00:00", name="", email="", files=(), catrina=""):
    """A card built from plain command-line options: the usual way, no card file to write by hand.
    ``command`` is one CATRINA command (list) or a bash script whose lines are CATRINA commands."""
    if len(command) == 1 and Path(command[0]).suffix in (".sh", ".bash", ".txt") and Path(command[0]).is_file():
        steps = [shlex.split(l) for l in Path(command[0]).read_text().splitlines()
                 if l.strip() and not l.strip().startswith("#") and not l.strip().startswith("set ")]
    else:
        steps = [list(command)]
    if not steps or not steps[0]:
        raise CardError("nothing to run: give a CATRINA command after --, e.g. -- catrina-engine mol.gbw")
    job = {"name": name or (Path([a for a in steps[0][1:] if not a.startswith("-")][0]).stem + "_"
                            + steps[0][0].replace("catrina-", "") if any(not a.startswith("-") for a in steps[0][1:])
                            else steps[0][0]),
           "cluster": cluster, "cores": str(cores), "walltime": walltime}
    for k, v in (("account", account), ("queue", queue), ("memory", memory), ("memory_per_core", memory_per_core),
                 ("email", email), ("catrina", catrina)):
        if v:
            job[k] = str(v)
    fl = list(files)
    for st in steps:
        pos = [a for a in st[1:] if not a.startswith("-")]
        if pos and st[0] in ("catrina-engine", "catrina-scf", "catrina-qb", "catrina-geom") and Path(pos[0]).is_file():
            if pos[0] not in fl:
                fl.append(pos[0])
    return {"job": job, "files": fl, "run": steps, "setup": []}


def card_text(card):
    """The card as text (written next to the job so that it can be rerun or edited)."""
    L = ["%job"] + [f"  {k:16s}{v}" for k, v in card["job"].items()] + ["end"]
    if card["files"]:
        L += ["%files"] + [f"  {shlex.quote(f)}" for f in card["files"]] + ["end"]
    L += ["%run"] + ["  " + " ".join(shlex.quote(t) for t in st) for st in card["run"]] + ["end", ""]
    return "\n".join(L)


def submit_main(argv=None):
    ap = argparse.ArgumentParser(prog="catrina-submit", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("card", nargs="?", help="job card (.cjob); optional - usually the command goes after --")
    ap.add_argument("--cluster", default=None, choices=list(PROFILES), help="nibi, miztli, slurm, lsf, pbs or local")
    ap.add_argument("--account", default="", help="Slurm/PBS account (Alliance: def-<PI>)")
    ap.add_argument("--queue", "--partition", dest="queue", default="", help="queue (LSF/PBS) or partition (Slurm)")
    ap.add_argument("--cores", "--nprocs", dest="cores", type=int, default=None, help="CPU cores of the job")
    ap.add_argument("--memory", "--ram", dest="memory", default="", help="memory of the whole job, e.g. 64GB")
    ap.add_argument("--memory-per-core", default="", help="memory per core, e.g. 4GB")
    ap.add_argument("--time", "--walltime", dest="walltime", default="", help="time limit, e.g. 24:00:00 (default 24:00:00)")
    ap.add_argument("--name", default="", help="job name (default: input file and program)")
    ap.add_argument("--email", default="", help="send an e-mail when the job ends")
    ap.add_argument("--files", nargs="*", default=[], help="extra input files to copy to the scratch folder")
    ap.add_argument("--dry-run", action="store_true", help="check the card and write the batch script only")
    ap.add_argument("--local", action="store_true", help="run the card now on this computer")
    ap.add_argument("--check", action="store_true", help="only check the card")
    ap.add_argument("--status", action="store_true", help="state of the job of this card (or of a job id)")
    ap.add_argument("--cancel", action="store_true", help="cancel the job of this card")
    ap.add_argument("--remote", default="", metavar="USER@HOST[:FOLDER]",
                    help="copy the card and its files to a cluster with ssh/scp and submit it there")
    ap.add_argument("--remote-catrina", default="", help="CATRINA installation on the cluster (default: on its PATH)")
    ap.add_argument("--fetch", action="store_true", help="bring back the results of a --remote job")
    ap.add_argument("--after", default="", metavar="JOBID[,JOBID]|last",
                    help="start only after these jobs end (whatever their exit state): jobs one after the other. "
                         "'last' = the job submitted last with catrina-submit")
    ap.add_argument("--example", action="store_true", help="print an example card")
    argv = list(sys.argv[1:] if argv is None else argv)
    command = []
    if "--" in argv:
        i = argv.index("--"); command = argv[i + 1:]; argv = argv[:i]
    a = ap.parse_args(argv)
    if a.example:
        print(EXAMPLE, end="")
        return 0
    if a.card and not command and _is_input_file(a.card):
        command, a.card = ["catrina-job", a.card], None          # catrina-submit h2.cin --cluster nibi ...
    if command and command[0] == "catrina-job" and len(command) > 1 and Path(command[1]).is_file():
        try:
            d = _input_defaults(Path(command[1]))
        except Exception as exc:
            print(f"catrina-submit: {exc}", file=sys.stderr)
            return 2
        a.cores = a.cores or d.get("cores")
        a.memory = a.memory or (f"{int(d['memory_mb'])}MB" if d.get("memory_mb") else "")
        for k, attr in (("cluster", "cluster"), ("account", "account"), ("queue", "queue"), ("partition", "queue"),
                        ("time", "walltime"), ("walltime", "walltime"), ("email", "email"), ("name", "name")):
            if d.get("cluster_keys", {}).get(k) and not getattr(a, attr, None):
                setattr(a, attr, d["cluster_keys"][k])
        if a.walltime in (None, "") and d.get("cluster_keys", {}).get("time"):
            a.walltime = d["cluster_keys"]["time"]
        a.files = list(a.files or []) + [f for f in d.get("files", []) if f not in (a.files or [])]
        if not a.name:
            a.name = Path(command[1]).stem
    if command:
        # plain command line: build the card, write it next to the job (to rerun or edit) and go on with it
        try:
            card = card_from_command(command, cluster=a.cluster or "local", account=a.account, queue=a.queue,
                                     cores=a.cores or 1, memory=a.memory, memory_per_core=a.memory_per_core,
                                     walltime=a.walltime or "24:00:00", name=a.name, email=a.email, files=a.files)
            resolved_job(card)
        except CardError as exc:
            print(f"catrina-submit: {exc}", file=sys.stderr)
            return 2
        cp = Path(f"{resolved_job(card)['name']}.cjob")
        cp.write_text(card_text(card))
        a.card = str(cp)
    if not a.card:
        ap.error("give the command after --, e.g.  catrina-submit --cluster nibi --account def-pi --cores 16 "
                 "--memory 64GB -- catrina-engine mol.gbw   (or a job card; --example shows one)")
    try:
        if a.status or a.cancel:
            print(status(a.card, cancel=a.cancel))
            return 0
        if a.fetch:
            print(f"[catrina-submit] results in {remote_fetch(a.card)}")
            return 0
        if a.check:
            card = parse_card(Path(a.card).read_text(), a.card)
            j = resolved_job(card)
            probs = check_card(card, Path(a.card).resolve().parent)
            print(json.dumps({k: v for k, v in j.items()}, indent=1, default=str))
            for p_ in probs:
                print("PROBLEM:", p_)
            print("card OK" if not probs else f"{len(probs)} problem(s)")
            return 0 if not probs else 2
        if a.remote:
            print(remote_submit(a.card, a.remote, a.remote_catrina, a.dry_run))
            return 0
        rec = submit(a.card, dry_run=a.dry_run, local=a.local, after=a.after)
        return int(rec.get("rc", 0) or 0)
    except (CardError, FileNotFoundError) as exc:
        print(f"catrina-submit: {exc}", file=sys.stderr)
        return 2


def run_main(argv=None):
    ap = argparse.ArgumentParser(prog="catrina-run", description="Run the %run steps of a CATRINA job card "
                                 "(called by the batch script that catrina-submit writes).")
    ap.add_argument("card")
    a = ap.parse_args(argv)
    try:
        return run_card(a.card)
    except CardError as exc:
        print(f"catrina-run: {exc}", file=sys.stderr)
        return 2
