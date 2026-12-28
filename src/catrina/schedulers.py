"""Batch systems: one description of a job, the dialect of every scheduler.

CATRINA runs on any cluster through this module. A job is described once (name, cores, memory, time limit,
queue, account, e-mail, GPUs, output files); each backend turns it into the directives, the submission
command, the job id of the reply, the dependency syntax and the status/cancel commands of its scheduler:

========== ======================================================== ==========================================
backend    schedulers                                               submit / dependency
========== ======================================================== ==========================================
slurm      Slurm (Alliance Canada, most of the TOP500)             sbatch --dependency=afterany:ID
lsf        IBM Spectrum LSF / OpenLava (Miztli)                    bsub < script, -w "ended(ID)"
pbspro     PBS Professional, OpenPBS (select=1:ncpus=N:mem=M)      qsub -W depend=afterany:ID
torque     Torque/PBS, Moab (nodes=1:ppn=N)                         qsub -W depend=afterany:ID
sge        Son of / Univa / Altair Grid Engine, Open Grid Sched.   qsub -hold_jid ID  (parallel env "smp")
oar        OAR (Grid'5000, GRICAD)                                  oarsub -S script, -a ID
htcondor   HTCondor (a submit description beside the script)       condor_submit (no dependencies: DAGMan)
flux       Flux (LLNL)                                              flux batch --dependency=afterany:ID
local      no scheduler: the script runs here                      bash script
generic    any other system, described in a JSON profile            the profile's own templates
========== ======================================================== ==========================================

``detect()`` finds the scheduler of the machine from the commands on the PATH (and, for qsub, which of PBS Pro,
Torque or Grid Engine answers). Site profiles add defaults to a backend (account required, scratch folder,
queue, modules, setup lines, extra directives) or describe a new scheduler entirely; they are JSON files in
``$CATRINA_CLUSTERS`` (folders separated by ':') or ``~/.config/catrina/clusters``::

    {"name": "mycluster", "scheduler": "slurm", "need_account": true, "scratch": "$SCRATCH",
     "default_queue": "compute", "modules": "gcc/12", "setup": ["ulimit -s unlimited"],
     "extra": ["#SBATCH --constraint=cascadelake"], "notes": "my university"}

    {"name": "oddq", "scheduler": "generic",
     "directives": ["#ODD name={name}", "#ODD cpus={cores} mem={memory_mb}M time={walltime}", "#ODD q={queue}"],
     "submit": "oddsub {script}", "job_id": "job (\\\\d+) queued", "after": "--after {ids}",
     "status": "oddstat {id}", "cancel": "oddkill {id}", "workdir_var": "ODD_SUBMIT_DIR"}

``catrina-submit --clusters`` lists every backend and profile; ``catrina-submit --detect`` says what this
machine has; ``catrina-submit --new-cluster NAME --scheduler slurm`` writes a profile to edit.
"""
from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import subprocess
from pathlib import Path


def hhmmss(minutes):
    return f"{int(minutes) // 60:d}:{int(minutes) % 60:02d}:00"


class Backend:
    name = "base"
    title = ""
    submit_tool = ""
    workdir_var = ""                # environment variable with the submission folder inside the job
    supports_dependencies = True
    memory_in_header = True

    def __init__(self, profile=None):
        self.p = dict(profile or {})

    # what the job script starts with
    def directives(self, j):
        raise NotImplementedError

    def submit_argv(self, script, after=(), ok_only=False):
        raise NotImplementedError

    def job_id(self, out):
        m = re.search(self.id_regex, out.strip(), re.M)
        return m.group(1) if m else None

    id_regex = r"(\S+)"

    def status_argv(self, jid):
        raise NotImplementedError

    def cancel_argv(self, jid):
        raise NotImplementedError

    def available(self):
        return bool(self.submit_tool) and shutil.which(self.submit_tool) is not None

    # a line of a submit.sh that submits script and stores its id in shell variable var, after the jobs in
    # the shell variables deps (campaigns)
    def submit_line(self, var, script, deps, ok_only=True):
        argv = self.submit_argv(script, ["${%s}" % d for d in deps], ok_only)
        cmd = argv[2] if argv[:2] == ["sh", "-c"] else " ".join(a if "${" in a else shlex.quote(a) for a in argv)
        ext = self.extract_sh()
        return f'{var}=$({cmd} {ext})'

    def extract_sh(self):
        return "| head -1"

    def wrap(self, script_path, j):
        """Extra files the scheduler needs beside the script (HTCondor's submit description)."""
        return []


class Slurm(Backend):
    name, title, submit_tool, workdir_var = "slurm", "Slurm", "sbatch", "SLURM_SUBMIT_DIR"
    id_regex = r"(?:Submitted batch job )?(\d+)"

    def directives(self, j):
        L = [f"#SBATCH --job-name={j['name']}", f"#SBATCH --nodes={j.get('nodes', 1)}", "#SBATCH --ntasks=1",
             f"#SBATCH --cpus-per-task={j['cores']}", f"#SBATCH --mem={int(j['memory_mb'])}M",
             f"#SBATCH --time={hhmmss(j['minutes'])}", f"#SBATCH --output={j['out']}",
             f"#SBATCH --error={j['err']}", f"#SBATCH --signal=B:USR1@{60 * j.get('warn_minutes', 5)}"]
        for k, f in (("account", "--account={}"), ("queue", "--partition={}"), ("gpus", "--gpus-per-node={}")):
            if j.get(k):
                L.append("#SBATCH " + f.format(j[k]))
        if j.get("exclusive"):
            L.append("#SBATCH --exclusive")
        if j.get("email"):
            L += [f"#SBATCH --mail-user={j['email']}", "#SBATCH --mail-type=END,FAIL"]
        return L

    def submit_argv(self, script, after=(), ok_only=False):
        dep = [f"--dependency={'afterok' if ok_only else 'afterany'}:" + ":".join(after)] if after else []
        return ["sbatch", "--parsable"] + dep + [script]

    def extract_sh(self):
        return "| cut -d';' -f1"

    def status_argv(self, jid):
        if shutil.which("sacct"):
            return ["sacct", "-j", jid, "--format=JobID,State,Elapsed,Timelimit,AllocCPUS,ReqMem,MaxRSS", "-X"]
        return ["squeue", "-j", jid, "-o", "%i %T %M %l %C %m %R"]

    def cancel_argv(self, jid):
        return ["scancel", jid]


class LSF(Backend):
    name, title, submit_tool, workdir_var = "lsf", "IBM Spectrum LSF", "bsub", "LS_SUBCWD"
    id_regex = r"Job <(\d+)>"

    def directives(self, j):
        from catrina.cluster import _lsf_memory_limit
        mem, cores = int(j["memory_mb"]), j["cores"]
        W = f"#BSUB -W {int(j['minutes']) // 60:d}:{int(j['minutes']) % 60:02d}"
        if self.p.get("lsf_style") == "ptile":
            # all cores on one node (ptile) and -M = memory of the whole job in the unit of lsf.conf (Miztli)
            v, u = _lsf_memory_limit(mem)
            L = [f"#BSUB -J {j['name']}", f"#BSUB -q {j['queue']}", f"#BSUB -n {cores}",
                 f'#BSUB -R "span[ptile={cores}]"', f"#BSUB -M {v}        # {mem} MB for the whole job, in the unit "
                 f"of lsf.conf ({u})", W, f"#BSUB -o {j['out']}", f"#BSUB -e {j['err']}"]
        else:
            L = [f"#BSUB -J {j['name']}", f"#BSUB -n {cores}", '#BSUB -R "span[hosts=1]"',
                 f'#BSUB -R "rusage[mem={max(1, int(mem / cores))}]"', W, f"#BSUB -oo {j['out']}",
                 f"#BSUB -eo {j['err']}"]
            if j.get("queue"):
                L.insert(1, f"#BSUB -q {j['queue']}")
        L += [f"#BSUB -wa USR1", f"#BSUB -wt {j.get('warn_minutes', 5)}"]
        if j.get("account"):
            L.append(f"#BSUB -P {j['account']}")
        if j.get("gpus"):
            L.append(f'#BSUB -gpu "num={j["gpus"]}"')
        if j.get("email"):
            L += [f"#BSUB -u {j['email']}", "#BSUB -N"]
        if j.get("exclusive"):
            L.append("#BSUB -x")
        return L

    def submit_argv(self, script, after=(), ok_only=False):
        w = ""
        if after:
            f = "done" if ok_only else "ended"
            w = " -w " + shlex.quote(" && ".join(f"{f}({i})" for i in after)) if not any("${" in a for a in after) \
                else ' -w "' + " && ".join(f"{f}({i})" for i in after) + '"'
        return ["sh", "-c", f"bsub{w} < {shlex.quote(script)}"]

    def extract_sh(self):
        return "| sed -E 's/^Job <([0-9]+)>.*/\\1/'"

    def status_argv(self, jid):
        return ["bjobs", "-l", jid]

    def cancel_argv(self, jid):
        return ["bkill", jid]


class PBSPro(Backend):
    name, title, submit_tool, workdir_var = "pbspro", "PBS Professional / OpenPBS", "qsub", "PBS_O_WORKDIR"
    id_regex = r"^(\S+)"

    def resources(self, j):
        sel = f"select={j.get('nodes', 1)}:ncpus={j['cores']}:mem={int(j['memory_mb'])}mb"
        if j.get("gpus"):
            sel += f":ngpus={j['gpus']}"
        return [f"#PBS -l {sel}"]

    def directives(self, j):
        L = [f"#PBS -N {j['name'][:15]}"] + self.resources(j) + [
            f"#PBS -l walltime={hhmmss(j['minutes'])}", f"#PBS -o {j['out']}", f"#PBS -e {j['err']}"]
        if j.get("queue"):
            L.append(f"#PBS -q {j['queue']}")
        if j.get("account"):
            L.append(f"#PBS -A {j['account']}")
        if j.get("exclusive"):
            L.append("#PBS -l place=excl")
        if j.get("email"):
            L += [f"#PBS -M {j['email']}", "#PBS -m ae"]
        return L

    def submit_argv(self, script, after=(), ok_only=False):
        dep = ["-W", f"depend={'afterok' if ok_only else 'afterany'}:" + ":".join(after)] if after else []
        return ["qsub"] + dep + [script]

    def status_argv(self, jid):
        return ["qstat", "-f", jid]

    def cancel_argv(self, jid):
        return ["qdel", jid]


class Torque(PBSPro):
    name, title = "torque", "Torque / PBS (nodes:ppn), Moab"

    def resources(self, j):
        r = [f"#PBS -l nodes={j.get('nodes', 1)}:ppn={j['cores']}" + (f":gpus={j['gpus']}" if j.get("gpus") else ""),
             f"#PBS -l mem={int(j['memory_mb'])}mb"]
        return r

    def directives(self, j):
        L = super().directives(j)
        return [x for x in L if x != "#PBS -l place=excl"] + (["#PBS -n"] if j.get("exclusive") else [])


class SGE(Backend):
    name, title, submit_tool, workdir_var = "sge", "Grid Engine (SGE, UGE, Altair, OGS)", "qsub", "SGE_O_WORKDIR"
    id_regex = r"Your job(?:-array)? (\d+)"

    def directives(self, j):
        pe = self.p.get("sge_pe", "smp")
        per_slot = max(1, int(j["memory_mb"] / j["cores"]))
        mem_key = self.p.get("sge_memory", "h_vmem")
        L = [f"#$ -N {j['name']}", "#$ -S /bin/bash", "#$ -cwd", f"#$ -pe {pe} {j['cores']}",
             f"#$ -l {mem_key}={per_slot}M", f"#$ -l h_rt={hhmmss(j['minutes'])}", f"#$ -o {j['out']}",
             f"#$ -e {j['err']}", "#$ -notify"]                # SIGUSR1 before the kill at the time limit
        if j.get("queue"):
            L.append(f"#$ -q {j['queue']}")
        if j.get("account"):
            L.append(f"#$ -P {j['account']}")
        if j.get("gpus"):
            L.append(f"#$ -l gpu={j['gpus']}")
        if j.get("exclusive"):
            L.append("#$ -l exclusive=true")
        if j.get("email"):
            L += [f"#$ -M {j['email']}", "#$ -m ea"]
        return L

    def submit_argv(self, script, after=(), ok_only=False):
        return ["qsub"] + (["-hold_jid", ",".join(after)] if after else []) + [script]

    def extract_sh(self):
        return "| sed -E 's/^Your job(-array)? ([0-9]+).*/\\2/'"

    def status_argv(self, jid):
        return ["qstat", "-j", jid]

    def cancel_argv(self, jid):
        return ["qdel", jid]


class OAR(Backend):
    name, title, submit_tool, workdir_var = "oar", "OAR", "oarsub", "OAR_WORKDIR"
    id_regex = r"OAR_JOB_ID=(\d+)"
    memory_in_header = False

    def directives(self, j):
        L = [f"#OAR -n {j['name']}", f"#OAR -l /nodes=1/core={j['cores']},walltime={hhmmss(j['minutes'])}",
             f"#OAR -O {j['out']}", f"#OAR -E {j['err']}", "#OAR --checkpoint 300 --signal 10",
             f"# memory: {int(j['memory_mb'])} MB (OAR has no memory request; choose the nodes with -p)"]
        if j.get("queue"):
            L.append(f"#OAR -q {j['queue']}")
        if j.get("account"):
            L.append(f"#OAR --project {j['account']}")
        if j.get("email"):
            L.append(f"#OAR --notify mail:{j['email']}")
        return L

    def submit_argv(self, script, after=(), ok_only=False):
        dep = []
        for a in after:
            dep += ["-a", a]
        return ["oarsub"] + dep + ["-S", "./" + Path(script).name if "/" not in script else script]

    def extract_sh(self):
        return "| sed -nE 's/^OAR_JOB_ID=([0-9]+).*/\\1/p'"

    def status_argv(self, jid):
        return ["oarstat", "-f", "-j", jid]

    def cancel_argv(self, jid):
        return ["oardel", jid]


class HTCondor(Backend):
    name, title, submit_tool = "htcondor", "HTCondor", "condor_submit"
    id_regex = r"submitted to cluster (\d+)"
    supports_dependencies = False

    def directives(self, j):
        return [f"# HTCondor: requested in {j['name']}.sub (cores {j['cores']}, memory {int(j['memory_mb'])} MB, "
                f"time {hhmmss(j['minutes'])})"]

    def wrap(self, script_path, j):
        p = Path(script_path)
        sub = p.with_suffix(".sub")
        L = ["universe = vanilla", f"executable = {p.name}", f"request_cpus = {j['cores']}",
             f"request_memory = {int(j['memory_mb'])}", "getenv = True",
             f"output = {j['out']}", f"error = {j['err']}", f"log = {j['name']}.condor.log",
             f"+MaxRuntime = {int(j['minutes']) * 60}",
             f"periodic_remove = (JobStatus == 2) && (time() - EnteredCurrentStatus > {int(j['minutes']) * 60})"]
        if j.get("gpus"):
            L.append(f"request_gpus = {j['gpus']}")
        if j.get("email"):
            L += [f"notify_user = {j['email']}", "notification = Complete"]
        if j.get("account"):
            L.append(f'+ProjectName = "{j["account"]}"')
        L.append("queue")
        sub.write_text("\n".join(L) + "\n")
        return [sub]

    def submit_argv(self, script, after=(), ok_only=False):
        if after:
            raise ValueError("HTCondor has no job dependencies in condor_submit (use DAGMan); submit one by one")
        return ["condor_submit", str(Path(script).with_suffix(".sub"))]

    def extract_sh(self):
        return "| sed -nE 's/.*submitted to cluster ([0-9]+).*/\\1/p'"

    def status_argv(self, jid):
        return ["condor_q", jid]

    def cancel_argv(self, jid):
        return ["condor_rm", jid]


class Flux(Backend):
    name, title, submit_tool = "flux", "Flux", "flux"         # flux batch starts in the submission folder
    id_regex = r"^(\S+)"
    memory_in_header = False

    def directives(self, j):
        L = [f"#FLUX: --job-name={j['name']}", "#FLUX: -N 1", "#FLUX: -n 1", f"#FLUX: -c {j['cores']}",
             f"#FLUX: -t {int(j['minutes'])}m", f"#FLUX: --output={j['out']}", f"#FLUX: --error={j['err']}",
             f"# memory: {int(j['memory_mb'])} MB (Flux schedules whole cores; the node memory is shared)"]
        if j.get("queue"):
            L.append(f"#FLUX: -q {j['queue']}")
        if j.get("account"):
            L.append(f"#FLUX: --setattr=system.bank={j['account']}")
        if j.get("gpus"):
            L.append(f"#FLUX: -g {j['gpus']}")
        if j.get("exclusive"):
            L.append("#FLUX: --exclusive")
        return L

    def submit_argv(self, script, after=(), ok_only=False):
        dep = [f"--dependency={'afterok' if ok_only else 'afterany'}:{a}" for a in after]
        return ["flux", "batch"] + dep + [script]

    def status_argv(self, jid):
        return ["flux", "jobs", "-a", jid]

    def cancel_argv(self, jid):
        return ["flux", "cancel", jid]


class Local(Backend):
    name, title, submit_tool = "local", "no scheduler (run here)", "bash"

    def directives(self, j):
        return [f"# runs here: {j['cores']} cores, {int(j['memory_mb'])} MB"]

    def submit_argv(self, script, after=(), ok_only=False):
        return ["bash", script]

    def submit_line(self, var, script, deps, ok_only=True):
        return f"bash {shlex.quote(script)}; {var}=$?"

    def status_argv(self, jid):
        return ["true"]

    def cancel_argv(self, jid):
        return ["true"]

    def available(self):
        return True


class Generic(Backend):
    """A scheduler described entirely by a profile: templates with {name} {cores} {memory_mb} {memory_gb}
    {memory_per_core_mb} {minutes} {walltime} {queue} {account} {email} {gpus} {out} {err} {script} {id} {ids}."""
    name, title = "generic", "described by a site profile"

    def __init__(self, profile=None):
        super().__init__(profile)
        sub = self.p.get("submit", "")
        if not sub:
            raise ValueError(f"generic profile {self.p.get('name')!r}: 'submit' (e.g. 'mysub {{script}}') is needed")
        self.submit_tool = shlex.split(sub)[0]
        self.workdir_var = self.p.get("workdir_var", "")
        self.id_regex = self.p.get("job_id", r"(\d+)")
        self.supports_dependencies = bool(self.p.get("after"))

    def _vals(self, j):
        v = {k: ("" if j.get(k) is None else j.get(k)) for k in ("name", "cores", "queue", "account", "email",
                                                                    "gpus", "out", "err", "minutes")}
        v.update(memory_mb=int(j["memory_mb"]), memory_gb=max(1, round(j["memory_mb"] / 1024)),
                 memory_per_core_mb=max(1, int(j["memory_mb"] / j["cores"])), walltime=hhmmss(j["minutes"]))
        return v

    def directives(self, j):
        v = self._vals(j)
        out = []
        for t in self.p.get("directives", []):
            keys = re.findall(r"{(\w+)}", t)
            if any(k in ("queue", "account", "email", "gpus") and not v.get(k) for k in keys):
                continue                                     # leave out lines of options not given
            out.append(t.format(**v))
        return out

    def submit_argv(self, script, after=(), ok_only=False):
        s = self.p["submit"]
        if after:
            if not self.p.get("after"):
                raise ValueError(f"profile {self.p.get('name')!r} has no 'after' template: no dependencies")
            s = s.replace("{script}", self.p["after"].format(ids=",".join(after)) + " {script}")
        return shlex.split(s.replace("{script}", shlex.quote(script)))

    def status_argv(self, jid):
        return shlex.split(self.p.get("status", "true").format(id=jid))

    def cancel_argv(self, jid):
        return shlex.split(self.p.get("cancel", "true").format(id=jid))


BACKENDS = {c.name: c for c in (Slurm, LSF, PBSPro, Torque, SGE, OAR, HTCondor, Flux, Local, Generic)}
ALIASES = {"pbs": "torque", "openpbs": "pbspro", "pbs-pro": "pbspro", "uge": "sge", "oge": "sge", "ogs": "sge",
           "gridengine": "sge", "condor": "htcondor", "openlava": "lsf", "moab": "torque", "none": "local"}

# site profiles shipped with CATRINA (more in $CATRINA_CLUSTERS or ~/.config/catrina/clusters)
SITES = {
    "nibi": {"scheduler": "slurm", "need_account": True, "scratch": "$SCRATCH", "host": "nibi.alliancecan.ca",
             "notes": "Alliance Canada (Nibi): Slurm; --account def-<PI> required"},
    "miztli": {"scheduler": "lsf", "lsf_style": "ptile", "scratch": "$TMPU", "default_queue": "q_htc",
               "notes": "UNAM (Miztli): LSF; run from $TMPU, results copied back"},
}


def profile_dirs():
    d = [Path(x) for x in os.environ.get("CATRINA_CLUSTERS", "").split(":") if x]
    return d + [Path.home() / ".config" / "catrina" / "clusters"]


def site_profiles():
    """Shipped site profiles plus the JSON files of the profile folders (a file overrides a shipped name)."""
    out = {k: dict(v, name=k, origin="shipped") for k, v in SITES.items()}
    for d in profile_dirs():
        if not d.is_dir():
            continue
        for f in sorted(d.glob("*.json")):
            try:
                p = json.loads(f.read_text())
            except (OSError, ValueError) as exc:
                p = {"scheduler": "local", "error": f"{f}: {exc}"}
            name = p.get("name") or f.stem
            out[name] = dict(p, name=name, origin=str(f))
    return out


def canonical(name):
    n = str(name or "").lower()
    return ALIASES.get(n, n)


def _qsub_flavour():
    """Which scheduler answers to qsub: Grid Engine, PBS Pro/OpenPBS or Torque."""
    if os.environ.get("SGE_ROOT") or shutil.which("qconf"):
        return "sge"
    for cmd in (["qstat", "--version"], ["pbsnodes", "--version"]):
        if shutil.which(cmd[0]):
            try:
                out = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
                txt = (out.stdout + out.stderr).lower()
            except Exception:
                continue
            if "pbs_version" in txt or "openpbs" in txt or "pbs pro" in txt:
                return "pbspro"
            if "torque" in txt or re.search(r"version:\s*\d", txt):
                return "torque"
    return "pbspro"


def detect():
    """The scheduler of this machine: Slurm, LSF, OAR, HTCondor, Flux, or the qsub family; else local."""
    if shutil.which("sbatch"):
        return "slurm"
    if shutil.which("bsub"):
        return "lsf"
    if shutil.which("qsub"):
        return _qsub_flavour()
    if shutil.which("oarsub"):
        return "oar"
    if shutil.which("condor_submit"):
        return "htcondor"
    if shutil.which("flux") and os.environ.get("FLUX_URI"):
        return "flux"
    return "local"


def get(name_or_profile):
    """A backend from a scheduler name, an alias, a site-profile name, 'auto', or a profile dict."""
    if isinstance(name_or_profile, dict):
        prof = name_or_profile
    else:
        n = str(name_or_profile or "auto")
        sites = site_profiles()
        if n in sites:
            prof = sites[n]
        else:
            c = canonical(n)
            prof = {"scheduler": detect() if c == "auto" else c}
    sched = canonical(prof.get("scheduler", "local"))
    if sched == "auto":
        sched = detect()
    if sched not in BACKENDS:
        raise ValueError(f"scheduler {prof.get('scheduler')!r} unknown ({', '.join(BACKENDS)} or aliases "
                         f"{', '.join(ALIASES)})")
    return BACKENDS[sched](prof)


def all_names():
    return sorted(set(BACKENDS) | set(ALIASES) | set(site_profiles()) | {"auto"})


def describe():
    """Lines for catrina-submit --clusters."""
    L = ["Schedulers (backends):"]
    for k, c in BACKENDS.items():
        al = [a for a, b in ALIASES.items() if b == k]
        L.append(f"  {k:9s} {c.title}" + (f"   (also: {', '.join(al)})" if al else ""))
    L.append("Site profiles:")
    for k, p in site_profiles().items():
        L.append(f"  {k:9s} {p.get('scheduler', '?'):8s} {p.get('notes', '')}  [{p.get('origin')}]"
                 + (f"  ERROR {p['error']}" if p.get("error") else ""))
    L.append(f"Profile folders: {', '.join(str(d) for d in profile_dirs())}")
    L.append(f"This machine: {detect()}")
    return L


TEMPLATE = {"name": "", "scheduler": "slurm", "need_account": False, "scratch": "", "default_queue": "",
            "modules": "", "setup": [], "extra": [], "notes": ""}


def new_profile(name, scheduler="auto", folder=None):
    """Write a profile to fill in (for a 'generic' scheduler, with the templates)."""
    d = Path(folder) if folder else profile_dirs()[-1]
    d.mkdir(parents=True, exist_ok=True)
    p = dict(TEMPLATE, name=name, scheduler=detect() if scheduler == "auto" else canonical(scheduler))
    if p["scheduler"] == "generic":
        p.update(directives=["#XX -N {name}", "#XX -cores {cores}", "#XX -mem {memory_mb}M", "#XX -t {walltime}",
                             "#XX -q {queue}", "#XX -o {out} -e {err}"],
                 submit="xxsub {script}", job_id=r"(\d+)", after="--after {ids}", status="xxstat {id}",
                 cancel="xxdel {id}", workdir_var="XX_SUBMIT_DIR")
    f = d / f"{name}.json"
    f.write_text(json.dumps(p, indent=1) + "\n")
    return f


WORKDIR_VARS = list(dict.fromkeys(c.workdir_var for c in BACKENDS.values() if c.workdir_var))


def cd_line():
    """The line of every job script that goes back to the submission folder, whatever the scheduler."""
    expr = "$PWD"
    for v in reversed(WORKDIR_VARS):
        expr = "${%s:-%s}" % (v, expr)
    return f'cd "{expr}"'
