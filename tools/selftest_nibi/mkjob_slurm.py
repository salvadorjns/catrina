#!/usr/bin/env python3
"""Prepare runs/<id>/ (a fresh copy of cards/<id>/) and write its Slurm job script runs/<id>/job.sh (Nibi).

    mkjob_slurm.py ROOT ID [MINUTES]

MINUTES overrides the run limit of the case (a retry after TIMEOUT doubles it). Python >= 3.6, standard library."""
import json
import os
import shutil
import sys

JOB = r"""#!/bin/bash
# CATRINA validation case {id}: {title}
#SBATCH --job-name={prefix}{id}
#SBATCH --account={account}
#SBATCH --time={time}
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task={cores}
#SBATCH --mem={mem}
#SBATCH --output={run}/slurm-%j.out
#SBATCH --signal=B:USR1@600
cd "{run}" || exit 90
source "{catrina_home}/catrina-env.sh" || {{ echo "cannot source {catrina_home}/catrina-env.sh"; exit 91; }}
export CATRINA_NPROCS={cores} OMP_NUM_THREADS={cores} MKL_NUM_THREADS={cores} OPENBLAS_NUM_THREADS={cores}
export CATRINA_MEMORY={mem_gb}GB
export PYTHONUNBUFFERED=1 MPLBACKEND=Agg
# PySCF's large scratch files go to the node's local disk ($SLURM_TMPDIR, removed by Slurm at the end)
export PYSCF_TMPDIR="${{SLURM_TMPDIR:-{run}}}" TMPDIR="${{SLURM_TMPDIR:-${{TMPDIR:-/tmp}}}}"
echo "case {id} on $(hostname), job ${{SLURM_JOB_ID:-local}}, from $(date '+%F %T'), {cores} cores, {mem}"
T0=$(date +%s)
# 10 minutes before --time Slurm sends USR1 to this shell; it is passed to CATRINA, which saves its checkpoints
# and stops cleanly (its process group: catrina and every program it started)
setsid bash -c '{cmd}' &
PID=$!
trap 'echo "USR1 $(date "+%F %T"): time limit near, CATRINA asked to stop cleanly" >> signals.log; kill -USR1 -- -$PID 2>/dev/null' USR1
trap 'echo "TERM $(date "+%F %T")" >> signals.log; kill -TERM -- -$PID 2>/dev/null' TERM
while :; do
    wait $PID; RC=$?
    kill -0 $PID 2>/dev/null || break
done
T1=$(date +%s)
find . -maxdepth 2 -type f \( -name '*.tmp' -o -name 'tmp*.h5' -o -name '*.swp' \) -delete 2>/dev/null
"{py}" "{root}/selftest/check.py" "{root}" "{id}" "$RC" "$T0" "$T1" "$(hostname)" "${{SLURM_JOB_ID:-local}}"
exit 0
"""


def slurm_time(minutes):
    minutes = max(10, min(int(minutes), 7 * 24 * 60))
    d, m = divmod(minutes, 1440)
    h, m = divmod(m, 60)
    return "%d-%02d:%02d:00" % (d, h, m)


def main(argv):
    root, cid = os.path.abspath(argv[1]), argv[2]
    man = json.load(open(os.path.join(root, "manifest.json")))
    cfg = json.load(open(os.path.join(root, "state", "config.json")))
    case = [c for c in man["cases"] if c["id"] == cid][0]
    run = os.path.join(root, "runs", cid)
    keep = {}
    if os.path.isdir(run):                       # a retry: keep the earlier attempts' scheduler records
        for f in ("attempts.txt",):
            p = os.path.join(run, f)
            if os.path.exists(p):
                keep[f] = open(p).read()
        shutil.rmtree(run)
    shutil.copytree(os.path.join(root, "cards", cid), run)
    for f, t in keep.items():
        open(os.path.join(run, f), "w").write(t)
    minutes = int(argv[3]) if len(argv) > 3 else int(case.get("wall") or cfg.get("wall_default", 1440))
    minutes = int(minutes * float(cfg.get("wall_factor", 1.0)))
    mem = cfg["mem"]
    gb = float(mem[:-1]) * (1024 if mem[-1].upper() == "T" else 1) if mem[-1].upper() in "GT" else float(mem) / 1024
    cmd = (case.get("cmd") or "catrina card.cin > card.log 2> card.err").replace("'", "'\\''")
    txt = JOB.format(id=cid, title=case["title"], prefix=cfg["prefix"], account=cfg["account"],
                     time=slurm_time(minutes), cores=cfg["cores"], mem=mem, mem_gb=max(1, int(gb * 0.9)), run=run,
                     catrina_home=cfg["catrina_home"], cmd=cmd, py=cfg["py"], root=root)
    with open(os.path.join(run, "job.sh"), "w") as fh:
        fh.write(txt)
    os.chmod(os.path.join(run, "job.sh"), 0o755)
    print(slurm_time(minutes))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
