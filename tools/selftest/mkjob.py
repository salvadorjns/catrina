#!/usr/bin/env python3
"""Prepare runs/<id>/ (a fresh copy of cards/<id>/) and write its LSF job script runs/<id>/job.sh.

    mkjob.py ROOT ID

Python >= 3.6, standard library only."""
import json
import os
import shutil
import sys

JOB = """#!/bin/bash
# CATRINA self-test case {id}: {title}
#BSUB -J ct_{id}
#BSUB -q {queue}
#BSUB -n {cores}
#BSUB -R "span[ptile={cores}]"
#BSUB -M {mem_limit}
#BSUB -o job.%J.out
#BSUB -e job.%J.err
{wall}
cd "{run}"
trap '' USR1                      # LSF's warning signal is for CATRINA (it saves and stops); this script keeps going
source "{catrina_home}/catrina-env.sh"
export CATRINA_NPROCS={cores}
export CATRINA_MEMORY={mem_gb}GB
export PYTHONUNBUFFERED=1
echo "case {id} on $(hostname) from $(date)"
T0=$(date +%s)
( {cmd} )
RC=$?
T1=$(date +%s)
"{py}" "{root}/selftest/check.py" "{root}" "{id}" "$RC" "$T0" "$T1" "$(hostname)" "${{LSB_JOBID:-local}}"
exit 0
"""


def main(argv):
    root, cid = os.path.abspath(argv[1]), argv[2]
    man = json.load(open(os.path.join(root, "manifest.json")))
    cfg = json.load(open(os.path.join(root, "state", "config.json")))
    case = [c for c in man["cases"] if c["id"] == cid][0]
    run = os.path.join(root, "runs", cid)
    if os.path.isdir(run):
        shutil.rmtree(run)
    shutil.copytree(os.path.join(root, "cards", cid), run)
    import time
    minutes = case.get("wall") or int(cfg.get("wall_cap", 0) or 0)
    if cfg.get("deadline"):
        left = int((cfg["deadline"] - time.time()) / 60) - 2
        minutes = min(minutes, left) if minutes else left
    wall = ""
    if minutes:
        minutes = max(minutes, 6)
        wall = "#BSUB -W %d\n#BSUB -wa USR1\n#BSUB -wt %d" % (minutes, 5 if minutes > 15 else 1)
    mem_mb = int(cfg["mem_mb"])
    txt = JOB.format(id=cid, title=case["title"], queue=cfg["queue"], cores=cfg["cores"],
                     mem_limit=int(cfg.get("mem_limit", mem_mb)),
                     mem_gb=max(1, int(mem_mb * 0.9 / 1024)), wall=wall, run=run, catrina_home=cfg["catrina_home"],
                     cmd=case.get("cmd") or "catrina card.cin > card.log 2> card.err", py=cfg["py"], root=root)
    with open(os.path.join(run, "job.sh"), "w") as fh:
        fh.write(txt)
    os.chmod(os.path.join(run, "job.sh"), 0o755)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
