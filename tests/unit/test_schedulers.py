"""Every batch system from one job description (catrina.schedulers)."""
import json
import os
import stat

import pytest

from catrina import resources, schedulers as S

JOB = {"name": "j", "cores": 8, "memory_mb": 16384, "minutes": 90, "queue": "q", "account": "acc", "email": "",
       "gpus": 0, "out": "j.out", "err": "j.err"}


@pytest.mark.parametrize("name,needle", [
    ("slurm", "#SBATCH --cpus-per-task=8"), ("lsf", '#BSUB -R "rusage[mem=2048]"'),
    ("pbspro", "#PBS -l select=1:ncpus=8:mem=16384mb"), ("torque", "#PBS -l nodes=1:ppn=8"),
    ("sge", "#$ -pe smp 8"), ("oar", "#OAR -l /nodes=1/core=8,walltime=1:30:00"), ("flux", "#FLUX: -c 8"),
    ("local", "# runs here: 8 cores")])
def test_directives(name, needle):
    assert needle in "\n".join(S.get(name).directives(JOB))


@pytest.mark.parametrize("name,reply,jid", [
    ("slurm", "Submitted batch job 4242\n", "4242"), ("lsf", "Job <77> is submitted to queue <q>.", "77"),
    ("pbspro", "1234.pbsserver\n", "1234.pbsserver"), ("sge", 'Your job 99 ("j") has been submitted', "99"),
    ("oar", "[ADMISSION RULE] ...\nOAR_JOB_ID=555\n", "555"),
    ("htcondor", "1 job(s) submitted to cluster 31.\n", "31")])
def test_job_ids(name, reply, jid):
    assert S.get(name).job_id(reply) == jid


def test_dependencies():
    assert S.get("slurm").submit_argv("a.sh", ["1", "2"]) == ["sbatch", "--parsable", "--dependency=afterany:1:2",
                                                               "a.sh"]
    assert S.get("sge").submit_argv("a.sh", ["5"]) == ["qsub", "-hold_jid", "5", "a.sh"]
    assert "-w 'ended(3)'" in S.get("lsf").submit_argv("a.sh", ["3"])[2]
    assert S.get("oar").submit_argv("a.sh", ["7"])[:3] == ["oarsub", "-a", "7"]
    with pytest.raises(ValueError):
        S.get("htcondor").submit_argv("a.sh", ["1"])
    assert S.get("uge").name == "sge" and S.get("pbs").name == "torque"


def test_generic_profile_and_site_folder(tmp_path, monkeypatch):
    prof = {"name": "oddq", "scheduler": "generic",
            "directives": ["#ODD name={name}", "#ODD cpus={cores} mem={memory_mb}M t={walltime}", "#ODD q={queue}",
                           "#ODD mail={email}"],
            "submit": "oddsub {script}", "job_id": r"job (\d+) queued", "after": "--after {ids}",
            "status": "oddstat {id}", "cancel": "oddkill {id}"}
    (tmp_path / "oddq.json").write_text(json.dumps(prof))
    monkeypatch.setenv("CATRINA_CLUSTERS", str(tmp_path))
    b = S.get("oddq")
    d = b.directives(JOB)
    assert d == ["#ODD name=j", "#ODD cpus=8 mem=16384M t=1:30:00", "#ODD q=q"]       # no e-mail line
    assert b.submit_argv("x.sh", ["3"]) == ["oddsub", "--after", "3", "x.sh"]
    assert b.job_id("job 12 queued") == "12" and b.cancel_argv("12") == ["oddkill", "12"]
    f = S.new_profile("mine", "sge", tmp_path)
    assert json.loads(f.read_text())["scheduler"] == "sge" and "mine" in S.site_profiles()


def _fake(tmp_path, names):
    for n in names:
        p = tmp_path / n
        p.write_text("#!/bin/sh\nexit 0\n")
        p.chmod(p.stat().st_mode | stat.S_IEXEC)


def test_detect(tmp_path, monkeypatch):
    monkeypatch.delenv("SGE_ROOT", raising=False)
    monkeypatch.setenv("PATH", str(tmp_path))
    assert S.detect() == "local"
    _fake(tmp_path, ["qsub", "qconf"])
    assert S.detect() == "sge"
    _fake(tmp_path, ["bsub"])
    assert S.detect() == "lsf"
    _fake(tmp_path, ["sbatch"])
    assert S.detect() == "slurm"


def test_grant_oar_and_condor(tmp_path):
    nf = tmp_path / "nodes"
    nf.write_text("n1\nn1\nn1\nn1\n")
    assert resources.scheduler_grant({"OAR_JOB_ID": "5", "OAR_NODEFILE": str(nf)})["cores"] == 4
    ad = tmp_path / "ad"
    ad.write_text("RequestCpus = 6\nRequestMemory = 12000\n")
    g = resources.scheduler_grant({"_CONDOR_JOB_AD": str(ad)})
    assert g["cores"] == 6 and g["memory_mb"] == 12000
