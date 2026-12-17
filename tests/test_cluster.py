"""Cores/RAM resolution and the cluster layer (catrina-submit with test schedulers on this computer)."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from catrina import cluster, resources  # noqa: E402

FAKE = ROOT / "tests" / "fake_scheduler"
H2 = ROOT / "validation" / "h2.gbw"


def test_parse_memory():
    assert resources.parse_memory("16GB") == 16 * 1024
    assert resources.parse_memory("1500MB") == 1500
    assert resources.parse_memory("2g") == 2048
    assert resources.parse_memory(None) is None


@pytest.mark.parametrize("env,cores,mem", [
    ({"SLURM_CPUS_PER_TASK": "4", "SLURM_MEM_PER_NODE": "8192", "SLURM_JOB_ID": "1"}, 4, 8192),
    ({"SLURM_CPUS_PER_TASK": "2", "SLURM_MEM_PER_CPU": "1000", "SLURM_JOB_ID": "1"}, 2, 2000),
    ({"LSB_DJOB_NUMPROC": "16", "LSB_JOBID": "7"}, 16, None),
    ({"PBS_NP": "8", "PBS_JOBID": "3"}, 8, None),
])
def test_scheduler_grant(env, cores, mem):
    g = resources.scheduler_grant(env)
    assert g["cores"] == cores
    if mem is not None:
        assert abs(g["memory_mb"] - mem) < 1


def test_resolve_order():
    env = {"SLURM_CPUS_PER_TASK": "1", "SLURM_MEM_PER_NODE": "2048", "SLURM_JOB_ID": "1"}
    r = resources.resolve(None, None, env)
    assert r["cores"] == 1 and "slurm" in r["source"] and abs(r["memory_mb"] - 2048) < 1
    r = resources.resolve(None, None, dict(env, CATRINA_NPROCS="1", CATRINA_MEMORY="1GB"))
    assert "CATRINA_NPROCS" in r["source"] and r["memory_mb"] == 1024
    r = resources.resolve(1, "1GB", env)
    assert r["cores"] == 1 and r["memory_mb"] == 1024
    r = resources.resolve(10 ** 6, "100000GB", {})                  # never more than the machine has
    assert "clamped" in r["source"]
    assert r["source"].startswith("cores: --nprocs") and "memory: --memory" in r["source"]
    r = resources.resolve(None, None, {})
    assert r["memory_source"] == "machine" and r["cores"] >= 1


CARD = """
%job
  name     t1
  cluster  {cluster}
  {extra}
  cores    1
  memory   3GB
  time     0:30:00
%files
  h2.gbw
%run
  catrina-scf h2.gbw --method rhf --basis sto-3g --nmr
"""


def _env(tmp):
    e = dict(os.environ)
    e["PATH"] = str(FAKE) + os.pathsep + e["PATH"]
    e["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + e.get("PYTHONPATH", "")
    e["SCRATCH"] = e["TMPU"] = str(tmp / "scratch")
    (tmp / "scratch").mkdir(exist_ok=True)
    return e


def _submit(tmp, *args):
    return subprocess.run([sys.executable, "-m", "catrina.programs", "catrina-submit", *args], cwd=tmp,
                          env=_env(tmp), capture_output=True, text=True, timeout=900)


@pytest.mark.parametrize("cluster_name,extra,directive", [
    ("nibi", "account def-test", "#SBATCH --account=def-test"),
    ("miztli", "queue q_hpc", "#BSUB -q q_hpc"),
])
def test_card_dry_run_directives(tmp_path, cluster_name, extra, directive):
    shutil.copy(H2, tmp_path / "h2.gbw")
    (tmp_path / "t1.cjob").write_text(CARD.format(cluster=cluster_name, extra=extra))
    p = _submit(tmp_path, "t1.cjob", "--dry-run")
    assert p.returncode == 0, p.stderr
    script = (tmp_path / "t1.job.sh").read_text()
    assert directive in script
    assert "CATRINA_NPROCS=1" in script.replace('"', "")
    if cluster_name == "nibi":
        assert "#SBATCH --mem=3G" in script or "#SBATCH --mem=3072M" in script


def test_card_errors_are_reported(tmp_path):
    shutil.copy(H2, tmp_path / "h2.gbw")
    (tmp_path / "t1.cjob").write_text(CARD.format(cluster="nibi", extra=""))          # Nibi needs an account
    p = _submit(tmp_path, "t1.cjob", "--check")
    assert p.returncode != 0 and "account" in (p.stdout + p.stderr).lower()
    (tmp_path / "t2.cjob").write_text(CARD.format(cluster="slurm", extra="").replace("t1", "t2")
                                      .replace("--nmr", "--no-such-option"))
    p = _submit(tmp_path, "t2.cjob", "--check")
    assert p.returncode != 0


@pytest.mark.slow
def test_command_mode_runs_with_fake_slurm(tmp_path):
    shutil.copy(H2, tmp_path / "h2.gbw")
    p = _submit(tmp_path, "--cluster", "slurm", "--cores", "1", "--memory", "2GB", "--time", "0:30:00",
                "--name", "j1", "--", "catrina-scf", "h2.gbw", "--method", "rhf", "--basis", "sto-3g", "--nmr")
    assert p.returncode == 0, p.stdout + p.stderr
    log = (tmp_path / "j1.catrina_job.log").read_text()
    assert "finished" in log
    data = json.loads((tmp_path / "h2_rhf_scf.json").read_text())
    assert "nmr_shielding_ppm" in data and "polarizability_au" not in data
    scf_log = (tmp_path / "h2_rhf.log").read_text()
    assert "memory limit" in scf_log and "CATRINA TERMINATED NORMALLY" in scf_log


def test_card_from_command_adds_inputs(tmp_path):
    shutil.copy(H2, tmp_path / "h2.gbw")
    os.chdir(tmp_path)
    card = cluster.card_from_command(["catrina-scf", "h2.gbw", "--nmr"], cluster="slurm", account="", queue="",
                                     cores=2, memory="4GB", memory_per_core="", walltime="1:00:00", name="x",
                                     email="", files=[])
    assert "h2.gbw" in card["files"] and card["job"]["cores"] in (2, "2")
