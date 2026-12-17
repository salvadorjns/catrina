"""Campaign DAG: ordering, cycle detection, caching, failure propagation, and a real catrina-scf job."""
import json
import sys

import pytest

from catrina import campaign as cp


def _spec(tmp_path, jobs):
    p = tmp_path / "c.json"
    p.write_text(json.dumps({"name": "t", "workdir": "runs", "jobs": jobs}))
    return cp.load(p)


def test_order_and_cycles():
    jobs = [{"id": "c", "command": "x", "after": ["a", "b"]}, {"id": "a", "command": "x"},
            {"id": "b", "command": "x", "after": ["a"]}]
    o = cp.topological_order(jobs)
    assert o.index("a") < o.index("b") < o.index("c")
    with pytest.raises(ValueError, match="cycle"):
        cp.topological_order([{"id": "a", "command": "x", "after": ["b"]}, {"id": "b", "command": "x", "after": ["a"]}])


def test_run_cache_and_failure(tmp_path):
    py = sys.executable
    jobs = [{"id": "a", "command": [py, "-c", "open('a.txt','w').write('1')"]},
            {"id": "b", "command": [py, "-c", "import sys; sys.exit(3)"], "after": ["a"]},
            {"id": "c", "command": [py, "-c", "print(1)"], "after": ["b"]},
            {"id": "d", "command": [py, "-c", "print(2)"], "after": ["a"]}]
    spec = _spec(tmp_path, jobs)
    st, man = cp.run(spec, workers=2, log=lambda x: None)
    assert st == {"a": "done", "b": "failed", "c": "skipped", "d": "done"}
    assert (tmp_path / "runs" / "a" / "a.txt").exists() and man["b"]["returncode"] == 3
    st2, _ = cp.run(cp.load(tmp_path / "c.json"), log=lambda x: None)
    assert st2["a"] == "cached" and st2["d"] == "cached" and st2["b"] == "failed"


def test_real_scf_job(tmp_path):
    (tmp_path / "h2.xyz").write_text("2\n\nH 0 0 0\nH 0 0 0.74\n")
    spec = _spec(tmp_path, [{"id": "scf", "command": ["catrina-scf", "{campaign}/h2.xyz", "--basis", "sto-3g",
                                                      "--method", "rhf", "--outdir", "."]}])
    st, man = cp.run(spec, log=lambda x: None)
    assert st["scf"] == "done"
    out = list((tmp_path / "runs" / "scf").glob("*_scf.json"))
    assert out and abs(json.loads(out[0].read_text())["e_tot"] + 1.1167) < 1e-3


@pytest.mark.parametrize("kind", ["slurm", "pbs"])
def test_batch_scripts_dependencies_and_collect(tmp_path, kind, monkeypatch):
    """Batch export: one script per job with directives, submit.sh chains afterok dependencies; a fake scheduler
    that runs the scripts immediately checks that the scripts execute and that --collect fills the manifest."""
    import os
    import subprocess
    py = sys.executable
    jobs = [{"id": "a", "command": [py, "-c", "open('a.txt','w').write('1')"], "resources": {"cpus": 2, "time": "00:05:00"}},
            {"id": "b", "command": [py, "-c", "print(2)"], "after": ["a"]},
            {"id": "c", "command": [py, "-c", "import sys; sys.exit(4)"], "after": ["a", "b"]}]
    spec = _spec(tmp_path, jobs)
    spec["resources"] = {"mem": "4G", "partition": "short", "setup": ["true"]}
    sub, todo = cp.write_batch(spec, kind, log=lambda x: None)
    assert todo == ["a", "b", "c"]
    js = (tmp_path / "runs" / "a" / "job.sh").read_text()
    if kind == "slurm":
        assert "#SBATCH --cpus-per-task=2" in js and "#SBATCH --time=00:05:00" in js and "#SBATCH --partition=short" in js
    else:
        assert "#PBS -l select=1:ncpus=2:mem=4gb" in js and "#PBS -l walltime=00:05:00" in js and "#PBS -q short" in js
    text = sub.read_text()
    dep = "--dependency=afterok:${J_a}:${J_b}" if kind == "slurm" else "-W depend=afterok:${J_a}:${J_b}"
    assert dep in text
    # fake scheduler on PATH: records its arguments, runs the script, prints a job id
    bindir = tmp_path / "bin"; bindir.mkdir()
    log = tmp_path / "calls.txt"
    exe = "sbatch" if kind == "slurm" else "qsub"
    (bindir / exe).write_text(f"#!/bin/bash\necho \"$@\" >> {log}\nbash \"${{@: -1}}\" > /dev/null 2>&1\n"
                              f"echo $((RANDOM + 100))\n")
    os.chmod(bindir / exe, 0o755)
    monkeypatch.setenv("PATH", str(bindir) + os.pathsep + os.environ["PATH"])
    assert subprocess.call(["bash", str(sub)], stdout=subprocess.DEVNULL) == 0
    calls = log.read_text().splitlines()
    assert len(calls) == 3 and ("afterok:" in calls[2])
    st = cp.collect(cp.load(tmp_path / "c.json"), log=lambda x: None)
    assert st == {"a": "done", "b": "done", "c": "failed"}
    assert (tmp_path / "runs" / "a" / "a.txt").exists()
    # cached jobs are left out of the next submission
    _, todo2 = cp.write_batch(cp.load(tmp_path / "c.json"), kind, log=lambda x: None)
    assert todo2 == ["c"]
