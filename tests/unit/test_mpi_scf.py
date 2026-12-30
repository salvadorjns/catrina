"""catrina-mpi: an SCF distributed over two MPI processes equals the serial energy (RKS/PBE0 and UHF)."""
import json
import shutil
import subprocess
import sys

import pytest


def _ready():
    """Checked without importing mpi4py or mpi4pyscf: importing them initializes MPI in the pytest process, and an
    mpirun started from an MPI singleton then exits with status 1 and no message."""
    import importlib.util
    from catrina import mpi_scf
    if shutil.which("mpirun") is None or importlib.util.find_spec("mpi4py") is None:
        return False
    return importlib.util.find_spec("mpi4pyscf") is not None or (mpi_scf.DEST / "mpi4pyscf").exists()


@pytest.mark.skipif(not _ready(), reason="needs mpirun, mpi4py and mpi4pyscf (catrina-mpi fetch)")
@pytest.mark.parametrize("xyz, args", [
    ("3\nwater\nO 0 0 0.117\nH 0 0.757 -0.467\nH 0 -0.757 -0.467\n", ["--method", "rks", "--xc", "pbe0"]),
    ("2\nOH\nO 0 0 0\nH 0 0 0.97\n", ["--method", "uhf", "--multiplicity", "2"])])
def test_mpi_equals_serial(tmp_path, xyz, args):
    from catrina.methods_extra import build_mol, mean_field
    f = tmp_path / "m.xyz"
    f.write_text(xyz)
    out = tmp_path / "r.json"
    cmd = ["mpirun", "--allow-run-as-root", "--oversubscribe", "-np", "2", sys.executable, "-m", "catrina.mpi_scf",
           "run", str(f), "--basis", "cc-pvdz", "--json", str(out)] + args
    import os
    # an MPI library already initialized in this pytest process (ipie imports mpi4py) leaves OMPI_/PMIX_ variables
    # that make a nested mpirun exit 1 silently
    env = {k: v for k, v in os.environ.items() if not k.startswith(("OMPI_", "PMIX_", "OPAL_", "PRTE_"))}
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=600, env=env)
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]
    r = json.loads(out.read_text())
    mult = int(args[args.index("--multiplicity") + 1]) if "--multiplicity" in args else 1
    mol = build_mol(str(f), "cc-pvdz", 0, mult)
    e = mean_field(mol, args[1], args[3] if "--xc" in args else "pbe0").e_tot
    assert r["mpi_processes"] == 2 and r["converged"]
    assert abs(r["e_tot"] - e) < 1e-9
