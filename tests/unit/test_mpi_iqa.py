"""IQA/QTAIM of one molecule distributed over MPI ranks (mpi4py, BSD-2): the HF (QTAIM) and MP2 2-RDM (Becke)
tables equal the serial ones."""
import os
import shutil
import subprocess
import sys

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(shutil.which("mpirun") is None, reason="needs mpirun and mpi4py (catrina[mpi])")

SCRIPT = r'''
import sys, numpy as np
from pyscf import gto, scf
from catrina import iqa, mpi_tasks
mol = gto.M(atom="O 0 0 0.117; H 0 0.757 -0.467; H 0 -0.757 -0.467", basis="6-31g", verbose=0)
mf = scf.RHF(mol).run(conv_tol=1e-11)
r = iqa.iqa(mol, mo_coeff=mf.mo_coeff, mo_occ=mf.mo_occ, partition="qtaim", level="coarse", log=None)
c, _ = iqa.iqa_correlated(mol, mf, "mp2", partition="becke", level="coarse", log=lambda *a: None)
if mpi_tasks.rank() == 0:
    np.savez(sys.argv[1], Vxc=r.Vxc, Vcl=r.Vcl, Eint=r.E_int, Eself=r.E_self, DI=r.DI, ranks=mpi_tasks.size(),
             cVxc=c.Vxc, cEint=c.E_int, cDI=c.DI)
'''


def _serial():
    from pyscf import gto, scf
    from catrina import iqa
    mol = gto.M(atom="O 0 0 0.117; H 0 0.757 -0.467; H 0 -0.757 -0.467", basis="6-31g", verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-11)
    r = iqa.iqa(mol, mo_coeff=mf.mo_coeff, mo_occ=mf.mo_occ, partition="qtaim", level="coarse", log=None)
    c, _ = iqa.iqa_correlated(mol, mf, "mp2", partition="becke", level="coarse", log=lambda *a: None)
    return r, c


def test_mpi_iqa_equals_serial(tmp_path):
    pytest.importorskip("mpi4py")
    sc = tmp_path / "run.py"
    sc.write_text(SCRIPT)
    out = tmp_path / "mpi.npz"
    env = dict(os.environ, OMP_NUM_THREADS="1", OMPI_ALLOW_RUN_AS_ROOT="1", OMPI_ALLOW_RUN_AS_ROOT_CONFIRM="1")
    p = subprocess.run(["mpirun", "--oversubscribe", "-np", "2", sys.executable, str(sc), str(out)],
                       capture_output=True, text=True, timeout=900, env=env)
    if p.returncode != 0 and "oversubscribe" in (p.stderr + p.stdout):
        p = subprocess.run(["mpirun", "-np", "2", sys.executable, str(sc), str(out)],
                           capture_output=True, text=True, timeout=900, env=env)
    assert p.returncode == 0, p.stderr[-2000:]
    d = np.load(out)
    assert int(d["ranks"]) == 2
    s, c = _serial()
    for k, v in (("Vxc", s.Vxc), ("Vcl", s.Vcl), ("Eint", s.E_int), ("Eself", s.E_self), ("DI", s.DI),
                 ("cVxc", c.Vxc), ("cEint", c.E_int), ("cDI", c.DI)):           # c: MP2 2-RDM, pair blocks split
        assert np.max(np.abs(d[k] - np.asarray(v))) < 1e-10, k
