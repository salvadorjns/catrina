"""CASSCF starts and DMRG, against references that do not use CATRINA's code.
- CASSCF: water/STO-3G (4,4) has several stationary points; CATRINA's starts (SCF orbitals and MP2 natural
  orbitals, lowest kept) reach the global minimum, which PySCF finds from randomly rotated starts. The same
  Hamiltonian is used on both sides (CATRINA's default Gaussian nuclei = PySCF nucmod 'G').
- DMRG (block2) with a sufficient bond dimension equals the exact CASCI of the same active space."""
import json

import numpy as np
import pytest

pytest.importorskip("pyscf")
WATER = "3\nw\nO 0 0 0.117\nH 0 0.757 -0.467\nH 0 -0.757 -0.467\n"


def _run(tmp_path, xyz, args):
    from catrina import scf_cli
    f = tmp_path / "m.xyz"
    f.write_text(xyz)
    assert scf_cli.main([str(f), "--method", "rhf", "--outdir", str(tmp_path)] + args) == 0
    return json.loads((tmp_path / "m_rhf_scf.json").read_text())


def test_casscf_reaches_the_global_minimum(tmp_path):
    from pyscf import gto, mcscf, scf
    from scipy.linalg import expm
    c = _run(tmp_path, WATER, ["--basis", "sto-3g", "--correlation", "casscf", "--cas", "4,4"])["correlation"]
    mol = gto.M(atom=WATER.split("\n", 2)[2], basis="sto-3g", nucmod="G", verbose=0)
    mf = scf.RHF(mol).run()
    es = []
    for st in range(12):
        rng = np.random.default_rng(st)
        a = rng.normal(size=(mol.nao, mol.nao)) * (0.0 if st == 0 else 0.3)
        mc = mcscf.CASSCF(mf, 4, 4)
        mc.fix_spin_(ss=0)
        mc.conv_tol = 1e-10
        try:
            e = mc.kernel(mf.mo_coeff @ expm(a - a.T))[0]
        except Exception:                                            # noqa: BLE001 - some random starts fail
            continue
        if mc.converged:
            es.append(e)
    assert len(es) >= 6 and c["e_total"] <= min(es) + 1e-6


def test_dmrg_equals_casci(tmp_path):
    pytest.importorskip("pyblock2")
    d = _run(tmp_path, "2\nN2\nN 0 0 0\nN 0 0 1.10\n", ["--basis", "6-31g", "--correlation", "dmrg,casci",
                                                       "--cas", "6,6", "--dmrg-bond-dim", "200"])
    m = d["correlation_methods"]
    assert abs(m["dmrg"]["e_total"] - m["casci"]["e_total"]) < 1e-8
