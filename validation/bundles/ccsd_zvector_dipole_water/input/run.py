"""Orbital-relaxed CCSD dipole of water (6-31G): analytic Z-vector vs finite field."""
import json
import numpy as np

WATER = "O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692"


def emit(system, observable, results, oracle, comparisons):
    print("@@BUNDLE " + json.dumps({"system": system, "observable": observable, "results": results,
                                    "oracle": oracle, "comparisons": comparisons}, default=float))


from pyscf import gto, scf, cc
from catrina import correlated_properties as cp
mol = gto.M(atom=WATER, basis="6-31g", verbose=0)
mu = cp.relaxed_dipole_analytic(mol)
def e(F):
    mf = scf.RHF(mol); h = mf.get_hcore() + np.einsum("k,kij->ij", F, mol.intor("int1e_r")); mf.get_hcore = lambda *a: h
    mf.conv_tol = 1e-12; mf.kernel(); c = cc.RCCSD(mf); c.conv_tol = 1e-11; c.kernel()
    return c.e_tot - float(np.dot(F, mol.atom_charges() @ mol.atom_coords()))
d = {}
for h in (1e-3, 5e-4):
    d[h] = -(e(np.array([0, 0, h])) - e(np.array([0, 0, -h]))) / (2 * h)
ref = (4 * d[5e-4] - d[1e-3]) / 3
emit("H2O 6-31G CCSD", "orbital-relaxed dipole (z)", {"mu": mu.tolist()},
     {"values": {"mu_z": ref, "ff_h1e-3": d[1e-3], "ff_h5e-4": d[5e-4]},
      "source": "PySCF RCCSD with the field in the one-electron Hamiltonian, Richardson-extrapolated central differences",
      "independence": "E2: shares libcint and basis; different algorithm (finite field vs Z-vector)"},
     [{"name": "mu_z", "value": mu[2], "reference": ref, "tol": 2e-8, "unit": "au"}])
