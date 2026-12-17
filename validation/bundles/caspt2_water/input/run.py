"""IC-CASPT2 of water CAS(4,4)/6-31G (spinor determinant space) against PySCF 2.15 mrpt.caspt2."""
import json
import numpy as np
from pyscf import ao2mo, gto, mcscf, scf
from pyscf.mrpt import caspt2 as pc
from catrina.caspt2 import ic_caspt2

mol = gto.M(atom="O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692", basis="6-31g", verbose=0)
mf = scf.RHF(mol).run(conv_tol=1e-12)
mc = mcscf.CASSCF(mf, 4, 4); mc.conv_tol = 1e-12; mc.conv_tol_grad = 1e-8; mc.kernel()
pt = pc.CASPT2(mc); pt.conv_tol = 1e-12; pt.conv_tol_normt = 1e-10; pt.max_cycle = 200
ref = pt.kernel()[1]
C = mc.mo_coeff; n = C.shape[1]
h = C.T @ mf.get_hcore() @ C; eri = ao2mo.restore(1, ao2mo.kernel(mol, C), n)
hs = np.zeros((2 * n, 2 * n)); es = np.zeros((2 * n,) * 4)
hs[0::2, 0::2] = h; hs[1::2, 1::2] = h
for a in (0, 1):
    for b in (0, 1):
        es[a::2, a::2, b::2, b::2] = eri
r = ic_caspt2(hs, es, 2 * mc.ncore, 8, 4, ecore=mol.energy_nuc())
print("@@BUNDLE " + json.dumps({
    "system": "H2O 6-31G CAS(4,4), CASSCF orbitals of PySCF", "observable": "IC-CASPT2 second-order energy (IPEA 0)",
    "results": r, "oracle": {"values": {"E2": ref}, "source": "PySCF 2.15.0 mrpt.caspt2 (spin-adapted IC-CASPT2)",
                             "independence": "E2: shares libcint, basis and the CASSCF orbitals; different algorithm "
                                             "(RDM-based spin-adapted vs determinant-space spinor)"},
    "comparisons": [{"name": "E2", "value": r["E2"], "reference": ref, "tol": 1e-8, "unit": "Eh"}]}, default=float))
