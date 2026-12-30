import sys, numpy as np
sys.path.insert(0, "/tmp/ext")
from catrina.methods_extra import build_mol
import pyscf.scf, pyscf.mcscf
import prism.interface, prism.nevpt
mol = build_mol(sys.argv[1], sys.argv[2]); mol.verbose = 0
ne, no, nst = (int(x) for x in sys.argv[3:6])
mf = pyscf.scf.RHF(mol); mf.conv_tol = 1e-12; mf.kernel()
mc = pyscf.mcscf.CASSCF(mf, no, ne); mc.fix_spin_(ss=0); mc = mc.state_average_(np.ones(nst) / nst)
mc.conv_tol = 1e-12; mc.conv_tol_grad = 1e-7; mc.kernel()
print("SA-CASSCF", mc.e_states)
for kind in ("ss", "qd"):
    it = prism.interface.PYSCF(mf, mc, backend="opt_einsum"); it.verbose = 0
    nv = prism.nevpt.NEVPT(it); nv.method_type = kind
    e, ec, osc = nv.kernel()
    print("PRISM", kind, list(e))
