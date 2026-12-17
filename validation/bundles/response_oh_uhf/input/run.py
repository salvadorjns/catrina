"""Matrix-free TDHF (RPA) of the OH 2Pi radical (UHF/6-31G) against PySCF tdscf."""
import json
import numpy as np


def emit(system, observable, results, oracle, comparisons):
    print("@@BUNDLE " + json.dumps({"system": system, "observable": observable, "results": results,
                                    "oracle": oracle, "comparisons": comparisons}, default=float))


from pyscf import gto, scf, tdscf
from catrina.response import MatrixFreeResponse
from catrina.scf_native import NativeSCF
mol = gto.M(atom="O 0 0 0; H 0 0 0.97", basis="6-31g", spin=1, verbose=0)
s = NativeSCF(mol, "uhf", "nr", conv=1e-11)
r = s.kernel()
R = MatrixFreeResponse(s, r)
w, f = R.kernel(nroots=6, tol=1e-7)
keep = w > 1e-4
w, f = w[keep], f[keep]
mf = scf.UHF(mol).run(conv_tol=1e-12)
td = tdscf.TDHF(mf); td.nstates = 5; td.conv_tol = 1e-10; td.kernel()
ref_e, ref_f = td.e[td.e > 1e-4], td.oscillator_strength()[td.e > 1e-4]
comps = []
for k in range(2):
    j = int(np.argmin(np.abs(w - ref_e[k])))
    comps.append({"name": f"omega_{k + 1}", "value": w[j], "reference": ref_e[k], "tol": 1e-7, "unit": "Eh"})
    comps.append({"name": f"f_{k + 1}", "value": f[j], "reference": ref_f[k], "tol": 1e-6, "unit": "1"})
emit("OH 2Pi, UHF/6-31G, r = 0.97 A", "TDHF (RPA) excitation energies and oscillator strengths",
     {"omega_Eh": w.tolist(), "f": f.tolist(), "converged": R.converged},
     {"values": {"omega_Eh": ref_e[:2].tolist(), "f": ref_f[:2].tolist()}, "source": "PySCF tdscf.TDHF (UHF)",
      "independence": "E2: shares libcint integrals and the basis; independent SCF and response solver"}, comps)
