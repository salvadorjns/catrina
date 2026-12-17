"""TDDFT (B3LYP) singlet excitations of water (6-31G)."""
import json
import numpy as np

WATER = "O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692"


def emit(system, observable, results, oracle, comparisons):
    print("@@BUNDLE " + json.dumps({"system": system, "observable": observable, "results": results,
                                    "oracle": oracle, "comparisons": comparisons}, default=float))


from pyscf import dft, gto
from catrina.scf_native import NativeSCF
from catrina.tddft import LinearResponse
mol = gto.M(atom=WATER, basis="6-31g", verbose=0)
s = NativeSCF(mol, "rks", xc="b3lyp", conv=1e-12); lr = LinearResponse(s, s.kernel()); w, f = lr.kernel(5)
m = dft.RKS(mol, xc="b3lyp"); m.conv_tol = 1e-12; m.kernel(); td = m.TDDFT(); td.nstates = 5; td.conv_tol = 1e-10; td.kernel()
comps = [{"name": f"omega_{k}", "value": w[k], "reference": td.e[k], "tol": 1e-8, "unit": "Eh"} for k in range(5)]
comps += [{"name": f"f_{k}", "value": f[k], "reference": td.oscillator_strength()[k], "tol": 1e-7, "unit": "1"} for k in range(5)]
emit("H2O 6-31G B3LYP", "TDDFT excitation energies and oscillator strengths", {"omega": w.tolist(), "f": f.tolist()},
     {"values": {"omega": list(map(float, td.e)), "f": list(map(float, td.oscillator_strength()))},
      "source": "PySCF TDDFT", "independence": "E2: shares libcint, Libxc, basis and DFT grid definition"}, comps)
