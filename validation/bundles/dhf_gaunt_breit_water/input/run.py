"""Four-component DHF energies of water (6-31G) with Coulomb, Gaunt and Breit interactions."""
import json
import numpy as np

WATER = "O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692"


def emit(system, observable, results, oracle, comparisons):
    print("@@BUNDLE " + json.dumps({"system": system, "observable": observable, "results": results,
                                    "oracle": oracle, "comparisons": comparisons}, default=float))


from pyscf import gto, scf
from catrina.scf_dirac import DiracSCF
mol = gto.M(atom=WATER, basis="6-31g", verbose=0)
res, ref, comps = {}, {}, []
for inter in ("coulomb", "gaunt", "breit"):
    res[inter] = DiracSCF(mol, interaction=inter, conv=1e-11).kernel()
    r = scf.DHF(mol); r.with_gaunt = inter != "coulomb"; r.with_breit = inter == "breit"; r.conv_tol = 1e-11
    ref[inter] = r.kernel()
    comps.append({"name": f"E({inter})", "value": res[inter], "reference": ref[inter], "tol": 1e-9, "unit": "Eh"})
emit("H2O 6-31G", "4c DHF total energy", res,
     {"values": ref, "source": "PySCF scf.DHF (with_gaunt/with_breit)",
      "independence": "E2: shares libcint integrals, basis and point nucleus with CATRINA"}, comps)
