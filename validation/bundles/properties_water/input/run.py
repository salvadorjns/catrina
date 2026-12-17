"""Dipole (finite field = analytic), static polarizability (response vs PySCF) and EFG (vs pyscf.prop.efg) of water."""
import json
import numpy as np

WATER = "O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692"


def emit(system, observable, results, oracle, comparisons):
    print("@@BUNDLE " + json.dumps({"system": system, "observable": observable, "results": results,
                                    "oracle": oracle, "comparisons": comparisons}, default=float))


from pyscf import gto, scf
from pyscf.prop import efg as pefg
from catrina import electronic_state as es, properties as pr
from catrina.scf_native import NativeSCF
mol = gto.M(atom=WATER, basis="cc-pvdz", verbose=0)
mu_ff = pr.dipole_finite_field(mol, "rhf")
mf = scf.RHF(mol).run(conv_tol=1e-12)
mu_ref = mf.dip_moment(unit="au", verbose=0)
s = NativeSCF(mol, "rhf", conv=1e-12); r = s.kernel()
a = pr.polarizability_response(s, r)
from pyscf.prop import polarizability as ppol
a_ref = ppol.rhf.Polarizability(mf).polarizability()
st = es.run_state(mol, "rhf")
V = pr.efg(mol, st.dm4, 0)
V_ref = pefg.rhf.EFG(mf)[0] if hasattr(pefg, "rhf") else pefg.EFG(mf)[0]
comps = [{"name": f"mu_{x}", "value": mu_ff[k], "reference": mu_ref[k], "tol": 1e-5, "unit": "au"} for k, x in enumerate("xyz")]
comps += [{"name": f"alpha_{x}{x}", "value": a[k, k], "reference": a_ref[k, k], "tol": 1e-7, "unit": "au"} for k, x in enumerate("xyz")]
comps += [{"name": f"EFG(O)_{x}{x}", "value": V[k, k], "reference": V_ref[k, k], "tol": 1e-5, "unit": "au"} for k, x in enumerate("xyz")]
emit("H2O cc-pVDZ RHF", "dipole, polarizability, EFG at O", {"mu_ff": mu_ff.tolist(), "alpha": a.tolist(), "efg_O": V.tolist()},
     {"values": {"mu": list(map(float, mu_ref)), "alpha": np.asarray(a_ref).tolist(), "efg_O": np.asarray(V_ref).tolist()},
      "source": "PySCF dip_moment, pyscf-properties polarizability and EFG",
      "independence": "E2: shares libcint and basis; finite-field dipole vs analytic dipole is an independent route (E1)"}, comps)
