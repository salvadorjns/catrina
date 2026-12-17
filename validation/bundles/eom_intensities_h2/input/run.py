"""EOM-CCSD oscillator strengths of H2 (6-31G**), exact for two electrons, against full CI."""
import json
import numpy as np

WATER = "O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692"


def emit(system, observable, results, oracle, comparisons):
    print("@@BUNDLE " + json.dumps({"system": system, "observable": observable, "results": results,
                                    "oracle": oracle, "comparisons": comparisons}, default=float))


from pyscf import gto, scf, fci
from catrina import correlated_properties as cp
mol = gto.M(atom="H 0 0 0; H 0.3 0.2 0.74", basis="6-31g**", verbose=0)
out = cp.eom_ccsd_spectrum(mol, nroots=8, log=lambda x: None)
mf = scf.RHF(mol).run(conv_tol=1e-12)
ci = fci.FCI(mf); ci.nroots = 6
es_, cs = ci.kernel()
dip = np.einsum("pi,xpq,qj->xij", mf.mo_coeff, mol.intor("int1e_r"), mf.mo_coeff)
comps, ref = [], {}
for k in range(1, 6):
    om = es_[k] - es_[0]
    sel = np.abs(out["omega"] - om) < 1e-7
    if not sel.any():
        continue
    t = ci.trans_rdm1(cs[0], cs[k], mf.mo_coeff.shape[1], mol.nelec)
    m = np.einsum("xij,ji->x", dip, t)
    ref[f"{om:.8f}"] = float(2 / 3 * om * m @ m)
    comps.append({"name": f"f(omega={om:.6f})", "value": float(out["f"][sel].sum()), "reference": ref[f"{om:.8f}"], "tol": 1e-8, "unit": "1"})
emit("H2 6-31G**", "EOM-CCSD oscillator strengths", {"omega": out["omega"].tolist(), "f": out["f"].tolist(),
                                                     "biorthogonality": out["diagnostics"]},
     {"values": ref, "source": "PySCF full CI transition densities (EOM-CCSD is exact for two electrons)",
      "independence": "E2: shares libcint and basis; FCI is an independent many-body method"}, comps)
