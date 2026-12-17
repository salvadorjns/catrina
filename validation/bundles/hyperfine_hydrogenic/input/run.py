"""Four-component hyperfine constant of hydrogen-like 1s states against the exact Dirac (Breit 1930) value."""
import json
import numpy as np


def emit(system, observable, results, oracle, comparisons):
    print("@@BUNDLE " + json.dumps({"system": system, "observable": observable, "results": results,
                                    "oracle": oracle, "comparisons": comparisons}, default=float))


from pyscf import gto, lib
from catrina import epr
from catrina.scf_dirac import DiracSCF
res, ref, comps = {}, {}, []
for Z, el, tol in ((1, "H", 1e-4), (20, "Ca", 2e-3), (50, "Sn", 1e-2)):
    exps = list(0.02 * 2.0 ** np.arange(36))
    basis = {el: [[0, [e, 1.0]] for e in exps] + [[1, [e, 1.0]] for e in exps[:22]]}
    mol = gto.M(atom=f"{el} 0 0 0", basis=basis, charge=Z - 1, spin=1, verbose=0)
    h, S, n2c = DiracSCF(mol).matrices()
    w, U = np.linalg.eigh(S); k = w > 1e-12; X = U[:, k] / np.sqrt(w[k])
    e, c = np.linalg.eigh(X.conj().T @ h @ X)
    nneg = int(np.sum(np.linalg.eigvalsh(S[n2c:, n2c:]) > 1e-12))
    a = epr.a_tensor(mol, (X @ c)[:, [nneg]], S, 0)["principal_MHz"]
    res[Z] = a.tolist(); ref[Z] = epr.dirac_hyperfine_1s(Z, 1.0, lib.param.LIGHT_SPEED) * epr.EH_MHZ
    comps.append({"name": f"A/A_exact(Z={Z})", "value": float(a.mean() / ref[Z]), "reference": 1.0, "tol": tol, "unit": "1"})
emit("hydrogen-like 1s ions, point nucleus, g_N = 1, even-tempered basis 0.02*2^k", "hyperfine constant (4c, first order)",
     res, {"values": ref, "source": "Breit (1930): A = (4/3) alpha^2 g_N Z^3/m_p / (gamma(2 gamma - 1))",
           "independence": "E3: analytic formula; basis-set error only (the point-nucleus Dirac 1s is singular at r = 0)"}, comps)
