"""Four-component g factors of hydrogen-like 1s ions against the exact Dirac (Breit) values."""
import json
import numpy as np

WATER = "O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692"


def emit(system, observable, results, oracle, comparisons):
    print("@@BUNDLE " + json.dumps({"system": system, "observable": observable, "results": results,
                                    "oracle": oracle, "comparisons": comparisons}, default=float))


from pyscf import gto, lib
from catrina import epr
from catrina.scf_dirac import DiracSCF
res, ref, comps = {}, {}, []
for Z, el in ((1, "H"), (50, "Sn"), (80, "Hg")):
    exps = list(0.02 * 2.2 ** np.arange(28 + Z // 10))
    basis = {el: [[0, [e, 1.0]] for e in exps] + [[1, [e, 1.0]] for e in exps[:22]]}
    mol = gto.M(atom=f"{el} 0 0 0", basis=basis, charge=Z - 1, spin=1, verbose=0)
    h, S, n2c = DiracSCF(mol).matrices()
    w, U = np.linalg.eigh(S); k = w > 1e-12; X = U[:, k] / np.sqrt(w[k])
    e, c = np.linalg.eigh(X.conj().T @ h @ X)
    nneg = int(np.sum(np.linalg.eigvalsh(S[n2c:, n2c:]) > 1e-12))
    g = epr.g_tensor(mol, (X @ c)[:, [nneg]], S)["principal"]
    res[Z] = g.tolist(); ref[Z] = epr.dirac_g_hydrogenic(Z, -1, 1, lib.param.LIGHT_SPEED)
    comps.append({"name": f"g(Z={Z})", "value": float(g.mean()), "reference": ref[Z], "tol": 5e-7, "unit": "1"})
emit("hydrogen-like 1s ions, point nucleus, even-tempered basis", "g factor (4c, first order)", res,
     {"values": ref, "source": "exact Dirac g factor, Breit (1928): g = (2/3)(1 + 2 sqrt(1 - (Z alpha)^2))",
      "independence": "E3: analytic formula; basis-set error only"}, comps)
