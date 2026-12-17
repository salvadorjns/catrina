"""Picture change: density at the nucleus of DKH2 one-electron ions against the exact Dirac density in the same basis."""
import json
import numpy as np


def emit(system, observable, results, oracle, comparisons):
    print("@@BUNDLE " + json.dumps({"system": system, "observable": observable, "results": results,
                                    "oracle": oracle, "comparisons": comparisons}, default=float))


import scipy.linalg
from pyscf import gto, lib
from catrina import electronic_state as es
from catrina.scf_native import x2c1e_hcore
res, ref, comps = {}, {}, []
for Z, el in ((20, "Ca"), (50, "Sn"), (80, "Hg")):
    exps = list(0.1 * 2.8 ** np.arange(18))
    basis = {el: [[0, [e, 1.0]] for e in exps] + [[1, [e, 1.0]] for e in exps[:10]]}
    mol = gto.M(atom=f"{el} 0 0 0", basis=basis, charge=Z - 1, spin=1, verbose=0)
    c = lib.param.LIGHT_SPEED; n = mol.nao_nr(); nuc = mol.atom_coords()[:1]
    s, t, v = mol.intor("int1e_ovlp"), mol.intor("int1e_kin"), mol.intor("int1e_nuc")
    h, Xx, Rx = x2c1e_hcore(t, v, mol.intor("int1e_pnucp"), s, c)
    px = scipy.linalg.eigh(h, s)[1][:, 0]
    D = np.zeros((2 * n, 2 * n)); D[:n, :n] = np.outer(px, px)
    exact = es.density_on_points(mol, es.dm4_from_two_component(D, (np.kron(np.eye(2), Xx), np.kron(np.eye(2), Rx))), nuc)[0]
    nopc = es.density_on_points(mol, es.run_state(mol, "uhf/dkh2", conv=1e-10, picture_change=False).dm4, nuc)[0] / exact - 1
    pc = es.density_on_points(mol, es.run_state(mol, "uhf/dkh2", conv=1e-10, picture_change=True).dm4, nuc)[0] / exact - 1
    res[Z] = {"rel_error_no_pc": nopc, "rel_error_pc": pc}; ref[Z] = exact
    comps.append({"name": f"|rel. error| PC DKH2 (Z={Z})", "value": abs(pc), "reference": 0.0, "tol": 0.1, "unit": "1"})
    comps.append({"name": f"PC/noPC error ratio (Z={Z})", "value": abs(pc) / abs(nopc), "reference": 0.0, "tol": 0.25, "unit": "1"})
emit("one-electron Ca19+, Sn49+, Hg79+, point nucleus, even-tempered s,p basis", "density at the nucleus, DKH2 with and without picture change",
     res, {"values": ref, "source": "X2C-1e = exact Dirac for one electron in the same basis (4c density from X, R)",
           "independence": "E3 in the basis: the reference is the exact one-electron Dirac solution; shares the basis and libcint"}, comps)
