"""Normal and specific mass shifts: hydrogen (reduced mass) and helium full CI <p1.p2>."""
import json
import numpy as np

WATER = "O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692"


def emit(system, observable, results, oracle, comparisons):
    print("@@BUNDLE " + json.dumps({"system": system, "observable": observable, "results": results,
                                    "oracle": oracle, "comparisons": comparisons}, default=float))


from pyscf import gto, scf, fci
from catrina import recoil as rc
mol = gto.M(atom="H 0 0 0", basis="aug-cc-pv5z", spin=1, verbose=0)
mf = scf.UHF(mol).run(conv_tol=1e-12)
M = rc.nuclear_mass_me(mol)
rH = rc.mass_shifts_determinant(mol, mf.make_rdm1(), M)
exact = 0.5 * (1 - M / (M + 1))
he = gto.M(atom="He 0 0 0", basis="cc-pvtz", verbose=0)
mh = scf.RHF(he).run(conv_tol=1e-12); n = he.nao_nr()
_, c = fci.FCI(mh).kernel()
d1, d2 = fci.direct_spin1.make_rdm12(c, n, (1, 1))
C = mh.mo_coeff; pm = np.einsum("pi,kpq,qj->kij", C, rc.momentum_matrices(he), C)
p12 = rc.mass_shifts_rdm(C.T @ he.intor("int1e_kin") @ C, pm, d1, d2, 1.0)["SMS"]
emit("H atom (aug-cc-pV5Z), He atom (cc-pVTZ, full CI)", "recoil corrections", {"H_total": rH["total"], "He_p1p2": p12},
     {"values": {"H_reduced_mass_shift": exact, "He_p1p2_exact": 0.1590706},
      "source": "reduced-mass shift 1/2 (1 - M/(M+1)); He <p1.p2> = 0.159 070 6 au (high-precision variational value)",
      "independence": "E3: analytic and published values; basis-set incompleteness is the remaining error"},
     [{"name": "H recoil", "value": rH["total"], "reference": exact, "tol": 2e-3 * exact, "unit": "Eh"},
      {"name": "He <p1.p2>", "value": p12, "reference": 0.1590706, "tol": 3e-3, "unit": "au"}])
