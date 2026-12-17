"""First-order Uehling 1s shift of hydrogen-like ions with a Fermi nucleus."""
import json
import numpy as np

WATER = "O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692"


def emit(system, observable, results, oracle, comparisons):
    print("@@BUNDLE " + json.dumps({"system": system, "observable": observable, "results": results,
                                    "oracle": oracle, "comparisons": comparisons}, default=float))


import math
from scipy.interpolate import CubicSpline
from pyscf import lib
from catrina import nuclear, nuclear_qed as nq
from catrina.validation_radial_dirac import energy_for_potential
ref = {50: (4.6519, -0.251334 + 0.000674), 80: (5.4648, -0.331025 + 0.006585), 92: (5.8571, -0.406406 + 0.01822)}
c = lib.param.LIGHT_SPEED; bohr = nuclear.PYSCF_BOHR_IN_FM
res, comps = {}, []
for Z, (R, F_ref) in ref.items():
    cc, aa = nq.fermi_parameters(R)
    rr = np.linspace(0, cc + 40 * aa, 40001) / bohr
    rho = nq.fermi_density(rr * bohr, cc, aa) * bohr ** 3
    vn = nq.spherical_potential(rr, rho); sv = CubicSpline(rr, vn)
    VF = lambda r: -Z * float(sv(r)) if r < rr[-1] else -Z / r
    ru = np.geomspace(1e-8, 0.2, 400); uu = nq.uehling_finite(ru, Z, rr[::20], rho[::20])
    su = CubicSpline(np.log(ru), ru * uu)
    U = lambda r: float(su(math.log(r))) / r if r < ru[-1] else 0.0
    e0 = energy_for_potential(Z, VF, -Z * vn[0], R / bohr, c=c, npts=120)
    lam, w = 1e-2, (e0 * 1.001, e0 * 0.999)
    ep = energy_for_potential(Z, lambda r: VF(r) + lam * U(r), -Z * vn[0] + lam * uu[0], R / bohr, c=c, window=w, npts=12)
    em = energy_for_potential(Z, lambda r: VF(r) - lam * U(r), -Z * vn[0] - lam * uu[0], R / bohr, c=c, window=w, npts=12)
    F = (ep - em) / (2 * lam) / (c * c * (1 / c / math.pi) * (Z / c) ** 4)
    res[Z] = F
    comps.append({"name": f"F(Z={Z})", "value": F, "reference": F_ref, "tol": 2e-4 * abs(F_ref), "unit": "dimensionless"})
emit("hydrogen-like ions Z=50, 80, 92, Fermi nucleus", "first-order Uehling 1s shift F(Z alpha)", res,
     {"values": {Z: v[1] for Z, v in ref.items()},
      "source": "Yerokhin & Shabaev, J. Phys. Chem. Ref. Data 44, 033103 (2015), Table II, Ue(pnt)+Ue(fns)",
      "independence": "E3: published values; CATRINA's radial Dirac solver and its Uehling potential are its own"}, comps)
