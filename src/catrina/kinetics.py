"""Rate constants from transition-state theory, with tunnelling corrections.

* Eyring (canonical TST, rigid-rotor / harmonic-oscillator partition functions of catrina.thermo; Eyring, J.
  Chem. Phys. 3, 107 (1935); Evans & Polanyi, Trans. Faraday Soc. 31, 875 (1935)):

      k(T) = kappa(T) (k_B T / h) (k_B T / p0)^(m-1) exp(-Delta G^double-dagger / k_B T)

  m = molecularity (number of reactant molecules), p0 = 1 bar (the standard state of the free energies), so
  k is in s^-1 for m = 1 and in m^3 molecule^-1 s^-1 for m = 2 (printed also in cm^3 molecule^-1 s^-1 and
  in M^-1 s^-1).
* Wigner (leading order in hbar^2 for a parabolic barrier; Wigner, Z. Phys. Chem. B 19, 203 (1932)):

      kappa_W = 1 + (1/24) (h c |nu^double-dagger| / k_B T)^2

* Eckart (exact transmission through the asymmetric Eckart barrier, Eckart, Phys. Rev. 35, 1303 (1930); its use
  for rate constants: Johnston & Heicklen, J. Phys. Chem. 66, 532 (1962)): the barrier
  V(x) = A y/(1+y) + B y/(1+y)^2, y = exp(2 pi x / L), is fixed by the forward and reverse barriers V1, V2 (zero-
  point corrected) and the imaginary frequency (A = V1 - V2, B = (V1^1/2 + V2^1/2)^2, L from the curvature);
  P(E) is written out at eckart_transmission and
      kappa_E(T) = exp(V1 / k_B T) / (k_B T) * integral_{E0}^{inf} P(E) exp(-E / k_B T) dE,
  E measured from the reactants, E0 = max(0, V1 - V2). The evidence for P(E) is an independent route
  (``transmission_numerical``): the one-dimensional Schroedinger equation integrated across the same barrier.

    catrina-rate --reactant hcn_rhf_scf.json --ts hcn_ts_guess_ts.json --product hnc_rhf_scf.json \
                 --temperatures 200:1000:100
"""
from __future__ import annotations

import argparse
import sys
import json
import math
from pathlib import Path

import numpy as np

KB = 1.380649e-23            # J/K
H = 6.62607015e-34           # J s
C_CM = 2.99792458e10         # cm/s
NA = 6.02214076e23
HARTREE_J = 4.3597447222071e-18
R_KCAL = 1.987204259e-3      # kcal/mol/K
EH_KCAL = 627.509474
P0 = 1.0e5                   # Pa (1 bar)
ATM = 101325.0


def eyring(dG_eh, T, molecularity=1, kappa=1.0):
    """Rate constant from a free energy of activation (Eh per molecule, standard state 1 bar). SI units:
    s^-1 for m = 1, m^3 molecule^-1 s^-1 for m = 2."""
    kT = KB * T
    return kappa * kT / H * (kT / P0) ** (molecularity - 1) * math.exp(-dG_eh * HARTREE_J / kT)


def wigner(nu_imag_cm1, T):
    u = H * C_CM * abs(nu_imag_cm1) / (KB * T)
    return 1.0 + u * u / 24.0


def _eckart_shape(V1, V2, omega, m=1.0):
    """A, B and L of V(x) = A y/(1+y) + B y/(1+y)^2, y = exp(2 pi x / L), from the barriers V1 (from the left),
    V2 (from the right) and the barrier frequency omega (angular), for a particle of mass m (hbar = 1)."""
    A = V1 - V2
    B = (math.sqrt(V1) + math.sqrt(V2)) ** 2
    # curvature at the top for L = 1, scaled: V''(x*) is proportional to 1 / L^2
    y = (B + A) / (B - A)                      # dV/dy = 0
    x1 = math.log(y) / (2 * math.pi)
    def V(x):
        t = math.exp(2 * math.pi * x)
        return A * t / (1 + t) + B * t / (1 + t) ** 2
    hh = 1e-4
    curv1 = (V(x1 + hh) - 2 * V(x1) + V(x1 - hh)) / hh ** 2
    L = math.sqrt(-curv1 / (m * omega ** 2))
    return A, B, L


def eckart_transmission(E, V1, V2, nu_imag_cm1):
    """Exact transmission probability through the asymmetric Eckart barrier (Eckart 1930); E, V1, V2 in J (E from
    the reactants), the imaginary frequency in cm^-1. Vectorized over E.

    With k1 = sqrt(2 m E), k2 = sqrt(2 m (E - A)) (hbar = 1),  2 pi a = k1 L,  2 pi b = k2 L,
    2 pi d = 2 pi sqrt(m B L^2 / (2 pi^2) - 1/4):
        P = 1 - [cosh 2 pi (a - b) + cosh 2 pi d] / [cosh 2 pi (a + b) + cosh 2 pi d]
    (cos instead of cosh for d^2 < 0). The symmetric case is Landau & Lifshitz, Quantum Mechanics, Sec. 25,
    problem 4; the result does not depend on the mass, only on V1, V2 and the frequency."""
    E = np.asarray(E, float) / HARTREE_J
    v1, v2 = V1 / HARTREE_J, V2 / HARTREE_J
    omega = H * C_CM * abs(nu_imag_cm1) / HARTREE_J             # hbar omega in Eh = omega in au
    A, B, L = _eckart_shape(v1, v2, omega)
    k1 = np.sqrt(2 * np.maximum(E, 0.0))
    k2 = np.sqrt(2 * np.maximum(E - A, 0.0))
    x, y = k1 * L, k2 * L                                       # 2 pi a, 2 pi b
    dd = B * L ** 2 / (2 * math.pi ** 2) - 0.25
    # P = 1 - [cosh(x-y) + cd]/[cosh(x+y) + cd] = 2 sinh x sinh y / [cosh(x+y) + cd], in logarithms (no
    # cancellation for wide barriers, no overflow for large arguments)

    def log_sinh(z):
        return z + np.log1p(-np.exp(-2 * z)) - math.log(2)

    def log_cosh(z):
        return z + np.log1p(np.exp(-2 * z)) - math.log(2)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        num = math.log(2) + log_sinh(x) + log_sinh(y)
        lc = log_cosh(x + y)
        if dd >= 0:
            den = np.logaddexp(lc, float(log_cosh(np.array(2 * math.pi * math.sqrt(dd)))))
        else:
            den = np.log(np.cosh(np.minimum(x + y, 700)) + math.cos(2 * math.pi * math.sqrt(-dd)))
            den = np.where(x + y > 700, lc, den)
        P = np.exp(num - den)
    P = np.where((E > max(A, 0.0)) & (x > 0) & (y > 0), P, 0.0)
    return np.clip(np.nan_to_num(P, nan=0.0), 0.0, 1.0)


def eckart(V1_eh, V2_eh, nu_imag_cm1, T, points=4000):
    """Eckart tunnelling factor kappa(T); barriers in Eh (zero-point corrected, from reactants and products)."""
    V1, V2 = V1_eh * HARTREE_J, V2_eh * HARTREE_J
    if V1 <= 0 or V2 <= 0:
        return 1.0
    kT = KB * T
    E0 = max(0.0, V1 - V2)
    # integrate in u = (E - E0) / kT up to where exp(-u) is negligible, with the barrier region resolved
    umax = (V1 - E0) / kT + 60.0
    u = np.linspace(0.0, umax, points)
    E = E0 + u * kT
    P = eckart_transmission(E, V1, V2, nu_imag_cm1)
    f = P * np.exp(-(E - V1) / kT)            # exp(V1/kT) folded in for stability
    return float(np.trapezoid(f, u) if hasattr(np, "trapezoid") else np.trapz(f, u))


def transmission_numerical(E, A, B, L, mass, hbar=1.0, xmin=None, xmax=None, n=20000):
    """Independent route: transmission through V(x) = A y/(1+y) + B y/(1+y)^2, y = exp(2 pi x / L), from the
    time-independent Schroedinger equation integrated (4th-order Runge-Kutta) from the far right, where only the
    transmitted wave exp(i k2 x) exists, to the far left, where it is split into incident and reflected waves.
    Units are those of hbar and the mass (default hbar = 1)."""
    xmin = -12 * L if xmin is None else xmin
    xmax = 12 * L if xmax is None else xmax

    def V(x):
        y = np.exp(np.clip(2 * np.pi * x / L, -700, 700))
        return A * y / (1 + y) + B * y / (1 + y) ** 2
    k1 = math.sqrt(2 * mass * E) / hbar
    k2 = math.sqrt(2 * mass * (E - A)) / hbar if E > A else None
    if k2 is None:
        return 0.0
    h = (xmax - xmin) / n
    x = xmax
    psi = complex(np.exp(1j * k2 * x))
    dpsi = 1j * k2 * psi
    c = 2 * mass / hbar ** 2

    def f(x, s):
        return np.array([s[1], c * (V(x) - E) * s[0]], dtype=complex)
    s = np.array([psi, dpsi], dtype=complex)
    for _ in range(n):
        k_1 = f(x, s)
        k_2 = f(x - h / 2, s - h / 2 * k_1)
        k_3 = f(x - h / 2, s - h / 2 * k_2)
        k_4 = f(x - h, s - h * k_3)
        s = s - h / 6 * (k_1 + 2 * k_2 + 2 * k_3 + k_4)
        x -= h
    # psi = I exp(i k1 x) + R exp(-i k1 x) at the left end
    Iamp = (s[0] + s[1] / (1j * k1)) / 2 / np.exp(1j * k1 * x)
    return float((k2 / k1) / abs(Iamp) ** 2)


def eckart_parameters(A, B, L, mass, hbar=1.0):
    """V1, V2 and the barrier frequency (angular, in the units of hbar) of V(x) = A y/(1+y) + B y/(1+y)^2."""
    from scipy.optimize import minimize_scalar
    V = lambda x: A * math.exp(2 * math.pi * x / L) / (1 + math.exp(2 * math.pi * x / L)) + \
        B * math.exp(2 * math.pi * x / L) / (1 + math.exp(2 * math.pi * x / L)) ** 2
    r = minimize_scalar(lambda x: -V(x), bounds=(-5 * L, 5 * L), method="bounded", options={"xatol": 1e-12})
    xs, vmax = r.x, V(r.x)
    hh = 1e-4 * L
    curv = (V(xs + hh) - 2 * vmax + V(xs - hh)) / hh ** 2
    omega = math.sqrt(-curv / mass)
    return vmax, vmax - A, omega


# ------------------------------------------------------------------------------------------------ states
def load_state(path, symmetry=None):
    """Energy, frequencies, masses and coordinates from a catrina-scf JSON (with --frequencies) or a catrina-ts
    JSON. Returns a dict with e (Eh), freqs (cm^-1), masses_u, coords_bohr, multiplicity, sigma."""
    r = json.loads(Path(path).read_text())
    if "frequencies_cm1" in r and "coords_bohr" in r:                   # catrina-ts
        st = {"e": float(r["energy"]), "freqs": list(r["frequencies_cm1"]), "masses_u": r["masses_u"],
              "coords_bohr": r["coords_bohr"], "multiplicity": 1, "sigma": 1, "kind": "transition state"}
    else:
        g = r.get("geometry") or {}
        if "frequencies_cm1" not in g:
            raise SystemExit(f"{path}: no frequencies (run catrina-scf with --frequencies)")
        X = np.array(g["coords_angstrom"]) / 0.529177210903
        th = g.get("thermochemistry") or {}
        mol = r.get("molecule") or {}
        st = {"e": float(r.get("e_final", r.get("e_tot"))), "freqs": list(g["frequencies_cm1"]),
              "masses_u": g["masses_u"], "coords_bohr": X.tolist(), "multiplicity": int(mol.get("multiplicity", 1)),
              "sigma": int(th.get("symmetry_number", 1)), "kind": "minimum"}
    if symmetry:
        st["sigma"] = int(symmetry)
    st["path"] = str(path)
    return st


def compute_state(path, kind, scf_argv, workdir, log=print):
    """An .xyz given to catrina-rate: a minimum is optimized with frequencies (catrina-scf --optimize
    --frequencies), a transition state is searched from the guess (catrina-ts, which ends with the frequencies);
    returns the path of the JSON that load_state reads."""
    import subprocess
    import sys
    src = Path(path).resolve()
    out = Path(workdir) / f"{kind}_{src.stem}"
    out.mkdir(parents=True, exist_ok=True)
    if kind == "ts":
        cmd = [sys.executable, "-m", "catrina.ts", str(src), "--outdir", str(out)] + list(scf_argv)
        pattern = "*_ts.json"
    else:
        cmd = [sys.executable, "-m", "catrina.scf_cli", str(src), "--optimize", "--frequencies",
               "--outdir", str(out)] + list(scf_argv)
        pattern = "*_scf.json"
    log(f"catrina-rate: {'transition-state search' if kind == 'ts' else 'optimization + frequencies'} "
        f"of {src.name} ...")
    r = subprocess.run(cmd, capture_output=True, text=True)
    js = sorted(out.glob(pattern))
    if not js or r.returncode not in (0, 2):
        raise SystemExit(f"{' '.join(cmd)} failed:\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}")
    if kind == "ts" and r.returncode == 2:
        raise SystemExit(f"{src.name}: the stationary point found is not a first-order saddle point")
    log(f"            -> {js[0]}")
    return js[0]


def thermo_of(st, T):
    from catrina import thermo
    return thermo.thermochemistry(st["freqs"], st["masses_u"], st["coords_bohr"], st["e"], st["multiplicity"],
                                  "C1", T, P0 / ATM, symmetry=st["sigma"])


def rates(reactants, ts, temperatures, product=None, tunnelling=("wigner", "eckart")):
    imag = [f for f in ts["freqs"] if f < 0]
    if not imag:
        raise SystemExit("the transition state has no imaginary frequency")
    nu = min(imag)
    m = len(reactants)
    zpe_r = sum(thermo_of(s, 298.15)["zpe"] for s in reactants)
    zpe_ts = thermo_of(ts, 298.15)["zpe"]
    e_r = sum(s["e"] for s in reactants)
    V1 = ts["e"] + zpe_ts - e_r - zpe_r
    V2 = None
    if product is not None:
        V2 = ts["e"] + zpe_ts - product["e"] - thermo_of(product, 298.15)["zpe"]
    out = []
    for T in temperatures:
        G_r = sum(thermo_of(s, T)["gibbs_free_energy"] for s in reactants)
        G_ts = thermo_of(ts, T)["gibbs_free_energy"]
        dG = G_ts - G_r
        kw = wigner(nu, T) if "wigner" in tunnelling else None
        ke = eckart(V1, V2 if V2 is not None else V1, nu, T) if "eckart" in tunnelling else None
        k0 = eyring(dG, T, m)
        row = {"T": T, "dG_kcal": dG * EH_KCAL, "k_tst": k0, "kappa_wigner": kw, "kappa_eckart": ke,
               "k_wigner": k0 * kw if kw else None, "k_eckart": k0 * ke if ke else None}
        out.append(row)
    return {"molecularity": m, "V1_kcal": V1 * EH_KCAL, "V2_kcal": V2 * EH_KCAL if V2 is not None else None,
            "imaginary_cm1": nu, "rows": out,
            "units": "s^-1" if m == 1 else "m^3 molecule^-1 s^-1"}


def arrhenius(rows, key="k_tst"):
    T = np.array([r["T"] for r in rows if r.get(key)])
    k = np.array([r[key] for r in rows if r.get(key)])
    if len(T) < 2:
        return None
    b, a = np.polyfit(1 / T, np.log(k), 1)
    return {"Ea_kcal": -b * R_KCAL, "A": math.exp(a)}


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    scf_argv = []
    if "--" in argv:
        i = argv.index("--")
        argv, scf_argv = argv[:i], argv[i + 1:]
    ap = argparse.ArgumentParser(prog="catrina-rate", description=__doc__.split("\n\n")[0],
                                 epilog="An .xyz instead of a JSON is computed first at the catrina-scf level "
                                        "given after '--' (minima: --optimize --frequencies; the transition "
                                        "state: catrina-ts from the guess).")
    ap.add_argument("--reactant", action="append", required=True,
                    help="JSON (catrina-scf --frequencies) or .xyz of a reactant (repeat for two)")
    ap.add_argument("--ts", required=True, help="JSON of the transition state (catrina-ts or catrina-scf) or .xyz guess")
    ap.add_argument("--product", default=None, help="JSON or .xyz of the product (asymmetric Eckart barrier)")
    ap.add_argument("--workdir", default="rate_work", help="where the .xyz inputs are computed")
    ap.add_argument("--temperatures", default="298.15", help="T list or range a:b:step (K)")
    ap.add_argument("--symmetry", default="", help="rotational symmetry numbers, e.g. 'r1=2,ts=1,p=1'")
    ap.add_argument("--e-ts", type=float, default=None, help="electronic energy of the TS (Eh), e.g. a single point")
    ap.add_argument("--e-reactant", default="", help="comma list of reactant energies (Eh)")
    ap.add_argument("--e-product", type=float, default=None)
    ap.add_argument("--json", default="", help="write the results here")
    a = ap.parse_args(argv)
    sym = dict(x.split("=") for x in a.symmetry.split(",") if "=" in x)
    xyz = [p for p in a.reactant + [a.ts] + ([a.product] if a.product else []) if str(p).endswith(".xyz")]
    if xyz and not scf_argv:
        raise SystemExit("catrina-rate: .xyz inputs need the level after '--', e.g. -- --method rhf --basis sto-3g")
    a.reactant = [compute_state(p, "r", scf_argv, a.workdir) if p.endswith(".xyz") else p for p in a.reactant]
    if a.ts.endswith(".xyz"):
        a.ts = compute_state(a.ts, "ts", scf_argv, a.workdir)
    if a.product and a.product.endswith(".xyz"):
        a.product = compute_state(a.product, "p", scf_argv, a.workdir)
    rs = [load_state(p, sym.get(f"r{i + 1}")) for i, p in enumerate(a.reactant)]
    ts = load_state(a.ts, sym.get("ts"))
    pr = load_state(a.product, sym.get("p")) if a.product else None
    if a.e_ts is not None:
        ts["e"] = a.e_ts
    for i, v in enumerate(x for x in a.e_reactant.split(",") if x):
        rs[i]["e"] = float(v)
    if pr is not None and a.e_product is not None:
        pr["e"] = a.e_product
    if ":" in a.temperatures:
        t0, t1, dt = (float(v) for v in a.temperatures.split(":"))
        temps = list(np.arange(t0, t1 + 1e-9, dt))
    else:
        temps = [float(v) for v in a.temperatures.split(",")]
    res = rates(rs, ts, temps, pr)
    from catrina import log_beauty
    print(log_beauty.rate_report(res))
    res["arrhenius_tst"] = arrhenius(res["rows"], "k_tst")
    res["arrhenius_eckart"] = arrhenius(res["rows"], "k_eckart")
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
