"""Electron-transfer rates and couplings (atomic units inside; helpers convert).

Rates (two diabatic states D, A; Condon approximation; nonadiabatic regime unless stated):
* Marcus: k = (2 pi/hbar) |V|^2 (4 pi lam kT)^(-1/2) exp(-(dG + lam)^2 / (4 lam kT)).
* Marcus-Levich-Jortner: one quantum mode (hbar w, Huang-Rhys S) at T = 0 plus a classical bath lam_s:
  k = (2 pi/hbar)|V|^2 (4 pi lam_s kT)^(-1/2) sum_n e^-S S^n/n! exp(-(dG + lam_s + n hbar w)^2/(4 lam_s kT)).
* fgr_displaced_oscillators: the exact Fermi-golden-rule rate for displaced harmonic modes at any temperature,
  from the time-domain (Kubo) generating function, plus a classical bath in the short-time limit. It is the
  independent check of both formulas above (MLJ = its hbar w >> kT limit, Marcus its hbar w << kT limit).
* Landau-Zener: transition probability of one passage, P = exp(-2 pi V^2 / (hbar v |dF|)); the transmission
  coefficient of adiabatic TST, kappa = 2 P_a / (1 + P_a) with P_a = 1 - P (Zener/Landau; Newton & Sutin,
  Annu. Rev. Phys. Chem. 35, 437 (1984)), and the adiabaticity parameter of Zusman.
* Superexchange (McConnell, J. Chem. Phys. 35, 508 (1961)): V_eff = V_DB V_BA / dE (V_BB/dE)^(N-1) through N
  identical bridge sites, checked against exact diagonalization of the tight-binding chain.
Couplings:
* generalized Mulliken-Hush (Cave & Newton, Chem. Phys. Lett. 249, 15 (1996)):
  V_DA = mu_12 dE_12 / sqrt((mu_11 - mu_22)^2 + 4 mu_12^2), projected on the donor-acceptor axis.
* reorganization energy by Nelsen's four-point scheme from four SCF energies.
"""
from __future__ import annotations

import math

import numpy as np

KB_AU = 3.166811563e-6            # Eh/K
HBAR = 1.0
AU_TIME_S = 2.4188843265857e-17
EV = 27.211386245988


def marcus_rate(V, dG, lam, T):
    """Nonadiabatic Marcus rate (s^-1); V, dG, lam in Eh, T in K."""
    kT = KB_AU * T
    k = 2 * math.pi / HBAR * V * V / math.sqrt(4 * math.pi * lam * kT) * math.exp(-(dG + lam) ** 2 / (4 * lam * kT))
    return k / AU_TIME_S


def mlj_rate(V, dG, lam_s, hw, S, T, nmax=None):
    """Marcus-Levich-Jortner rate (s^-1): one quantum mode at T = 0 (hw >> kT), classical bath lam_s."""
    kT = KB_AU * T
    nmax = nmax or int(S + 12 * math.sqrt(S + 1) + 20)
    tot = 0.0
    for n in range(nmax + 1):
        fc = math.exp(-S) * S ** n / math.factorial(n)
        tot += fc * math.exp(-(dG + lam_s + n * hw) ** 2 / (4 * lam_s * kT))
    return 2 * math.pi / HBAR * V * V / math.sqrt(4 * math.pi * lam_s * kT) * tot / AU_TIME_S


def fgr_displaced_oscillators(V, dG, modes, T, lam_s=0.0, tmax=None, nt=200001):
    """Exact golden-rule rate (s^-1) for donor/acceptor surfaces that are displaced harmonic oscillators
    modes = [(hbar w, S), ...], at temperature T, with an optional classical bath lam_s (short-time limit):
        k = |V|^2/hbar^2 int dt exp(-i dG t) exp(sum_j -S_j[(2n_j+1) - (n_j+1) e^{-i w_j t} - n_j e^{i w_j t}])
                                   exp(-i lam_s t - lam_s kT t^2)
    (Kubo & Toyozawa 1955; Jortner 1976), integrated numerically. dG = E_A - E_D (negative = downhill)."""
    kT = KB_AU * T
    wmin = min(w for w, _ in modes) if modes else 1.0
    if tmax is None:
        width = math.sqrt(max(sum(S * w * w * (2 / math.expm1(w / kT) + 1) for w, S in modes) + 2 * lam_s * kT, 1e-30))
        tmax = 12.0 / width
    t = np.linspace(-tmax, tmax, nt)
    g = np.zeros_like(t, dtype=complex)
    for w, S in modes:
        n = 1.0 / math.expm1(w / kT)
        g += -S * ((2 * n + 1) - (n + 1) * np.exp(-1j * w * t) - n * np.exp(1j * w * t))
    g += -1j * lam_s * t - lam_s * kT * t * t
    f = np.exp(-1j * dG * t + g)                                # energy -dG goes into the modes
    k = V * V * np.trapezoid(f, t).real if hasattr(np, "trapezoid") else V * V * np.trapz(f, t).real
    return k / AU_TIME_S


def landau_zener(V, v, dF):
    """Diabatic passage probability of one crossing (stays on the diabatic state): exp(-2 pi V^2/(hbar v |dF|))."""
    return math.exp(-2 * math.pi * V * V / (HBAR * abs(v * dF)))


def lz_numerical(V, alpha, tmax=None, n=None):
    """The same probability by integrating i c' = H(t) c with H = [[alpha t/2, V], [V, -alpha t/2]] from -tmax to
    tmax. Start and end are projected on the adiabatic states (their populations converge as (V/alpha t)^2,
    the diabatic ones oscillate): returns the probability of the adiabatic jump = the diabatic passage."""
    tmax = tmax or 40.0 * max(1.0, V / alpha, 1.0 / math.sqrt(alpha))
    n = n or int(max(20000, 30 * tmax * (abs(alpha) * tmax + V)))
    dt = 2 * tmax / n

    def adiabatic(t):
        w, U = np.linalg.eigh(np.array([[alpha * t / 2, V], [V, -alpha * t / 2]]))
        return U
    c = adiabatic(-tmax)[:, 1].astype(complex)            # upper adiabatic state = diabatic 0 at t -> -inf
    t = -tmax
    for _ in range(n):                                          # exact propagator of each step (midpoint H)
        tm = t + dt / 2
        d, off = alpha * tm / 2, V
        w = math.sqrt(d * d + off * off)
        cw, sw = math.cos(w * dt), (math.sin(w * dt) / w if w > 0 else dt)
        U = np.array([[cw - 1j * d * sw, -1j * off * sw], [-1j * off * sw, cw + 1j * d * sw]])
        c = U @ c
        t += dt
    return float(abs(adiabatic(tmax)[:, 0].conj() @ c) ** 2)      # lower adiabatic = diabatic 0 at t -> +inf


def transmission_coefficient(V, v, dF):
    """kappa of adiabatic transition-state theory corrected by Landau-Zener: 2 P_a / (1 + P_a), P_a = 1 - P_LZ."""
    pa = 1.0 - landau_zener(V, v, dF)
    return 2 * pa / (1 + pa)


def adiabaticity(V, lam, T, hw):
    """Zusman/Rips-Jortner adiabaticity parameter gamma = |V|^2/(2 hbar w) sqrt(pi/(lam kT)): << 1 nonadiabatic."""
    return V * V / (2 * HBAR * hw) * math.sqrt(math.pi / (lam * KB_AU * T))


def mcconnell(V_db, V_bb, V_ba, dE, nbridge):
    """Effective donor-acceptor coupling through nbridge identical sites at energy dE above D and A."""
    return V_db * V_ba / dE * (V_bb / dE) ** (nbridge - 1)


def chain_coupling_exact(V_db, V_bb, V_ba, dE, nbridge):
    """Exact effective coupling: half the splitting of the two D/A-like eigenstates of the tight-binding chain
    D - B_1 - ... - B_N - A with degenerate D and A at 0 and bridges at dE."""
    n = nbridge + 2
    H = np.zeros((n, n))
    for i in range(1, n - 1):
        H[i, i] = dE
    H[0, 1] = H[1, 0] = V_db
    H[n - 2, n - 1] = H[n - 1, n - 2] = V_ba
    for i in range(1, n - 2):
        H[i, i + 1] = H[i + 1, i] = V_bb
    w, U = np.linalg.eigh(H)
    da = np.argsort(-(U[0] ** 2 + U[-1] ** 2))[:2]                # the two states with most D/A weight
    return abs(w[da[0]] - w[da[1]]) / 2


def gmh_coupling(dE12, mu11, mu22, mu12, axis=None):
    """Generalized Mulliken-Hush coupling (Eh) from two adiabatic states: energies differ by dE12, dipoles
    mu11, mu22 and transition dipole mu12 (3-vectors, au). axis: the D->A direction (default: mu11 - mu22, or
    mu12 when that vanishes, as in a symmetric system)."""
    mu11, mu22, mu12 = (np.asarray(x, float) for x in (mu11, mu22, mu12))
    d = mu11 - mu22
    if axis is None:
        axis = d if np.linalg.norm(d) > 1e-8 else mu12
    u = np.asarray(axis, float) / np.linalg.norm(axis)
    dmu, m12 = float(d @ u), float(mu12 @ u)
    return abs(m12) * abs(dE12) / math.sqrt(dmu * dmu + 4 * m12 * m12)


def four_point_lambda(e_n_at_n, e_n_at_c, e_c_at_c, e_c_at_n):
    """Nelsen four-point inner-sphere reorganization energy of a self-exchange (Eh):
    lam = [E(N at C geom) - E(N at N geom)] + [E(C at N geom) - E(C at C geom)]."""
    return (e_n_at_c - e_n_at_n) + (e_c_at_n - e_c_at_c)


# ------------------------------------------------------------------------------- couplings from ab initio
def two_state_coupling(atoms, charge=1, spin=1, basis="aug-cc-pvdz", cas=(3, 2), nevpt2=True, axis=None,
                       nucmod=None, log=None, unit="Angstrom"):
    """Electronic coupling from the two lowest adiabatic states of a donor-acceptor system (a dimer cation for
    hole transfer, charge=1, spin=1): state-averaged CASSCF(n,m) over two roots, a two-root CASCI in those
    orbitals and, with nevpt2=True, strongly contracted NEVPT2 on each root. Returns |V| = (E1 - E0)/2 (exact for
    a symmetric dimer, the HAB11 definition) and the GMH coupling from the CASCI dipoles and transition dipole
    with the (NEVPT2) energy gap, which also holds for asymmetric systems. Energies in Eh."""
    from pyscf import fci, gto, mcscf, mrpt, scf
    ne, no = cas
    mol = gto.M(atom=atoms, basis=basis, charge=charge, spin=spin, unit=unit, verbose=0,
                **({"nucmod": nucmod} if nucmod else {}))
    mf = scf.ROHF(mol) if spin else scf.RHF(mol)
    mf.conv_tol = 1e-10
    mf.kernel()
    sa = mcscf.CASSCF(mf, no, ne).state_average_([0.5, 0.5])
    sa.kernel()
    ci = mcscf.CASCI(mf, no, ne)
    ci.fcisolver.nroots = 2
    ci.kernel(sa.mo_coeff)
    e = np.array(ci.e_tot, float)
    if nevpt2:
        e = e + np.array([mrpt.NEVPT(ci, root=i).kernel() for i in range(2)])
    nc = ci.ncore
    C = ci.mo_coeff
    with mol.with_common_orig(np.zeros(3)):
        r = mol.intor("int1e_r")
    rmo = np.einsum("xpq,pi,qj->xij", r, C[:, nc:nc + no], C[:, nc:nc + no])
    dcore = 2 * C[:, :nc] @ C[:, :nc].T
    nel = ci.nelecas
    Z = mol.atom_charges()
    nuc = Z @ mol.atom_coords()

    def dip(i, j):
        if i == j:
            d1 = ci.fcisolver.make_rdm1(ci.ci[i], no, nel)
            return nuc - np.einsum("xpq,pq->x", r, dcore) - np.einsum("xpq,pq->x", rmo, d1)
        t = fci.direct_spin1.trans_rdm1(ci.ci[i], ci.ci[j], no, nel)
        return -np.einsum("xpq,pq->x", rmo, t)
    mu11, mu22, mu12 = dip(0, 0), dip(1, 1), dip(0, 1)
    gap = float(e[1] - e[0])
    v_gmh = gmh_coupling(gap, mu11, mu22, mu12, axis=axis)
    if log:
        log(f"two-state coupling: |V| = (E1-E0)/2 = {gap / 2 * EV * 1000:.1f} meV; GMH {v_gmh * EV * 1000:.1f} meV")
    return {"V_half_splitting": gap / 2, "V_gmh": v_gmh, "energies": e.tolist(), "dipoles": [mu11.tolist(),
            mu22.tolist()], "transition_dipole": mu12.tolist(), "method": ("NEVPT2" if nevpt2 else "CASCI") +
            f" on SA-CASSCF({ne},{no})/{basis}"}


def main(argv=None):
    import argparse
    import json
    ap = argparse.ArgumentParser(prog="catrina-et", description="electron-transfer rates and couplings")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("rate", help="Marcus, Marcus-Levich-Jortner or exact golden-rule rate")
    r.add_argument("--model", choices=["marcus", "mlj", "fgr"], default="marcus")
    r.add_argument("--coupling", type=float, required=True, help="|V| in meV")
    r.add_argument("--dG", type=float, required=True, help="reaction free energy in eV (negative = downhill)")
    r.add_argument("--reorganization", type=float, required=True, help="classical (solvent) lambda in eV")
    r.add_argument("--mode", default="", help="quantum mode: hbar w in cm-1 and Huang-Rhys S, e.g. 1500,1.0")
    r.add_argument("--temperature", type=float, default=298.15)
    z = sub.add_parser("lz", help="Landau-Zener probability and transmission coefficient")
    z.add_argument("--coupling", type=float, required=True, help="|V| in meV")
    z.add_argument("--velocity", type=float, required=True, help="nuclear velocity along the coordinate (au)")
    z.add_argument("--slope-difference", type=float, required=True, help="|dF| of the diabatic surfaces (Eh/bohr)")
    c = sub.add_parser("coupling", help="two-state coupling of a donor-acceptor structure (dimer cation)")
    c.add_argument("structure")
    c.add_argument("--charge", type=int, default=1)
    c.add_argument("--multiplicity", type=int, default=2)
    c.add_argument("--basis", default="aug-cc-pvdz")
    c.add_argument("--cas", default="3,2", help="electrons,orbitals")
    c.add_argument("--no-nevpt2", action="store_true")
    for x in (r, z, c):
        x.add_argument("--json", default="")
    a = ap.parse_args(argv)
    if a.cmd == "rate":
        V, dG, lam, T = a.coupling / 1000 / EV, a.dG / EV, a.reorganization / EV, a.temperature
        modes = []
        if a.mode:
            w, S = (float(t) for t in a.mode.split(","))
            modes = [(w / 219474.63, S)]
        if a.model == "marcus":
            k = marcus_rate(V, dG, lam + sum(w * S for w, S in modes), T)
        elif a.model == "mlj":
            if not modes:
                raise SystemExit("--model mlj needs --mode hbar_w_cm,S")
            k = mlj_rate(V, dG, lam, modes[0][0], modes[0][1], T)
        else:
            k = fgr_displaced_oscillators(V, dG, modes, T, lam_s=lam)
        hw = modes[0][0] if modes else 1000 / 219474.63
        res = {"model": a.model, "rate_s-1": k, "adiabaticity_gamma": adiabaticity(V, lam, T, hw)}
        print(f"{a.model} rate: {k:.4e} s^-1   adiabaticity gamma = {res['adiabaticity_gamma']:.3g} "
              f"({'nonadiabatic: the rate formula applies' if res['adiabaticity_gamma'] < 0.1 else 'NOT nonadiabatic: use adiabatic TST with the LZ transmission coefficient'})")
    elif a.cmd == "lz":
        V = a.coupling / 1000 / EV
        p = landau_zener(V, a.velocity, a.slope_difference)
        res = {"P_diabatic_passage": p, "kappa": transmission_coefficient(V, a.velocity, a.slope_difference)}
        print(f"Landau-Zener: diabatic passage P = {p:.6f}; adiabatic transmission kappa = {res['kappa']:.6f}")
    else:
        from pathlib import Path
        from catrina.molecule import read_xyz
        got = read_xyz(Path(a.structure).read_text())
        sym, X = got[0], got[1]
        atoms = [(s, tuple(float(v) for v in x)) for s, x in zip(sym, X)]
        ne, no = (int(t) for t in a.cas.split(","))
        res = two_state_coupling(atoms, a.charge, a.multiplicity - 1, a.basis, (ne, no), not a.no_nevpt2, log=print,
                                 unit="Bohr")                        # catrina.molecule.read_xyz returns bohr
    if a.json:
        open(a.json, "w").write(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
