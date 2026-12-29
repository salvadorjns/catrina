"""Nuclear quantum effects and nonadiabatic dynamics.

* Path-integral molecular dynamics (PIMD) with the PILE thermostat in normal-mode coordinates (Ceriotti, Parrinello,
  Markland & Manolopoulos, J. Chem. Phys. 133, 124104 (2010)): quantum Boltzmann averages of positions and the
  centroid-virial kinetic energy; ring-polymer MD (RPMD, Craig & Manolopoulos, J. Chem. Phys. 121, 3368 (2004))
  is the same propagation without the thermostat on the internal modes.
* Fewest-switches surface hopping (Tully, J. Chem. Phys. 93, 1061 (1990)) and Ehrenfest (mean-field) dynamics
  for two coupled electronic states in one nuclear dimension, with the exact quantum answer from a split-operator
  wave-packet propagation on the same potentials for comparison; Tully's three model problems are built in.

    catrina-qdyn pimd --model harmonic --beads 32 --temperature 300
    catrina-qdyn tully --model 1 --k 10,15,20,25 --trajectories 500
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

KB_AU = 3.166811563e-6          # Eh / K


# ------------------------------------------------------------------------------------------------ PIMD
def ring_normal_modes(P):
    """Orthogonal transformation C (P x P, x_beads = C q_modes) to the free ring-polymer normal modes and their
    frequencies in units of omega_P: 2 sin(k pi / P)."""
    j = np.arange(P)[:, None]
    C = np.zeros((P, P))
    for k in range(P):
        if k == 0:
            C[:, k] = math.sqrt(1 / P)
        elif 2 * k < P:
            C[:, k] = math.sqrt(2 / P) * np.cos(2 * math.pi * j[:, 0] * k / P)
        elif 2 * k == P:
            C[:, k] = math.sqrt(1 / P) * (-1.0) ** j[:, 0]
        else:
            C[:, k] = math.sqrt(2 / P) * np.sin(2 * math.pi * j[:, 0] * k / P)
    return C, 2 * np.sin(np.arange(P) * np.pi / P)


def pimd(force, mass, T, P=32, dt=1.0, steps=20000, equil=2000, x0=0.0, gamma0=None, seed=1, dim=1):
    """PIMD of a particle of mass m (au) in a potential with force(x) -> (V, F) for x of shape (P, dim).
    Returns <x>, <x^2>, the centroid-virial kinetic energy and the potential energy averages."""
    rng = np.random.default_rng(seed)
    beta = 1 / (KB_AU * T)
    betaP = beta / P
    wP = P / beta                                         # hbar = 1
    C, wk = ring_normal_modes(P)
    wk = wk * wP
    x = np.full((P, dim), x0, float)
    p = rng.normal(0, math.sqrt(mass / betaP), (P, dim))
    gam = np.where(wk > 0, 2 * wk, gamma0 if gamma0 is not None else 1e-2)   # PILE-L: critical damping;
    # the centroid friction gamma0 (au^-1) sets how fast the centroid samples the canonical distribution
    c1, c2 = np.exp(-0.5 * dt * gam), np.sqrt(1 - np.exp(-dt * gam))
    V, F = force(x)
    acc = {"x": 0.0, "x2": 0.0, "kin": 0.0, "pot": 0.0, "n": 0}

    def free_step(x, p):
        q, pq = C.T @ x, C.T @ p                          # to normal modes
        for k in range(P):
            if wk[k] == 0:
                q[k] += pq[k] / mass * dt
                continue
            c, s = math.cos(wk[k] * dt), math.sin(wk[k] * dt)
            q0, p0 = q[k].copy(), pq[k].copy()
            q[k] = c * q0 + s / (mass * wk[k]) * p0
            pq[k] = -mass * wk[k] * s * q0 + c * p0
        return C @ q, C @ pq

    def thermostat(p):
        pq = C.T @ p
        pq = c1[:, None] * pq + c2[:, None] * math.sqrt(mass / betaP) * rng.normal(size=pq.shape)
        return C @ pq
    for n in range(steps):
        p = thermostat(p)
        p = p + 0.5 * dt * F
        x, p = free_step(x, p)
        V, F = force(x)
        p = p + 0.5 * dt * F
        p = thermostat(p)
        if n >= equil:
            xc = x.mean(0)
            acc["x"] += float(xc.sum())
            acc["x2"] += float(np.mean(np.sum(x ** 2, 1)))
            acc["kin"] += dim / (2 * beta) - 0.5 / P * float(np.sum((x - xc) * F))         # centroid virial
            acc["pot"] += float(np.mean(V))
            acc["n"] += 1
    m = acc.pop("n")
    return {k: v / m for k, v in acc.items()}


def harmonic(omega, mass):
    def force(x):
        return 0.5 * mass * omega ** 2 * np.sum(x ** 2, 1), -mass * omega ** 2 * x
    return force


def harmonic_exact(omega, mass, T):
    """Quantum <x^2> and <T> of a harmonic oscillator at temperature T (hbar = 1)."""
    b = 1 / (KB_AU * T)
    coth = 1 / math.tanh(b * omega / 2)
    return {"x2": coth / (2 * mass * omega), "kin": omega / 4 * coth, "x2_classical": 1 / (b * mass * omega ** 2),
            "kin_classical": 0.5 / b}


# ------------------------------------------------------------------------------------------------ Tully models
def tully_model(n):
    """Diabatic 2x2 potential V(x) and its derivative for Tully's models 1 (simple avoided crossing),
    2 (dual avoided crossing) and 3 (extended coupling with reflection)."""
    if n == 1:
        A, B, Cc, D = 0.01, 1.6, 0.005, 1.0

        def V(x):
            v11 = np.sign(x) * A * (1 - np.exp(-B * np.abs(x)))
            v12 = Cc * np.exp(-D * x ** 2)
            return np.array([[v11, v12], [v12, -v11]])

        def dV(x):
            d11 = A * B * np.exp(-B * np.abs(x))
            d12 = -2 * Cc * D * x * np.exp(-D * x ** 2)
            return np.array([[d11, d12], [d12, -d11]])
    elif n == 2:
        A, B, Cc, D, E0 = 0.1, 0.28, 0.015, 0.06, 0.05

        def V(x):
            return np.array([[0 * x, Cc * np.exp(-D * x ** 2)], [Cc * np.exp(-D * x ** 2), -A * np.exp(-B * x ** 2) + E0]])

        def dV(x):
            d12 = -2 * Cc * D * x * np.exp(-D * x ** 2)
            return np.array([[0 * x, d12], [d12, 2 * A * B * x * np.exp(-B * x ** 2)]])
    elif n == 3:
        A, B, Cc = 6e-4, 0.1, 0.9

        def V(x):
            v12 = np.where(x < 0, B * np.exp(Cc * x), B * (2 - np.exp(-Cc * x)))
            return np.array([[A + 0 * x, v12], [v12, -A + 0 * x]])

        def dV(x):
            d12 = np.where(x < 0, B * Cc * np.exp(Cc * x), B * Cc * np.exp(-Cc * x))
            return np.array([[0 * x, d12], [d12, 0 * x]])
    else:
        raise ValueError(n)
    return V, dV


def adiabatic(V, dV, x):
    """Adiabatic energies, gradients and the nonadiabatic coupling d12 at x (2 states, real symmetric)."""
    w, U = np.linalg.eigh(V(x))
    G = U.T @ dV(x) @ U
    d12 = G[0, 1] / (w[1] - w[0])
    return w, np.diag(G), d12, U


def exact_wavepacket(model, k0, mass=2000.0, x0=-15.0, sigma=None, L=None, N=4096, dt=None, t_end=None):
    """Exact transmission/reflection probabilities on the lower/upper adiabatic states (asymptotically: on the
    diabatic states, which coincide with the adiabatic ones far from the interaction region) by split-operator
    propagation of a Gaussian packet that starts on the lower state at x0 with momentum k0."""
    V, _ = tully_model(model)
    sigma = sigma or 20.0 / k0
    L = L or max(60.0, 4 * abs(x0))
    x = np.linspace(-L, L, N, endpoint=False)
    dx = x[1] - x[0]
    kgrid = 2 * np.pi * np.fft.fftfreq(N, dx)
    v = V(x)                                              # (2, 2, N)
    # lower adiabatic state at x0 (far left): diabatic state 0 for models 1, 3; state 1 for model 2 (lower there)
    w0, U0 = np.linalg.eigh(V(np.array(x0)))
    psi = np.zeros((2, N), complex)
    g = (2 * np.pi * sigma ** 2) ** -0.25 * np.exp(-(x - x0) ** 2 / (4 * sigma ** 2) + 1j * k0 * x)
    psi[0], psi[1] = U0[0, 0] * g, U0[1, 0] * g
    vel = k0 / mass
    dt = dt or 0.5 * mass / (k0 * 40) * 2
    t_end = t_end or (abs(x0) + 0.6 * L) / vel
    nsteps = int(t_end / dt)
    # exp(-i V dt/2) at every grid point: diagonalize the 2x2 potential once
    a, b, d = v[0, 0], v[0, 1], v[1, 1]
    lam, Ug = np.zeros((2, N)), np.zeros((N, 2, 2))
    for i in range(N):
        ww, uu = np.linalg.eigh(np.array([[a[i], b[i]], [b[i], d[i]]]))
        lam[:, i], Ug[i] = ww, uu
    ph = np.exp(-0.5j * dt * lam)
    kin = np.exp(-0.5j * dt * kgrid ** 2 / mass)
    absorb = np.where(np.abs(x) > 0.85 * L, np.exp(-((np.abs(x) - 0.85 * L) / (0.05 * L)) ** 2 * 0.0), 1.0)

    def half_v(p):
        q = np.einsum("nji,jn->in", Ug, p)                  # U^T psi
        q = ph * q
        return np.einsum("nij,jn->in", Ug, q)
    for _ in range(nsteps):
        psi = half_v(psi)
        psi = np.fft.ifft(kin * np.fft.fft(psi, axis=1), axis=1)
        psi = half_v(psi)
        psi *= absorb
    # asymptotic adiabatic projection: far from the interaction region the adiabatic states are fixed vectors
    out = {}
    for side, mask in (("transmission", x > 5), ("reflection", x < -5)):
        for st in (0, 1):
            xs = 30.0 if side == "transmission" else -30.0
            _, U = np.linalg.eigh(V(np.array(xs)))
            comp = U[0, st] * psi[0] + U[1, st] * psi[1]
            out[f"{side}_{'lower' if st == 0 else 'upper'}"] = float(np.sum(np.abs(comp[mask]) ** 2) * dx)
    return out


def fssh(model, k0, ntraj=500, mass=2000.0, x0=-15.0, sigma=None, dt=1.0, seed=1, ehrenfest=False):
    """Fewest-switches surface hopping (or Ehrenfest) on a Tully model: branching probabilities."""
    V, dV = tully_model(model)
    rng = np.random.default_rng(seed)
    sigma = sigma or 20.0 / k0
    counts = {"transmission_lower": 0, "transmission_upper": 0, "reflection_lower": 0, "reflection_upper": 0}
    eh = {k: 0.0 for k in counts}
    for _ in range(ntraj):
        x = rng.normal(x0, sigma)
        p = rng.normal(k0, 1 / (2 * sigma))
        c = np.array([1.0 + 0j, 0.0j])
        s = 0
        w, g, d12, U = adiabatic(V, dV, x)
        steps = 0
        while -20 < x < 20 and steps < 200000:
            steps += 1
            v = p / mass
            # electrons: i c' = (E - i v d) c (adiabatic basis, 4 RK4 substeps)
            def rhs(cc, w_=w, d_=d12, v_=v):
                Hm = np.array([[w_[0], -1j * v_ * d_], [1j * v_ * d_, w_[1]]])
                return -1j * Hm @ cc
            h = dt
            k1 = rhs(c); k2 = rhs(c + h / 2 * k1); k3 = rhs(c + h / 2 * k2); k4 = rhs(c + h * k3)
            c = c + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            if ehrenfest:
                pops = np.abs(c) ** 2
                Fm = -(pops[0] * g[0] + pops[1] * g[1]) + 2 * np.real(np.conj(c[0]) * c[1]) * d12 * (w[1] - w[0])
                p += Fm * dt
            else:
                p += -g[s] * dt
            x += p / mass * dt
            w_new, g_new, d_new, U_new = adiabatic(V, dV, x)
            if np.sign(np.dot(U_new[:, 0], U[:, 0])) < 0:          # keep the adiabatic phases continuous
                d_new = -d_new
            w, g, d12, U = w_new, g_new, d_new, U_new
            if not ehrenfest:
                o = 1 - s
                d_os = -d12 if o == 1 else d12                     # d_kl = <k|d/dx l>, d_10 = -d_01
                b = -2 * np.real(np.conj(c[o]) * c[s]) * (p / mass) * d_os
                prob = max(0.0, dt * b / max(abs(c[s]) ** 2, 1e-14))
                if rng.random() < prob:
                    kin = p * p / (2 * mass) + w[s] - w[o]
                    if kin > 0:                                     # momentum rescaling along d (1D: p itself)
                        p = math.copysign(math.sqrt(2 * mass * kin), p)
                        s = o
        side = "transmission" if x > 0 else "reflection"
        if ehrenfest:
            pops = np.abs(c) ** 2
            eh[f"{side}_lower"] += pops[0]
            eh[f"{side}_upper"] += pops[1]
        else:
            counts[f"{side}_{'lower' if s == 0 else 'upper'}"] += 1
    if ehrenfest:
        return {k: v / ntraj for k, v in eh.items()}
    return {k: v / ntraj for k, v in counts.items()}


def main(argv=None):
    ap = argparse.ArgumentParser(prog="catrina-qdyn", description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a1 = sub.add_parser("pimd")
    a1.add_argument("--model", default="harmonic", choices=("harmonic",))
    a1.add_argument("--omega-cm1", type=float, default=3000.0)
    a1.add_argument("--mass-u", type=float, default=1.0)
    a1.add_argument("--beads", type=int, default=32)
    a1.add_argument("--temperature", type=float, default=300.0)
    a1.add_argument("--steps", type=int, default=20000)
    a1.add_argument("--dt", type=float, default=2.0)
    a2 = sub.add_parser("tully")
    a2.add_argument("--model", type=int, default=1, choices=(1, 2, 3))
    a2.add_argument("--k", default="10,20,30")
    a2.add_argument("--trajectories", type=int, default=300)
    a2.add_argument("--ehrenfest", action="store_true")
    a2.add_argument("--exact", action="store_true", help="also the exact wave-packet result")
    for x in (a1, a2):
        x.add_argument("--json", default="")
    a = ap.parse_args(argv)
    if a.cmd == "pimd":
        om = a.omega_cm1 / 219474.6313705
        m = a.mass_u * 1822.888486
        r = pimd(harmonic(om, m), m, a.temperature, a.beads, a.dt, a.steps)
        ex = harmonic_exact(om, m, a.temperature)
        res = {"pimd": r, "exact": ex}
        print(f"PIMD, harmonic oscillator {a.omega_cm1} cm-1, {a.temperature} K, {a.beads} beads:")
        print(f"  <x^2> = {r['x2']:.6e} (quantum exact {ex['x2']:.6e}, classical {ex['x2_classical']:.6e})")
        print(f"  <T>   = {r['kin']:.6e} (quantum exact {ex['kin']:.6e}, classical {ex['kin_classical']:.6e})")
    else:
        res = {}
        for k in (float(v) for v in a.k.split(",")):
            r = fssh(a.model, k, a.trajectories, ehrenfest=a.ehrenfest)
            line = f"  k = {k:5.1f}  " + "  ".join(f"{key} {val:.3f}" for key, val in r.items())
            res[str(k)] = {"dynamics": r}
            if a.exact:
                e = exact_wavepacket(a.model, k)
                res[str(k)]["exact"] = e
                line += "   exact: " + "  ".join(f"{key} {val:.3f}" for key, val in e.items())
            print(line)
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
