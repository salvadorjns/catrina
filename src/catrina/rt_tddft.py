"""catrina-rt: real-time propagation of the one-electron density (RT-TDHF / RT-TDDFT, closed shell) and the
reactivity descriptors as they evolve in time.

The density matrix in the orthonormal (Loewdin) basis, D' = S^1/2 D S^1/2, obeys the von Neumann equation
    i dD'/dt = [F'(t), D'],   F'(t) = S^-1/2 (F[D(t)] + E(t) . r) S^-1/2 ,
propagated with the exponential midpoint (second-order Magnus) rule
    D'(t+dt) = U D'(t) U^dagger,   U = exp(-i F'(t + dt/2) dt),
with F'(t + dt/2) obtained self-consistently (predictor: linear extrapolation; corrector: the mean of F'(t) and
F'(t+dt), iterated to 1e-10). Castro, Marques & Rubio, J. Chem. Phys. 121, 3425 (2004); Li, Smith, Markevitch,
Romanov, Levis & Schlegel, Phys. Chem. Chem. Phys. 7, 233 (2005).

Perturbations: a delta kick D' -> exp(-i k r'.e) D' exp(+i k r'.e) at t = 0 (linear response: the absorption
spectrum S(w) = (2w/3pi) Im alpha(w) from the Fourier transform of the induced dipole, Yabana & Bertsch, Phys. Rev.
B 54, 4484 (1996)), or a field E(t) = E0 sin(w t) sin^2(pi t/T) along an axis.

Recorded at every step: the dipole, the energy E[D(t)], the Loewdin charges q_A(t) = Z_A - sum_mu in A D'_mumu, the
charge flow dq_A/dt, the populations of the ground-state orbitals n_i(t) = <phi_i|D|phi_i>, and the instantaneous
frontier-orbital descriptors of the propagated Fock matrix (eigenvalues of F'(t)): mu_K(t) = (e_H + e_L)/2,
eta_K(t) = e_L - e_H, omega_K(t) = mu_K^2/(2 eta_K). The last ones are the Koopmans form of conceptual DFT applied
to the instantaneous Hamiltonian; they say how the electron-donating and -accepting tendencies of the molecule
change while it is driven, and they are labelled as such (they are not the finite-difference I and A of the
time-dependent system).

    catrina-rt h2o.xyz --basis sto-3g --method rhf --kick 1e-4 --axis z --dt 0.1 --steps 4000
    catrina-rt h2o.xyz --basis def2-svp --method rks --xc pbe --field 0.01 --omega 0.35 --cycles 6 --axis z
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.linalg import expm

EV = 27.211386245988
AU_FS = 0.02418884326585747


class RealTime:
    def __init__(self, mf):
        self.mf, self.mol = mf, mf.mol
        S = mf.get_ovlp()
        w, v = np.linalg.eigh(S)
        self.X = v @ np.diag(w ** -0.5) @ v.T            # S^-1/2
        self.Sh = v @ np.diag(w ** 0.5) @ v.T            # S^1/2
        self.h = mf.get_hcore()
        self.r = self.mol.intor("int1e_r")               # <mu|r|nu> (electron position)
        self.is_ks = hasattr(mf, "xc")
        if self.is_ks:
            ni = mf._numint
            omega, alpha, hyb = ni.rsh_and_hybrid_coeff(mf.xc, spin=self.mol.spin)
            if abs(omega) > 1e-12:
                raise SystemExit("catrina-rt: range-separated hybrids are not implemented in the propagator")
            self.hyb = hyb
            if mf.grids.coords is None:
                mf.grids.build()
        else:
            self.hyb = 1.0
        self.C0, self.occ0 = mf.mo_coeff, mf.mo_occ
        self.e_nuc = self.mol.energy_nuc()
        Z = self.mol.atom_charges()
        self.mu_nuc = Z @ self.mol.atom_coords()
        self.ao_atom = np.array([s[0] for s in self.mol.ao_labels(fmt=False)])
        nao = self.mol.nao_nr()
        # small bases: the full ERI tensor once, J and K by contraction (a propagation calls them ~10^4 times)
        self.eri = None
        if nao <= 80:
            g = self.mol.intor("int2e").reshape(nao, nao, nao, nao)
            self.eri = (g.reshape(nao * nao, nao * nao),                                    # J_ij = (ij|kl) D_kl
                        np.ascontiguousarray(g.transpose(0, 3, 1, 2)).reshape(nao * nao, nao * nao))  # K_ij = (ik|lj) D_kl

    # --------------------------------------------------------------------------- Fock and energy
    def fock(self, D, field=None):
        """AO Fock matrix of a complex Hermitian density D (closed shell, total density) and the energy."""
        mf, mol = self.mf, self.mol
        Dr, Di = D.real, D.imag
        vj, vk = self.jk(Dr, 1)
        F = self.h + vj - 0.5 * self.hyb * vk
        e2 = 0.5 * np.einsum("ij,ji", Dr, vj) - 0.25 * self.hyb * np.einsum("ij,ji", Dr, vk)
        if np.abs(Di).max() > 1e-14 and self.hyb:
            _, vki = self.jk(Di, 2)
            F = F - 0.5j * self.hyb * vki
            e2 += -0.25 * self.hyb * np.einsum("ij,ji", Di, vki).real * (-1)   # Tr(Di K[Di]) with K antisymmetric
        exc = 0.0
        if self.is_ks:
            n, exc, vxc = mf._numint.nr_rks(mol, mf.grids, mf.xc, Dr)
            F = F + vxc
        E = float(np.einsum("ij,ji", Dr, self.h).real + e2 + exc + self.e_nuc)
        if field is not None:
            F = F + np.einsum("x,xij->ij", field, self.r)        # electrons: V = +E.r
        return F, E

    def jk(self, D, hermi):
        if self.eri is not None:
            n = D.shape[0]
            d = D.reshape(-1)
            return (self.eri[0] @ d).reshape(n, n), (self.eri[1] @ d).reshape(n, n)
        return self.mf.get_jk(self.mol, D, hermi=hermi)

    def to_ortho(self, D):
        return self.Sh @ D @ self.Sh

    def to_ao(self, Dp):
        return self.X @ Dp @ self.X

    def dipole(self, D):
        return self.mu_nuc - np.einsum("xij,ji->x", self.r, D).real

    def lowdin_charges(self, Dp):
        pop = np.zeros(self.mol.natm)
        np.add.at(pop, self.ao_atom, np.diag(Dp).real)
        return self.mol.atom_charges() - pop

    # --------------------------------------------------------------------------- propagation
    def run(self, dt=0.1, steps=2000, kick=None, axis="z", field=None, record_every=1, log=print, tol=1e-10):
        e_axis = {"x": np.array([1.0, 0, 0]), "y": np.array([0, 1.0, 0]), "z": np.array([0, 0, 1.0])}[axis]
        D = self.mf.make_rdm1().astype(complex)
        Dp = self.to_ortho(D)
        if kick:
            rp = self.X @ np.einsum("x,xij->ij", e_axis, self.r) @ self.X         # r.e in the orthonormal basis
            Uk = expm(-1j * kick * rp)
            Dp = Uk @ Dp @ Uk.conj().T
        fld = (lambda t: None) if field is None else (lambda t: field(t) * e_axis)
        Fp_of = lambda Dp_, t: self.X @ self.fock(self.to_ao(Dp_), fld(t))[0] @ self.X
        Fp_prev = Fp = Fp_of(Dp, 0.0)
        S_mo = self.C0.T @ self.mf.get_ovlp()                                     # projects onto ground MOs
        nocc = int(np.sum(self.occ0 > 0))
        rec = {"t": [], "dipole": [], "energy": [], "charges": [], "mu_K": [], "eta_K": [], "omega_K": [],
               "trace": [], "idempotency": [], "occupations": []}

        def record(t, Dp_, Fp_):
            D_ = self.to_ao(Dp_)
            F_, E_ = self.fock(D_, None)
            e = np.linalg.eigvalsh(self.X @ F_ @ self.X)
            eh, el = e[nocc - 1], e[nocc]
            rec["t"].append(t)
            rec["dipole"].append(self.dipole(D_).tolist())
            rec["energy"].append(E_)
            rec["charges"].append(self.lowdin_charges(Dp_).tolist())
            mu, eta = 0.5 * (eh + el), el - eh
            rec["mu_K"].append(float(mu))
            rec["eta_K"].append(float(eta))
            rec["omega_K"].append(float(mu * mu / (2 * eta)))
            rec["trace"].append(float(np.trace(Dp_).real))
            rec["idempotency"].append(float(np.abs(Dp_ @ Dp_ / 2 - Dp_).max()))
            n_i = np.einsum("ip,pq,iq->i", S_mo, D_, S_mo).real
            rec["occupations"].append(n_i.tolist())
        record(0.0, Dp, Fp)
        for k in range(steps):
            t = k * dt
            Fmid = 1.5 * Fp - 0.5 * Fp_prev if k else Fp                 # predictor
            for _ in range(20):
                U = expm(-1j * dt * Fmid)
                Dn = U @ Dp @ U.conj().T
                Fn = Fp_of(Dn, t + dt)
                new = 0.5 * (Fp + Fn)
                if np.abs(new - Fmid).max() < tol:
                    Fmid = new
                    break
                Fmid = new
            U = expm(-1j * dt * Fmid)
            Dp = U @ Dp @ U.conj().T
            Fp_prev, Fp = Fp, Fp_of(Dp, t + dt)
            if (k + 1) % record_every == 0:
                record(t + dt, Dp, Fp)
            if log and (k + 1) % max(1, steps // 10) == 0:
                log(f"  t = {(t + dt):9.2f} au ({(t + dt) * AU_FS:7.3f} fs)  E = {rec['energy'][-1]:.10f}  "
                    f"mu_z = {rec['dipole'][-1][2]:+.6f}")
        rec["dt"], rec["steps"], rec["axis"], rec["kick"] = dt, steps, axis, kick
        return rec


def spectrum(rec, damping=None, wmax=2.0, npts=4000):
    """S(w) = (2 w / pi) Im[alpha_aa(w)] / 3 ... for one axis a: the induced dipole along the kick axis,
    Fourier transformed with an exponential damping exp(-t/tau) (tau = T/5 by default)."""
    t = np.array(rec["t"])
    a = "xyz".index(rec["axis"])
    mu = np.array(rec["dipole"])[:, a]
    dmu = mu - mu[0] if rec.get("kick") else mu
    T = t[-1]
    tau = damping or T / 5
    w = np.linspace(1e-4, wmax, npts)
    f = dmu * np.exp(-t / tau)
    alpha = np.array([np.trapezoid(f * np.exp(1j * wi * t), t) if hasattr(np, "trapezoid")
                      else np.trapz(f * np.exp(1j * wi * t), t) for wi in w]) / rec["kick"]
    S = 2 * w / np.pi * alpha.imag
    return w, S


def peaks(w, S, threshold=0.02):
    """Positions of the local maxima of S above threshold * max(S), refined by a parabola through 3 points."""
    out = []
    smax = S.max()
    for i in range(1, len(S) - 1):
        if S[i] > S[i - 1] and S[i] >= S[i + 1] and S[i] > threshold * smax:
            y0, y1, y2 = S[i - 1], S[i], S[i + 1]
            d = (y0 - y2) / (2 * (y0 - 2 * y1 + y2))
            out.append(float(w[i] + d * (w[1] - w[0])))
    return out


def ground_state(mol, method, xc, conv=1e-11):
    from pyscf import dft, scf
    if method == "rhf":
        mf = scf.RHF(mol)
    elif method == "rks":
        mf = dft.RKS(mol)
        mf.xc = xc
    else:
        raise SystemExit("catrina-rt: --method rhf or rks (closed shell)")
    mf.conv_tol = conv
    mf.verbose = 0
    mf.kernel()
    return mf


def main(argv=None):
    ap = argparse.ArgumentParser(prog="catrina-rt", description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("structure")
    ap.add_argument("--basis", required=True)
    ap.add_argument("--method", default="rhf", choices=("rhf", "rks"))
    ap.add_argument("--xc", default="pbe")
    ap.add_argument("--charge", type=int, default=0)
    ap.add_argument("--dt", type=float, default=0.1, help="time step (au; 1 au = 24.19 as)")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--axis", default="z", choices=("x", "y", "z"))
    ap.add_argument("--kick", type=float, default=None, help="delta-kick strength (au), e.g. 1e-4")
    ap.add_argument("--field", type=float, default=None, help="field amplitude E0 (au) of a sin^2 pulse")
    ap.add_argument("--omega", type=float, default=0.3, help="carrier frequency of the pulse (Eh)")
    ap.add_argument("--cycles", type=float, default=6, help="pulse length in optical cycles")
    ap.add_argument("--record-every", type=int, default=1)
    ap.add_argument("--json", default="")
    a = ap.parse_args(argv)
    if (a.kick is None) == (a.field is None):
        ap.error("give either --kick (spectrum) or --field (driven dynamics)")
    from catrina import molecule as MOL, native
    m = MOL.load(a.structure, a.charge, 1)
    mol = native.build_pyscf_molecule(m, a.basis)[0]
    mol.verbose = 0
    mf = ground_state(mol, a.method, a.xc)
    print(f"catrina-rt: ground state E = {mf.e_tot:.10f} Eh ({a.method}{'/' + a.xc if a.method == 'rks' else ''}/"
          f"{a.basis}); {a.steps} steps of {a.dt} au = {a.steps * a.dt * AU_FS:.3f} fs")
    rt = RealTime(mf)
    field = None
    if a.field is not None:
        T = 2 * np.pi / a.omega * a.cycles
        field = lambda t: a.field * np.sin(a.omega * t) * np.sin(np.pi * min(t, T) / T) ** 2
    rec = rt.run(a.dt, a.steps, kick=a.kick, axis=a.axis, field=field, record_every=a.record_every)
    E = np.array(rec["energy"])
    print(f"  energy drift after the perturbation: {np.ptp(E[1:]) if a.kick else float('nan'):.2e} Eh; trace "
          f"error {np.ptp(rec['trace']):.1e}; idempotency {max(rec['idempotency']):.1e}")
    out = {"method": a.method, "xc": a.xc if a.method == "rks" else None, "basis": a.basis, "record": rec,
           "e_ground": mf.e_tot}
    if a.kick:
        w, S = spectrum(rec)
        pk = peaks(w, S)
        out["peaks_eh"] = pk
        print("  absorption peaks (eV): " + ", ".join(f"{p * EV:.3f}" for p in pk[:12]))
    else:
        q = np.array(rec["charges"])
        print("  Loewdin charges: start " + " ".join(f"{v:+.4f}" for v in q[0]) + "   end " +
              " ".join(f"{v:+.4f}" for v in q[-1]))
        print(f"  mu_K(t): {min(rec['mu_K']) * EV:.4f} .. {max(rec['mu_K']) * EV:.4f} eV   eta_K(t): "
              f"{min(rec['eta_K']) * EV:.4f} .. {max(rec['eta_K']) * EV:.4f} eV")
    path = Path(a.json) if a.json else Path(Path(a.structure).stem + f"_{a.method}_rt.json")
    path.write_text(json.dumps(out))
    print(f"written: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
