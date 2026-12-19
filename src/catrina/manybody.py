"""Many-body methods of the Gaussian/ORCA repertoire for every CATRINA reference, in spin orbitals / spinors.

All methods act on a ``SpinorHamiltonian`` (catrina.engine.correlated): the spin-orbital Hamiltonian of an rhf/uhf
reference with any scalar Hamiltonian (nr, dkh1-5, zora, sfx2c1e), the two-component X2C/ZORA spin-orbit
Hamiltonian of a ghf reference, or the four-component no-pair Dirac-Coulomb(-Gaunt/Breit) Hamiltonian of a dhf
reference. They run in the semicanonical basis with the frozen core folded in.

Perturbation theory (Moller-Plesset partitioning, canonical reference):
    mp3, mp2.5 (MP2 + E3/2; Pitonak et al., ChemPhysChem 10, 282 (2009)),
    mp4(dq), mp4(sdq), mp4 (= MP4(SDTQ))
Coupled-pair family (Ahlrichs; Wennmohs & Neese, Chem. Phys. 343, 217 (2008)):
    lccd, lccsd (= CEPA(0)), cepa(1), cepa(3), acpf (Gdanitz & Ahlrichs 1988), aqcc (Szalay & Bartlett 1993),
    cisd+q (Davidson correction), ccd
Diagnostics of every amplitude method: T1 (Lee & Taylor 1989), D1 (Janssen & Nielsen 1998), D2 (Nielsen &
Janssen 1999), largest amplitudes (spin-orbital forms).

Implementation. The projected CCSD residual of PySCF's spin-orbital GCCSD (complex integrals) is a polynomial in
a scaling of the amplitudes; its constant, linear and quadratic parts are extracted exactly from residual
evaluations at scaled amplitudes (central differences, exact for the quartic dependence on T1). With R0 the
constant part (<ab||ij>, f_ai), L the linear part without the diagonal Fock term (D t) and Q the quadratic part:
    MP:  t(1) = R0/D, t(2) = L[t(1)]/D, E2 = 1/4 <ij||ab> t(1), E3 = 1/4 <ij||ab> t(2),
         E4 = E4_S + E4_D + E4_T + E4_Q with E4_S = sum |L1[t(1)]|^2/D_ia, E4_D = 1/4 sum |L2[t(1)]|^2/D_ijab,
         E4_T = the [T] term of (T) with t(1) (E_T[4]), E4_Q = 1/4 sum conj(t(1)) Q2[t(1)]
    coupled pairs:  R0 + L[t] + D t - Delta * t = 0 (singles and doubles), with the shift Delta of the method;
    CCD: the full doubles residual with T1 = 0.
Every formula is checked against Rayleigh-Schrodinger perturbation theory in the full determinant space
(tests/unit/test_manybody.py) and against PySCF's CISD and CCD for closed shells.

Spin-orbital pair energies e_ij = 1/2 sum_ab <ij||ab> t_ij^ab define the pair-specific CEPA shifts
(CEPA(1): 1/2 sum_k (e_ik + e_jk); CEPA(3): sum_k (e_ik + e_jk) - e_ij; singles of both: sum_k e_ik, which keeps
both exact for two electrons). ORCA and Psi4 use spatial-orbital pairs
for closed shells; the size-only shifts (CISD, CEPA(0), ACPF, AQCC) are identical in both formulations, the
pair-specific ones differ slightly (the spin-orbital form is the one defined for any reference, including
spinors)."""
from __future__ import annotations

import numpy as np

MP = ("mp2.5", "mp3", "mp4(dq)", "mp4(sdq)", "mp4")
PAIR = ("lccd", "lccsd", "cepa(0)", "cepa(1)", "cepa(3)", "acpf", "aqcc", "cisd+q", "ccd")
METHODS = MP + PAIR


class _Residual:
    """Spin-orbital CCSD residual pieces on a semicanonical SpinorHamiltonian."""

    def __init__(self, Hs, eps):
        from catrina.engine import correlated as CR
        self.Hs, self.eps = Hs, np.asarray(eps, float)
        self.nmo, self.nocc = Hs.n, Hs.nelec
        CC, _, _ = CR._classes()
        self.e_ref = Hs.reference_energy()
        self.eris = CR._phys_eris(Hs.eri, self.eps, self.nocc, self.e_ref)
        self.eris.fock = Hs.fock()
        self.cc = CC(CR._fake_ghf(self.nmo, self.nocc, self.eps, self.e_ref))
        self.cc._ehf = self.e_ref
        no = self.nocc
        self.eia = self.eps[:no, None] - self.eps[None, no:]
        self.eijab = self.eia[:, None, :, None] + self.eia[None, :, None, :]
        self.oovv = np.asarray(self.eris.oovv)
        self.fov = np.asarray(self.eris.fock)[:no, no:]
        self.z1 = np.zeros((no, self.nmo - no), complex)
        self.z2 = np.zeros((no, no, self.nmo - no, self.nmo - no), complex)
        self.n_eval = 0

    def full(self, t1, t2):
        """Projected residual (zero at the CCSD solution), including the diagonal Fock terms."""
        self.n_eval += 1
        n1, n2 = self.cc.update_amps(t1, t2, self.eris)
        return (n1 - t1) * self.eia, (n2 - t2) * self.eijab

    def constant(self):
        return self.full(self.z1, self.z2)

    def linear(self, t1, t2, r0=None):
        """L[t] + (diagonal Fock) t, i.e. the linear part of the residual (central differences, exact)."""
        r0 = r0 or self.constant()
        if not np.any(t1):                                   # T1 = 0: the residual is quadratic in T2
            p, m = self.full(t1, t2), self.full(t1, -t2)
            return tuple((p[k] - m[k]) / 2 for k in (0, 1)), tuple((p[k] + m[k]) / 2 - r0[k] for k in (0, 1))
        g = {s: self.full(s * t1, s * t2) for s in (1, -1, 2, -2)}
        return tuple((8 * (g[1][k] - g[-1][k]) - (g[2][k] - g[-2][k])) / 12 for k in (0, 1)), None

    def energy(self, t1, t2):
        return complex(np.einsum("ia,ia", self.fov, t1) + 0.25 * np.einsum("ijab,ijab", self.oovv, t2))

    def pair_energies(self, t2):
        """e_ij = 1/2 sum_ab <ij||ab> t_ij^ab (spin-orbital pairs; E_c(doubles) = 1/2 sum_ij e_ij)."""
        return 0.5 * np.einsum("ijab,ijab->ij", self.oovv, t2)


def _prepare(H, nfrozen):
    from catrina.engine import correlated as CR
    Ha = H.fold_core(nfrozen) if nfrozen else H
    R, eps, fov = CR.semicanonical(Ha)
    return Ha.rotated(R), eps, fov


def diagnostics(t1, t2, nelec_corr):
    """T1 (Lee & Taylor), D1 (Janssen & Nielsen; largest singular value of T1), largest |t1|, |t2|.
    Spin-orbital amplitudes: T1 = ||t1|| / sqrt(N_corr) reproduces the closed-shell definition."""
    t1 = np.asarray(t1)
    out = {"T1_diagnostic": float(np.linalg.norm(t1) / np.sqrt(max(nelec_corr, 1)))}
    if t1.size:
        out["D1_diagnostic"] = float(np.linalg.svd(t1, compute_uv=False)[0])
        out["largest_t1"] = float(np.max(np.abs(t1)))
    if t2 is not None and np.size(t2):
        t2 = np.asarray(t2)
        out["largest_t2"] = float(np.max(np.abs(t2)))
        To = np.einsum("ikab,jkab->ij", t2, t2.conj(), optimize=True)
        Tv = np.einsum("ijac,ijbc->ab", t2.conj(), t2, optimize=True)
        out["D2_diagnostic"] = float(np.sqrt(max(np.linalg.eigvalsh(To)[-1], np.linalg.eigvalsh(Tv)[-1])))
    return out


def mp_series(H, nfrozen=0, order="mp4", log=print):
    """MP2, MP3 and the MP4 components of the reference determinant of H."""
    from catrina.engine.ccsd import antisym, triples_correction
    Hs, eps, fov = _prepare(H, nfrozen)
    r = _Residual(Hs, eps)
    r0 = r.constant()
    t1st = r0[1] / r.eijab                                    # first-order doubles (canonical reference)
    e2 = r.energy(r.z1, t1st).real
    (l1, l2), (_q1, q2) = r.linear(r.z1, t1st, r0)
    l2x = l2 + r.eijab * t1st                                 # remove the diagonal Fock term: L2[t(1)]
    l1x = l1                                                  # T1 = 0: no diagonal term in the singles
    e3 = float(0.25 * np.einsum("ijab,ijab", t1st.conj(), l2x).real)
    out = {"e_reference": r.e_ref, "E2": e2, "E3": e3, "fock_occupied_virtual_max": fov}
    log(f"    MP2 = {e2:.12f}  E(3) = {e3:.12f}")
    if order.startswith("mp4"):
        e4d = float(0.25 * np.sum(np.abs(l2x) ** 2 / r.eijab))
        e4s = float(np.sum(np.abs(l1x) ** 2 / r.eia))
        e4q = float(0.25 * np.einsum("ijab,ijab", t1st.conj(), q2).real)
        out.update(E4_D=e4d, E4_S=e4s, E4_Q=e4q)
        if order == "mp4":
            V = antisym(Hs.eri)
            f = np.diag(np.asarray(eps, float)).astype(complex)
            out["E4_T"] = float(np.real(triples_correction(r.z1, t1st, f, V, r.nocc)))
        log("    MP4 components: " + "  ".join(f"{k} = {out[k]:.12f}" for k in ("E4_S", "E4_D", "E4_T", "E4_Q")
                                                if k in out))
    out["residual_evaluations"] = r.n_eval
    from catrina.correlation_diagnostics import amplitude_density_occupations
    out["_spin_occupations"] = np.concatenate([np.ones(nfrozen), amplitude_density_occupations(r.z1, t1st)])
    out.update(diagnostics(r.z1, t1st, r.nocc))
    return out


def mp_energy(method, H, nfrozen=0, log=print):
    p = mp_series(H, nfrozen, "mp4" if method == "mp4" else ("mp4dq" if method.startswith("mp4") else "mp3"), log)
    if method == "mp2.5":
        ec = p["E2"] + 0.5 * p["E3"]
    elif method == "mp3":
        ec = p["E2"] + p["E3"]
    elif method == "mp4(dq)":
        ec = p["E2"] + p["E3"] + p["E4_D"] + p["E4_Q"]
    elif method == "mp4(sdq)":
        ec = p["E2"] + p["E3"] + p["E4_S"] + p["E4_D"] + p["E4_Q"]
    else:
        ec = p["E2"] + p["E3"] + p["E4_S"] + p["E4_D"] + p["E4_T"] + p["E4_Q"]
    p["e_corr"] = float(ec)
    return p


def coupled_pair(method, H, nfrozen=0, *, conv_tol=1e-9, max_cycle=200, log=print):
    """CISD(+Q), CEPA(0)/LCCSD, LCCD, CEPA(1), CEPA(3), ACPF, AQCC and CCD for the reference determinant of H."""
    from pyscf import lib
    method = {"cepa(0)": "lccsd"}.get(method, method)
    Hs, eps, fov = _prepare(H, nfrozen)
    r = _Residual(Hs, eps)
    r0 = r.constant()
    no, N = r.nocc, r.nocc
    doubles_only = method in ("lccd", "ccd")
    t1 = r.z1.copy()
    t2 = r0[1] / r.eijab
    adiis = lib.diis.DIIS()
    adiis.space = 8
    if method == "acpf":
        g = 2.0 / N
    elif method == "aqcc":
        g = 1.0 - (N - 3.0) * (N - 2.0) / (N * (N - 1.0))
    else:
        g = 1.0
    e_old = r.energy(t1, t2).real
    conv = False
    for it in range(1, max_cycle + 1):
        if method == "ccd":
            R1, R2 = r.z1, r.full(r.z1, t2)[1]
        else:
            (L1, L2), _ = r.linear(r.z1 if doubles_only else t1, t2, r0)
            R1, R2 = (r.z1 if doubles_only else r0[0] + L1), r0[1] + L2   # constant + linear (incl. D t)
            ec = r.energy(t1, t2).real
            if method in ("cisd+q", "acpf", "aqcc"):
                R1 = R1 - g * ec * t1
                R2 = R2 - g * ec * t2
            elif method in ("cepa(1)", "cepa(3)"):
                e = r.pair_energies(t2).real
                s = e.sum(axis=1)                                   # sum_k e_ik
                if method == "cepa(1)":
                    d2 = 0.5 * (s[:, None] + s[None, :])
                    d1 = s
                else:
                    d2 = s[:, None] + s[None, :] - e
                    d1 = s                                          # singles: sum_k e_ik (exact for 2 electrons)
                R2 = R2 - d2[:, :, None, None] * t2
                R1 = R1 - d1[:, None] * t1
        t1n = t1 if doubles_only else t1 + R1 / r.eia
        t2n = t2 + R2 / r.eijab
        vec = adiis.update(np.concatenate([t1n.ravel(), t2n.ravel()]))
        t1, t2 = vec[:t1.size].reshape(t1.shape), vec[t1.size:].reshape(t2.shape)
        e = r.energy(t1, t2).real
        nrm = float(np.sqrt(np.linalg.norm(R1) ** 2 + np.linalg.norm(R2) ** 2))
        log(f"    {method.upper()} iteration {it:3d}  E_corr = {e:.12f}  dE = {e - e_old:+.2e}  |R| = {nrm:.2e}")
        if abs(e - e_old) < conv_tol and nrm < 1e-6:
            conv = True
            break
        e_old = e
    if not conv:
        raise SystemExit(f"{method.upper()} did not converge in {max_cycle} iterations")
    out = {"e_reference": r.e_ref, "e_corr": float(e), "iterations": it, "fock_occupied_virtual_max": fov}
    if method == "cisd+q":
        c0sq = 1.0 / (1.0 + np.linalg.norm(t1) ** 2 + 0.25 * np.linalg.norm(t2) ** 2)
        out.update(e_cisd_corr=float(e), c0_squared=float(c0sq), davidson_q=float((1 - c0sq) * e),
                   renormalized_davidson_q=float((1 - c0sq) / c0sq * e))
        out["e_corr"] = float(e + (1 - c0sq) * e)
        log(f"    CISD c0^2 = {c0sq:.6f}  +Q (Davidson) = {(1 - c0sq) * e:.10f} Eh")
    if method in ("acpf", "aqcc"):
        out["shift_factor_g"] = g
    out.update(diagnostics(t1, t2, N))
    from catrina.correlation_diagnostics import amplitude_density_occupations
    out["_spin_occupations"] = np.concatenate([np.ones(nfrozen), amplitude_density_occupations(t1, t2)])
    return out


def run(method, H, nfrozen=0, log=print):
    if method in MP:
        return mp_energy(method, H, nfrozen, log)
    return coupled_pair(method, H, nfrozen, log=log)
