"""Spin-orbit part of the zero-field splitting of any spin S >= 1 from the magnetic anisotropy of the
two-component mean-field energy (X2C-1e, with the amfX2C/eamfX2C two-electron spin-orbit correction).

A Kramers-unrestricted X2C state whose magnetization is held along the unit vector n (catrina.nmr_x2c.
OpenShellX2C with the pin 1/2 Lambda sum_(e perp n) <sigma.e>^2, extrapolated to Lambda -> infinity) is the
spin-coherent state |S, M = S>_n of the spin Hamiltonian H = S.D.S, whose expectation value is
    E(n) = E_0 + S (S - 1/2) n.D.n                      (<S_a S_b> = S/2 delta_ab + S (S - 1/2) n_a n_b)
(the quasi-classical relation used for magnetic anisotropy energies by van Wuellen, J. Phys. Chem. A 113,
11535 (2009), and Schmitt, Jost and van Wuellen, J. Chem. Phys. 134, 194113 (2011)). The traceless D is fitted
to E(n) over nine directions (the axes and the six face diagonals) by least squares. Relativity enters to all
orders in the one-electron part (no perturbation theory in the spin-orbit coupling), so the route holds for
heavy elements where second-order SOC perturbation theory fails; the fit residual is reported (zero for a pure
quadratic anisotropy, nonzero when higher-order terms of the spin Hamiltonian matter, S >= 2).
The spin-spin part is not in X2C (it needs the Breit interaction); catrina-methods zfs adds the
nonrelativistic UHF spin-spin term.
"""
from __future__ import annotations

import numpy as np

CM = 219474.6313705


def directions():
    r = [np.eye(3)[k] for k in range(3)]
    for a, b in ((0, 1), (0, 2), (1, 2)):
        for sg in (1, -1):
            v = np.zeros(3)
            v[a], v[b] = 1, sg
            r.append(v / np.sqrt(2))
    return r


def D_E(T):
    """Axial D and rhombic E (same units as T) of a traceless symmetric tensor, |E| <= |D|/3."""
    w, V = np.linalg.eigh(T - np.trace(T) / 3 * np.eye(3))
    k = int(np.argmax(np.abs(w)))
    D = 1.5 * w[k]
    rest = [w[i] for i in range(3) if i != k]
    return float(D), float(abs(rest[0] - rest[1]) / 2), V[:, k]


def spin_orbit_zfs(mol, amf="eamf", pin=100.0, log=None):
    from catrina.nmr_x2c import OpenShellX2C
    log = log or (lambda s: None)
    S = mol.spin / 2
    if mol.spin < 2:
        raise ValueError("zero-field splitting: S >= 1")
    W = OpenShellX2C(mol, 0, amf=amf, log=log)
    W.conv = 1e-12
    rows, E = [], []
    for n in directions():
        e1, D1 = W.scf(dm0=W.guess(n), pin=(n, pin))
        e2, D2 = W.scf(dm0=D1, pin=(n, 2 * pin))
        e = 2 * e2 - e1
        m = W.magnetization(D2)
        log(f"  magnetization along ({n[0]:+.3f}, {n[1]:+.3f}, {n[2]:+.3f}): E = {e:.12f}  <sigma> = "
            + " ".join(f"{x:+.5f}" for x in m))
        x, y, z = n
        rows.append([1.0, x * x - z * z, y * y - z * z, 2 * x * y, 2 * x * z, 2 * y * z])
        E.append(e)
    A, E = np.array(rows), np.array(E)
    c, *_ = np.linalg.lstsq(A, E, rcond=None)
    res = E - A @ c
    a, b, d, e, f = c[1:] / (S * (S - 0.5))
    T = np.array([[a, d, e], [d, b, f], [e, f, -a - b]])
    Dv, Ev, axis = D_E(T)
    log(f"  spin-orbit ZFS: D = {Dv * CM:.4f} cm-1, E = {Ev * CM:.4f} cm-1 (fit residual "
        f"{np.abs(res).max() * CM:.2e} cm-1)")
    return {"tensor_cm1": (T * CM).tolist(), "D_cm1": Dv * CM, "E_cm1": Ev * CM, "axis": axis.tolist(),
            "energies": E.tolist(), "fit_residual_cm1": float(np.abs(res).max() * CM), "S": S, "amf": amf}


def spin_matrices(S):
    m = np.arange(S, -S - 1, -1)
    n = len(m)
    Sz = np.diag(m).astype(complex)
    Sp = np.zeros((n, n), complex)
    for i in range(1, n):
        Sp[i - 1, i] = np.sqrt(S * (S + 1) - m[i] * (m[i] + 1))
    return [(Sp + Sp.T.conj()) / 2, (Sp - Sp.T.conj()) / 2j, Sz]


def _fit_D(S, E, T):
    """Traceless D of H = S.D.S from the 2S+1 levels E_k and their <(S_a S_b + S_b S_a)/2>_k: the projection
    sum_k (E_k - <E>) T^k_cd = Tr(H Q_cd) is linear in D (exact for pure spin states)."""
    Sm = spin_matrices(S)
    Q = [[0.5 * (Sm[a] @ Sm[b] + Sm[b] @ Sm[a]) for b in range(3)] for a in range(3)]
    basis = []
    for (a, b) in ((0, 0), (1, 1), (0, 1), (0, 2), (1, 2)):
        B = np.zeros((3, 3))
        if a == b:
            B[a, a], B[2, 2] = 1, -1
        else:
            B[a, b] = B[b, a] = 1
        basis.append(B)
    rows, y = [], []
    Ec = np.asarray(E) - np.mean(E)
    for c in range(3):
        for d in range(c, 3):
            rows.append([float(np.real(np.trace(sum(B[a, b] * Sm[a] @ Sm[b] for a in range(3) for b in range(3))
                                                 @ Q[c][d]))) for B in basis])
            y.append(float(np.sum(Ec * np.array([t[c, d] for t in T]))))
    x, *_ = np.linalg.lstsq(np.array(rows), np.array(y), rcond=None)
    return sum(xi * B for xi, B in zip(x, basis))


def so_casci_zfs(mol, amf="eamf", cas_extra=(3, 1), log=None):
    """Zero-field splitting from a spinor CASCI with the X2C Hamiltonian (X2C-1e spin-orbit, plus the
    amfX2C/eamfX2C two-electron spin-orbit and picture-change correction): spin-free (sfX2C-1e) ROHF orbitals,
    active space = the open shells plus cas_extra = (closed, virtual) spatial orbitals on either side, as
    spinors; the core enters as a frozen mean field. The lowest 2S+1 roots are the spin sublevels (the
    Omega = 0+ and 1 components of a 3Sigma- state mix with 1Sigma+ through the spin-orbit coupling, which a
    single determinant cannot describe: the mean-field anisotropy (spin_orbit_zfs) gives about half of D for
    O2, S2, Se2). D, E from the levels and their <S_a S_b> (_fit_D)."""
    from pyscf import scf
    from pyscf.x2c import x2c
    from catrina.engine.gasci import GASCI
    from catrina.nmr_london_fd import _transform
    from catrina.nmr_x2c import OpenShellX2C
    log = log or (lambda s: None)
    S = mol.spin / 2
    if mol.spin < 2:
        raise ValueError("zero-field splitting: S >= 1")
    rf = scf.ROHF(mol).sfx2c1e()
    rf.verbose, rf.conv_tol = 0, 1e-11
    rf.kernel()
    nd = (mol.nelectron - mol.spin) // 2
    nc_act, nv_act = cas_extra
    lo, hi = max(0, nd - nc_act), min(rf.mo_coeff.shape[1], nd + mol.spin + nv_act)
    nao = mol.nao_nr()
    ca, cb = mol.sph2spinor_coeff()
    T = np.vstack([ca, cb])

    def spinors(Cs):
        n = Cs.shape[1]
        G = np.zeros((2 * nao, 2 * n))
        G[:nao, 0::2], G[nao:, 1::2] = Cs, Cs
        return T.conj().T @ G
    Ccore = spinors(rf.mo_coeff[:, :lo])
    Cact = spinors(rf.mo_coeff[:, lo:hi])
    W = OpenShellX2C(mol, 0, amf=amf, log=log)
    h, _ = W.hamiltonian(np.zeros(3), np.zeros(3))
    Dc = Ccore @ Ccore.conj().T
    mf = x2c.UHF(mol)
    vj, vk = mf.get_jk(mol, Dc, hermi=1)
    G = vj - vk
    ecore = float(np.real(np.einsum("ij,ji->", Dc, h + 0.5 * G))) + float(mol.energy_nuc())
    if W.dF is not None:
        # amfX2C: Delta F (the mean field of all electrons) is a one-electron operator for the active electrons,
        # as in X2CAMF correlated methods; the constant core term does not change the splitting
        ecore -= float(0.5 * np.real(np.einsum("ij,ji->", W.dF, Dc)))
    hact = Cact.conj().T @ (h + G) @ Cact
    eri = _transform(mol, "int2e_spinor", None, Cact, Cact, Cact, Cact, mol.ao_loc_2c())
    na = 2 * (hi - lo)
    ne = mol.nelectron - 2 * lo
    ci = GASCI(hact, eri, ne, [(na, ne, ne)], ecore=ecore, log=log)
    nroots = int(round(2 * S + 1))
    e, X = ci.kernel(nroots=nroots + 2)
    sig = [Cact.conj().T @ s @ Cact for s in W.sigma]
    Tk = []
    for k in range(nroots):
        g1, g2 = ci.make_rdm12(k)
        t = np.zeros((3, 3))
        for a in range(3):
            for b in range(3):
                v = np.einsum("pq,rs,pqrs->", sig[a], sig[b], g2) + np.einsum("pq,qs,sp->", sig[a], sig[b], g1)
                t[a, b] = 0.25 * float(np.real(v))
        Tk.append(0.5 * (t + t.T))
    Dt = _fit_D(S, e[:nroots], Tk)
    Dv, Ev, axis = D_E(Dt)
    gap = float(e[nroots] - e[nroots - 1]) * CM
    log(f"  SO-CASCI({ne}e, {na} spinors): levels (cm-1) " + " ".join(f"{(x - e[0]) * CM:.3f}" for x in e[:nroots])
        + f"; next state {gap:.0f} cm-1 higher; D = {Dv * CM:.4f}, E = {Ev * CM:.4f} cm-1")
    return {"D_cm1": Dv * CM, "E_cm1": Ev * CM, "tensor_cm1": (Dt * CM).tolist(), "axis": axis.tolist(),
            "levels_cm1": [float((x - e[0]) * CM) for x in e[:nroots]], "S_expect": [np.trace(t) for t in Tk],
            "gap_to_next_cm1": gap, "active": {"electrons": ne, "spinors": na}, "amf": amf}


def spin_spin_tensor(mol):
    """Breit-Pauli spin-spin D tensor (cm-1) from the ROHF (scalar X2C) spin density (PySCF direct_spin_spin):
    the UHF density is spin-contaminated (O2/cc-pVDZ: UHF 2.51, ROHF 1.51 cm-1; MCSCF 1.455)."""
    from pyscf import scf
    from pyscf.prop.zfs import uhf as Z
    u = scf.UHF(mol)
    u.verbose = 0
    ro = scf.ROHF(mol).sfx2c1e()
    ro.verbose, ro.conv_tol = 0, 1e-11
    ro.kernel()
    z = Z.ZFS(u)
    z.verbose = 0
    return np.asarray(Z.direct_spin_spin(z, mol, ro.make_rdm1())) * CM
