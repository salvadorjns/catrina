"""Breit-Pauli spin-orbit coupling in the spin-orbit mean-field approximation (SOMF), fine-structure
splittings, singlet-triplet couplings of TDA states and phosphorescence rates.

Operator (Hess, Marian, Wahlgren & Gropen, Chem. Phys. Lett. 251, 365 (1996); Neese, J. Chem. Phys. 122, 034107
(2005)): H_SO = sum_i h^SOMF(i) . s_i with the imaginary, antisymmetric one-electron matrices

    h^SOMF_k = (i alpha^2 / 2) [ h1_k + sum_ls D_ls ( (mn|ls)_k - 3/2 (ml|sn)_k - 3/2 (sl|mn)... ) ]

built from PySCF's Breit-Pauli integrals int1e_pnucxp (one-electron, all nuclei) and int2e_p1vxp1 (spin-own- and
spin-other-orbit, two-electron), contracted with the spin-averaged density D. The checks: the hydrogen 2p
splitting alpha^2/32 Eh (exact, one electron), PyBlock2's independent SOMF assembly from the same integrals, and
the measured fine structure of light p^1 and p^5 atoms.

Singlet-triplet coupling of a closed-shell reference with TDA amplitudes X (sum X^2 = 1):
<T_1^k| H_SO |S_0> = i V_k with V_k = -sum_ia X_ia h_k,ia / sqrt(2), |SOC|^2 = sum_k |V_k|^2, and
<S_n|H_SO|T_m^k> = i (X^s X^t h_vv - X^s X^t h_oo)_k / 2 (Cartesian triplet components).
Phosphorescence (first-order perturbation theory, TDA states; Vahtras, Agren, Jorgensen, Jensen, Helgaker &
Olsen, J. Chem. Phys. 97, 9178 (1992) for the method):
M^k(T_1) = sum_n <S0|mu|S_n><S_n|H^k|T_1>/(E_T1 - E_Sn) + sum_m <S0|H^k|T_m><T_m|mu|T_1>/(E_S0 - E_Tm), and
A = (4/3) w^3 |M|^2 / c^3 averaged over the three sublevels. Independent check: phosphorescence_socis, exact
diagonalization of CIS + SOMF in spin-orbital determinants (QDPT over the full singles space, cf. de Souza,
Farias, Neese & Izsak, J. Chem. Theory Comput. 15, 1896 (2019) for the TD-DFT analogue)."""
from __future__ import annotations

import numpy as np

ALPHA = 1 / 137.035999084
C_AU = 137.035999084
AU_TIME_S = 2.4188843265857e-17
HARTREE_CM = 219474.6313632


def somf_matrices(mol, dm, amfi=False):
    """Real antisymmetric (3, nao, nao) matrices H_k; the operator is i * H_k * s_k summed over k."""
    h1 = mol.intor_asymmetric("int1e_pnucxp", 3)
    if amfi:
        vj = np.zeros_like(h1)
        vk = np.zeros_like(h1)
        import copy
        atom = copy.copy(mol)
        for ia, (b0, b1, p0, p1) in enumerate(mol.aoslice_by_atom()):
            atom._bas = mol._bas[b0:b1]
            j1, k1 = _somf_2e(atom, dm[p0:p1, p0:p1])
            vj[:, p0:p1, p0:p1], vk[:, p0:p1, p0:p1] = j1, k1
    else:
        vj, vk = _somf_2e(mol, dm)
    return ALPHA ** 2 / 2 * (h1 + vj - 1.5 * vk)


def _somf_2e(mol, dm):
    n = mol.nao_nr()
    g = mol.intor("int2e_p1vxp1", 3).reshape(3, n, n, n, n)
    vj = np.einsum("yijkl,lk->yij", g, dm, optimize=True)
    vk = np.einsum("yijkl,jk->yil", g, dm, optimize=True) + np.einsum("yijkl,li->ykj", g, dm, optimize=True)
    return vj, vk


# ------------------------------------------------------------------------------------------- fine structure
def spherical_atom(symbol, basis, charge=0):
    """Spherically averaged, fractionally occupied ROHF atom (PySCF atom_hf): orbitals and spin-averaged DM."""
    from pyscf import gto
    from pyscf.scf import atom_hf
    mol = gto.M(atom=[[symbol, (0, 0, 0)]], basis=basis, charge=charge, spin=None, verbose=0)
    mol.spin = mol.nelectron % 2
    mol.build(False, False)
    hf = atom_hf.AtomSphAverageRHF(mol)
    hf.verbose = 0
    hf.conv_tol = 1e-11
    hf.kernel()
    return mol, hf


def p_shell_zeta(mol, mf, which="open"):
    """Spin-orbit constant zeta (Eh) of an atom's p shell: H_SO = zeta l.s on the shell, from <p_x|H_z|p_y>.
    ``which``: 'open' (the partly occupied p shell) or an orbital-energy rank among p shells."""
    labels = mol.ao_labels(fmt=False)
    C, occ, e = mf.mo_coeff, mf.mo_occ, mf.mo_energy
    px = np.array([l[2].endswith("p") and l[3] == "x" for l in labels])
    py = np.array([l[2].endswith("p") and l[3] == "y" for l in labels])
    pz = np.array([l[2].endswith("p") and l[3] == "z" for l in labels])
    # p_x-like MOs: weight on p_x functions
    wx = np.array([np.sum(C[px, i] ** 2) for i in range(C.shape[1])])
    wy = np.array([np.sum(C[py, i] ** 2) for i in range(C.shape[1])])
    ix = [i for i in range(C.shape[1]) if wx[i] > 0.9 * np.sum(C[:, i] ** 2)]
    iy = [i for i in range(C.shape[1]) if wy[i] > 0.9 * np.sum(C[:, i] ** 2)]
    if which == "open":
        cand = [i for i in ix if 0.01 < occ[i] < 1.99]
        if not cand:
            raise ValueError("no partly occupied p shell")
        i = cand[0]
    else:
        i = ix[int(which)]
    j = min(iy, key=lambda k: abs(e[k] - e[i]))
    dm = mf.make_rdm1()
    H = somf_matrices(mol, dm)
    # <p_x| l_z |p_y> = -i for real p functions (l_z p_y = -i p_x ... with hbar = 1): |<px|H_z|py>| = zeta
    return float(abs(C[:, i] @ H[2] @ C[:, j]))


def _cyclic_permutation(mol, a, b):
    """AO index map for a Cartesian basis that rotates axis a onto axis b by a cyclic relabelling of x, y, z:
    the rotated orbital has coefficients c[idx]."""
    order = "xyz"
    shift = (order.index(b) - order.index(a)) % 3
    rot = {ch: order[(order.index(ch) + shift) % 3] for ch in order}
    labels = mol.ao_labels(fmt=False)
    where = {(l[0], l[2], l[3]): k for k, l in enumerate(labels)}
    idx = np.empty(len(labels), int)
    for k, l in enumerate(labels):
        src = "".join(sorted("".join({v: u for u, v in rot.items()}[ch] for ch in l[3]))) if l[3] else ""
        idx[k] = where[(l[0], l[2], src)]
    return idx


def _p_open_occupation(symbol):
    """D2h (alpha, beta) occupations of a main-group p^1 or p^5 atom with the open p orbital along z (no d/f shells
    in the occupied set: B, Al, F, Cl)."""
    table = {"B": (2, 0, 1), "Al": (3, 1, 1), "F": (2, 0, 5), "Cl": (3, 1, 5)}       # s shells, closed p shells, open
    if symbol not in table:
        raise ValueError("fine_structure_p: B, Al, F or Cl")
    ns, npc, nopen = table[symbol]
    if nopen == 1:
        z, xy = (npc + 1, npc), (npc, npc)
    else:
        z, xy = (npc + 1, npc), (npc + 1, npc + 1)
    return {"Ag": (ns, ns), "B1u": z, "B2u": xy, "B3u": xy}


def fine_structure_p(symbol, basis="unc-cc-pvtz"):
    """2P(3/2) - 2P(1/2) splitting (cm^-1) of a p^1 or p^5 atom: 3/2 zeta with zeta = |<p_x|H_z|p_y>|, from the
    singly occupied ROHF p orbital rotated onto x and y (Cartesian basis, exact rotation by relabelling) and the
    SOMF density averaged over the three orientations (spherical)."""
    from pyscf import gto, scf
    mol = gto.M(atom=[[symbol, (0, 0, 0)]], basis=basis, spin=1, cart=True, symmetry="D2h", verbose=0)
    mf = scf.ROHF(mol)
    mf.conv_tol = 1e-11
    mf.irrep_nelec = _p_open_occupation(symbol)
    mf.kernel()
    labels = mol.ao_labels(fmt=False)
    k = int(np.where(np.abs(mf.mo_occ - 1) < 1e-6)[0][0])
    c = mf.mo_coeff[:, k]
    w = {ax: float(np.sum(c[[i for i, l in enumerate(labels) if l[3] == ax]] ** 2)) for ax in "xyz"}
    a = max(w, key=w.get)
    cx, cy = c[_cyclic_permutation(mol, "x", a)], c[_cyclic_permutation(mol, "y", a)]
    dm = mf.make_rdm1()
    D = dm[0] + dm[1]
    Dsph = sum(D[np.ix_(_cyclic_permutation(mol, ax, a), _cyclic_permutation(mol, ax, a))] for ax in "xyz") / 3
    S = mol.intor("int1e_ovlp")
    if abs(cx @ S @ cx - 1) > 1e-8 or abs(cx @ S @ cy) > 1e-8:
        raise RuntimeError("rotated p orbitals are not orthonormal")
    H = somf_matrices(mol, Dsph)
    return 1.5 * float(abs(cx @ H[2] @ cy)) * HARTREE_CM


# -------------------------------------------------------------------------------- singlet-triplet coupling
def tda_states(mf, nstates=10):
    from pyscf import tdscf
    out = {}
    for name, singlet in (("singlet", True), ("triplet", False)):
        td = tdscf.TDA(mf)
        td.nstates, td.singlet, td.conv_tol, td.verbose = nstates, singlet, 1e-10, 0
        td.kernel()
        X = [np.asarray(x[0]) * (np.sqrt(2) if singlet else np.sqrt(2)) for x in td.xy]   # normalized: sum X^2 = 1
        out[name] = (np.asarray(td.e), X)
    return out


def soc_s0_tn(mf, X, H=None):
    """Components V_k with <T^k|H_SO|S0> = i V_k (Eh) of one TDA triplet, for the Cartesian triplet components
    T^x = (T_-1 - T_+1)/sqrt2, T^y = i(T_-1 + T_+1)/sqrt2, T^z = T_0 built from a_{a,s}^+ a_{i,s'} on the
    RHF determinant (T_+1 = -sum X Phi_{i beta}^{a alpha}); checked element by element against these explicit
    determinant vectors (tests/unit/test_soc.py)."""
    mol = mf.mol
    if H is None:
        H = somf_matrices(mol, mf.make_rdm1())
    nocc = mol.nelectron // 2
    C = mf.mo_coeff
    Hmo = np.einsum("kpq,pi,qa->kia", H, C[:, :nocc], C[:, nocc:])
    return -np.einsum("ia,kia->k", X, Hmo) / np.sqrt(2)


def _dip_mo(mf):
    mol = mf.mol
    with mol.with_common_orig((0, 0, 0)):
        r = mol.intor("int1e_r")
    C = mf.mo_coeff
    return np.einsum("kpq,pi,qj->kij", r, C, C)


def soc_sn_tm(mf, Xs, Xt, H):
    """V_k with <S_n|H_SO|T_m^k> = i V_k (CIS/TDA, the Cartesian triplet components of soc_s0_tn):
    V_k = (sum_ab X^s_ia X^t_ib h_ab - sum_ij X^s_ia X^t_ja h_ij) / 2, checked against explicit determinants.
    (Versions before 2026-12-29 divided by sqrt2 and had the opposite sign in soc_s0_tn; the two paths of the
    phosphorescence sum then interfered wrongly - found by the SO-CIS check below.)"""
    nocc = mf.mol.nelectron // 2
    C = mf.mo_coeff
    Hm = np.einsum("kpq,pi,qj->kij", H, C, C)
    hoo, hvv = Hm[:, :nocc, :nocc], Hm[:, nocc:, nocc:]
    return (np.einsum("ia,ib,kab->k", Xs, Xt, hvv) - np.einsum("ia,ja,kji->k", Xs, Xt, hoo)) / 2


def phosphorescence(mf, nstates=20, H=None, states=None):
    """Radiative rate of T_1 -> S_0 (s^-1, mean over the three sublevels) and the S0-T1 SOC (cm^-1).
    states: precomputed tda_states (the emitting triplet first)."""
    st = states or tda_states(mf, nstates)
    es, Xs = st["singlet"]
    et, Xt = st["triplet"]
    if H is None:
        H = somf_matrices(mf.mol, mf.make_rdm1())
    d = _dip_mo(mf)
    nocc = mf.mol.nelectron // 2
    dov = d[:, :nocc, nocc:]
    mu_s = [np.sqrt(2) * np.einsum("ia,xia->x", X, dov) for X in Xs]          # <S0|mu|S_n>
    soc0 = [soc_s0_tn(mf, X, H) for X in Xt]                                   # <T_m^k|H|S0>
    doo, dvv = d[:, :nocc, :nocc], d[:, nocc:, nocc:]

    def mu_tt(Xa, Xb):                                                          # <T_a|mu|T_b> (same sublevel)
        return np.einsum("ia,ib,xab->x", Xa, Xb, dvv) - np.einsum("ia,ja,xji->x", Xa, Xb, doo)
    w = et[0]
    M = np.zeros((3, 3), complex)                                               # (sublevel k, dipole x)
    for n in range(len(es)):
        v = soc_sn_tm(mf, Xs[n], Xt[0], H)                                       # <S_n|H_k|T_1>
        M += np.outer(1j * v, mu_s[n]) / (et[0] - es[n])
    for m in range(len(et)):
        v0 = soc0[m]                                                             # <T_m^k|H|S0>
        M += np.outer(np.conj(1j * v0), mu_tt(Xt[m], Xt[0])) / (0.0 - et[m])
    rates = [4.0 / 3.0 * w ** 3 * float(np.sum(np.abs(M[k]) ** 2)) / C_AU ** 3 / AU_TIME_S for k in range(3)]
    return {"e_t1_ev": float(w * 27.211386245988), "e_s1_ev": float(es[0] * 27.211386245988),
            "soc_s0_t1_cm": float(np.linalg.norm(soc0[0]) * HARTREE_CM), "rates_sublevels_s": rates,
            "rate_mean_s": float(np.mean(rates)), "lifetime_s": 1.0 / float(np.mean(rates)) if np.mean(rates) else None}


# ----------------------------------------------------------------- independent check: spin-orbital CIS + SOC
def phosphorescence_socis(mf, H=None, n_sublevels=3):
    """Spin-orbit CIS (QDPT over the complete single-excitation space): the Hamiltonian of a closed-shell RHF
    reference in the basis {Phi_0, Phi_i^a} of spin-orbital determinants, with the SOMF operator
    sum_k i H_k s_k added by Slater's rules and diagonalized exactly. No spin adaptation and no phase
    convention for triplet components enter, so the result is an independent check of the perturbative
    sum-over-states formula of phosphorescence() with HF/TDA (= CIS) states. Returns the T_1 sublevel energies
    (relative to the perturbed ground state), radiative rates (s^-1) and the zero-field splitting (cm^-1).
    Cost: dense diagonalization of 1 + (2 n_occ)(2 n_vir) states, for small molecules and basis sets."""
    mol = mf.mol
    if H is None:
        H = somf_matrices(mol, mf.make_rdm1())
    C, e = mf.mo_coeff, mf.mo_energy
    n = C.shape[1]
    nocc = mol.nelectron // 2
    occ = [(p, s) for s in (0, 1) for p in range(nocc)]
    vir = [(p, s) for s in (0, 1) for p in range(nocc, n)]
    so = occ + vir
    no, nv = len(occ), len(vir)
    sig = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]]) / 2
    Hm = np.einsum("kpq,pi,qj->kij", H, C, C)
    V = np.zeros((2 * n, 2 * n), complex)
    for a, (p, s) in enumerate(so):
        for b, (q, t) in enumerate(so):
            V[a, b] = 1j * sum(Hm[k, p, q] * sig[k, s, t] for k in range(3))
    with mol.with_common_orig((0, 0, 0)):
        r = mol.intor("int1e_r")
    rm = np.einsum("kpq,pi,qj->kij", r, C, C)
    D = np.zeros((3, 2 * n, 2 * n))
    for a, (p, s) in enumerate(so):
        for b, (q, t) in enumerate(so):
            if s == t:
                D[:, a, b] = rm[:, p, q]
    from pyscf import ao2mo
    g = ao2mo.restore(1, ao2mo.full(mol, C), n)                          # (pq|rs) chemists'
    sp = np.array([p for p, _ in so])
    ss = np.array([s for _, s in so])

    def asym(i, a, j, b):                                                # <aj||ib> = (ai|jb) - (ab|ji)
        coul = g[sp[a], sp[i], sp[j], sp[b]] * (ss[a] == ss[i]) * (ss[j] == ss[b])
        exch = g[sp[a], sp[b], sp[j], sp[i]] * (ss[a] == ss[b]) * (ss[j] == ss[i])
        return coul - exch
    I = np.repeat(np.arange(no), nv)
    A = np.tile(np.arange(no, no + nv), no)
    N = 1 + len(I)
    Hfull = np.zeros((N, N), complex)
    Dfull = np.zeros((3, N, N), complex)
    eso = e[sp]
    tr_v = np.trace(V[:no, :no])
    tr_d = np.trace(D[:, :no, :no], axis1=1, axis2=2)
    Hfull[0, 0] = tr_v
    Hfull[0, 1:] = V[I, A]
    Hfull[1:, 0] = V[A, I]
    Dfull[:, 0, 0] = tr_d
    Dfull[:, 0, 1:] = D[:, I, A]
    Dfull[:, 1:, 0] = D[:, A, I]
    dI = (I[:, None] == I[None, :])
    dA = (A[:, None] == A[None, :])
    Hfull[1:, 1:] = (np.diag(eso[A] - eso[I]) + asym(I[:, None], A[:, None], I[None, :], A[None, :])
                     + V[A[:, None], A[None, :]] * dI - V[I[None, :], I[:, None]] * dA + tr_v * dI * dA)
    Dfull[:, 1:, 1:] = (D[:, A[:, None], A[None, :]] * dI - D[:, I[None, :], I[:, None]] * dA
                        + tr_d[:, None, None] * (dI * dA)[None])
    if np.max(np.abs(Hfull - Hfull.conj().T)) > 1e-10:
        raise RuntimeError("SO-CIS Hamiltonian is not Hermitian")
    w, U = np.linalg.eigh(Hfull)
    mu = np.einsum("p,kpq,qn->nk", U[:, 0].conj(), Dfull, U)
    ws = w[1:1 + n_sublevels] - w[0]
    rates = [4.0 / 3.0 * ws[k] ** 3 * float(np.sum(np.abs(mu[1 + k]) ** 2)) / C_AU ** 3 / AU_TIME_S
             for k in range(n_sublevels)]
    return {"e_t1_ev": float(np.mean(ws) * 27.211386245988), "rates_sublevels_s": rates,
            "rate_mean_s": float(np.mean(rates)), "zfs_cm": float((ws.max() - ws.min()) * HARTREE_CM),
            "ground_shift_cm": float((w[0] - 0.0) * HARTREE_CM)}
