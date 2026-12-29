"""Symmetry-adapted perturbation theory at the SAPT0 level of terms (closed-shell monomers, dimer-centred basis).

Monomer Hartree-Fock in the dimer basis (ghost atoms) gives occupied i, j and virtual r, s orbitals of A and B.
With P_A = C_i C_i^T, the electrostatic potentials w_A = V_A + 2 J(P_A), w_B likewise:

* E_elst(10) = 2 Tr(P_A w_B) + 2 Tr(P_B V_A) + E_nn(A,B)                    (Coulomb of the two monomers)
* E_exch(10) (S^inf) = <A V A P>/<A P A> - E_elst(10) with the intermolecular operator V only and the inverse
  overlap of all occupied monomer orbitals (Jeziorski, Bulski & Piela, Int. J. Quantum Chem. 10, 281 (1976);
  formulas of Psi4NumPy's SAPT0_no_S2.py). With HF monomers it differs from the Heitler-London energy minus the
  monomer energies, because HF determinants are not eigenfunctions of H_A and H_B;
  the S^2 single-exchange approximation is not computed);
* E_ind,resp(20): coupled-perturbed HF of each monomer in the other's w; checked against the second-order
  coefficient of finite-field SCF energies in that potential;
* E_ind,total = E_int(HF) - E_elst(10) - E_exch(10): induction plus exchange-induction plus delta-HF, the
  partition SAPT0 programs report as "induction";
* E_disp(20) = 4 sum (ir|js)^2 / (e_i + e_j - e_r - e_s); checked against -C6/R^6 with the uncoupled-HF C6
  from the Casimir-Polder integral at long range.

sapt0_full adds the single-exchange (S^2) terms E_exch(10)(S^2), E_exch-ind,resp(20) and E_exch-disp(20) and
delta HF, i.e. complete SAPT0 (ported from Psi4NumPy; checked against Psi4's water-dimer SAPT0/aug-cc-pVDZ
output term by term, within its density-fitting error)."""
from __future__ import annotations

import numpy as np

KCAL = 627.509474


def _monomer(dimer_atoms, own, basis, charge=0):
    from pyscf import gto, scf
    atoms = [(s if k in own else "ghost-" + s, x) for k, (s, x) in enumerate(dimer_atoms)]
    mol = gto.M(atom=atoms, basis=basis, charge=charge, verbose=0)
    mf = scf.RHF(mol)
    mf.conv_tol = 1e-12
    mf.conv_tol_grad = 1e-9
    mf.kernel()
    return mol, mf


def _vnuc(mol, atoms_idx):
    """Nuclear attraction matrix of the nuclei in atoms_idx only."""
    v = np.zeros((mol.nao_nr(),) * 2)
    for a in atoms_idx:
        with mol.with_rinv_origin(mol.atom_coord(a)):
            v -= mol.atom_charge(a) * mol.intor("int1e_rinv")
    return v


def _cphf(mf, w, tol=1e-9):
    """Static response of a closed-shell RHF to the one-electron perturbation w (AO). Returns E2 (the
    second-order energy, negative) and the response amplitudes x_ir."""
    from pyscf.scf import cphf
    C, e, occ = mf.mo_coeff, mf.mo_energy, mf.mo_occ
    o = occ > 0
    Co, Cv = C[:, o], C[:, ~o]
    wvo = Cv.T @ w @ Co

    def fvind(x):
        x = x.reshape(1, Cv.shape[1], Co.shape[1])
        dm = Cv @ x[0] @ Co.T
        dm = dm + dm.T
        vj, vk = mf.get_jk(mf.mol, dm, hermi=1)
        v = 2 * vj - vk
        return (Cv.T @ v @ Co).reshape(1, -1)
    x, _ = cphf.solve(fvind, e, occ, wvo[None], max_cycle=100, tol=tol)
    x = x[0]
    return float(2 * np.einsum("ai,ai", x, wvo)), x                     # x: (vir, occ)


def sapt0(dimer_atoms, monoA, monoB, basis="aug-cc-pvdz"):
    """dimer_atoms: list of (symbol, (x, y, z) Angstrom); monoA, monoB: atom indices. Energies in Eh."""
    from pyscf import gto, scf
    molA, A = _monomer(dimer_atoms, set(monoA), basis)
    molB, B = _monomer(dimer_atoms, set(monoB), basis)
    dim = gto.M(atom=dimer_atoms, basis=basis, verbose=0)
    D = scf.RHF(dim)
    D.conv_tol = 1e-12
    D.kernel()
    S = dim.intor("int1e_ovlp")
    Ca = A.mo_coeff[:, A.mo_occ > 0]
    Cb = B.mo_coeff[:, B.mo_occ > 0]
    PA, PB = Ca @ Ca.T, Cb @ Cb.T
    VA, VB = _vnuc(dim, monoA), _vnuc(dim, monoB)
    JA, KA = D.get_jk(dim, PA)
    JB, KB = D.get_jk(dim, PB)
    wA, wB = VA + 2 * JA, VB + 2 * JB
    X = dim.atom_coords()
    Z = dim.atom_charges()
    enn = sum(Z[a] * Z[b] / np.linalg.norm(X[a] - X[b]) for a in monoA for b in monoB)
    elst = 2 * np.einsum("ij,ji", PA, wB) + 2 * np.einsum("ij,ji", PB, VA) + enn
    # Heitler-London: the determinant of all occupied monomer orbitals
    Cab = np.hstack([Ca, Cb])
    Sab = Cab.T @ S @ Cab
    P = Cab @ np.linalg.inv(Sab) @ Cab.T
    hcore = dim.intor("int1e_kin") + dim.intor("int1e_nuc")
    J, K = D.get_jk(dim, P)
    e_hl = float(2 * np.einsum("ij,ji", P, hcore) + np.einsum("ij,ji", P, 2 * J - K) + dim.energy_nuc())
    hl_minus = e_hl - A.e_tot - B.e_tot - elst          # Heitler-London with HF monomers: not exactly E_exch(10)
    exch_inf = _exch10_sinf(dim, A, B, monoA, monoB, enn) - elst
    # induction
    eiA, _ = _cphf(A, wB)
    eiB, _ = _cphf(B, wA)
    e_int_hf = float(D.e_tot - A.e_tot - B.e_tot)
    ind_total = e_int_hf - elst - exch_inf
    # dispersion
    from pyscf import ao2mo
    oA, vA = A.mo_occ > 0, A.mo_occ == 0
    oB, vB = B.mo_occ > 0, B.mo_occ == 0
    g = ao2mo.general(dim, (A.mo_coeff[:, oA], A.mo_coeff[:, vA], B.mo_coeff[:, oB], B.mo_coeff[:, vB]),
                      compact=False).reshape(oA.sum(), vA.sum(), oB.sum(), vB.sum())
    ea, eb = A.mo_energy, B.mo_energy
    den = (ea[oA][:, None, None, None] - ea[vA][None, :, None, None] + eb[oB][None, None, :, None]
           - eb[vB][None, None, None, :])
    disp = float(4 * np.sum(g * g / den))
    # supermolecular MP2 correlation part of the interaction (counterpoise, dimer basis): the dispersion of
    # MP2-based energy decompositions, for comparison with E_disp(20)
    from pyscf import mp
    e_mp2 = [float(mp.MP2(x).run(verbose=0).e_corr) for x in (A, B, D)]
    return {"elst10": float(elst), "exch10": float(exch_inf), "e_hl_minus_elst": float(hl_minus), "mp2_corr_int": e_mp2[2] - e_mp2[0] - e_mp2[1],
            "ind20_resp": eiA + eiB, "ind20_resp_A": eiA, "ind20_resp_B": eiB,
            "exch_ind_plus_dhf": float(ind_total - eiA - eiB), "ind_total": float(ind_total),
            "disp20": disp, "e_int_hf": e_int_hf,
            "sum_without_exch_disp": float(elst + exch_inf + ind_total + disp), "_mf": (A, B, D)}


def _exch10_sinf(dim, A, B, monoA, monoB, enn):
    """E^(10) (electrostatics + exchange to all orders in the overlap), Psi4NumPy SAPT0_no_S2.py."""
    h = _Helper(dim, A, B, monoA, monoB)
    nA = h.nA
    Sfull = np.block([[h.s("aa"), h.s("ab")], [h.s("ba"), h.s("bb")]])
    Dinv = np.linalg.inv(Sfull)
    D_aa, D_ab, D_ba, D_bb = Dinv[:nA, :nA], Dinv[:nA, nA:], Dinv[nA:, :nA], Dinv[nA:, nA:]
    v_abaa, v_abab, v_abba, v_abbb = h.v("abaa"), h.v("abab"), h.v("abba"), h.v("abbb")
    e = enn
    e += 2 * (np.einsum("aA,Aa->", h.pot("aa", "B"), D_aa) + np.einsum("ab,ba->", h.pot("ab", "B"), D_ba))
    e += 2 * (np.einsum("bB,Bb->", h.pot("bb", "A"), D_bb) + np.einsum("ba,ab->", h.pot("ba", "A"), D_ab))
    e += 4 * np.einsum("ijkl,ki,lj->", v_abaa, D_aa, D_ab)
    e += 4 * np.einsum("ijkl,ki,lj->", v_abab, D_aa, D_bb)
    e += 4 * np.einsum("ijkl,ki,lj->", v_abba, D_ba, D_ab)
    e += 4 * np.einsum("ijkl,ki,lj->", v_abbb, D_ba, D_bb)
    e += -2 * np.einsum("ijlk,ki,lj->", v_abaa, D_aa, D_ab)
    e += -2 * np.einsum("ijlk,ki,lj->", v_abba, D_aa, D_bb)
    e += -2 * np.einsum("ijlk,ki,lj->", v_abab, D_ba, D_ab)
    e += -2 * np.einsum("ijlk,ki,lj->", v_abbb, D_ba, D_bb)
    return float(e)


def c6_uchf(mf):
    """Isotropic uncoupled-HF dynamic polarizability on the imaginary axis and the C6 Casimir-Polder input."""
    mol = mf.mol
    with mol.with_common_orig((0, 0, 0)):
        r = mol.intor("int1e_r")
    o = mf.mo_occ > 0
    C = mf.mo_coeff
    mu = np.einsum("xpq,pi,qa->xia", r, C[:, o], C[:, ~o])
    de = mf.mo_energy[~o][None, :] - mf.mo_energy[o][:, None]
    f = (mu ** 2).sum(0)                                                  # sum over x, y, z
    return lambda w: float(np.sum(4 * f * de / (de ** 2 + w ** 2)) / 3)   # closed shell: 2 spins x 2 (resolvent)


def casimir_polder(alpha_a, alpha_b, n=200):
    """C6 = 3/pi int_0^inf alpha_A(iw) alpha_B(iw) dw (Gauss-Legendre on w = w0 (1+t)/(1-t))."""
    t, wt = np.polynomial.legendre.leggauss(n)
    w0 = 0.5
    w = w0 * (1 + t) / (1 - t)
    jac = w0 * 2 / (1 - t) ** 2
    return float(3 / np.pi * np.sum(wt * jac * np.array([alpha_a(x) * alpha_b(x) for x in w])))


# ======================================================================================== full SAPT0 (dense)
class _Helper:
    """MO-index helper in the notation of Psi4NumPy's SAPT0 (a, r: occupied/virtual of A; b, s: of B), with
    physicist-ordered integrals v_{pq}^{rs} = <pq|rs> and the 'tilde' interaction v~ that folds the nuclear
    potentials and the nuclear repulsion into the two-electron operator. Ported from Psi4NumPy
    (Symmetry-Adapted-Perturbation-Theory/helper_SAPT.py and SAPT0.py, D. G. A. Smith, BSD-3-Clause), whose
    equations come from Jeziorski, Moszynski & Szalewicz, Chem. Rev. 94, 1887 (1994)."""

    def __init__(self, dim, A, B, monoA, monoB):
        self.S = dim.intor("int1e_ovlp")
        self.I = dim.intor("int2e", aosym="s1").swapaxes(1, 2)             # <pq|rs> in AO
        self.VA, self.VB = _vnuc(dim, monoA), _vnuc(dim, monoB)
        oA, oB = A.mo_occ > 0, B.mo_occ > 0
        self.orb = {"a": A.mo_coeff[:, oA], "r": A.mo_coeff[:, ~oA], "b": B.mo_coeff[:, oB], "s": B.mo_coeff[:, ~oB]}
        self.eps_ = {"a": A.mo_energy[oA], "r": A.mo_energy[~oA], "b": B.mo_energy[oB], "s": B.mo_energy[~oB]}
        self.nA, self.nB = int(oA.sum()), int(oB.sum())
        X, Z = dim.atom_coords(), dim.atom_charges()
        enn = sum(Z[i] * Z[j] / np.linalg.norm(X[i] - X[j]) for i in monoA for j in monoB)
        self.vt_nuc = enn / (4 * self.nA * self.nB)

    def v(self, s):
        V = np.einsum("pA,pqrs->Aqrs", self.orb[s[0]], self.I, optimize=True)
        V = np.einsum("qB,Aqrs->ABrs", self.orb[s[1]], V, optimize=True)
        V = np.einsum("rC,ABrs->ABCs", self.orb[s[2]], V, optimize=True)
        return np.einsum("sD,ABCs->ABCD", self.orb[s[3]], V, optimize=True)

    def s(self, s):
        return self.orb[s[0]].T @ self.S @ self.orb[s[1]]

    def eps(self, s, dim=1):
        return self.eps_[s].reshape((-1,) + (1,) * (dim - 1))

    def pot(self, s, side):
        V = self.VA if side == "A" else self.VB
        return self.orb[s[0]].T @ V @ self.orb[s[1]]

    def vt(self, s):
        V = self.v(s)
        SA, SB = self.s(s[0] + s[2]), self.s(s[1] + s[3])
        V = V + np.einsum("ik,jl->ijkl", SA, self.pot(s[1] + s[3], "A") / (2 * self.nA))
        V = V + np.einsum("ik,jl->ijkl", self.pot(s[0] + s[2], "B") / (2 * self.nB), SB)
        return V + np.einsum("ik,jl->ijkl", SA, SB) * self.vt_nuc


def sapt0_full(dimer_atoms, monoA, monoB, basis="aug-cc-pvdz", freeze_core=False):
    """All SAPT0 terms with exact (dense) integrals: E_elst(10), E_exch(10) (S^inf from Heitler-London and the S^2
    form), E_ind,resp(20), E_exch-ind,resp(20)(S^2), delta HF, E_disp(20), E_exch-disp(20)(S^2).
    freeze_core: core orbitals excluded from the dispersion amplitudes (as Psi4's FREEZE_CORE)."""
    from pyscf import gto, scf
    base = sapt0(dimer_atoms, monoA, monoB, basis)
    A, B, D = base["_mf"]
    dim = D.mol
    h = _Helper(dim, A, B, monoA, monoB)
    # exchange S^2
    vt_abba, vt_abaa, vt_abbb, vt_abab = h.vt("abba"), h.vt("abaa"), h.vt("abbb"), h.vt("abab")
    s_ab = h.s("ab")
    ex = np.einsum("abba", vt_abba)
    ex += np.einsum("Ab,abaA", s_ab, 2 * vt_abaa - vt_abaa.swapaxes(2, 3))
    ex += np.einsum("Ba,abBb", s_ab.T, 2 * vt_abbb - vt_abbb.swapaxes(2, 3))
    ex -= 2 * np.einsum("Ab,BA,abaB", s_ab, s_ab.T, vt_abab)
    ex -= 2 * np.einsum("AB,Ba,abAb", s_ab, s_ab.T, vt_abab)
    ex += np.einsum("Ab,Ba,abAB", s_ab, s_ab.T, vt_abab)
    exch_s2 = -2 * ex
    elst_check = 4 * np.einsum("abab", vt_abab)
    # dispersion and exchange-dispersion
    v_rsab = h.v("rsab")
    e_rsab = 1 / (-h.eps("r", 4) - h.eps("s", 3) + h.eps("a", 2) + h.eps("b"))
    t = v_rsab * e_rsab
    if freeze_core:
        from pyscf.data import elements
        def ncore(mol, idx):
            return sum(elements.chemcore_atm[mol.atom_charge(i)] if mol.atom_charge(i) < len(elements.chemcore_atm)
                       else 0 for i in idx)
        ca, cb = ncore(dim, monoA), ncore(dim, monoB)
        t[:, :, :ca, :] = 0.0
        t[:, :, :, :cb] = 0.0
    disp = 4 * np.einsum("rsab,rsab", t, v_rsab)
    vt_abar, vt_abra, vt_absb, vt_abbs = h.vt("abar"), h.vt("abra"), h.vt("absb"), h.vt("abbs")
    s_as, s_br, s_ba = h.s("as"), h.s("br"), h.s("ba")
    hh = np.einsum("as,AbAr->abrs", s_as, 2 * vt_abar - vt_abra.swapaxes(2, 3))
    hh += np.einsum("As,abrA->abrs", s_as, 2 * vt_abra - vt_abar.swapaxes(2, 3))
    hh += np.einsum("br,aBsB->abrs", s_br, 2 * vt_absb - vt_abbs.swapaxes(2, 3))
    hh += np.einsum("Br,abBs->abrs", s_br, 2 * vt_abbs - vt_absb.swapaxes(2, 3))
    vt_abas = h.vt("abas")
    q = np.einsum("br,AB,aBAs->abrs", s_br, s_ab, vt_abas)
    q -= 2 * np.einsum("Br,AB,abAs->abrs", s_br, s_ab, vt_abas)
    q -= 2 * np.einsum("br,aB,ABAs->abrs", s_br, s_ab, vt_abas)
    q += 4 * np.einsum("Br,aB,AbAs->abrs", s_br, s_ab, vt_abas)
    vt_abrb = h.vt("abrb")
    q -= 2 * np.einsum("as,bA,ABrB->abrs", s_as, s_ba, vt_abrb)
    q += 4 * np.einsum("As,bA,aBrB->abrs", s_as, s_ba, vt_abrb)
    q += np.einsum("as,BA,AbrB->abrs", s_as, s_ba, vt_abrb)
    q -= 2 * np.einsum("As,BA,abrB->abrs", s_as, s_ba, vt_abrb)
    q += np.einsum("Br,As,abAB->abrs", s_br, s_as, vt_abab)
    q -= 2 * np.einsum("br,As,aBAB->abrs", s_br, s_as, vt_abab)
    q -= 2 * np.einsum("Br,as,AbAB->abrs", s_br, s_as, vt_abab)
    vt_abrs = h.vt("abrs")
    q += np.einsum("bA,aB,ABrs->abrs", s_ba, s_ab, vt_abrs)
    q -= 2 * np.einsum("bA,AB,aBrs->abrs", s_ba, s_ab, vt_abrs)
    q -= 2 * np.einsum("BA,aB,Abrs->abrs", s_ba, s_ab, vt_abrs)
    xd = h.vt("absr") + hh.swapaxes(2, 3) + q.swapaxes(2, 3)
    exch_disp = -2 * np.einsum("absr,rsab->", xd, t)
    # induction (CPHF amplitudes from catrina's solver, in the vo layout) and exchange-induction
    _, xa = _cphf(A, _vnuc(dim, monoB) + 2 * D.get_jk(dim, h.orb["b"] @ h.orb["b"].T)[0])
    _, xb = _cphf(B, _vnuc(dim, monoA) + 2 * D.get_jk(dim, h.orb["a"] @ h.orb["a"].T)[0])
    CPHF_ra, CPHF_sb = xa, xb                         # (vir, occ): first-order orbital responses
    s_ab = h.s("ab")
    vt_abbr = h.vt("abbr")
    e1 = np.einsum("ra,abbr", CPHF_ra, vt_abbr)
    e1 += 2 * np.einsum("rA,Ab,abar", CPHF_ra, s_ab, vt_abar)
    e1 += 2 * np.einsum("ra,Ab,abrA", CPHF_ra, s_ab, vt_abra)
    e1 -= np.einsum("rA,Ab,abra", CPHF_ra, s_ab, vt_abra)
    e1 -= np.einsum("ra,Ab,abAr", CPHF_ra, s_ab, vt_abar)
    e1 += 2 * np.einsum("ra,Br,abBb", CPHF_ra, s_br, vt_abbb)
    e1 -= np.einsum("ra,Br,abbB", CPHF_ra, s_br, vt_abbb)
    e1 -= 2 * np.einsum("rA,Ab,Br,abaB", CPHF_ra, s_ab, s_br, vt_abab)
    e1 -= 2 * np.einsum("ra,Ab,BA,abrB", CPHF_ra, s_ab, s_ba, vt_abrb)
    e1 -= 2 * np.einsum("ra,AB,Br,abAb", CPHF_ra, s_ab, s_br, vt_abab)
    e1 -= 2 * np.einsum("rA,AB,Ba,abrb", CPHF_ra, s_ab, s_ba, vt_abrb)
    e1 += np.einsum("ra,Ab,Br,abAB", CPHF_ra, s_ab, s_br, vt_abab)
    e1 += np.einsum("rA,Ab,Ba,abrB", CPHF_ra, s_ab, s_ba, vt_abrb)
    e1 *= -2
    vt_absa = h.vt("absa")
    e2 = np.einsum("sb,absa", CPHF_sb, vt_absa)
    e2 += 2 * np.einsum("sB,Ba,absb", CPHF_sb, s_ba, vt_absb)
    e2 += 2 * np.einsum("sb,Ba,abBs", CPHF_sb, s_ba, vt_abbs)
    e2 -= np.einsum("sB,Ba,abbs", CPHF_sb, s_ba, vt_abbs)
    e2 -= np.einsum("sb,Ba,absB", CPHF_sb, s_ba, vt_absb)
    e2 += 2 * np.einsum("sb,As,abaA", CPHF_sb, s_as, vt_abaa)
    e2 -= np.einsum("sb,As,abAa", CPHF_sb, s_as, vt_abaa)
    e2 -= 2 * np.einsum("sB,Ba,As,abAb", CPHF_sb, s_ba, s_as, vt_abab)
    e2 -= 2 * np.einsum("sb,Ba,AB,abAs", CPHF_sb, s_ba, s_ab, vt_abas)
    e2 -= 2 * np.einsum("sb,BA,As,abaB", CPHF_sb, s_ba, s_as, vt_abab)
    e2 -= 2 * np.einsum("sB,BA,Ab,abas", CPHF_sb, s_ba, s_ab, vt_abas)
    e2 += np.einsum("sb,Ba,As,abAB", CPHF_sb, s_ba, s_as, vt_abab)
    e2 += np.einsum("sB,Ba,Ab,abAs", CPHF_sb, s_ba, s_ab, vt_abas)
    e2 *= -2
    exch_ind = float(e1 + e2)
    dhf = base["e_int_hf"] - (base["elst10"] + base["exch10"] + base["ind20_resp"] + exch_ind)
    out = {k: v for k, v in base.items() if not k.startswith("_")}
    out.update(exch10_s2=float(exch_s2), elst10_check=float(elst_check), disp20=float(disp),
               exch_disp20=float(exch_disp), exch_ind20_resp=exch_ind, delta_hf=float(dhf),
               sapt0=float(base["elst10"] + base["exch10"] + base["ind20_resp"] + exch_ind + dhf + disp + exch_disp))
    out["_mf"] = base["_mf"]
    return out
