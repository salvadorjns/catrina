"""Symmetry-adapted perturbation theory at the SAPT0 level of terms (closed-shell monomers, dimer-centred basis).

Monomer Hartree-Fock in the dimer basis (ghost atoms) gives occupied i, j and virtual r, s orbitals of A and B.
With P_A = C_i C_i^T, the electrostatic potentials w_A = V_A + 2 J(P_A), w_B likewise:

* E_elst(10) = 2 Tr(P_A w_B) + 2 Tr(P_B V_A) + E_nn(A,B)                    (Coulomb of the two monomers)
* E_exch(10)  = E_HL - E_A - E_B - E_elst(10)  (S^inf: the Heitler-London energy of the antisymmetrized product;
  Jeziorski, Moszynski & Szalewicz, Chem. Rev. 94, 1887 (1994);
  the S^2 single-exchange approximation is not computed);
* E_ind,resp(20): coupled-perturbed HF of each monomer in the other's w; checked against the second-order
  coefficient of finite-field SCF energies in that potential;
* E_ind,total = E_int(HF) - E_elst(10) - E_exch(10): induction plus exchange-induction plus delta-HF, the
  partition SAPT0 programs report as "induction";
* E_disp(20) = 4 sum (ir|js)^2 / (e_i + e_j - e_r - e_s); checked against -C6/R^6 with the uncoupled-HF C6
  from the Casimir-Polder integral at long range.

Not included: the exchange-dispersion E_exch-disp(20), so the dispersion here is the bare second-order term
(SAPT0 adds E_exch-disp(20), typically +10-20 % of E_disp(20) with the opposite sign)."""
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
    return float(2 * np.einsum("ai,ai", x, wvo)), x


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
    exch_inf = e_hl - A.e_tot - B.e_tot - elst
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
    return {"elst10": float(elst), "exch10": float(exch_inf), "mp2_corr_int": e_mp2[2] - e_mp2[0] - e_mp2[1],
            "ind20_resp": eiA + eiB, "ind20_resp_A": eiA, "ind20_resp_B": eiB,
            "exch_ind_plus_dhf": float(ind_total - eiA - eiB), "ind_total": float(ind_total),
            "disp20": disp, "e_int_hf": e_int_hf,
            "sum_without_exch_disp": float(elst + exch_inf + ind_total + disp), "_mf": (A, B, D)}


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
