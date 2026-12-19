"""Two-component Hamiltonians with atomic mean-field two-electron corrections, compared with the 4c state.

Scientific basis
----------------
* amfX2C and eamfX2C: S. Knecht, M. Repisky, H. J. Aa. Jensen, T. Saue, J. Chem. Phys. 157, 114106 (2022)
  (Algorithms 1 and 2).  For every element K an atomic four-component SCF with an average-of-configuration
  (here: fractional-occupation, spherical) density D4_K gives the atomic X2C decoupling U_K (from the atomic
  4c Fock operator), the picture-changed 2c density d_K = [U_K^+ D4_K U_K]^LL and the atomic two-electron
  picture-change correction
        DeltaF_K = U_K^+ G4[D4_K] U_K - G2[d_K]
  (G4: the 4c two-electron Fock operator with the interaction of the SCF; G2: the 2c Coulomb operator over
  large-component spinors).  amfX2C: DeltaF = sum_K DeltaF_K (atom blocks); eamfX2C: DeltaF = U^+ G4[D4^L] U -
  G2[d^L] with the superposition of atomic densities D4^L = sum_K D4_K in the molecular basis.  The molecular
  decoupling U comes from h4 + G4[D4^L] (Alg. 1/2, line "h~4c = h4c + F^L 4c,2e").  Molecular 2c Fock operator:
        F = U^+ h4 U + DeltaF + G2[d],
  energy E = Tr(U^+ h4 U d) + 1/2 Tr((G2[d] + DeltaF) d) + E_nuc (the exact 4c two-electron energy
  1/2 Tr(G4 D4) = 1/2 Tr((G2[d] + DeltaF[d]) d) with DeltaF linear in the density).
* X2CAMF (L. Cheng and co-workers: J. Liu, L. Cheng, J. Chem. Phys. 148, 144108 (2018); C. Zhang, L. Cheng,
  J. Phys. Chem. A 126, 4537 (2022)): X2C-1e plus the spin-dependent part only of the atomic mean-field
  two-electron correction.  The spin-dependent part is taken here by the Pauli (quaternion) decomposition of
  DeltaF_K in the real spin-orbital basis (A = A0 x 1 + sum_k A_k x sigma_k; spin-free part A0 x 1).
* AMFI (B. A. Hess, C. M. Marian, U. Wahlgren, O. Gropen, Chem. Phys. Lett. 251, 365 (1996)): the
  Breit-Pauli spin-orbit mean field (spin-same-orbit and spin-other-orbit) of one-centre atomic densities,
  added to X2C-1e as in DIRAC's X2C+AMFI.  Spin-orbit mean-field operator (F. Neese, J. Chem. Phys. 122,
  034107 (2005)):  z_k = sum_rs P_rs [(pq|g_k|rs) - 3/2 (pr|g_k|sq) - 3/2 (sq|g_k|pr)],
  g_k = (alpha^2/2)(grad_1 (1/r12) x p_1)_k acting on electron 1; operator sum_k z_k s_k.
The comparison with the 4c DHF state (energies, spinor energies, density) is the validation reported by
Knecht et al.; CATRINA always has the 4c state, so these Hamiltonians are offered for comparison and for
methods that need a 2c Hamiltonian, never as a replacement.
"""
from __future__ import annotations

import time

import numpy as np
import scipy.linalg


# ----------------------------------------------------------------------------------------- helpers
def _spinor_l(mol):
    """Angular momentum l of every j-adapted spinor basis function."""
    out = []
    for ib in range(mol.nbas):
        l = mol.bas_angular(ib)
        k = mol.bas_kappa(ib)
        nf = (4 * l + 2) if k == 0 else (2 * l + 2 if k < 0 else 2 * l)
        out += [l] * (nf * mol.bas_nctr(ib))
    return np.array(out)


def _s2sqrt(S2):
    w, v = np.linalg.eigh(0.5 * (S2 + S2.conj().T))
    return (v * np.sqrt(w)) @ v.conj().T, (v / np.sqrt(w)) @ v.conj().T


def decoupling(F4, S4, n2c):
    """X2C embedding U (4c <- 2c spinor), U^+ S4 U = S2 (= LL block of S4), from the positive-energy
    eigenvectors of F4 (exact decoupling of F4)."""
    w, C = scipy.linalg.eigh(0.5 * (F4 + F4.conj().T), 0.5 * (S4 + S4.conj().T))
    Cp = C[:, np.argsort(w)][:, n2c:]
    S2 = S4[:n2c, :n2c]
    s2h, _ = _s2sqrt(S2)
    # X2C gauge: U = [1; X] R with X = C_S C_L^-1 and R = S2^-1/2 (S2^-1/2 S~ S2^-1/2)^-1/2 S2^1/2,
    # S~ = S2 + X^+ S4_SS X, so that U^+ S4 U = S2 (Kutzelnigg & Liu 2005; Ilias & Saue 2007).
    CL, CS = Cp[:n2c], Cp[n2c:]
    X = CS @ np.linalg.inv(CL)
    Stil = S2 + X.conj().T @ S4[n2c:, n2c:] @ X
    s2m = np.linalg.inv(s2h)
    M = s2m @ Stil @ s2m
    wm, vm = np.linalg.eigh(0.5 * (M + M.conj().T))
    Mmh = (vm / np.sqrt(wm)) @ vm.conj().T
    R = s2m @ Mmh @ s2h
    U = np.vstack([R, X @ R])
    return U, X, R


def pcd(D4, U, S4, S2):
    """2c (picture-changed) density d = S2^-1 U^+ S4 D4 S4 U S2^-1."""
    S2i = np.linalg.inv(S2)
    return S2i @ U.conj().T @ S4 @ D4 @ S4 @ U @ S2i


def g4(mol, D4, interaction):
    from pyscf.scf import dhf
    vj, vk = dhf.get_jk_coulomb(mol, D4, hermi=1, coulomb_allow="SSSS")
    G = np.asarray(vj) - np.asarray(vk)
    if interaction in ("gaunt", "breit"):
        gj, gk = dhf._call_veff_gaunt_breit(mol, D4, hermi=1, with_breit=(interaction == "breit"))
        G = G + np.asarray(gj) - np.asarray(gk)
    return G


def g2(mol, d2):
    """2c Coulomb two-electron operator J - K over large-component spinors (int2e_spinor)."""
    from pyscf import x2c
    vj, vk = x2c.UHF(mol).get_jk(mol, d2, hermi=1)
    return np.asarray(vj) - np.asarray(vk)


# ----------------------------------------------------------------------------------------- atoms
def atomic_4c(mol_atom, interaction="breit", conv_tol=1e-10, max_cycle=200, log=print):
    """Spherical fractional-occupation 4c DHF of a neutral atom.

    Occupations: from the ground-state configuration of the element (pyscf.data.elements.CONFIGURATION,
    electrons per l), closed nl shells full, the open nl shell (both j components) evenly occupied --
    the spherical average-of-configuration density."""
    from pyscf import scf
    from pyscf.data import elements
    Z = int(mol_atom.atom_charge(0))
    conf = list(elements.CONFIGURATION[Z]) + [0, 0, 0, 0]
    n2c = mol_atom.nao_2c()
    lbas = _spinor_l(mol_atom)
    mf = scf.DHF(mol_atom)
    mf.with_gaunt = interaction in ("gaunt", "breit")
    mf.with_breit = interaction == "breit"
    mf.conv_tol = conv_tol
    mf.max_cycle = max_cycle
    mf.verbose = 0

    def get_occ(mo_energy=None, mo_coeff=None):
        e = mf.mo_energy if mo_energy is None else mo_energy
        C = mf.mo_coeff if mo_coeff is None else mo_coeff
        occ = np.zeros(len(e))
        pos = np.arange(n2c, 2 * n2c)
        wl = np.zeros((len(pos), 4))
        for j, p in enumerate(pos):
            cl = np.abs(C[:n2c, p]) ** 2
            for l in range(4):
                wl[j, l] = cl[lbas == l].sum()
        lch = np.argmax(wl, axis=1)
        for l in range(4):
            ne = int(conf[l])
            if ne == 0:
                continue
            idx = pos[lch == l]
            idx = idx[np.argsort(e[idx])]
            shell = 2 * (2 * l + 1)
            k = 0
            while ne > 0 and k < len(idx):
                take = idx[k:k + shell]
                if ne >= shell:
                    occ[take] = 1.0
                    ne -= shell
                else:
                    occ[take] = ne / float(shell)
                    ne = 0
                k += shell
        return occ

    mf.get_occ = get_occ
    mf.kernel()
    if not mf.converged:
        mf.max_cycle = 400
        mf.level_shift = 0.3
        mf.kernel(mf.make_rdm1())
    D4 = mf.make_rdm1()
    S4 = mf.get_ovlp()
    F4 = mf.get_fock(dm=D4)
    U, X, R = decoupling(F4, S4, n2c)
    S2 = S4[:n2c, :n2c]
    d2 = pcd(D4, U, S4, S2)
    G4 = g4(mol_atom, D4, interaction)
    dF = U.conj().T @ G4 @ U - g2(mol_atom, d2)
    log(f"atomic 4c DHF {mol_atom.atom_pure_symbol(0)} (spherical fractional occupation): E = {mf.e_tot:.10f}, "
        f"converged {mf.converged}")
    return {"mf": mf, "D4": D4, "F4": F4, "U": U, "d2": d2, "G4": G4, "dF": dF, "e_tot": float(mf.e_tot),
            "converged": bool(mf.converged)}


def _atom_mol(mol, ia):
    from pyscf import gto
    sym = mol.atom_pure_symbol(ia)
    basis = mol._basis[mol.atom_symbol(ia)]
    nm = int(mol._atm[ia, gto.NUC_MOD_OF])
    m = gto.M(atom=[[sym, (0.0, 0.0, 0.0)]], basis={sym: basis}, spin=None, charge=0, verbose=0,
              nucmod={sym: nm} if nm != gto.NUC_POINT else None)
    m.spin = m.nelectron % 2
    m.build()
    if nm != gto.NUC_POINT:
        # the same nucleus as in the molecule (explicit exponent: PySCF's default radius is wrong
        # for Z = 110-118, see catrina.nuclear)
        m._atm[0, gto.NUC_MOD_OF] = nm
        m._env[m._atm[0, gto.PTR_ZETA]] = float(mol._env[mol._atm[ia, gto.PTR_ZETA]])
    return m


def _pauli_split(A, mol):
    """Spin-free (A0 x 1) part of a 2c spinor-basis operator by the Pauli decomposition in the real
    spin-orbital basis."""
    from pyscf.symm import sph
    ca, cb = sph.sph2spinor_coeff(mol)
    T = np.vstack([ca, cb])                       # spin-orbital (alpha AOs, beta AOs) <- spinor
    Aso = T @ A @ T.conj().T
    n = mol.nao_nr()
    A0 = 0.5 * (Aso[:n, :n] + Aso[n:, n:])
    Asf = scipy.linalg.block_diag(A0, A0)
    return T.conj().T @ Asf @ T


# ----------------------------------------------------------------------------------------- AMFI
def amfi_atom(mol_atom, P, alpha):
    """Breit-Pauli spin-orbit mean field of one atom (Neese 2005 SOMF formula with the atomic spin-averaged
    density P in the scalar AO basis): returns z_k (3, nao, nao), Hermitian operator sum_k z_k s_k."""
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        g = mol_atom.intor("int2e_p1vxp1", comp=3)            # eps_kab int d_a chi_p d_b chi_q (1/r12) chi_r chi_s
    n = mol_atom.nao_nr()
    g = g.reshape(3, n, n, n, n)
    # <p|(grad_1 1/r12 x p_1)_k|q>-type integral = i * g_k  (integration by parts, see module docstring)
    pref = 0.5 * alpha ** 2
    z = np.zeros((3, n, n), complex)
    for k in range(3):
        gk = 1j * pref * g[k]
        z[k] = (np.einsum("pqrs,sr->pq", gk, P, optimize=True) - 1.5 * np.einsum("prsq,rs->pq", gk, P, optimize=True)
                - 1.5 * np.einsum("sqpr,rs->pq", gk, P, optimize=True))
    return z


def amfi_spinor_operator(mol, zs):
    """sum_k z_k s_k (s = sigma/2) in the j-adapted spinor basis from z_k in the scalar basis."""
    from pyscf.symm import sph
    ca, cb = sph.sph2spinor_coeff(mol)
    T = np.vstack([ca, cb])
    sig = (np.array([[0, 1], [1, 0]], complex), np.array([[0, -1j], [1j, 0]], complex),
           np.array([[1, 0], [0, -1]], complex))
    n = mol.nao_nr()
    A = np.zeros((2 * n, 2 * n), complex)
    for k in range(3):
        A += np.kron(0.5 * sig[k], zs[k])
    return T.conj().T @ A @ T


# ----------------------------------------------------------------------------------------- molecule
def build(mol, hamiltonian, interaction="breit", log=print):
    """Static parts of the molecular 2c Hamiltonian: (h2c, dF, U, meta)."""
    from pyscf.scf import dhf
    from pyscf import lib
    t0 = time.perf_counter()
    n2c = mol.nao_2c()
    h4 = dhf.get_hcore(mol)
    S4 = dhf.get_ovlp(mol)
    S2 = np.ascontiguousarray(S4[:n2c, :n2c])
    ham = hamiltonian.lower()
    atoms = {}
    if ham != "x2c1e":
        for ia in range(mol.natm):
            sym = mol.atom_symbol(ia)
            if sym not in atoms:
                atoms[sym] = atomic_4c(_atom_mol(mol, ia), interaction, log=log)
    # superposition of atomic 4c densities and 4c two-electron Fock operators in the molecular basis
    sl2 = mol.aoslice_2c_by_atom()
    D4L = np.zeros_like(h4)
    for ia in range(mol.natm):
        if ham == "x2c1e":
            break
        a = atoms[mol.atom_symbol(ia)]
        p0, p1 = sl2[ia][2], sl2[ia][3]
        na = p1 - p0
        for (o4, o_at) in ((0, 0), (n2c, na)):
            for (q4, q_at) in ((0, 0), (n2c, na)):
                D4L[o4 + p0:o4 + p1, q4 + p0:q4 + p1] = a["D4"][o_at:o_at + na, q_at:q_at + na]
    if ham in ("x2c1e", "x2camf", "amfi"):
        U, X, R = decoupling(h4, S4, n2c)                 # one-electron X2C decoupling
    else:
        G4L = g4(mol, D4L, interaction)
        U, X, R = decoupling(h4 + G4L, S4, n2c)           # Alg. 1/2: h~4c = h4c + F^L 4c,2e
    h2c = U.conj().T @ h4 @ U
    dF = np.zeros((n2c, n2c), complex)
    meta = {"hamiltonian": ham, "interaction": interaction}
    if ham == "amfx2c" or ham == "x2camf":
        for ia in range(mol.natm):
            a = atoms[mol.atom_symbol(ia)]
            p0, p1 = sl2[ia][2], sl2[ia][3]
            blk = a["dF"]
            if ham == "x2camf":
                ma = _atom_mol(mol, ia)
                blk = blk - _pauli_split(blk, ma)
            dF[p0:p1, p0:p1] += blk
    elif ham == "eamfx2c":
        d2L = pcd(D4L, U, S4, S2)
        dF = U.conj().T @ g4(mol, D4L, interaction) @ U - g2(mol, d2L)
    elif ham == "amfi":
        alpha = 1.0 / float(lib.param.LIGHT_SPEED)
        for ia in range(mol.natm):
            a = atoms[mol.atom_symbol(ia)]
            ma = _atom_mol(mol, ia)
            from pyscf.symm import sph
            ca, cb = sph.sph2spinor_coeff(ma)
            T = np.vstack([ca, cb])
            dso = T @ a["d2"] @ T.conj().T
            n = ma.nao_nr()
            P = np.real(dso[:n, :n] + dso[n:, n:])
            z = amfi_atom(ma, P, alpha)
            blk = amfi_spinor_operator(ma, z)
            p0, p1 = sl2[ia][2], sl2[ia][3]
            dF[p0:p1, p0:p1] += 0.5 * (blk + blk.conj().T)
    meta["atoms"] = {k: {"e_atomic_4c": v["e_tot"], "converged": v["converged"]} for k, v in atoms.items()}
    meta["seconds_static"] = time.perf_counter() - t0
    return h2c, 0.5 * (dF + dF.conj().T), U, S2, S4, meta


def scf_2c(mol, h2c, dF, S2, nelec, *, conv_tol=1e-10, max_cycle=200, dm0=None, log=print):
    """Kramers-unrestricted 2c SCF with the static one-body h2c + dF and the 2c Coulomb operator.
    Energy E = Tr(h2c d) + 1/2 Tr((G2[d] + dF) d) + E_nuc."""
    from pyscf import x2c
    mf = x2c.UHF(mol)
    mf.verbose = 0
    mf.conv_tol = conv_tol
    mf.max_cycle = max_cycle
    hc = np.ascontiguousarray(h2c + dF)
    S2c = np.ascontiguousarray(S2)
    mf.get_hcore = lambda *a, **k: hc
    mf.get_ovlp = lambda *a, **k: S2c
    mf.kernel(dm0)
    d = mf.make_rdm1()
    G = g2(mol, d)
    E = float(np.real(np.trace(h2c @ d) + 0.5 * np.trace((G + dF) @ d))) + float(mol.energy_nuc())
    return mf, d, E


def compare_with_4c(mol, dhf_mf, hamiltonians=("x2c1e", "amfi", "x2camf", "amfx2c", "eamfx2c"), interaction="breit",
                    log=print):
    """Run each 2c Hamiltonian and compare with the converged 4c DHF state: total energy, occupied spinor
    energies, picture-changed density.  Returns {hamiltonian: report} and the states (U, d2) for QTAIM."""
    n2c = mol.nao_2c()
    e4 = np.asarray(dhf_mf.mo_energy)[n2c:]
    occ4 = np.asarray(dhf_mf.mo_occ)[n2c:]
    D4ref = np.asarray(dhf_mf.make_rdm1())
    nel = mol.nelectron
    out, states = {}, {}
    for ham in hamiltonians:
        t0 = time.perf_counter()
        h2c, dF, U, S2, S4, meta = build(mol, ham, interaction, log=log)
        mf, d, E = scf_2c(mol, h2c, dF, S2, nel, log=log)
        e2 = np.sort(np.asarray(mf.mo_energy))
        occ_e4 = np.sort(e4[occ4 > 0.5])
        occ_e2 = e2[:len(occ_e4)]
        D4 = U @ d @ U.conj().T
        rep = {**meta, "converged": bool(mf.converged), "e_total": E, "e_4c": float(dhf_mf.e_tot),
               "delta_e_total": E - float(dhf_mf.e_tot),
               "occupied_spinor_energy_max_abs_dev": float(np.max(np.abs(occ_e2 - occ_e4))),
               "occupied_spinor_energy_mean_abs_dev": float(np.mean(np.abs(occ_e2 - occ_e4))),
               "density_4c_frobenius_dev": float(np.linalg.norm(D4 - D4ref)),
               "electrons": float(np.real(np.trace(d @ S2))), "seconds": time.perf_counter() - t0}
        out[ham] = rep
        states[ham] = {"U": U, "d2": d, "D4": D4}
        log(f"{ham}: E = {E:.10f} (4c {float(dhf_mf.e_tot):.10f}, diff {E - float(dhf_mf.e_tot):+.2e}); occupied spinor "
            f"energies max |dev| {rep['occupied_spinor_energy_max_abs_dev']:.2e} Eh; ||D4 - D4(4c)|| "
            f"{rep['density_4c_frobenius_dev']:.2e}")
    return out, states
