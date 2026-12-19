"""Induced current density of scalar-relativistic states (sfX2C, DKH1-DKH5), and what the relativistic options are.

What is implemented (``--current-relativistic`` with a scalar relativistic Hamiltonian, RHF/RKS/UHF/UKS):
the GIAO current density of catrina.currents evaluated with the relativistic orbitals and density, and with
the London (GIAO) field derivative of the *relativistic* one-electron Hamiltonian, so that the coupled-perturbed
equations and the gauge-origin independence refer to the Hamiltonian the SCF was solved with:

    h^(10) = -1/2 <L> (orbital Zeeman, nonrelativistic form)
           + d/dB [T + V]  (exact London integrals)
           + P^T d/dB [Dh]_prim P,     Dh = h_rel - (T + V) built in the primitive basis,

where the London derivative of the relativistic correction Dh, which exists only as a matrix in the primitive
basis, is evaluated in that basis with the resolution of the identity, (r Dh) = R S^-1 Dh. The magnetic
operators themselves (orbital Zeeman and diamagnetic terms) keep their nonrelativistic form: the picture change
of the magnetic operators and spin-orbit coupling are not included. This captures the scalar-relativistic change
of the orbitals (contraction of s and p shells, expansion of d and f), which is what changes ring currents of
molecules with heavy atoms; it is not the fully relativistic current.

What is not implemented (CATRINA refuses it with this explanation): the fully relativistic current density with
spin-orbit coupling, four-component (Dirac-Kohn-Sham with restricted magnetic balance and London orbitals, as in
ReSpect: Berger, Repisky & Komorovsky, Chem. Commun. 51, 13961 (2015); Komorovsky et al., J. Chem. Phys. 128,
104101 (2008)) or with simple magnetic balance (DIRAC: Bast, Juselius & Saue, Chem. Phys. 356, 187 (2009);
Sulzer et al., Phys. Chem. Chem. Phys. 13, 20682 (2011)). There spin-orbit coupling bends the current (cusps at
the protons of AuH, distortions in HgH2) through the magnetically induced spin density; the magnetic balance is
needed to describe the diamagnetic current with a finite basis.
"""
from __future__ import annotations

import numpy as np

from catrina import currents as CU

SCALAR = ("sfx2c1e", "sfx2c", "dkh1", "dkh2", "dkh3", "dkh4", "dkh5")


def _ao_centres(mol):
    loc = mol.ao_loc_nr()
    cen = np.zeros((loc[-1], 3))
    for sh in range(mol.nbas):
        cen[loc[sh]:loc[sh + 1]] = mol.bas_coord(sh)
    return cen


def london_derivative_ri(mol, h):
    """(3, n, n) London derivative of a one-electron matrix h given only as a matrix (resolution of identity in
    the basis of ``mol``): d h_mn / dB_k = 1/2 [(e_k x R_m).(r h)_mn - (e_k x R_n).(h r)_mn] (imaginary part,
    PySCF's sign convention for int1e_ignuc/int1e_igkin)."""
    S = mol.intor_symmetric("int1e_ovlp")
    Si = np.linalg.pinv(S, rcond=1e-12)
    R = mol.intor_symmetric("int1e_r")
    rh = np.einsum("lij,jk->lik", R, Si @ h, optimize=True)
    hr = np.einsum("ij,ljk->lik", h @ Si, R, optimize=True)
    cen = _ao_centres(mol)
    out = np.zeros((3,) + h.shape)
    for k in range(3):
        e = np.zeros(3); e[k] = 1.0
        a = np.cross(e, cen)
        out[k] = 0.5 * (np.einsum("ml,lmn->mn", a, rh, optimize=True) - np.einsum("nl,lmn->mn", a, hr, optimize=True))
    return out


def _augmented(pmol):
    """The primitive basis plus, for every primitive shell (l, alpha), a shell (l+1, alpha) on a ghost copy of its
    atom: r chi_(l, alpha) lies exactly in this space, so the resolution of identity of r Dh becomes exact up to
    the representation of Dh itself. AO order: all functions of pmol first, then the added ones."""
    from pyscf import gto
    atoms, basis = [], {}
    for ia in range(pmol.natm):
        lab = f"GHOST-{pmol.atom_symbol(ia)}{ia}"
        shells = []
        for sh in pmol.atom_shell_ids(ia):
            l = pmol.bas_angular(sh)
            for e in pmol.bas_exp(sh):
                shells.append([l + 1, [float(e), 1.0]])
        atoms.append((lab, pmol.atom_coord(ia)))
        basis[lab] = shells
    aux = gto.M(atom=atoms, basis=basis, unit="Bohr", charge=0, spin=None, verbose=0, cart=pmol.cart)
    for ia in range(aux.natm):                       # ghosts: no nuclear charge
        aux._atm[ia, 0] = 0
    aux.spin = aux.nelectron % 2
    big = gto.conc_mol(pmol, aux)
    return big, pmol.nao_nr()


def relativistic_h10(mol, hamiltonian, nuclear_model=None, augmented=True):
    """London derivative of the scalar relativistic one-electron Hamiltonian (without the orbital Zeeman term)."""
    from catrina.scf_native import _decontracted, _one_electron_basis
    exact_nr = -(mol.intor_asymmetric("int1e_ignuc", 3) + mol.intor("int1e_igkin", 3))
    pmol, P = _decontracted(mol)
    model = None
    if nuclear_model is not None and hasattr(nuclear_model, "mol"):
        import copy
        model = copy.copy(nuclear_model)
        model.mol = pmol
    base, nprim = (_augmented(pmol) if augmented and model is None else (pmol, pmol.nao_nr()))
    try:
        hrel, _ = _one_electron_basis(base, hamiltonian, False, model)
    except np.linalg.LinAlgError:
        # the auxiliary functions made the metric of the Dirac matrix singular (near-linear dependence, small
        # bases): the London derivative is taken in the decontracted basis alone
        base, nprim = pmol, pmol.nao_nr()
        hrel, _ = _one_electron_basis(base, hamiltonian, False, model)
        relativistic_h10.fallback = "auxiliary functions dropped (near-linear dependence)"
    if model is None:
        hnr = base.intor_symmetric("int1e_kin") + base.intor_symmetric("int1e_nuc")
    else:
        hnr = base.intor_symmetric("int1e_kin") + model.matrices()[0]
    d = london_derivative_ri(base, hrel - hnr)[:, :nprim, :nprim]
    return exact_nr + np.einsum("pm,kpq,qn->kmn", P, d, P, optimize=True)


class ScalarRelativisticCurrentDensity(CU.CurrentDensity):
    label = "GIAO, scalar-relativistic orbitals, nonrelativistic magnetic operators"

    def __init__(self, scf_obj, result):
        self.mol = scf_obj.mol
        h10_rel = relativistic_h10(scf_obj.mol, scf_obj.hamiltonian, scf_obj.nuclear_model)
        self.D1, self.D0 = CU.first_order_density(scf_obj, result, "giao", h_core10=h10_rel)
        self.R = _ao_centres(self.mol)


def current_density(scf_obj, result, args, log):
    ham = str(scf_obj.hamiltonian).lower()
    kind = getattr(scf_obj, "kind", "")
    if ham in SCALAR and kind in ("r", "u"):
        log("relativistic current density: scalar-relativistic orbitals and London derivative of the relativistic "
            "one-electron Hamiltonian; magnetic operators in their nonrelativistic form (no picture change of the "
            "magnetic operators, no spin-orbit coupling)")
        return ScalarRelativisticCurrentDensity(scf_obj, result)
    raise SystemExit(
        "--current-density: the fully relativistic induced current density with spin-orbit coupling (GHF/GKS with "
        "X2C, X2C-SNSO, ZORA-SO, or four-component DHF/DKS) is not implemented in CATRINA. It needs the magnetically "
        "balanced small component and London spinors (ReSpect: Berger, Repisky & Komorovsky, Chem. Commun. 51, "
        "13961 (2015); DIRAC: Bast, Juselius & Saue, Chem. Phys. 356, 187 (2009)). Available: the nonrelativistic "
        "current (nr: rhf, rks, uhf, uks) and the scalar-relativistic current (sfx2c1e, dkh1-dkh5: rhf, rks, uhf, "
        "uks) with --current-relativistic.")
