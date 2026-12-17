"""Nuclear recoil (finite nuclear mass) corrections of atoms: normal and specific mass shifts.

For an atom with nuclear mass M (atomic units, m_e = 1), the first-order recoil Hamiltonian is
    H_rec = (1/2M) (sum_i p_i)^2 = (1/2M) sum_i p_i^2  +  (1/M) sum_{i<j} p_i . p_j  =  NMS + SMS
(normal and specific mass shift; Hughes & Eckart 1930). From the one- and two-body density matrices,
    NMS = T_e / M,     SMS = (1/2M) sum_pqrs Gamma_{pq,rs} (p_pq . p_rs),   p = -i nabla,
with Gamma[p,q,r,s] = <p+ r+ s q>. For a single determinant SMS = (1/2M) sum_k [ (Tr D p_k)^2 - Tr(D p_k D p_k) ]
(only exchange survives for a stationary state). This is the nonrelativistic recoil operator; for the
relativistic (Shabaev) recoil operator the Breit-type correction is not included.
"""
from __future__ import annotations

import numpy as np

AMU_ME = 1822.888486209


def nuclear_mass_me(mol, atom=0, mass_number=None):
    """Nuclear mass (electron masses) of an atom: isotope mass (AME2020 table of catrina.geometry; most abundant
    isotope by default) minus the Z electron masses (electron binding neglected)."""
    from catrina.geometry import masses
    m = masses(mol, {atom: mass_number} if mass_number else None)[atom]
    return m * AMU_ME - mol.atom_charge(atom)


def momentum_matrices(mol, spinor=False):
    """p_k = -i <mu|d/dk|nu> (k = x, y, z) in the AO basis (spin-block diagonal if spinor)."""
    ip = mol.intor("int1e_ipovlp")                     # <d mu / dk | nu>
    P = -1j * (-ip)                                     # <mu| d/dk |nu> = -<d mu/dk|nu>
    if spinor:
        n = P.shape[1]
        Q = np.zeros((3, 2 * n, 2 * n), complex)
        Q[:, :n, :n] = P; Q[:, n:, n:] = P
        return Q
    return P


def mass_shifts_determinant(mol, dm, M):
    """NMS and SMS (Eh) of a single determinant: dm is the spin-orbital AO density (2n x 2n), a UHF pair (2, n, n)
    or a closed-shell total density (n x n)."""
    n = mol.nao_nr()
    dm = np.asarray(dm)
    if dm.ndim == 3:
        D = np.zeros((2 * n, 2 * n), complex); D[:n, :n] = dm[0]; D[n:, n:] = dm[1]
    elif dm.shape[0] == n:
        D = np.zeros((2 * n, 2 * n), complex); D[:n, :n] = dm / 2; D[n:, n:] = dm / 2
    else:
        D = dm
    p = momentum_matrices(mol, spinor=True)
    t = mol.intor("int1e_kin")
    Tk = float(np.real(np.einsum("ij,ji", np.kron(np.eye(2), t), D)))
    sms = 0.0
    for k in range(3):
        a = np.trace(D @ p[k])
        sms += float(np.real(a * a - np.trace(D @ p[k] @ D @ p[k])))
    return {"NMS": Tk / M, "SMS": 0.5 * sms / M, "total": Tk / M + 0.5 * sms / M}


def mass_shifts_rdm(h_kin_mo, p_mo, dm1, dm2, M):
    """NMS and SMS from correlated RDMs in an orthonormal spinor basis: h_kin_mo (n x n), p_mo (3, n, n),
    dm1[p,q] = <q+ p>, dm2[p,q,r,s] = <p+ r+ s q>."""
    nms = float(np.real(np.einsum("pq,qp", h_kin_mo, dm1))) / M
    sms = 0.5 * float(np.real(sum(np.einsum("pqrs,pq,rs", dm2, p_mo[k].T, p_mo[k].T) for k in range(3)))) / M
    return {"NMS": nms, "SMS": sms, "total": nms + sms}
