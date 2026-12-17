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


# ------------------------------------------------------------------------------------------ molecules: DBOC
def _occupied(r, kind, n):
    """Occupied spin-orbitals as a (2n x N) matrix (alpha block on top) of an SCF result."""
    C = np.asarray(r.mo_coeff); occ = np.asarray(r.mo_occ)
    if kind == "r":
        Co = C[:, occ > 0]
        Z = np.zeros_like(Co)
        return np.block([[Co, Z], [Z, Co]])
    if kind == "u":
        Ca, Cb = C[0][:, occ[0] > 0], C[1][:, occ[1] > 0]
        return np.block([[Ca, np.zeros((n, Cb.shape[1]))], [np.zeros((n, Ca.shape[1])), Cb]])
    return C[:, occ > 0]


def determinant_overlap(mol1, C1, mol2, C2):
    """|<Psi(R1)|Psi(R2)>| of two determinants (spin-orbital coefficients 2n x N) at two geometries: the AO
    functions follow their nuclei (cross overlap S12)."""
    from pyscf import gto
    S = gto.intor_cross("int1e_ovlp", mol1, mol2)
    S2 = np.kron(np.eye(2), S)
    return abs(np.linalg.det(np.asarray(C1).conj().T @ S2 @ np.asarray(C2)))


def dboc_determinant(mol, run_scf, kind, step=1e-3, masses_me=None, log=None):
    """Diagonal Born-Oppenheimer correction of a single determinant:

        DBOC = sum_A 1/(2 M_A) sum_alpha <d Psi/d R_A,alpha | d Psi/d R_A,alpha>,

    with the derivative overlaps from the wave functions at displaced geometries,
    <dPsi|dPsi> = (2 - |<Psi(R)|Psi(R+h)>| - |<Psi(R)|Psi(R-h)>|) / h^2 + O(h^2) (Handy, Yamaguchi & Schaefer,
    J. Chem. Phys. 84, 4481 (1986) give the same quantity analytically). For an atom it equals the normal plus
    specific mass shift of ``mass_shifts_determinant`` (checked: He, 4e-10 Eh). ``run_scf(mol)`` returns an SCF
    result of the same method at the geometry of mol (started from scratch: the overlap is phase-independent)."""
    log = log or (lambda s: None)
    n = mol.nao_nr()
    r0 = run_scf(mol)
    C0 = _occupied(r0, kind, n)
    X = mol.atom_coords()
    out = []
    for a in range(mol.natm):
        M = masses_me[a] if masses_me is not None else nuclear_mass_me(mol, a)
        acc = 0.0
        for k in range(3):
            ov = []
            for sgn in (1, -1):
                Y = X.copy(); Y[a, k] += sgn * step
                m2 = mol.set_geom_(Y, unit="Bohr", inplace=False)
                r2 = run_scf(m2)
                ov.append(determinant_overlap(mol, C0, m2, _occupied(r2, kind, n)))
            acc += (2.0 - ov[0] - ov[1]) / step ** 2
        d = 0.5 * acc / M
        out.append({"atom": a + 1, "symbol": mol.atom_pure_symbol(a), "nuclear_mass_me": float(M),
                    "<dPsi|dPsi>": float(acc), "DBOC": float(d)})
        log(f"DBOC {mol.atom_pure_symbol(a)}{a + 1}: <dPsi/dR|dPsi/dR> = {acc:.8f}  M = {M:.3f} m_e  "
            f"contribution {d:.10f} Eh ({d * 219474.6313:.3f} cm-1)")
    tot = sum(x["DBOC"] for x in out)
    return {"DBOC": tot, "DBOC_cm-1": tot * 219474.6313, "nuclei": out, "step_bohr": step}
