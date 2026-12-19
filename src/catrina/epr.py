"""EPR g-tensors of Kramers doublets from four-component states (CATRINA's own DHF/DKS, catrina.scf_dirac).

For a Kramers doublet {Phi, Phi_bar = T Phi} the Zeeman interaction is first order in B and, in the
four-component picture, contains spin-orbit coupling and all relativistic corrections to all orders
(no response equations are needed; Gohr et al., J. Phys. Chem. A 119, 12892 (2015)):

    H_Z = c alpha . A,     A = 1/2 B x (r - O),
    H_Z restricted to the doublet = mu_B  S~ . g . B   with S~ = sigma/2 (pseudo-spin), mu_B = 1/2 au,
    => g_jk = 2 Tr( sigma_j M_k ),   (M_k)_{ab} = <Phi_a| dH_Z/dB_k |Phi_b>.

The matrix elements between the determinant and its time-reversed partner are evaluated for non-orthogonal
determinants by Loewdin pairing (singular-value decomposition of the occupied overlap), so Kramers-
unrestricted closed shells are handled exactly. The principal g values are the square roots of the
eigenvalues of G = g g^T, which is independent of the pseudo-spin phase convention. For exact (variational
one-electron or Kramers-symmetric) states the result is independent of the gauge origin O.

Basis: the RKB spinor basis of catrina.scf_dirac (small functions (sigma.p) chi / 2c, coefficients in the
second half of the vector), libcint spinor integrals; time reversal uses the j-adapted spinor map.
"""
from __future__ import annotations

import numpy as np


def time_reversal(mol, C):
    """T applied to four-component coefficient vectors (columns): T psi in the same RKB spinor basis.
    T commutes with sigma.p, so the large- and small-component blocks transform alike."""
    tao = np.asarray(mol.time_reversal_map())
    idx = np.abs(tao) - 1
    sign = np.where(tao < 0, -1.0, 1.0)
    n2c = tao.size
    C = np.asarray(C)
    out = np.empty_like(C, dtype=complex)
    for blk in (slice(0, n2c), slice(n2c, 2 * n2c)):
        Cb = C[blk]
        tb = np.empty_like(Cb, dtype=complex)
        tb[idx] = (sign[:, None] * Cb.conj()) if Cb.ndim == 2 else sign * Cb.conj()
        out[blk] = tb
    return out


def zeeman_operator(mol, origin=None):
    """dH_Z/dB_k (k = x, y, z) in the four-component RKB basis, H_Z = c alpha . A, A = 1/2 B x (r - O)."""
    O = np.zeros(3) if origin is None else np.asarray(origin, float)
    with mol.with_common_origin(O):
        t1 = mol.intor("int1e_cg_sa10sp_spinor", 3)
    n2c = t1.shape[2]
    h = np.zeros((3, 2 * n2c, 2 * n2c), complex)
    for k in range(3):
        h[k, :n2c, n2c:] = 0.5 * t1[k]
        h[k, n2c:, :n2c] = 0.5 * t1[k].conj().T
    return h


def det_matrix_elements(Ca, Cb, S, ops):
    """<Phi(Ca)|Phi(Cb)> and <Phi(Ca)| sum_i o(i) |Phi(Cb)> for one-body operators ``ops`` (list of matrices in
    the AO basis) by Loewdin pairing; valid for singular occupied overlaps."""
    O = Ca.conj().T @ S @ Cb
    U, s, Vh = np.linalg.svd(O)
    V = Vh.conj().T
    phase = np.linalg.det(U) * np.conj(np.linalg.det(V))
    A, B = Ca @ U, Cb @ V
    ovl = phase * np.prod(s)
    out = []
    for M in ops:
        m = np.diag(A.conj().T @ M @ B)
        tot = 0.0
        for k in range(len(s)):
            tot += m[k] * np.prod(np.delete(s, k))
        out.append(phase * tot)
    return ovl, np.array(out)


def g_tensor(mol, C_occ, S, origin=None):
    """g tensor (3x3), principal values and diagnostics of the Kramers doublet built on the occupied
    four-component spinors C_occ (odd electron count)."""
    Cb = time_reversal(mol, C_occ)
    Z = zeeman_operator(mol, origin)
    pair = (C_occ, Cb)
    M = np.zeros((3, 2, 2), complex)
    Sov = np.zeros((2, 2), complex)
    for a in range(2):
        for b in range(2):
            o, m = det_matrix_elements(pair[a], pair[b], S, list(Z))
            Sov[a, b] = o
            M[:, a, b] = m
    # Loewdin-orthonormalize the doublet (Kramers partners are orthogonal for Kramers-symmetric cores)
    w, U = np.linalg.eigh(Sov)
    X = U @ np.diag(w ** -0.5) @ U.conj().T
    M = np.einsum("ab,kbc,cd->kad", X.conj().T, M, X, optimize=True)
    sig = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]], complex)
    g = np.array([[2 * np.trace(sig[j] @ M[k]) for k in range(3)] for j in range(3)])
    if np.max(np.abs(g.imag)) > 1e-8:
        raise RuntimeError(f"g tensor not real (max imaginary part {np.max(np.abs(g.imag)):.1e})")
    g = g.real
    G = g @ g.T
    principal = np.sqrt(np.clip(np.linalg.eigvalsh(G), 0, None))
    return {"g": g, "principal": principal, "partner_overlap": float(abs(Sov[0, 1])),
            "hermiticity": float(max(np.max(np.abs(M[k] - M[k].conj().T)) for k in range(3)))}


def dirac_g_hydrogenic(Z, kappa, n=None, c=137.035999084):
    """Exact Dirac g factor of a hydrogen-like bound state (point nucleus), g = kappa/(j(j+1)) (kappa E - 1/2) with
    E the energy in units of m c^2 (Breit 1928 for 1s; Zapryagaev 1979)."""
    j = abs(kappa) - 0.5
    n = n if n is not None else int(abs(kappa)) if kappa < 0 else int(kappa) + 1
    a = Z / c
    gam = np.sqrt(kappa ** 2 - a ** 2)
    nr = n - abs(kappa)
    E = 1.0 / np.sqrt(1 + (a / (nr + gam)) ** 2)
    return kappa / (j * (j + 1)) * (kappa * E - 0.5)


# ------------------------------------------------------------------------------------------------ hyperfine
M_PROTON_ME = 1836.15267343          # proton mass / electron mass (CODATA 2018)
EH_MHZ = 6.579683920502e9            # 1 Eh in MHz


def hyperfine_operator(mol, atom):
    """dH/dmu_k (k = x, y, z) of the interaction with a point magnetic dipole mu at nucleus ``atom``, four-component
    RKB basis: H = c alpha . A_N,  A_N = alpha^2 mu x (r - R) / |r - R|^3  (atomic units, mu0/4pi = alpha^2)."""
    from pyscf import lib
    c = lib.param.LIGHT_SPEED
    with mol.with_rinv_origin(mol.atom_coord(atom)):
        t = mol.intor("int1e_sa01sp_spinor", 3)
    n2c = t.shape[2]
    h = np.zeros((3, 2 * n2c, 2 * n2c), complex)
    for k in range(3):
        h[k, :n2c, n2c:] = 0.5 * t[k] / c ** 2
        h[k, n2c:, :n2c] = 0.5 * t[k].conj().T / c ** 2
    return h


def a_tensor(mol, C_occ, S, atom, g_nuclear=1.0):
    """Hyperfine coupling tensor A (H = S~ . A . I, Eh and MHz) of a Kramers doublet at nucleus ``atom`` for a
    nuclear g factor g_N (mu = g_N mu_N I, mu_N = 1/(2 m_p) au). Same doublet algebra as g_tensor."""
    Cb = time_reversal(mol, C_occ)
    Hk = hyperfine_operator(mol, atom)
    pair = (C_occ, Cb)
    M = np.zeros((3, 2, 2), complex)
    Sov = np.zeros((2, 2), complex)
    for a in range(2):
        for b in range(2):
            o, m = det_matrix_elements(pair[a], pair[b], S, list(Hk))
            Sov[a, b] = o
            M[:, a, b] = m
    w, U = np.linalg.eigh(Sov)
    X = U @ np.diag(w ** -0.5) @ U.conj().T
    M = np.einsum("ab,kbc,cd->kad", X.conj().T, M, X, optimize=True)
    sig = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]], complex)
    mu_n = 0.5 / M_PROTON_ME
    A = np.array([[g_nuclear * mu_n * np.trace(sig[j] @ M[k]) for k in range(3)] for j in range(3)])
    if np.max(np.abs(A.imag)) > 1e-12 * max(1.0, np.max(np.abs(A))):
        raise RuntimeError("A tensor not real")
    A = A.real
    princ = np.sqrt(np.clip(np.linalg.eigvalsh(A @ A.T), 0, None))
    # component along the magnetization axis of the determinant: diagonal (expectation-value) elements only, so it
    # contains the full spin polarization of a Kramers-unrestricted core. The transverse components come from
    # <Phi|H|T Phi>, in which a spin-polarized core enters only through the Loewdin-paired overlap and the core
    # polarization is largely lost (e.g. 7Li 2S: parallel 381 MHz, transverse 284 MHz, exact symmetry: isotropic).
    a_par = 2 * g_nuclear * mu_n * np.real(np.array([M[k, 0, 0] for k in range(3)]))
    return {"A_Eh": A, "A_MHz": A * EH_MHZ, "principal_MHz": princ * EH_MHZ,
            "isotropic_MHz": float(np.trace(A) / 3 * EH_MHZ),
            "parallel_MHz": float(np.linalg.norm(a_par) * EH_MHZ),
            "note": "transverse components lack core spin polarization for Kramers-unrestricted many-electron "
                    "determinants; for such states use parallel_MHz (exact for one-electron and Kramers-restricted cores)"}


def dirac_hyperfine_1s(Z, g_nuclear=1.0, c=137.035999084):
    """Exact hyperfine constant (Eh) of a hydrogen-like 1s state, point nucleus and point dipole (Breit 1930):
    A = (4/3) alpha^2 g_N Z^3 / m_p x 1 / (gamma (2 gamma - 1)),  gamma = sqrt(1 - (Z alpha)^2)."""
    a = 1.0 / c
    gam = np.sqrt(1 - (Z * a) ** 2)
    return 4.0 / 3.0 * a * a * g_nuclear * Z ** 3 / M_PROTON_ME / (gam * (2 * gam - 1))
