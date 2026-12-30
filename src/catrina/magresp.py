"""Frequency-dependent magnetizability of closed-shell RHF states (TDHF/RPA linear response, common gauge origin).

    xi(omega) = xi_dia + xi_para(omega),
    xi_dia_ab  = -1/4 < sum_e (r^2 delta_ab - r_a r_b) >            (relative to the gauge origin),
    xi_para_ab(omega) = sum_n 2 omega_n Re(<0|m_a|n><n|m_b|0>) / (omega_n^2 - omega^2),   m = -L/2,
in atomic units (e^2 a0^2 / m_e). The angular momentum is purely imaginary, so only the time-odd RPA block enters:
with l = <r x nabla> (real, antisymmetric; L = -i l) and the singlet matrices A, B of the RHF orbital Hessian,
    [(A + B)(A - B) - omega^2] u = (A + B) p,   xi_para = p^T u   (static: p^T (A - B)^-1 p),
solved directly at each frequency, and, as an independent check, by the sum over all RPA states from the
symmetric eigenproblem (A + B)^1/2 (A - B) (A + B)^1/2 T = omega_n^2 T; the poles are the TDHF singlet
excitation energies. omega = 0 is the static magnetizability (checked against pyscf.prop.magnetizability in the
same common gauge). Common gauge: the result depends on the origin for finite bases (GIAO only static, PySCF).
"""
from __future__ import annotations

import numpy as np


class MagneticResponse:
    def __init__(self, mf, origin=(0.0, 0.0, 0.0)):
        from pyscf import ao2mo
        mol = mf.mol
        self.mol, self.mf = mol, mf
        C, e, occ = mf.mo_coeff, mf.mo_energy, mf.mo_occ
        o, v = occ > 0, occ == 0
        Co, Cv = C[:, o], C[:, v]
        no, nv = Co.shape[1], Cv.shape[1]
        self.no, self.nv = no, nv
        eo, ev = e[o], e[v]
        g = ao2mo.general(mol, (Co, Cv, Co, Cv), compact=False).reshape(no, nv, no, nv)   # (ia|jb)
        gij = ao2mo.general(mol, (Co, Co, Cv, Cv), compact=False).reshape(no, no, nv, nv)  # (ij|ab)
        d = (ev[None, :] - eo[:, None]).ravel()
        A = np.diag(d) + (2 * g - gij.transpose(0, 2, 1, 3)).reshape(no * nv, no * nv)
        B = (2 * g - g.transpose(0, 3, 2, 1)).reshape(no * nv, no * nv)
        self.AmB, self.ApB = A - B, A + B
        with mol.with_common_origin(origin):
            l = mol.intor("int1e_cg_irxp", comp=3)          # <i | r x nabla | j> (antisymmetric, real)
            r2 = mol.intor("int1e_rr", comp=9).reshape(3, 3, *l.shape[1:])
        self.p = np.array([(Co.T @ lk @ Cv).ravel() for lk in l])   # occupied-virtual blocks of l
        dm = mf.make_rdm1()
        rr = np.einsum("abij,ji->ab", r2, dm)
        self.xi_dia = -0.25 * (np.trace(rr) * np.eye(3) - rr)
        self.origin = np.asarray(origin, float)

    def para(self, omega=0.0):
        """xi_para(omega) by solving the linear response equations directly."""
        M = self.ApB @ self.AmB - omega ** 2 * np.eye(len(self.AmB))
        rhs = self.ApB @ self.p.T
        u = np.linalg.solve(M, rhs)
        # closed shell, time-odd operator: u = [(A+B)(A-B) - w^2]^-1 (A+B) p (static: (A-B)^-1 p),
        # m = -L/2 = (i/2) l: xi_para = 2 * (1/4) * 2 p^T u = p^T u
        return self.p @ u

    def states(self):
        """RPA excitation energies omega_n and the magnetic-dipole factors f_n (3, n): xi_para = sum f f / ..."""
        w, U = np.linalg.eigh(self.ApB)
        if np.any(w <= 0):
            raise RuntimeError("A + B not positive definite (RHF instability)")
        S = U @ np.diag(np.sqrt(w)) @ U.T
        Om2, T = np.linalg.eigh(S @ self.AmB @ S)
        om = np.sqrt(Om2)
        t = self.p @ S @ T                                       # (3, n)
        return om, t

    def para_sos(self, omega=0.0):
        om, t = self.states()
        # p^T u = sum_n (p^T S T_n)(T_n^T S p) / (omega_n^2 - omega^2)  ->  2 omega_n |<m>|^2 /(...) form
        return np.einsum("an,bn,n->ab", t, t, 1.0 / (om ** 2 - omega ** 2))

    def magnetizability(self, omega=0.0):
        return self.xi_dia + self.para(omega)
