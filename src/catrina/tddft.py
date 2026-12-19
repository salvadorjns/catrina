"""Linear-response excited states of CATRINA's own closed-shell SCF: TDHF / TDDFT (RPA) and their Tamm-Dancoff
approximations (CIS, TDA), singlets and triplets, oscillator strengths and UV-Vis spectra.

For a closed-shell reference with orbitals i (occupied), a (virtual), the response equations are

    [[A, B], [B, A]] (X; Y) = omega [[1, 0], [0, -1]] (X; Y),
    A_ia,jb = delta_ij delta_ab (e_a - e_i) + K_ia,jb,   B_ia,jb = K_ia,bj,

with the coupling (real orbitals)
    singlet: K = 2 (ia|jb) - a_x (ij|ab) [A] or - a_x (ib|ja) [B] + (f_aa + f_ab),
    triplet: K =           - a_x (ij|ab) [A] or - a_x (ib|ja) [B] + (f_xc^aa - f_xc^ab).
The products A v and B v are formed in the AO basis from a trial transition density
D = C_occ V C_vir^T: v_AO = J[D] (x2 for singlets) - a_x K[D] (- a_x' K_lr for range-separated hybrids) +
v_xc[D]; for TDA the eigenproblem is A X = omega X, for RPA (A - B)^(1/2) (A + B) (A - B)^(1/2) Z = omega^2 Z
(A - B positive definite for a stable reference). The xc kernel contraction is PySCF's numerical
integration (libxc); J and K are CATRINA's (exact, Cholesky or density fitting).
Oscillator strengths: f = (2/3) omega |<0|mu|n>|^2 with <0|mu|n> = sqrt(2) sum_ia mu_ia (X + Y)_ia for singlets
(X normalized to X^T X - Y^T Y = 1).
"""
from __future__ import annotations

import numpy as np

EV = 27.211386245988


class LinearResponse:
    def __init__(self, scf_obj, result, singlet=True, tda=False):
        if scf_obj.kind != "r":
            raise NotImplementedError("linear response is implemented for closed-shell restricted references (rhf/rks)")
        self.scf, self.res, self.singlet, self.tda = scf_obj, result, singlet, tda
        mol = scf_obj.mol
        no = mol.nelectron // 2
        C = np.asarray(result.mo_coeff)
        e = np.asarray(result.mo_energy)
        self.Co, self.Cv = C[:, :no], C[:, no:]
        self.de = (e[no:][None, :] - e[:no][:, None])            # (o, v)
        self.no, self.nv = no, C.shape[1] - no
        self._fxc_cache = None

    # ------------------------------------------------------------ kernel products
    def _kernel_products(self, Vs):
        """For a batch of trial vectors V (n, o, v) return (K V, K' V): the A and B coupling parts."""
        s = self.scf
        out_A, out_B = [], []
        for V in Vs:
            D = self.Co @ V @ self.Cv.T                          # transition density (non-symmetric)
            J, K = s.eri.kx(D, s.ax, s.ax_lr, s.omega)
            J2, K2 = s.eri.kx(D.T, s.ax, s.ax_lr, s.omega)      # D^T for the B-type exchange
            jf = 2.0 if self.singlet else 0.0
            vA = jf * J - K
            vB = jf * J - K2
            if s.dft:
                vxc = self._fxc(D + D.T)
                vA = vA + vxc
                vB = vB + vxc
            out_A.append(self.Co.T @ vA @ self.Cv)
            out_B.append(self.Co.T @ vB @ self.Cv)
        return np.array(out_A), np.array(out_B)

    def _fxc(self, Dsym):
        """xc kernel response potential of a symmetric transition density (half of it enters A and half B)."""
        s = self.scf
        ni, mol, grids = s.ni, s.mol, s.grids
        dm0 = np.asarray(self.res.dm)
        # rho1 = (D + D^T)/2 is the (real) transition density; the singlet coupling is f_aa + f_ab = 2 f_rho,rho,
        # the triplet coupling f_aa - f_ab (spin-polarized kernel with opposite spin perturbations)
        if self.singlet:
            return ni.nr_rks_fxc(mol, grids, s.xc, dm0, Dsym, hermi=1)            # 2 f [rho1]
        dm0u = np.array([0.5 * dm0, 0.5 * dm0])
        d1 = np.array([0.5 * Dsym, -0.5 * Dsym])
        return ni.nr_uks_fxc(mol, grids, s.xc, dm0u, d1, hermi=1)[0]

    def matrices(self):
        """Dense A and B (dimension o*v) from kernel products with unit vectors (small systems)."""
        n = self.no * self.nv
        I = np.eye(n).reshape(n, self.no, self.nv)
        KA, KB = [], []
        for i0 in range(0, n, 32):
            a, b = self._kernel_products(I[i0:i0 + 32])
            KA.append(a.reshape(len(a), -1)); KB.append(b.reshape(len(b), -1))
        KA = np.vstack(KA).T; KB = np.vstack(KB).T
        A = np.diag(self.de.reshape(-1)) + 0.5 * (KA + KA.T)
        B = 0.5 * (KB + KB.T)
        self._sym_defect = float(max(np.abs(KA - KA.T).max(), np.abs(KB - KB.T).max()))
        return A, B

    def kernel(self, nstates=5):
        A, B = self.matrices()
        if self.tda:
            w, X = np.linalg.eigh(A)
            Y = np.zeros_like(X)
        else:
            dw, dv = np.linalg.eigh(A - B)
            if dw.min() <= 0:
                raise RuntimeError("A - B is not positive definite: the reference is unstable (triplet/singlet instability)")
            Sh = (dv * np.sqrt(dw)) @ dv.T
            Shi = (dv / np.sqrt(dw)) @ dv.T
            w2, Z = np.linalg.eigh(Sh @ (A + B) @ Sh)
            w = np.sqrt(np.maximum(w2, 0))
            XpY = Sh @ Z / np.sqrt(np.maximum(w, 1e-300))        # (X+Y) normalized so that (X+Y)^T(X-Y) = 1
            XmY = Shi @ Z * np.sqrt(np.maximum(w, 1e-300))
            X, Y = 0.5 * (XpY + XmY), 0.5 * (XpY - XmY)
        k = min(nstates, len(w))
        w, X, Y = w[:k], X[:, :k], Y[:, :k]
        mol = self.scf.mol
        mu = np.einsum("xpq,pi,qa->xia", mol.intor("int1e_r"), self.Co, self.Cv, optimize=True).reshape(3, -1)
        if self.singlet:
            tdm = np.sqrt(2.0) * mu @ (X + Y)                    # (3, k)
            f = 2.0 / 3.0 * w * np.sum(tdm ** 2, axis=0)
        else:
            tdm = np.zeros((3, k)); f = np.zeros(k)
        self.energies, self.X, self.Y, self.osc, self.tdm = w, X, Y, f, tdm
        return w, f


def spectrum(energies_ev, osc, fwhm_ev=0.3, grid=None):
    """Gaussian-broadened absorption spectrum (molar absorption coefficient, L mol^-1 cm^-1) on an energy grid (eV)."""
    if grid is None:
        grid = np.linspace(max(0.0, min(energies_ev) - 2), max(energies_ev) + 2, 2000)
    sig = fwhm_ev / (2 * np.sqrt(2 * np.log(2)))
    # epsilon(E) = 28700 L mol^-1 cm^-1 eV * sum f g(E) (normalized Gaussian in eV)
    g = np.exp(-0.5 * ((grid[:, None] - np.asarray(energies_ev)[None, :]) / sig) ** 2) / (sig * np.sqrt(2 * np.pi))
    return grid, 28700.0 * g @ np.asarray(osc)
