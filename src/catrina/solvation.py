"""Polarizable continuum solvation (C-PCM, COSMO, IEF-PCM, SS(V)PE) for CATRINA's own SCF (every Hamiltonian of
catrina.scf_native: NR, DKH, X2C, ZORA; RHF/UHF/GHF and Kohn-Sham).

Discretization: switching/Gaussian surface (SWIG) of Lange & Herbert, J. Chem. Phys. 133, 244111 (2010), with
atom-centred Lebedev spheres of radius 1.2 x Bondi (H: 1.1 A), Gaussian-blurred surface charges of width
zeta_i = xi_N / (R_I sqrt(w_i)) (xi_N optimized for each Lebedev grid by York & Karplus, J. Phys. Chem. A 103,
11060 (1999)) and the smooth switching function
    F_i = prod_J h((r_iJ - R_in,J)/R_sw,J),   h(x) = x^3 (10 - 15 x + 6 x^2).
Matrices (Lange & Herbert eqs. 3.x):
    S_ij = erf(zeta_ij r_ij)/r_ij,  S_ii = zeta_i sqrt(2/pi)/F_i,  zeta_ij = zeta_i zeta_j / sqrt(zeta_i^2 + zeta_j^2)
    D_ij = [erf(zeta_ij r_ij) - (2/sqrt(pi)) zeta_ij r_ij exp(-zeta_ij^2 r_ij^2)] (s_i - s_j).n_j / r_ij^3,
    D_ii = -zeta_i sqrt(2/pi) / (2 R_i),     A_ii = w_i R_i^2 F_i.
Models: K q = R V with
    C-PCM:   K = S, R = -f I, f = (eps-1)/eps;           COSMO: f = (eps-1)/(eps+1/2)
    IEF-PCM: K = S - f/(2 pi) D A S, R = -f (I - D A/(2 pi)), f = (eps-1)/(eps+1)
    SS(V)PE: K = S - f/(4 pi) (D A S + (D A S)^T), R as IEF-PCM.
V is the solute electrostatic potential at the blurred surface charges (nuclei and electrons), the energy is
E_pol = 1/2 q.V with the symmetrized charges q = (K^-1 R V + R^T K^-T V)/2, and the Fock contribution
v_mu,nu = -sum_i q_i (mu nu | g_i) (g_i the normalized Gaussian of charge i; libcint 3-centre integrals).
For two-component states the reaction potential acts on the spin-summed large-component density (no picture
change of the solvent operator, an error of order (Z alpha)^2 in the core region, negligible for the outer
charge distribution the continuum responds to).
"""
from __future__ import annotations

import numpy as np
from scipy.special import erf

XI = {6: 4.84566077868, 14: 4.86458714334, 26: 4.85478226219, 38: 4.90105812685, 50: 4.89250673295,
      86: 4.89741372580, 110: 4.90101060987, 146: 4.89825187392, 170: 4.90685517725, 194: 4.90337644248,
      302: 4.90498088169, 350: 4.86879474832, 434: 4.90567349080, 590: 4.90624071359, 770: 4.90656435779,
      974: 4.90685167998, 1202: 4.90704098216, 1454: 4.90721023869, 1730: 4.90733270691,
      2030: 4.90744499142, 2354: 4.90753082825, 2702: 4.90760972766, 3074: 4.90767282394,
      3470: 4.90773141371, 3890: 4.90777965981, 4334: 4.90782469526, 4802: 4.90749125553,
      5294: 4.90762073452, 5810: 4.90792902522}

SOLVENTS = {"water": 78.3553, "acetonitrile": 35.6880, "methanol": 32.6130, "ethanol": 24.8520,
            "dmso": 46.8260, "acetone": 20.4930, "dichloromethane": 8.9300, "thf": 7.4257,
            "chloroform": 4.7113, "toluene": 2.3741, "benzene": 2.2706, "hexane": 1.8819, "vacuum": 1.0}


def _radii(mol, scale=1.2, r_probe=0.0):
    from pyscf.data import radii
    from pyscf.data.elements import charge
    vdw = radii.VDW.copy()
    vdw[1] = 1.1 / radii.BOHR                 # modified Bondi radius of hydrogen
    return np.array([scale * vdw[charge(e)] + r_probe / radii.BOHR for e in mol.elements])


def _switch(x):
    y = x ** 3 * (10.0 - 15.0 * x + 6.0 * x ** 2)
    return np.where(x < 0, 0.0, np.where(x > 1, 1.0, y))


class PCMSolvent:
    def __init__(self, mol, method="C-PCM", eps=78.3553, solvent=None, lebedev=302, vdw_scale=1.2, r_probe=0.0):
        from pyscf.dft import gen_grid
        self.mol = mol
        self.method = method.upper().replace("CPCM", "C-PCM").replace("IEFPCM", "IEF-PCM")
        self.eps = SOLVENTS[solvent.lower()] if solvent else float(eps)
        R = _radii(mol, vdw_scale, r_probe)
        sph = gen_grid.MakeAngularGrid(lebedev)
        X = mol.atom_coords()
        Rsw = R * np.sqrt(14.0 / lebedev)
        alpha = 0.5 + R / Rsw - np.sqrt((R / Rsw) ** 2 - 1.0 / 28)
        Rin = R - alpha * Rsw
        pts, w_, zeta, F, Ri, nrm = [], [], [], [], [], []
        for a in range(mol.natm):
            P = R[a] * sph[:, :3] + X[a]
            w = 4 * np.pi * sph[:, 3]
            d = np.linalg.norm(P[:, None, :] - X[None, :, :], axis=2)
            x = (d - Rin[None, :]) / Rsw[None, :]
            x[:, a] = 1.0
            x[x < 1e-8] = 0.0
            f = np.prod(_switch(x), axis=1)
            keep = w * f > 1e-16
            pts.append(P[keep]); w_.append(w[keep]); F.append(f[keep]); nrm.append(sph[keep, :3])
            zeta.append(XI[lebedev] / (R[a] * np.sqrt(w[keep]))); Ri.append(np.full(keep.sum(), R[a]))
        self.coords, self.w = np.vstack(pts), np.concatenate(w_)
        self.zeta, self.F, self.Ri, self.normals = np.concatenate(zeta), np.concatenate(F), np.concatenate(Ri), np.vstack(nrm)
        self.area = self.w * self.Ri ** 2 * self.F
        self._matrices()
        # nuclear potential at the blurred charges: Z erf(zeta r)/r
        d = np.linalg.norm(self.coords[:, None, :] - X[None, :, :], axis=2)
        self.v_nuc = np.sum(mol.atom_charges()[None, :] * erf(self.zeta[:, None] * d) / d, axis=1)

    def _matrices(self):
        z, P = self.zeta, self.coords
        zij = z[:, None] * z[None, :] / np.sqrt(z[:, None] ** 2 + z[None, :] ** 2)
        diff = P[:, None, :] - P[None, :, :]
        r = np.linalg.norm(diff, axis=2)
        np.fill_diagonal(r, 1.0)
        zr = zij * r
        S = erf(zr) / r
        np.fill_diagonal(S, z * np.sqrt(2 / np.pi) / self.F)
        nr = np.einsum("ijk,jk->ij", diff, self.normals, optimize=True)
        D = (erf(zr) - 2 / np.sqrt(np.pi) * zr * np.exp(-zr ** 2)) * nr / r ** 3
        np.fill_diagonal(D, -z * np.sqrt(2 / np.pi) / (2 * self.Ri))
        A = self.area
        eps, I = self.eps, np.eye(len(z))
        m = self.method
        if m == "C-PCM":
            f = (eps - 1) / eps
            K, R = S, -f * I
        elif m == "COSMO":
            f = (eps - 1) / (eps + 0.5)
            K, R = S, -f * I
        elif m in ("IEF-PCM", "SS(V)PE"):
            f = (eps - 1) / (eps + 1)
            DA = D * A[None, :]
            DAS = DA @ S
            K = S - f / (2 * np.pi) * DAS if m == "IEF-PCM" else S - f / (4 * np.pi) * (DAS + DAS.T)
            R = -f * (I - DA / (2 * np.pi))
        else:
            raise ValueError(f"unknown PCM model {self.method}")
        self.S, self.D, self.K, self.R, self.f_eps = S, D, K, R, f

    def _v3c(self):
        if not hasattr(self, "_int3c"):
            from pyscf import df, gto
            fm = gto.fakemol_for_charges(self.coords, expnt=self.zeta ** 2)
            self._int3c = df.incore.aux_e2(self.mol, fm, intor="int3c2e", aosym="s1")    # (n, n, ngrid)
        return self._int3c

    def reaction(self, P):
        """Polarization energy and Fock contribution for the spin-summed scalar AO density P (n x n)."""
        V3 = self._v3c()
        v = self.v_nuc - np.einsum("ijL,ji->L", V3, np.real(P), optimize=True)
        q = np.linalg.solve(self.K, self.R @ v)
        qt = self.R.T @ np.linalg.solve(self.K.T, v)
        qs = 0.5 * (q + qt)
        self.q, self.v = qs, v
        return 0.5 * float(qs @ v), -np.einsum("ijL,L->ij", V3, qs, optimize=True)

    # interface used by catrina.scf_native.NativeSCF(environment=...)
    def __call__(self, P):
        return self.reaction(P)
