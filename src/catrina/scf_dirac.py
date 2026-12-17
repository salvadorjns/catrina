"""CATRINA's own four-component Dirac-Hartree-Fock and Dirac-Kohn-Sham SCF (Dirac-Coulomb Hamiltonian).

Basis: large-component Gaussian spinors chi^L and restricted-kinetically-balanced small-component spinors
chi^S = (sigma . p) chi^L (normalization absorbed in the metric). In this basis (Dyall & Faegri 2007)

    h = [[ V,  T ],              S = [[ S_LL,       0         ],
         [ T,  W/(4c^2) - T ]],       [ 0,    T/(2c^2)        ]],

with T = <sigma.p sigma.p>/2, V = <V_nuc>, W = <(sigma.p) V_nuc (sigma.p)>. The Dirac-Coulomb two-electron
operator gives J and K from the (LL|LL), (SS|LL) and (SS|SS) integral classes (libcint), the last two scaled by
1/(4c^2) and 1/(16c^4) through the S metric convention. The Fock equation F C = S C e has n_2c negative-energy
(positronic) solutions below -2c^2; the electrons occupy the lowest positive-energy solutions (no-pair
aufbau). The DKS exchange-correlation potential is the collinear functional of the four-component density and
the magnetization along z (PySCF RNumInt, libxc), as in most four-component Kohn-Sham programs
(Saue & Helgaker 2002, Belpassi et al. 2008).

Energy: E = Tr(hD) + 1/2 Tr(JD) - a_x/2 Tr(KD) + E_xc + E_nn with a_x = 1 for DHF and the hybrid fraction
for DKS.
"""
from __future__ import annotations

import numpy as np

from catrina.scf_native import _DIIS


class DiracSCF:
    def __init__(self, mol, xc=None, conv=1e-10, conv_grad=1e-7, max_iter=100, with_ssss=True, grid_level=3,
                 level_shift=None, nuclear_model=None, interaction="coulomb", two_electron="exact", cd_tau=1e-9,
                 store_path=None,
                 log=None):
        self.mol, self.xc = mol, xc
        self.nuclear_model = nuclear_model           # catrina.nuclear_qed.NuclearModel (Fermi, Uehling) or None
        self.interaction = interaction.lower()
        # two-electron Coulomb part: exact libcint contraction, or pivoted Cholesky vectors of the 4c spinor pair
        # space kept in an HDF5 store and contracted chunk by chunk (catrina.integral_store)
        self.two_electron, self.store = two_electron.lower(), None
        if self.two_electron == "cd":
            import os
            import tempfile
            from catrina import integrals_lowrank as _lr
            from catrina.integral_store import IntegralStore
            V, info = _lr.spinor_cholesky(mol, cd_tau, small=with_ssss)
            path = store_path or os.path.join(tempfile.mkdtemp(prefix="catrina_cd_"), "dirac_cholesky.h5")
            IntegralStore.create(path, mol, V, "spinor4c", info).close()
            del V
            self.store = IntegralStore(path, "r")
            self.store.check(mol)
            self.cd_info = info
        elif self.two_electron != "exact":
            raise ValueError("two_electron must be exact or cd")
        if self.interaction not in ("coulomb", "gaunt", "breit"):
            raise ValueError("interaction must be coulomb, gaunt or breit")
        self.conv, self.conv_grad, self.max_iter = conv, conv_grad, max_iter
        # optional virtual level shift (applied while the gradient is above 1e-4)
        self.level_shift = 0.0 if level_shift is None else float(level_shift)
        self.with_ssss = with_ssss
        self.log = log or (lambda s: None)
        self.ax = 1.0
        if xc:
            from pyscf.dft import r_numint, gen_grid
            self.ni = r_numint.RNumInt()
            omega, alpha, hyb = self.ni.rsh_and_hybrid_coeff(xc, spin=mol.spin)
            if omega != 0:
                raise NotImplementedError("range-separated functionals are not supported by the 4c DKS")
            self.ax = float(hyb)
            self.grids = gen_grid.Grids(mol)
            self.grids.level = grid_level
            self.grids.build()

    def matrices(self):
        from pyscf import lib
        mol = self.mol
        c = lib.param.LIGHT_SPEED
        n2c = mol.nao_2c()
        t = mol.intor_symmetric("int1e_spsp_spinor") * 0.5
        if self.nuclear_model is None:
            v = mol.intor_symmetric("int1e_nuc_spinor")
            w = mol.intor_symmetric("int1e_spnucsp_spinor")
        else:
            v, w = self.nuclear_model.matrices(spinor=True)
        s = mol.intor_symmetric("int1e_ovlp_spinor")
        h = np.zeros((2 * n2c, 2 * n2c), complex)
        b = None
        if self.nuclear_model is not None and getattr(self.nuclear_model, "magnetic", False):
            b = self.nuclear_model.magnetic_ls(spinor=True)          # QED magnetic form factor (large-small)
        tls = t if b is None else t + b
        h[:n2c, :n2c] = v; h[:n2c, n2c:] = tls; h[n2c:, :n2c] = tls.conj().T; h[n2c:, n2c:] = w * (0.25 / c ** 2) - t
        S = np.zeros_like(h)
        S[:n2c, :n2c] = s; S[n2c:, n2c:] = t * (0.5 / c ** 2)
        return h, S, n2c

    def _veff(self, dm):
        from pyscf.scf import dhf
        if self.store is not None:
            J, K = self.store.jk_4c(dm)
        else:
            J, K = dhf.get_jk_coulomb(self.mol, dm, hermi=1, coulomb_allow="SSSS" if self.with_ssss else "SSLL")
        if self.interaction != "coulomb":
            # Gaunt (-alpha1.alpha2/r12) or full Breit (gauge term included) through the LS|LS and LS|SL
            # integral classes (libcint); in DKS its exchange part is scaled like the Coulomb exchange
            jg, kg = dhf._call_veff_gaunt_breit(self.mol, dm, 1, None, self.interaction == "breit")
            J = J + jg
            K = K + kg
        exc, vxc = 0.0, 0.0
        if self.xc:
            n, exc, vxc = self.ni.r_vxc(self.mol, self.grids, self.xc, dm, hermi=1)
        return J, K, float(exc), vxc

    def kernel(self, dm0=None):
        from pyscf.scf import dhf
        mol = self.mol
        h, S, n2c = self.matrices()
        nelec = mol.nelectron
        w, U = np.linalg.eigh(S)
        keep = w > 1e-12
        X = U[:, keep] / np.sqrt(w[keep])
        dm = dhf.init_guess_by_minao(mol) if dm0 is None else dm0
        diis = _DIIS()
        enuc = float(mol.energy_nuc())
        e_old, conv, hist = None, False, []
        from pyscf import lib
        c2 = 2.0 * lib.param.LIGHT_SPEED ** 2       # positronic solutions lie below -2c^2
        # the number of negative-energy solutions is fixed by the basis (one per small-component function that
        # survives the metric): counted once on the bare Dirac matrix, then the electrons always occupy
        # solutions n_neg ... n_neg + N - 1 (no-pair aufbau that cannot fall into the positronic continuum)
        # = the number of small-component functions that survive the metric (the RKB basis has exactly one
        # negative-energy solution per small-component function; counting eigenvalues below -2c^2 fails when a
        # very steep basis puts a few positronic solutions above -2c^2)
        n_neg = int(np.sum(np.linalg.eigvalsh(S[n2c:, n2c:]) > 1e-12))
        if n_neg + int(np.sum(np.linalg.eigvalsh(S[:n2c, :n2c]) > 1e-12)) != int(np.sum(keep)):
            n_neg = int(np.sum(np.linalg.eigvalsh(X.conj().T @ h @ X) < -c2))
        for it in range(1, self.max_iter + 1):
            J, K, exc, vxc = self._veff(dm)
            F = h + J - self.ax * K + vxc
            e1 = float(np.einsum("ij,ji->", h, dm).real)
            ej = 0.5 * float(np.einsum("ij,ji->", J, dm).real)
            ek = -0.5 * self.ax * float(np.einsum("ij,ji->", K, dm).real)
            etot = e1 + ej + ek + exc + enuc
            err = X.conj().T @ (F @ dm @ S - S @ dm @ F) @ X
            g = float(np.abs(err).max())
            de = None if e_old is None else etot - e_old
            hist.append({"iteration": it, "energy": etot, "dE": de, "max_gradient": g})
            self.log(f"native 4c {'DKS ' + self.xc if self.xc else 'DHF'} it {it:3d} E = {etot:.12f} |g| = {g:.2e}")
            if de is not None and abs(de) < self.conv and g < self.conv_grad:
                conv = True
                break
            if e_old is not None and etot > e_old + 1.0:
                diis = _DIIS()                               # extrapolation went astray: restart the subspace
            e_old = etot
            Fd = diis(F, err) if it > 1 else F
            if self.level_shift and g > 1e-4:
                Fd = Fd + self.level_shift * (S - S @ dm @ S)      # raises the unoccupied levels only
            e, c = np.linalg.eigh(X.conj().T @ Fd @ X)
            C = X @ c
            occ = slice(n_neg, n_neg + nelec)                # electronic (positive-energy) solutions
            dm = C[:, occ] @ C[:, occ].conj().T
        e, c = np.linalg.eigh(X.conj().T @ F @ X)
        C = X @ c
        self.e_tot, self.converged, self.iterations, self.history = etot, conv, len(hist), hist
        self.mo_energy, self.mo_coeff, self.dm = e, C, dm
        self.n_negative_energy = n_neg
        self.energy_terms = {"one_electron": e1, "coulomb": ej, "exchange": ek, "xc": exc, "nuclear_repulsion": enuc}
        return etot
