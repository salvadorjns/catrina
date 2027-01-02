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


def _visscher_ssss(mol, dm, S, n2c):
    """Classical Coulomb energy of the atomic small-component Mulliken charges (PySCF's form of Visscher's
    correction: the model charges here come from the molecule, not from atomic calculations)."""
    from pyscf import gto
    q = []
    for p0, p1 in mol.aoslice_2c_by_atom()[:, 2:] + n2c:
        q.append(float(np.einsum("ij,ji->", S[n2c:, p0:p1], dm[p0:p1, n2c:]).real))
    return float(gto.classical_coulomb_energy(mol, np.array(q)))


class DiracSCF:
    def __init__(self, mol, xc=None, conv=1e-10, conv_grad=1e-7, max_iter=100, with_ssss=True, grid_level=3,
                 level_shift=None, nuclear_model=None, interaction="coulomb", two_electron="exact", cd_tau=1e-9,
                 store_path=None, auxbasis=None,
                 log=None):
        self.mol, self.xc = mol, xc
        # average-of-configuration occupation (atoms of amfX2C): the N-th electronic level and every level within
        # 1e-4 Eh of it share the electrons left over, so the density stays spherical; None = integer aufbau
        self.average_of_configuration = False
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
            V, info = _lr.spinor_cholesky(mol, cd_tau, small=(with_ssss is True or with_ssss == 'full'))
            path = store_path or os.path.join(tempfile.mkdtemp(prefix="catrina_cd_"), "dirac_cholesky.h5")
            IntegralStore.create(path, mol, V, "spinor4c", info).close()
            del V
            self.store = IntegralStore(path, "r")
            self.store.check(mol)
            self.cd_info = info
        self.dfobj = None
        if self.two_electron == "df":
            # density fitting of the Dirac-Coulomb interaction (PySCF's DF4C: (P|LL) and (P|SS) three-index
            # integrals, (LS|LS) through them, kept in memory or on disk by PySCF's own memory rule). AuH/x2c-SVPall:
            # 2 min against 45 min for the exact integral-direct DHF, total energy 0.3 mEh off with the
            # even-tempered auxiliary basis
            from pyscf import df as _df
            if not (auxbasis and str(auxbasis).lower() not in ("auto", "default", "none")):
                # even-tempered fitting set generated from the orbital basis (any element, no fitted set needed)
                auxbasis = _df.make_auxbasis(mol)
            try:
                if mol.cart or __import__("os").environ.get("CATRINA_DF4C_SPINOR") == "1":
                    self.dfobj = make_df4c(mol, auxbasis, log=log)
                else:                                  # real spin-structured storage (3.2 x smaller), same J/K
                    self.dfobj = SpinFreeDF4C(mol, auxbasis, log=log)
            except _ScratchFull as exc:
                # neither memory nor scratch disk holds the fitted integrals: the exact integral-direct route
                (log or print)(f"  --eri df: {exc}; falling back to exact integral-direct J/K")
                self.two_electron, self.dfobj = "exact", None
            if with_ssss not in (True, "full"):
                (log or (lambda s: None))("  --eri df: the (SS|SS) class comes with the fitted (P|SS) integrals; "
                                          "--ssss is not used")
        elif self.two_electron != "exact" and self.two_electron != "cd":
            raise ValueError("two_electron must be exact, cd or df")
        if self.interaction not in ("coulomb", "gaunt", "breit"):
            raise ValueError("interaction must be coulomb, gaunt or breit")
        self.conv, self.conv_grad, self.max_iter = conv, conv_grad, max_iter
        # optional virtual level shift (applied while the gradient is above 1e-4)
        self.level_shift = 0.0 if level_shift is None else float(level_shift)
        # (SS|SS) integrals: True = all of them; "visscher" = omitted with Visscher's point-charge energy
        # correction; False/"none" = omitted (SSLL level). The (SS|SS) class is ~70 % of a Dirac-Coulomb build.
        mode = {True: "full", False: "none"}.get(with_ssss, str(with_ssss).lower())
        if mode not in ("full", "visscher", "none"):
            raise ValueError("with_ssss: True, False, 'visscher' or 'none'")
        self.with_ssss = mode == "full"
        self.ssss_approx = mode
        self.gradient_stalled = None
        self.log = log or (lambda s: None)
        self.ax = 1.0
        self.omega, self.ax_lr = 0.0, 0.0
        if xc:
            from pyscf.dft import r_numint, gen_grid
            self.ni = r_numint.RNumInt()
            omega, alpha, hyb = self.ni.rsh_and_hybrid_coeff(xc, spin=mol.spin)
            # range separation, as PySCF's (G)KS: exchange = hyb K + (alpha - hyb) K_lr(omega), K_lr with the
            # erf(omega r12)/r12 Dirac-Coulomb integrals (libcint range-separated spinor integrals); the Gaunt/Breit
            # exchange keeps the global factor hyb
            self.ax = float(hyb)
            self.omega = float(omega)
            self.ax_lr = float(alpha - hyb) if omega != 0 else 0.0
            if self.omega != 0 and self.store is not None:
                raise NotImplementedError("range-separated functionals with --eri cd in the 4c DKS")
            if self.ni.libxc.is_nlc(xc) if hasattr(self.ni.libxc, "is_nlc") else False:
                raise NotImplementedError("VV10 nonlocal correlation (B97M-V, wB97X-V, wB97M-V, ...) is not available "
                                          "in the 4c DKS")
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

    def _screening(self):
        """Schwarz screening of the LLLL, SSLL, SSSS (and Gaunt/Breit LSLS, LSSL) integral classes, as PySCF's
        DHF builds it (libcvhf q_cond/dm_cond, tolerance 1e-13): the same J and K to ~1e-12, three times faster
        for Coulomb and twice for Gaunt/Breit (measured). Built once per SCF."""
        if getattr(self, "_opts", None) is None:
            from pyscf.scf import dhf
            m = dhf.DHF(self.mol)
            m.direct_scf_tol = 1e-13
            m.with_gaunt = self.interaction != "coulomb"
            m.with_breit = self.interaction == "breit"
            o = m.init_direct_scf(self.mol)
            self._opts = (tuple(o[:3]), (o[3], o[4]) if len(o) > 4 and o[3] is not None else None)
        return self._opts

    def _jk(self, dm, interaction=None):
        """J and K of the two-electron interaction (Coulomb, + Gaunt or Breit) for a 4c density; linear in dm."""
        from pyscf.scf import dhf
        interaction = interaction or self.interaction
        coul, gb = self._screening() if (self.store is None and self.dfobj is None) else ((None, None, None), None)
        if self.dfobj is not None:
            fjk = sfdf4c_jk if isinstance(self.dfobj, SpinFreeDF4C) else df4c_jk
            mix, cache = getattr(self, "_mix", None), getattr(self, "_jk_cache", None)
            if mix is not None and dm is mix[0] and cache is not None and cache[0] is mix[4]:
                # damped density a D_new + b D_prev: J and K are linear, and those of D_prev are at hand; the
                # fitted exchange costs n^2 r with r the rank of the density, which damping would double
                Jn, Kn = fjk(self.dfobj, mix[2], hermi=1)
                J, K = mix[1] * Jn + mix[3] * cache[1], mix[1] * Kn + mix[3] * cache[2]
            else:
                J, K = fjk(self.dfobj, dm, hermi=1)
            self._jk_cache = (dm, J, K)
        elif self.store is not None:
            J, K = self.store.jk_4c(dm)
        else:
            J, K = dhf.get_jk_coulomb(self.mol, dm, 1, "SSSS" if self.with_ssss else "SSLL", *coul)
        if interaction != "coulomb":
            # Gaunt (-alpha1.alpha2/r12) or full Breit (gauge term included) through the LS|LS and LS|SL
            # integral classes (libcint); in DKS its exchange part is scaled like the Coulomb exchange
            jg, kg = dhf._call_veff_gaunt_breit(self.mol, dm, 1, gb, interaction == "breit")
            J = J + jg
            K = K + kg
        return J, K

    def _k_lr(self, dm):
        """Long-range exchange K[erf(omega r12)/r12] of the Dirac-Coulomb operator (full build)."""
        from pyscf.scf import dhf
        _, K = dhf.get_jk_coulomb(self.mol, dm, 1, "SSSS" if self.with_ssss else "SSLL", omega=self.omega)
        return K

    def _xc(self, dm):
        if not self.xc:
            return 0.0, 0.0
        n, exc, vxc = self.ni.r_vxc(self.mol, self.grids, self.xc, dm, hermi=1)
        return float(exc), vxc

    def _veff(self, dm):
        J, K = self._jk(dm)
        exc, vxc = self._xc(dm)
        return J, K, float(exc), vxc

    def _density(self, C, e, n_neg, nelec):
        mom = getattr(self, "_mom", None)
        if mom is not None and not self.average_of_configuration:
            # initial maximum overlap (Barca, Gilbert & Gill, J. Chem. Theory Comput. 14, 1501 (2018)): the
            # electronic solutions with the largest projection on the reference occupied space
            ref, S = mom
            p = np.sum(np.abs(ref.conj().T @ S @ C[:, n_neg:]) ** 2, axis=0)
            pick = n_neg + np.sort(np.argsort(-p)[:nelec])
            Co = C[:, pick]
            self._occ_last = Co
            return Co @ Co.conj().T
        if not self.average_of_configuration:
            Co = C[:, n_neg:n_neg + nelec]
            self._occ_last = Co
            return Co @ Co.conj().T
        ee = e[n_neg:]
        ef = ee[nelec - 1]
        low = int(np.sum(ee < ef - 1e-4))
        deg = int(np.sum(np.abs(ee - ef) <= 1e-4))
        occ = np.zeros(low + deg)
        occ[:low] = 1.0
        occ[low:] = (nelec - low) / deg
        Co = C[:, n_neg:n_neg + low + deg]
        return (Co * occ) @ Co.conj().T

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
        # Gaunt/Breit cost 7 and 80 times a Dirac-Coulomb Fock build (measured, ethane cc-pVDZ): as DIRAC does,
        # the SCF first converges with the Coulomb interaction (to |g| < 1e-4) and then switches the full
        # interaction on; the converged state is the same (every convergence test uses the full Hamiltonian).
        # Incremental Fock build (Almlof, Faegri & Korsell 1982; Haser & Ahlrichs 1989): J, K are linear in D,
        # so J(D_n) = J(D_{n-1}) + J(D_n - D_{n-1}); the density-difference screening skips ever more integrals
        # as the SCF converges. A full build every 8 iterations, at the switch, and to confirm convergence.
        import os as _os
        staged = self.interaction != "coulomb" and _os.environ.get("CATRINA_DHF_STAGED", "1") != "0"
        incremental = self.store is None and self.dfobj is None and \
            _os.environ.get("CATRINA_INCREMENTAL_FOCK", "1") != "0"
        stage = "coulomb" if staged else self.interaction
        # Lagged Gaunt/Breit: their matrices are small corrections; once switched on they are rebuilt only when
        # the density moved by more than 1e-4 (max element) since the last build, and always at the current
        # density before convergence is accepted, so the converged state is exactly the full-interaction one.
        JK_prev = dm_prev = None
        JKb = dm_b = None
        n_inc = 0
        n_resets, e_best, rescue, shift_prev, rescue_shift = 0, float("inf"), False, None, False
        self.rescue = None
        self._mom, self._occ_last, best_occ = None, None, None
        self.stage_log = []
        self.n_gaunt_breit_builds = 0
        for it in range(1, self.max_iter + 1):
            full = (JK_prev is None or not incremental or n_inc >= 8)
            if full:
                J, K = self._jk(dm, "coulomb")
                n_inc = 0
            else:
                dJ, dK = self._jk(dm - dm_prev, "coulomb")
                J, K = JK_prev[0] + dJ, JK_prev[1] + dK
                n_inc += 1
            JK_prev, dm_prev = (J, K), dm
            fresh_b = True
            if stage != "coulomb":
                if JKb is None or float(np.abs(dm - dm_b).max()) > 1e-4:
                    from pyscf.scf import dhf as _dhf
                    _gb = self._screening()[1] if self.store is None else None
                    JKb = _dhf._call_veff_gaunt_breit(self.mol, dm, 1, _gb, stage == "breit")
                    dm_b = dm
                    self.n_gaunt_breit_builds += 1
                else:
                    fresh_b = dm_b is dm
                J, K = J + JKb[0], K + JKb[1]
            exc, vxc = self._xc(dm)
            F = h + J - self.ax * K + vxc
            e1 = float(np.einsum("ij,ji->", h, dm).real)
            ej = 0.5 * float(np.einsum("ij,ji->", J, dm).real)
            ek = -0.5 * self.ax * float(np.einsum("ij,ji->", K, dm).real)
            if self.omega != 0 and self.ax_lr != 0:
                Klr = self._k_lr(dm)
                F = F - self.ax_lr * Klr
                ek -= 0.5 * self.ax_lr * float(np.einsum("ij,ji->", Klr, dm).real)
            etot = e1 + ej + ek + exc + enuc
            err = X.conj().T @ (F @ dm @ S - S @ dm @ F) @ X
            g = float(np.abs(err).max())
            de = None if e_old is None else etot - e_old
            hist.append({"iteration": it, "energy": etot, "dE": de, "max_gradient": g})
            self.log(f"native 4c {'DKS ' + self.xc if self.xc else 'DHF'} it {it:3d} E = {etot:.12f} |g| = {g:.2e}")
            if stage != self.interaction and (g < 1e-4 or it >= self.max_iter // 2):
                stage = self.interaction
                self.stage_log.append({"iteration": it, "switched_to": stage, "max_gradient": g})
                self.log(f"native 4c: Coulomb stage converged to |g| = {g:.1e}; the {stage.capitalize()} interaction is "
                         f"switched on from the next iteration")
                diis = _DIIS()
                JK_prev = None                      # full build with the full interaction
                JKb = None
                e_old = None
                Fd = F
                e, c = np.linalg.eigh(X.conj().T @ Fd @ X)
                C = X @ c
                occ = slice(n_neg, n_neg + nelec)
                dm = self._density(C, e, n_neg, nelec)
                continue
            # stalled gradient: an open-shell Kramers-unrestricted state (e.g. the 5s1 of Ag) or a stretched bond
            # (CO + 2.8 A: |g| ~ 7e-6, E moving by < 1e-8 per iteration from DIIS noise) can sit at a point where
            # the energy no longer changes (|dE| < max(conv, 1e-8) for 10 iterations) and the gradient stays put
            # just above conv_grad (DIIS noise floor). It is accepted when the gradient is below 100 conv_grad
            # (1e-5 by default, PySCF's own sqrt(conv_tol) criterion) and has not dropped by 10 % in 10 iterations;
            # the run records it. CATRINA_SCF_STRICT=1 keeps iterating to max_iter instead.
            stalled = False
            # numerical floor: 6 iterations without energy change or 10 % progress of the gradient (an iteration of
            # UO2++/dyall-v2z costs a minute; the floor there is 1.95e-7 against the requested 1e-7)
            if (de is not None and len(hist) > 7 and g < 100 * self.conv_grad
                    and _os.environ.get("CATRINA_SCF_STRICT", "0") != "1"
                    and all(h_["dE"] is not None and abs(h_["dE"]) < max(self.conv, 1e-8) for h_ in hist[-6:])
                    and min(h_["max_gradient"] for h_ in hist[-6:]) > 0.9 * hist[-7]["max_gradient"]):
                stalled = True
            if de is not None and (abs(de) < self.conv or stalled) and (g < self.conv_grad or stalled):
                if not full or not fresh_b:
                    JK_prev = None                  # confirm with full builds at this density before accepting
                    JKb = None if not fresh_b else JKb
                    n_inc = 99
                    e_old = etot
                    continue
                conv = True
                if g >= self.conv_grad:
                    self.gradient_stalled = g
                    hist[-1]["gradient_stalled"] = True
                    self.log(f"native 4c: energy converged (|dE| < {max(self.conv, 1e-8):.0e} for 6 iterations); the gradient "
                             f"stalled at {g:.2e} (> {self.conv_grad:.0e}, < {100 * self.conv_grad:.0e}): accepted")
                break
            if e_old is not None and etot > e_old + 1.0:
                diis = _DIIS()                               # extrapolation went astray: restart the subspace
                n_resets += 1
            if it > 1:                  # the guess density is not an SCF iterate (its energy can be far too low)
                if etot < e_best and getattr(self, "_occ_last", None) is not None:
                    best_occ = self._occ_last
                e_best = min(e_best, etot)
            # occupation flipping (YbF: 4f14 6s1 and 4f13 6s2 alternating every iteration, 13 Eh apart, for 80
            # iterations with shift and damping): 12 iterations into the rescue the occupations are frozen by
            # maximum overlap with the lowest-energy iterate so far, with plain DIIS
            if (rescue and self._mom is None and it >= self.rescue["from_iteration"] + 12 and g > 1e-2
                    and best_occ is not None and _os.environ.get("CATRINA_SCF_MOM", "1") != "0"):
                self._mom = (best_occ, S)
                self.rescue["mom_from_iteration"] = it
                rescue_shift = False
                diis = _DIIS()
                self.log(f"native 4c: occupations still flip (|g| = {g:.1e}); maximum overlap with the lowest-energy "
                         f"iterate (E = {e_best:.6f}) from now on")
            # oscillating SCF (stretched bonds: CO and N2 at R_e + 0.8 ... 2.8 A cycled with period 5 between
            # -92 and -109 Eh for 200 iterations): level shift and density damping without extrapolation until the
            # gradient is below 5e-2, then DIIS with the shift until 1e-3, then plain DIIS (ORCA's SlowConv idea)
            if (not rescue and _os.environ.get("CATRINA_SCF_RESCUE", "1") != "0" and it >= 6 and g > 1e-2
                    and (n_resets >= 1 or etot > e_best + 0.5)):
                rescue = rescue_shift = True
                self.rescue = {"from_iteration": it}
                self.log(f"native 4c: the SCF oscillates (|g| = {g:.1e}, E {etot - e_best:+.2f} Eh above the lowest "
                         f"so far): level shift and density damping until |g| < 5e-2, DIIS with the shift until "
                         f"1e-3, then DIIS alone")
                diis = _DIIS()
            e_old = etot
            slow = rescue and g > 5e-2 and self._mom is None
            if rescue_shift and g < 1e-3:
                rescue_shift = False         # off for good: switching it on and off again restarts the oscillation
            shift = self.level_shift if g > 1e-4 else 0.0
            if rescue_shift:
                shift = max(shift, 1.0 if n_resets >= 4 else 0.5)
            if shift != shift_prev:
                diis = _DIIS()      # Fock matrices with another shift do not belong in the same DIIS subspace
                shift_prev = shift
            Fd = F if (it == 1 or slow) else diis(F, err)
            if shift:
                Fd = Fd + shift * (S - S @ dm @ S)          # raises the unoccupied levels only
            e, c = np.linalg.eigh(X.conj().T @ Fd @ X)
            C = X @ c
            occ = slice(n_neg, n_neg + nelec)                # electronic (positive-energy) solutions
            dm_new = self._density(C, e, n_neg, nelec)
            if slow:
                dm_prev = dm
                dm = 0.6 * dm_new + 0.4 * dm_prev
                self._mix = (dm, 0.6, dm_new, 0.4, dm_prev)
            else:
                dm = dm_new
                self._mix = None
        e, c = np.linalg.eigh(X.conj().T @ F @ X)
        C = X @ c
        self.e_tot, self.converged, self.iterations, self.history = etot, conv, len(hist), hist
        self.mo_energy, self.mo_coeff, self.dm = e, C, dm
        self.n_negative_energy = n_neg
        self.energy_terms = {"one_electron": e1, "coulomb": ej, "exchange": ek, "xc": exc, "nuclear_repulsion": enuc}
        if not self.with_ssss and self.ssss_approx == "visscher":
            # Visscher's correction for the omitted (SS|SS) class (Theor. Chem. Acc. 98, 68 (1997)): the
            # small-component charge of every atom (Mulliken, as PySCF) interacting classically
            ev = _visscher_ssss(mol, dm, S, n2c)
            self.energy_terms["ssss_visscher"] = ev
            etot = etot + ev
            self.e_tot = etot
        return etot


def open_shell_guess(mol, log=None):
    """Spin-polarized four-component starting density for an open shell (2S != 0).

    The no-pair aufbau from a spin-free guess (minao) fills the lowest spinors in Kramers pairs, so an even-electron
    triplet such as O2 or CH2 converged to the closed-shell-like determinant (O2/cc-pVDZ: 47 mEh above the high-spin
    state; X2C-GHF found the triplet). Here the large-large block is the converged nonrelativistic UHF density
    (M_S = S) carried to the spinor basis with PySCF's sph2spinor map, D_LL = U^+ D_so U, and the small-component
    blocks start at zero; the Kramers-unrestricted SCF then keeps the magnetization."""
    import numpy as np
    from pyscf import scf
    if int(getattr(mol, "spin", 0)) == 0:
        return None
    mf = scf.UHF(mol)
    mf.verbose = 0
    mf.kernel()
    da, db = mf.make_rdm1()
    nao = mol.nao_nr()
    ca, cb = mol.sph2spinor_coeff()
    U = np.vstack([ca, cb])                                   # (2 nao, n2c): spin orbitals <- spinors
    Dso = np.zeros((2 * nao, 2 * nao))
    Dso[:nao, :nao], Dso[nao:, nao:] = da, db
    Dll = U.conj().T @ Dso @ U
    n2c = Dll.shape[0]
    dm = np.zeros((2 * n2c, 2 * n2c), complex)
    dm[:n2c, :n2c] = Dll
    if log:
        log(f"4c open-shell guess: nonrelativistic UHF density (E = {mf.e_tot:.8f}, <S^2> = "
            f"{mf.spin_square()[0]:.4f}) in the large-component spinor basis")
    return dm


class _ScratchFull(RuntimeError):
    pass


def _remove_on_signal(paths):
    """Scratch files are removed at exit and on SIGTERM/SIGHUP (a killed run left 750 MB files behind)."""
    import atexit
    import os
    import signal
    import sys

    def clean(*_):
        for p in paths:
            try:
                os.path.exists(p) and os.remove(p)
            except OSError:
                pass
    atexit.register(clean)
    for sig in (signal.SIGTERM, signal.SIGHUP):
        try:
            old = signal.getsignal(sig)

            def handler(signum, frame, old=old):
                clean()
                if callable(old):
                    old(signum, frame)
                sys.exit(128 + signum)
            signal.signal(sig, handler)
        except (ValueError, OSError):            # not the main thread
            pass


def make_df4c(mol, auxbasis, max_memory_mb=None, log=None):
    """Density-fitting object for the Dirac-Coulomb J/K (PySCF's DF4C interface: loop() over (P|LL), (P|SS)
    blocks). PySCF builds DF4C in memory only (NotImplementedError beyond it); here the three-index integrals
    are built in blocks of shells of the first AO index and stored on disk (HDF5 in the run's scratch folder)
    when they do not fit in memory: memory per block, not per molecule."""
    import os
    import tempfile
    import h5py
    import scipy.linalg
    from pyscf import df as _df, gto, lib
    from pyscf.df import addons
    dfo = _df.DF4C(mol)
    dfo.auxbasis = auxbasis
    auxmol = addons.make_auxmol(mol, auxbasis)
    n2c = mol.nao_2c()
    naux = auxmol.nao_nr()
    npair = n2c * (n2c + 1) // 2
    budget = float(max_memory_mb or (dfo.max_memory - lib.current_memory()[0]) * .8)
    need = npair * naux * 16 * 2 / 1e6
    if need * 3 < budget:
        dfo.build()
        return dfo
    (log or (lambda s: None))(f"  DF4C: {naux} fitting functions, {need / 1e3:.1f} GB of three-index integrals -> "
                              f"built in blocks onto disk")
    j2c = auxmol.intor("int2c2e_sph", hermi=1)
    try:
        low = scipy.linalg.cholesky(j2c, lower=True)
        metric = ("chol", low)
    except scipy.linalg.LinAlgError:
        w, v = scipy.linalg.eigh(j2c)
        keep = w > 1e-7
        metric = ("eig", (v[:, keep] / np.sqrt(w[keep])).conj().T)
    naux_eff = naux if metric[0] == "chol" else metric[1].shape[0]
    atm, bas, env = gto.mole.conc_env(mol._atm, mol._bas, mol._env, auxmol._atm, auxmol._bas, auxmol._env)
    ao_loc1 = mol.ao_loc_2c()
    ao_loc2 = auxmol.ao_loc_nr()
    ao_loc = np.append(ao_loc1, ao_loc2[1:] + ao_loc1[-1])
    scratch = os.environ.get("PYSCF_TMPDIR") or tempfile.gettempdir()
    import shutil
    free_mb = shutil.disk_usage(scratch).free / 1e6
    if need > 0.8 * free_mb:
        raise _ScratchFull(f"{need / 1e3:.1f} GB of fitted integrals, {free_mb / 1e3:.1f} GB free in {scratch}")
    paths = []
    _remove_on_signal(paths)
    blk_mb = max(64.0, 0.25 * budget)
    for name, intor in (("ll", "int3c2e_spinor"), ("ss", "int3c2e_spsp1_spinor")):
        fd, path = tempfile.mkstemp(prefix=f"catrina_df4c_{name}_", suffix=".h5", dir=scratch)
        os.close(fd)
        paths.append(path)
        with h5py.File(path, "w") as f:
            dset = f.create_dataset(dfo._dataname, (naux_eff, npair), dtype=np.complex128)
            i0 = 0
            while i0 < mol.nbas:
                i1 = i0 + 1
                while i1 < mol.nbas:
                    a1 = ao_loc1[i1 + 1]
                    rows = a1 * (a1 + 1) // 2 - ao_loc1[i0] * (ao_loc1[i0] + 1) // 2
                    if rows * naux * 16 * 3 / 1e6 > blk_mb:
                        break
                    i1 += 1
                j3c = gto.moleintor.getints3c(intor, atm, bas, env, (i0, i1, 0, i1, mol.nbas, mol.nbas + auxmol.nbas),
                                              1, "s2ij", ao_loc=ao_loc).reshape(-1, naux)
                p0 = ao_loc1[i0] * (ao_loc1[i0] + 1) // 2
                p1 = p0 + j3c.shape[0]
                if metric[0] == "chol":
                    blk = scipy.linalg.solve_triangular(metric[1], j3c.T, lower=True)
                else:
                    blk = metric[1] @ j3c.T
                dset[:, p0:p1] = blk
                del j3c, blk
                i0 = i1
    dfo.auxmol = auxmol
    dfo._cderi = tuple(paths)
    return dfo


def df4c_jk(dfobj, dm, hermi=1, max_block_mb=None):
    """Density-fitted Dirac-Coulomb J and K for a Hermitian four-component density, with exchange built from
    the density's factor D = L diag(w) L^H (rank r, about the number of electrons) instead of the full matrix:
    K_XY = sum_P (B_P^X L_X) diag(w) (B_P^Y L_Y)^H, cost naux n^2 r instead of PySCF's three naux n^3 products
    (r_get_jk). Same conventions as pyscf.df.df_jk.r_get_jk (SS blocks scaled by 1/(2c)); non-Hermitian
    densities go to PySCF."""
    from pyscf import lib
    from pyscf.df import df_jk
    dm = np.asarray(dm)
    if hermi != 1 or dm.ndim != 2:
        return df_jk.r_get_jk(dfobj, dm, hermi=hermi)
    mol = dfobj.mol
    n2c = mol.nao_2c()
    c1 = .5 / lib.param.LIGHT_SPEED
    d = np.asarray(dm, dtype=np.complex128).copy()
    d[:n2c, n2c:] *= c1
    d[n2c:, :n2c] *= c1
    d[n2c:, n2c:] *= c1 ** 2
    d = .5 * (d + d.conj().T)
    w, U = np.linalg.eigh(d)
    keep = np.abs(w) > 1e-12 * max(1.0, np.abs(w).max())
    w, U = w[keep], U[:, keep]
    LL, LS = np.ascontiguousarray(U[:n2c]), np.ascontiguousarray(U[n2c:])
    dll, dss = d[:n2c, :n2c], d[n2c:, n2c:]
    vj = np.zeros((2 * n2c, 2 * n2c), np.complex128)
    vk = np.zeros_like(vj)
    r = LL.shape[1]
    budget = float(max_block_mb or max(200.0, 0.2 * (dfobj.max_memory - lib.current_memory()[0])))
    blk = max(1, int(budget * 1e6 / (16 * (n2c * n2c + 4 * n2c * r))))
    for erill, eriss in dfobj.loop(blksize=blk):
        for k0 in range(0, erill.shape[0], blk):
            el, es = erill[k0:k0 + blk], eriss[k0:k0 + blk]
            Bl = lib.unpack_tril(el, 1)
            Bs = lib.unpack_tril(es, 1)
            rho = np.einsum("pij,ji->p", Bl, dll) + np.einsum("pij,ji->p", Bs, dss)
            vj[:n2c, :n2c] += lib.unpack_tril(rho @ el, 1)
            vj[n2c:, n2c:] += lib.unpack_tril(rho @ es, 1)
            XL = Bl @ LL                                     # (p, n, r)
            XS = Bs @ LS
            del Bl, Bs
            XLw = XL * w
            XSw = XS * w
            XL2 = XL.transpose(1, 0, 2).reshape(n2c, -1)
            XS2 = XS.transpose(1, 0, 2).reshape(n2c, -1)
            XLw2 = XLw.transpose(1, 0, 2).reshape(n2c, -1)
            XSw2 = XSw.transpose(1, 0, 2).reshape(n2c, -1)
            vk[:n2c, :n2c] += XLw2 @ XL2.conj().T
            vk[:n2c, n2c:] += XLw2 @ XS2.conj().T
            vk[n2c:, n2c:] += XSw2 @ XS2.conj().T
    vj[n2c:, n2c:] *= c1 ** 2
    vk[:n2c, n2c:] *= c1
    vk[n2c:, n2c:] *= c1 ** 2
    vk[n2c:, :n2c] = vk[:n2c, n2c:].conj().T
    return vj, vk


# ---------------------------------------------------------------------------------------------------------------
# Spin-structured density fitting of the Dirac-Coulomb interaction: real integrals, 3.2 times less storage
class SpinFreeDF4C:
    """Fitted Dirac-Coulomb three-index integrals stored as REAL spin-free and spin-dependent parts.

    In the spin-orbital basis chi_mu |sigma> (spinors phi_p = sum T[sigma mu, p] chi_mu |sigma>, T unitary for
    spherical functions) the large-component and small-component (sigma.p chi) pair densities are

        B^L_P = I (x) (mu nu|P),     B^S_P = I (x) (p mu . p nu|P) + i sum_k sigma_k (x) (p mu x p nu|P)_k

    (int3c2e_sph, int3c2e_pvp1_sph, int3c2e_pvxp1_sph; checked against int3c2e_spinor and
    int3c2e_spsp1_spinor to 1e-14). The spinor integrals are T^H B T. Five real packed sets of naux x nao(nao+1)/2
    (the first two symmetric, the p x p ones antisymmetric) replace two complex sets of naux x n2c(n2c+1)/2:
    5 x 8 / (2 x 16 x 4) = 1/3.2 of the memory or disk (UO2++/dyall-v2z: 3.6 instead of 11.6 GB), and the
    products are real x complex."""

    def __init__(self, mol, auxbasis, max_memory_mb=None, log=None):
        import os
        import shutil
        import tempfile
        import scipy.linalg
        from pyscf import gto, lib
        from pyscf.df import addons
        log = log or (lambda s: None)
        self.mol = mol
        self.auxmol = auxmol = addons.make_auxmol(mol, auxbasis)
        nao = self.nao = mol.nao_nr()
        naux = auxmol.nao_nr()
        npair = nao * (nao + 1) // 2
        ca, cb = mol.sph2spinor_coeff()
        self.T = np.vstack([ca, cb])
        self.max_memory = float(max_memory_mb or mol.max_memory)
        j2c = auxmol.intor("int2c2e_sph", hermi=1)
        try:
            low = scipy.linalg.cholesky(j2c, lower=True)
            fit = lambda x: scipy.linalg.solve_triangular(low, x, lower=True)      # noqa: E731
            self.naux = naux
        except scipy.linalg.LinAlgError:
            w, v = scipy.linalg.eigh(j2c)
            keep = w > 1e-7
            M = (v[:, keep] / np.sqrt(w[keep])).T
            fit = lambda x: M @ x                                                  # noqa: E731
            self.naux = int(keep.sum())
        need = 5 * self.naux * npair * 8 / 1e6
        budget = float(max_memory_mb or (mol.max_memory - lib.current_memory()[0]) * .8)
        self.in_core = need < 0.6 * budget
        self.need_mb = need
        atm, bas, env = gto.mole.conc_env(mol._atm, mol._bas, mol._env, auxmol._atm, auxmol._bas, auxmol._env)
        ao_loc1 = mol.ao_loc_nr()
        ao_loc = np.append(ao_loc1, auxmol.ao_loc_nr()[1:] + ao_loc1[-1])
        self.paths = []
        if self.in_core:
            self.data = np.empty((5, self.naux, npair))
        else:
            import h5py
            scratch = os.environ.get("PYSCF_TMPDIR") or tempfile.gettempdir()
            free_mb = shutil.disk_usage(scratch).free / 1e6
            if need > 0.8 * free_mb:
                raise _ScratchFull(f"{need / 1e3:.1f} GB of fitted integrals, {free_mb / 1e3:.1f} GB free in {scratch}")
            fd, path = tempfile.mkstemp(prefix="catrina_sfdf4c_", suffix=".h5", dir=scratch)
            os.close(fd)
            self.paths.append(path)
            _remove_on_signal(self.paths)
            self._h5 = h5py.File(path, "w")
            self.data = self._h5.create_dataset("cderi", (5, self.naux, npair), dtype=np.float64)
        log(f"  DF4C (spin-structured, real): {self.naux} fitting functions, {need / 1e3:.2f} GB "
            f"({'in memory' if self.in_core else 'on disk'})")
        blk_mb = max(64.0, 0.15 * budget)
        i0 = 0
        while i0 < mol.nbas:
            i1 = i0 + 1
            while i1 < mol.nbas:
                a1 = ao_loc1[i1 + 1]
                rows = a1 * (a1 + 1) // 2 - ao_loc1[i0] * (ao_loc1[i0] + 1) // 2
                if rows * naux * 8 * 4 / 1e6 > blk_mb:
                    break
                i1 += 1
            p0 = ao_loc1[i0] * (ao_loc1[i0] + 1) // 2
            shl = (i0, i1, 0, i1, mol.nbas, mol.nbas + auxmol.nbas)
            k = 0
            for intor, comp in (("int3c2e_sph", 1), ("int3c2e_pvp1_sph", 1), ("int3c2e_pvxp1_sph", 3)):
                j3 = gto.moleintor.getints3c(intor, atm, bas, env, shl, comp, "s2ij", ao_loc=ao_loc)
                j3 = j3.reshape(comp, -1, naux)
                for c in range(comp):
                    blk = fit(j3[c].T)
                    self.data[k, :, p0:p0 + blk.shape[1]] = blk
                    k += 1
                del j3
            i0 = i1
        if not self.in_core:
            self._h5.flush()

    def loop(self, blk):
        for p0 in range(0, self.naux, blk):
            yield np.asarray(self.data[:, p0:p0 + blk, :])

    def close(self):
        import os
        if getattr(self, "_h5", None) is not None:
            self._h5.close()
            self._h5 = None
        for p in self.paths:
            if os.path.exists(p):
                os.remove(p)


def _rmm(A, L):
    """Real (p, n, n) times complex (n, r), as two real GEMMs of (p n, n) x (n, r)."""
    p, n, _ = A.shape
    A2 = A.reshape(p * n, n)
    out = np.empty((p * n, L.shape[1]), complex)
    out.real = A2 @ L.real
    out.imag = A2 @ L.imag
    return out.reshape(p, n, L.shape[1])


def _herk_acc(K, Y, sign):
    """K += sign * Y Y^H with ZHERK (half the flops of a GEMM), the full Hermitian matrix."""
    from scipy.linalg import blas
    if Y.shape[1] == 0:
        return
    C = blas.zherk(1.0, Y, lower=0)
    C = np.triu(C) + np.triu(C, 1).conj().T
    K += sign * C


def sfdf4c_jk(sfo, dm, hermi=1, max_block_mb=None):
    """Dirac-Coulomb J and K from SpinFreeDF4C, in the spin-orbital basis (J and K transformed back with T):
    the same conventions and results as df4c_jk (SS scaled by 1/(2c)), exchange from the factor of the
    density."""
    from pyscf import lib
    mol, T, nao = sfo.mol, sfo.T, sfo.nao
    n2c = mol.nao_2c()
    c1 = .5 / lib.param.LIGHT_SPEED
    d = np.asarray(dm, dtype=np.complex128).copy()
    d[:n2c, n2c:] *= c1
    d[n2c:, :n2c] *= c1
    d[n2c:, n2c:] *= c1 ** 2
    d = .5 * (d + d.conj().T)
    w, U = np.linalg.eigh(d)
    keep = np.abs(w) > 1e-12 * max(1.0, np.abs(w).max())
    w, U = w[keep], U[:, keep]
    r = len(w)
    GL, GS = T @ U[:n2c], T @ U[n2c:]                          # spin-orbital factors (2 nao, r)
    dL = T @ d[:n2c, :n2c] @ T.conj().T
    dS = T @ d[n2c:, n2c:] @ T.conj().T
    a, b = slice(0, nao), slice(nao, 2 * nao)
    sL = (dL[a, a] + dL[b, b]).real                             # spin-free parts (the symmetric real parts count)
    sS = (dS[a, a] + dS[b, b]).real
    # sum_{st} (sigma_k)_{st} dS^{ts}: x = dS^{ba} + dS^{ab}, y = -i dS^{ba} + i dS^{ab}, z = dS^{aa} - dS^{bb}
    M = [dS[b, a] + dS[a, b], -1j * dS[b, a] + 1j * dS[a, b], dS[a, a] - dS[b, b]]
    JL = np.zeros((nao, nao))
    JS0 = np.zeros((nao, nao))
    JSk = np.zeros((3, nao, nao))
    KLL = np.zeros((2 * nao, 2 * nao), complex)
    KLS = np.zeros_like(KLL)
    KSS = np.zeros_like(KLL)
    budget = float(max_block_mb or max(200.0, 0.2 * (sfo.max_memory - lib.current_memory()[0])))
    blk = max(1, int(budget * 1e6 / (8 * 5 * nao * nao + 16 * 8 * nao * r)))
    for raw in sfo.loop(blk):
        p = raw.shape[1]
        A = lib.unpack_tril(raw[0].reshape(p, -1), 1)
        Bp = lib.unpack_tril(raw[1].reshape(p, -1), 1)
        Bx = [lib.unpack_tril(raw[2 + k].reshape(p, -1), 2) for k in range(3)]
        rho = np.einsum("pij,ji->p", A, sL) + np.einsum("pij,ji->p", Bp, sS)
        rho = rho + sum(np.real(1j * np.einsum("pij,ji->p", Bx[k], M[k])) for k in range(3))
        JL += np.einsum("p,pij->ij", rho, A)
        JS0 += np.einsum("p,pij->ij", rho, Bp)
        for k in range(3):
            JSk[k] += np.einsum("p,pij->ij", rho, Bx[k])
        XL = np.concatenate([_rmm(A, GL[a]), _rmm(A, GL[b])], axis=1)          # (p, 2 nao, r)
        Pa, Pb = _rmm(Bp, GS[a]), _rmm(Bp, GS[b])
        Xa_, Xb_ = _rmm(Bx[0], GS[a]), _rmm(Bx[0], GS[b])
        Ya, Yb = _rmm(Bx[1], GS[a]), _rmm(Bx[1], GS[b])
        Za, Zb = _rmm(Bx[2], GS[a]), _rmm(Bx[2], GS[b])
        top = Pa + 1j * (Za + Xb_ - 1j * Yb)
        bot = Pb + 1j * (Xa_ + 1j * Ya - Zb)
        XS = np.concatenate([top, bot], axis=1)
        del A, Bp, Bx, Pa, Pb, Xa_, Xb_, Ya, Yb, Za, Zb, top, bot
        XL2 = XL.transpose(1, 0, 2).reshape(2 * nao, -1)
        XS2 = XS.transpose(1, 0, 2).reshape(2 * nao, -1)
        wl = np.tile(w, p)
        KLS += (XL2 * wl) @ XS2.conj().T
        pos, neg = wl > 0, wl < 0
        sq = np.sqrt(np.abs(wl))
        for X2, Kacc in ((XL2, KLL), (XS2, KSS)):
            Y = X2 * sq
            if neg.any():
                _herk_acc(Kacc, np.ascontiguousarray(Y[:, pos]), 1.0)
                _herk_acc(Kacc, np.ascontiguousarray(Y[:, neg]), -1.0)
            else:
                _herk_acc(Kacc, Y, 1.0)
        del XL, XS, XL2, XS2
    sg = [np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.array([[1, 0], [0, -1]])]
    JLg = np.kron(np.eye(2), JL)
    JSg = np.kron(np.eye(2), JS0) + 1j * sum(np.kron(sg[k], JSk[k]) for k in range(3))
    Th = T.conj().T
    vj = np.zeros((2 * n2c, 2 * n2c), complex)
    vk = np.zeros_like(vj)
    vj[:n2c, :n2c] = Th @ JLg @ T
    vj[n2c:, n2c:] = Th @ JSg @ T * c1 ** 2
    vk[:n2c, :n2c] = Th @ KLL @ T
    vk[:n2c, n2c:] = Th @ KLS @ T * c1
    vk[n2c:, n2c:] = Th @ KSS @ T * c1 ** 2
    vk[n2c:, :n2c] = vk[:n2c, n2c:].conj().T
    return vj, vk
