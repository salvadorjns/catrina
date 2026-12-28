# CATRINA engine, part p09_dhf_x2c: DHF / X2C
# Executed by catrina/engine/core.py into the namespace of catrina.engine.core (original lines 5651-5805 of the single-file engine); not a module of its own. Edit it as part of core.
from __future__ import annotations



def _dhf_no_pair_soscf(mf, label, conv_tol, conv_tol_grad, max_cycle, max_batches=3, hessian="coulomb"):
    """Second-order (augmented-Hessian) SCF restricted to the no-pair rotation space.

    PySCF's Newton solver for DHF uses the full orbital Hessian, whose occupied ->
    negative-energy block has eigenvalues near -2c^2; an energy minimiser in that space
    collapses into the negative-energy continuum.  This solver keeps only the rotations
    occupied -> positive-energy virtuals (diagonal Fock element > -c^2), i.e. it
    minimises the energy inside the no-pair (electronic) space, where the DHF
    stationary point is a true minimum.  Used as the last rung of the open-shell
    ladder, for flat energy surfaces on which DIIS creeps.

    hessian='coulomb' (default) evaluates the orbital-Hessian products with the
    Dirac-Coulomb two-electron response while the gradient and the energy use the full
    DCB Fock matrix: a quasi-Newton method whose fixed point and convergence test are
    exactly those of the DCB problem (the gradient is exact), at a fraction of the cost
    of the Gaunt/Breit response (the Breit term changes the Hessian by ~1e-3 relative and
    never its sign; same argument as for the stability analysis).
    Returns (converged, e_tot).
    """
    from pyscf.soscf import newton_ah as _nah
    c2 = float(lib.param.LIGHT_SPEED) ** 2

    def _mask(mo, occ, fock_ao):
        f_mo = np.einsum("pi,pq,qi->i", mo.conj(), fock_ao, mo).real
        vir = occ == 0
        nocc = int(np.count_nonzero(occ > 0))
        return np.repeat(f_mo[vir] > -c2, nocc)

    class _NoPairSOSCF(_nah._SecondOrderDHF):
        def gen_g_hop(self, mo, occ, fock_ao=None, h1e=None, **kw):
            if fock_ao is None:
                fock_ao = self.get_fock(dm=self.make_rdm1(mo, occ))
            g, h_op, hdiag = _nah.gen_g_hop_dhf(self, mo, occ, fock_ao, h1e)
            keep = _mask(mo, occ, fock_ao)
            self._no_pair_keep = keep

            def h_op_np(x):
                full = np.zeros(keep.size, dtype=np.result_type(x, g))
                full[keep] = x
                if str(hessian).lower() != "coulomb":
                    return h_op(full)[keep]
                flags = (getattr(self, "with_gaunt", False), getattr(self, "with_breit", False))
                self.with_gaunt = False
                self.with_breit = False
                try:
                    return h_op(full)[keep]
                finally:
                    self.with_gaunt, self.with_breit = flags
            return g[keep], h_op_np, hdiag[keep]

        def get_grad(self, mo, occ, fock_ao=None):
            if fock_ao is None:
                fock_ao = self.get_fock(dm=self.make_rdm1(mo, occ))
            g = super().get_grad(mo, occ, fock_ao)
            return g[_mask(mo, occ, fock_ao)]

        def update_rotate_matrix(self, dx, mo_occ, u0=1, mo_coeff=None):
            keep = self._no_pair_keep
            full = np.zeros(keep.size, dtype=dx.dtype)
            full[keep] = dx
            return _nah._SecondOrderDHF.update_rotate_matrix(self, full, mo_occ, u0, mo_coeff)

    so = lib.set_class(_NoPairSOSCF(mf), (_NoPairSOSCF, mf.__class__))
    so.conv_tol = float(conv_tol)
    so.conv_tol_grad = float(conv_tol_grad)
    so.max_cycle = int(max_cycle)
    so.level_shift = 0.0
    so.damp = 0.0
    so.verbose = 0
    so.kernel(mf.mo_coeff, mf.mo_occ)
    # Continue while the energy still drops (slow but steady progress on a very flat
    # open-shell surface, e.g. a 3d atom), at most max_batches batches in total.
    e_prev = float(np.real(so.e_tot))
    for _batch in range(max(0, int(max_batches) - 1)):
        if so.converged:
            break
        so.kernel(so.mo_coeff, so.mo_occ)
        e_now = float(np.real(so.e_tot))
        log(f"{label} no-pair second-order SCF batch {_batch + 2}: E={e_now:.10f} (dE={e_now - e_prev:.3e})", "STATE")
        if e_prev - e_now < 1.0e-6:
            break
        e_prev = e_now
    log(f"{label} no-pair second-order SCF: converged={bool(so.converged)} E={float(np.real(so.e_tot)):.10f}",
        "OK" if so.converged else "WARN")
    if not so.converged:
        return False, float(np.real(so.e_tot))
    # The second-order step optimises only electronic rotations; the electron-positron
    # rotations are made stationary by Fock diagonalisation.  A short unshifted DIIS
    # polish certifies the full DHF stationarity condition [F, D] = 0.  The polish keeps
    # the occupation of the second-order solution by maximum overlap (MOM, Gilbert,
    # Besley and Gill, J. Phys. Chem. A 112, 13164 (2008)): an aufbau occupation could
    # move a non-aufbau open-shell state back to a higher one.
    mf.mo_coeff, mf.mo_energy, mf.mo_occ = so.mo_coeff, so.mo_energy, so.mo_occ
    dm = np.asarray(mf.make_rdm1(mf.mo_coeff, mf.mo_occ), complex)
    ref_occ = np.asarray(so.mo_coeff)[:, np.asarray(so.mo_occ) > 0]
    s1e = mf.get_ovlp()
    nocc = ref_occ.shape[1]
    c2 = float(lib.param.LIGHT_SPEED) ** 2

    def _mom_occ(mo_energy=None, mo_coeff=None):
        ov = np.sum(np.abs(ref_occ.conj().T @ s1e @ np.asarray(mo_coeff)) ** 2, axis=0)
        ov = np.where(np.asarray(mo_energy) > -c2, ov, -1.0)     # never occupy the Dirac sea
        occ = np.zeros(len(mo_energy))
        occ[np.argsort(-ov)[:nocc]] = 1.0
        return occ

    saved_get_occ = mf.get_occ
    mf.get_occ = _mom_occ
    try:
        mf.max_cycle = 40
        conv, e_tot, mo_e, mo_c, mo_o = scf_hf.kernel(mf, float(conv_tol), float(conv_tol_grad), False,
                                                      dm0=dm, conv_check=False)
    finally:
        mf.get_occ = saved_get_occ
    mf.mo_energy, mf.mo_coeff, mf.mo_occ = np.asarray(mo_e), np.asarray(mo_c), np.asarray(mo_o)
    mf.e_tot = float(np.real(e_tot))
    log(f"{label} DIIS(MOM) polish after second-order SCF: converged={bool(conv)} E={mf.e_tot:.10f}",
        "OK" if conv else "WARN")
    return bool(conv), mf.e_tot


class _QTAIMStopRequested(Exception):
    """Raised to end a run cleanly after a stage requested with --stop-after."""


class _SCFStagnation(Exception):
    """Raised from an SCF callback when DIIS stops making progress."""


def _scf_stagnation_monitor(window, factor):
    """SCF callback that stops a DIIS run whose orbital gradient stagnates.

    DIIS either converges (|g| falls geometrically) or wanders (oscillating swaps of
    near-degenerate open-shell spinors, creeping on a flat surface).  When the best
    |g| has not improved by the factor ``factor`` during ``window`` cycles, the run is
    stopped and the next, better suited rung (second-order SCF) starts from the last
    iterate; no cycles are spent waiting for a fixed iteration limit.
    """
    state = {"best": np.inf, "best_cycle": 0, "env": None, "stopped": False, "cycles": 0}

    def cb(envs):
        g = float(envs.get("norm_gorb", np.inf))
        c = int(envs.get("cycle", 0))
        state["cycles"] = c + 1
        state["env"] = {k: envs.get(k) for k in ("mo_coeff", "mo_occ", "mo_energy", "dm", "e_tot")}
        if np.isfinite(g) and g < float(factor) * state["best"]:
            state["best"], state["best_cycle"] = g, c
        elif c - state["best_cycle"] >= int(window):
            state["stopped"] = True
            raise _SCFStagnation(f"|g| stagnated at {state['best']:.3e} since cycle {state['best_cycle']}")
    return cb, state
