# CATRINA engine, part p07_dhf_x2c: DHF / X2C
# Executed by catrina/engine/core.py into the namespace of catrina.engine.core (original lines 5301-5342 of the single-file engine); not a module of its own. Edit it as part of core.
from __future__ import annotations

# -----------------------------------------------------------------------------
# DHF / X2C
# -----------------------------------------------------------------------------


def _run_mf_once(mf, label, args, dm0=None, damp=0.0, level_shift=0.0):
    """Run one PySCF SCF kernel with the configured tolerance, DIIS, damping and level shift.

    Returns (mean-field object, converged flag, energy).
    """
    mf.conv_tol=args.scf_tol; mf.max_cycle=args.scf_max_cycle
    if hasattr(mf,'diis_space'): mf.diis_space=max(int(mf.diis_space),12)
    if hasattr(mf,'damp'): mf.damp=damp
    if hasattr(mf,'diis_start_cycle'): mf.diis_start_cycle=2
    if hasattr(mf,'level_shift'): mf.level_shift=level_shift
    e = mf.kernel(dm0=dm0) if dm0 is not None else mf.kernel()
    return mf, bool(mf.converged), e


def _dhf_time_reversal_residual(mol, dm):
    """Relative time-reversal defect for a 4c DHF density."""
    dm = np.asarray(dm)
    try:
        td = dhf_mod.time_reversal_matrix(mol, dm)
        return float(np.linalg.norm(dm - td) / max(1.0, np.linalg.norm(dm)))
    except Exception:
        return float("nan")


def _symmetrize_dhf_time_reversal(mol, dm):
    """Project a 4c density onto the time-reversal-even subspace."""
    td = dhf_mod.time_reversal_matrix(mol, np.asarray(dm))
    out = 0.5 * (np.asarray(dm) + td)
    return 0.5 * (out + out.conj().T)


def _dhf_electron_error(mf, dm):
    """|Tr(D S) - N_electrons| for a 4c density (electron-count certificate)."""
    s = mf.get_ovlp()
    return float(abs(np.einsum('ij,ji->', dm, s).real - mf.mol.nelectron))
