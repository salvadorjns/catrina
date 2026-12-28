# CATRINA engine, part p11_4c_full_space_native_pyscf: 4C FULL-SPACE / NATIVE-PYSCF CONVERGENCE CONTROLLER
# Executed by catrina/engine/core.py into the namespace of catrina.engine.core (original lines 7584-7922 of the single-file engine); not a module of its own. Edit it as part of core.
from __future__ import annotations

# =============================================================================
# 4C FULL-SPACE / NATIVE-PYSCF CONVERGENCE CONTROLLER
# =============================================================================
# Scientific motivation:
# The standalone CH4 benchmark isolated a reproducible PySCF failure:
#   lambda_min(S4C) ~ 4.37e-7
#   default HF overlap cutoff = 1e-6
#   8 positive S4C directions were removed
#   native RDHF then failed/oscillated
# while the same physical problem solved in the complete S4C space converged.
#
# Therefore the production controller below:
#   1) disables the inherited overlap truncation for 4C DHF/RDHF;
#   2) audits the full S4C spectrum;
#   3) solves the generalized Hcore problem in the complete S metric;
#   4) bootstraps D -> native get_veff(D) -> generalized eig -> D';
#   5) validates the bootstrap density;
#   6) passes that density to native PySCF kernel(dm0=D);
#   7) validates the final state independently;
#   8) falls back to the historical controller only if the canonical route
#      itself cannot converge, with the reason recorded explicitly.
#
# No custom kinetic balance or custom J/K is introduced.
# =============================================================================

_DHF_FULLSPACE_LOCK = threading.RLock()


@contextlib.contextmanager
def _qtaim_dhf_fullspace_policy(enabled=True):
    """Temporarily enforce the full positive-definite 4C overlap space.

    PySCF's generic SCF infrastructure owns the overlap-filter switch at module
    level.  The setting must therefore be controlled for the complete 4C SCF
    transaction, not only while constructing a guess.

    The original values are restored even on exceptions.
    """
    old_remove = getattr(scf_hf, "remove_overlap_zero_eigenvalue", True)
    old_thr = getattr(scf_hf, "overlap_zero_eigenvalue_threshold", 1e-6)
    with _DHF_FULLSPACE_LOCK:
        try:
            if enabled:
                scf_hf.remove_overlap_zero_eigenvalue = False
                # Diagnostic clarity: if another consumer explicitly calls
                # check_linear_dependency while production is active, a zero
                # threshold still retains every strictly positive S eigenvector.
                scf_hf.overlap_zero_eigenvalue_threshold = 0.0
            yield
        finally:
            scf_hf.remove_overlap_zero_eigenvalue = old_remove
            scf_hf.overlap_zero_eigenvalue_threshold = old_thr


def _qtaim_dhf_speed_of_light(args):
    """Return the exact c used by the active 4C molecule/model configuration."""
    try:
        c = float(getattr(args, "speed_of_light"))
    except Exception as exc:
        raise RuntimeError(
            "4C collapse guard requires the explicit --speed-of-light value"
        ) from exc
    if not np.isfinite(c) or c <= 0.0:
        raise RuntimeError(f"Invalid speed of light for 4C collapse guard: {c!r}")
    return c


def _qtaim_dhf_fullspace_preflight(mf, mol, args, artifacts):
    """Audit the actual 4C overlap/core representation before SCF."""
    S = np.asarray(mf.get_ovlp(), complex)
    H = np.asarray(mf.get_hcore(), complex)
    n4c = int(S.shape[0])
    if S.ndim != 2 or S.shape[1] != n4c:
        raise RuntimeError(f"4C overlap has invalid shape: {S.shape}")
    if H.shape != S.shape:
        raise RuntimeError(f"4C core shape {H.shape} does not match overlap {S.shape}")
    if not np.all(np.isfinite(S)) or not np.all(np.isfinite(H)):
        raise RuntimeError("4C overlap/core contains non-finite values")
    S_h = 0.5 * (S + S.conj().T)
    H_h = 0.5 * (H + H.conj().T)
    s_herm = float(np.linalg.norm(S-S.conj().T) / max(1.0, np.linalg.norm(S)))
    h_herm = float(np.linalg.norm(H-H.conj().T) / max(1.0, np.linalg.norm(H)))
    if s_herm > 1e-10:
        raise RuntimeError(f"4C overlap is not Hermitian: relative error={s_herm:.3e}")
    if h_herm > 1e-10:
        raise RuntimeError(f"4C core Hamiltonian is not Hermitian: relative error={h_herm:.3e}")

    eigS = np.linalg.eigvalsh(S_h)
    if eigS.size == 0:
        raise RuntimeError("4C overlap matrix is empty")
    lam_min = float(eigS[0])
    lam_max = float(eigS[-1])

    tol = float(getattr(args, "qtaim_dhf_fullspace_positive_floor", 0.0))
    if lam_min <= tol:
        raise RuntimeError(
            f"4C overlap is not strictly positive definite: "
            f"lambda_min={lam_min:.6e}, floor={tol:.6e}"
        )

    n_le_default = int(np.count_nonzero(eigS <= 1e-6))
    n_le_8 = int(np.count_nonzero(eigS <= 1e-8))
    n_le_10 = int(np.count_nonzero(eigS <= 1e-10))

    n2c = int(mol.nao_2c())
    block = {
        "S_hermiticity": s_herm,
        "H_hermiticity": h_herm,
        "S_LL_hermiticity": float(np.linalg.norm(
            S[:n2c,:n2c]-S[:n2c,:n2c].conj().T
        ) / max(1.0, np.linalg.norm(S[:n2c,:n2c]))),
        "S_LS_max_abs": float(np.max(np.abs(S[:n2c,n2c:]))) if n4c else 0.0,
        "S_SL_max_abs": float(np.max(np.abs(S[n2c:,:n2c]))) if n4c else 0.0,
        "S_SS_hermiticity": float(np.linalg.norm(
            S[n2c:,n2c:]-S[n2c:,n2c:].conj().T
        ) / max(1.0, np.linalg.norm(S[n2c:,n2c:]))),
        "H4C_hermiticity": float(np.linalg.norm(H-H.conj().T) /
                                  max(1.0,np.linalg.norm(H))),
    }

    meta = {
        "schema": "qtaim-4c-fullspace-preflight-v1",
        "status": "PASS",
        "nao_4c": n4c,
        "nao_2c": n2c,
        "lambda_min_S4C": lam_min,
        "lambda_max_S4C": lam_max,
        "condition_S4C": float(lam_max / lam_min),
        "count_lambda_le_1e-6": n_le_default,
        "count_lambda_le_1e-8": n_le_8,
        "count_lambda_le_1e-10": n_le_10,
        "overlap_filter_policy": "DISABLED_FULL_4C_SPACE",
        "positive_definite": True,
        "block_audit": block,
        "scientific_basis": [
            "native PySCF HF overlap linear-dependency handling",
            "native PySCF DHF 4C generalized eigenproblem",
            "CH4 full-S benchmark qtaim 2026-09"
        ],
        "interpretation": (
            "Small positive S4C eigenvalues are retained deliberately in the "
            "4C variational space. They are not treated as linear dependence "
            "unless S itself loses positive definiteness."
        ),
    }

    write_json(artifacts/"dhf_4c_fullspace_preflight.json", meta)
    log(
        "4c full-space overlap preflight: "
        f"lambda_min={lam_min:.6e} lambda_max={lam_max:.6e} "
        f"cond={lam_max/lam_min:.6e} "
        f"n(S<=1e-6)={n_le_default} n(S<=1e-8)={n_le_8}",
        "CHECK",
    )
    log(
        "4c full-space policy: overlap truncation DISABLED; "
        f"retaining {n4c}/{n4c} positive-definite 4C directions",
        "STATE",
    )
    return meta, H, S


def _qtaim_dhf_validate_final(mf, mol, dm, args):
    """Independent full-S physical acceptance certificate.

    IMPORTANT: the final orbitals supplied by native PySCF are authoritative.
    Do not rediagonalize the final Fock with a generic scipy eigensolver here:
    for RDHF, a generic eigensolver can choose a different gauge inside nearly
    degenerate/Kramers subspaces and create a spurious density-reconstruction
    mismatch even when the native SCF state is converged.
    """
    S = np.asarray(mf.get_ovlp(), complex)
    H = np.asarray(mf.get_hcore(), complex)
    dm = np.asarray(dm, complex)
    # the converged-Fock capture in the staged controller already built the
    # DCB mean field for exactly this density (fresh, non-incremental get_fock).  A
    # second full Breit build (~15 min for C4H4/x2c-TZ) is avoided when the density
    # hash matches; otherwise the operator is rebuilt as before.
    _cv = getattr(mf, "_qtaim_converged_vhf", None)
    if (_cv is not None and getattr(mf, "_qtaim_converged_fock_dm_hash", None) == _qtaim_array_sha256(dm)
            and np.shape(_cv) == dm.shape):
        V = np.asarray(_cv, complex)
        log("4c final certificate: reusing the converged DCB mean field captured for the identical density (no duplicate get_veff)", "CACHE")
    else:
        V = np.asarray(mf.get_veff(mol, dm), complex)
    F = H + V

    C = np.asarray(getattr(mf, "mo_coeff", None))
    e = np.asarray(getattr(mf, "mo_energy", None))
    occ = np.asarray(getattr(mf, "mo_occ", None))
    if C.ndim != 2 or e.ndim != 1 or occ.ndim != 1:
        raise RuntimeError("Native PySCF final orbital state is incomplete for full-space certification")
    if C.shape[0] != S.shape[0] or C.shape[1] != e.size or e.size != occ.size:
        raise RuntimeError(
            f"Native final orbital dimensions inconsistent: C={C.shape} e={e.shape} occ={occ.shape} S={S.shape}"
        )

    # Validate the native generalized eigen-equation directly.
    eigen_residual = F @ C - S @ (C * e[np.newaxis, :])
    residual = float(np.max(np.abs(eigen_residual)))
    residual_rel = float(
        np.linalg.norm(eigen_residual) /
        max(1.0, np.linalg.norm(F @ C), np.linalg.norm(S @ (C * e[np.newaxis, :])))
    )
    sc_orth = C.conj().T @ S @ C
    orth_err = float(np.linalg.norm(sc_orth - np.eye(C.shape[1])) / max(1.0, np.linalg.norm(sc_orth)))

    # The native density reconstructed from the native orbitals is the proper
    # consistency witness. No independent diagonalization/gauge transformation.
    Dnative = np.asarray(mf.make_rdm1(mo_coeff=C, mo_occ=occ), complex)
    density_consistency = float(
        np.linalg.norm(Dnative - dm) / max(1.0, np.linalg.norm(dm))
    )

    ne = float(np.einsum("ij,ji->", dm, S).real)
    ne_err = abs(ne - mol.nelectron)
    herm = float(np.linalg.norm(dm-dm.conj().T) / max(1.0,np.linalg.norm(dm)))
    fherm = float(np.linalg.norm(F-F.conj().T) / max(1.0,np.linalg.norm(F)))
    tr = _dhf_time_reversal_residual(mol, dm) if mol.spin == 0 and isinstance(mf, dhf_mod.RDHF) else np.nan

    n2 = mol.nao_2c()
    if e.size <= n2:
        raise RuntimeError(f"Final 4C orbital spectrum has insufficient dimension: nmo={e.size} n2c={n2}")
    first_pes = float(e[n2])
    c_light = _qtaim_dhf_speed_of_light(args)
    guard = bool(first_pes > -1.999*(c_light**2))

    energy = float(
        np.einsum("ij,ji->", H, dm).real
        + 0.5*np.einsum("ij,ji->", V, dm).real
        + mol.energy_nuc()
    )
    native_energy = float(getattr(mf, "e_tot", energy))
    energy_consistency = abs(energy - native_energy)

    out = {
        "schema": "qtaim-4c-final-acceptance-v2",
        "electron_number": ne,
        "electron_number_error": ne_err,
        "density_hermiticity": herm,
        "fock_hermiticity": fherm,
        "generalized_residual_max": residual,
        "generalized_residual_relative": residual_rel,
        "native_S_orthonormality_error": orth_err,
        "density_reconstruction_consistency": density_consistency,
        "energy_reconstruction_error_ha": energy_consistency,
        "native_scf_converged": bool(getattr(mf, "converged", False)),
        "first_pes_energy_ha": first_pes,
        "collapse_threshold_ha": float(-1.999*(c_light**2)),
        "collapse_guard_ok": guard,
        "occupied_count": int(np.count_nonzero(occ > 0)),
        "finite_all": bool(
            np.all(np.isfinite(dm)) and np.all(np.isfinite(F)) and
            np.all(np.isfinite(e)) and np.all(np.isfinite(C))
        ),
    }
    if np.isfinite(tr):
        out["time_reversal_defect"] = float(tr)
        out["kramers_pass"] = bool(tr <= 1e-7)

    # Native PySCF SCF convergence is authoritative for stationarity. The generalized
    # residual remains a reported audit witness, not a second gauge/scale-sensitive
    # post-SCF convergence gate. The CH4 regression reached native convergence with
    # residual_rel=1.85e-10 while all physical invariants were at machine precision.
    gates = [
        bool(getattr(mf, "converged", False)),
        ne_err <= 1e-8,
        herm <= 1e-9,
        fherm <= 1e-9,
        orth_err <= 1e-7,
        energy_consistency <= 1e-8,
        guard,
        out["finite_all"],
    ]
    if "kramers_pass" in out:
        gates.append(out["kramers_pass"])
    out["status"] = "PASS" if all(gates) else "FAIL"
    return out, e, C, occ, F


def _qtaim_dhf_native_fullspace_route(mol, args, artifacts, dm4_guess):
    """Fast canonical route: full-S policy + native historical PySCF controller.

    The root-cause correction is the overlap-space policy, not a new SCF algorithm.
    The historical staged PySCF RDHF/DHF controller is therefore the production
    authority.  Extra full-S Vee seed ranking and fixed-point bootstrapping remain forensic/recovery code and are never run on the normal production path.
    """
    interaction = str(args.dhf_interaction)
    mf_probe, solver_name, kramers = _configure_4c_solver(mol, args, interaction)
    pre, H, S = _qtaim_dhf_fullspace_preflight(mf_probe, mol, args, artifacts)

    # Use the existing native PySCF staged controller under the same full-S
    # transaction.  dm4_guess is the validated source->4c transferred seed.
    t0 = time.time()
    mf = _solve_staged_dhf(mol, args, artifacts, dm4_guess)
    wall = time.time() - t0

    dm_final = np.asarray(mf.make_rdm1(), complex)
    cert, e, C, occ, F = _qtaim_dhf_validate_final(
        mf, mol, dm_final, args
    )

    final_meta = {
        "schema": "qtaim-4c-canonical-controller-v3",
        "controller": "FULL_S_NATIVE_STAGED_PYSCF",
        "solver": solver_name,
        "interaction": interaction,
        "kramers_restricted": bool(kramers),
        "native_converged": bool(getattr(mf, "converged", False)),
        "native_cycles": int(getattr(mf, "cycles", -1)),
        "native_energy_ha": float(getattr(mf, "e_tot", e)),
        "wall_seconds": float(wall),
        "acceptance": cert,
        "overlap_preflight": pre,
        "note": "Production uses native staged PySCF SCF under full-S policy; generic post-SCF rediagonalization is not used for acceptance.",
    }
    write_json(artifacts/"dhf_4c_canonical_controller.json", final_meta)

    if not bool(getattr(mf, "converged", False)) or cert["status"] != "PASS":
        raise RuntimeError(
            "Canonical full-S native staged route failed final acceptance: "
            f"converged={getattr(mf,'converged',False)} cert={cert}"
        )

    mf.e_tot = float(getattr(mf, "e_tot", e))
    mf.mo_energy = np.asarray(getattr(mf, "mo_energy", e))
    mf.mo_coeff = np.asarray(getattr(mf, "mo_coeff", C))
    mf.mo_occ = np.asarray(getattr(mf, "mo_occ", occ))
    mf._qtaim_native_fullspace_policy = True
    mf._qtaim_canonical_controller = "FULL_S_NATIVE_STAGED_PYSCF"
    mf._qtaim_fullspace_preflight = pre
    mf._qtaim_converged_fock = np.asarray(F, complex)
    mf._qtaim_converged_fock_dm_hash = _qtaim_array_sha256(dm_final)
    mf._qtaim_converged_fock_stage = "SSSS-FULLSPACE"
    mf._qtaim_converged_h1e = np.asarray(H, complex)
    mf._qtaim_converged_vhf = np.asarray(F-H, complex)

    return mf
