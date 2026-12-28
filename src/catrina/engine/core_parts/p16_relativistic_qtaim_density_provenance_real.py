# CATRINA engine, part p16_relativistic_qtaim_density_provenance_real: RELATIVISTIC QTAIM DENSITY PROVENANCE / REAL-CHARGE CONTRACT
# Executed by catrina/engine/core.py into the namespace of catrina.engine.core (original lines 11717-11863 of the single-file engine); not a module of its own. Edit it as part of core.
from __future__ import annotations

# ---------------------------------------------------------------------------
# RELATIVISTIC QTAIM DENSITY PROVENANCE / REAL-CHARGE CONTRACT
# ---------------------------------------------------------------------------
def _qtaim_x2c_density_provenance_audit(field, rep, mol, args, artifacts=None):
    """Hard audit that QTAIM receives the decoupled positive-energy Dirac charge density.

    The scalar charge operator is block diagonal in the 4c Dirac representation,
    so the physical charge density is rho = rho_L + rho_S. The complex spinor
    algebra is retained internally; only the final scalar observable is projected
    to its real value. LS/SL density-matrix blocks are not silently treated as
    scalar charge-density interference terms.
    """
    pts=_independent_density_audit_points(mol,args)
    comp=field.component_values(pts)
    rho=np.asarray(comp["rho_total"],float)
    rL=np.asarray(comp["rho_large"],float)
    rS=np.asarray(comp["rho_small"],float)
    cross=np.asarray(comp["rho_cross"],float)
    add_res=float(np.max(np.abs(rho-(rL+rS)))) if len(rho) else 0.0
    dm4_arr=np.asarray(rep.dm4,complex)
    imag_dm=float(np.linalg.norm(np.imag(dm4_arr))/max(1.0,np.linalg.norm(dm4_arr)))
    proj_diag=dict(getattr(rep,"projection_diagnostics",None) or {})
    S4=np.asarray(rep.overlap4,complex)
    ne4=float(np.trace(np.asarray(rep.dm4,complex)@S4).real)
    ne2=float(np.trace(np.asarray(rep.dm2,complex)@np.asarray(rep.overlap2,complex)).real)
    # --- Identity of the density that QTAIM will partition --------------------------
    # The field object must hold exactly the reconstructed positive-energy density of
    # the representation (same bytes), not a copy derived from another state.
    dm4_hash=_qtaim_array_sha256(dm4_arr)
    field_dm_hash=_qtaim_array_sha256(np.asarray(getattr(field,"dm",dm4_arr),complex))
    # --- Positive-energy character, re-derived from the stored embedding U ----------
    # P+ = U S2^-1 U^H S4 is the S4-orthogonal projector on the electronic (positive
    # energy) subspace built from the converged 4c Fock.  A density of that subspace
    # satisfies D = P+ D P+^H; the defect is measured in the S4^(1/2) (Hilbert-space)
    # metric, which is basis invariant.
    try:
        _U=np.asarray(rep.U,complex); _S2=np.asarray(rep.overlap2,complex)
        _Pp=_U@np.linalg.solve(0.5*(_S2+_S2.conj().T),_U.conj().T)@S4
        _se,_sv=np.linalg.eigh(0.5*(S4+S4.conj().T)); _Sh=(_sv*np.sqrt(np.maximum(_se,0.0)))@_sv.conj().T
        _dD=_Sh@(dm4_arr-_Pp@dm4_arr@_Pp.conj().T)@_Sh
        positive_energy_retention_defect=float(np.linalg.norm(_dD)/max(1.0,np.linalg.norm(_Sh@dm4_arr@_Sh)))
    except Exception:
        positive_energy_retention_defect=float("nan")
    # --- Relativistic content of the partitioned density -----------------------------
    # Layout of the 4c spin-orbital basis: [L_alpha, L_beta, S_alpha, S_beta] (n each).
    #  * N_small = Tr(D_SS S_SS): electrons carried by the small component.
    #  * spin-flip ratio ||D_L^{ab}|| / ||D_L^{aa}+D_L^{bb}||: zero for any spin-free
    #    (scalar or nonrelativistic) closed-shell density; nonzero only when spin-orbit
    #    coupling mixes alpha and beta spin in the occupied spinors.
    #  * Im ratio ||Im D_L^{aa}|| / ||D_L^{aa}||: the imaginary part of the same-spin
    #    block encodes the SOC-induced spin-current density (also zero without SOC).
    n_sc=int(rep.nao_u)
    try:
        _DLaa=dm4_arr[:n_sc,:n_sc]; _DLbb=dm4_arr[n_sc:2*n_sc,n_sc:2*n_sc]; _DLab=dm4_arr[:n_sc,n_sc:2*n_sc]
        soc_spin_flip_ratio=float(np.linalg.norm(_DLab)/max(1e-300,np.linalg.norm(_DLaa+_DLbb)))
        soc_imag_ratio=float(np.linalg.norm(np.imag(_DLaa))/max(1e-300,np.linalg.norm(_DLaa)))
        n_small=float(np.trace(dm4_arr[2*n_sc:,2*n_sc:]@S4[2*n_sc:,2*n_sc:]).real)
        n_large=float(np.trace(dm4_arr[:2*n_sc,:2*n_sc]@S4[:2*n_sc,:2*n_sc]).real)
    except Exception:
        soc_spin_flip_ratio=soc_imag_ratio=n_small=n_large=float("nan")
    _mmf=dict(proj_diag.get("mmf_x2c_decoupling",{}) or {})
    out={
        "schema":"qtaim-x2c-decoupled-dirac-charge-density-contract-v2",
        "status":"PASS",
        "field_class":field.__class__.__name__,
        "density_origin":"converged-4c-DHF-state -> positive-energy-X2C-decoupling -> reconstructed-4c-charge-density",
        "qtaim_injected_density":"rho_L + rho_S",
        "charge_operator":"Dirac identity / scalar charge operator",
        "not_equal_to_real_part_of_density_matrix":True,
        "complex_density_matrix_used_before_scalar_contraction":True,
        "complex_spinor_algebra_retained":True,
        "density_matrix_hermiticity_relative":float(
            np.linalg.norm(dm4_arr-dm4_arr.conj().T)/max(1.0,np.linalg.norm(dm4_arr))
        ),
        "ls_sl_blocks_retained_in_dm4":True,
        "ls_sl_blocks_contracted_into_scalar_charge":False,
        "final_scalar_projection":"real(rho)",
        "rho_large_min":float(np.min(rL)) if len(rL) else None,
        "rho_small_min":float(np.min(rS)) if len(rS) else None,
        "rho_total_min":float(np.min(rho)) if len(rho) else None,
        "rho_additivity_max_abs":add_res,
        "rho_cross_max_abs":float(np.max(np.abs(cross))) if len(cross) else 0.0,
        "dm4_imag_relative_norm":imag_dm,
        "projection_diagnostics_present":bool(proj_diag),
        "projection_diagnostics_schema":proj_diag.get("schema"),
        "projection_diagnostics_keys":sorted(map(str,proj_diag.keys())),
        "electron_number_2c":ne2,
        "electron_number_4c":ne4,
        "target_electron_number":float(mol.nelectron),
        "electron_number_2c_error":abs(ne2-mol.nelectron),
        "electron_number_4c_error":abs(ne4-mol.nelectron),
        # Some legitimate DHF/X2C construction paths do not attach a
        # projection_diagnostics mapping.  ``getattr(...,{})`` is insufficient
        # because the attribute may exist and be None.  The provenance audit
        # must never crash while merely collecting diagnostics.
        "projection_residual_4c":(
            float((getattr(rep,"projection_diagnostics",None) or {})["projection_residual_4c"])
            if "projection_residual_4c" in (getattr(rep,"projection_diagnostics",None) or {})
            else None
        ),
        "projection_residual_4c_status":(
            "COMPUTED"
            if "projection_residual_4c" in (getattr(rep,"projection_diagnostics",None) or {})
            else "NOT_COMPUTED_BY_THIS_CONTRACT_PATH"
        ),
        "representation_contract":"DHF-derived-decoupled-X2C; no X2C reoptimization for production QTAIM branch",
        "density_sha256":dm4_hash,
        "field_density_sha256":field_dm_hash,
        "field_holds_exact_representation_density":bool(dm4_hash==field_dm_hash),
        "positive_energy_retention_defect_metric":positive_energy_retention_defect,
        "electron_number_large_component":n_large,
        "electron_number_small_component":n_small,
        "soc_spin_flip_ratio_large_component":soc_spin_flip_ratio,
        "soc_imaginary_same_spin_ratio_large_component":soc_imag_ratio,
        "spin_orbit_coupling_present_in_density":bool(np.isfinite(soc_spin_flip_ratio) and soc_spin_flip_ratio>1e-10),
        "mmf_parent_operator":_mmf.get("parent_operator"),
        "mmf_parent_interaction":_mmf.get("parent_interaction"),
        "mmf_positive_negative_gap_hartree":_mmf.get("positive_negative_gap"),
        "mmf_metric_retention_defect":_mmf.get("discarded_4c_density_fraction"),
        "mmf_negative_energy_electrons":_mmf.get("negative_energy_electron_occupation"),
    }
    if (not out["field_holds_exact_representation_density"]
            or not (np.isfinite(positive_energy_retention_defect) and positive_energy_retention_defect<=1e-8)):
        out["status"]="FAIL"
        if args.strict:
            fail(f"QTAIM density is not the positive-energy decoupled 4c density of the representation: {out}")
    if add_res>1e-12 or float(np.max(np.abs(cross)))>1e-12 or abs(ne2-mol.nelectron)>float(args.charge_tol) or abs(ne4-mol.nelectron)>float(args.charge_tol):
        out["status"]="FAIL"
        if args.strict:
            fail(f"QTAIM decoupled Dirac charge-density contract failed: {out}")
    if artifacts is not None:
        _atomic_write_json(Path(artifacts)/"qtaim_x2c_decoupled_density_contract.json",out)
    args._qtaim_density_provenance=dict(out)
    log(
        "QTAIM DENSITY PROVENANCE: partitioned density = positive-energy (electronic) part of the "
        f"converged 4c {str(_mmf.get('parent_interaction') or getattr(args,'dhf_interaction','?')).upper()} state, "
        "decoupled by MMF-X2C and reconstructed as rho=rho_L+rho_S; "
        f"same bytes in field={out['field_holds_exact_representation_density']} sha={dm4_hash[:16]} "
        f"P+ retention defect={positive_energy_retention_defect:.1e} "
        f"negative-energy electrons={_mmf.get('negative_energy_electron_occupation')} "
        f"N_large={n_large:.9f} N_small={n_small:.3e} "
        f"SOC spin-flip ratio={soc_spin_flip_ratio:.3e} (0 without spin-orbit coupling) "
        f"status={out['status']}",
        "QTAIM" if out["status"]=="PASS" else "FATAL",
    )
    return out
