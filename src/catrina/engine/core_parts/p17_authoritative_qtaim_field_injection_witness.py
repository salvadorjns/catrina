# CATRINA engine, part p17_authoritative_qtaim_field_injection_witness: AUTHORITATIVE QTAIM FIELD INJECTION WITNESS
# Executed by catrina/engine/core.py into the namespace of catrina.engine.core (original lines 11864-12169 of the single-file engine); not a module of its own. Edit it as part of core.
from __future__ import annotations

# ---------------------------------------------------------------------------
# AUTHORITATIVE QTAIM FIELD INJECTION WITNESS
# ---------------------------------------------------------------------------
def _qtaim_field_injection_witness(field, mol, args, outdir, *, points=None,
                                  laplacian_points=None, label="production"):
    """Contract witness for the exact scalar field injected into QTAIM.

    The authoritative observable is the real part of the *complete* complex
    4-component charge contraction, Re(F D4 F^H).  Production performs only the
    cheap scalar identity + one independent analytic gradient reference.  The
    expensive finite-difference gradient/Laplacian ladder exists only in forensic
    mode.  Every forensic-only quantity has an explicit non-computed state in
    production; missing diagnostics are never represented by NaN or an undefined
    local variable, and logging never formats an optional value as a float.
    """
    outdir=Path(outdir); outdir.mkdir(parents=True,exist_ok=True)
    if not isinstance(field, PhysicalDensity4C):
        meta={"schema":"qtaim-field-injection-witness-v2","status":"NOT_APPLICABLE",
              "PASS":True,"field_class":field.__class__.__name__}
        _atomic_write_json(outdir/"qtaim_field_injection_witness.json",meta)
        return meta

    if points is None:
        points=_independent_density_audit_points(mol,args)
    pts=np.asarray(points,float)
    # The point set used for div(grad rho) may be different from the density/gradient
    # witness set.  This matters for atom-stratified basin forensics: sorting by atom
    # can place all carbon samples first, so taking pts[:8] would otherwise omit every
    # hydrogen from the Laplacian-vs-FD check.  Keep this extra set explicit and bind it
    # into the memo key below.
    lap_pts=pts if laplacian_points is None else np.asarray(laplacian_points,float)
    if lap_pts.ndim!=2 or lap_pts.shape[1]!=3 or not np.all(np.isfinite(lap_pts)):
        raise ValueError(f"field-injection Laplacian witness points must be finite (N,3), got {lap_pts.shape}")
    if laplacian_points is not None and len(lap_pts)==0:
        raise ValueError("explicit field-injection Laplacian witness point set is empty")
    npts=int(min(len(pts),max(8,int(getattr(args,"qtaim_field_injection_witness_samples",48)))))
    pts=pts[:npts]
    lap_pts=lap_pts[:max(8,min(len(lap_pts),32))]
    if npts==0:
        meta={"schema":"qtaim-field-injection-witness-v2","status":"FAIL","PASS":False,
              "reason":"NO_POINTS"}
        _atomic_write_json(outdir/"qtaim_field_injection_witness.json",meta)
        if args.strict: fail(f"QTAIM field injection witness failed: {meta}")
        return meta

    # Stable state-bound memoization.  Object identity is not a scientific identity:
    # cloned workers can hold equivalent PhysicalDensity4C objects with different ids.
    # Bind the witness to the active scientific state and the exact density matrix bytes.
    try:
        _wh=hashlib.sha256(np.ascontiguousarray(pts).tobytes()).hexdigest()[:24]
        _dh=hashlib.sha256(
            np.ascontiguousarray(np.asarray(field.dm,complex)).view(np.uint8).tobytes()
        ).hexdigest()[:24]
        _lwh=hashlib.sha256(np.ascontiguousarray(lap_pts).tobytes()).hexdigest()[:24]
        _wk=(
            str(getattr(args,"_qtaim_active_state_fp","unknown-state")),
            _dh,int(npts),_wh,int(len(lap_pts)),_lwh,
            bool(getattr(args,"qtaim_field_injection_witness_full_fd",True)),
            float(getattr(args,"qtaim_field_injection_witness_grad_abs_tol",1e-7)),
            float(getattr(args,"qtaim_field_injection_witness_grad_rel_tol",1e-6)),
            float(getattr(args,"qtaim_field_injection_witness_lap_rel_tol",5e-2)),
        )
        _cached_witness=_QTAIM_FIELD_WITNESS_MEMO.get(_wk)
        if _cached_witness is not None:
            meta=dict(_cached_witness)
            meta["cache_reused"]=True
            _atomic_write_json(outdir/"qtaim_field_injection_witness.json",meta)
            log(f"QTAIM field injection witness cache HIT: points={npts} field={field.__class__.__name__}","CACHE")
            return meta
    except Exception:
        _wk=None

    D=np.asarray(field.dm,complex)
    F=np.asarray(field.basis_values(pts),complex)
    if F.ndim != 3 or D.ndim != 2 or F.shape[2] != D.shape[0] or D.shape[0] != D.shape[1]:
        raise QTAIMFieldContractError(
            f"field-injection witness contraction shape mismatch: F={F.shape} D={D.shape} points={len(pts)}"
        )
    raw=np.einsum("pab,bc,pac->p",F,D,F.conj(),optimize=True)
    public_rho=np.asarray(field.scalar_value(pts),float)
    grad_public=np.asarray(field.gradient_values(pts)[1],float)
    _qtaim_validate_point_vector(public_rho,len(pts),"rho","field_injection_witness")
    if grad_public.shape != (len(pts),3):
        raise QTAIMFieldContractError(
            f"field-injection witness gradient shape mismatch: got={grad_public.shape} expected={(len(pts),3)}"
        )

    rho_res=np.asarray(np.real(raw),float)-public_rho
    rho_abs=float(np.max(np.abs(rho_res),initial=0.0))
    raw_imag_abs=float(np.max(np.abs(np.imag(raw)),initial=0.0))
    raw_real_scale=max(float(np.max(np.abs(np.real(raw)),initial=0.0)),1e-300)
    raw_imag_rel=raw_imag_abs/raw_real_scale

    full_fd=bool(getattr(args,"qtaim_field_injection_witness_full_fd",True))
    fd_err_abs={}; fd_step_change={}
    lap_h=None; lap_fd_err=None; lap_fd_rel=None
    lap_fd_error_by_step={}; lap_fd_rel_by_step={}; lap_fd_step_consistency={}; lap_fd_consistency_max=None
    fd_lap_ladder={"status":"NOT_COMPUTED_BY_POLICY"}
    lap_status="NOT_COMPUTED_BY_POLICY"
    gradient_reference_kind="5point_fd_forensic" if full_fd else "full_derivative_analytic"
    gradient_reference_abs=float("inf")
    gradient_reference_rel=float("inf")
    rho_reference_abs=None
    grad_check=None
    fd_best=np.asarray(grad_public,float).copy()

    if full_fd:
        fd_steps=(1e-3,5e-4,2.5e-4)
        fd_best=np.full_like(grad_public,np.nan)
        for ih,h in enumerate(fd_steps):
            gfd=np.empty_like(grad_public)
            for i,x in enumerate(pts):
                for a in range(3):
                    e=np.zeros(3,float); e[a]=h
                    fm2=float(field.scalar_value(x-2.0*e)[0]); fm1=float(field.scalar_value(x-e)[0])
                    fp1=float(field.scalar_value(x+e)[0]); fp2=float(field.scalar_value(x+2.0*e)[0])
                    gfd[i,a]=(-fp2+8.0*fp1-8.0*fm1+fm2)/(12.0*h)
            err=gfd-grad_public
            fd_err_abs[str(h)]=float(np.max(np.abs(err),initial=0.0))
            if ih:
                fd_step_change[f"{fd_steps[ih-1]}->{h}"]=float(np.max(np.abs(gfd-fd_best),initial=0.0))
            fd_best=gfd
        prod_grad_scale=max(float(np.max(np.abs(grad_public),initial=0.0)),1e-14)
        gradient_reference_abs=float(np.max(np.abs(fd_best-grad_public),initial=0.0))
        gradient_reference_rel=gradient_reference_abs/prod_grad_scale

        lap_diag_points=len(lap_pts)
        fd_lap_steps=(1e-3,5e-4,2.5e-4)
        _,lap_public_tuple=_qtaim_eval_laplacian(field,lap_pts[:lap_diag_points],"field_injection_witness")
        lap_public=np.asarray(lap_public_tuple,float).ravel()
        fd_lap_ladder=_qtaim_fd_laplacian_from_gradient(field,lap_pts[:lap_diag_points],fd_lap_steps)
        if fd_lap_ladder.get("status")=="COMPLETED":
            lap_h=float(fd_lap_ladder["selected_step"])
            lap_fd=np.asarray(fd_lap_ladder["selected_laplacian"],float)
            lap_fd_err=float(np.max(np.abs(lap_fd-lap_public),initial=0.0))
            lap_fd_rel=lap_fd_err/max(float(np.max(np.abs(lap_public),initial=0.0)),1e-14)
            lap_fd_error_by_step={}
            lap_fd_rel_by_step={}
            for _hkey,_hvalues in fd_lap_ladder["laplacian_by_step"].items():
                _v=np.asarray(_hvalues,float)
                _err=float(np.max(np.abs(_v-lap_public),initial=0.0))
                lap_fd_error_by_step[_hkey]=_err
                lap_fd_rel_by_step[_hkey]=_err/max(float(np.max(np.abs(lap_public),initial=0.0)),1e-14)
            lap_fd_step_consistency=dict(fd_lap_ladder.get("step_consistency_max_abs",{}))
            lap_fd_consistency_max=float(fd_lap_ladder.get("max_step_consistency_abs",0.0))
            lap_status="COMPUTED_FORENSIC_LADDER"
        else:
            lap_h=None; lap_fd_error_by_step={}; lap_fd_rel_by_step={}
            lap_fd_step_consistency={}; lap_fd_consistency_max=None
            lap_fd_err=None; lap_fd_rel=None
            lap_status="ERROR"
    else:
        # The reference path uses the full analytical derivative implementation, not
        # finite differences.  It is intentionally distinct from the optimized fast
        # gradient kernel used by QTAIM itself.
        try:
            rho_ref,grad_ref=field._rho_grad_reference(pts)
            rho_ref=np.asarray(rho_ref,float); grad_ref=np.asarray(grad_ref,float)
            if rho_ref.shape!=(len(pts),) or grad_ref.shape!=(len(pts),3):
                raise QTAIMFieldContractError(
                    f"analytic field-reference shape mismatch: rho={rho_ref.shape} grad={grad_ref.shape} points={len(pts)}"
                )
            gradient_reference_abs=float(np.max(np.abs(grad_public-grad_ref),initial=0.0))
            gradient_reference_scale=max(float(np.max(np.abs(grad_ref),initial=0.0)),1e-14)
            gradient_reference_rel=gradient_reference_abs/gradient_reference_scale
            rho_reference_abs=float(np.max(np.abs(public_rho-rho_ref),initial=0.0))
            grad_check=grad_ref
        except Exception as exc:
            log(f"QTAIM production field-reference gradient check unavailable: {type(exc).__name__}: {exc}","WARN")
            gradient_reference_abs=float("inf"); gradient_reference_rel=float("inf"); rho_reference_abs=float("inf")
            grad_check=np.full_like(grad_public,np.nan)

    Dreal=np.real(D)
    raw_realD=np.einsum("pab,bc,pac->p",F,Dreal,F.conj(),optimize=True)
    realD_vs_physical=float(np.max(np.abs(raw_realD-public_rho),initial=0.0))
    dm_imag_rel=float(np.linalg.norm(np.imag(D))/max(1.0,np.linalg.norm(D)))

    tol_rho_abs=float(getattr(args,"qtaim_x2c_density_contract_rho_abs_tol",1e-12))
    tol_grad_abs=max(1e-8,float(getattr(args,"qtaim_field_injection_witness_grad_abs_tol",1e-7)))
    tol_grad_rel=max(1e-6,float(getattr(args,"qtaim_field_injection_witness_grad_rel_tol",1e-6)))
    tol_lap_rel=max(1e-3,float(getattr(args,"qtaim_field_injection_witness_lap_rel_tol",5e-2)))
    grad_pass=bool(np.isfinite(gradient_reference_abs) and np.isfinite(gradient_reference_rel) and
                   (gradient_reference_abs<=tol_grad_abs or gradient_reference_rel<=tol_grad_rel))
    # the public scalar density uses the validated occupied factor
    # D4 = C C^dagger (reconstruction error ~1e-11 relative), so near nuclei, where
    # rho ~ 10-100 a.u., the identity holds to a few ULP of rho, not to 1e-12 a.u.
    # absolute.  Accept |res| <= max(abs_tol, rel_tol*|rho|) point by point.
    tol_rho_rel=float(getattr(args,"qtaim_x2c_density_contract_rho_rel_tol",1e-10))
    rho_tol_pointwise=np.maximum(tol_rho_abs,tol_rho_rel*np.abs(np.asarray(public_rho,float)))
    rho_identity_pass=bool(np.all(np.abs(rho_res)<=rho_tol_pointwise))
    passed=bool(
        rho_identity_pass and
        np.all(np.isfinite(public_rho)) and np.all(public_rho>=-1e-10) and
        np.all(np.isfinite(grad_public)) and grad_pass
    )
    if full_fd and lap_fd_err is not None:
        lap_pass=bool(np.isfinite(lap_fd_rel) and lap_fd_rel<=tol_lap_rel)
    else:
        lap_pass=None

    grad_reference=np.asarray(fd_best if full_fd else grad_check,float)
    grad_point_err=np.linalg.norm(grad_reference-grad_public,axis=1)
    rho_point_err=np.abs(np.asarray(np.real(raw))-public_rho)
    imag_point=np.abs(np.imag(raw))
    prod_grad_scale=max(float(np.max(np.abs(grad_public),initial=0.0)),1e-14)
    score=np.maximum(grad_point_err,rho_point_err/prod_grad_scale)
    worst=[]
    order=np.argsort(score)[-min(8,npts):][::-1]
    for _i in order:
        worst.append({
            "point_index":int(_i),"coord_bohr":np.asarray(pts[_i],float).tolist(),
            "rho_public":float(public_rho[_i]),"rho_full_complex_real":float(np.real(raw[_i])),
            "rho_full_complex_imag":float(np.imag(raw[_i])),"rho_identity_abs_error":float(rho_point_err[_i]),
            "gradient_public":np.asarray(grad_public[_i],float).tolist(),
            ("gradient_fd" if full_fd else "gradient_reference"):np.asarray(grad_reference[_i],float).tolist(),
            ("gradient_fd_abs_error" if full_fd else "gradient_reference_abs_error"):float(grad_point_err[_i]),
            "raw_rho_imag_abs":float(imag_point[_i]),
        })

    meta={
        "schema":"qtaim-field-injection-witness-v2","status":"PASS" if passed else "FAIL","PASS":passed,
        "label":str(label),"field_class":field.__class__.__name__,"points":int(npts),
        "state_fingerprint":getattr(args,"_qtaim_active_state_fp",None),
        "density_matrix_sha256":hashlib.sha256(np.ascontiguousarray(D).view(np.uint8).tobytes()).hexdigest(),
        "density_definition":"Re(Psi^dagger D4 Psi)","complex_D4_retained":True,
        "real_part_of_density_matrix_substitution":False,"public_scalar_api":"field.scalar_value",
        "public_gradient_api":"field.gradient_values","public_laplacian_api":"field.laplacian_values",
        "rho_public_vs_full_complex_contraction_max_abs":rho_abs,
        "raw_complex_charge_imag_max_abs":raw_imag_abs,"raw_complex_charge_imag_relative":raw_imag_rel,
        "gradient_public_vs_reference_max_abs":gradient_reference_abs,
        "gradient_public_vs_reference_relative":gradient_reference_rel,
        "gradient_public_vs_5point_fd_max_abs":gradient_reference_abs if full_fd else None,
        "gradient_public_vs_5point_fd_relative":gradient_reference_rel if full_fd else None,
        "gradient_reference_rho_max_abs":rho_reference_abs,
        "gradient_reference_kind":gradient_reference_kind,"gradient_reference_pass":grad_pass,
        "gradient_fd_errors_by_step":fd_err_abs,"gradient_fd_step_consistency":fd_step_change,
        "laplacian_points":int(len(lap_pts)),
        "laplacian_points_sha256":hashlib.sha256(np.ascontiguousarray(lap_pts).tobytes()).hexdigest(),
        "laplacian_points_source":"explicit_atom_stratified_points" if laplacian_points is not None else "prefix_of_field_witness_points",
        "laplacian_public_vs_gradient_fd_max_abs":lap_fd_err,
        "laplacian_public_vs_gradient_fd_relative":lap_fd_rel,
        "laplacian_fd_error_by_step":lap_fd_error_by_step,
        "laplacian_fd_relative_error_by_step":lap_fd_rel_by_step,
        "laplacian_fd_step_consistency_max_abs":lap_fd_step_consistency,
        "laplacian_fd_max_step_consistency_abs":lap_fd_consistency_max,
        "laplacian_fd_ladder":fd_lap_ladder,
        "laplacian_fd_step":lap_h,"laplacian_status":lap_status,"laplacian_pass":lap_pass,
        "laplacian_fd_role":"DIAGNOSTIC_ONLY_DOES_NOT_ABORT_OR_REPLACE_BASIN_INTEGRAL_QC",
        "full_fd_forensic_checks":bool(full_fd),"full_D_vs_real_D_contraction_max_abs":realD_vs_physical,
        "density_matrix_imag_relative_norm":dm_imag_rel,"production_scalar_nonnegative":bool(np.all(public_rho>=-1e-10)),
        "worst_points":worst,
        "tolerances":{"rho_abs":tol_rho_abs,"rho_rel":tol_rho_rel,"grad_abs":tol_grad_abs,"grad_rel":tol_grad_rel,"lap_rel":tol_lap_rel},
        "scientific_scope":"field-level witness before QTAIM topology/IAS; no production arrays modified",
        "density_contraction_forensics":(field.density_forensic_snapshot() if hasattr(field,"density_forensic_snapshot") else None),
    }
    _atomic_write_json(outdir/"qtaim_field_injection_witness.json",meta)
    if hasattr(field,"density_forensic_snapshot"):
        try:
            _atomic_write_json(outdir/"qtaim_density_contraction_forensics.json",field.density_forensic_snapshot())
        except Exception as _df_exc:
            log(f"QTAIM density-contraction forensic artifact write failed: {type(_df_exc).__name__}: {_df_exc}","WARN")

    def _fmt(v):
        return "NOT_COMPUTED" if v is None else ("NONFINITE" if not np.isfinite(float(v)) else f"{float(v):.3e}")
    log(
        "QTAIM FIELD INJECTION WITNESS: "
        f"rho(full complex)->public={rho_abs:.3e}; "
        f"Im(raw rho)={raw_imag_abs:.3e} rel={raw_imag_rel:.3e}; "
        f"grad-vs-{'5ptFD' if full_fd else 'analytic-ref'}={gradient_reference_abs:.3e} "
        f"rel={gradient_reference_rel:.3e}; "
        f"lap-vs-gradFD={_fmt(lap_fd_err)} rel={_fmt(lap_fd_rel)} status={lap_status} "
        f"lap_pass={lap_pass if lap_pass is not None else 'NOT_COMPUTED'}; "
        f"Re(D4)-wrong-observable={realD_vs_physical:.3e}",
        "OK" if passed else "FATAL"
    )
    if full_fd and lap_status=="ERROR":
        log(
            "QTAIM pointwise Laplacian finite-difference ladder failed; preserving basin QC and recording the diagnostic error",
            "WARN",
        )
    if full_fd and lap_pass is False:
        log(
            "QTAIM pointwise Laplacian-vs-gradient-FD discrepancy is diagnostic and does not short-circuit basin QC: "
            f"max_abs={_fmt(lap_fd_err)} rel={_fmt(lap_fd_rel)} "
            f"ladder_consistency={_fmt(lap_fd_consistency_max)}; see qtaim_field_injection_witness.json",
            "WARN",
        )
    if args.strict and not passed:
        fail(f"QTAIM field injection witness failed: {meta}")
    try:
        if _wk is not None:
            if len(_QTAIM_FIELD_WITNESS_MEMO)>=_QTAIM_FIELD_WITNESS_MEMO_MAX:
                _QTAIM_FIELD_WITNESS_MEMO.pop(next(iter(_QTAIM_FIELD_WITNESS_MEMO)),None)
            _QTAIM_FIELD_WITNESS_MEMO[_wk]=dict(meta)
    except Exception:
        pass
    return meta

# ---------------------------------------------------------------------------
# Density contraction invariant:
# For Hermitian D and a physical observable rho = psi^H D psi, taking Re at the
# end of the complete complex contraction is algebraically equivalent to taking
# Re of the resulting scalar contraction.  Therefore a nonzero intermediate
# imaginary component is a diagnostic of representation/numerical arithmetic;
# it is not, by itself, evidence that the QTAIM field is complex.  Production
# keeps D complex and audits Im(contraction) instead of replacing D with Re(D).
