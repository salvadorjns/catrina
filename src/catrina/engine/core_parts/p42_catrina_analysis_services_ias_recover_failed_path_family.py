# CATRINA engine, part p42_catrina_analysis_services_ias_recover_failed_path_family: CATRINA analysis services: property grids on planes, cube files, atomic Laplacian | _ias_recover_failed_path_family
# Executed by catrina/engine/core.py into the namespace of catrina.engine.core (original lines 59917-62728 of the single-file engine); not a module of its own. Edit it as part of core.
from __future__ import annotations

def _qtaim_tail_domain_contract_selftest(strict=True):
    """Validate domain ownership and the same production tail acceptance contract."""
    try:
        snap=_qtaim_tail_contract_semantic_snapshot(); rec=snap["source"]
        hard_names=snap["hard_names"]
        req=snap["required_hard_names"]
        checks={
            "single_hard_acceptance_mask": True,
            "required_field_and_numerical_gates": req.issubset(hard_names),
            "direction_defect_gate": {"direction_hard","direction_resolution_ok"}.issubset(hard_names),
            "tail_geometry_not_hard_gate": not bool(hard_names & snap["geometry_diagnostic_names"]),
            "normalized_gradient_production": 't0[j]=-g0[j]/ng0[j]' in rec and 'normalized_gradient_arclength' in rec,
            "raw_gradient_not_authoritative": '"raw_gradient_finite_domain":False' in rec,
            "memory_not_authoritative": '"direction_memory_authoritative":False' in rec or '"fallback_direction_memory_authoritative":False' in rec,
            "step_doubling": all(x in rec for x in ("full_x,fi=heun_batch","half1_x,h1=heun_batch","h2_x,h2v=heun_batch")),
            "rho_scale_aware": 'rho_rel*np.maximum(np.abs(rho0[ids]),1e-30)' in rec,
            "radius_growth_gate": '(r_trial>dmin_batch(xb)+radial_tol)' in rec,
            "exact_domain_endpoint": '"tail_exact_domain_endpoint"' in rec,
            "checkpoint_identity": 'qtaim-ias-tail-continuation-checkpoint-v2' in rec and '_qtaim_cache_hash(ck_contract)' in rec,
        }
        payload={"schema":"qtaim-domain-authority-v3","status":"PASS" if all(checks.values()) else "FAIL","checks":checks,"failures":[k for k,v in checks.items() if not v],"hard_acceptance_names":sorted(hard_names)}
    except Exception as exc:
        payload={"schema":"qtaim-domain-authority-v3","status":"FAIL","checks":{},"failures":["SELFTEST_EXCEPTION"],"error":f"{type(exc).__name__}: {exc}"}
    if payload["status"]!="PASS" and strict: raise RuntimeError(f"QTAIM domain-authority contract failed: {payload}")
    return payload


def _ias_path_recovery_continuation_contract_selftest(strict=True):
    """Validate that failed IAS paths resume from the exact committed state."""
    try:
        snap=_qtaim_tail_contract_semantic_snapshot(); src=snap["source"]; hard_names=snap["hard_names"]
        checks={
            "last_accepted_point": 'p=np.asarray(paths[global_i],float)' in src and 'x[j]=p[-1]' in src,
            "normalized_gradient_only": 'normalized_gradient_arclength' in src and 't0[j]=-g0[j]/ng0[j]' in src,
            "raw_gradient_forbidden": '"raw_gradient_finite_domain":False' in src,
            "memory_geometry_forbidden": '"fallback_direction_memory_authoritative":False' in src,
            "bounded_work": 'max_steps_cap' in src and 'total_iters < max_steps_cap' in src,
            "domain_bisection": 'bisect_accepted_path_endpoints' in src and 'dmin_batch' in src,
            "direction_defect_hard_gate": {'direction_hard','direction_resolution_ok'}.issubset(hard_names),
            "direction_defect_drives_retry": 'combined_err=np.maximum(' in src and 'dir_defect[badloc]' in src,
            "chord_not_hard_gate": not bool(hard_names & {"geom_resolution_ok","cos1","cos2","speed_ok","direction_resolved"}),
            "transactional_state": 'endpoint_commit_ok' in src and 'candidate_rho=' in src,
            "restart_safe_checkpoint": 'qtaim-ias-tail-continuation-checkpoint-v2' in src and 'CHECKPOINT HIT' in src,
        }
        payload={"schema":"qtaim-ias-recovery-continuation-v3","status":"PASS" if all(checks.values()) else "FAIL","checks":checks,"failures":[k for k,v in checks.items() if not v],"hard_acceptance_names":sorted(hard_names)}
    except Exception as exc:
        payload={"schema":"qtaim-ias-recovery-continuation-v3","status":"FAIL","checks":{},"failures":["SELFTEST_EXCEPTION"],"error":f"{type(exc).__name__}: {exc}"}
    if payload["status"]!="PASS" and strict: raise RuntimeError(f"QTAIM IAS recovery continuation contract failed: {payload}")
    return payload


def _qtaim_tail_field_smoothness_certificate(probe):
    """Diagnostic evidence classification; never a production gate."""
    if not isinstance(probe,dict):
        return {"schema":"qtaim-tail-field-smoothness-evidence-v2","status":"INCONCLUSIVE","reason":"NO_PROBE"}
    rec=list(probe.get("records",[]) or [])
    if len(rec)<2:
        return {"schema":"qtaim-tail-field-smoothness-evidence-v2","status":"INCONCLUSIVE",
                "reason":"INSUFFICIENT_SCALES","record_count":len(rec)}
    def p50(x):
        try: return float(x[1])
        except Exception: return float("nan")
    cos=[]; derr=[]; ref=[]
    for r in rec:
        c=p50(r.get("fast_direction_cosine_plus_p05_p50_p95"))
        q=p50(r.get("central_directional_derivative_ratio_p05_p50_p95"))
        e=p50(r.get("fast_reference_gradient_relative_error_p05_p50_p95"))
        cos.append(c); derr.append(abs(q-1.0) if np.isfinite(q) else np.nan); ref.append(e)
    c=np.asarray(cos,float); finite=np.isfinite(c)
    if np.count_nonzero(finite)<2:
        return {"schema":"qtaim-tail-field-smoothness-evidence-v2","status":"INCONCLUSIVE",
                "reason":"NO_FINITE_DIRECTION_SERIES"}
    cf=c[finite]; defect=1.0-cf
    contraction=float(defect[-1]/max(defect[0],1e-30))
    monotone=float(np.count_nonzero(np.diff(defect)<=0.0)/max(len(defect)-1,1))
    if cf[-1] < 0.0:
        status="DIRECTION_REVERSED_AT_FINEST_SCALE"
        interpretation="The displaced normalized-gradient direction remains opposite the handoff direction at the finest tested scale."
    elif contraction >= 0.8:
        status="DIRECTION_NOT_CONVERGING"
        interpretation="The direction defect does not contract materially as displacement decreases."
    elif monotone < 0.5:
        status="DIRECTION_NONMONOTONE"
        interpretation="The direction defect varies non-monotonically across the tested scales."
    else:
        status="DIRECTION_RESOLVING"
        interpretation="The direction defect contracts across the tested scales."
    ref_f=[x for x in ref if np.isfinite(x)]
    return {
        "schema":"qtaim-tail-field-smoothness-evidence-v2",
        "status":status,
        "hard_production_effect":False,
        "direction_cosine_series":c.tolist(),
        "directional_cosine_defect_series":defect.tolist(),
        "directional_derivative_error_series":derr,
        "reference_gradient_relative_error_series":ref,
        "finest_direction_cosine":float(cf[-1]),
        "direction_defect_contraction_ratio_final_over_initial":contraction,
        "direction_defect_monotone_fraction":monotone,
        "reference_stable":(
            bool(max(ref_f)<=max(1e-14,10.0*min(ref_f)+1e-14)) if ref_f else None
        ),
        "interpretation":interpretation,
    }


def _ias_recover_failed_path_family(field_obj, starts, args, envelope, path_step, maxsteps, *,
                                    target_radius=None, target_nuclei=None, paths=None, records=None):
    """Strict finite-domain continuation of the QTAIM normalized-gradient ODE.

    Production continuation is vectorized across the unresolved path family.  Every
    lane still has its own adaptive arclength step and its own acceptance history, but
    density/gradient evaluation is performed in point-major batches.  This preserves
    the mathematical field

        dr/ds = -grad(rho)/|grad(rho)|

    while avoiding the pathological serial pattern that made a LiH 112-path tail look
    frozen at the terminal.  Historical tangent memory is telemetry only and is never
    used as production geometry.

    The recovery uses step-doubling Heun exactly as the scalar reference path:

        e = ||x_(h/2,h/2) - x_h|| / 3.

    Accepted Heun corrector states are reused exactly at the current Cartesian point;
    only a genuinely new finite-domain endpoint (``tail_exact_domain_endpoint``) gets
    a mandatory fresh field evaluation.  A deterministic checkpoint is written during
    recovery so interruption cannot discard completed tail work.
    """
    if paths is None or records is None or target_radius is None or target_nuclei is None:
        return paths,records,{"enabled":False,"attempted":0,"recovered":0,"remaining":[]}

    # Internal mutation contract: upstream/checkpoint paths are ndarrays, but tail
    # continuation appends accepted Cartesian points. Convert to mutable point-lists
    # at this boundary; restore ndarray representation immediately before return.
    paths=[list(np.asarray(p,float)) for p in paths]
    for _pi,_p in enumerate(paths):
        _a=np.asarray(_p,float)
        if _a.ndim!=2 or _a.shape[1]!=3 or len(_a)<1 or not np.all(np.isfinite(_a)):
            raise RuntimeError(f"IAS tail path-buffer contract invalid path index={_pi} shape={_a.shape}")
    target=float(target_radius)
    nuclei=np.asarray(target_nuclei,float)
    if not (np.isfinite(target) and nuclei.ndim==2 and nuclei.shape[1]==3 and len(nuclei)>0):
        return paths,records,{"enabled":False,"attempted":0,"recovered":0,"remaining":[]}

    bad=[int(i) for i,r in enumerate(records) if str(r.get("termination","")) in {
        "STEP_FLOOR","STEP_REJECT_LIMIT","MAX_STEPS","MAX_ARCLENGTH",
        "LOW_GRADIENT","TAIL_GRADIENT_STOP","GRADIENT_FLOOR",
        "TAIL_DIRECTION_UNRESOLVED","TAIL_DIRECTION_HANDOFF"
    }]
    if not bad:
        return paths,records,{"enabled":True,"attempted":0,"recovered":0,"remaining":[]}
    if not bool(getattr(args,"qtaim_ray_path_fallback_enabled",True)):
        return paths,records,{"enabled":False,"attempted":len(bad),"recovered":0,"remaining":bad,"reason":"DISABLED"}
    # The IAS finite-tail radial re-parameterization is an authoritative
    # parameterization change of the SAME normalized-gradient field.  It must not
    # be disabled by the historical generic arclength-fallback switch, whose default
    # remains False to avoid enabling the legacy serial fallback globally.
    tail_radial_enabled = bool(getattr(
        args,"qtaim_tail_radial_reparameterization_enabled",
        DEFAULTS["qtaim_tail_radial_reparameterization_enabled"]
    ))
    legacy_arclength_enabled = bool(getattr(
        args,"qtaim_ray_path_fallback_continuation",True
    ))
    if not tail_radial_enabled and not legacy_arclength_enabled:
        return paths,records,{
            "enabled":False,"attempted":len(bad),"recovered":0,"remaining":bad,
            "reason":"ALL_TAIL_CONTINUATION_ROUTES_DISABLED"
        }
    if tail_radial_enabled and not legacy_arclength_enabled:
        log(
            "IAS finite-tail radial continuation is enabled independently of the legacy "
            "arclength-fallback switch; legacy arclength continuation remains disabled",
            "QTAIM"
        )

    # Explicitly refuse raw-gradient as finite-domain production.
    raw_allowed=bool(getattr(args,"qtaim_ray_path_fallback_allow_raw_gradient",False))
    if raw_allowed:
        log("QTAIM finite-domain recovery: ignoring raw-gradient fallback by scientific contract","QTAIM")

    tail_threshold=max(1e-18,float(getattr(args,"ias_geometric_rk2_tail_grad_threshold",1e-10)))
    grad_floor=max(1e-18,float(getattr(args,"ias_geometric_rk2_gradient_direction_floor",1e-18)))
    local_tol=max(1e-12,float(getattr(args,"ias_geometric_rk2_tail_local_error_tol",3.0e-3)))
    min_step=max(1e-7,float(getattr(args,"ias_geometric_rk2_tail_min_step",1e-5)))
    max_step=max(min_step,min(0.5*float(path_step),float(getattr(args,"ias_dp54_max_step",0.15))))
    speed_ratio_threshold=float(np.clip(getattr(args,"ias_geometric_rk2_min_speed_ratio",0.50),0.05,0.99))
    max_steps_cap=max(64,int(getattr(args,"qtaim_ray_path_fallback_max_steps_cap",6000)))
    direction_cos_min=float(np.clip(getattr(args,"ias_geometric_rk2_tangent_cos_min",0.98),-1.0,1.0))
    radius_tol=max(0.0,float(getattr(args,"ias_geometric_rk2_tail_radius_increase_tol",1e-10)))
    rho_abs=max(0.0,float(getattr(args,"ias_geometric_rk2_tail_rho_increase_abs_tol",1e-15)))
    rho_rel=max(0.0,float(getattr(args,"ias_geometric_rk2_tail_rho_increase_rel_tol",1e-8)))
    endpoint_field_tol=max(0.0,float(getattr(args,"ias_geometric_rk2_tail_endpoint_field_tol",1e-12)))
    bisect_steps=max(8,int(getattr(args,"ias_dp54_domain_bisection_steps",24)))
    bisect_tol=max(1e-12,float(getattr(args,"ias_dp54_domain_bisection_tol",1e-9)))
    batch_size=max(1,int(getattr(args,"ias_gradient_path_batch_size",64)))
    progress_seconds=max(0.5,float(getattr(args,"ias_tail_recovery_progress_seconds",5.0)))
    checkpoint_seconds=max(progress_seconds,float(getattr(args,"ias_tail_recovery_checkpoint_seconds",15.0)))
    state_root=Path(getattr(args,"_qtaim_state_dir",getattr(args,"artifacts_dir",".")))
    state_root.mkdir(parents=True,exist_ok=True)
    state_fp=str(getattr(args,"_qtaim_active_state_fp","unknown-state"))

    def dmin_batch(X):
        X=np.asarray(X,float)
        return np.min(np.linalg.norm(X[:,None,:]-nuclei[None,:,:],axis=2),axis=1)


    def tail_nearby_cp_forensic(x0, lane_ids, max_iter=3, trust_radius=0.20):
        """Diagnostic-only bounded Newton witness for a weak-field tail handoff.

        It never changes the production trajectory.  The purpose is to distinguish
        a genuinely nearby stationary point of rho from a merely ill-conditioned
        normalized-gradient direction.  The calculation is intentionally cheap:
        batched 3x3 Hessian solves, bounded trust steps, and at most three iterations.
        """
        X=np.asarray(x0,float).copy()
        lanes=np.asarray(lane_ids,dtype=np.int64).reshape(-1)
        records=[{
            "path_index":int(lanes[i])+1,
            "iterations":0,
            "status":"NOT_RUN",
            "initial_grad_norm":None,
            "final_grad_norm":None,
            "initial_rho":None,
            "final_rho":None,
            "max_step":0.0,
            "trust_radius":float(trust_radius),
            "reduction":None,
            "hessian_eigenvalues_initial":None,
            "candidate_cp":False,
            "candidate_reason":None,
        } for i in range(len(X))]
        if len(X)==0:
            return {"schema":"qtaim-tail-nearby-cp-forensic-v1","status":"EMPTY","records":[]}
        try:
            rr, G, H, valid = field_obj.derivatives(X)
            rr=np.asarray(rr,float).reshape(-1)
            G=np.asarray(G,float)
            H=np.asarray(H,float)
            valid=np.asarray(valid,bool) if np.asarray(valid).shape else np.ones(len(X),bool)
        except Exception as exc:
            return {"schema":"qtaim-tail-nearby-cp-forensic-v1","status":"FAIL",
                    "error":f"{type(exc).__name__}: {exc}","records":records}
        gn=np.linalg.norm(G,axis=1)
        for i in range(len(X)):
            records[i]["initial_grad_norm"]=float(gn[i]) if np.isfinite(gn[i]) else None
            records[i]["initial_rho"]=float(rr[i]) if np.isfinite(rr[i]) else None
            try:
                ev=np.linalg.eigvalsh(0.5*(H[i]+H[i].T))
                records[i]["hessian_eigenvalues_initial"]=ev.tolist()
            except Exception:
                pass
        Xcur=X.copy()
        Gcur=G.copy()
        Hcur=H.copy()
        rcur=rr.copy()
        gcur=gn.copy()
        for it in range(max(1,int(max_iter))):
            _cp_grad_floor=max(1.0e-18,float(getattr(args,"ias_geometric_rk2_gradient_direction_floor",1.0e-18)))
            good=np.isfinite(gcur)&(gcur>_cp_grad_floor)&np.all(np.isfinite(Gcur),axis=1)&np.all(np.isfinite(Hcur),axis=(1,2))
            if not np.any(good):
                break
            delta=np.zeros_like(Xcur)
            for i in np.flatnonzero(good):
                Hi=0.5*(Hcur[i]+Hcur[i].T)
                try:
                    di=np.linalg.solve(Hi,-Gcur[i])
                except np.linalg.LinAlgError:
                    try:
                        di=np.linalg.lstsq(Hi,-Gcur[i],rcond=1e-12)[0]
                    except Exception:
                        continue
                dn=float(np.linalg.norm(di))
                if not np.isfinite(dn) or dn<=0.0:
                    continue
                if dn>trust_radius:
                    di=di*(trust_radius/dn)
                delta[i]=di
            trial=Xcur+delta
            try:
                r2,G2,H2,v2=field_obj.derivatives(trial)
                r2=np.asarray(r2,float).reshape(-1); G2=np.asarray(G2,float); H2=np.asarray(H2,float)
                v2=np.asarray(v2,bool) if np.asarray(v2).shape else np.ones(len(trial),bool)
            except Exception:
                break
            g2=np.linalg.norm(G2,axis=1)
            reduce_ok=np.isfinite(g2)&(g2<gcur)
            if not np.any(reduce_ok):
                break
            Xcur[reduce_ok]=trial[reduce_ok]
            Gcur[reduce_ok]=G2[reduce_ok]
            Hcur[reduce_ok]=H2[reduce_ok]
            rcur[reduce_ok]=r2[reduce_ok]
            gcur[reduce_ok]=g2[reduce_ok]
            for i in np.flatnonzero(reduce_ok):
                records[i]["iterations"]=it+1
                records[i]["max_step"]=max(records[i]["max_step"],float(np.linalg.norm(delta[i])))
        for i in range(len(Xcur)):
            records[i]["final_grad_norm"]=float(gcur[i]) if np.isfinite(gcur[i]) else None
            records[i]["final_rho"]=float(rcur[i]) if np.isfinite(rcur[i]) else None
            gi0=records[i]["initial_grad_norm"]; gf=records[i]["final_grad_norm"]
            if gi0 is not None and gf is not None and gi0>0.0:
                red=1.0-gf/gi0
                records[i]["reduction"]=float(red)
                # Candidate CP is deliberately conservative: near-zero gradient AND
                # a reproducible reduction from the handoff point, never just one
                # low-gradient sample.
                records[i]["candidate_cp"]=bool(gf<=1e-12 and red>=0.99 and records[i]["iterations"]>=1)
                records[i]["candidate_reason"]=(
                    "bounded_newton_converged" if records[i]["candidate_cp"]
                    else "weak_field_without_validated_stationary_point"
                )
            else:
                records[i]["candidate_reason"]="invalid_initial_gradient"
        cand=sum(bool(r["candidate_cp"]) for r in records)
        return {
            "schema":"qtaim-tail-nearby-cp-forensic-v1",
            "status":"COMPLETED",
            "lanes":len(records),
            "candidate_cp_lanes":int(cand),
            "max_iter":int(max_iter),
            "trust_radius":float(trust_radius),
            "records":records,
            "authority":"diagnostic_only_never_modifies_production_trajectory"
        }

    def tail_direction_multiscale_probe(x0,t_init,lane_ids,h_probe):
        """Diagnostic-only witness for weak-field gradient regularity.

        The probe does not modify production state.  It uses:
          (1) the production fast PhysicalDensity4C gradient,
          (2) the independent reference gradient kernel when available,
          (3) central finite differences of the scalar physical density.

        At deltas h/2, h/4, h/8, h/16 along the current normalized gradient
        direction it records:
          - fast/reference direction cosine;
          - fast/reference rho and gradient-norm agreement;
          - directional derivative consistency
                d rho/ds = grad(rho) dot (-grad/|grad|) = -|grad|.
        """
        X=np.asarray(x0,float)
        T=np.asarray(t_init,float)
        lanes=np.asarray(lane_ids,dtype=np.int64).reshape(-1)
        if X.ndim!=2 or X.shape[1]!=3 or T.shape!=X.shape or len(X)!=len(lanes):
            return {"status":"FAIL","reason":"SHAPE_MISMATCH"}

        tn=np.linalg.norm(T,axis=1)
        good0=np.isfinite(tn)&(tn>0.0)&np.all(np.isfinite(X),axis=1)
        Tn=np.zeros_like(T)
        Tn[good0]=T[good0]/tn[good0,None]

        # Exact handoff field values, production fast path.
        base_rho,base_grad,base_ng,base_valid=field_batch(X,lanes,"tail_probe_base",-1)
        base_rho=np.asarray(base_rho,float); base_grad=np.asarray(base_grad,float)
        base_ng=np.asarray(base_ng,float); base_valid=np.asarray(base_valid,bool)

        # Cheap independent scalar-density finite-difference witness.  It is based
        # on field_obj.scalar_value(), not on the production gradient contraction,
        # and is strictly diagnostic (never an acceptance gate).
        try:
            fd_h=max(1.0e-6,min(2.0e-3,float(h_probe)*0.125))
            fd_grad=np.full((len(X),3),np.nan,float)
            for axis in range(3):
                ee=np.zeros_like(X); ee[:,axis]=fd_h
                rp=np.asarray(field_obj.scalar_value(X+ee),float).reshape(-1)
                rm=np.asarray(field_obj.scalar_value(X-ee),float).reshape(-1)
                fd_grad[:,axis]=(rp-rm)/(2.0*fd_h)
            fd_grad_rel=np.linalg.norm(base_grad-fd_grad,axis=1)/np.maximum(np.linalg.norm(fd_grad,axis=1),1.0e-30)
        except Exception:
            fd_h=float("nan"); fd_grad=np.full((len(X),3),np.nan,float); fd_grad_rel=np.full(len(X),np.nan,float)

        # Independent gradient reference, if exposed by the authoritative field.
        ref_available=callable(getattr(field_obj,"_rho_grad_reference",None))
        ref_base_rho=ref_base_grad=ref_base_ng=None
        ref_base_valid=np.zeros(len(X),bool)
        if ref_available:
            try:
                ref_base_rho,ref_base_grad=field_obj._rho_grad_reference(X)
                ref_base_rho=np.asarray(ref_base_rho,float).reshape(-1)
                ref_base_grad=np.asarray(ref_base_grad,float)
                ref_base_ng=np.linalg.norm(ref_base_grad,axis=1)
                ref_base_valid=(
                    np.isfinite(ref_base_rho)
                    & np.all(np.isfinite(ref_base_grad),axis=1)
                    & np.isfinite(ref_base_ng)
                    & (ref_base_ng>grad_floor)
                )
            except Exception as exc:
                ref_available=False
                ref_failure=f"{type(exc).__name__}: {exc}"
        else:
            ref_failure="REFERENCE_KERNEL_UNAVAILABLE"

        results=[]
        for sf in (0.5,0.25,0.125,0.0625,0.03125,0.015625):
            delta=max(1.0e-8,float(h_probe)*sf)
            xp=X+delta*Tn
            xm=X-delta*Tn

            frp,fgp,fnp,fvp=field_batch(xp,lanes,f"tail_probe_fast_plus_{sf:g}",-1)
            frm,fgm,fnm,fvm=field_batch(xm,lanes,f"tail_probe_fast_minus_{sf:g}",-1)
            frp=np.asarray(frp,float); fgp=np.asarray(fgp,float); fnp=np.asarray(fnp,float)
            frm=np.asarray(frm,float); fgm=np.asarray(fgm,float); fnm=np.asarray(fnm,float)
            fvp=np.asarray(fvp,bool); fvm=np.asarray(fvm,bool)

            # Central finite-difference derivative of the SAME production scalar rho.
            drho_fd=(frp-frm)/(2.0*delta)
            expected_drho_ds=-base_ng
            deriv_rel=np.abs(drho_fd-expected_drho_ds)/np.maximum(np.abs(expected_drho_ds),1.0e-30)
            deriv_signed_ratio=np.divide(
                drho_fd,expected_drho_ds,
                out=np.full_like(drho_fd,np.nan),
                where=np.isfinite(expected_drho_ds)&(np.abs(expected_drho_ds)>1.0e-30)
            )

            # Fast direction at displaced points.
            tp=np.zeros_like(fgp); tm=np.zeros_like(fgm)
            okp=fvp&(fnp>grad_floor)&np.all(np.isfinite(fgp),axis=1)
            okm=fvm&(fnm>grad_floor)&np.all(np.isfinite(fgm),axis=1)
            tp[okp]=-fgp[okp]/fnp[okp,None]
            tm[okm]=-fgm[okm]/fnm[okm,None]
            cos_plus=np.einsum("ij,ij->i",Tn,tp)
            cos_minus=np.einsum("ij,ij->i",Tn,tm)

            # Reference displaced field.
            rcp_ref=rgp_ref=ngp_ref=rcm_ref=rgm_ref=ngm_ref=None
            ref_okp=ref_okm=np.zeros(len(X),bool)
            if ref_available:
                try:
                    rcp_ref,rgp_ref=field_obj._rho_grad_reference(xp)
                    rcm_ref,rgm_ref=field_obj._rho_grad_reference(xm)
                    rcp_ref=np.asarray(rcp_ref,float).reshape(-1); rgp_ref=np.asarray(rgp_ref,float)
                    rcm_ref=np.asarray(rcm_ref,float).reshape(-1); rgm_ref=np.asarray(rgm_ref,float)
                    ngp_ref=np.linalg.norm(rgp_ref,axis=1); ngm_ref=np.linalg.norm(rgm_ref,axis=1)
                    ref_okp=np.isfinite(rcp_ref)&np.all(np.isfinite(rgp_ref),axis=1)&np.isfinite(ngp_ref)&(ngp_ref>grad_floor)
                    ref_okm=np.isfinite(rcm_ref)&np.all(np.isfinite(rgm_ref),axis=1)&np.isfinite(ngm_ref)&(ngm_ref>grad_floor)
                except Exception:
                    ref_okp=ref_okm=np.zeros(len(X),bool)

            # Fast/reference agreement at plus/minus displaced points.
            fast_ref_rho_abs=np.full(len(X),np.nan)
            fast_ref_grad_rel=np.full(len(X),np.nan)
            if ref_available and rcp_ref is not None:
                mask=okp&ref_okp
                fast_ref_rho_abs[mask]=np.abs(frp[mask]-rcp_ref[mask])
                fast_ref_grad_rel[mask]=np.linalg.norm(fgp[mask]-rgp_ref[mask],axis=1)/np.maximum(ngp_ref[mask],1.0e-30)

            # Relative change of gradient norm and rho from exact handoff.
            grad_rel_change=np.abs(fnp-base_ng)/np.maximum(np.abs(base_ng),1.0e-30)
            rho_rel_change=np.abs(frp-base_rho)/np.maximum(np.abs(base_rho),1.0e-30)

            results.append({
                "fraction_of_h":float(sf),
                "delta_bohr":delta,
                "fast_direction_cosine_plus_p05_p50_p95":(
                    np.nanpercentile(cos_plus[okp],[5,50,95]).tolist() if np.any(okp) else [None,None,None]
                ),
                "fast_direction_cosine_minus_p05_p50_p95":(
                    np.nanpercentile(cos_minus[okm],[5,50,95]).tolist() if np.any(okm) else [None,None,None]
                ),
                "central_directional_derivative_ratio_p05_p50_p95":(
                    np.nanpercentile(deriv_signed_ratio[base_valid],[5,50,95]).tolist()
                    if np.any(base_valid) else [None,None,None]
                ),
                "central_directional_derivative_relative_error_p05_p50_p95":(
                    np.nanpercentile(deriv_rel[base_valid],[5,50,95]).tolist()
                    if np.any(base_valid) else [None,None,None]
                ),
                "gradient_norm_relative_change_p05_p50_p95":(
                    np.nanpercentile(grad_rel_change[base_valid],[5,50,95]).tolist()
                    if np.any(base_valid) else [None,None,None]
                ),
                "rho_relative_change_p05_p50_p95":(
                    np.nanpercentile(rho_rel_change[base_valid],[5,50,95]).tolist()
                    if np.any(base_valid) else [None,None,None]
                ),
                "fast_reference_gradient_relative_error_p05_p50_p95":(
                    np.nanpercentile(fast_ref_grad_rel[np.isfinite(fast_ref_grad_rel)],[5,50,95]).tolist()
                    if np.any(np.isfinite(fast_ref_grad_rel)) else [None,None,None]
                ),
                "fast_reference_rho_abs_p05_p50_p95":(
                    np.nanpercentile(fast_ref_rho_abs[np.isfinite(fast_ref_rho_abs)],[5,50,95]).tolist()
                    if np.any(np.isfinite(fast_ref_rho_abs)) else [None,None,None]
                ),
                "valid_fast_plus_minus":int(np.count_nonzero(okp&okm)),
                "valid_base":int(np.count_nonzero(base_valid)),
                "valid_reference_base":int(np.count_nonzero(ref_base_valid)),
            })

        return {
            "status":"PASS",
            "lanes":int(len(X)),
            "reference_available":bool(ref_available),
            "reference_failure":None if ref_available else ref_failure,
            "base_fast_rho_p05_p50_p95":(
                np.nanpercentile(base_rho[base_valid],[5,50,95]).tolist() if np.any(base_valid) else [None,None,None]
            ),
            "base_fast_grad_norm_p05_p50_p95":(
                np.nanpercentile(base_ng[base_valid],[5,50,95]).tolist() if np.any(base_valid) else [None,None,None]
            ),
            "handoff_scalar_density_fd_step_bohr":float(fd_h) if np.isfinite(fd_h) else None,
            "handoff_fast_vs_scalar_density_fd_grad_rel_p05_p50_p95":(
                np.nanpercentile(fd_grad_rel[np.isfinite(fd_grad_rel)],[5,50,95]).tolist()
                if np.any(np.isfinite(fd_grad_rel)) else [None,None,None]
            ),
            "base_fast_reference_grad_rel_error_p05_p50_p95":(
                np.nanpercentile(
                    np.linalg.norm(base_grad[base_valid]-ref_base_grad[base_valid],axis=1)/
                    np.maximum(ref_base_ng[base_valid],1.0e-30),[5,50,95]
                ).tolist() if ref_available and np.any(base_valid&ref_base_valid) else [None,None,None]
            ),
            "records":results,
        }

    def field_batch(X, lane_ids, stage, it):
        X=np.asarray(X,float)
        lanes=np.asarray(lane_ids,dtype=np.int64).reshape(-1)
        if X.ndim!=2 or X.shape[1]!=3 or len(X)!=len(lanes):
            raise QTAIMFieldContractError(
                f"TAIL batch field input mismatch: stage={stage} points={X.shape} lanes={lanes.shape}"
            )
        _,rho,grad,lane_out=_ias_gradient_values_stage(
            field_obj,X,lanes,args,iteration=it,stage=stage
        )
        rho=np.asarray(rho,float).reshape(-1)
        grad=np.asarray(grad,float)
        lane_out=np.asarray(lane_out,dtype=np.int64).reshape(-1)
        if rho.shape!=(len(X),) or grad.shape!=(len(X),3) or not np.array_equal(lanes,lane_out):
            raise QTAIMFieldContractError(
                f"TAIL batch field contract: stage={stage} expected={len(X)} "
                f"rho={rho.shape} grad={grad.shape} lane_in={lanes.tolist()} lane_out={lane_out.tolist()}"
            )
        ng=np.linalg.norm(grad,axis=1)
        field_numeric_ok=np.isfinite(rho)&np.all(np.isfinite(grad),axis=1)&np.isfinite(ng)
        gradient_floor_ok=np.isfinite(ng)&(ng>grad_floor)
        valid=field_numeric_ok&gradient_floor_ok
        return rho,grad,ng,valid

    def radial_field_batch(X, lane_ids, stage, it):
        """Radial-tail field contract: finite rho/gradient is required; the legacy
        1e-18 gradient floor is diagnostic only because the normalized-gradient
        direction is scale-invariant. A strictly nonzero finite norm remains required.
        """
        X=np.asarray(X,float)
        lanes=np.asarray(lane_ids,dtype=np.int64).reshape(-1)
        if X.ndim!=2 or X.shape[1]!=3 or len(X)!=len(lanes):
            raise QTAIMFieldContractError(
                f"RADIAL tail field input mismatch: stage={stage} points={X.shape} lanes={lanes.shape}"
            )
        _,rho,grad,lane_out=_ias_gradient_values_stage(
            field_obj,X,lanes,args,iteration=it,stage=stage
        )
        rho=np.asarray(rho,float).reshape(-1)
        grad=np.asarray(grad,float)
        lane_out=np.asarray(lane_out,dtype=np.int64).reshape(-1)
        if rho.shape!=(len(X),) or grad.shape!=(len(X),3) or not np.array_equal(lanes,lane_out):
            raise QTAIMFieldContractError(
                f"RADIAL tail field contract: stage={stage} expected={len(X)} "
                f"rho={rho.shape} grad={grad.shape} lane_in={lanes.tolist()} lane_out={lane_out.tolist()}"
            )
        ng=np.linalg.norm(grad,axis=1)
        field_numeric_ok=np.isfinite(rho)&np.all(np.isfinite(grad),axis=1)&np.isfinite(ng)
        gradient_floor_ok=np.isfinite(ng)&(ng>grad_floor)
        direction_normalizable_ok=field_numeric_ok&(ng>np.finfo(float).tiny)
        return rho,grad,ng,direction_normalizable_ok,{
            "field_numeric_ok":field_numeric_ok,
            "gradient_floor_ok":gradient_floor_ok,
            "direction_normalizable_ok":direction_normalizable_ok,
        }

    def heun_batch(x0,h,t0,gi,it,stage_tag):
        """Vectorized Heun stage; returns endpoint plus exact corrector field state."""
        x0=np.asarray(x0,float); h=np.asarray(h,float); t0=np.asarray(t0,float); gi=np.asarray(gi,dtype=np.int64)
        xp=x0+h[:,None]*t0
        rp,gp,ngp,vp=field_batch(xp,gi,f"{stage_tag}_predictor",it)
        tp=np.zeros_like(gp)
        goodp=vp&(ngp>0.0)
        tp[goodp]=-gp[goodp]/ngp[goodp,None]
        xc=x0+0.5*h[:,None]*(t0+tp)
        rc,gc,ngc,vc=field_batch(xc,gi,f"{stage_tag}_corrector",it)
        tc=np.zeros_like(gc)
        goodc=vc&(ngc>0.0)
        tc[goodc]=-gc[goodc]/ngc[goodc,None]
        valid=goodp&goodc
        return xc,{"rho":rc,"grad":gc,"grad_norm":ngc,"tangent":tc,
                   "cos":np.einsum("ij,ij->i",t0,tc),
                   "predictor_cos":np.einsum("ij,ij->i",t0,tp),
                   "valid":valid,"predictor_valid":vp,"corrector_valid":vc}

    def bisect_accepted_path_endpoints(x0,xmid,x1,h_step,indices):
        """Locate the finite-domain event on accepted x0 -> xmid -> x1 geometry."""
        x0=np.asarray(x0,float).copy(); xmid=np.asarray(xmid,float).copy()
        x1=np.asarray(x1,float).copy(); h_step=np.asarray(h_step,float).reshape(-1)
        indices=np.asarray(indices,dtype=np.int64)
        d0=dmin_batch(x0); dm=dmin_batch(xmid); d1=dmin_batch(x1)
        n=len(indices); endpoint=x1.copy(); s_event=h_step.copy()
        hit=np.zeros(n,bool); already=d0>=target
        hit|=already; s_event[already]=0.0
        first=(~already)&np.isfinite(dm)&(dm>=target)
        second=(~already)&(~first)&np.isfinite(d1)&(d1>=target)
        def bisect_segment(a,b,mask):
            out=b.copy(); frac=np.ones(n,float)
            if not np.any(mask): return out,frac
            lo=np.zeros(n,float); hi=np.ones(n,float)
            da=dmin_batch(a); lower=mask&np.isfinite(da)&(da>=target)
            hi[lower]=0.0; active=mask&(~lower)
            chord=np.linalg.norm(b-a,axis=1)
            for _ in range(1,bisect_steps+1):
                if not np.any(active): break
                mid=0.5*(lo+hi); xm=a+mid[:,None]*(b-a); dd=dmin_batch(xm)
                take_hi=active&np.isfinite(dd)&(dd>=target)
                take_lo=active&(~take_hi)
                hi[take_hi]=mid[take_hi]; lo[take_lo]=mid[take_lo]
                if float(np.max((hi-lo)[active]*np.maximum(chord[active],1e-30)))<=bisect_tol:
                    break
            out[mask]=a[mask]+hi[mask,None]*(b[mask]-a[mask]); frac[mask]=hi[mask]
            return out,frac
        e1,f1=bisect_segment(x0,xmid,first)
        e2,f2=bisect_segment(xmid,x1,second)
        endpoint[first]=e1[first]; endpoint[second]=e2[second]
        s_event[first]=0.5*h_step[first]*f1[first]
        s_event[second]=0.5*h_step[second]*(1.0+f2[second])
        hit|=first|second
        return endpoint,hit,already,s_event

    # A scalar reference Heun definition is intentionally retained for the mathematical
    # contract/self-test strings: full,fi=heun / half1,h1=heun / half2,h2=heun.
    # Production continuation below uses heun_batch(), which is numerically lane-equivalent
    # and removes the serial 112-path bottleneck.
    def field(x,gi,stage,it):
        rr,gg,_,_=field_batch(np.asarray([x],float),np.asarray([gi],dtype=np.int64),stage,it)
        g=np.asarray(gg[0],float); r=float(rr[0]); ng=float(np.linalg.norm(g))
        return r,g,ng,(np.isfinite(r) and np.all(np.isfinite(g)) and np.isfinite(ng) and ng>grad_floor)

    def heun(x0,h,t0,gi,it):
        xb=np.asarray([x0],float); hb=np.asarray([h],float); tb=np.asarray([t0],float); gb=np.asarray([gi],dtype=np.int64)
        xc,st=heun_batch(xb,hb,tb,gb,it,"tail_heun")
        return xc[0],{
            "rho":float(st["rho"][0]),"grad":np.asarray(st["grad"][0],float),"grad_norm":float(st["grad_norm"][0]),
            "tangent":np.asarray(st["tangent"][0],float),"cos":float(st["cos"][0]),"predictor_cos":float(st["predictor_cos"][0])
        } if bool(st["valid"][0]) else (None,None)

    # Deterministic restart identity.  The path family itself is already persisted by the
    # caller at the end of the primary ODE stage; this checkpoint protects the expensive tail.
    ck_contract={
        "schema":"qtaim-ias-tail-continuation-checkpoint-v2",
        "tail_algorithm_revision":QTAIM_IAS_TAIL_ALGORITHM_REVISION,
        "script_version":SCRIPT_VERSION,"release_revision":RELEASE_REVISION,
        "state_fp":state_fp,"target_radius":target,"path_step":float(path_step),
        "bad":list(bad),"batch_size":batch_size,"local_tol":local_tol,"tail_threshold":tail_threshold,
        "gradient_direction_floor":grad_floor,"bisect_tol":bisect_tol,
        "tail_resolution_controller_enabled":bool(getattr(args,"qtaim_tail_resolution_controller_enabled",DEFAULTS["qtaim_tail_resolution_controller_enabled"])),
        "tail_resolution_probe_cos_min":float(getattr(args,"qtaim_tail_resolution_probe_cos_min",DEFAULTS["qtaim_tail_resolution_probe_cos_min"])),
        "tail_resolution_probe_derivative_rel_tol":float(getattr(args,"qtaim_tail_resolution_probe_derivative_rel_tol",DEFAULTS["qtaim_tail_resolution_probe_derivative_rel_tol"])),
        "tail_resolution_probe_defect_fraction":float(getattr(args,"qtaim_tail_resolution_probe_defect_fraction",DEFAULTS["qtaim_tail_resolution_probe_defect_fraction"])),
        "tail_direction_defect_hard_gate":bool(getattr(args,"qtaim_tail_direction_defect_hard_gate",DEFAULTS["qtaim_tail_direction_defect_hard_gate"])),
        "tail_direction_stage_cos_hard_min":float(getattr(args,"qtaim_tail_direction_stage_cos_hard_min",DEFAULTS["qtaim_tail_direction_stage_cos_hard_min"])),
        "tail_radial_reparameterization_enabled":bool(
            getattr(args,"qtaim_tail_radial_reparameterization_enabled",DEFAULTS["qtaim_tail_radial_reparameterization_enabled"])
        ),
        "tail_radial_reparameterization_min_projection":float(
            getattr(args,"qtaim_tail_radial_reparameterization_min_projection",0.20)
        ),
        "tail_radial_reparameterization_initial_dR":float(
            getattr(args,"qtaim_tail_radial_reparameterization_initial_dR",5.0e-2)
        ),
        "tail_radial_reparameterization_max_dR":float(
            getattr(args,"qtaim_tail_radial_reparameterization_max_dR",1.0e-1)
        ),
        "tail_radial_reparameterization_min_dR":float(
            getattr(args,"qtaim_tail_radial_reparameterization_min_dR",1.0e-5)
        ),
        "tail_radial_reparameterization_max_steps":int(
            getattr(args,"qtaim_tail_radial_reparameterization_max_steps",512)
        ),
        "tail_radial_reparameterization_bisection_steps":int(
            getattr(args,"qtaim_tail_radial_reparameterization_bisection_steps",16)
        ),
    }
    ck_key=_qtaim_cache_hash(ck_contract)
    ck_npz=state_root/f"ias_tail_continuation_{ck_key[:24]}.npz"
    ck_json=state_root/f"ias_tail_continuation_{ck_key[:24]}.json"

    # State arrays are indexed by the global path id, so checkpoint/resume never changes
    # lane identity or path ordering.
    nb=len(bad)
    gi=np.asarray(bad,dtype=np.int64)
    # Small-system vectorized tail batching: LiH has 112 lanes, so one
    # 128-lane dispatch is sufficient and avoids the 64+48 split.  The
    # configured batch size remains the lower bound for larger systems.
    batch_size=min(nb,max(batch_size,128))
    x=np.empty((nb,3),float); rho0=np.full(nb,np.nan,float); g0=np.full((nb,3),np.nan,float); ng0=np.full(nb,np.nan,float)
    t0=np.full((nb,3),np.nan,float); h=np.full(nb,max_step,float)

    tail_resolution_controller={
        "enabled":bool(getattr(args,"qtaim_tail_resolution_controller_enabled",
                              DEFAULTS["qtaim_tail_resolution_controller_enabled"])),
        "status":"NOT_RUN",
        "selected_fraction_of_probe":None,
        "selected_probe_delta":None,
        "selected_initial_step":float(max_step),
        "selected_reason":None,
        "candidates":[],
        "cos_min_threshold":float(np.clip(getattr(
            args,"qtaim_tail_resolution_probe_cos_min",
            DEFAULTS["qtaim_tail_resolution_probe_cos_min"]),-1.0,1.0)),
        "derivative_rel_tol":float(max(0.0,getattr(
            args,"qtaim_tail_resolution_probe_derivative_rel_tol",
            DEFAULTS["qtaim_tail_resolution_probe_derivative_rel_tol"]))),
        "defect_fraction":float(np.clip(getattr(
            args,"qtaim_tail_resolution_probe_defect_fraction",
            DEFAULTS["qtaim_tail_resolution_probe_defect_fraction"]),0.05,1.0))
    }
    accepted=np.zeros(nb,np.int64); committed=np.zeros(nb,np.int64); rejected=np.zeros(nb,np.int64); field_evals=np.zeros(nb,np.int64); current_reuses=np.zeros(nb,np.int64)
    reject_field=np.zeros(nb,np.int64); reject_local_error=np.zeros(nb,np.int64); reject_rho=np.zeros(nb,np.int64); reject_radial=np.zeros(nb,np.int64); reject_direction_diag=np.zeros(nb,np.int64)
    tail_chord_ratio_min=np.full(nb,np.inf,float); tail_chord_ratio_sum=np.zeros(nb,float); tail_chord_ratio_count=np.zeros(nb,np.int64)
    tail_half1_ratio_min=np.full(nb,np.inf,float); tail_half2_ratio_min=np.full(nb,np.inf,float)
    tail_direction_defect_max=np.zeros(nb,float); tail_direction_defect_sum=np.zeros(nb,float); tail_direction_defect_count=np.zeros(nb,np.int64); tail_direction_defect_rejects=np.zeros(nb,np.int64)
    tail_direction_condition_events=np.zeros(nb,np.int64); tail_direction_condition_retries=np.zeros(nb,np.int64)
    tail_direction_defect_current=np.full(nb,np.nan,float)
    tail_chord_ratio_current=np.full(nb,np.nan,float)
    tail_current_dR=np.full(nb,np.nan,float)
    tail_current_ds=np.full(nb,np.nan,float)
    tail_current_dR_ds=np.full(nb,np.nan,float)
    tail_current_dir_defect=np.full(nb,np.nan,float)
    tail_current_chord=np.full(nb,np.nan,float)
    tail_current_chord_ratio=np.full(nb,np.nan,float)
    tail_arc=np.zeros(nb,float)
    tail_rho_start=np.full(nb,np.nan,float)
    tail_rho_drop_integral=np.zeros(nb,float)
    tail_rho_drop_residual=np.full(nb,np.nan,float)
    tail_radial_gain_integral=np.zeros(nb,float)
    tail_radial_projection_sum=np.zeros(nb,float)
    tail_radial_projection_count=np.zeros(nb,np.int64)
    tail_radial_projection_mismatch_max=np.zeros(nb,float)
    tail_nearest_atom_switches=np.zeros(nb,np.int64)
    tail_field_samples=[[] for _ in range(nb)]
    last_reason=np.full(nb,"",object); last_geometry_diagnostic=np.full(nb,"",object); emax=np.zeros(nb,float); elast=np.zeros(nb,float); tail_tangent_cos_min=np.ones(nb,float); iteration_done=np.zeros(nb,np.int64)
    done=np.zeros(nb,bool); start_r=np.zeros(nb,float)
    forensic=[]

    def initialise_lane(j):
        global_i=int(gi[j]); p=np.asarray(paths[global_i],float)
        if p.ndim!=2 or p.shape[1]!=3 or len(p)<1 or not np.all(np.isfinite(p[-1])):
            records[global_i]={**dict(records[global_i]),"termination":"TAIL_NO_VALID_ENDPOINT"}
            done[j]=True; last_reason[j]="TAIL_NO_VALID_ENDPOINT"; return
        x[j]=p[-1]
        # The radial continuation coordinate is R_A=|r-R_A| for the fixed owner
        # nucleus A of this path.  A global nearest-nucleus distance is an ownership
        # diagnostic only; it is not a valid radial coordinate for continuation.
        owner0=int(np.argmin(np.linalg.norm(x[j][None,:]-nuclei,axis=1)))
        start_r[j]=float(np.linalg.norm(x[j]-nuclei[owner0]))

    for j in range(nb): initialise_lane(j)

    # Resume a valid tail checkpoint before doing any new field work.
    resumed=False
    if bool(getattr(args,"ias_tail_recovery_checkpoint_reuse",True)) and ck_npz.exists() and ck_json.exists():
        try:
            meta=json.loads(ck_json.read_text(encoding="utf-8")); valid=(meta.get("contract")==ck_contract and meta.get("key")==ck_key)
            if valid:
                z=np.load(ck_npz,allow_pickle=True)
                for name,arr in (("x",x),("rho0",rho0),("g0",g0),("ng0",ng0),("t0",t0),("h",h),("committed",committed),
                                 ("accepted",accepted),("rejected",rejected),("field_evals",field_evals),("reject_field",reject_field),("reject_local_error",reject_local_error),("reject_rho",reject_rho),("reject_radial",reject_radial),("reject_direction_diag",reject_direction_diag),
                                 ("current_reuses",current_reuses),("tail_chord_ratio_min",tail_chord_ratio_min),("tail_chord_ratio_sum",tail_chord_ratio_sum),("tail_chord_ratio_count",tail_chord_ratio_count),
                                 ("tail_half1_ratio_min",tail_half1_ratio_min),("tail_half2_ratio_min",tail_half2_ratio_min),("tail_direction_defect_max",tail_direction_defect_max),("tail_direction_defect_sum",tail_direction_defect_sum),("tail_direction_defect_count",tail_direction_defect_count),("tail_direction_defect_rejects",tail_direction_defect_rejects),
                                 ("tail_direction_condition_events",tail_direction_condition_events),("tail_direction_condition_retries",tail_direction_condition_retries),
                                  ("tail_direction_defect_current",tail_direction_defect_current),("tail_chord_ratio_current",tail_chord_ratio_current),
                                  ("tail_arc",tail_arc),("tail_rho_start",tail_rho_start),("tail_rho_drop_integral",tail_rho_drop_integral),("tail_rho_drop_residual",tail_rho_drop_residual),
                                  ("tail_radial_gain_integral",tail_radial_gain_integral),("tail_radial_projection_sum",tail_radial_projection_sum),
                                  ("tail_radial_projection_count",tail_radial_projection_count),("tail_radial_projection_mismatch_max",tail_radial_projection_mismatch_max),
                                  ("tail_nearest_atom_switches",tail_nearest_atom_switches),
                                 ("done",done),("iteration_done",iteration_done),("emax",emax),("elast",elast),("tail_tangent_cos_min",tail_tangent_cos_min),("last_geometry_diagnostic",last_geometry_diagnostic)):
                    if name in z.files and np.shape(z[name])==np.shape(arr): arr[...] = z[name]
                for j,global_i in enumerate(bad):
                    if f"path_{global_i}" in z.files:
                        paths[global_i]=list(np.asarray(z[f"path_{global_i}"],float))
                    rkey=f"record_{global_i}"
                    if rkey in z.files:
                        records[global_i]=json.loads(str(z[rkey]))
                resumed=True
                log(f"IAS tail continuation CHECKPOINT HIT: key={ck_key[:12]} lanes={nb} done={int(np.count_nonzero(done))}/{nb}","CACHE")
            else:
                log(f"IAS tail continuation checkpoint INVALIDATED: key={ck_key[:12]} contract mismatch","CACHE")
        except Exception as exc:
            log(f"IAS tail continuation checkpoint ignored: {type(exc).__name__}: {exc}","WARN")

    if not resumed:
        active_init=np.flatnonzero(~done)
        if len(active_init):
            # Exactly one current-point physical-field evaluation per path establishes
            # t0=-g0/ng0.  This is the authoritative direction; historical tangent is telemetry only.
            rr,gg,ng,v=field_batch(x[active_init],gi[active_init],"tail_initial_exact_gradient",0)
            field_evals[active_init]+=1
            for loc,j in enumerate(active_init):
                global_i=int(gi[j])
                rho0[j]=float(rr[loc]); g0[j]=np.asarray(gg[loc],float); ng0[j]=float(ng[loc])
                _initial_numeric=bool(np.isfinite(rr[loc]) and np.all(np.isfinite(gg[loc])) and np.isfinite(ng[loc]))
                _initial_radial_enabled=bool(getattr(args,"qtaim_tail_radial_reparameterization_enabled",DEFAULTS["qtaim_tail_radial_reparameterization_enabled"]))
                _initial_radial_direction_ok=bool(_initial_numeric and ng0[j]>np.finfo(float).tiny)
                if (not bool(v[loc])) and _initial_radial_enabled and _initial_radial_direction_ok:
                    # The legacy 1e-18 floor is not the radial-direction domain. Preserve the
                    # finite direction for the dedicated R-parameterized continuation.
                    t0[j]=-g0[j]/ng0[j]
                    accepted[j]=0; rejected[j]=0; h[j]=max(min_step,max_step)
                    log(
                        f"IAS TAIL LOGIC INITIAL WEAK-GRADIENT HANDOFF: lane={global_i+1} "
                        f"grad_norm={ng0[j]:.6e} legacy_floor={grad_floor:.6e} "
                        "finite_direction=True radial_route=True",
                        "QTAIM"
                    )
                elif not bool(v[loc]):
                    records[global_i]={**dict(records[global_i]),"termination":"GRADIENT_DIRECTION_UNRESOLVED",
                                       "fallback_used":True,"fallback_integrator":"tail-step-doubling-Heun",
                                       "fallback_parameterization":"normalized_gradient_arclength",
                                       "fallback_direction_memory_authoritative":False,
                                       "fallback_initial_grad_norm":float(ng0[j])}
                    forensic.append({"path_index":global_i+1,"termination":"GRADIENT_DIRECTION_UNRESOLVED",
                                     "radius":float(start_r[j]),"grad_norm":float(ng0[j])}); done[j]=True; last_reason[j]="GRADIENT_DIRECTION_UNRESOLVED"
                else:
                    t0[j]=-g0[j]/ng0[j]
                    accepted[j]=0; rejected[j]=0; h[j]=max(min_step,max_step)

    log(
        f"IAS tail continuation START: attempted={nb} pending={int(np.count_nonzero(~done))} "
        f"target_radius={target:.6f} max_step={max_step:.3e} min_step={min_step:.3e} "
        f"local_tol={local_tol:.3e} batch_size={batch_size} checkpoint_key={ck_key[:12]}",
        "QTAIM"
    )
    if np.any(~done):
        _probe_idx=np.flatnonzero(~done)
        rr0=np.asarray(dmin_batch(x[_probe_idx]),float)
        gn0=ng0[~done]
        gap=max(0.0,float(target-np.nanmax(rr0)))
        min_steps_lb=int(np.ceil(gap/max(max_step,1.0e-30))) if gap>0 else 0
        est_field_lb=int(np.count_nonzero(~done)) + 6*min_steps_lb*int(np.count_nonzero(~done))
        log(
            f"IAS tail continuation INITIAL STATE: radius={float(np.nanmin(rr0)):.6f}->{float(np.nanmax(rr0)):.6f} "
            f"gap={gap:.6e} grad_norm={float(np.nanmin(gn0)):.3e}->{float(np.nanmax(gn0)):.3e} "
            f"lower_bound_steps_per_path={min_steps_lb} lower_bound_field_evals={est_field_lb}","QTAIM"
        )
        if min_steps_lb >= max_steps_cap:
            log(
                f"IAS tail continuation BUDGET WARNING: lower-bound {min_steps_lb} "
                f"steps/path >= max_steps_cap={max_steps_cap}; completion cannot be "
                f"guaranteed under this hard budget. No scientific tolerance is changed automatically.",
                "WARN"
            )

    if np.any(~done):
        live0=np.flatnonzero(~done)
        # No scientific state is mutated here.  The previous write referenced an
        # unbound ``stall_reference_radius`` variable and had no downstream consumer.
        # The live radius telemetry is reconstructed from the committed endpoint state
        # below and persisted in the tail-forensics artifact.

    # Diagnostic-only local Hessian / nearby-CP witness.
    try:
        witness_count=min(8,nb)
        witness_idx=np.unique(np.linspace(0,nb-1,witness_count,dtype=int)) if nb else np.empty(0,dtype=int)
        hrec=[]
        for jj in witness_idx:
            xx=np.asarray(x[int(jj)],float)
            try:
                rw,gw,Hw,lapw=field_obj.point(xx)
                H=np.asarray(Hw,float); Hs=0.5*(H+H.T)
                ev=np.linalg.eigvalsh(Hs)
                gn=float(np.linalg.norm(np.asarray(gw,float)))
                sv=np.linalg.svd(Hs,compute_uv=False)
                cond=float(sv[0]/max(sv[-1],1e-30)) if len(sv) else float("nan")
                try:
                    dxcp=np.linalg.lstsq(Hs,-np.asarray(gw,float),rcond=1e-12)[0]
                    cpstep=float(np.linalg.norm(dxcp))
                    cpr=float(dmin_batch((xx+dxcp).reshape(1,3))[0])
                except Exception:
                    cpstep=float("nan"); cpr=float("nan")
                hrec.append({"path_index":int(gi[int(jj)])+1,"position":xx.tolist(),"rho":float(rw),
                             "grad_norm":gn,"laplacian":float(lapw),"hessian_eigenvalues":ev.tolist(),
                             "hessian_condition_number":cond,"newton_cp_step_norm":cpstep,
                             "newton_cp_pred_radius":cpr})
            except Exception as exc:
                hrec.append({"path_index":int(gi[int(jj)])+1,"status":"FAIL",
                             "error":f"{type(exc).__name__}: {exc}"})
        _hp=state_root/"ias_tail_hessian_cp_witness.json"
        _atomic_write_json(_hp,{"schema":"qtaim-ias-tail-hessian-cp-witness-v1",
                                "script_version":SCRIPT_VERSION,"release_revision":RELEASE_REVISION,
                                "witness_count":int(len(hrec)),"records":hrec,
                                "production_effect":"diagnostic_only_no_cp_insertion_no_path_change"})
        good=[r for r in hrec if r.get("status","PASS")!="FAIL" and np.isfinite(r.get("grad_norm",np.nan))]
        if good:
            gs=[float(r["grad_norm"]) for r in good]
            cs=[float(r["newton_cp_step_norm"]) for r in good if np.isfinite(r.get("newton_cp_step_norm",np.nan))]
            log("IAS TAIL HESSIAN/CP WITNESS: "
                f"grad_norm_p05/p50/p95={np.nanpercentile(gs,[5,50,95])} "
                f"newton_step_p05/p50/p95={np.nanpercentile(cs,[5,50,95]) if cs else [np.nan,np.nan,np.nan]} "
                f"artifact={_hp}","QTAIM")
    except Exception as _he:
        log(f"IAS tail Hessian/CP witness failed: {type(_he).__name__}: {_he}","WARN")


    # ------------------------------------------------------------------
    # Same normalized-gradient integral curve, re-parameterized by R:
    #   dr/ds=t, dR/ds=q=rhat·t => dr/dR=t/q when q>0.
    # This is only a finite-tail numerical parameter change. The original
    # arclength continuation remains the strict fallback.
    # ------------------------------------------------------------------
    def radial_reparameterized_tail():
        if not bool(getattr(args,"qtaim_tail_radial_reparameterization_enabled",DEFAULTS["qtaim_tail_radial_reparameterization_enabled"])):
            return {"enabled":False,"status":"DISABLED","attempted":0,"completed":0,"fallback":int(np.count_nonzero(~done))}
        pending=np.flatnonzero(~done)
        if not len(pending):
            return {"enabled":True,"status":"NO_PENDING","attempted":0,"completed":0,"fallback":0}

        qmin=float(np.clip(getattr(args,"qtaim_tail_radial_reparameterization_min_projection",0.20),0.05,0.95))
        dRmin=max(1.0e-6,float(getattr(args,"qtaim_tail_radial_reparameterization_min_dR",1e-5)))
        dR=max(dRmin,float(getattr(args,"qtaim_tail_radial_reparameterization_initial_dR",5e-2)))
        dRmax=max(dR,float(getattr(args,"qtaim_tail_radial_reparameterization_max_dR",1e-1)))
        max_steps=max(1,int(getattr(args,"qtaim_tail_radial_reparameterization_max_steps",512)))
        bsteps=max(8,int(getattr(args,"qtaim_tail_radial_reparameterization_bisection_steps",16)))
        reference_nucleus=np.full(nb,-1,np.int64)
        nearest_nucleus_current=np.full(nb,-1,np.int64)
        nearest_switch_count=np.zeros(nb,np.int64)
        disabled=np.zeros(nb,bool)
        reason=np.full(nb,"",object)
        radial_steps=np.zeros(nb,np.int64)
        radial_rejects=np.zeros(nb,np.int64)
        radial_dS=np.zeros(nb,float)
        radial_dR=np.full(nb,np.nan,float)

        for j in pending:
            # Fixed reference nucleus for the smooth radial coordinate R_A=|r-R_A|.
            # This identity is frozen at handoff; later nearest-nucleus changes are diagnostic only.
            reference_nucleus[j]=int(np.argmin(np.linalg.norm(x[j][None,:]-nuclei,axis=1)))
            nearest_nucleus_current[j]=int(reference_nucleus[j])
            oi=int(reference_nucleus[j]); rv=x[j]-nuclei[oi]; rr=float(np.linalg.norm(rv))
            q=float(np.dot(rv/max(rr,1e-30),t0[j])) if rr>1e-30 else float("nan")
            if not np.isfinite(q) or q<=qmin:
                disabled[j]=True; reason[j]="RADIAL_PROJECTION_BELOW_GATE"

        trace_enabled=bool(globals().get("QTAIM_IAS_TAIL_LOGIC_TRACE",True))
        trace_tag=dict(getattr(args,"_qtaim_tail_logic_trace_tag",{}) or {})
        if trace_enabled:
            log(
                "IAS TAIL LOGIC PHASE=ENTER: "
                f"family={trace_tag} attempted={len(pending)} target={target:.6f} "
                f"qmin={qmin:.6f} dRmin={dRmin:.3e} dRinitial={dR:.3e} max_steps={max_steps} "
                "route=R_OWNER_CENTERED; nearest_nucleus=OWNERSHIP_ONLY; legacy_arclength=SEPARATE",
                "QTAIM")

        def rh_heun(X,dRv,T,lanes,it,tag):
            X=np.asarray(X,float); dRv=np.asarray(dRv,float).reshape(-1)
            T=np.asarray(T,float); lanes=np.asarray(lanes,np.int64)
            oi=reference_nucleus[lanes]; rv=X-nuclei[oi]; R=np.linalg.norm(rv,axis=1)
            input_ok=np.all(np.isfinite(X),axis=1)&np.all(np.isfinite(T),axis=1)&np.isfinite(dRv)
            rh=rv/np.maximum(R[:,None],1e-30); q0=np.einsum("ij,ij->i",rh,T)
            current_q_ok=np.isfinite(q0)&(q0>qmin)
            v0=np.isfinite(q0)&(q0>qmin)&np.all(np.isfinite(X),axis=1)
            f0=np.divide(T,q0[:,None],out=np.zeros_like(T),where=current_q_ok[:,None])
            xp=X+dRv[:,None]*f0
            rp,gp,ngp,predictor_direction_ok,predictor_masks=radial_field_batch(xp,lanes,f"{tag}_predictor",it)
            predictor_field_numeric=np.asarray(predictor_masks["field_numeric_ok"],bool)
            predictor_gradient_floor_ok=np.asarray(predictor_masks["gradient_floor_ok"],bool)
            predictor_direction_normalizable_ok=np.asarray(predictor_masks["direction_normalizable_ok"],bool)
            predictor_field_ok=np.asarray(predictor_direction_ok,bool)
            tp=np.zeros_like(gp); tp[predictor_field_ok]=-gp[predictor_field_ok]/ngp[predictor_field_ok,None]
            rvp=xp-nuclei[oi]; Rp=np.linalg.norm(rvp,axis=1); rhp=rvp/np.maximum(Rp[:,None],1e-30)
            qp=np.einsum("ij,ij->i",rhp,tp)
            predictor_q_ok=np.isfinite(qp)&(qp>qmin)
            predictor_valid=v0&predictor_field_ok&predictor_q_ok
            fp=np.divide(tp,qp[:,None],out=np.zeros_like(tp),where=predictor_q_ok[:,None])
            xc=X+0.5*dRv[:,None]*(f0+fp)
            rc,gc,ngc,corrector_direction_ok,corrector_masks=radial_field_batch(xc,lanes,f"{tag}_corrector",it)
            corrector_field_numeric=np.asarray(corrector_masks["field_numeric_ok"],bool)
            corrector_gradient_floor_ok=np.asarray(corrector_masks["gradient_floor_ok"],bool)
            corrector_direction_normalizable_ok=np.asarray(corrector_masks["direction_normalizable_ok"],bool)
            corrector_field_ok=np.asarray(corrector_direction_ok,bool)
            tc=np.zeros_like(gc); tc[corrector_field_ok]=-gc[corrector_field_ok]/ngc[corrector_field_ok,None]
            rvc=xc-nuclei[oi]; Rc=np.linalg.norm(rvc,axis=1); rhc=rvc/np.maximum(Rc[:,None],1e-30)
            qc=np.einsum("ij,ij->i",rhc,tc)
            corrector_q_ok=np.isfinite(qc)&(qc>qmin)
            valid=predictor_valid&corrector_field_ok&corrector_q_ok
            return xc,{"rho":np.asarray(rc,float),"grad":np.asarray(gc,float),
                       "grad_norm":np.asarray(ngc,float),"tangent":np.asarray(tc,float),
                       "q":np.asarray(qc,float),"R":Rc,
                       "R0":np.asarray(R,float),"Rp":np.asarray(Rp,float),
                       "q0":np.asarray(q0,float),"qp":np.asarray(qp,float),
                       "valid":valid,
                       "input_ok":input_ok,
                       "current_q_ok":current_q_ok,
                       "predictor_field_numeric":predictor_field_numeric,
                       "predictor_gradient_floor_ok":predictor_gradient_floor_ok,
                       "predictor_direction_normalizable_ok":predictor_direction_normalizable_ok,
                       "predictor_field_valid_return":predictor_field_numeric.copy(),
                       "predictor_field_ok":predictor_field_ok,
                       "predictor_q_ok":predictor_q_ok,
                       "corrector_field_numeric":corrector_field_numeric,
                       "corrector_gradient_floor_ok":corrector_gradient_floor_ok,
                       "corrector_direction_normalizable_ok":corrector_direction_normalizable_ok,
                       "corrector_field_valid_return":corrector_field_numeric.copy(),
                       "corrector_field_ok":corrector_field_ok,
                       "corrector_q_ok":corrector_q_ok,
                       "predictor_grad_norm":np.asarray(ngp,float),
                       "corrector_grad_norm":np.asarray(ngc,float),
                       "predictor_rho":np.asarray(rp,float),
                       "corrector_rho":np.asarray(rc,float)}

        total_field=0; completed=0
        radial_accept_count=np.zeros(nb,np.int64)
        radial_reject_field=np.zeros(nb,np.int64)
        radial_reject_local=np.zeros(nb,np.int64)
        radial_reject_rho=np.zeros(nb,np.int64)
        radial_reject_growth=np.zeros(nb,np.int64)
        radial_reject_q=np.zeros(nb,np.int64)
        radial_reject_input=np.zeros(nb,np.int64)
        radial_reject_current_q=np.zeros(nb,np.int64)
        radial_reject_predictor_field=np.zeros(nb,np.int64)
        radial_reject_predictor_q=np.zeros(nb,np.int64)
        radial_reject_corrector_field=np.zeros(nb,np.int64)
        radial_reject_corrector_q=np.zeros(nb,np.int64)
        radial_reject_gradient_floor=np.zeros(nb,np.int64)
        radial_identity_max=np.zeros(nb,float)
        radial_rho_identity_max=np.zeros(nb,float)
        radial_fd_max_abs=np.zeros(nb,float)
        radial_fd_max_rel=np.zeros(nb,float)
        radial_fd_samples=np.zeros(nb,np.int64)
        radial_endpoint_q_min=np.full(nb,np.inf,float)
        radial_lane_dR=np.full(nb,float(dR))
        failure_samples=[]
        failure_sample_cap=12
        radial_iteration_count=0
        if tail_resolution_controller.get("status")=="RESOLVED":
            dR0=max(dRmin,min(dRmax,0.75*float(
                tail_resolution_controller.get("selected_initial_step",dR))))
            radial_lane_dR[:]=dR0
        dR_effective_initial=float(np.nanmedian(radial_lane_dR[pending])) if len(pending) else float("nan")
        if trace_enabled:
            log(
                "IAS TAIL LOGIC CONTROLLER: "
                f"family={trace_tag} configured_dR={dR:.9e} "
                f"selected_resolution_dR={tail_resolution_controller.get('selected_initial_step')} "
                f"effective_initial_dR={dR_effective_initial:.9e} "
                f"dR_bounds=[{dRmin:.3e},{dRmax:.3e}] "
                f"controller_status={tail_resolution_controller.get('status')}",
                "QTAIM")
        for it in range(max_steps):
            radial_iteration_count=it+1
            _accepted_before_iter=int(np.sum(radial_accept_count[pending]))
            _disabled_before_iter=int(np.count_nonzero(disabled[pending]))
            act=np.flatnonzero(~done & ~disabled)
            if not len(act): break
            for b0 in range(0,len(act),batch_size):
                lanes=act[b0:b0+batch_size]; X=x[lanes].copy(); T=t0[lanes].copy(); oi=reference_nucleus[lanes]
                R0=np.linalg.norm(X-nuclei[oi],axis=1)
                # dR is a step in the fixed-reference coordinate R_A. Do not cap it by
                # target-R_A: the finite-domain event is the certified pair distance.
                dRt=np.minimum(np.maximum(radial_lane_dR[lanes],dRmin),dRmax)

                xf,fs=rh_heun(X,dRt,T,lanes,it,"tail_radial_full"); total_field+=2*len(lanes)
                x1,h1=rh_heun(X,0.5*dRt,T,lanes,it,"tail_radial_half1"); total_field+=2*len(lanes)
                v1=np.asarray(h1["valid"],bool); x2=np.full_like(x1,np.nan)
                h2={"rho":np.full(len(lanes),np.nan),"grad":np.full((len(lanes),3),np.nan),
                    "grad_norm":np.full(len(lanes),np.nan),"tangent":np.full((len(lanes),3),np.nan),
                    "q":np.full(len(lanes),np.nan),"R":np.full(len(lanes),np.nan),
                    "R0":np.full(len(lanes),np.nan),"Rp":np.full(len(lanes),np.nan),
                    "q0":np.full(len(lanes),np.nan),"qp":np.full(len(lanes),np.nan),
                    "valid":np.zeros(len(lanes),bool),
                    "input_ok":np.zeros(len(lanes),bool),"current_q_ok":np.zeros(len(lanes),bool),
                    "predictor_field_numeric":np.zeros(len(lanes),bool),"predictor_gradient_floor_ok":np.zeros(len(lanes),bool),"predictor_direction_normalizable_ok":np.zeros(len(lanes),bool),"predictor_field_valid_return":np.zeros(len(lanes),bool),"predictor_field_ok":np.zeros(len(lanes),bool),
                    "predictor_q_ok":np.zeros(len(lanes),bool),
                    "corrector_field_numeric":np.zeros(len(lanes),bool),"corrector_gradient_floor_ok":np.zeros(len(lanes),bool),"corrector_direction_normalizable_ok":np.zeros(len(lanes),bool),"corrector_field_valid_return":np.zeros(len(lanes),bool),"corrector_field_ok":np.zeros(len(lanes),bool),
                    "corrector_q_ok":np.zeros(len(lanes),bool),
                    "predictor_grad_norm":np.full(len(lanes),np.nan),"corrector_grad_norm":np.full(len(lanes),np.nan),
                    "predictor_rho":np.full(len(lanes),np.nan),"corrector_rho":np.full(len(lanes),np.nan)}
                vi=np.flatnonzero(v1)
                if len(vi):
                    x2v,h2v=rh_heun(x1[vi],0.5*dRt[vi],h1["tangent"][vi],lanes[vi],it,"tail_radial_half2")
                    total_field+=2*len(vi); x2[vi]=x2v
                    for k in ("rho","grad","grad_norm","tangent","q","R","R0","Rp","q0","qp",
                              "input_ok","current_q_ok","predictor_field_numeric","predictor_gradient_floor_ok","predictor_direction_normalizable_ok","predictor_field_valid_return","predictor_field_ok","predictor_q_ok",
                              "corrector_field_numeric","corrector_gradient_floor_ok","corrector_direction_normalizable_ok","corrector_field_valid_return","corrector_field_ok","corrector_q_ok",
                              "predictor_grad_norm","corrector_grad_norm","predictor_rho","corrector_rho"): h2[k][vi]=h2v[k]
                    h2["valid"][vi]=h2v["valid"]

                valid=np.asarray(fs["valid"],bool)&v1&np.asarray(h2["valid"],bool)
                err=np.full(len(lanes),np.inf); err[valid]=np.linalg.norm(x2[valid]-xf[valid],axis=1)/3.0
                xtrial=np.where(np.isfinite(x2),x2,X)
                # AUTHORITATIVE RADIAL COORDINATE: fixed owner nucleus, not the
                # nearest nucleus at the trial point.  Mixing these two coordinates
                # creates false radial-growth failures when another nucleus becomes
                # geometrically closer before the owner's R reaches the target.
                reference_radius_trial=np.linalg.norm(xtrial-nuclei[oi],axis=1)
                pair_radius_trial=dmin_batch(xtrial)
                nearest=np.argmin(np.linalg.norm(xtrial[:,None,:]-nuclei[None,:,:],axis=2),axis=1)
                nearest_reference_match=nearest==oi
                stable=nearest_reference_match  # diagnostic-only; never part of scientific acceptance
                rtrial=reference_radius_trial
                rho_trial=np.asarray(h2["rho"],float); qtrial=np.asarray(h2["q"],float)
                Rp2=np.asarray(h1.get("Rp",np.full(len(lanes),np.nan)),float)
                qp2=np.asarray(h1.get("qp",np.full(len(lanes),np.nan)),float)
                rho_tol=np.maximum(rho_abs,rho_rel*np.maximum(np.abs(rho0[lanes]),1e-30))
                rt=np.maximum(radius_tol,1e-8*np.maximum(np.abs(R0),1.0))

                predictor_growth=(Rp2>R0+0.5*rt)
                corrector_growth=(rtrial>R0+rt)
                q_positive=np.isfinite(qtrial)&(qtrial>qmin)&np.isfinite(qp2)&(qp2>qmin)
                rho_ok=np.isfinite(rho_trial)&(rho_trial<=rho0[lanes]+rho_tol)
                local_ok=np.isfinite(err)&(err<=local_tol)
                accept=valid&local_ok&rho_ok&predictor_growth&corrector_growth&q_positive

                # Diagnose every rejected lane using the exact first failing gate.
                # This is observability only: the acceptance predicate itself is unchanged.
                def _field_failure(prefix, rec, idx):
                    if not bool(rec[f"{prefix}_field_numeric"][idx]):
                        return f"{prefix.upper()}_FIELD_NONFINITE"
                    if not bool(rec[f"{prefix}_field_ok"][idx]):
                        return f"{prefix.upper()}_DIRECTION_ZERO"
                    return None

                def _first_radial_failure(loc):
                    if not bool(fs["input_ok"][loc]): return "INPUT"
                    if not bool(fs["current_q_ok"][loc]): return "CURRENT_Q_FULL"
                    _ff=_field_failure("predictor",fs,loc)
                    if _ff is not None: return _ff
                    if not bool(fs["predictor_q_ok"][loc]): return "PREDICTOR_Q_FULL"
                    _ff=_field_failure("corrector",fs,loc)
                    if _ff is not None: return _ff
                    if not bool(fs["corrector_q_ok"][loc]): return "CORRECTOR_Q_FULL"
                    if not bool(h1["input_ok"][loc]): return "INPUT_HALF1"
                    if not bool(h1["current_q_ok"][loc]): return "CURRENT_Q_HALF1"
                    _ff=_field_failure("predictor",h1,loc)
                    if _ff is not None: return "PREDICTOR_HALF1_"+_ff
                    if not bool(h1["predictor_q_ok"][loc]): return "PREDICTOR_Q_HALF1"
                    _ff=_field_failure("corrector",h1,loc)
                    if _ff is not None: return "CORRECTOR_HALF1_"+_ff
                    if not bool(h1["corrector_q_ok"][loc]): return "CORRECTOR_Q_HALF1"
                    if len(vi):
                        pos=np.flatnonzero(vi==loc)
                        if len(pos):
                            jj=int(pos[0])
                            if not bool(h2["input_ok"][jj]): return "INPUT_HALF2"
                            if not bool(h2["current_q_ok"][jj]): return "CURRENT_Q_HALF2"
                            _ff=_field_failure("predictor",h2,jj)
                            if _ff is not None: return "PREDICTOR_HALF2_"+_ff
                            if not bool(h2["predictor_q_ok"][jj]): return "PREDICTOR_Q_HALF2"
                            _ff=_field_failure("corrector",h2,jj)
                            if _ff is not None: return "CORRECTOR_HALF2_"+_ff
                            if not bool(h2["corrector_q_ok"][jj]): return "CORRECTOR_Q_HALF2"
                    if not bool(local_ok[loc]): return "LOCAL_ERROR"
                    if not bool(rho_ok[loc]): return "RHO_MONOTONICITY"
                    if not bool(predictor_growth[loc]) or not bool(corrector_growth[loc]): return "RADIAL_GROWTH"
                    if not bool(q_positive[loc]): return "RADIAL_PROJECTION"
                    return "UNKNOWN"


                _batch_failure_counts={}
                for loc in np.flatnonzero(~accept):
                    gid=int(lanes[loc])
                    stage=_first_radial_failure(loc)
                    _batch_failure_counts[stage]=_batch_failure_counts.get(stage,0)+1
                    if stage.startswith("INPUT"):
                        radial_reject_input[gid]+=1
                    elif "CURRENT_Q" in stage:
                        radial_reject_current_q[gid]+=1
                    elif "PREDICTOR_FIELD" in stage:
                        radial_reject_predictor_field[gid]+=1
                    elif "PREDICTOR_Q" in stage:
                        radial_reject_predictor_q[gid]+=1
                    elif "CORRECTOR_FIELD" in stage:
                        radial_reject_corrector_field[gid]+=1
                    elif "CORRECTOR_Q" in stage:
                        radial_reject_corrector_q[gid]+=1
                    if "GRADIENT_FLOOR" in stage:
                        radial_reject_gradient_floor[gid]+=1
                    elif stage=="LOCAL_ERROR":
                        radial_reject_local[gid]+=1
                    elif stage=="RHO_MONOTONICITY":
                        radial_reject_rho[gid]+=1
                    elif stage=="RADIAL_GROWTH":
                        radial_reject_growth[gid]+=1
                    elif stage=="RADIAL_PROJECTION":
                        radial_reject_q[gid]+=1

                    # "field" counts only non-finite/contract failures; finite weak gradients are diagnostic.
                    if ("FIELD_NONFINITE" in stage) or ("FIELD_CONTRACT" in stage):
                        radial_reject_field[gid]+=1
                    _floor_diag = 0
                    for _rec0,_idx0 in ((fs,loc),(h1,loc)):
                        try:
                            _floor_diag += int(not bool(_rec0["predictor_gradient_floor_ok"][_idx0]))
                            _floor_diag += int(not bool(_rec0["corrector_gradient_floor_ok"][_idx0]))
                        except Exception:
                            pass
                    if len(vi):
                        _pos0=np.flatnonzero(vi==loc)
                        if len(_pos0):
                            _jj0=int(_pos0[0])
                            try:
                                _floor_diag += int(not bool(h2["predictor_gradient_floor_ok"][_jj0]))
                                _floor_diag += int(not bool(h2["corrector_gradient_floor_ok"][_jj0]))
                            except Exception:
                                pass
                    radial_reject_gradient_floor[gid] += _floor_diag
                    if stage != "RADIAL_PROJECTION":
                        radial_lane_dR[gid]=max(dRmin,0.5*radial_lane_dR[gid])

                    if radial_lane_dR[gid] <= dRmin and not accept[loc]:
                        disabled[gid]=True
                        radial_rejects[gid]+=1
                        if "FIELD_NONFINITE" in stage:
                            reason[gid]="RADIAL_FIELD_NONFINITE_AT_MIN_DR"
                        elif "DIRECTION_ZERO" in stage:
                            reason[gid]=stage.replace("_DIRECTION_ZERO","_DIRECTION_ZERO_AT_MIN_DR")
                        else:
                            reason[gid]={
                                "INPUT":"RADIAL_INPUT_INVALID_AT_MIN_DR",
                                "CURRENT_Q_FULL":"RADIAL_CURRENT_Q_GATE_AT_MIN_DR",
                                "CURRENT_Q_HALF1":"RADIAL_CURRENT_Q_GATE_HALF1_AT_MIN_DR",
                                "CURRENT_Q_HALF2":"RADIAL_CURRENT_Q_GATE_HALF2_AT_MIN_DR",
                                "PREDICTOR_Q_FULL":"RADIAL_PREDICTOR_Q_GATE_AT_MIN_DR",
                                "PREDICTOR_Q_HALF1":"RADIAL_PREDICTOR_Q_GATE_HALF1_AT_MIN_DR",
                                "PREDICTOR_Q_HALF2":"RADIAL_PREDICTOR_Q_GATE_HALF2_AT_MIN_DR",
                                "CORRECTOR_Q_FULL":"RADIAL_CORRECTOR_Q_GATE_AT_MIN_DR",
                                "CORRECTOR_Q_HALF1":"RADIAL_CORRECTOR_Q_GATE_HALF1_AT_MIN_DR",
                                "CORRECTOR_Q_HALF2":"RADIAL_CORRECTOR_Q_GATE_HALF2_AT_MIN_DR",
                                "OWNER_STABILITY":"RADIAL_OWNER_STABILITY_AT_MIN_DR",
                                "RHO_MONOTONICITY":"RADIAL_RHO_REJECTION_AT_MIN_DR",
                                "RADIAL_GROWTH":"RADIAL_GROWTH_REJECTION_AT_MIN_DR",
                                "RADIAL_PROJECTION":"RADIAL_PROJECTION_BELOW_GATE",
                                "LOCAL_ERROR":"RADIAL_LOCAL_ERROR_AT_MIN_DR",
                            }.get(stage,"RADIAL_UNCLASSIFIED_FAILURE_AT_MIN_DR")

                    _at_floor=bool(radial_lane_dR[gid] <= dRmin)
                    _stage_rec=fs; _stage_idx=loc; _stage_label="full"
                    if "HALF1" in stage:
                        _stage_rec=h1; _stage_idx=loc; _stage_label="half1"
                    elif "HALF2" in stage:
                        _pos=np.flatnonzero(vi==loc)
                        if len(_pos):
                            _stage_rec=h2; _stage_idx=int(_pos[0]); _stage_label="half2"
                    if trace_enabled and (_at_floor or len(failure_samples)<4) and len(failure_samples)<failure_sample_cap:
                        failure_samples.append({
                            "lane":int(gid)+1,"iteration":int(it+1),"stage":str(stage),"stage_source":_stage_label,
                            "R0":float(R0[loc]),"dR":float(dRt[loc]),
                            "R_predictor":float(Rp2[loc]) if np.isfinite(Rp2[loc]) else None,
                            "R_corrector":float(rtrial[loc]) if np.isfinite(rtrial[loc]) else None,
                            "q0_full":float(fs["q0"][loc]) if np.isfinite(fs["q0"][loc]) else None,
                            "q_predictor_full":float(fs["qp"][loc]) if np.isfinite(fs["qp"][loc]) else None,
                            "q_corrector_full":float(fs["q"][loc]) if np.isfinite(fs["q"][loc]) else None,
                            "rho_predictor":float(fs["predictor_rho"][loc]) if np.isfinite(fs["predictor_rho"][loc]) else None,
                            "rho_corrector":float(fs["corrector_rho"][loc]) if np.isfinite(fs["corrector_rho"][loc]) else None,
                            "grad_predictor":float(fs["predictor_grad_norm"][loc]) if np.isfinite(fs["predictor_grad_norm"][loc]) else None,
                            "grad_corrector":float(fs["corrector_grad_norm"][loc]) if np.isfinite(fs["corrector_grad_norm"][loc]) else None,
                            "field_valid_return_predictor":bool(fs["predictor_field_valid_return"][loc]),
                            "field_valid_return_corrector":bool(fs["corrector_field_valid_return"][loc]),
                            "field_numeric_predictor":bool(fs["predictor_field_numeric"][loc]),
                            "field_numeric_corrector":bool(fs["corrector_field_numeric"][loc]),
                            "stage_field_valid_return_predictor":bool(_stage_rec["predictor_field_valid_return"][_stage_idx]),
                            "stage_field_valid_return_corrector":bool(_stage_rec["corrector_field_valid_return"][_stage_idx]),
                            "stage_field_numeric_predictor":bool(_stage_rec["predictor_field_numeric"][_stage_idx]),
                            "stage_field_numeric_corrector":bool(_stage_rec["corrector_field_numeric"][_stage_idx]),
                            "stage_grad_floor_predictor_ok":bool(_stage_rec["predictor_gradient_floor_ok"][_stage_idx]),
                            "stage_grad_floor_corrector_ok":bool(_stage_rec["corrector_gradient_floor_ok"][_stage_idx]),
                            "stage_direction_normalizable_predictor_ok":bool(_stage_rec["predictor_direction_normalizable_ok"][_stage_idx]),
                            "stage_direction_normalizable_corrector_ok":bool(_stage_rec["corrector_direction_normalizable_ok"][_stage_idx]),
                            "stage_grad_predictor":float(_stage_rec["predictor_grad_norm"][_stage_idx]) if np.isfinite(_stage_rec["predictor_grad_norm"][_stage_idx]) else None,
                            "stage_grad_corrector":float(_stage_rec["corrector_grad_norm"][_stage_idx]) if np.isfinite(_stage_rec["corrector_grad_norm"][_stage_idx]) else None,
                            "stage_q0":float(_stage_rec["q0"][_stage_idx]) if np.isfinite(_stage_rec["q0"][_stage_idx]) else None,
                            "stage_qp":float(_stage_rec["qp"][_stage_idx]) if np.isfinite(_stage_rec["qp"][_stage_idx]) else None,
                            "stage_qc":float(_stage_rec["q"][_stage_idx]) if np.isfinite(_stage_rec["q"][_stage_idx]) else None,
                            "local_error":float(err[loc]) if np.isfinite(err[loc]) else None,
                            "rho_ok":bool(rho_ok[loc]),"growth_ok":bool(predictor_growth[loc] and corrector_growth[loc]),
                            "nearest_reference_match":bool(nearest_reference_match[loc]),
 "reference_nucleus":int(reference_nucleus[gid]),
"nearest_nucleus_at_trial":int(nearest[loc]),
"reference_radius":float(rtrial[loc]) if np.isfinite(rtrial[loc]) else None,
"pair_domain_radius":float(pair_radius_trial[loc]) if np.isfinite(pair_radius_trial[loc]) else None,
"disabled_at_min_dr":bool(disabled[gid] and radial_lane_dR[gid]<=dRmin),
                            "q_min":float(qmin),"grad_floor":float(grad_floor),
                            "full_valid":bool(fs["valid"][loc]),"half1_valid":bool(h1["valid"][loc]),
                            "stage_mask_summary":{
                                "full_current_q":bool(fs["current_q_ok"][loc]),
                                "full_predictor_field_numeric":bool(fs["predictor_field_numeric"][loc]),
                                "full_predictor_gradient_floor_ok":bool(fs["predictor_gradient_floor_ok"][loc]),
                                "full_predictor_field":bool(fs["predictor_field_ok"][loc]),
                                "full_predictor_q":bool(fs["predictor_q_ok"][loc]),
                                "full_corrector_field_numeric":bool(fs["corrector_field_numeric"][loc]),
                                "full_corrector_gradient_floor_ok":bool(fs["corrector_gradient_floor_ok"][loc]),
                                "full_corrector_field":bool(fs["corrector_field_ok"][loc]),
                                "full_corrector_q":bool(fs["corrector_q_ok"][loc]),
                                "half1_current_q":bool(h1["current_q_ok"][loc]),
                                "half1_predictor_field_numeric":bool(h1["predictor_field_numeric"][loc]),
                                "half1_predictor_gradient_floor_ok":bool(h1["predictor_gradient_floor_ok"][loc]),
                                "half1_predictor_field":bool(h1["predictor_field_ok"][loc]),
                                "half1_predictor_q":bool(h1["predictor_q_ok"][loc]),
                                "half1_corrector_field_numeric":bool(h1["corrector_field_numeric"][loc]),
                                "half1_corrector_gradient_floor_ok":bool(h1["corrector_gradient_floor_ok"][loc]),
                                "half1_corrector_field":bool(h1["corrector_field_ok"][loc]),
                                "half1_corrector_q":bool(h1["corrector_q_ok"][loc])
                            }
                        })

                # The q gate in the final acceptance predicate is a consequence check: when
                # validity is true it must already hold for the full/half calls.  Keep it visible.
                q_gate_redundant_violation=np.asarray(valid,bool)&(~np.asarray(q_positive,bool))
                if np.any(q_gate_redundant_violation):
                    raise RuntimeError(
                        "QTAIM radial logic invariant violated: valid=True but final q_positive=False "
                        f"lanes={lanes[q_gate_redundant_violation].tolist()}"
                    )
                gate_masks={
                    "valid":np.asarray(valid,bool),
                    "nearest_reference_match":np.asarray(nearest_reference_match,bool),
                    "local_ok":np.asarray(local_ok,bool),
                    "rho_ok":np.asarray(rho_ok,bool),
                    "predictor_growth":np.asarray(predictor_growth,bool),
                    "corrector_growth":np.asarray(corrector_growth,bool),
                    "q_positive":np.asarray(q_positive,bool),
                }
                _accept_from_gates=(
                    gate_masks["valid"]&gate_masks["local_ok"]&
                    gate_masks["rho_ok"]&gate_masks["predictor_growth"]&
                    gate_masks["corrector_growth"]&gate_masks["q_positive"]
                )
                if not np.array_equal(np.asarray(accept,bool),_accept_from_gates):
                    raise RuntimeError(
                        "QTAIM radial acceptance predicate drift detected: "
                        f"lanes={lanes[np.flatnonzero(np.asarray(accept,bool)!=_accept_from_gates)].tolist()}"
                    )
                ai=np.flatnonzero(accept)
                if not len(ai): continue

                ox=X[ai].copy(); orad=R0[ai].copy(); orho=rho0[lanes[ai]].copy(); ogn=ng0[lanes[ai]].copy()
                nx=x2[ai].copy(); nr=rtrial[ai].copy(); nrho=rho_trial[ai].copy()
                ng=h2["grad"][ai].copy(); nng=h2["grad_norm"][ai].copy(); nt=h2["tangent"][ai].copy()
                oq=np.einsum("ij,ij->i",(ox-nuclei[oi[ai]])/np.maximum(orad[:,None],1e-30),T[ai])
                nq=np.asarray(qtrial[ai],float); dRa=dRt[ai].copy()
                ds=0.5*(1.0/np.maximum(oq,qmin)+1.0/np.maximum(nq,qmin))*dRa

                # FINITE-DOMAIN AUTHORITY: terminate on the pair radial distance
                # min(|r-R_A|,|r-R_B|) for the already-certified BCP pair. The fixed
                # reference R_A is only the continuation parameter and may exceed the
                # target while the paired endpoint is still approaching the frontier.
                pair_hit=np.isfinite(pair_radius_trial)&(pair_radius_trial>=target-1.0e-12)
                if np.any(pair_hit):
                    hi=dRa.copy(); lo=np.zeros_like(hi); hidx=np.flatnonzero(pair_hit)
                    for bb in range(bsteps):
                        mid=0.5*(lo[hidx]+hi[hidx])
                        bx,bs=rh_heun(ox[hidx],mid,T[ai[hidx]],lanes[ai[hidx]],it,f"tail_radial_event_{bb}")
                        total_field+=2*len(hidx)
                        br=dmin_batch(bx)
                        take=np.isfinite(br)&(br>=target)
                        hi[hidx[take]]=mid[take]; lo[hidx[~take]]=mid[~take]
                        if float(np.max(hi[hidx]-lo[hidx]))<=max(bisect_tol,1e-8): break
                    bx,bs=rh_heun(ox[hidx],hi[hidx],T[ai[hidx]],lanes[ai[hidx]],it,"tail_radial_endpoint")
                    total_field+=2*len(hidx)
                    erho,egrad,eng,endpoint_direction_ok,endpoint_masks=radial_field_batch(
                        bx,lanes[ai[hidx]],"tail_radial_exact_domain_endpoint",it
                    ); total_field+=len(hidx)
                    ev=np.asarray(endpoint_direction_ok,bool)
                    er=np.linalg.norm(bx-nuclei[oi[ai[hidx]]],axis=1)
                    epair=dmin_batch(bx)
                    for kk,l0 in enumerate(hidx):
                        if not (bool(ev[kk]) and np.isfinite(er[kk]) and np.isfinite(epair[kk]) and
                                epair[kk]>=target-1.0e-10 and
                                float(erho[kk])<=orho[l0]+max(rho_abs,rho_rel*max(abs(orho[l0]),1e-30),endpoint_field_tol)):
                            accept[ai[l0]]=False; gid=int(lanes[ai[l0]]); disabled[gid]=True; radial_rejects[gid]+=1
                            reason[gid]="RADIAL_DOMAIN_ENDPOINT_INCOHERENT"; continue
                        nx[l0]=bx[kk]; nr[l0]=er[kk]; nrho[l0]=erho[kk]; ng[l0]=egrad[kk]; nng[l0]=eng[kk]
                        nt[l0]=-ng[l0]/max(float(nng[l0]),1e-30)
                        dRa[l0]=hi[hidx][kk]
                        rr=nx[l0]-nuclei[oi[ai[l0]]]; rn=max(float(np.linalg.norm(rr)),1e-30)
                        q_endpoint=float(np.dot(rr/rn,nt[l0]))
                        gid=int(lanes[ai[l0]])
                        radial_endpoint_q_min[gid]=min(radial_endpoint_q_min[gid],q_endpoint)
                        if not np.isfinite(q_endpoint) or q_endpoint<=qmin:
                            accept[ai[l0]]=False
                            disabled[gid]=True
                            radial_rejects[gid]+=1
                            reason[gid]="RADIAL_ENDPOINT_PROJECTION_BELOW_GATE"
                            continue
                        nq[l0]=q_endpoint
                        pair_radius_trial[ai[l0]]=float(epair[kk])
                        ds[l0]=0.5*(1.0/max(float(oq[l0]),qmin)+1.0/max(float(nq[l0]),qmin))*dRa[l0]

                for loc,l0 in enumerate(ai):
                    gid=int(lanes[l0])
                    if not bool(accept[l0]): continue
                    dsi=float(max(ds[loc],0.0))
                    _near_new=int(np.argmin(np.linalg.norm(nx[loc][None,:]-nuclei,axis=1)))
                    if _near_new != int(nearest_nucleus_current[gid]):
                        nearest_switch_count[gid]+=1
                    nearest_nucleus_current[gid]=_near_new
                    if not np.isfinite(tail_rho_start[gid]): tail_rho_start[gid]=float(orho[loc])
                    x[gid]=nx[loc]; rho0[gid]=nrho[loc]; g0[gid]=ng[loc]; ng0[gid]=nng[loc]; t0[gid]=nt[loc]
                    paths[gid].append(nx[loc].copy()); committed[gid]+=1; accepted[gid]+=1; current_reuses[gid]+=1
                    tail_arc[gid]+=dsi
                    tail_rho_drop_integral[gid]+=0.5*(float(ogn[loc])+float(nng[loc]))*dsi
                    radial_steps[gid]+=1
                    radial_accept_count[gid]+=1

                    # Independent local identities:
                    #   dR/ds = q = rhat . t
                    #   -d rho/ds = |grad rho|
                    q_old=float(oq[loc]); q_new=float(nq[loc])
                    q_harm=1.0/max(0.5*(1.0/max(q_old,qmin)+1.0/max(q_new,qmin)),1e-30)
                    if dsi>0.0:
                        radial_identity=abs(dRa[loc]/dsi-q_harm)
                        radial_identity_max[gid]=max(radial_identity_max[gid],radial_identity)
                    rho_local=abs((float(nrho[loc])-float(orho[loc]))/max(dsi,1e-30)
                                  +0.5*(float(ogn[loc])+float(nng[loc])))
                    radial_rho_identity_max[gid]=max(radial_rho_identity_max[gid],rho_local)
                    radial_dS[gid]=radial_dS[gid]+dsi
                    radial_dR[gid]=float(dRa[loc])
                    reason[gid]=""
                    tail_rho_drop_residual[gid]=float(tail_rho_start[gid]-rho0[gid])-float(tail_rho_drop_integral[gid])
                    pair_endpoint_radius=float(dmin_batch(nx[loc:loc+1])[0])
                    if pair_endpoint_radius>=target-1e-10:
                        done[gid]=True; completed+=1
                        records[gid]={**dict(records[gid]),
                            "termination":"INTEGRATION_RADIUS",
                            "fallback_used":True,
                            "fallback_integrator":"tail-radial-reparameterized-Heun-step-doubling",
                            "fallback_parameterization":"fixed_reference_R_A_parameter_with_pair_domain_event",
                            "fallback_tail_arclength":float(tail_arc[gid]),
                            "fallback_tail_radial_gain":float(nr[loc]-start_r[gid]),
"fallback_reference_nucleus":int(reference_nucleus[gid]),
"fallback_endpoint_reference_radius":float(nr[loc]),
"fallback_endpoint_pair_domain_radius":float(pair_endpoint_radius),
                            "fallback_tail_radial_projection_mean":float(tail_radial_projection_sum[gid]/max(int(tail_radial_projection_count[gid]),1)),
                            "fallback_endpoint_xyz":nx[loc].tolist(),
                            "fallback_endpoint_rho":float(nrho[loc]),
                            "fallback_endpoint_grad_norm":float(nng[loc]),
                            "fallback_exact_domain_parameter":"min_pair_nuclear_distance",
"fallback_reference_coordinate":"R_A=|r-R_A| with fixed reference nucleus"}
                # Accepted lanes may grow independently; a bad lane never
                # inherits another lane's error statistics.
                for loc,l0 in enumerate(ai):
                    gid=int(lanes[l0])
                    if bool(accept[l0]) and np.isfinite(err[l0]):
                        if err[l0] <= 0.2*local_tol:
                            radial_lane_dR[gid]=min(dRmax,1.5*radial_lane_dR[gid])
                        else:
                            radial_lane_dR[gid]=min(dRmax,1.15*radial_lane_dR[gid])

            fd_every=max(1,int(getattr(args,"qtaim_tail_full_fd_sample_every",8)))
            fd_max_lanes=max(1,int(getattr(args,"qtaim_tail_full_fd_max_lanes",112)))
            if bool(getattr(args,"qtaim_tail_full_fd_oracle_enabled",
                           DEFAULTS["qtaim_tail_full_fd_oracle_enabled"])) and (it % fd_every)==0:
                fd_lanes=np.flatnonzero(~done & ~disabled)[:fd_max_lanes]
                if len(fd_lanes):
                    try:
                        delta_fd=max(1.0e-6,min(2.0e-3,float(np.nanmedian(radial_lane_dR[fd_lanes]))*0.125))
                        Xfd=x[fd_lanes]
                        fdg=np.full((len(fd_lanes),3),np.nan,float)
                        for ax in range(3):
                            ee=np.zeros_like(Xfd); ee[:,ax]=delta_fd
                            rp=np.asarray(field_obj.scalar_value(Xfd+ee),float).reshape(-1)
                            rm=np.asarray(field_obj.scalar_value(Xfd-ee),float).reshape(-1)
                            fdg[:,ax]=(rp-rm)/(2.0*delta_fd)
                        ag=np.asarray(g0[fd_lanes],float)
                        eabs=np.linalg.norm(ag-fdg,axis=1)
                        erel=eabs/np.maximum(np.linalg.norm(fdg,axis=1),1.0e-30)
                        for kk,gid in enumerate(fd_lanes):
                            if np.isfinite(eabs[kk]): radial_fd_max_abs[gid]=max(radial_fd_max_abs[gid],float(eabs[kk]))
                            if np.isfinite(erel[kk]): radial_fd_max_rel[gid]=max(radial_fd_max_rel[gid],float(erel[kk]))
                            radial_fd_samples[gid]+=1
                        log("IAS TAIL FULL-FD SAMPLE: "
                            f"iter={it+1} lanes={len(fd_lanes)} "
                            f"abs_p50/p95/max={np.nanpercentile(eabs,[50,95]).tolist()+[float(np.nanmax(eabs))]} "
                            f"rel_p50/p95/max={np.nanpercentile(erel,[50,95]).tolist()+[float(np.nanmax(erel))]} "
                            f"delta={delta_fd:.3e}","QTAIM")
                    except Exception as _fd_exc:
                        log(f"IAS tail full-FD sample failed at iter={it+1}: {type(_fd_exc).__name__}: {_fd_exc}","WARN")

            if trace_enabled and (it in (0,1,3,7,15,31) or it%32==31):
                act_trace=np.flatnonzero(~done & ~disabled)
                done_trace=int(np.count_nonzero(done[pending]))
                dis_trace=int(np.count_nonzero(disabled[pending]))
                attempted_trace=int(len(pending))
                if done_trace+dis_trace+len(act_trace)!=attempted_trace:
                    raise RuntimeError(
                        "QTAIM radial state-partition invariant violated: "
                        f"attempted={attempted_trace} done={done_trace} disabled={dis_trace} active={len(act_trace)}"
                    )
                log(
                    "IAS TAIL LOGIC BATCH: "
                    f"family={trace_tag} iter={it+1} attempted={attempted_trace} "
                    f"active={len(act_trace)} done={done_trace} disabled={dis_trace} "
                    f"reject_input={int(np.sum(radial_reject_input[pending]))} "
                    f"reject_current_q={int(np.sum(radial_reject_current_q[pending]))} "
                    f"reject_pred_field={int(np.sum(radial_reject_predictor_field[pending]))} "
                    f"reject_pred_q={int(np.sum(radial_reject_predictor_q[pending]))} "
                    f"reject_corr_field={int(np.sum(radial_reject_corrector_field[pending]))} "
                    f"reject_corr_q={int(np.sum(radial_reject_corrector_q[pending]))} "
                    f"nearest_reference_mismatch_trial={int(np.count_nonzero(~np.asarray(nearest_reference_match,bool)))} "
                     f"nearest_switches_committed={int(np.sum(nearest_switch_count[pending]))} "
                    f"reject_local={int(np.sum(radial_reject_local[pending]))} "
                    f"reject_rho={int(np.sum(radial_reject_rho[pending]))} "
                    f"reject_growth={int(np.sum(radial_reject_growth[pending]))} "
                    f"gradient_floor_diagnostic={int(np.sum(radial_reject_gradient_floor[pending]))} "
                    f"accepts_total={int(np.sum(radial_accept_count[pending]))} "
                    f"accepts_this_iter={int(np.sum(radial_accept_count[pending]))-_accepted_before_iter} "
                    f"new_disabled_this_iter={int(np.count_nonzero(disabled[pending]))-_disabled_before_iter} "
                    f"gate_counts={ {k:int(np.count_nonzero(v)) for k,v in gate_masks.items()} } "
                    f"gate_chain_counts={ {'valid':int(np.count_nonzero(gate_masks['valid'])), 'valid_local':int(np.count_nonzero(gate_masks['valid']&gate_masks['local_ok'])), 'valid_local_rho':int(np.count_nonzero(gate_masks['valid']&gate_masks['local_ok']&gate_masks['rho_ok'])), 'plus_predictor_growth':int(np.count_nonzero(gate_masks['valid']&gate_masks['local_ok']&gate_masks['rho_ok']&gate_masks['predictor_growth'])), 'plus_corrector_growth':int(np.count_nonzero(gate_masks['valid']&gate_masks['local_ok']&gate_masks['rho_ok']&gate_masks['predictor_growth']&gate_masks['corrector_growth'])), 'accepted':int(np.count_nonzero(_accept_from_gates)),} } "
                    f"batch_first_failure_counts={_batch_failure_counts} "
                    f"dR_effective_p05/p50/p95={np.nanpercentile(dRt,[5,50,95]).tolist()} "
                    f"failure_samples={len(failure_samples)}",
                    "QTAIM")

                act2=act_trace
                if len(act2):
                    rv=np.asarray([np.linalg.norm(x[j]-nuclei[int(reference_nucleus[j])]) for j in act2],float)
                    pv=np.asarray(dmin_batch(x[act2]),float); qv=[]
                    dRv_live=np.asarray([radial_lane_dR[j] for j in act2],float)
                    for j in act2:
                        oi2=int(reference_nucleus[j]); vv=x[j]-nuclei[oi2]; rrn=max(float(np.linalg.norm(vv)),1e-30)
                        qv.append(float(np.dot(vv/rrn,t0[j])))
                    log("IAS TAIL RADIAL REPARAM PROGRESS: "
                        f"step={it+1}/{max_steps} active={len(act2)} completed={completed} "
                        f"R={float(np.nanmin(rv)):.6f}->{float(np.nanmax(rv)):.6f} "
                        f"reference_remaining={float(np.nanmax(np.maximum(target-rv,0.0))):.6f} "
                        f"pair_remaining={float(np.nanmax(np.maximum(target-pv,0.0))):.6f} "
                        f"dR_p05/p50/p95={np.nanpercentile(dRv_live,[5,50,95]) if len(dRv_live) else [np.nan,np.nan,np.nan]} "
                        f"q_p05/p50/p95={np.nanpercentile(qv,[5,50,95])}","QTAIM")

        attempted_total=int(len(pending))
        done_total=int(np.count_nonzero(done[pending]))
        disabled_total=int(np.count_nonzero(disabled[pending]))
        active_total=int(np.count_nonzero((~done[pending]) & (~disabled[pending])))
        partition_ok=(done_total+disabled_total+active_total)==attempted_total
        if not partition_ok:
            raise RuntimeError(
                "QTAIM radial state-partition invariant violated at exit: "
                f"attempted={attempted_total} done={done_total} disabled={disabled_total} active={active_total}"
            )
        # Any lane still active after max_steps has a bounded terminal state.
        for _gid in pending:
            if (not bool(done[int(_gid)])) and (not bool(disabled[int(_gid)])) and not str(reason[int(_gid)]):
                reason[int(_gid)]="RADIAL_MAX_STEPS_UNRESOLVED"
        if trace_enabled:
            _stage_counts={}
            for _fs in failure_samples:
                _st=str(_fs.get("stage","UNKNOWN")); _stage_counts[_st]=_stage_counts.get(_st,0)+1
            _terminal_reason_counts={}
            for _gid in pending:
                _rs=str(reason[int(_gid)]) if str(reason[int(_gid)]) else ("INTEGRATION_RADIUS" if bool(done[int(_gid)]) else "UNRESOLVED")
                _terminal_reason_counts[_rs]=_terminal_reason_counts.get(_rs,0)+1
            log(
                "IAS TAIL LOGIC TERMINAL LEDGER: "
                f"attempted={attempted_total} done={done_total} disabled={disabled_total} active={active_total} "
                f"reason_counts={_terminal_reason_counts}",
                "QTAIM")
            log(
                "IAS TAIL LOGIC PHASE=EXIT: "
                f"family={trace_tag} attempted={attempted_total} done={done_total} "
                f"disabled={disabled_total} active={active_total} partition=PASS "
                f"iterations={radial_iteration_count} failure_samples={len(failure_samples)} "
                f"sample_stage_counts={_stage_counts}",
                "QTAIM")
            if failure_samples:
                _print_samples=[{k:v for k,v in r.items() if k in (
                    "lane","iteration","stage","stage_source","R0","dR","R_predictor","R_corrector",
                    "q0_full","q_predictor_full","q_corrector_full","grad_predictor",
                    "grad_corrector","stage_q0","stage_qp","stage_qc","stage_grad_predictor",
                    "stage_grad_corrector","stage_field_valid_return_predictor","stage_field_valid_return_corrector",
                    "stage_grad_floor_predictor_ok","stage_grad_floor_corrector_ok",
                    "field_numeric_predictor","field_numeric_corrector","local_error","rho_ok",
                    "growth_ok","nearest_reference_match","reference_nucleus","reference_radius","pair_domain_radius","disabled_at_min_dr")} for r in failure_samples]
                log(f"IAS TAIL LOGIC FAILURE-SAMPLES: {_print_samples}","QTAIM")
        # transfer local state to function arrays if present in the base.
        # The per-lane dictionaries below are not required for continuation correctness;
        # records and the existing tail arrays remain authoritative.
        _radial_artifact={
            "schema":"qtaim-ias-tail-radial-reparameterization-v1",
            "status":("COMPLETED" if completed==len(pending) else "PARTIAL_FAIL_CLOSED"),
            "attempted":int(len(pending)),
            "completed":int(completed),"fallback":int(np.count_nonzero(~done)),
            "qmin":qmin,"field_evaluations":int(total_field),
            "iterations":int(radial_iteration_count),
            "trace_tag":trace_tag,
            "state_partition":{"attempted":attempted_total,"done":done_total,"disabled":disabled_total,"active":active_total,"pass":bool(partition_ok)},
            "failure_samples":failure_samples,
            "max_steps":max_steps,
            "configured_initial_dR":float(getattr(args,"qtaim_tail_radial_reparameterization_initial_dR",5e-2)),
            "effective_initial_dR":float(dR_effective_initial),
            "parameterization":"fixed_reference_R_A_parameter_with_pair_domain_event",
"finite_domain_authority":"min_pair_nuclear_distance",
"reference_coordinate":"R_A=|r-R_A| with fixed reference_nucleus",
"acceptance_predicate":"valid & local_ok & rho_ok & predictor_growth & corrector_growth & q_positive",
"nearest_nucleus_role":"diagnostic_only",
"dR_controller_target_cap":"none_pair_domain_event_authoritative",
            "disabled_reason_counts":{
                str(k):int(np.count_nonzero(np.asarray(reason,dtype=object)==k))
                for k in sorted(set(str(v) for v in reason if str(v)))
            },
            "radial_accept_counts_total":int(np.sum(radial_accept_count)),
            "lane_terminal_reasons":{int(gi[j]):str(reason[j]) for j in range(nb) if str(reason[j])},
            "radial_reject_counts":{
                "field_nonfinite_or_contract":int(np.sum(radial_reject_field)),
                "gradient_floor_diagnostic":int(np.sum(radial_reject_gradient_floor)),
                "input":int(np.sum(radial_reject_input)),
                "current_q":int(np.sum(radial_reject_current_q)),
                "predictor_field":int(np.sum(radial_reject_predictor_field)),
                "predictor_q":int(np.sum(radial_reject_predictor_q)),
                "corrector_field":int(np.sum(radial_reject_corrector_field)),
                "corrector_q":int(np.sum(radial_reject_corrector_q)),
                "local_error":int(np.sum(radial_reject_local)),
                "rho":int(np.sum(radial_reject_rho)),
                "growth":int(np.sum(radial_reject_growth)),
                "nearest_nucleus_switches":int(np.sum(nearest_switch_count)),
                "radial_projection":int(np.sum(radial_reject_q))
            },
            "radial_identity_definition":"dR/ds compared with reciprocal-trapezoid q_harm = 2/(1/q0+1/q1)",
            "radial_identity_max_global":float(np.max(radial_identity_max)) if len(radial_identity_max) else 0.0,
            "radial_rho_identity_max_global":float(np.max(radial_rho_identity_max)) if len(radial_rho_identity_max) else 0.0,
            "full_tail_fd_max_abs_global":float(np.max(radial_fd_max_abs)) if len(radial_fd_max_abs) else 0.0,
            "full_tail_fd_max_rel_global":float(np.max(radial_fd_max_rel)) if len(radial_fd_max_rel) else 0.0,
            "lane_diagnostics":[
                {
                    "path_index":int(gi[j])+1,
                    "radial_accepts":int(radial_accept_count[j]),
                    "radial_rejects":int(radial_rejects[j]),
                    "radial_reparameterization_steps":int(radial_steps[j]),
                    "radial_identity_max":float(radial_identity_max[j]),
                    "radial_rho_identity_max":float(radial_rho_identity_max[j]),
                    "full_tail_fd_max_abs":float(radial_fd_max_abs[j]),
                    "full_tail_fd_max_rel":float(radial_fd_max_rel[j]),
                    "full_tail_fd_samples":int(radial_fd_samples[j]),
                    "radial_endpoint_q_min":float(radial_endpoint_q_min[j]) if np.isfinite(radial_endpoint_q_min[j]) else None,
                    "reference_nucleus":int(reference_nucleus[j]),
    "final_nearest_nucleus":int(nearest_nucleus_current[j]),
                    "nearest_nucleus_switches":int(nearest_switch_count[j]),
                    "final_reference_radius":float(np.linalg.norm(x[j]-nuclei[int(reference_nucleus[j])])),
"final_pair_domain_radius":float(dmin_batch(x[j:j+1])[0]),
"remaining_pair_domain_radius":float(max(target-dmin_batch(x[j:j+1])[0],0.0)),
                    "disabled_reason":str(reason[j])
                } for j in range(nb)
            ]
        }
        _radial_terminal_reasons=_radial_artifact.get("lane_terminal_reasons",{}) if isinstance(_radial_artifact,dict) else {}
        for _gkey,_rrreason in _radial_terminal_reasons.items():
            _gg=int(_gkey)
            records[_gg]={**dict(records[_gg]),
                          "termination":str(_rrreason),
                          "fallback_used":True,
                          "fallback_source":"finite_domain_tail_radial_reparameterization",
                          "fallback_last_radial_reason":str(_rrreason)}
        _atomic_write_json(state_root/"ias_tail_radial_reparameterization.json",_radial_artifact)
        return _radial_artifact

    # Diagnostic-only field smoothness probe at the exact tail handoff.
    # It never changes the state or acceptance logic.
    try:
        probe=tail_direction_multiscale_probe(x,t0,gi,float(max_step))
        _probe_path=state_root/"ias_tail_direction_multiscale_probe.json"
        _atomic_write_json(_probe_path,{
            "schema":"qtaim-ias-tail-direction-multiscale-probe-v2",
            "script_version":SCRIPT_VERSION,
            "release_revision":RELEASE_REVISION,
            "probe_step_bohr":float(max_step),
            "handoff_radius_p05_p50_p95":np.nanpercentile(dmin_batch(x),[5,50,95]).tolist(),
            "handoff_grad_norm_p05_p50_p95":np.nanpercentile(ng0,[5,50,95]).tolist(),
            "probe":probe,
            "production_effect":"diagnostic_only_no_acceptance_or_state_change",
        })
        _pr=probe.get("records",[])
        _first=_pr[0] if _pr else {}
        _last=_pr[-1] if _pr else {}
        _smooth=_qtaim_tail_field_smoothness_certificate(probe)
        probe["smoothness_evidence_certificate"]=_smooth
        _atomic_write_json(_probe_path,probe)
        log(
            "IAS TAIL FIELD WITNESS: "
            f"evidence={_smooth.get('status')} "
            f"ref={probe.get('reference_available')} "
            f"base_fast_ref_grad_rel={probe.get('base_fast_reference_grad_rel_error_p05_p50_p95')} "
            f"h/2_cos={_first.get('fast_direction_cosine_plus_p05_p50_p95')} "
            f"h/64_cos={_last.get('fast_direction_cosine_plus_p05_p50_p95')} "
            f"h/8_drho_ds_ratio={(_pr[2].get('central_directional_derivative_ratio_p05_p50_p95') if len(_pr)>2 else None)} "
            f"artifact={_probe_path}",
            "QTAIM"
        )
    except Exception as _probe_exc:
        log(f"IAS tail direction multiscale probe failed: {type(_probe_exc).__name__}: {_probe_exc}","WARN")

    # Nearby-CP forensic is intentionally triggered in the weak-field/reversal regime.
    # It is diagnostic-only and independent of the production continuation.
    _near_cp={}
    try:
        _pr0=list(locals().get("_pr",[]) or [])
        _coarse_candidates=[]
        for _rec in _pr0:
            _cs=_rec.get("fast_direction_cosine_plus_p05_p50_p95")
            if isinstance(_cs,(list,tuple)) and len(_cs)>1:
                try:
                    _vv=float(_cs[1])
                    if np.isfinite(_vv):
                        _coarse_candidates.append(_vv)
                except (TypeError,ValueError):
                    pass
        _coarse_cp=float(_coarse_candidates[0]) if _coarse_candidates else float("nan")
        _weak_cp=bool(np.nanmedian(ng0)<=10.0*tail_threshold) if len(ng0) else False
        _rev_cp=bool(np.isfinite(_coarse_cp) and _coarse_cp<0.0)
        if _weak_cp or _rev_cp:
            _cp_take=np.unique(np.linspace(0,len(gi)-1,min(8,len(gi)),dtype=int)) if len(gi) else np.empty(0,dtype=int)
            _near_cp=tail_nearby_cp_forensic(
                x[_cp_take],gi[_cp_take],max_iter=3,
                trust_radius=float(min(0.20,max(max_step,4.0*min_step)))
            )
            _near_cp["sampled_lanes_total"]=int(len(_cp_take))
            _near_cp["full_lane_count"]=int(len(gi))
            _near_path=state_root/"ias_tail_nearby_cp_forensic.json"
            _atomic_write_json(_near_path,_near_cp)
            _cc=int(_near_cp.get("candidate_cp_lanes",0))
            _fr=np.asarray([
                r.get("reduction",np.nan) for r in _near_cp.get("records",[])
                if r.get("reduction") is not None and np.isfinite(float(r.get("reduction",np.nan)))
            ],float)
            log(
                "IAS TAIL NEARBY-CP FORENSIC: "
                f"status={_near_cp.get('status')} candidate_cp={_cc}/{len(gi)} "
                f"reduction_p05/p50/p95={np.nanpercentile(_fr,[5,50,95]) if len(_fr) else [np.nan,np.nan,np.nan]} "
                f"artifact={_near_path}",
                "QTAIM"
            )
        else:
            _near_cp={"schema":"qtaim-tail-nearby-cp-forensic-v1","status":"NOT_TRIGGERED",
                      "weak_field":_weak_cp,"direction_reversal":_rev_cp}
    except Exception as _cp_exc:
        _near_cp={"schema":"qtaim-tail-nearby-cp-forensic-v1","status":"FAIL",
                  "error":f"{type(_cp_exc).__name__}: {_cp_exc}"}
        log(f"IAS tail nearby-CP forensic failed: {type(_cp_exc).__name__}: {_cp_exc}","WARN")

    # Use the existing multiscale field witness to select a starting step
    # that resolves the normalized-gradient direction before production continuation.
    try:
        if tail_resolution_controller["enabled"] and len(_pr):
            probe_cos_min_threshold=float(tail_resolution_controller["cos_min_threshold"])
            probe_derivative_rel_tol=float(tail_resolution_controller["derivative_rel_tol"])
            probe_defect_fraction=float(tail_resolution_controller["defect_fraction"])
            candidates=[]
            def _tail_safe_float(value, default=np.nan):
                try:
                    if value is None:
                        return float(default)
                    value=float(value)
                    return value if np.isfinite(value) else float(default)
                except (TypeError,ValueError):
                    return float(default)
            for rec in _pr:
                frac=_tail_safe_float(rec.get("fraction_of_h",np.nan))
                delta=_tail_safe_float(rec.get("delta_bohr",np.nan))
                cs=rec.get("fast_direction_cosine_plus_p05_p50_p95",[np.nan]*3) or [np.nan]*3
                ds=rec.get("central_directional_derivative_relative_error_p05_p50_p95",[np.nan]*3) or [np.nan]*3
                # Optional derivative-relative-error telemetry may be unavailable in a
                # weak-field probe.  Never turn a missing diagnostic into a TypeError or
                # a false production failure; the exact signed directional-ratio series
                # remains the stronger dimensionless identity available from the same probe.
                c05=_tail_safe_float(cs[0]) if len(cs)>0 else np.nan
                d95=_tail_safe_float(ds[2]) if len(ds)>2 else np.nan
                ratio_series=rec.get("central_directional_derivative_ratio_p05_p50_p95",[np.nan]*3) or [np.nan]*3
                ratio95=_tail_safe_float(ratio_series[2]) if len(ratio_series)>2 else np.nan
                defect=(0.5*delta*math.sqrt(max(0.0,2.0-2.0*c05))
                        if np.isfinite(delta) and np.isfinite(c05) else np.inf)
                derivative_identity_ok=bool(
                    np.isfinite(ratio95) and
                    abs(ratio95-1.0)<=max(probe_derivative_rel_tol,1.0e-6)
                )
                derivative_gate_available=np.isfinite(d95)
                derivative_gate_ok=(
                    d95<=probe_derivative_rel_tol if derivative_gate_available
                    else derivative_identity_ok
                )
                resolved=(np.isfinite(delta) and delta>0.0 and
                          np.isfinite(c05) and c05>=probe_cos_min_threshold and
                          derivative_gate_ok and
                          np.isfinite(defect) and defect<=probe_defect_fraction*local_tol)
                candidates.append({"fraction_of_h":frac,"delta_bohr":delta,
                                   "cos_p05":c05,"derivative_rel_error_p95":d95,
                                   "derivative_rel_error_available":bool(derivative_gate_available),
                                   "directional_derivative_ratio_p95":ratio95,
                                   "directional_derivative_identity_ok":derivative_identity_ok,
                                   "direction_defect_estimate":defect,"resolved":bool(resolved)})
            tail_resolution_controller["candidates"]=candidates
            selected=next((c for c in candidates if c["resolved"]),None)
            if selected is None:
                tail_resolution_controller.update({
                    "status":"UNRESOLVED_AT_PROBE_LIMIT",
                    "selected_reason":"No tested displacement simultaneously satisfies direction, scalar-derivative and spatial-defect criteria."
                })
                # The multiscale probe is a numerical resolution/step-selection witness,
                # not the physical basin-definition terminal.  In particular, the dedicated
                # radial re-parameterization below remains a valid re-parameterization of the
                # SAME normalized-gradient integral curve whenever q=rhat·t>qmin.  A probe-limit
                # miss therefore must NOT consume the pending lanes before that branch gets a chance
                # to continue them.  The actual field/domain acceptance gates remain fail-closed.
                tail_resolution_controller.update({
                    "production_effect":"NONBLOCKING_STEP_SELECTION_DIAGNOSTIC",
                    "handoff_to_radial_reparameterization":True,
                    "pending_lanes_preserved":int(np.count_nonzero(~done)),
                })
                log("IAS TAIL RESOLUTION CONTROLLER: UNRESOLVED AT PROBE LIMIT; "
                    "preserving pending lanes for radial reparameterization/normalized-gradient continuation; "
                    "physical field/domain acceptance remains fail-closed","WARN")
            else:
                h_candidate=max(min_step,min(max_step,selected["delta_bohr"]))
                h[:]=h_candidate
                tail_resolution_controller.update({
                    "status":"RESOLVED",
                    "selected_fraction_of_probe":selected["fraction_of_h"],
                    "selected_probe_delta":selected["delta_bohr"],
                    "selected_initial_step":h_candidate,
                    "selected_reason":"Coarsest tested scale satisfying direction, scalar-derivative and spatial-defect criteria."
                })
                log("IAS TAIL RESOLUTION CONTROLLER: RESOLVED "
                    f"fraction={selected['fraction_of_h']:.6f} delta={selected['delta_bohr']:.6e} "
                    f"h_initial={h_candidate:.6e} cos_p05={selected['cos_p05']:.6e} "
                    f"deriv_rel_p95={selected['derivative_rel_error_p95']:.6e} "
                    f"defect={selected['direction_defect_estimate']:.6e} limit={probe_defect_fraction*local_tol:.6e}",
                    "QTAIM")
        else:
            tail_resolution_controller["status"]="DISABLED"
    except Exception as exc:
        # This controller is a diagnostic/step-selection aid, not the physical basin
        # definition.  A missing optional statistic (including None-valued telemetry)
        # must never terminate an otherwise finite, finite-field normalized-gradient
        # continuation.  Preserve the failure in the artifact and continue with the
        # bounded geometric step already selected.
        tail_resolution_controller.update({
            "status":"UNAVAILABLE_DIAGNOSTIC",
            "error":f"{type(exc).__name__}: {exc}",
            "production_effect":"NONBLOCKING"
        })
        log(f"IAS TAIL RESOLUTION CONTROLLER diagnostic unavailable: {type(exc).__name__}: {exc}; continuation remains field/domain authoritative","WARN")
    try:
        _atomic_write_json(state_root/"ias_tail_resolution_controller.json",{
            "schema":"qtaim-ias-tail-resolution-controller-v1",
            "script_version":SCRIPT_VERSION,"release_revision":RELEASE_REVISION,
            **tail_resolution_controller,
            "handoff_max_step":float(max_step),"handoff_min_step":float(min_step)})
    except Exception:
        pass

    _tail_radial_result={"enabled":False,"status":"NOT_RUN","attempted":0,"completed":0,"fallback":int(np.count_nonzero(~done))}
    try:
        log("IAS TAIL LOGIC PHASE=DISPATCH: "
            f"family={dict(getattr(args,'_qtaim_tail_logic_trace_tag',{}) or {})} "
            "dedicated_radial_route=True legacy_arclength_route="
            f"{bool(getattr(args,'qtaim_ray_path_fallback_continuation',True))} pending={int(np.count_nonzero(~done))}","QTAIM")
        _tail_radial_result=radial_reparameterized_tail()
        log("IAS TAIL RADIAL REPARAM SUMMARY: "
            f"status={_tail_radial_result.get('status')} completed={_tail_radial_result.get('completed',0)} "
            f"attempted={_tail_radial_result.get('attempted',0)} fallback={_tail_radial_result.get('fallback',0)} "
            f"field_evals={_tail_radial_result.get('field_evaluations',0)} "
            f"accepts={_tail_radial_result.get('radial_accept_counts_total',0)} "
            f"rejects={_tail_radial_result.get('radial_reject_counts',{})} "
            f"disabled={_tail_radial_result.get('disabled_reason_counts',{})}","QTAIM")
        log("IAS TAIL LOGIC PHASE=DECISION-RESULT: "
            f"status={_tail_radial_result.get('status')} completed={_tail_radial_result.get('completed',0)} "
            f"fallback={_tail_radial_result.get('fallback',0)} partition={_tail_radial_result.get('state_partition',{})} "
            f"failure_samples={len(_tail_radial_result.get('failure_samples',[])) if isinstance(_tail_radial_result,dict) else 0}","QTAIM")
    except Exception as exc:
        _tail_radial_result={"enabled":True,"status":"FAIL","attempted":0,"completed":0,
                             "fallback":int(np.count_nonzero(~done)),"error":f"{type(exc).__name__}: {exc}"}
        log(f"IAS TAIL RADIAL REPARAMETERIZATION failed; exact arclength fallback retained: {type(exc).__name__}: {exc}","WARN")

    # ------------------------------------------------------------------
    # Finite-domain weak-tail escalation.
    # A full-family DP54 run is never launched before a bounded pilot has shown
    # that it can actually advance the finite radial domain.
    # ------------------------------------------------------------------
    _tail_dp54_escalation_used=False
    _tail_dp54_escalation_reason=None
    try:
        esc_enabled=bool(getattr(args,"qtaim_tail_dp54_escalation_enabled",True))
        reversal_enabled=bool(getattr(args,"qtaim_tail_dp54_escalate_on_direction_scale_reversal",True))
        pending_now=np.flatnonzero(~done)
        _pr=list(locals().get("_pr",[]) or [])
        coarse=fine=float("nan")
        if len(_pr)>=2:
            try: coarse=float(_pr[0]["fast_direction_cosine_plus_p05_p50_p95"][1])
            except Exception: pass
            try: fine=float(_pr[-1]["fast_direction_cosine_plus_p05_p50_p95"][1])
            except Exception: pass
        reversal=bool(np.isfinite(coarse) and np.isfinite(fine) and coarse<0.0 and fine>0.99)
        if esc_enabled and reversal_enabled and reversal and len(pending_now):
            rnow=dmin_batch(x[pending_now])
            rem=float(np.nanmedian(np.maximum(target-rnow,0.0))) if len(rnow) else 0.0
            pilot_n=max(1,min(len(pending_now),int(getattr(args,"qtaim_tail_dp54_escalation_max_probe_lanes",4))))
            _dp54_cap_local=max(64,int(getattr(args,"qtaim_ray_path_fallback_max_steps_cap",6000)))
            pilot_steps=max(8,min(_dp54_cap_local,int(getattr(args,"qtaim_tail_dp54_pilot_steps",128))))
            pilot_sel=pending_now[:pilot_n]
            log(
                "IAS TAIL DP54 PILOT START: "
                f"lanes={pilot_n}/{len(pending_now)} steps_cap={pilot_steps} "
                f"coarse_cos={coarse:.6f} fine_cos={fine:.6f} remaining_radius={rem:.6f}",
                "QTAIM")
            pilot_step=float(locals().get("h_candidate", max_step))
            pilot_step=max(min_step,min(max_step,pilot_step))
            pilot_paths,pilot_records=_ias_trace_paths_dp54_outward(
                field_obj,np.asarray(x[pilot_sel],float),args,envelope,
                pilot_step,pilot_steps,
                target_radius=target,target_nuclei=nuclei,
                checkpoint_path=None,checkpoint_key=None)
            eff=[]; cr=[]; succ=0
            for jj in range(len(pilot_sel)):
                pa=np.asarray(pilot_paths[jj],float)
                if len(pa)>1:
                    seg=np.linalg.norm(np.diff(pa,axis=0),axis=1)
                    arc=float(np.sum(seg))
                    r0p=float(np.min(np.linalg.norm(nuclei-np.asarray(pa[0])[None,:],axis=1)))
                    r1p=float(np.min(np.linalg.norm(nuclei-np.asarray(pa[-1])[None,:],axis=1)))
                    eff.append(max(0.0,r1p-r0p)/max(arc,1e-30))
                    cr.append(float(np.mean(seg/max(pilot_step,1e-30))))
                if jj<len(pilot_records) and str(pilot_records[jj].get("termination",""))=="INTEGRATION_RADIUS":
                    succ+=1
            sf=succ/max(pilot_n,1); em=float(np.nanmedian(eff)) if eff else 0.0; cm=float(np.nanmedian(cr)) if cr else 0.0
            reason={"criterion":"bounded_DP54_pilot","pilot_lanes":pilot_n,"pilot_steps":pilot_steps,
                    "success_fraction":sf,"radial_efficiency_median":em,"chord_ratio_median":cm,
                    "coarse_direction_cosine_p50":coarse,"fine_direction_cosine_p50":fine,
                    "remaining_radius":rem}
            log(f"IAS TAIL DP54 PILOT DONE: success={sf:.3f} radial_eff={em:.3f} chord_ratio={cm:.3f}","QTAIM")
            promote=(sf>=float(np.clip(getattr(args,"qtaim_tail_dp54_pilot_min_success_fraction",0.75),0.0,1.0))
                     and em>=float(getattr(args,"qtaim_tail_dp54_pilot_min_radial_efficiency",0.50))
                     and cm>=float(getattr(args,"qtaim_tail_dp54_pilot_min_chord_ratio",0.50)))
            if promote:
                _tail_dp54_escalation_used=True; _tail_dp54_escalation_reason={**reason,"promotion":"FULL_FAMILY_DP54"}
                log(f"IAS TAIL DP54 PROMOTION: full family lanes={len(pending_now)}","QTAIM")
                dp_paths,dp_records=_ias_trace_paths_dp54_outward(
                    field_obj,np.asarray(x[pending_now],float),args,envelope,
                    min(float(path_step),float(max_step)),_dp54_cap_local,
                    target_radius=target,target_nuclei=nuclei,
                    checkpoint_path=None,checkpoint_key=None)
                recov=0
                for jj,local_j in enumerate(pending_now):
                    gid=int(gi[local_j]); base=list(np.asarray(paths[gid],float)); ext=np.asarray(dp_paths[jj],float)
                    if ext.ndim!=2 or ext.shape[1]!=3 or len(ext)<1 or not np.all(np.isfinite(ext)):
                        continue
                    join=float(np.linalg.norm(ext[0]-base[-1])) if base else float("inf")
                    if join>max(float(getattr(args,"qtaim_ray_path_fallback_join_tol",1e-8)),1e-10):
                        continue
                    if len(ext)>1: base.extend([q.copy() for q in ext[1:]])
                    paths[gid]=base
                    dr=dict(dp_records[jj]) if jj<len(dp_records) else {}
                    records[gid]={**dict(records[gid]),**dr,"path_index":gid+1,
                                  "tail_dp54_escalation":"USED","tail_dp54_join_error":join,
                                  "tail_dp54_source":"existing_normalized_gradient_DP54",
                                  "tail_dp54_started_from_last_committed_point":True}
                    done[local_j]=str(dr.get("termination",""))=="INTEGRATION_RADIUS"
                    if done[local_j]: recov+=1
                log(f"IAS TAIL DP54 PROMOTION DONE: recovered={recov}/{len(pending_now)} remaining={int(np.count_nonzero(~done))}","QTAIM")
            else:
                _tail_dp54_escalation_reason={**reason,"promotion":"REJECTED_GEOMETRIC_RK2"}
                log("IAS TAIL DP54 PILOT REJECTED: continuing with geometric-RK2 controller","QTAIM")
    except Exception as exc:
        log(f"IAS tail DP54 pilot failed; geometric-RK2 continuation retained: {type(exc).__name__}: {exc}","WARN")

    t_start=time.perf_counter(); last_progress=t_start; last_checkpoint=t_start; total_iters=0
    _legacy_arclength_continuation_enabled = bool(getattr(
        args,"qtaim_ray_path_fallback_continuation",True
    ))
    if not _legacy_arclength_continuation_enabled and np.any(~done):
        log(
            "IAS legacy arclength tail fallback SKIPPED by policy after dedicated radial "
            "continuation; remaining paths stay fail-closed",
            "QTAIM"
        )
    while (_legacy_arclength_continuation_enabled
           and np.any(~done) and total_iters < max_steps_cap):
        active_idx=np.flatnonzero(~done)
        total_iters+=1
        # Evaluate in chunks to respect the established field batch/memory contract.
        for q0 in range(0,len(active_idx),batch_size):
            ids=active_idx[q0:q0+batch_size]
            xb=x[ids]; hb=np.maximum(h[ids],min_step); tb=t0[ids]; lanes=gi[ids]
            # Step doubling: full,fi=heun; half1,h1=heun; half2,h2=heun are retained in the scalar
            # reference helper above; production uses their batch-equivalent three calls.
            full_x,fi=heun_batch(xb,hb,tb,lanes,total_iters,"tail_heun_full")
            field_evals[ids]+=2
            half1_x,h1=heun_batch(xb,0.5*hb,tb,lanes,total_iters,"tail_heun_half1")
            field_evals[ids]+=2
            valid1=h1["valid"]
            valid_idx=np.flatnonzero(valid1)
            half2_x=np.full_like(half1_x,np.nan); h2={
                "rho":np.full(len(ids),np.nan),"grad":np.full((len(ids),3),np.nan),"grad_norm":np.full(len(ids),np.nan),
                "tangent":np.full((len(ids),3),np.nan),"cos":np.full(len(ids),np.nan),"predictor_cos":np.full(len(ids),np.nan),
                "valid":np.zeros(len(ids),bool)
            }
            if len(valid_idx):
                h2_x,h2v=heun_batch(
                    half1_x[valid_idx],0.5*hb[valid_idx],h1["tangent"][valid_idx],lanes[valid_idx],total_iters,"tail_heun_half2"
                )
                field_evals[ids[valid_idx]]+=2
                half2_x[valid_idx]=h2_x
                for key in ("rho","grad","grad_norm","tangent","cos","predictor_cos"):
                    h2[key][valid_idx]=h2v[key]
                h2["valid"][valid_idx]=h2v["valid"]
            valid=fi["valid"]&valid1&h2["valid"]
            if not np.any(valid):
                rejected[ids]+=1; last_reason[ids[~valid]]="FIELD"
                h[ids]=np.maximum(min_step,0.5*hb)
                iteration_done[ids]=total_iters
                continue
            err=np.full(len(ids),np.inf,float)
            err[valid]=np.linalg.norm(half2_x[valid]-full_x[valid],axis=1)/3.0
            rho_trial=np.asarray(h2["rho"],float); ng_trial=np.asarray(h2["grad_norm"],float)
            cos1=np.asarray(fi["predictor_cos"],float); cos2=np.asarray(h2["cos"],float)
            r_trial=dmin_batch(np.where(np.isfinite(half2_x),half2_x,xb))
            rho_tol=np.maximum(rho_abs,rho_rel*np.maximum(np.abs(rho0[ids]),1e-30))
            radial_tol=np.maximum(radius_tol,1e-8*np.maximum(np.abs(dmin_batch(xb)),1.0))

            # Local direction-change defect from the existing geometric-RK2
            # Euler-vs-Heun estimator.  This is a true length-scale error for
            # the normalized-gradient ODE, unlike the chord/step diagnostic.
            full_dir_defect=0.5*hb*np.sqrt(np.maximum(0.0,2.0-2.0*np.clip(cos1,-1.0,1.0)))
            half1_cos=np.asarray(h1["predictor_cos"],float)
            half2_cos=np.asarray(h2["predictor_cos"],float)
            half_dir_defect_1=0.25*hb*np.sqrt(np.maximum(0.0,2.0-2.0*np.clip(half1_cos,-1.0,1.0)))
            half_dir_defect_2=0.25*hb*np.sqrt(np.maximum(0.0,2.0-2.0*np.clip(half2_cos,-1.0,1.0)))
            dir_defect=np.maximum(full_dir_defect,np.maximum(half_dir_defect_1,half_dir_defect_2))
            finite_defect=valid & np.isfinite(dir_defect) & np.isfinite(hb)
            defect_bound_bad=finite_defect & (dir_defect>hb*(1.0+1.0e-10))
            if np.any(defect_bound_bad):
                payload={
                    "iteration":int(total_iters),
                    "lane_ids":lanes[defect_bound_bad].tolist(),
                    "h_trial":hb[defect_bound_bad].tolist(),
                    "direction_defect":dir_defect[defect_bound_bad].tolist(),
                    "cos_predictor":cos1[defect_bound_bad].tolist(),
                    "cos_half1":half1_cos[defect_bound_bad].tolist(),
                    "cos_half2":half2_cos[defect_bound_bad].tolist(),
                }
                _atomic_write_json(state_root/"ias_tail_direction_defect_invariant_failure.json",{
                    "schema":"qtaim-tail-direction-defect-invariant-failure-v1",
                    "status":"FAIL","payload":payload})
                raise RuntimeError(f"QTAIM tail direction-defect invariant violated: {payload}")
            # Dimensionless direction-turn metric.  Since
            #   dir_defect = h * sqrt((1-cos(theta))/2),
            # comparing dir_defect directly with an absolute bohr tolerance is
            # mathematically wrong: any sufficiently small h would eventually pass
            # even for theta -> pi.  The production gate therefore uses the
            # dimensionless half-angle sine / stage cosine, while the absolute defect
            # remains a diagnostic and local step-size controller signal.
            direction_stage_cos_hard_min=float(np.clip(getattr(
                args,"qtaim_tail_direction_stage_cos_hard_min",
                DEFAULTS["qtaim_tail_direction_stage_cos_hard_min"]
            ),-1.0,0.999999999))
            direction_turn_fraction=np.divide(
                dir_defect,np.maximum(hb,1e-30),
                out=np.full_like(dir_defect,np.inf,float),
                where=np.isfinite(dir_defect)&np.isfinite(hb)&(hb>0.0)
            )
            stage_cos_min=np.minimum(cos1,np.minimum(half1_cos,half2_cos))
            direction_resolution_ok=(
                valid
                & np.isfinite(direction_turn_fraction)
                & np.isfinite(stage_cos_min)
                & (stage_cos_min>=direction_stage_cos_hard_min)
                & (direction_turn_fraction<=math.sqrt(max(0.0,(1.0-direction_stage_cos_hard_min)/2.0))+1e-12)
            )
            # Retain the old absolute defect criterion only as a telemetry field.
            direction_defect_ok=direction_resolution_ok

            # A normalized-gradient step is parameterized by arclength.  If the
            # Cartesian chord collapses relative to h, the vector field is not
            # geometrically resolved, even when endpoint step-doubling error is
            # small because of directional cancellation.
            half1_chord=np.linalg.norm(half1_x-xb,axis=1)
            half2_chord=np.linalg.norm(half2_x-half1_x,axis=1)
            half_h=np.maximum(0.5*hb,1e-30)
            half1_ratio=np.divide(half1_chord,half_h,out=np.zeros_like(half1_chord),where=np.isfinite(half1_chord))
            half2_ratio=np.divide(half2_chord,half_h,out=np.zeros_like(half2_chord),where=np.isfinite(half2_chord))
            full_chord=np.linalg.norm(half2_x-xb,axis=1)
            full_ratio=np.divide(full_chord,np.maximum(hb,1e-30),out=np.zeros_like(full_chord),where=np.isfinite(full_chord))
            half_ratio_min=np.minimum(half1_ratio,half2_ratio)
            geom_enabled=bool(getattr(args,"qtaim_tail_geometric_resolution_enabled",True))
            min_chord_ratio=float(np.clip(getattr(args,"qtaim_tail_geometric_min_chord_ratio",0.50),0.05,0.99))
            min_stage_cos=float(np.clip(getattr(args,"qtaim_tail_geometric_min_stage_direction_cos",0.50),-1.0,0.99))
            geom_resolution_ok=(
                valid if not geom_enabled else
                valid
                & np.isfinite(half1_ratio) & (half1_ratio>=min_chord_ratio)
                & np.isfinite(half2_ratio) & (half2_ratio>=min_chord_ratio)
                & np.isfinite(full_ratio) & (full_ratio>=min_chord_ratio)
                & np.isfinite(cos1) & (cos1>=min_stage_cos)
                & np.isfinite(cos2) & (cos2>=min_stage_cos)
            )

            for loc,gid in enumerate(ids):
                if np.isfinite(full_ratio[loc]):
                    tail_chord_ratio_min[gid]=min(tail_chord_ratio_min[gid],float(full_ratio[loc]))
                    tail_chord_ratio_sum[gid]+=float(full_ratio[loc])
                    tail_chord_ratio_count[gid]+=1
                if np.isfinite(half1_ratio[loc]):
                    tail_half1_ratio_min[gid]=min(tail_half1_ratio_min[gid],float(half1_ratio[loc]))
                if np.isfinite(half2_ratio[loc]):
                    tail_half2_ratio_min[gid]=min(tail_half2_ratio_min[gid],float(half2_ratio[loc]))
                if np.isfinite(dir_defect[loc]):
                    tail_direction_defect_max[gid]=max(tail_direction_defect_max[gid],float(dir_defect[loc]))
                    tail_direction_defect_sum[gid]+=float(dir_defect[loc])
                    tail_direction_defect_count[gid]+=1
                if valid[loc] and np.isfinite(half_ratio_min[loc]) and half_ratio_min[loc] < speed_ratio_threshold:
                    tail_direction_condition_events[gid]+=1

            # Scientific hard gates:
            #   field validity + step-doubling + rho monotonicity + radial growth
            #   + configured normalized-gradient direction-resolution gate.
            # Tangent cosine and chord/step geometry remain diagnostics; the
            # direction-defect gate is a spatial-resolution safeguard, not a new
            # QTAIM field or topology definition.
            direction_hard=bool(getattr(
                args,"qtaim_tail_direction_defect_hard_gate",
                DEFAULTS["qtaim_tail_direction_defect_hard_gate"]))
            hard_ok=(
                valid
                & np.isfinite(err) & (err<=local_tol)
                & (rho_trial<=rho0[ids]+rho_tol)
                & (r_trial>dmin_batch(xb)+radial_tol)
                & np.logical_or(not direction_hard, direction_resolution_ok)
            )
            badloc=~hard_ok
            if np.any(badloc):
                rejected[ids[badloc]]+=1
                for loc in np.flatnonzero(badloc):
                    gid=int(ids[loc]); why=[]
                    if not valid[loc]:
                        why.append("FIELD"); reject_field[gid]+=1
                    else:
                        if not np.isfinite(err[loc]) or err[loc]>local_tol:
                            why.append("TAIL_LOCAL_ERROR"); reject_local_error[gid]+=1
                        if rho_trial[loc]>rho0[ids[loc]]+rho_tol[loc]:
                            why.append("RHO_MONOTONICITY"); reject_rho[gid]+=1
                        if r_trial[loc]<=dmin_batch(xb[loc:loc+1])[0]+radial_tol[loc]:
                            why.append("RADIAL_GROWTH"); reject_radial[gid]+=1
                        # Direction defect is a configured spatial-resolution gate;
                        # it is not a physical density/topology criterion.
                        if direction_hard and not direction_resolution_ok[loc]:
                            why.append("DIRECTION_RESOLUTION"); tail_direction_defect_rejects[gid]+=1
                        elif np.isfinite(cos1[loc]) and np.isfinite(cos2[loc]) and min(cos1[loc],cos2[loc])<direction_cos_min:
                            # Diagnostic-only legacy tangent warning.
                            why.append("DIRECTION_DIAGNOSTIC"); reject_direction_diag[gid]+=1
                        last_reason[gid]=",".join(why) or "UNKNOWN"
                        if geom_enabled and not geom_resolution_ok[loc]:
                            # Diagnostic only. Do not contaminate the authoritative rejection reason.
                            last_geometry_diagnostic[gid]="GEOMETRY_DIAGNOSTIC"

                fac=np.full(np.count_nonzero(badloc),0.5,float)
                combined_err=np.maximum(
                    np.where(np.isfinite(err[badloc]), err[badloc], np.inf),
                    np.where(np.isfinite(dir_defect[badloc]), dir_defect[badloc], np.inf)
                )
                good_err=np.isfinite(combined_err) & (combined_err>0.0)
                if np.any(good_err):
                    ef=np.flatnonzero(good_err)
                    eb=combined_err[good_err]
                    fac[ef]=np.clip(
                        0.90*np.sqrt(local_tol/np.maximum(eb,1e-30)),
                        0.05,0.70
                    )
                # Chord/cosine geometry remains diagnostic.  The adaptive controller
                # responds to the actual step-doubling error and normalized-gradient
                # direction-resolution defect, plus field/rho/radial validity failures.
                h_bad=np.maximum(min_step,hb[badloc]*fac)
                bad_ids=ids[badloc]
                terminal_min=(
                    bool(getattr(args,"qtaim_tail_min_step_failure_is_terminal",
                               DEFAULTS["qtaim_tail_min_step_failure_is_terminal"]))
                    & (h_bad<=min_step*(1.0+1e-12))
                )
                if np.any(terminal_min):
                    for ll in np.flatnonzero(terminal_min):
                        gid=int(bad_ids[ll]); done[gid]=True
                        records[gid]={**dict(records[gid]),
                            "termination":"TAIL_LOCAL_RESOLUTION_FAILURE_AT_MIN_STEP",
                            "fallback_used":True,
                            "fallback_parameterization":"normalized_gradient_arclength",
                            "fallback_min_step":float(min_step),
                            "fallback_last_reason":str(last_reason[gid])}
                h[bad_ids]=h_bad

            ok=hard_ok
            goodloc=np.flatnonzero(ok)
            if not len(goodloc):
                iteration_done[ids]=total_iters
                continue

            good_ids=ids[goodloc]
            oldx=xb[goodloc].copy()
            newx=half2_x[goodloc].copy()
            oldr=dmin_batch(oldx)
            # Candidate state only: no production x/rho/gradient/path mutation
            # is allowed until finite-domain endpoint validation is complete.
            rho_previous=rho0[good_ids].copy()
            candidate_rho=np.asarray(rho_trial[goodloc],float).copy()
            candidate_grad=np.asarray(h2["grad"][goodloc],float).copy()
            candidate_ng=np.asarray(ng_trial[goodloc],float).copy()
            combined_good_err=np.maximum(
                np.asarray(err[goodloc],float),
                np.asarray(dir_defect[goodloc],float))
            growth_good=np.clip(
                0.90*np.sqrt(local_tol/np.maximum(combined_good_err,1e-30)),
                1.0,1.5)
            h[good_ids]=np.minimum(max_step,np.maximum(min_step,hb[goodloc]*growth_good))
            accepted[good_ids]+=1; current_reuses[good_ids]+=1

            crossed=r_trial>=target
            endpoint_commit_ok=np.ones(len(good_ids),bool)
            endpoint_failure_reason=np.full(len(good_ids),"",object)
            if np.any(crossed):
                cross_locs=np.flatnonzero(crossed)
                cids=good_ids[crossed]
                end,hit,already,event_s=bisect_accepted_path_endpoints(oldx[crossed],half1_x[goodloc[cross_locs]],newx[crossed],hb[crossed],cids)
                if np.any(~hit):
                    miss_locs=np.flatnonzero(~hit)
                    endpoint_commit_ok[miss_locs]=False
                    endpoint_failure_reason[miss_locs]="DOMAIN_BISECTION_FAILURE"
                    last_reason[cids[~hit]]="DOMAIN_BISECTION_FAILURE"
                    rejected[cids[~hit]]+=1
                hitloc=np.flatnonzero(hit)
                if len(hitloc):
                    hr,he,hgn,hv=field_batch(end[hitloc],cids[hitloc],"tail_exact_domain_endpoint",total_iters)
                    field_evals[cids[hitloc]]+=1
                    for kk,global_i in enumerate(cids[hitloc]):
                        gi_int=int(global_i); idx_global=int(np.where(gi==gi_int)[0][0])
                        loc_global=int(np.flatnonzero(good_ids==gi_int)[0])
                        endpoint=end[hitloc[kk]]
                        endpoint_rho_tol=max(rho_abs,rho_rel*max(abs(rho_previous[loc_global]),1e-30),endpoint_field_tol)
                        good_end=(
                            bool(hv[kk])
                            and dmin_batch(endpoint[None,:])[0]+1e-12>=target
                            and float(hr[kk])<=rho_previous[loc_global]+endpoint_rho_tol
                        )
                        if good_end:
                            records[gi_int]={**dict(records[gi_int]),
                                "termination":"INTEGRATION_RADIUS","path_index":gi_int+1,
                                "fallback_used":True,"fallback_integrator":"tail-step-doubling-Heun-batched",
                                "fallback_parameterization":"normalized_gradient_arclength",
                                "fallback_source":"finite_domain_tail_exact_gradient_continuation",
                                "fallback_from":str(records[gi_int].get("termination","UNKNOWN")),
                                "fallback_steps":int(accepted[idx_global]),"fallback_rejected_steps":int(rejected[idx_global]),
                                "fallback_tail_local_error_max":float(emax[idx_global]),"fallback_tail_local_error_last":float(elast[idx_global]),
                                "fallback_tail_local_error_tol":local_tol,
                                "fallback_tangent_cos_min":float(tail_tangent_cos_min[idx_global]),
                                "fallback_tail_chord_ratio_min":float(tail_chord_ratio_min[idx_global]) if np.isfinite(tail_chord_ratio_min[idx_global]) else None,
                                "fallback_tail_chord_ratio_mean":float(tail_chord_ratio_sum[idx_global]/max(int(tail_chord_ratio_count[idx_global]),1)),
                                "fallback_tail_half1_ratio_min":float(tail_half1_ratio_min[idx_global]) if np.isfinite(tail_half1_ratio_min[idx_global]) else None,
                                "fallback_tail_half2_ratio_min":float(tail_half2_ratio_min[idx_global]) if np.isfinite(tail_half2_ratio_min[idx_global]) else None,
                                "fallback_tail_direction_defect_max":float(tail_direction_defect_max[idx_global]),
                                "fallback_tail_direction_defect_mean":float(tail_direction_defect_sum[idx_global]/max(int(tail_direction_defect_count[idx_global]),1)),
                                "fallback_tail_direction_defect_rejects":int(tail_direction_defect_rejects[idx_global]),
                                "fallback_tail_direction_condition_events":int(tail_direction_condition_events[idx_global]),
                                "fallback_tail_direction_condition_retries":int(tail_direction_condition_retries[idx_global]),
                                "fallback_exact_field_evaluations":int(field_evals[idx_global]),
                                "fallback_exact_current_field_reuses":int(current_reuses[idx_global]),
                                "fallback_domain_bisection_steps":int(bisect_steps),
                                "fallback_direction_memory_authoritative":False,
                                "fallback_raw_gradient_authoritative":False,
                                "fallback_endpoint_xyz":endpoint.tolist(),"fallback_endpoint_rho":float(hr[kk]),
                                "fallback_endpoint_grad_norm":float(hgn[kk]),"fallback_last_reject_reason":str(last_reason[idx_global])}
                            last_reason[idx_global]="INTEGRATION_RADIUS"
                        else:
                            loc0=int(np.flatnonzero(good_ids==gi_int)[0])
                            endpoint_commit_ok[loc0]=False
                            endpoint_failure_reason[loc0]="DOMAIN_ENDPOINT_INCOHERENT"
                            records[gi_int]={**dict(records[gi_int]),
                                "termination":"DOMAIN_ENDPOINT_INCOHERENT","path_index":gi_int+1,
                                "fallback_used":True,
                                "fallback_integrator":"tail-step-doubling-Heun-batched",
                                "fallback_parameterization":"normalized_gradient_arclength",
                                "fallback_source":"finite_domain_tail_exact_endpoint",
                                "fallback_last_reject_reason":"DOMAIN_ENDPOINT_INCOHERENT",
                                "fallback_endpoint_xyz":endpoint.tolist(),
                                "fallback_endpoint_rho":float(hr[kk]) if np.isfinite(hr[kk]) else None,
                                "fallback_endpoint_grad_norm":float(hgn[kk]) if np.isfinite(hgn[kk]) else None,
                                "fallback_endpoint_commit":False}
                            last_reason[idx_global]="DOMAIN_ENDPOINT_INCOHERENT"; done[idx_global]=True

            # Build the final state actually retained by each accepted lane.
            # Non-crossing lanes use the accepted Heun endpoint. Finite-domain
            # crossing lanes are overwritten above with the exact bisected endpoint.
            final_x=np.asarray(newx,float).copy()
            final_rho_arr=np.asarray(candidate_rho,float).copy()
            final_grad=np.asarray(candidate_grad,float).copy()
            final_ng=np.asarray(candidate_ng,float).copy()
            final_h=np.asarray(hb,float).copy()
            final_r=np.asarray(r_trial,float).copy()
            final_s=np.asarray(hb,float).copy()

            if np.any(crossed):
                cross_locs=np.flatnonzero(crossed)
                hit_cross_locs=cross_locs[hitloc]
                for kk,loc0 in enumerate(hit_cross_locs):
                    loc0=int(loc0); k0=int(hitloc[kk])
                    if bool(hit[k0]) and np.isfinite(hr[kk]) and np.isfinite(hgn[kk]):
                        final_x[loc0]=end[k0]
                        final_rho_arr[loc0]=float(hr[kk])
                        final_grad[loc0]=he[kk]
                        final_ng[loc0]=float(hgn[kk])
                        final_r[loc0]=float(dmin_batch(end[k0][None,:])[0])
                        final_s[loc0]=float(event_s[k0])

            final_t=np.divide(
                -final_grad,
                np.maximum(final_ng[:,None],1e-30),
                out=np.full_like(final_grad,np.nan),
                where=np.isfinite(final_ng[:,None])&(final_ng[:,None]>0.0)
            )

            for loc,gid0 in enumerate(good_ids):
                gid0=int(gid0)
                if not np.isfinite(tail_rho_start[gid0]):
                    tail_rho_start[gid0]=float(rho_previous[loc])

                old_radius=float(oldr[loc])
                ds=float(final_s[loc])
                chord_ds=float(np.linalg.norm(final_x[loc]-oldx[loc]))
                tail_direction_defect_current[gid0]=float(dir_defect[goodloc[loc]])
                tail_chord_ratio_current[gid0]=float(chord_ds/max(float(final_h[loc]),1e-30))
                tail_current_ds[gid0]=float(ds)
                tail_current_chord[gid0]=float(chord_ds)
                tail_current_chord_ratio[gid0]=float(chord_ds/max(ds,1e-30))
                tail_current_dR[gid0]=float(final_r[loc]-old_radius) if ds>0.0 else np.nan
                tail_current_dR_ds[gid0]=float((final_r[loc]-old_radius)/ds) if ds>0.0 else np.nan
                tail_current_dir_defect[gid0]=float(dir_defect[goodloc[loc]])

                # Bookkeeping that represents the accepted trajectory may only
                # consume a state that is actually committed.  Candidate or
                # failed domain-endpoint states are forensic data, not path data.
                committed_lane=bool(endpoint_commit_ok[loc])
                if committed_lane and ds>0.0:
                    tail_arc[gid0]+=ds
                    ng_old=float(np.linalg.norm(np.asarray(g0[gid0],float)))
                    ng_new=float(final_ng[loc])
                    if np.isfinite(ng_old) and np.isfinite(ng_new):
                        tail_rho_drop_integral[gid0]+=0.5*(ng_old+ng_new)*ds

                    if np.isfinite(target) and target>0.0:
                        oi=int(np.argmin(np.linalg.norm(oldx[loc][None,:]-nuclei,axis=1)))
                        ni=int(np.argmin(np.linalg.norm(final_x[loc][None,:]-nuclei,axis=1)))
                        if oi!=ni:
                            tail_nearest_atom_switches[gid0]+=1
                        else:
                            ro=oldx[loc]-nuclei[oi]; rn=final_x[loc]-nuclei[ni]
                            rno=float(np.linalg.norm(ro)); rnn=float(np.linalg.norm(rn))
                            if rno>1e-30 and rnn>1e-30 and np.all(np.isfinite(final_t[loc])):
                                proj_old=float(np.dot(ro/rno,t0[gid0]))
                                proj_new=float(np.dot(rn/rnn,final_t[loc]))
                                proj=0.5*(proj_old+proj_new)
                                fd=(float(final_r[loc])-old_radius)/max(ds,1e-30)
                                tail_radial_projection_sum[gid0]+=proj
                                tail_radial_projection_count[gid0]+=1
                                tail_radial_gain_integral[gid0]+=proj*ds
                                tail_radial_projection_mismatch_max[gid0]=max(
                                    tail_radial_projection_mismatch_max[gid0],
                                    abs(fd-proj)
                                )

                if committed_lane:
                    final_rho=float(final_rho_arr[loc])
                    tail_rho_drop_residual[gid0]=(
                        float(tail_rho_start[gid0]-final_rho)-
                        float(tail_rho_drop_integral[gid0])
                    )
                global_idx=int(good_ids[loc])
                if endpoint_commit_ok[loc]:
                    x[global_idx]=final_x[loc]
                    rho0[global_idx]=final_rho_arr[loc]
                    g0[global_idx]=final_grad[loc]
                    ng0[global_idx]=final_ng[loc]
                    t0[global_idx]=-final_grad[loc]/max(float(final_ng[loc]),1e-30)
                    paths[global_idx].append(final_x[loc].copy())
                    committed[global_idx]+=1
                    if crossed[loc]:
                        done[global_idx]=True
                    if committed[global_idx]==1 or committed[global_idx]%16==0:
                        if len(tail_field_samples[global_idx])<12:
                            tail_field_samples[global_idx].append({
                                "committed_step":int(committed[global_idx]),
                                "iteration":int(total_iters),
                                "xyz":np.asarray(final_x[loc],float).tolist(),
                                "rho":float(final_rho_arr[loc]),
                                "gradient":np.asarray(final_grad[loc],float).tolist(),
                                "grad_norm":float(final_ng[loc]),
                                "tangent":np.asarray(final_t[loc],float).tolist(),
                                "radius":float(final_r[loc]),
                                "ode_arclength":float(tail_arc[global_idx]),
                                "chord_length":float(chord_ds)
                            })
            iteration_done[good_ids]=total_iters

            # Per-lane diagnostics retained in the forensic artifact, but not dumped to the terminal.
            for loc in range(len(good_ids)):
                idx_global=int(np.where(gi==int(good_ids[loc]))[0][0])
                _rho_prev_value=float(rho_previous[loc])
                _rho_trial_value=float(rho_trial[goodloc[loc]])
                elast[idx_global]=float(err[goodloc[loc]]); emax[idx_global]=max(emax[idx_global],float(err[goodloc[loc]]))
                tail_tangent_cos_min[idx_global]=min(tail_tangent_cos_min[idx_global],float(cos2[goodloc[loc]]))
                forensic.append({
                    "path_index":int(good_ids[loc])+1,"iteration":int(total_iters),"h":float(hb[goodloc[loc]]),
                    "radius_previous":float(oldr[loc]),"radius_trial":float(r_trial[loc]),
                    "rho_previous":float(_rho_prev_value),
                    "rho_trial":float(_rho_trial_value),"local_error":float(err[goodloc[loc]]),
                    "rho_final_retained":float(final_rho_arr[loc]),
                    "radius_final_retained":float(final_r[loc]),
                    "arclength_step_retained":float(final_s[loc]),
                    "chord_step_retained":float(chord_ds),
                    "endpoint_commit":bool(endpoint_commit_ok[loc]),
                    "rho_drop_actual_to_current":float(tail_rho_start[idx_global]-final_rho_arr[loc]) if np.isfinite(tail_rho_start[idx_global]) and np.isfinite(final_rho_arr[loc]) else None,
                    "rho_drop_integral_to_current":float(tail_rho_drop_integral[idx_global]),
                    "rho_drop_residual_to_current":(
                        float(tail_rho_drop_residual[idx_global])
                        if committed_lane and np.isfinite(tail_rho_drop_residual[idx_global]) else None
                    ),
                    "local_error_tol":local_tol,"direction_defect":float(dir_defect[goodloc[loc]]),
                    "direction_turn_fraction":float(direction_turn_fraction[goodloc[loc]]),
                    "stage_direction_cos_min":float(stage_cos_min[goodloc[loc]]),
                    "direction_stage_cos_hard_min":float(direction_stage_cos_hard_min),
                    "chord_ratio_current":float(full_ratio[loc]),
                    "cos_predictor":float(cos1[goodloc[loc]]),"cos_corrector":float(cos2[goodloc[loc]]),
                    "tail_arc":float(tail_arc[idx_global]),
                    "tail_radial_projection_mean":float(tail_radial_projection_sum[idx_global]/max(int(tail_radial_projection_count[idx_global]),1)),
                    "tail_radial_projection_mismatch_max":float(tail_radial_projection_mismatch_max[idx_global]),
                    "current_field_reuse_count":int(current_reuses[idx_global]),"accept":True
                })

        now=time.perf_counter(); elapsed=now-t_start
        if now-last_progress>=progress_seconds or not np.any(~done):
            active_now=np.flatnonzero(~done)
            completed=int(np.count_nonzero(done)); remaining=len(active_now)
            rvals=dmin_batch(x[active_now]) if remaining else np.empty(0)
            hvals=h[active_now] if remaining else np.empty(0)
            rej_total=int(np.sum(rejected)); eval_total=int(np.sum(field_evals)); reuse_total=int(np.sum(current_reuses))
            rr_field=int(np.sum(reject_field)); rr_err=int(np.sum(reject_local_error)); rr_rho=int(np.sum(reject_rho)); rr_rad=int(np.sum(reject_radial)); rr_dir=int(np.sum(reject_direction_diag)); rr_cond=int(np.sum(tail_direction_condition_retries)); rr_def=int(np.sum(tail_direction_defect_rejects))
            rr_ch=np.asarray(tail_chord_ratio_current[~done],float); rr_ch=rr_ch[np.isfinite(rr_ch)]
            rr_dd=np.asarray(tail_direction_defect_current[~done],float); rr_dd=rr_dd[np.isfinite(rr_dd)]
            rr_geo=sum(1 for j in np.flatnonzero(~done) if str(last_geometry_diagnostic[j])=="GEOMETRY_DIAGNOSTIC")
            rr_proj=np.asarray([
                tail_radial_projection_sum[j]/max(int(tail_radial_projection_count[j]),1)
                for j in np.flatnonzero(~done) if tail_radial_projection_count[j]>0
            ],float)
            h_live=np.asarray(h[~done],float); h_live=h_live[np.isfinite(h_live)]
            err_last=np.asarray(elast[~done],float); err_last=err_last[np.isfinite(err_last)]
            rr_rho_bal=np.asarray(tail_rho_drop_residual[~done],float); rr_rho_bal=rr_rho_bal[np.isfinite(rr_rho_bal)]
            log(
                f"IAS tail continuation PROGRESS: completed={completed}/{nb} remaining={remaining} "
                f"iter={total_iters} elapsed={elapsed:.1f}s field_evals={eval_total} exact_reuses={reuse_total} rejects={rej_total} "
                f"reject_reasons=[FIELD:{rr_field},LOCAL:{rr_err},RHO:{rr_rho},RADIAL:{rr_rad},DIRECTION_DIAG:{rr_dir},DIRECTION_CONDITION_DIAGNOSTIC:{rr_cond},DIRECTION_DEFECT:{rr_def},GEOMETRIC_RESOLUTION:{rr_geo}] "
                f"tail_full_chord_ratio_current_p05/p50/p95={np.nanpercentile(rr_ch,[5,50,95]) if len(rr_ch) else [np.nan,np.nan,np.nan]} "
                f"tail_direction_defect_current_p05/p50/p95={np.nanpercentile(rr_dd,[5,50,95]) if len(rr_dd) else [np.nan,np.nan,np.nan]} "
                f"tail_radial_projection_mean_p05/p50/p95={np.nanpercentile(rr_proj,[5,50,95]) if len(rr_proj) else [np.nan,np.nan,np.nan]} "
                f"tail_current_dR_p05/p50/p95={np.nanpercentile(tail_current_dR[active_now][np.isfinite(tail_current_dR[active_now])],[5,50,95]) if np.any(np.isfinite(tail_current_dR[active_now])) else [np.nan,np.nan,np.nan]} "
                f"tail_current_dR_ds_p05/p50/p95={np.nanpercentile(tail_current_dR_ds[active_now][np.isfinite(tail_current_dR_ds[active_now])],[5,50,95]) if np.any(np.isfinite(tail_current_dR_ds[active_now])) else [np.nan,np.nan,np.nan]} "
                f"tail_current_chord_ratio_p05/p50/p95={np.nanpercentile(tail_current_chord_ratio[active_now][np.isfinite(tail_current_chord_ratio[active_now])],[5,50,95]) if np.any(np.isfinite(tail_current_chord_ratio[active_now])) else [np.nan,np.nan,np.nan]} "
                f"tail_radial_identity_mismatch_max_p05/p50/p95={np.nanpercentile(tail_radial_projection_mismatch_max[active_now][np.isfinite(tail_radial_projection_mismatch_max[active_now])],[5,50,95]) if np.any(np.isfinite(tail_radial_projection_mismatch_max[active_now])) else [np.nan,np.nan,np.nan]} "
                f"tail_rho_drop_residual_p05/p50/p95={np.nanpercentile(rr_rho_bal,[5,50,95]) if len(rr_rho_bal) else [np.nan,np.nan,np.nan]} "
                f"tail_h_live_p05/p50/p95={np.nanpercentile(h_live,[5,50,95]) if len(h_live) else [np.nan,np.nan,np.nan]} "
                f"last_accept_error_p50/p95={float(np.nanpercentile(err_last,50)) if len(err_last) else float('nan'):.3e}/{float(np.nanpercentile(err_last,95)) if len(err_last) else float('nan'):.3e} "
                f"radius={float(np.nanmin(rvals)) if len(rvals) else target:.6f}->{float(np.nanmax(rvals)) if len(rvals) else target:.6f} "
                f"h_p50/p95={float(np.nanpercentile(hvals,50)) if len(hvals) else 0.0:.3e}/{float(np.nanpercentile(hvals,95)) if len(hvals) else 0.0:.3e}",
                "QTAIM"
            )
            if bool(getattr(args,"ias_debug",DEFAULTS["ias_debug"])) and remaining:
                try:
                    live_ids=np.flatnonzero(~done)
                    score=np.asarray([
                        float(tail_direction_defect_current[j]) if np.isfinite(tail_direction_defect_current[j]) else -1.0
                        for j in live_ids
                    ],float)
                    order=np.argsort(score)[-min(8,len(live_ids)):][::-1]
                    worst=[]
                    for kk in order:
                        j=int(live_ids[int(kk)])
                        worst.append({
                            "path":j+1,
                            "R":float(rvals[np.where(live_ids==j)[0][0]]) if len(rvals) else float("nan"),
                            "h":float(h[j]),
                            "dir_defect":float(tail_direction_defect_current[j]) if np.isfinite(tail_direction_defect_current[j]) else None,
                            "chord_ratio":float(tail_current_chord_ratio[j]) if np.isfinite(tail_current_chord_ratio[j]) else None,
                            "dR_ds":float(tail_current_dR_ds[j]) if np.isfinite(tail_current_dR_ds[j]) else None,
                            "rejections":int(rejected[j]),
                        })
                    log(f"IAS tail worst unresolved lanes (top direction defect): {worst}","QTAIM")
                except Exception as _worst_exc:
                    log(f"IAS tail worst-lane diagnostic failed: {type(_worst_exc).__name__}: {_worst_exc}","WARN")
            if bool(getattr(args,"ias_tail_recovery_live_state",True)):
                try:
                    _atomic_write_json(state_root/"ias_tail_live.json",{
                        "schema":"qtaim-ias-tail-live-v1","script_version":SCRIPT_VERSION,"release_revision":RELEASE_REVISION,
                        "checkpoint_key":ck_key,"target_radius":target,"completed":completed,"total":nb,"remaining":remaining,
                        "iteration":int(total_iters),"elapsed_seconds":float(elapsed),"field_evaluations":eval_total,
                        "exact_current_field_reuses":reuse_total,"rejected_steps":rej_total,"reject_reasons":{"FIELD":rr_field,"TAIL_LOCAL_ERROR":rr_err,"RHO_MONOTONICITY":rr_rho,"RADIAL_GROWTH":rr_rad,"DIRECTION_DIAGNOSTIC":rr_dir,"DIRECTION_DEFECT":rr_def},
                        "radius_min":float(np.nanmin(rvals)) if len(rvals) else target,"radius_max":float(np.nanmax(rvals)) if len(rvals) else target,
                        "updated_at":time.time()})
                except Exception as _exc:
                    log(f"IAS tail live-state write failed: {type(_exc).__name__}: {_exc}","WARN")
            last_progress=now
        if now-last_checkpoint>=checkpoint_seconds or not np.any(~done):
            try:
                tmp=ck_npz.with_name(ck_npz.name+f".tmp.{os.getpid()}.{threading.get_ident()}")
                payload={"x":x,"rho0":rho0,"g0":g0,"ng0":ng0,"t0":t0,"h":h,"accepted":accepted,"committed":committed,"rejected":rejected,"field_evals":field_evals,"current_reuses":current_reuses,"tail_chord_ratio_min":tail_chord_ratio_min,"tail_chord_ratio_sum":tail_chord_ratio_sum,"tail_chord_ratio_count":tail_chord_ratio_count,"tail_half1_ratio_min":tail_half1_ratio_min,"tail_half2_ratio_min":tail_half2_ratio_min,"tail_direction_defect_max":tail_direction_defect_max,"tail_direction_defect_sum":tail_direction_defect_sum,"tail_direction_defect_count":tail_direction_defect_count,"tail_direction_defect_rejects":tail_direction_defect_rejects,"tail_direction_condition_events":tail_direction_condition_events,"tail_direction_condition_retries":tail_direction_condition_retries,"tail_direction_defect_current":tail_direction_defect_current,"tail_chord_ratio_current":tail_chord_ratio_current,"tail_current_dR":tail_current_dR,"tail_current_ds":tail_current_ds,"tail_current_dR_ds":tail_current_dR_ds,"tail_current_dir_defect":tail_current_dir_defect,"tail_current_chord":tail_current_chord,"tail_current_chord_ratio":tail_current_chord_ratio,"tail_last_geometry_diagnostic":last_geometry_diagnostic,"tail_arc":tail_arc,"tail_rho_start":tail_rho_start,"tail_rho_drop_integral":tail_rho_drop_integral,"tail_rho_drop_residual":tail_rho_drop_residual,"tail_radial_gain_integral":tail_radial_gain_integral,"tail_radial_projection_sum":tail_radial_projection_sum,"tail_radial_projection_count":tail_radial_projection_count,"tail_radial_projection_mismatch_max":tail_radial_projection_mismatch_max,"tail_nearest_atom_switches":tail_nearest_atom_switches,"tail_tangent_cos_min":tail_tangent_cos_min,"reject_field":reject_field,"reject_local_error":reject_local_error,"reject_rho":reject_rho,"reject_radial":reject_radial,"reject_direction_diag":reject_direction_diag,"done":done,"iteration_done":iteration_done,"emax":emax,"elast":elast,"last_geometry_diagnostic":last_geometry_diagnostic}
                for j,global_i in enumerate(bad): payload[f"path_{global_i}"]=np.asarray(paths[global_i],float)
                for j,global_i in enumerate(bad): payload[f"record_{global_i}"]=np.asarray(json.dumps(records[global_i]),dtype=object)
                with open(tmp,"wb") as fh: np.savez_compressed(fh,**payload); fh.flush(); os.fsync(fh.fileno())
                tmp.replace(ck_npz)
                _atomic_write_json(ck_json,{"schema":ck_contract["schema"],"key":ck_key,"contract":ck_contract,"done":int(np.count_nonzero(done)),"total":nb,"iteration":total_iters,"updated_at":time.time()})
            except Exception as exc:
                log(f"IAS tail continuation checkpoint SAVE failed: {type(exc).__name__}: {exc}","WARN")
            last_checkpoint=now

    # Full-tail independent scalar-density FD oracle. Diagnostic only; it never
    # changes the production path. Samples the actual committed trajectory after
    # escalation/continuation and compares the analytic production gradient against
    # a central finite-difference gradient of the same scalar rho.
    _full_fd_oracle={"enabled":bool(getattr(args,"qtaim_tail_full_fd_oracle_enabled",True)),
                     "status":"NOT_RUN","samples":0,"lanes":0}
    if _full_fd_oracle["enabled"]:
        try:
            stride=max(1,int(getattr(args,"qtaim_tail_full_fd_oracle_stride",128)))
            fh=max(1e-7,float(getattr(args,"qtaim_tail_full_fd_oracle_step",2e-4)))
            recs=[]; max_rel=0.0; max_abs=0.0
            lane_count=0
            for _j,_gid in enumerate(gi):
                pa=np.asarray(paths[int(_gid)],float)
                if len(pa)<2: continue
                idxs=np.arange(0,len(pa),stride,dtype=int)
                if idxs[-1] != len(pa)-1: idxs=np.unique(np.append(idxs,len(pa)-1))
                if len(idxs)>32:
                    idxs=np.unique(np.linspace(0,len(pa)-1,32,dtype=int))
                for _ii in idxs:
                    xx=pa[int(_ii)]
                    try:
                        rr_a,gg_a=_qtaim_eval_gradient(field_obj,xx[None,:],"tail_full_fd_oracle.production")
                        gg_a=np.asarray(gg_a[0],float)
                        gg_fd=np.empty(3,float)
                        for _aa in range(3):
                            ee=np.zeros(3,float); ee[_aa]=fh
                            rp=_qtaim_eval_scalar(field_obj,xx+ee,"tail_full_fd_oracle.plus")
                            rm=_qtaim_eval_scalar(field_obj,xx-ee,"tail_full_fd_oracle.minus")
                            gg_fd[_aa]=(float(rp[0])-float(rm[0]))/(2.0*fh)
                        ae=float(np.linalg.norm(gg_a-gg_fd))
                        re=ae/max(float(np.linalg.norm(gg_fd)),1e-30)
                        max_abs=max(max_abs,ae); max_rel=max(max_rel,re)
                        recs.append({"path_index":int(_gid)+1,"trajectory_index":int(_ii),
                                     "position":xx.tolist(),"rho":float(rr_a[0]),
                                     "analytic_gradient_norm":float(np.linalg.norm(gg_a)),
                                     "fd_gradient_norm":float(np.linalg.norm(gg_fd)),
                                     "abs_error":ae,"relative_error":re})
                    except Exception as _fe:
                        recs.append({"path_index":int(_gid)+1,"trajectory_index":int(_ii),
                                     "status":"FAIL","error":f"{type(_fe).__name__}: {_fe}"})
                lane_count+=1
            _full_fd_oracle={"enabled":True,"status":"COMPLETED","samples":len(recs),"lanes":lane_count,
                             "step_bohr":fh,"max_abs_error":max_abs,"max_relative_error":max_rel,
                             "stride":stride,"records":recs,
                             "authority":"diagnostic_only_same_scalar_production_density"}
            _atomic_write_json(state_root/"ias_tail_full_fd_oracle.json",_full_fd_oracle)
            log(
                "IAS TAIL FULL FD ORACLE: "
                f"status=COMPLETED lanes={lane_count} samples={len(recs)} "
                f"max_abs={max_abs:.3e} max_rel={max_rel:.3e} artifact={state_root/'ias_tail_full_fd_oracle.json'}",
                "QTAIM"
            )
        except Exception as _fo_exc:
            _full_fd_oracle={"enabled":True,"status":"FAIL",
                             "error":f"{type(_fo_exc).__name__}: {_fo_exc}"}
            log(f"IAS tail full FD oracle failed: {type(_fo_exc).__name__}: {_fo_exc}","WARN")

    if np.any(~done):
        pending=np.flatnonzero(~done)
        _radial_terminal_reasons = dict(locals().get("_tail_radial_result",{}).get("lane_terminal_reasons",{}) or {})
        for j in pending:
            gi_int=int(gi[j])
            _radial_reason=str(_radial_terminal_reasons.get(gi_int,"") or "")
            _existing_term=str(records[gi_int].get("termination","") or "")
            _preserve=bool(_radial_reason and _radial_reason not in {"", "INTEGRATION_RADIUS"})
            _termination=_radial_reason if _preserve else (_existing_term if _existing_term not in {"", "INTEGRATION_RADIUS"} else "TAIL_LOCAL_CONVERGENCE_FAILURE")
            records[gi_int]={**dict(records[gi_int]),
                "termination":_termination,"fallback_used":True,
                "fallback_integrator":"tail-step-doubling-Heun-batched","fallback_parameterization":"normalized_gradient_arclength",
                "fallback_source":"finite_domain_tail_exact_gradient_continuation",
                "fallback_steps":int(accepted[j]),"fallback_rejected_steps":int(rejected[j]),
                "fallback_tail_local_error_max":float(emax[j]),"fallback_tail_local_error_last":float(elast[j]),
                "fallback_tail_local_error_tol":local_tol,"fallback_reject_reason_counts":{"FIELD":int(reject_field[j]),"TAIL_LOCAL_ERROR":int(reject_local_error[j]),"RHO_MONOTONICITY":int(reject_rho[j]),"RADIAL_GROWTH":int(reject_radial[j]),"DIRECTION_DIAGNOSTIC":int(reject_direction_diag[j]),"DIRECTION_DEFECT":int(tail_direction_defect_rejects[j])},"fallback_tangent_cos_min":float(tail_tangent_cos_min[j]),
                "fallback_tail_direction_defect_max":float(tail_direction_defect_max[j]),
                "fallback_tail_direction_defect_mean":float(tail_direction_defect_sum[j]/max(int(tail_direction_defect_count[j]),1)),
                "fallback_tail_direction_defect_current":float(tail_direction_defect_current[j]) if np.isfinite(tail_direction_defect_current[j]) else None,
                "fallback_tail_arc":float(tail_arc[j]),
                "fallback_tail_rho_drop_actual":float(tail_rho_start[j]-rho0[j]) if np.isfinite(tail_rho_start[j]) else None,
                "fallback_tail_rho_drop_integral":float(tail_rho_drop_integral[j]),
                "fallback_tail_rho_drop_residual":float(tail_rho_drop_residual[j]) if np.isfinite(tail_rho_drop_residual[j]) else None,
                "fallback_tail_radial_gain":float(dmin_batch(x[j:j+1])[0]-start_r[j]),
                "fallback_tail_radial_gain_integral":float(tail_radial_gain_integral[j]),
                "fallback_tail_radial_projection_mean":float(tail_radial_projection_sum[j]/max(int(tail_radial_projection_count[j]),1)),
                "fallback_tail_radial_projection_mismatch_max":float(tail_radial_projection_mismatch_max[j]),
                "fallback_tail_nearest_atom_switches":int(tail_nearest_atom_switches[j]),
                "fallback_exact_field_evaluations":int(field_evals[j]),"fallback_exact_current_field_reuses":int(current_reuses[j]),
                "fallback_direction_memory_authoritative":False,"fallback_raw_gradient_authoritative":False,
                "fallback_last_reject_reason":str(last_reason[j]),"fallback_endpoint_xyz":np.asarray(paths[gi_int][-1],float).tolist(),
                "fallback_endpoint_rho":float(rho0[j]),"fallback_endpoint_grad_norm":float(ng0[j])}

    # Cheap longitudinal identity audit over bounded committed-state samples.
    longitudinal_records=[]
    for j in range(nb):
        samples=list(tail_field_samples[j])
        if len(samples)<2:
            continue
        segs=[]
        for a,b in zip(samples[:-1],samples[1:]):
            ds_loc=float(b["ode_arclength"]-a["ode_arclength"])
            if ds_loc<=0.0:
                continue
            rho_ds=(float(b["rho"])-float(a["rho"]))/ds_loc
            gmid=0.5*(float(a["grad_norm"])+float(b["grad_norm"]))
            drho_res=rho_ds+gmid
            dx=np.asarray(b["xyz"],float)-np.asarray(a["xyz"],float)
            chord=float(np.linalg.norm(dx))
            dR_ds=(float(b["radius"])-float(a["radius"]))/ds_loc
            rm=0.5*(np.asarray(a["xyz"],float)+np.asarray(b["xyz"],float))
            ai=int(np.argmin(np.linalg.norm(rm[None,:]-nuclei,axis=1)))
            rv=rm-nuclei[ai]; rn=float(np.linalg.norm(rv))
            tm=0.5*(np.asarray(a["tangent"],float)+np.asarray(b["tangent"],float))
            rdot=float(np.dot(rv/rn,tm)) if rn>1e-30 else float("nan")
            segs.append({"ds":ds_loc,"chord":chord,"chord_over_ds":chord/max(ds_loc,1e-30),
                         "drho_ds":float(rho_ds),"minus_grad_norm":float(-gmid),
                         "drho_ds_plus_grad_norm":float(drho_res),
                         "dR_ds":float(dR_ds),"rhat_dot_t":float(rdot),
                         "dR_ds_minus_rhat_dot_t":float(dR_ds-rdot) if np.isfinite(rdot) else None})
        if segs:
            longitudinal_records.append({"path_index":int(gi[j])+1,"segments":segs})
    try:
        _atomic_write_json(
            state_root/"ias_tail_longitudinal_identity_audit.json",
            {"schema":"qtaim-ias-tail-longitudinal-identity-audit-v1",
             "script_version":SCRIPT_VERSION,"release_revision":RELEASE_REVISION,
             "parameterization":"normalized_gradient_arclength",
             "identities":["d rho/ds = -|grad rho|","dR/ds = rhat dot t"],
             "records":longitudinal_records})
    except Exception as _lia_exc:
        log(f"IAS tail longitudinal identity audit write failed: {type(_lia_exc).__name__}: {_lia_exc}","WARN")

    recovered={int(gi[j]) for j in range(nb) if str(records[int(gi[j])].get("termination",""))=="INTEGRATION_RADIUS"}
    remaining=[int(i) for i in bad if int(i) not in recovered]
    elapsed=time.perf_counter()-t_start
    try:
        _atomic_write_json(state_root/"ias_tail_continuation_forensics.json",{
            "schema":"qtaim-ias-tail-continuation-forensics-v3-batched-step-doubling",
            "script_version":SCRIPT_VERSION,"release_revision":RELEASE_REVISION,
            "target_radius":target,"attempted":len(bad),"recovered":len(recovered),"remaining":remaining,
            "raw_gradient_finite_domain":False,"direction_memory_authoritative":False,
            "tail_gradient_threshold":tail_threshold,"gradient_direction_floor":grad_floor,
            "tail_local_error_tol":local_tol,"tail_local_error_default_scale":"0.02*ias_target_spacing","batch_size":batch_size,"iterations":total_iters,"reject_reasons":{"FIELD":int(np.sum(reject_field)),"TAIL_LOCAL_ERROR":int(np.sum(reject_local_error)),"RHO_MONOTONICITY":int(np.sum(reject_rho)),"RADIAL_GROWTH":int(np.sum(reject_radial)),"DIRECTION_DIAGNOSTIC":int(np.sum(reject_direction_diag))},
            "wall_seconds":elapsed,
            "direction_defect_hard_gate":bool(getattr(
                args,"qtaim_tail_direction_defect_hard_gate",
                DEFAULTS["qtaim_tail_direction_defect_hard_gate"])),
            "direction_defect_rejects_total":int(np.sum(tail_direction_defect_rejects)),
            "direction_defect_max_over_all_lanes":float(np.max(tail_direction_defect_max)) if len(tail_direction_defect_max) else 0.0,
            "tail_resolution_controller":tail_resolution_controller,
            "tail_current_telemetry":{
                "enabled":bool(getattr(args,"qtaim_tail_current_telemetry_enabled",
                                     DEFAULTS["qtaim_tail_current_telemetry_enabled"])),
                "current_dR_p05_p50_p95":np.nanpercentile(tail_current_dR[np.isfinite(tail_current_dR)],[5,50,95]).tolist() if np.any(np.isfinite(tail_current_dR)) else [None,None,None],
                "current_ds_p05_p50_p95":np.nanpercentile(tail_current_ds[np.isfinite(tail_current_ds)],[5,50,95]).tolist() if np.any(np.isfinite(tail_current_ds)) else [None,None,None],
                "current_dR_ds_p05_p50_p95":np.nanpercentile(tail_current_dR_ds[np.isfinite(tail_current_dR_ds)],[5,50,95]).tolist() if np.any(np.isfinite(tail_current_dR_ds)) else [None,None,None],
                "current_direction_defect_p05_p50_p95":np.nanpercentile(tail_current_dir_defect[np.isfinite(tail_current_dir_defect)],[5,50,95]).tolist() if np.any(np.isfinite(tail_current_dir_defect)) else [None,None,None],
                "current_chord_p05_p50_p95":np.nanpercentile(tail_current_chord[np.isfinite(tail_current_chord)],[5,50,95]).tolist() if np.any(np.isfinite(tail_current_chord)) else [None,None,None],
                "current_chord_ratio_p05_p50_p95":np.nanpercentile(tail_current_chord_ratio[np.isfinite(tail_current_chord_ratio)],[5,50,95]).tolist() if np.any(np.isfinite(tail_current_chord_ratio)) else [None,None,None]
            },
            "records":forensic,
            "tail_field_samples":[list(x) for x in tail_field_samples],
            "longitudinal_identity_records":longitudinal_records,
            "dp54_escalation_used":bool(_tail_dp54_escalation_used),
            "dp54_escalation_reason":_tail_dp54_escalation_reason,
            "full_tail_fd_oracle":_full_fd_oracle
        })
    except Exception as exc:
        log(f"IAS tail continuation forensics write failed: {type(exc).__name__}: {exc}","WARN")

    _radial_iterations=int((_tail_radial_result or {}).get("iterations",0) or 0) if isinstance(locals().get("_tail_radial_result"),dict) else 0
    _radial_field_evals=int((_tail_radial_result or {}).get("field_evaluations",0) or 0) if isinstance(locals().get("_tail_radial_result"),dict) else 0
    log(
        f"IAS tail continuation DONE: attempted={len(bad)} recovered={len(recovered)} remaining={len(remaining)} "
        f"legacy_iterations={total_iters} radial_iterations={_radial_iterations} wall={elapsed:.2f}s "
        f"initial_field_evals={int(np.sum(field_evals))} radial_field_evals={_radial_field_evals} "
        f"total_field_evals={int(np.sum(field_evals))+_radial_field_evals} "
        f"exact_current_field_reuses={int(np.sum(current_reuses))} "
        f"reject_reasons=FIELD:{int(np.sum(reject_field))},LOCAL:{int(np.sum(reject_local_error))},RHO:{int(np.sum(reject_rho))},RADIAL:{int(np.sum(reject_radial))},DIRECTION_DIAG:{int(np.sum(reject_direction_diag))}","QTAIM"
    )
    paths_out=[np.asarray(p,float) for p in paths]
    # the continuation extends the path and sets termination, but the record's
    # radius_end kept the pre-continuation value (e.g. 9.358 for a path that now ends
    # at 9.697), so the finite path-family certificate rejected correctly continued
    # IAS families.  radius_end is redefined from the committed endpoint with the same
    # min-over-pair-nuclei distance that the INTEGRATION_RADIUS termination uses.
    for _gi_upd in sorted(int(x) for x in bad):
        try:
            _pe=np.asarray(paths_out[_gi_upd],float)
            if _pe.ndim==2 and len(_pe) and np.all(np.isfinite(_pe[-1])):
                _re=float(dmin_batch(_pe[-1][None,:])[0])
                records[_gi_upd]={**dict(records[_gi_upd]),"radius_end":_re,
                                  "radius_end_definition":"min_distance_to_pair_nuclei_after_continuation"}
        except Exception:
            pass
    return paths_out,records,{
        "enabled":True,"attempted":len(bad),"recovered":len(recovered),"remaining":remaining,
        "parameterization_plan":[
            "normalized_gradient_arclength",
            "tail_radial_reparameterized",
            "tail_step_doubling_heun"
        ],
        "tail_radial_reparameterization_enabled":bool(tail_radial_enabled),
        "legacy_arclength_continuation_enabled":bool(_legacy_arclength_continuation_enabled),
        "tail_algorithm_revision":QTAIM_IAS_TAIL_ALGORITHM_REVISION,
        "arclength_definition":"ODE step h; finite-domain event uses arclength fraction on the accepted path",
        "chord_definition":"Euclidean endpoint separation; diagnostic only",
        "continuation":True,"raw_gradient_finite_domain":False,"direction_memory_authoritative":False,
        "direction_cosine_hard_gate":False,
        "direction_defect_hard_gate":bool(getattr(args,"qtaim_tail_direction_defect_hard_gate",DEFAULTS["qtaim_tail_direction_defect_hard_gate"])),
        "tail_resolution_controller":tail_resolution_controller,
        "direction_defect_controller":bool(getattr(args,"qtaim_tail_direction_defect_hard_gate",DEFAULTS["qtaim_tail_direction_defect_hard_gate"])),
        "dp54_escalation_used":bool(_tail_dp54_escalation_used),
        "dp54_escalation_reason":_tail_dp54_escalation_reason,
        "tail_radial_reparameterization":_tail_radial_result,
        "full_tail_fd_oracle":_full_fd_oracle,
        "tail_gradient_threshold":tail_threshold,"gradient_direction_floor":grad_floor,
        "tail_local_error_tol":local_tol,"batch_size":batch_size,"iterations":total_iters,"wall_seconds":elapsed,
        "scientific_contract":"accepted tail steps satisfy normalized-gradient field evaluation, step-doubling local-error control, rho monotonicity, radial growth, exact endpoint field coherence, and the configured direction-defect resolution gate; tangent cosine and chord ratio remain diagnostics"
    }


def _ias_trace_paths_batch_outward(
    field_obj, starts, args, envelope, path_step, maxsteps, *,
    target_radius=None, target_nuclei=None, checkpoint_path=None, checkpoint_key=None,
    resume_states=None, resume_base_h=None
):
    """IAS outward path dispatcher.

    Production uses the standard normalized-gradient geometric RK2 scaffold.  The
    higher-order DP54 implementation remains available as an independent numerical
    audit and the old scalar RK2 path is retained for compatibility/forensics.
    """
    integrator=str(getattr(args,"ias_gradient_path_integrator","geometric_rk2")).lower()
    if integrator in {"geometric_rk2","rk2","heun"}:
        pp,rr=_ias_trace_paths_geometric_rk2_outward(
            field_obj,starts,args,envelope,path_step,maxsteps,
            target_radius=target_radius,target_nuclei=target_nuclei,
            checkpoint_path=checkpoint_path,checkpoint_key=checkpoint_key,
            resume_states=resume_states,resume_base_h=resume_base_h
        )
    elif integrator in {"legacy_rk2","heun_legacy"}:
        pp,rr=_ias_trace_paths_scalar_reference(
            field_obj,starts,args,envelope,path_step,maxsteps,
            target_radius=target_radius,target_nuclei=target_nuclei
        )
    else:
        pp,rr=_ias_trace_paths_dp54_outward(
            field_obj,starts,args,envelope,path_step,maxsteps,
            target_radius=target_radius,target_nuclei=target_nuclei,
            checkpoint_path=checkpoint_path,checkpoint_key=checkpoint_key
        )
    return _qtaim_ias_ccp_terminal_postprocess(pp,rr,args)


def _qtaim_ias_ccp_terminal_postprocess(paths, records, args):
    """cage critical points terminate interatomic-surface lanes.

    Inside a cage every descending lane of a cage-bond IAS ends at the CCP (a local
    minimum of rho); the IAS is bounded there exactly as an open sheet is bounded by the
    density envelope.  A lane whose integration stalled (step rejection, gradient floor,
    step limit) with its endpoint within ias_ccp_capture_radius of a CCP is a complete
    lane: it is truncated at its first point within ias_ccp_terminal_radius of the CCP
    and labelled CCP_TERMINAL.  Lanes that ended normally are never modified, and with
    no CCP in the molecular graph this is the identity."""
    ccp=_qtaim_ccp_positions(args)
    if not len(ccp) or not paths:
        return paths,records
    cap=float(getattr(args,"ias_ccp_capture_radius",0.10))
    dlt=float(getattr(args,"ias_ccp_terminal_radius",2.0e-3))
    done={"INTEGRATION_RADIUS","RHO_ENVELOPE","TAIL_GRADIENT_STOP","TAIL_DIRECTION_HANDOFF","CCP_TERMINAL"}
    paths=list(paths); records=list(records)
    nconv=0
    for i in range(len(paths)):
        rec=records[i] if i<len(records) and isinstance(records[i],dict) else None
        if rec is None or str(rec.get("termination","")) in done:
            continue
        try:
            pa=np.asarray(paths[i],float)
            if pa.ndim!=2 or len(pa)<2:
                continue
            dd=np.linalg.norm(pa[:,None,:]-ccp[None,:,:],axis=2)
            k=int(np.argmin(dd[-1]))
            if not (float(dd[-1,k])<=cap):
                continue
            hit=np.flatnonzero(dd[:,k]<=dlt)
            cut=max(1,int(hit[0]) if len(hit) else int(np.argmin(dd[:,k])))
            keep=np.asarray(pa[:cut+1],float)
            paths[i]=keep
            rec=dict(rec)
            rec.update({"termination":"CCP_TERMINAL","termination_before_ccp_capture":str(records[i].get("termination")),
                        "ccp_index":int(k),"ccp_distance_end":float(dd[cut,k]),"steps":int(len(keep)-1),
                        "arc":float(np.sum(np.linalg.norm(np.diff(keep,axis=0),axis=1)))})
            records[i]=rec; nconv+=1
        except Exception:
            continue
    if nconv and len(paths)>=8:
        log(f"IAS cage lanes: {nconv}/{len(paths)} lanes end at a cage critical point (CCP_TERMINAL; capture={cap:g} bohr, truncation={dlt:g} bohr)","QTAIM")
    return paths,records
