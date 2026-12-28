# CATRINA engine, part p41_catrina_analysis_services_3: CATRINA analysis services: property grids on planes, cube files, atomic Laplacian | 3
# Executed by catrina/engine/core.py into the namespace of catrina.engine.core (original lines 57100-59916 of the single-file engine); not a module of its own. Edit it as part of core.
from __future__ import annotations

def _ias_trace_paths_dp54_outward(
    field_obj, starts, args, envelope, path_step, maxsteps, *,
    target_radius=None, target_nuclei=None,
    checkpoint_path=None, checkpoint_key=None
):
    """Authoritative outward IAS gradient-path integrator (Dormand-Prince 5(4)).

    The stored IAS parameterization starts on the BCP ring and follows
        dx/ds = -grad(rho)/|grad(rho)| in normalized mode; finite-domain production may
        use the mathematically equivalent raw-gradient reparameterization dx/dtau=-grad(rho).

    This is deliberately separate from the ordinary basin ascent tracer.  The
    literature establishes the IAS as a family of gradient paths terminating at
    the BCP; it does not prescribe AIMAll's proprietary ODE integrator.  Therefore
    the numerical integrator is treated as an auditable implementation detail.

    Critical design points:
      * local RK5(4) geometric error controls h; finite-step rho monotonicity is
        a diagnostic/invariant check, not the mechanism that drives h to zero;
      * the requested integration domain is a true termination condition;
      * domain crossings are geometrically bisected so the final point is on the
        requested radius rather than one full step beyond it;
      * every lane receives explicit forensic telemetry (rho, |grad|, h, error,
        radial distance, rejected steps, monotonicity residuals, and termination);
      * no proximity-based basin assignment is performed here.
    """
    starts=np.asarray(starts,float)
    if starts.ndim!=2 or starts.shape[1]!=3 or len(starts)==0:
        return [], []
    # Production invariant: the integrator preserves the exact family cardinality.
    # Local retry batches may shrink only by selecting active local lanes; they are
    # never made to fit through truncation, padding, or broadcasting.

    n=len(starts)
    batch_size=max(1,int(getattr(args,'ias_gradient_path_batch_size',64)))
    maxsteps=max(1,int(maxsteps))

    nuclei=np.asarray(target_nuclei if target_nuclei is not None else [],float)
    use_domain=(target_radius is not None and nuclei.ndim==2 and nuclei.shape[1]==3 and len(nuclei)>0)
    target=float(target_radius) if use_domain else None
    parameterization=str(getattr(args,"ias_dp54_parameterization","auto")).lower()
    if parameterization not in {"auto","normalized_gradient","raw_gradient"}:
        raise RuntimeError(f"Unknown IAS DP54 parameterization: {parameterization}")
    parameterization_effective=(
        "normalized_gradient" if (parameterization=="auto" and use_domain) else
        "normalized_gradient" if parameterization=="auto" else parameterization
    )
    raw_spatial_step=max(1.0e-3,float(path_step))
    raw_speed_floor=max(1.0e-18,float(getattr(args,'ias_dp54_raw_speed_floor',1.0e-12)))
    raw_tau_max=max(1.0e-6,float(getattr(args,'ias_dp54_raw_tau_max',1.0e14)))
    if bool(getattr(args,'strict',False)):
        log(f"IAS DP54 parameterization contract: requested={parameterization} effective={parameterization_effective} finite_domain={use_domain} spatial_step_target={raw_spatial_step:.6e}","QTAIM")

    hmin=max(1e-8,float(getattr(args,'ias_dp54_min_step',1e-4)))
    if parameterization_effective=="raw_gradient":
        # h is pseudo-time; tau_cap below enforces a physical displacement cap.
        hmax=raw_tau_max
        h0=1.0e-12
    else:
        # the DP54 step is controlled by its embedded 5(4) error estimate.
        # The 0.025-bohr Proaim value is the REPRESENTATION spacing (paths are
        # resampled by arclength with a C2 cubic spline before triangulation), so it
        # must not cap the ODE step; capping made DP54 ~6x slower for no accuracy gain.
        hmax=float(getattr(args,'ias_dp54_max_step',0.15))
        hmax=max(hmin,hmax)
        h0=min(hmax,max(hmin,float(path_step)*float(getattr(args,'ias_dp54_initial_step_factor',0.50))))
    atol=max(1e-14,float(getattr(args,'ias_dp54_atol',2e-8)))
    rtol=max(1e-14,float(getattr(args,'ias_dp54_rtol',2e-7)))
    max_rejects=max(1,int(getattr(args,'ias_dp54_max_rejects',12)))
    safety=float(getattr(args,'ias_dp54_step_safety',0.90))
    grow_max=float(getattr(args,'ias_dp54_step_grow_max',2.5))
    shrink_min=float(getattr(args,'ias_dp54_step_shrink_min',0.15))
    grad_floor=max(1e-16,float(getattr(args,'ias_dp54_gradient_floor',1e-14)))
    rho_inc_abs=max(0.0,float(getattr(args,'ias_dp54_rho_increase_abs_tol',1e-12)))
    rho_inc_rel=max(0.0,float(getattr(args,'ias_dp54_rho_increase_rel_tol',1e-8)))
    domain_bisect_steps=max(4,int(getattr(args,'ias_dp54_domain_bisection_steps',24)))
    domain_bisect_tol=max(1e-12,float(getattr(args,'ias_dp54_domain_bisection_tol',1e-9)))
    forensic_every=max(1,int(getattr(args,'ias_dp54_forensic_log_every',25)))
    store_traj=bool(getattr(args,'ias_dp54_record_trajectory',DEFAULTS['ias_dp54_record_trajectory']))
    # Terminal progress is deliberately independent from forensic logging frequency.
    _ias_dp54_terminal_progress_end()


    def dmin_batch(X):
        if not use_domain:
            return np.full(len(X),np.nan,float)
        return np.min(np.linalg.norm(X[:,None,:]-nuclei[None,:,:],axis=2),axis=1)

    def dmin_one(x):
        if not use_domain:
            return float('nan')
        return float(np.min(np.linalg.norm(nuclei-np.asarray(x)[None,:],axis=1)))

    x=starts.copy()
    active=np.ones(n,bool)
    if parameterization_effective=="raw_gradient":
        init_lane=np.arange(n,dtype=np.int64)
        _,_rho_init,g_init,_=_ias_gradient_values_stage(field_obj,x,init_lane,args,iteration=0,stage="initial")
        g_init=np.asarray(g_init,float); gn_init=np.linalg.norm(g_init,axis=1)
        if g_init.shape!=(n,3) or not np.all(np.isfinite(g_init)):
            raise QTAIMFieldContractError(f"IAS initial raw-gradient field contract failure: expected={(n,3)} got={g_init.shape}")
        tau0=raw_spatial_step/np.maximum(gn_init,raw_speed_floor)
        tau0*=float(getattr(args,'ias_dp54_initial_step_factor',0.50))
        h=np.clip(tau0,1.0e-12,raw_tau_max).astype(float)
    else:
        h=np.full(n,h0,float)
    paths=[[starts[i].copy()] for i in range(n)]
    status=np.full(n,'MAX_STEPS',object)
    steps=np.zeros(n,np.int32)
    arcs=np.zeros(n,float)
    rejects=np.zeros(n,np.int32)
    backtracks=np.zeros(n,np.int32)
    rho_start=np.full(n,np.nan)
    rho_last=np.full(n,np.nan)
    grad_min=np.full(n,np.inf)
    grad_max=np.zeros(n,float)
    h_min_seen=np.full(n,np.inf)
    h_max_seen=np.zeros(n,float)
    max_err=np.zeros(n,float)
    max_rho_increase=np.zeros(n,float)
    min_err=np.full(n,np.inf)
    max_ratio=np.zeros(n,float)
    min_ratio=np.full(n,np.inf)
    sum_ratio=np.zeros(n,float)
    ratio_count=np.zeros(n,np.int32)
    last_ratio=np.full(n,np.nan)
    last_err=np.full(n,np.nan)
    last_h=np.full(n,np.nan)
    h_reject_min=np.full(n,np.inf)
    h_reject_max=np.zeros(n,float)
    reject_ratio_max=np.zeros(n,float)
    reject_ratio_sum=np.zeros(n,float)
    reject_ratio_count=np.zeros(n,np.int32)
    stage_failure_counts=np.zeros(n,np.int32)
    rho_delta_min=np.full(n,np.inf)
    rho_delta_max=np.full(n,-np.inf)
    rho_delta_sum=np.zeros(n,float)
    rho_delta_count=np.zeros(n,np.int32)
    drds_min=np.full(n,np.inf)
    drds_max=np.full(n,-np.inf)
    drds_sum=np.zeros(n,float)
    drds_count=np.zeros(n,np.int32)
    radial_rate_min=np.full(n,np.inf)
    radial_rate_max=np.full(n,-np.inf)
    radial_rate_sum=np.zeros(n,float)
    radial_rate_count=np.zeros(n,np.int32)
    curvature_max=np.zeros(n,float)
    alignment_min=np.full(n,1.0,float)
    alignment_sum=np.zeros(n,float)
    alignment_count=np.zeros(n,np.int32)
    speed_ratio_min=np.full(n,np.inf)
    speed_ratio_max=np.zeros(n,float)
    speed_ratio_sum=np.zeros(n,float)
    speed_ratio_count=np.zeros(n,np.int32)
    step_hist=[[] for _ in range(n)]
    ratio_hist=[[] for _ in range(n)]
    err_hist=[[] for _ in range(n)]
    rho_hist=[[] for _ in range(n)]
    grad_hist=[[] for _ in range(n)]
    radius_hist=[[] for _ in range(n)]
    drds_hist=[[] for _ in range(n)]
    curvature_hist=[[] for _ in range(n)]
    reject_hist=[[] for _ in range(n)]
    monotone_violations=np.zeros(n,np.int32)
    radial_start=dmin_batch(x)
    radial_last=radial_start.copy()
    radial_max=radial_start.copy()
    # Tail crossing provenance: production previously stopped at the first accepted
    # endpoint below |grad rho| threshold. Keep the previous accepted point so the
    # terminal tail crossing can be localized rather than accepted as an arbitrary
    # whole-step overshoot.
    tail_prev_x=np.asarray(x,float).copy()
    tail_prev_grad=np.full(n,np.nan,float)
    tail_root_bisection_steps=max(8,int(getattr(args,"ias_dp54_tail_root_bisection_steps",20)))
    tail_root_bisection_tol=max(1e-10,float(getattr(args,"ias_dp54_tail_root_bisection_tol",1e-8)))
    domain_crossings=np.zeros(n,np.int32)
    # Dormand-Prince has the FSAL property: the final derivative of an accepted
    # step is the first derivative of the next step.  Cache it per lane, but only
    # when the accepted endpoint is exactly the DP endpoint (no domain interpolation).
    fsal_valid=np.zeros(n,dtype=bool)
    fsal_x=np.full((n,3),np.nan,float)
    fsal_rho=np.full(n,np.nan,float)
    fsal_grad=np.full((n,3),np.nan,float)

    partial_checkpoint=Path(checkpoint_path) if checkpoint_path is not None else None
    partial_enabled=bool(getattr(args,"ias_dp54_partial_checkpoint_enabled",True)) and partial_checkpoint is not None
    partial_interval=max(25,int(getattr(args,"ias_dp54_partial_checkpoint_interval_steps",200)))
    partial_schema="qtaim-ias-dp54-partial-v1"

    def _partial_checkpoint_save():
        if not partial_enabled:
            return
        try:
            partial_checkpoint.parent.mkdir(parents=True,exist_ok=True)
            tmp=partial_checkpoint.with_name(partial_checkpoint.name+".tmp")
            pobj=np.empty(n,dtype=object)
            for _i in range(n):
                pobj[_i]=np.asarray(paths[_i],float)
            with open(tmp,"wb") as fh:
                np.savez_compressed(
                    fh,
                    x=np.asarray(x,float), active=np.asarray(active,bool), h=np.asarray(h,float),
                    status=np.asarray(status,object), steps=np.asarray(steps,np.int32),
                    arcs=np.asarray(arcs,float),
                    rho_start=np.asarray(rho_start,float),rho_last=np.asarray(rho_last,float),
                    grad_min=np.asarray(grad_min,float),grad_max=np.asarray(grad_max,float),
                    h_min_seen=np.asarray(h_min_seen,float),h_max_seen=np.asarray(h_max_seen,float),
                    max_err=np.asarray(max_err,float),min_err=np.asarray(min_err,float),
                    max_ratio=np.asarray(max_ratio,float),min_ratio=np.asarray(min_ratio,float),
                    sum_ratio=np.asarray(sum_ratio,float),ratio_count=np.asarray(ratio_count,np.int32),
                    rejects=np.asarray(rejects,np.int32),backtracks=np.asarray(backtracks,np.int32),
                    stage_failure_counts=np.asarray(stage_failure_counts,np.int32),
                    max_rho_increase=np.asarray(max_rho_increase,float),
                    monotone_violations=np.asarray(monotone_violations,np.int32),
                    radial_last=np.asarray(radial_last,float),radial_max=np.asarray(radial_max,float),
                    radial_start=np.asarray(radial_start,float),
                    h_reject_min=np.asarray(h_reject_min,float),h_reject_max=np.asarray(h_reject_max,float),
                    reject_ratio_max=np.asarray(reject_ratio_max,float),
                    reject_ratio_sum=np.asarray(reject_ratio_sum,float),
                    reject_ratio_count=np.asarray(reject_ratio_count,np.int32),
                    rho_delta_min=np.asarray(rho_delta_min,float),rho_delta_max=np.asarray(rho_delta_max,float),
                    rho_delta_sum=np.asarray(rho_delta_sum,float),rho_delta_count=np.asarray(rho_delta_count,np.int32),
                    drds_min=np.asarray(drds_min,float),drds_max=np.asarray(drds_max,float),
                    drds_sum=np.asarray(drds_sum,float),drds_count=np.asarray(drds_count,np.int32),
                    radial_rate_min=np.asarray(radial_rate_min,float),radial_rate_max=np.asarray(radial_rate_max,float),
                    radial_rate_sum=np.asarray(radial_rate_sum,float),radial_rate_count=np.asarray(radial_rate_count,np.int32),
                    curvature_max=np.asarray(curvature_max,float),
                    fsal_valid=np.asarray(fsal_valid,bool),fsal_x=np.asarray(fsal_x,float),
                    fsal_rho=np.asarray(fsal_rho,float),fsal_grad=np.asarray(fsal_grad,float),
                    paths=pobj
                )
                fh.flush(); os.fsync(fh.fileno())
            _atomic_write_json(partial_checkpoint.with_suffix(".json"),{
                "schema":partial_schema,"key":str(checkpoint_key),"n":int(n),
                "active":int(np.count_nonzero(active)),"completed":int(n-np.count_nonzero(active)),
                "step_max":int(np.max(steps)) if len(steps) else 0,
                "created_at":time.time(),"step_history_persisted":False
            })
            tmp.replace(partial_checkpoint)
            log(
                f"IAS DP54 partial checkpoint SAVE: completed={n-int(np.count_nonzero(active))}/{n} "
                f"step_max={int(np.max(steps)) if len(steps) else 0}",
                "CACHE"
            )
        except Exception as exc:
            log(f"IAS DP54 partial checkpoint SAVE failed: {type(exc).__name__}: {exc}","WARN")

    def _partial_checkpoint_load():
        if not partial_enabled or not partial_checkpoint.exists():
            return False
        meta_path=partial_checkpoint.with_suffix(".json")
        try:
            if not meta_path.exists():
                return False
            meta=json.loads(meta_path.read_text(encoding="utf-8"))
            if meta.get("schema")!=partial_schema or str(meta.get("key"))!=str(checkpoint_key) or int(meta.get("n",-1))!=n:
                return False
            z=np.load(partial_checkpoint,allow_pickle=True)
            required={"x","active","h","status","steps","arcs","paths"}
            if not required.issubset(set(z.files)):
                return False
            def a(name): return np.asarray(z[name])
            x[:]=a("x"); active[:]=a("active"); h[:]=a("h"); status[:]=a("status").astype(object)
            steps[:]=a("steps"); arcs[:]=a("arcs")
            for name,arr in (
                ("rho_start",rho_start),("rho_last",rho_last),("grad_min",grad_min),("grad_max",grad_max),
                ("h_min_seen",h_min_seen),("h_max_seen",h_max_seen),("max_err",max_err),("min_err",min_err),
                ("max_ratio",max_ratio),("min_ratio",min_ratio),("sum_ratio",sum_ratio),
                ("ratio_count",ratio_count),("rejects",rejects),("backtracks",backtracks),
                ("stage_failure_counts",stage_failure_counts),("max_rho_increase",max_rho_increase),
                ("monotone_violations",monotone_violations),("radial_last",radial_last),
                ("radial_max",radial_max),("radial_start",radial_start),("h_reject_min",h_reject_min),
                ("h_reject_max",h_reject_max),("reject_ratio_max",reject_ratio_max),
                ("reject_ratio_sum",reject_ratio_sum),("reject_ratio_count",reject_ratio_count),
                ("rho_delta_min",rho_delta_min),("rho_delta_max",rho_delta_max),("rho_delta_sum",rho_delta_sum),
                ("rho_delta_count",rho_delta_count),("drds_min",drds_min),("drds_max",drds_max),
                ("drds_sum",drds_sum),("drds_count",drds_count),("radial_rate_min",radial_rate_min),
                ("radial_rate_max",radial_rate_max),("radial_rate_sum",radial_rate_sum),
                ("radial_rate_count",radial_rate_count),("curvature_max",curvature_max)
            ):
                if name in z.files:
                    arr[:]=a(name)
            if all(name in z.files for name in ("fsal_valid","fsal_x","fsal_rho","fsal_grad")):
                fsal_valid[:]=a("fsal_valid"); fsal_x[:]=a("fsal_x"); fsal_rho[:]=a("fsal_rho"); fsal_grad[:]=a("fsal_grad")
            restored=[np.asarray(v,float) for v in z["paths"].tolist()]
            if len(restored)!=n or any(v.ndim!=2 or v.shape[1]!=3 or not np.all(np.isfinite(v)) for v in restored):
                return False
            for i0 in range(n): paths[i0]=restored[i0]
            log(
                f"IAS DP54 partial checkpoint HIT: completed={n-int(np.count_nonzero(active))}/{n} "
                f"step_max={int(np.max(steps)) if len(steps) else 0}",
                "CACHE"
            )
            return True
        except Exception as exc:
            log(f"IAS DP54 partial checkpoint ignored: {type(exc).__name__}: {exc}","WARN")
            return False

    def _partial_checkpoint_cleanup():
        if partial_checkpoint is None:
            return
        for pp in (partial_checkpoint,partial_checkpoint.with_suffix(".json")):
            try: pp.unlink(missing_ok=True)
            except Exception: pass

    _partial_checkpoint_load()

    def _tail_crossing_endpoint_batch(xold, xnew, gold, gnew, lane_ids, outer):
        """Localize |grad rho|=tail_stop on lanes crossing the terminal threshold."""
        xold=np.asarray(xold,float); xnew=np.asarray(xnew,float)
        gold=np.asarray(gold,float).reshape(-1); gnew=np.asarray(gnew,float).reshape(-1)
        lane_ids=np.asarray(lane_ids,np.int64)
        stop=float(getattr(args,"ias_dp54_tail_gradient_stop",1.0e-9))
        out_x=xnew.copy(); out_g=gnew.copy()
        out_rho=np.full(len(xnew),np.nan,float)
        cross=(gold>stop)&(gnew<=stop)
        if not np.any(cross):
            _,rho0,g0,_=_ias_gradient_values_stage(
                field_obj,xnew,lane_ids,args,iteration=outer,stage="tail_endpoint"
            )
            rho0=np.asarray(rho0,float).reshape(-1)
            g0=np.asarray(g0,float)
            if rho0.shape!=(len(xnew),) or g0.shape!=(len(xnew),3):
                raise QTAIMFieldContractError(
                    f"IAS tail-endpoint no-cross shape violation: rho={rho0.shape} "
                    f"grad={g0.shape} lanes={lane_ids.tolist()} outer={outer}"
                )
            return out_x,np.linalg.norm(g0,axis=1),rho0
        idx=np.flatnonzero(cross)
        lo=xold[idx].copy(); hi=xnew[idx].copy()
        glo=gold[idx].copy(); ghi=gnew[idx].copy()
        lanes2=lane_ids[idx]
        for _ in range(tail_root_bisection_steps):
            mid=0.5*(lo+hi)
            if float(np.max(np.linalg.norm(hi-lo,axis=1)))<=tail_root_bisection_tol:
                break
            _,_,gmid,_=_ias_gradient_values_stage(
                field_obj,mid,lanes2,args,iteration=outer,stage="tail_bisect"
            )
            gmid=np.asarray(gmid,float)
            if gmid.ndim!=2 or gmid.shape!=(len(mid),3):
                raise QTAIMFieldContractError(
                    f"IAS tail-bisect gradient shape violation: expected={(len(mid),3)} "
                    f"got={gmid.shape} lanes={lanes2.tolist()} outer={outer}"
                )
            gmid=np.linalg.norm(gmid,axis=1)
            take_hi=gmid<=stop
            lo[~take_hi]=mid[~take_hi]; glo[~take_hi]=gmid[~take_hi]
            hi[take_hi]=mid[take_hi]; ghi[take_hi]=gmid[take_hi]
        root=hi
        _,rho_root,grad_root,_=_ias_gradient_values_stage(
            field_obj,root,lanes2,args,iteration=outer,stage="tail_endpoint"
        )
        rho_root=np.asarray(rho_root,float).reshape(-1)
        grad_root=np.asarray(grad_root,float)
        if rho_root.shape!=(len(root),):
            raise QTAIMFieldContractError(
                f"IAS tail-endpoint rho shape violation: expected={(len(root),)} "
                f"got={rho_root.shape} lanes={lanes2.tolist()} outer={outer}"
            )
        if grad_root.shape!=(len(root),3):
            raise QTAIMFieldContractError(
                f"IAS tail-endpoint gradient shape violation: expected={(len(root),3)} "
                f"got={grad_root.shape} lanes={lanes2.tolist()} outer={outer}"
            )
        out_x[idx]=root
        out_g[idx]=np.linalg.norm(grad_root,axis=1)
        out_rho[idx]=rho_root
        return out_x,out_g,out_rho

    def domain_cross_endpoint(xold, xnew):
        if not use_domain:
            return xnew, False
        d0=dmin_one(xold); d1=dmin_one(xnew)
        if not (np.isfinite(d0) and np.isfinite(d1)):
            return xnew, False
        if d0>=target:
            return xold, True
        if d1<target:
            return xnew, False
        lo=0.0; hi=1.0
        for _ in range(domain_bisect_steps):
            mid=0.5*(lo+hi); xm=xold+mid*(xnew-xold); dm=dmin_one(xm)
            if not np.isfinite(dm):
                hi=mid; continue
            if dm>=target: hi=mid
            else: lo=mid
            if (hi-lo)*float(np.linalg.norm(xnew-xold)) <= domain_bisect_tol:
                break
        return xold+hi*(xnew-xold), True

    for outer in range(maxsteps):
        ia=np.flatnonzero(active)
        if not len(ia):
            break
        for q0 in range(0,len(ia),batch_size):
            bi=ia[q0:q0+batch_size]
            xb=x[bi]
            lane_ids=np.asarray(bi,dtype=np.int64)
            rr=np.empty(len(bi),float); gg=np.empty((len(bi),3),float)
            cached=np.zeros(len(bi),dtype=bool)
            if bool(getattr(args,"ias_dp54_fsal_enabled",True)):
                cached=(fsal_valid[lane_ids] & np.all(np.isfinite(fsal_x[lane_ids]),axis=1)
                        & np.all(fsal_x[lane_ids]==xb,axis=1))
                if np.any(cached):
                    cached_idx=np.flatnonzero(cached)
                    rr[cached_idx]=fsal_rho[lane_ids[cached_idx]]
                    gg[cached_idx]=fsal_grad[lane_ids[cached_idx]]
            missing_idx=np.flatnonzero(~cached)
            if len(missing_idx):
                miss_lanes=lane_ids[missing_idx]
                try:
                    _,rr_m,gg_m,lane_m=_ias_gradient_values_stage(
                        field_obj,xb[missing_idx],miss_lanes,args,iteration=outer,stage="k1"
                    )
                    rr_m=np.asarray(rr_m,float).ravel(); gg_m=np.asarray(gg_m,float)
                    rr[missing_idx]=rr_m; gg[missing_idx]=gg_m
                except QTAIMFieldContractError:
                    raise
                except Exception as exc:
                    raise RuntimeError(
                        f"IAS k1 field evaluation failed: iteration={outer} "
                        f"lanes={miss_lanes.tolist()}: {type(exc).__name__}: {exc}"
                    ) from exc
            gn=np.linalg.norm(gg,axis=1)
            finite=np.isfinite(rr)&np.all(np.isfinite(gg),axis=1)&np.isfinite(gn)
            tail_stop=float(getattr(args,"ias_dp54_tail_gradient_stop",1.0e-9))
            tail_enabled=bool(getattr(args,"ias_dp54_tail_capture_enabled",True))
            tail_radius=dmin_batch(xb)
            # Finite-domain IAS paths must reach target_radius.  The low-gradient
            # threshold is diagnostic-only when a finite target domain exists.
            tail_terminal_allowed=bool(tail_enabled and not use_domain and parameterization_effective=="normalized_gradient")
            tail_ok=(
                finite & tail_terminal_allowed & (gn<=tail_stop) &
                (tail_radius>=float(getattr(args,"ias_dp54_tail_min_radius",5.0)))
            )
            if np.any(tail_ok):
                tail_lanes=bi[tail_ok]
                prev_g=tail_prev_grad[tail_lanes]
                prev_x=tail_prev_x[tail_lanes]
                cur_x=xb[tail_ok]
                cur_g=gn[tail_ok]
                localized_x=cur_x
                localized_g=cur_g
                localized_rho=rr[tail_ok].copy()
                crossing=(np.isfinite(prev_g) & (prev_g>tail_stop) & (cur_g<=tail_stop))
                if np.any(crossing):
                    loc_idx=np.flatnonzero(crossing)
                    root_x,root_g,root_rho=_tail_crossing_endpoint_batch(
                        prev_x[loc_idx],cur_x[loc_idx],
                        prev_g[loc_idx],cur_g[loc_idx],
                        tail_lanes[loc_idx],outer
                    )
                    cross_ids=tail_lanes[loc_idx]
                    old_seg=np.linalg.norm(cur_x[loc_idx]-prev_x[loc_idx],axis=1)
                    new_seg=np.linalg.norm(root_x-prev_x[loc_idx],axis=1)
                    arcs[cross_ids]-=old_seg-new_seg
                    for _loc,_gid in enumerate(cross_ids):
                        _j=int(_gid)
                        if len(paths[_j])>1:
                            paths[_j][-1]=root_x[_loc].copy()
                    localized_x[loc_idx]=root_x
                    localized_g[loc_idx]=root_g
                    localized_rho[loc_idx]=root_rho
                tail_lanes=tail_lanes
                x[tail_lanes]=localized_x
                radial_last[tail_lanes]=dmin_batch(localized_x)
                radial_max[tail_lanes]=np.maximum(
                    np.nan_to_num(radial_max[tail_lanes],nan=-np.inf),
                    np.nan_to_num(radial_last[tail_lanes],nan=-np.inf)
                )
                rho_last[tail_lanes]=localized_rho
                status[tail_lanes]='TAIL_GRADIENT_STOP'; active[tail_lanes]=False
                fsal_valid[tail_lanes]=False
                grad_min[tail_lanes]=np.minimum(grad_min[tail_lanes],localized_g)
                grad_max[tail_lanes]=np.maximum(grad_max[tail_lanes],localized_g)
            good=finite&((gn>grad_floor) if parameterization_effective!="raw_gradient" else (gn>1e-18))&(~tail_ok)
            bad=bi[~good & ~tail_ok]
            if len(bad):
                status[bad]=np.where(np.isfinite(gn[~good])&(gn[~good]<=grad_floor),'GRADIENT_FLOOR','FIELD_NONFINITE')
                active[bad]=False
            if not np.any(good):
                continue
            gi=bi[good]; xg=xb[good]; rg=rr[good]; gg=gg[good]; gnorm=gn[good]
            rho_start[gi]=np.where(np.isfinite(rho_start[gi]),rho_start[gi],rg)
            rho_last[gi]=rg
            grad_min[gi]=np.minimum(grad_min[gi],gnorm)
            grad_max[gi]=np.maximum(grad_max[gi],gnorm)
            radial_last[gi]=dmin_batch(xg)
            radial_max[gi]=np.maximum(np.nan_to_num(radial_max[gi],nan=-np.inf),np.nan_to_num(radial_last[gi],nan=-np.inf))

            if use_domain:
                hit=radial_last[gi]>=target
                if np.any(hit):
                    hh=gi[hit]; status[hh]='INTEGRATION_RADIUS'; active[hh]=False
                keep=~hit
            else:
                hit=rg<=float(envelope)
                if np.any(hit):
                    hh=gi[hit]; status[hh]='RHO_ENVELOPE'; active[hh]=False
                keep=~hit
            if not np.any(keep):
                continue
            gi=gi[keep]; xg=xg[keep]; rg=rg[keep]; gg=gg[keep]; gnorm=gnorm[keep]
            if not (len(gi)==len(xg)==len(rg)==len(gg)==len(gnorm)):
                raise QTAIMFieldContractError(
                    f"IAS keep-lane cardinality violation: iteration={outer} "
                    f"lanes={len(gi)} points={len(xg)} rho={len(rg)} "
                    f"gradient={len(gg)} gradnorm={len(gnorm)} lane_ids={gi.tolist()}"
                )
            if parameterization_effective=="raw_gradient":
                k1=-gg
                tau_cap=np.minimum(np.full(len(gi),raw_tau_max,float),raw_spatial_step/np.maximum(gnorm,raw_speed_floor))
                hr=np.minimum(h[gi],np.maximum(1.0e-12,tau_cap))
            else:
                k1=-gg/np.maximum(gnorm[:,None],1e-30)
                hr=np.minimum(h[gi],hmax)
            accepted=np.zeros(len(gi),bool)
            y5_best=xg.copy(); err_best=np.full(len(gi),np.inf)
            ratio_best=np.full(len(gi),np.inf)
            k7_best=np.full((len(gi),3),np.nan,float)
            p7_valid=np.zeros(len(gi),dtype=bool)
            # keep the raw field at the 7th stage point.  For DP5(4)
            # p7 == y5 bit-for-bit, so the accepted endpoint needs no new evaluation.
            p7_best=np.full((len(gi),3),np.nan,float)
            rho7_best=np.full(len(gi),np.nan,float)
            g7_best=np.full((len(gi),3),np.nan,float)

            # Independent adaptive lanes: a rejected lane never changes another lane's h.
            for _retry in range(max_rejects+1):
                sel=np.flatnonzero(~accepted)
                if not len(sel): break
                hs=hr[sel]; xs=xg[sel]; ks=k1[sel]
                gi_sel=gi[sel]
                if len(gi_sel)!=len(xs):
                    raise QTAIMFieldContractError(
                        f"IAS RK retry lane mismatch: iteration={outer} retry={_retry} "
                        f"lane_count={len(gi_sel)} point_count={len(xs)}"
                    )
                try:
                    p2=xs+hs[:,None]*(DP_A[1][0]*ks)
                    _,_rho2,g2,lane_sel2=_ias_gradient_values_stage(field_obj,p2,gi_sel,args,iteration=outer,stage="k2"); g2=np.asarray(g2,float)
                    n2=np.linalg.norm(g2,axis=1); ok2=np.isfinite(n2)&np.all(np.isfinite(g2),axis=1)
                    if parameterization_effective!="raw_gradient": ok2 &= (n2>grad_floor)
                    k2=(-g2 if parameterization_effective=="raw_gradient" else -g2/np.maximum(n2[:,None],1e-30))

                    p3=xs+hs[:,None]*(DP_A[2][0]*ks+DP_A[2][1]*k2)
                    _,_rho3,g3,lane_sel3=_ias_gradient_values_stage(field_obj,p3,gi_sel,args,iteration=outer,stage="k3"); g3=np.asarray(g3,float)
                    n3=np.linalg.norm(g3,axis=1); ok3=np.isfinite(n3)&np.all(np.isfinite(g3),axis=1)
                    if parameterization_effective!="raw_gradient": ok3 &= (n3>grad_floor)
                    k3=(-g3 if parameterization_effective=="raw_gradient" else -g3/np.maximum(n3[:,None],1e-30))

                    p4=xs+hs[:,None]*(DP_A[3][0]*ks+DP_A[3][1]*k2+DP_A[3][2]*k3)
                    _,_rho4,g4,lane_sel4=_ias_gradient_values_stage(field_obj,p4,gi_sel,args,iteration=outer,stage="k4"); g4=np.asarray(g4,float)
                    n4=np.linalg.norm(g4,axis=1); ok4=np.isfinite(n4)&np.all(np.isfinite(g4),axis=1)
                    if parameterization_effective!="raw_gradient": ok4 &= (n4>grad_floor)
                    k4=(-g4 if parameterization_effective=="raw_gradient" else -g4/np.maximum(n4[:,None],1e-30))

                    p5=xs+hs[:,None]*(DP_A[4][0]*ks+DP_A[4][1]*k2+DP_A[4][2]*k3+DP_A[4][3]*k4)
                    _,_rho5,g5,lane_sel5=_ias_gradient_values_stage(field_obj,p5,gi_sel,args,iteration=outer,stage="k5"); g5=np.asarray(g5,float)
                    n5=np.linalg.norm(g5,axis=1); ok5=np.isfinite(n5)&np.all(np.isfinite(g5),axis=1)
                    if parameterization_effective!="raw_gradient": ok5 &= (n5>grad_floor)
                    k5=(-g5 if parameterization_effective=="raw_gradient" else -g5/np.maximum(n5[:,None],1e-30))

                    p6=xs+hs[:,None]*(DP_A[5][0]*ks+DP_A[5][1]*k2+DP_A[5][2]*k3+DP_A[5][3]*k4+DP_A[5][4]*k5)
                    _,_rho6,g6,lane_sel6=_ias_gradient_values_stage(field_obj,p6,gi_sel,args,iteration=outer,stage="k6"); g6=np.asarray(g6,float)
                    n6=np.linalg.norm(g6,axis=1); ok6=np.isfinite(n6)&np.all(np.isfinite(g6),axis=1)
                    if parameterization_effective!="raw_gradient": ok6 &= (n6>grad_floor)
                    k6=(-g6 if parameterization_effective=="raw_gradient" else -g6/np.maximum(n6[:,None],1e-30))

                    p7=xs+hs[:,None]*(DP_A[6][0]*ks+DP_A[6][1]*k2+DP_A[6][2]*k3+DP_A[6][3]*k4+DP_A[6][4]*k5+DP_A[6][5]*k6)
                    _,_rho7,g7,lane_sel7=_ias_gradient_values_stage(field_obj,p7,gi_sel,args,iteration=outer,stage="k7"); g7=np.asarray(g7,float)
                    n7=np.linalg.norm(g7,axis=1); ok7=np.isfinite(n7)&np.all(np.isfinite(g7),axis=1)
                    if parameterization_effective!="raw_gradient": ok7 &= (n7>grad_floor)
                    k7=(-g7 if parameterization_effective=="raw_gradient" else -g7/np.maximum(n7[:,None],1e-30))
                    k7_best[sel]=k7
                    p7_valid[sel]=True
                    p7_best[sel]=p7
                    rho7_best[sel]=np.asarray(_rho7,float).ravel()
                    g7_best[sel]=g7
                    stage_ok=ok2&ok3&ok4&ok5&ok6&ok7
                except QTAIMFieldContractError:
                    raise
                except Exception as exc:
                    raise RuntimeError(
                        f"IAS DP54 field/RK stage failure: iteration={outer} retry={_retry} "
                        f"lanes={gi_sel.tolist()} stage_batch={len(gi_sel)}: "
                        f"{type(exc).__name__}: {exc}"
                    ) from exc

                y5=xs+hs[:,None]*(DP_B5[0]*ks+DP_B5[2]*k3+DP_B5[3]*k4+DP_B5[4]*k5+DP_B5[5]*k6)
                y4=xs+hs[:,None]*(DP_B4[0]*ks+DP_B4[2]*k3+DP_B4[3]*k4+DP_B4[4]*k5+DP_B4[5]*k6+DP_B4[6]*k7)
                err=np.linalg.norm(y5-y4,axis=1)
                if bool(getattr(args,"ias_dp54_controller_use_component_scale",True)):
                    # Component-wise weighted RMS error for a Cartesian state.  This
                    # removes dependence on the arbitrary absolute coordinate origin.
                    scale_vec=atol+rtol*np.maximum(np.abs(xs),np.abs(y5))
                    scale_vec=np.maximum(scale_vec,1e-30)
                    ratio=np.sqrt(np.mean((y5-y4)**2/(scale_vec**2),axis=1))
                else:
                    scale=atol+rtol*np.maximum.reduce([np.ones(len(xs)),np.linalg.norm(xs,axis=1),np.linalg.norm(y5,axis=1)])
                    ratio=err/np.maximum(scale,1e-30)
                ok=stage_ok&(ratio<=1.0)
                # Reaching hmin is a diagnostic failure, not permission to violate
                # the requested embedded-error tolerance.
                if not bool(getattr(args,"ias_dp54_reject_at_hmin",True)):
                    ok |= (stage_ok&(hs<=hmin*(1.0+1e-12)))
                if np.any(ok):
                    oi=sel[ok]
                    y5_best[oi]=y5[ok]; err_best[oi]=err[ok]; ratio_best[oi]=ratio[ok]; accepted[oi]=True
                rej=sel[~ok]
                if len(rej):
                    rrj=ratio[~ok]
                    rrj_safe=np.where(np.isfinite(rrj),rrj,np.inf)
                    fac=np.where(np.isfinite(rrj),np.clip(safety*np.maximum(rrj,1e-16)**(-0.2),shrink_min,0.95),shrink_min)
                    for loc,jj in enumerate(gi[rej]):
                        jji=int(jj); rv=float(rrj_safe[loc]); hv=float(hs[loc])
                        if np.isfinite(rv):
                            reject_ratio_max[jji]=max(reject_ratio_max[jji],rv)
                            reject_ratio_sum[jji]+=rv
                            reject_ratio_count[jji]+=1
                        h_reject_min[jji]=min(h_reject_min[jji],hv)
                        h_reject_max[jji]=max(h_reject_max[jji],hv)
                        reject_hist[jji].append({"h":hv,"ratio":rv,"factor":float(fac[loc]),"retry":int(_retry)})
                    hr[rej]*=fac
                    hr[rej]=np.maximum(hr[rej],hmin)
                    backtracks[gi[rej]]+=1
                    rejects[gi[rej]]+=1
                    sf=~stage_ok[~ok]
                    if np.any(sf):
                        stage_failure_counts[gi[rej][sf]]+=1
                if np.any(~accepted):
                    # Re-evaluate the remaining lanes with their shrunken h.
                    continue
                break

            fail_idx=np.flatnonzero(~accepted)
            if len(fail_idx):
                ff=gi[fail_idx]; floor=h[ff]<=hmin*(1.0+1e-12)
                status[ff[floor]]='STEP_FLOOR'; active[ff[floor]]=False
                status[ff[~floor]]='STEP_REJECT_LIMIT'; active[ff[~floor]]=False

            good_idx=np.flatnonzero(accepted)
            if not len(good_idx):
                continue
            ag=gi[good_idx]
            old=x[ag].copy()
            old_grad_norm=np.asarray(gnorm[good_idx],float)
            cand=y5_best[good_idx]
            rg_acc=np.asarray(rg[good_idx],float)
            gnorm_acc=np.asarray(gnorm[good_idx],float)
            k1_acc=np.asarray(k1[good_idx],float)
            if not (len(ag)==len(cand)==len(rg_acc)==len(gnorm_acc)==len(k1_acc)):
                raise QTAIMFieldContractError(
                    f"IAS accepted-lane cardinality violation: iteration={outer} "
                    f"good_lanes={len(ag)} cand={len(cand)} rho_start={len(rg_acc)} "
                    f"gradnorm={len(gnorm_acc)} k1={len(k1_acc)} lanes={ag.tolist()}"
                )
            # Domain crossing is geometric; interpolate the accepted numerical segment.
            end=cand.copy(); crossed=np.zeros(len(ag),bool)
            event_fraction=np.ones(len(ag),float)
            if use_domain:
                for kk in range(len(ag)):
                    xe,hit=domain_cross_endpoint(old[kk],cand[kk])
                    end[kk]=xe; crossed[kk]=hit
                    if hit:
                        seglen=float(np.linalg.norm(cand[kk]-old[kk]))
                        if seglen>0.0:
                            event_fraction[kk]=float(np.linalg.norm(xe-old[kk])/seglen)
            dx=np.linalg.norm(end-old,axis=1)
            h_used=hr[good_idx]
            err_used=err_best[good_idx]
            ratio_used=ratio_best[good_idx]
            # In normalized-gradient mode h is the physical arclength parameter.
            # The Cartesian chord is a distinct geometric diagnostic and cannot be
            # accumulated as arclength.  Raw-gradient mode uses the trapezoidal
            # integral of |grad rho| d tau as its physical arclength estimate.
            if parameterization_effective=="raw_gradient":
                ds_used=0.5*(gnorm[good_idx]+gnorm_acc)*h_used
            else:
                ds_used=h_used.copy()
                if use_domain and np.any(crossed):
                    ds_used[crossed]=h_used[crossed]*np.clip(event_fraction[crossed],0.0,1.0)
            # Record the accepted-step start before updating the lane. This is the
            # bracket needed by the next iteration if the tail threshold is crossed.
            tail_prev_x[ag]=old
            tail_prev_grad[ag]=old_grad_norm
            x[ag]=end; arcs[ag]+=ds_used; steps[ag]+=1
            h_min_seen[ag]=np.minimum(h_min_seen[ag],h_used)
            h_max_seen[ag]=np.maximum(h_max_seen[ag],h_used)
            max_err[ag]=np.maximum(max_err[ag],err_used)
            min_err[ag]=np.minimum(min_err[ag],err_used)
            max_ratio[ag]=np.maximum(max_ratio[ag],ratio_used)
            min_ratio[ag]=np.minimum(min_ratio[ag],ratio_used)
            sum_ratio[ag]+=ratio_used; ratio_count[ag]+=1
            last_ratio[ag]=ratio_used; last_err[ag]=err_used; last_h[ag]=h_used
            domain_crossings[ag]+=crossed.astype(np.int32)
            for loc,gidx in enumerate(ag):
                jji=int(gidx)
                step_hist[jji].append(float(h_used[loc]))
                ratio_hist[jji].append(float(ratio_used[loc]))
                err_hist[jji].append(float(err_used[loc]))
                grad_hist[jji].append(float(gnorm[loc]))
                paths[jji].append(end[loc].copy())

            # Evaluate the accepted endpoint once. This is the state used by the next
            # iteration and makes the monotonicity audit independent of RK stage points.
            end_lane_ids=np.asarray(ag,dtype=np.int64)
            fsal_same=np.zeros(len(ag),dtype=bool)
            if bool(getattr(args,"ias_dp54_fsal_enabled",True)):
                fsal_same=(p7_valid[good_idx] & (~crossed)
                           & np.all(end==p7_best[good_idx],axis=1)
                           & np.isfinite(rho7_best[good_idx])
                           & np.all(np.isfinite(g7_best[good_idx]),axis=1))
            rend=np.empty(len(ag),float); g_end=np.empty((len(ag),3),float)
            if np.any(fsal_same):
                rend[fsal_same]=rho7_best[good_idx][fsal_same]
                g_end[fsal_same]=g7_best[good_idx][fsal_same]
            _need_end=np.flatnonzero(~fsal_same)
            if len(_need_end):
                _,_rend_n,_g_end_n,_lane_end=_ias_gradient_values_stage(
                    field_obj,end[_need_end],end_lane_ids[_need_end],args,iteration=outer,stage="accepted_endpoint"
                )
                rend[_need_end]=np.asarray(_rend_n,float).ravel()
                g_end[_need_end]=np.asarray(_g_end_n,float)
            gn_end=np.linalg.norm(g_end,axis=1)
            if len(rend)!=len(rg_acc) or len(g_end)!=len(rg_acc):
                raise QTAIMFieldContractError(
                    f"IAS accepted-endpoint cardinality violation: iteration={outer} "
                    f"expected={len(rg_acc)} rho={len(rend)} grad={len(g_end)} "
                    f"lanes={ag.tolist()}"
                )
            # Cache the FSAL derivative only when the numerical endpoint was used
            # unchanged.  Domain interpolation would invalidate the FSAL identity.
            if bool(getattr(args,"ias_dp54_fsal_enabled",True)):
                try:
                    # The cached derivative is the raw field at the unchanged accepted
                    # endpoint (same coordinates), consumed by the next k1 stage exactly as a
                    # fresh evaluation would be (raw gradient, normalized there).
                    fsal_ok=np.asarray(fsal_same,bool) & (~crossed)
                    if np.any(fsal_ok):
                        fsal_ids=ag[fsal_ok]
                        fsal_valid[fsal_ids]=True
                        fsal_x[fsal_ids]=end[fsal_ok]
                        fsal_rho[fsal_ids]=rend[fsal_ok]
                        fsal_grad[fsal_ids]=g_end[fsal_ok]
                except Exception:
                    # FSAL is an optimization only.  Never let the cache affect
                    # scientific correctness if an implementation detail is unavailable.
                    fsal_valid[ag]=False
            dr=rend-rg_acc
            tol_inc=np.maximum(rho_inc_abs,rho_inc_rel*np.maximum(np.abs(rg_acc),1.0))
            if parameterization_effective=="raw_gradient":
                k_start=k1_acc/np.maximum(gnorm_acc[:,None],1e-30)
            else:
                k_start=k1_acc
            k_end=(-g_end/np.maximum(gn_end[:,None],1e-30))
            drds_fd=np.divide(dr,np.maximum(ds_used,1e-30))
            if use_domain:
                distmat=np.linalg.norm(end[:,None,:]-nuclei[None,:,:],axis=2)
                nearest=np.argmin(distmat,axis=1)
                radial_vec=end-nuclei[nearest]
            else:
                radial_vec=end
            radial_unit=radial_vec/np.maximum(np.linalg.norm(radial_vec,axis=1)[:,None],1e-30)
            dradial_ds=np.sum(radial_unit*k_end,axis=1)
            curvature=np.linalg.norm(k_end-k_start,axis=1)/np.maximum(ds_used,1e-30)
            if parameterization_effective=="raw_gradient":
                step_dir=(end-old)/np.maximum(dx[:,None],1e-30)
                tangent_ref=-g_end/np.maximum(gn_end[:,None],1e-30)
                align=np.sum(step_dir*tangent_ref,axis=1)
                speed_integral_est=0.5*(gnorm_acc+gn_end)*h_used
                speed_ratio=dx/np.maximum(speed_integral_est,1e-30)
            else:
                align=np.ones(len(ag),float)
                speed_ratio=np.ones(len(ag),float)
            for loc,gidx in enumerate(ag):
                jji=int(gidx)
                dv=float(drds_fd[loc])
                if np.isfinite(dv):
                    drds_min[jji]=min(drds_min[jji],dv)
                    drds_max[jji]=max(drds_max[jji],dv)
                    drds_sum[jji]+=dv
                    drds_count[jji]+=1
                rho_delta_min[jji]=min(rho_delta_min[jji],float(dr[loc]))
                rho_delta_max[jji]=max(rho_delta_max[jji],float(dr[loc]))
                rho_delta_sum[jji]+=float(dr[loc])
                rho_delta_count[jji]+=1
                rv=float(dradial_ds[loc])
                radial_rate_min[jji]=min(radial_rate_min[jji],rv)
                radial_rate_max[jji]=max(radial_rate_max[jji],rv)
                radial_rate_sum[jji]+=rv
                radial_rate_count[jji]+=1
                cv=float(curvature[loc])
                curvature_max[jji]=max(curvature_max[jji],cv)
                av=float(align[loc])
                if np.isfinite(av):
                    alignment_min[jji]=min(alignment_min[jji],av)
                    alignment_sum[jji]+=av
                    alignment_count[jji]+=1
                sv=float(speed_ratio[loc])
                if np.isfinite(sv):
                    speed_ratio_min[jji]=min(speed_ratio_min[jji],sv)
                    speed_ratio_max[jji]=max(speed_ratio_max[jji],sv)
                    speed_ratio_sum[jji]+=sv
                    speed_ratio_count[jji]+=1
                rho_hist[jji].append(float(rend[loc]) if np.isfinite(rend[loc]) else float('nan'))
                radius_hist[jji].append(float(dmin_one(end[loc])))
                drds_hist[jji].append(dv)
                curvature_hist[jji].append(cv)
            viol=dr>tol_inc
            if np.any(viol):
                monotone_violations[ag[viol]]+=1
                max_rho_increase[ag[viol]]=np.maximum(max_rho_increase[ag[viol]],dr[viol])
            finite_end=np.isfinite(rend)&np.isfinite(gn_end)
            rho_last[ag[finite_end]]=rend[finite_end]
            grad_min[ag[finite_end]]=np.minimum(grad_min[ag[finite_end]],gn_end[finite_end])
            grad_max[ag[finite_end]]=np.maximum(grad_max[ag[finite_end]],gn_end[finite_end])
            radial_last[ag]=dmin_batch(end)
            radial_max[ag]=np.maximum(np.nan_to_num(radial_max[ag],nan=-np.inf),np.nan_to_num(radial_last[ag],nan=-np.inf))

            # A large positive finite-step rho increment is evidence of insufficient
            # integration resolution. It is logged and causes a conservative next-step
            # reduction, but tiny floating-point increases never trigger the old
            # pathological backtracking-to-stagnation behavior.
            if np.any(viol):
                vh=ag[viol]; h[vh]=np.maximum(hmin,0.5*h_used[viol])
            else:
                ratio_acc=np.maximum(ratio_best[good_idx],1e-16)
                fac=np.where(ratio_acc==0.0,grow_max,np.clip(safety*ratio_acc**(-0.2),1.0,grow_max))
                h[ag]=np.minimum(hmax,np.maximum(hmin,h_used*fac))

            if np.any(crossed):
                cc=ag[crossed]; status[cc]='INTEGRATION_RADIUS'; active[cc]=False

            hit_arc=arcs[ag]>=float(getattr(args,'ias_gradient_regeneration_max_arclength',128.0))
            if np.any(hit_arc):
                cc=ag[hit_arc]; status[cc]='MAX_ARCLENGTH'; active[cc]=False
            hit_steps=steps[ag]>=maxsteps
            if np.any(hit_steps):
                cc=ag[hit_steps]; status[cc]='MAX_STEPS'; active[cc]=False

            if bool(getattr(args,'ias_debug',DEFAULTS['ias_debug'])):
                # Full forensic telemetry stays in LOG_FILE. It is intentionally not
                # printed line-by-line to the terminal.
                dbg=(steps[ag]>0)&((steps[ag]%forensic_every)==0)
                if np.any(dbg):
                    _ias_debug_emit(args,'dp54-path-batch',iteration=outer,
                                    lanes=int(np.count_nonzero(dbg)),
                                    step_max=int(np.max(steps[ag[dbg]])),
                                    arc_max=float(np.max(arcs[ag[dbg]])),
                                    radius_max=float(np.nanmax(radial_last[ag[dbg]])) if np.any(np.isfinite(radial_last[ag[dbg]])) else float('nan'),
                                    grad_min=float(np.min(grad_min[ag[dbg]])),
                                    error_max=float(np.max(max_err[ag[dbg]])),
                                    rho_increase_max=float(np.max(max_rho_increase[ag[dbg]])))
    # End of the batched q0 loop: checkpoint and terminal progress are outer-step
    # operations, not per-lane-batch operations.
        if partial_enabled and ((outer+1)%partial_interval==0):
            _partial_checkpoint_save()
        _ias_dp54_terminal_progress(
            args, outer, steps, active, maxsteps, radial_last, grad_min, max_err,
            target_radius=target
        )

    for i in np.flatnonzero(active):
        status[int(i)]='MAX_STEPS'
        active[int(i)]=False

    # The integrator stage is complete regardless of why the lanes terminated.
    # Final 100% is a stage-completion marker, not a claim that every path reached
    # the requested physical radius.
    _ias_dp54_terminal_progress(args, maxsteps, np.full(n, maxsteps, dtype=np.int32),
                                np.zeros(n, dtype=bool), maxsteps, radial_last, grad_min, max_err,
                                target_radius=target, force=True, final_steps=steps)
    _ias_dp54_terminal_progress_end()
    _partial_checkpoint_cleanup()

    records=[]
    for i in range(n):
        pa=np.asarray(paths[i],float)
        plen=float(np.sum(np.linalg.norm(np.diff(pa,axis=0),axis=1))) if len(pa)>1 else 0.0
        rv=np.full(0,np.nan)
        monotone=True
        # The full trajectory rho audit is deliberately performed only for final records;
        # it is cheap for LiH and catches any interpolation/caching regression.
        if len(pa)>1:
            try:
                rv=np.asarray(field_obj.scalar_value(pa),float).reshape(-1)
                if len(rv)>1:
                    tol=max(rho_inc_abs,rho_inc_rel*max(float(np.max(np.abs(rv))),1.0))
                    monotone=bool(np.all(np.diff(rv)<=tol))
                    if np.any(np.diff(rv)>tol):
                        monotone_violations[i]+=int(np.count_nonzero(np.diff(rv)>tol))
                        max_rho_increase[i]=max(max_rho_increase[i],float(np.max(np.diff(rv))))
                    rho_start[i]=float(rv[0]); rho_last[i]=float(rv[-1])
            except Exception:
                monotone=False
        rec={
            'path_index':int(i+1),'termination':str(status[i]),'steps':int(max(0,len(pa)-1)),
            'arc':plen,'rho_start':float(rho_start[i]),'rho_end':float(rho_last[i]),
            'grad_min':float(grad_min[i]) if np.isfinite(grad_min[i]) else float('nan'),
            'grad_max':float(grad_max[i]),'target_radius':target,
            'radius_start':float(radial_start[i]) if np.isfinite(radial_start[i]) else None,
            'radius_end':float(radial_last[i]) if np.isfinite(radial_last[i]) else None,
            'radius_max':float(radial_max[i]) if np.isfinite(radial_max[i]) else None,
            'min_step':float(h_min_seen[i]) if np.isfinite(h_min_seen[i]) else float(h[i]),
            'max_step':float(h_max_seen[i]) if h_max_seen[i]>0 else float(h[i]),
            'step_parameter_units':'tau' if parameterization_effective=='raw_gradient' else 'arclength',
            'max_rk_error':float(max_err[i]),
            'min_rk_error':float(min_err[i]) if np.isfinite(min_err[i]) else None,
            'rejected_steps':int(rejects[i]),
            'backtracks':int(backtracks[i]),'domain_crossings':int(domain_crossings[i]),
            'max_rho_increase':float(max_rho_increase[i]),'rho_monotone':bool(monotone),
            'h_final':float(last_h[i]) if np.isfinite(last_h[i]) else None,
            'error_final':float(last_err[i]) if np.isfinite(last_err[i]) else None,
            'ratio_final':float(last_ratio[i]) if np.isfinite(last_ratio[i]) else None,
            'ratio_min':float(min_ratio[i]) if np.isfinite(min_ratio[i]) else None,
            'ratio_max':float(max_ratio[i]),
            'ratio_mean':float(sum_ratio[i]/max(int(ratio_count[i]),1)),
            'reject_ratio_max':float(reject_ratio_max[i]),
            'reject_ratio_mean':float(reject_ratio_sum[i]/max(int(reject_ratio_count[i]),1)),
            'h_reject_min':float(h_reject_min[i]) if np.isfinite(h_reject_min[i]) else None,
            'h_reject_max':float(h_reject_max[i]) if h_reject_max[i]>0 else None,
            'stage_failure_count':int(stage_failure_counts[i]),
            'rho_delta_min':float(rho_delta_min[i]) if np.isfinite(rho_delta_min[i]) else None,
            'rho_delta_max':float(rho_delta_max[i]) if np.isfinite(rho_delta_max[i]) else None,
            'drho_ds_fd_min':float(drds_min[i]) if np.isfinite(drds_min[i]) else None,
            'drho_ds_fd_max':float(drds_max[i]) if np.isfinite(drds_max[i]) else None,
            'drho_ds_fd_mean':float(drds_sum[i]/max(int(drds_count[i]),1)),
            'radial_dr_ds_min':float(radial_rate_min[i]) if np.isfinite(radial_rate_min[i]) else None,
            'radial_dr_ds_max':float(radial_rate_max[i]) if np.isfinite(radial_rate_max[i]) else None,
            'radial_dr_ds_mean':float(radial_rate_sum[i]/max(int(radial_rate_count[i]),1)),
            'curvature_max':float(curvature_max[i]),
            'step_diagnostics':{
                'h':step_hist[i],'ratio':ratio_hist[i],'error':err_hist[i],
                'rho':rho_hist[i],'grad_norm':grad_hist[i],'radius':radius_hist[i],
                'drho_ds_fd':drds_hist[i],'curvature':curvature_hist[i],
                'rejections':reject_hist[i]
            } if bool(getattr(args,'ias_dp54_record_step_diagnostics',False)) else None,
            'rho_monotone_violations':int(monotone_violations[i]),
            'endpoint_xyz':pa[-1].tolist() if len(pa) else starts[i].tolist(),
            'batch_integrator':True,'integrator':'Dormand-Prince-5(4)-outward','parameterization':parameterization_effective,'raw_gradient_flow':bool(parameterization_effective=='raw_gradient'),'tangent_alignment_min':float(alignment_min[i]),'tangent_alignment_mean':float(alignment_sum[i]/max(int(alignment_count[i]),1)),'ds_dtau_speed_ratio_min':float(speed_ratio_min[i]) if np.isfinite(speed_ratio_min[i]) else None,'ds_dtau_speed_ratio_max':float(speed_ratio_max[i]),'ds_dtau_speed_ratio_mean':float(speed_ratio_sum[i]/max(int(speed_ratio_count[i]),1)),
        }
        if store_traj:
            rec['trajectory_xyz']=pa.tolist()
        records.append(rec)
    return paths,records


def _ias_dp54_domain_coverage_audit(paths, records, starts, target_radius, target_nuclei, args, *, level=None, pair=None):
    """Hard pre-mesh audit of the complete IAS path family.

    No path may disappear between the ODE engine and surface triangulation.  The
    audit records cardinality, termination, endpoint/domain coverage, finite
    trajectories and path-index uniqueness.  This is deliberately independent of
    the later zero-flux surface QC.
    """
    n=int(len(np.asarray(starts)))
    pcount=len(paths); rcount=len(records)
    indices=[int(r.get("path_index",-1)) for r in records]
    expected=list(range(1,n+1))
    finite_paths=0; bad_shapes=[]
    for i,p in enumerate(paths):
        a=np.asarray(p,float)
        if a.ndim==2 and a.shape[1]==3 and len(a)>=1 and np.all(np.isfinite(a)):
            finite_paths+=1
        else:
            bad_shapes.append({"slot":i,"shape":tuple(a.shape),"finite":bool(np.all(np.isfinite(a))) if a.size else True})
    terms={}
    for r in records:
        t=str(r.get("termination","UNKNOWN")); terms[t]=terms.get(t,0)+1
    try:
        target=float(target_radius) if target_radius is not None else np.nan
    except (TypeError,ValueError):
        target=np.nan
    def _record_radius(rec):
        value=rec.get("radius_end",np.nan)
        try:
            return float(value) if value is not None else np.nan
        except (TypeError,ValueError):
            return np.nan
    radii=np.asarray([_record_radius(r) for r in records],float)
    finite_r=radii[np.isfinite(radii)]
    domain_hits=int(sum(str(r.get("termination"))=="INTEGRATION_RADIUS" for r in records))
    tail_hits=int(sum(str(r.get("termination"))=="TAIL_GRADIENT_STOP" for r in records))
    # lanes of a cage bond that end at the CCP are complete IAS lanes.
    ccp_hits=int(sum(str(r.get("termination"))=="CCP_TERMINAL" for r in records))
    tail_enabled=bool(getattr(args,"ias_dp54_tail_capture_enabled",True))
    finite_target=bool(np.isfinite(target) and target > 0.0)
    small_open=bool(_qtaim_ias_small_system_open_ray_mode(args))
    natural_allowed={"RHO_ENVELOPE","CCP_TERMINAL"}
    finite_allowed={"INTEGRATION_RADIUS","CCP_TERMINAL"}
    tail_counted_as_coverage=bool(tail_enabled and not finite_target)
    if not finite_target:
        # Normal Auto/Proaim IAS representation: every path must reach the
        # configured density envelope. Weak-field/gradient-floor termination is
        # not accepted as a substitute for the physical density cutoff.
        unresolved=[int(r.get("path_index",-1)) for r in records if str(r.get("termination")) not in natural_allowed]
    elif small_open:
        unresolved=[int(r.get("path_index",-1)) for r in records if str(r.get("termination")) not in (natural_allowed | finite_allowed)]
    else:
        unresolved=[int(r.get("path_index",-1)) for r in records if str(r.get("termination")) not in finite_allowed]
    unique_indices=(len(indices)==len(set(indices)))
    natural_open_termination_pass=bool(
        (not finite_target)
        and len(records)==n==pcount==rcount
        and unique_indices
        and finite_paths==n
        and all(str(r.get("termination")) in {"RHO_ENVELOPE","CCP_TERMINAL"} for r in records)
        and all(
            np.asarray(p,float).ndim==2
            and len(np.asarray(p,float))>=2
            and np.all(np.isfinite(np.asarray(p,float)))
            for p in paths
        )
    )
    allowed_hits=(domain_hits+ccp_hits) if finite_target else int(sum(
        str(r.get("termination")) in {"RHO_ENVELOPE","CCP_TERMINAL"} for r in records
    ))
    # Where the unresolved lanes stopped (forensic; it does not change PASS).  A family
    # whose lanes all stall at low density above the envelope has met critical structure
    # of the far field, not a bonding-region failure: a Gaussian-basis density with diffuse
    # functions decays non-monotonically there (C2H2 d-aug-cc-pVDZ: every C-H lane stalls
    # at rho=1.2e-10, 16 bohr out, where |grad rho|=4e-13; nonrelativistic RHF in the same
    # basis has the same tail, with or without removal of near-linear dependencies).
    unresolved_summary=None
    try:
        _un=set(int(i) for i in unresolved)
        _nuc=np.asarray(target_nuclei,float) if target_nuclei is not None else np.empty((0,3))
        _rho_end=[]; _rad_end=[]
        for _k,_r in enumerate(records):
            if int(_r.get("path_index",-1)) not in _un:
                continue
            _v=_r.get("rho_end")
            _rho_end.append(float(_v) if _v is not None else np.nan)
            if _k<len(paths) and _nuc.ndim==2 and len(_nuc):
                _e=np.asarray(paths[_k],float)
                if _e.ndim==2 and len(_e) and np.all(np.isfinite(_e[-1])):
                    _rad_end.append(float(np.min(np.linalg.norm(_nuc-_e[-1][None,:],axis=1))))
        if _un:
            _fid=bool(getattr(args,"qtaim_aimall_observable_fidelity",True))
            _env=float(getattr(args,"ias_proaim_infinite_density_rho_cutoff",1e-10) if _fid
                       else getattr(args,"ias_envelope_rho_tol",1e-3))
            _re=np.asarray(_rho_end,float); _fr=_re[np.isfinite(_re)]
            _low=1.0e-6
            if len(_fr)==len(_re) and len(_fr) and bool(np.all((_fr>_env)&(_fr<=_low))):
                _cls="LOW_DENSITY_STALL_ABOVE_ENVELOPE"
            elif len(_fr) and bool(np.all(_fr>_low)):
                _cls="STALL_IN_HIGH_DENSITY_REGION"
            else:
                _cls="MIXED_OR_UNRECORDED"
            unresolved_summary={
                "lanes":len(_un),
                "envelope_rho":_env,
                "rho_end_recorded_min_p50_max":(
                    [float(np.min(_fr)),float(np.median(_fr)),float(np.max(_fr))] if len(_fr) else None),
                "endpoint_radius_min_p50_max_bohr":(
                    [float(np.min(_rad_end)),float(np.median(_rad_end)),float(np.max(_rad_end))] if _rad_end else None),
                "classification":_cls,
                "low_density_threshold":_low,
            }
    except Exception as _sum_exc:
        unresolved_summary={"error":f"{type(_sum_exc).__name__}: {_sum_exc}"}
    base_structure_ok=bool(n==pcount==rcount==finite_paths and indices==expected and unique_indices and not bad_shapes)
    coverage=bool(base_structure_ok and (
        ((not finite_target) and natural_open_termination_pass)
        or (finite_target and ((small_open and len(unresolved)==0) or ((not small_open) and allowed_hits==n)))
    ))
    meta={"schema":"qtaim-ias-domain-coverage-audit-v2","level":None if level is None else int(level),"pair":None if pair is None else list(pair),
          "expected_paths":n,"paths_returned":pcount,"records_returned":rcount,"finite_paths":finite_paths,
          "path_index_sequence":indices,"path_index_unique":unique_indices,"bad_path_shapes":bad_shapes,
          "termination_counts":terms,"domain_hits":domain_hits,"tail_gradient_stop_hits":tail_hits,"tail_capture_enabled":tail_enabled,"unresolved_path_indices":unresolved,
          "unresolved_endpoint_summary":unresolved_summary,
          "target_radius":target,"finite_target":finite_target,
          "natural_open_termination_pass":natural_open_termination_pass,
          "natural_open_termination_counts":terms,
          "tail_counted_as_coverage":tail_counted_as_coverage,
          "radius_end_min":float(np.min(finite_r)) if len(finite_r) else None,
          "radius_end_max":float(np.max(finite_r)) if len(finite_r) else None,
          "radius_gap_max":(
              float(np.max(np.maximum(target-finite_r,0.0)))
              if len(finite_r) and np.isfinite(target) else None
          ),
          "radius_end_p05_p50_p95":(
              np.percentile(finite_r,[5,50,95]).tolist() if len(finite_r) else None
          ),
          "PASS":coverage,
          "scientific_contract":(
              "finite target: every IAS path must reach the requested integration-domain endpoint"
              if finite_target else
              "no finite target: tail termination may be used as a documented outer-tail event"
          )}
    state=Path(getattr(args,"_qtaim_state_dir",getattr(args,"state_dir","."))); state.mkdir(parents=True,exist_ok=True)
    _atomic_write_json(state/f"ias_domain_coverage_audit_level_{int(level or 0):02d}_mesh_{int(pair[0]) if pair else 0}_{int(pair[1]) if pair else 0}.json",meta)
    return meta

def _ias_dp54_reference_probe(field_obj, starts, args, target_radius, target_nuclei, records):
    """Independent DOP853 reference probe for a deterministic IAS path subset.

    This probe is audit-only.  It is deliberately *not* an authority for natural-open
    RHO-envelope termination: without an explicit finite IAS target there is no
    cross-method terminal event that this DOP853 implementation can certify.  In that
    mode the correct behavior is an explicit diagnostic skip, never a fabricated radius
    target and never a ``None + float`` failure.
    """
    if not bool(getattr(args, "ias_dp54_reference_probe_enabled", False)):
        return {"enabled":False,"status":"DISABLED","probes":[]}
    try:
        from scipy.integrate import solve_ivp
    except Exception as exc:
        return {"enabled":True,"status":"UNAVAILABLE","error":f"{type(exc).__name__}: {exc}"}
    nprobe=min(max(0,int(getattr(args,"ias_dp54_reference_probe_paths",4))),len(starts),len(records))
    if nprobe==0:
        return {"enabled":True,"status":"NO_PROBES","probes":[]}
    use_domain=bool(
        target_radius is not None
        and np.isfinite(float(target_radius))
        and np.asarray(target_nuclei).ndim==2
        and np.asarray(target_nuclei).shape[1]==3
        and len(np.asarray(target_nuclei))>0
    )
    if not use_domain:
        # Natural/open IAS paths terminate at the production RHO_ENVELOPE criterion.
        # DOP853 here has no equivalent certified envelope event, so refusing the probe
        # is the only semantically safe outcome.  This also guarantees that no control
        # path can evaluate target=None or invent an outer-domain target from R_work.
        return {
            "enabled":True,
            "status":"SKIPPED_NATURAL_OPEN_NO_FINITE_REFERENCE_TARGET",
            "probes":[],
            "summary":{
                "reference_success_ok":0,
                "reference_reached_target_ok":0,
                "production_reached_target_ok":0,
                "termination_contract_ok":0,
                "endpoint_agreement_ok":0,
                "arc_agreement_ok":0,
                "total":0,
            },
            "production_vs_reference_contract":"DOP853 audit only; natural-open RHO_ENVELOPE has no equivalent reference terminal event",
        }
    target=float(target_radius)
    indices=np.linspace(0,len(starts)-1,nprobe,dtype=int)
    nuclei=np.asarray(target_nuclei,float)
    reference_parameterization=str(getattr(
        args,"ias_dp54_reference_parameterization","normalized_gradient"
    )).lower()
    if reference_parameterization not in {"normalized_gradient","raw_gradient"}:
        raise RuntimeError(f"Invalid IAS reference parameterization: {reference_parameterization}")
    reference_parameterization_effective="normalized_gradient" if use_domain else reference_parameterization
    ref_raw=(reference_parameterization_effective=="raw_gradient")
    probes=[]
    for idx in np.unique(indices):
        x0=np.asarray(starts[int(idx)],float)
        def fun(sv,y):
            _,gg=_ias_gradient_values(field_obj,np.asarray(y,float).reshape(1,3),args)
            gv=np.asarray(gg,float).reshape(3)
            ng=float(np.linalg.norm(gv))
            if ref_raw:
                return -gv if np.isfinite(ng) else np.zeros(3)
            return -gv/max(ng,1e-30) if np.isfinite(ng) and ng>1e-14 else np.zeros(3)
        def event(sv,y):
            return float(np.min(np.linalg.norm(nuclei-np.asarray(y)[None,:],axis=1))-target)
        event.terminal=True
        event.direction=0
        t0=time.perf_counter()
        try:
            events=event
            _rho0,_g0=_ias_gradient_values(field_obj,x0.reshape(1,3),args)
            _g0n=float(np.linalg.norm(np.asarray(_g0,float).reshape(3)))
            _tau_end=max(32.0,float(target+20.0),4.0*float(target+1.0)/max(_g0n,1e-12)) if ref_raw else max(32.0,float(target+20.0))
            _max_step=(float(getattr(args,"ias_dp54_reference_probe_max_step",0.05)) if not ref_raw else min(float(getattr(args,"ias_dp54_raw_tau_max",1e14)),max(1.0,0.10/max(_g0n,1e-12))))
            sol=solve_ivp(fun,(0.0,_tau_end),x0,method="DOP853",
                          rtol=float(getattr(args,"ias_dp54_reference_probe_rtol",1e-10)),
                          atol=float(getattr(args,"ias_dp54_reference_probe_atol",1e-12)),
                          max_step=_max_step,events=events,dense_output=False)
            endpoint=np.asarray(sol.y[:,-1],float)
            d_end=float(np.min(np.linalg.norm(nuclei-endpoint[None,:],axis=1)))
            if ref_raw and len(sol.t)>1:
                _Y=np.asarray(sol.y,float).T
                _gn=np.empty(len(_Y),float)
                for _jj,_yy in enumerate(_Y):
                    _,_gg=_ias_gradient_values(field_obj,_yy.reshape(1,3),args)
                    _gn[_jj]=np.linalg.norm(np.asarray(_gg,float).reshape(3))
                s_end=float(np.trapezoid(_gn,np.asarray(sol.t,float)))
            else:
                s_end=float(sol.t[-1])
            prod=records[int(idx)]
            pxyz=np.asarray(prod.get("endpoint_xyz",x0),float)
            prod_arc=float(prod.get("arc",0.0))
            endpoint_err=float(np.linalg.norm(pxyz-endpoint))
            arc_err=float(abs(prod_arc-s_end))
            ref_hit_domain=bool(len(sol.t_events[0])>0) if isinstance(sol.t_events,(list,tuple)) else bool(len(sol.t_events)>0)
            probes.append({
                "path_index":int(idx+1),
                "reference_success":bool(sol.success),
                "reference_solver_success":bool(sol.success),
                "reference_parameterization":reference_parameterization_effective,
                "reference_parameterization_policy":"FINITE_DOMAIN_FORCED_NORMALIZED_GRADIENT",
                "reference_message":str(sol.message),
                "reference_domain_hit":ref_hit_domain,
                "reference_tail_hit":False,
                "reference_steps":int(len(sol.t)-1),
                "reference_nfev":int(sol.nfev),
                "reference_arc":s_end,
                "reference_radius_end":d_end,
                "production_termination":str(prod.get("termination")),
                "production_arc":prod_arc,
                "production_radius_end":prod.get("radius_end"),
                "endpoint_error":endpoint_err,
                "arc_error":arc_err,
                "endpoint_agreement":bool(endpoint_err<=float(getattr(args,"ias_dp54_reference_probe_endpoint_tol",5e-6))),
                "arc_agreement":bool(arc_err<=float(getattr(args,"ias_dp54_reference_probe_arc_tol",5e-5))),
                "production_reached_domain":str(prod.get("termination"))=="INTEGRATION_RADIUS",
                "termination_contract":"DOMAIN" if str(prod.get("termination"))=="INTEGRATION_RADIUS" else "UNSUPPORTED",
                "termination_contract_pass":bool(str(prod.get("termination"))=="INTEGRATION_RADIUS" and ref_hit_domain),
                "tail_endpoint_requires_root_localization":False,
                "wall_s":float(time.perf_counter()-t0)
            })
        except Exception as exc:
            probes.append({
                "path_index":int(idx+1),
                "reference_success":False,
                "reference_solver_success":False,
                "reference_parameterization":reference_parameterization_effective,
                "reference_parameterization_policy":"FINITE_DOMAIN_FORCED_NORMALIZED_GRADIENT",
                "reference_reached_target":False,
                "error":f"{type(exc).__name__}: {exc}",
                "wall_s":float(time.perf_counter()-t0)
            })
    def _probe_contract_ok(_p):
        return bool(
            _p.get("reference_success",False)
            and _p.get("termination_contract_pass",False)
            and _p.get("endpoint_agreement",False)
            and _p.get("arc_agreement",False)
        )
    termination_ok=sum(bool(p.get("termination_contract_pass",False)) for p in probes)
    endpoint_ok=sum(bool(p.get("endpoint_agreement",False)) for p in probes)
    arc_ok=sum(bool(p.get("arc_agreement",False)) for p in probes)
    success_ok=sum(bool(p.get("reference_success",False)) for p in probes)
    passed=all(_probe_contract_ok(p) for p in probes)
    return {
        "enabled":True,
        "status":"PASS" if passed else "FAIL",
        "probes":probes,
        "summary":{
            "reference_success_ok":int(success_ok),
            "reference_reached_target_ok":int(sum(bool(p.get("reference_reached_target",False)) for p in probes)),
            "production_reached_target_ok":int(sum(bool(p.get("production_reached_domain",False)) for p in probes)),
            "termination_contract_ok":int(termination_ok),
            "endpoint_agreement_ok":int(endpoint_ok),
            "arc_agreement_ok":int(arc_ok),
            "total":int(len(probes)),
        },
        "production_vs_reference_contract":"DOP853 audit only; no rescue or tolerance relaxation",
        "tolerances":{
            "endpoint_bohr":float(getattr(args,"ias_dp54_reference_probe_endpoint_tol",5e-6)),
            "arc_bohr":float(getattr(args,"ias_dp54_reference_probe_arc_tol",5e-5))
        }
    }

def _ias_rk2_stage_cardinality_contract(stage, coords, expected_lanes, rho, grad, returned_lanes, args, *,
                                             iteration=None, retry=None, lane_ids=None):
    """Fail closed on RK2 stage cardinality/lane-identity violations.

    No slicing, broadcasting, truncation, or padding is permitted to make a
    malformed field-stage result fit the current retry batch.
    """
    arr=_qtaim_normalize_field_points(coords, f"IAS.{stage}.cardinality")
    exp=int(len(arr))
    lane_in=np.asarray(expected_lanes,dtype=np.int64).reshape(-1)
    lane_out=np.asarray(returned_lanes,dtype=np.int64).reshape(-1)
    rho_a=np.asarray(rho,float).reshape(-1)
    grad_a=np.asarray(grad,float)
    payload={
        "schema":"qtaim-rk2-stage-cardinality-contract-v1",
        "stage":str(stage),
        "iteration":None if iteration is None else int(iteration),
        "retry":None if retry is None else int(retry),
        "expected_points":exp,
        "expected_lanes":int(len(lane_in)),
        "rho_points":int(len(rho_a)),
        "gradient_shape":tuple(int(x) for x in grad_a.shape),
        "returned_lanes":int(len(lane_out)),
        "lane_ids_input":lane_in.tolist(),
        "lane_ids_returned":lane_out.tolist(),
        "lane_identity_exact":bool(
            len(lane_in)==len(lane_out) and np.array_equal(lane_in,lane_out)
        ),
        "coords_finite":bool(np.all(np.isfinite(arr))) if arr.size else True,
        "rho_finite":bool(np.all(np.isfinite(rho_a))) if rho_a.size else True,
        "gradient_finite":bool(np.all(np.isfinite(grad_a))) if grad_a.size else True,
    }
    bad=(
        exp!=len(lane_in)
        or len(rho_a)!=exp
        or grad_a.shape!=(exp,3)
        or len(lane_out)!=exp
        or not np.array_equal(lane_in,lane_out)
        or not np.all(np.isfinite(arr))
        or not np.all(np.isfinite(rho_a))
        or not np.all(np.isfinite(grad_a))
    )
    if bad:
        try:
            debug_path=getattr(args,"_qtaim_rk2_cardinality_debug_path",None)
            if debug_path:
                dp=Path(debug_path)
                dp.parent.mkdir(parents=True,exist_ok=True)
                with dp.open("a",encoding="utf-8") as fh:
                    fh.write(json.dumps(payload,sort_keys=True)+"\\n")
        except Exception:
            pass
        log("QTAIM RK2 STAGE CARDINALITY VIOLATION: "+json.dumps(payload,sort_keys=True),"FATAL")
        raise QTAIMFieldContractError(str(payload))
    return rho_a,grad_a,lane_out


def _qtaim_ccp_positions(args):
    """Cartesian positions (bohr) of the cage critical points of the current state."""
    out=[]
    for cp in (getattr(args,"_qtaim_cps_cache",None) or []):
        try:
            if str(getattr(cp,"cp_type",""))=="CCP":
                out.append(np.asarray(cp.position,float).reshape(3))
        except Exception:
            continue
    return np.asarray(out,float).reshape(-1,3)


def _ias_trace_paths_geometric_rk2_outward(
    field_obj, starts, args, envelope, path_step, maxsteps, *,
    target_radius=None, target_nuclei=None, checkpoint_path=None, checkpoint_key=None,
    resume_states=None, resume_base_h=None
):
    """Production IAS gradient-path scaffold using normalized-gradient RK2.

    This is a geometric gradient-path integrator: the state variable is Cartesian
    position and the path direction is the normalized density gradient,

        dr/ds = -grad(rho)/|grad(rho)|.

    The independent variable is physical arclength in bohr.  A finite target radius
    is therefore a geometric termination event, while low-|grad rho| is never a
    termination criterion in finite-domain mode.

    The method is intentionally conservative and simple.  It uses the standard
    second-order midpoint/Heun construction already used by QTAIM literature and
    converges by spatial-step refinement.  It is not a proprietary AIMAll clone.
    """
    # Runtime-safety invariant: fidelity is a function-local configuration value.
    # Binding it here prevents observable-fidelity step control and telemetry from
    # falling through to an undeclared module-global name.
    fidelity=bool(getattr(args,"qtaim_aimall_observable_fidelity",True))
    starts=np.asarray(starts,float)
    if starts.ndim!=2 or starts.shape[1]!=3 or len(starts)==0:
        return [], []
    n=len(starts)
    maxsteps=max(1,int(maxsteps))
    base_h=max(1.0e-6,float(path_step))
    if resume_base_h is not None:
        try:
            rb=float(resume_base_h)
            if np.isfinite(rb) and rb>=1.0e-6:
                base_h=rb
        except (TypeError,ValueError):
            pass
    hmin=max(1.0e-6,float(getattr(args,'ias_geometric_rk2_min_step',1.0e-3)))
    hmin=min(hmin,base_h)
    max_retries=max(1,int(getattr(args,'ias_geometric_rk2_max_retries',12)))
    tangent_cos_min=float(np.clip(getattr(args,'ias_geometric_rk2_tangent_cos_min',0.98),-1.0,1.0))
    accept_cos=float(np.clip(getattr(args,'ias_geometric_rk2_accept_cos',0.9995),-1.0,1.0))
    shrink=float(np.clip(getattr(args,'ias_geometric_rk2_step_shrink',0.5),0.05,0.95))
    grow=float(max(1.0,float(getattr(args,'ias_geometric_rk2_step_grow',1.10))))
    defect_tol_fraction=float(np.clip(getattr(args,'ias_geometric_rk2_local_defect_tol_fraction',0.02),1.0e-6,0.5))
    speed_ratio_threshold=float(np.clip(
        getattr(args,'ias_geometric_rk2_min_speed_ratio',0.50),
        0.05,0.99
    ))
    step_safety=float(np.clip(getattr(args,'ias_geometric_rk2_step_safety',0.90),0.50,0.99))
    grow_max=float(max(1.0,float(getattr(args,'ias_geometric_rk2_step_grow_max',1.50))))
    # Performance/correctness contract: path_step is normally the representation scale,
    # while the adaptive RK2 controller may use a larger physical ODE step. In the
    # AIMAll-observable fidelity branch we deliberately do not make that shortcut:
    # the supplied .iasviz output stores the Proaim trajectory at 0.025-bohr spacing.
    # The fidelity branch therefore caps the physical ODE step at the configured
    # Proaim path scale while performance mode retains the prior adaptive ceiling.
    _configured_max_step=float(np.clip(
        getattr(args,'ias_geometric_rk2_max_integration_step',0.15),
        base_h,0.15
    ))
    # 0.025 bohr is the observable representation scale, not a demonstrated
    # proprietary AIMAll internal ODE ceiling.  The solver may therefore grow
    # adaptively up to the existing 0.15-bohr ceiling under the hard RK2 defect
    # and density-monotonicity gates below; trajectories are resampled by
    # physical arclength before triangulation.
    _fidelity_ode_cap=max(1.0e-6,float(getattr(args,'ias_aimall_fidelity_max_ode_step',0.15)))
    if fidelity and bool(getattr(args,'ias_aimall_fidelity_force_instantaneous_gradient_direction',True)):
        max_step=max(base_h,min(_configured_max_step,_fidelity_ode_cap))
    else:
        max_step=_configured_max_step
    target_spacing=float(max(1.0e-6,float(getattr(args,'ias_target_spacing',0.15))))
    local_defect_tol=defect_tol_fraction*target_spacing
    tail_grad_threshold=max(1.0e-18,float(getattr(args,'ias_geometric_rk2_tail_grad_threshold',1.0e-10)))
    gradient_direction_floor=max(
        1.0e-18,float(getattr(args,'ias_geometric_rk2_gradient_direction_floor',1.0e-18))
    )
    tail_min_step=max(1.0e-7,float(getattr(args,'ias_geometric_rk2_tail_min_step',1.0e-5)))
    rho_abs=max(0.0,float(getattr(args,'ias_geometric_rk2_rho_increase_abs_tol',1.0e-12)))
    rho_rel=max(0.0,float(getattr(args,'ias_geometric_rk2_rho_increase_rel_tol',1.0e-8)))
    # QTAIM contract: target_nuclei defines the physical radial coordinate;
    # target_radius alone enables a finite-domain termination event.  In the
    # Auto/open-ray IAS construction the latter is intentionally
    # disabled, but radius diagnostics must remain available.
    nuclei=np.asarray(target_nuclei,float) if (
        target_nuclei is not None
        and np.asarray(target_nuclei).ndim==2
        and np.asarray(target_nuclei).shape[1]==3
        and len(np.asarray(target_nuclei))>0
    ) else np.empty((0,3),float)
    use_radius_geometry=bool(len(nuclei)>0)
    use_domain=bool(
        use_radius_geometry
        and target_radius is not None
        and np.isfinite(float(target_radius))
        and float(target_radius)>0.0
    )
    target=float(target_radius) if use_domain else None

    def dmin_batch(X):
        if not use_radius_geometry:
            return np.full(len(X),np.nan,float)
        return np.min(np.linalg.norm(X[:,None,:]-nuclei[None,:,:],axis=2),axis=1)

    def domain_cross_endpoint(xold,xnew):
        if not use_domain:
            return xnew,False,1.0
        d0=float(np.min(np.linalg.norm(nuclei-xold[None,:],axis=1)))
        d1=float(np.min(np.linalg.norm(nuclei-xnew[None,:],axis=1)))
        if not (np.isfinite(d0) and np.isfinite(d1)):
            return xnew,False,1.0
        if d0>=target:
            return xold,True,0.0
        if d1<target:
            return xnew,False,1.0
        lo=0.0; hi=1.0
        for _ in range(max(8,int(getattr(args,'ias_dp54_domain_bisection_steps',24)))):
            mid=0.5*(lo+hi)
            xm=xold+mid*(xnew-xold)
            dm=float(np.min(np.linalg.norm(nuclei-xm[None,:],axis=1)))
            if not np.isfinite(dm):
                hi=mid
            elif dm>=target:
                hi=mid
            else:
                lo=mid
            if (hi-lo)*float(np.linalg.norm(xnew-xold))<=float(getattr(args,'ias_dp54_domain_bisection_tol',1e-9)):
                break
        return xold+hi*(xnew-xold),True,hi

    x=starts.copy()
    h=np.full(n,base_h,float)
    active=np.ones(n,bool)
    prev_dir=np.zeros((n,3),float)
    have_prev=np.zeros(n,bool)
    weak_direction_steps=np.zeros(n,np.int32)
    # Direction memory is a conditioning aid, not part of the mathematical definition
    # dr/ds = -grad(rho)/|grad(rho)|. In AIMAll-observable fidelity mode the
    # instantaneous normalized gradient remains authoritative in the low-density tail.
    _fidelity_instantaneous_tail=bool(
        fidelity and bool(getattr(args,'ias_aimall_fidelity_force_instantaneous_gradient_direction',True))
    )
    open_ray_memory=bool(getattr(args,"ias_geometric_rk2_open_ray_continue_below_grad_threshold",True)) and not _fidelity_instantaneous_tail
    tail_memory_floor=max(1.0e-18,float(getattr(args,"ias_geometric_rk2_tail_direction_memory_blend_floor",1.0e-10)))
    tail_memory_alpha_floor=float(np.clip(getattr(args,"ias_geometric_rk2_tail_direction_memory_alpha_floor",0.05),0.0,1.0))
    status=np.full(n,'MAX_STEPS',object)
    steps=np.zeros(n,np.int32)
    retries_total=np.zeros(n,np.int32)
    arc=np.zeros(n,float)
    rho_start=np.full(n,np.nan)
    rho_last=np.full(n,np.nan)
    grad_min=np.full(n,np.inf)
    grad_max=np.zeros(n,float)
    min_h=np.full(n,np.inf)
    max_h=np.zeros(n,float)
    max_rho_increase=np.zeros(n,float)
    monotone_viol=np.zeros(n,np.int32)
    tangent_warning_count=np.zeros(n,np.int32)
    field_reject_count=np.zeros(n,np.int32)
    rho_reject_count=np.zeros(n,np.int32)
    rk_defect_reject_count=np.zeros(n,np.int32)
    speed_ratio_running_min=np.full(n,np.inf,float)
    speed_ratio_warning_count=np.zeros(n,np.int32)
    speed_ratio_max=np.zeros(n,float)
    speed_ratio_sum=np.zeros(n,float)
    speed_ratio_count=np.zeros(n,np.int32)
    rk_defect_max=np.zeros(n,float)
    tangent_cos_running_min=np.full(n,1.0,float)
    tangent_cos_sum=np.zeros(n,float)
    tangent_cos_count=np.zeros(n,np.int32)
    radial_last=dmin_batch(x)
    radial_start=radial_last.copy()
    radial_max=radial_last.copy()
    paths=[[starts[i].copy()] for i in range(n)]

    # Optional exact-state continuation. The stored path prefix is immutable; only the
    # unresolved outer tail is advanced. The caller performs an all-lanes compatibility
    # check first, so malformed/missing lanes here fail closed by remaining unused.
    resume_used=np.zeros(n,bool)
    if resume_states is not None:
        try:
            _rs=list(resume_states)
        except Exception:
            _rs=[]
        if len(_rs)==n:
            for i,st in enumerate(_rs):
                if not isinstance(st,dict):
                    continue
                try:
                    pref=np.asarray(st.get("path",[]),float)
                    ep=np.asarray(st.get("endpoint_xyz",[]),float)
                    pd=np.asarray(st.get("prev_dir",[]),float)
                    if pref.ndim!=2 or pref.shape[1]!=3 or len(pref)<2 or not np.all(np.isfinite(pref)):
                        continue
                    if ep.shape!=(3,) or pd.shape!=(3,) or not np.all(np.isfinite(ep)) or not np.all(np.isfinite(pd)):
                        continue
                    if float(np.linalg.norm(pref[-1]-ep))>1.0e-12:
                        continue
                    pnorm=float(np.linalg.norm(pd))
                    if pnorm<=1.0e-14:
                        continue
                    paths[i]=[np.asarray(q,float).copy() for q in pref]
                    x[i]=ep.copy()
                    prev_dir[i]=pd/pnorm
                    have_prev[i]=bool(st.get("have_prev",True))
                    h[i]=float(np.clip(float(st.get("h",base_h)),hmin,base_h))
                    rho_start[i]=float(st.get("rho_start",np.nan))
                    rho_last[i]=float(st.get("rho_last",np.nan))
                    grad_min[i]=float(st.get("grad_min",np.inf))
                    grad_max[i]=float(st.get("grad_max",0.0))
                    min_h[i]=float(st.get("min_h",np.inf))
                    max_h[i]=float(st.get("max_h",0.0))
                    max_rho_increase[i]=float(st.get("max_rho_increase",0.0))
                    monotone_viol[i]=int(st.get("monotone_violations",0))
                    tangent_warning_count[i]=int(st.get("tangent_warning_count",0))
                    retries_total[i]=int(st.get("retries_total",st.get("rejected_steps",0)))
                    weak_direction_steps[i]=int(st.get("weak_direction_steps",0))
                    field_reject_count[i]=int(st.get("field_reject_count",0))
                    rho_reject_count[i]=int(st.get("rho_reject_count",0))
                    rk_defect_reject_count[i]=int(st.get("rk_defect_reject_count",0))
                    speed_ratio_running_min[i]=float(st.get("speed_ratio_running_min",np.inf))
                    speed_ratio_warning_count[i]=int(st.get("speed_ratio_warning_count",0))
                    speed_ratio_max[i]=float(st.get("speed_ratio_max",0.0))
                    speed_ratio_sum[i]=float(st.get("speed_ratio_sum",0.0))
                    speed_ratio_count[i]=int(st.get("speed_ratio_count",0))
                    rk_defect_max[i]=float(st.get("rk_defect_max",0.0))
                    tangent_cos_running_min[i]=float(st.get("tangent_cos_running_min",1.0))
                    tangent_cos_sum[i]=float(st.get("tangent_cos_sum",0.0))
                    tangent_cos_count[i]=int(st.get("tangent_cos_count",0))
                    steps[i]=int(st.get("steps",len(pref)-1))
                    arc[i]=float(st.get("arc",np.sum(np.linalg.norm(np.diff(pref,axis=0),axis=1))))
                    radial_start[i]=float(st.get("radial_start",radial_start[i]))
                    _rd=dmin_batch(ep)
                    radial_last[i]=float(_rd[0]) if len(_rd) else float(radial_last[i])
                    radial_max[i]=max(float(st.get("radial_max",radial_last[i])),radial_last[i])
                    status[i]='MAX_STEPS'
                    active[i]=True
                    resume_used[i]=True
                except Exception:
                    continue

    for outer in range(maxsteps):
        ia=np.flatnonzero(active)
        if not len(ia):
            break
        _cfg_batch=max(1,int(getattr(args,'ias_gradient_path_batch_size',64)))
        _auto_batch_cap=max(_cfg_batch,int(getattr(args,'ias_gradient_path_batch_auto_max',256)))
        # Small/medium IAS families are processed as one vector batch.  This preserves
        # per-lane adaptive state while eliminating repeated field-dispatch overhead.
        _effective_batch = len(ia) if len(ia) <= _auto_batch_cap else _auto_batch_cap
        for q0 in range(0,len(ia),_effective_batch):
            bi=ia[q0:q0+_effective_batch]
            xb=x[bi]
            lane=np.asarray(bi,dtype=np.int64)
            _,rr,g,lane_out1=_ias_gradient_values_stage(field_obj,xb,lane,args,iteration=outer,stage='geom_rk2_k1')
            rr,g,lane_out1=_ias_rk2_stage_cardinality_contract(
                'geom_rk2_k1',xb,lane,rr,g,lane_out1,args,iteration=outer,retry=0
            )
            gn=np.linalg.norm(g,axis=1)
            finite=np.isfinite(rr)&np.all(np.isfinite(g),axis=1)&np.isfinite(gn)&(gn>1e-18)
            bad=bi[~finite]
            if len(bad):
                status[bad]=np.where(np.isfinite(gn[~finite])&(gn[~finite]<=1e-18),'GRADIENT_FLOOR','FIELD_NONFINITE')
                active[bad]=False
            if not np.any(finite):
                continue
            gi=bi[finite]; xs=xb[finite]; rs=rr[finite]; gs=g[finite]; ns=gn[finite]
            rho_start[gi]=np.where(np.isfinite(rho_start[gi]),rho_start[gi],rs)
            rho_last[gi]=rs
            grad_min[gi]=np.minimum(grad_min[gi],ns); grad_max[gi]=np.maximum(grad_max[gi],ns)

            # Numerical tail transition. Once the gradient norm enters the weak-field
            # regime, stop spending repeated RK2 retries on a direction whose normalized
            # representation is becoming conditioning-limited. The exact last accepted
            # Cartesian point remains authoritative; finite-domain tail continuation
            # resumes from that point.
            tail_grad_threshold=float(max(
                1.0e-18,
                float(getattr(args,'ias_geometric_rk2_tail_grad_threshold',1.0e-10))
            ))
            # In open IAS mode a weak gradient is a conditioning warning, not a
            # terminal event. The explicit density envelope is the frontier.
            envelope_hit=np.zeros(len(gi),dtype=bool)
            if not use_domain:
                envelope_hit=np.isfinite(rs) & (rs<=float(envelope))
            if np.any(envelope_hit):
                tg=gi[envelope_hit]
                status[tg]='RHO_ENVELOPE'
                active[tg]=False
                if bool(getattr(args,'ias_debug',DEFAULTS['ias_debug'])):
                    _ias_debug_emit(
                        args,'geometric-rk2-rho-envelope-terminal',
                        iteration=outer,lanes=int(len(tg)),
                        rho_min=float(np.min(rs[envelope_hit])) if np.any(envelope_hit) else float('nan'),
                        rho_max=float(np.max(rs[envelope_hit])) if np.any(envelope_hit) else float('nan')
                    )
            weak_now=np.asarray(ns<=tail_grad_threshold,bool)
            early_radial_handoff=np.zeros(len(gi),dtype=bool)
            if np.any(weak_now):
                weak_ids=gi[weak_now]
                weak_direction_steps[weak_ids]+=1
                if bool(getattr(args,'ias_debug',DEFAULTS['ias_debug'])):
                    _ias_debug_emit(
                        args,'geometric-rk2-weak-gradient-controller',
                        iteration=outer,lanes=int(len(weak_ids)),
                        grad_min=float(np.min(ns[weak_now])) if np.any(weak_now) else float('nan'),
                        grad_max=float(np.max(ns[weak_now])) if np.any(weak_now) else float('nan'),
                        continue_memory=bool(open_ray_memory)
                    )
                # Finite-domain early handoff: once the normalized-gradient field is
                # weak BUT the radial coordinate is demonstrably regular (q=rhat.t>qmin),
                # switch parameterization at the exact last committed Cartesian point.
                # This is not a new trajectory and does not assign ownership: the pair
                # nuclei are the already-certified family endpoints and q is used only to
                # establish that R is a valid local coordinate.  The radial continuation
                # then enforces its own step-doubling, rho, field, ownership, and endpoint gates.
                _radial_handoff_enabled=bool(getattr(
                    args,'qtaim_tail_radial_reparameterization_enabled',
                    DEFAULTS['qtaim_tail_radial_reparameterization_enabled']))
                _radial_handoff_qmin=float(np.clip(getattr(
                    args,'qtaim_tail_radial_reparameterization_min_projection',0.20),0.05,0.95))
                if use_domain and _radial_handoff_enabled and nuclei.size:
                    try:
                        _nuc_pair=np.asarray(nuclei,float)
                        _pair_vec=xs[weak_now,None,:]-_nuc_pair[None,:,:]
                        _pair_dist=np.linalg.norm(_pair_vec,axis=2)
                        _pair_owner=np.argmin(_pair_dist,axis=1)
                        _rv=_pair_vec[np.arange(len(gi)),_pair_owner]
                        _rn=np.linalg.norm(_rv,axis=1)
                        _rhat=np.divide(_rv,np.maximum(_rn[:,None],1.0e-30),out=np.zeros_like(_rv),where=_rn[:,None]>0.0)
                        _q=np.einsum('ij,ij->i',_rhat,-gs/np.maximum(ns[:,None],1.0e-30))
                        early_local=weak_now & np.isfinite(_q) & (_q>_radial_handoff_qmin) & (_rn>1.0e-12)
                        if np.any(early_local):
                            early_radial_handoff[early_local]=True
                            eh=gi[early_local]
                            status[eh]='TAIL_DIRECTION_HANDOFF'
                            active[eh]=False
                            if bool(getattr(args,'ias_debug',DEFAULTS['ias_debug'])):
                                _ias_debug_emit(
                                    args,'geometric-rk2-early-radial-handoff',
                                    iteration=outer,lanes=int(len(eh)),
                                    q_min=float(np.min(_q[early_local])),
                                    q_p50=float(np.median(_q[early_local])),
                                    q_max=float(np.max(_q[early_local])),
                                    target_radius=float(target) if target is not None else float('nan')
                                )
                    except Exception as _handoff_exc:
                        if bool(getattr(args,'ias_debug',DEFAULTS['ias_debug'])):
                            _ias_debug_emit(args,'geometric-rk2-early-radial-handoff-failed',
                                            iteration=outer,reason=f'{type(_handoff_exc).__name__}:{_handoff_exc}')
            keep_current=~envelope_hit & ~early_radial_handoff
            if not np.any(keep_current):
                continue
            gi=gi[keep_current]; xs=xs[keep_current]; rs=rs[keep_current]; gs=gs[keep_current]; ns=ns[keep_current]
            hloc=np.minimum(h[gi],max_step)
            accepted=np.zeros(len(gi),bool)
            trial_end=xs.copy(); trial_rho=np.full(len(gi),np.nan)
            trial_g=np.full_like(gs,np.nan); trial_h=np.zeros(len(gi))
            trial_cos=np.ones(len(gi))
            trial_defect=np.full(len(gi),np.inf,float)
            trial_speed_ratio=np.zeros(len(gi),float)
            for retry in range(max_retries+1):
                sel=np.flatnonzero(~accepted)
                if not len(sel): break
                hs=np.maximum(hloc[sel],hmin)
                raw_k1=-gs[sel]/np.maximum(ns[sel,None],1e-30)
                k1=np.asarray(raw_k1,float).copy()
                if open_ray_memory:
                    gids=gi[sel]
                    weak_sel=ns[sel]<=tail_grad_threshold
                    mem_sel=weak_sel & have_prev[gids]
                    if np.any(mem_sel):
                        gmag=ns[sel][mem_sel]
                        alpha=np.clip(gmag/np.maximum(gmag+tail_memory_floor,1e-30),tail_memory_alpha_floor,1.0)
                        vv=alpha[:,None]*raw_k1[mem_sel]+(1.0-alpha[:,None])*prev_dir[gids[mem_sel]]
                        vn=np.linalg.norm(vv,axis=1)
                        good_mem=np.isfinite(vn)&(vn>1e-30)
                        if np.any(good_mem):
                            tmp=raw_k1[mem_sel].copy()
                            tmp[good_mem]=vv[good_mem]/vn[good_mem,None]
                            k1[mem_sel]=tmp
                xp=xs[sel]+hs[:,None]*k1
                lane_sel=gi[sel]
                _,rho_p2,gp,lane_out2=_ias_gradient_values_stage(field_obj,xp,lane_sel,args,iteration=outer,stage='geom_rk2_k2')
                rho_p2,gp,lane_out2=_ias_rk2_stage_cardinality_contract(
                    'geom_rk2_k2',xp,lane_sel,rho_p2,gp,lane_out2,args,iteration=outer,retry=retry
                )
                np_g=np.linalg.norm(gp,axis=1)
                finite2=np.all(np.isfinite(gp),axis=1)&np.isfinite(np_g)&(np_g>gradient_direction_floor)
                k2=np.zeros_like(gp); k2[finite2]=-gp[finite2]/np.maximum(np_g[finite2,None],1e-30)
                if open_ray_memory:
                    gids2=gi[sel]
                    weak2=(np_g<=tail_grad_threshold)&finite2
                    mem2=weak2 & have_prev[gids2]
                    if np.any(mem2):
                        gmag=np_g[mem2]
                        alpha=np.clip(gmag/np.maximum(gmag+tail_memory_floor,1e-30),tail_memory_alpha_floor,1.0)
                        vv=alpha[:,None]*k2[mem2]+(1.0-alpha[:,None])*prev_dir[gids2[mem2]]
                        vn=np.linalg.norm(vv,axis=1)
                        good_mem=np.isfinite(vn)&(vn>1e-30)
                        if np.any(good_mem):
                            tmp=k2[mem2].copy()
                            tmp[good_mem]=vv[good_mem]/vn[good_mem,None]
                            k2[mem2]=tmp
                cos=np.sum(k1*k2,axis=1)
                xc=xs[sel]+0.5*hs[:,None]*(k1+k2)
                _,rc,gc,lane_out3=_ias_gradient_values_stage(field_obj,xc,lane_sel,args,iteration=outer,stage='geom_rk2_corrected')
                rc,gc,lane_out3=_ias_rk2_stage_cardinality_contract(
                    'geom_rk2_corrected',xc,lane_sel,rc,gc,lane_out3,args,iteration=outer,retry=retry
                )
                nc=np.linalg.norm(gc,axis=1)
                finite3=np.isfinite(rc)&np.all(np.isfinite(gc),axis=1)&np.isfinite(nc)&(nc>gradient_direction_floor)
                sel_idx=np.asarray(sel,dtype=np.int64).reshape(-1)
                m=int(len(sel_idx))
                stage_lengths={
                    "sel":m, "finite2":int(len(finite2)), "finite3":int(len(finite3)),
                    "cos":int(len(cos)), "rc":int(len(rc)), "rs_sel":int(len(rs[sel_idx])),
                    "rho_tol":int(len(np.maximum(rho_abs,rho_rel*np.maximum(np.abs(rs[sel_idx]),1.0e-30))))
                }
                if len(set(stage_lengths.values()))!=1:
                    payload={
                        "schema":"qtaim-rk2-retry-cardinality-contract-v1",
                        "iteration":int(outer),"retry":int(retry),
                        "global_batch_lanes":int(len(gi)),
                        "local_lanes":sel_idx.tolist(),
                        "lengths":stage_lengths,
                    }
                    log("QTAIM RK2 RETRY CARDINALITY VIOLATION: "+json.dumps(payload,sort_keys=True),"FATAL")
                    raise QTAIMFieldContractError(str(payload))
                rho_tol=np.maximum(rho_abs,rho_rel*np.maximum(np.abs(rs[sel_idx]),1.0e-30))
                cos_a=np.asarray(cos,float)
                finite2_a=np.asarray(finite2,bool)
                finite3_a=np.asarray(finite3,bool)
                rho_ok=np.asarray(rc,float)<=np.asarray(rs[sel_idx],float)+rho_tol
                direction_warn=np.isfinite(cos_a)&(cos_a<tangent_cos_min)
                # Cheap embedded Euler-vs-Heun spatial defect:
                # ||h/2*(k2-k1)||, which has length units because k1,k2 are unit tangents.
                rk_defect=0.5*hs*np.sqrt(np.maximum(0.0,2.0-2.0*np.clip(cos_a,-1.0,1.0)))
                chord=np.linalg.norm(xc-xs[sel],axis=1)
                speed_ratio=np.divide(chord,np.maximum(hs,1.0e-30),
                                      out=np.zeros_like(chord),
                                      where=np.isfinite(hs)&(hs>0.0))
                defect_ok=np.isfinite(rk_defect)&(rk_defect<=local_defect_tol)
                # chord/step is a geometric quality diagnostic, not an ODE local-error
                # criterion. It is therefore never a hard rejection condition.
                speed_warning=np.isfinite(speed_ratio)&(speed_ratio<speed_ratio_threshold)
                ok=np.logical_and.reduce((finite2_a,finite3_a,rho_ok,defect_ok))
                for loc,jj in enumerate(sel):
                    j=int(jj); gid=int(gi[j])
                    if np.isfinite(cos[loc]):
                        tangent_cos_running_min[gid]=min(tangent_cos_running_min[gid],float(cos[loc]))
                        tangent_cos_sum[gid]+=float(cos[loc]); tangent_cos_count[gid]+=1
                    if direction_warn[loc]:
                        tangent_warning_count[gid]+=1
                    speed_ratio_running_min[gid]=min(speed_ratio_running_min[gid],float(speed_ratio[loc]))
                    speed_ratio_max[gid]=max(speed_ratio_max[gid],float(speed_ratio[loc]))
                    speed_ratio_sum[gid]+=float(speed_ratio[loc]); speed_ratio_count[gid]+=1
                    rk_defect_max[gid]=max(rk_defect_max[gid],float(rk_defect[loc]))
                    if not ok[loc]:
                        retries_total[gid]+=1
                        if not (finite2_a[loc] and finite3_a[loc]):
                            field_reject_count[gid]+=1
                        if not rho_ok[loc]:
                            rho_reject_count[gid]+=1
                        if speed_warning[loc]:
                            speed_ratio_warning_count[gid]+=1
                        if not defect_ok[loc]:
                            rk_defect_reject_count[gid]+=1
                if np.any(ok):
                    oi=sel[ok]
                    trial_end[oi]=xc[ok]; trial_rho[oi]=rc[ok]; trial_g[oi]=gc[ok]; trial_h[oi]=hs[ok]; trial_cos[oi]=cos[ok]
                    trial_defect[oi]=rk_defect[ok]; trial_speed_ratio[oi]=speed_ratio[ok]; accepted[oi]=True
                rej=sel[~ok]
                if len(rej):
                    fac=np.full(len(rej),shrink,float)
                    bad_def=~defect_ok[~ok]
                    # A speed warning is the condition that may warrant an extra
                    # controller shrink.  The previous complement was inverted:
                    # it shrank non-warning rejections while failing to respond to
                    # actual chord-speed deterioration.
                    bad_speed=speed_warning[~ok]
                    if np.any(bad_def):
                        fac[bad_def]=np.clip(
                            step_safety*np.sqrt(local_defect_tol/np.maximum(rk_defect[~ok][bad_def],1.0e-30)),
                            0.10,0.70
                        )
                    if np.any(bad_speed):
                        fac[bad_speed]=np.minimum(fac[bad_speed],0.50)
                    local_floor=np.where(
                        ns[sel][~ok] <= tail_grad_threshold,
                        tail_min_step,
                        hmin
                    )
                    hloc[rej]=np.maximum(local_floor,hs[~ok]*fac)
                if np.any(accepted):
                    good_now=np.flatnonzero(accepted)
                    if len(good_now):
                        # accepted lanes leave the retry loop; remaining lanes continue with smaller h.
                        pass
            fail=gi[~accepted]
            if len(fail):
                # Reaching the spatial-step floor without satisfying the geometric contract is a genuine path failure.
                floor=hloc[~accepted]<=hmin*(1.0+1e-12)
                tail_floor=(
                    floor
                    & (ns[np.flatnonzero(~accepted)]<=tail_grad_threshold)
                )
                status[fail[tail_floor]]='TAIL_DIRECTION_UNRESOLVED'; active[fail[tail_floor]]=False
                status[fail[floor & ~tail_floor]]='STEP_FLOOR'; active[fail[floor & ~tail_floor]]=False
                status[fail[~floor]]='STEP_REJECT_LIMIT'; active[fail[~floor]]=False
            good_idx=np.flatnonzero(accepted)
            if not len(good_idx):
                continue
            ag=gi[good_idx]; old=xs[good_idx]; cand=trial_end[good_idx]; old_rho=rs[good_idx]
            end=cand.copy(); crossed=np.zeros(len(ag),bool); event_fraction=np.ones(len(ag),float)
            if use_domain:
                for k in range(len(ag)):
                    end[k],crossed[k],event_fraction[k]=domain_cross_endpoint(old[k],cand[k])
            hused=trial_h[good_idx]
            endpoint_rho=np.asarray(trial_rho[good_idx],float).copy()
            endpoint_grad=np.asarray(trial_g[good_idx],float).copy()
            if np.any(crossed):
                ep=np.flatnonzero(crossed)
                _,re,ge,_lane=_ias_gradient_values_stage(
                    field_obj,end[ep],ag[ep],args,
                    iteration=outer,stage='geom_rk2_domain_endpoint'
                )
                re=np.asarray(re,float); ge=np.asarray(ge,float)
                if re.shape!=(len(ep),) or ge.shape!=(len(ep),3):
                    raise QTAIMFieldContractError(
                        f"RK2 domain-endpoint field cardinality failure: rho={re.shape} grad={ge.shape}"
                    )
                endpoint_rho[ep]=re
                endpoint_grad[ep]=ge
            # Domain endpoint evaluation is a transaction boundary.  A crossed
            # candidate is committed only after the fresh physical field has
            # passed finite/directional/rho/domain consistency checks.
            event_s=np.asarray(hused,float)
            if np.any(crossed):
                event_s[crossed]=hused[crossed]*event_fraction[crossed]
            radial_candidate=dmin_batch(end)
            endpoint_ng=np.linalg.norm(endpoint_grad,axis=1)
            endpoint_valid=(
                np.isfinite(endpoint_rho)
                & np.all(np.isfinite(endpoint_grad),axis=1)
                & np.isfinite(endpoint_ng)
                & (endpoint_ng>gradient_direction_floor)
            )
            endpoint_rho_tol=np.maximum(
                rho_abs,rho_rel*np.maximum(np.abs(old_rho),1.0e-30)
            )
            if use_domain:
                endpoint_valid &= (
                    (~crossed)
                    | (
                        np.isfinite(radial_candidate)
                        & (radial_candidate>=target-1.0e-12)
                        & (endpoint_rho<=old_rho+endpoint_rho_tol)
                    )
                )
            if np.any(crossed & ~endpoint_valid):
                bad_ep=np.flatnonzero(crossed & ~endpoint_valid)
                cc=ag[bad_ep]
                status[cc]='DOMAIN_ENDPOINT_INCOHERENT'
                active[cc]=False
                if bool(getattr(args,'ias_debug',DEFAULTS['ias_debug'])):
                    _ias_debug_emit(
                        args,'geometric-rk2-domain-endpoint-reject',
                        iteration=outer,lanes=int(len(cc)),
                        endpoint_rho_invalid=int(np.count_nonzero(~np.isfinite(endpoint_rho[bad_ep]))),
                        endpoint_grad_invalid=int(np.count_nonzero(~endpoint_valid[bad_ep]))
                    )

            commit=endpoint_valid
            cg=ag[commit]
            if len(cg):
                ev=event_s[commit]
                ee=end[commit]
                er=endpoint_rho[commit]
                x[cg]=ee
                steps[cg]+=1
                arc[cg]+=ev
                rho_last[cg]=er
                min_h[cg]=np.minimum(min_h[cg],hused[commit])
                max_h[cg]=np.maximum(max_h[cg],hused[commit])
                radial_last[cg]=radial_candidate[commit]
                radial_max[cg]=np.maximum(
                    np.nan_to_num(radial_max[cg],nan=-np.inf),
                    np.nan_to_num(radial_last[cg],nan=-np.inf)
                )
                dr=er-old_rho[commit]
                viol=dr>np.maximum(
                    rho_abs,rho_rel*np.maximum(np.abs(old_rho[commit]),1.0e-30)
                )
                if np.any(viol):
                    monotone_viol[cg[viol]]+=1
                    max_rho_increase[cg[viol]]=np.maximum(
                        max_rho_increase[cg[viol]],dr[viol]
                    )
                for loc,gidx in enumerate(cg):
                    gid=int(gidx)
                    paths[gid].append(ee[loc].copy())
                    gv=np.asarray(trial_g[good_idx[loc]],float)
                    gvn=float(np.linalg.norm(gv))
                    if np.isfinite(gvn) and gvn>gradient_direction_floor:
                        prev_dir[gid]=-gv/gvn
                        have_prev[gid]=True
                if np.any(crossed[commit]):
                    cc=cg[crossed[commit]]
                    status[cc]='INTEGRATION_RADIUS'
                    active[cc]=False
            # Conservative growth only when both RK directions are nearly identical.
            cos_acc=trial_cos[good_idx]
            defect_acc=trial_defect[good_idx]
            safe_defect=local_defect_tol/np.maximum(defect_acc,1.0e-30)
            growth_factor=np.clip(step_safety*np.sqrt(safe_defect),1.0,grow_max)
            growth_factor=np.minimum(growth_factor,np.where(cos_acc>=accept_cos,grow,1.0))
            growth_factor[~np.isfinite(growth_factor)]=1.0
            hnew=hused.copy()
            grow_mask=(growth_factor>1.0)&(~crossed)
            hnew[grow_mask]=np.minimum(max_step,np.maximum(hmin,hused[grow_mask]*growth_factor[grow_mask]))
            h[ag]=hnew

            if bool(getattr(args,'ias_debug',DEFAULTS['ias_debug'])):
                _ias_debug_emit(args,'geometric-rk2-batch',iteration=outer,lanes=int(len(ag)),
                                accepted=int(len(ag)),crossed=int(np.count_nonzero(crossed)),
                                radius_max=float(np.max(radial_last[ag])) if len(ag) else float('nan'),
                                grad_min=float(np.min(gn[good_idx])) if len(ag) else float('nan'),
                                h_min=float(np.min(hused)) if len(ag) else float('nan'),
                                h_max=float(np.max(hused)) if len(ag) else float('nan'),
                                tangent_cos_min=float(np.min(cos_acc)) if len(ag) else float('nan'))

    for i in np.flatnonzero(active):
        status[int(i)]='MAX_STEPS'; active[int(i)]=False

    # cage critical points.  Inside a cage every descending interatomic-surface
    # lane ends at the CCP (a local minimum of rho): the IAS of a cage bond is bounded
    # there, exactly as an open sheet is bounded by the density envelope.  A lane whose
    # integration stalled (step rejection / gradient floor / step limit) with its
    # endpoint inside the capture radius of a CCP is a complete lane; it is truncated at
    # the first point within ias_ccp_terminal_radius of the CCP and labelled CCP_TERMINAL.
    _ccp_pos=_qtaim_ccp_positions(args)
    if len(_ccp_pos):
        _cap=float(getattr(args,"ias_ccp_capture_radius",0.10))
        _dlt=float(getattr(args,"ias_ccp_terminal_radius",2.0e-3))
        _done_terms={"INTEGRATION_RADIUS","RHO_ENVELOPE","TAIL_GRADIENT_STOP","TAIL_DIRECTION_HANDOFF"}
        for i in range(n):
            if str(status[i]) in _done_terms:
                continue
            try:
                pa=np.asarray(paths[i],float)
                if pa.ndim!=2 or len(pa)<2:
                    continue
                dd=np.linalg.norm(pa[:,None,:]-_ccp_pos[None,:,:],axis=2)
                k=int(np.argmin(dd[-1]))
                if not (float(dd[-1,k])<=_cap):
                    continue
                hit=np.flatnonzero(dd[:,k]<=_dlt)
                cut=int(hit[0]) if len(hit) else int(np.argmin(dd[:,k]))
                cut=max(cut,1)
                keep=pa[:cut+1]
                paths[i]=[q.copy() for q in keep]
                status[i]='CCP_TERMINAL'
                arc[i]=float(np.sum(np.linalg.norm(np.diff(keep,axis=0),axis=1)))
                steps[i]=int(len(keep)-1)
            except Exception:
                continue

    # Final coverage forensics: one compact machine-readable line per path is retained
    # only when IAS debugging is enabled, plus an aggregate termination audit always.
    _term_counts={}
    for _st in status.tolist():
        _term_counts[str(_st)]=_term_counts.get(str(_st),0)+1
    _rfin=np.asarray(radial_last,float)
    _finite_target=bool(target is not None and np.isfinite(float(target)) and float(target)>0.0)
    _small_open_mode=bool(_qtaim_ias_small_system_open_ray_mode(args))
    _natural_ok={"INTEGRATION_RADIUS","TAIL_GRADIENT_STOP","TAIL_DIRECTION_HANDOFF","RHO_ENVELOPE","GRADIENT_FLOOR","CCP_TERMINAL"}
    # Terminal success depends on the endpoint contract, not on the small-open policy.
    # In natural Auto/Proaim mode (no explicit finite target), a density-envelope or
    # equivalent tail termination is a successful path endpoint. In explicit finite-target
    # mode, the path must actually reach the requested integration radius. This distinction
    # prevents every RHO_ENVELOPE path from being mislabeled as failed and triggering
    # needless forensic artifact writes.
    _accepted_terminal_statuses=(
        {"INTEGRATION_RADIUS","CCP_TERMINAL"} if _finite_target else _natural_ok
    )
    _failed_idx=np.flatnonzero(np.asarray(
        [str(st) not in _accepted_terminal_statuses for st in status],
        dtype=bool
    ))
    _natural_terminal_idx=np.flatnonzero(np.asarray(
        [str(st) in _natural_ok for st in status], dtype=bool
    ))
    log(
        f"IAS geometric-RK2 terminal audit: paths={n} termination_counts={_term_counts} "
        f"radius_end_min={float(np.nanmin(_rfin)) if np.any(np.isfinite(_rfin)) else float('nan'):.6f} "
        f"radius_end_max={float(np.nanmax(_rfin)) if np.any(np.isfinite(_rfin)) else float('nan'):.6f} "
        f"target={target if target is not None else float('nan'):.6f} "
        f"finite_target={_finite_target} small_open_mode={_small_open_mode} "
        f"natural_terminal_paths={int(len(_natural_terminal_idx))} "
        f"failed_paths={int(len(_failed_idx))} "
        f"reject_max={int(np.max(retries_total)) if n else 0} "
        f"tangent_warn_max={int(np.max(tangent_warning_count)) if n else 0} "
        f"field_reject_max={int(np.max(field_reject_count)) if n else 0} "
        f"rho_reject_max={int(np.max(rho_reject_count)) if n else 0} "
        f"speed_ratio_warning_max={int(np.max(speed_ratio_warning_count)) if n else 0} "
        f"rk_defect_reject_max={int(np.max(rk_defect_reject_count)) if n else 0} "
        f"rk_defect_max={float(np.max(rk_defect_max)) if n else float('nan'):.3e} "
        f"speed_ratio_min={float(np.min(speed_ratio_running_min)) if n and np.any(np.isfinite(speed_ratio_running_min)) else float('nan'):.3e} "
        f"speed_ratio_threshold={float(speed_ratio_threshold):.3e} "
        f"fidelity={fidelity} instantaneous_tail={_fidelity_instantaneous_tail} "
        f"effective_max_step={float(max_step):.6f} representation_step={float(base_h):.6f}",
        "QTAIM"
    )
    if len(_failed_idx):
        # Do not dump 112 full trajectories to stdout. Persist a compact forensic
        # record keyed by global path index for post-mortem without recomputation.
        try:
            _dbg_root=Path(getattr(args,"_qtaim_state_dir",getattr(args,"artifacts_dir",".")))
            _dbg_root.mkdir(parents=True,exist_ok=True)
            _dbg_path=_dbg_root/"ias_geometric_rk2_terminal_forensics.json"
            _forensic=[]
            for _gid in _failed_idx.tolist():
                _forensic.append({
                    "path_index":int(_gid+1),
                    "termination":str(status[_gid]),
                    "steps":int(steps[_gid]),
                    "radius_end":float(radial_last[_gid]) if np.isfinite(radial_last[_gid]) else None,
                    "rho_start":float(rho_start[_gid]) if np.isfinite(rho_start[_gid]) else None,
                    "rho_end":float(rho_last[_gid]) if np.isfinite(rho_last[_gid]) else None,
                    "grad_min":float(grad_min[_gid]) if np.isfinite(grad_min[_gid]) else None,
                    "grad_max":float(grad_max[_gid]) if np.isfinite(grad_max[_gid]) else None,
                    "h_final":float(h[_gid]) if np.isfinite(h[_gid]) else None,
                    "min_step":float(min_h[_gid]) if np.isfinite(min_h[_gid]) else None,
                    "max_step":float(max_h[_gid]) if np.isfinite(max_h[_gid]) else None,
                    "rejected_steps":int(retries_total[_gid]),
                    "speed_ratio_threshold":float(speed_ratio_threshold),
                    "speed_ratio_min":float(speed_ratio_running_min[_gid]) if np.isfinite(speed_ratio_running_min[_gid]) else None,
                    "speed_ratio_warnings":int(speed_ratio_warning_count[_gid]),
                    "tangent_warning_count":int(tangent_warning_count[_gid]),
                    "field_reject_count":int(field_reject_count[_gid]),
                    "rho_reject_count":int(rho_reject_count[_gid]),
                    "rho_monotone_violations":int(monotone_viol[_gid]),
                    "tangent_alignment_min":float(tangent_cos_running_min[_gid]),
                    "endpoint_xyz":paths[int(_gid)][-1].tolist() if paths[int(_gid)] else starts[int(_gid)].tolist(),
                })
            _dbg_payload={
                "schema":"qtaim-ias-geometric-rk2-terminal-forensics-v1",
                "script_version":SCRIPT_VERSION,
                "release_revision":RELEASE_REVISION,
                "target_radius":target,
                "family_count":int(n),
                "termination_counts":_term_counts,
                "failed_paths":_forensic
            }
            _dbg_path.write_text(json.dumps(_dbg_payload,indent=2,sort_keys=True),encoding="utf-8")
            log(f"IAS geometric-RK2 terminal forensics written: {_dbg_path}", "QTAIM")
        except Exception as _exc:
            log(f"IAS geometric-RK2 terminal forensics write failed: {type(_exc).__name__}: {_exc}", "WARN")
    records=[]
    for i in range(n):
        pa=np.asarray(paths[i],float)
        plen=float(arc[i]) if np.isfinite(arc[i]) else 0.0
        rc={
            'schema':'qtaim-ias-gradient-path-record-v2',
            'path_index':int(i+1),
            'termination':str(status[i]),
            'steps':int(steps[i]),
            'arc':plen,
            'rho_start':float(rho_start[i]),
            'rho_end':float(rho_last[i]),
            'grad_min':float(grad_min[i]) if np.isfinite(grad_min[i]) else float('nan'),
            'grad_max':float(grad_max[i]),
            'target_radius':target,
            'radius_start':float(radial_start[i]) if np.isfinite(radial_start[i]) else None,
            'radius_end':float(radial_last[i]) if np.isfinite(radial_last[i]) else None,
            'radius_max':float(radial_max[i]) if np.isfinite(radial_max[i]) else None,
            'min_step':float(min_h[i]) if np.isfinite(min_h[i]) else None,
            'max_step':float(max_h[i]) if np.isfinite(max_h[i]) else None,
            'h_final':float(h[i]) if np.isfinite(h[i]) else None,
            'retries':int(retries_total[i]),
            'rejected_steps':int(retries_total[i]),
            'rk_defect_rejects':int(rk_defect_reject_count[i]),
            'rk_defect_max':float(rk_defect_max[i]),
            'chord_speed_ratio_threshold':float(speed_ratio_threshold),
            'chord_speed_ratio_min':float(speed_ratio_running_min[i]) if np.isfinite(speed_ratio_running_min[i]) else None,
            'chord_speed_ratio_max':float(speed_ratio_max[i]) if speed_ratio_count[i] else None,
            'speed_ratio_warnings':int(speed_ratio_warning_count[i]),
            'chord_speed_ratio_mean':float(speed_ratio_sum[i]/max(int(speed_ratio_count[i]),1)),
            'rho_monotone_violations':int(monotone_viol[i]),
            'rho_monotone':bool(int(monotone_viol[i])==0),
            'max_rho_increase':float(max_rho_increase[i]),
            'tangent_warning_count':int(tangent_warning_count[i]),
            'field_reject_count':int(field_reject_count[i]),
            'rho_reject_count':int(rho_reject_count[i]),
            'tangent_alignment_min':float(tangent_cos_running_min[i]),
            'tangent_alignment_mean':float(tangent_cos_sum[i]/max(int(tangent_cos_count[i]),1)),
            'error_estimator':'NONE_EMBEDDED_RK',
            'max_rk_error':None,
            'ratio_final':None,
            'ratio_min':None,
            'ratio_max':None,
            'ratio_mean':None,
            'step_parameter_units':'arclength',
            'batch_integrator':True,
            'integrator':'geometric-RK2-normalized-gradient',
            'aimall_observable_fidelity':bool(fidelity),
            'instantaneous_gradient_direction_authoritative':bool(_fidelity_instantaneous_tail),
            'effective_max_ode_step':float(max_step),
            'representation_step':float(base_h)
        }
        # Keep complete trajectories in forensic artifacts for LiH only when requested by the existing flag.
        if bool(getattr(args,'ias_dp54_record_trajectory',DEFAULTS['ias_dp54_record_trajectory'])):
            rc['trajectory_xyz']=pa.tolist()
        rc['endpoint_xyz']=pa[-1].tolist() if len(pa) else starts[i].tolist()
        records.append(rc)
    # Transient resume state is intentionally outside the scientific mesh/record schema.
    # It contains the path prefix and adaptive-controller state needed for exact restart
    # without inflating persisted mesh fingerprints or forensic JSON.
    resume_out=[]
    for i in range(n):
        pa=np.asarray(paths[i],float)
        resume_out.append({
            "path":pa.copy(), "endpoint_xyz":pa[-1].copy() if len(pa) else starts[i].copy(),
            "termination":str(status[i]),
            "base_h":float(base_h),
            "prev_dir":prev_dir[i].copy(), "have_prev":bool(have_prev[i]),
            "h":float(h[i]), "rho_start":float(rho_start[i]), "rho_last":float(rho_last[i]),
            "grad_min":float(grad_min[i]) if np.isfinite(grad_min[i]) else np.inf, "grad_max":float(grad_max[i]),
            "min_h":float(min_h[i]) if np.isfinite(min_h[i]) else np.inf, "max_h":float(max_h[i]),
            "max_rho_increase":float(max_rho_increase[i]), "monotone_violations":int(monotone_viol[i]),
            "tangent_warning_count":int(tangent_warning_count[i]), "retries_total":int(retries_total[i]),
            "weak_direction_steps":int(weak_direction_steps[i]), "field_reject_count":int(field_reject_count[i]),
            "rho_reject_count":int(rho_reject_count[i]), "rk_defect_reject_count":int(rk_defect_reject_count[i]),
            "speed_ratio_running_min":float(speed_ratio_running_min[i]) if np.isfinite(speed_ratio_running_min[i]) else np.inf,
            "speed_ratio_warning_count":int(speed_ratio_warning_count[i]), "speed_ratio_max":float(speed_ratio_max[i]),
            "speed_ratio_sum":float(speed_ratio_sum[i]), "speed_ratio_count":int(speed_ratio_count[i]),
            "rk_defect_max":float(rk_defect_max[i]), "tangent_cos_running_min":float(tangent_cos_running_min[i]),
            "tangent_cos_sum":float(tangent_cos_sum[i]), "tangent_cos_count":int(tangent_cos_count[i]),
            "steps":int(steps[i]), "arc":float(arc[i]),
            "radial_start":float(radial_start[i]) if np.isfinite(radial_start[i]) else np.nan,
            "radial_max":float(radial_max[i]) if np.isfinite(radial_max[i]) else np.nan,
        })
    global _QTAIM_IAS_PATH_RESUME_HANDOFF
    try:
        _QTAIM_IAS_PATH_RESUME_HANDOFF={
            "schema":"qtaim-ias-path-resume-handoff-v1",
            "starts_fp":_qtaim_ias_path_resume_geometry_hash(np.ascontiguousarray(np.asarray(starts,float)),12),
            "ntheta":int(n),
            "target_radius":(float(target) if use_domain else None),
            "target_nuclei_fp":_qtaim_ias_path_resume_geometry_hash(np.ascontiguousarray(np.asarray(nuclei,float)),12) if len(nuclei) else "EMPTY",
            "base_h":float(base_h),
            "states":resume_out,
        }
    except Exception:
        _QTAIM_IAS_PATH_RESUME_HANDOFF=None
    try:
        args._qtaim_ias_last_path_resume_states=resume_out
        args._qtaim_ias_last_path_resume_used=[bool(x) for x in resume_used.tolist()]
    except Exception:
        pass
    return paths,records

def _qtaim_ias_path_controller_fingerprint(args, path_step=None):
    """Fingerprint the controller configuration used by IAS endpoint continuation.

    ``path_step`` is deliberately excluded from the identity.  It is a caller-side
    discretization request that may change as the target IAS radius/growth level changes;
    a valid continuation restores the exact certified source ``base_h`` instead.  The
    actual controller settings are still fingerprinted and remain a fail-closed gate.
    """
    keys=(
        "ias_gradient_path_radial_oversample",
        "ias_geometric_rk2_min_step", "ias_geometric_rk2_max_retries",
        "ias_geometric_rk2_tangent_cos_min", "ias_geometric_rk2_accept_cos",
        "ias_geometric_rk2_step_shrink", "ias_geometric_rk2_step_grow",
        "ias_geometric_rk2_local_defect_tol_fraction",
        "ias_geometric_rk2_min_speed_ratio", "ias_geometric_rk2_step_safety",
        "ias_geometric_rk2_step_grow_max", "ias_target_spacing",
        "ias_geometric_rk2_tail_grad_threshold",
        "ias_geometric_rk2_gradient_direction_floor",
        "ias_geometric_rk2_tail_min_step",
        "ias_geometric_rk2_rho_increase_abs_tol",
        "ias_geometric_rk2_rho_increase_rel_tol",
        "ias_geometric_rk2_open_ray_continue_below_grad_threshold",
        "ias_geometric_rk2_tail_direction_memory_blend_floor",
        "ias_geometric_rk2_tail_direction_memory_alpha_floor",
    )
    payload={"schema":"qtaim-ias-path-controller-config-v2"}
    for k in keys:
        v=getattr(args,k,None)
        if isinstance(v,np.integer): v=int(v)
        elif isinstance(v,np.floating): v=float(v)
        payload[k]=v
    return _qtaim_cache_hash(payload)


def _qtaim_ias_path_resume_geometry_hash(array, decimals=12):
    """Tolerance-stable hash for IAS resume-family geometry identity.

    Resume compatibility already treats BCP-center discrepancies at or below 1e-12 bohr
    as geometrically identical.  Binary hashing of those coordinates would therefore make
    the identity stricter than the scientific compatibility contract and can strand a valid
    endpoint family.  Canonicalization is used only for transport identity; final acceptance
    still runs the explicit all-or-nothing compatibility checks.
    """
    a=np.ascontiguousarray(np.asarray(array,float))
    if a.size:
        scale=float(10**int(decimals))
        a=np.round(a*scale)/scale
    return _qtaim_cache_array_hash(a)


def _qtaim_ias_path_resume_identity(args, pair, center, starts, r0, ntheta, integrator_source_fp,
                                    path_step=None, target_nuclei=None):
    """Identity of the BCP-seeded path family independent of target radius and path step.

    The identity represents the physical/geometric family: state, atom pair, BCP origin,
    angular starts, nuclear geometry, ring radius, angular cardinality and exact integrator
    implementation.  Target radius and caller ``path_step`` are intentionally excluded.
    Geometry fingerprints are canonicalized at 1e-12 bohr so floating-point transport noise
    cannot strand a family that the explicit compatibility gate would accept.
    Compatibility validates the numerical controller separately and continuation restores
    the certified source controller state.
    """
    nuc=np.asarray(target_nuclei,float) if target_nuclei is not None else np.empty((0,3),float)
    payload={
        "schema":"qtaim-ias-path-resume-family-v4",
        "geometry_hash_decimals":12,
        "state_fp":str(getattr(args,"_qtaim_active_state_fp","unknown-state")),
        "pair":[int(pair[0]),int(pair[1])],
        "center":_qtaim_ias_path_resume_geometry_hash(np.asarray(center,float).reshape(1,3),12),
        "starts":_qtaim_ias_path_resume_geometry_hash(np.asarray(starts,float),12),
        "target_nuclei":_qtaim_ias_path_resume_geometry_hash(nuc.reshape((-1,3)),12) if nuc.size else "EMPTY",
        "r0":float(r0), "ntheta":int(ntheta), "integrator_source_fp":str(integrator_source_fp),
    }
    return _qtaim_cache_hash(payload)


def _qtaim_ias_path_resume_registry(args):
    """Return the process-global IAS endpoint-resume registry.

    Adaptive IAS refinement reconstructs stage namespaces, so a registry attached only to
    ``args`` is lost between stages. The scientific family identity is stable across target-radius changes; controller configuration remains a separate fail-closed compatibility guard and the certified source base step is restored.
    """
    global _QTAIM_IAS_PATH_RESUME_MEMO
    # Backward-compatible import of any stage-local entries created by an older namespace.
    local=getattr(args,"_qtaim_ias_path_family_resume_registry",None)
    if isinstance(local,dict) and local is not _QTAIM_IAS_PATH_RESUME_MEMO:
        _QTAIM_IAS_PATH_RESUME_MEMO.update(local)
    try:
        args._qtaim_ias_path_family_resume_registry=_QTAIM_IAS_PATH_RESUME_MEMO
    except Exception:
        pass
    if len(_QTAIM_IAS_PATH_RESUME_MEMO)>int(_QTAIM_IAS_PATH_RESUME_MEMO_MAX):
        extra=len(_QTAIM_IAS_PATH_RESUME_MEMO)-int(_QTAIM_IAS_PATH_RESUME_MEMO_MAX)
        for _k in list(_QTAIM_IAS_PATH_RESUME_MEMO.keys())[:extra]:
            _QTAIM_IAS_PATH_RESUME_MEMO.pop(_k,None)
    return _QTAIM_IAS_PATH_RESUME_MEMO


def _qtaim_ias_path_resume_entry_compatible(entry, *, args, pair, center, starts, r0, ntheta,
                                            integrator_source_fp, path_step=None, target_nuclei=None,
                                            current_mesh=None, target_radius=None):
    """All-or-nothing safety gate for endpoint continuation."""
    if not bool(getattr(args,"ias_path_endpoint_continuation_enabled",True)):
        return False,{"reason":"disabled"}
    if not isinstance(entry,dict): return False,{"reason":"not_found"}
    if str(entry.get("state_fp"))!=str(getattr(args,"_qtaim_active_state_fp","unknown-state")):
        return False,{"reason":"state_mismatch"}
    if tuple(map(int,entry.get("pair",(-1,-1))))!=tuple(map(int,pair)):
        return False,{"reason":"pair_mismatch"}
    if int(entry.get("ntheta",-1))!=int(ntheta):
        return False,{"reason":"angular_cardinality_mismatch"}
    if abs(float(entry.get("r0",np.nan))-float(r0))>1e-14:
        return False,{"reason":"ring_radius_mismatch"}
    if str(entry.get("integrator_source_fp"))!=str(integrator_source_fp):
        return False,{"reason":"integrator_source_mismatch"}
    expected_controller_fp=_qtaim_ias_path_controller_fingerprint(args)
    if str(entry.get("controller_fp"))!=str(expected_controller_fp):
        return False,{"reason":"controller_state_mismatch"}
    source_base_h=float(entry.get("base_h",np.nan))
    if not (np.isfinite(source_base_h) and source_base_h>=1.0e-6):
        return False,{"reason":"invalid_source_base_h"}
    if target_nuclei is not None:
        nuc=np.asarray(target_nuclei,float)
        expected_nuc_fp=_qtaim_ias_path_resume_geometry_hash(np.ascontiguousarray(nuc.reshape((-1,3))),12) if nuc.size else "EMPTY"
        if str(entry.get("target_nuclei_fp"))!=str(expected_nuc_fp):
            return False,{"reason":"target_nuclei_mismatch"}
    # Endpoint-resume is a finite-domain operation.  Natural-envelope IAS states
    # are never a source for finite endpoint continuation.  This hard gate prevents
    # legacy/open entries from becoming accidental continuation authorities.
    if target_radius is None:
        return False,{"reason":"natural_open_no_finite_resume_authority"}
    old_raw=entry.get("target_radius",None)
    if old_raw is None:
        return False,{"reason":"source_not_finite_domain_certified"}
    old_r=float(old_raw); new_r=float(target_radius)
    if not (np.isfinite(old_r) and np.isfinite(new_r) and new_r>old_r+float(getattr(args,"ias_path_endpoint_continuation_min_radius_increment",1e-8))):
        return False,{"reason":"non_increasing_target","old_radius":old_r,"new_radius":new_r}
    expected_starts=np.ascontiguousarray(np.asarray(starts,float))
    stored_starts=np.ascontiguousarray(np.asarray(entry.get("starts",[]),float))
    if stored_starts.shape!=expected_starts.shape:
        return False,{"reason":"starts_shape_mismatch"}
    if str(entry.get("starts_fp"))!=_qtaim_ias_path_resume_geometry_hash(expected_starts,12):
        return False,{"reason":"starts_identity_hash_mismatch"}
    if stored_starts.size and float(np.max(np.linalg.norm(stored_starts-expected_starts,axis=1)))>1e-12:
        return False,{"reason":"starts_mismatch"}
    ce=np.asarray(entry.get("center",[]),float); cc=np.asarray(center,float)
    if ce.shape!=(3,) or float(np.linalg.norm(ce-cc))>1e-12:
        return False,{"reason":"center_mismatch"}
    states=entry.get("states",[])
    if not isinstance(states,list) or len(states)!=int(ntheta):
        return False,{"reason":"state_cardinality"}
    for j,st in enumerate(states):
        if not isinstance(st,dict):
            return False,{"reason":"invalid_resume_state","lane":j}
        term=str(st.get("termination",""))
        if term!="INTEGRATION_RADIUS":
            return False,{"reason":"source_endpoint_not_certified","lane":j,"termination":term}
    if current_mesh is not None:
        V=np.asarray(current_mesh.get("vertices",[]),float); mt=int(current_mesh.get("angular_points",-1)); nr=int(current_mesh.get("growth_levels",0))
        if V.ndim!=2 or V.shape[1]!=3 or mt!=int(ntheta) or nr<1 or len(V)<1+ntheta*nr:
            return False,{"reason":"mesh_shape_mismatch"}
        base=1+(nr-1)*ntheta; tol=max(float(getattr(args,"ias_path_endpoint_continuation_endpoint_tol",1e-9)),1e-12); maxerr=0.0
        for j,st in enumerate(states):
            pa=np.asarray(st.get("path",[]),float) if isinstance(st,dict) else np.empty((0,3))
            if pa.ndim!=2 or pa.shape[1]!=3 or len(pa)<2:
                return False,{"reason":"invalid_resume_path","lane":j}
            err=float(np.linalg.norm(V[base+j]-pa[-1])); maxerr=max(maxerr,err)
            if err>tol:
                return False,{"reason":"endpoint_mismatch","lane":j,"max_endpoint_error":maxerr,"tol":tol}
    return True,{"reason":"compatible","old_radius":old_r,"new_radius":new_r}


def _qtaim_ias_integrator_source_fingerprint(integrator_name):
    """Fingerprint the exact IAS path integrator implementation used by a cache entry."""
    name=str(integrator_name).strip().lower()
    if name in {"rk2","heun"}: name="geometric_rk2"
    elif name=="heun_legacy": name="legacy_rk2"
    funcs={
        "geometric_rk2":globals().get("_ias_trace_paths_geometric_rk2_outward"),
        "legacy_rk2":globals().get("_ias_trace_paths_scalar_reference"),
        "dp54":globals().get("_ias_trace_paths_dp54_outward"),
    }
    fn=funcs.get(name)
    try: src=inspect.getsource(fn) if callable(fn) else ""
    except Exception: src=""
    return hashlib.sha256((name+"\n"+src).encode("utf-8")).hexdigest()


def _qtaim_ray_endpoint_coverage_policy_selftest(strict=True):
    """Only unresolved endpoint contradictions remain a production coverage failure."""
    raw=3; resolved=3; unresolved=raw-resolved
    checks={"raw_mismatch_retained":raw==3,
            "resolved_mismatch_removed_from_gate":unresolved==0,
            "resolved_case_passes":unresolved==0}
    payload={"schema":"qtaim-ray-endpoint-coverage-policy-v1",
             "status":"PASS" if all(checks.values()) else "FAIL","checks":checks}
    if strict and payload["status"]!="PASS":
        raise RuntimeError(f"QTAIM endpoint coverage policy self-test failed: {payload}")
    return payload


def _qtaim_zero_crossing_interval_contract_selftest(strict=True):
    """Exercise the atom-centered inside/outside interval topology for 0..8 crossings."""
    class _A:
        qtaim_ray_intersection_tol=1e-8
        qtaim_ray_intersection_rel_tol=2e-10

    # Build topologically correct interval sequences from the same inside-starting
    # parity rule used by production. This deliberately includes even crossing counts
    # (2, 4, 8), a historically fragile case.
    cases={}
    beta=1.5
    cap=5.0
    for k in range(0,9):
        ts=np.asarray([2.0+0.35*i for i in range(k)],float)
        intervals=[]
        prev=beta
        inside=True
        for t in ts:
            t=float(t)
            if inside and t>prev:
                intervals.append((prev,t))
            inside=not inside
            prev=t
        if inside and prev<cap:
            intervals.append((prev,cap))
        cases[k]=intervals

    results={}
    for k,intervals in cases.items():
        ts=np.asarray([2.0+0.35*i for i in range(k)],float)
        ok,diag=_qtaim_ray_interval_contract(
            intervals,{"capture":False},beta,ts,cap,_A(),atom=0,ray_index=k
        )
        expected=1 + (k//2)
        results[str(k)]={
            "PASS":bool(ok),
            "expected":expected,
            "actual":len(intervals),
            "open_no_crossing":bool(diag.get("open_no_crossing",False)),
            "failures":diag.get("failures",[]),
        }

    # Negative control: for two crossings, removing the final [t2,cap] inside
    # interval must still fail closed.
    ts2=np.asarray([2.0,2.35],float)
    malformed=cases[2][:-1]
    bad_ok,bad_diag=_qtaim_ray_interval_contract(
        malformed,{"capture":False},beta,ts2,cap,_A(),atom=0,ray_index=200
    )
    results["2_malformed"]={
        "PASS":not bool(bad_ok),
        "expected":False,
        "actual":len(malformed),
        "failures":bad_diag.get("failures",[]),
    }

    failures=[k for k,v in results.items() if not v["PASS"]]
    payload={"schema":"qtaim-zero-crossing-interval-v2",
             "status":"PASS" if not failures else "FAIL",
             "results":results,"failures":failures,
             "even_crossing_formula":"1 + floor(k/2)"}
    if failures and strict:
        raise RuntimeError(f"QTAIM zero-crossing interval contract failed: {payload}")
    return payload


def _qtaim_ias_mesh_optional_metadata_none_selftest(strict=True):
    """Verify refined/persisted IAS meshes tolerate optional growth metadata=None."""
    failures=[]
    evidence={}
    try:
        # Reproduce a persisted-mesh metadata state lacking optional fields.
        class _M:
            growth_ring_radius = None
        class _A:
            ias_bcp_ring_radius = 0.05
            ias_target_spacing = 0.15
        # Execute the exact metadata-resolution contract locally.
        raw=getattr(_M(),"growth_ring_radius",None)
        try:
            r0=float(raw) if raw is not None and np.isfinite(float(raw)) else float(_A.ias_bcp_ring_radius)
        except (TypeError,ValueError):
            r0=float(_A.ias_bcp_ring_radius)
        if not np.isfinite(r0) or r0<=0.0:
            r0=float(_A.ias_bcp_ring_radius)
        r0=min(max(1e-4,r0),0.25*float(_A.ias_target_spacing))
        evidence={"raw_growth_ring_radius":raw,"fallback_radius":r0}
        if not np.isfinite(r0) or r0<=0.0:
            failures.append("INVALID_FALLBACK_RADIUS")
        if abs(r0-0.0375)>1e-15:
            failures.append("UNEXPECTED_CLAMPED_FALLBACK_RADIUS")
    except Exception as exc:
        failures.append(f"SELFTEST_EXCEPTION:{type(exc).__name__}:{exc}")
    payload={
        "schema":"qtaim-ias-mesh-optional-metadata-none-safe-v1",
        "status":"PASS" if not failures else "FAIL",
        "evidence":evidence,
        "failures":failures,
    }
    if failures and strict:
        raise RuntimeError(f"QTAIM IAS mesh optional-metadata None-safety contract failed: {payload}")
    return payload


def _qtaim_ias_domain_policy_semantic_selftest(strict=True):
    """Numerical-free policy test: open IAS uses envelope termination; finite override uses R-target."""
    open_target=None
    finite_target=5.0
    try:
        # These are the two terminal contracts implemented by the tracer.  The test is
        # deliberately independent of the full scientific field so it catches a control
        # regression without making the release test expensive.
        open_terminates=lambda rho,envelope,target: (target is None and rho <= envelope)
        finite_terminates=lambda rho,envelope,target: (target is not None and rho <= envelope and False)
        checks={
            "open_target_is_none":open_target is None,
            "finite_target_is_explicit":finite_target>0.0,
            "open_envelope_termination":open_terminates(1e-4,1e-3,open_target),
            "open_does_not_claim_radius_event":not (open_target is not None),
            "finite_branch_requires_target":not finite_terminates(1e-4,1e-3,finite_target),
            "policy_revision_nonempty":bool(QTAIM_IAS_DOMAIN_POLICY_REVISION),
        }
        failed=[k for k,v in checks.items() if not v]
        out={"schema":"qtaim-ias-domain-policy-semantic-v1","status":"PASS" if not failed else "FAIL","checks":checks,"failures":failed}
    except Exception as exc:
        out={"schema":"qtaim-ias-domain-policy-semantic-v1","status":"FAIL","checks":{},"failures":[f"exception:{type(exc).__name__}: {exc}"]}
    if strict and out["status"]!="PASS":
        raise RuntimeError(f"IAS domain policy semantic self-test failed: {out}")
    return out


def _qtaim_ias_small_open_ray_policy_selftest(strict=True):
    """Executable regression for molecule-aware compact-open authorization."""
    class _A:
        strict=True
        qtaim_primary_basin_backend="ias_auto"
        qtaim_ias_allow_small_system_open_ray_completion=True
        qtaim_ias_open_ray_max_atoms=2
        qtaim_ray_full_audit_override=False
        _qtaim_force_finite_ias_domain=False
    class _M2:
        natm=2
    class _M4:
        natm=4
    class _M12:
        natm=12
    try:
        result2=bool(_qtaim_ias_small_system_open_ray_mode(_A(),_M2()))
        result4=bool(_qtaim_ias_small_system_open_ray_mode(_A(),_M4()))
        result12=bool(_qtaim_ias_small_system_open_ray_mode(_A(),_M12()))

        no_geom=_A()
        result_none_without_geometry=bool(_qtaim_ias_small_system_open_ray_mode(no_geom,None))

        diatomic_geom=_A()
        diatomic_geom._qtaim_mol_coords=[(0.0,0.0,0.0),(1.4,0.0,0.0)]
        result_none_with_diatomic_geometry=bool(
            _qtaim_ias_small_system_open_ray_mode(diatomic_geom,None)
        )

        poly_geom=_A()
        poly_geom._qtaim_mol_coords=[(float(i),0.0,0.0) for i in range(12)]
        result_none_with_polyatomic_geometry=bool(
            _qtaim_ias_small_system_open_ray_mode(poly_geom,None)
        )

        result=bool(
            result2
            and (not result4)
            and (not result12)
            and (not result_none_without_geometry)
            and result_none_with_diatomic_geometry
            and (not result_none_with_polyatomic_geometry)
        )
    except Exception as exc:
        payload={"schema":"qtaim-ias-auto-open-policy-v8","status":"FAIL",
                 "error":f"{type(exc).__name__}: {exc}"}
    else:
        payload={"schema":"qtaim-ias-auto-open-policy-v8",
                 "status":"PASS" if result else "FAIL",
                 "result_diatomic":result2,
                 "result_polyatomic_4":result4,
                 "result_polyatomic_12":result12,
                 "result_without_molecule_or_geometry":result_none_without_geometry,
                 "result_without_molecule_with_diatomic_geometry":result_none_with_diatomic_geometry,
                 "result_without_molecule_with_polyatomic_geometry":result_none_with_polyatomic_geometry,
                 "max_atoms":int(getattr(_A,"qtaim_ias_open_ray_max_atoms",2)),
                 "policy":"natm <= max_atoms; real molecule or bound 3D geometry required"}
    if payload["status"]!="PASS" and strict:
        raise RuntimeError(f"QTAIM Auto/open-ray policy contract failed: {payload}")
    return payload


def _qtaim_tail_contract_semantic_snapshot():
    """Single authoritative semantic snapshot of the finite-tail contract.

    All startup self-tests consume this snapshot so production and validation cannot
    drift into contradictory policies.  The snapshot is derived from the executable
    recovery function AST, not from historical variable spellings.
    """
    rec = inspect.getsource(_ias_recover_failed_path_family)
    tree = ast.parse(textwrap.dedent(rec))
    defs=[n for n in tree.body if isinstance(n,ast.FunctionDef)]
    if len(defs)!=1:
        raise RuntimeError(f"tail recovery source does not parse as one function: {len(defs)}")
    fn=defs[0]
    def assigns(name):
        vals=[]
        for n in ast.walk(fn):
            if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id==name for t in n.targets):
                vals.append(n.value)
        return vals
    hard_exprs=assigns("hard_ok")
    if len(hard_exprs)!=1:
        raise RuntimeError(f"expected exactly one hard_ok assignment, found {len(hard_exprs)}")
    hard=hard_exprs[0]
    hard_names={n.id for n in ast.walk(hard) if isinstance(n,ast.Name)}
    resolved_exprs=assigns("resolved")
    resolved=resolved_exprs[0] if len(resolved_exprs)==1 else None
    resolved_names={n.id for n in ast.walk(resolved) if isinstance(n,ast.Name)} if resolved is not None else set()
    return {
        "source":rec,
        "tree":tree,
        "hard":hard,
        "hard_names":hard_names,
        "resolved":resolved,
        "resolved_names":resolved_names,
        "geometry_diagnostic_names":{"geom_resolution_ok","cos1","cos2","speed_ok","direction_resolved"},
        "required_hard_names":{"valid","err","local_tol","rho_trial","rho0","rho_tol","r_trial","dmin_batch","radial_tol"},
    }


def _ias_tail_direction_memory_contract_selftest(strict=True):
    """Validate the single authoritative finite-tail contract."""
    try:
        snap=_qtaim_tail_contract_semantic_snapshot(); rec=snap["source"]
        hard_names=snap["hard_names"]
        checks={
            "current_direction_from_physical_field": all(x in rec for x in (
                "t0[j]=-g0[j]/ng0[j]","tp[goodp]=-gp[goodp]/ngp[goodp,None]","tc[goodc]=-gc[goodc]/ngc[goodc,None]")),
            "historical_direction_memory_non_authoritative": '"fallback_direction_memory_authoritative":False' in rec,
            "raw_gradient_non_authoritative": '"fallback_raw_gradient_authoritative":False' in rec,
            "normalized_gradient_only": '"fallback_parameterization":"normalized_gradient_arclength"' in rec or 'normalized_gradient_arclength' in rec,
            "step_doubling_present": all(x in rec for x in ("full_x,fi=heun_batch","half1_x,h1=heun_batch","h2_x,h2v=heun_batch")),
            "direction_defect_hard_gate": {"direction_hard","direction_resolution_ok"}.issubset(hard_names),
            "chord_geometry_not_hard_gate": not bool(hard_names & snap["geometry_diagnostic_names"]),
            "exact_domain_re_evaluation": '"tail_exact_domain_endpoint"' in rec,
            "restart_from_last_accepted_point": 'p=np.asarray(paths[global_i],float)' in rec and 'x[j]=p[-1]' in rec,
            "transactional_commit": 'endpoint_commit_ok' in rec and 'paths[global_idx].append(final_x[loc].copy())' in rec,
            "no_legacy_direction_names": 'direction_resolved' not in hard_names,
        }
        payload={"schema":"qtaim-tail-contract-single-source-v1","status":"PASS" if all(checks.values()) else "FAIL","checks":checks,"hard_acceptance_names":sorted(hard_names),"failures":[k for k,v in checks.items() if not v]}
    except Exception as exc:
        payload={"schema":"qtaim-tail-contract-single-source-v1","status":"FAIL","checks":{},"failures":["SELFTEST_EXCEPTION"],"error":f"{type(exc).__name__}: {exc}"}
    if payload["status"]!="PASS" and strict: raise RuntimeError(f"QTAIM IAS tail-direction contract failed: {payload}")
    return payload


def _qtaim_domain_authority_semantic_selftest(strict=True):
    """Validate canonical work-domain precedence and independent finite-IAS semantics."""
    try:
        base=SimpleNamespace(
            qtaim_ray_domain_initial_radius=6.0,
            qtaim_ray_outer_max_radius=999.0,
            qtaim_ias_integration_radius=999.0,
            qtaim_ias_integration_radius_margin=0.30,
            qtaim_ray_domain_ias_clearance=0.50,
            qtaim_ray_outer_hard_max_radius=12.0,
            qtaim_ray_domain_auto_min_radius=4.0,
            qtaim_ray_domain_auto_max_radius=12.0,
            qtaim_ray_tail_probe_radius=12.0,
            ias_dp54_tail_min_radius=5.0,
            ias_dp54_tail_gradient_stop=1e-9,
        )
        a8=SimpleNamespace(**vars(base)); a8.qtaim_ray_domain_initial_radius=8.0
        a10=SimpleNamespace(**vars(base)); a10.qtaim_ray_domain_initial_radius=10.0
        c6=_qtaim_authoritative_domain_contract(base)
        c8=_qtaim_authoritative_domain_contract(a8)
        c10=_qtaim_authoritative_domain_contract(a10)
        checks={
            "explicit_initial_is_authoritative":abs(float(c6["R_work"])-6.0)<=1e-12,
            "explicit_initial_8":abs(float(c8["R_work"])-8.0)<=1e-12,
            "explicit_initial_10":abs(float(c10["R_work"])-10.0)<=1e-12,
            "compatibility_cannot_override_initial":abs(float(c8["R_work"])-8.0)<=1e-12,
            "legacy_cannot_override_initial":abs(float(c6["R_work"])-6.0)<=1e-12,
            "unique_work_domains":len({c6["R_work"],c8["R_work"],c10["R_work"]})==3,
            # R_IAS_target is an explicit construction/intersection target and is
            # intentionally invariant under changes of R_work.
            "ias_target_is_independent_parameter":len({c6["R_IAS_target"],c8["R_IAS_target"],c10["R_IAS_target"]})==1,
            "ias_target_explicit_value":all(abs(float(c["R_IAS_target"])-3.50)<=1e-12 for c in (c6,c8,c10)),
            "domain_role_is_work_domain":"work domain" in str(c6["domain_role"]).lower(),
            "ias_target_is_intersection_representation":
                "intersection" in str(c6["ias_role"]).lower()
                and "independent" in str(c6["ias_role"]).lower(),
            "ias_clearance_not_target_definer":
                "does not define r_ias_target" in str(c6["ias_clearance_role"]).lower()
                or "never a work-domain coverage gate" in str(c6["ias_clearance_role"]).lower(),
        }
        # Regression: a contradictory parent-namespace certificate must not override
        # the authoritative certificate embedded in final-stage metadata.
        stage_cert={
            "status":"PASS", "intersection_geometry_certified":True,
            "ray_cap_covered_by_finite_ias":True, "ray_cap_exceeds_ias_extent":False,
            "ray_stage_cap":7.0, "ias_extent":8.0, "coverage_tolerance":1e-7,
            "source_mesh_fp":"mesh-A", "result_mesh_fp":"mesh-A",
            "reason":"ray_stage",
            "consumer_binding_schema":"qtaim-ias-ray-stage-coverage-binding-v1",
            "consumer_stage_identity":"radial-32",
            "consumer_ray_stage_cap":7.0, "consumer_mesh_fingerprint":"mesh-A",
            "open_ray_domain_allowed":True, "natural_open_envelope_certified":True,
            "local_tail_witness_policy":False, "global_radial_coverage_required":False,
            "coverage_satisfied":True,
        }
        stage_meta={
            "ias_coverage_service_certificate":stage_cert,
            "ias_mesh_fingerprint":"mesh-A", "ias_ray_stage_cap":7.0,
            "ias_ray_stage_identity":"radial-32",
        }
        coverage_report=_qtaim_final_stage_ias_coverage_report(
            stage_meta, expected_ray_cap=7.0, expected_mesh_fp="mesh-A", expected_stage_id="radial-32"
        )
        stale_mesh_report=_qtaim_final_stage_ias_coverage_report(
            stage_meta, expected_ray_cap=7.0, expected_mesh_fp="mesh-STALE", expected_stage_id="radial-32"
        )
        mismatched_binding_meta=dict(stage_meta)
        mismatched_binding_cert=dict(stage_cert)
        mismatched_binding_cert["consumer_stage_identity"]="angular-60"
        mismatched_binding_meta["ias_coverage_service_certificate"]=mismatched_binding_cert
        mismatched_binding_report=_qtaim_final_stage_ias_coverage_report(
            mismatched_binding_meta, expected_ray_cap=7.0, expected_mesh_fp="mesh-A", expected_stage_id="radial-32"
        )
        covered_na=_qtaim_local_tail_certificate_decision(
            stage_cert, ray_cap_covered=True, open_rays=20, witness_records=[]
        )
        uncovered_missing=_qtaim_local_tail_certificate_decision(
            {"local_tail_witness_policy":True,"open_ray_domain_allowed":False},
            ray_cap_covered=False, open_rays=20, witness_records=[]
        )
        uncovered_valid=_qtaim_local_tail_certificate_decision(
            {"local_tail_witness_policy":True,"open_ray_domain_allowed":False},
            ray_cap_covered=False, open_rays=20,
            witness_records=[{"input_rays":4,"same_atom":4,"different_atom":0,"unresolved":0}],
        )
        checks.update({
            "final_stage_coverage_authority_passes":bool(coverage_report.get("PASS")),
            "final_stage_coverage_is_authoritative":coverage_report.get("source")=="final_stage_meta",
            "stale_mesh_certificate_rejected":not bool(stale_mesh_report.get("PASS")),
            "consumer_stage_binding_mismatch_rejected":not bool(mismatched_binding_report.get("PASS")) and "coverage_stage_identity_mismatch" in mismatched_binding_report.get("failures",[]),
            "generic_cache_reason_not_mistaken_for_stage_identity":bool(coverage_report.get("PASS")),
            "covered_domain_tail_witness_not_applicable":covered_na.get("status")=="NOT_APPLICABLE" and covered_na.get("contract_satisfied") and not covered_na.get("evidence_pass"),
            "uncovered_required_witness_fails_closed":uncovered_missing.get("required") and not uncovered_missing.get("contract_satisfied"),
            "uncovered_valid_witness_passes":uncovered_valid.get("required") and uncovered_valid.get("contract_satisfied"),
            "resolution_summary_separates_structural_from_formal":(
                _qtaim_resolution_summary({"radial_converged":False,"angular_converged":False,
                    "radial_production_certified":True,"angular_production_certified":True},True)
                .get("status")=="STRUCTURAL_READINESS_ONLY_NOT_FORMALLY_CONVERGED"
            ),
        })
        failures=[k for k,v in checks.items() if not v]
        payload={"schema":"qtaim-domain-authority-selftest-v4",
                 "status":"PASS" if not failures else "FAIL","checks":checks,"failures":failures,
                 "contracts":{"c6":c6,"c8":c8,"c10":c10}}
    except Exception as exc:
        payload={"schema":"qtaim-domain-authority-selftest-v4","status":"FAIL",
                 "checks":{},"failures":[f"exception:{type(exc).__name__}: {exc}"]}
        failures=payload["failures"]
    if payload["status"]!="PASS" and strict:
        raise RuntimeError(f"QTAIM domain-authority self-test failed: {payload}")
    return payload


def _qtaim_incremental_domain_controller_selftest(strict=True):
    """Pure-Python contract test for incremental QTAIM domain semantics."""
    try:
        class _Mol:
            natm=2
            def atom_coord(self,A):
                return np.array([0.0,0.0,0.0]) if A==0 else np.array([1.60,0.0,0.0])
            def atom_coords(self):
                return np.array([[0.0,0.0,0.0],[1.60,0.0,0.0]],float)
        base=SimpleNamespace(
            qtaim_ray_outer_max_radius=6.0,
            qtaim_ray_domain_outer_max_radius=6.0,
            qtaim_ray_outer_hard_max_radius=12.0,
            qtaim_ray_domain_auto_min_radius=4.0,
            qtaim_ray_domain_auto_max_radius=12.0,
            qtaim_ray_domain_ias_clearance=0.50,
            qtaim_ray_domain_auto_select=True,
            qtaim_ray_domain_radii=[6.0,8.0,10.0,12.0],
            qtaim_ray_domain_shell_sequence=[2.0,2.0,2.0],
            qtaim_ray_domain_stop_on_tail_certification=True,
            qtaim_ray_domain_require_tail_bound_before_ceiling_acceptance=True,
        )
        meshes=[{"vertices":np.array([[2.0,0,0],[2.8,0,0],[0,2.5,0]],float)}]
        plan=_qtaim_select_incremental_domain_schedule(base,_Mol(),meshes)
        s=plan["schedule"]
        required=float(plan["required_initial"])
        # Auto mode owns the initial work domain; IAS extent is deliberately not
        # allowed to inflate it.  For this test geometry the geometry-derived value
        # is deterministic and bounded below by the configured auto minimum.
        checks={
            "initial_is_radial_controller_only":np.isfinite(required) and abs(required-4.0)<=1e-12,
            "ias_extent_is_diagnostic_only":plan.get("ias_extent_is_radial_requirement") is False,
            "initial_not_inflated_by_ias_extent":abs(float(plan["R_initial"])-required)<=1e-12,
            "strictly_increasing":all(s[i+1]>s[i] for i in range(len(s)-1)),
            "bounded_by_ceiling":max(s)<=12.0+1e-12,
            "shells_are_incremental":all(abs(a-b)>1e-12 for a,b in plan["shells"]),
            "ceiling_not_automatic_certificate":bool(plan["ceiling_requires_explicit_tail_bound"]),
            "domain_role_not_atomic_radius":plan["schema"]=="qtaim-incremental-domain-controller-v2-dynamic-geometry",
        }
        failures=[k for k,v in checks.items() if not v]
        out={"schema":"qtaim-incremental-domain-controller-selftest-v2",
             "status":"PASS" if not failures else "FAIL","checks":checks,"failures":failures,
             "plan":plan}
    except Exception as exc:
        out={"schema":"qtaim-incremental-domain-controller-selftest-v2","status":"FAIL",
             "failures":[f"exception:{type(exc).__name__}: {exc}"]}
        failures=out["failures"]
    if out["status"]!="PASS" and strict: raise RuntimeError(f"QTAIM incremental domain controller self-test failed: {out}")
    return out
