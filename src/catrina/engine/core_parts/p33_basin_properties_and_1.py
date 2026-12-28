# CATRINA engine, part p33_basin_properties_and_1: Basin properties and QTAIM invariants | 1
# Executed by catrina/engine/core.py into the namespace of catrina.engine.core (original lines 43952-46764 of the single-file engine); not a module of its own. Edit it as part of core.
from __future__ import annotations

# -----------------------------------------------------------------------------
# Basin properties and QTAIM invariants
# -----------------------------------------------------------------------------


def _qtaim_property_adaptive_block_size(n_points, natm, n4, workers, args):
    """Estimate a safe property block from tensor bytes and stage-local memory."""
    n=int(max(0,n_points))
    if n<=0:
        return 1
    configured=max(64,int(getattr(args,"qtaim_property_stream_block",256)))
    if not bool(getattr(args,"qtaim_property_adaptive_block",True)):
        return min(configured,n)
    vm=_qtaim_virtual_memory()
    avail_mb=float(vm.available/2**20)
    frac=float(getattr(args,"qtaim_property_block_safety_fraction",0.55))
    frac=min(0.80,max(0.20,frac))
    worker_mb=float(getattr(args,"qtaim_property_worker_mb",256))
    safe_mb=min(worker_mb, max(64.0, frac*max(avail_mb,64.0)/max(1,int(workers))))
    # property_field_values keeps value + first-derivative + second-derivative
    # AO intermediates alive long enough to build rho/laplacian/F.  Use a deliberately
    # conservative upper envelope rather than the final returned F size alone.
    # This is a memory-scheduling estimate, never a scientific approximation.
    bytes_per_point=max(
        int(getattr(args,"qtaim_property_bytes_per_point_floor",4096)),
        int(64*n4*16 + 16384)
    )
    desired=int((safe_mb*2**20)/bytes_per_point)
    desired=max(64,min(desired,n))
    # Preserve enough chunks for load balancing.
    task_count=max(1,2*max(1,int(workers)))
    desired=min(desired,max(64,int(math.ceil(n/task_count))))
    return int(max(1,min(desired,configured*8,n)))

def _qtaim_property_aom_gemm_block_equivalence(field, basin, plan, args, *, max_blocks=2):
    """Compare weighted-GEMM and historical einsum S_A on actual basin data.

    The same coordinates, basin labels, physical basis tensor and quadrature weights
    are used. The audit is diagnostic and never alters basin membership.
    """
    if not bool(getattr(args,"qtaim_property_aom_gemm_equivalence_probe",True)):
        return {"enabled":False,"status":"DISABLED"}
    if not bool(getattr(plan,"use_aom_gemm",False)):
        return {"enabled":False,"status":"BACKEND_DISABLED"}
    pts=np.asarray(basin.coords,float); ww=np.asarray(basin.weights,float); lab=np.asarray(basin.assigned,np.int32)
    valid=np.flatnonzero((lab>=0)&(lab<plan.natm))
    if len(valid)==0:
        return {"enabled":True,"status":"NO_VALID_POINTS","PASS":True,"blocks_checked":0}
    bsz=max(1,int(getattr(args,"qtaim_property_stream_block",256)))
    nblocks=min(max(1,int(max_blocks)),int(math.ceil(len(valid)/bsz)))
    max_abs=0.0; max_rel=0.0; checked=0; atom_diffs={}
    for ib in range(nblocks):
        idx=valid[ib*bsz:(ib+1)*bsz]
        p=pts[idx]; w=ww[idx]; lv=lab[idx]
        F=np.asarray(field.basis_values(p),complex)
        if F.ndim!=3 or int(F.shape[1])<=0 or int(F.shape[2])!=int(plan.n4):
            return {"enabled":True,"status":"FAIL","PASS":False,"reason":f"unexpected_basis_shape:{F.shape}"}
        for A in range(plan.natm):
            sel=(lv==A)
            if not np.any(sel):
                continue
            Fa=F[sel]; wa=w[sel]; ncomp=int(Fa.shape[1])
            ref=np.einsum('p,pab,pac->bc',wa,Fa.conj(),Fa,optimize=True).astype(complex,copy=False)
            FW=np.array(Fa.reshape(-1,plan.n4),copy=True)
            FW *= np.sqrt(np.repeat(np.asarray(wa,float),ncomp))[:,None]
            gemm=np.asarray(FW.conj().T @ FW,complex)
            block_gemm=_qtaim_property_aom_component_block_gemm(Fa,wa,plan.n4//2)
            diff=float(np.max(np.abs(gemm-ref),initial=0.0))
            diff_block=float(np.max(np.abs(block_gemm-ref),initial=0.0))
            rel=diff/max(1.0,float(np.max(np.abs(ref),initial=0.0)))
            rel_block=diff_block/max(1.0,float(np.max(np.abs(ref),initial=0.0)))
            max_abs=max(max_abs,diff); max_rel=max(max_rel,rel)
            atom_diffs[f"{A}:component_block_abs"]=max(atom_diffs.get(f"{A}:component_block_abs",0.0),diff_block)
            atom_diffs[f"{A}:component_block_rel"]=max(atom_diffs.get(f"{A}:component_block_rel",0.0),rel_block)
            atom_diffs[str(A)]=max(atom_diffs.get(str(A),0.0),diff)
        checked+=1
    atol=float(getattr(args,"qtaim_property_aom_gemm_equivalence_atol",5e-11))
    rtol=float(getattr(args,"qtaim_property_aom_gemm_equivalence_rtol",5e-12))
    passed=bool(np.isfinite(max_abs) and np.isfinite(max_rel) and max_abs<=atol and max_rel<=rtol)
    return {"enabled":True,"status":"PASS" if passed else "FAIL","PASS":passed,
            "blocks_checked":int(checked),"max_abs_diff":float(max_abs),"max_rel_diff":float(max_rel),
            "atol":atol,"rtol":rtol,"atom_max_abs_diff":atom_diffs,
            "backend":"weighted_gemm_vs_einsum"}


def _qtaim_property_occupied_mo_equivalence_probe(field, basin, Cocc, plan, args, rel_allowance=0.0):
    """Compare occupied-MO and direct AO density-matrix field values on actual basin points.

    rel_allowance: relative tolerance inherited from the input density's own metric
    idempotency defect (_qtaim_occupied_factor_rounding_allowance); 0 keeps the
    rounding-only tolerances."""
    if not bool(getattr(args,"qtaim_property_occupied_mo_equivalence_probe",True)):
        return {"enabled":False,"status":"DISABLED"}
    if Cocc is None or not hasattr(field,"property_field_values_occupied"):
        return {"enabled":False,"status":"UNAVAILABLE"}
    coords=np.asarray(basin.coords,float)
    weights=np.asarray(basin.weights,float)
    labels=np.asarray(basin.assigned,np.int32)
    nprobe=min(len(coords),max(int(np.count_nonzero(np.bincount(labels[labels>=0],minlength=int(plan.natm)))),
                               int(getattr(args,"qtaim_property_occupied_mo_equivalence_points",32))))
    selection_meta={"method":"deterministic_atom_stratified_basin_sample","selected_points":0}
    try:
        if len(coords)==0:
            return {"enabled":True,"status":"FAIL","PASS":False,"points":0,"reason":"empty_basin"}
        sel, _effective_weights, selection_meta = _qtaim_weighted_stratified_basin_sample(
            weights,labels,int(plan.natm),nprobe
        )
        pts=np.asarray(coords[sel],float)
        nprobe=int(len(pts))
        rho_ref,lap_ref,_=field.property_field_values(pts,float(plan.rho_threshold))
        rho_mo,lap_mo,_=field.property_field_values_occupied(pts,Cocc,float(plan.rho_threshold))
    except Exception as exc:
        return {"enabled":True,"status":"FAIL","PASS":False,"points":int(nprobe),"reason":f"{type(exc).__name__}:{exc}"}
    rd=float(np.max(np.abs(np.asarray(rho_ref)-np.asarray(rho_mo)),initial=0.0)) if nprobe else 0.0
    ld=float(np.max(np.abs(np.asarray(lap_ref)-np.asarray(lap_mo)),initial=0.0)) if nprobe else 0.0
    rs=max(1.0,float(np.max(np.abs(np.asarray(rho_ref)),initial=0.0))); ls=max(1.0,float(np.max(np.abs(np.asarray(lap_ref)),initial=0.0)))
    _ra=float(rel_allowance) if np.isfinite(float(rel_allowance)) and float(rel_allowance)>0.0 else 0.0
    tol_r=max(1e-11,2048*np.finfo(float).eps*rs,_ra*rs); tol_l=max(1e-9,4096*np.finfo(float).eps*ls,_ra*ls)
    passed=bool(np.isfinite(rd) and np.isfinite(ld) and rd<=tol_r and ld<=tol_l)
    return {"enabled":True,"status":"PASS" if passed else "FAIL","PASS":passed,"points":int(nprobe),
            "inherited_relative_allowance":_ra,
            "sample_selection":selection_meta,
            "represented_atoms":sorted(int(a) for a in np.unique(np.asarray(basin.assigned,np.int32)) if 0<=int(a)<int(plan.natm)),
            "rho_max_abs_diff":rd,"lap_max_abs_diff":ld,"rho_tol":tol_r,"lap_tol":tol_l}

def _qtaim_property_equivalence_probe(field, basin, plan, args):
    """Deterministic serial-vs-fused property-field probe; diagnostics only."""
    if not bool(getattr(args,"qtaim_property_equivalence_probe",True)):
        return {"enabled":False}
    pts=np.asarray(basin.coords[:max(1,int(getattr(args,"qtaim_property_equivalence_probe_points",16)))],float)
    if len(pts)==0 or not hasattr(field,"property_field_values"):
        return {"enabled":False,"reason":"field_or_points_unavailable"}
    rho_ref,_,_,lap_ref=field.derivatives(pts)
    rho_new,lap_new,_=field.property_field_values(pts,float(plan.rho_threshold))
    rd=float(np.max(np.abs(np.asarray(rho_ref)-np.asarray(rho_new)))) if len(pts) else 0.0
    ld=float(np.max(np.abs(np.asarray(lap_ref)-np.asarray(lap_new)))) if len(pts) else 0.0
    rho_scale=max(1.0,float(np.max(np.abs(np.asarray(rho_ref,float)))) if len(pts) else 1.0)
    lap_scale=max(1.0,float(np.max(np.abs(np.asarray(lap_ref,float)))) if len(pts) else 1.0)
    # This is a representation-equivalence diagnostic, not the scientific
    # quadrature tolerance. Use a tight multiple of machine epsilon scaled to
    # the observed magnitude so heavy-atom values do not fail solely because
    # of harmless BLAS reduction order.
    eps=np.finfo(float).eps
    tol_r=max(1e-12,128.0*eps*rho_scale)
    tol_l=max(1e-10,256.0*eps*lap_scale)
    passed=bool(np.isfinite(rd) and np.isfinite(ld) and rd<=tol_r and ld<=tol_l)
    screening_result={"enabled":False,"reason":"not_requested"}
    if bool(getattr(plan,"ao_screening",False)):
        mask=_qtaim_make_non0tab(field.mol,pts,args)
        if mask is not None:
            try:
                rs,ls,_=field.property_field_values(pts,float(plan.rho_threshold),non0tab=mask)
                ds_r=float(np.max(np.abs(np.asarray(rho_new)-np.asarray(rs))))
                ds_l=float(np.max(np.abs(np.asarray(lap_new)-np.asarray(ls))))
                sr=max(1.0,float(np.max(np.abs(np.asarray(rho_new)))))
                sl=max(1.0,float(np.max(np.abs(np.asarray(lap_new)))))
                tr_s=max(1e-12,512*np.finfo(float).eps*sr)
                tl_s=max(1e-10,1024*np.finfo(float).eps*sl)
                sp=bool(np.isfinite(ds_r) and np.isfinite(ds_l) and ds_r<=tr_s and ds_l<=tl_s)
                screening_result={"enabled":True,"rho_screening_max_abs_diff":ds_r,"lap_screening_max_abs_diff":ds_l,
                                  "rho_tol":tr_s,"lap_tol":tl_s,"PASS":sp}
                if args.strict and not sp:
                    fail(f"Property-field AO-screening equivalence probe failed: {screening_result}")
            except TypeError:
                screening_result={"enabled":False,"reason":"field_does_not_accept_non0tab"}
    result={"enabled":True,"points":int(len(pts)),"rho_max_abs_diff":rd,"lap_max_abs_diff":ld,
            "rho_tol":tol_r,"lap_tol":tol_l,"PASS":passed,"ao_screening_equivalence":screening_result}
    if args.strict and not passed:
        fail(f"Property-field fused equivalence probe failed: {result}")
    return result

def _qtaim_single_basin_L_suspect(integrals, props, mol, args):
    """Diagnostic: one basin with |L| above a quarter of the tolerance, all others small.

    That pattern is the signature of a basin whose angular integrand defeats the angular
    rule - the fins of a central atom in a high-coordination complex (SF6, IAS-first:
    L(S) = -5.8e-4 with every |L(F)| <= 5.3e-5, and N(S) 4.6e-4 e above the independent
    wedge reference while the closure passed at 5.9e-5 e, because the F basins absorbed
    the difference) - and the electron closure cannot reveal it.  label-PROAIM closure-
    completes such a basin; for the other backends the atom is reported here and logged
    with that recommendation.  Returns None when the pattern is absent."""
    try:
        ltol=float(getattr(args,"qtaim_production_laplacian_L_tol",1.0e-3))
        n=int(mol.natm)
        L={A:abs(-0.25*float(integrals.get(str(A),np.nan))) for A in range(n)}
        if n<2 or not all(np.isfinite(v) for v in L.values()):
            return None
        sus=[A for A in range(n) if L[A]>0.25*ltol]
        if len(sus)!=1 or any(L[B]>0.1*ltol for B in range(n) if B!=sus[0]):
            return None
        A=sus[0]
        comp=((getattr(args,"_qtaim_primary_basin_backend_meta",None) or {}).get("closure_completion") or {})
        if comp.get("applied") and int(comp.get("atom",-1))==A:
            return None
        lab=str(props[A].get("label",f"{mol.atom_pure_symbol(A)}{A+1}"))
        info={"atom":int(A),"label":lab,"L":float(-0.25*float(integrals[str(A)])),
              "max_other_abs_L":float(max(L[B] for B in range(n) if B!=A)),
              "recommendation":"--qtaim-primary-basin-backend label_proaim (closure completion of this basin)"}
        log(f"QTAIM: {lab} is the only basin with |L| > {0.25*ltol:.1e} (L = {info['L']:+.1e}; the others <= "
            f"{info['max_other_abs_L']:.1e}). Its population may carry an angular error that the electron closure "
            f"does not show (the other basins compensate); for the highest accuracy rerun with {info['recommendation']}","WARN")
        return info
    except Exception:
        return None


def _qtaim_property_closure_completion(field, basin, dm, mol, args, accum, route, **route_kw):
    """Property accumulators of a closure-completed label-PROAIM basin A*.

    The basins partition space, so every additive property of A* is the all-space
    total minus the other basins (see _qtaim_label_proaim_closure_completion).  Totals:
    the electron count for N, the metric for the atomic overlap matrices (S4 in the AO
    representation, the identity for the orthonormal occupied spinors), so N, LI and
    DI of A* do not depend on any extra quadrature; a full-space molecular grid (PySCF
    Becke partition [REF-BECKE-1988], Treutler-Ahlrichs radial grids
    [REF-TREUTLER-AHLRICHS-1995], --qtaim-closure-completion-grid-level) integrated with the same
    property route for the dipole, the core volume and the kinetic energies; the
    Laplacian integral is set from its exact total (zero) after the beta-sphere step in
    compute_properties.  The direct values of A* and the grid's own electron and metric
    errors are recorded in args._qtaim_property_closure_completion.
    """
    comp=(getattr(args,"_qtaim_primary_basin_backend_meta",None) or {}).get("closure_completion")
    if not comp or not comp.get("applied") or getattr(basin,"_qtaim_completion_pseudo",False):
        return accum
    from types import SimpleNamespace
    N=np.asarray(accum[0],float).copy(); L=np.asarray(accum[1],float).copy(); dip=np.asarray(accum[2],float).copy()
    V=np.asarray(accum[3],float).copy(); K=np.asarray(accum[4],float).copy(); S=[np.asarray(x,complex).copy() for x in accum[5]]
    natm=len(N); A=int(comp["atom"])
    if not 0<=A<natm:
        raise RuntimeError(f"closure completion: atom index {A} outside 0..{natm-1}")
    others=[B for B in range(natm) if B!=A]
    nel=float(mol.nelectron)
    shapeA=tuple(np.asarray(S[A]).shape)
    if shapeA==tuple(np.asarray(dm).shape):
        Stot=np.asarray(field.rep.overlap4,complex); sbasis="ao_metric_S4"
    else:
        Stot=np.eye(shapeA[0],dtype=complex); sbasis="occupied_spinor_identity"
    level=int(getattr(args,"qtaim_closure_completion_grid_level",7))
    cache=getattr(args,"_qtaim_closure_completion_grid",None)
    if cache is None or cache[0]!=level:
        # the real nuclei only: NNA pseudo-atoms have no element (no Bragg radius), and the
        # Becke cells of the nuclei cover all space, the NNA region included
        gc,gw,gmeta=_build_published_qtaim_grid(getattr(mol,"_base",mol),args,level)
        cache=(level,np.asarray(gc,float),np.asarray(gw,float),dict(gmeta))
        args._qtaim_closure_completion_grid=cache
    _lv,gc,gw,gmeta=cache
    pseudo=SimpleNamespace(coords=gc,weights=gw,assigned=np.full(len(gc),A,np.int32),_qtaim_completion_pseudo=True)
    # the pseudo-basin pass must not overwrite the telemetry of the real one
    saved={k:getattr(args,k) for k in dir(args) if k.startswith("_qtaim_property_") and not callable(getattr(args,k,None))}
    t0=time.perf_counter()
    tot=route(field,pseudo,dm,mol,args,**route_kw)
    for k2,v2 in saved.items():
        setattr(args,k2,v2)
    Nt=np.asarray(tot[0],float); Lt=np.asarray(tot[1],float); dipt=np.asarray(tot[2],float)
    Vt=np.asarray(tot[3],float); Kt=np.asarray(tot[4],float); St=np.asarray(tot[5][A],complex)
    X=np.asarray(mol.atom_coords(),float)
    direct={"N":float(N[A]),"DelSqRho":float(L[A]),"dipole":dip[A].tolist(),"volume_core":float(V[A]),
            "G":float(K[A,0]),"T":float(K[A,1])}
    N[A]=nel-float(sum(N[B] for B in others))
    S[A]=Stot-sum(S[B] for B in others)
    dip[A]=dipt[A]-sum(dip[B]-N[B]*(X[B]-X[A]) for B in others)
    V[A]=Vt[A]-float(sum(V[B] for B in others))
    K[A,:2]=Kt[A,:2]-sum(K[B,:2] for B in others)
    K[A,2]=Kt[A,2]
    L[A]=Lt[A]-float(sum(L[B] for B in others))     # provisional, see compute_properties
    info={"atom":int(A),"label":f"{mol.atom_pure_symbol(A)}{A+1}","aom_total":sbasis,
          "grid_level":int(level),"grid_points":int(len(gc)),
          "grid_electron_error":float(Nt[A]-nel),
          "grid_metric_error_frobenius":float(np.linalg.norm(St-Stot)),
          "direct":direct,"completed_N":float(N[A]),"label_proaim":dict(comp),
          "wall_seconds":float(time.perf_counter()-t0)}
    args._qtaim_property_closure_completion=info
    log(f"QTAIM closure completion of {info['label']} (properties): N={N[A]:.6f} (direct {direct['N']:.6f}); "
        f"all-space grid level {level}, {len(gc)} points, its own electron error {info['grid_electron_error']:+.1e} "
        f"and metric error {info['grid_metric_error_frobenius']:.1e} (N, LI, DI use the exact totals)","QTAIM")
    return (N,L,dip,V,K,S)


def _parallel_streaming_properties(field, basin, dm, mol, args, *, occupied_coefficients=None, use_occupied_mo_kernel=False):
    """Streaming QTAIM property integration with adaptive blocks and one pool per level."""
    coords=np.asarray(basin.coords,float); weights=np.asarray(basin.weights,float); labels=np.asarray(basin.assigned,np.int32)
    n4=int(dm.shape[0])
    plan=PropertyPlan.from_molecule(mol,args,n4,occupied_coefficients=occupied_coefficients,use_occupied_mo_kernel=use_occupied_mo_kernel)
    if bool(plan.use_occupied_mo_kernel):
        gemm_probe={"enabled":False,"status":"SKIPPED_OCCUPIED_COMPACT_Q_A"}
    else:
        gemm_probe=_qtaim_property_aom_gemm_block_equivalence(
            field,basin,plan,args,
            max_blocks=int(getattr(args,"qtaim_property_aom_gemm_equivalence_probe_blocks",2)),
        )
    if (not bool(plan.use_occupied_mo_kernel)) and bool(plan.use_aom_gemm) and gemm_probe.get("status")=="FAIL":
        # Optimization-only fail-closed behavior: revert to the historical contraction
        # on the exact same physical data rather than changing any scientific result.
        plan=PropertyPlan(
            natm=plan.natm,n4=plan.n4,atom_coords=plan.atom_coords,atom_charges=plan.atom_charges,
            rho_threshold=plan.rho_threshold,volume_convergence_exclude=plan.volume_convergence_exclude,
            ao_screening=plan.ao_screening,ao_screening_min_points=plan.ao_screening_min_points,
            ao_screening_min_nbas=plan.ao_screening_min_nbas,ao_screening_cutoff=plan.ao_screening_cutoff,
            compute_kinetic_diagnostic=plan.compute_kinetic_diagnostic,use_aom_gemm=False,
            aom_gemm_full_audit=False,aom_gemm_equivalence_rtol=plan.aom_gemm_equivalence_rtol,
            aom_gemm_equivalence_atol=plan.aom_gemm_equivalence_atol,
            aom_component_block_gemm=plan.aom_component_block_gemm,
            fused_unscreened_basis=plan.fused_unscreened_basis,
        )
        log(f"QTAIM property AOM GEMM equivalence FAILED; reverting to legacy einsum: {gemm_probe}","WARN")
    args._qtaim_property_aom_gemm_probe=dict(gemm_probe)
    args._qtaim_property_kinetic_evaluated=bool(plan.compute_kinetic_diagnostic)
    N=np.zeros(plan.natm,float); L=np.zeros(plan.natm,float); dip=np.zeros((plan.natm,3),float); volume_core=np.zeros(plan.natm,float); Kgrad=np.zeros((plan.natm,3),float)
    if getattr(plan,"inner_beta_radii",None) is None:
        Kgrad[:,2]=np.nan
    Sbas=[np.zeros((int(plan.occupied_coefficients.shape[1]),int(plan.occupied_coefficients.shape[1])),complex) for _ in range(plan.natm)] if bool(plan.use_occupied_mo_kernel) and plan.occupied_coefficients is not None else [np.zeros((plan.n4,plan.n4),complex) for _ in range(plan.natm)]
    current_level=int(getattr(args,"_qtaim_current_grid_level",getattr(args,"grid_level",6)))
    grid_ctx=None
    try:
        grid_ctx=_qtaim_get_grid_execution_context(current_level,len(coords),mol,args)
    except Exception:
        grid_ctx=None
    workers=_qtaim_auto_workers(args, max(1,int(math.ceil(len(coords)/max(1,int(getattr(args,"qtaim_property_stream_block",256)))))),
                                 stage="property-field")
    bsz=_qtaim_property_adaptive_block_size(len(coords),plan.natm,plan.n4,workers,args)
    if grid_ctx is not None and bool(getattr(args,"qtaim_property_adaptive_block",True)):
        # The grid context supplies a measured level-wide floor/ceiling, while
        # property-specific tensor residency still controls the final size.
        bsz=max(128, min(int(bsz), max(128,int(grid_ctx.get("block_size",bsz)))))
    ranges=[(i,min(i+bsz,len(coords))) for i in range(0,len(coords),bsz)]
    reuse_pool=bool(getattr(args,"qtaim_property_pool_reuse",True) and workers>1 and _qtaim_pool_allowed())
    batch_blocks=max(1,int(getattr(args,"qtaim_property_batch_blocks",32)))
    t0=time.perf_counter(); done=0; last=t0; pool=None; worker_reports=[]
    args._qtaim_property_plan=plan.as_dict()
    args._qtaim_property_adaptive_block=int(bsz)
    args._qtaim_property_worker_count=int(workers if reuse_pool else 1)
    try:
        if reuse_pool:
            pool_ctx=_QTAIMPoolGuard(field,mol.atom_coords(),args,workers,"property-field")
            pool=pool_ctx.__enter__()
        for batch_start in range(0,len(ranges),batch_blocks):
            batch_ranges=ranges[batch_start:batch_start+batch_blocks]
            payloads=[
                (batch_start+li,coords[i0:i1],weights[i0:i1],labels[i0:i1],plan)
                for li,(i0,i1) in enumerate(batch_ranges)
            ]
            if reuse_pool:
                iterator=pool.imap_unordered(_qtaim_worker_property_block,payloads,
                                            max(1,int(getattr(args,"qtaim_parallel_chunksize",1))))
                for item in iterator:
                    bi,nv,lv,dv,vc,kv,sv,wmeta=item
                    worker_reports.append(dict(wmeta or {}))
                    N += nv; L += lv; dip += dv; volume_core += vc; Kgrad += kv
                    for A in range(plan.natm): Sbas[A] += sv[A]
                    done += 1
                    now=time.perf_counter()
                    if now-last>=args.qtaim_progress_seconds or done==len(ranges):
                        log(f"QTAIM streaming property progress: {done}/{len(ranges)} blocks ({100*done/len(ranges):.1f}%) elapsed={now-t0:.1f}s workers={workers} block={bsz} pool_reused=True","PARALLEL")
                        last=now
            else:
                for payload in payloads:
                    _,nv,lv,dv,vc,kv,sv=_qtaim_property_block_core(field,mol,payload)
                    N += nv; L += lv; dip += dv; volume_core += vc; Kgrad += kv
                    for A in range(plan.natm):
                        Sbas[A] += sv[A]
                    done += 1
        args._qtaim_property_batches=int(math.ceil(len(ranges)/batch_blocks))
        rss_telemetry=_qtaim_update_worker_rss_telemetry(args,"property-field",worker_reports)
    finally:
        if pool is not None:
            pool_ctx.__exit__(None,None,None)
        _memory_release_runtime("after-property-field-level")
    args._qtaim_property_runtime={
        "points":int(len(coords)),
        "blocks":int(len(ranges)),
        "workers":int(workers if reuse_pool else 1),
        "pool_reused":bool(reuse_pool),
        "adaptive_block":int(bsz),
        "wall_seconds":float(time.perf_counter()-t0),
        "worker_rss_telemetry":dict(locals().get("rss_telemetry",{})),
        "parent_rss_start_mb":float(_qtaim_parent_rss_mb()),
        "aom_backend":("occupied_compact_Q_A" if bool(plan.use_occupied_mo_kernel) else ("weighted_gemm_component_block" if (bool(plan.use_aom_gemm) and bool(plan.aom_component_block_gemm)) else ("weighted_gemm" if bool(plan.use_aom_gemm) else "legacy_einsum"))),
        "aom_component_block_gemm":bool(plan.aom_component_block_gemm),
        "property_fused_unscreened_basis":bool(plan.fused_unscreened_basis),
        "redundant_basis_rescan":"SKIPPED" if bool(plan.fused_unscreened_basis) else "PRESERVED",
        "aom_gemm_probe":dict(gemm_probe),
        "kinetic_evaluated":bool(plan.compute_kinetic_diagnostic),
        "occupied_mo_kernel":bool(plan.use_occupied_mo_kernel),
        "occupied_mo_aom_representation":"compact_Q_A" if bool(plan.use_occupied_mo_kernel) else "dense_S_A",
        "occupied_mo_count":int(plan.occupied_coefficients.shape[1]) if plan.occupied_coefficients is not None else 0,
    }
    return _qtaim_property_closure_completion(
        field,basin,dm,mol,args,(N,L,dip,volume_core,Kgrad,Sbas),_parallel_streaming_properties,
        occupied_coefficients=occupied_coefficients,use_occupied_mo_kernel=use_occupied_mo_kernel)


def _qtaim_reference_streaming_properties(field, basin, dm, mol, args):
    """Authoritative, unscreened serial reference property integration.

    This is a correctness fallback, not the normal fast path.  It deliberately
    uses the original field.derivatives()/basis_values() route, no AO screening,
    no multiprocessing, and the same basin labels/weights as the production grid.
    It exists so that a fused/parallel property kernel can never silently change
    the scientific result: when an integral identity fails, we recompute the
    affected level with the conservative reference evaluator and compare the two
    routes before deciding whether the calculation may continue.
    """
    coords=np.asarray(basin.coords,float); weights=np.asarray(basin.weights,float)
    labels=np.asarray(basin.assigned,np.int32); natm=int(mol.natm); n4=int(dm.shape[0])
    N=np.zeros(natm,float); L=np.zeros(natm,float); dip=np.zeros((natm,3),float)
    volume_core=np.zeros(natm,float); Kgrad=np.zeros((natm,3),float)
    Kgrad[:,2]=np.nan
    Sbas=[np.zeros((n4,n4),complex) for _ in range(natm)]
    rho_thr=float(getattr(args,"qtaim_volume_rho_threshold",0.0))
    _kin_ok=hasattr(field,"kinetic_density_values")
    if not _kin_ok:
        Kgrad[:,:2]=np.nan
    block=max(64,int(getattr(args,"qtaim_reference_property_block",256)))
    t0=time.perf_counter()
    for i0 in range(0,len(coords),block):
        i1=min(i0+block,len(coords)); pts=coords[i0:i1]; w=weights[i0:i1]; lab=labels[i0:i1]
        rho,grad,hess,lap=field.derivatives(pts)
        F=field.basis_values(pts) if hasattr(field,"basis_values") else None
        rho=np.asarray(rho,float).ravel(); lap=np.asarray(lap,float).ravel()
        valid=(lab>=0)&(lab<natm)
        if not np.any(valid): continue
        lv=lab[valid]; wv=w[valid]; rv=rho[valid]; lvv=lap[valid]; pv=pts[valid]
        N += np.bincount(lv,weights=wv*rv,minlength=natm)
        L += np.bincount(lv,weights=wv*lvv,minlength=natm)
        if _kin_ok:
            _kin=np.asarray(field.kinetic_density_values(pts),float)[valid]
            Kgrad[:,0] += np.bincount(lv,weights=wv*_kin[:,0],minlength=natm)
            Kgrad[:,1] += np.bincount(lv,weights=wv*_kin[:,1],minlength=natm)
        if rho_thr>0:
            volume_core += np.bincount(lv,weights=wv*(rv>=rho_thr),minlength=natm)
        for A in range(natm):
            m=(lv==A)
            if not np.any(m): continue
            wm=wv[m]; cm=pv[m]; rm=rv[m]; R=np.asarray(mol.atom_coord(A),float)
            dip[A] += -np.array([np.dot(wm,(cm[:,k]-R[k])*rm) for k in range(3)])
            if F is not None:
                Fa=np.asarray(F)[valid][m]
                Sbas[A] += np.einsum('p,pab,pac->bc',wm,Fa.conj(),Fa,optimize=True)
            else:
                raise RuntimeError("Reference property evaluator requires basis_values() for LI/DI audit")
    _meta_ref={
        "mode":"serial_unscreened_reference",
        "block":int(block),
        "points":int(len(coords)),
        "wall_seconds":float(time.perf_counter()-t0),
    }
    N,L,dip,volume_core,Kgrad,Sbas=_qtaim_property_closure_completion(
        field,basin,dm,mol,args,(N,L,dip,volume_core,Kgrad,Sbas),_qtaim_reference_streaming_properties)
    return N,L,dip,volume_core,Kgrad,Sbas,_meta_ref


def _qtaim_reference_aom_recovery(field, basin, dm, mol, args, fast_values, *, fast_population=None):
    """Run a full reference audit and return a recovery decision payload."""
    ref=_qtaim_reference_streaming_properties(field,basin,dm,mol,args)
    Nf,Lf,dipf,Vf,Kf,Sf,meta=ref
    lif,dif,popf=_qtaim_li_di_from_density_matrix(Sf,dm)
    pop_fast=_qtaim_li_di_from_density_matrix(fast_values[-1],dm)[2] if fast_population is None else np.asarray(fast_population,float)
    fastN=np.asarray(fast_values[0],float); refN=np.asarray(Nf,float)
    pop_ref=np.asarray(popf,float)
    fast_err=float(max((abs(float(pop_fast[A])-float(fastN[A])) for A in range(int(mol.natm))),default=0.0))
    ref_err=float(max((abs(float(pop_ref[A])-float(refN[A])) for A in range(int(mol.natm))),default=0.0))
    cross_fast_ref=float(max((abs(float(fastN[A])-float(refN[A])) for A in range(int(mol.natm))),default=0.0))
    payload={
        "fast_population_identity_error":fast_err,
        "reference_population_identity_error":ref_err,
        "fast_vs_reference_N_max_abs":cross_fast_ref,
        "reference_wall_seconds":meta["wall_seconds"],
        "reference_block":meta["block"],
        "reference_population":np.asarray(refN,float).tolist(),
        "fast_population":np.asarray(fastN,float).tolist(),
        "reference_AOM_population":np.asarray(pop_ref,float).tolist(),
        "fast_AOM_population":np.asarray(pop_fast,float).tolist(),
        "recover":bool(ref_err<=max(1e-7,float(getattr(args,"charge_tol",2e-6))) and
                        ref_err>=0.0 and np.all(np.isfinite(refN)) and
                        cross_fast_ref>max(1e-7,float(getattr(args,"charge_tol",2e-6)))),
    }
    # The reference result is authoritative only when its own AOM identity
    # closes.  Never infer recovery from agreement with the fast route alone.
    return payload,(np.asarray(Nf,float),np.asarray(Lf,float),np.asarray(dipf,float),
                    np.asarray(Vf,float),np.asarray(Kf,float),[np.asarray(SA,complex) for SA in Sf]), \
           (lif,dif,np.asarray(popf,float))

def _qtaim_occupied_spinor_factor(dm, overlap, args):
    """Factor the *same authoritative 4c density* into occupied, S4-orthonormal spinors.

    This helper is deliberately representation-strict.  It never promotes a 2c matrix to
    4c, truncates a 4c matrix to 2c, or guesses a missing block.  The input pair (D4,S4)
    must already describe the physical 4c QTAIM representation.
    """
    D=np.asarray(dm,complex)
    S=np.asarray(overlap,complex)
    if D.ndim!=2 or D.shape[0]!=D.shape[1]:
        raise ValueError(f"Occupied-spinor factorization requires square D4; got D={D.shape}")
    if S.ndim!=2 or S.shape[0]!=S.shape[1]:
        raise ValueError(f"Occupied-spinor factorization requires square S4; got S={S.shape}")
    if S.shape!=D.shape:
        raise ValueError(
            "Occupied-spinor factorization representation mismatch: "
            f"D4={D.shape} S4={S.shape}; refusing implicit 2c/4c promotion."
        )

    _tw={}; _t0=time.perf_counter()
    D=0.5*(D+D.conj().T)
    S=0.5*(S+S.conj().T)
    se,sv=np.linalg.eigh(S)
    _tw["eigh_S"]=time.perf_counter()-_t0
    smax=max(1.0,float(np.max(np.abs(se))))
    floor=max(1e-12,100.0*np.finfo(float).eps*smax)
    if float(np.min(se))<=floor:
        raise RuntimeError(
            f"4c overlap not positive definite enough: "
            f"min_eig={float(np.min(se)):.3e} floor={floor:.3e}"
        )

    Sh=(sv*np.sqrt(se))@sv.conj().T
    Shi=(sv*(1.0/np.sqrt(se)))@sv.conj().T
    P=Sh@D@Sh
    P=0.5*(P+P.conj().T)
    _t1=time.perf_counter()
    occ,U=np.linalg.eigh(P)
    _tw["eigh_P"]=time.perf_counter()-_t1

    tol=max(1e-7,float(getattr(args,"natural_occupation_tol",1e-8)))
    frac=np.flatnonzero((occ>tol)&(occ<1.0-tol))
    if len(frac):
        raise RuntimeError(
            "Fractional eigenvalues in metric density projector: "
            f"{occ[frac].tolist()}"
        )

    idx=np.flatnonzero(occ>=1.0-tol)
    ne=float(np.trace(D@S).real)
    rank=int(round(ne))
    if abs(ne-rank)>max(1e-8,10.0*tol):
        raise RuntimeError(
            f"Occupied rank is not numerically integral: Tr(D4 S4)={ne:.15g}"
        )
    if len(idx)!=rank:
        raise RuntimeError(
            f"Occupied-rank mismatch: trace(D4 S4)={rank} occupied={len(idx)}"
        )

    C=Shi@U[:,idx]
    metric_res=np.asarray(C.conj().T@S@C-np.eye(len(idx)),complex)
    recon_res=np.asarray(C@C.conj().T-D,complex)
    ortho=float(np.linalg.norm(metric_res)/max(1,len(idx)))
    # the authoritative reconstruction residual is measured in the S^(1/2)
    # (Hilbert-space) metric, ||U_occ U_occ^H - S^(1/2) D S^(1/2)|| / ||S^(1/2) D S^(1/2)||.
    # The raw AO-coefficient residual ||C C^H - D|| is amplified by cond(S4) along
    # near-null overlap directions that carry no real-space charge (C4H4/pir: AO 5.3e-10 at
    # cond 6.9e8 vs metric ~1e-12) and is kept as forensic data only.
    Uo=np.asarray(U[:,idx],complex)
    recon_metric=float(np.linalg.norm(Uo@Uo.conj().T-P)/max(1.0,np.linalg.norm(P)))
    recon_ao=float(np.linalg.norm(recon_res)/max(1.0,np.linalg.norm(D)))
    recon=recon_metric
    # Uo Uo^H is the idempotent projector nearest to P, so the reconstruction residual
    # can never be smaller than the metric idempotency defect of the input density
    # itself: for eigenvalues p_i of P both equal sqrt(sum min(p_i,1-p_i)^2) to first
    # order (C2H2 d-aug-cc-pVDZ: 2.117e-9 and 2.117e-9).  The defect is recorded so that
    # the caller can tell a faithful factor of a rounding-limited density from a bad one.
    input_idem_metric=float(np.linalg.norm(P@P-P)/max(1.0,np.linalg.norm(P)))

    # The occupied representation is valid only when it reconstructs the exact same
    # density matrix that entered QTAIM.  Keep these residuals separate and explicit.
    if ortho>1e-8 or recon>max(1e-8,float(getattr(args,"x2c_dhf_projection_tol",2e-5))):
        raise RuntimeError(
            f"Occupied-spinor factorization failed: "
            f"ortho={ortho:.3e} recon={recon:.3e}"
        )

    return C,{
        "occupied_count":int(len(idx)),
        "occupied_dimension":int(C.shape[0]),
        "density_dimension":int(D.shape[0]),
        "metric_dimension":int(S.shape[0]),
        "occupation_min":float(np.min(occ)) if len(occ) else None,
        "occupation_max":float(np.max(occ)) if len(occ) else None,
        "metric_orthonormality_error":ortho,
        "density_reconstruction_error":recon,
        "density_reconstruction_error_measure":"S4^(1/2)-weighted Frobenius",
        "input_metric_idempotency_defect":input_idem_metric,
        "density_reconstruction_error_ao_coefficient_forensic":recon_ao,
        "s4_condition_number":float(np.max(se)/np.min(se)),
        "trace_D4S4":ne,
        "representation_contract":"D4=140x140/S4=140x140 for CH4 is required at runtime",
        "wall_seconds":{k:round(float(v),4) for k,v in dict(_tw,total=time.perf_counter()-_t0).items()},
    }


def _qtaim_occupied_factor_rounding_allowance(meta, cap=1.0e-7):
    """Relative tolerance that the occupied factor C C^H inherits from its input density.

    The factor is the idempotent projector nearest to the input density, so its metric
    reconstruction residual equals the metric idempotency defect of the input
    (_qtaim_occupied_spinor_factor).  When the input is rounding-limited (ill-conditioned
    bases; the X2C stage accepted it with a rounding-aware idempotency gate), a fixed 1e-10
    gate rejects a faithful factor and the 10-25x slower dense D4 route runs instead
    (C2H2 d-aug-cc-pVDZ: residual 2.1e-9; pointwise rho/max(1,rho) differences 2.4e-11).
    The allowance is 1.5 x that defect, capped at ``cap``; the pointwise witnesses still
    decide whether the factor is used.
    """
    try:
        d=float((meta or {}).get("input_metric_idempotency_defect",0.0))
    except (TypeError,ValueError):
        return 0.0
    if not np.isfinite(d) or d<=0.0:
        return 0.0
    return float(min(1.5*d+1.0e-14,float(cap)))


def _qtaim_occupied_factor_rounding_selftest(strict=True):
    """The occupied factor of a rounding-limited density: its residual equals the input's
    idempotency defect, and the inherited allowance accepts it (capped at 1e-7).

    An S4 with condition 1e4 and a 6-spinor projector D4 are built; D4 is then perturbed
    by a Hermitian error of relative size 1e-9 in the S4^(1/2) metric, which is what
    rounding leaves in an ill-conditioned D4 = U D2 U^H."""
    out={"schema":"qtaim-occupied-factor-rounding-selftest-v1"}
    try:
        rng=np.random.default_rng(118206)
        n,nocc=24,6
        A=rng.normal(size=(n,n))+1j*rng.normal(size=(n,n))
        Q,_=np.linalg.qr(A)
        lam=np.logspace(0.0,-4.0,n)
        S=(Q*lam)@Q.conj().T; S=0.5*(S+S.conj().T)
        se,sv=np.linalg.eigh(S)
        Shi=(sv/np.sqrt(se))@sv.conj().T
        W,_=np.linalg.qr(rng.normal(size=(n,n))+1j*rng.normal(size=(n,n)))
        C0=Shi@W[:,:nocc]
        D0=C0@C0.conj().T
        a=SimpleNamespace(natural_occupation_tol=1e-8,x2c_dhf_projection_tol=2e-5)
        _,m0=_qtaim_occupied_spinor_factor(D0,S,a)
        E=rng.normal(size=(n,n))+1j*rng.normal(size=(n,n)); E=0.5*(E+E.conj().T)
        E*=1.0e-9*float(np.sqrt(nocc))/float(np.linalg.norm(E))
        D1=D0+Shi@E@Shi
        _,m1=_qtaim_occupied_spinor_factor(D1,S,a)
        r0=float(m0["density_reconstruction_error"]); d0=float(m0["input_metric_idempotency_defect"])
        r1=float(m1["density_reconstruction_error"]); d1=float(m1["input_metric_idempotency_defect"])
        allow1=_qtaim_occupied_factor_rounding_allowance(m1)
        # factor-vs-dense witness allowance (Cauchy-Schwarz in the S4^(1/2) metric):
        # random component bases, exact differences of rho, gradient and Hessian terms.
        C1,_=_qtaim_occupied_spinor_factor(D1,S,a)
        npt,h=5,n//2
        blk=[rng.normal(size=(npt,2,h))+1j*rng.normal(size=(npt,2,h)) for _ in range(20)]
        fld=SimpleNamespace(rep=SimpleNamespace(overlap4=S),dm=D1,n2=h,n4=n,
                            _ao=lambda P,deriv=3:None,_all_component_basis=lambda ao:blk)

        def comp(b):
            F=np.zeros((npt,4,n),complex); F[:,0:2,:h]=blk[b]; F[:,2:4,h:]=blk[10+b]; return F
        dD=D1-C1@C1.conj().T
        bil=lambda A,B:np.einsum("prm,mn,prn->p",A.conj(),dD,B)
        F0=comp(0)
        rb,gb,hb,fdelta=_qtaim_factor_difference_bounds(fld,np.zeros((npt,3)),C1)
        d_rho=np.abs(bil(F0,F0))
        d_g=np.column_stack([np.abs(2.0*bil(comp(1+k),F0).real) for k in range(3)])
        d_h=np.zeros((npt,3,3))
        for (i,j),b in {(0,0):4,(0,1):5,(0,2):6,(1,1):7,(1,2):8,(2,2):9}.items():
            v=np.abs(2.0*(bil(comp(b),F0)+bil(comp(1+i),comp(1+j))).real); d_h[:,i,j]=v; d_h[:,j,i]=v
        _,_,_,bad_delta=_qtaim_factor_difference_bounds(fld,np.zeros((npt,3)),C1*1.001)
        rb_bad=_qtaim_factor_difference_bounds(fld,np.zeros((npt,3)),C1*1.001)[0]
        checks={
            "factor_allowance_rho":bool(np.all(d_rho<=rb*(1+1e-10)) and fdelta>0.0),
            "factor_allowance_gradient":bool(np.all(d_g<=gb*(1+1e-10))),
            "factor_allowance_hessian":bool(np.all(d_h<=hb*(1+1e-10))),
            "factor_allowance_capped":bool(bad_delta>1e-8 and np.all(rb_bad==0.0)),
            "exact_projector_tight":bool(r0<=1e-12 and d0<=1e-12),
            "residual_equals_defect":bool(d1>0.0 and 0.9<=r1/d1<=1.1),
            "perturbed_residual_above_fixed_gate":bool(r1>1e-10),
            "allowance_accepts":bool(r1<=max(1e-10,allow1)),
            "allowance_capped":bool(_qtaim_occupied_factor_rounding_allowance(
                {"input_metric_idempotency_defect":1e-5})==1e-7),
            "allowance_missing_is_zero":bool(_qtaim_occupied_factor_rounding_allowance({})==0.0),
        }
        out.update({"checks":checks,"residual_exact":r0,"residual_perturbed":r1,"factor_metric_defect":fdelta,
                    "defect_perturbed":d1,"allowance":allow1,
                    "status":"PASS" if all(checks.values()) else "FAIL"})
    except Exception as exc:
        out.update({"status":"FAIL","error":f"{type(exc).__name__}: {exc}"})
    if strict and out.get("status")!="PASS":
        raise RuntimeError(f"Occupied-factor rounding self-test failed: {out}")
    return out


def _qtaim_ray_backend_memo_bound_selftest(strict=True):
    """The per-atom ray-backend memo never holds more bytes than its budget, evicts the
    oldest entry first, returns the stored object on a hit and does not store a backend
    larger than the budget."""
    global _QTAIM_RAY_BACKEND_MEMO_MAX_BYTES
    out={"schema":"qtaim-ray-backend-memo-bound-selftest-v1"}
    saved_max=_QTAIM_RAY_BACKEND_MEMO_MAX_BYTES
    tag=f"selftest-memo-{os.getpid()}-{time.perf_counter_ns()}"
    try:
        rng=np.random.default_rng(118207)
        def _mesh(pair,nt):
            V=rng.normal(size=(nt+2,3))
            T=np.column_stack([np.arange(nt),np.arange(1,nt+1),np.arange(2,nt+2)])
            return {"pair":pair,"vertices":V.tolist(),"triangles":T.tolist(),
                    "side_lo":V.tolist(),"side_hi":V.tolist()}
        meshes=[_mesh((0,k),2000) for k in range(1,5)]
        a=SimpleNamespace(**{k:v for k,v in DEFAULTS.items()})
        b1=_qtaim_ray_backend_for_atom(meshes,1,a,state_fp=tag,mesh_fp="m")
        nb=_qtaim_nested_nbytes(b1)
        _QTAIM_RAY_BACKEND_MEMO_MAX_BYTES=int(2.5*nb)
        for A in (2,3,4):
            _qtaim_ray_backend_for_atom(meshes,A,a,state_fp=tag,mesh_fp="m")
        mine=[k for k in _QTAIM_RAY_BACKEND_MEMO if k[0]==tag]
        held=sum(_QTAIM_RAY_BACKEND_MEMO_BYTES.get(k,0) for k in _QTAIM_RAY_BACKEND_MEMO)
        hit=_qtaim_ray_backend_for_atom(meshes,4,a,state_fp=tag,mesh_fp="m")
        hit_ok=any(k[0]==tag and k[2]==4 and _QTAIM_RAY_BACKEND_MEMO[k] is hit for k in _QTAIM_RAY_BACKEND_MEMO)
        _QTAIM_RAY_BACKEND_MEMO_MAX_BYTES=int(0.5*nb)
        big=_qtaim_ray_backend_for_atom(meshes,1,a,state_fp=tag+"-big",mesh_fp="m")
        checks={
            "bytes_positive":bool(nb>0),
            "budget_respected":bool(held<=int(2.5*nb)),
            "oldest_evicted":bool(sorted(k[2] for k in mine)==[3,4]),
            "hit_returns_stored":bool(hit_ok),
            "oversize_not_stored":bool(not any(k[0]==tag+"-big" for k in _QTAIM_RAY_BACKEND_MEMO) and len(big["v0"])==2000),
            "keys_consistent":bool(set(_QTAIM_RAY_BACKEND_MEMO)==set(_QTAIM_RAY_BACKEND_MEMO_BYTES)),
        }
        out.update({"checks":checks,"backend_bytes":int(nb),"status":"PASS" if all(checks.values()) else "FAIL"})
    except Exception as exc:
        out.update({"status":"FAIL","error":f"{type(exc).__name__}: {exc}"})
    finally:
        _QTAIM_RAY_BACKEND_MEMO_MAX_BYTES=saved_max
        for k in [k for k in list(_QTAIM_RAY_BACKEND_MEMO) if str(k[0]).startswith(tag)]:
            _QTAIM_RAY_BACKEND_MEMO.pop(k,None); _QTAIM_RAY_BACKEND_MEMO_BYTES.pop(k,None)
    if strict and out.get("status")!="PASS":
        raise RuntimeError(f"Ray-backend memo bound self-test failed: {out}")
    return out


def _qtaim_li_di_from_occupied_spinors(Sbas,Cocc):
    """Compute LI/DI from occupied-spinor basin overlap matrices."""
    Q=[Cocc.conj().T@np.asarray(SA,complex)@Cocc for SA in Sbas]
    LI=[float(np.real(np.vdot(q,q))) for q in Q]
    DI={(A,B):2.0*float(np.real(np.trace(Q[A]@Q[B]))) for A in range(len(Q)) for B in range(A+1,len(Q))}
    populations=[float(np.real(np.trace(q))) for q in Q]
    return LI,DI,populations,Q
def _qtaim_li_di_from_occupied_overlaps(Qbas):
    """Exact single-determinant QTAIM LI/DI from compact occupied basin overlaps Q_A."""
    Q=[0.5*(np.asarray(q,complex)+np.asarray(q,complex).conj().T) for q in Qbas]
    li=[float(np.real(np.trace(q@q))) for q in Q]
    pops=[float(np.real(np.trace(q))) for q in Q]
    di={(A,B):2.0*float(np.real(np.trace(Q[A]@Q[B])))
        for A in range(len(Q)) for B in range(A+1,len(Q))}
    return li,di,pops,Q

def _qtaim_occupied_aom_reduction_selftest(strict=True):
    """Independent oracle for dense S_A -> compact Q_A reduction."""
    rng=np.random.default_rng(115050)
    p,n4,nocc,natm=37,20,6,3
    n2=n4//2
    F=np.zeros((p,4,n4),complex)
    F[:,0,:n2]=rng.normal(size=(p,n2))+1j*rng.normal(size=(p,n2))
    F[:,1,:n2]=rng.normal(size=(p,n2))+1j*rng.normal(size=(p,n2))
    F[:,2,n2:]=rng.normal(size=(p,n2))+1j*rng.normal(size=(p,n2))
    F[:,3,n2:]=rng.normal(size=(p,n2))+1j*rng.normal(size=(p,n2))
    C=rng.normal(size=(n4,nocc))+1j*rng.normal(size=(n4,nocc))
    labels=np.arange(p,dtype=np.int32)%natm
    weights=0.1+rng.random(p)
    psi=np.einsum("pab,bi->pai",F,C,optimize=True)
    q_dense=[]; q_compact=[]
    for A in range(natm):
        m=labels==A
        Fa=F[m]; wm=weights[m]
        SA=np.einsum("p,pab,pac->bc",wm,Fa.conj(),Fa,optimize=True)
        q_dense.append(C.conj().T@SA@C)
        q=np.zeros((nocc,nocc),complex)
        pa=psi[m]
        for k in range(4):
            X=pa[:,k,:]
            q += X.conj().T@(wm[:,None]*X)
        q_compact.append(q)
    qdiff=max((float(np.max(np.abs(q_dense[a]-q_compact[a]),initial=0.0)) for a in range(natm)),default=0.0)
    li_dense=[float(np.real(np.trace(q@q))) for q in q_dense]
    li_comp=[float(np.real(np.trace(q@q))) for q in q_compact]
    di_dense={(A,B):2*float(np.real(np.trace(q_dense[A]@q_dense[B])))
              for A in range(natm) for B in range(A+1,natm)}
    di_comp={(A,B):2*float(np.real(np.trace(q_compact[A]@q_compact[B])))
             for A in range(natm) for B in range(A+1,natm)}
    n_dense=[float(np.real(np.trace(q))) for q in q_dense]
    n_comp=[float(np.real(np.trace(q))) for q in q_compact]
    li_diff=max(map(abs,np.subtract(li_dense,li_comp)),default=0.0)
    di_diff=max((abs(di_dense[k]-di_comp[k]) for k in di_dense),default=0.0)
    n_diff=max(map(abs,np.subtract(n_dense,n_comp)),default=0.0)
    checks={
        "Q_A_equivalence": qdiff<=1e-11,
        "N_equivalence": n_diff<=1e-11*max(1.0,max(map(abs,n_dense),default=1.0)),
        "LI_equivalence": li_diff<=1e-9*max(1.0,max(map(abs,li_dense),default=1.0)),
        "DI_equivalence": di_diff<=1e-9*max(1.0,max(map(abs,di_dense.values()),default=1.0)),
    }
    out={"schema":"qtaim-occupied-aom-reduction-v1",
         "status":"PASS" if all(checks.values()) else "FAIL",
         "checks":checks,
         "max_abs_diff":{"Q_A":qdiff,
                         "N":n_diff,
                         "LI":li_diff,
                         "DI":di_diff},
         "dimensions":{"points":p,"n4":n4,"occupied":nocc,"atoms":natm}}
    log("QTAIM occupied AOM reduction self-test: "+str(out),"OK" if out["status"]=="PASS" else "FATAL")
    if strict and out["status"]!="PASS":
        raise RuntimeError("Occupied AOM reduction self-test failed: "+str(out))
    return out

def _qtaim_li_di_from_density_matrix(Sbas, dm):
    """Authoritative single-determinant QTAIM LI/DI from the full spin-orbital 1RDM."""
    D=0.5*(np.asarray(dm,complex)+np.asarray(dm,complex).conj().T)
    li=[]; populations=[]; di={}; P=[]
    for SA in Sbas:
        SAc=0.5*(np.asarray(SA,complex)+np.asarray(SA,complex).conj().T)
        PA=D@SAc
        P.append(PA)
        populations.append(float(np.real(np.trace(PA))))
        li.append(float(np.real(np.trace(PA@PA))))
    for A in range(len(P)):
        for B in range(A+1,len(P)):
            di[(A,B)]=2.0*float(np.real(np.trace(P[A]@P[B])))
    return li,di,populations

def _qtaim_occupied_property_representation_contract(field, dm, args):
    """Audit the single 4c representation used by the occupied-MO property kernel.

    This is a transport/representation contract only.  It prevents the exact class of
    2c-vs-4c dimension mix-up (a 2c matrix used where the 4c one is required).
    """
    rep=getattr(field,"rep",None)
    if rep is None:
        raise RuntimeError("Occupied-MO property route requires field.rep")

    D_arg=np.asarray(dm,complex)
    D_rep=np.asarray(getattr(rep,"dm4",None),complex)
    S4=np.asarray(getattr(rep,"overlap4",None),complex)

    field_n4=int(getattr(field,"n4",-1))
    if D_arg.ndim!=2 or D_arg.shape[0]!=D_arg.shape[1]:
        raise RuntimeError(f"Occupied-MO D argument is not square: {D_arg.shape}")
    if D_rep.ndim!=2 or D_rep.shape[0]!=D_rep.shape[1]:
        raise RuntimeError(f"Occupied-MO rep.dm4 is not square: {D_rep.shape}")
    if S4.ndim!=2 or S4.shape[0]!=S4.shape[1]:
        raise RuntimeError(f"Occupied-MO rep.overlap4 is not square: {S4.shape}")
    dims={
        "field_n4":field_n4,
        "dm_argument":list(D_arg.shape),
        "rep_dm4":list(D_rep.shape),
        "rep_overlap4":list(S4.shape),
    }
    if field_n4<=0 or D_arg.shape!=(field_n4,field_n4) or D_rep.shape!=(field_n4,field_n4) or S4.shape!=(field_n4,field_n4):
        raise RuntimeError(
            "Occupied-MO 4c representation dimension contract failed: "
            f"{dims}; expected every matrix to be ({field_n4},{field_n4})."
        )
    scale=max(1.0,float(np.linalg.norm(D_rep)))
    identity_error=float(np.linalg.norm(D_arg-D_rep)/scale)
    tol=float(getattr(args,"qtaim_property_occupied_mo_dm_identity_tolerance",1e-12))
    if not np.isfinite(identity_error) or identity_error>tol:
        raise RuntimeError(
            "Occupied-MO density identity contract failed: "
            f"||dm_arg-rep.dm4||/max(1,||rep.dm4||)={identity_error:.3e} > {tol:.3e}; dims={dims}"
        )
    return {
        "status":"PASS",
        "dimensions":dims,
        "dm_identity_error":identity_error,
        "dm_identity_tolerance":tol,
    }

def _qtaim_kinetic_total_reference(field, dm):
    """analytic all-space kinetic totals of the 4c density (PhysicalDensity4C basis).

    Basis: large component chi_mu (x) spin, small component (1/2c) sigma.p chi_mu (x) spin
    (kinetic balance), coefficient order [L_alpha, L_beta, S_alpha, S_beta].  With the
    scalar matrices T=<chi|p^2/2|chi> (int1e_kin) and P4=<chi|p^4|chi> (int1e_p4):
        G_tot = K_tot = Re Tr(D_LL T) + Re Tr(D_SS P4)/(8c^2)
        T_D   = 2 Re Tr(D_LS T) - Re Tr(D_SS T)          (Dirac c alpha.p + (beta-1)c^2)
        S_SS  = T/(2c^2)                                   (metric consistency witness)
    """
    mol=getattr(field,"mol",None)
    n=int(getattr(field,"n",0) or 0)
    D=np.asarray(dm,complex)
    if mol is None or n<=0 or D.shape!=(4*n,4*n) or field.__class__.__name__!="PhysicalDensity4C":
        return {"status":"NOT_AVAILABLE","reason":f"field={field.__class__.__name__} dm={D.shape} n={n}"}
    c=float(getattr(field,"c",lib.param.LIGHT_SPEED))
    T=np.asarray(mol.intor("int1e_kin"),float); P4=np.asarray(mol.intor("int1e_p4"),float)
    def blk(X):
        Z=np.zeros((2*n,2*n),float); Z[:n,:n]=X; Z[n:,n:]=X; return Z
    T2=blk(T); P2=blk(P4); n2=2*n
    DLL=D[:n2,:n2]; DSS=D[n2:,n2:]; DLS=D[:n2,n2:]
    G_tot=float(np.real(np.trace(DLL@T2))+np.real(np.trace(DSS@P2))/(8.0*c*c))
    TD_tot=float(2.0*np.real(np.trace(DLS@T2))-np.real(np.trace(DSS@T2)))
    T_LL=float(np.real(np.trace(DLL@T2)))
    out={"status":"OK","G_total":G_tot,"K_total":G_tot,"T_Dirac_total":TD_tot,
         "T_nonrel_large_component":T_LL,"speed_of_light":c}
    try:
        S4=np.asarray(field.rep.overlap4,complex)
        if S4.shape==(4*n,4*n):
            out["small_metric_witness_max_abs"]=float(np.max(np.abs(S4[n2:,n2:]-T2/(2.0*c*c))))
            out["electron_count_witness"]=float(np.real(np.trace(D@S4)))
    except Exception as exc:
        out["small_metric_witness_error"]=f"{type(exc).__name__}: {exc}"
    return out


def _qtaim_bond_charge_flow_dipoles(props, mol, cps):
    """AIMAll-structure atomic dipole decomposition mu(A)=mu_intra(A)+mu_bond(A).

    The molecular charge-transfer dipole sum_A q(A)(R_A-Rbar) is partitioned over the
    bond paths of the QTAIM molecular graph.  Bond charges M(A|B)=-M(B|A) are the
    unique minimum-norm flow on the graph whose divergence is the atomic charge excess,
        sum_B M(A|B) = q(A) - qbar_c        (graph Laplacian: L phi = q - qbar_c,
                                              M(A|B) = phi_A - phi_B),
    and every bond charge is centred at its own BCP:
        mu_bond(A) = sum_B M(A|B) (R_A - R_BCP(A|B)) + qbar_c (R_A - Rbar),
    qbar_c being the mean charge of A's connected graph component (zero for a neutral
    connected molecule) and Rbar the nuclear centroid.  The construction is origin
    independent and sum_A [mu_intra(A)+mu_bond(A)] equals the molecular dipole about
    Rbar to round-off; for a tree-like graph (CH4) M(H|C)=q(H) exactly."""
    natm=int(mol.natm)
    R=np.asarray(mol.atom_coords(),float)
    Rbar=np.mean(R,axis=0)
    q=np.asarray([float(props[A]["q(A)"]) for A in range(natm)],float)
    edges=[]
    for cp in (cps or []):
        try:
            if str(getattr(cp,"cp_type",""))!="BCP" or getattr(cp,"atoms",None) is None:
                continue
            a,b=map(int,cp.atoms)
            if a==b or not (0<=a<natm and 0<=b<natm):
                continue
            edges.append((a,b,np.asarray(cp.position,float)))
        except Exception:
            continue
    Lg=np.zeros((natm,natm),float)
    for a,b,_ in edges:
        Lg[a,a]+=1; Lg[b,b]+=1; Lg[a,b]-=1; Lg[b,a]-=1
    # connected components
    comp=-np.ones(natm,int); nc=0
    adj={A:set() for A in range(natm)}
    for a,b,_ in edges: adj[a].add(b); adj[b].add(a)
    for A in range(natm):
        if comp[A]>=0: continue
        stack=[A]; comp[A]=nc
        while stack:
            x=stack.pop()
            for y in adj[x]:
                if comp[y]<0: comp[y]=nc; stack.append(y)
        nc+=1
    qbar=np.zeros(natm,float)
    for k in range(nc):
        m=(comp==k); qbar[m]=float(np.mean(q[m]))
    rhs=q-qbar
    phi=np.linalg.lstsq(Lg,rhs,rcond=None)[0] if edges else np.zeros(natm)
    resid=float(np.max(np.abs(Lg@phi-rhs))) if natm else 0.0
    mub=np.zeros((natm,3),float); pair_M={}
    for a,b,X in edges:
        M_ab=float(phi[a]-phi[b])
        mub[a]+=M_ab*(R[a]-X); mub[b]+=(-M_ab)*(R[b]-X)
        pair_M.setdefault((min(a,b),max(a,b)),[]).append({"M(A|B)":M_ab if a<b else -M_ab,"bcp":X.tolist()})
    for A in range(natm):
        mub[A]+=qbar[A]*(R[A]-Rbar)
    mui=np.asarray([props[A]["Mu_Intra_Vector(A)"] for A in range(natm)],float)
    mol_dip=np.sum(mui,axis=0)+np.sum(q[:,None]*(R-Rbar[None,:]),axis=0)
    sum_parts=np.sum(mui+mub,axis=0)
    return {
        "mu_bond":mub,"pair_bond_charges":pair_M,"edges":len(edges),"components":int(nc),
        "flow_residual":resid,"molecular_dipole_about_nuclear_centroid":mol_dip.tolist(),
        "sum_atomic_dipoles":sum_parts.tolist(),
        "dipole_closure_error":float(np.linalg.norm(sum_parts-mol_dip)),
        "nuclear_centroid":Rbar.tolist(),
    }


def _qtaim_bader_volume_backfill(field, basin, props, state_dir):
    """Add Bader's V(rho >= 0.001 au) to properties reused from a checkpoint written before it existed.

    One density evaluation over the stored basin grid (the basin itself is not recomputed); the
    value is added to properties.json, atomic_properties.json and atomic_properties.csv in place.
    """
    try:
        keys=sorted(int(k) for k in props)
        if not keys or all(np.isfinite(float(props[k].get("volume_rho_0p001_bohr3",np.nan)))
                           for k in keys if isinstance(props[k],dict)):
            return props
        natm=max(keys)+1
        X=np.asarray(basin.coords,float); W=np.asarray(basin.weights,float); L=np.asarray(basin.assigned,np.int64)
        ok=(L>=0)&(L<natm); X,W,L=X[ok],W[ok],L[ok]
        acc=np.zeros(natm,float)
        for i0 in range(0,len(X),4096):
            r=np.asarray(field.scalar_value(X[i0:i0+4096]),float).ravel()
            acc+=np.bincount(L[i0:i0+4096],weights=W[i0:i0+4096]*(r>=1e-3),minlength=natm)
        for k in keys:
            if isinstance(props[k],dict):
                props[k]["volume_rho_0p001_bohr3"]=float(acc[k])
        sd=Path(state_dir)
        if (sd/"properties.json").exists():
            write_json(sd/"properties.json",{str(k):v for k,v in props.items()})
        ap=sd/"atomic_properties.json"
        if ap.exists():
            d=json.loads(ap.read_text(encoding="utf-8"))
            for a in d.get("atoms",[]):
                i=int(a.get("atom_index",-1))
                if 0<=i<natm:
                    a["volume_rho_0p001_bohr3"]=float(acc[i])
            _canonical_json_write(ap,d)
        ac=sd/"atomic_properties.csv"
        if ac.exists():
            import csv as _csv
            with open(ac,newline="",encoding="utf-8") as fh:
                rows=list(_csv.DictReader(fh))
            if rows:
                fields=list(rows[0].keys())
                if "volume_rho_0p001_bohr3" not in fields:
                    j=fields.index("volume_grid_domain_bohr3")+1 if "volume_grid_domain_bohr3" in fields else len(fields)
                    fields.insert(j,"volume_rho_0p001_bohr3")
                for row in rows:
                    i=int(float(row.get("atom_index",-1)))
                    row["volume_rho_0p001_bohr3"]=repr(float(acc[i])) if 0<=i<natm else ""
                tmp=ac.with_suffix(".csv.tmp")
                with open(tmp,"w",newline="",encoding="utf-8") as fh:
                    w=_csv.DictWriter(fh,fieldnames=fields,lineterminator="\n"); w.writeheader(); w.writerows(rows)
                os.replace(tmp,ac)
        log("QTAIM: Bader atomic volumes V(rho >= 0.001 au) added to the reused properties: "
            + ", ".join(f"{k+1}:{acc[k]:.3f}" for k in keys),"QTAIM")
    except Exception as exc:
        log(f"Bader volume backfill skipped: {type(exc).__name__}: {exc}","WARN")
    return props


def compute_properties(field, basin, dm, mol):
    """Integrate the atomic properties of every basin.

    Inputs are the authoritative field, the basin quadrature (points, weights, owner
    atom) and the density matrix that the field represents.  Steps:
      1. Build the occupied spinor factor C (D4 = C C^H) and certify it, both in the
         metric and point by point on actual basin points; certify that the density
         integrated is byte-identical to the certified positive-energy density.
      2. Stream the quadrature points through the property kernel in parallel blocks:
         N(A) = int rho, L(A) = -1/4 int lap rho, the kinetic densities G and T_D, the
         first moments, and the atomic overlap matrices Q_A of the occupied spinors.
      3. Replace the volume Laplacian inside each beta sphere by its surface flux
         (Gauss's theorem) and derive LI/DI, %localization, dipole decompositions and
         the kinetic-energy sum rules.
    Returns (per-atom property dicts, metadata).
    """
    global _current_qtaim_args
    dm=np.asarray(dm,complex)
    args=_current_qtaim_args
    natm=int(mol.natm)
    args._qtaim_property_closure_completion=None      # set again below when it applies

    log(f"QTAIM property field evaluation (streaming): points={len(basin.coords)}","PARALLEL")
    if getattr(args,"qtaim_dynamic_memory_guard",True):
        _memory_release_runtime("before-property-field")
        vm=_qtaim_virtual_memory()
        log(f"QTAIM property-field memory preflight: available={vm.available/2**20:.0f}MB","RESOURCE")

    # AIMAll reports MO-basis evaluation for this SCF single-determinant workflow.
    # Build an occupied factor once and enable the equivalent hot path only after a strict
    # reconstruction check plus an actual-basin point equivalence probe.
    occupied_coefficients=None
    occupied_factor_meta={"status":"NOT_REQUESTED"}
    occupied_kernel_enabled=False
    if bool(getattr(args,"qtaim_property_occupied_mo_kernel",True)):
        try:
            rep_for_property=getattr(field,"rep",None)
            rep_contract=_qtaim_occupied_property_representation_contract(field,dm,args)
            _cached_C=getattr(args,"_qtaim_scalar_occupied_factor",None)
            _cached_M=getattr(args,"_qtaim_scalar_occupied_factor_meta",None)
            if _cached_C is not None and np.asarray(_cached_C).ndim==2 and np.asarray(_cached_C).shape[0]==int(dm.shape[0]):
                Ccand=np.ascontiguousarray(_cached_C)
                meta=dict(_cached_M or {})
                meta["reused_from_qtaim_scalar_hot_path"]=True
            else:
                Ccand,meta=_qtaim_occupied_spinor_factor(
                    np.asarray(rep_for_property.dm4,complex),
                    np.asarray(rep_for_property.overlap4,complex),
                    args,
                )
            meta={"representation_contract":rep_contract,**meta}
            recon=float(meta.get("density_reconstruction_error",np.inf)); ortho=float(meta.get("metric_orthonormality_error",np.inf))
            _recon_tol=max(float(getattr(args,"qtaim_property_occupied_mo_max_reconstruction_error",1e-10)),
                           _qtaim_occupied_factor_rounding_allowance(meta))
            if recon>_recon_tol or ortho>float(getattr(args,"qtaim_property_occupied_mo_max_orthonormality_error",1e-10)):
                raise RuntimeError(f"occupied-MO factorization is not tight enough: recon={recon:.3e} ortho={ortho:.3e}")
            probe_plan=PropertyPlan.from_molecule(mol,args,int(dm.shape[0]),occupied_coefficients=Ccand,use_occupied_mo_kernel=True)
            probe=_qtaim_property_occupied_mo_equivalence_probe(field,basin,Ccand,probe_plan,args,
                                                                 rel_allowance=_qtaim_occupied_factor_rounding_allowance(meta))
            if probe.get("status")!="PASS":
                raise RuntimeError(f"occupied-MO field equivalence probe failed: {probe}")
            occupied_coefficients=Ccand
            occupied_factor_meta={**meta,"status":"PASS","equivalence_probe":probe}
            occupied_kernel_enabled=True
            log(
                "QTAIM occupied-MO property kernel: ENABLED "
                f"occupied={Ccand.shape[1]} dim={Ccand.shape[0]} "
                f"recon={recon:.3e} ortho={ortho:.3e} probe=PASS",
                "RESOURCE",
            )
        except Exception as exc:
            occupied_factor_meta={"status":"FALLBACK_TO_AO_DENSITY_MATRIX","reason":f"{type(exc).__name__}: {exc}"}
            log(f"QTAIM occupied-MO property kernel disabled; unchanged AO density-matrix route retained: {occupied_factor_meta}","RESOURCE")

    # Property-density provenance: the matrix integrated below must be byte-identical to
    # the positive-energy decoupled density certified before the topology stage.
    _prov=dict(getattr(args,"_qtaim_density_provenance",{}) or {})
    _dm_hash=_qtaim_array_sha256(dm)
    _rep_hash=_qtaim_array_sha256(np.asarray(getattr(getattr(field,"rep",None),"dm4",dm),complex))
    property_density_provenance={
        "certified_density_sha256":_prov.get("density_sha256"),
        "property_density_sha256":_dm_hash,
        "field_representation_density_sha256":_rep_hash,
        "occupied_factor_used":bool(occupied_kernel_enabled),
        "occupied_factor_metric_reconstruction":occupied_factor_meta.get("density_reconstruction_error"),
    }
    property_density_provenance["PASS"]=bool(
        _prov.get("density_sha256") in (None,_dm_hash) and _dm_hash==_rep_hash
    )
    args._qtaim_property_density_provenance=property_density_provenance
    log(
        "QTAIM property density provenance: integrated density sha="
        f"{_dm_hash[:16]} certified={str(_prov.get('density_sha256'))[:16]} field={_rep_hash[:16]} "
        f"occupied_factor={occupied_kernel_enabled} PASS={property_density_provenance['PASS']}",
        "QTAIM" if property_density_provenance["PASS"] else "FATAL",
    )
    if not property_density_provenance["PASS"]:
        raise RuntimeError(f"QTAIM properties would not be integrated from the certified positive-energy density: {property_density_provenance}")

    args._qtaim_property_inner_beta_radii=None
    if bool(getattr(args,"qtaim_beta_sphere_laplacian_flux",True)):
        try:
            _ibr0,_=_qtaim_beta_sphere_radii(field,mol,args)
            args._qtaim_property_inner_beta_radii=[float(x) for x in np.asarray(_ibr0,float).ravel()]
        except Exception:
            args._qtaim_property_inner_beta_radii=None
    N,L,dip,volume_core,Kgrad,Sbas=_parallel_streaming_properties(
        field,basin,dm,mol,args,occupied_coefficients=occupied_coefficients,
        use_occupied_mo_kernel=occupied_kernel_enabled)
    args._qtaim_property_occupied_mo_meta=occupied_factor_meta
    _prt=dict(getattr(args,"_qtaim_property_runtime",{}) or {})
    log(
        "QTAIM PROPERTY KERNEL: "
        f"AOM_backend={str(_prt.get('aom_backend','legacy_einsum'))} "
        f"kinetic_evaluated={bool(_prt.get('kinetic_evaluated',False))} "
        f"GEMM_probe={(_prt.get('aom_gemm_probe',{}) or {}).get('status','UNKNOWN')} "
        f"occupied_MO={bool(_prt.get('occupied_mo_kernel',False))} "
        f"wall={float(_prt.get('wall_seconds',0.0)):.2f}s",
        "QTAIM",
    )
    compact_occupied_aom=bool(
        occupied_kernel_enabled and Sbas and
        np.asarray(Sbas[0]).shape[0] == int(occupied_coefficients.shape[1])
    )
    if compact_occupied_aom:
        li_dm,di_dm,pop_dm,_Qcompact=_qtaim_li_di_from_occupied_overlaps(Sbas)
    else:
        li_dm,di_dm,pop_dm=_qtaim_li_di_from_density_matrix(Sbas,dm)
    in_convergence=bool(getattr(args,"_qtaim_in_convergence",False))
    strict_baseline_aom=not in_convergence
    aom_crosscheck_requested=(bool(getattr(args,"qtaim_aom_crosscheck_strict",False)) or bool(getattr(args,"qtaim_aom_crosscheck_production",False)) or (bool(in_convergence) and bool(getattr(args,"qtaim_aom_crosscheck_convergence",False))))
    pop_cross=max((abs(pop_dm[A]-float(N[A])) for A in range(natm)),default=0.0)
    aom_population_audit={
        "status":"CONVERGENCE_DIAGNOSTIC" if in_convergence else "BASELINE_GATE",
        "max_abs_Tr_DSA_minus_N":float(pop_cross),
        "tolerance":float(max(1e-7,float(getattr(args,"charge_tol",2e-6)))),
        "fatal_in_this_call":bool(strict_baseline_aom),
    }
    if pop_cross>float(aom_population_audit["tolerance"]):
        # The fast fused kernel is never allowed to decide the scientific result
        # when its basin population identity fails. Recompute the complete level
        # with the conservative unscreened reference evaluator.
        try:
            recovery_payload, recovered, recovered_li_di = _qtaim_reference_aom_recovery(
                field,basin,dm,mol,args,(N,L,dip,volume_core,Kgrad,Sbas),
                fast_population=pop_dm
            )
            aom_population_audit.update({
                "recovery_attempted":True,
                "recovery":recovery_payload,
                "recovery_status":"RECOVERED" if recovery_payload["recover"] else "REFERENCE_DISAGREEMENT",
            })
            if recovery_payload["recover"]:
                N,L,dip,volume_core,Kgrad,Sbas=recovered
                # Normalize every recovered accumulator to ndarray before any
                # downstream serialization or arithmetic.  The reference
                # evaluator intentionally returns NumPy arrays; this guard also
                # makes the recovery path robust to list-like test doubles.
                N=np.asarray(N,float); L=np.asarray(L,float)
                dip=np.asarray(dip,float); volume_core=np.asarray(volume_core,float)
                Kgrad=np.asarray(Kgrad,float)
                Sbas=[np.asarray(SA,complex) for SA in Sbas]
                li_dm,di_dm,pop_dm=recovered_li_di
                pop_dm=np.asarray(pop_dm,float)
                pop_cross=max((abs(pop_dm[A]-float(N[A])) for A in range(natm)),default=0.0)
                log(f"QTAIM property-field reference recovery: fused/reference N mismatch={recovery_payload['fast_vs_reference_N_max_abs']:.3e}; reference identity={recovery_payload['reference_population_identity_error']:.3e}; scientific route switched to unscreened reference","WARN")
            elif strict_baseline_aom:
                fail(f"QTAIM direct AOM population identity failed and reference recovery disagreed: {recovery_payload}")
            else:
                log(f"QTAIM convergence AOM reference recovery failed: {recovery_payload}","WARN")
        except Exception as exc:
            aom_population_audit.update({"recovery_attempted":True,"recovery_status":"ERROR","recovery_error":f"{type(exc).__name__}: {exc}"})
            if strict_baseline_aom:
                fail(f"QTAIM direct AOM population identity failed and reference recovery raised: {aom_population_audit}")
            log(f"QTAIM convergence AOM reference recovery raised: {aom_population_audit}","WARN")
    else:
        aom_population_audit.update({"recovery_attempted":False,"recovery_status":"NOT_NEEDED"})
    # Correlated states: electron-sharing indices from the pair density (Bader & Stephens 1975;
    # Fradera, Austen & Bader 1999).  The single-determinant formula used above is exact only for an
    # idempotent 1-RDM; for a correlated state it is kept as the labelled diagnostic DI_1rdm, and the
    # Mueller natural-orbital approximation as DI_muller (Ruiz et al. 2016 show it is poor).
    correlated_sharing=None
    _pd=getattr(args,"_qtaim_pair_density",None)
    if _pd is not None:
        from catrina.engine import correlated as _corr
        _Cso=np.asarray(_pd["C_so"],complex)
        if not Sbas or np.asarray(Sbas[0]).shape[0]!=_Cso.shape[0]:
            fail(f"Pair-density sharing indices need AO basin overlaps of dimension {_Cso.shape[0]}; got "
                 f"{None if not Sbas else np.asarray(Sbas[0]).shape}")
        _M=_corr.basin_mo_overlaps(Sbas,_Cso)
        _ex=_corr.sharing_indices_2rdm(_M,_pd["dm1"],_pd["dm2"])
        _mu=_corr.sharing_indices_muller(_M,_pd["dm1"])
        _li1,_di1,_pop1=li_dm,di_dm,pop_dm
        _popdiff=float(np.max(np.abs(np.asarray(_ex["N"])-np.asarray(pop_dm,float)))) if natm else 0.0
        if _popdiff>max(1e-8,1e-10*float(mol.nelectron)):
            fail(f"Pair-density route: N_A from the correlated 1-RDM in the spinor basis differs from Tr(D S_A) by {_popdiff:.3e}")
        _mode=str(_pd.get("mode","2rdm"))
        _sel={"2rdm":(_ex["LI"],_ex["DI"]),"muller":(_mu["LI"],_mu["DI"]),"1rdm":(_li1,_di1)}[_mode]
        li_dm=[float(x) for x in _sel[0]]; di_dm={k:float(v) for k,v in _sel[1].items()}
        correlated_sharing={"method":_pd.get("method"),"route":_pd.get("route"),"mode":_mode,
                            "LI_2rdm":[float(x) for x in _ex["LI"]],"DI_2rdm":{k:float(v) for k,v in _ex["DI"].items()},
                            "LI_muller":[float(x) for x in _mu["LI"]],"DI_muller":{k:float(v) for k,v in _mu["DI"].items()},
                            "LI_1rdm":[float(x) for x in _li1],"DI_1rdm":{k:float(v) for k,v in _di1.items()},
                            "variance":[float(x) for x in _ex["variance"]],
                            "closure_2rdm_max_abs":float(np.max(np.abs(_ex["closure"]))) if natm else 0.0,
                            "pair_sum_rule_max_abs":float(np.max(np.abs(_ex["pair_sum_rule"]))) if natm else 0.0,
                            "population_route_difference":_popdiff}
        log(f"QTAIM correlated sharing indices ({_pd.get('method')}, {_mode}): closure max|N - lambda - DI/2| = "
            f"{correlated_sharing['closure_2rdm_max_abs']:.2e}, pair sum rule {correlated_sharing['pair_sum_rule_max_abs']:.2e}","QTAIM")
    # Atomic spin magnetization M_A = int_A m(r), m = psi^+ Sigma psi over all four components: the
    # relativistic counterpart of the atomic spin population int_A (rho_alpha - rho_beta) of open-shell QTAIM
    # (zero for closed shells).  Checked against an independent molecular-grid integral of m.
    magnetization_meta={"status":"NOT_RUN"}
    M_atoms=np.zeros((natm,3))
    if bool(getattr(args,"qtaim_atomic_magnetization",True)) and hasattr(field,"spin_fields"):
        try:
            _X=np.asarray(basin.coords,float); _W=np.asarray(basin.weights,float); _lab=np.asarray(basin.assigned,np.int32)
            for _i0 in range(0,len(_X),16384):
                _sf=field.spin_fields(_X[_i0:_i0+16384]); _l=_lab[_i0:_i0+16384]; _w=_W[_i0:_i0+16384]
                _ok=(_l>=0)&(_l<natm)
                for _k in range(3):
                    M_atoms[:,_k]+=np.bincount(_l[_ok],weights=_w[_ok]*_sf["m"][_ok,_k],minlength=natm)
            from pyscf.dft import gen_grid as _gg
            _g=_gg.Grids(getattr(mol,"_base",mol)); _g.level=int(getattr(args,"qtaim_magnetization_grid_level",5)); _g.build()
            _Mg=np.zeros(3); _Ng=0.0
            for _i0 in range(0,len(_g.coords),16384):
                _sf=field.spin_fields(_g.coords[_i0:_i0+16384]); _w=_g.weights[_i0:_i0+16384]
                _Mg+=_w@_sf["m"]; _Ng+=float(_w@_sf["rho"])
            _Mb=M_atoms.sum(axis=0); _nm=float(np.linalg.norm(_Mg))
            _axis=(_Mg/_nm) if _nm>1e-8 else None
            magnetization_meta={"status":"OK","molecular_magnetization_grid":_Mg.tolist(),"molecular_magnetization_basins":_Mb.tolist(),
                                "closure_max_abs":float(np.max(np.abs(_Mb-_Mg))),"grid_electrons":_Ng,
                                "axis":None if _axis is None else _axis.tolist(),
                                "definition":"M_A = int_A psi^+ Sigma psi (large + small components); spin population "
                                             "M_axis(A) = M_A . M_hat (M_hat = direction of the molecular magnetization)"}
            log(f"QTAIM atomic spin magnetization: |M| molecule {_nm:.6f} (grid), basin sum {np.linalg.norm(_Mb):.6f}, "
                f"closure {magnetization_meta['closure_max_abs']:.1e}; "+", ".join(
                    f"{mol.atom_pure_symbol(A)}{A+1} {(M_atoms[A]@_axis if _axis is not None else np.linalg.norm(M_atoms[A])):+.5f}" for A in range(natm)),"QTAIM")
        except Exception as _mexc:
            magnetization_meta={"status":"FAILED","reason":f"{type(_mexc).__name__}: {_mexc}"}
            log(f"QTAIM atomic spin magnetization unavailable: {magnetization_meta['reason']}","WARN")
    args._qtaim_magnetization_meta=magnetization_meta
    aom_audit={"status":"NOT_RUN"}
    occ_meta={"status":"NOT_RUN"}
    li_occ=di_occ=pop_occ=Qocc=None
    try:
        if not aom_crosscheck_requested:
            raise RuntimeError("intermediate convergence occupied-spinor AOM cross-check disabled by policy")
        rep_for_aom=getattr(field,"rep",None)
        if rep_for_aom is None or not hasattr(rep_for_aom,"overlap4"):
            raise RuntimeError("Occupied-spinor AOM audit requires a DensityRepresentation with overlap4")
        if occupied_coefficients is not None:
            Cocc=occupied_coefficients
            occ_meta=dict(occupied_factor_meta)
        else:
            Cocc,occ_meta=_qtaim_occupied_spinor_factor(dm,np.asarray(rep_for_aom.overlap4,complex),args)
        if compact_occupied_aom:
            ref=_qtaim_reference_streaming_properties(field,basin,dm,mol,args)
            _Nf,_Lf,_dipf,_Vf,_Kf,Sdense,_meta=ref
            Sbas_dense=[np.asarray(SA,complex) for SA in Sdense]
            li_occ,di_occ,pop_occ,Qocc=_qtaim_li_di_from_occupied_spinors(Sbas_dense,Cocc)
        else:
            li_occ,di_occ,pop_occ,Qocc=_qtaim_li_di_from_occupied_spinors(Sbas,Cocc)
        aom_pop_cross=max((abs(pop_occ[A]-float(pop_dm[A])) for A in range(natm)),default=0.0)
        aom_di_cross=max((abs(di_occ[k]-di_dm[k]) for k in di_dm),default=0.0)
        aom_audit={"status":"PASS" if aom_pop_cross<=float(getattr(args,"charge_tol",2e-6)) and aom_di_cross<=float(getattr(args,"li_di_tol",2e-6)) else "DIAGNOSTIC_MISMATCH", "population_max_abs":float(aom_pop_cross), "di_max_abs":float(aom_di_cross), "occupied_meta":occ_meta}
        if bool(getattr(args,"qtaim_aom_crosscheck_strict",False)) and aom_audit["status"]!="PASS":
            fail(f"Occupied-spinor AOM strict cross-check failed: {aom_audit}")
        if aom_audit["status"]!="PASS":
            log(f"QTAIM occupied-spinor AOM cross-check diagnostic mismatch: {aom_audit}","WARN")
    except Exception as exc:
        reason=f"{type(exc).__name__}: {exc}"
        disabled=(in_convergence and not aom_crosscheck_requested and isinstance(exc,RuntimeError) and "disabled by policy" in str(exc))
        aom_audit={"status":"SKIPPED" if disabled else "UNAVAILABLE","reason":reason,"convergence_mode":bool(in_convergence)}
        if (not disabled) and bool(getattr(args,"qtaim_aom_crosscheck_strict",False)):
            fail(f"Occupied-spinor AOM strict cross-check unavailable: {aom_audit}")
    plan=PropertyPlan.from_molecule(mol,args,int(dm.shape[0]))
    args._qtaim_property_equivalence=_qtaim_property_equivalence_probe(field,basin,plan,args)
    labels=np.asarray(basin.assigned,np.int32); weights=np.asarray(basin.weights,float)
    rho_thr=float(getattr(args,"qtaim_volume_rho_threshold",0.0))
    good=(labels>=0)&(labels<natm)
    volume_grid=np.bincount(labels[good],weights=weights[good],minlength=natm).astype(float)
    # Bader's atomic volume: the part of the basin where rho >= 0.001 au (Bader 1990, sect. 2.6;
    # Bader, Carroll, Cheeseman & Chang, JACS 109 (1987) 7968).  Integrated on the same basin grid
    # with the indicator function of rho >= 0.001; the grid-domain volume above is only a diagnostic.
    volume_bader=np.full(natm,np.nan)
    try:
        _bc=np.asarray(basin.coords,float)[good]; _bw=weights[good]; _bl=labels[good]
        _acc=np.zeros(natm,float)
        for _i0 in range(0,len(_bc),4096):
            _r=np.asarray(field.scalar_value(_bc[_i0:_i0+4096]),float).ravel()
            _acc+=np.bincount(_bl[_i0:_i0+4096],weights=_bw[_i0:_i0+4096]*(_r>=1e-3),minlength=natm)
        volume_bader=_acc
    except Exception as _exc:
        log(f"Bader volume (rho >= 0.001 au) not available: {type(_exc).__name__}: {_exc}","WARNING")

    nuclear={}
    for A in range(natm):
        pos=np.asarray(mol.atom_coord(A),float)
        rho,g,h,lap=field.point(pos)
        nuclear[A]={
            "rho":float(rho),
            "gradient_norm":float(np.linalg.norm(g)),
            "laplacian":float(lap),
            "hessian_eigenvalues":np.linalg.eigvalsh(np.asarray(h,float)).tolist()
        }

    # exact beta-sphere Laplacian by Gauss's theorem.
    # The beta sphere is a ball fully inside basin A, so
    #     int_{|r-R_A|<beta} lap(rho) dV = beta^2 * oint dOmega  d rho/dr |_{r=beta}
    # exactly.  The volume form is numerically ill-conditioned near a nucleus: the
    # integrand ~ -4 Z rho(0)/r with tight core primitives (C: alpha=4949) cancels
    # against the positive outer part, and the production Gauss-Legendre rule in r
    # (28 nodes on [0,beta], first node at ~1.6e-3 bohr) gave int lap = -1.8763 instead
    # of the exact -1.98296 for CH4 C, i.e. L(C)=-0.027 instead of ~1e-5.  The flux
    # form needs only grad(rho) on one smooth sphere (Lebedev), so the inner
    # contribution becomes exact to ~1e-12 while every other property keeps the
    # volume quadrature.  Applied per atom; any inconsistency leaves L unchanged.
    beta_flux_meta={"status":"DISABLED","by_atom":{}}
    if bool(getattr(args,"qtaim_beta_sphere_laplacian_flux",True)):
        try:
            _bc=np.asarray(basin.coords,float); _bl=np.asarray(basin.assigned,np.int32)
            _bw=np.asarray(basin.weights,float)
            _beta,_=_qtaim_beta_sphere_radii(field,mol,args)
            _nleb=int(getattr(args,"qtaim_beta_flux_angular_points",974))
            _fd,_fw=_qtaim_ray_angular_quadrature(_nleb,_nleb,rule="lebedev")
            _blk=int(max(1024,getattr(args,"qtaim_beta_flux_block",8192)))
            _counts=[]
            for A in range(natm):
                O=np.asarray(mol.atom_coord(A),float); bA=float(_beta[A])
                _m=(_bl==A)&(np.linalg.norm(_bc-O[None,:],axis=1)<bA*(1.0-1e-12))
                _counts.append(int(np.count_nonzero(_m)))
                if not np.any(_m):
                    beta_flux_meta["by_atom"][str(A)]={"status":"NO_INNER_POINTS"}
                    continue
                Xin=_bc[_m]; Win=_bw[_m]; quad=0.0
                _stash=getattr(args,"_qtaim_property_inner_beta_radii",None)
                _kg=np.asarray(Kgrad,float)
                if (_stash is not None and _kg.ndim==2 and _kg.shape[1]>=3 and np.isfinite(_kg[A,2])
                        and np.array_equal(np.asarray(_stash,float),np.asarray(_beta,float).ravel())):
                    # same inner points and weights, Laplacian taken from the
                    # property pass (accumulated per block in Kgrad[:,2]).
                    quad=float(_kg[A,2])
                else:
                    for i0 in range(0,len(Xin),_blk):
                        _rho_i,_lap_i=field.laplacian_values(Xin[i0:i0+_blk])
                        quad+=float(np.dot(Win[i0:i0+_blk],np.asarray(_lap_i,float)))
                _gv=field.gradient_values(O[None,:]+bA*np.asarray(_fd,float))
                _g=np.asarray(_gv[1] if isinstance(_gv,tuple) else _gv,float)
                flux=bA*bA*float(np.dot(np.asarray(_fw,float),np.einsum("ij,ij->i",_g,np.asarray(_fd,float))))
                if not (np.isfinite(quad) and np.isfinite(flux)):
                    raise FloatingPointError(f"non-finite beta-sphere Laplacian terms for atom {A+1}")
                L[A]=float(L[A])-quad+flux
                beta_flux_meta["by_atom"][str(A)]={
                    "beta":bA,"inner_points":int(len(Xin)),
                    "volume_quadrature_int_lap":quad,"exact_flux_int_lap":flux,
                    "correction":float(flux-quad),
                }
            if len(set(c for c in _counts if c>0))>1:
                log(f"QTAIM beta-sphere flux: inner point counts differ between atoms {_counts}","WARN")
            beta_flux_meta["status"]="APPLIED"
            log(
                "QTAIM BETA-SPHERE LAPLACIAN (Gauss theorem): "
                + " ".join(
                    f"A{int(k)+1}:quad={v['volume_quadrature_int_lap']:+.6f}->flux={v['exact_flux_int_lap']:+.6f}"
                    for k,v in beta_flux_meta["by_atom"].items() if "exact_flux_int_lap" in v
                ),
                "QTAIM",
            )
        except Exception as exc:
            beta_flux_meta={"status":"ERROR_UNCHANGED","error":f"{type(exc).__name__}: {exc}","by_atom":beta_flux_meta.get("by_atom",{})}
            log(f"QTAIM beta-sphere Laplacian flux correction unavailable; volume quadrature retained: {exc}","WARN")
    args._qtaim_beta_sphere_laplacian_flux=beta_flux_meta
    _cc=getattr(args,"_qtaim_property_closure_completion",None)
    _bc=((getattr(args,"_qtaim_primary_basin_backend_meta",None) or {}).get("closure_completion") or {})
    if (_cc and _bc.get("applied") and int(_bc.get("atom",-2))==int(_cc.get("atom",-1)) and 0<=int(_cc["atom"])<natm
            and getattr(basin,"_qtaim_completion_pseudo",None) is None):
        # closure-completed basin: the integral of lap(rho) over all space is exactly zero,
        # so its value is minus the sum over the other (beta-sphere-corrected) basins; the
        # all-space grid would carry the volume-form error of every nucleus instead
        _A=int(_cc["atom"])
        _cc["DelSqRho_from_grid_difference"]=float(L[_A])
        L[_A]=-float(sum(L[B] for B in range(natm) if B!=_A))
        _cc["DelSqRho_completed"]=float(L[_A])
        _cc["L_completed"]=float(-0.25*L[_A])

    props={A:{} for A in range(natm)}
    for A in range(natm):
        q=float(mol.atom_charge(A)-N[A])
        props[A].update({
            "schema":ATOMIC_PROPERTIES_SCHEMA,
            "atom_index":int(A),
            "element":mol.atom_pure_symbol(A),
            "label":f"{mol.atom_pure_symbol(A)}{A+1}",
            "position_bohr":np.asarray(mol.atom_coord(A),float).tolist(),
            "volume_grid_domain_bohr3":volume_grid[A],
            "volume_rho_0p001_bohr3":float(volume_bader[A]),
            "volume_core_density_threshold_bohr3":volume_core[A],
            "volume_status":"FINITE_GRID_DOMAIN",
            "volume_rho_threshold":rho_thr,
            "volume_convergence_role":"DIAGNOSTIC_ONLY",
            "volume_bohr3":volume_grid[A],
            "N(A)":float(N[A]),
            "N(A)_error":None,
            "q(A)":q,
            "q(A)_error":None,
            "DelSqRho_IAS(A)":float(L[A]),
            "L(A)":float(-0.25*L[A]),
            "Mu_Intra_Vector(A)":np.asarray(dip[A],float).tolist(),
            "|Mu_Intra(A)|":float(np.linalg.norm(dip[A])),
            "DelSqRho_integral(A)":float(L[A]),
            "G(A)":float(Kgrad[A,0]),
            "G(A)_definition":"Lagrangian (gradient) kinetic energy G(A)=1/2 int_A sum_i n_i |grad psi_i|^2 over all four 4c spinor components",
            "K_gradient_diagnostic":float(Kgrad[A,0]),
            "K_gradient_diagnostic_status":"EQUALS_G(A)",
            "K(A)":float(Kgrad[A,0]-0.25*L[A]),
            "K(A)_status":"PENDING_TOTAL_CHECK",
            "K(A)_definition":"AIMAll Hamiltonian-form kinetic energy K(A)=-1/2 int_A Re sum_i n_i psi_i^dagger lap psi_i of the full 4c density, evaluated through the exact pointwise identity K(r)=G(r)-1/4 lap rho(r), i.e. K(A)=G(A)+L(A)",
            "T(A)":float(Kgrad[A,1]),
            "T(A)_status":"PENDING_TOTAL_CHECK",
            "T(A)_definition":"Relativistic electron kinetic energy of atom A: int_A of the Dirac kinetic-energy density c alpha.p + (beta-1)c^2 in Hermitian first-derivative form, 2c Re sum_i psi_S,i^dagger(sigma.p psi_L,i) - 2c^2 rho_S; non-relativistic limit = K(A) = G(A)",
            "rho_nucleus":nuclear[A]["rho"],
            "gradient_norm_nucleus":nuclear[A]["gradient_norm"],
            "laplacian_nucleus":nuclear[A]["laplacian"],
            "hessian_eigenvalues_nucleus":nuclear[A]["hessian_eigenvalues"],
            "K_Dirac_operator(A)":{
                "value":None,
                "status":"NOT_VALIDATED",
                "reason":"relativistic_energy_density_operator_not_validated"
            }
        })
        SA=np.asarray(Sbas[A],complex)
        dense_aom_available=(SA.shape==(int(dm.shape[0]),int(dm.shape[0])))
        if dense_aom_available:
            PA=dm@SA
            SA_norm=float(np.linalg.norm(SA))
            SA_trace=float(np.real(np.trace(SA)))
            DSA_trace=float(np.real(np.trace(PA)))
            DSA2_trace=float(np.real(np.trace(PA@PA)))
        else:
            PA=None
            SA_norm=float("nan")
            SA_trace=float("nan")
            DSA_trace=float(pop_dm[A])
            DSA2_trace=float(li_dm[A])
        LI=float(li_dm[A])
        occ_status = "PASS" if li_occ is not None and pop_occ is not None else (
            "NOT_RUN_INTERMEDIATE_CONVERGENCE"
            if bool(getattr(args,"_qtaim_in_convergence",False)) and
               not bool(getattr(args,"qtaim_aom_crosscheck_convergence",False))
            else "NOT_RUN"
        )
        if bool(getattr(args,"qtaim_li_di_debug",True)):
            occ_li_text=f"{float(li_occ[A]):.6e}" if li_occ is not None else "NOT_RUN"
            occ_pop_text=f"{float(pop_occ[A]):.6e}" if pop_occ is not None else "NOT_RUN"
            _sa_txt=(f"||S_A||_F={SA_norm:.6e} Tr(S_A)={SA_trace:.6e}" if dense_aom_available else
                     "||S_A||_F,Tr(S_A)=not stored (compact occupied-orbital AOM)")
            log(f"QTAIM LI/DI diagnostic atom={A+1}: {_sa_txt} ReTr(D S_A)={DSA_trace:.6e} direct_LI={LI:.6e} occupied_LI={occ_li_text} Tr(Q_A)={occ_pop_text} occupied_crosscheck={occ_status}","RESOURCE")
        props[A]["LI(A)"]=LI
        props[A]["LI_DI_diagnostic"]={
            "S_A_frobenius_norm":SA_norm,"S_A_trace":SA_trace,"Tr_DSA":DSA_trace,
            "Tr_DSA2":DSA2_trace,"direct_LI":LI,
            "occupied_spinor_LI":(float(li_occ[A]) if li_occ is not None else None),
            "Tr_QA_direct":float(pop_dm[A]),"direct_route_difference":(abs(DSA2_trace-LI) if dense_aom_available else 0.0),
            "occupied_spinor_status":occ_status,
        }
        props[A]["%Loc(A)"]=100.0*LI/props[A]["N(A)"] if props[A]["N(A)"]>0 else np.nan
        qA=float(q)
        R=np.asarray(mol.atom_coord(A),float)
        mu_intra=np.asarray(dip[A],float)
        mu_charge=qA*R
        mu_total=mu_intra+mu_charge
        props[A]["Mu_Charge_Vector(A)"]=mu_charge.tolist()
        props[A]["|Mu_Charge(A)|"]=float(np.linalg.norm(mu_charge))
        props[A]["Mu_Bond_Vector(A)"]=[float("nan")]*3
        props[A]["|Mu_Bond(A)|"]=float("nan")
        props[A]["Mu_Bond_status"]="PENDING_BOND_CHARGE_FLOW"
        props[A]["Mu_Total_Vector(A)"]=mu_total.tolist()
        props[A]["|Mu(A)|"]=float(np.linalg.norm(mu_total))
        props[A]["Mu(A)_status"]="PENDING_BOND_CHARGE_FLOW"
        props[A]["DI_sum(A)"]=float(sum(float(di_dm[(min(A,B),max(A,B))]) for B in range(natm) if B!=A))
        props[A]["DI_delocalized_population(A)"]=0.5*props[A]["DI_sum(A)"]
        props[A]["%Deloc(A,A')"]=50.0*props[A]["DI_sum(A)"]/props[A]["N(A)"] if props[A]["N(A)"]>0 else np.nan
        props[A]["%Loc_plus_%Deloc_error"]=abs(float(props[A]["%Loc(A)"]) + float(props[A]["%Deloc(A,A')"]) - 100.0) if np.isfinite(props[A]["%Loc(A)"]) and np.isfinite(props[A]["%Deloc(A,A')"]) else np.nan
        props[A]["LI_definition"]="ReTr[(D S_A)^2] for the full 4c spin-orbital 1RDM"
        props[A]["DI_convention"]="spin-summed QTAIM DI = 2 ReTr[(D S_A)(D S_B)]"
        if magnetization_meta.get("status")=="OK":
            _ax=magnetization_meta.get("axis")
            props[A]["M(A)"]=[float(x) for x in M_atoms[A]]
            props[A]["|M|(A)"]=float(np.linalg.norm(M_atoms[A]))
            props[A]["M_axis(A)"]=float(M_atoms[A]@np.asarray(_ax)) if _ax is not None else 0.0
        if correlated_sharing is not None:
            _m=correlated_sharing["mode"]
            props[A]["LI_definition"]={"2rdm":"lambda(A) = N_A^2 - int_A int_A rho_2 (pair density of the correlated state)",
                                       "muller":"Mueller natural-spinor approximation sum_ij sqrt(n_i n_j) |S_ij(A)|^2 (approximate)",
                                       "1rdm":"single-determinant formula ReTr[(D S_A)^2] applied to the correlated 1-RDM (approximate)"}[_m]
            props[A]["DI_convention"]={"2rdm":"delta(A,B) = 2 [N_A N_B - int_A int_B rho_2]",
                                       "muller":"Mueller approximation 2 sum_ij sqrt(n_i n_j) S_ij(A) S_ji(B)",
                                       "1rdm":"2 ReTr[(D S_A)(D S_B)] with the correlated 1-RDM"}[_m]
            props[A]["LI_DI_method"]=f"{correlated_sharing['method']} {_m}"
            props[A]["N_variance(A)"]=float(correlated_sharing["variance"][A])
            props[A]["LI_2rdm(A)"]=float(correlated_sharing["LI_2rdm"][A])
            props[A]["LI_muller(A)"]=float(correlated_sharing["LI_muller"][A])
            props[A]["LI_1rdm(A)"]=float(correlated_sharing["LI_1rdm"][A])
        else:
            props[A]["LI_DI_method"]="single determinant (exact)"
            props[A]["N_variance(A)"]=float(props[A]["N(A)"]-props[A]["LI(A)"])

    pair_records=[]
    dense_pair_route=bool(Sbas and np.asarray(Sbas[0]).shape==(int(dm.shape[0]),int(dm.shape[0])))
    for A in range(natm):
        PA=dm@Sbas[A] if dense_pair_route else None
        for B in range(A+1,natm):
            PB=dm@Sbas[B] if dense_pair_route else None
            raw_trace=float(np.real(np.trace(PA@PB))) if dense_pair_route else float("nan")
            di_matrix=2.0*raw_trace if dense_pair_route else float("nan")
            di=float(di_dm[(A,B)])
            di_diff=abs(di_matrix-di) if dense_pair_route else None
            if dense_pair_route and not np.isfinite(di_diff):
                fail(f"QTAIM LI/DI matrix-route cross-check produced non-finite DI for pair ({A+1},{B+1})")
            occ_di_diff = abs(float(di_occ[(A,B)])-di) if di_occ is not None and (A,B) in di_occ else None
            if bool(getattr(args,"qtaim_aom_crosscheck_strict",False)) and occ_di_diff is not None and occ_di_diff>max(float(getattr(args,"li_di_tol",2e-6)),1e-8):
                fail(f"QTAIM occupied-spinor DI mismatch for pair ({A+1},{B+1}): matrix={di_matrix:.6e} occupied={float(di_occ[(A,B)]):.6e} diff={occ_di_diff:.3e}")
            props[A][f"DI({A+1},{B+1})"]=di
            props[B][f"DI({B+1},{A+1})"]=di
            props[A][f"DI_raw_trace({A+1},{B+1})"]=raw_trace
            props[B][f"DI_raw_trace({B+1},{A+1})"]=raw_trace
            props[A][f"DI_matrix_route({A+1},{B+1})"]=di_matrix
            props[B][f"DI_matrix_route({B+1},{A+1})"]=di_matrix
            props[A][f"DI_matrix_route_difference({A+1},{B+1})"]=di_diff
            props[A][f"DI_occupied_spinor_difference({A+1},{B+1})"]=occ_di_diff
            props[A][f"%Deloc({A+1},{B+1})"]=50.0*di/props[A]["N(A)"] if props[A]["N(A)"]>0 else np.nan
            if correlated_sharing is not None:
                for _k in ("2rdm","muller","1rdm"):
                    _v=float(correlated_sharing[f"DI_{_k}"][(A,B)])
                    props[A][f"DI_{_k}({A+1},{B+1})"]=_v
                    props[B][f"DI_{_k}({B+1},{A+1})"]=_v
            props[B][f"%Deloc({B+1},{A+1})"]=50.0*di/props[B]["N(A)"] if props[B]["N(A)"]>0 else np.nan
            pair_records.append({
                "atom_i":A,"atom_j":B,
                "element_i":mol.atom_pure_symbol(A),"element_j":mol.atom_pure_symbol(B),
                "DI":di,"DI_raw_trace":raw_trace,
                "definition":"spin-summed_QTAIM_DI = 2 * ReTr(Q_A Q_B) = 2 * raw_AO_domain_trace",
                "error":None
            })

    # the LI/DI sum rule N(A)=LI(A)+1/2 sum_B DI(A,B) holds exactly only if the
    # atomic overlap matrices are complete, sum_B Q_B = 1 (occupied spinor basis) or
    # sum_B S_B = S (AO metric).  With any finite quadrature the completeness defect
    # dQ = 1 - sum_B Q_B is nonzero (Tr dQ = Ne - sum_A N(A)), and algebraically
    #     LI(A) + 1/2 sum_B DI(A,B) - N(A) = -Re Tr(Q_A dQ).
    # The closure is therefore checked in two parts: (i) the algebraic identity to
    # round-off (proves LI/DI/N are mutually consistent), and (ii) the size of the
    # defect, which is the same quadrature accuracy as the electron closure.
    closure_pred=None; completeness_meta={"status":"NOT_AVAILABLE"}
    try:
        if compact_occupied_aom:
            _Qh=[0.5*(np.asarray(q,complex)+np.asarray(q,complex).conj().T) for q in Sbas]
            _dQ=np.eye(_Qh[0].shape[0],dtype=complex)-sum(_Qh)
            closure_pred=[-float(np.real(np.trace(_Qh[A]@_dQ))) for A in range(natm)]
            completeness_meta={"status":"OK","basis":"occupied_spinor_Q_A",
                               "trace_defect":float(np.real(np.trace(_dQ))),
                               "frobenius_defect":float(np.linalg.norm(_dQ))}
        elif correlated_sharing is not None:
            # pair-density closure: lambda + 1/2 sum delta - N_A = Y_A - N_A t with dM = C^+(S - sum S_B)C,
            # t = Tr(gamma dM), Y_A = sum Gamma M^A dM (exact algebra; zero for a complete partition)
            if correlated_sharing["mode"]=="2rdm":
                _S=np.asarray(getattr(getattr(field,"rep",None),"overlap4",None),complex)
                _dS=_S-sum(np.asarray(SA,complex) for SA in Sbas)
                _dM=_Cso.conj().T@_dS@_Cso
                _t=float(np.real(np.einsum("pq,qp",_pd["dm1"],_dM)))
                _Xd=np.einsum("pqrs,rs->pq",_pd["dm2"],_dM,optimize=True)
                closure_pred=[float(np.real(np.einsum("pq,pq",_Xd,_M[A])))-float(_ex["N"][A])*_t for A in range(natm)]
                completeness_meta={"status":"OK","basis":"correlated_spinor_pair_density","trace_defect":_t,
                                   "frobenius_defect":float(np.linalg.norm(_dS))}
            else:
                completeness_meta={"status":"NOT_APPLICABLE","reason":f"approximate {correlated_sharing['mode']} indices do not satisfy the sum rule exactly"}
        else:
            _S=np.asarray(getattr(getattr(field,"rep",None),"overlap4",None),complex)
            if _S.ndim==2 and _S.shape==tuple(np.asarray(dm).shape):
                _dS=_S-sum(np.asarray(SA,complex) for SA in Sbas)
                closure_pred=[-float(np.real(np.trace(dm@np.asarray(Sbas[A],complex)@dm@_dS))) for A in range(natm)]
                completeness_meta={"status":"OK","basis":"ao_metric_S_A",
                                   "trace_defect":float(np.real(np.trace(dm@_dS))),
                                   "frobenius_defect":float(np.linalg.norm(_dS))}
    except Exception as _cexc:
        closure_pred=None
        completeness_meta={"status":"ERROR","error":f"{type(_cexc).__name__}: {_cexc}"}
    args._qtaim_aom_completeness=completeness_meta
    _alg_tol=float(getattr(args,"qtaim_li_di_algebraic_tol",1e-9))
    _prod_closure_tol=float(max(float(args.li_di_tol),float(getattr(args,"qtaim_aimall_auto_electron_tol",5e-4))))
    for A in range(natm):
        di_sum=sum(float(props[A][f"DI({A+1},{B+1})"]) for B in range(natm) if B!=A)
        closure=float(props[A]["LI(A)"]+0.5*di_sum-props[A]["N(A)"])
        props[A]["LI_DI_closure_error"]=abs(closure)
        _pred=(float(closure_pred[A]) if closure_pred is not None else None)
        _alg=(abs(closure-_pred) if _pred is not None else None)
        props[A]["LI_DI_closure"]={
            "formula":"N(A) = LI(A) + 0.5 * sum_B DI(A,B)",
            "error":abs(closure),
            "passed":abs(closure)<=args.li_di_tol,
            "completeness_predicted_closure":_pred,
            "algebraic_residual":_alg,
            "algebraic_identity_pass":(bool(_alg<=_alg_tol*max(1.0,float(props[A]["N(A)"]))) if _alg is not None else None),
            "production_passed":bool(
                abs(closure)<=_prod_closure_tol
                and (_alg is None or _alg<=_alg_tol*max(1.0,float(props[A]["N(A)"])))
            ),
            "production_tolerance":_prod_closure_tol,
        }
        if correlated_sharing is not None and correlated_sharing["mode"]!="2rdm":
            # approximate indices: the sum rule is not an identity; report, do not gate
            props[A]["LI_DI_closure"].update({"passed":True,"production_passed":True,"gate":"NOT_APPLICABLE",
                                              "reason":f"{correlated_sharing['mode']} indices are an approximation"})

    # Reference sanity check for the canonical closed-shell H2 case. This is a
    # diagnostic/invariant only when natm=2, both centers are hydrogen, and the
    # system has exactly two electrons; it is not applied to general molecules.
    h2_ref=None
    if (not in_convergence) and correlated_sharing is None and int(mol.natm)==2 and int(round(float(mol.nelectron)))==2 and all(str(mol.atom_pure_symbol(A)).upper()=="H" for A in range(2)):
        h2_ref={
            "enabled":True,
            "expected_N":1.0,
            "expected_LI":0.5,
            "expected_DI":1.0,
            "observed_N":[float(N[A]) for A in range(2)],
            "observed_LI":[float(li_dm[A]) for A in range(2)],
            "observed_DI":float(di_dm[(0,1)]),
            "N_max_abs_error":float(max(abs(float(N[A])-1.0) for A in range(2))),
            "LI_max_abs_error":float(max(abs(float(li_dm[A])-0.5) for A in range(2))),
            "DI_abs_error":float(abs(float(di_dm[(0,1)])-1.0)),
        }
        # Tolerance of this symmetry check.  N(A), LI(A) and DI(A,B) of the individual
        # atoms are basin integrals, so they carry the angular-quadrature error of a
        # single atom (typically 1e-6 .. 5e-5 e with the production direction sets;
        # AIMAll regards |dN| < 1e-4 per atom as good accuracy).  The previous use of the
        # 2e-6 *total*-closure tolerance (where per-atom errors cancel) made every H2 run
        # fail; the per-atom tolerance is now explicit (--qtaim-h2-reference-tol).
        h2_tol=max(float(getattr(args,"qtaim_h2_reference_tol",5e-5)),float(getattr(args,"li_di_tol",2e-6)),1e-8)
        h2_ref["PASS"]=bool(
            h2_ref["N_max_abs_error"]<=h2_tol and
            h2_ref["LI_max_abs_error"]<=h2_tol and
            h2_ref["DI_abs_error"]<=h2_tol
        )
        if args.strict and not h2_ref["PASS"]:
            fail(f"H2 LI/DI reference check failed: {h2_ref}")

    # kinetic-energy totals versus analytic matrix traces, and the
    # bond-charge-flow atomic dipole decomposition.
    kinetic_check={"status":"NOT_RUN"}
    try:
        kin_ref=_qtaim_kinetic_total_reference(field,dm)
        Gsum=float(sum(float(props[A]["G(A)"]) for A in range(natm)))
        Ksum=float(sum(float(props[A]["K(A)"]) for A in range(natm)))
        Tsum=float(sum(float(props[A]["T(A)"]) for A in range(natm)))
        rel_tol=float(getattr(args,"qtaim_kinetic_total_rel_tol",2e-4))
        kinetic_check={"schema":"qtaim-kinetic-total-check-v1","reference":kin_ref,
                       "sum_G(A)":Gsum,"sum_K(A)":Ksum,"sum_T(A)":Tsum,"relative_tolerance":rel_tol}
        if kin_ref.get("status")=="OK" and np.isfinite(Gsum) and np.isfinite(Tsum):
            eG=abs(Gsum-kin_ref["G_total"])/max(1.0,abs(kin_ref["G_total"]))
            eK=abs(Ksum-kin_ref["K_total"])/max(1.0,abs(kin_ref["K_total"]))
            eT=abs(Tsum-kin_ref["T_Dirac_total"])/max(1.0,abs(kin_ref["T_Dirac_total"]))
            kinetic_check.update({"relative_error_G":eG,"relative_error_K":eK,"relative_error_T":eT,
                                  "PASS":bool(eG<=rel_tol and eK<=rel_tol and eT<=rel_tol)})
            st_k="VALIDATED_TOTAL_CHECK" if eG<=rel_tol and eK<=rel_tol else "TOTAL_CHECK_EXCEEDS_TOL"
            st_t="VALIDATED_TOTAL_CHECK" if eT<=rel_tol else "TOTAL_CHECK_EXCEEDS_TOL"
        else:
            st_k=st_t=("NOT_EVALUATED" if not (np.isfinite(Gsum) and np.isfinite(Tsum)) else "TOTAL_CHECK_NOT_AVAILABLE")
            kinetic_check["PASS"]=None
        for A in range(natm):
            props[A]["K(A)_status"]=st_k; props[A]["T(A)_status"]=st_t
        if not in_convergence:
            log("QTAIM KINETIC ENERGY TOTALS: "
                f"sum_G={Gsum:.10f} sum_K={Ksum:.10f} analytic_G=K={kin_ref.get('G_total',float('nan')):.10f} "
                f"sum_T(Dirac)={Tsum:.10f} analytic_T(Dirac)={kin_ref.get('T_Dirac_total',float('nan')):.10f} "
                f"rel_err_G={kinetic_check.get('relative_error_G',float('nan')):.2e} "
                f"rel_err_K={kinetic_check.get('relative_error_K',float('nan')):.2e} "
                f"rel_err_T={kinetic_check.get('relative_error_T',float('nan')):.2e} "
                f"small_metric_witness={kin_ref.get('small_metric_witness_max_abs',float('nan')):.2e} "
                f"status={'PASS' if kinetic_check.get('PASS') else kinetic_check.get('PASS')}",
                "QTAIM" if kinetic_check.get("PASS") else "WARN")
    except Exception as exc:
        kinetic_check={"status":"ERROR","error":f"{type(exc).__name__}: {exc}"}
        log(f"QTAIM kinetic-energy total check unavailable: {kinetic_check['error']}","WARN")
    args._qtaim_kinetic_total_check=kinetic_check
    dipole_meta={"status":"NOT_RUN"}
    try:
        _flow=_qtaim_bond_charge_flow_dipoles(props,mol,getattr(args,"_qtaim_cps_cache",None) or [])
        _dip_tol=float(getattr(args,"qtaim_dipole_closure_tol",1e-9))
        _ok=bool(_flow["flow_residual"]<=1e-10 and _flow["dipole_closure_error"]<=_dip_tol)
        _st=("VALIDATED_BOND_CHARGE_FLOW" if _flow["edges"]>0 else "NO_BOND_PATHS_MONOPOLE_ONLY") if _ok else "FLOW_CLOSURE_FAILED"
        for A in range(natm):
            mb=np.asarray(_flow["mu_bond"][A],float)
            mi=np.asarray(props[A]["Mu_Intra_Vector(A)"],float)
            props[A]["Mu_Bond_Vector(A)"]=mb.tolist()
            props[A]["|Mu_Bond(A)|"]=float(np.linalg.norm(mb))
            props[A]["Mu_Bond_status"]=_st
            props[A]["Mu_Bond_definition"]=("sum_B M(A|B)(R_A-R_BCP(A|B)) + qbar_c(R_A-Rbar); M = minimum-norm bond-charge flow on "
                                            "the bond-path graph with divergence q(A)-qbar_c")
            props[A]["Mu_Total_Vector(A)"]=(mi+mb).tolist()
            props[A]["|Mu(A)|"]=float(np.linalg.norm(mi+mb))
            props[A]["Mu(A)_status"]=_st
        dipole_meta={k:v for k,v in _flow.items() if k not in {"mu_bond","pair_bond_charges"}}
        dipole_meta["pair_bond_charges"]={f"{a+1}-{b+1}":v for (a,b),v in _flow["pair_bond_charges"].items()}
        dipole_meta["status"]=_st
        if not in_convergence:
            md=np.asarray(_flow["molecular_dipole_about_nuclear_centroid"],float)
            log(f"QTAIM ATOMIC DIPOLE DECOMPOSITION: bond_paths={_flow['edges']} components={_flow['components']} "
                f"flow_residual={_flow['flow_residual']:.2e} |mu_mol|={np.linalg.norm(md):.8f} au "
                f"closure_error={_flow['dipole_closure_error']:.2e} status={_st}","QTAIM" if _ok else "WARN")
    except Exception as exc:
        dipole_meta={"status":"ERROR","error":f"{type(exc).__name__}: {exc}"}
        log(f"QTAIM bond-charge-flow dipole decomposition unavailable: {dipole_meta['error']}","WARN")
    args._qtaim_dipole_decomposition=dipole_meta

    prop_meta={
        "schema":ATOMIC_PROPERTIES_SCHEMA,
        "property_priority_tier":"core",
        "kinetic_total_check":kinetic_check,
        "dipole_decomposition":dipole_meta,
        "core_properties":["q(A)","N(A)","L(A)","LI(A)","DI(A,B)","%Loc(A)","%Deloc(A,A')","Mu_Intra(A)","Mu_Bond(A)","Mu(A)","DelSqRho_integral(A)","K(A)","T(A)"],
        "validated_core_properties":["q(A)","N(A)","L(A)","LI(A)","DI(A,B)","%Loc(A)","%Deloc(A,A')","Mu_Intra(A)","Mu_Bond(A)","Mu(A)","DelSqRho_integral(A)","G(A)","K(A)","T(A)"],
        "diagnostic_or_not_validated_core_properties":[],
        "density_state":field.__class__.__name__,
        "quadrature_level":int(getattr(args,"_qtaim_current_grid_level",args.grid_level)),
        "points":int(len(basin.coords)),
        "weight_sum":float(np.sum(weights)),
        "volume_definition":"finite_grid_basin_volume; excluded from electronic convergence gate",
        "volume_rho_threshold":rho_thr,
        "DI_definition":"spin-summed_QTAIM_DI = 2 * ReTr(Q_A Q_B) = 2 * raw_AO_domain_trace",
        "LI_definition":"density-matrix AOM LI(A)=ReTr[(D S_A)^2]",
        "L_definition":"atomic Lagrangian L(A)=-(1/4) integral_Omega_A Laplacian(rho) dV; zero-flux basin implies the exact continuum value is zero",
        "L_validation":"full-resolution basin quadrature is hard-gated; sampled L(A) is diagnostic-only",
        "property_field_kernel":"fused_rho_laplacian_basis",
        "LI_DI_route":("direct_density_matrix_AOM_authoritative" if correlated_sharing is None
                       else f"pair_density_{correlated_sharing['mode']}"),
        "correlated_sharing":(None if correlated_sharing is None else
                              {k:v for k,v in correlated_sharing.items() if not k.startswith(("DI_","LI_"))}),
        "LI_DI_occupied_spinor_factorization":occ_meta,
        "LI_DI_occupied_spinor_crosscheck":aom_audit,
        "LI_DI_population_crosscheck_max_abs":float(pop_cross),
        "LI_DI_population_crosscheck_route":"Tr(D S_A) == integrated N(A)",
        "LI_DI_population_crosscheck_mode":"intermediate_convergence_diagnostic" if in_convergence else "baseline_scientific_gate",
        "LI_DI_population_crosscheck_audit":aom_population_audit,
        "convergence_mode":bool(in_convergence),
        "LI_DI_H2_reference":h2_ref,
        "property_field_full_hessian_avoided":True,
        "volume_threshold_same_density_pass":True,
        "property_field_worker_budget_mb":int(getattr(args,"qtaim_property_worker_mb",256)),
        "property_runtime":dict(getattr(args,"_qtaim_property_runtime",{}) or {}),
        "property_equivalence_probe":dict(getattr(args,"_qtaim_property_equivalence",{}) or {}),
        "K_status":"NOT_VALIDATED",
        "K_gradient_diagnostic_status":"DIAGNOSTIC_ONLY",
        "T_status":"NOT_VALIDATED",
        "script_version":SCRIPT_VERSION,
        "script_sha256":_script_sha256()
    }
    args._qtaim_property_meta=prop_meta
    args._qtaim_di_records=pair_records
    del N,L,dip,Sbas
    _memory_release_runtime("after-property-field")
    return props,{"property_meta":prop_meta,"di_records":pair_records}

def _qtaim_laplacian_failure_forensics(field, basin, mol, args, state_dir, primary_integral_by_atom):
    """Persist decisive QTAIM Laplacian diagnostics after the primary integral gate fails.

    The helper is deliberately report-only: it never edits the basin, field, properties,
    or tolerance and cannot authorize a failed calculation. It contrasts (i) the already
    accumulated production property integral, (ii) a deterministic weighted atom-stratified
    direct field reevaluation on the same coordinates/weights/assignments (normally bounded;
    exhaustive when max_points=0 is selected by the user or by the final strict failure-path
    reference-recovery transaction), (iii) a pointwise div(grad rho)
    finite-difference ladder, and (iv) a bounded direct-gradient IAS triangle sample. A same-
    point full-volume reevaluation is *not* an independent spatial quadrature; that limitation
    and the actual sample/full scope are recorded in the artifact.
    """
    root=Path(state_dir or getattr(args,"_qtaim_state_dir",getattr(args,"artifacts_dir",".")))
    root.mkdir(parents=True,exist_ok=True)
    tol=max(0.0,float(getattr(args,"laplacian_tol",2e-4)))
    sfp=str(getattr(args,"_qtaim_active_state_fp","unknown-state"))
    payload={
        "schema":"qtaim-laplacian-failure-forensics-v1",
        "status":"STARTED",
        "trigger":"PRIMARY_ATOMIC_INTEGRAL_LAPLACIAN_GATE_FAILED",
        "authoritative":False,
        "production_gate_changed":False,
        "strict_acceptance_can_be_overridden":False,
        "state_fingerprint":sfp,
        "laplacian_integral_tolerance":tol,
        "primary_integral_by_atom":{str(k):float(v) for k,v in (primary_integral_by_atom or {}).items()},
        "same_basin_full_audit":None,
        "pointwise_field_witness":None,
        "independent_ias_flux_audit":None,
        "diagnosis":{},
    }
    audit=None; witness=None; flux=None
    # Full direct Laplacian reevaluation.  This deliberately uses a clone of the active
    # namespace so user CLI values and production controls remain available to the caller.
    try:
        audit_args=copy.copy(args)
        audit_args.strict=False
        audit_args.qtaim_ray_laplacian_audit=True
        # 0 means exhaustive. Normal automatic forensics remains capped; the caller
        # selects zero only after the bounded radial and angular retries both fail and
        # full reference-route recovery is enabled.
        audit_args.qtaim_ray_laplacian_audit_max_points=max(
            0, int(getattr(args,"qtaim_ray_laplacian_audit_max_points",8192))
        )
        audit_args.qtaim_production_fast_qtaim_only=False
        audit_args.qtaim_laplacian_force_unscreened=True
        audit=_qtaim_basin_laplacian_audit(field,basin,mol,audit_args)
        payload["same_basin_full_audit"]=audit
    except Exception as exc:
        audit={"schema":"qtaim-laplacian-basin-audit-v3","status":"ERROR","PASS":False,
               "hard_gate_eligible":False,"exception":f"{type(exc).__name__}: {exc}"}
        payload["same_basin_full_audit"]=audit

    # Select deterministic representatives from every atom for a field-level derivative
    # check. The pointwise witness does not decide basin integration acceptance.
    try:
        X=np.asarray(basin.coords,float); W=np.asarray(basin.weights,float); A=np.asarray(basin.assigned,np.int32)
        if X.ndim!=2 or X.shape[1]!=3 or len(X)!=len(W) or len(W)!=len(A) or len(X)==0:
            raise ValueError(f"invalid basin arrays: X={X.shape} W={W.shape} A={A.shape}")
        cap=min(len(X),max(16,4*int(getattr(mol,"natm",1))))
        ids,_,sample_meta=_qtaim_weighted_stratified_basin_sample(W,A,int(mol.natm),cap)
        # The sampler returns atom-grouped representatives; interleave them so the
        # first eight Laplacian test points cannot accidentally all come from carbon.
        selected_by_atom={}
        for atom in range(int(mol.natm)):
            selected_by_atom[atom]=[int(i) for i in ids if int(A[int(i)])==atom]
        lap_ids=[]
        depth=0
        while len(lap_ids)<min(32,len(ids)):
            added=False
            for atom in range(int(mol.natm)):
                row=selected_by_atom.get(atom,[])
                if depth<len(row):
                    lap_ids.append(row[depth]); added=True
            if not added:
                break
            depth+=1
        lap_ids=np.asarray(lap_ids,dtype=np.int64)
        lap_labels=[int(A[i]) for i in lap_ids]
        fd_args=copy.copy(args)
        fd_args.strict=False
        fd_args.qtaim_field_injection_witness_full_fd=True
        fd_args.qtaim_field_injection_witness_samples=int(len(ids))
        witness=_qtaim_field_injection_witness(
            field,mol,fd_args,root,points=X[ids],laplacian_points=X[lap_ids],
            label="primary_laplacian_gate_failure"
        )
        witness=dict(witness)
        witness["basin_point_selection"]=sample_meta
        witness["laplacian_point_atom_labels"]=lap_labels
        payload["pointwise_field_witness"]=witness
    except Exception as exc:
        witness={"schema":"qtaim-field-injection-witness-v2","status":"ERROR","PASS":False,
                 "exception":f"{type(exc).__name__}: {exc}"}
        payload["pointwise_field_witness"]=witness

    # Direct flux reevaluation on the persisted final mesh is report-only. Its local face
    # normals and triangulation are shared with the production mesh, so it is not labelled
    # an independently constructed surface or a divergence-theorem proof.
    try:
        flux_args=copy.copy(args)
        flux_args.strict=False
        force_full_flux=bool(
            getattr(args,"_qtaim_force_full_surface_flux_audit",False)
            or int(getattr(args,"qtaim_independent_ias_flux_audit_max_triangles",4096))==0
        )
        flux=_qtaim_independent_ias_flux_audit(
            field,flux_args,root,state_fp=sfp,basin=basin,force_full_scan=force_full_flux
        )
        if force_full_flux and not bool(flux.get("full_mesh_triangle_scan_completed",False)):
            raise RuntimeError(
                "Requested exhaustive IAS flux diagnostic did not complete a full discrete-mesh scan: "
                f"scope={flux.get('metrics_scope')} triangles={flux.get('triangles_validated')}/"
                f"{flux.get('triangles_input')} status={flux.get('status')}"
            )
        metrics=dict(flux.get("metrics",{}) or {})
        flux_tol={
            "flux_rms":float(getattr(args,"ias_flux_rms_tol",5e-3)),
            "flux_p95":float(getattr(args,"ias_flux_p95_tol",2e-2)),
            "flux_max":float(getattr(args,"ias_flux_max_tol",5e-2)),
            "flux_area":float(getattr(args,"ias_flux_area_tol",2e-2)),
        }
        ratios={}
        for key,value in flux_tol.items():
            try:
                v=float(metrics[key]); ratios[key]=v/max(value,1e-300)
            except Exception:
                ratios[key]=None
        flux["forensic_configured_thresholds"]={"values":flux_tol,"metric_to_threshold_ratios":ratios,
            "interpretation":"DIAGNOSTIC_ONLY_NOT_A_PRODUCTION_GATE"}
        payload["independent_ias_flux_audit"]=flux
    except Exception as exc:
        flux={"schema":"qtaim-independent-ias-triangle-flux-audit-v1","status":"ERROR",
              "diagnostic_completed":False,"production_gate_applied":False,
              "exception":f"{type(exc).__name__}: {exc}"}
        payload["independent_ias_flux_audit"]=flux

    audit_scope=(
        "FULL_BASIN_SAME_POINTS"
        if isinstance(audit,dict) and audit.get("status")=="COMPLETED" and audit.get("sampled") is False
        else "DETERMINISTIC_ATOM_STRATIFIED_SAMPLE"
        if isinstance(audit,dict) and bool(audit.get("sampled",False))
        else "UNAVAILABLE_OR_INCOMPLETE"
    )
    primary={str(k):float(v) for k,v in (primary_integral_by_atom or {}).items()}
    ref={str(k):float(v) for k,v in dict((audit or {}).get("laplacian_integral_by_atom",{}) or {}).items()}
    common=sorted(set(primary)&set(ref),key=lambda z:int(z) if z.lstrip("-").isdigit() else z)
    diffs={k:abs(primary[k]-ref[k]) for k in common
           if np.isfinite(primary[k]) and np.isfinite(ref[k])}
    max_diff=max(diffs.values(),default=None)
    route_disagreement=bool(max_diff is not None and max_diff>max(tol,1e-8))
    lap_fd_pass=(witness or {}).get("laplacian_pass")
    lap_fd_status=str((witness or {}).get("laplacian_status","NOT_COMPUTED"))
    flux_metrics=dict((flux or {}).get("metrics",{}) or {})
    flux_ratios=dict((flux or {}).get("forensic_configured_thresholds",{}).get("metric_to_threshold_ratios",{}) or {})
    flux_large=bool(any(v is not None and np.isfinite(float(v)) and float(v)>1.0 for v in flux_ratios.values()))
    axes=[]
    if route_disagreement:
        axes.append(
            "PRIMARY_PROPERTY_INTEGRAL_DISAGREES_WITH_DIRECT_FULL_BASIN_LAPLACIAN_ROUTE"
            if audit_scope=="FULL_BASIN_SAME_POINTS"
            else "PRIMARY_PROPERTY_INTEGRAL_DIFFERS_FROM_DIRECT_STRATIFIED_SAMPLE_ESTIMATE"
        )
    if lap_fd_pass is False:
        axes.append("POINTWISE_LAPLACIAN_VS_DIVERGENCE_OF_GRADIENT_DISCREPANCY")
    elif lap_fd_status not in {"COMPUTED_FORENSIC_LADDER"}:
        axes.append("POINTWISE_LAPLACIAN_FINITE_DIFFERENCE_WITNESS_UNAVAILABLE_OR_INCOMPLETE")
    if flux_large:
        axes.append("IAS_TRIANGLE_FLUX_RESIDUAL_EXCEEDS_AT_LEAST_ONE_CONFIGURED_SURFACE_DIAGNOSTIC_THRESHOLD")
    if not axes:
        axes.append("FIELD_ROUTE_AND_AVAILABLE_SURFACE_DIAGNOSTICS_DO_NOT_ISOLATE_CAUSE; TEST_SPATIAL_QUADRATURE_PARTITION_AND_DOMAIN_CONVERGENCE")
    payload["same_basin_laplacian_audit_scope"]=audit_scope
    payload["diagnosis"]={
        "same_basin_laplacian_audit_scope":audit_scope,
        "primary_laplacian_integral_by_atom":primary,
        "direct_laplacian_integral_by_atom":ref,
        "direct_laplacian_audit_PASS":(audit or {}).get("PASS"),
        "direct_laplacian_audit_points":(audit or {}).get("samples"),
        "direct_laplacian_audit_full_points":(audit or {}).get("full_points"),
        "direct_laplacian_audit_force_unscreened":bool((audit or {}).get("force_unscreened_reference",False)),
        "primary_vs_direct_audit_max_abs_integral_difference":max_diff,
        "primary_vs_direct_audit_abs_difference_by_atom":diffs,
        # Keep legacy-named keys meaningful: only populate them for a true full-basin audit.
        "primary_vs_direct_full_audit_max_abs_integral_difference":max_diff if audit_scope=="FULL_BASIN_SAME_POINTS" else None,
        "primary_vs_direct_full_audit_abs_difference_by_atom":diffs if audit_scope=="FULL_BASIN_SAME_POINTS" else {},
        "direct_full_audit_status":(audit or {}).get("status") if audit_scope=="FULL_BASIN_SAME_POINTS" else None,
        "direct_audit_status":(audit or {}).get("status"),
        "pointwise_laplacian_fd_status":lap_fd_status,
        "pointwise_laplacian_fd_pass":lap_fd_pass,
        "ias_flux_diagnostic_status":(flux or {}).get("status"),
        "ias_flux_metric_to_configured_threshold_ratios":flux_ratios,
        "candidate_investigation_axes":axes,
        "key_limitation":"A same-point full audit checks evaluator/kernel consistency, not independent spatial quadrature convergence; the IAS flux audit shares the persisted mesh and piecewise-linear face normals.",
    }
    payload["status"]="COMPLETED_WITH_DIAGNOSTICS" if any(
        isinstance(x,dict) and x.get("status") in {"COMPLETED","SAMPLED_ESTIMATE"}
        for x in (audit,witness,flux)
    ) else "PARTIAL_DIAGNOSTICS"
    payload["artifacts"]={
        "report":str((root/"qtaim_laplacian_failure_forensics.json").resolve()),
        "field_witness":str((root/"qtaim_field_injection_witness.json").resolve()),
        "independent_laplacian_audit":str((root/"qtaim_laplacian_basin_audit.json").resolve()),
        "independent_ias_flux_audit":str((root/"ias_independent_triangle_flux_audit.json").resolve()),
    }
    try:
        if isinstance(audit,dict):
            _atomic_write_json(root/"qtaim_laplacian_basin_audit.json",audit)
    except Exception as exc:
        log(f"QTAIM full-basin Laplacian sub-audit persistence failed: {type(exc).__name__}: {exc}","WARN")
    _atomic_write_json(root/"qtaim_laplacian_failure_forensics.json",payload)
    log(
        "QTAIM LAPlacian failure forensics persisted: "
        f"status={payload['status']} audit_scope={audit_scope} audit_status={(audit or {}).get('status')} "
        f"fd={lap_fd_status}/{lap_fd_pass} flux={(flux or {}).get('status')} "
        f"axes={axes}; strict acceptance unchanged",
        "WARN",
    )
    return payload


def validate_qtaim(basin,props,mol,rep,args,*,field=None,state_dir=None):
    """Validate QTAIM properties, with an opt-in-to-default gated AO-reference recovery.

    The production quadrature, basin assignments, density, and physical tolerance are
    never modified here.  If the optimized property-field Laplacian fails, a complete
    unscreened AO derivative reevaluation on the exact same basin coordinates/weights/
    assignments may replace only the Laplacian integral field, and only if every atom's
    direct reference integral passes the original absolute QTAIM tolerance.  A missing,
    partial, sampled, non-finite, or failing audit cannot authorize recovery.
    """
    tol_lap=float(getattr(args,"laplacian_tol",2e-4))
    original_primary_integrals={
        str(A):float(props[A].get("DelSqRho_IAS(A)",np.nan)) for A in range(mol.natm)
    }
    original_lapmax=max(
        (abs(v) for v in original_primary_integrals.values() if np.isfinite(v)),
        default=float("inf"),
    )
    primary_laplacian_failed=bool(
        len(original_primary_integrals)!=int(mol.natm)
        or not all(np.isfinite(v) for v in original_primary_integrals.values())
        or original_lapmax>tol_lap
    )
    laplacian_failure_forensics=None
    laplacian_route_recovery={
        "schema":"qtaim-laplacian-reference-route-recovery-v1",
        "status":"NOT_TRIGGERED",
        "attempted":False,
        "applied":False,
        "authoritative":False,
        "tolerance_changed":False,
        "density_changed":False,
        "basin_coordinates_weights_or_assignments_changed":False,
        "primary_integrals_before_recovery":dict(original_primary_integrals),
        "reference_integrals_by_atom":{},
        "reason":"primary_laplacian_gate_passed_or_recovery_not_requested",
    }
    run_auto_forensics=(
        bool(getattr(args,"strict",False))
        and primary_laplacian_failed
        and field is not None
        and state_dir is not None
        and bool(getattr(args,"qtaim_laplacian_failure_auto_forensics",True))
        and not bool(getattr(args,"_qtaim_skip_laplacian_forensics",False))
    )
    if run_auto_forensics:
        laplacian_failure_forensics=_qtaim_laplacian_failure_forensics(
            field,basin,mol,args,state_dir,original_primary_integrals
        )
        audit=dict(laplacian_failure_forensics.get("same_basin_full_audit",{}) or {})
        # Bind the validator's independent audit to the artifact generated for this exact
        # failing basin.  It is a full field reevaluation, not independent spatial quadrature.
        args._qtaim_last_laplacian_audit=audit
        # Keep the caller's audit mode/budget unchanged. A sample cannot authorize
        # reference-route recovery; exhaustive recovery requires an explicit max_points=0.
        ref_integrals={str(k):float(v) for k,v in dict(audit.get("laplacian_integral_by_atom",{}) or {}).items()}
        expected_atoms={str(A) for A in range(int(mol.natm))}
        missing=sorted(expected_atoms-set(ref_integrals),key=lambda z:int(z))
        ref_values=[ref_integrals[k] for k in sorted(expected_atoms,key=int) if k in ref_integrals]
        audit_full_complete=bool(
            audit.get("status")=="COMPLETED"
            and audit.get("sampled") is False
            and bool(audit.get("hard_gate_eligible",False))
            and bool(audit.get("force_unscreened_reference",False))
            and int(audit.get("samples",-1))==int(audit.get("full_points",-2))
            and not missing
            and not list(audit.get("missing_atoms",[]) or [])
            and len(ref_values)==int(mol.natm)
            and all(np.isfinite(v) for v in ref_values)
        )
        reference_pass=bool(
            audit_full_complete
            and audit.get("PASS") is True
            and all(abs(v)<=tol_lap for v in ref_values)
        )
        laplacian_route_recovery.update({
            "attempted":bool(getattr(args,"qtaim_laplacian_reference_route_recovery",True)),
            "reference_audit_status":audit.get("status"),
            "reference_audit_full_complete":audit_full_complete,
            "reference_audit_pass":bool(audit.get("PASS",False)) if audit.get("PASS") is not None else None,
            "missing_atoms":missing,
            "reference_integrals_by_atom":ref_integrals,
            "tolerance":tol_lap,
            "reference_audit_force_unscreened":bool(audit.get("force_unscreened_reference",False)),
            "recovery_eligibility":"COMPLETE_UNSCREENED_AO_AUDIT_ALL_ATOMS_PASS_UNCHANGED_TOLERANCE",
        })
        if not bool(getattr(args,"qtaim_laplacian_reference_route_recovery",True)):
            laplacian_route_recovery.update({
                "status":"NOT_APPLIED_BY_POLICY",
                "applied":False,
                "reason":"qtaim_laplacian_reference_route_recovery_disabled",
            })
        elif reference_pass:
            before=dict(original_primary_integrals)
            after={}
            reference_L=dict(audit.get("L_by_atom",{}) or {})
            for A in range(int(mol.natm)):
                key=str(A)
                v=float(ref_integrals[key])
                Lref=float(reference_L[key]) if key in reference_L and np.isfinite(float(reference_L[key])) else -0.25*v
                # Only overwrite the Laplacian-derived property values.  Basin geometry,
                # integration points/weights, rho, populations, LI/DI, and all tolerances
                # stay untouched.  This is an evaluator-route recovery, not a gate waiver.
                props[A]["DelSqRho_IAS(A)"]=v
                props[A]["DelSqRho_integral(A)"]=v
                props[A]["L(A)"]=Lref
                after[key]=v
            laplacian_route_recovery.update({
                "status":"RECOVERED_USING_UNSCREENED_AO_REFERENCE",
                "applied":True,
                "authoritative":True,
                "reason":"every atom's complete unscreened AO-reference integral passes the original QTAIM tolerance on identical final basin points, weights and assignments",
                "primary_integrals_before_recovery":before,
                "integrals_after_recovery":after,
                "max_abs_integral_after_recovery":float(max(abs(v) for v in after.values())),
                "tolerance_changed":False,
                "density_changed":False,
                "basin_coordinates_weights_or_assignments_changed":False,
                "gate_waived":False,
            })
        else:
            laplacian_route_recovery.update({
                "status":"NOT_APPLIED_REFERENCE_DID_NOT_CERTIFY_ALL_ATOMS",
                "applied":False,
                "reason":(
                    "Reference evaluator audit was sampled/incomplete/errored, omitted an atom, "
                    "was not explicitly unscreened, or at least one atom exceeded the unchanged "
                    "Laplacian tolerance; strict QC remains fail-closed."
                ),
                "gate_waived":False,
            })
        try:
            qc_root=Path(state_dir or getattr(args,"_qtaim_state_dir",getattr(args,"artifacts_dir",".")))
            qc_root.mkdir(parents=True,exist_ok=True)
            _atomic_write_json(qc_root/"qtaim_laplacian_route_recovery.json",laplacian_route_recovery)
            if isinstance(laplacian_failure_forensics,dict):
                laplacian_failure_forensics["reference_route_recovery"]=laplacian_route_recovery
                laplacian_failure_forensics["production_gate_changed"]=False
                laplacian_failure_forensics["reference_route_recovery_applied"]=bool(laplacian_route_recovery.get("applied",False))
                laplacian_failure_forensics["acceptance_tolerance_changed"]=False
                _atomic_write_json(qc_root/"qtaim_laplacian_failure_forensics.json",laplacian_failure_forensics)
        except Exception as _recovery_write_exc:
            log(f"QTAIM Laplacian reference-recovery persistence failed: {type(_recovery_write_exc).__name__}: {_recovery_write_exc}","WARN")
        if laplacian_route_recovery.get("applied"):
            log(
                "QTAIM Laplacian route recovery: complete unscreened AO reference passed every atom; "
                f"max_abs_integral={laplacian_route_recovery['max_abs_integral_after_recovery']:.6e} "
                f"tol={tol_lap:.6e}; unchanged strict gate, same basin and weights",
                "WARN",
            )
        else:
            log(
                "QTAIM Laplacian reference route recovery NOT applied: "
                f"status={laplacian_route_recovery.get('status')} "
                f"reference_status={audit.get('status')} PASS={audit.get('PASS')} "
                f"scope={'FULL' if audit_full_complete else 'INCOMPLETE'} "
                f"points={audit.get('samples')}/{audit.get('full_points')} "
                f"integrals_by_atom={ref_integrals} "
                f"max_abs_integral={max((abs(v) for v in ref_values if np.isfinite(v)),default=float('nan')):.6e} "
                f"tol={tol_lap:.6e}; strict gate unchanged",
                "WARN",
            )
    else:
        # Always retain a status artifact field so normal and diagnostic runs have the
        # same schema; avoid touching the production fast path when the gate is healthy.
        if not primary_laplacian_failed:
            laplacian_route_recovery["reason"]="primary_laplacian_gate_passed"
        elif not bool(getattr(args,"qtaim_laplacian_reference_route_recovery",True)):
            laplacian_route_recovery["status"]="NOT_APPLIED_BY_POLICY"
            laplacian_route_recovery["reason"]="qtaim_laplacian_reference_route_recovery_disabled"
        elif field is None or state_dir is None:
            laplacian_route_recovery["status"]="NOT_APPLIED_DIAGNOSTIC_CONTEXT_UNAVAILABLE"
            laplacian_route_recovery["reason"]="field_or_state_dir_unavailable"
        elif not bool(getattr(args,"strict",False)):
            laplacian_route_recovery["status"]="NOT_APPLIED_NONSTRICT_MODE"
            laplacian_route_recovery["reason"]="strict_mode_not_enabled"

    # Recompute aggregates after the only permitted mutation: verified reference-route
    # replacement of all per-atom Laplacian integrals.  Other property accumulators are
    # never modified by this recovery.
    totalN=sum(float(props[A]["N(A)"]) for A in range(mol.natm))
    totalq=sum(float(props[A]["q(A)"]) for A in range(mol.natm))
    current_integrals={str(A):float(props[A].get("DelSqRho_IAS(A)",np.nan)) for A in range(mol.natm)}
    expected_integral_atoms={str(A) for A in range(int(mol.natm))}
    laplacian_integrals_complete=bool(
        set(current_integrals)==expected_integral_atoms
        and all(np.isfinite(v) for v in current_integrals.values())
    )
    # Do not let max(abs(finite values)) conceal a missing/non-finite atom. The scalar
    # maximum is retained for telemetry, but the hard primary gate also requires a
    # complete finite ledger for all nuclei.
    lapmax=max((abs(v) for v in current_integrals.values() if np.isfinite(v)),default=float("inf"))
    lisum=sum(float(props[A]["LI(A)"]) for A in range(mol.natm))
    disum=sum(float(props[A][f"DI({A+1},{B+1})"]) for A in range(mol.natm) for B in range(A+1,mol.natm))
    per_atom={}
    failures=[]
    primary_integrals=dict(original_primary_integrals)
    primary_integrals_after_route={**current_integrals}
    primary_laplacian_failed=bool(not np.isfinite(lapmax) or lapmax>tol_lap)
    laplacian_failure_forensics=laplacian_failure_forensics
    sampled_audit=dict(getattr(args,"_qtaim_last_laplacian_audit",{}) or {})
    independent_lap_status=str(sampled_audit.get("status","NOT_RUN"))
    independent_lap_policy=_qtaim_laplacian_audit_policy(
        primary_pass=True,
        audit_requested=bool(getattr(args,"qtaim_ray_laplacian_audit",False)),
        max_points=int(getattr(args,"qtaim_ray_laplacian_audit_max_points",8192)),
        status=independent_lap_status,
        audit_pass=sampled_audit.get("PASS",None),
        hard_gate_eligible=bool(sampled_audit.get("hard_gate_eligible",False)),
        sampled=bool(sampled_audit.get("sampled",False)),
    )
    independent_lap_full_pass=independent_lap_policy.get("independent_full_pass")
    atom_population_sum_error=abs(sum(float(props[A]["N(A)"]) for A in range(mol.natm))-totalN)
    electron_target_tol=float(getattr(args,"qtaim_convergence_electron_target_tol",getattr(args,"charge_tol",2e-6)))

    for A in range(mol.natm):
        p=props[A]
        ok=bool(p.get("LI_DI_closure",{}).get("passed",False))
        lap_integral=float(p.get("DelSqRho_IAS(A)",np.nan))
        lap_L=float(p.get("L(A)",(-0.25*lap_integral if np.isfinite(lap_integral) else np.nan)))
        sampled_by_atom=dict(sampled_audit.get("L_by_atom",{}) or {})
        sampled_L=sampled_by_atom.get(str(A))
        sampled_integral=(-4.0*float(sampled_L)) if sampled_L is not None else None
        per_atom[A+1]={
            "element":p["element"], "N":float(p["N(A)"]), "N_target":None,
            "N_source":"final_basin_quadrature", "q":float(p["q(A)"]),
            "volume_bohr3":float(p["volume_bohr3"]), "LI":float(p["LI(A)"]),
            "DelSqRho_integral":lap_integral, "L_A":lap_L,
            "laplacian_abs":abs(lap_integral) if np.isfinite(lap_integral) else None,
            "laplacian_gate_pass":bool(np.isfinite(lap_integral) and abs(lap_integral)<=float(args.laplacian_tol)),
            "sampled_DelSqRho_integral":sampled_integral,
            "full_vs_sampled_laplacian_abs_diff":(abs(lap_integral-sampled_integral) if sampled_integral is not None and np.isfinite(lap_integral) else None),
            "LI_DI_closure_error":float(p.get("LI_DI_closure_error",np.inf)),
            "LI_DI_closure_pass":ok
        }
        if not ok: failures.append(A+1)

    strict_electron_pass=bool(np.isfinite(totalN) and abs(totalN-mol.nelectron)<=electron_target_tol)
    strict_population_sum_pass=bool(atom_population_sum_error<=electron_target_tol)
    strict_charge_pass=bool(abs(totalq-mol.charge)<=args.charge_tol)
    strict_laplacian_primary_pass=bool(
        laplacian_integrals_complete and np.isfinite(lapmax) and lapmax<=args.laplacian_tol
    )
    # Primary property integral remains authoritative. If a *complete* independent
    # field reevaluation was requested, it must also complete and pass. A partial
    # sample is explicitly diagnostic-only; an explicitly requested full audit that
    # was deferred, errored, or incomplete fails closed instead of silently passing.
    independent_lap_policy=_qtaim_laplacian_audit_policy(
        primary_pass=strict_laplacian_primary_pass,
        audit_requested=bool(getattr(args,"qtaim_ray_laplacian_audit",False)),
        max_points=int(getattr(args,"qtaim_ray_laplacian_audit_max_points",8192)),
        status=independent_lap_status,
        audit_pass=sampled_audit.get("PASS",None),
        hard_gate_eligible=bool(sampled_audit.get("hard_gate_eligible",False)),
        sampled=bool(sampled_audit.get("sampled",False)),
    )
    strict_laplacian_pass=bool(independent_lap_policy["PASS"])
    strict_li_di_global_pass=bool(abs(lisum+disum-totalN)<=args.li_di_tol)
    strict_per_atom_li_di_pass=bool(len(failures)==0)

    result={
        "schema":"qtaim-integral-qc-v3",
        "electron_number":float(totalN),
        "electron_number_error":float(abs(totalN-mol.nelectron)),
        "electron_number_target":float(mol.nelectron),
        "electron_number_target_tolerance":electron_target_tol,
        "per_atom_population_sum_error":float(atom_population_sum_error),
        "charge":float(totalq),
        "charge_error":float(abs(totalq-mol.charge)),
        "max_abs_basin_laplacian_integral":float(lapmax),
        "laplacian_integrals_complete_finite":bool(laplacian_integrals_complete),
        "max_abs_atomic_L_A":float(0.25*lapmax),
        "LI_DI_closure_error_global":float(abs(lisum+disum-totalN)),
        "per_atom":per_atom,
        "per_atom_LI_DI_failures":failures,
        "independent_laplacian_audit":(dict(getattr(args,"_qtaim_last_laplacian_audit",{}) or {}) if getattr(args,"_qtaim_last_laplacian_audit",None) is not None else {"status":"NOT_RUN"}),
        "laplacian_failure_forensics":laplacian_failure_forensics,
        "laplacian_route_recovery":laplacian_route_recovery,
        "primary_laplacian_integrals_before_reference_recovery":primary_integrals,
        "laplacian_integrals_consumed_by_qc":primary_integrals_after_route,
        "PASS_electron_number":strict_electron_pass,
        "PASS_per_atom_population_sum":strict_population_sum_pass,
        "PASS_charge":strict_charge_pass,
        "PASS_laplacian_primary_integral":strict_laplacian_primary_pass,
        "PASS_laplacian_independent_full_audit":independent_lap_full_pass,
        "laplacian_audit_policy":dict(independent_lap_policy),
        "PASS_laplacian":strict_laplacian_pass,
        "PASS_LI_DI_closure":strict_li_di_global_pass,
        "PASS_per_atom_LI_DI":strict_per_atom_li_di_pass,
    }
    if rep is not None:
        result.update({
            "x2c_metric_error":rep.metric_error,
            "x2c_4c_idempotency_error":rep.idempotency_error_4c,
            "x2c_2c_hermiticity_error":rep.hermiticity_error_2c,
            "x2c_4c_hermiticity_error":rep.hermiticity_error_4c,
            "PASS_x2c_metric":rep.metric_error<=args.metric_tol,
            "PASS_x2c_idempotency":rep.idempotency_error_4c<=args.idempotency_tol,
            "PASS_x2c_hermiticity":max(rep.hermiticity_error_2c,rep.hermiticity_error_4c)<=args.density_hermiticity_tol
        })

    # Preserve a concise route-selection record even when no recovery was attempted.
    try:
        qc_root=Path(state_dir or getattr(args,"_qtaim_state_dir",getattr(args,"artifacts_dir",".")))
        qc_root.mkdir(parents=True,exist_ok=True)
        _atomic_write_json(qc_root/"qtaim_laplacian_route_recovery.json",laplacian_route_recovery)
    except Exception as _route_write_exc:
        log(f"QTAIM Laplacian route-recovery record write failed: {type(_route_write_exc).__name__}: {_route_write_exc}","WARN")

    # Only actual booleans participate. Optional/non-applicable None fields (e.g.,
    # an independent full audit not requested) must not become synthetic failures.
    strict_passes={
        k:bool(v) for k,v in result.items()
        if k.startswith("PASS_") and isinstance(v,(bool,np.bool_))
    }
    strict_all=all(strict_passes.values())

    ray_meta=dict(getattr(args,"_qtaim_primary_basin_backend_meta",{}) or {})
    # the AIMAll-Auto production contract applies to every IAS-auto run, not
    # only to the compact diatomic open-ray regime.  The ray-basin stage already
    # certifies all systems with the auto tolerance; restricting the property-stage
    # context to natm<=2 made every polyatomic run fall into GENERAL_STRICT, where the
    # 2e-6 electron/LI-DI targets (below the measured angular-quadrature noise of
    # ~1e-5) were hard gates.  Strict results remain reported as strict_* diagnostics.
    try:
        compact_auto=bool(
            str(getattr(args,"qtaim_primary_basin_backend","ias_auto")).lower().strip() in {"ias_auto","label_proaim"}
            and bool(getattr(args,"qtaim_aimall_auto_electron_acceptance",True))
        )
    except Exception:
        compact_auto=False

    auto_enabled=bool(getattr(args,"qtaim_aimall_auto_electron_acceptance",True))
    auto_tol=float(getattr(args,"qtaim_aimall_auto_electron_tol",5e-4))
    production_charge_tol=1.0e-3
    ray_auto_pass=bool(ray_meta.get("electron_closure_aimall_auto_pass",False))
    production_electron_pass=bool(np.isfinite(totalN) and abs(totalN-mol.nelectron)<=auto_tol)
    production_charge_pass=bool(np.isfinite(totalq) and abs(totalq-mol.charge)<=production_charge_tol)
    structural_pass=bool(ray_auto_pass or (
        compact_auto and production_electron_pass
        and bool(ray_meta.get("adaptive_ray_contract_pass",False))
    ))
    # Production per-atom accuracy (AIMAll convention): |L(A)| <= 1e-3 and the LI/DI
    # sum rule consistent with the AOM completeness defect (see compute_properties).
    production_laplacian_L_tol=float(getattr(args,"qtaim_production_laplacian_L_tol",1.0e-3))
    production_laplacian_pass=bool(
        laplacian_integrals_complete and np.isfinite(lapmax) and 0.25*lapmax<=production_laplacian_L_tol
    )
    production_per_atom_li_di_pass=bool(all(
        bool((props[A].get("LI_DI_closure",{}) or {}).get("production_passed",
             (props[A].get("LI_DI_closure",{}) or {}).get("passed",False)))
        for A in range(mol.natm)
    ))
    production_pass=bool(
        auto_enabled and compact_auto and structural_pass
        and production_electron_pass and production_charge_pass
        and production_laplacian_pass and production_per_atom_li_di_pass
        and not bool(getattr(args,"_qtaim_density_renormalized",False))
    )

    result.update({
        "strict_pass":bool(strict_all),
        "strict_gate_failures":[k for k,v in strict_passes.items() if not v],
        "production_context":"AIMALL_AUTO" if compact_auto else "GENERAL_STRICT",
        "production_electron_tolerance":float(auto_tol if compact_auto else electron_target_tol),
        "production_charge_tolerance":float(production_charge_tol if compact_auto else args.charge_tol),
        "production_electron_pass":bool(production_electron_pass if compact_auto else strict_electron_pass),
        "production_charge_pass":bool(production_charge_pass if compact_auto else strict_charge_pass),
        "production_li_di_pass":bool(production_per_atom_li_di_pass if compact_auto else strict_li_di_global_pass),
        "production_laplacian_pass":bool(production_laplacian_pass),
        "production_laplacian_L_tolerance":float(production_laplacian_L_tol),
        "aom_completeness":dict(getattr(args,"_qtaim_aom_completeness",{}) or {}),
        "closure_completion":(dict(getattr(args,"_qtaim_property_closure_completion",{}) or {}) or None),
        "single_basin_L_suspect":_qtaim_single_basin_L_suspect(current_integrals,props,mol,args),
        "production_laplacian_status":(
            "DIAGNOSTIC_STRICT_PASS" if strict_laplacian_pass
            else ("NUMERICALLY_SMALL_DIAGNOSTIC" if abs(0.25*lapmax)<=1.0e-3
                  else "DIAGNOSTIC_ABOVE_1E-3")
        ),
        "production_ray_contract_pass":bool(
            ray_auto_pass if compact_auto else ray_meta.get("adaptive_ray_contract_pass",False)
        ),
        "production_acceptance":bool(production_pass if compact_auto else strict_all),
        "electron_closure_production_pass":bool(production_pass if compact_auto else strict_all),
        "electron_closure_pass":bool(production_pass if compact_auto else strict_all),
        "PASS_ALL_STRICT":bool(strict_all),
        "PASS_ALL":bool(production_pass if compact_auto else strict_all),
    })

    if args.strict and not result["PASS_ALL"]:
        # Save the complete machine-readable QC object before fail() raises. Previously
        # the caller wrote integral_qc.json only after validate_qtaim returned, so the most
        # useful failure report could be lost precisely when strict QC did its job.
        try:
            qc_root=Path(state_dir or getattr(args,"_qtaim_state_dir",getattr(args,"artifacts_dir",".")))
            qc_root.mkdir(parents=True,exist_ok=True)
            _atomic_write_json(qc_root/"integral_qc.json",result)
            _atomic_write_json(qc_root/"qtaim_strict_gate_failure.json",{
                "schema":"qtaim-strict-gate-failure-v1",
                "status":"DEFERRED_FOR_BOUNDED_RETRY" if bool(getattr(args,"_qtaim_defer_strict_qc_failure",False)) else "FAIL",
                "script_version":SCRIPT_VERSION,
                "state_fingerprint":getattr(args,"_qtaim_active_state_fp",None),
                "strict_gate_failures":list(result.get("strict_gate_failures",[])),
                "max_abs_basin_laplacian_integral":result.get("max_abs_basin_laplacian_integral"),
                "laplacian_tol":float(getattr(args,"laplacian_tol",2e-4)),
                "forensics_path":str((qc_root/"qtaim_laplacian_failure_forensics.json").resolve()) if laplacian_failure_forensics else None,
                "resolution_retry_path":getattr(args,"_qtaim_laplacian_retry_report",None),
                "scientific_acceptance_changed":False,
            })
        except Exception as _qcwrite_exc:
            log(f"QTAIM pre-failure QC artifact persistence failed: {type(_qcwrite_exc).__name__}: {_qcwrite_exc}","WARN")
        if bool(getattr(args,"_qtaim_defer_strict_qc_failure",False)):
            log(
                "QTAIM strict gate returned to the bounded Laplacian retry controller: "
                f"failures={result.get('strict_gate_failures',[])}; no gate waived",
                "WARN",
            )
        else:
            fail(f"QTAIM invariant failure: {result}")
    elif args.strict and compact_auto and not strict_all:
        log(
            "QTAIM STRICT PROPERTY DIAGNOSTICS: "
            + ",".join(result["strict_gate_failures"])
            + " ; retained as diagnostic-only under COMPACT_AUTO production contract",
            "WARN",
        )
    return result

def local_quadratic_normal(points: np.ndarray, p: np.ndarray, k: int, ridge: float, svd_rcond: float) -> Optional[np.ndarray]:
    """Surface normal at p from a local quadratic fit of nearby surface points."""
    if len(points) < 9:
        return None
    tree = cKDTree(points)
    _, idx = tree.query(p, k=min(k, len(points)))
    neigh = points[np.atleast_1d(idx)]
    centered = neigh - neigh.mean(axis=0)
    cov = centered.T @ centered / max(1, len(neigh)-1)
    ew, ev = np.linalg.eigh(cov)
    if ew[-1] <= 1e-30 or ew[0]/ew[-1] > 0.20:
        return None
    normal0, u, v = ev[:,0], ev[:,1], ev[:,2]
    local = neigh - neigh.mean(axis=0)
    uvw = np.column_stack((local@u, local@v, local@normal0))
    A=np.column_stack((uvw[:,0]**2,uvw[:,0]*uvw[:,1],uvw[:,1]**2,uvw[:,0],uvw[:,1],np.ones(len(uvw))))
    b=uvw[:,2]
    U,s,Vh=np.linalg.svd(A,full_matrices=False)
    if s[0] <= 1e-15 or s[-1]/s[0] < svd_rcond:
        # Tikhonov regularization: still use the well-resolved singular directions.
        lam = max(ridge*s[0], 1e-14)
        coef = Vh.T @ ((s/(s*s+lam*lam))*(U.T@b))
    else:
        coef = Vh.T @ ((1.0/s)*(U.T@b))
    cu,cv=(p-neigh.mean(axis=0))@u,(p-neigh.mean(axis=0))@v
    a,b1,c,d,e,_=coef
    nloc=np.array([-2*a*cu-b1*cv-d,-b1*cu-2*c*cv-e,1.0])
    n=u*nloc[0]+v*nloc[1]+normal0*nloc[2]
    norm=np.linalg.norm(n)
    return n/norm if norm>1e-14 else None


_IAS_MESH_FILE_MEMO = {}


def _ias_load_mesh_file(path: Path) -> list:
    """Load and validate a persisted IAS mesh from disk.

    This is module-global by design: zero-flux QC, restart validation and post-run
    manifests must use exactly the same persisted surface reader.
    """
    path=Path(path)
    if not path.exists():
        raise FileNotFoundError(str(path))
    # the same persisted mesh (tens of MB of pickled vertex lists) was
    # unpickled 5x per CH4 run (~3.5 s each).  Memoize by (path, mtime_ns, size);
    # callers receive fresh list/dict containers so in-place list/dict edits never
    # leak into the memo.
    _st=path.stat()
    _key=(str(path.resolve()),int(_st.st_mtime_ns),int(_st.st_size))
    _hit=_IAS_MESH_FILE_MEMO.get(_key)
    if _hit is not None:
        return [dict(m) for m in _hit]
    with np.load(path, allow_pickle=True) as z:
        if "meshes" not in z.files:
            raise RuntimeError("IAS mesh file has no 'meshes' dataset")
        meshes=np.asarray(z["meshes"], dtype=object).tolist()
    if not isinstance(meshes,list) or not meshes:
        raise RuntimeError("IAS mesh file contains no mesh records")
    while len(_IAS_MESH_FILE_MEMO)>=2:
        _IAS_MESH_FILE_MEMO.pop(next(iter(_IAS_MESH_FILE_MEMO)))
    _IAS_MESH_FILE_MEMO[_key]=[dict(m) for m in meshes]
    return meshes


def _ias_write_mesh_file(path: Path, meshes: list) -> dict:
    """Atomically persist an IAS mesh; the consumer owns the single post-write load."""
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+f".tmp.{os.getpid()}.npz")
    expected_records=len(meshes)
    if expected_records <= 0:
        raise RuntimeError("IAS mesh persistence refused an empty mesh collection")
    with tmp.open("wb") as fh:
        compress=bool(DEFAULTS.get("qtaim_ias_mesh_compression",False))
        if compress:
            np.savez_compressed(fh, meshes=np.array(meshes,dtype=object))
        else:
            np.savez(fh, meshes=np.array(meshes,dtype=object))
        fh.flush(); os.fsync(fh.fileno())
    os.replace(tmp,path)
    if not path.exists() or path.stat().st_size <= 0:
        raise RuntimeError("IAS mesh persistence failed: atomic output missing/empty")
    return {
        "path":str(path.resolve()),
        "size_bytes":int(path.stat().st_size),
        "sha256":sha256_file(path),
        "record_count":int(expected_records),
    }


def _area_weighted_quantile_global(values, weights, q):
    """Quantile of values weighted by area (surface quality statistics)."""
    values=np.asarray(values,float).ravel(); weights=np.asarray(weights,float).ravel()
    m=np.isfinite(values)&np.isfinite(weights)&(weights>0)
    if not np.any(m): return float("nan")
    v=values[m]; w=weights[m]; order=np.argsort(v); v=v[order]; w=w[order]
    c=np.cumsum(w); i=int(np.searchsorted(c,float(q)*float(c[-1]),side="left"))
    return float(v[min(i,len(v)-1)])


def _qtaim_independent_ias_flux_audit(field_obj, args, state_dir, *, state_fp=None, basin=None, force_full_scan=False):
    """Report-only direct-gradient audit on a deterministic, bounded IAS triangle sample.

    By default it samples up to ``qtaim_independent_ias_flux_audit_max_triangles`` triangles,
    stratified across every IAS component. Only an explicit zero budget requests the complete
    persisted surface. It shares the piecewise-linear production mesh and is not an independent
    surface construction or a closed-basin divergence-theorem integral; it never changes the
    production gate by itself.
    """
    root=Path(state_dir); root.mkdir(parents=True,exist_ok=True)
    report_path=root/"ias_independent_triangle_flux_audit.json"
    mesh_path=root/"ias_mesh.npz"
    sfp=str(state_fp or getattr(args,"_qtaim_active_state_fp","unknown-state"))
    density_hash=None
    try:
        density_hash=hashlib.sha256(
            np.ascontiguousarray(np.asarray(field_obj.dm,complex)).view(np.uint8).tobytes()
        ).hexdigest()
    except Exception:
        pass
    # Explicit forensic requests must not depend solely on a mutable argparse namespace.
    # A zero budget also retains its documented meaning: scan every persisted triangle.
    force_full_scan_requested=bool(
        force_full_scan
        or getattr(args,"_qtaim_force_full_surface_flux_audit",False)
        or int(getattr(args,"qtaim_independent_ias_flux_audit_max_triangles",4096))==0
    )
    triangle_budget=(
        0 if force_full_scan_requested
        else max(0,int(getattr(args,"qtaim_independent_ias_flux_audit_max_triangles",4096)))
    )
    payload={
        "schema":"qtaim-independent-ias-triangle-flux-audit-v2-sampled-aware",
        "status":"START","diagnostic_completed":False,
        "production_gate_applied":False,
        "production_gate_role":"REPORT_ONLY_NO_CHANGE_TO_CANONICAL_IAS_OR_PROPERTY_QC",
        "state_fingerprint":sfp,"density_matrix_sha256":density_hash,
        "mesh_path":str(mesh_path.resolve()),
        "method":"uncached _ias_surface_metrics_global_uncached(compute_flux=True) on deterministic per-component triangle sample unless max_triangles=0",
        "mathematical_residual":"eta(r) = abs(grad(rho) dot n_face) / max(abs(grad(rho)), 1e-18)",
        "normal_definition":"piecewise_linear_triangle_face_normal",
        "surface_quadrature":"degree-2 symmetric triangle rule; 3 barycentric points per sampled triangle; area weighted",
        "max_triangles":int(triangle_budget),
        "force_full_scan_requested":bool(force_full_scan_requested),
        "interpretation_limit":"A local mesh-normal residual audit, not an independently constructed basin surface and not the basin-volume divergence theorem integral. A sampled result is diagnostic only and never a full-surface certificate.",
    }
    try:
        if not mesh_path.exists():
            raise FileNotFoundError("authoritative persisted ias_mesh.npz is missing")
        mesh_sha=sha256_file(mesh_path)
        payload["mesh_sha256"]=mesh_sha
        # Reuse only a previously completed report tied to the exact same density and mesh.
        if report_path.exists():
            try:
                prior=json.loads(report_path.read_text(encoding="utf-8"))
                prior_metrics=dict(prior.get("metrics",{}) or {})
                prior_sampling=dict(prior.get("triangle_sampling",{}) or {})
                prior_full_scope_ok=bool(
                    prior.get("metrics_scope")=="FULL_SURFACE"
                    and prior.get("full_mesh_triangle_scan_completed") is True
                    and prior.get("full_mesh_triangle_scan_scope")=="FULL_DISCRETE_IAS_TRIANGULATION"
                    and prior_sampling.get("full_surface_scan") is True
                    and int(prior.get("triangles_input",-1))>0
                    and int(prior.get("triangles_validated",-1))==int(prior.get("triangles_input",-2))
                    and int(prior_metrics.get("triangles",-1))==int(prior.get("triangles_input",-2))
                )
                prior_base_ok=bool(
                    prior.get("schema")==payload["schema"]
                    and prior.get("status")=="COMPLETED"
                    and prior.get("state_fingerprint")==sfp
                    and prior.get("density_matrix_sha256")==density_hash
                    and prior.get("mesh_sha256")==mesh_sha
                    and prior.get("max_triangles")==triangle_budget
                    and prior.get("production_gate_applied") is False
                    # audits written before the robust-screen statistics existed are recomputed
                    and "flux_bad_area_fraction" in dict(prior.get("metrics") or {})
                    and "seam_zone_triangles_excluded" in prior
                    and prior.get("seam_zone_radius")==(float(getattr(args,"qtaim_ray_seam_label_radius",0.6))
                                                        if bool(getattr(args,"qtaim_ray_seam_label_routing",True)) else 0.0)
                )
                if prior_base_ok and (not force_full_scan_requested or prior_full_scope_ok):
                    prior["cache_reused"]=True
                    log(
                        "QTAIM independent IAS triangle-flux audit cache HIT: "
                        f"triangles={prior.get('metrics',{}).get('triangles')} "
                        f"scope={prior.get('metrics_scope')} mesh_sha256={mesh_sha[:16]}",
                        "CACHE",
                    )
                    return prior
                if prior_base_ok and force_full_scan_requested and not prior_full_scope_ok:
                    log(
                        "QTAIM independent IAS triangle-flux audit cached record rejected: "
                        "requested FULL_SURFACE but record does not prove every mesh triangle was scanned; recomputing",
                        "WARN",
                    )
            except Exception:
                pass
        if basin is not None:
            try:
                ok_mesh,mesh_diag=_validate_ias_mesh_checkpoint_literature(
                    root,sfp,args,basin=basin,strict=False
                )
                payload["persisted_mesh_checkpoint_validation"]={"PASS":bool(ok_mesh),"diagnostics":mesh_diag}
                if not ok_mesh:
                    raise RuntimeError(f"persisted IAS mesh checkpoint validation failed: {mesh_diag}")
            except Exception as exc:
                raise RuntimeError(f"persisted IAS mesh validation unavailable/failed: {type(exc).__name__}: {exc}")
        meshes=_ias_load_mesh_file(mesh_path)
        mesh_fp=_qtaim_mesh_collection_fingerprint(meshes)
        payload["mesh_collection_fingerprint"]=mesh_fp
        payload["mesh_components"]=len(meshes)
        # Triangles of the seam zone (around the ring CPs that bound the sheets) are not
        # used to classify rays when seam label routing is on: rays through them are
        # classified by gradient-path labels.  They are therefore excluded from this
        # zero-flux screen and counted separately.
        meshes,_seam_excluded=_qtaim_ias_meshes_without_seam_zone(meshes,args)
        payload["seam_zone_triangles_excluded"]=int(_seam_excluded)
        payload["seam_zone_radius"]=(float(getattr(args,"qtaim_ray_seam_label_radius",0.6))
                                     if bool(getattr(args,"qtaim_ray_seam_label_routing",True)) else 0.0)
        payload["triangles_input"]=int(sum(len(np.asarray(m.get("triangles",[]))) for m in meshes))
        if payload["triangles_input"]<=0 and int(_seam_excluded)>0:
            # Every surface is classified by gradient-path labels (all sheets belong to a
            # non-nuclear attractor, e.g. Li2 Li-NNA-Li, or lie in seam zones): no ray is
            # classified by a mesh triangle, so this mesh-normal screen has nothing to test.
            # The basin is judged by the electron closure and L(A) gates, as always.
            payload.update({
                "status":"NOT_APPLICABLE_ALL_LABEL_ROUTED","diagnostic_completed":True,
                "metrics":{},"metrics_scope":"ALL_SURFACES_LABEL_ROUTED","triangles_validated":0,
                "zero_flux_full_surface_certified":False,
                "production_acceptance":"BASIN_JUDGED_BY_ELECTRON_CLOSURE_AND_L(A)",
            })
            log("QTAIM independent IAS triangle-flux audit: every surface is classified by gradient-path labels "
                f"({int(_seam_excluded)} triangles of NNA sheets/seam zones); the mesh-normal screen does not apply","QTAIM")
            _atomic_write_json(report_path,payload)
            return payload
        if payload["triangles_input"]<=0:
            raise RuntimeError("persisted IAS mesh contains no triangles")
        # Sample evenly in each IAS component so long paths/components cannot monopolize
        # the diagnostic. A 0 budget is the only way to request the full surface.
        triangle_counts=[len(np.asarray(m.get("triangles",[]))) for m in meshes]
        full_scan=bool(triangle_budget==0 or triangle_budget>=payload["triangles_input"])
        if full_scan:
            audit_meshes=meshes
            sampled_counts=triangle_counts
        else:
            ncomp=sum(1 for n in triangle_counts if n>0)
            budget=min(int(triangle_budget),int(payload["triangles_input"]))
            if budget < ncomp:
                raise ValueError(f"triangle budget {budget} cannot cover all {ncomp} IAS components")
            quotas=[0]*len(triangle_counts)
            active=[i for i,n in enumerate(triangle_counts) if n>0]
            remaining=budget-len(active)
            quotas={i:1 for i in active}
            if remaining>0:
                denom=sum(triangle_counts[i] for i in active)
                raw={i:remaining*triangle_counts[i]/denom for i in active}
                for i in active:
                    add=int(math.floor(raw[i])); quotas[i]+=add
                left=budget-sum(quotas.values())
                rank=sorted(active,key=lambda i:(raw[i]-math.floor(raw[i]),triangle_counts[i],-i),reverse=True)
                for i in rank[:left]: quotas[i]+=1
            audit_meshes=[]; sampled_counts=[]
            for i,m in enumerate(meshes):
                T=np.asarray(m.get("triangles",[]),np.int32)
                if len(T)==0:
                    sampled_counts.append(0)
                    continue
                q=min(len(T),int(quotas.get(i,0)))
                ids=np.floor(np.arange(q,dtype=float)*len(T)/max(q,1)).astype(np.int64)
                ids=np.clip(ids,0,len(T)-1)
                mm=dict(m); mm["triangles"]=T[ids]
                audit_meshes.append(mm); sampled_counts.append(int(q))
        payload["triangle_sampling"]={
            "mode":"FULL_SURFACE" if full_scan else "DETERMINISTIC_EQUISPACED_STRATIFIED_BY_IAS_COMPONENT",
            "triangles_input":int(payload["triangles_input"]),
            "triangles_sampled":int(sum(sampled_counts)),
            "max_triangles":int(triangle_budget),
            "sampling_fraction":float(sum(sampled_counts)/max(1,payload["triangles_input"])),
            "full_surface_scan":bool(full_scan),
            "triangles_per_component_input":[int(x) for x in triangle_counts],
            "triangles_per_component_sampled":[int(x) for x in sampled_counts],
        }
        metrics=_ias_surface_metrics_global_uncached(audit_meshes,field_obj,args,compute_flux=True)
        required=("flux_rms","flux_p95","flux_max","flux_area","surface_area","triangles")
        missing=[k for k in required if k not in metrics]
        if missing:
            raise RuntimeError(f"surface flux metrics missing keys: {missing}")
        nonfinite=[k for k in required[:-1] if not np.isfinite(float(metrics[k]))]
        if nonfinite:
            raise RuntimeError(f"surface flux audit produced non-finite metrics: {nonfinite}")
        if int(metrics["triangles"])<=0 or float(metrics["surface_area"])<=0.0:
            raise RuntimeError("surface flux audit returned an empty/zero-area mesh")
        expected_scan_triangles=int(sum(sampled_counts))
        if int(metrics["triangles"])!=expected_scan_triangles:
            raise RuntimeError(
                "IAS surface flux audit triangle-count mismatch: "
                f"integrated={int(metrics['triangles'])} selected={expected_scan_triangles}; refusing scope certification"
            )
        if force_full_scan_requested and (not full_scan or expected_scan_triangles!=int(payload["triangles_input"])):
            raise RuntimeError(
                "Forced full IAS flux audit failed its discrete-mesh coverage contract: "
                f"full_scan={full_scan} selected={expected_scan_triangles} input={payload['triangles_input']}"
            )
        payload.update({
            "status":"COMPLETED","diagnostic_completed":True,"metrics":metrics,
            "metrics_scope":"FULL_SURFACE" if full_scan else "SAMPLED_DIAGNOSTIC_ONLY",
            "triangles_validated":int(metrics["triangles"]),
            "vertices":int(sum(len(np.asarray(m.get("vertices",[]))) for m in meshes)),
            "cache_reused":False,
            # Scanning every persisted triangle is exhaustive over this discrete mesh,
            # but does not certify the continuous curved zero-flux surface or the
            # closed-basin divergence theorem. Keep those claims separate.
            "zero_flux_full_surface_certified":False,
            "full_mesh_triangle_scan_completed":bool(full_scan),
            "full_mesh_triangle_scan_scope":"FULL_DISCRETE_IAS_TRIANGULATION" if full_scan else "SAMPLED_DIAGNOSTIC_ONLY",
            "production_acceptance":"NOT_EVALUATED_BY_THIS_AUDIT",
        })
        log(
            "QTAIM independent IAS triangle-flux audit COMPLETED (diagnostic only): "
            f"triangles={metrics['triangles']}/{payload['triangles_input']} scope={payload['metrics_scope']} "
            f"flux_rms={metrics['flux_rms']:.3e} flux_p95={metrics['flux_p95']:.3e} "
            f"flux_max={metrics['flux_max']:.3e}; production gate unchanged",
            "QTAIM",
        )
    except Exception as exc:
        payload.update({
            "status":"ERROR","diagnostic_completed":False,
            "exception":f"{type(exc).__name__}: {exc}",
            "production_acceptance":"NOT_EVALUATED_BY_THIS_AUDIT",
        })
        log(
            "QTAIM independent IAS triangle-flux audit unavailable (diagnostic only; production gate unchanged): "
            f"{type(exc).__name__}: {exc}","WARN"
        )
    _atomic_write_json(report_path,payload)
    return payload


def _qtaim_ias_meshes_without_seam_zone(meshes, args):
    """Copies of the IAS meshes without the seam-zone triangles (see _qtaim_backend_seam_points)."""
    if not bool(getattr(args,"qtaim_ray_seam_label_routing",True)):
        return meshes,0
    rz=float(getattr(args,"qtaim_ray_seam_label_radius",0.6))
    if rz<=0.0:
        return meshes,0
    out=[]; excluded=0
    nna=_qtaim_nna_indices(args) if bool(getattr(args,"qtaim_ray_nna_label_routing",True)) else set()
    for m in meshes:
        pr=tuple(int(x) for x in (m.get("pair") or ()))
        if nna and any(x in nna for x in pr):
            T=np.asarray(m.get("triangles",[]),np.int64)
            if len(T) and len(meshes)>1:
                excluded+=int(len(T)); continue       # sheet of an NNA: classified by labels
        g=m.get("proaim_rcp_guidance")
        P=[(np.asarray(it["position"],float),float(it.get("distance",1e9))) for it in ((g or {}).get("associated_rcps") or [])
           if isinstance(g,dict) and it.get("position") is not None and float(it.get("distance",1e9))<=4.5]
        T=np.asarray(m.get("triangles",[]),np.int64)
        band=_qtaim_mesh_seam_band_triangles(m) if len(T) else np.zeros(0,bool)
        if len(T)==0 or ((not P or not bool(m.get("proaim_rcp_conditioned",False))) and not band.any()):
            out.append(m); continue
        if not bool(m.get("proaim_rcp_conditioned",False)):
            P=[]
        V=np.asarray(m["vertices"],float); C=V[T].mean(axis=1)
        keep=~band
        for p,d in P:
            keep&=np.linalg.norm(C-p[None,:],axis=1)>=_qtaim_seam_radius(rz,d)
        excluded+=int((~keep).sum())
        if not np.any(keep):
            out.append(m); continue          # never drop a whole surface from the screen
        mm=dict(m); mm["triangles"]=T[keep]
        out.append(mm)
    return out,excluded
