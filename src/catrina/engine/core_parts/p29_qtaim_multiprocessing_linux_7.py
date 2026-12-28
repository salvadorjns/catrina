# CATRINA engine, part p29_qtaim_multiprocessing_linux_7: QTAIM multiprocessing (Linux/fork; read-only field inherited copy-on-write) | 7
# Executed by catrina/engine/core.py into the namespace of catrina.engine.core (original lines 36185-37910 of the single-file engine); not a module of its own. Edit it as part of core.
from __future__ import annotations

def _qtaim_forensic_problem_atom_rerun(field,mol,args,meshes,level,npol,naz,nin,nout,radius,state_dir,base_meta):
    """Diagnostic 100%-endpoint rerun for only atoms implicated by an angular jump.

    This is intentionally NOT an acceptance shortcut. It answers a binary
    scientific question: does the electron-number discontinuity originate from
    missed endpoint/basin-side classification, or does it persist when every ray
    of the problem atom is independently endpoint-audited?
    """
    recs=list(base_meta.get("atom_records",[]) or [])
    bad=[int(r.get("atom_index")) for r in recs if int(r.get("problem_rays",0))>0 or int(r.get("hard_failures",0))>0]
    if not bad or not bool(getattr(args,"qtaim_ray_forensic_problem_atom_rerun",True)):
        return None
    loc=args.as_namespace(include_runtime=True) if isinstance(args,QTAIMRuntimeNamespace) else _qtaim_clone_namespace(args)
    if bool(getattr(args, "qtaim_ray_forensic_full_endpoint_audit", False)):
        loc.qtaim_ray_open_multipath_endpoint_audit_fraction=1.0
        loc.qtaim_ray_single_crossing_audit_fraction=1.0
    else:
        frac=float(np.clip(getattr(args, "qtaim_ray_forensic_endpoint_audit_fraction", 0.05), 0.0, 1.0))
        loc.qtaim_ray_open_multipath_endpoint_audit_fraction=frac
        loc.qtaim_ray_single_crossing_audit_fraction=frac
    loc.qtaim_ray_endpoint_audit_authoritative=False
    loc._qtaim_forensic_problem_atoms=set(bad)
    loc._qtaim_ray_retrying=True
    loc._qtaim_skip_laplacian_audit=True
    loc.qtaim_ray_outer_max_radius=float(radius)
    loc.qtaim_ray_outer_hard_max_radius=max(float(getattr(args,"qtaim_ray_outer_hard_max_radius",DEFAULTS["qtaim_ray_outer_hard_max_radius"])),float(radius))
    t0=time.perf_counter()
    basin,meta=_qtaim_build_ray_basin_once(field,mol,loc,meshes,level=level,state_dir=state_dir)
    meta=dict(meta)
    meta["forensic_problem_atoms"]=bad
    meta["forensic_only"]=True
    meta["forensic_wall_seconds"]=float(time.perf_counter()-t0)
    log(f"QTAIM forensic problem-atom endpoint rerun: atoms={bad} N={float(meta.get('electron_number',np.nan)):.12f} hard={int(meta.get('hard_failures',0))} endpoint_unresolved={int(meta.get('endpoint_unresolved',0))} parity={int(meta.get('parity_failures',0))} wall={meta['forensic_wall_seconds']:.2f}s","QTAIM")
    if bool(getattr(args,"qtaim_motor_debug",True)):
        log(
            "QTAIM RAY DEBUG: "
            f"level={int(level)} stage={meta.get('stage_kind')} "
            f"rays={meta.get('total_rays',0)} points={meta.get('points',0)} "
            f"N={meta.get('electron_number',float('nan')):.12f} "
            f"dN={abs(float(meta.get('electron_number',np.nan))-float(meta.get('electron_number_target',np.nan))):.3e} "
            f"hard={meta.get('hard_failures',0)} mesh_miss={meta.get('mesh_misses',0)} "
            f"parity={meta.get('parity_failures',0)} "
            f"classes={meta.get('ray_class_counts',{})} "
            f"backend_cache={getattr(args,'_qtaim_ray_backend_cache_hits',0)}/"
            f"{getattr(args,'_qtaim_ray_backend_cache_misses',0)}",
            "QTAIM"
        )

    return basin,meta

def _qtaim_apply_resolution_state(meta, *, radial_converged, radial_production_certified,
                                  angular_converged, angular_production_certified,
                                  npol, naz, nin, nout, angular_mode):
    """Canonical resolution-state handoff across radial -> angular -> domain -> final.

    The four states are intentionally distinct:
      * formal convergence: successive numerical convergence;
      * structural production certificate: fixed-cost AIMAll-like readiness;
      * resolution_ready: either of the two accepted readiness routes;
      * acceptance_basis: explicit provenance of readiness.

    This helper performs no calculation and cannot alter scientific quadrature data.
    Its only purpose is to prevent a selected later-stage metadata dictionary from
    silently losing a valid earlier-stage resolution certificate.
    """
    rc=bool(radial_converged)
    rpc=bool(radial_production_certified)
    ac=bool(angular_converged)
    apc=bool(angular_production_certified)
    rr=bool(rc or rpc)
    ar=bool(ac or apc)
    meta["radial_converged"]=rc
    meta["radial_production_certified"]=rpc
    meta["radial_resolution_ready"]=rr
    meta["radial_acceptance_basis"]=(
        "FORMAL_SUCCESSIVE_CONVERGENCE" if rc
        else ("FIXED_PRODUCTION_STRUCTURAL_CERTIFICATE" if rpc else "NONE")
    )
    meta["angular_converged"]=ac
    meta["angular_production_certified"]=apc
    meta["angular_resolution_ready"]=ar
    meta["angular_acceptance_basis"]=(
        "FORMAL_SUCCESSIVE_CONVERGENCE" if ac
        else ("FIXED_PRODUCTION_STRUCTURAL_CERTIFICATE" if apc else "NONE")
    )
    meta["fixed_resolution"]={
        "npolar":int(npol), "nazimuth":int(naz),
        "inner_radial_order":int(nin), "outer_radial_order":int(nout)
    }
    meta["resolution_state"]={
        "radial":{
            "formal_converged":rc,
            "structural_certified":rpc,
            "resolution_ready":rr,
            "acceptance_basis":meta["radial_acceptance_basis"],
        },
        "angular":{
            "formal_converged":ac,
            "structural_certified":apc,
            "resolution_ready":ar,
            "acceptance_basis":meta["angular_acceptance_basis"],
        },
        "selected":{
            "npolar":int(npol),"nazimuth":int(naz),
            "inner_radial_order":int(nin),"outer_radial_order":int(nout),
            "angular_mode":str(angular_mode),
        },
    }
    return meta


def _qtaim_domain_shell_angular_candidates(current_points, args, *, rule="product_gl"):
    """Return strictly higher supported outer-angular rules for local Auto recovery."""
    mode=str(rule).lower().strip()
    cur=int(current_points)
    max_points=max(cur,int(getattr(args,"qtaim_ray_domain_shell_auto_max_angular_points",2700)))
    retries=max(0,int(getattr(args,"qtaim_ray_domain_shell_auto_max_retries",1)))
    if mode=="independent_equal_weight":
        max_points=max(cur,int(getattr(args,"qtaim_ray_domain_shell_auto_max_angular_points",4500)))
        retries=max(0,int(getattr(args,"qtaim_ray_domain_shell_auto_max_retries",1)))
        if cur < 4500 <= max_points and retries>0: return [(4500,1)]
        return []
    if mode in {"product_gl","gauss_legendre"}:
        if cur < 2700 <= max_points and retries>0: return [(30,90)]
        return []
    if mode!="lebedev": return []
    try: supported=sorted({int(x) for x in LEBEDEV_NGRID})
    except Exception: return []
    return [(x,x) for x in supported if cur<x<=max_points][:retries]


def _qtaim_endpoint_certificate_cache_paths(args,state_dir,state_fp,mesh_fp,atom,radius,dirs,tol):
    """Deterministic cache identity for exhaustive outer endpoint classification."""
    root=Path(state_dir or getattr(args,"_qtaim_state_dir",getattr(args,"artifacts_dir",".")))/"endpoint_certificates"
    root.mkdir(parents=True,exist_ok=True)
    d=np.asarray(dirs,float)
    payload={
        "schema":"qtaim-open-endpoint-certificate-cache-v1",
        "state_fp":str(state_fp),"mesh_fp":str(mesh_fp),"atom":int(atom),
        "radius":float(radius),
        "direction_sha256":hashlib.sha256(np.ascontiguousarray(d).tobytes()).hexdigest(),
        "direction_count":int(len(d)),
        "tol":float(tol),
        "refine_factor":float(getattr(args,"qtaim_ray_endpoint_certification_refine_factor",0.5)),
        "max_steps":int(getattr(args,"qtaim_ray_endpoint_certification_max_steps",1200)),
        "dual":bool(getattr(args,"qtaim_ray_endpoint_certification_dual_integrator",True)),
    }
    ident=hashlib.sha256(json.dumps(payload,sort_keys=True,separators=(",",":")).encode()).hexdigest()
    return root/f"A{int(atom)+1}_{ident[:20]}.npz",root/f"A{int(atom)+1}_{ident[:20]}.json",payload

def _qtaim_batch_outer_endpoint_certify(field,atom,dirs,radius,mol,args,state_fp,mesh_fp,state_dir=None):
    """Exhaustively classify all outer endpoints with a cheap vectorized certificate.

    The primary and secondary second-order paths must agree. Only disagreement or
    unresolved lanes invoke the scalar RK45 oracle. No density, basin geometry, or
    production classification is modified by this function.
    """
    dirs=np.asarray(dirs,float)
    O=np.asarray(mol.atom_coord(atom),float)
    endpoints=O[None,:]+float(radius)*dirs
    cp,mpath,identity=_qtaim_endpoint_certificate_cache_paths(
        args,state_dir,state_fp,mesh_fp,atom,radius,dirs,
        float(getattr(args,"qtaim_ray_intersection_tol",1e-8)))
    if bool(getattr(args,"qtaim_ray_endpoint_certification_cache",True)) and cp.exists() and mpath.exists():
        try:
            z=np.load(cp,allow_pickle=False)
            labels=np.asarray(z["labels"],np.int32); steps=np.asarray(z["steps"],np.int32)
            md=json.loads(mpath.read_text())
            if len(labels)==len(dirs) and len(steps)==len(dirs) and md.get("identity_payload")==identity and np.all(labels>=0):
                results=[(int(l),{"status":"CACHED_ENDPOINT_CERTIFIED","atom":int(l),
                                  "steps":int(steps[i]),"cache_hit":True})
                         for i,l in enumerate(labels)]
                md["cache_hit"]=True
                log(f"QTAIM endpoint certificate CACHE HIT A{atom+1}: rays={len(dirs)}","CACHE")
                return results,md
        except Exception:
            pass

    nuclei=np.asarray(mol.atom_coords(),float)
    a1=_qtaim_clone_namespace(args)
    a1.qtaim_trace_integrator="silvi_rk2"
    a1.qtaim_tail_screening=False
    a1.grid_max_steps=min(int(getattr(a1,"grid_max_steps",4000)),
                          int(getattr(args,"qtaim_ray_endpoint_certification_max_steps",1200)))
    t0=time.perf_counter()
    labs1,steps1,arcs1,m1=_trace_grid_block_rk2(field,endpoints,nuclei,a1)
    labs1=np.asarray(labs1,np.int32); steps1=np.asarray(steps1,np.int32)

    dual=bool(getattr(args,"qtaim_ray_endpoint_certification_dual_integrator",True))
    if dual:
        a2=_qtaim_clone_namespace(a1)
        a2.qtaim_trace_integrator="fixed_rk2"
        a2.grid_rk_step=max(1e-3,float(getattr(a1,"grid_rk_step",0.10))*
                            float(getattr(args,"qtaim_ray_endpoint_certification_refine_factor",0.5)))
        labs2,steps2,arcs2,m2=_trace_grid_block_rk2(field,endpoints,nuclei,a2)
        labs2=np.asarray(labs2,np.int32); steps2=np.asarray(steps2,np.int32)
        disagree=(labs1!=labs2)|(labs1<0)|(labs2<0)
        labels=np.where(~disagree,labs1,-1).astype(np.int32)
    else:
        labs2=np.full(len(dirs),-1,np.int32); steps2=np.zeros(len(dirs),np.int32)
        disagree=labs1<0; labels=labs1.copy(); m2={"integrator":"disabled"}

    fallback_idx=np.flatnonzero((labels<0)|disagree)
    fallback=0
    for ii in fallback_idx:
        lab,tr=_qtaim_ray_trace_label(field,endpoints[int(ii)],mol,args)
        if int(lab)>=0:
            labels[int(ii)]=int(lab); fallback+=1

    unresolved=np.flatnonzero(labels<0)
    outside=np.flatnonzero(labels!=int(atom))
    status_counts={}
    for lab in labels:
        key=str(int(lab)); status_counts[key]=status_counts.get(key,0)+1
    md={
        "schema":"qtaim-open-endpoint-certificate-v1","identity_payload":identity,
        "atom":int(atom),"radius":float(radius),"rays":int(len(dirs)),
        "primary_integrator":"silvi_rk2",
        "secondary_integrator":"fixed_rk2" if dual else "disabled",
        "dual_disagreements":int(np.count_nonzero(disagree)),
        "scalar_fallback_count":int(fallback),
        "unresolved":int(len(unresolved)),
        "unresolved_indices":[int(x) for x in unresolved.tolist()],
        "outside_target_count":int(len(outside)),
        "outside_target_fraction":float(len(outside)/max(len(dirs),1)),
        "label_counts":status_counts,
        "primary_meta":dict(m1 or {}),"secondary_meta":dict(m2 or {}),
        "wall_seconds":float(time.perf_counter()-t0),"cache_hit":False,
        "PASS":bool(len(unresolved)==0),
    }
    if bool(getattr(args,"qtaim_ray_endpoint_certification_cache",True)):
        try:
            np.savez_compressed(cp,labels=np.asarray(labels,np.int32),steps=np.asarray(steps1,np.int32))
            mpath.write_text(json.dumps(md,indent=2,sort_keys=True))
        except Exception as exc:
            log(f"Endpoint certificate cache write failed A{atom+1}: {type(exc).__name__}: {exc}","WARN")
    log(
        f"QTAIM EXHAUSTIVE OPEN-ENDPOINT CERTIFICATE A{atom+1}: rays={len(dirs)} "
        f"dual_disagree={md['dual_disagreements']} scalar_fallback={fallback} "
        f"unresolved={md['unresolved']} outside_target={md['outside_target_count']} "
        f"wall={md['wall_seconds']:.3f}s PASS={md['PASS']}",
        "QTAIM" if md["PASS"] else "ERROR")
    if unresolved.size:
        raise RuntimeError(f"Exhaustive endpoint certification unresolved A{atom+1}: count={len(unresolved)}")
    return [
        (int(l),{"status":"EXHAUSTIVE_ENDPOINT_CERTIFIED","atom":int(l),
                 "steps":int(steps1[i]),"dual_agree":bool(not disagree[i]),
                 "fallback":bool(disagree[i]),"radius":float(radius)})
        for i,l in enumerate(labels)
    ],md

def _qtaim_global_density_witness_interpretation(global_witness, target_electrons, *, atol=5e-4):
    """Interpret a partition-free density witness without misattributing basin errors."""
    try:
        ng=float(global_witness.get("global_electrons",np.nan))
        nt=float(target_electrons)
    except Exception:
        return {"status":"UNAVAILABLE","reason":"NONNUMERIC_WITNESS_OR_TARGET"}
    if not np.isfinite(ng) or not np.isfinite(nt):
        return {"status":"UNAVAILABLE","reason":"NONFINITE_WITNESS_OR_TARGET"}
    delta=ng-nt
    if abs(delta)<=float(atol):
        cls="GLOBAL_DENSITY_CLOSE"
        reason="Partition-free density mass agrees with the electron target; a QTAIM closure error therefore points to basin partition/domain integration rather than missing total density."
    elif delta<0.0:
        cls="GLOBAL_DENSITY_DEFICIT"
        reason="Partition-free density mass is below target; investigate density reconstruction and tail/domain/global quadrature before blaming basin partitioning."
    else:
        cls="GLOBAL_DENSITY_EXCESS"
        reason="Partition-free density mass exceeds target; this cannot be an overpartition signature because the witness has no basin assignment. Investigate density reconstruction/normalization and global quadrature."
    return {"status":"COMPLETED","classification":cls,"global_electrons":ng,"target_electrons":nt,"delta_electrons":delta,"reason":reason,"authoritative":False}


def _qtaim_independent_grid_mass_witness(field,mol,args,state_dir=None):
    """Independent basin witness; deliberately off in healthy production and used only for explicit/triggered recovery."""
    if not bool(getattr(args,"qtaim_independent_grid_mass_witness",False)):
        return {"schema":"qtaim-independent-grid-witness-v1","status":"DISABLED",
                "PASS":True,"mass_pass":True,"lagrangian_pass":True,"scientific_full_pass":True}
    root=Path(state_dir or getattr(args,"_qtaim_state_dir",getattr(args,"artifacts_dir",".")))/"independent_grid_witness"
    root.mkdir(parents=True,exist_ok=True)
    lo=max(1,int(getattr(args,"qtaim_independent_grid_mass_witness_level",5)))
    hi=max(lo,int(getattr(args,"qtaim_independent_grid_mass_witness_max_level",6)))
    tol=float(getattr(args,"qtaim_independent_grid_mass_witness_tol",5e-4))
    hist=[]; best=None; best_payload=None
    for level in range(lo,hi+1):
        a=_qtaim_clone_namespace(args); a._qtaim_state_dir=root/f"L{level}"
        a.qtaim_tail_screening=False
        t0=time.perf_counter()
        coords,weights,gmeta=_build_published_qtaim_grid(mol,a,level=level)
        labels,steps,arcs,recovery=_classify_published_grid(field,mol,a,coords,weights)
        rho=_qtaim_scalar_values_chunked(field,coords,a,context=f"independent_grid_witness_L{level}")
        labels=np.asarray(labels,np.int32); weights=np.asarray(weights,float); rho=np.asarray(rho,float)
        resolved=labels>=0
        if not np.all(np.isfinite(rho)):
            raise RuntimeError(f"Independent grid L{level}: nonfinite density")
        total=float(np.dot(weights[resolved],rho[resolved]))
        by_atom={str(A):float(np.dot(weights[labels==A],rho[labels==A]))
                  for A in range(mol.natm)}
        unresolved=int(np.count_nonzero(~resolved))
        err=abs(total-float(mol.nelectron)) if np.isfinite(total) else np.inf
        rec={"level":int(level),"points":int(len(coords)),"resolved":int(np.count_nonzero(resolved)),
             "unresolved":unresolved,"electron_number":total,"target":float(mol.nelectron),
             "target_error":float(err),"electron_number_by_atom":by_atom,
             "grid_meta":gmeta,"wall_seconds":float(time.perf_counter()-t0)}
        hist.append(rec); best=rec
        best_payload=(coords.copy(),weights.copy(),labels.copy(),rho.copy(),gmeta)
        log(f"QTAIM INDEPENDENT GRID WITNESS L{level}: points={len(coords)} unresolved={unresolved} "
            f"N={total:.12f} error={err:.3e} by_atom={by_atom} wall={rec['wall_seconds']:.3f}s",
            "QTAIM" if unresolved==0 else "WARN")
        if unresolved==0 and err<=tol:
            break
    lag=None
    if (bool(getattr(args,"qtaim_independent_grid_lagrangian_witness",True))
            and best is not None and best_payload is not None
            and best["unresolved"]==0
            and best["target_error"]<=tol):
        coords,weights,labels,rho,gmeta=best_payload
        _,lap=_qtaim_eval_laplacian(field,coords,context=f"independent_grid_laplacian_L{int(best['level'])}")
        labels=np.asarray(labels,np.int32); weights=np.asarray(weights,float); lap=np.asarray(lap,float)
        Lby={str(A):float(-0.25*np.dot(weights[labels==A],lap[labels==A])) for A in range(mol.natm)}
        maxL=max((abs(v) for v in Lby.values()),default=np.inf)
        Ltol=float(getattr(args,"qtaim_independent_grid_lagrangian_tol",5e-4))
        lag={"level":int(best["level"]),"L_by_atom":Lby,"max_abs_L":float(maxL),"tol":Ltol,
             "PASS":bool(np.isfinite(maxL) and maxL<=Ltol)}
        log(f"QTAIM INDEPENDENT GRID L(A): level={best['level']} max_abs_L={maxL:.6e} by_atom={Lby} PASS={lag['PASS']}",
            "QTAIM" if lag["PASS"] else "WARN")
    mass_pass=bool(best is not None and best["unresolved"]==0 and best["target_error"]<=tol)
    lag_pass=True if lag is None else bool(lag["PASS"])
    result={"schema":"qtaim-independent-grid-witness-v1","status":"PASS" if mass_pass else "FAIL",
            "PASS":mass_pass,"mass_pass":mass_pass,"lagrangian_pass":lag_pass,
            "scientific_full_pass":bool(mass_pass and lag_pass),"tolerance":tol,
            "history":hist,"selected":best,"lagrangian":lag,"production_unchanged":True}
    try: _atomic_write_json(root/"independent_grid_witness.json",result)
    except Exception: pass
    return result


def _qtaim_domain_shell_closure_decision_tree(
    field,mol,args,meshes,basin,old_radius,new_radius,*,
    production_resolution,state_dir=None,ias_continuation_level=None,
    previous_shell_electrons=None,previous_N=None
):
    """Fail-closed shell diagnosis without blind convergence retries."""
    target=float(getattr(mol,"nelectron",np.nan))
    tol=float(getattr(args,"qtaim_convergence_electron_target_tol",2e-6))
    latest_basin=basin; latest_res=production_resolution
    meta={"schema":"qtaim-shell-closure-decision-tree-v3","status":"START","history":[]}

    # ------------------------------------------------------------------
    # AIMAll-style diagnostic routing BEFORE global angular recovery.
    # L(A) is the QTAIM basin zero-flux volume identity
    #
    #     L(A) = -1/4 * integral_Omega_A laplacian(rho) dV
    #
    # and AIMAll uses |L(A)| to determine whether the current basin
    # integration parameters are sufficient.  Here it is a diagnostic
    # router only: it never changes the density or the authoritative IAS.
    # ------------------------------------------------------------------
    lap_route={
        "status":"NOT_RUN",
        "threshold":float(getattr(
            args,"qtaim_auto_laplacian_routing_tol",5.0e-4
        )),
        "L_by_atom":{},
        "max_abs_L":None,
        "problem_atoms":[],
        "angular_recovery_allowed":True,
        "force_independent_grid":False,
        "reason":"NOT_EVALUATED",
    }
    try:
        lap_args=_qtaim_clone_namespace(args)
        lap_args.qtaim_ray_laplacian_audit=True
        lap_args.qtaim_production_fast_qtaim_only=False
        lap_args.qtaim_ray_laplacian_audit_max_points=min(
            int(getattr(args,"qtaim_ray_laplacian_audit_max_points",8192)),8192
        )
        lap_audit=_qtaim_basin_laplacian_audit(field,basin,mol,lap_args)
        lap_by={
            str(k):float(v)
            for k,v in (lap_audit.get("L_by_atom",{}) or {}).items()
            if np.isfinite(float(v))
        }
        lap_max=max((abs(v) for v in lap_by.values()),default=float("inf"))
        lap_tol=float(lap_route["threshold"])
        problem=[int(k) for k,v in lap_by.items() if abs(v)>lap_tol]
        _lap_status=str(lap_audit.get("status","UNKNOWN"))
        _lap_sampled=bool(lap_audit.get("sampled",False)) or _lap_status=="SAMPLED_ESTIMATE"
        # A production sample of L(A) is not the same fully integrated quantity used
        # by AIMAll Auto for angular selection. It is retained as evidence, but it must
        # not trigger an expensive global production retry by itself.
        if _lap_sampled:
            # The sampled L(A) value is not authoritative enough to choose a new
            # production quadrature by itself. However, this function is entered only
            # after an actual shell electron-mass closure failure, which IS an
            # authoritative production signal. Therefore local, same-IAS angular
            # recovery remains allowed; only global witnesses remain suppressed.
            _angular_allowed=True
            _force_grid=False
            _reason="SAMPLED_L_A_DIAGNOSTIC_LOCAL_RECOVERY_ALLOWED"
        else:
            _angular_allowed=True
            _force_grid=False
            _reason=("L_A_EXCEEDS_THRESHOLD" if problem else
                     ("L_A_BELOW_THRESHOLD_LOCAL_RECOVERY_CHECK" if lap_by else "L_A_UNAVAILABLE_LOCAL_RECOVERY_CHECK"))
        lap_route.update({
            "status":_lap_status,
            "L_by_atom":lap_by,
            "max_abs_L":float(lap_max) if np.isfinite(lap_max) else None,
            "problem_atoms":problem,
            "sampled_estimate_non_authoritative":_lap_sampled,
            "angular_recovery_allowed":_angular_allowed,
            "force_independent_grid":_force_grid,
            "reason":_reason,
            "audit":dict(lap_audit),
        })
        log(
            "QTAIM AUTO L(A) ROUTING: "
            f"status={lap_route['status']} "
            f"L_by_atom={lap_route['L_by_atom']} "
            f"max_abs_L={lap_route['max_abs_L']} "
            f"threshold={lap_tol:.3e} "
            f"problem_atoms={lap_route['problem_atoms']} "
            f"angular_recovery_allowed={lap_route['angular_recovery_allowed']} "
            f"force_independent_grid={lap_route['force_independent_grid']} "
            f"reason={lap_route['reason']} sampled_non_authoritative={lap_route.get('sampled_estimate_non_authoritative',False)}",
            "QTAIM" if bool(lap_route["angular_recovery_allowed"]) else "QTAIM",
        )
    except Exception as exc:
        lap_route.update({
            "status":"ERROR",
            "reason":"L_A_AUDIT_EXCEPTION",
            "exception":f"{type(exc).__name__}: {exc}",
            "angular_recovery_allowed":True,
            "force_independent_grid":False,
        })
        log(
            f"QTAIM AUTO L(A) ROUTING unavailable; preserving angular-recovery path: "
            f"{type(exc).__name__}: {exc}",
            "WARN",
        )
    meta["laplacian_routing"]=dict(lap_route)

    # AIMAll Auto starts with the current outer angular rule and locally increases it
    # when the atom/shell integration does not close.  The certified IAS and radial map
    # are retained; only outer angular quadrature is changed on this recovery axis.
    if (
        bool(getattr(args,"qtaim_ray_domain_shell_auto_angular_recovery",True))
        and bool(lap_route.get("angular_recovery_allowed",True))
    ):
        b,r,m=_qtaim_domain_shell_auto_angular_recovery(
            field,mol,args,meshes,basin,old_radius,new_radius,
            production_resolution=production_resolution,state_dir=state_dir,
            ias_continuation_level=ias_continuation_level,
            previous_shell_electrons=previous_shell_electrons,previous_N=previous_N)
        meta["legacy_angular_recovery"]=m
        if b is not None and np.isfinite(float(m.get("target_error",np.inf))) and float(m["target_error"])<=tol:
            return b,r,{**meta,"status":"ACCEPTED_ANGULAR_RECOVERY","decision":"ANGULAR_CLOSED"}
    elif not bool(lap_route.get("angular_recovery_allowed",True)):
        _sampled = bool(lap_route.get("sampled_estimate_non_authoritative",False))
        _reason = str(lap_route.get("reason","L_A_ROUTING"))
        meta["legacy_angular_recovery"]={
            "status":"SKIPPED_BY_L_A",
            "reason":_reason,
            "sampled_non_authoritative":_sampled,
            "max_abs_L":lap_route.get("max_abs_L"),
            "problem_atoms":list(lap_route.get("problem_atoms",[])),
        }
        if _sampled:
            log(
                "QTAIM AUTO ANGULAR RECOVERY SKIPPED: sampled L(A) is diagnostic-only; "
                f"max_abs_L={float(lap_route.get('max_abs_L',float('nan'))):.3e} "
                f"problem_atoms={lap_route.get('problem_atoms',[])}; routing shell diagnosis to authoritative ray/global-density diagnostics",
                "QTAIM",
            )
        else:
            log(
                "QTAIM AUTO ANGULAR RECOVERY SKIPPED by L(A) routing: "
                f"max_abs_L={float(lap_route.get('max_abs_L',float('nan'))):.3e} "
                f"problem_atoms={lap_route.get('problem_atoms',[])} reason={_reason}; "
                "routing shell diagnosis to authoritative ray/global-density diagnostics",
                "QTAIM",
            )

    # Exhaustive endpoint tracing is forensic only.  It is deliberately excluded from
    # normal Fast-Proaim shell closure because IAS/Proaim geometry and the production ray
    # classifier are already authoritative.  Run it only when the user explicitly asks for
    # the shell endpoint witness.
    if bool(getattr(args, "qtaim_ray_shell_endpoint_forensic_audit", False)):
        try:
            dirs,_=_qtaim_ray_angular_quadrature(
                int(production_resolution.get("npolar",302)),
                int(production_resolution.get("nazimuth",302)),
                rule=str(production_resolution.get("angular_rule","lebedev")))
            state_fp=str(getattr(args,"_qtaim_active_state_fp","unknown-state"))
            mesh_fp=str(_qtaim_mesh_collection_fingerprint(meshes))
            epmap={}
            for A in range(int(mol.natm)):
                cert,cmd=_qtaim_batch_outer_endpoint_certify(
                    field,A,dirs,float(new_radius),mol,args,state_fp,mesh_fp,state_dir=state_dir)
                epmap[int(A)]={"results":cert,"metadata":cmd}
            meta["endpoint_forensic"]=epmap
            log("QTAIM shell endpoint forensic audit completed","QTAIM")
        except Exception as exc:
            meta["endpoint_forensic"]={
                "status":"FAIL",
                "exception":f"{type(exc).__name__}: {exc}",
            }
            log(
                f"QTAIM shell endpoint forensic audit failed: {type(exc).__name__}: {exc}",
                "WARN",
            )
    else:
        meta["endpoint_forensic"]={
            "status":"SKIPPED_BY_PRODUCTION_POLICY",
            "authoritative":False,
            "reason":"FAST_PROAIM_RAY_AUTHORITY; explicit forensic flag required",
        }
        log(
            "QTAIM shell endpoint forensic audit SKIPPED: normal Fast-Proaim production path; "
            "use --qtaim-ray-shell-endpoint-forensic-audit for the expensive O(N_rays) witness",
            "QTAIM",
        )

    # Triangle-face flux is diagnostic unless explicitly promoted to the production
    # contract. Skipping it in the default Auto path avoids a second full O(N_triangle)
    # field-gradient sweep after IAS construction has already evaluated its metrics.
    flux={"PASS":True,"status":"NOT_RUN","production_gate":False}
    if bool(getattr(args,"qtaim_diagnostic_triangle_flux_after_shell",False)) or bool(getattr(args,"qtaim_production_require_triangle_flux_qc",False)):
        try:
            fa=_qtaim_clone_namespace(args); fa.qtaim_require_final_ias_for_flux=True
            t0=time.perf_counter()
            flux=zero_flux_validation(field,latest_basin,fa,state_dir=state_dir)
            flux["decision_tree_wall_s"]=float(time.perf_counter()-t0)
            flux["production_gate"]=bool(getattr(args,"qtaim_production_require_triangle_flux_qc",False))
            meta["ias_surface_flux"]=flux
            log(f"QTAIM IAS TRIANGLE-FLUX DIAGNOSTIC: PASS={flux.get('PASS')} rms={flux.get('rms')} "
                f"p95={flux.get('p95')} max={flux.get('max')} wall={flux['decision_tree_wall_s']:.3f}s "
                f"production_gate={flux['production_gate']}",
                "QTAIM" if flux.get("PASS") else "WARN")
        except Exception as exc:
            flux={"PASS":False,"status":"ERROR","production_gate":bool(getattr(args,"qtaim_production_require_triangle_flux_qc",False)),
                  "exception":f"{type(exc).__name__}: {exc}"}
            meta["ias_surface_flux"]=flux
            if flux["production_gate"]:
                log(f"QTAIM IAS triangle-flux production gate failed: {type(exc).__name__}: {exc}","ERROR")
    else:
        meta["ias_surface_flux"]=dict(flux)
        log("QTAIM IAS triangle-flux diagnostic skipped by production policy","QTAIM")

    # Geometry is decided from the authoritative IAS-Mesh construction certificate,
    # not from polygonal triangle-flux residuals. Compute this BEFORE launching the
    # independent grid witness so an already-certified IAS cannot trigger a second
    # global 3-D trajectory solve merely because the ray shell failed to close.
    geometry_pass=False
    geometry_meta={}
    try:
        conv=json.loads((Path(state_dir)/"ias_mesh_convergence.json").read_text(encoding="utf-8"))
        fm=dict(conv.get("final_metrics",{}) or {})
        bs=dict(conv.get("basin_side_qc",{}) or {})
        gates=dict(fm.get("ias_surface_gate_breakdown",{}) or {})
        geometry_pass=bool(
            (fm.get("surface_qc_pass",False) or fm.get("fast_proaim_geometry_ready",False))
            and (
                bs.get("PASS",False)
                or str(bs.get("status","")).upper()=="DEFERRED_TO_PRODUCTION_RAY_STAGE"
            )
        )
        geometry_meta={
            "surface_qc_pass":bool(fm.get("surface_qc_pass",False)),
            "fast_proaim_geometry_ready":bool(fm.get("fast_proaim_geometry_ready",False)),
            "surface_identity_pass":bool(fm.get("surface_identity_pass",False)),
            "basin_side_pass":bool(bs.get("PASS",False)),
            "max_edge":fm.get("max_edge"),
            "edge_p95":fm.get("edge_p95"),
            "angular_separation_ratio":gates.get("angular_separation_ratio",fm.get("angular_separation_ratio")),
            "flux_rms":fm.get("flux_rms"),
            "flux_p95":fm.get("flux_p95"),
            "flux_area":fm.get("flux_area"),
        }
    except Exception as exc:
        geometry_pass=False
        geometry_meta={"status":"ERROR","exception":f"{type(exc).__name__}: {exc}"}
    meta["ias_geometry_certificate"]=geometry_meta
    meta["ias_geometry_pass"]=bool(geometry_pass)
    log(
        f"QTAIM SHELL CLOSURE GEOMETRY GATE: geometry_pass={bool(geometry_pass)} "
        f"fast_proaim={bool(geometry_meta.get('fast_proaim_geometry_ready',False))} "
        f"surface_qc={bool(geometry_meta.get('surface_qc_pass',False))} "
        f"basin_side={bool(geometry_meta.get('basin_side_pass',False))}",
        "QTAIM" if geometry_pass else "WARN"
    )

    # Problem-driven global density witness: ordinary production does not build an
    # independent full-sphere witness. It is reserved for a real IAS-geometry failure
    # or an explicit audit request. This keeps the expensive diagnostic out of the
    # healthy fast path without changing any authoritative QTAIM result.
    run_global_witness = bool(
        (not geometry_pass)
        or bool(getattr(args,"qtaim_global_density_volume_witness",False))
    )
    if run_global_witness:
        try:
            t0_global=time.perf_counter()
            global_w=_qtaim_global_density_volume_witness(
                field,mol,args,state_dir=state_dir,
                radius=float(getattr(args,"qtaim_global_witness_radius",13.0)),
                npolar=int(getattr(args,"qtaim_global_witness_npolar",30)),
                nazimuth=int(getattr(args,"qtaim_global_witness_nazimuth",60)),
                radial_order=int(getattr(args,"qtaim_global_witness_radial_order",64))
            )
            # The failed shell electron increment is passed explicitly by the caller as
            # previous_shell_electrons. There is no local ``shell_electrons`` variable in
            # this decision-tree scope; referencing it would abort startup/runtime before
            # the actual LiH diagnosis.
            # The global witness and the failed QTAIM shell generally cover different radial
            # domains (for example 13 bohr versus the current incremental shell). Do not subtract
            # unlike integrals. The QTAIM shell remains in its own electron ledger.
            global_w["shell_qtaim_sum"]=None
            global_w["qtaim_minus_global"]=None
            global_w["qtaim_global_domain_comparison_valid"]=False
            global_w["qtaim_global_domain_comparison_reason"]=(
                "QTAIM shell and partition-free global witness use different radial domains; "
                "compare each against the electron target and use a partition witness for basin diagnosis."
            )
            global_w["decision_tree_wall_s"]=float(time.perf_counter()-t0_global)
            meta["global_density_volume_witness"]=global_w
            log(
                "QTAIM GLOBAL DENSITY VOLUME WITNESS: "
                f"N_global={global_w.get('global_electrons')} "
                f"N_target={global_w.get('target_electrons')} "
                f"finite_sphere_deficit={global_w.get('finite_sphere_deficit')} "
                f"N_QTAIM_DOMAIN_COMPARABLE={global_w.get('qtaim_global_domain_comparison_valid',False)} "
                f"global_class={((global_w.get('interpretation') or {}).get('classification'))} "
                f"points={global_w.get('points')} wall={global_w.get('decision_tree_wall_s',0.0):.3f}s",
                "QTAIM",
            )
        except Exception as exc:
            global_w={"schema":"qtaim-global-density-volume-witness-v1","status":"ERROR","PASS":False,
                      "exception":f"{type(exc).__name__}: {exc}"}
            meta["global_density_volume_witness"]=global_w
            log(f"QTAIM global density volume witness failed: {type(exc).__name__}: {exc}","WARN")
    else:
        global_w={
            "schema":"qtaim-global-density-volume-witness-v1",
            "status":"SKIPPED_BY_PRODUCTION_POLICY",
            "PASS":True,
            "authoritative":False,
            "reason":"HEALTHY_FAST_PATH;_RUN_ONLY_ON_GEOMETRY_FAILURE_OR_EXPLICIT_AUDIT"
        }
        meta["global_density_volume_witness"]=global_w
        log("QTAIM GLOBAL DENSITY VOLUME WITNESS: SKIPPED (healthy fast path; problem-driven policy)","QTAIM")

    partition_w={"schema":"qtaim-diatomic-ias-partition-volume-witness-v1","status":"SKIPPED","PASS":True,"authoritative":False,"reason":"NOT_APPLICABLE"}
    if geometry_pass and int(getattr(mol,"natm",0))==2 and bool(getattr(args,"qtaim_diatomic_ias_partition_witness",False)):
        t0_part=time.perf_counter(); partition_w=_qtaim_diatomic_ias_partition_volume_witness(field,mol,args,meshes,state_dir=state_dir); partition_w["decision_tree_wall_s"]=float(time.perf_counter()-t0_part)
        log("QTAIM DIATOMIC IAS PARTITION WITNESS: status=%s points=%s radius=%s overlap_e=%s gap_e=%s interpretation=%s wall=%.3fs" % (partition_w.get("status"),partition_w.get("points"),partition_w.get("radius_used"),partition_w.get("overlap_electrons"),partition_w.get("gap_electrons"),partition_w.get("interpretation"),partition_w.get("decision_tree_wall_s",0.0)), "QTAIM" if partition_w.get("PASS") else "WARN")
    else:
        partition_w["reason"]="IAS_GEOMETRY_NOT_CERTIFIED" if not geometry_pass else "NATOMIC_COUNT_NOT_TWO"
    meta["diatomic_ias_partition_witness"]=partition_w

    # Independent basin partition/mass witness remains failure-only, but a closed
    # partition-free global density is an explicit trigger: if rho itself contains the
    # correct electron mass while QTAIM does not close, diagnose the partition independently.
    global_class=str((global_w.get("interpretation",{}) or {}).get("classification",""))
    global_mass_closes=(global_class=="GLOBAL_DENSITY_CLOSE")
    run_independent_grid = bool(
        getattr(args,"qtaim_independent_grid_mass_witness",False)
        and (
            (not geometry_pass)
            or global_mass_closes
            or bool(getattr(args,"qtaim_independent_grid_mass_witness_force_after_ray_failure",False))
        )
    )
    if run_independent_grid:
        try:
            t0=time.perf_counter()
            grid_w=_qtaim_independent_grid_mass_witness(field,mol,args,state_dir=state_dir)
            grid_w["decision_tree_wall_s"]=float(time.perf_counter()-t0)
            meta["independent_grid_witness"]=grid_w
            log(f"QTAIM INDEPENDENT GRID: mass_pass={grid_w.get('mass_pass')} "
                f"L_pass={grid_w.get('lagrangian_pass')} full={grid_w.get('scientific_full_pass')} "
                f"wall={grid_w['decision_tree_wall_s']:.3f}s",
                "QTAIM" if grid_w.get("scientific_full_pass") else "WARN")
        except Exception as exc:
            grid_w={"PASS":False,"mass_pass":False,"lagrangian_pass":False,
                    "scientific_full_pass":False,"status":"ERROR",
                    "exception":f"{type(exc).__name__}: {exc}"}
            meta["independent_grid_witness"]=grid_w
            log(f"QTAIM INDEPENDENT GRID: status=ERROR exception={type(exc).__name__}: {exc}","WARN")
    else:
        grid_w={
            "schema":"qtaim-independent-grid-witness-v1",
            "status":"SKIPPED_BY_PRODUCTION_POLICY",
            "PASS":True,
            "mass_pass":False,
            "lagrangian_pass":False,
            "scientific_full_pass":False,
            "reason":"GLOBAL_DENSITY_NOT_CLOSED_AND_IAS_GEOMETRY_CERTIFIED;_INDEPENDENT_GRID_AUDIT_DEFERRED",
            "laplacian_routing":dict(lap_route),
            "forced_after_ray_failure":False,
        }
        meta["independent_grid_witness"]=grid_w
        log(
            "QTAIM INDEPENDENT GRID: SKIPPED "
            "(authoritative IAS geometry/side certificate already PASS; grid retained as explicit forensic audit)",
            "QTAIM"
        )

    mass_pass=bool(grid_w.get("mass_pass",False))
    triangle_flux_pass=bool(flux.get("PASS",True))

    # Geometry recovery is justified only when independent real-space basin mass closes
    # while the IAS-Mesh geometry certificate itself fails.
    if mass_pass and not geometry_pass and int(getattr(args,"qtaim_shell_ias_recovery_rounds",1))>0:
        try:
            factor=float(getattr(args,"qtaim_shell_ias_recovery_spacing_factor",0.70))
            tighter=max(0.05,factor*float(getattr(args,"ias_target_spacing",0.15)))
            ra=_qtaim_clone_namespace(args)
            ra.ias_target_spacing=tighter
            ra.ias_fast_proaim_geometry_first_convergence=False
            ra.ias_fast_proaim_skip_surface_relax=False
            ra.qtaim_require_full_ias_surface_qc=True
            ra.qtaim_require_final_ias_for_flux=True
            ra._qtaim_ias_initial_target_radius=float(new_radius)
            ra._qtaim_ias_continuation_target_radius_override=float(new_radius)
            ra._qtaim_state_dir=Path(state_dir)/"shell_ias_recovery_r01"
            ra._qtaim_state_dir.mkdir(parents=True,exist_ok=True)
            rec_fp=hashlib.sha256(
                (str(getattr(args,"_qtaim_active_state_fp","unknown"))+
                 f"|ias-recovery|{old_radius:.12f}|{new_radius:.12f}|{tighter:.12f}").encode()
            ).hexdigest()
            t0=time.perf_counter()
            mesh_path=_run_adaptive_ias_refinement(latest_basin,ra._qtaim_state_dir,ra,rec_fp,field,mol)
            rec_meshes=_ias_load_mesh_file(Path(mesh_path))
            meshes[:]=list(rec_meshes)
            rb,rext=_qtaim_extend_basin_outer_shell(
                field,mol,ra,meshes,basin,old_radius,new_radius,
                production_resolution=production_resolution,state_dir=ra._qtaim_state_dir,
                ias_continuation_level=ias_continuation_level)
            sh=float(rext.get("shell_electrons_total",np.nan))
            NN=float(previous_N)+sh if previous_N is not None and np.isfinite(sh) else np.nan
            EE=abs(NN-target) if np.isfinite(NN) else np.inf
            rf=zero_flux_validation(field,rb,ra,state_dir=ra._qtaim_state_dir)
            rm={"status":"ATTEMPTED","target_spacing":tighter,"mesh_path":str(mesh_path),
                "shell_electrons":sh,"N_after":NN,"target_error":EE,"surface_flux":rf,
                "elapsed_s":float(time.perf_counter()-t0)}
            meta["ias_geometry_recovery"]=rm
            if rb is not None and bool(rf.get("PASS")) and np.isfinite(EE) and EE<=tol:
                return rb,production_resolution,{**meta,"status":"ACCEPTED_IAS_RECOVERY",
                                                  "decision":"IAS_SURFACE_AND_MASS_CLOSED"}
        except Exception as exc:
            meta["ias_geometry_recovery"]={"status":"FAILED","exception":f"{type(exc).__name__}: {exc}"}

    meta["status"]="EXHAUSTED"
    if geometry_pass and mass_pass:
        _pw=meta.get("diatomic_ias_partition_witness",{}) or {}
        if str(_pw.get("interpretation",""))=="OVERLAP_OVERPARTITION_EVIDENCE":
            meta["decision"]="IAS_GEOMETRIC_OVERLAP_OVERPARTITION"
            meta["interpretation"]="Common-volume parity finds overlapping atom-basin volume; inspect IAS triangulation/intersection geometry before ray-weight algebra."
        elif str(_pw.get("interpretation",""))=="GAP_UNDERPARTITION_EVIDENCE":
            meta["decision"]="IAS_GEOMETRIC_GAP_UNDERPARTITION"
            meta["interpretation"]="Common-volume parity finds missing atom-basin volume; inspect IAS coverage/topology/intersection geometry."
        else:
            meta["decision"]="RAY_PARTITION_OR_INTERVAL_ALGEBRA"
            meta["interpretation"]="Independent mass closes without decisive geometric overlap/gap evidence; inspect authoritative ray interval topology/intersection weighting."
    elif geometry_pass and not mass_pass:
        meta["decision"]="PARTITION_WITNESS_UNCLOSED"
        meta["interpretation"]=(
            "IAS-Mesh geometry is certified but the independent real-space basin partition witness does not close; "
            "inspect ray interval topology/assignment and radial-domain coverage without renormalizing density."
        )
    elif mass_pass and not geometry_pass:
        meta["decision"]="IAS_GEOMETRY_UNCLOSED"
        meta["interpretation"]="Independent real-space basin mass closes while the IAS-Mesh/side geometry certificate fails; targeted IAS refinement is justified."
    else:
        meta["decision"]="DUAL_GEOMETRY_AND_GRID_FAILURE"
        meta["interpretation"]="Neither IAS-Mesh geometry/side evidence nor independent real-space mass closes; preserve the density and fail closed without normalization."
    return None,latest_res,meta


def _qtaim_domain_shell_auto_angular_recovery(
    field, mol, args, meshes, basin, old_radius, new_radius, *,
    production_resolution, state_dir=None, ias_continuation_level=None,
    previous_shell_electrons=None, previous_N=None
):
    """AIMAll-style adaptive outer-angular recovery for a shell mass-closure failure.

    The same IAS, radial mapping and positive QTAIM density are retained.  Only
    the angular rule used to recompute the failing radial shell is changed.
    """
    target=float(getattr(mol, "nelectron", np.nan))
    target_tol=float(getattr(args, "qtaim_convergence_electron_target_tol", 2.0e-6))
    if not np.isfinite(target):
        return None, dict(production_resolution), {
            "status":"NOT_AVAILABLE", "reason":"NONFINITE_ELECTRON_TARGET", "history":[]
        }
    if not bool(getattr(args, "qtaim_ray_domain_shell_auto_angular_recovery", True)):
        return None, dict(production_resolution), {
            "status":"DISABLED", "reason":"POLICY_DISABLED", "history":[]
        }

    base=dict(production_resolution)
    current_points=int(base.get("angular_points_actual", base.get("npolar", 0)))
    candidates=_qtaim_domain_shell_angular_candidates(
        current_points, args, rule=base.get("angular_rule","lebedev")
    )
    history=[]
    prior_shell=(None if previous_shell_electrons is None
                 else float(previous_shell_electrons))
    prior_err=(abs(float(previous_N)-target)
               if previous_N is not None and np.isfinite(previous_N) else np.inf)

    if not candidates:
        return None, base, {
            "status":"EXHAUSTED","reason":"NO_HIGHER_SUPPORTED_ANGULAR_RULE","history":history,
            "base_angular_points":current_points,
        }

    accepted=None
    last_res=base
    for _cand_idx,(cand_npol,cand_naz) in enumerate(candidates):
        # Candidate cardinality must be computed from the candidate rule BEFORE
        # constructing the validated resolution object. Reading ``cand`` on the
        # RHS of its own assignment is a real runtime-order bug, not a type issue.
        candidate_rule=str(base["angular_rule"]).lower().strip()
        if candidate_rule in {"product_gl", "gauss_legendre"}:
            requested_points=int(cand_npol)*int(cand_naz)
        elif candidate_rule == "lebedev":
            requested_points=int(cand_npol)
        else:
            raise RuntimeError(f"Unsupported angular recovery rule: {candidate_rule!r}")
        cand=_qtaim_build_production_ray_resolution(
            args, int(cand_npol), int(cand_naz),
            int(base["inner_radial_order"]),
            int(base["outer_radial_order"]),
            str(base["angular_rule"]),
            "AIMALL_STYLE_LOCAL_OUTER_ANGULAR_RECOVERY",
            requested_angular_points=requested_points,
        )
        if int(cand.get("angular_points_requested", requested_points)) != requested_points:
            raise RuntimeError(
                "Angular recovery requested-cardinality mismatch: "
                f"candidate=({int(cand_npol)},{int(cand_naz)}) "
                f"requested={requested_points} contract={cand.get('angular_points_requested')}"
            )
        cand=_qtaim_validate_production_ray_resolution(cand,args)
        t0=time.perf_counter()
        try:
            ext_basin,ext_meta=_qtaim_extend_basin_outer_shell(
                field,mol,args,meshes,basin,old_radius,new_radius,
                production_resolution=cand,state_dir=state_dir,
                ias_continuation_level=ias_continuation_level,
            )
        except Exception as exc:
            ext_basin=None
            ext_meta={
                "status":"RECOVERY_EXCEPTION",
                "exception":f"{type(exc).__name__}: {exc}",
            }
        elapsed=time.perf_counter()-t0
        shell=float(ext_meta.get("shell_electrons_total", np.nan)) if isinstance(ext_meta,dict) else np.nan
        N_after=(float(previous_N)+shell
                 if previous_N is not None and np.isfinite(shell) else np.nan)
        err=abs(N_after-target) if np.isfinite(N_after) else np.inf
        delta=(None if prior_shell is None or not np.isfinite(shell)
               else abs(shell-prior_shell))
        improve=bool(np.isfinite(prior_err) and np.isfinite(err) and err < prior_err)
        history.append({
            "angular_points":int(cand["angular_points_actual"]),
            "shell_electrons":float(shell) if np.isfinite(shell) else None,
            "N_after":float(N_after) if np.isfinite(N_after) else None,
            "target_electrons":float(target),
            "target_error":float(err) if np.isfinite(err) else None,
            "delta_shell_vs_previous":float(delta) if delta is not None else None,
            "improved_vs_previous_rule":improve,
            "elapsed_s":float(elapsed),
            "status":str(ext_meta.get("status","UNKNOWN")) if isinstance(ext_meta,dict) else "UNKNOWN",
        })
        log(
            "QTAIM DOMAIN SHELL AUTO-ANGULAR RECOVERY: "
            f"R=[{old_radius:.6f},{new_radius:.6f}] "
            f"angular={cand['angular_points_actual']} "
            f"shell={shell:.12e} N_after={N_after:.12f} "
            f"target_error={err:.3e} "
            f"delta_shell={delta if delta is not None else float('nan'):.3e} "
            f"improved={improve} wall={elapsed:.3f}s",
            "QTAIM",
        )

        last_res=cand
        if ext_basin is not None and np.isfinite(err) and err <= target_tol:
            stability_tol=float(getattr(
                args, "qtaim_ray_domain_shell_auto_stability_tol", 2.0e-6
            ))
            stable=bool(delta is not None and delta <= stability_tol)
            accepted=(ext_basin,cand,{
                "status":"PASS" if stable else "PASS_CLOSURE_ONLY",
                "accepted_angular_points":int(cand["angular_points_actual"]),
                "shell_electrons":float(shell),
                "shell_electrons_by_atom":{
                    str(k):float(v) for k,v in (ext_meta.get("shell_electrons_by_atom",{}) or {}).items()
                },
                "target_electron_error":float(err),
                "stable_vs_previous_rule":stable,
                "history":history,
            })
            # The explicit loop index is the authoritative "last candidate" state;
            # never read candidate-loop locals after the loop as implicit control state.
            if stable or _cand_idx == len(candidates)-1:
                return accepted

        prior_shell=shell
        prior_err=err

    return None, last_res, {
        "status":"EXHAUSTED",
        "reason":"NO_HIGHER_ANGULAR_RULE_REACHED_ELECTRON_CLOSURE",
        "history":history,
        "base_angular_points":current_points,
        "max_angular_points":int(getattr(args,"qtaim_ray_domain_shell_auto_max_angular_points",2702)),
        "ias_boundary_unchanged":True,
        "density_renormalized":False,
    }


def _qtaim_merge_targeted_ray_delta_into_baseline_atom(field, baseline_atom_basin, partial_atom_basin, mol, args, atom, dirs, beta, repaired_ray_ids):
    """Replace only successful targeted outer-ray contributions inside a baseline atom basin."""
    A=int(atom)
    target_ids=sorted(set(int(x) for x in (repaired_ray_ids or ())))
    base_xyz=np.asarray(baseline_atom_basin.coords,float)
    base_w=np.asarray(baseline_atom_basin.weights,float)
    base_lab=np.asarray(baseline_atom_basin.assigned,np.int32)
    new_xyz=np.asarray(partial_atom_basin.coords,float)
    new_w=np.asarray(partial_atom_basin.weights,float)
    new_lab=np.asarray(partial_atom_basin.assigned,np.int32)
    if base_xyz.ndim!=2 or base_xyz.shape[1]!=3 or len(base_w)!=len(base_xyz) or len(base_lab)!=len(base_xyz):
        raise RuntimeError(f"Targeted ray delta baseline shape violation A{A+1}")
    if new_xyz.ndim!=2 or (len(new_xyz) and new_xyz.shape[1]!=3) or len(new_w)!=len(new_xyz) or len(new_lab)!=len(new_xyz):
        raise RuntimeError(f"Targeted ray delta recovery shape violation A{A+1}")
    if len(target_ids)==0:
        return baseline_atom_basin, {"removed_points":0,"added_points":0,"repaired_ray_ids":[],"old_ray_electron":0.0,"new_ray_electron":0.0,"delta_electron":0.0}
    if any(int(x)<0 or int(x)>=len(dirs) for x in target_ids):
        raise RuntimeError(f"Targeted ray delta invalid ray IDs A{A+1}: {target_ids}")
    D=np.asarray(dirs,float)[target_ids]
    tree=cKDTree(D)
    O=np.asarray(mol.atom_coord(A),float)
    rr=np.linalg.norm(base_xyz-O[None,:],axis=1)
    tol=max(1.0e-9,10.0*float(getattr(args,"qtaim_ray_intersection_tol",1e-8)))
    candidate=(base_lab==A) & (rr>float(beta)+tol)
    idx=np.flatnonzero(candidate)
    remove=np.zeros(len(base_xyz),dtype=bool)
    matched=set()
    if len(idx):
        U=(base_xyz[idx]-O[None,:])/rr[idx,None]
        dist,near=tree.query(U,k=1)
        hit=np.asarray(dist,float)<=1.0e-7
        for j,ok in enumerate(hit):
            if bool(ok):
                gid=int(target_ids[int(near[j])])
                remove[int(idx[j])]=True
                matched.add(gid)
    # A hard manifest ray may have no baseline outer contribution because its
    # baseline interval was unresolved. In that case there is nothing to remove,
    # so absence of a baseline direction match is the expected zero old contribution.
    # If baseline points do exist on a targeted direction, they must be matched and
    # removed exactly to avoid double counting.
    baseline_direction_hits=set()
    if len(idx):
        nearest_ids=np.asarray(target_ids,dtype=np.int64)[np.asarray(near,dtype=np.int64)]
        hit_dist=np.asarray(dist,float)
        baseline_direction_hits.update(int(gid) for gid,dv in zip(nearest_ids,hit_dist) if float(dv)<=1.0e-7)
    missing=[gid for gid in target_ids if gid not in matched and gid in baseline_direction_hits]
    if missing:
        raise RuntimeError(f"Targeted ray delta baseline identity incomplete A{A+1}: missing={missing}")
    old_xyz=base_xyz[remove]; old_w=base_w[remove]
    old_n=int(len(old_xyz))
    old_rho=np.asarray(_qtaim_scalar_values_chunked(field,old_xyz,args,context=f"targeted_ray_delta_old_A{A+1}"),float) if old_n else np.empty(0,float)
    new_rho=np.asarray(_qtaim_scalar_values_chunked(field,new_xyz,args,context=f"targeted_ray_delta_new_A{A+1}"),float) if len(new_xyz) else np.empty(0,float)
    old_e=float(np.dot(old_w,old_rho)) if old_n else 0.0
    new_e=float(np.dot(new_w,new_rho)) if len(new_xyz) else 0.0
    keep_xyz=base_xyz[~remove]; keep_w=base_w[~remove]; keep_lab=base_lab[~remove]
    merged_xyz=np.concatenate([keep_xyz,new_xyz],axis=0) if len(new_xyz) else keep_xyz.copy()
    merged_w=np.concatenate([keep_w,new_w],axis=0) if len(new_w) else keep_w.copy()
    merged_lab=np.concatenate([keep_lab,np.full(len(new_xyz),A,np.int32)],axis=0) if len(new_xyz) else keep_lab.copy()
    merged=BasinResult(
        merged_xyz,merged_w,merged_lab,
        np.asarray(baseline_atom_basin.boundary_points,float),np.asarray(baseline_atom_basin.boundary_pairs,np.int32),
        baseline_atom_basin.unresolved_fraction,baseline_atom_basin.min_step,baseline_atom_basin.max_step,
        baseline_atom_basin.mean_steps,baseline_atom_basin.max_steps,baseline_atom_basin.path_length_mean,
        baseline_atom_basin.cell_count,baseline_atom_basin.boundary_side_lo,baseline_atom_basin.boundary_side_hi,
    )
    return merged,{"removed_points":old_n,"added_points":int(len(new_xyz)),"repaired_ray_ids":target_ids,
                   "matched_baseline_ray_ids":sorted(matched),"old_ray_electron":old_e,"new_ray_electron":new_e,
                   "delta_electron":float(new_e-old_e)}


def _qtaim_targeted_frontier_repair_manifest(meta, mol, args, *, max_rays_per_atom=96):
    """Create a deterministic, bounded manifest from authoritative hard-ray evidence.

    This helper is routing only. It cannot create basin membership or IAS topology.
    """
    allowed_reasons={
        "OPEN_RAY_AUDIT_PARITY_MISMATCH",
        "MULTI_INTERSECTION_MISSING_POST_IAS_FRONTIER_UNRESOLVED",
        "IAS_INTERSECTION_GEOMETRY_UNCERTIFIED",
        "POST_IAS_ENDPOINT_AUDIT_MISMATCH",
        "SINGLE_CROSSING_AUDIT_ENDPOINT_PARITY_MISMATCH",
    }
    cap=max(1,int(max_rays_per_atom))
    by_atom={}
    by_atom_records={}
    reason_counts={}
    rejected=0
    for atom_rec in list((meta or {}).get("atom_records",[]) or []):
        try:
            atom=int(atom_rec.get("atom_index",-1))
        except Exception:
            continue
        if atom<0:
            continue
        chosen=[]
        for row in list(atom_rec.get("problem_ray_records_all",[]) or []):
            if not isinstance(row,dict) or not bool(row.get("hard_failure",False)):
                continue
            reason=str(row.get("reason") or "")
            if reason not in allowed_reasons:
                continue
            try:
                rid=int(row.get("ray_index",-1))
            except Exception:
                rid=-1
            if rid<0:
                rejected+=1
                continue
            chosen.append((rid,reason))
        chosen=sorted(set(chosen),key=lambda x:(x[0],x[1]))
        if len(chosen)>cap:
            rejected+=len(chosen)-cap
            chosen=chosen[:cap]
        if chosen:
            by_atom_records[str(atom)]=[]
            row_by_id={}
            for row in list(atom_rec.get("problem_ray_records_all",[]) or []):
                try:
                    rid0=int(row.get("ray_index",-1))
                except Exception:
                    rid0=-1
                if rid0>=0:
                    row_by_id.setdefault(rid0,row)
            for rid,reason in chosen:
                row=row_by_id.get(int(rid),{})
                direction=row.get("direction")
                if not isinstance(direction,(list,tuple,np.ndarray)) or len(direction)!=3:
                    rejected+=1
                    continue
                try:
                    dvec=[float(x) for x in direction]
                except Exception:
                    rejected+=1
                    continue
                if not np.all(np.isfinite(np.asarray(dvec,float))):
                    rejected+=1
                    continue
                by_atom_records[str(atom)].append({
                    "ray_index":int(rid),
                    "reason":str(reason),
                    "direction":dvec,
                })
            if not by_atom_records[str(atom)]:
                by_atom_records.pop(str(atom),None)
            else:
                by_atom[str(atom)]=[
                    int(rec["ray_index"]) for rec in by_atom_records[str(atom)]
                ]
                reason_counts[str(atom)]={}
                for rec in by_atom_records[str(atom)]:
                    reason=str(rec["reason"])
                    reason_counts[str(atom)][reason]=reason_counts[str(atom)].get(reason,0)+1
    return {
        "schema":"qtaim-targeted-frontier-repair-manifest-v1",
        "status":"PASS",
        "max_rays_per_atom":int(cap),
        "by_atom":by_atom,
        "by_atom_records":by_atom_records,
        "reason_counts":reason_counts,
        "atom_count":int(len(by_atom_records)),
        "ray_count":int(sum(len(v) for v in by_atom_records.values())),
        "rejected_or_capped_records":int(rejected),
        "selection_basis":"AUTHORITATIVE_HARD_RAY_RECORD_ONLY",
    }


def _qtaim_frontier_ias_repair_evidence(meta, mol, args, ray_stage_radius):
    """Build measured upstream IAS-continuation evidence from authoritative hard rays."""
    direct=_qtaim_direct_frontier_mismatch_evidence(meta)
    direct_reasons=set(direct.get("recognized_reasons",[]) or [])
    candidates=[]; by_atom={}; hard_radius=float(ray_stage_radius)
    generic_foreign_rows=0; direct_rows=0; witness_rows=0; eligible_reasons={}
    for atom_rec in list((meta or {}).get("atom_records",[]) or []):
        try: atom=int(atom_rec.get("atom_index",-1))
        except Exception: continue
        if atom<0: continue
        hard_by_id={}
        for row in list(atom_rec.get("problem_ray_records_all",[]) or []):
            if not isinstance(row,dict) or not bool(row.get("hard_failure",False)): continue
            try: rid0=int(row.get("ray_index",-1))
            except Exception: rid0=-1
            if rid0>=0: hard_by_id[rid0]=row
        for row in list(atom_rec.get("problem_ray_records_all",[]) or []):
            if not isinstance(row,dict) or not bool(row.get("hard_failure",False)): continue
            reason=str(row.get("reason") or "")
            try: rid=int(row.get("ray_index",-1))
            except Exception: rid=-1
            try: ep=int(row.get("endpoint_label",-1))
            except Exception: ep=-1
            missing_pre=row.get("pre_ias_missing_frontier_candidate")
            missing_post=row.get("post_ias_frontier_capture")
            endpoint_foreign=bool(ep>=0 and ep!=atom)
            explicit_frontier=bool(missing_pre is not None or missing_post is not None)
            generic_frontier=bool(reason=="IAS_INTERSECTION_GEOMETRY_UNCERTIFIED" and (endpoint_foreign or explicit_frontier))
            direct_frontier=reason in direct_reasons and reason!="LOCAL_WITNESS_FOREIGN_ENDPOINT"
            if not (direct_frontier or generic_frontier):
                continue
            if direct_frontier: direct_rows+=1
            if generic_frontier: generic_foreign_rows+=1
            try: measured=float(row.get("endpoint_radius",float("nan")))
            except Exception: measured=float("nan")
            if not np.isfinite(measured) and isinstance(missing_post,dict):
                for rk in ("radius","endpoint_radius","probe_radius","r"):
                    try: vv=float(missing_post.get(rk,float("nan")))
                    except Exception: vv=float("nan")
                    if np.isfinite(vv): measured=vv; break
            if not np.isfinite(measured) or measured<=0.0: continue
            try: beta=float(row.get("beta_radius",float("nan")))
            except Exception: beta=float("nan")
            outer=min(measured,hard_radius)
            if np.isfinite(beta) and outer<=beta+1e-7: continue
            ek="DIRECT_FRONTIER" if direct_frontier else "GENERIC_WITH_FOREIGN_FRONTIER_WITNESS"
            eligible_reasons[ek]=eligible_reasons.get(ek,0)+1
            rec={"atom":atom,"ray_index":rid,"reason":reason,"evidence_kind":ek,"endpoint_label":ep,
                 "endpoint_radius":measured,"outer_radius":outer,"beta_radius":float(beta) if np.isfinite(beta) else None,
                 "endpoint_foreign":endpoint_foreign,"explicit_frontier_witness":explicit_frontier}
            candidates.append(rec); by_atom.setdefault(str(atom),[]).append(dict(rec))

        # Direct per-ray local witness can be used even when the hard-ray row itself
        # does not yet carry endpoint_label/endpoint_radius.
        witness=dict(atom_rec.get("auto_local_open_ray_witness",{}) or {})
        endpoint_map=dict(witness.get("endpoint_evidence_by_ray",{}) or {})
        for key,ev in endpoint_map.items():
            try: rid=int(key)
            except Exception: continue
            row=hard_by_id.get(rid)
            if row is None or int(row.get("mesh_intersections",0) or 0)!=0: continue
            fp=dict(ev.get("final_probe",{}) or {})
            try: lab=int(fp.get("label",-1))
            except Exception: lab=-1
            status=str(fp.get("status") or "").upper()
            try: measured=float(fp.get("radius",float("nan")))
            except Exception: measured=float("nan")
            if lab<0 or lab==atom or status not in {"NUCLEAR","SEED_CAPTURE"}: continue
            if not np.isfinite(measured) or measured<=0.0: continue
            beta=float(row.get("beta_radius",float("nan"))) if row.get("beta_radius") is not None else float("nan")
            outer=min(measured,hard_radius)
            if np.isfinite(beta) and outer<=beta+1e-7: continue
            witness_rows+=1; ek="LOCAL_WITNESS_FOREIGN_ENDPOINT"; eligible_reasons[ek]=eligible_reasons.get(ek,0)+1
            rec={"atom":atom,"ray_index":rid,"reason":ek,"evidence_kind":ek,"endpoint_label":lab,
                 "endpoint_radius":measured,"outer_radius":outer,"beta_radius":beta if np.isfinite(beta) else None,
                 "endpoint_foreign":True,"explicit_frontier_witness":True,"endpoint_status":status}
            candidates.append(rec); by_atom.setdefault(str(atom),[]).append(dict(rec))

    radii=[float(x["outer_radius"]) for x in candidates if np.isfinite(float(x["outer_radius"]))]
    old_extent=_qtaim_ias_representation_extent(getattr(args,"_qtaim_current_ias_meshes",[]) or [],mol) if getattr(args,"_qtaim_current_ias_meshes",None) is not None else float("nan")
    target=float("nan")
    if radii:
        clearance=max(0.25,float(getattr(args,"qtaim_ias_clearance",0.5)))
        target=min(hard_radius,max(radii)+clearance)
        if np.isfinite(old_extent): target=max(target,min(hard_radius,old_extent+0.25*clearance))
        target=min(hard_radius,target)
    return {
        "schema":"qtaim-frontier-ias-root-repair-evidence-v3",
        "direct_frontier_mismatch":bool(direct.get("direct_frontier_mismatch",False)),
        "direct_rows":int(direct.get("total_direct_rows",0)),
        "eligible_direct_rows":int(direct_rows),
        "generic_foreign_rows":int(generic_foreign_rows),
        "local_witness_rows":int(witness_rows),
        "frontier_repair_eligible":bool(candidates),
        "candidate_count":int(len(candidates)),"candidates":candidates,"by_atom":by_atom,
        "eligible_reason_counts":eligible_reasons,
        "measured_outer_radius_min":float(min(radii)) if radii else None,
        "measured_outer_radius_max":float(max(radii)) if radii else None,
        "ray_stage_radius":float(hard_radius),"target_radius":float(target) if np.isfinite(target) else None,
        "target_is_measured":bool(np.isfinite(target) and bool(radii)),
        "target_rule":"min(ray_stage_radius, max(measured endpoint/frontier witness radius)+clearance)",
        "surface_identity":"SAME_PHYSICAL_BCP_SEEDED_GRADIENT_PATH_FAMILY",
        "forbidden_actions":["NON_BCP_IAS_FABRICATION","PROXIMITY_OWNERSHIP","DENSITY_RENORMALIZATION"],
    }


def _qtaim_ias_boundary_role_certificate(mesh):
    """Classify IAS mesh boundary edges into authorized terminal/seam vs internal defects."""
    V=np.asarray(mesh.get("vertices",[]),float)
    T=np.asarray(mesh.get("triangles",[]),np.int32)
    ntheta=int(mesh.get("angular_points",0) or 0)
    nlev=int(mesh.get("radial_levels",mesh.get("growth_levels",0)) or 0)
    periodic_closed=bool(mesh.get("periodic_closed",True))
    cut=_qtaim_mesh_cut_spec(mesh)
    off=1 if int(mesh.get("bcp_center_vertex",-1))==0 else 0
    _cutset=sorted(_qtaim_cut_index_set(cut,max(ntheta,1))) if cut is not None else []
    out={
        "schema":"qtaim-ias-boundary-role-v1",
        "status":"INVALID_INPUT",
        "PASS":False,
        "boundary_edges":0,
        "expected_outer_terminal":0,
        "expected_seam_cut":0,
        "unexpected_internal":0,
        "unexpected_records":[],
        "periodic_closed":bool(periodic_closed),
        "cut_edge_index":None if cut is None else int(_cutset[0]) if len(_cutset)==1 else [int(x) for x in _cutset],
    }
    if V.ndim!=2 or V.shape[1]!=3 or T.ndim!=2 or T.shape[1]!=3 or ntheta<2 or nlev<2:
        return out
    directed=np.concatenate((T[:,[0,1]],T[:,[1,2]],T[:,[2,0]]),axis=0)
    edges=np.sort(directed,axis=1)
    uniq,counts=_qtaim_unique_edge_rows(edges,return_counts=True)
    boundary=uniq[counts==1]
    out["boundary_edges"]=int(len(boundary))
    outer_offset=off+(nlev-1)*ntheta
    outer_expected={(min(outer_offset+j,outer_offset+(j+1)%ntheta),
                     max(outer_offset+j,outer_offset+(j+1)%ntheta))
                    for j in _ias_ring_edge_indices(ntheta,periodic_closed,cut)}
    seam_expected=set()
    for c in (_cutset if (not periodic_closed and cut is not None) else []):
        seam_js={c,(c+1)%ntheta}
        for lev in range(max(0,nlev-1)):
            base0=off+lev*ntheta
            base1=off+(lev+1)*ntheta
            for j in seam_js:
                a=base0+j; b=base1+j
                seam_expected.add((min(a,b),max(a,b)))
        # Center fan seam edges are the two exposed radial edges at the cut endpoints.
        if off==1:
            for j in seam_js:
                a=0; b=off+j
                seam_expected.add((min(a,b),max(a,b)))
        # an RCP seam ribbon closed up to the RCP ends on one cut-column ring
        # edge (the two lanes separate there); that edge is an authorized seam boundary.
        for lev in range(nlev):
            a=off+lev*ntheta+c; b=off+lev*ntheta+(c+1)%ntheta
            seam_expected.add((min(a,b),max(a,b)))
    expected_outer=0; expected_seam=0; unexpected=[]
    def level_index(idx):
        if off==1 and idx==0:
            return ("CENTER",None)
        q=int(idx)-off
        if q<0 or q>=ntheta*nlev:
            return ("INVALID",None)
        return ("RING",q//ntheta)
    for e in boundary:
        key=(int(e[0]),int(e[1]))
        if key in outer_expected:
            expected_outer+=1
        elif key in seam_expected:
            expected_seam+=1
        else:
            a=level_index(key[0]); b=level_index(key[1])
            unexpected.append({"edge":[key[0],key[1]],"endpoint_levels":[a[1],b[1]],
                               "endpoint_roles":[a[0],b[0]]})
    out.update({
        "status":"PASS" if not unexpected else "FAIL",
        "PASS":not unexpected,
        "expected_outer_terminal":int(expected_outer),
        "expected_seam_cut":int(expected_seam),
        "unexpected_internal":int(len(unexpected)),
        "unexpected_records":unexpected[:64],
        "expected_total":int(expected_outer+expected_seam),
        "accounted_boundary_edges":int(expected_outer+expected_seam+len(unexpected)),
    })
    return out


def _qtaim_ray_stage_evidence_cache_key(args,state_fp,mesh_fp,level,stage_tag):
    """Cache key of the diagnostic evidence of one ray stage."""
    return _qtaim_cache_hash({
        "schema":QTAIM_RAY_STAGE_EVIDENCE_CACHE_REVISION,
        "script":str(SCRIPT_VERSION),
        "state_fp":str(state_fp),
        "mesh_fp":str(mesh_fp),
        "level":int(level),
        "stage_tag":str(stage_tag),
    })


def _qtaim_ray_stage_evidence_cache_save(args,cache_root,key,meta):
    """Persist only hard-ray evidence; never persist a BasinResult here."""
    if cache_root is None:
        return False
    try:
        d=Path(cache_root)/"ray_stage_evidence"
        d.mkdir(parents=True,exist_ok=True)
        rows=[]
        for ar in list((meta or {}).get("atom_records",[]) or []):
            atom=int(ar.get("atom_index",-1))
            for rr in list(ar.get("problem_ray_records_all",[]) or []):
                if not isinstance(rr,dict) or not bool(rr.get("hard_failure",False)):
                    continue
                rows.append({
                    "atom_index":atom,
                    "ray_index":int(rr.get("ray_index",rr.get("angular_index",-1))),
                    "direction":rr.get("direction"),
                    "reason":str(rr.get("reason") or ""),
                    "failure_class":str(rr.get("failure_class") or ""),
                    "hard_failure":True,
                    "mesh_intersections":int(rr.get("mesh_intersections",0) or 0),
                    "topological_transition_count":int(rr.get("topological_transition_count",0) or 0),
                    "tangential_hit_count":int(rr.get("tangential_hit_count",0) or 0),
                    "crossing_side_witnesses":list(rr.get("crossing_side_witnesses",[]) or []),
                    "endpoint_label":int(rr.get("endpoint_label",-1) or -1),
                    "endpoint_trace_status":str(rr.get("endpoint_trace_status") or ""),
                    "endpoint_radius":float(rr.get("endpoint_radius")) if rr.get("endpoint_radius") is not None else None,
                    "endpoint_role":str(rr.get("endpoint_role") or ""),
                    "outer_radius":float(rr.get("outer_radius")) if rr.get("outer_radius") is not None else None,
                    "beta_radius":float(rr.get("beta_radius")) if rr.get("beta_radius") is not None else None,
                    "pre_ias_missing_frontier_candidate":rr.get("pre_ias_missing_frontier_candidate"),
                    "pre_ias_missing_frontier_capture":rr.get("pre_ias_missing_frontier_capture"),
                    "post_ias_frontier_capture":rr.get("post_ias_frontier_capture"),
                })
        payload={
            "schema":QTAIM_RAY_STAGE_EVIDENCE_CACHE_REVISION,
            "cache_key":str(key),
            "state_fp":str(getattr(args,"_qtaim_active_state_fp","")),
            "mesh_fp":str(getattr(args,"_qtaim_current_ias_mesh_fp","")),
            "scientific_role":"DIAGNOSTIC_ONLY",
            "canonical_basin":False,
            "stage_certified":False,
            "hard_failures":int(meta.get("hard_failures",0)),
            "ray_count":int(len(rows)),
            "records":rows,
        }
        _atomic_write_json(d/f"{key}.json",payload)
        return True
    except Exception as exc:
        log(f"QTAIM ray-stage evidence cache write warning: {type(exc).__name__}: {exc}","WARN")
        return False


def _qtaim_compact_open_root_preflight_authorized(args, mol, local, run_cov_meta, *, convergence_stage, full_endpoint_audit, atom_subset):
    """Authorize automatic geometry-only IAS preflight before volume quadrature.

    This is intentionally limited to the single-pass compact production controller: it
    requires natural-open domain authority, an undershooting finite IAS representation,
    and the existing local zero-hit witness capability. It never authorizes basin ownership.
    """
    try:
        return bool(
            convergence_stage
            and bool(run_cov_meta.get("ray_cap_covered_by_finite_ias",False)) is False
            and bool(local is not None)
            and bool(getattr(local,"qtaim_ias_auto_open_ray_local_probe_enabled",False))
            and bool(getattr(local,"_qtaim_natural_open_domain_authority",False))
            and bool(getattr(args,"qtaim_ray_single_pass_small_system",True))
            and not bool(full_endpoint_audit)
            and not bool(atom_subset)
            and not bool(getattr(local,"_qtaim_disable_frontier_ias_repair",False))
        )
    except Exception:
        return False


def _qtaim_compact_open_root_preflight_authority_selftest(strict=True):
    """Unit test of the compact-open IAS root-preflight authorization rule."""
    class _M: natm=12
    class _A: pass
    a=_A(); a.qtaim_ray_single_pass_small_system=True
    l=_A(); l.qtaim_ias_auto_open_ray_local_probe_enabled=True; l._qtaim_natural_open_domain_authority=True; l._qtaim_disable_frontier_ias_repair=False
    good=_qtaim_compact_open_root_preflight_authorized(a,_M(),l,{"ray_cap_covered_by_finite_ias":False},convergence_stage=True,full_endpoint_audit=False,atom_subset=None)
    covered=_qtaim_compact_open_root_preflight_authorized(a,_M(),l,{"ray_cap_covered_by_finite_ias":True},convergence_stage=True,full_endpoint_audit=False,atom_subset=None)
    disabled= _A(); disabled.qtaim_ray_single_pass_small_system=True; l2=_A(); l2.qtaim_ias_auto_open_ray_local_probe_enabled=False; l2._qtaim_natural_open_domain_authority=True; l2._qtaim_disable_frontier_ias_repair=False
    checks={"undersized_natural_domain_authorized":good,"finite_ias_covered_rejected":not covered,"probe_disabled_rejected":not _qtaim_compact_open_root_preflight_authorized(disabled,_M(),l2,{"ray_cap_covered_by_finite_ias":False},convergence_stage=True,full_endpoint_audit=False,atom_subset=None),"subset_rejected":not _qtaim_compact_open_root_preflight_authorized(a,_M(),l,{"ray_cap_covered_by_finite_ias":False},convergence_stage=True,full_endpoint_audit=False,atom_subset=[0])}
    failures=[k for k,v in checks.items() if not v]
    out={"schema":"qtaim-compact-open-root-preflight-authority-v1","status":"PASS" if not failures else "FAIL","checks":checks,"failures":failures}
    if strict and failures: raise RuntimeError(str(out))
    return out

def _qtaim_mesh_escalation_authorized(meta, *, auto_enabled, evidence, problem_atoms, shared_tail_blocker=False, direct_frontier_mismatch=False):
    """Pure control-flow authority for one bounded upstream IAS mesh repair.

    A prior downstream recovery with zero hard-ray progress does not veto this branch.
    Only an actual previous escalation attempt blocks another attempt in the same transaction.
    """
    if not bool(auto_enabled) or not bool(problem_atoms):
        return False
    if not bool(evidence):
        return False
    if bool((meta or {}).get("_qtaim_proaim_mesh_escalation_attempted",False)):
        return False
    if bool(shared_tail_blocker) and not bool(direct_frontier_mismatch):
        return False
    blockers=(
        int((meta or {}).get("hard_failures",0))>0 or
        int((meta or {}).get("mesh_misses",0))>0 or
        int((meta or {}).get("interval_contract_failures",0))>0 or
        int((meta or {}).get("endpoint_audit_parity_mismatches",0))>0 or
        int((meta or {}).get("endpoint_audit_unresolved_mismatches",0))>0
    )
    return bool(blockers)


def _qtaim_mesh_escalation_authority_selftest(strict=True):
    """Unit test of the IAS mesh-escalation authorization rule."""
    base={"hard_failures":1,"_qtaim_proaim_mesh_escalation_attempted":False}
    checks={
        "zero_progress_does_not_veto":_qtaim_mesh_escalation_authorized({**base,"compact_local_angular_recovery":{"status":"FAILED_NO_HARD_FAILURE_PROGRESS","recovery_progress_witness":{"hard_failure_reduction":0}}},auto_enabled=True,evidence=True,problem_atoms=[1]),
        "shared_tail_without_direct_blocks":not _qtaim_mesh_escalation_authorized(base,auto_enabled=True,evidence=True,problem_atoms=[1],shared_tail_blocker=True,direct_frontier_mismatch=False),
        "shared_tail_with_direct_allows":_qtaim_mesh_escalation_authorized(base,auto_enabled=True,evidence=True,problem_atoms=[1],shared_tail_blocker=True,direct_frontier_mismatch=True),
        "actual_attempt_blocks_repeat":not _qtaim_mesh_escalation_authorized({**base,"_qtaim_proaim_mesh_escalation_attempted":True},auto_enabled=True,evidence=True,problem_atoms=[1]),
        "no_evidence_blocks":not _qtaim_mesh_escalation_authorized(base,auto_enabled=True,evidence=False,problem_atoms=[1]),
        "no_problem_atoms_blocks":not _qtaim_mesh_escalation_authorized(base,auto_enabled=True,evidence=True,problem_atoms=[]),
    }
    failures=[k for k,v in checks.items() if not bool(v)]
    out={"schema":"qtaim-mesh-escalation-authority-v1","status":"PASS" if not failures else "FAIL","checks":checks,"failures":failures}
    if strict and failures: raise RuntimeError(str(out))
    return out

def _qtaim_direct_frontier_mismatch_evidence(meta):
    """Extract release-grade direct frontier/topology contradictions.

    Direct evidence has two independent executable sources:
      * hard-ray rows carrying an explicit frontier/parity contradiction;
      * the authoritative local zero-hit witness, but only for a ray that is itself
        a hard zero-IAS-crossing ray and whose measured R_WORK probe terminates on a
        different nucleus/seed-capture basin.

    The local witness never authorizes an entire component and never assigns ownership
    by proximity. It identifies the exact ray and supplies its measured endpoint radius.
    """
    direct_reasons={
        "OPEN_RAY_AUDIT_PARITY_MISMATCH",
        "MULTI_INTERSECTION_MISSING_POST_IAS_FRONTIER_UNRESOLVED",
        "POST_IAS_ENDPOINT_AUDIT_MISMATCH",
        "SINGLE_CROSSING_AUDIT_ENDPOINT_PARITY_MISMATCH",
    }
    by_atom={}; by_reason={}; ray_ids_by_atom={}; evidence_by_ray={}; total=0

    for atom_rec in list((meta or {}).get("atom_records",[]) or []):
        try:
            atom=int(atom_rec.get("atom_index",-1))
        except Exception:
            continue
        if atom<0:
            continue

        # Explicit hard-ray contradiction rows.
        for row in list(atom_rec.get("problem_ray_records_all",[]) or []):
            if not isinstance(row,dict) or not bool(row.get("hard_failure",False)):
                continue
            reason=str(row.get("reason") or "")
            if reason not in direct_reasons:
                continue
            try:
                rid=int(row.get("ray_index",-1))
            except Exception:
                rid=-1
            by_atom.setdefault(str(atom),{})[reason]=by_atom.setdefault(str(atom),{}).get(reason,0)+1
            by_reason[reason]=by_reason.get(reason,0)+1
            if rid>=0:
                ray_ids_by_atom.setdefault(str(atom),[]).append(rid)
            evidence_by_ray[f"{atom}:{rid}"]={"source":"HARD_RAY_RECORD","reason":reason}
            total+=1

        # Local zero-hit authoritative witness.  Restrict promotion to the exact
        # hard ray record and require a foreign final probe at R_WORK.
        witness=dict(atom_rec.get("auto_local_open_ray_witness",{}) or {})
        endpoint_map=dict(witness.get("endpoint_evidence_by_ray",{}) or {})
        if endpoint_map:
            hard_by_id={}
            for row in list(atom_rec.get("problem_ray_records_all",[]) or []):
                if not isinstance(row,dict) or not bool(row.get("hard_failure",False)):
                    continue
                try:
                    rid=int(row.get("ray_index",-1))
                except Exception:
                    rid=-1
                if rid>=0 and int(row.get("mesh_intersections",0) or 0)==0:
                    hard_by_id[rid]=row
            for key,ev in endpoint_map.items():
                try:
                    rid=int(key)
                except Exception:
                    continue
                if rid not in hard_by_id:
                    continue
                fp=dict(ev.get("final_probe",{}) or {})
                try:
                    lab=int(fp.get("label",-1))
                except Exception:
                    lab=-1
                status=str(fp.get("status") or "").upper()
                radius=fp.get("radius")
                try:
                    radius=float(radius)
                except Exception:
                    radius=float("nan")
                route=str(ev.get("routing_class") or "")
                if lab<0 or lab==atom or status not in {"NUCLEAR","SEED_CAPTURE"}:
                    continue
                if not np.isfinite(radius) or radius<=0.0:
                    continue
                reason="LOCAL_WITNESS_FOREIGN_ENDPOINT"
                by_atom.setdefault(str(atom),{})[reason]=by_atom.setdefault(str(atom),{}).get(reason,0)+1
                by_reason[reason]=by_reason.get(reason,0)+1
                ray_ids_by_atom.setdefault(str(atom),[]).append(rid)
                evidence_by_ray[f"{atom}:{rid}"]={
                    "source":reason,
                    "reason":reason,
                    "endpoint_label":lab,
                    "endpoint_status":status,
                    "endpoint_radius":radius,
                    "routing_class":route,
                }
                total+=1

    for k,v in ray_ids_by_atom.items():
        ray_ids_by_atom[k]=sorted(set(int(x) for x in v))
    return {
        "schema":"qtaim-direct-frontier-mismatch-evidence-v2",
        "direct_frontier_mismatch":bool(total>0),
        "total_direct_rows":int(total),
        "by_atom":by_atom,
        "by_reason":by_reason,
        "ray_ids_by_atom":ray_ids_by_atom,
        "evidence_by_ray":evidence_by_ray,
        "recognized_reasons":sorted(direct_reasons|{"LOCAL_WITNESS_FOREIGN_ENDPOINT"}),
        "policy":"DIRECT_FRONTIER_HARD_EVIDENCE_TRIGGERS_IAS_FRONTIER_ROOT_REPAIR_FIRST;_LOCAL_WITNESS_IS_PER_RAY_FOREIGN-ENDPOINT_ONLY;_TARGETED_LOCAL_EXACT_REPAIR_REMAINS_SECONDARY",
    }


_QTAIM_CLOSURE_ONLY_TERMS = frozenset({
    "electron_target_closure_aimall_auto",
    "electron_target_closure_strict",
    "domain_converged",
})


def _qtaim_release_memory_between_builds():
    """Before a complete basin rebuild: drop the ray-BVH, ray-backend and mesh-file memos,
    run a full garbage collection and return the freed heap to the operating system."""
    for _memo_name in ("_QTAIM_RAY_BVH_MEMO","_IAS_MESH_FILE_MEMO",
                               "_QTAIM_RAY_BACKEND_MEMO","_QTAIM_RAY_BACKEND_MEMO_BYTES"):
        _memo=globals().get(_memo_name)
        if isinstance(_memo,dict):
            _memo.clear()
    gc.collect()
    try:
        import ctypes
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass
    log(f"QTAIM memory released before basin rebuild: rss={_qtaim_parent_rss_mb():.0f}MB","RESOURCE")


def _qtaim_build_ray_basin_with_closure_escalation(field,mol,args,meshes,level=None,*,state_dir=None):
    """Build the authoritative ray basin; escalate the angular grid if only closure fails.

    Why.  The angular integrand of a PROAIM ray quadrature, F(direction) = integral of
    rho r^2 along the owned part of the ray, is continuous but not smooth: it has kinks
    where a ray starts or stops crossing an interatomic surface (for example the rim of
    the cup-shaped surface that wraps a small cation such as Li in LiH).  Equal-weight
    spherical point sets converge only algebraically for such integrands, so with the
    observed AIMAll cardinalities (1800/2700/4500 directions per atom) the total electron
    count can miss its target by ~1e-3 e for ionic molecules with diffuse anions, while
    every structural certificate (IAS coverage, ray classification, mesh misses, hard
    failures) passes.  Increasing the number of directions is then the correct remedy.

    What.  When the basin build fails *only* on electron-closure/domain terms with zero
    hard failures, the build is repeated with the per-atom direction counts multiplied by
    the factors in --qtaim-closure-angular-multipliers (default 2, then 4).  Every repeat
    is a complete, independent build (separate cache identity); the first one whose
    closure passes the production contract is returned.  Any other failure, or failure of
    the last rung, is re-raised unchanged.
    """
    history=[]
    try:
        basin,meta=_qtaim_build_ray_basin(field,mol,args,meshes,level=level,state_dir=state_dir)
        return basin,meta
    except RuntimeError as exc:
        # Drop the traceback: its frames hold every array of the failed build (quadrature
        # points, shells, ray backends) and would stay alive during the larger rebuild.
        first_exc=exc.with_traceback(None)
    _qtaim_release_memory_between_builds()
    multipliers=[int(x) for x in str(getattr(args,"qtaim_closure_angular_multipliers","2,4")).split(",") if str(x).strip()]
    if not bool(getattr(args,"qtaim_closure_angular_escalation",True)) or not multipliers:
        raise first_exc
    last_exc=first_exc
    for mult in multipliers:
        failure=dict(getattr(args,"_qtaim_last_contract_failure",None) or {})
        failed=set(failure.get("failed_contract_terms",[]) or [])
        if not failed or not failed.issubset(_QTAIM_CLOSURE_ONLY_TERMS) or int(failure.get("hard_failures",1))!=0:
            raise last_exc
        history.append({"multiplier_before":int(getattr(args,"_qtaim_closure_angular_multiplier",1) or 1),
                        "electron_error":failure.get("electron_error"),
                        "failed_contract_terms":sorted(failed)})
        log(f"QTAIM CLOSURE ANGULAR ESCALATION: electron error={float(failure.get('electron_error',float('nan'))):.3e} "
            f"(tol={float(failure.get('electron_tolerance',float('nan'))):.1e}) with zero hard failures; "
            f"rebuilding the basin with {mult}x the per-atom angular directions","WARN")
        args._qtaim_closure_angular_multiplier=int(mult)
        args._qtaim_last_contract_failure=None
        try:
            basin,meta=_qtaim_build_ray_basin(field,mol,args,meshes,level=level,state_dir=state_dir)
        except RuntimeError as exc:
            last_exc=exc.with_traceback(None)
            _qtaim_release_memory_between_builds()
            continue
        meta["closure_angular_escalation"]={"multiplier":int(mult),"history":history,
                                            "electron_number":meta.get("electron_number")}
        log(f"QTAIM CLOSURE ANGULAR ESCALATION: accepted with multiplier {mult}; "
            f"N={float(meta.get('electron_number',float('nan'))):.9f}","QTAIM")
        return basin,meta
    raise last_exc


def _qtaim_fixed_radial_structural_failures(meta):
    """Failed terms of the structural part of the fixed-resolution radial certificate of a
    ray stage: no hard, mesh-miss, interval, parity, endpoint or unclassified rays, path
    coverage, shell sanity, and valid angular and radial rules."""
    terms={
        "hard_failures_zero":int(meta.get("hard_failures",0))==0,
        "mesh_misses_zero":int(meta.get("mesh_misses",0))==0,
        "interval_contract_zero":int(meta.get("interval_contract_failures",0))==0,
        "parity_failures_zero":int(meta.get("parity_failures",0))==0,
        "endpoint_unresolved_zero":int(meta.get("endpoint_unresolved",0))==0,
        "ray_unclassified_zero":int(meta.get("ray_unclassified",0))==0,
        "ray_classification_structural":bool(meta.get("ray_classification_structural_pass",False)),
        "ias_path_coverage":bool(meta.get("ias_path_coverage_pass",False)),
        "ias_coverage_diagnostic":bool(meta.get("ias_coverage_diagnostic_pass",True)),
        "radial_shell_sanity":bool(meta.get("radial_shell_sanity_pass",True)),
        "angular_quadrature_contract":bool(meta.get("angular_quadrature_contract",{}).get("PASS",False)),
        "radial_rule_contract_zero":int(meta.get("radial_rule_contract_failures",0))==0,
    }
    return [k for k,v in terms.items() if not v]


def _qtaim_fixed_radial_structural_pass(meta):
    """True when _qtaim_fixed_radial_structural_failures(meta) is empty."""
    return not _qtaim_fixed_radial_structural_failures(meta)


def _qtaim_recount_ray_structure_after_recovery(meta, args):
    """Aggregate ray counters of a committed problem-atom recovery from its merged atom records.

    The commit copies the baseline meta (the recovered atoms replace their records), so its
    hard, interval, parity, mesh-miss and tail counters and the stage certificate still
    described the baseline: cubane def2-SVP recovered its three hard rays (C1, C3, C6) and
    was then rejected for "hard_failures=3".  Returns the old and new counters."""
    recs=list(meta.get("atom_records",[]) or [])
    before={k:int(meta.get(k,0) or 0) for k in ("hard_failures","endpoint_unresolved","parity_failures",
                                                  "mesh_misses","tail_failures","interval_contract_failures",
                                                  "problematic_rays")}
    if not recs:
        return {"before":before,"after":dict(before),"recounted":False}
    for k in ("hard_failures","endpoint_unresolved","parity_failures","mesh_misses","tail_failures",
              "interval_contract_failures","tail_extended_rays","tail_review_rays"):
        meta[k]=int(sum(int(r.get(k,0) or 0) for r in recs))
    meta["problematic_rays"]=int(sum(int(r.get("problem_rays",0) or 0) for r in recs))
    counts=dict(meta.get("ray_class_counts",{}) or {})
    total=int(meta.get("rays",0) or 0)
    classified=int(sum(int(v) for v in counts.values()))
    meta["ray_unclassified"]=int(max(0,total-classified))
    meta["ray_classification_pass"]=bool(meta["ray_unclassified"]==0 and classified==total)
    meta["ray_classification_structural_pass"]=bool(
        meta["ray_classification_pass"]
        and meta["hard_failures"]==0 and meta["parity_failures"]==0
        and meta["interval_contract_failures"]==0 and meta["mesh_misses"]==0
        and meta["tail_failures"]==0
    )
    # Same definition as the ray stage; the endpoint-audit counts stay those of the
    # baseline (conservative: mismatches of replaced atoms are still counted).
    meta["ias_coverage_diagnostic_pass"]=bool(
        meta["hard_failures"]==0 and meta["interval_contract_failures"]==0 and meta["mesh_misses"]==0
        and (not bool(meta.get("open_ray_endpoint_certification_authoritative",False))
             or (int(meta.get("endpoint_audit_unresolved_mismatches",0) or 0)==0
                 and int(meta.get("endpoint_audit_unresolved_diagnostic",0) or 0)==0))
    )
    meta["stage_scientific_certificate"]=_qtaim_ray_stage_scientific_certificate(meta,args)
    after={k:int(meta.get(k,0) or 0) for k in before}
    return {"before":before,"after":after,"recounted":True,
            "stage_certificate_pass":bool(meta["stage_scientific_certificate"].get("PASS",False))}


def _qtaim_recovery_recount_selftest(strict=True):
    """A committed recovery whose merged atom records carry no hard ray clears the baseline's
    hard and interval counters, the stage certificate and the radial structural certificate;
    one remaining hard ray keeps all three failed."""
    out={"schema":"qtaim-recovery-recount-selftest-v1"}
    try:
        a=SimpleNamespace(**{k:v for k,v in DEFAULTS.items()})
        recs=[{"atom_index":i,"hard_failures":0,"interval_contract_failures":0,"problem_rays":2,
               "ray_class_counts":{"SINGLE_CROSSING":10}} for i in range(3)]
        meta={"atom_records":recs,"hard_failures":3,"interval_contract_failures":3,"rays":30,
              "ray_class_counts":{"OPEN_NO_CROSSING":0,"SINGLE_CROSSING":30,"MULTI_CROSSING":0,"CAPTURED":0},
              "ray_classification_structural_pass":False,"electron_number":56.0,"electron_number_target":56.0,
              "electron_number_error":0.0,"electron_number_by_atom":{"0":20.0,"1":20.0,"2":16.0},
              "ias_coverage_diagnostic_pass":False,
              "ias_path_coverage_pass":True,"angular_quadrature_contract":{"PASS":True},
              "ias_geometry_certificate":{"PASS":True},"boundary_samples":100}
        r1=_qtaim_recount_ray_structure_after_recovery(meta,a)
        ok1=bool(r1["after"]["hard_failures"]==0 and r1["after"]["interval_contract_failures"]==0
                 and r1.get("stage_certificate_pass") and meta.get("ias_coverage_diagnostic_pass") is True
                 and _qtaim_fixed_radial_structural_pass(meta))
        recs[1]["hard_failures"]=1
        r2=_qtaim_recount_ray_structure_after_recovery(meta,a)
        ok2=bool(r2["after"]["hard_failures"]==1 and not r2.get("stage_certificate_pass")
                 and meta.get("ias_coverage_diagnostic_pass") is False
                 and "hard_failures_zero" in _qtaim_fixed_radial_structural_failures(meta)
                 and not _qtaim_fixed_radial_structural_pass(meta)
                 and not meta["ray_classification_structural_pass"])
        checks={"clean_recovery_clears_counters":ok1,"remaining_hard_ray_kept":ok2}
        out.update({"checks":checks,"status":"PASS" if all(checks.values()) else "FAIL"})
    except Exception as exc:
        out.update({"status":"FAIL","error":f"{type(exc).__name__}: {exc}"})
    if strict and out.get("status")!="PASS":
        raise RuntimeError(f"Recovery recount self-test failed: {out}")
    return out
