# CATRINA engine, part p34_basin_properties_and_2: Basin properties and QTAIM invariants | 2
# Executed by catrina/engine/core.py into the namespace of catrina.engine.core (original lines 46765-48851 of the single-file engine); not a module of its own. Edit it as part of core.
from __future__ import annotations

def _qtaim_ias_flux_preflight_screen(audit, args):
    """Evaluate a bounded necessary IAS flux screen without claiming full-surface proof.

    In strict production the default policy requires valid sampled gradient/normal metrics
    before launching the expensive basin-volume quadrature. A failed sample is sufficient to
    reject the current surface early; a passed sample is only a necessary condition and does
    not certify every triangle or replace the basin Laplacian invariant.
    """
    required=bool(getattr(args,"strict",False) and getattr(args,"qtaim_require_prevolume_ias_flux_screen",True))
    if str((audit or {}).get("status",""))=="NOT_APPLICABLE_ALL_LABEL_ROUTED":
        return {
            "schema":"qtaim-ias-sampled-zero-flux-preflight-screen-v1",
            "status":"PASS_SCREEN_NOT_APPLICABLE" if required else "DIAGNOSTIC_ONLY",
            "required_for_strict_production":required,
            "PASS":True if required else None,
            "audit_status":(audit or {}).get("status"),
            "metrics_scope":(audit or {}).get("metrics_scope"),
            "triangles_validated":0,"triangles_input":0,"full_surface_certified":False,
            "scope":"EVERY_SURFACE_LABEL_ROUTED",
            "acceptance_policy":"No ray is classified by a mesh triangle; the basin is judged by the electron closure and L(A) gates.",
        }
    metrics=dict((audit or {}).get("metrics",{}) or {})
    keys=("flux_rms","flux_p95","flux_max","flux_area")
    tolerances={
        "flux_rms":float(getattr(args,"ias_flux_rms_tol",5e-3)),
        "flux_p95":float(getattr(args,"ias_flux_p95_tol",2e-2)),
        "flux_max":float(getattr(args,"ias_flux_max_tol",5e-2)),
        "flux_area":float(getattr(args,"ias_flux_area_tol",1e-2)),
    }
    values={}; checks={}
    for key in keys:
        try:
            values[key]=float(metrics[key])
            checks[key]=bool(np.isfinite(values[key]) and np.isfinite(tolerances[key])
                             and tolerances[key]>=0.0 and values[key]<=tolerances[key])
        except Exception:
            values[key]=None; checks[key]=False
    completed=bool((audit or {}).get("status")=="COMPLETED"
                   and int((audit or {}).get("triangles_validated",0) or 0)>0
                   and int(metrics.get("triangles",0) or 0)>0)
    all_metrics_pass=bool(completed and all(checks.values()))
    # Robust branch.  The cosine |n.g|/|g| is ill-conditioned where |grad rho| -> 0: on the
    # seams where interatomic surfaces meet at ring/cage CPs (frequent in metal clusters and
    # around non-nuclear attractors) a flat facet straddling the crease can have any normal.
    # Those few facets dominate rms and max although they carry almost no flux.  The screen
    # then accepts the surface when the robust statistics pass: the p95 and the mean of the
    # cosine and an area fraction above the pointwise tolerance below
    # --ias-flux-bad-area-fraction-tol (0.5 %).  rms and max are not robust: a few facets on a
    # crease or on the ridge of a diverging path family (both measure-zero features of the
    # exact surface) decide them.  The gradient-weighted rms (normal flux / total gradient)
    # is reported alongside.  The basin integration is
    # still judged by the authoritative closure and L(A) gates.
    robust={}
    try:
        bad=float(metrics.get("flux_bad_area_fraction",float("nan")))
        gw=float(metrics.get("flux_grad_weighted_rms",float("nan")))
        bad_tol=float(getattr(args,"ias_flux_bad_area_fraction_tol",5e-3))
        robust={"flux_bad_area_fraction":bad,"flux_grad_weighted_rms":gw,"bad_area_fraction_tol":bad_tol,
                "PASS":bool(completed and checks.get("flux_p95") and checks.get("flux_area")
                            and np.isfinite(bad) and bad<=bad_tol)}
    except Exception as exc:
        robust={"PASS":False,"error":f"{type(exc).__name__}: {exc}"}
    robust_pass=bool((not all_metrics_pass) and bool(getattr(args,"ias_flux_robust_screen",True)) and robust.get("PASS"))
    screen_pass=bool(all_metrics_pass or robust_pass)
    return {
        "schema":"qtaim-ias-sampled-zero-flux-preflight-screen-v1",
        "status":(("PASS_SCREEN" if all_metrics_pass else "PASS_SCREEN_ROBUST" if robust_pass else "FAIL_SCREEN")
                  if required else "DIAGNOSTIC_ONLY"),
        "required_for_strict_production":required,
        "PASS":bool(screen_pass) if required else None,
        "robust_screen":robust,
        "audit_status":(audit or {}).get("status"),
        "metrics_scope":(audit or {}).get("metrics_scope","UNAVAILABLE"),
        "triangles_validated":int((audit or {}).get("triangles_validated",0) or 0),
        "triangles_input":int((audit or {}).get("triangles_input",0) or 0),
        "full_surface_certified":bool((audit or {}).get("zero_flux_full_surface_certified",False)),
        "values":values,
        "tolerances":tolerances,
        "checks":checks,
        "all_required_metrics_finite_and_within_tolerance":all_metrics_pass,
        "scope":"NECESSARY_SAMPLED_SCREEN_NOT_FULL_SURFACE_CERTIFICATE",
        "acceptance_policy":"A failed/unavailable sample rejects early in strict mode; a passing sample only permits continuing to the independent basin-property QC.",
    }


def _ias_surface_metrics_global_uncached(meshes, field_obj, args, *, compute_flux=True):
    """Vectorized IAS geometry and area-weighted zero-flux metrics.

    Mathematical definition is unchanged from the previous implementation:
    piecewise-linear triangle face normals, degree-2 symmetric triangle sampling,
    area-weighted flux statistics, and the same spacing/aspect/angle observables.

    The implementation is deliberately block-vectorized.  The previous kernel created
    one Python object per triangle/quadrature point and called scalar_value() separately
    for every triangle; that is both slow and memory-fragile at ~1e5 triangles.
    """
    envelope=float(getattr(args,'ias_envelope_rho_tol',0.0))
    block_size=max(
        256,
        int(getattr(args,'qtaim_ias_metrics_block_size',
                    getattr(args,'qtaim_property_block_size',4096)))
    )

    bary=np.asarray(((2/3,1/6,1/6),(1/6,2/3,1/6),(1/6,1/6,2/3)),float)
    total_area=0.0
    core_area=0.0
    tail_area=0.0
    max_edge=0.0
    min_edge=float("inf")
    max_aspect=0.0

    edge_vals=[]; edge_w=[]
    asp_vals=[]; asp_w=[]
    angle_vals=[]; angle_w=[]

    sliver_area=0.0
    core_flux_points=[]; core_flux_normals=[]; core_flux_weights=[]
    tail_flux_points=[]; tail_flux_normals=[]; tail_flux_weights=[]
    core_triangles=0; tail_triangles=0; triangles_total=0

    for m in meshes:
        V=np.asarray(m["vertices"],float)
        T=np.asarray(m["triangles"],np.int32)
        if V.ndim!=2 or V.shape[1]!=3 or T.ndim!=2 or T.shape[1]!=3 or len(T)==0:
            continue

        # One vectorized geometry pass for all triangles.
        P=V[T]  # (nt,3,3)
        p0=P[:,0]; p1=P[:,1]; p2=P[:,2]
        e01=np.linalg.norm(p1-p0,axis=1)
        e12=np.linalg.norm(p2-p1,axis=1)
        e20=np.linalg.norm(p0-p2,axis=1)
        emax=np.maximum.reduce((e01,e12,e20))
        emin=np.maximum(np.minimum.reduce((e01,e12,e20)),1e-15)
        aspect=emax/emin

        cr=np.cross(p1-p0,p2-p0)
        cn=np.linalg.norm(cr,axis=1)
        valid=(
            np.isfinite(emax) & np.isfinite(emin) &
            np.isfinite(aspect) & np.isfinite(cn) &
            (cn>1e-14)
        )
        if not np.any(valid):
            continue

        # Keep only geometrically valid triangles for all subsequent calculations.
        p0=p0[valid]; p1=p1[valid]; p2=p2[valid]
        emax=emax[valid]; emin=emin[valid]; aspect=aspect[valid]
        cr=cr[valid]; cn=cn[valid]
        area=0.5*cn
        n=cr/cn[:,None]
        c=(p0+p1+p2)/3.0

        nt=len(c)
        triangles_total += nt
        total_area += float(np.sum(area))

        # Scalar density classification is identical to the old implementation,
        # but evaluated in deterministic blocks instead of one point at a time.
        rho=np.empty(nt,float)
        for i0 in range(0,nt,block_size):
            i1=min(i0+block_size,nt)
            vals=np.asarray(field_obj.scalar_value(c[i0:i1]),float).reshape(-1)
            if len(vals)!=(i1-i0):
                raise QTAIMFieldContractError(
                    f"IAS scalar field cardinality violation: expected={i1-i0} got={len(vals)}"
                )
            rho[i0:i1]=vals

        core=np.isfinite(rho) & ((envelope<=0.0) | (rho>=envelope))
        tail=~core
        if np.any(core):
            core_area += float(np.sum(area[core]))
            max_edge=max(max_edge,float(np.max(emax[core])))
            min_edge=min(min_edge,float(np.min(emin[core])))
            max_aspect=max(max_aspect,float(np.max(aspect[core])))

            edge_vals.append(emax[core]); edge_w.append(area[core])
            asp_vals.append(aspect[core]); asp_w.append(area[core])

            # Triangle min angles can still be computed without constructing Python
            # lists of vectors. This is purely geometry and is cheap for LiH.

        if np.any(tail):
            tail_area += float(np.sum(area[tail]))

        # Flux points are exactly the original degree-2 symmetric rule.
        def _append_flux(mask, points_store, normals_store, weights_store):
            if not np.any(mask):
                return
            pp0=p0[mask]; pp1=p1[mask]; pp2=p2[mask]
            nn=n[mask]; aa=area[mask]
            q=np.concatenate((
                bary[0,0]*pp0+bary[0,1]*pp1+bary[0,2]*pp2,
                bary[1,0]*pp0+bary[1,1]*pp1+bary[1,2]*pp2,
                bary[2,0]*pp0+bary[2,1]*pp1+bary[2,2]*pp2,
            ),axis=0)
            nq=np.concatenate((nn,nn,nn),axis=0)
            wq=np.concatenate((aa/3.0,aa/3.0,aa/3.0),axis=0)
            points_store.append(q)
            normals_store.append(nq)
            weights_store.append(wq)

        if compute_flux:
            _append_flux(core,core_flux_points,core_flux_normals,core_flux_weights)
            _append_flux(tail,tail_flux_points,tail_flux_normals,tail_flux_weights)
        core_triangles += int(np.count_nonzero(core))
        tail_triangles += int(np.count_nonzero(tail))

        # Vectorized minimum-angle calculation.
        if np.any(core):
            pa=p0[core]; pb=p1[core]; pc=p2[core]
            ab=np.linalg.norm(pb-pa,axis=1)
            bc=np.linalg.norm(pc-pb,axis=1)
            ca=np.linalg.norm(pa-pc,axis=1)
            def _angle(op1,op2,opp):
                den=np.maximum(op1*op2,1e-30)
                cs=np.clip((op1*op1+op2*op2-opp*opp)/(2.0*den),-1.0,1.0)
                return np.degrees(np.arccos(cs))
            a0=_angle(ab,ca,bc)
            a1=_angle(ab,bc,ca)
            a2=_angle(bc,ca,ab)
            amin=np.minimum.reduce((a0,a1,a2))
            angle_vals.append(amin); angle_w.append(area[core])
            sliver_area += float(np.sum(
                area[core][
                    (aspect[core]>float(getattr(args,'ias_max_aspect',2.5))) |
                    (amin<float(getattr(args,'ias_min_triangle_angle_deg',18.0)))
                ]
            ))

    def _concat(parts):
        if not parts:
            return np.empty((0,),float)
        return np.concatenate(parts,axis=0)

    edge_vals_a=_concat(edge_vals); edge_w_a=_concat(edge_w)
    asp_vals_a=_concat(asp_vals); asp_w_a=_concat(asp_w)
    angle_vals_a=_concat(angle_vals); angle_w_a=_concat(angle_w)

    def flux_stats(points_parts,normals_parts,weights_parts):
        if not points_parts:
            return {"rms":float("nan"),"p95":float("nan"),"max":float("nan"),"area":float("nan")}
        C=_concat(points_parts).reshape((-1,3))
        N=_concat(normals_parts).reshape((-1,3))
        A=_concat(weights_parts)
        fvals=[]; rawv=[]; gnv=[]
        for i0 in range(0,len(C),block_size):
            i1=min(i0+block_size,len(C))
            _,G=field_obj.gradient_values(C[i0:i1])
            G=np.asarray(G,float)
            if G.shape!=(i1-i0,3):
                raise QTAIMFieldContractError(
                    f"IAS gradient field cardinality violation: expected={(i1-i0,3)} got={G.shape}"
                )
            gn=np.linalg.norm(G,axis=1)
            raw=np.abs(np.einsum("ij,ij->i",G,N[i0:i1],optimize=True))
            ff=np.divide(raw,np.maximum(gn,1e-18),out=np.zeros_like(raw),where=np.isfinite(gn))
            fvals.append(ff); rawv.append(raw); gnv.append(gn)
        f=np.concatenate(fvals,axis=0)
        raw_all=np.concatenate(rawv,axis=0); gn_all=np.concatenate(gnv,axis=0)
        den=max(float(np.sum(A)),1e-30)
        ftol=float(getattr(args,"ias_flux_max_tol",5e-2))
        return {
            "rms":float(np.sqrt(np.sum(A*f*f)/den)),
            "p95":float(_area_weighted_quantile_global(f,A,0.95)),
            "max":float(np.max(f)) if len(f) else float("nan"),
            "area":float(np.sum(A*f)/den),
            # Area fraction whose normal/gradient cosine exceeds the pointwise tolerance, and
            # the gradient-weighted rms sqrt(sum A (n.g)^2 / sum A |g|^2): it is the ratio of
            # the normal flux to the total gradient and is well defined where |grad rho| -> 0
            # (seams through RCPs/CCPs), where the cosine itself is ill-conditioned.
            "bad_area_fraction":float(np.sum(A[f>ftol])/den) if len(f) else float("nan"),
            "grad_weighted_rms":float(np.sqrt(np.sum(A*raw_all*raw_all)/max(float(np.sum(A*gn_all*gn_all)),1e-300))),
        }

    if compute_flux:
        cf=flux_stats(core_flux_points,core_flux_normals,core_flux_weights)
        tf=flux_stats(tail_flux_points,tail_flux_normals,tail_flux_weights)
    else:
        cf={"rms":float("nan"),"p95":float("nan"),"max":float("nan"),"area":float("nan")}
        tf={"rms":float("nan"),"p95":float("nan"),"max":float("nan"),"area":float("nan")}

    return {
        "surface_area":float(total_area),
        "core_area":float(core_area),
        "tail_area":float(tail_area),
        "tail_area_fraction":float(tail_area/max(total_area,1e-30)),
        "max_edge":float(max_edge),
        "min_edge":float(min_edge if np.isfinite(min_edge) else 0.0),
        "edge_p95":float(_area_weighted_quantile_global(edge_vals_a,edge_w_a,0.95)) if len(edge_vals_a) else float("inf"),
        "max_aspect":float(max_aspect),
        "aspect_p95":float(_area_weighted_quantile_global(asp_vals_a,asp_w_a,0.95)) if len(asp_vals_a) else float("inf"),
        "min_angle_p05":float(_area_weighted_quantile_global(angle_vals_a,angle_w_a,0.05)) if len(angle_vals_a) else 0.0,
        "sliver_area_fraction":float(sliver_area/max(core_area,1e-30)),
        "flux_rms":float(cf["rms"]),
        "flux_p95":float(cf["p95"]),
        "flux_max":float(cf["max"]),
        "flux_area":float(cf["area"]),
        "flux_bad_area_fraction":float(cf.get("bad_area_fraction",float("nan"))),
        "flux_grad_weighted_rms":float(cf.get("grad_weighted_rms",float("nan"))),
        "tail_flux_rms":float(tf["rms"]) if np.isfinite(tf["rms"]) else None,
        "tail_flux_p95":float(tf["p95"]) if np.isfinite(tf["p95"]) else None,
        "tail_flux_max":float(tf["max"]) if np.isfinite(tf["max"]) else None,
        "tail_flux_area":float(tf["area"]) if np.isfinite(tf["area"]) else None,
        "triangles":int(triangles_total),
        "core_triangles":int(core_triangles),
        "tail_triangles":int(tail_triangles),
        "normal_definition":"piecewise_linear_triangle_face_normal",
        "flux_surface_quadrature_order":2,
        "flux_quadrature_points_per_triangle":3,
        "envelope_rho_tol":envelope,
        "implementation":"block_vectorized",
        "block_size":int(block_size),
    }


def _qtaim_ias_metrics_cache_key(meshes, field_obj, args, *, compute_flux=True):
    """Cache key of the IAS quality metrics of a mesh collection."""
    state_fp=str(getattr(args,"_qtaim_active_state_fp","unknown-state"))
    mesh_fp=_qtaim_mesh_collection_fingerprint(meshes)
    cfg={
        "schema":QTAIM_IAS_METRICS_CACHE_SCHEMA,
        "script":SCRIPT_VERSION,
        "state_fp":state_fp,
        "mesh_fp":mesh_fp,
        "envelope":float(getattr(args,"ias_envelope_rho_tol",0.0)),
        "max_aspect":float(getattr(args,"ias_max_aspect",2.5)),
        "min_angle":float(getattr(args,"ias_min_triangle_angle_deg",18.0)),
        "surface_fit_neighbors":int(getattr(args,"ias_surface_fit_neighbors",24)),
        "surface_fit_radius":float(getattr(args,"ias_surface_fit_radius",0.75)),
        "normal_smoothing":float(getattr(args,"ias_surface_normal_smoothing",0.0)),
        "normal_model":"piecewise_linear_triangle_face_normal",
        "compute_flux":bool(compute_flux),
    }
    return _qtaim_cache_hash(cfg)


def _qtaim_ias_metrics_cache_load(args, cache_root, key):
    """Load cached IAS quality metrics."""
    if cache_root is None or not bool(getattr(args,"qtaim_ias_metrics_cache_persist",True)):
        return None
    d=cache_root/"ias_metrics"
    path=d/f"metrics_{key[:20]}.json"
    if not path.exists():
        _qtaim_cache_record(args,"miss",path=str(path))
        return None
    try:
        meta=json.loads(path.read_text(encoding="utf-8"))
        if meta.get("schema")!=QTAIM_IAS_METRICS_CACHE_SCHEMA or meta.get("cache_key")!=key:
            _qtaim_cache_record(args,"invalid",path=str(path),reason="schema_or_key")
            return None
        payload=meta.get("metrics")
        if not isinstance(payload,dict):
            _qtaim_cache_record(args,"invalid",path=str(path),reason="missing_metrics")
            return None
        _qtaim_cache_record(args,"hit",path=str(path))
        return payload
    except Exception as exc:
        _qtaim_cache_record(args,"invalid",path=str(path),reason=f"{type(exc).__name__}:{exc}")
        return None


def _qtaim_ias_metrics_cache_save(args, cache_root, key, metrics):
    """Save IAS quality metrics."""
    if cache_root is None or not bool(getattr(args,"qtaim_ias_metrics_cache_persist",True)):
        return
    d=cache_root/"ias_metrics"
    d.mkdir(parents=True,exist_ok=True)
    path=d/f"metrics_{key[:20]}.json"
    payload={"schema":QTAIM_IAS_METRICS_CACHE_SCHEMA,"cache_key":key,"metrics":metrics,
             "created_utc":datetime.now(timezone.utc).isoformat()}
    _qtaim_save_json_cache(path,payload,args)


def _ias_geometry_only_metrics(meshes, args):
    """Geometry-only IAS metrics for controllers with explicitly deferred field/flux diagnostics.

    This preserves the geometry-derived metric semantics needed by the one-shot controller,
    while avoiding any rho/gradient evaluations on the 1.7M-triangle mesh.
    """
    total_area=0.0
    edge_vals=[]; edge_w=[]
    asp_vals=[]; asp_w=[]
    angle_vals=[]; angle_w=[]
    triangles_total=0; zero_area_total=0
    min_edge=float("inf"); max_edge=0.0; max_aspect=0.0
    for m in meshes or []:
        V=np.asarray(m.get("vertices",[]),float)
        T=np.asarray(m.get("triangles",[]),np.int32)
        if V.ndim!=2 or V.shape[1]!=3 or T.ndim!=2 or T.shape[1]!=3 or len(T)==0:
            continue
        p0=V[T[:,0]]; p1=V[T[:,1]]; p2=V[T[:,2]]
        cr=np.cross(p1-p0,p2-p0)
        a2=np.linalg.norm(cr,axis=1)
        good=np.isfinite(a2) & (a2>1e-14)
        triangles_total += int(len(T))
        zero_area_total += int(np.count_nonzero(~good))
        if not np.any(good):
            continue
        area=0.5*a2[good]
        total_area += float(np.sum(area))
        e01=np.linalg.norm(p1[good]-p0[good],axis=1)
        e12=np.linalg.norm(p2[good]-p1[good],axis=1)
        e20=np.linalg.norm(p0[good]-p2[good],axis=1)
        em=np.maximum.reduce((e01,e12,e20))
        en=np.maximum(np.minimum.reduce((e01,e12,e20)),1e-15)
        asp=em/en
        max_edge=max(max_edge,float(np.max(em)))
        min_edge=min(min_edge,float(np.min(en)))
        max_aspect=max(max_aspect,float(np.max(asp)))
        edge_vals.append(em); edge_w.append(area)
        asp_vals.append(asp); asp_w.append(area)
        def _angle(op1,op2,opp):
            den=np.maximum(op1*op2,1e-30)
            cs=np.clip((op1*op1+op2*op2-opp*opp)/(2.0*den),-1.0,1.0)
            return np.degrees(np.arccos(cs))
        amin=np.minimum.reduce((
            _angle(e01,e20,e12), _angle(e01,e12,e20), _angle(e12,e20,e01)
        ))
        angle_vals.append(amin); angle_w.append(area)
    e=np.concatenate(edge_vals) if edge_vals else np.empty(0,float)
    ew=np.concatenate(edge_w) if edge_w else np.empty(0,float)
    a=np.concatenate(asp_vals) if asp_vals else np.empty(0,float)
    aw=np.concatenate(asp_w) if asp_w else np.empty(0,float)
    ang=np.concatenate(angle_vals) if angle_vals else np.empty(0,float)
    angw=np.concatenate(angle_w) if angle_w else np.empty(0,float)
    spacing=_ias_mesh_spacing_components(meshes or [])
    ast=spacing.get("angular",{}) if isinstance(spacing,dict) else {}
    inter=spacing.get("inter_ring",{}) if isinstance(spacing,dict) else {}
    return {
        "surface_area":float(total_area),
        "core_area":float("nan"), "tail_area":float("nan"), "tail_area_fraction":float("nan"),
        "max_edge":float(max_edge), "min_edge":float(min_edge if np.isfinite(min_edge) else 0.0),
        "edge_p95":float(_area_weighted_quantile_global(e,ew,0.95)) if len(e) else float("inf"),
        "max_aspect":float(max_aspect),
        "aspect_p95":float(_area_weighted_quantile_global(a,aw,0.95)) if len(a) else float("inf"),
        "min_angle_p05":float(_area_weighted_quantile_global(ang,angw,0.05)) if len(ang) else 0.0,
        "sliver_area_fraction":float("nan"),
        "flux_rms":float("nan"), "flux_p95":float("nan"), "flux_max":float("nan"), "flux_area":float("nan"),
        "tail_flux_rms":None, "tail_flux_p95":None, "tail_flux_max":None, "tail_flux_area":None,
        "triangles":triangles_total, "core_triangles":0, "tail_triangles":0,
        "normal_definition":"piecewise_linear_triangle_face_normal",
        "flux_surface_quadrature_order":2, "flux_quadrature_points_per_triangle":3,
        "envelope_rho_tol":float(getattr(args,"ias_envelope_rho_tol",0.0)),
        "implementation":"geometry_only_no_field_eval",
        "block_size":0, "flux_deferred":True,
        "angular_spacing_p95":float(ast.get("p95",np.inf)),
        "angular_spacing_max":float(ast.get("max",np.inf)),
        "inter_ring_spacing_max":float(inter.get("max",np.inf)),
        "deferred_density_classification":True,
    }

def _ias_surface_metrics_global(meshes, field_obj, args, *, compute_flux=True):
    """Cached IAS metric wrapper with batched field evaluation in the uncached kernel.

    The geometry/normal definition is unchanged.  Only deterministic reuse and batching
    of rho/gradient evaluations are added so repeated QC calls do not re-evaluate the same
    surface.  A cache hit is scientifically exact for the same state+mesh+metric contract.
    """
    root=_qtaim_persistent_cache_root(args)
    key=_qtaim_ias_metrics_cache_key(meshes,field_obj,args,compute_flux=compute_flux)
    mem=getattr(args,"_qtaim_ias_metrics_memcache",None)
    if not isinstance(mem,dict):
        mem={}; args._qtaim_ias_metrics_memcache=mem
    if key in mem:
        _qtaim_cache_record(args,"hit",path="<memory>")
        return dict(mem[key])
    cached=_qtaim_ias_metrics_cache_load(args,root,key)
    if cached is not None:
        mem[key]=dict(cached)
        return dict(cached)
    try:
        tri_count=int(sum(len(np.asarray(m.get("triangles",[]))) for m in meshes))
        metric_block=int(getattr(args,"qtaim_ias_metrics_block_size",
                                 getattr(args,"qtaim_property_block_size",4096)))
        est_flux_points=3*tri_count
        est_peak_mb=(2.0*metric_block*3*8*8)/(1024.0*1024.0)
        log(
            f"IAS metrics vectorized: triangles={tri_count} quadrature_points={est_flux_points if compute_flux else 0} "
            f"block={metric_block} nominal_gradient_block_memory~{est_peak_mb if compute_flux else 0.0:.1f}MB "
            f"flux={'ON' if compute_flux else 'DEFERRED'}",
            "RESOURCE"
        )
    except Exception:
        pass
    result=_ias_surface_metrics_global_uncached(meshes,field_obj,args,compute_flux=compute_flux)
    mem[key]=dict(result)
    _qtaim_ias_metrics_cache_save(args,root,key,result)
    return result

def _mesh_vertex_normals(mesh):
    """Compute vertex normals with the exact legacy definition, vectorized.

    The previous implementation normalized each triangle normal and then added
    that unit normal to each of its three vertices in a Python loop.  That is
    O(N_triangle) Python work and became the dominant cost at ~1e5 triangles.
    This implementation performs exactly the same unit-face-normal accumulation
    with NumPy scatter-add, preserving the numerical definition while removing
    the Python loop.
    """
    V=np.asarray(mesh["vertices"],float)
    T=np.asarray(mesh["triangles"],np.int32)
    N=np.zeros_like(V)
    if T.size==0:
        return N
    p0=V[T[:,0]]
    p1=V[T[:,1]]
    p2=V[T[:,2]]
    cr=np.cross(p1-p0,p2-p0)
    cn=np.linalg.norm(cr,axis=1)
    good=cn>1e-15
    if np.any(good):
        fn=cr[good]/cn[good,None]
        tg=T[good]
        np.add.at(N,tg[:,0],fn)
        np.add.at(N,tg[:,1],fn)
        np.add.at(N,tg[:,2],fn)
    nrm=np.linalg.norm(N,axis=1)
    goodv=nrm>1e-15
    N[goodv]/=nrm[goodv,None]
    return N


def _mesh_surface_samples(mesh, include_vertices=True):
    """Points and normals on an IAS mesh: vertices, triangle centroids and edge midpoints."""
    V=np.asarray(mesh["vertices"],float); T=np.asarray(mesh["triangles"],np.int32)
    pts=[]; norms=[]
    if include_vertices and len(V):
        Nv=_mesh_vertex_normals(mesh); good=np.linalg.norm(Nv,axis=1)>1e-15
        pts.extend(V[good].tolist()); norms.extend(Nv[good].tolist())
    seen_edges=set()
    for t in T:
        p0,p1,p2=V[t[0]],V[t[1]],V[t[2]]; cr=np.cross(p1-p0,p2-p0); cn=np.linalg.norm(cr)
        if cn<=1e-15: continue
        n=cr/cn
        c=(p0+p1+p2)/3.0; pts.append(c.tolist()); norms.append(n.tolist())
        for a,b in ((int(t[0]),int(t[1])),(int(t[1]),int(t[2])),(int(t[2]),int(t[0]))):
            e=tuple(sorted((a,b)))
            if e in seen_edges: continue
            seen_edges.add(e); pts.append(((V[a]+V[b])*0.5).tolist()); norms.append(n.tolist())
    if not pts: return np.empty((0,3)),np.empty((0,3))
    return np.asarray(pts,float),np.asarray(norms,float)


def _ias_surface_identity_thresholds(args, resolution_scale=None):
    """Scale identity tolerances to the current IAS discretization.

    Consecutive meshes are compared while the coarse representation can still be
    substantially larger than the final target spacing.  Use the final target as a
    floor and a bounded fraction of the current/coarse edge scale as an adaptive
    tolerance, capped by the historical absolute limits.
    """
    spacing=max(float(getattr(args,"ias_target_spacing",0.35)),1e-12)
    base_rms=float(getattr(args,"ias_surface_identity_scale_rms",0.25))*spacing
    base_haus=float(getattr(args,"ias_surface_identity_scale_hausdorff",0.75))*spacing
    rms_cap=float(getattr(args,"ias_surface_identity_rms_tol",0.15))
    haus_cap=float(getattr(args,"ias_surface_identity_hausdorff_tol",0.35))
    if resolution_scale is not None and np.isfinite(resolution_scale) and resolution_scale>0:
        rms=min(rms_cap,max(base_rms,0.25*float(resolution_scale)))
        haus=min(haus_cap,max(base_haus,0.50*float(resolution_scale)))
    else:
        rms=min(rms_cap,base_rms)
        haus=min(haus_cap,base_haus)
    return float(rms),float(haus)


def _surface_identity_metrics(old_meshes,new_meshes):
    """Compare IAS surfaces by geometry plus true mesh-topology invariants.

    Conforming edge refinement changes V/E/F counts while preserving the physical
    surface. The topology test therefore compares Euler characteristic, boundary
    edge count and non-manifold edge count per atom pair instead of raw counts.
    """
    if not old_meshes or not new_meshes:
        return {"hausdorff_max":float("inf"),"rms":float("inf"),"vertex_displacement_max":float("inf"),"normal_angle_max_deg":float("inf"),"normal_angle_rms_deg":float("inf"),"area_rel_change":float("inf"),"component_pair_set_changed":True,"topology_identity_pass":False}
    old_by={tuple(map(int,m["pair"])):m for m in old_meshes}; new_by={tuple(map(int,m["pair"])):m for m in new_meshes}
    if set(old_by)!=set(new_by):
        return {"hausdorff_max":float("inf"),"rms":float("inf"),"vertex_displacement_max":float("inf"),"normal_angle_max_deg":float("inf"),"normal_angle_rms_deg":float("inf"),"area_rel_change":float("inf"),"component_pair_set_changed":True,"topology_identity_pass":False}
    ds=[]; ang=[]; old_area=new_area=0.0; topo_ok=True; topo_records={}
    for pair in old_by:
        om=old_by[pair]; nm=new_by[pair]
        op,nop=_mesh_surface_samples(om); np_,nnp=_mesh_surface_samples(nm)
        if len(op)==0 or len(np_)==0: topo_ok=False; continue
        do,_=cKDTree(op).query(np_,k=1); dn,_=cKDTree(np_).query(op,k=1); ds.extend(np.r_[do,dn].tolist())
        _,idx=cKDTree(op).query(np_,k=1); dots=np.abs(np.sum(nnp*nop[np.asarray(idx)],axis=1)); dots=np.clip(dots,-1,1); ang.extend(np.degrees(np.arccos(dots)).tolist())
        for mesh,is_old in ((om,True),(nm,False)):
            V=np.asarray(mesh["vertices"],float); T=np.asarray(mesh["triangles"],np.int32); a=0.0
            for t in T:
                a+=0.5*float(np.linalg.norm(np.cross(V[t[1]]-V[t[0]],V[t[2]]-V[t[0]])))
            if is_old: old_area+=a
            else: new_area+=a
        ts_old=_ias_mesh_topology_signature(om); ts_new=_ias_mesh_topology_signature(nm)
        # Conforming refinement preserves chi/boundary/non-manifold structure; V/E/F may change.
        same=(ts_old.get('euler_characteristic')==ts_new.get('euler_characteristic') and
              ts_old.get('boundary_components')==ts_new.get('boundary_components') and
              ts_old.get('connected_components')==ts_new.get('connected_components') and
              ts_old.get('nonmanifold_edges')==ts_new.get('nonmanifold_edges'))
        topo_records[str(pair)]={'old':ts_old,'new':ts_new,'pass':bool(same)}
        topo_ok &= bool(same)
    d=np.asarray(ds,float); a=np.asarray(ang,float); rel=abs(new_area-old_area)/max(abs(new_area),1e-30)
    return {"hausdorff_max":float(np.max(d)) if len(d) else float("inf"),
            "rms":float(np.sqrt(np.mean(d*d))) if len(d) else float("inf"),
            "vertex_displacement_max":float(np.max(d)) if len(d) else float("inf"),
            "normal_angle_max_deg":float(np.max(a)) if len(a) else float("inf"),
            "normal_angle_rms_deg":float(np.sqrt(np.mean(a*a))) if len(a) else float("inf"),
            "area_rel_change":float(rel),"component_pair_set_changed":False,
            "topology_identity_pass":bool(topo_ok),"topology_records":topo_records}


def _qtaim_write_canonical_compact_ias_geometry_certificate(
    state_dir, state_fp, final_meshes, metrics, topo_qc, basin_side_qc,
    *, spacing_pass, path_coverage_pass, spacing_target, spacing_limit, args
):
    """Persist the exact geometry decision made by the Auto one-shot IAS producer.

    Producer and consumer must share one authoritative representation of the
    compact IAS geometry contract.  This record deliberately contains no new
    numerical calculation: every scientific value is taken from the already
    accepted one-shot construction.
    """
    root=Path(state_dir)
    root.mkdir(parents=True,exist_ok=True)
    mesh_path=root/"ias_mesh.npz"
    vertices=int(sum(len(np.asarray(m.get("vertices",[]))) for m in (final_meshes or [])))
    triangles=int(sum(len(np.asarray(m.get("triangles",[]))) for m in (final_meshes or [])))
    flux_gate_enabled=bool(getattr(args,"qtaim_production_require_triangle_flux_qc",False))
    topology_pass=bool(isinstance(topo_qc,dict) and topo_qc.get("PASS",False))
    basin_pass=bool(isinstance(basin_side_qc,dict) and basin_side_qc.get("PASS",False))
    basin_deferred=bool(
        isinstance(basin_side_qc,dict)
        and str(basin_side_qc.get("status","")).upper()=="DEFERRED_TO_PRODUCTION_RAY_STAGE"
    )
    basin_gate_pass=bool(basin_pass or basin_deferred)
    mesh_identity_pass=bool(mesh_path.exists() and vertices>0 and triangles>0)
    geometry_ready=bool(
        mesh_identity_pass and bool(spacing_pass) and topology_pass
        and bool(path_coverage_pass) and basin_gate_pass
    )
    surface_qc=bool(
        geometry_ready and (
            not flux_gate_enabled or (
                np.isfinite(float(metrics.get("flux_rms",np.inf))) and
                np.isfinite(float(metrics.get("flux_p95",np.inf))) and
                np.isfinite(float(metrics.get("flux_area",np.inf))) and
                float(metrics.get("flux_rms",np.inf))<=float(args.ias_flux_rms_tol) and
                float(metrics.get("flux_p95",np.inf))<=float(args.ias_flux_p95_tol) and
                float(metrics.get("flux_area",np.inf))<=float(args.ias_flux_area_tol)
            )
        )
    )
    cert={
        "schema":"qtaim-ias-production-geometry-certificate-v2",
        "state_fingerprint":str(state_fp),
        "script_version":str(SCRIPT_VERSION),
        "script_sha256":_script_sha256(),
        "ias_geometry_contract_revision":IAS_GEOMETRY_CONTRACT_REVISION,
        "ias_adaptive_refinement_revision":QTAIM_IAS_ADAPTIVE_REFINEMENT_REVISION,
        "convergence_mode":"one_shot_proaim_ias_observable_adaptive_spacing",
        "certificate_scope":"IAS_GEOMETRY_PATH_COVERAGE_ONLY_NOT_FULL_ZERO_FLUX",
        "zero_flux_status":"NOT_MEASURED_BY_GEOMETRY_CERTIFICATE",
        "zero_flux_full_surface_certified":False,
        "prevolume_zero_flux_sample_required":bool(getattr(args,"qtaim_require_prevolume_ias_flux_screen",True)),
        "prevolume_zero_flux_sample_measured":False,
        "production_geometry_ready_scope":"IAS_GEOMETRY_AND_PATH_COVERAGE_ONLY_PREVOLUME_FLUX_GATE_REMAINS_SEPARATE",
        "compact_small_system":True,
        "mesh_path":str(mesh_path.resolve()) if mesh_path.exists() else None,
        "mesh_sha256":sha256_file(mesh_path) if mesh_path.exists() else None,
        "vertices":vertices,
        "triangles":triangles,
        "pair_set":[list(map(int,m.get("pair",()))) for m in (final_meshes or [])],
        "spacing_target":float(spacing_target),
        "spacing_limit":float(spacing_limit),
        "edge_p95":float(metrics.get("edge_p95",np.inf)),
        "edge_max":float(metrics.get("max_edge",np.inf)),
        "spacing_pass":bool(spacing_pass),
        "spacing_authority_mode":(
            "AIMALL_OBSERVABLE_PROAIM_FAMILY_AND_MEASURED_MAX_SPACING"
            if bool(getattr(args,"qtaim_aimall_observable_fixed_ias_path_count",True))
            and bool(getattr(args,"qtaim_aimall_observable_fidelity",True))
            else "INTERNAL_MAX_EDGE"
        ),
        "observable_spacing_limit_role":(
            "MEASURED_MAX_SPACING_GATE_WITH_10_PERCENT_ALLOWANCE"
            if bool(getattr(args,"qtaim_aimall_observable_fixed_ias_path_count",True))
            and bool(getattr(args,"qtaim_aimall_observable_fidelity",True))
            else "NOT_APPLICABLE"
        ),
        "observable_geometry_control_pass":bool(metrics.get("observable_geometry_control_pass", metrics.get("observable_geometric_pass",False))),
        "internal_spacing_qc_pass":bool(metrics.get("internal_spacing_qc_pass", spacing_pass)),
        "observable_spacing_pass":bool(metrics.get("observable_spacing_pass", spacing_pass)),
        "path_coverage_pass":bool(path_coverage_pass),
        "topology_qc":dict(topo_qc) if isinstance(topo_qc,dict) else {"PASS":False},
        "topology_pass":topology_pass,
        "basin_side_qc":dict(basin_side_qc) if isinstance(basin_side_qc,dict) else {"PASS":False},
        "basin_side_pass":basin_pass,
        "basin_side_deferred":basin_deferred,
        "mesh_identity_pass":mesh_identity_pass,
        "triangle_flux":{
            "role":"EXPLICIT_PRODUCTION_GATE" if flux_gate_enabled else "DIAGNOSTIC_ONLY",
            "flux_gate_enabled":flux_gate_enabled,
            "flux_rms":float(metrics.get("flux_rms",np.inf)),
            "flux_p95":float(metrics.get("flux_p95",np.inf)),
            "flux_area":float(metrics.get("flux_area",np.inf)),
        },
        "fast_proaim_geometry_ready":geometry_ready,
        "surface_qc_pass":surface_qc,
        "production_geometry_ready":geometry_ready if not flux_gate_enabled else surface_qc,
        "authority_basis":(
            "ONE_SHOT_IAS_OBSERVABLE_FAMILY_AND_MEASURED_SPACING_PLUS_TOPOLOGY_PLUS_PATH_COVERAGE_PLUS_PRODUCTION_RAY_STAGE"
            if bool(getattr(args,"qtaim_aimall_observable_fixed_ias_path_count",True))
            and bool(getattr(args,"qtaim_aimall_observable_fidelity",True))
            else "ONE_SHOT_IAS_HARD_SPACING_PLUS_TOPOLOGY_PLUS_PATH_COVERAGE_PLUS_PRODUCTION_RAY_STAGE"
        ),
        "no_recalculation":True,
    }
    _atomic_write_json(root/"ias_production_geometry_certificate.json",cert)
    return cert

def _qtaim_load_canonical_compact_ias_geometry_certificate(args, state_dir, *,
                                                            state_fp, mesh_path=None):
    """Load and fail-closed validate the Auto one-shot IAS geometry producer contract."""
    root=Path(state_dir)
    path=root/"ias_production_geometry_certificate.json"
    if not path.exists():
        return None, "MISSING_CANONICAL_IAS_GEOMETRY_CERTIFICATE"
    try:
        cert=json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        return None, f"UNREADABLE_CANONICAL_IAS_GEOMETRY_CERTIFICATE:{type(exc).__name__}"
    failures=[]
    if cert.get("schema")!="qtaim-ias-production-geometry-certificate-v2":
        failures.append("schema")
    if cert.get("script_version")!=str(SCRIPT_VERSION):
        failures.append("script_version")
    stored_script_sha = str(cert.get("script_sha256") or "")
    current_script_sha = _script_sha256()
    script_sha_stale = bool(stored_script_sha and current_script_sha and stored_script_sha != current_script_sha)
    # The script hash is provenance, not a scientific identity of the IAS mesh.
    # Geometry compatibility is established independently by script_version,
    # state_fingerprint, convergence mode, persisted mesh hash/counts and the
    # one-shot geometry gates below. A release that changes IAS science must bump
    # the script version/geometry contract and therefore cannot enter this path.
    if cert.get("state_fingerprint")!=str(state_fp):
        failures.append("state_fingerprint")
    if cert.get("ias_geometry_contract_revision") not in (None, IAS_GEOMETRY_CONTRACT_REVISION):
        failures.append("ias_geometry_contract_revision")
    if cert.get("ias_adaptive_refinement_revision") not in (None, QTAIM_IAS_ADAPTIVE_REFINEMENT_REVISION):
        failures.append("ias_adaptive_refinement_revision")
    if cert.get("convergence_mode")!="one_shot_proaim_ias_observable_adaptive_spacing":
        failures.append("convergence_mode")
    mp=Path(mesh_path) if mesh_path is not None else root/"ias_mesh.npz"
    if not mp.exists():
        failures.append("mesh_missing")
    else:
        stored_hash=str(cert.get("mesh_sha256") or "")
        if not stored_hash or stored_hash!=sha256_file(mp):
            failures.append("mesh_sha256")
        try:
            meshes=_ias_load_mesh_file(mp)
            v=int(sum(len(np.asarray(m.get("vertices",[]))) for m in meshes))
            t=int(sum(len(np.asarray(m.get("triangles",[]))) for m in meshes))
            if v!=int(cert.get("vertices",-1)):
                failures.append("vertex_count")
            if t!=int(cert.get("triangles",-1)):
                failures.append("triangle_count")
            pairs=[list(map(int,m.get("pair",()))) for m in meshes]
            if pairs!=list(cert.get("pair_set",[])):
                failures.append("pair_set")
        except Exception as exc:
            failures.append(f"mesh_read:{type(exc).__name__}")
    spacing_pass=bool(cert.get("spacing_pass",False))
    spacing_authority_mode=str(cert.get("spacing_authority_mode",""))
    internal_spacing_qc_pass=bool(cert.get("internal_spacing_qc_pass",False))
    observable_spacing_pass=bool(cert.get("observable_spacing_pass",False))
    topo_pass=bool(cert.get("topology_pass",False))
    basin_pass=bool(cert.get("basin_side_pass",False))
    basin_deferred=bool(cert.get("basin_side_deferred",False))
    coverage_pass=bool(cert.get("path_coverage_pass",False))
    geometry_ready=bool(cert.get("fast_proaim_geometry_ready",False))
    scientific_failures = [f for f in failures if f != "script_sha256"]
    expected_geometry=bool(
        not scientific_failures and spacing_pass and topo_pass
        and (basin_pass or basin_deferred) and coverage_pass
    )
    if geometry_ready!=expected_geometry:
        failures.append("geometry_ready_consistency")
    flux_gate_enabled=bool(cert.get("triangle_flux",{}).get("flux_gate_enabled",False))
    surface_qc=bool(cert.get("surface_qc_pass",False))
    if surface_qc != bool(
        expected_geometry and (
            not flux_gate_enabled or (
                np.isfinite(float(cert.get("triangle_flux",{}).get("flux_rms",np.inf))) and
                np.isfinite(float(cert.get("triangle_flux",{}).get("flux_p95",np.inf))) and
                np.isfinite(float(cert.get("triangle_flux",{}).get("flux_area",np.inf))) and
                float(cert.get("triangle_flux",{}).get("flux_rms",np.inf))<=float(args.ias_flux_rms_tol) and
                float(cert.get("triangle_flux",{}).get("flux_p95",np.inf))<=float(args.ias_flux_p95_tol) and
                float(cert.get("triangle_flux",{}).get("flux_area",np.inf))<=float(args.ias_flux_area_tol)
            )
        )
    ):
        failures.append("surface_qc_consistency")
    if script_sha_stale and not scientific_failures:
        # Safe provenance-only migration: the persisted IAS mesh and all geometry
        # gates have already validated. Do not rebuild IAS or recompute any field.
        cert["script_sha256"] = current_script_sha
        cert["provenance_rebased_from_script_sha256"] = stored_script_sha
        cert["provenance_rebased_without_geometry_recalculation"] = True
        _atomic_write_json(path, cert)
        failures = [f for f in failures if f != "script_sha256"]
    if failures:
        return None, "INCONSISTENT_CANONICAL_IAS_GEOMETRY_CERTIFICATE:" + ",".join(failures)
    return cert, None

def _qtaim_production_ias_surface_flux_certificate(args, state_dir, *, basin_meta=None):
    """Cheap production IAS certificate with a canonical compact one-shot producer/consumer contract.

    Compact one-shot IAS geometry is accepted only from the certificate emitted by
    the one-shot constructor. General adaptive IAS states retain the legacy
    final_metrics consumer. No field-gradient re-evaluation occurs here.
    """
    root=Path(state_dir)
    conv_path=root/"ias_mesh_convergence.json"
    mesh_path=root/"ias_mesh.npz"
    failures=[]
    try:
        data=json.loads(conv_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return {
            "schema":"qtaim-production-ias-surface-flux-certificate-v1",
            "surface_source":"ias_construction_certificate",
            "PASS":False,"status":"FAIL",
            "failures":[f"missing_or_unreadable_ias_mesh_convergence:{type(exc).__name__}"],
            "exhaustive_triangle_gradient_recheck":False,
            "recalculation_required":False,
        }
    payload={
        "schema":"qtaim-production-ias-surface-flux-certificate-v1",
        "surface_source":"ias_construction_certificate",
        "certificate_scope":"IAS_GEOMETRY_PATH_COVERAGE_ONLY_NOT_FULL_ZERO_FLUX",
        "geometry_pass":False,
        "zero_flux_status":"NOT_MEASURED_BY_GEOMETRY_CERTIFICATE",
        "zero_flux_full_surface_certified":False,
        "exhaustive_triangle_gradient_recheck":False,
        "state_dir":str(root.resolve()),
        "mesh_path":str(mesh_path.resolve()) if mesh_path.exists() else None,
        "mesh_sha256":sha256_file(mesh_path) if mesh_path.exists() else None,
        "checkpoint":{
            "converged":bool(data.get("converged",False)),
            "final_iteration":data.get("final_iteration"),
            "script_version":data.get("script_version"),
        },
    }
    compact_oneshot = str(data.get("convergence_mode",""))=="one_shot_proaim_ias_observable_adaptive_spacing"
    if compact_oneshot:
        state_fp=str(data.get("state_fingerprint",""))
        cert,err=_qtaim_load_canonical_compact_ias_geometry_certificate(
            args,state_dir,state_fp=state_fp,mesh_path=mesh_path
        )
        if cert is None:
            payload.update({
                "PASS":False,"status":"FAIL",
                "failures":[err or "CANONICAL_IAS_GEOMETRY_CERTIFICATE_INVALID"],
                "authority_basis":"CANONICAL_ONE_SHOT_IAS_GEOMETRY_CERTIFICATE",
                "recalculation_required":False,
                "canonical_geometry_certificate":None,
            })
            _atomic_write_json(root/"flux_validation.json",payload)
            _atomic_write_json(root/"production_surface_flux_certificate.json",payload)
            return payload
        payload["canonical_geometry_certificate"]=cert
        payload["final_metrics_summary"]={
            "vertices":int(cert["vertices"]),
            "triangles":int(cert["triangles"]),
            "max_edge":float(cert["edge_max"]),
            "edge_p95":float(cert["edge_p95"]),
            "spacing_pass":bool(cert["spacing_pass"]),
            "topology_pass":bool(cert["topology_pass"]),
            "path_coverage_pass":bool(cert["path_coverage_pass"]),
            "basin_side_pass":bool(cert["basin_side_pass"]),
            "surface_identity_pass":True,
            "surface_qc_pass":bool(cert["surface_qc_pass"]),
            "fast_proaim_geometry_ready":bool(cert["fast_proaim_geometry_ready"]),
            "production_geometry_ready":bool(cert["production_geometry_ready"]),
            "flux_rms":float(cert["triangle_flux"]["flux_rms"]),
            "flux_p95":float(cert["triangle_flux"]["flux_p95"]),
            "flux_area":float(cert["triangle_flux"]["flux_area"]),
        }
        payload["triangle_flux_role"]=str(cert["triangle_flux"]["role"])
        payload["geometry_pass"]=bool(cert.get("production_geometry_ready",False))
        payload["certificate_scope"]="IAS_GEOMETRY_PATH_COVERAGE_ONLY_NOT_FULL_ZERO_FLUX"
        payload["zero_flux_status"]="NOT_MEASURED_BY_GEOMETRY_CERTIFICATE"
        payload["zero_flux_full_surface_certified"]=False
        payload["low_density_envelope_role"]="DIAGNOSTIC_ONLY_NOT_A_SURFACE_FAILURE_GATE"
        payload["ias_envelope_rho_tol"]=float(getattr(args,"ias_envelope_rho_tol",0.0))
        payload["PASS"]=bool(cert["production_geometry_ready"])
        payload["status"]="PASS" if payload["PASS"] else "FAIL"
        payload["failures"]=[] if payload["PASS"] else ["canonical_one_shot_ias_geometry_not_ready"]
        payload["authority_basis"]=str(cert["authority_basis"])
        payload["recalculation_required"]=False
        _atomic_write_json(root/"flux_validation.json",payload)
        _atomic_write_json(root/"production_surface_flux_certificate.json",payload)
        log(
            "QTAIM CANONICAL IAS GEOMETRY CERTIFICATE CONSUMED: "
            f"mode=one_shot pair_count={len(cert.get('pair_set',[]))} "
            f"vertices={cert['vertices']} triangles={cert['triangles']} "
            f"spacing={cert['spacing_pass']} topology={cert['topology_pass']} "
            f"path_coverage={cert['path_coverage_pass']} basin_side={cert['basin_side_pass']} "
            f"flux_role={cert['triangle_flux']['role']} "
            f"fastProaim={cert['fast_proaim_geometry_ready']} "
            f"production_ready={cert['production_geometry_ready']}",
            "QTAIM" if payload["PASS"] else "ERROR"
        )
        return payload

    # General adaptive IAS compatibility branch. This path is not used by the
    # compact LiH/H2 one-shot controller, so preserve its existing semantics.
    final_metrics=dict(data.get("final_metrics",{}) or {})
    basin_side=dict(data.get("basin_side_qc",{}) or {})
    gates=dict(final_metrics.get("ias_surface_gate_breakdown",{}) or {})
    identity=dict(final_metrics.get("surface_identity",{}) or {})
    payload["final_metrics_summary"]={
        "vertices":int(final_metrics.get("vertices",0) or 0),
        "triangles":int(final_metrics.get("triangles",0) or 0),
        "max_edge":final_metrics.get("max_edge"),
        "edge_p95":final_metrics.get("edge_p95"),
        "angular_separation_ratio":gates.get("angular_separation_ratio",final_metrics.get("angular_separation_ratio")),
        "flux_rms":final_metrics.get("flux_rms"),
        "flux_p95":final_metrics.get("flux_p95"),
        "flux_area":final_metrics.get("flux_area"),
        "surface_identity_pass":bool(final_metrics.get("surface_identity_pass",False)),
        "surface_qc_pass":bool(final_metrics.get("surface_qc_pass",False)),
        "fast_proaim_geometry_ready":bool(final_metrics.get("fast_proaim_geometry_ready",False)),
        "gate_breakdown":gates,
        "identity_summary":identity,
        "basin_side_pass":bool(basin_side.get("PASS",False)),
    }
    if not bool(data.get("converged",False)):
        failures.append("ias_mesh_not_published_as_converged")
    if not mesh_path.exists():
        failures.append("final_ias_mesh_missing")
    if not bool(final_metrics.get("surface_qc_pass",False)) and not bool(final_metrics.get("fast_proaim_geometry_ready",False)):
        failures.append("final_ias_surface_geometry_qc_not_ready")
    if not bool(basin_side.get("PASS",False)):
        failures.append("independent_basin_side_certificate_not_pass")
    if bool(getattr(args,"qtaim_production_require_triangle_flux_qc",False)):
        for key in ("flux_rms","flux_p95","flux_area"):
            if not np.isfinite(float(final_metrics.get(key,np.inf))) or float(final_metrics.get(key,np.inf))>float(getattr(args, {
                "flux_rms":"ias_flux_rms_tol", "flux_p95":"ias_flux_p95_tol", "flux_area":"ias_flux_area_tol"
            }[key])):
                failures.append(f"{key}_gate_failed")
        payload["triangle_flux_role"]="EXPLICIT_PRODUCTION_GATE"
    else:
        payload["triangle_flux_role"]="DIAGNOSTIC_ONLY"
    payload["low_density_envelope_role"]="DIAGNOSTIC_ONLY_NOT_A_SURFACE_FAILURE_GATE"
    payload["ias_envelope_rho_tol"]=float(getattr(args,"ias_envelope_rho_tol",0.0))
    payload["PASS"]=not failures
    payload["status"]="PASS" if bool(payload["PASS"]) else "FAIL"
    payload["failures"]=failures
    payload["authority_basis"]="FINAL_IAS_CONSTRUCTION_METRICS_PLUS_BASIN_SIDE_CERTIFICATE"
    payload["recalculation_required"]=False
    _atomic_write_json(root/"flux_validation.json",payload)
    _atomic_write_json(root/"production_surface_flux_certificate.json",payload)
    return payload


def zero_flux_validation(field,basin,args,state_dir=None):
    """Strict zero-flux QC on the persisted IAS using surface quadrature.

    A triangle centroid is insufficient to certify a continuous surface.
    The production gate therefore samples each positive-area triangle with a
    degree-2 symmetric three-point rule and accumulates all residuals with the
    corresponding surface-area weights.  The maximum residual remains a
    pointwise diagnostic/gate so a small high-error patch cannot be hidden by
    averaging.
    """
    state_dir=Path(state_dir) if state_dir is not None else None
    mesh_records=None; mesh_path=None
    if state_dir is not None:
        mesh_path=state_dir/"ias_mesh.npz"
        try:
            mesh_records=_ias_load_mesh_file(mesh_path)
        except Exception as exc:
            if bool(getattr(args,"qtaim_require_final_ias_for_flux",True)) or bool(getattr(args,"strict",False)):
                raise RuntimeError(
                    f"Final IAS mesh is mandatory for zero-flux QC but could not be loaded: "
                    f"{type(exc).__name__}: {exc}"
                ) from exc
            log(f"Final IAS mesh load failed for zero-flux QC: {exc}","WARN")
    if mesh_records is None and bool(getattr(args,"qtaim_require_final_ias_for_flux",True)):
        fail("Strict zero-flux QC requires the persisted final IAS mesh; no fallback to boundary samples is permitted")

    envelope=float(getattr(args,"ias_envelope_rho_tol",0.0))
    residual=[]; weights=[]
    excluded_tail=0; low_gradient=0
    excluded_tail_area=0.0; low_gradient_area=0.0
    low_density_residual=[]; low_density_weights=[]
    gradient_norms=[]
    total_surface_area=0.0; valid_surface_area=0.0

    if mesh_records is None:
        pts=np.asarray(basin.boundary_points,float)
        if len(pts)<int(args.boundary_min_samples):
            return {
                "schema":"qtaim-zero-flux-v7",
                "status":"INSUFFICIENT_BOUNDARY_SAMPLES",
                "surface_source":"initial_boundary_samples",
                "samples":len(pts),"rms":np.inf,"p95":np.inf,"max":np.inf
            }
        for p in pts:
            n=local_quadratic_normal(
                pts,p,args.flux_neighbors,args.monge_ridge,args.monge_svd_rcond
            )
            if n is None:
                continue
            _,g=field.gradient_values(np.asarray(p)[None,:])
            gv=np.asarray(g,float)[0]; gn=float(np.linalg.norm(gv))
            if gn>1e-14:
                residual.append(abs(float(np.dot(gv,n)))/gn)
                weights.append(1.0)
    else:
        # Symmetric degree-2 triangle quadrature. Each point carries area/3.
        bary=np.asarray(((2/3,1/6,1/6),(1/6,2/3,1/6),(1/6,1/6,2/3)),float)
        for mesh in mesh_records:
            V=np.asarray(mesh["vertices"],float); T=np.asarray(mesh["triangles"],np.int32)
            for tri in T:
                p0,p1,p2=V[tri[0]],V[tri[1]],V[tri[2]]
                cr=np.cross(p1-p0,p2-p0); cn=float(np.linalg.norm(cr))
                area=0.5*cn
                if not np.isfinite(area) or area<=1e-15:
                    continue
                total_surface_area+=area
                ntri=cr/cn
                for w1,w2,w3 in bary:
                    p=w1*p0+w2*p1+w3*p2
                    n=np.asarray(ntri,float)
                    nloc,_=_ias_surface_normal_at(V,p,args)
                    if nloc is not None:
                        n=np.asarray(nloc,float)
                    rho,g=field.gradient_values(np.asarray(p)[None,:])
                    rho=float(np.asarray(rho).ravel()[0])
                    gv=np.asarray(g,float)[0]; gn=float(np.linalg.norm(gv))
                    sample_area=area/3.0
                    if envelope>0 and np.isfinite(rho) and rho<envelope:
                        # Visualization/tail envelope only. A finite-gradient surface
                        # point remains part of the physical zero-flux test.
                        excluded_tail+=1
                        excluded_tail_area+=sample_area
                    if np.isfinite(gn):
                        gradient_norms.append(gn)
                    if not np.isfinite(gn) or gn<1e-14:
                        low_gradient+=1
                        low_gradient_area+=sample_area
                        continue
                    _res=abs(float(np.dot(gv,n)))/gn
                    residual.append(_res)
                    weights.append(sample_area)
                    valid_surface_area+=sample_area
                    if envelope>0 and np.isfinite(rho) and rho<envelope:
                        low_density_residual.append(_res)
                        low_density_weights.append(sample_area)

    if not residual:
        return {
            "schema":"qtaim-zero-flux-v7",
            "status":"NO_VALID_SURFACE_NORMALS",
            "surface_source":"final_ias_mesh" if mesh_records is not None else "initial_boundary_samples",
            "samples":0,"rms":np.inf,"p95":np.inf,"max":np.inf,
            "excluded_fraction":1.0,"excluded_fraction_area":1.0,
            "excluded_fraction_count":1.0,"PASS_excluded_fraction":False,"PASS":False
        }

    r=np.asarray(residual,float)
    w=np.asarray(weights,float)
    wsum=float(np.sum(w))
    rms=float(np.sqrt(np.sum(w*r*r)/max(wsum,1e-30)))
    if bool(getattr(args,"qtaim_zero_flux_surface_weighted_p95",True)):
        p95=float(_area_weighted_quantile_global(r,w,0.95))
    else:
        p95=float(np.quantile(r,0.95))
    mx=float(np.max(r))

    if mesh_records is not None:
        excluded_count=excluded_tail+low_gradient
        total_count=len(r)+excluded_count
        excluded_fraction_count=float(excluded_count/max(total_count,1))
        excluded_fraction_area=float(
            (excluded_tail_area+low_gradient_area)/max(total_surface_area,1e-30)
        )
    else:
        excluded_fraction_count=0.0
        excluded_fraction_area=0.0

    # The low-density envelope is not a physical exclusion. Only samples whose
    # gradient is numerically undefined/too small are excluded from normalized flux.
    excluded_fraction_physical=float(low_gradient_area/max(total_surface_area,1e-30)) if mesh_records is not None else 0.0
    excluded_pass=bool(
        excluded_fraction_physical<=float(getattr(args,"ias_flux_max_excluded_fraction",0.10))
    )
    low_density_rms=None
    if low_density_residual:
        _lr=np.asarray(low_density_residual,float); _lw=np.asarray(low_density_weights,float)
        low_density_rms=float(np.sqrt(np.sum(_lw*_lr*_lr)/max(float(np.sum(_lw)),1e-30)))
    _g=np.asarray(gradient_norms,float)
    return {
        "schema":"qtaim-zero-flux-v7",
        "status":"COMPLETED",
        "surface_source":"final_ias_mesh" if mesh_records is not None else "initial_boundary_samples",
        "mesh_path":str(mesh_path.resolve()) if mesh_path is not None and mesh_path.exists() else None,
        "mesh_sha256":sha256_file(mesh_path) if mesh_path is not None and mesh_path.exists() else None,
        "samples":int(len(r)),
        "surface_quadrature_order":2 if mesh_records is not None else None,
        "surface_quadrature_points_per_triangle":3 if mesh_records is not None else None,
        "excluded_tail":int(excluded_tail) if mesh_records is not None else 0,
        "low_gradient":int(low_gradient) if mesh_records is not None else 0,
        "surface_area":float(total_surface_area) if mesh_records is not None else None,
        "valid_surface_area":float(valid_surface_area) if mesh_records is not None else None,
        "excluded_tail_area":float(excluded_tail_area) if mesh_records is not None else None,
        "low_gradient_area":float(low_gradient_area) if mesh_records is not None else None,
        "excluded_fraction":excluded_fraction_physical,
        "excluded_fraction_area":excluded_fraction_physical,
        "excluded_fraction_count":excluded_fraction_count,
        "envelope_low_density_fraction_area":float(excluded_tail_area/max(total_surface_area,1e-30)) if mesh_records is not None else 0.0,
        "surface_integral_definition":(
            "sqrt(integral_S [grad(rho).n/|grad(rho)|]^2 dS / integral_S dS) "
            "approximated by degree-2 triangle quadrature; exclusion gate is area-weighted; "
            "max is pointwise"
        ),
        "excluded_fraction_tol":float(getattr(args,"ias_flux_max_excluded_fraction",0.10)),
        "excluded_fraction_physical_low_gradient":excluded_fraction_physical,
        "low_density_envelope_diagnostic":{
            "rho_threshold":float(envelope),
            "samples_below_threshold":int(excluded_tail) if mesh_records is not None else 0,
            "area_below_threshold":float(excluded_tail_area) if mesh_records is not None else 0.0,
            "fraction_area_below_threshold":float(excluded_tail_area/max(total_surface_area,1e-30)) if mesh_records is not None else 0.0,
            "included_in_physical_flux_gate":True,
            "rms":low_density_rms,
        },
        "gradient_norm_summary":(
            {"min":float(np.min(_g)),"p01":float(np.percentile(_g,1)),"p50":float(np.percentile(_g,50)),"p99":float(np.percentile(_g,99)),"max":float(np.max(_g))}
            if _g.size else None
        ),
        "rms":rms,"p95":p95,"max":mx,
        "PASS_excluded_fraction":excluded_pass,
        "PASS_rms":bool(rms<=args.ias_flux_rms_tol),
        "PASS_p95":bool(p95<=args.ias_flux_p95_tol),
        "PASS_max":bool(mx<=args.ias_flux_max_tol),
        "weight_sum":float(wsum),
        "PASS":bool(
            excluded_pass and
            rms<=args.ias_flux_rms_tol and
            p95<=args.ias_flux_p95_tol and
            mx<=args.ias_flux_max_tol
        )
    }

def _qtaim_convergence_predictor(records, args):
    """Predict whether another level is likely needed; diagnostic only."""
    out={"enabled":bool(getattr(args,"qtaim_convergence_predictor",True)),
         "used_for_acceptance":False,"decision":"insufficient_history"}
    if not out["enabled"] or len(records)<2:
        return out
    errs=[float(r.get("max_property_delta",np.nan)) for r in records[-4:]]
    pts=[float(r.get("points",0)) for r in records[-4:]]
    good=[(e,p) for e,p in zip(errs,pts) if np.isfinite(e) and e>0 and p>0]
    if len(good)<2:
        return out
    ratios=[]; orders=[]
    for (e0,p0),(e1,p1) in zip(good[:-1],good[1:]):
        ratios.append(e1/e0)
        if p1>p0:
            hr=(p1/p0)**(1.0/3.0)
            if hr>1.0 and e1<e0:
                orders.append(float(np.log(e0/e1)/np.log(hr)))
    decreasing=all(r<1.0 for r in ratios[-2:]) if len(ratios)>=2 else ratios[-1]<1.0
    out.update({
        "decision":"continue_likely" if decreasing else "stable_or_nonmonotone",
        "decreasing_recent":bool(decreasing),
        "error_history":errs,
        "point_history":pts,
        "error_ratios":ratios,
        "observed_order_median":float(np.median(orders)) if orders else None,
        "reason":"diagnostic_only; never skips a requested level and never changes PASS"
    })
    return out

def quadrature_convergence(field,mol,args,baseline_props):
    # FIXED10: the convergence ceiling is mutable; use an explicit while-loop so
    # bounded automatic extension (e.g. 9 -> 10) actually schedules the new grid.
    """Strict, property-aware convergence of authoritative QTAIM observables.

    Important invariants:
      * Only physical electronic observables participate in the convergence gate.
      * Grid/domain metadata (coordinates, volumes, Hessians at nuclei, etc.) are
        diagnostics and are never silently promoted to scientific observables.
      * The immutable baseline is always the authoritative production basin at ``args.grid_level``.
      * ``base_level`` is never reused as a property value.
      * Oscillation-aware acceptance is based on baseline-relative observable history,
        not on the first value of a recent window.
      * If the requested maximum level is reached while the error is demonstrably
        decreasing over the final levels, a bounded automatic extension may continue
        the calculation rather than failing merely because of an arbitrary cap.
    """
    primary_backend=str(getattr(args,"_qtaim_effective_primary_backend",getattr(args,"qtaim_primary_basin_backend","ias_auto")))
    if primary_backend not in {"ias_auto","grid"}:
        fail(f"Unsupported QTAIM primary basin backend during convergence: {primary_backend}")

    base_level=int(args.grid_level)
    max_level=max(base_level,int(getattr(args,"grid_convergence_max_level",base_level+3)))
    hard_max_level=max(max_level,int(getattr(args,"grid_convergence_auto_extend_max_level",max_level)))
    inc=max(1,int(getattr(args,"grid_convergence_increment",1)))

    stage_dir=Path(getattr(args,"_qtaim_state_dir",getattr(args,"artifacts_dir",".")))
    stage_dir.mkdir(parents=True,exist_ok=True)

    # Scientific cache identity is fixed for the entire convergence sweep.
    state_fp=str(getattr(args,"_qtaim_active_state_fp","unknown-state"))
    convergence_meshes=None
    if primary_backend=="ias_auto":
        mesh_path=stage_dir/"ias_mesh.npz"
        if not mesh_path.exists():
            fail(f"IAS-first convergence requested but final IAS mesh is missing: {mesh_path}")
        convergence_meshes=_ias_load_mesh_file(mesh_path)
        if not convergence_meshes:
            fail(f"IAS-first convergence requested but final IAS mesh is empty/unreadable: {mesh_path}")
        mesh_fp=_qtaim_mesh_collection_fingerprint(convergence_meshes)
        if not mesh_fp:
            fail(f"IAS-first convergence requested but IAS mesh fingerprint is unavailable: {mesh_path}")
    else:
        mesh_fp="grid-backend-no-ias-mesh"

    records=[]
    prev_props=baseline_props
    prev_level=base_level
    prev_succ=np.inf
    prev_base_max=np.inf
    passing=0

    electronic_property_names={
        "N(A)",
        "q(A)",
        "DelSqRho_IAS(A)",
        "LI(A)",
        "%Loc(A)",
        "|Mu_Intra(A)|",
        "LI_DI_closure_error",
    }

    def electronic_key(key):
        sk=str(key)
        if key in electronic_property_names:
            return True
        if sk.startswith("DI(") or sk.startswith("DI_raw_trace(") or sk.startswith("%Deloc("):
            return True
        if not bool(getattr(args,"qtaim_volume_convergence_exclude",True)):
            if sk.startswith("volume") or sk=="volume_bohr3":
                return True
        return False

    def snapshot(props):
        """Persist only convergence-relevant physical observables."""
        out={}
        for A in range(mol.natm):
            for key,val in props[A].items():
                if not electronic_key(key):
                    continue
                if isinstance(val,(int,float,np.floating)) and np.isfinite(val):
                    out[f"{A}:{key}"]=float(val)
                elif isinstance(val,list):
                    try:
                        arr=np.asarray(val,float).ravel()
                        # Only the physically meaningful intratomic dipole vector is
                        # retained as a vector-valued convergence observable.
                        if key=="Mu_Intra_Vector(A)" and arr.size==3 and np.all(np.isfinite(arr)):
                            out[f"{A}:{key}"]=arr.tolist()
                    except Exception:
                        pass
        return out

    def _numeric_distance(a,b):
        try:
            aa=np.asarray(a,float)
            bb=np.asarray(b,float)
            if aa.shape!=bb.shape or aa.size==0:
                return np.inf
            if not np.all(np.isfinite(aa)) or not np.all(np.isfinite(bb)):
                return np.inf
            if aa.ndim==0:
                return abs(float(aa)-float(bb))
            return float(np.linalg.norm(aa-bb))
        except Exception:
            return np.inf

    def _numeric_tol(a,b):
        try:
            aa=np.asarray(a,float)
            bb=np.asarray(b,float)
            scale=max(
                float(getattr(args,"qtaim_property_convergence_scale_floor",1e-12)),
                float(np.linalg.norm(aa)) if aa.ndim else abs(float(aa)),
                float(np.linalg.norm(bb)) if bb.ndim else abs(float(bb)),
            )
            return max(
                float(args.quad_property_abs_tol),
                float(args.quad_property_rel_tol)*scale,
            )
        except Exception:
            return np.inf

    baseline_snapshot=snapshot(baseline_props)

    lev = base_level + inc
    while lev <= max_level:
        args._qtaim_convergence_mode=True
        args._qtaim_in_convergence=True
        args._qtaim_current_grid_level=int(lev)

        rec_path=stage_dir/f"quadrature_level_{lev}.json"
        cached=None
        if getattr(args,"restart",True) and rec_path.exists():
            try:
                c=json.loads(rec_path.read_text())
                cached=c if (
                    c.get("schema")==str(getattr(args,"grid_convergence_cache_schema",QUADRATURE_RECORD_SCHEMA))
                    and c.get("script_version")==SCRIPT_VERSION
                    and c.get("release_revision")==RELEASE_REVISION
                    and c.get("state_fingerprint")==state_fp
                    and c.get("mesh_fingerprint")==mesh_fp
                    and c.get("primary_backend")==primary_backend
                ) else None
            except Exception:
                cached=None

        if cached is not None:
            records.append(cached)
            ps=cached.get("property_snapshot") or {}
            prev_props={A:{} for A in range(mol.natm)}
            for k,v in ps.items():
                A_s,key=k.split(":",1)
                prev_props[int(A_s)][key]=v
            prev_level=int(cached.get("value",lev))
            prev_succ=float(cached.get("successive_max_delta",np.inf))
            prev_base_max=float(cached.get("max_property_delta",np.inf))
            passing=passing+1 if cached.get("PASS",False) else 0
            if passing>=max(1,int(args.grid_convergence_min_consecutive)):
                break
            # FIXED10: cached checkpoints must advance the mutable while-loop level.
            lev += inc
            continue

        gc_meta=_qtaim_parent_gc_if_needed(args,lev,"before-quadrature-level")
        log(f"QTAIM parent-memory prep: level={lev} gc={gc_meta.get('gc_collected')} parent_rss={gc_meta.get('parent_rss_mb',float('nan')):.0f}MB","RESOURCE") if int(lev)>=int(getattr(args,"qtaim_parent_gc_before_level",9)) else None
        log(f"QTAIM quadrature convergence: evaluating grid level {lev}","QTAIM")

        local=args.as_namespace(include_runtime=True) if isinstance(args,QTAIMRuntimeNamespace) else _qtaim_clone_namespace(args)
        if primary_backend=="ias_auto" and bool(getattr(args,"strict",False)):
            args.qtaim_aom_crosscheck_convergence=True
        if primary_backend=="ias_auto":
            meshes=convergence_meshes
            b,meta=_qtaim_build_ray_basin(field,mol,local,meshes,level=lev,state_dir=stage_dir)
        else:
            try:
                b,meta=grid_attractor_cubature(field,mol,local,level=lev)
            except RuntimeError as _gexc:
                # a finer level of the grid backend's own convergence check could not be built (e.g. no
                # boundary seed samples for a small diatomic): the production level stands, the ladder stops
                log(f"QTAIM quadrature convergence: grid level {lev} could not be built ({_gexc}); the convergence "
                    "ladder stops at the previous level, whose result is kept","WARN")
                args._qtaim_grid_convergence_stopped={"level":int(lev),"reason":str(_gexc)[:300]}
                break
        p,_=compute_properties(field,b,args._qtaim_dm,args._qtaim_mol)
        property_meta=dict(getattr(args,"_qtaim_property_meta",{}) or {})
        aom_audit=dict(property_meta.get("LI_DI_occupied_spinor_crosscheck",{}) or {})
        aom_population_identity=float(property_meta.get("LI_DI_population_crosscheck_max_abs",np.inf))
        aom_route_status=str(aom_audit.get("status","UNAVAILABLE"))
        aom_population_tol=float(getattr(args,"charge_tol",2e-6))
        aom_identity_pass=bool(np.isfinite(aom_population_identity) and aom_population_identity<=aom_population_tol)
        aom_spinor_pass=(aom_route_status=="PASS") if bool(getattr(args,"qtaim_aom_crosscheck_convergence",False)) else True
        if bool(getattr(args,"strict",False)) and primary_backend=="ias_auto" and bool(getattr(args,"qtaim_aom_crosscheck_convergence",False)) and not aom_spinor_pass:
            raise RuntimeError(f"IAS convergence occupied-spinor AOM cross-check failed: status={aom_route_status} audit={aom_audit}")

        baseline_details=[]
        baseline_checks=[]
        successive_details=[]
        successive_checks=[]
        successive_d=[]
        baseline_d=[]

        for A in range(mol.natm):
            # Successive convergence against the previous published level.
            for key,val_prev in prev_props[A].items():
                if not electronic_key(key):
                    continue
                cur=p[A].get(key,np.nan)
                if (
                    isinstance(val_prev,(int,float,np.floating))
                    and isinstance(cur,(int,float,np.floating))
                    and np.isfinite(val_prev) and np.isfinite(cur)
                ):
                    d=abs(float(cur)-float(val_prev))
                    scale=max(
                        float(getattr(args,"qtaim_property_convergence_scale_floor",1e-12)),
                        abs(float(val_prev)),abs(float(cur))
                    )
                    tol=max(
                        float(args.quad_property_abs_tol),
                        float(args.quad_property_rel_tol)*scale
                    )
                    ok=bool(d<=tol)
                    successive_d.append(d)
                    successive_checks.append(ok)
                    successive_details.append({
                        "atom":A+1,
                        "property":str(key),
                        "delta":float(d),
                        "tolerance":float(tol),
                        "previous":float(val_prev),
                        "current":float(cur),
                        "PASS":ok,
                    })

            vprev=prev_props[A].get("Mu_Intra_Vector(A)")
            vcur=p[A].get("Mu_Intra_Vector(A)")
            if isinstance(vprev,list) and isinstance(vcur,list):
                try:
                    d=float(np.linalg.norm(np.asarray(vcur,float)-np.asarray(vprev,float)))
                    scale=max(
                        float(getattr(args,"qtaim_property_convergence_scale_floor",1e-12)),
                        float(np.linalg.norm(vprev)),
                        float(np.linalg.norm(vcur))
                    )
                    tol=max(
                        float(args.quad_property_abs_tol),
                        float(args.quad_property_rel_tol)*scale
                    )
                    ok=bool(d<=tol)
                    successive_d.append(d)
                    successive_checks.append(ok)
                    successive_details.append({
                        "atom":A+1,
                        "property":"||Delta Mu_Intra_Vector(A)||",
                        "delta":d,
                        "tolerance":tol,
                        "previous":vprev,
                        "current":vcur,
                        "PASS":ok,
                    })
                except Exception:
                    pass

            # Baseline convergence against the immutable production grid.
            for key,val_base in baseline_props[A].items():
                if not electronic_key(key):
                    continue
                cur=p[A].get(key,np.nan)
                if (
                    isinstance(val_base,(int,float,np.floating))
                    and isinstance(cur,(int,float,np.floating))
                    and np.isfinite(val_base) and np.isfinite(cur)
                ):
                    d=abs(float(cur)-float(val_base))
                    scale=max(
                        float(getattr(args,"qtaim_property_convergence_scale_floor",1e-12)),
                        abs(float(val_base)),abs(float(cur))
                    )
                    tol=max(
                        float(args.quad_property_abs_tol),
                        float(args.quad_property_rel_tol)*scale
                    )
                    ok=bool(d<=tol)
                    baseline_d.append(d)
                    baseline_checks.append(ok)
                    baseline_details.append({
                        "atom":A+1,
                        "property":str(key),
                        "delta":float(d),
                        "tolerance":float(tol),
                        "baseline":float(val_base),
                        "test":float(cur),
                        "PASS":ok,
                    })

            vb=p[A].get("Mu_Intra_Vector(A)")
            vbase=baseline_props[A].get("Mu_Intra_Vector(A)")
            if isinstance(vbase,list) and isinstance(vb,list):
                try:
                    d=float(np.linalg.norm(np.asarray(vb,float)-np.asarray(vbase,float)))
                    scale=max(
                        float(getattr(args,"qtaim_property_convergence_scale_floor",1e-12)),
                        float(np.linalg.norm(vbase)),
                        float(np.linalg.norm(vb))
                    )
                    tol=max(
                        float(args.quad_property_abs_tol),
                        float(args.quad_property_rel_tol)*scale
                    )
                    ok=bool(d<=tol)
                    baseline_d.append(d)
                    baseline_checks.append(ok)
                    baseline_details.append({
                        "atom":A+1,
                        "property":"||Delta Mu_Intra_Vector(A)||",
                        "delta":d,
                        "tolerance":tol,
                        "baseline":vbase,
                        "test":vb,
                        "PASS":ok,
                    })
                except Exception:
                    pass

        successive_details.sort(key=lambda z:z["delta"],reverse=True)
        baseline_details.sort(key=lambda z:z["delta"],reverse=True)

        succ_max=max(successive_d,default=np.nan)
        base_max=max(baseline_d,default=np.nan)
        boundary_samples=int(meta.get("boundary_samples",0))

        totalN=sum(float(p[A].get("N(A)",0.0)) for A in range(mol.natm))
        prevN=sum(float(prev_props[A].get("N(A)",0.0)) for A in range(mol.natm))
        per_atom_electrons={str(A):float(p[A].get("N(A)",np.nan)) for A in range(mol.natm)}
        if int(mol.natm)==2:
            n_li=per_atom_electrons.get("0",float("nan"))
            n_h=per_atom_electrons.get("1",float("nan"))
            atomic_sum=float(n_li+n_h) if np.isfinite(n_li) and np.isfinite(n_h) else float("nan")
            atomic_gap=abs(atomic_sum-float(getattr(mol,"nelectron",np.nan))) if np.isfinite(atomic_sum) else float("nan")
            log(
                f"QTAIM ELECTRON LEDGER level={lev}: "
                f"N(Li)={n_li:.12e} N(H)={n_h:.12e} "
                f"Nsum={atomic_sum:.12e} target={float(getattr(mol,'nelectron',np.nan)):.12e} "
                f"gap={atomic_gap:.3e}",
                "QTAIM"
            )
        electron_delta=abs(totalN-prevN)
        electron_target_tol=float(getattr(args,"qtaim_convergence_electron_target_tol",2e-6))
        electron_target_error=abs(totalN-float(getattr(mol,"nelectron",np.nan))) if np.isfinite(totalN) else np.inf
        per_atom_delta=max((abs(float(p[A].get("N(A)",np.nan))-float(prev_props[A].get("N(A)",np.nan))) for A in range(mol.natm)), default=np.nan)
        # Atomic electron-population closure is an explicit scientific gate.
        # It is evaluated from the already computed basin properties; no new
        # density/integration route is introduced here.
        atomic_target=float(getattr(mol,"nelectron",np.nan))
        atomic_population_sum=float(sum(per_atom_electrons.values())) if (
            per_atom_electrons and all(np.isfinite(list(per_atom_electrons.values())))
        ) else float("nan")
        atomic_population_sum_error=(
            abs(atomic_population_sum-atomic_target)
            if np.isfinite(atomic_population_sum) and np.isfinite(atomic_target)
            else float("inf")
        )
        previous_population_vector=np.asarray(
            [float(prev_props[A].get("N(A)",np.nan)) for A in range(mol.natm)],
            dtype=float,
        )
        current_population_vector=np.asarray(
            [float(per_atom_electrons[str(A)]) for A in range(mol.natm)],
            dtype=float,
        )
        atomic_population_delta=(
            float(np.max(np.abs(current_population_vector-previous_population_vector)))
            if (
                len(current_population_vector)==len(previous_population_vector)
                and len(current_population_vector)>0
                and np.all(np.isfinite(current_population_vector))
                and np.all(np.isfinite(previous_population_vector))
            )
            else float("inf")
        )
        atomic_closure_tol=max(
            electron_target_tol,
            float(getattr(args,"qtaim_ray_convergence_electron_tol",2e-5))
        )
        atomic_closure_pass=bool(
            np.all(np.isfinite(current_population_vector))
            and np.isfinite(atomic_population_sum_error)
            and atomic_population_sum_error <= atomic_closure_tol
            and np.isfinite(atomic_population_delta)
            and atomic_population_delta <= atomic_closure_tol
        )
        log(
            f"QTAIM ATOMIC-CLOSURE level={lev}: "
            f"N_by_atom={current_population_vector.tolist()} "
            f"Nsum={atomic_population_sum:.12e} target={atomic_target:.12e} "
            f"sum_gap={atomic_population_sum_error:.3e} "
            f"max_atom_delta={atomic_population_delta:.3e} "
            f"tol={atomic_closure_tol:.3e} PASS={atomic_closure_pass}",
            "QTAIM" if atomic_closure_pass else "WARN",
        )


        monotone_tail=(
            (not np.isfinite(prev_succ))
            or (
                np.isfinite(succ_max)
                and succ_max <= prev_succ*float(getattr(args,"grid_convergence_tail_factor",0.95))
            )
        )

        successive_property_pass=bool(successive_checks and all(successive_checks))
        baseline_property_pass=bool(baseline_checks and all(baseline_checks))
        # The baseline level is a reference anchor, not automatically an acceptance gate.
        # Successive-level closure is the primary convergence criterion; the immutable
        # baseline remains an audit anchor and may be promoted to an acceptance gate.
        baseline_mode=str(getattr(args,"qtaim_convergence_baseline_mode","diagnostic")).lower()

        window=int(getattr(args,"grid_convergence_window",3))
        min_window=int(getattr(args,"grid_convergence_min_passes_in_window",2))

        # Only records from already completed levels participate in the window.
        prior_window=records[-max(0,window-1):] if window>1 else []
        recent_raw_passes=sum(1 for r in prior_window if bool(r.get("raw_pass",False))) + int(
            successive_property_pass and baseline_property_pass
        )
        prior_nonmonotone=any(not bool(r.get("monotone_tail",True)) for r in prior_window)

        # Oscillation-aware property-level check:
        # compare physical observables against the immutable baseline, never against
        # metadata and never against an arbitrary "first value" of a recent window.
        current_snapshot=snapshot(p)
        historical_snapshots=[baseline_snapshot]
        historical_snapshots.extend(
            r.get("property_snapshot",{}) for r in records[-max(0,window-1):]
        )
        historical_snapshots.append(current_snapshot)

        hybrid_failures=[]
        keys=set(baseline_snapshot.keys())
        for ss in historical_snapshots:
            keys.update(ss.keys())

        # Keep only keys physically present in the baseline; no new metadata keys can
        # enter the scientific gate.
        keys=sorted(k for k in keys if k in baseline_snapshot)

        for key in keys:
            vals=[ss.get(key) for ss in historical_snapshots]
            # Successive endpoint stability: require two consecutive successful
            # differences, using the same property-specific tolerance.
            succ_now=False
            succ_prev=False
            if len(vals)>=2 and vals[-2] is not None and vals[-1] is not None:
                succ_now=_numeric_distance(vals[-2],vals[-1]) <= _numeric_tol(vals[-2],vals[-1])
            if len(vals)>=3 and vals[-3] is not None and vals[-2] is not None:
                succ_prev=_numeric_distance(vals[-3],vals[-2]) <= _numeric_tol(vals[-3],vals[-2])

            baseline_passes=0
            for vv in vals[1:]:
                if vv is None:
                    continue
                if _numeric_distance(vv,baseline_snapshot[key]) <= _numeric_tol(vv,baseline_snapshot[key]):
                    baseline_passes += 1

            prop_ok=bool(
                (succ_now and succ_prev)
                or (len(vals)>=min_window+1 and baseline_passes>=min_window)
            )
            if not prop_ok:
                hybrid_failures.append(key)

        hybrid_window_pass=bool(not hybrid_failures and bool(keys))

        electron_delta_tol=float(getattr(args,"qtaim_ray_convergence_electron_tol",2e-5))
        electron_gate=(not bool(getattr(args,"qtaim_convergence_require_electron_closure",True))) or (
            electron_target_error<=electron_target_tol
            and electron_delta<=electron_delta_tol
            and per_atom_delta<=electron_delta_tol
            and atomic_closure_pass
        )
        aom_gate=bool(aom_identity_pass and aom_spinor_pass)
        baseline_gate=(baseline_mode != "gate") or baseline_property_pass
        # Require two consecutive successful successive-level comparisons by default.
        consecutive_gate=(not bool(getattr(args,"qtaim_convergence_require_two_successive",True))) or (successive_property_pass and bool(records))
        raw_pass=bool(
            consecutive_gate
            and baseline_gate
            and electron_gate
            and aom_gate
            and boundary_samples>=args.boundary_min_samples
        )

        # An oscillatory endpoint can be accepted only after a later level confirms
        # recovery to the immutable baseline and the current physical observables are
        # themselves stable. This remains stricter than "one good point after a spike".
        oscillation_window_pass=bool(
            hybrid_window_pass
            and prior_nonmonotone
            and len(records)>=1
            and electron_gate
            and aom_gate
            and atomic_closure_pass
            and boundary_samples>=args.boundary_min_samples
        )

        monotone_gate=bool(
            monotone_tail
            or not bool(getattr(args,"qtaim_convergence_require_monotone_tail",True))
            or oscillation_window_pass
        )

        pass_level=bool((raw_pass or oscillation_window_pass) and monotone_gate)

        # Problem atoms are already 1-based in detail records; do not offset twice.
        problem_atoms=sorted({
            int(x["atom"]) for x in successive_details if not bool(x.get("PASS",True))
        })

        # Observed order is only meaningful when successive baseline-relative errors
        # actually decrease. A transient spike must not create a fictitious order.
        observed_order=None
        if bool(getattr(args,"qtaim_convergence_record_observed_order",True)):
            prev_rec=records[-1] if records else None
            if prev_rec is not None:
                prev_base=float(prev_rec.get("max_property_delta",np.nan))
                if (
                    np.isfinite(prev_base) and np.isfinite(base_max)
                    and prev_base>0.0 and base_max>0.0 and base_max<prev_base
                ):
                    try:
                        prev_pts=float(prev_rec.get("points",0))
                        cur_pts=float(meta.get("points",meta.get("grid",{}).get("points",0)))
                        if prev_pts>0 and cur_pts>prev_pts:
                            h_ratio=(cur_pts/prev_pts)**(1.0/3.0)
                            if h_ratio>1.0:
                                observed_order=float(np.log(prev_base/base_max)/np.log(h_ratio))
                    except Exception:
                        observed_order=None

        rec={
            "schema":QUADRATURE_RECORD_SCHEMA,
            "script_version":SCRIPT_VERSION,
            "release_revision":RELEASE_REVISION,
            "state_fingerprint":state_fp,"ias_domain_policy_revision":QTAIM_IAS_DOMAIN_POLICY_REVISION,
            "mesh_fingerprint":mesh_fp,
            "primary_backend":primary_backend,
            "kind":"ias_ray_level" if primary_backend=="ias_auto" else "grid_level",
            "value":int(lev),
            "reference_level":int(prev_level),
            "max_property_delta":float(base_max) if np.isfinite(base_max) else None,
            "successive_max_delta":float(succ_max) if np.isfinite(succ_max) else None,
            "electron_number":float(totalN),
            "electron_number_by_atom":{str(A):float(p[A].get("N(A)",np.nan)) for A in range(mol.natm)},
            "electron_number_sum_identity_error":float(abs(totalN-sum(per_atom_electrons.values()))),
            "electron_target":float(atomic_target) if np.isfinite(atomic_target) else None,
            "electron_population_sum":float(atomic_population_sum) if np.isfinite(atomic_population_sum) else None,
            "electron_population_sum_error":float(atomic_population_sum_error) if np.isfinite(atomic_population_sum_error) else None,
            "electron_population_max_atom_delta":float(atomic_population_delta) if np.isfinite(atomic_population_delta) else None,
            "atomic_population_closure_tolerance":float(atomic_closure_tol),
            "atomic_population_closure_pass":bool(atomic_closure_pass),
            "electron_delta":float(electron_delta),
            "monotone_tail":bool(monotone_tail),
            "observed_order":observed_order,
            "successive_property_pass":bool(successive_property_pass),
            "baseline_property_pass":bool(baseline_property_pass),
            "raw_pass":bool(raw_pass),
            "hybrid_window_pass":bool(hybrid_window_pass),
            "hybrid_window_failures":hybrid_failures[:50],
            "recent_raw_passes":int(recent_raw_passes),
            "oscillation_window_pass":bool(oscillation_window_pass),
            "prior_nonmonotone":bool(prior_nonmonotone),
            "points":int(meta.get("points",meta.get("grid",{}).get("points",0))),
            "boundary_samples":boundary_samples,
            "ray_backend":(dict(getattr(args,"_qtaim_primary_basin_backend_meta",{}) or {}) if primary_backend=="ias_auto" else None),
            "problem_atoms":problem_atoms,
            "problem_atom_count":len(problem_atoms),
            "PASS":pass_level,
            "convergence_basis": "successive" if pass_level and successive_property_pass and monotone_gate else ("oscillation_window" if oscillation_window_pass else "none"),
            "baseline_reference_role": "diagnostic_only" if baseline_mode != "gate" else "acceptance_gate",
            "baseline_mode": baseline_mode,
            "consecutive_gate": bool(consecutive_gate),
            "electron_closure_gate": bool(electron_gate),
            "aom_population_identity_error":float(aom_population_identity),
            "aom_population_identity_tolerance":float(aom_population_tol),
            "aom_spinor_crosscheck_status":aom_route_status,
            "aom_crosscheck_gate":bool(aom_gate),
            "aom_crosscheck":aom_audit,
            "electronic_convergence_gate":bool(
                successive_property_pass and baseline_property_pass
            ),
            "volume_excluded_from_gate":bool(
                getattr(args,"qtaim_volume_convergence_exclude",True)
            ),
            "largest_deltas":baseline_details[:10],
            "largest_successive_deltas":successive_details[:10],
            "property_snapshot":current_snapshot if getattr(args,"grid_convergence_store_snapshot",True) else {},
            "timestamp":time.time(),
        }

        # Per-level telemetry: combine grid/property stage runtime and worker RSS observations.
        grid_meta=dict(meta.get("grid",{}) or {})
        prop_runtime=dict(getattr(args,"_qtaim_property_runtime",{}) or {})
        mem_ctx=dict(getattr(args,"_qtaim_current_grid_execution_context",{}) or {})
        screened=int(meta.get("screening",{}).get("screened_points",0)) if isinstance(meta.get("screening",{}),dict) else 0
        cellular=int(meta.get("assigned_points",0))
        rec["telemetry"]={
            "level":int(lev),
            "npoints":int(meta.get("grid",{}).get("points",len(b.coords) if hasattr(b,"coords") else 0)),
            "block_size":int(mem_ctx.get("block_size",meta.get("block_size",0))),
            "workers":int(max(mem_ctx.get("effective_workers",1),prop_runtime.get("workers",1))),
            "memory_mode":str(mem_ctx.get("memory_mode",getattr(args,"_qtaim_memory_residency_by_stage",{}).get("grid-derivatives",{}).get("mode","unknown"))),
            "available_mb":float(mem_ctx.get("available_mb",_qtaim_virtual_memory().available/2**20)),
            "parent_rss_start_mb":float(gc_meta.get("parent_rss_mb",_qtaim_parent_rss_mb())),
            "parent_rss_peak_mb":float(max(
                [float(meta.get("grid_gradient_meta",{}).get("parent_rss_peak_mb",float("nan"))),_qtaim_parent_rss_mb()]
            )),
            "worker_rss_p90_mb":float(max(
                [float((getattr(args,"_qtaim_worker_rss_p90_by_stage",{}) or {}).get("grid-derivatives",float("nan"))),
                 float((getattr(args,"_qtaim_worker_rss_p90_by_stage",{}) or {}).get("property-field",float("nan")))]
            )),
            "worker_rss_ema_mb":float(max(
                [float((getattr(args,"_qtaim_worker_rss_stage_ema",{}) or {}).get("grid-derivatives",float("nan"))),
                 float((getattr(args,"_qtaim_worker_rss_stage_ema",{}) or {}).get("property-field",float("nan")))]
            )),
            "worker_rss_highwater_mb":float(max(
                [float((getattr(args,"_qtaim_worker_rss_highwater_by_stage",{}) or {}).get("grid-derivatives",float("nan"))),
                 float((getattr(args,"_qtaim_worker_rss_highwater_by_stage",{}) or {}).get("property-field",float("nan")))]
            )),
            "n_screened":int(screened),
            "n_cellular":int(cellular),
            "n_boundary":int(boundary_samples),
            "n_batches":int(prop_runtime.get("blocks",0)),
            "grid_wall_seconds":float(meta.get("grid_gradient_wall_seconds",meta.get("grid",{}).get("wall_seconds",0.0))),
            "property_wall_seconds":float(prop_runtime.get("wall_seconds",0.0)),
            "wall_seconds_total":float(meta.get("wall_seconds",0.0)+prop_runtime.get("wall_seconds",0.0)),
            "max_property_delta":float(base_max) if np.isfinite(base_max) else None,
            "successive_max_delta":float(succ_max) if np.isfinite(succ_max) else None,
            "electron_delta":float(electron_delta),
            "N_by_atom":{str(A):float(p[A].get("N(A)",np.nan)) for A in range(mol.natm)},
            "Nsum":float(atomic_population_sum) if np.isfinite(atomic_population_sum) else None,
            "N_target":float(atomic_target) if np.isfinite(atomic_target) else None,
            "Nsum_target_error":float(atomic_population_sum_error) if np.isfinite(atomic_population_sum_error) else None,
            "Nmax_atom_delta":float(atomic_population_delta) if np.isfinite(atomic_population_delta) else None,
            "atomic_closure_pass":bool(atomic_closure_pass),
            "PASS":bool(pass_level),
        }
        log_n_li=float(per_atom_electrons.get("0",np.nan))
        log_n_h=float(per_atom_electrons.get("1",np.nan))
        log_n_sum=float(sum(per_atom_electrons.values())) if per_atom_electrons and all(np.isfinite(list(per_atom_electrons.values()))) else float("nan")
        records.append(rec)
        if bool(getattr(args,"qtaim_quadrature_telemetry",True)):
            try: _qtaim_write_quadrature_telemetry_csv(stage_dir,records)
            except Exception as exc: log(f"Quadrature telemetry write failed: {type(exc).__name__}: {exc}","WARN")
        rec["convergence_predictor"]=_qtaim_convergence_predictor(records,args)
        args._qtaim_convergence_predictor=dict(rec.get("convergence_predictor",{}) or {})
        args._qtaim_convergence_mode=str(rec.get("convergence_basis","none"))
        args._qtaim_convergence_history=records[-8:]
        write_json(rec_path,rec)

        try:
            del b,p,meta,successive_details,baseline_details,successive_d,baseline_d
        except Exception:
            pass

        _memory_release_runtime(f"after-quadrature-level-{lev}")

        log(
            f"QTAIM convergence level {lev}: {'PASS' if pass_level else 'not converged'} "
            f"successive_max_delta={succ_max:.3e} baseline_electronic_drift={base_max:.3e} "
            f"electron_delta={electron_delta:.3e} monotone_tail={monotone_tail} "
            f"N_Li={log_n_li:.10f} N_H={log_n_h:.10f} Nsum={log_n_sum:.10f} "
            f"aom_cross={aom_population_identity:.3e} aom_status={aom_route_status} "
            f"baseline_pass={baseline_property_pass} baseline_mode={baseline_mode} electron_gate={electron_gate} aom_gate={aom_gate} prior_nonmonotone={prior_nonmonotone} "
            f"basis={rec.get('convergence_basis','none')} baseline_role={rec.get('baseline_reference_role','acceptance_gate')} "
            f"window={recent_raw_passes}/{window} boundary_samples={boundary_samples}",
            "QTAIM"
        )

        prev_props={A:{} for A in range(mol.natm)}
        for k,v in current_snapshot.items():
            As,key=k.split(":",1)
            prev_props[int(As)][key]=v

        prev_level=lev
        previous_base_max = prev_base_max
        prev_succ=float(succ_max) if np.isfinite(succ_max) else np.inf
        prev_base_max=float(base_max) if np.isfinite(base_max) else np.inf

        if pass_level:
            passing+=1
        else:
            passing=0

        if passing>=max(1,int(getattr(args,"grid_convergence_min_consecutive",2))):
            break

        # Bounded automatic extension: if the baseline error is still decreasing and
        # electron closure remains excellent, do not declare failure solely because
        # the user-facing default cap (9) was reached. Continue only to the explicit
        # hard ceiling and record that an extension occurred.
        if (
            lev>=max_level
            and max_level<hard_max_level
            and bool(getattr(args,"grid_convergence_auto_extend",True))
            and np.isfinite(base_max)
            and np.isfinite(previous_base_max)
            and base_max < previous_base_max
            and electron_delta <= args.tail_tol
            and boundary_samples >= args.boundary_min_samples
        ):
            old_max=max_level
            max_level=min(hard_max_level,max_level+inc)
            log(
                f"QTAIM quadrature convergence: extending level ceiling {old_max} -> {max_level} "
                f"because the baseline electronic error is decreasing and closure remains within tolerance",
                "QTAIM"
            )

        # Advance only after processing the current level.  Because max_level may
        # be extended above, a while-loop is required; a Python range() would have
        # captured the old upper bound and silently skip the newly authorized level.
        lev += inc

    args._qtaim_convergence_mode=False
    args._qtaim_in_convergence=False
    args._qtaim_current_grid_level=int(args.grid_level)

    if not records or not records[-1].get("PASS",False):
        first_level=base_level+inc
        last_level=int(records[-1].get("value",max_level)) if records else max_level
        last=records[-1] if records else {}
        largest=last.get("largest_deltas",[])[:3] if isinstance(last,dict) else []
        if largest:
            log(
                "QTAIM convergence diagnostic: final endpoint failed; largest baseline "
                f"electronic deviations={largest}",
                "QTAIM",
            )
        if str(getattr(args,"_qtaim_effective_primary_backend",getattr(args,"qtaim_primary_basin_backend",""))) == "grid":
            # the legacy grid partition was requested explicitly (--qtaim-allow-legacy-grid-production): its
            # results are kept and labelled, the grid quadrature noise does not stop the run
            log(f"QTAIM convergence of the legacy grid backend not reached after levels {first_level}..{last_level}; "
                "results kept and labelled NOT_CONVERGED (diagnostic backend; use --qtaim-integration auto, proaim "
                "or promega5 for certified basins)","WARN")
            args._qtaim_grid_convergence_status="NOT_CONVERGED"
            return records
        fail(
            f"Authoritative QTAIM electronic property convergence failed after levels "
            f"{first_level}..{last_level}; no scientifically valid converged endpoint was produced."
        )
    return records


def write_atomic_csv(path,props,mol):
    """Write the priority atomic QTAIM table; auxiliary diagnostics stay explicit."""
    headers=[
        "Name","Atom #","q(A)","N(A)","DelSqRho_integral(A)","L(A)","LI(A)","%Loc(A)","DI_sum(A)","DI_delocalized_population(A)","%Deloc(A,A')","%Loc_plus_%Deloc_error",
        "finite_grid_basin_volume_bohr3","Mu_Intra_X","Mu_Intra_Y","Mu_Intra_Z","|Mu_Intra(A)|",
        "Mu_Charge_X","Mu_Charge_Y","Mu_Charge_Z","|Mu_Charge(A)|",
        "Mu_Bond_X","Mu_Bond_Y","Mu_Bond_Z","|Mu_Bond(A)|","Mu_Bond_status",
        "Mu_Total_X","Mu_Total_Y","Mu_Total_Z","|Mu(A)|","Mu(A)_status",
        "K(A)","K(A)_status","K_gradient_diagnostic","T(A)","T(A)_status","R+1","R+2","Q2_electronic_frobenius"
    ]
    with path.open("w",newline="",encoding="utf-8") as fh:
        w=csv.writer(fh); w.writerow(headers)
        for A in range(mol.natm):
            p=props[A]; mp=p.get("optional_multipoles",{}) or {}
            mui=np.asarray(p.get("Mu_Intra_Vector(A)",[0,0,0]),float)
            muc=np.asarray(p.get("Mu_Charge_Vector(A)",[0,0,0]),float)
            mub=np.asarray(p.get("Mu_Bond_Vector(A)",[0,0,0]),float)
            mut=np.asarray(p.get("Mu_Total_Vector(A)",[0,0,0]),float)
            row=[f"{mol.atom_pure_symbol(A)}{A+1}",A+1,p.get("q(A)"),p.get("N(A)"),p.get("DelSqRho_integral(A)"),p.get("L(A)"),p.get("LI(A)"),p.get("%Loc(A)"),p.get("DI_sum(A)"),p.get("DI_delocalized_population(A)"),p.get("%Deloc(A,A')"),p.get("%Loc_plus_%Deloc_error"),
                 p.get("volume_grid_domain_bohr3"),mui[0],mui[1],mui[2],p.get("|Mu_Intra(A)|"),muc[0],muc[1],muc[2],p.get("|Mu_Charge(A)|"),mub[0],mub[1],mub[2],p.get("|Mu_Bond(A)|"),p.get("Mu_Bond_status"),mut[0],mut[1],mut[2],p.get("|Mu(A)|"),p.get("Mu(A)_status"),p.get("K(A)"),p.get("K(A)_status"),p.get("K_gradient_diagnostic"),p.get("T(A)"),p.get("T(A)_status"),mp.get("R+1"),mp.get("R+2"),mp.get("electronic_quadrupole_frobenius")]
            w.writerow([f"{x:.12g}" if isinstance(x,(float,np.floating)) and np.isfinite(x) else x for x in row])

def _atomic_write_text(path: Path, text_data: str):
    """Atomically write UTF-8 text with fsync and same-directory replace."""
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+f".tmp.{os.getpid()}.{threading.get_ident()}")
    try:
        with tmp.open("w",encoding="utf-8") as fh:
            fh.write(text_data); fh.flush(); os.fsync(fh.fileno())
        os.replace(tmp,path)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except Exception:
            pass
        raise


def _atomic_write_json(path: Path, payload):
    """Global atomic JSON writer used by module-level QTAIM stages."""
    _atomic_write_text(path, json.dumps(payload, indent=2, sort_keys=True,
        default=lambda x: x.tolist() if isinstance(x,np.ndarray) else str(x)))


def _atomic_savez_compressed(path: Path, **arrays) -> None:
    """Atomically persist a compressed NumPy NPZ archive and fsync it before replace.

    This helper is intentionally module-level because checkpoint writers may be
    nested inside ``main_workflow`` while the symbol-contract audit resolves
    globals from the function bytecode.  The temporary file lives beside the
    destination so ``os.replace`` is atomic on the same filesystem.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}.{threading.get_ident()}.npz")
    try:
        with tmp.open("wb") as fh:
            np.savez_compressed(fh, **arrays)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except Exception:
            pass
        raise


def _ias_surface_from_points(pair, V, LO, HI, args):
    """Build a fallback IAS patch with quality-aware 2-D Delaunay triangulation.

    Production adaptive refinement uses conforming edge splits and therefore does not
    call this routine after level 0. This function remains for checkpoint recovery and
    legacy boundary-only construction; QJ is only a last resort and every triangle is
    subjected to an explicit quality test.
    """
    V=np.asarray(V,float); LO=np.asarray(LO,float); HI=np.asarray(HI,float)
    if V.ndim!=2 or V.shape[1]!=3 or len(V)<3 or LO.shape!=V.shape or HI.shape!=V.shape:
        return None
    c=V.mean(axis=0)
    try:
        _,_,vh=np.linalg.svd(V-c,full_matrices=False); B=vh[:2].T
    except Exception:
        return None
    if B.shape!=(3,2) or not np.all(np.isfinite(B)): return None
    uv=(V-c)@B
    tri=None
    try:
        from scipy.spatial import Delaunay
        tri=Delaunay(uv,qhull_options='Qbb Qc Qz Q12').simplices.astype(np.int32)
    except Exception:
        try:
            from scipy.spatial import Delaunay
            tri=Delaunay(uv).simplices.astype(np.int32)
        except Exception:
            try:
                from scipy.spatial import Delaunay
                tri=Delaunay(uv,qhull_options='QJ Qbb Qc Qz Q12').simplices.astype(np.int32)
            except Exception:
                tri=np.empty((0,3),np.int32)
    good=[]
    max_aspect=float(getattr(args,'ias_max_aspect',2.5)); min_angle=float(getattr(args,'ias_min_triangle_angle_deg',18.0))
    for t in tri:
        q0,q1,q2=V[t[0]],V[t[1]],V[t[2]]; cr=np.cross(q1-q0,q2-q0); area=0.5*float(np.linalg.norm(cr))
        if area<=1e-14: continue
        edges=[float(np.linalg.norm(q1-q0)),float(np.linalg.norm(q2-q1)),float(np.linalg.norm(q0-q2))]
        aspect=max(edges)/max(min(edges),1e-15); amin=_ias_triangle_min_angle_deg(q0,q1,q2)
        if aspect>max_aspect*1.5 or amin<min_angle*0.5:
            continue
        good.append(t)
    tri=np.asarray(good,np.int32) if good else np.empty((0,3),np.int32)
    if len(tri)<max(1,int(0.5*len(uv))):
        return None
    return {'pair':tuple(map(int,pair)),'origin':c.tolist(),'basis':B.tolist(),
            'vertices':V.tolist(),'triangles':tri.tolist(),'side_lo':LO.tolist(),'side_hi':HI.tolist(),
            'update_mode':'legacy_quality_checked_triangulation'}

def write_pair_csv(path,props,mol):
    """Write pair_DI.csv: DI(A,B), %delocalization and bond dipoles for every atom pair."""
    with path.open("w",newline="",encoding="utf-8") as fh:
        fields=["Atom A","Atom B","DI(A,B)","DI(A,B)/2","%Deloc(A,B)","%Deloc(B,A)","Mu_Bond(A|B)_X","Mu_Bond(A|B)_Y","Mu_Bond(A|B)_Z","|Mu_Bond(A|B)|","Mu_Bond(A|B)_status","BCP","BondPath"]
        w=csv.DictWriter(fh,fieldnames=fields); w.writeheader()
        for A in range(mol.natm):
            for B in range(A+1,mol.natm):
                di=float(props[A][f"DI({A+1},{B+1})"])
                pctA=float(props[A][f"%Deloc({A+1},{B+1})"])
                pctB=float(props[B][f"%Deloc({B+1},{A+1})"])
                w.writerow({
                    "Atom A":f"{mol.atom_pure_symbol(A)}{A+1}",
                    "Atom B":f"{mol.atom_pure_symbol(B)}{B+1}",
                    "DI(A,B)":f"{di:.12g}",
                    "DI(A,B)/2":f"{0.5*di:.12g}",
                    "%Deloc(A,B)":f"{pctA:.12g}",
                    "%Deloc(B,A)":f"{pctB:.12g}",
                    "Mu_Bond(A|B)_X":None,"Mu_Bond(A|B)_Y":None,"Mu_Bond(A|B)_Z":None,"|Mu_Bond(A|B)|":None,
                    "Mu_Bond(A|B)_status":"NOT_VALIDATED",
                    "BCP":props[A].get(f"BCP({A+1},{B+1})"),
                    "BondPath":props[A].get(f"BondPath({A+1},{B+1})")
                })

def write_json(path,payload):
    """Write ``payload`` as indented, key-sorted JSON (numpy arrays become lists)."""
    path.write_text(json.dumps(payload,indent=2,sort_keys=True,default=lambda x:x.tolist() if isinstance(x,np.ndarray) else str(x)),encoding="utf-8")
