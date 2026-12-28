# CATRINA engine, part p43_catrina_analysis_services_5: CATRINA analysis services: property grids on planes, cube files, atomic Laplacian | 5
# Executed by catrina/engine/core.py into the namespace of catrina.engine.core (original lines 62729-65801 of the single-file engine); not a module of its own. Edit it as part of core.
from __future__ import annotations

def _ias_trace_paths_scalar_reference(field_obj, starts, args, envelope, path_step, maxsteps, *, target_radius=None, target_nuclei=None):
    """Small scalar fallback used by the batched IAS path accelerator."""
    paths=[]; records=[]
    for i,x0 in enumerate(np.asarray(starts,float)):
        x=np.asarray(x0,float).copy(); path=[x.copy()]; h=float(path_step); rho_start=np.nan; rho_last=np.nan; gmin=np.inf; term="MAX_STEPS"; arc=0.0
        for _ in range(int(maxsteps)):
            rr,g=_ias_gradient_values(field_obj,x[None,:],args); rho=float(rr[0]); g=np.asarray(g,float)[0]; gn=float(np.linalg.norm(g))
            rho_start=rho if not np.isfinite(rho_start) else rho_start; rho_last=rho; gmin=min(gmin,gn)
            if target_radius is not None and target_nuclei is not None:
                nuc=np.asarray(target_nuclei,float)
                if nuc.ndim==2 and nuc.shape[1]==3 and len(nuc):
                    if float(np.min(np.linalg.norm(x[None,:]-nuc,axis=1))) >= float(target_radius):
                        term="INTEGRATION_RADIUS"; break
            elif rho<=float(envelope):
                term="RHO_ENVELOPE"; break
            if not np.isfinite(rho) or gn<=1e-14: term="GRADIENT_FLOOR"; break
            k1=-g/max(gn,1e-30); accepted=False
            local=h
            for _ls in range(12):
                xt=x+local*k1
                rr2,g2=_ias_gradient_values(field_obj,xt[None,:],args); rho2=float(rr2[0]); g2=np.asarray(g2,float)[0]; gn2=float(np.linalg.norm(g2))
                if gn2>1e-14 and np.isfinite(rho2):
                    k2=-g2/gn2; xtrial=x+0.5*local*(k1+k2); rr3,_=_ias_gradient_values(field_obj,xtrial[None,:],args); rho3=float(rr3[0])
                    if np.isfinite(rho3) and rho3<=rho+max(1e-12,1e-10*max(abs(rho),1.0)):
                        xnew=xtrial; accepted=True; break
                local*=0.5
            if not accepted: term="BACKTRACK_FAIL"; break
            dx=float(np.linalg.norm(xnew-x)); x=xnew; path.append(x.copy()); arc+=dx
            h=min(float(path_step),max(1e-6,local*1.15))
        paths.append(np.asarray(path,float))
        records.append({"path_index":int(i+1),"termination":term,"steps":max(0,len(path)-1),"arc":arc,"rho_start":rho_start,"rho_end":rho_last,"grad_min":gmin,"target_radius":float(target_radius) if target_radius is not None else None,"batch_integrator":False})
    return paths,records


def _qtaim_ias_trial_cache_key(args, state_fp, input_mesh, pair, level, ntheta, nlev, span_est, path_step):
    """Cache key of one IAS trial surface (pair, level, angular/path sampling, domain policy)."""
    return _qtaim_cache_hash({
        "schema":QTAIM_IAS_TRIAL_CACHE_SCHEMA,"state_fp":str(state_fp),"level":int(level),"pair":list(pair),
        "ias_domain_policy_revision":QTAIM_IAS_DOMAIN_POLICY_REVISION,
        "ias_geometry_contract_revision":IAS_GEOMETRY_CONTRACT_REVISION,
        "input_mesh_fp":_qtaim_mesh_collection_fingerprint([input_mesh]),"ntheta":int(ntheta),"nlev":int(nlev),
        "finite_domain_sampling_step_cap":float(getattr(args,"_qtaim_finite_domain_sampling_step_cap",0.0)),
        "finite_domain_target_levels":int(getattr(args,"_qtaim_finite_domain_target_levels",0)),
        "span":float(span_est),"path_step":float(path_step),"envelope":float(getattr(args,"ias_proaim_infinite_density_rho_cutoff",1e-10) if bool(getattr(args,"qtaim_aimall_observable_fidelity",True)) else getattr(args,"ias_envelope_rho_tol",1e-3)),
        "path_target_radius":_qtaim_ias_path_target_policy(
            args,
            getattr(args,"_qtaim_ias_continuation_target_radius_override",
                    _qtaim_authoritative_domain_contract(args).get("R_IAS_target",0.0))
        ),
        "ias_open_ray_completion":bool(getattr(args,"qtaim_ias_allow_small_system_open_ray_completion",True)),
        "integration_radius_margin":float(getattr(args,"qtaim_ias_integration_radius_margin",0.30)),
        "integration_max_growth_levels":int(getattr(args,"qtaim_ias_integration_max_growth_levels",48)),
        "max_steps":int(getattr(args,"grid_max_steps",4000)),"target_spacing":float(getattr(args,"ias_target_spacing",0.15)),
        "adaptive_angular_spacing":bool(getattr(args,"ias_adaptive_angular_spacing",True)),
        "spacing_planner_schema":"fresh-vertex-spacing-v2",
        "aimall_observable_fidelity":bool(getattr(args,"qtaim_aimall_observable_fidelity",True)),
        "proaim_infinite_density_rho_cutoff":float(getattr(args,"ias_proaim_infinite_density_rho_cutoff",1e-10)),
        "proaim_surface_path_step":float(getattr(args,"ias_proaim_surface_path_step",2.5e-2)),
        "proaim_surface_path_max_points":int(getattr(args,"ias_proaim_surface_path_max_points",600)),
        "proaim_initial_trajectories":int(getattr(args,"ias_proaim_initial_trajectories",83)),
        "proaim_max_surface_trajectory_spacing":float(getattr(args,"ias_proaim_max_surface_trajectory_spacing",0.30)),
        "proaim_triangulation_spacing":float(getattr(args,"ias_proaim_triangulation_spacing",2.5e-2)),
        "proaim_micro_insertion_limit":int(getattr(args,"ias_proaim_micro_insertion_limit",167)),
        "angular_spacing_safety":float(getattr(args,"ias_angular_spacing_safety",1.05)),
"local_spacing_outlier_p95_factor":float(getattr(args,"ias_local_spacing_outlier_p95_factor",1.35)),
        "max_angular_points":int(getattr(args,"ias_gradient_regeneration_max_angular_points",DEFAULTS["ias_gradient_regeneration_max_angular_points"])),
        "integrator":str(getattr(args,"ias_gradient_path_integrator","geometric_rk2")),
        "dp54_atol":float(getattr(args,"ias_dp54_atol",2e-8)),
        "dp54_rtol":float(getattr(args,"ias_dp54_rtol",2e-7)),
        "dp54_hmin":float(getattr(args,"ias_dp54_min_step",1e-4)),
        "dp54_hmax":float(getattr(args,"ias_dp54_max_step",0.15)),
        "geometric_rk2_min_step":float(getattr(args,"ias_geometric_rk2_min_step",1e-3)),
        "geometric_rk2_tangent_cos_min":float(getattr(args,"ias_geometric_rk2_tangent_cos_min",0.98)),
        "geometric_rk2_max_retries":int(getattr(args,"ias_geometric_rk2_max_retries",12)),
        "geometric_rk2_tail_grad_threshold":float(getattr(args,"ias_geometric_rk2_tail_grad_threshold",1e-10)),
        "geometric_rk2_tail_rho_abs_tol":float(getattr(args,"ias_geometric_rk2_tail_rho_increase_abs_tol",1e-15)),
        "geometric_rk2_tail_rho_rel_tol":float(getattr(args,"ias_geometric_rk2_tail_rho_increase_rel_tol",1e-8)),
        "geometric_rk2_tail_radius_tol":float(getattr(args,"ias_geometric_rk2_tail_radius_increase_tol",1e-10)),
        "path_fallback_continuation":bool(getattr(args,"qtaim_ray_path_fallback_continuation",True)),
        "path_fallback_probe_count":int(getattr(args,"qtaim_ray_path_fallback_probe_count",4)),
        "path_fallback_probe_min_success_fraction":float(getattr(args,"qtaim_ray_path_fallback_probe_min_success_fraction",0.75)),
        "path_fallback_min_steps":int(getattr(args,"qtaim_ray_path_fallback_min_steps",256)),
        "path_fallback_max_steps_cap":int(getattr(args,"qtaim_ray_path_fallback_max_steps_cap",6000)),
        "path_fallback_budget_safety":float(getattr(args,"qtaim_ray_path_fallback_budget_safety",12.0)),
        "path_fallback_join_tol":float(getattr(args,"qtaim_ray_path_fallback_join_tol",1e-8)),
        "rk2_tail_grad_threshold":float(getattr(args,"ias_geometric_rk2_tail_grad_threshold",1e-10)),
        "rk2_tail_min_step":float(getattr(args,"ias_geometric_rk2_tail_min_step",1e-5)),
        "finite_domain_recovery_parameterization":"normalized_gradient_arclength",
        "finite_domain_recovery_integrator":"tail-step-doubling-Heun",
        "tail_resolution_controller_enabled":bool(getattr(args,"qtaim_tail_resolution_controller_enabled",DEFAULTS["qtaim_tail_resolution_controller_enabled"])),
        "tail_resolution_probe_cos_min":float(getattr(args,"qtaim_tail_resolution_probe_cos_min",DEFAULTS["qtaim_tail_resolution_probe_cos_min"])),
        "tail_resolution_probe_derivative_rel_tol":float(getattr(args,"qtaim_tail_resolution_probe_derivative_rel_tol",DEFAULTS["qtaim_tail_resolution_probe_derivative_rel_tol"])),
        "tail_resolution_probe_defect_fraction":float(getattr(args,"qtaim_tail_resolution_probe_defect_fraction",DEFAULTS["qtaim_tail_resolution_probe_defect_fraction"])),
        "tail_direction_defect_hard_gate":bool(getattr(args,"qtaim_tail_direction_defect_hard_gate",DEFAULTS["qtaim_tail_direction_defect_hard_gate"])),
        "tail_direction_stage_cos_hard_min":float(getattr(args,"qtaim_tail_direction_stage_cos_hard_min",DEFAULTS["qtaim_tail_direction_stage_cos_hard_min"])),
        "tail_state_commit_semantics":"candidate_validate_domain_field_then_commit",
        "gradient_direction_floor":float(getattr(args,"ias_geometric_rk2_gradient_direction_floor",1e-18)),
        "tail_local_error_tol":float(getattr(args,"ias_geometric_rk2_tail_local_error_tol",3.0e-3)),
        "tail_step_doubling_factor":float(getattr(args,"ias_geometric_rk2_tail_step_doubling_factor",0.5)),
        "tail_max_step_doublings":int(getattr(args,"ias_geometric_rk2_tail_max_step_doublings",8)),
        "tail_endpoint_field_tol":float(getattr(args,"ias_geometric_rk2_tail_endpoint_field_tol",1e-12)),
        "domain_bisection_steps":int(getattr(args,"ias_dp54_domain_bisection_steps",24)),
        "domain_bisection_tol":float(getattr(args,"ias_dp54_domain_bisection_tol",1e-9)),
    })


def _qtaim_safe_float(value, default=np.nan):
    """Convert optional persisted numeric metadata without ever propagating None."""
    if value is None:
        return float(default)
    try:
        x=float(value)
    except (TypeError, ValueError):
        return float(default)
    return float(x) if np.isfinite(x) else float(default)

def _qtaim_ias_resolve_growth_ring_radius(raw, args=None, *, fallback=None, target_spacing=None):
    """Resolve optional IAS growth-ring metadata without propagating None/NaN."""
    if fallback is None:
        fallback=float(getattr(args,"ias_bcp_ring_radius",0.05)) if args is not None else 0.05
    if target_spacing is None:
        target_spacing=float(getattr(args,"ias_target_spacing",0.15)) if args is not None else 0.15
    try:
        r=float(raw) if raw is not None else float(fallback)
    except (TypeError,ValueError):
        r=float(fallback)
    if not np.isfinite(r) or r<=0.0:
        r=float(fallback)
    try:
        ts=float(target_spacing)
    except (TypeError,ValueError):
        ts=0.15
    if not np.isfinite(ts) or ts<=0.0:
        ts=0.15
    return float(min(max(1.0e-4,r),0.25*ts))


def _qtaim_ias_trial_cache_load(args, cache_root, key):
    """Load a cached IAS trial surface with its topology metadata (None if stale)."""
    if cache_root is None or not bool(getattr(args,"qtaim_ias_trial_cache_persist",True)): return None
    d=cache_root/"ias_trials"; path=d/f"trial_{key[:20]}.npz"; meta=d/f"trial_{key[:20]}.json"
    data,m=_qtaim_load_npz_cache(path,meta,QTAIM_IAS_TRIAL_CACHE_SCHEMA,key,args)
    if data is None: return None
    if m.get("ias_domain_policy_revision")!=QTAIM_IAS_DOMAIN_POLICY_REVISION:
        return None
    if "bcp_center_vertex" not in m or "periodic_closed" not in m:
        return None      # old entry without topology metadata: rebuild
    try:
        out={"pair":tuple(np.asarray(data["pair"],np.int32).tolist()),"vertices":np.asarray(data["vertices"],float),"triangles":np.asarray(data["triangles"],np.int32),
             "bcp_center_vertex":int(m["bcp_center_vertex"]),"periodic_closed":bool(m["periodic_closed"]),
             "periodic_cut_edge_index":m.get("periodic_cut_edge_index"),
             "periodic_extra_cut_edge_indices":[int(x) for x in (m.get("periodic_extra_cut_edge_indices") or [])],
             "bcp_fan_triangles":int(m.get("bcp_fan_triangles",0) or 0),
             "path_termination_counts":dict(m.get("path_termination_counts",{}) or {}),
             "side_lo":np.asarray(data["side_lo"],float),"side_hi":np.asarray(data["side_hi"],float),"growth_levels":int(m["growth_levels"]),"angular_points":int(m["angular_points"]),
             "growth_ring_radius":float(m["growth_ring_radius"]),"growth_step":_qtaim_safe_float(m.get("growth_step"), getattr(args,"ias_gradient_path_step",0.05)),"generation_span":_qtaim_safe_float(m.get("generation_span"), 0.0),
             "growth_basis_u":list(m.get("growth_basis_u",[])),"growth_basis_v":list(m.get("growth_basis_v",[])),"growth_basis_w":list(m.get("growth_basis_w",[])),
             "tail_handoff":bool(m.get("tail_handoff",False)),
             "tail_handoff_status":m.get("tail_handoff_status"),
             "tail_handoff_target_radius":m.get("tail_handoff_target_radius"),
             "tail_handoff_radius_min":m.get("tail_handoff_radius_min"),
             "tail_handoff_radius_max":m.get("tail_handoff_radius_max"),
             "tail_handoff_rho_max":m.get("tail_handoff_rho_max"),
             "tail_handoff_grad_min":m.get("tail_handoff_grad_min"),
             "tail_handoff_capture_required":bool(m.get("tail_handoff_capture_required",False)),
             "update_mode":"bcp_gradient_regeneration","cache_hit":True,"ias_path_coverage_certificate":m.get("ias_path_coverage_certificate"),"ias_path_coverage_pass":bool(m.get("ias_path_coverage_pass",False))}
        if (
            bool(getattr(args,"strict",False))
            and bool(getattr(args,"qtaim_ias_require_complete_path_coverage",True))
            and not bool(_qtaim_ias_small_system_open_ray_mode(args))
            and not bool(out.get("ias_path_coverage_pass",False))
        ):
            return None
        return out
    except Exception:
        return None


def _qtaim_ias_trial_cache_save(args, cache_root, key, mesh):
    """Save an IAS trial surface and its topology/growth metadata."""
    if cache_root is None or not bool(getattr(args,"qtaim_ias_trial_cache_persist",True)): return
    d=cache_root/"ias_trials"; d.mkdir(parents=True,exist_ok=True); path=d/f"trial_{key[:20]}.npz"; meta=d/f"trial_{key[:20]}.json"
    v=np.asarray(mesh["vertices"],float); t=np.asarray(mesh["triangles"],np.int32); lo=np.asarray(mesh.get("side_lo",[]),float); hi=np.asarray(mesh.get("side_hi",[]),float)
    if _qtaim_save_npz_cache(path,args,pair=np.asarray(mesh.get("pair",(-1,-1)),np.int32),vertices=v,triangles=t,side_lo=lo,side_hi=hi):
        _qtaim_save_json_cache(meta,{"schema":QTAIM_IAS_TRIAL_CACHE_SCHEMA,"cache_key":key,"ias_domain_policy_revision":QTAIM_IAS_DOMAIN_POLICY_REVISION,"growth_levels":int(mesh.get("growth_levels",0)),"angular_points":int(mesh.get("angular_points",0)),
                                     "growth_ring_radius":_qtaim_ias_resolve_growth_ring_radius(mesh.get("growth_ring_radius",None),args),"growth_step":float(mesh.get("growth_step",0.0)),"generation_span":float(mesh.get("generation_span",0.0)),
                                     "growth_basis_u":mesh.get("growth_basis_u",[]),"growth_basis_v":mesh.get("growth_basis_v",[]),"growth_basis_w":mesh.get("growth_basis_w",[]),
                                     "tail_handoff":bool(mesh.get("tail_handoff",False)),
                                     "tail_handoff_status":mesh.get("tail_handoff_status"),
                                     "tail_handoff_target_radius":mesh.get("tail_handoff_target_radius"),
                                     "tail_handoff_radius_min":mesh.get("tail_handoff_radius_min"),
                                     "tail_handoff_radius_max":mesh.get("tail_handoff_radius_max"),
                                     "tail_handoff_rho_max":mesh.get("tail_handoff_rho_max"),
                                     "tail_handoff_grad_min":mesh.get("tail_handoff_grad_min"),
                                     "tail_handoff_capture_required":bool(mesh.get("tail_handoff_capture_required",False)),
                                     "ias_path_coverage_certificate":mesh.get("ias_path_coverage_certificate"),
                                     "ias_path_coverage_pass":bool(mesh.get("ias_path_coverage_pass",False)),
                                     # topology metadata is part of the cached mesh.  A cache hit
                                     # previously returned vertices/triangles without bcp_center_vertex and
                                     # seam cuts, so the boundary-role certificate mis-indexed every ring.
                                     "bcp_center_vertex":int(mesh.get("bcp_center_vertex",-1)),
                                     "periodic_closed":bool(mesh.get("periodic_closed",True)),
                                     "periodic_cut_edge_index":(None if mesh.get("periodic_cut_edge_index") is None else int(mesh.get("periodic_cut_edge_index"))),
                                     "periodic_extra_cut_edge_indices":[int(x) for x in (mesh.get("periodic_extra_cut_edge_indices") or [])],
                                     "bcp_fan_triangles":int(mesh.get("bcp_fan_triangles",0) or 0),
                                     "path_termination_counts":dict(mesh.get("path_termination_counts",{}) or {}),
                                     "file":{"path":str(path),"size_bytes":int(path.stat().st_size),"sha256":sha256_file(path)}},args)


def _ias_parameter_space_identity(old_meshes, new_meshes, common_theta=64, common_s=32):
    """Diagnostic correspondence of ruled IAS surfaces in (theta, s/L)."""
    try:
        if len(old_meshes)!=len(new_meshes) or not old_meshes:
            return {"status":"FAIL","reason":"MESH_COUNT_MISMATCH"}
        comps=[]
        theta=np.linspace(0.0,2*np.pi,max(4,int(common_theta)),endpoint=False)
        sgrid=np.linspace(0.0,1.0,max(2,int(common_s)))

        def interp(grid,nang,ns):
            out=np.empty((len(sgrid),len(theta),3),float)
            for si,sv in enumerate(sgrid):
                rr=sv*(ns-1); i0=int(np.floor(rr)); i1=min(i0+1,ns-1); ar=rr-i0
                for ti,tv in enumerate(theta):
                    aa=(tv/(2*np.pi))*nang
                    j0=int(np.floor(aa))%nang; j1=(j0+1)%nang; at=aa-np.floor(aa)
                    p0=(1-at)*grid[i0,j0]+at*grid[i0,j1]
                    p1=(1-at)*grid[i1,j0]+at*grid[i1,j1]
                    out[si,ti]=(1-ar)*p0+ar*p1
            return out

        for old,new in zip(old_meshes,new_meshes):
            Vo=np.asarray(old.get("vertices",[]),float); Vn=np.asarray(new.get("vertices",[]),float)
            no=int(old.get("angular_points",0)); nn=int(new.get("angular_points",0))
            so=int(old.get("growth_levels",0)); sn=int(new.get("growth_levels",0))
            if min(no,nn,so,sn)<2 or len(Vo)<no*so or len(Vn)<nn*sn:
                return {"status":"FAIL","reason":"INVALID_RULED_MESH"}
            A=interp(Vo[:no*so].reshape(so,no,3),no,so)
            B=interp(Vn[:nn*sn].reshape(sn,nn,3),nn,sn)
            D=np.linalg.norm(A-B,axis=2)
            comps.append({
                "old_angular_points":no,"new_angular_points":nn,
                "old_growth_levels":so,"new_growth_levels":sn,
                "rms":float(np.sqrt(np.mean(D*D))),
                "p95":float(np.quantile(D,0.95)),
                "max":float(np.max(D)),
                "common_theta":int(len(theta)),"common_s":int(len(sgrid))
            })
        return {
            "status":"PASS",
            "diagnostic_only":True,
            "comparison_mode":"PARAMETER_SPACE_THETA_NORMALIZED_ARCLENGTH",
            "rms":max(c["rms"] for c in comps),
            "p95":max(c["p95"] for c in comps),
            "max":max(c["max"] for c in comps),
            "components":comps,
        }
    except Exception as exc:
        return {"status":"FAIL","reason":f"{type(exc).__name__}: {exc}"}


def _ias_tail_handoff_identity_metrics(old_meshes, new_meshes, field_obj, args):
    """Compare only the overlapping/core part of an IAS when the new mesh extends into a tail handoff region.

    A whole-surface Hausdorff/area comparison is not meaningful when the previous
    IAS was deliberately truncated and the new mesh extends that same manifold
    into a numerically captured outer-tail region.  This certificate compares
    the common radial core only; the extension is certified separately by the
    tail-handoff metadata and the outer ray/capture audit.
    """
    try:
        if not old_meshes or not new_meshes or len(old_meshes)!=len(new_meshes):
            return {"status":"FAIL","reason":"MESH_COUNT_MISMATCH"}
        out=[]
        for old,new in zip(old_meshes,new_meshes):
            Vold=np.asarray(old.get("vertices",[]),float)
            Vnew=np.asarray(new.get("vertices",[]),float)
            if Vold.ndim!=2 or Vnew.ndim!=2 or len(Vold)==0 or len(Vnew)==0:
                return {"status":"FAIL","reason":"EMPTY_VERTICES"}
            c=np.asarray(old.get("origin_bcp",np.mean(Vold,axis=0)),float)
            rold=np.linalg.norm(Vold-c[None,:],axis=1)
            core_max=float(np.percentile(rold,99.0))
            # Include a narrow buffer so the overlap does not become artificially
            # strict because of different radial sampling.
            core_cut=core_max*(1.0+0.02)+1e-6
            mask_new=np.linalg.norm(Vnew-c[None,:],axis=1)<=core_cut
            Vcore=Vnew[mask_new]
            if len(Vcore)<max(8, int(0.5*len(Vold))):
                return {"status":"FAIL","reason":"INSUFFICIENT_CORE_OVERLAP",
                        "old_vertices":int(len(Vold)),"new_core_vertices":int(len(Vcore)),
                        "core_cut":core_cut}
            try:
                from scipy.spatial import cKDTree
                t_old=cKDTree(Vold); t_new=cKDTree(Vcore)
                d_old=t_old.query(Vcore,k=1)[0]
                d_new=t_new.query(Vold,k=1)[0]
            except Exception:
                d_old=np.min(np.linalg.norm(Vcore[:,None,:]-Vold[None,:,:],axis=2),axis=1)
                d_new=np.min(np.linalg.norm(Vold[:,None,:]-Vcore[None,:,:],axis=2),axis=1)
            rms=float(np.sqrt(np.mean(np.concatenate((d_old*d_old,d_new*d_new)))))
            haus=float(max(np.max(d_old),np.max(d_new)))
            # Compare normals only on the core vertices.
            try:
                n_old=_mesh_vertex_normals(old)
                n_new=_mesh_vertex_normals(new)
                n_new_core=n_new[mask_new]
                # nearest-neighbor normal comparison
                idx=t_old.query(Vcore,k=1)[1] if 't_old' in locals() else np.argmin(
                    np.linalg.norm(Vcore[:,None,:]-Vold[None,:,:],axis=2),axis=1)
                raw_dots=np.sum(n_new_core*n_old[idx],axis=1)
                dots=np.clip(np.abs(raw_dots),0.0,1.0)
                ang=float(np.degrees(np.max(np.arccos(dots)))) if len(dots) else float("inf")
                orient_flip_fraction=float(np.mean(raw_dots<0.0)) if len(raw_dots) else 0.0
            except Exception:
                ang=float("inf")
                orient_flip_fraction=float("nan")
            ts_old=_ias_mesh_topology_signature(old); ts_new=_ias_mesh_topology_signature(new)
            topo_same=(ts_old.get("euler_characteristic")==ts_new.get("euler_characteristic") and
                       ts_old.get("boundary_components")==ts_new.get("boundary_components") and
                       ts_old.get("connected_components")==ts_new.get("connected_components") and
                       ts_old.get("nonmanifold_edges")==ts_new.get("nonmanifold_edges"))
            out.append({
                "core_cut":core_cut,
                "old_core_radius_max":core_max,
                "old_vertices":int(len(Vold)),
                "new_core_vertices":int(len(Vcore)),
                "rms":rms,
                "hausdorff_max":haus,
                "normal_angle_max_deg":ang,
                "normal_orientation_invariant":True,
                "normal_flip_fraction":float(orient_flip_fraction),
                "topology_identity_pass":bool(topo_same),
                "topology_old":ts_old,
                "topology_new":ts_new,
            })
        rms=max(x["rms"] for x in out); haus=max(x["hausdorff_max"] for x in out)
        ang=max(x["normal_angle_max_deg"] for x in out)
        flip_fraction=max(float(x.get("normal_flip_fraction",0.0)) for x in out)
        topology_pass=all(bool(x.get("topology_identity_pass",False)) for x in out)
        old_area=0.0; new_area_core=0.0
        for old,new in zip(old_meshes,new_meshes):
            Vo=np.asarray(old["vertices"],float); To=np.asarray(old["triangles"],np.int32)
            Vn=np.asarray(new["vertices"],float); Tn=np.asarray(new["triangles"],np.int32)
            for t in To:
                cr=np.cross(Vo[int(t[1])]-Vo[int(t[0])],Vo[int(t[2])]-Vo[int(t[0])])
                old_area += 0.5*float(np.linalg.norm(cr))
            c=np.asarray(old.get("origin_bcp",np.mean(Vo,axis=0)),float)
            rold=np.linalg.norm(Vo-c[None,:],axis=1); core_cut=float(np.percentile(rold,99.0))*1.02+1e-6
            for t in Tn:
                cent=np.mean(Vn[t],axis=0)
                if float(np.linalg.norm(cent-c))<=core_cut:
                    cr=np.cross(Vn[int(t[1])]-Vn[int(t[0])],Vn[int(t[2])]-Vn[int(t[0])])
                    new_area_core += 0.5*float(np.linalg.norm(cr))
        area_rel=abs(new_area_core-old_area)/max(abs(old_area),1e-30)
        return {
            "status":"PASS",
            "rms":float(rms),
            "hausdorff_max":float(haus),
            "normal_angle_max_deg":float(ang),
            "normal_orientation_invariant":True,
            "normal_flip_fraction":float(flip_fraction),
            "area_rel_change":float(area_rel),
            "components":out,
            "comparison_mode":"CORE_OVERLAP_ONLY",
            "outer_extension_excluded":True,
            "topology_identity_pass":bool(topology_pass),
            "core_component_records":out,
        }
    except Exception as exc:
        return {"status":"FAIL","reason":f"{type(exc).__name__}: {exc}"}


def _qtaim_ias_periodic_seam_policy(
    outer_vertices,
    target_spacing,
    max_edge_factor=1.10,
    *,
    launch_angles=None,
    rcp_guidance=None,
    rcp_conditioned=False,
):
    """Classify the terminal IAS ring and detect an RCP-guided topological seam.

    The old policy treated a RCP-bearing ring as periodic unless the second-largest
    endpoint gap was also small relative to the 0.30 observable.  That criterion is
    inappropriate for a genuine topological seam: a seam can have a very large
    second-largest ordinary geometric gap while still possessing one overwhelmingly
    dominant discontinuity.  The corrected policy uses scale-free dominance plus
    independent RCP angular guidance.  The 0.30 value is never an acceptance gate.

    Backward compatibility is preserved for callers that do not provide RCP context:
    the previous isolated-edge rule remains available.
    """
    V=np.asarray(outer_vertices,float)
    base_out={
        "periodic_closed":True,
        "cut_edge_index":None,
        "reason":"insufficient_geometry",
        "seam_gap":float("nan"),
        "robust_median":float("nan"),
        "open_threshold":float("nan"),
        "second_largest_gap":float("nan"),
        "seam_mode":"PERIODIC",
        "rcp_guided":False,
        "rcp_guidance_angle":None,
        "seam_angle":None,
        "seam_angle_distance":None,
        "dominance_ratio":None,
        "median_ratio":None,
    }
    if V.ndim!=2 or V.shape[0]<3 or V.shape[1]!=3:
        return base_out
    e=np.linalg.norm(V-np.roll(V,-1,axis=0),axis=1)
    mask=np.isfinite(e)&(e>0.0)
    finite=e[mask]
    if len(finite)<3:
        out=dict(base_out)
        out["reason"]="insufficient_edges"
        return out

    max_idx=int(np.argmax(np.where(mask,e,-np.inf)))
    max_gap=float(e[max_idx])
    med=float(np.median(finite))
    sf=np.sort(finite)
    second=float(sf[-2]) if len(sf)>=2 else float(sf[-1])
    threshold=max(float(target_spacing)*float(max_edge_factor),4.0*max(med,1e-12))

    # Legacy generic isolated-edge rule.
    generic_single_outlier=bool(
        max_gap>threshold and
        second<=1.5*threshold and
        max_gap>=4.0*max(second,1e-12)
    )

    # New RCP-guided root classifier.
    # The criterion is intentionally scale-free and independent of the 0.30 observable.
    median_ratio=max_gap/max(med,1e-12)
    dominance_ratio=max_gap/max(second,1e-12)
    rcp_guided=False
    rcp_angle=None
    seam_angle=None
    seam_angle_distance=None

    if bool(rcp_conditioned):
        gids=[]
        if isinstance(rcp_guidance,dict):
            for x in (rcp_guidance.get("guidance_angles") or []):
                try:
                    xx=float(x)%(2.0*np.pi)
                except Exception:
                    continue
                if np.isfinite(xx):
                    gids.append(xx)

        if gids and launch_angles is not None:
            A=np.asarray(launch_angles,float).reshape(-1)
            if len(A)==len(V) and np.all(np.isfinite(A)):
                aa=np.mod(A,2.0*np.pi)
                j=max_idx
                a0=float(aa[j])
                a1=float(aa[(j+1)%len(aa)])
                seam_angle=float((a0+0.5*((a1-a0)%(2.0*np.pi)))%(2.0*np.pi))
                distances=[abs(((seam_angle-g+np.pi)%(2.0*np.pi))-np.pi) for g in gids]
                q=int(np.argmin(distances))
                rcp_angle=float(gids[q])
                seam_angle_distance=float(distances[q])
                angular_step=np.median(
                    np.mod(np.roll(np.sort(aa),-1)-np.sort(aa),2.0*np.pi)
                )
                angular_step=max(float(angular_step),1e-12)
                guidance_near=bool(seam_angle_distance<=3.0*angular_step)
                rcp_guided=bool(
                    max_gap>0.0 and
                    median_ratio>=20.0 and
                    dominance_ratio>=6.0 and
                    guidance_near
                )

        # Root hardening: RCP-conditioned topology already constitutes independent
        # evidence that a dominant discontinuity can be a physical seam.  If angular
        # guidance is unavailable (or the guide was not mapped in the current ring),
        # a single overwhelmingly dominant gap must not silently fall back to a
        # periodic closing edge.  The fallback remains deliberately scale-free and
        # does not use the 0.30 observable spacing as an acceptance rule.
        if bool(rcp_conditioned) and not bool(rcp_guided):
            rcp_dominant_without_angle=bool(
                max_gap>0.0 and
                median_ratio>=20.0 and
                dominance_ratio>=6.0
            )
            if rcp_dominant_without_angle:
                rcp_guided=True
                rcp_angle=None
                seam_angle=None
                seam_angle_distance=None
    periodic_closed=not bool(rcp_guided or generic_single_outlier)
    if rcp_guided:
        reason="rcp_guided_dominant_seam"
        seam_mode="RCP_GUIDED_SEAM"
    elif generic_single_outlier:
        reason="geometric_single_edge_outlier"
        seam_mode="GENERIC_SINGLE_EDGE_CUT"
    else:
        if max_gap<=threshold:
            reason="periodic"
        else:
            reason="multiple_or_nonisolated_large_gaps"
        seam_mode="PERIODIC"

    return {
        "periodic_closed":bool(periodic_closed),
        "cut_edge_index":(max_idx if not periodic_closed else None),
        "reason":reason,
        "seam_gap":max_gap,
        "robust_median":med,
        "open_threshold":threshold,
        "second_largest_gap":second,
        "seam_mode":seam_mode,
        "rcp_guided":bool(rcp_guided),
        "rcp_guidance_angle":rcp_angle,
        "seam_angle":seam_angle,
        "seam_angle_distance":seam_angle_distance,
        "dominance_ratio":float(dominance_ratio),
        "median_ratio":float(median_ratio),
    }


def _qtaim_seam_policy_cut_spec(seam_policy):
    """Cut specification (int or list) carried by a seam policy."""
    cut=seam_policy.get("cut_edge_index",None)
    extra=list(seam_policy.get("extra_cut_edge_indices",[]) or [])
    if cut is None or not extra:
        return cut
    return [int(cut)]+[int(x) for x in extra]


def _qtaim_ias_multi_rcp_seam_override(field, paths, rcp_guidance, seam_policy, V, ntheta, nlev, args, pair):
    """seams of an interatomic surface bounded by more than one RCP.

    A bond shared by two rings (fused rings: naphthalene C9-C10) or by two faces of a
    cage (tetrahedrane, cubane, P4, closo-boranes) has an IAS bounded by one RCP seam
    per ring: across each seam the BCP lanes leave the RCP along opposite directions of
    its unstable axis e1 (to infinity on both sides for a planar ring; to infinity on
    one side and to the cage critical point on the other for a cage face).  The single
    dominant-gap classifier cannot represent two equal seams, so every seam is located
    physically: the angular edge between adjacent lanes j, j+1 that end on opposite
    sides of the RCP's e1 plane while one of them passes within
    ias_rcp_seam_detect_radius of that RCP.  When at least two distinct RCPs produce a
    seam, all of them are cut (no other edge is removed) and the remaining side strips
    must be free of zero-area triangles.  Sheets with a single seam are untouched."""
    try:
        if not isinstance(rcp_guidance,dict) or not bool(rcp_guidance.get("rcp_conditioned",False)):
            return seam_policy
        items=[it for it in (rcp_guidance.get("associated_rcps") or []) if it.get("position") is not None]
        n=int(ntheta)
        if len(items)<2 or len(paths)!=n or n<4:
            return seam_policy
        P=[np.asarray(p,float) for p in paths]
        ends=np.asarray([p[-1] for p in P],float)
        thr=float(getattr(args,"ias_rcp_seam_detect_radius",0.05))
        seams={}
        for it in items:
            c=np.asarray(it["position"],float)
            _,_,hc,_=field.derivatives(c[None,:])
            ev,evec=np.linalg.eigh(np.asarray(hc[0],float))
            if not (ev[0]<0.0<ev[1]):
                continue
            e1=evec[:,0]
            side=np.sign((ends-c[None,:])@e1)
            dmin=np.asarray([float(np.min(np.linalg.norm(p-c[None,:],axis=1))) for p in P])
            best=None
            for j in range(n):
                k=(j+1)%n
                if side[j]*side[k]<0.0 and min(dmin[j],dmin[k])<=thr:
                    sc=float(min(dmin[j],dmin[k]))
                    if best is None or sc<best[1]:
                        best=(int(j),sc)
            if best is not None:
                seams[int(it.get("rcp_index",-1))]=best
        cuts=sorted({j for j,_ in seams.values()})
        if len(seams)<2 or len(cuts)<2:
            return seam_policy
        ztol=float(getattr(args,"qtaim_mesh_zero_area_tol",1e-14))
        Vv=np.asarray(V,float); levels=int(nlev)
        E=np.asarray(_ias_ring_edge_indices(n,False,cuts),np.int32)
        bad=0
        if len(E) and levels>=2:
            lev=np.arange(levels-1,dtype=np.int32)[:,None]
            a=1+lev*n+E[None,:]; b=1+lev*n+((E+1)%n)[None,:]
            cc=1+(lev+1)*n+((E+1)%n)[None,:]; d=1+(lev+1)*n+E[None,:]
            for t in (np.stack((a,b,cc),axis=2).reshape(-1,3),np.stack((a,cc,d),axis=2).reshape(-1,3)):
                Q=Vv[t]; ar=np.linalg.norm(np.cross(Q[:,1]-Q[:,0],Q[:,2]-Q[:,0]),axis=1)
                bad+=int(np.count_nonzero((~np.isfinite(ar))|(ar<=ztol)))
        out=dict(seam_policy)
        out.update({
            "periodic_closed":False,
            "cut_edge_index":int(cuts[0]),
            "extra_cut_edge_indices":[int(x) for x in cuts[1:]],
            "rcp_guided":True,
            "geometry_validated":bool(bad==0),
            "geometry_validation_status":"PASS" if bad==0 else "NO_GEOMETRICALLY_VALID_CANDIDATE",
            "geometry_validation_candidates":[{"cut_edge_index":int(x)} for x in cuts],
            "seam_mode":"RCP_MULTI_SEAM",
            "reason":"multi_rcp_bounded_sheet",
            "multi_seam_rcps":{str(k):{"cut_edge_index":int(v[0]),"closest_lane_distance":float(v[1])} for k,v in seams.items()},
            "multi_seam_zero_area_triangles":int(bad),
        })
        log(f"IAS multi-RCP seam: pair={tuple(pair)} seams={len(cuts)} cuts={cuts} "
            f"rcps={{{', '.join(f'{k}:{v[1]:.1e}' for k,v in seams.items())}}} zero_area={bad}",
            "QTAIM" if bad==0 else "WARN")
        return out
    except Exception as exc:
        log(f"IAS multi-RCP seam detection skipped: {type(exc).__name__}: {exc}","WARN")
        return seam_policy


_QTAIM_PRUNABLE_LANE_ORIGINS={"RCP_SEPARATRIX_BISECTION","RCP_HOLE_FILL","RCP_TARGETED_MAX_SPACING_REFINEMENT"}


def _qtaim_ias_prune_coalescing_lanes(R, records, args, pair=None, label="one-shot", paths=None, rcp_guidance=None, field=None):
    """remove lanes that coalesce with a neighbour along an RCP unstable axis.

    Every lane that passes close to an RCP leaves it along the RCP's unstable (e3) axis,
    and the transverse directions are attracting for the descent, so lanes on the same
    side converge onto the axis exponentially; far along the axis two of them become
    collinear and the strip between them degenerates into zero-area triangles (benzene:
    lanes 5e-4 and 9e-4 bohr from the RCP).  The sheet between them is a sliver of
    vanishing width there, so one of the two carries no geometry and is removed.
    The seam carriers - on each side of every bounding RCP the lane that passes closest
    to it (within ias_rcp_seam_detect_radius) - are never removed: they bound the seam
    and removing them opens a hole around the RCP.  Among the removable lanes of a
    degenerate strip the one closer to the RCP (more axis-hugging, least distinct from
    the carrier) goes first.  R is (levels, lanes, 3); returns (R, kept, removed)."""
    R=np.asarray(R,float)
    kept=list(range(R.shape[1]))
    removed=[]
    thr=float(getattr(args,"ias_lane_coalescence_area_tol",1.0e-12))
    if R.ndim!=3 or R.shape[0]<2 or R.shape[1]<4:
        return R,kept,removed
    n0=R.shape[1]
    dmin=np.full(n0,np.inf); protected=set()
    try:
        if paths is not None and isinstance(rcp_guidance,dict) and field is not None and len(paths)==n0:
            P=[np.asarray(q,float) for q in paths]
            ends=np.asarray([q[-1] for q in P],float)
            det=float(getattr(args,"ias_rcp_seam_detect_radius",0.05))
            for it in (rcp_guidance.get("associated_rcps") or []):
                if it.get("position") is None:
                    continue
                c=np.asarray(it["position"],float)
                d=np.asarray([float(np.min(np.linalg.norm(q-c[None,:],axis=1))) for q in P])
                dmin=np.minimum(dmin,d)
                _,_,hc,_=field.derivatives(c[None,:])
                ev,evec=np.linalg.eigh(np.asarray(hc[0],float))
                if not (ev[0]<0.0<ev[1]):
                    continue
                side=np.sign((ends-c[None,:])@evec[:,0])
                for sg in (-1.0,1.0):
                    idx=np.flatnonzero((side==sg)&(d<=det))
                    if len(idx):
                        protected.add(int(idx[np.argmin(d[idx])]))
    except Exception as exc:
        log(f"IAS coalescing-lane pruning: seam-carrier detection failed ({type(exc).__name__}: {exc}); only inserted lanes are removable","WARN")
    def _removable(i):
        if i in protected:
            return False
        if paths is None:
            return str((records[i] or {}).get("trajectory_origin","")) in _QTAIM_PRUNABLE_LANE_ORIGINS
        return True
    for _it in range(int(getattr(args,"ias_lane_coalescence_max_removals",64))):
        n=R.shape[1]
        if n<4:
            break
        a=R[:-1]; b=np.roll(R[:-1],-1,axis=1); c=np.roll(R[1:],-1,axis=1); d=R[1:]
        ar1=np.linalg.norm(np.cross(b-a,c-a),axis=2); ar2=np.linalg.norm(np.cross(c-a,d-a),axis=2)
        bad=np.flatnonzero(np.any((ar1<=thr)|(ar2<=thr),axis=0))
        target=None
        for jj in bad.tolist():
            kk=(jj+1)%n
            cand=[x for x in (jj,kk) if _removable(kept[x])]
            if cand:
                target=min(cand,key=lambda x:float(dmin[kept[x]]))
                break
        if target is None:
            break
        removed.append(int(kept[target]))
        R=np.delete(R,target,axis=1); del kept[target]
    if removed:
        log(f"IAS coalescing-lane pruning ({label}): pair={tuple(pair) if pair is not None else None} removed={len(removed)} "
            f"lanes={removed[:16]} seam_carriers={sorted(protected)} (lanes collinear with a neighbour along an RCP axis)","QTAIM")
    return R,kept,removed


def _qtaim_ias_geometry_validated_seam_cut(
    vertices, ntheta, nlev, seam_policy, launch_angles=None, rcp_guidance=None,
    zero_tol=1e-14, search_radius=3,
):
    """Validate/select an RCP seam against the actual 3-D IAS strip geometry.

    The RCP classifier identifies the *topological neighborhood* of a seam.  The
    final cut index is then selected from a bounded angular neighborhood by testing
    the real triangulation.  This prevents an off-by-one (or one-cell) seam placement
    from leaving a twisted/degenerate quad immediately adjacent to the nominal cut.

    Scientific invariants:
      * only RCP-conditioned seams enter this selector;
      * exactly one angular edge is removed;
      * no area tolerance is changed;
      * no triangle is deleted by geometry heuristics after selection;
      * local normal-sign anomalies are diagnostic only; structural orientation is
        certified by the downstream directed-edge topology gate;
      * selection is deterministic and fail-closed when no candidate is geometrically valid.
    """
    out=dict(seam_policy) if isinstance(seam_policy,dict) else {}
    out.setdefault("geometry_validated",False)
    out.setdefault("geometry_validation_status","NOT_RUN")
    out.setdefault("geometry_validation_candidates",[])
    out.setdefault("geometry_validation_selected",None)
    out.setdefault("geometry_validation_base_cut",None)
    if not bool(out.get("rcp_guided",False)):
        return out
    try:
        V=np.asarray(vertices,float)
        n=int(ntheta); levels=int(nlev); ztol=float(zero_tol)
        base=int(out.get("cut_edge_index")) % max(n,1)
        out["geometry_validation_base_cut"]=int(base)
        if V.ndim!=2 or V.shape[1]!=3 or n<3 or levels<2 or len(V)<1+n*levels:
            out["geometry_validation_status"]="INVALID_GEOMETRY_INPUT"
            return out

        # Candidate window is centered on the classifier cut and stays local.
        candidates=[]
        for d in range(-int(max(0,search_radius)),int(max(0,search_radius))+1):
            candidates.append((base+d)%n)
        candidates=list(dict.fromkeys(candidates))

        outer=V[1+(levels-1)*n:1+levels*n]
        gaps=np.linalg.norm(outer-np.roll(outer,-1,axis=0),axis=1)
        finite=gaps[np.isfinite(gaps)&(gaps>0.0)]
        med=float(np.median(finite)) if len(finite) else 0.0

        aa=None
        gids=[]
        angular_step=float(2.0*np.pi/max(n,1))
        if launch_angles is not None:
            aa=np.mod(np.asarray(launch_angles,float).reshape(-1),2.0*np.pi)
            if len(aa)==n and np.all(np.isfinite(aa)):
                ss=np.sort(aa)
                diffs=np.mod(np.roll(ss,-1)-ss,2.0*np.pi)
                fd=diffs[np.isfinite(diffs)&(diffs>1e-12)]
                if len(fd): angular_step=float(np.median(fd))
        if isinstance(rcp_guidance,dict):
            for x in (rcp_guidance.get("guidance_angles") or []):
                try:
                    xx=float(x)%(2.0*np.pi)
                    if np.isfinite(xx): gids.append(xx)
                except Exception:
                    pass

        records=[]
        for cut in candidates:
            edges=_ias_ring_edge_indices(n,False,cut)
            if not edges:
                continue
            # Full side-strip check is cheap relative to path integration and directly
            # tests the geometry that the production preflight will consume.
            E=np.asarray(edges,np.int32)
            lev=np.arange(levels-1,dtype=np.int32)[:,None]
            a=1+lev*n+E[None,:]
            b=1+lev*n+((E+1)%n)[None,:]
            c=1+(lev+1)*n+((E+1)%n)[None,:]
            d=1+(lev+1)*n+E[None,:]
            t1=np.stack((a,b,c),axis=2).reshape(-1,3)
            t2=np.stack((a,c,d),axis=2).reshape(-1,3)
            P1=V[t1]; P2=V[t2]
            cr1=np.cross(P1[:,1]-P1[:,0],P1[:,2]-P1[:,0])
            cr2=np.cross(P2[:,1]-P2[:,0],P2[:,2]-P2[:,0])
            ar1=np.linalg.norm(cr1,axis=1); ar2=np.linalg.norm(cr2,axis=1)
            bad=int(np.count_nonzero((~np.isfinite(ar1))|(ar1<=ztol)))+int(np.count_nonzero((~np.isfinite(ar2))|(ar2<=ztol)))

            # Local quad orientation consistency: each side quad should not require
            # an orientation reversal across its diagonal.  Count only finite,
            # nondegenerate pairs so the score is diagnostic and never an acceptance
            # tolerance masquerading as one.
            valid=(np.isfinite(ar1)&np.isfinite(ar2)&(ar1>ztol)&(ar2>ztol))
            dot=np.full_like(ar1,np.nan,float)
            if np.any(valid):
                dot[valid]=np.sum(cr1[valid]*cr2[valid],axis=1)/(ar1[valid]*ar2[valid])
            # Orientation is evaluated only in a narrow band around the proposed
            # seam.  Curvature elsewhere is not allowed to bias seam placement.
            edge_vals=np.asarray(E,dtype=np.int32)
            cyc_dist=np.minimum((edge_vals-cut)%n,(cut-edge_vals)%n)
            local_edges=np.asarray(cyc_dist<=2,dtype=bool)
            local_pairs=np.tile(local_edges,max(levels-1,0))
            inverted=int(np.count_nonzero(valid&local_pairs&(dot<0.0)))

            gap=float(gaps[cut]) if cut<len(gaps) and np.isfinite(gaps[cut]) else 0.0
            seam_dist=0.0
            if aa is not None and len(aa)==n and gids:
                a0=float(aa[cut]); a1=float(aa[(cut+1)%n])
                seam=float((a0+0.5*((a1-a0)%(2.0*np.pi)))%(2.0*np.pi))
                seam_dist=min(abs(((seam-g+np.pi)%(2.0*np.pi))-np.pi) for g in gids)
            else:
                seam=float("nan")
                seam_dist=float("inf")

            records.append({
                "cut_edge_index":int(cut),
                "zero_area_triangles":int(bad),
                "inverted_quads":int(inverted),
                "seam_gap":gap,
                "seam_gap_over_median":float(gap/max(med,1e-30)) if med>0 else float("inf"),
                "guidance_distance":float(seam_dist),
                "guidance_distance_cells":float(seam_dist/max(angular_step,1e-30)),
            })

        if not records:
            out["geometry_validation_status"]="NO_CANDIDATES"
            out["geometry_validation_candidates"]=[]
            return out

        # The RCP seam is a physical/open-boundary decision, not a request to
        # eliminate every auxiliary geometric-normal sign change in the local
        # parameterization.  The structural IAS orientation audit below checks the
        # actual directed-edge manifold independently.  Here the hard local gate is
        # therefore finite/nondegenerate side-strip geometry at the proposed cut.
        valid=[r for r in records if r["zero_area_triangles"]==0]
        if not valid:
            out["geometry_validation_status"]="NO_GEOMETRICALLY_VALID_CANDIDATE"
            out["geometry_validation_candidates"]=records
            return out
        # the physical seam is the dominant terminal gap (its two lanes leave
        # along opposite RCP unstable directions).  Ranking by angular distance to the
        # RCP direction first chose a cut between two crowded near-seam lanes (gap
        # 4e-6 bohr) once RCP hole-fill lanes were added, leaving the 17.6 bohr seam
        # edge triangulated.  Among geometrically valid candidates the dominant gap wins.
        def score(r):
            return (
                -float(np.round(float(r["seam_gap_over_median"]),6)),
                float(r["guidance_distance_cells"]),
                abs(int(r["cut_edge_index"])-base),
                int(r["cut_edge_index"]),
            )
        chosen=min(valid,key=score)
        out["geometry_validated"]=True
        out["geometry_validation_status"]="PASS"
        out["geometry_validation_candidates"]=records
        out["geometry_validation_selected"]=dict(chosen)
        if int(chosen["cut_edge_index"])!=base:
            out["geometry_validation_adjusted_cut"]=True
        else:
            out["geometry_validation_adjusted_cut"]=False
        out["cut_edge_index"]=int(chosen["cut_edge_index"])
        out["reason"]="rcp_guided_golden_dominant_seam"
        out["seam_mode"]="RCP_GUIDED_GOLDEN_DOMINANT_SEAM"
        return out
    except Exception as exc:
        out["geometry_validation_status"]=f"ERROR:{type(exc).__name__}"
        out["geometry_validation_error"]=str(exc)
        return out


def _qtaim_cut_index_set(cut_edge_index, ntheta):
    """normalize a seam-cut specification (None, int or sequence) to a set."""
    n=max(1,int(ntheta))
    if cut_edge_index is None:
        return {n-1}
    if isinstance(cut_edge_index,(list,tuple,set,np.ndarray)):
        out={int(x)%n for x in cut_edge_index if x is not None}
        return out if out else {n-1}
    return {int(cut_edge_index)%n}


def _qtaim_mesh_cut_spec(mesh):
    """Seam-cut specification of a stored IAS mesh: the primary cut plus any extra RCP
    seams (cage / fused-ring bonds whose sheet is bounded by more than one RCP)."""
    cut=mesh.get("cut_edge_index",mesh.get("periodic_cut_edge_index",mesh.get("seam_cut_edge_index",None)))
    extra=list(mesh.get("periodic_extra_cut_edge_indices",[]) or [])
    if cut is None or not extra:
        return cut
    return [int(cut)]+[int(x) for x in extra]


def _ias_ring_edge_indices(ntheta, periodic_closed=True, cut_edge_index=None):
    """Return deterministic ring-edge indices retained by IAS triangulation.

    ``cut_edge_index`` may be one index or a sequence of seam cuts."""
    n=max(0,int(ntheta))
    if n<2: return []
    if periodic_closed: return list(range(n))
    cuts=_qtaim_cut_index_set(cut_edge_index,n)
    return [j for j in range(n) if j not in cuts]


def _qtaim_mesh_seam_band_triangles(m):
    """Boolean per triangle of one IAS mesh: the triangle touches a constructed RCP seam lane."""
    T=np.asarray(m.get("triangles",[]),np.int64)
    lc=np.asarray(m.get("lane_constructed",[]) or [],bool)
    nt=int(m.get("angular_points",0) or 0)
    if len(T)==0 or nt<2 or len(lc)!=nt or not lc.any():
        return np.zeros(len(T),bool)
    off=1 if int(m.get("bcp_center_vertex",-1))==0 else 0
    lane=np.where(T>=off,(T-off)%nt,-1)
    hit=np.zeros(T.shape,bool); ok=lane>=0
    hit[ok]=lc[lane[ok]]
    return hit.any(axis=1)


def _qtaim_ias_seam_band_spacing(meshes):
    """Outer-ring spacing of the IAS meshes without the edges next to constructed seam lanes."""
    keep=[]; band=[]
    for m in meshes or []:
        V=np.asarray(m.get("vertices",[]),float)
        nt=int(m.get("angular_points",0) or 0); nr=int(m.get("growth_levels",0) or 0)
        if V.ndim!=2 or nt<2 or nr<2:
            continue
        off=1 if int(m.get("bcp_center_vertex",-1))==0 else 0
        if len(V)<off+nt*nr:
            continue
        outer=V[off+(nr-1)*nt:off+nr*nt]
        cut=_qtaim_mesh_cut_spec(m)
        edges=_ias_ring_edge_indices(nt,bool(m.get("periodic_closed",True)),cut)
        lc=np.asarray(m.get("lane_constructed",[]) or [],bool)
        if len(lc)!=nt:
            lc=np.zeros(nt,bool)
        for j in edges:
            d=float(np.linalg.norm(outer[j]-outer[(j+1)%nt]))
            if not (np.isfinite(d) and d>0):
                continue
            (band if (lc[j] or lc[(j+1)%nt]) else keep).append(d)
    k=np.asarray(keep,float)
    return {"max":float(np.max(k)) if len(k) else float("nan"),
            "p95":float(np.quantile(k,0.95)) if len(k) else float("nan"),
            "excluded_edges":int(len(band)),
            "band_max":float(np.max(band)) if band else float("nan")}


def _ias_mesh_spacing_components(meshes):
    """Measure adjacent-path spacing on the final represented IAS envelope ring."""
    angular=[]; inter=[]; ring_ratios=[]; ring_mins=[]; ring_maxs=[]; cut_records=[]
    for m in meshes:
        V=np.asarray(m.get("vertices",[]),float)
        T=np.asarray(m.get("triangles",[]),np.int32)
        ntheta=int(m.get("angular_points",0)); nring=int(m.get("growth_levels",0))
        if V.ndim!=2 or V.shape[1]!=3 or T.ndim!=2 or T.shape[1]!=3 or ntheta<2 or nring<2:
            continue
        off=1 if int(m.get("bcp_center_vertex",-1))==0 else 0
        if len(V)<off+ntheta*nring: continue
        base=off+(nring-1)*ntheta; outer=V[base:base+ntheta]
        periodic_closed=bool(m.get("periodic_closed",True))
        cut=_qtaim_mesh_cut_spec(m)
        edges=_ias_ring_edge_indices(ntheta,periodic_closed,cut)
        rr=np.asarray([np.linalg.norm(outer[j]-outer[(j+1)%ntheta]) for j in edges],float)
        rr=rr[np.isfinite(rr)&(rr>0)]
        if len(rr):
            angular.extend(rr.tolist()); ring_mins.append(float(np.min(rr))); ring_maxs.append(float(np.max(rr)))
            ring_ratios.append(float(np.min(rr)/max(np.max(rr),1e-300)))
        cut_records.append({"periodic_closed":periodic_closed,
                            "cut_edge_index":(list(cut) if isinstance(cut,list) else int(cut)) if cut is not None else None})
        # The legacy nested loops reduce exactly to one radial edge per angular
        # index per adjacent ring; the second candidate in each legacy iteration
        # is the next index and therefore duplicated.  Compute that unique set
        # vectorially while preserving the same geometric quantity.
        jidx=np.arange(ntheta,dtype=np.int32)
        for lev in range(nring-1):
            i0=off+lev*ntheta+jidx
            i1=off+(lev+1)*ntheta+jidx
            dd=np.linalg.norm(V[i1]-V[i0],axis=1)
            inter.extend(dd[np.isfinite(dd)].tolist())
    def stats(a):
        a=np.asarray(a,float); a=a[np.isfinite(a)]
        if len(a)==0: return {"count":0,"max":float("nan"),"p95":float("nan"),"p50":float("nan"),"mean":float("nan")}
        return {"count":int(len(a)),"max":float(np.max(a)),"p95":float(np.quantile(a,.95)),
                "p50":float(np.quantile(a,.50)),"mean":float(np.mean(a))}
    ast=stats(angular); ast["min"]=float(np.min(angular)) if angular else float("nan")
    ast["ring_min_min"]=float(np.min(ring_mins)) if ring_mins else float("nan")
    ast["ring_max_max"]=float(np.max(ring_maxs)) if ring_maxs else float("nan")
    ast["ring_separation_ratio_min"]=float(np.min(ring_ratios)) if ring_ratios else float("nan")
    ast["ring_separation_ratio_p05"]=float(np.quantile(ring_ratios,.05)) if ring_ratios else float("nan")
    return {
        "bcp_center_excluded":bool(any(int(m.get("bcp_center_vertex",-1))==0 for m in meshes)),
        "angular":ast,"inter_ring":stats(inter),"all":stats(angular+inter),
        "spacing_witness":"FINAL_REPRESENTED_QTAIM_ENVELOPE_RING",
        "periodic_seam_role":"EXCLUDED_ONLY_AT_EXPLICIT_SINGLE_EDGE_CUT",
        "interior_spacing_role":"DIAGNOSTIC_ONLY",
        "angular_separation_metric":"ENVELOPE_RING_ADJACENT_PATH_DISTANCE",
        "angular_separation_normalization":"FINAL_ENVELOPE_RING",
        "angular_separation_sample_count":int(len(ring_ratios)),
        "cut_records":cut_records,
    }

def _qtaim_ias_open_seam_selftest(strict=True):
    """Regression for terminal and interior isolated IAS seam outliers."""
    try:
        def make_ring(gaps, radius=0.30):
            th=np.cumsum(np.r_[0.0,np.asarray(gaps[:-1],float)])
            return np.c_[radius*np.cos(th),radius*np.sin(th),np.zeros(len(th))]
        normal=(2.0*np.pi-3.0)/7.0
        closed=make_ring([2.0*np.pi/8.0]*8)
        terminal=make_ring([normal]*7+[3.0])
        interior=make_ring([normal]*3+[3.0]+[normal]*4)
        small=(2.0*np.pi-6.0)/6.0
        multi=make_ring([small,small,3.0,small,small,3.0,small,small])
        a=_qtaim_ias_periodic_seam_policy(closed,.15,1.10)
        b=_qtaim_ias_periodic_seam_policy(terminal,.15,1.10)
        c=_qtaim_ias_periodic_seam_policy(interior,.15,1.10)
        d=_qtaim_ias_periodic_seam_policy(multi,.15,1.10)
        checks={
            "closed_ring":bool(a["periodic_closed"]),
            "terminal_outlier_open":not bool(b["periodic_closed"]),
            "terminal_cut_index":b.get("cut_edge_index")==7,
            "interior_outlier_open":not bool(c["periodic_closed"]),
            "interior_cut_index":c.get("cut_edge_index")==3,
            "multiple_large_gaps_not_suppressed":bool(d["periodic_closed"]),
            "interior_reason":c["reason"]=="geometric_single_edge_outlier",
        }
        failures=[k for k,v in checks.items() if not v]
        out={"schema":"qtaim-ias-open-seam-contract-v2",
             "status":"PASS" if not failures else "FAIL","checks":checks,
             "closed":a,"terminal":b,"interior":c,"multiple":d,"failures":failures}
    except Exception as exc:
        out={"schema":"qtaim-ias-open-seam-contract-v2","status":"FAIL","checks":{},
             "failures":[f"exception:{type(exc).__name__}:{exc}"]}
    if strict and out["status"]!="PASS":
        raise RuntimeError(f"QTAIM IAS open-seam contract failed: {out}")
    return out


def _qtaim_ias_envelope_spacing_selftest(strict=True):
    """Regression: inner-ring outliers cannot become the hard IAS spacing witness."""
    try:
        n=8; th=(np.arange(n)+.5)*2*np.pi/n; V=[]
        for r in (2.0,.18): V.extend(np.c_[r*np.cos(th),r*np.sin(th),np.zeros(n)].tolist())
        T=[]
        for j in range(n):
            a=j; b=(j+1)%n; c=n+(j+1)%n; d=n+j; T.extend(((a,b,c),(a,c,d)))
        m={"vertices":V,"triangles":T,"angular_points":n,"growth_levels":2,"bcp_center_vertex":-1}
        got=_ias_mesh_spacing_components([m]); reported=float(got["angular"]["max"])
        env=2*.18*np.sin(np.pi/n); inner=4*np.sin(np.pi/n)
        checks={"envelope_witness":got["spacing_witness"]=="FINAL_REPRESENTED_QTAIM_ENVELOPE_RING",
                "reported_envelope":bool(np.isclose(reported,env,rtol=0,atol=1e-12)),
                "inner_excluded":bool(reported<inner),
                "inter_ring_diagnostic":bool(got["inter_ring"]["count"]>0)}
        failures=[k for k,v in checks.items() if not v]
        out={"schema":"qtaim-ias-envelope-spacing-contract-v2","status":"PASS" if not failures else "FAIL","checks":checks,"reported":reported,"expected":env,"legacy_outlier":inner,"failures":failures}
    except Exception as exc:
        out={"schema":"qtaim-ias-envelope-spacing-contract-v2","status":"FAIL","checks":{},"failures":[f"exception:{type(exc).__name__}:{exc}"]}
    if strict and out["status"]!="PASS": raise RuntimeError(f"QTAIM IAS envelope-spacing contract failed: {out}")
    return out


def _ias_regenerate_bcp_gradient_surface_batched_serial(meshes, field_obj, args, level):
    """Serial authority for BCP IAS regeneration of an arbitrary mesh subset."""
    factor=max(1.25,float(getattr(args,'ias_gradient_regeneration_factor',2.0)))
    max_theta=max(16,int(getattr(args,'ias_gradient_regeneration_max_angular_points',DEFAULTS["ias_gradient_regeneration_max_angular_points"])))
    max_levels_cfg=int(getattr(args,'qtaim_ias_integration_max_growth_levels',600))
    regen_max_cfg=int(getattr(args,'ias_gradient_regeneration_max_growth_levels',600))
    fast_cap=int(getattr(args,'ias_fast_proaim_max_path_levels',600))
    fidelity=bool(getattr(args,'qtaim_aimall_observable_fidelity',True))
    max_levels=max(8,min(max_levels_cfg,regen_max_cfg,fast_cap,600 if fidelity else max_levels_cfg))
    envelope=float(getattr(args,'ias_proaim_infinite_density_rho_cutoff',1e-10) if fidelity else getattr(args,'ias_envelope_rho_tol',1e-3))
    base_step=float(getattr(args,'ias_proaim_surface_path_step',2.5e-2) if fidelity else getattr(args,'grid_rk_step',0.20))
    maxsteps=max(50,int(getattr(args,'grid_max_steps',4000)))
    out=[]; regen_records=[]
    mi_offset=int(getattr(args,"_qtaim_ias_worker_mesh_index",0))
    for _mi,m in enumerate(meshes):
        mi=mi_offset+int(_mi)
        t_regen_mesh=time.perf_counter()
        # DEFINITE-ASSIGNMENT / DATAFLOW CONTRACT:
        # These values describe the regeneration transaction and must exist for every
        # exit path, including persistent-cache hits and pre-tail checkpoint reuse.
        # They are initialized before any branch that can skip primary path integration.
        continuation_mode="FULL_BCP_REGENERATION"
        resume_states=None
        resume_entry=None
        resume_info={"reason":"not_attempted"}
        resume_base_h=None
        # Branch-local timers also receive safe defaults so bytecode/runtime lifetime is
        # total even if future refactoring moves a telemetry consumer outside its branch.
        t_post=t_regen_mesh
        t_tail=None
        pair=tuple(map(int,m.get('pair',(-1,-1))))
        # TOTAL DOMAIN-STATE INITIALIZATION: resolve all IAS/domain semantics once,
        # before any angular/radial planner branch can consume them.  This prevents
        # a future control-flow edit from reading path_target_radius before assignment.
        domain_contract=_qtaim_authoritative_domain_contract(args)
        _ias_override=getattr(args,"_qtaim_ias_continuation_target_radius_override",None)
        r_work_radius=float(domain_contract["R_work"])
        ias_target_input_radius=(float(_ias_override) if _ias_override is not None else float(domain_contract["R_IAS_target"]))
        _small_open_auto=bool(_qtaim_ias_small_system_open_ray_mode(args))
        # The only finite IAS endpoint authority is the explicit path-target policy.
        # R_work cannot activate finite IAS continuation in natural-open production.
        path_target_radius=_qtaim_ias_path_target_policy(args,ias_target_input_radius,None)
        _finite_ias_production=bool(path_target_radius is not None)
        rcp_conditioned=bool(m.get('proaim_rcp_conditioned',False))
        rcp_guidance=(dict(m.get('proaim_rcp_guidance'))
                      if isinstance(m.get('proaim_rcp_guidance'),dict) else None)
        c=np.asarray(m.get('origin_bcp',np.mean(np.asarray(m['vertices'],float),axis=0)),float)
        ntheta0=max(8,int(m.get('angular_points',getattr(args,'ias_bcp_ring_points',32))))
        nlev0=max(4,int(m.get('growth_levels',getattr(args,'ias_min_growth_levels',12))))
        forced_target_raw=getattr(args,"_qtaim_ias_forced_angular_target",None)
        try:
            forced_target=int(forced_target_raw) if forced_target_raw is not None else ntheta0
        except (TypeError,ValueError):
            forced_target=ntheta0
        forced_target=min(max_theta,max(ntheta0,forced_target))
        observable_fixed_target=bool(
            fidelity
            and bool(getattr(args,"qtaim_aimall_observable_fixed_ias_path_count",True))
            and forced_target_raw is not None
        )
        if observable_fixed_target:
            ntheta=int(forced_target)
            log(f"IAS observable fixed-path controller: level={level} pair={pair} previous_n={ntheta0} target_n={ntheta} generic_spacing_planner=SKIPPED", "QTAIM")
        else:
            # Adaptive IAS angular refinement: AIMAll's IAS-mesh contract is a maximum
            # spacing condition, not a fixed "double every level" rule.  Use the observed
            # maximum edge from the previous certified mesh to estimate the minimum path count
            # required to satisfy the spacing gate, with a small safety factor.  Round upward
            # to an 8-path multiple for deterministic ring closure.  This avoids expensive
            # 64->128->256->512 cascades when the geometry already tells us the required scale.
            _adaptive=bool(getattr(args,'ias_adaptive_angular_spacing',True))
            # in AIMAll-observable (fidelity) production the one-shot IAS is
            # accepted against the Proaim maximum trajectory spacing (0.30 bohr x 1.1).
            # Regeneration/continuation used the generic 0.15 bohr target instead, which
            # doubled every path family on continuation (cyclopropane: 202 -> 424 paths
            # x 453 rings per surface) and exhausted memory.  Use the same spacing rule.
            _edge_gate=float(
                getattr(args,'ias_proaim_max_surface_trajectory_spacing',0.30) if fidelity
                else getattr(args,'ias_target_spacing',0.15)
            )*float(getattr(args,'ias_max_edge_factor',1.10))
            # IMPORTANT: do not trust stale `_ias_qc_*` fields stored inside cached meshes.
            # Recompute the angular/inter-ring spacing from the actual current vertices.
            _spacing_now=_ias_mesh_spacing_components([m])
            _p95=float(_spacing_now.get("angular",{}).get("p95",np.nan))
            _max=float(_spacing_now.get("angular",{}).get("max",np.nan))
            _inter_p95=float(_spacing_now.get("inter_ring",{}).get("p95",np.nan))
            _planner_max=(_p95 if np.isfinite(_max) and np.isfinite(_p95) and _max>4.0*max(_p95,1e-12) else _max)
            _inter_max=float(_spacing_now.get("inter_ring",{}).get("max",np.nan))
            # AIMAll's documented Proaim IAS-Mesh control is a maximum spacing
            # between adjacent IAS paths. The piecewise-linear |grad(rho).n| statistic
            # is a diagnostic only and is deliberately NOT promoted to an IAS-resolution
            # demand because it is not the same quantity as the integrated L(A) used by
            # AIMAll Auto for outer-angular selection.
            # NEVER compute global IAS surface metrics inside a family worker.
            # Spacing demand is a local geometric decision; global flux is certified once
            # by the parent after the complete regenerated mesh collection exists.
            # Global IAS surface metrics are a controller-level certificate and MUST NOT
            # execute inside an independent family worker.  Even an explicit forensic mode
            # records the fact that the metric is deferred; the parent evaluates it once
            # after the complete regenerated mesh collection exists.
            _flux_rms_now=float("nan")
            _flux_rms_tol=float(getattr(args,'ias_flux_rms_tol',5.0e-3))
            _flux_ratio=(
                _flux_rms_now/max(_flux_rms_tol,1.0e-15)
                if np.isfinite(_flux_rms_now) else float('inf')
            )
            _safety=max(1.0,float(getattr(args,'ias_angular_spacing_safety',1.05)))
            _local_outlier_limit=float(getattr(args,'ias_local_spacing_outlier_p95_factor',1.35))
            _angular_need=bool(
                np.isfinite(_p95) and np.isfinite(_max) and
                (_p95>_edge_gate or _max>_edge_gate)
            )
            _local_edge_mode=bool(
                _adaptive and _max>_edge_gate>0.0 and
                np.isfinite(_p95) and _p95 <= _local_outlier_limit*_edge_gate
            )
            if _adaptive and _angular_need and not _local_edge_mode:
                _spacing_demand=(
                    float(ntheta0)*max(_p95,_planner_max)/max(_edge_gate,1.0e-12)*_safety
                    if np.isfinite(_p95) and np.isfinite(_max) else float(ntheta0+8)
                )
                # Spacing is the sole production IAS path-family demand. The measured
                # normalized flux is logged for diagnosis but does not silently alter the
                # IAS resolution schedule.
                _demand=max(float(ntheta0+8),_spacing_demand)
                ntheta=int(np.ceil(_demand/8.0)*8)
                ntheta=min(max_theta,ntheta)
                log(f"IAS adaptive angular demand: level={level} pair={pair} "
                    f"previous_n={ntheta0} fresh_angular_p95={_p95:.4e} fresh_angular_max={_max:.4e} "
                    f"inter_ring_p95={_inter_p95:.4e} inter_ring_max={_inter_max:.4e} "
                    f"flux_rms_diagnostic={_flux_rms_now:.4e}/{_flux_rms_tol:.4e} flux_ratio_diagnostic={_flux_ratio:.3f} "
                    f"spacing_gate={_edge_gate:.4e} safety={_safety:.3f} target_n={ntheta}", "QTAIM")
            elif _local_edge_mode:
                ntheta=ntheta0
                log(f"IAS local-spacing mode: level={level} pair={pair} "
                    f"fresh_angular_p95={_p95:.4e} fresh_angular_max={_max:.4e} "
                    f"gate={_edge_gate:.4e} outlier_factor={_local_outlier_limit:.2f} "
                    f"global_path_regeneration=SKIPPED", "QTAIM")
            else:
                # Angular spacing is already certified; spend additional vertex budget
                # on radial resolution rather than changing the IAS path family topology.
                ntheta=ntheta0
                log(f"IAS radial-dominant refinement: level={level} pair={pair} "
                    f"fresh_angular_p95={_p95:.4e} fresh_angular_max={_max:.4e} "
                    f"inter_ring_p95={_inter_p95:.4e} inter_ring_max={_inter_max:.4e} "
                    f"flux_rms={_flux_rms_now:.4e}/{_flux_rms_tol:.4e} "
                    f"spacing_gate={_edge_gate:.4e}; angular_refinement=SKIPPED", "QTAIM")
            # A one-shot capacity computed upstream is a true minimum controller target,
            # not merely a diagnostic prediction. Final acceptance remains the hard
            # maximum-adjacent-path-spacing gate after mesh construction.
            if int(forced_target)>int(ntheta):
                log(
                    f"IAS forced angular capacity handoff: pair={pair} "
                    f"previous_n={ntheta0} controller_n={ntheta} forced_min={forced_target}",
                    "QTAIM",
                )
                ntheta=int(forced_target)
            ntheta=min(max_theta,max(ntheta,ntheta0))
        # Domain state was resolved at the beginning of the mesh transaction.  It is
        # deliberately reused here rather than recomputed from R_work.
        # DEFINITE INITIALIZATION CONTRACT:
        # Resolve the previous IAS extent before any adaptive target-level calculation
        # can consume it.  This prevents planner branches from reading span_est/r0
        # before they exist.
        _r0_raw=m.get('growth_ring_radius',None)
        try:
            r0=float(_r0_raw) if _r0_raw is not None and np.isfinite(float(_r0_raw)) else float(getattr(args,'ias_bcp_ring_radius',0.05))
        except (TypeError,ValueError):
            r0=float(getattr(args,'ias_bcp_ring_radius',0.0025) if fidelity else getattr(args,'ias_bcp_ring_radius',0.05))
        if not np.isfinite(r0) or r0<=0.0:
            r0=float(getattr(args,'ias_bcp_ring_radius',0.0025) if fidelity else getattr(args,'ias_bcp_ring_radius',0.05))
        r0=min(max(1e-4,r0),0.25*float(getattr(args,'ias_target_spacing',0.15)))
        V_prev=np.asarray(m.get('vertices',[]),float)
        span_record=m.get('generation_span',None)
        if isinstance(span_record,(int,float)) and np.isfinite(float(span_record)) and float(span_record)>1e-8:
            span_est=float(span_record)
        else:
            span_est=0.0
            if V_prev.ndim==2 and len(V_prev)>=ntheta0:
                outer=V_prev[(nlev0-1)*ntheta0:nlev0*ntheta0]
                if len(outer):
                    span_est=float(np.median(np.linalg.norm(outer-c[None,:],axis=1)))
        # Explicit IAS continuation has a different numerical planning problem from
        # ordinary surface refinement: the existing path family already represents a
        # certified physical IAS through ``span_est`` and must be regenerated only far
        # enough to reach the requested continuation radius.  Do NOT overwrite the
        # represented span with the future target before selecting the radial ring count;
        # doing so can make the planner hit the local growth-level ceiling without adding
        # any new discrete resolution.
        # DOMAIN-SEMANTIC SINGLE SOURCE OF TRUTH:
        # ``path_target_radius`` is the only authority that may turn IAS path generation
        # into an explicit finite-domain continuation.  R_work / ias_target_input_radius is
        # reserved for the outer basin quadrature and MUST NOT enlarge the natural IAS
        # representation in Auto/Proaim-open production.
        _continuation_target=path_target_radius
        _continuation_active=bool(
            _continuation_target is not None
            and np.isfinite(float(_continuation_target))
            and float(_continuation_target)>0.0
        )

        target_spacing=float(getattr(args,"ias_target_spacing",0.15))
        spacing_factor=float(np.clip(getattr(args,"ias_fast_proaim_initial_target_factor",0.80),0.50,1.0))
        if _continuation_active:
            # IMPORTANT DOMAIN-SEMANTIC SEPARATION:
            # ``generation_span`` is a gradient-path accumulated arclength used for
            # controller/path-step planning.  It is NOT the physical IAS radius.
            # Continuation ring demand must therefore be inferred from the persisted
            # IAS vertices' actual radial spacing relative to the pair nuclei.
            _target_radius=float(_continuation_target)
            _coords=np.asarray(
                getattr(args,"_qtaim_mol_coords",np.empty((0,3))),float
            )
            if (
                _coords.ndim!=2 or _coords.shape[1]!=3 or
                len(_coords)==0 or any(int(i)<0 or int(i)>=len(_coords) for i in pair)
            ):
                raise RuntimeError(
                    "IAS continuation radial planner cannot determine physical radial "
                    "domain: molecule coordinates unavailable for pair"
                )
            _pair_nuclei=np.asarray(
                [_coords[int(pair[0])],_coords[int(pair[1])]],float
            )
            _Vring=np.asarray(V_prev,float)
            if _Vring.ndim!=2 or _Vring.shape[1]!=3 or len(_Vring)<1+ntheta0*nlev0:
                raise RuntimeError(
                    "IAS continuation radial planner cannot determine physical radial "
                    "sampling: previous IAS ring representation is incomplete"
                )

            _ring_radii=[]
            for _jj in range(nlev0):
                _lo=1+_jj*ntheta0
                _hi=_lo+ntheta0
                _ring=_Vring[_lo:_hi]
                if len(_ring)!=ntheta0:
                    continue
                _rr=np.min(
                    np.linalg.norm(
                        _ring[:,None,:]-_pair_nuclei[None,:,:],axis=2
                    ),
                    axis=1,
                )
                _finite_rr=_rr[np.isfinite(_rr)]
                if len(_finite_rr):
                    _ring_radii.append(float(np.median(_finite_rr)))

            _ring_radii=np.asarray(_ring_radii,float)
            _radial_dr=np.diff(_ring_radii)
            _radial_dr=_radial_dr[np.isfinite(_radial_dr)&(_radial_dr>1.0e-8)]
            if len(_ring_radii)==0 or len(_radial_dr)==0:
                raise RuntimeError(
                    "IAS continuation radial planner cannot determine positive radial "
                    "ring spacing from the persisted IAS representation"
                )

            _current_radius=float(np.max(_ring_radii))
            if _target_radius<=_current_radius+1.0e-8:
                _continuation_levels=int(nlev0)
                _dr_ref=float(np.median(_radial_dr))
            else:
                # Use a conservative lower-quartile radial spacing so continuation does
                # not coarsen the already represented physical radial sampling.  This is
                # a resolution-control quantity, not a new physical approximation.
                _dr_ref=max(1.0e-8,float(np.percentile(_radial_dr,25.0)))
                _delta_r=max(0.0,_target_radius-_current_radius)
                _extra_rings=int(np.ceil(_delta_r/_dr_ref))
                _continuation_levels=int(nlev0+max(1,_extra_rings))

            target_levels=_continuation_levels
            growth_levels=_continuation_levels
            # A finite-domain continuation is allowed to increase the local growth
            # ceiling only as far as its explicit target requires.  This is not a
            # global refinement-budget relaxation.
            max_levels=max(int(max_levels),int(_continuation_levels))
            log(
                f"IAS continuation radial planner: level={level} pair={pair} "
                f"current_radius={_current_radius:.6f} target={_target_radius:.6f} "
                f"reference_dr={_dr_ref:.6e} radial_dr_p50={float(np.median(_radial_dr)):.6e} "
                f"nring0={nlev0} target_nring={_continuation_levels} "
                f"angular_points={ntheta}",
                "QTAIM"
            )
        elif path_target_radius is None:
            # Natural-open IAS: the number of radial rings is a local refinement budget,
            # never a surrogate for outer R_work coverage.  The path-family terminal
            # envelope remains authoritative for the represented domain.
            target_levels=int(nlev0+1)
            growth_levels=max(nlev0+1,int(np.ceil(nlev0*factor)))
        else:
            # Explicit finite IAS continuation only: target_levels may be informed by
            # the explicit physical path target.  The detailed continuation planner above
            # then replaces this estimate using actual persisted radial ring spacing.
            target_levels=max(nlev0+1,int(np.ceil(path_target_radius/max(target_spacing,1e-6)))+1)
            growth_levels=max(nlev0+1,int(np.ceil(nlev0*factor)))
        nlev_requested=min(max_levels,max(growth_levels,target_levels))
        vertex_cap=int(getattr(args,'ias_gradient_regeneration_max_vertices',16384))
        radial_cap=max(2,vertex_cap//max(ntheta,1))
        if _continuation_active and int(nlev_requested)>int(radial_cap):
            raise RuntimeError(
                "IAS continuation radial planner exceeded its finite vertex budget: "
                f"target={float(_continuation_target):.6f} current_span={float(span_est):.6f} "
                f"nring_required={int(nlev_requested)} radial_cap={int(radial_cap)} "
                f"ntheta={int(ntheta)} vertex_cap={int(vertex_cap)}"
            )
        nlev=min(nlev_requested,radial_cap)

        if nlev != nlev_requested:
            log(
                f"IAS radial planner PRE-DP54: requested_levels={nlev_requested} "
                f"planned_levels={nlev} angular_points={ntheta} vertex_cap={vertex_cap}",
                "RESOURCE"
            )
        if int(ntheta)==int(ntheta0) and int(nlev)==int(nlev0):
            out.append(dict(m,
                vertices=np.asarray(m["vertices"],float).copy(),
                triangles=np.asarray(m["triangles"],np.int32).copy(),
                side_lo=np.asarray(m.get("side_lo",[]),float).copy(),
                side_hi=np.asarray(m.get("side_hi",[]),float).copy()
            ))
            regen_records.append({
                "mesh_index":mi,
                "pair":pair,
                "status":"NO_NEW_DISCRETE_RESOLUTION",
                "angular_points":int(ntheta),
                "growth_levels":int(nlev),
                "vertices":int(len(np.asarray(m["vertices"])))
            })
            log(
                f"IAS PATH-REGEN skipped: no new discrete resolution at level={level} "
                f"pair={pair} ntheta={ntheta} nring={nlev} "
                f"vertices={len(np.asarray(m['vertices']))}",
                "CACHE"
            )
            continue

        target_interval=span_est/max(nlev-1,1) if span_est>1e-8 else base_step
        path_step=min(base_step,max(1e-3,float(getattr(args,'ias_gradient_path_radial_oversample',0.50))*target_interval))
        path_step=min(path_step,max(1e-3,0.50*float(getattr(args,'ias_target_spacing',0.15))))
        family_base_h=_qtaim_safe_float(m.get("growth_step",base_step), base_step)
        if not np.isfinite(family_base_h) or family_base_h<1.0e-6:
            family_base_h=float(base_step)

        # Controller contract: the regeneration wrapper must construct the same
        # scalar controller metadata used by geometric-RK2. These values are
        # resolved locally from args; they are never borrowed from tracer locals.
        target_spacing=float(getattr(args,"ias_target_spacing",0.15))
        defect_tol_fraction=float(np.clip(
            getattr(args,"ias_geometric_rk2_local_defect_tol_fraction",0.02),
            1.0e-6,0.5
        ))
        local_defect_tol=defect_tol_fraction*target_spacing
        speed_ratio_min=float(np.clip(
            getattr(args,"ias_geometric_rk2_min_speed_ratio",0.50),
            0.05,0.99
        ))
        step_safety=float(np.clip(
            getattr(args,"ias_geometric_rk2_step_safety",0.90),
            0.50,0.99
        ))
        grow_max=float(max(
            1.0,
            float(getattr(args,"ias_geometric_rk2_step_grow_max",1.50))
        ))

        state_fp=str(getattr(args,"_qtaim_active_state_fp","unknown-state"))
        cache_root=_qtaim_persistent_cache_root(args)
        trial_key=_qtaim_ias_trial_cache_key(args,state_fp,m,pair,level,ntheta,nlev,span_est,path_step)
        cached_trial=_qtaim_ias_trial_cache_load(args,cache_root,trial_key)
        if cached_trial is not None:
            out.append(cached_trial)
            regen_records.append({"mesh_index":mi,"pair":pair,"status":"PERSISTENT_TRIAL_CACHE_HIT","new_vertices":int(len(cached_trial["vertices"])),"new_triangles":int(len(cached_trial["triangles"]))})
            log(f"IAS gradient-path trial cache HIT: level={level} mesh={mi} pair={pair} vertices={len(cached_trial['vertices'])}","CACHE")
            continue
        starts=[]
        u=np.asarray(m.get('growth_basis_u',[]),float); v=np.asarray(m.get('growth_basis_v',[]),float); w=np.asarray(m.get('growth_basis_w',[]),float)
        if u.shape!=(3,) or v.shape!=(3,) or w.shape!=(3,):
            _ring_offset=1 if int(m.get("bcp_center_vertex",-1))==0 else 0
            ring=V_prev[_ring_offset:_ring_offset+ntheta0]-c[None,:]
            if ring.shape!=(ntheta0,3):
                raise RuntimeError(
                    f"IAS continuation BCP basis fallback ring cardinality mismatch: "
                    f"pair={pair} expected={ntheta0} got={ring.shape}"
                )
            ringc=ring-ring.mean(axis=0,keepdims=True); _,_,vh=np.linalg.svd(ringc,full_matrices=False); u=vh[0]; v=vh[1]; w=vh[2]
        w=w/max(np.linalg.norm(w),1e-30); u=u-np.dot(u,w)*w; u=u/max(np.linalg.norm(u),1e-30); v=np.cross(w,u); v=v/max(np.linalg.norm(v),1e-30)
        neg_eigs=np.asarray(m.get("bcp_negative_eigenvalues",[]),float)
        if neg_eigs.shape!=(2,):
            # Recover the BCP curvatures from the validated field at the BCP if
            # older mesh metadata predates the Hessian-aware angular contract.
            try:
                _,_,h_bcp,_=field_obj.derivatives(np.asarray([c],float))
                ev=np.linalg.eigvalsh(np.asarray(h_bcp[0],float))
                neg_eigs=ev[ev<0.0][-2:]
            except Exception:
                neg_eigs=np.asarray([],float)
        angular=_ias_bcp_angular_parameters(neg_eigs,args)
        log(
            f"IAS BCP angular distribution: pair={pair} mode={angular.get('mode')} "
            f"requested={angular.get('requested_mode','unknown')} "
            f"curvature_ratio={float(angular.get('hard_abs_over_soft_abs',1.0)):.6e} "
            f"periodic_uniform={bool(angular.get('production_periodic_uniform',False))}",
            "QTAIM",
        )
        launch_angles=np.asarray(_ias_bcp_angles(ntheta,angular),float)
        # on an RCP-bearing (ring) surface one BCP gradient path runs into
        # the RCP, where grad(rho)=0 and the path stalls (cyclopropane C--C: a uniform
        # 198-path family put one lane 2e-5 from the RCP and the continuation failed
        # closed).  Rotate the family so the RCP direction bisects two adjacent lanes,
        # exactly as the one-shot builder keeps the seam between trajectories.
        _rcp_rot=None
        try:
            if rcp_conditioned and isinstance(rcp_guidance,dict) and len(launch_angles)>=3:
                _ub=np.asarray(m.get('growth_basis_u',[]),float); _vb=np.asarray(m.get('growth_basis_v',[]),float)
                _gangs=[float(x) for x in (rcp_guidance.get("guidance_angles") or []) if np.isfinite(float(x))]
                if _ub.shape==(3,) and _vb.shape==(3,) and _gangs:
                    _d=np.cos(_gangs[0])*_ub+np.sin(_gangs[0])*_vb
                    _th_rcp=float(np.arctan2(float(_d@v),float(_d@u)))%(2.0*np.pi)
                    _la=np.sort(np.mod(launch_angles,2.0*np.pi))
                    _nx=np.roll(_la,-1); _nx[-1]+=2.0*np.pi
                    _rel=(_th_rcp-_la)%(2.0*np.pi)
                    _k=int(np.argmin(np.where(_rel<(_nx-_la),_rel,np.inf)))
                    _mid=float(_la[_k]+0.5*(_nx[_k]-_la[_k]))
                    _rcp_rot=float(((_th_rcp-_mid+np.pi)%(2.0*np.pi))-np.pi)
                    launch_angles=launch_angles+_rcp_rot
                    log(f"IAS RCP seam-bisecting launch rotation: pair={pair} rcp_angle={_th_rcp:.6f} "
                        f"rotation={_rcp_rot:.6e} paths={len(launch_angles)}","QTAIM")
        except Exception as _rcp_exc:
            log(f"IAS RCP seam-bisecting launch rotation skipped: pair={pair} {type(_rcp_exc).__name__}: {_rcp_exc}","WARN")
        for j,th in enumerate(launch_angles):
            starts.append(c+r0*(np.cos(th)*u+np.sin(th)*v))
        pair_nuclei=np.asarray([np.asarray(getattr(args, "_qtaim_mol_coords", np.zeros((0,3))), float)[int(pair[0])],
                                 np.asarray(getattr(args, "_qtaim_mol_coords", np.zeros((0,3))), float)[int(pair[1])]], float)
        # Domain state was resolved once at transaction entry and is reused here.
        # Persistent post-path-family checkpoint.  This is intentionally written
        # immediately after the expensive primary ODE stage and before finite-domain tail continuation,
        # coverage audit, or spacing analysis.  Killing the process after the progress
        # bar reaches 100% therefore does not force a second DP54 integration.
        family_root=Path(getattr(args,"_qtaim_state_dir",getattr(args,"state_dir",".")))/"ias_path_families"
        family_root.mkdir(parents=True,exist_ok=True)
        integrator_effective=str(getattr(args,"ias_gradient_path_integrator","geometric_rk2")).lower()
        if integrator_effective in {"rk2","heun"}: integrator_effective="geometric_rk2"
        elif integrator_effective=="heun_legacy": integrator_effective="legacy_rk2"
        integrator_source_fp=_qtaim_ias_integrator_source_fingerprint(integrator_effective)
        starts_arr=np.ascontiguousarray(np.asarray(starts,float))
        nuclei_arr=np.ascontiguousarray(np.asarray(pair_nuclei,float))
        family_contract={
            "schema":"qtaim-ias-path-family-v3",
            "ias_domain_policy_revision":QTAIM_IAS_DOMAIN_POLICY_REVISION,
            "script_version":SCRIPT_VERSION,
            "release_revision":RELEASE_REVISION,
            "state_fp":str(getattr(args,"_qtaim_active_state_fp","unknown-state")),
            "level":int(level),"mesh_index":int(mi),"pair":list(pair),
            "ntheta":int(ntheta),"nlev":int(nlev),"span":float(span_est),
            "path_step":float(path_step),"maxsteps":int(maxsteps),
            "ias_target_input_radius":float(ias_target_input_radius),
            "R_work":float(r_work_radius),
            "path_target_radius":float(path_target_radius) if path_target_radius is not None else None,
            "finite_domain_target_enabled":bool(path_target_radius is not None),
            "open_ray_ias_mode":bool(path_target_radius is None),
            "domain_semantics":("EXPLICIT_FINITE_IAS_TARGET" if path_target_radius is not None else "NATURAL_ENVELOPE"),
            "mesh_fp":_qtaim_mesh_collection_fingerprint([m]),
            "starts_fp":_qtaim_cache_array_hash(starts_arr),
            "target_nuclei_fp":_qtaim_cache_array_hash(nuclei_arr),
            "integrator":integrator_effective,
            "integrator_source_fp":integrator_source_fp,
            "parameterization":"normalized_gradient_arclength" if integrator_effective=="geometric_rk2" else "legacy_or_dp54",
            "finite_domain":bool(path_target_radius is not None),
            "finite_domain_terminal_contract":(
                "INTEGRATION_RADIUS_ONLY"
                if path_target_radius is not None else "NATURAL_IAS_OPEN_RAY_FRONTIER"
            ),
            "small_system_open_ray_completion":bool(_small_open_auto),
            "fallback_policy":{
                "enabled":bool(getattr(args,"qtaim_ray_path_fallback_enabled",True)),
                "allow_raw_gradient":bool(getattr(args,"qtaim_ray_path_fallback_allow_raw_gradient",False)),
                "solver":"Dormand-Prince-5(4)",
            },
            "rk2_controller":{
                "local_defect_tol_fraction":defect_tol_fraction,
                "local_defect_tol":local_defect_tol,
                "min_speed_ratio":speed_ratio_min,
                "step_safety":step_safety,
                "step_grow_max":grow_max,
                "tail_gradient_threshold":float(getattr(args,"ias_geometric_rk2_tail_grad_threshold",1.0e-10)),
                "tail_rho_abs_tol":float(getattr(args,"ias_geometric_rk2_tail_rho_increase_abs_tol",1.0e-15)),
                "tail_rho_rel_tol":float(getattr(args,"ias_geometric_rk2_tail_rho_increase_rel_tol",1.0e-8)),
                "tail_radius_tol":float(getattr(args,"ias_geometric_rk2_tail_radius_increase_tol",1.0e-10))
            }
        }
        family_key=_qtaim_cache_hash(family_contract)
        family_npz=family_root/f"paths_{family_key[:24]}.npz"
        family_meta=family_root/f"paths_{family_key[:24]}.json"
        partial_npz=family_root/f"paths_{family_key[:24]}.partial.npz"
        paths=None
        records=None
        cache_valid=False
        if bool(getattr(args,"ias_dp54_path_family_checkpoint_reuse",True)) and family_npz.exists() and family_meta.exists():
            try:
                meta=json.loads(family_meta.read_text(encoding="utf-8"))
                cmeta=meta.get("contract",{})
                reasons=[]
                comparisons=[
                    (meta.get("schema"),"qtaim-ias-path-family-v3","schema_mismatch"),
                    (meta.get("key"),family_key,"key_mismatch"),
                    (cmeta.get("script_version"),SCRIPT_VERSION,"script_version_mismatch"),
                    (cmeta.get("release_revision"),RELEASE_REVISION,"release_revision_mismatch"),
                    (cmeta.get("state_fp"),str(getattr(args,"_qtaim_active_state_fp","unknown-state")),"state_mismatch"),
                    (cmeta.get("integrator"),integrator_effective,"integrator_mismatch"),
                    (cmeta.get("integrator_source_fp"),integrator_source_fp,"integrator_source_mismatch"),
                    (cmeta.get("starts_fp"),_qtaim_cache_array_hash(starts_arr),"starts_mismatch"),
                    (cmeta.get("target_nuclei_fp"),_qtaim_cache_array_hash(nuclei_arr),"target_nuclei_mismatch"),
                    (cmeta.get("mesh_fp"),_qtaim_mesh_collection_fingerprint([m]),"mesh_mismatch"),
                    (cmeta.get("ias_domain_policy_revision"),QTAIM_IAS_DOMAIN_POLICY_REVISION,"ias_domain_policy_mismatch"),
                    (cmeta.get("path_target_radius"),path_target_radius,"path_target_radius_mismatch"),
                ]
                for actual,expected,label in comparisons:
                    if actual!=expected: reasons.append(label)
                # Domain authority is the explicit IAS path target.  R_work /
                # ias_target_input_radius belongs to the outer basin quadrature and must never
                # invalidate a naturally terminated IAS path family as a finite-domain family.
                finite_target=bool(
                    path_target_radius is not None
                    and np.isfinite(float(path_target_radius)) and float(path_target_radius)>0.0
                )
                if finite_target and cmeta.get("finite_domain_terminal_contract")!="INTEGRATION_RADIUS_ONLY":
                    reasons.append("finite_domain_contract_mismatch")
                if bool(cmeta.get("small_system_open_ray_completion",False)) != bool(_small_open_auto):
                    reasons.append("open_ray_domain_policy_mismatch")
                if reasons:
                    log(f"IAS path-family checkpoint INVALIDATED: level={level} mesh={mi} pair={pair} reasons={reasons}","CACHE")
                else:
                    z=np.load(family_npz,allow_pickle=True)
                    if "paths" not in z.files:
                        raise ValueError("IAS path-family checkpoint missing 'paths' dataset")
                    paths=[np.asarray(x,float) for x in z["paths"].tolist()]
                    records=meta.get("records",[])
                    if len(paths)==len(records)==len(starts):
                        bad=[]
                        for i,p in enumerate(paths):
                            a=np.asarray(p,float)
                            if a.ndim!=2 or a.shape[1]!=3 or len(a)<2 or not np.all(np.isfinite(a)):
                                bad.append(i)
                                if len(bad)>=8: break
                        incomplete=[]
                        if finite_target:
                            for i,r in enumerate(records):
                                if str(r.get("termination","")) not in {"INTEGRATION_RADIUS","CCP_TERMINAL"}:
                                    incomplete.append(i)
                                    if len(incomplete)>=8: break
                        if bad:
                            log(f"IAS path-family checkpoint INVALID: bad_paths={bad}","WARN")
                        elif incomplete:
                            log(f"IAS path-family checkpoint INVALID: finite-domain incomplete_paths={incomplete}","CACHE")
                        else:
                            cache_valid=True
                            log(f"IAS path-family checkpoint HIT: level={level} mesh={mi} pair={pair} integrator={integrator_effective} source={integrator_source_fp[:12]} paths={len(paths)}","CACHE")
            except Exception as exc:
                log(f"IAS path-family checkpoint ignored: {type(exc).__name__}: {exc}","WARN")
        # A pre-tail checkpoint is mandatory for finite-domain debugging: the expensive
        # primary path family must survive independently of the potentially long tail
        # continuation. This prevents a killed process from repeating the entire ODE stage.
        pre_tail_npz=family_root/f"paths_{family_key[:24]}.pre_tail.npz"
        pre_tail_meta=family_root/f"paths_{family_key[:24]}.pre_tail.json"
        pre_tail_loaded=False
        if (not cache_valid and bool(getattr(args,"ias_tail_recovery_pre_tail_checkpoint",True))
                and pre_tail_npz.exists() and pre_tail_meta.exists()):
            try:
                pmeta=json.loads(pre_tail_meta.read_text(encoding="utf-8"))
                if pmeta.get("key")==family_key and pmeta.get("contract")==family_contract:
                    z=np.load(pre_tail_npz,allow_pickle=True)
                    paths=[np.asarray(x,float) for x in z["paths"].tolist()]
                    records=json.loads(str(z["records_json"].item()))
                    if len(paths)==len(records)==len(starts):
                        pre_tail_loaded=True
                        continuation_mode="PRE_TAIL_CHECKPOINT_REUSE"
                        log(f"IAS PRE-TAIL PATH CHECKPOINT HIT: level={level} mesh={mi} pair={pair} paths={len(paths)}","CACHE")
            except Exception as exc:
                log(f"IAS pre-tail checkpoint ignored: {type(exc).__name__}: {exc}","WARN")

        if not cache_valid and not pre_tail_loaded:
            log(f"IAS PATH-REGEN [1/5] primary path-family integration START: paths={ntheta}","PROGRESS")
            t_post=time.perf_counter()
            if integrator_effective=="geometric_rk2" and bool(getattr(args,"ias_path_endpoint_continuation_enabled",True)):
                try:
                    _rid=_qtaim_ias_path_resume_identity(args,pair,c,starts,r0,ntheta,integrator_source_fp,path_step=family_base_h,target_nuclei=pair_nuclei)
                    _registry=_qtaim_ias_path_resume_registry(args)
                    _candidate=_registry.get(_rid)
                    _ok,_info=_qtaim_ias_path_resume_entry_compatible(_candidate,args=args,pair=pair,center=c,starts=starts,r0=r0,ntheta=ntheta,integrator_source_fp=integrator_source_fp,path_step=family_base_h,target_nuclei=pair_nuclei,current_mesh=m,target_radius=path_target_radius)
                    if not _ok:
                        # The primary key is exact.  A key miss is not itself a scientific rejection:
                        # inspect every stored family with the strict compatibility contract.  This
                        # decouples transport-key drift from scientific acceptance without allowing
                        # proximity or synthetic state reconstruction.
                        _candidates=[]
                        for _rk,_rv in list(_registry.items()):
                            if _rv is _candidate or not isinstance(_rv,dict):
                                continue
                            _ok2,_info2=_qtaim_ias_path_resume_entry_compatible(
                                _rv,args=args,pair=pair,center=c,starts=starts,r0=r0,ntheta=ntheta,
                                integrator_source_fp=integrator_source_fp,path_step=family_base_h,
                                target_nuclei=pair_nuclei,current_mesh=m,target_radius=path_target_radius
                            )
                            if _ok2:
                                _candidates.append((_rk,_rv))
                        if len(_candidates)==1:
                            _candidate=_candidates[0][1]
                            _ok=True
                            _info={"reason":"candidate_lookup_key_miss_recovered","recovered_key":str(_candidates[0][0]),"primary_key":str(_rid)}
                            log(f"IAS PATH-REGEN endpoint candidate recovered after primary-key miss: pair={pair} ntheta={ntheta} candidates=1","CACHE")
                        elif len(_candidates)>1:
                            _ok=False
                            _info={"reason":"ambiguous_compatible_candidates","count":len(_candidates)}
                    resume_info=dict(_info); resume_entry=_candidate if _ok else None
                    if _ok:
                        resume_states=[dict(st,path=np.asarray(st["path"],float).copy()) for st in _candidate["states"]]
                        continuation_mode="ENDPOINT_TAIL_CONTINUATION"
                        resume_base_h=float(_candidate.get("base_h",family_base_h))
                        log(f"IAS PATH-REGEN endpoint continuation ACCEPTED: pair={pair} source_radius={float(_candidate['target_radius']):.6f} path_target={path_target_radius if path_target_radius is not None else 'NONE'} r_work={r_work_radius:.6f} paths={ntheta}","CACHE")
                    else:
                        log(f"IAS PATH-REGEN endpoint continuation FALLBACK: pair={pair} reason={resume_info}","CACHE")
                except Exception as exc:
                    resume_info={"reason":"compatibility_exception","error":f"{type(exc).__name__}: {exc}"}
                    log(f"IAS PATH-REGEN endpoint continuation FALLBACK: {resume_info}","WARN")
            try:
                args._qtaim_tail_logic_trace_tag={
                    "level":int(level),
                    "mesh_index":int(mi),
                    "pair":list(map(int,pair)),
                    "path_count":int(len(starts)),
                    "path_target_radius":(float(path_target_radius) if path_target_radius is not None else None),
                    "reason":"primary_path_family_or_continuation"
                }
            except Exception:
                pass
            # FINITE-DOMAIN SAMPLING CONTRACT:
            # The planner radial interval is the physical representation ceiling for
            # geometric-RK2 regeneration. Adaptive control may shrink below it but may
            # not silently grow above it and under-sample the requested IAS surface.
            trace_args=args
            finite_sampling_step_cap=None
            if path_target_radius is not None:
                finite_sampling_step_cap=max(1.0e-6,min(float(target_interval),float(_dr_ref)))
                trace_args=_qtaim_clone_namespace(args)
                trace_args.ias_geometric_rk2_max_integration_step=float(finite_sampling_step_cap)
                trace_args.ias_aimall_fidelity_max_ode_step=min(
                    float(getattr(args,"ias_aimall_fidelity_max_ode_step",0.15)),
                    float(finite_sampling_step_cap),
                )
                trace_args._qtaim_finite_domain_sampling_step_cap=float(finite_sampling_step_cap)
                trace_args._qtaim_finite_domain_target_levels=int(nlev)
                trace_args._qtaim_finite_domain_sampling_contract=True
                log(
                    f"IAS finite-domain sampling contract: target_levels={int(nlev)} "
                    f"target_interval={finite_sampling_step_cap:.6e} "
                    f"rk2_max_step={float(trace_args.ias_geometric_rk2_max_integration_step):.6e}",
                    "RESOURCE"
                )
            paths,records=_ias_trace_paths_batch_outward(field_obj,np.asarray(starts),trace_args,envelope,path_step,maxsteps,
                target_radius=path_target_radius,target_nuclei=pair_nuclei,checkpoint_path=partial_npz,checkpoint_key=family_key,
                resume_states=resume_states,resume_base_h=resume_base_h)
            elapsed_primary=time.perf_counter()-t_post
            log(f"IAS PATH-REGEN [1/5] primary path-family integration DONE: elapsed={elapsed_primary:.2f}s paths={len(paths)} mode={continuation_mode}","PROGRESS")
            try:
                global _QTAIM_IAS_PATH_RESUME_HANDOFF
                _rs2=None
                _handoff=None
                if not bool(getattr(args,"_qtaim_ias_ignore_global_resume_handoff",False)):
                    _handoff=globals().get("_QTAIM_IAS_PATH_RESUME_HANDOFF",None)
                _starts_fp_current=_qtaim_ias_path_resume_geometry_hash(np.ascontiguousarray(np.asarray(starts,float)),12)
                _handoff_ok=bool(
                    isinstance(_handoff,dict)
                    and str(_handoff.get("starts_fp"))==str(_starts_fp_current)
                    and int(_handoff.get("ntheta",-1))==int(ntheta)
                    and isinstance(_handoff.get("states"),list)
                    and len(_handoff.get("states",[]))==len(starts)
                )
                if _handoff_ok:
                    _rs2=_handoff["states"]
                else:
                    _rs2=getattr(args,"_qtaim_ias_last_path_resume_states",None)
                _register_resume=bool(
                    path_target_radius is not None
                    and isinstance(_rs2,list) and len(_rs2)==len(starts)
                    and all(isinstance(st,dict) for st in _rs2)
                    and all(str(st.get("termination",""))=="INTEGRATION_RADIUS" for st in _rs2)
                )
                if _register_resume:
                    _rid2=_qtaim_ias_path_resume_identity(args,pair,c,starts,r0,ntheta,integrator_source_fp,path_step=family_base_h,target_nuclei=pair_nuclei)
                    _qtaim_ias_path_resume_registry(args)[_rid2]={"state_fp":str(getattr(args,"_qtaim_active_state_fp","unknown-state")),"pair":tuple(map(int,pair)),
                        "center":np.asarray(c,float).copy(),"starts_fp":_qtaim_ias_path_resume_geometry_hash(np.ascontiguousarray(np.asarray(starts,float)),12),
                        "starts":np.asarray(starts,float).copy(),"r0":float(r0),"ntheta":int(ntheta),"integrator_source_fp":integrator_source_fp,
                        "controller_fp":_qtaim_ias_path_controller_fingerprint(args),
                        "base_h":float(_handoff.get("base_h",family_base_h)) if _handoff_ok else (float(_rs2[0].get("base_h",family_base_h)) if _rs2 else family_base_h),
                        "target_nuclei_fp":_qtaim_ias_path_resume_geometry_hash(np.ascontiguousarray(np.asarray(pair_nuclei,float)),12),
                        "target_radius":float(path_target_radius),"R_work":float(r_work_radius),"states":_rs2}
                    log(
                        f"IAS endpoint-continuation source REGISTERED: pair={pair} ntheta={ntheta} "
                        f"path_target={float(path_target_radius):.6f} R_work={r_work_radius:.6f} "
                        f"transport={'GLOBAL_HANDOFF' if _handoff_ok else 'ARGS_ATTRIBUTE'}",
                        "CACHE",
                    )
                else:
                    if path_target_radius is None:
                        log(
                            f"IAS endpoint-continuation source NOT REGISTERED: pair={pair} "
                            "mode=NATURAL_ENVELOPE_NO_FINITE_RESUME_AUTHORITY",
                            "CACHE",
                        )
                    log(
                        f"IAS endpoint-continuation source NOT REGISTERED: pair={pair} ntheta={ntheta} "
                        f"handoff_match={_handoff_ok} handoff_ntheta={_handoff.get('ntheta') if isinstance(_handoff,dict) else None} "
                        f"handoff_states={len(_handoff.get('states',[])) if isinstance(_handoff,dict) and isinstance(_handoff.get('states'),list) else None}",
                        "WARN",
                    )
            except Exception as exc:
                log(f"IAS endpoint-continuation source update skipped: {type(exc).__name__}: {exc}","WARN")
            if bool(getattr(args,"ias_tail_recovery_pre_tail_checkpoint",True)):
                try:
                    parr=np.empty(len(paths),dtype=object)
                    for _i,_p in enumerate(paths): parr[_i]=np.asarray(_p,float)
                    tmp=pre_tail_npz.with_name(pre_tail_npz.name+".tmp")
                    with open(tmp,"wb") as fh:
                        np.savez_compressed(fh,paths=parr,records_json=np.asarray(json.dumps(records),dtype=object)); fh.flush(); os.fsync(fh.fileno())
                    tmp.replace(pre_tail_npz)
                    _atomic_write_json(pre_tail_meta,{"schema":"qtaim-ias-pre-tail-path-family-v1","key":family_key,"contract":family_contract,"path_count":len(paths),"created_at":time.time()})
                    log(f"IAS PRE-TAIL PATH CHECKPOINT SAVE: level={level} mesh={mi} pair={pair} paths={len(paths)}","CACHE")
                except Exception as exc:
                    log(f"IAS pre-tail checkpoint SAVE failed: {type(exc).__name__}: {exc}","WARN")
        path_fallback={}
        if path_target_radius is not None:
            # Emit a compact handoff artifact BEFORE entering the potentially long tail
            # continuation. This makes the exact bottleneck observable even if the process
            # is later interrupted.
            try:
                _handoff=[dict(r) for r in records if str(r.get("termination","")).startswith("TAIL_")]
                _atomic_write_json(
                    Path(getattr(args,"_qtaim_state_dir",getattr(args,"state_dir",".")))/
                    f"ias_tail_handoff_level_{int(level):02d}_mesh_{int(mi):02d}.json",
                    {"schema":"qtaim-ias-tail-handoff-v1","level":int(level),"mesh_index":int(mi),"pair":list(pair),
                     "target_radius":(float(path_target_radius) if path_target_radius is not None else None),"R_work":float(r_work_radius),"path_count":int(len(records)),
                     "handoff_count":int(len(_handoff)),"records":_handoff}
                )
            except Exception as exc:
                log(f"IAS tail handoff artifact failed: {type(exc).__name__}: {exc}","WARN")
            if _small_open_auto and not _finite_ias_production:
                path_fallback={
                    "enabled":False,"attempted":0,"recovered":0,"remaining":[],
                    "reason":"SMALL_SYSTEM_AUTO_OPEN_RAY_COMPLETION"
                }
                _tail_remaining=[]
                log(
                    "IAS PATH-REGEN [2/5] global tail continuation SKIPPED: "
                    "Auto/open-ray domain separation; problem rays escalate locally",
                    "PROGRESS"
                )
            else:
                log(f"IAS PATH-REGEN [2/5] finite-domain tail continuation START: paths={len(paths)}","PROGRESS")
                t_tail=time.perf_counter()
                paths,records,path_fallback=_ias_recover_failed_path_family(
                    field_obj,np.asarray(starts),args,envelope,path_step,maxsteps,
                    target_radius=path_target_radius,target_nuclei=pair_nuclei,
                    paths=paths,records=records
                )
                _tail_remaining=[int(x) for x in path_fallback.get("remaining",[])]
                log(f"IAS PATH-REGEN [2/5] finite-domain tail continuation DONE: elapsed={time.perf_counter()-t_tail:.2f}s recovered={int(path_fallback.get('recovered',0))} remaining={len(_tail_remaining)}","PROGRESS")

            # on a ring surface the BCP lanes launched closest to the RCP direction
            # run into the RCP (grad rho = 0) and cannot reach a finite IAS target; they
            # are not needed because the RCP neighbourhood is represented exactly by the
            # RCP hole-fill and seam lanes added before mesh assembly.  Such stalled lanes
            # (ending within ias_rcp_stall_radius of an RCP of this sheet, at most 20% of
            # the family) are removed instead of failing the whole surface.
            if _tail_remaining and rcp_conditioned and isinstance(rcp_guidance,dict):
                try:
                    _rcp_pts=np.asarray([it["position"] for it in (rcp_guidance.get("associated_rcps") or [])
                                         if it.get("position") is not None and float(it.get("distance",1e9))<=4.5],float).reshape(-1,3)
                    _rst=float(getattr(args,"ias_rcp_stall_radius",0.6))
                    _stalled=[g for g in _tail_remaining if len(_rcp_pts) and
                              float(np.min(np.linalg.norm(_rcp_pts-np.asarray(paths[g],float)[-1][None,:],axis=1)))<=_rst]
                    if _stalled and len(_stalled)==len(_tail_remaining) and len(_stalled)<=0.2*len(paths):
                        _keep=[i for i in range(len(paths)) if i not in set(_stalled)]
                        paths=[paths[i] for i in _keep]; records=[dict(records[i]) for i in _keep]
                        launch_angles=np.asarray(launch_angles,float)[_keep]
                        starts=[starts[i] for i in _keep]
                        for _ri,_rr in enumerate(records,1):
                            _rr["path_index"]=int(_ri)
                        ntheta=len(paths)
                        log(f"IAS RCP-stalled lanes removed before hole fill: pair={pair} removed={len(_stalled)} "
                            f"remaining_paths={ntheta}","QTAIM")
                        _tail_remaining=[]
                except Exception as _rs_exc:
                    log(f"IAS RCP-stalled lane pruning skipped: pair={pair} {type(_rs_exc).__name__}: {_rs_exc}","WARN")
            # Strict finite-domain production cannot continue to reference probing or
            # mesh assembly when authoritative paths did not reach the requested domain.
            # Persist a compact geometry-efficiency diagnosis first so a failed run
            # explains whether the paths are merely slow or geometrically tangent to
            # the nuclear-radius surface.
            if _tail_remaining:
                try:
                    _tail_diag=[]
                    nuclei=np.asarray(pair_nuclei,float)
                    for _gid in _tail_remaining:
                        pa=np.asarray(paths[_gid],float)
                        if len(pa)<2:
                            continue
                        seg=np.linalg.norm(np.diff(pa,axis=0),axis=1)
                        arc=float(np.sum(seg))
                        rvals=np.min(np.linalg.norm(pa[:,None,:]-nuclei[None,:,:],axis=2),axis=1)
                        start_r=float(rvals[0]); end_r=float(rvals[-1])
                        radial_gain=end_r-start_r
                        nearest=int(np.argmin(np.linalg.norm(pa[-1][None,:]-nuclei,axis=1)))
                        rv=pa[-1]-nuclei[nearest]
                        rn=float(np.linalg.norm(rv))
                        stepvec=pa[-1]-pa[-2]
                        sn=float(np.linalg.norm(stepvec))
                        radial_cos=float(np.dot(stepvec,rv)/(max(sn,1e-30)*max(rn,1e-30)))
                        _tail_diag.append({
                            "path_index":int(_gid+1),
                            "arc":arc,
                            "radius_start":start_r,
                            "radius_end":end_r,
                            "radial_gain":radial_gain,
                            "radial_efficiency":radial_gain/max(arc,1e-30),
                            "final_step_radial_cos":radial_cos,
                            "steps":int(len(pa)-1),
                            "termination":str(records[_gid].get("termination","UNKNOWN")),
                        })
                    _diag_path=Path(getattr(args,"_qtaim_state_dir",getattr(args,"state_dir",".")))/"ias_tail_geometry_efficiency.json"
                    eff=np.asarray([d["radial_efficiency"] for d in _tail_diag],float) if _tail_diag else np.empty(0)
                    rc=np.asarray([d["final_step_radial_cos"] for d in _tail_diag],float) if _tail_diag else np.empty(0)
                    ar=np.asarray([d["arc"] for d in _tail_diag],float) if _tail_diag else np.empty(0)
                    _atomic_write_json(_diag_path,{
                        "schema":"qtaim-ias-tail-geometry-efficiency-v1",
                        "script_version":SCRIPT_VERSION,
                        "release_revision":RELEASE_REVISION,
                        "path_target_radius":(float(path_target_radius) if path_target_radius is not None else None),
                            "R_work":float(r_work_radius),
                        "remaining_paths":len(_tail_remaining),
                        "summary":{
                            "radial_efficiency_p05_p50_p95":(
                                np.nanpercentile(eff,[5,50,95]).tolist() if eff.size else [None,None,None]),
                            "final_step_radial_cos_p05_p50_p95":(
                                np.nanpercentile(rc,[5,50,95]).tolist() if rc.size else [None,None,None]),
                            "arc_p05_p50_p95":(
                                np.nanpercentile(ar,[5,50,95]).tolist() if ar.size else [None,None,None]),
                        },
                        "paths":_tail_diag
                    })
                    log(
                        "IAS TAIL GEOMETRY DIAGNOSTIC: "
                        f"radial_efficiency_p05/p50/p95={np.nanpercentile(eff,[5,50,95]) if eff.size else [np.nan,np.nan,np.nan]} "
                        f"final_radial_cos_p05/p50/p95={np.nanpercentile(rc,[5,50,95]) if rc.size else [np.nan,np.nan,np.nan]} "
                        f"arc_p05/p50/p95={np.nanpercentile(ar,[5,50,95]) if ar.size else [np.nan,np.nan,np.nan]} "
                        f"artifact={_diag_path}",
                        "QTAIM"
                    )
                except Exception as exc:
                    log(f"IAS tail geometry diagnostic write failed: {type(exc).__name__}: {exc}","WARN")

                regen_records.append({
                    "mesh_index":mi,
                    "pair":pair,
                    "status":"DOMAIN_COVERAGE_FAIL",
                    "path_target_radius":(float(path_target_radius) if path_target_radius is not None else None),
                            "R_work":float(r_work_radius),
                    "path_records":records,
                    "path_fallback":dict(path_fallback),
                    "reference_probe":{"status":"SKIPPED_AFTER_PRODUCTION_COVERAGE_FAIL"},
                })
                out.append(m)
                log(
                    f"IAS DOMAIN COVERAGE FAIL: unresolved tail paths={len(_tail_remaining)}/{len(records)}; "
                    "reference probe and mesh assembly skipped to preserve strict fail-closed semantics",
                    "WARN"
                )
                continue

        # This stage can be reached through three valid paths: cold primary integration,
        # pre-tail checkpoint reuse, or natural-open IAS mode without finite tail continuation.
        # Measure the whole per-mesh regeneration stage from its unconditional start rather
        # than referencing branch-local timers that may legitimately not exist.
        elapsed_post=time.perf_counter()-t_regen_mesh
        _qtaim_stage_progress_end()
        log(f"IAS PATH-REGEN [3/5] checkpointing path family: elapsed={elapsed_post:.2f}s","PROGRESS")
        if not cache_valid:
            tmp=family_root/f".{family_npz.name}.tmp"
            tmp.unlink(missing_ok=True)
            parr=np.empty(len(paths),dtype=object)
            for _i,_p in enumerate(paths):
                parr[_i]=np.asarray(_p,float)
            # Pass an opened binary file handle so NumPy does NOT append ".npz"
            # to the temporary filename.  The previous Path-based call silently
            # created "...npz.tmp.npz", then os.replace() looked for "...npz.tmp".
            with open(tmp,"wb") as _fh:
                np.savez_compressed(_fh,paths=parr)
                _fh.flush()
                os.fsync(_fh.fileno())
            tmp.replace(family_npz)
            _atomic_write_json(family_meta,{
                "schema":"qtaim-ias-path-family-v3","key":family_key,
                "contract":family_contract,
                "state_fingerprint":str(getattr(args,"_qtaim_active_state_fp","unknown-state")),
                "level":int(level),"mesh_index":int(mi),"pair":list(pair),
                "ntheta":int(ntheta),"nlev":int(nlev),"path_step":float(path_step),
                "ias_target_input_radius":float(ias_target_input_radius),"path_target_radius":(float(path_target_radius) if path_target_radius is not None else None),"records":records,
                "path_count":len(paths),"created_at":time.time(),"path_fallback":path_fallback,
                "cache_scientific_status":(
                    "OPEN_RAY_IAS_GEOMETRY_COMPLETE"
                    if path_target_radius is None
                    else "COMPLETE_ONLY_IF_FINITE_DOMAIN_PATHS_REACH_TARGET"
                ),
            })
        log(
            f"IAS path-family cache contract: schema=qtaim-ias-path-family-v3 "
            f"integrator={integrator_effective} source={integrator_source_fp[:12]} "
            f"finite_domain_target={bool(path_target_radius is not None)} "
            f"path_target_radius={path_target_radius if path_target_radius is not None else 'NONE'} "
            f"radial_geometry=True open_ray_mode={bool(path_target_radius is None)}",
            "CACHE"
        )
        t_cov=time.perf_counter()
        log(f"IAS PATH-REGEN [3/5] domain/endpoint audit START: paths={len(paths)}/{len(starts)}","PROGRESS")
        coverage_audit=_ias_dp54_domain_coverage_audit(paths,records,np.asarray(starts),path_target_radius,pair_nuclei,args,level=level,pair=pair)
        path_coverage_certificate={
            "schema":"qtaim-ias-path-family-coverage-v2",
            "PASS":bool(coverage_audit.get("coverage",coverage_audit.get("PASS",False))),
            "natural_open_termination_pass":bool(coverage_audit.get("natural_open_termination_pass",False)),
            "finite_domain_target_enabled":bool(path_target_radius is not None),
            "path_target_radius":(float(path_target_radius) if path_target_radius is not None else None),
            "family_expected":int(len(starts)),
            "family_returned":int(len(paths)),
            "records_returned":int(len(records)),
            # Canonical semantics: target_radius is the IAS path target only.
            # R_work is recorded separately and must never become a basin-boundary target.
            "target_radius":(float(path_target_radius) if path_target_radius is not None else None),
            "R_work":float(r_work_radius),
            "domain_semantics":("EXPLICIT_FINITE_IAS_TARGET" if path_target_radius is not None else "NATURAL_ENVELOPE"),
            "termination_counts":{str(k):sum(1 for r in records if str(r.get("termination"))==str(k))
                                  for k in sorted({str(r.get("termination")) for r in records})},
            "unresolved_path_indices":[int(x) for x in coverage_audit.get("unresolved_path_indices",[])],
            "radius_end_min":coverage_audit.get("radius_end_min"),
            "radius_end_max":coverage_audit.get("radius_end_max"),
            "coverage_audit":dict(coverage_audit),
            "path_fallback":dict(path_fallback)
        }
        log(f"IAS PATH-REGEN [3/5] domain/endpoint audit DONE: elapsed={time.perf_counter()-t_cov:.2f}s","PROGRESS")
        if _small_open_auto:
            reference_probe={
                "status":"SKIPPED_SMALL_SYSTEM_OPEN_RAY_AUTO",
                "summary":{"total":0,"termination_contract_ok":0,"endpoint_agreement_ok":0,"arc_agreement_ok":0}
            }
            log("IAS PATH-REGEN [4/5] reference probe SKIPPED: Auto/open-ray path","PROGRESS")
        elif bool(getattr(args,"ias_dp54_reference_probe_enabled",False)):
            t_ref=time.perf_counter()
            log("IAS PATH-REGEN [4/5] reference probe START","PROGRESS")
            reference_probe=_ias_dp54_reference_probe(field_obj,np.asarray(starts),args,path_target_radius,pair_nuclei,records)
            log(f"IAS PATH-REGEN [4/5] reference probe DONE: elapsed={time.perf_counter()-t_ref:.2f}s","PROGRESS")
        else:
            reference_probe={
                "status":"DISABLED",
                "summary":{"total":0,"termination_contract_ok":0,"endpoint_agreement_ok":0,"arc_agreement_ok":0}
            }
            log("IAS PATH-REGEN [4/5] reference probe SKIPPED: disabled in production","PROGRESS")
        term_counts={}
        for _rec in records:
            _term=str(_rec.get("termination","UNKNOWN"))
            term_counts[_term]=term_counts.get(_term,0)+1
        log(
            f"IAS integration-domain path audit: level={level} pair={pair} "
            f"R_work={r_work_radius:.6f} path_target={path_target_radius if path_target_radius is not None else 'NONE'} "
            f"envelope_display_only={envelope:.3e} "
            f"termination_counts={term_counts} "
            f"arc_min={min((float(r.get('arc',0.0)) for r in records),default=float('nan')):.4e} "
            f"arc_max={max((float(r.get('arc',0.0)) for r in records),default=float('nan')):.4e} "
            f"radius_end_min={min((float(r.get('radius_end',float('nan'))) for r in records if r.get('radius_end') is not None),default=float('nan')):.6f} "
            f"radius_end_max={max((float(r.get('radius_end',float('nan'))) for r in records if r.get('radius_end') is not None),default=float('nan')):.6f} "
            f"rk_err_max={max((float(r.get('max_rk_error')) for r in records if r.get('max_rk_error') is not None and np.isfinite(float(r.get('max_rk_error')))),default=float('nan')):.3e} "
            f"rho_inc_max={max((float(r.get('max_rho_increase',0.0)) for r in records),default=0.0):.3e} "
            f"reject_max={max((int(r.get('rejected_steps',0)) for r in records),default=0)} "
            f"ratio_max={( max(( float(r.get('ratio_max')) for r in records if r.get('ratio_max') is not None and np.isfinite(float(r.get('ratio_max'))) ), default=float('nan')) ):.3e} "
            f"ratio_available={any(r.get('ratio_max') is not None for r in records)} "
            f"rk_error_estimator={str(records[0].get('error_estimator','UNKNOWN')) if records else 'UNKNOWN'} "
            f"tail_hits={int(sum(str(r.get('termination'))=='TAIL_GRADIENT_STOP' for r in records))} "
            f"reference={reference_probe.get('status','UNKNOWN')} "
            f"term={reference_probe.get('summary',{}).get('termination_contract_ok',0)}/"
            f"{reference_probe.get('summary',{}).get('total',0)} "
            f"endpoint={reference_probe.get('summary',{}).get('endpoint_agreement_ok',0)}/"
            f"{reference_probe.get('summary',{}).get('total',0)} "
            f"arc={reference_probe.get('summary',{}).get('arc_agreement_ok',0)}/"
            f"{reference_probe.get('summary',{}).get('total',0)}",
            "QTAIM"
        )
        forensic_dir=Path(getattr(args,"_qtaim_state_dir",getattr(args,"state_dir",".")))
        forensic_dir.mkdir(parents=True,exist_ok=True)
        forensic_payload={
            "schema":"qtaim-ias-path-family-forensic-v3",
            "level":int(level),
            "mesh_index":int(mi),
            "pair":list(pair),
            "path_target_radius":(float(path_target_radius) if path_target_radius is not None else None),
            "R_work":float(r_work_radius),
            "domain_semantics":("EXPLICIT_FINITE_IAS_TARGET" if path_target_radius is not None else "NATURAL_ENVELOPE"),
            "path_step":float(path_step),
            "max_steps":int(maxsteps),
            "termination_counts":term_counts,
            "reference_probe":reference_probe,
            "coverage_audit":coverage_audit,
            "records":records
        }
        try:
            _atomic_write_json(
                forensic_dir/f"ias_path_family_forensic_level_{int(level):02d}_mesh_{int(mi):02d}.json",
                forensic_payload
            )
        except Exception as exc:
            log(f"IAS path-family forensic artifact write failed: {type(exc).__name__}: {exc}","WARN")
        if bool(getattr(args,"ias_dp54_emit_path_summary",False) or _small_open_auto):
            for rec in records:
                log(
                    f"IAS path {int(rec.get('path_index',0))}/{len(records)} "
                    f"term={rec.get('termination')} steps={int(rec.get('steps',0))} "
                    f"arc={float(rec.get('arc',0.0)):.6e} "
                    f"r={float(rec.get('radius_end',float('nan'))):.6f} "
                    f"h=[{float(rec.get('min_step',float('nan'))):.3e},{float(rec.get('max_step',float('nan'))):.3e}] "
                    f"h_final={rec.get('h_final')} "
                    f"ratio=[{rec.get('ratio_min')},{rec.get('ratio_max')}] "
                    f"rejects={int(rec.get('rejected_steps',0))} "
                    f"rho={float(rec.get('rho_start',float('nan'))):.6e}->{float(rec.get('rho_end',float('nan'))):.6e} "
                    f"dρ/ds={rec.get('drho_ds_fd_mean')} "
                    f"dr/ds={rec.get('radial_dr_ds_mean')} "
                    f"κmax={rec.get('curvature_max')}",
                    "DEBUG_PATH"
                )
        log("IAS PATH-REGEN [5/5] path-family telemetry/QC START","PROGRESS")
        if records:
            def _finite_metric(rec,key):
                val=rec.get(key,None)
                try:
                    return float(val) if val is not None and np.isfinite(float(val)) else np.nan
                except (TypeError,ValueError):
                    return np.nan
            _rat=np.asarray([_finite_metric(r,"ratio_mean") for r in records],float)
            _hfin=np.asarray([float(r.get("h_final",np.nan)) for r in records],float)
            _hmin=np.asarray([float(r.get("min_step",np.nan)) for r in records],float)
            _rej=np.asarray([float(r.get("rejected_steps",0)) for r in records],float)
            _rat_finite=_rat[np.isfinite(_rat)]; _hfin_finite=_hfin[np.isfinite(_hfin)]
            _hmin_finite=_hmin[np.isfinite(_hmin)]; _rej_finite=_rej[np.isfinite(_rej)]
            def _qstats(v): return "NOT_AVAILABLE" if v.size==0 else np.percentile(v,[5,50,95])
            log(
                f"IAS path-integrator controller summary level={level} pair={pair}: "
                f"h_final_p05/p50/p95={_qstats(_hfin_finite)} "
                f"h_min_p05/p50/p95={_qstats(_hmin_finite)} "
                f"ratio_mean_p05/p50/p95={_qstats(_rat_finite)} "
                f"rejects_p05/p50/p95={_qstats(_rej_finite)}",
                "QTAIM"
            )
        _allowed_terminal_terms=(
            {"INTEGRATION_RADIUS","CCP_TERMINAL"} if path_target_radius is not None else {"RHO_ENVELOPE","CCP_TERMINAL"}
        )
        for rec in records:
            if str(rec.get("termination")) not in _allowed_terminal_terms:
                log(f"IAS path anomaly mesh={mi} level={level} path={rec['path_index']}/{ntheta} term={rec['termination']} steps={rec['steps']} arc={rec['arc']:.4e}","WARN")
        if not paths or min(len(q) for q in paths)<2:
            out.append(m); continue
        log("IAS PATH-REGEN [5/5] path-family telemetry/QC DONE; entering geometric mesh assembly","PROGRESS")
        _t_mesh=time.perf_counter()
        log("IAS MESH ASSEMBLY [1/4] cumulative arclength START","PROGRESS")
        if rcp_conditioned:
            _hf_drop=[]
            _hf=_qtaim_rcp_hole_fill_paths(
                field_obj,args,c,u,v,paths,launch_angles,rcp_guidance,
                envelope,path_step,maxsteps,path_target_radius,pair_nuclei,r0,drop_out=_hf_drop
            )
            if _hf:
                _dropset=set(int(x) for x in _hf_drop)
                _all=[(float(np.mod(a_,2.0*np.pi)),np.asarray(p_,float),dict(r_))
                      for _k,(a_,p_,r_) in enumerate(zip(launch_angles,paths,records)) if _k not in _dropset]
                _all+=[(float(np.mod(a_,2.0*np.pi)),np.asarray(p_,float),dict(r_)) for a_,p_,r_ in _hf]
                _all.sort(key=lambda t:t[0])
                launch_angles=np.asarray([t[0] for t in _all],float)
                paths=[t[1] for t in _all]; records=[t[2] for t in _all]
                for _ri,_rr in enumerate(records,1):
                    _rr["path_index"]=int(_ri)
                ntheta=len(paths)
                log(f"IAS RCP hole fill (regeneration): pair={pair} lanes={len(_hf)} ntheta={ntheta} "
                    f"closest_rcp_distance_min={min(r.get('rcp_closest_distance',float('inf')) for _,_,r in _hf):.3e} "
                    f"hole_radius_before={max(r.get('rcp_hole_radius_before',0.0) for _,_,r in _hf):.3e}","QTAIM")
                _dbg=os.environ.get("QTAIM_DEBUG_HOLEFILL_DIR")
                if _dbg:
                    try:
                        Path(_dbg).mkdir(parents=True,exist_ok=True)
                        np.savez(Path(_dbg)/f"holefill_regen_{int(pair[0])}_{int(pair[1])}.npz",
                                 angles=np.asarray(launch_angles,float),
                                 paths=np.asarray([np.asarray(q,float) for q in paths],dtype=object),
                                 origins=np.asarray([str(r.get('trajectory_origin','')) for r in records]),
                                 center=np.asarray(c,float),u=np.asarray(u,float),v=np.asarray(v,float),r0=float(r0),nlev=int(nlev))
                    except Exception as _e:
                        log(f"hole fill debug dump failed: {_e}","WARN")
        if path_target_radius is not None:
            paths=_qtaim_dp54_spline_densify_paths(paths,nlev,args)
        lengths=[]; cum_arcs=[]
        for pa in paths:
            dd=np.linalg.norm(np.diff(pa,axis=0),axis=1); cum=np.concatenate(([0.0],np.cumsum(dd))); cum_arcs.append(cum); lengths.append(float(cum[-1]))
        _t_interp=time.perf_counter()
        log(f"IAS MESH ASSEMBLY [1/4] cumulative arclength DONE: elapsed={_t_interp-_t_mesh:.4f}s","PROGRESS")
        stored_min=min(len(q) for q in paths)
        ncommon=min(nlev,stored_min)
        # Keep regeneration termination semantics identical to the centralized IAS path
        # target policy.  ``path_target_radius`` is the only authority for a finite IAS
        # endpoint; R_work / ias_target_input_radius is only the outer quadrature domain.
        finite_target=bool(
            path_target_radius is not None
            and np.isfinite(float(path_target_radius)) and float(path_target_radius)>0.0
        )
        natural_open_terms={"RHO_ENVELOPE","CCP_TERMINAL"}
        small_open_finite_terms={
            "RHO_ENVELOPE","TAIL_GRADIENT_STOP","TAIL_DIRECTION_HANDOFF",
            "INTEGRATION_RADIUS","GRADIENT_FLOOR","CCP_TERMINAL"
        }
        if path_target_radius is None:
            allowed_terms=natural_open_terms
        elif _small_open_auto:
            allowed_terms=small_open_finite_terms
        else:
            allowed_terms={"INTEGRATION_RADIUS","CCP_TERMINAL"}
        term_bad=[r for r in records if str(r.get("termination")) not in allowed_terms]
        natural_open_termination_pass=bool(
            path_target_radius is None
            and len(records)==len(paths)==int(ntheta)
            and len(term_bad)==0
            and all(str(r.get("termination")) in {"RHO_ENVELOPE","CCP_TERMINAL"} for r in records)
        )
        rho_bad=[r for r in records if not bool(r.get("rho_monotone",True))]
        require_coverage=(
            bool(getattr(args,"ias_dp54_require_domain_coverage",True))
            and path_target_radius is not None
            and not _small_open_auto
        )
        require_rho_monotone=bool(getattr(args,"ias_dp54_require_rho_monotonicity",True))
        if rho_bad and require_rho_monotone:
            log(f"IAS RHO-MONOTONICITY FAIL (batched): level={level} pair={pair} "
                f"violating_paths={len(rho_bad)}/{len(records)} max_rho_increase={max((float(r.get('max_rho_increase',0.0)) for r in rho_bad),default=0.0):.3e}; surface construction rejected", "WARN")
            regen_records.append({"mesh_index":mi,"pair":pair,"status":"RHO_MONOTONICITY_FAIL","path_records":records})
            out.append(m); continue
        if term_bad and require_coverage and not _small_open_auto:
            log(f"IAS DOMAIN COVERAGE FAIL (batched): level={level} pair={pair} path_target={path_target_radius:.6f} "
                f"unresolved_paths={len(term_bad)}/{len(records)}; surface construction rejected", "WARN")
            regen_records.append({"mesh_index":mi,"pair":pair,"status":"DOMAIN_COVERAGE_FAIL",
                                  "target_radius":float(path_target_radius),"R_work":float(r_work_radius),"coverage_audit":coverage_audit,
                                  "reference_probe":reference_probe,"path_records":records})
            out.append(m); continue
        if path_target_radius is not None and stored_min < nlev:
            raise RuntimeError(
                "IAS finite-domain radial sampling contract failed: "
                f"target_levels={int(nlev)} stored_min={int(stored_min)} "
                f"path_step={float(path_step):.6e} "
                f"sampling_step_cap={float(getattr(args,'_qtaim_finite_domain_sampling_step_cap',0.0)):.6e}"
            )
        if not lengths or not np.all(np.isfinite(lengths)) or min(lengths)<=1e-12:
            out.append(m); continue
        # IMPORTANT: paths may legitimately terminate at different physical
        # radii because the atomic integration sphere is centered on a nucleus, while
        # the IAS is a single curved manifold. A common *physical arclength* cutoff was
        # therefore mathematically wrong: the shortest path truncated the entire IAS and
        # discarded valid outer portions of longer paths. The mesh parameter is now the
        # normalized arclength t in [0,1] on each path. Adjacent-path spacing is then
        # certified from the actual 3-D mesh edges, exactly where the IAS mesh criterion
        # belongs. No path is allowed into production unless its own integration-domain
        # endpoint was certified above.
        ncommon=max(2,ncommon)
        # Composite mesh budget MUST be applied before interpolation/allocation.
        # Otherwise we spend O(Ntheta*Nrequested_radial) work building a mesh that
        # will immediately be discarded by the vertex cap.
        vertex_cap=int(getattr(args,"ias_gradient_regeneration_max_vertices",16384))
        requested_ncommon=int(ncommon)
        planned_ncommon=min(
            requested_ncommon,
            max(2, vertex_cap//max(ntheta,1))
        )
        if planned_ncommon != requested_ncommon:
            log(
                f"IAS mesh radial planner: requested_levels={requested_ncommon} "
                f"planned_levels={planned_ncommon} angular_points={ntheta} "
                f"vertex_cap={vertex_cap}",
                "RESOURCE"
            )
        ncommon=int(planned_ncommon)
        tgrid=np.linspace(0.0,1.0,ncommon)

        # Vectorized interpolation over all paths for each normalized arclength level.
        # The geometric definition is unchanged: each path is parameterized by its own
        # cumulative arclength and sampled at the same normalized t in [0,1].
        #
        # The old implementation nested Python loops over (ncommon, ntheta), which
        # became a dominant cost once ntheta reached 112/296.  We retain one small
        # loop over paths only for variable-length searchsorted; all point arithmetic
        # is NumPy-vectorized and no surface/evaluator call occurs here.
        rings=np.empty((ncommon,ntheta,3),float)
        for j,(pa,cum,L) in enumerate(zip(paths,cum_arcs,lengths)):
            s_targets=tgrid*float(L)
            idx=np.searchsorted(cum,s_targets,side='right')-1
            idx=np.clip(idx,0,max(len(pa)-2,0))
            j2=np.minimum(idx+1,len(pa)-1)
            ds=np.asarray(cum[j2]-cum[idx],float)
            alpha=np.divide(
                s_targets-np.asarray(cum[idx],float),
                ds,
                out=np.zeros_like(s_targets),
                where=ds>1e-15,
            )
            pa_arr=np.asarray(pa,float)
            p0=pa_arr[idx]
            p1=pa_arr[j2]
            rings[:,j,:]=(1.0-alpha[:,None])*p0+alpha[:,None]*p1
        _t_conn=time.perf_counter()
        log(f"IAS MESH ASSEMBLY [2/4] normalized-arclength interpolation DONE: elapsed={_t_conn-_t_interp:.4f}s","PROGRESS")
        log("IAS MESH ASSEMBLY [3/4] connectivity START","PROGRESS")
        # Preserve the BCP common-start topology, but do not invent a periodic closing
        # seam when the final IAS envelope ring contains a conspicuously separated pair
        # of paths. This is the same deterministic seam policy used by the seed builder.
        rings_arr=rings.reshape((ncommon,ntheta,3))
        if rcp_conditioned:
            rings_arr,_kept,_removed=_qtaim_ias_prune_coalescing_lanes(rings_arr,records,args,pair=pair,label="regeneration",
                                                                       paths=paths,rcp_guidance=rcp_guidance,field=field_obj)
            if _removed:
                paths=[paths[i] for i in _kept]; records=[records[i] for i in _kept]
                launch_angles=np.asarray(launch_angles,float)[_kept]
                for _ri,_rr in enumerate(records,1):
                    _rr["path_index"]=int(_ri)
                ntheta=len(paths)
            # the RCP hole fill and the lane pruning change the family after the
            # pre-assembly coverage audit; certify the family that is actually triangulated.
            try:
                _cov2=_ias_dp54_domain_coverage_audit(paths,records,np.asarray([np.asarray(q,float)[0] for q in paths]),
                                                      path_target_radius,pair_nuclei,args,level=level,pair=pair)
                path_coverage_certificate=dict(path_coverage_certificate)
                path_coverage_certificate.update({
                    "PASS":bool(_cov2.get("coverage",_cov2.get("PASS",False))),
                    "natural_open_termination_pass":bool(_cov2.get("natural_open_termination_pass",False)),
                    "family_expected":int(len(paths)),"family_returned":int(len(paths)),"records_returned":int(len(records)),
                    "termination_counts":{str(k):sum(1 for r in records if str(r.get("termination"))==str(k))
                                          for k in sorted({str(r.get("termination")) for r in records})},
                    "unresolved_path_indices":[int(x) for x in _cov2.get("unresolved_path_indices",[])],
                    "radius_end_min":_cov2.get("radius_end_min"),"radius_end_max":_cov2.get("radius_end_max"),
                    "coverage_audit":dict(_cov2),
                })
            except Exception as _cexc:
                log(f"IAS regeneration post-fill coverage re-audit failed: {type(_cexc).__name__}: {_cexc}","WARN")
        V=np.vstack([c[None,:],rings_arr.reshape((-1,3))])
        seam_policy=_qtaim_ias_periodic_seam_policy(
            V[1+(ncommon-1)*ntheta:1+ncommon*ntheta],
            float(getattr(args,'ias_target_spacing',0.15)),
            float(getattr(args,'ias_max_edge_factor',1.10)),
            launch_angles=launch_angles,
            rcp_guidance=rcp_guidance,
            rcp_conditioned=rcp_conditioned,
        )
        if bool(seam_policy.get("rcp_guided",False)) and seam_policy.get("cut_edge_index") is not None:
            seam_policy=_qtaim_ias_geometry_validated_seam_cut(
                V,ntheta,ncommon,seam_policy,launch_angles=launch_angles,
                rcp_guidance=rcp_guidance,
                zero_tol=float(getattr(args,"qtaim_mesh_zero_area_tol",1e-14)),
                search_radius=3,
            )
            if seam_policy.get("geometry_validation_status")=="NO_GEOMETRICALLY_VALID_CANDIDATE":
                raise RuntimeError(
                    f"IAS_RCP_SEAM_GEOMETRY_UNRESOLVED pair={pair} "
                    f"candidates={seam_policy.get('geometry_validation_candidates',[])}"
                )
            if seam_policy.get("geometry_validation_adjusted_cut"):
                log(
                    f"IAS RCP seam geometry selector adjusted cut: pair={pair} "
                    f"from={int(seam_policy.get('geometry_validation_base_cut'))} "
                    f"to={int(seam_policy.get('cut_edge_index'))} "
                    f"selected={seam_policy.get('geometry_validation_selected',{})}",
                    "QTAIM",
                )
        if rcp_conditioned:
            seam_policy=_qtaim_ias_multi_rcp_seam_override(
                field_obj,paths,rcp_guidance,seam_policy,V,ntheta,ncommon,args,pair)
        periodic_closed=bool(seam_policy.get('periodic_closed',True))
        cut_edge_index=_qtaim_seam_policy_cut_spec(seam_policy)
        if bool(rcp_conditioned) and bool(seam_policy.get("rcp_guided",False)) and seam_policy.get("geometry_validation_status")!="PASS":
            raise RuntimeError(
                f"IAS_RCP_SEAM_GEOMETRY_UNCERTIFIED pair={pair} seam_policy={seam_policy}"
            )
        T=[]
        for j in _ias_ring_edge_indices(ntheta,periodic_closed,cut_edge_index):
            b=1+j; d=1+(j+1)%ntheta
            T.append((0,d,b))
        for lev in range(ncommon-1):
            base0=1+lev*ntheta; base1=1+(lev+1)*ntheta
            for j in _ias_ring_edge_indices(ntheta,periodic_closed,cut_edge_index):
                a=base0+j; b=base0+(j+1)%ntheta
                cc=base1+(j+1)%ntheta; d=base1+j
                T.extend(((a,b,cc),(a,cc,d)))
        T=np.asarray(T,np.int32)
        if rcp_conditioned:
            T,_rib=_qtaim_close_coincident_seam_ribbon(V,T,ntheta,ncommon,periodic_closed,cut_edge_index)
            if _rib:
                log(f"IAS RCP seam ribbon closed up to the RCP (regeneration): pair={pair} triangles={_rib}","QTAIM")
        log(f"IAS MESH ASSEMBLY [3/4] connectivity DONE: vertices={len(V)} triangles={len(T)} elapsed={time.perf_counter()-_t_conn:.4f}s","PROGRESS")
        cap=int(getattr(args,'ias_gradient_regeneration_max_vertices',16384))
        if len(V)>cap:
            # This is an internal implementation error: the pre-build planner and
            # allocation contract were violated. Never silently return the old mesh.
            log(
                f"IAS INTERNAL ERROR: post-build vertex cap violation "
                f"vertices={len(V)} cap={cap} requested_levels={requested_ncommon} "
                f"planned_levels={ncommon} angular_points={ntheta}",
                "FATAL",
            )
            raise RuntimeError("IAS pre-build vertex-budget contract violated")
        log(f"IAS MESH ASSEMBLY [4/4] vertex normals/side brackets START: triangles={len(T)} vertices={len(V)}","PROGRESS")
        _tn=time.perf_counter()
        N=_mesh_vertex_normals({"vertices":V,"triangles":T})
        assembly_elapsed=time.perf_counter()-_t_mesh
        log(f"IAS MESH ASSEMBLY [4/4] vertex normals DONE: elapsed={time.perf_counter()-_tn:.4f}s total_assembly={assembly_elapsed:.4f}s","PROGRESS")
        eps=max(1e-4,min(2e-2,0.25*r0))
        LO=V-eps*N; HI=V+eps*N
        nm=dict(m); nm.update({"vertices":V.tolist(),"triangles":T.tolist(),"side_lo":LO.tolist(),"side_hi":HI.tolist(),"bcp_center_vertex":0,"bcp_fan_triangles":int(len(_ias_ring_edge_indices(ntheta,periodic_closed,cut_edge_index))),
            "growth_levels":int(ncommon),"angular_points":int(ntheta),"growth_ring_radius":float(r0),
            "growth_step":float(resume_base_h if continuation_mode=="ENDPOINT_TAIL_CONTINUATION" and resume_base_h is not None else path_step),
            "growth_basis_u":u.tolist(),"growth_basis_v":v.tolist(),"growth_basis_w":w.tolist(),
            "ias_path_coverage_certificate":dict(path_coverage_certificate),
            "ias_path_coverage_pass":bool(path_coverage_certificate.get("PASS",False)),
            "path_records_count":int(len(records)),
            "path_family_expected":int(len(paths)),
            "path_family_returned":int(len(paths)),
            "path_invalid_lanes":0,
            "path_length_min":int(min(len(q) for q in paths)),
            "path_length_max":int(max(len(q) for q in paths)),
            "path_termination_counts":{str(k):sum(1 for r in records if str(r.get("termination"))==str(k))
                                       for k in sorted({str(r.get("termination")) for r in records})},
            "ias_open_ray_natural_termination_pass":bool(natural_open_termination_pass),
            "ias_open_ray_natural_termination_counts":{
                str(k):sum(1 for r in records if str(r.get("termination"))==str(k))
                for k in sorted(set(str(r.get("termination")) for r in records))
            },
            "bcp_negative_eigenvalues":angular.get("negative_eigenvalues",[]),
            "angular_sampling":angular.get("mode"),"angular_sampling_ratio":float(angular.get("ratio",1.0)),
            "update_mode":"bcp_gradient_regeneration_batched",
            "path_continuation_mode":str(continuation_mode),
            "path_continuation_source_radius":(float(resume_entry.get("target_radius")) if isinstance(resume_entry,dict) else None),
            "path_continuation_compatibility":dict(resume_info),
            "generation_span":float(span_est),
            "periodic_closed":bool(periodic_closed),
            "periodic_cut_edge_index":(int(seam_policy.get("cut_edge_index")) if seam_policy.get("cut_edge_index") is not None else None),
            "periodic_extra_cut_edge_indices":[int(x) for x in (seam_policy.get("extra_cut_edge_indices") or [])],
            "periodic_seam_policy":dict(seam_policy)})
        tail_terms={"TAIL_GRADIENT_STOP","TAIL_DIRECTION_HANDOFF"}
        tail_count=sum(str(r.get("termination","")) in tail_terms for r in records)
        unresolved_tail_count=sum(str(r.get("termination","")) in {"TAIL_LOCAL_CONVERGENCE_FAILURE","DOMAIN_ENDPOINT_INCOHERENT","TAIL_NO_VALID_ENDPOINT"} for r in records)
        # Tail context is a family/lane property; mixed families must retain their
        # capture context. Individual path termination remains authoritative.
        tail_handoff=bool(tail_count>0)
        if tail_handoff:
            def _safe_float_field(rec,key,default=np.nan):
                value=rec.get(key,default)
                try:
                    return float(value) if value is not None else float(default)
                except (TypeError,ValueError):
                    return float(default)
            tail_radii=[v for v in (_safe_float_field(r,"radius_end") for r in records) if np.isfinite(v)]
            tail_rho=[v for v in (_safe_float_field(r,"rho_end") for r in records) if np.isfinite(v)]
            tail_grad=[v for v in (
                _safe_float_field(r,"grad_min",_safe_float_field(r,"gradient_min"))
                for r in records
            ) if np.isfinite(v)]
            nm.update({
                "tail_handoff":True,
                "tail_handoff_status":"INNER_IAS_ONLY" if tail_count==len(records) else "MIXED_IAS_TAIL",
                "tail_handoff_tail_count":int(tail_count),
                "tail_handoff_total_paths":int(len(records)),
                "tail_handoff_unresolved_count":int(unresolved_tail_count),
                "tail_handoff_target_radius":(float(path_target_radius) if path_target_radius is not None else None),
                "tail_handoff_R_work":float(r_work_radius),
                "tail_handoff_radius_min":float(min(tail_radii)) if tail_radii else np.nan,
                "tail_handoff_radius_max":float(max(tail_radii)) if tail_radii else np.nan,
                "tail_handoff_rho_max":float(max(tail_rho)) if tail_rho else np.nan,
                "tail_handoff_grad_min":float(min(tail_grad)) if tail_grad else np.nan,
                "tail_handoff_capture_required":True,
            })
            rec_status="TAIL_HANDOFF_READY"
        else:
            rec_status="PASS"
        # Persist the fully constructed batched trial in the same cache contract
        # already used by the scalar fallback.  The cache is keyed by state, pair,
        # level, resolution, span and path step, so reusing it is exact for the
        # same scientific state/configuration.
        try:
            state_fp=str(getattr(args, "_qtaim_active_state_fp", "unknown-state"))
            cache_root=_qtaim_persistent_cache_root(args)
            trial_key=_qtaim_ias_trial_cache_key(
                args, state_fp, m, pair, level, ntheta, ncommon, span_est, path_step
            )
            if bool(getattr(args, "qtaim_ias_trial_cache_persist", True)
                       and (not bool(getattr(args,"strict",False))
                            or not bool(getattr(args,"qtaim_ias_require_complete_path_coverage",True))
                            or bool(_small_open_auto)
                            or bool(nm.get("ias_path_coverage_pass",False)))):
                _qtaim_ias_trial_cache_save(
                    args, cache_root, trial_key, nm
                )
                log(
                    f"IAS batched trial cache SAVE: level={level} mesh={mi} "
                    f"pair={pair} vertices={len(V)} triangles={len(T)}",
                    "CACHE",
                )
        except Exception as exc:
            # Cache failure must never silently contaminate or alter the scientific
            # result.  It only disables reuse for this trial.
            log(
                f"IAS batched trial cache SAVE failed: {type(exc).__name__}: {exc}",
                "WARN",
            )

        path_regen_total=time.perf_counter()-t_regen_mesh
        log(f"IAS MESH ASSEMBLY COMPLETE: level={level} mesh={mi} vertices={len(V)} triangles={len(T)} "
            f"assembly_elapsed={assembly_elapsed:.4f}s path_regen_total={path_regen_total:.4f}s "
            f"continuation_mode={continuation_mode}","PROGRESS")
        out.append(nm); regen_records.append({"mesh_index":mi,"pair":pair,"status":rec_status,"angular_points":int(ntheta),"growth_levels":int(ncommon),"new_vertices":int(len(V)),
            "tail_handoff":tail_handoff,"path_continuation_mode":str(continuation_mode),
            "assembly_elapsed_s":float(assembly_elapsed),"path_regen_total_s":float(path_regen_total),
            "path_continuation_source_radius":(float(resume_entry.get("target_radius")) if isinstance(resume_entry,dict) else None),
            "path_continuation_compatibility":dict(resume_info),"path_records":records})
    return out,regen_records


def _ias_regenerate_bcp_gradient_surface_batched(meshes, field_obj, args, level):
    """Parallel execution wrapper around the unchanged IAS-family serial authority."""
    meshes=list(meshes)
    if len(meshes)<=1 or not bool(getattr(args,"ias_gradient_path_parallel_enabled",True)):
        return _ias_regenerate_bcp_gradient_surface_batched_serial(meshes,field_obj,args,level)
    workers=min(len(meshes),_qtaim_auto_workers(args,len(meshes),"ias-path-regeneration"))
    metric_meshes=tuple(meshes)
    def one(item):
        mi,m=item
        local=_qtaim_clone_namespace(args)
        local._qtaim_ias_worker_mesh_index=int(mi)
        local._qtaim_ias_metric_meshes=metric_meshes
        local._qtaim_ias_ignore_global_resume_handoff=True
        wf=_qtaim_clone_field_for_worker(field_obj,args)
        return int(mi),_ias_regenerate_bcp_gradient_surface_batched_serial([m],wf,local,level)
    started=time.perf_counter()
    try:
        results,telemetry=_qtaim_parallel_deterministic_map(list(enumerate(meshes)),one,args,stage="ias-path-regeneration",max_workers=workers)
        ordered=[]
        records=[]
        for mi,payload in results:
            part,part_records=payload
            ordered.extend(part)
            records.extend(part_records)
        # Worker return order is already deterministic; normalize mesh indices explicitly.
        ordered_by_index=sorted(zip([r.get("mesh_index",i) for i,r in enumerate(ordered)],ordered),key=lambda z:int(z[0]))
        ordered=[m for _,m in ordered_by_index]
        records=sorted(records,key=lambda r:int(r.get("mesh_index",0)))
        try:
            args._qtaim_ias_parallel_runtime={"enabled":bool(telemetry.get("enabled",False)),"workers":int(telemetry.get("workers",1)),"families":len(meshes),"fallback":bool(telemetry.get("fallback",False)),"wall_seconds":float(time.perf_counter()-started),"deterministic_order":True,"native_threads":1}
        except Exception:
            pass
        log(f"IAS BCP family parallel regeneration: families={len(meshes)} workers={telemetry.get('workers',1)} enabled={telemetry.get('enabled',False)} fallback={telemetry.get('fallback',False)} wall={time.perf_counter()-started:.3f}s deterministic_order=True native_threads=1","QTAIM")
        if bool(globals().get("QTAIM_IAS_TAIL_LOGIC_TRACE",True)):
            log(
                "IAS TAIL LOGIC FAMILY-MAP: "
                f"ordered_mesh_indices={[int(r.get('mesh_index',i)) for i,r in enumerate(ordered)]} "
                f"record_groups={len(records)}",
                "QTAIM")
        return ordered,records
    except Exception as exc:
        log(f"IAS BCP family parallel regeneration failed; serial authority retained: {type(exc).__name__}: {exc}","WARN")
        return _ias_regenerate_bcp_gradient_surface_batched_serial(meshes,field_obj,args,level)


def _ias_regenerate_bcp_gradient_surface(meshes, field_obj, args, level):
    """Refine an IAS by regenerating its gradient-path scaffold, not by moving edge midpoints.

    QTAIM IASs are generated as a family of gradient paths launched from a small
    BCP-centred ring in the tangent plane of the BCP.  Refinement therefore increases
    the angular sampling and the common path sampling.  This preserves the dynamical
    origin of the surface and never treats an off-manifold normal root as a vertex of
    the triangulation.  The batched implementation is used by default; global IAS
    metrics and fluxes are evaluated after the regeneration of the whole family.
    """
    # Controller-level rule: global IAS metrics/flux are evaluated after family regeneration,
    # never once per parallel family worker. Family workers may use only local spacing data.
    if bool(getattr(args, "ias_gradient_path_batch_enabled", True)) and len(meshes) >= 1:
        return _ias_regenerate_bcp_gradient_surface_batched(meshes, field_obj, args, level)
    factor=max(1.25,float(getattr(args,'ias_gradient_regeneration_factor',2.0)))
    max_theta=max(16,int(getattr(args,'ias_gradient_regeneration_max_angular_points',DEFAULTS["ias_gradient_regeneration_max_angular_points"])))
    max_levels=max(8,min(int(getattr(args,'qtaim_ias_integration_max_growth_levels',48)),int(getattr(args,'ias_gradient_regeneration_max_growth_levels',48)),int(getattr(args,'ias_fast_proaim_max_path_levels',48))))
    envelope=float(getattr(args,'ias_envelope_rho_tol',1e-3))
    base_step=float(getattr(args,'grid_rk_step',0.20))
    maxsteps=max(50,int(getattr(args,'grid_max_steps',4000)))
    out=[]
    regen_records=[]
    t_geom=time.perf_counter()
    # Same IAS radial-domain nuclei used by the batched tracer.  This is required
    # by the scalar forensic record schema when computing radius_end.
    mol_coords = np.asarray(getattr(args, "_qtaim_mol_coords", np.zeros((0, 3))), float)
    if mol_coords.ndim != 2 or mol_coords.shape[1] != 3:
        mol_coords = np.zeros((0, 3), float)


    for mi,m in enumerate(meshes):
        pair=tuple(map(int,m.get('pair',(-1,-1))))
        rcp_conditioned=bool(m.get('proaim_rcp_conditioned',False))
        rcp_guidance=(dict(m.get('proaim_rcp_guidance'))
                      if isinstance(m.get('proaim_rcp_guidance'),dict) else None)
        if len(pair) != 2 or any(i < 0 or i >= len(mol_coords) for i in pair):
            pair_nuclei = np.empty((0, 3), float)
        else:
            pair_nuclei = np.asarray([mol_coords[int(pair[0])], mol_coords[int(pair[1])]], float)
        c=np.asarray(m.get('origin_bcp',np.mean(np.asarray(m['vertices'],float),axis=0)),float)
        ntheta0=max(8,int(m.get('angular_points',getattr(args,'ias_bcp_ring_points',32))))
        nlev0=max(4,int(m.get('growth_levels',getattr(args,'ias_min_growth_levels',12))))
        ntheta=min(max_theta,max(ntheta0+1,int(np.ceil(ntheta0*factor))))
        forced_target_raw=getattr(args,"_qtaim_ias_forced_angular_target",None)
        try:
            forced_target=int(forced_target_raw) if forced_target_raw is not None else ntheta0
        except (TypeError,ValueError):
            forced_target=ntheta0
        ntheta=min(max_theta,max(ntheta,ntheta0,forced_target))
        domain_contract=_qtaim_authoritative_domain_contract(args)
        _ias_override=getattr(args,"_qtaim_ias_continuation_target_radius_override",None)
        ias_target_input_radius=(float(_ias_override) if _ias_override is not None else float(domain_contract["R_IAS_target"]))
        r_work_radius=float(domain_contract["R_work"])
        path_target_radius=_qtaim_ias_path_target_policy(args,ias_target_input_radius,None)
        if path_target_radius is None:
            # Auto/Proaim-open IAS growth is governed by the previous IAS scaffold and
            # the natural path-frontier termination, not by R_work (outer integration radius).
            target_levels=nlev0+1
        else:
            target_levels=max(nlev0+1,int(np.ceil(path_target_radius/max(float(getattr(args,"ias_target_spacing",0.15)),1e-6)))+1)
        nlev=min(max_levels,max(nlev0+1,int(np.ceil(nlev0*factor)),target_levels))
        _r0_raw=m.get('growth_ring_radius',None)
        try:
            r0=float(_r0_raw) if _r0_raw is not None and np.isfinite(float(_r0_raw)) else float(getattr(args,'ias_bcp_ring_radius',0.05))
        except (TypeError,ValueError):
            r0=float(getattr(args,'ias_bcp_ring_radius',0.05))
        if not np.isfinite(r0) or r0<=0.0:
            r0=float(getattr(args,'ias_bcp_ring_radius',0.05))
        r0=min(max(1e-4,r0),0.25*float(getattr(args,'ias_target_spacing',0.15)))

        # Radial-growth contract: the path integrator must provide enough stored
        # samples to support the requested common growth levels.  Earlier versions
        # kept grid_rk_step fixed at 0.20 bohr, so a ~3.3-bohr path contained only
        # ~22 samples.  The nominal request 17->34 was therefore silently clipped
        # to 22, and the next level 22->48 was clipped to the same 22 samples.
        #
        # Estimate the physical path span from the previous outer ring and choose
        # an integration step that gives at least ~2 stored RK samples per target
        # growth interval.  The actual final surface is still resampled by common
        # physical arclength, so this only controls path resolution, not geometry.
        # Freeze the physical growth span once the discrete resolution stops changing.
        # Re-estimating the span from the previous polygon at the same (Ntheta,Ns) can
        # change the RK step slightly on every retry, producing a different envelope hit,
        # a different outer radius and an artificial objective regression at the resolution
        # ceiling.  A fixed generation span makes same-resolution regeneration deterministic.
        V_prev=np.asarray(m.get('vertices',[]),float)
        same_resolution = (ntheta == ntheta0 and nlev == nlev0)
        span_record=m.get('generation_span',None)
        if same_resolution and isinstance(span_record,(int,float)) and np.isfinite(float(span_record)) and float(span_record)>1e-8:
            span_est=float(span_record)
        else:
            span_est=0.0
            if V_prev.ndim==2 and len(V_prev)>=ntheta0:
                outer=V_prev[(nlev0-1)*ntheta0:nlev0*ntheta0]
                if len(outer):
                    span_est=float(np.median(np.linalg.norm(outer-c[None,:],axis=1)))
        # In finite-domain mode the requested path endpoint supplies the physical span.
        # In Auto/Proaim-open mode, R_work is an outer quadrature boundary and must not
        # be injected into IAS path generation. Preserve the previous IAS scaffold span
        # when available; otherwise use the natural local sampling budget.
        if path_target_radius is not None:
            span_est=max(float(span_est), float(path_target_radius))
        elif not np.isfinite(span_est) or span_est<=1e-8:
            span_est=max(base_step*max(nlev-1,1), float(getattr(args,'ias_bcp_ring_radius',0.05)))
        target_interval=span_est/max(nlev-1,1) if span_est>1e-8 else base_step
        path_step=min(base_step, max(1e-3, float(getattr(args,'ias_gradient_path_radial_oversample',0.50))*target_interval))
        # Never let the path step exceed the geometry-resolution target.
        path_step=min(path_step, max(1e-3, 0.50*float(getattr(args,'ias_target_spacing',0.15))))
        # Persistent IAS-trial cache contract for the scalar fallback path.
        state_fp=str(getattr(args, "_qtaim_active_state_fp", "unknown-state"))
        cache_root=_qtaim_persistent_cache_root(args)
        trial_key=_qtaim_ias_trial_cache_key(args, state_fp, m, pair, level, ntheta, nlev, span_est, path_step)
        cached_trial=_qtaim_ias_trial_cache_load(args, cache_root, trial_key)
        if cached_trial is not None:
            out.append(cached_trial)
            regen_records.append({"mesh_index":mi,"pair":pair,"status":"PERSISTENT_TRIAL_CACHE_HIT","new_vertices":int(len(cached_trial["vertices"])),"new_triangles":int(len(cached_trial["triangles"]))})
            log(f"IAS gradient-path trial cache HIT: level={level} mesh={mi} pair={pair} vertices={len(cached_trial['vertices'])}", "CACHE")
            continue
        log(f'IAS path radial sampling: level={level} pair={pair} target_levels={nlev} '
            f'span_est={span_est:.4e} target_interval={target_interval:.4e} '
            f'base_step={base_step:.4e} path_step={path_step:.4e}', 'QTAIM')

        u=np.asarray(m.get('growth_basis_u',[]),float)
        v=np.asarray(m.get('growth_basis_v',[]),float)
        w=np.asarray(m.get('growth_basis_w',[]),float)
        if u.shape!=(3,) or v.shape!=(3,) or w.shape!=(3,):
            V0=np.asarray(m.get('vertices',[]),float)
            if V0.ndim!=2 or len(V0)<ntheta0:
                out.append(m); continue
            _ring_offset=1 if int(m.get("bcp_center_vertex",-1))==0 else 0
            ring=V0[_ring_offset:_ring_offset+ntheta0]-c[None,:]
            if ring.shape!=(ntheta0,3):
                out.append(m)
                regen_records.append({"mesh_index":mi,"pair":pair,"status":"SKIP_BCP_BASIS_RING_CARDINALITY_MISMATCH","expected":int(ntheta0),"got":tuple(ring.shape)})
                continue
            ringc=ring-ring.mean(axis=0,keepdims=True)
            try:
                _,_,vh=np.linalg.svd(ringc,full_matrices=False)
                u=vh[0]; v=vh[1]; w=vh[2]
            except Exception:
                out.append(m); continue
        # Orthonormalize deterministically.
        w=w/max(float(np.linalg.norm(w)),1e-30)
        u=u-float(np.dot(u,w))*w; u=u/max(float(np.linalg.norm(u)),1e-30)
        v=np.cross(w,u); v=v/max(float(np.linalg.norm(v)),1e-30)

        paths=[]
        launch_angles=np.arange(ntheta,dtype=float)*(2.0*np.pi/max(ntheta,1))
        t0=time.perf_counter()
        progress_t0=t0
        progress_last=t0
        path_steps=[]; path_lengths=[]; path_end_rho=[]
        path_terms=[]
        # Fallback-path forensic records are initialized before any consumer reads them.
        # The batched DP5(4) engine has its own records; this scalar fallback must expose
        # the same diagnostic schema so the module-global symbol contract and downstream
        # IAS coverage audit never see an unbound ``records`` variable.
        records=[]
        for j in range(ntheta):
            path_t0=time.perf_counter()
            th=float(launch_angles[j])
            x=c+r0*(np.cos(th)*u+np.sin(th)*v)
            # Each path gets its own immutable radial-resolution budget.  Mutating
            # path_step after every accepted step and reusing it for the next angular
            # path would give only the first path the requested radial
            # oversampling while subsequent paths relaxed back toward 0.15 bohr and
            # collapsed to ~22 samples.  That silently defeated nested radial refinement.
            path_step_initial=float(path_step)
            path_step_max=float(path_step_initial)
            path=[x.copy()]
            rho_start=float('nan'); rho_last=float('nan'); grad_min=float('inf')
            termination='MAX_STEPS'
            tiny_progress_count=0
            prev_arc=0.0
            rejected_steps=0
            max_rk_error=0.0
            # Local orientation sanity check: in the outward IAS parameterization,
            # v=-grad(rho)/|grad(rho)| must have d rho / ds < 0.  This is a mathematical
            # invariant of the chosen parameterization and catches sign/evaluator bugs
            # before spending thousands of steps on a path that cannot move.
            try:
                rr_probe,gg_probe=field_obj.gradient_values(x[None,:])
                rho_probe=float(np.asarray(rr_probe).ravel()[0]); g_probe=np.asarray(gg_probe,float)[0]
                gn_probe=float(np.linalg.norm(g_probe))
                if np.isfinite(rho_probe) and gn_probe>1e-14:
                    probe_h=min(1e-3,max(1e-5,0.01*float(getattr(args,'grid_rk_step',0.20))))
                    x_probe=x-probe_h*g_probe/gn_probe
                    rr_probe2,_=field_obj.gradient_values(x_probe[None,:])
                    rho_probe2=float(np.asarray(rr_probe2).ravel()[0])
                    directional_dr=float(rho_probe2-rho_probe)
                    if directional_dr > max(1e-12,1e-9*max(abs(rho_probe),1.0)):
                        termination='FIELD_ORIENTATION_INCONSISTENT'
                        log(f'IAS path {j+1}/{ntheta}: outward -grad probe increased rho by {directional_dr:.3e}; aborting path', 'ERROR')
                        paths.append(np.asarray(path,float))
                        path_steps.append(0); path_lengths.append(0.0); path_end_rho.append(rho_probe); path_terms.append(termination)
                        continue
            except Exception as exc:
                log(f'IAS path {j+1}/{ntheta}: orientation probe unavailable: {type(exc).__name__}: {exc}', 'WARN')

            for step_index in range(maxsteps):
                try:
                    rr,gg=field_obj.gradient_values(x[None,:])
                    rho=float(np.asarray(rr).ravel()[0]); g=np.asarray(gg,float)[0]
                except Exception:
                    termination='FIELD_EVAL_FAIL'
                    break
                gn=float(np.linalg.norm(g))
                if not np.isfinite(rho) or not np.all(np.isfinite(g)) or gn<=1e-14:
                    termination='GRADIENT_FLOOR'
                    break
                if not np.isfinite(rho_start): rho_start=rho
                rho_last=rho; grad_min=min(grad_min,gn)
                if rho<=envelope:
                    termination='RHO_ENVELOPE'
                    break
                # IMPORTANT ORIENTATION FOR IAS CONSTRUCTION:
                # A QTAIM IAS is made of gradient paths that TERMINATE at the BCP.
                # We launch each path from a small ring displaced away from the BCP,
                # so the outward continuation is the reverse gradient direction, -grad(rho).
                # Along this stored outward parameterization rho therefore decreases.
                # This is fully consistent with the usual +grad basin-ascent convention:
                # reversing the stored IAS path returns to the BCP by steepest ascent.
                k1=-g/max(gn,1e-30)
                local_step=float(path_step_initial)
                accepted_step=False
                for _ls in range(12):
                    xt=x+local_step*k1
                    try:
                        rr2,gg2=field_obj.gradient_values(xt[None,:])
                        rho2=float(np.asarray(rr2).ravel()[0])
                        g2=np.asarray(gg2,float)[0]; gn2=float(np.linalg.norm(g2))
                    except Exception:
                        rho2=float('-inf'); gn2=0.0
                    # IAS path is stored OUTWARD from the BCP.  Therefore rho should
                    # decrease monotonically.  Backtracking is used to keep finite-step
                    # integration from reversing that orientation.
                    if gn2>1e-14 and np.isfinite(rho2):
                        # Same outward vector field on both RK stages.  The previous
                        # implementation used +g2 here while k1=-g/|g|, causing the
                        # two Runge-Kutta stages to cancel almost exactly.  That produced
                        # the observed ~4e-2 bohr arc-length after 4000 steps and rho_end==rho_start.
                        k2=-g2/gn2
                        xtrial=x+0.5*local_step*(k1+k2)
                        try:
                            rr3,_gg3=field_obj.gradient_values(xtrial[None,:])
                            rho3=float(np.asarray(rr3).ravel()[0])
                        except Exception:
                            rho3=float('-inf')
                        rho_tol=max(1e-12,1e-10*max(abs(rho),1.0))
                        if np.isfinite(rho3) and rho3 <= rho + rho_tol:
                            xnew=xtrial; accepted_step=True; break
                    rejected_steps += 1
                    local_step *= 0.5
                    if local_step < max(1e-6,0.01*float(getattr(args,'ias_target_spacing',0.15))):
                        termination='STEP_FLOOR'
                        break
                if not accepted_step:
                    termination='BACKTRACK_FAIL'
                    break
                x=xnew; path.append(x.copy())
                new_arc=float(np.sum(np.linalg.norm(np.diff(np.asarray(path,float),axis=0),axis=1)))
                if new_arc-prev_arc < max(1e-8,0.05*local_step):
                    tiny_progress_count += 1
                else:
                    tiny_progress_count = 0
                prev_arc = new_arc
                if tiny_progress_count >= 20:
                    termination='STAGNATION'
                    break
                # Adapt the next step only after a successful outward step.
                # Never grow above the radial-resolution budget for this path.
                # The target interval is a sampling requirement, not merely an initial guess.
                path_step_initial=min(path_step_max, max(local_step,1e-6)*1.15)
                if len(path)>maxsteps: break
            if len(path)<2:
                path.append(x.copy())
                if termination=='MAX_STEPS': termination='PATH_FAILED'
            path_arr=np.asarray(path,float)
            plen=float(np.sum(np.linalg.norm(np.diff(path_arr,axis=0),axis=1))) if len(path_arr)>1 else 0.0
            path_steps.append(max(0,len(path_arr)-1)); path_lengths.append(plen)
            path_end_rho.append(float(rho_last) if np.isfinite(rho_last) else float('nan'))
            path_terms.append(termination)
            # Build the same forensic record schema consumed by the strict IAS-domain
            # audit below.  The scalar fallback is not an adaptive DP5(4) integrator, so
            # max_rk_error is explicitly zero rather than being fabricated.
            max_rho_increase=0.0
            rho_monotone=True
            try:
                rv=np.asarray(field_obj.scalar_value(path_arr),float).reshape(-1)
                if len(rv)>1:
                    dr=np.diff(rv)
                    max_rho_increase=float(max(0.0,float(np.max(dr))))
                    rho_tol=max(1e-10,1e-8*max(float(np.max(np.abs(rv))),1.0))
                    rho_monotone=bool(np.all(dr <= rho_tol))
            except Exception:
                rho_monotone=False
                max_rho_increase=float('inf')
            radius_end=float('nan')
            try:
                if len(path_arr) and len(pair_nuclei)==2:
                    radius_end=float(np.min(np.linalg.norm(path_arr[-1][None,:]-pair_nuclei,axis=1)))
            except Exception:
                pass
            records.append({
                'path_index':int(j),
                'termination':str(termination),
                'steps':int(max(0,len(path_arr)-1)),
                'arc':float(plen),
                'rho_start':float(rho_start),
                'rho_end':float(rho_last) if np.isfinite(rho_last) else float('nan'),
                'grad_min':float(grad_min) if np.isfinite(grad_min) else float('nan'),
                'radius_end':radius_end,
                'max_rho_increase':max_rho_increase,
                'rho_monotone':rho_monotone,
                'max_rk_error':float(max_rk_error),
                'rejected_steps':int(rejected_steps),
                'integrator':'scalar_heun_fallback',
            })
            path_elapsed=time.perf_counter()-path_t0
            # Persist full per-path diagnostics to the logfile without flooding the TTY.
            # The terminal receives only the compact in-place progress dashboard below.
            log(f'IAS path {j+1}/{ntheta}: term={termination} steps={max(0,len(path_arr)-1)} '
                f'arc={plen:.4e} rho_start={rho_start:.4e} rho_end={rho_last:.4e} '
                f'grad_min={grad_min:.4e} wall={path_elapsed:.2f}s', 'DEBUG_PATH')
            _allowed_tail_terms=(
                {'RHO_ENVELOPE','INTEGRATION_RADIUS','TAIL_GRADIENT_STOP',
                 'TAIL_DIRECTION_HANDOFF','GRADIENT_FLOOR'}
                if bool(_qtaim_ias_small_system_open_ray_mode(args))
                else {'RHO_ENVELOPE','INTEGRATION_RADIUS','TAIL_GRADIENT_STOP'}
            )
            if termination not in _allowed_tail_terms:
                log(f'IAS path anomaly mesh={mi} level={level} path={j+1}/{ntheta} '
                    f'term={termination} steps={max(0,len(path_arr)-1)} arc={plen:.4e}', 'WARN')
            paths.append(path_arr)
            now=time.perf_counter()
            done=j+1; elapsed=now-progress_t0; rate=done/max(elapsed,1e-9)
            ok=sum(int(n)>0 for n in path_steps)
            mean_steps=float(np.mean(path_steps)) if path_steps else 0.0
            mean_arc=float(np.mean(path_lengths)) if path_lengths else 0.0
            refresh= max(0.25, float(getattr(args,'qtaim_ias_path_progress_refresh_seconds',
                                           getattr(args,'qtaim_stage_progress_refresh_seconds',0.5))))
            # Render at the requested cadence while forcing the first/completion frames.
            if j == 0 or done == ntheta or (now-progress_last) >= refresh:
                _qtaim_stage_progress(
                    args,
                    f'IAS PATHS m={mi} l={level}',
                    done,
                    ntheta,
                    progress_t0,
                    extra=(f'ok={ok}/{done} mean_steps={mean_steps:.1f} '
                           f'mean_arc={mean_arc:.3f}'),
                    force=(j == 0 or done == ntheta),
                )
                progress_last=now
        _qtaim_stage_progress_end()

        if not paths or min(len(q) for q in paths)<2:
            out.append(m); continue
        # SINGLE TERMINATION AUTHORITY: accept only the terminal event defined by the
        # centralized IAS path-target policy. Natural-open is RHO_ENVELOPE; explicit
        # finite IAS continuation is INTEGRATION_RADIUS. Any other termination is
        # diagnostic evidence and remains fail-closed.
        allowed_terms=(
            {"INTEGRATION_RADIUS","CCP_TERMINAL"} if path_target_radius is not None else {"RHO_ENVELOPE","CCP_TERMINAL"}
        )
        term_bad=[r for r in records if str(r.get("termination")) not in allowed_terms]
        rho_bad=[r for r in records if not bool(r.get("rho_monotone",True))]
        require_rho_monotone=bool(getattr(args,"ias_dp54_require_rho_monotonicity",True))
        if rho_bad and require_rho_monotone:
            log(f'IAS RHO-MONOTONICITY FAIL: level={level} pair={pair} violating_paths={len(rho_bad)}/{len(records)} '
                f'max_rho_increase={max((float(r.get("max_rho_increase",0.0)) for r in rho_bad),default=0.0):.3e}; surface construction rejected', 'WARN')
            regen_records.append({'mesh_index':mi,'pair':pair,'status':'RHO_MONOTONICITY_FAIL','path_records':records})
            out.append(m); continue
        if term_bad:
            log(f'IAS DOMAIN TERMINATION CONTRACT FAIL: level={level} pair={pair} R_work={r_work_radius:.6f} path_target={path_target_radius if path_target_radius is not None else "NONE"} '
                f'unresolved_paths={len(term_bad)}/{len(records)}; surface construction rejected', 'WARN')
            regen_records.append({'mesh_index':mi,'pair':pair,'status':'DOMAIN_TERMINATION_CONTRACT_FAIL',
                                  'path_target_radius':(float(path_target_radius) if path_target_radius is not None else None),'R_work':float(r_work_radius),'path_records':records})
            out.append(m); continue
        # use normalized arclength as the surface parameter. A common
        # physical-arclength cutoff incorrectly made the shortest IAS path determine
        # the entire outer boundary. Each path has its own certified endpoint; the
        # mesh connects equal fractional progress along neighboring gradient paths.
        paths=_qtaim_dp54_spline_densify_paths(paths,nlev,args)
        lengths=[]; cum_arcs=[]
        for path in paths:
            d=np.linalg.norm(np.diff(path,axis=0),axis=1)
            cum=np.concatenate(([0.0],np.cumsum(np.asarray(d,float))))
            cum_arcs.append(cum); lengths.append(float(cum[-1]))
        stored_min=min(len(q) for q in paths)
        if stored_min < nlev:
            log(f'IAS radial sampling UNDERRESOLVED: level={level} target_levels={nlev} stored_min={stored_min} '
                f'path_step={path_step:.4e}', 'WARN')
        ncommon=max(2,min(nlev,stored_min))
        if not lengths or not np.all(np.isfinite(lengths)) or min(lengths)<=1e-12:
            out.append(m); continue
        tgrid=np.linspace(0.0,1.0,ncommon)
        rings=[]
        for t_target in tgrid:
            row=[]
            for path,cum,L in zip(paths,cum_arcs,lengths):
                s_target=float(t_target)*L
                j=int(np.searchsorted(cum,s_target,side='right')-1)
                j=max(0,min(j,len(path)-2))
                ds=float(cum[j+1]-cum[j])
                a=0.0 if ds<=1e-15 else float((s_target-cum[j])/ds)
                row.append((1.0-a)*path[j]+a*path[j+1])
            rings.append(np.asarray(row,float))
        rings_arr=np.asarray(rings,float).reshape((ncommon,ntheta,3))
        V=np.vstack([c[None,:],rings_arr.reshape((-1,3))])
        # Scalar fallback shares the exact same arbitrary-edge seam authority as
        # batched production. This prevents fallback execution from recreating a
        # long closing triangle across an already identified interior seam.
        seam_policy=_qtaim_ias_periodic_seam_policy(
            V[1+(ncommon-1)*ntheta:1+ncommon*ntheta],
            float(getattr(args,"ias_target_spacing",0.15)),
            float(getattr(args,"ias_max_edge_factor",1.10)),
            launch_angles=launch_angles,
            rcp_guidance=rcp_guidance,
            rcp_conditioned=rcp_conditioned,
        )
        if bool(seam_policy.get("rcp_guided",False)) and seam_policy.get("cut_edge_index") is not None:
            seam_policy=_qtaim_ias_geometry_validated_seam_cut(
                V,ntheta,ncommon,seam_policy,launch_angles=launch_angles,
                rcp_guidance=rcp_guidance,
                zero_tol=float(getattr(args,"qtaim_mesh_zero_area_tol",1e-14)),
                search_radius=3,
            )
            if seam_policy.get("geometry_validation_status")=="NO_GEOMETRICALLY_VALID_CANDIDATE":
                raise RuntimeError(
                    f"IAS_RCP_SEAM_GEOMETRY_UNRESOLVED pair={pair} "
                    f"candidates={seam_policy.get('geometry_validation_candidates',[])}"
                )
            if seam_policy.get("geometry_validation_adjusted_cut"):
                log(
                    f"IAS RCP seam geometry selector adjusted cut: pair={pair} "
                    f"from={int(seam_policy.get('geometry_validation_base_cut'))} "
                    f"to={int(seam_policy.get('cut_edge_index'))} "
                    f"selected={seam_policy.get('geometry_validation_selected',{})}",
                    "QTAIM",
                )
        if rcp_conditioned:
            seam_policy=_qtaim_ias_multi_rcp_seam_override(
                field_obj,paths,rcp_guidance,seam_policy,V,ntheta,ncommon,args,pair)
        periodic_closed=bool(seam_policy.get("periodic_closed",True))
        cut_edge_index=_qtaim_seam_policy_cut_spec(seam_policy)

        # RCP-conditioned dominant seam must never be allowed to fall through to a
        # periodic triangulation.  The observed failure mode is exactly a topological
        # discontinuity being connected as an ordinary side quad.
        if bool(rcp_conditioned):
            _dom=float(seam_policy.get("dominance_ratio",0.0) or 0.0)
            _medr=float(seam_policy.get("median_ratio",0.0) or 0.0)
            _seam_gap=float(seam_policy.get("seam_gap",0.0) or 0.0)
            _seam_active=(
                _dom>=6.0 and _medr>=20.0 and
                np.isfinite(_seam_gap) and _seam_gap>0.0
            )
            if _seam_active and (bool(periodic_closed) or cut_edge_index is None):
                raise RuntimeError(
                    f"IAS_RCP_SEAM_GEOMETRY_UNCLASSIFIED pair={pair} "
                    f"dominance_ratio={_dom:.6e} median_ratio={_medr:.6e} "
                    f"seam_gap={_seam_gap:.6e} seam_policy={seam_policy}"
                )
            if _seam_active:
                log(
                    f"IAS RCP-guided seam activated: pair={pair} "
                    f"cut_edge_index={cut_edge_index} "
                    f"gap={_seam_gap:.6e} median_ratio={_medr:.6e} dominance_ratio={_dom:.6e}",
                    "QTAIM",
                )
        T=[]
        for j in _ias_ring_edge_indices(ntheta,periodic_closed,cut_edge_index):
            b=1+j; d=1+(j+1)%ntheta
            T.append((0,d,b))
        for lev in range(ncommon-1):
            base0=1+lev*ntheta; base1=1+(lev+1)*ntheta
            for j in _ias_ring_edge_indices(ntheta,periodic_closed,cut_edge_index):
                a=base0+j; b=base0+(j+1)%ntheta
                cc=base1+(j+1)%ntheta; d=base1+j
                T.extend(((a,b,cc),(a,cc,d)))
        T=np.asarray(T,np.int32)
        regen_vertex_cap=int(getattr(args,'ias_gradient_regeneration_max_vertices',16384))
        if len(V)>regen_vertex_cap:
            log(f'IAS gradient-path regeneration reached dedicated vertex cap: level={level} predicted_vertices={len(V)} cap={regen_vertex_cap}', 'WARN')
            out.append(m)
            regen_records.append({'mesh_index':mi,'pair':pair,'status':'VERTEX_CAP','new_vertices':int(len(V)),'vertex_cap':int(regen_vertex_cap)})
            continue
        # Actual surface normals from the new conforming mesh.
        N=_mesh_vertex_normals({'vertices':V,'triangles':T})
        eps=max(1e-4,min(2e-2,0.25*r0))
        LO=V-eps*N; HI=V+eps*N
        nm=dict(m)
        nm.update({
            'vertices':V.tolist(),'triangles':T.tolist(),'side_lo':LO.tolist(),'side_hi':HI.tolist(),
            'growth_levels':int(ncommon),'angular_points':int(ntheta),'bcp_center_vertex':0,'bcp_fan_triangles':int(len(_ias_ring_edge_indices(ntheta,periodic_closed,cut_edge_index))),'growth_ring_radius':float(r0),
            'growth_step':float(path_step_max),'growth_basis_u':u.tolist(),'growth_basis_v':v.tolist(),'growth_basis_w':w.tolist(),
            'update_mode':'bcp_gradient_regeneration',
            'generation_span':float(span_est),
            'periodic_closed':bool(periodic_closed),
            'periodic_cut_edge_index':(int(seam_policy.get('cut_edge_index')) if seam_policy.get('cut_edge_index') is not None else None),
            'periodic_extra_cut_edge_indices':[int(x) for x in (seam_policy.get('extra_cut_edge_indices') or [])],
            'periodic_seam_policy':dict(seam_policy),
        })
        # Record path monotonicity so a production IAS regeneration can never silently
        # accept a family that contains steepest-descent segments.
        monotone_ok=True; min_rho_increment=np.inf
        for path in paths:
            if len(path)<2: continue
            try:
                rv=np.asarray(field_obj.scalar_value(path),float).reshape(-1)
                dr=np.diff(rv)
                if len(dr):
                    min_rho_increment=min(min_rho_increment,float(np.min(dr)))
                    rho_tol=max(1e-10,1e-8*max(float(np.max(np.abs(rv))),1.0))
                    if np.any(dr > rho_tol):
                        monotone_ok=False
            except Exception:
                monotone_ok=False
        stored_min=min(len(q) for q in paths) if paths else 0
        if monotone_ok or bool(getattr(args,"qtaim_cache_failed_stages",False)):
            _qtaim_ias_trial_cache_save(args,cache_root,trial_key,nm)
            log(f"IAS gradient-path trial cache WRITE: level={level} mesh={mi} pair={pair} vertices={len(V)}", "CACHE")
        else:
            log(f"IAS gradient-path trial cache NOT WRITTEN: non-monotone path family level={level} mesh={mi}", "CACHE")
        log(f'IAS gradient-path regeneration summary: mesh={mi} level={level} pair={pair} '
            f'paths={len(paths)} ok={sum(int(n)>0 for n in path_steps)}/{len(path_steps)} '
            f'mean_steps={np.mean(path_steps) if path_steps else 0.0:.1f} max_steps={max(path_steps) if path_steps else 0} '
            f'stored_points_min={stored_min} target_levels={nlev} '
            f'mean_arc={np.mean(path_lengths) if path_lengths else 0.0:.4e} '
            f'rho_end_min={np.nanmin(path_end_rho) if np.any(np.isfinite(path_end_rho)) else float("nan"):.4e} '
            f'rho_end_max={np.nanmax(path_end_rho) if np.any(np.isfinite(path_end_rho)) else float("nan"):.4e} '
            f'termination_counts={dict((k,path_terms.count(k)) for k in sorted(set(path_terms)))}', 'QTAIM')
        log(f"IAS MESH ASSEMBLY COMPLETE: level={level} mesh={mi} vertices={len(V)} triangles={len(T)} total_elapsed={time.perf_counter()-t_geom:.2f}s","PROGRESS")
        out.append(nm)
        regen_records.append({'mesh_index':mi,'pair':pair,'old_angular_points':ntheta0,'new_angular_points':ntheta,
                              'path_monotone_rho':bool(monotone_ok),'min_rho_increment':float(min_rho_increment) if np.isfinite(min_rho_increment) else None,
                              'old_growth_levels':nlev0,'new_growth_levels':ncommon,'old_vertices':int(len(np.asarray(m['vertices']))),
                              'new_vertices':int(len(V)),'old_triangles':int(len(np.asarray(m['triangles']))),'new_triangles':int(len(T)),
                              'estimated_span':float(span_est),'target_growth_levels':int(nlev),'stored_path_points_min':int(min(len(q) for q in paths)),
                              'path_step_target':float(path_step_max),'elapsed_s':float(time.perf_counter()-t0)})
        log(f'IAS gradient-path regeneration: level={level} mesh={mi} pair={pair} '
            f'angular {ntheta0}->{ntheta} growth {nlev0}->{ncommon} '
            f'vertices {len(np.asarray(m["vertices"]))}->{len(V)} triangles {len(np.asarray(m["triangles"]))}->{len(T)} '
            f'elapsed={time.perf_counter()-t0:.2f}s','QTAIM')
    return out,regen_records
