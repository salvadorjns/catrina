# CATRINA engine, part p27_qtaim_multiprocessing_linux_5: QTAIM multiprocessing (Linux/fork; read-only field inherited copy-on-write) | 5
# Executed by catrina/engine/core.py into the namespace of catrina.engine.core (original lines 30238-32883 of the single-file engine); not a module of its own. Edit it as part of core.
from __future__ import annotations

def _qtaim_extend_basin_outer_shell_impl(
    field, mol, args, meshes, basin, old_radius, new_radius, *,
    production_resolution, state_dir=None, ias_continuation_level=None
):
    """Incrementally append only [old_radius,new_radius] to an existing certified basin.

    The existing inner volume is not regenerated.  Ray/IAS geometry is reused from
    the radius-independent cache, and each new atom/shell is persisted separately.
    """
    old_radius=float(old_radius); new_radius=float(new_radius)
    # One-shot continuation is scoped to THIS shell invocation.  It must never persist on
    # the long-lived argparse namespace, because later shells may legitimately expose a new
    # frontier at a larger radius.
    shell_frontier_ias_continuation_attempted=False
    if new_radius <= old_radius:
        return basin, {"status":"NO_EXTENSION","shell_electrons_by_atom":{}}
    production_resolution=_qtaim_validate_production_ray_resolution(production_resolution,args)
    npol=int(production_resolution["npolar"]); naz=int(production_resolution["nazimuth"])
    nin=int(production_resolution["inner_radial_order"]); nout=int(production_resolution["outer_radial_order"])
    angular_rule=str(production_resolution["angular_rule"]).lower().strip()

    # SCIENTIFIC GATE: certify the existing finite BCP-seeded IAS boundary/intersection.
    # The shell cap is an integration-domain coordinate, not an IAS extent target.  In the
    # explicit compact strict-diatomic Auto/Proaim regime, zero-crossing rays are valid open
    # rays and the finite IAS is only needed for actual IAS crossings.  This is the same domain
    # separation already used by the ray-stage classifier.
    _extended_meshes,ias_frontier_meta=_qtaim_certify_ias_intersection_geometry(
        meshes,field,mol,args,new_radius,state_dir=state_dir,reason="outer_shell"
    )
    _shell_domain_authority=_qtaim_resolve_ray_domain_authority(
        ias_frontier_meta,
        force_finite=bool(getattr(args,"_qtaim_force_finite_ias_domain",False))
    )
    finite_cap_covered = bool(_shell_domain_authority.get("ray_cap_covered",False))
    open_ray_shell_allowed = bool(_shell_domain_authority.get("natural_open_domain",False))
    # an IAS that was continued to a finite target (here the inner shell
    # radius R_work, e.g. after a frontier repair on a ring) is no longer a natural-
    # envelope family, so the old policy demanded a full regeneration of every surface
    # to each new shell radius (cyclopropane: 576-path C--C families that stall at the
    # RCP, then FATAL).  The same explicitly integrated misassignment bound used for
    # natural-envelope IASs applies unchanged: zero-hit shell points beyond the IAS rim
    # are integrated, and if their mass exceeds the bound the IAS is continued and the
    # shell recomputed (fail-closed).
    try:
        _ias_ext_now=float(ias_frontier_meta.get("ias_extent",float("nan")))
    except Exception:
        _ias_ext_now=float("nan")
    if (not finite_cap_covered and not open_ray_shell_allowed
            and bool(getattr(args,"qtaim_shell_envelope_bound_for_finite_ias",True))
            and np.isfinite(_ias_ext_now)
            and (_ias_ext_now>=float(old_radius)-1.0e-6
                 # a shell lying entirely beyond the represented IAS is the
                 # same situation with every shell point beyond the rim, so the whole
                 # shell mass of zero-hit rays enters the bound (fail-closed: if it is
                 # not negligible the IAS is still continued and the shell recomputed).
                 # C4H4: [10.5,11.5] carries ~4e-10 e but triggered a full continuation
                 # of all 10 IAS families (+0.7 GB) only to certify the tail.
                 or bool(getattr(args,"qtaim_shell_envelope_bound_beyond_ias_extent",True)))):
        open_ray_shell_allowed=True
        log(
            "QTAIM IAS SHELL DOMAIN POLICY: finite IAS represented to the inner shell radius "
            f"(extent={_ias_ext_now:.6f} vs R_old={old_radius:.6f}); zero-hit shell rays use the "
            "integrated envelope misassignment bound instead of a global IAS regeneration",
            "QTAIM",
        )
    # SCIENTIFIC DOMAIN AUTHORITY: radial shell extent and finite IAS extent
    # are separate numerical domains.  In the explicitly authorized compact strict-diatomic
    # Auto/Proaim regime, finite IAS crossings remain authoritative while clean zero-crossing
    # rays may continue as open rays through the shell.  R_shell > R_IAS alone is NOT evidence
    # that the physical basin boundary is missing.  Outside this narrow policy, retain the
    # conservative fail-closed rule and explicitly continue the IAS before shell quadrature.
    continuation_meta = {}
    if finite_cap_covered:
        shell_domain_mode = "FINITE_IAS_COVERED"
        log(
            "QTAIM IAS SHELL DOMAIN POLICY: "
            f"old_R={old_radius:.6f} new_R={new_radius:.6f} "
            f"ias_extent={float(ias_frontier_meta.get('ias_extent',float('nan'))):.6f} "
            "cap_covered=True decision=FINITE_IAS_COVERED",
            "QTAIM",
        )
    elif open_ray_shell_allowed:
        shell_domain_mode = "COMPACT_OPEN_RAYS"
        log(
            "QTAIM IAS SHELL DOMAIN POLICY: "
            f"old_R={old_radius:.6f} new_R={new_radius:.6f} "
            f"ias_extent={float(ias_frontier_meta.get('ias_extent',float('nan'))):.6f} "
            "cap_covered=False compact_open=True decision=OPEN_RAYS_NO_GLOBAL_IAS_EXTENSION",
            "QTAIM",
        )
    else:
        shell_domain_mode = "REQUIRED_IAS_CONTINUATION"
        if ias_continuation_level is None:
            raise RuntimeError(
                "IAS shell continuation requires an explicit ias_continuation_level; "
                "no implicit convergence/grid-level fallback is permitted"
            )
        continuation_level = int(ias_continuation_level)
        log(
            "QTAIM IAS SHELL DOMAIN POLICY: "
            f"old_R={old_radius:.6f} new_R={new_radius:.6f} "
            f"ias_extent={float(ias_frontier_meta.get('ias_extent',float('nan'))):.6f} "
            "cap_covered=False compact_open=False decision=REQUIRED_IAS_CONTINUATION",
            "QTAIM",
        )
        _extended_meshes, continuation_meta = _qtaim_extend_ias_representation_to_radius(
            meshes, field, mol, args, float(new_radius), continuation_level,
            state_dir=state_dir, reason="outer_shell_required_boundary"
        )
        try:
            meshes[:] = list(_extended_meshes)
        except Exception as exc:
            raise RuntimeError(
                f"IAS shell continuation failed to publish extended mesh family: "
                f"{type(exc).__name__}: {exc}"
            ) from exc
        _extended_meshes, ias_frontier_meta = _qtaim_certify_ias_intersection_geometry(
            meshes, field, mol, args, float(new_radius),
            state_dir=state_dir, reason="outer_shell_post_continuation"
        )
        if not bool(ias_frontier_meta.get("ray_cap_covered_by_finite_ias", False)):
            raise RuntimeError(
                "QTAIM IAS shell coverage invariant failed after continuation: "
                f"old_R={old_radius:.6f} new_R={new_radius:.6f} "
                f"ias_extent={float(ias_frontier_meta.get('ias_extent',float('nan'))):.6f}"
            )
        finite_cap_covered = True
        shell_domain_mode = "IAS_CONTINUATION_COMPLETE"
        args._qtaim_current_ias_frontier_extension = dict(continuation_meta)
        log(
            "QTAIM IAS SHELL COVERAGE PASS: "
            f"old_R={old_radius:.6f} new_R={new_radius:.6f} "
            f"IAS_extent={float(ias_frontier_meta.get('ias_extent',float('nan'))):.6f} "
            f"continuation_wall={float(continuation_meta.get('elapsed_s',0.0)):.3f}s",
            "QTAIM",
        )

    # Intersection geometry is always a hard prerequisite. Finite IAS radial coverage is
    # additionally required only outside the explicitly authorized compact-open regime;
    # compact zero-crossing rays use the ray classifier's fail-closed open-domain contract.
    if not bool(ias_frontier_meta.get(
        "intersection_geometry_certified",
        ias_frontier_meta.get("coverage_satisfied",False)
    )):
        raise RuntimeError(
            f"IAS shell attempted classification without certified intersection geometry: "
            f"ias_extent={ias_frontier_meta.get('actual_radius')} shell_cap={new_radius:.6f}"
        )
    args._qtaim_current_ias_frontier_extension = {
        **dict(getattr(args,"_qtaim_current_ias_frontier_extension",{}) or {}),
        "shell_domain_mode":str(shell_domain_mode),
        "old_radius":float(old_radius),
        "new_radius":float(new_radius),
        "finite_ias_cap_covered":bool(finite_cap_covered),
        "compact_open_ray_allowed":bool(open_ray_shell_allowed),
        "global_IAS_continuation_performed":bool(shell_domain_mode == "IAS_CONTINUATION_COMPLETE"),
        "global_IAS_continuation_forbidden_on_compact_open":bool(open_ray_shell_allowed and not finite_cap_covered),
        "continuation_reason":("NONE_COMPACT_OPEN" if shell_domain_mode == "COMPACT_OPEN_RAYS" else
                              "FINITE_IAS_ALREADY_COVERED" if shell_domain_mode == "FINITE_IAS_COVERED" else
                              "NONCOMPACT_OR_OPEN_POLICY_DISABLED"),
    }

    dirs,ang_w=_qtaim_ray_angular_quadrature(npol,naz,rule=angular_rule)
    weights=np.asarray(ang_w,float)
    if len(dirs)!=int(production_resolution["angular_points_actual"]):
        raise RuntimeError(f"Production ray resolution angular cardinality drift: expected={production_resolution['angular_points_actual']} actual={len(dirs)}")
    if not bool(ias_frontier_meta.get(
        "intersection_geometry_certified",
        ias_frontier_meta.get("coverage_satisfied",False)
    )):
        raise RuntimeError(
            f"IAS shell attempted classification without certified intersection geometry: "
            f"ias_extent={ias_frontier_meta.get('actual_radius')} shell_cap={new_radius:.6f}"
        )
    args._qtaim_current_ias_frontier_extension=dict(ias_frontier_meta)
    beta_radii,_=_qtaim_beta_sphere_radii(field,mol,args)
    state_fp=str(getattr(args,"_qtaim_active_state_fp","unknown-state"))
    log(
        "QTAIM PRODUCTION RESOLUTION HANDOFF: "
        f"angular=({npol},{naz}) actual={len(dirs)} radial=({nin},{nout}) "
        f"basis={production_resolution['acceptance_basis']} hash={production_resolution['contract_hash']} "
        "domain_shell_uses_exact_selected_resolution=True",
        "QTAIM",
    )

    # The IAS is the physical basin boundary.  Its finite representation is used for
    # ray/boundary intersections, while [old_radius,new_radius] is an independent
    # radial integration shell.  Rays beyond the finite IAS remain open unless a
    # sampled angular frontier exposes a transition requiring local endpoint/capture evidence.
    try:
        current_frontier=[]
        for mi,mx in enumerate(meshes or []):
            Vx=np.asarray(mx.get("vertices",[]),float)
            pair=tuple(map(int,mx.get("pair",(-1,-1))))
            if Vx.size and len(pair)==2:
                pair_xyz=np.asarray([mol.atom_coord(pair[0]),mol.atom_coord(pair[1])],float)
                rr=np.min(np.linalg.norm(Vx[:,None,:]-pair_xyz[None,:,:],axis=2),axis=1)
                current_frontier.append({
                    "mesh_index":int(mi),
                    "pair":list(pair),
                    "frontier_radius_min":float(np.min(rr)),
                    "frontier_radius_max":float(np.max(rr)),
                })
        if not current_frontier:
            return None,{
                "status":"FAILED_IAS_EXTENSION",
                "old_radius":old_radius,"new_radius":new_radius,
                "reason":"certified IAS mesh unavailable for shell reuse",
            }
        log(
            f"QTAIM IAS SHELL COVERAGE: old_R={old_radius:.6f} new_R={new_radius:.6f} "
            f"IAS_frontier={current_frontier}; finite_IAS_representation_reused=True; "
            "intersection_geometry_certified=True; no_global_IAS_extension_from_radius",
            "QTAIM"
        )
    except Exception as exc:
        return None,{
            "status":"FAILED_IAS_EXTENSION",
            "old_radius":old_radius,"new_radius":new_radius,
            "reason":"failed to validate reusable IAS geometry",
            "exception":f"{type(exc).__name__}: {exc}",
        }
    mesh_fp=_qtaim_mesh_collection_fingerprint(meshes)
    args._qtaim_current_ias_mesh_fp=str(mesh_fp)
    cache_root=_qtaim_persistent_cache_root(args,state_dir)
    allX=[]; allW=[]; allL=[]; allRho=[]
    shell_e_by_atom={}; shell_stats={}
    shell_interval_counts={}; shell_points_by_atom={}
    shell_endpoint_certification_by_atom={}
    shell_envelope_mass_by_atom={}
    shell_beyond_envelope_any=bool(open_ray_shell_allowed and not finite_cap_covered)
    # compact-open shells retain bounded endpoint/frontier checks as a
    # domain witness.  A positive witness (zero IAS crossings + certified endpoint in
    # another atom) is direct evidence that the finite IAS is missing a boundary segment
    # in that angular sector, so one targeted BCP-seeded IAS continuation to this shell
    # radius is permitted.  Clean frontier rays remain on the fast open-ray path.
    args._qtaim_endpoint_certification_map={}
    # Explicit-only endpoint policy: normal Auto/Proaim production never
    # launches endpoint ODE certification merely because the IAS is finite.
    shell_frontier_endpoint_opt_in=bool(
        getattr(args,"qtaim_ray_exhaustive_open_endpoint_certification",False)
        and (
            bool(getattr(args,"qtaim_ray_frontier_endpoint_audit",False))
            or bool(getattr(args,"qtaim_ray_endpoint_audit_authoritative",False))
            or bool(getattr(args,"qtaim_ray_frontier_endpoint_authority_in_convergence",False))
            or str(getattr(args,"qtaim_execution_profile","production")).lower().strip()=="forensic"
        )
    )
    shell_domain_certificate={
        "schema":"qtaim-shell-domain-authority-v3",
        "mode":str(shell_domain_mode),
        "old_radius":float(old_radius),
        "new_radius":float(new_radius),
        "finite_ias_cap_covered":bool(finite_cap_covered),
        "compact_open_ray_allowed":bool(open_ray_shell_allowed),
        "global_IAS_continuation_performed":bool(shell_domain_mode == "IAS_CONTINUATION_COMPLETE"),
        "intersection_geometry_certified":bool(ias_frontier_meta.get("intersection_geometry_certified",False)),
        "open_ray_endpoint_certification_required":bool(
            open_ray_shell_allowed and not finite_cap_covered and shell_frontier_endpoint_opt_in
        ),
        "open_ray_endpoint_certification_by_atom":shell_endpoint_certification_by_atom,
        "ias_continuation_authoritative":bool(shell_domain_mode == "IAS_CONTINUATION_COMPLETE"),
    }
    log("QTAIM SHELL AUTHORITY CERTIFICATE: "+json.dumps(shell_domain_certificate,sort_keys=True),"QTAIM")
    for A in range(mol.natm):
        shell_key=_qtaim_ray_shell_cache_key(args,state_fp,mesh_fp,A,production_resolution,old_radius,new_radius)
        cached=_qtaim_cached_ray_shell_load(args,cache_root,shell_key)
        if cached is not None:
            payload,sm=cached
            allX.append(np.asarray(payload["coords"],float))
            allW.append(np.asarray(payload["weights"],float))
            allL.append(np.asarray(payload["assigned"],np.int32))
            allRho.append(np.asarray(payload["rho"],float))
            shell_e_by_atom[str(A)]=float(np.dot(payload["weights"],payload["rho"]))
            shell_envelope_mass_by_atom[str(A)]=float(sm.get("natural_envelope_unrepresented_mass",0.0) or 0.0)
            shell_stats[str(A)]=dict(sm)
            log(f"QTAIM ray shell cache HIT: atom={A+1} shell={old_radius:g}->{new_radius:g} points={len(payload['rho'])}","CACHE")
            continue

        beta=float(beta_radii[A])
        tri0,tri1,tri2,tri_pairs=_qtaim_ias_triangle_pair_inventory(meshes,A)
        backend={"v0":np.asarray(tri0,float),"v1":np.asarray(tri1,float),"v2":np.asarray(tri2,float),"pair":tri_pairs,"bvh":None}
        backend["boundary_edges"],backend["boundary_edge_meta"]=_qtaim_ias_boundary_edge_inventory(meshes,A)
        _qtaim_backend_seam_points(meshes,A,backend,args)
        if bool(getattr(args,"qtaim_ray_use_bvh",True)):
            backend["bvh"]=_qtaim_build_ray_bvh(tri0,tri1,tri2,getattr(args,"qtaim_ray_bvh_leaf_size",24))
        O=np.asarray(mol.atom_coord(A),float)
        tol=_qtaim_ray_scale_tol(getattr(args,"qtaim_ray_intersection_tol",1e-8),
                                  getattr(args,"qtaim_ray_intersection_rel_tol",2e-10),
                                  max(beta,new_radius))
        gkey=_qtaim_ray_geometry_cache_key(args,state_fp,mesh_fp,A,np.asarray(dirs,float),beta,new_radius,
                                           {"npolar":npol,"nazimuth":naz,"angular_rule":angular_rule},weights)
        args._qtaim_current_ray_geometry_atom=int(A)
        args._qtaim_current_ray_geometry_state_fp=str(state_fp)
        args._qtaim_current_ray_geometry_mesh_fp=str(mesh_fp)
        args._qtaim_current_ray_geometry_beta=float(beta)
        args._qtaim_current_ray_geometry_outer_radius=float(new_radius)
        args._qtaim_current_ray_geometry_npolar=int(npol)
        args._qtaim_current_ray_geometry_nazimuth=int(naz)
        args._qtaim_current_ray_geometry_dirs_hash=_qtaim_cache_array_hash(np.asarray(dirs,float))
        args._qtaim_current_ray_angular_manifest=_qtaim_ray_angular_manifest(
            np.asarray(dirs,float),np.asarray(weights,float),
            rule=str(angular_rule),npolar=int(npol),nazimuth=int(naz)
        )
        geom_raw=_qtaim_cached_ray_geometry_load(args,cache_root,gkey)
        if geom_raw is None or len(geom_raw)!=len(dirs):
            geom_raw=[]
            for uu in dirs:
                if bool(getattr(args,"qtaim_ray_use_bvh",True)):
                    tt,hh=_qtaim_ray_hits_backend(O,np.asarray(uu,float),backend,args)
                else:
                    tt,hh=_qtaim_ray_triangle_hits(
                        O,np.asarray(uu,float),backend["v0"],backend["v1"],backend["v2"],
                        parallel_tol=float(getattr(args,"qtaim_ray_parallel_tol",1e-10)),
                        dist_tol=tol)
                tt=np.asarray(tt,float); hh=np.asarray(hh,np.int32)
                geom_raw.append((tt.copy(),hh.copy()))
            _qtaim_cached_ray_geometry_save(args,cache_root,gkey,geom_raw)
            log(f"QTAIM ray-geometry cache WRITE: atom={A+1} rays={len(dirs)} raw_inventory=True","CACHE")
        geom_raw,_crack_meta=_qtaim_ray_seam_crack_repair(O,dirs,geom_raw,backend,args,npol,naz,dist_tol=tol)
        if int(_crack_meta.get("repaired",0)):
            log(f"QTAIM shell ray seam-crack repair A{A+1}: frontier_zero_hit={_crack_meta['candidates']} "
                f"repaired={_crack_meta['repaired']}","QTAIM")
        geom_all=[]; shell_projection=[]
        for _raw_ts,_raw_hi in geom_raw:
            (_dom_ts,_dom_hi),_proj=_qtaim_filter_ray_intersections_to_domain(
                _raw_ts,_raw_hi,float(beta),float(new_radius),tol
            )
            geom_all.append((_dom_ts,_dom_hi)); shell_projection.append(_proj)
        log(
            f"QTAIM IAS shell ray-domain projection A{A+1}: raw_hits={sum(int(x.get('raw_count',0)) for x in shell_projection)} "
            f"domain_hits={sum(int(x.get('domain_count',0)) for x in shell_projection)} "
            f"beyond_new_radius={sum(int(x.get('beyond_domain_count',0)) for x in shell_projection)} "
            f"R=[{old_radius:.6f},{new_radius:.6f}]",
            "QTAIM"
        )

        shellX=[]; shellW=[]; shell_interval_count=0
        # ENVELOPE SHELL AUTHORITY.
        # The shell-level authority above (_qtaim_resolve_ray_domain_authority) already
        # certified that every IAS path terminated at the Proaim "infinite" density
        # envelope (rho=1e-10).  That decision must be handed to the per-ray
        # classifier; otherwise it demands a stage-1 component witness that is
        # never built for shells, so the first zero-crossing ray beyond the represented
        # IAS aborted the run (IAS_INTERSECTION_GEOMETRY_UNCERTIFIED, CH4 C ray 14).
        # A ray with no IAS crossing in [beta,R_new] is geometrically certified open up
        # to the IAS rim of the incident surfaces; beyond the rim the zero-flux sheets
        # carry rho<1e-10, so the only possible misassignment is bounded by the electron
        # mass of those zero-hit shell points beyond the rim.  That bound is integrated
        # explicitly below and must stay below qtaim_shell_envelope_mass_tol, otherwise
        # the IAS is continued to R_new and the shell is recomputed (fail-closed).
        shell_beyond_envelope=bool(open_ray_shell_allowed and not finite_cap_covered)
        rim_radius_A=float("inf")
        if shell_beyond_envelope:
            _rim_pts=[np.asarray(_s[_k],float) for _s in (backend.get("boundary_edges") or []) for _k in (0,1)]
            rim_radius_A=(
                float(np.min(np.linalg.norm(np.asarray(_rim_pts,float)-O[None,:],axis=1)))
                if _rim_pts else float(old_radius)
            )
        shellEnv=[]; shellEnvForeignX=[]; shellEnvForeignW=[]
        envelope_ray_count=0; shell_parity_envelope_rays=0; shell_label_classified_rays=0
        # FIRST natural-envelope shells (PROAIM rule): beyond the natural
        # density envelope every IAS-crossing ray is classified by the parity of its
        # represented crossings and the WHOLE shell segment of that ray enters the
        # integrated misassignment bound (no gradient-path labels are traced).  Only when
        # that bound exceeds the tolerance is the shell recomputed with the full
        # gradient-path label classifier, then with IAS continuation.
        shell_bound_first=bool(
            shell_beyond_envelope
            and bool(getattr(args,"qtaim_shell_envelope_bound_first",True))
            and not bool(getattr(args,"_qtaim_shell_bound_first_escalated",False))
        )
        shell_bound_first_rays=0
        shell_endpoint_audit_requested=0
        shell_endpoint_audit_mismatches=[]
        shell_endpoint_reruns=0
        shell_endpoint_rerun_captures=0
        shell_endpoint_rerun_failures=0
        loc=args.as_namespace(include_runtime=True) if isinstance(args,QTAIMRuntimeNamespace) else _qtaim_clone_namespace(args)
        loc.qtaim_ray_tail_check=False
        loc.qtaim_ray_single_crossing_fastpath=True
        # Cheap shell-local leakage detector. The full endpoint ODE remains off for
        # the bulk calculation; only a deterministic 2% sample is audited.
        shell_audit_fraction=float(np.clip(
            getattr(args,"qtaim_ray_open_multipath_endpoint_audit_fraction",0.02),
            0.0,1.0
        ))
        loc.qtaim_ray_single_crossing_audit_fraction=0.0
        loc.qtaim_ray_open_multipath_endpoint_audit_fraction=shell_audit_fraction

        # audit only angular topology frontiers in compact-open shells.
        # Ordinary non-frontier open rays remain on the fast geometric path.
        shell_frontier_indices=set(
            _qtaim_ray_angular_frontier_indices(
                geom_all,npol,naz,directions=dirs
            )
        ) if open_ray_shell_allowed and not finite_cap_covered else set()
        shell_frontier_cap=max(
            1,int(getattr(args,"qtaim_ray_frontier_endpoint_authority_max_rays",1024))
        )
        args._qtaim_current_shell_compact_open=bool(
            open_ray_shell_allowed and not finite_cap_covered
        )
        if len(shell_frontier_indices)>shell_frontier_cap:
            raise RuntimeError(
                f"QTAIM compact-open shell frontier exceeds bounded authority cap: "
                f"frontier={len(shell_frontier_indices)} cap={shell_frontier_cap} "
                f"shell=[{old_radius:.6f},{new_radius:.6f}]"
            )
        args._qtaim_current_shell_frontier_indices_hash=hashlib.sha256(
            json.dumps(sorted(int(i) for i in shell_frontier_indices),
                       separators=(",",":")).encode()
        ).hexdigest()
        # endpoint ODE tracing is NOT part of ordinary Auto/Proaim
        # shell production. The main ray execution spine owns endpoint dispatch.
        # Shell frontier endpoint certification is explicit forensic/repair work only.
        shell_frontier_endpoint_opt_in=bool(
            getattr(args,"qtaim_ray_exhaustive_open_endpoint_certification",False)
            or getattr(args,"qtaim_ray_frontier_endpoint_audit",False)
            or getattr(args,"qtaim_ray_frontier_endpoint_authority_in_convergence",False)
            or getattr(args,"qtaim_ray_run_final_endpoint_certification",False)
            or str(getattr(args,"qtaim_execution_profile","production")).lower().strip()=="forensic"
        )
        if shell_frontier_indices and shell_frontier_endpoint_opt_in:
            frontier_dirs=np.asarray(
                [dirs[i] for i in sorted(shell_frontier_indices)],float
            )
            frontier_result,frontier_meta=_qtaim_batch_outer_endpoint_certify(
                field,A,frontier_dirs,new_radius,mol,args,state_fp,mesh_fp,state_dir=state_dir
            )
            if len(frontier_result)!=len(shell_frontier_indices):
                raise RuntimeError(
                    f"QTAIM compact-open frontier endpoint cardinality mismatch A{A+1}: "
                    f"expected={len(shell_frontier_indices)} got={len(frontier_result)}"
                )
            amap=args._qtaim_endpoint_certification_map.setdefault(
                int(A),{"results":[None]*len(dirs)}
            )
            for pos,idir in enumerate(sorted(shell_frontier_indices)):
                amap["results"][int(idir)]=frontier_result[pos]
            shell_endpoint_certification_by_atom[str(A)]={
                "frontier_count":int(len(shell_frontier_indices)),
                "frontier_complete":True,
                "certificate":dict(frontier_meta or {}),
                "status":"ATTEMPTED_EXPLICITLY",
            }
        elif shell_frontier_indices:
            shell_endpoint_certification_by_atom[str(A)]={
                "frontier_count":int(len(shell_frontier_indices)),
                "frontier_complete":False,
                "certificate":None,
                "status":"SKIPPED_PRODUCTION_FAST",
            }
            log(
                f"QTAIM compact-open shell frontier endpoint certificate SKIPPED: atom={A+1} "
                f"frontier={len(shell_frontier_indices)} reason=FAST_PROAIM_ENDPOINT_SPINE_OFF",
                "QTAIM",
            )
        else:
            shell_endpoint_certification_by_atom[str(A)]={
                "frontier_count":0,"frontier_complete":True,"certificate":None,
                "status":"NOT_NEEDED",
            }

        # Endpoint ODE is never made authoritative merely because the shell is compact-open.
        # When explicitly requested, its result is consumed by the normal classifier.
        # Otherwise clean open rays remain on the IAS/Proaim geometric fast path.
        loc.qtaim_ray_endpoint_audit_authoritative=bool(
            getattr(args,"qtaim_ray_endpoint_audit_authoritative",False)
        ) or bool(shell_frontier_endpoint_opt_in)

        loc._qtaim_ray_retrying=True
        endpoint_cert_map=getattr(args,"_qtaim_endpoint_certification_map",{}) or {}
        endpoint_results_A=(endpoint_cert_map.get(int(A),{}) or {}).get("results",[])
        endpoint_cert_enabled=bool(endpoint_results_A and len(endpoint_results_A)==len(dirs))
        if endpoint_cert_enabled:
            loc.qtaim_ray_endpoint_audit_authoritative=True
            loc.qtaim_ray_open_multipath_endpoint_audit_fraction=0.0
            loc.qtaim_ray_single_crossing_audit_fraction=0.0
        # every gradient-path label the multi-hit classifier will ask for is
        # traced first in vectorized batches (side witnesses, far endpoint, capture
        # bisection steps in lock-step); the classification loop below then reads them.
        # Mass-ranked bound-first policy: multi-hit rays (the only ones whose classifier
        # needs gradient-path labels) are ranked by the electron mass of their shell
        # segment; the lightest ones whose cumulative mass fits the per-atom share of the
        # misassignment budget take crossing parity (mass enters the bound), the rest are
        # classified exactly with labels.
        _bf_parity_rays=set()
        if shell_bound_first:
            _mh=[]
            for _i,_g in enumerate(geom_all):
                _t=np.asarray(_g[0],float); _t=_t[(_t>beta)&(_t<new_radius)]
                if len(_t)>=2:
                    _mh.append(_i)
            if _mh:
                _rr,_ww=_qtaim_ray_composite_radial_nodes(
                    float(old_radius),float(new_radius),panel_order=max(4,nout),
                    initial_width=float(getattr(args,"qtaim_ray_outer_panel_initial_width",0.25)),
                    growth=float(getattr(args,"qtaim_ray_outer_panel_growth",2.0)),
                    max_width=float(getattr(args,"qtaim_ray_outer_panel_max_width",4.0)),
                    max_panels=int(getattr(args,"qtaim_ray_outer_panel_max_count",32)))
                if len(_rr):
                    _P=np.vstack([O[None,:]+_rr[:,None]*np.asarray(dirs[_i],float)[None,:] for _i in _mh])
                    _rho_mh=_qtaim_scalar_values_chunked(field,_P,args,context=f"ray_shell_bound_first_mass_A{A+1}")
                    _seg=np.asarray(_rho_mh,float).reshape(len(_mh),len(_rr))@np.asarray(_ww,float)
                    _seg=_seg*np.asarray([float(ang_w[_i]) for _i in _mh])
                    _tol_sh=float(getattr(args,"qtaim_shell_envelope_mass_tol",DEFAULTS["qtaim_shell_envelope_mass_tol"]))
                    if bool(getattr(args,"qtaim_aimall_auto_electron_acceptance",True)):
                        _tol_sh=max(_tol_sh,0.1*float(getattr(args,"qtaim_aimall_auto_electron_tol",5.0e-4)))
                    _budget=float(getattr(args,"qtaim_shell_bound_first_budget_fraction",0.5))*_tol_sh/max(1,int(mol.natm))
                    _acc=0.0
                    for _k in np.argsort(_seg):
                        if _acc+abs(float(_seg[_k]))>_budget:
                            break
                        _acc+=abs(float(_seg[_k])); _bf_parity_rays.add(int(_mh[int(_k)]))
            shell_bound_first_label_rays=len(_mh)-len(_bf_parity_rays)
        else:
            shell_bound_first_label_rays=None
        _bf_label_rays=[int(i) for i in range(len(dirs)) if int(i) not in _bf_parity_rays]
        if not shell_bound_first or _bf_label_rays:
            _qtaim_shell_label_oracle_prepass(
                field,A,dirs,geom_all,beta,new_radius,(tri0,tri1,tri2),mol,loc,backend,
                shell_frontier_indices=shell_frontier_indices,
                endpoint_results_A=(endpoint_results_A if endpoint_cert_enabled else None),
                args=args, old_radius=old_radius, shell_beyond_envelope=shell_beyond_envelope,
                candidate_rays=(None if not shell_bound_first else _bf_label_rays),
            )
        for idir,(u,wa) in enumerate(zip(dirs,ang_w)):
            loc._qtaim_current_ray_frontier=bool(int(idir) in shell_frontier_indices)
            _shell_zero_hit=bool(len(geom_all[idir][0])==0)
            _shell_envelope_ray=bool(shell_beyond_envelope and _shell_zero_hit)
            loc._qtaim_current_ray_index=int(idir)
            loc._qtaim_current_ray_local_open_authority=bool(_shell_envelope_ray)
            envelope_ray_count+=int(_shell_envelope_ray)
            _bf_ts=np.sort(np.asarray(geom_all[idir][0],float)) if shell_bound_first else np.empty(0)
            _bf_ts=_bf_ts[(_bf_ts>beta)&(_bf_ts<new_radius)] if len(_bf_ts) else _bf_ts
            if shell_bound_first and int(idir) in _bf_parity_rays and len(_bf_ts)>0:
                _e=[float(beta)]+_bf_ts.tolist()+[float(new_radius)]
                intervals=[(_e[j],_e[j+1]) for j in range(0,len(_e)-1,2)]
                rec={"hard_failure":False,"problem":False,"capture":False,
                     "method":"shell_envelope_parity_bound_first",
                     "reason":"SHELL_ENVELOPE_PARITY_BOUND_FIRST",
                     "topological_transition_count":int(len(_bf_ts)),
                     "mesh_intersections":int(len(geom_all[idir][0]))}
                shell_bound_first_rays+=1
                _rr,_ww=_qtaim_ray_composite_radial_nodes(
                    float(old_radius),float(new_radius),panel_order=max(4,nout),
                    initial_width=float(getattr(args,"qtaim_ray_outer_panel_initial_width",0.25)),
                    growth=float(getattr(args,"qtaim_ray_outer_panel_growth",2.0)),
                    max_width=float(getattr(args,"qtaim_ray_outer_panel_max_width",4.0)),
                    max_panels=int(getattr(args,"qtaim_ray_outer_panel_max_count",32)))
                if len(_rr):
                    # Conservative: the entire shell segment of the ray may be misassigned.
                    shellEnvForeignX.append(O[None,:]+_rr[:,None]*np.asarray(u,float)[None,:])
                    shellEnvForeignW.append(_ww*float(wa))
            else:
                intervals,rec=_qtaim_ray_segments_for_atom(
                    field,A,u,beta,new_radius,(tri0,tri1,tri2),mol,loc,
                    force_promega=False,pair=None,backend=backend,
                    precomputed_intersections=geom_all[idir],
                    endpoint_result=(endpoint_results_A[idir] if endpoint_cert_enabled and endpoint_results_A[idir] is not None else None))
            if intervals is None:
                intervals,rec=_qtaim_ray_segments_for_atom(
                    field,A,u,beta,new_radius,(tri0,tri1,tri2),mol,loc,
                    force_promega=True,pair=None,backend=backend,
                    precomputed_intersections=geom_all[idir],
                endpoint_result=(endpoint_results_A[idir] if endpoint_cert_enabled and endpoint_results_A[idir] is not None else None))

            # Close only the ray that the cheap endpoint audit actually flagged.
            # The rerun is authoritative and may capture a local missing frontier;
            # unresolved evidence still fails closed.
            endpoint_mismatch=bool(
                rec and rec.get("endpoint_audit_parity_mismatch",False)
            )
            frontier_mismatch_witness = _qtaim_shell_frontier_mismatch_witness(
                rec, A, mesh_intersections=len(geom_all[idir][0])
            )
            # in a natural-envelope shell the IAS sheets end at rho=1e-10 and
            # cannot be continued; a ray whose parity classification failed is
            # classified on [old_R,new_R] from gradient-path labels (PROMEGA rule).
            _shell_label_cls=None
            if _qtaim_shell_label_classification_needed(intervals,rec,A,len(geom_all[idir][0]),shell_beyond_envelope,args):
                _shell_label_cls=_qtaim_shell_segment_label_intervals(
                    field,A,O,u,old_radius,new_radius,geom_all[idir][0],mol,loc)
                if _shell_label_cls is not None:
                    _orig={k:(rec or {}).get(k) for k in ("reason","failure_class","method","endpoint_label")}
                    rec=dict(rec or {})
                    rec.update({"hard_failure":False,"problem":False,"capture":False,
                                "method":"shell_gradient_path_labels","reason":"SHELL_SEGMENT_LABEL_CLASSIFIED",
                                "failure_class":None,"original_classification":_orig,
                                "shell_label_classification":_shell_label_cls["meta"]})
                    intervals=list(_shell_label_cls["intervals"])
                    frontier_mismatch_witness=False
                    endpoint_mismatch=False
                    shell_label_classified_rays+=1
            # when the IAS families end at the natural density envelope
            # (rho = ias_proaim_infinite_density_rho_cutoff) the sheets have no
            # continuation by construction.  A ray that could not be classified from
            # labels then takes the bounded envelope-parity route below; its
            # misassignment mass enters the shell bound, which fails closed above tol.
            _natural_envelope_domain=bool(_shell_domain_authority.get("natural_open_domain",False))
            if (
                frontier_mismatch_witness
                and open_ray_shell_allowed
                and not finite_cap_covered
                and not shell_frontier_ias_continuation_attempted
                and not (_natural_envelope_domain and bool(getattr(args,"qtaim_shell_label_classification",True)))
            ):
                if ias_continuation_level is None:
                    raise RuntimeError(
                        "QTAIM shell frontier IAS continuation requires an explicit "
                        "ias_continuation_level; no implicit convergence/grid-level fallback is permitted"
                    )

                # Bounded, evidence-driven continuation: at most one targeted IAS extension
                # per shell invocation, with the exact current shell radius as target.
                shell_frontier_ias_continuation_attempted = True
                try:
                    _fw_dir=Path(state_dir) if state_dir is not None else Path(getattr(args,"artifacts_dir",".") or ".")
                    _fw_dir.mkdir(parents=True,exist_ok=True)
                    _atomic_write_json(_fw_dir/f"shell_frontier_witness_A{A+1}_ray{int(idir)}.json",{
                        "atom":int(A),"ray":int(idir),"direction":np.asarray(u,float).tolist(),
                        "beta":float(beta),"old_radius":float(old_radius),"new_radius":float(new_radius),
                        "hits":np.asarray(geom_all[idir][0],float).tolist(),
                        "hit_triangles":np.asarray(geom_all[idir][1]).astype(int).tolist(),
                        "hit_pairs":[list(map(int,backend["pair"][int(j)])) for j in np.asarray(geom_all[idir][1]).astype(int) if 0<=int(j)<len(backend["pair"])],
                        "record":json.loads(json.dumps(rec,default=lambda o: o.tolist() if hasattr(o,"tolist") else str(o))),
                    })
                except Exception as _fw_exc:
                    log(f"QTAIM shell frontier witness dump unavailable: {type(_fw_exc).__name__}: {_fw_exc}","WARN")
                continuation_level = int(ias_continuation_level)
                old_extent = _qtaim_ias_representation_extent(meshes, mol)
                log(
                    "QTAIM compact-open SHELL frontier IAS continuation TRIGGERED: "
                    f"atom={A+1} ray={idir} endpoint={int(rec.get('endpoint_label'))} "
                    f"old_extent={old_extent:.6f} target_shell={new_radius:.6f}; "
                    "reason=AUTHORITATIVE_FRONTIER_ENDPOINT_DIFFERENT_ATOM_WITH_ZERO_IAS_CROSSING",
                    "QTAIM",
                )

                extended_meshes, continuation_meta = _qtaim_extend_ias_representation_to_radius(
                    meshes,
                    field,
                    mol,
                    args,
                    float(new_radius),
                    continuation_level,
                    state_dir=state_dir,
                    reason="compact_open_shell_frontier_endpoint_mismatch",
                )
                try:
                    meshes[:] = list(extended_meshes)
                except Exception as exc:
                    raise RuntimeError(
                        "QTAIM shell frontier continuation failed to publish extended mesh family: "
                        f"{type(exc).__name__}: {exc}"
                    ) from exc

                _, post_cont = _qtaim_certify_ias_intersection_geometry(
                    meshes,
                    field,
                    mol,
                    args,
                    float(new_radius),
                    state_dir=state_dir,
                    reason="outer_shell_post_frontier_continuation",
                )
                if not bool(post_cont.get("ray_cap_covered_by_finite_ias", False)):
                    raise RuntimeError(
                        "QTAIM shell frontier continuation did not establish finite IAS coverage: "
                        f"old_extent={old_extent:.6f} target={new_radius:.6f} "
                        f"new_extent={float(post_cont.get('ias_extent', float('nan'))):.6f}"
                    )

                args._qtaim_current_ias_frontier_extension = dict(continuation_meta)
                continuation_record = {
                    "triggered": True,
                    "atom": int(A),
                    "ray": int(idir),
                    "endpoint_label": int(rec.get("endpoint_label")),
                    "old_extent": float(old_extent),
                    "target_radius": float(new_radius),
                    "continuation": dict(continuation_meta),
                    "post_continuation": dict(post_cont),
                }
                log(
                    "QTAIM compact-open SHELL frontier IAS continuation PASS: "
                    f"old_extent={old_extent:.6f} "
                    f"new_extent={float(post_cont.get('ias_extent', float('nan'))):.6f} "
                    f"target={new_radius:.6f} "
                    f"wall={float(continuation_meta.get('elapsed_s', 0.0)):.3f}s; "
                    "restarting shell against repaired IAS mesh",
                    "QTAIM",
                )

                # Restart the entire shell against the new immutable IAS fingerprint.
                # This discards any partial shell built with the old boundary.
                restarted_basin, restarted_meta = _qtaim_extend_basin_outer_shell(
                    field,
                    mol,
                    args,
                    meshes,
                    basin,
                    old_radius,
                    new_radius,
                    production_resolution=production_resolution,
                    state_dir=state_dir,
                    ias_continuation_level=ias_continuation_level,
                )
                restarted_meta = dict(restarted_meta or {})
                restarted_meta[
                    "compact_open_shell_frontier_ias_continuation"
                ] = continuation_record
                return restarted_basin, restarted_meta

            if endpoint_mismatch:
                shell_endpoint_audit_requested += 1
                shell_endpoint_audit_mismatches.append({
                    "atom":int(A),
                    "ray":int(idir),
                    "endpoint_label":rec.get("endpoint_label"),
                    "reason":rec.get("reason"),
                    "intersection_count":int(len(geom_all[idir][0])),
                })
                strict_loc=args.as_namespace(include_runtime=True) if isinstance(args,QTAIMRuntimeNamespace) else _qtaim_clone_namespace(args)
                strict_loc.qtaim_ray_endpoint_audit_authoritative=True
                strict_loc.qtaim_ray_open_multipath_endpoint_audit_fraction=1.0
                strict_loc.qtaim_ray_single_crossing_audit_fraction=1.0
                strict_loc.qtaim_ray_crossing_forensics=True
                strict_loc.qtaim_ray_tail_check=False
                strict_loc._qtaim_ray_retrying=True
                strict_loc._qtaim_current_ray_frontier=True
                strict_loc._qtaim_current_ray_index=int(idir)
                strict_loc._qtaim_current_ray_local_open_authority=bool(_shell_envelope_ray)
                shell_endpoint_reruns += 1
                strict_intervals,strict_rec=_qtaim_ray_segments_for_atom(
                    field,A,u,beta,new_radius,(tri0,tri1,tri2),mol,strict_loc,
                    force_promega=True,pair=None,backend=backend,
                    precomputed_intersections=geom_all[idir],
                endpoint_result=(endpoint_results_A[idir] if endpoint_cert_enabled and endpoint_results_A[idir] is not None else None))
                if strict_intervals is not None and not bool(strict_rec.get("hard_failure",False)):
                    intervals,rec=strict_intervals,strict_rec
                    if bool(rec.get("capture",False)):
                        shell_endpoint_rerun_captures += 1
                else:
                    shell_endpoint_rerun_failures += 1
                    rec={
                        "status":"FAILED_TARGETED_ENDPOINT_RECLASSIFICATION",
                        "original_record":rec,
                        "targeted_record":strict_rec,
                        "hard_failure":True,
                        "problem":True,
                    }

            # in envelope-bound shells a ray whose IAS crossings are all inside
            # the represented IAS but whose last segment runs beyond the IAS rim cannot be
            # resolved by the multi-hit classifier ("MISSING_POST_IAS_FRONTIER").  Its
            # membership follows the parity of the represented crossings, and the whole
            # segment beyond max(rim, last crossing) - own or not - enters the integrated
            # misassignment bound, which escalates to IAS continuation if it matters.
            _parity_env_start=None
            if ((intervals is None or bool((rec or {}).get("hard_failure",False)))
                    and shell_beyond_envelope and len(geom_all[idir][0])>0
                    and bool(getattr(args,"qtaim_shell_envelope_parity_fallback",True))):
                _ts=np.sort(np.asarray(geom_all[idir][0],float)); _ts=_ts[(_ts>beta)&(_ts<new_radius)]
                _e=[float(beta)]+_ts.tolist()+[float(new_radius)]
                intervals=[(_e[j],_e[j+1]) for j in range(0,len(_e)-1,2)]
                _parity_env_start=max(float(rim_radius_A) if np.isfinite(rim_radius_A) else float(old_radius),
                                      float(_ts[-1]) if len(_ts) else float(beta), float(old_radius))
                rec=dict(rec or {})
                rec.update({"hard_failure":False,"problem":False,"method":"shell_envelope_parity",
                            "reason":"SHELL_ENVELOPE_PARITY_BOUNDED","envelope_bound_from":_parity_env_start,
                            "original_reason":str((rec or {}).get("reason")),
                            "topological_transition_count":int(len(_ts))})
                shell_parity_envelope_rays+=1
                _own_tail=bool(len(_ts)%2==0)
                if not _own_tail and _parity_env_start<float(new_radius):
                    _rr,_ww=_qtaim_ray_composite_radial_nodes(
                        _parity_env_start,float(new_radius),panel_order=max(4,nout),
                        initial_width=float(getattr(args,"qtaim_ray_outer_panel_initial_width",0.25)),
                        growth=float(getattr(args,"qtaim_ray_outer_panel_growth",2.0)),
                        max_width=float(getattr(args,"qtaim_ray_outer_panel_max_width",4.0)),
                        max_panels=int(getattr(args,"qtaim_ray_outer_panel_max_count",32)))
                    if len(_rr):
                        shellEnvForeignX.append(O[None,:]+_rr[:,None]*np.asarray(u,float)[None,:])
                        shellEnvForeignW.append(_ww*float(wa))
            if intervals is None:
                return None,{"status":"FAILED_GEOMETRY","atom":A,"ray":idir,"record":rec}
            effective_end=float(rec.get("extended_outer_radius",new_radius))
            geom_ts=np.asarray(geom_all[idir][0],float) if len(geom_all)>idir else np.empty(0,float)
            if _shell_label_cls is not None:
                # Shell-segment contract: finite, ordered, disjoint, inside [old_R,new_R].
                _sf=[]; _pe=None
                for _i,(_a,_b) in enumerate(intervals):
                    if not (np.isfinite(_a) and np.isfinite(_b)) or _b<=_a: _sf.append(f"interval_{_i}_invalid")
                    if _a<float(old_radius)-1e-9 or _b>float(new_radius)+1e-9: _sf.append(f"interval_{_i}_outside_shell")
                    if _pe is not None and _a<_pe-1e-12: _sf.append(f"interval_{_i}_overlap")
                    _pe=_b
                interval_ok=not _sf
                interval_diag={"schema":"qtaim-shell-label-segment-contract-v1","status":"PASS" if interval_ok else "FAIL",
                               "failures":_sf,"intervals":[[float(a),float(b)] for a,b in intervals],
                               "segment":[float(old_radius),float(new_radius)]}
            else:
                interval_ok,interval_diag=_qtaim_ray_interval_contract(
                    intervals,rec,beta,geom_ts,effective_end,args,atom=A,ray_index=idir
                )
            rec["interval_contract"]=interval_diag
            if not interval_ok:
                rec.update({"problem":True,"hard_failure":True,
                            "failure_class":"INTERVAL_CONTRACT",
                            "reason":"RAY_INTERVAL_CONTRACT_FAILURE"})
                return None,{
                    "status":"FAILED_INTERVAL_CONTRACT",
                    "atom":int(A),"ray":int(idir),
                    "record":rec,
                    "interval_contract":interval_diag
                }
            for r0,r1 in intervals:
                a=max(float(r0),old_radius); b=float(r1)
                if b <= a+1e-12: continue
                shell_interval_count += 1
                rr,ww=_qtaim_ray_composite_radial_nodes(
                    a,b,panel_order=max(4,nout),
                    initial_width=float(getattr(args,"qtaim_ray_outer_panel_initial_width",0.25)),
                    growth=float(getattr(args,"qtaim_ray_outer_panel_growth",2.0)),
                    max_width=float(getattr(args,"qtaim_ray_outer_panel_max_width",4.0)),
                    max_panels=int(getattr(args,"qtaim_ray_outer_panel_max_count",32)))
                if len(rr):
                    shellX.append(O[None,:]+rr[:,None]*np.asarray(u,float)[None,:])
                    shellW.append(ww*float(wa))
                    shellEnv.append(
                        np.asarray(rr,float)>rim_radius_A if _shell_envelope_ray
                        else (np.asarray(rr,float)>=float(_parity_env_start) if _parity_env_start is not None
                              else np.zeros(len(rr),bool))
                    )
        _octx=_QTAIM_LABEL_ORACLE_CTX
        if _octx is not None and _octx.get("field_id")==id(field):
            log(f"QTAIM shell label oracle A{A+1}: classification table_hits={int(_octx.get('hits',0))} "
                f"scalar_fallback_traces={int(_octx.get('misses',0))}","QTAIM")
        if shellX:
            Xa=np.vstack(shellX); Wa=np.concatenate(shellW)
            try:
                rho=_qtaim_scalar_values_chunked(field,Xa,args,context=f"ray_shell_density_A{A+1}")
            except Exception as exc:
                return None,{"status":"FAILED_DENSITY","atom":A,"exception":f"{type(exc).__name__}: {exc}"}
            if np.any(~np.isfinite(rho)):
                return None,{"status":"FAILED_NONFINITE_SHELL_DENSITY","atom":A}
            shell_e=float(np.dot(Wa,rho))
            _env_mask=np.concatenate(shellEnv) if shellEnv else np.zeros(len(Xa),bool)
            envelope_mass_A=float(np.dot(Wa[_env_mask],rho[_env_mask])) if np.any(_env_mask) else 0.0
            if shellEnvForeignX:
                _fx=np.vstack(shellEnvForeignX); _fw=np.concatenate(shellEnvForeignW)
                envelope_mass_A+=float(np.dot(_fw,_qtaim_scalar_values_chunked(field,_fx,args,context=f"ray_shell_envelope_foreign_A{A+1}")))
            shell_envelope_mass_by_atom[str(A)]=envelope_mass_A
            payload={"coords":Xa,"weights":Wa,"assigned":np.full(len(Xa),A,np.int32),"rho":rho}
            smeta={"schema":"qtaim-ray-shell-cache-v3","cache_key":shell_key,
                    "resolution_contract_hash":str(production_resolution["contract_hash"]),
                    "resolution_acceptance_basis":str(production_resolution["acceptance_basis"]),
                   "atom":int(A),"r0":float(old_radius),"r1":float(new_radius),"points":int(len(Xa)),
                   "shell_electrons":float(shell_e),"rho_min":float(np.min(rho)),
                   "rho_max":float(np.max(rho)),"rho_p99":float(np.percentile(rho,99.0)),
                   "interval_contract_pass":True,"all_rays_certified":True,
                   "state_fp":str(state_fp),"mesh_fp":str(mesh_fp),
                   "npolar":int(npol),"nazimuth":int(naz),"angular_points_actual":int(len(dirs)),
                    "nin":int(nin),"nout":int(nout),"angular_rule":str(angular_rule),
                   "endpoint_audit_fraction":float(shell_audit_fraction),
                   "endpoint_audit_requested":int(shell_endpoint_audit_requested),
                   "endpoint_audit_mismatches":list(shell_endpoint_audit_mismatches),
                   "endpoint_targeted_reruns":int(shell_endpoint_reruns),
                   "endpoint_targeted_captures":int(shell_endpoint_rerun_captures),
                   "endpoint_targeted_failures":int(shell_endpoint_rerun_failures),
                   "natural_envelope_policy":QTAIM_SHELL_ENVELOPE_POLICY_REVISION,
                   "natural_envelope_open_rays":int(envelope_ray_count),"natural_envelope_parity_rays":int(shell_parity_envelope_rays),
                   "gradient_path_label_classified_rays":int(shell_label_classified_rays),
                   "natural_envelope_rim_radius":(float(rim_radius_A) if np.isfinite(rim_radius_A) else None),
                   "natural_envelope_unrepresented_mass":float(envelope_mass_A)}
            _qtaim_cached_ray_shell_save(args,cache_root,shell_key,payload,smeta)
            log(f"QTAIM ray shell cache WRITE: atom={A+1} shell={old_radius:g}->{new_radius:g} points={len(Xa)}","CACHE")
            allX.append(Xa); allW.append(Wa); allL.append(np.full(len(Xa),A,np.int32)); allRho.append(rho)
            shell_e_by_atom[str(A)]=shell_e; shell_stats[str(A)]=smeta
            shell_interval_counts[str(A)]=int(shell_interval_count)
            shell_points_by_atom[str(A)]=int(len(Xa))
            log(
                f"QTAIM SHELL ENDPOINT AUDIT A{A+1}: fraction={shell_audit_fraction:.4f} "
                f"requested={shell_endpoint_audit_requested} mismatches={len(shell_endpoint_audit_mismatches)} "
                f"targeted_reruns={shell_endpoint_reruns} captures={shell_endpoint_rerun_captures} "
                f"failures={shell_endpoint_rerun_failures}",
                "QTAIM",
            )
            log(
                f"QTAIM IAS SHELL SUMMARY A{A+1}: R=[{old_radius:.6f},{new_radius:.6f}] "
                f"intervals={shell_interval_count} points={len(Xa)} electrons={shell_e:.12e} "
                f"rho=[{float(np.min(rho)):.3e},{float(np.max(rho)):.3e}] "
                f"IAS_reused=True label_classified_rays={int(shell_label_classified_rays)} "
                f"bound_first_parity_rays={int(shell_bound_first_rays)} bound_first_label_rays={shell_bound_first_label_rays}",
                "QTAIM",
            )
        else:
            shell_e_by_atom[str(A)]=0.0
            shell_stats[str(A)]={"atom":int(A),"r0":old_radius,"r1":new_radius,"points":0,"shell_electrons":0.0}
            shell_interval_counts[str(A)]=0
            shell_points_by_atom[str(A)]=0
            log(
                f"QTAIM IAS SHELL SUMMARY A{A+1}: R=[{old_radius:.6f},{new_radius:.6f}] "
                f"intervals=0 points=0 electrons=0.000000000000e+00 IAS_reused=True",
                "QTAIM",
            )

    # integrated natural-envelope misassignment bound for this shell.
    shell_envelope_total=float(sum(float(v) for v in shell_envelope_mass_by_atom.values()))
    shell_envelope_tol=float(getattr(args,"qtaim_shell_envelope_mass_tol",DEFAULTS["qtaim_shell_envelope_mass_tol"]))
    # Under AIMAll-Auto acceptance the population tolerance is qtaim_aimall_auto_electron_tol
    # (5e-4 e); a misassignment bound of one tenth of it cannot change acceptance.
    if bool(getattr(args,"qtaim_aimall_auto_electron_acceptance",True)):
        shell_envelope_tol=max(shell_envelope_tol,0.1*float(getattr(args,"qtaim_aimall_auto_electron_tol",5.0e-4)))
    shell_domain_certificate.update({
        "natural_envelope_policy":QTAIM_SHELL_ENVELOPE_POLICY_REVISION,
        "natural_envelope_unrepresented_mass_by_atom":dict(shell_envelope_mass_by_atom),
        "natural_envelope_unrepresented_mass_total":shell_envelope_total,
        "natural_envelope_mass_tol":shell_envelope_tol,
        "natural_envelope_bound_pass":bool(shell_envelope_total<=shell_envelope_tol),
    })
    if (shell_envelope_total>shell_envelope_tol and shell_beyond_envelope_any
            and bool(getattr(args,"qtaim_shell_envelope_bound_first",True))
            and not bool(getattr(args,"_qtaim_shell_bound_first_escalated",False))):
        # the conservative bound-first parity bound is too large for this
        # shell; recompute it with the full gradient-path label classifier first.
        log(
            "QTAIM SHELL BOUND-FIRST ESCALATION: "
            f"R=[{old_radius:.6f},{new_radius:.6f}] parity bound={shell_envelope_total:.3e} "
            f"tol={shell_envelope_tol:.3e}; recomputing the shell with gradient-path label classification",
            "WARN",
        )
        args._qtaim_shell_bound_first_escalated=True
        try:
            _rb,_rm=_qtaim_extend_basin_outer_shell(
                field,mol,args,meshes,basin,old_radius,new_radius,
                production_resolution=production_resolution,state_dir=state_dir,
                ias_continuation_level=ias_continuation_level,
            )
        finally:
            args._qtaim_shell_bound_first_escalated=False
        _rm=dict(_rm or {})
        _rm["bound_first_escalation"]={"parity_bound":shell_envelope_total,"tol":shell_envelope_tol}
        return _rb,_rm
    if shell_envelope_total>shell_envelope_tol:
        # Fail-closed escalation: the unrepresented part of the zero-flux sheets could
        # matter at this tolerance, so represent it explicitly and redo the shell.
        log(
            "QTAIM SHELL NATURAL-ENVELOPE BOUND EXCEEDED: "
            f"R=[{old_radius:.6f},{new_radius:.6f}] bound={shell_envelope_total:.3e} "
            f"tol={shell_envelope_tol:.3e}; continuing IAS to the shell radius",
            "WARN",
        )
        if ias_continuation_level is None or bool(getattr(args,"_qtaim_shell_envelope_continuation_active",False)):
            raise RuntimeError(
                "QTAIM shell natural-envelope bound exceeded and IAS continuation is unavailable: "
                f"bound={shell_envelope_total:.3e} tol={shell_envelope_tol:.3e}"
            )
        args._qtaim_shell_envelope_continuation_active=True
        try:
            _ext_meshes,_cont_meta=_qtaim_extend_ias_representation_to_radius(
                meshes,field,mol,args,float(new_radius),int(ias_continuation_level),
                state_dir=state_dir,reason="shell_natural_envelope_mass_bound_exceeded",
            )
            meshes[:]=list(_ext_meshes)
            _,_post=_qtaim_certify_ias_intersection_geometry(
                meshes,field,mol,args,float(new_radius),
                state_dir=state_dir,reason="outer_shell_post_envelope_continuation",
            )
            if not bool(_post.get("ray_cap_covered_by_finite_ias",False)):
                raise RuntimeError(
                    "QTAIM shell envelope continuation did not cover the shell radius: "
                    f"target={new_radius:.6f} extent={float(_post.get('ias_extent',float('nan'))):.6f}"
                )
            _rb,_rm=_qtaim_extend_basin_outer_shell(
                field,mol,args,meshes,basin,old_radius,new_radius,
                production_resolution=production_resolution,state_dir=state_dir,
                ias_continuation_level=ias_continuation_level,
            )
        finally:
            args._qtaim_shell_envelope_continuation_active=False
        _rm=dict(_rm or {})
        _rm["natural_envelope_escalation"]={"bound":shell_envelope_total,"tol":shell_envelope_tol,
                                            "continuation":dict(_cont_meta or {})}
        return _rb,_rm
    if shell_beyond_envelope_any:
        log(
            "QTAIM SHELL NATURAL-ENVELOPE AUTHORITY: "
            f"R=[{old_radius:.6f},{new_radius:.6f}] zero-crossing rays classified open; "
            f"unrepresented-IAS misassignment bound={shell_envelope_total:.3e} e "
            f"(tol={shell_envelope_tol:.1e}) by_atom={ {k:float(f'{v:.3e}') for k,v in shell_envelope_mass_by_atom.items()} }",
            "QTAIM",
        )
    if not allX:
        return basin,{"status":"PASS","shell_domain_certificate":dict(shell_domain_certificate),"shell_electrons_total":0.0,
                      "shell_electrons_by_atom":shell_e_by_atom,"shell_stats":shell_stats,
                      "shell_interval_counts":shell_interval_counts,
                      "shell_points_by_atom":shell_points_by_atom,
                      "ias_reused":True,"ias_boundary_unchanged":True,"new_radius":new_radius,
                       "resolution_contract_hash":str(production_resolution["contract_hash"]),"resolution":dict(production_resolution)}
    Xnew=np.vstack(allX); Wnew=np.concatenate(allW); Lnew=np.concatenate(allL); rho_new=np.concatenate(allRho)
    neg_tol=float(getattr(args,"qtaim_ray_tail_shell_negative_tol",1e-10))
    if np.any(rho_new < -neg_tol):
        return None,{"status":"FAILED_NEGATIVE_SHELL_DENSITY","rho_min":float(np.min(rho_new)),
                      "shell_electrons_by_atom":shell_e_by_atom,"shell_stats":shell_stats}
    shell_total=float(sum(shell_e_by_atom.values()))
    bnew=BasinResult(
        np.vstack([np.asarray(basin.coords,float),Xnew]),
        np.concatenate([np.asarray(basin.weights,float),Wnew]),
        np.concatenate([np.asarray(basin.assigned,np.int32),Lnew]),
        np.asarray(basin.boundary_points,float),np.asarray(basin.boundary_pairs,np.int32),
        basin.unresolved_fraction,basin.min_step,basin.max_step,basin.mean_steps,
        basin.max_steps,basin.path_length_mean,basin.cell_count,
        np.asarray(basin.boundary_side_lo,float),np.asarray(basin.boundary_side_hi,float))
    ext_meta={"status":"PASS","shell_domain_certificate":dict(shell_domain_certificate),"old_radius":old_radius,"new_radius":new_radius,
              "shell_electrons_total":shell_total,"shell_electrons_by_atom":shell_e_by_atom,
              "shell_stats":shell_stats,"shell_interval_counts":shell_interval_counts,
              "shell_points_by_atom":shell_points_by_atom,
              "points_added":int(len(Xnew)),
              "ias_reused":True,"ias_boundary_unchanged":True,
              "ias_frontier_extended":bool(ias_frontier_meta.get("frontier_extension_performed",False)),
              "ias_frontier_extension":dict(ias_frontier_meta),
              "tail_sanity_pass":bool(shell_total>=-neg_tol),
              "resolution_contract_hash":str(production_resolution["contract_hash"]),
              "resolution":dict(production_resolution)}
    log(
        f"QTAIM IAS SHELL TOTAL: R=[{old_radius:.6f},{new_radius:.6f}] "
        f"points_added={len(Xnew)} electrons={shell_total:.12e} "
        f"by_atom={shell_e_by_atom} IAS_reused=True IAS_boundary_unchanged=True",
        "QTAIM",
    )
    try:
        cdir=Path(state_dir or getattr(args,"_qtaim_state_dir",getattr(args,"artifacts_dir",".")))
        cdir.mkdir(parents=True,exist_ok=True)
        _atomic_write_json(
            cdir/f"ias_shell_extension_{old_radius:.6f}_{new_radius:.6f}.json",
            ext_meta,
        )
    except Exception:
        pass
    return bnew,ext_meta

def _qtaim_ias_complex_density_audit(field, rep, meshes, args, max_points=256):
    """Audit Re(psi^†D4psi) specifically on the authoritative IAS mesh.

    This is diagnostic only: it never changes the production density.  It closes
    the numerical gap between the near-nuclear density audit and the low-density
    surface where zero-flux integration is actually performed.
    """
    pts=[]
    for comp in meshes or []:
        V=np.asarray(comp.get("vertices",[]),float) if isinstance(comp,dict) else np.empty((0,3))
        if len(V): pts.append(V)
    if not pts:
        return {"status":"NO_IAS_POINTS","samples":0,"PASS":True}
    V=np.vstack(pts)
    if len(V)>int(max_points):
        idx=np.linspace(0,len(V)-1,int(max_points),dtype=int)
        V=V[idx]
    F=field.basis_values(V)
    D=np.asarray(rep.dm4,complex)
    raw=np.einsum("pab,bc,pac->p",F,D,F.conj(),optimize=True)
    rho=np.asarray(field.scalar_value(V),float)
    imag=np.abs(np.imag(raw)); real=np.real(raw)
    return {
        "status":"PASS" if np.all(np.isfinite(raw)) and np.all(np.isfinite(rho)) else "FAIL",
        "PASS":bool(np.all(np.isfinite(raw)) and np.all(np.isfinite(rho))),
        "samples":int(len(V)),
        "rho_min":float(np.min(rho)) if len(rho) else None,
        "rho_max":float(np.max(rho)) if len(rho) else None,
        "raw_imag_max_abs":float(np.max(imag,initial=0.0)),
        "raw_imag_max_rel_to_real":float(np.max(imag,initial=0.0)/max(float(np.max(np.abs(real),initial=0.0)),1e-300)),
        "raw_real_vs_production_max_abs":float(np.max(np.abs(real-rho),initial=0.0)),
        "contract":"production uses Re(psi^dagger D4 psi), with complex D4 retained through contraction"
    }


def _qtaim_tail_capture_consistency_audit(atom_records, *, state_dir=None):
    """Audit tail-handoff ray evidence without triggering capture or assigning by proximity."""
    counts={
        "tail_handoff_rays":0,"captured":0,"ias_intersection_evidence":0,
        "endpoint_different_atom":0,"endpoint_unresolved":0,
        "expected_capture_without_capture":0,"hard_tail_unresolved":0
    }
    examples=[]
    for ar in list(atom_records or []):
        atom=int(ar.get("atom_index",-1))
        for rr in list(ar.get("problem_ray_records_all",[]) or []):
            if not bool(rr.get("tail_handoff",False)):
                continue
            counts["tail_handoff_rays"]+=1
            if bool(rr.get("capture",False)):
                counts["captured"]+=1
                cls="CAPTURED"
            elif int(rr.get("mesh_intersections",0))>0:
                counts["ias_intersection_evidence"]+=1
                cls="IAS_INTERSECTION"
            else:
                lab=rr.get("endpoint_label",None)
                if lab is None or int(lab)<0:
                    counts["endpoint_unresolved"]+=1
                    cls="ENDPOINT_UNRESOLVED"
                elif int(lab)!=atom:
                    counts["endpoint_different_atom"]+=1
                    if bool(rr.get("tail_handoff_capture_required",False)):
                        counts["expected_capture_without_capture"]+=1
                    cls="OUTER_DIFFERENT_ATOM_NO_CAPTURE"
                else:
                    cls="OUTER_SAME_ATOM_NO_CAPTURE"
            text=f"{rr.get('failure_class','')} {rr.get('reason','')}"
            if "TAIL_HANDOFF_ENDPOINT_REQUIRED" in text or "TAIL_UNCERTIFIED" in text:
                counts["hard_tail_unresolved"]+=1
            if len(examples)<32 and cls not in {"CAPTURED","IAS_INTERSECTION"}:
                examples.append({
                    "atom":atom,"path_index":rr.get("path_index"),
                    "classification":cls,
                    "tail_handoff_capture_required":bool(rr.get("tail_handoff_capture_required",False)),
                    "mesh_intersections":int(rr.get("mesh_intersections",0)),
                    "capture":bool(rr.get("capture",False)),
                    "endpoint_label":rr.get("endpoint_label"),
                    "endpoint_trace_status":rr.get("endpoint_trace_status"),
                    "failure_class":rr.get("failure_class"),
                    "reason":rr.get("reason"),
                })
    unresolved=counts["expected_capture_without_capture"]+counts["endpoint_unresolved"]+counts["hard_tail_unresolved"]
    status="PASS" if unresolved==0 else "FAIL"
    payload={
        "schema":"qtaim-tail-capture-consistency-audit-v1",
        "status":status,"counts":counts,
        "unexplained_outer_states":int(unresolved),
        "examples":examples,
        "production_effect":"diagnostic_only_no_proximity_assignment_no_capture_trigger",
    }
    if state_dir:
        try:
            root=Path(state_dir); root.mkdir(parents=True,exist_ok=True)
            _atomic_write_json(root/"qtaim_tail_capture_consistency_audit.json",payload)
        except Exception:
            pass
    log(f"QTAIM TAIL->CAPTURE consistency: {status} {counts}","QTAIM" if status=="PASS" else "WARN")
    return payload


def _qtaim_nested_nbytes(obj, _depth=0):
    """Approximate memory held by numpy arrays (and list slots) inside nested containers."""
    if isinstance(obj, np.ndarray):
        return int(obj.nbytes)
    if _depth > 4:
        return 0
    if isinstance(obj, dict):
        return sum(_qtaim_nested_nbytes(v, _depth + 1) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        if not obj:
            return 0
        if not isinstance(obj[0], (np.ndarray, dict, list, tuple)):
            return 8 * len(obj)
        if len(obj) > 64:
            # long homogeneous lists (one surface-pair tuple per triangle): extrapolate
            return 8 * len(obj) + len(obj) * _qtaim_nested_nbytes(obj[0], _depth + 1)
        return 8 * len(obj) + sum(_qtaim_nested_nbytes(v, _depth + 1) for v in obj)
    return 0


def _qtaim_ray_backend_for_atom(meshes, atom_index, args, state_fp=None, mesh_fp=None):
    """Return a memoized immutable geometry backend for one atom's IAS ray engine.

    This is a QTAIM execution optimization only.  The backend contains no density
    information: incident IAS triangles, their surface-pair labels, IAS boundary
    edges, and the optional BVH.  Its validity is therefore controlled by the
    converged IAS mesh fingerprint plus the active scientific state fingerprint,
    atom index, and BVH configuration.

    No topology/classification decision is made here and no production numerical
    rule is altered.
    """
    global _QTAIM_RAY_BACKEND_MEMO

    if state_fp is None:
        state_fp = str(getattr(args, "_qtaim_active_state_fp", "unknown-state"))
    if mesh_fp is None:
        mesh_fp = _qtaim_mesh_collection_fingerprint(meshes)

    leaf_size = max(4, int(getattr(args, "qtaim_ray_bvh_leaf_size", 24)))
    use_bvh = bool(getattr(args, "qtaim_ray_use_bvh", True))
    key = (
        str(state_fp),
        str(mesh_fp),
        int(atom_index),
        int(leaf_size),
        bool(use_bvh),
    )

    cached = _QTAIM_RAY_BACKEND_MEMO.get(key)
    if cached is not None:
        try:
            args._qtaim_ray_backend_cache_hits = int(
                getattr(args, "_qtaim_ray_backend_cache_hits", 0)
            ) + 1
        except Exception:
            pass
        return cached

    tri0, tri1, tri2, tri_pairs = _qtaim_ias_triangle_pair_inventory(meshes, atom_index)
    if len(tri0) == 0:
        raise RuntimeError(
            f"IAS-first integration: atom {int(atom_index)+1} has no incident IAS triangles"
        )

    backend = {
        "v0": np.asarray(tri0, float),
        "v1": np.asarray(tri1, float),
        "v2": np.asarray(tri2, float),
        "pair": tri_pairs,
        "bvh": None,
    }
    backend["boundary_edges"], backend["boundary_edge_meta"] = (
        _qtaim_ias_boundary_edge_inventory(meshes, atom_index)
    )
    _qtaim_backend_seam_points(meshes, atom_index, backend, args)
    if use_bvh:
        backend["bvh"] = _qtaim_build_ray_bvh(
            backend["v0"], backend["v1"], backend["v2"], leaf_size
        )

    # Hard caps (entries and bytes) prevent a long multi-state run from retaining an
    # unbounded collection of large triangle/BVH arrays.
    nbytes = _qtaim_nested_nbytes(backend)
    budget = int(_QTAIM_RAY_BACKEND_MEMO_MAX_BYTES)
    try:
        budget = min(budget, int(_QTAIM_RAY_BACKEND_MEMO_AVAILABLE_FRACTION
                                 * float(_qtaim_virtual_memory().available)))
    except Exception:
        pass
    while _QTAIM_RAY_BACKEND_MEMO and (
        len(_QTAIM_RAY_BACKEND_MEMO) >= _QTAIM_RAY_BACKEND_MEMO_MAX
        or sum(_QTAIM_RAY_BACKEND_MEMO_BYTES.values()) + nbytes > budget
    ):
        first_key = next(iter(_QTAIM_RAY_BACKEND_MEMO))
        _QTAIM_RAY_BACKEND_MEMO.pop(first_key, None)
        _QTAIM_RAY_BACKEND_MEMO_BYTES.pop(first_key, None)
    if nbytes <= budget:
        _QTAIM_RAY_BACKEND_MEMO[key] = backend
        _QTAIM_RAY_BACKEND_MEMO_BYTES[key] = int(nbytes)
    try:
        args._qtaim_ray_backend_cache_misses = int(
            getattr(args, "_qtaim_ray_backend_cache_misses", 0)
        ) + 1
    except Exception:
        pass
    return backend


def _qtaim_ray_label_bisection_intervals(field, atom, O, u, beta, rmax, ts, mol, args, tol=1e-8):
    """Basin intervals of one ray from gradient-ascent labels (fallback classifier).

    The ray [beta, rmax] is split at its geometric IAS hits; both ends of every
    segment are labelled (offset delta inside the segment).  A segment whose two
    labels agree belongs entirely to that basin; a disagreement is resolved by
    bisection of the label to 1e-6 bohr.  All segment ends are labelled together and
    all disagreeing segments are bisected in lock step, so that under the batched label
    oracle the sequential depth is ~1 + log2(L/1e-6) rounds, independent of the number
    of segments.  Returns None if any label is unresolved."""
    O=np.asarray(O,float); u=np.asarray(u,float)
    cuts=[float(beta)]+sorted(float(t) for t in ts if float(beta)<float(t)<float(rmax))+[float(rmax)]
    cache={}
    rho_min=float(getattr(args,"qtaim_ray_label_bisection_rho_min",1.0e-8))
    # a ray grazing a sheet can carry ~100 mesh hits: the label budget grows with them
    max_labels=max(int(getattr(args,"qtaim_ray_label_bisection_max_labels",160)),4*len(cuts)+64)
    def lab(r):
        k=round(float(r),12)
        if k not in cache:
            x=O+float(r)*u
            try:
                _rr,_gg=_ias_gradient_values(field,x[None,:],args)
                if not (float(np.asarray(_rr).ravel()[0])>=rho_min):
                    cache[k]=-2          # tail point: labels there are slow and unreliable
                    return -2
            except Exception:
                cache[k]=-1
                return -1
            l,_tr=_qtaim_ray_trace_label(field,x,mol,args)
            cache[k]=int(l)
        return cache[k]
    def lab_many(rs):
        # request every unknown label of this round before deferring (batched oracle)
        out=[]; deferred=False
        for r in rs:
            try:
                out.append(lab(r))
            except _QTAIMDeferredLabel:
                deferred=True; out.append(None)
        if deferred:
            raise _QTAIMDeferredLabel()
        return out
    segs=[]
    for a,b in zip(cuts[:-1],cuts[1:]):
        if b-a<=10.0*tol:
            continue
        d=min(1.0e-4,0.25*(b-a))
        segs.append([a,b,a+d,b-d])
    ends=lab_many([x for sg in segs for x in (sg[2],sg[3])])
    labs=[]
    for k,sg in enumerate(segs):
        la,lb=ends[2*k],ends[2*k+1]
        # a tail end (rho below the label threshold) inherits the other end's label:
        # the density it could misassign is below rho_min over that segment
        if la==-2 and lb>=0: la=lb
        if lb==-2 and la>=0: lb=la
        if la<0 or lb<0:
            return None
        labs.append([la,lb])
    active=[k for k in range(len(segs)) if labs[k][0]!=labs[k][1]]
    lo={k:segs[k][2] for k in active}; hi={k:segs[k][3] for k in active}
    nb=0; steps=0
    while steps<40:
        todo=[k for k in active if hi[k]-lo[k]>1.0e-6]
        if not todo:
            break
        if len(cache)>max_labels:
            return None
        mids=[0.5*(lo[k]+hi[k]) for k in todo]
        res=lab_many(mids); nb+=len(todo); steps+=1
        for k,m,lm in zip(todo,mids,res):
            if lm==-2:
                lm=labs[k][1]
            if lm<0:
                return None
            if lm==labs[k][0]: lo[k]=m
            else: hi[k]=m
    pieces=[]
    for k,sg in enumerate(segs):
        a,b=sg[0],sg[1]; la,lb=labs[k]
        if la==lb:
            pieces.append((a,b,la))
        else:
            t=0.5*(lo[k]+hi[k])
            pieces.append((a,t,la)); pieces.append((t,b,lb))
    intervals=[]
    for a,b,l in pieces:
        if l!=int(atom):
            continue
        if intervals and abs(intervals[-1][1]-a)<=10.0*tol:
            intervals[-1]=(intervals[-1][0],b)
        else:
            intervals.append((a,b))
    if not intervals or abs(intervals[0][0]-float(beta))>10.0*tol:
        return None          # the ray must start inside its own atom
    return {"intervals":[(float(a),float(b)) for a,b in intervals],
            "meta":{"segments":len(pieces),"labels_traced":len(cache),"bisection_steps":nb,
                    "bisection_rounds":steps,
                    "intervals":[(float(a),float(b)) for a,b in intervals]}}

def _qtaim_ray_fast_geometry_eligible(
    geom, endpoint_result, args, *,
    mol=None, ray_index=-1, frontier_authority_current=False,
    local_exact_repair=False, zero_hit_authorized=False,
    finite_cap_covered=False, natural_finite_crossing_authority=False,
    backend=None,
):
    """Single source of truth for production Fast-Proaim eligibility."""
    if geom is None or endpoint_result is not None:
        return False
    if bool(getattr(args,"qtaim_ray_seam_label_routing",True)) and _qtaim_ray_hits_seam_zone(geom,backend):
        return False
    if bool(getattr(args, "_qtaim_ray_local_tail_authority", False)):
        return False
    if bool(getattr(args, "qtaim_ray_crossing_forensics", False)):
        return False
    if not bool(getattr(args, "qtaim_ray_capture_enabled", True)):
        return False
    if bool(frontier_authority_current) or bool(local_exact_repair):
        return False
    try:
        nint=int(len(np.asarray(geom[0]).ravel()))
    except Exception:
        return False
    if nint == 0:
        return bool(zero_hit_authorized)
    if nint == 1:
        return True
    max_nint=max(1,int(getattr(args,"qtaim_ray_max_intersections",5)))
    if not bool(getattr(args,"qtaim_ray_multi_crossing_fastpath",True)) or nint > max_nint:
        return False
    return bool(
        (nint % 2 == 1)
        or bool(finite_cap_covered)
        or bool(zero_hit_authorized)
        or bool(natural_finite_crossing_authority)
    )


def _qtaim_seam_label_oracle_prepass(field, jobs, mol, args, classifier, A):
    """Lock-step batched label discovery for the rays that cross a seam zone.

    Same mechanism as _qtaim_shell_label_oracle_prepass: the classifier runs in
    discovery mode, every ray stops at its first unknown label and records the probe,
    all probes are traced together, and the rays resume; a bisection of depth d costs d
    batched rounds instead of d scalar traces per ray.  The filled table stays active for
    the regular classification that follows (labels are a property of the field).
    """
    global _QTAIM_LABEL_ORACLE_CTX
    t0=time.perf_counter()
    # one table per atom (the previous one is released): the table holds tens of
    # thousands of probes and only the labels are kept (traces are reduced to status)
    _QTAIM_LABEL_ORACLE_CTX=None
    ctx={"field_id":id(field),"table":{},"requests":{},"defer":False,"traced":0,"hits":0,"misses":0,
         "lookahead":int(getattr(args,"qtaim_label_oracle_bisection_lookahead",1))}
    _QTAIM_LABEL_ORACLE_CTX=ctx
    pending=list(range(len(jobs))); rounds=0; done=0; failed=0
    max_rounds=max(1,int(getattr(args,"qtaim_shell_label_oracle_max_rounds",96)))
    try:
        while pending and rounds<max_rounds:
            rounds+=1
            ctx["requests"]={}; ctx["defer"]=True
            still=[]
            for i in pending:
                try:
                    _qtaim_authoritative_ray_fallback_one(jobs[i],field,args,classifier)
                    done+=1
                except _QTAIMDeferredLabel:
                    still.append(i)
                except Exception:
                    failed+=1
            ctx["defer"]=False
            reqs=ctx["requests"]; ctx["requests"]={}
            pending=still
            if not reqs:
                break
            _qtaim_label_oracle_fill(field,np.asarray(list(reqs.values()),float),mol,args,ctx)
            for _k,(_l,_tr) in list(ctx["table"].items()):
                if isinstance(_tr,dict) and len(_tr)>4:
                    ctx["table"][_k]=(_l,{"status":_tr.get("status"),"atom":_tr.get("atom"),
                                          "label_oracle":"TRACE_RK45_BATCH"})
    finally:
        ctx["defer"]=False; ctx["requests"]={}
    log(f"QTAIM seam label oracle A{int(A)+1}: rays={len(jobs)} labels={ctx['traced']} rounds={rounds} "
        f"resolved={done} unfinished={len(pending)} wall={time.perf_counter()-t0:.2f}s source=TRACE_RK45_BATCH","QTAIM")
    return ctx


def _qtaim_authoritative_ray_fallback_one(job, field, base_args, classifier=None):
    """Run one authoritative non-fast ray classification on an isolated namespace.

    This helper is deliberately execution-only.  The production classifier, its
    topology/capture logic, and its returned intervals are unchanged.  The worker
    clone prevents per-ray telemetry/state mutations from racing with other lanes.
    """
    idir,u,beta,rmax,geom,endpoint_result,frontier_current,A,backend,mol,triangles,local_open_authority,local_exact_repair,local_tail_probe_radius,side_witness_cache = job
    loc = _qtaim_clone_namespace(base_args)
    # Preserve the semantic identity of the lane being classified. The IAS/domain
    # authority reads _qtaim_current_ray_index to decide whether the current ray belongs
    # to the certified component-authority set. A worker clone that leaves the index at
    # its default -1 converts a valid fallback lane into a false
    # IAS_INTERSECTION_GEOMETRY_UNCERTIFIED failure.
    loc._qtaim_current_ray_index = int(idir)
    loc._qtaim_current_ray_frontier = bool(frontier_current)
    # R17: clone the exact current-ray local-open authority that the main production
    # loop installs immediately before calling the authoritative classifier. Without this
    # transport, a legitimate zero-hit natural-open ray loses its per-ray ownership
    # certificate inside the worker namespace and is rejected as missing IAS coverage.
    loc._qtaim_current_ray_local_open_authority = bool(local_open_authority)
    loc._qtaim_local_tail_exact_repair = bool(local_exact_repair)
    loc._qtaim_local_tail_probe_radius = (
        float(local_tail_probe_radius)
        if local_tail_probe_radius is not None and np.isfinite(float(local_tail_probe_radius))
        else None
    )
    # EXACT_REPAIR keeps the authoritative endpoint envelope, but it must NOT
    # force the expensive forensic transition oracle inside every production worker.
    # Production classification is fail-closed from the authoritative IAS geometry;
    # transition forensics are diagnostic/recovery work and remain controlled by the
    # caller's explicit qtaim_ray_crossing_forensics setting. This keeps the cold path
    # from launching RK45 + bisection once per exact-repair candidate.
    if bool(local_exact_repair):
        loc.qtaim_ray_endpoint_audit_authoritative = True
        # EXACT_REPAIR is a bounded recovery transaction. It may invoke the
        # existing 1-D topological boundary capture directly, without activating
        # the global forensic/RK45 machinery for ordinary rays.
        loc._qtaim_exact_repair_bounded_capture = bool(
            getattr(base_args,"qtaim_exact_repair_bounded_capture_enabled",True)
        )
        # SPINE FIX: the expensive scalar bisection is NOT
        # a production worker operation.  The existing vectorized transition batch
        # must populate the scientific cache first; the worker only consumes a verified
        # bracket and performs the already-supported final recheck.  A cache miss is
        # fail-closed rather than a hidden 18-28x scalar replay.
        loc._qtaim_exact_repair_require_cached_transition = bool(
            local_exact_repair and not bool(getattr(base_args,"_qtaim_allow_cold_exact_repair_fallback",False))
        )
        loc._qtaim_local_tail_endpoint_radius = loc._qtaim_local_tail_probe_radius
        loc.qtaim_ray_capture_enabled = True
        loc.qtaim_ray_crossing_forensics = bool(
            getattr(base_args, "qtaim_ray_crossing_forensics", False)
        )
    loc._qtaim_parallel_ray_worker = True
    old_tail = getattr(loc,"qtaim_ray_tail_check",False)
    loc.qtaim_ray_tail_check = bool(getattr(loc,"_qtaim_ray_local_tail_authority",False))
    t0=time.perf_counter()
    try:
        fn = classifier if classifier is not None else _qtaim_ray_segments_for_atom
        # an EXACT_REPAIR lane is certified at its
        # ray-local endpoint probe radius. Pass that same radius to the authoritative
        # classifier so its transition/capture high side, tolerance scaling and endpoint
        # cache key refer to the same physical coordinate. Global R_work remains only the
        # outer domain metadata. Ordinary/non-exact lanes keep the original rmax.
        _worker_rmax=float(rmax)
        if bool(local_exact_repair):
            try:
                if (local_tail_probe_radius is not None and
                    np.isfinite(float(local_tail_probe_radius)) and
                    float(local_tail_probe_radius)>float(beta)):
                    _worker_rmax=float(local_tail_probe_radius)
            except Exception:
                _worker_rmax=float(rmax)
        intervals,rec = fn(
            field,A,np.asarray(u,float),float(beta),float(_worker_rmax),triangles,mol,loc,
            force_promega=False,pair=None,backend=backend,
            precomputed_intersections=geom,endpoint_result=endpoint_result,side_witness_cache=side_witness_cache
        )
        if intervals is None and not bool(rec.get("hard_failure",False)):
            intervals,rec2 = fn(
                field,A,np.asarray(u,float),float(beta),float(_worker_rmax),triangles,mol,loc,
                force_promega=True,pair=None,backend=backend,
                precomputed_intersections=geom,endpoint_result=endpoint_result,side_witness_cache=side_witness_cache
            )
            rec2["escalated_from_proaim"] = True
            rec = rec2
        rec["local_tail_exact_repair"] = bool(local_exact_repair)
        rec["exact_repair"] = bool(local_exact_repair)
        return int(idir), intervals, rec, float(time.perf_counter()-t0)
    finally:
        loc.qtaim_ray_tail_check = old_tail


def _qtaim_parallel_authoritative_ray_fallbacks(field, A, dirs, beta, rmax,
                                                ray_geometry, endpoint_cache,
                                                frontier_indices,
                                                frontier_authority_allowed,
                                                backend, mol, triangles, args, *,
                                                classifier=None, eligible_ray_ids=None):
    """Execute only non-fast authoritative ray classifiers, preserving ray order.

    The serial code path is the reference execution.  Parallel mode changes
    only scheduling granularity: every lane uses a cloned namespace and the same
    _qtaim_ray_segments_for_atom authority, then results are reassembled by ray index.
    Per-ray local-open authority is transported with each job. Ready EXACT_REPAIR rays
    are also parallelized once their endpoint evidence is materialized; the worker receives
    the exact endpoint label/trace and probe radius, so no ownership rule changes.
    """
    result = {}
    runtime = {
        "schema":"qtaim-ray-authority-parallel-v1",
        "enabled":bool(getattr(args,"qtaim_ray_parallel_fallback_enabled",True)),
        "candidate_count":0,
        "parallelized_count":0,
        "workers":0,
        "worker_source":"NOT_SELECTED",
        "wall_seconds":0.0,
        "lane_seconds":0.0,
        "schedule":"SERIAL_NOT_NEEDED",
        "max_rays":int(getattr(args,"qtaim_ray_parallel_fallback_max_rays",64)),
        "fallback_reason_counts":{},
        "deferred_exact_repair_count":0,
        "exact_repair_candidate_count":0,
        "exact_repair_parallelized_count":0,
        "exact_repair_transition_batch_requested":0,
        "exact_repair_transition_batch_batched":0,
        "exact_repair_transition_cache_hits":0,
        "exact_repair_transition_cache_misses":0,
        "exact_repair_transition_scalar_verification_failures":0,
        "exact_repair_transition_batch_wall_seconds":0.0,
        "exact_repair_transition_batch_policy":"NOT_SELECTED",
        "exact_repair_transition_batch_skip_reason":None,
        "candidate_zero_hit_count":0,
        "candidate_nonzero_hit_count":0,
        "candidate_local_open_authority_count":0,
        "multihit_side_witness_batch_points":0,
        "multihit_side_witness_batch_wall_seconds":0.0,
    }
    if bool(getattr(args,"_qtaim_ray_classification_cache_active",False)):
        runtime["schedule"] = "CACHE_ACTIVE"
        args._qtaim_ray_parallel_fallback_runtime = runtime
        return result

    jobs=[]
    exact_repair_requests=[]
    # R6 ROOT FIX: when the verified vectorized transition batch is enabled, production
    # workers are cache consumers only. A batch cache miss must fail fast rather than
    # silently launching the old scalar bisection fallback (the observed ~65 s/lane
    # tail). Cold scalar recovery remains available only when the batch feature is
    # explicitly disabled or the caller is running an explicit forensic path.
    batch_transition_enabled=bool(
        getattr(args,"qtaim_exact_repair_transition_batch_enabled",False)
    )
    _explicit_forensic_cold_path=bool(
        str(getattr(args,"qtaim_execution_profile","production")).lower().strip()=="forensic"
        or bool(getattr(args,"_qtaim_forensic_mode",False))
    )
    args._qtaim_allow_cold_exact_repair_fallback = bool(
        (not batch_transition_enabled)
        and (
            getattr(args,"_qtaim_recovery_subset_mode",False)
            or getattr(args,"_qtaim_targeted_ray_manifest_only",False)
        )
    ) or _explicit_forensic_cold_path
    eligible_set = (
        None if eligible_ray_ids is None
        else {int(x) for x in eligible_ray_ids}
    )
    for idir,u in enumerate(dirs):
        if eligible_set is not None and int(idir) not in eligible_set:
            continue
        geom=ray_geometry[idir]
        endpoint_result=endpoint_cache.get(int(idir))
        frontier_current=bool(frontier_authority_allowed and int(idir) in frontier_indices)
        _geom_hit_count = -1 if geom is None else int(len(np.asarray(geom[0]).ravel()))
        _coverage_atom=dict(getattr(args,"_qtaim_current_atom_ias_coverage",{}) or {})
        _finite_cap_covered=bool(_coverage_atom.get("finite_cap_covered",False))
        _configured_open=bool(mol is not None and _qtaim_ias_small_system_open_ray_mode(args,mol))
        _component_good=set(getattr(args,"_qtaim_natural_open_ray_component_good_set",frozenset()) or frozenset())
        _local_open_cert=int(idir) in _component_good
        _natural_ray_authority=int(idir) in _component_good
        try:
            _ias_extent_sched=float(_coverage_atom.get("represented_radius",0.0))
            _natural_finite_crossing=bool(
                _natural_ray_authority
                and _geom_hit_count>1
                and _qtaim_natural_envelope_crossing_authority(
                    True,np.asarray(geom[0],float).ravel(),_ias_extent_sched,
                    max(1.0e-8,10.0*float(getattr(args,"qtaim_ray_intersection_tol",1.0e-8)))
                )
            )
        except Exception:
            _natural_finite_crossing=False
        _zero_hit_authorized=bool(_finite_cap_covered or _configured_open or _local_open_cert or _natural_ray_authority)
        exact_repair_ids=set(getattr(args,"_qtaim_local_tail_exact_repair_ids",frozenset()) or frozenset())
        exact_repair_ready=set(getattr(args,"_qtaim_local_tail_endpoint_ready_ids",frozenset()) or frozenset())
        exact_repair_current=bool(int(idir) in exact_repair_ids and int(idir) in exact_repair_ready)
        exact_endpoint_payload_by_ray=getattr(args,"_qtaim_local_tail_endpoint_payload_by_ray",{}) or {}
        exact_probe_radius=None
        if exact_repair_current:
            _payload=exact_endpoint_payload_by_ray.get(int(idir))
            if isinstance(_payload,(tuple,list)) and len(_payload)>=3:
                endpoint_result=(int(_payload[0]),dict(_payload[1]))
                try:
                    exact_probe_radius=float(_payload[2])
                except Exception:
                    exact_probe_radius=None
            else:
                # A ready EXACT_REPAIR ID without concrete endpoint evidence must never
                # be silently promoted. Leave it as an ordinary fallback candidate.
                exact_repair_current=False
        if exact_repair_current:
            # the foreign endpoint evidence is certified at
            # exact_probe_radius. Use that ray-local radius as the transition high side;
            # global R_work is retained only as domain metadata and is never substituted
            # for the endpoint coordinate used by the transition verifier.
            _endpoint_status=str(endpoint_result[1].get("status","")).upper() if isinstance(endpoint_result[1],dict) else ""
            _probe_hi_ok=bool(
                exact_probe_radius is not None
                and np.isfinite(float(exact_probe_radius))
                and float(exact_probe_radius)>float(beta)
                and float(exact_probe_radius)<=float(rmax)+1.0e-10
                and int(endpoint_result[0])>=0
                and int(endpoint_result[0])!=int(A)
                and _endpoint_status in {"NUCLEAR","SEED_CAPTURE"}
            )
            if not _probe_hi_ok:
                exact_repair_current=False
            else:
                exact_repair_requests.append({
                    "ray_index":int(idir),
                    "atom":int(A),
                    "direction":np.asarray(u,float).copy(),
                    "beta":float(beta),
                    "rmax":float(exact_probe_radius),
                    "work_rmax":float(rmax),
                    "endpoint_label":int(endpoint_result[0]),
                    "endpoint_trace":dict(endpoint_result[1]) if isinstance(endpoint_result[1],dict) else {},
                    "endpoint_status":str(endpoint_result[1].get("status","")) if isinstance(endpoint_result[1],dict) else "",
                    "endpoint_radius":float(exact_probe_radius),
                    "transition_scope":"ZERO_HIT" if _geom_hit_count==0 else "POST_IAS_TERMINAL",
                    "ias_hit_count":int(max(_geom_hit_count,0)),
                })
        fast_geom=_qtaim_ray_fast_geometry_eligible(
            geom,endpoint_result,args,
            mol=mol,ray_index=int(idir),
            frontier_authority_current=frontier_current,
            local_exact_repair=exact_repair_current,
            zero_hit_authorized=_zero_hit_authorized,
            finite_cap_covered=_finite_cap_covered,
            natural_finite_crossing_authority=_natural_finite_crossing,
            backend=backend,
        )
        if not fast_geom:
            if _geom_hit_count==0:
                runtime["candidate_zero_hit_count"] += 1
            else:
                runtime["candidate_nonzero_hit_count"] += 1
            if _zero_hit_authorized:
                runtime["candidate_local_open_authority_count"] += 1
            if exact_repair_current:
                runtime["exact_repair_candidate_count"] += 1
            jobs.append((
                int(idir), np.asarray(u,float).copy(), float(beta), float(rmax),
                geom, endpoint_result, frontier_current, int(A), backend, mol, triangles,
                bool(_zero_hit_authorized), bool(exact_repair_current), exact_probe_radius, {}
            ))
    # R36 ROOT PERFORMANCE FIX: execute the exact same scalar RK45 side-label
    # evaluations required by the rare multi-hit IAS/Proaim state machine through the
    # existing authoritative TRACE_RK45_BATCH kernel. This is a scheduling-only change:
    # probe coordinates, labels, witness acceptance rules, interval construction, and
    # scalar witness fallback remain unchanged.
    _side_points=[]
    _side_point_keys=[]
    _side_point_meta={}
    multihit_candidate_rays=0
    for job in jobs:
        idir,u0,beta0,rmax0,geom0,endpoint0,frontier0,A0,backend0,mol0,triangles0,loa0,ler0,probe0,_cache0 = job
        gts=np.asarray(geom0[0],float).ravel() if geom0 is not None else np.empty(0,float)
        if len(gts)<=1 or not bool(getattr(args,"qtaim_ray_multihit_geometry_state_machine",True)):
            continue
        multihit_candidate_rays += 1
        O0=np.asarray(mol0.atom_coord(int(A0)),float); u0=np.asarray(u0,float)
        un0=float(np.linalg.norm(u0))
        if not np.isfinite(un0) or un0<=1e-15:
            continue
        u0=u0/un0
        tol0=_qtaim_ray_scale_tol(
            getattr(args,"qtaim_ray_intersection_tol",1e-8),
            getattr(args,"qtaim_ray_intersection_rel_tol",2e-10),
            max(float(beta0),float(rmax0))
        )
        for k,t0 in enumerate(gts):
            lb=float(beta0) if k==0 else float(gts[k-1])
            rb=float(rmax0) if k==len(gts)-1 else float(gts[k+1])
            delta=max(10.0*tol0,min(1.0e-4,0.20*max(min(float(t0)-lb,rb-float(t0)),10.0*tol0)))
            key=(int(idir),int(k))
            _side_points.extend([O0+(float(t0)-delta)*u0,O0+(float(t0)+delta)*u0])
            # R36.2: each crossing contributes TWO result slots (left/right).
            # Keep the key aligned one-to-one with the flattened point/result list;
            # the R36 implementation stored one key per crossing while consuming
            # results with a global even/odd index, which paired left/right labels
            # from different crossings and left half of the cache entries malformed.
            _side_point_keys.extend([key,key])
            _side_point_meta[key]=(float(t0),float(delta))
    _side_batch_t0=time.perf_counter()
    side_cache_by_ray={}
    if _side_points:
        try:
            _sr=_trace_rk45_batch(
                field,np.asarray(_side_points,float),mol.atom_coords(),args,
                attractor_radius=float(getattr(args,"attractor_radius",0.03)),
                max_arclength=float(getattr(args,"qtaim_ray_endpoint_trace_max_arc",64.0)),
                scalar_retry=bool(getattr(args,"qtaim_ray_endpoint_batch_scalar_fallback",True)),
            )
            if len(_sr)!=len(_side_points):
                raise RuntimeError(
                    f"multihit side-witness batch cardinality mismatch: points={len(_side_points)} results={len(_sr)}"
                )
            for idx,key in enumerate(_side_point_keys):
                rid,k=key
                entry=side_cache_by_ray.setdefault(int(rid),{}).setdefault(int(k),{})
                lab,tr=_qtaim_normalize_endpoint_result(_sr[idx])
                if idx % 2 == 0:
                    entry["lab_left"]=int(lab); entry["trace_left"]=dict(tr)
                else:
                    entry["lab_right"]=int(lab); entry["trace_right"]=dict(tr)
                    radius,delta=_side_point_meta[key]
                    entry.update({"crossing_index":int(k),"radius":float(radius),"probe_delta":float(delta)})
                    entry["side_transition"]=bool(
                        int(entry.get("lab_left",-1))>=0 and int(entry.get("lab_right",-1))>=0
                        and int(entry.get("lab_left"))!=int(entry.get("lab_right"))
                    )
            for i,job in enumerate(jobs):
                jobs[i]=job[:-1]+(dict(side_cache_by_ray.get(int(job[0]),{})),)
        except Exception as _side_exc:
            side_cache_by_ray={}
            for i,job in enumerate(jobs):
                jobs[i]=job[:-1]+({},)
            log(
                f"QTAIM multihit side-witness batch unavailable: {type(_side_exc).__name__}: {_side_exc}; scalar witness preserved",
                "WARN"
            )
    side_batch_wall=float(time.perf_counter()-_side_batch_t0)
    runtime["multihit_side_witness_batch_points"]=int(len(_side_points))
    runtime["multihit_side_witness_batch_wall_seconds"]=float(side_batch_wall)
    if _side_points:
        log(
            f"QTAIM MULTIHIT SIDE-WITNESS BATCH: rays={multihit_candidate_rays} points={len(_side_points)} "
            f"wall={side_batch_wall:.3f}s source=TRACE_RK45_BATCH deterministic=True fallback_scalar={not bool(side_cache_by_ray)}",
            "QTAIM" if side_cache_by_ray else "WARN"
        )

    # Production routing: the verified transition batch is enabled by default for
    # targeted ZERO_HIT exact-repair lanes. The existing THREAD_POOL_CHUNKED exact-repair worker
    # path is the production cold-path authority and must not wait on redundant precomputation.  Those lanes have a certified trust-sphere
    # low side and one bounded missing radial frontier.  POST_IAS_TERMINAL lanes are
    # intentionally excluded because their terminal segment is already certified by
    # IAS interval parity and must use the local post-IAS transaction instead.
    # The worker consumes the verified bracket from the process-local cache, so the
    # expensive scalar bisection is not repeated a second time.
    batch_requests=[r for r in exact_repair_requests if str(r.get("transition_scope"))=="ZERO_HIT"]
    if batch_transition_enabled and len(batch_requests) >= 1:
        _batch_t0=time.perf_counter()
        try:
            _tb_stats=_qtaim_exact_repair_transition_batch(field,batch_requests,mol,args)
        except Exception as _tb_exc:
            _tb_stats={
                "requested":len(exact_repair_requests),"cache_hits":0,"cache_misses":len(exact_repair_requests),
                "batched":0,"scalar_verification_failures":0,"wall_seconds":float(time.perf_counter()-_batch_t0),
                "exceptions":1
            }
            log(
                f"QTAIM EXACT-REPAIR transition batch accelerator unavailable: "
                f"{type(_tb_exc).__name__}: {_tb_exc}; scalar forensic fallback preserved",
                "WARN"
            )
        runtime["exact_repair_transition_batch_requested"] = int(_tb_stats.get("requested",0))
        runtime["exact_repair_transition_batch_batched"] = int(_tb_stats.get("batched",0))
        runtime["exact_repair_transition_cache_hits"] = int(_tb_stats.get("cache_hits",0))
        runtime["exact_repair_transition_cache_misses"] = int(_tb_stats.get("cache_misses",0))
        runtime["exact_repair_transition_scalar_verification_failures"] = int(_tb_stats.get("scalar_verification_failures",0))
        runtime["exact_repair_transition_batch_wall_seconds"] = float(_tb_stats.get("wall_seconds",time.perf_counter()-_batch_t0))
        runtime["exact_repair_transition_batch_policy"]="ENABLED_ZERO_HIT_ONLY_PRODUCTION_FASTPATH"
        log(
            f"QTAIM EXACT-REPAIR transition batch: requested={runtime['exact_repair_transition_batch_requested']} "
            f"batched={runtime['exact_repair_transition_batch_batched']} "
            f"cache_hits={runtime['exact_repair_transition_cache_hits']} "
            f"cache_misses={runtime['exact_repair_transition_cache_misses']} "
            f"scalar_verify_failures={runtime['exact_repair_transition_scalar_verification_failures']} "
            f"wall={runtime['exact_repair_transition_batch_wall_seconds']:.3f}s "
            f"policy=ENABLED_ZERO_HIT_ONLY_PRODUCTION_FASTPATH",
            "QTAIM"
        )
    else:
        runtime["exact_repair_transition_batch_policy"]=(
            "DISABLED_COLD_PATH_DEFAULT" if not batch_transition_enabled else "SKIPPED_ZERO_HIT_REQUESTS_LT_2"
        )
        runtime["exact_repair_transition_batch_skip_reason"]=(
            "PRODUCTION_DEFAULT_FALSE" if not batch_transition_enabled else "ZERO_HIT_BATCH_REQUEST_COUNT_LT_2"
        )
        if exact_repair_requests:
            log(
                f"QTAIM EXACT-REPAIR transition batch: requested={len(batch_requests)} total_exact={len(exact_repair_requests)} "
                f"batched=0 cache_hits=0 cache_misses=0 scalar_verify_failures=0 wall=0.000s "
                f"policy={runtime['exact_repair_transition_batch_policy']} "
                f"reason={runtime['exact_repair_transition_batch_skip_reason']}",
                "QTAIM"
            )

    # Seam-zone rays are classified by gradient-path label bisection.  Their labels are
    # discovered in lock-step batches (vectorized RK45) before the regular execution, so
    # the classifier below reads them from the label table instead of tracing one path
    # at a time.
    if bool(getattr(args,"qtaim_ray_seam_label_routing",True)):
        _seam_jobs=[j for j in jobs if _qtaim_ray_hits_seam_zone(j[4],j[8])]
        if _seam_jobs:
            try:
                _qtaim_seam_label_oracle_prepass(field,_seam_jobs,mol,args,classifier,A)
            except Exception as _seam_exc:
                log(f"QTAIM seam label oracle A{int(A)+1} unavailable: {type(_seam_exc).__name__}: {_seam_exc}; "
                    "labels traced on demand","WARN")
    runtime["candidate_count"] = int(len(jobs))
    if len(jobs) < 2:
        runtime["schedule"]="SERIAL_FEW_OR_NONE"
        args._qtaim_ray_parallel_fallback_runtime = runtime
        return result
    max_rays=max(1,int(getattr(args,"qtaim_ray_parallel_fallback_max_rays",64)))
    configured_workers=int(getattr(args,"qtaim_ray_parallel_fallback_workers",0))
    if configured_workers>0:
        workers=configured_workers
        worker_source="EXPLICIT"
    else:
        workers=_qtaim_auto_workers(args,len(jobs),stage="problem-atom-recovery")
        worker_source="AUTO_GLOBAL_QTAIM_BUDGET"
    workers=min(max(1,int(workers)),len(jobs),max(1,int(os.cpu_count() or 1)))
    parallel_ok=(
        runtime["enabled"] and
        len(jobs)>1 and
        workers>=2
    )
    t0=time.perf_counter()
    outputs=[]
    if parallel_ok:
        runtime["schedule"]="THREAD_POOL_CHUNKED"
        runtime["workers"]=int(workers)
        runtime["worker_source"]=worker_source
        chunk_count=0
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix=f"qtaim-ray-A{A+1}") as ex:
            for chunk_start in range(0,len(jobs),max_rays):
                chunk=jobs[chunk_start:chunk_start+max_rays]
                futures=[
                    ex.submit(_qtaim_authoritative_ray_fallback_one, job, field, args, classifier)
                    for job in chunk
                ]
                for fut in futures:
                    outputs.append(fut.result())
                chunk_count += 1
        runtime["parallelized_count"]=int(len(outputs))
        runtime["chunk_count"]=int(chunk_count)
    else:
        runtime["schedule"]="SERIAL_DISABLED"
        for job in jobs:
            outputs.append(_qtaim_authoritative_ray_fallback_one(job,field,args,classifier))
        runtime["chunk_count"]=0
    runtime["wall_seconds"]=float(time.perf_counter()-t0)
    runtime["lane_seconds"]=float(sum(float(x[3]) for x in outputs))
    runtime["exact_repair_parallelized_count"]=int(
        sum(bool((x[2] or {}).get("local_tail_exact_repair",False) or (x[2] or {}).get("exact_repair",False))
            for x in outputs)
    )
    lane_times=np.asarray([float(x[3]) for x in outputs],float) if outputs else np.empty(0,float)
    runtime["lane_p50_seconds"]=float(np.percentile(lane_times,50)) if len(lane_times) else 0.0
    runtime["lane_p95_seconds"]=float(np.percentile(lane_times,95)) if len(lane_times) else 0.0
    runtime["deterministic_order"]=True
    for idir,intervals,rec,lane_wall in sorted(outputs,key=lambda x:int(x[0])):
        result[int(idir)] = (intervals,rec,float(lane_wall))
        _reason=str(rec.get("reason") or rec.get("failure_class") or "UNKNOWN")
        runtime["fallback_reason_counts"][_reason]=runtime["fallback_reason_counts"].get(_reason,0)+1
    args._qtaim_ray_parallel_fallback_runtime=runtime
    return result


def _qtaim_compact_open_ray_cellular_challenge(label, atom):
    """Interpret an existing cellular endpoint result as a conservative challenge.

    The cellular/off-grid machinery is intentionally NOT a production basin authority.
    A resolved endpoint equal to the launching atom is only a no-contradiction witness;
    a resolved endpoint in another atom is strong local evidence that the finite IAS has
    missed a transition and therefore authorizes an exact existing endpoint/transition
    recovery. Unresolved endpoints do not alter the legacy open-ray decision.
    """
    try:
        lab=int(label)
    except Exception:
        return {"decision":"NO_EVIDENCE","endpoint_atom":None,"reason":"NONINTEGER_LABEL"}
    A=int(atom)
    if lab < 0:
        return {"decision":"NO_EVIDENCE","endpoint_atom":None,"reason":"UNRESOLVED"}
    if lab == A:
        return {"decision":"KEEP_GEOMETRIC_OPEN","endpoint_atom":lab,"reason":"CELLULAR_NO_CONTRADICTION"}
    return {"decision":"EXACT_REPAIR","endpoint_atom":lab,"reason":"CELLULAR_ENDPOINT_DIFFERENT_ATOM"}


def _qtaim_ias_natural_open_path_family_certificate(mesh, cert, small_open):
    """Certify that an IAS path family reached its natural density-envelope end.

    This certificate describes the *IAS geometry representation itself*; it must not
    depend on whether the owning molecule is allowed to use compact open-ray
    quadrature.  The latter is a separate ray-domain authorization contract.

    Persisted booleans are advisory metadata.  The acceptance predicate is rebuilt
    from the final family cardinality, termination histogram and path-length guard.
    """
    m=mesh if isinstance(mesh,dict) else {}
    c=cert if isinstance(cert,dict) else {}
    expected=int(c.get("family_expected",m.get("angular_points",0) or 0))
    returned=int(c.get("family_returned",m.get("angular_points",0) or 0))
    records=int(m.get("path_records_count",-1))
    invalid=int(m.get("path_invalid_lanes",-1))
    min_len=int(m.get("path_length_min",-1))
    _mesh_counts=dict(m.get("path_termination_counts",{}) or {})
    _cert_counts=dict(c.get("termination_counts",{}) or {})
    counts=_mesh_counts if _mesh_counts else _cert_counts
    counts_consistent=bool(
        (not _mesh_counts) or (not _cert_counts) or _mesh_counts==_cert_counts
    )
    natural_terms={
        "INTEGRATION_RADIUS","TAIL_GRADIENT_STOP","TAIL_DIRECTION_HANDOFF",
        "RHO_ENVELOPE","GRADIENT_FLOOR","CCP_TERMINAL"
    }
    try:
        total=int(sum(int(v) for v in counts.values()))
        natural=int(sum(int(v) for k,v in counts.items() if str(k) in natural_terms))
    except Exception:
        total=-1; natural=-1
    all_natural=bool(
        counts_consistent and expected>0 and expected==returned==records
        and total==returned and natural==returned
        and invalid==0 and min_len>=2
    )
    return {
        "schema":"qtaim-ias-natural-open-family-certificate-v2",
        "small_open_mode":bool(small_open),
        "source_certificate_pass":bool(c.get("PASS",False)),
        "expected_paths":expected,"returned_paths":returned,
        "path_records_count":records,"path_invalid_lanes":invalid,
        "path_length_min":min_len,
        "termination_counts":counts,
        "termination_count_sources_consistent":counts_consistent,
        "all_terminations_natural":all_natural,
        # Geometry certificate: natural-envelope completion is independent of
        # compact-diatomic open-ray authorization.  `small_open_mode` is retained
        # only as provenance for the downstream ray-domain policy.
        "PASS":bool(bool(c.get("PASS",False)) and all_natural),
    }


def _ias_build_bcp_triangle_connectivity(ntheta,nlev,periodic_closed=True,cut_edge_index=None):
    """Vectorized BCP fan+ring connectivity preserving the legacy triangle order."""
    ntheta=max(0,int(ntheta)); nlev=max(0,int(nlev))
    edges=np.asarray(
        _ias_ring_edge_indices(ntheta,bool(periodic_closed),cut_edge_index),
        dtype=np.int32
    )
    if len(edges)==0 or nlev<1:
        return np.empty((0,3),np.int32)
    nxt=(edges+1)%max(ntheta,1)
    fan=np.column_stack((
        np.zeros(len(edges),np.int32),
        1+nxt,
        1+edges,
    ))
    if nlev==1:
        return fan.astype(np.int32,copy=False)
    lev=np.arange(nlev-1,dtype=np.int32)[:,None]
    a=1+lev*ntheta+edges[None,:]
    b=1+lev*ntheta+nxt[None,:]
    c=1+(lev+1)*ntheta+nxt[None,:]
    d=1+(lev+1)*ntheta+edges[None,:]
    s1=np.stack((a,b,c),axis=2)
    s2=np.stack((a,c,d),axis=2)
    side=np.stack((s1,s2),axis=2).reshape(-1,3)
    return np.vstack((fan,side)).astype(np.int32,copy=False)


def _qtaim_ias_frontier_contract_hardening_selftest(strict=True):
    """Regression for lost IAS domain target and stale natural-open metadata."""
    try:
        class DummyArgs:
            _qtaim_state_dir="/tmp/qtaim_nonexistent_contract_test"
        args=DummyArgs()
        mesh={
            "angular_points":166,
            "path_records_count":166,
            "path_invalid_lanes":0,
            "path_length_min":8,
            "path_termination_counts":{"RHO_ENVELOPE":166},
            "ias_domain_contract":{
                "schema":"qtaim-authoritative-domain-contract-v5",
                "R_IAS_target":14.81265010542734,
                "R_work":13.0,
            },
        }
        cert={"PASS":True,"family_expected":166,"family_returned":166,"target_radius":np.nan}
        ns_before=dict(vars(args)) if hasattr(args,"__dict__") else {}
        resolved,source=_qtaim_resolve_ias_domain_contract_for_ray_stage(
            args,[mesh],state_dir=args._qtaim_state_dir
        )
        natural=_qtaim_ias_natural_open_path_family_certificate(mesh,cert,True)
        negative_mesh=dict(mesh)
        negative_mesh["path_termination_counts"]={"UNKNOWN":166}
        negative=_qtaim_ias_natural_open_path_family_certificate(negative_mesh,cert,True)
        missing_mesh={"angular_points":166}
        missing=_qtaim_ias_natural_open_path_family_certificate(missing_mesh,cert,True)
        hetero_mesh=dict(mesh)
        hetero_mesh["ias_domain_contract"]=dict(mesh["ias_domain_contract"],R_IAS_target=15.0)
        hetero=False
        try:
            _qtaim_resolve_ias_domain_contract_for_ray_stage(args,[mesh,hetero_mesh],state_dir=args._qtaim_state_dir)
        except RuntimeError:
            hetero=True
        stale=DummyArgs()
        stale.qtaim_ray_domain_auto_select=True
        stale.qtaim_ias_initial_target_radius=3.5
        stale_rejected=False
        try:
            _qtaim_resolve_ias_domain_contract_for_ray_stage(stale,[],state_dir=args._qtaim_state_dir)
        except RuntimeError:
            stale_rejected=True
        checks={
            "mesh_contract_recovered":bool(source=="mesh_contract"),
            "R_IAS_target_preserved":bool(np.isclose(float(resolved["R_IAS_target"]),14.81265010542734,rtol=0,atol=1e-12)),
            "natural_open_reconstructed":bool(natural["PASS"]),
            "stale_boolean_cannot_force_pass":bool(not negative["PASS"]),
            "missing_accounting_fails_closed":bool(not missing["PASS"]),
            "heterogeneous_mesh_contract_fails_closed":bool(hetero),
            "stale_auto_target_without_geometry_rejected":bool(stale_rejected),
            "no_argument_mutation":bool(
                (not hasattr(args,"_qtaim_mol_coords"))
                and dict(vars(args))==ns_before
            ),
        }
        failures=[k for k,v in checks.items() if not v]
        out={"schema":"qtaim-ias-frontier-contract-hardening-v1",
             "status":"PASS" if not failures else "FAIL",
             "checks":checks,
             "resolved_source":source,
             "resolved_R_IAS_target":resolved.get("R_IAS_target"),
             "natural":natural,
             "negative":negative,
             "failures":failures}
    except Exception as exc:
        out={"schema":"qtaim-ias-frontier-contract-hardening-v1",
             "status":"FAIL","checks":{},
             "failures":[f"exception:{type(exc).__name__}:{exc}"]}
    if strict and out["status"]!="PASS":
        raise RuntimeError(f"IAS frontier contract hardening self-test failed: {out}")
    return out


def _qtaim_ias_mesh_kernel_optimization_selftest(strict=True):
    """Regression for exact legacy geometry while removing Python mesh hot loops."""
    try:
        rng=np.random.default_rng(115375)
        checks={}
        V=rng.normal(size=(1+5*9,3))
        ntheta=9; nlev=5
        for periodic,cut in ((True,None),(False,3)):
            old=[]
            edges=_ias_ring_edge_indices(ntheta,periodic,cut)
            for jj in edges:
                old.append((0,1+(jj+1)%ntheta,1+jj))
            for lev in range(nlev-1):
                b0=1+lev*ntheta; b1=1+(lev+1)*ntheta
                for jj in edges:
                    a=b0+jj; b=b0+(jj+1)%ntheta; c=b1+(jj+1)%ntheta; d=b1+jj
                    old.extend(((a,b,c),(a,c,d)))
            old=np.asarray(old,np.int32)
            new=_ias_build_bcp_triangle_connectivity(ntheta,nlev,periodic,cut)
            checks[f"connectivity_exact_{periodic}_{cut}"]=bool(np.array_equal(old,new))
        Vsmall=np.asarray([[0.,0.,0.],[1.,0.,0.],[1.,1.,0.],[0.,1.,0.],[.5,.5,1.]],float)
        Tsmall=np.asarray([[0,1,4],[1,2,4],[2,3,4],[3,0,4]],np.int32)
        fast=_mesh_vertex_normals({"vertices":Vsmall,"triangles":Tsmall})
        slow=np.zeros_like(Vsmall)
        for t in Tsmall:
            cr=np.cross(Vsmall[t[1]]-Vsmall[t[0]],Vsmall[t[2]]-Vsmall[t[0]])
            cn=np.linalg.norm(cr)
            if cn>1e-15:
                fn=cr/cn
                for ii in t: slow[ii]+=fn
        nrm=np.linalg.norm(slow,axis=1); g=nrm>1e-15; slow[g]/=nrm[g,None]
        checks["vertex_normals_exact"]=bool(np.array_equal(fast,slow))
        failures=[k for k,v in checks.items() if not v]
        out={"schema":"qtaim-ias-mesh-kernel-optimization-v1",
             "status":"PASS" if not failures else "FAIL",
             "checks":checks,"failures":failures}
    except Exception as exc:
        out={"schema":"qtaim-ias-mesh-kernel-optimization-v1",
             "status":"FAIL","checks":{},
             "failures":[f"exception:{type(exc).__name__}:{exc}"]}
    if strict and out["status"]!="PASS":
        raise RuntimeError(f"IAS mesh-kernel optimization self-test failed: {out}")
    return out


def _qtaim_zero_hit_batched_tail_witness(field, mol, args, atom_index, directions, beta, rwork,
                                         ias_extent, state_fp, mesh_fp, cache_root):
    """Classify zero-IAS-hit ray endpoints in batched cellular/off-grid passes.

    This is deliberately a *routing witness*, not an IAS reconstruction. The first pass
    uses the existing cheap cellular near-grid/Dcomp consensus at R_work. Only the unresolved
    subset is escalated, once, through the existing batched authoritative RK45 endpoint
    classifier. Same-atom endpoints authorize the open interval; another-atom endpoints
    become concrete recovery evidence; unresolved endpoints remain fail-closed. No per-ray
    3-point ODE sweep is introduced and no IAS boundary is fabricated.
    """
    dirs=np.asarray(directions,float)
    if dirs.ndim!=2 or dirs.shape[1]!=3:
        raise ValueError("zero-hit tail witness requires (N,3) directions")
    O=np.asarray(mol.atom_coord(int(atom_index)),float)
    r=float(rwork)
    if not np.isfinite(r) or r<=float(beta):
        return {}, {"schema":"qtaim-zero-hit-batched-tail-v1","status":"SKIPPED_BAD_RADIUS"}
    zero_ids=[]
    # The caller supplies only zero-hit directions in the normal path; keep the helper
    # defensive so it cannot silently classify a nonzero-crossing ray.
    for i,d in enumerate(dirs):
        if np.all(np.isfinite(d)) and np.linalg.norm(d)>0:
            zero_ids.append(int(i))
    if not zero_ids:
        return {}, {"schema":"qtaim-zero-hit-batched-tail-v1","status":"EMPTY"}

    def _points_for(radius, ids):
        return np.asarray([O+float(radius)*dirs[i] for i in ids],float)

    def _cache_key(radius, ids):
        return _qtaim_cache_hash({
            "schema":"qtaim-zero-hit-endpoint-v1",
            "state_fp":str(state_fp),"mesh_fp":str(mesh_fp),"atom":int(atom_index),
            "radius":float(radius),"beta":float(beta),"ids":list(map(int,ids)),
            "dirs_hash":_qtaim_cache_array_hash(dirs[np.asarray(ids,dtype=np.int64)])
        })

    def _classify(radius, ids, *, authoritative):
        if not ids: return [], np.zeros(0,dtype=bool), {"status":"EMPTY"}
        pts=_points_for(radius,ids)
        key=_cache_key(radius,ids)
        # Reuse the existing endpoint cache format. The cache is keyed by exact point set,
        # density state and mesh state, so another molecule/stage cannot cross-contaminate it.
        cached=_qtaim_cached_endpoint_load(args,cache_root,key,len(ids)) if cache_root is not None else None
        if cached is not None:
            return cached, np.asarray([r0 is not None and int(r0[0])>=0 for r0 in cached],bool), {"status":"CACHE_HIT","cached":True,"radius":float(radius)}
        res,mask=_qtaim_ray_cellular_capture_batch(field,pts,mol,args,authoritative_fallback=bool(authoritative))
        res=list(res)
        if cache_root is not None and len(res)==len(ids):
            _qtaim_cached_endpoint_save(args,cache_root,key,res)
        return res,np.asarray(mask,bool),{"status":"COMPUTED","cached":False,"radius":float(radius),"authoritative":bool(authoritative)}

    t0=time.perf_counter()
    out={}; evidence={"schema":"qtaim-zero-hit-batched-tail-v1","status":"COMPLETED",
                      "atom":int(atom_index),"rwork":float(r),"ias_extent":float(ias_extent),
                      "input":int(len(zero_ids)),"same_atom":0,"different_atom":0,"unresolved":0,
                      "neargrid_resolved":0,"dcomp_resolved":0,"midpoint_recovery":False}
    # Primary one-point endpoint: cheap batched near-grid first, then one batched DComp fallback.
    r1,mask1,meta1=_classify(r,zero_ids,authoritative=False)
    unresolved=[]
    for k,rid in enumerate(zero_ids):
        if k>=len(r1): unresolved.append(rid); continue
        lab,rec=r1[k]
        if not bool(mask1[k]) or int(lab)<0:
            unresolved.append(rid); continue
        lab=int(lab); out[rid]={"label":lab,"radius":float(r),"record":dict(rec),"source":meta1.get("status")}
        evidence["neargrid_resolved"]+=1
        if lab==int(atom_index): evidence["same_atom"]+=1
        else: evidence["different_atom"]+=1

    if unresolved:
        r2,mask2,meta2=_classify(r,unresolved,authoritative=True)
        still=[]
        for k,rid in enumerate(unresolved):
            if k>=len(r2) or not bool(mask2[k]) or int(r2[k][0])<0:
                still.append(rid); continue
            lab,rec=r2[k]; lab=int(lab)
            out[rid]={"label":lab,"radius":float(r),"record":dict(rec),"source":meta2.get("status")}
            evidence["dcomp_resolved"]+=1
            if lab==int(atom_index): evidence["same_atom"]+=1
            else: evidence["different_atom"]+=1
        unresolved=still

    # Only after a primary endpoint remains unresolved do we pay for a second sample. This
    # happens atom-locally and is intended for recovery, never as the default all-ray witness.
    midpoint_recovery=bool(getattr(args,"qtaim_ray_zero_hit_tail_midpoint_on_recovery",True)) and bool(unresolved)
    evidence["midpoint_recovery"]=midpoint_recovery
    if midpoint_recovery:
        rmid=max(float(beta)+1e-8, min(r, max(float(ias_extent)+0.5*(r-float(ias_extent)), float(beta)+1e-8)))
        r3,mask3,meta3=_classify(rmid,unresolved,authoritative=True)
        unresolved2=[]
        for k,rid in enumerate(unresolved):
            if k>=len(r3) or not bool(mask3[k]) or int(r3[k][0])<0:
                unresolved2.append(rid); continue
            lab,rec=r3[k]; lab=int(lab)
            # Preserve both samples. A different atom at either point is concrete evidence;
            # a same-atom midpoint plus unresolved R_work endpoint is NOT enough to authorize open.
            out[rid]={"label_mid":lab,"radius_mid":float(rmid),"record_mid":dict(rec),
                      "midpoint_only":True,"source":meta3.get("status")}
            if lab!=int(atom_index): evidence["different_atom"]+=1
            else: evidence["same_atom"]+=1
        unresolved=unresolved2

    evidence["unresolved"]=int(len(unresolved)); evidence["wall_seconds"]=float(time.perf_counter()-t0)
    evidence["resolved"]=int(len(zero_ids)-len(unresolved))
    evidence["R_WORK_same_atom_authorized"]=int(sum(1 for v in out.values() if int(v.get("label",-1))==int(atom_index)))
    evidence["different_atom_ids"]=[int(i) for i,v in out.items() if int(v.get("label",-1))>=0 and int(v.get("label",-1))!=int(atom_index)]
    return out,evidence


QTAIM_CP_TOPOLOGY_CACHE_SCHEMA = "qtaim-cp-topology-cache-v1"
QTAIM_CP_SEARCH_CONTRACT_REVISION = "qtaim-cp-search-v2-staged-nuclear-pair-triad-quad"


def _qtaim_cp_topology_cache_key(args, mol):
    """Content-addressed CP topology cache; execution-only controls are excluded."""
    state_fp=str(getattr(args,"_qtaim_active_state_fp","") or "")
    if not state_fp:
        return None
    xyz=np.asarray(mol.atom_coords(),float)
    try:
        atomic_numbers=[int(mol.atom_charge(i)) for i in range(int(mol.natm))]
    except Exception:
        atomic_numbers=[]
    controls={
        "pair_distance":float(getattr(args,"cp_evidence_pair_distance",8.0)),
        "pair_line_points":int(getattr(args,"cp_evidence_pair_line_points",25)),
        "pair_seed_cap":int(getattr(args,"cp_evidence_pair_seed_cap",8)),
        "triad_seed_cap":int(getattr(args,"cp_evidence_triad_seed_cap",6)),
        "quad_seed_cap":int(getattr(args,"cp_evidence_quad_seed_cap",5)),
        "max_triads":int(getattr(args,"cp_evidence_max_triads",20000)),
        "max_quads":int(getattr(args,"cp_evidence_max_quads",20000)),
        "duplicate_tol":float(getattr(args,"cp_duplicate_tol",1e-4)),
    }
    return _qtaim_cache_hash({
        "schema":QTAIM_CP_TOPOLOGY_CACHE_SCHEMA,
        "contract_revision":QTAIM_CP_SEARCH_CONTRACT_REVISION,
        "density_contract":QTAIM_DENSITY_CONTRACT_REVISION,
        "state_fingerprint":state_fp,
        "natm":int(getattr(mol,"natm",0)),
        "atomic_numbers":atomic_numbers,
        "geometry_hash":_qtaim_cache_array_hash(xyz),
        "controls":controls,
    })


def _qtaim_cp_topology_cache_path(args, mol):
    """Path and key of the persistent CP-inventory cache."""
    key=_qtaim_cp_topology_cache_key(args,mol)
    root=_qtaim_persistent_cache_root(args,getattr(args,"_qtaim_state_dir",None))
    if key is None or root is None:
        return None,key
    d=Path(root)/"cp_topology"
    d.mkdir(parents=True,exist_ok=True)
    return d/f"{key}.json",key


def _qtaim_validate_cached_cp_inventory(payload, args, mol):
    """Fail-closed validation of persisted CP topology evidence."""
    try:
        if not isinstance(payload,dict) or payload.get("schema")!=QTAIM_CP_TOPOLOGY_CACHE_SCHEMA:
            return False,"SCHEMA"
        expected,key=_qtaim_cp_topology_cache_path(args,mol)
        if expected is None or key is None or payload.get("cache_key")!=key:
            return False,"KEY"
        if payload.get("contract_revision")!=QTAIM_CP_SEARCH_CONTRACT_REVISION:
            return False,"CONTRACT"
        if payload.get("density_contract")!=QTAIM_DENSITY_CONTRACT_REVISION:
            return False,"DENSITY_CONTRACT"
        if int(payload.get("natm",-1))!=int(mol.natm):
            return False,"NATM"
        if payload.get("geometry_hash")!=_qtaim_cache_array_hash(np.asarray(mol.atom_coords(),float)):
            return False,"GEOMETRY"
        cps=[CriticalPoint(**c) for c in list(payload.get("critical_points",[]) or [])]
        if not cps:
            return False,"EMPTY"
        for c in cps:
            pos=np.asarray(c.position,float); ev=np.asarray(c.eigenvalues,float); evec=np.asarray(c.eigenvectors,float)
            if (pos.shape!=(3,) or not np.all(np.isfinite(pos)) or not np.isfinite(float(c.rho)) or
                not np.isfinite(float(c.gradient_norm)) or not np.isfinite(float(c.laplacian)) or
                ev.shape!=(3,) or evec.shape!=(3,3) or not np.all(np.isfinite(ev)) or not np.all(np.isfinite(evec))):
                return False,"NONFINITE_CP"
        counts,ph=poincare_hopf(cps)
        if int(ph)!=int(payload.get("poincare_hopf",-999)):
            return False,"PH_MISMATCH"
        if int(ph)!=1:
            return False,"PH_NOT_CLOSED"
        if int(counts.get("NCP",0)) < int(mol.natm):
            return False,"MISSING_NACP"
        if int(counts.get("BCP",0))>0 and not isinstance(payload.get("bcp_connectivity",[]),list):
            return False,"CONNECTIVITY_RECORD_MISSING"
        if not bool(payload.get("connectivity_pass",False)):
            return False,"CONNECTIVITY_NOT_CERTIFIED"
        return True,cps
    except Exception as exc:
        return False,f"EXCEPTION:{type(exc).__name__}:{exc}"


def _qtaim_cp_topology_cache_load(args, mol):
    """Load and validate a cached CP inventory (positions are re-verified on the field)."""
    path,key=_qtaim_cp_topology_cache_path(args,mol)
    if path is None or not path.exists():
        return None,{"status":"MISS","reason":"ABSENT"}
    try:
        payload=json.loads(path.read_text(encoding="utf-8"))
        ok,detail=_qtaim_validate_cached_cp_inventory(payload,args,mol)
        if ok:
            return list(detail),{"status":"HIT","path":str(path),"cache_key":key,
                               "bcp_connectivity":list(payload.get("bcp_connectivity",[]) or [])}
        return None,{"status":"REJECT","path":str(path),"reason":str(detail)}
    except Exception as exc:
        return None,{"status":"REJECT","path":str(path),"reason":f"{type(exc).__name__}:{exc}"}


def _qtaim_cp_topology_cache_save(args, mol, cps, counts, ph, connectivity_ok, bcp_diag):
    """Save a CP inventory that satisfies Poincare-Hopf and BCP connectivity."""
    path,key=_qtaim_cp_topology_cache_path(args,mol)
    if path is None or key is None or int(ph)!=1 or not bool(connectivity_ok):
        return False
    payload={
        "schema":QTAIM_CP_TOPOLOGY_CACHE_SCHEMA,"cache_key":key,
        "contract_revision":QTAIM_CP_SEARCH_CONTRACT_REVISION,
        "density_contract":QTAIM_DENSITY_CONTRACT_REVISION,
        "state_fingerprint":str(getattr(args,"_qtaim_active_state_fp","")),
        "geometry_hash":_qtaim_cache_array_hash(np.asarray(mol.atom_coords(),float)),
        "natm":int(mol.natm),"poincare_hopf":int(ph),"counts":dict(counts),
        "connectivity_pass":True,"critical_points":[asdict(c) for c in cps],
        "bcp_connectivity":list(bcp_diag or []),
    }
    try:
        _atomic_write_json(path,payload)
        return True
    except Exception:
        return False


def _qtaim_shared_ias_tail_blocker(meta, mol):
    """Detect a shared ray-classification blocker before expensive Auto recovery."""
    try:
        natm=int(getattr(mol,"natm",0))
        if natm<=0:
            return {"blocked":False,"reason":"NO_ATOMS"}
        recs=list((meta or {}).get("atom_records",[]) or [])
        if len(recs)<natm:
            return {"blocked":False,"reason":"INCOMPLETE_ATOM_RECORDS"}
        total_hard=int((meta or {}).get("hard_failures",0) or 0)
        if total_hard<=0:
            return {"blocked":False,"reason":"NO_HARD_FAILURES"}
        direct=(int((meta or {}).get("mesh_misses",0) or 0),
                int((meta or {}).get("interval_contract_failures",0) or 0),
                int((meta or {}).get("endpoint_audit_parity_mismatches",0) or 0),
                int((meta or {}).get("endpoint_audit_unresolved_mismatches",0) or 0))
        if any(x>0 for x in direct):
            return {"blocked":False,"reason":"DIRECT_IAS_OR_ENDPOINT_EVIDENCE_PRESENT"}
        atom_blocked=[]; hard_by_atom=[]; unsupported=[]; hard_reason_counts_by_atom={}
        for rec in recs:
            try: A=int(rec.get("atom_index",rec.get("atom",-1)))
            except Exception: A=-1
            if not (0<=A<natm): continue
            hard=int(rec.get("hard_failures",0) or 0); hard_by_atom.append(hard)
            # IMPORTANT: problem_reason_counts is an aggregate diagnostic population and
            # may contain non-hard reasons (e.g. SINGLE_CROSSING_TOPOLOGICAL_FAST).
            # Never use it as a hard-failure reason histogram.  The authoritative hard
            # population is problem_ray_records_all, where each record carries hard_failure.
            hard_reason_counts={}
            for rr in list(rec.get("problem_ray_records_all",[]) or []):
                if not bool(rr.get("hard_failure",False)):
                    continue
                rr_reason=str(rr.get("reason") or rr.get("failure_class") or "UNKNOWN")
                hard_reason_counts[rr_reason]=hard_reason_counts.get(rr_reason,0)+1
            if not hard_reason_counts:
                # A legacy/compact atom record may omit the full forensic population.
                # In that case do not guess: fail closed and refuse the shared blocker.
                unsupported.append(A) if hard>0 else None
                continue
            bad={str(k) for k,v in hard_reason_counts.items() if int(v)>0}
            hard_reason_total=int(sum(hard_reason_counts.values()))
            hard_reason_counts_by_atom[str(A)]=dict(hard_reason_counts)
            if hard>0 and hard_reason_total==hard and bad=={"IAS_INTERSECTION_GEOMETRY_UNCERTIFIED"}:
                atom_blocked.append(A)
            elif hard>0:
                unsupported.append(A)
        if len(atom_blocked)!=natm or unsupported:
            return {"blocked":False,"reason":"NOT_SHARED_SINGLE_GEOMETRY_CLASS",
                    "atom_blocked":atom_blocked,"unsupported_reason_atoms":unsupported}
        if sum(hard_by_atom)!=total_hard:
            return {"blocked":False,"reason":"ATOM_HARD_COUNT_MISMATCH",
                    "sum_atom_hard":int(sum(hard_by_atom)),"global_hard":total_hard}
        return {"blocked":True,"reason":"SHARED_IAS_TAIL_CLASSIFICATION_BLOCKER",
                "natm":natm,"atoms":sorted(atom_blocked),"hard_failures":total_hard,
                "hard_reason_counts_by_atom":dict(hard_reason_counts_by_atom),
                "mesh_misses":direct[0],"interval_contract_failures":direct[1],
                "endpoint_audit_parity_mismatches":direct[2],
                "endpoint_audit_unresolved_mismatches":direct[3]}
    except Exception as exc:
        return {"blocked":False,"reason":f"DIAGNOSTIC_ERROR:{type(exc).__name__}"}

def _qtaim_shared_ias_tail_blocker_selftest(strict=True):
    """Unit test of the detection of an IAS tail blocker shared by several atoms."""
    try:
        class M: natm=2
        good={"hard_failures":4,"mesh_misses":0,"interval_contract_failures":0,
              "endpoint_audit_parity_mismatches":0,"endpoint_audit_unresolved_mismatches":0,
              "atom_records":[
                  {"atom_index":0,"hard_failures":2,
                   "problem_reason_counts":{"IAS_INTERSECTION_GEOMETRY_UNCERTIFIED":2,
                                            "SINGLE_CROSSING_TOPOLOGICAL_FAST":100},
                   "problem_ray_records_all":[
                       {"hard_failure":True,"reason":"IAS_INTERSECTION_GEOMETRY_UNCERTIFIED"},
                       {"hard_failure":True,"reason":"IAS_INTERSECTION_GEOMETRY_UNCERTIFIED"}]},
                  {"atom_index":1,"hard_failures":2,
                   "problem_reason_counts":{"IAS_INTERSECTION_GEOMETRY_UNCERTIFIED":2,
                                            "SINGLE_CROSSING_TOPOLOGICAL_FAST":100},
                   "problem_ray_records_all":[
                       {"hard_failure":True,"reason":"IAS_INTERSECTION_GEOMETRY_UNCERTIFIED"},
                       {"hard_failure":True,"reason":"IAS_INTERSECTION_GEOMETRY_UNCERTIFIED"}]}]}
        direct=dict(good,mesh_misses=1)
        mixed=dict(good,atom_records=[
            {"atom_index":0,"hard_failures":2,
             "problem_reason_counts":{"IAS_INTERSECTION_GEOMETRY_UNCERTIFIED":2},
             "problem_ray_records_all":[
                 {"hard_failure":True,"reason":"IAS_INTERSECTION_GEOMETRY_UNCERTIFIED"},
                 {"hard_failure":True,"reason":"IAS_INTERSECTION_GEOMETRY_UNCERTIFIED"}]},
            {"atom_index":1,"hard_failures":2,
             "problem_reason_counts":{"IAS_INTERSECTION_GEOMETRY_UNCERTIFIED":1,"OTHER":1},
             "problem_ray_records_all":[
                 {"hard_failure":True,"reason":"IAS_INTERSECTION_GEOMETRY_UNCERTIFIED"},
                 {"hard_failure":True,"reason":"OTHER"}]}])
        g=_qtaim_shared_ias_tail_blocker(good,M())
        d=_qtaim_shared_ias_tail_blocker(direct,M())
        m=_qtaim_shared_ias_tail_blocker(mixed,M())
        checks={"shared_signature_detected":bool(g.get("blocked")),
                "polluted_problem_reason_counts_ignored":bool(g.get("blocked")),
                "direct_evidence_does_not_block":not bool(d.get("blocked")),
                "mixed_reason_does_not_block":not bool(m.get("blocked")),
                "hard_count_preserved":int(g.get("hard_failures",-1))==4,
                "hard_reason_count_derived_from_hard_records":bool(
                    g.get("hard_reason_counts_by_atom") is not None)}
        failures=[k for k,v in checks.items() if not v]
        out={"schema":"qtaim-shared-ias-tail-blocker-v2","status":"PASS" if not failures else "FAIL",
             "checks":checks,"failures":failures,"witness":g}
    except Exception as exc:
        out={"schema":"qtaim-shared-ias-tail-blocker-v2","status":"FAIL","checks":{},
             "failures":[f"{type(exc).__name__}: {exc}"]}
    if strict and out["status"]!="PASS":
        raise RuntimeError(f"Shared IAS tail blocker self-test failed: {out}")
    return out


# POSIX workers inherit immutable scientific/geometry inputs through fork. The parent
# performs all persistent-cache writes and deterministic assembly of the raw inventories.
_QTAIM_RAY_GEOMETRY_PREFETCH_CONTEXT=None


def _qtaim_ray_geometry_process_worker(atom):
    """Worker task: intersect all rays of one atom with the IAS meshes.

    Runs in a forked process during the ray-geometry prefetch; the angular rule follows
    the number of BCPs of the atom; results go to the persistent geometry cache.
    """
    ctx=_QTAIM_RAY_GEOMETRY_PREFETCH_CONTEXT
    if not isinstance(ctx,dict):
        raise RuntimeError("ray-geometry process worker context is not initialized")
    A=int(atom); args=ctx["args"]; mol=ctx["mol"]; meshes=ctx["meshes"]
    state_fp=str(ctx["state_fp"]); mesh_fp=str(ctx["mesh_fp"]); cache_root=ctx["cache_root"]
    max_r_base=float(ctx["max_r_base"]); beta=float(ctx["beta_radii"][A]); fidelity=bool(ctx["fidelity"])
    loc=_qtaim_clone_namespace(args); loc._qtaim_parallel_ray_geometry_worker=True
    bcp_count=sum(1 for m in meshes if int(A) in tuple(map(int,m.get("pair",(-1,-1)))))
    rule,npoll,naz,_profile=_qtaim_aimall_observable_atom_angular_profile(A,bcp_count,loc)
    if fidelity and npoll is not None:
        angular_rule=str(rule); npolar=int(npoll); nazimuth=int(naz)
    else:
        angular_rule=str(getattr(args,"qtaim_ray_angular_rule","product_gl")).lower().strip()
        npolar=int(getattr(args,"qtaim_ray_npolar",30)); nazimuth=int(getattr(args,"qtaim_ray_nazimuth",60))
    dirs,weights=_qtaim_ray_angular_quadrature(npolar,nazimuth,rule=angular_rule)
    resolution={"npolar":npolar,"nazimuth":nazimuth,"angular_points":len(dirs),"angular_rule":angular_rule}
    backend=_qtaim_ray_backend_for_atom(meshes,A,loc,state_fp=state_fp,mesh_fp=mesh_fp)
    key=_qtaim_ray_geometry_cache_key(loc,state_fp,mesh_fp,A,np.asarray(dirs,float),beta,max_r_base,resolution,weights)
    loc._qtaim_current_ray_geometry_atom=A; loc._qtaim_current_ray_geometry_state_fp=state_fp
    loc._qtaim_current_ray_geometry_mesh_fp=mesh_fp; loc._qtaim_current_ray_geometry_beta=beta
    loc._qtaim_current_ray_geometry_outer_radius=max_r_base; loc._qtaim_current_ray_geometry_npolar=npolar; loc._qtaim_current_ray_geometry_nazimuth=nazimuth
    loc._qtaim_current_ray_geometry_dirs_hash=_qtaim_cache_array_hash(np.asarray(dirs,float))
    loc._qtaim_current_ray_angular_manifest=_qtaim_ray_angular_manifest(np.asarray(dirs,float),np.asarray(weights,float),rule=angular_rule,npolar=npolar,nazimuth=nazimuth)
    cached=_qtaim_cached_ray_geometry_load(loc,cache_root,key)
    if cached is not None and len(cached)==len(dirs):
        return {"atom":A,"status":"CACHE_HIT","rays":len(dirs),"cache_hit":True,"key":key,"angular_rule":angular_rule,"npolar":npolar,"nazimuth":nazimuth,"raw_hits":int(sum(len(x[0]) for x in cached)),"raw":None}
    O=np.asarray(mol.atom_coord(A),float); raw=[]; t0=time.perf_counter()
    # Geometry workers are deliberately single-threaded internally. The outer process
    # pool supplies parallelism across atoms; inherited BLAS/OpenMP pools must not
    # multiply that work by the parent thread count.
    _limiter=(_threadpool_limits(limits=1) if _threadpool_limits is not None else contextlib.nullcontext())
    with _limiter:
        for u in np.asarray(dirs,float):
            ts,hit=_qtaim_ray_hits_backend(O,np.asarray(u,float),backend,loc)
            raw.append((np.asarray(ts,float).copy(),np.asarray(hit,np.int32).copy()))
    return {"atom":A,"status":"PRECOMPUTED","rays":len(dirs),"cache_hit":False,"key":key,"angular_rule":angular_rule,"npolar":npolar,"nazimuth":nazimuth,
            "raw_hits":int(sum(len(x[0]) for x in raw)),"raw":raw,"ray_geometry_wall_seconds":float(time.perf_counter()-t0)}


def _qtaim_parallel_precompute_ray_geometry(field,mol,args,meshes,active_atoms,beta_radii,max_r_base,*,state_dir=None):
    """Precompute immutable atom-local IAS geometry without GIL serialization."""
    global _QTAIM_RAY_GEOMETRY_PREFETCH_CONTEXT
    atoms=tuple(sorted(int(a) for a in active_atoms))
    if not atoms:
        return {"schema":"qtaim-parallel-ray-geometry-precompute-v2","enabled":False,"status":"EMPTY","atoms":[],"records":[],"wall_seconds":0.0}
    parallel_enabled=bool(getattr(args,"qtaim_ray_geometry_parallel_enabled",True)) and len(atoms)>=2
    try: workers=int(getattr(args,"qtaim_ray_geometry_parallel_workers",0))
    except Exception: workers=0
    if workers<=0:
        try: workers=int(_qtaim_auto_workers(args,len(atoms),stage="ray-geometry-atoms"))
        except Exception: workers=1
    workers=max(1,min(workers,len(atoms),max(1,int(os.cpu_count() or 1))))
    if not parallel_enabled: workers=1
    state_fp=str(getattr(args,"_qtaim_active_state_fp","unknown-state")); mesh_fp=_qtaim_mesh_collection_fingerprint(meshes)
    cache_root=_qtaim_persistent_cache_root(args,state_dir); fidelity=bool(getattr(args,"qtaim_aimall_observable_fidelity",True))
    _QTAIM_RAY_GEOMETRY_PREFETCH_CONTEXT={"args":args,"mol":mol,"meshes":meshes,"state_fp":state_fp,"mesh_fp":mesh_fp,"cache_root":cache_root,"max_r_base":float(max_r_base),"beta_radii":np.asarray(beta_radii,float),"fidelity":fidelity}
    t0=time.perf_counter(); results={}; raw_by_atom={}; records=[]; schedule="SERIAL_ATOM_PRECOMPUTE"
    try:
        process_ok=False
        # a one-worker pool only duplicates the parent (a forked child of a
        # 4.8 GB cyclopropane parent was OOM-killed at 4.9 GB, then the parent).
        if parallel_enabled and int(workers)>=2:
            try:
                if (
                    os.name=="posix"
                    and "fork" in mp.get_all_start_methods()
                    and int(threading.active_count())==1
                ):
                    # The geometry worker intentionally uses fork to share the large,
                    # read-only IAS/BVH state without serializing ~10^6 mesh vertices.
                    # Forking is permitted only while the Python process is single-threaded.
                    # Native BLAS/OpenMP pools are temporarily constrained to one thread
                    # across pool construction so no multithreaded numerical region is forked.
                    _fork_limiter=(
                        _threadpool_limits(limits=1)
                        if _threadpool_limits is not None else contextlib.nullcontext()
                    )
                    # gc.freeze(): the children's cyclic GC would otherwise write to the
                    # header of every inherited container object (millions of mesh lists)
                    # and turn the copy-on-write share into a full private copy per worker.
                    gc.collect(); gc.freeze()
                    try:
                        with _fork_limiter:
                            with ProcessPoolExecutor(
                                max_workers=workers,
                                mp_context=mp.get_context("fork")
                            ) as ex:
                                futs={A:ex.submit(_qtaim_ray_geometry_process_worker,A) for A in atoms}
                                results={A:futs[A].result() for A in atoms}
                    finally:
                        gc.unfreeze()
                    process_ok=True; schedule="FORK_PROCESS_ATOM_PRECOMPUTE_SINGLE_THREAD_PARENT"
                else:
                    if int(threading.active_count())!=1:
                        raise RuntimeError(
                            "fork precompute disabled because the parent has active Python threads"
                        )
                    raise RuntimeError("fork unavailable on this platform")
            except Exception as exc:
                log(f"QTAIM ray geometry process precompute fallback: {type(exc).__name__}: {exc}","WARN")
        if not process_ok:
            results={A:_qtaim_ray_geometry_process_worker(A) for A in atoms}; workers=1
        for A in atoms:
            rec=dict(results[A]); raw=rec.pop("raw",None)
            if raw is not None:
                loc=_qtaim_clone_namespace(args); rule=str(rec["angular_rule"])
                loc._qtaim_current_ray_geometry_atom=int(A); loc._qtaim_current_ray_geometry_state_fp=state_fp; loc._qtaim_current_ray_geometry_mesh_fp=mesh_fp
                loc._qtaim_current_ray_geometry_beta=float(beta_radii[A]); loc._qtaim_current_ray_geometry_outer_radius=float(max_r_base)
                loc._qtaim_current_ray_geometry_npolar=int(rec["npolar"]); loc._qtaim_current_ray_geometry_nazimuth=int(rec["nazimuth"])
                dirs,weights=_qtaim_ray_angular_quadrature(int(rec["npolar"]),int(rec["nazimuth"]),rule=rule)
                loc._qtaim_current_ray_geometry_dirs_hash=_qtaim_cache_array_hash(np.asarray(dirs,float))
                loc._qtaim_current_ray_angular_manifest=_qtaim_ray_angular_manifest(np.asarray(dirs,float),np.asarray(weights,float),rule=rule,npolar=int(rec["npolar"]),nazimuth=int(rec["nazimuth"]))
                _qtaim_cached_ray_geometry_save(loc,cache_root,str(rec["key"]),raw); raw_by_atom[int(A)]=raw
            records.append(rec)
    finally:
        _QTAIM_RAY_GEOMETRY_PREFETCH_CONTEXT=None
    wall=time.perf_counter()-t0
    payload={"schema":"qtaim-parallel-ray-geometry-precompute-v2","enabled":True,"atoms":[int(a) for a in atoms],"workers":int(workers),"schedule":schedule,
             "deterministic_atom_order":True,"mesh_fingerprint":mesh_fp,"records":records,"wall_seconds":float(wall),"density_evaluation":False,"ray_classification":False,
             "scientific_decision_changed":False,"in_memory_raw_geometry_atoms":sorted(raw_by_atom)}
    args._qtaim_parallel_ray_geometry_precompute=dict(payload); args._qtaim_ray_geometry_prefetch_raw=raw_by_atom
    log("QTAIM atom-local ray geometry precompute: " f"atoms={len(atoms)} workers={workers} schedule={schedule} wall={wall:.3f}s "
        f"cache_hits={sum(bool(r.get('cache_hit')) for r in records)} cache_misses={sum(not bool(r.get('cache_hit')) for r in records)} "
        f"ram_handoff_atoms={len(raw_by_atom)} deterministic_atom_order=True","QTAIM")
    return payload


def _qtaim_natural_envelope_crossing_authority(natural_ray_authority, crossings, ias_extent, ias_tol):
    """Authorize finite IAS parity only when all represented crossings are within the certified natural envelope."""
    if not bool(natural_ray_authority):
        return False
    ts=np.asarray(crossings,float).ravel()
    if len(ts)==0 or not np.all(np.isfinite(ts)):
        return False
    return bool(float(np.max(ts)) <= float(ias_extent)+float(ias_tol))
