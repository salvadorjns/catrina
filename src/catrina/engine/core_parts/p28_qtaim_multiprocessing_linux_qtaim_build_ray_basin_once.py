# CATRINA engine, part p28_qtaim_multiprocessing_linux_qtaim_build_ray_basin_once: QTAIM multiprocessing (Linux/fork; read-only field inherited copy-on-write) | _qtaim_build_ray_basin_once
# Executed by catrina/engine/core.py into the namespace of catrina.engine.core (original lines 32884-36184 of the single-file engine); not a module of its own. Edit it as part of core.
from __future__ import annotations

def _qtaim_build_ray_basin_once(field,mol,args,meshes,level=None,*,state_dir=None,geometry_probe_only=False):
    """Authoritative IAS-first basin quadrature at one resolution level.

    Every atom is integrated in spherical coordinates around its nucleus:
      * inside the beta sphere (a sphere entirely inside the basin) a Gauss-Legendre
        product rule is used without any membership test;
      * outside it, each ray is intersected with the triangulated interatomic
        surfaces; the parity of the crossings (checked by gradient-path labels where
        ambiguous) gives the radial intervals that belong to the atom, which are
        integrated with composite Gauss-Legendre panels.
    The Cartesian-grid partition is kept as an independent audit, never as a silent
    replacement.  With ``geometry_probe_only`` only the ray geometry is computed.
    """
    _qtaim_assert_open_ray_endpoint_policy(args)
    if not meshes: raise RuntimeError("IAS ray basin requires a non-empty IAS mesh")
    # Coverage is established later by the single coverage owner immediately before
    # any BVH/ray construction. Do not gate on the nominal R_IAS_target here: that
    # value can be smaller than the current ray-stage cap by design.
    configured_open_ray_mode=bool(_qtaim_ias_small_system_open_ray_mode(args,mol))
    require_path_coverage=bool(getattr(args,"qtaim_ias_require_complete_path_coverage",True))
    log(
        f"QTAIM IAS domain preflight: complete_path_family={require_path_coverage} "
        f"legacy_compact_open_policy={configured_open_ray_mode} natm={int(getattr(mol,'natm',-1))}; "
        "legacy_compact_open_policy is compatibility metadata only; authoritative ray-domain mode is bound after IAS certification",
        "QTAIM"
    )
    level=int(level if level is not None else getattr(args,"grid_level",6))
    res=_qtaim_ray_resolution_for_level(args,level)
    npol,naz,nin,nout=(res[k] for k in ("npolar","nazimuth","inner_radial_order","outer_radial_order"))
    angular_rule=str(getattr(args,"qtaim_ray_angular_rule","product_gl")).lower().strip()
    fidelity=bool(getattr(args,"qtaim_aimall_observable_fidelity",True))
    if fidelity and angular_rule in {"product_gl","gauss_legendre"}:
        angular_rule="independent_equal_weight"; npol=1800; naz=1
    dirs,ang_w=_qtaim_ray_angular_quadrature(npol,naz,rule=angular_rule)
    args._qtaim_ray_points_actual=int(len(dirs))
    log(
        f"QTAIM RAY ANGULAR GRID: rule={angular_rule} requested=({npol},{naz}) "
        f"actual_points={len(dirs)} weight_sum={float(np.sum(ang_w)):.12e} "
        f"weights=[{float(np.min(ang_w)):.3e},{float(np.max(ang_w)):.3e}]",
        "QTAIM"
    )
    _ad=np.asarray(dirs,float); _aw=np.asarray(ang_w,float)
    _tol=float(getattr(args,"qtaim_ray_runtime_quadrature_tol",1e-12))
    angular_quadrature_contract={
        "schema":"qtaim-ray-runtime-angular-contract-v1",
        "points":int(len(_aw)),
        "weight_sum":float(np.sum(_aw)) if len(_aw) else 0.0,
        "expected_solid_angle":float(4.0*np.pi),
        "weight_sum_error":float(abs(float(np.sum(_aw))-4.0*np.pi)) if len(_aw) else float("inf"),
        "unit_direction_error":float(np.max(np.abs(np.linalg.norm(_ad,axis=1)-1.0))) if len(_ad) else float("inf")
    }
    angular_quadrature_contract["PASS"]=bool(
        _ad.ndim==2 and _ad.shape[1]==3 and len(_ad)==len(_aw)
        and np.all(np.isfinite(_ad)) and np.all(np.isfinite(_aw)) and np.all(_aw>0.0)
        and angular_quadrature_contract["weight_sum_error"]<=_tol*max(1.0,4.0*np.pi)
        and angular_quadrature_contract["unit_direction_error"]<=_tol
    )
    if bool(getattr(args,"strict",False)) and not angular_quadrature_contract["PASS"]:
        raise RuntimeError(f"Runtime angular quadrature contract failed: {angular_quadrature_contract}")
    args._qtaim_ray_angular_quadrature_contract=angular_quadrature_contract
    beta_radii,trust=_qtaim_beta_sphere_radii(field,mol,args)
    args._qtaim_ray_force_full_audit=bool(_qtaim_ray_full_audit_enabled(args,mol))
    args._qtaim_ray_endpoint_audit_effective_authoritative=bool(_qtaim_ray_endpoint_audit_is_authoritative(args,mol))
    # Immutable policy state for this ray-basin execution. It is consumed inside
    # the per-ray loop, so it must be bound before the first ray is classified.
    effective_endpoint_authority=bool(
        getattr(args,"_qtaim_ray_endpoint_audit_effective_authoritative",False)
    )
    if args._qtaim_ray_force_full_audit:
        log(f"QTAIM EXHAUSTIVE LiH/reference-system audit: natm={mol.natm} rays/atom={len(dirs)} fullscan=ALL endpoint=ALL parity=AUTHORITATIVE", "QTAIM")
    total_rays=0; total_intersections=0; problematic_rays=0; captured_rays=0; multi_rays=0; open_rays=0
    hard_failures=0; endpoint_unresolved=0; parity_failures=0; mesh_misses=0; tail_failures=0; interval_contract_failures=0
    ray_class_counts={"OPEN_NO_CROSSING":0,"SINGLE_CROSSING":0,"MULTI_CROSSING":0,"CAPTURED":0}
    ray_unclassified=0
    fast_open_count=0; fast_single_count=0; fast_multi_count=0; fallback_classifier_count=0
    radial_rule_contract_failures=0
    endpoint_audit_parity_mismatches=0
    endpoint_audit_unresolved_diagnostic=0
    endpoint_audit_unresolved_mismatches=0
    endpoint_audit_resolved_by_capture=0
    endpoint_audit_requested_total=0; endpoint_audited_total=0
    atom_records=[]; xyz=[]; wts=[]; labs=[]; class_codes=[]; boundary_points=[]; boundary_pairs=[]; boundary_lo=[]; boundary_hi=[]
    forensic_summary_by_atom=[]
    t0=time.perf_counter()

    max_r_base=float(_qtaim_authoritative_domain_contract(args)["R_work"])

    # HARD GEOMETRY GATE: the persisted IAS must be structurally valid before BVH/ray work.
    # R_work is a radial integration/tail cap, NOT an IAS-frontier target. Missing
    # crossings beyond the finite IAS representation are handled locally at angular
    # topology frontiers rather than by globally propagating the entire IAS to R_work.
    _coverage_meshes,_ias_coverage_meta=_qtaim_certify_ias_intersection_geometry(
        meshes,field,mol,args,max_r_base,state_dir=state_dir,reason="ray_stage"
    )
    try:
        meshes[:] = list(_coverage_meshes)
    except Exception as exc:
        raise RuntimeError(
            f"IAS coverage service failed to publish ray-stage mesh family: {type(exc).__name__}: {exc}"
        ) from exc
    args._qtaim_current_ias_mesh_fp=str(_ias_coverage_meta.get("result_mesh_fp") or _qtaim_mesh_collection_fingerprint(meshes))
    log(
        f"QTAIM IAS RAY-STAGE GEOMETRY GATE: ias_extent="
        f"{float(_ias_coverage_meta.get('ias_extent',_ias_coverage_meta.get('actual_radius',0.0))):.6f} "
        f"ray_cap={max_r_base:.6f} global_IAS_extension=False reason=ray_stage",
        "QTAIM"
    )
    args._qtaim_ray_domain_authority=_qtaim_resolve_ray_domain_authority(
        _ias_coverage_meta,
        force_finite=bool(getattr(args,"_qtaim_force_finite_ias_domain",False))
    )
    log(
        "QTAIM IAS RAY-DOMAIN AUTHORITY: "
        f"mode={args._qtaim_ray_domain_authority.get('mode')} "
        f"natural_domain={bool(args._qtaim_ray_domain_authority.get('natural_open_domain',False))} "
        f"component_witness_required={bool(args._qtaim_ray_domain_authority.get('zero_hit_component_authority_required',False))} "
        f"ray_cap_covered={bool(args._qtaim_ray_domain_authority.get('ray_cap_covered',False))} "
        f"global_radial_extension={bool(args._qtaim_ray_domain_authority.get('global_radial_coverage_required',False))}",
        "QTAIM"
    )
    # The IAS is the authority only after geometry itself has been certified.
    # This is intentionally done once per fixed IAS state, not once per ray.
    _cert_t0=time.perf_counter()
    ias_geometry_certificate=_qtaim_ias_mesh_certification(meshes,args,require_closed=False)
    _cert_elapsed=time.perf_counter()-_cert_t0
    args._qtaim_ias_geometry_certificate=ias_geometry_certificate
    log(
        f"QTAIM IAS geometry certificate timing: {_cert_elapsed:.3f}s "
        f"forensic_self_intersection={bool(ias_geometry_certificate.get('forensic_self_intersection_enabled',False))}",
        "QTAIM"
    )
    log(
        f"QTAIM IAS geometry certificate: PASS={ias_geometry_certificate.get('PASS')} "
        f"nonmanifold={ias_geometry_certificate.get('nonmanifold_edges_total',0)} "
        f"orientation_failures={ias_geometry_certificate.get('orientation_failure_count',0)} "
        f"self_intersections={sum(int(x.get('self_intersection',{}).get('intersections',0)) for x in ias_geometry_certificate.get('self_intersection_reports',[]))} "
        f"boundary_edges={ias_geometry_certificate.get('boundary_edges_total',0)}",
        "QTAIM" if ias_geometry_certificate.get("PASS") else "WARN"
    )
    # HARD STAGE COVERAGE: the nominal IAS target belongs to the exact IAS
    # construction provenance.  A cloned ray-stage namespace may not retain the
    # original molecular coordinates, so recover that target from the mesh/state
    # contract before allowing any recomputation.
    _ias_contract,_ias_contract_source=_qtaim_resolve_ias_domain_contract_for_ray_stage(
        args, meshes, state_dir=state_dir
    )
    _ias_target=float(_ias_contract["R_IAS_target"])
    args._qtaim_ias_domain_contract_source=str(_ias_contract_source)
    _ias_cov_tol=max(5.0e-7,10.0*float(getattr(args,"ias_dp54_domain_bisection_tol",1.0e-9)))
    _ias_frontier_records=[]; _ias_frontier_pass=True
    for _mi,_m in enumerate(meshes or []):
        _cert=dict(_m.get("ias_path_coverage_certificate",{}) or {})
        _rmin=_cert.get("radius_end_min"); _rmax=_cert.get("radius_end_max")
        _expected=int(_cert.get("family_expected",_m.get("angular_points",0) or 0))
        _returned=int(_cert.get("family_returned",_m.get("angular_points",0) or 0))
        try:
            _target_raw=(
                _cert["path_target_radius"] if "path_target_radius" in _cert
                else _cert.get("target_radius",_m.get("ias_target_radius",float("nan")))
            )
            _target_m=float(_target_raw) if _target_raw is not None else float("nan")
        except (TypeError,ValueError): _target_m=float("nan")
        _src_pass=bool(_cert.get("PASS",False))
        _small_open_mode=bool(_qtaim_ias_small_system_open_ray_mode(args,mol))
        _natural_open_detail=_qtaim_ias_natural_open_path_family_certificate(
            _m,_cert,_small_open_mode
        )
        _natural_open_pass=bool(_natural_open_detail.get("PASS",False))
        _endpoint_pass=bool(
            (_natural_open_pass)
            or (
                _rmin is not None and np.isfinite(float(_rmin))
                and np.isfinite(_target_m) and float(_rmin)>=_target_m-_ias_cov_tol
            )
        )
        _pass=bool(_src_pass and _expected>0 and _returned==_expected and _endpoint_pass)
        _ias_frontier_records.append({
            "mesh_index":int(_mi),"pair":list(map(int,_m.get("pair",(-1,-1)))),
            "expected_paths":_expected,"returned_paths":_returned,
            "certificate_target_radius":_target_m,
            "represented_radius_min":None if _rmin is None else float(_rmin),
            "represented_radius_max":None if _rmax is None else float(_rmax),
            "source_certificate_pass":_src_pass,
            "endpoint_target_pass":_endpoint_pass,
            "natural_open_termination_pass":_natural_open_pass,
            "PASS":_pass
        })
        _ias_frontier_pass &= _pass
    ias_path_frontier_certificate={
        "schema":"qtaim-ias-path-family-frontier-certificate-v3",
        "domain_contract_source":str(_ias_contract_source),
        "R_IAS_target":float(_ias_target),
        "PASS":bool(_ias_frontier_pass and bool(_ias_frontier_records)),
        "nominal_R_IAS_target":_ias_target,
        "R_work":float(_ias_contract["R_work"]),
        "tolerance":float(_ias_cov_tol),
        "records":_ias_frontier_records,
        "coverage_service":dict(getattr(args,"_qtaim_ias_ray_coverage_certificate",{}) or {}),
        "outer_work_radius_is_a_hard_ray_coverage_requirement":False,
        "acceptance":"finite_IAS_path_family_is_self_consistent; radial_work_domain_is_independent"
    }
    args._qtaim_ias_outer_frontier_diagnostic=_ias_frontier_records
    args._qtaim_ias_path_family_frontier_certificate=ias_path_frontier_certificate
    args._qtaim_ias_integration_domain_coverage=[{
        "mesh_index":int(r["mesh_index"]),"pair":list(r["pair"]),
        "ias_extent":r["represented_radius_max"],
        "target_radius":r["certificate_target_radius"],
        "covered":bool(r["PASS"]),
        "basis":"FINITE_BCP_PATH_FAMILY_INTERSECTION_GEOMETRY"
    } for r in _ias_frontier_records]
    log(
        f"QTAIM IAS path-family geometry certificate: PASS={ias_path_frontier_certificate['PASS']} "
        f"ias_target={_ias_target:.6f} R_work={float(_ias_contract['R_work']):.6f} "
        "R_work_not_an_IAS_requirement=True",
        "QTAIM" if ias_path_frontier_certificate["PASS"] else "ERROR"
    )
    if bool(getattr(args,"strict",False)) and not ias_path_frontier_certificate["PASS"]:
        raise RuntimeError(
            f"IAS finite path-family geometry certificate failed before ray tracing: "
            f"{ias_path_frontier_certificate}"
        )

    _ias_work=float(_ias_contract["R_work"])
    _ias_clearance=float(_ias_contract.get("R_IAS_clearance",getattr(args,"qtaim_ray_domain_ias_clearance",0.50)))
    if not (np.isfinite(_ias_work) and np.isfinite(_ias_target) and _ias_work>0.0 and _ias_target>0.0):
        raise RuntimeError(
            f"QTAIM IAS/work-domain numerical identity invalid: R_work={_ias_work!r} R_IAS_target={_ias_target!r}"
        )
    log(
        f"QTAIM IAS/work-domain semantics: R_IAS_target={_ias_target:.6f} "
        f"R_work={_ias_work:.6f} configured_clearance_metadata={_ias_clearance:.6f}; "
        "IAS boundary representation and finite quadrature/tail domain are independent; "
        "no R_IAS_target-R_work equality is imposed",
        "QTAIM",
    )
    if bool(getattr(args,"strict",False)) and bool(getattr(args,"qtaim_ias_mesh_topology_strict",True)) and not ias_geometry_certificate.get("PASS",False):
        raise RuntimeError(f"IAS geometry certificate failed before ray integration: {ias_geometry_certificate}")
    max_prob_frac=float(np.clip(getattr(args,"qtaim_ray_problem_fraction",0.05),0.0,1.0))
    args._qtaim_bvh_audit_samples=0
    args._qtaim_bvh_audit_mismatches=0

    # Mesh-level contract: compute once before ANY atom endpoint selection.
    # v62 computed this inside the atom loop after endpoint selection, so A1
    # saw stale/default state while A2 could inherit A1's state.
    try:
        args._qtaim_ias_tail_handoff_context=_qtaim_ias_tail_handoff_context(meshes)
    except Exception as exc:
        args._qtaim_ias_tail_handoff_context={
            "enabled":False,
            "schema":"qtaim-ias-tail-handoff-v1",
            "status":"UNAVAILABLE",
            "error":f"{type(exc).__name__}: {exc}",
        }
    tail_handoff_context=dict(getattr(args,"_qtaim_ias_tail_handoff_context",{}) or {})
    log(
        f"QTAIM IAS tail-handoff contract: enabled={bool(tail_handoff_context.get('enabled',False))} "
        f"status={tail_handoff_context.get('status')} "
        f"radius=[{tail_handoff_context.get('radius_min')},{tail_handoff_context.get('radius_max')}] "
        f"target={tail_handoff_context.get('target_radius')} "
        f"capture_required={bool(tail_handoff_context.get('capture_required',False))}",
        "QTAIM" if bool(tail_handoff_context.get('enabled',False)) else "INFO"
    )

    _atom_subset=tuple(sorted({int(a) for a in (getattr(args,"_qtaim_ray_atom_subset",()) or ())}))
    active_atoms=_atom_subset if _atom_subset else tuple(range(mol.natm))
    _targeted_ray_ids_by_atom=getattr(args,"_qtaim_targeted_ray_ids_by_atom",{}) or {}
    _targeted_manifest_only=bool(getattr(args,"_qtaim_targeted_ray_manifest_only",False)) and bool(_targeted_ray_ids_by_atom)

    # Bind shared IAS-domain tolerance BEFORE any atom/ray consumer.  This is a
    # function-scope dependency, not an atom-local value: the projection/local-tail
    # paths consume it before the later domain-controller block is reached.  Keeping
    # the binding here also makes LOAD-before-STORE impossible on every atom.
    _ias_tol=max(
        1.0e-8,
        10.0*float(getattr(args,"qtaim_ray_intersection_tol",1.0e-8)),
        10.0*float(getattr(args,"ias_dp54_domain_bisection_tol",1.0e-9)),
    )

    # Geometry-only preflight must inspect every active atom before returning.
    # Keep one lightweight probe record per atom; no production ray classification is run.
    # Cold-start optimization: precompute the exact immutable atom-local ray geometry
    # through the same cache key/kernel used below; the production loop then consumes
    # cache hits without repeating O(N_triangle) intersection work.  In the root
    # targeted-ray recovery mode, however, even a full 4500-ray geometry precompute is
    # unnecessary: only the manifest rays may be consumed, so geometry is built lazily
    # for those IDs if a full cache is unavailable.
    if not _targeted_manifest_only:
        _qtaim_parallel_precompute_ray_geometry(
            field,mol,args,meshes,active_atoms,beta_radii,max_r_base,state_dir=state_dir
        )
    else:
        args._qtaim_parallel_ray_geometry_precompute={
            "schema":"qtaim-parallel-ray-geometry-precompute-v2","enabled":False,
            "status":"SKIPPED_TARGETED_RAY_MANIFEST_ONLY","atoms":[int(a) for a in active_atoms],
            "targeted_rays":int(sum(len(v or []) for v in _targeted_ray_ids_by_atom.values())),
            "workers":0,"schedule":"TARGETED_LAZY_GEOMETRY","wall_seconds":0.0,
            "density_evaluation":False,"ray_classification":False,"scientific_decision_changed":False
        }
        args._qtaim_ray_geometry_prefetch_raw={}
    probe_atom_records=[]
    probe_started=time.perf_counter()
    if any(a<0 or a>=mol.natm for a in active_atoms):
        raise RuntimeError(f"Invalid QTAIM ray atom subset: {active_atoms}")
    for A in active_atoms:
        # R18 root fix: geometry_probe_only consumes local_open_witness before the
        # later LOCAL OFF-GRID TAIL WITNESS block is reached. Bind the diagnostic
        # record unconditionally at atom-loop entry so every branch has a valid value.
        local_open_witness = {
            "schema":"qtaim-auto-local-open-ray-witness-v1",
            "status":"UNREACHED_LOCAL_TAIL_WITNESS",
            "atom":int(A),"input_rays":0,"resolved":0,
            "same_atom":0,"different_atom":0,"unresolved":0,"fractions":[],
            "PASS":False,"method":"geometry_probe_preflight"
        }
        args._qtaim_ray_segment_wall_seconds=0.0
        beta=float(beta_radii[A])
        _bcp_count_atom=sum(1 for _m in meshes if int(A) in tuple(map(int,_m.get("pair",(-1,-1)))))
        _atom_rule,_atom_npol,_atom_naz,_atom_profile=_qtaim_aimall_observable_atom_angular_profile(A,_bcp_count_atom,args)
        if fidelity and _atom_npol is not None:
            angular_rule=str(_atom_rule); npol=int(_atom_npol); naz=int(_atom_naz)
            dirs,ang_w=_qtaim_ray_angular_quadrature(npol,naz,rule=angular_rule)
            args._qtaim_ray_points_actual=int(len(dirs))
            args._qtaim_current_atom_angular_profile=dict(_atom_profile)
            atom_resolution=dict(res)
            atom_resolution.update({"npolar":int(npol),"nazimuth":int(naz),"angular_points":int(len(dirs)),"angular_rule":str(angular_rule)})
        else:
            args._qtaim_current_atom_angular_profile={"mode":"GENERAL","atom":int(A)}
            atom_resolution=dict(res)

        # Targeted recovery is identified by launch direction, not by a stale integer
        # ray index. The baseline manifest stores the immutable direction; recovery may
        # use another angular cardinality/order. Map to the nearest current direction
        # and reject ambiguous/missing mappings rather than repairing a different ray.
        _raw_targeted_ray_ids=set(
            int(x) for x in (_targeted_ray_ids_by_atom.get(str(int(A)),[]) or [])
        ) if _targeted_manifest_only else set()
        _targeted_ray_directions_by_atom=getattr(
            args,"_qtaim_targeted_ray_directions_by_atom",{}
        ) or {}
        _targeted_direction_map=dict(
            _targeted_ray_directions_by_atom.get(str(int(A)),{}) or {}
        )
        _targeted_ray_ids=set()
        _targeted_ray_id_mapping={}
        if _targeted_manifest_only:
            if not _targeted_direction_map:
                raise RuntimeError(
                    f"Targeted ray manifest missing direction identities A{A+1}: "
                    f"raw_ids={sorted(_raw_targeted_ray_ids)}"
                )
            _darr=np.asarray(dirs,float)
            _dnorm=np.linalg.norm(_darr,axis=1)
            _dgood=_dnorm>1e-15
            _dunit=np.zeros_like(_darr)
            _dunit[_dgood]=_darr[_dgood]/_dnorm[_dgood,None]
            _match_cos=float(
                getattr(args,"qtaim_targeted_ray_direction_match_cos",1.0-1.0e-10)
            )
            for _raw_id in sorted(_raw_targeted_ray_ids):
                _dvec=_targeted_direction_map.get(str(int(_raw_id)))
                if not isinstance(_dvec,(list,tuple,np.ndarray)) or len(_dvec)!=3:
                    raise RuntimeError(
                        f"Targeted ray direction identity malformed A{A+1} ray={_raw_id}"
                    )
                _dv=np.asarray(_dvec,float)
                _nv=float(np.linalg.norm(_dv))
                if not np.isfinite(_nv) or _nv<=1e-15:
                    raise RuntimeError(
                        f"Targeted ray direction identity non-finite A{A+1} ray={_raw_id}"
                    )
                _dv/=_nv
                _dots=_dunit@_dv
                _best=int(np.argmax(_dots))
                _best_cos=float(_dots[_best]) if len(_dots) else -1.0
                if not _dgood[_best] or _best_cos < _match_cos:
                    raise RuntimeError(
                        f"Targeted ray direction cannot be mapped A{A+1} ray={_raw_id}: "
                        f"best_cos={_best_cos:.12e} required={_match_cos:.12e}"
                    )
                if _best in _targeted_ray_ids:
                    raise RuntimeError(
                        f"Targeted ray direction mapping collision A{A+1}: current_ray={_best}"
                    )
                _targeted_ray_ids.add(_best)
                _targeted_ray_id_mapping[int(_raw_id)]=_best
            args._qtaim_targeted_ray_id_mapping=dict(_targeted_ray_id_mapping)
        _targeted_ray_ids={
            int(x) for x in _targeted_ray_ids if 0 <= int(x) < len(dirs)
        }
        _classify_ray_indices=(
            sorted(_targeted_ray_ids) if _targeted_manifest_only
            else list(range(len(dirs)))
        )
        args._qtaim_targeted_current_ray_ids=frozenset(_targeted_ray_ids)
        backend=_qtaim_ray_backend_for_atom(
            meshes,A,args,
            state_fp=str(getattr(args,"_qtaim_active_state_fp","unknown-state")),
            mesh_fp=str(getattr(args,"_qtaim_current_ias_mesh_fp","")) or None,
        )
        tri0,tri1,tri2,tri_pairs=(
            backend["v0"],backend["v1"],backend["v2"],backend["pair"]
        )
        atom_xyz=[]; atom_w=[]; atom_lab=[]; reason_counts={}
        problem_ray_indices=[]
        problem_ray_records=[]
        all_problem_ray_records=[]
        method_counts={"proaim_like":0,"proaim_single_crossing_fast":0,"promega_like":0,"capture":0,"open_ray":0}
        atom_ray_class_counts={"OPEN_NO_CROSSING":0,"SINGLE_CROSSING":0,"MULTI_CROSSING":0,"CAPTURED":0}
        atom_intersections=0
        atom_problematic=0; atom_hard_failures=0; atom_endpoint_unresolved=0
        atom_fast_open_count=0; atom_fast_single_count=0; atom_fast_multi_count=0; atom_fallback_classifier_count=0
        atom_open_rays=0; atom_open_endpoint_certified=0; atom_open_endpoint_same_atom=0
        atom_open_captured=0
        atom_parity_failures=0; atom_mesh_misses=0; atom_tail_failures=0; atom_tail_extended=0; atom_tail_review=0
        started=time.perf_counter()
        is_convergence_stage=bool(getattr(args,"_qtaim_convergence_runtime_stage",False))
        _tail_scope=str(getattr(args,"qtaim_ray_tail_certification_scope","domain_shell")).lower().strip()
        if _tail_scope not in {"domain_shell","ray_local"}:
            raise RuntimeError(f"Invalid qtaim_ray_tail_certification_scope={_tail_scope!r}")
        args._qtaim_ray_local_tail_authority=bool(
            _tail_scope=="ray_local" and getattr(args,"qtaim_ray_local_tail_forensics_enabled",False)
        )
        args._qtaim_ray_tail_scope_runtime=_tail_scope


        # Geometry and endpoint labels are deterministic for a fixed state + IAS + ray grid.
        # Persist them so retries/restarts do not re-run BVH intersection or endpoint tracing.
        ray_geometry=[]                 # domain-projected intersections consumed by classifier
        raw_ray_geometry=[]             # complete IAS intersection inventory for cache/debug
        ray_geometry_domain_projection=[]
        endpoint_indices=[]
        endpoint_points=[]
        endpoint_cache={}
        # Frontier information is derived FROM the completed ray-geometry inventory;
        # it is therefore unavailable during the first geometry-construction pass.
        # Keep the set explicitly empty until the inventory exists. Frontier auditing
        # is performed immediately after construction/cache load.
        frontier_endpoint_count=0
        endpoint_fallbacks=0
        tail_zero_endpoint_requests=0

        # ALL ray-stage controls used by the first geometry pass are resolved before
        # entering the pass.  This is a hard dependency rule: no derived stage
        # parameter may be introduced after the first consumer (otherwise
        # convergence_bvh_cap would be read before assignment).
        requested_frontier_cap=max(
            0,int(getattr(args,"qtaim_ray_frontier_endpoint_audit_max_points",256))
        )
        convergence_bvh_cap=max(
            0,int(getattr(args,"qtaim_ray_convergence_bvh_audit_max_points",16))
        )
        compact_open_frontier_authority=bool(
            is_convergence_stage
            and configured_open_ray_mode
            
            and (not bool(getattr(args,"qtaim_ray_small_system_full_audit",DEFAULTS["qtaim_ray_small_system_full_audit"])))
            and bool(getattr(args,"qtaim_ray_frontier_endpoint_authority_in_convergence",False))
        )
        explicit_frontier_authority=bool(
            is_convergence_stage
            and (not bool(getattr(args,"qtaim_ray_small_system_full_audit",DEFAULTS["qtaim_ray_small_system_full_audit"])))
            
            and bool(getattr(args,"qtaim_ray_frontier_endpoint_authority_in_convergence",False))
        )
        # R10 ROOT CAUSE: in strict production a non-empty angular topology frontier
        # cannot receive a vacuous PASS merely because the authority option is disabled.
        # We audit a bounded deterministic subset; exceeding that cap yields an explicit
        # incomplete certificate instead of silently certifying the frontier.
        strict_frontier_authority=bool(
            is_convergence_stage and bool(getattr(args,"strict",False))
        )
        frontier_authority_allowed=bool(
            compact_open_frontier_authority or explicit_frontier_authority or strict_frontier_authority
        )

        frontier_authority_cap=max(1,int(getattr(args,"qtaim_ray_frontier_endpoint_authority_max_rays",4096)))
        strict_frontier_cap=max(1,int(getattr(args,"qtaim_ray_strict_authority_max_rays",16)))
        if strict_frontier_authority:
            frontier_authority_cap=min(frontier_authority_cap,strict_frontier_cap)
        frontier_cap=(
            (min(frontier_authority_cap,len(dirs)) if frontier_authority_allowed else min(requested_frontier_cap,convergence_bvh_cap))
            if is_convergence_stage else requested_frontier_cap
        )

        geom_started=time.perf_counter()
        O=np.asarray(mol.atom_coord(A),float)
        local_dist_tol=_qtaim_ray_scale_tol(
            getattr(args,"qtaim_ray_intersection_tol",1e-8),
            getattr(args,"qtaim_ray_intersection_rel_tol",2e-10),
            max(beta,max_r_base)
        )
        # Compute atom-local IAS extent once per atom, before any geometry telemetry
        # or local-tail consumer.  The same certified value is reused below.
        _ias_extent,_atom_coverage_record,_atom_coverage_inventory=_qtaim_ias_atom_extent(meshes,mol,A)
        if not np.isfinite(float(_ias_extent)):
            _ias_extent=float(_ias_coverage_meta.get("ias_extent",_ias_coverage_meta.get("actual_radius",0.0)))
        state_fp=str(getattr(args,"_qtaim_active_state_fp","unknown-state"))
        mesh_fp=_qtaim_mesh_collection_fingerprint(meshes)
        cache_root=_qtaim_persistent_cache_root(args,state_dir)
        geom_cache_key=_qtaim_ray_geometry_cache_key(args,state_fp,mesh_fp,A,np.asarray(dirs,float),beta,max_r_base,atom_resolution,ang_w)
        args._qtaim_current_ray_geometry_atom=int(A)
        args._qtaim_current_ray_geometry_state_fp=str(state_fp)
        args._qtaim_current_ray_geometry_mesh_fp=str(mesh_fp)
        args._qtaim_current_ray_geometry_beta=float(beta)
        args._qtaim_current_ray_geometry_outer_radius=float(max_r_base)
        args._qtaim_current_ray_geometry_npolar=int(atom_resolution["npolar"])
        args._qtaim_current_ray_geometry_nazimuth=int(atom_resolution["nazimuth"])
        args._qtaim_current_ray_geometry_dirs_hash=_qtaim_cache_array_hash(np.asarray(dirs,float))
        args._qtaim_current_ray_angular_manifest=_qtaim_ray_angular_manifest(
            np.asarray(dirs,float),np.asarray(ang_w,float),rule=str(atom_resolution.get("angular_rule",angular_rule)),
            npolar=int(atom_resolution.get("npolar",0)),nazimuth=int(atom_resolution.get("nazimuth",0))
        )
        _prefetch_raw_by_atom=getattr(args,"_qtaim_ray_geometry_prefetch_raw",{}) or {}
        _prefetch_raw=_prefetch_raw_by_atom.get(int(A)) if isinstance(_prefetch_raw_by_atom,dict) else None
        geom_from_prefetch=bool(_prefetch_raw is not None and len(_prefetch_raw)==len(dirs))
        geom_cached=_prefetch_raw if geom_from_prefetch else _qtaim_cached_ray_geometry_load(args,cache_root,geom_cache_key)
        if geom_cached is not None and len(geom_cached)==len(dirs):
            raw_ray_geometry=geom_cached
            ray_geometry=[]
            ray_geometry_domain_projection=[]
            for _raw_ts,_raw_hi in raw_ray_geometry:
                (_dom_ts,_dom_hi),_proj=_qtaim_filter_ray_intersections_to_domain(
                    _raw_ts,_raw_hi,float(beta),float(max_r_base),local_dist_tol
                )
                ray_geometry.append((_dom_ts,_dom_hi))
                _proj["cache_hit"]=True
                ray_geometry_domain_projection.append(_proj)
            log(
                f"QTAIM ray-geometry {'prefetch HANDOFF' if geom_from_prefetch else 'cache HIT'}: atom={A+1} rays={len(dirs)} "
                f"raw_hits={sum(int(x.get('raw_count',0)) for x in ray_geometry_domain_projection)} "
                f"domain_hits={sum(int(x.get('domain_count',0)) for x in ray_geometry_domain_projection)} "
                f"beyond_cap={sum(int(x.get('beyond_domain_count',0)) for x in ray_geometry_domain_projection)}",
                "CACHE"
            )
        else:
            raw_ray_geometry=[]
            ray_geometry=[]
            ray_geometry_domain_projection=[]
            for idir,(u,wa) in enumerate(zip(dirs,ang_w)):
                if _targeted_manifest_only and int(idir) not in _targeted_ray_ids:
                    raw_ray_geometry.append((np.empty(0,float),np.empty(0,np.int32)))
                    ray_geometry.append((np.empty(0,float),np.empty(0,np.int32)))
                    ray_geometry_domain_projection.append({
                        "raw_count":0,"domain_count":0,"beyond_domain_count":0,"below_or_at_beta_count":0,
                        "raw_radii_beyond_domain":[],"cache_hit":False
                    })
                    continue
                if bool(getattr(args,"qtaim_ray_use_bvh",True)):
                    ts_i,hit_i=_qtaim_ray_hits_backend(O,np.asarray(u,float),backend,args)
                    deterministic_pick=((int(idir)*1103515245 + int(A)*12345) % 1000000 <
                                        int(1e6*float(getattr(args,"qtaim_ray_bvh_audit_fraction",0.05))))
                    bvh_audit_pick=deterministic_pick
                    if is_convergence_stage:
                        bvh_audit_pick=(deterministic_pick and
                                         int(getattr(args,"_qtaim_bvh_audit_samples",0)) < convergence_bvh_cap)
                    if bvh_audit_pick and bool(getattr(args,"qtaim_ray_bvh_audit_authoritative",True)):
                        tt_full,ii_full=_qtaim_ray_triangle_hits(
                            O,np.asarray(u,float),backend["v0"],backend["v1"],backend["v2"],
                            parallel_tol=float(getattr(args,"qtaim_ray_parallel_tol",1e-10)),
                            dist_tol=local_dist_tol,
                        )
                        same=(len(ts_i)==len(tt_full) and
                              np.allclose(np.asarray(ts_i,float),np.asarray(tt_full,float),
                                          rtol=0.0,atol=max(local_dist_tol,1e-7)))
                        if not same:
                            args._qtaim_bvh_audit_mismatches=int(getattr(args,"_qtaim_bvh_audit_mismatches",0))+1
                            log(f"QTAIM BVH/full-scan mismatch A{A+1} ray={idir}: bvh={np.asarray(ts_i).tolist()} full={np.asarray(tt_full).tolist()} -> full scan authoritative","WARN")
                            ts_i,hit_i=tt_full,ii_full
                        args._qtaim_bvh_audit_samples=int(getattr(args,"_qtaim_bvh_audit_samples",0))+1
                else:
                    ts_i,hit_i=_qtaim_ray_triangle_hits(
                        O,np.asarray(u,float),backend["v0"],backend["v1"],backend["v2"],
                        parallel_tol=float(getattr(args,"qtaim_ray_parallel_tol",1e-10)),
                        dist_tol=local_dist_tol,
                    )
                ts_i=np.asarray(ts_i,float)
                hit_i=np.asarray(hit_i,np.int32)
                # Raw IAS geometry remains cacheable across radial domains. It is never
                # itself the interval definition; the current R_work projection is.
                raw_ray_geometry.append((ts_i.copy(),hit_i.copy()))
                (ts_dom,hit_dom),domain_projection=_qtaim_filter_ray_intersections_to_domain(
                    ts_i,hit_i,float(beta),float(max_r_base),local_dist_tol
                )
                ray_geometry.append((ts_dom,hit_dom))
                ray_geometry_domain_projection.append(domain_projection)
            if not _targeted_manifest_only:
                _qtaim_cached_ray_geometry_save(args,cache_root,geom_cache_key,raw_ray_geometry)
            log(
                f"QTAIM ray-geometry cache WRITE: atom={A+1} rays={len(dirs)} "
                f"raw_hits={sum(int(x.get('raw_count',0)) for x in ray_geometry_domain_projection)} "
                f"domain_hits={sum(int(x.get('domain_count',0)) for x in ray_geometry_domain_projection)} "
                f"beyond_cap={sum(int(x.get('beyond_domain_count',0)) for x in ray_geometry_domain_projection)}",
                "CACHE"
            )
        if not _targeted_manifest_only:
            raw_ray_geometry,_crack_meta=_qtaim_ray_seam_crack_repair(
                O,dirs,raw_ray_geometry,backend,args,npol,naz,dist_tol=local_dist_tol)
            if int(_crack_meta.get("repaired",0)):
                ray_geometry=[]; ray_geometry_domain_projection=[]
                for _raw_ts,_raw_hi in raw_ray_geometry:
                    (_dom_ts,_dom_hi),_proj=_qtaim_filter_ray_intersections_to_domain(
                        _raw_ts,_raw_hi,float(beta),float(max_r_base),local_dist_tol
                    )
                    ray_geometry.append((_dom_ts,_dom_hi)); ray_geometry_domain_projection.append(_proj)
                log(f"QTAIM ray seam-crack repair A{A+1}: frontier_zero_hit={_crack_meta['candidates']} "
                    f"repaired={_crack_meta['repaired']} (tilted rays all cross the IAS)","QTAIM")
        args._qtaim_ray_geometry_wall_seconds=float(time.perf_counter()-geom_started)
        log(
            f"QTAIM ray geometry stage A{A+1}: wall={args._qtaim_ray_geometry_wall_seconds:.3f}s "
            f"source={'PREFETCH' if geom_from_prefetch else ('CACHE_HIT' if geom_cached is not None else 'MISS')}",
            "CACHE"
        )
        # In addition to the sparse deterministic audit, explicitly audit the
        # angular frontier where the IAS intersection topology changes. This is
        # the place where a finite IAS mesh can hide a narrow gap/edge miss.
        # The frontier detector is defined on the actual spherical direction graph.
        # This MUST also run for Lebedev, which is the production angular rule.
        # Disabling it for Lebedev silently removes the only local safeguard against
        # a finite-IAS topology transition being hidden between sampled rays.
        frontier_indices=(_qtaim_ray_angular_frontier_indices(
            ray_geometry,npol,naz,directions=dirs
        ) if not _targeted_manifest_only else set(_targeted_ray_ids))
        frontier_all_count=len(frontier_indices)
        projection_raw_hits=int(sum(int(x.get("raw_count",0)) for x in ray_geometry_domain_projection))
        projection_domain_hits=int(sum(int(x.get("domain_count",0)) for x in ray_geometry_domain_projection))
        projection_beyond_hits=int(sum(int(x.get("beyond_domain_count",0)) for x in ray_geometry_domain_projection))
        projection_below_beta=int(sum(int(x.get("below_or_at_beta_count",0)) for x in ray_geometry_domain_projection))
        projection_partition_residual=int(projection_raw_hits-(projection_domain_hits+projection_beyond_hits+projection_below_beta))
        projection_partition_pass=bool(projection_partition_residual==0)
        if not projection_partition_pass:
            raise RuntimeError(
                f"QTAIM ray-domain projection partition violation A{A+1}: "
                f"raw={projection_raw_hits} domain={projection_domain_hits} "
                f"beyond={projection_beyond_hits} below_beta={projection_below_beta} "
                f"residual={projection_partition_residual}"
            )
        log(
            f"QTAIM IAS ray-domain projection A{A+1}: raw_hits={projection_raw_hits} "
            f"domain_hits={projection_domain_hits} below_or_beta={projection_below_beta} "
            f"beyond_Rwork={projection_beyond_hits} R_beta={beta:.6f} R_work={max_r_base:.6f} "
            "policy=OUT_OF_DOMAIN_IAS_CROSSINGS_DIAGNOSTIC_ONLY",
            "QTAIM"
        )
        try:
            projection_rows=[]
            for _i,(_raw,_dom) in enumerate(zip(raw_ray_geometry,ray_geometry)):
                _rproj=ray_geometry_domain_projection[_i]
                projection_rows.append({
                    "ray_index":int(_i),
                    "direction":np.asarray(dirs[_i],float).tolist(),
                    "raw_intersection_radii":np.asarray(_raw[0],float).tolist(),
                    "domain_intersection_radii":np.asarray(_dom[0],float).tolist(),
                    "beyond_domain_radii":list(_rproj.get("raw_radii_beyond_domain",[])),
                    "beyond_domain_count":int(_rproj.get("beyond_domain_count",0)),
                    "below_or_beta_count":int(_rproj.get("below_or_at_beta_count",0)),
                })
            _atomic_write_json(
                Path(getattr(args,"_qtaim_state_dir",getattr(args,"artifacts_dir","."))) /
                f"qtaim_ray_domain_projection_A{A+1}.json",
                {
                    "schema":"qtaim-ray-domain-projection-v1",
                    "atom_index":int(A),
                    "R_beta":float(beta),
                    "R_work":float(max_r_base),
                    "ias_extent":float(_ias_coverage_meta.get("ias_extent",0.0)),
            "ias_extent_atom":float(_ias_extent) if np.isfinite(float(_ias_extent)) else None,
            "ias_atom_coverage":dict(getattr(args,"_qtaim_current_atom_ias_coverage",{}) or {}),
                    "raw_intersections_total":projection_raw_hits,
                    "domain_intersections_total":projection_domain_hits,
                    "beyond_domain_intersections_total":projection_beyond_hits,
                    "below_or_beta_intersections_total":projection_below_beta,
                    "rays":projection_rows,
                }
            )
        except Exception as _proj_exc:
            log(f"QTAIM ray-domain projection artifact write failed: {type(_proj_exc).__name__}: {_proj_exc}","WARN")
        if frontier_cap and frontier_all_count>frontier_cap:
            # Deterministic cap: preserve reproducibility while preventing the
            # frontier audit from degenerating into all-ray endpoint tracing.
            ordered=sorted(frontier_indices)
            frontier_indices=set(ordered[i] for i in np.linspace(0,len(ordered)-1,frontier_cap,dtype=int))
        if _targeted_manifest_only:
            frontier_indices=set(int(i) for i in frontier_indices if int(i) in _targeted_ray_ids)
        frontier_authority_incomplete=bool(frontier_authority_allowed and frontier_all_count>frontier_authority_cap)
        frontier_authority_sampled=bool(frontier_authority_allowed and frontier_all_count>0 and frontier_authority_incomplete)
        frontier_authority_complete=bool(frontier_authority_allowed and frontier_all_count<=frontier_authority_cap)
        frontier_authority_coverage_fraction=float(
            len(frontier_indices)/max(1,frontier_all_count)
        ) if frontier_authority_allowed else 1.0
        # Every angular-topology frontier ray is an exact-geometry audit target.
        # Recompute it with the full triangle scan and replace a discrepant BVH result.
        if bool(getattr(args,"qtaim_ray_bvh_audit_authoritative",True)) and bool(frontier_indices) and ((not is_convergence_stage) or convergence_bvh_cap>0):
            for idir in sorted(frontier_indices):
                if idir<0 or idir>=len(ray_geometry):
                    continue
                u=np.asarray(dirs[int(idir)],float)
                tt_full_raw,ii_full_raw=_qtaim_ray_triangle_hits(
                    O,u,backend["v0"],backend["v1"],backend["v2"],
                    parallel_tol=float(getattr(args,"qtaim_ray_parallel_tol",1e-10)),
                    dist_tol=local_dist_tol,
                )
                (tt_full,ii_full),_frontier_domain_projection=_qtaim_filter_ray_intersections_to_domain(
                    tt_full_raw,ii_full_raw,float(beta),float(max_r_base),local_dist_tol
                )
                tt_bvh,ii_bvh=ray_geometry[int(idir)]
                same=(len(tt_bvh)==len(tt_full) and
                      np.allclose(np.asarray(tt_bvh,float),np.asarray(tt_full,float),
                                  rtol=0.0,atol=max(local_dist_tol,1e-7)))
                args._qtaim_bvh_audit_samples=int(getattr(args,"_qtaim_bvh_audit_samples",0))+1
                if not same:
                    args._qtaim_bvh_audit_mismatches=int(getattr(args,"_qtaim_bvh_audit_mismatches",0))+1
                    log(f"QTAIM BVH frontier mismatch A{A+1} ray={idir}: bvh={np.asarray(tt_bvh).tolist()} full={np.asarray(tt_full).tolist()} -> full scan authoritative","WARN")
                    ray_geometry[int(idir)]=(tt_full,ii_full)
        # ------------------------------------------------------------------
        # ------------------------------------------------------------------
        # BATCHED ZERO-HIT TAIL WITNESS (AIMAll/PROAIM-ALIGNED CONTROL FLOW)
        # ------------------------------------------------------------------
        # Atomic integration uses the IAS/ray geometry first; as in AIMAll's Auto method,
        # which recalculates "Problem Atoms" only as necessary (AIMQB manual, version
        # 19.10.12), only concrete problem rays are re-examined.  We therefore classify the unrepresented
        # outer tail in batches, never by launching an ODE for every zero-hit ray.
        zero_ids=[int(i) for i,g in enumerate(ray_geometry) if len(g[0])==0]
        # The ray-stage coverage certificate is the live source of truth here.
        # This nested scope previously referenced an undeclared historical alias
        # (`finite_cap_covered`), causing a production NameError before any basin
        # quadrature.  Do not infer coverage from ray counts; consume the certified
        # IAS-domain predicate computed immediately above.
        finite_cap_covered=bool(_ias_coverage_meta.get("ray_cap_covered_by_finite_ias",False))
        # ROOT PERFORMANCE POLICY: the cellular zero-hit witness is an
        # expensive recovery/forensic operation, not part of the baseline ray pass.
        # It may be enabled explicitly by a recovery transaction, but ordinary
        # production stages must not build the ~155k-point cellular seed cache merely
        # to classify every zero-hit ray before the electron closure is even measured.
        _zero_hit_recovery_active=bool(getattr(args,"_qtaim_recovery_subset_mode",False))
        _zero_hit_forensic_active=bool(getattr(args,"_qtaim_performance_forensic_mode",False))
        zero_tail_enabled=bool(
            not finite_cap_covered and
            bool(getattr(args,"qtaim_ray_zero_hit_batched_tail_witness",False)) and
            (_zero_hit_recovery_active or _zero_hit_forensic_active) and
            bool(getattr(args,"qtaim_ray_cellular_seed_enabled",True)) and
            bool(getattr(args,"qtaim_ray_cellular_capture_enabled",True))
        )
        cellular_open_challenge={"enabled":zero_tail_enabled,"input":len(zero_ids),"resolved":0,
                                 "different_atom":0,"same_atom":0,"unresolved":0,"wall_seconds":0.0,
                                 "probe_radius":float(max_r_base),"mode":"BATCHED_ZERO_HIT" if zero_tail_enabled else "DISABLED"}
        cellular_open_endpoint_by_ray={}
        if zero_tail_enabled and zero_ids:
            # Helper consumes only the zero-hit direction subset. It performs one endpoint
            # batch at R_work, then a bounded DComp recovery batch only for unresolved points.
            zd=np.asarray([dirs[i] for i in zero_ids],float)
            try:
                zmap,zev=_qtaim_zero_hit_batched_tail_witness(
                    field,mol,args,A,zd,beta,max_r_base,
                    float(_ias_coverage_meta.get("ias_extent",0.0)),
                    state_fp,mesh_fp,cache_root
                )
                for local_i,rid in enumerate(zero_ids):
                    ev=zmap.get(local_i)
                    if ev is None: continue
                    cellular_open_endpoint_by_ray[int(rid)]=(dict(ev.get("record",{})),dict(ev))
                cellular_open_challenge.update({
                    "resolved":int(zev.get("resolved",0)),
                    "same_atom":int(zev.get("R_WORK_same_atom_authorized",0)),
                    "different_atom":int(len(zev.get("different_atom_ids",[]))),
                    "unresolved":int(zev.get("unresolved",0)),
                    "wall_seconds":float(zev.get("wall_seconds",0.0)),
                })
                # For production routing, only an explicit R_work same-atom label is an
                # open-ray certificate. Midpoint-only evidence never opens the tail.
                args._qtaim_zero_hit_open_authorized=set(
                    int(rid) for rid,(_,ev) in cellular_open_endpoint_by_ray.items()
                    if int(ev.get("label",-1))==int(A) and not bool(ev.get("midpoint_only",False))
                )
                args._qtaim_zero_hit_different_atom=set(
                    int(rid) for rid,(_,ev) in cellular_open_endpoint_by_ray.items()
                    if int(ev.get("label",-1))>=0 and int(ev.get("label",-1))!=int(A)
                )
                cellular_open_challenge["authorized_open_rays"]=len(args._qtaim_zero_hit_open_authorized)
                log(
                    f"QTAIM batched zero-hit tail witness A{A+1}: zero={len(zero_ids)} "
                    f"authorized_open={len(args._qtaim_zero_hit_open_authorized)} "
                    f"different={cellular_open_challenge['different_atom']} "
                    f"unresolved={cellular_open_challenge['unresolved']} "
                    f"wall={cellular_open_challenge['wall_seconds']:.3f}s",
                    "QTAIM"
                )
            except Exception as exc:
                cellular_open_challenge["error"]=f"{type(exc).__name__}: {exc}"
                args._qtaim_zero_hit_open_authorized=set()
                args._qtaim_zero_hit_different_atom=set()
                log(f"QTAIM batched zero-hit witness failed A{A+1}: {type(exc).__name__}: {exc}","WARN")
        else:
            args._qtaim_zero_hit_open_authorized=set()
            args._qtaim_zero_hit_different_atom=set()
        args._qtaim_cellular_open_ray_challenge=dict(cellular_open_challenge)

        # ------------------------------------------------------------------
        # TRUE GEOMETRY-ONLY PREFLIGHT: PER-ATOM RECORD, THEN CONTINUE
        # ------------------------------------------------------------------
        # IMPORTANT:
        #   1) geometry_probe_only must bypass production ray classification/fallbacks
        #      for THIS atom;
        #   2) it must NOT return from _qtaim_build_ray_basin_once yet, because the
        #      compact-open continuation controller needs evidence from ALL active atoms.
        # Returning inside the atom loop would inspect only the first atom and could
        # promote a geometry as clean although later atoms carry different-atom witnesses.
        if bool(geometry_probe_only):
            probe_intersections=int(sum(len(np.asarray(g[0])) for g in ray_geometry))
            probe_open_rays=int(sum(1 for g in ray_geometry if len(g[0])==0))
            probe_atom_records.append({
                "atom_index":int(A),
                "atom_label":f"{mol.atom_pure_symbol(A)}{A+1}",
                "rays":int(len(dirs)),
                "open_rays":probe_open_rays,
                "mesh_intersections":probe_intersections,
                "frontier_endpoint_candidates":int(len(frontier_indices)),
                "frontier_endpoint_candidates_before_cap":int(frontier_all_count),
                "cellular_open_ray_challenge":dict(cellular_open_challenge),
                "auto_local_open_ray_witness":dict(local_open_witness),
                "targeted_hard_endpoint_bootstrap":dict(getattr(args,"_qtaim_targeted_frontier_repair_witness",{}) or {}),
                "hard_failures":0,
                "interval_contract_failures":0,
                "mesh_misses":0,
                "parity_failures":0,
                "endpoint_unresolved":int(cellular_open_challenge.get("unresolved",0)),
                "status":"GEOMETRY_ONLY_PROBE",
            })
            log(
                f"QTAIM IAS GEOMETRY-ONLY PREFLIGHT A{A+1} COMPLETE: "
                f"rays={len(dirs)} intersections={probe_intersections} open={probe_open_rays} "
                f"frontier={len(frontier_indices)}/{frontier_all_count} cellular_different="
                f"{int(cellular_open_challenge.get('different_atom',0))} "
                f"cellular_unresolved={int(cellular_open_challenge.get('unresolved',0))}",
                "QTAIM",
            )
            continue

        # Classification cache: Proaim geometry/intervals are invariant to radial quadrature order
        # at fixed state, IAS mesh, angular grid, beta and Rmax.
        classification_cached_records=None
        classification_cache_key=None
        # R50.2: classification-cache reuse is a per-ray decision. Targeted
        # repair rays bypass cached records later, but their presence must never
        # disable the cache for the other angular lanes.
        classification_cache_enabled=bool(
            getattr(args,"qtaim_ray_classification_cache_enabled",True)
            and not bool(getattr(args,"qtaim_ray_force_full_audit",False))
            and not bool(getattr(args,"qtaim_ray_forensic_dump_enabled",False))
            and not bool(getattr(args,"qtaim_ray_local_tail_authority",False))
        )
        if classification_cache_enabled:
            endpoint_profile={
                "authority":bool(effective_endpoint_authority),
                "endpoint_indices_hash":_qtaim_cache_array_hash(np.asarray(endpoint_indices,dtype=np.int64)),
                "tail_scope":str(getattr(args,"_qtaim_ray_tail_scope_runtime","domain_shell")),
                "cellular_open_ray_challenge":bool(
                    configured_open_ray_mode and
                    bool(getattr(args,"qtaim_ray_cellular_open_ray_challenge",True))
                ),
            }
            classification_cache_key=_qtaim_ray_classification_cache_key(
                args,state_fp,mesh_fp,A,np.asarray(dirs,float),beta,max_r_base,res,endpoint_profile,ang_w
            )
            classification_cached_records=_qtaim_ray_classification_cache_load(
                args,cache_root,classification_cache_key,len(dirs)
            )
            if classification_cached_records is not None:
                log(f"QTAIM ray-classification cache HIT: atom={A+1} rays={len(dirs)}","CACHE")
        parallel_fallback_results={}
        args._qtaim_ray_parallel_fallback_runtime={
            "schema":"qtaim-ray-authority-parallel-v1","enabled":bool(getattr(args,"qtaim_ray_parallel_fallback_enabled",True)),
            "candidate_count":0,"parallelized_count":0,"workers":0,"wall_seconds":0.0,
            "lane_seconds":0.0,"schedule":"NOT_REQUESTED","fallback_reason_counts":{}
        }
        computed_classification_records=[]
        targeted_success_ray_ids=set()
        ray_loop_started=time.perf_counter()
        for idir,(u,wa) in enumerate(zip(dirs,ang_w)):
            if _targeted_manifest_only and int(idir) not in _targeted_ray_ids:
                continue
            args._qtaim_current_ray_index=int(idir)
            ts_i,hit_i=ray_geometry[idir]
            nint=len(ts_i)
            # TOTAL PER-RAY DATAFLOW STATE: initialize every branch-produced value before
            # routing/audit decisions.  This prevents future edits from turning an optional
            # diagnostic route into an UnboundLocalError or stale-value reuse.
            endpoint_result=None
            intervals=None
            rec={}
            frontier_is_current=False
            frontier_authority_current=False
            endpoint_request_allowed=False
            forensic_pick=False
            frontier_audit=False
            tail_handoff_active=False
            tail_zero_crossing_endpoint=False
            zero_intersection_audit=False
            single_crossing_audit=False
            multipath_audit=False
            needs_endpoint=False
            # Proaim/Promega geometry already determines ordinary ray intervals.
            # Endpoint tracing is an audit/fallback tool, not the primary basin
            # classifier. This is the key published architecture: use IAS
            # intersections first and reserve continuous tracing for sparse audits
            # and genuinely ambiguous rays.
            # IAS/Proaim geometry is the production classifier. A ray with no
            # stored IAS crossing is the normal open-ray case and must NOT launch
            # an ODE trace merely because nint == 0. Continuous ascent tracing is
            # reserved for a deterministic sparse audit and for an actual
            # topological disagreement that supplies evidence for capture.
            forensic_atoms=set(map(int,getattr(args,"_qtaim_forensic_problem_atoms",set()) or set()))
            forensic_atom=bool(A in forensic_atoms)
            expensive_audits_enabled=bool(getattr(args,"_qtaim_ray_expensive_audits_enabled",False))
            # Single authoritative gate for endpoint ODE work.
            convergence_stage=bool(getattr(args,"_qtaim_convergence_runtime_stage",False))
            final_endpoint_stage=bool(
                str(getattr(args,"_qtaim_ray_stage_kind","convergence"))=="final_endpoint"
            )
            explicit_conv_endpoint=bool(
                getattr(args,"qtaim_ray_endpoint_audit_all_convergence_stages",False)
            )
            frontier_is_current=bool(int(idir) in frontier_indices)
            frontier_authority_current=bool(frontier_authority_allowed and frontier_is_current)
            args._qtaim_current_ray_frontier=frontier_authority_current
            endpoint_request_allowed=bool(
                final_endpoint_stage
                or (convergence_stage and explicit_conv_endpoint)
                or (convergence_stage and frontier_authority_current)
                or (not convergence_stage and expensive_audits_enabled)
            )
            forensic_pick=(endpoint_request_allowed and forensic_atom and
                           _qtaim_ray_open_multipath_endpoint_audit_pick(u,args))
            frontier_audit=bool(
                endpoint_request_allowed
                and frontier_is_current
                and (
                    bool(getattr(args,"qtaim_ray_frontier_endpoint_audit",DEFAULTS["qtaim_ray_frontier_endpoint_audit"]))
                    or bool(frontier_authority_allowed)
                )
            )
            tail_handoff_active=bool(tail_handoff_context.get("enabled",False))
            tail_zero_crossing_endpoint=bool(endpoint_request_allowed and nint==0 and tail_handoff_active)
            zero_intersection_audit=(
                endpoint_request_allowed and nint==0 and
                (_qtaim_ray_open_multipath_endpoint_audit_pick(u,args) or frontier_audit or forensic_pick)
            )
            single_crossing_audit=(
                endpoint_request_allowed and nint==1 and
                (frontier_authority_current or
                 (not bool(getattr(args,"qtaim_ray_single_crossing_fastpath",True)) or
                  _qtaim_ray_single_crossing_audit_pick(u,args)))
            )
            multipath_audit=(
                endpoint_request_allowed and nint>1 and
                (
                    frontier_authority_current
                    or _qtaim_ray_open_multipath_endpoint_audit_pick(u,args)
                )
            )
            # Tail-handoff paths are already terminated by the explicit low-gradient
            # criterion. Keep IAS/Proaim geometric open-ray classification as the
            # production path; endpoint traces remain sparse diagnostics unless the
            # endpoint audit is explicitly made authoritative.
            needs_endpoint = bool(
                endpoint_request_allowed and
                (zero_intersection_audit or single_crossing_audit or multipath_audit or tail_zero_crossing_endpoint)
            )
            if idir == 0:
                args._qtaim_endpoint_policy_witness={
                    "stage_kind":str(getattr(args,"_qtaim_ray_stage_kind","unknown")),
                    "convergence_stage":bool(convergence_stage),
                    "final_endpoint_stage":bool(final_endpoint_stage),
                    "expensive_audits_enabled":bool(expensive_audits_enabled),
                    "explicit_convergence_endpoint_audit":bool(explicit_conv_endpoint),
                    "full_audit_override":bool(getattr(args,"_qtaim_ray_full_audit_override",False)),
                    "endpoint_request_allowed":bool(endpoint_request_allowed),
                    "frontier_authority_allowed":bool(frontier_authority_allowed),
                }
                log(
                    "QTAIM endpoint execution-spine witness: "
                    f"stage={args._qtaim_endpoint_policy_witness['stage_kind']} "
                    f"convergence={convergence_stage} final={final_endpoint_stage} "
                    f"expensive={expensive_audits_enabled} "
                    f"explicit_conv={explicit_conv_endpoint} "
                    f"full_override={bool(getattr(args,'_qtaim_ray_full_audit_override',False))} "
                    f"request_allowed={endpoint_request_allowed}",
                    "QTAIM",
                )
                if convergence_stage and not endpoint_request_allowed:
                    log(
                        "QTAIM convergence contract: endpoint ODE dispatch HARD-DISABLED; "
                        "IAS/Proaim geometry remains the production basin classifier.",
                        "QTAIM",
                    )
            if needs_endpoint:
                endpoint_indices.append(idir)
                endpoint_points.append(O+float(max_r_base)*np.asarray(u,float))
                frontier_endpoint_count += int(frontier_audit)
                tail_zero_endpoint_requests += int(tail_zero_crossing_endpoint)


        # ------------------------------------------------------------------
        # LOCAL OFF-GRID TAIL WITNESS
        # ------------------------------------------------------------------
        # General Auto/Proaim systems do not continue the IAS to R_work. When
        # zero-hit rays extend beyond the represented IAS, the existing
        # Rodriguez/Chevreau-style off-grid assignment machinery is used first as a
        # cheap routing witness; only unresolved zero-hit rays are escalated through
        # the already-implemented batched authoritative RK45 endpoint classifier.
        # R18: initialized at atom-loop entry; this stage only enriches the witness.
        local_open_by_ray={}
        args._qtaim_natural_open_ray_component_bad_ids=set()
        args._qtaim_natural_open_ray_component_good_ids=set()
        args._qtaim_natural_open_ray_micro_component_good_ids=set()
        args._qtaim_natural_open_ray_micro_component_bad_ids=set()
        args._qtaim_natural_open_ray_component_resolved_nonopen_ids=set()
        args._qtaim_natural_open_ray_micro_recovery={"schema":"qtaim-natural-open-micro-component-ray-recovery-v1","status":"NOT_RUN"}
        _finite_cap_covered=bool(
            float(max_r_base) <= float(_ias_extent) + float(_ias_tol)
        )
        args._qtaim_current_atom_ias_coverage={
            "atom":int(A),
            "represented_radius":float(_ias_extent) if np.isfinite(float(_ias_extent)) else None,
            "ray_cap":float(max_r_base),
            "finite_cap_covered":bool(_finite_cap_covered),
            "incident_family_count":int(_atom_coverage_record.get("incident_family_count",0)),
            "incident_families":list(_atom_coverage_record.get("incident_families",[]) or []),
        }
        _local_probe_enabled=bool(
            getattr(args,"qtaim_ias_auto_open_ray_local_probe_enabled",False)
            or bool(getattr(args,"_qtaim_performance_forensic_mode",False))
            or bool(getattr(args,"qtaim_ray_local_tail_forensics_enabled",False))
        )
        _zero_ids=np.asarray([i for i,g in enumerate(ray_geometry) if (not _targeted_manifest_only or i in _targeted_ray_ids) and len(g[0])==0],dtype=np.int64)
        _ray_domain_authority=dict(getattr(args,"_qtaim_ray_domain_authority",{}) or {})
        _natural_open_domain_allowed=bool(_ray_domain_authority.get("natural_open_domain",False))
        _component_witness_required=bool(_ray_domain_authority.get("zero_hit_component_authority_required",False))
        _natural_plan={"schema":"qtaim-zero-hit-boundary-component-plan-v2","status":"DISABLED",
                       "zero_ids":_zero_ids.tolist(),"boundary_zero_ids":[],"deep_zero_ids":_zero_ids.tolist(),
                       "components":[],"boundary_component_ids":[],"deep_component_ids":[],
                       "representative_ids":[],"all_representative_ids":[],
                       "uncertified_component_ids":[],"component_sizes":[],
                       "component_boundary_flags":[],"adjacency_k":0}
        _natural_probe={"schema":"qtaim-natural-open-component-endpoint-witness-v1",
                        "status":"DISABLED","representatives":[],"safe_components":[],
                        "bad_components":[],"unresolved_components":[],"evidence_by_rep":{}}
        if _component_witness_required and len(_zero_ids):
            _natural_plan=_qtaim_zero_hit_boundary_component_plan(
                ray_geometry,dirs,
                max_components=int(getattr(args,"qtaim_ray_natural_open_boundary_audit_max_components",96)),
                witnesses_per_component=max(
                    1,int(getattr(args,"qtaim_ray_natural_open_component_witnesses_per_component",4))
                )
            )
            _rep_ids=np.asarray(_natural_plan.get("representative_ids",[]) or [],dtype=np.int64)
            _all_reps=[int(x) for x in (_natural_plan.get("all_representative_ids",[]) or [])]
            _selected_reps=set(int(x) for x in _rep_ids.tolist())
            _components=list(_natural_plan.get("components",[]) or [])
            _component_rep_map=dict(_natural_plan.get("component_representative_ids",{}) or {})
            _rep_to_component={}
            for _k,_reps_for_component in _component_rep_map.items():
                try:
                    _ci=int(_k)
                except Exception:
                    continue
                for _rep in list(_reps_for_component or []):
                    _rep_to_component[int(_rep)]=int(_ci)
            # Backward-compatible reconstruction for legacy plans.
            if not _rep_to_component:
                for _ci,_comp in enumerate(_components):
                    cset=set(int(x) for x in _comp)
                    for _rep in _all_reps:
                        if _rep in cset:
                            _rep_to_component[int(_rep)]=int(_ci)

            # Natural-open is a DOMAIN authority, not a blanket ZERO-HIT ownership
            # authority.  Each zero-hit component must have a ray-local endpoint witness.
            # This keeps the electron closure fail-closed while collapsing thousands of
            # zero-hit rays into at most max_components batched representatives.
            _witness_args=_qtaim_clone_namespace(args)
            _witness_args._qtaim_auto_local_open_ray_witness=True
            _witness_args._qtaim_open_component_mode=True
            _witness_args._qtaim_ray_stage_kind="final_endpoint"
            _witness_args.qtaim_ray_endpoint_audit_authoritative=True
            _witness_args._qtaim_frontier_endpoint_authority_active=True
            _witness_args._qtaim_ray_endpoint_audit_effective_authoritative=True
            _witness_args._qtaim_convergence_runtime_stage=False
            _witness_args.qtaim_ray_endpoint_batch_enabled=True
            _witness_args.qtaim_rk45_batch_enabled=True
            _witness_args.qtaim_ray_endpoint_batch_scalar_fallback=True
            _witness_args.qtaim_ray_endpoint_batch_min_points=1
            _witness_args.qtaim_ray_endpoint_batch_size=max(
                16,int(getattr(args,"qtaim_ias_auto_open_ray_local_batch_size",128))
            )
            # Critical worker-state transport: canonical NACP positions are scientifically
            # derived runtime state and must survive the namespace boundary into the
            # component endpoint witness.  Without this transport the witness can fail
            # before any gradient evaluation, as observed in r2 on A2/A7.
            _nreg=getattr(args,"_qtaim_nuclear_attractor_registry",None)
            if isinstance(_nreg,dict):
                _witness_args._qtaim_nuclear_attractor_registry=copy.deepcopy(_nreg)

            # STAGE 0: large connected zero-hit sectors are eligible for a cheap scalar
            # tail witness.  Tiny components remain on the stricter gradient/endpoint route.
            macro_cert=_qtaim_natural_open_macro_component_certificate(_natural_plan,args)
            macro_component_ids=set(int(x) for x in (macro_cert.get("macro_component_ids",[]) or []))
            macro_reps=set(int(x) for x in (macro_cert.get("macro_representative_ids",[]) or []))
            micro_reps=set(int(x) for x in _rep_ids.tolist())-macro_reps
            macro_density_plan=copy.deepcopy(_natural_plan)
            macro_density_plan["representative_ids"]=sorted(macro_reps)
            if macro_reps:
                macro_density_args=_qtaim_clone_namespace(args)
                macro_density_args.qtaim_ray_natural_open_boundary_rho_multiplier=float(
                    getattr(args,"qtaim_ray_natural_open_macro_component_density_multiplier",10.0)
                )
                macro_density=_qtaim_natural_open_boundary_density_probe(
                    field,A,dirs,mol,macro_density_args,macro_density_plan,max_r_base,beta
                )
            else:
                macro_density={"status":"NO_MACRO_COMPONENTS","safe_components":[],"escalate_ids":[],"representatives":[]}
            macro_safe_reps=set(int(x) for x in (macro_density.get("safe_components",[]) or [])) & macro_reps
            macro_failed_reps=(macro_reps-macro_safe_reps)

            # MEDIUM STAGE: gradient-direction owner challenge only for macro density failures
            # and all micro components.  This is deliberately downstream of geometry scale.
            gradient_input_reps=sorted(micro_reps|macro_failed_reps)
            _gradient_probe_enabled=bool(getattr(args,"qtaim_ray_natural_open_component_gradient_probe_enabled",True))
            gradient_probe_plan=copy.deepcopy(_natural_plan)
            gradient_probe_plan["representative_ids"]=gradient_input_reps
            if _gradient_probe_enabled and gradient_input_reps:
                gradient_probe=_qtaim_natural_open_component_gradient_probe(
                    field,A,dirs,mol,args,gradient_probe_plan,max_r_base,_ias_extent,
                    state_fp=state_fp,mesh_fp=mesh_fp
                )
            else:
                gradient_probe={"schema":"qtaim-natural-open-component-gradient-probe-v1","status":"DISABLED_OR_EMPTY",
                                "representatives":gradient_input_reps,"safe_rep_ids":[],
                                "different_rep_ids":[],"escalate_rep_ids":gradient_input_reps,
                                "rows":[],"cache_hit":False}
            gradient_safe_reps=set(int(x) for x in (gradient_probe.get("safe_rep_ids",[]) or []))
            gradient_diff_reps=set(int(x) for x in (gradient_probe.get("different_rep_ids",[]) or []))
            gradient_escalate_reps=set(int(x) for x in (gradient_probe.get("escalate_rep_ids",[]) or []))
            _gradient_rows=list(gradient_probe.get("rows",[]) or []) if isinstance(gradient_probe,dict) else []
            _gradient_counts={
                "SELF_SAFE":sum(1 for r in _gradient_rows if r.get("decision")=="SELF_SAFE"),
                "FOREIGN_OWNER":sum(1 for r in _gradient_rows if r.get("decision")=="FOREIGN_OWNER"),
                "ESCALATE":sum(1 for r in _gradient_rows if r.get("decision")=="ESCALATE"),
            }
            log(
                f"QTAIM NATURAL-OPEN MACRO COMPONENT A{A+1}: components={int(macro_cert.get('macro_component_count',0))} "
                f"macro_rays={int(macro_cert.get('macro_component_ray_count',0))} "
                f"density_safe={len(macro_safe_reps)} density_escalate={len(macro_failed_reps)} "
                f"min_size={int(macro_cert.get('effective_min_size',0))}",
                "QTAIM" if macro_safe_reps else "INFO"
            )
            log(
                f"QTAIM NATURAL-OPEN COMPONENT GRADIENT A{A+1}: "
                f"reps={len(gradient_input_reps)} self_safe={_gradient_counts['SELF_SAFE']} "
                f"foreign={_gradient_counts['FOREIGN_OWNER']} escalate={_gradient_counts['ESCALATE']} "
                f"cache_hit={bool(gradient_probe.get('cache_hit',False))} "
                f"status={gradient_probe.get('status','UNKNOWN')}",
                "QTAIM" if (_gradient_counts["SELF_SAFE"] or _gradient_counts["FOREIGN_OWNER"]) else "INFO"
            )
            component_cap=max(1,int(getattr(args,"qtaim_ray_natural_open_component_max_expensive_reps",24)))
            component_escalate_all=sorted(gradient_diff_reps|gradient_escalate_reps)
            component_escalate_selected=component_escalate_all[:component_cap]
            component_escalate_capped=component_escalate_all[component_cap:]

            # Transport exact NACP state only into the expensive endpoint path.  The medium
            # owner challenge intentionally has no NACP dependency.
            _witness_args=_qtaim_clone_namespace(args)
            _witness_args._qtaim_auto_local_open_ray_witness=True
            _witness_args._qtaim_open_component_mode=True
            _witness_args._qtaim_ray_stage_kind="final_endpoint"
            _witness_args.qtaim_ray_endpoint_audit_authoritative=True
            _witness_args._qtaim_frontier_endpoint_authority_active=True
            _witness_args._qtaim_ray_endpoint_audit_effective_authoritative=True
            _witness_args._qtaim_convergence_runtime_stage=False
            _witness_args.qtaim_ray_endpoint_batch_enabled=True
            _witness_args.qtaim_rk45_batch_enabled=True
            _witness_args.qtaim_ray_endpoint_batch_scalar_fallback=True
            _witness_args.qtaim_ray_endpoint_batch_min_points=1
            _witness_args.qtaim_ray_endpoint_batch_size=max(
                16,int(getattr(args,"qtaim_ias_auto_open_ray_local_batch_size",128))
            )
            _nreg=getattr(args,"_qtaim_nuclear_attractor_registry",None)
            if isinstance(_nreg,dict):
                _witness_args._qtaim_nuclear_attractor_registry=copy.deepcopy(_nreg)

            try:
                if component_escalate_selected:
                    _component_witness=_qtaim_auto_open_ray_local_partition_witness(
                        field,A,np.asarray(component_escalate_selected,dtype=np.int64),dirs,beta,max_r_base,_ias_extent,mol,_witness_args,
                        state_fp=state_fp,mesh_fp=mesh_fp
                    )
                else:
                    _component_witness={
                        "schema":"qtaim-auto-local-open-ray-witness-v1","status":"NO_EXPENSIVE_STAGE","PASS":True,
                        "input_rays":0,"safe_ray_indices":[],"different_atom_ray_indices":[],"unresolved_ray_indices":[],
                        "endpoint_evidence_by_ray":{},"probe_rows_by_ray":{},"stages":[]
                    }
            except Exception as _wex:
                _component_witness={
                    "schema":"qtaim-auto-local-open-ray-witness-v1","status":"ERROR","PASS":False,
                    "input_rays":int(len(component_escalate_selected)),"safe_ray_indices":[],
                    "different_atom_ray_indices":[],"unresolved_ray_indices":list(map(int,component_escalate_selected)),
                    "endpoint_evidence_by_ray":{},"probe_rows_by_ray":{},"error":f"{type(_wex).__name__}: {_wex}",
                }

            safe_reps=set(int(x) for x in gradient_safe_reps) | set(int(x) for x in macro_safe_reps)
            diff_reps=set(int(x) for x in gradient_diff_reps)
            unresolved_reps=set(int(x) for x in component_escalate_capped)
            safe_reps_w=set(int(x) for x in (_component_witness.get("safe_ray_indices",[]) or []))
            diff_reps_w=set(int(x) for x in (_component_witness.get("different_atom_ray_indices",[]) or []))
            unresolved_reps_w=set(int(x) for x in (_component_witness.get("unresolved_ray_indices",[]) or []))
            safe_reps |= safe_reps_w
            diff_reps |= diff_reps_w
            unresolved_reps |= unresolved_reps_w
            evidence_by_rep=dict(_component_witness.get("endpoint_evidence_by_ray",{}) or {})
            safe_components=[]; bad_components=[]; unresolved_components=[]
            # Component ownership is conjunctive over all selected witnesses.
            # One safe direction can never authorize a whole zero-hit component.
            for _ci_str,_reps_for_component in _component_rep_map.items():
                try:
                    _ci=int(_ci_str)
                except Exception:
                    continue
                _reps_for_component=set(int(x) for x in (_reps_for_component or []))
                _selected_component_reps=_reps_for_component & _selected_reps
                if not _selected_component_reps:
                    continue
                if _selected_component_reps & diff_reps:
                    bad_components.append(int(_ci))
                elif _selected_component_reps <= safe_reps and len(_selected_component_reps)==len(_reps_for_component):
                    safe_components.append(int(_ci))
                else:
                    unresolved_components.append(int(_ci))

            # Components over the representative cap are never implicitly authorized.
            cap_bad=[int(ci) for ci in _natural_plan.get("uncertified_component_ids",[]) or []]
            bad_set=set(bad_components)|set(cap_bad)|set(unresolved_components)

            # R8 residual recovery: run the existing authoritative local endpoint witness
            # ray-by-ray only for still-untrusted MICRO components. This is bounded and
            # preserves fail-closed semantics; no representative endpoint or label is cloned.
            micro_component_ids=set(range(len(_components)))-macro_component_ids
            micro_bad_component_ids=sorted(int(ci) for ci in (bad_set & micro_component_ids))
            micro_residual_ray_ids=sorted({int(rid) for ci in micro_bad_component_ids for rid in _components[int(ci)]})
            micro_recovery_cap=max(1,int(getattr(args,"qtaim_ray_natural_open_micro_component_max_rays",256)))
            micro_recovery={
                "schema":"qtaim-natural-open-micro-component-ray-recovery-v1",
                "status":"NOT_REQUIRED" if not micro_residual_ray_ids else "PENDING",
                "input_rays":int(len(micro_residual_ray_ids)),"cap":int(micro_recovery_cap),
                "component_ids":micro_bad_component_ids,"safe_ray_indices":[],
                "different_atom_ray_indices":[],"unresolved_ray_indices":list(micro_residual_ray_ids),
                "endpoint_evidence_by_ray":{},"probe_rows_by_ray":{},
            }
            if micro_residual_ray_ids:
                if len(micro_residual_ray_ids)>micro_recovery_cap:
                    micro_recovery["status"]="CAP_EXCEEDED"
                    micro_recovery["error"]="bounded micro-component recovery cap exceeded"
                else:
                    _micro_args=_qtaim_clone_namespace(_witness_args)
                    _micro_args._qtaim_recovery_subset_mode=True
                    try:
                        micro_recovery=dict(_qtaim_auto_open_ray_local_partition_witness(
                            field,A,np.asarray(micro_residual_ray_ids,dtype=np.int64),dirs,beta,max_r_base,
                            _ias_extent,mol,_micro_args,state_fp=state_fp,mesh_fp=mesh_fp
                        ) or {})
                        micro_recovery["schema"]="qtaim-natural-open-micro-component-ray-recovery-v1"
                        micro_recovery["cap"]=int(micro_recovery_cap)
                        micro_recovery["component_ids"]=micro_bad_component_ids
                    except Exception as _mex:
                        micro_recovery={
                            "schema":"qtaim-natural-open-micro-component-ray-recovery-v1","status":"ERROR",
                            "input_rays":int(len(micro_residual_ray_ids)),"cap":int(micro_recovery_cap),
                            "component_ids":micro_bad_component_ids,"safe_ray_indices":[],
                            "different_atom_ray_indices":[],"unresolved_ray_indices":list(map(int,micro_residual_ray_ids)),
                            "endpoint_evidence_by_ray":{},"probe_rows_by_ray":{},
                            "error":f"{type(_mex).__name__}: {_mex}",
                        }
                    micro_safe=set(int(x) for x in (micro_recovery.get("safe_ray_indices",[]) or []))
                    micro_diff=set(int(x) for x in (micro_recovery.get("different_atom_ray_indices",[]) or []))
                    micro_unresolved=set(int(x) for x in (micro_recovery.get("unresolved_ray_indices",[]) or []))
                    args._qtaim_natural_open_ray_micro_component_good_ids=set(micro_safe)
                    args._qtaim_natural_open_ray_micro_component_bad_ids=set(micro_diff|micro_unresolved)
                    local_open_by_ray.update({int(i):True for i in micro_safe})
                    merged_ev=dict(local_open_witness.get("endpoint_evidence_by_ray",{}) or {})
                    merged_rows=dict(local_open_witness.get("probe_rows_by_ray",{}) or {})
                    merged_ev.update(dict(micro_recovery.get("endpoint_evidence_by_ray",{}) or {}))
                    merged_rows.update(dict(micro_recovery.get("probe_rows_by_ray",{}) or {}))
                    local_open_witness["endpoint_evidence_by_ray"]=merged_ev
                    local_open_witness["probe_rows_by_ray"]=merged_rows
                    local_open_witness["micro_component_recovery"]=dict(micro_recovery)
                    args._qtaim_natural_open_ray_micro_recovery=dict(micro_recovery)
                    args._qtaim_natural_open_ray_component_good_ids.update(micro_safe)
                    args._qtaim_natural_open_ray_component_bad_ids.difference_update(micro_safe)

            # Publish the complete residual-micro recovery ledger even when no residual
            # was needed or the bounded cap rejected dispatch.  This prevents a stale
            # stage-local namespace from being mistaken for successful recovery.
            args._qtaim_natural_open_ray_micro_recovery=dict(micro_recovery)
            good_components=[ci for ci in range(len(_components)) if ci not in bad_set]

            for _ci in good_components:
                args._qtaim_natural_open_ray_component_good_ids.update(int(i) for i in _components[_ci])
            _micro_safe_for_bad=set(getattr(args,"_qtaim_natural_open_ray_micro_component_good_ids",set()) or set())
            for _ci in sorted(bad_set):
                if 0 <= int(_ci) < len(_components):
                    args._qtaim_natural_open_ray_component_bad_ids.update(
                        int(i) for i in _components[int(_ci)] if int(i) not in _micro_safe_for_bad
                    )

            # Map any explicit different-atom representative back to the exact repair
            # machinery, but never clone the representative's endpoint radius to the whole
            # component.  The non-representative rays remain unresolved until a certified IAS
            # crossing is obtained; no proximity assignment is introduced.
            _natural_probe={
                "schema":"qtaim-natural-open-component-endpoint-witness-v1",
                "status":"PASS" if not unresolved_components and not cap_bad else "PARTIAL",
                "representatives":sorted(int(x) for x in _selected_reps),
                "safe_components":sorted(int(x) for x in set(safe_components)),
                "bad_components":sorted(int(x) for x in set(bad_components)|set(cap_bad)),
                "unresolved_components":sorted(int(x) for x in set(unresolved_components)),
                "safe_rep_ids":sorted(int(x) for x in safe_reps),
                "different_rep_ids":sorted(int(x) for x in diff_reps),
                "unresolved_rep_ids":sorted(int(x) for x in unresolved_reps),
                "evidence_by_rep":evidence_by_rep,
                "witness":dict(_component_witness),
            }

            # Propagate exact-repair evidence only for the representatives for which it was
            # actually obtained.
            local_open_witness=dict(_component_witness)
            local_open_witness.update({
                "component_mode":True,
                "natural_open_domain":True,
                "component_plan":dict(_natural_plan),
                "macro_component_certificate":dict(macro_cert),
                "macro_density_probe":dict(macro_density),
                "macro_safe_reps":sorted(int(x) for x in macro_safe_reps),
                "macro_failed_reps":sorted(int(x) for x in macro_failed_reps),
                "component_endpoint_authority":dict(_natural_probe),
                "component_gradient_probe":dict(gradient_probe),
                "component_gradient_probe_enabled":bool(_gradient_probe_enabled),
                "component_gradient_safe_reps":sorted(int(x) for x in gradient_safe_reps),
                "component_gradient_foreign_reps":sorted(int(x) for x in gradient_diff_reps),
                "component_gradient_input_reps":sorted(int(x) for x in gradient_input_reps),
                "component_gradient_escalated_reps":sorted(int(x) for x in component_escalate_selected),
                "component_gradient_escalation_capped_reps":sorted(int(x) for x in component_escalate_capped),
                "component_good_ray_count":int(len(getattr(args,"_qtaim_natural_open_ray_component_good_ids",set()) or set())),
                "component_bad_ray_count":int(len(getattr(args,"_qtaim_natural_open_ray_component_bad_ids",set()) or set())),
                "micro_recovery_safe_ray_count":int(len(getattr(args,"_qtaim_natural_open_ray_micro_component_good_ids",set()) or set())),
                "micro_recovery_bad_ray_count":int(len(getattr(args,"_qtaim_natural_open_ray_micro_component_bad_ids",set()) or set())),
                "micro_component_recovery":dict(getattr(args,"_qtaim_natural_open_ray_micro_recovery",{}) or {}),
                "safe_component_count":int(len(set(safe_components))),
                "bad_component_count":int(len(set(bad_set))),
                "unresolved_component_count":int(len(set(unresolved_components))),
                "scientific_role":"RAY_LOCAL_COMPONENT_OWNERSHIP_WITNESS",
            })
            local_open_by_ray.update({
                int(i):True
                for i in getattr(args,"_qtaim_natural_open_ray_component_good_ids",set())
            })
        elif _local_probe_enabled and not _finite_cap_covered and len(_zero_ids):
            # Legacy fallback only applies when the IAS natural-open domain authority is
            # absent.  A complete natural-open domain NEVER falls through to this whole-
            # population witness.
            local_open_witness=_qtaim_auto_open_ray_local_partition_witness(
                field,A,_zero_ids,dirs,beta,max_r_base,_ias_extent,mol,args,
                state_fp=state_fp,mesh_fp=mesh_fp
            )
            safe_local_ids=list(local_open_witness.get("safe_ray_indices",[]) or [])
            local_open_by_ray={int(i):True for i in safe_local_ids}
        local_tail_route_by_ray={}; local_tail_endpoint_by_ray={}

        # R39: targeted frontier recovery consumes the exact hard-ray manifest
        # from the completed baseline. The witness remains diagnostic/routing
        # evidence; only the subsequent topological capture can alter intervals.
        _targeted_manifest_by_atom=getattr(
            args,"_qtaim_targeted_geometry_repair_ids_by_atom",{}) or {}
        _targeted_manifest_ids=set(
            int(x) for x in (_targeted_manifest_by_atom.get(str(int(A)),[]) or [])
            if 0 <= int(x) < len(dirs)
        )
        args._qtaim_targeted_geometry_repair_ids=frozenset(_targeted_manifest_ids)
        if _targeted_manifest_ids:
            _targeted_witness=_qtaim_auto_open_ray_local_partition_witness(
                field,A,sorted(_targeted_manifest_ids),dirs,beta,max_r_base,_ias_extent,mol,args,
                state_fp=state_fp,mesh_fp=mesh_fp
            )
            _tev=dict(_targeted_witness.get("endpoint_evidence_by_ray",{}) or {})
            _trows=dict(_targeted_witness.get("probe_rows_by_ray",{}) or {})
            for _rid in sorted(_targeted_manifest_ids):
                _ev=dict(_tev.get(str(_rid),{}) or {})
                if str(_ev.get("routing_class",""))!="EXACT_REPAIR":
                    continue
                _cands=list(_trows.get(str(_rid),[]) or [])
                _fp=_ev.get("final_probe")
                if isinstance(_fp,dict):
                    _cands.append(_fp)
                for _row in _cands:
                    try:
                        _lab=int(_row.get("label",-1))
                    except Exception:
                        _lab=-1
                    _tr=_row.get("trace")
                    if _lab>=0 and _lab!=int(A) and isinstance(_tr,dict):
                        local_tail_route_by_ray[int(_rid)]="EXACT_REPAIR"
                        local_tail_endpoint_by_ray[int(_rid)]=(
                            _lab,dict(_tr),float(_row.get("radius",max_r_base))
                        )
                        break
            args._qtaim_targeted_frontier_repair_witness=dict(_targeted_witness)

            # CAUSE FIX: every ray admitted by the authoritative hard-ray
            # manifest gets one direct R_work endpoint bootstrap before EXACT_REPAIR
            # routing is finalized. Only a foreign NUCLEAR or SEED_CAPTURE endpoint can
            # promote that same manifest ray; no proximity/nearest-atom inference is used.
            _targeted_hard_endpoint_bootstrap=[]
            _A_origin=np.asarray(mol.atom_coord(A),float)
            _pending_boot=[int(_rid) for _rid in sorted(_targeted_manifest_ids) if int(_rid) not in local_tail_endpoint_by_ray]
            if _pending_boot:
                _boot_points=np.asarray([
                    _A_origin+float(max_r_base)*np.asarray(dirs[int(_rid)],float)
                    for _rid in _pending_boot
                ],float)
                try:
                    _boot_results=_qtaim_ray_trace_labels_batch(field,_boot_points,mol,args,authoritative_fallback=True)
                except Exception:
                    _boot_results=[]
                if len(_boot_results)!=len(_pending_boot):
                    _boot_results=[]
                for _rid,_res in zip(_pending_boot,_boot_results):
                    try:
                        _lab,_tr=_qtaim_normalize_endpoint_result(_res)
                        _lab=int(_lab); _tr=dict(_tr or {})
                        _status=str(_tr.get("status","" )).upper()
                    except Exception:
                        _lab=-1; _tr={}; _status="UNRESOLVED"
                    _foreign=bool(_lab>=0 and _lab!=int(A) and _status in {"NUCLEAR","SEED_CAPTURE"})
                    _targeted_hard_endpoint_bootstrap.append({"ray":int(_rid),"label":_lab,"status":_status,
                                                              "foreign":_foreign,"radius":float(max_r_base),
                                                              "method":"BATCH_ENDPOINT_CLASSIFIER"})
                    if _foreign:
                        local_tail_route_by_ray[int(_rid)]="EXACT_REPAIR"
                        local_tail_endpoint_by_ray[int(_rid)]=(_lab,_tr,float(max_r_base))

                # Rare unresolved multi-hit endpoints get a bounded off-grid Silvi/RK2
                # rescue.  This is an existing gradient-ascent classifier, not a nearest-
                # nucleus ownership rule.  Only NUCLEAR/SEED_CAPTURE termination is admissible.
                _still=[int(_rid) for _rid in _pending_boot if int(_rid) not in local_tail_endpoint_by_ray]
                if _still:
                    try:
                        _silvi_args=_qtaim_clone_namespace(args)
                        _silvi_args.grid_max_steps=min(int(getattr(args,"grid_max_steps",4000)),256)
                        _silvi_args.qtaim_trace_low_gradient_max_steps=min(int(getattr(args,"qtaim_trace_low_gradient_max_steps",256)),64)
                        _silvi_args.qtaim_trace_stagnation_window=min(int(getattr(args,"qtaim_trace_stagnation_window",64)),32)
                        _silvi_points=np.asarray([
                            _A_origin+float(max_r_base)*np.asarray(dirs[int(_rid)],float)
                            for _rid in _still
                        ],float)
                        _slab,_sstep,_sarclen,_smeta=_trace_grid_block_silvi_rk2(
                            field,_silvi_points,mol.atom_coords(),_silvi_args
                        )
                    except Exception:
                        _slab=np.full(len(_still),-1,np.int32); _sstep=np.zeros(len(_still),np.int32); _sarclen=np.zeros(len(_still),float); _smeta={}
                    _status_list=list((_smeta or {}).get("status_by_point",[]) or [])
                    _endpoint_rows={int(x.get("ray")) : x for x in _targeted_hard_endpoint_bootstrap if isinstance(x,dict)}
                    for _j,_rid in enumerate(_still):
                        _lab=int(_slab[_j]) if _j<len(_slab) else -1
                        _sst=str(_status_list[_j]).upper() if _j<len(_status_list) else "UNRESOLVED"
                        _foreign=bool(_lab>=0 and _lab!=int(A) and _sst in {"NUCLEAR","SEED_CAPTURE"})
                        _row=_endpoint_rows.get(int(_rid),{"ray":int(_rid)})
                        _row.update({"label":_lab,"status":_sst,"foreign":_foreign,"radius":float(max_r_base),
                                     "method":"SILVI_RK2_TARGETED_RESCUE","steps":int(_sstep[_j]) if _j<len(_sstep) else 0,
                                     "arclength":float(_sarclen[_j]) if _j<len(_sarclen) else 0.0})
                        if _row not in _targeted_hard_endpoint_bootstrap:
                            _targeted_hard_endpoint_bootstrap.append(_row)
                        if _foreign:
                            _tr={"status":"NUCLEAR" if _sst=="NUCLEAR" else "SEED_CAPTURE",
                                 "atom":int(_lab),"endpoint_type":"TARGETED_SILVI_RK2","steps":_row["steps"],
                                 "arclength":_row["arclength"]}
                            local_tail_route_by_ray[int(_rid)]="EXACT_REPAIR"
                            local_tail_endpoint_by_ray[int(_rid)]=(_lab,_tr,float(max_r_base))
            args._qtaim_targeted_hard_endpoint_bootstrap=list(_targeted_hard_endpoint_bootstrap)
            if _targeted_hard_endpoint_bootstrap:
                _ready_boot=sum(bool(x.get("foreign",False)) for x in _targeted_hard_endpoint_bootstrap)
                log(
                    f"QTAIM TARGETED HARD-RAY ENDPOINT BOOTSTRAP A{A+1}: "
                    f"requested={len(_targeted_hard_endpoint_bootstrap)} foreign_ready={_ready_boot} "
                    f"same_or_unresolved={len(_targeted_hard_endpoint_bootstrap)-_ready_boot}",
                    "QTAIM" if _ready_boot else "WARN"
                )
        else:
            args._qtaim_targeted_frontier_repair_witness={}
            args._qtaim_targeted_hard_endpoint_bootstrap=[]

        try:
            _evmap=dict(local_open_witness.get("endpoint_evidence_by_ray",{}) or {})
            _rowsmap=dict(local_open_witness.get("probe_rows_by_ray",{}) or {})
            for _rid in _zero_ids.tolist():
                _ev=dict(_evmap.get(str(int(_rid)),{}) or {})
                _route=str(_ev.get("routing_class","UNRESOLVED"))
                # foreign-endpoint evidence from the generic local-open witness
                # is diagnostic unless this ray was independently admitted by the explicit
                # hard-ray frontier-repair manifest.  Without this firewall a polyatomic
                # zero-hit witness can promote many ordinary rays into the expensive
                # EXACT_REPAIR lane even though they are not part of the authoritative
                # Problem-Atom delta.
                _production_route = (
                    "EXACT_REPAIR" if (_route=="EXACT_REPAIR" and int(_rid) in _targeted_manifest_ids)
                    else ("UNRESOLVED" if _route=="EXACT_REPAIR" else _route)
                )
                local_tail_route_by_ray[int(_rid)]=_production_route
                if _route=="EXACT_REPAIR" and int(_rid) in _targeted_manifest_ids:
                    _repair_candidates=list(_rowsmap.get(str(int(_rid)),[]) or [])
                    _final_probe=_ev.get("final_probe")
                    if isinstance(_final_probe,dict):
                        # final_probe is part of the witness contract and remains available
                        # even when a compact probe-row serializer omitted the nested trace.
                        _repair_candidates.append(_final_probe)
                    for _row in _repair_candidates:
                        try:
                            _lab=int(_row.get("label",-1))
                        except Exception:
                            _lab=-1
                        if _lab>=0 and _lab!=int(A):
                            _tr=_row.get("trace")
                            if isinstance(_tr,dict):
                                local_tail_endpoint_by_ray[int(_rid)]=(_lab,dict(_tr),float(_row.get("radius",max_r_base)))
                                break
        except Exception:
            local_tail_route_by_ray={}; local_tail_endpoint_by_ray={}

        # R39 precedence rule: targeted hard-ray evidence is authoritative routing
        # input for this bounded recovery transaction. Re-apply it after the legacy
        # zero-hit map so an ordinary local-open witness cannot overwrite an EXACT_REPAIR
        # decision on a ray that was already proven structurally problematic.
        _tev=dict(getattr(args,"_qtaim_targeted_frontier_repair_witness",{}).get(
            "endpoint_evidence_by_ray",{}) or {})
        _trows=dict(getattr(args,"_qtaim_targeted_frontier_repair_witness",{}).get(
            "probe_rows_by_ray",{}) or {})
        for _rid in sorted(_targeted_manifest_ids):
            _ev=dict(_tev.get(str(_rid),{}) or {})
            if str(_ev.get("routing_class",""))!="EXACT_REPAIR":
                continue
            _cands=list(_trows.get(str(_rid),[]) or [])
            _fp=_ev.get("final_probe")
            if isinstance(_fp,dict):
                _cands.append(_fp)
            for _row in _cands:
                try:
                    _lab=int(_row.get("label",-1))
                except Exception:
                    _lab=-1
                _tr=_row.get("trace")
                if _lab>=0 and _lab!=int(A) and isinstance(_tr,dict):
                    local_tail_route_by_ray[int(_rid)]="EXACT_REPAIR"
                    local_tail_endpoint_by_ray[int(_rid)]=(
                        _lab,dict(_tr),float(_row.get("radius",max_r_base))
                    )
                    break

        # Component ownership invariant: only rays explicitly authorized by the component
        # witness may be treated as OPEN in an unrepresented natural tail. A natural-open
        # DOMAIN certificate alone is insufficient to promote the zero-hit population.
        # Component ownership is needed only for zero-hit rays beyond the finite IAS.
        # If the selected ray cap is already covered, an open ray is within the certified
        # finite domain and must not be rejected merely because no tail component witness
        # was requested or constructed.
        _component_witness_required=bool(
            _natural_open_domain_allowed and not finite_cap_covered and len(_zero_ids)
        )
        if _component_witness_required:
            _good_component_ids=set(getattr(args,"_qtaim_natural_open_ray_component_good_ids",set()) or set())
            _bad_component_ids=set(getattr(args,"_qtaim_natural_open_ray_component_bad_ids",set()) or set())
            _overlap=_good_component_ids & _bad_component_ids
            if _overlap:
                raise RuntimeError(
                    f"QTAIM natural-open component authority overlap: {len(_overlap)} rays"
                )
            if not _good_component_ids and len(_zero_ids) and not bool(_natural_plan.get("uncertified_component_ids",[])):
                # No component may become OPEN merely because the global envelope is PASS.
                local_open_witness["status"]="NO_COMPONENT_AUTHORITY"
        args._qtaim_auto_local_open_ray_witness=dict(local_open_witness)
        log(
            f"QTAIM AUTO LOCAL OPEN-TAIL WITNESS A{A+1}: "
            f"enabled={_local_probe_enabled} zero_rays={len(_zero_ids)} "
            f"components={int(_natural_plan.get('component_count',0) or 0)} "
            f"witness_representatives={len(_natural_plan.get('representative_ids',[]) or [])} "
            f"ias_extent={_ias_extent:.6f} rwork={float(max_r_base):.6f} "
            f"same={int(local_open_witness.get('same_atom',0))} "
            f"different={int(local_open_witness.get('different_atom',0))} "
            f"unresolved={int(local_open_witness.get('unresolved',0))} "
            f"PASS={bool(local_open_witness.get('PASS',False))} stages={local_open_witness.get('stages',[]) if isinstance(local_open_witness,dict) else []}",
            "QTAIM" if bool(local_open_witness.get("PASS",False)) else "INFO"
        )
        _diag_exact=[]
        try:
            for _rid in sorted(int(i) for i in local_tail_route_by_ray if str(local_tail_route_by_ray.get(i,""))=="EXACT_REPAIR")[:8]:
                _ev=dict(local_open_witness.get("endpoint_evidence_by_ray",{}).get(str(_rid),{}) or {})
                _fp=dict(_ev.get("final_probe",{}) or {})
                _diag_exact.append({
                    "ray":int(_rid),
                    "endpoint_label":int(_fp.get("label",-1)),
                    "endpoint_status":str(_fp.get("status")),
                    "endpoint_radius":float(_fp.get("radius",max_r_base)),
                    "routing_class":str(_ev.get("routing_class")),
                })
        except Exception:
            _diag_exact=[]
        if _diag_exact:
            log(
                f"QTAIM EXACT-REPAIR ENDPOINT WITNESS A{A+1}: records={_diag_exact}",
                "WARN"
            )

        args._qtaim_local_tail_exact_repair_ids=frozenset(
            int(i) for i,r in local_tail_route_by_ray.items() if str(r)=="EXACT_REPAIR"
        )
        _exact_repair_ids=set(args._qtaim_local_tail_exact_repair_ids)
        _exact_repair_ready=set(int(i) for i in local_tail_endpoint_by_ray.keys())
        _exact_repair_missing=_exact_repair_ids-_exact_repair_ready
        if _exact_repair_ids:
            log(
                f"QTAIM EXACT-REPAIR HANDOFF A{A+1}: identified={len(_exact_repair_ids)} "
                f"endpoint_ready={len(_exact_repair_ready & _exact_repair_ids)} "
                f"endpoint_missing={len(_exact_repair_missing)}",
                "QTAIM" if not _exact_repair_missing else "WARN"
            )

        # Production diagnostic ledger: exact evidence used to decide whether the
        # finite IAS behaves like Proaim for this angular grid.
        geom_hist={}
        for _g,_h in ray_geometry:
            _k=int(len(_g)); geom_hist[str(_k)]=geom_hist.get(str(_k),0)+1
        log(
            f"QTAIM IAS RAY GEOMETRY A{A+1}: total={len(ray_geometry)} "
            f"angular_rule={angular_rule} frontier_detector=SPHERICAL "
            f"crossing_hist={geom_hist} frontier_all={frontier_all_count} "
            f"frontier_selected={len(frontier_indices)} frontier_authority={frontier_authority_allowed} "
            f"endpoint_requested_prebatch={len(endpoint_indices)} "
            f"ias_extent={float(_ias_coverage_meta.get('ias_extent',_ias_coverage_meta.get('actual_radius',0.0))):.6f} "
            f"ray_cap={max_r_base:.6f}",
            "QTAIM"
        )
        # Freeze component membership once per atom. Rebuilding Python sets for every
        # angular lane is pure interpreter overhead and cannot add scientific evidence.
        args._qtaim_natural_open_ray_component_good_set=frozenset(
            int(i) for i in (getattr(args,"_qtaim_natural_open_ray_component_good_ids",set()) or set())
        )
        args._qtaim_natural_open_ray_component_bad_set=frozenset(
            int(i) for i in (getattr(args,"_qtaim_natural_open_ray_component_bad_ids",set()) or set())
        )

        args._qtaim_local_tail_endpoint_ready_ids=frozenset(
            int(i) for i in local_tail_endpoint_by_ray.keys()
            if int(i) in getattr(args,"_qtaim_local_tail_exact_repair_ids",frozenset())
        )

        # immutable endpoint evidence payload for parallel EXACT_REPAIR lanes.
        args._qtaim_local_tail_endpoint_payload_by_ray={
            int(i):(int(v[0]),dict(v[1]),float(v[2]))
            for i,v in local_tail_endpoint_by_ray.items()
            if isinstance(v,(tuple,list)) and len(v)>=3
            and int(i) in getattr(args,"_qtaim_local_tail_exact_repair_ids",frozenset())
        }

        # Preserve cache reuse for every non-targeted ray.
        # In targeted manifest mode, ONLY authoritative hard-ray manifest IDs may
        # bypass cached classification or enter the parallel executor. Local
        # EXACT_REPAIR diagnostics outside that manifest are not executable recovery
        # work and must never enlarge the targeted workset.
        _classification_cache_bypass_ids=set(int(x) for x in _targeted_manifest_ids)
        if not _targeted_manifest_only:
            _classification_cache_bypass_ids.update(
                int(x) for x in getattr(args,"_qtaim_local_tail_exact_repair_ids",frozenset())
            )

        # schedule only after the current atom's
        # natural-open component authority and exact-repair IDs are finalized. The
        # previous placement ran before these sets were populated, so it used stale
        # authority from the preceding atom and redundantly submitted hundreds of
        # rays that the production loop immediately recognized as fast/open.
        # Classification cache state is already known, endpoint cache is complete,
        # and all ray geometry is immutable at this point, so moving this block changes
        # scheduling only, not scientific classification.
        if (
            bool(getattr(args,"qtaim_ray_parallel_fallback_enabled",True))
            and (classification_cached_records is None or bool(_classification_cache_bypass_ids))
        ):
            _targeted_only = bool(_targeted_manifest_only)
            if _targeted_only and _classification_cache_bypass_ids:
                _parallel_eligible = set(_classification_cache_bypass_ids)
            else:
                _parallel_eligible = (
                    None if classification_cached_records is None
                    else set(_classification_cache_bypass_ids)
                )
            parallel_fallback_results = _qtaim_parallel_authoritative_ray_fallbacks(
                field,A,dirs,beta,max_r_base,ray_geometry,endpoint_cache,
                frontier_indices,frontier_authority_allowed,backend,mol,
                (tri0,tri1,tri2),args,eligible_ray_ids=_parallel_eligible
            )
            if _targeted_manifest_only:
                _unexpected_parallel_ids=sorted(
                    int(x) for x in parallel_fallback_results
                    if int(x) not in set(int(y) for y in _targeted_manifest_ids)
                )
                if _unexpected_parallel_ids:
                    raise RuntimeError(
                        f"QTAIM targeted parallel eligibility escaped manifest: "
                        f"atom={A+1} unexpected={_unexpected_parallel_ids[:32]} "
                        f"manifest_count={len(_targeted_manifest_ids)}"
                    )
        _pf_runtime=dict(getattr(args,"_qtaim_ray_parallel_fallback_runtime",{}) or {})
        if _pf_runtime.get("candidate_count",0) or _pf_runtime.get("deferred_exact_repair_count",0):
            log(
                f"QTAIM ray fallback scheduler A{A+1}: candidates={int(_pf_runtime.get('candidate_count',0))} "
                f"parallelized={int(_pf_runtime.get('parallelized_count',0))} "
                f"workers={int(_pf_runtime.get('workers',0))} "
                f"wall={float(_pf_runtime.get('wall_seconds',0.0)):.3f}s "
                f"lane_sum={float(_pf_runtime.get('lane_seconds',0.0)):.3f}s "
                f"schedule={_pf_runtime.get('schedule','')} "
                f"zero_hit_candidates={int(_pf_runtime.get('candidate_zero_hit_count',0))} "
                f"nonzero_hit_candidates={int(_pf_runtime.get('candidate_nonzero_hit_count',0))} "
                f"local_open_authority_candidates={int(_pf_runtime.get('candidate_local_open_authority_count',0))} "
                f"deferred_exact_repair={int(_pf_runtime.get('deferred_exact_repair_count',0))} "
                f"exact_repair_candidates={int(_pf_runtime.get('exact_repair_candidate_count',0))} "
                f"exact_repair_parallelized={int(_pf_runtime.get('exact_repair_parallelized_count',0))} "
                f"authority_ready=True stale_atom_state=False",
                "QTAIM"
            )

        # endpoint_cache was initialized with the ray staging state above; preserve entries
        # already produced by authoritative fallback dispatch.
        endpoint_wall=0.0
        # Persist endpoint classifications only after the exact point set is known.
        if endpoint_points:
            log(
                f"QTAIM endpoint batch A{A+1}: points={len(endpoint_points)} "
                f"tail_zero={tail_zero_endpoint_requests} "
                f"cache={'enabled' if cache_root is not None else 'off'}",
                "PROGRESS"
            )
            epts=np.asarray(endpoint_points,float)
            ekey=_qtaim_endpoint_cache_key(args,state_fp,A,epts,mesh_fp,res)
            endpoint_results=_qtaim_cached_endpoint_load(args,cache_root,ekey,len(endpoint_points))
            if endpoint_results is None:
                endpoint_started=time.perf_counter()
                endpoint_results=_qtaim_ray_trace_labels_batch(field,epts,mol,args)
                endpoint_wall=time.perf_counter()-endpoint_started
                _qtaim_cached_endpoint_save(args,cache_root,ekey,endpoint_results)
                log(f"QTAIM endpoint cache WRITE: atom={A+1} points={len(endpoint_points)} wall={endpoint_wall:.2f}s","CACHE")
            else:
                log(f"QTAIM endpoint cache HIT: atom={A+1} points={len(endpoint_points)}","CACHE")
            for idir,(lab,tr) in zip(endpoint_indices,endpoint_results):
                endpoint_cache[int(idir)]=(int(lab),tr)
                if str(tr.get("batch_integrator","")).startswith("scalar_"):
                    endpoint_fallbacks+=1

        endpoint_audit_requested_total += int(len(endpoint_indices))
        endpoint_audited_total += int(len(endpoint_cache))
        frontier_endpoint_requested=int(sum(1 for i in endpoint_indices if int(i) in frontier_indices))
        frontier_endpoint_audited=int(sum(1 for i in endpoint_cache if int(i) in frontier_indices))
        frontier_endpoint_unresolved=int(sum(1 for i,tr in endpoint_cache.items() if int(i) in frontier_indices and str(tr[1].get("status","")) in {"UNRESOLVED","TRACE_UNRESOLVED","FAILED"}))
        frontier_endpoint_disagreement=int(sum(1 for i,tr in endpoint_cache.items() if int(i) in frontier_indices and int(tr[0])>=0 and int(tr[0])!=int(A)))
        # Non-vacuous bounded frontier authority. If the full frontier exceeds the
        # configured audit cap, the selected witnesses are a sampled authority surface:
        # PASS means every selected witness was actually requested/audited and none is
        # unresolved. Completeness and coverage are reported separately; sampled PASS is
        # never relabeled as exhaustive PASS.
        frontier_authority_pass=bool(
            (
                frontier_all_count==0
                or (
                    frontier_endpoint_requested==len(frontier_indices)
                    and frontier_endpoint_audited==frontier_endpoint_requested
                    and frontier_endpoint_unresolved==0
                )
            )
            if strict_frontier_authority else
            (
                not frontier_authority_allowed or
                (frontier_endpoint_requested==len(frontier_indices)
                 and frontier_endpoint_audited==frontier_endpoint_requested
                 and frontier_endpoint_unresolved==0)
            )
        )
        if frontier_authority_allowed and not frontier_authority_pass:
            raise RuntimeError(
                f"QTAIM angular frontier authority failed A{A+1}: frontier={len(frontier_indices)} "
                f"requested={frontier_endpoint_requested} audited={frontier_endpoint_audited} "
                f"unresolved={frontier_endpoint_unresolved} incomplete={frontier_authority_incomplete}"
            )
        try:
            _atomic_write_json(Path(getattr(args,"_qtaim_state_dir",getattr(args,"artifacts_dir","."))) / f"ray_frontier_certificate_A{A+1}.json", {
                "schema":"qtaim-ray-frontier-endpoint-authority-v1","atom_index":int(A),
                "n_rays":int(len(dirs)),"frontier_count":int(len(frontier_indices)),
                "frontier_all_count":int(frontier_all_count),"frontier_cap":int(frontier_authority_cap),
                "authority_enabled":bool(frontier_authority_allowed),"authority_incomplete":bool(frontier_authority_incomplete),
                "authority_sampled":bool(frontier_authority_sampled),"authority_complete":bool(frontier_authority_complete),
                "authority_coverage_fraction":float(frontier_authority_coverage_fraction),
                "endpoint_requested":int(frontier_endpoint_requested),"endpoint_audited":int(frontier_endpoint_audited),
                "endpoint_unresolved":int(frontier_endpoint_unresolved),"endpoint_label_disagreements":int(frontier_endpoint_disagreement),
                "PASS":bool(frontier_authority_pass)
            })
        except Exception:
            pass
        if args._qtaim_ray_force_full_audit and len(endpoint_cache) != len(endpoint_indices):
            raise RuntimeError(f"QTAIM exhaustive endpoint audit incomplete for atom {A+1}: requested={len(endpoint_indices)} audited={len(endpoint_cache)}")

        # Full per-ray inventories are useful for final forensic inspection but are
        # pure serialization overhead during convergence. Keep a compact histogram
        # there and preserve the full JSON for the final stage.
        try:
            dump_dir=Path(getattr(args,"_qtaim_state_dir",getattr(args,"artifacts_dir",".")))
            dump_dir.mkdir(parents=True,exist_ok=True)
            inventory_enabled=bool(
                getattr(args,"_qtaim_ray_geometry_inventory_enabled",False)
                or bool(getattr(args,"qtaim_ray_geometry_inventory_all_stages",False))
                or str(getattr(args,"_qtaim_ray_stage_kind","")).lower()=="final"
            )
            counts={}
            for tsr,_ in ray_geometry:
                n=int(len(tsr)); counts[n]=counts.get(n,0)+1
            if inventory_enabled:
                axis=np.asarray(mol.atom_coord(0),float)-np.asarray(mol.atom_coord(1),float)
                axis=axis/max(float(np.linalg.norm(axis)),1e-30)
                ray_rows=[]
                endpoint_map=dict(endpoint_cache)
                for rid,(uu,ww) in enumerate(zip(dirs,ang_w)):
                    tsr,hitids=ray_geometry[rid]
                    er=endpoint_map.get(int(rid))
                    ray_rows.append({
                        "ray_index":int(rid),
                        "direction":np.asarray(uu,float).tolist(),
                        "angular_weight":float(ww),
                        "axis_cosine":float(np.dot(np.asarray(uu,float),axis)),
                        "intersection_count":int(len(tsr)),
                        "intersection_radii":np.asarray(tsr,float).tolist(),
                        "intersection_triangles":np.asarray(hitids,np.int32).tolist(),
                        "endpoint_audited":bool(er is not None),
                        "endpoint_label":int(er[0]) if er is not None else None,
                        "endpoint_status":str(er[1].get("status")) if er is not None else None,
                        "endpoint_audit_authoritative":bool(_qtaim_ray_endpoint_audit_is_authoritative(args,mol)),
                    })
                write_json(dump_dir/f"ray_geometry_all_A{A+1}.json",{
                    "schema":"qtaim-ray-geometry-inventory-v1","atom_index":int(A),
                    "n_rays":int(len(ray_rows)),"beta_radius":float(beta),"outer_radius":float(max_r_base),
                    "frontier_indices":sorted(int(x) for x in frontier_indices),"rays":ray_rows})
                log(f"QTAIM ray geometry inventory A{A+1}: wrote {len(ray_rows)} rays","OK")
            else:
                write_json(dump_dir/f"ray_geometry_summary_A{A+1}.json",{
                    "schema":"qtaim-ray-geometry-summary-v1","atom_index":int(A),
                    "n_rays":int(len(ray_geometry)),"beta_radius":float(beta),"outer_radius":float(max_r_base),
                    "intersection_count_histogram":{str(k):int(v) for k,v in sorted(counts.items())},
                    "frontier_count":int(len(frontier_indices)),"endpoint_requested":int(len(endpoint_indices))
                })
        except Exception as exc:
            log(f"QTAIM ray geometry inventory A{A+1} failed: {type(exc).__name__}: {exc}","WARN")

        _ias_perf_bump(args,"ray_endpoint_batch_points",len(endpoint_points))
        _ias_perf_bump(args,"ray_endpoint_batch_wall_seconds",endpoint_wall)
        _ias_perf_bump(args,"ray_endpoint_batch_scalar_fallbacks",endpoint_fallbacks)
        _qtaim_stage_progress(
            args,f"IAS RAYS A{A+1}",0,
            int(len(_classify_ray_indices)) if _targeted_manifest_only else len(dirs),
            started,
            extra=f"rays={int(len(_classify_ray_indices)) if _targeted_manifest_only else len(dirs)} "
                  f"angular_grid={len(dirs)} endpoint_batch={len(endpoint_points)} "
                  f"endpoint_wall={endpoint_wall:.2f}s targeted_manifest_only={_targeted_manifest_only}",
            force=True
        )

        log(
            f"QTAIM IAS FRONTIER AUDIT A{A+1}: frontier={len(frontier_indices)} "
            f"requested={frontier_endpoint_requested} audited={frontier_endpoint_audited} "
            f"unresolved={frontier_endpoint_unresolved} opposite={frontier_endpoint_disagreement} "
            f"authority_pass={frontier_authority_pass} endpoint_wall={endpoint_wall:.3f}s",
            "QTAIM",
        )

        # AIMAll-style regional quadrature separation: the Beta sphere has its own
        # fixed inner angular grid; only the outer region follows the adaptive Outer-Ang
        # convergence sequence. This prevents every outer refinement from multiplying
        # the already well-resolved near-nuclear volume.
        # Beta sphere is an independent inner integration region. Keep its angular
        # family fixed at the documented AIMAll-style Lebedev 302-point regime,
        # independently of the outer angular family.
        inner_nang=max(12,int(getattr(args,"qtaim_ray_inner_angular_points",302)))
        inner_rule=str(getattr(args,"qtaim_ray_inner_angular_rule","lebedev")).lower().strip()
        if inner_rule!="lebedev":
            raise RuntimeError(f"Unsupported Beta-sphere inner angular rule for production: {inner_rule!r}")
        inner_dirs,inner_ang_w=_qtaim_ray_angular_quadrature(inner_nang,inner_nang,rule="lebedev")
        inner_angular_contract={"rule":"lebedev","points":int(len(inner_dirs)),"configured_points":int(inner_nang)}
        args._qtaim_ray_inner_points_actual=int(len(inner_dirs))
        args._qtaim_ray_inner_angular_contract=inner_angular_contract
        args._qtaim_ray_inner_points_actual=int(len(inner_dirs))
        rr_in,ww_in=(np.empty(0,float),np.empty(0,float)) if _targeted_manifest_only else _qtaim_beta_sphere_radial_nodes(beta,nin)
        if len(rr_in):
            # Exact same beta-sphere quadrature, batched over all inner directions.
            # This is an assembly-only optimization; node locations/weights are unchanged.
            O=np.asarray(mol.atom_coord(A),float)
            _Pin=O[None,None,:] + np.asarray(inner_dirs,float)[:,None,:]*np.asarray(rr_in,float)[None,:,None]
            atom_xyz.append(_Pin.reshape(-1,3))
            atom_w.append((np.asarray(inner_ang_w,float)[:,None]*np.asarray(ww_in,float)[None,:]).reshape(-1))
            atom_lab.append(np.full(_Pin.shape[0]*_Pin.shape[1],A,np.int32))
            class_codes.append(np.full(_Pin.shape[0]*_Pin.shape[1],-1,np.int8))
        # Ordinary OPEN rays dominate LiH A1 and have the same interval [beta,Rwork].
        # Collect them during classification and assemble them in contiguous direction
        # batches after the loop.  This does not change classification or quadrature.
        #
        # WORKSET FIX:
        # The physical angular grid can remain 1800/4500/etc., but targeted recovery
        # must execute ONLY the explicit authoritative hard-ray manifest IDs selected
        # on the final atom-specific angular grid. Never enumerate the full grid here.
        open_ray_specs=[]
        _evaluated_target_ray_ids=set()
        _classification_workset_total=int(len(_classify_ray_indices))
        for _work_pos, idir in enumerate(_classify_ray_indices, start=1):
            idir=int(idir)
            u=np.asarray(dirs[idir],float)
            wa=float(ang_w[idir])
            if _targeted_manifest_only:
                _evaluated_target_ray_ids.add(int(idir))
                if int(idir) not in _targeted_ray_ids:
                    raise RuntimeError(
                        f"QTAIM targeted workset escaped manifest: atom={A+1} ray={idir} "
                        f"manifest_count={len(_targeted_ray_ids)}"
                    )
            total_rays+=1
            args._qtaim_current_ray_frontier=bool(frontier_authority_allowed and int(idir) in frontier_indices)
            args._qtaim_current_ray_local_open_authority=False
            args._qtaim_local_tail_exact_repair=False
            args._qtaim_local_tail_probe_radius=None
            args._qtaim_local_tail_endpoint_radius=None
            _local_exact_repair_done=False
            geom=ray_geometry[idir]
            # Bind the ray-level intersection count before any downstream repair,
            # accounting, or classification branch can consume it.  In r9 the
            # exact-repair ledger is intentionally evaluated before the final
            # ray-class assignment, so this value must be established here.
            _ray_nint=int(len(geom[0]))
            endpoint_result=endpoint_cache.get(int(idir))
            _cellular_endpoint_result=cellular_open_endpoint_by_ray.get(int(idir)) if _ray_nint==0 else None
            _local_tail_route=str(local_tail_route_by_ray.get(int(idir),""))
            _local_tail_endpoint=local_tail_endpoint_by_ray.get(int(idir))
            # R50.2 fast-lane rule: a ray already classified by the bounded fallback
            # executor must be consumed before any per-ray challenge/repair logic can
            # launch a second serial classifier. This preserves R40's O(1) main-loop
            # consumption of rare non-fast lanes.
            _parallel_precomputed=parallel_fallback_results.get(int(idir))
            _parallel_result_used=False
            _cellular_open_decision=(
                _qtaim_compact_open_ray_cellular_challenge(_cellular_endpoint_result[0],A)
                if _cellular_endpoint_result is not None else
                {"decision":"NO_EVIDENCE","endpoint_atom":None,"reason":"NO_CELLULAR_ENDPOINT"}
            )
            if (
                classification_cached_records is not None
                and int(idir) not in _classification_cache_bypass_ids
            ):
                centry=classification_cached_records[idir]
                intervals=[(float(a),float(b)) for a,b in centry.get("intervals",[])]
                rec=dict(centry.get("record",{}))
                rec["classification_cache_hit"]=True
                _ias_perf_bump(args,"ray_classification_cache_reused_rays",1)
            else:
                _gts=np.asarray(geom[0],float).ravel()
                # The natural envelope is a domain-level authority, not an ownership
                # label. It may certify finite IAS crossing geometry even when the ray
                # enters/leaves the basin an even number of times. The parity engine
                # itself remains unchanged; this flag only removes the artificial
                # odd-parity gate when every represented crossing is inside the certified
                # natural IAS envelope.
                _natural_finite_crossing_authority=bool(
                    _natural_open_domain_allowed
                    and len(_gts)>1
                    and _qtaim_natural_envelope_crossing_authority(
                        _natural_open_domain_allowed,_gts,float(_ias_extent),float(_ias_tol)
                    )
                )
                cellular_challenge_invoked=False
                _local_open_cert=bool(int(idir) in local_open_by_ray)
                _natural_ray_authority=bool(
                    _natural_open_domain_allowed
                    and int(idir) in getattr(args,"_qtaim_natural_open_ray_component_good_set",frozenset())
                    and int(idir) not in getattr(args,"_qtaim_natural_open_ray_component_bad_set",frozenset())
                )
                if _local_tail_route=="EXACT_REPAIR" and _local_tail_endpoint is not None:
                    endpoint_result=(int(_local_tail_endpoint[0]),dict(_local_tail_endpoint[1]))
                    args._qtaim_local_tail_exact_repair=True
                    args._qtaim_exact_repair_bounded_capture=bool(getattr(args,"qtaim_exact_repair_bounded_capture_enabled",True))
                    args.qtaim_ray_capture_enabled=True
                    args._qtaim_local_tail_probe_radius=float(_local_tail_endpoint[2])
                    args._qtaim_local_tail_endpoint_radius=float(_local_tail_endpoint[2])
                    # Force the exact classifier for this ray even when IAS hits are
                    # already present: this is the targeted topological-repair lane.
                    _local_exact_repair_done=True
                    if _parallel_precomputed is not None:
                        intervals,rec,_seg_wall=_parallel_precomputed
                        args._qtaim_ray_segment_wall_seconds=float(
                            getattr(args,"_qtaim_ray_segment_wall_seconds",0.0)
                        )+float(_seg_wall)
                        rec=dict(rec or {})
                        rec["local_tail_exact_repair"]=True
                        rec["parallel_exact_repair"]=True
                        rec["parallel_precomputed_consumed"]=True
                        _parallel_result_used=True
                        cellular_challenge_invoked=True
                # This flag is scoped to the current ray only.  It authorizes the
                # exact IAS intersection classifier to operate on represented
                # crossings while the already-probed open tail is handled by the
                # production radial interval.  It never authorizes an entire atom.
                args._qtaim_current_ray_local_open_authority=bool(_local_open_cert or _natural_ray_authority)
                _finite_cap_covered_local=bool(_finite_cap_covered)
                # A cellular endpoint in another atom is never used as the production
                # interval itself. It only supplies the already-supported local evidence
                # needed to activate the authoritative endpoint/IAS-frontier mismatch
                # path. That path either finds/rebuilds an actual IAS crossing or fails
                # closed; no off-mesh boundary is invented here.
                if (not _parallel_result_used) and len(_gts)==0 and _cellular_open_decision.get("decision")=="EXACT_REPAIR":
                    repair_args=_qtaim_clone_namespace(args)
                    repair_args.qtaim_ray_endpoint_audit_authoritative=True
                    repair_args.qtaim_ray_crossing_forensics=False
                    repair_args.qtaim_ray_capture_enabled=True
                    repair_args._qtaim_exact_repair_bounded_capture=bool(getattr(repair_args,"qtaim_exact_repair_bounded_capture_enabled",True))
                    repair_args._qtaim_cellular_endpoint_challenge=True
                    cellular_challenge_invoked=True
                    intervals,rec=_qtaim_ray_segments_for_atom(
                        field,A,u,beta,max_r_base,(tri0,tri1,tri2),mol,repair_args,
                        force_promega=False,pair=None,backend=backend,
                        precomputed_intersections=geom,
                        endpoint_result=_cellular_endpoint_result
                    )
                    rec=dict(rec or {})
                    rec["cellular_endpoint_challenge"]=True
                    rec["cellular_endpoint_challenge_atom"]=int(_cellular_endpoint_result[0])
                    rec["cellular_endpoint_challenge_authority"]="EXISTING_ENDPOINT_IAS_FRONTIER_PATH"

                if (_local_tail_route=="EXACT_REPAIR" and _local_tail_endpoint is not None
                        and not _parallel_result_used):
                    # Serial execution is a genuine last-resort backstop only when the
                    # precomputed bounded parallel exact lane is absent.
                    repair_args=_qtaim_clone_namespace(args)
                    repair_args.qtaim_ray_endpoint_audit_authoritative=True
                    repair_args.qtaim_ray_crossing_forensics=False
                    repair_args.qtaim_ray_capture_enabled=True
                    repair_args._qtaim_exact_repair_bounded_capture=bool(getattr(repair_args,"qtaim_exact_repair_bounded_capture_enabled",True))
                    repair_args._qtaim_exact_repair_require_cached_transition=True
                    repair_args._qtaim_local_tail_exact_repair=True
                    repair_args._qtaim_local_tail_probe_radius=float(_local_tail_endpoint[2])
                    repair_args._qtaim_local_tail_endpoint_radius=float(_local_tail_endpoint[2])
                    intervals,rec=_qtaim_ray_segments_for_atom(
                        field,A,u,beta,max_r_base,(tri0,tri1,tri2),mol,repair_args,
                        force_promega=False,pair=None,backend=backend,
                        precomputed_intersections=geom,
                        endpoint_result=(int(_local_tail_endpoint[0]),dict(_local_tail_endpoint[1]))
                    )
                    rec=dict(rec or {}); rec["local_tail_exact_repair"]=True
                    rec["exact_repair_serial_backstop"]=True
                    cellular_challenge_invoked=True
                    _local_exact_repair_done=True

                _local_exact_repair_done=bool(_local_exact_repair_done)
                # geometry-first Fast-Proaim classifier.
                # Certified precomputed IAS geometry already determines the normal
                # zero-hit and one-hit cases. Keep the full authoritative routine
                # only for rare multi-hit/capture/audit cases.
                _max_nint = max(1, int(getattr(args,"qtaim_ray_max_intersections",5)))
                _zero_hit_authorized_local=bool(
                    _finite_cap_covered_local
                    or configured_open_ray_mode
                    or _local_open_cert
                    or _natural_ray_authority
                )
                _fast_geom=_qtaim_ray_fast_geometry_eligible(
                    geom,endpoint_result,args,
                    mol=mol,ray_index=int(idir),
                    frontier_authority_current=bool(frontier_authority_current and frontier_is_current),
                    local_exact_repair=bool(_local_exact_repair_done),
                    zero_hit_authorized=_zero_hit_authorized_local,
                    finite_cap_covered=_finite_cap_covered_local,
                    natural_finite_crossing_authority=_natural_finite_crossing_authority,
                    backend=backend,
                )
                if _parallel_result_used:
                    # Preserve the authoritative worker result; main-loop geometry checks
                    # remain cheap telemetry only and must not overwrite the precomputed lane.
                    _fast_geom=False
                if _fast_geom and len(_gts)==0 and (_finite_cap_covered_local or configured_open_ray_mode or _local_open_cert or _natural_ray_authority):
                    intervals=[(float(beta),float(max_r_base))]
                    rec={"mesh_intersections":0,"crossing_count":0,"method":"proaim_open_ray_natural_envelope" if _natural_ray_authority else "proaim_open_ray_fast",
                         "capture":False,"problem":False,"hard_failure":False,
                         "reason":"OPEN_RAY_NO_IAS_CROSSING","failure_class":None,
                         "geometric_surface_evidence":True,"tail_status":"DENSITY_CUTOFF",
                         "endpoint_audit":False,"fast_geometry_only":True}
                    _ias_perf_bump(args,"ray_geometry_fast_open",1)
                    fast_open_count += 1
                    atom_fast_open_count += 1
                elif _fast_geom and len(_gts)==1 and float(_gts[0])>float(beta):
                    intervals=[(float(beta),float(_gts[0]))]
                    rec={"mesh_intersections":1,"crossing_count":1,"method":"proaim_single_crossing_fast",
                         "capture":False,"problem":False,"hard_failure":False,
                         "reason":"SINGLE_CROSSING_TOPOLOGICAL_FAST","failure_class":None,
                         "geometric_surface_evidence":True,"tail_status":"DENSITY_CUTOFF",
                         "endpoint_audit":False,"fast_geometry_only":True}
                    _ias_perf_bump(args,"ray_geometry_fast_single",1)
                    fast_single_count += 1
                    atom_fast_single_count += 1
                elif (
                    _fast_geom
                    and bool(getattr(args,"qtaim_ray_multi_crossing_fastpath",True))
                    and 1 < len(_gts) <= _max_nint
                    and (
                        len(_gts)%2==1
                        or _finite_cap_covered_local
                        or configured_open_ray_mode
                        or _local_open_cert
                        or _natural_finite_crossing_authority
                    )
                ):
                    _prev=float(beta)
                    _inside=True
                    _iv=[]
                    for _tt in _gts:
                        _tt=float(_tt)
                        if _inside and _tt > _prev:
                            _iv.append((float(_prev), _tt))
                        _inside=not _inside
                        _prev=_tt
                    if _inside and _prev < float(max_r_base):
                        _iv.append((float(_prev), float(max_r_base)))
                    intervals=_iv
                    rec={
                        "mesh_intersections":int(len(_gts)),
                        "crossing_count":int(len(_gts)),
                        "method":"proaim_multi_crossing_fast",
                        "capture":False,"problem":False,"hard_failure":False,
                        "reason":"MULTI_CROSSING_NATURAL_ENVELOPE_FAST" if _natural_finite_crossing_authority else "MULTI_CROSSING_PARITY_FAST","failure_class":None,
                        "geometric_surface_evidence":True,
                        "tail_status":"DENSITY_CUTOFF",
                        "endpoint_audit":False,
                        "fast_geometry_only":True,
                        "parity_classification":True,
                    }
                    _ias_perf_bump(args,"ray_geometry_fast_multi",1)
                    fast_multi_count += 1
                    atom_fast_multi_count += 1
                elif not cellular_challenge_invoked:
                    atom_fallback_classifier_count += 1
                    fallback_classifier_count += 1
                    if int(idir) in parallel_fallback_results:
                        intervals,rec,_seg_wall = parallel_fallback_results[int(idir)]
                        args._qtaim_ray_segment_wall_seconds=float(
                            getattr(args,"_qtaim_ray_segment_wall_seconds",0.0)
                        )+float(_seg_wall)
                    else:
                        _seg_t0=time.perf_counter()
                        _old_tail_check=getattr(args,"qtaim_ray_tail_check",False)
                        args.qtaim_ray_tail_check=bool(getattr(args,"_qtaim_ray_local_tail_authority",False))
                        intervals,rec=_qtaim_ray_segments_for_atom(
                            field,A,u,beta,max_r_base,(tri0,tri1,tri2),mol,args,
                            force_promega=False,pair=None,backend=backend,
                            precomputed_intersections=geom,endpoint_result=endpoint_result
                        )
                        args.qtaim_ray_tail_check=_old_tail_check
                        _seg_wall=float(time.perf_counter()-_seg_t0)
                        args._qtaim_ray_segment_wall_seconds=float(getattr(args,"_qtaim_ray_segment_wall_seconds",0.0))+_seg_wall
            if intervals is None and not rec.get("hard_failure",False) and int(idir) not in parallel_fallback_results:
                intervals,rec2=_qtaim_ray_segments_for_atom(
                    field,A,u,beta,max_r_base,(tri0,tri1,tri2),mol,args,
                    force_promega=True,pair=None,backend=backend,
                    precomputed_intersections=geom,endpoint_result=endpoint_result
                )
                rec2["escalated_from_proaim"]=True; rec=rec2
            if intervals is not None:
                effective_end=float(rec.get("extended_outer_radius",max_r_base))
                interval_ok,interval_diag=_qtaim_ray_interval_contract(
                    intervals,rec,beta,np.asarray(geom[0],float),effective_end,args,atom=A,ray_index=idir
                )
                rec["interval_contract"]=interval_diag
                if not interval_ok:
                    rec.update({"problem":True,"hard_failure":True,"failure_class":"INTERVAL_CONTRACT","reason":"RAY_INTERVAL_CONTRACT_FAILURE"})
                    intervals=None
            # A zero-hit ray resolved through the existing endpoint/IAS exact-repair
            # path is no longer an unresolved open-tail ownership problem. Record that
            # ray-level fact for the final natural-open component contract.
            if (
                _ray_nint==0
                and intervals is not None
                and not bool(rec.get("hard_failure",False))
                and (
                    bool(rec.get("local_tail_exact_repair",False))
                    or bool(rec.get("cellular_endpoint_challenge",False))
                )
            ):
                args._qtaim_natural_open_ray_component_resolved_nonopen_ids.add(int(idir))
            if classification_cached_records is None and intervals is not None and not bool(rec.get("hard_failure",False)):
                computed_classification_records.append(_qtaim_ray_classification_cache_record(intervals,rec))
            if bool(rec.get("capture",False)):
                rec["ray_class"]="CAPTURED"
            elif _ray_nint==0:
                rec["ray_class"]="OPEN_NO_CROSSING"
            elif _ray_nint==1:
                rec["ray_class"]="SINGLE_CROSSING"
            elif _ray_nint>1:
                rec["ray_class"]="MULTI_CROSSING"
            else:
                rec["ray_class"]="UNCLASSIFIED"
            if rec["ray_class"] in atom_ray_class_counts:
                atom_ray_class_counts[rec["ray_class"]]+=1
                ray_class_counts[rec["ray_class"]]+=1
            else:
                ray_unclassified+=1

            # Endpoint-audit accounting is independent of interval acceptance.
            # Failed interval records can still carry decisive parity evidence.
            _ep_mismatch=bool(rec.get("endpoint_audit_parity_mismatch",False))
            _ep_unresolved=bool(rec.get("endpoint_audit_unresolved",False))
            _ep_resolved=bool(rec.get("endpoint_audit_parity_resolved_by_capture",False))
            endpoint_audit_parity_mismatches += int(_ep_mismatch)
            endpoint_audit_unresolved_diagnostic += int(
                _ep_unresolved and rec.get("endpoint_audit_diagnostic_only",False)
            )
            if bool(effective_endpoint_authority):
                endpoint_audit_unresolved_mismatches += int(_ep_mismatch and not _ep_resolved)
            endpoint_audit_resolved_by_capture += int(_ep_resolved)

            if intervals is None:
                # Preserve a compact forensic record.  Never discard the geometric
                # evidence behind a parity/end-point failure: these records are the
                # first objects to inspect when angular convergence jumps.
                rec["ray_index"]=int(idir)
                rec["direction"]=np.asarray(u,float).tolist()
                rec["beta_radius"]=float(beta)
                _measured_endpoint_radius=getattr(args,"_qtaim_local_tail_endpoint_radius",None)
                try:
                    _mer=float(_measured_endpoint_radius)
                except (TypeError,ValueError):
                    _mer=float("nan")
                rec["endpoint_radius"]=float(_mer) if np.isfinite(_mer) and _mer>float(beta) and _mer<=float(max_r_base)+1.0e-8 else None
                rec["outer_radius"]=float(max_r_base)
                if len(geom[0]):
                    rec["intersection_radii"]=np.asarray(geom[0],float).tolist()
                    rec["intersection_triangles"]=np.asarray(geom[1],np.int32).tolist()
                atom_problematic+=1; problematic_rays+=1
                # Keep the complete forensic population, not only the compact console sample.
                # This is essential for diagnosing angular-resolution jumps without guessing
                # which rays were omitted from the report.
                all_problem_ray_records.append(dict(rec))
                if bool(getattr(args,"qtaim_ray_forensic_verbose_console",False)):
                    _og=(rec.get("open_gap_forensics") or [])
                    _ogd=(_og[0].get("diagnosis") if _og else None)
                    _etr=str(rec.get("endpoint_trace_status") or "")
                    _el=rec.get("endpoint_label",None)
                    log(f"QTAIM RAY FORENSIC A{A+1} ray={idir} nint={len(geom[0])} endpoint_label={_el} endpoint_status={_etr} failure={rec.get('failure_class')} reason={rec.get('reason')} open_gap={_ogd}","WARN")
                if len(problem_ray_indices) < max(1,int(getattr(args,"qtaim_ray_problem_max_rays",64))):
                    problem_ray_indices.append(int(idir))
                    problem_ray_records.append(dict(rec))
                hf=int(bool(rec.get("hard_failure",False))); atom_hard_failures+=hf; hard_failures+=hf; interval_contract_failures+=int(str(rec.get("failure_class") or "") == "INTERVAL_CONTRACT")
                fc=str(rec.get("failure_class") or "UNKNOWN"); reason=str(rec.get("reason") or fc); reason_counts[reason]=reason_counts.get(reason,0)+1
                atom_endpoint_unresolved+=int(fc=="ENDPOINT_UNRESOLVED"); endpoint_unresolved+=int(fc=="ENDPOINT_UNRESOLVED")
                atom_parity_failures+=int(fc=="PARITY_FAILURE"); parity_failures+=int(fc=="PARITY_FAILURE")
                atom_mesh_misses+=int(fc=="MESH_MISS"); mesh_misses+=int(fc=="MESH_MISS")
                atom_tail_failures+=int(fc=="TAIL_UNCERTIFIED"); tail_failures+=int(fc=="TAIL_UNCERTIFIED")
            else:
                if _targeted_manifest_only:
                    targeted_success_ray_ids.add(int(idir))
                reason=str(rec.get("reason") or ""); reason_counts[reason]=reason_counts.get(reason,0)+1
                if str(rec.get("tail_status") or "").startswith("EXTENDED"):
                    atom_tail_extended += 1
                if str(rec.get("tail_status") or "") == "EXTENDED_HARD_RADIUS_REVIEW":
                    atom_tail_review += 1
                if reason.startswith("OPEN_RAY"):
                    open_rays+=1; atom_open_rays+=1; method_counts["open_ray"]+=1
                    if bool(rec.get("endpoint_audit",False)):
                        atom_open_endpoint_certified+=1
                    if rec.get("endpoint_label") == A:
                        atom_open_endpoint_same_atom+=1
                if rec.get("capture"):
                    captured_rays+=1; atom_open_captured += int(reason.startswith("OPEN_RAY")); method_counts["capture"]+=1
                elif rec.get("method")=="proaim_single_crossing_fast": method_counts["proaim_single_crossing_fast"]+=1
                elif rec.get("method")=="promega_like": multi_rays+=1; method_counts["promega_like"]+=1
                else: method_counts["proaim_like"]+=1
                nint=int(rec.get("mesh_intersections",0)); atom_intersections+=nint; total_intersections+=nint
                _rcode={"OPEN_NO_CROSSING":0,"SINGLE_CROSSING":1,"MULTI_CROSSING":2,"CAPTURED":3}.get(str(rec.get("ray_class") or ""),9)
                # Defer only the canonical ordinary open-ray interval to the batched
                # assembler.  All other intervals retain the original scalar-certified path.
                if (
                    str(rec.get("ray_class") or "") == "OPEN_NO_CROSSING"
                    and len(intervals) == 1
                    and not bool(rec.get("capture",False))
                    and not bool(rec.get("tail_handoff",False))
                    and np.isclose(float(intervals[0][0]), float(beta), rtol=0.0, atol=1e-14)
                    and np.isclose(float(intervals[0][1]), float(max_r_base), rtol=0.0, atol=1e-14)
                    and bool(getattr(args,"qtaim_ray_outer_composite_panels",True))
                    and not bool(geometry_probe_only)
                ):
                    open_ray_specs.append((np.asarray(u,float).copy(), float(wa), float(beta), float(max_r_base), int(_rcode)))
                for r0,r1 in ([] if (
                    str(rec.get("ray_class") or "") == "OPEN_NO_CROSSING"
                    and len(intervals) == 1
                    and not bool(rec.get("capture",False))
                    and not bool(rec.get("tail_handoff",False))
                    and np.isclose(float(intervals[0][0]), float(beta), rtol=0.0, atol=1e-14)
                    and np.isclose(float(intervals[0][1]), float(max_r_base), rtol=0.0, atol=1e-14)
                    and bool(getattr(args,"qtaim_ray_outer_composite_panels",True))
                    and not bool(geometry_probe_only)
                ) else intervals):
                    if r1<=r0: continue
                    if r0 >= beta and bool(getattr(args,"qtaim_ray_outer_composite_panels",True)):
                        rr,ww=_qtaim_ray_composite_radial_nodes(
                            r0,r1,
                            # Fast-Proaim open-ray hot path removes disabled ray-local tail samples;
    # inner beta-sphere angular default uses the conservative 974-point AIMAll family.
    # production radial resolution is exactly the
                            # selected outer radial order. The legacy configurable
                            # panel-order shortcut could leave a 32-order contract
                            # consuming 8-point panels instead.
                            panel_order=max(4,int(nout)),
                            initial_width=float(getattr(args,"qtaim_ray_outer_panel_initial_width",0.25)),
                            growth=float(getattr(args,"qtaim_ray_outer_panel_growth",2.0)),
                            max_width=float(getattr(args,"qtaim_ray_outer_panel_max_width",4.0)),
                            max_panels=int(getattr(args,"qtaim_ray_outer_panel_max_count",32)),
                        )
                    else:
                        rr,ww=_qtaim_ray_radial_nodes(r0,r1,nout if r0>=beta else nin)
                    if len(rr):
                        _rr=np.asarray(rr,float).reshape(-1); _ww=np.asarray(ww,float).reshape(-1)
                        _expected=(float(r1)**3-float(r0)**3)/3.0
                        _rerr=abs(float(np.sum(_ww))-_expected) if len(_ww) else float("inf")
                        _rtol=float(getattr(args,"qtaim_ray_runtime_quadrature_tol",1e-12))*max(1.0,abs(_expected))
                        _rpass=bool(len(_rr)==len(_ww) and np.all(np.isfinite(_rr)) and np.all(np.isfinite(_ww))
                                    and np.all(_ww>0.0) and np.min(_rr)>float(r0) and np.max(_rr)<float(r1)
                                    and _rerr<=_rtol)
                        if bool(getattr(args,"_qtaim_ray_detailed_radial_rule_contract_enabled",True)):
                            rec.setdefault("radial_rule_contracts",[]).append({
                                "r0":float(r0),"r1":float(r1),"points":int(len(_rr)),
                                "weight_sum":float(np.sum(_ww)) if len(_ww) else 0.0,
                                "expected_volume_factor":_expected,"abs_error":_rerr,"tolerance":_rtol,"PASS":_rpass
                            })
                        if not _rpass:
                            radial_rule_contract_failures+=1
                        P=np.asarray(mol.atom_coord(A),float)[None,:]+rr[:,None]*u[None,:]
                        atom_xyz.append(P); atom_w.append(ww*float(wa)); atom_lab.append(np.full(len(P),A,np.int32)); class_codes.append(np.full(len(P),_rcode,np.int8))
                if int(rec.get("mesh_intersections",0)):
                    ts,hit_idx=ray_geometry[idir]
                    local_tol=_qtaim_ray_scale_tol(getattr(args,"qtaim_ray_intersection_tol",1e-8),getattr(args,"qtaim_ray_intersection_rel_tol",2e-10),max(beta,max_r_base))
                    for tt,jhit in zip(ts,hit_idx):
                        if tt<=beta+local_tol: continue
                        if 0<=int(jhit)<len(tri_pairs):
                            pair=tuple(map(int,tri_pairs[int(jhit)])); other=int(pair[1] if pair[0]==A else pair[0]); p=np.asarray(mol.atom_coord(A),float)+float(tt)*u
                            boundary_points.append(p); boundary_pairs.append((min(A,other),max(A,other)))
                            eps=max(1e-5,min(5e-3,0.10*float(getattr(args,"ias_surface_probe_min",1e-3))+1e-4))
                            boundary_lo.append(p-eps*u); boundary_hi.append(p+eps*u)
            _qtaim_stage_progress(
                args,f"IAS RAYS A{A+1}",int(_work_pos),_classification_workset_total,ray_loop_started,
                extra=f"hard={atom_hard_failures} capture={atom_open_captured} open={atom_open_rays} "
                      f"angular_grid={len(dirs)} targeted_manifest_only={_targeted_manifest_only}",
                force=False
            )

        # Batched ordinary-open-ray assembly.  The scientific mapping is exactly the
        # same as the scalar path: certified interval [beta,Rwork], identical composite
        # Gauss nodes/weights, same angular weights, same atom label and OPEN class code.
        if open_ray_specs:
            _open_groups={}
            for _u,_wa,_r0,_r1,_rcode in open_ray_specs:
                _k=(round(float(_r0),14), round(float(_r1),14), int(nout))
                _open_groups.setdefault(_k,[]).append((_u,_wa,_rcode))
            for (_r0k,_r1k,_nk), _group in sorted(_open_groups.items()):
                _r0=float(_r0k); _r1=float(_r1k)
                _rr,_ww=_qtaim_ray_composite_radial_nodes(
                    _r0,_r1,
                    panel_order=max(4,int(nout)),
                    initial_width=float(getattr(args,"qtaim_ray_outer_panel_initial_width",0.25)),
                    growth=float(getattr(args,"qtaim_ray_outer_panel_growth",2.0)),
                    max_width=float(getattr(args,"qtaim_ray_outer_panel_max_width",4.0)),
                    max_panels=int(getattr(args,"qtaim_ray_outer_panel_max_count",32)),
                )
                _rr=np.asarray(_rr,float).reshape(-1); _ww=np.asarray(_ww,float).reshape(-1)
                _expected=(float(_r1)**3-float(_r0)**3)/3.0
                _rerr=abs(float(np.sum(_ww))-_expected) if len(_ww) else float("inf")
                _rtol=float(getattr(args,"qtaim_ray_runtime_quadrature_tol",1e-12))*max(1.0,abs(_expected))
                _rpass=bool(
                    len(_rr)==len(_ww) and np.all(np.isfinite(_rr)) and np.all(np.isfinite(_ww))
                    and np.all(_ww>0.0) and np.min(_rr)>_r0 and np.max(_rr)<_r1
                    and _rerr<=_rtol
                )
                if not _rpass:
                    radial_rule_contract_failures+=1
                    raise RuntimeError(
                        f"QTAIM batched open-ray radial quadrature contract failure: "
                        f"r0={_r0} r1={_r1} order={_nk} err={_rerr} tol={_rtol}"
                    )
                _ud=np.asarray([g[0] for g in _group],float)
                _wa=np.asarray([g[1] for g in _group],float)
                _codes=np.asarray([g[2] for g in _group],np.int8)
                _O=np.asarray(mol.atom_coord(A),float)
                _P=_O[None,None,:] + _ud[:,None,:]*_rr[None,:,None]
                atom_xyz.append(_P.reshape(-1,3))
                atom_w.append((_wa[:,None]*_ww[None,:]).reshape(-1))
                atom_lab.append(np.full(_P.shape[0]*_P.shape[1],A,np.int32))
                atom_codes=np.repeat(_codes, len(_rr)).astype(np.int8,copy=False)
                class_codes.append(atom_codes)
            _ias_perf_bump(args,"ray_geometry_fast_open_batched",len(open_ray_specs))

        if classification_cached_records is None and classification_cache_enabled and classification_cache_key and len(computed_classification_records)==len(dirs):
            _qtaim_ray_classification_cache_save(
                args,cache_root,classification_cache_key,computed_classification_records,
                {"atom":int(A),"npolar":int(npol),"nazimuth":int(naz),
                 "rmax":float(max_r_base),"tail_scope":str(getattr(args,"_qtaim_ray_tail_scope_runtime","domain_shell")),
                 "angular_manifest":dict(getattr(args,"_qtaim_current_ray_angular_manifest",{}) or {})}
            )
            log(f"QTAIM ray-classification cache WRITE: atom={A+1} rays={len(dirs)}","CACHE")
        args._qtaim_current_ray_frontier=False
        _expected_classification_cardinality=int(len(_classify_ray_indices))
        _classified_cardinality=int(sum(int(v) for v in atom_ray_class_counts.values()))
        if _targeted_manifest_only and _evaluated_target_ray_ids != _targeted_ray_ids:
            raise RuntimeError(
                f"QTAIM targeted evaluated-ID contract failed: atom={A+1} "
                f"evaluated_count={len(_evaluated_target_ray_ids)} manifest_count={len(_targeted_ray_ids)} "
                f"missing={sorted(_targeted_ray_ids-_evaluated_target_ray_ids)[:32]} "
                f"extra={sorted(_evaluated_target_ray_ids-_targeted_ray_ids)[:32]}"
            )
        if not (0 <= int(atom_open_rays) <= _expected_classification_cardinality):
            raise RuntimeError(
                f"QTAIM atom ray bookkeeping invariant failed: atom={A+1} "
                f"open={atom_open_rays} evaluated={_expected_classification_cardinality} "
                f"angular_grid={len(dirs)} targeted_manifest_only={_targeted_manifest_only}"
            )
        if _classified_cardinality != _expected_classification_cardinality:
            raise RuntimeError(
                f"QTAIM atom ray classification cardinality failed: atom={A+1} "
                f"classified={_classified_cardinality} expected={_expected_classification_cardinality} "
                f"angular_grid={len(dirs)} targeted_manifest_only={_targeted_manifest_only} "
                f"counts={atom_ray_class_counts}"
            )
        if _targeted_manifest_only and _classified_cardinality != int(len(_targeted_ray_ids)):
            raise RuntimeError(
                f"QTAIM targeted ray manifest cardinality failed: atom={A+1} "
                f"classified={_classified_cardinality} manifest={len(_targeted_ray_ids)}"
            )
        _qtaim_stage_progress(
            args,f"IAS RAYS A{A+1}",len(_classify_ray_indices),len(_classify_ray_indices),ray_loop_started,
            extra=f"hard={atom_hard_failures} capture={atom_open_captured} open={atom_open_rays} "
                  f"angular_grid={len(dirs)} targeted_manifest_only={_targeted_manifest_only}",
            force=True
        )
        log(
            f"QTAIM ray workset A{A+1}: "
            f"evaluated={len(_evaluated_target_ray_ids) if _targeted_manifest_only else _expected_classification_cardinality} "
            f"expected={_expected_classification_cardinality} "
            f"manifest={len(_targeted_ray_ids) if _targeted_manifest_only else 0} "
            f"targeted_manifest_only={_targeted_manifest_only}",
            "QTAIM",
        )
        log(
            f"QTAIM ray dispatch A{A+1}: "
            f"fast_open={atom_fast_open_count} "
            f"fast_multi={atom_fast_multi_count} "
            f"fast_single={atom_fast_single_count} "
            f"fallback_authority={atom_fallback_classifier_count} "
            f"fallback_parallel={int((getattr(args,'_qtaim_ray_parallel_fallback_runtime',{}) or {}).get('parallelized_count',0))}",
            "QTAIM",
        )
        _qtaim_stage_progress_end()
        if atom_xyz:
            xyz.append(np.vstack(atom_xyz)); wts.append(np.concatenate(atom_w)); labs.append(np.concatenate(atom_lab))
        # Independent endpoint cross-check.  RK45 is the authoritative scalar tracer,
        # but a second fixed-step RK2 path is used only as a forensic discriminator.
        # If both agree that the endpoint is still in atom A, the stored IAS crossing is
        # the suspect object; if they agree on the opposite atom, the endpoint tracer is
        # not the cause.  We never use this cross-check to rescue a production failure.
        if bool(getattr(args,"_qtaim_ray_forensic_crosscheck_enabled",False)) and bool(getattr(args,"qtaim_ray_forensic_endpoint_crosscheck",False)) and all_problem_ray_records:
            endpoint_recs=[r for r in all_problem_ray_records if str(r.get("failure_class")) in {"PARITY_FAILURE","ENDPOINT_UNRESOLVED"}]
            audit_cap=max(1,int(getattr(args,"qtaim_ray_forensic_endpoint_crosscheck_max_points",16)))
            if len(endpoint_recs)>audit_cap:
                ordered=sorted(
                    endpoint_recs,
                    key=lambda r:(int(r.get("ray_index",-1)), str(r.get("reason","")))
                )
                endpoint_recs=[
                    ordered[i] for i in np.linspace(
                        0,len(ordered)-1,audit_cap,dtype=int
                    )
                ]
            if endpoint_recs:
                epts=[]; eidx=[]
                for k,r in enumerate(endpoint_recs):
                    d=np.asarray(r.get("direction",[]),float)
                    if d.shape!=(3,): continue
                    rr=float(r.get("outer_radius",max_r_base)); epts.append(O+rr*d); eidx.append(k)
                if epts:
                    try:
                        qloc=_qtaim_clone_namespace(args)
                        qloc.qtaim_trace_integrator="fixed_rk2"
                        qloc.grid_rk_step=float(getattr(args,"qtaim_ray_forensic_crosscheck_step",0.08))
                        qloc.qtaim_trace_seed_capture=False
                        labs2,steps2,arcs2,meta2=_trace_grid_block_rk2(field,np.asarray(epts,float),np.asarray(mol.atom_coords(),float),qloc)
                        for pos,k in enumerate(eidx):
                            r=endpoint_recs[k]; r["forensic_rk2_label"]=int(labs2[pos]); r["forensic_rk2_steps"]=int(steps2[pos]); r["forensic_rk2_arclength"]=float(arcs2[pos])
                            rk45=int(r.get("endpoint_label",-1)); rk2=int(labs2[pos]);
                            r["forensic_endpoint_consensus"]=(rk45==rk2 and rk45>=0)
                            if rk45==rk2==int(A): r["forensic_diagnosis"]="IAS_CROSSING_SUSPECT"
                            elif rk45>=0 and rk2>=0 and rk45!=rk2: r["forensic_diagnosis"]="ENDPOINT_TRACER_DISAGREEMENT"
                            elif rk45>=0 and rk2>=0 and rk45!=int(A) and rk2!=int(A): r["forensic_diagnosis"]="IAS_PARITY_LOGIC_OR_GEOMETRY_REVIEW"
                            else: r["forensic_diagnosis"]="ENDPOINT_UNRESOLVED_OR_SECONDARY"
                        log(f"QTAIM forensic endpoint cross-check A{A+1}: n={len(epts)} rk45_vs_rk2_consensus={sum(bool(r.get('forensic_endpoint_consensus')) for r in endpoint_recs)}/{len(endpoint_recs)} IAS_suspect={sum(r.get('forensic_diagnosis')=='IAS_CROSSING_SUSPECT' for r in endpoint_recs)} tracer_disagreement={sum(r.get('forensic_diagnosis')=='ENDPOINT_TRACER_DISAGREEMENT' for r in endpoint_recs)}","QTAIM")
                    except Exception as exc:
                        log(f"QTAIM forensic endpoint cross-check A{A+1} unavailable: {type(exc).__name__}: {exc}","WARN")

        if bool(getattr(args,"_qtaim_ray_forensic_dump_enabled",False)) and bool(getattr(args,"qtaim_ray_forensic_dump_all_problem_rays",False)) and all_problem_ray_records:
            try:
                dump_dir=Path(getattr(args,"_qtaim_state_dir",getattr(args,"artifacts_dir",".")))
                dump_dir.mkdir(parents=True,exist_ok=True)
                payload={"schema":"qtaim-ray-forensic-problem-rays-v1","atom_index":int(A),"atom_label":f"{mol.atom_pure_symbol(A)}{A+1}","rays":int(len(dirs)),"problem_rays":int(len(all_problem_ray_records)),"records":all_problem_ray_records}
                write_json(dump_dir/f"ray_forensic_atom_{A+1}.json",payload)
                log(f"QTAIM forensic ray dump A{A+1}: wrote {len(all_problem_ray_records)} complete problem-ray records","OK")
            except Exception as exc:
                log(f"QTAIM forensic ray dump A{A+1} failed: {type(exc).__name__}: {exc}","WARN")

        frac=atom_hard_failures/max(1,len(dirs))
        status="PASS" if atom_hard_failures==0 else "FAIL"
        forensic_diag_counts={}; forensic_crossing_counts={}; forensic_flux_counts={}
        forensic_records_count=0; endpoint_forensic_count=0; open_gap_forensic_count=0
        open_gap_diag_counts={}
        for _rr in all_problem_ray_records:
            for _og in list(_rr.get("open_gap_forensics",[]) or []):
                open_gap_forensic_count += 1
                _od=str(_og.get("diagnosis") or "UNKNOWN")
                open_gap_diag_counts[_od]=open_gap_diag_counts.get(_od,0)+1
            for _ff in list(_rr.get("crossing_forensics",[]) or []):
                forensic_records_count += 1
                _d=str(_ff.get("diagnosis") or "UNKNOWN")
                forensic_diag_counts[_d]=forensic_diag_counts.get(_d,0)+1
                _c=str(_ff.get("crossing_geometry_class") or "UNKNOWN")
                forensic_crossing_counts[_c]=forensic_crossing_counts.get(_c,0)+1
                _f=str(_ff.get("local_flux_classification") or "UNKNOWN")
                forensic_flux_counts[_f]=forensic_flux_counts.get(_f,0)+1
            endpoint_forensic_count += len(_rr.get("endpoint_forensics",[]) or [])
        open_gap_bracket_status_counts={}
        for _rr in all_problem_ray_records:
            for _og in list(_rr.get("open_gap_forensics",[]) or []):
                _bs=str(_og.get("bracket_status") or "UNKNOWN")
                open_gap_bracket_status_counts[_bs]=open_gap_bracket_status_counts.get(_bs,0)+1
        forensic_summary={
            "crossing_records":int(forensic_records_count),
            "endpoint_records":int(endpoint_forensic_count),
            "open_gap_records":int(open_gap_forensic_count),
            "open_gap_diagnosis_counts":open_gap_diag_counts,
            "open_gap_bracket_status_counts":open_gap_bracket_status_counts,
            "diagnosis_counts":forensic_diag_counts,
            "geometry_class_counts":forensic_crossing_counts,
            "flux_class_counts":forensic_flux_counts,
        }
        forensic_summary_by_atom.append({"atom_index":int(A),"summary":forensic_summary})
        log(
            f"QTAIM crossing forensic A{A+1}: crossings={forensic_records_count} endpoints={endpoint_forensic_count} open_gaps={open_gap_forensic_count} "
            f"geometry={forensic_crossing_counts} diagnosis={forensic_diag_counts} flux={forensic_flux_counts}",
            "QTAIM" if forensic_records_count==0 else "WARN"
        )
        atom_records.append({"atom_index":int(A),"atom_label":f"{mol.atom_pure_symbol(A)}{A+1}","rays":int(len(dirs)),
                            "problem_rays":int(atom_problematic),"hard_failures":int(atom_hard_failures),"problem_fraction":float(frac),
                            "soft_problem_fraction":float(atom_problematic/max(1,len(dirs))),"max_problem_fraction":max_prob_frac,
                            "endpoint_unresolved":int(atom_endpoint_unresolved),"parity_failures":int(atom_parity_failures),"mesh_misses":int(atom_mesh_misses),"tail_failures":int(atom_tail_failures),
                            "tail_extended_rays":int(atom_tail_extended),"tail_review_rays":int(atom_tail_review),"interval_contract_failures":int(sum(1 for r in all_problem_ray_records if str(r.get("failure_class") or "") == "INTERVAL_CONTRACT")),
                            "open_rays":int(atom_open_rays),
                            "open_endpoint_certified":int(atom_open_endpoint_certified),
                            "open_endpoint_same_atom":int(atom_open_endpoint_same_atom),
                            "open_rays_captured":int(atom_open_captured),
                            "open_ray_certification_fraction":float(atom_open_endpoint_certified/max(1,atom_open_rays)),
                            "method_counts":method_counts,"ray_class_counts":dict(atom_ray_class_counts),"problem_reason_counts":reason_counts,"problem_ray_indices":problem_ray_indices,"problem_ray_records_all":all_problem_ray_records,
                            "problem_ray_records":problem_ray_records,
                            "mesh_triangles":int(len(tri0)),
                            "mesh_intersections":int(atom_intersections),"beta_sphere_bohr":beta,
                            "endpoint_batch_points":int(len(endpoint_points)),
                            "frontier_endpoint_candidates":int(frontier_endpoint_count),
                            "frontier_endpoint_candidates_before_cap":int(frontier_all_count),
                            "cellular_open_ray_challenge":dict(cellular_open_challenge),
                            "auto_local_open_ray_witness":dict(local_open_witness),
                            "targeted_hard_endpoint_bootstrap":dict(getattr(args,"_qtaim_targeted_frontier_repair_witness",{}) or {}),
                            "endpoint_batch_scalar_fallbacks":int(endpoint_fallbacks),
                            "endpoint_batch_wall_seconds":float(endpoint_wall),
                            "geometry_precompute_wall_seconds":float(time.perf_counter()-geom_started),
                             "segment_classifier_wall_seconds":float(getattr(args,"_qtaim_ray_segment_wall_seconds",0.0)),
                             "parallel_fallback_runtime":dict(getattr(args,"_qtaim_ray_parallel_fallback_runtime",{}) or {}),
                            "crossing_forensic_summary":forensic_summary,
                            "open_gap_forensic_records":sum(len(r.get("open_gap_forensics",[]) or []) for r in all_problem_ray_records),
                            "targeted_ray_manifest_only":bool(_targeted_manifest_only),
                            "targeted_ray_manifest_ids":sorted(int(x) for x in _targeted_ray_ids) if _targeted_manifest_only else [],
                            "targeted_ray_success_ids":sorted(int(x) for x in targeted_success_ray_ids) if _targeted_manifest_only else [],
                            "status":status})
        # Hard-ray witness artifact: every authoritative production hard ray is
        # persisted locally before any Problem-Atom recovery.  The witness is a
        # diagnostic certificate only; it never assigns a basin or changes a weight.
        if int(atom_hard_failures)>0:
            try:
                witness_root=Path(getattr(args,"_qtaim_state_dir",getattr(args,"artifacts_dir",".")))
                witness_root.mkdir(parents=True,exist_ok=True)
                hard_records=[]
                for rr in all_problem_ray_records:
                    if not bool(rr.get("hard_failure",False)):
                        continue
                    idir=int(rr.get("ray_index",rr.get("angular_index",-1)))
                    rec={
                        "atom_index":int(A),
                        "atom_label":f"{mol.atom_pure_symbol(A)}{A+1}",
                        "ray_index":idir,
                        "direction":np.asarray(dirs[idir],float).tolist() if 0<=idir<len(dirs) else None,
                        "reason":str(rr.get("reason") or ""),
                        "failure_class":str(rr.get("failure_class") or ""),
                        "hard_failure":True,
                        "mesh_intersections":int(rr.get("mesh_intersections",0) or 0),
                        "raw_intersections":rr.get("raw_intersection_radii",rr.get("raw_intersections",[])),
                        "domain_intersections":rr.get("domain_intersection_radii",rr.get("domain_intersections",[])),
                        "topological_transition_count":int(rr.get("topological_transition_count",0) or 0),
                        "tangential_hit_count":int(rr.get("tangential_hit_count",0) or 0),
                        "crossing_side_witnesses":list(rr.get("crossing_side_witnesses",[]) or []),
                        "endpoint_label":int(rr.get("endpoint_label",-1) or -1),
                        "endpoint_trace_status":str(rr.get("endpoint_trace_status") or ""),
                        "endpoint_role":str(rr.get("endpoint_role") or ""),
                        "capture":bool(rr.get("capture",False)),
                        "pre_ias_missing_frontier_candidate":rr.get("pre_ias_missing_frontier_candidate"),
                        "pre_ias_missing_frontier_capture":rr.get("pre_ias_missing_frontier_capture"),
                        "post_ias_frontier_capture":rr.get("post_ias_frontier_capture"),
                    }
                    hard_records.append(rec)
                _atomic_write_json(
                    witness_root/f"qtaim_hard_ray_witness_A{A+1}.json",
                    {
                        "schema":"qtaim-hard-ray-witness-v1",
                        "scientific_role":"DIAGNOSTIC_ONLY",
                        "atom_index":int(A),
                        "atom_label":f"{mol.atom_pure_symbol(A)}{A+1}",
                        "rays_total":int(len(dirs)),
                        "hard_failure_count":int(atom_hard_failures),
                        "records":hard_records,
                    },
                )
            except Exception as _wexc:
                log(f"QTAIM hard-ray witness artifact warning A{A+1}: {type(_wexc).__name__}: {_wexc}","WARN")

        if frac>max_prob_frac:
            top_reasons=sorted(reason_counts.items(),key=lambda kv:(-kv[1],kv[0]))[:3]
            log(f"QTAIM IAS-FIRST atom {A+1}: hard_problem_fraction={frac:.3f} > soft_threshold={max_prob_frac:.3f}; "
                f"methods={method_counts}; top_reasons={top_reasons}","WARN")
        else:
            top_reasons=sorted(reason_counts.items(),key=lambda kv:(-kv[1],kv[0]))[:3]
            log(f"QTAIM IAS-FIRST atom {A+1}: hard_problem_fraction={frac:.3f}; methods={method_counts}; top_reasons={top_reasons}","QTAIM")

    if bool(geometry_probe_only):
        total_probe_intersections=int(sum(int(r.get("mesh_intersections",0)) for r in probe_atom_records))
        total_probe_open=int(sum(int(r.get("open_rays",0)) for r in probe_atom_records))
        total_probe_different=int(sum(
            int((r.get("cellular_open_ray_challenge",{}) or {}).get("different_atom",0) or 0)
            for r in probe_atom_records
        ))
        total_probe_unresolved=int(sum(
            int((r.get("cellular_open_ray_challenge",{}) or {}).get("unresolved",0) or 0)
            for r in probe_atom_records
        ))
        total_probe_rays=int(sum(int(r.get("rays",0)) for r in probe_atom_records))
        frontier_candidates=max(
            [int(r.get("frontier_endpoint_candidates_before_cap",0)) for r in probe_atom_records] or [0]
        )
        frontier_selected=max(
            [int(r.get("frontier_endpoint_candidates",0)) for r in probe_atom_records] or [0]
        )
        probe_meta={
            "schema":"qtaim-ias-geometry-probe-v3",
            "geometry_probe_only":True,
            "total_rays":total_probe_rays,
            "total_intersections":total_probe_intersections,
            "hard_failures":0,
            "interval_contract_failures":0,
            "mesh_misses":0,
            "parity_failures":0,
            "open_rays":total_probe_open,
            "captured_rays":0,
            "frontier_candidates":frontier_candidates,
            "frontier_selected":frontier_selected,
            "atom_records":list(probe_atom_records),
            "ias_coverage_diagnostic_pass":True,
            "ias_geometry_certificate":ias_geometry_certificate,
            "ias_path_family_frontier_certificate":ias_path_frontier_certificate,
            "angular_quadrature_contract":angular_quadrature_contract,
            "ray_count":total_probe_rays,
            "cellular_open_ray_challenge":{
                "enabled":True,
                "different_atom":total_probe_different,
                "unresolved":total_probe_unresolved,
                "atom_count":len(probe_atom_records),
            },
            "probe_wall_seconds":float(time.perf_counter()-probe_started),
        }
        args._qtaim_primary_basin_backend_meta=probe_meta
        log(
            f"QTAIM IAS GEOMETRY-ONLY PREFLIGHT RETURN: atoms={len(probe_atom_records)} "
            f"rays={total_probe_rays} intersections={total_probe_intersections} open={total_probe_open} "
            f"frontier={frontier_selected}/{frontier_candidates} cellular_different={total_probe_different} "
            f"cellular_unresolved={total_probe_unresolved} wall={probe_meta['probe_wall_seconds']:.2f}s",
            "QTAIM",
        )
        return None,probe_meta

    if not xyz:
        # Targeted EXACT_REPAIR is a ray-delta transaction, not a complete production
        # basin. If every manifest ray remains unresolved, there can legitimately be
        # zero volume points. Return a complete structured empty observation here;
        # do not fall through to np.vstack([]), which would turn the intended
        # transaction observation into an unrelated ValueError. Baseline/full-volume
        # stages remain fail-closed.
        if _qtaim_targeted_empty_volume_allowed(args):
            args._qtaim_targeted_empty_volume=True
            _targeted_empty_meta={
                "backend":"ias_first_ray_quadrature",
                "method":"adaptive_proaim_promega_bvh",
                "level":int(level),
                "stage_kind":str(getattr(args,"_qtaim_ray_stage_kind","unknown")),
                "points":0,
                "weight_sum":0.0,
                "electron_number":0.0,
                "electron_number_target":float(getattr(mol,"nelectron",np.nan)) if np.isfinite(float(getattr(mol,"nelectron",np.nan))) else None,
                "electron_number_by_atom":{},
                "quadrature_weight_by_atom":{},
                "point_count_by_atom":{},
                "rays":int(total_rays),
                "problematic_rays":int(problematic_rays),
                "hard_failures":int(hard_failures),
                "endpoint_unresolved":int(endpoint_unresolved),
                "parity_failures":int(parity_failures),
                "mesh_misses":int(mesh_misses),
                "tail_failures":int(tail_failures),
                "interval_contract_failures":int(interval_contract_failures),
                "ray_unclassified":int(ray_unclassified),
                "ray_classification_pass":False,
                "ray_classification_structural_pass":False,
                "electron_number_error":float(abs(float(getattr(mol,"nelectron",0.0)))),
                "electron_number_scope":"ATOM_SUBSET" if _atom_subset else "GLOBAL_ATOM_PARTITION",
                "atom_subset":[int(a) for a in active_atoms] if _atom_subset else None,
                "targeted_ray_manifest_only":True,
                "targeted_ray_manifest_ids":sorted(int(x) for x in _targeted_ray_ids),
                "targeted_ray_success_ids":sorted(int(x) for x in targeted_success_ray_ids),
                "targeted_ray_manifest_count":int(len(_targeted_ray_ids)),
                "empty_targeted_observation":True,
                "empty_volume_reason":"ALL_TARGETED_MANIFEST_RAYS_UNRESOLVED_OR_UNPRODUCTIVE",
                "ias_first":True,
                "atom_records":atom_records,
                "ias_geometry_certificate":ias_geometry_certificate,
                "ias_path_coverage_pass":bool(ias_path_frontier_certificate.get("PASS",False)),
                "wall_seconds":float(time.perf_counter()-t0),
                "stage_scientific_certificate":{
                    "status":"DEFERRED_TARGETED_EMPTY_OBSERVATION",
                    "production_unchanged":True,
                    "authoritative_basin":False,
                },
            }
            args._qtaim_primary_basin_backend_meta=_targeted_empty_meta
            log(
                "QTAIM targeted ray-delta produced zero successful volume points; "
                "returning structured empty observation for transaction evaluation "
                "(baseline empty-volume guard remains fail-closed)",
                "QTAIM",
            )
            return (
                BasinResult(
                    np.empty((0,3),float),
                    np.empty((0,),float),
                    np.empty((0,),np.int32),
                    np.empty((0,3),float),
                    np.empty((0,2),np.int32),
                    1.0,
                    float(getattr(args,"basin_hmin",0.0)),
                    float(getattr(args,"basin_hmax",0.0)),
                    0.0,0,0.0,0,None,None
                ),
                _targeted_empty_meta,
            )
        raise RuntimeError("IAS-first ray quadrature generated no volume points")
    try:
        vm_pre=_qtaim_virtual_memory()
        log(
            f"QTAIM ray quadrature assembly preflight: blocks={len(xyz)} "
            f"points_est={sum(len(z) for z in xyz)} "
            f"available={vm_pre.available/2**20:.0f}MB "
            f"rss={psutil.Process(os.getpid()).memory_info().rss/2**20:.0f}MB",
            "RESOURCE",
        )
    except Exception:
        pass
    X=np.vstack(xyz); W=np.concatenate(wts); L=np.concatenate(labs).astype(np.int32); C=np.concatenate(class_codes).astype(np.int8)
    try:
        vm_asm=_qtaim_virtual_memory()
        log(
            f"QTAIM ray quadrature assembly: points={len(X)} "
            f"X_MB={X.nbytes/2**20:.1f} W_MB={W.nbytes/2**20:.1f} "
            f"L_MB={L.nbytes/2**20:.1f} available={vm_asm.available/2**20:.0f}MB",
            "RESOURCE",
        )
    except Exception:
        pass
    if len(C)!=len(X) or np.any(C<-1) or np.any(C>9): raise RuntimeError("IAS-first ray quadrature class-code cardinality failure")
    if np.any(~np.isfinite(X)) or np.any(~np.isfinite(W)) or np.any(W<=0) or np.any(L<0):
        raise RuntimeError("IAS-first ray quadrature produced invalid points/weights/labels")
    # ROOT PERFORMANCE POLICY: unresolved rays are deferred problem evidence.
    # Do not discard the entire baseline before measuring its actual electron impact.
    # The existing Auto recovery transaction consumes atom-level structural evidence
    # after this pass and reruns only implicated atoms.  This avoids the previous
    # failure mode in which a geometry classification warning prevented the very
    # electron-closure measurement that should determine whether recovery is needed.
    if hard_failures:
        meta_deferred = {
            "status":"DEFERRED_PROBLEM_EVIDENCE",
            "hard_failures":int(hard_failures),
            "strict_final_gate_preserved":True,
            "recovery_stage":bool(getattr(args,"_qtaim_ray_retrying",False)),
            "external_reference_dependency":False,
        }
        args._qtaim_deferred_hard_ray_meta = dict(meta_deferred)
        log(
            "QTAIM IAS-FIRST baseline: "
            f"hard/unresolved rays={int(hard_failures)} deferred as problem-atom evidence; "
            "continuing to electron-closure measurement (no external reference dependency)",
            "WARN" if not bool(getattr(args,"_qtaim_ray_retrying",False)) else "QTAIM"
        )
    rho_prod=_qtaim_scalar_values_chunked(field,X,args,context="ray_quadrature_rho")
    if not np.all(np.isfinite(rho_prod)):
        raise RuntimeError("IAS-first ray quadrature evaluated non-finite density values")
    _class_names={-1:"BETA_INNER",0:"OPEN_NO_CROSSING",1:"SINGLE_CROSSING",2:"MULTI_CROSSING",3:"CAPTURED",9:"UNCLASSIFIED"}
    ray_class_electrons={name:float(np.dot(W[C==code],rho_prod[C==code])) for code,name in _class_names.items() if np.any(C==code)}
    ray_class_electrons_by_atom={}
    for _A in range(mol.natm):
        _ma=(L==_A); ray_class_electrons_by_atom[str(_A)]={}
        for code,name in _class_names.items():
            _mm=_ma & (C==code)
            if np.any(_mm):
                ray_class_electrons_by_atom[str(_A)][name]=float(np.dot(W[_mm],rho_prod[_mm]))
    _class_total=float(sum(ray_class_electrons.values()))
    log("QTAIM ray-class electron accounting: "+str({"by_class":ray_class_electrons,"by_atom":ray_class_electrons_by_atom,"sum":_class_total,"target":float(getattr(mol,"nelectron",np.nan)),"error":abs(_class_total-float(getattr(mol,"nelectron",np.nan)))}),"QTAIM")
    electron_number=float(np.dot(W,rho_prod)); target_ne=float(getattr(mol,"nelectron",np.nan))
    electron_error=abs(electron_number-target_ne) if np.isfinite(target_ne) else np.nan
    electron_by_atom={str(a):float(np.dot(W[L==a],rho_prod[L==a])) for a in range(mol.natm) if np.any(L==a)}

    # Exact inner/outer decomposition using the same X,W,rho arrays.  This is
    # forensic bookkeeping only: it does not alter quadrature points or weights.
    inner_electron_by_atom={}; outer_electron_by_atom={}
    inner_weight_by_atom={}; outer_weight_by_atom={}
    beta_diag_by_atom={}
    for A in range(mol.natm):
        mA=(L==A)
        if not np.any(mA):
            continue
        OA=np.asarray(mol.atom_coord(A),float)
        rA=np.linalg.norm(X[mA]-OA[None,:],axis=1)
        betaA=float(beta_radii[A])
        minA=rA <= betaA + 1e-12
        maxA=~minA
        wA=W[mA]; rhoA=rho_prod[mA]
        inner_electron_by_atom[str(A)]=float(np.dot(wA[minA],rhoA[minA])) if np.any(minA) else 0.0
        outer_electron_by_atom[str(A)]=float(np.dot(wA[maxA],rhoA[maxA])) if np.any(maxA) else 0.0
        inner_weight_by_atom[str(A)]=float(np.sum(wA[minA])) if np.any(minA) else 0.0
        outer_weight_by_atom[str(A)]=float(np.sum(wA[maxA])) if np.any(maxA) else 0.0
        beta_diag_by_atom[str(A)]={
            "beta_bohr": betaA,
            "inner_points": int(np.count_nonzero(minA)),
            "outer_points": int(np.count_nonzero(maxA)),
            "inner_electrons": inner_electron_by_atom[str(A)],
            "outer_electrons": outer_electron_by_atom[str(A)],
            "inner_plus_outer": inner_electron_by_atom[str(A)] + outer_electron_by_atom[str(A)],
            "original_atom_electrons": electron_by_atom.get(str(A),0.0),
            "reconstruction_error": abs(
                inner_electron_by_atom[str(A)] + outer_electron_by_atom[str(A)]
                - electron_by_atom.get(str(A),0.0)
            ),
        }
    inner_electron_total=float(sum(inner_electron_by_atom.values()))
    outer_electron_total=float(sum(outer_electron_by_atom.values()))
    region_reconstruction_error=abs(inner_electron_total + outer_electron_total-electron_number)
    region_decomposition={
        "schema":"qtaim-ray-inner-outer-decomposition-v1",
        "beta_sphere_definition":"r <= beta_A",
        "total_electrons":float(electron_number),
        "inner_electrons":inner_electron_total,
        "outer_electrons":outer_electron_total,
        "inner_plus_outer":inner_electron_total+outer_electron_total,
        "reconstruction_error":float(region_reconstruction_error),
        "by_atom":beta_diag_by_atom,
        "no_additional_density_calls":True,
    }
    log(
        "QTAIM ray inner/outer electron decomposition: "
        f"inner={inner_electron_total:.12f} outer={outer_electron_total:.12f} "
        f"sum={inner_electron_total+outer_electron_total:.12f} "
        f"reconstruction_error={region_reconstruction_error:.3e}",
        "QTAIM"
    )
    weight_by_atom={str(a):float(np.sum(W[L==a])) for a in range(mol.natm) if np.any(L==a)}
    points_by_atom={str(a):int(np.count_nonzero(L==a)) for a in range(mol.natm)}
    electron_tol=float(getattr(args,"qtaim_ray_convergence_electron_tol",max(float(getattr(args,"charge_tol",2e-6))*10.0,1e-5)))

    # Deterministic shell diagnostics.  These are computed from the already
    # evaluated production rho values, so no duplicate density call is required.
    shell_edges=_qtaim_ray_shell_edges(0.0,max_r_base,args)
    shell_diag={}; tail_density_diag={}
    for A in range(mol.natm):
        m=(L==A)
        if not np.any(m): 
            continue
        Oa=np.asarray(mol.atom_coord(A),float)
        rr=np.linalg.norm(X[m]-Oa[None,:],axis=1)
        shell_diag[str(A)]={}
        for lo,hi in zip(shell_edges[:-1],shell_edges[1:]):
            mm=(rr>=lo-1e-12)&(rr<hi+1e-12)
            if np.any(mm):
                se=float(np.dot(W[m][mm],rho_prod[m][mm]))
                shell_diag[str(A)][f"{lo:g}-{hi:g}"]=se
        probe_radii=[float(x) for x in getattr(args,"qtaim_ray_tail_density_probe_points",[]) if float(x)<=max_r_base+1e-12]
        if probe_radii and bool(getattr(args,"_qtaim_ray_tail_density_diagnostic_enabled",True)):
            try:
                # Reuse the angular quadrature directions used by the basin.
                dirs_probe,_=_qtaim_ray_angular_quadrature(int(npol),int(naz))
                tail_density_diag[str(A)]=_qtaim_ray_tail_angular_diagnostic(field,mol,A,dirs_probe,probe_radii)
            except Exception as exc:
                tail_density_diag[str(A)]={"error":f"{type(exc).__name__}: {exc}"}

    shell_total=sum(sum(v.values()) for v in shell_diag.values())
    shell_nonnegative=True
    shell_growth_flags=[]
    neg_tol=float(getattr(args,"qtaim_ray_tail_shell_negative_tol",1e-10))
    growth_factor=float(getattr(args,"qtaim_ray_tail_shell_growth_factor",4.0))
    for A,vals in shell_diag.items():
        prev=None
        for key,val in vals.items():
            if float(val)<-neg_tol:
                shell_nonnegative=False
            lo_key=float(str(key).split("-")[0])
            if prev is not None and lo_key>=8.0 and prev>float(getattr(args,"qtaim_ray_convergence_min_shell_electrons",1e-12)):
                if float(val)>growth_factor*prev:
                    shell_growth_flags.append({"atom":A,"shell":key,"previous":prev,"current":float(val)})
            prev=float(val)
    radial_shell_sanity_pass=bool(shell_nonnegative and not shell_growth_flags)

    if sum(int(v) for v in ray_class_counts.values()) != int(total_rays):
        raise RuntimeError(
            f"QTAIM global ray classification cardinality failed: "
            f"classified={sum(int(v) for v in ray_class_counts.values())} total={total_rays} "
            f"counts={ray_class_counts}"
        )
    if not (0 <= int(open_rays) <= int(total_rays)):
        raise RuntimeError(
            f"QTAIM global ray bookkeeping invariant failed: open={open_rays} total={total_rays}"
        )
    # Final ray-stage accounting closure. Per-atom checks are already performed
    # inside the atom loop; these global checks close the entire production batch.
    if int(ray_unclassified) != 0:
        raise RuntimeError(
            f"QTAIM ray classification left unclassified rays: {ray_unclassified}/{total_rays}"
        )
    if sum(int(v) for v in ray_class_counts.values()) != int(total_rays):
        raise RuntimeError(
            f"QTAIM global ray classification cardinality failed at finalization: "
            f"classified={sum(int(v) for v in ray_class_counts.values())} total={total_rays} "
            f"counts={ray_class_counts}"
        )
    if not (0 <= int(open_rays) <= int(total_rays)):
        raise RuntimeError(
            f"QTAIM global ray open-count invariant failed at finalization: "
            f"open={open_rays} total={total_rays}"
        )
    if effective_endpoint_authority and int(endpoint_audit_requested_total) != int(endpoint_audited_total):
        raise RuntimeError(
            f"QTAIM authoritative endpoint-audit accounting closed with mismatch: "
            f"requested={endpoint_audit_requested_total} audited={endpoint_audited_total}"
        )
    # endpoint_audit accounting closed
    lap_audit=None


    bp=np.asarray(boundary_points,float) if boundary_points else np.empty((0,3),float)
    ba=np.asarray(boundary_pairs,np.int32) if boundary_pairs else np.empty((0,2),np.int32)
    blo=np.asarray(boundary_lo,float) if boundary_lo else np.empty((0,3),float)
    bhi=np.asarray(boundary_hi,float) if boundary_hi else np.empty((0,3),float)
    if len(bp):
        tree=cKDTree(bp); keep=[]; taken=np.zeros(len(bp),bool); dedup_tol=max(1e-6,10*float(getattr(args,"boundary_bisect_tol",1e-8)))
        for i in range(len(bp)):
            if taken[i]: continue
            ids=tree.query_ball_point(bp[i],r=dedup_tol); taken[ids]=True; keep.append(i)
        bp=bp[keep]; ba=ba[keep]; blo=blo[keep]; bhi=bhi[keep]

    tmp_basin_for_audit=BasinResult(X,W,L,bp,ba,0.0,
                                    float(np.min(W)) if len(W) else 0.0,
                                    float(np.max(W)) if len(W) else 0.0,0.0,0,
                                    0.0,0,blo,bhi)
    _lap_scope=str(getattr(args,"qtaim_ray_laplacian_audit_scope","final_only")).lower().strip()
    _lap_final=bool(getattr(args,"_qtaim_is_final_ray_stage",False)) or str(getattr(args,"_qtaim_ray_stage_kind","" )).lower()=="final"
    _lap_allowed=(not bool(getattr(args,"_qtaim_skip_laplacian_audit",False)) and (_lap_scope!="final_only" or _lap_final))
    lap_audit=( _qtaim_basin_laplacian_audit(field,tmp_basin_for_audit,mol,args) if _lap_allowed else {"status":"DEFERRED_PRODUCTION_FAST","PASS":True,"CERTIFIED":False,"deferred":True,"samples":0} )

    _ray_point_count_final=int(len(X))
    _ray_weight_sum_final=float(np.sum(W))
    try:
        del rho_prod
        _memory_release_runtime("post-ray-quadrature-release")
    except Exception:
        pass
    hard_pass=(hard_failures==0) if bool(getattr(args,"qtaim_ray_require_all_hard_failures_zero",True)) else (hard_failures/max(1,total_rays)<=max_prob_frac)
    atom_electron_sum_error=abs(float(sum(float(v) for v in electron_by_atom.values()))-electron_number)
    atom_electron_tol=max(1e-12,0.25*electron_tol)
    endpoint_audit_complete=(int(endpoint_audit_requested_total)==int(endpoint_audited_total))
    if args.strict and not bool(getattr(args,"_qtaim_ray_retrying",False)):
        if atom_electron_sum_error>atom_electron_tol:
            raise RuntimeError(f"IAS-first per-atom electron accounting identity failed: sum(N_A)={sum(electron_by_atom.values()):.12e} N={electron_number:.12e} error={atom_electron_sum_error:.3e} tol={atom_electron_tol:.3e}")
        if effective_endpoint_authority and not endpoint_audit_complete:
            raise RuntimeError(f"IAS-first endpoint audit completeness failed: requested={endpoint_audit_requested_total} audited={endpoint_audited_total}")
    if args.strict and not bool(getattr(args,"_qtaim_ray_retrying",False)) and np.isfinite(target_ne) and (
        (not np.isfinite(electron_number)) or electron_error>electron_tol
    ):
        try:
            closure_diag = {
                "schema":"qtaim-ray-electron-closure-failure-v1",
                "status":"FAIL",
                "electron_number":float(electron_number),
                "target_electrons":float(target_ne),
                "electron_error":float(electron_error),
                "tolerance":float(electron_tol),
                "missing_electrons":float(target_ne-electron_number),
                "electron_number_by_atom":{str(k):float(v) for k,v in electron_by_atom.items()},
                "quadrature_weight_by_atom":{str(k):float(v) for k,v in weight_by_atom.items()},
                "point_count_by_atom":{str(k):int(v) for k,v in points_by_atom.items()},
                "rays_total":int(total_rays),
                "ray_class_counts":dict(ray_class_counts),
                "hard_failures":int(hard_failures),
                "endpoint_unresolved":int(endpoint_unresolved),
                "parity_failures":int(parity_failures),
                "interval_contract_failures":int(interval_contract_failures),
                "endpoint_audit_requested":int(endpoint_audit_requested_total),
                "endpoint_audited":int(endpoint_audited_total),
                "endpoint_audit_unresolved_mismatches":int(endpoint_audit_unresolved_mismatches),
                "open_rays":int(open_rays),
                "captured_rays":int(captured_rays),
                "state_fingerprint":str(getattr(args,"_qtaim_active_state_fp","")),
            }
            cdir=Path(state_dir or getattr(args,"_qtaim_state_dir",getattr(args,"artifacts_dir",".")))
            cdir.mkdir(parents=True,exist_ok=True)
            _atomic_write_json(cdir/"ray_electron_closure_failure.json",closure_diag)
            log(
                "QTAIM electron-closure forensic artifact written: "
                f"missing={closure_diag['missing_electrons']:.6e} "
                f"by_atom={closure_diag['electron_number_by_atom']} "
                f"path={cdir/'ray_electron_closure_failure.json'}",
                "WARN"
            )
        except Exception as _closure_diag_exc:
            log(
                f"QTAIM electron-closure forensic artifact unavailable: "
                f"{type(_closure_diag_exc).__name__}: {_closure_diag_exc}",
                "WARN"
            )
        raise RuntimeError(
            f"IAS-first ray quadrature electron-number closure failed: "
            f"N={electron_number:.12e} target={target_ne:.12e} "
            f"error={electron_error:.3e} tol={electron_tol:.3e}; "
            f"closure forensic artifact=ray_electron_closure_failure.json"
        )
    if args.strict and not bool(getattr(args,"_qtaim_ray_retrying",False)) and not hard_pass:
        raise RuntimeError(f"IAS-first ray quadrature hard-failure contract failed: hard_failures={hard_failures} total_rays={total_rays}")
    if args.strict and not bool(getattr(args,"_qtaim_ray_retrying",False)) and bool(getattr(args,"qtaim_ray_strict_require_surface",True)) and not len(bp):
        raise RuntimeError("IAS-first strict surface contract failed: no certified IAS boundary samples were retained")

    _natural_component_plan=dict(getattr(args,"_qtaim_natural_open_ray_component_plan",{}) or {})
    _natural_good_ids=set(int(x) for x in (getattr(args,"_qtaim_natural_open_ray_component_good_ids",set()) or set()))
    _natural_bad_ids=set(int(x) for x in (getattr(args,"_qtaim_natural_open_ray_component_bad_ids",set()) or set()))
    _natural_resolved_nonopen_ids=set(int(x) for x in (getattr(args,"_qtaim_natural_open_ray_component_resolved_nonopen_ids",set()) or set()))
    _natural_bad_ids.difference_update(_natural_resolved_nonopen_ids)
    _natural_zero_ids=set(int(x) for x in (_natural_component_plan.get("zero_ids",[]) or []))
    _natural_authority=bool(getattr(args,"_qtaim_ray_domain_authority",{}).get("natural_open_domain",False))
    _natural_component_witness=dict(getattr(args,"_qtaim_auto_local_open_ray_witness",{}) or {})
    _natural_effectively_resolved_ids=_natural_good_ids | _natural_resolved_nonopen_ids
    _natural_remaining_zero_ids=_natural_zero_ids-_natural_effectively_resolved_ids
    # Recompute component-level residuals from actual final ray outcomes. A component
    # initially marked bad by the representative-only witness is allowed to clear only
    # when every ray in it was subsequently resolved either as explicitly open or through
    # a certified per-ray exact repair.
    _natural_residual_component_ids=[]
    for _ci,_comp in enumerate(_natural_component_plan.get("components",[]) or []):
        if any(int(rid) in _natural_remaining_zero_ids for rid in _comp):
            _natural_residual_component_ids.append(int(_ci))
    _natural_component_witness["bad_component_count_final"]=int(len(_natural_residual_component_ids))
    _natural_component_witness["unresolved_component_count_final"]=int(len(_natural_residual_component_ids))
    _natural_component_witness["resolved_nonopen_ray_ids"]=sorted(_natural_resolved_nonopen_ids)
    _natural_component_authority_pass=bool(
        (not _natural_authority)
        or (
            not _natural_remaining_zero_ids
            and not (_natural_good_ids & _natural_bad_ids)
            and not _natural_bad_ids
            and int(_natural_component_plan.get("component_count",0) or 0)==
                len(_natural_component_plan.get("all_representative_ids",[]) or [])
            and not bool(_natural_component_plan.get("uncertified_component_ids",[]) or [])
            and bool(_natural_component_witness.get("component_mode",False))
            and int(len(_natural_residual_component_ids))==0
        )
    )
    _natural_component_authorized_zero_count=int(len(_natural_good_ids & _natural_zero_ids))
    _natural_component_resolved_nonopen_count=int(len(_natural_resolved_nonopen_ids & _natural_zero_ids))
    _natural_component_unresolved_zero_count=int(len(_natural_remaining_zero_ids))

    _meta_stage_identity=str(getattr(args,"_qtaim_ray_stage_id",getattr(args,"_qtaim_ray_stage_kind","unknown")) or "").strip()
    _meta_coverage_raw=dict(getattr(args,"_qtaim_ias_ray_coverage_certificate",{}) or {})
    _meta_mesh_fp=str(
        getattr(args,"_qtaim_current_ias_mesh_fp","")
        or _meta_coverage_raw.get("result_mesh_fp","")
        or ""
    )
    _meta_coverage_bound=_qtaim_bind_ias_coverage_certificate(
        _meta_coverage_raw, stage_identity=_meta_stage_identity,
        ray_stage_cap=float(max_r_base), mesh_fp=_meta_mesh_fp,
    )
    meta={"backend":"ias_first_ray_quadrature","method":"adaptive_proaim_promega_bvh","level":int(level),
          "stage_kind":str(getattr(args,"_qtaim_ray_stage_kind","unknown")),
          "angular_npolar":int(npol),"angular_nazimuth":int(naz),"angular_rule":str(angular_rule),
          "inner_angular_points":int(getattr(args,"_qtaim_ray_inner_points_actual",getattr(args,"qtaim_ray_inner_angular_points",302))),
          "inner_angular_contract":dict(getattr(args,"_qtaim_ray_inner_angular_contract",{}) or {}),
          "inner_region_quadrature":"fixed_beta_sphere_angular_grid",
          "outer_region_quadrature":"adaptive_outer_angular_grid",
          "inner_radial_order":int(nin),"outer_radial_order":int(nout),
          "outer_panel_order_effective":int(getattr(args,"_qtaim_outer_panel_order_effective",getattr(args,"qtaim_ray_outer_panel_order",8))),
          "outer_panel_composite_enabled":bool(getattr(args,"qtaim_ray_outer_composite_panels",True)),
          "resolution_delta":int(res["resolution_delta"]),"points":int(_ray_point_count_final),"weight_sum":float(_ray_weight_sum_final),
          "electron_number":float(electron_number),"electron_number_target":float(target_ne) if np.isfinite(target_ne) else None,
          "electron_number_by_atom":electron_by_atom,"quadrature_weight_by_atom":weight_by_atom,"point_count_by_atom":points_by_atom,
          "inner_outer_decomposition":region_decomposition,
          "inner_electron_total":float(inner_electron_total),
          "outer_electron_total":float(outer_electron_total),
          "inner_plus_outer_reconstruction_error":float(region_reconstruction_error),
          "electron_number_error":float(electron_error) if np.isfinite(electron_error) else None,"electron_number_tolerance":float(electron_tol),
           "per_atom_electron_sum_error":float(atom_electron_sum_error),"per_atom_electron_tolerance":float(atom_electron_tol),
          "rays":int(total_rays),"problematic_rays":int(problematic_rays),"hard_failures":int(hard_failures),
          "endpoint_unresolved":int(endpoint_unresolved),"parity_failures":int(parity_failures),"mesh_misses":int(mesh_misses),
           "tail_failures":int(tail_failures),
           "interval_contract_failures":int(interval_contract_failures),
          "radial_shell_diagnostics":shell_diag,
          "radial_shell_sanity_pass":bool(radial_shell_sanity_pass),
          "radial_shell_growth_flags":shell_growth_flags,
          "tail_density_diagnostic":tail_density_diag,
          "laplacian_audit":lap_audit,
          "tail_extended_rays":int(sum(int(r.get("tail_extended_rays",0)) for r in atom_records)),
          "tail_review_rays":int(sum(int(r.get("tail_review_rays",0)) for r in atom_records)),
          "captured_rays":int(captured_rays),"multi_intersection_rays":int(multi_rays),"open_rays":int(open_rays),
          "ray_class_counts":dict(ray_class_counts),
          "ray_unclassified":int(ray_unclassified),
          # Legacy completeness telemetry only; it must never be the acceptance gate.
          "ray_classification_pass":bool(ray_unclassified==0 and sum(ray_class_counts.values())==total_rays),
          "ray_classification_structural_pass":bool(
              ray_unclassified==0
              and sum(ray_class_counts.values())==total_rays
              and hard_failures==0
              and parity_failures==0
              and interval_contract_failures==0
              and mesh_misses==0
              and tail_failures==0
          ),
          "electron_number_scope":"GLOBAL_ATOM_PARTITION" if not _atom_subset else "ATOM_SUBSET",
          "atom_subset":[int(a) for a in active_atoms] if _atom_subset else None,
          "targeted_frontier_repair_ray_count":int(len(getattr(args,"_qtaim_targeted_geometry_repair_ids",frozenset()) or set())),
          "targeted_frontier_repair_witness_count":int(len(getattr(args,"_qtaim_local_tail_exact_repair_ids",frozenset()) or set())),

           "ray_classification_counts_global":dict(ray_class_counts),
           "ray_total_global":int(total_rays),
          "targeted_ray_manifest_only":bool(_targeted_manifest_only),
          "targeted_ray_manifest_ids":sorted(int(x) for x in _targeted_ray_ids) if _targeted_manifest_only else [],
          "targeted_ray_success_ids":sorted(int(x) for x in targeted_success_ray_ids) if _targeted_manifest_only else [],
          "targeted_ray_manifest_count":int(len(_targeted_ray_ids)) if _targeted_manifest_only else 0,
            "ray_count_per_atom_actual":int(len(dirs)),
            "angular_points_actual":int(len(dirs)),
            "angular_rule_actual":str(angular_rule),
           "ray_unclassified_global":int(ray_unclassified),
           "ray_open_global":int(open_rays),
           "ray_stage_cache_weight_finite":bool(np.all(np.isfinite(np.asarray(W,float)))),
           "angular_quadrature_contract":dict(getattr(args,"_qtaim_ray_angular_quadrature_contract",{}) or {}),
          "ias_path_coverage_pass":bool(ias_path_frontier_certificate.get("PASS",False)),
          "ias_coverage_required_radius":float(getattr(args,"_qtaim_ias_ray_coverage_certificate",{}).get("required_radius",max_r_base)),
          "ias_ray_domain_projection":{
              "policy":"classify_only_intersections_within_beta_to_ray_cap",
              "out_of_domain_intersections_are_diagnostic":True,
              "raw_intersections_total":int(sum(int(x.get("raw_count",0)) for x in ray_geometry_domain_projection)),
              "domain_intersections_total":int(sum(int(x.get("domain_count",0)) for x in ray_geometry_domain_projection)),
              "beyond_domain_intersections_total":int(sum(int(x.get("beyond_domain_count",0)) for x in ray_geometry_domain_projection)),
              "below_or_beta_intersections_total":int(sum(int(x.get("below_or_at_beta_count",0)) for x in ray_geometry_domain_projection)),
              "projection_partition_residual":int(projection_partition_residual),
              "projection_partition_pass":bool(projection_partition_pass),
              "cache_projection_semantics":"raw_geometry_cached_then_domain_projected",
          },
          "ias_coverage_actual_radius":float(_qtaim_ias_coverage_actual_radius(getattr(args,"_qtaim_ias_ray_coverage_certificate",{}),0.0)),
          "ias_coverage_service_reason":getattr(args,"_qtaim_ias_ray_coverage_certificate",{}).get("reason"),
          "ias_coverage_service_certificate":_meta_coverage_bound,
          "ias_mesh_fingerprint":_meta_mesh_fp,
          "ias_ray_stage_cap":float(max_r_base),
          "ias_ray_stage_identity":_meta_stage_identity,
          "natural_open_ray_policy_revision":str(QTAIM_RAY_OPEN_DOMAIN_POLICY_REVISION),
          "natural_open_ray_component_plan":dict(_natural_component_plan),
          "natural_open_component_authority_pass":bool(_natural_component_authority_pass),
          "natural_open_component_authorized_zero_rays":int(_natural_component_authorized_zero_count),
          "natural_open_component_unresolved_zero_rays":int(_natural_component_unresolved_zero_count),
          "natural_open_component_resolved_nonopen_rays":int(_natural_component_resolved_nonopen_count),
          "natural_open_component_remaining_zero_ray_ids":sorted(int(x) for x in _natural_remaining_zero_ids),
          "natural_open_component_good_rays":int(len(_natural_good_ids)),
          "natural_open_component_bad_rays":int(len(_natural_bad_ids)),
          "natural_open_component_witness":dict(_natural_component_witness),
          "radial_rule_contract_failures":int(radial_rule_contract_failures),
          "open_ray_endpoint_certification_required":bool(effective_endpoint_authority),
          "tail_handoff_endpoint_forcing":False,
          "open_ray_endpoint_certification_authoritative":bool(effective_endpoint_authority),
          "open_ray_endpoint_audit_fraction":float(getattr(args,"qtaim_ray_open_multipath_endpoint_audit_fraction",0.02)),
          "endpoint_audit_parity_mismatches":int(endpoint_audit_parity_mismatches),
          "endpoint_audit_unresolved_diagnostic":int(endpoint_audit_unresolved_diagnostic),
           "endpoint_audit_requested":int(endpoint_audit_requested_total),"endpoint_audited":int(endpoint_audited_total),
           "endpoint_audit_complete":bool(endpoint_audit_complete),
           "endpoint_execution_spine_witness":dict(getattr(args,"_qtaim_endpoint_policy_witness",{}) or {}),
          "endpoint_audit_unresolved_mismatches":int(endpoint_audit_unresolved_mismatches),
           "endpoint_audit_resolved_by_capture":int(endpoint_audit_resolved_by_capture),
           "ias_coverage_diagnostic_pass":bool(
                hard_failures==0
                and interval_contract_failures==0
                and mesh_misses==0
                and (
                    not effective_endpoint_authority
                    or (
                        endpoint_audit_unresolved_mismatches==0
                        and endpoint_audit_unresolved_diagnostic==0
                    )
                )
            ),
          "open_ray_fraction":float(open_rays/max(1,total_rays)),
          "mesh_intersections":int(total_intersections),"boundary_samples":int(len(bp)),"hard_failure_contract_pass":bool(hard_pass),
          "atom_records":atom_records,"ias_first":True,
          "ias_outer_frontier_diagnostic":list(getattr(args,"_qtaim_ias_outer_frontier_diagnostic",[]) or []),
          "ray_crossing_forensic_schema":QTAIM_RAY_FORENSIC_SCHEMA,
          "ray_crossing_forensics_enabled":bool(getattr(args,"qtaim_ray_crossing_forensics",DEFAULTS["qtaim_ray_crossing_forensics"])),
          "ray_crossing_forensic_summary_by_atom":forensic_summary_by_atom,
          "ray_endpoint_batch_enabled":bool(getattr(args,"qtaim_ray_endpoint_batch_enabled",True)),
          "rk45_batch_enabled":bool(getattr(args,"qtaim_rk45_batch_enabled",True)),
          "ray_endpoint_batch_size":int(getattr(args,"qtaim_ray_endpoint_batch_size",64)),
          "rk45_batch_size":int(getattr(args,"qtaim_rk45_batch_size",64)),
          "ray_endpoint_batch_points":int(_ias_perf_snapshot(args).get("ray_endpoint_batch_points",0)),
          "ray_endpoint_batch_includes_tail_handoff_zero_crossing":True,
          "ray_endpoint_batch_scalar_fallbacks":int(_ias_perf_snapshot(args).get("ray_endpoint_batch_scalar_fallbacks",0)),
          "ray_endpoint_batch_wall_seconds":float(_ias_perf_snapshot(args).get("ray_endpoint_batch_wall_seconds",0.0)),
          "rk45_batch_calls":int(_ias_perf_snapshot(args).get("rk45_batch_calls",0)),
          "rk45_batch_points":int(_ias_perf_snapshot(args).get("rk45_batch_points",0)),
          "rk45_batch_wall_seconds":float(_ias_perf_snapshot(args).get("rk45_batch_wall_seconds",0.0)),
          "beta_sphere_inner_region":True,"beta_sphere_nonoverlap_cap_factor":0.45,
          "beta_sphere_radii_bohr":[float(x) for x in beta_radii],"grid_not_authoritative":True,"ray_spatial_index":"BVH" if bool(getattr(args,"qtaim_ray_use_bvh",True)) else "full_scan",
          "wall_seconds":float(time.perf_counter()-t0),
          "endpoint_policy":"FINITE-IAS-CROSSINGS-FIRST; zero-intersection rays use local cellular evidence and targeted authoritative endpoint resolution when unresolved; endpoint ODE is never a global sweep",
          "frontier_endpoint_audit":bool(getattr(args,"qtaim_ray_frontier_endpoint_audit",DEFAULTS["qtaim_ray_frontier_endpoint_audit"])),
          "frontier_endpoint_authority_in_convergence":bool(frontier_authority_allowed),
          "frontier_endpoint_authority_incomplete":bool(frontier_authority_incomplete),
          "frontier_endpoint_authority_sampled":bool(frontier_authority_sampled),
          "frontier_endpoint_authority_complete":bool(frontier_authority_complete),
          "frontier_endpoint_authority_coverage_fraction":float(frontier_authority_coverage_fraction),
          "frontier_endpoint_requested":int(frontier_endpoint_requested),
          "frontier_endpoint_audited":int(frontier_endpoint_audited),
          "frontier_endpoint_unresolved":int(frontier_endpoint_unresolved),
          "frontier_endpoint_label_disagreements":int(frontier_endpoint_disagreement),
          "frontier_endpoint_authority_pass":bool(frontier_authority_pass),
          "ias_geometry_certificate":ias_geometry_certificate,
          "bvh_audit_samples":int(getattr(args,"_qtaim_bvh_audit_samples",0)),
          "bvh_audit_mismatches":int(getattr(args,"_qtaim_bvh_audit_mismatches",0)),
          "bvh_audit_pass":bool(int(getattr(args,"_qtaim_bvh_audit_mismatches",0))==0)}
    meta["tail_capture_consistency_audit"]=_qtaim_tail_capture_consistency_audit(
        atom_records,
        state_dir=(state_dir or getattr(args,"_qtaim_state_dir",getattr(args,"artifacts_dir",".")))
    )
    meta["stage_scientific_certificate"]=_qtaim_ray_stage_scientific_certificate(meta,args)
    args._qtaim_primary_basin_backend_meta=meta
    _qtaim_write_motor_debug_manifest(args, stage=str(getattr(args,"_qtaim_ray_stage_kind","ray_stage")), mol=mol, meshes=meshes, meta=meta, state_dir=state_dir)
    cache_stats=dict(getattr(args,"_qtaim_stage_cache_stats",{}) or {})
    meta["persistent_stage_cache_stats"]=cache_stats
    try:
        _atomic_write_json(Path(state_dir or getattr(args,"_qtaim_state_dir",getattr(args,"artifacts_dir",".")))/"persistent_stage_cache_stats.json",cache_stats)
    except Exception:
        pass
    log(f"QTAIM IAS-FIRST basin: level={level} rays={total_rays} hard_failures={hard_failures} captures={captured_rays} open={open_rays} multi={multi_rays} boundary_samples={len(bp)} wall={meta['wall_seconds']:.2f}s cache_hits={cache_stats.get('hits',0)} cache_misses={cache_stats.get('misses',0)}","QTAIM")
    if endpoint_audit_parity_mismatches or endpoint_audit_unresolved_diagnostic or hard_failures:
        log(
            f"QTAIM IAS coverage diagnostic: hard_failures={hard_failures} "
            f"endpoint_parity_mismatches={endpoint_audit_parity_mismatches} "
        f"endpoint_unresolved_mismatches={endpoint_audit_unresolved_mismatches} "
            f"endpoint_unresolved={endpoint_audit_unresolved_diagnostic} "
            f"endpoint_resolved_by_capture={endpoint_audit_resolved_by_capture} "
            f"endpoint_gate_pass={bool(hard_failures==0 and endpoint_audit_unresolved_mismatches==0 and (not _qtaim_ray_endpoint_audit_is_authoritative(args,mol) or endpoint_audit_unresolved_diagnostic==0))}",
            "WARN"
        )
    return BasinResult(X,W,L,bp,ba,0.0,float(np.min(W)) if len(W) else float(args.basin_hmin),float(np.max(W)) if len(W) else float(args.basin_hmax),0.0,0,0.0,int(total_rays),blo,bhi),meta
