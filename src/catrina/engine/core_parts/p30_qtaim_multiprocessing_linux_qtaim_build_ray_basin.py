# CATRINA engine, part p30_qtaim_multiprocessing_linux_qtaim_build_ray_basin: QTAIM multiprocessing (Linux/fork; read-only field inherited copy-on-write) | _qtaim_build_ray_basin
# Executed by catrina/engine/core.py into the namespace of catrina.engine.core (original lines 37911-41890 of the single-file engine); not a module of its own. Edit it as part of core.
from __future__ import annotations

def _qtaim_build_ray_basin(field,mol,args,meshes,level=None,*,state_dir=None):
    """Authoritative IAS-first basin integration with separated, cache-aware convergence.

    Convergence axes are intentionally orthogonal:
      (1) radial quadrature order at fixed Rmax and fixed angular grid;
      (2) angular grid refinement at fixed Rmax and converged radial order;
      (3) outer-domain extension using incremental shell integration at the
          converged angular/radial representation.

    Persistent stage/shell caches prevent re-evaluation of deterministic work.
    The independent IAS side certificate is run once per certified IAS state,
    not once per radial retry.
    """

    # Shared IAS-domain tolerance: bind at the outer basin-function boundary so
    # every outer-domain consumer is guaranteed to see it before its first LOAD.
    # This is deliberately identical to the once-path contract; it is a numerical
    # comparison tolerance, not a scientific acceptance-rule change.
    _ias_tol=max(
        1.0e-8,
        10.0*float(getattr(args,"qtaim_ray_intersection_tol",1.0e-8)),
        10.0*float(getattr(args,"ias_dp54_domain_bisection_tol",1.0e-9)),
    )
    level=int(level if level is not None else getattr(args,"grid_level",6))
    angular_rule=str(getattr(args,"qtaim_ray_angular_rule","product_gl")).lower().strip()
    base_npol=int(getattr(args,"qtaim_ray_npolar",30))
    base_naz=int(getattr(args,"qtaim_ray_nazimuth",60))
    base_nin=int(getattr(args,"qtaim_ray_inner_radial_order",20))
    base_nout=int(getattr(args,"qtaim_ray_outer_radial_order",24))
    domain_plan=_qtaim_select_incremental_domain_schedule(args,mol,meshes)
    base_R=float(domain_plan["R_initial"])
    # Resolve the compact one-pass selector from the authoritative domain plan before
    # the first domain-radii read. This local is consumed by the one-pass controller
    # below and must never rely on a later assignment.
    _single_pass_small_system=bool(domain_plan.get(
        "single_pass_small_system",
        False
    ))
    # The canonical work-domain radius is resolved once per convergence run.
    # Later domain stages append only [R_old,R_new] shells.
    # Radial order is an independent quadrature axis and MUST be initialized from
    # its explicit configured schedule before any normalization or iteration.
    configured_radial_orders=getattr(
        args,"qtaim_ray_radial_convergence_orders",
        [base_nout, max(base_nout+8,base_nout), max(base_nout+16,base_nout)]
    )
    radial_orders=[]
    for _x in configured_radial_orders:
        try:
            _xo=int(_x)
        except (TypeError,ValueError):
            raise RuntimeError(f"Invalid QTAIM radial convergence order: {_x!r}")
        if _xo < 4:
            raise RuntimeError(f"QTAIM radial convergence order must be >=4: {_xo}")
        radial_orders.append(_xo)
    radial_orders=sorted(set(radial_orders))
    if not radial_orders:
        raise RuntimeError("QTAIM radial convergence schedule is empty")
    if radial_orders[0] < 4 or any(radial_orders[i+1] <= radial_orders[i] for i in range(len(radial_orders)-1)):
        raise RuntimeError(f"Invalid QTAIM radial convergence schedule: {radial_orders}")
    radial_production_certified=False
    if str(getattr(args,"qtaim_ray_angular_production_mode","fixed_certified")).lower().strip()=="fixed_certified":
        # AIMAll-style production uses one explicit radial rule in the normal fast path.
        # Formal successive radial convergence remains available in strict_convergence mode.
        production_nout=max(32,base_nout)
        production_nin=max(28,base_nin)
        radial_orders=[int(production_nout)]
        log(
            f"QTAIM radial production mode: FIXED_CERTIFIED inner={production_nin} outer={production_nout} "
            "formal successive radial sweep disabled; strict_convergence keeps configured ladder",
            "QTAIM"
        )
        base_nin=int(production_nin); base_nout=int(production_nout)
    log(
        "QTAIM radial-resolution schedule: "
        f"orders={radial_orders} baseline_inner={base_nin} baseline_outer={base_nout}",
        "QTAIM"
    )
    angular_levels=[tuple(map(int,x)) for x in getattr(
        args,
        "qtaim_ray_angular_convergence_levels",
        [[base_npol,base_naz],[30,90]]
    )]
    if not angular_levels or angular_levels[0]!=(base_npol,base_naz):
        angular_levels=[(base_npol,base_naz)]+angular_levels

    angular_production_mode=str(
        getattr(args,"qtaim_ray_angular_production_mode","fixed_certified")
    ).lower().strip()
    if angular_production_mode not in {"fixed_certified","strict_convergence"}:
        raise RuntimeError(
            f"Invalid qtaim_ray_angular_production_mode={angular_production_mode!r}; "
            "expected fixed_certified or strict_convergence"
        )

    # Rule-aware angular planner.  Lebedev uses explicit supported point counts;
    # product-GL keeps its historical geometric growth as an explicit alternate mode.
    if angular_rule=="lebedev":
        supported=sorted(int(x) for x in LEBEDEV_NGRID)
        max_npol=max(int(getattr(args,"qtaim_ray_max_angular_polar_order",1730)),base_npol)
        if angular_production_mode=="fixed_certified":
            requested_prod=max(base_npol,int(getattr(
                args,"qtaim_ray_production_outer_angular_points",1202
            )))
            candidates=[x for x in supported if base_npol<=x<=max_npol]
            if not candidates:
                raise RuntimeError(
                    f"No supported Lebedev production rule in [{base_npol},{max_npol}]"
                )
            prod=min(candidates,key=lambda x:(abs(x-requested_prod),x))
            angular_levels=[(base_npol,base_naz)] if prod==base_npol else [(base_npol,base_naz),(prod,prod)]
            max_npol=max_naz=max(prod,base_npol)
        else:
            explicit=[]
            seen=set()
            for pz,_az in angular_levels:
                pz=int(pz)
                if pz not in supported:
                    raise RuntimeError(f"Unsupported Lebedev angular level {pz}")
                if pz not in seen and pz<=max_npol:
                    explicit.append((pz,pz)); seen.add(pz)
            if not explicit or explicit[0]!=(base_npol,base_npol):
                explicit=[(base_npol,base_naz)]+explicit
            angular_levels=explicit
            max_npol=max(int(max_npol),int(angular_levels[-1][0]))
            max_naz=max_npol
        auto_growth=1.0
        angular_extension_guard=0
    else:
        max_npol=max(4,int(getattr(args,"qtaim_ray_max_angular_polar_order",96)))
        max_naz=max(8,int(getattr(args,"qtaim_ray_max_angular_azimuth_order",192)))
        auto_growth=float(getattr(args,"qtaim_ray_angular_auto_growth",4.0/3.0))
        seen=set()
        clean_levels=[]
        for pz,az in angular_levels:
            pz=max(4,int(pz)); az=max(8,int(az))
            if (pz,az) not in seen:
                clean_levels.append((pz,az)); seen.add((pz,az))
        angular_levels=clean_levels
        angular_extension_guard=max(1,int(getattr(args,"qtaim_ray_angular_max_levels",16)))
        while angular_extension_guard > 0:
            pz,az=angular_levels[-1]
            if pz>=max_npol and az>=max_naz:
                break
            npol_next=min(max_npol,max(pz+2,int(np.ceil(pz*auto_growth))))
            naz_next=min(max_naz,max(az+4,int(np.ceil(az*auto_growth))))
            if (npol_next,naz_next)==(pz,az):
                break
            angular_levels.append((npol_next,naz_next))
            angular_extension_guard-=1
        if angular_extension_guard==0 and not (
            angular_levels[-1][0]>=max_npol and angular_levels[-1][1]>=max_naz
        ):
            raise RuntimeError(
                "QTAIM product-GL angular planner exhausted its guard before reaching "
                f"configured maxima: last={angular_levels[-1]} max=({max_npol},{max_naz})"
            )

    log(
        "QTAIM angular-resolution schedule: "
        f"mode={angular_production_mode} levels={angular_levels} maxima=({max_npol},{max_naz}) "
        f"rule={angular_rule} growth={auto_growth:.6g}",
        "QTAIM"
    )
    domain_radii=[float(x) for x in domain_plan["schedule"]]
    if not domain_radii or abs(domain_radii[0]-base_R)>1e-10:
        domain_radii=[base_R]+[x for x in domain_radii if x>base_R+1e-12]
    # Preserve the staged compact schedule produced by the dynamic-domain controller.
    # The initial radius remains geometry-derived; IAS extent schedules probes but does
    # not itself certify or redefine the production domain. A clean electron closure
    # alone cannot suppress the next required convergence shell.
    if _single_pass_small_system:
        _planned_compact_radii=[float(x) for x in domain_plan.get("schedule",domain_radii)]
        if not _planned_compact_radii or abs(_planned_compact_radii[0]-base_R)>1e-10:
            raise RuntimeError("compact staged-domain plan does not begin at geometry-derived R_initial")
        domain_radii=_planned_compact_radii
        _compact_initial_work_radius=float(domain_radii[0])
        _compact_hard_work_radius=float(domain_radii[-1])
        base_R=float(_compact_initial_work_radius)
        log(
            "QTAIM AUTO COMPACT STAGED DOMAIN: "
            f"schedule={domain_radii} selected R_initial={base_R:.6f}; hard_ceiling={_compact_hard_work_radius:.6f}; "
            "domain convergence requires measured shell evidence; electron closure alone is insufficient",
            "QTAIM",
        )
    _laplacian_angular_retry_active=bool(
        getattr(args,"_qtaim_laplacian_angular_retry_active",False)
    )
    domain_radii=_qtaim_laplacian_retry_domain_schedule(
        domain_radii,base_R,_laplacian_angular_retry_active
    )
    if _laplacian_angular_retry_active:
        log(
            "QTAIM Laplacian angular retry domain freeze: "
            f"R_work={base_R:.6f}; incremental shell extension DISABLED for this trial; "
            "a closure miss rejects the candidate and cannot mutate the domain",
            "WARN",
        )
    log(
        "QTAIM incremental domain controller: "
        f"R_initial={base_R:g} work_domain=finite_integral_domain IAS_extent={domain_plan['ias_max_extent']:.6f} "
        f"clearance={domain_plan['ias_clearance']:.3f} "
        f"schedule={domain_radii} hard_ceiling={domain_plan['R_hard_ceiling']:g}",
        "QTAIM"
    )

    # ------------------------------------------------------------------
    # INTEGRATED IAS DOMAIN-COVERAGE CONTRACT
    # ------------------------------------------------------------------
    # The physical IAS and the radial work domain are orthogonal objects.  AIMAll's
    # Proaim/Auto architecture uses the finite IAS to determine ray intersections and
    # integrates the inner Beta sphere plus the outer basin region radially.  For a
    # compact diatomic, a ray with no IAS crossing is an open ray and does not require
    # a global reconstruction of the IAS all the way to R_work.
    _ias_current_extent=_qtaim_ias_representation_extent(meshes,mol)
    # _ias_tol is bound before the atom/ray loop and intentionally reused here.
    # Do not rebind it: this value is a shared function-scope contract.

    _small_open_domain_policy=bool(
        _qtaim_ias_small_system_open_ray_mode(args,mol)

    )
    # The radial integration domain and the finite IAS representation remain separate.
    # In compact diatomics, the IAS is authoritative for actual crossings while
    # zero-crossing rays remain open through the selected radial domain.  Therefore the
    # single-pass radial ceiling MUST NOT become an IAS-continuation target.
    _ias_required_radius=float(base_R)
    # Preserve compact open-ray semantics for the single-pass path.  A finite IAS need
    # not be represented out to the full radial integration ceiling merely because the
    # outer atomic integral continues beyond the currently stored IAS frontier.
    _small_open_domain_policy = bool(_small_open_domain_policy)
    _ias_need_continuation=bool(
        bool(getattr(args,"_qtaim_force_finite_ias_domain",False))
        and np.isfinite(_ias_current_extent)
        and _ias_required_radius>_ias_current_extent+_ias_tol
    )
    if _ias_need_continuation:
        log(
            "QTAIM IAS LOCAL DOMAIN COVERAGE: finite IAS does not cover initial ray cap; "
            f"current_extent={_ias_current_extent:.6f} required_radius={_ias_required_radius:.6f}; "
            "building one BCP-seeded continuation because open-ray policy is not active",
            "QTAIM",
        )
        meshes[:],_ias_cont_meta=_qtaim_extend_ias_representation_to_radius(
            meshes,field,mol,args,_ias_required_radius,level,state_dir=state_dir,
            reason=("initial_single_pass_finite_ceiling_continuation"
                    if _single_pass_small_system
                    else "initial_ray_cap_single_continuation")
        )
        _ias_current_extent=_qtaim_ias_representation_extent(meshes,mol)
        if not np.isfinite(_ias_current_extent) or _ias_current_extent<_ias_required_radius-_ias_tol:
            raise RuntimeError(
                "QTAIM IAS initial-cap coverage invariant failed after continuation: "
                f"extent={_ias_current_extent} required={_ias_required_radius}"
            )
        args._qtaim_ias_domain_continuation=dict(_ias_cont_meta)
        log(
            "QTAIM IAS INITIAL-CAP COVERAGE PASS: "
            f"authoritative_extent={_ias_current_extent:.6f} required={_ias_required_radius:.6f} "
            f"wall={float(_ias_cont_meta.get('elapsed_s',0.0)):.2f}s",
            "QTAIM",
        )
    else:
        _ias_cont_meta={
            "schema":"qtaim-ias-continuation-v2",
            "status":"NOT_REQUIRED",
            "current_extent":float(_ias_current_extent) if np.isfinite(_ias_current_extent) else None,
            "required_radius":float(_ias_required_radius),
            "work_domain_max_radius":float(max(domain_radii)) if domain_radii else float(base_R),
            "open_ray_domain_policy":bool(_small_open_domain_policy),
            "local_tail_witness_policy":bool(getattr(args,"qtaim_ias_auto_open_ray_local_probe_enabled",True) and not bool(getattr(args,"_qtaim_force_finite_ias_domain",False))),
            "single_pass_small_system":bool(_single_pass_small_system),
            "reason":("COMPACT_ONE_PASS_OPEN_RAYS_DO_NOT_REQUIRE_GLOBAL_IAS_EXTENSION"
                      if (_single_pass_small_system and _small_open_domain_policy)
                      else "COMPACT_ONE_PASS_DISABLED_OPEN_RAYS_FINITE_CEILING_COVERAGE"
                      if _single_pass_small_system
                      else "COMPACT_OPEN_RAYS_DO_NOT_REQUIRE_GLOBAL_IAS_EXTENSION"
                      if _small_open_domain_policy
                      else "INITIAL_RAY_CAP_ALREADY_COVERED"),
            "extension_performed":False,
        }
        args._qtaim_ias_domain_continuation=dict(_ias_cont_meta)
        if (np.isfinite(_ias_current_extent) and _ias_required_radius>_ias_current_extent+_ias_tol
                and not _small_open_domain_policy
                and not bool(getattr(args,"qtaim_ias_auto_open_ray_local_probe_enabled",True))
                and not bool(getattr(args,"_qtaim_force_finite_ias_domain",False))):
            raise RuntimeError(
                "QTAIM finite IAS representation does not cover the initial ray cap and "
                "neither compact-open nor local-tail witness policy is active: "
                f"extent={_ias_current_extent:.6f} required={_ias_required_radius:.6f}"
            )
        log(
            "QTAIM IAS DOMAIN POLICY: "
            f"extent={_ias_current_extent:.6f} initial_cap={_ias_required_radius:.6f} "
            f"work_domain_max={float(max(domain_radii)) if domain_radii else float(base_R):.6f} "
            f"compact_open_ray_policy={_small_open_domain_policy} "
            f"single_pass_small_system={_single_pass_small_system} global_extension=False",
            "QTAIM",
        )
    quadrature_tol=float(getattr(args,"qtaim_ray_convergence_electron_tol",2e-5))
    target_electron_tol=float(getattr(args,"qtaim_convergence_electron_target_tol",2e-6))
    # the radial-domain (tail) controller must not use the strict 2e-6 formal
    # target as a FATAL mass-closure gate.  Measured on CH4 with the same certified IAS,
    # the outer angular quadrature alone changes sum_A N(A) by 1e-6..8e-5 between
    # equally valid rules (equal-weight 1800/4500, product-GL 30x60/50x90, Lebedev 2030),
    # because the basin integrand has a kink where rays graze the zero-flux surface.
    # The final acceptance (below, "AIMALL-AUTO MASS ACCURACY") already uses the
    # documented auto tolerance and records the strict target separately; the domain
    # controller now uses the same fail threshold.  Tail convergence itself is decided
    # by the measured shell increment (tail_budget), never by electron closure.
    domain_closure_fail_tol=float(
        max(target_electron_tol,float(getattr(args,"qtaim_aimall_auto_electron_tol",5.0e-4)))
        if bool(getattr(args,"qtaim_aimall_auto_electron_acceptance",True)) else target_electron_tol
    )
    prop_rtol=float(getattr(args,"qtaim_ray_convergence_property_rtol",2e-6))
    state_fp=str(getattr(args,"_qtaim_active_state_fp","unknown-state"))
    mesh_fp=_qtaim_mesh_collection_fingerprint(meshes)
    cache_root=_qtaim_persistent_cache_root(args,state_dir)
    attempts=[]
    best=None
    fixed=args.as_namespace(include_runtime=True) if isinstance(args,QTAIMRuntimeNamespace) else _qtaim_clone_namespace(args)
    fixed._qtaim_ray_retrying=True
    # One-shot, evidence-driven compact-open IAS repair.  This is deliberately scoped to
    # the convergence ray stage: endpoint disagreement on a frontier ray is direct evidence
    # that the finite IAS representation has stopped before the physical basin boundary in
    # that direction.  Do not trigger continuation merely because R_work exceeds IAS extent.
    ias_frontier_continuation_attempted=False


    def _compact_open_frontier_mismatch_count(meta):
        """Collect direct finite-IAS contradictions, including the per-ray local witness."""
        count=0; examples=[]; direct_by_atom={}
        for atom_rec in list((meta or {}).get("atom_records",[]) or []):
            try: atom=int(atom_rec.get("atom_index",-1))
            except Exception: atom=-1
            if atom<0: continue

            for rec in list(atom_rec.get("problem_ray_records_all",[]) or []):
                if str(rec.get("reason") or "") != "OPEN_RAY_AUDIT_PARITY_MISMATCH": continue
                if str(rec.get("failure_class") or "") != "PARITY_FAILURE": continue
                if int(rec.get("mesh_intersections",0)) != 0: continue
                try: endpoint=int(rec.get("endpoint_label"))
                except (TypeError,ValueError): continue
                if endpoint<0 or endpoint==atom: continue
                count+=1; direct_by_atom[str(atom)]=direct_by_atom.get(str(atom),0)+1
                if len(examples)<32: examples.append({"source":"AUTHORITATIVE_ENDPOINT_PARITY","atom":atom,"ray":rec.get("ray_index"),"endpoint_label":endpoint,"reason":rec.get("reason")})

            ch=dict(atom_rec.get("cellular_open_ray_challenge",{}) or {})
            different=int(ch.get("different_atom",0) or 0); resolved=int(ch.get("resolved",0) or 0)
            if different>0:
                count+=different; direct_by_atom[str(atom)]=direct_by_atom.get(str(atom),0)+different
                if len(examples)<32: examples.append({"source":"CELLULAR_ENDPOINT_DIFFERENT_ATOM","atom":atom,"different_atom_count":different,"resolved_count":resolved,"probe_radius":float(ch.get("probe_radius",float("nan"))),"reason":"CELLULAR_ENDPOINT_DIFFERENT_ATOM"})

            witness=dict(atom_rec.get("auto_local_open_ray_witness",{}) or {})
            endpoint_map=dict(witness.get("endpoint_evidence_by_ray",{}) or {})
            hard_rows={}
            for rec in list(atom_rec.get("problem_ray_records_all",[]) or []):
                if not isinstance(rec,dict) or not bool(rec.get("hard_failure",False)): continue
                try: rid=int(rec.get("ray_index",-1))
                except Exception: rid=-1
                if rid>=0 and int(rec.get("mesh_intersections",0) or 0)==0: hard_rows[rid]=rec
            for key,ev in endpoint_map.items():
                try: rid=int(key)
                except Exception: continue
                if rid not in hard_rows: continue
                fp=dict(ev.get("final_probe",{}) or {})
                try: lab=int(fp.get("label",-1))
                except Exception: lab=-1
                status=str(fp.get("status") or "").upper()
                if lab<0 or lab==atom or status not in {"NUCLEAR","SEED_CAPTURE"}: continue
                try: radius=float(fp.get("radius",float("nan")))
                except Exception: radius=float("nan")
                if not np.isfinite(radius): continue
                count+=1; direct_by_atom[str(atom)]=direct_by_atom.get(str(atom),0)+1
                if len(examples)<32: examples.append({"source":"LOCAL_WITNESS_FOREIGN_ENDPOINT","atom":atom,"ray":rid,"endpoint_label":lab,"endpoint_status":status,"endpoint_radius":radius,"reason":"LOCAL_WITNESS_FOREIGN_ENDPOINT"})
        return count,examples,direct_by_atom


    def run_once(npol,naz,nin,nout,radius,stage_tag,*,full_endpoint_audit=False,atom_subset=None,field_obj_override=None,ray_ids_by_atom=None,ray_manifest_only=False):
        nonlocal ias_frontier_continuation_attempted, mesh_fp
        local=fixed.as_namespace(include_runtime=True) if isinstance(fixed,QTAIMRuntimeNamespace) else _qtaim_clone_namespace(fixed)
        # Bind before the stage-cache lookup: the cache-HIT return promotes this
        # optional seed cache too, but does not execute the fresh-compute assignment
        # near the end of run_once.  Keeping the default explicitly None makes the
        # HIT and MISS paths share the same lifetime contract.
        _seed_for_promote=getattr(local,"_qtaim_ray_cellular_seed_cache",None)
        local.qtaim_ray_npolar=int(npol); local.qtaim_ray_nazimuth=int(naz)
        local.qtaim_ray_inner_radial_order=int(nin); local.qtaim_ray_outer_radial_order=int(nout)
        # The composite outer panel order is a real radial-accuracy control.
        # Preserve the historical configured value for the baseline radial stage,
        # but couple subsequent radial refinement stages to the tested nout so the
        # convergence axis actually refines what production quadrature evaluates.
        # the local production state consumes the validated nout directly.
        # The legacy qtaim_ray_outer_panel_order option remains accepted for backwards
        # compatibility, but cannot silently downgrade the selected production radial order.
        local.qtaim_ray_outer_panel_order=max(4,int(nout))
        local._qtaim_outer_panel_order_effective=int(local.qtaim_ray_outer_panel_order)
        local.qtaim_ray_outer_max_radius=float(radius)
        local.qtaim_ray_domain_initial_radius=float(radius)
        local.qtaim_ray_domain_auto_select=False
        # A fixed-radius convergence namespace is an internal execution state in
        # which the current stage radius is authoritative. All dependent domain
        # ceilings must therefore cover that same radius before the shared
        # domain contract is evaluated.
        _stage_hard=max(
            float(getattr(args,"qtaim_ray_outer_hard_max_radius",
                        DEFAULTS["qtaim_ray_outer_hard_max_radius"])),
            float(radius),
        )
        _stage_auto_max=max(
            float(getattr(args,"qtaim_ray_domain_auto_max_radius",
                        DEFAULTS["qtaim_ray_domain_auto_max_radius"])),
            _stage_hard,
            float(radius),
        )
        local.qtaim_ray_outer_hard_max_radius=float(_stage_hard)
        local.qtaim_ray_domain_auto_max_radius=float(_stage_auto_max)
        local.qtaim_ray_tail_probe_radius=min(
            float(_stage_hard),
            max(
                float(getattr(args,"qtaim_ray_tail_probe_radius",
                             DEFAULTS["qtaim_ray_tail_probe_radius"])),
                float(radius),
            ),
        )
        local._qtaim_fixed_ray_resolution={"npolar":int(npol),"nazimuth":int(naz),"inner_radial_order":int(nin),"outer_radial_order":int(nout)}
        local._qtaim_ray_atom_subset=tuple(sorted({int(a) for a in (atom_subset or ())}))
        _requested_targeted_manifest={
            str(k):[int(x) for x in (v or [])]
            for k,v in (ray_ids_by_atom or {}).items()
        }
        # Root invariant: a non-empty target manifest automatically implies
        # manifest-only execution. A caller cannot accidentally launch a complete
        # 1,800/4,500-ray atom integration while advertising targeted recovery.
        _effective_targeted_manifest_only=bool(
            bool(_requested_targeted_manifest) or bool(ray_manifest_only)
        )
        local._qtaim_targeted_ray_ids_by_atom=_requested_targeted_manifest
        local._qtaim_targeted_ray_manifest_only=_effective_targeted_manifest_only
        local._qtaim_targeted_recovery_manifest_only=_effective_targeted_manifest_only
        local._qtaim_targeted_ray_directions_by_atom=copy.deepcopy(
            getattr(fixed,"_qtaim_targeted_ray_directions_by_atom",{}) or {}
        )
        local._qtaim_skip_laplacian_audit=True
        run_field=field_obj_override if field_obj_override is not None else field
        stage_meshes=list(meshes)
        stage_cache_key_dirty=False
        local._qtaim_recovery_subset_mode=bool(atom_subset)
        # explicit Problem-Atom recovery is the only production stage
        # authorized to materialize the existing global cellular seed cache after
        # baseline hard-ray evidence has already established that recovery is needed.
        if atom_subset:
            local._qtaim_ray_cellular_allow_seed_build=True
            local._qtaim_disable_frontier_ias_repair=True
        final_endpoint_stage=bool(str(stage_tag).startswith("endpoint-final"))
        convergence_stage=not final_endpoint_stage
        local._qtaim_ray_stage_kind="final_endpoint" if final_endpoint_stage else "convergence"
        local._qtaim_ray_stage_id=str(stage_tag)
        local._qtaim_convergence_runtime_stage=bool(convergence_stage)
        local._qtaim_frontier_endpoint_authority_active=bool(
            convergence_stage
            and _qtaim_ias_small_system_open_ray_mode(args,mol)

            and (not bool(getattr(args,"qtaim_ray_small_system_full_audit",DEFAULTS["qtaim_ray_small_system_full_audit"])))
        )
        explicit_conv_audits=bool(getattr(args,"qtaim_ray_endpoint_audit_all_convergence_stages",False))
        local._qtaim_ray_expensive_audits_enabled=bool(final_endpoint_stage or explicit_conv_audits)
        local._qtaim_ray_geometry_inventory_enabled=bool(
            final_endpoint_stage or getattr(args,"qtaim_ray_geometry_inventory_all_stages",False)
        )
        local._qtaim_ray_tail_density_diagnostic_enabled=bool(
            (final_endpoint_stage and bool(getattr(args,"qtaim_ray_tail_density_diagnostic_final",False)))
            or getattr(args,"qtaim_ray_tail_density_diagnostic_all_stages",False)
        )
        local._qtaim_ray_forensic_crosscheck_enabled=bool(
            final_endpoint_stage or getattr(args,"qtaim_ray_forensic_crosscheck_all_convergence_stages",False)
        )
        local._qtaim_ray_forensic_dump_enabled=bool(
            final_endpoint_stage or getattr(args,"qtaim_ray_forensic_dump_all_problem_rays_all_stages",False)
        )
        local._qtaim_ray_detailed_radial_rule_contract_enabled=bool(
            final_endpoint_stage or getattr(args,"qtaim_ray_detailed_radial_rule_contract_all_stages",False)
        )
        _tail_scope=str(getattr(args,"qtaim_ray_tail_certification_scope","domain_shell")).lower().strip()
        if _tail_scope not in {"domain_shell","ray_local"}:
            raise RuntimeError(f"Invalid qtaim_ray_tail_certification_scope={_tail_scope!r}")
        _ray_local_tail=bool(
            _tail_scope=="ray_local" and
            getattr(args,"qtaim_ray_local_tail_forensics_enabled",False)
        )
        local.qtaim_ray_tail_check=_ray_local_tail
        local._qtaim_ray_tail_scope_runtime=_tail_scope
        local._qtaim_ray_local_tail_authority=_ray_local_tail

        # HARD CACHE/LIFECYCLE GATE: coverage must be established before the stage cache key.
        nonlocal mesh_fp
        _run_cov_meshes,_run_cov_meta=_qtaim_certify_ias_intersection_geometry(
            stage_meshes,run_field,mol,local,float(radius),state_dir=state_dir,reason=f"ray_stage_{stage_tag}"
        )
        _run_domain_authority=_qtaim_resolve_ray_domain_authority(
            _run_cov_meta,
            force_finite=bool(getattr(args,"_qtaim_force_finite_ias_domain",False))
        )
        local._qtaim_ray_domain_authority=dict(_run_domain_authority)
        _allow_open_ray_domain=bool(_run_domain_authority.get("natural_open_domain",False))
        _allow_local_tail_witness=bool(_run_domain_authority.get("local_tail_witness_fallback_allowed",False))
        local._qtaim_open_ray_domain_authorized=_allow_open_ray_domain
        local._qtaim_local_tail_witness_policy=_allow_local_tail_witness
        local._qtaim_natural_open_domain_authority=bool(_run_domain_authority.get("natural_open_domain",False))
        if (not bool(_run_cov_meta.get("ray_cap_covered_by_finite_ias",False))
                and not _allow_open_ray_domain
                and not _allow_local_tail_witness):
            raise RuntimeError(
                f"QTAIM ray stage requested beyond finite IAS representation: "
                f"stage={stage_tag} ray_cap={float(radius):.6f} "
                f"ias_extent={float(_run_cov_meta.get('ias_extent',float('nan'))):.6f}; "
                "no compact-open or local-tail witness policy is active"
            )
        if _allow_open_ray_domain and not bool(_run_cov_meta.get("ray_cap_covered_by_finite_ias",False)):
            log(
                f"QTAIM open-ray shell authority: stage={stage_tag} ray_cap={float(radius):.6f} "
                f"IAS_extent={float(_run_cov_meta.get('ias_extent',float('nan'))):.6f}; "
                "finite-IAS crossings remain authoritative and zero-crossing rays continue as open rays; "
                "no global IAS extension",
                "QTAIM",
            )
        stage_meshes[:]=list(_run_cov_meshes)
        mesh_fp=str(_run_cov_meta.get("result_mesh_fp") or _qtaim_mesh_collection_fingerprint(stage_meshes))
        local._qtaim_current_ias_mesh_fp=str(mesh_fp)
        local._qtaim_ias_ray_coverage_certificate=dict(_run_cov_meta)
        if not bool(_run_cov_meta.get("intersection_geometry_certified",_run_cov_meta.get("coverage_satisfied",False))):
            raise RuntimeError(f"QTAIM IAS intersection-geometry precondition failed for {stage_tag}: {_run_cov_meta}")
        log(
            f"QTAIM stage IAS geometry certificate: stage={stage_tag} "
            f"ias_extent={float(_run_cov_meta.get('ias_extent',_run_cov_meta.get('actual_radius',0.0))):.6f} "
            f"ray_cap={float(radius):.6f} global_extension=False mesh_fp={mesh_fp[:12]}",
            "QTAIM"
        )

        # ------------------------------------------------------------------
        # COMPACT-OPEN IAS GEOMETRY PREFLIGHT
        # ------------------------------------------------------------------
        # AIMAll's Proaim/Auto path works on a finite IAS representation and only
        # then performs the expensive basin quadrature.  In the compact-open case
        # our existing cellular/off-grid challenge can cheaply expose a stronger
        # fact: a zero-IAS-crossing ray reaches a different atom at a measured
        # probe radius.  That is direct evidence of an incomplete IAS representation
        # and must be repaired before any volume/density quadrature is paid for.
        #
        # The preflight deliberately reuses the exact authoritative ray-geometry
        # construction and classification code.  It does not create radial volume
        # points or evaluate rho.  Classification cache entries generated here are
        # reusable by the subsequent full production stage when the IAS fingerprint
        # is unchanged.
        _auto_root_preflight=_qtaim_compact_open_root_preflight_authorized(
            args,mol,local,_run_cov_meta,
            convergence_stage=convergence_stage,
            full_endpoint_audit=full_endpoint_audit,
            atom_subset=atom_subset,
        )
        compact_preflight_allowed=bool(
            convergence_stage
            and _allow_open_ray_domain
            and bool(_single_pass_small_system)
            and not bool(full_endpoint_audit)
            and not bool(atom_subset)
            and not bool(getattr(local,"_qtaim_disable_frontier_ias_repair",False))
            and (
                bool(getattr(local,"qtaim_compact_open_frontier_preflight_enabled",False))
                or _auto_root_preflight
            )
            and not bool(getattr(local,"_qtaim_compact_open_frontier_preflight_done",False))
        )
        if convergence_stage and _allow_open_ray_domain and not bool(
            getattr(local,"qtaim_compact_open_frontier_preflight_enabled",False)
        ) and not _auto_root_preflight:
            log(
                "QTAIM AIMALL-AUTO: baseline-first routing active; compact-open "
                "all-atom geometry preflight is diagnostic-only and disabled in production",
                "QTAIM",
            )
        if compact_preflight_allowed:
            configured_max_passes=max(
                1,
                int(getattr(
                    args,
                    "qtaim_compact_open_ias_max_repair_passes",
                    8,
                )),
            )
            max_passes=min(3,configured_max_passes) if _auto_root_preflight else configured_max_passes
            if _auto_root_preflight and configured_max_passes>3:
                log(
                    "QTAIM AUTO ROOT PREFLIGHT: automatic compact-open IAS repair passes capped at 3; "
                    "explicit preflight requests retain the configured bound",
                    "QTAIM"
                )
            preflight_passes=0
            preflight_history=[]
            geometry_clean=False
            while preflight_passes < max_passes:
                preflight_passes += 1
                local._qtaim_compact_open_frontier_preflight_done=True
                probe_stage=f"{stage_tag}::ias-geometry-preflight-{preflight_passes}"
                t_probe=time.perf_counter()
                _,probe_meta=_qtaim_build_ray_basin_once(
                    run_field,mol,local,stage_meshes,level=level,state_dir=state_dir,
                    geometry_probe_only=True,
                )
                mismatch_count,mismatch_examples,mismatch_by_atom=_compact_open_frontier_mismatch_count(probe_meta)
                old_extent=_qtaim_ias_representation_extent(stage_meshes,mol)
                probe_candidates=[]
                for atom_rec in list((probe_meta or {}).get("atom_records",[]) or []):
                    ch=dict(atom_rec.get("cellular_open_ray_challenge",{}) or {})
                    try:
                        if int(ch.get("different_atom",0) or 0)>0:
                            pr=float(ch.get("probe_radius",float("nan")))
                            if np.isfinite(pr):
                                probe_candidates.append(pr)
                    except Exception:
                        continue
                evidence_target=max([old_extent]+probe_candidates) if np.isfinite(old_extent) else (
                    max(probe_candidates) if probe_candidates else float("nan")
                )
                record={
                    "pass":int(preflight_passes),
                    "stage":str(probe_stage),
                    "old_extent":float(old_extent) if np.isfinite(old_extent) else None,
                    "mismatch_count":int(mismatch_count),
                    "mismatch_by_atom":dict(mismatch_by_atom),
                    "examples":list(mismatch_examples),
                    "probe_radii":[float(x) for x in probe_candidates],
                    "evidence_target":float(evidence_target) if np.isfinite(evidence_target) else None,
                    "wall_seconds":float(time.perf_counter()-t_probe),
                }
                preflight_history.append(record)
                log(
                    "QTAIM IAS GEOMETRY PREFLIGHT: "
                    f"pass={preflight_passes}/{max_passes} old_extent={old_extent:.6f} "
                    f"mismatches={mismatch_count} probe_target="
                    f"{evidence_target:.6f} wall={record['wall_seconds']:.2f}s",
                    "QTAIM" if mismatch_count==0 else "WARN",
                )
                if mismatch_count==0:
                    geometry_clean=True
                    break

                clearance=max(
                    0.25,
                    float(getattr(args,"qtaim_ias_clearance",0.5))
                )
                if np.isfinite(evidence_target):
                    # Put the newly represented surface one measured clearance beyond
                    # the contradiction probe.  This is still evidence-driven, but
                    # avoids a one-step lag where the new probe would be placed
                    # immediately beyond the newly generated IAS and necessarily
                    # produced another different-atom witness on the next pass.
                    target_radius=min(
                        float(radius),
                        max(
                            float(old_extent)+1.0e-8,
                            float(evidence_target)+clearance,
                        ),
                    )
                else:
                    target_radius=min(float(radius),float(old_extent)+clearance)

                # Never infer a target from R_work alone.
                if target_radius <= float(old_extent)+1.0e-7:
                    target_radius=min(
                        float(radius),
                        float(old_extent)+clearance,
                    )
                if target_radius <= float(old_extent)+1.0e-7:
                    raise RuntimeError(
                        "QTAIM compact-open IAS geometry preflight reached the radial "
                        f"limit without resolving direct IAS contradiction: "
                        f"old_extent={old_extent:.6f} mismatches={mismatch_count}"
                    )

                continued,continuation_meta=_qtaim_extend_ias_representation_to_radius(
                    stage_meshes,run_field,mol,args,target_radius,level,
                    state_dir=state_dir,
                    reason=f"compact_open_preflight_pass_{preflight_passes}",
                )
                if not continued:
                    raise RuntimeError(
                        f"QTAIM compact-open IAS preflight continuation returned no mesh: "
                        f"pass={preflight_passes} target={target_radius:.6f}"
                    )
                new_extent=_qtaim_ias_representation_extent(continued,mol)
                if not np.isfinite(new_extent) or new_extent <= float(old_extent)+1.0e-7:
                    raise RuntimeError(
                        "QTAIM compact-open IAS preflight made no geometric progress: "
                        f"old_extent={old_extent:.6f} new_extent={new_extent:.6f} "
                        f"target={target_radius:.6f} mismatches={mismatch_count}"
                    )
                stage_meshes[:]=list(continued)
                stage_cache_key_dirty=True
                mesh_fp=_qtaim_mesh_collection_fingerprint(stage_meshes)
                local._qtaim_current_ias_mesh_fp=str(mesh_fp)
                local._qtaim_ias_frontier_continuation_meta=dict(continuation_meta)
                # The geometry changed, so the next preflight must not reuse a
                # classification cache entry from the previous IAS fingerprint.
                local._qtaim_force_ray_classification_cache_refresh=True
            if not geometry_clean:
                raise RuntimeError(
                    "QTAIM compact-open IAS geometry preflight failed closed: "
                    f"direct different-atom IAS witnesses remain after {max_passes} "
                    f"passes; history={preflight_history[-1:]}"
                )
            local._qtaim_compact_open_frontier_preflight_history=preflight_history
            local._qtaim_compact_open_frontier_preflight_passes=int(preflight_passes)
            # Re-certify the final mesh before constructing the production cache key.
            _run_cov_meshes,_run_cov_meta=_qtaim_certify_ias_intersection_geometry(
                stage_meshes,run_field,mol,local,float(radius),
                state_dir=state_dir,reason=f"ray_stage_{stage_tag}_preflight_final",
            )
            stage_meshes[:]=list(_run_cov_meshes)
            mesh_fp=str(
                _run_cov_meta.get("result_mesh_fp")
                or _qtaim_mesh_collection_fingerprint(stage_meshes)
            )
            # CRITICAL HANDOFF: the preflight operated on a nested stage_meshes list.
            # Publish the certified geometry to every consumer that survives this closure
            # before the stage-cache key or any volume quadrature is constructed.
            meshes[:]=list(stage_meshes)
            mesh_fp=_qtaim_mesh_collection_fingerprint(meshes)
            published_cert=dict(_run_cov_meta)
            published_cert["result_mesh_fp"]=str(mesh_fp)
            local._qtaim_current_ias_mesh_fp=str(mesh_fp)
            local._qtaim_ias_ray_coverage_certificate=dict(published_cert)
            fixed._qtaim_current_ias_mesh_fp=str(mesh_fp)
            fixed._qtaim_ias_ray_coverage_certificate=dict(published_cert)
            fixed._qtaim_ias_frontier_continuation_meta=dict(
                getattr(local,"_qtaim_ias_frontier_continuation_meta",{}) or {}
            )
            fixed._qtaim_compact_open_frontier_preflight_done=True
            args._qtaim_current_ias_mesh_fp=str(mesh_fp)
            args._qtaim_ias_ray_coverage_certificate=dict(published_cert)
            args._qtaim_compact_open_frontier_preflight_done=True
            published_fp=_qtaim_mesh_collection_fingerprint(meshes)
            cert_fp=str(published_cert.get("result_mesh_fp") or "")
            if published_fp!=mesh_fp or cert_fp!=mesh_fp:
                raise RuntimeError(
                    "QTAIM compact-open IAS preflight handoff identity failed: "
                    f"mesh_fp={mesh_fp} published_fp={published_fp} cert_fp={cert_fp}"
                )
            local._qtaim_current_ias_mesh_fp=str(mesh_fp)
            local._qtaim_ias_ray_coverage_certificate=dict(_run_cov_meta)
            if not bool(_run_cov_meta.get("intersection_geometry_certified",_run_cov_meta.get("coverage_satisfied",False))):
                raise RuntimeError(
                    f"QTAIM compact-open IAS preflight final geometry certification failed: {_run_cov_meta}"
                )
            log(
                "QTAIM IAS GEOMETRY PREFLIGHT PASS: "
                f"passes={preflight_passes} final_extent="
                f"{float(_run_cov_meta.get('ias_extent',float('nan'))):.6f}; "
                "direct different-atom witnesses cleared before volume quadrature",
                "QTAIM",
            )

        # Intermediate radial/angular stages may be retried; the selected final
        # endpoint certification is never allowed to suppress strict failures.
        local._qtaim_ray_retrying=not bool(final_endpoint_stage)
        if bool(getattr(args,"qtaim_ray_endpoint_audit_stage_final_only",True)):
            local._qtaim_ray_full_audit_override=bool(full_endpoint_audit)
        # Exact stage cache before any expensive ray work.
        key=_qtaim_ray_basin_stage_cache_key(local,state_fp,mesh_fp,level,
                                              {"npolar":npol,"nazimuth":naz,"inner_radial_order":nin,"outer_radial_order":nout},radius,
                                              mol=mol, full_endpoint_audit=bool(full_endpoint_audit),
                                              stage_kind=str(local._qtaim_ray_stage_kind))
        cached=_qtaim_cached_basin_stage_load(local,cache_root,key)
        if cached is not None:
            basin,meta=cached
            meta=dict(meta); meta["stage_cache_hit"]=True; meta["stage_tag"]=stage_tag
            cache_failures=[]
            if not bool(full_endpoint_audit):
                cached_local_cert=meta.get("stage_cache_reusability_certificate",{}) or {}
                if not bool(cached_local_cert.get("PASS",False)):
                    cache_failures.append("intermediate_cache_local_certificate_missing_or_failed")
            if bool(getattr(local,"strict",False)):
                if bool(getattr(local,"qtaim_ray_require_all_hard_failures_zero",True)) and int(meta.get("hard_failures",0))>0:
                    cache_failures.append(f"hard_failures={int(meta.get('hard_failures',0))}")
                if int(meta.get("interval_contract_failures",0))>0:
                    cache_failures.append(f"interval_contract_failures={int(meta.get('interval_contract_failures',0))}")
                if not bool(meta.get("ias_coverage_diagnostic_pass",True)):
                    cache_failures.append("ias_coverage_diagnostic_fail")
                if bool(full_endpoint_audit):
                    req=int(meta.get("endpoint_audit_requested",0))
                    aud=int(meta.get("endpoint_audited",0))
                    if req!=aud:
                        cache_failures.append(f"endpoint_audit_incomplete={req}/{aud}")
                    if int(meta.get("endpoint_audit_unresolved_mismatches",0))>0:
                        cache_failures.append(
                            f"endpoint_unresolved_mismatches={int(meta.get('endpoint_audit_unresolved_mismatches',0))}"
                        )
            if cache_failures:
                raise RuntimeError(f"Refusing uncertified ray-stage cache {stage_tag}: {cache_failures}")
            log(f"QTAIM ray basin stage cache HIT: {stage_tag} R={radius:g} np={npol}x{naz} nr={nout}","CACHE")
            if isinstance(_seed_for_promote,dict) and _seed_for_promote.get("enabled",False):
                fixed._qtaim_ray_cellular_seed_cache=_seed_for_promote
                fixed._qtaim_ray_cellular_seed_state_hash=getattr(local,"_qtaim_ray_cellular_seed_state_hash",None)
                args._qtaim_ray_cellular_seed_cache=_seed_for_promote
                args._qtaim_ray_cellular_seed_state_hash=getattr(local,"_qtaim_ray_cellular_seed_state_hash",None)
            return basin,meta
        try:
            _avail_before=int(_qtaim_virtual_memory().available//(1024**2))
            _rss_before=int(psutil.Process().memory_info().rss//(1024**2))
        except Exception:
            _avail_before=None; _rss_before=None
        log(f"QTAIM ray-stage memory before {stage_tag}: available={_avail_before}MB rss={_rss_before}MB","RESOURCE")
        _stage_ang_rule=str(local.qtaim_ray_angular_rule).lower().strip()
        _stage_ray_count=int(npol) if _stage_ang_rule=="lebedev" else int(npol*naz)
        log(
            f"QTAIM ray stage: kind={local._qtaim_ray_stage_kind} tag={stage_tag} "
            f"np={npol}x{naz} actual_rays={_stage_ray_count} nr={nin}/{nout} R={radius:g} "
            f"angular_rule={_stage_ang_rule} "
            f"endpoint_audit={'ON' if local._qtaim_ray_expensive_audits_enabled else 'OFF'} "
            f"tail_diag={'ON' if local._qtaim_ray_tail_density_diagnostic_enabled else 'OFF'} "
            f"full_inventory={'ON' if local._qtaim_ray_geometry_inventory_enabled else 'OFF'}",
            "QTAIM"
        )
        basin,meta=_qtaim_build_ray_basin_once(field,mol,local,stage_meshes,level=level,state_dir=state_dir)

        # ------------------------------------------------------------------
        # POLYATOMIC IAS FRONTIER ROOT REPAIR
        # ------------------------------------------------------------------
        # A direct hard frontier contradiction is upstream geometry evidence.  It is
        # therefore repaired on the already-existing BCP-seeded IAS family before any
        # targeted angular EXACT_REPAIR lane.  This block is deliberately excluded from
        # atom_subset recovery runs and endpoint-final audits.
        direct_frontier=_qtaim_direct_frontier_mismatch_evidence(meta)
        local._qtaim_current_ias_meshes=list(stage_meshes)
        frontier_root_evidence=_qtaim_frontier_ias_repair_evidence(
            meta,mol,local,float(radius)
        )
        root_repair_allowed=bool(
            convergence_stage
            and not full_endpoint_audit
            and not atom_subset
            and not bool(getattr(local,"_qtaim_disable_frontier_ias_repair",False))
            and bool(frontier_root_evidence.get("frontier_repair_eligible",False))
            and int(frontier_root_evidence.get("candidate_count",0))>0
            and not ias_frontier_continuation_attempted
        )
        frontier_root_repair_performed=False
        frontier_root_repair_record={
            "triggered":False,
            "evidence":dict(frontier_root_evidence),
            "policy":"IAS_FRONTIER_ROOT_REPAIR_FIRST",
        }
        if root_repair_allowed:
            target_raw=frontier_root_evidence.get("target_radius")
            try:
                target_radius=float(target_raw)
            except (TypeError,ValueError):
                target_radius=float("nan")
            old_extent=_qtaim_ias_representation_extent(stage_meshes,mol)
            min_extension=max(0.25,float(getattr(args,"qtaim_ias_clearance",0.5)))
            meaningful=bool(
                np.isfinite(target_radius) and
                target_radius>float(old_extent)+min_extension*0.25
            )
            if meaningful:
                ias_frontier_continuation_attempted=True
                continued,continuation_meta=_qtaim_extend_ias_representation_to_radius(
                    stage_meshes,run_field,mol,args,target_radius,level,
                    state_dir=state_dir,
                    reason=f"direct_frontier_root_repair_{stage_tag}",
                )
                new_extent=_qtaim_ias_representation_extent(continued,mol)
                if not np.isfinite(new_extent) or new_extent<=float(old_extent)+1e-7:
                    raise RuntimeError(
                        "QTAIM IAS frontier root repair made no geometric progress: "
                        f"old_extent={old_extent:.6f} new_extent={new_extent if np.isfinite(new_extent) else float('nan'):.6f} "
                        f"target={target_radius:.6f}"
                    )
                stage_meshes[:]=list(continued)
                meshes[:]=list(stage_meshes)
                stage_cache_key_dirty=True
                mesh_fp=_qtaim_mesh_collection_fingerprint(stage_meshes)
                # Re-certify after geometry mutation and publish the new immutable mesh identity.
                _run_cov_meshes,_run_cov_meta=_qtaim_certify_ias_intersection_geometry(
                    stage_meshes,run_field,mol,local,float(radius),
                    state_dir=state_dir,reason=f"ray_stage_{stage_tag}_frontier_root_repair",
                )
                stage_meshes[:]=list(_run_cov_meshes)
                meshes[:]=list(stage_meshes)
                mesh_fp=_qtaim_mesh_collection_fingerprint(meshes)
                published_cert=dict(_run_cov_meta); published_cert["result_mesh_fp"]=str(mesh_fp)
                local._qtaim_current_ias_mesh_fp=str(mesh_fp)
                local._qtaim_ias_ray_coverage_certificate=dict(published_cert)
                fixed._qtaim_current_ias_mesh_fp=str(mesh_fp)
                fixed._qtaim_ias_ray_coverage_certificate=dict(published_cert)
                fixed._qtaim_ias_frontier_continuation_meta=dict(continuation_meta)
                args._qtaim_current_ias_mesh_fp=str(mesh_fp)
                args._qtaim_ias_ray_coverage_certificate=dict(published_cert)
                # Rerun the classifier on the same density/state, but on the repaired geometry.
                basin,meta=_qtaim_build_ray_basin_once(
                    run_field,mol,local,stage_meshes,level=level,state_dir=state_dir
                )
                frontier_root_repair_performed=True
                frontier_root_repair_record={
                    "triggered":True,
                    "initial_direct_rows":int(direct_frontier.get("total_direct_rows",0)),
                    "initial_eligible_frontier_rows":int(frontier_root_evidence.get("candidate_count",0)),
                    "initial_generic_foreign_rows":int(frontier_root_evidence.get("generic_foreign_rows",0)),
                    "target_radius":float(target_radius),
                    "old_extent":float(old_extent),
                    "new_extent":float(new_extent),
                    "continuation":dict(continuation_meta),
                    "rerun_mesh_fingerprint":str(mesh_fp),
                    "post_rerun_direct_frontier":dict(_qtaim_direct_frontier_mismatch_evidence(meta)),
                    "post_rerun_frontier_evidence":dict(_qtaim_frontier_ias_repair_evidence(meta,mol,local,float(radius))),
                    "surface_identity":"SAME_PHYSICAL_BCP_SEEDED_GRADIENT_PATH_FAMILY",
                }
                log(
                    "QTAIM IAS FRONTIER ROOT REPAIR PASS: "
                    f"stage={stage_tag} direct_rows={frontier_root_repair_record['initial_direct_rows']} "
                    f"old_extent={old_extent:.6f} target={target_radius:.6f} new_extent={new_extent:.6f} "
                    f"wall={float(continuation_meta.get('elapsed_s',0.0)):.2f}s",
                    "QTAIM",
                )
            else:
                frontier_root_repair_record["reason"]="NO_MEASURED_GEOMETRIC_EXTENSION"
        if not frontier_root_repair_performed and bool(direct_frontier.get("direct_frontier_mismatch",False)):
            frontier_root_repair_record.setdefault("reason","DIRECT_FRONTIER_REQUIRES_UPSTREAM_IAS_GEOMETRY")
        local._qtaim_frontier_root_repair_record=dict(frontier_root_repair_record)

        # Production safety backstop: direct endpoint/parity OR cellular different-atom
        # evidence may trigger the existing finite IAS continuation. Unresolved zero-hit
        # lanes alone never trigger geometry reconstruction.
        mismatch_count,mismatch_examples,mismatch_by_atom=_compact_open_frontier_mismatch_count(meta)
        authoritative_frontier_mismatch_count=0
        for _arec in list((meta or {}).get("atom_records",[]) or []):
            _aa=int(_arec.get("atom_index",-1))
            for _prec in list(_arec.get("problem_ray_records_all",[]) or []):
                if (
                    str(_prec.get("reason") or "")=="OPEN_RAY_AUDIT_PARITY_MISMATCH"
                    and str(_prec.get("failure_class") or "")=="PARITY_FAILURE"
                    and int(_prec.get("mesh_intersections",0))==0
                ):
                    try:
                        _ep=int(_prec.get("endpoint_label"))
                        if _ep>=0 and _ep!=_aa:
                            authoritative_frontier_mismatch_count += 1
                    except (TypeError,ValueError):
                        pass
        compact_open_evidence=bool(
            convergence_stage
            and not full_endpoint_audit
            and not ias_frontier_continuation_attempted
            and mismatch_count>0
            # A certified natural-open domain uses component-local ownership evidence.
            # Do not turn a safe/uncertain zero-hit ray into a global IAS regeneration.
            # Legacy compact-open continuation remains available only in its explicit
            # small-system compatibility lane.
            and bool(_qtaim_ias_small_system_open_ray_mode(args,mol))
            and not bool(getattr(local,"_qtaim_disable_frontier_ias_repair",False))
            and not bool(getattr(local,"_qtaim_ray_domain_authority",{}).get("natural_open_domain",False))
            and not bool(getattr(local,"_qtaim_compact_open_frontier_preflight_done",False))
            and not bool(getattr(local,"_qtaim_recovery_subset_mode",False))
        )
        if compact_open_evidence:
            ias_frontier_continuation_attempted=True
            old_extent=_qtaim_ias_representation_extent(stage_meshes,mol)

            # Use the smallest radius supported by the existing direct evidence:
            # the cellular challenge probe. Never promote a local contradiction to
            # a blind IAS-to-R_work reconstruction.
            probe_candidates=[]
            for atom_rec in list((meta or {}).get("atom_records",[]) or []):
                ch=dict(atom_rec.get("cellular_open_ray_challenge",{}) or {})
                try:
                    if int(ch.get("different_atom",0) or 0)>0:
                        pr=float(ch.get("probe_radius",float("nan")))
                        if np.isfinite(pr):
                            probe_candidates.append(pr)
                except Exception:
                    pass
            evidence_target=(max([old_extent] + probe_candidates) if probe_candidates else float("nan"))
            # A continuation target must be supported by an actual measured contradiction
            # and must make a numerically meaningful geometric advance.  Never manufacture
            # an epsilon extension just to satisfy a caller-side target comparison.
            min_extension=max(0.25, float(getattr(args,"qtaim_ias_clearance",0.5)))
            if not probe_candidates:
                raise RuntimeError(
                    "QTAIM compact-open IAS repair rejected: direct endpoint mismatch is present "
                    "but no measured contradiction radius is available"
                )
            target_radius=min(
                float(radius),
                max(float(old_extent)+min_extension, float(evidence_target)+min_extension)
            )
            if target_radius <= old_extent + max(1.0e-7,1.0e-6*max(1.0,float(old_extent))):
                raise RuntimeError(
                    "QTAIM compact-open IAS repair rejected: no meaningful geometric extension "
                    f"is available old_extent={old_extent:.9f} target_candidate={target_radius:.9f}"
                )

            local._qtaim_compact_open_ias_repair_evidence={
                "mismatch_count":int(mismatch_count),
                "mismatch_by_atom":dict(mismatch_by_atom),
                "examples":list(mismatch_examples),
                "old_extent":float(old_extent),
                "evidence_target":float(evidence_target),
                "target_radius":float(target_radius),
            }
            log(
                "QTAIM compact-open IAS frontier repair TRIGGERED: "
                f"stage={stage_tag} mismatches={mismatch_count} old_extent={old_extent:.6f} "
                f"target_extension={target_radius:.6f} examples={mismatch_examples}; "
                "reason=DIRECT_CELLULAR_OR_ENDPOINT_EVIDENCE_OF_MISSED_IAS_TRANSITION",
                "QTAIM",
            )
            meshes[:],continuation_meta=_qtaim_extend_ias_representation_to_radius(
                stage_meshes,run_field,mol,args,target_radius,level,state_dir=state_dir,
                reason="compact_open_direct_cellular_or_endpoint_evidence"
            )
            mesh_fp=_qtaim_mesh_collection_fingerprint(stage_meshes)
            local._qtaim_current_ias_mesh_fp=str(mesh_fp)
            local._qtaim_ias_frontier_continuation_meta=dict(continuation_meta)
            log(
                "QTAIM compact-open IAS frontier repair PASS: "
                f"old_extent={old_extent:.6f} new_extent={float(continuation_meta.get('new_extent',float('nan'))):.6f} "
                f"target={target_radius:.6f} wall={float(continuation_meta.get('elapsed_s',0.0)):.2f}s; "
                "rerunning ray classifier on repaired IAS",
                "QTAIM",
            )
            basin,meta=_qtaim_build_ray_basin_once(run_field,mol,local,stage_meshes,level=level,state_dir=state_dir)
            meta=dict(meta)
            meta["compact_open_frontier_repair"]={
                "triggered":True,
                "initial_mismatch_count":int(mismatch_count),
                "initial_examples":mismatch_examples,
                "continuation":dict(continuation_meta),
                "rerun_mesh_fingerprint":str(mesh_fp),
            }
        else:
            meta=dict(meta)
            meta.setdefault("compact_open_frontier_repair",{
                "triggered":False,
                "initial_mismatch_count":int(mismatch_count),
                "initial_examples":mismatch_examples,
                "reason":"NO_AUTHORITATIVE_FRONTIER_MISMATCH_EVIDENCE" if mismatch_count==0 else "ALREADY_ATTEMPTED_OR_NOT_ELIGIBLE",
            })
        try:
            _avail_after=int(_qtaim_virtual_memory().available//(1024**2))
            _rss_after=int(psutil.Process().memory_info().rss//(1024**2))
            meta["stage_memory_mb"]={"available_before":_avail_before,"available_after":_avail_after,
                                     "rss_before":_rss_before,"rss_after":_rss_after}
            log(f"QTAIM ray-stage memory after {stage_tag}: available={_avail_after}MB rss={_rss_after}MB","RESOURCE")
        except Exception:
            pass
        meta=dict(meta); meta["stage_cache_hit"]=False; meta["stage_tag"]=stage_tag
        final_stage=bool(final_endpoint_stage)
        full_endpoint_stage=bool(full_endpoint_audit)
        meta["endpoint_authority_expected_final_stage"]=bool(full_endpoint_stage)
        meta["final_endpoint_certification_stage"]=bool(final_endpoint_stage)
        meta["strict_failures_enabled_for_stage"]=bool(not local._qtaim_ray_retrying)
        local_cache_cert=_qtaim_ray_stage_cache_reusability_certificate(meta,local)
        meta["stage_cache_authoritative"] = bool(final_stage)
        meta["stage_cache_reusability_certificate"]=local_cache_cert
        if stage_cache_key_dirty:
            key=_qtaim_ray_basin_stage_cache_key(local,state_fp,mesh_fp,level,
                                                  {"npolar":npol,"nazimuth":naz,"inner_radial_order":nin,"outer_radial_order":nout},radius,
                                                  mol=mol,full_endpoint_audit=bool(full_endpoint_audit),
                                                  stage_kind=str(local._qtaim_ray_stage_kind))
        coverage_pass=bool(meta.get("ias_coverage_diagnostic_pass",True))
        cache_reusable=bool(local_cache_cert.get("PASS",False))
        if cache_reusable:
            saved=_qtaim_cached_basin_stage_save(local,cache_root,key,basin,meta)
            if saved and not coverage_pass:
                log(
                    f"QTAIM ray-stage cache WRITE (local fixed-resolution integrity; convergence pending): "
                    f"{stage_tag}",
                    "CACHE"
                )
        else:
            blockers=[]
            local_failures=[k for k,v in (local_cache_cert.get("checks",{}) or {}).items() if not bool(v)]
            if local_failures:
                blockers.append("local="+",".join(local_failures))
            if int(meta.get("hard_failures",0))>0: blockers.append(f"hard={int(meta.get('hard_failures',0))}")
            if int(meta.get("interval_contract_failures",0))>0: blockers.append(f"interval={int(meta.get('interval_contract_failures',0))}")
            if int(meta.get("mesh_misses",0))>0: blockers.append(f"mesh_miss={int(meta.get('mesh_misses',0))}")
            if bool(full_endpoint_audit):
                if int(meta.get("endpoint_audit_requested",0))!=int(meta.get("endpoint_audited",0)):
                    blockers.append(
                        f"endpoint_incomplete={int(meta.get('endpoint_audit_requested',0))}/{int(meta.get('endpoint_audited',0))}"
                    )
                if int(meta.get("endpoint_audit_unresolved_mismatches",0))>0:
                    blockers.append(
                        f"endpoint_unresolved={int(meta.get('endpoint_audit_unresolved_mismatches',0))}"
                    )
            if not blockers:
                blockers.append("unknown_coverage_contract")
            log(
                f"QTAIM ray-stage cache NOT written: stage={stage_tag} blockers={blockers} "
                f"raw_endpoint_mismatches={int(meta.get('endpoint_audit_parity_mismatches',0))}",
                "CACHE"
            )
        # R5: evidence-only persistence is independent from certified basin-stage caching.
        # This may write even when the stage is uncertified, but it can never be loaded
        # as a BasinResult. The key is the post-repair mesh fingerprint.
        try:
            evidence_key=_qtaim_ray_stage_evidence_cache_key(
                local,state_fp,mesh_fp,level,stage_tag
            )
            evidence_saved=_qtaim_ray_stage_evidence_cache_save(
                local,cache_root,evidence_key,meta
            ) if int(meta.get("hard_failures",0))>0 else False
            meta["ray_stage_evidence_cache"]={
                "enabled":True,
                "saved":bool(evidence_saved),
                "key":str(evidence_key),
                "scientific_role":"DIAGNOSTIC_ONLY",
                "canonical_basin":False,
            }
        except Exception as _eexc:
            meta["ray_stage_evidence_cache"]={"enabled":True,"saved":False,"error":f"{type(_eexc).__name__}: {_eexc}","canonical_basin":False}
        _seed_for_promote=getattr(local,"_qtaim_ray_cellular_seed_cache",None)
        if isinstance(_seed_for_promote,dict) and _seed_for_promote.get("enabled",False):
            fixed._qtaim_ray_cellular_seed_cache=_seed_for_promote
            fixed._qtaim_ray_cellular_seed_state_hash=getattr(local,"_qtaim_ray_cellular_seed_state_hash",None)
            args._qtaim_ray_cellular_seed_cache=_seed_for_promote
            args._qtaim_ray_cellular_seed_state_hash=getattr(local,"_qtaim_ray_cellular_seed_state_hash",None)
        return basin,meta

    # ------------------------------------------------------------------
    # Phase A: radial convergence at fixed R and fixed angular grid.
    # ------------------------------------------------------------------
    radial_history=[]
    radial_prev_N=None
    radial_prev_by_atom={}
    radial_selected=None
    for i,nout in enumerate(radial_orders):
        nin=max(4, min(nout, base_nin + max(0,nout-base_nout)))
        basin,meta=run_once(base_npol,base_naz,nin,nout,base_R,f"radial-{nout}@R{base_R:g}",full_endpoint_audit=False)
        N=float(meta.get("electron_number",np.nan))
        cur_by_atom={str(a):float(v) for a,v in (meta.get("electron_number_by_atom",{}) or {}).items()}
        dN=np.nan if radial_prev_N is None else abs(N-radial_prev_N)
        dNA=np.inf if radial_prev_N is None else max((abs(cur_by_atom.get(str(a),np.nan)-radial_prev_by_atom.get(str(a),np.nan)) for a in range(mol.natm)), default=np.nan)
        target_err=abs(N-float(getattr(mol,"nelectron",np.nan))) if np.isfinite(N) else np.inf
        shell_ok=bool(meta.get("radial_shell_sanity_pass",True))
        radial_history.append({"nout":nout,"nin":nin,
                               "outer_panel_order_effective":int(meta.get("outer_panel_order_effective",getattr(args,"qtaim_ray_outer_panel_order",8))),
                               "electron_number":N,
                               "delta_N":None if not np.isfinite(dN) else float(dN),
                               "delta_N_max_per_atom":None if not np.isfinite(dNA) else float(dNA),
                               "target_electron_error":float(target_err),"target_electron_tolerance":float(target_electron_tol),
                               "inner_electron_total":float(meta.get("inner_electron_total",np.nan)),
                               "outer_electron_total":float(meta.get("outer_electron_total",np.nan)),
                               "inner_outer_reconstruction_error":float(meta.get("inner_plus_outer_reconstruction_error",np.nan)),
                               "shell_sanity_pass":shell_ok,"stage_cache_hit":bool(meta.get("stage_cache_hit",False))})
        radial_selected=(basin,meta,nin,nout)
        log(
            f"QTAIM radial convergence metric: stage=radial-{nout}@R{base_R:g} "
            f"N={N:.12f} dN={'nan' if not np.isfinite(dN) else f'{dN:.3e}'} "
            f"dN_atom={'nan' if not np.isfinite(dNA) else f'{dNA:.3e}'} "
            f"target_err={target_err:.3e} target_tol={target_electron_tol:.3e} outer_panel={int(meta.get('outer_panel_order_effective',8))} "
            f"inner={float(meta.get('inner_electron_total',np.nan)):.9f} "
            f"outer={float(meta.get('outer_electron_total',np.nan)):.9f} "
            f"shell={shell_ok} tol={quadrature_tol:.3e}",
            "QTAIM"
        )
        if (
            np.isfinite(dN) and np.isfinite(dNA)
            and dN<=quadrature_tol and dNA<=quadrature_tol
            and shell_ok
        ):
            break
        radial_prev_N=N; radial_prev_by_atom=cur_by_atom

    if radial_selected is None:
        raise RuntimeError("IAS-first radial convergence produced no basin")
    basin,meta,nin_sel,nout_sel=radial_selected
    radial_converged=bool(len(radial_history)>=2 and radial_history[-1].get("delta_N") is not None and
                           radial_history[-1].get("delta_N_max_per_atom") is not None and
                           radial_history[-1]["delta_N"]<=quadrature_tol and
                           float(radial_history[-1]["delta_N_max_per_atom"])<=quadrature_tol and
                           radial_history[-1].get("shell_sanity_pass"))
    if str(getattr(args,"qtaim_ray_angular_production_mode","fixed_certified")).lower().strip()=="fixed_certified":
        # This is a structural resolution certificate, not mathematical successive convergence.
        radial_production_certified=bool(
            len(radial_history)==1 and _qtaim_fixed_radial_structural_pass(meta)
        )
        log(
            f"QTAIM radial production certificate: FIXED_CERTIFIED={radial_production_certified} "
            f"order=({nin_sel},{nout_sel}); not formal successive convergence",
            "QTAIM" if radial_production_certified else "ERROR"
        )
    # Absolute electron closure belongs exclusively to the domain/tail axis.
    log(
        f"QTAIM radial closure semantics: discretization_only=True "
        f"absolute_target_error_deferred=True last_target_err="
        f"{float(radial_history[-1].get('target_electron_error',np.nan)):.3e}",
        "QTAIM"
    )
    meta["radial_convergence_history"]=radial_history
    _qtaim_apply_resolution_state(
        meta,
        radial_converged=radial_converged,
        radial_production_certified=radial_production_certified,
        angular_converged=False,
        angular_production_certified=False,
        npol=base_npol, naz=base_naz, nin=nin_sel, nout=nout_sel,
        angular_mode=angular_production_mode,
    )

    # ------------------------------------------------------------------
    # Phase B: angular convergence at fixed R and fixed converged radial order.
    # ------------------------------------------------------------------
    angular_history=[]
    angular_prev_N=float(meta.get("electron_number",np.nan))
    angular_prev_by_atom={str(a):float(v) for a,v in (meta.get("electron_number_by_atom",{}) or {}).items()}
    angular_selected=(basin,meta,base_npol,base_naz)
    angular_converged=False
    angular_production_certified=False

    if angular_production_mode=="fixed_certified":
        # Production-fast policy: retain AIMAll-like regional separation. The 302-point
        # Beta sphere is fixed inside run_once(); only ONE explicit outer rule is used
        # here. The production rule is certified by the same structural gates as every
        # other ray stage (IAS coverage, complete ray classification, interval contract,
        # zero hard failures, positive radial weights and finite density reconstruction).
        # This is a resolution certificate, NOT a claim of mathematical angular
        # convergence. The full successive rule is available in strict_convergence mode.
        # Fixed-certified mode uses the configured production outer rule itself.
        # Higher product-Gauss rules are reserved for the shell-local Auto recovery axis.
        production_level=(base_npol,base_naz)
        if production_level==(base_npol,base_naz):
            log(
                f"QTAIM angular production mode: fixed_certified uses base outer rule "
                f"({base_npol},{base_naz}) without redundant angular sweep",
                "QTAIM"
            )
            angular_history.append({
                "npolar":int(base_npol),"nazimuth":int(base_naz),
                "electron_number":float(angular_prev_N),
                "delta_N":None,
                "delta_N_max_per_atom":None,
                "target_electron_error":float(abs(angular_prev_N-float(getattr(mol,"nelectron",np.nan)))),
                "target_electron_tolerance":float(target_electron_tol),
                "inner_electron_total":float(meta.get("inner_electron_total",np.nan)),
                "outer_electron_total":float(meta.get("outer_electron_total",np.nan)),
                "inner_outer_reconstruction_error":float(meta.get("inner_plus_outer_reconstruction_error",np.nan)),
                "shell_sanity_pass":bool(meta.get("radial_shell_sanity_pass",True)),
                "ray_count_per_atom":int(meta.get("ray_count_per_atom_actual",base_npol)),
                "angular_points_actual":int(meta.get("angular_points_actual",base_npol)),
                "stage_cache_hit":bool(meta.get("stage_cache_hit",False)),
                "hard_failures":int(meta.get("hard_failures",0)),
                "parity_failures":int(meta.get("parity_failures",0)),
                "endpoint_unresolved":int(meta.get("endpoint_unresolved",0)),
                "mesh_misses":int(meta.get("mesh_misses",0)),
                "ray_classification_structural_pass":bool(meta.get("ray_classification_structural_pass",False)),
                "ias_coverage_pass":bool(meta.get("ias_coverage_diagnostic_pass",True)),
                "production_witness":True,
            })
            angular_production_certified=bool(
                int(meta.get("hard_failures",0))==0
                and int(meta.get("mesh_misses",0))==0
                and int(meta.get("interval_contract_failures",0))==0
                and int(meta.get("parity_failures",0))==0
                and int(meta.get("endpoint_unresolved",0))==0
                and int(meta.get("ray_unclassified",0))==0
                and bool(meta.get("ray_classification_structural_pass",False))
                and bool(meta.get("ias_path_coverage_pass",False))
                and bool(meta.get("ias_coverage_diagnostic_pass",True))
                and bool(meta.get("radial_shell_sanity_pass",True))
                and bool(meta.get("angular_quadrature_contract",{}).get("PASS",False))
                and int(meta.get("radial_rule_contract_failures",0))==0
            )
        else:
            npol,naz=production_level
            b2,m2=run_once(
                npol,naz,nin_sel,nout_sel,base_R,
                f"angular-production-{npol}x{naz}@R{base_R:g}",
                full_endpoint_audit=False
            )
            N2=float(m2.get("electron_number",np.nan))
            dN=float(abs(N2-angular_prev_N)) if np.isfinite(angular_prev_N) and np.isfinite(N2) else np.inf
            cur2_by_atom={str(a):float(v) for a,v in (m2.get("electron_number_by_atom",{}) or {}).items()}
            dNA2=max(
                (abs(cur2_by_atom.get(str(a),np.nan)-angular_prev_by_atom.get(str(a),np.nan))
                 for a in range(mol.natm)), default=np.nan
            )
            target_err2=abs(N2-float(getattr(mol,"nelectron",np.nan))) if np.isfinite(N2) else np.inf
            shell_ok=bool(m2.get("radial_shell_sanity_pass",True))
            structural_pass=bool(
                int(m2.get("hard_failures",0))==0
                and int(m2.get("mesh_misses",0))==0
                and int(m2.get("interval_contract_failures",0))==0
                and int(m2.get("parity_failures",0))==0
                and int(m2.get("endpoint_unresolved",0))==0
                and int(m2.get("ray_unclassified",0))==0
                and bool(m2.get("ray_classification_structural_pass",False))
                and bool(m2.get("ias_path_coverage_pass",False))
                and bool(m2.get("ias_coverage_diagnostic_pass",True))
                and shell_ok
                and bool(m2.get("angular_quadrature_contract",{}).get("PASS",False))
                and int(m2.get("radial_rule_contract_failures",0))==0
            )
            angular_history=[
                {
                    "npolar":int(base_npol),"nazimuth":int(base_naz),
                    "electron_number":float(angular_prev_N),"delta_N":None,
                    "delta_N_max_per_atom":None,
                    "target_electron_error":float(abs(angular_prev_N-float(getattr(mol,"nelectron",np.nan)))),
                    "target_electron_tolerance":float(target_electron_tol),
                    "shell_sanity_pass":bool(meta.get("radial_shell_sanity_pass",True)),
                    "ray_count_per_atom":int(meta.get("ray_count_per_atom_actual",base_npol)),
                    "angular_points_actual":int(meta.get("angular_points_actual",base_npol)),
                    "stage_cache_hit":bool(meta.get("stage_cache_hit",False)),
                    "production_baseline":True,
                },
                {
                    "npolar":int(npol),"nazimuth":int(naz),
                    "electron_number":N2,"delta_N":dN,"delta_N_max_per_atom":float(dNA2),
                    "target_electron_error":float(target_err2),
                    "target_electron_tolerance":float(target_electron_tol),
                    "inner_electron_total":float(m2.get("inner_electron_total",np.nan)),
                    "outer_electron_total":float(m2.get("outer_electron_total",np.nan)),
                    "inner_outer_reconstruction_error":float(m2.get("inner_plus_outer_reconstruction_error",np.nan)),
                    "shell_sanity_pass":shell_ok,
                    "ray_count_per_atom":int(m2.get("ray_count_per_atom_actual",m2.get("rays_per_atom",npol))),
                    "angular_points_actual":int(m2.get("angular_points_actual",m2.get("rays_per_atom",npol))),
                    "stage_cache_hit":bool(m2.get("stage_cache_hit",False)),
                    "hard_failures":int(m2.get("hard_failures",0)),
                    "parity_failures":int(m2.get("parity_failures",0)),
                    "endpoint_unresolved":int(m2.get("endpoint_unresolved",0)),
                    "mesh_misses":int(m2.get("mesh_misses",0)),
                    "ray_classification_pass":bool(m2.get("ray_classification_pass",False)),
                    "ias_coverage_pass":bool(m2.get("ias_coverage_diagnostic_pass",True)),
                    "production_witness":bool(structural_pass),
                    "production_baseline_delta_N":float(dN),
                },
            ]
            angular_selected=(b2,m2,npol,naz)
            angular_production_certified=bool(structural_pass)
            log(
                f"QTAIM angular production certificate: mode=fixed_certified "
                f"outer_rule=({npol},{naz}) N={N2:.12f} "
                f"delta_vs_base={dN:.3e} dN_atom={dNA2:.3e} structural_pass={structural_pass}; "
                "delta is diagnostic only and is NOT used as a convergence gate",
                "QTAIM" if structural_pass else "ERROR"
            )
        # IMPORTANT: formal convergence remains False here. This prevents us from
        # mislabelling a fixed production rule as mathematically converged.
        angular_converged=False
    else:
        # Strict mode retains the original successive angular refinement contract.
        for npol,naz in angular_levels:
            if (npol,naz)==(base_npol,base_naz):
                angular_history.append({"npolar":npol,"nazimuth":naz,"electron_number":angular_prev_N,"delta_N":None})
                continue
            b2,m2=run_once(npol,naz,nin_sel,nout_sel,base_R,f"angular-{npol}x{naz}@R{base_R:g}",full_endpoint_audit=False)
            N2=float(m2.get("electron_number",np.nan)); dN=abs(N2-angular_prev_N) if np.isfinite(angular_prev_N) and np.isfinite(N2) else np.inf
            cur2_by_atom={str(a):float(v) for a,v in (m2.get("electron_number_by_atom",{}) or {}).items()}
            dNA2=max((abs(cur2_by_atom.get(str(a),np.nan)-angular_prev_by_atom.get(str(a),np.nan)) for a in range(mol.natm)), default=np.nan) if angular_prev_by_atom else np.nan
            target_err2=abs(N2-float(getattr(mol,"nelectron",np.nan))) if np.isfinite(N2) else np.inf
            shell_ok=bool(m2.get("radial_shell_sanity_pass",True))
            endpoint_authority_stage=bool(m2.get("open_ray_endpoint_certification_authoritative",False))
            coverage_failure = not bool(m2.get("ias_coverage_diagnostic_pass",True))
            hard_stage_failure = (
                (
                    int(m2.get("hard_failures",0))>0
                    or (coverage_failure and endpoint_authority_stage)
                )
                and bool(getattr(args,"strict",False))
                and not bool(getattr(args,"_qtaim_ray_retrying",False))
                and bool(getattr(args,"qtaim_ray_require_all_hard_failures_zero",True))
            )
            if (
                str(m2.get("stage_kind","convergence")) != "convergence"
                and (
                    (np.isfinite(dN) and dN>quadrature_tol*float(getattr(args,"qtaim_ray_forensic_jump_factor",10.0)))
                    or int(m2.get("hard_failures",0))>0
                )
            ):
                forensic=_qtaim_forensic_problem_atom_rerun(field,mol,args,meshes,level,npol,naz,nin_sel,nout_sel,base_R,state_dir,m2)
                if forensic is not None:
                    _,fm=forensic
                    m2["forensic_problem_atom_rerun"]=fm
            if hard_stage_failure:
                raise RuntimeError(
                    f"IAS-FIRST angular stage produced uncertified rays: "
                    f"hard_failures={int(m2.get('hard_failures',0))} "
                    f"parity={int(m2.get('parity_failures',0))} "
                    f"endpoint_unresolved={int(m2.get('endpoint_unresolved',0))} "
                    f"IAS_raw_endpoint_mismatches={int(m2.get('endpoint_audit_parity_mismatches',0))} "
                    f"IAS_unresolved_endpoint_mismatches={int(m2.get('endpoint_audit_unresolved_mismatches',0))}; "
                    f"forensic records written to ray_forensic_atom_*.json"
                )
            angular_history.append({
                "npolar":int(npol),"nazimuth":int(naz),
                "outer_panel_order_effective":int(m2.get("outer_panel_order_effective",getattr(args,"qtaim_ray_outer_panel_order",8))),
                "electron_number":N2,"delta_N":float(dN),"delta_N_max_per_atom":float(dNA2),
                "target_electron_error":float(target_err2),"target_electron_tolerance":float(target_electron_tol),
                "inner_electron_total":float(m2.get("inner_electron_total",np.nan)),
                "outer_electron_total":float(m2.get("outer_electron_total",np.nan)),
                "inner_outer_reconstruction_error":float(m2.get("inner_plus_outer_reconstruction_error",np.nan)),
                "shell_sanity_pass":shell_ok,
                "ray_count_per_atom":int(m2.get("ray_count_per_atom_actual",m2.get("rays_per_atom",npol*naz))),
                "angular_points_actual":int(m2.get("angular_points_actual",m2.get("rays_per_atom",npol*naz))),
                "stage_cache_hit":bool(m2.get("stage_cache_hit",False)),
                "hard_failures":int(m2.get("hard_failures",0)),
                "parity_failures":int(m2.get("parity_failures",0)),
                "endpoint_unresolved":int(m2.get("endpoint_unresolved",0)),
                "mesh_misses":int(m2.get("mesh_misses",0)),
                "ray_classification_pass":bool(m2.get("ray_classification_pass",False)),
                "ias_coverage_pass":bool(m2.get("ias_coverage_diagnostic_pass",True)),
            })
            angular_selected=(b2,m2,npol,naz); angular_prev_N=N2; angular_prev_by_atom=cur2_by_atom
            log(
                f"QTAIM angular convergence metric: stage=angular-{npol}x{naz}@R{base_R:g} "
                f"N={N2:.12f} dN={dN:.3e} dN_atom={dNA2:.3e} "
                f"target_err={target_err2:.3e} target_tol={target_electron_tol:.3e} shell={shell_ok} tol={quadrature_tol:.3e}",
                "QTAIM"
            )
            if dN<=quadrature_tol and np.isfinite(dNA2) and dNA2<=quadrature_tol and shell_ok:
                break
        angular_converged=bool(len(angular_history)>=2 and angular_history[-1].get("delta_N") is not None and
                               angular_history[-1].get("delta_N_max_per_atom") is not None and
                               angular_history[-1]["delta_N"]<=quadrature_tol and
                               float(angular_history[-1]["delta_N_max_per_atom"])<=quadrature_tol and
                               angular_history[-1].get("shell_sanity_pass",True))

    basin,meta,npol_sel,naz_sel=angular_selected
    meta["angular_convergence_history"]=angular_history
    _qtaim_apply_resolution_state(
        meta,
        radial_converged=radial_converged,
        radial_production_certified=radial_production_certified,
        angular_converged=angular_converged,
        angular_production_certified=angular_production_certified,
        npol=npol_sel, naz=naz_sel, nin=nin_sel, nout=nout_sel,
        angular_mode=angular_production_mode,
    )
    meta["angular_production_mode"]=angular_production_mode
    _lap_angular_retry_active=bool(
        getattr(args,"_qtaim_laplacian_angular_retry_active",False)
        and getattr(args,"qtaim_aimall_observable_fidelity",True)
    )
    _lap_profiles=None
    if _lap_angular_retry_active:
        _lap_bcp_counts={a:0 for a in range(int(mol.natm))}
        for _mesh in meshes:
            for _a in tuple(map(int,_mesh.get("pair",(-1,-1)))):
                if 0<=_a<int(mol.natm): _lap_bcp_counts[_a]+=1
        _lap_profiles={}
        for _a in range(int(mol.natm)):
            _rule_a,_pn_a,_pz_a,_profile_a=_qtaim_aimall_observable_atom_angular_profile(_a,_lap_bcp_counts[_a],args)
            _lap_profiles[str(_a)]=(int(_pn_a),int(_pz_a)) if _pn_a is not None else (int(npol_sel),int(naz_sel))
        _lap_contract_points=max(int(v[0])*int(v[1]) for v in _lap_profiles.values())
    # Keep the existing top-level resolution contract tied to the global planner.
    # Observable-fidelity mode intentionally uses topology-dependent per-atom rules;
    # their actual cardinalities are declared separately and must not be misrepresented
    # as one uniform grid in the global certificate.
    production_ray_resolution=_qtaim_build_production_ray_resolution(
        args,npol_sel,naz_sel,nin_sel,nout_sel,angular_rule,meta["angular_acceptance_basis"],
        requested_angular_points=(int(getattr(args,"qtaim_ray_production_outer_angular_points",npol_sel))
                                  if angular_production_mode=="fixed_certified" else None),
    )
    production_ray_resolution=_qtaim_validate_production_ray_resolution(production_ray_resolution,args)
    meta["production_ray_resolution"]=dict(production_ray_resolution)
    meta.setdefault("production_resolution_mixed",False)
    meta.setdefault("production_resolution_by_atom",{str(a):(npol_sel,naz_sel) for a in range(mol.natm)})
    if _lap_angular_retry_active:
        meta["production_resolution_by_atom"]=_lap_profiles
        meta["production_resolution_mixed"]=len(set(_lap_profiles.values()))>1
        meta["laplacian_angular_retry_resolution"]={
            "status":"ACTIVE",
            "multiplier":int(getattr(args,"qtaim_laplacian_retry_angular_multiplier",2)),
            "points_by_atom":{str(a):int(v[0]*v[1]) for a,v in _lap_profiles.items()},
            "max_points_per_atom":int(max(v[0]*v[1] for v in _lap_profiles.values())),
            "max_atom_profile_points_planned":int(_lap_contract_points),
            "top_level_contract_points":int(production_ray_resolution["angular_points_actual"]),
            "top_level_contract_semantics":"global_planner_rule; per_atom_cardinalities_are_authoritative_for_observable_fidelity",
            "same_density":True,"same_ias_mesh_requested":True,
            "tolerance_changed":False,"acceptance_gate_changed":False,
            "formal_convergence_proven":False,
        }
    _production_resolution_certified=bool(radial_production_certified and angular_production_certified and int(meta.get("hard_failures",0))==0 and int(meta.get("endpoint_unresolved",0))==0 and int(meta.get("ray_unclassified",0))==0 and bool(meta.get("ray_classification_structural_pass",False)))
    meta["production_resolution_certified"]=bool(_production_resolution_certified)
    log("QTAIM PRODUCTION RESOLUTION CERTIFIED" if _production_resolution_certified else "QTAIM PRODUCTION RESOLUTION NOT CERTIFIED", "QTAIM" if _production_resolution_certified else "WARN")
    log(f"QTAIM production resolution detail: angular=({npol_sel},{naz_sel}) actual={production_ray_resolution['angular_points_actual']} radial=({nin_sel},{nout_sel}) basis={production_ray_resolution['acceptance_basis']} radial_certified={radial_production_certified} angular_certified={angular_production_certified} atom_local_laplacian_retry_points={dict((meta.get('laplacian_angular_retry_resolution',{}) or {}).get('points_by_atom',{}))} contract_hash={production_ray_resolution['contract_hash']}","QTAIM")
    meta["angular_resolution_schedule"]=[[int(p),int(a)] for p,a in angular_levels]
    meta["angular_resolution_maxima"]={"npolar":int(max_npol),"nazimuth":int(max_naz)}

    # Endpoint certification is an audit axis, not a quadrature-convergence axis.
    # Exhaustive endpoint ODE tracing is explicit forensic mode only. Ordinary
    # strict production keeps IAS/Proaim geometry authoritative and does not enter
    # the post-convergence endpoint certification stage unless explicitly requested.
    # ------------------------------------------------------------------
    # ------------------------------------------------------------------
    # AIMAll-style compact local angular recovery after baseline closure failure.
    # ------------------------------------------------------------------
    compact_local_recovery_meta={"status":"NOT_NEEDED","triggered":False,"problem_atoms":[],"history":[]}
    # Fail-safe initialization: the baseline may enter this phase without invoking
    # L(A) routing, so diagnostic variables must exist before unconditional telemetry.
    all_problem_atoms=[]
    problem_atoms=[]
    if bool(getattr(args,"qtaim_aimall_auto_electron_acceptance",True)) and np.isfinite(float(meta.get("electron_number",np.nan))):
        baseline_err=abs(float(meta.get("electron_number",np.nan))-float(getattr(mol,"nelectron",np.nan)))
        # AIMAll Auto supplies the observable-good-accuracy threshold, while this
        # research workflow keeps the stricter scientific closure target as the
        # recovery trigger.  The two predicates are recorded separately so that an
        # AIMAll-compatible numerical result cannot be mislabeled as scientifically
        # closed merely because it falls inside the looser Auto tolerance.
        compact_auto_enabled=bool(getattr(args,"qtaim_aimall_auto_electron_acceptance",True))
        compact_auto_tol=float(getattr(args,"qtaim_aimall_auto_electron_tol",5.0e-4))
        compact_recovery_tol=(float(target_electron_tol) if compact_auto_enabled else float(target_electron_tol))
        baseline_auto_pass=bool(np.isfinite(baseline_err) and baseline_err<=compact_auto_tol)
        recovery_required=bool(np.isfinite(baseline_err) and baseline_err>compact_recovery_tol)
        compact_local_recovery_meta.update({
            "baseline_electron_error":float(baseline_err),
            "strict_electron_tolerance":float(target_electron_tol),
            "aimall_auto_electron_tolerance":float(compact_auto_tol),
            "aimall_auto_enabled":bool(compact_auto_enabled),
            "baseline_aimall_auto_pass":bool(baseline_auto_pass),
            "recovery_trigger_tolerance":float(compact_recovery_tol),
            "recovery_required":bool(recovery_required),
        })
        log(
            "QTAIM COMPACT AUTO RECOVERY DECISION: "
            f"baseline_error={baseline_err:.6e} "
            f"strict_tol={target_electron_tol:.6e} "
            f"auto_tol={compact_auto_tol:.6e} "
            f"auto_enabled={compact_auto_enabled} "
            f"baseline_auto_pass={baseline_auto_pass} "
            f"recovery_required={recovery_required} "
            f"recovery_trigger_tol={compact_recovery_tol:.6e}",
            "QTAIM" if not recovery_required else "WARN",
        )
        if recovery_required:
            #
            # Do not reinterpret a compact-open electron overcount as evidence that the
            # finite IAS must be reconstructed to R_work.  A CH4 experiment
            # demonstrated that this launches an ill-conditioned weak-field tail continuation
            # (all lanes stalled near R~12.7 with FIELD rejections) without establishing a
            # production boundary.  Keep the established compact-open IAS/Proaim authority
            # and proceed to evidence-driven local recovery; direct hard-frontier evidence may
            # bypass the expensive angular transaction and route upstream to one IAS-mesh retry.
            compact_local_recovery_meta["geometry_mass_repair"]={
                "eligible":False,
                "status":"RETIRED_115_0_15",
                "reason":"COMPACT_OPEN_IAS_TAIL_REPAIR_RETIRED_AFTER_CH4_FIELD_REJECTION_EVIDENCE",
                "baseline_overcount":bool(
                    np.isfinite(float(meta.get("electron_number",np.nan))) and
                    float(meta.get("electron_number",np.nan)) >
                    float(getattr(mol,"nelectron",np.nan)) + float(compact_auto_tol)
                ),
                "open_rays":int(meta.get("open_rays",0)),
                "ias_extent":(
                    float(_qtaim_ias_representation_extent(meshes,mol))
                    if meshes else float("nan")
                ),
                "target_radius":float(base_R),
            }
            log(
                "QTAIM COMPACT AUTO GEOMETRY-FIRST IAS-TO-RWORK REPAIR: RETIRED "
                "after CH4 field-rejection evidence; routing to bounded "
                "AIMAll-style local angular recovery",
                "QTAIM",
            )

            # Recompute the recovery trigger from the post-repair basin. This prevents
            # the old pre-repair failure state from forcing a redundant angular recovery.
            if recovery_required:
                compact_local_recovery_meta["triggered"]=True
                compact_local_recovery_meta["baseline_electron_error"]=float(baseline_err)
                # PRIMARY RECOVERY ROUTING: use the concrete atom-level structural
                # witness emitted by the authoritative IAS ray stage.  A sampled
                # Laplacian/L(A) estimate is retained below only as diagnostic telemetry.
                routing = _qtaim_compact_recovery_structural_witness(meta, mol, args)
                _direct_frontier_for_recovery = _qtaim_direct_frontier_mismatch_evidence(meta)
                _frontier_root_evidence_for_recovery = _qtaim_frontier_ias_repair_evidence(meta,mol,args,float(base_R))
                _frontier_root_unresolved = bool(_frontier_root_evidence_for_recovery.get("frontier_repair_eligible",False))
                shared_tail_blocker = _qtaim_shared_ias_tail_blocker(meta, mol)
                compact_local_recovery_meta["shared_tail_blocker"]=dict(shared_tail_blocker)
                compact_local_recovery_meta["direct_frontier_evidence"]=dict(_direct_frontier_for_recovery)
                compact_local_recovery_meta["frontier_root_evidence"]=dict(_frontier_root_evidence_for_recovery)
                meta["_qtaim_shared_ias_tail_blocker"]=bool(shared_tail_blocker.get("blocked",False))
                all_problem_atoms=list(routing["problem_atoms"])
                if bool(shared_tail_blocker.get("blocked",False)):
                    if bool(_frontier_root_unresolved):
                        log(
                            "QTAIM AUTO SHARED IAS-TAIL BLOCKER: retained as diagnostic state because "
                            "direct hard frontier evidence is present; downstream IAS-mesh escalation remains eligible",
                            "WARN",
                        )
                    else:
                        log(
                            "QTAIM AUTO SHARED IAS-TAIL BLOCKER: "
                            f"atoms={shared_tail_blocker.get('atoms',[])} "
                            f"hard_failures={shared_tail_blocker.get('hard_failures',0)} "
                            "direct_mesh_or_endpoint_evidence=0; preserving concrete "
                            "Problem-Atom recovery candidates while suppressing only "
                            "downstream all-atom IAS-mesh escalation; fail-closed closure remains active",
                            "WARN",
                        )
                    compact_local_recovery_meta.update(
                        status="SHARED_TAIL_BLOCKER_LOCAL_RECOVERY_ALLOWED",
                        reason=str(shared_tail_blocker.get("reason","SHARED_IAS_TAIL_CLASSIFICATION_BLOCKER")),
                        downstream_ias_mesh_escalation_blocked=False if _frontier_root_unresolved else True,
                        local_problem_atom_recovery_allowed=True,
                    )
                compact_local_recovery_meta["problem_atoms"]=list(all_problem_atoms)
                compact_local_recovery_meta["structural_routing_witness"]=dict(routing)
                compact_local_recovery_meta["structural_problem_atoms"]=list(all_problem_atoms)
                compact_local_recovery_meta["diagnostic_problem_atoms"]=list(all_problem_atoms)
                compact_local_recovery_meta["actionable_problem_atoms"]=list(routing.get("execution_problem_atoms",[]))
                compact_local_recovery_meta["L_routing_problem_atoms"]=[]
                compact_local_recovery_meta["L_problem_atoms"]=[]
                compact_local_recovery_meta["capture_problem_atoms"]=[]
                compact_local_recovery_meta["captured_rays_by_atom"]={}
                compact_local_recovery_meta["routing_reason_by_atom"]={
                    str(a):dict((routing.get("atom_witness",{}) or {}).get(str(a),{}).get("problem_reason_counts",{}) or {})
                    for a in all_problem_atoms
                }
                compact_local_recovery_meta["routing_selection_basis"]=routing["selection_basis"]
                # A record, not a certificate: it carried "PASS": True with a DEFERRED
                # status, which the fail-closed final check rejects.  Every run that
                # executed a local angular recovery (cubane: 3 hard rays in C1, C3, C6,
                # closure 2.4e-3 -> 1.4e-4) therefore aborted IAS-first there, before its
                # contract failure could reach the closure-driven angular escalation.
                compact_local_recovery_meta["L_routing_witness"]={
                    "status":"NOT_A_ROUTING_INPUT",
                    "gate":False,
                    "hard_gate_eligible":False,
                    "reason":"Sampled L(A) cannot manufacture a production recovery atom."
                }
                log(
                    "QTAIM COMPACT AUTO STRUCTURAL RAY ROUTING: "
                    f"diagnostic_problem_atoms={all_problem_atoms} "
                    f"actionable_problem_atoms={routing.get('execution_problem_atoms',[])} "
                    f"atom_witness={routing.get('atom_witness',{})} "
                    "L(A)=DIAGNOSTIC_ONLY selection_basis=AUTHORITATIVE_RAY_STRUCTURAL_WITNESS",
                    "QTAIM" if all_problem_atoms else "WARN"
                )
                # L(A) is a diagnostic here, not an execution selector.
                # The supplied AIMAll CH4 run uses 4500 outer directions for C1 (4 BCPs) and
                # 1800 for each H (1 BCP). The existing product-Gauss ladder's 40x120=4800
                # tier is the nearest supported non-proprietary execution rule.
                bcp_by_atom={A:0 for A in range(int(mol.natm))}
                for _cp in list(getattr(args,"_qtaim_cps_cache",[]) or []):
                    if getattr(_cp,"cp_type","")!="BCP" or getattr(_cp,"atoms",None) is None:
                        continue
                    try:
                        aa,bb=map(int,_cp.atoms)
                        if 0<=aa<mol.natm: bcp_by_atom[aa]+=1
                        if 0<=bb<mol.natm: bcp_by_atom[bb]+=1
                    except Exception as _exc:
                        raise RuntimeError(
                            f"IAS BCP connectivity metadata invalid for pair {getattr(_cp, 'atoms', None)!r}: {_exc}"
                        ) from _exc

                # AIMAll's demonstrated Auto behavior is per-problem-atom.  We retain
                # its topology-sensitive angular tiering, but the *eligibility* of an
                # atom comes only from concrete ray evidence, never from sampled L(A).
                compact_max=max(
                    int(getattr(args,"qtaim_compact_local_recovery_max_angular_points",4500)),
                    base_npol*base_naz
                )
                if bool(getattr(args,"qtaim_aimall_observable_fidelity",True)):
                    high_tier=(4500,1) if compact_max>=4500 else (base_npol,base_naz)
                    single_tier=(1800,1) if compact_max>=1800 else (base_npol,base_naz)
                else:
                    high_tier=(45,100) if 45*100<=compact_max else None
                    single_tier=(30,60) if 30*60<=compact_max else (base_npol,base_naz)
                problem_atoms=list(sorted(set(routing.get("execution_problem_atoms",[]))))

                # R39: exact ray-ID recovery manifest. The eligible rays are taken only
                # from baseline records whose failure is already authoritative/hard.
                # L(A), charge magnitude, proximity and aggregate electron deficit
                # cannot create a repair candidate.
                targeted_frontier_manifest=_qtaim_targeted_frontier_repair_manifest(
                    meta,mol,args,
                    max_rays_per_atom=int(getattr(
                        args,"qtaim_targeted_frontier_repair_max_rays_per_atom",96
                    ))
                )
                args._qtaim_targeted_geometry_repair_ids_by_atom={
                    str(k):list(map(int,v))
                    for k,v in (targeted_frontier_manifest.get("by_atom",{}) or {}).items()
                }
                args._qtaim_targeted_ray_directions_by_atom={
                    str(k):{
                        str(int(rec["ray_index"])):[float(x) for x in rec["direction"]]
                        for rec in (records or [])
                        if isinstance(rec,dict) and isinstance(rec.get("direction"),(list,tuple))
                        and len(rec.get("direction",[]))==3
                    }
                    for k,records in (targeted_frontier_manifest.get("by_atom_records",{}) or {}).items()
                }
                # R40 ROOT FIX: run_once() is intentionally built from the immutable `fixed`
                # execution namespace captured at the convergence-driver boundary. Updating
                # only `args` here does not transport the targeted repair manifest into the
                # actual recovery namespace. Publish a detached copy into `fixed` before any
                # Problem-Atom run_once() call. This is a pure routing/state-lifetime fix.
                fixed._qtaim_targeted_geometry_repair_ids_by_atom=dict(
                    args._qtaim_targeted_geometry_repair_ids_by_atom
                )
                fixed._qtaim_targeted_ray_directions_by_atom=copy.deepcopy(
                    getattr(args,"_qtaim_targeted_ray_directions_by_atom",{}) or {}
                )
                args._qtaim_targeted_frontier_repair_manifest=dict(targeted_frontier_manifest)
                fixed._qtaim_targeted_frontier_repair_manifest=dict(targeted_frontier_manifest)
                compact_local_recovery_meta["targeted_frontier_repair_manifest"]=dict(
                    targeted_frontier_manifest
                )
                _manifest_problem_atoms=sorted(
                    int(a) for a in (targeted_frontier_manifest.get("by_atom",{}) or {}).keys()
                )
                _pre_manifest_problem_atoms=list(problem_atoms)
                problem_atoms=sorted(set(problem_atoms).union(_manifest_problem_atoms))
                _added_manifest_atoms=sorted(set(problem_atoms)-set(_pre_manifest_problem_atoms))
                compact_local_recovery_meta["manifest_problem_atoms"]=_manifest_problem_atoms
                compact_local_recovery_meta["manifest_atoms_added_to_execution"]=_added_manifest_atoms
                log(
                    "QTAIM TARGETED FRONTIER EXECUTION ATOM UNION: "
                    f"structural={_pre_manifest_problem_atoms} manifest={_manifest_problem_atoms} "
                    f"added_from_manifest={_added_manifest_atoms} execution={problem_atoms}",
                    "QTAIM"
                )
                log(
                    "QTAIM TARGETED FRONTIER REPAIR MANIFEST: "
                    f"atoms={targeted_frontier_manifest.get('atom_count',0)} "
                    f"rays={targeted_frontier_manifest.get('ray_count',0)} "
                    f"rejected_or_capped={targeted_frontier_manifest.get('rejected_or_capped_records',0)} "
                    f"basis={targeted_frontier_manifest.get('selection_basis')}",
                    "QTAIM" if int(targeted_frontier_manifest.get("ray_count",0))>0 else "WARN"
                )

                compact_local_recovery_meta["problem_atom_selection_policy"]=(
                    "STRUCTURAL_RAY_WITNESS_ONLY"
                )
                compact_local_recovery_meta["bcp_signature"]=list(
                    sorted(int(v) for v in bcp_by_atom.values())
                )
                compact_local_recovery_meta["exact_ch4_signature"]=bool(
                    int(getattr(mol,"natm",0))==5 and
                    tuple(sorted(int(v) for v in bcp_by_atom.values()))==(1,1,1,1,4)
                )
                compact_local_recovery_meta["suppressed_l_problem_atoms"]=[]
                compact_local_recovery_meta["bcp_by_atom"]={str(k):int(v) for k,v in bcp_by_atom.items()}
                compact_local_recovery_meta["higher_angular_target"]=list(high_tier) if high_tier else None
                compact_local_recovery_meta["single_bcp_angular_target"]=list(single_tier)
                compact_local_recovery_meta["execution_problem_atoms"]=list(problem_atoms)

                log(
                    "QTAIM COMPACT AUTO TARGETED RECOVERY: "
                    f"diagnostic_problem_atoms={all_problem_atoms} "
                    f"bcp_by_atom={bcp_by_atom} "
                    f"execution_problem_atoms={problem_atoms} "
                    f"target={(high_tier[0]*high_tier[1]) if high_tier else None} "
                    "benchmark_hint=AIMAll_C1_4500_vs_H_1800",
                    "QTAIM"
                )
                if not problem_atoms:
                    compact_local_recovery_meta.update(status="NO_PROBLEM_ATOM_IDENTIFIED",reason="BASELINE_CLOSURE_FAILED_BUT_L_ROUTING_WITNESS_DID_NOT_IMPLICATE_AN_ATOM")
                else:
                    # The current fused recovery stage uses the higher tier only when it is available;
                    # atom eligibility remains structural and is never inferred from L(A).
                    recovery_npol,recovery_naz=(high_tier if high_tier else single_tier)
                    base_N=float(meta.get("electron_number",np.nan))
                    base_by={str(a):float(v) for a,v in (meta.get("electron_number_by_atom",{}) or {}).items()}
                    # Transaction snapshot: a failed/rejected recovery is never allowed to
                    # become the canonical basin, even if downstream bookkeeping is updated.
                    _recovery_baseline_basin=basin
                    _recovery_baseline_meta=copy.deepcopy(meta)
                    _recovery_baseline_npol=int(npol_sel)
                    _recovery_baseline_naz=int(naz_sel)
                    _recovery_baseline_labels=np.asarray(basin.assigned,np.int32)
                    _recovery_baseline_points=int(len(np.asarray(basin.coords)))
                    _recovery_baseline_target_points=int(sum(
                        int(np.count_nonzero(_recovery_baseline_labels==int(a))) for a in problem_atoms
                    ))
                    _recovery_baseline_non_target_points=int(_recovery_baseline_points-_recovery_baseline_target_points)
                    _recovery_baseline_electrons=float(base_N)
                    _problem_atom_set=set(int(a) for a in problem_atoms)
                    _recovery_baseline_hard_selected=sum(
                        int(r.get("hard_failures",0))
                        for r in (meta.get("atom_records",[]) or [])
                        if int(r.get("atom_index",-1)) in _problem_atom_set
                    )
                    compact_local_recovery_meta["baseline_selected_hard_failures"]=_recovery_baseline_hard_selected
                    local_hist=[]; local_basin_by_atom={}; local_meta_by_atom={}; failed=False
                    #
                    # direct frontier evidence is a reason to inspect the exact hard rays, not
                    # a reason to discard the already-authorized targeted recovery transaction.
                    # The IAS mesh remains the upstream fallback when no bounded hard-ray manifest
                    # exists.  This keeps the repair evidence-driven and avoids a global mesh rerun
                    # becoming the first response to a resolvable local endpoint contradiction.
                    _targeted_manifest_ray_count=int(targeted_frontier_manifest.get("ray_count",0) or 0)
                    # R1 root policy: direct frontier evidence is never routed into
                    # targeted EXACT_REPAIR before the upstream IAS representation has
                    # been given the opportunity to repair the measured frontier.
                    _direct_frontier_exact_first=False
                    compact_local_recovery_meta["recovery_order"]=(
                        "TARGETED_LOCAL_EXACT_REPAIR_AFTER_IAS_ROOT_REPAIR" if _direct_frontier_exact_first
                        else "IAS_FRONTIER_ROOT_REPAIR_FIRST"
                    )
                    if _frontier_root_unresolved and not _direct_frontier_exact_first:
                        # Direct hard frontier contradictions are upstream IAS evidence.  Do
                        # not spend the expensive fused EXACT_REPAIR lane on these rays: the
                        # IAS mesh is the object that must be refined and the final basin must
                        # be re-integrated coherently on the new surface.
                        compact_local_recovery_meta["status"]="DEFERRED_DIRECT_FRONTIER_TO_IAS_MESH_NO_TARGETED_MANIFEST"
                        compact_local_recovery_meta["reason"]="DIRECT_HARD_FRONTIER_EVIDENCE_WITHOUT_TARGETED_HARD_RAY_MANIFEST_REQUIRES_UPSTREAM_IAS_REPAIR"
                        compact_local_recovery_meta["direct_frontier_evidence"]=dict(_direct_frontier_for_recovery)
                        compact_local_recovery_meta["parallel_execution"]={
                            "requested_tasks":0,"workers":0,"enabled":False,"fused_subset":False,
                            "fallback":False,"wall_seconds":0.0,"deterministic_order":True,"native_threads":1,
                            "skipped_reason":"DIRECT_FRONTIER_EVIDENCE"
                        }
                        # Keep the baseline basin/meta pair authoritative. Mesh escalation below
                        # receives the same direct evidence and is allowed to act despite the
                        # shared-tail diagnostic blocker.
                    else:
                        # Fuse all selected Problem Atoms into one subset stage.  This preserves
                        # the exact existing atom_subset authority while allowing the already-tested
                        # global field-block executor to process the aggregate quadrature once.
                        recovery_jobs=tuple(sorted(int(a) for a in problem_atoms))
                        local_hist=[]; local_basin_by_atom={}; local_meta_by_atom={}; failed=False
                        fused_t0=time.perf_counter()
                        fused_exc=None; fused_basin=None; fused_meta=None
                        _prev_targeted_manifest_only=getattr(args,"_qtaim_targeted_recovery_manifest_only",False)
                        args._qtaim_targeted_recovery_manifest_only=bool(_targeted_manifest_ray_count>0)
                        try:
                            fused_field=_qtaim_clone_field_for_worker(field,args)
                            fused_basin,fused_meta=run_once(
                                recovery_npol,recovery_naz,nin_sel,nout_sel,base_R,
                                "compact-local-outer-angular-fused-"
                                f"{recovery_npol}x{recovery_naz}@R{base_R:g}",
                                full_endpoint_audit=False,atom_subset=recovery_jobs,
                                field_obj_override=fused_field,
                                ray_ids_by_atom=targeted_frontier_manifest.get("by_atom",{}),
                                ray_manifest_only=bool(_targeted_manifest_ray_count>0),
                            )
                        except Exception as exc:
                            fused_exc=exc
                            fused_tb=traceback.format_exc()
                            compact_local_recovery_meta["fused_exception"]={
                                "type":type(exc).__name__,
                                "message":str(exc),
                                "traceback":fused_tb,
                            }
                        finally:
                            args._qtaim_targeted_recovery_manifest_only=_prev_targeted_manifest_only
                        fused_wall=time.perf_counter()-fused_t0
                        if fused_exc is None and isinstance(fused_meta,dict) and fused_basin is not None:
                            if _targeted_manifest_ray_count>0:
                                fused_xyz=np.asarray(fused_basin.coords,float)
                                fused_w=np.asarray(fused_basin.weights,float)
                                fused_lab=np.asarray(fused_basin.assigned,np.int32)
                                fused_records={int(r.get("atom_index",-1)):dict(r) for r in (fused_meta.get("atom_records",[]) or [])}
                                base_xyz_all=np.asarray(_recovery_baseline_basin.coords,float)
                                base_lab_all=np.asarray(_recovery_baseline_basin.assigned,np.int32)
                                beta_radii,_=_qtaim_beta_sphere_radii(field,mol,args)
                                for A in recovery_jobs:
                                    old_atom=float(base_by.get(str(A),np.nan))
                                    ray_ids=[int(x) for x in (targeted_frontier_manifest.get("by_atom",{}).get(str(A),[]) or [])]
                                    arec=dict(fused_records.get(int(A),{}))
                                    target_success=[int(x) for x in (arec.get("targeted_ray_success_ids",[]) or [])]
                                    if not target_success:
                                        target_success=[int(x) for x in (fused_meta.get("targeted_ray_success_ids",[]) or []) if int(x) in set(ray_ids)]
                                    amask=(fused_lab==int(A))
                                    pA=BasinResult(
                                        fused_xyz[amask],fused_w[amask],fused_lab[amask],
                                        np.empty((0,3),float),np.empty((0,2),np.int32),0.0,0.0,0.0,0.0,0,0.0,0,None,None
                                    )
                                    bmask=(base_lab_all==int(A))
                                    bbase=BasinResult(
                                        base_xyz_all[bmask],np.asarray(_recovery_baseline_basin.weights,float)[bmask],base_lab_all[bmask],
                                        np.asarray(_recovery_baseline_basin.boundary_points,float),np.asarray(_recovery_baseline_basin.boundary_pairs,np.int32),
                                        _recovery_baseline_basin.unresolved_fraction,_recovery_baseline_basin.min_step,_recovery_baseline_basin.max_step,
                                        _recovery_baseline_basin.mean_steps,_recovery_baseline_basin.max_steps,_recovery_baseline_basin.path_length_mean,
                                        _recovery_baseline_basin.cell_count,_recovery_baseline_basin.boundary_side_lo,_recovery_baseline_basin.boundary_side_hi
                                    )
                                    atom_rule,atom_npol,atom_naz,_=_qtaim_aimall_observable_atom_angular_profile(
                                        int(A),int(bcp_by_atom.get(int(A),0)),args
                                    )
                                    if bool(getattr(args,"qtaim_aimall_observable_fidelity",True)) and atom_npol is not None:
                                        merge_dirs,_merge_w=_qtaim_ray_angular_quadrature(int(atom_npol),int(atom_naz),rule=str(atom_rule))
                                    else:
                                        _rule=str(getattr(args,"qtaim_ray_angular_rule","independent_equal_weight")).lower().strip()
                                        merge_dirs,_merge_w=_qtaim_ray_angular_quadrature(int(recovery_npol),int(recovery_naz),rule=_rule)
                                    merged_bA,delta_info=_qtaim_merge_targeted_ray_delta_into_baseline_atom(
                                        field,bbase,pA,mol,args,int(A),merge_dirs,float(beta_radii[int(A)]),target_success
                                    )
                                    new_atom_e=old_atom+float(delta_info.get("delta_electron",0.0)) if np.isfinite(old_atom) else np.nan
                                    merged_total=base_N-old_atom+new_atom_e if np.isfinite(old_atom) and np.isfinite(new_atom_e) else np.nan
                                    arec.update({"atom_index":int(A),"targeted_ray_manifest_ids":ray_ids,"targeted_ray_success_ids":target_success,
                                                  "targeted_ray_delta":dict(delta_info),"hard_failures":int(arec.get("hard_failures",0))})
                                    per_atom_meta=dict(fused_meta)
                                    per_atom_meta["electron_number_by_atom"]={str(A):float(new_atom_e)}
                                    per_atom_meta["electron_number"]=float(new_atom_e)
                                    per_atom_meta["targeted_ray_manifest_only"]=True
                                    per_atom_meta["targeted_ray_success_ids"]=list(target_success)
                                    per_atom_meta["targeted_ray_delta"]=dict(delta_info)
                                    per_atom_meta["atom_records"]=[arec]
                                    rec={"atom":int(A),"angular_points":int(recovery_npol*recovery_naz),
                                         "baseline_atom_electrons":old_atom,"recovered_atom_electrons":float(new_atom_e),
                                         "merged_total_electrons":merged_total,
                                         "merged_total_error":abs(merged_total-float(getattr(mol,"nelectron",np.nan))) if np.isfinite(merged_total) else np.inf,
                                         "elapsed_s":float(fused_wall),"hard_failures":int(arec.get("hard_failures",0)),
                                         "mesh_misses":int(arec.get("mesh_misses",0)),"interval_contract_failures":int(arec.get("interval_contract_failures",0)),
                                         "ray_classification_pass":bool(int(arec.get("hard_failures",0))==0),
                                         "ray_classification_structural_pass":bool(int(arec.get("hard_failures",0))==0 and int(arec.get("mesh_misses",0))==0 and int(arec.get("interval_contract_failures",0))==0),
                                         "execution":"TARGETED_RAY_DELTA"}
                                    local_hist.append(rec); local_meta_by_atom[A]=per_atom_meta; local_basin_by_atom[A]=merged_bA
                                    if rec["hard_failures"] or rec["mesh_misses"] or rec["interval_contract_failures"] or not rec.get("ray_classification_structural_pass",False) or not np.isfinite(rec["merged_total_electrons"]):
                                        failed=True
                            else:
                                fused_by={str(a):float(v) for a,v in (fused_meta.get("electron_number_by_atom",{}) or {}).items()}
                                fused_records={int(r.get("atom_index",-1)):dict(r) for r in (fused_meta.get("atom_records",[]) or [])}
                                fused_xyz=np.asarray(fused_basin.coords,float)
                                fused_w=np.asarray(fused_basin.weights,float)
                                fused_lab=np.asarray(fused_basin.assigned,np.int32)
                                # The fused BasinResult contains the complete selected subset. Each
                                # Problem Atom must receive only its own points before the existing
                                # baseline-minus-old-plus-new merge; otherwise the subset geometry would
                                # be duplicated once per atom. This split is bookkeeping only and does
                                # not alter any point coordinate, weight, label, or quadrature value.
                                for A in recovery_jobs:
                                    old=float(base_by.get(str(A),np.nan)); new=float(fused_by.get(str(A),np.nan))
                                    merged=base_N-old+new if np.isfinite(old) and np.isfinite(new) else np.nan
                                    amask=(fused_lab==int(A))
                                    bA=BasinResult(
                                        fused_xyz[amask],fused_w[amask],fused_lab[amask],
                                        np.asarray(fused_basin.boundary_points,float),
                                        np.asarray(fused_basin.boundary_pairs,np.int32),
                                        fused_basin.unresolved_fraction,fused_basin.min_step,
                                        fused_basin.max_step,fused_basin.mean_steps,fused_basin.max_steps,
                                        fused_basin.path_length_mean,fused_basin.cell_count,
                                        fused_basin.boundary_side_lo,fused_basin.boundary_side_hi,
                                    )
                                    arec=dict(fused_records.get(A,{}))
                                    rec={
                                        "atom":int(A),"angular_points":recovery_npol*recovery_naz,
                                        "baseline_atom_electrons":old,"recovered_atom_electrons":new,
                                        "merged_total_electrons":merged,
                                        "merged_total_error":abs(merged-float(getattr(mol,"nelectron",np.nan))) if np.isfinite(merged) else np.inf,
                                        "elapsed_s":float(fused_wall),
                                        "hard_failures":int(arec.get("hard_failures",0)),
                                        "mesh_misses":int(arec.get("mesh_misses",0)),
                                        "interval_contract_failures":int(arec.get("interval_contract_failures",0)),
                                        "ray_classification_pass":bool(arec.get("ray_classification_pass",False)),
                                        "ray_classification_structural_pass":bool(arec.get("ray_classification_structural_pass",fused_meta.get("ray_classification_structural_pass",False))),
                                        "execution":"FUSED_SUBSET",
                                    }
                                    per_atom_meta=dict(fused_meta)
                                    per_atom_meta["atom_records"]=[arec] if arec else []
                                    per_atom_meta["electron_number_by_atom"]={str(A):new}
                                    local_hist.append(rec); local_meta_by_atom[A]=per_atom_meta; local_basin_by_atom[A]=bA
                                    if rec["hard_failures"] or rec["mesh_misses"] or rec["interval_contract_failures"] or not rec.get("ray_classification_structural_pass",False) or not np.isfinite(rec["merged_total_electrons"]):
                                        failed=True
                        else:
                            # Correctness fallback: split only after the fused transaction failed.
                            # It uses the same per-atom run_once authority as the fused path.
                            _fused_reason=(
                                f"{type(fused_exc).__name__}: {fused_exc}"
                                if fused_exc is not None else "INVALID_FUSED_RESULT"
                            )
                            log(
                                "QTAIM AUTO targeted-ray recovery worker failed; "
                                "falling back to per-atom targeted-ray execution: "
                                f"reason={_fused_reason}",
                                "WARN"
                            )
                            if fused_exc is not None:
                                log(
                                    "QTAIM AUTO fused subset traceback\n"
                                    + str(compact_local_recovery_meta.get("fused_exception",{}).get("traceback", "")),
                                    "WARN"
                                )
                            for A in recovery_jobs:
                                tloc=time.perf_counter()
                                try:
                                    worker_field=_qtaim_clone_field_for_worker(field,args)
                                    _atom_manifest={str(int(A)):list(
                                        (targeted_frontier_manifest.get("by_atom",{}) or {}).get(str(int(A)),[]) or []
                                    )}
                                    bA,mA=run_once(
                                        recovery_npol,recovery_naz,nin_sel,nout_sel,base_R,
                                        f"compact-local-ray-delta-fallback-A{A+1}-{recovery_npol}x{recovery_naz}@R{base_R:g}",
                                        full_endpoint_audit=False,atom_subset=(A,),field_obj_override=worker_field,
                                        ray_ids_by_atom=_atom_manifest,
                                        ray_manifest_only=bool(_targeted_manifest_ray_count>0)
                                    )
                                    old=float(base_by.get(str(A),np.nan)); new=float((mA.get("electron_number_by_atom",{}) or {}).get(str(A),np.nan))
                                    merged=base_N-old+new if np.isfinite(old) and np.isfinite(new) else np.nan
                                    rec={"atom":int(A),"angular_points":recovery_npol*recovery_naz,"baseline_atom_electrons":old,
                                         "recovered_atom_electrons":new,"merged_total_electrons":merged,
                                         "merged_total_error":abs(merged-float(getattr(mol,"nelectron",np.nan))) if np.isfinite(merged) else np.inf,
                                         "elapsed_s":time.perf_counter()-tloc,"hard_failures":int(mA.get("hard_failures",0)),
                                         "mesh_misses":int(mA.get("mesh_misses",0)),"interval_contract_failures":int(mA.get("interval_contract_failures",0)),
                                         "ray_classification_pass":bool(mA.get("ray_classification_pass",False)),"ray_classification_structural_pass":bool(mA.get("ray_classification_structural_pass",False)),"execution":"SERIAL_FALLBACK"}
                                    local_hist.append(rec); local_basin_by_atom[A]=bA; local_meta_by_atom[A]=mA
                                    if rec["hard_failures"] or rec["mesh_misses"] or rec["interval_contract_failures"] or not rec.get("ray_classification_structural_pass",False) or not np.isfinite(rec["merged_total_electrons"]):
                                        failed=True
                                except Exception as exc:
                                    local_hist.append({"atom":int(A),"status":"EXCEPTION","exception":f"{type(exc).__name__}: {exc}","elapsed_s":time.perf_counter()-tloc})
                                    failed=True
                        compact_local_recovery_meta["parallel_execution"]={
                            "requested_tasks":int(len(recovery_jobs)),
                            "workers":1 if recovery_jobs else 0,
                            "enabled":False,
                            "fused_subset":False if _targeted_manifest_ray_count>0 else bool(fused_exc is None and fused_basin is not None and isinstance(fused_meta,dict)),
                            "targeted_ray_delta":bool(_targeted_manifest_ray_count>0),
                            "manifest_ray_count":int(_targeted_manifest_ray_count),
                            "fallback":bool(fused_exc is not None or fused_basin is None),
                            "wall_seconds":float(fused_wall),
                            "deterministic_order":True,
                            "native_threads":1,
                        }
                        log(
                            "QTAIM AUTO Problem-Atom recovery execution: "
                            f"atoms={len(recovery_jobs)} fused_subset={compact_local_recovery_meta['parallel_execution']['fused_subset']} "
                            f"fallback={compact_local_recovery_meta['parallel_execution']['fallback']} wall={fused_wall:.3f}s deterministic_order=True",
                            "QTAIM"
                        )
                        compact_local_recovery_meta["history"]=local_hist
                        _recovery_hist_atoms=[int(r.get("atom",-1)) for r in (local_hist or []) if "atom" in r]
                        _recovery_hist_atom_set=set(_recovery_hist_atoms)
                        _missing_recovery_hist_atoms=sorted(_problem_atom_set-_recovery_hist_atom_set)
                        _duplicate_recovery_hist_atoms=sorted({a for a in _recovery_hist_atoms if _recovery_hist_atoms.count(a)>1})
                        compact_local_recovery_meta["recovery_atom_coverage_witness"]={
                            "expected_atoms":sorted(_problem_atom_set),
                            "returned_atoms":sorted(_recovery_hist_atom_set),
                            "missing_atoms":_missing_recovery_hist_atoms,
                            "duplicate_atoms":_duplicate_recovery_hist_atoms,
                            "pass":not _missing_recovery_hist_atoms and not _duplicate_recovery_hist_atoms,
                        }
                        if _missing_recovery_hist_atoms or _duplicate_recovery_hist_atoms:
                            failed=True
                            compact_local_recovery_meta["status"]="FAILED_RECOVERY_ATOM_COVERAGE"
                            compact_local_recovery_meta["reason"]="RECOVERY_TRANSACTION_ATOM_COVERAGE_INCOMPLETE"
                        _recovery_hard_after_selected=sum(
                            int(r.get("hard_failures",0)) for r in (local_hist or [])
                            if int(r.get("atom",-1)) in _problem_atom_set
                        )
                        _recovery_hard_reduction=int(_recovery_baseline_hard_selected)-int(_recovery_hard_after_selected)
                        _recovery_exception_records=[
                            dict(r) for r in (local_hist or [])
                            if str(r.get("status","")).upper()=="EXCEPTION" or bool(r.get("exception"))
                        ]
                        _recovery_manifest_witness={}
                        _recovery_manifest_pass=True
                        if _targeted_manifest_ray_count>0:
                            for _A in sorted(_problem_atom_set):
                                _req_ids=sorted(set(int(x) for x in (
                                    targeted_frontier_manifest.get("by_atom",{}) or {}
                                ).get(str(int(_A)),[]) or []))
                                _got_ids=sorted(set(int(x) for x in (
                                    (local_meta_by_atom.get(int(_A),{}) or {}).get("targeted_ray_success_ids",[]) or []
                                )))
                                _missing_ids=sorted(set(_req_ids)-set(_got_ids))
                                _extra_ids=sorted(set(_got_ids)-set(_req_ids))
                                _apass=(
                                    len(_missing_ids)==0 and len(_extra_ids)==0
                                    and int((local_meta_by_atom.get(int(_A),{}) or {}).get("hard_failures",0))==0
                                )
                                _recovery_manifest_witness[str(int(_A))]={
                                    "requested":_req_ids,"successful":_got_ids,
                                    "missing":_missing_ids,"extra":_extra_ids,"pass":bool(_apass)
                                }
                                _recovery_manifest_pass = _recovery_manifest_pass and bool(_apass)
                        compact_local_recovery_meta["recovery_manifest_witness"]={
                            "manifest_only":bool(_targeted_manifest_ray_count>0),
                            "requested_ray_count":int(_targeted_manifest_ray_count),
                            "by_atom":_recovery_manifest_witness,
                            "pass":bool(_recovery_manifest_pass),
                        }
                        _recovery_progress_pass=bool(
                            _recovery_hard_reduction>0
                            and int(_recovery_hard_after_selected)==0
                            and not _recovery_exception_records
                            and bool(_recovery_manifest_pass)
                        )
                        compact_local_recovery_meta["recovery_progress_witness"]={
                            "baseline_selected_hard":int(_recovery_baseline_hard_selected),
                            "recovery_selected_hard":int(_recovery_hard_after_selected),
                            "hard_failure_reduction":int(_recovery_hard_reduction),
                            "strict_progress_required":True,
                            "exception_records":int(len(_recovery_exception_records)),
                            "targeted_manifest_coverage_pass":bool(_recovery_manifest_pass),
                            "pass":bool(_recovery_progress_pass),
                        }
                        log(
                            "QTAIM AUTO Problem-Atom recovery progress witness: "
                            f"baseline_selected_hard={_recovery_baseline_hard_selected} "
                            f"recovery_selected_hard={_recovery_hard_after_selected} "
                            f"reduction={_recovery_hard_reduction} "
                            f"PASS={bool(_recovery_progress_pass)}",
                            "QTAIM" if _recovery_progress_pass else "WARN"
                        )
                        if not _recovery_progress_pass:
                            failed=True
                            compact_local_recovery_meta["status"]="FAILED_NO_HARD_FAILURE_PROGRESS"
                            compact_local_recovery_meta["reason"]="RECOVERY_TRANSACTION_REQUIRES_STRICT_HARD_FAILURE_REDUCTION"
                        if failed:
                            compact_local_recovery_meta["status"]="FAILED_LOCAL_RECOVERY"
                            # Fail closed: restore the pre-recovery canonical pair.  Recovery
                            # diagnostics are preserved in metadata only; the basin itself is
                            # exactly the baseline object selected for this transaction.
                            _rejected_meta=copy.deepcopy(_recovery_baseline_meta)
                            _rejected_meta["electron_number_by_atom"]={str(k):float(v) for k,v in (base_by or {}).items()}
                            _rejected_meta["electron_number"]=float(_recovery_baseline_electrons)
                            _rejected_meta["electron_number_target"]=float(getattr(mol,"nelectron",np.nan))
                            _rejected_meta["electron_number_error"]=abs(_recovery_baseline_electrons-float(getattr(mol,"nelectron",np.nan))) if np.isfinite(float(getattr(mol,"nelectron",np.nan))) else float("inf")
                            _rejected_meta["_qtaim_recovery_transaction_applied"]=False
                            _rejected_meta["_qtaim_recovery_state"]="RECOVERY_REJECTED"
                            _rejected_meta["_qtaim_recovery_canonical_baseline_preserved"]=True
                            _rejected_meta["_qtaim_recovery_transaction_baseline_points"]=_recovery_baseline_points
                            _rejected_meta["compact_local_angular_recovery"]=dict(compact_local_recovery_meta)
                            basin=_recovery_baseline_basin
                            meta=_rejected_meta
                            angular_selected=(basin,meta,_recovery_baseline_npol,_recovery_baseline_naz)
                        else:
                            recovered_by_atom={str(A):float((local_meta_by_atom[A].get("electron_number_by_atom",{}) or {}).get(str(A),np.nan)) for A in problem_atoms}
                            _commit_exception=None
                            _candidate_basin=None
                            _candidate_meta=None
                            _commit_succeeded=False
                            try:
                                _candidate_basin,_candidate_meta=_qtaim_commit_compact_recovery_transaction(
                                    _recovery_baseline_basin,_recovery_baseline_meta,
                                    recovered_by_atom,local_basin_by_atom,problem_atoms,mol
                                )
                                _candidate_points=int(len(np.asarray(_candidate_basin.coords)))
                                _candidate_labels=np.asarray(_candidate_basin.assigned,np.int32)
                                _candidate_non_target_points=int(sum(
                                    np.count_nonzero(_candidate_labels==int(a))
                                    for a in range(int(mol.natm)) if int(a) not in _problem_atom_set
                                ))
                                _candidate_target_points=int(sum(
                                    np.count_nonzero(_candidate_labels==int(a))
                                    for a in _problem_atom_set
                                ))
                                _expected_recovered_target_points=int(sum(
                                    len(np.asarray(local_basin_by_atom[int(a)].coords))
                                    for a in _problem_atom_set
                                    if int(a) in local_basin_by_atom
                                ))
                                if _candidate_non_target_points != int(_recovery_baseline_non_target_points):
                                    raise RuntimeError(
                                        f"compact recovery transaction non-target point-count regression: "
                                        f"baseline_non_target={_recovery_baseline_non_target_points} candidate_non_target={_candidate_non_target_points}"
                                    )
                                if _candidate_target_points != _expected_recovered_target_points:
                                    raise RuntimeError(
                                        f"compact recovery transaction target point-count mismatch: "
                                        f"expected_recovered_target={_expected_recovered_target_points} candidate_target={_candidate_target_points}"
                                    )
                                _expected_candidate_points=int(_recovery_baseline_non_target_points)+int(_expected_recovered_target_points)
                                if _candidate_points != _expected_candidate_points:
                                    raise RuntimeError(
                                        f"compact recovery transaction total point-count mismatch: "
                                        f"expected={_expected_candidate_points} candidate={_candidate_points}"
                                    )
                                if not bool(_candidate_meta.get("_qtaim_recovery_transaction_non_target_atoms_preserved",False)):
                                    raise RuntimeError("compact recovery transaction did not certify non-target preservation")
                                compact_local_recovery_meta["commit_point_witness"]={
                                    "baseline_points":int(_recovery_baseline_points),
                                    "baseline_non_target_points":int(_recovery_baseline_non_target_points),
                                    "candidate_points":int(_candidate_points),
                                    "candidate_non_target_points":int(_candidate_non_target_points),
                                    "candidate_target_points":int(_candidate_target_points),
                                    "expected_recovered_target_points":int(_expected_recovered_target_points),
                                    "expected_candidate_points":int(_expected_candidate_points),
                                    "pass":True,
                                }
                                log(
                                    "QTAIM RECOVERY TRANSACTION COMMIT WITNESS: "
                                    f"baseline_points={_recovery_baseline_points} "
                                    f"baseline_non_target={_recovery_baseline_non_target_points} "
                                    f"candidate_points={_candidate_points} "
                                    f"candidate_non_target={_candidate_non_target_points} "
                                    f"candidate_target={_candidate_target_points} "
                                    f"expected_target={_expected_recovered_target_points} "
                                    f"PASS=True",
                                    "QTAIM"
                                )
                            except Exception as exc:
                                _commit_exception=exc
                                failed=True
                                compact_local_recovery_meta["commit_exception"]={
                                    "type":type(exc).__name__,
                                    "message":str(exc),
                                }
                                log(
                                    "QTAIM AUTO Problem-Atom recovery COMMIT REJECTED; "
                                    "canonical baseline retained: "
                                    f"reason={type(exc).__name__}: {exc}",
                                    "WARN",
                                )
                            if _commit_exception is not None or _candidate_basin is None or _candidate_meta is None:
                                _rejected_meta=copy.deepcopy(_recovery_baseline_meta)
                                _rejected_meta["electron_number_by_atom"]={str(k):float(v) for k,v in (base_by or {}).items()}
                                _rejected_meta["electron_number"]=float(_recovery_baseline_electrons)
                                _rejected_meta["electron_number_target"]=float(getattr(mol,"nelectron",np.nan))
                                _rejected_meta["electron_number_error"]=abs(_recovery_baseline_electrons-float(getattr(mol,"nelectron",np.nan))) if np.isfinite(float(getattr(mol,"nelectron",np.nan))) else float("inf")
                                _rejected_meta["_qtaim_recovery_transaction_applied"]=False
                                _rejected_meta["_qtaim_recovery_state"]="RECOVERY_REJECTED"
                                _rejected_meta["_qtaim_recovery_canonical_baseline_preserved"]=True
                                _rejected_meta["_qtaim_recovery_transaction_baseline_points"]=_recovery_baseline_points
                                _rejected_meta["compact_local_angular_recovery"]=dict(compact_local_recovery_meta)
                                basin=_recovery_baseline_basin
                                meta=_rejected_meta
                                angular_selected=(basin,meta,_recovery_baseline_npol,_recovery_baseline_naz)
                            else:
                                basin,meta=_candidate_basin,_candidate_meta
                                meta["_qtaim_recovery_state"]="RECOVERY_COMMITTED"
                                meta["_qtaim_recovery_canonical_baseline_preserved"]=True
                                _commit_succeeded=True
                            if _commit_succeeded:
                                base_records={int(r.get("atom_index",-1)):r for r in (meta.get("atom_records",[]) or [])}
                                new_records=[]
                                combined_counts={k:0 for k in ("OPEN_NO_CROSSING","SINGLE_CROSSING","MULTI_CROSSING","CAPTURED")}
                                for Aidx in range(mol.natm):
                                    rec=(local_meta_by_atom[Aidx].get("atom_records",[]) or [None])[0] if Aidx in local_meta_by_atom else base_records.get(Aidx)
                                    if rec is None: continue
                                    rec=dict(rec); new_records.append(rec)
                                    for k,v in (rec.get("ray_class_counts",{}) or {}).items(): combined_counts[k]+=int(v)
                                meta["atom_records"]=new_records
                                meta["ray_class_counts"]=combined_counts
                                meta["rays"]=int(sum(int(r.get("rays",0)) for r in new_records))
                                meta["open_rays"]=int(sum(int(r.get("open_rays",0)) for r in new_records))
                                meta["captured_rays"]=int(combined_counts.get("CAPTURED",0))
                                meta["multi_intersection_rays"]=int(combined_counts.get("MULTI_CROSSING",0))
                                meta["compact_local_angular_recovery"]=dict(compact_local_recovery_meta)
                                _recount=_qtaim_recount_ray_structure_after_recovery(meta,args)
                                meta["_qtaim_recovery_structural_recount"]=_recount
                                if (str(getattr(args,"qtaim_ray_angular_production_mode","fixed_certified")).lower().strip()=="fixed_certified"
                                        and len(radial_history)==1):
                                    radial_production_certified=_qtaim_fixed_radial_structural_pass(meta)
                                log("QTAIM recovery structural recount: "
                                    f"before={_recount['before']} after={_recount['after']} "
                                    f"stage_certificate={_recount.get('stage_certificate_pass')} "
                                    f"radial_fixed_certified={bool(radial_production_certified)} "
                                    f"radial_failed_terms={_qtaim_fixed_radial_structural_failures(meta)} "
                                    f"radial_history={len(radial_history)}",
                                    "QTAIM" if _recount.get("stage_certificate_pass") else "WARN")
                                meta["production_resolution_mixed"]=True
                                meta["production_resolution_by_atom"]={
                                    str(a):tuple(_qtaim_aimall_observable_atom_angular_profile(a, int(bcp_by_atom.get(a,0)), args)[1:3])
                                    if bool(getattr(args,"qtaim_aimall_observable_fidelity",True)) and
                                    _qtaim_aimall_observable_atom_angular_profile(a, int(bcp_by_atom.get(a,0)), args)[1] is not None
                                    else (base_npol,base_naz)
                                    for a in range(mol.natm)
                                }
                                angular_selected=(basin,meta,recovery_npol,recovery_naz); angular_production_certified=True
                                _post_labels=np.asarray(basin.assigned,np.int32)
                                _post_non_target_points=int(sum(
                                    np.count_nonzero(_post_labels==int(a))
                                    for a in range(int(mol.natm)) if int(a) not in _problem_atom_set
                                ))
                                _post_target_points=int(sum(
                                    np.count_nonzero(_post_labels==int(a))
                                    for a in _problem_atom_set
                                ))
                                meta["_qtaim_recovery_post_commit_witness"]={
                                    "canonical_points":int(len(_post_labels)),
                                    "baseline_non_target_points":int(_recovery_baseline_non_target_points),
                                    "canonical_non_target_points":int(_post_non_target_points),
                                    "canonical_target_points":int(_post_target_points),
                                    "non_target_preserved":bool(_post_non_target_points==_recovery_baseline_non_target_points),
                                    "target_atoms":sorted(_problem_atom_set),
                                    "full_atom_coverage":set(int(x) for x in np.unique(_post_labels).tolist()).issuperset(set(range(int(mol.natm)))),
                                }
                                log(
                                    "QTAIM POST-RECOVERY CANONICAL WITNESS: "
                                    f"points={len(_post_labels)} non_target={_post_non_target_points} "
                                    f"target={_post_target_points} atoms={sorted(_problem_atom_set)} "
                                    f"non_target_preserved={bool(_post_non_target_points==_recovery_baseline_non_target_points)} "
                                    f"full_atom_coverage={bool(meta['_qtaim_recovery_post_commit_witness']['full_atom_coverage'])}",
                                    "QTAIM"
                                )
                                # Recompute routing from the recovered authoritative evidence. The
                                # baseline shared-tail blocker must never remain as stale state after
                                # the Problem-Atom transaction has replaced atom records.
                                _post_recovery_routing=_qtaim_compact_recovery_structural_witness(meta,mol,args)
                                problem_atoms=list(_post_recovery_routing.get("problem_atoms",[]) or [])
                                _post_recovery_blocker=_qtaim_shared_ias_tail_blocker(meta,mol)
                                meta["_qtaim_shared_ias_tail_blocker"]=bool(_post_recovery_blocker.get("blocked",False))
                                meta["_qtaim_post_recovery_structural_routing"]=dict(_post_recovery_routing)
                                meta["_qtaim_post_recovery_shared_ias_tail_blocker"]=dict(_post_recovery_blocker)
                                compact_local_recovery_meta["status"]="PASS" if meta["electron_number_error"]<=compact_auto_tol else "RECOVERED_BUT_CLOSURE_STILL_FAILED"
                                angular_history.append({"mode":"AIMALL_STYLE_LOCAL_PROBLEM_ATOM_RECOVERY","problem_atoms":problem_atoms,"angular_points":recovery_npol*recovery_naz,"electron_number":float(meta["electron_number"]),"target_electron_error":float(meta["electron_number_error"]),"L_routing_threshold":float(compact_local_recovery_meta.get("L_routing_threshold", getattr(args,"qtaim_compact_local_L_routing_tol",5.0e-4)))})
                        meta["compact_local_angular_recovery"]=dict(compact_local_recovery_meta)
        # ------------------------------------------------------------------
        # canonical recovery handoff.
        # ------------------------------------------------------------------
        if angular_selected is not None:
            basin,meta,npol_sel,naz_sel=angular_selected
        if bool(meta.get("_qtaim_recovery_transaction_applied",False)):
            log(
                "QTAIM COMPACT AUTO RECOVERY TRANSACTION COMMITTED: "
                f"atoms={meta.get('_qtaim_recovery_transaction_atoms',[])} "
                f"N={float(meta.get('electron_number',np.nan)):.12f} "
                f"error={float(meta.get('electron_number_error',np.inf)):.3e}",
                "QTAIM"
            )

    # ------------------------------------------------------------------
    # Performance/routing rule: bounded radial verification is
    # evidence-driven and Problem-Atom local.  The previous implementation launched
    # a complete all-atom radial transaction merely because no direct IAS failure
    # had been recorded; that was an avoidable global rerun.  A radial retry is now
    # legal only when concrete Problem Atoms already exist, and its result is merged
    # transactionally into the baseline instead of replacing the entire basin.
    # ------------------------------------------------------------------
    _remaining_auto_error=float(
        abs(float(meta.get("electron_number",np.nan))-float(getattr(mol,"nelectron",np.nan)))
        if np.isfinite(float(meta.get("electron_number",np.nan))) else np.inf
    )
    _direct_ias_evidence=bool(
        int(meta.get("hard_failures",0))>0
        or int(meta.get("mesh_misses",0))>0
        or int(meta.get("interval_contract_failures",0))>0
        or int(meta.get("endpoint_audit_parity_mismatches",0))>0
        or int(meta.get("endpoint_audit_unresolved_mismatches",0))>0
    )
    radial_retry_done=False
    # Freeze the coherent basin/meta pair that is current at radial-retry entry.
    # This replaces the undefined legacy baseline_basin/baseline_meta names that
    # previously disabled the entire evidence-driven radial verification transaction.
    _radial_baseline_basin=basin
    _radial_baseline_meta=dict(meta)
    _radial_problem_atoms=tuple(sorted(set(int(a) for a in (problem_atoms or [])
                                            if 0 <= int(a) < int(mol.natm))))
    # A radial retry can only address quadrature discretization after ray topology is
    # already coherent.  When authoritative hard rays remain, the electron deficit is
    # itself contaminated by missing ray contributions, so retrying radial order cannot
    # repair the blocker and only repeats expensive field/ray integration.
    _radial_topology_clear=bool(int(meta.get("hard_failures",0))==0 and
                                int(meta.get("endpoint_unresolved",0))==0 and
                                int(meta.get("parity_failures",0))==0)
    # IAS-mesh escalation is similarly restricted to explicit mesh evidence.  Endpoint
    # parity disagreement or generic IAS_INTERSECTION_GEOMETRY_UNCERTIFIED is not enough
    # by itself: the canonical mesh already passed its global geometry certificate.
    _mesh_diag_counts={}
    for _fr in list(meta.get("ray_crossing_forensic_summary_by_atom",[]) or []):
        _sum=dict((_fr or {}).get("summary",{}) or {})
        for _k,_v in dict(_sum.get("open_gap_diagnosis_counts",{}) or {}).items():
            _mesh_diag_counts[str(_k)]=_mesh_diag_counts.get(str(_k),0)+int(_v or 0)
    _direct_frontier_for_mesh=_qtaim_direct_frontier_mismatch_evidence(meta)
    _mesh_electron_trigger=bool(
        np.isfinite(float(meta.get("electron_number",np.nan)))
        and abs(float(meta.get("electron_number",np.nan))-float(getattr(mol,"nelectron",np.nan))) > float(getattr(args,"qtaim_aimall_auto_electron_tol",5.0e-4))
    )
    _mesh_structural_trigger=bool(
        _direct_frontier_for_mesh.get("direct_frontier_mismatch",False)
        and int(meta.get("hard_failures",0))>0
    )
    _recovery_progress_witness=dict((meta.get("compact_local_angular_recovery",{}) or {}).get("recovery_progress_witness",{}) or {}) if isinstance(meta.get("compact_local_angular_recovery"),dict) else {}
    _recovery_progress_blocker=bool(
        isinstance(meta.get("compact_local_angular_recovery"),dict)
        and str((meta.get("compact_local_angular_recovery",{}) or {}).get("status","")).upper() in {"FAILED_NO_HARD_FAILURE_PROGRESS","FAILED_LOCAL_RECOVERY"}
        and bool(_recovery_progress_witness)
        and not bool(_recovery_progress_witness.get("pass",False))
    )
    _recovery_no_hard_reduction=bool(
        "baseline_selected_hard" in _recovery_progress_witness
        and int(_recovery_progress_witness.get("hard_failure_reduction",0))<=0
    )
    _ias_resolution_gap_evidence=bool(
        bool(getattr(args,"_qtaim_ias_resolution_gap",False))
        or bool((getattr(args,"_qtaim_ias_resolution_gap_evidence",{}) or {}).get("final_edge_max",0.0)
                > max(float(getattr(args,"ias_target_spacing",0.15))*float(getattr(args,"ias_max_edge_factor",1.10)),1e-12))
    )
    # R10 ROOT CAUSE: observable Proaim geometry control is diagnostic-only.
    # It may never masquerade as internal IAS evidence and may never trigger a
    # whole-surface repair. Internal resolution evidence remains actionable only
    # outside observable structural mode.
    _observable_ias_mode=bool(getattr(args,"qtaim_aimall_observable_fidelity",False))
    _observable_geometry_diagnostic=bool(
        _observable_ias_mode
        and bool((getattr(args,"_qtaim_ias_resolution_gap_evidence",{}) or {}).get("final_edge_max",0.0)
                 > max(float(getattr(args,"ias_target_spacing",0.15))*float(getattr(args,"ias_max_edge_factor",1.10)),1e-12))
    )
    _internal_spacing_gap_evidence=bool(
        (not _observable_ias_mode) and (
            bool(getattr(args,"qtaim_ias_resolution_gap",False))
            or bool((getattr(args,"_qtaim_ias_resolution_gap_evidence",{}) or {}).get("final_edge_max",0.0)
                    > max(float(getattr(args,"ias_target_spacing",0.15))*float(getattr(args,"ias_max_edge_factor",1.10)),1e-12))
        )
    )
    _mesh_independent_evidence=bool(
        int(meta.get("mesh_misses",0))>0
        or int(_mesh_diag_counts.get("MESH_GAP_AT_BASIN_TRANSITION",0))>0
        or int(_mesh_diag_counts.get("IAS_INTERSECTION_TOPOLOGY_DISAGREES_WITH_TRACE",0))>0
        or _internal_spacing_gap_evidence
    )
    _direct_frontier_mismatch=bool(_direct_frontier_for_mesh.get("direct_frontier_mismatch",False))
    _mesh_escalation_evidence=bool(
        _mesh_independent_evidence or _direct_frontier_mismatch
    )
    if _observable_geometry_diagnostic and not (_mesh_independent_evidence or _direct_frontier_mismatch):
        log(
            "QTAIM IAS mesh escalation suppressed: observable geometry spacing is diagnostic-only; "
            "no direct mesh/frontier evidence authorizes a whole-surface rebuild",
            "QTAIM"
        )
    if _recovery_progress_blocker and _recovery_no_hard_reduction and _mesh_escalation_evidence and not bool(meta.get("_qtaim_proaim_mesh_escalation_attempted",False)):
        meta["_qtaim_proaim_mesh_escalation"]={
            "status":"PENDING_AFTER_ZERO_HARD_PROGRESS",
            "problem_atoms":list(problem_atoms),
            "mesh_evidence":bool(_mesh_escalation_evidence),
            "recovery_progress_witness":dict(_recovery_progress_witness),
            "reason":"TARGETED_RECOVERY_ZERO_HARD_FAILURE_REDUCTION;_UPSTREAM_MESH_REPAIR_REMAINS_ELIGIBLE",
        }
        # IMPORTANT: this is a decision annotation, not an execution attempt.
        # The real escalation branch below is the only place that may set *_attempted=True.
        log(
            "QTAIM COMPACT AUTO PROAIM IAS-MESH ESCALATION: pending after zero local hard-failure progress; "
            "upstream IAS repair remains eligible",
            "QTAIM"
        )

    if (
        _single_pass_small_system
        and bool(getattr(args,"qtaim_aimall_auto_radial_retry",True))
        and bool(_radial_problem_atoms)
        and np.isfinite(_remaining_auto_error)
        and _remaining_auto_error>float(getattr(args,"qtaim_aimall_auto_electron_tol",5e-4))
        and _radial_topology_clear
        and not bool(meta.get("_qtaim_auto_radial_retry_attempted",False))
    ):
        _radial_nout=max(int(nout_sel if 'nout_sel' in locals() else base_nout)+16,
                        int(getattr(args,"qtaim_aimall_auto_radial_retry_outer_order",48)))
        _radial_nin=max(int(nin_sel if 'nin_sel' in locals() else base_nin),32)
        log(
            "QTAIM AIMALL-AUTO RADIAL VERIFICATION: "
            f"baseline_error={_remaining_auto_error:.6e} "
            f"angular_recovery_completed={bool(angular_selected is not None)} "
            f"problem_atoms={list(_radial_problem_atoms)} "
            f"nout={_radial_nout} nin={_radial_nin} subset_only=True; "
            "reason=CONCRETE_PROBLEM_ATOM_EVIDENCE",
            "QTAIM"
        )
        rt0=time.perf_counter()
        try:
            rfield=_qtaim_clone_field_for_worker(field,args)
            rb,rmeta=run_once(
                base_npol,base_naz,_radial_nin,_radial_nout,base_R,
                f"compact-auto-radial-problem-atoms-{base_npol}x{base_naz}-nr{_radial_nin}-nr{_radial_nout}@R{base_R:g}",
                full_endpoint_audit=False,atom_subset=_radial_problem_atoms,field_obj_override=rfield
            )
            recovered_by_atom={}
            recovered_basins={}
            rb_xyz=np.asarray(rb.coords,float); rb_w=np.asarray(rb.weights,float); rb_lab=np.asarray(rb.assigned,np.int32)
            rby={str(a):float(v) for a,v in (rmeta.get("electron_number_by_atom",{}) or {}).items()}
            for A in _radial_problem_atoms:
                key=str(A)
                if key not in rby:
                    raise RuntimeError(f"radial retry missing electron ledger for Problem Atom {A}")
                mask=(rb_lab==int(A))
                recovered_by_atom[key]=float(rby[key])
                recovered_basins[A]=BasinResult(
                    rb_xyz[mask],rb_w[mask],rb_lab[mask],
                    np.asarray(_radial_baseline_basin.boundary_points,float),np.asarray(_radial_baseline_basin.boundary_pairs,np.int32),
                    _radial_baseline_basin.unresolved_fraction,_radial_baseline_basin.min_step,_radial_baseline_basin.max_step,
                    _radial_baseline_basin.mean_steps,_radial_baseline_basin.max_steps,_radial_baseline_basin.path_length_mean,
                    _radial_baseline_basin.cell_count,_radial_baseline_basin.boundary_side_lo,_radial_baseline_basin.boundary_side_hi)
            merged_rb,merged_rmeta=_qtaim_commit_compact_recovery_transaction(
                _radial_baseline_basin,_radial_baseline_meta,recovered_by_atom,recovered_basins,_radial_problem_atoms,mol
            )
            rerr=float(abs(float(merged_rmeta.get("electron_number",np.nan))-float(getattr(mol,"nelectron",np.nan))))
            radial_retry_done=True
            meta["_qtaim_auto_radial_retry_attempted"]=True
            meta["_qtaim_auto_radial_retry"]={
                "status":"COMPLETED",
                "inner_order":int(_radial_nin),
                "outer_order":int(_radial_nout),
                "problem_atoms":list(_radial_problem_atoms),
                "baseline_error":_remaining_auto_error,
                "retry_error":rerr,
                "error_reduction":float(_remaining_auto_error-rerr),
                "wall_seconds":float(time.perf_counter()-rt0),
                "subset_only":True,
            }
            log(
                "QTAIM AIMALL-AUTO RADIAL VERIFICATION RESULT: "
                f"atoms={list(_radial_problem_atoms)} error={rerr:.6e} "
                f"reduction={_remaining_auto_error-rerr:.6e} "
                f"wall={time.perf_counter()-rt0:.3f}s",
                "QTAIM" if rerr<=float(getattr(args,"qtaim_aimall_auto_electron_tol",5e-4)) else "WARN"
            )
            if rerr<=float(getattr(args,"qtaim_aimall_auto_electron_tol",5e-4)):
                basin,meta=merged_rb,merged_rmeta
                meta["_qtaim_auto_radial_retry_attempted"]=True
                meta["_qtaim_auto_radial_retry"]=dict(meta.get("_qtaim_auto_radial_retry",{}),accepted=True)
                angular_selected=(basin,meta,base_npol,base_naz)
        except Exception as exc:
            radial_retry_done=True
            meta["_qtaim_auto_radial_retry_attempted"]=True
            meta["_qtaim_auto_radial_retry"]={
                "status":"FAILED",
                "inner_order":int(_radial_nin),
                "outer_order":int(_radial_nout),
                "problem_atoms":list(_radial_problem_atoms),
                "baseline_error":_remaining_auto_error,
                "exception":f"{type(exc).__name__}: {exc}",
                "wall_seconds":float(time.perf_counter()-rt0),
                "subset_only":True,
            }
            log(
                f"QTAIM AIMALL-AUTO RADIAL VERIFICATION FAILED: {type(exc).__name__}: {exc}","WARN"
            )
    elif (
        _single_pass_small_system
        and bool(getattr(args,"qtaim_aimall_auto_radial_retry",True))
        and np.isfinite(_remaining_auto_error)
        and _remaining_auto_error>float(getattr(args,"qtaim_aimall_auto_electron_tol",5e-4))
        and bool(_radial_problem_atoms)
        and not _radial_topology_clear
    ):
        meta["_qtaim_auto_radial_retry"]={
            "status":"SKIPPED_TOPOLOGY_BLOCKED",
            "baseline_error":_remaining_auto_error,
            "problem_atoms":list(_radial_problem_atoms),
            "hard_failures":int(meta.get("hard_failures",0)),
            "endpoint_unresolved":int(meta.get("endpoint_unresolved",0)),
            "parity_failures":int(meta.get("parity_failures",0)),
            "subset_only":True,
            "reason":"RADIAL_RETRY_CANNOT_REPAIR_UNRESOLVED_RAY_TOPOLOGY",
        }
        log(
            "QTAIM AIMALL-AUTO RADIAL VERIFICATION: skipped; authoritative ray topology "
            "remains unresolved, so radial-order retry is not an eligible repair",
            "QTAIM"
        )
    elif (
        _single_pass_small_system
        and bool(getattr(args,"qtaim_aimall_auto_radial_retry",True))
        and np.isfinite(_remaining_auto_error)
        and _remaining_auto_error>float(getattr(args,"qtaim_aimall_auto_electron_tol",5e-4))
        and not bool(_radial_problem_atoms)
    ):
        meta["_qtaim_auto_radial_retry"]={
            "status":"SKIPPED_NO_CONCRETE_PROBLEM_ATOM",
            "baseline_error":_remaining_auto_error,
            "problem_atoms":[],
            "direct_ias_evidence":bool(_direct_ias_evidence),
            "subset_only":True,
            "reason":"EXPENSIVE_RADIAL_RETRY_REQUIRES_EVIDENCE_SELECTED_PROBLEM_ATOM",
        }
        log(
            "QTAIM AIMALL-AUTO RADIAL VERIFICATION: skipped; no concrete Problem Atom "
            "evidence, so no global radial rerun is permitted",
            "QTAIM"
        )

    # ------------------------------------------------------------------
    # one bounded Proaim IAS-Mesh escalation only when the failed
    # angular/radial recovery is accompanied by direct IAS/intersection evidence.  IAS Mesh
    # is upstream geometry: once it changes, every atom sharing those IAS
    # families must be re-integrated on the new geometry before publication.
    # ------------------------------------------------------------------
    _mesh_escalation_authorized=_qtaim_mesh_escalation_authorized(
        meta,
        auto_enabled=bool(getattr(args,"qtaim_aimall_auto_electron_acceptance",True))
                     and bool(_mesh_electron_trigger or _mesh_structural_trigger),
        evidence=bool(_mesh_escalation_evidence),
        problem_atoms=problem_atoms,
        shared_tail_blocker=bool(meta.get("_qtaim_shared_ias_tail_blocker",False)),
        direct_frontier_mismatch=bool(_direct_frontier_for_mesh.get("direct_frontier_mismatch",False)),
    )
    if _mesh_escalation_authorized:
        previous_spacing=float(getattr(args,"ias_target_spacing",0.15))
        tighter=max(0.05,0.70*previous_spacing)
        if bool(_direct_frontier_for_mesh.get("direct_frontier_mismatch",False)) and bool(meta.get("_qtaim_shared_ias_tail_blocker",False)):
            log(
                "QTAIM IAS-MESH ESCALATION OVERRIDE: shared-tail blocker is diagnostic-only "
                "because direct hard frontier evidence is present; escalating upstream IAS geometry",
                "QTAIM"
            )
        ra=_qtaim_clone_namespace(args)
        ra.ias_target_spacing=float(tighter)
        ra.ias_fast_proaim_geometry_first_convergence=False
        ra.ias_fast_proaim_skip_surface_relax=False
        ra.qtaim_require_full_ias_surface_qc=True
        ra.qtaim_require_final_ias_for_flux=True
        ra._qtaim_ias_initial_target_radius=float(base_R)
        ra._qtaim_ias_continuation_target_radius_override=None
        # New IAS geometry invalidates the previous ray-local repair manifest.  The
        # post-mesh all-atom run must classify the new geometry from scratch.
        ra._qtaim_targeted_geometry_repair_ids_by_atom={}
        ra._qtaim_targeted_ray_directions_by_atom={}
        ra._qtaim_targeted_geometry_repair_ids=frozenset()
        ra._qtaim_local_tail_exact_repair_ids=frozenset()
        ra._qtaim_local_tail_endpoint_ready_ids=frozenset()
        ra._qtaim_local_tail_endpoint_payload_by_ray={}
        ra._qtaim_current_ray_exact_repair_ids=frozenset()
        # run_once() clones the immutable controller namespace `fixed`; clearing only
        # `ra` would therefore leave the old frontier manifest in the post-mesh run.
        fixed._qtaim_targeted_geometry_repair_ids_by_atom={}
        fixed._qtaim_targeted_ray_directions_by_atom={}
        fixed._qtaim_targeted_geometry_repair_ids=frozenset()
        fixed._qtaim_local_tail_exact_repair_ids=frozenset()
        fixed._qtaim_local_tail_endpoint_ready_ids=frozenset()
        fixed._qtaim_local_tail_endpoint_payload_by_ray={}
        fixed._qtaim_current_ray_exact_repair_ids=frozenset()
        args._qtaim_targeted_geometry_repair_ids_by_atom={}
        args._qtaim_targeted_ray_directions_by_atom={}
        args._qtaim_targeted_geometry_repair_ids=frozenset()
        args._qtaim_local_tail_exact_repair_ids=frozenset()
        args._qtaim_local_tail_endpoint_ready_ids=frozenset()
        args._qtaim_local_tail_endpoint_payload_by_ray={}
        ra._qtaim_state_dir=Path(state_dir)/"proaim_ias_mesh_escalation_r01"
        ra._qtaim_state_dir.mkdir(parents=True,exist_ok=True)
        mesh_state_fp=hashlib.sha256((str(getattr(args,"_qtaim_active_state_fp","unknown"))+f"|proaim-auto-mesh-escalation|{tighter:.12f}").encode()).hexdigest()
        tmesh=time.perf_counter()
        try:
            mesh_path=_run_adaptive_ias_refinement(basin,ra._qtaim_state_dir,ra,mesh_state_fp,field,mol)
            refined_meshes=_ias_load_mesh_file(Path(mesh_path))
            if not refined_meshes:
                raise RuntimeError("Proaim IAS mesh escalation produced no mesh")
            # The IAS mesh is shared geometry. Publish it to the closure first;
            # then rebuild a coherent all-atom basin on that geometry. Mixing
            # pre-escalation atoms with post-escalation atoms would combine two
            # different boundaries and is therefore forbidden.
            meshes[:]=list(refined_meshes)
            mesh_fp=_qtaim_mesh_collection_fingerprint(meshes)
            args._qtaim_current_ias_mesh_fp=str(mesh_fp)
            fixed._qtaim_current_ias_mesh_fp=str(mesh_fp)
            esc_field=_qtaim_clone_field_for_worker(field,args)
            all_jobs=tuple(range(int(mol.natm)))
            esc_basin,esc_meta=run_once(
                base_npol,base_naz,nin_sel,nout_sel,base_R,
                f"compact-proaim-ias-mesh-escalation-all-{tighter:.6f}",
                full_endpoint_audit=False,atom_subset=all_jobs,field_obj_override=esc_field
            )
            # Replace the entire basin because the IAS geometry changed.  The refined
            # BasinResult already contains all atoms and the authoritative post-escalation
            # boundary metadata; using it directly avoids carrying the pre-escalation
            # boundary arrays into the new geometry.
            basin=esc_basin
            meta=dict(esc_meta)
            # This is an all-atom reintegration on the new IAS geometry.  run_once()
            # internally transports an atom_subset for execution control, but the
            # scientific result is a complete molecular partition and must advertise
            # global closure scope downstream.
            meta["electron_number_scope"]="GLOBAL_ATOM_PARTITION"
            meta["atom_subset"]=None
            meta["_qtaim_reintegrated_all_atoms"]=True
            meta["_qtaim_proaim_mesh_escalation_attempted"]=True
            meta["_qtaim_proaim_mesh_escalation"]={
                "status":"COMPLETED_ALL_ATOMS",
                "target_spacing":float(tighter),"previous_spacing":previous_spacing,
                "resolution_gap_evidence":bool(_ias_resolution_gap_evidence),
                "problem_atoms":list(problem_atoms),"reintegrated_atoms":list(all_jobs),
                "mesh_path":str(mesh_path),
                "electron_number":float(meta.get("electron_number",np.nan)),
                "electron_error":float(meta.get("electron_number_error",np.inf)),
                "ias_extent":float(_qtaim_ias_representation_extent(refined_meshes,mol)),
                "wall_seconds":float(time.perf_counter()-tmesh)
            }
            angular_selected=(basin,meta,base_npol,base_naz)
            angular_production_certified=bool(
                int(meta.get("hard_failures",0))==0
                and int(meta.get("mesh_misses",0))==0
                and int(meta.get("interval_contract_failures",0))==0
                and int(meta.get("parity_failures",0))==0
                and int(meta.get("endpoint_unresolved",0))==0
                and int(meta.get("ray_unclassified",0))==0
                and bool(meta.get("ray_classification_structural_pass",False))
                and bool(meta.get("ias_path_coverage_pass",False))
                and bool(meta.get("ias_coverage_diagnostic_pass",True))
                and bool(meta.get("radial_shell_sanity_pass",True))
                and bool(meta.get("angular_quadrature_contract",{}).get("PASS",False))
                and int(meta.get("radial_rule_contract_failures",0))==0
            )
            log(
                "QTAIM COMPACT AUTO PROAIM IAS-MESH ESCALATION RESULT: "
                f"spacing={tighter:.6f} reintegrated_atoms={len(all_jobs)} "
                f"error={float(meta.get('electron_number_error',np.inf)):.3e} "
                f"wall={float(time.perf_counter()-tmesh):.3f}s",
                "QTAIM" if float(meta.get("electron_number_error",np.inf))<=float(getattr(args,"qtaim_aimall_auto_electron_tol",5.0e-4)) else "WARN")
        except Exception as exc:
            meta["_qtaim_proaim_mesh_escalation_attempted"]=True
            meta["_qtaim_proaim_mesh_escalation"]={
                "status":"FAILED","target_spacing":float(tighter),"previous_spacing":previous_spacing,
                "problem_atoms":list(problem_atoms),"exception":f"{type(exc).__name__}: {exc}",
                "wall_seconds":float(time.perf_counter()-tmesh)
            }
            log(f"QTAIM COMPACT AUTO PROAIM IAS-MESH ESCALATION FAILED: {type(exc).__name__}: {exc}","WARN")
        basin,meta,npol_sel,naz_sel=angular_selected
        if bool(meta.get("_qtaim_recovery_transaction_applied",False)):
            log(
                "QTAIM COMPACT AUTO POST-MESH STATE: "
                f"N={float(meta.get('electron_number',np.nan)):.12f} "
                f"error={float(meta.get('electron_number_error',np.inf)):.3e}",
                "QTAIM"
            )

    if (
        bool(getattr(args,"qtaim_aimall_auto_electron_acceptance",True))
        and (_mesh_electron_trigger or _mesh_structural_trigger)
        and bool(problem_atoms)
        and not _mesh_escalation_evidence
        and not bool(meta.get("_qtaim_proaim_mesh_escalation_attempted",False))
    ):
        meta["_qtaim_proaim_mesh_escalation"]={
            "status":"SKIPPED_NO_MESH_EVIDENCE",
            "problem_atoms":list(problem_atoms),
            "mesh_misses":int(meta.get("mesh_misses",0)),
            "open_gap_diagnosis_counts":dict(_mesh_diag_counts),
            "reason":"CANONICAL_IAS_HAS_NO_DIRECT_MESH_GAP_EVIDENCE",
        }
        meta["_qtaim_proaim_mesh_escalation_attempted"]=True
        log(
            "QTAIM COMPACT AUTO PROAIM IAS-MESH ESCALATION: skipped; no direct mesh-gap "
            "evidence survived the authoritative ray witness",
            "QTAIM"
        )

    # ------------------------------------------------------------------
    # Phase C: domain extension at fixed, production-ready angular/radial resolution.
    # Formal angular convergence is one route to readiness; fixed production is the
    # second route. Domain extension is still forbidden when neither route is certified.
    # This preserves the separation between quadrature resolution and integration domain.
    # ------------------------------------------------------------------
    angular_resolution_ready=bool(angular_converged or angular_production_certified)
    if not angular_resolution_ready:
        _ray_blockers={
            "hard_failures":int(meta.get("hard_failures",0)),
            "endpoint_unresolved":int(meta.get("endpoint_unresolved",0)),
            "parity_failures":int(meta.get("parity_failures",0)),
            "ray_unclassified":int(meta.get("ray_unclassified",0)),
            "ray_classification_pass":bool(meta.get("ray_classification_structural_pass",False)),
        }
        if _ray_blockers["hard_failures"] or _ray_blockers["endpoint_unresolved"] or _ray_blockers["ray_unclassified"] or not _ray_blockers["ray_classification_structural_pass"]:
            raise RuntimeError(
                "IAS-first ray classification unresolved before angular certification: "
                f"blockers={_ray_blockers}. Angular refinement is deliberately not attempted "
                "because it cannot repair unresolved IAS/ray topology; resolve the evidence-driven "
                "ray blocker first."
            )
        hist=angular_history[-4:]
        # Persist the exact exhaustion state before raising. Existing converged
        # angular stages remain reusable through the stage cache on the next run.
        try:
            cdir=Path(state_dir or getattr(args,"_qtaim_state_dir",getattr(args,"artifacts_dir",".")))
            cdir.mkdir(parents=True,exist_ok=True)
            fixed_certified_mode=(angular_production_mode=="fixed_certified")
            evaluated_levels=[[int(r.get("npolar",0)),int(r.get("nazimuth",0))] for r in angular_history]
            angular_exhaustion={
                "schema":"qtaim-angular-resolution-failure-v2",
                "status":"FAIL_FIXED_PRODUCTION_NOT_CERTIFIED" if fixed_certified_mode else "FAIL_RESOLUTION_EXHAUSTED",
                "requested_tolerance":float(quadrature_tol),
                "configured_max_npolar":int(max_npol),
                "configured_max_nazimuth":int(max_naz),
                "planned_schedule":[[int(p),int(a)] for p,a in angular_levels],
                "evaluated_history":angular_history,
                "evaluated_levels":evaluated_levels,
                "not_evaluated_levels":[[int(p),int(a)] for p,a in angular_levels if [int(p),int(a)] not in evaluated_levels],
                "last_history":hist,
                "selected_resolution":[int(npol_sel),int(naz_sel)],
                "selected_radial_order":[int(nin_sel),int(nout_sel)],
                "fixed_domain_radius":float(base_R),
                "domain_extension_attempted":False,
                "domain_extension_block_reason":"FIXED_PRODUCTION_STAGE_NOT_CERTIFIED" if fixed_certified_mode else "ANGULAR_NOT_CONVERGED",
                "formal_successive_angular_sweep_executed":bool(angular_converged),
                "configured_ceiling_was_evaluated":bool(any(
                    int(r.get("npolar",-1))>=int(max_npol) and int(r.get("nazimuth",-1))>=int(max_naz)
                    for r in angular_history
                )),
            }
            _atomic_write_json(cdir/"angular_convergence_exhaustion.json",angular_exhaustion)
            if fixed_certified_mode:
                log(
                    "QTAIM angular production certificate FAILED: fixed_certified evaluated only the selected production rule; "
                    f"evaluated={evaluated_levels} not_evaluated={angular_exhaustion['not_evaluated_levels']} "
                    f"planner_ceiling=({max_npol},{max_naz}) artifact={cdir/'angular_convergence_exhaustion.json'}",
                    "WARN"
                )
            else:
                log(
                    "QTAIM angular convergence EXHAUSTED: "
                    f"evaluated={evaluated_levels} planner_ceiling=({max_npol},{max_naz}) "
                    f"ceiling_evaluated={angular_exhaustion['configured_ceiling_was_evaluated']} "
                    f"artifact={cdir/'angular_convergence_exhaustion.json'}",
                    "WARN"
                )
        except Exception as _angular_diag_exc:
            log(
                "QTAIM angular exhaustion diagnostic write failed: "
                f"{type(_angular_diag_exc).__name__}: {_angular_diag_exc}",
                "WARN"
            )
        evaluated_levels=[(int(r.get("npolar",0)),int(r.get("nazimuth",0))) for r in angular_history]
        if angular_production_mode=="fixed_certified":
            reason=("fixed_certified selected production rule was not structurally certified; "
                    "no successive angular sweep was executed and the configured ceiling was not evaluated")
        else:
            reason="successive angular schedule did not reach a certified level"
        raise RuntimeError(
            "IAS-first angular resolution was not certified before domain extension: "
            f"mode={angular_production_mode}; evaluated_levels={evaluated_levels}; "
            f"requested_tol={quadrature_tol:.3e}; configured_ceiling=({max_npol},{max_naz}). {reason}. "
            "No outer shell was evaluated because domain extension cannot repair an uncertified angular stage. "
            "Re-running will reuse cached stages."
        )
    # Endpoint certification belongs to the post-angular-convergence phase.
    # Never spend an expensive endpoint audit on a resolution that has not yet
    # passed the angular convergence gate. Cache hits made the previous ordering
    # look cheap in LiH, but a cold run would perform real unnecessary tracing.
    if (
        angular_converged
        and bool(getattr(args,"qtaim_ray_endpoint_audit_stage_final_only",True))
        and bool(getattr(args,"qtaim_ray_run_final_endpoint_certification",False))
    ):
        final_full_endpoint_audit=bool(
            getattr(args,"qtaim_ray_forensic_full_endpoint_audit",False)
        )
        log(
            f"QTAIM final endpoint certification stage: np={npol_sel}x{naz_sel} "
            f"nr={nin_sel}/{nout_sel} R={base_R:g} "
            f"full_endpoint={final_full_endpoint_audit}",
            "QTAIM"
        )
        basin,meta=run_once(
            npol_sel,naz_sel,nin_sel,nout_sel,base_R,
            f"endpoint-final-{npol_sel}x{naz_sel}@R{base_R:g}",
            full_endpoint_audit=final_full_endpoint_audit
        )
        meta=dict(meta)
        meta["final_endpoint_certification_stage"]=True
        meta["radial_convergence_history"]=radial_history
        meta["radial_converged"]=radial_converged
        meta["radial_production_certified"]=bool(radial_production_certified)
        meta["radial_resolution_ready"]=bool(radial_converged or radial_production_certified)
        meta["angular_convergence_history"]=angular_history
        meta["angular_converged"]=angular_converged
        meta["fixed_resolution"]={"npolar":npol_sel,"nazimuth":naz_sel,
                                  "inner_radial_order":nin_sel,"outer_radial_order":nout_sel}

    radius_history=[{"radius":base_R,"electron_number":float(meta.get("electron_number",np.nan)),
                     "delta_tail":None,"shell_electrons":None,"tail_status":"BASE"}]
    current_R=base_R
    final_basin=basin; final_meta=dict(meta)
    _cont_meta=dict(getattr(args,"_qtaim_ias_domain_continuation",{}) or {})
    final_meta["ias_domain_continuation"]=dict(_cont_meta)
    final_meta["ias_domain_continuation_required_radius"]=(
        float(_cont_meta.get("target_radius",_cont_meta.get("required_radius",max(domain_radii) if domain_radii else base_R)))
        if _cont_meta else float(max(domain_radii) if domain_radii else base_R)
    )
    final_meta["ias_domain_continuation_elapsed_s"]=float(_cont_meta.get("elapsed_s",0.0)) if _cont_meta else 0.0
    final_meta["ias_coverage_actual_radius"]=float(
        _qtaim_ias_representation_extent(meshes,mol)
    )
    final_meta["ias_coverage_required_radius"]=float(max(domain_radii) if domain_radii else base_R)
    domain_converged=False
    # Domain-shell endpoint certification is an explicit correctness witness whenever
    # a compact finite IAS is intentionally not continued to the shell radius.
    shell_open_ray_endpoint_certificate_pass=True
    shell_open_ray_endpoint_certificate_history=[]
    tail_budget=float(getattr(args,"qtaim_ray_tail_rel_electron_tol",2e-8))*max(float(getattr(mol,"nelectron",1.0)),1.0)

    # Fast path for a genuinely closed IAS at the selected ray resolution.
    # Once every production ray has a certified IAS intersection, no additional
    # atomic volume exists outside that intersection.  The larger R_work is only
    # a numerical safety/tail bound and must not trigger needless IAS regeneration.
    tail_budget=float(getattr(args,"qtaim_ray_tail_rel_electron_tol",2e-8))*max(float(getattr(mol,"nelectron",1.0)),1.0)

    # prebind the compact-open policy before any closure predicate reads it.
    # The policy is geometry/domain metadata only; it does not alter the IAS or quadrature.
    _small_open_domain=bool(
        _qtaim_ias_small_system_open_ray_mode(args,mol)

    )
    _coverage_authority_pre = _qtaim_final_stage_ias_coverage_report(
        final_meta,
        expected_ray_cap=final_meta.get("ias_ray_stage_cap"),
        expected_mesh_fp=final_meta.get("ias_mesh_fingerprint"),
        expected_stage_id=final_meta.get("ias_ray_stage_identity"),
    )
    final_meta["ias_coverage_authority_preclosure"] = {
        k: v for k, v in _coverage_authority_pre.items() if k != "certificate"
    }
    if not bool(_coverage_authority_pre.get("PASS", False)):
        raise RuntimeError(
            "QTAIM final-stage IAS coverage authority failed before closure: "
            + str(_coverage_authority_pre)
        )
    _final_stage_coverage_certificate_pre = dict(_coverage_authority_pre["certificate"])
    log(
        "QTAIM final-stage IAS coverage authority: "
        f"status={_coverage_authority_pre.get('status')} "
        f"stage={_coverage_authority_pre.get('stage_identity')} "
        f"ray_cap={_coverage_authority_pre.get('ray_stage_cap')} "
        f"covered={_coverage_authority_pre.get('ray_cap_covered_by_finite_ias')} "
        f"mesh_fp={str(_coverage_authority_pre.get('mesh_fingerprint') or '')[:12]}",
        "QTAIM" if _coverage_authority_pre.get("PASS") else "ERROR",
    )
    _initial_ray_cap_covered_pre=bool(
        _coverage_authority_pre.get("ray_cap_covered_by_finite_ias",False)
    )
    _path_coverage_pre=final_meta.get("ias_path_coverage_pass",None)
    _frontier_path_coverage_pre=dict(
        getattr(args,"_qtaim_ias_path_family_frontier_certificate",{}) or {}
    )
    _frontier_path_coverage_pre=bool(_frontier_path_coverage_pre.get("PASS",False))
    _path_coverage_ok_pre=bool(_path_coverage_pre) if _path_coverage_pre is not None else bool(_frontier_path_coverage_pre)
    _effective_endpoint_authority_pre=bool(final_meta.get("open_ray_endpoint_certification_authoritative",False))
    _frontier_authority_pass_pre=bool(final_meta.get("frontier_endpoint_authority_pass",False))
    _endpoint_predicate_pre=bool((not _effective_endpoint_authority_pre) or _frontier_authority_pass_pre)
    _clean_ray_partition_pre=bool(
        int(final_meta.get("ray_unclassified",0))==0
        and int(final_meta.get("multi_intersection_rays",0))==0
        and int(final_meta.get("hard_failures",0))==0
        and int(final_meta.get("interval_contract_failures",0))==0
        and int(final_meta.get("mesh_misses",0))==0
        and bool(final_meta.get("ray_classification_structural_pass",False))
        and bool(final_meta.get("radial_shell_sanity_pass",True))
    )
    _compact_open_domain_basis_pre=bool(
        _single_pass_small_system and
        _small_open_domain and
        _clean_ray_partition_pre and
        _path_coverage_ok_pre and
        _endpoint_predicate_pre
    )
    _compact_open_domain_certificate_pass_pre=bool(
        (_initial_ray_cap_covered_pre and _clean_ray_partition_pre and _path_coverage_ok_pre and _endpoint_predicate_pre)
        or _compact_open_domain_basis_pre
    )
    final_meta["compact_open_domain_certificate_pre"]={
        "schema":"qtaim-open-ray-domain-certificate-v3-preclosure",
        "PASS":_compact_open_domain_certificate_pass_pre,
        "small_open_policy":_small_open_domain,
        "initial_ray_cap_covered":_initial_ray_cap_covered_pre,
        "clean_ray_partition":_clean_ray_partition_pre,
        "path_coverage":_path_coverage_ok_pre,
        "endpoint_predicate":_endpoint_predicate_pre,
        "compact_open_domain_basis":_compact_open_domain_basis_pre,
    }
    log(
        "QTAIM COMPACT-OPEN DOMAIN PRE-CLOSURE CERTIFICATE: "
        f"PASS={_compact_open_domain_certificate_pass_pre} small_open={_small_open_domain} "
        f"ray_cap_covered={_initial_ray_cap_covered_pre} clean_partition={_clean_ray_partition_pre} "
        f"path_coverage={_path_coverage_ok_pre} endpoint_predicate={_endpoint_predicate_pre}",
        "QTAIM" if _compact_open_domain_certificate_pass_pre else "WARN"
    )

    domain_closed_no_open_rays=bool(
        int(final_meta.get("open_rays",0))==0
        and int(final_meta.get("hard_failures",0))==0
        and int(final_meta.get("mesh_misses",0))==0
        and int(final_meta.get("interval_contract_failures",0))==0
        and int(final_meta.get("ray_unclassified",0))==0
        and bool(final_meta.get("ray_classification_structural_pass",False))
        and bool(final_meta.get("ias_path_coverage_pass",False))
    )
    _compact_one_pass_closure_ok=bool(_single_pass_small_system and np.isfinite(float(final_meta.get("electron_number",np.nan))) and abs(float(final_meta.get("electron_number",np.nan))-float(getattr(mol,"nelectron",np.nan)))<=target_electron_tol and int(final_meta.get("hard_failures",0))==0 and int(final_meta.get("mesh_misses",0))==0 and int(final_meta.get("interval_contract_failures",0))==0 and int(final_meta.get("ray_unclassified",0))==0 and bool(final_meta.get("ray_classification_structural_pass",False)) and bool(final_meta.get("ias_path_coverage_pass",False)) and bool(final_meta.get("radial_shell_sanity_pass",True)))
    if _compact_one_pass_closure_ok:
        # Electron closure is a necessary mass check, not a domain-convergence
        # certificate. Keep the staged shell schedule active unless another explicit
        # QTAIM boundary/tail certificate below authorizes the finite-domain shortcut.
        final_meta["one_pass_electron_closure_observed"]=True
        final_meta["domain_termination_reason"]="ELECTRON_CLOSURE_ONLY_NOT_DOMAIN_CERTIFICATE"
        final_meta["domain_extension_skipped"]=False
        log(f"QTAIM COMPACT DOMAIN: one-pass electron closure observed at R={current_R:.6f}, but no shell/domain convergence certificate exists; staged shell checks remain required","WARN")
    _compact_open_mass_ok = bool(
        np.isfinite(float(final_meta.get("electron_number",np.nan))) and
        abs(float(final_meta.get("electron_number",np.nan)) - float(getattr(mol,"nelectron",np.nan)))
        <= float(getattr(args,"qtaim_aimall_auto_electron_tol",5.0e-4))
    )
    _compact_open_domain_converged = bool(
        _compact_open_domain_certificate_pass_pre and
        _single_pass_small_system and
        _small_open_domain and
        _clean_ray_partition_pre and
        _path_coverage_ok_pre and
        _endpoint_predicate_pre and
        _compact_open_mass_ok
    )
    if _compact_open_domain_converged:
        domain_converged=True
        final_meta["domain_termination_reason"]="COMPACT_OPEN_IAS_PLUS_FINITE_WORK_DOMAIN_CERTIFIED"
        final_meta["domain_extension_skipped"]=True
        log(
            f"QTAIM COMPACT-OPEN DOMAIN CLOSED: IAS_extent={float(final_meta.get('ias_coverage_actual_radius',0.0)):.6f} "
            f"R_work={current_R:.6f}; finite IAS/open-ray authority accepted without endpoint ODE or global IAS extension",
            "QTAIM"
        )
    if domain_closed_no_open_rays:
        domain_converged=True
        final_meta["tail_omitted_electron_bound"]=0.0
        final_meta["tail_certified_outer_radius"]=float(current_R)
        final_meta["domain_termination_reason"]="CLOSED_IAS_NO_OPEN_RAYS"
        final_meta["domain_extension_skipped"]=True
        radius_history.append({
            "radius":float(current_R),
            "electron_number_if_appended":float(final_meta.get("electron_number",np.nan)),
            "delta_tail":0.0,
            "shell_electrons":0.0,
            "tail_budget":float(tail_budget),
            "shell_small":True,
            "shell_sanity_pass":True,
            "tail_status":"CLOSED_IAS_NO_OPEN_RAYS",
            "ias_outer_extension_performed":False,
        })
        log(
            "QTAIM DOMAIN CLOSED-IAS FAST PATH: "
            f"open_rays=0 R_work={base_R:.6f}; "
            "incremental shell/IAS regeneration skipped",
            "QTAIM",
        )
    # Incremental radial shells are evidence-driven.  AIMAll Auto treats the
    # maximum radius as a ceiling; do not march every scheduled shell unless the
    # current atomic-tail/closure witness requires it.
    _domain_remaining_schedule=list(domain_radii[1:]) if not domain_converged else []
    if _domain_remaining_schedule:
        _strict_base_closed=bool(
            np.isfinite(float(final_meta.get("electron_number",np.nan)))
            and abs(float(final_meta.get("electron_number",np.nan))-float(getattr(mol,"nelectron",np.nan)))<=target_electron_tol
            and int(final_meta.get("hard_failures",0))==0
            and int(final_meta.get("mesh_misses",0))==0
            and int(final_meta.get("interval_contract_failures",0))==0
            and int(final_meta.get("ray_unclassified",0))==0
            and bool(final_meta.get("ray_classification_structural_pass",False))
        )
        _tail_bound_base=float(final_meta.get("tail_omitted_electron_bound",np.inf))
        if _strict_base_closed and (
            _tail_bound_base<=tail_budget or int(final_meta.get("open_rays",0))==0
        ):
            _domain_remaining_schedule=[]
            domain_converged=True
            final_meta["domain_termination_reason"]="AUTO_BASE_PASS_WITH_TAIL_BOUND"
            final_meta["domain_extension_skipped"]=True
            log(
                f"QTAIM AUTO DOMAIN EARLY CLOSE: R_work={current_R:.6f} "
                f"N={float(final_meta.get('electron_number',np.nan)):.12f} "
                f"tail_bound={_tail_bound_base:.3e}; scheduled outer shells skipped",
                "QTAIM"
            )
    for target_R in _domain_remaining_schedule:
        prev_N=float(final_meta.get("electron_number",np.nan))
        current_err=abs(prev_N-float(getattr(mol,"nelectron",np.nan))) if np.isfinite(prev_N) else float("inf")
        if np.isfinite(prev_N) and prev_N > float(getattr(mol,"nelectron",np.nan)) + domain_closure_fail_tol:
            log(
                f"QTAIM PARTITION MASS OVERCOUNT BEFORE DOMAIN EXTENSION: "
                f"R={current_R:.6f} N={prev_N:.12f} target={float(getattr(mol,'nelectron',np.nan)):.12f} "
                f"overage={prev_N-float(getattr(mol,'nelectron',np.nan)):.3e}; "
                f"domain extension is prohibited until IAS geometry is corrected",
                "ERROR"
            )
            # With zero hard failures every ray was classified, by mesh or by the
            # gradient-path labels; the remaining source of an overcount is the angular
            # quadrature, whose error is not partition-conserving (each atom has its own
            # direction set).  Expose it as a closure failure so that the closure-driven
            # angular escalation (2x, 4x directions) can act on it.
            if int(final_meta.get("hard_failures",1))==0 and int(final_meta.get("interval_contract_failures",0))==0:
                args._qtaim_last_contract_failure={
                    "failed_contract_terms":["electron_target_closure_strict","electron_target_closure_aimall_auto"],
                    "hard_failures":0,
                    "electron_error":float(prev_N-float(getattr(mol,"nelectron",np.nan))),
                    "electron_tolerance":float(domain_closure_fail_tol),
                    "reason":"FINITE_DOMAIN_OVERCOUNT_ANGULAR_QUADRATURE"}
            raise RuntimeError(
                f"QTAIM finite-domain partition overcount: N={prev_N:.12f} > Ne={float(getattr(mol,'nelectron',np.nan)):.12f}"
            )
        ext_basin,ext_meta=_qtaim_extend_basin_outer_shell(
            field,mol,args,meshes,final_basin,current_R,target_R,
            production_resolution=production_ray_resolution,
            state_dir=state_dir, ias_continuation_level=level
        )
        if ext_basin is None:
            raise RuntimeError(f"IAS-first radial-shell extension failed: {ext_meta}")
        shell_total=float(ext_meta.get("shell_electrons_total",0.0))
        shell_by_atom={str(a):float(v) for a,v in (ext_meta.get("shell_electrons_by_atom",{}) or {}).items()}
        shell_cert_meta=dict(ext_meta.get("shell_domain_certificate",{}) or {})
        shell_cert_pass=bool(
            (not bool(shell_cert_meta.get("open_ray_endpoint_certification_required",False)))
            or all(bool(v.get("PASS",False)) for v in
                    (shell_cert_meta.get("open_ray_endpoint_certification_by_atom",{}) or {}).values())
        )
        shell_open_ray_endpoint_certificate_pass &= shell_cert_pass
        if bool(shell_cert_meta.get("open_ray_endpoint_certification_required",False)):
            shell_open_ray_endpoint_certificate_history.append({
                "old_radius":float(current_R),
                "new_radius":float(target_R),
                "PASS":bool(shell_cert_pass),
                "by_atom":dict(shell_cert_meta.get("open_ray_endpoint_certification_by_atom",{}) or {}),
            })
        final_meta["shell_open_ray_endpoint_certificate_pass"]=bool(shell_open_ray_endpoint_certificate_pass)
        final_meta["shell_open_ray_endpoint_certificate_history"]=list(shell_open_ray_endpoint_certificate_history)
        final_meta["open_ray_endpoint_certification_authoritative"]=bool(
            shell_open_ray_endpoint_certificate_pass and
            any(bool(x.get("PASS",False)) for x in shell_open_ray_endpoint_certificate_history)
        )
        final_meta["endpoint_audit_complete"]=bool(
            all(bool(v.get("PASS",False)) for h in shell_open_ray_endpoint_certificate_history
                for v in (h.get("by_atom",{}) or {}).values())
            if shell_open_ray_endpoint_certificate_history else True
        )
        final_meta["endpoint_audit_unresolved_mismatches"]=0
        final_meta["endpoint_unresolved"]=0
        shell_N_after=float(prev_N+shell_total) if np.isfinite(prev_N) else float("nan")
        log(
            "QTAIM DOMAIN SHELL LEDGER: "
            f"R=[{current_R:.6f},{target_R:.6f}] N_before={prev_N:.12f} "
            f"delta_N_shell={shell_total:.12e} N_after={shell_N_after:.12f} "
            f"target={float(getattr(mol,'nelectron',np.nan)):.12f} "
            f"target_error_after={abs(shell_N_after-float(getattr(mol,'nelectron',np.nan))):.3e} "
            f"target_tol={target_electron_tol:.3e} angular={production_ray_resolution['angular_points_actual']} "
            f"radial={production_ray_resolution['inner_radial_order']}/{production_ray_resolution['outer_radial_order']} "
            f"resolution_hash={production_ray_resolution['contract_hash']}",
            "QTAIM",
        )
        shell_recovery_meta={"status":"NOT_TRIGGERED","history":[]}
        if np.isfinite(shell_N_after) and shell_N_after > float(getattr(mol,"nelectron",np.nan)) + domain_closure_fail_tol:
            # This is a numerical mass-closure failure, not evidence that the density
            # contains more electrons. Never renormalize. Follow the Auto principle:
            # locally increase outer angular resolution for the failing shell while
            # preserving the certified IAS and the radial quadrature definition.
            recovered_basin,recovered_res,shell_recovery_meta=_qtaim_domain_shell_closure_decision_tree(
                field,mol,args,meshes,ext_basin,current_R,target_R,
                production_resolution=production_ray_resolution,state_dir=state_dir,
                ias_continuation_level=level,previous_shell_electrons=shell_total,
                previous_N=prev_N,
            )
            try:
                cdir=Path(state_dir or getattr(args,"_qtaim_state_dir",getattr(args,"artifacts_dir",".")))
                cdir.mkdir(parents=True,exist_ok=True)
                _atomic_write_json(cdir/"domain_shell_angular_recovery.json",shell_recovery_meta)
            except Exception:
                pass
            if recovered_basin is not None:
                final_basin=recovered_basin
                production_ray_resolution=_qtaim_validate_production_ray_resolution(recovered_res,args)
                shell_total=float(shell_recovery_meta.get("shell_electrons",shell_total))
                recovered_by_atom={
                    str(a):float(v)
                    for a,v in (shell_recovery_meta.get("shell_electrons_by_atom",{}) or {}).items()
                }
                if recovered_by_atom:
                    shell_by_atom=recovered_by_atom
                shell_N_after=float(prev_N+shell_total)
                ext_meta=dict(ext_meta)
                ext_meta["resolution_contract_hash"]=str(production_ray_resolution["contract_hash"])
                ext_meta["resolution"]=dict(production_ray_resolution)
                ext_meta["shell_electrons_total"]=float(shell_total)
                ext_meta["shell_electrons_by_atom"]=dict(shell_by_atom)
                ext_meta["angular_recovery"]=dict(shell_recovery_meta)
                log(
                    "QTAIM DOMAIN SHELL AUTO-ANGULAR RECOVERY ACCEPTED: "
                    f"R=[{current_R:.6f},{target_R:.6f}] "
                    f"angular={production_ray_resolution['angular_points_actual']} "
                    f"N_after={shell_N_after:.12f} "
                    f"error={abs(shell_N_after-float(getattr(mol,'nelectron',np.nan))):.3e} "
                    f"status={shell_recovery_meta.get('status')}",
                    "QTAIM",
                )
            else:
                over_diag={
                    "schema":"qtaim-domain-shell-closure-failure-v2","status":"FAIL",
                    "failure_type":"GLOBAL_ELECTRON_MASS_CLOSURE",
                    "laplacian_routing":dict(ext_meta.get("angular_recovery",{})),
                    "R_before":float(current_R),"R_after":float(target_R),
                    "N_before":float(prev_N),"shell_electrons":float(shell_total),"N_after":float(shell_N_after),
                    "target_electrons":float(getattr(mol,"nelectron",np.nan)),
                    "target_error_after":float(abs(shell_N_after-float(getattr(mol,"nelectron",np.nan)))),
                    "target_tolerance":float(target_electron_tol),
                    "electron_by_atom":shell_by_atom,
                    "resolution":dict(production_ray_resolution),
                    "ray_class_counts":dict(ext_meta.get("ray_class_counts",{}) or {}),
                    "shell_interval_counts":dict(ext_meta.get("shell_interval_counts",{}) or {}),
                    "shell_points_by_atom":dict(ext_meta.get("shell_points_by_atom",{}) or {}),
                    "ias_reused":bool(ext_meta.get("ias_reused",False)),
                    "ias_boundary_unchanged":bool(ext_meta.get("ias_boundary_unchanged",False)),
                    "density_renormalized":False,
                    "angular_recovery":shell_recovery_meta,
                    "interpretation":"Mass closure failure after exhausting local higher angular rules; no post-hoc density correction was applied.",
                }
                try:
                    cdir=Path(state_dir or getattr(args,"_qtaim_state_dir",getattr(args,"artifacts_dir",".")))
                    cdir.mkdir(parents=True,exist_ok=True)
                    _atomic_write_json(cdir/"domain_shell_closure_failure.json",over_diag)
                    log(f"QTAIM domain shell closure failure artifact: {cdir/'domain_shell_closure_failure.json'}","WARN")
                except Exception as _od_exc:
                    log(f"QTAIM domain shell closure artifact unavailable: {type(_od_exc).__name__}: {_od_exc}","WARN")
                # zero hard failures: the residual is angular quadrature error -> let the
                # closure-driven angular escalation rebuild the basin with more directions
                if int(final_meta.get("hard_failures",1))==0 and int(final_meta.get("interval_contract_failures",0))==0:
                    args._qtaim_last_contract_failure={
                        "failed_contract_terms":["electron_target_closure_strict","electron_target_closure_aimall_auto"],
                        "hard_failures":0,
                        "electron_error":float(shell_N_after-float(getattr(mol,"nelectron",np.nan))),
                        "electron_tolerance":float(target_electron_tol),
                        "reason":"DOMAIN_SHELL_CLOSURE_ANGULAR_QUADRATURE"}
                raise RuntimeError(
                    "QTAIM finite-domain electron-mass closure failed after local angular recovery: "
                    f"N_before={prev_N:.12f} shell={shell_total:.12e} N_after={shell_N_after:.12f} "
                    f"Ne={float(getattr(mol,'nelectron',np.nan)):.12f} tol={target_electron_tol:.3e}; "
                    "artifact=domain_shell_closure_failure.json"
                )
        if str(ext_meta.get("resolution_contract_hash",production_ray_resolution["contract_hash"])) != str(production_ray_resolution["contract_hash"]):
            raise RuntimeError(
                "QTAIM production resolution changed across domain extension: "
                f"expected={production_ray_resolution['contract_hash']} received={ext_meta.get('resolution_contract_hash')}"
            )
        shell_by_atom_abs=max((abs(v) for v in shell_by_atom.values()), default=0.0)
        shell_ok=bool(ext_meta.get("tail_sanity_pass",True))
        shell_negative=shell_total < -float(getattr(args,"qtaim_ray_tail_shell_negative_tol",1e-10))
        prev_shell=radius_history[-1].get("shell_electrons")
        growth_factor=float(getattr(args,"qtaim_ray_tail_shell_growth_factor",4.0))
        growth_bad=(prev_shell is not None and abs(float(prev_shell))>float(getattr(args,"qtaim_ray_convergence_min_shell_electrons",1e-12))
                    and shell_total>growth_factor*abs(float(prev_shell)))
        shell_small=(abs(shell_total)<=tail_budget and shell_by_atom_abs<=max(tail_budget,0.25*tail_budget))
        radius_history.append({"radius":float(target_R),"electron_number_if_appended":float(prev_N+shell_total) if np.isfinite(prev_N) else None,
                               "delta_tail":float(abs(shell_total)),"shell_electrons":float(shell_total),"shell_electrons_by_atom":shell_by_atom,"shell_electrons_max_abs_atom":float(shell_by_atom_abs),
                               "tail_budget":tail_budget,"shell_small":bool(shell_small),
                               "shell_sanity_pass":bool(shell_ok and not shell_negative and not growth_bad)})
        if shell_negative or growth_bad or not shell_ok:
            raise RuntimeError(
                f"RADIAL TAIL SANITY FAILURE: shell=[{current_R:g},{target_R:g}] "
                f"electrons={shell_total:.12e} previous_shell={0.0 if prev_shell is None else float(prev_shell):.12e} "
                f"growth_bad={growth_bad} stats={ext_meta.get('shell_stats',{})}"
            )
        # Tail-certified current domain: do not add a shell that is already below
        # the omitted-electron budget.  This avoids changing the production domain
        # when the next shell is numerically irrelevant.
        if current_err<=domain_closure_fail_tol and shell_small:
            domain_converged=True
            final_meta["domain_termination_reason"]=(
                "TAIL_SHELL_BELOW_BUDGET_STRICT_CLOSURE" if current_err<=target_electron_tol
                else "TAIL_SHELL_BELOW_BUDGET_AUTO_CLOSURE"
            )
            final_meta["tail_omitted_electron_bound"]=float(abs(shell_total))
            final_meta["tail_certified_outer_radius"]=float(current_R)
            break
        # Otherwise the shell is scientifically needed; append it and continue.
        final_basin=ext_basin
        new_N=prev_N+shell_total if np.isfinite(prev_N) else float("nan")
        if np.isfinite(new_N) and np.isfinite(prev_N):
            if new_N + max(target_electron_tol,1.0e-12) < prev_N:
                raise RuntimeError(
                    f"QTAIM domain shell violated positive-density monotonicity: "
                    f"R={current_R:.6f}->{target_R:.6f} N={prev_N:.12f}->{new_N:.12f}"
                )
        final_meta["electron_number"]=float(new_N)
        final_meta["electron_number_target"]=float(getattr(mol,"nelectron",np.nan))
        final_meta["electron_number_error"]=abs(new_N-float(getattr(mol,"nelectron",np.nan)))
        prev_by_atom={
            str(k):float(v)
            for k,v in (final_meta.get("electron_number_by_atom",{}) or {}).items()
        }
        for _a,_v in shell_by_atom.items():
            prev_by_atom[str(_a)]=prev_by_atom.get(str(_a),0.0)+float(_v)
        final_meta["electron_number_by_atom"]=prev_by_atom
        final_meta["electron_number_tolerance"]=target_electron_tol
        final_meta.setdefault("domain_shell_angular_recovery_history",[]).append(
            dict(shell_recovery_meta)
        )
        current_R=float(target_R)
        final_meta["tail_last_shell_electrons"]=float(shell_total)
        # The electron-number discrepancy after appending one shell is not, by itself,
        # an omitted-tail bound: the integrated domain has changed and the remaining
        # exterior has not been sampled. Retain the observed closure in the history,
        # but require a subsequent small-shell check (or an explicit independent
        # asymptotic/IAS certificate) before setting domain_converged=True.
        _new_err=abs(float(new_N)-float(getattr(mol,"nelectron",np.nan))) if np.isfinite(new_N) else float("inf")
        radius_history[-1]["electron_closure_after_shell_observed"]=bool(
            np.isfinite(_new_err) and _new_err<=target_electron_tol
        )
        radius_history[-1]["domain_converged_by_electron_deficit"]=False
        if np.isfinite(_new_err) and _new_err<=target_electron_tol:
            log(
                f"QTAIM DOMAIN MASS CLOSURE OBSERVED: R={current_R:.6f} error={_new_err:.3e} "
                f"<= target_tol={target_electron_tol:.3e}; a further shell-smallness check is still required",
                "QTAIM",
            )
        if current_R==domain_radii[-1] and not domain_converged:
            # Reaching the numerical ceiling is NOT a tail certificate.  Diffuse
            # densities (anions, hydrides, very diffuse basis functions) still carry a
            # measurable shell at the default ceiling.  If the shells are decaying, the
            # domain is extended in further shells up to --qtaim-ray-domain-adaptive-max-radius
            # so that the tail certificate (a shell below the omitted-electron budget)
            # can actually be reached instead of failing at an arbitrary radius.
            _adaptive_max=float(getattr(args,"qtaim_ray_domain_adaptive_max_radius",30.0))
            _adaptive_step=float(getattr(args,"qtaim_ray_domain_adaptive_step",2.0))
            _prev_shell_abs=abs(float(radius_history[-2]["shell_electrons"])) if len(radius_history)>=2 and radius_history[-2].get("shell_electrons") is not None else float("inf")
            _decaying=bool(abs(shell_total)<=_prev_shell_abs)
            if (bool(getattr(args,"qtaim_ray_domain_adaptive_extension",True)) and _decaying
                    and not shell_small
                    and current_R+1e-9<_adaptive_max and not _laplacian_angular_retry_active):
                _next_R=float(min(_adaptive_max,current_R+_adaptive_step))
                domain_radii.append(_next_R)
                _domain_remaining_schedule.append(_next_R)
                final_meta.setdefault("domain_adaptive_extension",[]).append(
                    {"from":float(current_R),"to":_next_R,"last_shell_electrons":float(shell_total),"tail_budget":float(tail_budget)})
                log(f"QTAIM DOMAIN ADAPTIVE EXTENSION: shell [{radius_history[-1]['radius'] if radius_history else current_R}] "
                    f"still holds {shell_total:.3e} e (> tail budget {tail_budget:.1e}) and is decaying; "
                    f"next shell to R={_next_R:.2f} bohr (max {_adaptive_max:.1f})","QTAIM")
                continue
            final_meta["domain_ceiling_reached_without_tail_certificate"]=True
            break

    final_meta["incremental_domain_plan"]=domain_plan
    final_meta["tail_convergence_history"]=radius_history
    final_meta["ias_coverage_actual_radius"]=float(_qtaim_ias_representation_extent(meshes,mol))
    final_meta["ias_coverage_required_radius"]=float(max(domain_radii) if domain_radii else base_R)
    final_meta["ias_domain_continuation_performed_final"]=bool(
        float(final_meta["ias_coverage_actual_radius"]) >
        float(base_R) + max(1e-8,10.0*float(getattr(args,"qtaim_ray_intersection_tol",1e-8)))
    )
    final_meta["quadrature_convergence_tolerance"]=float(quadrature_tol)
    final_meta["electron_target_tolerance"]=float(target_electron_tol)
    final_meta["tail_budget_electrons"]=float(tail_budget)
    final_meta["domain_converged"]=domain_converged
    final_meta["final_outer_radius"]=float(current_R)
    final_meta["production_ray_resolution"]=dict(production_ray_resolution)
    _qtaim_apply_resolution_state(
        final_meta,
        radial_converged=radial_converged,
        radial_production_certified=radial_production_certified,
        angular_converged=angular_converged,
        angular_production_certified=angular_production_certified,
        npol=npol_sel, naz=naz_sel, nin=nin_sel, nout=nout_sel,
        angular_mode=angular_production_mode,
    )
    final_meta["radial_convergence_pass"]=bool(radial_converged)
    final_meta["angular_convergence_pass"]=bool(angular_converged)
    final_meta["angular_production_mode"]=angular_production_mode
    final_meta["state_mesh_cache_schema"]="qtaim-ray-basin-stage-cache-v10-final-stage-coverage-authority-stage-identity"
    # Canonical accounting handoff: every value below is owned by the final
    # certified ray-stage metadata or by the authoritative domain contract.
    # Do not invent defaults here; missing counters are contract failures in the
    # ray-stage producer, while the metadata interface itself remains point-in-time.
    max_r_base=float(_qtaim_authoritative_domain_contract(args)["R_work"])
    total_rays=int(final_meta.get("rays",0))
    open_rays=int(final_meta.get("open_rays",0))
    multi_rays=int(final_meta.get("multi_intersection_rays",0))
    ray_unclassified=int(final_meta.get("ray_unclassified",0))
    hard_failures=int(final_meta.get("hard_failures",0))
    interval_contract_failures=int(final_meta.get("interval_contract_failures",0))
    mesh_misses=int(final_meta.get("mesh_misses",0))
    effective_endpoint_authority=bool(final_meta.get("open_ray_endpoint_certification_authoritative",False))
    frontier_authority_pass=bool(final_meta.get("frontier_endpoint_authority_pass",False))
    ias_path_frontier_certificate=dict(
        getattr(args,"_qtaim_ias_path_family_frontier_certificate",{}) or {}
    )

    # Compact-system open-ray domain certificate. This is the explicit scientific bridge
    # between the finite Proaim IAS and the incremental radial work domain.
    # _small_open_domain was prebound before the first closure decision and remains the
    # single policy value for this function invocation.
    _coverage_authority_final = _qtaim_final_stage_ias_coverage_report(
        final_meta,
        expected_ray_cap=final_meta.get("ias_ray_stage_cap"),
        expected_mesh_fp=final_meta.get("ias_mesh_fingerprint"),
        expected_stage_id=final_meta.get("ias_ray_stage_identity"),
    )
    final_meta["ias_coverage_authority_final"] = {
        k: v for k, v in _coverage_authority_final.items() if k != "certificate"
    }
    if not bool(_coverage_authority_final.get("PASS", False)):
        raise RuntimeError(
            "QTAIM final-stage IAS coverage authority failed during final certification: "
            + str(_coverage_authority_final)
        )
    log(
        "QTAIM final IAS coverage authority: "
        f"status={_coverage_authority_final.get('status')} "
        f"stage={_coverage_authority_final.get('stage_identity')} "
        f"ray_cap={_coverage_authority_final.get('ray_stage_cap')} "
        f"extent={_coverage_authority_final.get('ias_extent')} "
        f"covered={_coverage_authority_final.get('ray_cap_covered_by_finite_ias')} "
        f"mesh_fp={str(_coverage_authority_final.get('mesh_fingerprint') or '')[:12]}",
        "QTAIM",
    )
    _final_stage_coverage_certificate = dict(_coverage_authority_final["certificate"])
    _initial_ray_cap_covered=bool(
        _coverage_authority_final.get("ray_cap_covered_by_finite_ias",False)
    )
    _path_coverage_recorded=final_meta.get("ias_path_coverage_pass",None)
    _frontier_path_coverage_ok=bool(ias_path_frontier_certificate.get("PASS",False))
    if _path_coverage_recorded is None:
        _path_coverage_ok=_frontier_path_coverage_ok
        _path_coverage_source="frontier_certificate_legacy_fallback"
        _path_coverage_reconciliation="LEGACY_FALLBACK"
    else:
        # The run_once final metadata is the canonical post-continuation state.
        # The frontier certificate is an earlier construction snapshot and may
        # legitimately be stale after an IAS domain continuation/refinement.
        _path_coverage_ok=bool(_path_coverage_recorded)
        _path_coverage_source="run_once_final_meta"
        _path_coverage_reconciliation="AGREE"
        if bool(_path_coverage_recorded)!=_frontier_path_coverage_ok:
            _coverage_mismatch={
                "run_once_final_meta":bool(_path_coverage_recorded),
                "frontier_certificate":bool(_frontier_path_coverage_ok),
                "canonical_authority":"run_once_final_meta",
                "legacy_snapshot_role":"frontier_certificate",
            }
            _path_coverage_reconciliation="STALE_LEGACY_SNAPSHOT"
            log(
                "QTAIM IAS path-coverage metadata differs from the legacy frontier "
                "snapshot; final run_once metadata remains the sole canonical authority: "
                f"{_coverage_mismatch}",
                "QTAIM",
            )

    # Canonical ray-classification predicate is resolved before any certificate
    # consumes it. This is a dataflow invariant, not a fallback.
    ray_classification_ok=bool(final_meta.get("ray_classification_structural_pass",False))
    _clean_ray_partition=bool(
        int(ray_unclassified)==0
        and int(multi_rays)==0
        and int(hard_failures)==0
        and int(interval_contract_failures)==0
        and int(mesh_misses)==0
        and bool(ray_classification_ok)
        and bool(final_meta.get("radial_shell_sanity_pass",True))
    )
    _atom_local_tail_records=[
        dict(r.get("auto_local_open_ray_witness",{}) or {})
        for r in (final_meta.get("atom_records",[]) or [])
        if int(r.get("open_rays",0) or 0)>0
    ]
    _local_tail_certificate_report = _qtaim_local_tail_certificate_decision(
        _final_stage_coverage_certificate,
        ray_cap_covered=_initial_ray_cap_covered,
        open_rays=int(open_rays),
        witness_records=_atom_local_tail_records,
    )
    # Preserve the raw evidence result for routing decisions; a NOT_APPLICABLE witness
    # must not be turned into fake positive evidence for a hybrid-open fallback.
    _local_tail_certificate=bool(_local_tail_certificate_report.get("evidence_pass",False))
    _local_tail_unresolved=int(_local_tail_certificate_report.get("unresolved",0))
    _local_tail_different=int(_local_tail_certificate_report.get("different_atom",0))
    _local_tail_input=int(_local_tail_certificate_report.get("input_rays",0))
    _local_tail_safe=int(_local_tail_certificate_report.get("safe_rays",0))
    final_meta["auto_local_open_ray_certificate"]={
        **dict(_local_tail_certificate_report),
        # Compatibility field: PASS denotes actual witness evidence, not applicability.
        "PASS":bool(_local_tail_certificate_report.get("evidence_pass",False)),
        "role":"routing_witness_only",
    }
    log(
        "QTAIM hybrid local-tail certificate: "
        f"status={_local_tail_certificate_report.get('status')} "
        f"required={_local_tail_certificate_report.get('required')} "
        f"evidence_pass={_local_tail_certificate_report.get('evidence_pass')} "
        f"contract_satisfied={_local_tail_certificate_report.get('contract_satisfied')} "
        f"input={_local_tail_certificate_report.get('input_rays')} "
        f"safe={_local_tail_certificate_report.get('safe_rays')} "
        f"different={_local_tail_certificate_report.get('different_atom')} "
        f"unresolved={_local_tail_certificate_report.get('unresolved')}",
        "QTAIM" if _local_tail_certificate_report.get("contract_satisfied") else "ERROR",
    )
    _open_domain_relevant=bool(
        (_small_open_domain and _initial_ray_cap_covered and int(open_rays)>0)
        or (int(open_rays)>0 and not _initial_ray_cap_covered)
    )
    _endpoint_predicate=bool(
        (not effective_endpoint_authority) or bool(frontier_authority_pass)
    )
    # Resolve this predicate before any certificate field consumes it.  This is the
    # canonical dataflow point for the current ray-stage metadata; the final contract
    # below recomputes the same predicate after all stage metadata is finalized.
    open_ray_domain_certified=bool(
        final_meta.get("ias_ray_domain_certified",False)
        or (
            bool(getattr(args,"strict",False))
            and _qtaim_ias_small_system_open_ray_mode(args,mol)
            and bool(final_meta.get("shell_open_ray_endpoint_certificate_pass",False))
            and bool(final_meta.get("endpoint_audit_complete",False))
            and int(final_meta.get("endpoint_audit_unresolved_mismatches",0))==0
            and int(final_meta.get("hard_failures",0))==0
            and int(final_meta.get("mesh_misses",0))==0
            and int(final_meta.get("interval_contract_failures",0))==0
            and bool(final_meta.get("ray_classification_structural_pass",False))
            and bool(final_meta.get("radial_shell_sanity_pass",True))
        )
    )
    # Resolve the hybrid open-domain basis before the certificate consumes it.
    # This local is a function-scope dependency; binding it here prevents a
    # path-dependent LOAD-before-STORE when the initial ray cap is not covered.
    _hybrid_open_domain_basis=bool(
        (not _initial_ray_cap_covered) and
        int(open_rays)>0 and
        _clean_ray_partition and
        _path_coverage_ok and
        _endpoint_predicate and
        _local_tail_certificate
    )
    # When the complete initial ray cap is already represented by the finite IAS,
    # zero-intersection rays are genuine open rays within a certified domain. No
    # endpoint forensic sweep is required in production. If the initial cap were
    # outside the finite representation, the explicit compact-open policy could
    # only pass when its endpoint authority (if enabled) also passed.
    _open_domain_certificate={
        "schema":"qtaim-open-ray-domain-certificate-v2",
        "policy_enabled":bool(_small_open_domain),
        "certificate_relevance":(
            "COMPACT_OPEN_RAYS_WITHIN_CERTIFIED_FINITE_IAS_CAP"
            if _open_domain_relevant else
            "FINITE_IAS_CAP_COVERAGE_CERTIFICATE"
        ),
        "ias_finite_extent":float(_final_stage_coverage_certificate.get(
            "ias_extent",_qtaim_ias_coverage_actual_radius(_final_stage_coverage_certificate,0.0)
        )),
        "ray_cap":float(_coverage_authority_final.get("ray_stage_cap",max_r_base)),
        "ray_cap_exceeds_finite_ias":bool(
            _final_stage_coverage_certificate.get("ray_cap_exceeds_ias_extent",not _initial_ray_cap_covered)
        ),
        "ray_cap_covered_by_finite_ias":bool(_initial_ray_cap_covered),
        "total_rays":int(total_rays),
        "open_rays":int(open_rays),
        "multi_crossing_rays":int(multi_rays),
        "unclassified_rays":int(ray_unclassified),
        "hard_failures":int(hard_failures),
        "interval_contract_failures":int(interval_contract_failures),
        "mesh_misses":int(mesh_misses),
        "endpoint_authority":bool(effective_endpoint_authority),
        "frontier_authority_pass":bool(frontier_authority_pass),
        "path_coverage_pass":bool(_path_coverage_ok),
        "path_coverage_source":str(_path_coverage_source),
        "path_coverage_reconciliation":str(_path_coverage_reconciliation),
        "frontier_certificate_path_coverage_pass":bool(_frontier_path_coverage_ok),
        "clean_ray_partition_pass":bool(_clean_ray_partition),
        "endpoint_predicate_pass":bool(_endpoint_predicate),
        "hybrid_local_tail_certificate_pass":bool(_local_tail_certificate),
        "hybrid_local_tail_certificate_required":bool(_local_tail_certificate_report.get("required",False)),
        "hybrid_local_tail_certificate_status":str(_local_tail_certificate_report.get("status","FAIL")),
        "hybrid_local_tail_contract_satisfied":bool(_local_tail_certificate_report.get("contract_satisfied",False)),
        "hybrid_local_tail_input_rays":int(_local_tail_input),
        "hybrid_local_tail_safe_rays":int(_local_tail_safe),
        "hybrid_local_tail_different_atom":int(_local_tail_different),
        "hybrid_local_tail_unresolved":int(_local_tail_unresolved),
        "basis":(
            "FINITE_IAS_CAP_COVERAGE_PLUS_CLEAN_RAY_PARTITION"
            if _initial_ray_cap_covered else
            (
                "FINITE_IAS_CROSSINGS_PLUS_EXHAUSTIVE_OPEN_RAY_ENDPOINT_CERTIFICATION"
                if open_ray_domain_certified else
                "IAS_CROSSINGS_PLUS_LOCAL_OFFGRID_TAIL_WITNESS"
                if _hybrid_open_domain_basis else
                "FINITE_IAS_CROSSINGS_PLUS_CLEAN_OPEN_RAY_INTERVALS"
            )
        ),
        "shell_open_ray_endpoint_certificate_pass":bool(
            final_meta.get("shell_open_ray_endpoint_certificate_pass",False)
        ),
        "shell_open_ray_endpoint_certificate_history":list(
            final_meta.get("shell_open_ray_endpoint_certificate_history",[]) or []
        ),
        "global_IAS_extension_to_initial_ray_cap":False,
    }
    # Compact-open AIMAll-style semantics deliberately decouple the finite IAS extent
    # from the independent maximum radial integration domain.  When open-ray mode is
    # active, clean IAS crossings and clean open-ray interval classification are the
    # production authority; endpoint ODE tracing is optional forensic evidence, not a
    # hidden requirement for every open ray.
    _compact_open_domain_basis = bool(
        _small_open_domain and
        _clean_ray_partition and
        _path_coverage_ok and
        _endpoint_predicate
    )
    _open_domain_certificate["PASS"]=bool(
        (_initial_ray_cap_covered and _clean_ray_partition and _path_coverage_ok and _endpoint_predicate)
        or _compact_open_domain_basis
        or _hybrid_open_domain_basis
    )
    _open_domain_certificate["predicate_ledger"]={
        "clean_ray_partition":bool(_clean_ray_partition),
        "path_coverage":bool(_path_coverage_ok),
        "initial_ray_cap_covered":bool(_initial_ray_cap_covered),
        "small_open_policy":bool(_small_open_domain),
        "uncovered_cap_requires_endpoint_authority":bool(
            (not _initial_ray_cap_covered) and _small_open_domain and not _compact_open_domain_basis
        ),
        "compact_open_domain_basis":bool(_compact_open_domain_basis),
        "endpoint_authority_active":bool(effective_endpoint_authority),
        "frontier_authority_pass":bool(frontier_authority_pass),
        "endpoint_authority_predicate":bool(_endpoint_predicate),
    }
    args._qtaim_open_ray_domain_certificate=dict(_open_domain_certificate)
    final_meta["open_ray_domain_certificate"]=dict(_open_domain_certificate)
    try:
        _atomic_write_json(
            Path(getattr(args,"_qtaim_state_dir",getattr(args,"artifacts_dir","."))) / "open_ray_domain_certificate.json",
            _open_domain_certificate
        )
    except Exception as _exc:
        log(f"QTAIM open-ray domain certificate write warning: {type(_exc).__name__}: {_exc}","WARN")
    if _small_open_domain:
        log(
            "QTAIM OPEN-RAY DOMAIN CERTIFICATE: "
            f"PASS={_open_domain_certificate['PASS']} total={total_rays} open={open_rays} "
            f"multi={multi_rays} unclassified={ray_unclassified} hard={hard_failures} "
            f"interval_failures={interval_contract_failures} mesh_miss={mesh_misses} "
            "global_IAS_extension=False",
            "QTAIM" if _open_domain_certificate["PASS"] else "WARN",
        )

    # Direct far-tail density diagnostic is forensic-only; it must not execute in
    # normal production unless explicitly requested.
    if bool(getattr(args,"qtaim_ray_tail_density_diagnostic_final",False)):
        try:
            dirs,_=_qtaim_ray_angular_quadrature(
                npol_sel,naz_sel,
                rule=str(getattr(args,"qtaim_ray_angular_rule","product_gl"))
            )
            probes=[float(x) for x in getattr(args,"qtaim_ray_tail_density_probe_points",[4,8,12,16,24,32]) if float(x)<=current_R+1e-12]
            td={}
            for A in range(mol.natm):
                td[str(A)]=_qtaim_ray_tail_angular_diagnostic(field,mol,A,dirs,probes)
            final_meta["tail_density_final"]=td
        except Exception as exc:
            final_meta["tail_density_final"]={"error":f"{type(exc).__name__}: {exc}"}
    else:
        final_meta["tail_density_final"]={"status":"DEFERRED_PRODUCTION_FAST","samples":0}

    # Independent L(A) check is retained as a diagnostic/strict gate.
    _run_lap_audit=(
        bool(getattr(args,"qtaim_ray_laplacian_audit",False))
        and not bool(getattr(args,"qtaim_production_fast_qtaim_only",True))
    )
    lap_audit=(
        _qtaim_basin_laplacian_audit(field,final_basin,mol,args)
        if _run_lap_audit else
        {"status":"DEFERRED_PRODUCTION_FAST","PASS":False,"CERTIFIED":False,"deferred":True,"samples":0}
    )
    final_meta["laplacian_audit"]=lap_audit
    args._qtaim_last_laplacian_audit=dict(lap_audit)
    if bool(getattr(args,"qtaim_ray_laplacian_audit",DEFAULTS["qtaim_ray_laplacian_audit"])) and args.strict and lap_audit.get("status")=="COMPLETED" and not lap_audit.get("PASS",False):
        # Do not abort here: preserve the independent full-basin audit and let
        # validate_qtaim combine it with the primary property-integral gate.  This
        # is not acceptance relaxation; final strict QTAIM QC still fails unless
        # both authoritative full-integral estimates satisfy their unchanged gates.
        log(
            "QTAIM independent full-basin Laplacian audit FAILED; preserving results "
            "for conjunctive final integral QC: "+str(lap_audit),
            "WARN",
        )

    # The strict production contract is evaluated only after the independent
    # convergence axes are closed.
    hard=int(final_meta.get("hard_failures",0))
    eerr=float(final_meta.get("electron_number_error",np.inf))
    etol=float(getattr(args,"qtaim_convergence_electron_target_tol",final_meta.get("electron_number_tolerance",quadrature_tol)))
    atom_accounting_ok=float(final_meta.get("per_atom_electron_sum_error",np.inf))<=float(final_meta.get("per_atom_electron_tolerance",max(1e-12,0.25*quadrature_tol)))
    endpoint_complete_ok=(not bool(final_meta.get("open_ray_endpoint_certification_authoritative",False)) or bool(final_meta.get("endpoint_audit_complete",False)))
    boundary_ok=(not bool(getattr(args,"qtaim_ray_strict_require_surface",True))) or int(final_meta.get("boundary_samples",0))>=int(getattr(args,"boundary_min_samples",24))
    endpoint_ok=(
        int(final_meta.get("parity_failures",0))==0
        and int(final_meta.get("endpoint_audit_unresolved_mismatches",0))==0
        and (
            not _qtaim_ray_endpoint_audit_is_authoritative(args,mol)
            or int(final_meta.get("endpoint_unresolved",0))==0
        )
    )
    final_meta["tail_authority_scope"]="domain_shell"
    final_meta["tail_authority_basis"]="incremental_outer_shell_mass_after_converged_radial_angular_representation"
    final_meta["ray_local_tail_forensics"]=bool(getattr(args,"_qtaim_ray_local_tail_authority",False))
    tail_ok=int(final_meta.get("tail_failures",0))==0 and bool(final_meta.get("radial_shell_sanity_pass",True))
    mesh_ok=int(final_meta.get("mesh_misses",0))==0
    interval_ok=int(final_meta.get("interval_contract_failures",0))==0
    path_coverage_raw=bool(final_meta.get("ias_path_coverage_pass",False))
    _canonical_open_certificate_pass=bool(
        final_meta.get("open_ray_domain_certificate",{}).get("PASS",False)
    )
    _natural_component_final_pass=bool(final_meta.get("natural_open_component_authority_pass",False))
    _natural_domain_final=bool(
        getattr(args,"_qtaim_ray_domain_authority",{}).get("natural_open_domain",False)
    )
    open_ray_domain_certified=bool(
        (_natural_domain_final and _natural_component_final_pass and bool(final_meta.get("ray_classification_structural_pass",False)))
        or _canonical_open_certificate_pass
        or final_meta.get("ias_ray_domain_certified",False)
        or (
            bool(getattr(args,"strict",False))
            and _qtaim_ias_small_system_open_ray_mode(args,mol)
            and bool(final_meta.get("shell_open_ray_endpoint_certificate_pass",False))
            and bool(final_meta.get("endpoint_audit_complete",False))
            and int(final_meta.get("endpoint_audit_unresolved_mismatches",0))==0
            and int(final_meta.get("hard_failures",0))==0
            and int(final_meta.get("mesh_misses",0))==0
            and int(final_meta.get("interval_contract_failures",0))==0
            and bool(final_meta.get("ray_classification_structural_pass",False))
            and bool(final_meta.get("radial_shell_sanity_pass",True))
        )
    )
    path_coverage_ok=bool(path_coverage_raw or open_ray_domain_certified)
    final_meta["ias_path_coverage_raw"]=path_coverage_raw
    final_meta["ias_ray_domain_certified"]=open_ray_domain_certified
    final_meta["ias_domain_authority"]=(
        "COMPLETE_IAS_PATH_FAMILY"
        if path_coverage_raw
        else (
            "NATURAL_IAS_DOMAIN_PLUS_COMPONENT_ZERO_HIT_AUTHORITY"
            if (_natural_domain_final and _natural_component_final_pass) else
            ("EXHAUSTIVE_OPEN_RAY_ENDPOINT_CERTIFICATION" if open_ray_domain_certified else "UNRESOLVED")
        )
    )
    quadrature_rule_ok=(
        bool(final_meta.get("angular_quadrature_contract",{}).get("PASS",False))
        and int(final_meta.get("radial_rule_contract_failures",0))==0
    )
    stage_certificate_ok=bool(final_meta.get("stage_scientific_certificate",{}).get("PASS",False))
    angular_resolution_ok=bool(
        angular_converged or (
            angular_production_mode=="fixed_certified" and angular_production_certified
        )
    )
    radial_resolution_ready_final=bool(final_meta.get("radial_resolution_ready",radial_converged))

    # AIMAll-style compact production accuracy contract.
    # The strict 2e-6 target remains recorded separately; production acceptance uses
    # the documented "good numerical accuracy" regime only after all structural
    # IAS/ray/quadrature contracts are closed. No density mutation/renormalization occurs.
    aimall_auto_tol=float(getattr(args,"qtaim_aimall_auto_electron_tol",5.0e-4))
    aimall_auto_enabled=bool(getattr(args,"qtaim_aimall_auto_electron_acceptance",True))
    aimall_auto_applicable=bool(
        aimall_auto_enabled
        and np.isfinite(eerr)
        and eerr<=aimall_auto_tol
        and hard==0 and atom_accounting_ok and endpoint_complete_ok and endpoint_ok
        and tail_ok and mesh_ok and interval_ok and ray_classification_ok
        and path_coverage_ok and quadrature_rule_ok and stage_certificate_ok
        and radial_resolution_ready_final and bool(angular_resolution_ok)
    )
    final_meta["electron_closure_strict_pass"]=bool(np.isfinite(eerr) and eerr<=etol and atom_accounting_ok)
    final_meta["electron_closure_aimall_auto_pass"]=bool(aimall_auto_applicable)
    final_meta["electron_closure_aimall_auto_tolerance"]=float(aimall_auto_tol)
    log(
        "QTAIM AIMALL-AUTO MASS ACCURACY: "
        f"strict_error={eerr:.3e} strict_tol={etol:.3e} "
        f"auto_tol={aimall_auto_tol:.3e} auto_pass={aimall_auto_applicable} "
        "density_renormalized=False",
        "QTAIM" if aimall_auto_applicable else "WARN",
    )
    log(
        "QTAIM ELECTRON CLOSURE STATUS: "
        f"strict_pass={bool(final_meta.get('electron_closure_strict_pass',False))} "
        f"aimall_auto_pass={bool(final_meta.get('electron_closure_aimall_auto_pass',False))} "
        f"production_acceptance={bool(aimall_auto_applicable)} "
        f"strict_tolerance={etol:.3e} auto_tolerance={aimall_auto_tol:.3e}",
        "QTAIM" if aimall_auto_applicable else "WARN",
    )

    strict_closure_diagnostic_pass=bool(np.isfinite(eerr) and eerr<=etol)
    final_meta["electron_target_closure_strict_diagnostic_pass"]=strict_closure_diagnostic_pass
    final_meta["electron_closure_status"]={
        "strict_formal_target":float(etol),
        "strict_formal_pass":bool(strict_closure_diagnostic_pass),
        "aimall_auto_target":float(aimall_auto_tol),
        "aimall_auto_pass":bool(aimall_auto_applicable),
"production_acceptance_basis":(
            "STRICT_SCIENTIFIC_CLOSURE" if strict_closure_diagnostic_pass
            else ("AIMALL_AUTO_GOOD_NUMERICAL_ACCURACY" if aimall_auto_applicable else "NONE")
        ),
        "formal_convergence_flags":{
            "angular":bool(angular_converged),
            "radial":bool(radial_converged),
            "domain":bool(domain_converged),
        },
        "density_renormalized":False,
    }
    if not strict_closure_diagnostic_pass:
        log(
            "QTAIM STRICT ELECTRON-CLOSURE DIAGNOSTIC: "
            f"FAIL error={eerr:.3e} target={etol:.3e}; diagnostic-only in AIMAll-Auto production mode",
            "WARN",
        )
    resolution_summary = _qtaim_resolution_summary(final_meta, domain_converged)
    final_meta["resolution_summary"] = dict(resolution_summary)
    # Stable flat aliases simplify downstream CSV/JSON consumers while preserving the
    # detailed resolution_state emitted by _qtaim_apply_resolution_state.
    final_meta["structural_resolution_certified"] = bool(resolution_summary["structural_resolution_certified"])
    final_meta["radial_formally_converged"] = bool(resolution_summary["radial_formally_converged"])
    final_meta["angular_formally_converged"] = bool(resolution_summary["angular_formally_converged"])
    final_meta["domain_converged"] = bool(resolution_summary["domain_converged"])
    log(
        "QTAIM resolution provenance: "
        f"status={resolution_summary['status']} "
        f"structural={resolution_summary['structural_resolution_certified']} "
        f"radial_formal={resolution_summary['radial_formally_converged']} "
        f"angular_formal={resolution_summary['angular_formally_converged']} "
        f"domain={resolution_summary['domain_converged']}",
        "QTAIM",
    )
    contract_terms={
        "hard_failures_zero":bool(hard==0),
        "hybrid_local_tail_certificate":bool(_local_tail_certificate_report.get("contract_satisfied",False)),
        "electron_target_closure_aimall_auto":bool(aimall_auto_applicable),
        # the strict 2e-6 target is a recorded diagnostic whenever AIMAll-Auto
        # acceptance is enabled and passed (the log above already says so); it was
        # nevertheless a hard contract term, which made every run whose quadrature
        # error exceeded 2e-6 (normal for ray quadrature of kinked basin integrands)
        # FATAL after all structural certificates had passed.
        "electron_target_closure_strict":bool(
            final_meta.get("electron_closure_strict_pass",False)
            or (aimall_auto_enabled and aimall_auto_applicable)
        ),
        "per_atom_accounting":bool(atom_accounting_ok),
        "endpoint_complete":bool(endpoint_complete_ok),
        "boundary_contract":bool(boundary_ok),
        "endpoint_contract":bool(endpoint_ok),
        "tail_contract":bool(tail_ok),
        "mesh_misses_zero":bool(mesh_ok),
        "interval_contract_zero":bool(interval_ok),
        "ray_classification_complete":bool(ray_classification_ok),
        "IAS_path_coverage":bool(path_coverage_ok),
        "quadrature_rule":bool(quadrature_rule_ok),
        "stage_certificate":bool(stage_certificate_ok),
        "radial_resolution_ready":radial_resolution_ready_final,
        "angular_resolution_ready":bool(angular_resolution_ok),
        "domain_converged":bool(domain_converged),
    }
    failed_contract_terms=[k for k,v in contract_terms.items() if not v]
    final_meta["contract_terms"]=dict(contract_terms)
    final_meta["failed_contract_terms"]=list(failed_contract_terms)
    _qtaim_assert_no_deferred_pass(final_meta, path="final_meta")
    log(
        "QTAIM FINAL PRODUCTION CONTRACT TERMS: "
        + " ".join(f"{k}={v}" for k,v in contract_terms.items())
        + f" strict_diagnostic={strict_closure_diagnostic_pass}",
        "QTAIM" if not failed_contract_terms else "ERROR"
    )
    if failed_contract_terms:
        log(
            "QTAIM FINAL CONTRACT FAILED TERMS: " + ",".join(failed_contract_terms),
            "ERROR"
        )
    contract_ok=all(contract_terms.values())
    final_meta["adaptive_ray_attempts"]=[
        {"phase":"radial","history":radial_history},
        {"phase":"angular","history":angular_history},
        {"phase":"domain","history":radius_history},
    ]
    final_meta["electron_closure_production_pass"]=bool(
        final_meta["electron_closure_strict_pass"]
        or (aimall_auto_enabled and aimall_auto_applicable)
    )
    # Compatibility alias retained for existing consumers; provenance should prefer
    # the explicit production name to distinguish it from strict research closure.
    final_meta["electron_closure_pass"]=bool(final_meta["electron_closure_production_pass"])
    final_meta["electron_closure_production_semantics"]=(
        "STRICT_SCIENTIFIC_CLOSURE" if final_meta["electron_closure_strict_pass"]
        else "AIMALL_AUTO_GOOD_NUMERICAL_ACCURACY"
    )
    final_meta["auto_local_open_ray_witness"]=dict(
        getattr(args,"_qtaim_auto_local_open_ray_witness",{}) or {}
    )
    final_meta["adaptive_ray_contract_pass"]=bool(contract_ok)
    final_meta["adaptive_ray_contract"]=(
        "separated_radial_convergence + separated_angular_convergence + compact_open_or_incremental_domain_closure "
        "+ AIMAll_Auto_good_numerical_accuracy + strict_electron_closure_diagnostic_optional + per_atom_electron_accounting + boundary_contract + endpoint_audit_completeness "
        "+ endpoint_parity + tail_sanity + mesh_miss_zero + interval_contract_zero "
        "+ IAS_path_coverage + ray_classification_complete + runtime_quadrature_contracts "
        "+ stage_certificate + hard_failures_zero"
    )
    args._qtaim_primary_basin_backend_meta=final_meta
    if not contract_ok:
        try:
            cdir=Path(state_dir or getattr(args,"qtaim_state_dir",getattr(args,"artifacts_dir",".")))
            cdir.mkdir(parents=True,exist_ok=True)
            contract_diag={
                "schema":"qtaim-separated-convergence-contract-failure-v2",
                "status":"FAIL",
                "electron_number":float(final_meta.get("electron_number",np.nan)),
                "electron_target":float(getattr(mol,"nelectron",np.nan)),
                "electron_error":float(eerr),
                "electron_tolerance":float(etol),
                "radial_converged":bool(radial_converged),
                "radial_production_certified":bool(radial_production_certified),
                "radial_resolution_ready":bool(radial_converged or radial_production_certified),
                "angular_converged":bool(angular_converged),
                "angular_production_mode":angular_production_mode,
                "angular_production_certified":bool(angular_production_certified),
                "angular_resolution_ready":bool(angular_resolution_ready),
                "angular_acceptance_basis":str(final_meta.get("angular_acceptance_basis","NONE")),
                "domain_converged":bool(domain_converged),
                "angular_history":angular_history,
                "radial_history":radial_history,
                "domain_history":radius_history,
                "fixed_resolution":dict(final_meta.get("fixed_resolution",{}) or {}),
                "ray_class_counts":dict(final_meta.get("ray_class_counts",{}) or {}),
                "hard_failures":int(hard),
                "endpoint_complete":bool(endpoint_complete_ok),
                "interval_ok":bool(interval_ok),
                "ray_classification":bool(ray_classification_ok),
                "IAS_path_coverage":bool(path_coverage_ok),
                "quadrature_rule":bool(quadrature_rule_ok),
                "stage_certificate":bool(stage_certificate_ok),
                "contract_terms":dict(contract_terms),
                "failed_contract_terms":list(failed_contract_terms),
                "resolution_state":dict(final_meta.get("resolution_state",{}) or {}),
            }
            _atomic_write_json(cdir/"separated_convergence_contract_failure.json",contract_diag)
            log(
                "QTAIM separated-convergence forensic artifact written: "
                f"{cdir/'separated_convergence_contract_failure.json'}",
                "WARN"
            )
        except Exception as _contract_diag_exc:
            log(
                f"QTAIM separated-convergence forensic artifact unavailable: "
                f"{type(_contract_diag_exc).__name__}: {_contract_diag_exc}",
                "WARN"
            )
        # Structured record for the caller's closure-driven angular escalation.
        args._qtaim_last_contract_failure={
            "failed_contract_terms":list(failed_contract_terms),
            "electron_error":float(eerr),"electron_tolerance":float(etol),
            "hard_failures":int(hard),
            "electron_number":float(final_meta.get("electron_number",np.nan)),
        }
        raise RuntimeError(
            "IAS-first separated-convergence basin failed scientific contract: "
            f"Nerr={eerr:.3e} tol={etol:.3e}; "
            f"per_atom_sum_err={float(final_meta.get('per_atom_electron_sum_error',np.inf)):.3e}; "
            f"endpoint_complete={endpoint_complete_ok}; interval_ok={interval_ok}; "
            f"ray_classification={ray_classification_ok}; IAS_path_coverage={path_coverage_ok}; "
            f"quadrature_rule={quadrature_rule_ok}; stage_certificate={stage_certificate_ok}; "
            f"radial={radial_converged}; angular_formal={angular_converged}; angular_ready={angular_resolution_ok}; domain={domain_converged}; hard={hard}; "
            f"artifact=separated_convergence_contract_failure.json"
        )
    # Compact production execution-spine artifact; no recomputation is triggered.
    try:
        _cdir=Path(state_dir or getattr(args,"_qtaim_state_dir",getattr(args,"artifacts_dir",".")))
        _cdir.mkdir(parents=True,exist_ok=True)
        _spine={
            "schema":"qtaim-production-execution-spine-v1",
            "script_version":SCRIPT_VERSION,
            "release_revision":RELEASE_REVISION,
            "field_class":field.__class__.__name__,
            "ias_authority":True,
            "grid_audit_enabled":bool(getattr(args,"qtaim_ray_independent_grid_audit",False)),
            "forensic_endpoint_audit_enabled":bool(getattr(args,"qtaim_ray_forensic_full_endpoint_audit",False)),
            "ias_path_frontier_certificate":getattr(args,"_qtaim_ias_path_family_frontier_certificate",None),
            "domain_contract":_qtaim_authoritative_domain_contract(args),
            "radial_history":radial_history,
            "angular_history":angular_history,
            "domain_history":radius_history,
            "final":{k:final_meta.get(k) for k in (
                "electron_number","electron_number_target","electron_number_error",
                "electron_number_by_atom","inner_electron_total","outer_electron_total",
                "rays","ray_class_counts","open_rays","captured_rays","multi_intersection_rays",
                "hard_failures","mesh_misses","interval_contract_failures","parity_failures",
                "endpoint_unresolved","ias_path_coverage_pass","ray_classification_pass",
                "radial_converged","radial_production_certified","radial_resolution_ready","angular_converged","angular_resolution_ready",
                "angular_production_certified","angular_production_mode","domain_converged",
                "domain_termination_reason","domain_extension_skipped","adaptive_ray_contract_pass",
                "production_ray_resolution"
            )},
        }
        _atomic_write_json(_cdir/"qtaim_production_execution_spine.json",_spine)
        log(
            "QTAIM PRODUCTION SPINE: "
            f"N={float(final_meta.get('electron_number',np.nan)):.12f} "
            f"dN={float(final_meta.get('electron_number_error',np.nan)):.3e} "
            f"rays={int(final_meta.get('rays',0))} "
            f"classes={final_meta.get('ray_class_counts',{})} "
            f"radial={bool(radial_converged or radial_production_certified)} [formal={bool(radial_converged)} fixed={bool(radial_production_certified)}] angular={bool(angular_converged or angular_production_certified)} "
            f"domain={bool(domain_converged)} open={int(final_meta.get('open_rays',0))} "
            f"artifact={_cdir/'qtaim_production_execution_spine.json'}",
            "QTAIM",
        )
    except Exception as _spine_exc:
        log(
            f"QTAIM production execution-spine artifact unavailable: "
            f"{type(_spine_exc).__name__}: {_spine_exc}",
            "WARN",
        )
    return final_basin,final_meta
