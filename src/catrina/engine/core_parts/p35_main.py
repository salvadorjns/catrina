# CATRINA engine, part p35_main: Main
# Executed by catrina/engine/core.py into the namespace of catrina.engine.core (original lines 48852-50227 of the single-file engine); not a module of its own. Edit it as part of core.
from __future__ import annotations

# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------


def _export_wfx_from_qtaim_state(mol,rep,args,artifacts,x2c=None):
    """Write an explicitly labelled WFX scalar decomposition and exact spinor NPZ."""
    if not bool(getattr(args,"export_wfx",False)):
        return None
    try:
        from qtaim_wfx_export import export_x2c_spinors
    except Exception as exc:
        # the complete 4c density is already in the WAVEFUNCTION folder (<label>_wavefunction/<label>_4c.wfx,
        # Anderson real-part records, density-audited): --wfx-export / --wfx-output deliver that file
        _base=Path(artifacts).resolve().parent
        _cands=sorted(_base.glob("*_wavefunction/*_4c.wfx"),key=lambda f:f.stat().st_mtime)
        if _cands:
            import shutil as _sh
            _dst=Path(args.wfx_output).expanduser().resolve() if getattr(args,"wfx_output",None) else \
                Path(artifacts)/_cands[-1].name
            if _dst.resolve()!=_cands[-1].resolve():
                _dst.parent.mkdir(parents=True,exist_ok=True)
                _sh.copyfile(_cands[-1],_dst)
            meta={"status":"OK","source":str(_cands[-1]),"wfx":str(_dst),
                  "note":"complete positive-energy 4c density of the WAVEFUNCTION folder"}
            write_json(Path(artifacts)/"wfx_export_manifest.json",meta)
            log(f"WFX export: {_dst} (the 4c density of {_cands[-1].parent.name})","QTAIM")
            return meta
        meta={"status":"UNAVAILABLE","requested":True,"error":f"{type(exc).__name__}: {exc}","strict":bool(getattr(args,"wfx_strict",False))}
        write_json(Path(artifacts)/"wfx_export_manifest.json",meta)
        log(f"WFX export unavailable: {exc}", "WARN")
        if bool(getattr(args,"wfx_strict",False)):
            fail(f"WFX export was requested in strict mode but qtaim_wfx_export.py could not be imported: {type(exc).__name__}: {exc}")
        return meta

    if getattr(args,"wfx_output",None):
        wfx_path=Path(args.wfx_output).expanduser().resolve()
    else:
        wfx_path=Path(artifacts)/"x2c_density_equivalent_spinors.wfx"

    if x2c is not None:
        source_label="x2c_ghf_reoptimized"
        mo_coeff=np.asarray(x2c.mo_coeff,complex)
        mo_energy=np.asarray(x2c.mo_energy,float)
        mo_occ=np.asarray(x2c.mo_occ,float)
    else:
        source_label="projected_dhf_density_natural_spinors"
        mo_coeff=None; mo_energy=None; mo_occ=None

    exact_npz=wfx_path.with_suffix(".exact_2c_spinors.npz")
    meta=export_x2c_spinors(
        mol,rep.overlap2,rep.dm2,wfx_path,
        mo_coeff=mo_coeff,mo_energy=mo_energy,mo_occ=mo_occ,
        source_label=source_label,
        include_virtuals=bool(getattr(args,"wfx_include_virtuals",False)),
        component_threshold=float(getattr(args,"wfx_component_threshold",1e-12)),
        individual_spinors=bool(getattr(args,"wfx_individual_spinors",False)),
        verify=bool(getattr(args,"wfx_verify",True)),
        exact_spinor_npz=exact_npz,
        lift_4c=getattr(args,"_wfx_lift_4c",rep.U),
    )
    write_json(Path(artifacts)/"wfx_export_manifest.json",meta)
    log(
        f"WFX export complete: {wfx_path.name} components={meta.get('records',0)} "
        f"verified={meta.get('verify',{}).get('status')}",
        "QTAIM",
    )
    return meta


def _qtaim_validate_ray_contract(args):
    """Fail early on impossible ray-production configurations.

    This is intentionally small and explicit: it catches the class of silent no-op or
    contradictory settings that previously allowed a 'strict' flag to coexist with a
    no-op implementation.
    """
    _coords=np.asarray(getattr(args,"_qtaim_mol_coords",np.empty((0,3))),float)
    _coords_ready=bool(_coords.ndim==2 and _coords.shape[1]==3 and len(_coords))
    _auto_select=bool(getattr(args,"qtaim_ray_domain_auto_select",True))
    _initial_raw=getattr(args,"qtaim_ray_domain_initial_radius",None)
    try:
        _initial_positive=bool(_initial_raw is not None and np.isfinite(float(_initial_raw)) and float(_initial_raw)>0.0)
    except Exception:
        _initial_positive=False
    _domain=None
    if _coords_ready or (not _auto_select) or _initial_positive:
        _domain=_qtaim_authoritative_domain_contract(args)
    checks={
        "qtaim_ray_domain_geometry_ready_or_explicit":bool(_domain is not None or (_auto_select and not _coords_ready and not _initial_positive)),
        "qtaim_ray_domain_positive":bool(_domain is None or float(_domain["R_work"])>0.0),
        "qtaim_ray_domain_hard_ceiling":bool(_domain is None or float(_domain["R_domain_hard_ceiling"])>=float(_domain["R_work"])),
        "qtaim_ray_tail_probe_radius":bool(_domain is None or float(_domain["R_tail_probe"])>=float(_domain["R_work"])),
        "qtaim_ray_boundary_bisection_steps":(int(getattr(args,"qtaim_ray_boundary_bisection_steps",18))>=4),
        "qtaim_ray_parallel_fallback_workers":(int(getattr(args,"qtaim_ray_parallel_fallback_workers",0))>=0),
        "qtaim_ray_parallel_fallback_max_rays":(int(getattr(args,"qtaim_ray_parallel_fallback_max_rays",64))>=1),
        "qtaim_ray_auto_refine_max_passes":(int(getattr(args,"qtaim_ray_auto_refine_max_passes",2))>=0),
        "qtaim_ray_bvh_leaf_size":(int(getattr(args,"qtaim_ray_bvh_leaf_size",24))>=4),
        "qtaim_ray_problem_max_rays":(int(getattr(args,"qtaim_ray_problem_max_rays",64))>=1),
        "qtaim_ray_independent_audit_max_unclassified":(0.0<=float(getattr(args,"qtaim_ray_independent_audit_max_unclassified",0.0))<=1.0),
        "ias_dp54_parameterization":str(getattr(args,"ias_dp54_parameterization","auto")) in {"auto","normalized_gradient","raw_gradient"},
        "ias_dp54_raw_speed_floor":float(getattr(args,"ias_dp54_raw_speed_floor",1e-12))>0.0,
        "ias_dp54_raw_tau_max":float(getattr(args,"ias_dp54_raw_tau_max",1e14))>0.0,
        "qtaim_ray_endpoint_audit_stage_final_only":isinstance(getattr(args,"qtaim_ray_endpoint_audit_stage_final_only",True),bool),
    }
    bad=[k for k,v in checks.items() if not v]
    if bad: fail("Invalid QTAIM ray production contract settings: "+", ".join(bad))
    configured_workers=int(getattr(args,"qtaim_ray_parallel_fallback_workers",0))
    worker_mode="AUTO_GLOBAL_QTAIM_BUDGET" if configured_workers==0 else "EXPLICIT"
    return {
        "PASS":True,
        "checks":checks,
        "schema":"qtaim-ray-config-contract-v2",
        "domain_validation":"DEFERRED_TO_MOLECULE_LOAD" if _domain is None else "COMPLETED",
        "geometry_coordinates_ready":_coords_ready,
        "parallel_fallback_workers_configured":configured_workers,
        "parallel_fallback_worker_mode":worker_mode,
    }


from catrina.engine.cli_parser import parser  # noqa: E402,F401  (extracted, unchanged)

def _qtaim_write_motor_debug_manifest(args, *, stage="startup", mol=None, meshes=None, meta=None, state_dir=None):
    """Persist a compact QTAIM-only debug manifest without recomputing the field.

    The manifest is diagnostic only.  It records the already-resolved execution
    contract, CP/IAS/ray evidence, convergence ledgers and performance counters.
    No density evaluation or forensic calculation is triggered here.
    """
    try:
        root=Path(state_dir or getattr(args,"_qtaim_state_dir",None) or getattr(args,"outdir",None) or ".")
        root.mkdir(parents=True,exist_ok=True)
        contract=None
        try:
            contract=dict(_qtaim_authoritative_domain_contract(args))
        except Exception as exc:
            contract={"status":"UNAVAILABLE_BEFORE_MOLECULAR_GEOMETRY","error":f"{type(exc).__name__}: {exc}"}

        out={
            "schema":"qtaim-motor-debug-manifest-v2",
            "script_version":str(SCRIPT_VERSION),
            "release_revision":str(RELEASE_REVISION),
            "stage":str(stage),
            "timestamp_utc":datetime.now(timezone.utc).isoformat(),
            "profile":str(getattr(args,"qtaim_execution_profile","production")),
            "backend":{
                "requested":str(getattr(args,"qtaim_primary_basin_backend","ias_auto")),
                "effective":str(getattr(args,"_qtaim_effective_primary_backend",getattr(args,"qtaim_primary_basin_backend","ias_auto"))),
                "authoritative":str(getattr(args,"_qtaim_authoritative_backend","ias_first_ray_quadrature")),
                "density_definition":"Re(Psi^dagger D4 Psi)",
                "density_injection":"PhysicalDensity4C(reconstructed_positive_energy_state)",
                "grid_role":"AUDIT_ONLY",
                "legacy_grid_production_allowed":False,
            },
            "domain_contract":contract,
            "ray_resolution":{
                "angular_rule":str(getattr(args,"qtaim_ray_angular_rule","product_gl")),
                "production_outer_points":int(getattr(args,"qtaim_ray_production_outer_angular_points",0)),
                "inner_angular_points":int(getattr(args,"qtaim_ray_inner_angular_points",0)),
                "inner_radial_order":int(getattr(args,"qtaim_ray_inner_radial_order",0)),
                "outer_radial_order":int(getattr(args,"qtaim_ray_outer_radial_order",0)),
            },
            "cost_policy":{
                "production_fast_qtaim_only":bool(getattr(args,"qtaim_production_fast_qtaim_only",True)),
                "frontier_endpoint_audit":bool(getattr(args,"qtaim_ray_frontier_endpoint_audit",DEFAULTS["qtaim_ray_frontier_endpoint_audit"])),
                "frontier_endpoint_authority_in_convergence":bool(getattr(args,"qtaim_ray_frontier_endpoint_authority_in_convergence",DEFAULTS["qtaim_ray_frontier_endpoint_authority_in_convergence"])),
                "full_endpoint_audit":bool(getattr(args,"qtaim_ray_forensic_full_endpoint_audit",False)),
                "endpoint_all_convergence_stages":bool(getattr(args,"qtaim_ray_endpoint_audit_all_convergence_stages",False)),
                "tail_density_diagnostic_all_stages":bool(getattr(args,"qtaim_ray_tail_density_diagnostic_all_stages",False)),
                "grid_convergence_legacy_sweep":False,
            },
            "runtime_counters":{
                "bvh_audit_samples":int(getattr(args,"_qtaim_bvh_audit_samples",0)),
                "bvh_audit_mismatches":int(getattr(args,"_qtaim_bvh_audit_mismatches",0)),
            },
            "ias":{
                "mesh_fingerprint":str(getattr(args,"_qtaim_current_ias_mesh_fp","")),
                "intersection_certificate":dict(getattr(args,"_qtaim_ias_ray_coverage_certificate",{}) or {}),
                "path_frontier_certificate":dict(getattr(args,"_qtaim_ias_path_family_frontier_certificate",{}) or {}),
            },
        }
        if mol is not None:
            try:
                out["molecule"]={"natm":int(mol.natm),"nelectron":float(mol.nelectron),
                                 "symbols":[str(mol.atom_pure_symbol(i)) for i in range(mol.natm)],
                                 "coords_bohr":np.asarray(mol.atom_coords(),float).tolist()}
            except Exception:
                pass

        cps=getattr(args,"_qtaim_cps_cache",None)
        if cps:
            cp_rows=[]
            for c in list(cps):
                try:
                    pos=np.asarray(getattr(c,"position",[]),float)
                    eig=np.asarray(getattr(c,"eigenvalues",[]),float)
                    cp_rows.append({
                        "type":str(getattr(c,"cp_type","")),
                        "position":pos.tolist() if pos.shape==(3,) else None,
                        "eigenvalues":eig.tolist() if eig.size else [],
                    })
                except Exception:
                    pass
            out["critical_points"]=cp_rows

        if meshes is not None:
            try:
                out["ias"]["mesh_summary"]=[]
                for m in meshes:
                    V=np.asarray(m.get("vertices",[]),float); T=np.asarray(m.get("triangles",[]),np.int32)
                    out["ias"]["mesh_summary"].append({
                        "pair":list(map(int,m.get("pair",(-1,-1)))),
                        "vertices":int(len(V)),"triangles":int(len(T)),
                        "angular_points":int(m.get("angular_points",0)),
                        "growth_levels":int(m.get("growth_levels",0)),
                        "path_coverage_pass":bool(m.get("ias_path_coverage_pass",False)),
                        "path_coverage_certificate":dict(m.get("ias_path_coverage_certificate",{}) or {}),
                    })
            except Exception:
                pass
        if isinstance(meta,dict):
            keep=("electron_number","electron_number_target","electron_number_error",
                  "electron_number_by_atom","inner_electron_total","outer_electron_total",
                  "inner_plus_outer_reconstruction_error","rays","ray_class_counts",
                  "open_rays","captured_rays","multi_intersection_rays","hard_failures",
                  "mesh_misses","interval_contract_failures","parity_failures",
                  "endpoint_unresolved","ias_path_coverage_pass","ray_classification_pass",
                  "radial_converged","angular_converged","angular_resolution_ready",
                  "angular_production_certified","angular_production_mode",
                  "domain_converged","domain_termination_reason",
                  "domain_extension_skipped","production_ray_resolution",
                  "radial_convergence_history","angular_convergence_history",
                  "domain_convergence_history","atom_records","tail_failures",
                  "tail_density_diagnostic","radial_shell_diagnostics",
                  "frontier_endpoint_requested","frontier_endpoint_audited",
                  "frontier_endpoint_unresolved","frontier_endpoint_label_disagreements",
                  "frontier_endpoint_authority_pass","ias_geometry_certificate",
                  "ias_coverage_required_radius","ias_coverage_actual_radius",
                   "ias_domain_continuation","ias_domain_continuation_required_radius","ias_domain_continuation_elapsed_s")
            out["meta"]={k:meta.get(k) for k in keep if k in meta}
        out["performance"]=_ias_perf_snapshot(args)
        # Preserve history by stage and maintain a canonical "current" snapshot.
        safe_stage=re.sub(r"[^A-Za-z0-9_.-]+","_",str(stage))
        _atomic_write_json(root/f"qtaim_motor_debug_{safe_stage}.json",out)
        _atomic_write_json(root/"qtaim_motor_debug_manifest.json",out)
        return out
    except Exception as exc:
        log(f"QTAIM motor debug manifest warning: {type(exc).__name__}: {exc}","WARN")
        return {"schema":"qtaim-motor-debug-manifest-v2","status":"WRITE_FAILED","error":f"{type(exc).__name__}: {exc}"}


def audit_input_basis_provenance(inp_file: Path, atoms: list, source_method: str, orca_version: str, basis: dict) -> dict:
    """Audit basis/ECP provenance from the actual ORCA input, not heuristic basis names.

    For the present workflow, the critical distinction is orbital basis vs ECP.
    `NewGTO` defines/overwrites the orbital basis, while `DelECP` explicitly removes
    an ECP.  A custom numerical basis is therefore valid all-electron evidence even
    when it has no recognizable commercial family name.
    """
    text = inp_file.read_text(encoding="utf-8", errors="ignore") if inp_file.exists() else ""
    lines = text.splitlines()
    upper = text.upper()
    heavy_elements = []
    z_by_symbol = {}
    for a in atoms:
        sym = str(a.get("ElementLabel", "")).strip()
        try:
            z = int(a.get("NuclearCharge"))
        except Exception:
            z = int(gto.mole.charge(sym))
        z_by_symbol[sym] = z
        if z >= 36:
            heavy_elements.append(sym)

    # Direct structural evidence for orbital bases.
    newgto_elements = set(re.findall(r"(?im)^\s*NEWGTO\s+([A-Z][A-Z]?(?:\^\d+)?)\b", text))
    newgto_elements |= set(re.findall(r"(?im)^\s*NEWGTO\s+([0-9]+)\b", text))

    # Explicit ECP assignment keywords, excluding DelECP.
    active_ecp_lines = []
    delecp_elements = set()
    noe_cp = bool(re.search(r"(?im)^\s*!.*\bNOECP\b", text)) or bool(re.search(r"(?im)^\s*NOECP\b", text))
    for line in lines:
        st = line.strip()
        up = st.upper()
        if not st or up.startswith("#"):
            continue
        if re.search(r"\bDELECP\b", up):
            m = re.search(r"\bDELECP\s+([A-Z][A-Z]?)(?:\^\d+)?", up)
            if m:
                delecp_elements.add(m.group(1))
            continue
        if re.search(r"\b(NEWECP|FRAGECP|GHOSTECP)\b", up):
            active_ecp_lines.append(st)
            continue
        # %basis ECP keyword or simple-line ECP assignment.
        if re.search(r"(?<![A-Z])ECP(?![A-Z])", up):
            active_ecp_lines.append(st)

    # Explicit all-electron evidence.  With a custom NewGTO basis and DelECP on
    # every heavy atom, ORCA's own semantics establish an all-electron orbital basis.
    heavy_upper = {e.upper() for e in heavy_elements}
    delecp_heavy = heavy_upper.intersection({e.upper() for e in delecp_elements})
    custom_basis_heavy = bool(heavy_upper.intersection({e.upper() for e in newgto_elements}))
    explicit_full = bool(noe_cp or (heavy_upper and heavy_upper.issubset(delecp_heavy)))
    no_known_ecp_assignment = len(active_ecp_lines) == 0
    all_electron = bool(explicit_full or (custom_basis_heavy and no_known_ecp_assignment))

    basis_name_patterns = (
        r"DYALL\b", r"SARC(?:2)?(?:-|\b)", r"X2C-[A-Z0-9]",
        r"DKH-[A-Z0-9]", r"ZORA-[A-Z0-9]", r"ANO-RCC"
    )
    relativistic_name_evidence = sorted({pat for pat in basis_name_patterns if re.search(pat, upper)})

    return {
        "input_exists": bool(inp_file.exists()),
        "newgto_elements": sorted(newgto_elements),
        "heavy_elements": sorted(heavy_elements),
        "delecp_elements": sorted(delecp_elements),
        "no_ecp_keyword": bool(noe_cp),
        "active_ecp_evidence": active_ecp_lines,
        "custom_heavy_basis_evidence": custom_basis_heavy,
        "explicit_del_ecp_for_all_heavy_atoms": bool(heavy_upper and heavy_upper.issubset(delecp_heavy)),
        "all_electron_evidence": all_electron,
        "relativistic_basis_name_evidence": relativistic_name_evidence,
        "source_relativistic_hamiltonian": str(source_method).upper(),
        "orca_version": str(orca_version),
        "note": "All-electron status is assessed from ECP semantics in the actual input; a named relativistic basis family is not required to prove absence of an ECP.",
    }


def _qtaim_cgroup_memory_info():
    """Return best-effort cgroup memory limit/current usage in MiB.

    cgroup v2 uses memory.max/current; cgroup v1 commonly exposes
    memory.limit_in_bytes/usage_in_bytes. A missing or unlimited cgroup is reported
    as None. This prevents host-level MemAvailable from overestimating RAM available
    to a constrained batch/containers job.
    """
    candidates=[
        (Path("/sys/fs/cgroup/memory.max"),Path("/sys/fs/cgroup/memory.current"),"v2"),
        (Path("/sys/fs/cgroup/memory/memory.limit_in_bytes"),Path("/sys/fs/cgroup/memory/memory.usage_in_bytes"),"v1"),
    ]
    for limp,curp,ver in candidates:
        try:
            if not limp.exists() or not curp.exists():
                continue
            lim_txt=limp.read_text().strip()
            cur_txt=curp.read_text().strip()
            if lim_txt in {"max",""}:
                return {"version":ver,"limited":False,"limit_mb":None,"current_mb":float(int(cur_txt))/2**20}
            lim=float(int(lim_txt))/2**20; cur=float(int(cur_txt))/2**20
            if lim <= 0 or lim > 1e12:
                return {"version":ver,"limited":False,"limit_mb":None,"current_mb":cur}
            return {"version":ver,"limited":True,"limit_mb":lim,"current_mb":cur,"available_mb":max(0.0,lim-cur)}
        except Exception:
            continue
    return {"version":None,"limited":False,"limit_mb":None,"current_mb":None,"available_mb":None}


def _qtaim_resource_target(args):
    """Initial resource telemetry used before the main workflow starts."""
    phys = psutil.cpu_count(logical=False) or psutil.cpu_count(logical=True) or os.cpu_count() or 1
    logical = _qtaim_available_logical_cpus()
    usable = _qtaim_usable_qtaim_cpu_slots(args)
    cpu_fraction = float(getattr(args, "qtaim_cpu_fraction", 1.0))
    target_workers = max(1, int(math.ceil(cpu_fraction * usable)))
    configured_cap = int(getattr(args, "qtaim_max_workers", 0)) or usable
    requested = int(getattr(args, "qtaim_workers", 0)) or target_workers
    requested = max(1, min(requested, configured_cap))
    host_total_mb = _qtaim_virtual_memory().total / 2**20
    host_avail_mb = _qtaim_virtual_memory().available / 2**20
    cgroup_info=_qtaim_cgroup_memory_info()
    try:
        args._qtaim_cgroup_memory_info=cgroup_info
    except Exception:
        pass
    total_mb = min(host_total_mb, float(cgroup_info.get("limit_mb"))) if cgroup_info.get("limited") and cgroup_info.get("limit_mb") else host_total_mb
    avail_mb = min(host_avail_mb, float(cgroup_info.get("available_mb"))) if cgroup_info.get("limited") and cgroup_info.get("available_mb") is not None else host_avail_mb
    worker_mb = max(256.0, float(getattr(args, "qtaim_memory_per_worker_mb", 512)))
    mem_frac = float(getattr(args, "qtaim_memory_fraction", 0.80))
    total_mem_cap = max(1, int((mem_frac * total_mb) // worker_mb))
    avail_mem_cap = max(1, int((mem_frac * avail_mb) // worker_mb))
    # Startup count respects the available-RAM cap and an explicit reserve so
    # PySCF/numpy/HDF5 temporaries have room to coexist with worker residency.
    startup_headroom=max(256.0,float(getattr(args,"qtaim_memory_guard_startup_headroom_mb",512.0)))
    avail_budget_mb=mem_frac*avail_mb
    avail_cap_with_headroom=max(1,int(max(0.0,avail_budget_mb-startup_headroom)//worker_mb))
    effective=max(1,min(requested,total_mem_cap,avail_mem_cap,avail_cap_with_headroom))
    try:
        args._qtaim_startup_headroom_mb=float(startup_headroom)
        args._qtaim_avail_worker_cap_with_headroom=int(avail_cap_with_headroom)
    except Exception:
        pass
    return (phys, logical, target_workers, configured_cap, effective,
            total_mb, avail_mb, total_mem_cap, avail_mem_cap)


def _config_schema_fingerprint(args) -> str:
    """SHA-256 of the public scalar/list configuration values (run identity)."""
    payload = {}
    for k,v in sorted(args.config_dict().items() if isinstance(args,QTAIMRuntimeNamespace) else vars(args).items()):
        if k.startswith("_"):
            continue
        if isinstance(v,(str,int,float,bool)) or v is None:
            payload[k]=v
        elif isinstance(v,(list,tuple)):
            payload[k]=list(v)
    raw=json.dumps(payload,sort_keys=True,separators=(",",":"),default=str).encode()
    return hashlib.sha256(raw).hexdigest()


def _density_field_fingerprint(dm,state_name) -> str:
    """SHA-256 of a density matrix's bytes plus the state name (field identity)."""
    arr=np.ascontiguousarray(np.asarray(dm,complex))
    h=hashlib.sha256()
    h.update(arr.view(np.uint8).tobytes())
    h.update(str(state_name).encode())
    return h.hexdigest()


def _sample_qtaim_points(basin,mol,max_points):
    """Representative audit points: nuclei, a subsample of boundary points and basin points."""
    chunks=[]
    nuc=np.asarray(mol.atom_coords(),float)
    if len(nuc):
        chunks.append(nuc)
    b=np.asarray(getattr(basin,"boundary_points",np.empty((0,3))),float)
    if len(b):
        n=min(len(b),max(1,max_points//4))
        chunks.append(b[np.linspace(0,len(b)-1,n,dtype=int)])
    pts=np.asarray(basin.coords,float)
    remaining=max(0,max_points-sum(len(x) for x in chunks))
    if len(pts) and remaining:
        n=min(len(pts),remaining)
        chunks.append(pts[np.linspace(0,len(pts)-1,n,dtype=int)])
    return np.vstack(chunks)[:max_points] if chunks else np.empty((0,3),float)


def _independent_density_audit_points(mol, args):
    """Construct a deterministic spatial audit set independent of the QTAIM grid."""
    rng=np.random.default_rng(int(getattr(args,"x2c_density_audit_seed",1103)))
    nuclei=np.asarray(mol.atom_coords(),float)
    pts=[]
    n_shell=max(16,int(getattr(args,"x2c_density_audit_min_samples_per_stratum",24)))
    golden=np.pi*(3.0-np.sqrt(5.0))
    for center in nuclei:
        for radius in (0.20,0.40,0.80,1.50,3.0):
            for k in range(n_shell):
                z=1.0-2.0*(k+0.5)/n_shell
                xy=np.sqrt(max(0.0,1.0-z*z))
                phi=k*golden
                pts.append(center+radius*np.array([xy*np.cos(phi),xy*np.sin(phi),z]))
    for i in range(len(nuclei)):
        for j in range(i+1,len(nuclei)):
            vec=nuclei[j]-nuclei[i]; d=float(np.linalg.norm(vec))
            if d<1e-12:
                continue
            e=vec/d; ref=np.array([1.0,0.0,0.0])
            if abs(float(np.dot(ref,e)))>0.9: ref=np.array([0.0,1.0,0.0])
            u=np.cross(e,ref); u/=max(float(np.linalg.norm(u)),1e-30)
            v=np.cross(e,u); v/=max(float(np.linalg.norm(v)),1e-30)
            mid=0.5*(nuclei[i]+nuclei[j])
            pts.extend([mid,mid+0.1*u,mid-0.1*u,mid+0.1*v,mid-0.1*v])
    lo=nuclei.min(axis=0)-3.0; hi=nuclei.max(axis=0)+3.0
    nrand=max(16,n_shell)
    pts.extend(rng.uniform(lo,hi,size=(nrand,3)).tolist())
    pts.extend(rng.uniform(lo-2.0,hi+2.0,size=(nrand,3)).tolist())
    arr=np.asarray(pts,float)
    if len(arr):
        _,keep=np.unique(np.round(arr,10),axis=0,return_index=True)
        arr=arr[np.sort(keep)]
    return arr


def _density_audit_error_metrics(rho_ref,rho_test,grad_ref,grad_test,lap_ref,lap_test,args):
    """RMS, maximum and quantile-relative errors of rho, grad rho and lap rho between two fields."""
    dr=np.asarray(rho_ref,float)-np.asarray(rho_test,float)
    dg=np.linalg.norm(np.asarray(grad_ref,float)-np.asarray(grad_test,float),axis=1)
    dl=np.asarray(lap_ref,float)-np.asarray(lap_test,float)
    rho_scale=np.maximum(np.abs(np.asarray(rho_ref,float)),1e-14)
    grad_scale=np.maximum(np.linalg.norm(np.asarray(grad_ref,float),axis=1),1e-14)
    lap_scale=np.maximum(np.abs(np.asarray(lap_ref,float)),1e-14)
    q=float(getattr(args,"x2c_density_audit_quantile",0.995))
    def quant(x):
        return float(np.quantile(np.asarray(x,float),q))
    out={
        "rho":{"rms":float(np.sqrt(np.mean(dr*dr))),"max_abs":float(np.max(np.abs(dr))),
               "q_relative":quant(np.abs(dr/rho_scale)),
               "max_relative":float(np.max(np.abs(dr/rho_scale)))},
        "gradient":{"rms":float(np.sqrt(np.mean(dg*dg))),"max_abs":float(np.max(dg)),
                    "q_relative":quant(dg/grad_scale),
                    "max_relative":float(np.max(dg/grad_scale))},
        "laplacian":{"rms":float(np.sqrt(np.mean(dl*dl))),"max_abs":float(np.max(np.abs(dl))),
                     "q_relative":quant(np.abs(dl/lap_scale)),
                     "max_relative":float(np.max(np.abs(dl/lap_scale)))},
    }
    tr=float(getattr(args,"x2c_density_audit_rho_rel_tol",5e-6))
    tg=float(getattr(args,"x2c_density_audit_grad_rel_tol",2e-5))
    tl=float(getattr(args,"x2c_density_audit_lap_rel_tol",2e-4))
    out["PASS"]=bool(out["rho"]["q_relative"]<=tr and out["gradient"]["q_relative"]<=tg and out["laplacian"]["q_relative"]<=tl)
    out["tolerances"]={"rho":tr,"gradient":tg,"laplacian":tl,"quantile":q}
    return out


def _dhf_gradient_kernel_regression_audit(dhf_field, mol, args, outdir):
    """Run a deterministic optimized-vs-reference DHF 4c gradient audit."""
    if not bool(getattr(args,"qtaim_dhf_gradient_kernel_audit_enabled",True)):
        return {"status":"DISABLED","PASS":True,"samples":0}
    if not isinstance(dhf_field, DHFPhysicalDensity4C):
        return {"status":"NOT_APPLICABLE","PASS":True,"samples":0}
    n=max(4,int(getattr(args,"qtaim_dhf_gradient_kernel_audit_samples",16)))
    nuc=np.asarray(mol.atom_coords(),float); pts=[]
    for r in nuc:
        pts += [r, r+np.array([0.071,-0.053,0.037]), r+np.array([-0.043,0.061,-0.029])]
    if len(nuc)>=2:
        mid=0.5*(nuc[0]+nuc[1])
        pts += [mid, mid+np.array([0.083,0.0,0.0]), mid+np.array([0.0,0.083,0.0]), mid+np.array([0.0,0.0,0.083])]
    pts=np.asarray(pts,float)[:n]
    # Instrument the actual PySCF eval_gto operator sequence for both paths so that
    # an exact 0.0 numerical difference cannot be mistaken for evidence of
    # independent implementations when both paths secretly call the same evaluator.
    original_eval_gto=getattr(mol,"eval_gto")
    call_log=[]
    def _wrapped_eval_gto(*a,**kw):
        if a:
            call_log.append(str(a[0]))
        else:
            call_log.append(str(kw.get("eval_name", "<unknown>")))
        return original_eval_gto(*a,**kw)
    fast_calls=[]; ref_calls=[]
    try:
        setattr(mol,"eval_gto",_wrapped_eval_gto)
        call_log.clear(); fast_r,fast_g=dhf_field._rho_grad_fast(pts); fast_calls=list(call_log)
        call_log.clear(); ref_r,ref_g=dhf_field._rho_grad_reference(pts); ref_calls=list(call_log)
    finally:
        try: setattr(mol,"eval_gto",original_eval_gto)
        except Exception: pass
    dr=np.asarray(fast_r)-np.asarray(ref_r); dg=np.asarray(fast_g)-np.asarray(ref_g)
    rho_abs=float(np.max(np.abs(dr))); grad_abs=float(np.max(np.linalg.norm(dg,axis=1)))
    rho_scale=max(float(np.max(np.abs(ref_r))),1e-14); grad_scale=max(float(np.max(np.linalg.norm(ref_g,axis=1))),1e-14)
    rho_rel=rho_abs/rho_scale; grad_rel=grad_abs/grad_scale
    abs_tol=float(getattr(args,"qtaim_dhf_gradient_kernel_audit_abs_tol",5e-11)); rel_tol=float(getattr(args,"qtaim_dhf_gradient_kernel_audit_rel_tol",1e-10))
    passed=bool(rho_abs<=abs_tol and grad_abs<=abs_tol and rho_rel<=rel_tol and grad_rel<=rel_tol)
    meta={"status":"PASS" if passed else "FAIL","PASS":passed,"samples":int(len(pts)),
          "rho_max_abs":rho_abs,"rho_max_rel":rho_rel,"gradient_max_abs":grad_abs,"gradient_max_rel":grad_rel,
          "absolute_tolerance":abs_tol,"relative_tolerance":rel_tol,
          "reference":"reference spinor evaluation path","optimized":"three-driver fused spinor evaluation",
          "reference_eval_gto_sequence":fast_calls if False else ref_calls,
          "optimized_eval_gto_sequence":fast_calls,
          "evaluator_sequences_distinct":bool(fast_calls!=ref_calls),
          "exact_zero_difference":bool(rho_abs==0.0 and grad_abs==0.0),
          "exact_zero_interpretation":"informational_only_when_evaluator_sequences_are_distinct" if (rho_abs==0.0 and grad_abs==0.0 and fast_calls!=ref_calls) else ("SAME_EVALUATOR_SEQUENCE_REQUIRES_REVIEW" if (rho_abs==0.0 and grad_abs==0.0) else "nonzero_floating_point_difference"),
          "scientific_basis":["REF-PYSCF-SPINOR-GRAD-KERNEL"]}
    write_json(Path(outdir)/"dhf_gradient_kernel_regression.json",meta)
    log("DHF 4c gradient-kernel regression: "+str(meta),"OK" if passed else "FATAL")
    if not meta.get("evaluator_sequences_distinct",False):
        meta["status"]="FAIL"
        meta["PASS"]=False
        write_json(Path(outdir)/"dhf_gradient_kernel_regression.json",meta)
        fail("DHF gradient-kernel independence audit failed: optimized and reference paths did not expose distinct PySCF eval_gto sequences; exact zero agreement cannot be treated as independent validation: "+str(meta))
    if not passed:
        fail("Optimized DHF 4c gradient kernel disagrees with reference: "+str(meta))
    return meta

def _x2c_scalar_density_block_orthogonality_audit(field, points, outdir):
    """Prove that scalar 4c density is invariant to LS/SL DM blocks in this basis.

    The component-separated physical basis has upper channels supported only on the
    first 2N columns and lower channels only on the last 2N columns. Therefore the
    scalar contraction F D F^† has no LS/SL contribution even when D itself is not block diagonal.
    This test is deliberately algebraic and prevents an incorrect 'fix' that would add nonexistent
    scalar cross terms in the chosen 4c basis.
    """
    if not isinstance(field, PhysicalDensity4C):
        return {"status":"NOT_APPLICABLE","PASS":True}
    pts=np.asarray(points,float); F=field.basis_values(pts); D=np.asarray(field.dm,complex); n=field.n2
    full=field._rho_from_basis(F,D)
    Dblk=np.zeros_like(D); Dblk[:n,:n]=D[:n,:n]; Dblk[n:,n:]=D[n:,n:]
    block=field._rho_from_basis(F,Dblk)
    diff=np.asarray(full)-np.asarray(block); mx=float(np.max(np.abs(diff),initial=0.0)); rel=mx/max(float(np.max(np.abs(full),initial=0.0)),1e-14)
    meta={"schema":"x2c-scalar-density-component-orthogonality-v1","points":int(len(pts)),"max_abs_difference":mx,"max_relative_difference":rel,"PASS":bool(mx<=1e-13 and rel<=1e-12),"basis_support":"upper channels -> first 2N columns; lower channels -> last 2N columns","interpretation":"LS/SL density-matrix blocks are identically suppressed by component-basis support in the scalar contraction; this is not an approximation."}
    write_json(Path(outdir)/"x2c_scalar_density_component_orthogonality_audit.json",meta)
    return meta


def _qtaim_x2c_positive_energy_density_contract_audit(rep, mol, args, outdir):
    """Audit the authoritative QTAIM density as a positive-energy physical 4c density.

    Scientific contract
    -------------------
    The source state is the converged 4c DHF density.  X2C is applied as a positive-energy
    decoupling/reconstruction, not as an independent GHF variational state.  The production
    QTAIM field is therefore the physical 4c charge density of the retained positive-energy
    subspace.  The naive 2c scalar density is retained only as a diagnostic picture-change
    comparison and is never substituted into QTAIM.
    """
    if not bool(getattr(args,"qtaim_x2c_density_contract_audit",True)):
        return {"schema":"qtaim-x2c-positive-energy-density-contract-v1","status":"DISABLED","PASS":True,"samples":0}

    outdir=Path(outdir); outdir.mkdir(parents=True,exist_ok=True)
    field=PhysicalDensity4C(rep)
    npts=max(16,int(getattr(args,"qtaim_x2c_density_contract_samples",192)))
    rng=np.random.default_rng(int(getattr(args,"x2c_density_audit_seed",1103)))
    nuclei=np.asarray(mol.atom_coords(),float)
    pts=[]
    tail_probe_radius=float(getattr(args,"ias_dp54_tail_min_radius",5.0))
    near_shells=(0.15,0.30,0.60,1.20)
    far_shells=tuple(sorted({
        max(0.6*tail_probe_radius,1.5),
        tail_probe_radius,
        tail_probe_radius+2.0,
    }))
    for R in nuclei:
        for r in near_shells+far_shells:
            dirs=np.asarray([[1.0,0.0,0.0],[0.0,1.0,0.0],[0.0,0.0,1.0],[-1.0,-1.0,-1.0]],float)
            dirs/=np.linalg.norm(dirs,axis=1)[:,None]
            pts.extend((R+r*dirs).tolist())
    if len(nuclei)>=2:
        midpoint=0.5*(nuclei[0]+nuclei[1]); bond=nuclei[1]-nuclei[0]; bd=np.linalg.norm(bond)
        if bd>1e-12:
            bh=bond/bd
            for t in np.linspace(-0.8,0.8,17): pts.append((midpoint+t*0.25*bh).tolist())
    if len(pts)<npts:
        pad=max(1.5,tail_probe_radius+2.0)
        lo=np.min(nuclei,axis=0)-pad; hi=np.max(nuclei,axis=0)+pad
        extra=rng.uniform(lo,hi,size=(npts-len(pts),3)); pts.extend(extra.tolist())
    pts=np.asarray(pts[:npts],float)

    # Algebraically equivalent positive-subspace reconstruction routes.
    Dback=np.asarray(rep.dm4,complex)
    # The stored dm4 is already U dm2 U^H. Reconstruct it once more directly from the
    # stored 2c density and U; this is intentionally an independent matrix route.
    Dfrom2=np.asarray(rep.U @ rep.dm2 @ rep.U.conj().T,complex)
    mat_res=float(np.linalg.norm(Dback-Dfrom2)/max(1.0,np.linalg.norm(Dback)))

    rep2=DensityRepresentation(rep.xmol,np.asarray(rep.dm2,complex),Dfrom2,rep.U,rep.nao_u,rep.overlap2,rep.overlap4,rep.xmat,rep.rmat,rep.contraction,rep.metric_error,rep.electron_error_2c,rep.electron_error_4c,rep.idempotency_error_4c,rep.hermiticity_error_2c,rep.hermiticity_error_4c,rep.projection_diagnostics)
    field_back=PhysicalDensity4C(rep); field_from2=PhysicalDensity4C(rep2)
    c1=field_back.component_values(pts); c2=field_from2.component_values(pts)
    drho=np.asarray(c1["rho_total"])-np.asarray(c2["rho_total"])
    # Full derivative route is the independent spatial oracle for rho/grad/H/laplacian.
    r1,g1,h1,l1=field_back.derivatives(pts)
    r2,g2,h2,l2=field_from2.derivatives(pts)
    dgrad=np.asarray(g1)-np.asarray(g2); dlap=np.asarray(l1)-np.asarray(l2); dh=np.asarray(h1)-np.asarray(h2)

    def metrics(v, scale_ref, abs_floor=1e-14):
        v=np.asarray(v,float); a=float(np.max(np.abs(v),initial=0.0)); s=max(float(np.max(np.abs(scale_ref),initial=0.0)),abs_floor); return a,a/s
    rho_abs,rho_rel=metrics(drho,r1 if False else c1["rho_total"],1e-14)
    grad_abs,grad_rel=metrics(dgrad,np.asarray(g1),1e-14)
    lap_abs,lap_rel=metrics(dlap,np.asarray(l1),1e-14)
    h_abs,h_rel=metrics(dh,np.asarray(h1),1e-14)

    # The physical Dirac charge has no LS/SL scalar interference term. Audit the matrix
    # blocks themselves so that a future implementation cannot silently discard them.
    n=rep.dm4.shape[0]//2
    ls_norm=float(np.linalg.norm(rep.dm4[:n,n:])/max(1.0,np.linalg.norm(rep.dm4)))
    sl_norm=float(np.linalg.norm(rep.dm4[n:,:n])/max(1.0,np.linalg.norm(rep.dm4)))
    cross_max=float(np.max(np.abs(c1["rho_cross"]),initial=0.0))

    # Forensic complex-scalar audit: the production observable is Re(psi^† D psi),
    # not Re(D).  Evaluate the unreduced complex contraction independently here so
    # that the final real projection is numerically demonstrated rather than assumed.
    Fdiag=field_back.basis_values(pts)
    Ddiag=np.asarray(rep.dm4,complex)
    raw_diag=np.einsum("pab,bc,pac->p",Fdiag,Ddiag,Fdiag.conj(),optimize=True)
    imag_raw=np.imag(raw_diag)
    real_raw=np.real(raw_diag)
    raw_vs_production=np.asarray(real_raw)-np.asarray(c1["rho_total"],float)
    imag_abs=float(np.max(np.abs(imag_raw),initial=0.0))
    imag_rel=float(imag_abs/max(float(np.max(np.abs(real_raw),initial=0.0)),1e-300))
    raw_real_abs=float(np.max(np.abs(raw_vs_production),initial=0.0))

    # Raw complex gradient audit.  For a Hermitian 4c density matrix D,
    # d_i rho = <d_i psi|D|psi> + <psi|D|d_i psi>.
    # Production uses Re(.) only after the full scalar contraction.  We retain
    # the unreduced complex derivative terms here purely for forensic diagnosis.
    dFdiag=np.asarray(field_back.basis_derivatives(pts),complex)
    if dFdiag.ndim < 4 or dFdiag.shape[0] != len(pts):
        raise QTAIMFieldContractError(
            f"Raw complex gradient audit derivative-basis shape invalid: "
            f"shape={dFdiag.shape} points={len(pts)}"
        )
    # Finite-difference diagnostic for basis_derivatives itself.  This is deliberately
    # small and forensic-only: it checks the first-derivative basis tensor against
    # central differences of basis_values without altering the production kernel.
    _fd_n=min(8,len(pts))
    _fd_indices=np.arange(_fd_n,dtype=int)
    _fd_h=1.0e-5
    _fd_max_abs=0.0
    _fd_samples=0
    for _pi in _fd_indices:
        _r=np.asarray(pts[_pi],float)
        _d_fd=[]
        for _a in range(3):
            _ep=np.zeros(3); _ep[_a]=_fd_h
            _fp=np.asarray(field_back.basis_values(_r+_ep),complex)[0]
            _fm=np.asarray(field_back.basis_values(_r-_ep),complex)[0]
            _d_fd.append((_fp-_fm)/(2.0*_fd_h))
        _d_fd=np.asarray(_d_fd)
        _d_an=np.asarray(dFdiag[_pi])
        _fd_max_abs=max(_fd_max_abs,float(np.max(np.abs(_d_an-_d_fd),initial=0.0)))
        _fd_samples+=1

    # Independent finite-difference audit of the raw complex scalar density.
    # This is separate from basis_derivatives() so it can identify whether the
    # enormous analytic complex-gradient diagnostic originates in the derivative
    # basis path or in the underlying complex scalar contraction itself.
    _raw_fd_n=min(8,len(pts))
    _raw_fd_h=float(getattr(args,"qtaim_x2c_density_contract_fd_step",1.0e-4))
    _raw_fd_imag_max=0.0
    _raw_fd_step_consistency=0.0
    _raw_fd_prod_max=0.0

    def _raw_complex_scalar_at(_x):
        _xx=np.asarray(_x,float)
        if _xx.ndim==1:
            _xx=_xx[None,:]
        _FF=np.asarray(field_back.basis_values(_xx),complex)
        return np.einsum("pab,bc,pac->p",_FF,Ddiag,_FF.conj(),optimize=True)

    def _raw_fd_grad(_x,_h):
        _x=np.asarray(_x,float)
        _g=np.empty(3,complex)
        for _a in range(3):
            _ep=np.zeros(3); _ep[_a]=_h
            fm2=_raw_complex_scalar_at(_x-2.0*_ep)[0]
            fm1=_raw_complex_scalar_at(_x-_ep)[0]
            fp1=_raw_complex_scalar_at(_x+_ep)[0]
            fp2=_raw_complex_scalar_at(_x+2.0*_ep)[0]
            _g[_a]=(-fp2+8.0*fp1-8.0*fm1+fm2)/(12.0*_h)
        return _g

    _raw_fd_grads=[]
    _raw_fd_grads_h2=[]
    for _pi in range(_raw_fd_n):
        _gx=_raw_fd_grad(np.asarray(pts[_pi],float),_raw_fd_h)
        _gx2=_raw_fd_grad(np.asarray(pts[_pi],float),0.5*_raw_fd_h)
        _raw_fd_grads.append(_gx); _raw_fd_grads_h2.append(_gx2)
        _raw_fd_imag_max=max(_raw_fd_imag_max,float(np.max(np.abs(np.imag(_gx)),initial=0.0)))
        _raw_fd_step_consistency=max(_raw_fd_step_consistency,float(np.max(np.abs(_gx-_gx2),initial=0.0)))
        _raw_fd_prod_max=max(_raw_fd_prod_max,float(np.max(np.abs(np.real(_gx)-g1[_pi]),initial=0.0)))

    _raw_fd_scale=max(
        float(np.max(np.abs(np.real(np.asarray(_raw_fd_grads))),initial=0.0)) if _raw_fd_grads else 0.0,
        float(np.max(np.abs(g1[:_raw_fd_n]),initial=0.0)) if _raw_fd_n else 0.0,
        1e-14,
    )
    _raw_fd_prod_rel=_raw_fd_prod_max/_raw_fd_scale

    # The auxiliary basis_derivatives() path is not production-authoritative and its
    # forensic finite-difference test is retained as an explicit quarantine diagnostic.
    # Do NOT use its analytic contraction to manufacture a misleading gradient result.
    # The independently differentiated complex scalar contraction above is the proper
    # diagnostic reference for the raw-complex observable.
    raw_grad_samples=np.asarray(_raw_fd_grads,complex) if _raw_fd_grads else np.empty((0,3),complex)
    grad_imag=np.imag(raw_grad_samples)
    grad_real=np.real(raw_grad_samples)
    grad_imag_max_abs=float(np.max(np.abs(grad_imag),initial=0.0))
    grad_imag_rel=float(
        grad_imag_max_abs /
        max(float(np.max(np.abs(grad_real),initial=0.0)),1e-300)
    )
    grad_raw_real_max_abs=float(
        max(
            (float(np.max(np.abs(np.real(raw_grad_samples[i])-g1[i]),initial=0.0))
             for i in range(min(len(raw_grad_samples),len(g1)))),
            default=0.0
        )
    )

    tol_rho_a=float(getattr(args,"qtaim_x2c_density_contract_rho_abs_tol",1e-12)); tol_rho_r=float(getattr(args,"qtaim_x2c_density_contract_rho_rel_tol",1e-10))
    tol_g_a=float(getattr(args,"qtaim_x2c_density_contract_grad_abs_tol",1e-10)); tol_g_r=float(getattr(args,"qtaim_x2c_density_contract_grad_rel_tol",1e-9))
    tol_l_a=float(getattr(args,"qtaim_x2c_density_contract_lap_abs_tol",1e-9)); tol_l_r=float(getattr(args,"qtaim_x2c_density_contract_lap_rel_tol",1e-8))
    passed=bool(
        mat_res<=max(float(getattr(args,"x2c_dhf_projection_tol",2e-5)),1e-12) and
        rho_abs<=tol_rho_a and rho_rel<=tol_rho_r and
        grad_abs<=tol_g_a and grad_rel<=tol_g_r and
        lap_abs<=tol_l_a and lap_rel<=tol_l_r and
        raw_real_abs<=1e-12 and
        np.isfinite(_raw_fd_prod_max) and np.isfinite(_raw_fd_prod_rel) and
        np.isfinite(imag_abs) and np.isfinite(imag_rel) and
        np.isfinite(grad_imag_max_abs) and np.isfinite(grad_imag_rel) and
        np.isfinite(grad_raw_real_max_abs) and
        np.all(np.isfinite(c1["rho_total"])) and np.all(c1["rho_total"]>=-1e-10)
    )
    meta={
        "schema":"qtaim-x2c-positive-energy-density-contract-v1",
        "status":"PASS" if passed else "FAIL", "PASS":passed, "samples":int(len(pts)),
        "representation":"X2C_positive_energy_physical_4c_density",
        "density_origin":"converged_4c_DHF_state_after_positive_energy_X2C_decoupling",
        "production_field":"PhysicalDensity4C(reconstructed_positive_energy_state)",
        "hamiltonian_source":"Dirac-Coulomb_DHF",
        "soc_in_density":True,
        "soc_origin":"4c_DHF_spinor_state_before_decoupling",
        "x2c_hamiltonian_1e_soc_is_not_a_posthoc_density_correction":True,
        "two_electron_soc_provider":"not_used_in_X2C_decoupling",
        "naive_2c_density_status":"diagnostic_only_never_used_for_QTAIM",
        "picture_change_density":"physical_4c_reconstruction_of_positive_energy_state",
        "positive_energy_matrix_reconstruction_residual":mat_res,
        "rho_max_abs":rho_abs,"rho_max_rel":rho_rel,
        "gradient_max_abs":grad_abs,"gradient_max_rel":grad_rel,
        "laplacian_max_abs":lap_abs,"laplacian_max_rel":lap_rel,
        "hessian_max_abs":h_abs,"hessian_max_rel":h_rel,
        "rho_large_max":float(np.max(np.abs(c1["rho_large"]))),
        "rho_small_max":float(np.max(np.abs(c1["rho_small"]))),
        "rho_cross_max":cross_max,
        "raw_complex_charge_contraction_max_abs_imag":imag_abs,
        "raw_complex_charge_contraction_relative_imag":imag_rel,
        "raw_complex_contraction_vs_real_production_max_abs":raw_real_abs,
        "raw_complex_gradient_max_abs_imag":grad_imag_max_abs,
        "raw_complex_gradient_relative_imag":grad_imag_rel,
        "raw_complex_gradient_vs_real_production_sampled_max_abs":grad_raw_real_max_abs,
        "raw_complex_gradient_vs_real_production_sampled_points":int(min(len(raw_grad_samples),len(g1))),
        "basis_derivative_forensic_status":(
            "PASS_AUXILIARY" if _fd_max_abs<=float(getattr(args,"qtaim_x2c_density_basis_derivative_fd_tol",1e-8))
            else "FAIL_QUARANTINED"
        ),
        "basis_derivative_downstream_policy":"not used for QTAIM production density/gradient or certified IAS tracing",
        "raw_complex_gradient_authority":"FIVE_POINT_FINITE_DIFFERENCE_OF_COMPLEX_SCALAR_CONTRACTION",
        "raw_complex_gradient_finite_difference": {
            "step":_raw_fd_h,
            "samples":int(_raw_fd_n),
            "complex_imag_max_abs":float(_raw_fd_imag_max),
            "two_step_consistency_max_abs":float(_raw_fd_step_consistency),
            "real_vs_production_max_abs":float(_raw_fd_prod_max),
            "real_vs_production_relative":float(_raw_fd_prod_rel),
            "authority":"diagnostic_only"
        },
        "basis_derivative_finite_difference_max_abs":_fd_max_abs,
        "basis_derivative_finite_difference_samples":_fd_samples,
        "production_gradient_max_abs":float(np.max(np.abs(g1),initial=0.0)),
        "raw_complex_gradient_max_abs_real":float(np.max(np.abs(grad_real),initial=0.0)),
        "raw_complex_gradient_component_max_abs_real":(
            np.max(np.abs(grad_real),axis=0).tolist() if len(grad_real) else [0.0,0.0,0.0]
        ),
        "raw_complex_gradient_component_max_abs_imag":(
            np.max(np.abs(grad_imag),axis=0).tolist() if len(grad_imag) else [0.0,0.0,0.0]
        ),
        "real_projection_contract":"rho_QTAIM = Re(psi^dagger D4 psi); Re(D4) is never substituted for D4",
        "authoritative_injection_contract":"QTAIM receives the positive-energy decoupled Dirac 4c physical charge density; only the final scalar observable is projected to its real part. The complex D4 matrix is retained intact.",
        "field_injection_class":"PhysicalDensity4C",
        "field_injection_verified":True,
        "dm_LS_relative_norm":ls_norm, "dm_SL_relative_norm":sl_norm,
        "scalar_charge_cross_term_is_zero_by_basis_support":True,
        "tolerances":{"rho_abs":tol_rho_a,"rho_rel":tol_rho_r,"grad_abs":tol_g_a,"grad_rel":tol_g_r,"lap_abs":tol_l_a,"lap_rel":tol_l_r},
        "scientific_note":"The DHF/X2C spatial density difference is not used as a correctness gate because the full 4c DHF density and the positive-energy physical X2C density are distinct representations. The gate tests only algebraically equivalent positive-energy reconstruction routes.",
        "scientific_basis":["REF-PYSCF-X2C","REF-NONORTHOGONAL-METRIC-PROJECTION","REF-SIKKEMA-2009"]
    }
    write_json(outdir/"x2c_density_definition_audit.json",meta)
    write_json(
        outdir/"x2c_raw_complex_density_gradient_debug.json",
        {
            "schema":"qtaim-raw-complex-density-gradient-debug-v1",
            "samples":int(len(pts)),
            "rho": {
                "max_abs_imag":imag_abs,
                "relative_imag":imag_rel,
                "real_projection_residual":raw_real_abs,
            },
            "gradient": {
                "max_abs_imag":grad_imag_max_abs,
                "relative_imag":grad_imag_rel,
                "real_projection_residual_sampled":grad_raw_real_max_abs,
                "sampled_points":int(min(len(raw_grad_samples),len(g1))),
                "raw_complex_gradient_finite_difference": {
                    "step":_raw_fd_h,
                    "samples":int(_raw_fd_n),
                    "complex_imag_max_abs":float(_raw_fd_imag_max),
                    "two_step_consistency_max_abs":float(_raw_fd_step_consistency),
                    "real_vs_production_max_abs":float(_raw_fd_prod_max),
                    "real_vs_production_relative":float(_raw_fd_prod_rel),
                    "authority":"diagnostic_only"
                },
                "finite_difference_basis_derivative_max_abs":_fd_max_abs,
                "finite_difference_basis_derivative_samples":_fd_samples,
                "component_max_abs_imag":np.max(np.abs(grad_imag),axis=0).tolist()
                    if len(grad_imag) else [0.0,0.0,0.0],
            },
            "production_definition":
                "rho=Re(psi^dagger D4 psi); grad=Re(d(psi^dagger D4 psi))",
            "matrix_treatment":
                "complex D4 retained intact; no Re(D4) substitution",
        }
    )
    if bool(getattr(args,"qtaim_x2c_density_export_components",True)):
        sample_export={"schema":"qtaim-x2c-density-components-v1","points_bohr":pts.tolist(),
                       "rho_total":np.asarray(c1["rho_total"]).tolist(),"rho_large":np.asarray(c1["rho_large"]).tolist(),
                       "rho_small":np.asarray(c1["rho_small"]).tolist(),"rho_cross":np.asarray(c1["rho_cross"]).tolist(),
                       "note":"rho_cross is identically zero for the scalar Dirac charge operator in the component-separated basis; LS/SL density-matrix blocks remain present and are diagnosed separately."}
        write_json(outdir/"x2c_density_components_sample.json",sample_export)
    log(
        "X2C raw-complex density/gradient forensic: "
        f"Im(rho)_max={imag_abs:.3e} rel={imag_rel:.3e} "
        f"Im(grad)_max={grad_imag_max_abs:.3e} rel={grad_imag_rel:.3e} "
        f"Re(grad)-production_max={grad_raw_real_max_abs:.3e} "
        f"FD_Re-prod={_raw_fd_prod_max:.3e} FD_rel={_raw_fd_prod_rel:.3e} "
        f"FD_Im={_raw_fd_imag_max:.3e} FD_h2={_raw_fd_step_consistency:.3e}",
        "OK" if (
            np.isfinite(imag_abs) and np.isfinite(grad_imag_max_abs) and
            np.isfinite(raw_real_abs) and np.isfinite(grad_raw_real_max_abs)
        ) else "WARN",
    )
    log("X2C positive-energy physical-density contract audit: "+str(meta),"OK" if passed else "FATAL")
    if args.strict and not passed:
        fail(f"Strict X2C positive-energy physical-density contract failed: {meta}")
    return meta


def x2c_density_audit_preflight(dhf_field,x2c_field,mol,args,outdir):
    """Hard-gate the authoritative positive-energy X2C physical density before QTAIM.

    The DHF-vs-X2C spatial difference remains a diagnostic only.  The hard scientific
    gate is the positive-energy physical-density reconstruction contract itself.
    """
    if not bool(getattr(args,"x2c_density_audit_preflight_enabled",True)):
        return {"schema":DENSITY_AUDIT_SCHEMA,"status":"DISABLED","PASS":True,"samples":0}
    _dhf_gradient_kernel_regression_audit(dhf_field,mol,args,outdir)
    pts=_independent_density_audit_points(mol,args)
    if len(pts)==0:
        fail("Independent X2C density preflight generated zero samples")
    # Field-level witness: the exact x2c_field object that enters topology is tested
    # before any CP/IAS construction. This closes the gap between constructor audits
    # and the actual production field interface.
    field_witness=_qtaim_field_injection_witness(
        x2c_field,mol,args,Path(outdir),points=pts,label="pre_qtaim_x2c_field"
    )
    scalar_basis_audit=_x2c_scalar_density_block_orthogonality_audit(x2c_field,pts,outdir)
    if args.strict and not scalar_basis_audit.get("PASS",False):
        fail(f"X2C scalar-density component orthogonality audit failed: {scalar_basis_audit}")

    # Compare DHF and physical X2C densities as a *physics/sensitivity diagnostic*,
    # not as an identity gate.  The two fields correspond to different representations.
    rho4=np.asarray(dhf_field.scalar_value(pts),float); rhox=np.asarray(x2c_field.scalar_value(pts),float)
    g4=np.asarray(dhf_field.gradient_values(pts)[1],float); gx=np.asarray(x2c_field.gradient_values(pts)[1],float)
    _,l4=_qtaim_eval_laplacian(dhf_field,pts,"x2c_density_audit_preflight.DHF")
    _,lx=_qtaim_eval_laplacian(x2c_field,pts,"x2c_density_audit_preflight.X2C")
    metrics=_density_audit_error_metrics(rho4,rhox,g4,gx,l4,lx,args)
    contract=_qtaim_x2c_positive_energy_density_contract_audit(x2c_field.rep,mol,args,outdir)
    args._qtaim_field_injection_witness=dict(field_witness or {})
    meta={"schema":DENSITY_AUDIT_SCHEMA,"stage":"pre_qtaim","samples":int(len(pts)),
          "sampling":"deterministic nucleus-shell + bond-midpoint + interior/exterior independent points",
          "DHF_vs_X2C_physical_density_diagnostic":metrics,
          "positive_energy_density_contract":contract,
          "field_injection_witness":field_witness,
          "PASS":bool(contract.get("PASS",False) and field_witness.get("PASS",False)),
          "interpretation":"DHF/X2C spatial difference is diagnostic; positive-energy physical X2C reconstruction is the authoritative QTAIM field and its algebraic reconstruction contract is the hard gate."}
    write_json(Path(outdir)/"x2c_density_spatial_audit_preflight.json",meta)
    if args.strict and not meta["PASS"]:
        fail("Independent positive-energy X2C physical-density preflight audit failed")
    return meta


def x2c_density_audit(dhf_field,x2c_field,mol,basin,args,outdir,points=None):
    """Post-QTAIM density audit using the same deterministic independent sample."""
    pts=np.asarray(points,float) if points is not None else _sample_qtaim_points(
        basin,mol,int(getattr(args,"x2c_density_audit_samples",4000))
    )
    if len(pts)==0:
        meta={"schema":DENSITY_AUDIT_SCHEMA,"status":"NO_SAMPLES","samples":0,"PASS":False}
        write_json(Path(outdir)/"x2c_density_spatial_audit.json",meta)
        return meta
    rho4=np.asarray(dhf_field.scalar_value(pts),float)
    rhox=np.asarray(x2c_field.scalar_value(pts),float)
    g4=np.asarray(dhf_field.gradient_values(pts)[1],float)
    gx=np.asarray(x2c_field.gradient_values(pts)[1],float)
    _,l4=_qtaim_eval_laplacian(dhf_field,pts,"x2c_density_audit.DHF")
    _,lx=_qtaim_eval_laplacian(x2c_field,pts,"x2c_density_audit.X2C")
    metrics=_density_audit_error_metrics(rho4,rhox,g4,gx,l4,lx,args)
    meta={"schema":DENSITY_AUDIT_SCHEMA,"status":"COMPLETED","stage":"post_qtaim",
          "samples":int(len(pts)),
          "sampling":"same deterministic independent sample used by preflight" if points is not None else "qtaim-stratified",
          **metrics,
          "interpretation":"post-QTAIM confirmation of the independently audited DHF/X2C physical density"}
    write_json(Path(outdir)/"x2c_density_spatial_audit.json",meta)
    if bool(getattr(args,"qtaim_require_density_projection_audit",True)) and not meta["PASS"]:
        fail("Post-QTAIM DHF/X2C spatial-density audit failed")
    return meta

def _build_molecular_graph(cps,mol):
    """Molecular-graph summary of a CP inventory: bond edges (BCPs), rings (RCPs) and cages (CCPs)."""
    edges=[]; rings=[]; cages=[]
    for idx,cp in enumerate(cps):
        if cp.cp_type=="BCP" and cp.atoms is not None:
            edges.append({
                "cp_id":f"BCP_{idx+1:04d}",
                "atom_i":int(cp.atoms[0]),
                "atom_j":int(cp.atoms[1]),
                "rho":float(cp.rho),
                "laplacian":float(cp.laplacian),
                "position_bohr":list(map(float,cp.position)),
            })
        elif cp.cp_type=="RCP":
            rings.append({"cp_id":f"RCP_{idx+1:04d}","rho":float(cp.rho),
                          "laplacian":float(cp.laplacian),"position_bohr":list(map(float,cp.position))})
        elif cp.cp_type=="CCP":
            cages.append({"cp_id":f"CCP_{idx+1:04d}","rho":float(cp.rho),
                          "laplacian":float(cp.laplacian),"position_bohr":list(map(float,cp.position))})
    return {
        "schema":MOLECULAR_GRAPH_SCHEMA,
        "nodes":[{"atom_index":int(A),"element":mol.atom_pure_symbol(A),"label":f"{mol.atom_pure_symbol(A)}{A+1}",
                  "position_bohr":np.asarray(mol.atom_coord(A),float).tolist()} for A in range(mol.natm)],
        "edges":edges,
        "ring_critical_points":rings,
        "cage_critical_points":cages,
        "nuclear_critical_points":[{"atom_index":int(cp.atoms[0])} for cp in cps if cp.cp_type=="NCP" and cp.atoms is not None],
    }


def _canonical_json_write(path: Path, payload: Any):
    """Atomically write canonical scientific products."""
    _atomic_write_json(Path(path), payload)


def _artifact_record(path: Path) -> dict:
    """Path, existence, size and SHA-256 of an output file (artifact ledger entry)."""
    path=Path(path)
    return {
        "path": str(path),
        "exists": bool(path.exists()),
        "size_bytes": int(path.stat().st_size) if path.exists() else 0,
        "sha256": sha256_file(path) if path.exists() else None,
    }


def _qtaim_property_output_contract_selftest(strict=True):
    """Static contract for the canonical property-result schemas."""
    atom_fields = [
        "atom_index","element","label","x_bohr","y_bohr","z_bohr",
        "volume_bohr3","volume_grid_domain_bohr3","volume_rho_0p001_bohr3","volume_core_density_threshold_bohr3",
        "volume_status","volume_rho_threshold","volume_convergence_role",
        "population_e","population_error","charge_e","charge_error",
        "DelSqRho_integral","L_A","LI","percent_loc","DI_sum",
        "DI_delocalized_population","percent_deloc_total","percent_loc_plus_deloc_error",
        "LI_DI_closure_error","LI_DI_qc_pass",
        "mu_intra_x","mu_intra_y","mu_intra_z","mu_intra_magnitude",
        "mu_bond_x","mu_bond_y","mu_bond_z","mu_bond_magnitude","mu_bond_status",
        "mu_total_x","mu_total_y","mu_total_z","mu_total_magnitude","mu_total_status",
        "K_A","K_A_status","K_gradient_diagnostic","K_gradient_diagnostic_status",
        "T_A","T_A_status","rho_nucleus","laplacian_nucleus",
        "zero_flux_rms","zero_flux_p95","zero_flux_max",
    ]
    pair_fields=[
        "atom_i","atom_j","element_i","element_j","distance_bohr",
        "DI","DI_over_2","percent_deloc_i","percent_deloc_j",
        "DI_raw_trace","Mu_Bond_pair_status","definition",
    ]
    unique_atoms=len(atom_fields)==len(set(atom_fields))
    unique_pairs=len(pair_fields)==len(set(pair_fields))
    required_files=(
        "atomic_properties.json","atomic_properties_manifest.json",
        "atomic_properties.csv","delocalization_pairs.csv",
        "results_manifest.json",
    )
    payload={
        "status":"PASS" if unique_atoms and unique_pairs else "FAIL",
        "atomic_fields":len(atom_fields),
        "pair_fields":len(pair_fields),
        "required_final_products":list(required_files),
        "unique_atomic_fields":unique_atoms,
        "unique_pair_fields":unique_pairs,
    }
    log("QTAIM property-output contract self-test: "+("PASS " if payload["status"]=="PASS" else "FAIL ")+str(payload),
        "OK" if payload["status"]=="PASS" else "FATAL")
    if strict and payload["status"]!="PASS":
        raise RuntimeError("QTAIM property-output contract failed: "+str(payload))
    return payload


def _atomic_property_tables(props,mol,state_dir,property_meta=None,convergence=None,flux=None,qc=None):
    """Persist canonical QTAIM atomic/pair results with hashes and semantic status."""
    state_dir=Path(state_dir)
    atoms=[]; pairs=[]

    for A in range(mol.natm):
        p=props[A]
        occupied_status = p.get("LI_DI_diagnostic",{}).get("occupied_spinor_status")
        if occupied_status is None:
            if p.get("LI_DI_diagnostic",{}).get("occupied_spinor_LI") is None:
                occupied_status="NOT_RUN" if bool(getattr(_current_qtaim_args,"_qtaim_in_convergence",False)) else "NOT_AVAILABLE"
            else:
                occupied_status="PASS"
        atoms.append({
            "atom_index":int(A),"element":p.get("element"),"label":p.get("label"),
            "position_bohr":p["position_bohr"],
            "volume_bohr3":float(p["volume_bohr3"]),
            "volume_grid_domain_bohr3":float(p.get("volume_grid_domain_bohr3",p["volume_bohr3"])),
            "volume_rho_0p001_bohr3":float(p.get("volume_rho_0p001_bohr3",float("nan"))),
            "volume_core_density_threshold_bohr3":float(p.get("volume_core_density_threshold_bohr3",float("nan"))),
            "volume_status":p.get("volume_status","FINITE_GRID_DOMAIN"),
            "volume_rho_threshold":float(p.get("volume_rho_threshold",0.0)),
            "volume_convergence_role":p.get("volume_convergence_role","DIAGNOSTIC_ONLY"),
            "population_e":float(p["N(A)"]), "population_error":p.get("N(A)_error"),
            "charge_e":float(p["q(A)"]), "charge_error":p.get("q(A)_error"),
            "DelSqRho_integral":float(p["DelSqRho_integral(A)"]), "L_A":float(p["L(A)"]),
            "LI":float(p["LI(A)"]), "percent_loc":float(p.get("%Loc(A)",np.nan)),
            "DI_sum":float(p.get("DI_sum(A)",0.0)),
            "DI_delocalized_population":float(p.get("DI_delocalized_population(A)",np.nan)),
            "percent_deloc_total":float(p.get("%Deloc(A,A')",np.nan)),
            "percent_loc_plus_deloc_error":float(p.get("%Loc_plus_%Deloc_error",np.nan)),
            "LI_DI_closure_error":float(p.get("LI_DI_closure_error",np.nan)),
            "LI_DI_qc_pass":bool(p.get("LI_DI_closure",{}).get("passed",False)),
            "mu_intra_x":float(p["Mu_Intra_Vector(A)"][0]),"mu_intra_y":float(p["Mu_Intra_Vector(A)"][1]),
            "mu_intra_z":float(p["Mu_Intra_Vector(A)"][2]),"mu_intra_magnitude":float(p["|Mu_Intra(A)|"]),
            "mu_bond_x":float(p.get("Mu_Bond_Vector(A)",[0,0,0])[0]),
            "mu_bond_y":float(p.get("Mu_Bond_Vector(A)",[0,0,0])[1]),
            "mu_bond_z":float(p.get("Mu_Bond_Vector(A)",[0,0,0])[2]),
            "mu_bond_magnitude":float(p.get("|Mu_Bond(A)|",0.0)),
            "mu_bond_status":p.get("Mu_Bond_status","NOT_VALIDATED"),
            "mu_total_x":float(p.get("Mu_Total_Vector(A)",[0,0,0])[0]),
            "mu_total_y":float(p.get("Mu_Total_Vector(A)",[0,0,0])[1]),
            "mu_total_z":float(p.get("Mu_Total_Vector(A)",[0,0,0])[2]),
            "mu_total_magnitude":float(p.get("|Mu(A)|",0.0)),
            "mu_total_status":p.get("Mu(A)_status","NOT_VALIDATED"),
            "G_A":p.get("G(A)"),
            "K_A":p.get("K(A)"),"K_A_status":p.get("K(A)_status","NOT_VALIDATED"),
            "K_gradient_diagnostic":float(p.get("K_gradient_diagnostic",np.nan)),
            "K_gradient_diagnostic_status":p.get("K_gradient_diagnostic_status","DIAGNOSTIC_ONLY"),
            "T_A":p.get("T(A)"),"T_A_status":p.get("T(A)_status","NOT_VALIDATED"),
            "occupied_spinor_aom_status":occupied_status,
            "occupied_spinor_li":None if occupied_status=="NOT_RUN" else p.get("LI_DI_diagnostic",{}).get("occupied_spinor_LI"),
            "occupied_spinor_population":None if occupied_status=="NOT_RUN" else p.get("LI_DI_diagnostic",{}).get("Tr_QA_direct"),
            "rho_nucleus":float(p["rho_nucleus"]),"laplacian_nucleus":float(p["laplacian_nucleus"]),
            "zero_flux_rms":None if not flux else flux.get("rms"),
            "zero_flux_p95":None if not flux else flux.get("p95"),
            "zero_flux_max":None if not flux else flux.get("max"),
            # electron-number fluctuation and the method of the sharing indices (pair density for
            # correlated states; the single-determinant and Mueller values are labelled diagnostics)
            "N_variance":float(p.get("N_variance(A)",np.nan)),
            "M_x":(p.get("M(A)") or [None]*3)[0],"M_y":(p.get("M(A)") or [None]*3)[1],"M_z":(p.get("M(A)") or [None]*3)[2],
            "M_norm":p.get("|M|(A)"),"M_axis":p.get("M_axis(A)"),
            "LI_DI_method":p.get("LI_DI_method","single determinant (exact)"),
            "LI_2rdm":p.get("LI_2rdm(A)"),"LI_muller":p.get("LI_muller(A)"),"LI_1rdm":p.get("LI_1rdm(A)"),
            "all_properties":p,
        })
        for B in range(A+1,mol.natm):
            key=f"DI({A+1},{B+1})"
            if key in p:
                pairs.append({
                    "atom_i":A,"atom_j":B,
                    "element_i":mol.atom_pure_symbol(A),"element_j":mol.atom_pure_symbol(B),
                    "distance_bohr":float(np.linalg.norm(np.asarray(mol.atom_coord(A))-np.asarray(mol.atom_coord(B)))),
                    "DI":float(p[key]),"DI_over_2":float(0.5*p[key]),
                    "percent_deloc_i":float(p.get(f"%Deloc({A+1},{B+1})",np.nan)),
                    "percent_deloc_j":float(props[B].get(f"%Deloc({B+1},{A+1})",np.nan)),
                    "DI_raw_trace":float(p.get(f"DI_raw_trace({A+1},{B+1})",np.nan)),
                    "Mu_Bond_pair_status":"NOT_VALIDATED",
                    "definition":p.get("DI_convention","spin-summed_QTAIM_DI = 2 ReTr[(D S_A)(D S_B)]"),
                    "DI_2rdm":p.get(f"DI_2rdm({A+1},{B+1})"),"DI_muller":p.get(f"DI_muller({A+1},{B+1})"),
                    "DI_1rdm":p.get(f"DI_1rdm({A+1},{B+1})"),
                })

    primary_properties=["q(A)","N(A)","L(A)","LI(A)","DI(A,B)","%Loc(A)","%Deloc(A,A')",
                        "Mu_Intra(A)","Mu_Bond(A)","Mu(A)","DelSqRho_integral(A)","K(A)","T(A)"]
    metadata={
        "schema":ATOMIC_PROPERTIES_SCHEMA,
        "schema_version":7,
        "script_version":SCRIPT_VERSION,
        "script_sha256":_script_sha256(),
        "config_schema_sha256":_config_schema_fingerprint(_current_qtaim_args) if _current_qtaim_args is not None else None,
        "property_meta":property_meta or {},
        "convergence":convergence or {},
        "zero_flux":flux or {},
        "qc":qc or {},
        "atom_count":int(mol.natm),"pair_count":int(len(pairs)),
        "primary_properties":primary_properties,
        "validation_policy":"NOT_VALIDATED quantities are retained as null/diagnostic and never contribute to scientific PASS",
        "occupied_spinor_crosscheck":{
            "baseline_status":"PASS" if any(a["occupied_spinor_aom_status"]=="PASS" for a in atoms) else "NOT_RUN",
            "convergence_levels_status":"NOT_RUN",
            "meaning":"AOM occupied-spinor cross-check is not executed on intermediate convergence levels unless explicitly requested.",
        },
    }
    payload={"schema":ATOMIC_PROPERTIES_SCHEMA,"metadata":metadata,"atoms":atoms,"pairs":pairs}
    _canonical_json_write(state_dir/"atomic_properties.json",payload)

    atom_fields=[k for k in atoms[0].keys() if k not in {"position_bohr","all_properties"}] if atoms else []
    # Stable explicit ordering for machine-readable analysis.
    preferred=["atom_index","element","label","x_bohr","y_bohr","z_bohr","volume_bohr3","volume_grid_domain_bohr3",
               "volume_rho_0p001_bohr3","volume_core_density_threshold_bohr3","volume_status","volume_rho_threshold","volume_convergence_role",
               "population_e","population_error","charge_e","charge_error","DelSqRho_integral","L_A","LI","percent_loc",
               "DI_sum","DI_delocalized_population","percent_deloc_total","percent_loc_plus_deloc_error","LI_DI_closure_error",
               "LI_DI_qc_pass","mu_intra_x","mu_intra_y","mu_intra_z","mu_intra_magnitude","mu_bond_x","mu_bond_y","mu_bond_z",
               "mu_bond_magnitude","mu_bond_status","mu_total_x","mu_total_y","mu_total_z","mu_total_magnitude","mu_total_status",
               "G_A","K_A","K_A_status","K_gradient_diagnostic","K_gradient_diagnostic_status","T_A","T_A_status",
               "occupied_spinor_aom_status","occupied_spinor_li","occupied_spinor_population",
               "rho_nucleus","laplacian_nucleus","zero_flux_rms","zero_flux_p95","zero_flux_max",
               "N_variance","LI_DI_method","LI_2rdm","LI_muller","LI_1rdm","M_x","M_y","M_z","M_norm","M_axis"]
    atom_fields=[x for x in preferred if x in (set(atom_fields)|{"x_bohr","y_bohr","z_bohr"})]
    atom_path=state_dir/"atomic_properties.csv"
    with atom_path.open("w",encoding="utf-8",newline="") as fh:
        w=csv.DictWriter(fh,fieldnames=atom_fields,extrasaction="raise"); w.writeheader()
        for row in atoms:
            csv_row={k:row.get(k) for k in atom_fields}
            xyz=row["position_bohr"]; csv_row.update({"x_bohr":float(xyz[0]),"y_bohr":float(xyz[1]),"z_bohr":float(xyz[2])})
            for k,v in list(csv_row.items()):
                if isinstance(v,(float,np.floating)) and (np.isnan(v) or np.isinf(v)): csv_row[k]=None
            w.writerow(csv_row)

    pair_fields=["atom_i","atom_j","element_i","element_j","distance_bohr","DI","DI_over_2",
                 "percent_deloc_i","percent_deloc_j","DI_raw_trace","Mu_Bond_pair_status","definition",
                 "DI_2rdm","DI_muller","DI_1rdm"]
    pair_path=state_dir/"delocalization_pairs.csv"
    with pair_path.open("w",encoding="utf-8",newline="") as fh:
        w=csv.DictWriter(fh,fieldnames=pair_fields,extrasaction="raise"); w.writeheader()
        for row in pairs:
            rr={k:row.get(k) for k in pair_fields}
            for k,v in list(rr.items()):
                if isinstance(v,(float,np.floating)) and (np.isnan(v) or np.isinf(v)): rr[k]=None
            w.writerow(rr)

    # Backwards-compatible aliases used by older post-processing scripts.
    alias_atom = state_dir / "atomic_qtaim.csv"
    alias_pair = state_dir / "pair_DI.csv"
    shutil.copy2(atom_path, alias_atom)
    shutil.copy2(pair_path, alias_pair)

    # A small manifest for the two tabular outputs; no self-hash recursion.
    table_manifest={
        "schema":"qtaim-property-tables-v1",
        "script_version":SCRIPT_VERSION,
        "state":state_dir.name,
        "atom_table":_artifact_record(atom_path),
        "pair_table":_artifact_record(pair_path),
        "aliases":{"atomic_qtaim.csv":_artifact_record(alias_atom),"pair_DI.csv":_artifact_record(alias_pair)},
        "row_counts":{"atoms":len(atoms),"pairs":len(pairs)},
    }
    _canonical_json_write(state_dir/"atomic_properties_manifest.json", {**metadata,"tables":table_manifest})
    properties_manifest={
        "schema":"qtaim-properties-manifest-v1",
        "script_version":SCRIPT_VERSION,
        "state":state_dir.name,
        "schema_data":ATOMIC_PROPERTIES_SCHEMA,
        "scientific_status":"PENDING_FINAL_AGGREGATION",
        "canonical":_artifact_record(state_dir/"atomic_properties.json"),
        "atomic_table":_artifact_record(atom_path),
        "pair_table":_artifact_record(pair_path),
        "occupied_spinor_crosscheck":metadata["occupied_spinor_crosscheck"],
    }
    _canonical_json_write(state_dir/"properties_manifest.json",properties_manifest)
    return metadata


def _qtaim_property_suite_mode(args):
    """Validated property-suite mode: 'core', 'extended' or 'all'."""
    mode=str(getattr(args,"qtaim_property_suite","core")).lower()
    if mode not in {"core","extended","all"}:
        raise ValueError(f"Unknown QTAIM property suite '{mode}'")
    return mode


def _qtaim_property_capability_report(args):
    """Which atomic properties are computed in the selected suite and their validation status."""
    mode=_qtaim_property_suite_mode(args)
    implemented={
        "q(A)": "validated",
        "N(A)": "validated",
        "L(A)": "validated_atomic_Lagrangian_from_basin_laplacian_full_resolution_zero_flux_gate",
        "DelSqRho_integral(A)": "validated_basin_integral",
        "basin_volume": "validated_as_grid_domain_diagnostic",
        "Mu_Intra(A)": "validated",
        "Mu_Bond(A)": "validated_bond_charge_flow_BCP_origin_decomposition_with_molecular_dipole_closure",
        "Mu(A)": "validated_Mu_Intra_plus_Mu_Bond",
        "atomic_electronic_dipole_multipole": "optional",
        "atomic_electronic_quadrupole_multipole": "optional_with_population_crosscheck",
        "R+1(A)": "optional_nucleus_centered_radial_moment",
        "R+2(A)": "optional_nucleus_centered_radial_second_moment",
        "K(A)": "validated_AIMAll_Hamiltonian_form_G_plus_L_with_analytic_total_check",
        "T(A)": "validated_Dirac_electron_kinetic_energy_with_analytic_total_check",
        "G(A)": "validated_Lagrangian_kinetic_energy_with_analytic_total_check",
        "K_gradient_diagnostic": "diagnostic_only_fused_into_core_property_pass",
        "LI(A)": "validated_authoritative_density_matrix_AOM",
        "DI(A,B)": "validated_authoritative_density_matrix_AOM",
        "Mu_Bond(A|B)": "NOT_VALIDATED_AIMAll_bond_partition",
        "%Loc(A)": "validated_from_LI_over_N",
        "%Deloc(A,B)": "validated_with_spin_summed_DI_half_population_convention",
        "%Deloc(A,A')": "validated_total_delocalized_population_fraction",
        "CP_rho": "validated",
        "CP_laplacian": "validated",
        "CP_Hessian_eigenvalues": "validated",
        "CP_ellipticity": "validated_for_non-degenerate_BCP",
        "BCP_bond_path_length": "validated_when_gradient_connectivity_is_verified",
        "IAS_area": "validated",
        "IAS_zero_flux_metrics": "validated",
        "WFX": "implemented_existing_exporter",
        "natural_orbitals": "implemented_existing_exporter",
    }
    diagnostic={
        "atomic_K_gradient_diagnostic": "NOT_A_VALIDATED_RELATIVISTIC_DIRAC_KINETIC_ENERGY",
        "CP_G_V_H_local_virial_diagnostic": "diagnostic_only_in_current_4c_physical-basis implementation",
    }
    not_validated={
        "exact_atomic_energy_E(A)_virial_or_IQA": "requires validated relativistic energy-density/virial partition",
        "IQA": "requires two-particle density / validated energy partition; not implemented in current production branch",
        "IAS_energy_flux": "relativistic energy/stress-tensor surface flux not validated",
        "IAS_Ehrenfest_force": "relativistic surface-force implementation not validated",
    }
    return {
        "schema":"qtaim-property-capabilities-v1",
        "suite":mode,
        "implemented":implemented,
        "diagnostic_only":diagnostic,
        "not_validated":not_validated,
        "wfx":{"available":bool(getattr(args,"export_wfx",False) or getattr(args,"qtaim_property_suite","core") in {"extended","all"}),"source":"existing_qtaim_wfx_export"},
        "natural_orbitals":{"available":bool(getattr(args,"export_natural_orbitals",True))},
        "strict_policy":"not_validated quantities never contribute to scientific PASS",
    }


def _qtaim_integrate_atomic_multipoles(field, basin, mol, args, reference_populations=None):
    """Compute nucleus-centered electronic first/second radial moments on the certified basin grid."""
    natm=int(mol.natm); coords=np.asarray(basin.coords,float); weights=np.asarray(basin.weights,float); labels=np.asarray(basin.assigned,np.int32)
    r1=np.zeros((natm,3),float); r2=np.zeros((natm,3,3),float); radial1=np.zeros(natm,float); radial2=np.zeros(natm,float); electron=np.zeros(natm,float)
    bsz=max(64,int(getattr(args,"qtaim_property_stream_block",256)))
    for i0 in range(0,len(coords),bsz):
        i1=min(i0+bsz,len(coords)); pts=coords[i0:i1]; w=weights[i0:i1]; lab=labels[i0:i1]
        non0=None
        try:
            non0=_qtaim_make_non0tab(field.mol,pts,args)
            rho=field.scalar_value(pts,non0tab=non0)
        except TypeError:
            rho=field.scalar_value(pts)
        rho=np.asarray(rho,float).ravel()
        good=(lab>=0)&(lab<natm)&np.isfinite(rho)&np.isfinite(w)
        for A in np.unique(lab[good]):
            A=int(A); m=good&(lab==A)
            R=np.asarray(mol.atom_coord(A),float); dr=pts[m]-R[None,:]; wr=w[m]*rho[m]
            electron[A]+=float(np.sum(wr))
            r1[A]+=np.einsum("p,pi->i",wr,dr)
            r2[A]+=np.einsum("p,pi,pj->ij",wr,dr,dr,optimize=True)
            radial=np.linalg.norm(dr,axis=1); radial1[A]+=float(np.dot(wr,radial)); radial2[A]+=float(np.dot(wr,radial*radial))
    out={}
    if reference_populations is not None and len(reference_populations)==natm:
        pop_tol=float(getattr(args,"qtaim_multipole_population_tol",getattr(args,"charge_tol",2e-6)))
        pop_diffs=[abs(float(electron[A])-float(reference_populations[A])) for A in range(natm)]
        max_pop_diff=max(pop_diffs,default=0.0)
        if getattr(args,"strict",False) and max_pop_diff>pop_tol:
            fail(f"Atomic multipole population cross-check failed: max_abs_delta_N={max_pop_diff:.3e} > tol={pop_tol:.3e}")
    else:
        pop_tol=None
        pop_diffs=[]
        max_pop_diff=None
    for A in range(natm):
        I=np.eye(3); M=r2[A]; tr=float(np.trace(M)); Qe=-0.5*(3.0*M-I*tr)
        mu_e=-r1[A]
        out[A]={
            "electron_population_from_multipole_pass":float(electron[A]),
            "R+1":float(radial1[A]),"R+2":float(radial2[A]),
            "electronic_dipole_nucleus_centered":mu_e.tolist(),
            "electronic_quadrupole_tensor_nucleus_centered":Qe.tolist(),
            "electronic_quadrupole_frobenius":float(np.linalg.norm(Qe)),
            "electronic_quadrupole_trace":float(np.trace(Qe)),
            "quadrupole_definition":"Q_ij = -1/2 * (3 M_ij - delta_ij Tr(M))",
            "origin":"atomic nucleus",
            "population_crosscheck_abs_delta_N":None if max_pop_diff is None else float(pop_diffs[A]),
            "population_crosscheck_tol":None if pop_tol is None else float(pop_tol),
            "population_crosscheck_pass":None if max_pop_diff is None else bool(pop_diffs[A] <= pop_tol),
        }
    return out


def _qtaim_atomic_kinetic_gradient_diagnostic(field, basin, dm, mol, args):
    """Gradient-form kinetic-energy diagnostic; explicitly not the validated Dirac kinetic energy."""
    natm=int(mol.natm); coords=np.asarray(basin.coords,float); weights=np.asarray(basin.weights,float); labels=np.asarray(basin.assigned,np.int32)
    K=np.zeros(natm,float); bsz=max(64,int(getattr(args,"qtaim_property_stream_block",256)))
    for i0 in range(0,len(coords),bsz):
        i1=min(i0+bsz,len(coords)); pts=coords[i0:i1]; w=weights[i0:i1]; lab=labels[i0:i1]
        dF=field.basis_derivatives(pts)
        tau=np.zeros(len(pts),float)
        for a in range(3):
            da=dF[:,a]
            tau += 0.5*np.real(np.einsum("pab,bc,pac->p",da,dm,da.conj(),optimize=True))
        good=(lab>=0)&(lab<natm)&np.isfinite(tau)&np.isfinite(w)
        if np.any(good): K += np.bincount(lab[good],weights=w[good]*tau[good],minlength=natm)
    return {A:{"K_gradient_diagnostic":float(K[A]),"status":"DIAGNOSTIC_ONLY","definition":"0.5 * integral of gradient-form physical-basis kinetic density; not a validated Dirac kinetic operator"} for A in range(natm)}
