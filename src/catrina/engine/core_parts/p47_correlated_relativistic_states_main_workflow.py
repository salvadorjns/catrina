# CATRINA engine, part p47_correlated_relativistic_states_main_workflow: CORRELATED RELATIVISTIC STATES (no-pair 4c DCB reference) | main_workflow
# Executed by catrina/engine/core.py into the namespace of catrina.engine.core (original lines 71008-75194 of the single-file engine); not a module of its own. Edit it as part of core.
from __future__ import annotations

def main_workflow(args):
    """Run the complete calculation for one ORCA .gbw.

      1. Read the ORCA export (orca_2json): geometry, basis, MOs, one-electron matrices.
      2. Build the PySCF molecule and certify the ORCA->PySCF AO mapping on S.
      3. Transfer the source orbitals and build the 4c initial guess.
      4. Converge the 4c Dirac-Coulomb(-Breit) SCF in stages (or reuse the cache).
      5. Decouple the positive-energy states (MMF-X2C) and certify the projection.
      6. Build the QTAIM field of the decoupled 4c density (large + small component).
      7. Locate the critical points and certify Poincare-Hopf and connectivity.
      8. Build the interatomic surfaces from BCP gradient paths.
      9. Integrate the atomic basins (beta spheres, rays, outer shells).
     10. Compute the atomic properties and the delocalization indices.
     11. Write CSV/JSON results, the CP table and the molecular graph.
    """
    args._qtaim_parallel_reports = getattr(args, "_qtaim_parallel_reports", {})
    args._qtaim_observed_worker_rss_mb = float(getattr(args, "_qtaim_observed_worker_rss_mb", float("nan")))
    args._qtaim_observed_worker_rss_by_stage = dict(getattr(args, "_qtaim_observed_worker_rss_by_stage", {}) or {})
    args._qtaim_profile = getattr(args, "_qtaim_profile", {})
    args._qtaim_memory_residency_by_stage = dict(getattr(args, "_qtaim_memory_residency_by_stage", {}) or {})
    args._qtaim_grid_execution_contexts = dict(getattr(args, "_qtaim_grid_execution_contexts", {}) or {})
    args._qtaim_property_runtime = dict(getattr(args, "_qtaim_property_runtime", {}) or {})
    _qtaim_apply_integration_ladder(args)

    global LOG_FILE
    inp=Path(args.input).resolve()
    from catrina import native as _native
    _is_native=_native.is_native_container(inp)
    if not inp.exists() or (inp.suffix.lower()!=".gbw" and not _is_native):
        fail("Input must be an existing ORCA .gbw file or a CATRINA native source .json")
    args._catrina_native_source=_native.native_block(inp) if _is_native else None
    # --- compatibility registry: refuse combinations that are not implemented before any expensive stage
    if _is_native and str(getattr(args,"post_hf_reference","nopair4c"))=="x2c1e" and str(getattr(args,"post_hf","none")).lower()!="none":
        fail("--post-hf-reference x2c1e (legacy) needs the AO integrals of an ORCA .gbw; this is a native calculation. "
             "Use --post-hf-reference nopair4c (recommended) or mmf2c, or --scf-states ghf/x2c1e for an X2C-1e state")
    if str(getattr(args,"scf_states","") or "").strip():
        from catrina import electronic_state as _es
        for _sp in [x.strip() for x in str(args.scf_states).split(",") if x.strip()]:
            try:
                _p=_es.parse_state_spec(_sp); _es.check(_p["method"],_p["hamiltonian"],"qtaim")
            except ValueError as _exc:
                fail(f"--scf-states {_sp}: {_exc}")
    wd=inp.parent; base=inp.stem
    calc_root, scf_root, qtaim_root, qtaim_run_root = _qtaim_prepare_calculation_layout(wd, base, SCRIPT_VERSION)
    # Existing --outdir remains an explicit override for the versioned QTAIM run tree.
    # The persistent SCF cache is never redirected through --outdir.
    artifacts=Path(args.outdir).expanduser().resolve() if getattr(args,"outdir",None) else qtaim_run_root
    artifacts.mkdir(parents=True,exist_ok=True)
    scf_artifacts=scf_root/"DCB"
    scf_artifacts.mkdir(parents=True,exist_ok=True)
    x2c_artifacts=scf_root/"X2C"
    x2c_artifacts.mkdir(parents=True,exist_ok=True)
    orca_artifacts=scf_root/"ORCA"
    orca_artifacts.mkdir(parents=True,exist_ok=True)
    qtaim_input_root=qtaim_root/"INPUT"
    qtaim_input_root.mkdir(parents=True,exist_ok=True)
    args.artifacts_dir=str(artifacts)
    args.outdir=str(artifacts)
    args._qtaim_calc_root=str(calc_root)
    args._qtaim_scf_root=str(scf_root)
    args._qtaim_scf_artifacts=str(scf_artifacts)
    args._qtaim_input_sha256 = sha256_file(inp)
    args._qtaim_x2c_artifacts=str(x2c_artifacts)
    args._qtaim_qtaim_input_root=str(qtaim_input_root)
    args._run_generation=f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-{sha256_file(inp)[:12]}"
    _write_scientific_basis_artifacts(artifacts)
    write_json(artifacts/"run_identity.json",{
        "schema":"qtaim-run-identity-v3",
        "generation_id":args._run_generation,
        "script_version":SCRIPT_VERSION,
        "script_sha256":_script_sha256(),
        "input_sha256":sha256_file(inp),
        "python":sys.version,
        "numpy":np.__version__,
        "scipy":getattr(scipy,"__version__","unknown"),
        "pyscf":getattr(pyscf,"__version__","unknown"),
        "release_revision": RELEASE_REVISION,
        "scientific_citations_schema": SCIENTIFIC_CITATIONS_VERSION,
        "scientific_citations": list(SCIENTIFIC_CITATIONS.keys()),
    })
    _atomic_write_json(calc_root/"calculation_manifest.json",{
        "schema":CALCULATION_LAYOUT_SCHEMA,
        "calculation_root":str(calc_root.resolve()),
        "input":str(inp),
        "input_sha256":sha256_file(inp),
        "persistent_scf_cache":str(scf_root.resolve()),
        "persistent_scf_dcb":str(scf_artifacts.resolve()),
        "persistent_scf_x2c":str(x2c_artifacts.resolve()),
        "persistent_qtaim_input":str(qtaim_input_root.resolve()),
        "versioned_qtaim_run":str(artifacts.resolve()),
        "qtaim_script_version":SCRIPT_VERSION,
        "qtaim_release_revision":RELEASE_REVISION,
        "reuse_policy":"QTAIM motor versions may change without invalidating exact-compatible SCF/QTAIM-input caches",
    })
    if args.qtaim_authoritative_state=="x2c" and args.qtaim_state=="dhf":
        fail("Authoritative QTAIM state is X2C but --qtaim-state=dhf disables the required X2C branch.")
    if args.qtaim_authoritative_state=="both" and args.qtaim_state!="both":
        fail("Authoritative state 'both' requires --qtaim-state=both.")
    _artifact_layout_path=artifacts/"artifact_layout.json"
    if True:
        write_json(_artifact_layout_path,{
            "schema":ARTIFACT_LAYOUT_SCHEMA,
            "script_version":SCRIPT_VERSION,
            "release_revision":RELEASE_REVISION,
            "artifact_root":str(artifacts),
            "calculation_root":str(calc_root),
            "persistent_scf_root":str(scf_root),
            "persistent_qtaim_input_root":str(qtaim_input_root),
            "versioned_qtaim_run_root":str(artifacts),
            "state_directory_pattern":"qtaim_<state>",
            "checkpoint_schema":CHECKPOINT_SCHEMA,
            "ias_mesh_schema":IAS_MESH_SCHEMA,
            "ias_adaptive":bool(args.ias_adaptive),
            "ias_target_spacing":float(args.ias_target_spacing),
            "ias_surface_convergence_file":str(Path(artifacts)/"qtaim_x2c_projected_dhf"/"ias_mesh_convergence.json"),
            "restart_default":bool(getattr(args,"restart",True)),
            "canonical_results_index":"results_index.json",
            "canonical_state_results_manifest":"qtaim_<state>/results_manifest.json",
            "canonical_atomic_properties":"qtaim_<state>/atomic_properties.json",
            "canonical_atomic_table":"qtaim_<state>/atomic_properties.csv",
            "canonical_pair_table":"qtaim_<state>/delocalization_pairs.csv",
            "orca_integral_cache": "orca_integral_*.h5",
            "orca_integral_manifest": "orca_integral_manifest.json",
            "persistent_scf_cache_schema": SCF_CACHE_SCHEMA,
            "persistent_qtaim_input_cache_schema": QTAIM_INPUT_CACHE_SCHEMA,
            "persistent_calculation_layout_schema": CALCULATION_LAYOUT_SCHEMA,
            "integral_source": str(getattr(args,"integral_source","auto")),
            "orca_integral_mode": str(getattr(args,"orca_integral_mode","auto")),
            "post_hf": str(getattr(args,"post_hf","none")),
            "scientific_basis_schema":SCIENTIFIC_CITATIONS_VERSION,
            "scientific_basis_artifact":"scientific_basis.json",

        })
    LOG_FILE=artifacts/f"{base}_execution.log"
    inp_file=wd/f"{base}.inp"; log_file=wd/f"{base}.log"; bson_file=wd/f"{base}.bson"; json_conf=orca_artifacts/"orca_2json_profile.json"
    try:
        from catrina._build import build as _catrina_build
        _bid = _catrina_build()
    except Exception:
        _bid = "unknown"
    try:
        from catrina import log_art as _art
        _ban="\n".join(_art.banner("catrina-engine",f"execution log of {inp.name}",PROGRAM_VERSION,_bid))+"\n"
    except Exception:
        _ban=""
    LOG_FILE.write_text(_ban,encoding="utf-8")
    if _ban and not os.environ.get("CATRINA_NO_BANNER"):
        print(_ban,flush=True)
    log(f"Starting {PROGRAM_NAME} {PROGRAM_VERSION} (engine {SCRIPT_VERSION}, build {_bid}; ORCA .gbw read natively "
        f"when orca_2json is absent) on {inp.name}","INIT")
    _catrina_event("run_start", input=str(inp), outdir=str(artifacts))
    log(
        f"QTAIM source provenance: path={Path(__file__).resolve()} "
        f"sha256={_script_sha256()} bytes={Path(__file__).stat().st_size}",
        "PROVENANCE"
    )
    log(f"PySCF={getattr(pyscf,'__version__','unknown')} SciPy={scipy.__version__} NumPy={np.__version__}","SYSTEM")
    log(f"Target physical nuclear model={args.target_nuclear_model}; c={args.speed_of_light:.10f} a.u.","CONFIG")
    for f in (inp,inp_file,log_file):
        if f.exists(): log(f"SHA256 {f.name}: {sha256_file(f)}","PROVENANCE")

    rel_hint = parse_orca_rel_block(wd/f"{base}.inp")
    source_hint = args.source_method.upper() if args.source_method != "auto" else str(rel_hint.get("source_method", "NR")).upper()
    if source_hint == "UNKNOWN":
        source_hint = "NR"
    need_corr = (str(getattr(args, "post_hf", "none")) != "none"
                 and str(getattr(args, "post_hf_reference", "nopair4c")) == "x2c1e")
    cfg = write_orca_export_config(
        json_conf, args.export_2e, source_method=source_hint,
        integral_mode=args.orca_integral_mode, thresh=args.orca_integral_thresh,
        nonredundant=args.orca_integral_export_nonredundant, need_correlation=need_corr
    )
    extraction_errors=[]; merged=None; method=None; export_meta=None
    existing_json=inp.with_suffix('.json')
    generated_json=orca_artifacts/f"{base}_orca_export.json"
    generated_bson=orca_artifacts/f"{base}_orca_export.bson"

    # A pre-existing JSON is reusable only when it satisfies the exact scientific
    # export profile.  A small geometry/MO JSON is not sufficient for an integral run.
    if existing_json.exists() and (not getattr(args, "orca_integral_rebuild", False)):
        try:
            candidate=load_orca_json(existing_json)
            reusable,diag=_orca_json_has_requested_export(candidate,cfg)
            write_json(artifacts/"orca_preexisting_json_audit.json",diag)
            if reusable:
                merged=candidate
                method="preexisting-orca-json"
                export_meta={"preexisting_json":True,"json":str(existing_json),"config_sha256":_orca_config_signature(cfg)}
            else:
                extraction_errors.append(f"pre-existing JSON does not satisfy requested ORCA export profile: {diag['reasons']}")
        except Exception as exc:
            extraction_errors.append(f"preexisting JSON rejected: {exc}")

    # The export written by an earlier run (<base>_calc/SCF/ORCA) is reused when it
    # satisfies the same profile: a calculation directory copied to a machine without
    # ORCA (or rerun later) needs no new orca_2json call.
    if merged is None and generated_json.exists() and (not getattr(args, "orca_integral_rebuild", False)):
        try:
            candidate=load_orca_json(generated_json)
            reusable,diag=_orca_json_has_requested_export(candidate,cfg)
            if reusable:
                merged=candidate
                method="cached-orca-export"
                export_meta={"cached_export":True,"json":str(generated_json),"config_sha256":_orca_config_signature(cfg)}
                extraction_errors=[]
                log(f"ORCA export reused from the calculation cache: {generated_json}","CACHE")
            else:
                extraction_errors.append(f"cached export does not satisfy requested ORCA export profile: {diag['reasons']}")
        except Exception as exc:
            extraction_errors.append(f"cached export rejected: {exc}")

    orca_2json_candidates = locate_orca_2json() if merged is None else []
    if merged is None and not orca_2json_candidates:
        extraction_errors.append("orca_2json not found (ORCA is not installed on this computer or not on the PATH; "
                                 "set ORCA_2JSON to use it)")
    if merged is None:
        for exe in orca_2json_candidates:
            try:
                export_meta=run_orca_2json(exe,inp,generated_json,generated_bson,config=cfg)
                merged=load_orca_json(generated_json)
                valid,diag=_orca_json_has_requested_export(merged,cfg)
                write_json(artifacts/"orca_export_profile_audit.json",diag)
                if not valid:
                    raise RuntimeError(f"orca_2json produced JSON that does not satisfy the requested profile: {diag['reasons']}")
                method=f"orca_2json:{exe}:json"
                export_meta["generated_json"]=str(generated_json)
                break
            except Exception as exc:
                extraction_errors.append(str(exc))
                try:
                    if generated_bson.exists():
                        merged=load_orca_bson(generated_bson)
                        method=f"orca_2json:{exe}:bson"
                        break
                except Exception as bexc:
                    extraction_errors.append(str(bexc))
    if merged is None and inp.suffix.lower() == ".gbw":
        # ORCA is optional: read the .gbw file directly (geometry, basis, orbitals; nonrelativistic
        # one-electron matrices from PySCF in ORCA's AO convention).  The orbitals' orthonormality in
        # that overlap is checked before anything else uses them.
        native_json = orca_artifacts/f"{base}_gbw_native.json"
        try:
            from catrina import orca_gbw as _orca_gbw
            src = _orca_gbw.write_container(inp, native_json)
            merged = load_orca_json(native_json)
            method = "catrina-native-gbw-reader"
            export_meta = {"native_gbw_reader": True, "json": str(native_json), "check": src["check"]}
            write_json(artifacts/"gbw_native_read.json", src)
            chk = src["check"]
            worst = max(v["max_orthonormality_error_occupied"] for k, v in chk.items() if k.startswith("op"))
            log(f"ORCA .gbw read natively (no ORCA needed): {src['dimension']} basis functions, "
                f"{src['operators']} operator(s), {src['electrons']:g} electrons; occupied-orbital orthonormality "
                f"in the basis read: {worst:.2e}", "OK")
            if extraction_errors:
                log("orca_2json was not used: " + " | ".join(extraction_errors[-4:]), "INFO")
            rel_needed = bool(cfg.get("1elIntegralsRel")) or bool(cfg.get("2elIntegrals"))
            if rel_needed:
                log("The native .gbw reader provides orbitals, basis and nonrelativistic one-electron matrices; "
                    "ORCA's relativistic one-electron matrices / two-electron integrals of the export profile are "
                    "not available, so their cross-checks are skipped and PySCF integrals are used", "WARN")
            extraction_errors = []
        except Exception as exc:
            extraction_errors.append(f"native .gbw reader: {exc}")
    if merged is None:
        fail("ORCA data extraction failed. " + (" | ".join(extraction_errors[-8:]) or "no reader produced data"))

    molecule=merged["Molecule"]
    raw_atoms=molecule.get("Atoms",[])
    if not raw_atoms: fail("No atoms in ORCA metadata")
    rel = parse_orca_rel_block(inp_file)
    source_method = args.source_method.upper() if args.source_method != "auto" else str(rel.get("source_method", "NR")).upper()
    if source_method == "UNKNOWN":
        source_method = "NR"
    orca_version=detect_orca_version(log_file)
    integral_store = None
    try:
        if bool(getattr(args, "orca_integral_cache", True)) and (args.integral_source != "pyscf"):
            # Reconcile auto-detected source method with the config generated before extraction.
            cfg = write_orca_export_config(
                json_conf, args.export_2e, source_method=source_method,
                integral_mode=args.orca_integral_mode, thresh=args.orca_integral_thresh,
                nonredundant=args.orca_integral_export_nonredundant, need_correlation=need_corr
            )
            json_source = generated_json if generated_json.exists() else (existing_json if existing_json.exists() else None)
            if json_source is not None:
                integral_store = build_orca_integral_store(
                    merged, inp, orca_artifacts,
                    (export_meta or {}).get("executable", "orca_2json"),
                    orca_version, source_method, cfg, args, json_source
                )
                log(f"ORCA integral cache: mode={integral_store.integral_mode} datasets={len(integral_store.datasets)} cache={integral_store.cache_path}", "INTEGRALS")
    except Exception as exc:
        if args.integral_source == "orca" or args.strict:
            raise
        log(f"ORCA integral cache unavailable; retaining PySCF integral backend: {exc}", "WARN")
    atoms,basis_source_path=recover_atom_basis_records(molecule,merged)
    source_dim_audit=infer_source_ao_dimensions(molecule,merged)
    mo_sizes=source_dim_audit["mo_coefficient_sizes"]
    Sshape=source_dim_audit["source_overlap_shape"]
    if len(mo_sizes)!=1:
        fail(f"Ambiguous or missing source MO AO dimension: {mo_sizes}")
    expected_nao=int(mo_sizes[0])
    if Sshape is not None and int(Sshape[0])!=expected_nao:
        fail(f"ORCA source inconsistency: MOs imply {expected_nao} AO functions, S implies {Sshape}")
    basis_audit=expected_nao_from_atom_basis(atoms,orca_version)
    if int(basis_audit["total"])!=expected_nao:
        fail(f"ORCA source inconsistency: atom-basis shell count {basis_audit['total']} != MO coefficient count {expected_nao}")
    log(f"Recovered atom basis from {basis_source_path}; source AO count={expected_nao}","CHECK")
    log(f"Independent shell AO count={basis_audit['total']} per-atom={basis_audit['per_atom']}","CHECK")

    coord_request=str(getattr(args,"orca_coordinate_convention","auto")).lower()
    coord_convention="codata2018" if coord_request=="codata2018" else "orca"
    atom_data, coord_units, coord_factor=coordinates_to_bohr(molecule,atoms,args.coordinate_unit,coord_convention)
    charge=int(molecule.get("Charge",0)); spin=int(molecule.get("Multiplicity",1))-1
    basis=convert_orca_basis(atoms,orca_version)
    maxmem=int(_qtaim_virtual_memory().total*0.80/2**20)
    try:
        # plan with what is free now, minus a reserve for the desktop (never a result-changing setting)
        from catrina.hardware import pyscf_memory_mb as _pmm
        maxmem=int(min(maxmem,_pmm()))
    except Exception:
        pass
    mol=build_molecule(atom_data,basis,charge,spin,maxmem,args.target_nuclear_model=="gaussian",args.speed_of_light,expected_nao=expected_nao)
    try:
        # memory foresight: the 4c SCF keeps a few tens of dense complex (4n x 4n) matrices
        _n4=4*int(mol.nao_nr())
        _need_mb=40.0*_n4*_n4*16.0/2**20
        _vm=_qtaim_virtual_memory()
        _free_mb=_vm.available/2**20
        log(f"Memory foresight: 4c dimension {_n4}, about {_need_mb/1024:.2f} GB for the dense 4c matrices; "
            f"{_free_mb/1024:.2f} GB free of {_vm.total/2**30:.2f} GB", "SYSTEM")
        if _need_mb>0.85*_free_mb:
            log(f"This molecule/basis needs about {_need_mb/1024:.1f} GB for the four-component matrices but only "
                f"{_free_mb/1024:.1f} GB are free: close other programs, use a smaller basis set, or run it on a "
                "computer with more memory (the calculation may otherwise be very slow or stop)", "WARN")
    except Exception:
        pass
    if coord_request=="auto" and coord_factor!=1.0:
        # An SCF cache written by v118.2.1 or earlier holds the geometry converted with the
        # CODATA 2018 factor (1 + 4.9e-9 relative to ORCA's).  Keep that geometry for such a
        # molecule, so its converged SCF, X2C and QTAIM caches stay exact; every other
        # molecule gets ORCA's geometry.
        legacy_atoms, legacy_units, legacy_factor = coordinates_to_bohr(molecule,atoms,args.coordinate_unit,"codata2018")
        cached_conv = _qtaim_cached_geometry_convention(
            scf_artifacts, mol,
            lambda: build_molecule(legacy_atoms,basis,charge,spin,maxmem,args.target_nuclear_model=="gaussian",
                                   args.speed_of_light,expected_nao=expected_nao))
        if cached_conv[0]=="codata2018":
            mol=cached_conv[1]; atom_data, coord_units, coord_factor = legacy_atoms, legacy_units, legacy_factor
            coord_convention="codata2018"
            log("Geometry: the SCF cache of this molecule was written with the legacy angstrom->bohr factor "
                "(CODATA 2018, 4.9e-9 relative to ORCA's 0.5291772083); that geometry is kept so the cached "
                "states stay exact (--orca-coordinate-convention orca re-converges at ORCA's exact geometry)", "STATE")
    args._qtaim_coordinate_convention=coord_convention
    # Diagnostics written by the AO-mapping code go to the artifact directory, not the CWD.
    mol._qtaim_artifact_dir=str(artifacts)
    log(f"Basis/AO audit PASS: shell={basis_audit['total']} MO={expected_nao} PySCF={mol.nao_nr()}","OK")
    # The GBW/JSON serialized geometry is authoritative for production. ORCA-log
    # symmetry/reorientation blocks remain forensic evidence only and MUST NOT mutate
    # the molecular object or choose an AO transform by overlap improvement.
    source=parse_source_orbitals(molecule,mol.nao_nr(),source_method,merged)
    frame_meta={
        "status":"FORENSIC_ONLY",
        "production_geometry_source":"orca_2json Molecule.Atoms / GBW serialized geometry",
        "production_geometry_mutated":False,
        "selection_by_overlap_improvement":False,
        "role":"provenance_only",
    }
    log("ORCA Cartesian-frame log blocks retained as forensic provenance only; serialized GBW/JSON geometry remains authoritative", "CHECK")
    write_json(artifacts/"basis_audit.json", {
        "basis_source_path": basis_source_path,
        "source_mo_ao_count": expected_nao,
        "source_overlap_shape": Sshape,
        "shell_ao_count": basis_audit,
        "pyscf_ao_count": int(mol.nao_nr()),
        "coordinate_units": coord_units,
        "coordinate_factor_to_bohr": coord_factor,
        "coordinate_convention": coord_convention,
        "orca_geometry_frame_binding": frame_meta if "frame_meta" in locals() else {"status":"NOT_EXECUTED"},
        "orca_version": orca_version
    })
    if mol.nao_nr()!=expected_nao:
        aos=mol.aoslice_by_atom()
        counts=[int(row[3]-row[2]) for row in aos]
        fail(
            f"Reconstructed PySCF basis mismatch: PySCF nao={mol.nao_nr()} but ORCA "
            f"MOCoefficients/S require nao={expected_nao}. Atom AO counts={counts}; "
            f"basis_source={basis_source_path}"
        )
    log(f"Molecule built: natm={mol.natm} nao={mol.nao_nr()} nelec={mol.nelectron} spin={mol.spin}","CHECK")
    _post_hf_preflight(args,mol)
    try:
        _CATRINA_RUN["mol"] = mol  # read by the output-file writer (PySCF-style header of the .log)
    except Exception:
        pass
    # Inner (beta-sphere) radial order for heavy atoms: the relativistic core of a 4p/5p/6p
    # element is far more compact than the light-atom default (20) can integrate
    # (HBr: 28 points leave 1.1e-3 e in the Br core, 48 points converge it).
    zmax=max(int(mol.atom_charge(i)) for i in range(mol.natm))
    # 6s/6p/5d elements (Au, Hg, Tl-Rn, Hf ... ) use 80 points; actinides and superheavy elements
    # (Z > 86: U, ... , Og), whose relativistically contracted 1s-3d shells lie below 0.01-0.05 bohr,
    # use 96.
    z_order=20 if zmax<=18 else (48 if zmax<=36 else (64 if zmax<=54 else (80 if zmax<=86 else 96)))
    if int(getattr(args,"qtaim_ray_inner_radial_order",20))==int(DEFAULTS["qtaim_ray_inner_radial_order"]) and z_order>int(DEFAULTS["qtaim_ray_inner_radial_order"]):
        args.qtaim_ray_inner_radial_order=int(z_order)
        log(f"QTAIM inner radial order raised to {z_order} for the heaviest atom (Z={zmax})","STATE")
    _qtaim_bind_molecular_geometry(args, mol)
    if "frame_meta" in locals():
        getattr(args,"_qtaim_molecular_geometry_binding",{}).update({"orca_frame_contract":frame_meta})
    write_json(artifacts/"qtaim_molecular_geometry.json", getattr(args,"_qtaim_molecular_geometry_binding",{}))
    log(f"Coordinate units: {coord_units}; conversion factor to bohr={coord_factor:.16g}","CHECK")
    source_shells = build_source_shell_layout(atoms, orca_version)
    log(f"Source shell contractions={len(source_shells)}; PySCF shells={mol.nbas}","CHECK")
    write_json(artifacts/"source_shell_mapping_preflight.json", {
        "n_source_contractions": len(source_shells),
        "source_shells": [{
            k: (v.tolist() if isinstance(v,np.ndarray) else v) for k,v in sh.items() if k not in {"exponents","coefficients"}
        } for sh in source_shells]
    })

    if source.source_overlap is None and args.strict:
        raise RuntimeError("Strict orbital transfer requires an explicit ORCA overlap matrix labeled S-Matrix, SMatrix or OverlapMatrix")
    if source.source_overlap is not None:
        overlap_candidates = []
        selected_sha = hashlib.sha256(np.ascontiguousarray(np.asarray(source.source_overlap, dtype=np.float64)).tobytes()).hexdigest()
        selected_path = None
        for path, val in recursive_find(merged, ("S-Matrix", "SMatrix", "OverlapMatrix")):
            arr = as_matrix(val)
            if arr is not None:
                sha = hashlib.sha256(np.ascontiguousarray(np.asarray(arr, dtype=np.float64)).tobytes()).hexdigest()
                overlap_candidates.append({"path": str(path), "shape": list(arr.shape), "sha256": sha})
                if sha == selected_sha and selected_path is None:
                    selected_path = str(path)
        write_json(artifacts/"source_overlap_provenance.json", {
            "selected_path": selected_path,
            "selected_sha256": selected_sha,
            "candidate_count": len(overlap_candidates),
            "candidates": overlap_candidates,
            "generic_key_S_rejected": True,
        })
    total_source_occ = float(np.sum(source.occ) if not isinstance(source.occ, tuple) else np.sum(source.occ[0]) + np.sum(source.occ[1]))
    if abs(total_source_occ - mol.nelectron) > 1e-7:
        fail(f"Source MO occupations contain {total_source_occ:.8f} electrons, target has {mol.nelectron}")
    if source_method not in {"NR", "ZORA", "DKH", "DKH2", "X2C", "IORA", "IORAMM"}:
        fail(f"Unknown source Hamiltonian provenance: {source_method}")
    rel_method=str(rel.get("source_method", "UNKNOWN")).upper()
    if args.source_method != "auto" and rel_method not in {source_method, "UNKNOWN"}:
        fail(f"User-specified source method {source_method} conflicts with ORCA input method {rel_method}")
    if args.strict and source.layout.startswith("UHF") and "UHF" not in str(molecule.get("HFTyp","")).upper():
        fail("Internal source-MO layout mismatch")
    validated_ao = None
    if source.source_overlap is not None:
        validated_ao = validate_orca_and_pyscf_overlap(mol, source.source_overlap, args, source_shells)
        args._ao_map_pyscf_from_orca = np.asarray(validated_ao[0], dtype=float)
    # Gate D operator identity must use the same nuclear model as the ORCA-exported
    # nonrelativistic one-electron operators. ORCA documents point nuclei as default
    # and Gaussian finite nuclei only under %rel FiniteNuc true. The target DCB molecule
    # is NOT mutated: it remains controlled by --target-nuclear-model.
    source_nuclear_model = "gaussian" if bool(rel_hint.get("finite_nucleus_requested", False)) else "point"
    operator_audit_mol = mol
    if source_nuclear_model != str(args.target_nuclear_model).lower():
        operator_audit_mol = build_molecule(
            atom_data, basis, charge, spin, maxmem,
            source_nuclear_model == "gaussian", args.speed_of_light, expected_nao=expected_nao
        )
        log(
            f"Gate D operator audit molecule: source nuclear model={source_nuclear_model}; "
            f"target DCB nuclear model={args.target_nuclear_model}; target molecule left unchanged",
            "CHECK"
        )
    integral_audit = source_integral_audit(
        source, mol, source_method, args, source_shells,
        exact_M=getattr(args, "_ao_map_pyscf_from_orca", None),
        operator_mol=operator_audit_mol,
        source_nuclear_model=source_nuclear_model
    )
    # Only after Gates C+D close do we construct the projected 4c DHF initial guess.
    transfer_dm4, transfer_meta=transfer_source_orbitals(
        mol, source, artifacts, args, source_shells, validated_ao=validated_ao
    )
    write_json(artifacts/"source_transfer.json",asdict(transfer_meta))
    args._ao_map_pyscf_from_orca = np.asarray(transfer_meta.ao_transform, dtype=float)
    log(
        f"Source→4c checkpoint/direct projection round-trip residual = {transfer_meta.checkpoint_projection_roundtrip_residual:.3e}",
        "CHECK"
    )
    if args.strict and transfer_meta.checkpoint_projection_roundtrip_residual > max(1e-10, args.source_projection_residual_fail * 1e-6):
        fail(
            "Source→4c checkpoint/direct projection round-trip failed: "
            f"residual={transfer_meta.checkpoint_projection_roundtrip_residual:.3e}"
        )
    # Gate C produced the unique source->PySCF map.  Persist and reuse that exact
    # matrix for every downstream operator and ERI audit; no second optimizer run is
    # allowed to generate a potentially different M.
    if integral_store is not None:
        args._orca_integral_store = integral_store
    orca_eri_audit = _orca_reference_eri_audit(mol, integral_store, getattr(args, "_ao_map_pyscf_from_orca", None), args, artifacts) if integral_store is not None else {"status":"UNAVAILABLE","reason":"no_integral_store"}
    integral_audit["orca_eri_reference_audit"]=orca_eri_audit
    integral_audit["orca_integral_store"] = orca_integral_store_summary(integral_store)
    gate_report = {
        "schema":"qtaim-orca-pyscf-ao-transfer-gates-v2",
        "A":"PASS_STARTUP",
        "B":"PASS_STARTUP",
        "C":"PASS" if transfer_meta.overlap_error_after <= args.ao_mapping_tol else "FAIL",
        "D":str(integral_audit.get("status","FAIL")),
        # Gate E is decided once, by the admission in transfer_source_orbitals (fixed tolerance,
        # or the source defect plus the exact Gate-C metric contribution, capped at 1e-5).
        "E":("PASS" if bool(getattr(args,"_qtaim_gate_e_admission",{}).get("PASS",False)) else "FAIL")
            if getattr(args,"_qtaim_gate_e_admission",None) is not None
            else ("PASS" if transfer_meta.occupied_metric_error <= args.source_mo_metric_tol else "FAIL"),
        "E_rule":str((getattr(args,"_qtaim_gate_e_admission",None) or {}).get("rule","fixed tolerance")),
        "E_allowed":float((getattr(args,"_qtaim_gate_e_admission",None) or {}).get("allowed",args.source_mo_metric_tol)),
        "E_hard_contract":"transferred_occupied_mo_metric_error",
        "E_diagnostic_only":"transferred_full_mo_metric_error",
        "E_values":{
            "transferred_full_mo_metric_error":float(transfer_meta.source_metric_error),
            "transferred_occupied_mo_metric_error":float(transfer_meta.occupied_metric_error),
            "occupied_metric_tolerance":float(args.source_mo_metric_tol),
        },
        "same_M_for_C_D":True,
        "M_shape":list(np.asarray(args._ao_map_pyscf_from_orca).shape),
        "no_ao_scaling_recovery":True,
        "no_local_procrustes":True,
        "no_overlap_phase_fitting":True,
    }
    gate_report["status"] = "PASS" if all(gate_report[k]=="PASS" or gate_report[k].startswith("PASS_") or isinstance(gate_report[k],(bool,list)) for k in ("A","B","C","D","E")) else "FAIL"
    write_json(artifacts/"ao_transfer_gate_report.json", gate_report)
    if args.strict and gate_report["status"] != "PASS":
        fail(f"Mandatory ORCA/PySCF AO transfer gates failed: {gate_report}")
    if integral_store is not None and bool(getattr(args,"orca_integral_audit", True)):
        integral_audit["cache_dataset_count"] = int(len(integral_store.datasets))
        integral_audit["cache_has_exact_ao_eri"] = bool(integral_store.has("AO_PQRS"))
        integral_audit["cache_has_ri_3index"] = bool(any(integral_store.has(k) for k in ("RI_IJV","RI_IAV","RI_ABV")))
    write_json(artifacts/"source_integral_audit.json",integral_audit)
    if integral_store is not None:
        write_json(artifacts/"orca_integral_manifest.json", integral_store.manifest())
    if args.stop_after == "transfer":
        write_json(artifacts/"stage_stop.json", {"stop_after":"transfer"})
        log("STOP_AFTER_TRANSFER: source orbital transfer/projection audit completed", "SUCCESS")
        print("STOP_AFTER_TRANSFER:", artifacts)
        return

    # Kinetic balance of the 4c basis.  The ORCA mapping gates above used the contracted
    # source basis.  Shell sets whose contracted RKB small component fails the
    # one-electron test (_dhf_kinetic_balance_plan) are replaced by their primitives.  The
    # 4c stage, the X2C decoupling and QTAIM all use that basis; the transferred guess
    # density is embedded exactly, because the primitives span the contracted functions.
    kb_report=_dhf_kinetic_balance_plan(mol,args)
    # one log line per distinct (element, basis, l), with the atom labels that share it
    _kb_groups={}
    for _r in kb_report["rows"]:
        if _r.get("status") in {"DECONTRACT","FAIL_KEPT"} or (_r.get("relative_error",0.0) or 0.0)>0.1*float(kb_report["tolerance"]):
            _k=(_r["Z"],_r["l"],round(_r["E_contracted"],9),round(_r["E_mixed"],9),round(_r["E_primitive"],9),_r["status"])
            _kb_groups.setdefault(_k,[_r,[]])[1].append(_r["label"])
    for _r,_labels in _kb_groups.values():
        _who=_labels[0] if len(_labels)==1 else f"{_labels[0]} (+{len(_labels)-1} atoms with the same basis)"
        log(f"4c kinetic balance {_who} l={_r['l']}: contracted {_r['E_contracted']:.6f}, contracted large + "
            f"primitive small {_r['E_mixed']:.6f}, primitives {_r['E_primitive']:.6f} hartree; relative error "
            f"{_r['relative_error']:.1e} -> {_r['status']}","CHECK")
    if kb_report.get("minimax_order_warning"):
        log(f"4c kinetic balance: minimax order not satisfied numerically for {kb_report['minimax_order_warning']} "
            "(overlap conditioning)","WARN")
    fail_kept=[(r["label"],r["l"]) for r in kb_report["rows"] if r.get("status")=="FAIL_KEPT"]
    if fail_kept:
        # Only reachable with an explicit --dhf-kinetic-balance off (a sensitivity study,
        # like an explicit Dirac-Coulomb reference): allowed, but labelled in the log and in
        # dhf_kinetic_balance.json.
        kb_report["sensitivity_model"]="contracted_basis_kinetic_balance_failing"
        log(f"4c kinetic balance fails for {fail_kept} and --dhf-kinetic-balance off keeps the contracted "
            "functions: the 4c energy and the core density of these atoms are NOT variationally safe "
            "(sensitivity study only; production uses --dhf-kinetic-balance auto)","WARN")
    if kb_report["plan"]:
        if str(getattr(args,"post_hf","none")).lower()!="none" and str(getattr(args,"post_hf_reference","nopair4c"))=="x2c1e":
            fail("Post-HF correlation uses the ORCA AO integrals of the contracted source basis, but the 4c basis "
                 f"was decontracted for kinetic balance ({kb_report['plan']}); run without --post-hf")
        mol_contracted=mol
        mol=build_molecule(atom_data,_dhf_kinetic_balance_basis(mol_contracted,kb_report["plan"]),charge,spin,maxmem,
                           args.target_nuclear_model=="gaussian",args.speed_of_light)
        mol._qtaim_artifact_dir=str(artifacts)
        T_kb,kb_defect=_dhf_basis_embedding_2c(mol,mol_contracted)
        if kb_defect>1e-8:
            fail(f"4c kinetic balance: the primitive basis does not span the contracted one (metric defect {kb_defect:.2e})")
        T4_kb=scipy.linalg.block_diag(T_kb,T_kb)
        dm_c=np.asarray(transfer_dm4,complex)
        transfer_dm4=T4_kb@dm_c@T4_kb.conj().T
        ne_c=float(np.real(np.trace(np.asarray(dhf_mod.DHF(mol_contracted).get_ovlp())@dm_c)))
        ne_u=float(np.real(np.trace(np.asarray(dhf_mod.DHF(mol).get_ovlp())@transfer_dm4)))
        if abs(ne_u-ne_c)>1e-8*max(1.0,abs(ne_c)):
            fail(f"4c kinetic balance: embedded guess density has {ne_u:.10f} electrons, contracted {ne_c:.10f}")
        kb_report.update({"nao_4c_basis":int(mol.nao_nr()),"embedding_metric_defect":kb_defect,
                          "guess_electrons_contracted":ne_c,"guess_electrons_4c_basis":ne_u})
        log(f"4c kinetic balance: shells replaced by primitives {kb_report['plan']}; 4c basis nao "
            f"{mol_contracted.nao_nr()} -> {mol.nao_nr()} (embedding defect {kb_defect:.1e})","STATE")
    else:
        kb_report["nao_4c_basis"]=int(mol.nao_nr())
        if not fail_kept:
            log(f"4c kinetic balance: every contracted shell set within tolerance {kb_report['tolerance']:.0e} "
                f"(policy {kb_report['policy']}); 4c basis = source basis","CHECK")
    write_json(artifacts/"dhf_kinetic_balance.json",kb_report)
    args._qtaim_dhf_kinetic_balance=kb_report

    # Heavy-atom basis provenance gate.  Do NOT require a named basis such as
    # Dyall/SARC to establish all-electron status: a custom NewGTO basis combined
    # with explicit DelECP is itself direct ORCA evidence of an all-electron orbital
    # basis.  ORCA documents that NewGTO changes the orbital basis and DelECP removes
    # an ECP assigned to the corresponding element.
    max_z=max(gto.mole.charge(str(a["ElementLabel"])) for a in atoms)
    if getattr(args, "_catrina_native_source", None):
        from catrina import native as _native
        basis_quality = _native.basis_quality(args._catrina_native_source, atoms)
        write_json(artifacts/"native_source_provenance.json", args._catrina_native_source)
    else:
        basis_quality = audit_input_basis_provenance(inp_file, atoms, source_method, orca_version, basis)
    basis_quality["max_Z"] = int(max_z)
    basis_quality["coordinate_units"] = coord_units
    basis_quality["source_method"] = source_method
    basis_quality["orca_version"] = orca_version
    write_json(artifacts/"basis_quality.json",basis_quality)
    if max_z>=args.heavy_z_threshold and args.strict:
        if not basis_quality["all_electron_evidence"]:
            fail("Heavy-atom target basis status is unverified: no explicit all-electron evidence (e.g. DelECP/NoECP or absence of any ECP assignment with custom NewGTO) was found in the source input")
        if basis_quality["active_ecp_evidence"]:
            fail("Heavy-atom target still has explicit ECP assignment evidence in the source input; strict 4c DHF target requires an all-electron basis")
        if not basis_quality["relativistic_basis_name_evidence"] and not args.allow_nonrelativistic_basis:
            log("Custom all-electron basis is verified, but no named relativistically re-contracted basis family was declared; this is a provenance warning, not an all-electron failure", "WARN")

    # Full 4c target calculation seeded by the source orbitals, unless an exact
    # persistent DCB state for this molecular/relativistic target already exists.
    backend_preflight=_relativistic_backend_preflight(mol,args,scf_artifacts)
    log(f"4c backend preflight: zquatev={backend_preflight['zquatev_available']} RDHF={backend_preflight['rdhf_class_available']}","STATE")
    dcb_cache_dir=scf_artifacts
    dhf=None
    dcb_cache_hit=False
    dcb_cache_report={}
    try:
        dhf,dcb_cache_report=_qtaim_load_dcb_cache(dcb_cache_dir,mol,args)
        dcb_cache_hit=dhf is not None
    except Exception as exc:
        dcb_cache_report={"status":"MISS","reason":f"{type(exc).__name__}: {exc}"}
        dhf=None
    _atomic_write_json(artifacts/"dcb_cache_status.json", {
        "schema":"qtaim-dcb-cache-status-v1",
        "status":"HIT" if dcb_cache_hit else "MISS",
        "cache_dir":str(Path(dcb_cache_dir).resolve()),
        "report":dcb_cache_report,
    })
    if dcb_cache_hit:
        log(
            "4c DCB SCF CACHE HIT: reusing exact converged 4c state; "
            f"E={float(dhf.e_tot):.12f} Ha residual={float(dcb_cache_report.get('reconstructed_density_residual',np.nan)):.3e}",
            "CHECKPOINT"
        )
        _atomic_write_json(artifacts/"dcb_cache_reuse.json",dcb_cache_report)
        if str(dcb_cache_report.get("status","")).startswith("PASS_LEGACY"):
            try:
                # Promote the verified legacy cache to the current schema without changing
                # the numerical state, so subsequent QTAIM motor updates remain cheap.
                legacy_manifest = json.loads((scf_artifacts/"manifest.json").read_text(encoding="utf-8"))
                legacy_manifest["schema"] = SCF_CACHE_SCHEMA
                legacy_manifest["scf_engine_revision"] = SCF_ENGINE_REVISION
                legacy_manifest.update(_qtaim_scf_cache_identity(mol,args))
                legacy_manifest["source_input_sha256"] = sha256_file(inp)
                legacy_manifest["reuse_policy"] = "independent_of_qtaim_script_version"
                _atomic_write_json(scf_artifacts/"manifest.json", legacy_manifest)
                log("4c DCB SCF cache promoted from legacy schema to current persistent schema", "CACHE")
            except Exception as _promote_exc:
                log(f"Verified legacy cache could not be promoted (state remains usable): {type(_promote_exc).__name__}: {_promote_exc}", "WARN")
    else:
        if dcb_cache_report:
            _atomic_write_json(artifacts/"dcb_cache_miss.json",dcb_cache_report)
            log(
                "4c DCB SCF CACHE MISS: "
                + "; ".join(str(x) for x in dcb_cache_report.get("reasons",[]))
                + f" | compatibility={dcb_cache_report.get('compatibility',{})}",
                "CACHE"
            )
        if bool(getattr(args,"qtaim_only",False)):
            raise RuntimeError(
                "QTAIM-only requested, but the persistent 4c DCB cache is not valid; "
                "fresh SCF is deliberately forbidden in --qtaim-only mode. "
                f"Cache report: {dcb_cache_report}"
            )
        args._qtaim_warm_dm4=_qtaim_dcb_cache_warm_density(dcb_cache_dir,mol,args,dcb_cache_report)
        with _stage_clock("scf", "build_dhf"):
            dhf=build_dhf(mol,args,scf_artifacts,transfer_dm4)
        args._qtaim_warm_dm4=None
        dhf=_dhf_open_shell_orientation_check(mol,args,scf_artifacts,dhf)
    # Scientific hard boundary: no QTAIM topology/integration is allowed to run
    # until the actual converged 4c reference satisfies the production DCB
    # completeness contract. This is intentionally before dhf_field, X2C projection,
    # CP search, IAS construction, or any basin quadrature.
    dcb_density_completeness=None
    _gate_path=Path(scf_artifacts)/"dcb_completeness_gate.json"
    if dcb_cache_hit and _gate_path.exists():
        try:
            _saved=json.loads(_gate_path.read_text(encoding="utf-8"))
            _gate=_saved.get("gate",_saved)
            if bool(_gate.get("dcb_complete_gate_pass",False)) and bool(_gate.get("fresh_4c_scf_converged",False)):
                dcb_density_completeness=dict(_gate)
                dcb_density_completeness["reused_persisted_gate"]=True
                log("4c DCB density completeness: persisted certified gate reused; expensive activation audit skipped","CACHE")
        except Exception as _exc:
            log(f"Persisted DCB completeness gate unreadable; refreshing once: {type(_exc).__name__}: {_exc}","WARN")
    if dcb_density_completeness is None:
        dcb_density_completeness=_relativistic_density_completeness_gate(
            mol,args,dhf,artifacts=scf_artifacts,phase="pre_qtaim"
        )
        try:
            _atomic_write_json(_gate_path,{"schema":"qtaim-dcb-completeness-gate-v1","gate":dcb_density_completeness,"dcb_cache_identity":_qtaim_scf_cache_identity(mol,args).get("cache_identity"),"script_version":SCRIPT_VERSION})
        except Exception as _exc:
            log(f"Persistent DCB completeness gate write unavailable: {type(_exc).__name__}: {_exc}","WARN")
    _atomic_write_json(artifacts/"qtaim_relativistic_reference_gate.json", {
        "schema":"qtaim-qtaim-relativistic-reference-gate-v1",
        "script_version":SCRIPT_VERSION,
        "release_revision":RELEASE_REVISION,
        "gate":dcb_density_completeness,
        "qtaim_allowed_only_after_gate":bool(dcb_density_completeness.get("dcb_complete_gate_pass",False)),
    })
    log(
        "4c DCB density completeness: "
        f"status_scope={dcb_density_completeness.get('status_scope')} "
        f"interaction={dcb_density_completeness.get('dhf_interaction_requested')} "
        f"converged={dcb_density_completeness.get('fresh_4c_scf_converged')} "
        f"Gaunt={dcb_density_completeness.get('with_gaunt')} "
        f"Breit={dcb_density_completeness.get('with_breit')} "
        f"SSSS={dcb_density_completeness.get('with_ssss')} "
        f"gate={dcb_density_completeness.get('dcb_complete_gate_pass')}",
        "STATE"
    )
    # The SCF product is persistent and independent of QTAIM motor version.
    # On a fresh SCF this writes the reusable checkpoint once; on a cache hit it
    # only verifies/records provenance.
    try:
        dm_dcb_persist=np.asarray(dhf.make_rdm1(),complex)
        if not dcb_cache_hit:
            _qtaim_write_dcb_cache(
                scf_artifacts, mol, args, dhf, dm_dcb_persist
            )
            try:
                dcb_manifest_path=Path(scf_artifacts)/"manifest.json"
                if dcb_manifest_path.exists():
                    _dcbm=json.loads(dcb_manifest_path.read_text(encoding="utf-8"))
                    _dcbm["source_input_sha256"]=sha256_file(inp)
                    _atomic_write_json(dcb_manifest_path,_dcbm)
            except Exception as _dcb_prov_exc:
                log(f"DCB cache source provenance update unavailable: {type(_dcb_prov_exc).__name__}: {_dcb_prov_exc}","WARN")
            log(
                f"4c DCB SCF persistent cache written: {Path(scf_artifacts)/'manifest.json'}",
                "CHECKPOINT"
            )
        else:
            write_json(artifacts/"dcb_cache_verified.json", dcb_cache_report)
    except Exception as exc:
        # Cache persistence is acceleration infrastructure. It cannot invalidate an
        # otherwise valid fresh SCF, but the run records the failure explicitly.
        log(
            f"4c DCB persistent cache write/verify unavailable: {type(exc).__name__}: {exc}",
            "WARN"
        )

    if args.stop_after == "dhf":
        write_json(artifacts/"stage_stop.json", {
            "stop_after":"dhf",
            "dhf_energy_ha":float(dhf.e_tot),
            "dhf_converged":bool(dhf.converged)
        })
        log("STOP_AFTER_DHF: 4c DHF converged and passed stability", "SUCCESS")
        print("STOP_AFTER_DHF:", artifacts)
        return
    # The converged 4c DHF is the relativistic reference state.  The authoritative
    # QTAIM field is the DHF-derived positive-energy X2C reconstruction evaluated
    # with the physical 4c charge operator; native 4c DHF remains an audit state.
    dhf_field=DHFPhysicalDensity4C(mol, dhf.make_rdm1())
    if int(getattr(mol,"spin",0))!=0:
        try:
            _mag=_dhf_open_shell_magnetization_report(mol,dhf.make_rdm1(),dhf_field,args)
            write_json(artifacts/"open_shell_magnetization.json",_mag)
            _msg=(f"4c open-shell magnetization: |M|={_mag['magnitude']:.5f} direction "
                  f"({', '.join(f'{x:+.4f}' for x in np.asarray(_mag['magnetization'])/max(_mag['magnitude'],1e-300))})")
            if _mag.get("linear"):
                _msg+=(f"; angle to the molecular axis {_mag.get('angle_to_axis_deg',float('nan')):.1f} deg; "
                       f"rho changes by up to {_mag.get('axial_symmetry_max_relative_deviation',float('nan')):.1e} "
                       "(relative) under rotations about the axis")
            log(_msg,"CHECK")
            _dev=float(_mag.get("axial_symmetry_max_relative_deviation",0.0) or 0.0)
            if _mag.get("linear") and _dev>1e-2:
                log(f"Kramers-unrestricted reference of a linear molecule that breaks the axial symmetry of the "
                    f"charge density itself (rho changes by up to {_dev:.0e} under rotations about the axis), as for a "
                    "Pi state with one real pi orbital occupied: QTAIM properties refer to this broken-symmetry "
                    "density","WARN")
            elif _mag.get("linear") and _dev>1e-6:
                log("Kramers-unrestricted reference of a linear molecule: the charge density deviates from axial "
                    f"symmetry by {_dev:.1e} (relative) because M is not along the axis; QTAIM properties depend on the "
                    "direction of M (HgH: N(H) differs by 1e-3 e between M along and perpendicular to the axis; "
                    "open_shell_magnetization.json, orientation check above)","WARN")
        except Exception as _mexc:
            log(f"open-shell magnetization report unavailable: {type(_mexc).__name__}: {_mexc}","WARN")
    dhf_qtaim = None
    x2c = None; x2c_transfer = None; rep = None; x2c_qtaim = None
    x2c_density_audit_meta = None

    log("K_Dirac_operator(A) is disabled in production: relativistic QTAIM energy-density/stress-tensor derivation is not yet validated", "STATE")

    def _run_optional_post_hf(x2c_mf, rep_reference):
        method = str(getattr(args, "post_hf", "none")).lower()
        if method == "none":
            return None
        if x2c_mf is None or not bool(getattr(x2c_mf,"converged",False)):
            fail("Post-HF correlation requires a converged X2C-GHF reference; enable automatic X2C reoptimization or provide a validated reference")
        integral_store=getattr(args,"_orca_integral_store",None)
        ao_map=getattr(args,"_ao_map_pyscf_from_orca",None)
        if bool(getattr(args,"post_hf_require_ao_eri",True)):
            if integral_store is None or not integral_store.has("AO_PQRS"):
                fail("Post-HF correlation requires an exact cached ORCA AO_PQRS ERI; rerun with --orca-integral-mode ao or --post-hf ... so the exact AO ERI profile is exported")
            _attach_orca_integrals_to_mf(x2c_mf,mol,args,integral_store,ao_map)
        if bool(getattr(args,"post_hf_require_cached_eri",True)) and getattr(x2c_mf,"_eri",None) is None:
            fail("Post-HF correlation requires cached AO_PQRS ERIs; silent integral recalculation is disabled")
        if method in {"gmp2"}:
            try:
                from pyscf import mp as pyscf_mp
            except Exception as exc:
                fail(f"PySCF MP module unavailable: {exc}")
            if not hasattr(pyscf_mp,"GMP2"):
                fail("Installed PySCF release does not expose GMP2")
            mymp=pyscf_mp.GMP2(x2c_mf,frozen=int(getattr(args,"post_hf_frozen",0)))
            if hasattr(mymp,"max_cycle"):
                mymp.max_cycle=int(getattr(args,"post_hf_max_cycle",80))
            e_corr,t2=mymp.kernel()
            if getattr(mymp,"converged",True) is False:
                fail("GMP2 failed convergence")
            dm1=np.asarray(mymp.make_rdm1(ao_repr=True),complex)
            cc_obj=mymp
            triples=0.0
        elif method in {"gccsd","gccsd_t"}:
            try:
                from pyscf import cc as pyscf_cc
            except Exception as exc:
                fail(f"PySCF coupled-cluster module unavailable: {exc}")
            if not hasattr(pyscf_cc,"GCCSD"):
                fail("Installed PySCF release does not expose GCCSD")
            mycc=pyscf_cc.GCCSD(x2c_mf,frozen=int(getattr(args,"post_hf_frozen",0)))
            mycc.conv_tol=float(getattr(args,"post_hf_conv_tol",1e-9))
            if hasattr(mycc,"max_cycle"):
                mycc.max_cycle=int(getattr(args,"post_hf_max_cycle",80))
            e_corr,t1,t2=mycc.kernel()
            if not mycc.converged:
                fail("GCCSD failed convergence")
            eris=None
            triples=0.0
            if method=="gccsd_t":
                try:
                    eris=mycc.ao2mo(mycc.mo_coeff)
                    triples=float(mycc.ccsd_t(t1=t1,t2=t2,eris=eris))
                except Exception as exc:
                    fail(f"GCCSD(T) triples correction failed: {type(exc).__name__}: {exc}")
                e_corr=float(e_corr)+triples
            try:
                # AO representation is mandatory here. The default GCCSD RDM is MO-space.
                if method=="gccsd_t":
                    from pyscf.cc import gccsd_t_rdm
                    l1,l2=mycc.solve_lambda(t1,t2,eris=eris)
                    dm1=np.asarray(gccsd_t_rdm.make_rdm1(mycc,t1,t2,l1,l2,eris=eris,ao_repr=True),complex)
                else:
                    dm1=np.asarray(mycc.make_rdm1(ao_repr=True),complex)
            except Exception as exc:
                fail(f"Correlated AO 1-RDM construction failed: {type(exc).__name__}: {exc}")
            cc_obj=mycc
        else:
            fail(f"Unsupported post-HF method {method}")

        ov=np.asarray(x2c_mf.get_ovlp(),complex)
        if dm1.shape!=ov.shape:
            fail(f"Correlated AO 1-RDM shape {dm1.shape} does not match X2C overlap {ov.shape}")
        ne=float(np.trace(dm1@ov).real)
        herm=float(np.linalg.norm(dm1-dm1.conj().T)/max(1.0,np.linalg.norm(dm1)))
        idem=float(np.linalg.norm(dm1@ov@dm1-dm1)/max(1.0,np.linalg.norm(dm1)))
        if not np.all(np.isfinite(dm1)) or herm>1e-8:
            fail(f"Correlated AO 1-RDM is invalid: finite={bool(np.all(np.isfinite(dm1)))} herm={herm:.3e}")
        if abs(ne-mol.nelectron)>1e-7:
            fail(f"Correlated AO 1-RDM electron number failed: Tr(DS)={ne:.12f}, target={mol.nelectron}")
        np.save(artifacts/f"{method}_dm1_2c_ao.npy",dm1)
        if hasattr(cc_obj,"make_rdm2"):
            with contextlib.suppress(Exception):
                np.save(artifacts/f"{method}_dm2_2c.npy",np.asarray(cc_obj.make_rdm2(ao_repr=True),complex))
        proxy=SimpleNamespace(mol=x2c_mf.mol,with_x2c=x2c_mf.with_x2c,make_rdm1=lambda: dm1)
        # A correlated 1-RDM is not idempotent (natural occupations between 0 and 1, Coleman 1963):
        # the idempotency gate of reconstruct_x2c_density applies to Slater determinants only, so it is
        # lifted for this call (the function itself is unchanged, which keeps cached X2C inputs valid)
        # and the defect is reported as a measure of correlation.
        _idem_saved=args.idempotency_tol
        try:
            args.idempotency_tol=float("inf")
            rep_corr=reconstruct_x2c_density(proxy,args)
        finally:
            args.idempotency_tol=_idem_saved
        log(f"X2C correlated 1-RDM ({method}): idempotency defect {float(rep_corr.idempotency_error_4c):.3e} "
            "-- a measure of correlation, not an error","CORRELATION")
        rep_corr.projection_diagnostics=dict(rep_corr.projection_diagnostics or {})
        hf_energy=float(x2c_mf.e_tot)
        corr_component=float(e_corr)
        rep_corr.projection_diagnostics.update({
            "correlated_method":method,
            "correlation_energy_ha":corr_component,
            "triples_correction_ha":float(triples),
            "reference_scf_energy_ha":hf_energy,
            "total_energy_ha":hf_energy+corr_component,
            "electron_number_from_dm1":ne,
            "electron_number_error":abs(ne-mol.nelectron),
            "rdm1_hermiticity_error":herm,
            "idempotency_is_diagnostic_only":True,
            "idempotency_diagnostic":idem,
            "rdm1_representation":"2c_AO_spinorbital",
        })
        write_json(artifacts/f"{method}_summary.json",rep_corr.projection_diagnostics)
        log(f"{method.upper()} converged: Ecorr={corr_component:.12e} Ha; Tr(DS)={ne:.10f}; herm={herm:.3e}; idempotency diagnostic={idem:.3e}","CORRELATION")
        return {"method":method,"cc":cc_obj,"rep":rep_corr,"field":PhysicalDensity4C(rep_corr),"dm1_2c":dm1,"e_corr":corr_component,"e_triples":float(triples)}

    def _qtaim_state_fingerprint(state_name, field_obj, dm_obj):
        """Fingerprint all inputs that can affect a QTAIM state checkpoint.

        This is deliberately stricter than a filename-based cache: a checkpoint
        is reusable only when the source input, density matrix, QTAIM numerical
        settings, and state/field representation all agree.
        """
        dm=np.asarray(dm_obj)
        cfg={
            "scientific_state_contract_revision":QTAIM_STATE_SCIENTIFIC_CONTRACT_REVISION,
            "density_contract_revision":QTAIM_DENSITY_CONTRACT_REVISION,
            "state":str(state_name),
            **({"pair_density_identity":str(args._qtaim_pair_density_identity)}
               if getattr(args,"_qtaim_pair_density_identity",None) else {}),
            "grid_level":int(args.grid_level),
            "quad_margin":float(args.quad_margin),
            "quad_rtol":float(args.quad_rtol),
            "quad_atol":float(args.quad_atol),
            "quad_property_tol":float(args.quad_property_tol),
            "boundary_bisect_tol":float(args.boundary_bisect_tol),
            "boundary_min_samples":int(args.boundary_min_samples),
            "boundary_strategy":str(args.qtaim_boundary_strategy),
            "boundary_fast_cap":int(args.qtaim_boundary_fast_cap),
            "boundary_fallback_cap":int(args.qtaim_boundary_fallback_cap),
            "convergence_reuse_boundary":bool(args.qtaim_convergence_reuse_boundary),
            "cp_grad_tol":float(args.cp_grad_tol),
            "cp_eig_tol":float(args.cp_eig_tol),
            "cp_duplicate_tol":float(args.cp_duplicate_tol),
            "cp_pair_directed_enabled":bool(getattr(args,"cp_pair_directed_enabled",True)),
            "cp_pair_directed_points":int(getattr(args,"cp_pair_directed_points",65)),
            "cp_pair_directed_diatomic_fastpath":bool(getattr(args,"cp_pair_directed_diatomic_fastpath",True)),
            "cp_pair_directed_max_pairs":int(getattr(args,"cp_pair_directed_max_pairs",64)),
            "cp_seed_spacings":list(map(float,args.cp_seed_spacings)),
            "ias_envelope_rho_tol":float(getattr(args,"ias_envelope_rho_tol",0.0)),
            "qtaim_authoritative_domain_contract":_qtaim_authoritative_domain_contract(args),
            "ias_adaptive":bool(getattr(args,"ias_adaptive",True)),
            "qtaim_compact_oneshot_ias":bool(getattr(args,"qtaim_compact_oneshot_ias",True)),
            "ias_target_spacing":float(args.ias_target_spacing),
            "ias_flux_rms_tol":float(args.ias_flux_rms_tol),
            "ias_flux_p95_tol":float(args.ias_flux_p95_tol),
            "ias_flux_area_tol":float(args.ias_flux_area_tol),
            "qtaim_state":str(args.qtaim_state),
            "ias_mesh_schema":IAS_MESH_SCHEMA,
            "qtaim_volume_rho_threshold":float(args.qtaim_volume_rho_threshold),
            "qtaim_volume_convergence_exclude":bool(args.qtaim_volume_convergence_exclude),
            "qtaim_production_require_triangle_flux_qc":bool(args.qtaim_production_require_triangle_flux_qc),
            "quad_property_rel_tol":float(args.quad_property_rel_tol),
            "quad_property_abs_tol":float(args.quad_property_abs_tol),
            "ias_surface_identity_rms_tol":float(args.ias_surface_identity_rms_tol),
            "ias_surface_identity_hausdorff_tol":float(args.ias_surface_identity_hausdorff_tol),
            "ias_surface_identity_normal_tol_deg":float(args.ias_surface_identity_normal_tol_deg),
            "ias_adaptive_angular_spacing":bool(getattr(args,"ias_adaptive_angular_spacing",True)),
            "ias_angular_spacing_safety":float(getattr(args,"ias_angular_spacing_safety",1.05)),
            "ias_local_spacing_outlier_p95_factor":float(getattr(args,"ias_local_spacing_outlier_p95_factor",1.35)),
            "ias_mesh_update_mode":str(getattr(args,"ias_mesh_update_mode","bcp_gradient_regeneration")),
            "ias_production_allow_conforming_edge_refinement":bool(getattr(args,"ias_production_allow_conforming_edge_refinement",False)),
            "ias_gradient_regeneration_factor":float(getattr(args,"ias_gradient_regeneration_factor",2.0)),
            "ias_gradient_regeneration_max_angular_points":int(getattr(args,"ias_gradient_regeneration_max_angular_points",DEFAULTS["ias_gradient_regeneration_max_angular_points"])),
            "ias_gradient_regeneration_max_growth_levels":int(getattr(args,"ias_gradient_regeneration_max_growth_levels",48)),
            "ias_gradient_regeneration_max_vertices":int(getattr(args,"ias_gradient_regeneration_max_vertices",32768)),
            "qtaim_ias_integration_max_growth_levels":int(getattr(args,"qtaim_ias_integration_max_growth_levels",48)),
            "ias_min_angular_separation_fraction":float(getattr(args,"ias_min_angular_separation_fraction",0.25)),
            "ias_min_triangle_angle_deg":float(getattr(args,"ias_min_triangle_angle_deg",18.0)),
            "ias_surface_identity_min_consecutive":int(getattr(args,"ias_surface_identity_min_consecutive",2)),
            "ias_dp54_tail_gradient_stop":float(getattr(args,"ias_dp54_tail_gradient_stop",1e-9)),
            "ias_dp54_tail_min_radius":float(getattr(args,"ias_dp54_tail_min_radius",5.0)),
            "ias_dp54_tail_root_bisection_steps":int(getattr(args,"ias_dp54_tail_root_bisection_steps",20)),
            "ias_dp54_tail_root_bisection_tol":float(getattr(args,"ias_dp54_tail_root_bisection_tol",1e-8)),
            # IAS construction choices that change the surface itself.  Old
            # checkpoints (RK2 + chord interpolation, r0=0.0375) must not be reused.
            "ias_geometry_contract_revision":IAS_GEOMETRY_CONTRACT_REVISION,
            "ias_gradient_path_integrator":str(getattr(args,"ias_gradient_path_integrator","dp54")),
            "ias_bcp_ring_radius":float(getattr(args,"ias_bcp_ring_radius",0.0025)),
            "ias_path_spline_resampling":bool(getattr(args,"ias_path_spline_resampling",True)),
            "ias_dp54_max_step":float(getattr(args,"ias_dp54_max_step",0.15)),
            "ias_dp54_atol":float(getattr(args,"ias_dp54_atol",2e-8)),
            "ias_dp54_rtol":float(getattr(args,"ias_dp54_rtol",2e-7)),
            "shell_envelope_policy_revision":QTAIM_SHELL_ENVELOPE_POLICY_REVISION,
        }
        h=hashlib.sha256()
        h.update(Path(inp).read_bytes())
        h.update(np.ascontiguousarray(dm).view(np.uint8).tobytes())
        h.update(json.dumps(cfg,sort_keys=True,separators=(",",":"),default=str).encode())
        return h.hexdigest(),cfg

    # Production checkpoints are reused only when written by this exact script
    # version (the ray/IAS acceptance contract is part of the version).
    CHECKPOINT_COMPATIBLE_SCRIPT_VERSIONS = {SCRIPT_VERSION}

    def _file_record(path: Path) -> dict:
        path = Path(path)
        return {
            "path": str(path),
            "exists": bool(path.exists()),
            "size_bytes": int(path.stat().st_size) if path.exists() else 0,
            "sha256": sha256_file(path) if path.exists() else None,
        }

    def _state_checkpoint_manifest(state_dir: Path, state_name: str, state_fp: str, stages: dict, extra=None):
        payload = {
            "schema": CHECKPOINT_SCHEMA,
            "script_version": SCRIPT_VERSION,
            "state": state_name,
            "state_fingerprint": state_fp,
            "scientific_state_contract_revision": QTAIM_STATE_SCIENTIFIC_CONTRACT_REVISION,
            "density_contract_revision": QTAIM_DENSITY_CONTRACT_REVISION,
            "property_contract_revision": QTAIM_PROPERTY_CONTRACT_REVISION,
            "stages": dict(stages),
            "artifacts": {},
        }
        for name in (
            "checkpoint.json", "critical_points.json", "topology.json", "basin_checkpoint.npz",
            "basin_meta.json", "properties.json", "integral_qc.json", "flux_validation.json",
            "quadrature_convergence.json", "ias_mesh.npz", "ias_mesh_meta.json",
            "ias_mesh_convergence.json", "ias_manifest.json", "atomic_properties.json",
            "atomic_properties_manifest.json", "molecular_graph.json", "x2c_density_spatial_audit.json",
            "qtaim_property_capabilities.json", "critical_point_properties.json", "critical_point_properties.csv",
            "extended_atomic_properties.json", "ias_surface_properties.json", "ias_independent_triangle_flux_audit.json",
            "atomic_properties.csv", "delocalization_pairs.csv", "atomic_qtaim.csv", "pair_DI.csv",
            "results_manifest.json", "properties_manifest.json",
        ):
            p = state_dir / name
            if p.exists(): payload["artifacts"][name] = _file_record(p)
        if extra: payload.update(extra)
        _atomic_write_json(state_dir / "checkpoint_manifest.json", payload)
        return payload

    def _write_root_checkpoint_manifest():
        """Persist a single canonical index of all QTAIM state checkpoints.

        The root manifest is intentionally small; detailed file provenance lives in each
        qtaim_<state>/checkpoint_manifest.json.
        """
        root = Path(artifacts)
        states = {}
        for d in sorted(root.glob("qtaim_*")):
            if not d.is_dir(): continue
            m = d / "checkpoint_manifest.json"
            if m.exists():
                try: states[d.name] = json.loads(m.read_text(encoding="utf-8"))
                except Exception: states[d.name] = {"schema": CHECKPOINT_SCHEMA, "read_error": True}
        payload = {
            "schema": "qtaim-root-checkpoint-manifest-v1",
            "script_version": SCRIPT_VERSION,
            "artifact_root": str(root.resolve()),
            "states": states,
        }
        _atomic_write_json(root / "qtaim_checkpoint_manifest.json", payload)
        return payload

    def _write_qtaim_checkpoint(state_dir, state_fp, stages, extra=None):
        payload={
            "fingerprint":state_fp,
            "stages":stages,
            "script_version":SCRIPT_VERSION,
            "script_sha256":_script_sha256(),
            "config_schema_sha256":_config_schema_fingerprint(args),
            "scientific_state_contract_revision":QTAIM_STATE_SCIENTIFIC_CONTRACT_REVISION,
            "density_contract_revision":QTAIM_DENSITY_CONTRACT_REVISION,
            "property_contract_revision":QTAIM_PROPERTY_CONTRACT_REVISION,
            "cache_compatibility_policy":QTAIM_CACHE_COMPATIBILITY_POLICY,
            "checkpoint_schema":CHECKPOINT_SCHEMA,
        }
        if extra: payload.update(extra)
        _atomic_write_json(state_dir/"checkpoint.json",payload)
        state_name = state_dir.name.replace("qtaim_", "", 1)
        _state_checkpoint_manifest(state_dir, state_name, state_fp, stages)
        _write_root_checkpoint_manifest()

    def _checkpoint_is_valid(state_dir, state_fp, current_fp_cfg=None):
        cp=state_dir/"checkpoint.json"
        if not cp.exists():
            return False,{"status":"MISS","reason":"checkpoint_missing"}
        try:
            data=json.loads(cp.read_text(encoding="utf-8"))
            schema=data.get("checkpoint_schema")
            if schema != CHECKPOINT_SCHEMA:
                return False,{"status":"INVALID","reason":"checkpoint_schema_mismatch","stored":schema,"expected":CHECKPOINT_SCHEMA}
            stored_contract=data.get("scientific_state_contract_revision")
            if stored_contract not in (None, QTAIM_STATE_SCIENTIFIC_CONTRACT_REVISION):
                return False,{"status":"INVALID","reason":"scientific_contract_mismatch","stored":stored_contract,"expected":QTAIM_STATE_SCIENTIFIC_CONTRACT_REVISION}
            stored_density_contract=data.get("density_contract_revision")
            if stored_density_contract not in (None, QTAIM_DENSITY_CONTRACT_REVISION):
                return False,{"status":"INVALID","reason":"density_contract_mismatch","stored":stored_density_contract,"expected":QTAIM_DENSITY_CONTRACT_REVISION}
            if data.get("fingerprint")!=state_fp:
                stored_cfg=data.get("fingerprint_config")
                if isinstance(stored_cfg,dict) and isinstance(current_fp_cfg,dict):
                    excluded={
                        "grid_block_size","grid_rk_step","grid_trust_radius",
                        "grid_max_steps","grid_gradient_floor",
                        "x2c_density_audit_samples","grid_convergence_cache_schema",
                        "field_class",
                    }
                    norm_stored={k:v for k,v in stored_cfg.items() if k not in excluded}
                    norm_current={k:v for k,v in current_fp_cfg.items() if k not in excluded}
                    if norm_stored==norm_current:
                        data["fingerprint"]=state_fp
                        data["fingerprint_config"]=dict(current_fp_cfg)
                        data["legacy_execution_fingerprint_migrated"]=True
                        _atomic_write_json(cp,data)
                        log(
                            "QTAIM checkpoint scientific identity migration: "
                            "legacy execution-only fingerprint fields removed; "
                            "scientific state preserved",
                            "CHECKPOINT"
                        )
                        return True,data
                stored_fp=data.get("fingerprint")
                return False,{"status":"INVALID","reason":"scientific_fingerprint_mismatch",
                               "stored_fingerprint":stored_fp,"current_fingerprint":state_fp}
            return True,data
        except Exception as exc:
            return False,{"status":"INVALID","reason":f"checkpoint_parse_error:{type(exc).__name__}:{exc}"}

    def _save_basin_checkpoint(state_dir, basin):
        _atomic_savez_compressed(
            state_dir/"basin_checkpoint.npz",
            coords=basin.coords, weights=basin.weights, assigned=basin.assigned,
            boundary_points=basin.boundary_points, boundary_pairs=basin.boundary_pairs,
            boundary_side_lo=np.asarray(basin.boundary_side_lo if basin.boundary_side_lo is not None else np.empty((0,3))),
            boundary_side_hi=np.asarray(basin.boundary_side_hi if basin.boundary_side_hi is not None else np.empty((0,3))),
            min_step=np.array([basin.min_step]), max_step=np.array([basin.max_step]),
            mean_steps=np.array([basin.mean_steps]), max_steps=np.array([basin.max_steps]),
            path_length_mean=np.array([basin.path_length_mean]), cell_count=np.array([basin.cell_count]),
            unresolved_fraction=np.array([basin.unresolved_fraction])
        )
        test = _load_basin_checkpoint(state_dir)
        if len(test.coords) != len(basin.coords) or len(test.assigned) != len(basin.assigned):
            fail("Basin checkpoint write/read verification failed: shape mismatch")

    def _load_basin_checkpoint(state_dir):
        path = state_dir / "basin_checkpoint.npz"
        with np.load(path, allow_pickle=False) as z:
            return BasinResult(
                coords=np.asarray(z["coords"]),
                weights=np.asarray(z["weights"]),
                assigned=np.asarray(z["assigned"], np.int32),
                boundary_points=np.asarray(z["boundary_points"]),
                boundary_pairs=np.asarray(z["boundary_pairs"], np.int32),
                boundary_side_lo=np.asarray(z["boundary_side_lo"]) if "boundary_side_lo" in z.files else np.empty((0,3),float),
                boundary_side_hi=np.asarray(z["boundary_side_hi"]) if "boundary_side_hi" in z.files else np.empty((0,3),float),
                unresolved_fraction=float(z["unresolved_fraction"][0]),
                min_step=float(z["min_step"][0]),
                max_step=float(z["max_step"][0]),
                mean_steps=float(z["mean_steps"][0]),
                max_steps=int(z["max_steps"][0]),
                path_length_mean=float(z["path_length_mean"][0]),
                cell_count=int(z["cell_count"][0]),
            )

    def _ias_mesh_summary(meshes):
        vertices=sum(len(np.asarray(m["vertices"])) for m in meshes)
        triangles=sum(len(np.asarray(m["triangles"])) for m in meshes)
        return int(vertices),int(triangles),sorted([list(map(int,m["pair"])) for m in meshes])

    def _validate_ias_mesh_checkpoint(state_dir,state_fp,basin=None,strict=False,require_convergence_record=True):
        """Delegate to the sole module-global IAS checkpoint validator."""
        return _validate_ias_mesh_checkpoint_literature(
            state_dir, state_fp, args, basin=basin, strict=strict,
            require_convergence_record=require_convergence_record
        )


    def _build_and_cache_ias_mesh(basin, state_dir, args, state_fp, field_obj=None):
        """Literature-aligned IAS builder with deterministic strict state.

        The IAS is the authoritative production geometry for basin quadrature.
        Rodríguez/Chevreau grid partitioning is independent audit infrastructure, not production.
        The IAS is refined by triangle quality,
        zero-flux residuals and surface identity.  It is not claimed to reproduce
        proprietary AIMAll internals.
        """
        # The previous v108 implementation used local branch variables that could
        # remain undefined when resuming an IAS checkpoint.  Initialize all state
        # explicitly before entering refinement.

        # Reuse the v108 algorithm by executing its body under deterministic state.
        # This function is replaced below at load time by the hardened implementation
        # in `_run_adaptive_ias_refinement`, which has identical mesh schema semantics.
        # Pass the exact molecular coordinates into the IAS path generator so its
        # integration-domain stopping criterion is tied to the same nuclei used by
        # the ray integrator. This is geometry metadata only; the density remains
        # the already-certified DHF-derived positive-energy X2C physical density.
        args._qtaim_mol_coords=np.asarray(mol.atom_coords(),float)
        return _run_adaptive_ias_refinement(basin,state_dir,args,state_fp,field_obj,mol)

    # Initialize the enclosing status before any nested QTAIM state function can
    # close over it.  The final scientific status is aggregated only after all
    # authoritative gates are known; intermediate state ledgers must therefore
    # use an explicit non-final sentinel rather than an unbound closure variable.
    scientific_status = "PENDING_FINAL_AGGREGATION"

    def _qtaim_ias_complex_density_audit_if_requested(field_obj, rep_obj, final_meshes):
        """Keep the full IAS complex-density check opt-in in the production fast path."""
        enabled=bool(
            getattr(args,"qtaim_x2c_density_contract_audit",False)
            or str(getattr(args,"qtaim_execution_profile","production")).lower()=="forensic"
        )
        if enabled:
            return _qtaim_ias_complex_density_audit(field_obj,rep_obj,final_meshes,args)
        return {
            "schema":"qtaim-ias-complex-density-audit-v1",
            "status":"DEFERRED_PRODUCTION_FAST",
            "PASS":None,
            "CERTIFIED":False,
            "required_for_release":False,
            "deferred":True,
            "samples":0,
            "reason":"redundant_after_production_field_witness",
        }

    _mol_nuclei=mol

    def run_qtaim_state(state_name, field_obj, dm_obj, rep_obj=None):
        # ``mol`` is the attractor view used by all QTAIM steps: the nuclei, plus one
        # pseudo-atom per non-nuclear attractor once the CP search has found any.
        mol=_mol_nuclei
        _qtaim_apply_main_native_thread_policy(args,stage=f"qtaim_{state_name}")
        state_dir=artifacts/f"qtaim_{state_name}"
        state_dir.mkdir(parents=True,exist_ok=True)
        state_backend_contract={
            "schema":"qtaim-state-backend-contract-v1",
            "script_version":SCRIPT_VERSION,
            "release_revision":RELEASE_REVISION,
            "state":str(state_name),
            "requested_backend":str(getattr(args,"qtaim_primary_basin_backend","ias_auto")),
            "effective_backend":str(getattr(args,"_qtaim_effective_primary_backend",getattr(args,"qtaim_primary_basin_backend","ias_auto"))),
            "density_injection":"PhysicalDensity4C(reconstructed_positive_energy_state)",
            "density_definition":"Re(Psi^dagger D4 Psi)",
            "relativistic_reference_gate":"relativistic_density_completeness.json",
            "relativistic_reference_scope":"COMPLETE_WITHIN_DCB_NO_PAIR_NONRADIATIVE_SCOPE",
            "field_injection_witness":"qtaim_field_injection_witness.json",
            "grid_role":"AUDIT_ONLY" if str(getattr(args,"_qtaim_effective_primary_backend","ias_auto"))=="ias_auto" else "EXPLICIT_PRODUCTION",
        }
        _atomic_write_json(state_dir/"basin_backend_contract.json",state_backend_contract)
        args._qtaim_state_dir = str(state_dir)
        state_fp,fp_cfg=_qtaim_state_fingerprint(state_name,field_obj,dm_obj)
        args._qtaim_active_state_fp=str(state_fp)
        valid,ckpt=_checkpoint_is_valid(state_dir,state_fp,fp_cfg) if args.restart else (False,{"status":"DISABLED","reason":"restart_disabled"})
        t_qtaim=time.perf_counter()
        log(f"QTAIM[{state_name}] START", "QTAIM")
        if not valid:
            log(
                f"QTAIM[{state_name}] checkpoint validation: "
                f"{ckpt.get('reason',ckpt.get('status','MISS'))}",
                "CHECKPOINT"
            )
        # Prove the exact field object injected into the production QTAIM state
        # before CP/IAS. The witness is cached, but its identity is bound to the
        # current state fingerprint so stale density evidence cannot be reused.
        try:
            prod_pts=_independent_density_audit_points(mol,args)
            field_witness=_qtaim_field_injection_witness(
                field_obj,mol,args,state_dir,points=prod_pts,label=f"qtaim_state:{state_name}"
            )
            args._qtaim_field_injection_witness=dict(field_witness or {})
            if args.strict and not field_witness.get("PASS",False):
                fail(f"QTAIM[{state_name}] field injection witness failed")
        except Exception:
            raise

        # Fast path: a fully completed state with an identical fingerprint is
        # reused. This mirrors mature QTAIM workflows: completed expensive
        # stages are not recomputed merely because the parent process restarted.
        required=("critical_points.json","topology.json","molecular_graph.json","basin_checkpoint.npz",
           "basin_meta.json","properties.json","atomic_properties.json","atomic_properties_manifest.json",
           "atomic_properties.csv","delocalization_pairs.csv","properties_manifest.json","results_manifest.json",
           "integral_qc.json","flux_validation.json","quadrature_convergence.json")
        if getattr(args,"qtaim_ias_mesh_reuse",True):
            required=required+("ias_mesh.npz","ias_mesh_meta.json","ias_mesh_convergence.json")
        missing_required=[f for f in required if not (state_dir/f).exists()]
        complete_candidate = (
            valid
            and ckpt.get("scientific_state_contract_revision") in (None, QTAIM_STATE_SCIENTIFIC_CONTRACT_REVISION)
            and ckpt.get("density_contract_revision") in (None, QTAIM_DENSITY_CONTRACT_REVISION)
            and ckpt.get("property_contract_revision") in (None,QTAIM_PROPERTY_CONTRACT_REVISION)
            and ckpt.get("stages",{}).get("complete",False)
            and not missing_required
        )
        if valid and not complete_candidate:
            log(
                f"QTAIM[{state_name}] complete checkpoint candidate rejected: "
                f"missing_required={missing_required}; stages={ckpt.get('stages',{})}; "
                f"property_contract={ckpt.get('property_contract_revision')!r}",
                "CHECKPOINT"
            )
        if complete_candidate:
            try:
                rm=json.loads((state_dir/"results_manifest.json").read_text(encoding="utf-8"))
                am=json.loads((state_dir/"atomic_properties_manifest.json").read_text(encoding="utf-8"))
                if rm.get("state_fingerprint") not in (None,state_fp):
                    complete_candidate=False
                    log(f"QTAIM[{state_name}] complete checkpoint rejected: results_manifest state fingerprint mismatch","CHECKPOINT")
                if am.get("state_fingerprint") not in (None,state_fp):
                    complete_candidate=False
                    log(f"QTAIM[{state_name}] complete checkpoint rejected: atomic_properties_manifest state fingerprint mismatch","CHECKPOINT")
                rm_status=str(rm.get("scientific_status",""))
                if args.strict and rm_status and "PASS" not in rm_status:
                    complete_candidate=False
                    log(f"QTAIM[{state_name}] complete checkpoint rejected: stored scientific_status={rm_status!r}","CHECKPOINT")
            except Exception as exc:
                complete_candidate=False
                log(f"QTAIM[{state_name}] complete checkpoint rejected: canonical result ledger unreadable: {type(exc).__name__}: {exc}","CHECKPOINT")
        if complete_candidate and str(getattr(args,"qtaim_primary_basin_backend","ias_auto")) == "ias_auto":
            try:
                stored_backend=json.loads((state_dir/"basin_meta.json").read_text(encoding="utf-8")).get("backend")
                if stored_backend != "ias_first_ray_quadrature":
                    complete_candidate=False
                    log(f"QTAIM[{state_name}] complete checkpoint rejected: stored basin backend={stored_backend!r}, IAS-first production requires ias_first_ray_quadrature", "CHECKPOINT")
            except Exception as exc:
                complete_candidate=False
                log(f"QTAIM[{state_name}] complete checkpoint rejected: basin_meta unreadable for IAS-first contract: {type(exc).__name__}: {exc}", "CHECKPOINT")
        if complete_candidate:
            mesh_ok=True; mesh_diag={}
            if getattr(args,"qtaim_ias_mesh_reuse",True):
                mesh_ok,mesh_diag=_validate_ias_mesh_checkpoint(state_dir,state_fp,basin=None,strict=False)
                if not mesh_ok:
                    log(f"QTAIM[{state_name}] complete checkpoint rejected due to IAS mesh validation: {mesh_diag}","WARN")
            if mesh_ok:
                log(f"QTAIM[{state_name}] CHECKPOINT HIT: complete state + persistent IAS provenance verified", "CHECKPOINT")
                cps=[CriticalPoint(**c) for c in json.loads((state_dir/"critical_points.json").read_text())]
                args._qtaim_cps_cache=cps
                args._qtaim_bcp_ias_seed_cache=None
                topo=json.loads((state_dir/"topology.json").read_text())
                basin=_load_basin_checkpoint(state_dir)
                props=json.loads((state_dir/"properties.json").read_text())
                if basin is not None:
                    props={str(k):v for k,v in _qtaim_bader_volume_backfill(field_obj,basin,{int(k):v for k,v in props.items()},state_dir).items()}
                qc=json.loads((state_dir/"integral_qc.json").read_text())
                flux=json.loads((state_dir/"flux_validation.json").read_text())
                convergence=json.loads((state_dir/"quadrature_convergence.json").read_text())
                if bool(getattr(args,"qtaim_checkpoint_require_scientific_pass",True)) and args.strict:
                    conv_pass=bool(isinstance(convergence,list) and convergence and convergence[-1].get("PASS",False))
                    flux_pass=bool(flux.get("PASS",False) and flux.get("surface_source") in {"final_ias_mesh","ias_construction_certificate"})
                    qc_pass=bool(qc.get("PASS_electron_number",False) and qc.get("PASS_charge",False) and qc.get("PASS_laplacian",False) and not qc.get("per_atom_LI_DI_failures",[]))
                    if not (conv_pass and flux_pass and qc_pass):
                        log(f"QTAIM[{state_name}] complete checkpoint rejected: stored scientific QC is not PASS (convergence={conv_pass}, flux={flux_pass}, integral_qc={qc_pass})","CHECKPOINT")
                    else:
                        if not (state_dir/"qtaim_property_capabilities.json").exists() or not (state_dir/"ias_surface_properties.json").exists() or not (state_dir/"extended_atomic_properties.json").exists():
                            suite=_qtaim_run_optional_property_suite(field_obj,basin,dm_obj,mol,cps,state_dir,flux,convergence,args,topo.get("bcp_connectivity",[]))
                        return {"counts":topo["counts"],"poincare_hopf":topo["poincare_hopf"],"basin_meta":json.loads((state_dir/"basin_meta.json").read_text()),"props":{int(k):v for k,v in props.items()},"qc":qc,"flux":flux,"convergence":convergence,"field":field_obj,"basin":basin,"critical_points":cps}
                else:
                    if not (state_dir/"qtaim_property_capabilities.json").exists() or not (state_dir/"ias_surface_properties.json").exists() or not (state_dir/"extended_atomic_properties.json").exists():
                        suite=_qtaim_run_optional_property_suite(field_obj,basin,dm_obj,mol,cps,state_dir,flux,convergence,args,topo.get("bcp_connectivity",[]))
                    return {"counts":topo["counts"],"poincare_hopf":topo["poincare_hopf"],"basin_meta":json.loads((state_dir/"basin_meta.json").read_text()),"props":{int(k):v for k,v in props.items()},"qc":qc,"flux":flux,"convergence":convergence,"field":field_obj,"basin":basin,"critical_points":cps}

        nuclei=mol.atom_coords()
        stages=ckpt.get("stages",{}) if valid else {}
        # Property implementation is downstream of the scientific basin geometry.
        # A property-contract change must invalidate only properties and downstream
        # QC/finalization, never an already validated CP/IAS/basin state.
        if valid and ckpt.get("property_contract_revision") not in (None,QTAIM_PROPERTY_CONTRACT_REVISION):
            for k in ("properties","qc","convergence","complete"):
                stages[k]=False
            log(
                f"QTAIM[{state_name}] property contract changed; preserving validated "
                f"topology/IAS/basin stages and recomputing only downstream property/QC stages "
                f"(stored={ckpt.get('property_contract_revision')!r}, current={QTAIM_PROPERTY_CONTRACT_REVISION!r})",
                "CHECKPOINT"
            )
        # Adaptive IAS v3 needs the certified volume-side brackets persisted with
        # the basin checkpoint. Older basin checkpoints cannot safely refine the
        # IAS, so invalidate only the basin-and-downstream stages and rebuild them.
        if stages.get("basin",False) and bool(getattr(args,"ias_adaptive",True)):
            try:
                btmp=_load_basin_checkpoint(state_dir)
                blo=np.asarray(btmp.boundary_side_lo if btmp.boundary_side_lo is not None else np.empty((0,3)))
                bhi=np.asarray(btmp.boundary_side_hi if btmp.boundary_side_hi is not None else np.empty((0,3)))
                if blo.shape!=np.asarray(btmp.boundary_points).shape or bhi.shape!=np.asarray(btmp.boundary_points).shape:
                    log(f"QTAIM[{state_name}] old basin checkpoint lacks IAS refinement brackets; rebuilding basin boundary once for adaptive IAS","CHECKPOINT")
                    for k in ("basin","properties","qc","flux","complete"):
                        stages[k]=False
            except Exception:
                stages["basin"]=False
        if not stages.get("nuclear_density",False):
            rho_n=field_obj.scalar_value(nuclei)
            log(f"QTAIM[{state_name}] nuclear density check done in {time.perf_counter()-t_qtaim:.2f}s", "QTAIM")
            if np.any(~np.isfinite(rho_n)) or np.any(rho_n < -args.density_negative_tol):
                fail(f"{state_name.upper()} density failed nuclear positivity/finite checks")
            stages["nuclear_density"]=True
            _write_qtaim_checkpoint(state_dir,state_fp,stages,{"fingerprint_config":fp_cfg})

        # Stage 1: topology/CP -- reusable independently after interruption.
        if stages.get("topology",False) and not all((state_dir/f).exists() for f in ("critical_points.json","topology.json")):
            # a checkpoint that says 'topology done' while its files are gone (removed by a cleanup after an earlier
            # failure: N2 + 0.4 A, Miztli) is redone from the topology on, instead of failing on the missing file
            log(f"QTAIM[{state_name}] checkpoint lists the topology but critical_points.json/topology.json are missing: "
                "topology and the stages after it are computed again","CHECKPOINT")
            for k in ("topology","ias_mesh","basin","flux","properties","qc","convergence","complete"):
                stages[k]=False
        if not stages.get("topology",False):
            t_stage=time.perf_counter()
            cps=find_cps(field_obj,mol,args)
            mol=getattr(find_cps,"last_mol",mol)
            args._qtaim_mol=mol
            args._qtaim_cps_cache=cps
            args._qtaim_bcp_ias_seed_cache=None
            counts,ph=poincare_hopf(cps)
            elapsed=time.perf_counter()-t_stage; args._qtaim_profile["topology_cp"]=float(elapsed); log(f"QTAIM[{state_name}] topology/CP done in {elapsed:.2f}s", "QTAIM")
            write_json(state_dir/"critical_points.json",[asdict(c) for c in cps])
            graph=_build_molecular_graph(cps,mol)
            write_json(state_dir/"molecular_graph.json",graph)
            write_json(state_dir/"topology.json",{
                "counts":counts,
                "poincare_hopf":ph,
                "seed_inventory":find_cps.last_inventory,
                "bcp_connectivity":getattr(find_cps,"last_bcp_diagnostics",[]),
                "cp_inventory_recovery":getattr(find_cps,"last_recovery",[]),
                "cp_inventory_stability":getattr(find_cps,"last_inventory_stability",None),
                "molecular_graph_schema":MOLECULAR_GRAPH_SCHEMA
            })
            stages["topology"]=True
            _write_qtaim_checkpoint(state_dir,state_fp,stages,{"fingerprint_config":fp_cfg})
        else:
            cps=[CriticalPoint(**c) for c in json.loads((state_dir/"critical_points.json").read_text())]
            _nna=sorted([c for c in cps if c.cp_type=="NCP" and c.atoms is not None and int(c.atoms[0])>=int(mol.natm)],
                        key=lambda c:int(c.atoms[0]))
            if _nna:
                mol=QTAIMAttractorMolecule(mol,[c.position for c in _nna])
            args._qtaim_mol=mol
            args._qtaim_cps_cache=cps
            args._qtaim_bcp_ias_seed_cache=None
            topo=json.loads((state_dir/"topology.json").read_text())
            counts,ph=topo["counts"],topo["poincare_hopf"]

            # Runtime rehydration contract: topology checkpoint restoration recreates the
            # canonical NACP endpoint registry as transient authority state.  The registry
            # is deterministically derived from the restored CP inventory + current molecule,
            # so it does not need to be serialized as a second source of truth.  This closes
            # the r5 Maple failure where CPs were restored but strict GradRho tracing started
            # with no _qtaim_nuclear_attractor_registry and therefore failed immediately.
            _nacp_positions,_nacp_registry=_qtaim_build_nuclear_attractor_registry(
                cps,mol,args,strict=bool(getattr(args,"strict",False))
            )
            _nacp_records=list((_nacp_registry or {}).get("records",[]) or [])
            log(
                f"QTAIM canonical NACP endpoint registry REHYDRATED from topology checkpoint: "
                f"atoms={len(_nacp_records)}/{mol.natm} "
                f"max_displacement={max([float(r.get('nuclear_displacement',0.0)) for r in _nacp_records],default=0.0):.6e} "
                f"authority=NACP strict={bool(getattr(args,'strict',False))}",
                "CHECKPOINT"
            )
            log(f"QTAIM[{state_name}] CHECKPOINT HIT: topology/CP reused", "CHECKPOINT")

        if args.strict:
            if int(counts.get("NCP",0)) != int(mol.natm): fail(f"QTAIM topology preflight failed: NCP={counts.get('NCP',0)} natm={mol.natm}")
            if int(ph) != 1:
                if not bool(getattr(args,"qtaim_incomplete_topology_continue",True)):
                    fail(f"QTAIM topology preflight failed: Poincare-Hopf={ph} counts={counts}")
                if not getattr(args,"_qtaim_topology_incomplete",None):
                    args._qtaim_topology_incomplete={"poincare_hopf":int(ph),"counts":dict(counts)}
                log(f"QTAIM[{state_name}] topology incomplete (Poincare-Hopf={ph}); basins by label-PROAIM","WARN")
        _n_nna=int(mol.natm-mol.base_natm) if isinstance(mol,QTAIMAttractorMolecule) else 0
        log(f"QTAIM[{state_name}] topology preflight PASS: counts={counts} PH={ph}"
            +(f" (NCP includes {_n_nna} non-nuclear attractor pseudo-atom(s) NNA1..NNA{_n_nna})" if _n_nna else ""),"QTAIM")
        # Topology products (CP coordinates and descriptors, bond paths, molecular graph,
        # plane maps and gradient-field portraits) need only the density and its CPs.
        # They are written now, so that they exist even if the basin integration later
        # fails; the final export after the properties overwrites them.
        _early_graph=None
        if bool(getattr(args,"qtaim_early_molecular_graph",True)) or bool(getattr(args,"viewer_server",False)):
            try:
                _title=f"{Path(str(getattr(args,'input','') or 'molecule')).stem}  [{Path(state_dir).name}]"
                _early_graph=_qtaim_export_molecular_graph(field_obj,cps,mol,state_dir,args,
                                              bcp_diagnostics=getattr(find_cps,"last_bcp_diagnostics",None),title=_title)
                log(f"QTAIM[{state_name}] topology products written before basin integration "
                    "(critical_points.xyz, molecular_graph.*, plane maps)","QTAIM")
            except Exception as _eg_exc:
                log(f"QTAIM early molecular-graph export skipped: {type(_eg_exc).__name__}: {_eg_exc}","WARN")
        if _early_graph is not None:
            _catrina_batch_analysis(field_obj,mol,_early_graph[0],state_dir,args)
        if bool(getattr(args,"viewer_server",False)) and _early_graph is not None:
            _qtaim_viewer_server(field_obj,mol,_early_graph,state_dir,args)
            raise _QTAIMStopRequested("viewer")
        if str(getattr(args,"stop_after","all"))=="topology":
            raise _QTAIMStopRequested("topology")

        # Stage 2: IAS-FIRST primary basin construction and integration.
        # The production basin is defined from the positive-energy QTAIM density
        # through CP-derived IAS paths and atomic integration rays.  Cartesian/grid
        # assignment is independent audit infrastructure only.
        primary_backend=str(getattr(args,"qtaim_primary_basin_backend","ias_auto"))
        if getattr(args,"_qtaim_topology_incomplete",None) and primary_backend=="ias_auto":
            # the interatomic surfaces are built from the bond/ring/cage CPs; with an
            # incomplete inventory only the label partition is defined
            primary_backend="label_proaim"
        if (primary_backend=="ias_auto" and _n_nna>0
                and str(getattr(args,"qtaim_nna_basin_backend","label_proaim")).lower()=="label_proaim"):
            # The rays of a non-nuclear attractor leave its basin and enter it again, so
            # its angular integrand has square-root kinks.  The equal-weight rays of the
            # IAS-first quadrature integrate it with errors of a few 1e-4 e in a generic
            # orientation (Li2 NNA on the exact surface, random orientations: rms 7.8e-4,
            # 3.8e-4 and 2.1e-4 e with 1800, 3600 and 7200 rays), and the IAS-first
            # classification of the label-routed NNA rays does not credit their re-entered
            # intervals to the NNA (Li2: N(NNA) 1.37359 instead of 1.40654 e; the closure
            # gate rejects it, after a costly escalation).  The label partition reaches 1e-5 e:
            # a single NNA basin by closure completion, several with the adaptive angular
            # rule.  --qtaim-nna-basin-backend ias_auto keeps IAS-first (comparisons only).
            primary_backend="label_proaim"
            log(f"QTAIM[{state_name}] {_n_nna} non-nuclear attractor(s): basins by label-PROAIM (closure completion "
                "or the adaptive angular rule; --qtaim-nna-basin-backend ias_auto keeps the IAS-first surfaces)","QTAIM")
        log(f"QTAIM[{state_name}] EFFECTIVE BASIN BACKEND={primary_backend}; GRID_ROLE={'EXPLICIT_PRODUCTION' if primary_backend=='grid' else 'AUDIT_ONLY'}", "QTAIM")
        if bool(getattr(args,"strict",False)) and primary_backend=="grid" and not bool(getattr(args,"qtaim_allow_legacy_grid_production",False)):
            raise RuntimeError("QTAIM strict backend contract rejected legacy GRID production; IAS-first is required")
        args._qtaim_effective_primary_backend=primary_backend
        basin_meta_path=state_dir/"basin_meta.json"
        stored_primary=None
        if basin_meta_path.exists():
            try:
                stored_primary=json.loads(basin_meta_path.read_text(encoding="utf-8")).get("backend")
            except Exception:
                stored_primary=None
        if stages.get("basin",False) and primary_backend=="ias_auto" and stored_primary not in {"ias_first_ray_quadrature",_QTAIM_LABEL_PROAIM_BACKEND}:
            log(f"QTAIM[{state_name}] invalidating legacy basin checkpoint: stored_backend={stored_primary!r} -> IAS-first","CHECKPOINT")
            for k in ("basin","ias_mesh","properties","qc","flux","convergence","complete"):
                stages[k]=False
            valid=False
        if stages.get("basin",False) and primary_backend=="label_proaim" and stored_primary!=_QTAIM_LABEL_PROAIM_BACKEND:
            # the requested (or NNA-routed) label partition is never replaced by a stored
            # basin of another backend
            log(f"QTAIM[{state_name}] invalidating basin checkpoint: stored_backend={stored_primary!r} -> label-PROAIM","CHECKPOINT")
            for k in ("basin","properties","qc","flux","convergence","complete"):
                stages[k]=False
            valid=False
        if stages.get("basin",False) and stored_primary=="ias_first_ray_quadrature" and primary_backend=="ias_auto":
            # a checkpoint whose IAS mesh no longer matches the density (for example after an interrupted run whose
            # SCF was resumed from a warm start) is recomputed, never used and never fatal
            try:
                _ok_m,_diag_m=_validate_ias_mesh_checkpoint(state_dir,state_fp,basin=_load_basin_checkpoint(state_dir),strict=True)
            except Exception as _exc_m:
                _ok_m,_diag_m=False,{"status":f"UNREADABLE: {type(_exc_m).__name__}"}
            if not _ok_m:
                log(f"QTAIM[{state_name}] invalidating stale IAS checkpoint ({_diag_m.get('status')}); the basins are recomputed","CHECKPOINT")
                for k in ("basin","ias_mesh","properties","qc","flux","convergence","complete"):
                    stages[k]=False
                valid=False
        if not stages.get("basin",False):
            t_stage=time.perf_counter()
            # Everything downstream of the basin was computed on the previous basin; a
            # new basin (cache removed by the clean-up, changed quadrature rule, rebuilt
            # boundary brackets) must never be combined with stored properties or QC.
            _stale=[k for k in ("flux","properties","qc","convergence","complete","ias_independent_flux_audit")
                    if stages.get(k,False)]
            if _stale:
                for k in _stale:
                    stages[k]=False
                log(f"QTAIM[{state_name}] basin is recomputed: downstream stages {_stale} invalidated","CHECKPOINT")
            cps=getattr(args,"_qtaim_cps_cache",None) or []
            if primary_backend=="ias_auto":
                try:
                    log(f"QTAIM[{state_name}] IAS-FIRST: constructing/refining authoritative interatomic surfaces before basin quadrature","QTAIM")
                    seed_mesh=_qtaim_primary_ias_seed_mesh(field_obj,mol,cps,args,state_dir,state_fp)
                    seed_meta=dict(getattr(args,"_qtaim_primary_ias_mesh_meta",{}) or {})
                    if seed_meta.get("source")=="persisted_converged":
                        # A validated final IAS already exists; do not destroy it by trying
                        # to manufacture a fake provisional basin.
                        mesh_path=state_dir/"ias_mesh.npz"
                        final_meshes=seed_mesh
                        ok_mesh=True
                        mesh_diag=seed_meta.get("validation",{})
                        log(f"QTAIM[{state_name}] using persisted converged IAS directly; no seed refinement needed","CHECKPOINT")
                        ias_complex_audit=_qtaim_ias_complex_density_audit_if_requested(field_obj,rep,final_meshes)
                        _atomic_write_json(state_dir/"ias_complex_density_audit.json",ias_complex_audit)
                        log(f"QTAIM IAS density complex audit: samples={ias_complex_audit.get('samples',0)} imag_max={float(ias_complex_audit.get('raw_imag_max_abs',0.0)):.3e} imag_rel={float(ias_complex_audit.get('raw_imag_max_rel_to_real',0.0)):.3e} real_vs_prod={float(ias_complex_audit.get('raw_real_vs_production_max_abs',0.0)):.3e} PASS={ias_complex_audit.get('PASS')}",("OK" if ias_complex_audit.get("PASS") is True else ("INFO" if str(ias_complex_audit.get("status","")).startswith("DEFERRED") else "WARN")))
                    else:
                        # Refine/certify the IAS BEFORE any production volume integration.
                        # This provisional BasinResult contains only certified IAS boundary
                        # brackets; it is not a volume partition and carries zero quadrature weight.
                        seed_basin=_qtaim_provisional_ias_basin_from_seed(args)
                        seed_meta["provisional_boundary_samples"]=int(len(seed_basin.boundary_points))
                        mesh_path=_build_and_cache_ias_mesh(seed_basin,state_dir,args,state_fp,field_obj)
                        if mesh_path is None:
                            raise RuntimeError("IAS-first production could not publish a converged IAS mesh")
                        # Same-cycle handoff: the producer has already executed the
                        # authoritative structural/topology/path-coverage gates.  Do not
                        # rescan O(N_triangle) geometry merely to prove the producer's own
                        # certificate to itself.  Validate the canonical receipt, then load
                        # the mesh once as the consumer.  Full checkpoint validation remains
                        # the restart/forensic path.
                        canonical_cert,canonical_err=_qtaim_load_canonical_compact_ias_geometry_certificate(
                            args,state_dir,state_fp=state_fp,mesh_path=mesh_path
                        )
                        if canonical_cert is None:
                            raise RuntimeError(
                                "IAS-first canonical producer receipt failed: " + str(canonical_err)
                            )
                        ok_mesh=True
                        mesh_diag={
                            "status":"CANONICAL_PRODUCER_RECEIPT_VALID",
                            "certificate":canonical_cert,
                        }
                        final_meshes=_ias_load_mesh_file(mesh_path)
                    ias_complex_audit=_qtaim_ias_complex_density_audit_if_requested(field_obj,rep,final_meshes)
                    _atomic_write_json(state_dir/"ias_complex_density_audit.json",ias_complex_audit)
                    log(f"QTAIM IAS density complex audit: samples={ias_complex_audit.get('samples',0)} imag_max={float(ias_complex_audit.get('raw_imag_max_abs',0.0)):.3e} imag_rel={float(ias_complex_audit.get('raw_imag_max_rel_to_real',0.0)):.3e} real_vs_prod={float(ias_complex_audit.get('raw_real_vs_production_max_abs',0.0)):.3e} PASS={ias_complex_audit.get('PASS')}",("OK" if ias_complex_audit.get("PASS") is True else ("INFO" if str(ias_complex_audit.get("status","")).startswith("DEFERRED") else "WARN")))
                    # Measure the actual physical-gradient residual on a bounded, deterministic
                    # sample BEFORE expensive basin-volume quadrature. The sample is explicitly
                    # diagnostic; it must never be mislabeled a full zero-flux certificate.
                    args._qtaim_profile["ias_surfaces"]=float(time.perf_counter()-t_stage)
                    preflight_flux=_qtaim_independent_ias_flux_audit(
                        field_obj,args,state_dir,state_fp=state_fp,basin=None
                    )
                    preflight_flux["audit_phase"]="PRE_VOLUME_IAS_PREFLIGHT"
                    preflight_flux["production_gate_applied"]=False
                    preflight_screen=_qtaim_ias_flux_preflight_screen(preflight_flux,args)
                    preflight_flux["preflight_screen"]=preflight_screen
                    _atomic_write_json(state_dir/"ias_zero_flux_preflight.json",preflight_flux)
                    log(
                        "QTAIM IAS zero-flux preflight: "
                        f"audit={preflight_flux.get('status')} "
                        f"scope={preflight_flux.get('metrics_scope','SAMPLE_UNAVAILABLE')} "
                        f"triangles={dict(preflight_flux.get('triangle_sampling',{})).get('triangles_sampled')} "
                        f"screen={preflight_screen.get('status')} full_surface_certified=False",
                        "QTAIM" if preflight_screen.get("PASS") is True or not preflight_screen.get("required_for_strict_production") else "WARN",
                    )
                    if preflight_screen.get("status")=="PASS_SCREEN_ROBUST":
                        _rb=preflight_screen.get("robust_screen",{})
                        log("QTAIM IAS zero-flux preflight accepted by the robust statistics: "
                            f"p95={preflight_screen['values'].get('flux_p95')} mean={preflight_screen['values'].get('flux_area')} "
                            f"grad-weighted rms={_rb.get('flux_grad_weighted_rms'):.3e} "
                            f"area above pointwise tol={_rb.get('flux_bad_area_fraction'):.3e}; isolated facets with "
                            f"cos(n,grad rho) up to {preflight_screen['values'].get('flux_max')} lie on low-gradient seams; "
                            "closure and L(A) gates remain authoritative","QTAIM")
                    if preflight_screen.get("required_for_strict_production") and not preflight_screen.get("PASS",False):
                        raise RuntimeError(f"IAS direct-gradient pre-volume sample failed; expensive basin integration skipped: {preflight_screen}")
                    try:
                        basin,quad_meta=_qtaim_build_ray_basin_with_closure_escalation(field_obj,mol,args,final_meshes,level=getattr(args,"grid_level",6),state_dir=state_dir)
                    except RuntimeError as _dom_exc:
                        # compact densities (minimal basis sets) reach the natural
                        # IAS envelope (rho=1e-10) well inside the geometry-derived work
                        # sphere, and below that density the gradient paths cannot be
                        # continued (|grad rho|~1e-14), so the finite-domain repair fails
                        # closed.  The region between the IAS rim and R_work then carries
                        # rho<1e-10 only.  Retry once with the primary ray domain inside
                        # the represented IAS; the outer shells integrate the remainder with
                        # the explicit natural-envelope misassignment bound.
                        _msg=str(_dom_exc)
                        _explicit=getattr(args,"qtaim_ray_domain_initial_radius",None)
                        try:
                            _explicit=float(_explicit) if _explicit is not None else float("nan")
                        except Exception:
                            _explicit=float("nan")
                        if ("IAS continuation failed closed" not in _msg) or (np.isfinite(_explicit) and _explicit>0.0) \
                                or not bool(getattr(args,"qtaim_ray_domain_envelope_retry",True)):
                            raise
                        _inv=_qtaim_ias_extent_inventory(final_meshes,mol)
                        _fam=[float(r.get("represented_radius",float("nan"))) for r in (_inv.get("families",[]) or [])]
                        _fam=[x for x in _fam if np.isfinite(x) and x>0.0]
                        if not _fam:
                            raise
                        _clear=float(getattr(args,"qtaim_ray_domain_ias_clearance",0.50))
                        _r0=max(float(_qtaim_authoritative_domain_contract(args).get("R_auto_min",1.5)),min(_fam)-_clear)
                        log(f"QTAIM DOMAIN ENVELOPE RETRY: finite-domain IAS continuation failed in vanishing density ({_msg[:160]}); "
                            f"primary ray domain restarted at R={_r0:.6f} inside the natural IAS envelope (family extents "
                            f"min={min(_fam):.6f} max={max(_fam):.6f}); outer shells use the natural-envelope bound","WARN")
                        args.qtaim_ray_domain_initial_radius=float(_r0)
                        for _attr in ("_qtaim_force_finite_ias_domain","_qtaim_ias_continuation_target_radius_override"):
                            if hasattr(args,_attr):
                                try:
                                    delattr(args,_attr)
                                except Exception:
                                    setattr(args,_attr,None)
                        basin,quad_meta=_qtaim_build_ray_basin_with_closure_escalation(field_obj,mol,args,final_meshes,level=getattr(args,"grid_level",6),state_dir=state_dir)
                        quad_meta["domain_envelope_retry"]={"R_initial":float(_r0),"reason":_msg[:400]}
                    quad_meta["seed_pass"]=seed_meta
                    quad_meta["final_mesh_validation"]=mesh_diag
                    args._qtaim_primary_ias_mesh=final_meshes
                    args._qtaim_primary_basin_backend_meta=quad_meta
                    if len(basin.boundary_points) < int(getattr(args,"boundary_min_samples",24)) and args.strict:
                        raise RuntimeError(f"IAS-first production basin has insufficient certified boundary samples: {len(basin.boundary_points)}")
                    # Independent grid points are diagnostic-only. Production defaults to OFF.
                    grid_audit_enabled=bool(getattr(args,"qtaim_ray_independent_grid_audit",False))
                    log(
                        f"QTAIM independent grid audit policy: enabled={grid_audit_enabled} role=DIAGNOSTIC_ONLY",
                        "QTAIM",
                    )
                    if grid_audit_enabled:
                        _qtaim_ray_grid_independent_audit(field_obj,mol,args,final_meshes)
                    log(f"QTAIM[{state_name}] IAS-first basin/cubature done in {time.perf_counter()-t_stage:.2f}s","QTAIM")
                except Exception as exc:
                    _ias_reason=f"{type(exc).__name__}: {exc}"
                    _lp_done=False
                    if bool(getattr(args,"qtaim_label_proaim_fallback",True)):
                        # The basins are defined by gradient-path labels; the explicit IAS
                        # mesh is only one way to integrate them.  When its construction
                        # fails (folded seams, cage/ring catastrophes, NNAs, flat regions),
                        # integrate the same basins without a mesh.
                        exc=exc.with_traceback(None)
                        # label-PROAIM does not use the IAS mesh.  As Python lists it holds
                        # about 0.1 GB per surface (cubane: 1.8 GB), which kept the label
                        # workers at one on an 8 GB machine; drop every reference first.
                        seed_mesh=None; final_meshes=None
                        args._qtaim_primary_ias_mesh=None
                        _qtaim_release_memory_between_builds()
                        log(f"QTAIM[{state_name}] IAS-first construction failed ({_ias_reason[:600]}); "
                            "switching to the mesh-free label-PROAIM basin (same basin definition, no surface mesh)","WARN")
                        try:
                            basin,quad_meta=_qtaim_label_proaim_basin(field_obj,mol,args,reason=_ias_reason,state_dir=state_dir)
                            quad_meta["scientific_role"]="authoritative_label_proaim_fallback"
                            args._qtaim_primary_ias_mesh=None
                            args._qtaim_primary_basin_backend_meta=quad_meta
                            _lp_done=True
                            log(f"QTAIM[{state_name}] label-PROAIM basin done in {time.perf_counter()-t_stage:.2f}s; "
                                f"N={quad_meta['electron_number']:.9f}","QTAIM")
                        except Exception as _lp_exc:
                            _ias_reason+=f" | label-PROAIM fallback: {type(_lp_exc).__name__}: {_lp_exc}"
                    if _lp_done:
                        pass
                    elif bool(getattr(args,"strict",False)):
                        fail(f"QTAIM[{state_name}] IAS-first authoritative basin failed: {_ias_reason}")
                    else:
                      local_grid=args.as_namespace(include_runtime=True) if isinstance(args,QTAIMRuntimeNamespace) else _qtaim_clone_namespace(args)
                      local_grid.qtaim_primary_basin_backend="grid"
                      basin,quad_meta=grid_attractor_cubature(field_obj,mol,local_grid,level=getattr(args,"grid_level",6))
                      quad_meta["primary_fallback_from"]="ias_auto"
                      quad_meta["primary_fallback_reason"]=_ias_reason
                      quad_meta["scientific_role"]="diagnostic_non_strict_fallback"
                      log(f"QTAIM[{state_name}] non-strict legacy-grid diagnostic fallback completed; IAS-first remains FAILED in provenance","WARN")
            elif primary_backend=="label_proaim":
                basin,quad_meta=_qtaim_label_proaim_basin(field_obj,mol,args,state_dir=state_dir)
                quad_meta["primary_dispatch"]="label_proaim_requested"
                quad_meta["scientific_role"]="authoritative_label_proaim"
                args._qtaim_primary_ias_mesh=None
                args._qtaim_primary_basin_backend_meta=quad_meta
                log(f"QTAIM[{state_name}] label-PROAIM basin done in {time.perf_counter()-t_stage:.2f}s","QTAIM")
            else:
                basin,quad_meta=grid_attractor_cubature(
                    field_obj,mol,args,level=getattr(args,"grid_level",6)
                )
                quad_meta["primary_dispatch"]="rodriguez_ayers_grid_first"
                quad_meta["scientific_role"]="authoritative_grid_partition"

                # The grid partition is production. Build the IAS only afterward
                # as an independent zero-flux/geometric certificate. This prevents
                # the IAS-first ray engine from duplicating the full basin partition.
                try:
                    log(
                        f"QTAIM[{state_name}] GRID-FIRST: production partition complete; "
                        f"building independent IAS certificate",
                        "QTAIM"
                    )
                    mesh_path=_build_and_cache_ias_mesh(
                        basin,state_dir,args,state_fp,field_obj
                    )
                    if mesh_path is None:
                        raise RuntimeError("No converged IAS mesh was published")
                    ok_mesh,mesh_diag=_validate_ias_mesh_checkpoint(
                        state_dir,state_fp,basin=basin,strict=True
                    )
                    if not ok_mesh:
                        raise RuntimeError(
                            f"Independent IAS certificate validation failed: {mesh_diag}"
                        )
                    final_meshes=_ias_load_mesh_file(mesh_path)
                    args._qtaim_primary_ias_mesh=final_meshes
                    quad_meta["ias_certificate"]="independent_post_grid"
                    quad_meta["ias_certificate_validation"]=mesh_diag
                    quad_meta["ias_certificate_vertices"]=int(
                        sum(len(np.asarray(m["vertices"])) for m in final_meshes)
                    )
                    quad_meta["ias_certificate_triangles"]=int(
                        sum(len(np.asarray(m["triangles"])) for m in final_meshes)
                    )
                    stages["ias_mesh"]=True
                    log(
                        f"QTAIM[{state_name}] GRID-FIRST: IAS certificate PASS "
                        f"vertices={quad_meta['ias_certificate_vertices']} "
                        f"triangles={quad_meta['ias_certificate_triangles']}",
                        "QTAIM"
                    )
                except Exception as exc:
                    stages["ias_mesh"]=False
                    quad_meta["ias_certificate"]="FAILED"
                    quad_meta["ias_certificate_error"]=f"{type(exc).__name__}: {exc}"
                    if args.strict:
                        fail(
                            f"GRID-FIRST independent IAS certificate failed: "
                            f"{type(exc).__name__}: {exc}"
                        )
                    log(
                        f"QTAIM[{state_name}] GRID-FIRST IAS certificate unavailable: "
                        f"{type(exc).__name__}: {exc}",
                        "WARN"
                    )
                log(
                    f"QTAIM[{state_name}] Rodríguez/Ayers grid-first basin done in "
                    f"{time.perf_counter()-t_stage:.2f}s",
                    "QTAIM"
                )
            elapsed=time.perf_counter()-t_stage
            args._qtaim_profile["basin_cubature"]=float(elapsed)
            _save_basin_checkpoint(state_dir,basin)
            effective_backend=str(quad_meta.get("backend","unknown"))
            if effective_backend=="ias_first_ray_quadrature":
                args._qtaim_effective_primary_backend="ias_auto"
                quad_meta["primary_backend"]="ias_auto"
                quad_meta["scientific_role"]="authoritative_basin"
                stages["ias_mesh"]=True
            elif effective_backend==_QTAIM_LABEL_PROAIM_BACKEND:
                args._qtaim_effective_primary_backend="label_proaim"
                quad_meta["primary_backend"]="label_proaim"
            else:
                args._qtaim_effective_primary_backend="grid"
                quad_meta["primary_backend"]="grid"
                quad_meta["scientific_role"]="authoritative_rodriguez_ayers_grid_partition"
            write_json(basin_meta_path,quad_meta)
            stages["basin"]=True
            _write_qtaim_checkpoint(state_dir,state_fp,stages,{"fingerprint_config":fp_cfg})
        else:
            basin=_load_basin_checkpoint(state_dir)
            quad_meta=json.loads((state_dir/"basin_meta.json").read_text())
            # Rehydrate the authoritative IAS metadata for partial-checkpoint resume.
            # Without this, Stage 6 could lose radial/angular/domain histories and falsely
            # reject a scientifically valid cached IAS basin.
            args._qtaim_primary_basin_backend_meta=dict(quad_meta)
            effective_backend=str(quad_meta.get("backend","grid"))
            args._qtaim_effective_primary_backend=("ias_auto" if effective_backend=="ias_first_ray_quadrature"
                else "label_proaim" if effective_backend==_QTAIM_LABEL_PROAIM_BACKEND else "grid")
            if args._qtaim_effective_primary_backend=="label_proaim":
                args._qtaim_primary_ias_mesh=None
                args._qtaim_label_proaim_beta=[float(b) for b in quad_meta.get("beta_radii",[])] or None
            if args._qtaim_effective_primary_backend=="ias_auto":
                mesh_path=state_dir/"ias_mesh.npz"
                ok_mesh,mesh_diag=_validate_ias_mesh_checkpoint(state_dir,state_fp,basin=basin,strict=True)
                if not ok_mesh:
                    fail(f"IAS-first checkpoint rejected: {mesh_diag}")
                args._qtaim_primary_ias_mesh=_ias_load_mesh_file(mesh_path)
            log(f"QTAIM[{state_name}] CHECKPOINT HIT: basin backend={quad_meta.get('backend')} reused","CHECKPOINT")

        global _current_qtaim_args
        _current_qtaim_args=args
        args._qtaim_dm=dm_obj; args._qtaim_mol=mol

        # Stage 3a: production IAS surface certificate BEFORE expensive properties.
        # This closes the geometry gate without a second O(N_triangle) gradient sweep.
        if not stages.get("flux",False):
            t_stage=time.perf_counter()
            require_exhaustive=bool(args.strict and getattr(args,"qtaim_require_final_ias_for_flux",False) and getattr(args,"qtaim_production_require_triangle_flux_qc",False))
            if str(getattr(args,"_qtaim_effective_primary_backend",""))=="label_proaim":
                flux=_qtaim_label_proaim_surface_certificate(basin,quad_meta,args,state_dir)
                if args.strict and not bool(flux.get("PASS",False)):
                    fail(f"{state_name.upper()} label-PROAIM surface certificate failed: {flux}")
            elif require_exhaustive:
                ok_mesh,mesh_diag=_validate_ias_mesh_checkpoint(state_dir,state_fp,basin=basin,strict=True)
                if not ok_mesh:
                    fail(f"Final IAS mesh failed strict persistence validation immediately before exhaustive zero-flux QC: {mesh_diag}")
                flux=zero_flux_validation(field_obj,basin,args,state_dir=state_dir)
                if not bool(flux.get("PASS",False)):
                    fail(f"{state_name.upper()} exhaustive final-IAS zero-flux validation failed: {flux}")
                flux["production_authority"]="EXHAUSTIVE_FORENSIC_RECHECK"
            elif bool(getattr(args,"qtaim_production_surface_flux_certificate",True)):
                flux=_qtaim_production_ias_surface_flux_certificate(args,state_dir,basin_meta=quad_meta)
                if args.strict and not bool(flux.get("PASS",False)):
                    fail(f"{state_name.upper()} production IAS surface certificate failed: {flux}")
            else:
                flux={"schema":"qtaim-surface-flux-production-disabled-v1","surface_source":"disabled","PASS":True,"production_authority":"DISABLED_BY_POLICY"}
                _atomic_write_json(state_dir/"flux_validation.json",flux)
            elapsed=time.perf_counter()-t_stage; args._qtaim_profile["zero_flux"]=float(elapsed)
            log(
                f"QTAIM[{state_name}] IAS geometry certificate done in {elapsed:.3f}s; "
                f"authority={flux.get('production_authority',flux.get('surface_source'))} "
                f"geometry_PASS={flux.get('PASS')} "
                f"zero_flux={flux.get('zero_flux_status','NOT_MEASURED')} "
                f"full_surface_certified={flux.get('zero_flux_full_surface_certified',False)}", "QTAIM")
            stages["flux"]=True
            _write_qtaim_checkpoint(state_dir,state_fp,stages,{"fingerprint_config":fp_cfg})
        else:
            flux=json.loads((state_dir/"flux_validation.json").read_text())
            if args.strict and not bool(flux.get("PASS",False)):
                fail(f"{state_name.upper()} stored production surface-flux certificate is not PASS: {flux}")
            log(f"QTAIM[{state_name}] CHECKPOINT HIT: surface-flux certificate reused", "CHECKPOINT")

        # Separate the production geometry/path-coverage certificate from actual direct
        # zero-flux evidence. In the default fast path, the latter is a bounded sample only.
        try:
            if str(getattr(args,"_qtaim_effective_primary_backend",""))=="label_proaim":
                raise _QTAIMSkipScopeAnnotation()
            if bool(getattr(args,"qtaim_production_surface_flux_certificate",True)):
                _pre=json.loads((state_dir/"ias_zero_flux_preflight.json").read_text(encoding="utf-8"))
            else:
                _pre={}
            if flux.get("production_authority")=="EXHAUSTIVE_FORENSIC_RECHECK":
                flux["zero_flux_status"]="FULL_SURFACE_GATE_PASSED" if bool(flux.get("PASS",False)) else "FULL_SURFACE_GATE_FAILED"
                flux["zero_flux_full_surface_certified"]=True
                flux["geometry_pass"]=bool((flux.get("canonical_geometry_certificate",{}) or {}).get("production_geometry_ready",True))
            else:
                flux["zero_flux_status"]=("SAMPLED_DIRECT_GRADIENT_DIAGNOSTIC_ONLY"
                    if _pre.get("status")=="COMPLETED" else "NOT_MEASURED")
                flux["zero_flux_full_surface_certified"]=False
                flux["sampled_zero_flux_metrics"]=_pre.get("metrics")
                flux["zero_flux_sample_scope"]=_pre.get("triangle_sampling")
                flux["zero_flux_preflight_screen"]=_pre.get("preflight_screen")
                flux["zero_flux_preflight_screen_pass"]=(_pre.get("preflight_screen",{}) or {}).get("PASS")
                flux["zero_flux_preflight_screen_required"]=bool((_pre.get("preflight_screen",{}) or {}).get("required_for_strict_production",False))
                flux["geometry_pass"]=bool(flux.get("PASS",False))
            flux["certificate_scope"]="IAS_GEOMETRY_PATH_COVERAGE_PLUS_SEPARATE_ZERO_FLUX_DIAGNOSTIC"
            flux["zero_flux_proof_limit"]="sampled mesh-normal residual is not a full-surface zero-flux proof"
            _atomic_write_json(state_dir/"flux_validation.json",flux)
            _atomic_write_json(state_dir/"production_surface_flux_certificate.json",flux)
        except _QTAIMSkipScopeAnnotation:
            pass        # label-PROAIM: its own certificate already states its scope
        except Exception as _scope_exc:
            log(f"IAS geometry/zero-flux scope annotation unavailable: {type(_scope_exc).__name__}: {_scope_exc}","WARN")

        # Optional forensic audit: directly reevaluate the physical gradient on a bounded
        # or explicitly exhaustive sample of the persisted final IAS mesh. This is report-only;
        # it neither substitutes for nor modifies the canonical geometry certificate.
        if bool(getattr(args,"qtaim_independent_ias_flux_audit",False)):
            independent_flux_audit=_qtaim_independent_ias_flux_audit(
                field_obj,args,state_dir,state_fp=state_fp,basin=basin
            )
            stages["ias_independent_flux_audit"]=True
            _write_qtaim_checkpoint(state_dir,state_fp,stages,{"fingerprint_config":fp_cfg})
        # Partial checkpoints may already have a basin but predate the bounded direct-flux
        # preflight. Route reuse through the audit's own cache validator, which binds state,
        # density matrix, persisted mesh hash AND triangle budget. Do not accept a plain JSON
        # status/hash match here: that could reuse a full-scan or stale-budget report as if it
        # represented the current configured sampled preflight.
        preflight_path=state_dir/"ias_zero_flux_preflight.json"
        if str(getattr(args,"_qtaim_effective_primary_backend","ias_auto"))=="ias_auto":
            preflight_flux=_qtaim_independent_ias_flux_audit(
                field_obj,args,state_dir,state_fp=state_fp,basin=basin
            )
            preflight_flux["audit_phase"]="PRE_PROPERTY_IAS_PREFLIGHT_CHECKPOINT_REPAIR"
            preflight_screen=_qtaim_ias_flux_preflight_screen(preflight_flux,args)
            preflight_flux["preflight_screen"]=preflight_screen
            _atomic_write_json(preflight_path,preflight_flux)
            if preflight_screen.get("required_for_strict_production") and not preflight_screen.get("PASS",False):
                fail(f"IAS direct-gradient pre-property sample failed; property evaluation skipped: {preflight_screen}")

        # Stage 3b: expensive property field integration.
        if not stages.get("properties",False):
            t_stage=time.perf_counter()
            props,property_meta=compute_properties(field_obj,basin,dm_obj,mol)
            elapsed=time.perf_counter()-t_stage; args._qtaim_profile["properties"]=float(elapsed); log(f"QTAIM[{state_name}] properties done in {elapsed:.2f}s", "QTAIM")
            write_json(state_dir/"properties.json",props)
            write_atomic_csv(state_dir/f"{base}_{state_name}_atomic_qtaim.csv",props,mol)
            write_pair_csv(state_dir/f"{base}_{state_name}_pair_DI.csv",props,mol)
            atomic_meta=_atomic_property_tables(props,mol,state_dir,property_meta=property_meta.get("property_meta",{}))
            write_json(state_dir/"atomic_properties_manifest.json",atomic_meta)
            stages["properties"]=True
            _write_qtaim_checkpoint(state_dir,state_fp,stages,{"fingerprint_config":fp_cfg})
        else:
            props={int(k):v for k,v in json.loads((state_dir/"properties.json").read_text()).items()}
            props=_qtaim_bader_volume_backfill(field_obj,basin,props,state_dir)
            # bind property_meta on the checkpoint-reuse path as well; it is
            # consumed by the Laplacian-retry and final state record below (UnboundLocalError
            # whenever reused properties went through the bounded retry controller).
            property_meta={"status":"REUSED_FROM_CHECKPOINT","property_meta":{}}
            log(f"QTAIM[{state_name}] CHECKPOINT HIT: properties reused", "CHECKPOINT")

        # Stage 4: QTAIM invariant gates. If (and only if) the Laplacian is the sole
        # strict failure, attempt one bounded higher-order radial quadrature using the same
        # density, canonical IAS mesh, CP topology and unchanged acceptance tolerance.
        if not stages.get("qc",False):
            retry_enabled=bool(args.strict and getattr(args,"qtaim_laplacian_resolution_retry",True))
            original_radial={
                "inner":int(getattr(args,"qtaim_ray_inner_radial_order",20)),
                "outer":int(getattr(args,"qtaim_ray_outer_radial_order",24)),
                "schedule":copy.deepcopy(getattr(args,"qtaim_ray_radial_convergence_orders",[])),
            }
            if retry_enabled:
                args._qtaim_defer_strict_qc_failure=True
                args._qtaim_skip_laplacian_forensics=True
                args._qtaim_last_laplacian_audit=None
                old_auto_forensics=bool(getattr(args,"qtaim_laplacian_failure_auto_forensics",True))
                args.qtaim_laplacian_failure_auto_forensics=False
                try:
                    qc=validate_qtaim(basin,props,mol,rep_obj,args,field=field_obj,state_dir=state_dir)
                finally:
                    args.qtaim_laplacian_failure_auto_forensics=old_auto_forensics
                    for _flag in ("_qtaim_defer_strict_qc_failure","_qtaim_skip_laplacian_forensics"):
                        try: delattr(args,_flag)
                        except AttributeError: pass
                _gate_failures=set(qc.get("strict_gate_failures",[]) or [])
                _lap_only=bool(
                    not qc.get("PASS_laplacian_primary_integral",True)
                    and _gate_failures
                    and _gate_failures.issubset({"PASS_laplacian_primary_integral","PASS_laplacian","PASS_laplacian_independent_full_audit"})
                )
            else:
                qc=validate_qtaim(basin,props,mol,rep_obj,args,field=field_obj,state_dir=state_dir)
                _lap_only=False

            retry_report={
                "schema":"qtaim-laplacian-resolution-retry-v1",
                "status":"NOT_REQUIRED" if qc.get("PASS_ALL",False) else "NOT_ELIGIBLE",
                "attempted":False,"authoritative":False,
                "trigger":"LAPLACIAN_ONLY_STRICT_GATE_FAILURE",
                "script_version":SCRIPT_VERSION,
                "state_fingerprint":state_fp,
                "tolerance":float(getattr(args,"laplacian_tol",2e-4)),
                "radial_orders_before":original_radial,
                "initial_qc":{
                    "PASS_ALL":bool(qc.get("PASS_ALL",False)),
                    "strict_gate_failures":list(qc.get("strict_gate_failures",[]) or []),
                    "integrals_by_atom":{str(k-1):v.get("DelSqRho_integral") for k,v in dict(qc.get("per_atom",{}) or {}).items()},
                },
                "same_density":True,"same_IAS_geometry_requested":True,
                "tolerance_changed":False,"gate_waived":False,
                "formal_successive_convergence_proven":False,
            }
            if retry_enabled and _lap_only:
                retry_report.update({"status":"RUNNING","attempted":True})
                retry_path=state_dir/"qtaim_laplacian_resolution_retry.json"
                _atomic_write_json(retry_path,retry_report)
                mesh_path=state_dir/"ias_mesh.npz"
                mesh_backup_path=state_dir/"ias_mesh_pre_laplacian_retry_backup.npz"
                mesh_sha_before=None
                try: mesh_backup_path.unlink()
                except FileNotFoundError: pass
                baseline_basin=basin
                baseline_props=props
                baseline_quad_meta=copy.deepcopy(quad_meta)
                try:
                    if not mesh_path.exists():
                        raise RuntimeError("canonical persisted IAS mesh is missing; same-mesh Laplacian retry is not admissible")
                    mesh_sha_before=sha256_file(mesh_path)
                    shutil.copy2(mesh_path,mesh_backup_path)
                    if sha256_file(mesh_backup_path)!=mesh_sha_before:
                        raise RuntimeError("IAS retry backup hash mismatch; transaction not started")
                    retry_inner=max(original_radial["inner"]+1,int(getattr(args,"qtaim_laplacian_retry_inner_radial_order",48)))
                    retry_outer=max(original_radial["outer"]+1,int(getattr(args,"qtaim_laplacian_retry_outer_radial_order",48)))
                    # The current fixed-certified controller bounds inner order by outer order;
                    # set both controls and the schedule so the requested higher rule is real.
                    retry_inner=min(retry_inner,retry_outer)
                    args.qtaim_ray_inner_radial_order=retry_inner
                    args.qtaim_ray_outer_radial_order=retry_outer
                    args.qtaim_ray_radial_convergence_orders=[retry_outer]
                    retry_meshes=_ias_load_mesh_file(mesh_path) if mesh_path.exists() else list(getattr(args,"_qtaim_primary_ias_mesh",[]) or [])
                    if not retry_meshes:
                        raise RuntimeError("canonical IAS mesh unavailable for radial retry")
                    _qtaim_mesh_fingerprint_before=_qtaim_mesh_collection_fingerprint(retry_meshes)
                    log(
                        "QTAIM Laplacian-only retry: one higher-order radial integration on cached IAS "
                        f"inner={retry_inner} outer={retry_outer}; tolerance={float(args.laplacian_tol):.3e}",
                        "WARN",
                    )
                    retry_basin,retry_meta=_qtaim_build_ray_basin(
                        field_obj,mol,args,retry_meshes,level=getattr(args,"grid_level",6),state_dir=state_dir
                    )
                    # Validate scientific mesh identity, not the raw NPZ byte stream:
                    # ZIP/NPZ serialization may change bytes without changing vertices or
                    # triangles. Both the in-memory candidate and the persisted mesh must
                    # retain the exact pre-retry collection fingerprint.
                    mesh_sha_after_build=sha256_file(mesh_path) if mesh_path.exists() else None
                    persisted_meshes_after=_ias_load_mesh_file(mesh_path) if mesh_path.exists() else []
                    _qtaim_mesh_fingerprint_after_mem=_qtaim_mesh_collection_fingerprint(retry_meshes)
                    _qtaim_mesh_fingerprint_after_disk=(
                        _qtaim_mesh_collection_fingerprint(persisted_meshes_after)
                        if persisted_meshes_after else None
                    )
                    _mesh_identity_ok=(
                        mesh_sha_after_build is not None
                        and _qtaim_mesh_fingerprint_after_mem==_qtaim_mesh_fingerprint_before
                        and _qtaim_mesh_fingerprint_after_disk==_qtaim_mesh_fingerprint_before
                    )
                    if not _mesh_identity_ok:
                        shutil.copy2(mesh_backup_path,mesh_path)
                        try: mesh_backup_path.unlink()
                        except FileNotFoundError: pass
                        raise RuntimeError(
                            "radial-only retry changed or lost the canonical IAS vertex/triangle collection; "
                            "original mesh restored and candidate rejected"
                        )
                    # If the NPZ container bytes changed but its validated mesh collection
                    # did not, restore the original serialized artifact and continue safely.
                    if mesh_sha_after_build!=mesh_sha_before:
                        shutil.copy2(mesh_backup_path,mesh_path)
                        log(
                            "QTAIM Laplacian retry: persisted IAS NPZ reserialization detected; "
                            "verified identical vertex/triangle collection, original bytes restored",
                            "INFO",
                        )
                    _qtaim_mesh_fingerprint_after=_qtaim_mesh_fingerprint_after_disk
                    try: mesh_backup_path.unlink()
                    except FileNotFoundError: pass
                    args._qtaim_primary_ias_mesh=retry_meshes
                    args._qtaim_primary_basin_backend_meta=retry_meta
                    retry_meta["laplacian_resolution_retry"]={
                        "attempted":True,"inner_order":retry_inner,"outer_order":retry_outer,
                        "same_ias_mesh_fingerprint":bool(_qtaim_mesh_fingerprint_before==_qtaim_mesh_fingerprint_after),
                        "mesh_fingerprint_before":_qtaim_mesh_fingerprint_before,
                        "mesh_fingerprint_after":_qtaim_mesh_fingerprint_after,
                        "laplacian_tolerance":float(args.laplacian_tol),
                    }
                    _save_basin_checkpoint(state_dir,retry_basin)
                    write_json(basin_meta_path,retry_meta)
                    basin=retry_basin
                    quad_meta=retry_meta
                    t_prop_retry=time.perf_counter()
                    props,property_meta=compute_properties(field_obj,basin,dm_obj,mol)
                    log(f"QTAIM Laplacian retry property re-evaluation done in {time.perf_counter()-t_prop_retry:.2f}s", "QTAIM")
                    write_json(state_dir/"properties.json",props)
                    write_atomic_csv(state_dir/f"{base}_{state_name}_atomic_qtaim.csv",props,mol)
                    write_pair_csv(state_dir/f"{base}_{state_name}_pair_DI.csv",props,mol)
                    atomic_meta=_atomic_property_tables(props,mol,state_dir,property_meta=property_meta.get("property_meta",{}))
                    write_json(state_dir/"atomic_properties_manifest.json",atomic_meta)
                    stages["basin"]=True; stages["properties"]=True; stages["qc"]=False
                    _write_qtaim_checkpoint(state_dir,state_fp,stages,{"fingerprint_config":fp_cfg})

                    args._qtaim_defer_strict_qc_failure=True
                    args._qtaim_skip_laplacian_forensics=True
                    args.qtaim_laplacian_failure_auto_forensics=False
                    args._qtaim_last_laplacian_audit=None
                    try:
                        retry_qc=validate_qtaim(basin,props,mol,rep_obj,args,field=field_obj,state_dir=state_dir)
                    finally:
                        args.qtaim_laplacian_failure_auto_forensics=old_auto_forensics
                        for _flag in ("_qtaim_defer_strict_qc_failure","_qtaim_skip_laplacian_forensics"):
                            try: delattr(args,_flag)
                            except AttributeError: pass
                    retry_integrals={str(k-1):v.get("DelSqRho_integral") for k,v in dict(retry_qc.get("per_atom",{}) or {}).items()}
                    retry_report.update({
                        "status":"PASS" if bool(retry_qc.get("PASS_ALL",False)) else "RETRY_FAILED",
                        "radial_orders_after":{"inner":retry_inner,"outer":retry_outer,"schedule":list(getattr(args,"qtaim_ray_radial_convergence_orders",[]))},
                        "retry_qc":{"PASS_ALL":bool(retry_qc.get("PASS_ALL",False)),"strict_gate_failures":list(retry_qc.get("strict_gate_failures",[]) or []),"integrals_by_atom":retry_integrals,"max_abs_basin_laplacian_integral":retry_qc.get("max_abs_basin_laplacian_integral"),"electron_number_error":retry_qc.get("electron_number_error")},
                        "mesh_sha256_before":mesh_sha_before,
                        "mesh_sha256_after":sha256_file(mesh_path) if mesh_path.exists() else None,
                        "same_IAS_mesh_fingerprint":bool(_qtaim_mesh_fingerprint_before==_qtaim_mesh_fingerprint_after),
                        "tolerance_changed":False,"gate_waived":False,
                    })
                    _atomic_write_json(retry_path,retry_report)
                    if bool(retry_qc.get("PASS_ALL",False)):
                        qc=retry_qc
                        write_json(state_dir/"integral_qc.json",qc)
                        try: (state_dir/"qtaim_strict_gate_failure.json").unlink()
                        except FileNotFoundError: pass
                        log("QTAIM Laplacian-only radial retry PASSED all strict gates at unchanged tolerance", "OK")
                    else:
                        log(
                            "QTAIM Laplacian-only radial retry did not pass; trying one bounded "
                            "topology-tier angular refinement at the same density, IAS mesh, and work radius",
                            "WARN",
                        )
                        # A fixed-certified angular mesh is a structural certificate, not a
                        # property-convergence proof. If the radial-only rescue fails, make one
                        # independent angular-resolution attempt. Keep the existing topology-tier
                        # rule family but double its cardinality: this changes only integration
                        # resolution, never the density, IAS surface, domain radius or tolerance.
                        radial_candidate_basin=basin
                        radial_candidate_props=props
                        radial_candidate_meta=copy.deepcopy(quad_meta)
                        radial_candidate_qc=dict(retry_qc)
                        angular_retry_report={
                            "schema":"qtaim-laplacian-angular-resolution-retry-v1",
                            "status":"RUNNING","attempted":True,"authoritative":False,
                            "trigger":"RADIAL_RETRY_FAILED_LAPLACIAN_ONLY_STRICT_GATE",
                            "script_version":SCRIPT_VERSION,
                            "state_fingerprint":state_fp,
                            "angular_multiplier":int(getattr(args,"qtaim_laplacian_retry_angular_multiplier",2)),
                            "baseline_profiles_by_atom":dict((radial_candidate_meta or {}).get("production_resolution_by_atom",{}) or {}),
                            "expected_profiles_by_bcp_count":{"bcp_ge_3":4500,"bcp_eq_2":2700,"bcp_le_1":1800},
                            "radial_orders":{"inner":retry_inner,"outer":retry_outer},
                            "work_domain_radius_bohr":(
                                float(_lap_work_radius)
                                if (_lap_work_radius:=(radial_candidate_meta or {}).get("R_work",(radial_candidate_meta or {}).get("work_radius"))) is not None
                                and np.isfinite(float(_lap_work_radius)) else None
                            ),
                            "tolerance":float(getattr(args,"laplacian_tol",2e-4)),
                            "density_changed":False,"ias_geometry_changed":False,
                            "domain_changed":False,"tolerance_changed":False,"gate_waived":False,
                            "formal_convergence_proven":False,
                        }
                        angular_mesh_backup=state_dir/"ias_mesh_pre_laplacian_angular_retry_backup.npz"
                        angular_mesh_sha_before=None
                        try: angular_mesh_backup.unlink()
                        except FileNotFoundError: pass
                        try:
                            if not mesh_path.exists():
                                raise RuntimeError("canonical IAS mesh is missing; angular retry is not admissible")
                            angular_mesh_sha_before=sha256_file(mesh_path)
                            shutil.copy2(mesh_path,angular_mesh_backup)
                            if sha256_file(angular_mesh_backup)!=angular_mesh_sha_before:
                                raise RuntimeError("angular-retry IAS backup hash mismatch; transaction not started")
                            angular_meshes=_ias_load_mesh_file(mesh_path)
                            if not angular_meshes:
                                raise RuntimeError("canonical IAS mesh unavailable for angular retry")
                            angular_mesh_fp_before=_qtaim_mesh_collection_fingerprint(angular_meshes)
                            args._qtaim_laplacian_angular_retry_active=True
                            try:
                                angular_basin,angular_meta=_qtaim_build_ray_basin(
                                    field_obj,mol,args,angular_meshes,
                                    level=getattr(args,"grid_level",6),state_dir=state_dir
                                )
                            finally:
                                try: delattr(args,"_qtaim_laplacian_angular_retry_active")
                                except AttributeError: pass
                            angular_mesh_sha_after=sha256_file(mesh_path) if mesh_path.exists() else None
                            angular_meshes_disk=_ias_load_mesh_file(mesh_path) if mesh_path.exists() else []
                            angular_mesh_fp_mem_after=_qtaim_mesh_collection_fingerprint(angular_meshes)
                            angular_mesh_fp_disk_after=(
                                _qtaim_mesh_collection_fingerprint(angular_meshes_disk) if angular_meshes_disk else None
                            )
                            angular_mesh_identity_ok=bool(
                                angular_mesh_sha_after is not None
                                and angular_mesh_fp_mem_after==angular_mesh_fp_before
                                and angular_mesh_fp_disk_after==angular_mesh_fp_before
                            )
                            if not angular_mesh_identity_ok:
                                if angular_mesh_backup.exists() and sha256_file(angular_mesh_backup)==angular_mesh_sha_before:
                                    shutil.copy2(angular_mesh_backup,mesh_path)
                                raise RuntimeError(
                                    "angular-only retry changed or lost canonical IAS vertices/triangles; "
                                    "original IAS artifact restored and candidate rejected"
                                )
                            # NPZ byte-level reserialization is harmless only when the complete
                            # vertex/triangle collection fingerprint is identical. Restore the
                            # original bytes so downstream provenance remains stable.
                            if angular_mesh_sha_after!=angular_mesh_sha_before:
                                shutil.copy2(angular_mesh_backup,mesh_path)
                            try: angular_mesh_backup.unlink()
                            except FileNotFoundError: pass

                            basin=angular_basin
                            quad_meta=angular_meta
                            args._qtaim_primary_basin_backend_meta=angular_meta
                            args._qtaim_primary_ias_mesh=angular_meshes
                            _save_basin_checkpoint(state_dir,basin)
                            write_json(basin_meta_path,quad_meta)
                            t_prop_angular=time.perf_counter()
                            props,angular_property_meta=compute_properties(field_obj,basin,dm_obj,mol)
                            log(
                                "QTAIM Laplacian angular-retry property re-evaluation done in "
                                f"{time.perf_counter()-t_prop_angular:.2f}s",
                                "QTAIM",
                            )
                            write_json(state_dir/"properties.json",props)
                            write_atomic_csv(state_dir/f"{base}_{state_name}_atomic_qtaim.csv",props,mol)
                            write_pair_csv(state_dir/f"{base}_{state_name}_pair_DI.csv",props,mol)
                            atomic_meta=_atomic_property_tables(props,mol,state_dir,property_meta=angular_property_meta.get("property_meta",{}))
                            write_json(state_dir/"atomic_properties_manifest.json",atomic_meta)
                            stages["basin"]=True; stages["properties"]=True; stages["qc"]=False
                            _write_qtaim_checkpoint(state_dir,state_fp,stages,{"fingerprint_config":fp_cfg})

                            # First validate without expensive diagnostics. If this candidate
                            # still fails, the next validation below runs the bounded forensic
                            # audit and persists it without allowing the exception to be
                            # misclassified as an integration/runtime error.
                            args._qtaim_defer_strict_qc_failure=True
                            args._qtaim_skip_laplacian_forensics=True
                            _angular_old_forensics=bool(getattr(args,"qtaim_laplacian_failure_auto_forensics",True))
                            args.qtaim_laplacian_failure_auto_forensics=False
                            args._qtaim_last_laplacian_audit=None
                            try:
                                angular_qc=validate_qtaim(basin,props,mol,rep_obj,args,field=field_obj,state_dir=state_dir)
                            finally:
                                args.qtaim_laplacian_failure_auto_forensics=_angular_old_forensics
                                for _flag in ("_qtaim_defer_strict_qc_failure","_qtaim_skip_laplacian_forensics"):
                                    try: delattr(args,_flag)
                                    except AttributeError: pass
                            _angular_profiles=dict((angular_meta or {}).get("production_resolution_by_atom",{}) or {})
                            _angular_property_gate_failures=set(angular_qc.get("strict_gate_failures",[]) or [])
                            _laplacian_only_gate_names={
                                "PASS_laplacian_primary_integral",
                                "PASS_laplacian",
                                "PASS_laplacian_independent_full_audit",
                            }
                            angular_basin_contract_failures=[]
                            for _field_name,_description in (
                                ("domain_converged","DOMAIN_NOT_CONVERGED"),
                                ("adaptive_ray_contract_pass","ADAPTIVE_RAY_CONTRACT_FAILED"),
                                ("ray_classification_structural_pass","RAY_CLASSIFICATION_STRUCTURAL_FAILURE"),
                                ("ias_path_coverage_pass","IAS_PATH_COVERAGE_FAILED"),
                                ("ias_coverage_diagnostic_pass","IAS_COVERAGE_DIAGNOSTIC_FAILED"),
                                ("radial_shell_sanity_pass","RADIAL_SHELL_SANITY_FAILED"),
                            ):
                                _required_value=angular_meta.get(_field_name,None)
                                _required_default=True if _field_name in {"ias_coverage_diagnostic_pass","radial_shell_sanity_pass"} else False
                                if not bool(_required_default if _required_value is None else _required_value):
                                    angular_basin_contract_failures.append(_description)
                            _angular_non_laplacian_failures=sorted(
                                (_angular_property_gate_failures-_laplacian_only_gate_names)
                                | set(angular_basin_contract_failures)
                            )
                            _angular_candidate_authoritative=bool(
                                angular_qc.get("PASS_ALL",False)
                                and not angular_basin_contract_failures
                            )
                            angular_retry_report.update({
                                "status":"PASS" if _angular_candidate_authoritative else "ANGULAR_RETRY_FAILED_STRICT_GATE",
                                "authoritative":_angular_candidate_authoritative,
                                "angular_profiles_by_atom":_angular_profiles,
                                "angular_points_by_atom":{
                                    str(k):int(v[0])*int(v[1])
                                    for k,v in _angular_profiles.items()
                                    if isinstance(v,(list,tuple)) and len(v)>=2
                                },
                                "same_IAS_mesh_fingerprint":True,
                                "mesh_fingerprint":angular_mesh_fp_before,
                                "mesh_sha256_before":angular_mesh_sha_before,
                                "mesh_sha256_after":sha256_file(mesh_path) if mesh_path.exists() else None,
                                "integrals_by_atom":{
                                    str(k-1):v.get("DelSqRho_integral")
                                    for k,v in dict(angular_qc.get("per_atom",{}) or {}).items()
                                },
                                "strict_gate_failures":list(angular_qc.get("strict_gate_failures",[]) or []),
                                "basin_contract_failures":list(angular_basin_contract_failures),
                                "non_laplacian_candidate_failures":list(_angular_non_laplacian_failures),
                                "candidate_authority_requires_all_basin_certificates":True,
                                "max_abs_basin_laplacian_integral":angular_qc.get("max_abs_basin_laplacian_integral"),
                                "electron_number_error":angular_qc.get("electron_number_error"),
                                "tolerance_changed":False,"gate_waived":False,
                            })
                            retry_report["angular_retry"]=angular_retry_report
                            retry_report["status"]=("PASS" if _angular_candidate_authoritative else "ANGULAR_RETRY_FAILED")
                            _atomic_write_json(retry_path,retry_report)
                            if _angular_candidate_authoritative:
                                qc=angular_qc
                                write_json(state_dir/"integral_qc.json",qc)
                                try: (state_dir/"qtaim_strict_gate_failure.json").unlink()
                                except FileNotFoundError: pass
                                log(
                                    "QTAIM Laplacian-only angular retry PASSED all strict gates at unchanged tolerance; "
                                    f"points_by_atom={angular_retry_report['angular_points_by_atom']}",
                                    "OK",
                                )
                            else:
                                # If the refined angular candidate failed anything beyond the
                                # Laplacian invariant, it is not an admissible basis for route
                                # recovery. Restore the last radial candidate whose electron
                                # closure had already passed, then audit that exact basin with
                                # the unscreened AO Laplacian. This makes the whole recovery a
                                # scientific transaction rather than retaining a worse trial.
                                _reference_property_meta=angular_property_meta
                                if _angular_non_laplacian_failures:
                                    angular_retry_report.update({
                                        "candidate_transaction":"ANGULAR_RETRY_CANDIDATE_ROLLED_BACK_FOR_NONLAPLACIAN_GATES",
                                        "candidate_rejected":True,
                                        "rollback_reason":list(_angular_non_laplacian_failures),
                                        "reference_audit_basin":"LAST_RADIAL_CLOSURE_QUALIFIED_CANDIDATE",
                                    })
                                    log(
                                        "QTAIM Laplacian angular candidate rejected: non-Laplacian/basin gates failed "
                                        f"{_angular_non_laplacian_failures}; restoring closure-qualified radial candidate "
                                        "before exhaustive AO reference audit",
                                        "WARN",
                                    )
                                    basin=radial_candidate_basin
                                    props=radial_candidate_props
                                    quad_meta=radial_candidate_meta
                                    args._qtaim_primary_basin_backend_meta=radial_candidate_meta
                                    args._qtaim_primary_ias_mesh=angular_meshes
                                    stages["basin"]=True; stages["properties"]=True; stages["qc"]=False
                                    _save_basin_checkpoint(state_dir,basin)
                                    write_json(basin_meta_path,quad_meta)
                                    write_json(state_dir/"properties.json",props)
                                    write_atomic_csv(state_dir/f"{base}_{state_name}_atomic_qtaim.csv",props,mol)
                                    write_pair_csv(state_dir/f"{base}_{state_name}_pair_DI.csv",props,mol)
                                    _atomic_property_tables(
                                        props,mol,state_dir,
                                        property_meta=property_meta.get("property_meta",{})
                                    )
                                    _write_qtaim_checkpoint(state_dir,state_fp,stages,{"fingerprint_config":fp_cfg})
                                    _reference_property_meta=property_meta
                                else:
                                    angular_retry_report.update({
                                        "candidate_transaction":"ANGULAR_RETRY_CANDIDATE_RETAINED_FOR_LAPLACIAN_REFERENCE_AUDIT",
                                        "candidate_rejected":False,
                                        "reference_audit_basin":"ANGULAR_CANDIDATE_LAPLACIAN_ONLY_FAILURE",
                                    })
                                # The bounded angular candidate did not satisfy the primary
                                # invariant. Now run the decisive full-basin reference path:
                                # every existing basin point, weight and atom assignment is
                                # reevaluated with the unscreened AO Laplacian. This is a
                                # failure-path cost; a sample can never authorize recovery.
                                # If the reference route also fails, strict QC remains failed
                                # and the exhaustive per-atom evidence is persisted.
                                _reference_recovery_enabled=bool(
                                    getattr(args,"qtaim_laplacian_reference_route_recovery",True)
                                )
                                _old_audit_points=int(getattr(args,"qtaim_ray_laplacian_audit_max_points",8192))
                                args._qtaim_defer_strict_qc_failure=True
                                args._qtaim_laplacian_retry_report=str(retry_path)
                                args._qtaim_last_laplacian_audit=None
                                if _reference_recovery_enabled:
                                    args.qtaim_ray_laplacian_audit_max_points=0
                                    angular_retry_report["reference_audit_mode"]="EXHAUSTIVE_UNSCREENED_SAME_BASIN"
                                    angular_retry_report["status"]="EXHAUSTIVE_REFERENCE_AUDIT_RUNNING"
                                    retry_report["status"]="EXHAUSTIVE_REFERENCE_AUDIT_RUNNING"
                                    retry_report["angular_retry"]=angular_retry_report
                                    _atomic_write_json(retry_path,retry_report)
                                    log(
                                        "QTAIM angular Laplacian retry failed: running exhaustive unscreened AO reference "
                                        "over every final-basin point before retaining strict failure",
                                        "WARN",
                                    )
                                else:
                                    log(
                                        "QTAIM angular Laplacian retry failed: running configured bounded forensics; "
                                        "strict acceptance remains active",
                                        "WARN",
                                    )
                                try:
                                    qc=validate_qtaim(basin,props,mol,rep_obj,args,field=field_obj,state_dir=state_dir)
                                finally:
                                    args.qtaim_ray_laplacian_audit_max_points=_old_audit_points
                                    for _flag in ("_qtaim_defer_strict_qc_failure","_qtaim_laplacian_retry_report"):
                                        try: delattr(args,_flag)
                                        except AttributeError: pass
                                angular_retry_report["forensics_path"]=str((state_dir/"qtaim_laplacian_failure_forensics.json").resolve())
                                _reference_recovered=bool(
                                    qc.get("PASS_ALL",False)
                                    and isinstance(qc.get("laplacian_route_recovery",{}),dict)
                                    and qc.get("laplacian_route_recovery",{}).get("applied",False)
                                )
                                if bool(qc.get("PASS_ALL",False)):
                                    angular_retry_report.update({
                                        "status":"PASS_AFTER_EXHAUSTIVE_REFERENCE_ROUTE",
                                        "authoritative":True,
                                        "reference_route_recovery_applied":_reference_recovered,
                                        "strict_gate_failures":list(qc.get("strict_gate_failures",[]) or []),
                                        "integrals_by_atom":{
                                            str(k-1):v.get("DelSqRho_integral")
                                            for k,v in dict(qc.get("per_atom",{}) or {}).items()
                                        },
                                    })
                                    retry_report["status"]="PASS_AFTER_EXHAUSTIVE_REFERENCE_ROUTE"
                                    write_json(state_dir/"integral_qc.json",qc)
                                    write_json(state_dir/"properties.json",props)
                                    write_atomic_csv(state_dir/f"{base}_{state_name}_atomic_qtaim.csv",props,mol)
                                    write_pair_csv(state_dir/f"{base}_{state_name}_pair_DI.csv",props,mol)
                                    atomic_meta=_atomic_property_tables(
                                        props,mol,state_dir,
                                        property_meta=_reference_property_meta.get("property_meta",{})
                                    )
                                    write_json(state_dir/"atomic_properties_manifest.json",atomic_meta)
                                    stages["qc"]=True
                                    _write_qtaim_checkpoint(state_dir,state_fp,stages,{"fingerprint_config":fp_cfg})
                                    try: (state_dir/"qtaim_strict_gate_failure.json").unlink()
                                    except FileNotFoundError: pass
                                    log(
                                        "QTAIM exhaustive reference-route recovery PASSED all strict QC gates at unchanged tolerance; "
                                        f"route_recovery_applied={_reference_recovered}",
                                        "OK",
                                    )
                                else:
                                    angular_retry_report["status"]="ANGULAR_RETRY_AND_EXHAUSTIVE_REFERENCE_FAILED"
                                    angular_retry_report["authoritative"]=False
                                    angular_retry_report["strict_gate_failures"]=list(qc.get("strict_gate_failures",[]) or [])
                                    retry_report["status"]="ANGULAR_RETRY_AND_EXHAUSTIVE_REFERENCE_FAILED"
                                retry_report["angular_retry"]=angular_retry_report
                                _atomic_write_json(retry_path,retry_report)
                        except Exception as _angular_retry_exc:
                            # A strict scientific contract rejection (e.g. an electron-closure
                            # miss) is a rejected candidate, not evidence of a Python/runtime
                            # defect. In either case, restore the last radial candidate that
                            # passed closure and run the decisive failure-path audits on it.
                            try: delattr(args,"_qtaim_laplacian_angular_retry_active")
                            except AttributeError: pass
                            _angular_exc_text=f"{type(_angular_retry_exc).__name__}: {_angular_retry_exc}"
                            _angular_exc_lower=_angular_exc_text.lower()
                            _angular_candidate_science_rejected=bool(
                                "failed scientific contract" in _angular_exc_lower
                                or "separated-convergence basin" in _angular_exc_lower
                                or "electron_target_closure_strict" in _angular_exc_lower
                            )
                            angular_retry_report.update({
                                "status":("ANGULAR_CANDIDATE_REJECTED_SCIENTIFIC_CONTRACT"
                                          if _angular_candidate_science_rejected else "ANGULAR_RETRY_EXCEPTION"),
                                "exception":_angular_exc_text,
                                "candidate_exception_classification":(
                                    "SCIENTIFIC_CANDIDATE_REJECTION" if _angular_candidate_science_rejected
                                    else "UNEXPECTED_EXECUTION_OR_MESH_EXCEPTION"
                                ),
                                "candidate_authoritative":False,
                                "gate_waived":False,"tolerance_changed":False,
                            })
                            if angular_mesh_backup.exists():
                                try:
                                    if angular_mesh_sha_before and sha256_file(angular_mesh_backup)==angular_mesh_sha_before:
                                        shutil.copy2(angular_mesh_backup,mesh_path)
                                except Exception as _restore_ang_exc:
                                    log(f"QTAIM angular-retry IAS rollback warning: {type(_restore_ang_exc).__name__}: {_restore_ang_exc}","ERROR")
                            try: angular_mesh_backup.unlink()
                            except FileNotFoundError: pass

                            # Restore basin, properties and mesh metadata as one candidate
                            # transaction. The angular trial must not leak its failed closure
                            # or a different set of ray assignments into the reference audit.
                            basin=radial_candidate_basin
                            props=radial_candidate_props
                            quad_meta=radial_candidate_meta
                            args._qtaim_primary_basin_backend_meta=radial_candidate_meta
                            args._qtaim_primary_ias_mesh=retry_meshes
                            _save_basin_checkpoint(state_dir,basin)
                            write_json(basin_meta_path,quad_meta)
                            write_json(state_dir/"properties.json",props)
                            write_atomic_csv(state_dir/f"{base}_{state_name}_atomic_qtaim.csv",props,mol)
                            write_pair_csv(state_dir/f"{base}_{state_name}_pair_DI.csv",props,mol)
                            _atomic_property_tables(
                                props,mol,state_dir,
                                property_meta=property_meta.get("property_meta",{})
                            )
                            stages["basin"]=True; stages["properties"]=True; stages["qc"]=False
                            _write_qtaim_checkpoint(state_dir,state_fp,stages,{"fingerprint_config":fp_cfg})
                            retry_report["angular_retry"]=angular_retry_report
                            retry_report["status"]=angular_retry_report["status"]
                            _atomic_write_json(retry_path,retry_report)
                            log(
                                "QTAIM angular candidate rejected before final QC; restored the last closure-qualified "
                                f"radial basin; classification={angular_retry_report['candidate_exception_classification']}; "
                                f"cause={_angular_exc_text[:700]}",
                                "WARN",
                            )

                            # This handler used to call validate_qtaim while forensic controls
                            # were not explicitly re-enabled, leaving NOT_TRIGGERED and no full
                            # AO report. Make the failure path deterministic: if route recovery
                            # is enabled, evaluate every final-basin point through the unscreened
                            # AO Laplacian evaluator and request a full scan of the persisted IAS
                            # triangles. The surface scan is report-only; only the complete AO
                            # reference can replace Laplacian-derived values, and only if every
                            # atom passes the unchanged strict tolerance.
                            _reference_recovery_enabled=bool(
                                getattr(args,"qtaim_laplacian_reference_route_recovery",True)
                            )
                            _old_audit_points=int(getattr(args,"qtaim_ray_laplacian_audit_max_points",8192))
                            _old_flux_triangles=int(getattr(args,"qtaim_independent_ias_flux_audit_max_triangles",4096))
                            _old_ray_audit=bool(getattr(args,"qtaim_ray_laplacian_audit",False))
                            _old_flux_enabled=bool(getattr(args,"qtaim_independent_ias_flux_audit",False))
                            _old_auto_forensics=bool(getattr(args,"qtaim_laplacian_failure_auto_forensics",True))
                            _old_skip_forensics=getattr(args,"_qtaim_skip_laplacian_forensics",None)
                            _old_force_full_flux=getattr(args,"_qtaim_force_full_surface_flux_audit",None)
                            args._qtaim_defer_strict_qc_failure=True
                            args._qtaim_laplacian_retry_report=str(retry_path)
                            args._qtaim_last_laplacian_audit=None
                            _forensics_enabled=bool(_old_auto_forensics or _reference_recovery_enabled)
                            try:
                                args.qtaim_laplacian_failure_auto_forensics=_forensics_enabled
                                args.qtaim_ray_laplacian_audit=True
                                args.qtaim_ray_laplacian_audit_max_points=(0 if _reference_recovery_enabled else _old_audit_points)
                                args.qtaim_independent_ias_flux_audit=True
                                args.qtaim_independent_ias_flux_audit_max_triangles=0
                                args._qtaim_force_full_surface_flux_audit=True
                                args._qtaim_skip_laplacian_forensics=False
                                angular_retry_report.update({
                                    "reference_audit_mode":(
                                        "EXHAUSTIVE_UNSCREENED_SAME_BASIN" if _reference_recovery_enabled
                                        else "CONFIGURED_FAILURE_FORENSICS"
                                    ),
                                    "ias_flux_audit_mode":"FULL_SURFACE_DIAGNOSTIC_ONLY",
                                    "status":("EXHAUSTIVE_REFERENCE_AND_FULL_IAS_AUDIT_RUNNING"
                                              if _reference_recovery_enabled and _forensics_enabled
                                              else "FAILURE_FORENSICS_RUNNING"),
                                    "tolerance_changed":False,"gate_waived":False,
                                })
                                retry_report["status"]=angular_retry_report["status"]
                                retry_report["angular_retry"]=angular_retry_report
                                _atomic_write_json(retry_path,retry_report)
                                log(
                                    "QTAIM angular-retry exception fallback: restored radial basin; "
                                    f"full_AO_audit={_reference_recovery_enabled and _forensics_enabled} "
                                    f"basin_points_budget={args.qtaim_ray_laplacian_audit_max_points} "
                                    f"IAS_triangles_budget={args.qtaim_independent_ias_flux_audit_max_triangles}; "
                                    "strict tolerances and gates unchanged",
                                    "WARN",
                                )
                                qc=validate_qtaim(basin,props,mol,rep_obj,args,field=field_obj,state_dir=state_dir)
                            finally:
                                args.qtaim_ray_laplacian_audit_max_points=_old_audit_points
                                args.qtaim_independent_ias_flux_audit_max_triangles=_old_flux_triangles
                                args.qtaim_ray_laplacian_audit=_old_ray_audit
                                args.qtaim_independent_ias_flux_audit=_old_flux_enabled
                                args.qtaim_laplacian_failure_auto_forensics=_old_auto_forensics
                                if _old_force_full_flux is None:
                                    try: delattr(args,"_qtaim_force_full_surface_flux_audit")
                                    except AttributeError: pass
                                else:
                                    args._qtaim_force_full_surface_flux_audit=_old_force_full_flux
                                if _old_skip_forensics is None:
                                    try: delattr(args,"_qtaim_skip_laplacian_forensics")
                                    except AttributeError: pass
                                else:
                                    args._qtaim_skip_laplacian_forensics=_old_skip_forensics
                                for _flag in ("_qtaim_defer_strict_qc_failure","_qtaim_laplacian_retry_report"):
                                    try: delattr(args,_flag)
                                    except AttributeError: pass

                            _forensics=dict(qc.get("laplacian_failure_forensics",{}) or {})
                            _full_audit=dict(_forensics.get("same_basin_full_audit",{}) or {})
                            _full_flux=dict(_forensics.get("independent_ias_flux_audit",{}) or {})
                            _route_recovery=dict(qc.get("laplacian_route_recovery",{}) or {})
                            _strict_recovered=bool(
                                qc.get("PASS_ALL_STRICT",qc.get("strict_pass",False))
                            )
                            angular_retry_report.update({
                                "forensics_path":str((state_dir/"qtaim_laplacian_failure_forensics.json").resolve()),
                                "full_basin_reference_audit":{
                                    "status":_full_audit.get("status"),
                                    "sampled":_full_audit.get("sampled"),
                                    "samples":_full_audit.get("samples"),
                                    "full_points":_full_audit.get("full_points"),
                                    "force_unscreened_reference":_full_audit.get("force_unscreened_reference"),
                                    "PASS":_full_audit.get("PASS"),
                                    "integrals_by_atom":dict(_full_audit.get("laplacian_integral_by_atom",{}) or {}),
                                    "missing_atoms":list(_full_audit.get("missing_atoms",[]) or []),
                                },
                                "reference_route_recovery":{
                                    "status":_route_recovery.get("status"),
                                    "applied":bool(_route_recovery.get("applied",False)),
                                    "max_abs_integral_after_recovery":_route_recovery.get("max_abs_integral_after_recovery"),
                                },
                                "full_ias_flux_audit":{
                                    "status":_full_flux.get("status"),
                                    "metrics_scope":_full_flux.get("metrics_scope"),
                                    "full_mesh_triangle_scan_completed":_full_flux.get("full_mesh_triangle_scan_completed",False),
                                    "zero_flux_full_surface_certified":False,
                                    "interpretation_limit":"full discrete mesh scan is diagnostic, not a continuous zero-flux proof",
                                    "triangles_validated":_full_flux.get("triangles_validated"),
                                    "triangles_input":_full_flux.get("triangles_input"),
                                    "metrics":dict(_full_flux.get("metrics",{}) or {}),
                                },
                                "strict_gate_failures":list(qc.get("strict_gate_failures",[]) or []),
                                "strict_acceptance_pass":_strict_recovered,
                                "tolerance_changed":False,"gate_waived":False,
                            })
                            _persist_reference_properties=bool(
                                _route_recovery.get("applied",False) or _strict_recovered
                            )
                            if _persist_reference_properties:
                                # validate_qtaim may replace only Laplacian-derived values
                                # after a complete passing AO audit. Persist that mutation
                                # even when another strict gate remains failed, so JSON/CSV
                                # property artifacts cannot disagree with integral_qc.json.
                                write_json(state_dir/"properties.json",props)
                                write_atomic_csv(state_dir/f"{base}_{state_name}_atomic_qtaim.csv",props,mol)
                                write_pair_csv(state_dir/f"{base}_{state_name}_pair_DI.csv",props,mol)
                                atomic_meta=_atomic_property_tables(
                                    props,mol,state_dir,
                                    property_meta=property_meta.get("property_meta",{})
                                )
                                write_json(state_dir/"atomic_properties_manifest.json",atomic_meta)
                            if _strict_recovered:
                                angular_retry_report.update({
                                    "status":"PASS_AFTER_EXHAUSTIVE_REFERENCE_ROUTE",
                                    "authoritative":True,
                                    "reference_route_recovery_applied":bool(_route_recovery.get("applied",False)),
                                    "integrals_by_atom":{
                                        str(k-1):v.get("DelSqRho_integral")
                                        for k,v in dict(qc.get("per_atom",{}) or {}).items()
                                    },
                                })
                                retry_report["status"]="PASS_AFTER_EXHAUSTIVE_REFERENCE_ROUTE"
                                write_json(state_dir/"integral_qc.json",qc)
                                stages["qc"]=True
                                _write_qtaim_checkpoint(state_dir,state_fp,stages,{"fingerprint_config":fp_cfg})
                                try: (state_dir/"qtaim_strict_gate_failure.json").unlink()
                                except FileNotFoundError: pass
                                log(
                                    "QTAIM full same-basin reference route passed every strict QC gate; "
                                    f"route_recovery_applied={bool(_route_recovery.get('applied',False))}; "
                                    "IAS full-surface flux scan remains report-only",
                                    "OK",
                                )
                            else:
                                angular_retry_report["status"]=(
                                    "REFERENCE_AUDIT_FAILED_STRICT_QC_RETAINED"
                                    if _full_audit else "FAILURE_FORENSICS_INCOMPLETE_STRICT_QC_RETAINED"
                                )
                                retry_report["status"]=angular_retry_report["status"]
                                write_json(state_dir/"integral_qc.json",qc)
                                stages["qc"]=False
                                if _persist_reference_properties:
                                    _write_qtaim_checkpoint(state_dir,state_fp,stages,{"fingerprint_config":fp_cfg})
                                log(
                                    "QTAIM exhaustive reference diagnostics completed without authorizing recovery; "
                                    f"reference_status={_full_audit.get('status')} "
                                    f"reference_PASS={_full_audit.get('PASS')} "
                                    f"route_status={_route_recovery.get('status')} "
                                    f"strict_failures={qc.get('strict_gate_failures',[])}; QC remains strict-fail",
                                    "WARN",
                                )
                            retry_report["angular_retry"]=angular_retry_report
                            retry_report["tolerance_changed"]=False
                            retry_report["gate_waived"]=False
                            _atomic_write_json(retry_path,retry_report)
                        finally:
                            try: angular_mesh_backup.unlink()
                            except FileNotFoundError: pass
                except Exception as _retry_exc:
                    retry_report.update({"status":"RETRY_ERROR","exception":f"{type(_retry_exc).__name__}: {_retry_exc}","tolerance_changed":False,"gate_waived":False})
                    _atomic_write_json(retry_path,retry_report)
                    log(f"QTAIM Laplacian bounded radial retry error: {type(_retry_exc).__name__}: {_retry_exc}; strict gate remains active", "WARN")
                    # Restore the exact persisted IAS bytes if the candidate failed before
                    # completing its post-integration mesh-identity check.
                    try:
                        if mesh_backup_path.exists():
                            _backup_valid=(mesh_sha_before is not None and sha256_file(mesh_backup_path)==mesh_sha_before)
                            if _backup_valid and ((not mesh_path.exists()) or sha256_file(mesh_path)!=mesh_sha_before):
                                shutil.copy2(mesh_backup_path,mesh_path)
                            mesh_backup_path.unlink()
                    except Exception as _mesh_restore_exc:
                        log(f"QTAIM Laplacian retry IAS rollback warning: {type(_mesh_restore_exc).__name__}: {_mesh_restore_exc}","ERROR")
                    # Restore original controls and baseline basin/properties are loaded from
                    # the durable checkpoint. This avoids reporting a partially computed retry.
                    args.qtaim_ray_inner_radial_order=original_radial["inner"]
                    args.qtaim_ray_outer_radial_order=original_radial["outer"]
                    args.qtaim_ray_radial_convergence_orders=original_radial["schedule"]
                    basin=baseline_basin
                    props=baseline_props
                    quad_meta=baseline_quad_meta
                    args._qtaim_primary_basin_backend_meta=baseline_quad_meta
                    args._qtaim_ray_inner_radial_order=original_radial["inner"]
                    args._qtaim_ray_outer_radial_order=original_radial["outer"]
                    args.qtaim_ray_radial_convergence_orders=original_radial["schedule"]
                    _save_basin_checkpoint(state_dir,basin)
                    write_json(basin_meta_path,quad_meta)
                    write_json(state_dir/"properties.json",props)
                    args._qtaim_laplacian_retry_report=str(retry_path)
                    try:
                        qc=validate_qtaim(basin,props,mol,rep_obj,args,field=field_obj,state_dir=state_dir)
                    finally:
                        try: delattr(args,"_qtaim_laplacian_retry_report")
                        except AttributeError: pass
            else:
                if args.strict and not bool(qc.get("PASS_ALL",False)):
                    # Re-run in authoritative non-deferred mode for a proper strict exception.
                    qc=validate_qtaim(basin,props,mol,rep_obj,args,field=field_obj,state_dir=state_dir)

            # Failure-only higher radial ladder.  The existing 48/48 retry is intentionally
            # retained; this continuation begins only if every currently recorded strict
            # failure is a Laplacian-integral gate.  All candidate gates remain conjunctive.
            _laplacian_gate_names={
                "PASS_laplacian_primary_integral","PASS_laplacian",
                "PASS_laplacian_independent_full_audit",
            }
            _current_failures=set(qc.get("strict_gate_failures",[]) or [])
            _run_followup_ladder=bool(
                args.strict and not bool(qc.get("PASS_ALL",False)) and _current_failures
                and _current_failures.issubset(_laplacian_gate_names)
                and bool(getattr(args,"qtaim_laplacian_resolution_retry",True))
            )
            _followup_history=[]
            _followup_best_changed=False
            _followup_best={"basin":basin,"props":props,"quad_meta":quad_meta,
                            "property_meta":property_meta,"qc":qc}
            if _run_followup_ladder:
                _followup_current_res=dict((quad_meta or {}).get("production_ray_resolution",{}) or {})
                _followup_current_order=int(_followup_current_res.get("outer_radial_order",getattr(args,"qtaim_ray_outer_radial_order",48)))
                _followup_base_radius=(quad_meta or {}).get("final_outer_radius",None)
                if _followup_base_radius is None or not np.isfinite(float(_followup_base_radius)):
                    _followup_base_radius=float(_qtaim_authoritative_domain_contract(args)["R_work"])
                _followup_base_radius=float(_followup_base_radius)
                _followup_base_npolar=_followup_current_res.get("npolar",None)
                _followup_base_nazimuth=_followup_current_res.get("nazimuth",None)
                _followup_orders=[]
                for _order_raw in list(getattr(args,"qtaim_laplacian_followup_radial_orders",[64,80]) or []):
                    try: _order=int(_order_raw)
                    except (TypeError,ValueError): continue
                    if _order>_followup_current_order and _order>=8:
                        _followup_orders.append(_order)
                _followup_orders=sorted(set(_followup_orders))
                _followup_mesh_path=state_dir/"ias_mesh.npz"
                _followup_old_controls={
                    "inner":int(getattr(args,"qtaim_ray_inner_radial_order",20)),
                    "outer":int(getattr(args,"qtaim_ray_outer_radial_order",24)),
                    "schedule":copy.deepcopy(getattr(args,"qtaim_ray_radial_convergence_orders",[])),
                }
                _followup_best_order=_followup_current_order
                _followup_initial_integrals={str(a):float((_followup_best["props"].get(a,_followup_best["props"].get(str(a),{}))).get("DelSqRho_IAS(A)",np.nan)) for a in range(int(mol.natm))}
                _followup_base_mesh_fp=None
                try:
                    if not _followup_mesh_path.exists():
                        raise RuntimeError("canonical IAS mesh missing before radial follow-up ladder")
                    _followup_base_meshes=_ias_load_mesh_file(_followup_mesh_path)
                    _followup_base_mesh_fp=_qtaim_mesh_collection_fingerprint(_followup_base_meshes)
                except Exception as _mesh_fp_exc:
                    _followup_history.append({"status":"NOT_RUN_MESH_PREFLIGHT_FAILED","exception":f"{type(_mesh_fp_exc).__name__}: {_mesh_fp_exc}"})
                    _followup_orders=[]
                log(
                    "QTAIM Laplacian follow-up radial ladder: "
                    f"current_order={_followup_current_order} requested_orders={_followup_orders} "
                    f"same_density=True same_IAS_required=True tolerance={float(args.laplacian_tol):.3e}; strict gates unchanged",
                    "WARN" if _followup_orders else "QTAIM",
                )
                for _order in _followup_orders:
                    _step={"order":int(_order),"status":"RUNNING","authoritative":False,
                           "density_changed":False,"domain_changed":False,
                           "laplacian_tolerance":float(args.laplacian_tol),"tolerance_changed":False,"gate_waived":False,
                           "base_IAS_mesh_fingerprint":_followup_base_mesh_fp,
                           "base_domain_radius_bohr":_followup_base_radius,
                           "base_angular_resolution":{"npolar":_followup_base_npolar,"nazimuth":_followup_base_nazimuth}}
                    _mesh_backup=state_dir/f"ias_mesh_pre_laplacian_followup_{int(_order)}.npz"
                    _mesh_sha_before=None
                    try:
                        if not _followup_mesh_path.exists():
                            raise RuntimeError("canonical IAS mesh disappeared before candidate start")
                        _mesh_sha_before=sha256_file(_followup_mesh_path)
                        shutil.copy2(_followup_mesh_path,_mesh_backup)
                        if sha256_file(_mesh_backup)!=_mesh_sha_before:
                            raise RuntimeError("radial follow-up mesh snapshot checksum mismatch")
                        _trial_meshes=_ias_load_mesh_file(_followup_mesh_path)
                        if _qtaim_mesh_collection_fingerprint(_trial_meshes)!=_followup_base_mesh_fp:
                            raise RuntimeError("canonical IAS mesh fingerprint differs from the ladder baseline")
                        args.qtaim_ray_inner_radial_order=int(_order)
                        args.qtaim_ray_outer_radial_order=int(_order)
                        args.qtaim_ray_radial_convergence_orders=[int(_order)]
                        args._qtaim_primary_ias_mesh=_trial_meshes
                        _trial_basin,_trial_meta=_qtaim_build_ray_basin(
                            field_obj,mol,args,_trial_meshes,level=getattr(args,"grid_level",6),state_dir=state_dir
                        )
                        _trial_radius_raw=_trial_meta.get("final_outer_radius",_trial_meta.get("work_radius",None))
                        if _trial_radius_raw is None or not np.isfinite(float(_trial_radius_raw)) or abs(float(_trial_radius_raw)-_followup_base_radius)>1e-9:
                            raise RuntimeError(
                                "radial follow-up candidate changed or failed to prove the fixed work-domain radius: "
                                f"baseline={_followup_base_radius!r} candidate={_trial_radius_raw!r}"
                            )
                        _trial_res=dict((_trial_meta or {}).get("production_ray_resolution",{}) or {})
                        if _followup_base_npolar is not None and int(_trial_res.get("npolar",-1))!=int(_followup_base_npolar):
                            raise RuntimeError(f"radial follow-up changed angular npolar: baseline={_followup_base_npolar} candidate={_trial_res.get('npolar')}")
                        if _followup_base_nazimuth is not None and int(_trial_res.get("nazimuth",-1))!=int(_followup_base_nazimuth):
                            raise RuntimeError(f"radial follow-up changed angular nazimuth: baseline={_followup_base_nazimuth} candidate={_trial_res.get('nazimuth')}")
                        _step["candidate_domain_radius_bohr"]=float(_trial_radius_raw)
                        _step["candidate_angular_resolution"]={"npolar":_trial_res.get("npolar"),"nazimuth":_trial_res.get("nazimuth")}
                        _mesh_sha_after=sha256_file(_followup_mesh_path) if _followup_mesh_path.exists() else None
                        _trial_mesh_disk=_ias_load_mesh_file(_followup_mesh_path) if _followup_mesh_path.exists() else []
                        _fp_mem=_qtaim_mesh_collection_fingerprint(_trial_meshes)
                        _fp_disk=_qtaim_mesh_collection_fingerprint(_trial_mesh_disk) if _trial_mesh_disk else None
                        _mesh_identity=bool(_fp_mem==_followup_base_mesh_fp and _fp_disk==_followup_base_mesh_fp)
                        if not _mesh_identity:
                            if _mesh_backup.exists() and _mesh_sha_before and sha256_file(_mesh_backup)==_mesh_sha_before:
                                shutil.copy2(_mesh_backup,_followup_mesh_path)
                            raise RuntimeError("radial follow-up changed canonical IAS geometry; candidate rolled back")
                        if _mesh_sha_after!=_mesh_sha_before:
                            shutil.copy2(_mesh_backup,_followup_mesh_path)
                        try: _mesh_backup.unlink()
                        except FileNotFoundError: pass
                        _trial_meta["laplacian_followup_radial_candidate"]={
                            "order":int(_order),"same_IAS_mesh_fingerprint":True,
                            "mesh_fingerprint":_followup_base_mesh_fp,
                            "same_density":True,"same_domain_required":True,
                            "laplacian_tolerance":float(args.laplacian_tol),"tolerance_changed":False,
                        }
                        _trial_props,_trial_property_meta=compute_properties(field_obj,_trial_basin,dm_obj,mol)
                        _old_defer=getattr(args,"_qtaim_defer_strict_qc_failure",None)
                        _old_skip=getattr(args,"_qtaim_skip_laplacian_forensics",None)
                        _old_auto=bool(getattr(args,"qtaim_laplacian_failure_auto_forensics",True))
                        _old_lap_audit=bool(getattr(args,"qtaim_ray_laplacian_audit",False))
                        args._qtaim_defer_strict_qc_failure=True
                        args._qtaim_skip_laplacian_forensics=True
                        args.qtaim_laplacian_failure_auto_forensics=False
                        args.qtaim_ray_laplacian_audit=False
                        args._qtaim_last_laplacian_audit=None
                        try:
                            _trial_qc=validate_qtaim(_trial_basin,_trial_props,mol,rep_obj,args,field=field_obj,state_dir=state_dir)
                        finally:
                            args.qtaim_laplacian_failure_auto_forensics=_old_auto
                            args.qtaim_ray_laplacian_audit=_old_lap_audit
                            for _flag,_old in (("_qtaim_defer_strict_qc_failure",_old_defer),("_qtaim_skip_laplacian_forensics",_old_skip)):
                                try:
                                    if _old is None: delattr(args,_flag)
                                    else: setattr(args,_flag,_old)
                                except AttributeError: pass
                        # A candidate that appears to pass the cheap primary integral must
                        # also pass the exhaustive unscreened same-basin AO audit before it
                        # can be called a recovery success. This remains a field/kernel
                        # consistency audit, not an independent spatial quadrature proof.
                        _pre_audit_decision=_qtaim_laplacian_followup_candidate_decision(_trial_qc,_trial_meta,_laplacian_gate_names)
                        _candidate_full_audit_required=bool(_pre_audit_decision.get("disposition")=="AUTHORITATIVE_STRICT_PASS")
                        if _candidate_full_audit_required:
                            _old_points_full=int(getattr(args,"qtaim_ray_laplacian_audit_max_points",8192))
                            _old_audit_enabled=bool(getattr(args,"qtaim_ray_laplacian_audit",False))
                            _old_force_unscreened=bool(getattr(args,"qtaim_laplacian_force_unscreened",False))
                            _old_auto_full=bool(getattr(args,"qtaim_laplacian_failure_auto_forensics",True))
                            _old_defer_full=getattr(args,"_qtaim_defer_strict_qc_failure",None)
                            _old_skip_full=getattr(args,"_qtaim_skip_laplacian_forensics",None)
                            args.qtaim_ray_laplacian_audit=True
                            args.qtaim_ray_laplacian_audit_max_points=0
                            args.qtaim_laplacian_force_unscreened=True
                            args.qtaim_laplacian_failure_auto_forensics=False
                            args._qtaim_defer_strict_qc_failure=True
                            args._qtaim_skip_laplacian_forensics=True
                            args._qtaim_last_laplacian_audit=None
                            try:
                                _trial_qc=validate_qtaim(_trial_basin,_trial_props,mol,rep_obj,args,field=field_obj,state_dir=state_dir)
                            finally:
                                args.qtaim_ray_laplacian_audit_max_points=_old_points_full
                                args.qtaim_ray_laplacian_audit=_old_audit_enabled
                                args.qtaim_laplacian_force_unscreened=_old_force_unscreened
                                args.qtaim_laplacian_failure_auto_forensics=_old_auto_full
                                for _flag,_old in (("_qtaim_defer_strict_qc_failure",_old_defer_full),("_qtaim_skip_laplacian_forensics",_old_skip_full)):
                                    try:
                                        if _old is None: delattr(args,_flag)
                                        else: setattr(args,_flag,_old)
                                    except AttributeError: pass
                        _trial_failures=set(_trial_qc.get("strict_gate_failures",[]) or [])
                        _trial_nonlap=sorted(_trial_failures-_laplacian_gate_names)
                        _trial_integrals={str(a):float((_trial_props.get(a,_trial_props.get(str(a),{}))).get("DelSqRho_IAS(A)",np.nan)) for a in range(int(mol.natm))}
                        _previous_best_integrals={str(a):float((_followup_best["props"].get(a,_followup_best["props"].get(str(a),{}))).get("DelSqRho_IAS(A)",np.nan)) for a in range(int(mol.natm))}
                        _delta_vs_previous={k:(_trial_integrals[k]-_previous_best_integrals[k]) if np.isfinite(_trial_integrals[k]) and np.isfinite(_previous_best_integrals[k]) else None for k in _trial_integrals}
                        _step["delta_vs_previous_admissible_candidate_by_atom"]=_delta_vs_previous
                        _step["max_abs_delta_vs_previous_admissible_candidate"] = max((abs(v) for v in _delta_vs_previous.values() if v is not None and np.isfinite(v)),default=None)
                        _step["full_unscreened_AO_audit_required"]=bool(_candidate_full_audit_required)
                        if _candidate_full_audit_required:
                            _full_audit_meta=dict(getattr(args,"_qtaim_last_laplacian_audit",{}) or {})
                            _step["full_unscreened_AO_audit_status"]=_full_audit_meta.get("status")
                            _step["full_unscreened_AO_audit_PASS"]=_full_audit_meta.get("PASS")
                        _trial_lapmax=max((abs(v) for v in _trial_integrals.values() if np.isfinite(v)),default=float("inf"))
                        _trial_electron_error=float(_trial_qc.get("electron_number_error",float("inf")))
                        _trial_contract_failures=[]
                        for _fname in ("domain_converged","adaptive_ray_contract_pass","ray_classification_structural_pass","ias_path_coverage_pass"):
                            if not bool(_trial_meta.get(_fname,False)):
                                _trial_contract_failures.append(_fname)
                        _step.update({
                            "status":"QC_PASS" if bool(_trial_qc.get("PASS_ALL",False)) else "QC_FAIL",
                            "strict_gate_failures":sorted(_trial_failures),"non_laplacian_failures":_trial_nonlap,
                            "basin_contract_failures":_trial_contract_failures,
                            "integrals_by_atom":_trial_integrals,"max_abs_integral":float(_trial_lapmax),
                            "electron_number":_trial_qc.get("electron_number"),"electron_number_error":_trial_electron_error,
                            "same_IAS_mesh_fingerprint":_mesh_identity,"domain_radius_bohr":_trial_meta.get("final_outer_radius"),
                            "candidate_authoritative":bool(_trial_qc.get("PASS_ALL",False)),
                        })
                        _decision=_qtaim_laplacian_followup_candidate_decision(_trial_qc,_trial_meta,_laplacian_gate_names)
                        _step["gate_decision"]=_decision
                        if _decision["disposition"]=="AUTHORITATIVE_STRICT_PASS":
                            _followup_best={"basin":_trial_basin,"props":_trial_props,"quad_meta":_trial_meta,
                                            "property_meta":_trial_property_meta,"qc":_trial_qc}
                            _followup_best_changed=True; _followup_best_order=int(_order)
                            _step["status"]="PASS_ALL_STRICT_GATES_AND_FULL_AO_AUDIT"
                            _followup_history.append(_step)
                            log(f"QTAIM Laplacian follow-up radial order {_order}: all strict QC gates and required full AO audit PASS","OK")
                            break
                        if _decision["disposition"]=="LAPLACIAN_ONLY_ADMISSIBLE_FOR_NEXT_ORDER":
                            _followup_best={"basin":_trial_basin,"props":_trial_props,"quad_meta":_trial_meta,
                                            "property_meta":_trial_property_meta,"qc":_trial_qc}
                            _followup_best_changed=True; _followup_best_order=int(_order)
                            _step["status"]="LAPLACIAN_ONLY_STRICT_FAILURE_CANDIDATE_RETAINED_FOR_NEXT_ORDER"
                        else:
                            _step["status"]=("FOLLOWUP_CANDIDATE_REJECTED_NONLAPLACIAN_GATE"
                                              if _decision.get("reason")=="NONLAPLACIAN_STRICT_GATE"
                                              else "FOLLOWUP_CANDIDATE_REJECTED_BASIN_DOMAIN_CONTRACT")
                        _followup_history.append(_step)
                    except Exception as _followup_exc:
                        _step.update({"status":"SCIENTIFIC_CANDIDATE_REJECTED_OR_EXECUTION_ERROR",
                                      "exception":f"{type(_followup_exc).__name__}: {_followup_exc}",
                                      "candidate_authoritative":False})
                        _followup_history.append(_step)
                        log(f"QTAIM Laplacian follow-up radial order {_order} rejected/failed: {type(_followup_exc).__name__}: {_followup_exc}; best admissible candidate retained","WARN")
                        try:
                            if _mesh_backup.exists() and _mesh_sha_before and sha256_file(_mesh_backup)==_mesh_sha_before:
                                shutil.copy2(_mesh_backup,_followup_mesh_path)
                        except Exception as _restore_exc:
                            log(f"QTAIM follow-up mesh rollback warning: {type(_restore_exc).__name__}: {_restore_exc}","ERROR")
                    finally:
                        try: _mesh_backup.unlink()
                        except FileNotFoundError: pass
                # A failed trial may leave argparse controls at its attempted order. Restore
                # them independently of whether any follow-up candidate was admissible.
                args.qtaim_ray_inner_radial_order=int(_followup_best_order)
                args.qtaim_ray_outer_radial_order=int(_followup_best_order)
                args.qtaim_ray_radial_convergence_orders=[int(_followup_best_order)]
                args._qtaim_primary_basin_backend_meta=_followup_best["quad_meta"]
                try:
                    args._qtaim_primary_ias_mesh=_ias_load_mesh_file(_followup_mesh_path)
                except Exception:
                    # Mesh file unreadable: fall back to the in-memory base meshes when
                    # they exist; otherwise the previously stored mesh stays in place.
                    if _followup_base_mesh_fp is not None:
                        args._qtaim_primary_ias_mesh=copy.deepcopy(_followup_base_meshes)
                # Restore the highest-resolution candidate that passed every non-Laplacian
                # gate. If it still fails Laplacian, that failure stays authoritative.
                if _followup_best_changed:
                    basin=_followup_best["basin"]; props=_followup_best["props"]
                    quad_meta=_followup_best["quad_meta"]; property_meta=_followup_best["property_meta"]
                    qc=_followup_best["qc"]
                    args._qtaim_primary_basin_backend_meta=quad_meta
                    args._qtaim_primary_ias_mesh=_ias_load_mesh_file(_followup_mesh_path)
                    args.qtaim_ray_inner_radial_order=int(_followup_best_order)
                    args.qtaim_ray_outer_radial_order=int(_followup_best_order)
                    args.qtaim_ray_radial_convergence_orders=[int(_followup_best_order)]
                    _save_basin_checkpoint(state_dir,basin)
                    write_json(basin_meta_path,quad_meta)
                    write_json(state_dir/"properties.json",props)
                    write_atomic_csv(state_dir/f"{base}_{state_name}_atomic_qtaim.csv",props,mol)
                    write_pair_csv(state_dir/f"{base}_{state_name}_pair_DI.csv",props,mol)
                    atomic_meta=_atomic_property_tables(props,mol,state_dir,property_meta=property_meta.get("property_meta",{}))
                    write_json(state_dir/"atomic_properties_manifest.json",atomic_meta)
                    stages["basin"]=True; stages["properties"]=True; stages["qc"]=bool(qc.get("PASS_ALL",False))
                    _write_qtaim_checkpoint(state_dir,state_fp,stages,{"fingerprint_config":fp_cfg})
                    if bool(qc.get("PASS_ALL",False)):
                        try: (state_dir/"qtaim_strict_gate_failure.json").unlink()
                        except FileNotFoundError: pass
                    else:
                        # Recompute a full unscreened same-basin audit on the adopted
                        # higher-order candidate. Never reuse the previous order's audit.
                        _old_points=int(getattr(args,"qtaim_ray_laplacian_audit_max_points",8192))
                        _old_lap_audit=bool(getattr(args,"qtaim_ray_laplacian_audit",False))
                        _old_force_unscreened=bool(getattr(args,"qtaim_laplacian_force_unscreened",False))
                        _old_auto_forensics=bool(getattr(args,"qtaim_laplacian_failure_auto_forensics",True))
                        args.qtaim_ray_laplacian_audit=True
                        args.qtaim_ray_laplacian_audit_max_points=0
                        args.qtaim_laplacian_force_unscreened=True
                        args.qtaim_laplacian_failure_auto_forensics=False
                        args._qtaim_defer_strict_qc_failure=True
                        args._qtaim_skip_laplacian_forensics=True
                        try:
                            qc=validate_qtaim(basin,props,mol,rep_obj,args,field=field_obj,state_dir=state_dir)
                        finally:
                            args.qtaim_ray_laplacian_audit_max_points=_old_points
                            args.qtaim_ray_laplacian_audit=_old_lap_audit
                            args.qtaim_laplacian_force_unscreened=_old_force_unscreened
                            args.qtaim_laplacian_failure_auto_forensics=_old_auto_forensics
                            for _flag in ("_qtaim_defer_strict_qc_failure","_qtaim_skip_laplacian_forensics"):
                                try: delattr(args,_flag)
                                except AttributeError: pass
                        write_json(state_dir/"integral_qc.json",qc)
                        stages["qc"]=bool(qc.get("PASS_ALL",False))
                        _write_qtaim_checkpoint(state_dir,state_fp,stages,{"fingerprint_config":fp_cfg})
                        write_json(state_dir/"properties.json",props)
                        write_atomic_csv(state_dir/f"{base}_{state_name}_atomic_qtaim.csv",props,mol)
                        _atomic_property_tables(props,mol,state_dir,property_meta=property_meta.get("property_meta",{}))
                if isinstance(retry_report,dict):
                    retry_report["followup_radial_ladder"]={
                        "status":"PASS" if bool(qc.get("PASS_ALL",False)) else ("COMPLETED_STRICT_FAILURE" if _followup_history else "NOT_NEEDED_OR_NO_ADMISSIBLE_ORDERS"),
                        "orders_requested":list(getattr(args,"qtaim_laplacian_followup_radial_orders",[]) or []),
                        "current_order_before_followup":int(_followup_current_order),
                        "accepted_best_order":int(_followup_best_order),
                        "history":_followup_history,
                        "same_density":True,"same_IAS_mesh_required":True,"domain_changed":False,
                        "same_angular_resolution_required":True,
                        "same_domain_radius_required":True,
                        "tolerance":float(args.laplacian_tol),"tolerance_changed":False,"gate_waived":False,
                        "formal_successive_convergence_proven":False,
                        "atomwise_laplacian_delta_history_is_diagnostic_only":True,
                        "candidate_authority_rule":"PASS_ALL_STRICT_QC_PLUS_COMPLETE_UNSCREENED_AO_AUDIT_WHEN_RECOVERING",
                    }
                    retry_report["status"]=("PASS_AFTER_FOLLOWUP_RADIAL_LADDER" if bool(qc.get("PASS_ALL",False)) else retry_report.get("status","STRICT_FAILURE_RETAINED"))
                    _atomic_write_json(state_dir/"qtaim_laplacian_resolution_retry.json",retry_report)

            # If the radial ladder remains Laplacian-only failing, probe increasing outer
            # domains with fresh shell points. This reports whether the residual tracks
            # the omitted shell/domain but cannot alter the adopted production basin.
            _domain_failures=set(qc.get("strict_gate_failures",[]) or [])
            if bool(getattr(args,"qtaim_laplacian_domain_convergence_diagnostic",True)) and args.strict and not bool(qc.get("PASS_ALL",False)) and _domain_failures and _domain_failures.issubset(_laplacian_gate_names):
                _domain_diag_meshes=[]
                try:
                    _domain_diag_meshes=_ias_load_mesh_file(state_dir/"ias_mesh.npz")
                    _domain_diag=_qtaim_laplacian_domain_shell_diagnostic(
                        field_obj,mol,args,_domain_diag_meshes,basin,props,quad_meta,qc,state_dir
                    )
                except Exception as _domain_diag_exc:
                    _domain_diag={"schema":"qtaim-laplacian-domain-shell-convergence-v1",
                                  "status":"DIAGNOSTIC_ERROR","authoritative":False,"diagnostic_only":True,
                                  "exception":f"{type(_domain_diag_exc).__name__}: {_domain_diag_exc}",
                                  "production_acceptance_changed":False,"tolerance_changed":False,"gate_waived":False}
                    log(f"QTAIM Laplacian domain diagnostic wrapper failed: {type(_domain_diag_exc).__name__}: {_domain_diag_exc}; strict QC unchanged","WARN")
                retry_report=locals().get("retry_report",{})
                if isinstance(retry_report,dict):
                    retry_report["domain_shell_diagnostic"]={
                        "status":_domain_diag.get("status"),
                        "path":str((state_dir/"qtaim_laplacian_domain_convergence.json").resolve()),
                        "authoritative":False,"production_acceptance_changed":False,
                        "tolerance_changed":False,"gate_waived":False,
                    }
                    _atomic_write_json(state_dir/"qtaim_laplacian_resolution_retry.json",retry_report)

            write_json(state_dir/"integral_qc.json",qc)
            if bool(qc.get("PASS_ALL",False)) or not bool(args.strict):
                stages["qc"]=True
                _write_qtaim_checkpoint(state_dir,state_fp,stages,{"fingerprint_config":fp_cfg})
        else:
            qc=json.loads((state_dir/"integral_qc.json").read_text())
            log(f"QTAIM[{state_name}] CHECKPOINT HIT: integral QC reused", "CHECKPOINT")

        # Stage 6: convergence finalization. IAS-first production already performed
        # radial-order, angular-resolution, and outer-domain convergence inside the
        # authoritative ray basin builder. Running the legacy grid convergence again
        # would duplicate the dominant work and was the main source of the historical
        # "never finishes" behavior. The grid backend remains available only when
        # explicitly selected.
        if getattr(args, "qtaim_dynamic_memory_guard", True):
            _memory_release_runtime("before-convergence-finalization")
            log(f"QTAIM memory checkpoint before convergence finalization: available={_qtaim_virtual_memory().available/2**20:.0f}MB", "RESOURCE")
        basin_for_return=basin
        basin=None
        gc.collect()
        if not stages.get("convergence",False):
            convergence=[]
            effective_backend=str(getattr(args,"_qtaim_effective_primary_backend",
                                         getattr(args,"qtaim_primary_basin_backend","ias_auto")))
            if not args.no_convergence_validation:
                t_stage=time.perf_counter()
                if effective_backend=="ias_auto":
                    ray_meta=dict(getattr(args,"_qtaim_primary_basin_backend_meta",{}) or {})
                    radial_history=list(ray_meta.get("radial_convergence_history",[]) or [])
                    angular_history=list(ray_meta.get("angular_convergence_history",[]) or [])
                    domain_history=list(ray_meta.get("domain_convergence_history",[]) or [])
                    radial_formal_pass=bool(ray_meta.get("radial_converged",False))
                    radial_ready=bool(ray_meta.get("radial_resolution_ready",radial_formal_pass))
                    angular_formal_pass=bool(ray_meta.get("angular_convergence_pass",ray_meta.get("angular_converged",False)))
                    angular_resolution_pass=bool(ray_meta.get("angular_resolution_ready",angular_formal_pass))
                    angular_ready=bool(angular_resolution_pass)
                    domain_pass=bool(ray_meta.get("domain_converged",False))
                    adaptive_pass=bool(ray_meta.get("adaptive_ray_contract_pass",False))
                    electron_pass=bool(ray_meta.get("electron_closure_pass",domain_pass))
                    checks={
                        "radial_resolution_ready":radial_ready,
                        "angular_resolution_ready":angular_ready,
                        "angular_production_certified":bool(ray_meta.get("angular_production_certified",False)),
                        "domain_converged":domain_pass,
                        "adaptive_ray_contract_pass":adaptive_pass,
                        "electron_closure_pass":electron_pass,
                    }
                    convergence=[{
                        "schema":"qtaim-ias-internal-convergence-record-v1",
                        "status":"PASS" if all(checks.values()) else "FAIL",
                        "PASS":bool(all(checks.values())),
                        "convergence_basis":"IAS_FIRST_INTERNAL_RADIAL_ANGULAR_DOMAIN",
                        "duplicate_outer_grid_sweep_skipped":True,
                        "legacy_quadrature_convergence_status":"SKIPPED_AS_REDUNDANT",
                        "checks":checks,
                        "radial_convergence_history":radial_history,
                        "angular_convergence_history":angular_history,
                        "domain_convergence_history":domain_history,
                        "fixed_resolution":dict(ray_meta.get("fixed_resolution",{}) or {}),
                        "electron_closure":dict(ray_meta.get("electron_closure",{}) or {}),
                        "property_convergence_gate":"not_applicable; properties were computed after the production IAS surface certificate",
                        "property_snapshot":{},
                    }]
                    log(
                        f"QTAIM[{state_name}] IAS-first convergence finalized in {time.perf_counter()-t_stage:.3f}s; "
                        "legacy outer GRID convergence=SKIPPED_AS_REDUNDANT",
                        "QTAIM"
                    )
                elif effective_backend=="label_proaim":
                    lp_meta=dict(getattr(args,"_qtaim_primary_basin_backend_meta",{}) or {})
                    lp_hist=list(lp_meta.get("angular_history",[]) or [])
                    checks={
                        "electron_closure_pass":bool(lp_meta.get("electron_closure_pass",False)),
                        "brackets_converged":bool(lp_hist and int(lp_hist[-1].get("unconverged_brackets",0))==0),
                        "unresolved_fraction_within_limit":float(lp_meta.get("unresolved_sample_fraction",1.0))
                            <=float(getattr(args,"qtaim_label_proaim_max_unresolved_fraction",1e-3)),
                    }
                    convergence=[{
                        "schema":"qtaim-label-proaim-convergence-record-v1",
                        "status":"PASS" if all(checks.values()) else "FAIL",
                        "PASS":bool(all(checks.values())),
                        "convergence_basis":"LABEL_PROAIM_ANGULAR_ESCALATION_ON_ELECTRON_CLOSURE",
                        "checks":checks,
                        "angular_convergence_history":[{k:h.get(k) for k in ("angular_points","points","electron_number","electron_error",
                                                        "max_atomic_population_change","brackets")} for h in lp_hist],
                        "fixed_resolution":dict(lp_meta.get("fixed_resolution",{}) or {}),
                        "electron_closure":{"N":lp_meta.get("electron_number"),"target":lp_meta.get("electron_number_target"),
                                            "error":lp_meta.get("electron_error"),"tolerance":lp_meta.get("electron_tolerance")},
                        "property_snapshot":{},
                    }]
                    log(f"QTAIM[{state_name}] label-PROAIM convergence record: {convergence[0]['status']} checks={checks}","QTAIM")
                elif effective_backend=="grid":
                    convergence=quadrature_convergence(field_obj,mol,args,props)
                    log(f"QTAIM[{state_name}] explicit GRID convergence done in {time.perf_counter()-t_stage:.2f}s", "QTAIM")
                else:
                    raise RuntimeError(f"Unsupported effective QTAIM backend during convergence finalization: {effective_backend}")
                args._qtaim_profile["convergence"]=float(time.perf_counter()-t_stage)
            write_json(state_dir/"quadrature_convergence.json",convergence)
            args._qtaim_convergence_mode=False
            args._qtaim_in_convergence=False
            args._qtaim_current_grid_level=int(args.grid_level)
            stages["convergence"]=True
            _write_qtaim_checkpoint(state_dir,state_fp,stages,{"fingerprint_config":fp_cfg})
        else:
            convergence=json.loads((state_dir/"quadrature_convergence.json").read_text())
            log(f"QTAIM[{state_name}] CHECKPOINT HIT: convergence reused", "CHECKPOINT")

        # Restore the baseline basin from checkpoint only after convergence.
        if basin is None and (state_dir/"basin_checkpoint.npz").exists():
            basin=_load_basin_checkpoint(state_dir)
            _memory_release_runtime("post-convergence-reload")

        # Optional property suite. Core products are cheap/validated; extended diagnostics
        # are explicitly labelled and never weaken the scientific acceptance gates.
        optional_suite=_qtaim_run_optional_property_suite(
            field_obj,basin,dm_obj,mol,cps,state_dir,flux,convergence,args,
            bcp_diagnostics=(json.loads((state_dir/"topology.json").read_text()).get("bcp_connectivity",[]) if (state_dir/"topology.json").exists() else getattr(find_cps,"last_bcp_diagnostics",[]))
        )
        for A in range(mol.natm):
            if A in optional_suite.get("extended_atomic",{}).get("atoms",{}):
                vals=optional_suite["extended_atomic"]["atoms"][A]
                props[A]["optional_multipoles"]={k:v for k,v in vals.items() if k.startswith("R+") or k.startswith("electronic_") or k=="multipole_max_rank"}
                if "K_gradient_diagnostic" in vals: props[A]["K_gradient_diagnostic"]=vals["K_gradient_diagnostic"]
        _atomic_write_json(state_dir/"extended_atomic_properties.json",optional_suite.get("extended_atomic",{}))
        _atomic_write_json(state_dir/"qtaim_property_capabilities.json",optional_suite.get("capabilities",{}))
        _atomic_write_json(state_dir/"ias_surface_properties.json",optional_suite.get("ias_surface",{}))
        # Optional-suite products are part of the canonical atomic record once computed.
        write_json(state_dir/"properties.json",props)
        write_atomic_csv(state_dir/f"{base}_{state_name}_atomic_qtaim.csv",props,mol)
        write_pair_csv(state_dir/f"{base}_{state_name}_pair_DI.csv",props,mol)

        # Explicit Problem-Atom inventory: no tolerance relaxation is allowed.
        # q(A) is a physical QTAIM observable. Its magnitude is never a failure test.
        # Only an explicit charge error/convergence field may route an atom.
        problem_atoms=[]
        if bool(getattr(args,"qtaim_problem_atom_refinement",True)):
            for A,p in props.items():
                reasons=[]
                if not bool(p.get("LI_DI_closure",{}).get("passed",False)):
                    reasons.append("LI_DI_CLOSURE")
                qerr=p.get("q(A)_error",None)
                if qerr is not None:
                    try:
                        qerr=float(qerr)
                        if np.isfinite(qerr) and qerr>float(getattr(args,"charge_tol",2e-6)):
                            reasons.append("CHARGE_CONVERGENCE")
                    except (TypeError,ValueError):
                        pass
                err=p.get("convergence_max_error",None)
                if err is not None and np.isfinite(err) and float(err)>max(float(args.quad_property_abs_tol),float(args.quad_property_rel_tol)):
                    reasons.append("PROPERTY_CONVERGENCE")
                if reasons:
                    problem_atoms.append({"atom_index":int(A),"label":f"{mol.atom_pure_symbol(A)}{A+1}","reasons":reasons})
        _recovery_meta=getattr(args,"_qtaim_primary_basin_backend_meta",{}) or {}
        _active_recovery_atoms=list((_recovery_meta.get("compact_local_angular_recovery",{}) or {}).get("execution_problem_atoms",[]) or [])
        _atomic_write_json(state_dir/"problem_atoms.json",{
            "schema":"qtaim-problem-atoms-v2",
            "count":len(problem_atoms),
            "fraction":len(problem_atoms)/max(mol.natm,1),
            "max_fraction":float(getattr(args,"qtaim_problem_atom_max_fraction",0.50)),
            "atoms":problem_atoms,
            "active_recovery_atoms":[int(x) for x in _active_recovery_atoms],
            "diagnostic_only":True,
            "qtaim_charge_is_observable":True,
            "charge_routing_basis":"q(A)_error only; never abs(q(A))",
            "policy":"targeted-recalculation-candidate; never relax scientific tolerances",
        })

        # Final, explicit per-atom scientific record.
        if bool(getattr(args,"qtaim_store_property_level_history",True)):
            _attach_atomic_convergence_errors(props,convergence)
            atomic_meta=_atomic_property_tables(
                props,mol,state_dir,
                property_meta=getattr(args,"_qtaim_property_meta",{}),
                convergence=convergence,flux=flux,qc=qc
            )
            atomic_meta["state_fingerprint"]=state_fp
            atomic_meta["density_fingerprint"]=_density_field_fingerprint(dm_obj,state_name)
            # Preserve the canonical table/output manifest generated by
            # _atomic_property_tables while adding state-level provenance.
            _pm=state_dir/"atomic_properties_manifest.json"
            try:
                _existing_meta=json.loads(_pm.read_text(encoding="utf-8")) if _pm.exists() else {}
            except Exception:
                _existing_meta={}
            _existing_meta["state_fingerprint"]=state_fp
            _existing_meta["density_fingerprint"]=atomic_meta["density_fingerprint"]
            _existing_meta["property_meta"]=getattr(args,"_qtaim_property_meta",{})
            _canonical_json_write(_pm,_existing_meta)
            atomic_meta=_existing_meta
        # Canonical state-level result ledger: hashes the scientific outputs that
        # downstream analysis should consume. It is written only after every canonical
        # product exists and before the checkpoint is marked complete.
        results_artifacts={}
        for _name in (
            "basin_backend_contract.json","properties.json","atomic_properties.json","atomic_properties_manifest.json",
            "properties_manifest.json","atomic_properties.csv","atomic_qtaim.csv",
            "delocalization_pairs.csv","pair_DI.csv","critical_points.json",
            "critical_point_properties.json","critical_point_properties.csv","molecular_graph.json",
            "molecular_graph.html","molecular_graph.xyz","molecular_graph.png",
            "integral_qc.json","flux_validation.json","quadrature_convergence.json",
            "ias_mesh.npz","ias_mesh_meta.json","ias_mesh_convergence.json","ias_manifest.json",
            "qtaim_property_capabilities.json","extended_atomic_properties.json","ias_surface_properties.json","ias_independent_triangle_flux_audit.json",
            "quadrature_telemetry.csv","results_consistency_audit.json","x2c_contracted_uncontracted_property_audit.json"
        ):
            _p=state_dir/_name
            if _p.exists(): results_artifacts[_name]=_artifact_record(_p)
        results_manifest={
            "schema":"qtaim-results-manifest-v1",
            "script_version":SCRIPT_VERSION,
            "release_revision":RELEASE_REVISION,
            "state":state_dir.name,
            "state_fingerprint":state_fp,"ias_domain_policy_revision":QTAIM_IAS_DOMAIN_POLICY_REVISION,
            "density_fingerprint":_density_field_fingerprint(dm_obj,state_name),
            "scientific_status":scientific_status,
            "canonical_properties":"atomic_properties.json",
            "canonical_atomic_table":"atomic_properties.csv",
            "canonical_pair_table":"delocalization_pairs.csv",
            "occupied_spinor_crosscheck":atomic_meta.get("occupied_spinor_crosscheck",{}),
            "artifacts":results_artifacts,
        }
        _canonical_json_write(state_dir/"results_manifest.json",results_manifest)
        stages["complete"]=True
        _write_qtaim_checkpoint(state_dir,state_fp,stages,{"fingerprint_config":fp_cfg})
        _write_root_checkpoint_manifest()
        args._qtaim_profile["total"]=float(time.perf_counter()-t_qtaim); log(f"QTAIM[{state_name}] COMPLETE total={args._qtaim_profile['total']:.2f}s", "QTAIM")
        return {"counts":counts,"poincare_hopf":ph,"basin_meta":quad_meta,"props":props,"qc":qc,"flux":flux,"convergence":convergence,"field":field_obj,"basin":basin,"critical_points":cps,"problem_atoms":problem_atoms}

    if args.qtaim_state in {"dhf","both"}:
        log("QTAIM primary state = converged 4c DHF", "STATE")
        dhf_qtaim=run_qtaim_state("dhf",dhf_field,dhf.make_rdm1(),None)
        write_json(artifacts/"dhf_qtaim_summary.json",{k:v for k,v in dhf_qtaim.items() if k not in {"props","field","basin"}})

    if args.stop_after == "qtaim":
        write_json(artifacts/"stage_stop.json", {"stop_after":"qtaim","dhf_qtaim":bool(dhf_qtaim is not None)})
        log("STOP_AFTER_QTAIM: requested QTAIM stage completed", "SUCCESS")
        print("STOP_AFTER_QTAIM:", artifacts)
        return

    x2c_property_representation_audit={"status":"NOT_RUN"}
    if args.skip_x2c:
        if bool(getattr(args,"export_wfx",False)):
            fail("--wfx-export requires the X2C branch; cannot export a spinor-derived WFX when --skip-x2c is active.")
        log("X2C branch explicitly skipped; QTAIM authoritative state must therefore be DHF", "WARN")
    else:
        if args.two_electron_soc != "none":
            fail("The selected two-electron SOC provider is not implemented in the validated PySCF backend.")
        if args.require_two_electron_soc:
            fail("Two-electron SOC was explicitly required, but no verified 2e-SOC provider is configured.")
        t_x2c=time.perf_counter()
        rep=None
        x2c_project_meta=None
        qtaim_input_report={}
        try:
            rep,qtaim_input_report=_qtaim_load_authoritative_qtaim_input(qtaim_input_root,mol,args)
        except Exception as exc:
            qtaim_input_report={"status":"MISS","reason":f"{type(exc).__name__}: {exc}"}
            rep=None
        if rep is not None:
            log(
                "DHF -> X2C authoritative QTAIM input CACHE HIT: "
                f"reusing persisted decoupled state dm4_hash={qtaim_input_report.get('density_hash','')[:16]}",
                "CHECKPOINT"
            )
            x2c_project_meta=getattr(rep,"projection_diagnostics",{}) or {}
            x2c_project_meta=dict(x2c_project_meta)
            x2c_project_meta["persistent_qtaim_input_cache_reused"]=True
            write_json(artifacts/"qtaim_input_cache_reuse.json",qtaim_input_report)
        else:
            if qtaim_input_report:
                write_json(artifacts/"qtaim_input_cache_miss.json",qtaim_input_report)
                log(
                    "DHF -> X2C authoritative QTAIM input CACHE MISS: "
                    + str(qtaim_input_report.get("reason", qtaim_input_report.get("status","MISS"))),
                    "CACHE",
                )
            rep,x2c_project_meta=project_dhf_density_to_x2c(mol,args,x2c_artifacts,dhf)
            try:
                _qtaim_write_authoritative_qtaim_input(
                    qtaim_input_root, mol, args, rep,
                    dcb_manifest=json.loads((scf_artifacts/"manifest.json").read_text(encoding="utf-8"))
                    if (scf_artifacts/"manifest.json").exists() else None
                )
                log(
                    f"DHF -> X2C authoritative QTAIM input cache written: {qtaim_input_root}",
                    "CHECKPOINT"
                )
            except Exception as exc:
                log(
                    f"Authoritative QTAIM input cache write failed: {type(exc).__name__}: {exc}",
                    "WARN"
                )
        if bool(getattr(args,"x2c_soc_benchmark_only",False)):
            benchmark_record_path=Path(artifacts)/"benchmark_case_record.json"
            audit_path=Path(artifacts)/"x2c_forensic_operator_audit.json"
            audit=json.loads(audit_path.read_text(encoding="utf-8")) if audit_path.exists() else {}
            _atomic_write_json(benchmark_record_path,{
                "schema":"qtaim-soc-benchmark-case-v1",
                "script_version":SCRIPT_VERSION,
                "release_revision":RELEASE_REVISION,
                "input":str(Path(args.input).resolve()),
                "rdhf_energy_ha":float(dhf.e_tot),
                "x2c_projection_residual_4c":float(x2c_project_meta.get("projection_residual_4c",np.nan)),
                "x2c_forensic_status":audit.get("status"),
                "x2c_forensic_audit":audit,
                "scientific_status":"PASS_INTERNAL_X2C_SOC_BENCHMARK"
            })
            _atomic_write_json(Path(artifacts)/"stage_stop.json",{
                "stop_after":"x2c_soc_benchmark_only",
                "rdhf_energy_ha":float(dhf.e_tot),
                "x2c_projection_residual_4c":float(x2c_project_meta.get("projection_residual_4c",np.nan)),
                "scientific_status":"PASS_INTERNAL_X2C_SOC_BENCHMARK",
            })
            log(f"DHF -> X2C forensic benchmark completed in {time.perf_counter()-t_x2c:.2f}s", "SUCCESS")
            log("X2C SOC benchmark-only stage completed; QTAIM intentionally skipped", "SUCCESS")
            print("PASS_INTERNAL_X2C_SOC_BENCHMARK:", artifacts)
            return
        log(f"DHF -> X2C decoupled representation built in {time.perf_counter()-t_x2c:.2f}s", "X2C")
        _qtaim_apply_main_native_thread_policy(args,stage="x2c_qtaim")
        _t_fac=time.perf_counter()
        x2c_field=PhysicalDensity4C(rep,args); x2c=None; x2c_transfer=None
        _t_field_init=time.perf_counter()-_t_fac
        # One exact occupied-spinor factor is reused by QTAIM ray scalar workers.
        # It is enabled only after the existing strict D4/S4 representation contract.
        try:
            _scalar_Cocc,_scalar_Cmeta=_qtaim_occupied_spinor_factor(
                np.asarray(rep.dm4,complex),np.asarray(rep.overlap4,complex),args
            )
            _scalar_recon=float(_scalar_Cmeta.get("density_reconstruction_error",np.inf))
            _scalar_ortho=float(_scalar_Cmeta.get("metric_orthonormality_error",np.inf))
            if (
                _scalar_recon <= max(float(getattr(args,"qtaim_property_occupied_mo_max_reconstruction_error",1e-10)),
                                     _qtaim_occupied_factor_rounding_allowance(_scalar_Cmeta))
                and _scalar_ortho <= float(getattr(args,"qtaim_property_occupied_mo_max_orthonormality_error",1e-10))
            ):
                args._qtaim_scalar_occupied_factor=np.ascontiguousarray(_scalar_Cocc)
                x2c_field._occupied_scalar_factor=np.ascontiguousarray(_scalar_Cocc)
                args._qtaim_scalar_occupied_factor_meta=dict(_scalar_Cmeta)
                log(
                    "QTAIM scalar occupied-factor hot path: ENABLED "
                    f"occupied={_scalar_Cocc.shape[1]} dim={_scalar_Cocc.shape[0]} "
                    f"recon={_scalar_recon:.3e} (metric; AO-forensic={float(_scalar_Cmeta.get('density_reconstruction_error_ao_coefficient_forensic',np.nan)):.1e} "
                    f"S4cond={float(_scalar_Cmeta.get('s4_condition_number',np.nan)):.1e}; input idempotency "
                    f"{float(_scalar_Cmeta.get('input_metric_idempotency_defect',np.nan)):.1e}) ortho={_scalar_ortho:.3e} "
                    f"wall={time.perf_counter()-_t_fac:.2f}s field_init={_t_field_init:.2f}s "
                    f"factor={_scalar_Cmeta.get('wall_seconds')}",
                    "RESOURCE",
                )
            else:
                args._qtaim_scalar_occupied_factor=None
                log(
                    "QTAIM scalar occupied-factor hot path: REJECTED "
                    f"recon={_scalar_recon:.3e} ortho={_scalar_ortho:.3e} input idempotency="
                    f"{float(_scalar_Cmeta.get('input_metric_idempotency_defect',np.nan)):.3e}",
                    "RESOURCE",
                )
        except Exception as _scalar_exc:
            args._qtaim_scalar_occupied_factor=None
            args._qtaim_scalar_occupied_factor_meta={"status":"UNAVAILABLE","reason":f"{type(_scalar_exc).__name__}: {_scalar_exc}"}
            log(
                "QTAIM scalar occupied-factor hot path unavailable; dense reference retained: "
                + str(args._qtaim_scalar_occupied_factor_meta),
                "RESOURCE",
            )
        # Cheap correctness witness for the hot-path scalar/gradient factorization.
        if args._qtaim_scalar_occupied_factor is not None:
            try:
                pts=np.asarray([mol.atom_coord(i) for i in range(min(int(mol.natm),12))],float)
                _old_fac=x2c_field._occupied_scalar_factor
                x2c_field._occupied_scalar_factor=None
                _rho_ref,_g_ref=x2c_field._rho_grad_fast(pts)
                x2c_field._occupied_scalar_factor=_old_fac
                _rho_hot=x2c_field.scalar_value(pts)
                _rho_grad_hot,_g_hot=x2c_field.gradient_values(pts)
                # relative to max(1,|rho|) (absolute 1e-10 at a nucleus with
                # rho~3e2 left only a 1.4x margin for C; heavy elements have rho~1e6).
                _sr=max(1.0,float(np.max(np.abs(_rho_ref)))) if len(pts) else 1.0
                _sgr=max(1.0,float(np.max(np.abs(_g_ref)))) if len(pts) else 1.0
                rho_err=float(np.max(np.abs(_rho_ref-_rho_hot)))/_sr if len(pts) else 0.0
                grad_err=float(np.max(np.abs(_g_ref-_g_hot)))/_sgr if len(pts) else 0.0
                rho_grad_api_err=float(np.max(np.abs(_rho_ref-_rho_grad_hot)))/_sr if len(pts) else 0.0
                _occ_allow=_qtaim_occupied_factor_rounding_allowance(getattr(args,"_qtaim_scalar_occupied_factor_meta",None))
                tol_hot=max(1e-10,float(getattr(args,"qtaim_property_occupied_mo_max_reconstruction_error",1e-10)),_occ_allow)
                _ok_rel=rho_err<=tol_hot and rho_grad_api_err<=tol_hot and grad_err<=max(tol_hot,1e-8)
                _wit={"rho_max_rel":rho_err,"gradient_api_rho_max_rel":rho_grad_api_err,"gradient_max_rel":grad_err,"points":int(len(pts))}
                if not _ok_rel and len(pts):
                    # near a heavy nucleus the dense contraction itself is round-off limited:
                    # accept differences inside its forward-error bound (gold: 8.3e-8 relative)
                    _rb,_gb,_hb=_qtaim_dense_roundoff_bounds(x2c_field,pts)
                    _fr,_fg,_fh,_fdelta=_qtaim_factor_difference_bounds(x2c_field,pts,args._qtaim_scalar_occupied_factor)
                    _rb=_rb+_fr; _gb=_gb+_fg; _hb=_hb+_fh
                    _ok_rel=bool(np.all(np.abs(_rho_ref-_rho_hot)<=np.maximum(_rb,tol_hot*_sr))
                                 and np.all(np.abs(_rho_ref-_rho_grad_hot)<=np.maximum(_rb,tol_hot*_sr))
                                 and np.all(np.abs(_g_ref-_g_hot)<=np.maximum(_gb,max(tol_hot,1e-8)*_sgr)))
                    _wit.update({"roundoff_bound_used":True,"factor_metric_defect":_fdelta,
                                 "gradient_difference_over_bound":float(np.max(np.abs(_g_ref-_g_hot)/np.maximum(_gb,1e-300))),
                                 "rho_difference_over_bound":float(np.max(np.abs(_rho_ref-_rho_hot)/np.maximum(_rb,1e-300)))})
                _wit["status"]="PASS" if _ok_rel else "FAIL"
                args._qtaim_scalar_hotpath_equivalence=_wit
                log("QTAIM scalar/gradient occupied-factor hot-path witness: "+str(_wit),"OK" if _ok_rel else "WARN")
                if not _ok_rel:
                    # the dense D4 route is the reference: keep it, at the cost of speed
                    args._qtaim_scalar_occupied_factor=None
                    x2c_field._occupied_scalar_factor=None
                    log("QTAIM occupied-factor hot path DISABLED: the dense D4 route evaluates the density "
                        "(same results, slower)","WARN")
            except Exception:
                x2c_field._occupied_scalar_factor=args._qtaim_scalar_occupied_factor
                raise
        if args._qtaim_scalar_occupied_factor is not None:
            try:
                # the Hessian/Laplacian route (CP Newton, connectivity, L(A)
                # audits) uses the same occupied factor.  Witness it against the dense
                # D4 route on nuclei and bond midpoints; on failure the dense route stays.
                _xyz=np.asarray(mol.atom_coords(),float)
                _mid=[0.5*(_xyz[i]+_xyz[j]) for i in range(len(_xyz)) for j in range(i+1,len(_xyz))
                      if float(np.linalg.norm(_xyz[i]-_xyz[j]))<3.5][:12]
                _hp=np.vstack([pts]+([np.asarray(_mid,float)] if _mid else []))
                x2c_field._occupied_derivatives_enabled=False
                _rD,_gD,_HD,_lD=x2c_field.derivatives(_hp)
                x2c_field._occupied_derivatives_enabled=True
                _rO,_gO,_HO,_lO=x2c_field.derivatives(_hp)
                _scale=lambda a: max(1.0,float(np.max(np.abs(a)))) if np.size(a) else 1.0
                _hess_eq={"rho_rel":float(np.max(np.abs(_rD-_rO)))/_scale(_rD),
                          "grad_rel":float(np.max(np.abs(_gD-_gO)))/_scale(_gD),
                          "hess_rel":float(np.max(np.abs(_HD-_HO)))/_scale(_HD),
                          "lap_rel":float(np.max(np.abs(_lD-_lO)))/_scale(_lD),
                          "points":int(len(_hp))}
                _hess_eq["tolerance"]=max(1e-9,_occ_allow)
                _hess_eq["status"]="PASS" if max(_hess_eq["rho_rel"],_hess_eq["grad_rel"],_hess_eq["hess_rel"],_hess_eq["lap_rel"])<=_hess_eq["tolerance"] else "FAIL"
                if _hess_eq["status"]!="PASS":
                    _rb,_gb,_hb=_qtaim_dense_roundoff_bounds(x2c_field,_hp)
                    _fr,_fg,_fh,_fdelta=_qtaim_factor_difference_bounds(x2c_field,_hp,args._qtaim_scalar_occupied_factor)
                    _rb=_rb+_fr; _gb=_gb+_fg; _hb=_hb+_fh
                    _tl=_hess_eq["tolerance"]
                    _ok=(np.all(np.abs(_rD-_rO)<=np.maximum(_rb,_tl*_scale(_rD)))
                         and np.all(np.abs(_gD-_gO)<=np.maximum(_gb,_tl*_scale(_gD)))
                         and np.all(np.abs(np.asarray(_HD)-np.asarray(_HO))<=np.maximum(_hb,_tl*_scale(_HD)))
                         and np.all(np.abs(_lD-_lO)<=np.maximum(np.trace(_hb,axis1=1,axis2=2),_tl*_scale(_lD))))
                    _hess_eq["roundoff_bound_used"]=True
                    _hess_eq["hessian_difference_over_bound"]=float(np.max(np.abs(np.asarray(_HD)-np.asarray(_HO))/np.maximum(_hb,1e-300)))
                    _hess_eq["status"]="PASS" if _ok else "FAIL"
                x2c_field._occupied_derivatives_enabled=(_hess_eq["status"]=="PASS")
                args._qtaim_occupied_derivatives_equivalence=_hess_eq
                log("QTAIM Hessian/Laplacian occupied-factor hot-path witness: "+str(_hess_eq),
                    "OK" if _hess_eq["status"]=="PASS" else "WARN")
                _km=dict(getattr(x2c_field,"_occ_kramers_meta",{}) or {})
                args._qtaim_occupied_kramers_meta=_km
                log("QTAIM occupied-factor Kramers pairing: "
                    f"status={_km.get('status')} pairs={_km.get('kramers_pairs')} "
                    f"W_kramers={_km.get('W_kramers')} pointwise_rho={_km.get('pointwise_density_rel_dev')} "
                    f"reason={_km.get('reason')}; fused real-GEMM kernels "
                    f"{'evaluate N/2 representatives' if _km.get('status')=='PASS' else 'evaluate all N occupied spinors'}",
                    "RESOURCE")
            except Exception:
                x2c_field._occupied_scalar_factor=args._qtaim_scalar_occupied_factor
                raise
        log("QTAIM X2C state = DHF-derived decoupled 2c representation (no X2C reoptimization)","STATE")
        density_contract=_qtaim_x2c_density_provenance_audit(x2c_field,rep,mol,args,artifacts)
        log(
            f"QTAIM density contract: status={density_contract.get('status')} "
            f"N2c={density_contract.get('electron_number_2c'):.12f} "
            f"N4c={density_contract.get('electron_number_4c'):.12f} "
            f"rho_additivity={density_contract.get('rho_additivity_max_abs'):.3e} "
            f"rho_cross={density_contract.get('rho_cross_max_abs'):.3e} "
            f"rhoL_min={density_contract.get('rho_large_min'):.3e} "
            f"rhoS_min={density_contract.get('rho_small_min'):.3e} "
            f"rho_min={density_contract.get('rho_total_min'):.3e} "
            f"Im(D4)_rel={density_contract.get('dm4_imag_relative_norm'):.3e} "
            f"projection_residual="
            f"{density_contract.get('projection_residual_4c'):.3e} "
            f"(status={density_contract.get('projection_residual_4c_status')})"
            if density_contract.get('projection_residual_4c') is not None
            else f"Im(D4)_rel={density_contract.get('dm4_imag_relative_norm'):.3e} "
                 f"projection_residual=NOT_COMPUTED_BY_THIS_CONTRACT_PATH",
            "QTAIM")
        if bool(getattr(args,"wavefunction_export",True)) or str(getattr(args,"stop_after","all"))=="wavefunction":
            _wdir=Path(args.wavefunction_dir).expanduser().resolve() if getattr(args,"wavefunction_dir",None) \
                else Path(args.input).resolve().parent/f"{base}_wavefunction"
            try:
                _qtaim_export_wavefunction(mol,dhf,rep,x2c_field,args,_wdir)
            except Exception as _wexc:
                log(f"Wavefunction export failed (QTAIM continues): {type(_wexc).__name__}: {_wexc}","WARN")
        if str(getattr(args,"stop_after","all"))=="wavefunction":
            args._qtaim_partial_stop=True
            write_json(artifacts/"stage_stop.json",{"stop_after":"wavefunction"})
            log("STOP_AFTER_WAVEFUNCTION: wavefunction folder written; QTAIM not run","SUCCESS")
            print("STOP_AFTER_WAVEFUNCTION:",artifacts); return
        # Hard preflight is an explicit execution-policy branch. Production disables the
        # independent DHF-vs-X2C spatial audit; the field-injection witness inside
        # run_qtaim_state remains the authoritative cheap field boundary before topology.
        if bool(getattr(args,"x2c_density_audit_preflight_enabled",True)):
            x2c_preflight=x2c_density_audit_preflight(
                dhf_field,x2c_field,mol,args,artifacts
            )
        else:
            x2c_preflight={
                "schema":DENSITY_AUDIT_SCHEMA,"status":"SKIPPED_BY_POLICY","PASS":True,
                "reason":"production execution profile disables the independent spatial preflight",
                "samples":0
            }
            write_json(Path(artifacts)/"x2c_density_spatial_audit_preflight.json",x2c_preflight)
            log("QTAIM production profile: independent X2C spatial preflight SKIPPED_BY_POLICY","QTAIM")
        x2c_qtaim=None
        if int(mol.natm)==1:
            # Isolated atom: the QTAIM partition is trivial (one basin = all space).
            _iso=_qtaim_isolated_atom_state(x2c_field,mol,rep,args,artifacts/"qtaim_x2c_projected_dhf",title=f"{base} [isolated atom]")
            log("FINAL SCIENTIFIC STATUS: "+("PASS_INTERNAL_QC" if _iso.get("PASS") else "FAIL_ISOLATED_ATOM_CHECKS")+
                " (isolated atom: trivial QTAIM partition)","SUCCESS" if _iso.get("PASS") else "ERROR")
            return
        _astate=str(getattr(args,"analysis_state","") or "").strip()
        if bool(getattr(args,"analysis_server",False)) and _astate and _astate not in {"x2c_projected_dhf","qtaim_x2c_projected_dhf"}:
            # Analysis server for another analysed state (correlated, excited, 2c Hamiltonian): the density
            # saved by the run (<state>_state_density.npz) is loaded; nothing is recomputed.
            import dataclasses as _dc
            _st=_astate[6:] if _astate.startswith("qtaim_") else _astate
            _npz=Path(artifacts)/f"{_st}_state_density.npz"
            if not _npz.exists():
                fail(f"Analysis state {_st}: {_npz.name} not found; run the calculation of that state first")
            _z=np.load(_npz,allow_pickle=False)
            _rep=_dc.replace(rep,U=np.asarray(_z["U"],complex),dm2=np.asarray(_z["dm2c"],complex),dm4=np.asarray(_z["dm4"],complex))
            args._qtaim_scalar_occupied_factor=None; args._qtaim_scalar_occupied_factor_meta=None
            args.qtaim_property_occupied_mo_kernel=False
            _fld=PhysicalDensity4C(_rep,args)
            args._qtaim_density_provenance=_qtaim_x2c_density_provenance_audit(_fld,_rep,mol,args,None)
            log(f"Analysis server: state {_st} loaded from {_npz.name}","STATE")
            run_qtaim_state(_st,_fld,_rep.dm4,_rep)
            return
        if args.qtaim_state in {"x2c","both"}:
            try:
                x2c_qtaim=run_qtaim_state("x2c_projected_dhf",x2c_field,rep.dm4,rep)
            except _QTAIMStopRequested as _stop:
                args._qtaim_partial_stop=True
                write_json(artifacts/"stage_stop.json",{"stop_after":str(_stop)})
                log(f"STOP_AFTER_{str(_stop).upper()}: critical points, molecular graph, plane and Laplacian maps "
                    f"written in {artifacts}; basins not integrated","SUCCESS")
                print(f"STOP_AFTER_{str(_stop).upper()}:",artifacts); return
            if str(getattr(args,"qtaim_execution_profile","production"))=="forensic":
                independent_points=_independent_density_audit_points(mol,args)
                x2c_density_audit_meta=x2c_density_audit(
                    dhf_field,x2c_field,mol,x2c_qtaim["basin"],args,artifacts,
                    points=independent_points
                )
            else:
                x2c_density_audit_meta={"status":"SKIPPED_PRODUCTION_PROFILE","reason":"QTAIM-only production; DHF-vs-X2C spatial audit is forensic/out-of-spine"}
                write_json(Path(artifacts)/"x2c_density_spatial_audit.json",x2c_density_audit_meta)
                log("QTAIM production profile: post-QTAIM DHF-vs-X2C spatial audit skipped", "QTAIM")
            # Contracted/uncontracted X2C QTAIM identity is a forensic sensitivity
            # study, not part of the authoritative production motor.  Do not even
            # construct the audit GHF object in the production profile.
            if (str(getattr(args,"qtaim_execution_profile","production")).lower()=="forensic"
                    or bool(getattr(args,"qtaim_x2c_property_audit",False))):
                x2c_property_representation_audit=_qtaim_x2c_property_representation_audit(
                    x2c1e_ghf(scf.GHF(mol)),rep,x2c_qtaim,mol,args,artifacts
                )
            else:
                x2c_property_representation_audit={
                    "status":"SKIPPED_PRODUCTION_PROFILE",
                    "reason":"representation-sensitivity audit is forensic/out-of-spine"
                }
                write_json(Path(artifacts)/"x2c_contracted_uncontracted_property_audit.json",
                           x2c_property_representation_audit)
            args._qtaim_x2c_property_audit=dict(x2c_property_representation_audit or {})
        else:
            x2c_property_representation_audit={"status":"NOT_RUN"}
        rep_reopt=None
        _legacy_corr=str(getattr(args,"post_hf_reference","nopair4c"))=="x2c1e"
        if _legacy_corr and _post_hf_methods(args):
            _lm=_post_hf_methods(args)
            if len(_lm)!=1 or _lm[0] not in {"gmp2","gccsd","gccsd_t"}:
                fail("--post-hf-reference x2c1e (legacy) runs one of gmp2, gccsd, gccsd_t; CISD, CASCI and several "
                     "methods per run need --post-hf-reference nopair4c or mmf2c")
            args.post_hf=_lm[0]
        if str(getattr(args,"post_hf","none")).lower()!="none" and not _legacy_corr and args.qtaim_state in {"x2c","both"}:
            args._correlated_state_summaries=_run_nopair_correlated_states(mol,dhf,rep,args,artifacts,run_qtaim_state)
        if str(getattr(args,"x2c_amf_comparison","none")).lower()!="none" and args.qtaim_state in {"x2c","both"}:
            args._amf_comparison=_run_amf_hamiltonian_comparison(mol,dhf,rep,args,artifacts,run_qtaim_state)
        if str(getattr(args,"scf_states","") or "").strip():
            args._scf_states=_run_native_scf_states(mol,dhf,rep,args,artifacts,run_qtaim_state)
        if args.x2c_reoptimize or (_legacy_corr and str(getattr(args,"post_hf","none")) != "none" and bool(getattr(args,"post_hf_auto_reoptimize_x2c",True))):
            log("Independent X2C-GHF reoptimization requested by audit/correlation workflow","STATE")
            x2c,x2c_transfer=build_x2c_ghf_from_dhf(mol,args,artifacts,dhf); rep_reopt=reconstruct_x2c_density(x2c,args)
            args._wfx_lift_4c=rep_reopt.U
            np.save(artifacts/"x2c_reoptimized_dm2.npy",rep_reopt.dm2); np.save(artifacts/"x2c_reoptimized_dm4.npy",rep_reopt.dm4); write_json(artifacts/"x2c_reoptimized_transfer.json",asdict(x2c_transfer))
        correlation_result = _run_optional_post_hf(x2c, rep_reopt) if (_legacy_corr and str(getattr(args,"post_hf","none")) != "none") else None
        if correlation_result is not None and args.qtaim_state in {"x2c","both"}:
            try:
                corr_state = f"x2c_{correlation_result['method']}"
                run_qtaim_state(corr_state, correlation_result["field"], correlation_result["rep"].dm4, correlation_result["rep"])
            except Exception as exc:
                if args.strict:
                    raise
                log(f"Correlated QTAIM branch failed: {exc}", "WARN")
        args._wfx_export_meta = _export_wfx_from_qtaim_state(
            mol,rep,args,artifacts,x2c=x2c if args.x2c_reoptimize else None
        )
        if args.stop_after == "x2c":
            _stop_proj_diag = dict(x2c_project_meta or {})
            _stop_proj_residual = _stop_proj_diag.get("projection_residual_4c", None)
            write_json(artifacts/"stage_stop.json",{
                "stop_after":"x2c",
                "dhf_energy_ha":float(dhf.e_tot),
                "x2c_reoptimized":bool(args.x2c_reoptimize),
                "projected_dhf_x2c_residual":None if _stop_proj_residual is None else float(_stop_proj_residual),
                "projected_dhf_x2c_residual_status":"NOT_COMPUTED_BY_THIS_CONTRACT_PATH" if _stop_proj_residual is None else "COMPUTED",
                "density_audit_preflight":bool(x2c_preflight.get("PASS",True))
            })
            log("STOP_AFTER_X2C: DHF-derived X2C decoupling completed and passed representation invariants","SUCCESS"); print("STOP_AFTER_X2C:",artifacts); return

        # Compare the two converged physical densities on a common adaptive-QTAIM sample.
        if dhf_qtaim is not None and x2c_qtaim is not None:
            sample=dhf_qtaim["basin"].coords[::max(1,len(dhf_qtaim["basin"].coords)//5000)]
            rd=dhf_qtaim["field"].scalar_value(sample); rx=x2c_qtaim["field"].scalar_value(sample)
            density_diff={"samples":len(sample),"rms":float(np.sqrt(np.mean((rd-rx)**2))),"max_abs":float(np.max(np.abs(rd-rx)))}
            write_json(artifacts/"dhf_x2c_density_difference.json",density_diff)
        else:
            density_diff=None

    # The 4c DHF is the relativistic reference; the default scientific QTAIM
    # state is the reconstructed positive-energy X2C density.
    if args.qtaim_authoritative_state=="dhf":
        primary=dhf_qtaim
    elif args.qtaim_authoritative_state=="x2c":
        primary=x2c_qtaim
    else:
        primary=x2c_qtaim if x2c_qtaim is not None else dhf_qtaim
    if primary is None:
        fail("No QTAIM state was executed")

    _external_reference_audit = {
        "schema":"qtaim-external-reference-audit-v1",
        "status":"DISABLED_BY_DESIGN",
        "authority":"INTERNAL_QTAIM_ONLY",
        "aimall_required":False,
        "iasviz_required":False,
        "automatic_discovery":False,
        "production_mutation_allowed":False,
    }
    args._qtaim_aimall_reference_audit = _external_reference_audit
    log("External reference audit: DISABLED_BY_DESIGN; scientific authority=INTERNAL_QTAIM_ONLY", "QTAIM")

    write_json(artifacts/"integral_qc.json",primary["qc"])
    write_json(artifacts/"quadrature_convergence.json",primary["convergence"])
    write_json(artifacts/"flux_validation.json",primary["flux"])

    # Aggregate scientific status; do not hard-code PASS in the final manifest.
    primary_convergence_pass = bool(primary["convergence"] and primary["convergence"][-1].get("PASS",False)) if isinstance(primary.get("convergence"),list) else False
    _pf=dict(primary.get("flux",{}) or {})
    _pf_pass=bool(_pf.get("PASS",False))
    _pf_status_raw=_pf.get("status")
    if _pf_status_raw is None:
        _pf_status="PASS" if _pf_pass else "FAIL"
        _pf_status_source="DERIVED_FROM_PASS_LEGACY_COMPAT"
    else:
        _pf_status=str(_pf_status_raw).upper()
        _pf_status_source="CERTIFICATE_FIELD"
        if bool(_pf_status=="PASS")!=_pf_pass:
            if args.strict:
                fail(
                    "Production IAS surface certificate status/PASS disagreement: "
                    f"status={_pf_status_raw!r} PASS={_pf_pass}"
                )
            log(
                "Production IAS surface certificate status/PASS disagreement: "
                f"status={_pf_status_raw!r} PASS={_pf_pass}; PASS remains canonical",
                "WARN",
            )
    _pf["status"]=_pf_status
    _pf["status_source"]=_pf_status_source
    primary["flux"]=dict(_pf)
    primary_flux_pass = bool(
        _pf_pass and
        _pf_status=="PASS" and
        _pf.get("surface_source") in {"ias_construction_certificate","final_ias_mesh","gradient_path_label_bisection"}
    )
    _qc = primary.get("qc",{}) or {}
    # Strict property gates remain visible diagnostics. The final mandatory
    # production ledger consumes the same validated COMPACT_AUTO contract
    # emitted by validate_qtaim(), rather than reconstructing a stricter policy.
    primary_qc_strict_pass = bool(
        _qc.get("PASS_electron_number",False)
        and _qc.get("PASS_charge",False)
        and _qc.get("PASS_laplacian",False)
        and not _qc.get("per_atom_LI_DI_failures",[])
    )
    primary_production_acceptance = bool(_qc.get("production_acceptance",False))
    primary_production_li_di_pass = bool(
        _qc.get("production_li_di_pass",_qc.get("PASS_LI_DI_closure",False))
    )
    primary_strict_li_di_pass = bool(not _qc.get("per_atom_LI_DI_failures",[]))
    x2c_repr_audit=getattr(args,"_qtaim_x2c_representation_audit",{}) or {}
    x2c_prop_audit=locals().get("x2c_property_representation_audit",getattr(args,"_qtaim_x2c_property_audit",{"status":"NOT_RUN"})) or {}
    # Canonicalize the production context at the final consumer boundary.
    # Older releases emitted COMPACT_AUTO while 113.0 emitted AIMALL_AUTO.
    # Both labels denote the same documented Auto acceptance contract; the
    # scientific gates themselves are unchanged.
    production_context_raw=str(_qc.get("production_context","")).upper().strip()
    aimall_auto_context=production_context_raw in {"AIMALL_AUTO","COMPACT_AUTO"}
    canonical_production_context="AIMALL_AUTO" if aimall_auto_context else production_context_raw
    _aimall_ref = getattr(args,"_qtaim_aimall_reference_audit",{}) or {}
    _aimall_external_gate = (
        bool(_aimall_ref.get("status")=="PASS")
        if bool(getattr(args,"aimall_reference_required",False)) else True
    )
    mandatory_gates={
        "dhf":bool(dhf.converged),
        "x2c_density":bool(locals().get("x2c_preflight",{}).get("PASS",True)),
        "topology":bool(int(primary.get("poincare_hopf",0) or 0)==1 or getattr(args,"_qtaim_topology_incomplete",None)),
        "ias":bool(primary_flux_pass),
        "li_di":True if aimall_auto_context else bool(primary_production_li_di_pass),
        # AIMAll-Auto production accepts the explicit production electron-closure
        # certificate. Strict successive convergence remains a diagnostic and is still
        # authoritative under GENERAL_STRICT.
        "quadrature":(
            bool(_qc.get("electron_closure_production_pass", False))
            if aimall_auto_context else bool(primary_convergence_pass)
        ),
        "integral_qc":bool(primary_production_acceptance) if aimall_auto_context else bool(primary_qc_strict_pass),
        "aimall_external_reference":bool(_aimall_external_gate),
    }
    # Dataflow invariant: the production electron-closure certificate is emitted
    # by validate_qtaim() in primary["qc"], not in the convergence-history record.
    if aimall_auto_context and "_qc" not in locals():
        raise RuntimeError("AIMAll-Auto ledger missing primary QC record.")
    all_mandatory=bool(all(mandatory_gates.values()))
    x2c_status=str(x2c_repr_audit.get("status","PASS")).upper()
    x2c_resolution=getattr(args,"_qtaim_x2c_soc_resolution",{}) or x2c_repr_audit.get("production_resolution",{}) or {}
    soc_fail_resolved=bool(x2c_status=="FAIL_SOC_CONTRACTION" and str(x2c_resolution.get("status","")).upper()=="AUTO_UNCONTRACTED" and x2c_resolution.get("production_uncontracted",False))
    repr_fail=bool(
        str(x2c_prop_audit.get("status","PASS")).upper()=="FAIL"
        or x2c_status in {"FAIL_PROJECTION_IDENTITY","FAIL_CONDITIONING","FAIL_TIME_REVERSAL"}
        or (x2c_status=="FAIL_SOC_CONTRACTION" and not soc_fail_resolved)
    )
    repr_warn=bool(
        bool(getattr(args,"_qtaim_topology_incomplete",None))
        or x2c_status in {"WARN","WARN_TIME_REVERSAL","UNAVAILABLE"}
        or soc_fail_resolved
        or str(x2c_prop_audit.get("status","PASS")).upper() in {"WARN","UNAVAILABLE"}
    )
    primary_scientific_pass=bool(all_mandatory and not repr_fail)
    if repr_fail:
        scientific_status="FAIL_REPRESENTATION_AUDIT"
    elif primary_scientific_pass and repr_warn:
        scientific_status="PASS_WITH_WARNINGS"
    elif primary_scientific_pass:
        scientific_status="PASS_INTERNAL_QC"
    else:
        scientific_status="INCOMPLETE_QC"

    manifest={
        "schema":FINAL_MANIFEST_SCHEMA,
        "script":SCRIPT_VERSION,
        "run_generation":getattr(args,"_run_generation",None),
        "script_sha256":_script_sha256(),
        "config_snapshot_sha256":hashlib.sha256(json.dumps(RunConfigSnapshot.from_namespace(args).as_dict(),sort_keys=True,default=str).encode()).hexdigest(),
        "input":str(inp),"input_sha256":sha256_file(inp),
        "orca_version":orca_version,"coordinate_units":coord_units,"coordinate_conversion_to_bohr":coord_factor,
        "orca_json":str(generated_json) if generated_json.exists() else (str(existing_json) if existing_json.exists() else None),
        "extraction_method":method,"source_method":source_method,"source_hftyp":source.hftyp,"source_mo_layout":source.layout,
        "source_basis_source_path":basis_source_path,"source_ao_dimension_audit":source_dim_audit,"source_transfer":asdict(transfer_meta),
        "source_integral_audit":integral_audit,
        "source_finite_nucleus_input":rel,
        "orca_export":export_meta,
        "bson_backend":{"available":bool(_bson_module is not None),"module":getattr(_bson_module,"__file__",None),"decode_all":bool(_bson_module is not None and hasattr(_bson_module,"decode_all"))},
        "target":{"hamiltonian":"4c Dirac-Coulomb/Gaunt/Breit DHF -> optional X2C-GHF audit",
                  "dhf_interaction":args.dhf_interaction,
                  "dhf_solver_requested":args.dhf_solver,
                  "dhf_solver_selected":type(dhf).__name__,
                  "qtaim_authoritative_state":str(args.qtaim_authoritative_state),
                  "x2c_soc":"1e-SOC via PySCF SpinOrbitalX2C; no 2e-SOC claimed",
                  "x2c_basis_representation":("expanded/uncontracted SOC-promoted X2C AO representation" if bool((x2c_resolution or {}).get("production_uncontracted",False)) else "original contracted AO basis"),
                  "two_e_soc_provider":args.two_electron_soc,
                  "two_e_soc_roadmap":TWO_ELECTRON_SOC_ROADMAP,
                  "integral_source":str(getattr(args,"integral_source","auto")),
                  "orca_integral_store":orca_integral_store_summary(getattr(args,"_orca_integral_store",None)),
                  "orca_hcore_reuse":getattr(args,"_orca_hcore_reuse",None),
                  "orca_eri_reuse":getattr(args,"_orca_eri_reuse",None),
                  "post_hf":str(getattr(args,"post_hf","none")),
                  "relativistic_backend_preflight":locals().get("backend_preflight",None),
                  "nuclear_model":args.target_nuclear_model,"speed_of_light_au":args.speed_of_light,"charge":charge,"spin":spin},
        "scf":{"dhf_converged":bool(dhf.converged),"dhf_energy_ha":float(dhf.e_tot),
               "x2c_converged":None if x2c is None else bool(x2c.converged),"x2c_energy_ha":None if x2c is None else float(x2c.e_tot),
               "x2c_minus_dhf_ha":None if x2c is None else float(x2c.e_tot-dhf.e_tot)},
        "qtaim":{"primary_state":str(args.qtaim_authoritative_state),
                 "dhf":None if dhf_qtaim is None else {"critical_points":dhf_qtaim["counts"],"poincare_hopf":dhf_qtaim["poincare_hopf"],"qc":dhf_qtaim["qc"],"flux":dhf_qtaim["flux"],"convergence":dhf_qtaim["convergence"]},
                 "x2c":None if x2c_qtaim is None else {"critical_points":x2c_qtaim["counts"],"poincare_hopf":x2c_qtaim["poincare_hopf"],"qc":x2c_qtaim["qc"],"flux":x2c_qtaim["flux"],"convergence":x2c_qtaim["convergence"]},
                 "integrator":(
                     "IAS-first Proaim-like ray/IAS intersection + Promega-like local escalation + Beta-sphere quadrature"
                     if str(getattr(args,"qtaim_primary_basin_backend","ias_auto"))=="ias_auto"
                     else (
                         "Rodriguez-Ayers steepest-ascent + cellular grid partition + point-subset volume quadrature + independent post-grid IAS certificate"
                         if args.basin_integration_method=="grid"
                         else "adaptive Cartesian cubature, embedded GL2/GL3"
                     )
                 ),
                 "trajectory":f"{getattr(args,'qtaim_trace_integrator','adaptive_heun')} normalized density-gradient flow with independent RK45 reference probe",
                 "no_proximity_fallback":True,
                 "primary_basin_backend":str(getattr(args,"qtaim_primary_basin_backend","ias_auto")),
                  "effective_primary_basin_backend":str(getattr(args,"_qtaim_effective_primary_backend",getattr(args,"qtaim_primary_basin_backend","ias_auto"))),
                 "ias_first":bool(str(getattr(args,"qtaim_primary_basin_backend","ias_auto"))=="ias_auto"),
                 "grid_first_rodriguez_ayers":bool(
                     str(getattr(args,"qtaim_primary_basin_backend","ias_auto"))=="grid"
                     and args.basin_integration_method=="grid"
                 ),
                 "ias_integration_policy":"Auto -> Proaim-like single-intersection -> Promega-like multi-intersection/capture -> strict failure/fallback audit",
                 "density_basis":"direct PySCF 4c spinor basis for both DHF and reconstructed X2C",
                 "li_di_formula":"4c AO-domain overlap trace using the actual 4c spinor basis",
                 "kinetic_quantity":"K_Dirac_operator(A) diagnostic; not asserted as final relativistic QTAIM kinetic energy",
                 "post_hf_correlation":str(getattr(args,"post_hf","none")) != "none",
                 "post_hf_reference":str(getattr(args,"post_hf_reference","nopair4c")),
                 "correlated_states":[{k:v for k,v in d.items() if k in {"state","method","route","e_dhf","e_corr","e_total",
                                       "density_kind","sharing_index_mode","density_contract_status","failed","density_analysis"}}
                                      for d in (getattr(args,"_correlated_state_summaries",None) or [])],
                 "qtaim_cp_first":True,
                 "qtaim_problem_atom_refinement":bool(getattr(args,"qtaim_problem_atom_refinement",True)),
                 "density_picture_change_mode":str(getattr(args,"qtaim_density_picture_change_mode","reconstructed_4c_physical_density"))},
                "aimall_reference_audit":_aimall_ref,
        "aimall_behavioral_alignment":{
                    "schema":AIMALL_BEHAVIORAL_CONTRACT_SCHEMA,
                    "status":str((_aimall_ref or {}).get("status","DISABLED")),
                    "external_reference_required":bool(getattr(args,"aimall_reference_required",False)),
                    "iasviz_files":len((_aimall_ref or {}).get("iasviz_files",[]) or []),
                    "ab_resolution":(_aimall_ref or {}).get("ab_resolution"),
                    "proprietary_implementation_claim":False,
                    "scientific_state_mutated":False,
                },
                "validation":{"dhf_x2c_density_difference":density_diff,"x2c_density_spatial_audit":x2c_density_audit_meta,
                      "mandatory_gates":mandatory_gates,
                      "topology_incomplete":getattr(args,"_qtaim_topology_incomplete",None),
                      "basin_backend_effective":str(getattr(args,"_qtaim_effective_primary_backend","")),
                      "basin_backend_fallback_reason":(dict(getattr(args,"_qtaim_primary_basin_backend_meta",{}) or {}).get("primary_fallback_reason")),
                      "production_contract_context":canonical_production_context,
                      "production_acceptance":primary_production_acceptance,
                      "strict_property_qc_pass":primary_qc_strict_pass,
                      "strict_li_di_pass":primary_strict_li_di_pass,
                      "strict_laplacian_pass":bool(_qc.get("PASS_laplacian",False)),
                      "strict_electron_number_pass":bool(_qc.get("PASS_electron_number",False)),
                      "strict_charge_pass":bool(_qc.get("PASS_charge",False)),
                      "qtaim_primary_passed":primary_scientific_pass,
                      "qtaim_primary_convergence_pass":primary_convergence_pass,
                      "qtaim_primary_flux_pass":primary_flux_pass,
                      "qtaim_primary_integral_qc_pass":primary_qc_strict_pass,
                      "x2c_representation_audit":x2c_repr_audit,
                      "x2c_soc_production_resolution":x2c_resolution,
                      "x2c_property_representation_audit":x2c_prop_audit,
                      "x2c_representation_pass":not repr_fail,
                      "x2c_representation_warning":repr_warn,
                      "x2c_density_preflight":locals().get("x2c_preflight",None),"x2c_stability_candidate_audit":getattr(args,"_qtaim_x2c_stability_audit",None)},
        "wfx":locals().get("args",args)._wfx_export_meta if hasattr(locals().get("args",args),"_wfx_export_meta") else None,
        "x2c_projection_diagnostics": getattr(rep, "projection_diagnostics", None) if "rep" in locals() else None,
        "checkpointing":{
            "schema":CHECKPOINT_SCHEMA,
            "artifact_layout":ARTIFACT_LAYOUT_SCHEMA,
            "restart_default":bool(args.restart),
            "ias_mesh_enabled":bool(args.qtaim_ias_mesh_reuse),
            "ias_mesh_required_persistent":bool(args.qtaim_ias_mesh_require_persistent),
            "ias_mesh_schema": IAS_MESH_SCHEMA,
        "ias_adaptive": bool(args.ias_adaptive),
        "ias_target_spacing": float(args.ias_target_spacing),
        "ias_surface_convergence_required": bool(args.ias_adaptive and args.strict),
            "root_manifest":str(Path(artifacts)/"qtaim_checkpoint_manifest.json"),
        },
        "environment":env_manifest(),
        "scientific_basis":{
            "schema":SCIENTIFIC_CITATIONS_VERSION,
            "registry":SCIENTIFIC_CITATIONS,
            "artifact":"scientific_basis.json",
            "method_scope":[
                "ORCA 6.0 integral export/cache",
                "4c RDHF/Kramers reference",
                "X2C 1e spin-free/spin-dependent audit",
                "QTAIM grid/basin assignment",
                "future GMP2/GCCSD foundation",
                "future SOX2CAMF/MMF/amfX2C/X2Ccorr roadmap"
            ]
        },
    }
    if rep is not None:
        # The DHF-derived X2C representation is built from x2c_project_meta.
        # x2c_transfer exists only when an optional independent X2C-GHF
        # reoptimization was requested. The projected-DHF branch must therefore
        # never dereference x2c_transfer unconditionally.
        _proj_diag = dict(x2c_project_meta or {})
        _proj_residual_raw = _proj_diag.get("projection_residual_4c", None)
        if _proj_residual_raw is None:
            projected_residual = None
            projected_residual_status = "NOT_COMPUTED_BY_THIS_CONTRACT_PATH"
        else:
            projected_residual = float(_proj_residual_raw)
            projected_residual_status = "COMPUTED"
        manifest["x2c"]={
            "metric_error":rep.metric_error,
            "idempotency_error_4c":rep.idempotency_error_4c,
            "electron_error_2c":rep.electron_error_2c,
            "electron_error_4c":rep.electron_error_4c,
            "hermiticity_error_2c":rep.hermiticity_error_2c,
            "hermiticity_error_4c":rep.hermiticity_error_4c,
            "dhf_to_x2c_projection_residual":projected_residual,
            "dhf_to_x2c_projection_residual_status":projected_residual_status,
            "x2c_ghf_reoptimized":bool(x2c is not None),
            "x2c_ghf_reoptimized_projection_residual":None if x2c_transfer is None else float(x2c_transfer.projection_residual_4c),
        }
    root_cp_manifest = Path(artifacts)/"qtaim_checkpoint_manifest.json"
    manifest["checkpointing"]["root_manifest_verified"] = bool(root_cp_manifest.exists())
    if root_cp_manifest.exists():
        manifest["checkpointing"]["root_manifest_sha256"] = sha256_file(root_cp_manifest)
    # Record per-state IAS checkpoint provenance explicitly in the final manifest.
    manifest["checkpointing"]["states"] = {}
    for sd in sorted(Path(artifacts).glob("qtaim_*")):
        if not sd.is_dir(): continue
        mpth=sd/"checkpoint_manifest.json"
        if mpth.exists():
            try:
                md=json.loads(mpth.read_text(encoding="utf-8"))
                manifest["checkpointing"]["states"][sd.name] = {
                    "state":md.get("state"),
                    "complete":bool(md.get("stages",{}).get("complete",False)),
                    "ias_mesh":md.get("artifacts",{}).get("ias_mesh.npz"),
                    "ias_mesh_meta":md.get("artifacts",{}).get("ias_mesh_meta.json"),
                    "ias_manifest":md.get("artifacts",{}).get("ias_manifest.json"),
                    "atomic_properties":md.get("artifacts",{}).get("atomic_properties.json"),
                    "atomic_properties_manifest":md.get("artifacts",{}).get("atomic_properties_manifest.json"),
                    "properties_manifest":md.get("artifacts",{}).get("properties_manifest.json"),
                    "atomic_table":md.get("artifacts",{}).get("atomic_properties.csv"),
                    "pair_table":md.get("artifacts",{}).get("delocalization_pairs.csv"),
                    "results_manifest":md.get("artifacts",{}).get("results_manifest.json"),
                    "molecular_graph":md.get("artifacts",{}).get("molecular_graph.json"),
                }
            except Exception as exc:
                manifest["checkpointing"]["states"][sd.name] = {"manifest_read_error":f"{type(exc).__name__}: {exc}"}
    manifest["qtaim_profile"]=getattr(args,"_qtaim_profile",{}).copy()
    manifest["performance_provenance"]={
        "release":SCRIPT_VERSION,
        "revision":RELEASE_REVISION,
        "property_suite":str(getattr(args,"qtaim_property_suite","core")),
        "property_field_fused":True,
        "property_field_worker_mb":int(getattr(args,"qtaim_property_worker_mb",256)),
        "property_pool_reuse":bool(getattr(args,"qtaim_property_pool_reuse",True)),
        "property_adaptive_block":bool(getattr(args,"qtaim_property_adaptive_block",True)),
        "property_runtime":dict(getattr(args,"_qtaim_property_runtime",{}) or {}),
        "property_equivalence_probe":dict(getattr(args,"_qtaim_property_equivalence",{}) or {}),
        "grid_gradient_runtime":dict(getattr(args,"_qtaim_grid_gradient_runtime",{}) or {}),
        "grid_level_cache":dict(getattr(args,"_qtaim_grid_cache_runtime",{}) or {}),
        "grid_gradient_equivalence_probe":dict(getattr(args,"_qtaim_grid_gradient_equivalence",{}) or {}),
        "grid_gradient_screening_runtime":dict(getattr(args,"_qtaim_grid_gradient_screening_runtime",{}) or {}),
        "grid_ao_screening_equivalence":dict(getattr(args,"_qtaim_grid_ao_screening_equivalence",{}) or {}),
        "grid_gradient_worker_mb":int(getattr(args,"qtaim_grid_gradient_worker_mb",192)),
        "convergence_predictor":dict(getattr(args,"_qtaim_convergence_predictor",{}) or {}),
        "observed_worker_rss_by_stage":dict(getattr(args,"_qtaim_observed_worker_rss_by_stage",{}) or {}),
        "memory_residency_by_stage":dict(getattr(args,"_qtaim_memory_residency_by_stage",{}) or {}),
        "grid_execution_contexts":list((getattr(args,"_qtaim_grid_execution_contexts",{}) or {}).values()),
        "ias_final_certificate":getattr(args,"_qtaim_ias_final_certificate_report",None),
        "convergence_basis":str(getattr(args,"_qtaim_convergence_mode","unknown")),
    }
    manifest["parallelism"]={
        "reports":getattr(args,"_qtaim_parallel_reports",{}),
        "concurrency_audit":getattr(args,"_qtaim_parallel_concurrency_report",None),
        "observed_worker_rss_p90_mb":float(getattr(args,"_qtaim_observed_worker_rss_mb",float("nan"))),
        "nested_parallelism_policy":{
            "qtaim_process_workers":"parallel",
            "cKDTree_workers":int(getattr(args,"qtaim_kdtree_workers",1)),
            "blas_threads":1,"omp_threads":1,"mkl_threads":1,
            "fork_geometry_parent_guard":"single_python_thread",
            "concurrency_policy_revision":QTAIM_QTAIM_CONCURRENCY_POLICY_REVISION,
        },
    }
    manifest["qtaim_property_suite"]={
        "suite":str(getattr(args,"qtaim_property_suite","core")),
        "atomic_multipoles":bool(getattr(args,"qtaim_atomic_multipoles",False) or getattr(args,"qtaim_property_suite","core") in {"extended","all"}),
        "atomic_kinetic_diagnostic":bool(getattr(args,"qtaim_atomic_kinetic_diagnostic",False) or getattr(args,"qtaim_property_suite","core") in {"extended","all"}),
        "cp_energy_diagnostic":bool(getattr(args,"qtaim_cp_energy_diagnostic",False) or getattr(args,"qtaim_property_suite","core") in {"extended","all"}),
        "energy_partition":str(getattr(args,"qtaim_energy_partition","none")),
        "surface_energy_flux_requested":bool(getattr(args,"qtaim_surface_energy_flux",False)),
        "capabilities_artifact":"qtaim_property_capabilities.json",
        "exact_iqa_status":"NOT_VALIDATED",
        "ias_energy_flux_status":"NOT_VALIDATED",
        "ias_ehrenfest_force_status":"NOT_VALIDATED",
    }
    # Finalize state-level ledgers only after the primary scientific aggregation
    # is known. Numerical data files are not rewritten; only provenance/status is.
    _primary_status = "PASS_INTERNAL_QC" if primary_scientific_pass else "INCOMPLETE_QC"
    if dhf_qtaim is not None:
        _dhf_status = "REFERENCE_QTAIM_PASS" if (
            isinstance(dhf_qtaim.get("convergence"), list)
            and dhf_qtaim["convergence"]
            and dhf_qtaim["convergence"][-1].get("PASS", False)
            and bool(dhf_qtaim.get("qc",{}).get("PASS_electron_number",False))
            and bool(dhf_qtaim.get("flux",{}).get("PASS",False))
        ) else "REFERENCE_QTAIM_INCOMPLETE"
        _qtaim_finalize_state_results(
            Path(artifacts)/"qtaim_dhf", dhf_qtaim, _dhf_status,
            role="relativistic_dhf_reference", global_energy=float(dhf.e_tot)
        )
    if x2c_qtaim is not None:
        _qtaim_finalize_state_results(
            Path(artifacts)/"qtaim_x2c_projected_dhf", x2c_qtaim, _primary_status,
            role="primary_authoritative_qtaim", global_energy=float(dhf.e_tot)
        )

    # Canonical final scientific outputs: downstream analysis should consume
    # these state-level manifests rather than transient convergence snapshots.
    results_states={}
    for sd in sorted(Path(artifacts).glob("qtaim_*")):
        if not sd.is_dir(): 
            continue
        rm=sd/"results_manifest.json"
        if rm.exists():
            try:
                rd=json.loads(rm.read_text(encoding="utf-8"))
                results_states[sd.name]={
                    "state":rd.get("state"),
                    "state_fingerprint":rd.get("state_fingerprint"),
                    "scientific_status":rd.get("scientific_status"),
                    "results_manifest":_artifact_record(rm),
                    "atomic_properties":rd.get("artifacts",{}).get("atomic_properties.json"),
                    "atomic_table":rd.get("artifacts",{}).get("atomic_properties.csv"),
                    "pair_table":rd.get("artifacts",{}).get("delocalization_pairs.csv"),
                    "occupied_spinor_crosscheck":rd.get("occupied_spinor_crosscheck",{}),
                }
            except Exception as exc:
                results_states[sd.name]={"manifest_read_error":f"{type(exc).__name__}: {exc}"}
    root_results_index={
        "schema":"qtaim-results-index-v1",
        "script_version":SCRIPT_VERSION,
        "release_revision":RELEASE_REVISION,
        "artifact_root":str(Path(artifacts).resolve()),
        "input":str(inp),
        "input_sha256":sha256_file(inp),
        "states":results_states,
        "analysis_entry_point":"qtaim_<state>/atomic_properties.json",
        "tabular_entry_points":["qtaim_<state>/atomic_properties.csv","qtaim_<state>/delocalization_pairs.csv"],
    }
    _canonical_json_write(Path(artifacts)/"results_index.json",root_results_index)
    manifest["results"]={
        "index":_artifact_record(Path(artifacts)/"results_index.json"),
        "states":results_states,
        "analysis_entry_point":"results_index.json -> qtaim_<state>/atomic_properties.json",
        "tabular_entry_points":["qtaim_<state>/atomic_properties.csv","qtaim_<state>/delocalization_pairs.csv"],
    }
    manifest["performance_benchmark"]={
        "schema":"qtaim-performance-benchmark-v2",
        "script_version":SCRIPT_VERSION,
        "release_revision":RELEASE_REVISION,
        "qtaim_profile":dict(getattr(args,"_qtaim_profile",{}) or {}),
        "stage_rss_p90_mb":dict(getattr(args,"_qtaim_observed_worker_rss_by_stage",{}) or {}),
        "stage_pss_p90_mb":dict(getattr(args,"_qtaim_observed_worker_pss_by_stage",{}) or {}),
        "memory_residency_metric":str(getattr(args,"qtaim_memory_residency_metric","pss")),
        "ias_final_certificate":getattr(args,"_qtaim_ias_final_certificate_report",None),
        "convergence_history":list(getattr(args,"_qtaim_convergence_history",[]) or [])[-8:],
        "scientific_status":scientific_status,
        "aimall_behavioral_reference_status":str(_aimall_ref.get("status","DISABLED")),
        "aimall_behavioral_reference_required":bool(getattr(args,"aimall_reference_required",False)),
        "aimall_iasviz_count":int(len(_aimall_ref.get("iasviz_files",[]) or [])),
    }
    _canonical_json_write(artifacts/"performance_benchmark.json",manifest["performance_benchmark"])
    _canonical_json_write(artifacts/"manifest.json",manifest)
    log(
        "QTAIM FINAL SCIENTIFIC QC LEDGER: "
        + str({
            "mandatory_gates":dict(mandatory_gates),
            "primary_flux_status":_pf.get("status"),
            "primary_flux_status_source":_pf.get("status_source"),
            "primary_flux_PASS":bool(_pf.get("PASS",False)),
            "primary_flux_surface_source":_pf.get("surface_source"),
            "primary_convergence_last":(
                primary.get("convergence",[])[-1]
                if isinstance(primary.get("convergence"),list) and primary.get("convergence") else None
            ),
        }),
        "QTAIM" if all_mandatory else "ERROR"
    )
    try:
        _qtaim_requested_property_summary(artifacts,inp,args)
    except Exception as exc:
        log(f"QTAIM requested-property summary unavailable: {type(exc).__name__}: {exc}","WARN")
    try:
        from catrina import citation as _cit
        Path(artifacts).joinpath("HOW_TO_CITE.txt").write_text(_cit.text_file(), encoding="utf-8")
        log("Please cite: " + _cit.apa() + "  (BibTeX and the programs CATRINA is built on: HOW_TO_CITE.txt)", "INFO")
    except Exception:
        pass
    try:
        from catrina import accel as _accel
        log("Density products computed on: " + _accel.status(), "SYSTEM")
    except Exception:
        pass
    if (scientific_status not in ("PASS_INTERNAL_QC","PASS_WITH_WARNINGS")
            and getattr(args,"_qtaim_grid_convergence_status",None)=="NOT_CONVERGED"
            and all(bool(v) for k,v in dict(mandatory_gates).items() if k not in ("quadrature","integral_qc"))):
        scientific_status="PASS_WITH_WARNINGS"
        log("PASS_WITH_WARNINGS reason: the legacy grid backend was requested explicitly and its quadrature "
            "convergence ladder did not reach the strict property tolerances; the atomic properties are kept and "
            "labelled NOT_CONVERGED","WARN")
    if scientific_status=="PASS_INTERNAL_QC":
        log("FINAL SCIENTIFIC STATUS: PASS_INTERNAL_QC", "SUCCESS")
        print("PASS_INTERNAL_QC:",artifacts)
    elif scientific_status=="PASS_WITH_WARNINGS":
        log("FINAL SCIENTIFIC STATUS: PASS_WITH_WARNINGS", "WARN")
        _ti=getattr(args,"_qtaim_topology_incomplete",None)
        if _ti:
            log(f"PASS_WITH_WARNINGS reason: the CP inventory does not close (Poincare-Hopf={_ti.get('poincare_hopf')}, "
                f"counts={_ti.get('counts')}); atomic properties come from the label-PROAIM basins, the molecular "
                "graph may lack CPs","WARN")
        print("PASS_WITH_WARNINGS:",artifacts)
    else:
        if args.strict:
            fail(f"Final scientific QC aggregation failed: status={scientific_status} mandatory_gates={mandatory_gates}")
        log(f"FINAL SCIENTIFIC STATUS: {scientific_status} mandatory_gates={mandatory_gates}", "WARN")
        print(scientific_status+":",artifacts)


# final, ordered summary of the requested atomic properties (screen + CSV).
# Edit this list to change the reported columns; each entry maps the AIMAll-style
# column name to the key stored in atomic_properties.json -> atoms[*].all_properties.
