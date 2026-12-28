# CATRINA engine, part p49_aimall_behavioral_reference_iasviz_audit: AIMALL BEHAVIORAL REFERENCE / IASVIZ AUDIT LAYER
# Executed by catrina/engine/core.py into the namespace of catrina.engine.core (original lines 76462-76887 of the single-file engine); not a module of its own. Edit it as part of core.
from __future__ import annotations

# =============================================================================
# AIMALL BEHAVIORAL REFERENCE / IASVIZ AUDIT LAYER
# =============================================================================
AIMALL_BEHAVIORAL_CONTRACT_SCHEMA = "qtaim-aimall-behavioral-contract-v1"


_CATRINA_RUN = {"args": None, "input": None, "reported": False}


def _catrina_write_output_files(exc=None):
    """ORCA-style <stem>_electronic.log, <stem>_qtaim.log and (on failure) <stem>.err next to the input."""
    if _CATRINA_RUN.get("reported"):
        return
    _CATRINA_RUN["reported"] = True
    args = _CATRINA_RUN.get("args")
    inp = _CATRINA_RUN.get("input")
    if args is None or not inp or bool(getattr(args, "self_test", False)):
        return
    try:
        from catrina.engine_report import write_engine_logs
        art = LOG_FILE.parent if LOG_FILE is not None else None
        base = LOG_FILE.name[:-len("_execution.log")] if LOG_FILE is not None else None
        src = Path(inp) if not str(inp).startswith("smiles:") else None
        files = write_engine_logs(src, args, artifacts=art, base=base, exc=exc,
                                  argv=["catrina-engine"] + list(sys.argv[1:]), mol=_CATRINA_RUN.get("mol"))
        for f in files:
            print(f"CATRINA output: {f}")
    except Exception as _rexc:
        print(f"WARNING: CATRINA output files not written: {type(_rexc).__name__}: {_rexc}", file=sys.stderr)


def main():
    """Entry point: run the engine and, whatever happens, write the ORCA-style output files."""
    if len(sys.argv) == 1:
        # started without arguments (double click, or from a remote window with a display): open the interface
        try:
            from catrina import launchers
            if launchers.has_display():
                raise SystemExit(launchers.open_gui([]))
        except ImportError:
            pass
    try:
        rc = _catrina_main_impl()
    except SystemExit as exc:
        if exc.code not in (0, None):
            _catrina_write_output_files(RuntimeError(f"stopped with exit code {exc.code}"))
        raise
    except BaseException as exc:
        _catrina_write_output_files(exc)
        raise
    if rc not in (0, None) and _CATRINA_RUN.get("exc") is not None:
        _catrina_write_output_files(_CATRINA_RUN["exc"])
    else:
        _catrina_write_output_files(None if rc in (0, None) else RuntimeError(f"the engine returned {rc}"))
    return rc


def _catrina_apply_resources(args):
    """--nprocs / --memory (or CATRINA_NPROCS / CATRINA_MEMORY, or the batch scheduler allocation): the
    thread count of PySCF and BLAS, the QTAIM worker pool and the RAM budget of the whole run."""
    try:
        from catrina import resources as _res
        explicit=getattr(args,"nprocs",None) not in (None,0) or bool(os.environ.get("CATRINA_NPROCS"))
        r=_res.apply(getattr(args,"nprocs",None),getattr(args,"memory",None),pyscf=False)
        args._catrina_resources=r
        if explicit or r.get("scheduler"):
            args.pyscf_threads=int(r["cores"])
            if int(getattr(args,"qtaim_max_workers",0) or 0)<=0 or int(args.qtaim_max_workers)>int(r["cores"]):
                args.qtaim_max_workers=int(r["cores"])
            # inside an allocation the cores are ours: the load of other users' jobs does not reduce them
            args.qtaim_load_aware_threads=False
        if r.get("memory_mb") and (getattr(args,"memory",None) or os.environ.get("CATRINA_MEMORY") or r.get("scheduler")):
            os.environ["CATRINA_MEMORY_MB"]=f"{r['memory_mb']:.0f}"
        log(f"Resources: {r['cores']} cores, "
            +(_res.format_memory(r['memory_mb']) if r.get('memory_mb') else "machine memory")
            +f" ({r['source']})","SYSTEM")
    except Exception as exc:
        fail(f"--nprocs/--memory: {exc}")


def _catrina_main_impl():
    """Command-line entry point: run the start-up contracts, parse the options, apply the
    execution profile and thread limits, then dispatch to --self-test,
    --compare-molecular-graphs, the SOC benchmark or main_workflow.
    """
    _qtaim_ray_partition_engine_selftest(strict=True)
    _qtaim_parser_duplicate_option_preflight(strict=True)
    _qtaim_parser_defaults_source_contract(strict=True)
    args=QTAIMRuntimeNamespace.from_namespace(parser().parse_args())
    _CATRINA_RUN.update(args=args, input=getattr(args, "input", None), reported=False, exc=None)
    _catrina_apply_resources(args)
    execution_policy=_qtaim_apply_execution_profile(args)
    _qtaim_validate_ray_contract(args)
    _qtaim_occupied_mo_representation_contract_selftest(strict=True)
    _qtaim_occupied_block_algebra_selftest(strict=True)
    _qtaim_occupied_aom_reduction_selftest(strict=True)
    _qtaim_ao_transfer_gates_selftest(strict=True)
    _qtaim_source_mo_metric_policy_selftest(strict=True)
    _qtaim_gateD_nuclear_model_selection_selftest(strict=True)
    globals()["_QTAIM_RUNTIME_INTERNAL_DEBUG"] = bool(getattr(args, "ias_debug", DEFAULTS["ias_debug"]))
    # --ias-debug controls persistent forensic telemetry. It must NOT turn the terminal
    # into a line-by-line trace. Verbose terminal telemetry is an explicit opt-in.
    globals()["_QTAIM_TERMINAL_DEBUG"] = bool(getattr(args, "ias_debug_terminal", False))
    if args.self_test:
        _qtaim_run_startup_contract_suite(report_path=None, args=args)
        print("PASS_SELF_TEST")
        return 0
    if getattr(args, "compare_molecular_graphs", None):
        ref_json, tgt_json = args.compare_molecular_graphs
        out_json = Path(tgt_json).with_name(Path(tgt_json).stem + "_vs_reference.json")
        _report, _lines = _qtaim_compare_molecular_graphs(ref_json, tgt_json, tol=float(args.molgraph_match_tol), out_path=out_json)
        print("\n".join(_lines))
        print(f"Report written to {out_json}")
        return 0
    if getattr(args, "replot_laplacian_map", None):
        _qtaim_replot_laplacian_map(args.replot_laplacian_map, args)
        return 0
    if args.soc_benchmark_files:
        return _run_soc_benchmark_driver(args)
    if bool(getattr(args, "analysis_server", False)):
        args.viewer_server = True
    if not args.input:
        fail("An input is required (structure file, 'smiles:...', native source .json or ORCA .gbw) unless --self-test or --soc-benchmark-files is used")
    _mass_ov={}
    for _tok in str(getattr(args,"nuclear_mass_numbers","") or "").replace(";",",").split(","):
        if "=" in _tok:
            _k,_v=_tok.split("=",1); _mass_ov[_k.strip()]=int(_v)
    build_molecule.mass_number_overrides=_mass_ov or None
    from catrina.engine import correlated as _corr_mod
    _corr_mod.CC_ENGINE=str(getattr(args,"cc_engine","catrina"))
    _corr_mod.ERI_MODE=str(getattr(args,"post_hf_eri","exact"))
    _corr_mod.CD_TAU=float(getattr(args,"post_hf_cd_tau",1e-9))
    _corr_mod.EOM_ROOTS=int(getattr(args,"eom_ccsd_roots",0) or 0)
    _inp_s=str(args.input)
    from catrina import wavefunction_io as _wio
    _imode=str(getattr(args,"import_mode","auto") or "auto")
    _is_gbw=Path(_inp_s).suffix.lower()==".gbw"
    _foreign=(not _inp_s.lower().startswith("smiles:")) and _wio.is_readable(_inp_s) and \
        Path(_inp_s).suffix.lower() not in {".xyz",".mol",".sdf",".sd",".pdb",".json"} and not (_is_gbw and _imode!="geometry")
    if _foreign and _imode!="geometry":
        # a calculation of another program: geometry + orbitals -> CATRINA source container (checked)
        try:
            _wf=_wio.wavefunction(_inp_s)
            if _wf.raw.ecp:
                raise _wio.ReadError("the calculation uses effective core potentials; CATRINA needs all-electron "
                                     "orbitals (use --import-mode geometry with an all-electron --basis)")
            _dst=Path(_inp_s).with_name(Path(_inp_s).name.replace(".","_")+"_imported.json")
            _blk=_wio.container(_wf,_dst)
            _pr=_blk["imported"]["spherical_projection"]
            log(f"Imported {_wf.raw.program} {_wf.raw.fmt} file {Path(_inp_s).name}: {len(_wf.raw.Z)} atoms, "
                f"{_wf.mol.nao_nr()} basis functions, {_wf.raw.kind}; orbitals orthonormal to {_wf.check['worst']:.1e}"
                + (f"; Cartesian functions projected onto spherical ones (density kept {_pr['kept_fraction']:.6f})"
                   if _pr.get("projected") else "") + "".join("; "+n for n in _wf.raw.notes),"IMPORT")
            args.input=str(_dst); _inp_s=args.input
        except Exception as exc:
            if _imode=="orbitals":
                fail(f"Import of {Path(_inp_s).name} failed: {exc}")
            if not str(getattr(args,"basis","") or "").strip():
                fail(f"{Path(_inp_s).name}: its orbitals cannot be used ({exc}). Start from its geometry instead "
                     "with --import-mode geometry --basis <basis> (e.g. dyall-v2z, cc-pVTZ)")
            log(f"{Path(_inp_s).name}: orbitals not usable ({exc}); starting from its geometry with --basis","IMPORT")
            _foreign=True
        else:
            _foreign=False
    if _inp_s.lower().startswith("smiles:") or Path(_inp_s).suffix.lower() in {".xyz",".mol",".sdf",".sd",".pdb"} or _foreign:
        # native calculation: structure -> BSE basis -> in-process reference SCF -> 4c DHF (no ORCA)
        if not str(getattr(args,"basis","") or "").strip():
            fail("A native calculation from a structure needs --basis (Basis Set Exchange name, e.g. dyall-v2z)")
        from catrina import native as _native
        _ch=str(getattr(args,"charge","") or "").strip(); _mu=str(getattr(args,"multiplicity","") or "").strip()
        try:
            _src=_native.prepare(_inp_s, args.basis, charge=int(_ch) if _ch else None,
                                 multiplicity=int(_mu) if _mu else None, reference=args.reference_scf,
                                 mass_numbers=_mass_ov or None, log=lambda m: log(m, "NATIVE"))
        except Exception as exc:
            fail(f"Native set-up failed: {type(exc).__name__}: {exc}")
        args.input=str(_src)
    _required_cli=("x2c_dhf_projection_tol","qtaim_cpu_fraction","qtaim_block_size","qtaim_mesh_zero_area_tol")
    _missing_cli=[name for name in _required_cli if not hasattr(args,name)]
    if _missing_cli:
        fail("CLI namespace missing required attributes: "+", ".join(_missing_cli))
    # Resolve and create a single output directory before any workflow/QTAIM function runs.
    # This prevents optional diagnostics (e.g. BCP connectivity failures) from depending
    # on an attribute that argparse never created.
    input_path = Path(args.input).resolve()
    if args.outdir is None:
        tag = re.sub(r"[^A-Za-z0-9_.-]+", "_", PROGRAM_VERSION)
        args.outdir = str(input_path.parent / f"{input_path.stem}_catrina_v{tag}_artifacts")
    else:
        args.outdir = str(Path(args.outdir).expanduser().resolve())
    Path(args.outdir).mkdir(parents=True, exist_ok=True)
    write_json(Path(args.outdir)/"qtaim_execution_policy.json", execution_policy)
    log("QTAIM execution profile: " + str(execution_policy), "QTAIM")
    # Resolve the scientific basin backend exactly once.  IAS-first is authoritative;
    # legacy GRID cannot become strict production accidentally through a stale default
    # or checkpoint.  GRID remains available only when the user explicitly opts in.
    requested_backend=str(getattr(args, "qtaim_primary_basin_backend", "ias_auto"))
    if (bool(getattr(args, "strict", False)) and requested_backend == "grid"
            and not bool(getattr(args, "qtaim_allow_legacy_grid_production", False))):
        fail("Strict scientific production is IAS-first. Legacy GRID production requires explicit --qtaim-allow-legacy-grid-production.")
    args._qtaim_effective_primary_backend=requested_backend
    backend_contract={
        "schema":"qtaim-backend-contract-v1",
        "script_version":SCRIPT_VERSION,
        "release_revision":RELEASE_REVISION,
        "requested_backend":requested_backend,
        "effective_backend":requested_backend,
        "authoritative_backend":"ias_first_ray_quadrature",
        "grid_role":"AUDIT_ONLY" if requested_backend=="ias_auto" else "EXPLICIT_PRODUCTION",
        "strict":bool(getattr(args,"strict",False)),
        "density_injection":"PhysicalDensity4C(reconstructed_positive_energy_state)",
        "density_definition":"Re(Psi^dagger D4 Psi)",
        "legacy_grid_production_allowed":bool(getattr(args,"qtaim_allow_legacy_grid_production",False)),
    }
    write_json(Path(args.outdir)/"qtaim_backend_contract.json", backend_contract)
    log("QTAIM PRODUCTION CONTRACT: " + str(backend_contract), "QTAIM")
    # Canonical artifact layout: one root for this script version, with per-state
    # subdirectories qtaim_<state>. Previous version directories remain historical
    # and are never silently merged into the new checkpoint namespace.
    _artifact_layout = {
        "schema": ARTIFACT_LAYOUT_SCHEMA,
        "script_version": SCRIPT_VERSION,
        "artifact_root": str(Path(args.outdir).resolve()),
        "state_directory_pattern": "qtaim_<state>",
        "checkpoint_schema": CHECKPOINT_SCHEMA,
        "ias_mesh_schema": IAS_MESH_SCHEMA,
        "restart_default": bool(args.restart),
    }
    write_json(Path(args.outdir)/"artifact_layout.json", _artifact_layout)
    # The source contract above already audits every direct args.foo and getattr(args,"foo",...)
    # reference against argparse destinations.  Verify the actual parsed namespace once more.
    probe_parser = parser()
    probe_namespace = probe_parser.parse_args(["--self-test"])
    parser_destinations = {a.dest for a in probe_parser._actions if getattr(a, "dest", None)}
    namespace_missing = sorted(d for d in parser_destinations if d not in {"help"} and not hasattr(args, d))
    if namespace_missing:
        raise RuntimeError("CLI Namespace self-test failed; missing parsed destinations: " + ", ".join(namespace_missing))
    log("CLI Namespace self-test: PASS", "OK")
    _startup_report=Path(args.outdir)/"qtaim_startup_contract_report.json"
    _qtaim_run_startup_contract_suite(report_path=_startup_report, args=args)
    # The aggregate suite has already executed the runtime contracts above; keep this
    # small interface-only assertion here because these symbols are referenced later by
    # the adaptive IAS persistence layer.
    for _name in ("_ias_load_mesh_file","_ias_write_mesh_file","_ias_surface_metrics_global","_surface_identity_metrics","_qtaim_production_ias_surface_flux_certificate","zero_flux_validation"):
        if _name not in globals() or not callable(globals()[_name]):
            fail(f"IAS runtime helper contract missing: {_name}")
    log("IAS helper-interface self-test: PASS", "OK")
    try:
        _pyscf_threads = max(1, int(args.pyscf_threads))
        _logical_cpus = _qtaim_available_logical_cpus()
        if _pyscf_threads > _logical_cpus:
            log(
                f"Requested PySCF threads={_pyscf_threads} exceeds available logical CPUs={_logical_cpus}; "
                f"clamping to {_logical_cpus}",
                "WARN",
            )
            _pyscf_threads = _logical_cpus
        # Load-aware budget: on a shared workstation other jobs already occupy cores.
        # Running 30 BLAS/OpenMP threads on top of a load of 43 makes every dense
        # linear-algebra call (SCF Fock builds, the 4c generalized eigenproblem of the
        # X2C decoupling) collapse under spin-wait contention (observed: X2C 468 s
        # instead of 6 s).  The thread budget and the worker cap are therefore limited
        # to the cores that are actually idle at start-up.  An explicit
        # --qtaim-max-workers / --pyscf-threads choice is respected as an upper bound.
        try:
            _load1 = float(os.getloadavg()[0])
        except Exception:
            _load1 = 0.0
        if bool(getattr(args, "qtaim_load_aware_threads", True)) and _load1 > 0.5:
            _idle = max(1, int(math.floor(_logical_cpus - _load1 + 0.5)))
            if _idle < _pyscf_threads:
                log(
                    f"Machine already loaded (1-min load average {_load1:.1f} on {_logical_cpus} logical CPUs): "
                    f"native thread budget reduced {_pyscf_threads} -> {_idle} and QTAIM workers capped at {_idle} "
                    "(disable with --no-qtaim-load-aware-threads)",
                    "WARN",
                )
                _pyscf_threads = _idle
                if int(getattr(args, "qtaim_max_workers", 0) or 0) <= 0 or int(args.qtaim_max_workers) > _idle:
                    args.qtaim_max_workers = int(_idle)
        lib.num_threads(_pyscf_threads)
        try:
            from catrina import hardware as _hw, accel as _accel
            _prio = _hw.lower_priority(str(getattr(args, "process_priority", "low")))
            log(f"Computer: {_hw.describe()}; running at {_prio} so that the desktop stays responsive", "SYSTEM")
            log("Density products: " + _accel.configure(str(getattr(args, "gpu", "auto")), log=log), "SYSTEM")
        except Exception as _hexc:
            log(f"hardware profile not available: {type(_hexc).__name__}: {_hexc}", "WARN")
        # Keep BLAS consistent with the OpenMP budget for the SCF/X2C stages.
        globals()["_QTAIM_STARTUP_BLAS_LIMIT"] = _threadpool_limits(limits=_pyscf_threads)
        log(
            f"PySCF/lib threads configured: {_pyscf_threads} "
            f"(available logical CPUs={_logical_cpus}, reserved={max(0, _logical_cpus-_pyscf_threads)})",
            "SYSTEM",
        )
        (phys,logical,target_workers,configured_cap,effective_workers,
         total_mb,avail_mb,total_mem_cap,avail_mem_cap)=_qtaim_resource_target(args)
        total_ram_gb=total_mb/1024.0
        avail_ram_gb=avail_mb/1024.0
        target_ram_gb=float(args.qtaim_memory_fraction)*total_ram_gb
        avail_budget_gb=float(args.qtaim_memory_fraction)*avail_ram_gb
        planned_worker_ram_gb=float(effective_workers)*float(args.qtaim_memory_per_worker_mb)/1024.0
        total_headroom_gb=max(0.0,target_ram_gb-planned_worker_ram_gb)
        avail_headroom_gb=max(0.0,avail_budget_gb-planned_worker_ram_gb)
        cpu_target_pct=100.0*float(args.qtaim_cpu_fraction)
        ram_target_pct=100.0*float(args.qtaim_memory_fraction)
        cgroup_info=getattr(args,"_qtaim_cgroup_memory_info",{}) or {}
        log(
            f"QTAIM resources: physical_cores={phys} logical_cores={logical} "
            f"total_ram={total_ram_gb:.2f}GB available_ram={avail_ram_gb:.2f}GB "
            f"cgroup={cgroup_info.get('version')} limited={cgroup_info.get('limited')} "
            f"cgroup_limit_mb={cgroup_info.get('limit_mb')} cgroup_available_mb={cgroup_info.get('available_mb')}",
            "SYSTEM"
        )
        log(
            f"QTAIM resource budget: CPU={cpu_target_pct:.0f}% -> target_workers={target_workers} "
            f"(logical={logical}, reserve={min(int(getattr(args,'qtaim_cpu_reserve_logical',2)),max(0,logical-1))}, usable={_qtaim_usable_qtaim_cpu_slots(args)}); "
            f"RAM={ram_target_pct:.0f}% of total={target_ram_gb:.2f}GB; "
            f"RAM safety budget={ram_target_pct:.0f}% of available={avail_budget_gb:.2f}GB; "
            f"worker_ram={args.qtaim_memory_per_worker_mb}MB x {effective_workers}="
            f"{planned_worker_ram_gb:.2f}GB; total_headroom={total_headroom_gb:.2f}GB; "
            f"available_headroom={avail_headroom_gb:.2f}GB; configured_cap={configured_cap}; "
            f"memory_cap_total={total_mem_cap}; memory_cap_available={avail_mem_cap}; "
            f"effective_workers={effective_workers}",
            "SYSTEM"
        )
        log(f"QTAIM CPU policy: target={cpu_target_pct:.0f}% of usable logical slots -> target_workers={target_workers}; reserve={min(int(getattr(args,'qtaim_cpu_reserve_logical',2)),max(0,logical-1))}; startup memory cap is enforced and runtime RAM guard may throttle further", "SYSTEM")
        log(f"QTAIM dynamic memory guard: {bool(args.qtaim_dynamic_memory_guard)}; min_available={args.qtaim_memory_guard_min_available_mb}MB; emergency={args.qtaim_memory_guard_emergency_available_mb}MB; safety_factor={args.qtaim_memory_guard_worker_safety_factor:.2f}", "SYSTEM")
        if effective_workers < target_workers:
            if configured_cap < target_workers:
                log("QTAIM worker count is below the CPU target because qtaim_max_workers explicitly caps the worker count.", "WARN")
            elif avail_mem_cap < target_workers:
                log("QTAIM worker count is below the CPU target because the available-RAM safety budget caps the worker count.", "WARN")
            elif total_mem_cap < target_workers:
                log("QTAIM worker count is below the CPU target because the total-RAM safety budget caps the worker count.", "WARN")
            else:
                log("QTAIM worker count is below the CPU target because of the active startup resource policy.", "WARN")
        if effective_workers < target_workers and args.qtaim_force_cpu_target:
            log("QTAIM forced CPU-target mode is active; runtime elastic guard may still reduce workers under memory pressure.", "WARN")
    except Exception as exc:
        print(f"WARNING: unable to set PySCF thread count: {exc}",file=sys.stderr)
    _ok=False
    try:
        main_workflow(args)
        _ok=True
        return 0
    except Exception as exc:
        _CATRINA_RUN["exc"] = exc
        if LOG_FILE is not None:
            log(traceback.format_exc(),"TRACEBACK")
        print(f"FATAL: {exc}",file=sys.stderr)
        return 2
    finally:
        try:
            _qtaim_cleanup_run_files(args, success=_ok)
        except Exception as _cl_exc:
            log(f"QTAIM cleanup skipped: {type(_cl_exc).__name__}: {_cl_exc}","WARN")


def _qtaim_cleanup_run_files(args, success):
    """Remove the files a run does not need any more (--qtaim-cleanup, default auto).

    Kept: everything that avoids repeating a calculation (the persistent DCB SCF state and
    its certificates, the ORCA export, the decoupled positive-energy density in
    QTAIM/INPUT) and every result (tables, CP files, molecular graph, pictures, log,
    certificates).  Removed always: write-only copies of spinor transformations and density
    matrices (X2C spinor maps, projected dm2/dm4, U, duplicated SCF matrices, MO
    coefficients), source-transfer intermediates and density forensics.  Removed after a
    successful run: the QTAIM stage caches, basin quadrature checkpoint, IAS mesh and path
    families, molecular-grid caches, SCF progress/checkpoint files other than the cached state
    (the lagged transverse potential included), and the same
    caches left in artifact folders of earlier program versions.  After a failed run the
    caches are kept, so that the rerun continues where it stopped.
    """
    mode=str(getattr(args,"qtaim_cleanup","auto") or "auto").lower()
    if mode=="none" or not getattr(args,"_qtaim_calc_root",None):
        return
    calc=Path(args._qtaim_calc_root)
    scf=calc/"SCF"; dcb=scf/"DCB"; x2c=scf/"X2C"
    art=Path(getattr(args,"artifacts_dir","") or getattr(args,"outdir","") or ".")
    full=(bool(success) and not bool(getattr(args,"_qtaim_partial_stop",False))) or mode=="full"
    victims=[]
    for f in ("dhf_spinor_to_spinorbital_T2.npy","dhf_spinor_to_spinorbital_dm4.npy","x2c_projected_dhf_dm2.npy",
              "x2c_projected_dhf_dm4.npy","x2c_mmf_positive_energy_U.npy","x2c_mmf_parent_fock_4c.npy"):
        victims.append(x2c/f)
    for f in ("dhf_dm.npy","dhf_mo_coeff.npy","dcb_converged_fock_4c.npy","dcb_converged_h1e_4c.npy",
              "dcb_converged_vhf_4c.npy"):
        victims.append(dcb/f)
    def _run_intermediates(root, with_caches):
        out=list(root.glob("source_*.npy"))+list(root.glob("source_*.chk"))+[root/"qtaim_density_forensics"]
        if with_caches:
            out+=list(root.glob(".*_qtaim_cache"))+list(root.glob("*/basin_checkpoint.npz"))
            out+=list(root.glob("*/ias_mesh.npz"))+list(root.glob("*/ias_path_families"))
            # label-PROAIM checkpoints: Lebedev rungs (label_proaim_L<n>[_part].npz) and
            # adaptive-rule batches (label_proaim_A<k>_adaptive_<level>.npz)
            out+=list(root.glob("*/label_proaim_*.npz"))
            # molecular-grid cache (closure completion, grid backend): rebuilt in seconds
            out+=list(root.glob("*/grid_cache"))
        return out
    victims+=_run_intermediates(art,full)
    if full:
        victims+=[p for p in dcb.glob("*.chk") if p.name!="rdhf.chk"]
        victims+=list(dcb.glob("dhf_progress_*"))
        # caches and intermediates left in artifact folders of other program versions
        # glob.escape: a molecule name may contain [ ] * ? (e.g. "Fe[CO]5"), which would
        # otherwise match - and clean - the folders of other molecules
        _stem=glob.escape(re.split(r"_(?:qtaim|catrina)_v", art.name)[0])
        for old in list(art.parent.glob(f"{_stem}_qtaim_v*_artifacts"))+list(art.parent.glob(f"{_stem}_catrina_v*_artifacts")):
            if old.resolve()!=art.resolve() and old.is_dir():
                victims+=_run_intermediates(old,True)
    removed=0; freed=0
    for v in victims:
        try:
            if v.is_dir():
                sz=sum(f.stat().st_size for f in v.rglob("*") if f.is_file())
                shutil.rmtree(v); removed+=1; freed+=sz
            elif v.exists():
                sz=v.stat().st_size; v.unlink(); removed+=1; freed+=sz
        except Exception:
            pass
    if removed:
        log(f"QTAIM cleanup ({'after success' if success else 'after failure: caches kept for the restart'}): "
            f"removed {removed} intermediate files/folders, freed {freed/2**20:.1f} MB "
            "(kept: SCF state, ORCA export, decoupled density, results; --qtaim-cleanup none keeps everything)","CACHE")
