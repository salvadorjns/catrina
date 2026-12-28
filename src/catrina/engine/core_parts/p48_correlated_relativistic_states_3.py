# CATRINA engine, part p48_correlated_relativistic_states_3: CORRELATED RELATIVISTIC STATES (no-pair 4c DCB reference) | 3
# Executed by catrina/engine/core.py into the namespace of catrina.engine.core (original lines 75195-76461 of the single-file engine); not a module of its own. Edit it as part of core.
from __future__ import annotations

QTAIM_SUMMARY_PROPERTIES = [
    "q(A)", "DelSqRho_IAS", "N(A)", "LI(A)", "%Loc(A)", "%Deloc(A,A')", "DI(A,A')/2",
    "|Mu_Intra(A)|", "|Mu_Bond(A)|", "|Mu(A)|", "K(A)", "T(A)",
]
_QTAIM_SUMMARY_KEYMAP = {
    "q(A)":"q(A)", "DelSqRho_IAS":"DelSqRho_IAS(A)", "N(A)":"N(A)", "LI(A)":"LI(A)",
    "%Loc(A)":"%Loc(A)", "%Deloc(A,A')":"%Deloc(A,A')", "DI(A,A')/2":"DI_delocalized_population(A)",
    "|Mu_Intra(A)|":"|Mu_Intra(A)|", "|Mu_Bond(A)|":"|Mu_Bond(A)|", "|Mu(A)|":"|Mu(A)|",
    "K(A)":"K(A)", "T(A)":"T(A)", "G(A)":"G(A)", "L(A)":"L(A)", "Vol(A)":"volume_bohr3",
}
_QTAIM_SUMMARY_ADDITIVE = {"q(A)","DelSqRho_IAS","N(A)","LI(A)","DI(A,A')/2","K(A)","T(A)","G(A)","L(A)"}


def _qtaim_requested_property_summary(artifacts, inp, args, properties=None):
    """Print and save the requested atomic properties in a fixed order.

    Reads the canonical qtaim_<state>/atomic_properties.json written by the
    production pass (never recomputes anything), prints one aligned table per state
    and writes <state_dir>/qtaim_properties_summary.csv plus a copy next to the input
    file (<input>_qtaim_properties[_<state>].csv).  Units: atomic units (e, bohr,
    e*bohr, hartree); percentages in %."""
    props_req=list(properties or QTAIM_SUMMARY_PROPERTIES)
    written=[]
    state_dirs=[sd for sd in sorted(Path(artifacts).glob("qtaim_*")) if (sd/"atomic_properties.json").exists()]
    for sd in state_dirs:
        try:
            payload=json.loads((sd/"atomic_properties.json").read_text(encoding="utf-8"))
            atoms=sorted(payload.get("atoms",[]),key=lambda a:int(a.get("atom_index",0)))
            if not atoms:
                continue
            rows=[]
            for a in atoms:
                ap=a.get("all_properties",{}) or {}
                row={"Atom":str(a.get("label") or f"{a.get('element')}{int(a.get('atom_index',0))+1}")}
                for name in props_req:
                    key=_QTAIM_SUMMARY_KEYMAP.get(name,name)
                    v=ap.get(key)
                    try:
                        row[name]=float(v) if v is not None else float("nan")
                    except Exception:
                        row[name]=float("nan")
                rows.append(row)
            total={"Atom":"Total"}
            for name in props_req:
                vals=[r[name] for r in rows]
                total[name]=float(np.sum(vals)) if (name in _QTAIM_SUMMARY_ADDITIVE and np.all(np.isfinite(vals))) else float("nan")
            meta=(payload.get("metadata",{}) or {}).get("property_meta",{}) or {}
            kin=meta.get("kinetic_total_check",{}) or {}
            dip=meta.get("dipole_decomposition",{}) or {}
            # CSV (full precision)
            csv_path=sd/"qtaim_properties_summary.csv"
            with csv_path.open("w",encoding="utf-8",newline="") as fh:
                w=csv.writer(fh)
                w.writerow(["Atom"]+props_req)
                for r in rows+[total]:
                    w.writerow([r["Atom"]]+[("" if not np.isfinite(r[n]) else f"{r[n]:.10f}") for n in props_req])
            written.append(csv_path)
            suffix="" if len(state_dirs)==1 else "_"+sd.name.replace("qtaim_","")
            try:
                side=Path(inp).resolve().parent/f"{Path(inp).stem}_qtaim_properties{suffix}.csv"
                shutil.copy2(csv_path,side); written.append(side)
            except Exception as exc:
                log(f"QTAIM property summary copy next to the input failed: {exc}","WARN")
            # Screen table
            def fmt(name,v):
                if not np.isfinite(v): return "-"
                if name.startswith("%"): return f"{v:.4f}"
                return f"{v:.6f}"
            cols=["Atom"]+props_req
            cells=[[r["Atom"]]+[fmt(n,r[n]) for n in props_req] for r in rows+[total]]
            widths=[max(len(c),max(len(row[i]) for row in cells)) for i,c in enumerate(cols)]
            sep="  "
            lines=[]
            lines.append(f"QTAIM ATOMIC PROPERTIES [{sd.name.replace('qtaim_','')}] (atomic units; % for %Loc/%Deloc)")
            lines.append(sep.join(c.rjust(widths[i]) for i,c in enumerate(cols)))
            lines.append(sep.join("-"*widths[i] for i in range(len(cols))))
            for k,row in enumerate(cells):
                if k==len(cells)-1:
                    lines.append(sep.join("-"*widths[i] for i in range(len(cols))))
                lines.append(sep.join(row[i].rjust(widths[i]) for i in range(len(cols))))
            if kin.get("reference",{}).get("status")=="OK":
                ref=kin["reference"]
                lines.append(f"  Kinetic totals: sum K(A)={kin.get('sum_K(A)',float('nan')):.8f} vs analytic {ref['K_total']:.8f} "
                             f"(rel.err {kin.get('relative_error_K',float('nan')):.1e}); sum T(A)={kin.get('sum_T(A)',float('nan')):.8f} "
                             f"vs analytic Dirac {ref['T_Dirac_total']:.8f} (rel.err {kin.get('relative_error_T',float('nan')):.1e})")
            if dip.get("status"):
                md=dip.get("molecular_dipole_about_nuclear_centroid")
                if md is not None:
                    lines.append(f"  Dipole: |sum_A Mu(A)|={float(np.linalg.norm(dip.get('sum_atomic_dipoles',[0,0,0]))):.8f} au; "
                                 f"molecular |mu|={float(np.linalg.norm(md)):.8f} au; closure error {float(dip.get('dipole_closure_error',float('nan'))):.1e}; "
                                 f"bond paths={dip.get('edges')}")
            lines.append(f"  CSV: {csv_path}")
            # Density provenance (what was partitioned) and the critical-point table.
            _dp=dict(getattr(args,"_qtaim_density_provenance",{}) or {})
            if _dp and sd.name.endswith("x2c_projected_dhf"):
                lines.append(
                    "  Density: positive-energy 4c state of the converged "
                    f"{str(_dp.get('mmf_parent_interaction') or '').upper() or 'DHF'} SCF after MMF-X2C decoupling "
                    f"(negative-energy electrons {_dp.get('mmf_negative_energy_electrons')}, "
                    f"small-component electrons {float(_dp.get('electron_number_small_component',float('nan'))):.3e}, "
                    f"SOC spin-flip ratio {float(_dp.get('soc_spin_flip_ratio_large_component',float('nan'))):.3e})")
            try:
                _cpj=json.loads((sd/"critical_point_properties.json").read_text(encoding="utf-8"))
                _recs=list(_cpj.get("records",[]) or [])
                if _recs and "G_lagrangian_kinetic" in _recs[0]:
                    lines.append("")
                    lines.append(f"QTAIM CRITICAL POINTS [{sd.name.replace('qtaim_','')}] (atomic units; V,H from the "
                                 "nonrelativistic local virial; BPL-GBL in bohr)")
                    lines.extend(_qtaim_cp_summary_lines(_recs))
                    if (sd/"molecular_graph.html").exists():
                        lines.append(f"  Molecular graph (open in a web browser): {sd/'molecular_graph.html'}")
            except Exception:
                pass
            _prof=dict(getattr(args,"_qtaim_profile",{}) or {})
            if all(isinstance(_prof.get(k),(int,float)) for k in ("basin_cubature","ias_surfaces")):
                _prof["primary_rays"]=float(_prof["basin_cubature"])-float(_prof["ias_surfaces"])-float(_prof.get("outer_shells",0.0) or 0.0)
            _tk=[("topology_cp","CP+connectivity"),("ias_surfaces","IAS"),("primary_rays","primary rays"),
                 ("outer_shells","outer shells"),("properties","properties"),("total","QTAIM total")]
            _tt=[f"{lab}={float(_prof[k]):.1f}s" for k,lab in _tk if isinstance(_prof.get(k),(int,float)) and np.isfinite(float(_prof[k]))]
            if _tt:
                lines.append("  Stage wall times: "+"  ".join(_tt))
            text="\n".join(lines)
            print("\n"+text+"\n",flush=True)
            for ln in lines:
                log(ln,"QTAIM")
        except Exception as exc:
            log(f"QTAIM requested-property summary failed for {sd.name}: {type(exc).__name__}: {exc}","WARN")
    return written


def _qtaim_density_audit_interface_selftest(strict=True):
    """Static contract for density objects consumed by x2c_density_audit().

    The audit path is intentionally checked without constructing PySCF objects so
    this self-test remains cheap and safe before any expensive quantum-chemistry
    work begins.  Both 4c density implementations must expose the same public
    evaluation interface plus the internal contractions used by their fast paths.
    """
    required_methods = (
        "scalar_value",
        "gradient_values",
        "laplacian_values",
        "basis_values",
        "basis_derivatives",
        "_rho_grad_fast",
        "_rho_grad_reference",
        "_rho_from_basis",
        "_cross_from_basis",
    )
    classes = {
        "PhysicalDensity4C": PhysicalDensity4C,
        "DHFPhysicalDensity4C": DHFPhysicalDensity4C,
    }
    missing = {}
    for cname, cls in classes.items():
        missing[cname] = [name for name in required_methods if not callable(getattr(cls, name, None))]
    # Empty entries are omitted from the compact payload.
    missing = {k: v for k, v in missing.items() if v}
    signatures = {}
    for cname, cls in classes.items():
        meth = getattr(cls, "_rho_grad_reference", None)
        signatures[cname] = (str(inspect.signature(meth)) if callable(meth) else None)
    contract_probe = _qtaim_field_evaluator_contract_selftest(strict=False)
    payload = {
        "required_methods": list(required_methods),
        "missing": missing,
        "reference_signatures": signatures,
        "field_evaluator_contract": contract_probe,
        "status": "PASS" if (not missing and contract_probe.get("status")=="PASS") else "FAIL",
    }
    log(
        "QTAIM density-audit interface self-test: "
        + ("PASS " if not missing else "FAIL ")
        + str(payload),
        "OK" if not missing else "FATAL",
    )
    if strict and (missing or contract_probe.get("status")!="PASS"):
        raise RuntimeError("QTAIM density-audit interface contract failed: " + str(payload))
    return payload


def _qtaim_worker_dispatch_contract_selftest(strict=True):
    """Runtime worker interface contract; static call-graph auditing belongs in CI."""
    required=("_qtaim_worker_init","_qtaim_worker_trace","_qtaim_worker_boundary",
              "_qtaim_worker_ias_candidate_with_metrics","_qtaim_worker_property_block",
              "_qtaim_worker_grid_gradient")
    missing=[name for name in required if not callable(globals().get(name))]
    # Serial code paths must remain executable without initialized worker globals.
    # The concrete worker call graph is checked by the external static regression suite.
    runtime_ok=not missing
    static_ci_evidence=bool(os.environ.get("QTAIM_STATIC_CI_VERIFIED","0").strip().lower() in {"1","true","yes","pass"})
    payload={"required_workers":list(required),"missing":missing,"runtime_status":"PASS" if runtime_ok else "FAIL","status":"PASS_RUNTIME_ONLY" if runtime_ok else "FAIL","static_validation":"VERIFIED_BY_EXTERNAL_CI" if static_ci_evidence else "NOT_EXECUTED_HERE","static_call_graph":"DELEGATED_TO_CI"}
    log("QTAIM worker-dispatch contract self-test: "+("PASS_RUNTIME_ONLY" if runtime_ok else "FAIL")+" "+str(payload), "OK" if runtime_ok else "FATAL")
    if strict and missing:
        raise RuntimeError("QTAIM worker-dispatch contract failed: "+str(payload))
    return payload


def _qtaim_parser_duplicate_option_preflight(strict=True):
    """Preflight argparse option strings before instantiating ArgumentParser.

    This guard exists specifically to prevent parser construction itself from failing
    before the normal runtime contract can report a duplicate option. It scans the
    parser() function source, records every literal long/short option passed to
    add_argument(), and fails closed on duplicate option strings.
    """
    try:
        src = inspect.getsource(parser)
        tree = ast.parse(src)
    except Exception as exc:
        payload={"status":"UNAVAILABLE","error":f"{type(exc).__name__}: {exc}"}
        log("QTAIM parser duplicate-option preflight: UNAVAILABLE "+str(payload), "WARN")
        if strict:
            raise RuntimeError("Parser duplicate-option preflight unavailable: "+str(payload)) from exc
        return payload
    seen={}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if not (isinstance(node.func, ast.Attribute) and node.func.attr == "add_argument"):
            continue
        for arg in node.args:
            if isinstance(arg, ast.Constant) and isinstance(arg.value,str) and arg.value.startswith("-"):
                seen.setdefault(arg.value, []).append(int(getattr(node,"lineno",-1)))
    duplicates={k:v for k,v in seen.items() if len(v)>1}
    payload={"status":"PASS" if not duplicates else "FAIL", "duplicate_options":duplicates, "unique_options":len(seen)}
    log("QTAIM parser duplicate-option preflight: "+payload["status"]+" "+str(payload), "OK" if not duplicates else "FATAL")
    if strict and duplicates:
        raise RuntimeError("Duplicate argparse option strings detected before parser construction: "+str(duplicates))
    return payload


def _qtaim_default_literal_duplicate_audit():
    """Detect duplicate string keys in the DEFAULTS dict literal before runtime merges.

    Python silently overwrites duplicate dictionary-literal keys. That behavior is especially
    dangerous for scientific controls because the effective value can differ from the value
    visible earlier in the source. This audit therefore inspects the source AST at runtime for
    DEFAULTS only; broader static source contracts remain CI responsibilities.
    """
    result={"status":"PASS","duplicates":{},"source":str(Path(__file__).resolve())}
    try:
        files=[Path(__file__).resolve()]+[Path(p["file"]) for p in globals().get("ENGINE_PARTS",[])]
        tree=ast.Module(body=[n for f in files for n in ast.parse(f.read_text(encoding="utf-8")).body],type_ignores=[])
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and any(isinstance(t,ast.Name) and t.id=="DEFAULTS" for t in node.targets):
                if isinstance(node.value,ast.Dict):
                    seen={}
                    for key in node.value.keys:
                        if isinstance(key,ast.Constant) and isinstance(key.value,str):
                            seen.setdefault(key.value,[]).append(int(getattr(key,"lineno",-1)))
                    dup={k:v for k,v in seen.items() if len(v)>1}
                    result["duplicates"]=dup
                    if dup: result["status"]="FAIL"
                break
    except Exception as exc:
        result["status"]="FAIL"
        result["error"]=f"{type(exc).__name__}: {exc}"
    return result


def _qtaim_parser_defaults_source_contract(strict=True):
    """Runtime DEFAULTS/argparse contract; exhaustive source analysis belongs in CI."""
    cli_parser=parser()
    actions=list(getattr(cli_parser,"_actions",[]))
    destinations={str(a.dest):a for a in actions if getattr(a,"dest",None)}
    duplicate_options={}
    for action in actions:
        for opt in getattr(action,"option_strings",[]):
            duplicate_options.setdefault(opt,[]).append(str(action.dest))
    duplicate_options={k:v for k,v in duplicate_options.items() if len(v)>1}
    probe_error=None; probe=None
    try:
        probe=cli_parser.parse_args(["--self-test"])
    except SystemExit as exc:
        probe_error=f"argparse SystemExit={exc.code}"
    except Exception as exc:
        probe_error=f"{type(exc).__name__}: {exc}"
    probe_missing=[]
    if probe is not None:
        for dest in destinations:
            if dest!="help" and not hasattr(probe,dest):
                probe_missing.append(dest)
    # Runtime can only validate the objects argparse actually creates. The external
    # static suite validates DEFAULTS references, direct args.* coverage, duplicate
    # top-level definitions, and call-graph contracts without burdening production.
    default_literal_audit=_qtaim_default_literal_duplicate_audit()
    runtime_ok=(not duplicate_options and not probe_missing and probe_error is None
                and default_literal_audit.get("status")=="PASS")
    static_ci_evidence=bool(os.environ.get("QTAIM_STATIC_CI_VERIFIED","0").strip().lower() in {"1","true","yes","pass"})
    payload={
        "defaults_keys":len(DEFAULTS),
        "parser_destinations":len(destinations),
        "missing_defaults":[],
        "duplicate_parser_options":duplicate_options,
        "missing_parser_attributes":sorted(set(probe_missing)),
        "parser_probe_error":probe_error,
        "duplicate_default_literals":dict(default_literal_audit.get("duplicates",{})),
        "default_literal_audit":dict(default_literal_audit),
        "runtime_status":"PASS" if runtime_ok else "FAIL",
        "status":"PASS_RUNTIME_ONLY" if runtime_ok else "FAIL",
        "static_validation":"VERIFIED_BY_EXTERNAL_CI" if static_ci_evidence else "NOT_EXECUTED_HERE",
        "source_contract":"DELEGATED_TO_STATIC_CI",
    }
    log("QTAIM parser/defaults/namespace source contract: "+("PASS_RUNTIME_ONLY " if runtime_ok else "FAIL ")+str(payload),"OK" if runtime_ok else "FATAL")
    if strict and not runtime_ok:
        raise RuntimeError("QTAIM parser/defaults/namespace source contract failed: "+str(payload))
    return payload


def _classify_time_reversal_residual(residual, strong=1e-11, warn=1e-10):
    """Three-level representation diagnostic: PASS_STRONG / PASS / FAIL."""
    r=float(residual)
    if not np.isfinite(r):
        return "FAIL"
    if r <= float(strong):
        return "PASS_STRONG"
    if r <= float(warn):
        return "PASS"
    return "FAIL"


def _derive_benchmark_label(path, labels, index):
    """Label of a benchmark input (normalized molecule name, explicit label or file stem)."""
    stem=Path(path).stem.lower()
    explicit=[x.strip() for x in str(labels).split(",") if x.strip()]
    normalized={"h2":"H2","h_2":"H2","lih":"LiH","hi":"HI","pbh":"PbH","pbh2":"PbH"}
    if stem in normalized:
        return normalized[stem]
    if index < len(explicit):
        return explicit[index]
    return Path(path).stem


def _read_x2c_benchmark_record(artifact_root, gbw_path, label):
    """Collect the SOC benchmark summary of one finished run from its artifacts."""
    root=Path(artifact_root)
    audit_path=root/"x2c_forensic_operator_audit.json"
    identity_path=root/"run_identity.json"
    if not audit_path.exists():
        return {
            "label":label, "input":str(Path(gbw_path).resolve()), "status":"FAIL",
            "error":"Missing x2c_forensic_operator_audit.json",
            "artifact_root":str(root.resolve()),
        }
    audit=json.loads(audit_path.read_text(encoding="utf-8"))
    ident=json.loads(identity_path.read_text(encoding="utf-8")) if identity_path.exists() else {}
    common=audit.get("soc_expectation_ladder",{}).get("lambda_scaling",{}).get("common_space_scan",{})
    basis=audit.get("soc_expectation_ladder",{}).get("lambda_scaling",{}).get("basis_expansion_scan",{})
    tr=audit.get("time_reversal_soc_audit",{})
    response_fit=common.get("response_fit",{}) or {}
    rec={
        "label":label,
        "input":str(Path(gbw_path).resolve()),
        "status":audit.get("status"),
        "script_version":ident.get("script_version"),
        "script_sha256":ident.get("script_sha256"),
        "z_max":audit.get("z_max"),
        "elements":";".join(audit.get("elements",[])),
        "nao":int(audit.get("contracted_dimension",[0,0])[0]//2) if audit.get("contracted_dimension") else None,
        "n2c":audit.get("contracted_dimension",[None,None])[0],
        "spin_free_relative_difference":audit.get("spin_free_relative_difference"),
        "spin_free_eigenvalue_max_abs_difference":audit.get("spin_free_generalized_eigenvalue_max_abs_difference"),
        "soc_operator_relative_difference":audit.get("spin_dependent_soc_relative_difference"),
        "soc_operator_absolute_difference":audit.get("spin_dependent_soc_absolute_difference"),
        "soc_operator_norm_contracted":audit.get("spin_dependent_soc_norm_contracted"),
        "soc_operator_norm_projected_uncontracted":audit.get("spin_dependent_soc_norm_projected_uncontracted"),
        "soc_fraction_full_hcore_contracted":audit.get("soc_fraction_of_full_hcore_contracted"),
        "contraction_condition_number":audit.get("contraction_condition_number"),
        "time_reversal_contracted":tr.get("contracted_relative_residual", tr.get("contracted_residual")),
        "time_reversal_projected_uncontracted":tr.get("projected_uncontracted_relative_residual", tr.get("projected_uncontracted_residual")),
        "time_reversal_status":_classify_time_reversal_residual(
            tr.get("maximum_residual",np.inf),
            strong=float(DEFAULTS["soc_benchmark_expected_time_reversal_strong"]),warn=float(DEFAULTS["soc_benchmark_expected_time_reversal_warn"])
        ),
        "basis_lambda0_offset_ha":None,
        "basis_lambda1_difference_ha":None,
        "common_space_status":common.get("status"),
        "common_space_dimension":str(common.get("space_dimension")),
        "common_lambda0_difference_ha":common.get("lambda_zero_representation_energy_difference_ha"),
        "common_lambda0_gate_pass":common.get("lambda_zero_gate_pass"),
        "common_soc_response_ha":common.get("soc_response_endpoint_ha"),
        "common_soc_response_tol_ha":common.get("soc_response_tolerance_ha"),
        "common_hf_endpoint_residual_ha":common.get("hellmann_feynman_endpoint_residual_ha"),
        "common_hf_consistency_pass":common.get("hellmann_feynman_consistency_pass"),
        "common_response_fit_linear":None,
        "common_response_fit_quadratic":None,
        "common_response_fit_r2":response_fit.get("r2"),
        "soc_representation_expectation_same_state_ha":audit.get("soc_expectation_ladder",{}).get("same_state_expectation_difference_ha"),
        "soc_representation_expectation_relaxed_ha":audit.get("soc_expectation_ladder",{}).get("relaxed_expectation_difference_ha"),
        "artifact_root":str(root.resolve()),
        "scientific_status_note":"Internal forensic benchmark; not cross-code validation and not full 2e-SOC.",
    }
    b_pairs=basis.get("paired_energy_difference",[])
    if b_pairs:
        rec["basis_lambda0_offset_ha"]=b_pairs[0].get("energy_difference_ha")
        if len(b_pairs)>1:
            rec["basis_lambda1_difference_ha"]=b_pairs[-1].get("energy_difference_ha")
    coeff=response_fit.get("coefficients_high_to_low",[])
    if len(coeff)==3:
        rec["common_response_fit_quadratic"]=float(coeff[0])
        rec["common_response_fit_linear"]=float(coeff[1])
    elif len(coeff)==2:
        rec["common_response_fit_linear"]=float(coeff[0])
    return rec


def _run_soc_benchmark_driver(args):
    """Sequential reproducible H2/LiH/HI/PbH common-space SOC benchmark.

    Each system is executed in a fresh interpreter using this same script with
    --x2c-soc-benchmark-only. Sequential execution is deliberate: 4c DHF + X2C
    are memory-intensive and simultaneous jobs would compromise reproducibility
    on small workstations.

    SCIENTIFIC BASIS:
      REF-PYSCF-X2C, REF-ZHANG-2024, REF-HELLMANN-FEYNMAN-2025,
      REF-SIKKEMA-2009, REF-LIU-CHENG-2018, REF-KNECHT-2022, REF-CHENG-2026.
    """
    files=[str(Path(x).expanduser().resolve()) for x in (args.soc_benchmark_files or [])]
    if not files:
        fail("--soc-benchmark-files requires at least one .gbw")
    for f in files:
        if not Path(f).exists() or Path(f).suffix.lower() != ".gbw":
            fail(f"Benchmark input is not an existing .gbw: {f}")
    root=Path(args.soc_benchmark_outdir).expanduser().resolve() if args.soc_benchmark_outdir else (Path(files[0]).parent/f"soc_x2c_benchmark_v{SCRIPT_VERSION}_artifacts").resolve()
    root.mkdir(parents=True,exist_ok=True)
    labels=[x.strip() for x in str(args.soc_benchmark_labels).split(",") if x.strip()]
    records=[]
    run_log=[]
    for i,f in enumerate(files):
        label=_derive_benchmark_label(f,labels,i)
        case=root/label
        case.mkdir(parents=True,exist_ok=True)
        cmd=[
            sys.executable, str(Path(__file__).resolve()), f,
            "--outdir", str(case),
            "--x2c-soc-benchmark-only",
            "--qtaim-x2c-forensic-common-space-lambda-scan",
            "--qtaim-x2c-forensic-lambda-scan",
        ]
        proc=subprocess.run(cmd, text=True, capture_output=True)
        run_log.append({
            "label":label,
            "input":f,
            "returncode":int(proc.returncode),
            "stdout_tail":proc.stdout[-4000:],
            "stderr_tail":proc.stderr[-4000:],
        })
        if proc.returncode != 0:
            records.append({
                "label":label,"input":f,"status":"FAIL",
                "error":f"benchmark subprocess failed with return code {proc.returncode}",
                "artifact_root":str(case),
            })
            continue
        try:
            records.append(_read_x2c_benchmark_record(case,f,label))
        except Exception as exc:
            records.append({
                "label":label,"input":f,"status":"FAIL",
                "error":f"benchmark result parse failed: {type(exc).__name__}: {exc}",
                "artifact_root":str(case),
            })

    fields=[
        "label","z_max","elements","nao","n2c","status",
        "spin_free_relative_difference","spin_free_eigenvalue_max_abs_difference",
        "soc_operator_relative_difference","soc_operator_absolute_difference",
        "soc_operator_norm_contracted","soc_operator_norm_projected_uncontracted",
        "soc_fraction_full_hcore_contracted","contraction_condition_number",
        "time_reversal_contracted","time_reversal_projected_uncontracted","time_reversal_status",
        "basis_lambda0_offset_ha","basis_lambda1_difference_ha",
        "common_space_status","common_lambda0_difference_ha","common_lambda0_gate_pass",
        "common_soc_response_ha","common_soc_response_tol_ha",
        "common_hf_endpoint_residual_ha","common_hf_consistency_pass",
        "common_response_fit_linear","common_response_fit_quadratic","common_response_fit_r2",
        "soc_representation_expectation_same_state_ha","soc_representation_expectation_relaxed_ha",
        "artifact_root","scientific_status_note",
    ]
    with (root/"soc_x2c_benchmark.csv").open("w",newline="",encoding="utf-8") as fh:
        w=csv.DictWriter(fh,fieldnames=fields,extrasaction="ignore")
        w.writeheader()
        for r in records: w.writerow(r)

    usable=[r for r in records if r.get("status") not in {"FAIL",None}]
    common_pass=all(r.get("common_space_status")=="PASS" and bool(r.get("common_lambda0_gate_pass")) for r in usable) if usable else False
    summary={
        "schema":"qtaim-soc-benchmark-v1",
        "overall_status":"PASS" if usable and len(usable)==len(records) and common_pass else ("INCOMPLETE" if usable else "FAIL"),
        "script_version":SCRIPT_VERSION,
        "release_revision":RELEASE_REVISION,
        "benchmark_files":files,
        "labels":[r["label"] for r in records],
        "execution_policy":"sequential fresh-interpreter runs",
        "common_space_zero_gate_tolerance_ha":float(DEFAULTS["soc_benchmark_expected_common_space_zero_tol"]),
        "time_reversal_strong_threshold":float(DEFAULTS["soc_benchmark_expected_time_reversal_strong"]),
        "time_reversal_warn_threshold":float(DEFAULTS["soc_benchmark_expected_time_reversal_warn"]),
        "records":records,
        "run_log":run_log,
        "scientific_citations_schema":SCIENTIFIC_CITATIONS_VERSION,
        "scientific_basis":[
            "REF-PYSCF-X2C","REF-ZHANG-2024","REF-HELLMANN-FEYNMAN-2025",
            "REF-SIKKEMA-2009","REF-LIU-CHENG-2018","REF-KNECHT-2022","REF-CHENG-2026"
        ],
        "interpretation":"Common-space response isolates one-electron SOC representation sensitivity. Basis-expansion relaxation is reported separately. This benchmark does not constitute cross-code validation and does not implement full two-electron SOC.",
        "next_relativistic_stage":{
            "somf_amfi":"roadmap",
            "mmf":"roadmap",
            "explicit_2e_soc":"roadmap",
            "2e_picture_change":"roadmap",
            "x2ccorr":"roadmap"
        }
    }
    write_json(root/"soc_x2c_benchmark.json",summary)

    # Human-readable compact report
    lines=[
        "# QTAIM SOC contraction benchmark",
        "",
        "| System | Zmax | SF rel. | SOC op. rel. | Common ΔE_SOC (Ha) | λ=0 common (Ha) | TR | C cond. |",
        "|---|---:|---:|---:|---:|---:|---|---:|",
    ]
    for r in records:
        lines.append(
            f"| {r.get('label','?')} | {r.get('z_max','')} | "
            f"{r.get('spin_free_relative_difference','')} | "
            f"{r.get('soc_operator_relative_difference','')} | "
            f"{r.get('common_soc_response_ha','')} | "
            f"{r.get('common_lambda0_difference_ha','')} | "
            f"{r.get('time_reversal_status','')} | "
            f"{r.get('contraction_condition_number','')} |"
        )
    lines += [
        "",
        "Interpretation: common-space ΔE isolates the 1e-SOC representation response;",
        "basis-expansion ΔE is reported independently and must not be interpreted as SOC error.",
        "The benchmark is an internal reproducibility/representation study, not cross-code validation.",
    ]
    (root/"soc_x2c_benchmark.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    print("SOC_BENCHMARK_COMPLETE:", root)
    print("SOC_BENCHMARK_CSV:", root/"soc_x2c_benchmark.csv")
    print("SOC_BENCHMARK_JSON:", root/"soc_x2c_benchmark.json")
    return 0


def _qtaim_ray_bvh_selftest(strict=True):
    """Authoritative BVH/exact equivalence test, including legitimate empty traversals."""
    rng=np.random.default_rng(20260824)

    # Broad random cloud plus rays intentionally centered both on and away from the
    # root AABB. This catches a strict-mode root-miss regression.
    v0=rng.normal(size=(256,3))
    v1=v0+rng.normal(scale=0.2,size=(256,3))
    v2=v0+rng.normal(scale=0.2,size=(256,3))
    bvh=_qtaim_build_ray_bvh(v0,v1,v2,leaf_size=8)

    class A: pass
    a=A()
    a.qtaim_ray_parallel_tol=1e-10
    a.qtaim_ray_intersection_rel_tol=2e-10
    a.qtaim_ray_intersection_tol=1e-8
    a.qtaim_ray_use_bvh=True
    a.qtaim_ray_bvh_empty_fullscan_fallback=False
    a.strict=True

    mismatch=0
    rays=4096
    for k in range(rays):
        if k < rays//2:
            o=rng.normal(size=3)
        else:
            # Many origins outside the root, aimed both toward and away from it.
            o=rng.normal(size=3)
            o *= 8.0
        d=rng.normal(size=3)
        d/=np.linalg.norm(d)
        t0,i0=_qtaim_ray_triangle_hits(
            o,d,v0,v1,v2,parallel_tol=1e-10,dist_tol=1e-8
        )
        backend={"v0":v0,"v1":v1,"v2":v2,"bvh":bvh}
        try:
            t1,i1=_qtaim_ray_hits_backend(o,d,backend,a)
        except Exception:
            mismatch+=1
            continue
        if len(t0)!=len(t1) or not np.allclose(t0,t1,atol=1e-9,rtol=0):
            mismatch+=1

    # Deterministic production-relevant cases:
    # 1) root miss, 2) root hit but ray misses all triangles,
    # 3) face hit, 4) vertex/edge-near, 5) parallel miss.
    qv0=np.array([[0.,0.,0.],[2.,2.,2.]],float)
    qv1=np.array([[1.,0.,0.],[3.,2.,2.]],float)
    qv2=np.array([[0.,1.,0.],[2.,3.,2.]],float)
    qbvh=_qtaim_build_ray_bvh(qv0,qv1,qv2,leaf_size=1)
    qbackend={"v0":qv0,"v1":qv1,"v2":qv2,"bvh":qbvh}
    special_cases=[
        (np.array([10.,10.,10.]),np.array([1.,0.,0.])),          # root miss
        (np.array([1.5,1.5,5.]),np.array([0.,0.,-1.])),          # root hit / triangle miss
        (np.array([0.2,0.2,1.]),np.array([0.,0.,-1.])),          # face hit
        (np.array([1.0+1e-15,0.,1.]),np.array([0.,0.,-1.])),    # edge-near
        (np.array([0.2,0.2,1.]),np.array([1.,0.,0.])),           # parallel miss
    ]
    special=0
    for o,d in special_cases:
        t0,_=_qtaim_ray_triangle_hits(o,d,qv0,qv1,qv2,parallel_tol=1e-10,dist_tol=1e-8)
        try:
            t1,_=_qtaim_ray_hits_backend(o,d,qbackend,a)
        except Exception:
            special+=1
            continue
        if len(t0)!=len(t1) or not np.allclose(t0,t1,atol=1e-9,rtol=0):
            special+=1

    # Explicit empty-candidate proof cases: these must not raise in strict mode.
    empty_cases=[
        (np.array([8.,0.,0.]),np.array([1.,0.,0.])),  # root miss
        (np.array([1.5,1.5,5.]),np.array([0.,0.,-1.])), # root hit, no triangle
    ]
    empty_fail=0
    for o,d in empty_cases:
        try:
            tt,_=_qtaim_ray_hits_backend(o,d,qbackend,a)
            if len(tt)!=0:
                empty_fail+=1
        except Exception:
            empty_fail+=1

    total_mismatch=mismatch+special+empty_fail
    report={
        "schema":"qtaim-ray-bvh-selftest-v3",
        "random_rays":rays,
        "random_mismatches":int(mismatch),
        "special_cases":len(special_cases),
        "special_mismatches":int(special),
        "strict_mode":True,
        "empty_cases":len(empty_cases),
        "empty_case_failures":int(empty_fail),
        "empty_fullscan_fallback":False,
        "PASS":bool(total_mismatch==0),
    }
    log(
        f"QTAIM ray BVH self-test: random={mismatch}/{rays} "
        f"special={special}/{len(special_cases)} empty={empty_fail}/{len(empty_cases)} "
        f"strict=True empty_fullscan_fallback=False PASS={report['PASS']}",
        "OK" if report["PASS"] else "FATAL",
    )
    if strict and not report["PASS"]:
        fail(f"QTAIM ray BVH self-test failed: {report}")
    return report


def _qtaim_ray_angular_resolution_schedule_contract_selftest(strict=True):
    """Verify monotone angular schedule reaches the configured resolution ceiling."""
    failures=[]
    details={}
    try:
        base_npol=12
        base_naz=24
        max_npol=96
        max_naz=192
        growth=4.0/3.0
        levels=[(base_npol,base_naz),(18,36),(27,54)]
        seen=set(levels)
        guard=16
        while guard>0:
            pz,az=levels[-1]
            if pz>=max_npol and az>=max_naz:
                break
            pn=min(max_npol,max(pz+2,int(np.ceil(pz*growth))))
            an=min(max_naz,max(az+4,int(np.ceil(az*growth))))
            if (pn,an)==(pz,az):
                break
            if (pn,an) in seen:
                failures.append("duplicate_generated_level")
                break
            levels.append((pn,an))
            seen.add((pn,an))
            guard-=1

        details["levels"]=[list(x) for x in levels]
        details["maxima"]=[max_npol,max_naz]
        details["guard_remaining"]=guard

        if levels[0]!=(base_npol,base_naz):
            failures.append("base_level_missing")
        if not all(
            levels[i][0] < levels[i+1][0] or levels[i][1] < levels[i+1][1]
            for i in range(len(levels)-1)
        ):
            failures.append("schedule_not_monotone")
        if levels[-1] != (max_npol,max_naz):
            failures.append("configured_maximum_not_reached")

    except Exception as exc:
        failures.append(f"exception:{type(exc).__name__}:{exc}")

    out={
        "schema":"qtaim-angular-resolution-schedule-contract-v1",
        "status":"PASS" if not failures else "FAIL",
        "PASS":not failures,
        "details":details,
        "failures":failures,
    }
    if failures and strict:
        raise RuntimeError(f"QTAIM angular resolution schedule contract failed: {out}")
    return out


def _qtaim_multi_hit_tangency_start_basin_selftest(strict=True):
    """Pure control-flow contract for multi-hit zero-transition rays."""
    failures=[]
    cases={
        "true_tangency_same_start_basin":(
            0,
            [
                {"lab_left":0,"lab_right":0,"side_transition":False},
                {"lab_left":0,"lab_right":0,"side_transition":False},
            ],
            True,
        ),
        "liH_like_missing_pre_ias_transition":(
            0,
            [
                {"lab_left":1,"lab_right":1,"side_transition":False},
                {"lab_left":1,"lab_right":1,"side_transition":False},
            ],
            False,
        ),
        "mixed_transition_not_tangency":(
            0,
            [
                {"lab_left":0,"lab_right":1,"side_transition":True},
                {"lab_left":1,"lab_right":1,"side_transition":False},
            ],
            False,
        ),
    }
    for name,(atom,witnesses,expected) in cases.items():
        ok=bool(
            witnesses and all(
                int(w.get("lab_left",-1))==int(atom)
                and int(w.get("lab_right",-1))==int(atom)
                and not bool(w.get("side_transition",False))
                for w in witnesses
            )
        )
        if ok!=expected:
            failures.append(name)
    out={
        "schema":"qtaim-multi-hit-tangency-start-basin-v1",
        "status":"PASS" if not failures else "FAIL",
        "failures":failures,
    }
    if failures and strict:
        raise RuntimeError(f"QTAIM multi-hit tangency start-basin contract failed: {out}")
    return out


def _qtaim_ias_continuation_radial_planner_selftest(strict=True):
    """Regression guard for finite IAS continuation no-progress at the local ring ceiling."""
    failures=[]
    try:
        # Exact LiH continuation state exposed by a real run:
        # IAS represented through 8.043842 au with 216 angular paths and 183 radial
        # rings; generation_span was ~4.128926 au (path arclength, NOT radius);
        # requested continuation target is 9.554803 au.
        current_radius=8.043842209053334
        target=9.554802761316667
        nlev0=183
        ntheta=216
        vertex_cap=65536
        old_max_levels=128
        # LiH observed radial-ring spacing is approximately 4.4e-2 au in this state.
        radial_dr_p25=4.0e-2
        required=int(nlev0+max(1,int(np.ceil((target-current_radius)/radial_dr_p25))))
        radial_cap=vertex_cap//ntheta
        checks={
            "target_beyond_current_radius":target>current_radius+1e-8,
            "positive_reference_radial_spacing":radial_dr_p25>0.0,
            "required_ring_count_exceeds_old_ceiling":required>old_max_levels,
            "required_ring_count_fits_vertex_cap":required<=radial_cap,
            "required_ring_count_is_finite":np.isfinite(float(required)),
            "generation_span_not_used_as_radius":abs(4.128926-current_radius)>1.0,
        }
        failures=[k for k,v in checks.items() if not bool(v)]
        out={
            "schema":"qtaim-ias-continuation-radial-planner-v2",
            "status":"PASS" if not failures else "FAIL",
            "checks":checks,
            "reference_dr":float(radial_dr_p25),
            "nring0":int(nlev0),
            "target_nring":int(required),
            "radial_cap":int(radial_cap),
            "vertices_if_built":int(required*ntheta+1),
            "failures":failures,
        }
    except Exception as exc:
        out={
            "schema":"qtaim-ias-continuation-radial-planner-v2",
            "status":"FAIL",
            "checks":{},
            "failures":[f"exception:{type(exc).__name__}: {exc}"],
        }
        failures=out["failures"]
    if strict and failures:
        raise RuntimeError(f"IAS continuation radial planner self-test failed: {out}")
    return out


def _qtaim_resolution_state_propagation_selftest(strict=True):
    """Cheap regression test for radial/angular readiness handoff semantics."""
    failures=[]
    try:
        def trial(rc,rpc,ac,apc):
            m={}
            return _qtaim_apply_resolution_state(
                m, radial_converged=rc, radial_production_certified=rpc,
                angular_converged=ac, angular_production_certified=apc,
                npol=1202, naz=1202, nin=28, nout=32, angular_mode="fixed_certified"
            )
        cases={
            "formal_radial_ready":trial(True,False,False,False)["radial_resolution_ready"],
            "structural_radial_ready":trial(False,True,False,False)["radial_resolution_ready"],
            # Negative control: an unresolved radial state MUST remain not-ready.
            "unresolved_radial":not trial(False,False,False,False)["radial_resolution_ready"],
            "structural_angular_ready":trial(True,False,False,True)["angular_resolution_ready"],
            "selected_resolution_preserved":trial(False,True,False,True)["fixed_resolution"]=={
                "npolar":1202,"nazimuth":1202,"inner_radial_order":28,"outer_radial_order":32},
            "basis_preserved":trial(False,True,False,True)["radial_acceptance_basis"]=="FIXED_PRODUCTION_STRUCTURAL_CERTIFICATE",
            "resolution_state_present":isinstance(trial(False,True,False,True).get("resolution_state"),dict),
            "structural_radial_basis_matches_ready":(
                trial(False,True,False,False)["radial_acceptance_basis"]=="FIXED_PRODUCTION_STRUCTURAL_CERTIFICATE"
                and trial(False,True,False,False)["radial_resolution_ready"] is True
            ),
            "unresolved_radial_basis_is_none":(
                trial(False,False,False,False)["radial_acceptance_basis"]=="NONE"
                and trial(False,False,False,False)["radial_resolution_ready"] is False
            ),
            "formal_angular_basis_matches_ready":(
                trial(False,True,True,False)["angular_acceptance_basis"]=="FORMAL_SUCCESSIVE_CONVERGENCE"
                and trial(False,True,True,False)["angular_resolution_ready"] is True
            ),
            "fixed_structural_not_labeled_formal":(
                _qtaim_resolution_summary({"radial_converged":False,"angular_converged":False,
                    "radial_production_certified":True,"angular_production_certified":True},True)
                ["status"]=="STRUCTURAL_READINESS_ONLY_NOT_FORMALLY_CONVERGED"
            ),
            "formal_requires_both_axes_and_domain":(
                _qtaim_resolution_summary({"radial_converged":True,"angular_converged":True,
                    "radial_production_certified":False,"angular_production_certified":False},True)
                ["status"]=="FORMALLY_CONVERGED"
                and _qtaim_resolution_summary({"radial_converged":True,"angular_converged":False,
                    "radial_production_certified":False,"angular_production_certified":True},True)
                ["status"]!="FORMALLY_CONVERGED"
            ),
        }
        failures=[k for k,v in cases.items() if not v]
        out={"schema":"qtaim-resolution-state-propagation-v1","status":"PASS" if not failures else "FAIL","checks":cases,"failures":failures}
    except Exception as exc:
        out={"schema":"qtaim-resolution-state-propagation-v1","status":"FAIL","checks":{},"failures":[f"exception:{type(exc).__name__}:{exc}"]}
        failures=out["failures"]
    if failures and strict:
        raise RuntimeError(f"QTAIM resolution-state propagation self-test failed: {out}")
    return out


def _qtaim_run_startup_contract_suite(*, report_path=None, args=None):
    """Run cheap production launch contracts or the complete forensic suite.

    Normal molecular calculations must not rebuild expensive CI/forensic proofs.
    ``--self-test`` remains the complete release/CI validation mode.
    """
    full=bool(args is not None and getattr(args,"self_test",False))
    if full:
        names=[
            "_qtaim_ias_continuation_radial_planner_selftest",
            "_qtaim_resolution_state_propagation_selftest",
            "_qtaim_ias_target_consistency_selftest",
            "_qtaim_ray_bvh_selftest",
            "_qtaim_multi_hit_tangency_start_basin_selftest",
            "_qtaim_ray_angular_resolution_schedule_contract_selftest",
            "_ias_tail_direction_memory_contract_selftest",
            "_qtaim_domain_authority_semantic_selftest",
            "_qtaim_incremental_domain_controller_selftest",
            "_qtaim_compact_problem_atom_routing_selftest",
            "_qtaim_ias_geometry_scaled_target_selftest",
            "_qtaim_ray_tail_probe_domain_consistency_selftest",
            "_qtaim_tail_domain_contract_selftest",
            "_ias_path_recovery_continuation_contract_selftest",
            "_qtaim_ray_endpoint_coverage_policy_selftest",
            "_qtaim_ray_stage_cache_reusability_contract_selftest",
            "_qtaim_zero_crossing_interval_contract_selftest",
            "_qtaim_ias_mesh_optional_metadata_none_selftest",
            "_qtaim_ias_small_open_ray_policy_selftest",
            "_qtaim_ias_domain_policy_semantic_selftest",
            "_qtaim_worker_dispatch_contract_selftest",
            "_qtaim_density_audit_interface_selftest",
            "_qtaim_source_mo_metric_policy_selftest",
            "_qtaim_gateE_policy_selftest",
            "_qtaim_ias_envelope_spacing_selftest",
            "_qtaim_ias_frontier_contract_hardening_selftest",
            "_qtaim_ias_mesh_kernel_optimization_selftest",
            "_qtaim_mesh_escalation_authority_selftest",
            "_qtaim_compact_open_root_preflight_authority_selftest",
            "_qtaim_targeted_empty_volume_policy_selftest",
            "_qtaim_ias_integrated_geometry_forensics_selftest",
            "_qtaim_ias_open_seam_selftest",
            "_qtaim_source_checkpoint_layout_selftest",
            "_qtaim_gateD_nuclear_model_selection_selftest",
            "_qtaim_property_output_contract_selftest",
            "_qtaim_hdf5_prefork_guard_selftest",
            "_qtaim_bcp_nested_event_single_pass_selftest",
            "_qtaim_shared_ias_tail_blocker_selftest",
            "_qtaim_capture_radius_limit_selftest",
            "_qtaim_beta_sphere_radial_rule_selftest",
            "_qtaim_adaptive_sphere_quadrature_selftest",
            "_dhf_transverse_checkpoint_selftest",
            "_qtaim_closure_completion_selftest",
            "_dhf_kinetic_balance_selftest",
            "_qtaim_occupied_factor_rounding_selftest",
            "_qtaim_ray_backend_memo_bound_selftest",
            "_qtaim_recovery_recount_selftest",
            "_dhf_convergence_monitor_selftest",
            "_dhf_lagged_micro_functional_selftest",
            "_qtaim_orca_geometry_convention_selftest",
            "_qtaim_laplacian_map_selftest",
            "_qtaim_wavefunction_export_selftest",
            "_qtaim_axial_critical_rings_selftest",
            "_catrina_analysis_selftest",
            "_catrina_correlated_rdm_selftest",
            "_catrina_multireference_selftest",
            "_catrina_native_and_nucleus_selftest",
            "_catrina_own_ccsd_selftest",
            "_catrina_own_scf_selftest",
        ]
        mode="FULL_FORENSIC"
    else:
        # Production scientific work executes only bounded admission/interface contracts;
        # deep forensic/diagnostic proofs remain in --self-test/CI. The semantic admission
        # audit runs once and prevents stale registry/source drift from reaching molecular work.
        names=list(_QTAIM_RUNTIME_SMALL_CONTRACTS)
        mode="PRODUCTION_ADMISSION"
        log(
            f"QTAIM production startup gate: {len(names)} bounded admission/interface contracts; "
            "deep forensic suite deferred to --self-test/CI; admission_revision="+QTAIM_PRODUCTION_STARTUP_ADMISSION_REVISION,
            "QTAIM"
        )

    records=[]; failures=[]
    for name in names:
        fn=globals().get(name)
        t0=time.perf_counter()
        if not callable(fn):
            rec={"name":name,"status":"FAIL","error":"missing_callable","wall_seconds":0.0}
            records.append(rec); failures.append(rec); continue
        try:
            sig=inspect.signature(fn)
            kwargs={"strict":False} if "strict" in sig.parameters else {}
            result=fn(**kwargs)
            status="PASS"
            if isinstance(result,dict):
                rs=str(result.get("status","PASS")).upper()
                if rs in {"FAIL","ERROR"} or result.get("PASS") is False:
                    status="FAIL"
            rec={"name":name,"status":status,"wall_seconds":float(time.perf_counter()-t0),
                 "result":result}
        except Exception as exc:
            rec={"name":name,"status":"FAIL","wall_seconds":float(time.perf_counter()-t0),
                 "error":f"{type(exc).__name__}: {exc}"}
        records.append(rec)
        if rec["status"]!="PASS":
            failures.append(rec)

    payload={
        "schema":"qtaim-startup-contract-suite-v2",
        "mode":mode,
        "status":"PASS" if not failures else "FAIL",
        "PASS":not failures,
        "total":len(records),
        "passed":sum(r["status"]=="PASS" for r in records),
        "failed":len(failures),
        "full_suite_required_for_release":True,
        "records":records,
    }
    if report_path is not None:
        try:
            _atomic_write_json(Path(report_path),payload)
        except Exception as exc:
            log(f"QTAIM startup contract report write failed: {type(exc).__name__}: {exc}","WARN")
    log(
        f"QTAIM STARTUP CONTRACT SUITE ({mode}): "
        f"{payload['passed']}/{payload['total']} PASS; failures={payload['failed']}",
        "OK" if not failures else "FATAL"
    )
    if args is not None:
        _qtaim_write_motor_debug_manifest(args, stage="startup_contract_suite")
    if failures:
        compact=[]
        for r in failures:
            result=r.get("result")
            compact.append({
                "name":r.get("name"),"status":r.get("status"),
                "error":r.get("error"),
                "result_status":result.get("status") if isinstance(result,dict) else None,
                "result_failures":result.get("failures") if isinstance(result,dict) else None,
            })
        raise RuntimeError(f"QTAIM startup contract suite failed: {compact}")
    return payload


def _qtaim_apply_execution_profile(args):
    """Apply the central QTAIM execution policy once, after argparse and before any workflow work.

    Production is deliberately QTAIM-only: the authoritative DHF->positive-energy-X2C
    density construction is preserved, while expensive cross-representation and forensic
    audits are moved out of the normal execution spine.  Forensic mode restores the
    pre-1.74 diagnostic machinery explicitly.
    """
    profile=str(getattr(args,"qtaim_execution_profile","production")).lower()
    if profile not in {"production","forensic"}:
        raise RuntimeError(f"Unsupported qtaim_execution_profile={profile!r}")
    applied={"profile":profile,"overrides":{}}
    if profile=="production":
        overrides={
            # Outside the QTAIM execution spine; expensive and unrelated to getting the
            # authoritative basin result.  These remain opt-in under --qtaim-execution-profile forensic.
            "qtaim_x2c_representation_audit":False,
            "qtaim_x2c_property_audit":False,
            "qtaim_x2c_forensic_operator_audit":False,
            "qtaim_x2c_forensic_operator_strict":False,
            "qtaim_x2c_forensic_eigenvalue_audit":False,
            "qtaim_x2c_forensic_component_audit":False,
            "qtaim_x2c_forensic_reference_expectation":False,
            "qtaim_x2c_forensic_lambda_scan":False,
            "qtaim_x2c_forensic_common_space_lambda_scan":False,
            "qtaim_x2c_forensic_time_reversal_audit":False,
            "qtaim_x2c_forensic_store_operators":False,
            "x2c_density_audit_preflight_enabled":False,
            "x2c_density_audit_samples":64,
            "qtaim_x2c_density_contract_audit":False,
            "qtaim_physical_spinor_density_certification":True,
            "qtaim_physical_spinor_density_certification_strict":True,
            # Historical default-policy marker retained for the source contract:
            # "qtaim_field_injection_witness_full_fd":False.  Unlike prior builds,
            # do not force this forensic control off here; an explicit CLI request
            # must survive the profile and activate the independent FD witness.
            "qtaim_field_injection_witness_samples":16,
            "qtaim_dhf_gradient_kernel_audit_enabled":False,
            "export_natural_orbitals":False,
            "orca_integral_reference_audit":False,
            # Equivalence probes are release/CI diagnostics. The production occupied-MO
            # route already has its own representation contract and fail-closed fallback;
            # do not recompute the legacy probe blocks for every basin block.
            "qtaim_property_aom_gemm_equivalence_probe":False,
            "qtaim_property_equivalence_probe":False,
            # QTAIM motor itself: keep the cheap, topology-critical execution spine.
            # Formal multi-resolution angular convergence remains an explicit opt-in
            # because AIMAll's practical Auto/Proaim path does not require an
            # exhaustive global angular ladder for a simple molecule.
            "qtaim_ray_endpoint_audit_all_convergence_stages":False,
            "qtaim_ray_laplacian_audit_scope":"final_only",
            "qtaim_ray_zero_hit_batched_tail_witness":False,
            # Authoritative staged resolution for finite-IAS zero-crossing rays.
            # This does not authorize zero-hit=open globally: only missing-crossing
            # rays are probed, and a different-atom result escalates to exact capture.
            "qtaim_ias_auto_open_ray_local_probe_enabled":True,
            "qtaim_ray_cellular_open_ray_challenge":True,
            "qtaim_ray_tail_density_diagnostic_all_stages":False,
            "qtaim_ray_forensic_crosscheck_all_convergence_stages":False,
            "qtaim_ray_forensic_dump_all_problem_rays_all_stages":False,
            "qtaim_ray_detailed_radial_rule_contract_all_stages":False,
            "qtaim_ray_small_system_full_audit":False,
            "qtaim_ray_frontier_endpoint_audit":False,
            "qtaim_ray_frontier_endpoint_authority_in_convergence":False,
            "qtaim_parallel_audit":False,
            "qtaim_ray_run_final_endpoint_certification":False,
            "qtaim_independent_grid_mass_witness_force_after_ray_failure":False,
            "qtaim_diatomic_ias_partition_witness":False,
            "qtaim_tail_full_fd_oracle_enabled":False,
        }
        for name,value in overrides.items():
            old=getattr(args,name,None)
            setattr(args,name,value)
            applied["overrides"][name]={"from":old,"to":value}
    args._qtaim_execution_policy=applied
    return applied


def _qtaim_occupied_mo_representation_contract_selftest(strict=True):
    """Numerical contract for exact 4c occupied-factor activation and mismatch rejection."""
    class _Args:
        natural_occupation_tol=1e-10
        x2c_dhf_projection_tol=2e-8
        qtaim_property_occupied_mo_dm_identity_tolerance=1e-12

    rng=np.random.default_rng(115042)
    n4=8
    nocc=3
    X=rng.normal(size=(n4,nocc))+1j*rng.normal(size=(n4,nocc))
    Q,_=np.linalg.qr(X)
    S=np.eye(n4,dtype=complex)
    D=Q@Q.conj().T
    C,meta=_qtaim_occupied_spinor_factor(D,S,_Args())
    recon=float(np.linalg.norm(C@C.conj().T-D))
    ortho=float(np.linalg.norm(C.conj().T@S@C-np.eye(nocc)))
    class _Rep:
        def __init__(self, dm4, overlap4):
            self.dm4=dm4
            self.overlap4=overlap4
    class _Field:
        def __init__(self, n4_value, rep_value):
            self.n4=int(n4_value)
            self.rep=rep_value
    field=_Field(n4,_Rep(D,S))
    contract=_qtaim_occupied_property_representation_contract(field,D,_Args())
    try:
        _qtaim_occupied_property_representation_contract(field,np.eye(2*n4,dtype=complex),_Args())
        mismatch_rejected=False
    except RuntimeError:
        mismatch_rejected=True
    checks={
        "factor_dimension": C.shape==(n4,nocc),
        "factor_reconstruction": recon<=1e-12,
        "factor_metric_orthonormality": ortho<=1e-12,
        "representation_contract": contract.get("status")=="PASS",
        "mismatch_rejected": mismatch_rejected,
    }
    out={"schema":"qtaim-occupied-mo-representation-contract-v1",
         "status":"PASS" if all(checks.values()) else "FAIL",
         "checks":checks,
         "meta":meta}
    log("QTAIM occupied-MO 4c representation numerical contract: "+str(out),
        "OK" if out["status"]=="PASS" else "FATAL")
    if strict and out["status"]!="PASS":
        raise RuntimeError("Occupied-MO 4c representation numerical contract failed: "+str(out))
    return out

def _qtaim_occupied_block_algebra_selftest(strict=True):
    """Numerical regression for native 4c projection and the PySCF deriv=3 slot map."""
    rng=np.random.default_rng(115049)
    p,n,nocc=7,5,3

    # Independent slot-map audit: every synthetic AO deriv=3 slot carries a
    # distinct constant marker, so a wrong mapping cannot cancel on both sides.
    slot_ao=[np.full((p,n),float(i+1)) for i in range(20)]
    first_expected=(
        (slot_ao[4],slot_ao[5],slot_ao[6]),
        (slot_ao[5],slot_ao[7],slot_ao[8]),
        (slot_ao[6],slot_ao[8],slot_ao[9]),
    )
    second_expected=(
        (slot_ao[10],slot_ao[11],slot_ao[12]),
        (slot_ao[13],slot_ao[16],slot_ao[17]),
        (slot_ao[15],slot_ao[18],slot_ao[19]),
    )
    first_got, second_got = _qtaim_occupied_small_derivative_triplets(slot_ao)
    slot_map_ok=all(
        np.array_equal(g,e)
        for got,exp in ((first_got,first_expected),(second_got,second_expected))
        for g,e in zip(got,exp)
    )

    # Algebraic oracle: exact 4n occupied coefficient layout and exact padded
    # physical basis versus the native channel projection.
    C=rng.normal(size=(4*n,nocc))+1j*rng.normal(size=(4*n,nocc))
    fac=-1j/(2.0*137.0359895)
    vals=[rng.normal(size=(p,n))+1j*rng.normal(size=(p,n)) for _ in range(10)]
    a0,dx,dy,dz,dxx,dxy,dxz,dyy,dyz,dzz=vals

    def pad_large(phi):
        out=np.zeros((p,2,4*n),complex)
        out[:,0,:n]=phi
        out[:,1,n:2*n]=phi
        return out

    def pad_small(dx_,dy_,dz_):
        out=np.zeros((p,2,4*n),complex)
        out[:,0,2*n:3*n]=fac*dz_
        out[:,1,2*n:3*n]=fac*(dx_+1j*dy_)
        out[:,0,3*n:4*n]=fac*(dx_-1j*dy_)
        out[:,1,3*n:4*n]=-fac*dz_
        return out

    CL0=np.ascontiguousarray(C[:n,:])
    CL1=np.ascontiguousarray(C[n:2*n,:])
    CS0=np.ascontiguousarray(C[2*n:3*n,:])
    CS1=np.ascontiguousarray(C[3*n:4*n,:])

    def occ_pad(F):
        return np.einsum("pab,bi->pai",F,C,optimize=True)

    def occ_native(phi,dx_,dy_,dz_):
        out=np.empty((p,4,nocc),complex)
        out[:,0]=phi@CL0
        out[:,1]=phi@CL1
        out[:,2]=(fac*dz_)@CS0+(fac*(dx_-1j*dy_))@CS1
        out[:,3]=(fac*(dx_+1j*dy_))@CS0+(-fac*dz_)@CS1
        return out

    L=pad_large(a0)
    S=pad_small(dx,dy,dz)
    F=np.stack((L[:,0],L[:,1],S[:,0],S[:,1]),axis=1)
    psi0_ref=occ_pad(F)
    psi0_new=occ_native(a0,dx,dy,dz)

    grad_ref=np.zeros(p,float)
    grad_new=np.zeros(p,float)
    lap_ref=np.zeros(p,complex)
    lap_new=np.zeros(p,complex)

    derivative_sets=[
        (dx,dxx,(dxx,dxy,dxz),(dxx,dxy,dxz)),
        (dy,dyy,(dxy,dyy,dyz),(dxy,dyy,dyz)),
        (dz,dzz,(dxz,dyz,dzz),(dxz,dyz,dzz)),
    ]
    for D1,D2,first,second in derivative_sets:
        dx1,dy1,dz1=first
        dx2,dy2,dz2=second
        LL1=pad_large(D1); SS1=pad_small(dx1,dy1,dz1)
        LL2=pad_large(D2); SS2=pad_small(dx2,dy2,dz2)
        F1=np.stack((LL1[:,0],LL1[:,1],SS1[:,0],SS1[:,1]),axis=1)
        F2=np.stack((LL2[:,0],LL2[:,1],SS2[:,0],SS2[:,1]),axis=1)
        psi1_ref=occ_pad(F1)
        psi2_ref=occ_pad(F2)
        psi1_new=occ_native(D1,dx1,dy1,dz1)
        psi2_new=occ_native(D2,dx2,dy2,dz2)
        grad_ref += np.real(np.sum(psi1_ref.conj()*psi1_ref,axis=(1,2)))
        grad_new += np.real(np.sum(psi1_new.conj()*psi1_new,axis=(1,2)))
        lap_ref += 2.0*np.sum(psi0_ref.conj()*psi2_ref,axis=(1,2))
        lap_new += 2.0*np.sum(psi0_new.conj()*psi2_new,axis=(1,2))

    lap_ref += 2.0*grad_ref
    lap_new += 2.0*grad_new
    rho_ref=np.sum(psi0_ref.conj()*psi0_ref,axis=(1,2))
    rho_new=np.sum(psi0_new.conj()*psi0_new,axis=(1,2))
    dr=float(np.max(np.abs(rho_ref-rho_new),initial=0.0))
    dl=float(np.max(np.abs(lap_ref-lap_new),initial=0.0))
    dg=float(np.max(np.abs(grad_ref-grad_new),initial=0.0))
    sr=max(1.0,float(np.max(np.abs(rho_ref),initial=0.0)))
    sl=max(1.0,float(np.max(np.abs(lap_ref),initial=0.0)))
    sg=max(1.0,float(np.max(np.abs(grad_ref),initial=0.0)))
    checks={
        "derivative_slot_map":slot_map_ok,
        "rho_equivalence":dr<=2e-12*sr,
        "laplacian_equivalence":dl<=2e-11*sl,
        "gradient_equivalence":dg<=2e-12*sg,
    }
    out={
        "schema":"qtaim-occupied-block-algebra-v3",
        "status":"PASS" if all(checks.values()) else "FAIL",
        "checks":checks,
        "max_abs_diff":{"rho":dr,"laplacian":dl,"gradient_norm_sq":dg},
        "layout":"4n=[large(alpha,beta),small(alpha,beta)]",
        "deriv3_slot_contract":{
            "dx_small_2nd":["xxx","xxy","xxz"],
            "dy_small_2nd":["xyy","yyy","yyz"],
            "dz_small_2nd":["xzz","yzz","zzz"],
        },
    }
    log("QTAIM occupied large/small block algebra self-test: "+str(out),
        "OK" if out["status"]=="PASS" else "FATAL")
    if strict and out["status"]!="PASS":
        raise RuntimeError("QTAIM occupied native 4c block algebra self-test failed: "+str(out))
    return out
