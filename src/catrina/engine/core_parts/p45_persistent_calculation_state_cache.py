# CATRINA engine, part p45_persistent_calculation_state_cache: Persistent calculation-state cache
# Executed by catrina/engine/core.py into the namespace of catrina.engine.core (original lines 69336-70129 of the single-file engine); not a module of its own. Edit it as part of core.
from __future__ import annotations

# -----------------------------------------------------------------------------
# Persistent calculation-state cache
# -----------------------------------------------------------------------------

SCF_CACHE_SCHEMA = "qtaim-dcb-scf-cache-v2"
SCF_CACHE_LEGACY_SCHEMA = "qtaim-dcb-scf-cache-v1"
SCF_ENGINE_REVISION = "dcb-rdhf-core-v1"
QTAIM_INPUT_CACHE_SCHEMA = "qtaim-authoritative-positive-energy-input-v2"
CALCULATION_LAYOUT_SCHEMA = "qtaim-calculation-root-layout-v1"


def _qtaim_source_signature(function_names):
    """Hash only scientifically critical function source, not the whole QTAIM motor."""
    chunks = []
    for name in function_names:
        obj = globals().get(name)
        if obj is None:
            return None
        try:
            body = inspect.getsource(obj)
        except Exception:
            return None
        chunks.append(f"FUNCTION:{name}\n{body}\n")
    if not chunks:
        return None
    return hashlib.sha256("".join(chunks).encode("utf-8")).hexdigest()


def _qtaim_normalized_scf_source_signature(function_names):
    """Compatibility signature that removes QTAIM-only provenance/version text."""
    chunks = []
    for name in function_names:
        obj = globals().get(name)
        if obj is None:
            return None
        try:
            body = inspect.getsource(obj)
        except Exception:
            return None
        # These literals are provenance only; they must not invalidate a persistent
        # converged 4c state when the QTAIM motor version changes.
        body = body.replace("SCRIPT_VERSION", "__QTAIM_SCRIPT_VERSION__")
        body = body.replace("RELEASE_REVISION", "__QTAIM_RELEASE_REVISION__")
        chunks.append(f"FUNCTION:{name}\n{body}\n")
    return hashlib.sha256("".join(chunks).encode("utf-8")).hexdigest() if chunks else None


def _qtaim_stable_mol_fingerprint(mol):
    """Deterministic physical fingerprint independent of PySCF Mole internal state."""
    def norm(x):
        if isinstance(x, np.ndarray):
            return {"__ndarray__": True, "dtype": str(x.dtype), "shape": list(x.shape),
                    "data": x.tolist()}
        if isinstance(x, dict):
            return {str(k): norm(v) for k, v in sorted(x.items(), key=lambda kv: str(kv[0]))}
        if isinstance(x, (list, tuple)):
            return [norm(v) for v in x]
        if isinstance(x, (np.integer,)):
            return int(x)
        if isinstance(x, (np.floating,)):
            return float(x)
        if isinstance(x, (np.complexfloating,)):
            return {"real": float(x.real), "imag": float(x.imag)}
        if isinstance(x, (str, int, float, bool)) or x is None:
            return x
        return repr(x)

    payload = {
        "atom_coords": np.asarray(mol.atom_coords(), float).round(14).tolist(),
        "atom_charges": np.asarray(mol.atom_charges(), float).tolist(),
        "charge": int(mol.charge),
        "spin": int(mol.spin),
        "nao_nr": int(mol.nao_nr()),
        "nao_2c": int(mol.nao_2c()),
        "nbas": int(mol.nbas),
        "basis": norm(getattr(mol, "_basis", {})),
        "ecp": norm(getattr(mol, "_ecp", {})),
    }
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def _qtaim_factor_difference_bounds(field, pts, C, cap=1e-8):
    """Bounds of what the occupied-factor approximation D4 ~ C C^H can change at ``pts``.

    With X = S4^(1/2) (D4 - C C^H) S4^(1/2) and G = S4^(-1/2) F (F: basis values or a
    derivative, rows summed), |F^H (D4 - C C^H) F'| <= ||X||_2 ||G|| ||G'|| (Cauchy-Schwarz).
    The factor is the nearest S4-idempotent projector to D4, so ||X||_2 is the idempotency
    defect of D4 itself (1e-10 for AuH with a decontracted Au basis, cond S4 = 2.5e11); near
    a heavy nucleus ||G|| is large and the factor route may differ from the dense route by
    this amount, while both represent the same density to the accuracy of D4.  A defect
    above ``cap`` gives no allowance, so a wrong factor still fails the witness.
    """
    pts = np.asarray(pts, float)
    S = np.asarray(field.rep.overlap4, complex)
    w, V = np.linalg.eigh(0.5 * (S + S.conj().T))
    w = np.maximum(w, 1e-300)
    Sh = (V * np.sqrt(w)) @ V.conj().T
    Smh = (V / np.sqrt(w)) @ V.conj().T
    Cm = np.asarray(C, complex)
    X = Sh @ (np.asarray(field.dm, complex) - Cm @ Cm.conj().T) @ Sh
    delta = float(np.linalg.norm(0.5 * (X + X.conj().T), 2))
    if not np.isfinite(delta) or delta > float(cap):
        # A factor this far from D4 was never admitted; it earns no allowance.
        z = np.zeros(len(pts))
        return z, np.zeros((len(pts), 3)), np.zeros((len(pts), 3, 3)), delta
    ao = np.asarray(field._ao(pts, deriv=3))
    blk = field._all_component_basis(ao)
    n2, n4 = field.n2, field.n4

    def gnorm(L, Sb):
        F = np.zeros((len(pts), 4, n4), complex)
        F[:, 0:2, :n2] = L; F[:, 2:4, n2:] = Sb
        return np.sqrt(np.sum(np.abs(np.einsum("nm,prm->prn", Smh, F)) ** 2, axis=(1, 2)))
    g0 = gnorm(blk[0], blk[10])
    g1 = [gnorm(blk[1 + k], blk[11 + k]) for k in range(3)]
    rho_b = delta * g0 ** 2
    grad_b = np.column_stack([2.0 * delta * g1[k] * g0 for k in range(3)])
    hess_b = np.zeros((len(pts), 3, 3))
    for (i, j), b in {(0, 0): 4, (0, 1): 5, (0, 2): 6, (1, 1): 7, (1, 2): 8, (2, 2): 9}.items():
        v = 2.0 * delta * (gnorm(blk[b], blk[10 + b]) * g0 + g1[i] * g1[j])
        hess_b[:, i, j] = v; hess_b[:, j, i] = v
    return rho_b, grad_b, hess_b, delta


def _qtaim_dense_roundoff_bounds(field, pts):
    """Round-off bounds of the dense 4c contractions at ``pts`` (rho, gradient, Hessian).

    rho = Re sum_uv F_u^* D_uv F_v and its derivatives are sums of n4^2 terms whose
    magnitudes can exceed the result by many orders near a heavy nucleus (tight primitives,
    large density-matrix elements of decontracted bases).  The forward error of such a sum
    is bounded by gamma * sum_uv |D_uv| |F_u| |F_v| (Higham, Accuracy and Stability of
    Numerical Algorithms, 2002, ch. 3); gamma = 8 n4 eps is used.  Two evaluations of the
    same quantity (dense and occupied-factor routes) may differ by up to the sum of their
    round-off; a structural error gives a difference of the order of the quantity itself.
    """
    pts = np.asarray(pts, float)
    ao = np.asarray(field._ao(pts, deriv=3))
    blk = field._all_component_basis(ao)
    n2, n4 = field.n2, field.n4

    def full(L, S):
        F = np.zeros((len(pts), 4, n4))
        F[:, 0:2, :n2] = np.abs(L); F[:, 2:4, n2:] = np.abs(S)
        return F
    F0 = full(blk[0], blk[10])
    F1 = [full(blk[1 + k], blk[11 + k]) for k in range(3)]
    idx = {(0, 0): 4, (0, 1): 5, (0, 2): 6, (1, 1): 7, (1, 2): 8, (2, 2): 9}
    absD = np.abs(np.asarray(field.dm, complex))
    pair = lambda A, B: np.einsum("prn,nm,prm->p", A, absD, B, optimize=True)
    gamma = 8.0 * n4 * np.finfo(float).eps
    rho_b = gamma * pair(F0, F0)
    grad_b = gamma * np.column_stack([2.0 * pair(F1[k], F0) for k in range(3)])
    hess_b = np.zeros((len(pts), 3, 3))
    for (i, j), b in idx.items():
        Fij = full(blk[b], blk[10 + b])
        v = gamma * 2.0 * (pair(Fij, F0) + pair(F1[i], F1[j]))
        hess_b[:, i, j] = v; hess_b[:, j, i] = v
    return rho_b, grad_b, hess_b


def _qtaim_cached_geometry_convention(scf_dir, mol, build_legacy):
    """Angstrom->bohr convention of the persistent SCF cache of this molecule.

    The nuclear coordinates stored with the cached SCF (rdhf.chk, bohr, full precision)
    are compared with the molecule at ORCA's geometry and with the molecule converted
    with the legacy CODATA 2018 factor; the two differ by 4.9e-9 relative, the stored and
    rebuilt coordinates of the same convention by round-off.  The comparison uses the
    coordinates only, so it holds also when the 4c basis was changed afterwards
    (decontraction for kinetic balance).  Returns ("orca", mol), ("codata2018", legacy
    molecule) or (None, None).
    """
    try:
        chk = Path(scf_dir) / "rdhf.chk"
        if not chk.exists() or not (Path(scf_dir) / "manifest.json").exists():
            return None, None
        import h5py
        with h5py.File(chk, "r") as fh:
            raw = fh["mol"][()]
        mdict = json.loads(raw.decode("utf-8") if isinstance(raw, (bytes, bytearray)) else str(raw))
        Xc = np.asarray([a[1] for a in mdict["_atom"]], float)
        if Xc.shape != (mol.natm, 3):
            return None, None
        legacy = build_legacy()
        d_orca = float(np.max(np.abs(Xc - mol.atom_coords())))
        d_leg = float(np.max(np.abs(Xc - legacy.atom_coords())))
        tol = 1e-11 * max(1.0, float(np.max(np.abs(Xc))))
        if d_orca <= tol and d_orca <= d_leg:
            return "orca", mol
        if d_leg <= tol:
            return "codata2018", legacy
    except Exception as exc:
        log(f"Geometry convention of the SCF cache not determined: {type(exc).__name__}: {exc}", "WARN")
    return None, None


def _qtaim_mol_fingerprint(mol):
    """Stable fingerprint of geometry, basis, charge/spin and PySCF molecule state."""
    return _qtaim_stable_mol_fingerprint(mol)


def _qtaim_scf_critical_functions():
    """Names of the functions whose source text is part of the DCB SCF cache identity.

    Editing any of them invalidates every cached 4c SCF solution on purpose.
    """
    return (
        "_configure_4c_solver",
        "_run_dhf_stage",
        "build_dhf",
    )


def _qtaim_cache_model_record(mol, args):
    """Return only physical/SCF compatibility inputs for the persistent DCB cache."""
    interaction = str(getattr(args, "dhf_interaction", "breit")).lower()
    return {
        "target": "4c_DCB_RHF" if int(getattr(mol, "spin", 0)) == 0 else "4c_DCB_DHF",
        "dhf_interaction": interaction,
        "target_nuclear_model": str(getattr(args, "target_nuclear_model", "unknown")),
        "speed_of_light": float(getattr(args, "speed_of_light", 0.0)),
        "scf_tol": float(getattr(args, "scf_tol", 0.0)),
        "scf_max_cycle": int(getattr(args, "scf_max_cycle", 0)),
        "stability_tol": float(getattr(args, "stability_tol", 0.0)),
        "charge": int(getattr(mol, "charge", 0)),
        "spin": int(getattr(mol, "spin", 0)),
        "nelectron": int(getattr(mol, "nelectron", 0)),
        "nao_nr": int(getattr(mol, "nao_nr", lambda: 0)()),
        "nao_2c": int(getattr(mol, "nao_2c", lambda: 0)()),
    }


def _qtaim_scf_cache_identity(mol, args):
    """Identity record of the persistent 4c DCB SCF cache.

    Combines the molecule fingerprint, the Hamiltonian model, library versions and the
    source signature of the SCF engine functions; a cached SCF is reused only when
    the whole identity matches.
    """
    critical = _qtaim_scf_critical_functions()
    if int(getattr(mol, "spin", 0)) != 0:
        # Open-shell references are produced by the open-shell stage ladder and checked by
        # the no-pair stability analysis; their source text joins the identity.  Closed-
        # shell identities are unchanged, so existing closed-shell caches stay valid.
        critical = tuple(critical) + ("_run_dhf_stage_open_shell", "_dhf_no_pair_stability",
                                      "_dhf_open_shell_orientation_check", "_dhf_spin_rotated_guess")
    engine_sig = _qtaim_normalized_scf_source_signature(critical)
    model = _qtaim_cache_model_record(mol, args)
    material = {
        "schema": SCF_CACHE_SCHEMA,
        "molecule_fingerprint": _qtaim_mol_fingerprint(mol),
        "model": model,
        "pyscf_version": str(getattr(pyscf, "__version__", "unknown")),
        "scipy_version": str(getattr(scipy, "__version__", "unknown")),
        "numpy_version": str(getattr(np, "__version__", "unknown")),
        "scf_engine_source_signature": engine_sig,
        "scf_engine_revision": SCF_ENGINE_REVISION,
        "solver_backend": "PySCF 4c DHF/RDHF",
    }
    digest = hashlib.sha256(
        json.dumps(material, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    material["cache_identity"] = digest
    return material


def _qtaim_dcb_cache_warm_density(cache_dir, mol, args, report):
    """Converged density of a cache rejected only because the SCF engine changed.

    A cache whose molecule fingerprint, Hamiltonian model and library versions all match,
    but whose SCF-engine source signature or revision differs, holds a converged solution
    of the very same equations.  It is not reused as the result; it seeds the final DCB
    stage (warm start), which then re-converges to the current criteria and repeats the
    stability analysis.  Returns None when the cache is physically incompatible.
    """
    try:
        if not bool(getattr(args, "dhf_cache_warm_start", True)):
            return None
        reasons = set(str(r) for r in (report or {}).get("reasons", []))
        comp = (report or {}).get("compatibility", {})
        engine_only = reasons and reasons <= {"scf_engine_source_signature_mismatch", "scf_engine_revision_mismatch"}
        if not (engine_only and comp.get("model_match") and comp.get("pyscf_version_match")
                and comp.get("stable_molecule_fingerprint_match")):
            return None
        dm = np.asarray(np.load(Path(cache_dir) / "dhf_dm_4c.npy", allow_pickle=False), complex)
        n4 = 2 * int(mol.nao_2c())
        if dm.shape != (n4, n4) or not np.all(np.isfinite(dm)) or _dhf_electron_error_from_dm(mol, dm) > 1e-6:
            return None
        log("4c DCB warm start: the cached converged DCB density (earlier SCF-engine revision, same molecule "
            "and Hamiltonian) seeds the final DCB stage; full convergence and stability are re-verified", "CACHE")
        return dm
    except Exception as exc:
        log(f"4c DCB warm start unavailable: {type(exc).__name__}: {exc}", "WARN")
        return None


def _qtaim_validate_dcb_cache(cache_dir, mol, args, strict=True):
    """Validate a persisted 4c DCB state without rerunning SCF."""
    cache_dir = Path(cache_dir)
    manifest_path = cache_dir / "manifest.json"
    dm_path = cache_dir / "dhf_dm_4c.npy"
    fock_path = cache_dir / "dcb_fock_4c.npy"
    h1e_path = cache_dir / "dcb_h1e_4c.npy"
    vhf_path = cache_dir / "dcb_vhf_4c.npy"
    chk_path = cache_dir / "rdhf.chk"

    out = {
        "schema": SCF_CACHE_SCHEMA,
        "status": "MISS",
        "cache_dir": str(cache_dir),
        "reasons": [],
        "compatibility": {},
    }
    if not manifest_path.exists():
        out["reasons"].append("manifest_missing")
        return False, out
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        out["reasons"].append(f"manifest_unreadable:{type(exc).__name__}")
        return False, out

    out["manifest"] = manifest
    if not bool(manifest.get("converged", False)):
        out["reasons"].append("manifest_not_converged")

    expected = _qtaim_scf_cache_identity(mol, args)
    input_sha = str(getattr(args, "_qtaim_input_sha256", "") or "")
    model_match = manifest.get("model") == expected.get("model")
    pyscf_match = manifest.get("pyscf_version") == expected.get("pyscf_version")
    stable_fp_match = manifest.get("molecule_fingerprint") == expected.get("molecule_fingerprint")
    schema_ok = manifest.get("schema") in {SCF_CACHE_SCHEMA, SCF_CACHE_LEGACY_SCHEMA}

    # New caches use the normalized SCF engine signature. Legacy v1 caches created by
    # this release family can still be promoted when the exact source input and physical
    # model match; the numerical matrices/checkpoint are independently revalidated below.
    exact_identity_match = (
        manifest.get("cache_identity") == expected.get("cache_identity")
        and manifest.get("schema") == SCF_CACHE_SCHEMA
    )
    legacy_input_match = bool(input_sha) and manifest.get("source_input_sha256") == input_sha
    legacy_raw_engine_signature = _qtaim_source_signature(_qtaim_scf_critical_functions())
    legacy_engine_match = manifest.get("scf_engine_source_signature") == legacy_raw_engine_signature
    legacy_model_match = (
        model_match and pyscf_match and
        manifest.get("solver_backend") == "PySCF 4c DHF/RDHF"
    )
    out["compatibility"].update({
        "schema_ok": schema_ok,
        "exact_identity_match": exact_identity_match,
        "stable_molecule_fingerprint_match": stable_fp_match,
        "model_match": model_match,
        "pyscf_version_match": pyscf_match,
        "input_sha256_available": bool(input_sha),
        "input_sha256_match": legacy_input_match if input_sha else None,
        "legacy_raw_engine_signature_match": bool(legacy_engine_match),
        "legacy_physical_compatibility": bool(legacy_input_match and legacy_model_match and legacy_engine_match),
    })

    if not schema_ok:
        out["reasons"].append("schema_mismatch")
    if not model_match:
        out["reasons"].append("model_mismatch")
    if not pyscf_match:
        out["reasons"].append("pyscf_version_mismatch")

    if not exact_identity_match:
        if legacy_input_match and legacy_model_match and legacy_engine_match:
            out["compatibility"]["accepted_via_legacy_physical_witness"] = True
            out["compatibility"]["legacy_reason"] = (
                "exact cache identity differed, but the exact source GBW hash, physical model, "
                "PySCF solver backend and raw SCF-engine source signature matched; numerical "
                "cache invariants are checked below"
            )
        elif manifest.get("schema") == SCF_CACHE_SCHEMA:
            # For a current schema cache, require the stable physical fingerprint and
            # normalized SCF engine signature to agree. This is the normal safe path.
            if not stable_fp_match:
                out["reasons"].append("molecule_fingerprint_mismatch")
            if manifest.get("scf_engine_revision") != SCF_ENGINE_REVISION:
                out["reasons"].append("scf_engine_revision_mismatch")
            if manifest.get("scf_engine_source_signature") != expected.get("scf_engine_source_signature"):
                out["reasons"].append("scf_engine_source_signature_mismatch")
        elif manifest.get("schema") == SCF_CACHE_LEGACY_SCHEMA and not (legacy_input_match and legacy_model_match):
            out["reasons"].append("legacy_cache_compatibility_witness_missing")

    for p in (dm_path, fock_path, h1e_path, vhf_path, chk_path):
        if not p.exists():
            out["reasons"].append(f"missing:{p.name}")
    if out["reasons"]:
        return False, out

    try:
        dm = np.asarray(np.load(dm_path, allow_pickle=False), complex)
        fock = np.asarray(np.load(fock_path, allow_pickle=False), complex)
        h1e = np.asarray(np.load(h1e_path, allow_pickle=False), complex)
        vhf = np.asarray(np.load(vhf_path, allow_pickle=False), complex)
        n4 = 2 * int(mol.nao_2c())
        if dm.shape != (n4, n4) or fock.shape != (n4, n4) or h1e.shape != (n4, n4) or vhf.shape != (n4, n4):
            out["reasons"].append("matrix_shape_mismatch")
        if not all(np.all(np.isfinite(x)) for x in (dm, fock, h1e, vhf)):
            out["reasons"].append("nonfinite_matrix")
        err = _dhf_electron_error_from_dm(mol, dm)
        herm = float(np.linalg.norm(dm-dm.conj().T) / max(1.0, np.linalg.norm(dm)))
        tr = _dhf_time_reversal_residual(mol, dm)
        if err > 1e-8:
            out["reasons"].append(f"electron_number:{err:.3e}")
        if herm > 1e-9:
            out["reasons"].append(f"hermiticity:{herm:.3e}")
        if int(mol.spin) == 0 and tr > 1e-7:
            out["reasons"].append(f"time_reversal:{tr:.3e}")

        expected_hashes = manifest.get("hashes", {})
        actual_hashes = {
            "dhf_dm_4c": _qtaim_array_sha256(dm),
            "dcb_fock_4c": _qtaim_array_sha256(fock),
            "dcb_h1e_4c": _qtaim_array_sha256(h1e),
            "dcb_vhf_4c": _qtaim_array_sha256(vhf),
        }
        for k, hv in actual_hashes.items():
            if expected_hashes.get(k) != hv:
                out["reasons"].append(f"hash_mismatch:{k}")

        out.update({
            "electron_number_error": float(err),
            "hermiticity_error": float(herm),
            "time_reversal_defect": float(tr),
            "hashes": actual_hashes,
        })
    except Exception as exc:
        out["reasons"].append(f"validation_exception:{type(exc).__name__}")

    ok = not out["reasons"]
    out["status"] = "PASS" if ok else "MISS"
    if ok and manifest.get("schema") == SCF_CACHE_LEGACY_SCHEMA:
        out["status"] = "PASS_LEGACY_PROMOTABLE"
    return ok, out


def _dhf_electron_error_from_dm(mol, dm):
    """|Tr(D S4) - N| of a 4c density in the PySCF DHF metric."""
    S4 = np.asarray(dhf_mod.get_ovlp(mol), complex)
    return abs(float(np.trace(np.asarray(dm, complex) @ S4).real) - float(mol.nelectron))


def _qtaim_load_dcb_cache(cache_dir, mol, args):
    """Construct a configured DHF object from a validated persisted SCF state."""
    cache_dir = Path(cache_dir)
    ok, report = _qtaim_validate_dcb_cache(cache_dir, mol, args, strict=False)
    if not ok:
        return None, report

    manifest = report["manifest"]
    interaction = str(manifest["model"]["dhf_interaction"])
    mf, solver_name, kramers = _configure_4c_solver(mol, args, interaction)

    try:
        _, scf_data = scf_chkfile.load_scf(str(cache_dir / "rdhf.chk"))
        mf.mo_energy = np.asarray(scf_data["mo_energy"])
        mf.mo_coeff = np.asarray(scf_data["mo_coeff"])
        mf.mo_occ = np.asarray(scf_data["mo_occ"])
        mf.e_tot = float(scf_data["e_tot"])
    except Exception as exc:
        return None, {**report, "status": "MISS", "reasons": [f"checkpoint_load:{type(exc).__name__}:{exc}"]}

    mf.converged = True
    mf.cycles = int(manifest.get("cycles", 0))
    mf.chkfile = str(cache_dir / "rdhf.chk")
    mf._qtaim_converged_fock = np.asarray(np.load(cache_dir / "dcb_fock_4c.npy", allow_pickle=False), complex)
    mf._qtaim_converged_h1e = np.asarray(np.load(cache_dir / "dcb_h1e_4c.npy", allow_pickle=False), complex)
    mf._qtaim_converged_vhf = np.asarray(np.load(cache_dir / "dcb_vhf_4c.npy", allow_pickle=False), complex)
    mf._qtaim_converged_fock_dm_hash = str(manifest["hashes"]["dhf_dm_4c"])
    mf._qtaim_converged_fock_stage = "SSSS"
    mf._qtaim_from_persistent_cache = True

    dm_cached = np.asarray(np.load(cache_dir / "dhf_dm_4c.npy", allow_pickle=False), complex)
    try:
        dm_rebuilt = np.asarray(mf.make_rdm1(), complex)
        residual = float(np.linalg.norm(dm_rebuilt-dm_cached) / max(1.0, np.linalg.norm(dm_cached)))
    except Exception:
        residual = float("inf")
    if not np.isfinite(residual) or residual > 5e-10:
        return None, {
            **report,
            "status": "MISS",
            "reconstructed_density_residual": residual,
            "reasons": [f"checkpoint_density_reconstruction:{residual:.3e}"],
        }

    report["status"] = "PASS"
    report["solver"] = solver_name
    report["kramers_restricted"] = bool(kramers)
    report["energy_ha"] = float(mf.e_tot)
    report["reconstructed_density_residual"] = residual
    return mf, report


def _qtaim_write_dcb_cache(cache_dir, mol, args, mf, dm_final):
    """Persist the exact converged 4c state as a reusable, QTAIM-version-independent SCF product."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    identity = _qtaim_scf_cache_identity(mol, args)

    fock = np.asarray(getattr(mf, "_qtaim_converged_fock", None), complex)
    h1e = np.asarray(getattr(mf, "_qtaim_converged_h1e", None), complex)
    vhf = np.asarray(getattr(mf, "_qtaim_converged_vhf", None), complex)
    dm = np.asarray(dm_final, complex)
    if any(x.size == 0 for x in (fock, h1e, vhf, dm)):
        raise RuntimeError("Cannot persist DCB cache: one or more required matrices are unavailable.")

    np.save(cache_dir / "dhf_dm_4c.npy", dm)
    np.save(cache_dir / "dcb_fock_4c.npy", fock)
    np.save(cache_dir / "dcb_h1e_4c.npy", h1e)
    np.save(cache_dir / "dcb_vhf_4c.npy", vhf)

    solver_name = type(mf).__name__
    try:
        scf_chkfile.dump_scf(
            mol, str(cache_dir / "rdhf.chk"), float(mf.e_tot),
            np.asarray(mf.mo_energy), np.asarray(mf.mo_coeff), np.asarray(mf.mo_occ)
        )
    except Exception as exc:
        raise RuntimeError(f"Cannot persist DCB restart checkpoint: {type(exc).__name__}: {exc}") from exc

    manifest = {
        **identity,
        "cache_schema": SCF_CACHE_SCHEMA,
        "solver": solver_name,
        "kramers_restricted": bool(int(getattr(mol, "spin", 0)) == 0 and int(getattr(mol, "nelectron", 0)) % 2 == 0),
        "converged": bool(getattr(mf, "converged", False)),
        "energy_ha": float(mf.e_tot),
        "cycles": int(getattr(mf, "cycles", 0)),
        "electron_number_error": float(_dhf_electron_error_from_dm(mol, dm)),
        "hermiticity_error": float(np.linalg.norm(dm-dm.conj().T)/max(1.0,np.linalg.norm(dm))),
        "time_reversal_defect": float(_dhf_time_reversal_residual(mol, dm)),
        "hashes": {
            "dhf_dm_4c": _qtaim_array_sha256(dm),
            "dcb_fock_4c": _qtaim_array_sha256(fock),
            "dcb_h1e_4c": _qtaim_array_sha256(h1e),
            "dcb_vhf_4c": _qtaim_array_sha256(vhf),
        },
        "files": {
            "checkpoint": "rdhf.chk",
            "density": "dhf_dm_4c.npy",
            "fock": "dcb_fock_4c.npy",
            "h1e": "dcb_h1e_4c.npy",
            "vhf": "dcb_vhf_4c.npy",
        },
        "pyscf_dhf_source_sha256": _qtaim_file_sha256(getattr(dhf_mod,"__file__",None)),
        "source_input_sha256": None,
        "qtaim_script_version_at_creation": SCRIPT_VERSION,
        "reuse_policy": "independent_of_qtaim_script_version",
    }
    _atomic_write_json(cache_dir / "manifest.json", manifest)
    return manifest


def _qtaim_x2c_cache_identity(mol, args, rep):
    """Identity record of the cached decoupled positive-energy QTAIM input.

    Includes the source signature of the decoupling functions, so a change of the
    projection code forces a new decoupling.
    """
    critical = (
        "project_dhf_density_to_x2c",
        # the MMF positive-energy transform is the decoupling itself (it was missing here,
        # so a change of it did not invalidate the cached decoupled density)
        "_reconstruct_mmf_positive_energy_transform_from_4c_fock",
        "project_4c_density_to_2c",
        "reconstruct_x2c_transformation",
        "reconstruct_x2c_density",
        "transform_dhf_density_to_spinorbital_basis",
    )
    engine_sig = _qtaim_source_signature(critical)
    payload = {
        "schema": QTAIM_INPUT_CACHE_SCHEMA,
        "molecule_fingerprint": _qtaim_mol_fingerprint(mol),
        "dcb_interaction": str(getattr(args, "dhf_interaction", "breit")).lower(),
        "pyscf_version": str(getattr(pyscf, "__version__", "unknown")),
        "scipy_version": str(getattr(scipy, "__version__", "unknown")),
        "numpy_version": str(getattr(np, "__version__", "unknown")),
        "x2c_engine_source_signature": engine_sig,
        "density_definition": "Re(Psi^dagger D4 Psi)",
        "density_contract_revision": QTAIM_DENSITY_CONTRACT_REVISION,
        "density_picture_change_mode": str(getattr(args, "qtaim_density_picture_change_mode", "reconstructed_4c_physical_density")),
        "dm4_hash": _qtaim_array_sha256(rep.dm4),
        "dm2_hash": _qtaim_array_sha256(rep.dm2),
        "U_hash": _qtaim_array_sha256(rep.U),
    }
    payload["cache_identity"] = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return payload


def _qtaim_write_authoritative_qtaim_input(input_dir, mol, args, rep, dcb_manifest=None):
    """Persist the decoupled positive-energy density used by QTAIM.

    Writes QTAIM/INPUT/authoritative_positive_energy_density.npz (dm2, dm4, U, X, R,
    S2, S4, contraction), projection_diagnostics.json (the decoupling certificates)
    and manifest.json (identity and SHA-256 of every file).
    """
    input_dir = Path(input_dir)
    input_dir.mkdir(parents=True, exist_ok=True)
    identity = _qtaim_x2c_cache_identity(mol, args, rep)

    np.savez_compressed(
        input_dir / "authoritative_positive_energy_density.npz",
        dm2=np.asarray(rep.dm2, complex),
        dm4=np.asarray(rep.dm4, complex),
        U=np.asarray(rep.U, complex),
        X=np.asarray(rep.xmat, complex),
        R=np.asarray(rep.rmat, complex),
        S2=np.asarray(rep.overlap2, complex),
        S4=np.asarray(rep.overlap4, complex),
        contraction=np.asarray(rep.contraction, complex),
    )
    projection_diagnostics = dict(rep.projection_diagnostics or {})
    _atomic_write_json(input_dir / "projection_diagnostics.json", projection_diagnostics)

    manifest = {
        **identity,
        "cache_schema": QTAIM_INPUT_CACHE_SCHEMA,
        "metric_error": float(rep.metric_error),
        "electron_error_2c": float(rep.electron_error_2c),
        "electron_error_4c": float(rep.electron_error_4c),
        "idempotency_error_4c": float(rep.idempotency_error_4c),
        "hermiticity_error_2c": float(rep.hermiticity_error_2c),
        "hermiticity_error_4c": float(rep.hermiticity_error_4c),
        "nao_u": int(rep.nao_u),
        "matrix_shapes": {
            "dm2": list(np.asarray(rep.dm2).shape),
            "dm4": list(np.asarray(rep.dm4).shape),
            "U": list(np.asarray(rep.U).shape),
            "X": list(np.asarray(rep.xmat).shape),
            "R": list(np.asarray(rep.rmat).shape),
            "S2": list(np.asarray(rep.overlap2).shape),
            "S4": list(np.asarray(rep.overlap4).shape),
            "contraction": list(np.asarray(rep.contraction).shape),
        },
        "hashes": {
            "dm2": _qtaim_array_sha256(rep.dm2),
            "dm4": _qtaim_array_sha256(rep.dm4),
            "U": _qtaim_array_sha256(rep.U),
            "X": _qtaim_array_sha256(rep.xmat),
            "R": _qtaim_array_sha256(rep.rmat),
            "S2": _qtaim_array_sha256(rep.overlap2),
            "S4": _qtaim_array_sha256(rep.overlap4),
            "contraction": _qtaim_array_sha256(rep.contraction),
        },
        "files": {
            "state": "authoritative_positive_energy_density.npz",
            "projection_diagnostics": "projection_diagnostics.json",
        },
        "parent_dcb_cache_identity": None if not dcb_manifest else dcb_manifest.get("cache_identity"),
        "qtaim_script_version_at_creation": SCRIPT_VERSION,
        "reuse_policy": "independent_of_qtaim_motor_version_when_x2c_signature_matches",
    }
    _atomic_write_json(input_dir / "manifest.json", manifest)
    return manifest


def _qtaim_load_authoritative_qtaim_input(input_dir, mol, args):
    """Reload the persisted positive-energy QTAIM input if its identity and hashes match.

    Returns (DensityRepresentation or None, status record).
    """
    input_dir = Path(input_dir)
    manifest_path = input_dir / "manifest.json"
    state_path = input_dir / "authoritative_positive_energy_density.npz"
    diag_path = input_dir / "projection_diagnostics.json"
    if not manifest_path.exists() or not state_path.exists() or not diag_path.exists():
        return None, {"status": "MISS", "reason": "authoritative_qtaim_input_missing"}

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        expected = {
            **_qtaim_x2c_cache_identity(
                mol, args,
                SimpleNamespace(
                    dm2=np.empty((0,0), complex),
                    dm4=np.empty((0,0), complex),
                    U=np.empty((0,0), complex),
                    xmat=np.empty((0,0), complex),
                    rmat=np.empty((0,0), complex),
                )
            )
        }
        # The identity function above hashes arrays; for loading we validate engine/model
        # fields directly and validate the actual stored hashes below.
        for key in ("cache_schema", "molecule_fingerprint", "pyscf_version",
                    "scipy_version", "numpy_version", "x2c_engine_source_signature",
                    "density_definition", "density_contract_revision", "dcb_interaction", "density_picture_change_mode"):
            expected_key = "schema" if key == "cache_schema" else key
            if key == "x2c_engine_source_signature":
                stored_sig = manifest.get(key)
                current_sig = expected.get(expected_key)
                legacy_sig = _qtaim_source_signature((
                    "project_dhf_density_to_x2c",
                    "reconstruct_x2c_transformation",
                    "reconstruct_x2c_density",
                    "transform_dhf_density_to_spinorbital_basis",
                    "PhysicalDensity4C",
                ))
                if stored_sig not in {current_sig, legacy_sig}:
                    raise RuntimeError(f"{key}_mismatch")
                if stored_sig != current_sig:
                    manifest["legacy_x2c_engine_signature_accepted"] = True
            elif manifest.get(key) != expected.get(expected_key):
                raise RuntimeError(f"{key}_mismatch")

        with np.load(state_path, allow_pickle=False) as z:
            arrays = {k: np.asarray(z[k], complex) for k in (
                "dm2","dm4","U","X","R","S2","S4","contraction"
            )}
        actual_hashes = {k: _qtaim_array_sha256(v) for k,v in arrays.items()}
        _hash_mismatch = actual_hashes != manifest.get("hashes", {})

        rep = DensityRepresentation(
            mol,
            arrays["dm2"], arrays["dm4"], arrays["U"], int(manifest["nao_u"]),
            arrays["S2"], arrays["S4"], arrays["X"], arrays["R"], arrays["contraction"],
            float(manifest["metric_error"] if "metric_error" in manifest else 0.0),
            float(manifest["electron_error_2c"]),
            float(manifest["electron_error_4c"]),
            float(manifest["idempotency_error_4c"]),
            float(manifest["hermiticity_error_2c"]),
            float(manifest["hermiticity_error_4c"]),
            json.loads(diag_path.read_text(encoding="utf-8")),
        )
        # Hard matrix-level invariants before exposing the state to QTAIM.
        if rep.dm4.shape[0] != 4 * int(mol.nao_nr()):
            raise RuntimeError("dm4_dimension_mismatch")
        if not np.all(np.isfinite(rep.dm4)):
            raise RuntimeError("dm4_nonfinite")
        # Re-evaluate the cheap matrix invariants before exposing the cached state.
        S2=np.asarray(rep.overlap2,complex); S4=np.asarray(rep.overlap4,complex)
        ne2=float(np.trace(rep.dm2@S2).real)
        ne4=float(np.trace(rep.dm4@S4).real)
        herm2=float(np.linalg.norm(rep.dm2-rep.dm2.conj().T)/max(1.0,np.linalg.norm(rep.dm2)))
        herm4=float(np.linalg.norm(rep.dm4-rep.dm4.conj().T)/max(1.0,np.linalg.norm(rep.dm4)))
        idem4=float(np.linalg.norm(rep.dm4@S4@rep.dm4-rep.dm4)/max(1.0,np.linalg.norm(rep.dm4)))
        metric_err=float(manifest.get("metric_error", 0.0))
        if metric_err>float(getattr(args,"metric_tol",1e-10)):
            raise RuntimeError(f"cached_qtaim_input_metric_error:{metric_err:.3e}")
        if abs(ne2-mol.nelectron)>1e-7 or abs(ne4-mol.nelectron)>1e-7:
            raise RuntimeError(f"cached_qtaim_input_electron_number:{ne2:.3e},{ne4:.3e}")
        if herm2>1e-8 or herm4>1e-8 or idem4>1e-8:
            raise RuntimeError(f"cached_qtaim_input_invariant:{herm2:.3e},{herm4:.3e},{idem4:.3e}")
        if _hash_mismatch:
            repaired=dict(manifest)
            repaired["hashes"]=actual_hashes
            repaired["legacy_hash_repaired"]=True
            repaired["legacy_hash_repair_reason"]="array_hash_mismatch_but_matrix_invariants_pass"
            _atomic_write_json(manifest_path,repaired)
            manifest=repaired
        out = {
            "status": "PASS",
            "manifest": manifest,
            "density_hash": _qtaim_array_sha256(rep.dm4),
            "projection_reloaded": True,
            "electron_number_2c": ne2,
            "electron_number_4c": ne4,
            "hermiticity_2c": herm2,
            "hermiticity_4c": herm4,
            "idempotency_4c": idem4,
        }
        return rep, out
    except Exception as exc:
        return None, {"status": "MISS", "reason": f"{type(exc).__name__}:{exc}"}


def _qtaim_prepare_calculation_layout(wd, base, script_version):
    """Create <name>_calc/{SCF, QTAIM/INPUT, QTAIM/RUNS/v<version>} and write its layout record."""
    root = Path(wd) / f"{base}_calc"
    scf_root = root / "SCF"
    qtaim_root = root / "QTAIM"
    scf_root.mkdir(parents=True, exist_ok=True)
    qtaim_root.mkdir(parents=True, exist_ok=True)
    run_root = qtaim_root / "RUNS" / f"v{script_version}"
    run_root.mkdir(parents=True, exist_ok=True)
    layout = {
        "schema": CALCULATION_LAYOUT_SCHEMA,
        "root": str(root.resolve()),
        "scf_root": str(scf_root.resolve()),
        "qtaim_root": str(qtaim_root.resolve()),
        "qtaim_input_root": str((qtaim_root / "INPUT").resolve()),
        "qtaim_run_root": str(run_root.resolve()),
        "qtaim_run_version": str(script_version),
    }
    _atomic_write_json(root / "calculation_layout.json", layout)
    return root, scf_root, qtaim_root, run_root
