# CATRINA engine, part p22_published_grid_based_qtaim_basin: Published grid-based QTAIM basin assignment (Rodriguez et al., 2009)
# Executed by catrina/engine/core.py into the namespace of catrina.engine.core (original lines 18709-18952 of the single-file engine); not a module of its own. Edit it as part of core.
from __future__ import annotations

# -----------------------------------------------------------------------------
# Published grid-based QTAIM basin assignment (Rodriguez et al., 2009)
# -----------------------------------------------------------------------------

def _qtaim_extended_grid_spec(mol, level: int):
    """Return the explicit atom-grid specification for native/extended levels.

    PySCF's public ``Grids.level`` table is indexed only over its native levels
    0..9.  The published QTAIM convergence controller may deliberately continue
    beyond level 9, so levels > 9 are implemented through PySCF's documented
    ``atom_grid=(n_rad,n_ang)`` interface rather than by passing an invalid
    level into ``gen_grid._default_rad``.

    Virtual levels are part of this QTAIM workflow and are NOT claimed to be
    PySCF's native level numbers.  They are deterministic denser quadratures
    built from the same radial integration machinery and supported Lebedev grids.
    """
    level = int(level)
    if level <= 9:
        return {
            "native_level": level,
            "virtual_level": False,
            "atom_grid": None,
            "radial_points": None,
            "angular_points": None,
        }

    # Controlled extended ladder.  Native PySCF level 9 is 200 radial x 1454
    # angular points for H in the current table.  Level 10 therefore changes
    # ONLY the radial resolution (250 x 1454).  Level 11 then changes both
    # radial and angular resolution (300 x 1730).  This separation is deliberate:
    # it lets convergence diagnostics distinguish radial from angular quadrature
    # effects instead of introducing two discretization changes simultaneously.
    extended = {
        10: (
            int(DEFAULTS["grid_extended_level10_radial_points"]),
            int(DEFAULTS["grid_extended_level10_angular_points"]),
        ),
        11: (
            int(DEFAULTS["grid_extended_level11_radial_points"]),
            int(DEFAULTS["grid_extended_level11_angular_points"]),
        ),
    }
    if level not in extended:
        raise ValueError(
            f"Unsupported QTAIM extended grid level {level}; "
            f"available virtual levels={sorted(extended)}"
        )
    n_rad, n_ang = extended[level]
    return {
        "native_level": 9,
        "virtual_level": True,
        "atom_grid": (int(n_rad), int(n_ang)),
        "radial_points": int(n_rad),
        "angular_points": int(n_ang),
    }


def _qtaim_grid_cache_identity(mol, args, spec, requested_level):
    """Deterministic identity for a same-level grid materialization cache."""
    payload={
        "script_version":SCRIPT_VERSION,
        "pyscf_version":getattr(pyscf,"__version__","unknown"),
        "requested_level":int(requested_level),
        "native_level":int(spec["native_level"]),
        "virtual_level":bool(spec["virtual_level"]),
        "radial_points":spec.get("radial_points"),
        "angular_points":spec.get("angular_points"),
        "symmetry":False,
        "prune":None,
        "symbols":[str(mol.atom_pure_symbol(A)) for A in range(int(mol.natm))],
        "coords":np.asarray(mol.atom_coords(),float).round(14).tolist(),
        "grid_generator":"PySCF dft.gen_grid.Grids",
    }
    raw=json.dumps(payload,sort_keys=True,separators=(",",":"),default=str).encode()
    return hashlib.sha256(raw).hexdigest(),payload

def _qtaim_cached_grid_load(path_data, path_meta, identity):
    """Load a cached quadrature grid after identity and SHA-256 checks."""
    if not (path_data.exists() and path_meta.exists()):
        return None
    try:
        meta=json.loads(path_meta.read_text(encoding="utf-8"))
        if meta.get("schema")!="qtaim-grid-level-cache-v1" or meta.get("identity_hash")!=identity:
            return None
        stored_sha=meta.get("file_sha256")
        if stored_sha and sha256_file(path_data)!=stored_sha:
            return None
        with np.load(path_data,allow_pickle=False) as z:
            coords=np.asarray(z["coords"],float); weights=np.asarray(z["weights"],float)
        if coords.ndim!=2 or coords.shape[1]!=3 or len(coords)!=len(weights):
            return None
        if not np.all(np.isfinite(coords)) or not np.all(np.isfinite(weights)):
            return None
        return coords,weights,dict(meta.get("grid_meta",{}))
    except Exception:
        return None

def _qtaim_cached_grid_save(path_data, path_meta, identity, payload, coords, weights, grid_meta):
    """Atomically save a quadrature grid and its identity record."""
    path_data.parent.mkdir(parents=True,exist_ok=True)
    tmp=path_data.with_name(path_data.name+f".tmp.{os.getpid()}")
    with tmp.open("wb") as fh:
        np.savez_compressed(fh,coords=np.asarray(coords,float),weights=np.asarray(weights,float))
        fh.flush(); os.fsync(fh.fileno())
    os.replace(tmp,path_data)
    meta={"schema":"qtaim-grid-level-cache-v1","identity_hash":identity,
          "identity":payload,"grid_meta":grid_meta,
          "file_sha256":sha256_file(path_data),"size_bytes":int(path_data.stat().st_size)}
    write_json(path_meta,meta)
    return meta

def _build_published_qtaim_grid(mol, args, level: Optional[int] = None):
    """Build a reproducible atom-centered quadrature grid.

    This grid is a volume quadrature only.  It does NOT define basin membership.
    Every retained point is assigned to a nuclear/non-nuclear attractor by
    steepest-density-ascent tracing, following the published grid-based QTAIM
    strategy of Rodriguez et al. (Chem. Phys. Lett. 472 (2009) 149-152).

    PySCF's atom-centered quadrature is used as a numerical integration grid;
    no Becke/fuzzy partition is used as a basin assignment rule.

    Native PySCF levels 0..9 are passed through unchanged.  QTAIM convergence
    levels 10..11 use the documented PySCF ``atom_grid`` override because PySCF's
    native ``Grids.level`` table stops at 9.  The resulting metadata explicitly
    records both the requested QTAIM level and the underlying native/custom grid.
    """
    requested_level = int(DEFAULTS["grid_level"] if level is None else level)
    spec = _qtaim_extended_grid_spec(mol, requested_level)
    if bool(getattr(args,"qtaim_grid_level_cache",True)):
        root=Path(getattr(args,"_qtaim_state_dir",getattr(args,"artifacts_dir",".")))/"grid_cache"
        identity,identity_payload=_qtaim_grid_cache_identity(mol,args,spec,requested_level)
        data_path=root/f"grid_level_{requested_level}_{identity[:12]}.npz"
        meta_path=root/f"grid_level_{requested_level}_{identity[:12]}.json"
        cached=_qtaim_cached_grid_load(data_path,meta_path,identity)
        if cached is not None:
            coords,weights,grid_meta=cached
            # Re-run the same finite/weight safety checks used for a freshly built grid.
            wmin=float(np.min(weights)); wmax=float(np.max(weights)); wsum=float(np.sum(weights))
            neg_mask=weights < 0.0; nneg=int(np.count_nonzero(neg_mask))
            neg_abs=float(np.max(np.abs(weights[neg_mask]))) if nneg else 0.0
            neg_rel=neg_abs/max(abs(wmax),1.0)
            wt=float(getattr(args,"grid_negative_weight_tol",1e-13))
            if nneg and neg_rel>wt:
                cached=None
            elif not np.isfinite(wsum) or wsum<=0.0:
                cached=None
            else:
                grid_meta=dict(grid_meta); grid_meta["cache_hit"]=True; grid_meta["cache_path"]=str(data_path)
                args._qtaim_grid_cache_runtime={"level":int(requested_level),"hit":True,"path":str(data_path)}
                return coords,weights,grid_meta
    grids = dft.gen_grid.Grids(getattr(mol,"_base",mol))
    grids.level = int(spec["native_level"])
    if spec["virtual_level"]:
        grids.atom_grid = {
            "default": (
                int(spec["radial_points"]),
                int(spec["angular_points"]),
            )
        }
    # We do not use symmetry reduction here: all quadrature points are retained
    # explicitly so that the basin assignment is independent of symmetry handling.
    grids.symmetry = False
    grids.prune = None
    grids.build(with_non0tab=False)
    coords = np.asarray(grids.coords, dtype=float)
    weights = np.asarray(grids.weights, dtype=float)
    if coords.ndim != 2 or coords.shape[1] != 3 or len(coords) != len(weights):
        raise RuntimeError(
            f"Published QTAIM grid construction returned incompatible shapes "
            f"coords={coords.shape}, weights={weights.shape}"
        )
    if len(coords) == 0 or np.any(~np.isfinite(coords)) or np.any(~np.isfinite(weights)):
        raise RuntimeError("Published QTAIM grid contains no valid finite points")
    wmin=float(np.min(weights))
    wmax=float(np.max(weights))
    wsum=float(np.sum(weights))
    neg_mask=weights < 0.0
    nneg=int(np.count_nonzero(neg_mask))
    neg_min_abs=float(np.max(np.abs(weights[neg_mask]))) if nneg else 0.0
    neg_rel=neg_min_abs/max(abs(wmax),1.0)
    # Do not silently clip meaningful negative weights.  Allow only numerical
    # round-off at a scale negligible relative to the largest quadrature weight.
    weight_roundoff_tol=float(getattr(args,"grid_negative_weight_tol",1e-13))
    if nneg and neg_rel > weight_roundoff_tol:
        raise RuntimeError(
            "Published QTAIM grid contains materially negative quadrature weights: "
            f"n_negative={nneg}, min_weight={wmin:.6e}, max_weight={wmax:.6e}, "
            f"max_negative_abs={neg_min_abs:.6e}, relative={neg_rel:.6e}. "
            "This is not safe to clip automatically; inspect the grid construction."
        )
    if nneg:
        weights=weights.copy()
        weights[neg_mask]=0.0
        wsum=float(np.sum(weights))
    if not np.isfinite(wsum) or wsum <= 0.0:
        raise RuntimeError(f"Published QTAIM grid has invalid total quadrature weight: {wsum}")
    grid_meta = {
        "level": int(requested_level),
        "requested_qtaim_level": int(requested_level),
        "native_pyscf_level": int(spec["native_level"]),
        "virtual_level": bool(spec["virtual_level"]),
        "atom_grid_radial_points": spec["radial_points"],
        "atom_grid_angular_points": spec["angular_points"],
        "extended_refinement_axis": (
            "radial_only" if requested_level == 10 else
            "radial_plus_angular" if requested_level == 11 else
            "native"
        ),
        "points": int(len(coords)),
        "weight_sum": wsum,
        "min_weight": float(np.min(weights)),
        "max_weight": float(np.max(weights)),
        "raw_min_weight": wmin,
        "raw_max_weight": wmax,
        "raw_weight_sum": float(np.sum(np.asarray(grids.weights,dtype=float))),
        "negative_weight_count": nneg,
        "negative_weight_max_abs": neg_min_abs,
        "negative_weight_relative_to_max": neg_rel,
        "negative_weights_clipped_as_roundoff": bool(nneg),
        "negative_weight_tolerance": weight_roundoff_tol,
        "symmetry": False,
        "prune": None,
        "cache_hit": False,
    }
    if bool(getattr(args,"qtaim_grid_level_cache",True)):
        try:
            root=Path(getattr(args,"_qtaim_state_dir",getattr(args,"artifacts_dir",".")))/"grid_cache"
            identity,identity_payload=_qtaim_grid_cache_identity(mol,args,spec,requested_level)
            meta=_qtaim_cached_grid_save(
                root/f"grid_level_{requested_level}_{identity[:12]}.npz",
                root/f"grid_level_{requested_level}_{identity[:12]}.json",
                identity,identity_payload,coords,weights,grid_meta
            )
            grid_meta["cache_path"]=str(root/f"grid_level_{requested_level}_{identity[:12]}.npz")
            grid_meta["cache_hit"]=False
            args._qtaim_grid_cache_runtime={"level":int(requested_level),"hit":False,"path":grid_meta["cache_path"],"sha256":meta.get("file_sha256")}
        except Exception as exc:
            grid_meta["cache_write_error"]=f"{type(exc).__name__}: {exc}"
            args._qtaim_grid_cache_runtime={"level":int(requested_level),"hit":False,"write_error":grid_meta["cache_write_error"]}
    return coords, weights, grid_meta
