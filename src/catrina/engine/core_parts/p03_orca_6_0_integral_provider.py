# CATRINA engine, part p03_orca_6_0_integral_provider: ORCA 6.0 integral provider / persistent cache
# Executed by catrina/engine/core.py into the namespace of catrina.engine.core (original lines 2244-2712 of the single-file engine); not a module of its own. Edit it as part of core.
from __future__ import annotations

# -----------------------------------------------------------------------------
# ORCA 6.0 integral provider / persistent cache
# -----------------------------------------------------------------------------

@dataclass
class ORCAIntegralStore:
    """Persistent ORCA integral inventory.

    The store is deliberately representation-aware.  A conventional Coulomb ERI,
    an RI 3-index factorization, an MO tensor, and an X2C 1e matrix are never
    conflated.  The cache is content-addressed by the GBW/configuration hashes.
    """
    schema: str
    source_gbw: str
    source_gbw_sha256: str
    orca_executable: str
    orca_version: str
    config_sha256: str
    source_method: str
    integral_mode: str
    cache_path: str
    datasets: Dict[str, str]
    metadata: Dict[str, Any]
    available: bool = True

    def manifest(self) -> dict:
        """Description of the cached ORCA integrals (source, configuration, datasets)."""
        return {
            "schema": self.schema,
            "source_gbw": self.source_gbw,
            "source_gbw_sha256": self.source_gbw_sha256,
            "orca_executable": self.orca_executable,
            "orca_version": self.orca_version,
            "config_sha256": self.config_sha256,
            "source_method": self.source_method,
            "integral_mode": self.integral_mode,
            "cache_path": self.cache_path,
            "datasets": dict(self.datasets),
            "metadata": dict(self.metadata),
            "available": bool(self.available),
        }

    def has(self, name: str) -> bool:
        """True if the cache contains dataset ``name`` (e.g. 'S', 'T', 'rel_H')."""
        return name in self.datasets

    def load(self, name: str) -> np.ndarray:
        """Read dataset ``name`` from the HDF5 integral cache as a numpy array."""
        if not self.has(name):
            raise KeyError(name)
        if h5py is None:
            raise RuntimeError("h5py is required to read the ORCA integral cache")
        with h5py.File(self.cache_path, "r") as h5:
            return np.asarray(h5[self.datasets[name]][...])


def _orca_integral_profile(source_method: str, mode: str = "auto",
                           thresh: float = 1e-12, nonredundant: bool = False,
                           need_correlation: bool = False) -> dict:
    """Build the *minimal* ORCA 6.0 export profile required by this workflow.

    ORCA 6.0 treats the 2e export family, non-redundant transforms and full
    transformations as separate requests.  In production we deliberately omit
    those keys when they are not requested rather than writing explicit ``false``
    values.  This prevents older/buggy utility builds from entering an implicit
    4-index/full-transformation path.  We also omit HMO: the workflow already
    imports the MO coefficients and does not need ORCA to perform an additional
    one-electron AO->MO transformation.

    ``OrbWin`` is never fabricated.  If a real orbital window is required later,
    it must be supplied from validated MO metadata.
    """
    rel = str(source_method).upper() in {"ZORA", "DKH", "DKH2", "X2C", "IORA", "IORAMM"}
    # ORCA 6.0 documents X2C as SF-X2C-1e; the exported rel H is scalar-relativistic.
    mode = str(mode).lower()
    if mode not in {"auto", "ao", "ri", "mo", "none"}:
        raise ValueError(f"Unsupported orca_integral_mode={mode}")
    if mode == "auto":
        mode = "ao" if need_correlation else "none"

    # Keep the 1e profile minimal: H,S,T,V are sufficient for the current
    # transfer/audit path. MOCoefficients carries the orbital information.
    cfg = {
        "MOCoefficients": True,
        "Basisset": True,
        "1elIntegrals": ["H", "S", "T", "V"],
        "JSONFormats": ["json", "bson"],
    }
    if rel:
        cfg["1elIntegralsRel"] = ["H", "S", "T", "V"]

    # 2e requests are opt-in. Do not emit any 2e/FullTrafo/OrbWin keys in the
    # no-2e profile; this is the critical guard against the observed ORCA 6.0
    # SIGSEGV while entering the full transformation code path.
    if mode == "ao":
        cfg["2elIntegrals"] = ["AO_PQRS"]
    elif mode == "ri":
        cfg["2elIntegrals"] = ["RI_IJV", "RI_IAV", "RI_ABV"]
        cfg["Vaux"] = True
        cfg["AuxBasisType"] = "AuxC"
    elif mode == "mo":
        cfg["2elIntegrals"] = ["MO_IJKL", "MO_IJKA", "MO_IJAB", "MO_IABC", "MO_ABCD"]

    if mode != "none":
        # Thresh controls printed/exported integral sparsity only; keep it out of
        # a pure-1e request because it is meaningful exclusively for 2e export.
        cfg["Thresh"] = float(thresh)
        if nonredundant:
            if mode == "ri":
                cfg["2elNonRedRIIntegrals"] = True
            else:
                cfg["2elNonRedIntegrals"] = True
    return cfg


def _orca_config_signature(cfg: dict) -> str:
    """SHA-256 of the canonical JSON of an orca_2json export configuration."""
    blob = json.dumps(cfg, sort_keys=True, separators=(",", ":"), default=str).encode()
    return hashlib.sha256(blob).hexdigest()


def _orca_config_cache_path(artifacts: Path, gbw: Path, cfg: dict) -> Path:
    """Path of the HDF5 integral cache for a given .gbw and export configuration."""
    sig = _orca_config_signature(cfg)[:16]
    return artifacts / f"orca_integrals_{gbw.stem}_{sig}.h5"


def _orca_integral_candidates(merged: dict) -> List[Tuple[str, Any]]:
    """Locate two-electron/RI integral blocks in an orca_2json export (if exported)."""
    targets = (
        "AO_PQRS", "AO_PRQS", "MO_IJKL", "MO_IJKA", "MO_IJAB", "MO_IABC",
        "MO_ABCD", "MO_IKJL", "MO_IKJA", "MO_IAJB", "MO_IBAC", "MO_ACBD",
        "MO_PQRS", "MO_PRQS", "RI_IJV", "RI_IAV", "RI_ABV", "RI_IJKL",
        "RI_IJKA", "RI_IJAB", "RI_IABC", "RI_ABCD", "Vaux"
    )
    return recursive_find(merged, targets)


def _find_named_matrix(merged: dict, names: Sequence[str], prefer_rel: bool = False) -> Optional[np.ndarray]:
    """Find a matrix while making the NR/relativistic choice explicit.

    ORCA 6.0 can export both ``1elIntegrals`` and ``1elIntegralsRel`` in the
    same JSON document.  A lexical/path-order tie is scientifically unsafe, so
    the caller's preference is enforced numerically: relativistic paths win when
    ``prefer_rel=True`` and nonrelativistic paths win otherwise.
    """
    hits = recursive_find(merged, names)
    ranked = []
    for path, val in hits:
        arr = as_matrix(val)
        if arr is None:
            continue
        pnorm = normalize_key(path)
        rel = any(tok in pnorm for tok in (
            "relativistic", "1elintegralsrel", "relintegrals", "x2c"
        ))
        nonrel = any(tok in pnorm for tok in (
            "1elintegrals", "nonrel", "nonrelativistic"
        ))
        # Explicit representation tags dominate lexical order. Untagged objects
        # are neutral and are used only when no explicit representation exists.
        score = 1 if rel and not nonrel else (-1 if nonrel and not rel else 0)
        ranked.append((score, path, arr))
    if not ranked:
        return None
    if prefer_rel:
        ranked.sort(key=lambda x: (-x[0], x[1]))
    else:
        ranked.sort(key=lambda x: (x[0], x[1]))
    return np.asarray(ranked[0][2])


def _coerce_integral_payload(value: Any) -> Optional[np.ndarray]:
    """Best-effort decoder for ORCA JSON numeric tensor payloads."""
    if isinstance(value, np.ndarray):
        arr = np.asarray(value)
        return arr if np.issubdtype(arr.dtype, np.number) else None
    if isinstance(value, dict):
        for key in ("Values", "Matrix", "Data", "Array", "elements", "values"):
            if key in value:
                out = _coerce_integral_payload(value[key])
                if out is not None:
                    return out
        # Some ORCA payloads attach dimensions/indices next to a flat value list.
        for key in ("Values", "Data", "Array", "elements", "values"):
            if key in value and isinstance(value[key], list):
                try:
                    arr = np.asarray(value[key], dtype=float)
                    if arr.size:
                        return arr
                except Exception:
                    pass
        return None
    if isinstance(value, list):
        try:
            arr = np.asarray(value)
            if np.issubdtype(arr.dtype, np.number):
                return arr
        except Exception:
            return None
    return None


def _serialize_orca_integrals(merged: dict, cache_path: Path, manifest: dict) -> ORCAIntegralStore:
    """Copy the integral matrices of an orca_2json export into an HDF5 cache.

    One-electron matrices (S, T, V, H; non-relativistic and relativistic) and any
    exported two-electron/RI blocks are written with SHA-256 integrity records; the file
    is written to a temporary name and renamed atomically.
    """
    if h5py is None:
        raise RuntimeError("h5py is required for the ORCA integral cache")
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_path.with_suffix(cache_path.suffix + ".tmp")
    datasets = {}
    objects = _orca_integral_candidates(merged)
    # Keep first exact hit for each named representation.
    by_name = {}
    for path, value in objects:
        key = str(path).split(".")[-1]
        by_name.setdefault(key, value)
    # Scalar/1e matrices.
    matrix_names = {
        "H_NR": ("H-Matrix", "HMatrix"),
        "S": ("S-Matrix", "SMatrix", "OverlapMatrix"),
        "T": ("T-Matrix", "TMatrix"),
        "V": ("V-Matrix", "VMatrix"),
        "HMO": ("HMO-Matrix", "HMOMatrix"),
        "F": ("F-Matrix", "FMatrix"),
        "J": ("J-Matrix", "JMatrix"),
        "K": ("K-Matrix", "KMatrix"),
    }
    with h5py.File(tmp, "w") as h5:
        h5.attrs["schema"] = ORCA_INTEGRAL_CACHE_SCHEMA
        for key, names in matrix_names.items():
            arr = _find_named_matrix(merged, names, prefer_rel=False)
            if arr is None:
                continue
            ds = f"one_e/{key}"
            h5.create_dataset(ds, data=np.asarray(arr), compression="lzf")
            datasets[key] = ds
        # Relativistic one-electron matrices use separate names in ORCA JSON.
        for key in ("H", "S", "T", "V", "HMO"):
            arr = _find_named_matrix(merged, (f"{key}-Matrix", f"{key}Matrix", key), prefer_rel=True)
            if arr is not None:
                ds = f"one_e_rel/{key}"
                h5.create_dataset(ds, data=np.asarray(arr), compression="lzf")
                datasets[f"rel_{key}"] = ds
        # Exact/RI/MO tensors. The JSON itself is retained as the ultimate source;
        # HDF5 stores the decoded arrays so downstream runs do not parse JSON again.
        wanted = set([
            "AO_PQRS", "AO_PRQS", "MO_IJKL", "MO_IJKA", "MO_IJAB", "MO_IABC", "MO_ABCD",
            "MO_IKJL", "MO_IKJA", "MO_IAJB", "MO_IBAC", "MO_ACBD", "MO_PQRS", "MO_PRQS",
            "RI_IJV", "RI_IAV", "RI_ABV", "RI_IJKL", "RI_IJKA", "RI_IJAB", "RI_IABC", "RI_ABCD",
            "RI_IKJL", "RI_IKJA", "RI_IAJB", "RI_IBAC", "RI_ACBD", "Vaux"
        ])
        for key, val in by_name.items():
            if key not in wanted:
                continue
            arr = _coerce_integral_payload(val)
            if arr is None:
                continue
            grp = "aux" if key == "Vaux" else "two_e"
            ds = f"{grp}/{key}"
            arr = np.asarray(arr)
            if arr.ndim == 0:
                h5.create_dataset(ds, data=arr)
            else:
                # LZF avoids CPU-heavy gzip for massive tensors; HDF5 chunking is automatic.
                h5.create_dataset(ds, data=arr, compression="lzf", chunks=True)
            datasets[key] = ds
        # Store dataset integrity metadata inside the HDF5 file.
        dataset_meta = {}
        for name, ds_path in datasets.items():
            ds = h5[ds_path]
            arr = np.asarray(ds[...])
            dataset_meta[name] = {
                "path": ds_path,
                "shape": list(arr.shape),
                "dtype": str(arr.dtype),
                "sha256": hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest(),
            }
        manifest["dataset_integrity"] = dataset_meta
        # Store the scientific/configuration manifest inside the HDF5 file.
        meta_grp = h5.create_group("metadata")
        for k, v in manifest.items():
            if isinstance(v, (dict, list, tuple)):
                meta_grp.attrs[k] = json.dumps(v, sort_keys=True, default=str)
            elif v is not None:
                meta_grp.attrs[k] = v
        h5.flush()
    tmp.replace(cache_path)
    return ORCAIntegralStore(
        schema=ORCA_INTEGRAL_CACHE_SCHEMA,
        source_gbw=str(manifest["source_gbw"]),
        source_gbw_sha256=str(manifest["source_gbw_sha256"]),
        orca_executable=str(manifest["orca_executable"]),
        orca_version=str(manifest.get("orca_version", "unknown")),
        config_sha256=str(manifest["config_sha256"]),
        source_method=str(manifest["source_method"]),
        integral_mode=str(manifest["integral_mode"]),
        cache_path=str(cache_path),
        datasets=datasets,
        metadata=manifest,
    )


def _load_integral_cache_manifest(cache_path: Path) -> Optional[dict]:
    """Read the manifest of an existing HDF5 integral cache (None if absent/incompatible)."""
    if h5py is None or not cache_path.exists():
        return None
    try:
        with h5py.File(cache_path, "r") as h5:
            schema = str(h5.attrs.get("schema", ""))
            if schema != ORCA_INTEGRAL_CACHE_SCHEMA:
                return None
            out = {"schema": schema}
            meta = h5.get("metadata")
            if meta is not None:
                for k, v in meta.attrs.items():
                    try:
                        if isinstance(v, bytes):
                            v = v.decode()
                        if isinstance(v, str):
                            with contextlib.suppress(Exception):
                                v = json.loads(v)
                        out[k] = v
                    except Exception:
                        out[k] = str(v)
            return out
    except Exception:
        return None


def _verify_orca_integral_cache(cache_path: Path, manifest: dict) -> Tuple[bool, dict]:
    """Verify the HDF5 cache against its stored dataset checksums and metadata."""
    report={"status":"PASS","cache":str(cache_path),"checked":0,"failures":[]}
    if h5py is None:
        return False,{"status":"UNAVAILABLE","reason":"h5py unavailable"}
    integrity=manifest.get("dataset_integrity",{})
    try:
        with h5py.File(cache_path,"r") as h5:
            for name,meta in integrity.items():
                path=meta.get("path")
                if path not in h5:
                    report["failures"].append(f"missing:{path}")
                    continue
                ds=h5[path]
                arr=np.asarray(ds[...])
                report["checked"]+=1
                sha=hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()
                if sha != meta.get("sha256"):
                    report["failures"].append(f"sha256:{name}")
                if list(arr.shape) != list(meta.get("shape",list(arr.shape))):
                    report["failures"].append(f"shape:{name}")
                if str(arr.dtype) != str(meta.get("dtype",str(arr.dtype))):
                    report["failures"].append(f"dtype:{name}")
        report["status"]="PASS" if not report["failures"] else "FAIL"
        return report["status"]=="PASS",report
    except Exception as exc:
        report["status"]="FAIL"; report["error"]=f"{type(exc).__name__}: {exc}"
        return False,report


def build_orca_integral_store(merged: dict, gbw: Path, artifacts: Path,
                              executable: str, orca_version: str,
                              source_method: str, cfg: dict, args,
                              generated_json: Optional[Path]) -> ORCAIntegralStore:
    """Create or reuse the HDF5 cache of the ORCA integrals of this .gbw.

    The cache is reused when its manifest matches the source .gbw hash and the export
    configuration; otherwise it is rebuilt from the orca_2json export.
    """
    cfg_sha = _orca_config_signature(cfg)
    cache_path = _orca_config_cache_path(artifacts, gbw, cfg)
    src_sha = sha256_file(gbw)
    manifest = {
        "schema": ORCA_INTEGRAL_MANIFEST_SCHEMA,
        "source_gbw": str(gbw),
        "source_gbw_sha256": src_sha,
        "orca_executable": str(executable),
        "orca_version": str(orca_version),
        "config_sha256": cfg_sha,
        "config": cfg,
        "source_method": str(source_method),
        "integral_mode": str(args.orca_integral_mode),
        "generated_json": str(generated_json) if generated_json else None,
        "generated_json_sha256": sha256_file(generated_json) if generated_json and generated_json.exists() else None,
        "cache_created_utc": datetime.now(timezone.utc).isoformat(),
    }
    cached = _load_integral_cache_manifest(cache_path) if not getattr(args, "orca_integral_rebuild", False) else None
    if cached and str(cached.get("source_gbw_sha256")) == src_sha and str(cached.get("config_sha256")) == cfg_sha:
        ok_cache, cache_qc = _verify_orca_integral_cache(cache_path, cached)
        write_json(artifacts/"orca_integral_cache_audit.json", cache_qc)
        if ok_cache:
            with h5py.File(cache_path, "r") as h5:
                datasets = {}
                def visit(name, obj):
                    if isinstance(obj, h5py.Dataset):
                        leaf = name.split("/")[-1]
                        datasets.setdefault(leaf, name)
                h5.visititems(visit)
            return ORCAIntegralStore(ORCA_INTEGRAL_CACHE_SCHEMA, str(gbw), src_sha, str(executable), str(orca_version), cfg_sha,
                                     str(source_method), str(args.orca_integral_mode), str(cache_path), datasets, cached)
        log(f"ORCA integral cache failed integrity verification; rebuilding: {cache_qc}","WARN")
    store = _serialize_orca_integrals(merged, cache_path, manifest)
    write_json(artifacts/"orca_integral_manifest.json", store.manifest())
    return store


def _map_ao_4index_to_pyscf(eri_orca: np.ndarray, M: np.ndarray) -> np.ndarray:
    """Map ORCA AO tensor to the PySCF AO order using the already-audited AO map."""
    eri = np.asarray(eri_orca)
    if eri.ndim != 4:
        raise ValueError(f"Expected rank-4 AO ERI, got shape={eri.shape}")
    M = np.asarray(M)
    if M.ndim != 2 or M.shape[0] != eri.shape[0] or M.shape[1] != eri.shape[0]:
        raise ValueError(f"AO map shape {M.shape} incompatible with ERI {eri.shape}")
    # ORCA order -> PySCF order: g_py[a,b,c,d] = M[a,p] M[b,q] M[c,r] M[d,s] g_orca[p,q,r,s]
    tmp = np.einsum("ap,pqrs->aqrs", M, eri, optimize=True)
    tmp = np.einsum("bq,aqrs->abrs", M, tmp, optimize=True)
    tmp = np.einsum("cr,abrs->abcs", M, tmp, optimize=True)
    out = np.einsum("ds,abcs->abcd", M, tmp, optimize=True)
    return out


def orca_integral_store_summary(store: Optional[ORCAIntegralStore]) -> dict:
    """Manifest of the integral store, or a NOT_AVAILABLE record."""
    if store is None:
        return {"status": "NOT_AVAILABLE"}
    return store.manifest()

def _orca_export_requirements(cfg: dict) -> dict:
    """Summarize scientific data that must be present before reusing JSON."""
    req = {
        "mocoefficients": bool(cfg.get("MOCoefficients", False)),
        "basis": bool(cfg.get("Basisset", cfg.get("BasisSet", False))),
        "rel_1e": list(cfg.get("1elIntegralsRel", [])),
        "nr_1e": list(cfg.get("1elIntegrals", [])),
        "eri_2e": list(cfg.get("2elIntegrals", [])),
    }
    return req


def _orca_json_has_requested_export(data: dict, cfg: dict) -> Tuple[bool, dict]:
    """Check whether a pre-existing ORCA JSON satisfies the active profile."""
    reasons=[]
    mol=data.get("Molecule", {}) if isinstance(data, dict) else {}
    if cfg.get("MOCoefficients", False) and not isinstance(mol.get("MolecularOrbitals"), dict):
        reasons.append("MolecularOrbitals missing")
    if cfg.get("Basisset", cfg.get("BasisSet", False)):
        atoms=mol.get("Atoms", [])
        if not atoms or not all(isinstance(a, dict) and a.get("Basis") for a in atoms):
            reasons.append("atom-aligned Basis records missing")
    for key in cfg.get("1elIntegrals", []):
        if key in {"H","S","T","V","HMO"} and _find_named_matrix(data,(f"{key}-Matrix",f"{key}Matrix",key),prefer_rel=False) is None:
            reasons.append(f"nonrelativistic 1e {key} missing")
    for key in cfg.get("1elIntegralsRel", []):
        if key in {"H","S","T","V","HMO"} and _find_named_matrix(data,(f"{key}-Matrix",f"{key}Matrix",key),prefer_rel=True) is None:
            reasons.append(f"relativistic 1e {key} missing")
    requested_2e=set(cfg.get("2elIntegrals", []))
    if requested_2e:
        present={str(path).split(".")[-1] for path,_ in _orca_integral_candidates(data)}
        for key in requested_2e:
            if key not in present:
                reasons.append(f"2e {key} missing")
    ok=not reasons
    return ok,{"PASS":ok,"reasons":reasons,"requirements":_orca_export_requirements(cfg)}
