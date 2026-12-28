# CATRINA engine, part p04_orca_extraction: ORCA extraction
# Executed by catrina/engine/core.py into the namespace of catrina.engine.core (original lines 2713-3373 of the single-file engine); not a module of its own. Edit it as part of core.
from __future__ import annotations

# -----------------------------------------------------------------------------
# ORCA extraction
# -----------------------------------------------------------------------------

def locate_orca_2json() -> List[str]:
    """Locate ORCA 6.x orca_2json candidates deterministically.

    Search order: ``ORCA_2JSON`` (explicit file), the PATH, the folder of the ``orca`` executable on
    the PATH, the ORCA folder of the CATRINA settings, ``ORCA_ROOT``/``ORCA_DIR``/``ORCA_PATH``, then the usual installation folders
    (``~/orca*``, ``~/*/orca*``, ``/opt/orca*``, ``/usr/local/orca*``).  When none is found the engine
    reads the .gbw file natively (``catrina.orca_gbw``), so ORCA is optional.
    """
    candidates = []
    explicit = os.environ.get("ORCA_2JSON")
    if explicit:
        candidates.append(explicit)
    exe = shutil.which("orca_2json")
    if exe:
        candidates.append(exe)
    orca = shutil.which("orca")
    if orca:
        candidates.append(str(Path(orca).resolve().parent / "orca_2json"))
    try:
        from catrina.settings import Settings as _CatrinaSettings
        _dir = _CatrinaSettings().orca_dir        # the ORCA folder chosen in the interface (Settings)
        if _dir:
            candidates += [str(Path(_dir) / "orca_2json"), str(Path(_dir) / "bin" / "orca_2json")]
    except Exception:
        pass
    for var in ("ORCA_ROOT", "ORCA_DIR", "ORCA_PATH", "ORCADIR"):
        v = os.environ.get(var)
        if v:
            candidates += [str(Path(v) / "orca_2json"), str(Path(v) / "bin" / "orca_2json")]
    home = Path.home()
    patterns = [home.glob("orca*/orca_2json"), home.glob("*/orca*/orca_2json"),
                Path("/opt").glob("orca*/orca_2json"), Path("/usr/local").glob("orca*/orca_2json")]
    for pat in patterns:
        try:
            candidates += sorted(str(p) for p in pat)
        except OSError:
            pass
    out=[]
    for pth in dict.fromkeys(str(p) for p in candidates):
        p=Path(pth)
        try:
            if not p.exists() or not p.is_file() or not os.access(p, os.X_OK):
                continue
        except OSError:
            continue
        out.append(str(p.resolve()))
    return list(dict.fromkeys(out))


def _orca_utility_env(executable: str) -> dict:
    """Prepare a deterministic runtime environment for ORCA 6 utilities."""
    env = dict(os.environ)
    exe = Path(executable).resolve()
    exe_dir = str(exe.parent)
    old = env.get("LD_LIBRARY_PATH", "")
    env["LD_LIBRARY_PATH"] = exe_dir + ((os.pathsep + old) if old else "")
    env.setdefault("ORCA_ROOT", exe_dir)
    return env


def write_orca_export_config(path: Path, export_2e: bool, *, source_method: str = "NR",
                              integral_mode: str = "auto", thresh: float = 1e-12,
                              nonredundant: bool = False, need_correlation: bool = False) -> dict:
    """Write an ORCA 6.0 documented configuration and return it.

    The old boolean export_2e interface is preserved: when True it forces the
    exact AO_PQRS path.  Otherwise the caller can request RI/MO/none explicitly.
    """
    mode = "ao" if export_2e else integral_mode
    cfg = _orca_integral_profile(source_method, mode, thresh, nonredundant, need_correlation)
    path.write_text(json.dumps(cfg, indent=2, sort_keys=True), encoding="utf-8")
    return cfg


def run_orca_2json(executable: str, target: Path, output_json: Path,
                    output_bson: Optional[Path] = None, config: Optional[dict] = None) -> dict:
    """Run ORCA 6.0 ``orca_2json`` with an isolated, self-owned config.

    We deliberately do *not* copy the user's ``BaseName.json.conf`` or global
    ``orca.json.conf`` into the temporary directory.  Those files are the source
    of the observed hidden ``FullTrafo``/``OrbWin`` contamination.  The workflow
    owns its temporary configuration completely and records its exact hash.
    """
    for path in (output_json, output_bson):
        if path is not None and path.exists():
            path.unlink()
    if config is None:
        raise ValueError("run_orca_2json requires an explicit ORCA 6.0 configuration")
    with tempfile.TemporaryDirectory(prefix="qtaim_orca2json_") as td:
        td_path = Path(td)
        local_gbw = td_path / target.name
        try:
            local_gbw.symlink_to(target)
        except OSError:
            shutil.copy2(target, local_gbw)
        conf = td_path / f"{local_gbw.stem}.json.conf"
        conf.write_text(json.dumps(config, indent=2, sort_keys=True), encoding="utf-8")

        env = _orca_utility_env(executable)
        result = subprocess.run(
            [executable, local_gbw.name], cwd=td_path, env=env,
            capture_output=True, text=True, check=False
        )
        if result.returncode != 0:
            raise RuntimeError(
                f"orca_2json failed ({result.returncode}) executable={executable}\n"
                f"CONFIG_SHA256={_orca_config_signature(config)}\n"
                f"CONFIG={json.dumps(config, sort_keys=True)}\n"
                f"STDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
            )

        local_json = local_gbw.with_suffix(".json")
        local_bson = local_gbw.with_suffix(".bson")
        if not local_json.exists():
            raise RuntimeError(
                "orca_2json completed but did not create the documented ASCII JSON export"
            )
        output_json.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(local_json, output_json)
        if output_bson is not None and local_bson.exists():
            output_bson.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(local_bson, output_bson)

        return {
            "stdout": result.stdout[-12000:],
            "stderr": result.stderr[-12000:],
            "json": str(output_json),
            "bson": str(output_bson) if output_bson and output_bson.exists() else None,
            "isolated_workdir": True,
            "executable": str(Path(executable).resolve()),
            "executable_dir": str(Path(executable).resolve().parent),
            "environment_library_path": env.get("LD_LIBRARY_PATH", ""),
            "config_sha256": _orca_config_signature(config),
            "config": config,
        }


def load_orca_json(path: Path) -> dict:
    """Load an orca_2json JSON export and check that it contains a Molecule object."""
    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict) or "Molecule" not in data:
        raise ValueError("orca_2json JSON does not contain a top-level Molecule object")
    return data


def load_orca_bson(path: Path) -> dict:
    """Optional BSON fallback with explicit package validation."""
    if _bson_module is None or not hasattr(_bson_module, "decode_all"):
        module_path = getattr(_bson_module, "__file__", "unavailable")
        raise RuntimeError(
            "A BSON export exists but the imported 'bson' package does not provide "
            f"decode_all (module={module_path}). Use the ASCII JSON export or install PyMongo's BSON implementation."
        )
    with path.open("rb") as fh:
        docs = _bson_module.decode_all(fh.read())
    merged: Dict[str, Any] = {}
    for doc in docs:
        merged.update(doc)
    if "Molecule" not in merged:
        raise ValueError("BSON lacks Molecule record")
    return merged


def parse_orca_rel_block(inp: Path) -> dict:
    """Read the %rel block of the ORCA input to identify the source Hamiltonian.

    Returns a dict with the method (NR, ZORA, DKH, X2C, ...) and the block settings; the
    source Hamiltonian is provenance only: the 4c calculation replaces it.
    """
    if not inp.exists():
        return {"status": "missing_input", "source_method": "UNKNOWN"}
    text = inp.read_text(encoding="utf-8", errors="ignore")
    lines = text.splitlines()
    inside = False
    values = {}
    for line in lines:
        stripped = line.strip()
        if stripped.lower().startswith("%rel"):
            inside = True
            continue
        if inside and stripped.lower() == "end":
            break
        if inside:
            parts = stripped.split()
            if len(parts) >= 2:
                values[parts[0].lower()] = " ".join(parts[1:]).strip().lower()
    method = values.get("method", "unknown").upper()
    order = values.get("order")
    first = " ".join(text.splitlines()[:120]).upper()
    if method == "DKH" and str(order) in {"2", "2.0"}:
        method = "DKH2"
    elif method not in {"DKH", "DKH2", "ZORA", "X2C", "IORA", "IORAMM"}:
        if re.search(r"\bDKH2\b", first):
            method = "DKH2"
        elif re.search(r"\bDKH\b", first):
            method = "DKH"
        elif re.search(r"\bZORA\b", first):
            method = "ZORA"
        elif re.search(r"\bX2C\b", first):
            method = "X2C"
        else:
            method = "NR"
    finite = values.get("finitenuc")
    return {
        "status": "parsed",
        "source_method": method,
        "finite_nucleus_requested": finite in {"true", "1", "yes"},
        "finite_nucleus_value": finite,
        "picture_change": values.get("picturechange"),
        "order": order,
        "raw_rel_options": values,
    }


def detect_orca_version(logf: Path) -> str:
    """ORCA version string found in the ORCA output file ('unknown' if absent)."""
    if not logf.exists():
        return "unknown"
    text = logf.read_text(encoding="utf-8", errors="ignore")
    for pat in [r"PROGRAM.*?ORCA.*?(\d+\.\d+(?:\.\d+)?)",
                r"ORCA VERSION\s*:?\s*(\d+\.\d+(?:\.\d+)?)"]:
        m = re.search(pat, text, re.I | re.S)
        if m:
            return m.group(1)
    return "unknown"


def normalize_coefficients(exponents, coeffs) -> List[List[float]]:
    """Return the contraction coefficients of one shell as a list of column vectors.

    Accepts the one- or two-dimensional layouts produced by orca_2json and checks that
    the number of coefficients matches the number of primitive exponents.
    """
    exps = [float(x) for x in exponents]
    arr = np.asarray(coeffs, dtype=object)
    if arr.ndim == 1:
        vectors = [[float(x) for x in arr.tolist()]]
    elif arr.ndim == 2:
        if arr.shape[0] == len(exps):
            vectors = [arr[:, j].astype(float).tolist() for j in range(arr.shape[1])]
        elif arr.shape[1] == len(exps):
            vectors = [arr[j, :].astype(float).tolist() for j in range(arr.shape[0])]
        else:
            raise ValueError(f"Coefficient matrix shape {arr.shape} incompatible with exponents")
    else:
        raise ValueError(f"Unsupported coefficient rank {arr.ndim}")
    for vec in vectors:
        if len(vec) != len(exps) or not np.all(np.isfinite(vec)) or not np.all(np.isfinite(exps)):
            raise ValueError("Malformed basis shell")
        if np.allclose(vec, 0):
            raise ValueError("Zero contraction vector")
    return vectors


def _basis_candidates_anywhere(obj: Any, natm: int, path: str = "root") -> List[Tuple[str, list]]:
    """Find atom-aligned Basis blocks anywhere in an ORCA JSON object."""
    found: List[Tuple[str, list]] = []
    if isinstance(obj, dict):
        for key, value in obj.items():
            p = f"{path}.{key}"
            if isinstance(value, list) and len(value) == natm and all(isinstance(x, dict) for x in value):
                if any(bool(x.get("Basis")) for x in value):
                    found.append((p, value))
            found.extend(_basis_candidates_anywhere(value, natm, p))
    elif isinstance(obj, list):
        for i, value in enumerate(obj):
            found.extend(_basis_candidates_anywhere(value, natm, f"{path}[{i}]"))
    # de-duplicate by path
    out, seen = [], set()
    for p, v in found:
        if p not in seen:
            out.append((p, v))
            seen.add(p)
    return out

def _align_basis_candidate(atoms: list, candidate: list) -> Optional[list]:
    """Order a list of per-atom basis records like the atom list (by ORCA atom index)."""
    if len(candidate) != len(atoms):
        return None
    aligned = [None] * len(atoms)
    # Prefer explicit ORCA atom indices.
    if all(isinstance(x, dict) and "Idx" in x for x in candidate):
        try:
            for rec in candidate:
                idx = int(rec["Idx"])
                if not (0 <= idx < len(atoms)) or aligned[idx] is not None:
                    return None
                aligned[idx] = rec
        except Exception:
            return None
    else:
        aligned = list(candidate)
    if any(x is None or not x.get("Basis") for x in aligned):
        return None
    # Validate element alignment whenever the candidate exposes labels.
    for i, rec in enumerate(aligned):
        el_a = str(atoms[i].get("ElementLabel", "")).strip().lower()
        el_b = str(rec.get("ElementLabel", "")).strip().lower()
        if el_a and el_b and el_a != el_b:
            return None
    return aligned

def recover_atom_basis_records(molecule: dict, merged: dict) -> Tuple[list, str]:
    """Recover one complete Basis record per atom without inventing a fallback basis.

    ORCA 6.0 documents Molecule.Atoms[i].Basis. If that exact path is absent in a
    converter-generated JSON, recursively search for an atom-aligned equivalent.
    """
    atoms = molecule.get("Atoms", [])
    if not atoms:
        raise ValueError("ORCA JSON contains no Molecule.Atoms records")
    if all(isinstance(a, dict) and a.get("Basis") for a in atoms):
        return atoms, "Molecule.Atoms.Basis"

    valid: List[Tuple[str, list]] = []
    for path, candidate in _basis_candidates_anywhere(merged, len(atoms)):
        aligned = _align_basis_candidate(atoms, candidate)
        if aligned is not None:
            valid.append((path, aligned))
    if valid:
        valid.sort(key=lambda x: (x[0].count("."), x[0]))
        return valid[0][1], valid[0][0]

    basis_keys = []
    def collect_basis_keys(obj: Any, path: str = "root"):
        if isinstance(obj, dict):
            for k, v in obj.items():
                if "basis" in normalize_key(k):
                    basis_keys.append(path + "." + str(k))
                collect_basis_keys(v, path + "." + str(k))
        elif isinstance(obj, list):
            for i, v in enumerate(obj):
                collect_basis_keys(v, f"{path}[{i}]")
    collect_basis_keys(merged)
    raise ValueError(
        "Complete atom-aligned basis data are missing from ORCA JSON. "
        f"Expected {len(atoms)} atom records with Basis. Basis-like keys found: {basis_keys[:40]}"
    )

def infer_source_ao_dimensions(molecule: dict, merged: dict) -> dict:
    """Number of AOs implied by the MO coefficient vectors and by the overlap matrix."""
    mos_obj = molecule.get("MolecularOrbitals", {})
    mos = mos_obj.get("MOs", []) if isinstance(mos_obj, dict) else []
    mo_sizes = sorted(set(len(mo.get("MOCoefficients", []))
                          for mo in mos if isinstance(mo.get("MOCoefficients"), list)))
    overlap_shape = None
    for _, value in recursive_find(merged, ("S-Matrix", "SMatrix", "OverlapMatrix", "S")):
        mat = as_matrix(value)
        if mat is not None:
            overlap_shape = list(mat.shape)
            break
    return {"mo_coefficient_sizes": mo_sizes, "source_overlap_shape": overlap_shape}

def _basis_to_nwchem_text(atom_symbol: str, records: list, orca_version: str) -> str:
    """Serialize one atom basis to a strict NWChem-style block for PySCF parsing.

    This intentionally avoids PySCF basis-name lookup. Every shell is embedded
    numerically, so At/Rg/any heavy atom is accepted without a library basis.
    """
    labels = {0:"S",1:"P",2:"D",3:"F",4:"G",5:"H",6:"I",7:"J",8:"K",9:"L",10:"M"}
    blocks=[]
    for shell in records:
        l=int(shell_to_l(shell.get("Shell", ""), orca_version))
        exps=shell.get("Exponents"); coeffs=shell.get("Coefficients")
        if exps is None or coeffs is None:
            raise ValueError(f"Incomplete shell for {atom_symbol}")
        vecs=normalize_coefficients(exps, coeffs)
        for vec in vecs:
            lines=[f"{atom_symbol}   {labels.get(l,str(l))}"]
            for e,c in zip(exps,vec):
                lines.append(f"  {float(e):.17g}  {float(c):.17g}")
            blocks.append("\n".join(lines))
    return "\n".join(blocks)


def convert_orca_basis(atoms: list, orca_version: str = "unknown") -> dict:
    """Convert ORCA atom-specific contracted basis to *numeric* PySCF basis data.

    Primary path uses PySCF's documented internal format directly, which supports
    arbitrary angular momentum and never triggers the basis-library lookup. A
    parser fallback is retained for defensive compatibility with older PySCF builds.
    """
    basis={}
    counts={}
    symbols=[str(a["ElementLabel"]).strip() for a in atoms]
    for ia, atom in enumerate(atoms):
        sym=symbols[ia]
        counts[sym]=counts.get(sym,0)+1
        key=sym if counts[sym]==1 else f"{sym}^{counts[sym]}"
        records=atom.get("Basis")
        if not records:
            raise ValueError(f"No basis information for atom {ia} ({sym})")
        converted=[]
        for shell in records:
            l=int(shell_to_l(shell.get("Shell", ""), orca_version))
            exps=shell.get("Exponents"); coeffs=shell.get("Coefficients")
            if exps is None or coeffs is None:
                raise ValueError(f"Incomplete shell for atom {ia} ({sym})")
            for vec in normalize_coefficients(exps, coeffs):
                converted.append([l] + [[float(e),float(c)] for e,c in zip(exps,vec)])
        # Critical: force PySCF to format this as a numeric internal basis. If this
        # fails, only then try the text parser. Do not ever pass `sym` as a basis name.
        try:
            formatted=gto.format_basis({key:converted}, sort_basis=False)
            basis[key]=formatted[key]
        except Exception as direct_exc:
            try:
                text=_basis_to_nwchem_text(sym,records,orca_version)
                parsed=gto.basis.parse(text,symb=sym)
                if not isinstance(parsed,list) or not parsed:
                    raise RuntimeError("empty parsed basis")
                basis[key]=parsed
            except Exception as parse_exc:
                raise RuntimeError(
                    f"Failed to convert numerical ORCA basis for atom {ia} {sym}; "
                    f"direct PySCF formatting error: {direct_exc}; parser fallback error: {parse_exc}"
                ) from parse_exc
    return basis


def expected_nao_from_atom_basis(atoms: list, orca_version: str) -> dict:
    """Independent AO-count audit directly from ORCA shell records."""
    counts={}
    total=0
    for ia, atom in enumerate(atoms):
        n=0
        for sh in atom.get("Basis",[]):
            l=shell_to_l(sh.get("Shell",""),orca_version)
            coeffs=normalize_coefficients(sh.get("Exponents"),sh.get("Coefficients"))
            n += len(coeffs)*(2*l+1)
        counts[int(ia)]=int(n); total+=n
    return {"per_atom":counts,"total":int(total)}


# Bohr radius in angstrom used by ORCA (ORCA manual, "Units and Conversion Factors":
# 1 a0 = 0.5291772083 A).  ORCA works in bohr; orca_2json writes Molecule.Atoms.Coords in
# angstrom with this factor.  Verified on an ORCA 6.0.0 export (Al3): GBW bohr coordinates
# x 0.5291772083 reproduce every JSON coordinate exactly.  Converting back with the
# CODATA 2018 value (0.529177210903) scales the molecule by 1 + 4.9e-9; the PySCF overlap
# then differs from the one ORCA's orbitals are orthonormal in, and for UF6 (U with 204
# functions, ||C_occ||_2^2 = 705) the occupied-orbital metric defect reaches 1.066e-8.
ORCA_BOHR_IN_ANGSTROM = 0.5291772083
CODATA2018_BOHR_IN_ANGSTROM = 0.529177210903


def coordinates_to_bohr(molecule: dict, atoms: list, override: str = "auto",
                        convention: str = "orca") -> Tuple[list, str, float]:
    """Convert ORCA atom coordinates to bohr and build PySCF atom labels.

    ``convention`` selects the angstrom -> bohr factor: "orca" (ORCA's own factor, which
    restores ORCA's bohr geometry exactly) or "codata2018" (the factor of releases up to
    v118.2.1, kept to reuse SCF caches written with it).
    Returns (atom list for PySCF, description of the conversion, conversion factor).
    Repeated elements receive indexed labels (H^1, H^2, ...) so atom-specific bases
    stay attached to the right atom.
    """
    units=str(override if override != "auto" else molecule.get("CoordinateUnits", "Angs")).strip().lower()
    if units in {"bohr","a.u.","au","atomicunits","atomic units"}:
        factor=1.0; label="bohr"
    elif units in {"angs","angstrom","angstroms","a"}:
        conv=str(convention).lower()
        if conv not in {"orca","codata2018"}:
            raise ValueError(f"Unsupported coordinate convention '{convention}'")
        bohr=ORCA_BOHR_IN_ANGSTROM if conv=="orca" else CODATA2018_BOHR_IN_ANGSTROM
        factor=1.0/bohr; label=f"angstrom -> bohr ({'ORCA factor 0.5291772083' if conv=='orca' else 'CODATA 2018 factor 0.529177210903, legacy'})"
    else:
        raise ValueError(f"Unsupported ORCA CoordinateUnits='{units}'")
    out=[]
    counts={}
    for a in atoms:
        sym=str(a["ElementLabel"]).strip()
        counts[sym]=counts.get(sym,0)+1
        # PySCF uses labels such as H^2 to disambiguate repeated elements
        # when different atom-specific bases are present.
        atom_label=sym if counts[sym]==1 else f"{sym}^{counts[sym]}"
        xyz=np.asarray(a["Coords"],float)
        if xyz.shape!=(3,) or not np.all(np.isfinite(xyz)):
            raise ValueError("Invalid atomic coordinates")
        out.append((atom_label,tuple((factor*xyz).tolist())))
    return out,label,factor


def parse_source_orbitals(molecule: dict, nao: int, source_method: str, merged: dict) -> SourceOrbitals:
    """Read the MO coefficients, energies and occupations from the orca_2json export.

    Restricted and unrestricted layouts are detected from the ORCA HF type and the
    spin labels of the MOs; the source one-electron matrices (S, H, T, V) found in the
    export are attached for later metric checks.

    Args:
        molecule: the Molecule object of the export.
        nao: number of AOs expected for the basis.
        source_method: label of the source Hamiltonian (NR, ZORA, ...).
        merged: full JSON/BSON export (searched for the matrices).
    """
    mos_obj = molecule.get("MolecularOrbitals", {})
    mos = mos_obj.get("MOs", []) if isinstance(mos_obj, dict) else []
    if not mos:
        raise ValueError("MOCoefficients were not exported or no molecular orbitals were found")
    hftyp = str(molecule.get("HFTyp", molecule.get("HfTyp", "RHF"))).upper()

    coeffs = []
    energies = []
    occ = []
    spins = []
    for mo in mos:
        c = mo.get("MOCoefficients")
        if c is None:
            raise ValueError("A molecular orbital record lacks MOCoefficients")
        coeffs.append(np.asarray(c, dtype=float))
        energies.append(float(mo.get("OrbitalEnergy", np.nan)))
        occ.append(float(mo.get("Occupancy", 0.0)))
        spins.append(str(mo.get("Spin", mo.get("spin", ""))).lower())

    if not all(c.size == nao for c in coeffs):
        raise ValueError(
            f"Source MO coefficient length does not match target AO count: "
            f"{sorted(set(c.size for c in coeffs))} vs {nao}"
        )

    C = np.column_stack(coeffs)
    eps = np.asarray(energies)
    occupations = np.asarray(occ)

    source_overlap = None
    source_h = None
    source_t = None
    source_v = None
    source_fock = None
    source_overlap_path = None
    source_overlap_candidates = []

    # Source-orbital transfer is an AO-identity contract. For the overlap metric,
    # accept only the explicit ORCA one-electron overlap labels. A recursively
    # discovered generic key named only "S" can belong to an unrelated object in
    # a merged multi-document export and must never silently become the metric.
    overlap_hits = recursive_find(merged, ("S-Matrix", "SMatrix", "OverlapMatrix"))
    for path, val in overlap_hits:
        arr = as_matrix(val)
        if arr is not None:
            source_overlap_candidates.append((str(path), arr))
    if source_overlap_candidates:
        # Deterministic priority: S-Matrix > SMatrix > OverlapMatrix, then path.
        def _s_rank(path):
            leaf = str(path).split(".")[-1].lower()
            pri = {"s-matrix":0, "smatrix":1, "overlapmatrix":2}.get(leaf, 9)
            return pri, str(path)
        source_overlap_candidates.sort(key=lambda item: _s_rank(item[0]))
        source_overlap_path, source_overlap = source_overlap_candidates[0]

    for names, keyname in [
        (("H-Matrix", "HMatrix", "H"), "source_h"),
        (("T-Matrix", "TMatrix", "T"), "source_t"),
        (("V-Matrix", "VMatrix", "V"), "source_v"),
        (("F-Matrix", "FMatrix", "F"), "source_fock"),
    ]:
        hits = recursive_find(merged, names)
        matrix = None
        for _, val in hits:
            matrix = as_matrix(val)
            if matrix is not None:
                break
        if keyname == "source_h": source_h = matrix
        elif keyname == "source_t": source_t = matrix
        elif keyname == "source_v": source_v = matrix
        elif keyname == "source_fock": source_fock = matrix

    if "UHF" in hftyp:
        # ORCA's exact UHF JSON layout must be validated rather than guessed.
        explicit_spin = any(s in {"alpha", "beta", "a", "b", "0", "1"} for s in spins)
        if explicit_spin:
            alpha_idx = [i for i, s in enumerate(spins) if s in {"alpha", "a", "0"}]
            beta_idx = [i for i, s in enumerate(spins) if s in {"beta", "b", "1"}]
            if len(alpha_idx) != nao or len(beta_idx) != nao:
                raise ValueError("UHF Spin-tagged MOs do not contain exactly one alpha and one beta orbital block")
            layout = "UHF-spin-tagged"
            return SourceOrbitals(source_method, hftyp, (C[:, alpha_idx], C[:, beta_idx]),
                                  (eps[alpha_idx], eps[beta_idx]),
                                  (occupations[alpha_idx], occupations[beta_idx]), layout,
                                  source_overlap, source_h, source_t, source_v, source_fock)
        if C.shape[1] == 2 * nao:
            layout = "UHF-concatenated"
            return SourceOrbitals(source_method, hftyp, (C[:, :nao], C[:, nao:]),
                                  (eps[:nao], eps[nao:]),
                                  (occupations[:nao], occupations[nao:]), layout,
                                  source_overlap, source_h, source_t, source_v, source_fock)
        raise ValueError("UHF source MOs have no unambiguous spin layout; strict transfer aborted")

    return SourceOrbitals(source_method, hftyp, C, eps, occupations, "RHF/ROHF-single-block",
                          source_overlap, source_h, source_t, source_v, source_fock)


def _qtaim_pyscf_nuclear_model_code(model: str) -> int:
    """Resolve the effective PySCF/libcint nuclear-model code from the installed API.

    PySCF's user guide uses simplified labels for nucmod, while the installed
    libcint-facing API exposes the actual internal constants as NUC_POINT and
    NUC_GAUSS. The production path must use those constants rather than a magic
    integer so the mapping remains tied to the runtime API.
    """
    tag = str(model).strip().lower()
    mole_mod = getattr(gto, "mole", None)
    point = int(getattr(mole_mod, "NUC_POINT", 1))
    gauss = int(getattr(mole_mod, "NUC_GAUSS", 2))
    if tag == "point":
        return point
    if tag == "gaussian":
        return gauss
    raise ValueError(f"Unsupported PySCF nuclear model: {model!r}")


def build_molecule(atom_data, basis, charge, spin, max_memory_mb, finite_nuc: bool, speed_of_light: float, expected_nao: Optional[int] = None):
    """Build the PySCF Mole of the calculation from parsed atoms and basis.

    Coordinates are already in bohr (unit='Bohr'); the basis is passed as explicit
    numerical shells, never as a library name; spherical AOs are used.  With
    ``finite_nuc`` a Gaussian nuclear charge distribution is used for every atom.
    The speed of light is set globally in pyscf.lib.param.LIGHT_SPEED.  When
    ``expected_nao`` is given, the number of AOs must match it.
    """
    lib.param.LIGHT_SPEED=float(speed_of_light)
    mol=gto.Mole()
    mol.atom=atom_data
    # Coordinates have already been converted explicitly. Never let PySCF apply
    # a second Angstrom->Bohr conversion.
    mol.unit="Bohr"
    # `basis` contains parsed numerical PySCF basis objects. Never pass an
    # element name like "At" as a basis string here: that would trigger PySCF's
    # bundled basis-library lookup and is exactly the failure observed in v84.
    mol.basis=basis
    mol.charge=charge
    mol.spin=spin
    mol.cart=False
    if finite_nuc:
        # PySCF accepts element symbols here; atom-specific nuclear radii are
        # handled by its nuclear model machinery.
        mol.nucmod={sym:_qtaim_pyscf_nuclear_model_code("gaussian") for sym in sorted({a[0].split("^")[0] for a in atom_data})}
    mol.max_memory=max_memory_mb
    mol.verbose=0
    # Preflight each atom basis: ensure we pass parsed numerical lists, not names.
    for key,val in basis.items():
        if not isinstance(val,list) or not val or not isinstance(val[0],list):
            raise RuntimeError(f"Basis preflight failed for {key}: expected parsed numerical list, got {type(val)}")
    mol.build()
    if finite_nuc:
        # explicit mass numbers for every atom: PySCF's isotope table is empty for Z = 110-118 and
        # would give those nuclei r_rms = 0.57 fm (catrina.nuclear); identical to PySCF elsewhere
        from catrina import nuclear as _nuclear
        mol._catrina_nuclear_model = _nuclear.apply_to_mole(mol, getattr(build_molecule, "mass_number_overrides", None))
    if mol.has_ecp():
        fail("ECP detected: strict all-electron DHF/X2C workflow requires all-electron basis data")
    if expected_nao is not None and mol.nao_nr()!=int(expected_nao):
        fail(f"Reconstructed PySCF AO dimension {mol.nao_nr()} != ORCA source dimension {expected_nao}; basis reconstruction is invalid")
    return mol
