"""Basis sets for native CATRINA calculations, from the Basis Set Exchange library (offline).

The BSE Python package (MolSSI, BSD-3-Clause) ships its data, so no internet access is needed.
Every assignment records the basis name, BSE library version and data version, family, role,
function types, element coverage, the literature references (with DOIs where BSE has them), the
uncontraction status and a SHA-256 of the numerical basis actually used.

Specification syntax (``--basis``):
    "dyall-v2z"                         one basis for every element
    "cc-pVDZ; Og=dyall-v2z; Au=dyall-v3z"  default plus per-element overrides
    a trailing ":uncontracted" on a name (e.g. "dyall-v2z:uncontracted") removes the contraction
    (BSE manipulation ``uncontract_general`` + ``uncontract_segmented``).
ECP bases are refused: the four-component workflow is all-electron.
"""
from __future__ import annotations

import hashlib
import json


def _bse():
    import basis_set_exchange as bse
    return bse


def parse_spec(spec: str) -> tuple[str | None, dict]:
    default, per = None, {}
    for part in str(spec).replace(",", ";").split(";"):
        part = part.strip()
        if not part:
            continue
        if "=" in part:
            el, name = part.split("=", 1)
            from catrina.molecule import normalize_symbol
            per[normalize_symbol(el)] = name.strip()
        else:
            default = part
    return default, per


def _resolve(name: str):
    uncontract = False
    low = name.lower()
    for suf in (":uncontracted", ":decontracted", ":decontract", ":unc"):
        if low.endswith(suf):
            return name[: -len(suf)], True
    for pre in ("unc-", "decontracted-"):                 # unc-dyall-v2z, as in DIRAC / ORCA
        if low.startswith(pre):
            return name[len(pre):], True
    return name, uncontract


def decontract_shells(shells):
    """Every primitive of every shell as its own normalized shell (exponents kept once per angular momentum)."""
    out, seen = [], set()
    for sh in shells:
        l = sh[0]
        for prim in sh[1:]:
            if isinstance(prim, (int, float)):
                continue
            a = float(prim[0])
            if (l, round(a, 12)) in seen:
                continue
            seen.add((l, round(a, 12)))
            out.append([l, [a, 1.0]])
    return sorted(out, key=lambda x: (x[0], -x[1][0]))


def assign(symbols, spec: str) -> tuple[dict, dict]:
    """Basis for every element of ``symbols``.

    Returns (pyscf_basis {element: parsed shells}, provenance dict)."""
    from pyscf import gto
    bse = _bse()
    default, per = parse_spec(spec)
    md_all = bse.get_metadata()
    basis, prov = {}, {"provider": "Basis Set Exchange (MolSSI), offline library", "bse_library_version": bse.version(),
                       "license_library": "BSD-3-Clause", "elements": {}}
    for el in sorted(set(symbols), key=lambda s: symbols.index(s)):
        name = per.get(el, default)
        if not name:
            raise ValueError(f"no basis given for element {el}")
        if name.lower().startswith("file:"):                 # functions written by the user
            from catrina import userbasis
            fname, unc_f = _resolve(name[5:])
            shells = userbasis.parse_file(fname, el)
            if unc_f:
                shells = decontract_shells(shells)
            basis[el] = shells
            prov["elements"][el] = userbasis.provenance(fname, el, shells)
            prov["elements"][el]["uncontracted"] = bool(unc_f)
            continue
        bname, unc = _resolve(name)
        from catrina.molecule import atomic_number as _anum
        _z = _anum(el)
        if _z > 118 or bname.lower().startswith("catrina-sh"):
            from catrina import superheavy
            lev = superheavy.basis_level(bname)
            if _z <= 118 or lev is None:
                raise ValueError(f"no basis '{bname}' for {el} (Z={_z}): for 119 <= Z <= {superheavy.ZMAX} use "
                                 f"dyall-v2z, dyall-v3z, dyall-v4z or catrina-sh-2z/3z/4z (CATRINA-generated, "
                                 f"uncontracted, from the Og exponents of Dyall's sets)")
            shells = superheavy.generated_basis(_z, lev)
            basis[el] = shells
            prov["elements"][el] = {
                "basis": f"catrina-sh-{lev}", "requested": bname, "uncontracted": True, "Z": _z,
                "family": "CATRINA-generated (Og dyall-v%s exponents scaled by (Z/118)^2 in the core)" % lev[0],
                "warning": "not energy-optimized: check basis-set convergence with the 2z/3z/4z levels",
                "origin": "generated", "extrapolated_from": "Og (Z = 118) exponents of dyall-v%s" % lev[0],
                "published": False, "validated_against_reference": False,
                "note": ("no published Gaussian basis covers Z > 118; a request for a 'dyall-v*' name above Og gets "
                         "this generated set, not a Dyall basis") if bname.lower().startswith("dyall") else
                        "CATRINA-generated set (no published basis covers Z > 118)",
                "lmax": int(max(sh[0] for sh in shells)), "n_shells": len(shells), "references": [],
                "sha256": hashlib.sha256(json.dumps(shells, sort_keys=True).encode()).hexdigest()}
            continue
        key = bse.misc.transform_basis_name(bname)          # e.g. '6-31G*' -> '6-31g_st_'
        if key not in md_all:
            raise ValueError(f"basis '{bname}' is not in the Basis Set Exchange library {bse.version()}")
        md = md_all[key]
        ver = md["latest_version"]
        from catrina.molecule import atomic_number
        z = atomic_number(el)
        if str(z) not in md["versions"][ver]["elements"]:
            raise ValueError(f"basis '{bname}' (BSE {bse.version()}) has no functions for {el} (Z={z})")
        if "scalar_ecp" in md.get("function_types", []) or "spinorbit_ecp" in md.get("function_types", []):
            data = bse.get_basis(bname, elements=[z])
            if data["elements"][str(z)].get("ecp_potentials"):
                raise ValueError(f"basis '{bname}' uses an ECP for {el}; the 4c workflow is all-electron")
        txt = bse.get_basis(bname, elements=[z], fmt="nwchem", uncontract_general=unc, uncontract_segmented=unc,
                            header=False)
        shells = gto.parse(txt, symb=el)
        basis[el] = shells
        refs = []
        try:
            for entry in bse.get_references(bname, elements=[z]):
                for info in entry.get("reference_info", []):
                    for key, d in info.get("reference_data", []):
                        refs.append({"key": key, "authors": d.get("authors"), "title": d.get("title"),
                                     "journal": d.get("journal"), "volume": d.get("volume"),
                                     "pages": d.get("pages"), "year": d.get("year"), "doi": d.get("doi")})
        except Exception as exc:                  # references are provenance, never a reason to fail
            refs = [{"error": f"{type(exc).__name__}: {exc}"}]
        lmax = max(s[0] for s in shells)
        prov["elements"][el] = {
            "basis": bname, "uncontracted": unc, "bse_data_version": ver, "family": md.get("family"),
            "role": md.get("role"), "function_types": md.get("function_types"), "Z": z, "lmax": int(lmax),
            "n_shells": len(shells), "references": refs,
            "sha256": hashlib.sha256(json.dumps(shells, sort_keys=True).encode()).hexdigest()}
    prov["spec"] = spec
    return basis, prov
