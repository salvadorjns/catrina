"""Write THIRD_PARTY_LICENSES.md (a software bill of materials of CATRINA's runtime dependencies).

Run in the environment that is being distributed: python tools/third_party_licenses.py
Versions come from the installed package metadata; licenses from the SPDX License-Expression, the License
field or the classifiers; packages whose metadata declare no license carry the upstream statement checked by
hand (UPSTREAM)."""
from __future__ import annotations

import datetime
import hashlib
from importlib import metadata
from pathlib import Path

REQUIRED = ["numpy", "scipy", "pyscf", "zquatev", "h5py", "psutil", "threadpoolctl", "matplotlib",
            "PySide6-Essentials", "shiboken6", "scikit-image", "rdkit", "numba", "llvmlite", "basis_set_exchange",
            "jax", "jaxlib", "ml_dtypes", "opt_einsum", "cclib", "ase", "PyYAML", "pyscf-properties"]
OPTIONAL = ["vtk", "pyvista", "pyvistaqt", "Pillow", "cupy-cuda12x", "block2", "mpi4py", "trexio", "qcelemental", "ipie", "pyscf-forge", "mcfun"]
UPSTREAM = {"mcfun": "Apache-2.0 (LICENSE file of the package)", "zquatev": "BSD-2-Clause (FreeBSD; upstream README, github.com/qsimulate-open/zquatev)",
            "basis_set_exchange": "BSD-3-Clause (license file of the package)",
            "scipy": "BSD-3-Clause", "matplotlib": "Matplotlib License (PSF-based, BSD-compatible)",
            "scikit-image": "BSD-3-Clause", "numba": "BSD-2-Clause", "vtk": "BSD-3-Clause",
            "qcelemental": "BSD-3-Clause (LICENSE of github.com/MolSSI/QCElemental)",
            "pyscf-forge": "Apache-2.0 (LICENSE of github.com/pyscf/pyscf-forge)"}
NOTES = {"PySide6-Essentials": "LGPL-3.0 option used: dynamically linked, unmodified, replaceable by the user",
         "shiboken6": "LGPL-3.0 option used (as PySide6)",
         "block2": "GPL-3.0: optional DMRG backend (extra `dmrg`), never shipped with CATRINA; a distribution or wheelhouse "
              "that bundles it must follow GPL-3.0",
         "Pillow": "GIF export of the VTK viewer (extra `viz`)",
         "mpi4py": "task-level MPI of catrina-campaign (extra `mpi`)",
         "trexio": "catrina-convert --trexio (extra `interop`)",
         "qcelemental": "QCSchema validation of catrina-convert --qcschema (extra `interop`)",
         "ipie": "catrina-methods afqmc (extra `qmc`)",
         "mcfun": "multicollinear XC kernel of the four-component DKS NMR (catrina.nmr4c_dks)",
         "pyscf-forge": "--correlation lno-ccsd(t) (extra `local`)",
         "mpi4pyscf": "GPL-3.0: catrina-mpi; fetched by the user (catrina-mpi fetch), never shipped"}


def _from_license_file(name):
    """SPDX id read from the license text the package ships (License-File), when its metadata names none."""
    try:
        files = metadata.files(name) or []
    except metadata.PackageNotFoundError:
        return ""
    for f in files:
        if f.name.upper().startswith(("LICENSE", "COPYING", "LICENCE")):
            try:
                t = " ".join(open(f.locate(), encoding="utf-8", errors="ignore").read().split()[:400])
            except OSError:
                continue
            for key, spdx in (("Apache License Version 2.0", "Apache-2.0"), ("GNU LESSER GENERAL PUBLIC LICENSE", "LGPL"),
                              ("GNU GENERAL PUBLIC LICENSE Version 3", "GPL-3.0"), ("GNU GENERAL PUBLIC LICENSE Version 2", "GPL-2.0"),
                              ("Permission is hereby granted, free of charge", "MIT"),
                              ("Redistribution and use in source and binary forms", "BSD")):
                if key.lower() in t.lower():
                    return spdx + " (license file of the package)"
    return ""


def row(name):
    try:
        m = metadata.metadata(name)
    except metadata.PackageNotFoundError:
        return name, "not installed", UPSTREAM.get(name, "—"), NOTES.get(name, "")
    lic = m.get("License-Expression") or ""
    if not lic:
        f = (m.get("License") or "").strip()
        lic = f if f and len(f) < 80 and "\n" not in f else ""
    if not lic or lic.upper() in ("BSD", "BSD LICENSE") or name in UPSTREAM and not m.get("License-Expression"):
        lic = UPSTREAM.get(name, lic or "; ".join(c.split("::")[-1].strip() for c in (m.get_all("Classifier") or [])
                                                if c.startswith("License")) or _from_license_file(name)
                           or "not declared")
    return name, m["Version"], lic, NOTES.get(name, "")


def cyclonedx():
    """CycloneDX 1.5 SBOM (JSON) of CATRINA and its installed dependencies."""
    import json
    import uuid
    comps = []
    for name in REQUIRED + OPTIONAL:
        n, v, lic, note = row(name)
        if v == "not installed":
            continue
        comps.append({"type": "library", "name": n, "version": v, "purl": f"pkg:pypi/{n.lower()}@{v}",
                      "licenses": [{"expression": lic}] if lic and lic != "—" else [],
                      "properties": [{"name": "catrina:scope", "value": "required" if name in REQUIRED else "optional"}]
                      + ([{"name": "catrina:note", "value": note}] if note else [])})
    comps += [{"type": "library", "name": "libcint", "licenses": [{"expression": "BSD-2-Clause"}],
               "properties": [{"name": "catrina:note", "value": "compiled into the PySCF wheel"}]},
              {"type": "library", "name": "libxc", "licenses": [{"expression": "MPL-2.0"}],
               "properties": [{"name": "catrina:note", "value": "compiled into the PySCF wheel"}]}]
    try:
        ver = metadata.version("catrina")
    except metadata.PackageNotFoundError:
        ver = "1.0.0"
    return json.dumps({"bomFormat": "CycloneDX", "specVersion": "1.5", "serialNumber": f"urn:uuid:{uuid.uuid4()}",
                       "version": 1, "metadata": {"timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                                                  "component": {"type": "application", "name": "catrina", "version": ver,
                                                                "licenses": [{"expression": "BSD-3-Clause"}]}},
                       "components": comps}, indent=1)


def main():
    out = ["# Third-party software used by CATRINA", "",
           f"Generated {datetime.date.today().isoformat()} by `tools/third_party_licenses.py` from the installed package",
           "metadata. CATRINA itself is BSD-3-Clause (`LICENSE`). Every package keeps its own license; the binaries",
           "of an offline installer must ship each license text (the wheels contain them).", "",
           "## Required at run time", "", "| Package | Version | License | Note |", "|---|---|---|---|"]
    out += [f"| {a} | {b} | {c} | {d} |" for a, b, c, d in map(row, REQUIRED)]
    out += ["", "## Optional", "", "| Package | Version | License | Note |", "|---|---|---|---|"]
    out += [f"| {a} | {b} | {c} | {d} |" for a, b, c, d in map(row, OPTIONAL)]
    out += ["", "Bundled data: Basis Set Exchange basis-set library (BSD-3-Clause); libcint and libxc are compiled into",
            "PySCF's wheels (libcint BSD-2-Clause, libxc MPL-2.0).", "",
            "## Distribution notes", "",
            "* **PySide6/shiboken6 (LGPL-3.0 option).** CATRINA imports the unmodified wheels from PyPI; they are",
            "  dynamically loaded shared libraries in the user's environment and can be replaced by any compatible",
            "  version (`pip install PySide6-Essentials==<version>`). An installer that ships them must include their",
            "  licence texts (contained in the wheels) and must not prevent their replacement.",
            "* **block2 (GPL-3.0-only).** Optional, installed only on request (`catrina[dmrg]`), never shipped with",
            "  CATRINA. A wheelhouse built with `--extras dmrg` contains GPL software.",
            "* A CycloneDX software bill of materials (`sbom.cdx.json`) and the SHA-256 list of a wheelhouse",
            "  (`SHA256SUMS`, `tools/build_wheelhouse.py`) record the exact versions distributed.",
            "* This list is not legal advice.", "",
            "## Fetched by the user, never shipped", "",
            "| Package | License | Note |", "|---|---|---|",
            "| mpi4pyscf | GPL-3.0 | `catrina-mpi fetch` clones github.com/pyscf/mpi4pyscf into ~/.local/share/catrina |",
            "| ACCDB | GPL-3.0 | `catrina-benchsets fetch` clones github.com/peverati/ACCDB; tests/data/accdb_mini "
            "holds two W4-11 reactions and four geometries from it |",
            "| libcint (F12 build) | BSD-2-Clause | `catrina-f12 build` clones github.com/sunqm/libcint v6.2.0 and "
            "compiles it with WITH_F12 into ~/.local/share/catrina (MP2-F12) |", "",
            "## Independent programs used only to produce reference numbers (not used by CATRINA)", "",
            "| Program | License | Reference data |", "|---|---|---|",
            "| OpenMolcas 23.10 | LGPL-2.1 | tests/data/openmolcas_lih: MS-/XMS-CASPT2 inputs and printed energies |",
            "| Prism (Sokolov group) | GPL-3.0 | tests/data/prism_qdnevpt2: QD-NEVPT2 energies and the driver script "
            "(the script imports Prism, which is not shipped) |",
            "| Psi4 | LGPL-3.0 | MP2-F12/3C(FIX) water numbers of its test mp2f12-1 (tests/unit/test_f12.py) |", ""]
    text = "\n".join(out)
    Path(__file__).resolve().parents[1].joinpath("THIRD_PARTY_LICENSES.md").write_text(text)
    print(text)
    print("sha256", hashlib.sha256(text.encode()).hexdigest())
    Path(__file__).resolve().parents[1].joinpath("sbom.cdx.json").write_text(cyclonedx())


if __name__ == "__main__":
    main()
