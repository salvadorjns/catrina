"""Basis functions written by the user: ORCA ``newgto`` blocks, NWChem and Gaussian basis files.

``--basis "cc-pVDZ; H=file:my_h.nw"`` (catrina-scf) or a ``%basis newgto H ... end end`` block in a CATRINA input
use any contracted Gaussian functions, also ones that are not in the Basis Set Exchange library.
"""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

L_LETTERS = "SPDFGHIK"


def newgto_blocks(text):
    """ORCA-style ``newgto El ... end`` blocks -> {element: NWChem text}.

    Inside a block every shell is ``L n`` followed by n lines ``i exponent coefficient`` (``SP``/``L`` shells take
    ``i exponent cS cP``); the index column may be left out."""
    from catrina.molecule import normalize_symbol
    out = {}
    lines = [l.split("#")[0].rstrip() for l in str(text).splitlines()]
    i = 0
    while i < len(lines):
        t = lines[i].split()
        if len(t) >= 2 and t[0].lower() == "newgto":
            el = normalize_symbol(t[1].strip('"'))
            body = []
            i += 1
            while i < len(lines) and lines[i].strip().lower() != "end":
                if lines[i].strip():
                    body.append(lines[i].split())
                i += 1
            out[el] = _shells_to_nwchem(el, body)
        i += 1
    return out


def _shells_to_nwchem(el, rows):
    nw, k = [], 0
    while k < len(rows):
        head = rows[k]
        L = head[0].upper()
        if L not in ("SP", "L") and (L not in L_LETTERS or len(head) < 2):
            raise ValueError(f"newgto {el}: expected a shell line like 'S 3', found '{' '.join(head)}'")
        n = int(head[1])
        prims = rows[k + 1:k + 1 + n]
        if len(prims) != n:
            raise ValueError(f"newgto {el}: shell '{' '.join(head)}' needs {n} primitive lines")
        ncol = 3 if L in ("SP", "L") else 2
        nw.append(f"{el}    {'SP' if L in ('SP', 'L') else L}")
        for p in prims:
            vals = p[-ncol:]
            float(vals[0])
            nw.append("    " + "  ".join(vals))
        k += 1 + n
    if not nw:
        raise ValueError(f"newgto {el}: no shells")
    return "\n".join(nw) + "\n"


def parse_file(path, element):
    """Shells of ``element`` in a basis file (NWChem, Gaussian .gbs, or ORCA newgto blocks)."""
    from pyscf import gto
    p = Path(path)
    if not p.is_file():
        raise ValueError(f"basis file {p} not found")
    text = p.read_text(errors="replace")
    if re.search(r"(?im)^\s*newgto\s", text):
        blocks = newgto_blocks(text)
        if element not in blocks:
            raise ValueError(f"basis file {p.name} has no newgto block for {element}")
        return gto.parse(blocks[element], symb=element)
    if re.search(r"(?m)^\s*\*{4}\s*$", text):                       # Gaussian .gbs: blocks separated by ****
        from pyscf.gto.basis import parse_gaussian
        return parse_gaussian.parse(text, element)
    shells = gto.parse(text, symb=element)
    if not shells:
        raise ValueError(f"basis file {p.name} has no functions for {element}")
    return shells


def provenance(path, element, shells):
    p = Path(path)
    return {"basis": f"user file {p.name}", "file": str(p.resolve()), "Z": None, "lmax": int(max(s[0] for s in shells)),
            "n_shells": len(shells), "references": [], "provider": "user",
            "sha256_file": hashlib.sha256(p.read_bytes()).hexdigest()}
