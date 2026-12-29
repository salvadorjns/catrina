"""Method x Hamiltonian x reference matrix of catrina-scf --correlation, with an exact check in every cell.

For two electrons the correlation problem in a given basis and Hamiltonian is solved exactly by full CI, and
CISD, CCSD, QCISD, Brueckner CCD, CCSDT(Q), ACPF/AQCC (size-extensivity factors = 1 for N = 2), MRCISD from a
CAS(2,2), CASCI/CASSCF/DMRG over all orbitals reproduce it; (T) and (Q) vanish. So H2 tests every route of every
method against an exact reference in its own Hamiltonian, nonrelativistic to four-component. Methods that are
not exact for two electrons (MP2-MP4, CCD, LCCD/LCCSD, CEPA(1)/(3), CISD+Q, HCI) are recorded as 'runs'.
Cells the code refuses (correlation.supported) are marked with the reason.

    python tools/correlation_matrix.py [--out validation/correlation_matrix.json] [--basis cc-pvdz]
Writes the JSON and docs/generated/correlation_matrix.tex."""
import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

REFS = [("rhf", "nr"), ("rhf", "sfx2c1e"), ("rhf", "dkh2"), ("rhf", "zora"), ("uhf", "nr"), ("uhf", "sfx2c1e"),
        ("ghf", "x2c1e"), ("ghf", "zora-so"), ("dhf", "dc")]
EXACT = ["cisd", "ccsd", "ccsd(t)", "qcisd", "qcisd(t)", "bccd", "bccd(t)", "ccsdt", "ccsdt(q)", "ccsdtq", "acpf",
         "aqcc", "casci", "casscf", "mrcisd", "dmrg"]
RUNS = ["mp2", "scs-mp2", "sos-mp2", "mp2.5", "mp3", "mp4(dq)", "mp4(sdq)", "mp4", "ccd", "lccd", "lccsd",
        "cepa(1)", "cepa(3)", "cisd+q", "hci", "nevpt2", "caspt2"]
ZERO = {"ccsd(t)": "e_triples", "qcisd(t)": "e_triples", "bccd(t)": "e_triples"}
H2 = "2\nH2\nH 0 0 0\nH 0 0 0.74\n"


def run_cell(ref, ham, methods, basis, tmp):
    from catrina import scf_cli
    f = Path(tmp) / "h2.xyz"
    f.write_text(H2)
    argv = [str(f), "--method", ref, "--basis", basis, "--outdir", tmp, "--correlation", ",".join(methods + ["fci"])]
    if ref != "dhf":
        argv += ["--hamiltonian", ham]
    spinor = ref in ("ghf", "dhf")
    if any(m in methods for m in ("casci", "casscf", "dmrg")):
        argv += ["--cas", "2,20" if spinor else "2,10"]                        # every orbital (spinors for 2c/4c)
    if any(m in methods for m in ("mrcisd", "nevpt2", "caspt2")):
        argv += ["--cas", "2,4" if spinor else "2,2"]                          # MRCISD from CAS(2,2): exact for 2e
    if "dmrg" in methods:
        argv += ["--dmrg-bond-dim", "400"]
    rc = scf_cli.main(argv)
    out = json.loads((Path(tmp) / f"h2_{ref}_scf.json").read_text())
    return rc, out.get("correlation_methods", {})


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default=str(ROOT / "validation" / "correlation_matrix.json"))
    ap.add_argument("--basis", default="cc-pvdz")
    ap.add_argument("--tex", default=str(ROOT / "docs" / "generated" / "correlation_matrix.tex"))
    a = ap.parse_args(argv)
    from catrina import correlation
    cells = {}
    for ref, ham in REFS:
        rt = "dhf" if ref == "dhf" else ref
        ok_m, refused = [], {}
        for m in EXACT + RUNS:
            ok, why = correlation.supported(m, rt, ham)
            (ok_m.append(m) if ok else refused.__setitem__(m, why))
        # the multireference methods with CAS(2,N) all-orbital active spaces are run separately (one CAS each)
        groups = [[m for m in ok_m if m not in ("casci", "casscf", "dmrg", "nevpt2", "caspt2", "mrcisd")]]
        groups += [[m] for m in ok_m if m in ("casci", "casscf", "dmrg", "nevpt2", "caspt2", "mrcisd")]
        res = {}
        t0 = time.time()
        for g in groups:
            with tempfile.TemporaryDirectory() as tmp:
                try:
                    rc, r = run_cell(rt, ham, g, a.basis, tmp)
                except BaseException as exc:                          # noqa: BLE001 - record and go on
                    r = {m: {"error": f"{type(exc).__name__}: {exc}"} for m in g}
            res.update(r)
        efci = res.get("fci", {}).get("e_total")
        row = {}
        for m in EXACT + RUNS:
            if m in refused:
                row[m] = {"state": "refused", "reason": refused[m]}
                continue
            v = res.get(m, {})
            if "e_total" not in v:
                row[m] = {"state": "FAILED", "error": v.get("error", "no result")[:200]}
                continue
            if m in EXACT and efci is not None:
                dev = abs(v["e_total"] - efci)
                z = abs(v.get(ZERO.get(m, ""), 0.0) or 0.0)
                tol = 1e-7 if m != "dmrg" else 1e-6
                row[m] = {"state": "exact" if dev < tol and z < 1e-8 else "WRONG", "dev_from_fci": dev,
                          "e_total": v["e_total"]}
            else:
                row[m] = {"state": "runs", "e_total": v["e_total"], "dev_from_fci": abs(v["e_total"] - efci)
                          if efci is not None else None}
        cells[f"{ref}/{ham}"] = {"fci": efci, "seconds": round(time.time() - t0, 1), "methods": row}
        print(f"{ref}/{ham:8s} FCI {efci}  " + " ".join(f"{m}:{row[m]['state'][0]}" for m in row), flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"basis": a.basis, "system": "H2, 0.74 A", "cells": cells}, indent=1))
    sym = {"exact": r"\checkmark", "runs": "r", "refused": "--", "FAILED": r"\textbf{F}", "WRONG": r"\textbf{W}"}
    cols = list(cells)
    L = ["% generated by tools/correlation_matrix.py: do not edit",
         r"\begin{longtable}{@{}l" + "c" * len(cols) + r"@{}}\toprule",
         "method & " + " & ".join(r"\rotatebox{75}{\texttt{" + c.replace("_", r"\_") + "}}" for c in cols)
         + r"\\\midrule\endhead"]
    for m in EXACT + RUNS:
        L.append(r"\texttt{" + m + "} & " + " & ".join(sym[cells[c]["methods"][m]["state"]] for c in cols) + r"\\")
    L += [r"\bottomrule\end{longtable}"]
    Path(a.tex).write_text("\n".join(L) + "\n")
    bad = [(c, m) for c in cells for m, v in cells[c]["methods"].items() if v["state"] in ("FAILED", "WRONG")]
    print("FAILED/WRONG cells:", bad or "none")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
