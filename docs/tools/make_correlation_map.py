"""Write docs/generated/correlation_map.tex: every correlation method of catrina-scf against the three kinds of
reference, from catrina.correlation.supported() itself, and (when docs/data/correlation_verify.csv exists, the
results of tools/verify_correlation_matrix.sh) how many Hamiltonian x contraction cells ran.
Run from the repository root:  python docs/tools/make_correlation_map.py"""
import csv
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from catrina import correlation as C  # noqa: E402

GROUPS = [
    ("Static (multiconfigurational)", ["casci", "casscf", "dmrg", "hci", "fci"]),
    ("Dynamic on a CAS", ["nevpt2", "caspt2", "mrcisd"]),
    ("Perturbation theory", ["mp2", "scs-mp2", "sos-mp2", "mp2.5", "mp3", "mp4(dq)", "mp4(sdq)", "mp4"]),
    ("CI and coupled pairs", ["cisd", "cisd+q", "lccd", "lccsd", "cepa(1)", "cepa(3)", "acpf", "aqcc"]),
    ("Coupled cluster", ["ccd", "qcisd", "qcisd(t)", "ccsd", "ccsd(t)", "bccd", "bccd(t)", "ccsdt", "ccsdt(q)",
                         "ccsdtq"]),
]
REFS = [("rhf", "RHF"), ("uhf", "UHF"), ("ghf", "GHF (2c SO)"), ("dhf", "DHF (4c)")]
HAMS = {"rhf": "nr, sfx2c1e, dkh1--5, zora", "uhf": "nr, sfx2c1e, dkh1--5, zora", "ghf": "x2c1e, x2c1e-snso, zora-so",
        "dhf": "Dirac--Coulomb, --Gaunt, --Breit"}


def tex(s):
    return s.replace("_", r"\_").replace("&", r"\&")


def main():
    covered = [m for _, ms in GROUPS for m in ms]
    missing = [m for m in C.METHODS if m not in covered and m != "cepa(0)"]           # cepa(0) = lccsd
    assert not missing, f"methods not in the map: {missing}"
    ver = defaultdict(lambda: [0, 0])                       # method -> [ok, run]
    vfile = ROOT / "docs" / "data" / "correlation_verify.csv"
    if vfile.exists():
        for r in csv.DictReader(open(vfile)):
            if r["status"] in ("ok", "failed", "missing"):
                ver[r["method"]][1] += 1
                ver[r["method"]][0] += r["status"] == "ok"
    L = [r"\begin{center}\small", r"\begin{tabular}{l" + "c" * len(REFS) + ("r" if vfile.exists() else "") + "}",
         r"\toprule", "method & " + " & ".join(n for _, n in REFS) + (r" & verified\\" if vfile.exists() else r"\\"),
         r"\midrule"]
    notes = {}
    for title, ms in GROUPS:
        L.append(r"\multicolumn{%d}{l}{\textit{%s}}\\" % (len(REFS) + 1 + bool(vfile.exists()), title))
        for m in ms:
            cells = []
            for ref, _ in REFS:
                ok, why = C.supported(m, ref)
                if ok:
                    cells.append(r"\checkmark")
                else:
                    k = notes.setdefault(why, len(notes) + 1)
                    cells.append(f"--$^{{{k}}}$")
            row = r"\quad\texttt{" + tex(m) + "} & " + " & ".join(cells)
            if vfile.exists():
                a, b = ver.get(m, [0, 0])
                row += f" & {a}/{b}"
            L.append(row + r"\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{center}", r"\noindent{\footnotesize Hamiltonians: "
          + "; ".join(f"{n}: {HAMS[r]}" for r, n in REFS) + ". "
          + " ".join(f"$^{{{k}}}$\\,{tex(w)}." for w, k in notes.items()) + "}"]
    if vfile.exists():
        L.append(r"\par\noindent{\footnotesize \emph{verified}: jobs of the verification matrix (LiH, STO-3G, "
                 r"every Hamiltonian, contracted and decontracted) in which the method ran.}")
    out = ROOT / "docs" / "generated" / "correlation_map.tex"
    out.write_text("\n".join(L) + "\n")
    print(out)


if __name__ == "__main__":
    main()
