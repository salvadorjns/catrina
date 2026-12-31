"""One declarative registry of what catrina-scf can compute on which state (audit F-16 / section 10.2).

Each entry says, for one analysis or property: the methods and Hamiltonians it accepts, its status, the evidence
behind it, the reason when it is refused, the tests that cover it and the manual section. The command-line checks
of catrina-scf (``check``), the examples gallery (``tests/unit/test_audit_fixes.py`` runs every example through
``check``) and the table of the manual (``catrina-capabilities --markdown``) are all read from here, so the
three cannot disagree again.

Evidence levels: E1 = runs and gives finite numbers; E2 = internal consistency (sum rules, limits, invariances,
agreement between two internal routes); E3 = agreement with an independent program or published reference.
"""
from __future__ import annotations

import argparse
import sys

NR = ("nr",)
SCALAR_REL = ("sfx2c1e", "dkh1", "dkh2", "dkh3", "dkh4", "dkh5", "zora")
TWO_COMPONENT = ("x2c1e", "x2c1e-snso", "zora-so")
ALL_HAMILTONIANS = NR + SCALAR_REL + TWO_COMPONENT
FOUR_C_METHODS = ("dhf", "dks")
SCALAR_METHODS = ("rhf", "uhf", "rks", "uks")
CLOSED = ("rhf", "rks")

# option attribute -> entry. 'methods' and 'hamiltonians' are what is accepted; dhf/dks are four-component
# whatever --hamiltonian says, so an entry for them lists "dc" among its Hamiltonians.
CAPABILITIES = {
    "iqa": {
        "option": "--iqa", "methods": SCALAR_METHODS + ("dhf",), "hamiltonians": NR + ("dc",), "status": "partial",
        "evidence": "E3", "picture_change": "exact for 4c DHF (no transformation); n/a for nonrelativistic states",
        "reason": "IQA exists for nonrelativistic rhf/uhf/rks/uks states and for four-component Dirac-Coulomb DHF "
                  "with point nuclei; not for X2C/DKH/ZORA (nonlocal or gauge-dependent operators), DKS, Gaunt/Breit "
                  "or correlated relativistic densities",
        "tests": ["tests/unit/test_iqa*.py"], "manual": "theory: IQA"},
    "nmr": {
        "option": "--nmr", "methods": SCALAR_METHODS + ("dhf", "dks"), "hamiltonians": NR + ("dc",), "status": "available",
        "evidence": "E3", "picture_change": "not needed for 4c DHF (four-component operators, RMB)",
        "reason": "GIAO response of nonrelativistic rhf/rks/uhf/uks states (open shells: orbital shielding only, no "
                  "contact/pseudocontact terms: --pnmr) and of closed-shell four-component Dirac-Coulomb DHF and DKS "
                  "(restricted magnetic balance; DKS with the XC basis terms and the multicollinear kernel, LDA/GGA/"
                  "global hybrids); not for X2C/DKH/ZORA, Gaunt/Breit or open-shell 4c",
        "tests": ["tests/unit/test_nmr*.py"], "manual": "guide: magnetic properties"},
    "nics": {
        "option": "--nics", "methods": CLOSED, "hamiltonians": NR, "status": "available", "evidence": "E2",
        "picture_change": "n/a", "reason": "GIAO response of nonrelativistic closed-shell rhf/rks states",
        "tests": [], "manual": "guide: magnetic properties"},
    "nics_plane": {
        "option": "--nics-plane", "methods": CLOSED, "hamiltonians": NR, "status": "available", "evidence": "E2",
        "picture_change": "n/a", "reason": "GIAO response of nonrelativistic closed-shell rhf/rks states",
        "tests": [], "manual": "guide: magnetic properties"},
    "magnetizability": {
        "option": "--magnetizability", "methods": CLOSED, "hamiltonians": NR, "status": "available",
        "evidence": "E3", "picture_change": "n/a",
        "reason": "PySCF's GIAO magnetizability of nonrelativistic rhf/rks states",
        "tests": [], "manual": "guide: magnetic properties"},
    "ssc": {
        "option": "--ssc", "methods": ("rhf", "uhf"), "hamiltonians": NR, "status": "available", "evidence": "E3",
        "picture_change": "n/a", "reason": "relativistic spin-spin couplings are not implemented",
        "tests": [], "manual": "guide: magnetic properties"},
    "gtensor": {
        "option": "--gtensor", "methods": FOUR_C_METHODS, "hamiltonians": ("dc",), "status": "available",
        "evidence": "E2", "picture_change": "not needed (four-component operators)",
        "reason": "four-component dhf/dks Kramers doublets (spin-orbit coupling to all orders)",
        "tests": [], "manual": "guide: EPR"},
    "hyperfine": {
        "option": "--hyperfine", "methods": FOUR_C_METHODS + ("uhf", "uks"), "hamiltonians": ("dc", "nr"),
        "status": "available", "evidence": "E2", "picture_change": "not needed (4c) / n/a (nr)",
        "reason": "four-component dhf/dks or nonrelativistic uhf/uks states",
        "tests": [], "manual": "guide: EPR"},
    "current_density": {
        "option": "--current-density", "methods": SCALAR_METHODS + ("dhf", "dks"),
        "hamiltonians": NR + ("sfx2c1e", "dkh1", "dkh2", "dkh3", "dkh4", "dkh5", "dc"), "status": "available",
        "evidence": "E3",
        "picture_change": "scalar-relativistic route: not applied to the magnetic operators, no spin-orbit; 4c DHF: "
                          "none needed (four-component current operator, RMB London spinors, spin-orbit included); 4c DKS: the same with "
                          "the coupled multicollinear XC response",
        "reason": "nonrelativistic and scalar-relativistic rhf/uhf/rks/uks states, and closed-shell four-component "
                  "Dirac-Coulomb DHF and DKS (the fully relativistic current is four-component: --method dhf or dks; LDA/GGA/global hybrids); not two-component "
                  "(X2C/ZORA with spin-orbit) or open-shell 4c",
        "tests": ["tests/unit/test_currents*.py"], "manual": "theory: induced currents"},
    "fde": {
        "option": "--fde", "methods": SCALAR_METHODS, "hamiltonians": ALL_HAMILTONIANS, "status": "available",
        "evidence": "E2", "picture_change": "n/a", "reason": "rhf/uhf/rks/uks subsystems",
        "tests": [], "manual": "guide: embedding"},
}


# picture change of property operators per Hamiltonian family (audit 4.6): transformed / exact (finite field or
# four-component) / not transformed / not applicable. Read with the table above: an operator not transformed in a
# 2c picture carries a picture-change error of the order of the relativistic effect on that property.
OPERATORS = {
    "density and every real-space field (QTAIM, ELF, NCI, charges)": {
        "x2c/sfx2c": "transformed (4c density rebuilt with the decoupling X, R)",
        "dkh": "transformed with the exact one-electron (sfX2C) decoupling of the same potential",
        "zora": "orbital-wise reconstruction (not a linear map)", "4c": "exact", "nr": "n/a"},
    "dipole moment and transition dipoles (UV-Vis oscillator strengths)": {
        "x2c/sfx2c": "transformed (r_LL + X^+ r_SS X)", "dkh": "transformed (exact one-electron decoupling)",
        "zora": "not transformed", "4c": "exact", "nr": "n/a"},
    "finite-field dipole and polarizability": {
        "x2c/sfx2c": "exact (field before decoupling)", "dkh": "exact (field before decoupling)",
        "zora": "exact (field before decoupling)", "4c": "exact", "nr": "n/a"},
    "electric field gradient": {
        "x2c/sfx2c": "transformed (through the 4c density)", "dkh": "transformed (through the 4c density)",
        "zora": "orbital-wise reconstruction", "4c": "exact", "nr": "n/a"},
    "magnetic operators (current density, NMR, magnetizability)": {
        "x2c/sfx2c": "not transformed (scalar-relativistic current only; no spin-orbit)",
        "dkh": "not transformed (scalar-relativistic current only)", "zora": "not implemented",
        "4c": "g-tensor and hyperfine only (4c operators)", "nr": "n/a"},
}


def _dc(method, hamiltonian):
    return "dc" if method in FOUR_C_METHODS else hamiltonian


def allowed(key, method, hamiltonian):
    c = CAPABILITIES[key]
    return method in c["methods"] and _dc(method, hamiltonian) in c["hamiltonians"]


def check(args):
    """The first refusal for these options and this state, as a message, or None."""
    m, h = args.method, getattr(args, "hamiltonian", "nr")
    for key, c in CAPABILITIES.items():
        if not getattr(args, key, None):
            continue
        if not allowed(key, m, h):
            state = m if m in FOUR_C_METHODS or h == "nr" else f"{m} with {h}"
            return f"{c['option']}: {c['reason']} (this run: {state}; accepted: methods {', '.join(c['methods'])}" \
                   f"; Hamiltonians {', '.join(c['hamiltonians'])})"
    return None


def markdown():
    rows = ["| Option | Methods | Hamiltonians | Status | Evidence | Picture change | When refused |",
            "|---|---|---|---|---|---|---|"]
    for c in CAPABILITIES.values():
        rows.append(f"| `{c['option']}` | {', '.join(c['methods'])} | {', '.join(c['hamiltonians'])} | {c['status']} "
                    f"| {c['evidence']} | {c['picture_change']} | {c['reason']} |")
    return "\n".join(rows) + "\n"


def operators_markdown():
    fam = ("nr", "x2c/sfx2c", "dkh", "zora", "4c")
    rows = ["| Operator | " + " | ".join(fam) + " |", "|---" * (len(fam) + 1) + "|"]
    for op, d in OPERATORS.items():
        rows.append(f"| {op} | " + " | ".join(d.get(f, "") for f in fam) + " |")
    return "\n".join(rows) + "\n"


def latex():
    esc = lambda s: (str(s).replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")   # noqa: E731
                     .replace("--", "-{}-"))
    R = r">{\raggedright\arraybackslash}"
    out = [r"\begin{longtable}{" + "".join(R + f"p{{{w}cm}}" for w in (2.9, 2.4, 2.9, 1.5, 0.7, 4.4)) + "}",
           r"\toprule",
           r"Option & Methods & Hamiltonians & Status & Ev. & When refused \\", r"\midrule", r"\endhead"]
    for c in CAPABILITIES.values():
        out.append(rf"\texttt{{{esc(c['option'])}}} & {esc(', '.join(c['methods']))} & "
                   rf"{esc(', '.join(c['hamiltonians']))} & {esc(c['status'])} & {c['evidence']} & {esc(c['reason'])} \\")
    out += [r"\bottomrule", r"\end{longtable}"]
    return "\n".join(out) + "\n"


def operators_latex():
    esc = lambda s: str(s).replace("_", r"\_").replace("^+", r"$^+$")   # noqa: E731
    fam = ("x2c/sfx2c", "dkh", "zora", "4c")
    R = r">{\raggedright\arraybackslash}"
    out = [r"\begin{longtable}{" + "".join(R + f"p{{{w}cm}}" for w in (3.4, 3.4, 3.2, 2.4, 2.4)) + "}",
           r"\toprule",
           r"Operator & X2C, sfX2C & DKH1--5 & ZORA & 4c \\", r"\midrule", r"\endhead"]
    for op, d in OPERATORS.items():
        out.append(esc(op) + " & " + " & ".join(esc(d.get(f, "")) for f in fam) + r" \\")
    out += [r"\bottomrule", r"\end{longtable}"]
    return "\n".join(out) + "\n"


def write_docs(folder):
    """docs/generated/capabilities.tex and capabilities_operators.tex (tools/sync_docs.py and the tests call it)."""
    from pathlib import Path
    f = Path(folder)
    f.mkdir(parents=True, exist_ok=True)
    (f / "capabilities.tex").write_text(latex())
    (f / "capabilities_operators.tex").write_text(operators_latex())
    return f


def main(argv=None):
    ap = argparse.ArgumentParser(prog="catrina-capabilities", description=__doc__.split("\n\n")[0])
    ap.add_argument("--markdown", action="store_true")
    ap.add_argument("--latex", action="store_true")
    a = ap.parse_args(argv)
    sys.stdout.write(latex() if a.latex else markdown() + "\n" + operators_markdown())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
