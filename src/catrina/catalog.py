"""Catalogue of every quantity CATRINA reports, and the tables built from it.

One entry per property: its key, the name shown in the interface, its LaTeX form, its unit
(with conversions where a choice of unit makes sense), the help key of its explanation and the
function that reads it from the result records.  The Table window, the manual's tables of
properties and the tests all use this one list, so a property is described in one place only.

Kinds of objects:
    atoms   atoms and non-nuclear attractors (integrated basin properties)
    cps     critical points of rho: (3,-3) at nuclei (NCP), NNA, BCP, RCP, CCP
    lcps    critical points of L = -lap(rho) around chosen atoms
    rings   critical rings of linear molecules (degenerate critical points of rank 2)
    pairs   atom pairs (delocalization indices)
"""
from __future__ import annotations

import csv
import io
import math
from dataclasses import dataclass, field
from typing import Callable

# CODATA 2018 (the values ORCA 6 and PySCF 2.x use)
BOHR_A = 0.529177210903
HARTREE_KJMOL = 2625.4996394799
HARTREE_KCALMOL = 627.5094740631
HARTREE_EV = 27.211386245988
AU_DEBYE = 2.541746473

UNIT_CHOICES = {
    "length": [("bohr", 1.0, "bohr"), ("Å", BOHR_A, r"\AA")],
    "volume": [("bohr³", 1.0, r"bohr$^3$"), ("Å³", BOHR_A ** 3, r"\AA$^3$")],
    "energy": [("Eₕ", 1.0, r"$E_\mathrm{h}$"), ("kJ/mol", HARTREE_KJMOL, r"kJ\,mol$^{-1}$"),
               ("kcal/mol", HARTREE_KCALMOL, r"kcal\,mol$^{-1}$"), ("eV", HARTREE_EV, "eV")],
    "dipole": [("e·bohr (au)", 1.0, r"$e\,a_0$"), ("D", AU_DEBYE, "D")],
}

KINDS = {"atoms": "Atoms", "cps": "Critical points of ρ", "lcps": "Laplacian critical points",
         "rings": "Critical rings", "pairs": "Atom pairs"}


@dataclass
class Prop:
    key: str
    label: str                       # interface name (Unicode)
    tex: str                         # LaTeX column header
    unit: str = ""                   # fixed unit text, or a key of UNIT_CHOICES
    help: str | None = None          # key in catrina.helptext.HELP
    get: Callable | None = None      # record -> value (au); default: record[key]
    default: bool = False            # ticked when the window opens
    text: bool = False               # not a number

    def value(self, rec: dict):
        try:
            v = self.get(rec) if self.get is not None else rec.get(self.key)
        except (KeyError, IndexError, TypeError, ValueError, ZeroDivisionError):
            return None
        if v is None:
            return None
        if self.text:
            return str(v)
        try:
            f = float(v)
        except (TypeError, ValueError):
            return str(v)
        return f if math.isfinite(f) else None


def _xyz(i, key="position_bohr"):
    return lambda r: r[key][i]


def _ev(i):
    return lambda r: r["eigenvalues"][i]


def _num(r, k):
    v = r.get(k)
    return None if v in (None, "") else float(v)


# ---------------------------------------------------------------------------------- atoms
ATOM_PROPS = [
    Prop("label", "Atom", "Atom", text=True, default=True),
    Prop("element", "Element", "Element", text=True),
    Prop("x", "x", "$x$", "length", get=_xyz(0)),
    Prop("y", "y", "$y$", "length", get=_xyz(1)),
    Prop("z", "z", "$z$", "length", get=_xyz(2)),
    Prop("charge_e", "q(A)", "$q(\\Omega)$", "e", "charge_e", default=True),
    Prop("population_e", "N(A)", "$N(\\Omega)$", "e", "population_e", default=True),
    Prop("LI", "λ(A)", "$\\lambda(\\Omega)$", "e", "LI", default=True),
    Prop("percent_loc", "%loc", "\\%loc", "%", "percent_loc"),
    Prop("DI_sum", "Σ δ(A,B)", "$\\sum_{B}\\delta(\\Omega,B)$", "e", "DI_sum", default=True),
    Prop("DI_delocalized_population", "½ Σ δ(A,B)", "$\\tfrac12\\sum_{B}\\delta(\\Omega,B)$", "e", "DI_sum"),
    Prop("percent_deloc_total", "%deloc", "\\%deloc", "%", "percent_loc"),
    Prop("volume_rho_0p001_bohr3", "V(A), ρ ≥ 0.001", "$V_{0.001}(\\Omega)$", "volume", "volume_rho001",
         default=True),
    Prop("volume_grid_domain_bohr3", "V(A) in the integration domain", "$V_\\mathrm{dom}(\\Omega)$", "volume",
         "volume_domain"),
    Prop("DelSqRho_integral", "∫ ∇²ρ dτ", "$\\int_\\Omega\\nabla^2\\rho\\,d\\tau$", "au", "L_A"),
    Prop("L_A", "L(A) = −¼ ∫ ∇²ρ dτ", "$L(\\Omega)$", "au", "L_A"),
    Prop("G_A", "G(A)", "$G(\\Omega)$", "energy", "G_A"),
    Prop("K_A", "K(A)", "$K(\\Omega)$", "energy", "G_A"),
    Prop("T_A", "T(A), Dirac", "$T_\\mathrm{D}(\\Omega)$", "energy", "T_A"),
    Prop("mu_intra_magnitude", "|μ_intra(A)|", "$|\\mu_\\mathrm{intra}(\\Omega)|$", "dipole", "mu_intra"),
    Prop("mu_intra_x", "μ_intra,x", "$\\mu_{\\mathrm{intra},x}$", "dipole", "mu_intra"),
    Prop("mu_intra_y", "μ_intra,y", "$\\mu_{\\mathrm{intra},y}$", "dipole", "mu_intra"),
    Prop("mu_intra_z", "μ_intra,z", "$\\mu_{\\mathrm{intra},z}$", "dipole", "mu_intra"),
    Prop("mu_bond_magnitude", "|μ_bond(A)|", "$|\\mu_\\mathrm{bond}(\\Omega)|$", "dipole", "mu_bond"),
    Prop("mu_total_magnitude", "|μ(A)|", "$|\\mu(\\Omega)|$", "dipole", "mu_bond"),
    Prop("rho_nucleus", "ρ at the nucleus", "$\\rho(\\mathbf{R}_\\Omega)$", "e bohr⁻³", "rho"),
    Prop("laplacian_nucleus", "∇²ρ at the nucleus", "$\\nabla^2\\rho(\\mathbf{R}_\\Omega)$", "e bohr⁻⁵",
         "laplacian"),
    Prop("LI_DI_closure_error", "|λ + ½Σδ − N|", "$|\\lambda+\\frac12\\sum\\delta-N|$", "e", "closure"),
    Prop("N_variance", "σ²(N_A)", "$\\sigma^2(N_\\Omega)$", "e", "variance"),
    Prop("LI_DI_method", "LI/DI method", "LI/DI method", text=True, help="correlated_sharing"),
    Prop("LI_muller", "λ(A), Müller", "$\\lambda_\\mathrm{M}(\\Omega)$", "e", "correlated_sharing"),
    Prop("LI_1rdm", "λ(A), 1-RDM formula", "$\\lambda_{\\gamma}(\\Omega)$", "e", "correlated_sharing"),
    Prop("M_x", "M_x(A)", "$M_x(\\Omega)$", "e", "magnetization"),
    Prop("M_y", "M_y(A)", "$M_y(\\Omega)$", "e", "magnetization"),
    Prop("M_z", "M_z(A)", "$M_z(\\Omega)$", "e", "magnetization"),
    Prop("M_norm", "|M(A)|", "$|\\mathbf{M}(\\Omega)|$", "e", "magnetization"),
    Prop("M_axis", "M(A) along M", "$M_\\parallel(\\Omega)$", "e", "magnetization"),
]

# ------------------------------------------------------------------- critical points of rho
CP_PROPS = [
    Prop("cp_id", "CP", "CP", text=True, default=True),
    Prop("type", "Type", "Type", text=True, default=True),
    Prop("atoms_text", "Atoms", "Atoms", text=True, default=True, help="bond_path"),
    Prop("x", "x", "$x$", "length", get=_xyz(0)),
    Prop("y", "y", "$y$", "length", get=_xyz(1)),
    Prop("z", "z", "$z$", "length", get=_xyz(2)),
    Prop("rho", "ρ", "$\\rho$", "e bohr⁻³", "rho", default=True),
    Prop("laplacian", "∇²ρ", "$\\nabla^2\\rho$", "e bohr⁻⁵", "laplacian", default=True),
    Prop("gradient_norm", "|∇ρ|", "$|\\nabla\\rho|$", "e bohr⁻⁴", "grad_norm"),
    Prop("lambda1", "λ₁", "$\\lambda_1$", "e bohr⁻⁵", "eigenvalues", get=_ev(0)),
    Prop("lambda2", "λ₂", "$\\lambda_2$", "e bohr⁻⁵", "eigenvalues", get=_ev(1)),
    Prop("lambda3", "λ₃", "$\\lambda_3$", "e bohr⁻⁵", "eigenvalues", get=_ev(2)),
    Prop("ellipticity", "ε", "$\\varepsilon$", "", "ellipticity", default=True),
    Prop("lambda1_over_lambda3", "|λ₁|/λ₃", "$|\\lambda_1|/\\lambda_3$", "", "lambda_ratio"),
    Prop("G_lagrangian_kinetic", "G", "$G$", "Eₕ bohr⁻³", "G", default=True),
    Prop("K_hamiltonian_kinetic", "K", "$K$", "Eₕ bohr⁻³", "K"),
    Prop("V_potential_local_virial_NR", "V", "$V$", "Eₕ bohr⁻³", "V", default=True),
    Prop("H_total_energy_local_virial_NR", "H = G + V", "$H$", "Eₕ bohr⁻³", "H", default=True),
    Prop("abs_V_over_G", "|V|/G", "$|V|/G$", "", "abs_V_over_G"),
    Prop("G_over_rho", "G/ρ", "$G/\\rho$", "Eₕ e⁻¹", "G"),
    Prop("H_over_rho", "H/ρ", "$H/\\rho$", "Eₕ e⁻¹", "H"),
    Prop("T_dirac_kinetic", "T_D (Dirac)", "$t_\\mathrm{D}$", "Eₕ bohr⁻³", "T_dirac"),
    Prop("rho_large_component", "ρ_L (large component)", "$\\rho_L$", "e bohr⁻³", "rho_small"),
    Prop("rho_small_component", "ρ_S (small component)", "$\\rho_S$", "e bohr⁻³", "rho_small"),
    Prop("spin_density_norm", "|m| (spin magnetization)", "$|\\mathbf{m}|$", "e bohr⁻³", "spin_density"),
    Prop("spin_density_axis", "m along M", "$m_\\parallel$", "e bohr⁻³", "spin_density"),
    Prop("bond_path_length_bohr", "Bond path length", "$R_\\mathrm{bp}$", "length", "bond_path"),
    Prop("geometric_bond_length_bohr", "Internuclear distance", "$R_{AB}$", "length", "bond_path"),
    Prop("bond_path_minus_geometric_bohr", "Path − distance", "$R_\\mathrm{bp}-R_{AB}$", "length", "bond_path"),
    Prop("distance_to_atom_i_bohr", "Distance to atom 1", "$d_1$", "length", "bond_path"),
    Prop("distance_to_atom_j_bohr", "Distance to atom 2", "$d_2$", "length", "bond_path"),
    Prop("displacement_from_nucleus_bohr", "Distance to the nucleus", "$|\\mathbf{r}_c-\\mathbf{R}|$", "length",
         "NCP"),
    Prop("interaction_class", "Interaction", "Interaction", text=True, help="abs_V_over_G"),
]

# --------------------------------------------------------------------- Laplacian CPs
LCP_PROPS = [
    Prop("id", "LCP", "LCP", text=True, default=True),
    Prop("atom", "Atom", "Atom", text=True, default=True),
    Prop("type_text", "Type", "Type", text=True, default=True, help="LCP_CC"),
    Prop("bonding", "Bonded / nonbonded", "Bonding", text=True, default=True, help="LCP_CC"),
    Prop("r_bohr", "r from the nucleus", "$r$", "length", default=True),
    Prop("L_au", "L = −∇²ρ", "$L$", "e bohr⁻⁵", "neg_laplacian", default=True),
    Prop("L_e_per_A5", "L (e Å⁻⁵)", "$L$ (e\\,\\AA$^{-5}$)", "e Å⁻⁵", "neg_laplacian"),
    Prop("rho_au", "ρ", "$\\rho$", "e bohr⁻³", "rho", default=True),
    Prop("grad_L_norm", "|∇L|", "$|\\nabla L|$", "e bohr⁻⁶", "neg_laplacian"),
    Prop("hL1", "curvature 1 of L", "$\\Lambda_1$", "e bohr⁻⁷", get=lambda r: r["hessian_L_eigenvalues"][0]),
    Prop("hL2", "curvature 2 of L", "$\\Lambda_2$", "e bohr⁻⁷", get=lambda r: r["hessian_L_eigenvalues"][1]),
    Prop("hL3", "curvature 3 of L", "$\\Lambda_3$", "e bohr⁻⁷", get=lambda r: r["hessian_L_eigenvalues"][2]),
    Prop("nearest_atom", "Nearest bonded atom", "Nearest", text=True, get=lambda r: r["nearest_bond"]["atom"]),
    Prop("nearest_angle", "Angle to that bond", "$\\theta$", "°", get=lambda r: r["nearest_bond"]["angle_deg"]),
    Prop("x", "x", "$x$", "length", get=_xyz(0)),
    Prop("y", "y", "$y$", "length", get=_xyz(1)),
    Prop("z", "z", "$z$", "length", get=_xyz(2)),
]

# --------------------------------------------------------------------- critical rings
RING_PROPS = [
    Prop("id", "Ring", "Ring", text=True, default=True),
    Prop("kind", "Kind", "Kind", text=True, default=True, help="critical_ring"),
    Prop("radius_bohr", "Radius", "$r_\\mathrm{ring}$", "length", "critical_ring", default=True),
    Prop("z_bohr", "Position on the axis", "$z$", "length", "critical_ring", default=True),
    Prop("rho", "ρ", "$\\rho$", "e bohr⁻³", "rho", default=True),
    Prop("laplacian", "∇²ρ", "$\\nabla^2\\rho$", "e bohr⁻⁵", "laplacian", default=True),
    Prop("links_text", "Links", "Links", text=True),
]

# --------------------------------------------------------------------- atom pairs
PAIR_PROPS = [
    Prop("pair", "Pair", "Pair", text=True, default=True),
    Prop("distance_bohr", "Distance", "$R_{AB}$", "length", default=True),
    Prop("bonded", "Bond path", "Bond path", text=True, default=True, help="bond_path"),
    Prop("DI", "δ(A,B)", "$\\delta(A,B)$", "e", "DI_pair", default=True),
    Prop("DI_over_2", "δ(A,B)/2", "$\\delta(A,B)/2$", "e", "DI_pair"),
    Prop("percent_deloc_i", "%deloc of A", "\\%deloc$_A$", "%", "DI_pair"),
    Prop("percent_deloc_j", "%deloc of B", "\\%deloc$_B$", "%", "DI_pair"),
    Prop("DI_muller", "δ(A,B), Müller", "$\\delta_\\mathrm{M}(A,B)$", "e", "correlated_sharing"),
    Prop("DI_1rdm", "δ(A,B), 1-RDM formula", "$\\delta_{\\gamma}(A,B)$", "e", "correlated_sharing"),
]

PROPS = {"atoms": ATOM_PROPS, "cps": CP_PROPS, "lcps": LCP_PROPS, "rings": RING_PROPS, "pairs": PAIR_PROPS}

CP_ORDER = {"NCP": 0, "NNA": 1, "BCP": 2, "RCP": 3, "CCP": 4}
CP_GROUP = {"NCP": "Nuclear critical points (3,−3)", "NNA": "Non-nuclear attractors (3,−3)",
            "BCP": "Bond critical points (3,−1)", "RCP": "Ring critical points (3,+1)",
            "CCP": "Cage critical points (3,+3)"}
LCP_GROUP = {"CC": "charge concentrations (3,−3)", "saddle(3,-1)": "saddles (3,−1)",
             "saddle(3,+1)": "holes (3,+1)", "CD": "minima of L (3,+3)", "CC ring": "rings of CC",
             "saddle ring": "rings of saddles", "CD ring": "rings of minima"}


@dataclass
class Obj:
    kind: str
    oid: str          # unique within its kind
    group: str        # where it sits in the object tree
    rec: dict = field(default_factory=dict)


def collect(results, lcps: dict | None = None) -> dict[str, list[Obj]]:
    """Every object of a result that can go in a table, by kind."""
    out = {k: [] for k in PROPS}
    nodes = list(getattr(results, "nodes", []) or [])
    labels = [n.get("label", str(i)) for i, n in enumerate(nodes)]
    props = getattr(results, "atoms_props", {}) or {}
    for i, n in enumerate(nodes):
        rec = dict(n)
        rec.update(props.get(n.get("label"), {}) or {})
        rec["label"] = n.get("label")
        rec.setdefault("position_bohr", n.get("position_bohr"))
        grp = "Non-nuclear attractors" if n.get("element") == "NNA" else "Atoms"
        out["atoms"].append(Obj("atoms", rec["label"], grp, rec))
    cps = sorted(getattr(results, "critical_points", []) or [],
                 key=lambda c: (CP_ORDER.get(c.get("type"), 9), c.get("cp_id", "")))
    for c in cps:
        rec = dict(c)
        if c.get("bond"):
            rec["atoms_text"] = c["bond"]
        elif c.get("type") in ("NCP", "NNA") and c.get("nearest_atoms"):
            rec["atoms_text"] = c["nearest_atoms"][0] if c.get("type") == "NCP" else "—"
        elif c.get("atoms"):
            rec["atoms_text"] = "-".join(labels[a] if isinstance(a, int) and a < len(labels) else str(a)
                                         for a in c["atoms"])
        out["cps"].append(Obj("cps", c.get("cp_id", "?"), CP_GROUP.get(c.get("type"), c.get("type", "?")), rec))
    src = lcps if lcps is not None else (getattr(results, "laplacian_cps", {}) or {})
    for lab in sorted(src, key=lambda s: labels.index(s) if s in labels else 10 ** 6):
        order = {t: i for i, t in enumerate(LCP_GROUP)}
        for c in sorted(src[lab].get("cps", []), key=lambda c: (order.get(c.get("type"), 9), c.get("r_bohr", 0))):
            rec = dict(c)
            rec["atom"] = lab
            rec["type_text"] = LCP_GROUP.get(c.get("type"), c.get("type"))
            rec["bonding"] = c.get("bonding") or ("—" if c.get("type") != "CC" else "")
            out["lcps"].append(Obj("lcps", c.get("id", "?"), f"{lab} · {LCP_GROUP.get(c.get('type'), c.get('type'))}",
                                   rec))
    for q in getattr(results, "critical_rings", []) or []:
        rec = dict(q)
        rec["links_text"] = " – ".join(str(x) for x in q.get("links") or [])
        out["rings"].append(Obj("rings", str(q.get("id", "ring")), "Critical rings", rec))
    bonded = set()
    for bp in getattr(results, "bond_paths", []) or []:
        a = bp.get("atoms") or []
        if len(a) == 2:
            bonded.add(tuple(sorted(int(x) for x in a)))
    for p in getattr(results, "pairs", []) or []:
        try:
            i, j = int(p["atom_i"]), int(p["atom_j"])
        except (KeyError, TypeError, ValueError):
            continue
        li = labels[i] if i < len(labels) else str(i + 1)
        lj = labels[j] if j < len(labels) else str(j + 1)
        rec = dict(p)
        rec["pair"] = f"{li}–{lj}"
        rec["bonded"] = "yes" if (min(i, j), max(i, j)) in bonded else "no"
        out["pairs"].append(Obj("pairs", rec["pair"], "Atom pairs", rec))
    return out


def unit_factor(unit: str, choice: dict[str, int]) -> tuple[float, str, str]:
    """(factor, unit shown, unit in LaTeX) for a property unit and the chosen unit system."""
    if unit in UNIT_CHOICES:
        name, f, tex = UNIT_CHOICES[unit][choice.get(unit, 0)]
        return f, name, tex
    tex = {"e bohr⁻³": r"$e\,a_0^{-3}$", "e bohr⁻⁴": r"$e\,a_0^{-4}$", "e bohr⁻⁵": r"$e\,a_0^{-5}$",
           "e bohr⁻⁶": r"$e\,a_0^{-6}$", "e bohr⁻⁷": r"$e\,a_0^{-7}$", "Eₕ bohr⁻³": r"$E_\mathrm{h}\,a_0^{-3}$",
           "Eₕ e⁻¹": r"$E_\mathrm{h}\,e^{-1}$", "e Å⁻⁵": r"$e\,$\AA$^{-5}$", "%": r"\%", "°": r"$^\circ$",
           "au": "au", "e": "$e$"}.get(unit, unit)
    return 1.0, unit, tex


@dataclass
class Table:
    kind: str
    columns: list           # [(Prop, unit shown, unit tex)]
    rows: list              # [[value...]] (floats already converted, str, or None)

    def header(self, with_units=True) -> list[str]:
        return [p.label + (f" ({u})" if with_units and u else "") for p, u, _ in self.columns]


def build(kind: str, objs: list[Obj], keys: list[str], units: dict[str, int] | None = None) -> Table:
    units = units or {}
    plist = {p.key: p for p in PROPS[kind]}
    cols = []
    for k in keys:
        p = plist[k]
        f, u, ut = unit_factor(p.unit, units)
        cols.append((p, u, ut, f))
    rows = []
    for o in objs:
        row = []
        for p, _u, _ut, f in cols:
            v = p.value(o.rec)
            row.append(v * f if isinstance(v, float) else v)
        rows.append(row)
    return Table(kind, [(p, u, ut) for p, u, ut, _ in cols], rows)


def fmt(v, mode="fixed", digits=6) -> str:
    if v is None:
        return ""
    if isinstance(v, str):
        return v
    if mode == "scientific":
        return f"{v:.{digits}e}"
    if mode == "significant":
        return f"{v:.{digits}g}"
    if abs(v) >= 10 ** 9:
        return f"{v:.{max(1, digits - 1)}e}"
    if abs(v) < 0.5 * 10 ** (-digits):
        return f"{0.0:.{digits}f}"        # no '-0.000000' for round-off noise
    return f"{v:.{digits}f}"


def to_delimited(t: Table, sep=",", mode="fixed", digits=6) -> str:
    buf = io.StringIO()
    w = csv.writer(buf, delimiter=sep, lineterminator="\n")
    w.writerow(t.header())
    for r in t.rows:
        w.writerow([fmt(v, mode, digits) for v in r])
    return buf.getvalue()


def to_csv(t: Table, full_precision=True, mode="fixed", digits=6) -> str:
    """CSV for other programs: full double precision unless asked otherwise."""
    if not full_precision:
        return to_delimited(t, ",", mode, digits)
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(t.header())
    for r in t.rows:
        w.writerow(["" if v is None else (repr(v) if isinstance(v, float) else v) for v in r])
    return buf.getvalue()


def _tex_escape(s: str) -> str:
    rep = {"&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}",
           "~": r"\textasciitilde{}", "^": r"\textasciicircum{}", "–": "--", "—": "---", "·": r"$\cdot$",
           "−": "$-$", "≥": r"$\geq$", "Å": r"\AA{}"}
    return "".join(rep.get(ch, ch) for ch in s)


def to_latex(t: Table, mode="fixed", digits=6, caption="", label="") -> str:
    """A booktabs table (needs \\usepackage{booktabs} in the preamble)."""
    al = "".join("l" if p.text else "r" for p, _u, _t in t.columns)
    head = " & ".join(p.tex for p, _u, _t in t.columns) + r" \\"
    units = " & ".join(("(" + ut + ")") if ut else "" for _p, _u, ut in t.columns) + r" \\"
    lines = [r"\begin{table}[htbp]", r"\centering"]
    if caption:
        lines.append(r"\caption{" + _tex_escape(caption) + "}")
    if label:
        lines.append(r"\label{" + label + "}")
    lines += [r"\begin{tabular}{" + al + "}", r"\toprule", head]
    if any(ut for _p, _u, ut in t.columns):
        lines.append(units)
    lines.append(r"\midrule")
    for r in t.rows:
        cells = []
        for (p, _u, _t), v in zip(t.columns, r):
            s = fmt(v, mode, digits)
            if isinstance(v, float):
                if "e" in s:
                    m, e = s.split("e")
                    s = f"${m}\\times10^{{{int(e)}}}$"
                elif s.startswith("-"):
                    s = "$-$" + s[1:]
            else:
                s = _tex_escape(s)
            cells.append(s)
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines) + "\n"


def to_markdown(t: Table, mode="fixed", digits=6) -> str:
    h = t.header()
    out = ["| " + " | ".join(h) + " |", "|" + "|".join(":--" if p.text else "--:" for p, _u, _t in t.columns) + "|"]
    for r in t.rows:
        out.append("| " + " | ".join(fmt(v, mode, digits) for v in r) + " |")
    return "\n".join(out) + "\n"


def selftest(results) -> list[str]:
    """Problems found when every property of every object is read (empty list = all good)."""
    bad = []
    objs = collect(results)
    for kind, lst in objs.items():
        for p in PROPS[kind]:
            if not p.text and p.unit and p.unit not in UNIT_CHOICES and unit_factor(p.unit, {})[2] == p.unit \
                    and p.unit not in ("au",):
                bad.append(f"{kind}.{p.key}: unit {p.unit!r} has no LaTeX form")
        if lst:
            t = build(kind, lst, [p.key for p in PROPS[kind]])
            for p, _u, _t in t.columns:
                j = t.columns.index((p, _u, _t))
                if all(r[j] is None for r in t.rows) and p.default:
                    bad.append(f"{kind}.{p.key}: empty for every object")
    return bad
