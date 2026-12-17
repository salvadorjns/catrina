"""AIMAll-style QTAIM summary (.sum layout) written from the artifacts of a catrina-engine run.

The section order, headings, definitions and number format follow the ``.sum``/``.sumviz`` file of AIMAll (AIMSum),
so that a user who knows that file finds every block where it expects it:

    nuclear charges and coordinates -> some atomic properties -> integration checks -> atomic calculation data ->
    critical point analysis (NACP, BCP, RCP, CCP, with bond path and geometric lengths) -> Poincare-Hopf ->
    bond path angles -> virial/IQA atomic energies -> populations, LI, DI, %Loc, %Deloc -> D2 pair counts ->
    Feynman forces -> interatomic surfaces -> isodensity surfaces -> atomic volumes -> bond contributions ->
    atomic dipoles, quadrupoles, radial moments -> Ehrenfest forces and virial energies -> spin populations.

Honesty rule: a block whose quantity the four-component branch does not validate (IQA/virial atomic energies,
Feynman and Ehrenfest forces, isodensity-surface ESP, bond-resolved charges and dipoles, density-thresholded surface
areas, R-1/R-2 moments) is printed with its AIMAll heading, the reason and the route to obtain it, never with
invented numbers. Every block that is printed is computed from the engine's own JSON/CSV artifacts or, for the
purely geometric quantities (distances, angles, nuclear potential), from the coordinates.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

BOHR_A = 0.529177210903
PT = ["", "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne", "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar"]


def E(x, w=0):
    """AIMAll number format: ' 1.2345678901E+00' (leading blank for the sign)."""
    try:
        return f"{float(x): .10E}"
    except Exception:
        return "NA".rjust(17)


def _na(w=17):
    return "NA".rjust(w)


def _json(p):
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except Exception:
        return None


def _csv(p):
    try:
        with open(p, newline="", encoding="utf-8") as fh:
            return list(csv.DictReader(fh))
    except Exception:
        return []


def _fl(x, d=None):
    try:
        v = float(x)
        return d if v != v else v
    except Exception:
        return d


def _angle(a, b, c):
    """Angle A-B-C (degrees), vertex B."""
    u, v = np.asarray(a, float) - np.asarray(b, float), np.asarray(c, float) - np.asarray(b, float)
    nu, nv = np.linalg.norm(u), np.linalg.norm(v)
    if nu < 1e-12 or nv < 1e-12:
        return float("nan")
    return float(np.degrees(np.arccos(np.clip(u @ v / (nu * nv), -1, 1))))


def _head(title, defs=(), width=None):
    out = [title, "-" * (width or len(title))]
    out += list(defs)
    return out


def _rule(n):
    return "-" * n


class Data:
    """Everything the summary needs, read once from the state directory."""

    def __init__(self, art, sd, rows=None, energy=None, features=None, args=None):
        self.art, self.sd = Path(art), Path(sd)
        self.rows = rows or []
        self.energy = energy
        self.features = features or {}
        self.args = args
        ap = _json(self.sd / "atomic_properties.json") or {}
        self.meta = ap.get("metadata", {})
        self.atoms = ap.get("atoms", [])
        self.csv_atoms = _csv(self.sd / "atomic_properties.csv")
        self.n = len(self.atoms)
        self.labels = [a.get("label") or f"{a.get('element', 'X')}{i + 1}" for i, a in enumerate(self.atoms)]
        self.elem = [a.get("element", "X") for a in self.atoms]
        self.N = np.array([_fl(a.get("population_e"), 0.0) for a in self.atoms])
        self.q = np.array([_fl(a.get("charge_e"), 0.0) for a in self.atoms])
        self.Z = np.rint(self.N + self.q).astype(int)
        self.xyz = np.array([a.get("position_bohr") or [0, 0, 0] for a in self.atoms], float).reshape(-1, 3)
        self.pairs = _csv(self.sd / "delocalization_pairs.csv") or _csv(self.sd / "pair_DI.csv")
        self.graph = _json(self.sd / "molecular_graph.json") or {}
        self.cp_props = (_json(self.sd / "critical_point_properties.json") or {}).get("records", [])
        self.cp_raw = _json(self.sd / "critical_points.json") or []
        self.ias = _json(self.sd / "ias_surface_properties.json") or {}
        self.ext = _json(self.sd / "extended_atomic_properties.json") or {}
        self.quad = _json(self.sd / "quadrature_convergence.json")
        self.qc = self.meta.get("qc", {})
        self.bonded = set()
        for bp in self.graph.get("bond_paths", []):
            a = bp.get("atoms") or []
            if len(a) == 2:
                self.bonded.add(tuple(sorted(a)))

    # -- helpers -------------------------------------------------------------------------------------------
    def col(self, key, default=None):
        if self.csv_atoms and key in self.csv_atoms[0]:
            return [_fl(r.get(key), default) for r in self.csv_atoms]
        return [_fl(a.get(key), default) for a in self.atoms]

    def vec(self, prefix):
        src = self.csv_atoms if self.csv_atoms else self.atoms
        if not src:
            return np.full((self.n, 3), np.nan)
        return np.array([[_fl(r.get(f"{prefix}_{c}"), float("nan")) for c in "xyz"] for r in src], float)

    def eigvecs_for(self, pos):
        """Eigenvectors (columns) of the raw CP closest to ``pos`` (critical_points.json)."""
        best, bd = None, 1e9
        for c in self.cp_raw:
            d = np.linalg.norm(np.asarray(c["position"], float) - np.asarray(pos, float))
            if d < bd:
                best, bd = c, d
        if best is None or bd > 1e-3:
            return None
        return np.asarray(best["eigenvectors"], float).reshape(3, 3)

    @property
    def closed_shell(self):
        t = " ".join(r[2] for r in self.rows if "Molecule built" in r[2])
        return "spin=0" in t or not t


# ================================================================================ geometric helpers
def _cp_list(D):
    """CPs in AIMAll order: NACP, NNACP, BCP, RCP, CCP, each with the data needed for its block."""
    order = {"NCP": 0, "NNA": 1, "BCP": 2, "RCP": 3, "CCP": 4}
    recs = sorted(D.cp_props, key=lambda r: (order.get(r.get("type"), 9), (r.get("atoms") or [0])[0],
                                              (r.get("atoms") or [0, 0])[-1]))
    return recs


def _cp_type_string(D, r):
    t = r.get("type")
    at = r.get("atoms") or []
    lab = lambda k: D.labels[k] if 0 <= k < D.n else "?"
    if t == "NCP":
        return f"(3,-3) NACP {lab(at[0])}" if at else "(3,-3) NACP"
    if t == "NNA":
        return "(3,-3) NNACP"
    if t == "BCP":
        return "(3,-1) BCP " + " ".join(lab(k) for k in at)
    if t == "RCP":
        return "(3,+1) RCP " + " ".join(lab(k) for k in at)
    if t == "CCP":
        return "(3,+3) CCP " + " ".join(lab(k) for k in at)
    return f"({r.get('rank', 3)},{r.get('signature', 0):+d}) {t}"


def _path_for(D, atoms):
    for bp in D.graph.get("bond_paths", []):
        if sorted(bp.get("atoms") or []) == sorted(atoms):
            return bp
    return None


def _path_split(D, bp, bcp_pos, first, second):
    """Lengths of the bond path from the BCP to the nuclei ``first`` and ``second`` (bohr)."""
    pts = np.asarray(bp["points_bohr"], float)
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    k = int(np.argmin(np.linalg.norm(pts - np.asarray(bcp_pos, float), axis=1)))
    ends = bp["atoms"]  # pts[0] near ends[0]
    total = cum[-1]
    to_start, to_end = cum[k], total - cum[k]
    d = {ends[0]: to_start, ends[1]: to_end}
    return d.get(first, float("nan")), d.get(second, float("nan"))


def _tangent_at(D, bp, nucleus, dist=0.10):
    """Unit tangent of a bond path leaving ``nucleus``, from the path point ``dist`` bohr from the nucleus."""
    pts = np.asarray(bp["points_bohr"], float)
    if bp["atoms"][0] != nucleus:
        pts = pts[::-1]
    origin = D.xyz[nucleus]
    r = np.linalg.norm(pts - origin, axis=1)
    k = int(np.argmin(np.abs(r - dist)))
    if r[k] < 1e-6:
        k = min(len(pts) - 1, k + 1)
    v = pts[k] - origin
    return v / (np.linalg.norm(v) or 1.0)


# ================================================================================ sections
def header(D, stem, version, program):
    L = []
    L += [f"{program} QTAIM Summary (Version {version})", "Summary written in the layout of the AIMAll .sum file",
          "", f"Calculation:  {stem}", f"Artifacts:    {D.sd}", "",
          "Much of the Quantum Theory of Atoms in Molecules (QTAIM) is described in the book:",
          '  "Atoms in Molecules - A Quantum Theory"', "  R.F.W. Bader, Oxford University Press, Oxford, 1990", ""]
    L += ["Atomic units (a.u.) used throughout, except where stated otherwise", ""]
    dens = next((m for _, lev, m in D.rows if lev == "QTAIM" and "DENSITY PROVENANCE" in m), None)
    model = "Four-component Dirac-" + ("Coulomb-Breit" if D.features.get("dcb") else "Coulomb") + \
        " (relativistic), positive-energy electronic density"
    L.append(f"Model:  {model}")
    L.append("Restricted (Kramers-paired) wavefunction." if D.closed_shell else "Open-shell wavefunction.")
    nel = float(D.N.sum())
    L.append(f"  Number of electrons (from the integrated basin populations) = {nel:20.10f}")
    if D.closed_shell:
        L.append(f"  Number of Alpha electrons (half of the total, Kramers pairs)  = {nel / 2:20.10f}")
        L.append(f"  Number of Beta electrons (half of the total, Kramers pairs)   = {nel / 2:20.10f}")
    tgt = D.qc.get("electron_number_target")
    if tgt is not None:
        L.append(f"  Number of electrons (from the electronic structure)         = {float(tgt):20.10f}")
        L.append(f"  Number of electron pairs (N*(N-1)/2)                        = {float(tgt) * (float(tgt) - 1) / 2:20.10f}")
    if dens:
        L.append("  Density: " + dens.strip().splitlines()[0][:160])
    L.append("")
    return L


def nuclear_block(D):
    L = ["Nuclear Charges and Cartesian Coordinates:", _rule(79),
         "Atom      Charge                X                  Y                  Z", _rule(79)]
    for i in range(D.n):
        c = D.xyz[i]
        L.append(f"{D.labels[i]:<9s} {D.Z[i]:>4d}.0     {E(c[0])} {E(c[1])} {E(c[2])}")
    L.append(_rule(79))
    L.append("")
    return L


def atomic_props_block(D):
    K = np.array(D.col("K_A", float("nan")), float)
    Lag = np.array(D.col("L_A", float("nan")), float)
    mu = np.array(D.col("mu_intra_magnitude", float("nan")), float)
    Kmol = float(np.nansum(K))
    Emol = D.energy
    ratio = (Emol / Kmol) if (Emol is not None and Kmol) else None
    Ks = K * ratio if ratio is not None else np.full(D.n, np.nan)
    L = ["Some Atomic Properties:", "----------------------",
         "  q(A) = Net Charge of Atom A",
         "  L(A) = Lagrangian of Atom A = -(1/4) Times Atomic Integral of the Laplacian of the Electron Density",
         "  K(A) = Electronic Kinetic Energy of Atom A (Hamiltonian Form)",
         "  K_Scaled(A) = K(A) * E(Mol)/K(Mol) = Approximation to Virial-Based Total Energy of Atom A.",
         "  |Mu_Intra(A)| = Magnitude of Intraatomic Dipole Moment of Atom A"]
    L += [_rule(98), "Atom A          q(A)              L(A)              K(A)          K_Scaled(A)      |Mu_Intra(A)|", _rule(98)]
    for i in range(D.n):
        L.append(f"{D.labels[i]:<8s} {E(D.q[i])} {E(Lag[i])} {E(K[i])} {E(Ks[i])} {E(mu[i])}")
    L.append(_rule(98))
    L.append(f"{'Total':<8s} {E(D.q.sum())} {E(np.nansum(Lag))} {E(Kmol)} {E(np.nansum(Ks))}")
    L.append("")
    order = np.argsort(-np.abs(np.nan_to_num(Lag)))
    for rank, nm in ((0, "1st"), (1, "2nd")):
        if rank < D.n:
            k = order[rank]
            L.append(f"{nm} Largest |L(A)| = {abs(Lag[k]):.10E}, atom {D.labels[k]}")
    L.append("")
    qmol = float(D.q.sum())
    L.append(f"Molecular charge q(Mol) from the integrated populations:  {E(qmol)}")
    if Emol is not None:
        L.append(f"Molecular energy E(Mol) from the four-component SCF:      {E(Emol)}")
    else:
        L.append("Molecular energy E(Mol): not available in this run")
    L.append("Note.  K_Scaled(A) = (E(Mol)/K(Mol))*K(A). It is defined as in AIMAll; E(Mol) here is the four-component")
    L.append("       (Dirac) total energy, for which the nonrelativistic virial relation E = -T does not hold, so the")
    L.append("       column is only a bookkeeping number. Only use K_Scaled(A) data with caution.")
    L.append("")
    return L


def integration_block(D):
    L = []
    Lmax = float(np.nanmax(np.abs(D.col("L_A", 0.0)))) if D.n else 0.0
    nerr = abs(float(D.N.sum()) - float(D.qc.get("electron_number_target", D.N.sum())))
    if Lmax > 1e-3 or nerr > 1e-3:
        L.append("Note.  Potentially significant cumulative integration error.")
        L.append("")
    tgt = D.qc.get("electron_number_target")
    L.append(f"N_AIMInt(SumA)     = {float(D.N.sum()):17.6f}")
    L.append(f"N_Analytic(Mol)    = {float(tgt):17.6f}" if tgt is not None else "N_Analytic(Mol)    =                NA")
    L.append("")
    G = np.array(D.col("G_A", float("nan")), float)
    Kk = np.array(D.col("K_A", float("nan")), float)
    L.append(f"G_AIMInt(SumA)     = {np.nansum(G):17.6f}")
    L.append("G_Analytic(Mol)    =                NA   (relativistic analytic total is not exported; see K check)")
    L.append("")
    L.append(f"K_AIMInt(SumA)     = {np.nansum(Kk):17.6f}")
    L.append("K_Analytic(Mol)    =                NA")
    L.append("")
    L.append(f"L_AIMInt(SumA)     = {float(np.nansum(D.col('L_A', 0.0))):17.6f}")
    L.append(f"L_Analytic(Mol)    = {0.0:17.6f}")
    L.append("")
    L.append("VenT_AIMInt(SumA)  =                NA   (electron-nuclear attraction integrals are not computed)")
    L.append("")
    for k, label in (("PASS_electron_number", "electron number"), ("PASS_charge", "total charge"),
                     ("PASS_laplacian", "basin Laplacian (zero flux)"), ("PASS_LI_DI_closure", "LI/DI closure")):
        if k in D.qc:
            L.append(f"Gate {label:<32s}: {'PASS' if D.qc[k] else 'FAIL'}")
    L.append("")
    return L


def atomic_calc_block(D, stem):
    L = ["Some Information About the Atomic Calculations:", "-" * 45,
         '  Time(sec) = "Elapsed User Time", in Seconds, for Atom A',
         "  BIM = Basin Integration Method (here: adaptive ray-based IAS + radial/angular quadrature)",
         "  OAQ = Angular Quadrature Outside of the Inner (beta) Region (polar x azimuthal points)",
         "  ORQ = Radial Quadrature Order Outside of the Inner Region",
         "  IAQ = Angular Quadrature Inside of the Inner Region",
         "  IRQ = Radial Quadrature Order Inside of the Inner Region",
         "  MIR = Maximum Integration Radius (bohr)", _rule(100),
         "Atom A      Time(sec)   NProc    BIM         OAQ               ORQ             IAQ     IRQ       MIR", _rule(100)]
    q0 = (D.quad or [{}])[0] if isinstance(D.quad, list) else (D.quad or {})
    fr = q0.get("fixed_resolution", {}) if isinstance(q0, dict) else {}
    npol, naz = fr.get("npolar"), fr.get("nazimuth")
    oaq = f"{int(npol) * int(naz)}({npol}x{naz})" if npol and naz else "NA"
    rin, rout = fr.get("inner_radial_order"), fr.get("outer_radial_order")
    mir = None
    for f in sorted(D.sd.glob("ias_shell_extension_*.json")):
        try:
            mir = max(mir or 0.0, float(f.stem.split("_")[-1]))
        except Exception:
            pass
    mir_s = f"{mir:.2f}" if mir else "NA"
    nproc = "NA"
    import re as _re
    for _, lev, m in D.rows:
        mm = _re.search(r"ray geometry precompute:.*?workers=(\d+)", m)
        if mm and lev == "QTAIM":
            nproc = mm.group(1)
            break
    for i in range(D.n):
        L.append(f"{D.labels[i]:<10s} {'NA':>7s} {nproc:>7s}    {'IAS-rays':<12s}{oaq:<16s}{str(rout or 'NA'):>6s}"
                 f"{oaq:>16s}{str(rin or 'NA'):>8s}{mir_s:>10s}")
    L.append("")
    return L


CP_LEGEND = [
    "Electron Density Critical Point Analysis of Molecular Structure:", "-" * 63,
    "  NACP = Nuclear Attractor Critical Point", "  NNACP = Non-Nuclear Attractor Critical Point",
    "  BCP = Bond Critical Point", "  RCP = Ring Critical Point", "  CCP = Cage Critical Point",
    "  Rho = Electron Density", "  GradRho = Gradient of Electron Density",
    "  HessRho_EigVals = Eigenvalues of the Hessian of Rho, Ascending Order",
    "  HessRho_EigVecs = Eigenvectors of the Hessian of Rho",
    "  DelSqRho = Laplacian of Rho = Trace of Hessian of Rho",
    "  Bond Ellipticity = (HessRho_EigVal(1) / HessRho_EigVal(2)) - 1",
    "  V = Virial Field = Potential Energy Density = Trace of Stress Tensor",
    "  G = Lagrangian Form of Kinetic Energy Density", "  K = Hamiltonian Form of Kinetic Energy Density",
    "  L = K - G = Lagrangian Density = (-1/4)DelSqRho", "  Vnuc = Electrostatic Potential from Nuclei",
    "  ESPn = Electrostatic Potential from Nuclei",
    "  BP = Bond Path", "  BPL = Bond Path Length", "  GBL = Geometric Bond Length",
    "  GBL_I = Distance Between Nuclear Attractors", "  GBL_II = Distance Between Nuclei",
    "  GBL_III = Sum of Distances Between BCP and Nuclear Attractors",
    "  GBL_IV = Sum of Distances Between BCP and Nuclei",
    "  (V, G, K, L at critical points use the local virial relation of the nonrelativistic theory, 2G + V =",
    "   (1/4)DelSqRho, with the Dirac density; Ven, Vrep, DelSqV*, Stress_*, -DivStress, ESP, ESPe are not",
    "   computed by the relativistic branch and are therefore not printed.)", ""]


def _nuclear_potential(D, p, skip=None):
    v = 0.0
    for k in range(D.n):
        if skip is not None and k == skip:
            continue
        d = np.linalg.norm(np.asarray(p, float) - D.xyz[k])
        if d > 1e-9:
            v += D.Z[k] / d
    return v


def cp_block(D):
    L = list(CP_LEGEND)
    cps = _cp_list(D)
    nacp_pos = {}
    for r in cps:
        if r.get("type") == "NCP" and r.get("atoms"):
            nacp_pos[r["atoms"][0]] = np.asarray(r["position_bohr"], float)
    counts = {"NCP": 0, "NNA": 0, "BCP": 0, "RCP": 0, "CCP": 0}
    rho_nuc = D.col("rho_nucleus", None)
    for n, r in enumerate(cps, start=1):
        t = r.get("type")
        counts[t] = counts.get(t, 0) + 1
        pos = np.asarray(r["position_bohr"], float)
        ev = r.get("eigenvalues") or [float("nan")] * 3
        vecs = D.eigvecs_for(pos)
        L.append(f"CP# {n:<6d} Coords = {pos[0]: .14E} {pos[1]: .14E} {pos[2]: .14E}")
        pad = " " * 11
        L.append(f"{pad}Type = {_cp_type_string(D, r)}")
        if t == "NCP" and r.get("atoms") and rho_nuc and rho_nuc[r["atoms"][0]] is not None:
            L.append(f"{pad}Rho = {E(r['rho'])}     Rho at Nucleus = {E(rho_nuc[r['atoms'][0]])}")
        else:
            L.append(f"{pad}Rho = {E(r['rho'])}")
        g = r.get("gradient_norm")
        L.append(f"{pad}|GradRho| = {E(g)}   (gradient vanishes at a critical point)")
        L.append(f"{pad}HessRho_EigVals = " + " ".join(E(x) for x in ev))
        if vecs is not None:
            for k in range(3):
                L.append(f"{pad}HessRho_EigVec{k + 1} = " + " ".join(E(x) for x in vecs[:, k]))
        lap = r.get("laplacian")
        L.append(f"{pad}DelSqRho = {E(lap)}")
        if t == "BCP":
            eps = r.get("ellipticity")
            L.append(f"{pad}Bond Ellipticity = {E(eps)}")
        else:
            L.append(f"{pad}Bond Ellipticity = NA")
        if r.get("K_hamiltonian_kinetic") is not None:
            Lg = -0.25 * float(lap)
            L.append(f"{pad}V = {E(r.get('V_potential_local_virial_NR'))}")
            L.append(f"{pad}G = {E(r.get('G_lagrangian_kinetic'))}")
            L.append(f"{pad}K = {E(r.get('K_hamiltonian_kinetic'))}")
            L.append(f"{pad}L = {E(Lg)}")
        if t != "NCP" or not r.get("atoms"):
            L.append(f"{pad}Vnuc = {E(_nuclear_potential(D, pos))}")
            L.append(f"{pad}ESPn = {E(_nuclear_potential(D, pos))}")
        else:
            vn = _nuclear_potential(D, pos, skip=r["atoms"][0])
            L.append(f"{pad}ESPn = {E(vn)}     ESPn at Nucleus = {E(vn)}   (nucleus of the attractor excluded)")
        if t == "BCP" and len(r.get("atoms") or []) == 2:
            a, b = r["atoms"]
            bp = _path_for(D, [a, b])
            if bp is not None:
                da, db = _path_split(D, bp, pos, a, b)
                L.append(f"{pad}BPL = {E(da + db)} = {E(da)} + {E(db)}")
            g1 = np.linalg.norm(nacp_pos[a] - nacp_pos[b]) if a in nacp_pos and b in nacp_pos else float("nan")
            g2 = np.linalg.norm(D.xyz[a] - D.xyz[b])
            ca = np.linalg.norm(pos - nacp_pos[a]) if a in nacp_pos else float("nan")
            cb = np.linalg.norm(pos - nacp_pos[b]) if b in nacp_pos else float("nan")
            na, nb = np.linalg.norm(pos - D.xyz[a]), np.linalg.norm(pos - D.xyz[b])
            L.append(f"{pad}GBL_I = {E(g1)}")
            L.append(f"{pad}GBL_II = {E(g2)}")
            L.append(f"{pad}GBL_III = {E(ca + cb)} = {E(ca)} + {E(cb)}")
            L.append(f"{pad}GBL_IV = {E(na + nb)} = {E(na)} + {E(nb)}")
            if bp is not None:
                L.append(f"{pad}{len(bp['points_bohr'])} sample points along the bond path "
                         "(coordinates in molecular_graph.json)")
        L.append("")
    return L, counts


def counts_block(D, counts):
    nn, nnn, nb, nr, nc = (counts.get(k, 0) for k in ("NCP", "NNA", "BCP", "RCP", "CCP"))
    ph = nn + nnn - nb + nr - nc
    L = [f"Number of NACPs  = {nn:6d}", f"Number of NNACPs = {nnn:6d}", f"Number of BCPs   = {nb:6d}",
         f"Number of RCPs   = {nr:6d}", f"Number of CCPs   = {nc:6d}",
         f"NumNACP + NumNNACP - NumBCP + NumRCP - NumCCP = {ph:6d}",
         "Poincare-Hopf Relationship is Satisfied" if ph == 1 else "Poincare-Hopf Relationship is NOT Satisfied", ""]
    return L


def angles_block(D):
    L = ["Bond Path Angles and Corresponding Geometric Bond Angles:", "-" * 56,
         "  BPA     = A-B-C Bond Path Angle (angle between the bond path tangents at nucleus B,",
         "            estimated from the path points 0.10 bohr from the nucleus)",
         "  GBA_I   = A-B-C Geometric Bond Angle in Terms of Nuclear Attractors",
         "  GBA_II  = A-B-C Geometric Bond Angle in Terms of Nuclei",
         "  GBA_III = A-B-C Geometric Bond Angle in Terms of A|B and C|B BCPs and Nuclear Attractor B",
         "  GBA_IV  = A-B-C Geometric Bond Angle in Terms of A|B and C|B BCPs and Nucleus B", _rule(97),
         "Atom A    Atom B    Atom C        BPA          GBA_I         GBA_II       GBA_III       GBA_IV", _rule(97)]
    nacp = {r["atoms"][0]: np.asarray(r["position_bohr"], float) for r in D.cp_props
            if r.get("type") == "NCP" and r.get("atoms")}
    bcp = {tuple(sorted(r["atoms"])): np.asarray(r["position_bohr"], float) for r in D.cp_props
           if r.get("type") == "BCP" and len(r.get("atoms") or []) == 2}
    nb = {i: [] for i in range(D.n)}
    for a, b in sorted(D.bonded):
        nb[a].append(b)
        nb[b].append(a)
    rows = 0
    for b in range(D.n):
        ns = sorted(nb[b])
        for i in range(len(ns)):
            for j in range(i + 1, len(ns)):
                a, c = ns[i], ns[j]
                bpa = _path_for(D, [a, b])
                bpc = _path_for(D, [c, b])
                bpa_ang = float("nan")
                if bpa is not None and bpc is not None:
                    ta, tc = _tangent_at(D, bpa, b), _tangent_at(D, bpc, b)
                    bpa_ang = float(np.degrees(np.arccos(np.clip(ta @ tc, -1, 1))))
                g1 = _angle(nacp.get(a, D.xyz[a]), nacp.get(b, D.xyz[b]), nacp.get(c, D.xyz[c]))
                g2 = _angle(D.xyz[a], D.xyz[b], D.xyz[c])
                kab, kcb = tuple(sorted((a, b))), tuple(sorted((c, b)))
                g3 = _angle(bcp[kab], nacp.get(b, D.xyz[b]), bcp[kcb]) if kab in bcp and kcb in bcp else float("nan")
                g4 = _angle(bcp[kab], D.xyz[b], bcp[kcb]) if kab in bcp and kcb in bcp else float("nan")
                L.append(f"{D.labels[a]:<9s} {D.labels[b]:<9s} {D.labels[c]:<9s} {bpa_ang:>12.8f} {g1:>13.8f} "
                         f"{g2:>13.8f} {g3:>13.8f} {g4:>13.8f}")
                rows += 1
    if not rows:
        L.append("(no atom is bonded to two or more atoms: no bond path angle exists)")
    L.append("")
    return L


NOT_AVAILABLE = {
    "energies": ("Virial-Based and IQA Atomic Energy Components:",
                 "Ee(A), T(A), Ven(A), VenO(A), Vee(A), Vnn(A)-W(A), E(A), VeeC/VeeX, Intra/Inter energies, E_IQA(A), "
                 "the IQA intraatomic (self) and interatomic (interaction) components and the diatomic IQA energies",
                 "the exact virial/IQA atomic energy partition needs a validated relativistic energy density and a "
                 "two-particle density; E(A) is reported NOT_VALIDATED by the engine and never enters a PASS. For a "
                 "nonrelativistic IQA of the same molecule use catrina-scf and an IQA code"),
    "feynman": ("Atomic Contributions to Electrostatic (Feynman) Forces on Nuclei:",
                "Vn(A,B), Fn(A,B), Ven(A,B), Fen(A,B), -GradE",
                "the electron-nuclear attraction and force integrals over each basin are not computed by the "
                "relativistic branch"),
    "ias_props": ("Some Properties of Interatomic Surfaces:",
                  "N_IAS, G_IAS, K_IAS, L_IAS, DelSqRho_IAS, V_IAS",
                  "surface integrals of the relativistic densities are not validated; the zero-flux property of the "
                  "surfaces themselves is certified (see the flux validation in the engine artifacts)"),
    "ids": ("IsoDensity Surface Data:",
            "Area_IDS, ESP_Int/Max/Min/Avg/MAD/Var_IDS and their positive and negative parts",
            "the electrostatic potential of the four-component density is not evaluated on the isodensity surface"),
    "qab": ("Bond Contributions to Atomic Net Charges:", "q(A|B), q(A)*",
            "the pair-resolved bond-charge flow is NOT_VALIDATED; the total atomic charge q(A) above is validated"),
    "mub": ("Bond Contributions to Atomic Dipole Moments:", "Mu_Bond(A|B)",
            "the pair-resolved bond dipole is NOT_VALIDATED; the total Mu_Bond(A) above is validated through the "
            "closure with the molecular dipole"),
    "ehr": ("Atomic Ehrenfest Forces and Virial Energies:",
            "basin- and surface-integrated EhF(A), Vb(A), Vs(A), V(A) and the bond contributions to EhF(A)",
            "the relativistic Ehrenfest force and the stress-tensor surface flux are NOT_VALIDATED in this branch"),
}


DIMER_ROUTE = ("  For homonuclear diatomic molecules every one of these quantities is computed by catrina-scf "
               "--bond-analysis --aim-properties (exact mid-plane interatomic surface; any Hamiltonian).")


def na_block(D, key):
    title, covers, why = NOT_AVAILABLE[key]
    return [title, "-" * len(title), f"  Not available in this run. Covers: {covers}.", f"  Reason: {why}.",
            DIMER_ROUTE, ""]


def populations_block(D):
    N, LI = D.N, np.array(D.col("LI", float("nan")), float)
    LI_ = LI
    dI = N - LI_
    pl = 100 * LI_ / N
    pd = 100 * dI / N
    L = ["Atomic Electron Populations, Localization and Delocalization Data:", "-" * 65,
         "  N(A) = Average Number of Electrons in Atom A",
         "  LI(A) = Electron Localization Index of Atom A = Average Number of Electrons Localized in Atom A",
         "  %Loc(A) = 100 * LI(A) / N(A)",
         "          = Percentage of Average Number of Electrons in Atom A that are Localized in Atom A",
         "  DI(A,A')/2 = Electron Delocalization Index of Atom A = Average Number of Electrons in Atom A",
         "               that are Delocalized (Shared) Between Atom A and Other Atoms of Molecule",
         "             = N(A) - LI(A)", "  %Deloc(A,A') = 100 * (DI(A,A')/2) / N(A)",
         "               = Percentage of Average Number of Electrons in Atom A That are Shared With Other",
         "                 Atoms of Molecule",
         "See \"Note on the density matrix\" at the end.", _rule(98),
         "Atom A          N(A)             LI(A)            %Loc(A)          DI(A,A')/2       %Deloc(A,A')", _rule(98)]
    for i in range(D.n):
        L.append(f"{D.labels[i]:<8s} {E(N[i])} {E(LI_[i])} {E(pl[i])} {E(dI[i])} {E(pd[i])}")
    L.append(_rule(98))
    L.append(f"{'Total':<8s} {E(N.sum())} {E(np.nansum(LI_))} {E(100 * np.nansum(LI_) / N.sum())} "
             f"{E(np.nansum(dI))} {E(100 * np.nansum(dI) / N.sum())}")
    L.append("")
    # DI_bond / DI_nonbond
    dibond = np.zeros(D.n)
    P = {}
    for p in D.pairs:
        i, j, di = int(p["atom_i"]), int(p["atom_j"]), _fl(p.get("DI"), 0.0)
        P[(i, j)] = di
        if tuple(sorted((i, j))) in D.bonded:
            dibond[i] += di / 2
            dibond[j] += di / 2
    L += ["More Atomic Electron Populations, Localization and Delocalization Data:", "-" * 70,
          "  N(A) = LI(A) + DI(A,A')/2 = LI(A) + DI_Bond(A,A')/2 + DI_NonBond(A,A')/2",
          "  DI_Bond(A,A')/2 = Bonding Contribution to DI(A,A')/2 = Average Number of Electrons in Atom A that",
          "                    are Shared With Atoms to Which Atom A is Bonded (joined by a bond path)",
          "  DI_NonBond(A,A')/2 = Non-Bonding Contribution = DI(A,A')/2 - DI_Bond(A,A')/2", _rule(101),
          "Atom A          N(A)             LI(A)           DI(A,A')/2     DI_Bond(A,A')/2    DI_NonBond(A,A')/2",
          _rule(101)]
    for i in range(D.n):
        L.append(f"{D.labels[i]:<8s} {E(N[i])} {E(LI_[i])} {E(dI[i])} {E(dibond[i])} {E(dI[i] - dibond[i])}")
    L.append(_rule(101))
    L.append(f"{'Total':<8s} {E(N.sum())} {E(np.nansum(LI_))} {E(np.nansum(dI))} {E(dibond.sum())} "
             f"{E(np.nansum(dI) - dibond.sum())}")
    L.append("")
    return L, P, dI


def d2_block(D, P, dI):
    N, LI = D.N, np.array(D.col("LI", float("nan")), float)
    Nt = N.sum()
    L = ["Atomic Electron Pair Contributions:", "-" * 34,
         "  D2(A,A) = Average Number of Electron Pairs Formed in Atom A", "          = (1/2)[N(A) * N(A) - LI(A)]",
         "  D2(A,A') = Half of Average Number of Electron Pairs Formed", "             Between Atom A and Other Atoms of Molecule",
         "          = (1/2)[N(A) * N(A') - DI(A,A') / 2]", "  D2(A,Mol) = D2(A,A) + D2(A,A')", _rule(62),
         "Atom A         D2(A,A)          D2(A,A')         D2(A,Mol)", _rule(62)]
    d2aa = 0.5 * (N * N - LI)
    d2ap = 0.5 * (N * (Nt - N) - dI)
    for i in range(D.n):
        L.append(f"{D.labels[i]:<8s} {E(d2aa[i])} {E(d2ap[i])} {E(d2aa[i] + d2ap[i])}")
    L.append(_rule(62))
    L.append(f"{'Total':<8s} {E(d2aa.sum())} {E(d2ap.sum())} {E((d2aa + d2ap).sum())}")
    L.append("")
    L += ["Diatomic Electron Pair Contributions and Delocalization Data:", "-" * 60,
          "  2*D2(A,B) = 2*D2(B,A) = Average Number of Electron Pairs Formed Between Atoms A and B",
          "            = N(A) * N(B) - DI(A,B) / 2",
          "  DI(A,B) = DI(B,A) = Electron Delocalization Index.  Average Number of Electrons Delocalized",
          "            (Shared) Between Atoms A and B.  Bond Index When Atoms A and B Connected by a Bond Path",
          " %Deloc(A,B) = 100 * (DI(A,B)/2) / N(A)", " %Deloc(B,A) = 100 * (DI(A,B)/2) / N(B)", _rule(100),
          "Atom A    Atom B       2*D2(A,B)          DI(A,B)          %Deloc(A,B)       %Deloc(B,A)", _rule(100)]
    for (i, j), di in sorted(P.items()):
        if i >= j:
            continue
        tag = "  (Bonded)" if (i, j) in D.bonded else ""
        L.append(f"{D.labels[i]:<9s} {D.labels[j]:<9s}  {E(N[i] * N[j] - di / 2)} {E(di)} "
                 f"{E(100 * (di / 2) / N[i])} {E(100 * (di / 2) / N[j])}{tag}")
    L.append("")
    return L


def surface_blocks(D):
    L = ["Areas of Interatomic Surfaces:", "-" * 29,
         "  Area_IAS(A|B) = Area of the Interatomic Surface Between Atoms A and B inside the integration domain",
         "  (not thresholded by the electron density: the Area_IAS(A|B),0.0004/0.001/0.002 columns of AIMAll are",
         "   not computed because they need the density on the surface mesh)", _rule(60),
         "Atom A    Atom B       Area_IAS(A|B)    Triangles", _rule(60)]
    per = D.ias.get("per_pair") or []
    tot = {}
    for p in per:
        a, b = p["pair"]
        area = p.get("surface_area_bohr2")
        L.append(f"{D.labels[a]:<9s} {D.labels[b]:<9s} {E(area)}  {int(p.get('triangles', 0)):>10d}")
        tot[a] = tot.get(a, 0.0) + (area or 0.0)
        tot[b] = tot.get(b, 0.0) + (area or 0.0)
    if not per:
        L.append("  Data not available")
    else:
        L.append(_rule(60))
        for k in sorted(tot):
            L.append(f"{D.labels[k]:<9s} Total      {E(tot[k])}")
    L.append("")
    return L


def volume_block(D):
    v = D.col("volume_rho_0p001_bohr3", None)
    Nn = D.N
    L = ["Atomic Surface Area and Volume Data:", "-" * 35,
         "  Vol(A) = Volume Bounded by Interatomic Surfaces (IASs) of Atom A and by the 0.001 a.u. Isosurface",
         "           of the Electron Density (IsoDensity Surface)",
         "  Area(A), N(Vol(A)), N(Vol(A))/Vol(A) and %N(Vol(A)) need the density on the isodensity surface and are",
         "  not computed by the relativistic branch.", "", "IASs and 0.001 IsoDensity Surface:", _rule(60),
         "Atom A         Area(A)           Vol(A)", _rule(60)]
    for i in range(D.n):
        L.append(f"{D.labels[i]:<8s} {_na()} {E(v[i]) if v and v[i] is not None else _na()}")
    L.append("")
    return L


def dipole_block(D):
    mi, mb = D.vec("mu_intra"), D.vec("mu_bond")
    mt = D.vec("mu_total")
    L = ["Atomic Dipole Moments:", "-" * 21, "  Mu_Intra(A) = Intraatomic Dipole Moment Contribution of Atom A",
         "  Mu_Bond(A) = Bonding Dipole Moment Contribution of Atom A", "  Mu(A) = Mu_Intra(A) + Mu_Bond(A)",
         "        = Total Dipole Moment Contribution of Atom A", ""]
    for k, ax in enumerate("XYZ"):
        L += [f"Atom A     Mu_Intra_{ax}(A)     Mu_Bond_{ax}(A)        Mu_{ax}(A)", _rule(61)]
        for i in range(D.n):
            L.append(f"{D.labels[i]:<8s} {E(mi[i, k])} {E(mb[i, k])} {E(mt[i, k])}")
        L.append(_rule(61))
        L.append(f"{'Total':<8s} {E(np.nansum(mi[:, k]))} {E(np.nansum(mb[:, k]))} {E(np.nansum(mt[:, k]))}")
        L.append("")
    mol = D.meta.get("property_meta", {}).get("dipole_decomposition", {}).get("molecular_dipole_about_nuclear_centroid")
    if mol:
        L.append("Molecular dipole about the nuclear centroid (a.u.): " + " ".join(E(x) for x in mol))
        L.append("")
    return L


def extended_blocks(D):
    atoms = (D.ext or {}).get("atoms") or {}
    L = []
    if not atoms:
        L += ["Atomic Traceless Quadrupole Moment Tensors / Eigenvalues and Eigenvectors / Atomic Radial Moments:",
              "-" * 98, "  Not computed in this run (optional multipole pass).",
              "  Add  --qtaim-property-suite extended --qtaim-atomic-multipoles --qtaim-multipole-max-rank 2",
              "  to the catrina-engine command to obtain Q(A), its eigensystem, R0, R+1 and R+2.", ""]
        return L
    Q = np.zeros((D.n, 3, 3))
    okq = np.zeros(D.n, bool)
    R1 = np.full(D.n, np.nan)
    R2 = np.full(D.n, np.nan)
    for k, v in atoms.items():
        i = int(k)
        t = v.get("electronic_quadrupole_tensor_nucleus_centered")
        if t is not None:
            # CATRINA: Q = -1/2 (3M - I trM);  AIMAll: Q = -(3M - I trM)  ->  factor 2
            Q[i] = 2.0 * np.asarray(t, float)
            okq[i] = True
        R1[i] = _fl(v.get("R+1"), np.nan)
        R2[i] = _fl(v.get("R+2"), np.nan)
    L += ["Atomic Traceless Quadrupole Moment Tensors:", "-" * 42,
          "  Q(A) = Traceless Form of Quadrupole Moment Tensor of Atom A's Electronic Charge",
          "         Density Distribution, Using the Nucleus of Atom A as Origin",
          "  Q_XX(A) = -[3<Rho*x*x>(A) - <Rho*r*r>(A)]", "  Q_XY(A) = -3<Rho*x*y>(A)", "  Q_XZ(A) = -3<Rho*x*z>(A)",
          "  Q_YY(A) = -[3<Rho*y*y>(A) - <Rho*r*r>(A)]", "  Q_YZ(A) = -3<Rho*y*z>(A)",
          "  Q_ZZ(A) = -[3<Rho*z*z>(A) - <Rho*r*r>(A)]", _rule(116),
          "Atom A        Q_XX(A)           Q_XY(A)           Q_XZ(A)           Q_YY(A)           Q_YZ(A)           Q_ZZ(A)",
          _rule(116)]
    for i in range(D.n):
        q = Q[i]
        L.append(f"{D.labels[i]:<8s} {E(q[0, 0])} {E(q[0, 1])} {E(q[0, 2])} {E(q[1, 1])} {E(q[1, 2])} {E(q[2, 2])}"
                 if okq[i] else f"{D.labels[i]:<8s} " + " ".join(_na() for _ in range(6)))
    L.append("")
    L += ["Eigenvalues and Eigenvectors of Atomic Traceless Quadrupole Moment Tensors:", "-" * 74,
          "  Q_EigVal_n(A) = nth Eigenvalue of Q(A)", "  Q_EigVec_n_X(A) = X Component of the nth Eigenvector of Q(A)",
          "  Q_EigVec_n_Y(A) = Y Component of the nth Eigenvector of Q(A)",
          "  Q_EigVec_n_Z(A) = Z Component of the nth Eigenvector of Q(A)", _rule(92),
          "Atom A        n        Q_EigVal_n(A)    Q_EigVec_n_X(A)   Q_EigVec_n_Y(A)   Q_EigVec_n_Z(A)", _rule(92)]
    for i in range(D.n):
        if not okq[i]:
            continue
        w, v = np.linalg.eigh(Q[i])
        for n in range(3):
            L.append(f"{D.labels[i]:<12s} {n + 1:>2d}   {E(w[n])} {E(v[0, n])} {E(v[1, n])} {E(v[2, n])}")
    L.append("")
    L += ["Atomic Radial Moments:", "-" * 21, "  R-2(A) = <Rho/(r*r)>(A)   (not computed: singular at the nucleus)",
          "  R-1(A) = <Rho/r>(A)       (not computed)", "  R0(A)  = <Rho>(A) = N(A)", "  R+1(A) = <Rho*r>(A)",
          "  R+2(A) = <Rho*r*r>(A)", _rule(98),
          "Atom A         R-2(A)            R-1(A)            R0(A)             R+1(A)            R+2(A)", _rule(98)]
    for i in range(D.n):
        L.append(f"{D.labels[i]:<8s} {_na()} {_na()} {E(D.N[i])} {E(R1[i])} {E(R2[i])}")
    L.append("")
    L += ["Atomic Radial Distortion Moments GR-2(A) ... GR+2(A):", "-" * 50, "  Not available in this run.",
          "  Reason: they need the gradient of the density integrated over the basin, not exported by the engine.", ""]
    return L


def spin_block(D):
    L = ["Atomic Electronic Spin Populations:", "-" * 34]
    if not D.closed_shell:
        L += ["  Not available in this run (open-shell four-component spin populations are not partitioned).", ""]
        return L
    L += ["  N_alpha(A) = Average number of Alpha electrons in Atom A",
          "  N_beta(A) = Average number of Beta electrons in Atom A",
          "  N_total(A) = N_alpha(A) + N_beta(A)", "  N_spin(A) = N_alpha(A) - N_beta(A)",
          "  (Kramers-restricted closed shell: N_alpha(A) = N_beta(A) = N(A)/2 and N_spin(A) = 0 by symmetry)",
          _rule(80), "Atom A       N_alpha(A)        N_beta(A)         N_total(A)        N_spin(A)", _rule(80)]
    for i in range(D.n):
        L.append(f"{D.labels[i]:<8s} {E(D.N[i] / 2)} {E(D.N[i] / 2)} {E(D.N[i])} {E(0.0)}")
    L.append(_rule(80))
    L.append(f"{'Total':<8s} {E(D.N.sum() / 2)} {E(D.N.sum() / 2)} {E(D.N.sum())} {E(0.0)}")
    L.append("")
    return L


def notes_block(D):
    return ["Note on the density matrix:", "-" * 26,
            "  LI(A) and DI(A,B) are obtained from the one-electron density matrix of the single-determinant",
            "  four-component wavefunction (the two-electron density is exact for a determinant), as",
            "  LI(A) = ReTr[(D S_A)^2] and DI(A,B) = 2 ReTr[(D S_A)(D S_B)] (spin-summed, AIMAll convention).",
            "  The density that is partitioned is the positive-energy (electronic) part of the converged",
            "  four-component state, as stated in the density provenance line at the top of this summary.", ""]


def checklist(D, extended_ok):
    ok, na = "printed", "not available"
    rows = [("Nuclear charges and coordinates", ok), ("Some atomic properties (q, L, K, K_Scaled, |Mu_Intra|)", ok),
            ("Integration checks (N, L; G, K, VenT analytic totals)", "partly (N, L, G, K sums)"),
            ("Atomic calculation information", "printed (resolution, MIR; timing in electronic log)"),
            ("Critical points NACP/NNACP/BCP/RCP/CCP: Rho, grad, Hessian eigensystem, DelSqRho, ellipticity", ok),
            ("CP: V, G, K, L (local virial)", ok), ("CP: Vnuc/ESPn", ok),
            ("CP: Ven, Vrep, DelSqV*, Stress_*, -DivStress, ESPe, ESP", na),
            ("BPL, GBL_I-IV, bond path angles BPA, GBA_I-IV", ok), ("Poincare-Hopf relationship", ok),
            ("Virial and IQA atomic/diatomic energies", na), ("N, LI, %Loc, DI/2, %Deloc, DI_Bond, DI_NonBond", ok),
            ("D2(A,A), D2(A,A'), 2*D2(A,B), DI(A,B), %Deloc(A,B), bonded flag", ok),
            ("Feynman forces Vn/Fn/Ven/Fen", na), ("IAS areas (domain, not density-thresholded)", ok),
            ("IAS thresholded areas, IAS properties N/G/K/L/V_IAS", na), ("IsoDensity surface ESP data", na),
            ("Vol(A) inside the 0.001 isosurface", ok), ("q(A|B), Mu_Bond(A|B)", na),
            ("Atomic dipoles Mu_Intra, Mu_Bond, Mu", ok),
            ("Atomic quadrupoles, eigensystem, R0, R+1, R+2", ok if extended_ok else "needs --qtaim-property-suite extended"),
            ("R-1, R-2, distortion moments", na), ("Ehrenfest forces, basin/surface virial energies", na),
            ("Spin populations", ok if D.closed_shell else na)]
    L = ["Section checklist (AIMAll summary sections versus this run):", "-" * 56]
    w = max(len(r[0]) for r in rows)
    for name, st in rows:
        L.append(f"  {name:<{w}s}  {st}")
    L.append("")
    return L


SECTION_KEYS = ("header", "nuclear", "atomic", "integration", "calc", "cp", "counts", "angles", "energies", "pop",
                "d2", "feynman", "surfaces", "ias_props", "ids", "volume", "qab", "dipole", "mub", "multipoles", "ehr",
                "spin", "notes", "checklist")
GROUPS = {
    "ext": ("header", "nuclear", "cp", "counts", "angles"),
    "int": ("header", "nuclear", "atomic", "integration", "calc", "pop", "d2", "surfaces", "volume", "dipole",
            "multipoles", "spin", "notes"),
}


def build(art, sd, stem, rows=None, energy=None, features=None, args=None, version="1.0.0", program="CATRINA",
          only=None):
    """Return the lines of the AIMAll-style summary (all sections, or those named in ``only``)."""
    D = Data(art, sd, rows, energy, features, args)
    if not D.n:
        return ["(no atomic properties were produced: no QTAIM summary can be written)"]
    want = set(only) if only else set(SECTION_KEYS)
    L = []

    def add(key, fn):
        if key in want:
            try:
                L.extend(fn())
            except Exception as exc:  # one block never takes the others down
                L.extend([f"({key}: this block could not be built: {type(exc).__name__}: {exc})", ""])

    add("header", lambda: header(D, stem, version, program))
    add("nuclear", lambda: nuclear_block(D))
    add("atomic", lambda: atomic_props_block(D))
    add("integration", lambda: integration_block(D))
    add("calc", lambda: atomic_calc_block(D, stem))
    try:
        cp, counts = cp_block(D) if want & {"cp", "counts"} else ([], {})
    except Exception as exc:
        cp, counts = [f"(cp: this block could not be built: {type(exc).__name__}: {exc})", ""], {}
    add("cp", lambda: cp)
    add("counts", lambda: counts_block(D, counts))
    add("angles", lambda: angles_block(D))
    add("energies", lambda: na_block(D, "energies"))
    try:
        pop, P, dI = populations_block(D)
    except Exception as exc:
        pop, P, dI = [f"(pop: this block could not be built: {type(exc).__name__}: {exc})", ""], {}, np.zeros(D.n)
    add("pop", lambda: pop)
    add("d2", lambda: d2_block(D, P, dI))
    add("feynman", lambda: na_block(D, "feynman"))
    add("surfaces", lambda: surface_blocks(D))
    add("ias_props", lambda: na_block(D, "ias_props"))
    add("ids", lambda: na_block(D, "ids"))
    add("volume", lambda: volume_block(D))
    add("qab", lambda: na_block(D, "qab"))
    add("dipole", lambda: dipole_block(D))
    add("mub", lambda: na_block(D, "mub"))
    add("multipoles", lambda: extended_blocks(D))
    add("ehr", lambda: na_block(D, "ehr"))
    add("spin", lambda: spin_block(D))
    add("notes", lambda: notes_block(D))
    add("checklist", lambda: checklist(D, bool((D.ext or {}).get("atoms"))))
    return L
