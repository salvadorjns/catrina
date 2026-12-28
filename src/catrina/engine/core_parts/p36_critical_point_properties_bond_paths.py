# CATRINA engine, part p36_critical_point_properties_bond_paths: CRITICAL-POINT PROPERTIES, BOND PATHS AND THE MOLECULAR GRAPH
# Executed by catrina/engine/core.py into the namespace of catrina.engine.core (original lines 50228-51051 of the single-file engine); not a module of its own. Edit it as part of core.
from __future__ import annotations

# =============================================================================
# CRITICAL-POINT PROPERTIES, BOND PATHS AND THE MOLECULAR GRAPH
# =============================================================================
#
# This block turns the critical points (CPs) located by the topology stage into
# the quantities a chemist reads from a QTAIM molecular graph:
#
#   * local descriptors at every CP of the partitioned density rho(r):
#       rho, |grad rho|, Laplacian, Hessian eigenvalues/eigenvectors,
#       bond ellipticity, |lambda1|/lambda3, large/small-component densities,
#       Lagrangian kinetic energy density G(r), Hamiltonian kinetic density K(r),
#       Dirac kinetic energy density T_D(r), and the virial-based energy-density
#       indicators V(r), H(r), |V|/G, G/rho, H/rho;
#   * bond paths: the two gradient-ascent lines of rho that leave every BCP along
#     its positive-curvature eigenvector and terminate at the two nuclear
#     attractors.  Their union with the CPs is the molecular graph;
#   * exports of the molecular graph: an extended JSON file, a self-contained
#     interactive 3D HTML viewer (no internet access or external library needed),
#     an optional static PNG (matplotlib), and an XYZ file with CP pseudo-atoms;
#   * a comparator that matches the CPs and bond paths of two molecular graphs
#     (e.g. a 4c relativistic run against a scalar or non-relativistic run) and
#     reports created/annihilated CPs and changes of the local descriptors.
#
# Every quantity is evaluated on the SAME field object used for the basin
# integration, i.e. on the positive-energy (electronic) 4c density reconstructed
# after the MMF-X2C decoupling of the converged Dirac-Coulomb(-Breit) state.
#
# Energy densities.  G(r) = 1/2 sum_i |grad psi_i|^2 summed over the four spinor
# components and K(r) = G(r) - 1/4 lap rho are exact for this density.  The
# potential energy density V(r) = 1/4 lap rho - 2 G(r) and H(r) = G + V follow from
# the NON-relativistic local virial theorem (Bader; Cremer & Kraka).  For the 4c
# density they are reported as the conventional bonding indicators (labelled
# "nonrelativistic local-virial"), not as rigorous relativistic energy densities.
# =============================================================================

# Jmol element colours (https://jmol.sourceforge.net/jscolors/); NNA = non-nuclear attractor.
_QTAIM_CPK_COLORS = {
    "H": "#e8e8e8", "He": "#d9ffff", "Li": "#cc80ff", "Be": "#c2ff00", "B": "#ffb5b5", "C": "#555555",
    "N": "#3050f8", "O": "#ff0d0d", "F": "#90e050", "Ne": "#b3e3f5", "Na": "#ab5cf2", "Mg": "#8aff00",
    "Al": "#bfa6a6", "Si": "#f0c8a0", "P": "#ff8000", "S": "#ffff30", "Cl": "#1ff01f", "Ar": "#80d1e3",
    "K": "#8f40d4", "Ca": "#3dff00", "Sc": "#e6e6e6", "Ti": "#bfc2c7", "V": "#a6a6ab", "Cr": "#8a99c7",
    "Mn": "#9c7ac7", "Fe": "#e06633", "Co": "#f090a0", "Ni": "#50d050", "Cu": "#c88033", "Zn": "#7d80b0",
    "Ga": "#c28f8f", "Ge": "#668f8f", "As": "#bd80e3", "Se": "#ffa100", "Br": "#a62929", "Kr": "#5cb8d1",
    "Rb": "#702eb0", "Sr": "#00ff00", "Y": "#94ffff", "Zr": "#94e0e0", "Nb": "#73c2c9", "Mo": "#54b5b5",
    "Tc": "#3b9e9e", "Ru": "#248f8f", "Rh": "#0a7d8c", "Pd": "#006985", "Ag": "#c0c0c0", "Cd": "#ffd98f",
    "In": "#a67573", "Sn": "#668080", "Sb": "#9e63b5", "Te": "#d47a00", "I": "#940094", "Xe": "#429eb0",
    "Cs": "#57178f", "Ba": "#00c900", "La": "#70d4ff", "Ce": "#ffffc7", "Pr": "#d9ffc7", "Nd": "#c7ffc7",
    "Pm": "#a3ffc7", "Sm": "#8fffc7", "Eu": "#61ffc7", "Gd": "#45ffc7", "Tb": "#30ffc7", "Dy": "#1fffc7",
    "Ho": "#00ff9c", "Er": "#00e675", "Tm": "#00d452", "Yb": "#00bf38", "Lu": "#00ab24", "Hf": "#4dc2ff",
    "Ta": "#4da6ff", "W": "#2194d6", "Re": "#267dab", "Os": "#266696", "Ir": "#175487", "Pt": "#d0d0e0",
    "Au": "#ffd123", "Hg": "#b8b8d0", "Tl": "#a6544d", "Pb": "#575961", "Bi": "#9e4fb5", "Po": "#ab5c00",
    "At": "#754f45", "Rn": "#428296", "Fr": "#420066", "Ra": "#007d00", "Ac": "#70abfa", "Th": "#00baff",
    "Pa": "#00a1ff", "U": "#008fff", "Np": "#0080ff", "Pu": "#006bff", "Am": "#545cf2", "Cm": "#785ce3",
    "Bk": "#8a4fe3", "Cf": "#a136d4", "Es": "#b31fd4", "Fm": "#b31fba", "Md": "#b30da6", "No": "#bd0d87",
    "Lr": "#c70066", "Rf": "#cc0059", "Db": "#d1004f", "Sg": "#d90045", "Bh": "#e00038", "Hs": "#e6002e",
    "Mt": "#eb0026", "Ds": "#f00024", "Rg": "#f50022", "Cn": "#f8001f", "Nh": "#fa001c", "Fl": "#fc001a",
    "Mc": "#fd0018", "Lv": "#fe0016", "Ts": "#ff0014", "Og": "#ff0012", "NNA": "#7f00ff",
}
_QTAIM_BOHR_TO_ANGSTROM = 0.529177210903


def _qtaim_cp_identifier(cp, index):
    """Stable CP label used in every output file: '<TYPE>_<1-based index>'."""
    return f"{cp.cp_type}_{int(index) + 1:04d}"


def _qtaim_trace_bond_paths(field, cps, mol, args):
    """Trace the bond path of every connected BCP by normalized gradient ascent.

    A bond path is the pair of gradient lines of rho that start at a BCP along the
    eigenvector of the single positive Hessian eigenvalue (lambda3) and climb to the
    two nuclear attractors.  The ODE dr/ds = grad rho / |grad rho| (arc-length
    parametrization) is integrated with the classical 4th-order Runge-Kutta scheme
    for all branches simultaneously (one batched field call per RK stage).  A branch
    stops when it comes within ``capture`` bohr of a nuclear attractor (the NACP of
    that atom, or the nucleus when no NACP is recorded); the attractor point is then
    appended exactly.  The step is reduced near the target so that the path does not
    overshoot the cusp.

    Returns {cp_index: record} with the oriented point list atom_i -> BCP -> atom_j,
    the arc length, and whether the reached atoms agree with the BCP connectivity.
    """
    nuclei = np.asarray(mol.atom_coords(), float)
    attractor = nuclei.copy()
    for cp in cps:
        if cp.cp_type in ("NCP", "NACP") and cp.atoms:
            attractor[int(cp.atoms[0])] = np.asarray(cp.position, float)
    h0 = float(getattr(args, "qtaim_bond_path_step", 0.02))
    capture = float(getattr(args, "qtaim_bond_path_capture", 0.01))
    max_steps = int(getattr(args, "qtaim_bond_path_max_steps", 4000))
    delta = float(getattr(args, "qtaim_bond_path_start_offset", 0.005))

    branches = []  # (cp_index, sign, start point)
    for idx, cp in enumerate(cps):
        if cp.cp_type != "BCP" or cp.atoms is None:
            continue
        eig = np.asarray(cp.eigenvalues, float)
        vec = np.asarray(cp.eigenvectors, float)
        if eig.size != 3 or vec.shape != (3, 3):
            continue
        e3 = vec[:, int(np.argmax(eig))]
        e3 = e3 / max(1e-300, float(np.linalg.norm(e3)))
        for sgn in (-1.0, 1.0):
            branches.append((idx, sgn, np.asarray(cp.position, float) + sgn * delta * e3))
    if not branches:
        return {}

    X = np.vstack([b[2] for b in branches])
    paths = [[np.asarray(cps[b[0]].position, float), X[k].copy()] for k, b in enumerate(branches)]
    reached = np.full(len(branches), -1, int)
    active = np.ones(len(branches), bool)

    def direction(P):
        _, g = field.gradient_values(P)
        g = np.asarray(g, float)
        n = np.linalg.norm(g, axis=1)
        return g / np.maximum(n, 1e-300)[:, None]

    for _step in range(max_steps):
        idx_act = np.flatnonzero(active)
        if idx_act.size == 0:
            break
        P = X[idx_act]
        dist = np.linalg.norm(P[:, None, :] - attractor[None, :, :], axis=2)
        nearest = np.argmin(dist, axis=1)
        dmin = dist[np.arange(len(P)), nearest]
        done = dmin <= capture
        for k_loc in np.flatnonzero(done):
            k = int(idx_act[k_loc])
            reached[k] = int(nearest[k_loc])
            paths[k].append(attractor[int(nearest[k_loc])].copy())
            active[k] = False
        keep = ~done
        if not np.any(keep):
            continue
        idx_go = idx_act[keep]
        P = X[idx_go]
        h = np.minimum(h0, np.maximum(0.25 * dmin[keep], 0.25 * capture))[:, None]
        k1 = direction(P)
        k2 = direction(P + 0.5 * h * k1)
        k3 = direction(P + 0.5 * h * k2)
        k4 = direction(P + h * k3)
        Pn = P + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        X[idx_go] = Pn
        for j, k in enumerate(idx_go):
            paths[int(k)].append(Pn[j].copy())

    out = {}
    for k, (idx, sgn, _x0) in enumerate(branches):
        rec = out.setdefault(idx, {"sides": {}})
        rec["sides"][sgn] = {"atom": int(reached[k]), "points": np.asarray(paths[k], float)}
    for idx, rec in out.items():
        cp = cps[idx]
        a_i, a_j = int(cp.atoms[0]), int(cp.atoms[1])
        sides = list(rec["sides"].values())
        to_i = next((s for s in sides if s["atom"] == a_i), None)
        to_j = next((s for s in sides if s["atom"] == a_j and s is not to_i), None)
        consistent = to_i is not None and to_j is not None
        if not consistent:
            to_i, to_j = sides[0], sides[1] if len(sides) > 1 else sides[0]
        pts = np.vstack([to_i["points"][::-1], to_j["points"][1:]])
        # A path terminates at the NACP of each atom.  When the NACP is displaced from
        # the nucleus (finite basis), the short NACP->nucleus segment is appended so
        # that the reported bond path length runs nucleus to nucleus, as in AIMAll.
        ends = []
        for a, side in ((to_i["atom"], 0), (to_j["atom"], -1)):
            if a >= 0 and float(np.linalg.norm(nuclei[a] - pts[side])) > 1e-8:
                ends.append((side, nuclei[a]))
        for side, nuc in ends:
            pts = np.vstack([nuc[None, :], pts]) if side == 0 else np.vstack([pts, nuc[None, :]])
        seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        rec.update({
            "points_bohr": pts,
            "length_bohr": float(np.sum(seg)),
            "reached_atoms": [int(to_i["atom"]), int(to_j["atom"])],
            "consistent_with_connectivity": bool(consistent),
        })
        del rec["sides"]
    return out


def _qtaim_cp_kinetic_densities(field, P):
    """G(r) and the Dirac kinetic density T_D(r) at the points P (None if unavailable)."""
    C = getattr(field, "_occupied_scalar_factor", None)
    try:
        if C is not None and hasattr(field, "property_field_values_occupied"):
            _rho, _lap, _psi, tau = field.property_field_values_occupied(
                P, C, 0.0, return_kinetic=True, return_occupied_spinors=True)
            return np.asarray(tau, float)
        if hasattr(field, "kinetic_density_values"):
            return np.asarray(field.kinetic_density_values(P), float)
    except Exception:
        return None
    return None


def _qtaim_critical_point_properties(field, cps, mol, bcp_diagnostics, args, bond_paths=None):
    """Local QTAIM descriptors at every critical point of the partitioned density.

    All CPs are evaluated in one batched call of the authoritative field (positive-
    energy 4c density).  The returned records feed critical_point_properties.json /
    .csv, the console summary and the molecular-graph viewer.
    """
    if not cps:
        return []
    P = np.asarray([cp.position for cp in cps], float)
    rho, grad, hess, lap = field.derivatives(P)
    rho = np.asarray(rho, float); grad = np.asarray(grad, float)
    hess = np.asarray(hess, float); lap = np.asarray(lap, float)
    try:
        comp = field.component_values(P)
        rho_L = np.asarray(comp["rho_large"], float); rho_S = np.asarray(comp["rho_small"], float)
    except Exception:
        rho_L = rho_S = np.full(len(P), np.nan)
    tau = _qtaim_cp_kinetic_densities(field, P)
    try:                                   # spin magnetization at the CPs (open shells; zero for closed shells)
        _m = np.asarray(field.spin_fields(P)["m"], float)
        _ax = _catrina_spin_axis(field)
    except Exception:
        _m = np.full((len(P), 3), np.nan); _ax = np.array([0.0, 0.0, 1.0])
    nuclei = np.asarray(mol.atom_coords(), float)
    labels = [f"{mol.atom_pure_symbol(A)}{A + 1}" for A in range(mol.natm)]
    out = []
    for idx, cp in enumerate(cps):
        H = 0.5 * (hess[idx] + hess[idx].T)
        w, v = np.linalg.eigh(H)  # ascending: lambda1 <= lambda2 <= lambda3
        G = float(tau[idx, 0]) if tau is not None else float("nan")
        TD = float(tau[idx, 1]) if tau is not None and tau.shape[1] > 1 else float("nan")
        L = float(lap[idx]); r = float(rho[idx])
        V = 0.25 * L - 2.0 * G          # non-relativistic local virial: V = 1/4 lap - 2G
        Htot = G + V                    # total energy density H = G + V
        dists = np.linalg.norm(nuclei - P[idx][None, :], axis=1)
        order = np.argsort(dists)
        rec = {
            "cp_id": _qtaim_cp_identifier(cp, idx),
            "type": cp.cp_type,
            "rank": int(cp.rank), "signature": int(cp.signature),
            "position_bohr": [float(x) for x in P[idx]],
            "position_angstrom": [float(x) * _QTAIM_BOHR_TO_ANGSTROM for x in P[idx]],
            "rho": r,
            "rho_large_component": float(rho_L[idx]),
            "rho_small_component": float(rho_S[idx]),
            "gradient_norm": float(np.linalg.norm(grad[idx])),
            "laplacian": L,
            "eigenvalues": [float(x) for x in w],
            "eigenvectors_columns": [[float(x) for x in v[:, k]] for k in range(3)],
            "ellipticity": None,
            "lambda1_over_lambda3": None,
            "G_lagrangian_kinetic": G,
            "K_hamiltonian_kinetic": G - 0.25 * L,
            "T_dirac_kinetic": TD,
            "V_potential_local_virial_NR": V,
            "H_total_energy_local_virial_NR": Htot,
            "abs_V_over_G": (abs(V) / G) if G > 0 else None,
            "G_over_rho": (G / r) if r > 0 else None,
            "H_over_rho": (Htot / r) if r > 0 else None,
            "nearest_atoms": [labels[int(a)] for a in order[:4]],
            "nearest_atom_distances_bohr": [float(dists[int(a)]) for a in order[:4]],
            "spin_density_norm": float(np.linalg.norm(_m[idx])),
            "spin_density_axis": float(_m[idx] @ _ax),
        }
        if cp.cp_type == "BCP":
            if w[0] < 0 and w[1] < 0:
                # Bond ellipticity eps = lambda1/lambda2 - 1 (|lambda1| >= |lambda2|).
                rec["ellipticity"] = float(w[0] / w[1] - 1.0)
            if w[2] > 0:
                rec["lambda1_over_lambda3"] = float(abs(w[0]) / w[2])
            if cp.atoms is not None:
                a_i, a_j = int(cp.atoms[0]), int(cp.atoms[1])
                gbl = float(np.linalg.norm(nuclei[a_i] - nuclei[a_j]))
                rec.update({
                    "atoms": [a_i, a_j],
                    "bond": f"{labels[a_i]}-{labels[a_j]}",
                    "geometric_bond_length_bohr": gbl,
                    "distance_to_atom_i_bohr": float(dists[a_i]),
                    "distance_to_atom_j_bohr": float(dists[a_j]),
                })
                bp = (bond_paths or {}).get(idx)
                if bp is not None:
                    rec.update({
                        "bond_path_length_bohr": float(bp["length_bohr"]),
                        "bond_path_minus_geometric_bohr": float(bp["length_bohr"] - gbl),
                        "bond_path_verified": bool(bp["consistent_with_connectivity"]),
                    })
        elif cp.cp_type in ("NCP", "NACP") and cp.atoms:
            a = int(cp.atoms[0])
            rec["atoms"] = [a]
            rec["displacement_from_nucleus_bohr"] = float(dists[a])
        out.append(rec)
    return out


_QTAIM_CP_CSV_FIELDS = [
    "cp_id", "type", "rank", "signature", "bond", "rho", "rho_large_component", "rho_small_component",
    "laplacian", "gradient_norm", "lambda1", "lambda2", "lambda3", "ellipticity", "lambda1_over_lambda3",
    "G_lagrangian_kinetic", "K_hamiltonian_kinetic", "T_dirac_kinetic", "V_potential_local_virial_NR",
    "H_total_energy_local_virial_NR", "abs_V_over_G", "G_over_rho", "H_over_rho",
    "spin_density_norm", "spin_density_axis", "geometric_bond_length_bohr", "bond_path_length_bohr", "bond_path_minus_geometric_bohr",
    "bond_path_verified", "distance_to_atom_i_bohr", "distance_to_atom_j_bohr",
    "displacement_from_nucleus_bohr", "x_bohr", "y_bohr", "z_bohr",
    "x_angstrom", "y_angstrom", "z_angstrom", "interaction_class", "bond_path_style",
]


_QTAIM_HBOND_ACCEPTORS = {"N", "O", "F", "P", "S", "Cl", "Se", "Br", "Te", "I"}


def _qtaim_classify_interaction(rec, mol):
    """Bonding regime of a BCP from its local descriptors (all in atomic units).

    * shared shell (covalent):   lap rho < 0
    * intermediate:              lap rho > 0 and H < 0 (Cremer and Kraka, Angew. Chem.
                                 Int. Ed. 23, 627 (1984)); 1 < |V|/G < 2 (Espinosa,
                                 Alkorta, Elguero and Molins, J. Chem. Phys. 117, 5529
                                 (2002)) -- polar, dative, metal-ligand bonds
    * closed shell:              lap rho > 0 and H >= 0 (|V|/G < 1): ionic, van der Waals
    * hydrogen bond:             a bond path H...X (X an acceptor element) with
                                 0.002 <= rho <= 0.05 and lap rho > 0 (the ranges of
                                 Koch and Popelier, J. Phys. Chem. 99, 9747 (1995), widened
                                 to include strong hydrogen bonds)
    * weak closed shell:         closed shell with rho < 0.05 (H...H contacts, halogen
                                 contacts, dispersion-dominated pairs)
    Hydrogen bonds and weak closed-shell interactions are drawn with dashed bond
    paths, every other bond path solid.  H and |V|/G use the local virial relation of
    the nonrelativistic density (the 4c G and K are exact); they are indicators, the
    classification never changes any QTAIM quantity.
    """
    lap = float(rec.get("laplacian", np.nan)); rho = float(rec.get("rho", np.nan))
    H = rec.get("H_total_energy_local_virial_NR")
    H = float(H) if isinstance(H, (int, float)) else np.nan
    atoms = rec.get("atoms") or []
    syms = [mol.atom_pure_symbol(int(a)) for a in atoms[:2]] if len(atoms) >= 2 else []
    if "NNA" in syms:
        cls = "non-nuclear attractor bond"
    elif not np.isfinite(lap):
        cls = "unknown"
    elif lap < 0.0:
        cls = "shared shell (covalent)"
    elif (len(syms) == 2 and "H" in syms and (set(syms) - {"H"}) & _QTAIM_HBOND_ACCEPTORS
          and 0.002 <= rho <= 0.05):
        cls = "hydrogen bond"
    elif np.isfinite(H) and H < 0.0:
        cls = "intermediate (polar / dative / metal-ligand)"
    elif rho < 0.05:
        cls = "weak closed shell"
    else:
        cls = "closed shell (ionic)"
    style = "dashed" if cls in ("hydrogen bond", "weak closed shell") else "solid"
    return cls, style


def _qtaim_write_cp_coordinates(state_dir, records, mol, title=""):
    """Coordinates of every CP: critical_points.xyz (angstrom) and
    critical_point_coordinates.csv (angstrom and bohr, type, label, rho, lap rho).

    XYZ pseudo-element symbols: Nn = non-nuclear attractor, Bc = bond CP,
    Rc = ring CP, Cc = cage CP; nuclei keep their element symbol.  The comment line of
    the XYZ file lists the CP identifiers in the same order."""
    sym = {"BCP": "Bc", "RCP": "Rc", "CCP": "Cc"}
    rows = []
    for r in records:
        t = r["type"]
        atoms = r.get("atoms") or []
        if t in ("NCP", "NACP"):
            a = int(atoms[0]) if atoms else -1
            nna = a >= 0 and mol.atom_pure_symbol(a) == "NNA"
            s = "Nn" if nna else (mol.atom_pure_symbol(a) if a >= 0 else "X")
            label = f"{mol.atom_pure_symbol(a)}{a + 1}" if a >= 0 else ""
            kind = "NNA" if nna else "NACP"
        else:
            s = sym.get(t, "X"); label = r.get("bond") or ""; kind = t
        rows.append((r["cp_id"], kind, s, label, r["position_angstrom"], r["position_bohr"], r.get("rho"), r.get("laplacian")))
    lines = [str(len(rows)), f"{title} critical points (angstrom): " + " ".join(f"{x[0]}={x[2]}" for x in rows)]
    lines += [f"{s:<3} {x:16.10f} {y:16.10f} {z:16.10f}" for _i, _k, s, _l, (x, y, z), _b, _r, _lp in rows]
    Path(state_dir, "critical_points.xyz").write_text("\n".join(lines) + "\n", encoding="utf-8")
    with Path(state_dir, "critical_point_coordinates.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["cp_id", "type", "label", "x_angstrom", "y_angstrom", "z_angstrom",
                    "x_bohr", "y_bohr", "z_bohr", "rho", "laplacian"])
        for cid, kind, _s, label, pa, pb, rho, lap in rows:
            w.writerow([cid, kind, label, *[f"{v:.10f}" for v in pa], *[f"{v:.10f}" for v in pb],
                        f"{float(rho):.10e}", f"{float(lap):.10e}"])
    return rows


def _qtaim_write_cp_property_csv(path, records):
    """Flat CSV of the CP descriptors (one row per CP; atomic units)."""
    with Path(path).open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=_QTAIM_CP_CSV_FIELDS, extrasaction="ignore")
        w.writeheader()
        for r in records:
            row = dict(r)
            row["lambda1"], row["lambda2"], row["lambda3"] = r["eigenvalues"]
            row["x_bohr"], row["y_bohr"], row["z_bohr"] = r["position_bohr"]
            row["x_angstrom"], row["y_angstrom"], row["z_angstrom"] = r["position_angstrom"]
            w.writerow(row)


def _qtaim_cp_summary_lines(records):
    """Fixed-width console table of the CP descriptors (atomic units)."""
    head = (f"{'CP':>9} {'type':>4} {'bond/atoms':>10} {'rho':>10} {'lap rho':>10} {'eps':>8} "
            f"{'l1':>9} {'l2':>9} {'l3':>9} {'G':>9} {'V(NR)':>9} {'H(NR)':>9} {'|V|/G':>6} {'BPL-GBL':>8}")
    lines = [head, "-" * len(head)]
    for r in records:
        if r["type"] in ("NCP", "NACP"):
            tag = r["nearest_atoms"][0]
        else:
            tag = r.get("bond") or ",".join(r.get("nearest_atoms", [])[:2])
        l1, l2, l3 = r["eigenvalues"]
        def f(x, fmt):
            return format(x, fmt) if isinstance(x, (int, float)) and np.isfinite(x) else "-"
        lines.append(
            f"{r['cp_id']:>9} {r['type']:>4} {tag:>10} {f(r['rho'],'10.6g')} {f(r['laplacian'],'10.6g')} "
            f"{f(r.get('ellipticity'),'8.4f'):>8} "
            f"{f(l1,'9.5g')} {f(l2,'9.5g')} {f(l3,'9.5g')} {f(r['G_lagrangian_kinetic'],'9.5g')} "
            f"{f(r['V_potential_local_virial_NR'],'9.5g')} {f(r['H_total_energy_local_virial_NR'],'9.5g')} "
            f"{f(r.get('abs_V_over_G'),'6.3f'):>6} {f(r.get('bond_path_minus_geometric_bohr'),'8.2e'):>8}"
        )
    return lines


def _qtaim_molecular_graph_payload(mol, records, bond_paths, args, title=""):
    """Extended molecular-graph document (schema qtaim-molecular-graph-v3)."""
    nodes = []
    for A in range(mol.natm):
        sym = mol.atom_pure_symbol(A)
        xyz = np.asarray(mol.atom_coord(A), float)
        nodes.append({"atom_index": A, "element": sym, "label": f"{sym}{A + 1}",
                      "position_bohr": xyz.tolist(),
                      "position_angstrom": (xyz * _QTAIM_BOHR_TO_ANGSTROM).tolist(),
                      "color": _QTAIM_CPK_COLORS.get(sym, "#ff69b4")})
    paths = []
    for idx, bp in sorted((bond_paths or {}).items()):
        rec = next((r for r in records if r["cp_id"].endswith(f"_{idx + 1:04d}")), None)
        if rec is None:
            continue
        paths.append({"bcp": rec["cp_id"], "atoms": rec.get("atoms"), "bond": rec.get("bond"),
                      "interaction_class": rec.get("interaction_class"),
                      "style": rec.get("bond_path_style", "solid"),
                      "length_bohr": bp["length_bohr"],
                      "consistent_with_connectivity": bp["consistent_with_connectivity"],
                      "points_bohr": np.round(np.asarray(bp["points_bohr"], float), 6).tolist()})
    counts = {t: sum(1 for r in records if r["type"] == t) for t in ("NCP", "BCP", "RCP", "CCP")}
    n, b, r_, c = counts["NCP"], counts["BCP"], counts["RCP"], counts["CCP"]
    counts["NNA"] = sum(1 for nd in nodes if nd["element"] == "NNA")   # included in NCP (pseudo-atoms)
    return {
        "schema": "qtaim-molecular-graph-v3",
        "title": str(title),
        "program": f"{PROGRAM_NAME} {PROGRAM_VERSION} (engine {SCRIPT_VERSION})",
        "density": ("positive-energy (electronic) 4c density of the converged Dirac-Coulomb"
                    f"{'-Breit' if str(getattr(args, 'dhf_interaction', '')).lower() == 'breit' else ''} "
                    "state after MMF-X2C decoupling; spin-orbit coupling included"),
        "units": {"length": "bohr", "rho": "e/bohr^3", "laplacian": "e/bohr^5", "energy_density": "hartree/bohr^3"},
        "counts": counts,
        "poincare_hopf": {"n-b+r-c": int(n - b + r_ - c), "satisfied": bool(n - b + r_ - c == 1)},
        "nodes": nodes,
        "critical_points": records,
        "bond_paths": paths,
    }


_QTAIM_MOLGRAPH_HTML = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>QTAIM molecular graph</title>
<style>
 :root{--bg:#ffffff;--fg:#1d1d1f;--muted:#6b6b70;--panel:#f4f4f6;--line:#d9d9de}
 @media (prefers-color-scheme:dark){:root{--bg:#141417;--fg:#ececf1;--muted:#a0a0aa;--panel:#1e1e23;--line:#33333a}}
 :root[data-bg="black"]{--bg:#000000;--fg:#ececf1;--muted:#a0a0aa;--panel:#16161a;--line:#2c2c33}
 html,body{margin:0;height:100%;background:var(--bg);color:var(--fg);font:13px/1.4 system-ui,-apple-system,Segoe UI,Roboto,sans-serif}
 #wrap{display:flex;height:100%}
 #side{width:310px;flex:none;overflow:auto;padding:14px 16px;background:var(--panel);border-right:1px solid var(--line)}
 #view{flex:1;position:relative}
 canvas{width:100%;height:100%;display:block;cursor:grab}
 h1{font-size:15px;margin:0 0 4px} h2{font-size:12.5px;margin:12px 0 4px;text-transform:uppercase;letter-spacing:.04em;color:var(--muted)}
 .muted{color:var(--muted)} label{display:block;margin:3px 0}
 .sw{display:inline-block;width:11px;height:11px;border-radius:50%;margin-right:6px;vertical-align:-1px;border:1px solid #0003}
 #tip{position:absolute;pointer-events:none;background:var(--panel);border:1px solid var(--line);border-radius:6px;
      padding:6px 8px;font-size:12px;display:none;white-space:pre;box-shadow:0 2px 8px #0002}
 button{margin:6px 4px 0 0;padding:5px 10px;border:1px solid var(--line);border-radius:6px;background:var(--bg);color:var(--fg);cursor:pointer}
 select{background:var(--bg);color:var(--fg);border:1px solid var(--line);border-radius:5px;padding:2px 4px}
 #atomsel{display:grid;grid-template-columns:repeat(3,1fr);gap:0 6px}
 table{border-collapse:collapse;width:100%;font-size:11.5px;margin-top:6px} td,th{padding:2px 4px;border-bottom:1px solid var(--line);text-align:right}
 th:first-child,td:first-child{text-align:left}
 .row{display:flex;gap:6px;align-items:center;margin:3px 0} .row label{margin:0}
 input[type=text],input[type=number]{background:var(--bg);color:var(--fg);border:1px solid var(--line);border-radius:5px;padding:2px 5px;width:100%;box-sizing:border-box;font:12px ui-monospace,Menlo,Consolas,monospace}
 textarea{width:100%;box-sizing:border-box;height:54px;background:var(--bg);color:var(--fg);border:1px solid var(--line);border-radius:5px;font:11px ui-monospace,Menlo,Consolas,monospace;resize:vertical}
 .pick{outline:2px solid #e8590c} .maplist div{padding:3px 5px;border-radius:5px;cursor:pointer;margin:2px 0;border:1px solid transparent}
 .maplist div:hover{border-color:var(--line)} .maplist div.sel{background:var(--bg);border-color:#1c7ed6}
 #mapbox{position:absolute;right:12px;top:12px;width:min(46%,520px);background:var(--panel);border:1px solid var(--line);border-radius:8px;box-shadow:0 4px 18px #0003;display:none;padding:8px}
 #mapbox canvas{width:100%;height:auto;cursor:crosshair;border-radius:4px} #mapread{font:12px ui-monospace,Menlo,Consolas,monospace;margin-top:4px;min-height:16px}
 #mapbox .hd{display:flex;justify-content:space-between;align-items:center;gap:8px;font-size:12px} #mapbox a{color:#1c7ed6}
 .note{font-size:11.5px;color:var(--muted)}
 @media (max-width:700px){#wrap{flex-direction:column}#side{width:auto;max-height:42%}#mapbox{width:calc(100% - 24px)}}
</style></head><body>
<div id="wrap"><div id="side">
 <h1 id="ttl">QTAIM molecular graph</h1>
 <div class="muted" id="sub"></div>
 <h2>Molecular graph</h2>
 <label><input type="checkbox" id="cAtoms" checked> Nuclei</label>
 <label><input type="checkbox" id="cLabels" checked> Atom labels</label>
 <label><input type="checkbox" id="cPaths" checked> Bond paths <span class="muted">(dashed: H-bonds, weak contacts)</span></label>
 <label><input type="checkbox" id="cBCP" checked> <span class="sw" style="background:#2fb344"></span>Bond CPs (3,-1)</label>
 <label><input type="checkbox" id="cRCP" checked> <span class="sw" style="background:#e03131"></span>Ring CPs (3,+1)</label>
 <label><input type="checkbox" id="cCCP" checked> <span class="sw" style="background:#1c7ed6"></span>Cage CPs (3,+3)</label>
 <label><input type="checkbox" id="cCPlab"> CP labels</label>
 <h2>Gradient field &amp; atoms</h2>
 <label><input type="checkbox" id="cBasin"> Atomic basin paths</label>
 <label><input type="checkbox" id="cIAS"> Interatomic-surface paths</label>
 <label><input type="checkbox" id="cEnv"> Atomic envelopes <span class="muted" id="isoLab"></span></label>
 <label style="margin-left:22px">style <select id="envStyle"><option value="dots">dots</option><option value="surface">surface</option><option value="glass">see-through</option></select></label>
 <div class="muted" style="margin:6px 0 2px">Atoms shown in these layers:</div>
 <div id="atomsel"></div>
 <button id="allA">All</button><button id="noneA">None</button>
 <h2>View</h2>
 <label>Background <select id="bgSel"><option value="auto">theme</option><option value="black">black</option></select></label>
 <button id="png">Save PNG</button><button id="reset">Reset view</button>
 <div class="muted" style="margin-top:8px">Drag: rotate &middot; Shift/right-drag: pan &middot; Wheel: zoom &middot; Hover a CP or nucleus for its data.</div>
 <h2>&nabla;&sup2;&rho; plane maps</h2>
 <div class="maplist" id="maplist"></div>
 <label><input type="checkbox" id="cMapPlane" checked> Draw the selected map on its plane</label>
 <label><input type="checkbox" id="cFace" checked> Turn the view to face the plane</label>
 <h2>New plane</h2>
 <div class="row"><select id="pMode"><option value="atoms">three points</option><option value="vectors">point + two vectors</option></select>
  <button id="pPick" title="Click nuclei or CPs in the 3D view to fill the fields">Pick in 3D</button></div>
 <div id="pAtoms"><input type="text" id="p1" placeholder="P1: atom (C3, 3), CP (BCP_0004) or x,y,z Å"><input type="text" id="p2" placeholder="P2"><input type="text" id="p3" placeholder="P3 (empty: plane containing the P1-P2 axis)"></div>
 <div id="pVec" style="display:none"><input type="text" id="pO" placeholder="origin: atom, CP or x,y,z Å"><input type="text" id="pU" placeholder="u: ux,uy,uz"><input type="text" id="pV" placeholder="v: vx,vy,vz"></div>
 <div class="row"><span class="note">half-width (Å)</span><input type="text" id="pExt" value="auto" style="width:70px"><span class="note">grid</span><input type="number" id="pGrid" value="320" style="width:70px"></div>
 <label><input type="checkbox" id="cNewPlane" checked> Show this plane in 3D</label>
 <div class="note" id="pMsg"></div>
 <textarea id="pCmd" readonly></textarea>
 <button id="pCopy">Copy command</button><button id="pFace">Face plane</button><button id="pRun" style="display:none">Compute map</button>
 <div class="note" id="srvMsg">Run the command in the folder of the .gbw file (the SCF and the critical points are read from the cache), or start the viewer server (<code>--viewer-server</code>) to compute maps from this page.</div>
 <table id="tbl"></table>
</div><div id="view"><canvas id="cv"></canvas><div id="tip"></div>
 <div id="mapbox"><div class="hd"><b id="mapttl"></b><span><span id="maplinks"></span> &nbsp;<a href="#" id="mapclose">close</a></span></div>
 <canvas id="mapcv"></canvas><div id="mapread">&nbsp;</div></div></div></div>
<script>
const G = __GRAPH_JSON__;
const F = G.flow || {basin_paths:[],ias_paths:[],envelopes:[],selected_atoms:[]};
const cv=document.getElementById('cv'), ctx=cv.getContext('2d'), tip=document.getElementById('tip');
document.getElementById('ttl').textContent = G.title || 'QTAIM molecular graph';
document.getElementById('sub').textContent = `${G.program} | ${G.counts.NCP-(G.counts.NNA||0)} NACP${G.counts.NNA?', '+G.counts.NNA+' NNA':''}, ${G.counts.BCP} BCP, ${G.counts.RCP} RCP, ${G.counts.CCP} CCP${(G.critical_rings||[]).length?', '+G.critical_rings.length+' critical ring'+(G.critical_rings.length>1?'s':''):''} | n-b+r-c = ${G.poincare_hopf['n-b+r-c']}`;
document.getElementById('isoLab').textContent = F.rho_iso ? `(rho = ${F.rho_iso})` : '';
const CPCOL={BCP:'#2fb344',RCP:'#e03131',CCP:'#1c7ed6'};
// Covalent radii (angstrom; Cordero et al., Dalton Trans. 2008, 2832) used only for sphere sizes.
const COV={H:0.31,He:0.28,Li:1.28,Be:0.96,B:0.84,C:0.76,N:0.71,O:0.66,F:0.57,Ne:0.58,Na:1.66,Mg:1.41,Al:1.21,Si:1.11,P:1.07,S:1.05,Cl:1.02,Ar:1.06,K:2.03,Ca:1.76,Sc:1.70,Ti:1.60,V:1.53,Cr:1.39,Mn:1.39,Fe:1.32,Co:1.26,Ni:1.24,Cu:1.32,Zn:1.22,Ga:1.22,Ge:1.20,As:1.19,Se:1.20,Br:1.20,Kr:1.16,Rb:2.20,Sr:1.95,Y:1.90,Zr:1.75,Nb:1.64,Mo:1.54,Tc:1.47,Ru:1.46,Rh:1.42,Pd:1.39,Ag:1.45,Cd:1.44,In:1.42,Sn:1.39,Sb:1.39,Te:1.38,I:1.39,Xe:1.40,Cs:2.44,Ba:2.15,La:2.07,Ce:2.04,Pr:2.03,Nd:2.01,Sm:1.98,Eu:1.98,Gd:1.96,Tb:1.94,Dy:1.92,Ho:1.92,Er:1.89,Tm:1.90,Yb:1.87,Lu:1.87,Hf:1.75,Ta:1.70,W:1.62,Re:1.51,Os:1.44,Ir:1.41,Pt:1.36,Au:1.36,Hg:1.32,Tl:1.45,Pb:1.46,Bi:1.48,Po:1.40,At:1.50,Rn:1.50,Fr:2.60,Ra:2.21,Ac:2.15,Th:2.06,Pa:2.00,U:1.96,Np:1.90,Pu:1.87,Am:1.80,Cm:1.69,NNA:0.35};
const hasFlow = F.basin_paths.length+F.ias_paths.length+F.envelopes.length>0;
['cBasin','cIAS','cEnv','envStyle'].forEach(id=>{document.getElementById(id).disabled=!hasFlow});
// atom selector (only atoms for which flow layers were computed)
const asel=document.getElementById('atomsel'); const shown=new Set(F.selected_atoms);
F.selected_atoms.forEach(a=>{const n=G.nodes[a];const l=document.createElement('label');
 l.innerHTML=`<input type="checkbox" data-a="${a}" checked> <span class="sw" style="background:${n.color}"></span>${n.label}`;asel.appendChild(l)});
asel.addEventListener('change',e=>{const a=+e.target.dataset.a;e.target.checked?shown.add(a):shown.delete(a);draw()});
document.getElementById('allA').onclick=()=>{asel.querySelectorAll('input').forEach(i=>{i.checked=true;shown.add(+i.dataset.a)});draw()};
document.getElementById('noneA').onclick=()=>{asel.querySelectorAll('input').forEach(i=>{i.checked=false;shown.delete(+i.dataset.a)});draw()};
let cen=[0,0,0]; G.nodes.forEach(n=>{for(let k=0;k<3;k++)cen[k]+=n.position_bohr[k]/G.nodes.length});
let span=2.5; G.nodes.forEach(n=>{const d=Math.hypot(...n.position_bohr.map((x,k)=>x-cen[k]));span=Math.max(span,d)});
F.envelopes.forEach(e=>e.points_bohr.forEach(p=>{span=Math.max(span,0.8*Math.hypot(p[0]-cen[0],p[1]-cen[1],p[2]-cen[2]))}));
// initial view: look along the axis of least spread of the nuclei (the normal of a planar molecule)
function eig3(A){let V=[[1,0,0],[0,1,0],[0,0,1]];A=A.map(r=>r.slice());
 for(let it=0;it<50;it++){let p=0,q=1,m=Math.abs(A[0][1]);if(Math.abs(A[0][2])>m){p=0;q=2;m=Math.abs(A[0][2])}if(Math.abs(A[1][2])>m){p=1;q=2;m=Math.abs(A[1][2])}
  if(m<1e-12)break;const th=0.5*Math.atan2(2*A[p][q],A[q][q]-A[p][p]),c=Math.cos(th),s=Math.sin(th);
  for(let k=0;k<3;k++){const akp=A[k][p],akq=A[k][q];A[k][p]=c*akp-s*akq;A[k][q]=s*akp+c*akq}
  for(let k=0;k<3;k++){const apk=A[p][k],aqk=A[q][k];A[p][k]=c*apk-s*aqk;A[q][k]=s*apk+c*aqk}
  for(let k=0;k<3;k++){const vkp=V[k][p],vkq=V[k][q];V[k][p]=c*vkp-s*vkq;V[k][q]=s*vkp+c*vkq}}
 return [[0,1,2].map(i=>A[i][i]),V]}
function initialR(){const C=[[0,0,0],[0,0,0],[0,0,0]];G.nodes.forEach(n=>{const d=n.position_bohr.map((x,k)=>x-cen[k]);
 for(let i=0;i<3;i++)for(let j=0;j<3;j++)C[i][j]+=d[i]*d[j]});if(G.nodes.length<3)return [[1,0,0],[0,1,0],[0,0,1]];
 const [w,V]=eig3(C);const o=[0,1,2].sort((a,b)=>w[b]-w[a]);const e=o.map(k=>[V[0][k],V[1][k],V[2][k]]);
 e[2]=[e[0][1]*e[1][2]-e[0][2]*e[1][1],e[0][2]*e[1][0]-e[0][0]*e[1][2],e[0][0]*e[1][1]-e[0][1]*e[1][0]];return e}
const R0=initialR();
let R=R0.map(r=>r.slice()), zoom=1, pan=[0,0];
function mul(A,B){return A.map(r=>B[0].map((_,j)=>r.reduce((s,a,k)=>s+a*B[k][j],0)))}
function rot(ax,ang){const c=Math.cos(ang),s=Math.sin(ang);return ax==='x'?[[1,0,0],[0,c,-s],[0,s,c]]:[[c,0,s],[0,1,0],[-s,0,c]]}
function view(p){return [0,1,2].map(i=>R[i][0]*(p[0]-cen[0])+R[i][1]*(p[1]-cen[1])+R[i][2]*(p[2]-cen[2]))}
function proj(p){const q=view(p);const W=cv.width,H=cv.height,s=zoom*0.42*Math.min(W,H)/span, persp=1/(1-q[2]/(6*span));
 return {x:W/2+pan[0]+q[0]*s*persp,y:H/2+pan[1]-q[1]*s*persp,z:q[2],s:s*persp}}
function rgb(hex){const n=parseInt(hex.slice(1),16);return [n>>16,(n>>8)&255,n&255]}
function shade(hex,f){let [r,g,b]=rgb(hex);r=Math.min(255,Math.round(r*f));g=Math.min(255,Math.round(g*f));b=Math.min(255,Math.round(b*f));return `rgb(${r},${g},${b})`}
function lineCol(hex,a){let [r,g,b]=rgb(hex);const dark=getComputedStyle(document.documentElement).getPropertyValue('--bg').trim()!=='#ffffff';
 if(!dark && r+g+b>660){r=g=b=150} return `rgba(${r},${g},${b},${a})`}
let hit=[];
function draw(){
 const dpr=window.devicePixelRatio||1, w=cv.clientWidth, h=cv.clientHeight;
 if(cv.width!==w*dpr||cv.height!==h*dpr){cv.width=w*dpr;cv.height=h*dpr}
 ctx.fillStyle=getComputedStyle(document.body).backgroundColor; ctx.fillRect(0,0,cv.width,cv.height);
 const items=[]; hit=[]; const on=id=>document.getElementById(id).checked;
 const poly=(pts,col,lw,a)=>{const P=pts.map(proj);const z=P.reduce((s,p)=>s+p.z,0)/P.length;
   items.push({z:z,f:()=>{ctx.strokeStyle=lineCol(col,a);ctx.lineWidth=lw*dpr;ctx.lineJoin='round';ctx.beginPath();ctx.moveTo(P[0].x,P[0].y);for(let i=1;i<P.length;i++)ctx.lineTo(P[i].x,P[i].y);ctx.stroke()}})};
 if(on('cBasin')) F.basin_paths.forEach(bp=>{if(shown.has(bp.atom)&&bp.points_bohr.length>1) poly(bp.points_bohr,G.nodes[bp.atom].color,0.8,0.85)});
 if(on('cIAS')) F.ias_paths.forEach(ip=>{const a=ip.atoms.find(x=>shown.has(x)); if(a!==undefined&&ip.points_bohr.length>1) poly(ip.points_bohr,G.nodes[a].color,1.0,0.95)});
 if(on('cEnv')) F.envelopes.forEach(e=>{if(!shown.has(e.atom))return;const col=G.nodes[e.atom].color;const P=e.points_bohr.map(proj);
   const est=document.getElementById('envStyle').value;
   if(est!=='dots' && e.triangles.length){const glass=est==='glass';
     e.triangles.forEach(t=>{const a=e.points_bohr[t[0]],b=e.points_bohr[t[1]],c=e.points_bohr[t[2]];
       const va=view(a),vb=view(b),vc=view(c);const n=[(vb[1]-va[1])*(vc[2]-va[2])-(vb[2]-va[2])*(vc[1]-va[1]),(vb[2]-va[2])*(vc[0]-va[0])-(vb[0]-va[0])*(vc[2]-va[2]),(vb[0]-va[0])*(vc[1]-va[1])-(vb[1]-va[1])*(vc[0]-va[0])];
       const ln=Math.hypot(...n)||1;if(!glass&&n[2]<=0)return;  // triangles are oriented outwards: cull back faces
       const lam=0.35+0.65*Math.abs(n[2]/ln);const p=[P[t[0]],P[t[1]],P[t[2]]];
       items.push({z:(p[0].z+p[1].z+p[2].z)/3,f:()=>{ctx.fillStyle=shade(col,lam);ctx.globalAlpha=glass?0.45:0.92;ctx.beginPath();ctx.moveTo(p[0].x,p[0].y);ctx.lineTo(p[1].x,p[1].y);ctx.lineTo(p[2].x,p[2].y);ctx.closePath();ctx.fill();if(!glass){ctx.strokeStyle=ctx.fillStyle;ctx.lineWidth=0.7*dpr;ctx.lineJoin='round';ctx.stroke()}ctx.globalAlpha=1}})})
   } else P.forEach(p=>items.push({z:p.z,f:()=>{ctx.fillStyle=lineCol(col,0.9);ctx.fillRect(p.x-1.1*dpr,p.y-1.1*dpr,2.2*dpr,2.2*dpr)}}))});
 if(on('cPaths')) G.bond_paths.forEach(bp=>{
   const ends=(bp.atoms||[]).map(a=>G.nodes[a]).filter(Boolean);
   const pts=bp.points_bohr.filter(q=>!ends.some(n=>Math.hypot(q[0]-n.position_bohr[0],q[1]-n.position_bohr[1],q[2]-n.position_bohr[2])<0.30*(COV[n.element]||1.6)/0.529177));
   const P=pts.map(proj); const dashed=bp.style==='dashed';
   // dashed bond paths (hydrogen bonds, weak closed-shell contacts): the dash phase follows
   // the accumulated screen length so the pattern runs continuously along the path
   const S=[0]; for(let i=1;i<P.length;i++) S.push(S[i-1]+Math.hypot(P[i].x-P[i-1].x,P[i].y-P[i-1].y));
   for(let i=0;i+1<P.length;i++) items.push({z:(P[i].z+P[i+1].z)/2,f:()=>{ctx.strokeStyle='#8a6a48';ctx.lineWidth=(dashed?1.7:2.4)*dpr;ctx.lineCap=dashed?'butt':'round';
     if(dashed){ctx.setLineDash([6*dpr,5*dpr]);ctx.lineDashOffset=-S[i]}
     ctx.beginPath();ctx.moveTo(P[i].x,P[i].y);ctx.lineTo(P[i+1].x,P[i+1].y);ctx.stroke();ctx.setLineDash([])}})});
 // critical rings of a linear molecule (rank-2 circles forced by the axial symmetry) and the
 // meridians of their bond surfaces
 (G.critical_rings||[]).forEach(cr=>{if(!on('cBCP'))return;const col=cr.kind==='saddle ring'?CPCOL.BCP:cr.kind==='ring of minima'?CPCOL.CCP:'#f2c200';
   if(on('cPaths'))(cr.meridians_bohr||[]).forEach(m=>{const Q=m.map(proj);for(let i=0;i+1<Q.length;i++)items.push({z:(Q[i].z+Q[i+1].z)/2,f:()=>{ctx.strokeStyle='#8a6a48';ctx.globalAlpha=0.55;ctx.lineWidth=1.3*dpr;ctx.beginPath();ctx.moveTo(Q[i].x,Q[i].y);ctx.lineTo(Q[i+1].x,Q[i+1].y);ctx.stroke();ctx.globalAlpha=1}})});
   const P=cr.circle_bohr.map(proj);for(let i=0;i<P.length;i++){const a=P[i],b=P[(i+1)%P.length];items.push({z:(a.z+b.z)/2+1e-6,f:()=>{ctx.strokeStyle=col;ctx.lineWidth=2.6*dpr;ctx.lineCap='round';ctx.beginPath();ctx.moveTo(a.x,a.y);ctx.lineTo(b.x,b.y);ctx.stroke()}})}
   P.forEach((p,i)=>{if(i%6)return;hit.push({x:p.x,y:p.y,r:5*dpr,ref:null,t:`${cr.id} ${cr.kind} (rank 2, axial symmetry)\nradius ${(cr.radius_bohr*0.529177).toFixed(4)} Å\nrho = ${cr.rho.toExponential(5)}\nlap rho = ${cr.laplacian.toExponential(5)}${cr.links&&cr.links.length?'\nlinks '+cr.links.join(' – '):''}`})})});
 if(on('cAtoms')) G.nodes.forEach(n=>{const p=proj(n.position_bohr), r=Math.max(4*dpr,0.30*(COV[n.element]||1.6)/0.529177*p.s);
   items.push({z:p.z,f:()=>{const g=ctx.createRadialGradient(p.x-r/3,p.y-r/3,r/6,p.x,p.y,r);
     g.addColorStop(0,shade(n.color,1.6));g.addColorStop(1,shade(n.color,0.75));ctx.fillStyle=g;ctx.beginPath();ctx.arc(p.x,p.y,r,0,7);ctx.fill();
     ctx.strokeStyle='#0005';ctx.lineWidth=1*dpr;ctx.stroke();
     if(on('cLabels')){ctx.fillStyle=getComputedStyle(document.body).color;ctx.font=`${12*dpr}px system-ui`;ctx.fillText(n.label,p.x+r+2*dpr,p.y-r/2)}}});
   hit.push({x:p.x,y:p.y,r:r,ref:n.label,t:n.label+`\n(${n.position_angstrom.map(v=>v.toFixed(4)).join(', ')}) Å`})});
 G.critical_points.forEach(c=>{if(!CPCOL[c.type]||!on('c'+c.type))return;const p=proj(c.position_bohr),r=Math.max(3*dpr,0.075*p.s);
   items.push({z:p.z+1e-6,f:()=>{ctx.fillStyle=CPCOL[c.type];ctx.beginPath();ctx.arc(p.x,p.y,r,0,7);ctx.fill();ctx.strokeStyle='#0006';ctx.lineWidth=1*dpr;ctx.stroke();
     if(on('cCPlab')){ctx.fillStyle=CPCOL[c.type];ctx.font=`${10.5*dpr}px system-ui`;ctx.fillText(c.cp_id,p.x+r+2*dpr,p.y+r+8*dpr)}}});
   const e=c.ellipticity==null?'':`\neps = ${c.ellipticity.toFixed(4)}`;
   hit.push({x:p.x,y:p.y,r:r+3*dpr,ref:c.cp_id,t:`${c.cp_id} ${c.bond?'('+c.bond+')':''}${c.interaction_class?'\n'+c.interaction_class:''}\n(${c.position_angstrom.map(v=>v.toFixed(4)).join(', ')}) Å\nrho = ${c.rho.toExponential(5)}\nlap rho = ${c.laplacian.toExponential(5)}${e}\nlambda = ${c.eigenvalues.map(v=>v.toFixed(4)).join(', ')}\nG = ${c.G_lagrangian_kinetic.toFixed(5)}  H(NR) = ${c.H_total_energy_local_virial_NR.toFixed(5)}`})});
 planeItems(items,dpr);
 items.sort((a,b)=>a.z-b.z).forEach(it=>it.f());
}
let drag=null;
cv.addEventListener('mousedown',e=>{drag={x:e.clientX,y:e.clientY,pan:e.shiftKey||e.button===2};cv.style.cursor='grabbing'});
cv.addEventListener('contextmenu',e=>e.preventDefault());
window.addEventListener('mouseup',()=>{drag=null;cv.style.cursor='grab'});
window.addEventListener('mousemove',e=>{const dpr=window.devicePixelRatio||1;
 if(drag){const dx=e.clientX-drag.x,dy=e.clientY-drag.y;drag.x=e.clientX;drag.y=e.clientY;
  if(drag.pan){pan[0]+=dx*dpr;pan[1]+=dy*dpr}else{R=mul(rot('y',dx*0.01),mul(rot('x',dy*0.01),R))} draw();return}
 const b=cv.getBoundingClientRect(),mx=(e.clientX-b.left)*dpr,my=(e.clientY-b.top)*dpr;
 const h=hit.filter(o=>Math.hypot(o.x-mx,o.y-my)<=o.r).pop();
 if(h){tip.style.display='block';tip.textContent=h.t;tip.style.left=(e.clientX-b.left+14)+'px';tip.style.top=(e.clientY-b.top+10)+'px'}else tip.style.display='none'});
cv.addEventListener('wheel',e=>{e.preventDefault();zoom*=Math.exp(-e.deltaY*0.001);draw()},{passive:false});
document.querySelectorAll('#side > label input, #side select').forEach(i=>i.addEventListener('change',draw));
document.getElementById('bgSel').addEventListener('change',e=>{document.documentElement.dataset.bg=e.target.value==='black'?'black':'';draw()});
document.getElementById('reset').onclick=()=>{R=R0.map(r=>r.slice());zoom=1;pan=[0,0];draw()};
document.getElementById('png').onclick=()=>{const a=document.createElement('a');a.download='molecular_graph.png';a.href=cv.toDataURL('image/png');a.click()};
window.addEventListener('resize',draw);
const tb=document.getElementById('tbl');
const SHORT={'shared shell (covalent)':'cov','intermediate (polar / dative / metal-ligand)':'int','closed shell (ionic)':'cs','weak closed shell':'weak','hydrogen bond':'HB','non-nuclear attractor bond':'NNA'};
tb.innerHTML='<tr><th>CP</th><th>bond</th><th>rho</th><th>lap</th><th>eps</th><th>type</th></tr>'+G.critical_points.filter(c=>c.type!=='NCP').map(c=>
 `<tr><td>${c.cp_id}</td><td>${c.bond||''}</td><td>${c.rho.toFixed(4)}</td><td>${c.laplacian.toFixed(4)}</td><td>${c.ellipticity==null?'':c.ellipticity.toFixed(3)}</td><td>${SHORT[c.interaction_class]||''}</td></tr>`).join('');
// ---------------------------------------------------------------------------
// Laplacian maps: gallery, read-out, map drawn on its plane, plane builder
// ---------------------------------------------------------------------------
const LM = G.laplacian_maps || [];
const BOHR = 0.529177210903;
const RDBU=['#67001f','#b2182b','#d6604d','#f4a582','#fddbc7','#f7f7f7','#d1e5f0','#92c5de','#4393c3','#2166ac','#053061'];
function rdbu(val,vlim,lt){let s=Math.sign(val)*Math.log10(1+Math.abs(val)/lt)/Math.log10(1+vlim/lt);s=Math.max(-1,Math.min(1,s));
 const t=(s+1)/2*(RDBU.length-1),i=Math.min(RDBU.length-2,Math.floor(t)),f=t-i;const a=rgb(RDBU[i]),b=rgb(RDBU[i+1]);
 return [0,1,2].map(k=>Math.round(a[k]+(b[k]-a[k])*f))}
function decodeGrid(m){const g=m.grid_e_per_A5;const bin=atob(g.b64);const u8=new Uint8Array(bin.length);for(let i=0;i<bin.length;i++)u8[i]=bin.charCodeAt(i);
 return {nx:g.nx,ny:g.ny,v:new Float32Array(u8.buffer)}}
function mapImage(m){if(m._img)return m._img;const g=decodeGrid(m);m._grid=g;const c=document.createElement('canvas');c.width=g.nx;c.height=g.ny;
 const cx=c.getContext('2d'),im=cx.createImageData(g.nx,g.ny);
 for(let j=0;j<g.ny;j++)for(let i=0;i<g.nx;i++){const v=g.v[j*g.nx+i],col=rdbu(v,5,0.1),o=((g.ny-1-j)*g.nx+i)*4;im.data[o]=col[0];im.data[o+1]=col[1];im.data[o+2]=col[2];im.data[o+3]=255}
 cx.putImageData(im,0,0);m._img=c;return c}
let selMap=-1;
function corners(o,u,v,e){return [[e[0],e[2]],[e[1],e[2]],[e[1],e[3]],[e[0],e[3]]].map(([a,b])=>[0,1,2].map(k=>o[k]+a*u[k]+b*v[k]))}
function planeItems(items,dpr){
 if(selMap>=0 && document.getElementById('cMapPlane').checked){const m=LM[selMap];const C=corners(m.origin_bohr,m.u,m.v,m.extent_bohr).map(proj);
  const z=C.reduce((s,p)=>s+p.z,0)/4;const img=mapImage(m);
  items.push({z:z-1e3,f:()=>{ctx.save();ctx.globalAlpha=0.82;
   // affine map of the image (nx x ny, top row = max y) onto the projected plane (corner 3 = top-left)
   const p0=C[3],p1=C[2],p3=C[0];ctx.setTransform((p1.x-p0.x)/img.width,(p1.y-p0.y)/img.width,(p3.x-p0.x)/img.height,(p3.y-p0.y)/img.height,p0.x,p0.y);
   ctx.imageSmoothingEnabled=true;ctx.drawImage(img,0,0);ctx.restore();
   ctx.strokeStyle='#1c7ed6';ctx.lineWidth=1.2*dpr;ctx.beginPath();C.forEach((p,i)=>i?ctx.lineTo(p.x,p.y):ctx.moveTo(p.x,p.y));ctx.closePath();ctx.stroke()}})}
 const np=newPlane();
 if(np && document.getElementById('cNewPlane').checked){const C=corners(np.o,np.u,np.v,np.e).map(proj);const z=C.reduce((s,p)=>s+p.z,0)/4;
  items.push({z:z-1e3,f:()=>{ctx.fillStyle='rgba(232,89,12,0.13)';ctx.strokeStyle='#e8590c';ctx.lineWidth=1.4*dpr;ctx.setLineDash([6*dpr,4*dpr]);
   ctx.beginPath();C.forEach((p,i)=>i?ctx.lineTo(p.x,p.y):ctx.moveTo(p.x,p.y));ctx.closePath();ctx.fill();ctx.stroke();ctx.setLineDash([]);
   np.pts.forEach((q,i)=>{const p=proj(q);ctx.fillStyle='#e8590c';ctx.beginPath();ctx.arc(p.x,p.y,4*dpr,0,7);ctx.fill();
     ctx.font=`bold ${11*dpr}px system-ui`;ctx.fillText(np.kind==='atoms'?'P'+(i+1):(i?'':'O'),p.x+5*dpr,p.y-5*dpr)})}})}
}
const ml=document.getElementById('maplist');
function listMaps(){ml.innerHTML=LM.length?'':'<div class="note" style="cursor:default">no maps yet: define a plane below</div>';
 LM.forEach((m,i)=>{const d=document.createElement('div');d.textContent=`${i+1}. ${m.definition}`;if(i===selMap)d.className='sel';d.onclick=()=>showMap(i);ml.appendChild(d)})}
const mb=document.getElementById('mapbox'),mcv=document.getElementById('mapcv'),mread=document.getElementById('mapread');
function facePlane(u,v){const w=cross(u,v);R=[u.slice(),v.slice(),w];pan=[0,0]}
function showMap(i){selMap=i;listMaps();const m=LM[i];const img=mapImage(m);mb.style.display='block';
 if(document.getElementById('cFace').checked)facePlane(m.u,m.v);
 document.getElementById('mapttl').textContent=`map ${i+1}: ${m.definition}`;
 document.getElementById('maplinks').innerHTML=(m.files||[]).map(f=>`<a href="${f}" target="_blank">${f.split('.').pop().toUpperCase()}</a>`).join(' ');
 const W=520,H=Math.round(W*img.height/img.width);mcv.width=W;mcv.height=H;const c=mcv.getContext('2d');c.imageSmoothingEnabled=true;c.drawImage(img,0,0,W,H);
 const e=m.extent_bohr,sx=W/(e[1]-e[0]),sy=H/(e[3]-e[2]);
 (m.annotations_xy||[]).forEach(a=>{const x=(a.xy[0]-e[0])*sx,y=H-(a.xy[1]-e[2])*sy;c.fillStyle=a.kind==='atom'?'#fff':(CPCOL[a.kind]||'#888');c.strokeStyle='#000';c.lineWidth=1;
  c.beginPath();c.arc(x,y,a.kind==='atom'?7:3.5,0,7);c.fill();c.stroke();if(a.kind==='atom'){c.fillStyle='#000';c.font='bold 8px system-ui';c.textAlign='center';c.fillText(a.label,x,y+3);c.textAlign='start'}});
 draw()}
document.getElementById('mapclose').onclick=e=>{e.preventDefault();mb.style.display='none';selMap=-1;listMaps();draw()};
mcv.addEventListener('mousemove',e=>{if(selMap<0)return;const m=LM[selMap],g=m._grid,b=mcv.getBoundingClientRect();const fx=(e.clientX-b.left)/b.width,fy=1-(e.clientY-b.top)/b.height;
 const i=Math.min(g.nx-1,Math.max(0,Math.round(fx*(g.nx-1)))),j=Math.min(g.ny-1,Math.max(0,Math.round(fy*(g.ny-1))));const ex=m.extent_bohr;
 const x=(ex[0]+fx*(ex[1]-ex[0]))*BOHR,y=(ex[2]+fy*(ex[3]-ex[2]))*BOHR,v=g.v[j*g.nx+i];
 mread.textContent=`x = ${x.toFixed(3)} Å  y = ${y.toFixed(3)} Å   ∇²ρ = ${v.toPrecision(4)} e Å⁻⁵ (${v>0?'depletion':'concentration'})`});
LM.forEach(m=>{const a=[];const ann=m.annotations||{};(ann.atoms||[]).filter(t=>t.in_plane).forEach(t=>a.push({kind:'atom',label:t.label,xy:t.xy}));
 (ann.cps||[]).forEach(c=>a.push({kind:c.type,label:c.id,xy:c.xy}));m.annotations_xy=a});
// ---- plane builder -----------------------------------------------------------------
const byLabel={};G.nodes.forEach((n,i)=>{byLabel[n.label.toUpperCase()]=n.position_bohr;byLabel[String(i+1)]=n.position_bohr});
G.critical_points.forEach(c=>{byLabel[c.cp_id.toUpperCase()]=c.position_bohr});
function point(t){t=(t||'').trim();if(!t)return null;if(/[,\s]/.test(t)){const v=t.split(/[,\s]+/).filter(Boolean).map(Number);return v.length===3&&v.every(isFinite)?v.map(x=>x/BOHR):null}
 return byLabel[t.toUpperCase()]||null}
function vec(t){const v=(t||'').split(/[,\s]+/).filter(Boolean).map(Number);return v.length===3&&v.every(isFinite)?v:null}
const sub=(a,b)=>a.map((x,k)=>x-b[k]),dot=(a,b)=>a[0]*b[0]+a[1]*b[1]+a[2]*b[2],cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]],nrm=a=>{const l=Math.hypot(...a);return l>1e-12?a.map(x=>x/l):null};
function newPlane(){const mode=document.getElementById('pMode').value;let o,u,v,pts,spec;
 if(mode==='atoms'){const ids=document.getElementById('p3').value.trim()?['p1','p2','p3']:['p1','p2'];
  pts=ids.map(id=>point(document.getElementById(id).value));if(pts.some(p=>!p))return null;
  u=nrm(sub(pts[1],pts[0]));if(!u)return null;
  if(pts.length===2){// two points: plane containing the line; second direction as in the program
   const mid=[0,1,2].map(k=>(pts[0][k]+pts[1][k])/2);let best=null;
   G.nodes.filter(n=>n.element!=='NNA').forEach(n=>{const d=sub(n.position_bohr,pts[0]);const t=sub(d,u.map(x=>x*dot(d,u)));
    if(Math.hypot(...t)>0.1){const r=Math.hypot(...sub(n.position_bohr,mid));if(!best||r<best[0])best=[r,t]}});
   let t;if(best)t=best[1];else{const a=u.map(Math.abs);const k=a.indexOf(Math.min(...a));const e=[0,0,0];e[k]=1;t=sub(e,u.map(x=>x*u[k]))}
   v=nrm(t);if(!v)return null;o=mid}
  else{const w=nrm(cross(u,sub(pts[2],pts[0])));if(!w)return null;v=cross(w,u);o=[0,1,2].map(k=>(pts[0][k]+pts[1][k]+pts[2][k])/3)}
  spec='atoms:'+ids.map(id=>document.getElementById(id).value.trim()).join(/[,\s]/.test(ids.map(id=>document.getElementById(id).value).join(''))?';':',')}
 else{o=point(document.getElementById('pO').value);u=vec(document.getElementById('pU').value);v=vec(document.getElementById('pV').value);if(!o||!u||!v)return null;
  u=nrm(u);if(!u)return null;v=nrm(sub(v,u.map(x=>x*dot(v,u))));if(!v)return null;pts=[o];
  spec=`vectors:${document.getElementById('pO').value.trim()};${document.getElementById('pU').value.trim()};${document.getElementById('pV').value.trim()}`}
 // window: requested half-width, else the anchors and nuclei within 0.5 Å of the plane + 2 Å (as the program)
 const w=cross(u,v);const ext=document.getElementById('pExt').value.trim();let e;
 if(ext&&ext!=='auto'&&isFinite(+ext)){const h=+ext/BOHR;e=[-h,h,-h,h]}
 else{const P=pts.slice();G.nodes.forEach(n=>{if(Math.abs(dot(sub(n.position_bohr,o),w))<0.5/BOHR)P.push(n.position_bohr)});
  const xs=P.map(p=>dot(sub(p,o),u)),ys=P.map(p=>dot(sub(p,o),v)),mg=2/BOHR;let x0=Math.min(...xs)-mg,x1=Math.max(...xs)+mg,y0=Math.min(...ys)-mg,y1=Math.max(...ys)+mg;
  const h=Math.max(x1-x0,y1-y0)/2,cx=(x0+x1)/2,cy=(y0+y1)/2;e=[cx-h,cx+h,cy-h,cy+h]}
 return {o,u,v,e,pts,spec,kind:mode}}
let SRV=null;
function updateCmd(){const np=newPlane();const msg=document.getElementById('pMsg');const ctxv=G.viewer_context||{};
 if(!np){msg.textContent='Define three non-collinear points (two for a plane containing a bond axis), or an origin and two non-parallel vectors.';document.getElementById('pCmd').value='';draw();return}
 msg.textContent=`plane normal (${cross(np.u,np.v).map(x=>x.toFixed(3)).join(', ')})`;
 const ext=document.getElementById('pExt').value.trim()||'auto',grid=+document.getElementById('pGrid').value||320;
 let cmd=`catrina-engine ${ctxv.input||'molecule.gbw'}${ctxv.dhf_interaction&&ctxv.dhf_interaction!=='breit'?' --dhf-interaction '+ctxv.dhf_interaction:''} --stop-after topology --laplacian-plane "${np.spec}"`;
 if(ext!=='auto')cmd+=` --laplacian-map-extent ${ext}`; if(grid!==320)cmd+=` --laplacian-map-grid ${grid}`;
 document.getElementById('pCmd').value=cmd;draw()}
['p1','p2','p3','pO','pU','pV','pExt','pGrid'].forEach(id=>document.getElementById(id).addEventListener('input',updateCmd));
document.getElementById('pMode').addEventListener('change',e=>{const a=e.target.value==='atoms';document.getElementById('pAtoms').style.display=a?'':'none';document.getElementById('pVec').style.display=a?'none':'';updateCmd()});
document.getElementById('cNewPlane').addEventListener('change',draw);document.getElementById('cMapPlane').addEventListener('change',draw);
document.getElementById('pFace').onclick=()=>{const np=newPlane();if(np){facePlane(np.u,np.v);draw()}};
document.getElementById('pCopy').onclick=()=>{const t=document.getElementById('pCmd');t.select();try{navigator.clipboard.writeText(t.value)}catch(e){document.execCommand('copy')}};
let picking=false,pickIdx=0;const pickBtn=document.getElementById('pPick');
pickBtn.onclick=()=>{picking=!picking;pickIdx=0;pickBtn.classList.toggle('pick',picking);pickBtn.textContent=picking?'Picking… (click 3)':'Pick in 3D'};
let downAt=null;cv.addEventListener('mousedown',e=>{downAt=[e.clientX,e.clientY]});
cv.addEventListener('mouseup',e=>{if(!picking||!downAt||Math.hypot(e.clientX-downAt[0],e.clientY-downAt[1])>4)return;
 const dpr=window.devicePixelRatio||1,b=cv.getBoundingClientRect(),mx=(e.clientX-b.left)*dpr,my=(e.clientY-b.top)*dpr;
 const h=hit.filter(o=>Math.hypot(o.x-mx,o.y-my)<=o.r).pop();if(!h||!h.ref)return;
 const ids=document.getElementById('pMode').value==='atoms'?['p1','p2','p3']:['pO'];document.getElementById(ids[pickIdx%ids.length]).value=h.ref;pickIdx++;
 if(pickIdx>=ids.length){picking=false;pickBtn.classList.remove('pick');pickBtn.textContent='Pick in 3D'}updateCmd()});
// ---- optional local server (catrina-engine <file>.gbw --viewer-server) ----------------
(location.protocol.startsWith('http')?fetch('api/status'):Promise.reject()).then(r=>r.ok?r.json():null).then(j=>{if(!j||!j.ok)return;SRV=j;const b=document.getElementById('pRun');b.style.display='';
 document.getElementById('srvMsg').textContent=`Connected to CATRINA (${j.molecule}): maps are computed from the cached density.`;
 b.onclick=()=>{const np=newPlane();if(!np)return;b.disabled=true;b.textContent='Computing…';
  fetch('api/laplacian_map',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({spec:np.spec,extent:document.getElementById('pExt').value.trim()||'auto',grid:+document.getElementById('pGrid').value||320})})
  .then(r=>r.json()).then(res=>{b.disabled=false;b.textContent='Compute map';if(!res.ok){document.getElementById('pMsg').textContent='server: '+res.error;return}
   res.maps.forEach(m=>{const a=[];(m.annotations.atoms||[]).filter(t=>t.in_plane).forEach(t=>a.push({kind:'atom',label:t.label,xy:t.xy}));(m.annotations.cps||[]).forEach(c=>a.push({kind:c.type,label:c.id,xy:c.xy}));m.annotations_xy=a;LM.push(m)});
   showMap(LM.length-1)}).catch(err=>{b.disabled=false;b.textContent='Compute map';document.getElementById('pMsg').textContent='server error: '+err})}}).catch(()=>{});
listMaps();updateCmd();
draw();
</script></body></html>
"""


def _qtaim_write_molecular_graph_html(path, payload):
    """Self-contained interactive 3D viewer of the molecular graph (no network needed)."""
    data = json.dumps(payload, separators=(",", ":"), default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    data = data.replace("</", "<\\/")  # keep the JSON inert inside the <script> element
    Path(path).write_text(_QTAIM_MOLGRAPH_HTML.replace("__GRAPH_JSON__", data), encoding="utf-8")


def _qtaim_write_molecular_graph_xyz(path, payload):
    """XYZ file (angstrom) with nuclei and CP pseudo-atoms for generic molecular viewers.

    Pseudo-element symbols: Bc = bond CP, Rc = ring CP, Cc = cage CP (most viewers
    render unknown symbols as generic spheres and show the symbol as a label).
    """
    sym = {"BCP": "Bc", "RCP": "Rc", "CCP": "Cc"}
    rows = [("Nn" if n["element"] == "NNA" else n["element"], n["position_angstrom"]) for n in payload["nodes"]]
    rows += [(sym[c["type"]], c["position_angstrom"]) for c in payload["critical_points"] if c["type"] in sym]
    lines = [str(len(rows)), f"{payload.get('title','')} QTAIM molecular graph (nuclei + Bc/Rc/Cc critical points)"]
    lines += [f"{s:<3} {x:16.10f} {y:16.10f} {z:16.10f}" for s, (x, y, z) in rows]
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def _qtaim_write_molecular_graph_png(path, payload):
    """Static PNG of the molecular graph (requires matplotlib; skipped otherwise)."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return False
    fig = plt.figure(figsize=(7.5, 7.0), dpi=150)
    ax = fig.add_subplot(111, projection="3d")
    for bp in payload["bond_paths"]:
        P = np.asarray(bp["points_bohr"], float) * _QTAIM_BOHR_TO_ANGSTROM
        dashed = bp.get("style") == "dashed"
        ax.plot(P[:, 0], P[:, 1], P[:, 2], color="#7a5c3e", lw=1.3 if dashed else 1.8, ls="--" if dashed else "-")
    for n in payload["nodes"]:
        x, y, z = n["position_angstrom"]
        ax.scatter([x], [y], [z], s=260 if n["element"] != "H" else 120, color=n["color"], edgecolors="k", depthshade=True)
        ax.text(x, y, z, "  " + n["label"], fontsize=8)
    col = {"BCP": "#2fb344", "RCP": "#e03131", "CCP": "#1c7ed6"}
    for c in payload["critical_points"]:
        if c["type"] in col:
            x, y, z = c["position_angstrom"]
            ax.scatter([x], [y], [z], s=28, color=col[c["type"]], edgecolors="k", linewidths=0.4)
    ax.set_xlabel("x / Å"); ax.set_ylabel("y / Å"); ax.set_zlabel("z / Å")
    ax.set_title(payload.get("title") or "QTAIM molecular graph", fontsize=10)
    try:
        ax.set_box_aspect((1, 1, 1))
    except Exception:
        pass
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return True
