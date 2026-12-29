"""catrina-reactivity: chemical reactivity along a reaction path (the IRC of catrina-ts) - how energy, chemical
potential, hardness, electrophilicity, charges and Fukui functions evolve as the reaction proceeds.

Along the reaction coordinate xi (mass-weighted arc length of the IRC, amu^1/2 bohr; reactant side negative):
    reaction force         F(xi) = -dE/dxi                Toro-Labbe, J. Phys. Chem. A 103, 4398 (1999);
                                                         Toro-Labbe, Gutierrez-Oliva, Murray & Politzer,
                                                         Mol. Phys. 105, 2619 (2007)
    reaction electronic flux J(xi) = -dmu/dxi             Echegaray & Toro-Labbe, J. Phys. Chem. A 112, 11801 (2008)
    regions: reactant [xi_R, xi_1], transition [xi_1, xi_2], product [xi_2, xi_P], with xi_1 = argmin F and
    xi_2 = argmax F; reaction works W_k = -integral of F over each region, so that
        W1 + W2 = E(TS) - E(R) (the barrier)  and  W1 + W2 + W3 + W4 = E(P) - E(R)
    W1 and W4 are mostly structural (geometry) work, W2 and W3 mostly electronic (bond breaking/forming).

At every point mu, eta, omega, the condensed Fukui functions and the Hirshfeld charges come from the N-1, N, N+1
states with the same method and Hamiltonian (--descriptors delta-scf, the default) or from the frontier orbitals
of the N state (--descriptors koopmans: mu ~ (e_H + e_L)/2, eta ~ e_L - e_H; one SCF per point).

    catrina-reactivity hcn_ts_guess_ts.json -- --method rhf --basis sto-3g
    catrina-reactivity path_irc.xyz --every 2 --descriptors koopmans -- --method rks --xc pbe0 --basis def2-svp
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

EH_KCAL = 627.509474
EV = 27.211386245988


# ------------------------------------------------------------------------------------------------ the path
def read_path(path, masses=None):
    """Points (symbols, coords in bohr, energy, xi) of an IRC: a catrina-ts JSON (with 'irc') or a multi-frame
    .xyz (xi computed as the mass-weighted arc length)."""
    p = Path(path)
    if p.suffix.lower() == ".json":
        r = json.loads(p.read_text())
        if "irc" not in r:
            raise SystemExit(f"{p}: no IRC (run catrina-ts with --irc N)")
        pts = list(reversed(r["irc"]["backward"][1:])) + r["irc"]["forward"]
        syms = r["symbols"]
        X = [np.array(q["coords_bohr"], float) for q in pts]
        E = [float(q["energy"]) for q in pts]
        s = [float(q["s"]) for q in pts]
        return syms, X, np.array(E), np.array(s), r.get("masses_u")
    from catrina.molecule import read_xyz
    text = p.read_text().splitlines()
    frames, i = [], 0
    while i < len(text):
        if not text[i].strip():
            i += 1
            continue
        n = int(text[i].split()[0])
        block = "\n".join(text[i:i + n + 2])
        syms, xyz, title, _meta = read_xyz(block)
        try:
            e = float(title.replace("=", " ").split()[[k for k, t in enumerate(title.replace("=", " ").split())
                                                       if t.lower() in ("e", "energy")][0] + 1])
        except Exception:
            e = float("nan")
        frames.append((syms, np.asarray(xyz, float) / 0.529177210903, e))
        i += n + 2
    syms = frames[0][0]
    from pyscf.data import elements
    m = np.repeat(np.array(masses or [elements.COMMON_ISOTOPE_MASSES[elements.charge(x)] for x in syms]), 3)
    X = [f[1] for f in frames]
    s = [0.0]
    for a, b in zip(X[:-1], X[1:]):
        s.append(s[-1] + float(np.sqrt(np.sum(m * (b - a).reshape(-1) ** 2))))
    E = np.array([f[2] for f in frames])
    s = np.array(s)
    k = int(np.nanargmax(E)) if np.isfinite(E).any() else len(s) // 2
    return syms, X, E, s - s[k], list(m[::3])


def orient(E, s, reactant="lower"):
    """Order the points from the reactant (xi < 0) to the product: 'lower' takes the lower-energy end as the
    reactant, 'backward'/'forward' take that IRC branch."""
    order = np.argsort(s)
    E, s = E[order], s[order]
    flip = {"lower": E[-1] < E[0], "forward": True, "backward": False}[reactant]
    if flip:
        E, s = E[::-1], -s[::-1]
    return order[::-1] if flip else order, E, s


# ------------------------------------------------------------------------------------------------ analysis
def derivative(y, x):
    """dy/dx on a non-uniform grid (second-order central differences, one-sided at the ends)."""
    return np.gradient(np.asarray(y, float), np.asarray(x, float), edge_order=2)


def reaction_force_analysis(xi, E):
    """F, the regions and the works. The works are energy differences between the region boundaries (exact
    for the points given); 'works_integrated' integrates -F numerically, as a check of the derivative."""
    xi, E = np.asarray(xi, float), np.asarray(E, float)
    F = -derivative(E, xi)
    its = int(np.argmax(E))
    i1 = int(np.argmin(F[:its + 1])) if its > 0 else 0
    i2 = its + int(np.argmax(F[its:])) if its < len(E) - 1 else its
    bounds = [0, i1, its, i2, len(E) - 1]
    W = [float(E[b] - E[a]) for a, b in zip(bounds[:-1], bounds[1:])]
    trap = getattr(np, "trapezoid", None) or np.trapz
    Wi = [float(-trap(F[a:b + 1], xi[a:b + 1])) if b > a else 0.0 for a, b in zip(bounds[:-1], bounds[1:])]
    return {"F": F.tolist(), "i_TS": its, "i_min_F": i1, "i_max_F": i2,
            "xi_1": float(xi[i1]), "xi_TS": float(xi[its]), "xi_2": float(xi[i2]),
            "works": dict(zip(("W1", "W2", "W3", "W4"), W)), "works_integrated": dict(zip(("W1", "W2", "W3", "W4"), Wi)),
            "barrier": float(E[its] - E[0]), "reaction_energy": float(E[-1] - E[0])}


def point_descriptors(syms, X, charge, mult, basis, spec, mode, conv, grid_level, dm0=None):
    """mu, eta, omega, Hirshfeld charges and condensed Fukui functions at one geometry."""
    import tempfile
    from catrina import electronic_state as es
    from catrina import molecule as MOL
    from catrina import native, reactivity as RX
    from pyscf.dft import gen_grid
    with tempfile.NamedTemporaryFile("w", suffix=".xyz", delete=False) as f:
        f.write(f"{len(syms)}\n\n" + "".join(f"{a} {x * 0.529177210903:.10f} {y * 0.529177210903:.10f} "
                                             f"{z * 0.529177210903:.10f}\n" for a, (x, y, z) in zip(syms, X)))
    mol = native.build_pyscf_molecule(MOL.load(f.name, charge, mult), basis)[0]
    Path(f.name).unlink()

    def run(m):
        sp = dict(spec)
        if m.spin and sp["method"] in ("rhf", "rks"):
            sp["method"] = "u" + sp["method"][1:]
        return es.run_state(m, sp, conv=conv, grid_level=grid_level, dm0=dm0 if m.charge == mol.charge else None)
    out = {}
    if mode == "koopmans":
        st = run(mol)
        e = np.asarray(st.mo_energy).reshape(-1)
        if st.method not in ("rhf", "rks"):
            raise SystemExit("--descriptors koopmans needs a closed-shell rhf/rks state")
        nocc = mol.nelectron // 2
        eh, el = float(st.mo_energy[nocc - 1]), float(st.mo_energy[nocc])
        g = RX.global_descriptors(st.e_tot, st.e_tot - eh, st.e_tot + el)      # I = -e_H, A = -e_L
        g["source"] = "koopmans"
        grids = gen_grid.Grids(mol); grids.level = grid_level; grids.build()
        fr = RX.frontier_fukui(mol, st, grids.coords, grids.weights)
        out["condensed"] = {"f_plus": fr["f_plus"], "f_minus": fr["f_minus"]}
        rho = es.density_on_points(mol, st.dm4, grids.coords)
        E0 = st.e_tot
    else:
        r = RX.analyse(mol, run, grid_level=grid_level)
        g = r["global"]
        g["source"] = "delta-scf"
        out["condensed"] = {k: r["condensed"][k] for k in ("f_plus", "f_minus", "dual")}
        st = r["_states"][0]
        grids = gen_grid.Grids(mol); grids.level = grid_level; grids.build()
        rho = es.density_on_points(mol, st.dm4, grids.coords)
        E0 = st.e_tot
    pop = RX.condensed_hirshfeld(mol, grids.coords, grids.weights, rho)
    out["hirshfeld_charges"] = {a: float(mol.atom_charge(i) - pop[a]) for i, a in enumerate(pop)}
    out["global"] = g
    out["energy"] = float(E0)
    out["_dm"] = getattr(st, "scf_dm", None)
    return out


def analyse_path(syms, X, E, xi, charge, mult, basis, spec, mode="delta-scf", conv=1e-9, grid_level=3, every=1,
                 log=print):
    idx = list(range(0, len(xi), every))
    if idx[-1] != len(xi) - 1:
        idx.append(len(xi) - 1)
    its = int(np.argmax(E))
    if its not in idx:
        idx = sorted(set(idx) | {its})
    rows, dm0 = [], None
    for k, i in enumerate(idx):
        d = point_descriptors(syms, X[i], charge, mult, basis, spec, mode, conv, grid_level, dm0)
        dm0 = d.pop("_dm")
        d["xi"] = float(xi[i])
        rows.append(d)
        g = d["global"]
        log(f"  point {k + 1:3d}/{len(idx)}  xi = {xi[i]:8.3f}  E = {d['energy']:.8f}  mu = {g['mu'] * EV:8.4f} eV"
            f"  eta = {g['eta'] * EV:8.4f} eV")
    x = np.array([r["xi"] for r in rows])
    En = np.array([r["energy"] for r in rows])
    mu = np.array([r["global"]["mu"] for r in rows])
    rf = reaction_force_analysis(x, En)
    J = -derivative(mu, x)
    return {"xi": x.tolist(), "energy": En.tolist(), "mu": mu.tolist(),
            "eta": [r["global"]["eta"] for r in rows], "omega": [r["global"].get("omega") for r in rows],
            "J": J.tolist(), "reaction_force": rf, "points": rows, "descriptors": mode,
            "units": {"xi": "amu^1/2 bohr", "energy": "Eh", "F": "Eh/(amu^1/2 bohr)", "J": "Eh/(amu^1/2 bohr)"}}


def report(res):
    from catrina import log_beauty as LB
    rf = res["reaction_force"]
    L = LB.section("Reactivity along the reaction path")
    rows = []
    for i, x in enumerate(res["xi"]):
        mark = " TS" if i == rf["i_TS"] else " F min" if i == rf["i_min_F"] else " F max" if i == rf["i_max_F"] else ""
        om = res["omega"][i]
        rows.append([f"{x + 0.0:8.3f}", f"{(res['energy'][i] - res['energy'][0]) * EH_KCAL:9.3f}",
                     f"{rf['F'][i] * EH_KCAL:9.3f}", f"{res['mu'][i] * EV:8.4f}", f"{res['eta'][i] * EV:8.4f}",
                     f"{om * EV:8.4f}" if om is not None else "-", f"{res['J'][i] * EV:9.4f}", mark.strip()])
    L += LB.table(["xi", "E-E(R) kcal", "F kcal/xi", "mu eV", "eta eV", "omega eV", "J eV/xi", ""], rows)
    w, wi = rf["works"], rf["works_integrated"]
    L.append(f"  regions: reactant xi <= {rf['xi_1']:.3f} < transition <= {rf['xi_2']:.3f} < product")
    L.append("  works (kcal/mol): " + "  ".join(f"{k} = {v * EH_KCAL:8.3f}" for k, v in w.items()))
    L.append("  -integral of F  : " + "  ".join(f"{k} = {v * EH_KCAL:8.3f}" for k, v in wi.items()))
    L.append(f"  barrier W1 + W2 = {(w['W1'] + w['W2']) * EH_KCAL:.3f} kcal/mol   reaction energy "
             f"W1+W2+W3+W4 = {sum(w.values()) * EH_KCAL:.3f} kcal/mol")
    L.append(f"  descriptors from {res['descriptors']}")
    return "\n".join(L)


def plot(res, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    x = np.array(res["xi"])
    rf = res["reaction_force"]
    fig, ax = plt.subplots(2, 2, figsize=(9, 6.2), sharex=True)
    for a, y, lab, c in ((ax[0, 0], (np.array(res["energy"]) - res["energy"][0]) * EH_KCAL, "E - E(R) / kcal mol$^{-1}$", "#9B1B30"),
                         (ax[0, 1], np.array(rf["F"]) * EH_KCAL, "F = -dE/d$\\xi$", "#B8860B"),
                         (ax[1, 0], np.array(res["mu"]) * EV, "$\\mu$ / eV", "#1F7A9C"),
                         (ax[1, 1], np.array(res["J"]) * EV, "J = -d$\\mu$/d$\\xi$", "#2E7D57")):
        a.plot(x, y, "-o", color=c, ms=3, lw=1.8)
        a.set_ylabel(lab)
        for xv in (rf["xi_1"], rf["xi_TS"], rf["xi_2"]):
            a.axvline(xv, color="#6E5D4C", lw=0.6, ls="--")
        a.grid(alpha=0.25)
    for a in ax[1]:
        a.set_xlabel("$\\xi$ / amu$^{1/2}$ bohr")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    scf = []
    if "--" in argv:
        i = argv.index("--")
        argv, scf = argv[:i], argv[i + 1:]
    ap = argparse.ArgumentParser(prog="catrina-reactivity", description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("path", help="catrina-ts JSON with an IRC, or a multi-frame .xyz of the path")
    ap.add_argument("--every", type=int, default=1, help="analyse every k-th point (the TS and the ends always)")
    ap.add_argument("--descriptors", choices=("delta-scf", "koopmans"), default="delta-scf")
    ap.add_argument("--reactant", choices=("lower", "backward", "forward"), default="lower",
                    help="which end is the reactant (default: the lower-energy end)")
    ap.add_argument("--json", default="")
    ap.add_argument("--plot", default="", help="PNG of E, F, mu and J along xi")
    a = ap.parse_args(argv)
    sp = argparse.ArgumentParser(add_help=False)
    sp.add_argument("--method", default="rhf")
    sp.add_argument("--xc", default=None)
    sp.add_argument("--basis", required=True)
    sp.add_argument("--hamiltonian", default="nr")
    sp.add_argument("--charge", type=int, default=0)
    sp.add_argument("--multiplicity", type=int, default=1)
    sp.add_argument("--conv", type=float, default=1e-9)
    sp.add_argument("--grid-level", type=int, default=3)
    s, _rest = sp.parse_known_args(scf)
    syms, X, E, xi, masses = read_path(a.path)
    order, E, xi = orient(E, xi, a.reactant)
    X = [X[i] for i in order]
    spec = {"method": s.method, "xc": s.xc, "hamiltonian": "dc" if s.method in ("dhf", "dks") else s.hamiltonian,
            "eri": "exact"}
    print(f"catrina-reactivity: {len(xi)} points on the path; analysing every {a.every} "
          f"({a.descriptors}, {s.method}/{s.basis})")
    res = analyse_path(syms, X, E, xi, s.charge, s.multiplicity, s.basis, spec, a.descriptors, s.conv,
                       s.grid_level, a.every)
    print(report(res))
    stem = Path(a.path).with_suffix("")
    jpath = Path(a.json) if a.json else Path(f"{stem}_reactivity.json")
    jpath.write_text(json.dumps(res, indent=1, default=float))
    ppath = plot(res, Path(a.plot) if a.plot else Path(f"{stem}_reactivity.png"))
    print(f"written: {jpath}, {ppath}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
