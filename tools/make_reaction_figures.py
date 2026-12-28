"""Figures and data of the manual chapters on transition states, genetic algorithms and docking.

    python tools/make_reaction_figures.py

Writes docs/figures/ts_mueller_brown.pdf (the Muller-Brown surface with the NEB band, the climbing image, the
P-RFO steps and the two IRC branches, all computed by catrina.ts) and pgfplots tables in docs/data/:
ts_hcn_irc.dat (IRC of HCN <-> HNC from the recorded example), ga_lj13_history.dat (best/worst energy per
generation of the LJ13 genetic algorithm) and ga_lj13_xy.dat (the icosahedron projected for a TikZ drawing).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests" / "unit"))
from catrina import ga, ts  # noqa: E402
from test_ts import MullerBrown  # noqa: E402

FIG = ROOT / "docs" / "figures"
DATA = ROOT / "docs" / "data"


def mueller_brown():
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.figure import Figure
    s = MullerBrown()
    xa, xb = np.array([-0.558, 1.442, 0, 0, 0, 0.]), np.array([0.623, 0.028, 0, 0, 0, 0.])
    band = ts.neb(s, xa, xb, images=12, k=0.5, ftol=1e-4, max_iter=3000)
    path = []
    opt = ts.prfo(s, np.array([-0.62, 0.42, 0, 0, 0, 0.]), on_step=lambda X, e, it: path.append(X.reshape(-1)[:2]))
    xt = opt["coords_bohr"].reshape(-1)
    H = ts.hessian(s, xt)
    w, V = np.linalg.eigh(H)
    mode = np.zeros(6)
    mode[:2] = V[:, 0]
    irc = ts.irc(s, xt, mode, np.ones(2), step=0.02, max_steps=400, gtol=1e-3)
    gx, gy = np.meshgrid(np.linspace(-1.6, 1.15, 320), np.linspace(-0.45, 2.05, 300))
    E = np.vectorize(lambda a, b: s.energy(np.array([a, b, 0, 0, 0, 0.])))(gx, gy) * 100
    fig = Figure(figsize=(7.4, 5.6))
    ax = fig.add_subplot(111)
    lv = np.linspace(-150, 80, 24)
    cs = ax.contourf(gx, gy, np.clip(E, -150, 80), levels=lv, cmap="magma")
    ax.contour(gx, gy, np.clip(E, -150, 80), levels=lv, colors="white", linewidths=0.3, alpha=0.5)
    fig.colorbar(cs, ax=ax, label="E (arbitrary units)", shrink=0.85)
    B = np.array([b.reshape(-1)[:2] for b in band["images_bohr"]])
    ax.plot(B[:, 0], B[:, 1], "o-", color="#00E0C7", ms=5, lw=1.4, label="NEB images (climbing image ringed)")
    ci = band["climbing_image"]
    ax.plot(B[ci, 0], B[ci, 1], "o", ms=13, mfc="none", mec="#00E0C7", mew=2)
    for name, col in (("forward", "#FFD23F"), ("backward", "#FF4FA8")):
        P = np.array([np.array(p["coords_bohr"]).reshape(-1)[:2] for p in irc[name]])
        ax.plot(P[:, 0], P[:, 1], "-", color=col, lw=2.6, label=f"IRC, {name} branch")
    P = np.array([[-0.62, 0.42]] + path)
    ax.plot(P[:, 0], P[:, 1], "s--", color="white", ms=4, lw=1.0, label="P-RFO steps from a guess")
    ax.plot(xt[0], xt[1], "*", color="white", ms=17, mec="black", label="saddle point (one negative eigenvalue)")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.legend(loc="upper right", fontsize=7.5, framealpha=0.85)
    ax.set_title("Muller-Brown surface: NEB-CI, P-RFO and IRC computed by catrina.ts", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "ts_mueller_brown.pdf")
    return {"saddle": xt[:2].tolist(), "prfo_steps": len(path), "neb_iterations": band["iterations"]}


def hcn_irc():
    src = ROOT / "docs" / "generated" / "examples" / "ts-hcn.json"
    rec = json.loads(src.read_text()) if src.exists() else {}
    work = Path(rec.get("folder", "/tmp/exrun/ts-hcn"))
    j = work / "hcn_ts_guess_ts.json"
    if not j.exists():
        j = Path("/tmp/exrun/ts-hcn/hcn_ts_guess_ts.json")
    r = json.loads(j.read_text())
    pts = list(reversed(r["irc"]["backward"][1:])) + r["irc"]["forward"]
    e = np.array([p["energy"] for p in pts])
    e0 = e.min()
    lines = ["s E_kcal rHC rHN"]
    for p, ee in zip(pts, e):
        X = np.array(p["coords_bohr"]) * ts.BOHR_A
        lines.append(f"{p['s']:.4f} {(ee - e0) * 627.509474:.4f} {np.linalg.norm(X[0] - X[1]):.4f} "
                     f"{np.linalg.norm(X[0] - X[2]):.4f}")
    (DATA / "ts_hcn_irc.dat").write_text("\n".join(lines) + "\n")
    return {"imag": r["imaginary_frequency_cm1"], "energy": r["energy"]}


def lj13():
    sym = ga.parse_composition("LJ13")
    g = ga.GeneticAlgorithm(ga.LennardJones(sym), sym, seed=1, generations=60)
    pop = g.run()
    L = ["gen best worst"] + [f"{h['generation']} {h['best']:.6f} {h['worst']:.6f}" for h in g.history]
    (DATA / "ga_lj13_history.dat").write_text("\n".join(L) + "\n")
    X = pop[0][1]
    X = X - X.mean(0)
    # orient: a five-fold axis along z (the atom farthest from... any vertex through the centre)
    c = np.argmin(np.linalg.norm(X, axis=1))
    v = X[(c + 1) % len(X)] - X[c]
    z = v / np.linalg.norm(v)
    xax = np.cross(z, [0.31, 0.77, 0.55]); xax /= np.linalg.norm(xax)
    yax = np.cross(z, xax)
    R = np.array([xax, yax, z])
    Y = (X - X[c]) @ R.T
    th = 0.45
    Ry = np.array([[1, 0, 0], [0, np.cos(th), -np.sin(th)], [0, np.sin(th), np.cos(th)]])
    Y = Y @ Ry.T
    (DATA / "ga_lj13_xy.dat").write_text("x y z\n" + "\n".join(f"{a:.4f} {b:.4f} {c_:.4f}" for a, b, c_ in Y) + "\n")
    bonds = [(i, j) for i in range(13) for j in range(i + 1, 13) if np.linalg.norm(X[i] - X[j]) < 1.25]
    (DATA / "ga_lj13_bonds.dat").write_text("\n".join(f"{i} {j}" for i, j in bonds) + "\n")
    # TikZ drawing: bonds and shaded balls, back to front (depth cue by size and colour)
    T = ["% generated by tools/make_reaction_figures.py: the LJ13 global minimum found by catrina-ga"]
    order = np.argsort(Y[:, 2])
    zmin, zmax = Y[:, 2].min(), Y[:, 2].max()
    for i, j in sorted(bonds, key=lambda b: Y[b[0], 2] + Y[b[1], 2]):
        d = (Y[i, 2] + Y[j, 2]) / 2
        op = 0.35 + 0.6 * (d - zmin) / (zmax - zmin + 1e-9)
        T.append(f"\\draw[ink,line width=1.1pt,opacity={op:.2f}] ({Y[i,0]:.3f},{Y[i,1]:.3f}) -- ({Y[j,0]:.3f},{Y[j,1]:.3f});")
    for k in order:
        f = (Y[k, 2] - zmin) / (zmax - zmin + 1e-9)
        T.append(f"\\shade[ball color=papel3!{int(40 + 60 * f)}!ink] ({Y[k,0]:.3f},{Y[k,1]:.3f}) circle ({0.16 + 0.08 * f:.3f});")
    (DATA / "ga_lj13_tikz.tex").write_text("\n".join(T) + "\n")
    return {"best": pop[0][0], "generations": len(g.history), "relaxations": g.relaxations, "bonds": len(bonds)}


if __name__ == "__main__":
    FIG.mkdir(exist_ok=True)
    DATA.mkdir(exist_ok=True)
    print(mueller_brown())
    print(lj13())
    print(hcn_irc())
