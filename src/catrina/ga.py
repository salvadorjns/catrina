"""Global minima of clusters and molecules by a genetic algorithm with local relaxation (Deaven & Ho).

The method (D. M. Deaven and K. M. Ho, Phys. Rev. Lett. 75, 288 (1995); R. L. Johnston, Dalton Trans. 2003,
4193 for the Birmingham cluster GA conventions used here):

* every structure is relaxed to its nearest local minimum before it enters the population (Lamarckian GA:
  the search runs on the "basin-hopping" landscape of local minima);
* mating is the cut-and-splice crossover: both parents are rotated at random about their centre, cut by a
  horizontal plane, and the upper part of one is joined to the lower part of the other with the composition of
  the cluster kept (bimetallic clusters too);
* mutations: rattle (all atoms displaced), twist (the upper half rotated about z), exchange (two atoms of
  different elements swapped), move (an atom put at a random place on the surface);
* selection by roulette over the tanh fitness of the normalized energies; a child enters when it is unique
  (energy and sorted-distance fingerprint) and better than the worst member;
* the run stops after ``generations`` or when the best energy has not changed for ``stall`` generations.

Energies come from a potential: Lennard-Jones and Morse (reduced units, for tests and fast pre-screening, with
the reference global minima of the Cambridge Cluster Database reproduced), or any CATRINA level — analytic SCF
gradients (rhf/uhf/rks/uks, nr or sfx2c1e) or finite differences of the complete catrina-scf energy (dhf, dks,
2c, correlation, QED). ``prescreen`` runs the GA on a model potential scaled to covalent radii and relaxes only
the best distinct minima at the quantum level, which is how relativistic cluster searches are affordable.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np

BOHR_A = 0.529177210903
# covalent radii (Angstrom), Cordero et al., Dalton Trans. 2008, 2832 (enough for the prescreen scaling)
COV = {"H": 0.31, "He": 0.28, "Li": 1.28, "Be": 0.96, "B": 0.84, "C": 0.76, "N": 0.71, "O": 0.66, "F": 0.57,
       "Na": 1.66, "Mg": 1.41, "Al": 1.21, "Si": 1.11, "P": 1.07, "S": 1.05, "Cl": 1.02, "K": 2.03, "Ca": 1.76,
       "Sc": 1.70, "Ti": 1.60, "V": 1.53, "Cr": 1.39, "Mn": 1.39, "Fe": 1.32, "Co": 1.26, "Ni": 1.24, "Cu": 1.32,
       "Zn": 1.22, "Ga": 1.22, "Ge": 1.20, "As": 1.19, "Se": 1.20, "Br": 1.20, "Rb": 2.20, "Sr": 1.95, "Y": 1.90,
       "Zr": 1.75, "Nb": 1.64, "Mo": 1.54, "Tc": 1.47, "Ru": 1.46, "Rh": 1.42, "Pd": 1.39, "Ag": 1.45, "Cd": 1.44,
       "In": 1.42, "Sn": 1.39, "Sb": 1.39, "Te": 1.38, "I": 1.39, "Cs": 2.44, "Ba": 2.15, "La": 2.07, "Hf": 1.75,
       "Ta": 1.70, "W": 1.62, "Re": 1.51, "Os": 1.44, "Ir": 1.41, "Pt": 1.36, "Au": 1.36, "Hg": 1.32, "Tl": 1.45,
       "Pb": 1.46, "Bi": 1.48, "Po": 1.40, "At": 1.50, "Rn": 1.50, "Ar": 1.06, "Kr": 1.16, "Xe": 1.40, "Ne": 0.58}


def parse_composition(text):
    """'Au4Ag4' -> ['Au']*4 + ['Ag']*4; 'LJ13' -> ['X']*13 (a model atom)."""
    t = text.strip()
    m = re.fullmatch(r"(?:LJ|M|X)(\d+)", t, re.I)
    if m:
        return ["X"] * int(m.group(1))
    out = []
    for el, n in re.findall(r"([A-Z][a-z]?)(\d*)", t):
        out += [el] * (int(n) if n else 1)
    if not out or "".join(f"{e}" for e in out) == "":
        raise ValueError(f"cannot read the composition {text!r} (e.g. Au8, Au4Ag4, LJ13)")
    return out


# ------------------------------------------------------------------------------------------------ potentials
class LennardJones:
    """E = 4 eps sum [(s/r)^12 - (s/r)^6]; reduced units (eps = s = 1) unless given. r_min = 2^(1/6) s."""
    units = "eps"

    def __init__(self, symbols, eps=1.0, sigma=1.0):
        self.symbols = list(symbols)
        n = len(self.symbols)
        self.sigma = np.full((n, n), float(sigma)) if np.isscalar(sigma) else np.asarray(sigma, float)
        self.eps = np.full((n, n), float(eps)) if np.isscalar(eps) else np.asarray(eps, float)
        self.calls = 0

    def rmin(self):
        return 2 ** (1 / 6) * float(np.mean(self.sigma))

    def energy_grad(self, x):
        self.calls += 1
        X = x.reshape(-1, 3)
        d = X[:, None, :] - X[None, :, :]
        r2 = (d ** 2).sum(-1)
        np.fill_diagonal(r2, np.inf)
        s6 = (self.sigma ** 2 / r2) ** 3
        e = 2.0 * float((self.eps * (s6 * s6 - s6)).sum())          # 4 eps / 2 (pairs counted twice)
        f = (24 * self.eps * (2 * s6 * s6 - s6) / r2)[:, :, None] * d
        return e, -f.sum(1).reshape(-1)


class Morse:
    """E = eps sum exp(rho(1 - r/r0)) (exp(rho(1 - r/r0)) - 2); reduced units, rho = 6 by default."""
    units = "eps"

    def __init__(self, symbols, rho=6.0, r0=1.0, eps=1.0):
        self.symbols, self.rho, self.r0, self.eps = list(symbols), rho, r0, eps
        self.calls = 0

    def rmin(self):
        return self.r0

    def energy_grad(self, x):
        self.calls += 1
        X = x.reshape(-1, 3)
        d = X[:, None, :] - X[None, :, :]
        r = np.sqrt((d ** 2).sum(-1))
        np.fill_diagonal(r, np.inf)
        ex = np.exp(self.rho * (1 - r / self.r0))
        e = 0.5 * float((self.eps * ex * (ex - 2)).sum())
        dEdr = self.eps * (-2 * self.rho / self.r0) * ex * (ex - 1)
        with np.errstate(invalid="ignore", divide="ignore"):
            f = np.nan_to_num(dEdr / r)[:, :, None] * d
        return e, f.sum(1).reshape(-1)


class CovalentLJ(LennardJones):
    """Lennard-Jones with r_min = sum of covalent radii of each pair (bohr), eps = 1 mEh: the prescreen
    landscape of a cluster of real elements."""
    units = "Eh (model)"

    def __init__(self, symbols, eps=1e-3):
        rc = np.array([COV.get(s, 1.4) for s in symbols]) / BOHR_A
        sig = (rc[:, None] + rc[None, :]) / 2 ** (1 / 6)
        super().__init__(symbols, eps, sig)


class QMPotential:
    """A CATRINA surface (catrina.ts.AnalyticSurface or catrina.geomdriver.FullSurface); coordinates in bohr."""
    units = "Eh"

    def __init__(self, surface, symbols):
        self.surface, self.symbols = surface, list(symbols)
        self.calls = 0

    def rmin(self):
        rc = [COV.get(s, 1.4) for s in self.symbols]
        return 2 * float(np.mean(rc)) / BOHR_A

    def energy_grad(self, x):
        self.calls += 1
        try:
            return float(self.surface.energy(x)), np.asarray(self.surface.gradient(x), float)
        except Exception:                                  # SCF failure at an absurd geometry: a high wall
            return 1e3, np.zeros_like(x)


# ------------------------------------------------------------------------------------------------ the GA
def relax(pot, x0, gtol=1e-5, max_iter=500):
    from scipy.optimize import minimize
    r = minimize(pot.energy_grad, np.asarray(x0, float).reshape(-1), jac=True, method="L-BFGS-B",
                 options={"gtol": gtol, "maxiter": max_iter})
    X = r.x.reshape(-1, 3)
    return X - X.mean(0), float(r.fun)


def fingerprint(X):
    d = np.sqrt(((X[:, None] - X[None]) ** 2).sum(-1))
    return np.sort(d[np.triu_indices(len(X), 1)])


def _rot(rng):
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    a, b, c, d = q
    return np.array([[a * a + b * b - c * c - d * d, 2 * (b * c - a * d), 2 * (b * d + a * c)],
                     [2 * (b * c + a * d), a * a - b * b + c * c - d * d, 2 * (c * d - a * b)],
                     [2 * (b * d - a * c), 2 * (c * d + a * b), a * a - b * b - c * c + d * d]])


class GeneticAlgorithm:
    def __init__(self, pot, symbols, pop_size=20, offspring=10, mutation_rate=0.1, generations=200, stall=30,
                 seed=None, etol=None, dtol=None, log=None, relax_gtol=1e-5, relax_iter=500):
        self.pot, self.sym = pot, list(symbols)
        self.n = len(self.sym)
        self.pop_size, self.noff, self.pm = pop_size, offspring, mutation_rate
        self.generations, self.stall = generations, stall
        self.rng = np.random.default_rng(seed)
        self.r0 = pot.rmin()
        self.etol = etol if etol is not None else (1e-6 if pot.units.startswith("Eh") else 1e-4)
        self.dtol = dtol if dtol is not None else 0.02 * self.r0
        self.log = log or (lambda s: None)
        self.gtol, self.maxit = relax_gtol, relax_iter
        self.pop = []                                       # [(E, X)]
        self.history = []
        self.relaxations = 0

    # ---------------------------------------------------------------- structures
    def random_cluster(self):
        R = 0.5 * self.r0 * (3 * self.n / (4 * math.pi * 0.74)) ** (1 / 3) * 2.0
        X = []
        while len(X) < self.n:
            p = self.rng.uniform(-R, R, 3)
            if np.linalg.norm(p) <= R and all(np.linalg.norm(p - q) > 0.7 * self.r0 for q in X):
                X.append(p)
        return np.array(X)

    def _fix(self, X):
        """Push apart atoms closer than 0.6 r0 (a child of cut-and-splice can have them)."""
        for _ in range(50):
            d = np.sqrt(((X[:, None] - X[None]) ** 2).sum(-1)) + np.eye(self.n) * 1e9
            i, j = np.unravel_index(np.argmin(d), d.shape)
            if d[i, j] > 0.6 * self.r0:
                break
            v = X[i] - X[j]
            v = v / (np.linalg.norm(v) or 1.0) if np.linalg.norm(v) > 1e-8 else self.rng.normal(size=3)
            X[i] += 0.35 * self.r0 * v
            X[j] -= 0.35 * self.r0 * v
        return X

    def cut_and_splice(self, A, B):
        A = (A - A.mean(0)) @ _rot(self.rng).T
        B = (B - B.mean(0)) @ _rot(self.rng).T
        k = int(self.rng.integers(1, self.n))
        ia = np.argsort(-A[:, 2])[:k]
        need = {}
        for s in self.sym:
            need[s] = need.get(s, 0) + 1
        for i in ia:
            need[self.sym[i]] -= 1
        child_X, child_s = [A[i] for i in ia], [self.sym[i] for i in ia]
        for j in np.argsort(B[:, 2]):
            s = self.sym[j]
            if need.get(s, 0) > 0:
                child_X.append(B[j]); child_s.append(s); need[s] -= 1
        # back to the reference element order (the potential's symbols)
        order, used = [], [False] * self.n
        for s in self.sym:
            for m in range(self.n):
                if not used[m] and child_s[m] == s:
                    used[m] = True; order.append(m); break
        return self._fix(np.array(child_X)[order])

    def mutate(self, X):
        X = X.copy()
        kinds = ["rattle", "twist", "move"] + (["exchange"] if len(set(self.sym)) > 1 else [])
        k = kinds[int(self.rng.integers(len(kinds)))]
        if k == "rattle":
            X += self.rng.uniform(-0.4, 0.4, X.shape) * self.r0
        elif k == "twist":
            X = (X - X.mean(0)) @ _rot(self.rng).T
            th = self.rng.uniform(0.5, 2 * math.pi - 0.5)
            c, s = math.cos(th), math.sin(th)
            up = X[:, 2] > 0
            X[up, :2] = X[up, :2] @ np.array([[c, -s], [s, c]]).T
        elif k == "exchange":
            while True:
                i, j = self.rng.integers(self.n, size=2)
                if self.sym[i] != self.sym[j]:
                    X[[i, j]] = X[[j, i]]
                    break
        else:
            i = int(self.rng.integers(self.n))
            Rm = np.linalg.norm(X - X.mean(0), axis=1).max()
            v = self.rng.normal(size=3)
            X[i] = X.mean(0) + v / np.linalg.norm(v) * (Rm + 0.3 * self.r0)
        return self._fix(X), k

    def unique(self, E, X):
        fp = fingerprint(X)
        for e, Y in self.pop:
            if abs(e - E) < self.etol and np.sqrt(np.mean((fingerprint(Y) - fp) ** 2)) < self.dtol:
                return False
        return True

    def _relax(self, X):
        self.relaxations += 1
        return relax(self.pot, X, self.gtol, self.maxit)

    # ---------------------------------------------------------------- run
    def fitness(self):
        E = np.array([e for e, _ in self.pop])
        span = E.max() - E.min()
        rho = (E - E.min()) / span if span > 0 else np.zeros_like(E)
        return 0.5 * (1 - np.tanh(2 * rho - 1))

    def select(self, f):
        p = f / f.sum()
        return self.pop[int(self.rng.choice(len(self.pop), p=p))][1]

    def run(self, on_generation=None):
        tries = 0
        while len(self.pop) < self.pop_size and tries < 20 * self.pop_size:
            tries += 1
            X, E = self._relax(self.random_cluster())
            if self.unique(E, X):
                self.pop.append((E, X))
        self.pop.sort(key=lambda t: t[0])
        best, since = self.pop[0][0], 0
        self.log(f"GA: {self.n} atoms, population {len(self.pop)}, best initial E = {best:.8f} {self.pot.units}")
        for g in range(1, self.generations + 1):
            added, kinds = 0, {}
            for _ in range(self.noff):
                f = self.fitness()                         # the population changes as children enter
                if self.rng.random() < self.pm:
                    child, k = self.mutate(self.select(f))
                else:
                    child, k = self.cut_and_splice(self.select(f), self.select(f)), "cut-and-splice"
                X, E = self._relax(child)
                if not np.isfinite(E):
                    continue
                if (E < self.pop[-1][0] or len(self.pop) < self.pop_size) and self.unique(E, X):
                    self.pop.append((E, X))
                    self.pop.sort(key=lambda t: t[0])
                    self.pop = self.pop[:self.pop_size]
                    added += 1
                    kinds[k] = kinds.get(k, 0) + 1
            if self.pop[0][0] < best - self.etol:
                best, since = self.pop[0][0], 0
            else:
                since += 1
            self.history.append({"generation": g, "best": self.pop[0][0], "worst": self.pop[-1][0],
                                 "added": added, "operators": kinds, "relaxations": self.relaxations})
            if g % 10 == 0 or g == 1 or since == 0:
                self.log(f"GA generation {g:4d}: best E = {self.pop[0][0]:.8f}  worst {self.pop[-1][0]:.8f}  "
                         f"new {added}  relaxations {self.relaxations}")
            if on_generation:
                on_generation(self, g)
            if since >= self.stall:
                self.log(f"GA: best energy unchanged for {self.stall} generations; stop at generation {g}")
                break
        return self.pop


# ------------------------------------------------------------------------------------------------ outputs
def write_xyz(path, symbols, frames, energies, label, scale=1.0):
    lines = []
    for k, (X, e) in enumerate(zip(frames, energies)):
        lines += [str(len(symbols)), f"{label} {k + 1}  E = {e:.10f}"]
        lines += [f"{s} {x:.8f} {y:.8f} {z:.8f}" for s, (x, y, z) in zip(symbols, np.asarray(X) * scale)]
    Path(path).write_text("\n".join(lines) + "\n")


def history_png(path, history, units):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.figure import Figure
    fig = Figure(figsize=(6.8, 3.8))
    ax = fig.add_subplot(111)
    g = [h["generation"] for h in history]
    ax.plot(g, [h["best"] for h in history], "-", color="#8A1538", lw=2, label="best")
    ax.plot(g, [h["worst"] for h in history], "-", color="#008E94", lw=1.2, label="worst in population")
    ax.set_xlabel("generation")
    ax.set_ylabel(f"E ({units})")
    ax.grid(alpha=0.3)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=200)


# ------------------------------------------------------------------------------------------------ CLI
def build_parser():
    import argparse
    p = argparse.ArgumentParser(
        prog="catrina-ga",
        description="Global minimum of a cluster by a genetic algorithm (cut-and-splice, Deaven-Ho). Options after "
                    "'--' are catrina-scf options for --potential qm (method, Hamiltonian, basis, ...).")
    p.add_argument("composition", help="e.g. LJ13, Au8, Au4Ag4, Pt3Sn2")
    p.add_argument("--potential", choices=("lj", "morse", "qm"), default="lj",
                   help="lj/morse: model potentials in reduced units (or scaled to covalent radii for real "
                        "elements); qm: any CATRINA level (see --prescreen)")
    p.add_argument("--rho", type=float, default=6.0, help="Morse range parameter (default 6)")
    p.add_argument("--prescreen", type=int, default=0, metavar="K",
                   help="qm: run the GA on the covalent-radius LJ model, then relax the K best distinct minima "
                        "at the quantum level (0 = the GA itself at the quantum level)")
    p.add_argument("--population", type=int, default=20)
    p.add_argument("--offspring", type=int, default=10, help="children per generation")
    p.add_argument("--mutation-rate", type=float, default=0.1)
    p.add_argument("--generations", type=int, default=200)
    p.add_argument("--stall", type=int, default=30, help="stop when the best has not changed for N generations")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--keep", type=int, default=5, help="distinct minima written (default 5)")
    p.add_argument("--outdir", default=".")
    p.add_argument("--name", default=None)
    return p


def main(argv=None):
    import sys
    argv = list(sys.argv[1:] if argv is None else argv)
    scf_argv = []
    if "--" in argv:
        i = argv.index("--")
        argv, scf_argv = argv[:i], argv[i + 1:]
    a = build_parser().parse_args(argv)
    sym = parse_composition(a.composition)
    outdir = Path(a.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    name = a.name or re.sub(r"[^A-Za-z0-9]+", "", a.composition)
    lines = []

    def log(s):
        print(s, flush=True)
        lines.append(s)
    model = all(s == "X" for s in sym)
    if a.potential == "qm" and model:
        raise SystemExit("catrina-ga: --potential qm needs real elements (e.g. Au8)")
    if a.potential in ("lj", "morse"):
        pot = (LennardJones(sym) if model else CovalentLJ(sym)) if a.potential == "lj" else Morse(sym, a.rho)
        scale = 1.0 if model or a.potential == "morse" else BOHR_A
    else:
        pot, scale = None, BOHR_A
    qm = None
    if a.potential == "qm":
        from catrina import scf_cli, ts
        tmp = outdir / f"{name}_start.xyz"
        X0 = GeneticAlgorithm(CovalentLJ(sym), sym, seed=a.seed).random_cluster()
        write_xyz(tmp, sym, [X0], [0.0], "random start", BOHR_A)
        sp = scf_cli.build_parser()
        args = sp.parse_args([str(tmp)] + (scf_argv or ["--method", "rks", "--basis", "def2-SVP"]))
        surf, _ = ts.surface_for(args, sp, log=lambda s: None)
        qm = QMPotential(surf, sym)
        log(f"catrina-ga: quantum level {args.method}/{args.hamiltonian}/{args.basis}; {surf.kind}")
        pot = qm if not a.prescreen else CovalentLJ(sym)
    ga = GeneticAlgorithm(pot, sym, a.population, a.offspring, a.mutation_rate, a.generations, a.stall, a.seed,
                          log=log)
    pop = ga.run()
    result = {"composition": a.composition, "symbols": sym, "potential": a.potential, "units": pot.units,
              "relaxations": ga.relaxations, "energy_evaluations": pot.calls, "history": ga.history}
    if qm is not None and a.prescreen:
        log(f"prescreen done; relaxing the {a.prescreen} best distinct model minima at the quantum level")
        refined = []
        for k, (e, X) in enumerate(pop[:a.prescreen]):
            Xq, Eq = relax(qm, X, gtol=3e-4, max_iter=200)
            log(f"  candidate {k + 1}: model E = {e:.6f}, quantum E = {Eq:.10f} Eh")
            refined.append((Eq, Xq))
        refined.sort(key=lambda t: t[0])
        result["model_minima"] = [e for e, _ in pop[:a.prescreen]]
        pop, result["units"] = refined, "Eh"
    keep = pop[:a.keep]
    result["minima"] = [{"energy": e, "coords": (X * scale).tolist()} for e, X in keep]
    result["global_minimum"] = keep[0][0]
    if keep:
        write_xyz(outdir / f"{name}_ga_minima.xyz", sym, [X for _, X in keep], [e for e, _ in keep], "minimum",
                  scale)
        write_xyz(outdir / f"{name}_ga_best.xyz", sym, [keep[0][1]], [keep[0][0]], "global minimum", scale)
    (outdir / f"{name}_ga.json").write_text(json.dumps(result, indent=1))
    if ga.history:
        history_png(outdir / f"{name}_ga_history.png", ga.history, pot.units)
    (outdir / f"{name}_ga.log").write_text("\n".join(lines) + "\n")
    log(f"global minimum found: E = {keep[0][0]:.10f} {result['units']}; written {name}_ga_best.xyz, "
        f"_ga_minima.xyz, _ga.json, _ga_history.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
