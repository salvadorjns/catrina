"""Gaussian-process potential-energy surfaces with uncertainty and active learning.

A Gaussian process (Rasmussen & Williams, Gaussian Processes for Machine Learning, MIT Press 2006, ch. 2 and 5)
on the inverse interatomic distances d_k = 1/r_k of a molecule, with a squared-exponential kernel with one
length scale per descriptor (automatic relevance determination), k(x, x') = s^2 exp(-sum_k (x_k - x'_k)^2 / 2 l_k^2),
plus a small noise term. The hyperparameters (s, l, noise) maximize the
log marginal likelihood. The prediction gives the mean energy, its standard deviation sigma (the model's own
uncertainty) and analytic forces (the derivative of the mean through the descriptor).

Active learning (uncertainty sampling, the GP variant of query-by-committee; Seung, Opper & Sompolinsky 1992,
and for PES Uteva, Graham, Wilkinson & Wheatley, J. Chem. Phys. 149, 174114 (2018)): from a pool of candidate
geometries, the next reference calculation is the candidate with the largest sigma, until max sigma falls below a
tolerance. What the tests check: the mean reproduces the training energies, the analytic forces equal finite
differences of the mean, the errors on unseen geometries lie within 2 sigma about 95 % of the time (calibration),
and active learning reaches a given accuracy with fewer reference calculations than random sampling.

The descriptor is not invariant to permutations of identical atoms; use it for one molecule's surface (scans,
dynamics near one minimum), not across chemical space."""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize


def descriptor(X):
    """Inverse distances (n_pairs,) of coordinates X (natm, 3) and their Jacobian (n_pairs, natm*3)."""
    X = np.asarray(X, float).reshape(-1, 3)
    n = len(X)
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    d = np.empty(len(pairs))
    J = np.zeros((len(pairs), 3 * n))
    for k, (i, j) in enumerate(pairs):
        v = X[i] - X[j]
        r = np.linalg.norm(v)
        d[k] = 1.0 / r
        g = -v / r ** 3
        J[k, 3 * i:3 * i + 3] = g
        J[k, 3 * j:3 * j + 3] = -g
    return d, J


class GP:
    def __init__(self, noise=1e-8):
        self.theta = None

    kernel = "matern52"

    def _k(self, A, B, s, l):
        d2 = (((A[:, None, :] - B[None, :, :]) / l) ** 2).sum(-1)
        if self.kernel == "rbf":
            return s * s * np.exp(-0.5 * d2)
        r = np.sqrt(5 * d2)
        return s * s * (1 + r + r * r / 3) * np.exp(-r)

    def _unpack(self, th):
        th = np.exp(th)
        return th[0], th[1:-1], th[-1]

    def _nll(self, th, X, y):
        s, l, nz = self._unpack(th)
        K = self._k(X, X, s, l) + (nz + 1e-12) * np.eye(len(X))
        try:
            L = np.linalg.cholesky(K)
        except np.linalg.LinAlgError:
            return 1e20
        a = np.linalg.solve(L.T, np.linalg.solve(L, y))
        return 0.5 * y @ a + np.log(np.diag(L)).sum() + 0.5 * len(y) * np.log(2 * np.pi)

    def fit(self, X, y, optimize=True):
        self.X = np.asarray(X, float)
        self.mu0 = float(np.mean(y))
        yc = np.asarray(y, float) - self.mu0
        self.scale = float(np.std(yc)) or 1.0
        yc = yc / self.scale
        nd = self.X.shape[1]
        spread = np.maximum(self.X.std(0), 1e-6)
        if self.theta is None or len(self.theta) != nd + 2:
            self.theta = np.log(np.r_[1.0, spread, 1e-6])
        if optimize and len(y) > 2:
            best = None
            for f0 in (0.5, 1.0, 2.0):
                x0 = self.theta.copy() if f0 == 1.0 else np.log(np.r_[1.0, f0 * spread, 1e-6])
                bounds = ([(-5, 5)] + [(np.log(1e-2 * sp), np.log(1e2 * sp)) for sp in spread]
                          + [(np.log(1e-10), 0)])
                r = minimize(self._nll, x0, args=(self.X, yc), method="L-BFGS-B", bounds=bounds)
                if best is None or r.fun < best.fun:
                    best = r
            self.theta = best.x
        s, l, nz = self._unpack(self.theta)
        K = self._k(self.X, self.X, s, l) + (nz + 1e-12) * np.eye(len(self.X))
        self.L = np.linalg.cholesky(K)
        self.alpha = np.linalg.solve(self.L.T, np.linalg.solve(self.L, yc))
        return self

    def predict(self, Xs):
        Xs = np.atleast_2d(Xs)
        s, l, nz = self._unpack(self.theta)
        Ks = self._k(Xs, self.X, s, l)
        mean = Ks @ self.alpha
        v = np.linalg.solve(self.L, Ks.T)
        var = np.maximum(s * s - (v * v).sum(0), 0.0)
        return self.mu0 + self.scale * mean, self.scale * np.sqrt(var)

    def grad_mean(self, x):
        """d mean / d descriptor at one point."""
        s, l, _ = self._unpack(self.theta)
        diff = (x[None] - self.X) / (l * l)[None]
        if self.kernel == "rbf":
            dk = -diff * self._k(x[None], self.X, s, l)[0][:, None]
        else:                       # d/dx of s^2 (1 + r + r^2/3) e^-r, r = sqrt(5) |(x-x')/l|: -s^2 5/3 (1+r) e^-r diff
            r = np.sqrt(5 * (((x[None] - self.X) / l[None]) ** 2).sum(-1))
            dk = -(s * s * 5.0 / 3.0 * (1 + r) * np.exp(-r))[:, None] * diff
        return self.scale * (dk * self.alpha[:, None]).sum(0)


class Potential:
    """A GP surface over geometries (natm, 3) in bohr."""

    def __init__(self, noise=1e-8):
        self.gp = GP(noise)
        self.geoms, self.energies = [], []

    def add(self, geoms, energies):
        self.geoms += [np.asarray(g, float).reshape(-1, 3) for g in geoms]
        self.energies += list(map(float, energies))
        D = np.array([descriptor(g)[0] for g in self.geoms])
        self.gp.fit(D, np.array(self.energies))
        return self

    def predict(self, geoms):
        D = np.array([descriptor(g)[0] for g in geoms])
        return self.gp.predict(D)

    def forces(self, geom):
        d, J = descriptor(geom)
        return -(self.gp.grad_mean(d) @ J).reshape(-1, 3)


def active_learning(reference, pool, n_start=3, tol=1e-3, max_points=60, seed=0, strategy="sigma", log=None):
    """Grow the training set from ``pool`` (list of geometries) by largest sigma (or at random, for comparison)
    until max sigma < tol (Eh). reference(geom) -> energy. Returns the potential and the history."""
    rng = np.random.default_rng(seed)
    pool = [np.asarray(g, float).reshape(-1, 3) for g in pool]
    chosen = list(rng.choice(len(pool), n_start, replace=False))
    pot = Potential().add([pool[i] for i in chosen], [reference(pool[i]) for i in chosen])
    hist = []
    while len(chosen) < max_points:
        rest = [i for i in range(len(pool)) if i not in chosen]
        if not rest:
            break
        _, sig = pot.predict([pool[i] for i in rest])
        hist.append((len(chosen), float(sig.max())))
        if log:
            log(f"  {len(chosen):3d} points   max sigma {sig.max():.2e} Eh")
        if strategy == "sigma" and sig.max() < tol:
            break
        k = rest[int(np.argmax(sig))] if strategy == "sigma" else rest[int(rng.integers(len(rest)))]
        chosen.append(k)
        pot.add([pool[k]], [reference(pool[k])])
    return pot, {"chosen": chosen, "history": hist}


def main(argv=None):
    """catrina-ml: GP surface of one molecule around a geometry, grown by active learning from random
    displacements, with a held-out check of accuracy and calibration."""
    import argparse
    import json
    from pathlib import Path
    from catrina import methods_extra as ME
    ap = argparse.ArgumentParser(prog="catrina-ml", description=main.__doc__)
    ap.add_argument("structure")
    ap.add_argument("--method", default="rhf", choices=("rhf", "uhf", "rks", "uks"))
    ap.add_argument("--xc", default="pbe0")
    ap.add_argument("--basis", default="def2-svp")
    ap.add_argument("--charge", type=int, default=0)
    ap.add_argument("--multiplicity", type=int, default=None)
    ap.add_argument("--displace", type=float, default=0.15, help="max Cartesian displacement (bohr)")
    ap.add_argument("--pool", type=int, default=200)
    ap.add_argument("--test", type=int, default=30)
    ap.add_argument("--tol", type=float, default=5e-4, help="stop when max sigma on the pool < tol (Eh)")
    ap.add_argument("--max-points", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--json", default="")
    a = ap.parse_args(argv)
    mol = ME.build_mol(a.structure, a.basis, a.charge, a.multiplicity)
    X0 = mol.atom_coords()
    rng = np.random.default_rng(a.seed)

    def ref(X):
        m = mol.copy()
        m.set_geom_(X, unit="Bohr", inplace=True)
        return float(ME.mean_field(m, a.method, a.xc, "nr").e_tot)
    sample = lambda n: [X0 + rng.uniform(-a.displace, a.displace, X0.shape) for _ in range(n)]
    pool, test = sample(a.pool), sample(a.test)
    pot, h = active_learning(ref, pool, n_start=min(5, a.pool), tol=a.tol, max_points=a.max_points, log=print)
    et = np.array([ref(g) for g in test])
    mu, sg = pot.predict(test)
    err = np.abs(mu - et)
    res = {"training_points": len(pot.energies), "mae_eh": float(err.mean()), "max_error_eh": float(err.max()),
           "within_2sigma": float(np.mean(err < 2 * sg)), "max_sigma_pool": h["history"][-1][1] if h["history"] else None,
           "theta": np.exp(pot.gp.theta).tolist(), "kernel": pot.gp.kernel,
           "training": {"geometries_bohr": [g.tolist() for g in pot.geoms], "energies": pot.energies}}
    from catrina import log_beauty as LB
    print("\n".join(LB.section("Gaussian-process surface")))
    print(f"  {res['training_points']} reference calculations; held-out MAE {res['mae_eh'] * 1e3:.3f} mEh, "
          f"max {res['max_error_eh'] * 1e3:.3f} mEh; {res['within_2sigma'] * 100:.0f} % within 2 sigma")
    p = Path(a.json) if a.json else Path(f"{Path(a.structure).stem}_gp.json")
    p.write_text(json.dumps(res))
    print(f"written: {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
