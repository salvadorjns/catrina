"""Electron localization-delocalization matrices (LDMs).

    zeta_AA = LI(A),   zeta_AB = DI(A, B) / 2  (A != B),

so that sum_B zeta_AB = N(A), sum_AB zeta_AB = N, tr zeta = localized and the off-diagonal sum = delocalized
population (Matta, J. Comput. Chem. 35, 1165 (2014); Sumar, Ayers & Matta, Chem. Phys. Lett. 612, 190 (2014);
Matta, Ayers & Cook, "Electron Localization-Delocalization Matrices", Springer (2024)).

The LI and DI come from CATRINA's QTAIM state folders (atomic_properties.csv, delocalization_pairs.csv), so an LDM
exists for every state that the engine integrates: nonrelativistic, scalar (X2C, DKH, ZORA), two- and four-component
one-determinant states (exact exchange-correlation density) and correlated states (from the 2-RDM: DI_2rdm; the
approximate Mueller and 1-RDM variants are available as other columns). The closure sum_B zeta_AB - N(A) is
reported for every row: it is zero for one-determinant states and for exact 2-RDMs, and measures the quality of an
approximate pair density otherwise.

What is offered: the matrix, its closure, the localized/delocalized split, eigenvalues and eigenvectors, superatoms
(groups of atoms summed: zeta_GH = sum_{A in G, B in H} zeta_AB, which keeps every sum rule), the Frobenius distance
between two LDMs (in a given atom order, or after the element-preserving permutation that minimizes it), the
distance between sorted eigenvalue spectra (size-independent fingerprint, zero-padded), a reaction-path table
(distance to the first and to the previous point) and the delocalization network (pairs above a threshold)."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np


class LDM:
    def __init__(self, zeta, labels, elements=None, N=None, source="", di_column="DI"):
        self.zeta = np.asarray(zeta, float)
        n = len(self.zeta)
        if self.zeta.shape != (n, n) or not np.allclose(self.zeta, self.zeta.T, atol=1e-10):
            raise ValueError("an LDM is a symmetric square matrix")
        self.labels = list(labels)
        self.elements = list(elements) if elements is not None else ["".join(c for c in l if c.isalpha()) for l in labels]
        self.N_atoms = None if N is None else np.asarray(N, float)       # QTAIM populations, if known
        self.source, self.di_column = str(source), di_column

    # ---- construction --------------------------------------------------------------------------------------
    @classmethod
    def from_indices(cls, LI, DI, labels, elements=None, N=None):
        """LI: (n,), DI: (n, n) symmetric with any diagonal (ignored)."""
        LI, DI = np.asarray(LI, float), np.asarray(DI, float)
        z = DI / 2.0
        np.fill_diagonal(z, LI)
        return cls(z, labels, elements, N)

    @classmethod
    def from_state(cls, folder, di_column=None):
        """A CATRINA QTAIM state folder (qtaim_<state>/ with atomic_properties.csv and delocalization_pairs.csv).
        di_column: 'DI' (the engine's reported index; for correlated states the 2-RDM one), 'DI_2rdm', 'DI_muller'
        or 'DI_1rdm'; default DI."""
        d = Path(folder)
        ap, dp = d / "atomic_properties.csv", d / "delocalization_pairs.csv"
        apj = d / "atomic_properties.json"
        if (not ap.exists() and not apj.exists()) or not dp.exists():
            hits = sorted(d.glob("**/delocalization_pairs.csv"))
            if len(hits) == 1:
                return cls.from_state(hits[0].parent, di_column)
            raise FileNotFoundError(f"{d}: no QTAIM state (atomic_properties.csv + delocalization_pairs.csv)"
                                    + (f"; several states inside, name one of: {', '.join(str(h.parent.name) for h in hits)}"
                                       if hits else ""))
        atoms = (list(csv.DictReader(ap.open(encoding="utf-8"))) if ap.exists()
                 else json.loads(apj.read_text(encoding="utf-8"))["atoms"])
        pairs = list(csv.DictReader(dp.open(encoding="utf-8")))
        n = len(atoms)
        col = di_column or "DI"
        if pairs and col not in pairs[0]:
            raise KeyError(f"{dp}: no column {col} (have {', '.join(k for k in pairs[0] if k.startswith('DI'))})")
        LI = np.array([float(a["LI"]) for a in atoms])
        N = np.array([float(a["population_e"]) for a in atoms])
        DI = np.zeros((n, n))
        for p in pairs:
            i, j = int(p["atom_i"]), int(p["atom_j"])
            DI[i, j] = DI[j, i] = float(p[col])
        labels = [a.get("label") or f"{a['element']}{k + 1}" for k, a in enumerate(atoms)]
        out = cls.from_indices(LI, DI, labels, [a["element"] for a in atoms], N)
        out.source, out.di_column = str(d), col
        return out

    # ---- sum rules and splits ------------------------------------------------------------------------------
    @property
    def n(self):
        return len(self.zeta)

    def populations(self):
        return self.zeta.sum(axis=1)

    def closure(self):
        """sum_B zeta_AB - N(A) (needs the QTAIM populations)."""
        return None if self.N_atoms is None else self.populations() - self.N_atoms

    def localized(self):
        return float(np.trace(self.zeta))

    def delocalized(self):
        return float(self.zeta.sum() - np.trace(self.zeta))

    def percent_localized(self):
        return 100.0 * np.diag(self.zeta) / self.populations()

    def eig(self):
        w, v = np.linalg.eigh(self.zeta)
        o = np.argsort(w)[::-1]
        return w[o], v[:, o]

    # ---- superatoms -------------------------------------------------------------------------------------------
    def coarse(self, groups, names=None):
        """groups: list of lists of atom indices (0-based) covering every atom once; atoms left out stay alone."""
        used = [i for g in groups for i in g]
        if len(set(used)) != len(used) or any(i < 0 or i >= self.n for i in used):
            raise ValueError("superatom groups must be disjoint lists of valid atom indices")
        groups = [list(g) for g in groups] + [[i] for i in range(self.n) if i not in used]
        names = list(names or []) + ["+".join(self.labels[i] for i in g) for g in groups[len(names or []):]]
        P = np.zeros((len(groups), self.n))
        for k, g in enumerate(groups):
            P[k, g] = 1.0
        Nn = None if self.N_atoms is None else P @ self.N_atoms
        el = ["".join(sorted(self.elements[i] for i in g)) for g in groups]
        out = LDM(P @ self.zeta @ P.T, names, el, Nn, self.source, self.di_column)
        out.groups = groups
        return out

    # ---- comparison ----------------------------------------------------------------------------------------
    def distance(self, other, match="labels"):
        """Frobenius norm of zeta - zeta'. match='labels': the same atom order (checked by element);
        'best': the element-preserving permutation of the other's atoms that minimizes the distance (exact for up to
        8 atoms of one element by enumeration; larger groups by assignment on the rows)."""
        if self.n != other.n:
            raise ValueError("Frobenius distance needs LDMs of the same size; use spectrum_distance")
        if match == "labels":
            if self.elements != other.elements:
                raise ValueError("the atoms are not in the same element order; use match='best'")
            return float(np.linalg.norm(self.zeta - other.zeta))
        perm = self.best_permutation(other)
        Z = other.zeta[np.ix_(perm, perm)]
        return float(np.linalg.norm(self.zeta - Z))

    def best_permutation(self, other):
        import itertools
        from scipy.optimize import linear_sum_assignment
        if sorted(self.elements) != sorted(other.elements):
            raise ValueError("the two molecules do not have the same atoms")
        perm = np.arange(self.n)
        for el in sorted(set(self.elements)):
            a = [i for i in range(self.n) if self.elements[i] == el]
            b = [i for i in range(other.n) if other.elements[i] == el]
            ra = np.sort(self.zeta[a], axis=1)
            rb = np.sort(other.zeta[b], axis=1)
            cost = np.array([[np.linalg.norm(x - y) for y in rb] for x in ra])
            r, c = linear_sum_assignment(cost)
            perm[a] = np.asarray(b)[c[np.argsort(r)]]
        if max(sum(1 for e in self.elements if e == el) for el in set(self.elements)) <= 8 and self.n <= 12:
            best, bd = perm.copy(), np.linalg.norm(self.zeta - other.zeta[np.ix_(perm, perm)])
            idx = {el: [i for i in range(self.n) if self.elements[i] == el] for el in set(self.elements)}
            tgt = {el: [i for i in range(other.n) if other.elements[i] == el] for el in set(self.elements)}
            els = sorted(idx)
            for combo in itertools.product(*[itertools.permutations(tgt[e]) for e in els]):
                p = np.empty(self.n, int)
                for e, cb in zip(els, combo):
                    p[idx[e]] = cb
                dd = np.linalg.norm(self.zeta - other.zeta[np.ix_(p, p)])
                if dd < bd - 1e-14:
                    best, bd = p, dd
            perm = best
        return perm

    def spectrum_distance(self, other):
        """Euclidean distance of the sorted eigenvalue spectra (shorter one padded with zeros)."""
        a, b = self.eig()[0], other.eig()[0]
        m = max(len(a), len(b))
        a, b = np.pad(a, (0, m - len(a))), np.pad(b, (0, m - len(b)))
        return float(np.linalg.norm(a - b))

    def network(self, threshold=0.05):
        """Pairs with DI(A,B) >= threshold: [(i, j, DI)] sorted by DI."""
        out = [(i, j, 2 * self.zeta[i, j]) for i in range(self.n) for j in range(i + 1, self.n)
               if 2 * self.zeta[i, j] >= threshold]
        return sorted(out, key=lambda t: -t[2])

    # ---- output --------------------------------------------------------------------------------------------
    def to_dict(self):
        w, v = self.eig()
        cl = self.closure()
        return {"definition": "zeta_AA = LI(A), zeta_AB = DI(A,B)/2", "source": self.source, "di_column": self.di_column,
                "labels": self.labels, "elements": self.elements, "zeta": self.zeta.tolist(),
                "row_sums_N_A": self.populations().tolist(),
                "qtaim_N_A": None if self.N_atoms is None else self.N_atoms.tolist(),
                "closure_error_max": None if cl is None else float(np.abs(cl).max()),
                "N_total": float(self.zeta.sum()), "localized": self.localized(), "delocalized": self.delocalized(),
                "percent_localized": self.percent_localized().tolist(),
                "eigenvalues": w.tolist(), "eigenvectors": v.tolist()}

    def write_csv(self, path):
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow([""] + self.labels)
            for l, r in zip(self.labels, self.zeta):
                w.writerow([l] + [f"{x:.10f}" for x in r])

    def plot(self, path, title=""):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        Z = self.zeta.copy()
        fig, ax = plt.subplots(figsize=(1.2 + 0.45 * self.n, 1.0 + 0.45 * self.n), dpi=150)
        im = ax.imshow(np.log10(np.maximum(Z, 1e-6)), cmap="Blues")
        ax.set_xticks(range(self.n), self.labels, rotation=90, fontsize=7)
        ax.set_yticks(range(self.n), self.labels, fontsize=7)
        if self.n <= 14:
            for i in range(self.n):
                for j in range(self.n):
                    ax.text(j, i, f"{Z[i, j]:.3f}", ha="center", va="center", fontsize=5,
                            color="white" if Z[i, j] > 0.3 * Z.max() else "black")
        fig.colorbar(im, ax=ax, label="log10 zeta (e)")
        ax.set_title(title or "localization-delocalization matrix", fontsize=8)
        fig.tight_layout()
        fig.savefig(path)
        plt.close(fig)


def path_table(ldms):
    """Reaction path: distances of each LDM to the first and to the previous one (same atom order)."""
    rows = []
    for k, L in enumerate(ldms):
        rows.append({"point": k, "source": L.source, "localized": L.localized(), "delocalized": L.delocalized(),
                     "d_first": L.distance(ldms[0]) if k else 0.0,
                     "d_previous": L.distance(ldms[k - 1]) if k else 0.0,
                     "eigenvalues": L.eig()[0].tolist()})
    return rows


def _groups(text, labels):
    out = []
    for g in text.split(";"):
        g = g.strip()
        if not g:
            continue
        idx = []
        for t in g.split(","):
            t = t.strip()
            if "-" in t and t.replace("-", "").isdigit():
                a, b = (int(x) for x in t.split("-"))
                idx += list(range(a - 1, b))
            elif t.isdigit():
                idx.append(int(t) - 1)
            else:
                idx.append(labels.index(t))
        out.append(idx)
    return out


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(prog="catrina-ldm", description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("states", nargs="+", help="QTAIM state folders (qtaim_<state>/ or the artifacts folder of a run)")
    ap.add_argument("--di", default=None, help="DI column: DI (default), DI_2rdm, DI_muller, DI_1rdm")
    ap.add_argument("--superatoms", default="", help="groups, 1-based or labels, ';'-separated: '1,2,3;4-6;H7,H8'")
    ap.add_argument("--compare", choices=["labels", "best"], default=None,
                    help="with two or more states: Frobenius distances (same atom order, or best element-preserving "
                         "permutation) and spectrum distances")
    ap.add_argument("--path", action="store_true", help="the states are points of a path: distance table")
    ap.add_argument("--network", type=float, default=0.05, help="list pairs with DI >= this (e)")
    ap.add_argument("-o", "--out", default="ldm", help="output stem")
    a = ap.parse_args(argv)
    try:
        L = [LDM.from_state(s, a.di) for s in a.states]
    except (FileNotFoundError, KeyError) as e:
        raise SystemExit(f"catrina-ldm: {e}")
    if a.superatoms:
        L = [x.coarse(_groups(a.superatoms, x.labels)) for x in L]
    res = {"ldm": [x.to_dict() for x in L]}
    for k, x in enumerate(L):
        stem = f"{a.out}_{k + 1}" if len(L) > 1 else a.out
        x.write_csv(stem + ".csv")
        x.plot(stem + ".png", Path(x.source).name)
        cl = x.closure()
        print(f"LDM {k + 1}: {x.source}  ({x.n} {'centres' if a.superatoms else 'atoms'}, DI column {x.di_column})")
        w = max(len(l) for l in x.labels)
        print(" " * (w + 1) + " ".join(f"{l:>9s}" for l in x.labels) + "      sum      N(A)")
        for i, l in enumerate(x.labels):
            print(f"{l:<{w}s} " + " ".join(f"{v:9.5f}" for v in x.zeta[i])
                  + f" {x.populations()[i]:9.5f} " + ("" if x.N_atoms is None else f"{x.N_atoms[i]:9.5f}"))
        print(f"  N = {x.zeta.sum():.6f}; localized {x.localized():.6f} ({100 * x.localized() / x.zeta.sum():.2f} %), "
              f"delocalized {x.delocalized():.6f}"
              + ("" if cl is None else f"; closure |sum_B zeta_AB - N(A)| <= {np.abs(cl).max():.2e}"))
        print("  eigenvalues: " + " ".join(f"{v:.5f}" for v in x.eig()[0]))
        net = x.network(a.network)
        if net:
            print(f"  delocalization network (DI >= {a.network:g}): "
                  + ", ".join(f"{x.labels[i]}-{x.labels[j]} {d:.4f}" for i, j, d in net))
    if len(L) > 1 and (a.compare or a.path):
        res["comparison"] = []
        for i in range(len(L)):
            for j in range(i + 1, len(L)):
                row = {"i": i + 1, "j": j + 1, "spectrum_distance": L[i].spectrum_distance(L[j])}
                if L[i].n == L[j].n:
                    try:
                        row["frobenius"] = L[i].distance(L[j], a.compare or "labels")
                    except ValueError as e:
                        row["frobenius"] = None
                        row["note"] = str(e)
                res["comparison"].append(row)
                print(f"  d({i + 1},{j + 1}): Frobenius {row.get('frobenius')}, spectrum {row['spectrum_distance']:.6f}")
    if a.path and len(L) > 1:
        res["path"] = path_table(L)
        for r in res["path"]:
            print(f"  point {r['point']}: d_first {r['d_first']:.6f}  d_previous {r['d_previous']:.6f}  "
                  f"localized {r['localized']:.5f}")
    Path(a.out + ".json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"written {a.out}.json, .csv, .png")


if __name__ == "__main__":
    main()
