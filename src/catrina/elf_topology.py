"""Topological analysis of ELF (Silvi & Savin 1994): attractors, basins, basin populations and synaptic order,
for any CATRINA electronic state (NR, DKH, X2C with picture change, four-component).

Algorithm
---------
1. ELF on a uniform grid (spacing h) covering the molecule plus a margin.
2. On-grid steepest ascent (Henkelman, Arnaldsson & Jonsson 2006): every grid point points to the neighbour
   (26-neighbourhood) with the largest positive ELF difference per unit distance; points without one are maxima.
   Following the pointers (with path compression) gives every point its attractor; maxima closer than 1.5 h are
   merged (flat ELF plateaus).
3. Populations: the electron density is integrated with an accurate molecular quadrature (Becke partition,
   radial/angular grids of the SCF) whose points take the basin of their nearest uniform-grid node, so the
   total is exact to the quadrature (checked) and only points near basin boundaries carry the grid error.
4. Classification: core basin C(A) if the attractor is within 0.25 bohr of a nucleus with Z > 2; otherwise
   valence V(A, B, ...), the atoms being those whose core basin touches the valence basin on the grid and the
   hydrogen nuclei inside it (protonated disynaptic basins V(X, H)); synaptic order = number of these atoms.
"""
from __future__ import annotations

import itertools

import numpy as np

from catrina import electronic_state as es


def _grid(mol, spacing, margin):
    X = mol.atom_coords()
    lo, hi = X.min(0) - margin, X.max(0) + margin
    n = np.ceil((hi - lo) / spacing).astype(int) + 1
    axes = [lo[k] + spacing * np.arange(n[k]) for k in range(3)]
    G = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)
    return lo, n, G.reshape(-1, 3)


def ascent_labels(values, shape, spacing):
    """Basin label of every grid point by on-grid steepest ascent; returns (labels, maxima indices)."""
    f = values.reshape(shape)
    nx, ny, nz = shape
    best = np.zeros(shape, float)
    ptr = np.arange(f.size).reshape(shape)
    idx = np.arange(f.size).reshape(shape)
    pad = np.pad(f, 1, constant_values=-np.inf)
    padidx = np.pad(idx, 1, constant_values=-1)
    for d in itertools.product((-1, 0, 1), repeat=3):
        if d == (0, 0, 0):
            continue
        dist = spacing * np.sqrt(sum(x * x for x in d))
        sl = tuple(slice(1 + d[k], 1 + d[k] + shape[k]) for k in range(3))
        nb = pad[sl]
        slope = (nb - f) / dist
        better = slope > best
        best = np.where(better, slope, best)
        ptr = np.where(better, padidx[sl], ptr)
    ptr = ptr.reshape(-1)
    lab = ptr.copy()
    for _ in range(10 * max(shape)):
        nxt = lab[lab]
        if np.array_equal(nxt, lab):
            break
        lab = nxt
    maxima = np.unique(lab)
    return lab, maxima


def _assign_points(Q, L, F, lo, h, max_steps=400):
    """Basin of arbitrary points: steepest ascent on the trilinearly interpolated ELF (step h/2) until the point
    reaches a grid cell whose eight corners carry one label (interior of a basin); this removes the directional
    bias of the on-grid assignment near the boundaries."""
    from scipy.interpolate import RegularGridInterpolator
    shape = np.array(L.shape)
    axes = [lo[k] + h * np.arange(shape[k]) for k in range(3)]
    gx, gy, gz = np.gradient(F, h)
    ip = [RegularGridInterpolator(axes, g, bounds_error=False, fill_value=0.0) for g in (gx, gy, gz)]
    x = np.array(Q, float)
    out = -np.ones(len(x), int)
    active = np.arange(len(x))
    for _ in range(max_steps):
        if not len(active):
            break
        xa = x[active]
        i0 = np.clip(np.floor((xa - lo) / h).astype(int), 0, shape - 2)
        corners = np.stack([L[i0[:, 0] + a, i0[:, 1] + b, i0[:, 2] + c]
                            for a in (0, 1) for b in (0, 1) for c in (0, 1)], axis=1)
        done = (corners == corners[:, :1]).all(1)
        outside = np.any((xa < lo) | (xa > lo + h * (shape - 1)), axis=1)
        fin = done | outside
        out[active[fin]] = corners[fin, 0]
        active = active[~fin]
        if not len(active):
            break
        gvec = np.stack([f(x[active]) for f in ip], axis=1)
        nrm = np.linalg.norm(gvec, axis=1)
        step = np.where(nrm[:, None] > 0, 0.5 * h * gvec / np.maximum(nrm, 1e-300)[:, None], 0.0)
        x[active] += step
        stuck = nrm == 0
        if np.any(stuck):
            i0 = np.clip(np.rint((x[active[stuck]] - lo) / h).astype(int), 0, shape - 1)
            out[active[stuck]] = L[i0[:, 0], i0[:, 1], i0[:, 2]]
            active = active[~stuck]
    if len(active):
        i0 = np.clip(np.rint((x[active] - lo) / h).astype(int), 0, shape - 1)
        out[active] = L[i0[:, 0], i0[:, 1], i0[:, 2]]
    return out


def analyse(mol, dm4, spacing=0.1, margin=3.0, grid_level=4, merge=1.5, rho_min=1e-3, pop_min=0.05):
    lo, shape, P = _grid(mol, spacing, margin)
    elf, rho_g = es.elf_values(mol, dm4, P)
    lab, maxima = ascent_labels(elf, tuple(shape), spacing)
    pos = P[maxima]
    # merge maxima closer than merge*spacing (plateaus) - union by distance
    parent = {int(m): int(m) for m in maxima}

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    # pairs closer than the merge distance from a k-d tree: the vacuum of a small molecule holds 1e4-1e5 noise
    # maxima of the ELF, and testing all pairs (O(M^2)) took hours for H2
    from scipy.spatial import cKDTree
    if len(maxima) > 1:
        for i, j in sorted(cKDTree(pos).query_pairs(merge * spacing * np.sqrt(3) * (1 - 1e-12))):
            a, b = find(int(maxima[i])), find(int(maxima[j]))
            if a != b:
                parent[b] = a
        roots_of = {int(m): find(int(m)) for m in maxima}
        lab = np.vectorize(roots_of.__getitem__, otypes=[np.int64])(np.asarray(lab))
    lab = np.asarray(lab)
    # spurious maxima (density below rho_min at the attractor: ELF noise in the vacuum, edge of the box) are
    # attached to the neighbouring basin with which they share the largest boundary
    shp = tuple(shape)
    for _ in range(20):
        roots = np.unique(lab)
        weak_mask = rho_g[roots] < rho_min
        if not np.any(weak_mask) or np.all(weak_mask):
            break
        Lr = lab.reshape(shp)
        is_weak = rho_g[Lr] < rho_min
        # shared-boundary counts (weak basin, strong neighbour) over the six neighbours, all at once
        a_list, b_list = [], []
        for ax in range(3):
            for sh in (1, -1):
                nb = np.roll(Lr, sh, axis=ax)
                m = is_weak & (rho_g[nb] >= rho_min)
                a_list.append(Lr[m]); b_list.append(nb[m])
        A = np.concatenate(a_list); B = np.concatenate(b_list)
        if not len(A):
            break
        pairs, cnt = np.unique(np.stack([A, B], axis=1), axis=0, return_counts=True)
        best = {}
        for (w, v), c in zip(pairs.tolist(), cnt.tolist()):
            if c > best.get(w, (None, -1))[1]:
                best[w] = (v, c)
        remap = {w: v for w, (v, c) in best.items()}
        lab = np.vectorize(lambda x: remap.get(int(x), int(x)), otypes=[np.int64])(lab)
    roots = sorted(set(lab.tolist()))
    rmap = {r: k for k, r in enumerate(roots)}
    L = np.array([rmap[l] for l in lab]).reshape(shp)
    # populations with an accurate quadrature
    from pyscf.dft import gen_grid
    g = gen_grid.Grids(mol); g.level = grid_level; g.build()
    rq = es.density_on_points(mol, dm4, g.coords)
    # points on a dividing surface (e.g. a mirror plane) are split evenly: each point is followed from two
    # copies displaced by +-1e-4 bohr along a direction that lies in no symmetry plane, each with half weight
    u = np.array([0.31, 0.53, 0.79]); u /= np.linalg.norm(u)
    l1 = _assign_points(g.coords + 1e-4 * u, L, elf.reshape(shp), lo, spacing)
    l2 = _assign_points(g.coords - 1e-4 * u, L, elf.reshape(shp), lo, spacing)
    wq = 0.5 * g.weights * rq
    pops = np.bincount(l1, weights=wq, minlength=len(roots)) + np.bincount(l2, weights=wq, minlength=len(roots))
    N = float(g.weights @ rq)
    # basins holding less than pop_min electrons (shallow secondary maxima) join their largest neighbour
    adj0 = {}
    for ax in range(3):
        a_ = np.moveaxis(L, ax, 0)
        x_, y_ = a_[:-1].reshape(-1), a_[1:].reshape(-1)
        m_ = x_ != y_
        for p_, q_ in zip(x_[m_].tolist(), y_[m_].tolist()):
            adj0[(p_, q_)] = adj0.get((p_, q_), 0) + 1
            adj0[(q_, p_)] = adj0.get((q_, p_), 0) + 1
    for k in np.argsort(pops):
        if pops[k] >= pop_min:
            continue
        nbrs = {q: c for (p_, q), c in adj0.items() if p_ == k and pops[q] >= pop_min}
        if nbrs:
            j = max(nbrs, key=nbrs.get)
            pops[j] += pops[k]; pops[k] = 0.0
            L[L == k] = j
            adj0 = {(a2 if a2 != k else j, b2 if b2 != k else j): c for (a2, b2), c in adj0.items()}
    keep = [k for k in range(len(roots)) if pops[k] > 0 or np.any(L == k)]
    remap = {k: i for i, k in enumerate(keep)}
    L = np.vectorize(remap.get)(L)
    roots = [roots[k] for k in keep]
    pops = pops[keep]
    # classification
    X = mol.atom_coords()
    Zs = mol.atom_charges()
    att = []
    for k, r in enumerate(roots):
        att.append({"index": k, "position_bohr": P[r].tolist(), "elf": float(elf[r]), "rho": float(rho_g[r]),
                    "population": float(pops[k])})
    core_of = {}
    for a in range(mol.natm):
        if Zs[a] > 2:
            d = [np.linalg.norm(np.array(x["position_bohr"]) - X[a]) for x in att]
            k = int(np.argmin(d))
            if d[k] < 0.25 + spacing:
                core_of[k] = a
    # adjacency of basins on the grid
    adj = set()
    for ax in range(3):
        a = np.moveaxis(L, ax, 0)
        x, y = a[:-1].reshape(-1), a[1:].reshape(-1)
        m = x != y
        adj |= set(zip(x[m].tolist(), y[m].tolist())) | set(zip(y[m].tolist(), x[m].tolist()))
    hyd = {}
    for a in range(mol.natm):
        if Zs[a] <= 2:
            i, j, kk = np.clip(np.rint((X[a] - lo) / spacing).astype(int), 0, shape - 1)
            hyd.setdefault(int(L[i, j, kk]), []).append(a)
    lab_of = lambda a: mol.atom_pure_symbol(a) + str(a + 1)
    for x in att:
        k = x["index"]
        if k in core_of:
            x["type"] = f"C({lab_of(core_of[k])})"; x["synaptic_order"] = 0
            continue
        atoms = sorted({core_of[j] for j in core_of if (k, j) in adj} | set(hyd.get(k, [])))
        x["atoms"] = [lab_of(a) for a in atoms]
        x["synaptic_order"] = len(atoms)
        x["type"] = "V(" + ",".join(x["atoms"]) + ")" if atoms else "V(vacuum)"
    return {"schema": "catrina-elf-topology-v1", "grid_spacing_bohr": spacing, "grid_points": int(P.shape[0]),
            "quadrature_electrons": N, "basins": att,
            "references": ["Silvi & Savin, Nature 371, 683 (1994)",
                           "Henkelman, Arnaldsson & Jonsson, Comput. Mater. Sci. 36, 354 (2006)"]}
