"""Docking: where and how a ligand binds to a host or receptor, by a Lamarckian genetic algorithm, with quantum
rescoring of the best poses at any CATRINA level.

* Pose: translation of the ligand centre inside a box, orientation (rotation vector) and the dihedral angles of
  its rotatable bonds (RDKit's definition: single, not in a ring, between two non-terminal heavy atoms).
* Score (kcal/mol): UFF Lennard-Jones 12-6 between host and ligand (Rappe et al., J. Am. Chem. Soc. 114, 10024
  (1992); pair distance and well depth from RDKit's UFF), Coulomb between Gasteiger charges (formal charges for
  bare ions) with the distance-dependent dielectric 4r, and a repulsion between ligand atoms more than three
  bonds apart, so that torsions cannot fold the ligand into itself. Pair distances below 0.6 of the LJ minimum
  are capped (no infinities in the first generations).
* Search: a population of poses, tournament selection, blend crossover (BLX-0.5), Gaussian mutation, and a local
  optimization of every child (L-BFGS-B on the pose variables) whose result replaces it (the Lamarckian GA of
  AutoDock: Morris et al., J. Comput. Chem. 19, 1639 (1998)); elitism; several independent runs.
* Results: the poses are clustered by heavy-atom RMSD (default 2 A); the best of each cluster is reported and
  written as the complex. ``rescore`` gives the interaction energy E(complex) - E(host) - E(ligand) of the best
  poses at a quantum level (any catrina-scf options: dhf/dks, x2c, correlation, ...) and ranks the poses by
  it (no counterpoise correction: use a basis with diffuse functions, or compare poses rather than absolute
  binding energies).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

KCAL_EH = 627.509474
COULOMB = 332.0637            # kcal/mol A e^-2


# ------------------------------------------------------------------------------------------------ molecules
def load(spec, name="molecule"):
    """RDKit molecule with hydrogens and 3D coordinates from a file (xyz, mol, sdf, mol2, pdb) or 'smiles:...'."""
    from rdkit import Chem
    from rdkit.Chem import AllChem
    s = str(spec)
    if s.startswith("smiles:"):
        m = Chem.AddHs(Chem.MolFromSmiles(s[7:]))
        if m.GetNumAtoms() > 1:
            if AllChem.EmbedMolecule(m, randomSeed=7) != 0:
                AllChem.EmbedMolecule(m, randomSeed=7, useRandomCoords=True)
            try:
                AllChem.MMFFOptimizeMolecule(m)
            except Exception:
                pass
        else:
            m.AddConformer(Chem.Conformer(1), assignId=True)
        return m
    p = Path(s)
    ext = p.suffix.lower()
    if ext in (".mol", ".sdf"):
        m = Chem.MolFromMolFile(str(p), removeHs=False)
    elif ext == ".mol2":
        m = Chem.MolFromMol2File(str(p), removeHs=False)
    elif ext == ".pdb":
        m = Chem.MolFromPDBFile(str(p), removeHs=False)
    elif ext == ".xyz":
        from rdkit.Chem import rdDetermineBonds
        m = Chem.MolFromXYZFile(str(p))
        L = p.read_text().split("\n")
        q = 0
        import re
        mm = re.search(r"charge\s*=\s*([-+]?\d+)", L[1] if len(L) > 1 else "")
        if mm:
            q = int(mm.group(1))
        if m.GetNumAtoms() == 1:
            m.GetAtomWithIdx(0).SetFormalCharge(q)
            m.GetAtomWithIdx(0).SetNoImplicit(True)
        else:
            try:
                rdDetermineBonds.DetermineBonds(m, charge=q)
            except Exception:
                rdDetermineBonds.DetermineConnectivity(m)
    else:
        raise SystemExit(f"{name}: {p.suffix} not read here (xyz, mol, sdf, mol2, pdb or smiles:...)")
    if m is None:
        raise SystemExit(f"{name}: RDKit could not read {p}")
    m.UpdatePropertyCache(strict=False)
    return m


def charges(m):
    from rdkit.Chem import rdPartialCharges
    try:
        rdPartialCharges.ComputeGasteigerCharges(m)
        q = np.array([a.GetDoubleProp("_GasteigerCharge") for a in m.GetAtoms()])
    except Exception:
        q = np.full(m.GetNumAtoms(), np.nan)
    f = np.array([a.GetFormalCharge() for a in m.GetAtoms()], float)
    bad = ~np.isfinite(q)
    q[bad] = f[bad]
    if m.GetNumAtoms() == 1:
        q[:] = f
    return q


def coords(m):
    return np.array(m.GetConformer().GetPositions(), float)


# Shannon ionic radii (A, coordination 6; Acta Cryst. A32, 751 (1976)) of common bare ions. UFF types describe
# neutral atoms (its K is 3.8 A wide), so a bare ion gets x = 1.6 r_ion instead, which gives contact distances
# M-O of Li+, Na+, K+, Mg2+ and Ca2+ within 0.1 A of crystal and crown-ether complexes.
IONIC = {("Li", 1): 0.76, ("Na", 1): 1.02, ("K", 1): 1.38, ("Rb", 1): 1.52, ("Cs", 1): 1.67, ("Mg", 2): 0.72,
         ("Ca", 2): 1.00, ("Sr", 2): 1.18, ("Ba", 2): 1.35, ("Zn", 2): 0.74, ("Cu", 1): 0.77, ("Cu", 2): 0.73,
         ("Ag", 1): 1.15, ("Au", 1): 1.37, ("Fe", 2): 0.78, ("Fe", 3): 0.645, ("Co", 2): 0.745, ("Ni", 2): 0.69,
         ("Mn", 2): 0.83, ("Cd", 2): 0.95, ("Hg", 2): 1.02, ("Pb", 2): 1.19, ("Al", 3): 0.535, ("La", 3): 1.032,
         ("Tl", 1): 1.50, ("F", -1): 1.33, ("Cl", -1): 1.81, ("Br", -1): 1.96, ("I", -1): 2.20}


def _atom_vdw(m):
    """UFF x_i (A) and D_i (kcal/mol) of every atom; bare ions from their ionic radius."""
    from rdkit.Chem import rdForceFieldHelpers as FH
    x, D = [], []
    for a in m.GetAtoms():
        i = a.GetIdx()
        r = None
        try:
            r = FH.GetUFFVdWParams(m, i, i)
        except Exception:
            pass
        xi, di = r if r else (3.5, 0.05)
        key = (a.GetSymbol(), a.GetFormalCharge())
        if a.GetDegree() == 0 and a.GetFormalCharge() != 0 and key in IONIC:
            xi = 1.6 * IONIC[key]
        x.append(xi); D.append(di)
    return np.array(x), np.array(D)


def uff_pairs(host, lig):
    """LJ distance x_ij = sqrt(x_i x_j) (A) and well depth D_ij = sqrt(D_i D_j) (kcal/mol), UFF's combination
    rules, for every host-ligand pair."""
    xh, dh = _atom_vdw(host)
    xl, dl = _atom_vdw(lig)
    return np.sqrt(np.outer(xh, xl)), np.sqrt(np.outer(dh, dl))


def rotatable(m):
    """[(a, b, moving atoms)] for every rotatable bond; moving = the side of b (the smaller side)."""
    from rdkit import Chem
    patt = Chem.MolFromSmarts("[!$([NH])&!$([NH2])&!$(C(F)(F)F)&!D1&!$(*#*)]-&!@[!D1&!$(*#*)]")
    out = []
    n = m.GetNumAtoms()
    adj = [[nb.GetIdx() for nb in m.GetAtomWithIdx(i).GetNeighbors()] for i in range(n)]
    for a, b in m.GetSubstructMatches(patt):
        side, stack = {b}, [b]
        while stack:
            u = stack.pop()
            for v in adj[u]:
                if v != a and v not in side:
                    side.add(v); stack.append(v)
        if a in side:
            continue                                         # in a ring after all
        if len(side) > n - len(side):
            a, b = b, a
            side = set(range(n)) - side
        heavy = [v for v in side if m.GetAtomWithIdx(v).GetAtomicNum() > 1]
        if len(side) > 1 and not (heavy == [b] and m.GetAtomWithIdx(b).GetSymbol() == "C"):
            out.append((a, b, np.array(sorted(side))))       # methyl rotors only spin hydrogens: left out
    return out


def _rotmat(v):
    th = float(np.linalg.norm(v))
    if th < 1e-12:
        return np.eye(3)
    k = v / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K


def _far_pairs(m, nmin=4):
    """Ligand atom pairs more than three bonds apart."""
    from rdkit import Chem
    D = Chem.GetDistanceMatrix(m)
    i, j = np.where(np.triu(D >= nmin, 1))
    return i, j


# ------------------------------------------------------------------------------------------------ scoring
class Docking:
    def __init__(self, host, lig, center=None, box=None, dielectric="4r", log=None):
        self.host, self.lig = host, lig
        self.H, self.L0 = coords(host), coords(lig)
        self.qh, self.ql = charges(host), charges(lig)
        self.X, self.D = uff_pairs(host, lig)
        self.rot = rotatable(lig)
        self.c0 = self.L0.mean(0)
        self.L0c = self.L0 - self.c0
        self.center = np.asarray(center, float) if center is not None else self.H.mean(0)
        if box is None:
            rg = float(np.sqrt(((self.H - self.H.mean(0)) ** 2).sum(1).mean()))
            box = max(2.0, rg)
        self.box = float(box)
        self.diel = dielectric
        self.fi, self.fj = _far_pairs(lig)
        # self-contact thresholds: 2.0 A with a hydrogen, 2.8 A between heavy atoms, never above 95 % of the
        # distance in the input conformer (which therefore has no self-repulsion)
        z = np.array([a.GetAtomicNum() for a in lig.GetAtoms()])
        thr = np.where((z[self.fi] == 1) | (z[self.fj] == 1), 2.0, 2.8)
        dref = np.linalg.norm(self.L0[self.fi] - self.L0[self.fj], axis=1) if len(self.fi) else thr
        self.thr = np.minimum(thr, 0.95 * dref)
        self.log = log or (lambda s: None)
        self.ndim = 6 + len(self.rot)
        self.evaluations = 0

    def ligand(self, p):
        """Ligand coordinates of pose p = (t[3], rotation vector[3], torsion increments...)."""
        Y = self.L0c.copy()
        for (a, b, mv), ang in zip(self.rot, p[6:]):
            axis = Y[b] - Y[a]
            R = _rotmat(axis / (np.linalg.norm(axis) or 1.0) * ang)
            Y[mv] = (Y[mv] - Y[b]) @ R.T + Y[b]
        return Y @ _rotmat(p[3:6]).T + self.center + p[:3]

    def terms(self, p):
        self.evaluations += 1
        Y = self.ligand(p)
        r = np.sqrt(((self.H[:, None, :] - Y[None, :, :]) ** 2).sum(-1))
        rc = np.maximum(r, 0.6 * self.X)
        x6 = (self.X / rc) ** 6
        vdw = float((self.D * (x6 * x6 - 2 * x6)).sum())
        eps = 4.0 * rc if self.diel == "4r" else float(self.diel)
        elec = float((COULOMB * self.qh[:, None] * self.ql[None, :] / (eps * rc)).sum())
        intra = 0.0
        if len(self.fi):
            d = np.linalg.norm(Y[self.fi] - Y[self.fj], axis=1)
            intra = float((np.maximum(0.0, self.thr - d) ** 2).sum()) * 10.0
        out = float(np.sum(np.maximum(0.0, np.abs(p[:3]) - self.box) ** 2)) * 10.0      # keep inside the box
        return {"vdw": vdw, "elec": elec, "intra": intra, "box": out, "total": vdw + elec + intra + out}

    def score(self, p):
        return self.terms(p)["total"]

    # ---------------------------------------------------------------- the GA
    def random_pose(self, rng):
        t = rng.uniform(-self.box, self.box, 3)
        v = rng.normal(size=3)
        v *= rng.uniform(0, math.pi) / (np.linalg.norm(v) or 1.0)
        return np.concatenate([t, v, rng.uniform(-math.pi, math.pi, len(self.rot))])

    def local(self, p, max_iter=200):
        from scipy.optimize import minimize
        r = minimize(self.score, p, method="L-BFGS-B", options={"maxiter": max_iter, "eps": 1e-4})
        return r.x, float(r.fun)

    def run(self, population=40, generations=60, runs=5, seed=None, elite=2, pm=0.2, stall=15):
        rng = np.random.default_rng(seed)
        found = []
        for run in range(runs):
            pop = []
            for _ in range(population):
                x, s = self.local(self.random_pose(rng), 60)
                pop.append((s, x))
            pop.sort(key=lambda t: t[0])
            best, since = pop[0][0], 0
            for g in range(generations):
                new = pop[:elite]
                while len(new) < population:
                    def tour():
                        i, j = rng.integers(len(pop), size=2)
                        return pop[min(i, j)][1]                 # pop is sorted: the lower index wins
                    a, b = tour(), tour()
                    lo, hi = np.minimum(a, b), np.maximum(a, b)
                    w = hi - lo
                    child = rng.uniform(lo - 0.5 * w, hi + 0.5 * w)
                    m = rng.random(self.ndim) < pm
                    scale = np.concatenate([[0.5] * 3, [0.3] * 3, [0.6] * len(self.rot)])
                    child[m] += rng.normal(size=int(m.sum())) * scale[m]
                    x, s = self.local(child, 60)
                    new.append((s, x))
                pop = sorted(new, key=lambda t: t[0])
                if pop[0][0] < best - 1e-3:
                    best, since = pop[0][0], 0
                else:
                    since += 1
                if since >= stall:
                    break
            x, s = self.local(pop[0][1], 500)
            self.log(f"docking run {run + 1}/{runs}: best score {s:.3f} kcal/mol after {g + 1} generations")
            found += [(s, x)] + [(sc, xx) for sc, xx in pop[1:population // 4]]
        return sorted(found, key=lambda t: t[0])

    def heavy(self):
        return np.array([a.GetAtomicNum() > 1 for a in self.lig.GetAtoms()])

    def cluster(self, poses, rmsd=2.0, keep=10):
        hv = self.heavy()
        if not hv.any():
            hv[:] = True
        reps = []
        for s, p in poses:
            Y = self.ligand(p)[hv]
            if all(np.sqrt(((Y - self.ligand(q)[hv]) ** 2).sum(1).mean()) > rmsd for _, q, _ in reps):
                reps.append((s, p, self.terms(p)))
            if len(reps) >= keep:
                break
        return reps


# ------------------------------------------------------------------------------------------------ rescoring
def _xyz(symbols, X, path, comment=""):
    Path(path).write_text(f"{len(symbols)}\n{comment}\n" + "\n".join(
        f"{s} {x:.8f} {y:.8f} {z:.8f}" for s, (x, y, z) in zip(symbols, X)) + "\n")


def qm_energy(path, scf_argv):
    """Energy of the structure in path at the level of scf_argv (a complete catrina-scf step when needed)."""
    from catrina import scf_cli, ts
    sp = scf_cli.build_parser()
    args = sp.parse_args([str(path)] + list(scf_argv))
    surf, mol = ts.surface_for(args, sp, log=lambda s: None)
    try:
        return float(surf.energy(mol.atom_coords().reshape(-1)))
    finally:
        surf.cleanup()


def rescore(dock, reps, scf_argv, outdir, name, top=3, log=None):
    log = log or (lambda s: None)
    hs = [a.GetSymbol() for a in dock.host.GetAtoms()]
    ls = [a.GetSymbol() for a in dock.lig.GetAtoms()]
    qh = sum(a.GetFormalCharge() for a in dock.host.GetAtoms())
    ql = sum(a.GetFormalCharge() for a in dock.lig.GetAtoms())
    work = Path(outdir) / f"{name}_rescore"
    work.mkdir(parents=True, exist_ok=True)
    _xyz(hs, dock.H, work / "host.xyz", f"charge={qh}")
    eh = qm_energy(work / "host.xyz", scf_argv + ["--charge", str(qh)])
    out = []
    for k, (s, p, t) in enumerate(reps[:top]):
        Y = dock.ligand(p)
        _xyz(ls, Y, work / f"ligand{k + 1}.xyz", f"charge={ql}")
        _xyz(hs + ls, np.vstack([dock.H, Y]), work / f"complex{k + 1}.xyz", f"charge={qh + ql}")
        el = qm_energy(work / f"ligand{k + 1}.xyz", scf_argv + ["--charge", str(ql)])
        ec = qm_energy(work / f"complex{k + 1}.xyz", scf_argv + ["--charge", str(qh + ql)])
        de = (ec - eh - el) * KCAL_EH
        rec = {"pose": k + 1, "score": s, "E_complex": ec, "E_host": eh, "E_ligand": el, "interaction_kcal": de}
        log(f"  pose {k + 1}: score {s:8.3f} kcal/mol   quantum interaction energy {de:9.3f} kcal/mol")
        out.append(rec)
    out.sort(key=lambda r: r["interaction_kcal"])
    return out


# ------------------------------------------------------------------------------------------------ CLI
def build_parser():
    import argparse
    p = argparse.ArgumentParser(
        prog="catrina-dock",
        description="Dock a ligand to a host (Lamarckian GA over position, orientation and torsions; UFF + "
                    "Coulomb score) and optionally rescore the best poses at a quantum level: options after '--' "
                    "are catrina-scf options (method, Hamiltonian, basis, ...).")
    p.add_argument("host", help="host or receptor: xyz, mol, sdf, mol2, pdb or smiles:...")
    p.add_argument("ligand", help="ligand: xyz, mol, sdf, mol2, pdb or smiles:...")
    p.add_argument("--center", default=None, help="x,y,z of the box centre (A); default the host centre")
    p.add_argument("--box", type=float, default=None, help="half-size of the box (A); default the host radius "
                                                             "of gyration (at least 2 A)")
    p.add_argument("--population", type=int, default=40)
    p.add_argument("--generations", type=int, default=60)
    p.add_argument("--runs", type=int, default=5, help="independent GA runs")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--cluster-rmsd", type=float, default=2.0)
    p.add_argument("--poses", type=int, default=5, help="distinct poses written")
    p.add_argument("--rescore", type=int, default=0, metavar="K",
                   help="quantum interaction energy of the K best poses (catrina-scf options after '--')")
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
    outdir = Path(a.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    stem = lambda s: "smiles" if str(s).startswith("smiles:") else Path(s).stem
    name = a.name or f"{stem(a.host)}_{stem(a.ligand)}"
    lines = []

    def log(s):
        print(s, flush=True)
        lines.append(s)
    host, lig = load(a.host, "host"), load(a.ligand, "ligand")
    center = [float(v) for v in a.center.split(",")] if a.center else None
    d = Docking(host, lig, center, a.box, log=log)
    log(f"catrina-dock: host {host.GetNumAtoms()} atoms, ligand {lig.GetNumAtoms()} atoms, "
        f"{len(d.rot)} rotatable bonds; box half-size {d.box:.2f} A around "
        f"({d.center[0]:.2f}, {d.center[1]:.2f}, {d.center[2]:.2f})")
    poses = d.run(a.population, a.generations, a.runs, a.seed)
    reps = d.cluster(poses, a.cluster_rmsd, a.poses)
    hs = [x.GetSymbol() for x in host.GetAtoms()]
    ls = [x.GetSymbol() for x in lig.GetAtoms()]
    frames = []
    res = {"host": str(a.host), "ligand": str(a.ligand), "center": d.center.tolist(), "box": d.box,
           "rotatable_bonds": len(d.rot), "score_evaluations": d.evaluations, "poses": []}
    log("distinct poses (score in kcal/mol: UFF van der Waals + Coulomb/4r):")
    for k, (s, p, t) in enumerate(reps):
        Y = d.ligand(p)
        frames.append(np.vstack([d.H, Y]))
        res["poses"].append({"rank": k + 1, "score": s, "terms": t, "ligand_coords": Y.tolist(),
                             "ligand_center": Y.mean(0).tolist()})
        log(f"  pose {k + 1}: {s:9.3f}  (vdW {t['vdw']:8.3f}, Coulomb {t['elec']:8.3f}, intra {t['intra']:.2f})")
    lines_xyz = []
    for k, X in enumerate(frames):
        lines_xyz += [str(len(hs) + len(ls)), f"pose {k + 1} score {reps[k][0]:.4f} kcal/mol"]
        lines_xyz += [f"{s} {x:.6f} {y:.6f} {z:.6f}" for s, (x, y, z) in zip(hs + ls, X)]
    (outdir / f"{name}_dock_poses.xyz").write_text("\n".join(lines_xyz) + "\n")
    if a.rescore:
        log(f"quantum rescoring of the {a.rescore} best poses: {' '.join(scf_argv) or '(catrina-scf defaults)'}")
        res["rescoring"] = rescore(d, reps, scf_argv, outdir, name, top=a.rescore, log=log)
        log(f"best pose by the quantum interaction energy: pose {res['rescoring'][0]['pose']} "
            f"({res['rescoring'][0]['interaction_kcal']:.3f} kcal/mol; no counterpoise correction)")
    (outdir / f"{name}_dock.json").write_text(json.dumps(res, indent=1))
    (outdir / f"{name}_dock.log").write_text("\n".join(lines) + "\n")
    log(f"written {name}_dock_poses.xyz (host + ligand, one frame per pose), {name}_dock.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
