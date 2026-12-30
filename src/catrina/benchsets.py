"""catrina-benchsets: GMTKN55 / W4-11 / MGCDB84 subsets from ACCDB (Morgante & Peverati, J. Comput. Chem. 40, 839
(2019); github.com/peverati/ACCDB, GPL-3.0) run with CATRINA, with the statistics against the reference values.

ACCDB is not shipped with CATRINA (its licence is GPL-3.0, CATRINA's is BSD-3): ``catrina-benchsets fetch``
clones it into a folder of the user (default ~/.local/share/catrina/accdb), and every run records the ACCDB commit.

    catrina-benchsets fetch
    catrina-benchsets list GMTKN55
    catrina-benchsets run GMTKN55 W4-11 --method rks --xc pbe0 --dispersion d3bj --basis def2-tzvp [--max 20]

Each reaction of a subset is a list of (coefficient, species) and a reference energy in Eh; the species energies
are single points at the ACCDB geometries (charge and multiplicity from the second line of each .xyz; open
shells unrestricted). The result: MD, MAD, RMSD and the largest deviations (kcal/mol), and every energy, in JSON.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import time
from pathlib import Path

HARTREE_KCAL = 627.509474
DEFAULT_DIR = Path(os.environ.get("CATRINA_ACCDB", Path.home() / ".local" / "share" / "catrina" / "accdb"))
URL = "https://github.com/peverati/ACCDB.git"


def fetch(dest=DEFAULT_DIR):
    dest = Path(dest)
    if (dest / ".git").exists():
        subprocess.run(["git", "-C", str(dest), "pull", "-q"], check=False)
    else:
        dest.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "-q", "--depth", "1", URL, str(dest)], check=True)
    return commit(dest)


def commit(dest=DEFAULT_DIR):
    r = subprocess.run(["git", "-C", str(dest), "rev-parse", "HEAD"], capture_output=True, text=True)
    return r.stdout.strip() or "unknown"


def _db_dir(root, database):
    root = Path(root) / "Databases"
    for p in root.rglob("DatasetEval.csv"):
        if p.parent.name.upper() == database.upper():
            return p.parent
    raise SystemExit(f"database {database} not found under {root}")


def reactions(root, database, subset):
    """[(name, [(coef, species)], ref_Eh)] of one subset (prefix of the reaction names)."""
    out = []
    for line in (_db_dir(root, database) / "DatasetEval.csv").read_text().splitlines():
        f = [x.strip() for x in line.split(",") if x.strip()]
        if not f or not f[0].startswith(subset + "_"):
            continue
        terms = [(float(f[i]), f[i + 1]) for i in range(1, len(f) - 1, 2)]
        out.append((f[0], terms, float(f[-1])))
    if not out:
        raise SystemExit(f"no reactions of subset {subset} in {database}")
    return out


def geometry(root, species):
    """Path of the .xyz of a species. ACCDB has numbered files <n>_<name>_<subset>.xyz (Angstrom) and, for many
    subsets, <subset>_<name>.xyz; the latter are in bohr for W4-11 (B2H6: B-B 1.6609 against 0.8789 x 2 in the
    numbered file) but in Angstrom for W4-17 and S66, so the numbered file is used whenever it exists."""
    g = Path(root) / "Geometries"
    sub, _, name = species.partition("_")
    hits = sorted(p for p in g.glob(f"*_{name}_{sub}.xyz") if p.name.split("_")[0].isdigit())
    if hits:
        return hits[0]
    cand = g / f"{species}.xyz"
    if cand.exists():
        return cand
    raise SystemExit(f"geometry of {species} not found")


def read_xyz(path):
    lines = Path(path).read_text().splitlines()
    n = int(lines[0].split()[0])
    q, m = (int(x) for x in lines[1].split()[:2])
    atoms = [(l.split()[0].capitalize(), tuple(float(x) for x in l.split()[1:4])) for l in lines[2:2 + n]]
    if not Path(path).name.split("_")[0].isdigit() and n > 1:
        import numpy as np
        X = np.array([a[1] for a in atoms])
        d = np.linalg.norm(X[:, None] - X[None], axis=2)[np.triu_indices(n, 1)].min()
        if any(a[0] == "H" for a in atoms) and d > 1.35:  # no X-H bond above 1.35 A in these sets: bohr
            atoms = [(a, tuple(x * 0.529177210903 for x in c)) for a, c in atoms]
    return atoms, q, m


def energy(atoms, charge, mult, method, xc, basis, dispersion=None):
    from pyscf import dft, gto, scf
    mol = gto.M(atom=atoms, basis=basis, charge=charge, spin=mult - 1, verbose=0)
    if method in ("rhf", "hf"):
        mf = (scf.UHF if mult > 1 else scf.RHF)(mol)
    else:
        mf = (dft.UKS if mult > 1 else dft.RKS)(mol)
        mf.xc = xc
        mf.grids.level = 4
    mf.conv_tol = 1e-9
    mf.max_cycle = 200
    mf.kernel()
    if not mf.converged:
        mf = mf.newton()
        mf.kernel()
    e = float(mf.e_tot)
    if dispersion:
        from pyscf.dispersion import dftd3, dftd4
        if dispersion == "d4":
            e += float(dftd4.DFTD4Dispersion(mol, xc=xc).get_dispersion()["energy"])
        else:
            e += float(dftd3.DFTD3Dispersion(mol, xc=xc, version=dispersion).get_dispersion()["energy"])
    return e, bool(mf.converged)


def run(root, database, subset, method="rks", xc="pbe0", basis="def2-tzvp", dispersion=None, nmax=None,
        out=None, log=print):
    rx = reactions(root, database, subset)
    if nmax:
        rx = rx[:nmax]
    species = sorted({s for _, t, _ in rx for _, s in t})
    cache = {}
    if out and Path(out).exists():
        cache = json.loads(Path(out).read_text()).get("species", {})
    t0 = time.time()
    for k, sp in enumerate(species):
        if sp in cache:
            continue
        atoms, q, m = read_xyz(geometry(root, sp))
        e, ok = energy(atoms, q, m, method, xc, basis, dispersion)
        cache[sp] = {"e": e, "converged": ok, "charge": q, "multiplicity": m}
        log(f"  [{k + 1}/{len(species)}] {sp:30s} {e:18.10f}  {'' if ok else 'NOT CONVERGED'}")
        if out:
            Path(out).write_text(json.dumps({"species": cache}, indent=1))
    rows = []
    for name, terms, ref in rx:
        val = sum(c * cache[s]["e"] for c, s in terms)
        ok = all(cache[s]["converged"] for _, s in terms)
        rows.append({"reaction": name, "calc_kcal": val * HARTREE_KCAL, "ref_kcal": ref * HARTREE_KCAL,
                     "dev_kcal": (val - ref) * HARTREE_KCAL, "converged": ok})
    good = [r for r in rows if r["converged"]]
    d = [r["dev_kcal"] for r in good]
    stats = {"n": len(d), "MD": sum(d) / len(d), "MAD": sum(abs(x) for x in d) / len(d),
             "RMSD": math.sqrt(sum(x * x for x in d) / len(d)), "max_abs": max(abs(x) for x in d),
             "unconverged_excluded": len(rows) - len(good)}
    res = {"database": database, "subset": subset, "method": method, "xc": xc, "basis": basis,
           "dispersion": dispersion, "accdb_commit": commit(root), "statistics_kcal": stats, "reactions": rows,
           "species": cache, "seconds": time.time() - t0}
    if out:
        Path(out).write_text(json.dumps(res, indent=1))
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(prog="catrina-benchsets", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch")
    f.add_argument("--dir", default=str(DEFAULT_DIR))
    ls = sub.add_parser("list")
    ls.add_argument("database")
    ls.add_argument("--dir", default=str(DEFAULT_DIR))
    r = sub.add_parser("run")
    r.add_argument("database")
    r.add_argument("subset")
    r.add_argument("--dir", default=str(DEFAULT_DIR))
    r.add_argument("--method", default="rks", choices=("rks", "rhf"))
    r.add_argument("--xc", default="pbe0")
    r.add_argument("--basis", default="def2-tzvp")
    r.add_argument("--dispersion", default=None, help="d3bj, d3zero or d4 (pyscf-dispersion)")
    r.add_argument("--max", type=int, default=None, help="only the first N reactions")
    r.add_argument("--json", default="")
    a = ap.parse_args(argv)
    if a.cmd == "fetch":
        c = fetch(a.dir)
        print(f"ACCDB (GPL-3.0, Morgante & Peverati 2019) in {a.dir}, commit {c}")
        return 0
    if a.cmd == "list":
        subs = sorted({line.split(",")[0].rsplit("_", 1)[0]
                       for line in (_db_dir(a.dir, a.database) / "DatasetEval.csv").read_text().splitlines()
                       if line.strip()})
        print("\n".join(subs))
        return 0
    out = a.json or f"{a.database}_{a.subset}_{a.xc if a.method == 'rks' else a.method}_{a.basis}.json"
    res = run(a.dir, a.database, a.subset, a.method, a.xc, a.basis, a.dispersion, a.max, out)
    s = res["statistics_kcal"]
    print(f"{a.database}/{a.subset}: {s['n']} reactions, MD {s['MD']:+.2f}, MAD {s['MAD']:.2f}, RMSD {s['RMSD']:.2f}, "
          f"max |dev| {s['max_abs']:.2f} kcal/mol  ({res['accdb_commit'][:8]}) -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
