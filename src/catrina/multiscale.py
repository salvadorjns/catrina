"""Multiscale models: ONIOM, electrostatic-embedding QM/MM with TIP3P water, and classical TIP3P dynamics.

ONIOM2 (Svensson, Humbel, Froese, Matsubara, Sieber & Morokuma, J. Phys. Chem. 100, 19357 (1996); Chung et al.,
Chem. Rev. 115, 5678 (2015)) is subtractive:  E = E_high(model) + E_low(real) - E_low(model). Bonds cut by the
model are capped with hydrogen link atoms placed on the cut bond at R_link = R_model + g (R_real - R_model),
g = (r_model-H) / (r_model-real) from standard bond lengths. When the two levels are the same method the ONIOM
energy is the low-level energy of the real system exactly - the first check.

QM/MM (electrostatic embedding; Warshel & Levitt, J. Mol. Biol. 103, 227 (1976); Senn & Thiel, Angew. Chem. Int.
Ed. 48, 1198 (2009)): the QM Hamiltonian contains the MM point charges (PySCF qmmm), QM-MM van der Waals is
Lennard-Jones between oxygens with the TIP3P parameters, MM-MM is TIP3P. Energies, and forces by finite
differences checked against PySCF's analytic QM-in-charges gradients.

Classical dynamics: rigid TIP3P water (Jorgensen, Chandrasekhar, Madura, Impey & Klein, J. Chem. Phys. 79, 926
(1983)) through ASE, RATTLE-constrained velocity Verlet or Langevin, with the O-O radial distribution function."""
from __future__ import annotations

import numpy as np

KCAL = 627.509474
ANG = 0.529177210903

# TIP3P (Jorgensen et al. 1983)
TIP3P_Q = {"O": -0.834, "H": 0.417}
TIP3P_EPS_KCAL = 0.1521
TIP3P_SIGMA_A = 3.15061


# ---------------------------------------------------------------------------------------------------- ONIOM
STD_BOND = {("C", "H"): 1.09, ("C", "C"): 1.54, ("C", "N"): 1.47, ("C", "O"): 1.43, ("N", "H"): 1.01,
            ("O", "H"): 0.96, ("Si", "H"): 1.48, ("Si", "O"): 1.63, ("C", "Si"): 1.87}


def _bond(a, b):
    return STD_BOND.get((a, b)) or STD_BOND.get((b, a))


def oniom_model(atoms, model, cuts):
    """atoms: list of (symbol, xyz in A); model: indices in the model system; cuts: list of (i_model, j_real)
    bonds cut by the model. Returns the model-system atom list with H link atoms."""
    bad = [i + 1 for i in list(model) + [k for c in cuts for k in c] if not 0 <= i < len(atoms)]
    if bad:
        raise SystemExit(f"ONIOM: atom numbers {sorted(set(bad))} are outside 1..{len(atoms)} of this structure")
    out = [atoms[i] for i in model]
    for i, j in cuts:
        si, xi = atoms[i]
        sj, xj = atoms[j]
        g = _bond(si, "H") / _bond(si, sj)
        out.append(("H", tuple(np.asarray(xi) + g * (np.asarray(xj) - np.asarray(xi)))))
    return out


def oniom2(atoms, model, cuts, high, low, charge_model=0, spin_model=0, charge=0, spin=0):
    """ONIOM2 energy. high/low: callables (atom list, charge, spin) -> energy (Eh)."""
    m = oniom_model(atoms, model, cuts)
    e_hm = high(m, charge_model, spin_model)
    e_lm = low(m, charge_model, spin_model)
    e_lr = low(atoms, charge, spin)
    return {"e_oniom": e_hm + e_lr - e_lm, "e_high_model": e_hm, "e_low_model": e_lm, "e_low_real": e_lr,
            "model_atoms": m}


def pyscf_level(method="rhf", basis="sto-3g", xc="pbe"):
    """A level for ONIOM: 'rhf', 'rks', 'mp2' or 'ccsd(t)' with a basis."""
    from pyscf import cc, dft, gto, mp, scf

    def run(atoms, charge, spin):
        mol = gto.M(atom=[[s, x] for s, x in atoms], basis=basis, charge=charge, spin=spin, verbose=0)
        if method == "rks":
            mf = dft.RKS(mol)
            mf.xc = xc
            return float(mf.run(conv_tol=1e-10).e_tot)
        mf = scf.RHF(mol).run(conv_tol=1e-10) if spin == 0 else scf.UHF(mol).run(conv_tol=1e-10)
        if method == "rhf":
            return float(mf.e_tot)
        if method == "mp2":
            return float(mp.MP2(mf).run().e_tot)
        if method in ("ccsd", "ccsd(t)"):
            c = cc.CCSD(mf).run()
            return float(c.e_tot + (c.ccsd_t() if method == "ccsd(t)" else 0.0))
        raise ValueError(method)
    run.label = f"{method}/{basis}"
    return run


# ---------------------------------------------------------------------------------------------------- QM/MM
def lj(r_bohr, eps_kcal=TIP3P_EPS_KCAL, sigma_a=TIP3P_SIGMA_A):
    s = sigma_a / ANG
    x = (s / r_bohr) ** 6
    return 4 * eps_kcal / KCAL * (x * x - x)


class QMMMWater:
    """QM atoms (list of (symbol, xyz bohr)) embedded in TIP3P waters (array (n, 3, 3) bohr, O H H)."""

    def __init__(self, qm_symbols, method="rhf", basis="6-31g*", xc="pbe0", charge=0, spin=0):
        self.sym = list(qm_symbols)
        self.method, self.basis, self.xc, self.charge, self.spin = method, basis, xc, charge, spin
        self._dm = None

    def _mf(self, Xqm, mm):
        from pyscf import dft, gto, qmmm, scf
        mol = gto.M(atom=[[s, x] for s, x in zip(self.sym, Xqm)], unit="Bohr", basis=self.basis,
                    charge=self.charge, spin=self.spin, verbose=0)
        mf = scf.RHF(mol) if self.method == "rhf" else dft.RKS(mol, xc=self.xc)
        coords = mm.reshape(-1, 3)
        q = np.tile([TIP3P_Q["O"], TIP3P_Q["H"], TIP3P_Q["H"]], len(mm))
        mf = qmmm.mm_charge(mf, coords, q, unit="Bohr")
        mf.conv_tol = 1e-11
        mf.conv_tol_grad = 1e-8
        return mf, coords, q

    def energy(self, Xqm, mm):
        Xqm = np.asarray(Xqm, float).reshape(-1, 3)
        mm = np.asarray(mm, float).reshape(-1, 3, 3)
        mf, coords, q = self._mf(Xqm, mm)
        e_qm = float(mf.kernel(dm0=self._dm))       # includes electrons-charges and nuclei-charges
        self._dm = mf.make_rdm1()
        e_vdw = sum(lj(np.linalg.norm(Xqm[i] - w[0])) for i, s in enumerate(self.sym) if s == "O" for w in mm)
        e_mm = tip3p_energy(mm)
        return {"e_total": e_qm + e_vdw + e_mm, "e_qm_embedded": e_qm, "e_vdw": float(e_vdw), "e_mm": e_mm,
                "mf": mf}

    def qm_gradient(self, Xqm, mm):
        """Analytic gradient on the QM atoms (PySCF QM-in-charges gradient) plus the LJ term."""
        Xqm = np.asarray(Xqm, float).reshape(-1, 3)
        mm = np.asarray(mm, float).reshape(-1, 3, 3)
        r = self.energy(Xqm, mm)
        g = np.asarray(r["mf"].nuc_grad_method().kernel())
        s = TIP3P_SIGMA_A / ANG
        e = TIP3P_EPS_KCAL / KCAL
        for i, sy in enumerate(self.sym):
            if sy != "O":
                continue
            for w in mm:
                v = Xqm[i] - w[0]
                d = np.linalg.norm(v)
                dEdr = 4 * e * (-12 * s ** 12 / d ** 13 + 6 * s ** 6 / d ** 7)
                g[i] += dEdr * v / d
        return g


def tip3p_energy(mm):
    """TIP3P interaction energy (Eh) of rigid waters (n, 3, 3) in bohr, no cutoff, no periodicity."""
    mm = np.asarray(mm, float).reshape(-1, 3, 3)
    q = np.array([TIP3P_Q["O"], TIP3P_Q["H"], TIP3P_Q["H"]])
    e = 0.0
    for a in range(len(mm)):
        for b in range(a + 1, len(mm)):
            d = np.linalg.norm(mm[a][:, None] - mm[b][None], axis=-1)
            e += float(np.sum(np.outer(q, q) / d)) + lj(d[0, 0])
    return e


# --------------------------------------------------------------------------------------------- classical MD
def water_box(n_side=3, density=0.997, seed=0):
    """n_side^3 TIP3P waters on a cubic lattice at the given density (g/cm^3), random orientations (ASE Atoms)."""
    from ase import Atoms
    from ase.calculators.tip3p import angleHOH, rOH
    from scipy.spatial.transform import Rotation
    n = n_side ** 3
    L = (n * 18.01528 / 6.02214076e23 / density) ** (1 / 3) * 1e8
    a = L / n_side
    th = np.radians(angleHOH) / 2
    mol = np.array([[0, 0, 0], [rOH * np.sin(th), 0, rOH * np.cos(th)], [-rOH * np.sin(th), 0, rOH * np.cos(th)]])
    rng = np.random.default_rng(seed)
    pos = []
    for i in range(n_side):
        for j in range(n_side):
            for k in range(n_side):
                R = Rotation.random(random_state=int(rng.integers(1 << 30))).as_matrix()
                pos += list(mol @ R.T + a * (np.array([i, j, k]) + 0.5))
    return Atoms("OH2" * n, positions=pos, cell=[L] * 3, pbc=True)


def _shake(r, r_old, m, d0, tol=1e-12, max_iter=500):
    """Vectorized SHAKE on (n, 3, 3) positions: bonds (0,1), (0,2), (1,2) of every molecule to lengths d0."""
    bonds = ((0, 1), (0, 2), (1, 2))
    for it in range(max_iter):
        worst = 0.0
        for k, (a, b) in enumerate(bonds):
            rab = r[:, a] - r[:, b]
            diff = (rab ** 2).sum(-1) - d0[k] ** 2
            worst = max(worst, float(np.max(np.abs(diff))))
            sab = r_old[:, a] - r_old[:, b]
            g = diff / (2 * (1 / m[a] + 1 / m[b]) * (rab * sab).sum(-1))
            r[:, a] -= (g / m[a])[:, None] * sab
            r[:, b] += (g / m[b])[:, None] * sab
        if worst < tol:
            return r
    raise RuntimeError("SHAKE did not converge")


def _rattle_v(r, v, m, tol=1e-12, max_iter=500):
    bonds = ((0, 1), (0, 2), (1, 2))
    for it in range(max_iter):
        worst = 0.0
        for a, b in bonds:
            rab = r[:, a] - r[:, b]
            vab = v[:, a] - v[:, b]
            dot = (rab * vab).sum(-1)
            worst = max(worst, float(np.max(np.abs(dot))))
            k = dot / ((1 / m[a] + 1 / m[b]) * (rab ** 2).sum(-1))
            v[:, a] -= (k / m[a])[:, None] * rab
            v[:, b] += (k / m[b])[:, None] * rab
        if worst < tol:
            return v
    raise RuntimeError("RATTLE did not converge")


def tip3p_md(atoms, temperature=300.0, dt_fs=1.0, steps=2000, ensemble="csvr", tau_fs=100.0, seed=1,
             record_every=10, log=None):
    """Rigid TIP3P MD: velocity Verlet with RATTLE (Andersen, J. Comput. Phys. 52, 24 (1983)), vectorized over
    molecules; NVE, or NVT with the stochastic velocity-rescaling thermostat (Bussi, Donadio & Parrinello,
    J. Chem. Phys. 126, 014101 (2007)), which leaves the velocity constraints intact. Forces: ASE's TIP3P
    (minimum image, cutoff half the box). Returns time series and frames (A)."""
    from ase import units
    from ase.calculators.tip3p import TIP3P, angleHOH, rOH
    n = len(atoms) // 3
    at = atoms.copy()
    at.calc = TIP3P(rc=min(at.cell.lengths()) / 2 - 0.5)
    m = np.array([15.999, 1.008, 1.008])
    d0 = np.array([rOH, rOH, 2 * rOH * np.sin(np.radians(angleHOH) / 2)])
    rng = np.random.default_rng(seed)
    kT = units.kB * temperature
    r = at.get_positions().reshape(n, 3, 3)
    r = _shake(r.copy(), r.copy(), m, d0)
    v = rng.normal(size=(n, 3, 3)) * np.sqrt(kT / m)[None, :, None]
    v -= (v * m[None, :, None]).sum((0, 1)) / (n * m.sum())
    v = _rattle_v(r, v, m)
    ndf = 6 * n - 3
    dt = dt_fs * units.fs

    def forces(r):
        at.set_positions(r.reshape(-1, 3))
        return at.get_forces().reshape(n, 3, 3), at.get_potential_energy()

    def ekin(v):
        return 0.5 * float((m[None, :, None] * v * v).sum())

    def csvr(v):
        K = ekin(v)
        Kt = 0.5 * ndf * kT
        c = np.exp(-dt_fs / tau_fs)
        R1 = rng.normal()
        S = rng.chisquare(ndf - 1)
        K2 = K * c + Kt / ndf * (1 - c) * (R1 * R1 + S) + 2 * R1 * np.sqrt(c * (1 - c) * Kt * K / ndf)
        return v * np.sqrt(K2 / K)
    if ensemble == "csvr":
        v *= np.sqrt(0.5 * ndf * kT / ekin(v))
    F, ep = forces(r)
    rec = {"t_fs": [], "e_total_ev": [], "e_pot_ev": [], "temperature": [], "frames": [], "e_thermostat_ev": []}
    e_bath = 0.0
    for step in range(steps + 1):
        if step % record_every == 0:
            ek = ekin(v)
            rec["t_fs"].append(step * dt_fs)
            rec["e_total_ev"].append(ek + ep)
            rec["e_pot_ev"].append(ep)
            rec["temperature"].append(2 * ek / (ndf * units.kB))
            rec["frames"].append(r.reshape(-1, 3).copy())
            rec["e_thermostat_ev"].append(e_bath)
        if step == steps:
            break
        vh = v + 0.5 * dt * F / m[None, :, None]
        rn = r + dt * vh
        rn = _shake(rn, r, m, d0)
        vh = (rn - r) / dt
        r = rn
        F, ep = forces(r)
        v = _rattle_v(r, vh + 0.5 * dt * F / m[None, :, None], m)
        if ensemble == "csvr":
            k0 = ekin(v)
            v = csvr(v)
            e_bath += k0 - ekin(v)
    rec["cell"] = at.cell.lengths().tolist()
    rec["constraint_error"] = float(max(abs(np.linalg.norm(r[:, a] - r[:, b], axis=-1) - d0[k]).max()
                                        for k, (a, b) in enumerate(((0, 1), (0, 2), (1, 2)))))
    rec["final_positions"] = r.reshape(-1, 3)
    rec["final_velocities"] = v.reshape(-1, 3)
    return rec


def g_oo(frames, L, rmax=None, nbins=120):
    """O-O radial distribution function from frames (positions, A) in a cubic box of side L (minimum image)."""
    rmax = rmax or L / 2
    edges = np.linspace(0, rmax, nbins + 1)
    h = np.zeros(nbins)
    for X in frames:
        O = X[0::3]
        d = O[:, None] - O[None]
        d -= L * np.round(d / L)
        r = np.linalg.norm(d, axis=-1)[np.triu_indices(len(O), 1)]
        h += np.histogram(r, edges)[0]
    nO = len(frames[0]) // 3
    rho = nO / L ** 3
    shell = 4 / 3 * np.pi * (edges[1:] ** 3 - edges[:-1] ** 3)
    g = 2 * h / (len(frames) * nO * rho * shell)
    return 0.5 * (edges[1:] + edges[:-1]), g


def _read_xyz(path):
    lines = open(path).read().split("\n")
    n = int(lines[0].split()[0])
    out = []
    for l in lines[2:2 + n]:
        p = l.split()
        out.append((p[0], tuple(float(x) for x in p[1:4])))
    return out


def main(argv=None):
    """catrina-multiscale oniom|qmmm|md: ONIOM2 energies with link atoms, QM/MM of a QM fragment in TIP3P water,
    rigid TIP3P dynamics of a water box with its O-O radial distribution."""
    import argparse
    import json
    from pathlib import Path
    ap = argparse.ArgumentParser(prog="catrina-multiscale", description=main.__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    o = sub.add_parser("oniom")
    o.add_argument("structure")
    o.add_argument("--model", required=True, help="1-based atom indices of the model system, e.g. 1,2,4-8")
    o.add_argument("--cuts", default="", help="cut bonds model-real, e.g. 2-3")
    o.add_argument("--high", default="ccsd(t)/cc-pvdz")
    o.add_argument("--low", default="rhf/cc-pvdz")
    q = sub.add_parser("qmmm")
    q.add_argument("structure", help="xyz: the QM atoms first, then TIP3P waters as O H H")
    q.add_argument("--nqm", type=int, required=True)
    q.add_argument("--method", default="rhf", choices=("rhf", "rks"))
    q.add_argument("--basis", default="6-31g*")
    q.add_argument("--xc", default="pbe0")
    q.add_argument("--charge", type=int, default=0)
    f = sub.add_parser("ff", help="MMFF94/UFF: optimized geometry, conformer energy and MD of a molecule")
    f.add_argument("smiles")
    f.add_argument("--field", default="mmff94", choices=("mmff94", "mmff94s", "uff"))
    f.add_argument("--md-steps", type=int, default=0)
    f.add_argument("--temperature", type=float, default=300.0)
    f.add_argument("--dt", type=float, default=0.5)
    m = sub.add_parser("md")
    m.add_argument("--n-side", type=int, default=4, help="n^3 waters")
    m.add_argument("--temperature", type=float, default=300.0)
    m.add_argument("--steps", type=int, default=10000)
    m.add_argument("--dt", type=float, default=1.0, help="fs")
    m.add_argument("--ensemble", default="csvr", choices=("csvr", "nve"))
    for p in (o, q, m, f):
        p.add_argument("--json", default="")
    a = ap.parse_args(argv)

    def idx(spec):
        out = []
        for part in spec.split(","):
            if "-" in part:
                lo, hi = part.split("-")
                out += list(range(int(lo) - 1, int(hi)))
            elif part:
                out.append(int(part) - 1)
        return out
    from catrina import log_beauty as LB
    if a.cmd == "oniom":
        atoms = _read_xyz(a.structure)
        cuts = [tuple(int(x) - 1 for x in c.split("-")) for c in a.cuts.split(",") if c]
        lv = lambda s: pyscf_level(*s.split("/"))
        r = oniom2(atoms, idx(a.model), cuts, lv(a.high), lv(a.low))
        res = {k: v for k, v in r.items() if k != "model_atoms"}
        res["model_atoms"] = [[s, list(map(float, x))] for s, x in r["model_atoms"]]
        print("\n".join(LB.section(f"ONIOM({a.high}:{a.low})")))
        for k in ("e_high_model", "e_low_model", "e_low_real", "e_oniom"):
            print(f"  {k:<14} {res[k]:.10f} Eh")
        name = Path(a.structure).stem + "_oniom"
    elif a.cmd == "ff":
        from rdkit import Chem
        from rdkit.Chem import AllChem
        from scipy.optimize import minimize
        mol = Chem.AddHs(Chem.MolFromSmiles(a.smiles))
        AllChem.EmbedMolecule(mol, randomSeed=1)
        surf = ForceFieldSurface(mol, a.field)
        r = minimize(surf.energy, mol.GetConformer().GetPositions().ravel() / ANG, jac=surf.gradient, method="BFGS",
                     options={"gtol": 1e-7})
        res = {"field": a.field, "smiles": a.smiles, "e_min_kcal": float(r.fun * KCAL),
               "coords_angstrom": (r.x.reshape(-1, 3) * ANG).tolist(), "symbols": surf.symbols}
        print("\n".join(LB.section(f"Force field {a.field.upper()}")))
        print(f"  {a.smiles}: E(min) = {res['e_min_kcal']:.4f} kcal/mol ({r.nit} BFGS steps)")
        if a.md_steps:
            rec = ff_md(surf, r.x, [at.GetMass() for at in mol.GetAtoms()], a.temperature, a.dt, a.md_steps, "csvr")
            res["md"] = {k: v for k, v in rec.items() if k != "final_coords_bohr"}
            print(f"  MD {a.md_steps} steps: <T> = {np.mean(rec['temperature'][len(rec['temperature']) // 5:]):.1f} K")
        name = "ff_" + "".join(ch for ch in a.smiles if ch.isalnum())[:20]
    elif a.cmd == "qmmm":
        atoms = _read_xyz(a.structure)
        X = np.array([x for _, x in atoms]) / ANG
        qm = QMMMWater([s for s, _ in atoms[:a.nqm]], a.method, a.basis, a.xc, a.charge)
        mm = X[a.nqm:].reshape(-1, 3, 3)
        r = qm.energy(X[:a.nqm], mm)
        g = qm.qm_gradient(X[:a.nqm], mm)
        res = {k: v for k, v in r.items() if k != "mf"}
        res["qm_gradient"] = g.tolist()
        print("\n".join(LB.section("QM/MM (electrostatic embedding, TIP3P)")))
        for k in ("e_qm_embedded", "e_vdw", "e_mm", "e_total"):
            print(f"  {k:<14} {res[k]:.10f} Eh")
        name = Path(a.structure).stem + "_qmmm"
    else:
        box = water_box(a.n_side)
        rec = tip3p_md(box, a.temperature, a.dt, a.steps, a.ensemble, record_every=20)
        k0 = len(rec["frames"]) // 3
        r, g = g_oo(rec["frames"][k0:], rec["cell"][0], nbins=150)
        res = {"waters": len(box) // 3, "box_A": rec["cell"][0], "mean_temperature": float(np.mean(rec["temperature"][k0:])),
               "g_oo_peak_A": float(r[np.argmax(g)]), "g_oo_peak_height": float(g.max()),
               "constraint_error_A": rec["constraint_error"], "r": r.tolist(), "g_oo": g.tolist(),
               "t_fs": rec["t_fs"], "e_total_ev": rec["e_total_ev"], "temperature": rec["temperature"]}
        print("\n".join(LB.section("Rigid TIP3P water")))
        print(f"  {res['waters']} waters, box {res['box_A']:.3f} A, <T> = {res['mean_temperature']:.1f} K, "
              f"g_OO peak {res['g_oo_peak_A']:.3f} A (height {res['g_oo_peak_height']:.2f})")
        name = "tip3p_md"
    p = Path(a.json) if a.json else Path(name + ".json")
    p.write_text(json.dumps(res, default=float))
    print(f"written: {p}")
    return 0



# ------------------------------------------------------------------------------------ general force fields
class ForceFieldSurface:
    """MMFF94 / MMFF94s or UFF energies and analytic gradients of any organic molecule (RDKit's implementations,
    validated by RDKit against the MMFF94 validation suite of Halgren, J. Comput. Chem. 17, 490 (1996)).
    Coordinates in bohr, energies in Eh, like the quantum surfaces of catrina.ts."""

    def __init__(self, rdmol, field="mmff94"):
        from rdkit.Chem import AllChem
        self.mol = rdmol
        self.field = field.lower()
        if self.field.startswith("mmff"):
            props = AllChem.MMFFGetMoleculeProperties(rdmol, mmffVariant="MMFF94s" if self.field == "mmff94s" else "MMFF94")
            if props is None:
                raise ValueError("MMFF94 parameters are missing for this molecule")
            self.ff = AllChem.MMFFGetMoleculeForceField(rdmol, props, nonBondedThresh=100.0)
        elif self.field == "uff":
            self.ff = AllChem.UFFGetMoleculeForceField(rdmol)
        else:
            raise ValueError("field: mmff94, mmff94s or uff")
        n = rdmol.GetNumAtoms()
        self.active = list(range(3 * n))
        self.symbols = [a.GetSymbol() for a in rdmol.GetAtoms()]
        self.calls = 0
        self.log = lambda s: None

    def energy(self, x):
        self.calls += 1
        return self.ff.CalcEnergy(list(np.asarray(x, float).ravel() * ANG)) / KCAL

    def gradient(self, x):
        pos = list(np.asarray(x, float).ravel() * ANG)
        # RDKit's CalcGrad(pos) can return the gradient of the positions of the previous CalcEnergy call (found
        # by the energy-conservation test): set the positions with CalcEnergy first
        self.ff.CalcEnergy(pos)
        g = np.array(self.ff.CalcGrad(pos))                                            # kcal/mol/A
        return g * ANG / KCAL


def ff_md(surface, x0_bohr, masses_u, temperature=300.0, dt_fs=0.5, steps=4000, ensemble="nve", tau_fs=100.0,
          seed=1, record_every=10):
    """Velocity-Verlet MD (NVE, or stochastic velocity rescaling) on any surface with energy/gradient in bohr/Eh."""
    AMU = 1822.888486209
    FS = 41.341373335
    rng = np.random.default_rng(seed)
    m = np.repeat(np.asarray(masses_u, float) * AMU, 3)
    kB = 3.166811563e-6
    x = np.asarray(x0_bohr, float).ravel().copy()
    v = rng.normal(size=x.size) * np.sqrt(kB * temperature / m)
    P = (m * v).reshape(-1, 3).sum(0) / m.reshape(-1, 3)[:, 0].sum()
    v = (v.reshape(-1, 3) - P).ravel()
    ndf = x.size - 3
    dt = dt_fs * FS
    g = surface.gradient(x)
    e = surface.energy(x)
    rec = {"t_fs": [], "e_total": [], "e_pot": [], "temperature": [], "e_thermostat": []}
    bath = 0.0
    for step in range(steps + 1):
        if step % record_every == 0:
            ek = 0.5 * float(np.sum(m * v * v))
            rec["t_fs"].append(step * dt_fs)
            rec["e_total"].append(ek + e)
            rec["e_pot"].append(e)
            rec["temperature"].append(2 * ek / (ndf * kB))
            rec["e_thermostat"].append(bath)
        if step == steps:
            break
        v -= 0.5 * dt * g / m
        x += dt * v
        g = surface.gradient(x)
        e = surface.energy(x)
        v -= 0.5 * dt * g / m
        if ensemble == "csvr":
            K = 0.5 * float(np.sum(m * v * v))
            Kt = 0.5 * ndf * kB * temperature
            c = np.exp(-dt_fs / tau_fs)
            R1 = rng.normal()
            S = rng.chisquare(ndf - 1)
            K2 = K * c + Kt / ndf * (1 - c) * (R1 * R1 + S) + 2 * R1 * np.sqrt(c * (1 - c) * Kt * K / ndf)
            v *= np.sqrt(K2 / K)
            bath += K - K2
    rec["final_coords_bohr"] = x.reshape(-1, 3)
    return rec


if __name__ == "__main__":
    raise SystemExit(main())
