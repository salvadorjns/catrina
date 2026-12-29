"""ONIOM, QM/MM electrostatic embedding and rigid TIP3P dynamics."""
import numpy as np
import pytest

pytest.importorskip("pyscf")

W = [("O", (0, 0, 0)), ("H", (0.757, 0.587, 0)), ("H", (-0.757, 0.587, 0)), ("O", (0, -2.9, 0)), ("H", (0, -1.95, 0)),
     ("H", (0.9, -3.2, 0))]
PROPANE = [("C", (0, 0, 0)), ("C", (1.53, 0, 0)), ("C", (2.04, 1.44, 0)), ("H", (-0.39, -1.02, 0)),
           ("H", (-0.39, 0.51, 0.88)), ("H", (-0.39, 0.51, -0.88)), ("H", (1.9, -0.53, 0.88)),
           ("H", (1.9, -0.53, -0.88)), ("H", (3.13, 1.44, 0)), ("H", (1.67, 1.97, 0.88)), ("H", (1.67, 1.97, -0.88))]


def test_oniom_link_atoms_and_limits():
    from catrina import multiscale as MS
    hf, mp2 = MS.pyscf_level("rhf", "6-31g*"), MS.pyscf_level("mp2", "6-31g*")
    r = MS.oniom2(PROPANE, [0, 1, 3, 4, 5, 6, 7], [(1, 2)], hf, hf)
    assert r["e_oniom"] == pytest.approx(r["e_low_real"], abs=1e-10)
    link = np.array(r["model_atoms"][-1][1])
    rcc = np.linalg.norm(np.subtract(PROPANE[2][1], PROPANE[1][1]))
    assert np.linalg.norm(link - np.array(PROPANE[1][1])) == pytest.approx(1.09 / 1.54 * rcc, abs=1e-10)  # g-factor
    o = MS.oniom2(PROPANE, [0, 1, 3, 4, 5, 6, 7], [(1, 2)], mp2, hf)["e_oniom"]
    e_mp2, e_hf = mp2(PROPANE, 0, 0), hf(PROPANE, 0, 0)
    assert e_mp2 < o < e_hf                                  # ONIOM recovers part of the correlation energy


def test_tip3p_and_qmmm_forces():
    from ase import Atoms
    from ase.calculators.tip3p import TIP3P
    from catrina import multiscale as MS
    X = np.array([a[1] for a in W]).reshape(2, 3, 3) / MS.ANG
    dim = Atoms("OH2OH2", positions=[a[1] for a in W])
    dim.calc = TIP3P(rc=50)
    assert MS.tip3p_energy(X) * 27.211386245988 == pytest.approx(dim.get_potential_energy(), abs=1e-8)
    q = MS.QMMMWater(["O", "H", "H"], "rhf", "6-31g*")
    g = q.qm_gradient(X[0], X[1:]).ravel()
    for k in (0, 1, 4):
        d = np.zeros(9)
        d[k] = 1e-3
        fd = (q.energy(X[0].ravel() + d, X[1:])["e_total"] - q.energy(X[0].ravel() - d, X[1:])["e_total"]) / 2e-3
        assert g[k] == pytest.approx(fd, abs=2e-6)


def test_rigid_tip3p_dynamics():
    """64 TIP3P waters: constraints to 1e-12 A, NVE energy conserved, CSVR at 300 K, first g_OO peak at
    2.7-2.85 A (TIP3P: 2.77 A, Jorgensen et al. 1983)."""
    from catrina import multiscale as MS
    box = MS.water_box(4)
    rec = MS.tip3p_md(box, 300, 1.0, 5000, "csvr", record_every=20)
    assert rec["constraint_error"] < 1e-10
    T = np.array(rec["temperature"][50:])
    assert abs(T.mean() - 300) < 15
    r, g = MS.g_oo(rec["frames"][75:], rec["cell"][0], nbins=150)
    assert 2.65 < r[np.argmax(g)] < 2.85 and 2.2 < g.max() < 3.5
    box.set_positions(rec["final_positions"])
    nve = MS.tip3p_md(box, 300, 1.0, 1000, "nve")
    E = np.array(nve["e_total_ev"])
    assert abs(E[-1] - E[0]) < 5e-3 and E.std() < 2e-3


def test_mmff_surface_and_dynamics():
    """MMFF94 through RDKit: gradient = finite differences after an energy call elsewhere (RDKit keeps the last
    positions), n-butane gauche - anti 0.78 kcal/mol (MMFF94: about 0.8; experiment 0.67), NVE drift small."""
    from rdkit import Chem
    from rdkit.Chem import AllChem
    from rdkit.Chem import rdMolTransforms as T
    from scipy.optimize import minimize
    from catrina import multiscale as MS
    m = Chem.AddHs(Chem.MolFromSmiles("CCCC"))
    AllChem.EmbedMolecule(m, randomSeed=3)
    AllChem.MMFFOptimizeMolecule(m)
    s = MS.ForceFieldSurface(m)
    x = m.GetConformer().GetPositions().ravel() / MS.ANG + 0.03 * np.random.default_rng(0).normal(size=42)
    s.energy(x + 0.1)
    g = s.gradient(x)
    fd = np.array([(s.energy(x + d) - s.energy(x - d)) / 2e-5 for d in np.eye(42)[:8] * 1e-5])
    assert np.max(np.abs(g[:8] - fd)) < 1e-8

    def opt(phi):
        mm = Chem.Mol(m)
        T.SetDihedralDeg(mm.GetConformer(), 0, 1, 2, 3, phi)
        r = minimize(s.energy, mm.GetConformer().GetPositions().ravel() / MS.ANG, jac=s.gradient, method="BFGS",
                     options={"gtol": 1e-7})
        return r.fun * MS.KCAL
    assert opt(65.0) - opt(180.0) == pytest.approx(0.78, abs=0.05)
    x0 = m.GetConformer().GetPositions().ravel() / MS.ANG
    rec = MS.ff_md(s, x0, [a.GetMass() for a in m.GetAtoms()], 300, 0.5, 4000, "nve")
    E = np.array(rec["e_total"]) * MS.KCAL
    assert abs(E[-1] - E[0]) < 0.1 and E.std() < 0.05
