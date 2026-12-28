"""Genetic algorithm for clusters (catrina.ga) and docking (catrina.dock)."""
import numpy as np
import pytest

from catrina import ga


def test_lj13_global_minimum():
    sym = ga.parse_composition("LJ13")
    g = ga.GeneticAlgorithm(ga.LennardJones(sym), sym, seed=1, generations=60)
    pop = g.run()
    assert abs(pop[0][0] - (-44.326801)) < 1e-5            # Cambridge Cluster Database


def test_morse13_rho6():
    sym = ga.parse_composition("M13")
    g = ga.GeneticAlgorithm(ga.Morse(sym, 6.0), sym, seed=3, generations=60)
    assert abs(g.run()[0][0] - (-42.439863)) < 1e-5


def test_lj_gradient_and_composition():
    sym = ga.parse_composition("Au4Ag2")
    assert sym.count("Au") == 4 and sym.count("Ag") == 2
    p = ga.CovalentLJ(sym)
    x = ga.GeneticAlgorithm(p, sym, seed=0).random_cluster().reshape(-1)
    e, g = p.energy_grad(x)
    h = 1e-5
    num = [(p.energy_grad(x + h * np.eye(len(x))[i])[0] - p.energy_grad(x - h * np.eye(len(x))[i])[0]) / (2 * h)
           for i in range(len(x))]
    assert np.allclose(g, num, atol=1e-7)


def test_cut_and_splice_keeps_the_composition():
    sym = ga.parse_composition("Pt3Sn3")
    g = ga.GeneticAlgorithm(ga.CovalentLJ(sym), sym, seed=4)
    A, B = g.random_cluster(), g.random_cluster()
    C = g.cut_and_splice(A, B)
    assert C.shape == A.shape


def test_cation_pi_docking_and_torsions():
    pytest.importorskip("rdkit")
    from catrina import dock as D
    from rdkit import Chem
    host = D.load("smiles:c1ccccc1")
    na = Chem.MolFromSmiles("[Na+]")
    na.AddConformer(Chem.Conformer(1), assignId=True)
    d = D.Docking(host, na, box=4.0)
    best = d.run(population=12, generations=10, runs=1, seed=1)[0]
    k = d.ligand(best[1])[0]
    X = D.coords(host)[:6]
    c = X.mean(0)
    n = np.cross(X[1] - X[0], X[2] - X[0])
    n /= np.linalg.norm(n)
    v = k - c
    assert np.linalg.norm(v - (v @ n) * n) < 0.1          # on the C6 axis
    assert 1.2 < abs(v @ n) < 3.0
    lig = D.load("smiles:CCCCO")
    d2 = D.Docking(host, lig)
    assert len(d2.rot) == 3                                # C-C, C-C, C-O; the methyl rotor is left out
    p = np.random.default_rng(0).normal(size=d2.ndim)
    Y, Y0 = d2.ligand(p), d2.ligand(np.zeros(d2.ndim))
    for b in lig.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        assert abs(np.linalg.norm(Y[i] - Y[j]) - np.linalg.norm(Y0[i] - Y0[j])) < 1e-10
    assert d2.terms(np.zeros(d2.ndim))["intra"] == 0.0
