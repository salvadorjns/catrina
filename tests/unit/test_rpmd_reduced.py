"""Reduced-coordinate surfaces for A + B-CH3 (catrina.rpmd_reduced): the kinetic energy is exactly diagonal in
the chosen coordinates, the 4D reaction-surface potential reduces to the relaxed 2D surface at s = s*, its gradient
is the derivative of its value, and the adiabatic surface adds the spectator zero-point energy."""
import numpy as np
import pytest

from catrina import rpmd_reduced as RR

AMU = RR.AMU


def _synthetic():
    r1f = [round(0.9 + 0.1 * k, 2) for k in range(40)] + [5.0, 6.0, 8.0, 10.0]
    r2f = [round(1.5 + 0.1 * k, 2) for k in range(30)] + [5.0, 6.0, 8.0, 10.0]
    c1 = [0.9, 1.2, 1.5, 1.8, 2.2, 2.7, 3.3, 4.0, 5.0, 6.0, 8.0, 10.0]
    c2 = [1.5, 1.8, 2.1, 2.4, 2.8, 3.3, 4.0, 5.0, 6.0, 8.0, 10.0]

    def V(a, b):                     # H2 + CH3 / H + CH4 Morse pair plus a repulsive three-body bump
        m1 = 0.17 * (1 - np.exp(-1.0 * (a - 1.4))) ** 2 - 0.17
        m2 = 0.18 * (1 - np.exp(-1.0 * (b - 2.2))) ** 2 - 0.18
        return m1 * (1 - np.exp(-(b - 1.5) ** 2)) + m2 * (1 - np.exp(-(a - 0.9) ** 2)) + 0.03 * np.exp(
            -((a - 1.7) ** 2 + (b - 2.7) ** 2))

    def s(a, b):
        t = 1 / (1 + np.exp(-3 * (b - 2.6)))
        return [0.68 * (1 - t) + 0.02 * np.exp(-(a - 1.6) ** 2), 1.94 + 0.08 * t]

    def K(a, b):
        t = 1 / (1 + np.exp(-3 * (b - 2.6)))
        return [[0.28 - 0.2 * t, 0.27 - 0.1 * t], [0.27 - 0.1 * t, 1.03 + 0.05 * np.sin(a)]]

    d = {"masses_amu": [RR.M_H, RR.M_H, RR.M_C, RR.M_H], "r1_fine": r1f, "r2_fine": r2f, "r1_coarse": c1,
         "r2_coarse": c2, "fine": {}, "coarse": {}}
    for a in r1f:
        for b in r2f:
            d["fine"][f"{a:.3f},{b:.3f}"] = {"E": float(V(a, b)), "s": s(a, b)}
    for a in c1:
        for b in c2:
            d["coarse"][f"{a:.3f},{b:.3f}"] = {"s": s(a, b), "K": K(a, b), "E": 0.0}
    return d


def test_kinetic_energy_is_diagonal():
    """Cartesian metric J^T M J of (x, y, u1, u2) about the centre of mass equals mu * identity."""
    m = RR.MethylAxial()
    d = _synthetic()
    S = RR.ReducedSurface(d, m)
    sf = S.c2d
    masses = np.array([RR.M_H, RR.M_H, RR.M_C, RR.M_H, RR.M_H, RR.M_H]) * AMU

    def cart(q):
        r1, r2 = sf.to_bonds(q[0], q[1])
        at = m.atoms(r1, r2, q[2:] / S.cs)
        X = np.array([p for _, p in at]) / RR.BOHR_A
        return (X - (masses[:, None] * X).sum(0) / masses.sum()).ravel()
    q0 = np.array([*sf.to_scaled(1.8, 2.5), *(S.cs * np.array([0.4, 1.98]))])
    h = 1e-5
    J = np.array([(cart(q0 + h * e) - cart(q0 - h * e)) / (2 * h) for e in np.eye(4)]).T
    Mfull = np.repeat(masses, 3)
    G = J.T @ (Mfull[:, None] * J)
    assert np.allclose(G / S.mu, np.eye(4), atol=1e-6)


def test_4d_potential_gradient_and_limits():
    d = _synthetic()
    S = RR.ReducedSurface(d)
    sf = S.c2d
    rng = np.random.default_rng(3)
    for _ in range(6):
        r1, r2 = rng.uniform(1.1, 4.0), rng.uniform(1.8, 4.0)
        s = np.array(S.s_star(r1, r2))
        q = np.array([*sf.to_scaled(r1, r2), *(S.cs * s)])
        assert float(S.V(q)) == pytest.approx(float(sf.V_bonds(r1, r2)), abs=1e-12)
        q = q + rng.normal(scale=0.05, size=4)
        g = S.G(q)
        h = 1e-5
        gn = np.array([(S.V(q + h * e) - S.V(q - h * e)) / (2 * h) for e in np.eye(4)])
        assert np.allclose(g, gn, atol=2e-7)
    # vectorised over leading axes, as RPMD calls it
    Q = np.stack([q, q, q])[None]
    assert S.G(Q).shape == (1, 3, 4) and np.allclose(S.V(Q), S.V(q))


def test_adiabatic_surface_adds_spectator_zero_point():
    d = _synthetic()
    S = RR.ReducedSurface(d)
    A = S.adiabatic_surface()
    def zpe(a, b):
        Kt = np.array(S.K(a, b)) / np.sqrt(np.outer(S.ms, S.ms))
        return 0.5 * np.sqrt(np.linalg.eigvalsh(Kt)).sum()
    diff = lambda a, b: float(A.V_bonds(a, b) - S.c2d.V_bonds(a, b))          # noqa: E731
    for r1, r2 in ((1.7, 2.6), (1.4, 5.0), (3.0, 2.2)):
        assert diff(r1, r2) - diff(10.0, S.r2_e) == pytest.approx(zpe(r1, r2) - zpe(10.0, S.r2_e), abs=1e-6)
    assert 0.003 < zpe(1.7, 2.6) < 0.02


def _real():
    import json
    import pathlib
    p = pathlib.Path(__file__).resolve().parents[2] / "validation" / "tunnelling" / "hch4_reduced_grids.json"
    return RR.ReducedSurface(json.load(open(p)))


def test_h_ch4_surface_saddle_and_planes():
    """UCCSD(T)//UMP2/6-31G** grids: classical barrier 18.18 kcal/mol on the relaxed and on the 4D surface (same
    point), imaginary frequency 1856 (relaxed 2D) and 1554 cm-1 (4D: the umbrella joins the reaction mode), and
    the tilted centroid planes separate reactant and product valleys."""
    S = _real()
    q2, v2, w2, _ = S.c2d.saddle((1.69, 2.72))
    q4, v4, w4, U4 = S.saddle((1.69, 2.72))
    assert v2 * 627.5095 == pytest.approx(18.18, abs=0.02) and v4 == pytest.approx(v2, abs=1e-6)
    assert np.sqrt(-w2[0] / S.mu) * 219474.63 == pytest.approx(1856, abs=3)
    assert np.sqrt(-w4[0] / S.mu) * 219474.63 == pytest.approx(1554, abs=3)
    assert (w4 > 0).sum() == 3
    g = S.G(q4 + 0.01)
    gn = np.array([(S.V(q4 + 0.01 + 1e-5 * e) - S.V(q4 + 0.01 - 1e-5 * e)) / 2e-5 for e in np.eye(4)])
    assert np.allclose(g, gn, atol=1e-7)
    w = S.spectator_omegas(10.0, S.r2_e) * 219474.63
    assert w == pytest.approx([1427, 3173], abs=2)


def test_gradient_everywhere_including_clamped_regions():
    """Outside the coarse grid in one direction only, the spectator splines are clamped in that direction but still
    vary in the other (a mask requiring both inside had dropped dV/dy for r1 > 10 bohr)."""
    S = _real()
    rng = np.random.default_rng(1)
    for _ in range(400):
        r1, r2 = rng.uniform(0.6, 14), rng.uniform(1.2, 12)
        s = np.array([rng.uniform(-0.3, 1.0), rng.uniform(1.7, 2.2)])
        q = np.array([*S.c2d.to_scaled(r1, r2), *(S.cs * s)])
        gn = np.array([(S.V(q + 1e-6 * e) - S.V(q - 1e-6 * e)) / 2e-6 for e in np.eye(4)])
        assert np.abs(S.G(q) - gn).max() <= 1e-5 * max(1.0, np.abs(gn).max())


def test_e_mode_basis_and_internals():
    """Four e(x) vectors, orthonormal, free of the x translation and the y rotation; the
    curvilinear a1 internals equal the model coordinates on the axis."""
    m = RR.MethylAxial()
    at = m.atoms(1.7, 2.8, [0.5, 1.98])
    X = np.array([p for _, p in at]) / RR.BOHR_A
    masses = np.array([RR.M_H, RR.M_H, RR.M_C, RR.M_H, RR.M_H, RR.M_H]) * AMU
    B = RR.e_mode_basis(X, masses)
    assert B.shape == (4, 18) and np.allclose(B @ B.T, np.eye(4), atol=1e-10)
    sm = np.repeat(np.sqrt(masses), 3)
    tx = np.zeros((6, 3)); tx[:, 0] = 1
    com = (masses[:, None] * X).sum(0) / masses.sum()
    ry = np.zeros((6, 3)); ry[:, 0] = (X - com)[:, 2]; ry[:, 2] = -(X - com)[:, 0]
    assert np.abs(B @ (tx.ravel() * sm)).max() < 1e-10 and np.abs(B @ (ry.ravel() * sm)).max() < 1e-10
    assert RR.a1_internals(X, m) == pytest.approx([1.7, 2.8, 0.5, 1.98], abs=1e-12)


def test_e_mode_zero_point_surface():
    """The e-adiabatic surfaces: barrier 19.00 kcal/mol (18.18 + the e zero-point rise), e frequencies of CH4
    from the curvilinear UMP2 Hessian (1402, 1620, 3278 cm-1; full Cartesian UMP2 1407, 1624, 3278)."""
    S = _real()
    Se = RR.ReducedSurface(S.data, e_modes=True)
    _, v, _, _ = Se.c2d.saddle((1.69, 2.72))
    assert v * 627.5095 == pytest.approx(19.00, abs=0.02)
    p = S.data["coarse"]["10.000,2.200"]["e_curv"]
    assert np.array(p[1:]) * 219474.63 == pytest.approx([1402, 1620, 3278], abs=3)


def test_explicit_e_bath():
    """10D surface: the three CH3 e pairs explicit (harmonic, frequencies splined along the path), the H-H-C bend
    adiabatic; gradient = finite differences of V; saddle with one imaginary mode and the e pairs degenerate."""
    S = RR.ReducedSurface(_real().data, e_explicit=True)
    assert S.D == 10
    rng = np.random.default_rng(5)
    for _ in range(50):
        r1, r2 = rng.uniform(1.0, 12), rng.uniform(1.6, 6)
        s = np.array([rng.uniform(0, 0.8), rng.uniform(1.85, 2.1)])
        q = np.array([*S.c2d.to_scaled(r1, r2), *(S.cs * s), *rng.normal(scale=0.05, size=6)])
        gn = np.array([(S.V(q + 1e-6 * e) - S.V(q - 1e-6 * e)) / 2e-6 for e in np.eye(10)])
        assert np.abs(S.G(q) - gn).max() <= 1e-5 * max(1.0, np.abs(gn).max())
    q, v, w, _ = S.saddle((1.69, 2.72))
    cm = np.sign(w) * np.sqrt(np.abs(w) / S.mu) * 219474.63
    assert (w < 0).sum() == 1 and v * 627.5095 == pytest.approx(19.68, abs=0.02)
    assert cm[2] == pytest.approx(cm[3], abs=1e-3) and cm[8] == pytest.approx(cm[9], abs=1e-3)
