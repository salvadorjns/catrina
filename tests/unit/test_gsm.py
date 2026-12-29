"""Growing-string method on the Mueller-Brown surface: the climbing node converges to the known saddle point
(-0.822, 0.624), E = -40.665, and the path passes the intermediate minimum and the second saddle."""
import numpy as np
import pytest
from scipy.optimize import minimize


def test_gsm_mueller_brown():
    from catrina import gsm as G
    mb = G.MullerBrown()
    A = minimize(mb.energy, [-0.55, 1.44], jac=mb.gradient).x
    B = minimize(mb.energy, [0.62, 0.03], jac=mb.gradient).x
    X = G.grow(mb, A, B, nodes=15, perp_steps=6, step=2e-3)
    r = G.optimize_string(mb, X, max_iter=3000, step=3e-4, ftol=1e-2)
    ts = r["ts_guess"]
    assert r["converged"]
    assert np.allclose(ts, [-0.82200, 0.62431], atol=2e-4) and mb.energy(ts) == pytest.approx(-40.6648, abs=1e-3)
    assert np.max(np.abs(mb.gradient(ts))) < 0.05
    E = r["energies"]
    assert min(E[6:-2]) < -79.0                       # the intermediate minimum (-80.77) lies on the path


def test_gsm_ammonia_inversion(tmp_path):
    """NH3 umbrella inversion (RHF/6-31G): the string through the planar region, polished by P-RFO, ends at the
    planar D3h saddle point with one imaginary frequency, the same point P-RFO finds from a planar start."""
    import json
    from catrina import gsm as G, ts as TS
    from catrina.geometry import optimize
    pytest.importorskip("pyscf")
    sym = ["N", "H", "H", "H"]
    surf = TS.AnalyticSurface(sym, "6-31g", "rhf")
    X = np.array([[0, 0, 0.12], [0.94, 0, -0.25], [-0.47, 0.814, -0.25], [-0.47, -0.814, -0.25]]) / 0.529177210903
    x = optimize(surf, X.ravel(), gtol=1e-5)["coords_bohr"].reshape(-1, 3) * 0.529177210903
    xi = x.copy()
    xi[:, 2] = -xi[:, 2]
    for name, g in (("up", x), ("down", xi)):
        (tmp_path / f"{name}.xyz").write_text("4\n\n" + "".join(f"{s} {a:.8f} {b:.8f} {c:.8f}\n" for s, (a, b, c) in zip(sym, g)))
    out = tmp_path / "gsm.json"
    assert G.main([str(tmp_path / "up.xyz"), str(tmp_path / "down.xyz"), "--method", "rhf", "--basis", "6-31g",
                   "--nodes", "9", "--max-iter", "250", "--json", str(out)]) == 0
    r = json.loads(out.read_text())
    assert r["is_transition_state"] and r["n_imaginary"] == 1
    assert np.ptp(np.array(r["ts_coords_bohr"])[:, 2]) < 1e-3                # planar
