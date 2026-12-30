"""pNMR: the shielding formula against the thermodynamic definition, the Curie limit, and the CLI on CH3."""
import json

import numpy as np
import pytest

from catrina import pnmr as P


@pytest.mark.parametrize("S", [0.5, 1.0, 1.5, 2.5])
def test_formula_is_the_free_energy_derivative(S):
    rng = np.random.default_rng(int(2 * S))
    g = 2.0023 * np.eye(3) + 0.05 * rng.normal(size=(3, 3))
    A = 50 * rng.normal(size=(3, 3))
    D = None if S == 0.5 else (lambda X: (X + X.T) / 2 * 3e3)(rng.normal(size=(3, 3)))
    T, h = 300.0, 40.0
    Z = P.z_tensor(S, T, D)
    M = np.zeros((3, 3))
    for a in range(3):
        for b in range(3):
            def F(x, y):
                B, I = np.zeros(3), np.zeros(3)
                B[a], I[b] = x, y
                return P.free_energy(S, T, g, A, D, B, I)
            M[a, b] = (F(h, h) - F(h, -h) - F(-h, h) + F(-h, -h)) / (4 * h * h)
    assert np.abs(M + g @ Z @ A).max() < 1e-5 * np.abs(g @ Z @ A).max()
    assert np.trace(Z) / 3 == pytest.approx(S * (S + 1) / (3 * P.KB_MHZ * T), rel=1e-5)


def test_ch3_contact_shift(tmp_path):
    from catrina import scf_cli
    f = tmp_path / "ch3.xyz"
    f.write_text("4\n\nC 0 0 0\nH 0 1.08 0\nH 0.935 -0.54 0\nH -0.935 -0.54 0\n")
    assert scf_cli.main([str(f), "--method", "uhf", "--multiplicity", "2", "--basis", "cc-pvdz", "--pnmr", "2",
                         "--outdir", str(tmp_path)]) == 0
    r = json.loads((tmp_path / "ch3_uhf_scf.json").read_text())["pnmr"]["nuclei"]["H2"]
    a_iso = np.trace(np.array(r["A_MHz"])) / 3 / r["g_nuclear"]
    expect = -P.MP_ME * P.G_E * 0.75 / (3 * P.KB_MHZ * 298.15) * a_iso * 1e6
    assert r["contact_ppm"] == pytest.approx(expect, rel=1e-9)
    assert r["contact_ppm"] > 1000            # negative A(1H) of the methyl radical: upfield contact shift
    assert abs(r["pseudocontact_ppm"]) < 5    # nearly isotropic g
    assert r["sigma_total_iso_ppm"] == pytest.approx(r["sigma_orb_iso_ppm"] + r["contact_ppm"] + r["pseudocontact_ppm"])


def test_four_component_hydrogen_atom(tmp_path):
    """4c H atom: the pseudo-spin frame is rotated onto the field frame, so g is isotropic and the shift is
    contact only, apart from the QED anomaly that Dirac-Coulomb g lacks (g - g_e = -0.0023)."""
    from catrina import scf_cli
    f = tmp_path / "h.xyz"
    f.write_text("1\n\nH 0 0 0\n")
    assert scf_cli.main([str(f), "--method", "dhf", "--multiplicity", "2", "--basis", "cc-pvdz", "--pnmr", "1",
                         "--outdir", str(tmp_path)]) == 0
    r = json.loads((tmp_path / "h_dhf_scf.json").read_text())["pnmr"]
    g = np.array(r["g"])
    assert np.allclose(g, g[0, 0] * np.eye(3), atol=1e-6)
    h = r["nuclei"]["H1"]
    assert h["pseudocontact_ppm"] / h["contact_ppm"] == pytest.approx((g[0, 0] - P.G_E) / P.G_E, abs=1e-5)
