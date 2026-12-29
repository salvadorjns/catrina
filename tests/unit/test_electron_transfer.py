"""Electron-transfer rates and couplings against exact or independent results.
- Marcus = exact golden-rule rate with a classical bath (1e-12) and = the low-frequency limit of displaced
  quantum modes (hbar w = 20 cm-1: 1e-3); MLJ = exact golden rule for a 1500 cm-1 mode at 300 K within the
  thermal population of that mode (e^-7.2 = 7e-4).
- Landau-Zener = numerical integration of the two-level time-dependent Schroedinger equation (1e-4).
- McConnell superexchange -> exact diagonalization of the D-B_N-A chain as the bridge gap grows.
- GMH returns the diabatic coupling of any two-state model exactly (diabatic states with zero transition dipole).
- Four-point reorganization energy of two displaced parabolas = k d^2."""
import math

import numpy as np
import pytest

from catrina import electron_transfer as ET

CM = 1 / 219474.63
EV = 1 / 27.211386245988


@pytest.mark.parametrize("dg", [-0.1, -0.3, -0.5, 0.1])
def test_marcus_is_the_classical_limit_of_the_golden_rule(dg):
    V, T, lam = 10 * CM, 300.0, 0.3 * EV
    km = ET.marcus_rate(V, dg * EV, lam, T)
    assert ET.fgr_displaced_oscillators(V, dg * EV, [], T, lam_s=lam) == pytest.approx(km, rel=1e-10)
    hw = 20 * CM
    assert ET.fgr_displaced_oscillators(V, dg * EV, [(hw, lam / hw)], T) == pytest.approx(km, rel=1.5e-3)


@pytest.mark.parametrize("dg", [-0.2, -0.4, -0.8])
def test_mlj_is_the_cold_mode_limit_of_the_golden_rule(dg):
    V, T, hw, S, ls = 10 * CM, 300.0, 1500 * CM, 1.0, 0.2 * EV
    a = ET.mlj_rate(V, dg * EV, ls, hw, S, T)
    b = ET.fgr_displaced_oscillators(V, dg * EV, [(hw, S)], T, lam_s=ls)
    assert b == pytest.approx(a, rel=1.5e-3)
    assert a > ET.marcus_rate(V, dg * EV, ls + S * hw, T) if dg < -0.6 else True      # inverted region: tunnelling


@pytest.mark.parametrize("V,alpha", [(0.05, 0.01), (0.02, 0.01), (0.1, 0.05), (0.1, 0.01)])
def test_landau_zener_equals_time_dependent_schroedinger(V, alpha):
    assert ET.lz_numerical(V, alpha) == pytest.approx(ET.landau_zener(V, alpha, 1.0), abs=1e-4)


def test_mcconnell_tends_to_the_exact_chain():
    for n in (1, 2, 3, 5):
        dev = [abs(ET.chain_coupling_exact(0.1, 0.2, 0.1, d, n) / ET.mcconnell(0.1, 0.2, 0.1, d, n) - 1)
               for d in (1.0, 3.0, 10.0, 30.0)]
        assert all(a > b for a, b in zip(dev, dev[1:])) and dev[-1] < 2e-4


@pytest.mark.parametrize("eps,V", [(0.0, 0.01), (0.03, 0.01), (0.2, 0.002), (-0.05, 0.04)])
def test_gmh_recovers_the_diabatic_coupling(eps, V):
    H = np.array([[0.0, V], [V, eps]])
    mu_d, mu_a = np.array([0.3, 0.1, -2.0]), np.array([0.3, 0.1, 3.5])        # diabatic dipoles, no mu_da
    w, U = np.linalg.eigh(H)
    M = [np.einsum("i,ij->j", U[:, a] * U[:, b], np.array([mu_d, mu_a])) for a in (0, 1) for b in (0, 1)]
    mu11, mu12, mu22 = M[0], M[1], M[3]
    assert ET.gmh_coupling(w[1] - w[0], mu11, mu22, mu12, axis=mu_a - mu_d) == pytest.approx(V, rel=1e-10)


def test_four_point_reorganization_of_parabolas():
    k, d, de = 0.4, 0.3, 0.05
    eN, eC = (lambda q: k / 2 * q * q), (lambda q: k / 2 * (q - d) ** 2 + de)
    assert ET.four_point_lambda(eN(0), eN(d), eC(d), eC(0)) == pytest.approx(k * d * d, rel=1e-12)


def test_adiabatic_limits():
    assert ET.transmission_coefficient(1e-6, 1e-3, 0.01) == pytest.approx(2 * 2 * math.pi * 1e-12 / (1e-5), rel=1e-3)
    assert ET.transmission_coefficient(0.05, 1e-3, 0.01) == pytest.approx(1.0, abs=1e-10)
    assert ET.adiabaticity(1e-4, 0.3 * EV, 300, 100 * CM) < 1e-2 < ET.adiabaticity(0.01, 0.3 * EV, 300, 100 * CM)


def _ethylene_dimer(R):
    cc, ch, a = 1.339, 1.086, np.radians(117.4 / 2)
    mono = [("C", (cc / 2, 0, 0)), ("C", (-cc / 2, 0, 0)), ("H", (cc / 2 + ch * np.cos(a), ch * np.sin(a), 0)),
            ("H", (cc / 2 + ch * np.cos(a), -ch * np.sin(a), 0)), ("H", (-cc / 2 - ch * np.cos(a), ch * np.sin(a), 0)),
            ("H", (-cc / 2 - ch * np.cos(a), -ch * np.sin(a), 0))]
    return mono + [(s, (x, y, z + R)) for s, (x, y, z) in mono]


def test_hab11_ethylene_dimer_cation(tmp_path):
    """HAB11 (Kubas et al., J. Chem. Phys. 140, 104105 (2014)) MRCI+Q reference for the cofacial ethylene dimer
    cation at 4.0 A: 270.8 meV. NEVPT2 on SA-CASSCF(3,2)/aug-cc-pVDZ through catrina-et coupling: 273.2 meV
    (3.5/4.5/5.0 A: 513.9/143.8/73.8 against 519.2/137.6/68.5; standard monomer geometry, not HAB11's). For the
    symmetric dimer GMH equals half the splitting."""
    import json
    pytest.importorskip("pyscf")
    f = tmp_path / "d.xyz"
    at = _ethylene_dimer(4.0)
    f.write_text(f"{len(at)}\nethylene dimer\n" + "".join(f"{s} {x} {y} {z}\n" for s, (x, y, z) in at))
    assert ET.main(["coupling", str(f), "--json", str(tmp_path / "c.json")]) == 0
    r = json.loads((tmp_path / "c.json").read_text())
    v = r["V_half_splitting"] / EV * 1000
    assert v == pytest.approx(270.8, rel=0.03)
    assert r["V_gmh"] == pytest.approx(r["V_half_splitting"], rel=1e-2)
