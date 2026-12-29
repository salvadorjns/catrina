"""PIMD (nuclear quantum effects) and surface hopping / Ehrenfest against exact quantum dynamics."""
import numpy as np
import pytest

from catrina import qdynamics as Q


def test_pimd_harmonic_oscillator_quantum_and_classical_limits():
    """3000 cm^-1 oscillator of mass 1 u at 300 K: one bead gives the classical <x^2> = kT/(m w^2); 64 beads give
    the quantum <x^2> = coth(b w/2)/(2 m w) and <T> = w coth(b w/2)/4 (7 times the classical values) within 4 %."""
    om, m = 3000 / 219474.6313705, 1822.888486
    ex = Q.harmonic_exact(om, m, 300.0)
    c = Q.pimd(Q.harmonic(om, m), m, 300.0, 1, dt=2.0, steps=40000, equil=2000, gamma0=om, seed=2)
    assert c["x2"] == pytest.approx(ex["x2_classical"], rel=0.06)
    q = Q.pimd(Q.harmonic(om, m), m, 300.0, 64, dt=2.0, steps=40000, equil=2000, gamma0=om, seed=2)
    assert q["x2"] == pytest.approx(ex["x2"], rel=0.04) and q["kin"] == pytest.approx(ex["kin"], rel=0.04)


def test_surface_hopping_and_ehrenfest_against_exact_wave_packets():
    """Tully's model 1 (avoided crossing), k = 25 au: the exact split-operator result transmits 62 % on the upper
    state; fewest-switches surface hopping and Ehrenfest dynamics reproduce it within the statistical error."""
    ex = Q.exact_wavepacket(1, 25.0)
    assert ex["transmission_upper"] == pytest.approx(0.62, abs=0.03)
    assert sum(ex.values()) == pytest.approx(1.0, abs=1e-3)
    f = Q.fssh(1, 25.0, 150, seed=4)
    assert abs(f["transmission_upper"] - ex["transmission_upper"]) < 0.1
    e = Q.fssh(1, 25.0, 20, seed=4, ehrenfest=True)
    assert abs(e["transmission_upper"] - ex["transmission_upper"]) < 0.1


def test_pimd_on_an_ab_initio_curve_matches_exact_rovibrational_averages():
    """H2 on its RHF/cc-pVDZ curve at 300 K: PIMD (64 beads, 6 Cartesian coordinates) gives the exact thermal
    <r> and kinetic energy of the sinc-DVR rovibrational states within 0.2 % and 2 %; one bead gives the
    classical values (<T> = 3 kT, <r> too short by the missing zero-point stretch)."""
    import numpy as np
    from catrina import ts as TS
    sp, r, E = Q.diatomic_curve(["H", "H"], "rhf", "cc-pvdz")
    s = TS.AnalyticSurface(["H", "H"], "cc-pvdz", "rhf")
    assert abs(sp(1.33) - s.energy(np.array([0, 0, 0, 0, 0, 1.33]))) < 1e-6
    m = [1.00782503223] * 2
    T = 300.0
    ex = Q.diatomic_thermal_exact(sp, m, T)
    kin_ex = ex["kin_internal"] + 1.5 * Q.KB_AU * T
    q = Q.pimd_diatomic(sp, m, T, P=64, steps=30000)
    c = Q.pimd_diatomic(sp, m, T, P=1, steps=30000)
    assert q["r"] == pytest.approx(ex["r"], rel=2e-3) and q["kin"] == pytest.approx(kin_ex, rel=2e-2)
    assert c["kin"] == pytest.approx(3 * Q.KB_AU * T, rel=1e-6) and c["r"] < ex["r"] - 0.02
