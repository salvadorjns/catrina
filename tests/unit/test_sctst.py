"""SCTST (catrina.sctst): VPT2 at the saddle point and Miller's transmission, against exact quantum results."""
import numpy as np
import pytest

from catrina import crp, sctst as S, tunnelling as TU, vtst as VT

AM = VT.AMU_ME


def test_eckart_one_dimension():
    """Symmetric Eckart barrier (V0 = 0.02 Eh, a = 0.6 bohr, one proton): SCTST transmission within 20 % of the
    exact quantum transmission from 5e-10 to 1, and exact above the barrier."""
    V0, a = 0.02, 0.6
    v = S.vpt2_saddle(lambda x: V0 / np.cosh(x[0] / a) ** 2, [0.0], [AM])
    assert v["Omega"] == pytest.approx(np.sqrt(2 * V0 / (AM * a * a)), rel=1e-6)
    assert v["x_FF"] < 0
    s = np.linspace(-12, 12, 6001)
    E = np.linspace(0.002, 0.04, 8)
    r = S.crp(E, v, nmax=0) / TU.transmission_exact_many(E, s, V0 / np.cosh(s / a) ** 2, AM)
    assert np.all(np.abs(r - 1) < 0.2) and abs(r[-1] - 1) < 1e-4


def test_two_dimensional_valley_against_exact_crp():
    """Curved valley of catrina.crp: separable (c = 0) within 12 % of the exact coupled-channel thermal
    numerator at 200-500 K; c = 0.3 within 40 % at 200 K and 10 % at 500 K; the coupling y_F appears only with
    curvature. At c = 0.6 and 200 K SCTST overshoots by a factor of about 4 (the local VPT2 expansion misses
    large corner cutting, as SCT does on this model)."""
    for c, tol in ((0.0, {200.0: 0.12, 500.0: 0.12}), (0.3, {200.0: 0.4, 500.0: 0.1})):
        Vg, Vq, Gq, Hq = crp.curved_channel_model(c)
        X = crp.CRP2D(Vg, AM, np.linspace(-9, 9, 901), np.linspace(-2.4, 3.0, 40))
        v = S.vpt2_saddle(lambda q: float(Vq(q)), [0, 0], [AM, AM], grad=Gq)
        assert (abs(v["y_F"][0]) < 1e-8) == (c == 0.0)
        e0 = max(X.thresholds[0][0], X.thresholds[1][0])
        for T, t in tol.items():
            K = X.thermal_numerator([T], emax=0.09, ne=200)[0][T]
            assert S.thermal_numerator(v, [T], e0, 0.09, nmax=8)[T] / K == pytest.approx(1.0, abs=t)


@pytest.mark.slow
def test_molecular_saddle_h3(tmp_path):
    """H + H2 saddle (UHF/STO-3G, linear H3): the SCTST normal modes reproduce catrina-ts's imaginary frequency
    (3026i cm-1) to 1 cm-1 and the rigid-body modes are projected out (4 vibrations of a linear triatomic)."""
    import json
    import shutil
    import subprocess
    if shutil.which("catrina-ts") is None:
        pytest.skip("catrina-ts not on PATH")
    (tmp_path / "h3.xyz").write_text("3\n\nH 0 0 -0.93\nH 0 0 0\nH 0 0 0.93\n")
    for cmd in (["catrina-ts", "h3.xyz"], ["catrina-methods", "sctst", "h3_ts.xyz"]):
        subprocess.run(cmd + ["--method", "uhf", "--basis", "sto-3g", "--multiplicity", "2"], cwd=tmp_path,
                       check=True, capture_output=True, timeout=1500)
    d = json.loads((tmp_path / "h3_ts_sctst.json").read_text())
    r = d.get("result", d)
    assert r["imaginary_frequency_cm"] == pytest.approx(3026.2, abs=1.0)
    assert len(r["frequencies_cm"]) == 3 and r["x_FF_cm"] < 0
