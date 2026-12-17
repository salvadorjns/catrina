"""Effective QED potentials on hydrogen-like ions (four-component Dirac, Gaussian nucleus), against exact one-loop
values: Uehling and Wichmann-Kroll vs Yerokhin & Shabaev, J. Phys. Chem. Ref. Data 44, 033103 (2015); the
Flambaum-Ginges radiative potential for n = 5 vs Ginges & Berengut, J. Phys. B 49, 095001 (2016) (same model,
so the check is of the implementation), and its distance from the exact self-energy."""
import sys
from pathlib import Path

import pytest

pytest.importorskip("pyscf")
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "validation" / "qed"))
import hydrogenic_qed as hq  # noqa: E402


@pytest.fixture(scope="module")
def z80():
    return {w: hq.shifts(80, w)[0] for w in ("uehling", "wk", "se")}


def test_uehling_z80(z80):
    ref = hq.REF[80]["Ue"]
    for f, r in zip(z80["uehling"], ref):
        assert abs(f / r - 1) < 0.03, (f, r)          # 1s, 2s, 2p1/2 to <3 %, 2p3/2 (tiny) too
    assert abs(z80["uehling"][0] / ref[0] - 1) < 0.005


def test_wichmann_kroll_z80(z80):
    assert abs(z80["wk"][0] / hq.REF[80]["WK1s"] - 1) < 0.05
    assert z80["wk"][0] > 0                              # opposite sign to Uehling


def test_self_energy_z80_sign_and_size(z80):
    """The FG potential is fitted to s states: 1s/2s within 15 % at Z = 80; for hydrogenic 2p states it
    overestimates (2p1/2 +56 %, 2p3/2 +27 %), a known limit of the model (documented in the manual)."""
    se, ref = z80["se"], hq.REF[80]["SE"]
    assert all(f > 0 for f in se)
    assert abs(se[0] / ref[0] - 1) < 0.15 and abs(se[1] / ref[1] - 1) < 0.05
    assert abs(se[3] / ref[3] - 1) < 0.35
    assert -z80["uehling"][0] < se[0]                    # SE dominates VP for 1s


def test_flambaum_ginges_n5_cs():
    f, _ = hq.shifts(55, "se", n=5, r_rms_fm=0.05)
    fg, ex = hq.GB_FGRP_N5[55], hq.GB_EXACT_N5[55]
    assert abs(f[0] / fg[0] - 1) < 0.02                  # 5s: implementation reproduces published FGRP
    assert abs(f[0] / ex[0] - 1) < 0.03                  # and is close to the exact SE for valence s
