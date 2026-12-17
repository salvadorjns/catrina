"""Factorial decomposition of relativistic effects: closure (the steps add up to DCB - NR exactly), the NR and
4c end points against independent runs, and the relativity-correlation interaction bookkeeping."""
import numpy as np
import pytest

pyscf = pytest.importorskip("pyscf")
from pyscf import gto  # noqa: E402

from catrina import decomposition as dc  # noqa: E402
from catrina import electronic_state as es  # noqa: E402


def test_ladder_closure_and_end_points():
    mol = gto.M(atom="H 0 0 0; Br 0 0 1.41", basis={"H": "sto-3g", "Br": "sto-3g"}, verbose=0)
    out = dc.factorial_decomposition(mol, dc.energy_and_dipole, log=lambda x: None)
    assert out["closure_error"] < 1e-10
    e_nr = es.run_state(mol, "ghf/nr").e_tot
    e_dcb = es.run_state(mol, es.parse_state_spec("dhf/breit")).e_tot
    assert abs(out["values"]["NR"]["energy"] - e_nr) < 1e-8 and abs(out["values"]["DCB"]["energy"] - e_dcb) < 1e-8
    c = out["contributions"]
    assert c["scalar_relativistic"]["energy"] < -1.0                        # Br: large scalar effect (Eh)
    assert abs(c["spin_orbit_1e"]["energy"]) < abs(c["scalar_relativistic"]["energy"])
    assert c["gaunt"]["energy"] > 0                                           # Gaunt raises the energy


def test_correlation_interaction():
    mol = gto.M(atom="H 0 0 0; F 0 0 0.92", basis="6-31g", verbose=0)
    from catrina import correlated_properties as cp

    def corr(m, ham):
        return {"energy": cp.correlated_energy(m, "mp2", ham)}
    out = dc.factorial_decomposition(mol, dc.energy_and_dipole, levels=["NR", "SR", "SO1"], correlated=corr,
                                     log=lambda x: None)
    i = out["relativity_correlation_interaction"]["scalar_relativistic"]["energy"]
    ref = (out["correlated"]["SR"]["energy"] - out["correlated"]["NR"]["energy"]) - \
          (out["values"]["SR"]["energy"] - out["values"]["NR"]["energy"])
    assert abs(i - ref) < 1e-12 and abs(i) < 1e-3
