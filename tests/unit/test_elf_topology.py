"""ELF topology: attractors, basins, populations."""
import numpy as np
import pytest
from pyscf import gto
from pyscf.dft import numint

from catrina import electronic_state as es
from catrina.elf_topology import analyse

WATER = "O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692"


def test_density_fields_match_pyscf_mgga():
    mol = gto.M(atom=WATER, basis="6-31g", verbose=0)
    st = es.run_state(mol, "rhf")
    P = np.random.default_rng(3).normal(size=(100, 3))
    r, g, G = es.density_fields(mol, st.dm4, P)
    ref = numint.eval_rho(mol, numint.eval_ao(mol, P, deriv=2), st.dm_native, xctype="MGGA")
    assert np.abs(r - ref[0]).max() < 1e-12 and np.abs(g - ref[1:4].T).max() < 1e-12 and np.abs(G - ref[5]).max() < 1e-12


def test_water_basins_structure():
    """Coarse grid: one core, two lone-pair and two O-H basins, electron count exact, mirror-equivalent basins
    with equal populations (within the grid error)."""
    mol = gto.M(atom=WATER, basis="6-31g", verbose=0)
    st = es.run_state(mol, "rhf")
    r = analyse(mol, st.dm4, spacing=0.2, grid_level=3)
    types = sorted(b["type"] for b in r["basins"])
    assert types == ["C(O1)", "V(O1)", "V(O1)", "V(O1,H2)", "V(O1,H3)"]
    assert abs(sum(b["population"] for b in r["basins"]) - 10) < 1e-6
    lp = [b["population"] for b in r["basins"] if b["type"] == "V(O1)"]
    oh = [b["population"] for b in r["basins"] if b["type"].startswith("V(O1,H")]
    assert abs(lp[0] - lp[1]) < 0.02 and abs(oh[0] - oh[1]) < 0.02


@pytest.mark.slow
def test_water_b3lyp_populations_literature():
    """B3LYP/cc-pVDZ water against the topological ELF literature (Silvi & Savin 1994; Noury et al. 1999):
    C(O) ~2.1-2.2, V(O) ~2.25-2.3, V(O,H) ~1.65-1.7 electrons."""
    mol = gto.M(atom=WATER, basis="cc-pvdz", verbose=0)
    st = es.run_state(mol, "rks/b3lyp")
    r = analyse(mol, st.dm4, spacing=0.12)
    pop = {}
    for b in r["basins"]:
        pop.setdefault(b["type"].split(",")[0] if b["type"].startswith("V(O1,H") else b["type"], []).append(b["population"])
    assert 2.05 < pop["C(O1)"][0] < 2.25
    assert all(2.15 < x < 2.35 for x in pop["V(O1)"])
    assert all(1.55 < x < 1.75 for x in pop["V(O1"])
