"""Brueckner CCD (PySCF's Brueckner iterations through CATRINA's correlation route).
Exact reference: for two electrons CCSD is exact, so BCCD = FCI and (T) = 0 (H2/cc-pVDZ: 5e-10 Eh).
Identities for water: the singles vanish in the Brueckner orbitals; BCCD and BCCD(T) stay within a few mEh of
CCSD and CCSD(T) for a single-reference molecule (Handy et al., Chem. Phys. Lett. 164, 185 (1989))."""
import json

import pytest

pytest.importorskip("pyscf")


def _run(tmp_path, xyz, basis, methods):
    from catrina import scf_cli
    f = tmp_path / "m.xyz"
    f.write_text(xyz)
    assert scf_cli.main([str(f), "--method", "rhf", "--basis", basis, "--correlation", methods,
                         "--outdir", str(tmp_path)]) == 0
    return json.loads((tmp_path / "m_rhf_scf.json").read_text())["correlation_methods"]


def test_bccd_two_electrons_is_fci(tmp_path):
    c = _run(tmp_path, "2\nH2\nH 0 0 0\nH 0 0 0.74\n", "cc-pvdz", "bccd(t),fci")
    assert abs(c["bccd(t)"]["e_total"] - c["fci"]["e_total"]) < 1e-8
    assert abs(c["bccd(t)"]["e_triples"]) < 1e-12 and c["bccd(t)"]["t1_norm_brueckner"] < 1e-6


def test_bccd_water_close_to_ccsd(tmp_path):
    c = _run(tmp_path, "3\nw\nO 0 0 0.117\nH 0 0.757 -0.467\nH 0 -0.757 -0.467\n", "6-31g",
             "bccd,ccsd,bccd(t),ccsd(t)")
    assert c["bccd"]["t1_norm_brueckner"] < 1e-5
    assert abs(c["bccd"]["e_total"] - c["ccsd"]["e_total"]) < 3e-3
    assert abs(c["bccd(t)"]["e_total"] - c["ccsd(t)"]["e_total"]) < 1e-3
