"""Native .gbw reader against ORCA's own orca_2json export (ORCA 6.0.0)."""
from pathlib import Path

import numpy as np
import pytest

from catrina import orca_gbw as G

D = Path(__file__).resolve().parents[1] / "data" / "gbw"


def test_al3_matches_orca_2json_export_exactly():
    g = G.read(D / "al3.gbw")
    ref = np.load(D / "al3_orca_2json_reference.npz")
    d = G.to_container(g)
    m = d["Molecule"]
    assert m["HFTyp"] == "UHF" and m["Multiplicity"] == 2 and m["Charge"] == 0
    xyz = np.array([a["Coords"] for a in m["Atoms"]]) * 0.5291772083        # ORCA's bohr->angstrom factor
    assert np.abs(xyz - ref["coords_angstrom"]).max() < 1e-12
    coef = np.array([c for a in m["Atoms"] for sh in a["Basis"] for c in sh["Coefficients"]])
    assert np.abs(coef - ref["basis_coefficients"]).max() < 1e-13
    C = np.array([mo["MOCoefficients"] for mo in m["MolecularOrbitals"]["MOs"]])
    assert np.array_equal(C, ref["C"])
    assert np.array_equal([mo["Occupancy"] for mo in m["MolecularOrbitals"]["MOs"]], ref["occ"])
    assert np.array_equal([mo["OrbitalEnergy"] for mo in m["MolecularOrbitals"]["MOs"]], ref["eps"])
    assert np.abs(np.array(m["S-Matrix"]) - ref["S"]).max() < 1e-13           # ORCA's own overlap
    assert np.abs(np.array(m["T-Matrix"]) - ref["T"]).max() < 1e-11
    assert d["CATRINAGbwSource"]["check"]["PASS"]


def test_ch4_orbitals_are_orthonormal_and_wrong_phase_is_detected(monkeypatch):
    g = G.read(D / "ch4.gbw")
    d = G.to_container(g)
    chk = d["CATRINAGbwSource"]["check"]
    assert chk["PASS"] and chk["electrons"] == 10 and chk["op0"]["max_orthonormality_error_occupied"] < 1e-12
    orig = G._orca_phase_order
    monkeypatch.setattr(G, "_orca_phase_order", lambda l: [(i, -s if l == 2 and k == 1 else s)
                                                          for k, (i, s) in enumerate(orig(l))])
    assert not G.to_container(g)["CATRINAGbwSource"]["check"]["PASS"]


def test_clear_errors(tmp_path):
    p = tmp_path / "x.gbw"
    p.write_bytes(b"SYNTHETIC-GBW-PLACEHOLDER h2o")
    with pytest.raises(G.GBWError, match="placeholder"):
        G.read(p)
    p.write_bytes(b"\0" * 10)
    with pytest.raises(G.GBWError, match="too small"):
        G.read(p)


def test_container_roundtrip_through_engine_readers(tmp_path):
    from catrina.engine import core
    out = tmp_path / "ch4_gbw_native.json"
    G.write_container(D / "ch4.gbw", out)
    merged = core.load_orca_json(out)
    atoms, _ = core.recover_atom_basis_records(merged["Molecule"], merged)
    assert core.expected_nao_from_atom_basis(atoms, "6.0.0")["total"] == 35


def test_locate_orca_2json_uses_settings_folder(tmp_path, monkeypatch):
    from catrina.engine import core
    exe = tmp_path / "orca_2json"
    exe.write_text("#!/bin/sh\n")
    exe.chmod(0o755)
    monkeypatch.setenv("ORCA_DIR", str(tmp_path))
    assert str(exe.resolve()) in core.locate_orca_2json()
