"""The AIMAll-style QTAIM summary (.sum layout) and the AIMAll-style commands (catrina-qb/studio/sum/ext/int/util)."""
import json
import math
import re

import numpy as np
import pytest

from catrina import aim_summary as AS
from catrina import engine_report as ER
from catrina import launchers as LA


def _fixture(tmp_path, extended=True):
    """A small, self-consistent set of artifacts: H2O-like with 3 NACPs, 2 BCPs and 2 bond paths."""
    art = tmp_path / "w_catrina_v1.0.0_artifacts"
    sd = art / "qtaim_x2c_projected_dhf"
    sd.mkdir(parents=True)
    xyz = np.array([[0, 0, 0.221], [0, 1.4305, -0.8863], [0, -1.4305, -0.8863]])
    N = [8.8207, 0.5897, 0.5896]
    LI = [7.9872, 0.1657, 0.1657]
    atoms = []
    for i, (e, n, li) in enumerate(zip("OHH", N, LI)):
        atoms.append({"label": f"{e}{i + 1}", "element": e, "position_bohr": xyz[i].tolist(), "population_e": n,
                      "charge_e": [8, 1, 1][i] - n, "L_A": 1e-5 * (i - 1), "LI": li, "G_A": [73.77, .47, .47][i],
                      "K_A": [73.77, .47, .47][i], "percent_loc": 100 * li / n})
    (sd / "atomic_properties.json").write_text(json.dumps({"atoms": atoms, "metadata": {
        "qc": {"electron_number_target": 10.0, "PASS_electron_number": True}, "property_meta": {}}}))
    (sd / "delocalization_pairs.csv").write_text(
        "atom_i,atom_j,element_i,element_j,distance_bohr,DI,DI_over_2\n0,1,O,H,1.81,0.8335,0.41675\n"
        "0,2,O,H,1.81,0.8335,0.41675\n1,2,H,H,2.86,0.0144,0.0072\n")
    ncp, bcp = [], []
    cps = []
    for i in range(3):
        cps.append({"cp_id": f"NCP_{i}", "type": "NCP", "atoms": [i, i], "rank": 3, "signature": -3,
                    "position_bohr": xyz[i].tolist(), "rho": 10.0 + i, "laplacian": -100.0, "gradient_norm": 1e-12,
                    "eigenvalues": [-50.0, -49.0, -48.0]})
    paths = []
    for j in (1, 2):
        mid = ((xyz[0] + xyz[j]) / 2 * 0.9).tolist()
        cps.append({"cp_id": f"BCP_{j}", "type": "BCP", "atoms": [0, j], "rank": 3, "signature": -1,
                    "position_bohr": mid, "rho": 0.379, "laplacian": -2.577, "gradient_norm": 1e-11,
                    "eigenvalues": [-1.668, -1.603, 0.694], "ellipticity": 0.0404,
                    "G_lagrangian_kinetic": 0.0924, "K_hamiltonian_kinetic": 0.7367,
                    "V_potential_local_virial_NR": -0.829})
        pts = [(xyz[0] + (xyz[j] - xyz[0]) * t).tolist() for t in np.linspace(0, 1, 40)]
        paths.append({"atoms": [0, j], "points_bohr": pts, "bcp": f"BCP_{j}"})
    (sd / "critical_point_properties.json").write_text(json.dumps({"records": cps}))
    raw = [{"cp_type": c["type"], "atoms": c["atoms"], "position": c["position_bohr"], "rho": c["rho"],
            "eigenvalues": c["eigenvalues"], "eigenvectors": np.eye(3).tolist(), "gradient_norm": 1e-12,
            "laplacian": c["laplacian"], "rank": 3, "signature": c["signature"]} for c in cps]
    (sd / "critical_points.json").write_text(json.dumps(raw))
    (sd / "molecular_graph.json").write_text(json.dumps({"bond_paths": paths}))
    (sd / "ias_surface_properties.json").write_text(json.dumps({"per_pair": [
        {"pair": [0, 1], "surface_area_bohr2": 12.5, "triangles": 100},
        {"pair": [0, 2], "surface_area_bohr2": 12.5, "triangles": 100}]}))
    if extended:
        (sd / "extended_atomic_properties.json").write_text(json.dumps({"atoms": {
            str(i): {"R+1": 1.0 + i, "R+2": 2.0 + i,
                     "electronic_quadrupole_tensor_nucleus_centered": [[-0.4, 0, 0], [0, 0.35, 0], [0, 0, 0.05]]}
            for i in range(3)}}))
    (art / "w_execution.log").write_text(
        "[2026-01-01 10:00:00][INIT] Starting CATRINA\n"
        "[2026-01-01 10:00:01][CHECK] Molecule built: natm=3 nao=7 nelec=10 spin=0\n"
        "[2026-01-01 10:00:02][OK] 4c RDHF production convergence PASS using guess='x', E=-76.000000000000 Ha\n"
        "[2026-01-01 10:00:03][QTAIM] QTAIM DENSITY PROVENANCE: positive-energy part\n")
    return art, sd


def test_sections_and_number_format(tmp_path):
    art, sd = _fixture(tmp_path)
    text = "\n".join(AS.build(art, sd, "w"))
    for head in ("Nuclear Charges and Cartesian Coordinates:", "Some Atomic Properties:",
                 "Electron Density Critical Point Analysis of Molecular Structure:",
                 "Bond Path Angles and Corresponding Geometric Bond Angles:",
                 "Atomic Electron Populations, Localization and Delocalization Data:",
                 "More Atomic Electron Populations, Localization and Delocalization Data:",
                 "Atomic Electron Pair Contributions:", "Diatomic Electron Pair Contributions and Delocalization Data:",
                 "Atomic Dipole Moments:", "Atomic Traceless Quadrupole Moment Tensors:", "Atomic Radial Moments:",
                 "Atomic Electronic Spin Populations:", "Section checklist"):
        assert head in text, head
    assert "(3,-3) NACP O1" in text and "(3,-1) BCP O1 H2" in text
    assert re.search(r"CP# 4 +Coords = ", text) and re.search(r"Rho = +3\.7900000000E-01", text)
    assert "Poincare-Hopf Relationship is Satisfied" in text
    assert "NumNACP + NumNNACP - NumBCP + NumRCP - NumCCP =      1" in text
    assert "(Bonded)" in text
    # honest: what the relativistic branch does not validate is declared, not invented
    assert "Not available in this run" in text and "NOT_VALIDATED" in text


def test_d2_identities(tmp_path):
    art, sd = _fixture(tmp_path)
    D = AS.Data(art, sd)
    pop, P, dI = AS.populations_block(D)
    L = AS.d2_block(D, P, dI)
    tot = [l for l in L if l.startswith("Total")][0].split()
    d2mol = float(tot[3])
    n = D.N.sum()
    # the defining formulas of AIMAll: D2(A,A) = (N^2 - LI)/2 ; D2(A,A') = (N(A) N(A') - DI(A,A')/2)/2
    LI = np.array([a["LI"] for a in D.atoms])
    d2aa = 0.5 * (D.N ** 2 - LI)
    d2ap = 0.5 * (D.N * (n - D.N) - (D.N - LI))
    assert abs(d2mol - (d2aa + d2ap).sum()) < 1e-6 * abs(d2mol)


def test_bond_path_geometry(tmp_path):
    art, sd = _fixture(tmp_path)
    text = "\n".join(AS.build(art, sd, "w", only=("cp", "counts", "angles")))
    # a straight path: BPL equals the geometric length of the path, GBL_II the nuclear distance
    m = re.search(r"BPL = +([0-9.E+-]+) =", text)
    assert abs(float(m.group(1)) - math.dist([0, 0, 0.221], [0, 1.4305, -0.8863])) < 1e-3
    ang = re.search(r"H2 +O1 +H3 +([0-9.]+) +([0-9.]+) +([0-9.]+)", text)
    assert ang and abs(float(ang.group(1)) - float(ang.group(3))) < 1e-4  # straight paths: BPA == GBA_II


def test_quadrupole_convention_is_aimall(tmp_path):
    art, sd = _fixture(tmp_path)
    L = AS.build(art, sd, "w", only=("multipoles",))
    row = next(l for l in L if l.startswith("O1") and "E+" in l and l.count("E") == 6)
    xx = float(row.split()[1])
    assert abs(xx - 2 * -0.4) < 1e-9          # AIMAll Q = -(3M - I trM) = 2 x the engine's -1/2(3M - I trM)
    without = AS.build(art, sd, "w", only=("multipoles",))
    assert "Atomic Radial Distortion" in "\n".join(without)


def test_without_extended_suite_says_how_to_get_it(tmp_path):
    art, sd = _fixture(tmp_path, extended=False)
    text = "\n".join(AS.build(art, sd, "w", only=("multipoles",)))
    assert "--qtaim-atomic-multipoles" in text


def test_engine_qtaim_log_embeds_the_summary(tmp_path):
    art, sd = _fixture(tmp_path)
    inp = tmp_path / "w.xyz"
    inp.write_text("3\n\nO 0 0 0\nH 0 0 1\nH 0 1 0\n")
    (art / "results_index.json").write_text(json.dumps({"states": {"qtaim_x2c_projected_dhf": {}}}))
    files = ER.write_engine_logs(inp, type("A", (), {"basis": "sto-3g"})(), artifacts=art, base="w", argv=["catrina-engine"])
    q = (tmp_path / "w_qtaim.log").read_text()
    assert "Electron Density Critical Point Analysis" in q and "Atomic Electron Pair Contributions" in q
    assert "Molecular energy E(Mol) from the four-component SCF" in q and "-7.6000000000E+01" in q


# ------------------------------------------------------------------------------------------ commands
def test_display_detection(monkeypatch):
    for k in ("DISPLAY", "WAYLAND_DISPLAY", "CATRINA_NO_GUI", "SSH_CONNECTION"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(LA.sys, "platform", "linux")
    assert not LA.has_display()
    monkeypatch.setenv("DISPLAY", "localhost:10.0")        # ssh -X
    assert LA.has_display()
    monkeypatch.setenv("CATRINA_NO_GUI", "1")
    assert not LA.has_display()


def test_studio_without_display_does_not_crash(monkeypatch, capsys):
    for k in ("DISPLAY", "WAYLAND_DISPLAY"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(LA.sys, "platform", "linux")
    assert LA.studio([]) == 2
    assert "no graphical display" in capsys.readouterr().err


def test_sum_ext_int_read_a_finished_run(tmp_path, capsys):
    art, sd = _fixture(tmp_path)
    assert LA.sum_([str(art)]) == 0
    s = (tmp_path / "w.sum").read_text()
    assert "Nuclear Charges and Cartesian Coordinates:" in s and "Section checklist" in s
    assert LA.ext([str(tmp_path / "w.xyz")]) == 0
    out = capsys.readouterr().out
    assert "CP# 4" in out and "Atomic Electron Pair" not in out
    assert LA.int_([str(sd), "--stdout"]) == 0
    out = capsys.readouterr().out
    assert "Atomic Electron Pair Contributions:" in out and "CP# 1" not in out
    assert LA.sum_([str(tmp_path / "nothing")]) == 1


def test_util_dispatch_help(capsys):
    assert LA.util([]) == 0
    assert "convert" in capsys.readouterr().out
    assert LA.util(["nonsense"]) == 2
