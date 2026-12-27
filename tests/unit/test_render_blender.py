"""Blender renderer (catrina.render, engine of ALEBRIJE): geometry, scenes, real renders at small sizes, the
current-density streamlines and film, the citations and the correlated natural-orbital files."""
import json
import subprocess
import sys

import numpy as np
import pytest

pytest.importorskip("skimage")
from catrina import render as R                                  # noqa: E402
from catrina.render import scenes as RS                          # noqa: E402

BLENDER = R.find_blender()
needs_blender = pytest.mark.skipif(BLENDER is None, reason="no Blender (catrina-render check)")


def _run(*a, cwd):
    return subprocess.run([sys.executable, "-m", "catrina.programs", *a], cwd=cwd, capture_output=True, text=True,
                          check=True)


def _colourful(path, frac=0.02):
    """Share of pixels that are neither background nor grey (the surfaces are coloured)."""
    from PIL import Image
    a = np.asarray(Image.open(path).convert("RGB"), float)
    sat = a.max(-1) - a.min(-1)
    return float((sat > 40).mean()) > frac


def test_iso_mesh_sphere_and_enclosed_isovalue():
    g = np.linspace(-4, 4, 41)
    X, Y, Z = np.meshgrid(g, g, g, indexing="ij")
    r = np.sqrt(X ** 2 + Y ** 2 + Z ** 2)
    v, f = R.iso_mesh(np.exp(-r), (-4, -4, -4), np.eye(3) * (g[1] - g[0]), np.exp(-2.0))
    rad = np.linalg.norm(v / R.BOHR_A, axis=1)
    assert abs(rad.mean() - 2.0) < 0.02 and rad.std() < 0.02     # smooth sphere of radius 2 bohr
    # a Gaussian orbital: the level that encloses 85 % of psi^2
    psi = np.exp(-0.5 * r ** 2)
    iso = R.enclosed_isovalue(psi, 0.85)
    inside = (psi ** 2)[psi >= iso].sum() / (psi ** 2).sum()
    assert abs(inside - 0.85) < 0.01


def test_camera_frames_all_points():
    P = np.array([[0, 0, -1.5], [0, 0, 1.5], [0.5, 0.3, 0.0]])
    M, axes, d = R.camera_matrix(P, (1920, 1080), lens=70.0)
    c, right, up, back = axes
    assert abs(right @ np.array([0, 0, 1.0])) > 0.9                 # the long axis across the image
    for p in P:                                                      # every point inside the frame
        q = p - M[:3, 3]
        z = -(q @ M[:3, 2])
        assert z > 0 and abs(q @ M[:3, 0]) / z < 18 / 70 and abs(q @ M[:3, 1]) / z < 18 / 70 * 1080 / 1920


def test_streamlines_of_an_atom_are_diatropic():
    # J = B x r / 2 (rigid diamagnetic rotation of the probability current, charge -1 makes it diatropic)
    g = np.linspace(-3, 3, 25)
    X, Y, Z = np.meshgrid(g, g, g, indexing="ij")
    w = np.exp(-(X ** 2 + Y ** 2 + Z ** 2))
    Jg = np.stack([-Y * w, X * w, 0 * w], -1) * 0.5               # B along z: B x r = (-y, x, 0)
    L = RS.streamlines((-3, -3, -3), np.eye(3) * (g[1] - g[0]), Jg, (0, 0, 1), [("He", np.zeros(3))], n_seeds=20)
    assert L and all(l["tropicity"] == 1 for l in L) and sum(l["closed"] for l in L) >= len(L) // 2
    # the opposite circulation is paratropic
    L2 = RS.streamlines((-3, -3, -3), np.eye(3) * (g[1] - g[0]), -Jg, (0, 0, 1), [("He", np.zeros(3))], n_seeds=10)
    assert L2 and all(l["tropicity"] == -1 for l in L2)


def test_citations_of_a_blender_run():
    from types import SimpleNamespace
    from catrina import run_citations as RC
    a = SimpleNamespace(method="rhf", render="blender", current_density=True)
    ess, high, sug = RC.collect(RC.features_from_scf(a, {}))
    assert "ALEBRIJE2026" in ess and "Juselius2004" in high and "Blender" in sug and "blmol2015" in sug
    assert "ALEBRIJE" in RC.format_text("ALEBRIJE2026", 1) and "Barrera" in R.CITATION


def test_correlated_natural_orbitals_written(tmp_path):
    (tmp_path / "h2.xyz").write_text("2\nH2\nH 0 0 0\nH 0 0 0.74\n")
    _run("catrina-scf", "h2.xyz", "--method", "rhf", "--basis", "cc-pvdz", "--correlation", "ccsd", "--outdir", "o",
         cwd=tmp_path)
    wfx = tmp_path / "o" / "h2_rhf_ccsd_natorb.wfx"
    assert wfx.exists() and (tmp_path / "o" / "h2_rhf_ccsd_natorb.molden").exists()
    txt = wfx.read_text()
    n = float(txt.split("<Number of Electrons>")[1].split("</Number of Electrons>")[0])
    assert abs(n - 2.0) < 1e-6
    occ = [float(x) for x in txt.split("<Molecular Orbital Occupation Numbers>")[1].split("</")[0].split()]
    assert 1.9 < occ[0] < 2.0 and 0 < occ[1] < 0.1                 # fractional: a correlated density


@needs_blender
def test_blender_orbitals_volumes_and_current(tmp_path):
    (tmp_path / "n2.xyz").write_text("2\nN2\nN 0 0 0\nN 0 0 1.0977\n")
    small = ["--render", "blender", "--render-resolution", "320x180", "--render-samples", "4"]
    r = _run("catrina-scf", "n2.xyz", "--method", "rhf", "--basis", "sto-3g", "--wfx", "--orbital-images", "1",
             "--orbital-plane", "vectors:0,0,0;1,0,0;0,0,1", *small, "--current-density", "--current-plane",
             "vectors:0,0,0;1,0,0;0,0,1", "--no-current-animation", "--current-film", "--current-film-frames", "3",
             "--current-film-resolution", "160x90", "--outdir", "hf", cwd=tmp_path)
    assert "cite" in r.stdout.lower() and "ALEBRIJE" in r.stdout
    orb = tmp_path / "hf" / "n2_rhf_orbitals"
    meta = json.loads((orb / "orbitals.json").read_text())
    assert meta["render"] == "blender" and not meta["blender"]["missing"]
    for lab in ("HOMO", "HOMO-1", "LUMO", "LUMO+1"):
        p = orb / f"{lab}_blender.png"
        assert p.exists() and _colourful(p), lab
    rec = [o for o in meta["orbitals"] if o["label"] == "LUMO"][0]
    assert rec["isovalue_au"] > 0 and "85 %" in rec["isovalue_rule"]
    j = json.loads((tmp_path / "hf" / "n2_rhf_scf.json").read_text())
    cd = j["current_density"]["blender"]
    assert cd["lines"] > 5 and cd["still"] and cd["film"]
    assert (tmp_path / "hf" / "n2_rhf_current_film.mp4").stat().st_size > 2000
    assert "ALEBRIJE" in (tmp_path / "hf" / "n2_rhf.log").read_text()          # in the citations of the run
    # isosurfaces of the density, Laplacian, ELF and NCI of the WFX
    _run("catrina-field", "cube", "hf/n2_rhf.wfx", "--props", "rho,lap,elf", "--spacing", "0.3", "--formats",
         "blender", "--render-resolution", "320x180", "--render-samples", "4", "-o", "f/v", cwd=tmp_path)
    for nm in ("rho", "lap", "elf"):
        assert _colourful(tmp_path / "f" / f"v_grid_{nm}_blender.png"), nm
    leg = json.loads((tmp_path / "f" / "v_grid_blender.json").read_text())["surfaces"]
    assert "ELF = 0.8" in leg["elf"]


@needs_blender
def test_blender_nci_of_the_water_dimer(tmp_path):
    (tmp_path / "w2.xyz").write_text(
        "6\nwater dimer\nO -1.551007 -0.114520 0.000000\nH -1.934259 0.762503 0.000000\nH -0.599677 0.040712 0.000000\n"
        "O 1.350625 0.111469 0.000000\nH 1.680398 -0.373741 -0.758561\nH 1.680398 -0.373741 0.758561\n")
    _run("catrina-scf", "w2.xyz", "--method", "rhf", "--basis", "sto-3g", "--wfx", "--outdir", "o", cwd=tmp_path)
    _run("catrina-field", "cube", "o/w2_rhf.wfx", "--props", "rdg,sl2rho", "--spacing", "0.15", "--formats",
         "cube,blender", "--render-resolution", "320x180", "--render-samples", "4", "-o", "f/w", cwd=tmp_path)
    p = tmp_path / "f" / "w_grid_sl2rho_blender.png"
    assert p.exists() and _colourful(p, 0.002)
    leg = json.loads((tmp_path / "f" / "w_grid_blender.json").read_text())["surfaces"]
    assert "NCI" in leg["sl2rho"]
    # the cubes again, rendered afterwards (catrina-render cubes / catrina-field render --engine blender)
    (p).unlink()
    _run("catrina-render", "cubes", "f", "--resolution", "320x180", "--samples", "4", cwd=tmp_path)
    assert p.exists()


def test_blender_env_hides_catrina_python_and_libraries():
    """Blender 3.3 on Miztli was 'not found' from catrina-render: the wrapper's PYTHON* and LD_LIBRARY_PATH
    (cluster modules, block2's MKL) reached Blender's own Python and libraries. They are removed for it."""
    from catrina import render as R
    base = {"PATH": "/usr/bin", "PYTHONPATH": "/x", "PYTHONHOME": "/y", "PYTHONNOUSERSITE": "1",
            "LD_LIBRARY_PATH": "/opt/mod/lib:/c/venv/lib", "LD_PRELOAD": "z.so", "HOME": "/h"}
    e = R.blender_env("executable", base)
    assert not any(k.startswith("PYTHON") for k in e) and "LD_LIBRARY_PATH" not in e and "LD_PRELOAD" not in e
    assert e["PATH"] == "/usr/bin" and e["HOME"] == "/h"
    m = R.blender_env("module", base)
    assert m["LD_LIBRARY_PATH"] == "/opt/mod/lib"


def test_find_blender_reports_why_a_candidate_failed(tmp_path, monkeypatch):
    from catrina import render as R
    fake = tmp_path / "blender" / "bin" / "blender"
    fake.parent.mkdir(parents=True)
    fake.write_text("#!/bin/sh\necho 'error while loading shared libraries: libXi.so.6' >&2\nexit 127\n")
    fake.chmod(0o755)
    monkeypatch.setenv("CATRINA_BLENDER", str(fake))
    R.find_blender(refresh=True)
    t = [x for x in R.tried_candidates() if x["cmd"] == str(fake)]
    assert t and "libXi" in t[0]["why"]
