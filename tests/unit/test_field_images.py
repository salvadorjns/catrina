"""PNG images of planes, volumes and frontier orbitals (catrina.field_images, catrina.orbital_images)."""
import subprocess
import sys

import pytest

pytest.importorskip("skimage")


def _run(*a, cwd):
    return subprocess.run([sys.executable, "-m", "catrina.programs", *a], cwd=cwd, capture_output=True, text=True,
                          check=True)


def test_planes_volumes_and_orbitals(tmp_path):
    (tmp_path / "n2.xyz").write_text("2\nN2\nN 0 0 0\nN 0 0 1.0977\n")
    _run("catrina-scf", "n2.xyz", "--method", "rhf", "--basis", "sto-3g", "--wfx", "--orbital-images", "2",
         "--orbital-plane", "vectors:0,0,0;1,0,0;0,0,1", "--outdir", "hf", cwd=tmp_path)
    orb = tmp_path / "hf" / "n2_rhf_orbitals"
    names = {p.name for p in orb.glob("*_plane.png")}
    assert {"HOMO_plane.png", "HOMO-2_plane.png", "LUMO_plane.png", "LUMO+1_plane.png"} <= names
    assert (orb / "orbitals.json").exists() and list(orb.glob("*_3d.png"))
    r = _run("catrina-field", "plane", "hf/n2_rhf.wfx", "--props", "rho,lap,elf,esp,mo:homo,mo:lumo",
             "--formats", "png", "-o", "f/xz", cwd=tmp_path)
    assert "mo:lumo: skipped" in r.stdout                  # a WFX has no virtual orbitals
    assert (tmp_path / "f" / "xz_plane_lap.png").stat().st_size > 10000
    _run("catrina-field", "cube", "hf/n2_rhf.wfx", "--props", "rho,elf", "--formats", "png", "-o", "f/v",
         cwd=tmp_path)
    assert (tmp_path / "f" / "v_grid_rho_3d.png").exists()
