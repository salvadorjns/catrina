"""TREXIO and QCSchema: the SCF energy rebuilt from a TREXIO file by the TREXIO library alone equals CATRINA's
(closed and open shell), and catrina-scf results pass MolSSI's QCSchema models."""
import json

import pytest

pytest.importorskip("pyscf")


def _scf(tmp_path, name, xyz, args):
    from catrina import scf_cli
    f = tmp_path / f"{name}.xyz"
    f.write_text(xyz)
    assert scf_cli.main([str(f), "--point-nucleus", "--outdir", str(tmp_path)] + args) == 0
    m = args[args.index("--method") + 1]
    return json.loads((tmp_path / f"{name}_{m}_scf.json").read_text()), tmp_path / f"{name}_{m}_scf.json"


@pytest.mark.parametrize("name, xyz, args", [
    ("w", "3\nwater\nO 0 0 0.117\nH 0 0.757 -0.467\nH 0 -0.757 -0.467\n", ["--method", "rhf", "--basis", "cc-pvdz"]),
    ("oh", "2\nOH\nO 0 0 0\nH 0 0 0.97\n", ["--method", "uhf", "--multiplicity", "2", "--basis", "6-31g"])])
def test_trexio_energy_from_the_file_alone(tmp_path, name, xyz, args):
    pytest.importorskip("trexio")
    from catrina import interop as I
    from catrina.structure_tools import convert_main
    r, _ = _scf(tmp_path, name, xyz, args)
    molden = tmp_path / f"{name}_scf.molden"
    assert molden.exists(), sorted(p.name for p in tmp_path.iterdir())
    out = tmp_path / f"{name}.h5"
    assert convert_main([str(molden), "--trexio", str(out)]) == 0
    chk = I.trexio_energy(out)
    assert chk["e_tot"] == pytest.approx(r["e_tot"], abs=1e-7)
    assert chk["orthonormality_error"] < 1e-8
    assert chk["unrestricted"] == (args[1] == "uhf")


def test_qcschema_atomic_result(tmp_path):
    pytest.importorskip("qcelemental")
    from catrina import interop as I
    from catrina.structure_tools import convert_main
    r, path = _scf(tmp_path, "w", "3\nwater\nO 0 0 0.117\nH 0 0.757 -0.467\nH 0 -0.757 -0.467\n",
                   ["--method", "rks", "--xc", "pbe0", "--basis", "def2-svp"])
    m = I.validate_qcschema(I.qcschema_result(path))
    assert m.return_result == pytest.approx(r["e_tot"], abs=1e-12)
    assert m.model.method == "pbe0" and m.model.basis == "def2-svp"
    assert m.molecule.get_molecular_formula() == "H2O"
    assert m.properties.nuclear_repulsion_energy == pytest.approx(r["e_nuc"], abs=1e-12)
    assert convert_main([str(path), "--qcschema", str(tmp_path / "q.json")]) == 0
    assert json.loads((tmp_path / "q.json").read_text())["provenance"]["creator"] == "CATRINA"

