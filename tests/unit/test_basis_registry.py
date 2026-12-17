import pytest

from catrina import basis_registry as br


def test_dyall_superheavy_with_references():
    basis, prov = br.assign(["Og", "H"], "cc-pVDZ; Og=dyall-v2z")
    og = prov["elements"]["Og"]
    assert og["basis"] == "dyall-v2z" and og["Z"] == 118 and og["lmax"] >= 3
    assert any(r.get("doi") == "10.1007/s00214-012-1172-4" for r in og["references"])
    assert prov["elements"]["H"]["basis"] == "cc-pVDZ"


def test_uncontracted_has_more_shells():
    _, a = br.assign(["Au"], "dyall-v2z")
    _, b = br.assign(["Au"], "dyall-v2z:uncontracted")
    assert b["elements"]["Au"]["uncontracted"] and b["elements"]["Au"]["n_shells"] >= a["elements"]["Au"]["n_shells"]


def test_ecp_basis_refused():
    with pytest.raises(ValueError, match="ECP"):
        br.assign(["Au"], "def2-SVP")


def test_missing_element_refused():
    with pytest.raises(ValueError, match="no functions"):
        br.assign(["Og"], "cc-pVDZ")


def test_names_with_special_characters():
    from catrina import basis_registry
    basis, prov = basis_registry.assign(["O", "H"], "6-31G*")
    assert "O" in basis and "H" in basis
