"""COSMO-SAC: cavity of water (43 A^2, 25 A^3 with Klamt radii), pure-component limit, Gibbs-Duhem
consistency (to O(h^2) of the finite differences), and the sign of methanol-water non-ideality."""
import numpy as np
import pytest

pytest.importorskip("pyscf")


def test_cosmosac_consistency():
    from pyscf import gto
    from catrina import cosmosac as CS
    w = CS.component(gto.M(atom="O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587", basis="def2-svp", verbose=0),
                     basis="def2-svp")
    m = CS.component(gto.M(atom="""C -0.046 0.663 0; O -0.046 -0.756 0; H -1.087 0.975 0; H 0.433 1.070 0.890;
H 0.433 1.070 -0.890; H 0.869 -1.053 0""", basis="def2-svp", verbose=0), basis="def2-svp")
    assert w["area"] == pytest.approx(43.0, abs=2.0) and w["volume"] == pytest.approx(25.5, abs=1.5)
    assert abs(CS.ln_gamma([m, w], [1 - 1e-10, 1e-10])[0]) < 1e-8
    x, h = 0.4, 1e-3
    d = (CS.ln_gamma([m, w], [x + h, 1 - x - h]) - CS.ln_gamma([m, w], [x - h, 1 - x + h])) / (2 * h)
    assert abs(x * d[0] + (1 - x) * d[1]) < 1e-4 * abs(x * d[0])
    assert 0 < CS.ln_gamma_inf(m, w) < 1.5                                  # experiment: 0.47


def test_cosmosac_dsp_classes_and_consistency():
    """COSMO-SAC-dsp from PySCF surfaces: hydrogen-bond classes and dispersion flags of Bell et al.'s rules,
    pure-component limit and Gibbs-Duhem consistency of the three-profile model."""
    from pyscf import gto
    from catrina import cosmosac as CS
    wat = gto.M(atom="O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587", basis="def2-svp", verbose=0)
    met = gto.M(atom="""C -0.046 0.663 0; O -0.046 -0.756 0; H -1.087 0.975 0; H 0.433 1.070 0.890;
H 0.433 1.070 -0.890; H 0.869 -1.053 0""", basis="def2-svp", verbose=0)
    w = CS.component(wat, basis="def2-svp", model="dsp")
    m = CS.component(met, basis="def2-svp", model="dsp")
    assert w["disp_flag"] == "H2O" and m["disp_flag"] == "HB-DONOR-ACCEPTOR"
    hb, _, ekb = CS.atom_classes(m["surface"]["symbols"], m["surface"]["X"])
    assert hb == ["NHB", "OH", "NHB", "NHB", "NHB", "OH"] and abs(ekb - (115.7023 + 95.6184 + 19.3477) / 3) < 1e-9
    for c in (w, m):
        assert abs(c["p_nhb"].sum() + c["p_oh"].sum() + c["p_ot"].sum() - c["area"]) < 1e-8
    assert abs(CS.ln_gamma([m, w], [1 - 1e-10, 1e-10])[0]) < 1e-8
    x, h = 0.4, 1e-3
    d = (CS.ln_gamma([m, w], [x + h, 1 - x - h]) - CS.ln_gamma([m, w], [x - h, 1 - x + h])) / (2 * h)
    assert abs(x * d[0] + (1 - x) * d[1]) < 1e-4 * abs(x * d[0])


def test_cosmosac_dsp_against_nist_reference():
    """Bell et al.'s NIST reference ln gamma (needs CATRINA_COSMOSAC_ROOT = a clone of usnistgov/COSMOSAC)."""
    import os
    import sys
    root = os.environ.get("CATRINA_COSMOSAC_ROOT", "/tmp/ext/COSMOSAC")
    if not os.path.exists(f"{root}/profiles/validation_data.zip"):
        pytest.skip("NIST COSMOSAC clone not available")
    pytest.importorskip("pandas")
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "tools"))
    import cosmosac_bell_check as B
    e = B.run(root, 60)
    assert e["total"] < 2e-4 and e["comb"] < 1e-5 and e["disp"] < 1e-12
