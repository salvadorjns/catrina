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
