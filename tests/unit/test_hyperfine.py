"""Four-component hyperfine A tensor of hydrogen-like 1s states against the exact Dirac (Breit) value."""
import numpy as np
import pytest

pyscf = pytest.importorskip("pyscf")
from pyscf import gto, lib  # noqa: E402

from catrina import epr  # noqa: E402
from catrina.scf_dirac import DiracSCF  # noqa: E402


@pytest.mark.parametrize("Z,el,tol", [(1, "H", 1e-4), (20, "Ca", 2e-3), (50, "Sn", 1e-2)])
def test_hydrogenic_1s_hyperfine(Z, el, tol):
    exps = list(0.02 * 2.0 ** np.arange(36))
    basis = {el: [[0, [e, 1.0]] for e in exps] + [[1, [e, 1.0]] for e in exps[:22]]}
    mol = gto.M(atom=f"{el} 0.1 -0.2 0.3", basis=basis, charge=Z - 1, spin=1, verbose=0)
    h, S, n2c = DiracSCF(mol).matrices()
    w, U = np.linalg.eigh(S); k = w > 1e-12; X = U[:, k] / np.sqrt(w[k])
    e, c = np.linalg.eigh(X.conj().T @ h @ X)
    nneg = int(np.sum(np.linalg.eigvalsh(S[n2c:, n2c:]) > 1e-12))
    r = epr.a_tensor(mol, (X @ c)[:, [nneg]], S, 0)
    ref = epr.dirac_hyperfine_1s(Z, 1.0, lib.param.LIGHT_SPEED) * epr.EH_MHZ
    assert np.ptp(r["principal_MHz"]) < 1e-6 * ref                    # isotropic (s state)
    assert abs(r["principal_MHz"][0] / ref - 1) < tol
    if Z == 1:
        # hydrogen atom, g_N(1H) = 5.5856946893: 1421.2 MHz (experiment 1420.406 MHz; the difference is the
        # electron anomalous moment and the reduced mass, not included)
        assert abs(r["principal_MHz"][0] * 5.5856946893 - 1420.4) < 2.0
