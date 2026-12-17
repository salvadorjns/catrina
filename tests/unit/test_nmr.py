"""NMR shielding (GIAO and common gauge origin) of CATRINA's RHF/RKS states against PySCF-properties."""
import numpy as np
import pytest
from pyscf import dft, gto, scf

pytest.importorskip("pyscf.prop", reason="pyscf-properties is the independent oracle")
from catrina.nmr import isotropic, shielding
from catrina.scf_native import NativeSCF

WATER = "O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692"


def _oracle(mf, gauge=None):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from oracles.pyscf_nmr import pyscf_shielding
    return pyscf_shielding(mf, gauge)


@pytest.mark.parametrize("gauge", ["giao", [0.0, 0.0, 0.0]])
def test_rhf_shielding(gauge):
    mol = gto.M(atom=WATER, basis="cc-pvdz", verbose=0)
    s = NativeSCF(mol, "rhf"); r = s.kernel()
    m = scf.RHF(mol); m.conv_tol = 1e-12; m.verbose = 0; m.kernel()
    own = shielding(s, r, gauge=gauge)
    assert np.abs(own - _oracle(m, None if gauge == "giao" else gauge)).max() < 1e-4
    assert abs(isotropic(own)[0] - 347.65) < 0.01 if gauge == "giao" else True


@pytest.mark.parametrize("xc", ["lda,vwn", "b3lyp", "pbe"])
def test_giao_xc_matrix_equals_pyscf(xc):
    """The only DFT-specific piece of the GIAO equations (the London derivative of V_xc) against PySCF-properties'
    get_vxc_giao on the same grid (the rest of the RKS path is the RHF path checked above)."""
    from pyscf.dft.gen_grid import BLKSIZE
    from pyscf.prop.nmr import rks as prks
    from catrina.nmr import vxc_giao
    mol = gto.M(atom=WATER, basis="6-31g", verbose=0)
    s = NativeSCF(mol, "rks", xc=xc); r = s.kernel()
    own = vxc_giao(s, np.asarray(r.dm))
    g = s.grids
    extra = (-len(g.weights)) % BLKSIZE
    if extra:                                    # PySCF-properties needs a multiple of BLKSIZE points
        g.coords = np.vstack([g.coords, np.full((extra, 3), 1e3)])
        g.weights = np.concatenate([g.weights, np.zeros(extra)])
        g.non0tab = g.make_mask(mol, g.coords); g.screen_index = g.non0tab
    ref = prks.get_vxc_giao(s.ni, mol, g, xc, np.asarray(r.dm))
    assert np.abs(own - ref).max() < 1e-10


def test_rks_giao_translation_invariance():
    """GIAO shieldings of a density functional do not depend on where the molecule is placed (the xc London term
    with the wrong sign breaks this by hundreds of ppm)."""
    def iso(shift):
        atoms = [["O", np.array([0, 0, 0.1173]) + shift], ["H", np.array([0, 0.7572, -0.4692]) + shift],
                 ["H", np.array([0, -0.7572, -0.4692]) + shift]]
        mol = gto.M(atom=atoms, basis="6-31g", verbose=0)
        s = NativeSCF(mol, "rks", xc="pbe"); r = s.kernel()
        return isotropic(shielding(s, r))
    assert np.abs(iso(np.zeros(3)) - iso(np.array([4.0, -3.0, 2.0]))).max() < 1e-4
