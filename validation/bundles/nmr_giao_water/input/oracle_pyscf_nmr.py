import numpy as np
from functools import reduce
from pyscf import lib
from pyscf.prop import nmr
def pyscf_shielding(mf, gauge_orig=None):
    """PySCF-properties NMR with the induced-potential function adapted to batched Krylov vectors."""
    mo_coeff, mo_occ = mf.mo_coeff, mf.mo_occ
    if hasattr(mf, "grids"):
        # PySCF-properties' GIAO xc loop uses one block of all grid points, which must be a multiple of BLKSIZE:
        # pad with zero-weight points far away (no effect on any integral)
        from pyscf.dft.gen_grid import BLKSIZE
        g = mf.grids
        extra = (-len(g.weights)) % BLKSIZE
        if extra:
            g.coords = np.vstack([g.coords, np.full((extra, 3), 1e3)])
            g.weights = np.concatenate([g.weights, np.zeros(extra)])
            g.non0tab = g.make_mask(mf.mol, g.coords)
            g.screen_index = g.non0tab
    vresp = mf.gen_response(singlet=True, hermi=2)
    orbo = mo_coeff[:, mo_occ > 0]; nao, nmo = mo_coeff.shape; nocc = orbo.shape[1]
    def vind(mo1):
        mo1 = mo1.reshape(-1, nmo, nocc)
        dm1 = np.asarray([reduce(np.dot, (mo_coeff, x * 2, orbo.T.conj())) for x in mo1])
        dm1 = np.asarray([d - d.conj().T for d in dm1])
        return lib.einsum("xpq,pi,qj->xij", vresp(dm1), mo_coeff.conj(), orbo).ravel()
    o = nmr.RHF(mf) if mf.__class__.__name__.startswith("RHF") else nmr.RKS(mf)
    o.verbose = 0
    if gauge_orig is not None:
        o.gauge_orig = gauge_orig
    o.cphf = vind
    return o.kernel()
