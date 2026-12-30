"""Corrections to PySCF(-properties) applied only while CATRINA calls the affected routine."""
from __future__ import annotations

from contextlib import contextmanager

import numpy as np


def uhf_nmr_gen_vind(mf, mo_coeff, mo_occ):
    """PySCF 2.15's UHF-NMR response (used also by its UHF/UKS g tensor) stacks (3, nmo, n_alpha) with
    (3, nmo, n_beta) along the wrong axis and fails whenever n_alpha != n_beta; this is the same response with
    the blocks flattened first (checked: CATRINA's own open-shell GIAO shielding, tests/unit/test_nmr_open_shell)."""
    vresp = mf.gen_response(hermi=2)
    oa, ob = mo_coeff[0][:, mo_occ[0] > 0], mo_coeff[1][:, mo_occ[1] > 0]
    na, nb, nmo = oa.shape[1], ob.shape[1], mo_coeff[0].shape[1]

    def vind(mo1):
        a = mo1[:, :na * nmo].reshape(-1, nmo, na)
        b = mo1[:, na * nmo:].reshape(-1, nmo, nb)
        dm = np.asarray(([d - d.conj().T for d in (mo_coeff[0] @ x @ oa.T.conj() for x in a)],
                         [d - d.conj().T for d in (mo_coeff[1] @ x @ ob.T.conj() for x in b)]))
        v = vresp(dm)
        va = np.asarray([mo_coeff[0].T.conj() @ x @ oa for x in v[0]]).reshape(len(a), -1)
        vb = np.asarray([mo_coeff[1].T.conj() @ x @ ob for x in v[1]]).reshape(len(b), -1)
        return np.hstack((va, vb)).ravel()
    return vind


@contextmanager
def uhf_nmr_response():
    from pyscf.prop.nmr import uhf as NU
    old = NU.gen_vind
    NU.gen_vind = uhf_nmr_gen_vind
    try:
        yield
    finally:
        NU.gen_vind = old
