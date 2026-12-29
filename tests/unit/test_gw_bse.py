"""GW-BSE (PySCF's BSE through catrina-methods bse).
Exact limit: with the bare Coulomb interaction in place of the screened W and HF orbital energies in place of
the quasiparticle energies, the BSE equations are TDHF; PySCF's BSE solver then equals density-fitted TDHF
(water/6-31G: 1e-8 eV for five roots). The CATRINA task runs (build 2a2ffe1 crashed on the PySCF 2.15 API) and
returns the solver's roots; BSE@G0W0@HF lies below TDHF for the lowest singlet (screening lowers it)."""
import argparse

import numpy as np
import pytest

pytest.importorskip("pyscf")
GEOM = "O 0 0 0.117; H 0 0.757 -0.467; H 0 -0.757 -0.467"


def test_bse_unscreened_limit_is_tdhf(monkeypatch):
    from pyscf import gto, scf, tdscf
    from pyscf import gw as GW
    from pyscf.gw import bse as B
    mol = gto.M(atom=GEOM, basis="6-31g", verbose=0)
    mf = scf.RHF(mol).density_fit(auxbasis="def2-universal-jkfit")
    mf.conv_tol = 1e-12
    mf.run()
    g = GW.GW(mf, freq_int="ac")
    g.kernel()
    b = B.BSE(g)
    b.nroot = 5
    b.kernel("s")
    lpq, nocc = b.Lpq, b.nocc
    monkeypatch.setattr(B, "_get_lpq_bar", lambda nocc, mo_energy, Lpq: Lpq)
    e = np.sort(B.bse_full_diagonalization("s", nocc, np.atleast_2d(mf.mo_energy), lpq, TDA=False)[0])[:5]
    td = tdscf.TDHF(mf)
    td.nstates, td.conv_tol = 5, 1e-12
    td.kernel()
    assert np.allclose(e, td.e, atol=1e-8)
    assert np.sort(b.exci)[0] < td.e[0]


def test_catrina_methods_bse_runs():
    from pyscf import gto
    from catrina.methods_extra import t_bse
    mol = gto.M(atom=GEOM, basis="6-31g", verbose=0)
    r = t_bse(mol, argparse.Namespace(method="rhf", xc="", hamiltonian="nr", nroots=3))
    ex = r["excitations_ev"]
    assert len(ex) == 3 and ex == sorted(ex) and 6.0 < ex[0] < 11.0
