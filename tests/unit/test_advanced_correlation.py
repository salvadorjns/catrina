"""LNO-CCSD(T) and CIPSI: the local approximation reaches the canonical (density-fitted) CCSD(T) as the LNO
threshold goes to zero and converges monotonically before; CIPSI with its second-order correction reaches FCI."""
import json

import numpy as np
import pytest

pytest.importorskip("pyscf")

DIMER = ("6\nwater dimer\nO 0 0 0.1173\nH 0 0.7572 -0.4692\nH 0 -0.7572 -0.4692\nO 0 0 3.1\nH 0 0.76 3.69\n"
         "H 0 -0.76 3.69\n")


def _corr(tmp_path, xyz, args):
    from catrina import scf_cli
    f = tmp_path / "m.xyz"
    f.write_text(xyz)
    assert scf_cli.main([str(f), "--method", "rhf", "--point-nucleus", "--outdir", str(tmp_path)] + args) == 0
    r = json.loads((tmp_path / "m_rhf_scf.json").read_text())
    if "correlation_methods" in r:
        return r["correlation_methods"]
    m = args[args.index("--correlation") + 1]
    return {m: r["correlation"]}


def test_lno_ccsd_t_reaches_canonical_pyscf():
    """Same basis, same density fitting: LNO-CCSD(T) at a vanishing threshold = canonical DF-CCSD(T) (4e-8)."""
    pytest.importorskip("pyscf.lno")
    from pyscf import cc, gto, lo, scf
    from pyscf.lno import LNOCCSD_T
    mol = gto.M(atom=[l.split()[0:1] + [list(map(float, l.split()[1:]))] for l in DIMER.splitlines()[2:]],
                basis="6-31g", verbose=0)
    mf = scf.RHF(mol).density_fit().run(conv_tol=1e-11)
    c = cc.CCSD(mf, frozen=2).run(conv_tol=1e-10)
    e_can = c.e_corr + c.ccsd_t()
    lc = lo.PipekMezey(mol, mf.mo_coeff[:, 2:10]).kernel()
    m = LNOCCSD_T(mf, lc, [[i] for i in range(lc.shape[1])], frozen=2)
    m.verbose = 0
    m.lno_thresh = [1e-11, 1e-12]
    m.kernel()
    assert abs(m.e_corr_ccsd_t - e_can) < 1e-6


def test_lno_ccsd_t_route_converges(tmp_path):
    """catrina-scf --correlation lno-ccsd(t): the error against CATRINA's canonical CCSD(T) shrinks with the
    threshold and ends at the density-fitting error (2e-5 for the water dimer)."""
    pytest.importorskip("pyscf.lno")
    can = _corr(tmp_path, DIMER, ["--basis", "6-31g", "--frozen-core", "auto", "--correlation", "ccsd(t)"])
    e_can = can["ccsd(t)"]["e_total"]
    err = {}
    for t in (1e-4, 1e-5, 1e-12):
        r = _corr(tmp_path, DIMER, ["--basis", "6-31g", "--frozen-core", "auto", "--correlation", "lno-ccsd(t)",
                                    "--lno-thresh", str(t)])
        err[t] = abs(r["lno-ccsd(t)"]["e_total"] - e_can)
    assert err[1e-12] < 5e-5
    assert err[1e-4] > err[1e-5] > err[1e-12]


@pytest.mark.parametrize("xyz, basis", [("2\nLiH\nLi 0 0 0\nH 0 0 1.6\n", "6-31g"),
                                        ("2\nN2 stretched\nN 0 0 0\nN 0 0 1.6\n", "sto-3g")])
def test_cipsi_reaches_fci(tmp_path, xyz, basis):
    r = _corr(tmp_path, xyz, ["--basis", basis, "--correlation", "cipsi,fci", "--cipsi-pt2", "1e-6"])
    efci = r["fci"]["e_total"]
    assert 0 <= r["cipsi"]["e_variational"] - efci < 2e-6
    assert abs(r["cipsi"]["e_total"] - efci) < 5e-8
    assert r["cipsi"]["cipsi_history"][-1]["ndet"] > 10


def test_afqmc_agrees_with_fci_within_its_error(tmp_path):
    """Phaseless AFQMC (ipie) for LiH/STO-3G: within four blocking standard errors (plus 1 mEh of phaseless and
    timestep bias) of FCI; the energy is below HF."""
    pytest.importorskip("ipie")
    from pyscf import fci, gto, scf
    from catrina import methods_extra as M
    f = tmp_path / "lih.xyz"
    f.write_text("2\nLiH\nLi 0 0 0\nH 0 0 1.6\n")
    out = tmp_path / "a.json"
    assert M.main(["afqmc", str(f), "--basis", "sto-3g", "--afqmc-blocks", "100", "--json", str(out)]) == 0
    r = json.loads(out.read_text())
    mol = gto.M(atom="Li 0 0 0; H 0 0 1.6", basis="sto-3g", verbose=0)
    efci = fci.FCI(scf.RHF(mol).run()).kernel()[0]
    assert r["e_afqmc"] < r["e_scf"] - 0.01
    assert abs(r["e_afqmc"] - efci) < 4 * r["e_afqmc_error"] + 1e-3
    assert 0 < r["e_afqmc_error"] < 5e-3


def test_dmet_exact_limits_and_chain():
    """DMET (one-shot, FCI solver): one fragment = FCI; two fragments whose impurities span the whole space =
    FCI (both to 1e-7, the chemical-potential fit); one-site fragments of H6 (1.0 A) within 1 mEh of FCI."""
    from pyscf import fci, gto, scf
    from catrina.dmet import DMET
    mol = gto.M(atom="; ".join(f"H 0 0 {i:.1f}" for i in range(6)), basis="sto-3g", verbose=0)
    efci = fci.FCI(scf.RHF(mol).run()).kernel()[0]
    assert abs(DMET(mol, [list(range(6))], log=lambda x: None).kernel() - efci) < 1e-9
    assert abs(DMET(mol, [[0, 1, 2], [3, 4, 5]], log=lambda x: None).kernel() - efci) < 1e-7
    assert abs(DMET(mol, [[i] for i in range(6)], log=lambda x: None).kernel() - efci) < 1e-3


def test_self_consistent_dmet():
    """SC-DMET: the fitted correlation potential reproduces the impurity fragment densities, keeps the
    whole-molecule fragment exact and brings H8 closer to FCI than one-shot DMET."""
    from pyscf import fci, gto, scf
    from catrina.dmet import DMET
    mol = gto.M(atom="; ".join(f"H 0 0 {1.5 * i}" for i in range(8)), basis="sto-3g", verbose=0)
    efci = fci.FCI(scf.RHF(mol).run()).kernel()[0]
    fr = [[0, 1], [2, 3], [4, 5], [6, 7]]
    e1 = DMET(mol, fr, log=lambda x: None).kernel()
    d = DMET(mol, fr, log=lambda x: None)
    e2 = d.self_consistent()
    assert d.sc_converged and d.sc_history[-1]["fit_residual"] < 1e-4
    assert abs(e2 - efci) < 0.6 * abs(e1 - efci)
    assert abs(DMET(mol, [list(range(8))], log=lambda x: None).self_consistent() - efci) < 1e-8
