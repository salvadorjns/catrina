"""Interacting quantum atoms (nonrelativistic): Poisson solver, closure, limits and consistency checks."""
import numpy as np
import pytest

pyscf = pytest.importorskip("pyscf")
from pyscf import gto, scf  # noqa: E402

from catrina import iqa  # noqa: E402

LIH = "Li 0 0 0; H 0 0 3.015"


def _iu(n):
    return np.triu_indices(n, 1)


def test_real_harmonics_orthonormal():
    g = iqa.MolecularGrid(gto.M(atom="He 0 0 0", basis="sto-3g", verbose=0), "coarse")
    S = (g.Yang * g.wang[:, None]).T @ g.Yang
    assert np.max(np.abs(S - np.eye(len(S)))) < 1e-12


def test_poisson_gaussian_and_linearity():
    """Off-centre normalized Gaussian: V = erf(sqrt(a) r)/r analytically; splitting the source is exact (linear)."""
    from scipy.special import erf
    mol = gto.M(atom="O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692", basis="sto-3g", verbose=0)
    g = iqa.MolecularGrid(mol, "coarse")
    a, c = 1.3, np.array([0.3, 0.2, -0.4])
    r = np.linalg.norm(g.coords - c, axis=1)
    f = (a / np.pi) ** 1.5 * np.exp(-a * r ** 2)
    V = g.potential(f)
    e = np.sum(g.weights * f * (V - erf(np.sqrt(a) * r) / r))
    assert abs(e) < 1e-5
    Vs = g.potential(g.cell * f[:, None]).sum(axis=1)
    assert np.max(np.abs(Vs - V)) < 1e-7


def test_one_electron_has_no_electron_repulsion():
    """H2+ (one electron): classical and exchange terms cancel pair by pair; closure against UHF."""
    mol = gto.M(atom="H 0 0 0; H 0 0 2.0", unit="Bohr", basis="6-31g", charge=1, spin=1, verbose=0)
    mf = scf.UHF(mol).run(conv_tol=1e-11)
    for part in ("qtaim", "becke"):
        r = iqa.iqa(mol, mo_coeff=mf.mo_coeff, mo_occ=mf.mo_occ, e_ref=mf.e_tot, partition=part, level="coarse",
                    log=None)
        assert np.max(np.abs(r.Vcl + r.Vxc)) < 1e-8
        assert abs(r.closure_error) < 2e-5
        assert abs(r.N[0] - 0.5) < 1e-4 and abs(r.E_self[0] - r.E_self[1]) < 1e-6


@pytest.fixture(scope="module")
def lih_rhf():
    mol = gto.M(atom=LIH, unit="Bohr", basis="6-31g", verbose=0)
    return mol, scf.RHF(mol).run(conv_tol=1e-11)


def test_rhf_closure_and_analytic_row_sums(lih_rhf):
    mol, mf = lih_rhf
    for part in ("qtaim", "becke"):
        r = iqa.iqa(mol, mo_coeff=mf.mo_coeff, mo_occ=mf.mo_occ, e_ref=mf.e_tot, partition=part, level="coarse",
                    log=None)
        assert abs(r.closure_error) < 5e-5, part
        assert abs(r.checks["electron_count_error"]) < 1e-5
        assert r.checks["classical_row_sums_poisson_vs_analytic_max_abs"] < 2e-4
        assert r.checks["exchange_row_sums_poisson_vs_analytic_max_abs"] < 1e-4
        if part == "qtaim":
            assert r.checks["L_max_abs"] < 5e-3                       # zero-flux basins: L_A -> 0
            assert 0.85 < r.info["Z"][0] - r.N[0] < 0.95                 # Li+ H- character (q(Li) ~ +0.9)
            assert r.E_int[0, 1] < 0


@pytest.mark.slow
def test_correlated_route_reproduces_determinant(lih_rhf):
    """The RDM route fed with the HF 1-RDM and 2-RDM must give the determinant route's terms."""
    mol, mf = lih_rhf
    n = mf.mo_coeff.shape[1]
    d1 = np.diag(mf.mo_occ)
    occ = mf.mo_occ / 2
    d2 = (4 * np.einsum("p,r,pq,rs->pqrs", occ, occ, np.eye(n), np.eye(n))
          - 2 * np.einsum("p,q,ps,qr->pqrs", occ, occ, np.eye(n), np.eye(n)))
    a = iqa.iqa(mol, mo_coeff=mf.mo_coeff, mo_occ=mf.mo_occ, e_ref=mf.e_tot, partition="becke", level="coarse",
                log=None)
    b = iqa.iqa(mol, orbitals=mf.mo_coeff, rdm1=d1, rdm2=d2, e_ref=mf.e_tot, partition="becke", level="coarse",
                log=None)
    assert np.max(np.abs(a.Vxc - b.Vxc)) < 1e-7
    assert np.max(np.abs(a.E_self - b.E_self)) < 1e-7
    assert np.max(np.abs(a.DI - b.DI)) < 1e-7


@pytest.mark.slow
def test_fci_closure(lih_rhf):
    mol, mf = lih_rhf
    r, e = iqa.iqa_correlated(mol, mf, "fci", partition="qtaim", level="coarse", log=lambda *_: None)
    assert abs(r.closure_error) < 5e-5
    assert abs(r.E_ref - e) < 1e-12


@pytest.mark.slow
def test_ccsd_closure_water():
    mol = gto.M(atom="O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692", basis="sto-3g", verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-11)
    r, e = iqa.iqa_correlated(mol, mf, "ccsd", partition="becke", level="coarse", log=lambda *_: None)
    assert abs(r.closure_error) < 5e-5
    assert abs(r.E_int[1, 2] - r.E_int[0, 1]) > 0.1                      # O-H bonded, H...H not


def test_kohn_sham_amalgamated_closure():
    mol = gto.M(atom=LIH, unit="Bohr", basis="6-31g", verbose=0)
    for xc in ("lda,vwn", "b3lyp"):
        mf = scf.RKS(mol).set(xc=xc).run(conv_tol=1e-11)
        r = iqa.iqa(mol, mo_coeff=mf.mo_coeff, mo_occ=mf.mo_occ, xc=xc, e_ref=mf.e_tot, partition="becke",
                    level="coarse", log=None)
        assert abs(r.closure_error) < 5e-5, xc
        assert np.allclose(r.Vxc[0, 1], r.Vx_exact[0, 1])                 # interatomic = exact KS exchange
    with pytest.raises(NotImplementedError):
        mf = scf.RKS(mol).set(xc="camb3lyp").run()
        iqa.iqa(mol, mo_coeff=mf.mo_coeff, mo_occ=mf.mo_occ, xc="camb3lyp", partition="becke", level="coarse",
                log=None)


def test_dissociation_limit():
    """Triplet H2 at 12 bohr: E_int -> 0 and each self energy -> the UHF energy of an H atom."""
    mol = gto.M(atom="H 0 0 0; H 0 0 12", unit="Bohr", basis="6-31g", spin=2, verbose=0)
    mf = scf.UHF(mol).run(conv_tol=1e-11)
    atom = gto.M(atom="H 0 0 0", basis="6-31g", spin=1, verbose=0)
    eh = scf.UHF(atom).run(conv_tol=1e-11).e_tot
    r = iqa.iqa(mol, mo_coeff=mf.mo_coeff, mo_occ=mf.mo_occ, e_ref=mf.e_tot, partition="qtaim", level="coarse",
                log=None)
    assert abs(r.E_int[0, 1]) < 1e-4
    assert abs(r.E_self[0] - eh) < 5e-5


def test_single_atom_is_the_whole_energy():
    mol = gto.M(atom="Ne 0 0 0", basis="6-31g", verbose=0)
    mf = scf.RHF(mol).run()
    r = iqa.iqa(mol, mo_coeff=mf.mo_coeff, mo_occ=mf.mo_occ, e_ref=mf.e_tot, partition="qtaim", level="normal",
                log=None)
    assert abs(r.E_self[0] - mf.e_tot) < 5e-5           # radial quadrature of the Ne core


def test_relativistic_iqa_fails_closed():
    mol = gto.M(atom="H 0 0 0; H 0 0 1.4", unit="Bohr", basis="sto-3g", verbose=0)
    mf = scf.RHF(mol).run()
    with pytest.raises(NotImplementedError):
        iqa.iqa(mol, mo_coeff=mf.mo_coeff, mo_occ=mf.mo_occ, hamiltonian="x2c1e", log=None)


def test_cli_iqa(tmp_path):
    import json
    from catrina import scf_cli
    xyz = tmp_path / "lih.xyz"
    xyz.write_text("2\n\nLi 0 0 0\nH 0 0 1.5955\n")
    assert scf_cli.main([str(xyz), "--basis", "sto-3g", "--method", "rhf", "--point-nucleus", "--iqa", "becke",
                         "--iqa-grid", "coarse", "--outdir", str(tmp_path)]) == 0
    out = json.loads((tmp_path / "lih_rhf_scf.json").read_text())
    assert abs(out["iqa"]["closure_error"]) < 5e-5
    with pytest.raises(SystemExit):
        scf_cli.main([str(xyz), "--basis", "sto-3g", "--method", "rhf", "--hamiltonian", "zora", "--iqa", "qtaim",
                      "--outdir", str(tmp_path)])
