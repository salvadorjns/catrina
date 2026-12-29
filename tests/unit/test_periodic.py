"""Periodic systems (catrina.periodic): the molecular limit of a large box and the LDA band structure of silicon."""
import numpy as np
import pytest

from catrina import periodic as P


def test_molecule_in_a_box_tends_to_the_molecule():
    """H2 in cubic boxes: PBE equals the molecular PBE energy to 1e-5 Eh; HF (Ewald-corrected exchange) approaches
    the molecular energy as L^-3 (the error falls by 8 when the box doubles)."""
    from ase import Atoms
    from pyscf import dft, gto, scf
    mol = gto.M(atom="H 0 0 0; H 0 0 0.74", basis="cc-pvdz", verbose=0)
    e_hf, e_pbe = scf.RHF(mol).run().e_tot, dft.RKS(mol).set(xc="pbe").run().e_tot
    err = {}
    for L in (10.0, 20.0):
        at = Atoms("H2", positions=[(0, 0, 0), (0, 0, 0.74)], cell=np.eye(3) * L, pbc=True)
        c = P.build_cell(at, "cc-pvdz")
        err[L] = (P.run_scf(c, "rhf", kmesh=(1, 1, 1)).e_tot - e_hf,
                  P.run_scf(c, "rks", "pbe", (1, 1, 1)).e_tot - e_pbe)
    assert abs(err[10.0][1]) < 1e-5 and abs(err[20.0][1]) < 1e-5
    assert abs(err[20.0][0]) < 3e-4
    assert err[10.0][0] / err[20.0][0] == pytest.approx(8.0, rel=0.15)


def test_silicon_lda_band_structure(tmp_path):
    """Si (diamond, a = 5.431 A), LDA/GTH-DZVP, 3x3x3 k-mesh: indirect gap near 0.5 eV (the LDA value), direct gap
    at Gamma near 2.55 eV, 8 valence electrons in the DOS, valence band width near 12 eV."""
    import json
    assert P.main(["--preset", "si-diamond", "--kmesh", "3,3,3", "--bands", "--dos", "--npoints", "30",
                   "--json", str(tmp_path / "si.json")]) == 0
    r = json.loads((tmp_path / "si.json").read_text())
    ed = r["edges"]
    assert ed["indirect"] and 0.40 < ed["gap"] * P.EV < 0.62
    assert 2.4 < ed["direct_gap"] * P.EV < 2.7
    assert r["dos"]["electrons_below_vbm"] == pytest.approx(8.0, abs=0.05)
    E = np.array(r["bands"]["energies"])
    width = (ed["vbm"] - E[:, 0].min()) * P.EV
    assert 11.5 < width < 12.5
    assert (tmp_path / "si.png").stat().st_size > 20000


def test_kpoint_hf_and_mp2_equal_the_supercell():
    """Translational symmetry: KRHF, KMP2 and KCCSD on a 1x1x2 mesh = Gamma-point RHF/MP2 of the doubled cell / 2."""
    import numpy as np
    from pyscf.pbc import gto
    from catrina import periodic as PB
    cell = gto.M(atom="H 0 0 0; H 0 0 0.74", a=np.diag([6.0, 6.0, 1.8]), basis="sto-3g", verbose=0,
                 precision=1e-10)
    r = PB.supercell_check(cell, (1, 1, 2), with_cc=True)
    assert abs(r["e_scf_kpts"] - r["e_scf_supercell_per_cell"]) < 1e-8
    assert r["e_mp2_kpts"] < 0 and abs(r["e_mp2_kpts"] - r["e_mp2_supercell_per_cell"]) < 1e-8
    assert r["e_ccsd_kpts"] < r["e_mp2_kpts"] and abs(r["e_ccsd_kpts"] - r["e_ccsd_supercell_per_cell"]) < 1e-8


def test_dft_plus_u_reduces_to_ks_and_obeys_hellmann_feynman():
    """DFT+U: U = 0 is plain KS; dE/dU (finite differences) = E_U/U at the self-consistent density, since
    E_U is linear in U and the energy is variational."""
    import numpy as np
    from pyscf.pbc import dft, gto
    from catrina import periodic as PB
    cell = gto.M(atom="Si 0 0 0; Si 1.3575 1.3575 1.3575",
                 a=np.array([[0, 2.715, 2.715], [2.715, 0, 2.715], [2.715, 2.715, 0]]),
                 basis="gth-szv", pseudo="gth-pade", verbose=0)
    run = lambda U: PB.run_scf(cell, "rks", "pbe", (1, 1, 1), conv=1e-11, hubbard=(["Si 3p"], [U]))
    plain = dft.KRKS(cell, cell.make_kpts((1, 1, 1)))
    plain.xc = "pbe"
    plain.conv_tol = 1e-11
    assert run(0.0).e_tot == pytest.approx(plain.kernel(), abs=1e-8)
    m = run(3.0)
    e_u = m.e_tot - plain.energy_tot(dm=m.make_rdm1())
    fd = (run(3.2).e_tot - run(2.8).e_tot) / 0.4
    assert e_u > 0 and fd == pytest.approx(e_u / 3.0, rel=1e-5)
