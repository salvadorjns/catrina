"""NMR spin-spin couplings (pyscf-properties through catrina-scf --ssc).
The Fermi-contact term, the largest one for couplings to hydrogen, is checked without the library's response
code: UHF in the spin-dependent perturbation +-(8 pi/3)(1/2) lambda_A delta(r - R_A) on the alpha and beta
electrons, d2E/dlambda_A dlambda_B by central differences = the library's K_FC / alpha^4 (water/6-31G:
O-H 5e-5, H-H 3e-6 relative). CATRINA's reported total K (FC + SD + PSO + DSO) is the library's for the same
SCF, and J = K g_A g_B mu_N^2 h^-1 with the nuclear g factors of 1H and 17O."""
import json

import numpy as np
import pytest

pytest.importorskip("pyscf.prop")
GEOM = "O 0 0 0.117; H 0 0.757 -0.467; H 0 -0.757 -0.467"


def test_fermi_contact_equals_finite_field():
    from pyscf import gto, scf
    from pyscf.data import nist
    from pyscf.prop import ssc as SSC
    mol = gto.M(atom=GEOM, basis="6-31g", verbose=0)
    mf = scf.RHF(mol)
    mf.conv_tol = 1e-12
    mf.run()
    s = SSC.RHF(mf)
    s.with_fc, s.with_fcsd, s.verbose = True, False, 0
    lib_k = [np.trace(x) / 3 / nist.ALPHA ** 4 for x in s.make_fc([(0, 1), (1, 2)])]
    c = 8 * np.pi / 3 * 0.5
    D = [np.outer(a, a) for a in (mol.eval_gto("GTOval", mol.atom_coord(i)[None])[0] for i in range(3))]
    h0 = mf.get_hcore()

    def E(lam):
        p = sum(l * c * d for l, d in zip(lam, D))
        m = scf.UHF(mol)
        m.conv_tol = 1e-13
        m.get_hcore = lambda *a: np.array([h0 + p, h0 - p])
        dm = mf.make_rdm1() / 2
        m.kernel(np.array([dm, dm]))
        return m.e_tot
    h = 1e-4

    def mixed(i, j):
        def e(a, b):
            lam = np.zeros(3)
            lam[i] += a
            lam[j] += b
            return E(lam)
        return (e(h, h) - e(h, -h) - e(-h, h) + e(-h, -h)) / (4 * h * h)
    assert np.allclose(lib_k, [mixed(0, 1), mixed(1, 2)], rtol=2e-4)


def test_cli_couplings_are_the_library_values(tmp_path):
    from pyscf import gto, scf
    from pyscf.prop import ssc as SSC
    from catrina import scf_cli
    f = tmp_path / "w.xyz"
    f.write_text("3\nw\n" + GEOM.replace("; ", "\n") + "\n")
    assert scf_cli.main([str(f), "--method", "rhf", "--basis", "6-31g", "--ssc", "all", "--outdir", str(tmp_path)]) == 0
    pairs = {p["pair"]: p for p in json.loads((tmp_path / "w_rhf_scf.json").read_text())["spin_spin_couplings"]["pairs"]}
    mol = gto.M(atom=GEOM, basis="6-31g", nucmod="G", verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-12)
    s = SSC.RHF(mf)
    s.with_fcsd, s.verbose = True, 0
    s.nuc_pair = [(1, 0)]
    k = np.trace(s.kernel()[0]) / 3
    assert pairs["H2-O1"]["K_iso_au"] == pytest.approx(k, rel=1e-4)
    assert pairs["H2-O1"]["g_factors"] == pytest.approx([5.58569468, -0.757516])
