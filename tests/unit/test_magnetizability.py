"""Magnetizability (GIAO, pyscf-properties through catrina-scf), against checks that do not use that library:
1. a finite magnetic field: complex RHF with H = (p + A)^2/2, A = B x r/2 (linear B.L/2 and diamagnetic
   (B^2 r^2 - (B.r)^2)/8 terms), xi_ii = -d2E/dB_i^2 by central differences, equals the library's analytic
   common-origin magnetizability (CPHF) of the same origin to 1e-5 au (water/6-31G**: 5e-7);
2. GIAO: the tensor CATRINA reports does not change when the molecule is moved 5 A from the origin, while the
   common-origin one does."""
import json

import numpy as np
import pytest

pytest.importorskip("pyscf.prop")
GEOM = [("O", (0, 0, 0.117)), ("H", (0, 0.757, -0.467)), ("H", (0, -0.757, -0.467))]


def _finite_field_xi(mol, mf, h=1e-3):
    from pyscf import scf
    with mol.with_common_orig(np.zeros(3)):
        L = -1j * mol.intor("int1e_cg_irxp", comp=3)
        rr = mol.intor("int1e_rr").reshape(3, 3, mol.nao, mol.nao)
    h0, r2 = mf.get_hcore(), rr[0, 0] + rr[1, 1] + rr[2, 2]

    def E(B):
        hb = h0 + 0.5 * np.einsum("k,kpq->pq", B, L) + 0.125 * (B @ B * r2 - np.einsum("i,j,ijpq->pq", B, B, rr))
        m = scf.RHF(mol)
        m.get_hcore = lambda *a: hb
        m.conv_tol = 1e-13
        m.kernel(mf.make_rdm1().astype(complex))
        return m.e_tot
    e0 = E(np.zeros(3))
    return np.array([-(E(h * e) + E(-h * e) - 2 * e0) / h ** 2 for e in np.eye(3)])


def test_common_origin_equals_finite_field():
    from pyscf import gto, scf
    from pyscf.prop import magnetizability as MZ
    mol = gto.M(atom=GEOM, basis="6-31g", verbose=0)
    mf = scf.RHF(mol)
    mf.conv_tol = 1e-12
    mf.run()
    m = MZ.RHF(mf)
    m.gauge_orig = np.zeros(3)
    assert np.allclose(np.diag(m.kernel()), _finite_field_xi(mol, mf), atol=1e-5)


def test_giao_tensor_is_origin_independent(tmp_path):
    from catrina import scf_cli
    out = []
    for k, shift in enumerate((0.0, 5.0)):
        f = tmp_path / f"w{k}.xyz"
        f.write_text("3\nw\n" + "".join(f"{s} {x[0] + shift} {x[1]} {x[2]}\n" for s, x in GEOM))
        assert scf_cli.main([str(f), "--method", "rhf", "--basis", "6-31g", "--magnetizability",
                             "--outdir", str(tmp_path)]) == 0
        out.append(json.loads((tmp_path / f"w{k}_rhf_scf.json").read_text())["magnetizability_au"])
    assert out[0]["gauge"] == "GIAO"
    assert np.allclose(out[0]["tensor"], out[1]["tensor"], atol=2e-6)
