"""Complete AIMAll property set of homonuclear dimers (catrina.aim_dimer): analytic derivatives against finite
differences and the internal consistency of the basin and surface routes."""
import numpy as np
import pytest
from pyscf import gto, scf

from catrina import aim_dimer as AD


@pytest.fixture(scope="module")
def n2():
    mol = gto.M(atom="N 0 0 0; N 0 0 1.0977", basis="6-31g*", verbose=0)
    mf = scf.RHF(mol).run()
    n = mol.nao_nr(); Co = mf.mo_coeff[:, mf.mo_occ > 0]; k = Co.shape[1]
    C4 = np.zeros((4 * n, 2 * k), complex); C4[:n, :k] = Co; C4[n:2 * n, k:] = Co
    return mol, mf, AD.Spinors(mol, C4, np.ones(2 * k)), C4


def test_fourth_order_fields_against_finite_differences(n2):
    mol, mf, S, _ = n2
    x = np.array([0.1, -0.2, 1.0]); h = 1e-3
    f = AD.fields(S, x[None], order=4)

    def lap_fd(key):
        g0 = AD.fields(S, x[None], order=2)[key]
        return sum((AD.fields(S, (x + e)[None], order=2)[key] + AD.fields(S, (x - e)[None], order=2)[key] - 2 * g0)
                   / h ** 2 for e in np.eye(3) * h)
    assert abs(f["DelSqG"][0] - lap_fd("G")[0]) < 1e-4 * abs(f["DelSqG"][0])
    assert abs(f["DelSqK"][0] - lap_fd("K")[0]) < 1e-4 * abs(f["DelSqK"][0])
    from pyscf.dft import numint
    assert abs(f["rho"][0] - numint.eval_rho(mol, numint.eval_ao(mol, x[None]), mf.make_rdm1())[0]) < 1e-12
    # trace of the stress tensor is the virial field V = lap/4 - 2G
    assert abs(np.trace(f["stress"][0]) - (f["laplacian"][0] / 4 - 2 * f["G"][0])) < 1e-12


def test_basin_and_surface_routes_agree(n2):
    mol, mf, S, C4 = n2
    B = AD.basin_integrals(mol, S, 0, 1, E_mol=mf.e_tot, ehrenfest=True, nxi=200, neta=160, nphi=8)
    ias = AD.ias_properties(mol, S, mol.atom_coord(0), mol.atom_coord(1), nphi=12)
    A = B["A"]
    assert abs(A["N"] + B["B"]["N"] - 14) < 2e-5
    assert abs(A["K"] + B["B"]["K"] - np.einsum("ij,ji", mf.make_rdm1(), mol.intor("int1e_kin"))) < 1e-3
    assert abs(A["EhF"][2] - ias["EhFs_A"][2]) < 5e-4              # Gauss: basin = surface Ehrenfest force
    assert abs((A["V"] - A["Vb"]) - ias["Vs_A"]) < 1e-4             # surface virial by both routes
    assert ias["max_abs_normal_gradient"] < 1e-10                  # the mid-plane is a zero-flux surface
    # Ven(A) of the electrons of A with both nuclei equals the analytic total split in two
    ven = np.einsum("ij,ji", mf.make_rdm1(), mol.intor("int1e_nuc"))
    assert abs(A["Ven"] + B["B"]["Ven"] - ven) < 1e-3


def test_nacp_is_a_maximum_next_to_the_nucleus(n2):
    mol, _, S, _ = n2
    x = AD.find_nacp(S, mol.atom_coord(0))
    f = AD.fields(S, x[None], order=2)
    assert np.linalg.norm(f["grad"][0]) < 1e-8 and np.all(np.linalg.eigvalsh(f["hessian"][0]) < 0)
    assert np.linalg.norm(x - mol.atom_coord(0)) < 1e-3


def test_optional_blocks(n2, tmp_path):
    """Default: critical points and atoms only; the costly blocks only when asked for (as AIMQB's options)."""
    mol, mf, S, C4 = n2
    occ = np.ones(C4.shape[1])
    r = AD.analyse(mol, C4, occ, 0, 1, E_mol=mf.e_tot, grid={"nphi": 8})
    a = r["atoms_properties"][0]
    assert r["options"] == [] and "ias" not in r and "ids" not in r and "EhF" not in a and "Fn(A,B)" not in a
    assert abs(a["N"] - 7) < 1e-4 and "Ven" in a and "Q" in a
    out = AD.write_sum(r, tmp_path / "x.sum")
    text = out.read_text() if hasattr(out, "read_text") else open(out).read()
    assert "Not requested (add --aim-ehrenfest" in text and "Not requested (add --aim-feynman" in text
    r2 = AD.analyse(mol, C4, occ, 0, 1, E_mol=mf.e_tot, grid={"nphi": 8}, options={"feynman", "ias"})
    assert "Fn(A,B)" in r2["atoms_properties"][0] and "Area_IAS" in r2["ias"] and "EhF" not in r2["atoms_properties"][0]
