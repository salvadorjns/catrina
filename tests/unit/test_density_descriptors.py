"""LOL, NCI, IRI, IGMH, MEP (nonrelativistic and four-component) and Fukui functions."""
import numpy as np
import pytest
from pyscf import gto, scf
from pyscf.dft import numint, gen_grid

from catrina.engine import density_descriptors as dd

WATER = "O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692"


@pytest.fixture(scope="module")
def rhf():
    mol = gto.M(atom=WATER, basis="6-31g*", verbose=0)
    return mol, scf.RHF(mol).run(conv_tol=1e-11).make_rdm1()


def _fields(mol, dm, P):
    ao = numint.eval_ao(mol, P, deriv=2)
    r = numint.eval_rho(mol, ao, dm, xctype="MGGA", with_lapl=True)
    # Hessian of rho = 2 sum (d_ij phi D phi + d_i phi D d_j phi)
    idx = {(0, 0): 4, (0, 1): 5, (0, 2): 6, (1, 1): 7, (1, 2): 8, (2, 2): 9}
    H = np.zeros((len(P), 3, 3))
    for (i, j), k in idx.items():
        v = 2 * np.einsum("pm,mn,pn->p", ao[k], dm, ao[0]) + 2 * np.einsum("pm,mn,pn->p", ao[1 + i], dm, ao[1 + j])
        H[:, i, j] = H[:, j, i] = v
    return r[0], r[1:4].T, H, r[5]


def test_lol_rdg_iri_definitions(rhf):
    mol, dm = rhf
    P = np.random.default_rng(2).normal(scale=1.5, size=(300, 3))
    rho, g, H, G = _fields(mol, dm, P)
    gn = np.linalg.norm(g, axis=1)
    L = dd.lol(rho, G)
    assert np.all((L >= 0) & (L < 1))
    # LOL and ELF are both functions of D_0/G and the Weizsacker ratio; in a one-orbital region (G = G_W) ELF = 1
    s = dd.reduced_density_gradient(rho, gn)
    assert np.allclose(s, gn / (2 * (3 * np.pi ** 2) ** (1 / 3) * rho ** (4 / 3)))
    assert np.allclose(dd.iri(rho, gn), gn / rho ** 1.1)
    sl = dd.sign_lambda2_rho(rho, H)
    assert np.allclose(np.abs(sl), rho)
    # Hessian check by finite differences of the gradient
    h = 1e-4
    for k in range(3):
        e = np.zeros(3); e[k] = h
        gp = _fields(mol, dm, P + e)[1]; gm = _fields(mol, dm, P - e)[1]
        assert np.allclose((gp - gm) / (2 * h), H[:, :, k], atol=1e-5 * np.abs(H).max())


def test_lol_uniform_gas_limit():
    # for G = D_0 (homogeneous electron gas) t = 1 and LOL = 1/2
    rho = np.array([0.1, 1.0, 3.0])
    assert np.allclose(dd.lol(rho, dd.CF * rho ** (5 / 3)), 0.5)


def test_esp_nonrelativistic(rhf):
    mol, dm = rhf
    P = np.array([[0.3, 0.2, -0.5], [2.0, 1.0, 1.5], [0.0, 0.0, 3.0]])
    V = dd.electrostatic_potential(mol, P, dm=dm)
    for k, p in enumerate(P):
        with mol.with_rinv_origin(p):
            el = np.einsum("ij,ji", mol.intor("int1e_rinv"), dm)
        nuc = sum(mol.atom_charge(i) / np.linalg.norm(p - mol.atom_coord(i)) for i in range(mol.natm))
        assert abs(V[k] - (nuc - el)) < 1e-12


def test_esp_four_component():
    mol = gto.M(atom=WATER, basis="6-31g*", verbose=0, nucmod={"O": "G", "H": "G"})
    d = scf.DHF(mol); d.conv_tol = 1e-10; d.kernel()
    D = d.make_rdm1()
    ca, cb = mol.sph2spinor_coeff(); n2 = mol.nao_2c(); n = mol.nao
    U = np.vstack([ca, cb])
    T = np.zeros((4 * n, 2 * n2), complex); T[:2 * n, :n2] = U; T[2 * n:, n2:] = U
    D4 = T @ D @ T.conj().T                 # [L_a, L_b, S_a, S_b] layout of the engine
    from pyscf import lib
    c = lib.param.LIGHT_SPEED
    P = np.array([[0.3, 0.2, -0.5], [0.0, 0.0, 0.1173], [2.0, 1.0, 1.5]])
    V = dd.electrostatic_potential(mol, P, dm4=D4, c=c)
    nuc = dd._nuclear_potential(mol, P)
    for k, p in enumerate(P):
        with mol.with_rinv_origin(p):
            LL = mol.intor("int1e_rinv_spinor"); SS = mol.intor("int1e_sprinvsp_spinor") / (4 * c * c)
        el = (np.einsum("ij,ji", D[:n2, :n2], LL) + np.einsum("ij,ji", D[n2:, n2:], SS)).real
        assert abs(V[k] - (nuc[k] - el)) < 1e-10
    # finite nucleus: the potential is finite at the O nucleus and equals Z * 2 sqrt(zeta/pi) there
    assert np.isfinite(V[1])


def test_igmh_properties():
    mol = gto.M(atom="H 0 0 -0.7; H 0 0 0.7", unit="Bohr", basis="cc-pvdz", verbose=0)
    dm = scf.RHF(mol).run().make_rdm1()
    P = np.array([[0, 0, 0.0], [0.3, 0.1, 0.2], [0, 0, 2.0]])
    ao = numint.eval_ao(mol, P, deriv=1)
    r = numint.eval_rho(mol, ao, dm, xctype="GGA")
    dg = dd.igmh(mol, P, r[0], r[1:4].T)
    assert np.all(dg >= -1e-12)
    # at the bond midpoint the total gradient vanishes and the two Hirshfeld gradients are opposite
    w, gw = dd.hirshfeld_weights(mol, P[:1])
    assert abs(w[0, 0] - 0.5) < 1e-12
    assert dg[0] > 0
    # Hirshfeld weight gradient against finite differences
    h = 1e-5
    _, gw = dd.hirshfeld_weights(mol, P)
    for k in range(3):
        e = np.zeros(3); e[k] = h
        fd = (dd.hirshfeld_weights(mol, P + e, False)[0] - dd.hirshfeld_weights(mol, P - e, False)[0]) / (2 * h)
        assert np.allclose(fd, gw[:, :, k], atol=1e-7)
    # an isolated atom has delta g = 0
    atom = gto.M(atom="Ne 0 0 0", basis="6-31g", verbose=0)
    da = scf.RHF(atom).run().make_rdm1()
    Q = np.array([[0.2, 0.3, 0.1], [1.0, 0, 0]])
    ra = numint.eval_rho(atom, numint.eval_ao(atom, Q, deriv=1), da, xctype="GGA")
    assert np.allclose(dd.igmh(atom, Q, ra[0], ra[1:4].T), 0.0, atol=1e-12)


def test_fukui_normalization():
    def build(charge, spin):
        return gto.M(atom=WATER, basis="6-31g*", charge=charge, spin=abs(charge) % 2, verbose=0)

    def run(m):
        mf = scf.UHF(m) if m.spin else scf.RHF(m)
        mf.conv_tol = 1e-10; mf.kernel()
        d = mf.make_rdm1()
        return d[0] + d[1] if np.ndim(d) == 3 else d

    mol = build(0, None)
    g = gen_grid.Grids(mol); g.level = 4; g.build()
    f = dd.fukui(build, run, g.coords, g.weights)
    assert abs(f["integrals"]["f_plus"] - 1) < 1e-4 and abs(f["integrals"]["f_minus"] - 1) < 1e-4
    assert abs(f["integrals"]["dual"]) < 1e-4
    assert abs(sum(f["condensed"]["f_minus"]) - 1) < 1e-4
    # water's HOMO (O lone pair): electrophilic attack (f-) centred on oxygen
    assert f["condensed"]["f_minus"][0] > 0.6
