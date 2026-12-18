"""Spin-orbital many-body methods (catrina.manybody) against exact references:
MP2/MP3/MP4 against Rayleigh-Schrodinger perturbation theory in the full determinant space (Moller-Plesset
partitioning), CISD and CCD against PySCF, coupled-pair functionals exact for two electrons, SCS/SOS-MP2
components, and the CLI routes (scalar, spin-orbit, four-component)."""
import json
import subprocess
import sys

import numpy as np
import pytest

pyscf = pytest.importorskip("pyscf")
from pyscf import ao2mo, ci, fci, gto, scf  # noqa: E402

from catrina import manybody as MB  # noqa: E402
from catrina.engine.correlated import SpinorHamiltonian  # noqa: E402

QUIET = dict(log=lambda *_: None)


def spin_hamiltonian(mf):
    mol = mf.mol
    n = mol.nao_nr()
    if np.asarray(mf.mo_coeff).ndim == 2:
        Ca = Cb = mf.mo_coeff
        ea = eb = mf.mo_energy
        oa = ob = (mf.mo_occ > 1).astype(float)
    else:
        Ca, Cb = mf.mo_coeff
        ea, eb = mf.mo_energy
        oa, ob = mf.mo_occ
    m = Ca.shape[1]
    C = np.zeros((2 * n, 2 * m))
    C[:n, :m], C[n:, m:] = Ca, Cb
    o = np.lexsort((np.r_[ea, eb], np.r_[oa, ob] < 0.5))
    C = C[:, o]
    h = C.T @ np.kron(np.eye(2), mf.get_hcore()) @ C
    g = ao2mo.restore(1, mol.intor("int2e"), n)
    G = np.zeros((2 * n,) * 4)
    for a in (slice(0, n), slice(n, 2 * n)):
        for b in (slice(0, n), slice(n, 2 * n)):
            G[a, a, b, b] = g
    eri = np.einsum("pi,qj,rk,sl,pqrs->ijkl", C, C, C, C, G, optimize=True)
    return SpinorHamiltonian(h, eri, mol.nelectron, mol.energy_nuc())


def rspt(mf, nmax=4):
    """E(n), n <= nmax, of RSPT with H0 = sum of orbital energies, in the full determinant space."""
    from pyscf.fci import cistring, direct_spin1
    mol = mf.mol
    norb, ne = mf.mo_coeff.shape[1], mol.nelec
    h1 = mf.mo_coeff.T @ mf.get_hcore() @ mf.mo_coeff
    h2 = ao2mo.full(mol, mf.mo_coeff)
    na, nb = cistring.num_strings(norb, ne[0]), cistring.num_strings(norb, ne[1])
    h2e = direct_spin1.absorb_h1e(h1, h2, norb, ne, 0.5)
    dim = na * nb
    H = np.zeros((dim, dim))
    for k in range(dim):
        v = np.zeros(dim)
        v[k] = 1
        H[:, k] = direct_spin1.contract_2e(h2e, v.reshape(na, nb), norb, ne).ravel()
    occ = lambda strs: np.array([[(s >> i) & 1 for i in range(norb)] for s in strs])  # noqa: E731
    sa = cistring.gen_strings4orblist(range(norb), ne[0])
    sb = cistring.gen_strings4orblist(range(norb), ne[1])
    H0 = ((occ(sa) @ mf.mo_energy)[:, None] + (occ(sb) @ mf.mo_energy)[None, :]).ravel()
    V = H - np.diag(H0)
    psi = [np.eye(dim)[0]]
    E = [H0[0], V[0, 0]]
    R = np.zeros(dim)
    R[1:] = 1 / (H0[0] - H0[1:])
    for n in range(1, nmax):
        p = R * (V @ psi[n - 1] - sum(E[k] * psi[n - k] for k in range(1, n + 1)))
        psi.append(p)
        E.append(psi[0] @ V @ p)
    return E


@pytest.fixture(scope="module")
def water():
    mol = gto.M(atom="O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587", basis="sto-3g", verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-12)
    return mf, spin_hamiltonian(mf)


def test_mp_series_equals_exact_rspt(water):
    mf, H = water
    E = rspt(mf, 4)
    p = MB.mp_series(H, 0, "mp4", **QUIET)
    e4 = p["E4_S"] + p["E4_D"] + p["E4_T"] + p["E4_Q"]
    assert abs(p["E2"] - E[2]) < 1e-10 and abs(p["E3"] - E[3]) < 1e-10 and abs(e4 - E[4]) < 1e-10
    assert p["E4_T"] < 0 and p["E4_S"] < 0


def test_cisd_and_ccd_against_pyscf(water):
    mf, H = water
    c = ci.CISD(mf).run(conv_tol=1e-12)
    r = MB.coupled_pair("cisd+q", H, **QUIET)
    assert abs(r["e_cisd_corr"] - c.e_corr) < 1e-8
    assert r["e_corr"] < r["e_cisd_corr"] and 0.9 < r["c0_squared"] < 1
    from pyscf.cc import ccd
    d = ccd.CCD(mf)
    d.conv_tol = 1e-11
    d.kernel()
    assert abs(MB.coupled_pair("ccd", H, **QUIET)["e_corr"] - d.e_corr) < 1e-8


def test_coupled_pair_ordering(water):
    _, H = water
    e = {m: MB.coupled_pair(m, H, **QUIET)["e_corr"] for m in ("lccsd", "cepa(1)", "cepa(3)", "acpf", "aqcc")}
    assert e["lccsd"] < e["cepa(1)"] < e["cepa(3)"]           # CEPA(0) overshoots, CEPA(3) removes most EPV
    assert e["acpf"] < e["aqcc"]


def test_two_electron_exactness():
    mol = gto.M(atom="H 0 0 0; H 0 0 0.9", basis="cc-pvdz", verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-12)
    efci = fci.FCI(mf).kernel()[0] - mf.e_tot
    H = spin_hamiltonian(mf)
    for m in ("acpf", "aqcc", "cepa(1)", "cepa(3)"):
        assert abs(MB.coupled_pair(m, H, **QUIET)["e_corr"] - efci) < 1e-8, m
    assert MB.mp_series(H, 0, "mp4", **QUIET)["E4_T"] == pytest.approx(0, abs=1e-14)


def test_open_shell_mp_uhf():
    mol = gto.M(atom="O 0 0 0; H 0 0 0.97", basis="6-31g", spin=1, verbose=0)
    mf = scf.UHF(mol).run(conv_tol=1e-12)
    from pyscf import mp
    e2 = mp.UMP2(mf).run().e_corr
    p = MB.mp_series(spin_hamiltonian(mf), 0, "mp3", **QUIET)
    assert abs(p["E2"] - e2) < 1e-10


def _cli(tmp_path, *args):
    xyz = tmp_path / "m.xyz"
    if not xyz.exists():
        xyz.write_text("2\n\nLi 0 0 0\nH 0 0 1.6\n")
    r = subprocess.run([sys.executable, "-m", "catrina.scf_cli", str(xyz), "--outdir", str(tmp_path / "o"), *args],
                       capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    meth = args[args.index("--method") + 1]
    return json.loads((tmp_path / "o" / f"m_{meth}_scf.json").read_text())


@pytest.mark.parametrize("method,ham", [("rhf", "dkh3"), ("ghf", "x2c1e"), ("dhf", None)])
def test_cli_routes_mp3_acpf(tmp_path, method, ham):
    extra = ["--hamiltonian", ham] if ham else []
    es = {}
    for corr in ("mp3", "acpf"):
        d = _cli(tmp_path, "--method", method, "--basis", "sto-3g", *extra, "--correlation", corr)
        es[corr] = d["correlation"]["e_corr"]
    assert -0.05 < es["mp3"] < -0.005 and -0.05 < es["acpf"] < -0.005


def test_scs_sos_components(tmp_path):
    d = _cli(tmp_path, "--method", "uhf", "--basis", "6-31g", "--correlation", "scs-mp2")["correlation"]
    assert abs(d["e_opposite_spin"] + d["e_same_spin"] - d["e_mp2"]) < 1e-10
    assert abs(d["e_corr"] - (1.2 * d["e_opposite_spin"] + d["e_same_spin"] / 3)) < 1e-12


def test_double_hybrid_b2plyp(tmp_path):
    """B2PLYP = SCF with 0.53 HF + 0.47 B88, 0.73 LYP plus 0.27 MP2 on the KS orbitals (PySCF as the check)."""
    from pyscf import dft, mp
    xyz = tmp_path / "w.xyz"
    xyz.write_text("3\n\nO 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587\n")
    r = subprocess.run([sys.executable, "-m", "catrina.scf_cli", str(xyz), "--method", "rks", "--xc", "b2plyp",
                        "--basis", "6-31g", "--point-nucleus", "--outdir", str(tmp_path)],
                       capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stdout[-1500:]
    d = json.loads((tmp_path / "w_rks_scf.json").read_text())
    dh = d["double_hybrid"]
    mol = gto.M(atom="O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587", basis="6-31g", verbose=0)
    mf = dft.RKS(mol)
    mf.xc = "0.53*HF + 0.47*B88, 0.73*LYP"
    mf.kernel()
    e2 = mp.MP2(mf).run().e_corr
    assert abs(dh["e_ks_part"] - mf.e_tot) < 2e-5
    assert abs(dh["e_opposite_spin"] + dh["e_same_spin"] - e2) < 2e-5
    assert abs(d["e_tot"] - (mf.e_tot + 0.27 * e2)) < 3e-5


@pytest.mark.slow
def test_two_component_casscf_pt2_equal_scalar(tmp_path):
    """GHF with the nonrelativistic Hamiltonian: 2c CASSCF(4,8 spinors) + NEVPT2 + CASPT2 = RHF CASSCF(4,4) + PT2
    (water STO-3G; the lowest CASSCF solution from the natural-orbital starts)."""
    xyz = tmp_path / "w.xyz"
    xyz.write_text("3\n\nO 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587\n")
    for fc, basis in (("0", "sto-3g"), ("1", "6-31g")):          # also with a frozen core (canonical inactive)
        out = {}
        for meth, cas in (("rhf", "4,4"), ("ghf", "4,8")):
            r = subprocess.run([sys.executable, "-m", "catrina.scf_cli", str(xyz), "--method", meth, "--hamiltonian",
                                "nr", "--basis", basis, "--frozen-core", fc, "--correlation", "casscf,nevpt2,caspt2",
                                "--cas", cas, "--outdir", str(tmp_path / (meth + fc))], capture_output=True, text=True,
                               timeout=1500)
            assert r.returncode == 0, r.stdout[-1500:]
            d = json.loads((tmp_path / (meth + fc) / f"w_{meth}_scf.json").read_text())["correlation_methods"]
            out[meth] = {k: v["e_total"] for k, v in d.items()}
        for k in ("casscf", "nevpt2", "caspt2"):
            assert abs(out["rhf"][k] - out["ghf"][k]) < 1e-7, (fc, k, out)
