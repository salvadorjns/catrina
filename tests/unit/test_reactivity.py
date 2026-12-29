"""Conceptual DFT (catrina.reactivity) and reactivity along a reaction path (catrina.reaction_path)."""
import math

import numpy as np
import pytest

from catrina import reaction_path as RP
from catrina import reactivity as RX


def test_global_identities():
    I, A = 0.39, -0.077
    g = RX.global_descriptors(-100.0, -100.0 + I, -100.0 - A)
    assert g["I"] == pytest.approx(I) and g["A"] == pytest.approx(A)
    assert g["omega_minus"] - g["omega_plus"] == pytest.approx(g["chi"])         # GCV: w- - w+ = chi
    assert g["nucleofugality"] - g["electrofugality"] == pytest.approx(2 * g["mu"])
    assert g["nucleofugality"] == pytest.approx(-A + g["omega"])                 # Ayers et al. 2005
    assert g["electrofugality"] == pytest.approx(I + g["omega"])
    assert g["omega"] == pytest.approx(-0.5 * g["mu"] * g["dN_max"])            # omega = -mu dN_max / 2
    assert g["hardness_parr_pearson"] == pytest.approx(g["eta"] / 2)
    bad = RX.global_descriptors(0.0, 0.1, -0.3)                                   # I < A: not convex
    assert "warning" in bad and "omega" not in bad


def test_reaction_force_of_an_analytic_barrier():
    """E = V0 sech^2(x/L) + D (1 + tanh(x/L))/2: F = -dE/dx has its extrema near x = -+L atanh(1/sqrt 3) for
    D = 0; the works are energy differences, and -integral F reproduces them."""
    V0, L = 0.05, 0.8
    x = np.linspace(-6, 6, 2401)
    E = V0 / np.cosh(x / L) ** 2
    rf = RP.reaction_force_analysis(x, E)
    Fa = 2 * V0 / L * np.tanh(x / L) / np.cosh(x / L) ** 2
    assert np.max(np.abs(np.array(rf["F"]) - Fa)) < 1e-5
    x1 = -L * math.atanh(1 / math.sqrt(3))
    assert rf["xi_1"] == pytest.approx(x1, abs=0.01) and rf["xi_2"] == pytest.approx(-x1, abs=0.01)
    w = rf["works"]
    assert w["W1"] + w["W2"] == pytest.approx(rf["barrier"], abs=1e-12)
    assert sum(w.values()) == pytest.approx(rf["reaction_energy"], abs=1e-12)
    for k in w:
        assert rf["works_integrated"][k] == pytest.approx(w[k], abs=1e-5)
    assert w["W1"] == pytest.approx(V0 / np.cosh(x1 / L) ** 2 - E[0], abs=2e-4)   # = 2 V0/3 - E(R)
    assert w["W1"] == pytest.approx(2 * V0 / 3, abs=2e-4)


def _mol(atom, basis="sto-3g", charge=0, spin=0):
    from pyscf import gto
    return gto.M(atom=atom, basis=basis, charge=charge, spin=spin, verbose=0)


def test_fukui_parr_and_frontier_on_formaldehyde():
    from catrina import electronic_state as es
    mol = _mol("C 0 0 0; O 0 0 1.205; H 0 0.94 -0.587; H 0 -0.94 -0.587", "6-31g")

    def run(m):
        return es.run_state(m, {"method": "uhf" if m.spin else "rhf", "xc": None, "hamiltonian": "nr",
                                "eri": "exact"}, conv=1e-9)
    r = RX.analyse(mol, run, grid_level=3)
    for k in ("f_plus", "f_minus", "f_zero"):
        assert r["integrals"][k] == pytest.approx(1.0, abs=2e-3)
        assert sum(r["condensed"][k].values()) == pytest.approx(1.0, abs=2e-3)
    assert abs(r["integrals"]["dual"]) < 2e-3
    for k in ("parr_plus", "parr_minus"):                     # one unpaired electron in each radical ion
        assert r["integrals"][k] == pytest.approx(1.0, abs=2e-3)
    fp, fm = r["condensed"]["f_plus"], r["condensed"]["f_minus"]
    assert max(fp, key=fp.get) == "C1" and max(fm, key=fm.get) == "O2"          # carbonyl C electrophilic, O nucleophilic
    loc = r["local"]
    assert loc["dual"]["C1"] > 0 > loc["dual"]["O2"]
    assert max(loc["parr_plus"], key=loc["parr_plus"].get) == "C1"
    assert max(loc["parr_minus"], key=loc["parr_minus"].get) == "O2"
    fo = loc["frontier_orbital_fukui"]
    assert sum(fo["f_plus"].values()) == pytest.approx(1.0, abs=2e-3)
    assert max(fo["f_plus"], key=fo["f_plus"].get) == "C1"
    g = r["global"]
    assert g["I"] > 0 and g["eta"] > 0 and g["koopmans"]["I"] > 0


def test_reaction_path_hcn_hnc(tmp_path):
    """catrina-ts with a short IRC, then the reactivity along it: the works add up to the barrier, F changes sign
    at the transition state, the integrated force agrees with the energy differences."""
    import json
    import subprocess
    import sys
    from catrina.examples import FILES
    (tmp_path / "g.xyz").write_text(FILES["hcn_ts_guess.xyz"])
    subprocess.run([sys.executable, "-m", "catrina.ts", "g.xyz", "--method", "rhf", "--basis", "sto-3g", "--irc", "8"],
                   cwd=tmp_path, check=True, capture_output=True)
    assert RP.main([str(tmp_path / "g_ts.json"), "--descriptors", "koopmans", "--json",
                    str(tmp_path / "r.json"), "--plot", str(tmp_path / "r.png"),
                    "--", "--method", "rhf", "--basis", "sto-3g"]) == 0
    r = json.loads((tmp_path / "r.json").read_text())
    rf = r["reaction_force"]
    E = np.array(r["energy"])
    assert rf["works"]["W1"] + rf["works"]["W2"] == pytest.approx(E[rf["i_TS"]] - E[0], abs=1e-10)
    F = np.array(rf["F"])
    assert F[rf["i_TS"] - 1] < 0 < F[rf["i_TS"] + 1]
    assert abs(F[rf["i_TS"]]) < 0.1 * np.abs(F).max()
    assert all(np.isfinite(r["J"]))
    assert (tmp_path / "r.png").stat().st_size > 10000


def test_fukui_potential_is_the_hellmann_feynman_derivative():
    """v_f+(R_O) = -d[E(N+1) - E(N)]/dZ_O: the nuclear charge is changed by a point charge on the nucleus."""
    import numpy as np
    from pyscf import gto, qmmm, scf
    from pyscf.dft import gen_grid, numint
    from catrina import reactivity as RX
    mol = gto.M(atom="O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587", basis="6-31+g*", verbose=0)
    an = mol.copy()
    an.charge, an.spin = -1, 1
    an.build(False, False)

    def e(m, q):
        mf = scf.UHF(m)
        mf.conv_tol = 1e-12
        if q:
            mf = qmmm.mm_charge(mf, [m.atom_coord(0, unit="Angstrom") + [0, 0, 1e-6]], [q])
        return mf.kernel()
    h = 1e-3
    fd = ((e(an, h) - e(mol, h)) - (e(an, -h) - e(mol, -h))) / (2 * h)
    ma = scf.UHF(an).run(conv_tol=1e-12)
    m0 = scf.RHF(mol).run(conv_tol=1e-12)
    g = gen_grid.Grids(mol)
    g.level = 5
    g.build()
    ao = numint.eval_ao(mol, g.coords)
    fp = numint.eval_rho(mol, ao, ma.make_rdm1().sum(0)) - numint.eval_rho(mol, ao, m0.make_rdm1())
    assert -RX.fukui_potential_at_nuclei(mol, g.coords, g.weights, fp)["O1"] == pytest.approx(fd, abs=1e-5)


def test_condensed_linear_response_is_symmetric_neutral_and_negative():
    import numpy as np
    from pyscf import dft, gto
    from catrina import reactivity as RX
    mol = gto.M(atom="O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587", basis="6-31g*", verbose=0)
    r = RX.condensed_linear_response(lambda m: dft.RKS(m, xc="pbe"), mol)
    assert r["asymmetry"] < 1e-5 and np.max(np.abs(r["row_sums"])) < 1e-5
    assert max(r["eigenvalues"]) < 1e-6 and min(r["eigenvalues"]) < -0.1
