"""Frozen-density embedding: the embedding potential is the exact derivative of the interaction energy; the
electrostatic part equals the supermolecular Coulomb cross terms; the Thomas-Fermi part equals C_F rho^(5/3)."""
import numpy as np
import pytest

pyscf = pytest.importorskip("pyscf")
from pyscf import dft, gto  # noqa: E402

from catrina.embedding import FrozenDensityEmbedding  # noqa: E402
from catrina.scf_native import NativeSCF  # noqa: E402


def test_fde_potential_energy_and_scf():
    A = gto.M(atom="O 0 0 0; H 0.757 0.586 0; H -0.757 0.586 0", basis="6-31g", verbose=0)
    B = gto.M(atom="O 0 0 2.9; H 0.757 0.586 2.9; H -0.757 0.586 2.9", basis="6-31g", verbose=0)
    dmB = dft.RKS(B, xc="lda,vwn").run(conv_tol=1e-11).make_rdm1()
    mA = dft.RKS(A, xc="lda,vwn").run(conv_tol=1e-11)
    P = mA.make_rdm1()
    emb = FrozenDensityEmbedding(A, B, dmB, xc="lda,vwn", kinetic="lda_k_tf")
    d = np.random.default_rng(0).standard_normal(P.shape)
    d = (d + d.T) * 1e-4
    e0, v0 = emb(P)
    fd = (emb(P + d)[0] - emb(P - d)[0]) / 2
    assert abs(fd - np.einsum("ij,ji", v0, d)) < 1e-9 * max(1.0, abs(fd)) + 1e-12
    # electrostatics against the supermolecule (Coulomb cross term from the full integrals)
    sup = gto.conc_mol(A, B)
    n = A.nao_nr()
    eri = sup.intor("int2e")
    J_ab = np.einsum("ijkl,ij,kl", eri[:n, :n, n:, n:], P, dmB)
    e_el_ref = J_ab
    for b in range(B.natm):
        with A.with_rinv_origin(B.atom_coord(b)):
            e_el_ref -= B.atom_charge(b) * np.einsum("ij,ji", A.intor("int1e_rinv"), P)
    assert abs(np.einsum("ij,ji", emb.v_el, P) - e_el_ref) < 1e-10
    # Thomas-Fermi nonadditive kinetic energy = C_F int[(rA+rB)^5/3 - rA^5/3 - rB^5/3]
    from pyscf.dft import numint
    rA = numint.eval_rho(A, emb.aoA, P)
    cf = 0.3 * (3 * np.pi ** 2) ** (2 / 3)
    t_ref = cf * np.sum(emb.w * ((rA + emb.rhoB) ** (5 / 3) - rA ** (5 / 3) - emb.rhoB ** (5 / 3)))
    emb2 = FrozenDensityEmbedding(A, B, dmB, xc=None, kinetic="lda_k_tf")
    assert abs(emb2.nonadditive(rA)[0] - t_ref) < 1e-9
    r = NativeSCF(A, "rks", xc="lda,vwn", conv=1e-11, environment=emb).kernel()
    assert r.converged and r.e_tot < mA.e_tot + e0 + 1e-6      # relaxation in the field lowers the energy


WA = "O -1.551007 -0.114520 0.000000; H -1.934259 0.762503 0.000000; H -0.599677 0.040712 0.000000"
WB = "O 1.350625 0.111469 0.000000; H 1.680398 -0.373741 -0.758561; H 1.680398 -0.373741 0.758561"


def test_gga_embedding_potential_is_energy_derivative():
    """PBE nonadditive xc + PW91k (GGA_K_LC94) kinetic: v_emb = dE_int/dP (finite differences, with the gradient
    term of the GGA potential)."""
    A, B = gto.M(atom=WA, basis="6-31g", verbose=0), gto.M(atom=WB, basis="6-31g", verbose=0)
    dmB = dft.RKS(B, xc="pbe").run(conv_tol=1e-10).make_rdm1()
    P = dft.RKS(A, xc="pbe").run(conv_tol=1e-10).make_rdm1()
    emb = FrozenDensityEmbedding(A, B, dmB, xc="pbe", kinetic="gga_k_lc94")
    assert emb.gga
    d = np.random.default_rng(1).standard_normal(P.shape)
    d = (d + d.T) * 1e-4
    _, v0 = emb(P)
    fd = (emb(P + d)[0] - emb(P - d)[0]) / 2
    assert abs(fd - np.einsum("ij,ji", v0, d)) < 1e-8 * max(1.0, abs(fd))


def test_freeze_and_thaw_converges_and_lowers_energy():
    from catrina.embedding import freeze_and_thaw
    A, B = gto.M(atom=WA, basis="6-31g", verbose=0), gto.M(atom=WB, basis="6-31g", verbose=0)
    r = freeze_and_thaw(A, B, "rks", xc="pbe", kinetic="gga_k_lc94", tol=1e-8, log=lambda s: None)
    assert r["cycles"] <= 6
    assert r["e_tot"] <= r["history"][0] + 1e-9              # relaxing B as well can only lower the energy


@pytest.mark.slow
def test_freeze_and_thaw_water_dimer_interaction_energy():
    """PBE/PW91k freeze-and-thaw interaction energy of the water dimer (aug-cc-pVDZ) against the counterpoise-
    corrected supermolecular PBE value: -5.05 vs -4.89 kcal/mol at equilibrium (the known PW91k accuracy for
    hydrogen bonds, Gotz et al. 2009), -2.185 vs -2.204 with the acceptor moved 1 A away."""
    from catrina.embedding import freeze_and_thaw
    from catrina.scf_native import NativeSCF
    KCAL = 627.5095
    for shift, tol in ((0.0, 0.3), (1.0, 0.05)):
        Bs = "; ".join(f"{a.split()[0]} {float(a.split()[1]) + shift} {a.split()[2]} {a.split()[3]}" for a in WB.split("; "))
        bas = "aug-cc-pvdz"
        e = {}
        for key, atoms in (("A", WA), ("B", Bs), ("AB", WA + "; " + Bs),
                           ("Ac", WA + "; " + "; ".join("X-" + a for a in Bs.split("; "))),
                           ("Bc", "; ".join("X-" + a for a in WA.split("; ")) + "; " + Bs)):
            e[key] = NativeSCF(gto.M(atom=atoms, basis=bas, verbose=0), "rks", xc="pbe", conv=1e-10,
                               log=lambda m: None).kernel().e_tot
        r = freeze_and_thaw(gto.M(atom=WA, basis=bas, verbose=0), gto.M(atom=Bs, basis=bas, verbose=0), "rks",
                            xc="pbe", kinetic="gga_k_lc94", log=lambda s: None)
        de_fat = (r["e_tot"] - e["A"] - e["B"]) * KCAL
        de_cp = (e["AB"] - e["Ac"] - e["Bc"]) * KCAL
        assert abs(de_fat - de_cp) < tol
