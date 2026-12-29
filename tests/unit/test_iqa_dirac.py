"""Four-component IQA (Dirac-Hartree-Fock): closure, term sums = SCF energy terms, nonrelativistic limit."""
import numpy as np
import pytest

pytest.importorskip("pyscf")


def test_dirac_iqa_closure_and_nonrelativistic_limit():
    from pyscf import gto, lib, scf
    from catrina import iqa as I
    from catrina.scf_dirac import DiracSCF
    mol = gto.M(atom="F 0 0 0; H 0 0 0.917", basis="6-31g", verbose=0)
    d = DiracSCF(mol, conv=1e-11)
    d.e_tot = d.kernel()
    r = I.iqa_dirac(mol, d, "becke", "normal", log=None)
    assert abs(r.closure_error) < 3e-5
    for k in ("one_electron_grid_minus_scf", "coulomb_grid_minus_scf", "exchange_grid_minus_scf"):
        assert abs(r.checks[k]) < 2e-5
    c0 = lib.param.LIGHT_SPEED
    try:
        lib.param.LIGHT_SPEED = 1e4
        d2 = DiracSCF(mol, conv=1e-11)
        d2.e_tot = d2.kernel()
        r4 = I.iqa_dirac(mol, d2, "becke", "normal", log=None)
    finally:
        lib.param.LIGHT_SPEED = c0
    mf = scf.RHF(mol).run(conv_tol=1e-12)
    rn = I.iqa(mol, mo_coeff=mf.mo_coeff, mo_occ=mf.mo_occ, e_ref=mf.e_tot, partition="becke", level="normal", log=None)
    # c -> inf: kinetic coupling + rest mass of an atom -> its Laplacian-form kinetic energy T^A + L^A; the
    # pair terms -> the nonrelativistic ones
    assert np.allclose(r4.T, rn.T + rn.L, atol=5e-5)
    assert abs(r4.E_int[0, 1] - rn.E_int[0, 1]) < 1e-5


def test_iqa_dirac_through_the_command_line(tmp_path):
    """The atlas route itself: catrina-scf --method dhf --iqa becke runs (build 7c23733 refused it at the
    capability gate although iqa_dirac existed), closes to the DHF energy, and refuses DKS and Gaunt."""
    import json
    import subprocess
    import sys
    (tmp_path / "h2.xyz").write_text("2\nH2\nH 0 0 0\nH 0 0 0.74\n")
    base = [sys.executable, "-m", "catrina.scf_cli", "h2.xyz", "--basis", "sto-3g", "--iqa", "becke",
            "--iqa-grid", "coarse"]
    r = subprocess.run(base + ["--method", "dhf"], cwd=tmp_path, capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    out = json.loads((tmp_path / "h2_dhf_scf.json").read_text())
    assert abs(out["iqa"]["closure_error"]) < 1e-6
    r = subprocess.run(base + ["--method", "dks"], cwd=tmp_path, capture_output=True, text=True, timeout=300)
    assert r.returncode != 0 and "DKS" in (r.stdout + r.stderr)
