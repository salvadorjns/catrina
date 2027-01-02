"""Density-fitted four-component Dirac-Coulomb SCF (catrina.scf_dirac, --eri df, the automatic choice for large
4c problems): close to the exact integrals, and the out-of-core three-index build equals PySCF's in-core one."""
import os
import re
import subprocess

import numpy as np
import pytest


def test_out_of_core_df4c_equals_in_core():
    from pyscf import df, gto, scf
    from pyscf.df import df_jk
    from catrina import scf_dirac as SD
    mol = gto.M(atom="H 0 0 0; F 0 0 0.917", basis="6-31g", verbose=0)
    aux = df.make_auxbasis(mol)
    a = SD.make_df4c(mol, aux)
    b = SD.make_df4c(mol, aux, max_memory_mb=1.0)                 # forced onto disk, in blocks
    assert isinstance(b._cderi, tuple) and all(isinstance(x, str) for x in b._cderi)
    dm = scf.DHF(mol).get_init_guess()
    ja, ka = df_jk.r_get_jk(a, dm, hermi=1)
    jb, kb = df_jk.r_get_jk(b, dm, hermi=1)
    assert np.abs(ja - jb).max() < 1e-12 and np.abs(ka - kb).max() < 1e-12


def _e(tmp_path, eri):
    xyz = tmp_path / "hbr.xyz"
    xyz.write_text("2\n\nH 0 0 0\nBr 0 0 1.414\n")
    p = subprocess.run(f"catrina-scf {xyz} --method dhf --basis x2c-svpall --eri {eri}", shell=True,
                       capture_output=True, text=True, env=dict(os.environ, OMP_NUM_THREADS="2"), timeout=1500)
    return float(re.findall(r"SCF RESULT\s+E = (-?\d+\.\d+)", p.stdout + p.stderr)[-1])


@pytest.mark.slow
def test_hbr_df_close_to_exact(tmp_path):
    assert _e(tmp_path, "df") == pytest.approx(_e(tmp_path, "exact"), abs=1e-4)     # 2.5e-5 Eh measured


def test_occupied_factor_jk_equals_pyscf():
    from pyscf import df, gto, scf
    from pyscf.df import df_jk
    from catrina import scf_dirac as SD
    mol = gto.M(atom="H 0 0 0; F 0 0 0.917", basis="6-31g", verbose=0)
    d = SD.make_df4c(mol, df.make_auxbasis(mol))
    mf = scf.DHF(mol)
    mf.kernel()
    dm = mf.make_rdm1()
    j0, k0 = df_jk.r_get_jk(d, dm, hermi=1)
    j1, k1 = SD.df4c_jk(d, dm, max_block_mb=0.05)
    assert np.abs(j0 - j1).max() < 1e-10 and np.abs(k0 - k1).max() < 1e-10


def test_average_of_configuration_atom_native_engine():
    """Atomic 4c DHF of amfX2C on CATRINA's engine, spherical open shell (Na 3s1 averaged over its Kramers pair)."""
    from catrina import amfx2c as A
    a, mf = A.atomic_dhf("Na", "x2c-svpall", decontract=True, use_cache=False)
    assert mf.converged
    e = mf.mo_energy[mf.n_negative_energy:]
    assert abs(e[10] - e[11]) < 1e-8                   # 3s Kramers pair, half an electron each
    # numerical DHF limit -162.078 (NR HF -161.859); the decontracted SVP basis lies above it
    assert -162.078 < mf.e_tot < -161.9


@pytest.mark.slow
def test_maximum_overlap_rescue_same_state(tmp_path):
    """Occupation flipping in the 4c SCF: 12 iterations into the rescue the occupations are frozen by maximum
    overlap (YbF/x2c-SVPall alternated 13 Eh apart for 80 iterations; with it: -14166.498194 Eh, 49 cycles).
    Stretched CO reaches the same state with and without it (-112.4212149 Eh)."""
    xyz = tmp_path / "co.xyz"
    xyz.write_text("2\n\nC 0 0 0\nO 0 0 1.93\n")
    out = {}
    for mom in ("1", "0"):
        p = subprocess.run(f"catrina-scf {xyz} --method dhf --basis cc-pvdz", shell=True, capture_output=True,
                           text=True, env=dict(os.environ, OMP_NUM_THREADS="2", CATRINA_SCF_MOM=mom), timeout=1500)
        out[mom] = float(re.findall(r"SCF RESULT\s+E = (-?\d+\.\d+)", p.stdout + p.stderr)[-1])
    assert out["1"] == pytest.approx(out["0"], abs=1e-7)
