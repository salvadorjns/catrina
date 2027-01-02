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
