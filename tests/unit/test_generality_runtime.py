"""Every CATRINA program gets the cores, memory and guard of the run (not only catrina-scf), and the amfX2C atomic
four-component densities are computed once per element and basis (kept on disk)."""
import os
import subprocess
import sys
import time

import numpy as np


def test_every_program_takes_nprocs_memory(tmp_path):
    xyz = tmp_path / "h2.xyz"
    xyz.write_text("2\n\nH 0 0 0\nH 0 0 0.74\n")
    env = dict(os.environ, CATRINA_MEMGUARD_PROBE="1")
    env.pop("OMP_NUM_THREADS", None)
    code = ("import os, sys; sys.argv = ['catrina-methods', '--list', '--nprocs', '2', '--memory', '3GB']; "
            "import catrina; print('ARGV', sys.argv[1:]); print('OMP', os.environ.get('OMP_NUM_THREADS')); "
            "print('PYMEM', os.environ.get('PYSCF_MAX_MEMORY'))")
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=120)
    out = p.stdout + p.stderr
    assert "ARGV ['--list']" in out                 # taken off the command line for a program that does not parse them
    assert "OMP 2" in out
    assert "budget 3072 MB" in out                  # the guard sees the explicit limit
    mem = float(out.split("PYMEM")[1].split()[0])
    assert 0 < mem < 3072                           # PySCF's max_memory inside the budget


def test_pyscf_memory_follows_the_machine_without_a_limit():
    env = {k: v for k, v in os.environ.items() if k not in ("PYSCF_MAX_MEMORY", "CATRINA_MEMORY_MB", "CATRINA_MEMORY")}
    code = ("import os, sys; sys.argv = ['catrina-atlas', '--help']; import catrina; "
            "print('PYMEM', os.environ.get('PYSCF_MAX_MEMORY'))")
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=120)
    val = p.stdout.split("PYMEM")[1].split()[0]
    assert val != "None" and float(val) > 100          # not PySCF's fixed 4000 MB default, nor unset


def test_amfx2c_atomic_density_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("CATRINA_CACHE", str(tmp_path))
    from catrina import amfx2c
    t = time.time()
    a1, m1 = amfx2c.atomic_dhf("Ne", "cc-pvdz", decontract=True)
    t1 = time.time() - t
    files = list((tmp_path / "amfx2c").glob("Ne_*.npz"))
    assert len(files) == 1
    t = time.time()
    a2, m2 = amfx2c.atomic_dhf("Ne", "cc-pvdz", decontract=True)
    t2 = time.time() - t
    assert np.allclose(m1.make_rdm1(), m2.make_rdm1()) and t2 < 0.5 * t1
    # another basis is another entry
    amfx2c.atomic_dhf("Ne", "sto-3g", decontract=True)
    assert len(list((tmp_path / "amfx2c").glob("Ne_*.npz"))) == 2
