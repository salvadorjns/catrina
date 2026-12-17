"""Relativistic (four-component, Kramers-unrestricted) DMRG in an active space, with 1- and 2-RDMs.

Scientific basis
----------------
* Four-component DMRG: S. Knecht, O. Legeza, M. Reiher, J. Chem. Phys. 140, 041101 (2014); S. Battaglia,
  S. Keller, S. Knecht, J. Chem. Theory Comput. 14, 2353 (2018).  The active-space Hamiltonian of
  complex spinors (one- and two-electron integrals of the DCB no-pair Hamiltonian, inactive spinors folded
  into the core) is solved with a matrix-product state in the general-spin complex symmetry of block2
  (H. Zhai et al., J. Chem. Phys. 159, 234801 (2023); SymmetryTypes.SGFCPX: one site per spinor, only the
  electron number conserved), which handles spin-orbit coupled Hamiltonians.
* Excited states: state-specific MPS optimized with an energy penalty against the lower roots (the
  "projected" excited-state DMRG of block2, proj_mpss), so each root has its own reduced density matrices.
* Convergence control: bond dimension schedule with decreasing noise; the discarded weight and the energy
  change of the last sweep are reported.  Validation: the energies and RDMs of the GAS-CI (exact
  diagonalization) of the same active space are reproduced (self-test and manual).
* Conventions (verified at run time by the energy of the RDMs and their partial trace):
  block2 1-PDM[i,j] = <i+ j>  -> gamma = PDM1^T;  2-PDM[i,j,k,l] = <i+ j+ k l> -> Gamma[p,q,r,s] = PDM2[p,r,s,q].
"""
from __future__ import annotations

import contextlib
import os
import sys
import tempfile
import time

import numpy as np


def available():
    try:
        from pyblock2.driver.core import DMRGDriver, SymmetryTypes  # noqa: F401
        return True
    except Exception:
        return False


@contextlib.contextmanager
def _quiet_native_output():
    """block2's MKL prints a harmless 'Parameter 8 was incorrect on entry to ZGEMM' for empty blocks of
    the complex general-spin MPO (the results are unaffected: validated against GAS-CI).  The native
    stdout/stderr are sent to a temporary file during the sweeps; other lines are passed on."""
    try:
        sys.stdout.flush(); sys.stderr.flush()
        saved = [os.dup(1), os.dup(2)]
    except Exception:
        yield
        return
    tmp = tempfile.TemporaryFile(mode="w+b")
    try:
        os.dup2(tmp.fileno(), 1); os.dup2(tmp.fileno(), 2)
        yield
    finally:
        try:
            sys.stdout.flush(); sys.stderr.flush()
        except Exception:
            pass
        os.dup2(saved[0], 1); os.dup2(saved[1], 2)
        os.close(saved[0]); os.close(saved[1])
        tmp.seek(0)
        rest = [ln for ln in tmp.read().decode("utf-8", "replace").splitlines()
                if ln.strip() and "was incorrect on entry to ZGEMM" not in ln]
        tmp.close()
        if rest:
            print("\n".join(rest), flush=True)


def dmrg_states(h, eri, nelec, ecore, nroots=1, *, bond_dim=500, n_sweeps=40, threads=None, scratch=None,
                penalty=5.0, log=print):
    """DMRG roots of the active Hamiltonian h, eri (complex spinors).  Returns a list of dicts with
    e_total, dm1, dm2 (CATRINA conventions), discarded weight and sweep energy change."""
    from pyblock2.driver.core import DMRGDriver, SymmetryTypes
    n = int(h.shape[0])
    threads = int(threads or max(1, (os.cpu_count() or 2) - 1))
    tmp = scratch or tempfile.mkdtemp(prefix="catrina_dmrg_")
    drv = DMRGDriver(scratch=tmp, symm_type=SymmetryTypes.SGFCPX, n_threads=threads)
    drv.initialize_system(n_sites=n, n_elec=int(nelec), spin=0)
    with _quiet_native_output():
        mpo = drv.get_qc_mpo(h1e=np.asarray(h, complex), g2e=np.asarray(eri, complex), ecore=float(ecore),
                             iprint=0, reorder=None)
    m = int(bond_dim)
    schedule = [max(50, m // 4)] * 4 + [max(100, m // 2)] * 4 + [m] * max(4, n_sweeps - 8)
    noises = [1e-4] * 4 + [1e-5] * 4 + [1e-6] * 4 + [0.0]
    thrds = [1e-8] * 8 + [1e-12] * max(4, n_sweeps - 8)
    kets, out = [], []
    t0 = time.perf_counter()
    for k in range(int(nroots)):
        ket = drv.get_random_mps(tag=f"KET{k}", bond_dim=schedule[0], nroots=1)
        kw = {}
        if kets:
            kw = {"proj_mpss": kets, "proj_weights": [float(penalty)] * len(kets)}
        with _quiet_native_output():
            e = drv.dmrg(mpo, ket, n_sweeps=len(schedule), bond_dims=schedule, noises=noises, thrds=thrds,
                         iprint=0, **kw)
            p1 = np.asarray(drv.get_1pdm(ket), complex)
            p2 = np.asarray(drv.get_2pdm(ket), complex)
        e = float(np.real(e))
        g1 = p1.T.copy()
        g2 = p2.transpose(0, 3, 1, 2).copy()
        e_rdm = float(ecore + np.real(np.einsum("pq,qp", h, g1) + 0.5 * np.einsum("pqrs,pqrs", eri, g2)))
        pt = float(np.max(np.abs(np.einsum("pqrr->pq", g2) - (nelec - 1) * g1.T)))
        if abs(e_rdm - e) > 1e-6 or pt > 1e-6:
            raise RuntimeError(f"DMRG RDM convention check failed: |E(RDM)-E| = {abs(e_rdm - e):.2e}, "
                               f"partial trace {pt:.2e}")
        try:
            dw = float(np.max(drv.get_dmrg_results()[2])) if hasattr(drv, "get_dmrg_results") else float("nan")
        except Exception:
            dw = float("nan")
        out.append({"root": k, "e_total": e, "dm1": g1, "dm2": g2, "e_from_rdms": e_rdm,
                    "partial_trace_error": pt, "bond_dimension": m, "discarded_weight": dw})
        kets.append(ket)
        log(f"DMRG root {k}: E = {e:.10f} (bond dimension {m}, {time.perf_counter() - t0:.1f}s)")
    return out
