"""MPI distribution of the QTAIM/IQA work of one molecule (mpi4py, BSD-2; optional extra ``catrina[mpi]``).

    mpirun -np 4 catrina-scf mol.xyz --method rhf --basis cc-pvdz --iqa qtaim

Every rank runs the same SCF (cheap next to IQA) and builds the same grid. The rest is split between the ranks:
- the gradient paths of the grid points are traced in contiguous slices and the basin labels gathered;
- the Poisson solves for the exchange (or 2-RDM) pair densities are split basin by basin;
- the analytic row-sum checks are split by orbital pair.
The partial matrices are summed with Allreduce, so every rank ends with the same IQA tables. Only rank 0 writes
files and prints; the other ranks write to a private temporary folder that is removed at the end.

mpi4py is imported only when the process was started by an MPI launcher (Open MPI, MPICH/Hydra, Intel MPI, Slurm
srun with PMI), so ordinary runs never initialize MPI.
"""
from __future__ import annotations

import os

import numpy as np

_LAUNCH_VARS = ("OMPI_COMM_WORLD_SIZE", "PMI_SIZE", "PMIX_RANK", "MPI_LOCALNRANKS", "MV2_COMM_WORLD_SIZE")
_COMM = False                     # False: not looked up yet; None: no MPI


def comm():
    """MPI.COMM_WORLD when started by an MPI launcher with more than one rank, else None."""
    global _COMM
    if _COMM is not False:
        return _COMM
    _COMM = None
    if os.environ.get("CATRINA_NO_MPI") or not any(v in os.environ for v in _LAUNCH_VARS):
        return None
    try:
        from mpi4py import MPI
    except ImportError:
        return None
    c = MPI.COMM_WORLD
    if c.Get_size() > 1:
        _COMM = c
    return _COMM


def size():
    c = comm()
    return 1 if c is None else c.Get_size()


def rank():
    c = comm()
    return 0 if c is None else c.Get_rank()


def chunk(n):
    """Contiguous slice of range(n) owned by this rank (balanced to one element)."""
    s, r = size(), rank()
    lo = (n * r) // s
    hi = (n * (r + 1)) // s
    return slice(lo, hi)


def mine(n):
    """Indices of range(n) owned by this rank, round robin (for items of similar cost such as basins)."""
    return range(rank(), n, size())


def allreduce(a):
    """Elementwise sum of a numpy array over the ranks (the array itself when serial)."""
    c = comm()
    if c is None:
        return a
    a = np.ascontiguousarray(a)
    out = np.empty_like(a)
    from mpi4py import MPI
    c.Allreduce(a, out, op=MPI.SUM)
    return out


def allgather_slices(local, n, dtype=None):
    """Concatenate the per-rank contiguous slices (as made by chunk(n)) on every rank."""
    c = comm()
    if c is None:
        return local
    parts = c.allgather(np.asarray(local, dtype=dtype))
    out = np.concatenate(parts) if parts else np.zeros(0)
    assert len(out) == n
    return out
