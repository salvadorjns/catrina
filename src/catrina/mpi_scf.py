"""catrina-mpi: one SCF calculation distributed over MPI processes (several nodes), through mpi4pyscf
(github.com/pyscf/mpi4pyscf, GPL-3.0; not shipped with CATRINA, which is BSD-3).

    catrina-mpi fetch                                   # clones mpi4pyscf into ~/.local/share/catrina/mpi4pyscf
    mpirun -np 8 catrina-mpi run mol.xyz --method rks --xc pbe0 --basis def2-tzvp

The Fock build (J/K, and the exchange-correlation quadrature for KS) is distributed; the result is identical to
the serial PySCF energy (tests: RHF, RKS/PBE0 and UHF of small molecules to 1e-11 Eh with 2 processes). Scope:
RHF/UHF/RKS/UKS energies with the nonrelativistic Hamiltonian. mpi4pyscf's distributed CCSD did not finish with
PySCF 2.15 on the test machine (it hangs), so CATRINA does not offer it; correlated methods stay single-node
(OpenMP) and catrina-campaign distributes independent jobs.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

DEST = Path(os.environ.get("CATRINA_MPI4PYSCF", Path.home() / ".local" / "share" / "catrina" / "mpi4pyscf"))
URL = "https://github.com/pyscf/mpi4pyscf.git"


def _import():
    try:
        import mpi4pyscf  # noqa: F401
        return True
    except ImportError:
        if (DEST / "mpi4pyscf").exists():
            sys.path.insert(0, str(DEST))
            try:
                import mpi4pyscf  # noqa: F401
                return True
            except ImportError:
                return False
        return False


def main(argv=None):
    ap = argparse.ArgumentParser(prog="catrina-mpi", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("fetch")
    r = sub.add_parser("run")
    r.add_argument("structure")
    r.add_argument("--method", default="rhf", choices=("rhf", "uhf", "rks", "uks"))
    r.add_argument("--xc", default="pbe0")
    r.add_argument("--basis", default="def2-svp")
    r.add_argument("--charge", type=int, default=0)
    r.add_argument("--multiplicity", type=int, default=1)
    r.add_argument("--conv", type=float, default=1e-10)
    r.add_argument("--json", default="")
    a = ap.parse_args(argv)
    if a.cmd == "fetch":
        if (DEST / ".git").exists():
            subprocess.run(["git", "-C", str(DEST), "pull", "-q"], check=False)
        else:
            DEST.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(["git", "clone", "-q", "--depth", "1", URL, str(DEST)], check=True)
        print(f"mpi4pyscf (GPL-3.0) in {DEST}; it also needs mpi4py and an MPI library")
        return 0
    if not _import():
        raise SystemExit("catrina-mpi needs mpi4py and mpi4pyscf: pip install mpi4py; catrina-mpi fetch")
    from mpi4py import MPI
    from catrina.methods_extra import build_mol
    mol = build_mol(a.structure, a.basis, a.charge, a.multiplicity)
    t0 = time.time()
    if a.method in ("rhf", "uhf"):
        from mpi4pyscf import scf
        mf = (scf.RHF if a.method == "rhf" else scf.UHF)(mol)
    else:
        from mpi4pyscf import dft
        mf = (dft.RKS if a.method == "rks" else dft.UKS)(mol)
        mf.xc = a.xc
    mf.conv_tol = a.conv
    mf.verbose = 0
    e = float(mf.kernel())
    res = {"method": a.method, "xc": a.xc if a.method in ("rks", "uks") else None, "basis": a.basis, "e_tot": e,
           "converged": bool(mf.converged), "mpi_processes": MPI.COMM_WORLD.Get_size(),
           "seconds": time.time() - t0, "engine": "mpi4pyscf"}
    print(f"catrina-mpi {a.method}: E = {e:.12f} Eh  converged={mf.converged}  processes={res['mpi_processes']}  "
          f"{res['seconds']:.1f} s")
    path = Path(a.json) if a.json else Path(f"{Path(a.structure).stem}_{a.method}_mpi.json")
    path.write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
