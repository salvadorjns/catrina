"""GIAO NMR shielding of water (RHF/cc-pVDZ) against the pyscf-properties implementation."""
import json
import numpy as np

WATER = "O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692"


def emit(system, observable, results, oracle, comparisons):
    print("@@BUNDLE " + json.dumps({"system": system, "observable": observable, "results": results,
                                    "oracle": oracle, "comparisons": comparisons}, default=float))


from pyscf import gto
from catrina.scf_native import NativeSCF
from catrina import nmr
mol = gto.M(atom=WATER, basis="cc-pvdz", verbose=0)
s = NativeSCF(mol, "rhf", conv=1e-12); r = s.kernel()
iso = nmr.isotropic(nmr.shielding(s, r))
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
from pyscf import scf
from oracle_pyscf_nmr import pyscf_shielding      # wrapper around pyscf-properties (PySCF 2.15 API fixes)
mf = scf.RHF(mol).run(conv_tol=1e-12)
ref = [float(np.trace(t) / 3) for t in pyscf_shielding(mf, None)]
comps = [{"name": f"sigma_iso({mol.atom_symbol(k)}{k + 1})", "value": iso[k], "reference": ref[k], "tol": 1e-4, "unit": "ppm"}
         for k in range(mol.natm)]
emit("H2O cc-pVDZ RHF", "isotropic GIAO shielding", {"sigma_iso": iso.tolist()},
     {"values": ref, "source": "pyscf-properties prop.nmr.rhf (GIAO), through input/oracle_pyscf_nmr.py (batched-vind fix for PySCF 2.15)",
      "independence": "E2: shares libcint London integrals, basis"}, comps)
