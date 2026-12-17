"""Two-component CASSCF(4,4) and SC-NEVPT2 of water (6-31G) against PySCF."""
import json
import numpy as np

WATER = "O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692"


def emit(system, observable, results, oracle, comparisons):
    print("@@BUNDLE " + json.dumps({"system": system, "observable": observable, "results": results,
                                    "oracle": oracle, "comparisons": comparisons}, default=float))


from pyscf import gto, scf, mcscf, mrpt
from catrina.mcscf2c import GASSCF
from catrina.nevpt2 import nevpt2_from_gasscf
mol = gto.M(atom=WATER, basis="6-31g", verbose=0)
mf = scf.RHF(mol).run(conv_tol=1e-12)
mc = mcscf.CASSCF(mf, 4, 4); mc.conv_tol = 1e-12; mc.conv_tol_grad = 1e-8; mc.kernel()
e2_ref = mrpt.NEVPT(mc).kernel()
g = GASSCF(mol, 6, 8, 4, log=lambda x: None); g.kernel(gtol=1e-7)
r = nevpt2_from_gasscf(g, log=lambda x: None)
emit("H2O 6-31G CAS(4,4)", "CASSCF energy and SC-NEVPT2 correction", {"e_casscf": g.e_tot, "e2_nevpt2": r["E2"]},
     {"values": {"e_casscf": mc.e_tot, "e2_nevpt2": e2_ref}, "source": "PySCF mcscf.CASSCF and mrpt.NEVPT (SC-NEVPT2)",
      "independence": "E2: shares libcint and basis; spin-adapted vs spinor determinant algorithms"},
     [{"name": "E(CASSCF)", "value": g.e_tot, "reference": mc.e_tot, "tol": 1e-8, "unit": "Eh"},
      {"name": "E2(SC-NEVPT2)", "value": r["E2"], "reference": e2_ref, "tol": 1e-6, "unit": "Eh"}])
