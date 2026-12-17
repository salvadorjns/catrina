"""Born-Oppenheimer MD of water (RHF/STO-3G), velocity Verlet, against PySCF NVE."""
import json
import numpy as np

WATER = "O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692"


def emit(system, observable, results, oracle, comparisons):
    print("@@BUNDLE " + json.dumps({"system": system, "observable": observable, "results": results,
                                    "oracle": oracle, "comparisons": comparisons}, default=float))


from pyscf import gto, scf
import pyscf.md as pmd
from catrina import dynamics as dy
mol = gto.M(atom=WATER, basis="sto-3g", verbose=0)
v0 = np.array([[0, 0, 0.0], [0, 2e-4, 1e-4], [0, -2e-4, 1e-4]])
tr = dy.run_bomd(mol, "rhf", steps=5, dt=10.0, veloc=v0, log=lambda x: None)
mf = scf.RHF(mol.copy()); mf.conv_tol = 1e-12
integ = pmd.NVE(mf, dt=10, steps=6, veloc=v0.copy()); integ.incore_anyway = True; integ.frames = []; integ.verbose = 0
integ.run()
comps = [{"name": f"max|dx| frame {k}", "value": float(np.abs(f.coord - tr["coords"][k]).max()), "reference": 0.0,
          "tol": 1e-7, "unit": "bohr"} for k, f in enumerate(integ.frames)]
comps.append({"name": "Etot drift", "value": max(tr["etot"]) - min(tr["etot"]), "reference": 0.0, "tol": 2e-5, "unit": "Eh"})
emit("H2O STO-3G RHF, 5 steps of 10 au", "trajectory and energy conservation", {"etot": tr["etot"], "epot": tr["epot"]},
     {"values": {"epot": [f.epot for f in integ.frames]}, "source": "PySCF md.NVE with analytic RHF gradients",
      "independence": "E2: shares libcint and basis; finite-difference vs analytic gradients"}, comps)
