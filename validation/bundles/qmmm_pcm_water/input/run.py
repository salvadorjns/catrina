"""Point-charge embedding (QM/MM) and the four PCM models for water against PySCF."""
import json
import numpy as np

WATER = "O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692"


def emit(system, observable, results, oracle, comparisons):
    print("@@BUNDLE " + json.dumps({"system": system, "observable": observable, "results": results,
                                    "oracle": oracle, "comparisons": comparisons}, default=float))


from pyscf import gto, scf, qmmm
from catrina.scf_native import NativeSCF
from catrina.perturbations import PerturbedNucleus
from catrina.solvation import PCMSolvent
mol = gto.M(atom=WATER, basis="6-31g*", verbose=0)
coords = np.array([[2.0, 1.0, 0.5], [-2.0, 0.5, 1.5]]) / 0.529177210903
q = np.array([0.4, -0.6])
mm = qmmm.mm_charge(scf.RHF(mol), coords * 0.529177210903, q).run(conv_tol=1e-12)
pert = PerturbedNucleus(mol, charges=list(zip(q, coords)))
s = NativeSCF(mol, "rhf", conv=1e-12, nuclear_model=pert); e_mm = s.kernel().e_tot + pert.energy_classical()
comps = [{"name": "E(QM/MM)", "value": e_mm, "reference": mm.e_tot, "tol": 1e-8, "unit": "Eh"}]
res, ref = {"qmmm": e_mm}, {"qmmm": mm.e_tot}
for model in ("C-PCM", "COSMO", "IEF-PCM", "SS(V)PE"):
    m = scf.RHF(mol).PCM(); m.with_solvent.method = model; m.with_solvent.eps = 78.3553; m.conv_tol = 1e-12; m.kernel()
    r = NativeSCF(mol, "rhf", conv=1e-12, environment=PCMSolvent(mol, model, eps=78.3553)).kernel()
    res[model], ref[model] = r.e_tot, m.e_tot
    comps.append({"name": f"E({model})", "value": r.e_tot, "reference": m.e_tot, "tol": 1e-9, "unit": "Eh"})
emit("H2O 6-31G* RHF", "QM/MM and PCM total energies", res,
     {"values": ref, "source": "pyscf.qmmm.mm_charge and pyscf.solvent.pcm",
      "independence": "E2: shares libcint, basis, Bondi radii and the York-Karplus constants"}, comps)
