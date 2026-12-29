"""COSMO-SAC validation: infinite-dilution activity coefficients at 298 K against experiment (ln gamma).
Result (BP86/def2-TZVP C-PCM surfaces): MAE 1.65 in ln gamma; hydrophobic solutes in water too low by 2-3, water
in hexane too high by 6. The implementation is consistent (Gibbs-Duhem); the accuracy is not yet that of
published COSMO-SAC, whose parameters belong to DMol3 surfaces."""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pickle, os
from rdkit import Chem
from rdkit.Chem import AllChem
from pyscf import gto
from catrina import cosmosac as CS
mols = {"water":"O","methanol":"CO","ethanol":"CCO","acetone":"CC(C)=O","benzene":"c1ccccc1","hexane":"CCCCCC","chloroform":"ClC(Cl)Cl","1-octanol":"CCCCCCCCO"}
comp = pickle.load(open("/tmp/cs_comp.pkl","rb")) if os.path.exists("/tmp/cs_comp.pkl") else {}
for n, smi in mols.items():
    if n in comp: continue
    m = Chem.AddHs(Chem.MolFromSmiles(smi)); AllChem.EmbedMolecule(m, randomSeed=1); AllChem.MMFFOptimizeMolecule(m)
    mol = gto.M(atom=[[a.GetSymbol(), p] for a, p in zip(m.GetAtoms(), m.GetConformer().GetPositions())], basis="def2-svp", verbose=0)
    c = CS.component(mol, basis="def2-tzvp"); c.pop("surface"); comp[n] = c
    pickle.dump(comp, open("/tmp/cs_comp.pkl","wb"))
    print(n, "area", round(c["area"],2), "vol", round(c["volume"],2), flush=True)
EXP = {("methanol","water"): 1.6, ("ethanol","water"): 3.8, ("acetone","water"): 7.0, ("benzene","water"): 2490.0,
       ("hexane","water"): 4.5e5, ("chloroform","water"): 820.0, ("water","hexane"): 400.0, ("water","1-octanol"): 4.0,
       ("benzene","hexane"): 1.45, ("ethanol","hexane"): 30.0}
err=[]
for (a,b), g in EXP.items():
    l = CS.ln_gamma_inf(comp[a], comp[b]); err.append(l-np.log(g))
    print(f"{a} in {b}: ln g_inf {l:6.2f}  exp {np.log(g):6.2f}", flush=True)
print("MAE ln", np.mean(np.abs(err)))
