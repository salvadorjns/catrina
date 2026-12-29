"""SMD validation: 15 neutral solutes in water, M05-2X/6-31G* at M05-2X optimized geometries, against the
experimental hydration free energies of the Minnesota Solvation Database (kcal/mol). Run: python tools/smd_validation.py
Result (CATRINA 1.0, PySCF 2.15): MSE -0.16, MUE 0.47 kcal/mol; water itself is the one outlier (-8.86 vs -6.31).
That outlier belongs to SMD, not to this implementation: Q-Chem's independent SMD gives -8.75 (M06-2X/6-31G*),
-8.53 (PBE0) and -8.27 (B3LYP) for water (Lange & Herbert / Herbert group, J. Chem. Theory Comput. 12, 332 (2016),
SI Table S8); its methanol -4.75 and hexane 2.39 match ours as well."""
import numpy as np, json, sys, warnings
warnings.filterwarnings("ignore")
from rdkit import Chem
from rdkit.Chem import AllChem
from pyscf import gto, dft
from catrina import ts as TS
from catrina.geometry import optimize
EXP = {"O": -6.31, "CO": -5.11, "CCO": -5.01, "CC(C)=O": -3.85, "c1ccccc1": -0.87, "C": 2.00, "N": -4.31,
       "CC(=O)O": -6.69, "Oc1ccccc1": -6.62, "Cc1ccccc1": -0.89, "CC#N": -3.89, "COC": -1.91, "CCCCCC": 2.48,
       "NC(C)=O": -9.71, "ClC(Cl)Cl": -1.07}
out = {}
for smi, exp in EXP.items():
    m = Chem.AddHs(Chem.MolFromSmiles(smi)); AllChem.EmbedMolecule(m, randomSeed=1); AllChem.MMFFOptimizeMolecule(m)
    sym = [a.GetSymbol() for a in m.GetAtoms()]; X = m.GetConformer().GetPositions()/0.529177210903
    surf = TS.AnalyticSurface(sym, "6-31g*", "rks", "m05-2x")
    o = optimize(surf, X.ravel(), gtol=3e-4)
    mol = gto.M(atom=[[s, x] for s, x in zip(sym, o["coords_bohr"])], unit="Bohr", basis="6-31g*", verbose=0)
    g = dft.RKS(mol, xc="m05-2x"); g.grids.level=4; g.conv_tol=1e-10; g.kernel()
    s = dft.RKS(mol, xc="m05-2x").SMD(); s.grids.level=4; s.with_solvent.solvent="water"; s.conv_tol=1e-10; s.kernel()
    dg = (s.e_tot - g.e_tot)*627.509474; cds = s.with_solvent.get_cds()*627.509474
    out[smi] = (dg, cds, exp); print(f"{smi:12s} SMD {dg:7.2f}  CDS {cds:6.2f}  exp {exp:6.2f}  err {dg-exp:+.2f}", flush=True)
err = np.array([v[0]-v[2] for v in out.values()])
print("MSE", err.mean(), "MUE", np.abs(err).mean())
json.dump(out, open("smd_validation.json","w"))
