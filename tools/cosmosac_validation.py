"""COSMO-SAC validation: infinite-dilution activity coefficients at 298 K against experiment (ln gamma_inf), for
COSMO-SAC 2002 and COSMO-SAC-dsp, with (a) CATRINA's own BP86/def2-TZVP C-PCM surfaces (always) and (b) the DMol3
sigma profiles of the University of Delaware database that the published parameters were fitted to (if a clone of
usnistgov/COSMOSAC is given, CATRINA_COSMOSAC_ROOT).

Experimental gamma_inf: water in n-hexane from its solubility, x = 3.3-4.6e-4 at 25 C (IUPAC-NIST Solubility Data
Series 81), gamma ~ 2500; the others from the DECHEMA activity-coefficient compilations as used in COSMO-SAC
benchmarks. Results are printed and summarized in docs/beyond.tex.
Run: python tools/cosmosac_validation.py"""
import os, pickle, warnings
warnings.filterwarnings("ignore")
import numpy as np
from catrina import cosmosac as CS

MOLS = {"water": "O", "methanol": "CO", "ethanol": "CCO", "acetone": "CC(C)=O", "benzene": "c1ccccc1",
        "hexane": "CCCCCC", "chloroform": "ClC(Cl)Cl", "1-octanol": "CCCCCCCCO"}
UD = {"water": "WATER", "methanol": "METHANOL", "ethanol": "ETHANOL", "acetone": "ACETONE", "benzene": "BENZENE",
      "hexane": "N-HEXANE", "chloroform": "CHLOROFORM", "1-octanol": "1-OCTANOL"}
EXP = {("methanol", "water"): 1.6, ("ethanol", "water"): 3.8, ("acetone", "water"): 7.0,
       ("benzene", "water"): 2490.0, ("hexane", "water"): 4.5e5, ("chloroform", "water"): 820.0,
       ("water", "hexane"): 2500.0, ("water", "1-octanol"): 4.0, ("benzene", "hexane"): 1.45,
       ("ethanol", "hexane"): 30.0}


def pyscf_surfaces(cache="cosmosac_surfaces.pkl"):
    from rdkit import Chem
    from rdkit.Chem import AllChem
    from pyscf import gto
    S = pickle.load(open(cache, "rb")) if os.path.exists(cache) else {}
    for n, smi in MOLS.items():
        if n in S:
            continue
        m = Chem.AddHs(Chem.MolFromSmiles(smi))
        AllChem.EmbedMolecule(m, randomSeed=1)
        AllChem.MMFFOptimizeMolecule(m)
        mol = gto.M(atom=[[a.GetSymbol(), p] for a, p in zip(m.GetAtoms(), m.GetConformer().GetPositions())],
                    basis="def2-tzvp", verbose=0)
        S[n] = CS.cosmo_surface(mol)
        pickle.dump(S, open(cache, "wb"))
    return S


def from_surface(s, model):
    if model == "2002":
        return {"p": CS.sigma_profile(s), "area": float(s["area"].sum()), "volume": s["volume"]}
    return CS.profiles_from_segments(s["symbols"], s["X"], s["xyz"], s["q"], s["area"], s["atom"],
                                     float(s["area"].sum()), s["volume"])


def table(comps, label):
    err = []
    for (a, b), g in EXP.items():
        l = CS.ln_gamma_inf(comps[a], comps[b])
        err.append(l - np.log(g))
        print(f"  {label:18s} {a:>10s} in {b:<9s} ln g {l:6.2f}  exp {np.log(g):6.2f}")
    err = np.array(err)
    print(f"  {label:18s} MAE {np.mean(np.abs(err)):.2f}   RMSE {np.sqrt(np.mean(err ** 2)):.2f}")
    return err


if __name__ == "__main__":
    root = os.environ.get("CATRINA_COSMOSAC_ROOT", "/tmp/ext/COSMOSAC")
    if os.path.exists(f"{root}/profiles/UD"):
        names = {l.split()[3]: l.split()[-1] for l in open(f"{root}/profiles/UD/complist.txt") if len(l.split()) > 5}
        for model, sub in (("2002", "sigma"), ("dsp", "sigma3")):
            table({k: CS.read_sigma_file(f"{root}/profiles/UD/{sub}/{names[v]}.sigma") for k, v in UD.items()},
                  f"DMol3 {model}")
    S = pyscf_surfaces(os.environ.get("CATRINA_COSMOSAC_CACHE", "cosmosac_surfaces.pkl"))
    for model in ("2002", "dsp"):
        table({k: from_surface(v, model) for k, v in S.items()}, f"CATRINA {model}")
