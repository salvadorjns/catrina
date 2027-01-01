import json, time, numpy as np, warnings; warnings.filterwarnings("ignore")
from pyscf import gto, scf, cc
from catrina import rpmd_reduced as RR
d = json.load(open("hch4_grids.json")); S = RR.ReducedSurface(d); m = S.model
q4, v4, _, _ = S.saddle((1.69, 2.72)); r1s, r2s = S.c2d.to_bonds(*q4[:2]); ss = q4[2:] / S.cs
geoms = {"ts": m.atoms(r1s, r2s, ss), "reactant": m.atoms(10.0, S.r2_e, S.s_star(10.0, S.r2_e))}
out = {}
for basis in ("cc-pvdz", "cc-pvtz", "cc-pvqz"):
    out[basis] = {}
    for k, g in geoms.items():
        t = time.time()
        mol = gto.M(atom=g, basis=basis, spin=1, verbose=0, symmetry=True, max_memory=5000)
        mf = scf.UHF(mol).run(conv_tol=1e-10)
        c = cc.UCCSD(mf, frozen=1).run(conv_tol=1e-8)
        et = c.ccsd_t()
        out[basis][k] = {"hf": mf.e_tot, "corr": c.e_corr + et, "s": time.time() - t}
        print(basis, k, out[basis][k], flush=True)
    json.dump(out, open("barrier_cbs.json", "w"), indent=1)
