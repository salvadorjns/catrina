import json, sys, time, numpy as np, warnings; warnings.filterwarnings("ignore")
from catrina import rpmd_reduced as RR
from catrina.rpmd_collinear import exact_numerator
S = RR.ReducedSurface(json.load(open("hch4_grids.json")))
which, dx = sys.argv[1], float(sys.argv[2])
surf = S.c2d if which == "rel" else S.adiabatic_surface()
En = np.concatenate([np.arange(0.008, 0.045, 0.00025), np.arange(0.045, 0.1201, 0.002)])
Ts = [300., 400., 500., 700., 1000.]
t = time.time()
K, En, Nv, inf = exact_numerator(surf, Ts, En, dx=dx)
json.dump({"K": K, "E": En.tolist(), "N": Nv.tolist(), "info": inf, "seconds": time.time() - t},
          open(f"exact_{which}_{dx}.json", "w"), indent=1)
print(which, dx, K, f"{time.time()-t:.0f}s", flush=True)
