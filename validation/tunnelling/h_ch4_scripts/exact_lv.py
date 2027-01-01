import json, sys, time, numpy as np, warnings; warnings.filterwarnings("ignore")
from catrina import rpmd_reduced as RR
from catrina.rpmd_collinear import exact_numerator
S = RR.ReducedSurface(json.load(open("hch4_grids.json")))
n1, n2 = int(sys.argv[1]), int(sys.argv[2])
surf = S.adiabatic_surface((n1, n2), zero="classical")
En = np.concatenate([np.arange(0.018, 0.055, 0.00025), np.arange(0.055, 0.1401, 0.002)])
Ts = [300., 400., 500., 700., 1000.]
t = time.time()
K, En, Nv, inf = exact_numerator(surf, Ts, En, dx=0.04, vmax=0.17)
json.dump({"levels": [n1, n2], "K": K, "E": En.tolist(), "N": Nv.tolist(), "info": inf, "seconds": time.time() - t},
          open(f"exact_lv_{n1}{n2}.json", "w"), indent=1)
print(n1, n2, K, f"{time.time()-t:.0f}s", flush=True)
