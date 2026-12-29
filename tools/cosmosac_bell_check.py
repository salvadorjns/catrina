"""Cross-check of CATRINA's COSMO-SAC-dsp against the NIST reference values of Bell et al., J. Chem. Theory Comput.
16, 2635 (2020). Needs a clone of https://github.com/usnistgov/COSMOSAC (its UD sigma profiles may be used for
non-profit academic work but not redistributed, so CATRINA does not ship them):

    python tools/cosmosac_bell_check.py /path/to/COSMOSAC [n_pairs]

Result (CATRINA 1.0): 300 random mixtures of validation_data.csv, max |d ln gamma| 4e-5 (total), 6e-6
(combinatorial), 2e-16 (dispersion); the residual difference is the 1e-8 convergence tolerance."""
import sys, zipfile, io
import numpy as np
import pandas as pd
from catrina import cosmosac as CS


def run(root, n=300, seed=0):
    with zipfile.ZipFile(f"{root}/profiles/validation_data.zip") as z:
        df = pd.read_csv(io.BytesIO(z.read("validation_data.csv"))).dropna()
    df = df.sample(n, random_state=seed)
    cache = {}

    def get(k):
        if k not in cache:
            cache[k] = CS.read_sigma_file(f"{root}/profiles/UD/sigma3/{k}.sigma")
        return cache[k]
    err = {"total": 0.0, "comb": 0.0, "disp": 0.0}
    for _, r in df.iterrows():
        tot, pt = CS.ln_gamma([get(r.InChIKey0), get(r.InChIKey1)], [r.z0_molar, r.z1_molar], T=r.T_K, parts=True)
        err["total"] = max(err["total"], abs(tot[0] - r.lngamma0))
        err["comb"] = max(err["comb"], abs(pt["combinatorial"][0] - r.lngamma0_comb))
        err["disp"] = max(err["disp"], abs(pt["dispersion"][0] - r.lngamma0_disp))
    return err


if __name__ == "__main__":
    print(run(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 300))
