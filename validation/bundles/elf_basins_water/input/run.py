"""ELF basin populations of water (B3LYP/cc-pVDZ)."""
import json
import numpy as np

WATER = "O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692"


def emit(system, observable, results, oracle, comparisons):
    print("@@BUNDLE " + json.dumps({"system": system, "observable": observable, "results": results,
                                    "oracle": oracle, "comparisons": comparisons}, default=float))


from pyscf import gto
from catrina import electronic_state as es
from catrina.elf_topology import analyse
mol = gto.M(atom=WATER, basis="cc-pvdz", verbose=0)
r = analyse(mol, es.run_state(mol, "rks/b3lyp").dm4, spacing=0.12)
pops = {}
for b in r["basins"]:
    pops.setdefault(b["type"], []).append(round(b["population"], 4))
lit = {"C(O1)": (2.05, 2.25), "V(O1)": (2.15, 2.35), "V(O1,H2)": (1.55, 1.75), "V(O1,H3)": (1.55, 1.75)}
comps = []
for k, (lo, hi) in lit.items():
    for i, x in enumerate(pops.get(k, [float("nan")])):
        comps.append({"name": f"{k}[{i}]", "value": x, "reference": 0.5 * (lo + hi), "tol": 0.5 * (hi - lo), "unit": "e"})
comps.append({"name": "total electrons", "value": r["quadrature_electrons"], "reference": 10.0, "tol": 0.02, "unit": "e"})
emit("H2O cc-pVDZ B3LYP", "ELF basin populations", pops,
     {"values": lit, "source": "literature ranges of topological ELF populations (Silvi & Savin 1994; Noury et al. 1999)",
      "independence": "E3 (ranges): different programs, bases and functionals in the literature; a range, not a value"}, comps)
