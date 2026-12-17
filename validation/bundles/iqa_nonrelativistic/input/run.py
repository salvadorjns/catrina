"""Interacting quantum atoms (nonrelativistic): water HF/6-31G and B3LYP/6-31G with QTAIM basins, LiH FCI/6-31G,
and the H2 (triplet) dissociation limit. Oracles: exact identities of the partition (closure, analytic Coulomb
and exchange energies of the same density matrices, dissociation into atoms)."""
import json
import numpy as np


def emit(system, observable, results, oracle, comparisons):
    print("@@BUNDLE " + json.dumps({"system": system, "observable": observable, "results": results,
                                    "oracle": oracle, "comparisons": comparisons}, default=float))


from pyscf import gto, scf
from catrina import iqa

comps, results = [], {}
iu = np.triu_indices(3, 1)
water = gto.M(atom="O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692", basis="6-31g", verbose=0)
mf = scf.RHF(water).run(conv_tol=1e-11)
dm = mf.make_rdm1()
J, K = mf.get_jk()
r = iqa.iqa(water, mo_coeff=mf.mo_coeff, mo_occ=mf.mo_occ, e_ref=mf.e_tot, partition="qtaim", level="normal")
results["water_hf"] = r.to_dict()
tot = lambda M: float(np.trace(M) + M[iu].sum())                                           # noqa: E731
comps += [
    {"name": "water HF closure E_IQA", "value": r.E_iqa, "reference": mf.e_tot, "tol": 5e-5, "unit": "Eh"},
    {"name": "water HF sum V_cl = J", "value": tot(r.Vcl), "reference": 0.5 * np.einsum("ij,ji", dm, J), "tol": 2e-5, "unit": "Eh"},
    {"name": "water HF sum V_x = -K/4", "value": tot(r.Vxc), "reference": -0.25 * np.einsum("ij,ji", dm, K), "tol": 2e-5, "unit": "Eh"},
    {"name": "water HF sum T = <T>", "value": float(r.T.sum()), "reference": np.einsum("ij,ji", dm, water.intor("int1e_kin")), "tol": 3e-5, "unit": "Eh"},
    {"name": "water QTAIM max |L_A|", "value": r.checks["L_max_abs"], "reference": 0.0, "tol": 2e-3, "unit": "Eh"},
    {"name": "water H2/H3 symmetry E_self", "value": float(r.E_self[1]), "reference": float(r.E_self[2]), "tol": 1e-6, "unit": "Eh"},
]
mk = scf.RKS(water).set(xc="b3lyp").run(conv_tol=1e-11)
rk = iqa.iqa(water, mo_coeff=mk.mo_coeff, mo_occ=mk.mo_occ, xc="b3lyp", e_ref=mk.e_tot, partition="qtaim", level="normal")
results["water_b3lyp"] = rk.to_dict()
comps.append({"name": "water B3LYP closure (amalgamated xc)", "value": rk.E_iqa, "reference": mk.e_tot, "tol": 5e-5, "unit": "Eh"})
lih = gto.M(atom="Li 0 0 0; H 0 0 3.015", unit="Bohr", basis="6-31g", verbose=0)
ml = scf.RHF(lih).run(conv_tol=1e-11)
rf, efci = iqa.iqa_correlated(lih, ml, "fci", partition="qtaim", level="normal")
results["lih_fci"] = rf.to_dict()
comps.append({"name": "LiH FCI closure", "value": rf.E_iqa, "reference": efci, "tol": 5e-5, "unit": "Eh"})
h2 = gto.M(atom="H 0 0 0; H 0 0 12", unit="Bohr", basis="6-31g", spin=2, verbose=0)
mh = scf.UHF(h2).run(conv_tol=1e-11)
eh = scf.UHF(gto.M(atom="H 0 0 0", basis="6-31g", spin=1, verbose=0)).run(conv_tol=1e-11).e_tot
rh = iqa.iqa(h2, mo_coeff=mh.mo_coeff, mo_occ=mh.mo_occ, e_ref=mh.e_tot, partition="qtaim", level="normal")
results["h2_triplet_12bohr"] = rh.to_dict()
comps += [{"name": "H2 (12 bohr) E_self(H) = E(H atom)", "value": float(rh.E_self[0]), "reference": eh, "tol": 3e-5, "unit": "Eh"},
          {"name": "H2 (12 bohr) E_int(H,H)", "value": float(rh.E_int[0, 1]), "reference": 0.0, "tol": 1e-4, "unit": "Eh"}]
emit("H2O (HF, B3LYP)/6-31G, LiH FCI/6-31G, H2 triplet at 12 bohr; QTAIM basins", "IQA energy partition",
     results, {"values": {}, "source": "exact identities: PySCF energies, analytic J/K/T integrals of the same density "
               "matrices, isolated-atom UHF energy",
               "independence": "E1/E2: closure and sums are identities of the partition; the analytic J and K come from "
                               "libcint, independent of CATRINA's multicentre Poisson solver and QTAIM basin tracer. "
                               "No published IQA table with the same basis and grid was available for an E3 comparison."},
     comps)
