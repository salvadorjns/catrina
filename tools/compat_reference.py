"""PySCF references for the nonrelativistic cells of validation/compat/compat_matrix.json (Gaussian nuclear model,
as CATRINA's default). Adds pyscf_reference and difference to each cell it can check."""
import json
import sys

from pyscf import cc, dft, gto, mcscf, mp, scf

sys.path.insert(0, "tools")
from compat_matrix import SPECIES  # noqa: E402


def ref(method, species):
    xyz, q, m = SPECIES[species]
    basis = "cc-pvdz"
    if "Br" in xyz:
        return None
    from catrina import basis_registry
    syms = sorted({ln.split()[0] for ln in xyz.splitlines()})
    bas, _ = basis_registry.assign(syms, basis)     # the same BSE basis as CATRINA (PySCF's bundled Li cc-pVDZ
    #                                                 is the pre-2011 set; BSE has Prascher et al. 2011)
    mol = gto.M(atom=xyz.replace("\n", ";"), basis=bas, charge=q, spin=m - 1, verbose=0, nucmod="G")
    restricted = (scf.RHF if m == 1 else scf.ROHF)
    if method == "R(O)HF":
        return restricted(mol).run(conv_tol=1e-11).e_tot
    if method == "UHF":
        return scf.UHF(mol).run(conv_tol=1e-11).e_tot
    if method == "R(O)KS-B3LYP":
        k = (dft.RKS if m == 1 else dft.ROKS)(mol); k.xc = "b3lyp"; return k.run(conv_tol=1e-11).e_tot
    if method == "UKS-PBE0":
        k = dft.UKS(mol); k.xc = "pbe0"; return k.run(conv_tol=1e-11).e_tot
    if method == "R(O)HF-MP2":
        return mp.MP2(restricted(mol).run(conv_tol=1e-11)).run().e_tot
    if method in ("R(O)HF-CCSD(T)", "UHF-CCSD(T)"):
        mf = (restricted(mol) if method.startswith("R") else scf.UHF(mol)).run(conv_tol=1e-11)
        c = cc.CCSD(mf); c.conv_tol = 1e-10; c.kernel()
        return c.e_tot + c.ccsd_t()
    return None


rows = json.load(open("validation/compat/compat_matrix.json"))
worst = {}
for r in rows:
    if r["refused"] or r["energy"] is None:
        continue
    e = ref(r["method"], r["species"])
    if e is None:
        continue
    r["pyscf_reference"] = e
    r["difference"] = r["energy"] - e
    worst[r["method"]] = max(worst.get(r["method"], 0.0), abs(r["difference"]))
    print(f"{r['method']:16s} {r['species']:6s} CATRINA {r['energy']:.9f} PySCF {e:.9f} diff {r['difference']:+.1e}")
json.dump(rows, open("validation/compat/compat_matrix.json", "w"), indent=1)
print({k: f"{v:.1e}" for k, v in worst.items()})
