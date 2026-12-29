"""Natural bond orbitals (NBO): natural Lewis structure, hybrids, and donor-acceptor E(2) energies.

Following Foster & Weinhold (J. Am. Chem. Soc. 102, 7211 (1980)) and Reed, Curtiss & Weinhold (Chem. Rev. 88,
899 (1988)): the density matrix in natural atomic orbitals (PySCF NAOs, orthonormal) is searched for
one-centre core (CR) and lone-pair (LP) orbitals and two-centre bonds (BD) whose occupancy exceeds a threshold,
depleting the density after each find; the threshold is lowered from 1.90 until the Lewis structure holds all
electron pairs. Each bond is split into natural hybrids h_A, h_B with polarization coefficients, its antibond is
c_B h_A - c_A h_B, and the hybrids on every atom are orthogonalized symmetrically (occupancy weighted), the rest
of the space being Rydberg orbitals. In this NBO basis

    E(2)(i -> j*) = - q_i F_ij^2 / (F_jj - F_ii),   q_i = 2 (closed shell),

from the Fock matrix of the SCF. Checks in the tests: the NBOs are orthonormal, occupancies sum to N, the Lewis
structure of water/ethane/benzene is the textbook one with > 99 % (98 % for benzene) of the density, and the
hyperconjugation energies sit where the literature puts them (ethane vicinal sigma CH -> sigma* CH anti about
2.5 kcal/mol)."""
from __future__ import annotations

import numpy as np

KCAL = 627.509474
COV = {"H": 0.31, "B": 0.84, "C": 0.76, "N": 0.71, "O": 0.66, "F": 0.57, "Si": 1.11, "P": 1.07, "S": 1.05,
       "Cl": 1.02, "Br": 1.20, "Li": 1.28, "Na": 1.66, "Al": 1.21, "Mg": 1.41}
NCORE = {**{e: 0 for e in ("H", "He")}, **{e: 1 for e in ("Li", "Be", "B", "C", "N", "O", "F", "Ne")},
         **{e: 5 for e in ("Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar")}}


def nao_density(mf):
    from pyscf import lo
    mol = mf.mol
    C = lo.orth_ao(mf, "nao")
    S = mol.intor("int1e_ovlp")
    P = mf.make_rdm1()
    if np.asarray(P).ndim == 3:
        P = P[0] + P[1]
    F = mf.get_fock()
    if np.asarray(F).ndim == 3:
        F = 0.5 * (F[0] + F[1])
    D = C.T @ S @ P @ S @ C
    FN = C.T @ F @ C
    atom_of = np.array([l[0] for l in mol.ao_labels(fmt=False)])
    ang = [l[2][-1] for l in mol.ao_labels(fmt=False)]
    return C, D, FN, atom_of, ang


def _eig_block(D, idx):
    w, v = np.linalg.eigh(D[np.ix_(idx, idx)])
    order = np.argsort(-w)
    return w[order], v[:, order]


def lewis_search(mol, D, atom_of, thresholds=(1.90, 1.85, 1.80, 1.70, 1.60, 1.50), FN=None):
    npairs = mol.nelectron // 2
    X = mol.atom_coords() * 0.529177210903
    sym = [mol.atom_pure_symbol(i) for i in range(mol.natm)]
    pairs = [(a, b) for a in range(mol.natm) for b in range(a + 1, mol.natm)
             if np.linalg.norm(X[a] - X[b]) < 1.3 * (COV.get(sym[a], 1.5) + COV.get(sym[b], 1.5))]
    n = D.shape[0]
    for thr in thresholds:
        Dw = D.copy()
        found = []

        def take(kind, atoms, idx, vec, occ):
            full = np.zeros(n)
            full[idx] = vec
            found.append({"type": kind, "atoms": atoms, "vec": full, "occ_search": float(occ)})
            Dw[:] = Dw - occ * np.outer(full, full)
        for a in range(mol.natm):                                         # cores: the deepest of the full pairs
            idx = np.where(atom_of == a)[0]
            w, v = _eig_block(Dw, idx)
            full = [k for k in range(len(w)) if w[k] > 1.99]
            if FN is not None:
                full.sort(key=lambda k: float(v[:, k] @ FN[np.ix_(idx, idx)] @ v[:, k]))
            for k in full[:NCORE.get(sym[a], 0)]:
                take("CR", (a,), idx, v[:, k], w[k])
        for a in range(mol.natm):                                         # lone pairs
            idx = np.where(atom_of == a)[0]
            while True:
                w, v = _eig_block(Dw, idx)
                if w[0] < thr:
                    break
                take("LP", (a,), idx, v[:, 0], w[0])
        for a, b in pairs:                                                 # bonds (up to triple)
            idx = np.where((atom_of == a) | (atom_of == b))[0]
            for _ in range(3):
                w, v = _eig_block(Dw, idx)
                if w[0] < thr:
                    break
                take("BD", (a, b), idx, v[:, 0], w[0])
        if len(found) == npairs:
            return _refine(D, atom_of, found), thr
    raise RuntimeError("no Lewis structure with all electron pairs found")


def _refine(D, atom_of, found, cycles=4):
    """Remove the order dependence of the sequential depletion: each orbital is re-found from the full density
    with all the other Lewis orbitals projected out, until the set stops changing."""
    n = D.shape[0]
    for _ in range(cycles):
        for k, f in enumerate(found):
            others = np.array([g["vec"] for j, g in enumerate(found) if j != k]).T
            Q, _ = np.linalg.qr(others)
            P = np.eye(n) - Q @ Q.T
            idx = np.where(np.isin(atom_of, f["atoms"]))[0]
            Dp = P @ D @ P
            w, v = _eig_block(Dp, idx)
            vec = np.zeros(n)
            vec[idx] = v[:, 0]
            if vec @ f["vec"] < 0:
                vec = -vec
            f["vec"], f["occ_search"] = vec, float(w[0])
    return found


def build_nbos(mol, D, atom_of, found):
    """Hybrids, polarization coefficients, antibonds; occupancy-weighted symmetric orthogonalization of the
    hybrids on each atom; Rydberg complement. Returns the NBO matrix (columns, NAO basis) and labels."""
    n = D.shape[0]
    hyb, owner, role = [], [], []                                          # hybrids per atom
    for f in found:
        if f["type"] in ("CR", "LP"):
            hyb.append(f["vec"])
            owner.append(f["atoms"][0])
            role.append(len(role))
        else:
            a, b = f["atoms"]
            ma, mb = atom_of == a, atom_of == b
            ha, hb = f["vec"] * ma, f["vec"] * mb
            ca, cb = np.linalg.norm(ha), np.linalg.norm(hb)
            f["polarization"] = (float(ca), float(cb))
            hyb += [ha / ca, hb / cb]
            owner += [a, b]
    hyb = np.array(hyb).T
    owner = np.array(owner)
    # occupancy-weighted symmetric orthogonalization of the hybrids of each atom
    for a in set(owner.tolist()):
        cols = np.where(owner == a)[0]
        H = hyb[:, cols]
        occ = np.einsum("pi,pq,qi->i", H, D, H)
        Wm = np.diag(np.sqrt(np.maximum(occ, 1e-3)))
        M = Wm @ (H.T @ H) @ Wm
        w, U = np.linalg.eigh(M)
        hyb[:, cols] = H @ Wm @ U @ np.diag(w ** -0.5) @ U.T
    nbo, labels, lewis = [], [], []
    k = 0
    for f in found:
        if f["type"] in ("CR", "LP"):
            nbo.append(hyb[:, k])
            labels.append((f["type"], f["atoms"]))
            lewis.append(True)
            k += 1
        else:
            ha, hb = hyb[:, k], hyb[:, k + 1]
            ca, cb = f["polarization"]
            nbo.append(ca * ha + cb * hb)
            labels.append(("BD", f["atoms"]))
            lewis.append(True)
            nbo.append(cb * ha - ca * hb)
            labels.append(("BD*", f["atoms"]))
            lewis.append(False)
            f["hybrids"] = (ha, hb)
            k += 2
    V = np.array(nbo).T
    # Rydberg: the orthogonal complement, atom by atom where possible
    P = np.eye(n) - V @ np.linalg.pinv(V)
    w, U = np.linalg.eigh(P)
    R = U[:, w > 0.5]
    V = np.hstack([V, R])
    labels += [("RY", ())] * R.shape[1]
    lewis += [False] * R.shape[1]
    # final symmetric orthogonalization of everything (small corrections)
    Sv = V.T @ V
    w, U = np.linalg.eigh(Sv)
    V = V @ U @ np.diag(w ** -0.5) @ U.T
    return V, labels, np.array(lewis)


def analyse(mf):
    mol = mf.mol
    occ = np.asarray(mf.mo_occ)
    if occ.ndim != 1 or mol.spin != 0 or np.any((occ > 1e-8) & (np.abs(occ - 2) > 1e-8)):
        raise NotImplementedError("NBO analysis is implemented for closed-shell RHF/RKS densities only "
                                  "(no UHF/ROHF/GHF, no spinors)")
    unknown = sorted({mol.atom_pure_symbol(i) for i in range(mol.natm)} - set(NCORE))
    if unknown:
        raise NotImplementedError(f"NBO analysis covers H-Ar; not {', '.join(unknown)}")
    C, D, FN, atom_of, ang = nao_density(mf)
    found, thr = lewis_search(mol, D, atom_of, FN=FN)
    V, labels, lewis = build_nbos(mol, D, atom_of, found)
    occ = np.einsum("pi,pq,qi->i", V, D, V)
    F = V.T @ FN @ V
    sym = [mol.atom_pure_symbol(i) + str(i + 1) for i in range(mol.natm)]

    def name(i):
        t, at = labels[i]
        return f"{t}({'-'.join(sym[a] for a in at)})" if at else f"{t}"
    donors = [i for i in range(len(labels)) if lewis[i] and labels[i][0] != "CR"]
    acceptors = [i for i in range(len(labels)) if not lewis[i]]
    e2 = []
    for i in donors:
        for j in acceptors:
            de = F[j, j] - F[i, i]
            if de <= 1e-6:
                continue
            e = 2.0 * F[i, j] ** 2 / de * KCAL
            if e > 0.05:
                e2.append({"donor": name(i), "acceptor": name(j), "E2_kcal": float(e), "dE_eh": float(de),
                           "F_ij_eh": float(F[i, j]), "i": i, "j": j})
    e2.sort(key=lambda x: -x["E2_kcal"])
    hybrids = []
    for f in found:
        if f["type"] == "BD":
            for at, h in zip(f["atoms"], f["hybrids"]):
                s_ = sum(h[k] ** 2 for k in range(len(h)) if atom_of[k] == at and ang[k] == "s")
                p_ = sum(h[k] ** 2 for k in range(len(h)) if atom_of[k] == at and ang[k] == "p")
                d_ = sum(h[k] ** 2 for k in range(len(h)) if atom_of[k] == at and ang[k] == "d")
                hybrids.append({"bond": "-".join(sym[a] for a in f["atoms"]), "atom": sym[at],
                                "s": float(s_), "p": float(p_), "d": float(d_),
                                "sp_n": float(p_ / s_) if s_ > 1e-8 else None})
    tot = float(np.sum(occ))
    lew = float(np.sum(occ[lewis]))
    return {"threshold": thr, "orbitals": [{"name": name(i), "occupancy": float(occ[i]), "energy_eh": float(F[i, i]),
                                            "lewis": bool(lewis[i])} for i in range(len(labels)) if labels[i][0] != "RY"],
            "rydberg_occupancy": float(np.sum(occ[[l[0] == "RY" for l in labels]])),
            "lewis_electrons": lew, "total_electrons": tot, "lewis_percent": 100 * lew / tot, "e2": e2,
            "hybrids": hybrids, "orthonormality": float(np.max(np.abs(V.T @ V - np.eye(V.shape[1]))))}


def report_lines(r, top=12):
    L = [f"NATURAL BOND ORBITALS  (Lewis structure at occupancy threshold {r['threshold']:.2f}: "
         f"{r['lewis_percent']:.3f} % of {r['total_electrons']:.4f} e)"]
    for o in r["orbitals"]:
        L.append(f"  {o['name']:<16} occ {o['occupancy']:8.5f}   e {o['energy_eh']:10.5f} Eh")
    L.append("  hybrids (s : p : d character of each bond end):")
    for h in r["hybrids"]:
        L.append(f"    {h['bond']:<10} on {h['atom']:<5} s {h['s'] * 100:5.1f} %  p {h['p'] * 100:5.1f} %  "
                 f"d {h['d'] * 100:4.1f} %   sp^{h['sp_n']:.2f}" if h["sp_n"] is not None else
                 f"    {h['bond']:<10} on {h['atom']:<5} pure p")
    L.append("  second-order donor -> acceptor energies E(2) (kcal/mol):")
    for e in r["e2"][:top]:
        L.append(f"    {e['donor']:<16} -> {e['acceptor']:<16} {e['E2_kcal']:8.2f}")
    return L
