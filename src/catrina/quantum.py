"""catrina-quantum: the electronic Hamiltonian on qubits (Jordan-Wigner) and the variational quantum eigensolver with
the unitary coupled-cluster (UCCSD) ansatz, simulated exactly on a state vector; and quantum phase estimation of
the exact ground state, simulated with an ideal register. It is the bridge to quantum hardware: the qubit
Hamiltonian is written as Pauli strings, the form every quantum-computing package reads.

    catrina-quantum h2.xyz --basis sto-3g [--cas 2,2] [--vqe] [--qpe 10] [--pauli h2_pauli.txt]

Jordan & Wigner, Z. Phys. 47, 631 (1928); Peruzzo et al., Nat. Commun. 5, 4213 (2014) (VQE); Romero et al.,
Quantum Sci. Technol. 4, 014008 (2018) (UCCSD); Kitaev, arXiv:quant-ph/9511026 (1995) (phase estimation).
The state-vector simulation is exact; on hardware the energies would carry shot noise and gate errors.
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp

I2 = sp.identity(2, format="csr", dtype=complex)
Z = sp.csr_matrix(np.array([[1, 0], [0, -1]], dtype=complex))
LOWER = sp.csr_matrix(np.array([[0, 1], [0, 0]], dtype=complex))     # |0><1|: removes the electron of |1>


def _kron(ops):
    out = ops[0]
    for o in ops[1:]:
        out = sp.kron(out, o, format="csr")
    return out


def annihilators(n):
    """Jordan-Wigner a_j = Z_0 ... Z_{j-1} (|0><1|)_j as sparse 2^n matrices (qubit 0 is the leftmost factor)."""
    return [_kron([Z] * j + [LOWER] + [I2] * (n - j - 1)) for j in range(n)]


def spin_orbital_integrals(h1, eri):
    """h_pq and <pq|rs> in spin orbitals (even = alpha, odd = beta) from spatial h1 and chemists' (pq|rs)."""
    n = h1.shape[0]
    H = np.zeros((2 * n, 2 * n))
    G = np.zeros((2 * n,) * 4)
    for p, q in itertools.product(range(2 * n), repeat=2):
        if p % 2 == q % 2:
            H[p, q] = h1[p // 2, q // 2]
    for p, q, r, s in itertools.product(range(2 * n), repeat=4):
        if p % 2 == r % 2 and q % 2 == s % 2:
            G[p, q, r, s] = eri[p // 2, r // 2, q // 2, s // 2]          # <pq|rs> = (pr|qs)
    return H, G


def qubit_hamiltonian(h1, eri, e_core):
    """H = e_core + sum h_pq a+_p a_q + 1/2 sum <pq|rs> a+_p a+_q a_s a_r on 2n qubits (sparse matrix)."""
    H1, G = spin_orbital_integrals(h1, eri)
    n = H1.shape[0]
    a = annihilators(n)
    ad = [x.getH() for x in a]
    dim = 2 ** n
    Hq = e_core * sp.identity(dim, format="csr", dtype=complex)
    for p, q in zip(*np.nonzero(np.abs(H1) > 1e-14)):
        Hq = Hq + H1[p, q] * (ad[p] @ a[q])
    nz = np.argwhere(np.abs(G) > 1e-14)
    for p, q, r, s in nz:
        if p == q or r == s:
            continue
        Hq = Hq + 0.5 * G[p, q, r, s] * (ad[p] @ ad[q] @ a[s] @ a[r])
    return Hq.tocsr(), a


def pauli_decomposition(Hq, n, tol=1e-10):
    """Coefficients of the Pauli strings of a 2^n Hermitian matrix: c_P = Tr(P H)/2^n (n <= 8)."""
    if n > 8:
        raise SystemExit("Pauli decomposition by traces is limited to 8 qubits here")
    P = {"I": np.eye(2), "X": np.array([[0, 1], [1, 0]]), "Y": np.array([[0, -1j], [1j, 0]]), "Z": np.diag([1, -1])}
    Hd = Hq.toarray()
    out = {}
    for lab in itertools.product("IXYZ", repeat=n):
        M = P[lab[0]]
        for c in lab[1:]:
            M = np.kron(M, P[c])
        v = np.trace(M @ Hd) / 2 ** n
        if abs(v) > tol:
            out["".join(lab)] = float(v.real)
    return out


def occupation_state(n, occupied):
    """|q_0 ... q_{n-1}> with q_j = 1 for the occupied spin orbitals."""
    idx = 0
    for j in range(n):
        if j in occupied:
            idx |= 1 << (n - 1 - j)
    v = np.zeros(2 ** n, complex)
    v[idx] = 1.0
    return v


def uccsd_generators(a, nocc, n):
    """Anti-Hermitian generators T - T+ of the spin-conserving singles and doubles out of the reference."""
    ad = [x.getH() for x in a]
    occ, vir = range(nocc), range(nocc, n)
    gens, labels = [], []
    for i in occ:
        for p in vir:
            if i % 2 == p % 2:
                T = ad[p] @ a[i]
                gens.append(T - T.getH())
                labels.append(f"{i}->{p}")
    for i, j in itertools.combinations(occ, 2):
        for p, q in itertools.combinations(vir, 2):
            if sorted((i % 2, j % 2)) == sorted((p % 2, q % 2)):
                T = ad[p] @ ad[q] @ a[j] @ a[i]
                gens.append(T - T.getH())
                labels.append(f"{i},{j}->{p},{q}")
    return gens, labels


def vqe(Hq, ref, gens, maxiter=500):
    """Minimize <ref| exp(-A) H exp(A) |ref>, A = sum theta_k G_k (one exponential: the unitary CC ansatz)."""
    from scipy.optimize import minimize
    from scipy.sparse.linalg import expm_multiply
    calls = {"n": 0}

    def energy(theta):
        calls["n"] += 1
        A = sum((t * g for t, g in zip(theta, gens)), sp.csr_matrix(Hq.shape, dtype=complex))
        psi = expm_multiply(A, ref)
        return float(np.real(np.vdot(psi, Hq @ psi)))
    r = minimize(energy, np.zeros(len(gens)), method="BFGS", options={"gtol": 1e-8, "maxiter": maxiter})
    return float(r.fun), r.x, calls["n"], bool(r.success)


def phase_estimation(Hq, psi, t_bits=10, shift=None, scale=None):
    """Ideal quantum phase estimation of exp(2 pi i H') with H' = (H - shift)/scale mapped into [0, 1): the phase
    register distribution for the input state psi; returns the most probable energy and the resolution."""
    w, V = np.linalg.eigh(Hq.toarray())
    shift = w.min() - 0.1 if shift is None else shift
    scale = (w.max() - shift) * 1.1 if scale is None else scale
    ph = (w - shift) / scale                           # in (0, 1)
    c2 = np.abs(V.conj().T @ psi) ** 2                 # overlap with each eigenstate
    M = 2 ** t_bits
    k = np.arange(M)
    prob = np.zeros(M)
    for pj, wj in zip(ph, c2):
        if wj < 1e-14:
            continue
        d = pj - k / M
        num = np.abs(np.sin(np.pi * M * d)) ** 2
        den = np.abs(np.sin(np.pi * d)) ** 2
        amp = np.where(den > 1e-30, num / np.where(den > 1e-30, den, 1) / M ** 2, 1.0)
        prob += wj * amp
    best = int(np.argmax(prob))
    return float(shift + scale * best / M), float(scale / M), prob


def active_space_integrals(mf, ncas=None, nelecas=None):
    from pyscf import mcscf
    mol = mf.mol
    if ncas is None:
        ncas, nelecas = mol.nao, mol.nelectron
    cas = mcscf.CASCI(mf, ncas, nelecas)
    h1, ecore = cas.get_h1eff()
    from pyscf import ao2mo
    eri = ao2mo.restore(1, cas.get_h2eff(), ncas)
    return h1, eri, float(ecore), int(nelecas if isinstance(nelecas, int) else sum(nelecas)), ncas


def main(argv=None):
    ap = argparse.ArgumentParser(prog="catrina-quantum", description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("structure")
    ap.add_argument("--basis", default="sto-3g")
    ap.add_argument("--charge", type=int, default=0)
    ap.add_argument("--cas", default="", help="active space electrons,orbitals (default: all)")
    ap.add_argument("--vqe", action="store_true")
    ap.add_argument("--qpe", type=int, default=0, help="phase-estimation register bits (0 = none)")
    ap.add_argument("--pauli", default="", help="write the Pauli strings of the qubit Hamiltonian here")
    ap.add_argument("--json", default="")
    a = ap.parse_args(argv)
    from catrina import methods_extra as M
    mol = M.build_mol(a.structure, a.basis, a.charge, 1)
    mf = M.mean_field(mol, "rhf", conv=1e-12)
    if a.cas:
        ne, no = (int(x) for x in a.cas.split(","))
        h1, eri, ecore, nel, norb = active_space_integrals(mf, no, ne)
    else:
        h1, eri, ecore, nel, norb = active_space_integrals(mf)
    nq = 2 * norb
    if nq > 16:
        raise SystemExit(f"{nq} qubits: the exact state-vector simulation here is limited to 16 (use --cas)")
    Hq, ann = qubit_hamiltonian(h1, eri, ecore)
    ref = occupation_state(nq, set(range(nel)))
    e_hf = float(np.real(np.vdot(ref, Hq @ ref)))
    # the exact ground state in the sector of the reference (N electrons, Sz = 0)
    num = sum(x.getH() @ x for x in ann)
    sz = sum(((-1) ** j) * 0.5 * (ann[j].getH() @ ann[j]) for j in range(nq))
    dim = 2 ** nq
    sector = [i for i in range(dim) if bin(i).count("1") == nel and abs(sz.diagonal()[i].real) < 1e-9]
    Hs = Hq[sector][:, sector].toarray()
    e_exact = float(np.linalg.eigvalsh(Hs)[0])
    res = {"qubits": nq, "electrons": nel, "e_hf": e_hf, "e_scf": float(mf.e_tot), "e_exact_sector": e_exact,
           "hamiltonian_nonzeros": int(Hq.nnz)}
    print(f"catrina-quantum: {nq} qubits, {nel} electrons; E(HF on qubits) = {e_hf:.10f} (SCF {mf.e_tot:.10f}); "
          f"exact (FCI) {e_exact:.10f}")
    if a.vqe:
        gens, labels = uccsd_generators(ann, nel, nq)
        e, theta, ncalls, ok = vqe(Hq, ref, gens)
        res.update(e_vqe=e, parameters=len(gens), energy_evaluations=ncalls, vqe_error=e - e_exact,
                   amplitudes=dict(zip(labels, theta.tolist())))
        print(f"  VQE-UCCSD: {e:.10f} Eh with {len(gens)} parameters ({ncalls} energy evaluations); "
              f"error {e - e_exact:+.2e} Eh")
    if a.qpe:
        e_q, res_q, _ = phase_estimation(Hq[sector][:, sector], np.eye(len(sector))[sector.index(
            int(np.argmax(np.abs(ref))))], a.qpe)
        res.update(e_qpe=e_q, qpe_resolution=res_q)
        print(f"  phase estimation ({a.qpe} bits) from the HF state: {e_q:.8f} Eh (resolution {res_q:.2e} Eh)")
    if a.pauli:
        if nq <= 8:
            pd = pauli_decomposition(Hq, nq)
            Path(a.pauli).write_text("\n".join(f"{v:+.12f} {k}" for k, v in pd.items()) + "\n")
            res["pauli_terms"] = len(pd)
            print(f"  {len(pd)} Pauli strings written to {a.pauli}")
        else:
            print("  Pauli strings: only for <= 8 qubits here")
    Path(a.json or f"{Path(a.structure).stem}_quantum.json").write_text(json.dumps(res, indent=1, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
