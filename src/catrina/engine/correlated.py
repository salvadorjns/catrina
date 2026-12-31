"""Correlated relativistic densities for QTAIM: reduced density matrices on the positive-energy
(no-pair) space of the converged four-component Dirac-Coulomb-Breit reference.

Scientific basis of each step (full references in the manual, chapter "Correlated relativistic QTAIM"):

1. Reference.  The occupied and virtual spinors are the positive-energy solutions of the converged 4c
   DCB Fock operator (no-pair approximation; Sucher 1980, Mittleman 1981).  Correlation is computed
   with the instantaneous Coulomb interaction in the fluctuation potential while the Breit/Gaunt terms
   enter through the mean field (orbitals and orbital energies), as in RELCCSD (Visscher, Lee & Dyall,
   J. Chem. Phys. 105, 8769 (1996)) and in the molecular mean-field approach (Sikkema, Visscher, Saue &
   Iliaš, J. Chem. Phys. 131, 124116 (2009), whose 2c MMF scheme reproduces 4c DCG Fock-space CC
   spin-orbit splittings to about 1 cm^-1).
     route "nopair4c": two-electron integrals over the full 4c spinors (LL|LL)+(SS|LL)+(LL|SS)+(SS|SS);
                       no picture-change approximation at all.
     route "mmf2c":    Sikkema's X2Cmmf: the same Fock/orbitals, two-electron integrals over the
                       large-component (2c) parts only (G^LLLL), i.e. two-electron picture change of the
                       fluctuation potential neglected (Sikkema 2009, eq. 28).
2. Methods.  Generalized (spinor) MP2, CISD, CCSD, CCSD(T) and CASCI from PySCF (Sun et al.,
   J. Chem. Phys. 153, 024109 (2020)) on these integrals.  One- and two-particle reduced density
   matrices: MP2 unrelaxed 1-RDM (standard) with the 2-RDM of the first-order wavefunction through
   second order (exact traces; the energy-response 2-RDM of PySCF violates Tr Gamma = N(N-1)); CISD expectation values (exactly N-representable); CCSD and
   CCSD(T) Lambda (response, "Lagrangian") densities, the densities used for QTAIM/IQA at the CC level
   by Holguín-Gallego et al., J. Comput. Chem. 37, 1753 (2016); CASCI expectation values.  The CCSD(T)
   response 2-RDM does not contract exactly to its 1-RDM; the contraction is restored by replacing its
   zero- and one-body components of the unitary decomposition (Coleman & Absar, Int. J. Quantum Chem. 18,
   1279 (1980); Mazziotti, Phys. Rev. E 65, 026704 (2002)), see contraction_consistent_2rdm.
3. N-representability diagnostics of the 1-RDM (Coleman 1963): Hermiticity, Tr = N, natural spinor
   occupations 0 <= n <= 1; the idempotency defect ||gamma^2 - gamma|| is a measure of correlation, not
   an error.  MP2 occupations may leave [0,1] (Kurlancheek & Head-Gordon, Mol. Phys. 107, 1223 (2009)):
   reported, never hidden.
4. Electron-sharing indices from the pair density (Bader & Stephens, J. Am. Chem. Soc. 97, 7391 (1975);
   Fradera, Austen & Bader, J. Phys. Chem. A 103, 304 (1999)):
       <N_A N_B> = int_A int_B rho_2,   delta(A,B) = 2 [N_A N_B - <N_A N_B>]  (A != B),
       lambda(A) = N_A^2 - int_A int_A rho_2,   sigma^2(N_A) = N_A - lambda(A),
   exact sum rule N_A = lambda(A) + 1/2 sum_B delta(A,B).  The Mueller (Fulton) natural-orbital
   approximation is reported only as a labelled diagnostic: it reproduces exact correlated DIs poorly
   (Ruiz, Matito, Holguín-Gallego, Francisco, Martín Pendás & Rocha-Rinza, Theor. Chem. Acc. 135, 209
   (2016)); correlation lowers DIs of covalent bonds (Wang & Werstiuk, J. Comput. Chem. 24, 1720 (2003)).
"""
from __future__ import annotations

import time
from types import SimpleNamespace

import numpy as np

METHODS = ("gmp2", "gcisd", "gccsd", "gccsd_t", "cis", "cisd_ci", "casci", "casscf", "mrcisd", "fci", "dmrg")
METHOD_LABEL = {"gmp2": "MP2", "gcisd": "CISD", "gccsd": "CCSD", "gccsd_t": "CCSD(T)", "cis": "CIS",
                "cisd_ci": "CISD (all roots)", "casci": "CASCI", "casscf": "CASSCF", "mrcisd": "MRCISD",
                "fci": "FCI", "dmrg": "DMRG"}
DENSITY_KIND = {"gmp2": "MP2 unrelaxed 1-RDM with the second-order expectation-value 2-RDM of Psi0+Psi1",
                "gcisd": "CISD expectation-value RDMs (N-representable)",
                "gccsd": "CCSD Lambda (response/Lagrangian) RDMs, orbital-unrelaxed",
                "gccsd_t": "CCSD(T) Lambda (response/Lagrangian) 1-RDM, orbital-unrelaxed; 2-RDM made "
                           "contraction-consistent (unitary decomposition)",
                "cis": "CIS expectation-value RDMs of each root (N-representable)",
                "cisd_ci": "CISD expectation-value RDMs of each root (GAS-CI, N-representable)",
                "casci": "CASCI expectation-value RDMs (N-representable)",
                "casscf": "CASSCF expectation-value RDMs with optimized spinors (N-representable)",
                "mrcisd": "uncontracted MRCISD expectation-value RDMs (N-representable)",
                "fci": "full CI expectation-value RDMs (exact in the basis)",
                "dmrg": "DMRG (matrix-product state) expectation-value RDMs in the active space"}


# ------------------------------------------------------------------------------- integrals
def _tr4(eri, A, B):
    """(pq|rs) = sum C*_ip C_jq C*_kr C_ls (ij|kl) with (A,A) on electron 1 and (B,B) on electron 2."""
    e = np.einsum("ijkl,ip->pjkl", eri, A.conj(), optimize=True)
    e = np.einsum("pjkl,jq->pqkl", e, A, optimize=True)
    e = np.einsum("pqkl,kr->pqrl", e, B.conj(), optimize=True)
    return np.einsum("pqrl,ls->pqrs", e, B, optimize=True)


def eri_memory_mb(mol, nmo, route):
    n2c = int(mol.nao_2c())
    ao = 16.0 * n2c ** 4 / 2 ** 20
    if ERI_MODE == "cd" and route == "nopair4c":
        # Cholesky vectors: about 4 n2c per class pair space (measured: 87 vectors for n2c = 26 at tau 1e-9),
        # two classes, complex, plus the half-transformed vectors
        ao = 16.0 * (8 * n2c) * (2 * n2c * n2c) / 2 ** 20 + 2 * 16.0 * (8 * n2c) * nmo * nmo / 2 ** 20
        return ao + 3.0 * 16.0 * nmo ** 4 / 2 ** 20
    mo = 16.0 * nmo ** 4 / 2 ** 20
    return (ao * (2.0 if route == "nopair4c" else 1.0) + 3.0 * mo)


def nopair_eri(mol, C, c):
    """No-pair Dirac-Coulomb MO integrals (pq|rs) over 4c spinors C (PySCF DHF layout [L; S]).

    PySCF's small-component basis is sigma.p chi; the factor 1/(2c) of kinetic balance is applied to the
    small-component coefficients, exactly as in pyscf.scf.dhf.get_jk."""
    n2c = int(mol.nao_2c())
    c1 = 0.5 / float(c)
    CL = np.asarray(C[:n2c], complex)
    CS = np.asarray(C[n2c:], complex) * c1
    ll = mol.intor("int2e_spinor").reshape([n2c] * 4)
    eri = _tr4(ll, CL, CL)
    del ll
    sl = mol.intor("int2e_spsp1_spinor").reshape([n2c] * 4)
    x = _tr4(sl, CS, CL)
    eri += x + x.transpose(2, 3, 0, 1)
    del sl, x
    ss = mol.intor("int2e_spsp1spsp2_spinor").reshape([n2c] * 4)
    eri += _tr4(ss, CS, CS)
    return eri


def _batched_transform(mol, intor, A, B, Cc, D, ao_loc, max_block_mb=1500.0):
    """(pq|rs) = sum A*_ip B_jq C*_kr D_ls (ij|kl) without the four-index AO tensor: the AO integrals are
    computed in batches of shells of the first index (block <= max_block_mb) and transformed at once.
    intor is a PySCF integral name ('int2e', 'int2e_spinor', ...); ao_loc the matching AO offsets."""
    nbas = mol.nbas
    n = int(ao_loc[-1])
    out = np.zeros((A.shape[1], B.shape[1], Cc.shape[1], D.shape[1]), complex)
    per_row = n ** 3 * 16 / 1e6
    i0 = 0
    while i0 < nbas:
        i1 = i0 + 1
        while i1 < nbas and (ao_loc[i1 + 1] - ao_loc[i0]) * per_row <= max_block_mb:
            i1 += 1
        blk = mol.intor(intor, shls_slice=(i0, i1, 0, nbas, 0, nbas, 0, nbas))
        a0, a1 = int(ao_loc[i0]), int(ao_loc[i1])
        blk = blk.reshape(a1 - a0, n, n, n)
        e = np.einsum("ijkl,ls->ijks", blk, D, optimize=True)
        del blk
        e = np.einsum("ijks,kr->ijrs", e, Cc.conj(), optimize=True)
        e = np.einsum("ijrs,jq->iqrs", e, B, optimize=True)
        out += np.einsum("iqrs,ip->pqrs", e, A[a0:a1].conj(), optimize=True)
        i0 = i1
    return out


def _batched_transform_sum(mol, intor, sets, ao_loc, max_block_mb=1500.0):
    """sum over (A, B, C, D) in sets of _batched_transform, with ONE evaluation of every AO integral block for
    all the sets (the spin-orbital route needs four spin combinations of the same scalar integrals)."""
    nbas = mol.nbas
    n = int(ao_loc[-1])
    A0, B0, C0, D0 = sets[0]
    out = np.zeros((A0.shape[1], B0.shape[1], C0.shape[1], D0.shape[1]), complex)
    per_row = n ** 3 * 16 / 1e6
    i0 = 0
    while i0 < nbas:
        i1 = i0 + 1
        while i1 < nbas and (ao_loc[i1 + 1] - ao_loc[i0]) * per_row <= max_block_mb:
            i1 += 1
        blk = mol.intor(intor, shls_slice=(i0, i1, 0, nbas, 0, nbas, 0, nbas))
        a0, a1 = int(ao_loc[i0]), int(ao_loc[i1])
        blk = blk.reshape(a1 - a0, n, n, n)
        for A, B, Cc, D in sets:
            e = np.einsum("ijkl,ls->ijks", blk, D, optimize=True)
            e = np.einsum("ijks,kr->ijrs", e, Cc.conj(), optimize=True)
            e = np.einsum("ijrs,jq->iqrs", e, B, optimize=True)
            out += np.einsum("iqrs,ip->pqrs", e, A[a0:a1].conj(), optimize=True)
        del blk
        i0 = i1
    return out


def _corr_cd_tau():
    """Cholesky threshold of the correlation MO integrals (CATRINA_CORR_ERI=cd, CATRINA_CORR_CD_TAU, default
    1e-8), or 0 for the exact batched transformation (default). The Cholesky route trades a small, controlled
    integral error for memory (no n^4 AO blocks) and pays off for large basis sets."""
    import os
    if os.environ.get("CATRINA_CORR_ERI", "exact").strip().lower() != "cd":
        return 0.0
    return float(os.environ.get("CATRINA_CORR_CD_TAU", "1e-8"))


def nopair_eri_batched(mol, C, c, max_block_mb=1500.0):
    """nopair_eri without the n2c^4 AO tensors (shell batches): memory ~ nmo^4 + one block. For PbH4 /
    x2c-SVPall (n2c = 164) the AO tensors alone are 3 x 11.6 GB and crashed PySCF on the cluster."""
    n2c = int(mol.nao_2c())
    c1 = 0.5 / float(c)
    CL = np.asarray(C[:n2c], complex)
    CS = np.asarray(C[n2c:], complex) * c1
    loc = mol.ao_loc_2c()
    eri = _batched_transform(mol, "int2e_spinor", CL, CL, CL, CL, loc, max_block_mb)
    x = _batched_transform(mol, "int2e_spsp1_spinor", CS, CS, CL, CL, loc, max_block_mb)
    eri += x + x.transpose(2, 3, 0, 1)
    del x
    eri += _batched_transform(mol, "int2e_spsp1spsp2_spinor", CS, CS, CS, CS, loc, max_block_mb)
    return eri


def nopair_hamiltonian(mol, h4, C, nfrozen, c, max_block_mb=1500.0):
    """No-pair Dirac-Coulomb Hamiltonian over the positive-energy spinors C[:, nfrozen:], with the first
    nfrozen spinors frozen and folded in through the DHF Coulomb/exchange potential of their density (no
    four-index tensor over the frozen spinors). Same result as SpinorHamiltonian(...).fold_core(nfrozen)."""
    from pyscf.scf import dhf
    C = np.asarray(C, complex)
    Cc, Ca = C[:, :nfrozen], C[:, nfrozen:]
    ecore = float(mol.energy_nuc())
    h = np.asarray(h4, complex)
    if nfrozen:
        dm = Cc @ Cc.conj().T
        vj, vk = dhf.get_jk(mol, dm, hermi=1)
        G = vj - vk
        ecore += float(np.real(np.trace(h @ dm) + 0.5 * np.trace(G @ dm)))
        h = h + G
    hmo = Ca.conj().T @ h @ Ca
    tau = _corr_cd_tau()
    if tau:
        # Cholesky route (CATRINA_CORR_ERI=cd): memory M x 2 x n2c^2 vectors + nmo^4, no n2c^4 AO blocks
        from catrina import integrals_lowrank as _lr
        V, _info = _lr.spinor_cholesky(mol, tau, c=c, small=True)
        eri = _lr.spinor_mo_eri_from_cholesky(V, Ca, Ca, Ca, Ca, c=c)
        del V
    else:
        eri = nopair_eri_batched(mol, Ca, c, max_block_mb)
    H = SpinorHamiltonian(hmo, eri, int(mol.nelectron) - nfrozen, ecore)
    H.prefolded = nfrozen
    return H


def ghf_fock(mol, h, D):
    """h + J[D] - K[D] for a GHF-layout density (alpha AOs, then beta), spin-free Coulomb interaction."""
    from pyscf.scf import ghf, hf

    def jk(m, d, he, wj, wk, om):
        return hf.get_jk(m, d, he, None, wj, wk, om)
    vj, vk = ghf.get_jk(mol, D, hermi=1, jkbuild=jk)
    return np.asarray(h, complex) + vj - vk


def dhf_fock(mol, h4, D):
    """h + J[D] - K[D] of the four-component Dirac-Coulomb operator (PySCF layout and kinetic balance)."""
    from pyscf.scf import dhf
    vj, vk = dhf.get_jk(mol, D, hermi=1)
    return np.asarray(h4, complex) + vj - vk


def canonical_inactive(C, ninact, dm1_occ, fock):
    """Rotate the inactive spinors C[:, :ninact] to the eigenvectors (ascending) of the generalized Fock
    operator of the CASSCF density (dm1_occ over C[:, :nocc]); a frozen core is then the true core. CASSCF
    energies are invariant to this rotation, frozen-core PT2 energies are not."""
    C = np.array(C, complex)
    nocc = dm1_occ.shape[0]
    Co = C[:, :nocc]
    F = fock(Co @ np.asarray(dm1_occ) @ Co.conj().T)
    Ci = C[:, :ninact]
    w, U = np.linalg.eigh(Ci.conj().T @ F @ Ci)
    C[:, :ninact] = Ci @ U[:, np.argsort(w)]
    return C


def spinorbital_hamiltonian(mol, h, C, nelec, nfrozen, max_block_mb=1500.0):
    """Spin-orbital (GHF layout: alpha AOs then beta AOs) Hamiltonian with the spin-free Coulomb interaction
    over C[:, nfrozen:], the first nfrozen spin-orbitals frozen through their GHF J/K potential; the AO integrals
    are used in shell batches (no (2n)^4 spin-orbital tensor over all orbitals)."""
    from pyscf.scf import ghf
    C = np.asarray(C, complex)
    n = mol.nao_nr()
    Cc, Ca = C[:, :nfrozen], C[:, nfrozen:]
    ecore = float(mol.energy_nuc())
    h = np.asarray(h, complex)
    if nfrozen:
        dm = Cc @ Cc.conj().T
        from pyscf.scf import hf

        def jk(m, d, he, wj, wk, om):                         # PySCF's direct J/K on the spin blocks
            return hf.get_jk(m, d, he, None, wj, wk, om)
        vj, vk = ghf.get_jk(mol, dm, hermi=1, jkbuild=jk)
        G = vj - vk
        ecore += float(np.real(np.trace(h @ dm) + 0.5 * np.trace(G @ dm)))
        h = h + G
    hmo = Ca.conj().T @ h @ Ca
    A, B = Ca[:n], Ca[n:]
    loc = mol.ao_loc_nr()
    tau = _corr_cd_tau()
    if tau:
        # Cholesky route: (pq|rs) = sum_P B_P,pq B_P,rs with B_P = A^+ L_P A + B^+ L_P B (spin-free, real L)
        from catrina import integrals_lowrank as _lr
        L, _info = _lr.cholesky_eri(mol, tau)
        Bv = (np.einsum("pi,Ppq,qj->Pij", A.conj(), L, A, optimize=True)
              + np.einsum("pi,Ppq,qj->Pij", B.conj(), L, B, optimize=True))
        del L
        eri = np.einsum("Pij,Pkl->ijkl", Bv, Bv, optimize=True)
    else:
        eri = _batched_transform_sum(mol, "int2e", [(X, X, Y, Y) for X in (A, B) for Y in (A, B)], loc, max_block_mb)
    H = SpinorHamiltonian(hmo, eri, int(nelec) - nfrozen, ecore)
    H.prefolded = nfrozen
    return H


def _tr4g(eri, A, B, Cc, D):
    """(pq|rs) = sum A*_ip B_jq C*_kr D_ls (ij|kl): a different coefficient set for each index."""
    e = np.einsum("ijkl,ls->ijks", eri, D, optimize=True)
    e = np.einsum("ijks,kr->ijrs", e, Cc.conj(), optimize=True)
    e = np.einsum("ijrs,jq->iqrs", e, B, optimize=True)
    return np.einsum("iqrs,ip->pqrs", e, A.conj(), optimize=True)


def ao_blocks(mol, interaction="coulomb"):
    """Four-component two-electron integrals of the DHF Hamiltonian as AO blocks.

    Returns a list of (tensor, (t1,t2,t3,t4), scale) with t = 'L' or 'S' telling which component of the
    spinor coefficients each index takes.  The small-component coefficients must be multiplied by 1/(2c)
    (kinetic balance, as in pyscf.scf.dhf); the scales then need no further factor of c.
      Coulomb (LL|LL) + (SS|LL) + (LL|SS) + (SS|SS);
      Gaunt   -alpha1.alpha2/r12 : (LS|LS), (LS|SL), (SL|LS), (SL|SL) from int2e_ssp1ssp2 / int2e_ssp1sps2;
      Breit   the same blocks from int2e_breit_* (gauge term included), sign +.
    The Gaunt/Breit tensor is the one whose Coulomb-like (J) and exchange-like (K) contractions reproduce
    pyscf.scf.dhf._call_veff_gaunt_breit exactly (checked in the self-test)."""
    n2c = int(mol.nao_2c())
    out = [(mol.intor("int2e_spinor").reshape([n2c] * 4), ("L", "L", "L", "L"), 1.0)]
    sl = mol.intor("int2e_spsp1_spinor").reshape([n2c] * 4)
    out.append((sl, ("S", "S", "L", "L"), 1.0))
    out.append((sl.transpose(2, 3, 0, 1), ("L", "L", "S", "S"), 1.0))
    out.append((mol.intor("int2e_spsp1spsp2_spinor").reshape([n2c] * 4), ("S", "S", "S", "S"), 1.0))
    inter = str(interaction).lower()
    if inter in ("gaunt", "breit"):
        pre = "int2e_breit_" if inter == "breit" else "int2e_"
        sgn = 1.0 if inter == "breit" else -1.0
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            A = mol.intor(pre + "ssp1ssp2_spinor").reshape([n2c] * 4)
            B = mol.intor(pre + "ssp1sps2_spinor").reshape([n2c] * 4)
        out += [(A, ("L", "S", "L", "S"), sgn), (B, ("L", "S", "S", "L"), sgn),
                (B.transpose(2, 3, 0, 1), ("S", "L", "L", "S"), sgn),
                (A.transpose(1, 0, 3, 2).conj(), ("S", "L", "S", "L"), sgn)]
    elif inter != "coulomb":
        raise ValueError(f"unknown two-electron interaction {interaction}")
    return out


def ao_blocks_or_batched(mol, interaction="coulomb", fraction=0.35):
    """ao_blocks when the AO tensors fit in a fraction of the memory budget, otherwise the marker
    'batched:<interaction>' understood by mo_integrals (AO integrals recomputed in shell batches)."""
    from catrina.resources import memory_cap_mb
    n2c = int(mol.nao_2c())
    nblk = 3 if str(interaction).lower() == "coulomb" else 5
    need = nblk * n2c ** 4 * 16 / 1e6
    have = memory_cap_mb()
    if not have:
        import os
        try:
            have = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e6
        except (ValueError, OSError, AttributeError):
            have = None
    if need > 2000 and (have is None or need > fraction * have):
        return f"batched:{str(interaction).lower()}"
    return ao_blocks(mol, interaction)


def _mo_integrals_batched(mol, interaction, C1, C2, C3, C4, c):
    """mo_integrals with the AO integrals in shell batches (no four-index AO tensor); same blocks as ao_blocks."""
    n2c = int(mol.nao_2c())
    c1 = 0.5 / float(c)
    P = [{"L": np.asarray(Cx, complex)[:n2c], "S": np.asarray(Cx, complex)[n2c:] * c1} for Cx in (C1, C2, C3, C4)]
    loc = mol.ao_loc_2c()

    def tr(name, t):
        return _batched_transform(mol, name, P[0][t[0]], P[1][t[1]], P[2][t[2]], P[3][t[3]], loc)

    def trT(name, t):           # block transposed (2,3,0,1): electrons swapped
        return _batched_transform(mol, name, P[2][t[2]], P[3][t[3]], P[0][t[0]], P[1][t[1]],
                                  loc).transpose(2, 3, 0, 1)
    out = tr("int2e_spinor", "LLLL") + tr("int2e_spsp1_spinor", "SSLL") + trT("int2e_spsp1_spinor", "LLSS") \
        + tr("int2e_spsp1spsp2_spinor", "SSSS")
    inter = str(interaction).lower()
    if inter in ("gaunt", "breit"):
        pre = "int2e_breit_" if inter == "breit" else "int2e_"
        sgn = 1.0 if inter == "breit" else -1.0
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out = out + sgn * tr(pre + "ssp1ssp2_spinor", "LSLS") + sgn * tr(pre + "ssp1sps2_spinor", "LSSL") \
                + sgn * trT(pre + "ssp1sps2_spinor", "SLLS")
            # A.transpose(1,0,3,2).conj() with tags SLSL: conj(tr(A; C2, C1, C4, C3)).transpose(1,0,3,2)
            x = _batched_transform(mol, pre + "ssp1ssp2_spinor", P[1]["L"], P[0]["S"], P[3]["L"], P[2]["S"], loc)
            out = out + sgn * x.conj().transpose(1, 0, 3, 2)
    elif inter != "coulomb":
        raise ValueError(f"unknown two-electron interaction {interaction}")
    return out


def mo_integrals(mol, blocks, C1, C2, C3, C4, c):
    """(pq|rs) over 4c spinor sets C1..C4 ([L;S] layout) from AO blocks (see ao_blocks)."""
    if isinstance(blocks, str) and blocks.startswith("batched:"):
        return _mo_integrals_batched(mol, blocks.split(":", 1)[1], C1, C2, C3, C4, c)
    n2c = int(mol.nao_2c())
    c1 = 0.5 / float(c)
    parts = []
    for Cx in (C1, C2, C3, C4):
        Cx = np.asarray(Cx, complex)
        parts.append({"L": Cx[:n2c], "S": Cx[n2c:] * c1})
    out = None
    for T, tags, sc in blocks:
        x = _tr4g(T, parts[0][tags[0]], parts[1][tags[1]], parts[2][tags[2]], parts[3][tags[3]])
        out = sc * x if out is None else out + sc * x
    return out


#: two-electron integrals of the correlation step: "exact" (four-index AO tensors) or "cd" (pivoted Cholesky of
#: the Dirac-Coulomb part in the spinor pair space, catrina.integrals_lowrank.spinor_cholesky; Gaunt/Breit blocks,
#: when requested, stay exact)
ERI_MODE = "exact"
CD_TAU = 1e-9
LAST_CD_INFO = None


def dcb_eri(mol, C, c, interaction="coulomb", blocks=None):
    """No-pair MO integrals over all four components with the chosen two-electron interaction."""
    global LAST_CD_INFO
    if ERI_MODE == "cd" and blocks is None:
        from catrina import integrals_lowrank as _lr
        V, info = _lr.spinor_cholesky(mol, CD_TAU, c=c)
        LAST_CD_INFO = info
        eri = _lr.spinor_mo_eri_from_cholesky(V, C, C, C, C, c=c)
        del V
        if str(interaction).lower() in ("gaunt", "breit"):
            extra = ao_blocks(mol, interaction)[4:]
            eri = eri + mo_integrals(mol, extra, C, C, C, C, c)
        return eri
    blocks = blocks if blocks is not None else ao_blocks(mol, interaction)
    return mo_integrals(mol, blocks, C, C, C, C, c)


def mmf2c_eri(mol, C):
    """Sikkema's X2Cmmf integrals: Coulomb over the large-component (2c) spinor parts only."""
    n2c = int(mol.nao_2c())
    CL = np.asarray(C[:n2c], complex)
    ll = mol.intor("int2e_spinor").reshape([n2c] * 4)
    return _tr4(ll, CL, CL)


# ------------------------------------------------------------------------------- PySCF drivers
def _fake_ghf(nmo, nocc, eps, e_hf):
    from pyscf import gto, scf
    m = gto.M(atom="H 0 0 0", spin=1, verbose=0)
    mf = scf.GHF(m)
    occ = np.zeros(nmo)
    occ[:nocc] = 1
    mf.mo_coeff = np.eye(nmo, dtype=complex)
    mf.mo_occ = occ
    mf.mo_energy = np.asarray(eps, float)
    mf.e_tot = float(e_hf)
    mf.converged = True
    mf.mol.nelectron = int(nocc)
    mf.verbose = 0
    return mf


def _phys_eris(eri, eps, nocc, e_hf):
    from pyscf.cc import gccsd
    nmo = len(eps)
    asy = eri.transpose(0, 2, 1, 3) - eri.transpose(0, 2, 3, 1)
    e = gccsd._PhysicistsERIs()
    e.mo_coeff = np.eye(nmo, dtype=complex)
    e.nocc = nocc
    e.fock = np.diag(np.asarray(eps, float)).astype(complex)
    e.mo_energy = np.asarray(eps, float)
    e.e_hf = float(e_hf)
    o, v = slice(0, nocc), slice(nocc, None)
    for name, sl in (("oooo", (o, o, o, o)), ("ooov", (o, o, o, v)), ("oovv", (o, o, v, v)),
                     ("ovov", (o, v, o, v)), ("ovvo", (o, v, v, o)), ("ovvv", (o, v, v, v)),
                     ("vvvv", (v, v, v, v))):
        setattr(e, name, np.ascontiguousarray(asy[sl]))
    return e


def _classes():
    from pyscf.cc import gccsd
    from pyscf.ci import gcisd
    from pyscf.mp import gmp2

    class CC(gccsd.GCCSD):
        def get_e_hf(self, mo_coeff=None):
            return self._ehf

    class MP(gmp2.GMP2):
        def get_e_hf(self, mo_coeff=None):
            return self._ehf

    class CI(gcisd.GCISD):
        def get_e_hf(self, mo_coeff=None):
            return self._ehf

        def ao2mo(self, mo_coeff=None):
            return self._eris_custom

    return CC, MP, CI


def correlate(method, eps, eri, nocc, e_ref, *, conv_tol=1e-9, max_cycle=100, cas=None, log=print):
    """Run one correlated method on canonical spinors.

    eps: orbital energies (active spinors, ascending, first nocc occupied); eri: chemist (pq|rs) over the
    same spinors.  Returns dict with e_corr, dm1, dm2 (PySCF conventions: dm1[p,q] = <q^+ p>,
    dm2[p,q,r,s] = <p^+ r^+ s q>), diagnostics."""
    from pyscf.cc import gccsd_t, gccsd_t_rdm
    eps = np.asarray(eps, float)
    nmo = len(eps)
    CC, MP, CI = _classes()
    fmf = _fake_ghf(nmo, nocc, eps, e_ref)
    out = {"method": method, "nmo_active": nmo, "nocc_active": nocc}
    t0 = time.perf_counter()
    if method == "casci":
        return _casci(eps, eri, nocc, e_ref, cas, log=log)
    eris = _phys_eris(eri, eps, nocc, e_ref)
    if method == "gmp2":
        mp = MP(fmf)
        mp._ehf = e_ref
        ec, t2 = mp.kernel(eris=eris)
        dm1_mp = mp.make_rdm1(t2)
        # PySCF's MP2 2-RDM is the energy-response (Hylleraas) density: it reproduces E_MP2 but its
        # trace is N(N-1) - 2 sum_i gamma2_ii, so the QTAIM sum rule N_A = lambda + 1/2 sum delta cannot
        # hold.  We use instead the RDMs of the first-order wavefunction Psi0 + Psi1 (intermediate
        # normalization) through second order: the 1-RDM is identical to the standard unrelaxed MP2 density
        # and the 2-RDM has exact trace and partial trace (checked below and in rdm_diagnostics).
        ci = CI(fmf)
        ci._ehf = e_ref
        ci._eris_custom = eris
        vec = ci.amplitudes_to_cisdvec(1.0, np.zeros((nocc, nmo - nocc), complex), t2)
        dm1 = ci.make_rdm1(vec)
        dm2 = ci.make_rdm2(vec)
        d1diff = float(np.max(np.abs(np.asarray(dm1) - np.asarray(dm1_mp))))
        if d1diff > 1e-10:
            raise RuntimeError(f"MP2 second-order 1-RDM differs from the unrelaxed MP2 density by {d1diff:.2e}")
        e_rdm = _energy_from_rdms(eps, eri, nocc, e_ref, dm1, dm2)
        out.update(e_corr=float(np.real(ec)), t2_norm=float(np.linalg.norm(t2)),
                   e_corr_from_rdms=e_rdm - e_ref, mp2_1rdm_check=d1diff)
    elif method == "gcisd":
        ci = CI(fmf)
        ci._ehf = e_ref
        ci._eris_custom = eris
        ci.conv_tol = conv_tol
        ci.max_cycle = max_cycle
        ec, civec = ci.kernel(eris=eris)
        if not ci.converged:
            raise RuntimeError("CISD did not converge")
        dm1 = ci.make_rdm1(civec)
        dm2 = ci.make_rdm2(civec)
        c0 = float(np.abs(civec[0]))
        out.update(e_corr=float(np.real(ec)), c0=c0, reference_weight=c0 ** 2)
    elif method in ("gccsd", "gccsd_t"):
        cc = CC(fmf)
        cc._ehf = e_ref
        cc.conv_tol = conv_tol
        cc.max_cycle = max_cycle
        ec, t1, t2 = cc.kernel(eris=eris)
        if not cc.converged:
            raise RuntimeError("CCSD did not converge")
        ec = float(np.real(ec))
        et = 0.0
        if method == "gccsd_t":
            et = float(np.real(gccsd_t.kernel(cc, eris, t1, t2, verbose=0)))
        l1, l2 = cc.solve_lambda(t1, t2, eris=eris)
        t_rdm = _t_rdm_fits(method, nocc, t1.shape[1], log, out)
        if t_rdm:
            dm1 = np.asarray(gccsd_t_rdm.make_rdm1(cc, t1, t2, l1, l2, eris=eris), complex)
            dm2 = np.asarray(gccsd_t_rdm.make_rdm2(cc, t1, t2, l1, l2, eris=eris), complex)
            # the (T) response densities reproduce E_CCSD(T) but do not contract exactly to the 1-RDM;
            # restore the contraction with the minimal unitary-decomposition correction (see
            # contraction_consistent_2rdm) and keep both energies for the record
            e_resp = _energy_from_rdms(eps, eri, nocc, e_ref, dm1, dm2) - e_ref
            dm2, cnorm, cdef = contraction_consistent_2rdm(dm1, dm2, nocc)
            out.update(e_corr_from_response_rdms=e_resp, contraction_defect_before=cdef,
                       contraction_correction_norm=cnorm)
        else:
            dm1 = cc.make_rdm1(t1, t2, l1, l2)
            dm2 = cc.make_rdm2(t1, t2, l1, l2)
        N = max(nocc, 1)
        out.update(e_corr=ec + et, e_ccsd=ec, e_triples=et,
                   T1_diagnostic=float(np.linalg.norm(t1) / np.sqrt(N)),       # Lee & Taylor 1989
                   D1_diagnostic=float(np.sqrt(np.max(np.linalg.eigvalsh((t1 @ t1.conj().T)))) if t1.size else 0.0),
                   max_t2=float(np.max(np.abs(t2))) if t2.size else 0.0)
    else:
        raise ValueError(f"unknown correlated method {method}")
    dm1 = np.asarray(dm1, complex)
    dm2 = np.asarray(dm2, complex)
    if "e_corr_from_rdms" not in out:
        out["e_corr_from_rdms"] = _energy_from_rdms(eps, eri, nocc, e_ref, dm1, dm2) - e_ref
    out.update(dm1=dm1, dm2=dm2, seconds=time.perf_counter() - t0)
    return out


def _energy_from_rdms(eps, eri, nocc, e_ref, dm1, dm2):
    """Energy of the RDMs for the no-pair Hamiltonian of the correlation step:
    E = E_ref + sum h (gamma - gamma0) + 1/2 sum g (Gamma - Gamma0), with h = F - G0 (F the diagonal DCB Fock
    operator, G0 the Coulomb mean field of the reference) and gamma0, Gamma0 the reference RDMs."""
    nmo = len(eps)
    g0 = np.zeros((nmo, nmo), complex)
    g0[np.diag_indices(nocc)] = 1.0
    G0 = determinant_2rdm(g0)
    o = slice(0, nocc)
    Gmf = np.einsum("pqii->pq", eri[:, :, o, o]) - np.einsum("piiq->pq", eri[:, o, o, :])
    h = np.diag(np.asarray(eps, float)).astype(complex) - Gmf
    dg = dm1 - g0
    e = (np.einsum("pq,qp", h, dg) + 0.5 * np.einsum("pqrs,pqrs", eri, dm2 - G0))
    return float(e_ref + np.real(e))


def _casci(eps, eri, nocc, e_ref, cas, log=print):
    """Kramers-unrestricted (spinor) CASCI: n_e electrons in n_o spinors around the Fermi level, the
    other occupied spinors frozen; the active Hamiltonian contains the mean field of the frozen core.

    The orbital energies are those of the DCB Fock operator F = h + G_DCB[all occupied]; the frozen-core
    one-electron operator is h_core = F - G_C[active occupied] (Coulomb), so that the reference
    determinant of the active space has exactly the energy E_ref."""
    from pyscf.fci import fci_dhf_slow
    ne, no = (int(cas[0]), int(cas[1])) if cas else (2, 4)
    nmo = len(eps)
    ncore = nocc - ne
    if ncore < 0 or ncore + no > nmo or ne > no:
        raise ValueError(f"invalid active space ({ne} electrons, {no} spinors) for {nocc} electrons, {nmo} spinors")
    a = slice(ncore, ncore + no)
    ao = slice(ncore, nocc)
    F = np.diag(np.asarray(eps, float)).astype(complex)
    G = np.einsum("pqii->pq", eri[a, a, ao, ao]) - np.einsum("piiq->pq", eri[a, ao, ao, a])
    h1 = F[a, a] - G
    g = np.ascontiguousarray(eri[a, a, a, a])
    # energy of the reference determinant inside the active space
    nocc_a = ne
    e_ref_act = float(np.real(np.trace(h1[:nocc_a, :nocc_a]) +
                              0.5 * (np.einsum("iijj", g[:nocc_a, :nocc_a, :nocc_a, :nocc_a]) -
                                     np.einsum("ijji", g[:nocc_a, :nocc_a, :nocc_a, :nocc_a]))))
    t0 = time.perf_counter()
    e_cas, civec = fci_dhf_slow.kernel(h1, g, no, ne, verbose=0)
    d1a, d2a = fci_dhf_slow.make_rdm12(civec, no, ne)
    d1a = np.asarray(d1a, complex)
    d2a = np.asarray(d2a, complex)
    # make the conventions those of PySCF CC (checked by the active-space energy below)
    e_chk = None
    # pyscf.fci.fci_dhf_slow.make_rdm12 returns dm1[p,q] = <p+ q> with dm2[p,q,r,s] = <p+ r+ s q>
    # (its partial trace gives (N-1) dm1); our convention is dm1[p,q] = <q+ p>, i.e. the transpose.
    # The candidates are tested against the CASCI energy AND the partial trace, so a change of
    # convention in a future PySCF release is detected rather than silently propagated.
    cands = [(a1, a2) for a1 in (d1a.T, d1a, d1a.conj()) for a2 in (d2a, d2a.transpose(1, 0, 3, 2), d2a.conj())]
    for cand in cands:
        e = float(np.real(np.einsum("pq,qp", h1, cand[0]) + 0.5 * np.einsum("pqrs,pqrs", g, cand[1])))
        ptr = float(np.max(np.abs(np.einsum("pqrr->pq", cand[1]) - (ne - 1) * cand[0].T)))
        if abs(e - float(np.real(e_cas))) < 1e-8 and ptr < 1e-8:
            d1a, d2a = cand
            e_chk = e
            break
    if e_chk is None:
        raise RuntimeError("CASCI RDM convention check failed: the RDMs do not reproduce the CASCI energy")
    # embed in the full active space of the correlated calculation (frozen core added by the caller)
    dm1 = np.zeros((nmo, nmo), complex)
    dm2 = np.zeros((nmo,) * 4, complex)
    dm1[a, a] = d1a
    dm2[a, a, a, a] = d2a
    core = list(range(ncore))
    dm1, dm2 = add_frozen_core(dm1, dm2, core)
    w = np.abs(civec.ravel()) ** 2
    e_rdm = _energy_from_rdms(eps, eri, nocc, e_ref, dm1, dm2)
    return {"method": "casci", "e_corr": float(np.real(e_cas)) - e_ref_act, "dm1": dm1, "dm2": dm2,
            "e_corr_from_rdms": e_rdm - e_ref,
            "cas": [ne, no], "ncore_in_cas": ncore, "largest_ci_weight": float(w.max()),
            "seconds": time.perf_counter() - t0}


# ------------------------------------------------------------------------------- spinor Hamiltonian
class SpinorHamiltonian:
    """The no-pair Hamiltonian of the correlation step in a basis of n orthonormal spinors.

    H = ecore + sum_pq h_pq p+ q + 1/2 sum_pqrs (pq|rs) p+ r+ s q, reference determinant = the first nelec
    spinors.  h is the four-component one-electron Dirac operator (kinetic + nuclear attraction, incl. the
    small component), (pq|rs) the two-electron interaction of the SCF (Coulomb, Gaunt or Breit) over all
    four components (or the large components only, route mmf2c).  With these, the reference energy equals
    the DHF energy and F = h + G[gamma0] equals the converged DCB Fock operator (both certified)."""

    def __init__(self, h, eri, nelec, ecore=0.0):
        self.h = np.ascontiguousarray(h, dtype=complex)
        self.eri = np.ascontiguousarray(eri, dtype=complex)
        self.nelec = int(nelec)
        self.ecore = float(ecore)
        self.n = self.h.shape[0]

    def mean_field(self, occ):
        o = np.asarray(occ, int)
        if o.size == 0:
            return np.zeros_like(self.h)
        return (np.einsum("pqii->pq", self.eri[:, :, o, :][:, :, :, o]) -
                np.einsum("piiq->pq", self.eri[:, o, :, :][:, :, o, :]))

    def fock(self):
        return self.h + self.mean_field(range(self.nelec))

    def reference_energy(self):
        o = np.arange(self.nelec)
        G = self.mean_field(o)
        return float(self.ecore + np.real(np.trace(self.h[np.ix_(o, o)]) + 0.5 * np.trace(G[np.ix_(o, o)])))

    def fold_core(self, ncore):
        """Hamiltonian of spinors ncore..n-1 with the first ncore spinors frozen (fully occupied)."""
        c = np.arange(ncore)
        a = np.arange(ncore, self.n)
        Gc = self.mean_field(c)
        ec = self.ecore + float(np.real(np.trace(self.h[np.ix_(c, c)]) + 0.5 * np.trace(Gc[np.ix_(c, c)]))) if ncore else self.ecore
        h = self.h[np.ix_(a, a)] + Gc[np.ix_(a, a)]
        eri = self.eri[np.ix_(a, a, a, a)]
        return SpinorHamiltonian(h, eri, self.nelec - ncore, ec)

    def energy(self, dm1, dm2):
        return float(self.ecore + np.real(np.einsum("pq,qp", self.h, dm1) + 0.5 * np.einsum("pqrs,pqrs", self.eri, dm2)))

    def rotated(self, R):
        """Hamiltonian in the spinors phi' = phi R (R unitary)."""
        h = R.conj().T @ self.h @ R
        eri = _tr4g(self.eri, R, R, R, R)
        return SpinorHamiltonian(h, eri, self.nelec, self.ecore)


def rotate_rdms(dm1, dm2, R):
    """RDMs in the basis phi = phi' R^+ from RDMs in phi' = phi R (inverse of the basis change)."""
    d1 = R @ dm1 @ R.conj().T
    d2 = np.einsum("pa,qb,rc,sd,abcd->pqrs", R.conj(), R, R.conj(), R, dm2, optimize=True)
    return d1, d2


def semicanonical(H):
    """Unitary R that diagonalizes the occupied-occupied and virtual-virtual blocks of the Fock operator.

    All methods used here are invariant to these rotations; the occupied-virtual block (zero at an exactly
    converged SCF; of the order of the SCF gradient otherwise) is kept by the CC/CI solvers and is reported
    (MP2 neglects it; its contribution is second order in it)."""
    F = H.fock()
    no = H.nelec
    R = np.zeros_like(F)
    eo, ro = np.linalg.eigh(0.5 * (F[:no, :no] + F[:no, :no].conj().T))
    ev, rv = np.linalg.eigh(0.5 * (F[no:, no:] + F[no:, no:].conj().T))
    R[:no, :no] = ro
    R[no:, no:] = rv
    return R, np.concatenate([eo, ev]), float(np.max(np.abs(F[:no, no:]))) if no < H.n else 0.0


def single_reference(method, H, nfrozen=0, *, conv_tol=1e-9, max_cycle=100, log=print):
    """MP2, CISD, CCSD or CCSD(T) for the reference determinant of H (first nelec spinors).

    The frozen core is folded into the Hamiltonian; the solvers run in the semicanonical basis and the RDMs
    are returned in the basis of H (core embedded)."""
    Ha = H.fold_core(nfrozen) if nfrozen else H
    R, eps, fov = semicanonical(Ha)
    Hs = Ha.rotated(R)
    e_ref = Hs.reference_energy()
    out = _run_pyscf_sr(method, Hs, eps, e_ref, conv_tol=conv_tol, max_cycle=max_cycle, log=log)
    d1, d2 = rotate_rdms(out["dm1"], out["dm2"], R)
    e_chk = Ha.energy(d1, d2)
    d1, d2 = embed(d1, d2, nfrozen, H.n)
    out.update(dm1=d1, dm2=d2, e_reference=e_ref, e_total=e_ref + out["e_corr"], e_from_rdms=e_chk,
               fock_occupied_virtual_max=fov, n_frozen=nfrozen)
    return out



def _t3_copy_mb(nocc, nv_):
    return 16.0 * (nocc ** 3) * (nv_ ** 3) / 2 ** 20


def _budget_mb():
    try:
        from catrina.resources import memory_cap_mb as _cap
        b = _cap()
        if not b:
            import psutil as _ps
            b = _ps.virtual_memory().available / 2 ** 20
        return float(b)
    except Exception:
        return 4000.0


def _pyscf_t3_fits(nocc, nv_):
    """PySCF's gccsd_t energy holds about four o^3 v^3 complex arrays at once; allowed up to half the budget."""
    return 4.0 * _t3_copy_mb(nocc, nv_) <= 0.5 * _budget_mb()


def _t_rdm_fits(method, nocc, nv_, log, out):
    """Whether PySCF's (T) response densities (full o^3 v^3 triples tensor plus einsum copies) fit in half
    the memory budget; if not, the CCSD (Lambda) densities are analysed (O2/cc-pVDZ GHF: 12 occupied, 40
    virtual spinors needed 8 GB and the process was killed). The CCSD(T) energy is never affected."""
    if method != "gccsd_t":
        return False
    t3_mb = 6.0 * 16.0 * (nocc ** 3) * (nv_ ** 3) / 2 ** 20
    try:
        from catrina.resources import memory_cap_mb as _cap
        budget_mb = _cap()
        if not budget_mb:
            import psutil as _ps
            budget_mb = _ps.virtual_memory().available / 2 ** 20
    except Exception:
        budget_mb = 4000.0
    if t3_mb <= 0.5 * budget_mb:
        return True
    log(f"CCSD(T): the (T) response densities need about {t3_mb / 1024:.1f} GB (o^3 v^3 triples, {nocc} occupied x "
        f"{nv_} virtual spinors) and {budget_mb / 1024:.1f} GB are available: the densities analysed are the CCSD "
        f"(Lambda) ones; the CCSD(T) energy is complete")
    out["density_note"] = "CCSD Lambda densities (the (T) response densities did not fit in memory)"
    return False

def _run_pyscf_sr(method, Hs, eps, e_ref, *, conv_tol, max_cycle, log):
    nmo = Hs.n
    nocc = Hs.nelec
    CC, MP, CI = _classes()
    fmf = _fake_ghf(nmo, nocc, eps, e_ref)
    eris = _phys_eris(Hs.eri, eps, nocc, e_ref)
    eris.fock = Hs.fock()
    out = {"method": method}
    if method == "gmp2":
        mp = MP(fmf)
        mp._ehf = e_ref
        ec, t2 = mp.kernel(eris=eris)
        dm1_mp = mp.make_rdm1(t2)
        ci = CI(fmf)
        ci._ehf = e_ref
        ci._eris_custom = eris
        vec = ci.amplitudes_to_cisdvec(1.0, np.zeros((nocc, nmo - nocc), complex), t2)
        dm1 = ci.make_rdm1(vec)
        dm2 = ci.make_rdm2(vec)
        d1diff = float(np.max(np.abs(np.asarray(dm1) - np.asarray(dm1_mp))))
        if d1diff > 1e-10:
            raise RuntimeError(f"MP2 second-order 1-RDM differs from the unrelaxed MP2 density by {d1diff:.2e}")
        out.update(e_corr=float(np.real(ec)), t2_norm=float(np.linalg.norm(t2)), mp2_1rdm_check=d1diff)
    elif method == "gcisd":
        ci = CI(fmf)
        ci._ehf = e_ref
        ci._eris_custom = eris
        ci.conv_tol = conv_tol
        ci.max_cycle = max_cycle
        ec, civec = ci.kernel(eris=eris)
        if not ci.converged:
            raise RuntimeError("CISD did not converge")
        dm1 = ci.make_rdm1(civec)
        dm2 = ci.make_rdm2(civec)
        c0 = float(np.abs(civec[0]))
        out.update(e_corr=float(np.real(ec)), c0=c0, reference_weight=c0 ** 2)
    elif method == "gccsd" and CC_ENGINE == "catrina":
        # CATRINA's own spinor CCSD (amplitudes, Lambda, densities: engine/ccsd.py)
        from catrina.engine.ccsd import CCSD as _CCSD
        cc = _CCSD(Hs.h, Hs.eri, nocc, Hs.ecore, log=log)
        cc.kernel(conv=min(conv_tol, 1e-9), max_iter=max(max_cycle, 200))
        cc.solve_lambda(conv=min(conv_tol, 1e-9), max_iter=max(max_cycle, 200))
        r1, r2 = cc.make_rdms()
        cert = cc.certify(r1, r2)
        if cert["energy_difference"] > 1e-8 or cert["partial_trace_error"] > 1e-8:
            raise RuntimeError(f"CATRINA CCSD density certificate failed: {cert}")
        dm1, dm2 = _CCSD.hermitian_part(r1, r2)
        t1, t2 = cc.t1, cc.t2
        if EOM_ROOTS > 0:
            from catrina.engine.ccsd import eom_ee as _eom
            w, _vecs, wim = _eom(cc, nroots=EOM_ROOTS, log=log)
            out.update(eom_ccsd_excitation_energies_hartree=[float(x) for x in w],
                       eom_ccsd_excitation_energies_ev=[float(x) * 27.211386245988 for x in w],
                       eom_ccsd_max_imaginary=wim)
        N = max(nocc, 1)
        out.update(e_corr=cc.e_corr, e_ccsd=cc.e_corr, e_triples=0.0, cc_engine="catrina", cc_iterations=cc.iterations,
                   lambda_iterations=cc.lambda_iterations, lambda_residual=cc.lambda_residual,
                   lambda_converged=getattr(cc, "lambda_converged", "strict"), cc_density_certificate=cert,
                   ccsd_convergence=getattr(cc, "convergence", "strict"),
                   e_corr_imaginary=cc.e_corr_imag,
                   T1_diagnostic=float(np.linalg.norm(t1) / np.sqrt(N)),
                   D1_diagnostic=float(np.sqrt(np.max(np.linalg.eigvalsh((t1 @ t1.conj().T))))) if t1.size else 0.0,
                   max_t2=float(np.max(np.abs(t2))) if t2.size else 0.0)
    elif method in ("gccsd", "gccsd_t"):
        from pyscf.cc import gccsd_t, gccsd_t_rdm
        cc = CC(fmf)
        cc._ehf = e_ref
        cc.conv_tol = conv_tol
        cc.max_cycle = max_cycle
        ec, t1, t2 = cc.kernel(eris=eris)
        if not cc.converged:
            raise RuntimeError("CCSD did not converge")
        ec = float(np.real(ec))
        big_t3 = method == "gccsd_t" and not _pyscf_t3_fits(nocc, t1.shape[1])
        if big_t3:
            # PySCF's gccsd_t keeps the whole o^3 v^3 triples tensor (and copies) in memory: N2 4c ANO-RCC-VTZP,
            # 10 x 106 spinors, needs 17.7 GB per copy. CATRINA's own (T) (engine/ccsd.py, triplets i<j<k one at a
            # time, memory O(v^3), the same energy to 1e-8 whenever both run) gives the energy instead.
            et = 0.0
        else:
            et = float(np.real(gccsd_t.kernel(cc, eris, t1, t2, verbose=0))) if method == "gccsd_t" else 0.0
        if method == "gccsd_t" and big_t3:
            from catrina.engine.ccsd import triples_correction, antisym, fock as _fock
            _V = antisym(Hs.eri)
            _f = np.asarray(eris.fock) if getattr(eris, "fock", None) is not None else _fock(Hs.h, _V, nocc)
            et = float(np.real(triples_correction(np.asarray(t1), np.asarray(t2), _f, _V, nocc)))
            log(f"(T): CATRINA's triplet-by-triplet (T) (memory O(v^3)); PySCF's full o^3 v^3 tensor would need "
                f"{_t3_copy_mb(nocc, t1.shape[1]) / 1024:.1f} GB per copy")
            out.update(e_triples_catrina=et, triples_algorithm="catrina, triplets i<j<k, memory O(v^3)")
        elif method == "gccsd_t":
            # independent check of the (T) energy with CATRINA's own implementation (engine/ccsd.py)
            from catrina.engine.ccsd import triples_correction, antisym, fock as _fock
            _V = antisym(Hs.eri)
            # the Fock operator of the correlation step (PySCF's eris.fock): with Gaunt/Breit or QED in the mean
            # field only it differs from h + V(Coulomb), and (T) is defined with it
            _f = np.asarray(eris.fock) if getattr(eris, "fock", None) is not None else _fock(Hs.h, _V, nocc)
            et_own = float(np.real(triples_correction(np.asarray(t1), np.asarray(t2), _f, _V, nocc)))
            fov_max = float(np.max(np.abs(_f[:nocc, nocc:]))) if 0 < nocc < _f.shape[0] else 0.0
            if fov_max < 1e-7:
                if abs(et_own - et) > 1e-8:
                    raise RuntimeError(f"(T) energy: CATRINA {et_own:.12f} vs PySCF {et:.12f}")
            else:
                # the orbitals do not make this Fock operator block-diagonal (Gaunt/Breit or QED in the mean field,
                # Coulomb correlation): the f_ck t_ij^ab term of (T) is then nonzero. CATRINA's (T) has it, PySCF's
                # gccsd_t does not, so CATRINA's value is used and the difference is reported.
                log(f"(T): occupied-virtual Fock block {fov_max:.1e}: CATRINA's (T) {et_own:.12f} (with the f_ov "
                    f"term) is used; PySCF's {et:.12f} leaves that term out")
                et = et_own
            out.update(e_triples_catrina=et_own, e_triples_difference=et_own - et, fock_ov_max_triples=fov_max)
        l1, l2 = cc.solve_lambda(t1, t2, eris=eris)
        if _t_rdm_fits(method, nocc, t1.shape[1], log, out):
            dm1 = np.asarray(gccsd_t_rdm.make_rdm1(cc, t1, t2, l1, l2, eris=eris), complex)
            dm2 = np.asarray(gccsd_t_rdm.make_rdm2(cc, t1, t2, l1, l2, eris=eris), complex)
            e_resp = Hs.energy(dm1, dm2) - e_ref
            dm2, cnorm, cdef = contraction_consistent_2rdm(dm1, dm2, nocc)
            out.update(e_corr_from_response_rdms=e_resp, contraction_defect_before=cdef,
                       contraction_correction_norm=cnorm)
        else:
            dm1 = cc.make_rdm1(t1, t2, l1, l2)
            dm2 = cc.make_rdm2(t1, t2, l1, l2)
        N = max(nocc, 1)
        out.update(e_corr=ec + et, e_ccsd=ec, e_triples=et,
                   T1_diagnostic=float(np.linalg.norm(t1) / np.sqrt(N)),
                   D1_diagnostic=float(np.sqrt(np.max(np.linalg.eigvalsh((t1 @ t1.conj().T))))) if t1.size else 0.0,
                   max_t2=float(np.max(np.abs(t2))) if t2.size else 0.0)
    else:
        raise ValueError(f"unknown single-reference method {method}")
    out["dm1"] = np.asarray(dm1, complex)
    out["dm2"] = np.asarray(dm2, complex)
    out["e_corr_from_rdms"] = Hs.energy(out["dm1"], out["dm2"]) - e_ref
    return out


CI_METHODS = ("casci", "cis", "cisd_ci", "mrcisd", "fci")

# CCSD solver: "catrina" (engine/ccsd.py, default) or "pyscf" (pyscf.cc.GCCSD, kept as an independent
# cross-check).  CCSD(T) uses PySCF's (T) energy and (T) response densities in both cases.
CC_ENGINE = "catrina"
EOM_ROOTS = 0          # EOM-CCSD excitation energies reported with the CCSD ground state (--eom-ccsd-roots)


def gas_spaces(method, nocc, nmo, cas=None):
    """GAS spaces (count, min accumulated, max accumulated) and the number of inactive spinors folded into
    the core, for the CI methods.  nocc electrons in nmo spinors (frozen core already removed)."""
    N = nocc
    if method == "fci":
        return 0, [(nmo, N, N)]
    if method == "cis":
        return 0, [(nocc, N - 1, N), (nmo - nocc, N, N)]
    if method == "cisd_ci":
        return 0, [(nocc, max(N - 2, 0), N), (nmo - nocc, N, N)]
    ne, no = cas
    ni = nocc - ne                      # inactive occupied spinors
    if ni < 0 or ne > no or ni + no > nmo:
        raise ValueError(f"invalid active space ({ne} electrons, {no} spinors) for {nocc} electrons in {nmo} spinors")
    if method == "casci":
        return ni, [(no, ne, ne)]
    if method == "mrcisd":
        sp = []
        if ni:
            sp.append((ni, max(ni - 2, 0), ni))
        sp.append((no, max(ni + ne - 2, 0), ni + ne))
        if nmo - ni - no:
            sp.append((nmo - ni - no, N, N))
        else:
            sp[-1] = (no, N, N)
        return 0, sp
    raise ValueError(method)


def _max_determinants(nroots=1):
    """Largest CI space for the memory budget: about 40 vectors of 16 bytes per determinant per root."""
    from catrina.resources import memory_cap_mb
    import os
    mem = memory_cap_mb()
    if not mem:
        try:
            mem = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e6
        except (ValueError, OSError, AttributeError):
            mem = 8000.0
    return int(max(2_000_000, min(5e8, 0.6 * mem * 1e6 / (16 * 40 * max(1, nroots)))))


def ci_states(method, H, nfrozen=0, cas=None, nroots=1, *, tol=1e-9, max_iter=300, max_det=None, log=print,
              guess=None):
    """GAS-CI states (several roots) of H with nfrozen frozen core spinors; RDMs embedded in the basis of H."""
    from catrina.engine import gasci
    Ha = H.fold_core(nfrozen) if nfrozen else H
    ninact, spaces = gas_spaces(method, Ha.nelec, Ha.n, cas)
    Hc = Ha.fold_core(ninact) if ninact else Ha
    nci = sum(sp[0] for sp in spaces)
    if nci < Hc.n:                       # CASCI: external spinors do not enter
        a = np.arange(nci)
        Hc = SpinorHamiltonian(Hc.h[np.ix_(a, a)], Hc.eri[np.ix_(a, a, a, a)], Hc.nelec, Hc.ecore)
    ndet = gasci.count_gas_determinants(Hc.n, Hc.nelec, spaces)
    if max_det is None:
        max_det = _max_determinants(nroots)
    if ndet > max_det:
        from catrina import memguard
        need = ndet * 16 * 40 * max(1, nroots) / 0.6 / 2 ** 20
        msg = (f"{method}: {ndet} determinants exceed the limit of {max_det} (memory): estimated "
               f"{need / 1024:.1f} GB; suggested --memory {memguard.suggest_mb(need) / 1024:.0f}GB, or freeze the "
               f"core (FrozenCore, or %corr frozencore N) or reduce the active space; --force-memory runs it anyway")
        if not memguard.forced():
            raise RuntimeError(msg)
        log("[catrina memory] FORCED (--force-memory): " + msg)
    ci = gasci.GASCI(Hc.h, Hc.eri, Hc.nelec, spaces, ecore=Hc.ecore, log=log)
    e, X = ci.kernel(nroots=nroots, tol=tol, max_iter=max_iter, guess=guess)
    states = []
    e_ref = H.reference_energy()
    # reference-space weight (for the Davidson +Q correction of MRCISD)
    refmask = None
    if method == "mrcisd" and cas is not None:
        ne, no = cas
        ni = Ha.nelec - ne
        lo = ci.dets[:, 0].astype(object)
        hi = ci.dets[:, 1].astype(object)
        full = [(int(h) << 64) | int(l) for h, l in zip(hi, lo)]
        inact = (1 << ni) - 1
        ext = ((1 << Hc.n) - 1) ^ ((1 << (ni + no)) - 1)
        refmask = np.array([(f & inact) == inact and (f & ext) == 0 for f in full])
    for k in range(len(e)):
        d1, d2 = ci.make_rdm12(k)
        d1 = np.asarray(d1, complex)
        d2 = np.asarray(d2, complex)
        e_chk = Hc.energy(d1, d2)
        if ninact or nci < Ha.n:
            d1, d2 = embed(d1, d2, ninact, Ha.n)
        if nfrozen:
            d1, d2 = embed(d1, d2, nfrozen, H.n)
        st = {"method": method, "root": k, "e_total": float(e[k]), "e_corr": float(e[k]) - e_ref,
              "e_from_rdms": e_chk, "dm1": d1, "dm2": d2, "n_determinants": int(ci.ndet),
              "largest_ci_weight": float(np.max(np.abs(X[:, k]) ** 2)), "ci_converged": bool(ci.converged)}
        if refmask is not None:
            c0sq = float(np.sum(np.abs(X[refmask, k]) ** 2))
            st["reference_space_weight"] = c0sq
            st["ci_vector"] = X[:, k]
        states.append(st)
    if method == "mrcisd" and cas is not None:
        # Davidson +Q: (1 - c0^2)(E_MRCI - E_CAS) with the CAS energy of the same root
        cas_states = ci_states("casci", H, nfrozen, cas, nroots=len(states), tol=tol, log=log)
        for st, cs in zip(states, cas_states):
            st["e_cas_reference"] = cs["e_total"]
            st["davidson_q"] = (1.0 - st["reference_space_weight"]) * (st["e_total"] - cs["e_total"])
            st["e_total_plus_q"] = st["e_total"] + st["davidson_q"]
            st.pop("ci_vector", None)
    return states


def degenerate_manifolds(energies, tol=1e-6):
    """Group roots whose energies differ by less than tol (consecutive, sorted)."""
    groups = []
    for k, e in enumerate(energies):
        if groups and abs(e - energies[groups[-1][-1]]) < tol:
            groups[-1].append(k)
        else:
            groups.append([k])
    return groups


# ------------------------------------------------------------------------------- RDM algebra
def add_frozen_core(dm1, dm2, core):
    """Add uncorrelated, fully occupied spinors to RDMs (dm1[p,q]=<q+p>, dm2[p,q,r,s]=<p+ r+ s q>)."""
    if not len(core):
        return dm1, dm2
    dm1 = dm1.copy()
    dm2 = dm2.copy()
    g = dm1.copy()               # correlated part (core rows/cols are zero)
    for i in core:
        dm1[i, i] = 1.0
    # <i+ r+ s i> = <r+ s> = g[s,r];  <p+ i+ i q> = g[q,p];  <i+ r+ i q> = -<r+ q> = -g[q,r];
    # <p+ i+ s i> = -<p+ s> = -g[s,p]   (same pattern as pyscf.mp.gmp2.make_rdm2)
    for i in core:
        dm2[i, i, :, :] += g.T
        dm2[:, :, i, i] += g.T
        dm2[i, :, :, i] -= g
        dm2[:, i, i, :] -= g.T
        for j in core:
            dm2[i, i, j, j] += 1.0
            dm2[i, j, j, i] -= 1.0
    return dm1, dm2


def embed(dm1_act, dm2_act, n_frozen, nmo_total):
    """Place active-space RDMs (spinors n_frozen..) into the full positive-energy space with the
    n_frozen lowest occupied spinors frozen (uncorrelated)."""
    if n_frozen == 0 and dm1_act.shape[0] == nmo_total:
        return dm1_act, dm2_act
    m = dm1_act.shape[0]
    a = slice(n_frozen, n_frozen + m)
    dm1 = np.zeros((nmo_total, nmo_total), complex)
    dm2 = np.zeros((nmo_total,) * 4, complex)
    dm1[a, a] = dm1_act
    dm2[a, a, a, a] = dm2_act
    return add_frozen_core(dm1, dm2, list(range(n_frozen)))


def rdm_diagnostics(dm1, dm2, N):
    """N-representability and consistency diagnostics of the RDMs (MO basis, orthonormal spinors)."""
    d1 = np.asarray(dm1, complex)
    herm = float(np.max(np.abs(d1 - d1.conj().T))) if d1.size else 0.0
    occ = np.linalg.eigvalsh(0.5 * (d1 + d1.conj().T))
    tr1 = float(np.real(np.trace(d1)))
    out = {"hermiticity_max_abs": herm, "trace_1rdm": tr1, "electron_error": abs(tr1 - N),
           "natural_occupations_min": float(occ.min()), "natural_occupations_max": float(occ.max()),
           "n_occupations_below_0": int(np.sum(occ < -1e-10)), "n_occupations_above_1": int(np.sum(occ > 1 + 1e-10)),
           "idempotency_defect": float(np.linalg.norm(d1 @ d1 - d1)),
           "sum_n_times_1_minus_n": float(np.sum(occ * (1 - occ))),
           "natural_occupations_top": [float(x) for x in sorted(occ, reverse=True)[: max(int(round(N)) + 6, 8)]]}
    if dm2 is not None:
        d2 = np.asarray(dm2, complex)
        tr2 = float(np.real(np.einsum("ppqq", d2)))
        pt = np.einsum("pqrr->pq", d2)          # sum_r <p+ r+ r q> = (N-1) <p+ q> = (N-1) dm1[q,p]
        out.update(trace_2rdm=tr2, trace_2rdm_target=float(N * (N - 1)),
                   partial_trace_error=float(np.max(np.abs(pt - (N - 1) * d1.T))),
                   hermiticity_2rdm=float(np.max(np.abs(d2 - d2.transpose(1, 0, 3, 2).conj()))))
    return out


def contraction_consistent_2rdm(dm1, dm2, N):
    """Make the 2-RDM contract exactly to the 1-RDM: sum_r Gamma_pq,rr = (N-1) gamma_qp.

    Response (energy-derivative) densities need not satisfy this; the CCSD(T) densities of PySCF reproduce
    E_CCSD(T) but their partial trace differs from (N-1) gamma by the (T) corrections of the oo and vv
    blocks.  The contraction of a 2-RDM depends only on its zero- and one-body components in the unitary
    (Coleman) decomposition of two-body operators; the minimal (Frobenius-orthogonal) correction that
    restores the contraction replaces those components and leaves the contraction-free two-body part
    unchanged (Mazziotti, Phys. Rev. E 65, 026704 (2002); Sun, Li & Tang, Int. J. Quantum Chem. 25, 653
    (1984)).  With E = sum_r Gamma_pq,rr - (N-1) gamma^T, E1 = E - Tr(E)/n 1 and n spinors:
        DGamma = -(E1/(n-2)) ^ 1 - Tr(E)/(n(n-1)) 1 ^ 1,
    (B ^ 1)[p,q,r,s] = B_pq d_rs + d_pq B_rs - B_ps d_rq - d_ps B_rq  in the chemist index order of dm2.
    Returns (dm2_corrected, correction_frobenius_norm, contraction_defect_before)."""
    d1 = np.asarray(dm1, complex)
    d2 = np.asarray(dm2, complex)
    n = d1.shape[0]
    E = np.einsum("pqrr->pq", d2) - (N - 1) * d1.T
    defect = float(np.max(np.abs(E))) if E.size else 0.0
    if n < 3:
        return d2, 0.0, defect
    I = np.eye(n, dtype=complex)
    trE = np.trace(E)
    E1 = E - trE / n * I

    def wedge1(B):           # (B ^ 1) as defined above
        return (np.einsum("pq,rs->pqrs", B, I) + np.einsum("pq,rs->pqrs", I, B)
                - np.einsum("ps,rq->pqrs", B, I) - np.einsum("ps,rq->pqrs", I, B))

    wedge0 = np.einsum("pq,rs->pqrs", I, I) - np.einsum("ps,rq->pqrs", I, I)     # 1 ^ 1
    dG = -wedge1(E1) / (n - 2) - (trE / (n * (n - 1))) * wedge0
    out = d2 + dG
    return out, float(np.linalg.norm(dG)), defect


def natural_spinors(dm1):
    d = 0.5 * (dm1 + dm1.conj().T)
    n, U = np.linalg.eigh(d)
    o = np.argsort(-n)
    return n[o], U[:, o]


# ------------------------------------------------------------------------------- sharing indices
def basin_mo_overlaps(Sbas, C):
    """M^A_pq = int_A phi_p^dagger phi_q for orbitals C (AO x m) and AO basin overlaps Sbas[A]."""
    Ch = C.conj().T
    return [Ch @ np.asarray(S, complex) @ C for S in Sbas]


def sharing_indices_2rdm(M, dm1, dm2):
    """Exact (pair-density) populations, localization/delocalization indices and fluctuations.

    N_A = Tr(dm1 M^A);  P_AB = <N_A N_B>_pair = sum dm2[p,q,r,s] M^A_pq M^B_rs = int_A int_B rho_2.
    delta(A,B) = 2 Re (N_A N_B - P_AB), lambda(A) = Re (N_A^2 - P_AA), sigma^2 = N_A - lambda(A)."""
    nat = len(M)
    N = np.array([float(np.real(np.einsum("pq,qp", dm1, MA))) for MA in M])
    X = [np.einsum("pqrs,pq->rs", dm2, MA, optimize=True) for MA in M]
    P = np.zeros((nat, nat))
    for A in range(nat):
        for B in range(nat):
            P[A, B] = float(np.real(np.einsum("rs,rs", X[A], M[B])))
    lam = np.array([N[A] ** 2 - P[A, A] for A in range(nat)])
    di = {}
    for A in range(nat):
        for B in range(A + 1, nat):
            di[(A, B)] = 2.0 * (N[A] * N[B] - 0.5 * (P[A, B] + P[B, A]))
    var = N - lam
    closure = np.array([lam[A] + 0.5 * sum(di[(min(A, B), max(A, B))] for B in range(nat) if B != A) - N[A]
                        for A in range(nat)])
    return {"N": N, "LI": lam, "DI": di, "variance": var, "closure": closure, "P": P,
            "pair_sum_rule": [float(P[A].sum() - (np.sum(N) - 1) * N[A]) for A in range(nat)]}


def sharing_indices_muller(M, dm1):
    """Mueller/Fulton natural-orbital approximation (labelled diagnostic only)."""
    n, U = natural_spinors(dm1)
    s = np.sqrt(np.clip(n, 0.0, None))
    Mn = [U.conj().T @ MA @ U for MA in M]             # natural-spinor AOM: int_A chi_i^+ chi_j
    W = np.outer(s, s)
    nat = len(M)
    lam = np.array([float(np.real(np.sum(W * np.abs(MA) ** 2))) for MA in Mn])
    di = {}
    for A in range(nat):
        for B in range(A + 1, nat):
            di[(A, B)] = 2.0 * float(np.real(np.sum(W * Mn[A] * Mn[B].T)))
    return {"LI": lam, "DI": di}


def sharing_indices_1rdm(M, dm1):
    """Single-determinant formula applied to the correlated 1-RDM (what a 1-RDM-only code reports)."""
    nat = len(M)
    Q = [dm1 @ MA for MA in M]                # Tr(D S_A D S_A) = Tr(gamma M gamma M), D = C gamma C^+
    lam = np.array([float(np.real(np.trace(q @ q))) for q in Q])
    di = {}
    for A in range(nat):
        for B in range(A + 1, nat):
            di[(A, B)] = 2.0 * float(np.real(np.trace(Q[A] @ Q[B])))
    return {"LI": lam, "DI": di}


def determinant_2rdm(dm1):
    """2-RDM of a single determinant with 1-RDM dm1: <p+ r+ s q> = g_qp g_sr - g_sp g_qr (dm1[p,q]=<q+p>)."""
    g = np.asarray(dm1, complex)
    return np.einsum("qp,sr->pqrs", g, g) - np.einsum("sp,qr->pqrs", g, g)
