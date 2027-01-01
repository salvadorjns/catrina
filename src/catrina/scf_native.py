"""CATRINA's own self-consistent-field driver: HF and Kohn-Sham DFT, restricted, unrestricted and generalized
(two-component), with the nonrelativistic, spin-free X2C-1e or spin-orbit X2C-1e one-electron Hamiltonian, and
exact, Cholesky-decomposed or density-fitted Coulomb/exchange.

The equations solved are the Roothaan-Hall / Pople-Nesbet / generalized (spinor) equations

    F C = S C e,     F = h + J[D] - a_x K[D] + V_xc[D],

with D = C_occ C_occ^dagger; a_x = 1 for HF and the exact-exchange fraction of a hybrid functional
(range-separated functionals are refused). The energy is

    E = Tr(h D) + 1/2 Tr(J D) - a_x/2 Tr(K D) + E_xc[rho] + E_nn

(for the restricted case D is the total density and the exchange term is -a_x/4 Tr(K D)). Convergence uses
Pulay's DIIS on the orbital gradient e = F D S - S D F in the orthonormal (Loewdin/canonical) basis.

One-electron Hamiltonians (exact two-component, one-electron variant; Dyall 1997, Kutzelnigg & Liu 2005,
Ilias & Saue 2007): the modified Dirac matrix in a restricted-kinetically-balanced basis
    [[V, T], [T, W/(4c^2) - T]] (A; B) = E [[S, 0], [0, T/(2c^2)]] (A; B)
is diagonalized, X = B A^-1 for the positive-energy solutions, and
    h_X2C = R^dagger (V + T X + X^dagger T + X^dagger (W/(4c^2) - T) X) R,
    R = S^-1/2 (S^-1/2 S~ S^-1/2)^-1/2 S^1/2,  S~ = S + X^dagger T X/(2c^2).
For the spin-free variant W = <p V . p> (scalar); for the spin-orbit variant
W = <(sigma.p) V (sigma.p)> = <p V . p> + i sigma . <p V x p> in the spin-orbital basis.
The two-electron interaction is the bare Coulomb one (no picture-change correction, as in X2C-1e).
Exchange-correlation in the generalized (2c) case is the collinear functional of n and m_z
(PySCF NumInt2C, collinear='col').

All one- and two-electron integrals come from libcint; the exchange-correlation quadrature from PySCF's
numerical integration and libxc. Everything else (Hamiltonian construction, X2C, the SCF equations, DIIS,
energies) is in this file.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import scipy.linalg

from catrina import integrals_lowrank as lowrank

C_LIGHT_PYSCF = None


def _light():
    from pyscf import lib
    return lib.param.LIGHT_SPEED


# ------------------------------------------------------------------------------------------------ X2C
def x2c1e_hcore(t, v, w, s, c, b=None):
    """Exact-decoupling one-electron Hamiltonian from the restricted-kinetic-balance Dirac matrix. b: an extra
    large-small block (e.g. the QED magnetic form-factor term), the small-large block being its adjoint."""
    n = s.shape[0]
    H = np.zeros((2 * n, 2 * n), dtype=np.result_type(t, v, w, b if b is not None else t))
    M = np.zeros_like(H)
    tls = t if b is None else t + b
    H[:n, :n] = v; H[:n, n:] = tls; H[n:, :n] = tls.conj().T; H[n:, n:] = w * (0.25 / c ** 2) - t
    M[:n, :n] = s; M[n:, n:] = t * (0.5 / c ** 2)
    e, a = scipy.linalg.eigh(H, M)
    A, B = a[:n, n:], a[n:, n:]                  # positive-energy (electronic) solutions
    X = np.linalg.solve(A.T, B.T).T
    st = s + X.conj().T @ t @ X * (0.5 / c ** 2)
    R = _rmat(s, st)
    hfw = v + tls @ X + X.conj().T @ tls.conj().T + X.conj().T @ (w * (0.25 / c ** 2) - t) @ X
    return R.conj().T @ hfw @ R, X, R


def _rmat(s, st):
    w, v = np.linalg.eigh(s)
    s12, sm12 = (v * np.sqrt(w)) @ v.conj().T, (v / np.sqrt(w)) @ v.conj().T
    mid = sm12 @ st @ sm12
    w1, v1 = np.linalg.eigh(mid)
    return sm12 @ ((v1 / np.sqrt(w1)) @ v1.conj().T) @ s12


def _sigma_dot(mat4):
    """Spin-orbital matrix of M_0 + i sigma . M (mat4 = [M_x, M_y, M_z, M_0]), alpha block first."""
    n = mat4.shape[-1]
    Mx, My, Mz, M0 = mat4
    out = np.zeros((2 * n, 2 * n), complex)
    out[:n, :n] = M0 + 1j * Mz
    out[n:, n:] = M0 - 1j * Mz
    out[:n, n:] = 1j * (Mx - 1j * My)
    out[n:, :n] = 1j * (Mx + 1j * My)
    return out


def _magnetic(nuclear_model, spin_free=False):
    """Large-small block of the FG magnetic QED term of an explicit nuclear model (None when absent)."""
    if nuclear_model is None or not getattr(nuclear_model, "magnetic", False):
        return None
    return nuclear_model.magnetic_ls(spin_free=spin_free)


def _no_magnetic(nuclear_model, ham):
    if nuclear_model is not None and getattr(nuclear_model, "magnetic", False):
        raise ValueError(f"the Flambaum-Ginges magnetic self-energy term couples the large and small components; it "
                         f"is available with X2C (sfx2c1e, x2c1e, x2c1e-snso) and four-component DHF/DKS, not with "
                         f"{ham}. Use another Hamiltonian, or self-energy without the magnetic term.")


def _nuclear_ops(mol, nuclear_model=None):
    """V = <V_nuc>, W4 = [<p V x p>_x,y,z, <p.V p>] for the nuclear model of ``mol`` or an explicit model
    (catrina.nuclear_qed.NuclearModel: Fermi nucleus, Uehling potential)."""
    if nuclear_model is None:
        return mol.intor_symmetric("int1e_nuc"), None
    V, W4 = nuclear_model.matrices()
    return V, W4


_DECONTRACTED = {}


def _decontracted(mol):
    """(primitive molecule, P) with chi_contracted = chi_primitive @ P; cached per basis/geometry (module-level:
    nothing is attached to the molecule, which PySCF serializes for checkpoints)."""
    import hashlib
    key = hashlib.sha1(mol._atm.tobytes() + mol._bas.tobytes() + mol._env.tobytes()).hexdigest()
    hit = _DECONTRACTED.get(key)
    if hit is None:
        if len(_DECONTRACTED) > 8:
            _DECONTRACTED.clear()
        hit = _DECONTRACTED[key] = mol.decontract_basis(aggregate=True)
    return hit


def one_electron(mol, hamiltonian: str, spin_orbital: bool, nuclear_model=None):
    """Core Hamiltonian in the AO (n) or spin-orbital (2n) basis, and the overlap.

    The relativistic one-electron Hamiltonians (X2C, SFX2C, X2C-SNSO, DKH1/2) are built in the fully
    decontracted (primitive) basis and projected onto the contracted functions, h = P^+ h_prim P, as PySCF's X2C
    (xuncontract) and the other programs do: the decoupling needs the primitive space, and in a contracted basis it
    overbinds heavy atoms by thousands of hartree (PbH4, x2c-SVPall: -24288.7 instead of -20885.2 Eh).
    CATRINA_RELATIVISTIC_CONTRACTED=1 restores the old contracted-basis construction."""
    import os
    ham = hamiltonian.lower()
    # ZORA stays in the contracted basis: it is not a decoupling transformation, and its model potential is
    # built from atomic densities in the basis of the molecule
    if ham not in ("nr", "zora", "zora-so") and os.environ.get("CATRINA_RELATIVISTIC_CONTRACTED", "") != "1":
        pmol, P = _decontracted(mol)
        if P.shape[0] != P.shape[1]:                    # the basis has contractions
            model = nuclear_model
            if nuclear_model is not None:
                if hasattr(nuclear_model, "mol") and hasattr(nuclear_model, "matrices"):
                    import copy
                    model = copy.copy(nuclear_model)
                    model.mol = pmol
                else:
                    model = False
            if model is not False:
                h, _ = _one_electron_basis(pmol, ham, spin_orbital, model)
                PP = scipy.linalg.block_diag(P, P) if h.shape[0] == 2 * P.shape[0] else P
                h = PP.conj().T @ h @ PP
                s = mol.intor_symmetric("int1e_ovlp")
                return h, (scipy.linalg.block_diag(s, s) if h.shape[0] == 2 * s.shape[0] else s)
    return _one_electron_basis(mol, ham, spin_orbital, nuclear_model)


def _one_electron_basis(mol, hamiltonian: str, spin_orbital: bool, nuclear_model=None):
    """one_electron in the basis of ``mol`` as it is (no decontraction)."""
    s = mol.intor_symmetric("int1e_ovlp")
    t = mol.intor_symmetric("int1e_kin")
    v, W4 = _nuclear_ops(mol, nuclear_model)
    c = _light()
    ham = hamiltonian.lower()
    if ham == "nr":
        h = t + v
    elif ham in ("sfx2c1e", "sfx2c"):
        w = mol.intor_symmetric("int1e_pnucp") if W4 is None else W4[3]
        h = x2c1e_hcore(t, v, w, s, c, b=_magnetic(nuclear_model, spin_free=True))[0]
    elif ham in ("zora", "zora-so"):
        _no_magnetic(nuclear_model, ham)
        from catrina.zora_pauli import zora_hcore
        if ham == "zora-so" and not spin_orbital:
            raise ValueError("spin-orbit ZORA needs the generalized (two-component) SCF: method ghf or gks")
        h = zora_hcore(mol, spin_orbit=ham == "zora-so", potential="model", nuclear_model=nuclear_model)
        if ham == "zora-so":
            return h, scipy.linalg.block_diag(s, s)
    elif ham == "x2c1e-snso":
        if not spin_orbital:
            raise ValueError("SNSO-scaled X2C needs the generalized (two-component) SCF: method ghf or gks")
        from catrina.zora_pauli import snso_factors
        T, V, S = (scipy.linalg.block_diag(m, m) for m in (t, v, s))
        W4 = np.array(mol.intor("int1e_spnucsp") if W4 is None else W4, copy=True)
        W4[:3] *= snso_factors(mol)[None]                # spin-orbit components only
        h = x2c1e_hcore(T.astype(complex), V.astype(complex), _sigma_dot(W4), S.astype(complex), c,
                        b=_magnetic(nuclear_model))[0]
        return h, S
    elif ham in ("dkh1", "dkh2", "dkh3", "dkh4", "dkh5"):
        _no_magnetic(nuclear_model, ham)
        from catrina.dkh import dkh_hcore, dkh_arbitrary
        n = int(ham[-1])
        h = dkh_hcore(mol, n, nuclear_model) if n <= 2 else dkh_arbitrary(mol, n, nuclear_model)
    elif ham in ("x2c1e", "x2c"):
        if not spin_orbital:
            raise ValueError("spin-orbit X2C needs the generalized (two-component) SCF: method ghf or gks")
        T, V, S = (scipy.linalg.block_diag(m, m) for m in (t, v, s))
        W = _sigma_dot(mol.intor("int1e_spnucsp") if W4 is None else W4)
        h = x2c1e_hcore(T.astype(complex), V.astype(complex), W, S.astype(complex), c, b=_magnetic(nuclear_model))[0]
        return h, S
    else:
        raise ValueError(f"unknown one-electron Hamiltonian {hamiltonian!r}")
    if spin_orbital:
        return scipy.linalg.block_diag(h, h).astype(complex), scipy.linalg.block_diag(s, s)
    return h, s


def decoupling_spin_orbital(mol, hamiltonian: str, nuclear_model=None, picture_change=True):
    """(X, R) of the X2C decoupling in the spin-orbital basis (2n x 2n), or None for 'nr'.

    With them a two-component solution C2 is lifted to four components (picture change of the density):
    large component C_L = R C2, small component C_S = X R C2, the small-component basis being the RKB
    functions (sigma.p) chi / (2c). For the spin-free variant X and R are spin-diagonal (X (x) 1)."""
    ham = hamiltonian.lower()
    orig = "sfx2c1e" if ham in ("sfx2c1e", "sfx2c") else ham
    if ham == "nr" or (not picture_change and ham in ("dkh1", "dkh2", "dkh3", "dkh4", "dkh5", "zora", "zora-so")):
        return None
    s = mol.intor_symmetric("int1e_ovlp")
    t = mol.intor_symmetric("int1e_kin")
    v, W4 = _nuclear_ops(mol, nuclear_model)
    c = _light()
    if ham in ("zora", "zora-so"):
        # orbital-wise reconstruction: see zora_dm4 (the ZORA orbital is the unnormalized large component, so no
        # single decoupling matrix applies to the density)
        return None
    if ham in ("dkh1", "dkh2", "dkh3", "dkh4", "dkh5"):
        # DKH orbitals lifted to four components with the exact one-electron (spin-free X2C) decoupling of the same
        # nuclear potential: the picture change is complete for the one-electron part, i.e. of higher order than
        # the DKH1/DKH2 Hamiltonian itself (documented as such in the state provenance).
        ham = "sfx2c1e"
    if ham in ("sfx2c1e", "sfx2c"):
        _, X, R = x2c1e_hcore(t, v, mol.intor_symmetric("int1e_pnucp") if W4 is None else W4[3], s, c,
                              b=_magnetic(nuclear_model, spin_free=True) if orig == "sfx2c1e" else None)
        return scipy.linalg.block_diag(X, X).astype(complex), scipy.linalg.block_diag(R, R).astype(complex)
    T, V, S = (scipy.linalg.block_diag(m, m).astype(complex) for m in (t, v, s))
    W4 = np.array(mol.intor("int1e_spnucsp") if W4 is None else W4, copy=True)
    if ham == "x2c1e-snso":
        from catrina.zora_pauli import snso_factors
        W4[:3] *= snso_factors(mol)[None]
    _, X, R = x2c1e_hcore(T, V, _sigma_dot(W4), S, c, b=_magnetic(nuclear_model))
    return X, R


def zora_small_component_map(mol, spin_orbit=True):
    """X with C_S = X C for ZORA orbitals: psi_S = c/(2c^2 - V) sigma.p phi = (K/c) sigma.p phi, K = c^2/(2c^2 - V)
    with the ZORA model potential, projected on the RKB small basis (sigma.p chi)/(2c) (metric T/(2c^2)):
    C_S = T^-1 W_K C,  W_K = <sigma.p chi|K|sigma.p chi>  (X -> 1 in the nonrelativistic limit). Spin-orbital
    (2n x 2n)."""
    from catrina.zora_pauli import zora_w4
    from catrina.engine.density_descriptors import _sigma_dot_grids
    Wz = zora_w4(mol, "model")
    t = mol.intor_symmetric("int1e_kin")
    T2 = scipy.linalg.block_diag(t, t).astype(complex)
    Wk = _sigma_dot_grids(Wz[:, None])[0] if spin_orbit else scipy.linalg.block_diag(Wz[3], Wz[3]).astype(complex)
    return np.linalg.solve(T2, Wk)


def zora_dm4(mol, C_occ_so, occ, X):
    """Common 4c layout of a ZORA state: every occupied orbital phi_k (spin-orbital coefficients) is the
    unnormalized large component; with psi_S = X phi the four-component orbital is normalized orbital by orbital,
    D4 = sum_k n_k [phi_k; X phi_k][phi_k; X phi_k]^+ / (1 + <psi_S,k|psi_S,k>)  (the four-component normalization
    of the ZORA orbitals, cf. scaled ZORA: van Lenthe, Baerends & Snijders, J. Chem. Phys. 101, 9783 (1994))."""
    c = _light()
    s = mol.intor_symmetric("int1e_ovlp")
    t = mol.intor_symmetric("int1e_kin")
    S2 = scipy.linalg.block_diag(s, s)
    SS = scipy.linalg.block_diag(t, t) * (0.5 / c ** 2)
    C = np.asarray(C_occ_so, complex)
    CS = X @ C
    nl = np.real(np.einsum("pk,pq,qk->k", C.conj(), S2, C, optimize=True))
    ns = np.real(np.einsum("pk,pq,qk->k", CS.conj(), SS, CS, optimize=True))
    W = np.vstack([C, CS]) * (np.asarray(occ, float) / (nl + ns)) ** 0.5
    D4 = W @ W.conj().T
    return 0.5 * (D4 + D4.conj().T), {"small_component_weight": (ns / (nl + ns)).tolist()}


def occupied_spin_orbitals(kind, mo_coeff, mo_occ, n):
    """Occupied orbitals as spin-orbital columns (2n) and their occupations (1 each)."""
    C, occ = np.asarray(mo_coeff), np.asarray(mo_occ)
    if kind == "r":
        Co = C[:, occ > 0]
        Z = np.zeros_like(Co)
        cols = np.hstack([np.vstack([Co, Z]), np.vstack([Z, Co])])
        return cols, np.concatenate([occ[occ > 0] / 2, occ[occ > 0] / 2])
    if kind == "u":
        out, w = [], []
        for sgn, (Cs, os_) in enumerate(zip(C, occ)):
            Co = Cs[:, os_ > 0]
            Z = np.zeros_like(Co)
            out.append(np.vstack([Co, Z]) if sgn == 0 else np.vstack([Z, Co]))
            w.append(os_[os_ > 0])
        return np.hstack(out), np.concatenate(w)
    return C[:, occ > 0], occ[occ > 0]


# ------------------------------------------------------------------------------------------------ J/K
def _gpu_jk(te, dms, hermi):
    """J, K on a CUDA GPU through gpu4pyscf (CATRINA_GPU=1; optional, free, Apache-2). The first call is checked
    against the CPU (libcvhf) result for the same densities; any difference above 1e-8 or any error switches the
    GPU off for the rest of the run, and the run report records which path was used. NOT tested by the CATRINA
    authors (no GPU available while it was written): the self-check is what guards the numbers."""
    import os
    if os.environ.get("CATRINA_GPU", "0") != "1" or te.info.get("gpu") == "off":
        return None
    try:
        import cupy
        from gpu4pyscf.scf import jk as gjk
        J, K = gjk.get_jk(te.mol, cupy.asarray(dms), hermi=hermi)
        J, K = cupy.asnumpy(J).reshape(dms.shape), cupy.asnumpy(K).reshape(dms.shape)
        if te.info.get("gpu") != "on":
            from pyscf.scf import hf
            Jc, Kc = hf.get_jk(te.mol, dms, hermi=hermi, vhfopt=te._opt)
            dev = max(float(np.abs(J - np.asarray(Jc).reshape(dms.shape)).max()),
                      float(np.abs(K - np.asarray(Kc).reshape(dms.shape)).max()))
            te.info["gpu_selfcheck_max_dev"] = dev
            if dev > 1e-8:
                te.info["gpu"] = "off"
                return None
            te.info["gpu"] = "on"
        return J, K
    except Exception as exc:
        te.info["gpu"] = "off"
        te.info["gpu_error"] = str(exc)[:200]
        return None


def _atomic_guess(mol):
    """Initial density. CATRINA_SCF_GUESS = minao (default: superposition of atomic minimal-basis densities
    projected on the basis, Almlof) | sap (superposition of atomic potentials, Lehtola, J. Chem. Theory Comput.
    15, 1593 (2019): the core Hamiltonian plus fitted atomic potentials is diagonalized; usually the best guess
    for heavy elements and transition metals) | huckel (parameter-free extended Huckel, Lehtola) | atom
    (spherically averaged atomic HF densities)."""
    import os
    from pyscf.scf import hf
    g = os.environ.get("CATRINA_SCF_GUESS", "minao").strip().lower() or "minao"
    try:
        if g == "sap":
            return hf.init_guess_by_sap(mol, "sapgrasplarge")
        if g == "huckel":
            return hf.init_guess_by_huckel(mol)
        if g == "atom":
            return hf.init_guess_by_atom(mol)
    except Exception:
        pass                                              # an element without SAP/Huckel data: minimal-basis guess
    return hf.init_guess_by_minao(mol)


class TwoElectron:
    """Coulomb and exchange builds: exact (direct libcint), Cholesky ('cd') or density fitting ('df')."""

    def __init__(self, mol, mode="exact", cd_tau=1e-8, auxbasis="auto", out_of_core=False, store_path=None):
        self.mol, self.mode = mol, mode.lower()
        self.info = {"mode": self.mode}
        self.store = None
        if self.mode == "cd":
            self.L, info = lowrank.cholesky_eri(mol, cd_tau)
            self.info.update(info)
        elif self.mode == "df":
            self.L, info = lowrank.density_fitting(mol, auxbasis)
            self.info.update(info)
        elif self.mode == "sgx":
            # seminumerical exchange (chain-of-spheres, COSX; Neese et al. 2009; PySCF SGX): Coulomb by density
            # fitting, exchange with one electron on a grid; pays off for large molecules (> ~50 atoms)
            from pyscf.sgx import SGX
            self._sgx = SGX(mol)
            self._sgx.build()
            self.info.update({"exchange": "seminumerical (SGX/COSX)", "coulomb": "density fitting"})
        elif self.mode != "exact":
            raise ValueError("two-electron mode must be exact, cd, df or sgx")
        self._eri = self._opt = None
        if self.mode == "exact":
            self._setup_exact()
        if out_of_core and self.mode in ("cd", "df"):
            # vectors to an HDF5 store (chunked, checksummed) and contracted chunk by chunk
            import os
            import tempfile
            from catrina.integral_store import IntegralStore
            path = store_path or os.path.join(tempfile.mkdtemp(prefix="catrina_eri_"), f"{self.mode}_vectors.h5")
            IntegralStore.create(path, mol, self.L, "scalar", self.info).close()
            del self.L
            self.store = IntegralStore(path, "r")
            self.store.check(mol)
            self.info["store"] = path

    def _setup_exact(self):
        """Conventional (in-core) or integral-direct exact two-electron integrals, as Gaussian (%Mem, SCF=Conven /
        Direct) and ORCA (SCFMode Conventional / Direct) choose: the 8-fold symmetric AO integrals are computed
        once and kept in memory when they take at most a fraction of the memory budget (CATRINA_MEMORY_MB, else
        40 % of the memory available now); otherwise every Coulomb/exchange build recomputes them (direct SCF)
        with Schwarz screening (libcint/libcvhf, |(ij|kl)| <= sqrt((ij|ij)(kl|kl)), tolerance 1e-13).
        CATRINA_SCF_INCORE=0 forces direct, =1 forces in-core."""
        import os
        mol = self.mol
        n = mol.nao_nr()
        npair = n * (n + 1) // 2
        need_mb = npair * (npair + 1) // 2 * 8 / 2 ** 20
        from catrina.resources import memory_cap_mb
        cap = memory_cap_mb()
        if cap:
            budget = 0.5 * cap
        else:
            try:
                import psutil
                budget = 0.4 * psutil.virtual_memory().available / 2 ** 20
            except Exception:
                budget = 2000.0
        force = os.environ.get("CATRINA_SCF_INCORE", "").strip()
        incore = (force == "1") or (force != "0" and need_mb <= budget)
        self.info.update({"algorithm": "conventional (in-core)" if incore else "integral-direct",
                          "eri_memory_mb": round(need_mb, 1), "memory_budget_mb": round(budget, 1)})
        if incore:
            self._eri = mol.intor("int2e", aosym="s8")
        else:
            from pyscf import scf as _scf
            m = _scf.RHF(mol)
            m.direct_scf_tol = 1e-13
            self._opt = m.init_direct_scf(mol)

    def jk_many(self, dms):
        """J and K of several real AO densities (any symmetry) in ONE pass over the integrals: every integral
        (or every in-core element) is contracted with all densities at once instead of being recomputed for
        each spin block (UHF: 2 densities; GHF: alpha-alpha, beta-beta, alpha-beta, beta-alpha, real and
        imaginary parts)."""
        dms = np.ascontiguousarray(np.asarray(dms, float))
        if self.mode == "exact":
            from pyscf.scf import hf
            if self._eri is None and self._opt is None:
                # released after the SCF and needed again (CPHF/TDDFT/NMR/currents/hessians make tens of builds):
                # the same conventional-or-direct choice with the memory available now
                self._setup_exact()
                self.info["rebuilt_after_release"] = True
            # symmetric densities (RHF, UHF, the real parts of Hermitian blocks) take the hermi=1 kernels: no
            # symmetrization pass and half the contractions (in-core: 3x faster, measured in frequency runs)
            hermi = 1 if all(np.abs(d - d.T).max() < 1e-14 * max(1.0, np.abs(d).max()) for d in dms) else 0
            gj = _gpu_jk(self, dms, hermi) if self._eri is None else None
            if gj is not None:
                J, K = gj
            elif self._eri is not None:
                J, K = hf.dot_eri_dm(self._eri, dms, hermi=hermi)
            else:
                J, K = hf.get_jk(self.mol, dms, hermi=hermi, vhfopt=self._opt)
            return np.asarray(J).reshape(dms.shape), np.asarray(K).reshape(dms.shape)
        if self.mode == "sgx":
            J, K = self._sgx.get_jk(dms, hermi=0)
            return np.asarray(J).reshape(dms.shape), np.asarray(K).reshape(dms.shape)
        out = [self.jk_real(d, hermi=0) for d in dms]
        return np.array([o[0] for o in out]), np.array([o[1] for o in out])

    def jk_real(self, dm, hermi=1):
        """J, K for a real AO density (possibly non-symmetric when hermi=0)."""
        if self.mode in ("exact", "sgx"):
            J, K = self.jk_many(np.asarray(dm)[None])
            return J[0], K[0]
        if self.store is not None:
            return self.store.jk_scalar(dm)
        return lowrank.jk(self.L, dm)

    def release(self):
        """Free the in-core integrals (after the SCF: the memory goes to the correlation that may follow)."""
        if self._eri is not None:
            self._eri = None
            self.info["in_core_released_after_scf"] = True

    def jk_complex_many(self, dms):
        """J, K of several general (complex) AO densities in one pass: real and imaginary parts stacked."""
        dms = [np.asarray(d) for d in dms]
        parts, where = [], []
        for i, d in enumerate(dms):
            parts.append(np.real(d)); where.append((i, 1.0))
            if np.iscomplexobj(d) and np.abs(d.imag).max() > 0:
                parts.append(np.imag(d)); where.append((i, 1j))
        J, K = self.jk_many(parts)
        cplx = any(np.iscomplexobj(d) for d in dms)
        Js = [np.zeros(d.shape, complex if cplx else float) for d in dms]
        Ks = [np.zeros(d.shape, complex if cplx else float) for d in dms]
        for (i, f), j_, k_ in zip(where, J, K):
            Js[i] = Js[i] + f * j_
            Ks[i] = Ks[i] + f * k_
        return Js, Ks

    def jk(self, dm):
        """J, K for a general (complex) AO density, linear in dm."""
        if np.iscomplexobj(dm) and np.abs(dm.imag).max() > 0:
            jr, kr = self.jk_real(np.ascontiguousarray(dm.real), hermi=0)
            ji, ki = self.jk_real(np.ascontiguousarray(dm.imag), hermi=0)
            return jr + 1j * ji, kr + 1j * ki
        return self.jk_real(np.ascontiguousarray(np.real(dm)), hermi=0)

    def k_lr(self, dm, omega):
        """Long-range exchange with the attenuated operator erf(omega r12)/r12 (exact integrals only)."""
        from pyscf.scf import hf
        parts = [np.real(dm)] + ([np.imag(dm)] if np.iscomplexobj(dm) else [])
        out = []
        with self.mol.with_range_coulomb(omega):
            for d in parts:
                out.append(hf.get_jk(self.mol, np.ascontiguousarray(d), hermi=0, with_j=False)[1])
        return out[0] + 1j * out[1] if len(out) == 2 else out[0]

    def kx(self, dm, ax, ax_lr, omega):
        """Exchange-like matrix ax K + ax_lr K_lr and the Coulomb matrix."""
        J, K = self.jk(dm)
        K = ax * K
        if ax_lr:
            K = K + ax_lr * self.k_lr(dm, omega)
        return J, K

    def kx_many(self, dms, ax, ax_lr, omega):
        """kx of several densities with one pass over the integrals."""
        Js, Ks = self.jk_complex_many(dms)
        Ks = [ax * k for k in Ks]
        if ax_lr:
            Ks = [k + ax_lr * self.k_lr(d, omega) for k, d in zip(Ks, dms)]
        return Js, Ks


# ------------------------------------------------------------------------------------------------ DIIS
class _DIIS:
    def __init__(self, n=8):
        self.n, self.F, self.E = n, [], []

    def __call__(self, F, err):
        self.F.append(F); self.E.append(err)
        if len(self.F) > self.n:
            self.F.pop(0); self.E.pop(0)
        m = len(self.F)
        if m < 2:
            return F
        B = -np.ones((m + 1, m + 1), complex); B[m, m] = 0
        for i in range(m):
            for j in range(m):
                B[i, j] = np.vdot(self.E[i], self.E[j])
        rhs = np.zeros(m + 1, complex); rhs[m] = -1
        try:
            c = np.linalg.solve(B, rhs)[:m]
        except np.linalg.LinAlgError:
            return F
        out = sum(ci * Fi for ci, Fi in zip(c, self.F))
        return out.real if not np.iscomplexobj(F) else out


class _ADIIS:
    """ADIIS (Hu & Yang, J. Chem. Phys. 132, 054109 (2010); identical to EDIIS for Hartree-Fock, Garza & Scuseria,
    J. Chem. Phys. 137, 054110 (2012)): Fock matrices are combined with coefficients c_i >= 0, sum c_i = 1, that
    minimize the quadratic (augmented Roothaan-Hall) energy model around the last iterate n,
        f(c) = sum_i c_i Tr[(D_i - D_n) F_n] + 1/2 sum_ij c_i c_j Tr[(D_i - D_n)(F_j - F_n)]
    (traces summed over the spin blocks). Far from convergence it brings the density into the region where
    DIIS works; the hybrid of Garza & Scuseria (as in OpenOrbitalOptimizer, arXiv:2503.23034) uses ADIIS alone
    for a DIIS error >= 1e-1, DIIS alone below 1e-4, and a linear blend of the two Fock matrices in between."""

    def __init__(self, n=8):
        self.n, self.D, self.F = n, [], []

    def push(self, D, F):
        self.D.append(np.array(D, copy=True)); self.F.append(np.array(F, copy=True))
        if len(self.D) > self.n:
            self.D.pop(0); self.F.pop(0)

    def __call__(self):
        m = len(self.F)
        if m < 2:
            return self.F[-1]
        Dn, Fn = self.D[-1], self.F[-1]
        t = np.array([float(np.real(np.vdot(Di - Dn, Fn))) for Di in self.D])
        M = np.array([[float(np.real(np.vdot(Di - Dn, Fj - Fn))) for Fj in self.F] for Di in self.D])
        M = 0.5 * (M + M.T)
        import scipy.optimize

        def f(x):
            w = x * x; sw = w.sum(); c = w / sw
            val = c @ t + 0.5 * c @ M @ c
            gc = t + M @ c
            gx = (2 * x / sw) * (gc - c @ gc)
            return val, gx
        best = None
        for start in (np.ones(m), np.eye(m)[-1] + 0.1):
            r = scipy.optimize.minimize(f, start, jac=True, method="L-BFGS-B")
            if best is None or r.fun < best.fun:
                best = r
        w = best.x ** 2
        c = w / w.sum()
        return sum(ci * Fi for ci, Fi in zip(c, self.F))


# ------------------------------------------------------------------------------------------------ SCF
@dataclass
class SCFResult:
    method: str
    hamiltonian: str
    xc: str | None
    two_electron: dict
    converged: bool
    iterations: int
    e_tot: float
    e_nuc: float
    e_one: float
    e_coul: float
    e_exch: float
    e_xc: float
    mo_energy: np.ndarray
    mo_coeff: np.ndarray
    mo_occ: np.ndarray
    dm: np.ndarray
    s2: float | None = None
    history: list = field(default_factory=list)

    def summary(self):
        return {k: getattr(self, k) for k in ("method", "hamiltonian", "xc", "two_electron", "converged", "iterations",
                                              "e_tot", "e_nuc", "e_one", "e_coul", "e_exch", "e_xc", "s2")}


class NativeSCF:
    """method: rhf, uhf, ghf (HF) or rks, uks, gks (Kohn-Sham with ``xc``)."""

    def __init__(self, mol, method="rhf", hamiltonian="nr", xc=None, two_electron="exact", cd_tau=1e-8,
                 auxbasis="auto", grid_level=3, conv=1e-10, max_iter=200, level_shift=0.0, conv_grad=None, log=None,
                 nuclear_model=None, environment=None):
        self.mol = mol
        self.nuclear_model = nuclear_model
        # density-dependent environment (catrina.solvation.PCMSolvent, frozen-density embedding): a callable
        # P_scalar -> (energy, one-electron matrix n x n) added to the energy and to every spin block of F
        self.environment = environment
        self.e_environment = 0.0
        # fixed two-electron correction of the Fock matrix (amfX2C/eamfX2C picture change, catrina.amfx2c): added
        # to F and counted as a two-electron term in the energy, 1/2 Tr(M D)
        self.fixed_two_electron = None
        self.e_fixed_two_electron = 0.0
        self.method = method.lower()
        if self.method not in ("rhf", "uhf", "ghf", "rks", "uks", "gks"):
            raise ValueError(f"unknown SCF method {method!r}")
        self.kind = {"rhf": "r", "rks": "r", "uhf": "u", "uks": "u", "ghf": "g", "gks": "g"}[self.method]
        # restricted open shell (rhf/rks with 2S != 0): one set of orbitals, nb doubly and na - nb singly occupied.
        # The two-electron part is built as for UHF from the alpha and beta densities of those orbitals and the
        # orbitals come from Roothaan's effective Fock matrix (Guest-Saunders canonicalization, as PySCF's ROHF).
        # Roothaan, Rev. Mod. Phys. 32, 179 (1960), doi:10.1103/RevModPhys.32.179; Guest & Saunders, Mol. Phys. 28,
        # 819 (1974), doi:10.1080/00268977400102171.
        # Before this, rhf/rks silently dropped the unpaired electron (nelectron // 2 doubly occupied orbitals).
        self.rohf = self.kind == "r" and int(mol.spin) != 0
        if self.rohf:
            self.kind = "u"
        self.dft = self.method.endswith("ks")
        if self.dft and not xc:
            raise ValueError("Kohn-Sham methods need an exchange-correlation functional (xc)")
        self.xc = xc if self.dft else None
        self.hamiltonian = hamiltonian.lower()
        self.eri = TwoElectron(mol, two_electron, cd_tau, auxbasis)
        self.conv, self.max_iter, self.level_shift = conv, max_iter, level_shift
        self.conv_grad = conv_grad if conv_grad is not None else max(math.sqrt(conv) * 1e-2, 1e-9)
        self.grid_level = grid_level
        self.log = log or (lambda s: None)
        self.ax, self.omega, self.ax_lr = 1.0, 0.0, 0.0
        self._nlc = False
        if self.dft:
            from pyscf.dft import numint, numint2c, gen_grid
            self.ni = numint2c.NumInt2C() if self.kind == "g" else numint.NumInt()
            if self.kind == "g":
                self.ni.collinear = "col"
            omega, alpha, hyb = self.ni.rsh_and_hybrid_coeff(xc, spin=mol.spin)
            self.ax = float(hyb)
            # range separation: exchange = hyb K + (alpha - hyb) K_lr(omega), K_lr with erf(omega r)/r
            self.omega, self.ax_lr = float(omega), float(alpha - hyb) if omega != 0 else 0.0
            if self.omega != 0 and self.eri.mode != "exact":
                raise NotImplementedError("range-separated functionals need exact two-electron integrals")
            self.grids = gen_grid.Grids(mol)
            self.grids.level = grid_level
            self.grids.build()
            self._nlc = bool(numint.NumInt().libxc.is_nlc(xc))
            if self._nlc:
                self._nlcgrids = gen_grid.Grids(mol)
                self._nlcgrids.level = 1
                self._nlcgrids.build()

    # ---------------------------------------------------------------- building blocks
    def _xc(self, dm):
        if not self.dft:
            return 0.0, 0.0
        mol, ni = self.mol, self.ni
        if self.kind == "r":
            n, exc, v = ni.nr_rks(mol, self.grids, self.xc, dm)
        elif self.kind == "u":
            n, exc, v = ni.nr_uks(mol, self.grids, self.xc, dm)
        else:
            n, exc, v = ni.nr_vxc(mol, self.grids, self.xc, dm)
        self._nelec_grid = n
        if self._nlc:
            # VV10 nonlocal correlation (B97M-V, wB97X-V, wB97M-V): a functional of the total density, on
            # PySCF's nonlocal grid (level 1), as PySCF's RKS/UKS; for spinor states the total density is the sum
            # of the two spin diagonal blocks and the potential goes on both
            from pyscf.dft import numint as _nu
            nao = mol.nao_nr()
            d = np.asarray(dm)
            if self.kind == "r":
                tot = d
            elif self.kind == "u":
                tot = d[0] + d[1]
            else:
                tot = (d[:nao, :nao] + d[nao:, nao:]).real
            tot = 0.5 * (tot + tot.T)
            _n, enlc, vnlc = _nu.NumInt().nr_nlc_vxc(mol, self._nlcgrids, self.xc, tot)
            exc = float(exc) + float(enlc)
            if self.kind == "r":
                v = v + vnlc
            elif self.kind == "u":
                v = v + np.asarray(vnlc)[None]
            else:
                v = np.array(v, copy=True)
                v[:nao, :nao] += vnlc
                v[nao:, nao:] += vnlc
        return float(exc), v

    def _jk(self, dm):
        """J and the scaled exchange (a_x K, plus the long-range part for range-separated hybrids)."""
        return self.eri.kx(dm, self.ax, self.ax_lr, self.omega)

    def _fock(self, h, dm):
        mol = self.mol
        nao = mol.nao_nr()
        if self.kind == "r":
            J, K = self._jk(dm)
            exc, vxc = self._xc(dm)
            F = h + J - 0.5 * K + (vxc if self.dft else 0)
            e1 = float(np.einsum("ij,ji->", h, dm).real)
            ej = 0.5 * float(np.einsum("ij,ji->", J, dm).real)
            ek = -0.25 * float(np.einsum("ij,ji->", K, dm).real)
        elif self.kind == "u":
            (Ja, Jb), (Ka, Kb) = self.eri.kx_many([dm[0], dm[1]], self.ax, self.ax_lr, self.omega)
            exc, vxc = self._xc(dm)
            J = Ja + Jb
            F = np.array([h + J - Ka, h + J - Kb])
            if self.dft:
                F = F + vxc
            e1 = float(np.einsum("ij,ji->", h, dm[0] + dm[1]).real)
            ej = 0.5 * float(np.einsum("ij,ji->", J, dm[0] + dm[1]).real)
            ek = -0.5 * float((np.einsum("ij,ji->", Ka, dm[0]) + np.einsum("ij,ji->", Kb, dm[1])).real)
        else:
            aa, ab, ba, bb = dm[:nao, :nao], dm[:nao, nao:], dm[nao:, :nao], dm[nao:, nao:]
            (Jaa, Jbb, _, _), (Kaa, Kbb, Kab, Kba) = self.eri.kx_many([aa, bb, ab, ba], self.ax, self.ax_lr, self.omega)
            J = Jaa + Jbb
            JK = np.zeros((2 * nao, 2 * nao), complex)
            JK[:nao, :nao] = J - Kaa
            JK[nao:, nao:] = J - Kbb
            JK[:nao, nao:] = -Kab
            JK[nao:, :nao] = -Kba
            exc, vxc = self._xc(dm)
            F = h + JK + (vxc if self.dft else 0)
            e1 = float(np.einsum("ij,ji->", h, dm).real)
            Jfull = scipy.linalg.block_diag(J, J)
            ej = 0.5 * float(np.einsum("ij,ji->", Jfull, dm).real)
            ek = 0.5 * float(np.einsum("ij,ji->", JK - Jfull, dm).real)
            if self.fixed_two_electron is not None:
                F = F + self.fixed_two_electron
                self.e_fixed_two_electron = 0.5 * float(np.einsum("ij,ji->", self.fixed_two_electron, dm).real)
                ek += self.e_fixed_two_electron
        if self.environment is not None:
            if self.kind == "r":
                P = dm
            elif self.kind == "u":
                P = dm[0] + dm[1]
            else:
                P = dm[:nao, :nao] + dm[nao:, nao:]
            e_env, v_env = self.environment(np.real(P))
            if self.kind == "r":
                F = F + v_env
            elif self.kind == "u":
                F = F + v_env[None]
            else:
                F = F + scipy.linalg.block_diag(v_env, v_env)
            self.e_environment = float(e_env)
            exc = exc + e_env                     # reported with the density-functional-like terms
        return F, e1, ej, ek, exc

    def _occupy(self, e, C):
        mol = self.mol
        if self.kind == "r":
            nocc = mol.nelectron // 2
            occ = np.zeros(len(e)); occ[:nocc] = 2.0
            return occ, (C[:, :nocc] * 2.0) @ C[:, :nocc].conj().T
        if self.kind == "u":
            na, nb = mol.nelec
            occ = np.zeros((2, e.shape[1])); occ[0, :na] = 1; occ[1, :nb] = 1
            return occ, np.array([C[0][:, :na] @ C[0][:, :na].conj().T, C[1][:, :nb] @ C[1][:, :nb].conj().T])
        n = mol.nelectron
        occ = np.zeros(len(e)); occ[:n] = 1
        return occ, C[:, :n] @ C[:, :n].conj().T

    def _guess(self, s):
        from pyscf.scf import hf
        mol = self.mol
        d = _atomic_guess(mol) if mol.natm else None
        if self.kind == "r":
            return d
        if self.kind == "u":
            na, nb = mol.nelec
            return np.array([d * na / mol.nelectron, d * nb / mol.nelectron])
        na, nb = mol.nelec
        out = scipy.linalg.block_diag(d * na / mol.nelectron, d * nb / mol.nelectron).astype(complex)
        return out

    def kernel(self, dm0=None):
        """DIIS SCF; if it does not converge, second-order SCF (augmented-Hessian Newton, PySCF newton_ah, as
        PySCF recommends for transition metals, open shells and small gaps) on the same one-electron Hamiltonian,
        two-electron operator and functional, from the last DIIS density, and then the DIIS SCF again from the
        Newton density (a few iterations), so every number comes from CATRINA's own SCF. CATRINA_SOSCF=0 turns
        the rescue off."""
        import os as _os
        try:
            return self._kernel_rescued(dm0)
        finally:
            self.eri.release()               # the in-core integrals go back to the memory budget

    def _kernel_rescued(self, dm0):
        import os as _os
        r = self._kernel_diis(dm0)
        if r.converged or _os.environ.get("CATRINA_SOSCF", "1") == "0" or self.eri.mode not in ("exact", "sgx"):
            return r
        try:
            dm_n, e_n, ok = self._newton_density(np.asarray(getattr(r, "dm_spin", r.dm)))
        except Exception as exc:
            self.log(f"native SCF: second-order SCF not available ({type(exc).__name__}: {exc})")
            return r
        self.log(f"native SCF: DIIS did not converge; second-order (Newton) SCF from its last density: "
                 f"E = {e_n:.12f} (converged: {ok}); DIIS again from that density")
        mi = self.max_iter
        self.max_iter = max(mi, 60)
        try:
            r2 = self._kernel_diis(dm_n)
        finally:
            self.max_iter = mi
        if r2.converged:
            r2.convergence_note = ((r2.convergence_note + "; ") if r2.convergence_note else "") + \
                "converged after a second-order (augmented-Hessian Newton) SCF from the last DIIS density"
            self.result = r2
            return r2
        self.result = r
        return r

    def _newton_density(self, dm):
        """Second-order SCF with PySCF on CATRINA's Hamiltonian (hcore, overlap, exact two-electron operator,
        functional): returns (density, energy, converged)."""
        from pyscf import dft, scf
        mol = self.mol
        so = self.kind == "g"
        h, s = one_electron(mol, self.hamiltonian, so, self.nuclear_model)
        cls = {("r", False): scf.RHF, ("u", False): scf.UHF, ("g", False): scf.GHF,
               ("r", True): dft.RKS, ("u", True): dft.UKS, ("g", True): dft.GKS}[(self.kind, bool(self.dft))]
        if self.rohf:
            cls = dft.ROKS if self.dft else scf.ROHF
        mf = cls(mol)
        if self.dft:
            mf.xc = self.xc
        mf.get_hcore = lambda *a, **k: h
        mf.get_ovlp = lambda *a, **k: s
        if getattr(self.eri, "_eri", None) is not None:
            mf._eri = self.eri._eri
        mf.verbose = 0
        mf.conv_tol = min(1e-9, self.conv)
        mf.max_cycle = 60
        mf = mf.newton()
        mf.kernel(dm0=dm)
        return np.asarray(mf.make_rdm1()), float(mf.e_tot), bool(mf.converged)

    @staticmethod
    def _roothaan(Fa, Fb, Da, Db, s):
        """Roothaan's effective Fock matrix of ROHF (Guest-Saunders): core-core, open-open and virtual-virtual
        blocks of (Fa + Fb)/2, core-open of Fb, open-virtual of Fa, core-virtual of (Fa + Fb)/2."""
        fc = 0.5 * (Fa + Fb)
        n = s.shape[0]
        pc, po, pv = Db @ s, (Da - Db) @ s, np.eye(n) - Da @ s
        f = 0.5 * (pc.conj().T @ fc @ pc + po.conj().T @ fc @ po + pv.conj().T @ fc @ pv)
        f = f + po.conj().T @ Fb @ pc + po.conj().T @ Fa @ pv + pv.conj().T @ fc @ pc
        return f + f.conj().T

    def _occupy_ro(self, e, C):
        na, nb = self.mol.nelec
        occ = np.zeros(len(e)); occ[:nb] = 2.0; occ[nb:na] = 1.0
        return occ, np.array([C[:, :na] @ C[:, :na].conj().T, C[:, :nb] @ C[:, :nb].conj().T])

    def _kernel_diis(self, dm0=None):
        mol = self.mol
        so = self.kind == "g"
        h, s = one_electron(mol, self.hamiltonian, so, self.nuclear_model)
        if self.kind == "g" and self.hamiltonian == "nr":
            h = h.astype(complex)
        # orthonormal basis (canonical orthogonalization; linear dependencies removed)
        w, U = np.linalg.eigh(s)
        lindep = float(getattr(self, "lindep", 1e-10) or 1e-10)
        keep = w > lindep
        X = U[:, keep] / np.sqrt(w[keep])
        if (~keep).any():
            self.log(f"native SCF: {int((~keep).sum())} near-linear dependencies removed (overlap eigenvalues < "
                     f"{lindep:.0e}); {int(keep.sum())} of {len(w)} functions kept")
        dm = self._guess(s) if dm0 is None else dm0
        diis = _DIIS()                           # one extrapolation for all spin blocks (common coefficients)
        import os as _os
        accel = _os.environ.get("CATRINA_SCF_ACCELERATOR", "diis").lower()   # adiis+diis: opt-in (see the report)
        adiis = _ADIIS() if accel.startswith("adiis") or accel.startswith("ediis") else None
        e_old, history, conv = None, [], False
        enuc = float(mol.energy_nuc())
        import time as _time
        dm_prev, t_it = None, _time.perf_counter()
        for it in range(1, self.max_iter + 1):
            F, e1, ej, ek, exc = self._fock(h, dm)
            etot = e1 + ej + ek + exc + enuc
            Fs = F if self.kind == "u" else [F]
            Ds = dm if self.kind == "u" else [dm]
            if self.rohf:
                Fs, Ds = [self._roothaan(F[0], F[1], dm[0], dm[1], s)], [dm[0] + dm[1]]
            errs = [X.conj().T @ (Fk @ Dk @ s - s @ Dk @ Fk) @ X for Fk, Dk in zip(Fs, Ds)]
            gnorm = max(float(np.abs(e_).max()) for e_ in errs)
            newF = list(diis(np.array(Fs), np.array(errs))) if it > 1 else list(Fs)
            if adiis is not None:
                adiis.push(np.array(Ds), np.array(Fs))
                if it > 1 and gnorm > 1e-4:
                    Fa = list(adiis())
                    if gnorm >= 1e-1:
                        newF = Fa
                    else:                                   # Garza-Scuseria blend between 1e-1 and 1e-4
                        wd = (math.log10(1e-1) - math.log10(gnorm)) / 3.0
                        newF = [wd * fd + (1 - wd) * fa for fd, fa in zip(newF, Fa)]
            de = None if e_old is None else etot - e_old
            rms_g = max(float(np.sqrt(np.mean(np.abs(e_) ** 2))) for e_ in errs)
            dP = None if dm_prev is None else float(np.sqrt(np.mean(np.abs(np.asarray(dm) - np.asarray(dm_prev)) ** 2)))
            dm_prev = np.array(dm, copy=True)
            t_now = _time.perf_counter()
            history.append({"iteration": it, "energy": etot, "dE": de, "max_gradient": gnorm, "rms_gradient": rms_g,
                            "rms_density_change": dP, "diis_vectors": len(diis.F), "seconds": t_now - t_it,
                            "e_one": e1, "e_coulomb": ej, "e_exchange": ek, "e_xc": exc})
            self.log(f"native SCF {self.method}/{self.hamiltonian} it {it:3d}  E = {etot:.12f}  dE = "
                     f"{(de if de is not None else 0):+.2e}  |g| = {gnorm:.2e}  rms(g) = {rms_g:.2e}  "
                     f"rms(dP) = {(dP if dP is not None else 0):.2e}  DIIS {len(diis.F)}  {t_now - t_it:.2f} s")
            self.log(f"      E(1e) = {e1:.10f}  E(J) = {ej:.10f}  E(K) = {ek:.10f}  E(XC) = {exc:.10f}")
            t_it = t_now
            if de is not None and abs(de) < self.conv and gnorm < self.conv_grad:
                conv = True
                break
            # numerical floor: with a nearly linearly dependent basis (decontracted heavy-atom sets: smallest overlap
            # eigenvalue ~1e-8) the commutator FDS - SDF in the orthonormal basis cannot go below ~1e-5..1e-4 although
            # the energy and the density are fixed. Accept that point, and say so, instead of iterating to max_iter.
            if it >= 12 and gnorm >= self.conv_grad and dP is not None and dP < 1e-7:
                last = history[-6:]
                # stagnation of the gradient: either it stays within a factor 3 over the last 6 iterations, or it
                # oscillates (DIIS noise of a nearly dependent basis, e.g. 3e-7 .. 5e-6 for Sb primitives) and the
                # best of the last 8 iterations is no better than half the best before them, while energy and
                # density have been fixed for 4 iterations (before: 80 more iterations were spent at the floor)
                g_all = [x["max_gradient"] for x in history]
                steady = max(x["max_gradient"] for x in last) < 3.0 * min(x["max_gradient"] for x in last)
                stalled = (len(g_all) > 16 and min(g_all[-8:]) > 0.5 * min(g_all[:-8])
                           and all(x.get("rms_density_change") is not None and x["rms_density_change"] < 1e-7
                                   for x in history[-4:])
                           and all(x["dE"] is not None and abs(x["dE"]) < self.conv for x in history[-4:]))
                if (all(x["dE"] is not None and abs(x["dE"]) < self.conv for x in last[-3:])
                        and (steady or stalled)
                        and min(x["max_gradient"] for x in last) < 1e-3):
                    conv = True
                    self.convergence_note = (
                        f"converged at the numerical floor of the basis: energy and density fixed (|dE| < {self.conv:.0e}, "
                        f"rms(dP) = {dP:.1e}) while max|FDS-SDF| stays at {gnorm:.1e} (> {self.conv_grad:.0e}); smallest "
                        f"overlap eigenvalue {float(w.min()):.1e} (near linear dependence)")
                    self.log("native SCF: " + self.convergence_note)
                    break
            e_old = etot
            es, Cs = [], []
            for Fk in newF:
                Fo = X.conj().T @ Fk @ X
                if self.level_shift:
                    Do = X.conj().T @ s @ (Ds[len(es)] if self.kind == "u" or self.rohf else dm) @ s @ X
                    Fo = Fo - self.level_shift * Do / (2.0 if self.kind == "r" else 1.0)
                e, c = np.linalg.eigh(Fo)
                es.append(e); Cs.append(X @ c)
            if self.rohf:
                occ, dm = self._occupy_ro(es[0], Cs[0])
            elif self.kind == "u":
                occ, dm = self._occupy(np.array(es), np.array(Cs))
            else:
                occ, dm = self._occupy(es[0], Cs[0])
        # final orbitals from the final Fock matrix (no DIIS extrapolation)
        F, e1, ej, ek, exc = self._fock(h, dm)
        Fs = F if self.kind == "u" else [F]
        if self.rohf:
            Fs = [self._roothaan(F[0], F[1], dm[0], dm[1], s)]
        es, Cs = [], []
        for Fk in Fs:
            e, c = np.linalg.eigh(X.conj().T @ Fk @ X)
            es.append(e); Cs.append(X @ c)
        if self.kind == "u" and not self.rohf:
            mo_e, mo_c = np.array(es), np.array(Cs)
        else:
            mo_e, mo_c = es[0], Cs[0]
        if self.rohf:
            # the density stays that of the converged alpha/beta pair (the diagonalization of the final effective
            # Fock matrix only canonicalizes within the core, open and virtual spaces)
            occ, dm_c = self._occupy_ro(mo_e, mo_c)
            dm_spin = np.asarray(dm_c)
            dm_out = dm_spin[0] + dm_spin[1]
        else:
            occ, _ = self._occupy(mo_e, mo_c)
            dm_out = dm
        res = SCFResult(self.method, self.hamiltonian, self.xc, dict(self.eri.info), conv, len(history),
                        e1 + ej + ek + exc + enuc, enuc, e1, ej, ek, exc, mo_e, mo_c, occ, dm_out, history=history)
        if self.rohf:
            sz = 0.5 * int(self.mol.spin)
            res.s2 = sz * (sz + 1)                     # a restricted open-shell determinant is a spin eigenfunction
            res.dm_spin = dm_spin
            res.restricted_open_shell = True
            self.result = res
            res.convergence_note = getattr(self, "convergence_note", "")
            return res
        res.s2 = self._spin_square(res, s)
        res.convergence_note = getattr(self, "convergence_note", "")
        self.result = res
        return res

    def _spin_square(self, res, s):
        mol = self.mol
        if self.kind == "r":
            return 0.0
        if self.kind == "u":
            na, nb = mol.nelec
            ca, cb = res.mo_coeff[0][:, :na], res.mo_coeff[1][:, :nb]
            ov = ca.conj().T @ s @ cb
            sz = 0.5 * (na - nb)
            return float(sz * (sz + 1) + nb - np.sum(np.abs(ov) ** 2))
        nao = mol.nao_nr()
        n = mol.nelectron
        c = res.mo_coeff[:, :n]
        S1 = s[:nao, :nao]
        ca, cb = c[:nao], c[nao:]
        saa = ca.conj().T @ S1 @ ca; sbb = cb.conj().T @ S1 @ cb; sab = ca.conj().T @ S1 @ cb; sba = sab.conj().T
        na, nb = np.trace(saa), np.trace(sbb)
        # <S^2> = <Sx^2 + Sy^2> + <Sz^2> of a single determinant of general spin orbitals
        ssxy = 0.5 * (na + nb) + np.trace(sba) * np.trace(sab) - np.einsum("ij,ji->", sba, sab)
        d = saa - sbb
        ssz = 0.25 * (na + nb) + 0.25 * (na - nb) ** 2 - 0.25 * np.einsum("ij,ji->", d, d)
        return float((ssxy + ssz).real)


def run(mol, **kw):
    return NativeSCF(mol, **kw).kernel()
