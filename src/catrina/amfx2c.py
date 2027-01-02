"""Two-component X2C with atomic mean-field two-electron picture-change corrections: amfX2C and eamfX2C
(Knecht, Repisky, Jensen & Saue, J. Chem. Phys. 157, 114106 (2022)).

X2C-1e decouples only the one-electron Dirac matrix and keeps the untransformed Coulomb interaction, so the
two-electron scalar and spin-orbit picture-change effects (the screening of the nuclear spin-orbit term by the
electrons, among others) are missing: p and d spin-orbit splittings come out too large and the total energy is off by
tens of millihartree already for argon. The atomic mean-field models add the missing part as a fixed correction of the
two-component Fock matrix, built once from four-component atomic densities:

    Delta F = U^+ G^4c[D^4c] U  -  G^2c[D^2c],      D^2c = R^-1 D^4c_LL R^-+,
    U^+ G U = R^+ (G_LL + G_LS X + X^+ G_SL + X^+ G_SS X) R,

G being the Coulomb-minus-exchange matrix of the four-component (Dirac-Coulomb) or two-component (untransformed)
interaction. eamfX2C: D^4c is the superposition of the four-component atomic densities in the molecular basis and
X, R are the molecular X2C-1e matrices (one four-component Fock build of the molecule). amfX2C: each atom's
correction is built in the atom with its own X and R and placed in its diagonal block (no molecular four-component
integrals at all). The two-component SCF then uses h^X2C + Delta F; since Delta F stands for a two-electron term, the
energy counts it once: E = E_2c[D] - 1/2 Tr(Delta F D).

Atomic densities: average-of-configuration four-component DHF of each element (the partly filled degenerate shell
occupied fractionally), Dirac-Coulomb, in the decontracted basis of the molecule.

Checks (tests): argon and krypton atoms reproduce the four-component DHF occupied spinor energies to 2e-5 / 4e-4 Eh
(X2C-1e: 4e-2 / 0.33 Eh) and the total energy to 7e-5 / 2e-3 Eh (X2C-1e: 5e-2 / 0.48 Eh); molecules against the
four-component DHF of CATRINA."""
from __future__ import annotations

import numpy as np
import scipy.linalg as la


_CONTRACTED = {}          # id(decontracted molecule) -> the contracted molecule it was made from


def _c():
    from pyscf import lib
    return lib.param.LIGHT_SPEED


def decontracted(mol):
    """The molecule in its fully decontracted basis (the X2C decoupling needs the primitive space)."""
    from pyscf.x2c import x2c as X
    pmol, _ = X.X2C(mol).get_xmol(mol)
    return pmol


def x2c_matrices(mol):
    """X, R and the X2C-1e Hamiltonian in PySCF's j-adapted spinor basis (small-component basis sigma.p chi / 2c)."""
    c = _c()
    n2c = mol.nao_2c()
    s = mol.intor("int1e_ovlp_spinor")
    t = mol.intor("int1e_spsp_spinor") * .5
    v = mol.intor("int1e_nuc_spinor")
    w = mol.intor("int1e_spnucsp_spinor")
    z = np.zeros_like(s)
    h4 = np.block([[v, t], [t, w * (.25 / c ** 2) - t]])
    m4 = np.block([[s, z], [z, t * (.5 / c ** 2)]])
    e, C = la.eigh(h4, m4)
    cl, cs = C[:n2c, n2c:], C[n2c:, n2c:]
    X = np.linalg.solve(cl.T, cs.T).T
    st = s + X.conj().T @ (t * (.5 / c ** 2)) @ X
    sh = la.sqrtm(s)
    shi = np.linalg.inv(sh)
    R = shi @ la.inv(la.sqrtm(shi @ st @ shi)) @ sh
    hx = R.conj().T @ (v + t @ X + X.conj().T @ t + X.conj().T @ (w * (.25 / c ** 2) - t) @ X) @ R
    return X, R, 0.5 * (hx + hx.conj().T)


def cache_dir():
    """Folder of the persistent atomic four-component densities (CATRINA_CACHE, else ~/.cache/catrina/amfx2c)."""
    import os
    from pathlib import Path
    root = os.environ.get("CATRINA_CACHE") or os.path.join(os.path.expanduser("~"), ".cache", "catrina")
    d = Path(root) / "amfx2c"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _cache_key(a):
    import hashlib
    h = hashlib.sha256()
    h.update(repr((a._bas[:, :6].tolist(), np.round(a._env[20:], 12).tolist(), _c(), 1)).encode())
    return h.hexdigest()[:24]


def atomic_dhf(symbol, basis, decontract=False, conv_tol=1e-10, use_cache=True):
    """Average-of-configuration four-component DHF of a neutral atom (Dirac-Coulomb, point nucleus).
    The density is kept on disk (cache_dir(), keyed by the basis as libcint sees it and the speed of light):
    an element is computed once per basis, not once per molecule (the Au atom in the decontracted x2c-SVPall basis
    takes longer than the whole two-component SCF of a gold molecule). Returns (atom, mf); with a cache hit mf is
    a light object with make_rdm1()."""
    from pyscf import gto, scf
    from pyscf.data import elements
    Z = elements.charge(symbol)
    a = gto.M(atom=f"{symbol} 0 0 0", basis={symbol: basis} if not isinstance(basis, str) else basis,
              spin=Z % 2, verbose=0)
    if decontract:
        a = decontracted(a)
    path = None
    if use_cache:
        try:
            path = cache_dir() / f"{symbol}_{_cache_key(a)}.npz"
            if path.exists():
                dm = np.load(path)["dm"]

                class _Cached:
                    def make_rdm1(self):
                        return dm
                return a, _Cached()
        except OSError:
            path = None
    a_, mf = _atomic_dhf_run(a, conv_tol)
    if path is not None:
        try:
            np.savez_compressed(str(path) + ".tmp.npz", dm=mf.make_rdm1())
            import os
            os.replace(str(path) + ".tmp.npz", path)
        except OSError:
            pass
    return a_, mf


def _use_df(mol):
    """Density-fitted Dirac-Coulomb J/K for large four-component problems (the heavy atoms of amfX2C: the
    decontracted Au atom took longer than 15 minutes exact), unless CATRINA_AMF_EXACT=1."""
    import os
    return os.environ.get("CATRINA_AMF_EXACT", "0") != "1" and \
        mol.nao_2c() > int(os.environ.get("CATRINA_AMF_DF_MIN", "150"))


def _jk4c(mol, D4):
    from pyscf.scf import dhf
    if _use_df(mol):
        from pyscf import df
        from catrina.scf_dirac import SpinFreeDF4C, sfdf4c_jk, _ScratchFull
        try:
            o = SpinFreeDF4C(mol, df.make_auxbasis(mol))
            try:
                return sfdf4c_jk(o, D4, hermi=1)
            finally:
                o.close()
        except _ScratchFull:
            pass                                   # neither memory nor disk: exact integral-direct below
    return dhf.get_jk_coulomb(mol, D4)


def _atomic_dhf_run(a, conv_tol):
    """Average-of-configuration atomic DHF on CATRINA's four-component engine (catrina.scf_dirac.DiracSCF):
    canonical orthogonalization and the no-pair aufbau by index, which a decontracted heavy-element basis needs
    (PySCF's DHF, generalized eigensolver and energy threshold for the positronic states, stalled far from the
    solution for Kr and Au in decontracted x2c-SVPall: -2264 instead of -2788 Eh for Kr), and density-fitted
    J/K (df4c_jk) for large atoms."""
    from catrina.scf_dirac import DiracSCF
    mf = DiracSCF(a, conv=max(conv_tol, 1e-10), conv_grad=1e-6, max_iter=150,
                  two_electron="df" if _use_df(a) else "exact", auxbasis="auto")
    mf.average_of_configuration = True
    mf.kernel()
    mf.make_rdm1 = lambda *args, **kw: mf.dm
    return a, mf


def _atom_blocks(mol):
    loc = mol.ao_loc_2c()
    out = []
    for ia in range(mol.natm):
        sh = [i for i in range(mol.nbas) if mol.bas_atom(i) == ia]
        out.append((loc[sh[0]], loc[sh[-1] + 1]))
    return out


def _atom_basis(mol, ia):
    """(basis, decontract) of atom ia: from the contracted molecule the decontracted one was made from."""
    src = _CONTRACTED.get(id(mol))
    if src is not None:
        return src._basis[src.atom_symbol(ia)], True
    return mol._basis[mol.atom_symbol(ia)], False


def superposition(mol, cache=None):
    """Four-component density of the molecule as the block-diagonal superposition of atomic DHF densities."""
    n2c = mol.nao_2c()
    D = np.zeros((2 * n2c, 2 * n2c), complex)
    cache = {} if cache is None else cache
    for ia, (p0, p1) in enumerate(_atom_blocks(mol)):
        sym = mol.atom_pure_symbol(ia)
        if sym not in cache:
            a, mfa = atomic_dhf(sym, *_atom_basis(mol, ia))
            cache[sym] = (a.nao_2c(), mfa.make_rdm1(), mfa)
        na, Da = cache[sym][:2]
        if p1 - p0 != na:
            raise ValueError(f"atom {sym}: basis of the atom and of the molecule differ")
        for om, oa in ((0, 0), (n2c, na)):
            for qm, qa in ((0, 0), (n2c, na)):
                D[om + p0:om + p1, qm + p0:qm + p1] = Da[oa:oa + na, qa:qa + na]
    return D, cache


def correction(mol, D4, X, R):
    """Delta F = U^+ G^4c[D4] U - G^2c[R^-1 D4_LL R^-+] (spinor basis)."""
    from pyscf.x2c import x2c as XX
    n2c = mol.nao_2c()
    vj, vk = _jk4c(mol, D4)
    G = vj - vk
    Xh = X.conj().T
    F42 = R.conj().T @ (G[:n2c, :n2c] + G[:n2c, n2c:] @ X + Xh @ G[n2c:, :n2c] + Xh @ G[n2c:, n2c:] @ X) @ R
    Ri = np.linalg.inv(R)
    D2 = Ri @ D4[:n2c, :n2c] @ Ri.conj().T
    j2, k2 = XX.UHF(mol).get_jk(mol, D2)
    dF = F42 - (j2 - k2)
    return 0.5 * (dF + dF.conj().T)


def build(mol, variant="eamf", log=None):
    """(h_X2C + Delta F, Delta F, info) for the (decontracted) molecule mol. variant: 'eamf', 'amf' or 'x2c1e'."""
    X, R, hx = x2c_matrices(mol)
    if variant == "x2c1e":
        return hx, np.zeros_like(hx), {"variant": "X2C-1e"}
    cache = {}
    if variant == "eamf":
        D4, cache = superposition(mol, cache)
        dF = correction(mol, D4, X, R)
    elif variant == "amf":
        n2c = mol.nao_2c()
        dF = np.zeros((n2c, n2c), complex)
        for ia, (p0, p1) in enumerate(_atom_blocks(mol)):
            sym = mol.atom_pure_symbol(ia)
            if sym not in cache:
                a, mfa = atomic_dhf(sym, *_atom_basis(mol, ia))
                Xa, Ra, _ = x2c_matrices(a)
                cache[sym] = correction(a, mfa.make_rdm1(), Xa, Ra)
            dF[p0:p1, p0:p1] = cache[sym]
    else:
        raise ValueError("variant: eamf, amf or x2c1e")
    if log:
        log(f"{variant}X2C: picture-change correction from {len(cache)} atomic four-component DHF densities, "
            f"|Delta F|max = {np.abs(dF).max():.3e} Eh")
    return hx + dF, dF, {"variant": f"{variant}X2C"}


def scf(mol, variant="eamf", conv_tol=1e-10, decontract=True, log=None):
    """Two-component SCF (PySCF X2C UHF in the spinor basis, Kramers-unrestricted) with the corrected core
    Hamiltonian. Returns dict(e_tot, mo_energy, mf, mol, delta_f)."""
    from pyscf.x2c import x2c as XX
    m = decontracted(mol) if decontract else mol
    if decontract:
        _CONTRACTED[id(m)] = mol
    h, dF, info = build(m, variant, log)
    mf = XX.UHF(m)
    mf.conv_tol = conv_tol
    mf.verbose = 0
    mf.get_hcore = lambda *a, **k: h
    mf.kernel()
    e = float(mf.e_tot - 0.5 * np.einsum("ij,ji->", dF, mf.make_rdm1()).real)
    return {"e_tot": e, "mo_energy": np.asarray(mf.mo_energy), "converged": bool(mf.converged), "mf": mf,
            "mol": m, "delta_f": dF, **info}


def correlate(mol, methods=("mp2",), variant="eamf", nfrozen=0, log=None):
    """Spinor MP2 / CISD / CCSD / CCSD(T) (catrina.engine.correlated.single_reference) on the amfX2C/eamfX2C
    Hamiltonian: h = h^X2C + Delta F in the SCF spinors, untransformed Coulomb integrals. The total energy is the
    corrected SCF energy (Delta F counted once) plus the correlation energy. nfrozen: frozen core spinors."""
    from catrina.engine.correlated import SpinorHamiltonian, single_reference
    r = scf(mol, variant, log=log)
    m, mf = r["mol"], r["mf"]
    C = np.asarray(mf.mo_coeff)
    order = np.argsort(mf.mo_energy)
    C = C[:, order]
    h = C.conj().T @ (mf.get_hcore()) @ C
    eri_ao = m.intor("int2e_spinor")
    eri = np.einsum("pi,qj,pqrs,rk,sl->ijkl", C.conj(), C, eri_ao, C.conj(), C, optimize=True)
    H = SpinorHamiltonian(h, eri, m.nelectron, ecore=m.energy_nuc())
    out = {"variant": r["variant"], "e_scf": r["e_tot"], "e_reference_uncorrected": H.reference_energy()}
    alias = {"mp2": "gmp2", "cisd": "gcisd", "ccsd": "gccsd", "ccsd(t)": "gccsd_t"}
    for meth in methods:
        res = single_reference(alias.get(meth, meth), H, nfrozen, log=log or (lambda *a: None))
        out[meth] = {"e_corr": float(res["e_corr"]), "e_tot": float(r["e_tot"] + res["e_corr"])}
    return out


def spin_orbital_correction(mol, variant="eamf", log=None):
    """Delta F in CATRINA's spin-orbital layout (all alpha AOs, then all beta) of the contracted molecule: built
    in the decontracted basis that CATRINA's X2C-1e uses (scf_native._decontracted), transformed from PySCF's
    j-adapted spinors with the unitary sph2spinor matrix and projected onto the contracted functions."""
    import scipy.linalg
    from catrina.scf_native import _decontracted
    if mol.cart:
        raise ValueError("amfX2C: spherical basis functions only")
    pmol, P = _decontracted(mol)
    if P.shape[0] != P.shape[1]:
        _CONTRACTED[id(pmol)] = mol
    _, dF, info = build(pmol, variant, log)
    ca, cb = pmol.sph2spinor_coeff()
    U = np.vstack([ca, cb])
    dso = U @ dF @ U.conj().T
    PP = scipy.linalg.block_diag(P, P)
    out = PP.conj().T @ dso @ PP
    return 0.5 * (out + out.conj().T)
