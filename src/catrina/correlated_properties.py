"""Orbital-relaxed correlated properties for CATRINA's own SCF states (NR, DKH, X2C, ZORA two-component and
spin-free; Fermi/Uehling nuclei; embedding), from CATRINA's own spinor MP2 and CCSD.

Correlated energies: generalized spin orbitals of a GHF state (any of the own two-component Hamiltonians), MO
integrals from the scalar Cholesky vectors (catrina.integrals_lowrank, spin-free Coulomb operator), MP2 or the
own spinor CCSD (catrina.engine.ccsd).

Relaxed first-order properties: for a perturbation lambda O added to the Hamiltonian, the fully relaxed
(orbital-response, Z-vector) property is dE/dlambda. For the electric field it is computed by central differences
of the correlated energy with the field inside the one-electron Hamiltonian (before any relativistic
decoupling), i.e. the relaxed density contracted with the dipole operator, without approximations beyond the
finite-difference error O(h^2). The unrelaxed CCSD dipole (Lambda 1-RDM) is available for comparison.
"""
from __future__ import annotations

import numpy as np

from catrina import integrals_lowrank as lr


def _ghf(mol, hamiltonian="nr", pert=None, conv=1e-11):
    from catrina.scf_native import NativeSCF
    s = NativeSCF(mol, "ghf", hamiltonian, conv=conv, nuclear_model=pert)
    r = s.kernel()
    if not r.converged:
        raise RuntimeError("GHF did not converge")
    return s, r


def correlated_energy(mol, method="ccsd", hamiltonian="nr", pert=None, nfrozen=0, tau=1e-10, conv=1e-11,
                      return_solver=False):
    """E(GHF) + correlation (method mp2 or ccsd); nfrozen lowest spin orbitals frozen."""
    from catrina.engine.ccsd import CCSD
    from catrina.scf_native import one_electron
    s, r = _ghf(mol, hamiltonian, pert, conv)
    C = np.asarray(r.mo_coeff)
    nel = mol.nelectron
    h_so, _ = one_electron(mol, hamiltonian, True, pert)
    L, _ = lr.cholesky_eri(mol, tau)
    Cf, Ca = C[:, :nfrozen], C[:, nfrozen:]
    # frozen-core one-electron operator and energy
    n = mol.nao_nr()
    Dc = Cf @ Cf.conj().T
    from catrina.scf_native import TwoElectron
    te = TwoElectron(mol, "exact")
    if nfrozen:
        Jaa, Kaa = te.jk(Dc[:n, :n]); Jbb, Kbb = te.jk(Dc[n:, n:]); _, Kab = te.jk(Dc[:n, n:]); _, Kba = te.jk(Dc[n:, :n])
        G = np.zeros((2 * n, 2 * n), complex)
        G[:n, :n] = Jaa + Jbb - Kaa; G[n:, n:] = Jaa + Jbb - Kbb; G[:n, n:] = -Kab; G[n:, :n] = -Kba
    else:
        G = np.zeros((2 * n, 2 * n), complex)
    ecore = float(mol.energy_nuc() + np.real(np.trace((h_so + 0.5 * G) @ Dc)))
    h = Ca.conj().T @ (h_so + G) @ Ca
    eri = lr.spinor_mo_eri(L, Ca)
    nocc = nel - nfrozen
    if method == "mp2":
        from catrina.engine.ccsd import antisym, fock
        V = antisym(eri); f = fock(h, V, nocc)
        e = np.real(np.diag(f)); o, v = slice(0, nocc), slice(nocc, None)
        D = e[o, None, None, None] + e[None, o, None, None] - e[None, None, v, None] - e[None, None, None, v]
        e2 = 0.25 * np.sum(np.abs(V[o, o, v, v]) ** 2 / D)
        etot = float(r.e_tot + np.real(e2))
        return (etot, None) if return_solver else etot
    cc = CCSD(h, eri, nocc, ecore, log=lambda x: None)
    cc.kernel(conv=1e-11)
    etot = float(r.e_tot + cc.e_corr)
    return (etot, (cc, Ca, s, r)) if return_solver else etot


def relaxed_dipole(mol, method="ccsd", hamiltonian="nr", h=1e-3, nfrozen=0):
    from catrina.perturbations import PerturbedNucleus
    mu = np.zeros(3)
    for k in range(3):
        F = np.zeros(3); F[k] = h
        ep = correlated_energy(mol, method, hamiltonian, PerturbedNucleus(mol, field=F), nfrozen)
        em = correlated_energy(mol, method, hamiltonian, PerturbedNucleus(mol, field=-F), nfrozen)
        # E includes the electronic part only; the nuclear dipole is added analytically
        mu[k] = -(ep - em) / (2 * h)
    return mu + mol.atom_charges() @ mol.atom_coords()


def unrelaxed_ccsd_dipole(mol, hamiltonian="nr", nfrozen=0):
    """Dipole from the unrelaxed (Lambda) CCSD 1-RDM in the GHF spin-orbital basis (no orbital response)."""
    e, (cc, Ca, s, r) = correlated_energy(mol, "ccsd", hamiltonian, None, nfrozen, return_solver=True)
    cc.solve_lambda()
    dm1, _ = cc.make_rdms()
    dm1 = 0.5 * (dm1 + dm1.conj().T)
    n = mol.nao_nr()
    C = np.asarray(r.mo_coeff)
    Cf = C[:, :nfrozen]
    D = Ca @ dm1.T @ Ca.conj().T + Cf @ Cf.conj().T            # dm1[p,q] = <q^+ p>
    rr = mol.intor("int1e_r")
    el = np.array([np.real(np.trace(D[:n, :n] @ rr[k]) + np.trace(D[n:, n:] @ rr[k])) for k in range(3)])
    return mol.atom_charges() @ mol.atom_coords() - el


def eom_ccsd_spectrum(mol, nroots=5, hamiltonian="nr", nfrozen=0, pert=None, log=print, picture_change=True):
    """EOM-EE-CCSD excitation energies (Eh), oscillator strengths (length gauge) and biorthogonality
    diagnostics for a GHF reference with any own two-component Hamiltonian (spin-orbit coupling included for
    x2c1e/zora-so, so singlet-triplet intensities appear). Transition moments: catrina.engine.eom_properties.
    The dipole operator is transformed to the two-component picture (picture_change=True, X2C/sfX2C/DKH:
    r_2c = R^+(r_LL + X^+ r_SS X)R, catrina.properties.picture_changed_dipole_operator); ZORA and NR use r."""
    from catrina.engine.ccsd import eom_ee
    from catrina.engine.eom_properties import EOMTransitions
    e, (cc, Ca, s, r) = correlated_energy(mol, "ccsd", hamiltonian, pert, nfrozen, return_solver=True)
    w, rv, _ = eom_ee(cc, nroots=nroots, log=log)
    T = EOMTransitions(cc, w, rv, log=log)
    from catrina.properties import picture_changed_dipole_operator
    R2 = picture_changed_dipole_operator(mol, hamiltonian, pert) if picture_change else None
    if R2 is None:
        n = mol.nao_nr()
        rr = mol.intor("int1e_r")
        R2 = np.zeros((3, 2 * n, 2 * n))
        R2[:, :n, :n] = rr
        R2[:, n:, n:] = rr
    mu = np.einsum("pi,xpq,qj->xij", Ca.conj(), R2, Ca, optimize=True)
    f, _ = T.oscillator_strengths(mu)
    return {"e_ccsd": e, "omega": np.asarray(w), "f": f, "diagnostics": T.biorthogonality(), "solver": T,
            "dipole_picture_change": bool(picture_change and hamiltonian not in ("nr", "zora", "zora-so"))}


def relaxed_ccsd_gradient_analytic(mol, operators, hamiltonian="nr", conv=1e-11, log=lambda s: None):
    """Analytic orbital-relaxed first-order CCSD properties by the Z-vector method (Handy & Schaefer 1984),
    for one-electron perturbations h -> h + lambda_k O_k (operators: list of 2n x 2n spin-orbital AO matrices).

    With the CC Lagrangian L(kappa, lambda) (amplitudes and Lambda stationary) and the HF stationarity
    g(kappa, lambda) = dE_HF/dkappa = 0, the total derivative is
        dE/dlambda = dL/dlambda - z . dg/dlambda,     H_HF z = dL/dkappa,
    with kappa the occupied-virtual rotations (real and imaginary parts; CCSD is invariant to occupied-occupied
    and virtual-virtual rotations) and H_HF the HF orbital Hessian. All partial derivatives are exact
    automatic derivatives (JAX) of the energy expressions in the rotated spinor basis
    C(kappa) = C0 (1 + kappa + kappa^2/2). Returns dE/dlambda_k (k over the operators) and the Lagrange
    multipliers z. Valid for the GHF reference of any own two-component Hamiltonian (spin-free Coulomb
    operator); no frozen core."""
    from catrina.engine.ccsd import _jax, antisym, residuals, energy, fock, reference_energy
    from catrina.scf_native import one_electron
    jax, jnp = _jax()
    e, (cc, Ca, s, r) = correlated_energy(mol, "ccsd", hamiltonian, None, 0, conv=conv, return_solver=True)
    cc.solve_lambda()
    n = mol.nao_nr()
    h_so, _ = one_electron(mol, hamiltonian, True, None)
    eri = mol.intor("int2e")
    g = np.zeros((2 * n,) * 4)
    for a in (slice(0, n), slice(n, 2 * n)):
        for b in (slice(0, n), slice(n, 2 * n)):
            g[a, a, b, b] = eri
    C0 = jnp.asarray(Ca)
    G = jnp.asarray(g)
    no, nmo = cc.nocc, cc.nmo
    nv = nmo - no
    t1, t2, l1, l2 = (jnp.asarray(x) for x in (cc.t1, cc.t2, cc.l1, cc.l2))
    ops = [jnp.asarray(o, dtype=complex) for o in operators]

    def rot(x):
        xr, xi = x[:nv * no].reshape(nv, no), x[nv * no:].reshape(nv, no)
        kvo = xr + 1j * xi
        K = jnp.zeros((nmo, nmo), complex)
        K = K.at[no:, :no].set(kvo).at[:no, no:].set(-kvo.conj().T)
        return C0 @ (jnp.eye(nmo) + K + 0.5 * K @ K)

    def mo_ints(x, lam):
        C = rot(x)
        hh = jnp.asarray(h_so) + sum(l * o for l, o in zip(lam, ops))
        hm = C.conj().T @ hh @ C
        em = jnp.einsum("pqrs,pi,qj,rk,sl->ijkl", G, C.conj(), C, C.conj(), C, optimize=True)
        return hm, antisym(em, jnp)

    def E_hf(x, lam):
        hm, V = mo_ints(x, lam)
        return jnp.real(reference_energy(hm, V, no, jnp))

    def L(x, lam):
        hm, V = mo_ints(x, lam)
        f = fock(hm, V, no, jnp)
        R1, R2 = residuals(t1, t2, f, V, no, jnp)
        return jnp.real(reference_energy(hm, V, no, jnp) + energy(t1, t2, f, V, no, jnp)
                        + jnp.sum(l1 * R1) + 0.25 * jnp.sum(l2 * R2))

    x0 = jnp.zeros(2 * nv * no)
    lam0 = jnp.zeros(len(ops))
    gx = jax.grad(E_hf, 0)
    if float(jnp.max(jnp.abs(gx(x0, lam0)))) > 1e-5:
        raise RuntimeError("reference is not HF-stationary")
    dLdx = np.asarray(jax.grad(L, 0)(x0, lam0))
    # HF orbital Hessian-vector products (forward-over-reverse), conjugate gradients (H is positive definite
    # at a stable HF minimum); memory stays at one integral transformation per product
    hvp = jax.jit(lambda v: jax.jvp(lambda y: gx(y, lam0), (x0,), (v,))[1])
    from scipy.sparse.linalg import LinearOperator, cg
    N = dLdx.size
    Hop = LinearOperator((N, N), matvec=lambda v: np.asarray(hvp(jnp.asarray(v))), dtype=float)
    z, info = cg(Hop, dLdx, rtol=1e-12, atol=0.0, maxiter=500)
    if info != 0:
        raise RuntimeError(f"Z-vector equations did not converge (cg info {info})")
    dLdl = np.asarray(jax.grad(L, 1)(x0, lam0))
    zg = np.asarray(jax.grad(lambda lam: jnp.dot(jnp.asarray(z), gx(x0, lam)))(lam0))
    log(f"Z-vector: {N} orbital parameters, |z| = {np.linalg.norm(z):.3e}")
    return dLdl - zg, z


def relaxed_dipole_analytic(mol, hamiltonian="nr", conv=1e-11):
    """Orbital-relaxed CCSD dipole moment (au) from the analytic Z-vector gradient (electrons: -r)."""
    n = mol.nao_nr()
    rr = mol.intor("int1e_r")
    ops = []
    for k in range(3):
        O = np.zeros((2 * n, 2 * n))
        O[:n, :n] = rr[k]; O[n:, n:] = rr[k]
        ops.append(O)
    dE, _ = relaxed_ccsd_gradient_analytic(mol, ops, hamiltonian, conv)
    return mol.atom_charges() @ mol.atom_coords() - dE
