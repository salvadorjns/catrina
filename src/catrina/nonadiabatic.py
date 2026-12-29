"""Nonadiabatic dynamics on ab initio potentials and couplings.

The electronic structure: full CI (PySCF, spin-adapted singlets of one spatial symmetry) along the bond of a
diatomic. The nonadiabatic coupling d_12(R) = <psi_1 | d psi_2 / dR> comes from finite differences of the
overlaps of the CI states at R and R +- h, including the overlap of the moving orbitals and atomic basis
(Hammes-Schiffer & Tully, J. Chem. Phys. 101, 4657 (1994)); the states' phases are aligned along the grid.
For two states the curves define a strictly diabatic representation through the mixing angle
theta(R) = -int_R^inf d_12 dR' (Baer, Chem. Phys. Lett. 35, 112 (1975)), equal to the adiabatic one at large R,
in which the exact nuclear wave packet is propagated (split operator, catrina.qdynamics); fewest-switches surface
hopping and Ehrenfest run on the same adiabatic energies and couplings. Agreement of FSSH with the exact
branching on the same ab initio curves is the check; the diabatic matrix must give back the input d_12."""
from __future__ import annotations

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.integrate import cumulative_trapezoid

AMU = 1822.888486209


def _fci_states(symbols, R, basis, nroots, wfnsym):
    from pyscf import fci, gto, scf
    mol = gto.M(atom=f"{symbols[0]} 0 0 0; {symbols[1]} 0 0 {R}", unit="Bohr", basis=basis, verbose=0,
                symmetry=True)
    mf = scf.RHF(mol)
    mf.conv_tol = 1e-12
    mf.kernel()
    ci = fci.FCI(mf)
    ci.wfnsym = wfnsym
    ci.nroots = nroots
    ci.conv_tol = 1e-12
    ci = fci.addons.fix_spin_(ci, ss=0)
    e, c = ci.kernel()
    return mol, mf.mo_coeff, np.asarray(e), [np.asarray(x) for x in c]


def _overlap(mol_a, C_a, ca, mol_b, C_b, cb):
    from pyscf import fci, gto
    S = gto.intor_cross("int1e_ovlp", mol_a, mol_b)
    s = C_a.T @ S @ C_b
    norb = C_a.shape[1]
    nelec = mol_a.nelec
    return fci.addons.overlap(ca, cb, norb, nelec, s)


def ab_initio_curves(symbols, basis="6-31g", R=None, wfnsym="A1", h=2e-3, log=None):
    """Two lowest singlet states of one symmetry: E_1(R), E_2(R) and d_12(R) on a grid (bohr, Eh)."""
    log = log or (lambda s: None)
    R = np.linspace(2.0, 16.0, 57) if R is None else np.asarray(R, float)
    E, D = [], []
    ref = None
    for r in R:
        m0, C0, e0, c0 = _fci_states(symbols, r, basis, 2, wfnsym)
        if ref is not None:                                   # phases continuous along the grid
            for k in range(2):
                if _overlap(ref[0], ref[1], ref[2][k], m0, C0, c0[k]) < 0:
                    c0[k] = -c0[k]
        mp, Cp, _, cp = _fci_states(symbols, r + h, basis, 2, wfnsym)
        mm, Cm, _, cm = _fci_states(symbols, r - h, basis, 2, wfnsym)
        for cs, mo, mx in ((cp, Cp, mp), (cm, Cm, mm)):
            for k in range(2):
                if _overlap(m0, C0, c0[k], mx, mo, cs[k]) < 0:
                    cs[k] = -cs[k]
        d12 = (_overlap(m0, C0, c0[0], mp, Cp, cp[1]) - _overlap(m0, C0, c0[0], mm, Cm, cm[1])) / (2 * h)
        E.append(e0)
        D.append(d12)
        ref = (m0, C0, c0)
        log(f"  R = {r:6.3f}  E1 = {e0[0]:.8f}  E2 = {e0[1]:.8f}  d12 = {d12:+.5f}")
    return R, np.array(E), np.array(D)


class CurveModel:
    """Diabatic 2x2 model V(x), dV(x) built from adiabatic ab initio curves and their coupling."""

    def __init__(self, R, E, d12, pad_to=None):
        R, E, d12 = np.asarray(R, float), np.asarray(E, float), np.asarray(d12, float)
        if pad_to and pad_to > R[-1]:                 # asymptotic region: the last values, no coupling
            extra = np.arange(R[-1] + 1.0, pad_to + 1.0, 1.0)
            R = np.r_[R, extra]
            E = np.vstack([E, np.repeat(E[-1:], len(extra), 0)])
            d12 = np.r_[d12, np.zeros(len(extra))]
        self.R = R
        self.E1 = CubicSpline(R, E[:, 0])
        self.E2 = CubicSpline(R, E[:, 1])
        self.d = CubicSpline(R, d12)
        self.d12_input = d12
        th = -cumulative_trapezoid(d12[::-1], R[::-1], initial=0.0)[::-1]   # theta(R) = -int_R^Rmax d12
        self.theta = CubicSpline(R, th)

    def _U(self, x):
        t = self.theta(x)
        c, s = np.cos(t), np.sin(t)
        return c, s

    def V(self, x):
        c, s = self._U(x)
        e1, e2 = self.E1(x), self.E2(x)
        v11 = c * c * e1 + s * s * e2
        v22 = s * s * e1 + c * c * e2
        v12 = c * s * (e1 - e2)
        return np.array([[v11, v12], [v12, v22]])

    def dV(self, x, h=1e-4):
        return (self.V(x + h) - self.V(x - h)) / (2 * h)


def branching(model, mass, x0, k0, x_split, x_lo, x_hi, start_state=0, sigma=None, N=8192, t_end=None,
              ntraj=400, seed=1, dt_fssh=None, edc=False):
    """Exact (split operator, diabatic) and FSSH/Ehrenfest final populations of the adiabatic states for a packet
    starting on adiabatic state ``start_state`` at x0 with momentum k0. Both are the same observable: what lies
    beyond x_split at t_end. FSSH/Ehrenfest entries give the lower-state fraction of that transmitted part
    (compare with exact[0]/(exact[0]+exact[1])) and the transmitted fraction."""
    from catrina import qdynamics as Q
    sigma = sigma or 0.25
    x = np.linspace(x_lo, x_hi, N, endpoint=False)
    dx = x[1] - x[0]
    kg = 2 * np.pi * np.fft.fftfreq(N, dx)
    v = model.V(x)
    lam = np.zeros((2, N))
    Ug = np.zeros((N, 2, 2))
    for i in range(N):
        w, u = np.linalg.eigh(v[:, :, i])
        lam[:, i], Ug[i] = w, u
    vel = k0 / mass
    t_end = t_end or 1.6 * (x_hi - x0) / vel
    dt = 0.05 * mass / max(k0, 1.0) * (dx * 10)
    nsteps = int(t_end / dt) + 1
    dt = t_end / nsteps
    wx, Ux = np.linalg.eigh(model.V(np.array(x0)))
    g = (2 * np.pi * sigma ** 2) ** -0.25 * np.exp(-(x - x0) ** 2 / (4 * sigma ** 2) + 1j * k0 * x)
    psi = np.array([Ux[0, start_state] * g, Ux[1, start_state] * g])
    ph = np.exp(-0.5j * dt * lam)
    kin = np.exp(-0.5j * dt * kg ** 2 / mass)
    edge = 0.08 * (x_hi - x_lo)
    absorb = np.ones(N)
    hi = x > x_hi - edge
    absorb[hi] = np.exp(-((x[hi] - (x_hi - edge)) / edge) ** 2 * dt * 0.0)

    def half_v(p):
        q = np.einsum("nji,jn->in", Ug, p)
        return np.einsum("nij,jn->in", Ug, ph * q)
    for _ in range(nsteps):
        psi = half_v(psi)
        psi = np.fft.ifft(kin * np.fft.fft(psi, axis=1), axis=1)
        psi = half_v(psi)
    mask = x > x_split
    exact = {}
    for st in (0, 1):
        comp = Ug[:, 0, st] * psi[0] + Ug[:, 1, st] * psi[1]          # local adiabatic projection
        exact[st] = float(np.sum(np.abs(comp[mask]) ** 2) * dx)
    exact["norm"] = float(np.sum(np.abs(psi) ** 2) * dx)
    # surface hopping on the same model
    out = {"exact": exact}
    rng = np.random.default_rng(seed)
    runs = [("fssh", False, None), ("ehrenfest", True, None)] + ([("fssh_edc", False, "edc")] if edc else [])
    for name, eh, dec in runs:
        pops = np.zeros(2)
        n = ntraj if not eh else max(ntraj // 4, 20)
        rng = np.random.default_rng(seed)
        for _ in range(n):
            xx = rng.normal(x0, sigma)
            p = rng.normal(k0, 1 / (2 * sigma))
            r, xf = Q.surface_hop_1d(model.V, model.dV, xx, p, mass, start_state, x_lo, x_hi, rng,
                                     dt=dt_fssh or 0.5, ehrenfest=eh, decoherence=dec, t_max=t_end, return_x=True)
            if xf > x_split:                                          # same observable as the wave packet
                pops += r
        f0 = pops[0] / max(pops.sum(), 1e-300)
        out[name] = {0: f0, 1: 1 - f0, "transmitted": float(pops.sum() / n),
                     "stderr": float(np.sqrt(f0 * (1 - f0) / max(pops.sum(), 1)))}
    return out


# ================================================================ multidimensional surface hopping
class LVC2D:
    """Two-state, two-mode model of a conical intersection (linear vibronic coupling): tuning mode x and
    coupling mode y, V11 = k/2 (x + a)^2 + k/2 y^2, V22 = k/2 (x - a)^2 + k/2 y^2, V12 = lam y; the intersection
    is at the origin. Used to validate fssh_nd against exact grid dynamics (exact_2d)."""

    def __init__(self, k=0.2, a=0.5, lam=0.02, mass=2000.0):
        self.k, self.a, self.lam, self.mass = k, a, lam, mass

    def diabatic(self, x, y):
        k, a = self.k, self.a
        v11 = 0.5 * k * (x + a) ** 2 + 0.5 * k * y ** 2
        v22 = 0.5 * k * (x - a) ** 2 + 0.5 * k * y ** 2
        return v11, v22, self.lam * y + 0 * x

    def __call__(self, R):
        """Adiabatic energies, gradients (2, 2) and coupling vector d01 (2,) at R = (x, y)."""
        x, y = R
        k, a, lam = self.k, self.a, self.lam
        v11, v22, v12 = self.diabatic(x, y)
        Vm = np.array([[v11, v12], [v12, v22]])
        dV = np.array([[[k * (x + a), 0.0], [0.0, k * (x - a)]], [[k * y, lam], [lam, k * y]]])   # (coord, 2, 2)
        w, U = np.linalg.eigh(Vm)
        G = np.einsum("ia,cij,jb->cab", U, dV, U)
        grads = np.array([G[:, 0, 0], G[:, 1, 1]])
        d01 = G[:, 0, 1] / (w[1] - w[0])
        return w, grads, d01, U


def exact_2d(model, R0, P0, sigma, state=1, t_end=1500.0, dt=0.5, n=160, box=((-3.0, 3.0), (-2.5, 2.5)),
             t_out=None):
    """Exact split-operator dynamics of a Gaussian packet that starts on adiabatic state ``state``; returns
    times and the adiabatic population of ``state`` (local adiabatic projection)."""
    xs = np.linspace(box[0][0], box[0][1], n, endpoint=False)
    ys = np.linspace(box[1][0], box[1][1], n, endpoint=False)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    dxy = (xs[1] - xs[0]) * (ys[1] - ys[0])
    kx = 2 * np.pi * np.fft.fftfreq(n, xs[1] - xs[0])
    ky = 2 * np.pi * np.fft.fftfreq(n, ys[1] - ys[0])
    KX, KY = np.meshgrid(kx, ky, indexing="ij")
    v11, v22, v12 = model.diabatic(X, Y)
    Vg = np.stack([np.stack([v11, v12], -1), np.stack([v12, v22], -1)], -2)
    lam, U = np.linalg.eigh(Vg)
    g = np.exp(-(X - R0[0]) ** 2 / (4 * sigma[0] ** 2) - (Y - R0[1]) ** 2 / (4 * sigma[1] ** 2)
               + 1j * (P0[0] * X + P0[1] * Y))
    g /= np.sqrt(np.sum(np.abs(g) ** 2) * dxy)
    psi = U[..., :, state] * g[..., None]                       # diabatic components (n, n, 2)
    ph = np.exp(-0.5j * dt * lam)
    kin = np.exp(-0.5j * dt * (KX ** 2 + KY ** 2) / model.mass)

    def half_v(p):
        q = np.einsum("xyji,xyj->xyi", U, p)
        return np.einsum("xyij,xyj->xyi", U, ph * q)
    nsteps = int(round(t_end / dt))
    every = max(1, int(round((t_out or 10.0) / dt)))
    T, Pop = [0.0], [1.0]
    for it in range(1, nsteps + 1):
        psi = half_v(psi)
        psi = np.fft.ifft2(kin[..., None] * np.fft.fft2(psi, axes=(0, 1)), axes=(0, 1))
        psi = half_v(psi)
        if it % every == 0:
            a = np.einsum("xyj,xyj->xy", U[..., :, state], psi)
            T.append(it * dt)
            Pop.append(float(np.sum(np.abs(a) ** 2) * dxy))
    return np.array(T), np.array(Pop)


def fssh_nd(driver, R, P, masses, state, dt, nsteps, rng, decoherence=None, edc_c=0.1, nstates=2):
    """Fewest-switches surface hopping in any number of nuclear coordinates (Tully 1990; Hammes-Schiffer &
    Tully 1994 for rescaling along the coupling vector). driver(R) -> (energies, gradients (nstates, ndim),
    d01 (ndim,), _). Velocity Verlet for the nuclei, RK4 for the amplitudes with v.d, hops with momentum
    rescaled along d (frustrated hops keep the momentum), optional EDC decoherence. Coupling-vector sign is
    kept continuous along the trajectory. Returns the active state and total energy per step."""
    R, P, m = np.array(R, float), np.array(P, float), np.asarray(masses, float)
    c = np.zeros(nstates, complex)
    c[state] = 1.0
    s = state
    w, G, d, _ = driver(R)
    d_prev = d.copy()
    states, etot = [s], [float(P @ (P / m) / 2 + w[s])]
    for _ in range(nsteps):
        v = P / m
        P = P - 0.5 * dt * G[s]
        R = R + dt * P / m
        w_n, G_n, d_n, _ = driver(R)
        if np.dot(d_n, d_prev) < 0:
            d_n = -d_n
        P = P - 0.5 * dt * G_n[s]
        vd0, vd1 = float(v @ d), float((P / m) @ d_n)
        e0m, e1m = w - w.mean(), w_n - w_n.mean()

        def rhs(cc, f):
            e = (1 - f) * e0m + f * e1m
            vd = (1 - f) * vd0 + f * vd1
            Hm = np.array([[e[0], -1j * vd], [1j * vd, e[1]]])
            return -1j * Hm @ cc
        nsub = 4
        h = dt / nsub
        for j in range(nsub):
            f0 = j / nsub
            k1 = rhs(c, f0); k2 = rhs(c + h / 2 * k1, f0 + 0.5 / nsub)
            k3 = rhs(c + h / 2 * k2, f0 + 0.5 / nsub); k4 = rhs(c + h * k3, f0 + 1.0 / nsub)
            c = c + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        w, G, d, d_prev = w_n, G_n, d_n, d_n
        o = 1 - s
        vd = float((P / m) @ d)
        d_os = -vd if o == 1 else vd                                   # v.d_{os}, d_10 = -d_01
        b = -2 * np.real(np.conj(c[o]) * c[s] * d_os)                   # = -d|c_s|^2/dt from the o <- s flux
        if rng.random() < max(0.0, dt * b / max(abs(c[s]) ** 2, 1e-14)):
            u = d / np.linalg.norm(d)
            A_ = float(u @ (u / m)) / 2
            B_ = float(u @ (P / m))
            disc = B_ * B_ - 4 * A_ * (w[o] - w[s])
            if disc >= 0:
                gam = (B_ - np.sign(B_) * np.sqrt(disc)) / (2 * A_)
                P = P - gam * u
                s = o
        if decoherence == "edc":
            ek = float(P @ (P / m)) / 2
            tau = (1.0 + edc_c / max(ek, 1e-12)) / max(abs(w[o] - w[s]), 1e-12)
            c[o] *= np.exp(-dt / tau)
            if abs(c[s]) > 1e-14:
                c[s] *= np.sqrt(max(1 - abs(c[o]) ** 2, 0.0)) / abs(c[s])
        states.append(s)
        etot.append(float(P @ (P / m) / 2 + w[s]))
    return np.array(states), np.array(etot)


def lvc_benchmark(ntraj=400, t_end=1500.0, dt=0.5, seed=3, decoherence=None, model=None):
    """Upper-state population through the LVC2D intersection: exact vs FSSH (Wigner sampling of the
    ground vibrational state displaced to the diabatic minimum x = -a on the upper surface)."""
    M = model or LVC2D()
    om = np.sqrt(M.k / M.mass)
    sig = np.full(2, np.sqrt(1 / (2 * M.mass * om)))
    R0, P0 = np.array([-M.a, 0.0]), np.zeros(2)
    T, Pex = exact_2d(M, R0, P0, sig, 1, t_end=t_end, dt=dt)
    rng = np.random.default_rng(seed)
    nsteps = int(round(t_end / dt))
    pop = np.zeros(nsteps + 1)
    drift = []
    for _ in range(ntraj):
        R = rng.normal(R0, sig)
        P = rng.normal(P0, 1 / (2 * sig))
        st, et = fssh_nd(M, R, P, np.full(2, M.mass), 1, dt, nsteps, rng, decoherence=decoherence)
        pop += (st == 1)
        drift.append(np.max(np.abs(et - et[0])))
    pop /= ntraj
    tf = np.arange(nsteps + 1) * dt
    return {"t": T, "exact": Pex, "fssh": np.interp(T, tf, pop), "max_energy_drift": float(np.max(drift)),
            "stderr": float(np.sqrt(0.25 / ntraj))}


class SACASSCFDriver:
    """On-the-fly electronic structure for fssh_nd: two-state SA-CASSCF energies, analytic gradients and the
    analytic derivative coupling of PySCF (pyscf.nac.sacasscf; Galvan, Delcey, Pedersen, Aquilante & Lindh,
    J. Chem. Theory Comput. 12, 3636 (2016) for the method). Coordinates are mass-unweighted Cartesians in bohr
    (flattened). The MOs of the previous geometry seed the next SA-CASSCF. check_nac() compares the analytic
    coupling with finite-difference CI overlaps <Psi_0(R)|Psi_1(R + h e)>/h."""

    def __init__(self, symbols, basis, ncas, nelecas, R0, charge=0):
        self.symbols, self.basis, self.ncas, self.nelecas, self.charge = symbols, basis, ncas, nelecas, charge
        self.mo = None
        self.calls = 0
        self(np.asarray(R0, float))

    def _mol(self, R):
        from pyscf import gto
        X = np.asarray(R, float).reshape(-1, 3)
        return gto.M(atom=[[s, x] for s, x in zip(self.symbols, X)], unit="Bohr", basis=self.basis,
                     charge=self.charge, verbose=0)

    def _casscf(self, R):
        from pyscf import mcscf, scf
        mol = self._mol(R)
        mf = scf.RHF(mol)
        mf.conv_tol = 1e-10
        mf.kernel()
        mc = mcscf.CASSCF(mf, self.ncas, self.nelecas)
        mc.fix_spin_(ss=0)                                    # otherwise the second root can be a triplet
        mc = mc.state_average_([0.5, 0.5])
        mc.conv_tol = 1e-11
        mc.conv_tol_grad = 1e-6
        mo = mf.mo_coeff if self.mo is None else mcscf.project_init_guess(mc, self.mo)
        mc.kernel(mo)
        if not mc.converged:
            raise RuntimeError("SA-CASSCF did not converge")
        self.mo = mc.mo_coeff
        return mol, mc

    def __call__(self, R):
        mol, mc = self._casscf(R)
        self.calls += 1
        w = np.asarray(mc.e_states, float)
        gr = mc.nuc_grad_method()
        G = np.array([gr.kernel(state=k).ravel() for k in (0, 1)])
        d = mc.nac_method().kernel(state=(0, 1), use_etfs=False, mult_ediff=False).ravel()
        self.last = (mol, mc)
        return w, G, d, None

    def ci_overlap(self, mol_a, mc_a, mol_b, mc_b):
        from pyscf import fci, gto
        S = gto.intor_cross("int1e_ovlp", mol_a, mol_b)
        nc = mc_a.ncore
        Ca, Cb = mc_a.mo_coeff[:, nc:nc + self.ncas], mc_b.mo_coeff[:, nc:nc + self.ncas]
        s = Ca.T @ S @ Cb
        return np.array([[fci.addons.overlap(mc_a.ci[i], mc_b.ci[j], self.ncas, mc_a.nelecas, s)
                          for j in (0, 1)] for i in (0, 1)])

    def check_nac(self, R, coords=None, h=1e-3):
        """(analytic d01 components, finite-difference ones) for the chosen Cartesian components."""
        R = np.asarray(R, float)
        w, G, d, _ = self(R)
        mol0, mc0 = self.last
        mo_keep = self.mo
        out = []
        for c in (coords if coords is not None else range(len(R))):
            vals = []
            for sgn in (1, -1):
                Rp = R.copy()
                Rp[c] += sgn * h
                self.mo = mo_keep
                molp, mcp = self._casscf(Rp)
                O = self.ci_overlap(mol0, mc0, molp, mcp)
                O[:, 1] *= np.sign(O[1, 1])                              # phase of Psi_1(R+h) as Psi_1(R)
                vals.append(O[0, 1])
            out.append((d[c], (vals[0] - vals[1]) / (2 * h)))
        self.mo = mo_keep
        return np.array(out)
