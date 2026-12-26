"""Chemical-bond analysis of diatomic molecules from any CATRINA state (NR, scalar or spin-orbit X2C, DKH, ZORA
with picture change, four-component Dirac with Gaunt/Breit and QED potentials), in the common 4c layout.

What it computes, at one geometry (one point of a dissociation curve):

* the bond critical point (BCP) of rho between the two nuclei, located by Newton iterations on grad rho = 0 with
  the analytic gradient and a finite-difference Hessian, and its descriptors: rho, the Laplacian, the Hessian
  eigenvalues lambda1 <= lambda2 < 0 < lambda3, the ellipticity lambda1/lambda2 - 1, G (Lagrangian kinetic energy
  density over all four components), K = G - lap/4, V = lap/4 - 2G (local virial theorem), H = G + V, |V|/G,
  G/rho, H/rho (Cremer & Kraka; Espinosa), the ELF and the large/small-component densities;
* the orbital (spinor) decomposition of rho_BCP and of the delocalization index by symmetry class
  (sigma, pi, delta, phi; gerade/ungerade): how many electrons each kind of bond contributes;
* for homonuclear dimers, the exact QTAIM partition (the zero-flux surface is the mid-plane by symmetry):
  atomic populations N(A), localization LI(A) and delocalization DI(A,B) indices integrated on a prolate-spheroidal
  grid in which the mid-plane is the coordinate surface eta = 0 (no fuzzy weights, no step error);
  DI(A,B) = 2 sum_ij sqrt(n_i n_j) Re[S_ij(A) S_ji(B)], LI(A) = sum_ij sqrt(n_i n_j) |S_ij(A)|^2 (exact for a
  single determinant; Fulton/Muller form for natural spinors with fractional occupations);
* the effective bond order of Roos, Borin & Gagliardi (Angew. Chem. Int. Ed. 46, 1469 (2007)),
  EBO = 1/2 sum_k n_k b_k, b_k = +1 for bonding (sigma_g, pi_u, delta_g, phi_u) and -1 for antibonding orbitals,
  with the formal (MO) bond order as its single-determinant value;
* maps in the plane that contains the bond: rho, the Laplacian, ELF, H, saved as NPZ and drawn as PNG.
"""
from __future__ import annotations

import math

import numpy as np

BOHR_A = 0.529177210903
LAMBDA = {0: "sigma", 1: "pi", 2: "delta", 3: "phi", 4: "gamma"}


# ------------------------------------------------------------------------------------------------ orbitals
def occupied_orbitals_4c(mol, ctx, args):
    """Occupied orbitals of the state as columns of the common 4c layout, with occupations and energies.
    ctx: catrina-scf context ('result'/'scf' for CATRINA's own SCF, 'dirac' for four-component)."""
    import scipy.linalg
    from catrina.scf_native import occupied_spin_orbitals, decoupling_spin_orbital
    n = mol.nao_nr()
    d = ctx.get("dirac")
    if d is not None:
        from pyscf.symm import sph
        ca, cb = sph.sph2spinor_coeff(mol)
        U = np.vstack([ca, cb]).astype(complex)
        T = scipy.linalg.block_diag(U, U)
        nneg = int(d.n_negative_energy)
        nocc = int(mol.nelectron)
        C = np.asarray(d.mo_coeff)[:, nneg:nneg + nocc]
        return T @ C, np.ones(nocc), np.asarray(d.mo_energy)[nneg:nneg + nocc]
    r = ctx["result"]
    s = ctx.get("scf")
    kind = getattr(s, "kind", None) or {"rhf": "r", "rks": "r", "uhf": "u", "uks": "u"}.get(args.method, "g")
    Cso, occ = occupied_spin_orbitals(kind, r.mo_coeff, r.mo_occ, n)
    eps = np.asarray(r.mo_energy)
    mo_occ = np.asarray(r.mo_occ)
    if kind == "r":
        e = np.concatenate([eps[mo_occ > 0], eps[mo_occ > 0]])
    elif kind == "u":
        e = np.concatenate([eps[0][mo_occ[0] > 0], eps[1][mo_occ[1] > 0]])
    else:
        e = eps[mo_occ > 0]
    W = decoupling_spin_orbital(mol, args.hamiltonian, ctx.get("nuclear_model"))
    if W is None:
        C4 = np.vstack([Cso, np.zeros_like(Cso)])
    else:
        X, R = W
        C4 = np.vstack([R @ Cso, X @ R @ Cso])
    # normalize in the 4c metric (the picture change keeps the norm to round-off)
    from catrina.electronic_state import overlap4
    S4 = overlap4(mol)
    nrm = np.real(np.einsum("pk,pq,qk->k", C4.conj(), S4, C4, optimize=True))
    return C4 / np.sqrt(nrm), np.asarray(occ, float), e


def orbital_values(mol, C4, P, deriv=0, block=2048):
    """psi_k(P) as (d, p, 4, k): four-component values (d = 0) and gradients (d = 1..3).

    Each row of the 4c layout uses one quarter of the basis, so the spinors are contracted block by block
    (catrina.aim_dimer.Spinors: L_alpha, L_beta from the AO values, S_alpha, S_beta from sigma . grad of them)
    instead of through the dense 4 x 4n row matrices; the small rows are skipped when they are zero."""
    from catrina.aim_dimer import Spinors
    S = _spinor_cache(mol, C4)
    P = np.asarray(P, float).reshape(-1, 3)
    keys = [(0, 0, 0)] + ([(1, 0, 0), (0, 1, 0), (0, 0, 1)] if deriv else [])
    out = np.empty((len(keys), len(P), 4, C4.shape[1]), complex)
    for i0 in range(0, len(P), block):
        v = S.values(P[i0:i0 + block], 1 if deriv else 0)
        for d, k in enumerate(keys):
            out[d, i0:i0 + block] = v[k]
    return out


_SPINORS = {}


def _spinor_cache(mol, C4):
    from catrina.aim_dimer import Spinors
    key = (id(mol), id(C4), C4.shape)
    hit = _SPINORS.get(key)
    if hit is None or hit[0] is not C4:
        if len(_SPINORS) > 8:
            _SPINORS.clear()
        hit = _SPINORS[key] = (C4, Spinors(mol, C4, np.ones(C4.shape[1])))
    return hit[1]


# ------------------------------------------------------------------------------------------------ fields
class Fields:
    """rho, grad rho, G, Hessian and Laplacian of a set of (natural) spinors with occupations n_k."""

    def __init__(self, mol, C4, occ):
        self.mol, self.C4, self.occ = mol, C4, np.asarray(occ, float)

    def rho_grad_G(self, P):
        v = orbital_values(self.mol, self.C4, P, deriv=1)
        n = self.occ
        rho = np.einsum("prk,prk,k->p", v[0].conj(), v[0], n, optimize=True).real
        grad = np.stack([2 * np.einsum("prk,prk,k->p", v[0].conj(), v[1 + j], n, optimize=True).real for j in range(3)], axis=1)
        G = 0.5 * sum(np.einsum("prk,prk,k->p", v[1 + j].conj(), v[1 + j], n, optimize=True).real for j in range(3))
        return rho, grad, G

    def hessian(self, P, h=1e-4):
        P = np.asarray(P, float).reshape(-1, 3)
        H = np.zeros((len(P), 3, 3))
        for j in range(3):
            d = np.zeros(3); d[j] = h
            gp = self.rho_grad_G(P + d)[1]
            gm = self.rho_grad_G(P - d)[1]
            H[:, j, :] = (gp - gm) / (2 * h)
        return 0.5 * (H + H.transpose(0, 2, 1))

    def laplacian(self, P, h=1e-4):
        P = np.asarray(P, float).reshape(-1, 3)
        lap = np.zeros(len(P))
        for j in range(3):
            d = np.zeros(3); d[j] = h
            lap += (self.rho_grad_G(P + d)[1][:, j] - self.rho_grad_G(P - d)[1][:, j]) / (2 * h)
        return lap

    def elf(self, rho, grad, G):
        r = np.maximum(rho, 1e-300)
        Dp = np.maximum(G - np.einsum("pk,pk->p", grad, grad) / (8 * r), 0.0)
        Dh = 0.3 * (3 * np.pi ** 2) ** (2 / 3) * r ** (5 / 3)
        return np.where(rho > 1e-10, 1.0 / (1.0 + (Dp / Dh) ** 2), 0.0)


def find_bcp(F, RA, RB, tol=1e-10, max_iter=60):
    """BCP between nuclei RA and RB: minimum of rho on the segment (golden section), then Newton on grad rho."""
    RA, RB = np.asarray(RA, float), np.asarray(RB, float)
    u = RB - RA
    L = np.linalg.norm(u)

    def rho_t(t):
        return F.rho_grad_G((RA + t * u)[None])[0][0]
    a, b = 0.08, 0.92
    gr = (math.sqrt(5) - 1) / 2
    c, d = b - gr * (b - a), a + gr * (b - a)
    fc, fd = rho_t(c), rho_t(d)
    for _ in range(60):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - gr * (b - a); fc = rho_t(c)
        else:
            a, c, fc = c, d, fd
            d = a + gr * (b - a); fd = rho_t(d)
        if (b - a) * L < 1e-6:
            break
    x = RA + 0.5 * (a + b) * u
    for it in range(max_iter):
        rho, g, _ = F.rho_grad_G(x[None])
        g = g[0]
        if np.linalg.norm(g) < tol:
            break
        H = F.hessian(x[None])[0]
        dx = -np.linalg.solve(H, g)
        if np.linalg.norm(dx) > 0.2:
            dx *= 0.2 / np.linalg.norm(dx)
        x = x + dx
        if np.linalg.norm(dx) < 1e-9:
            break
    H = F.hessian(x[None])[0]
    w = np.linalg.eigvalsh(H)
    sig = int(np.sum(np.sign(w[np.abs(w) > 1e-12])))
    g_end = float(np.linalg.norm(F.rho_grad_G(x[None])[1][0]))
    find_bcp.last = {"gradient_norm": g_end, "tolerance": tol, "converged": bool(g_end < max(tol, 1e-8))}
    return x, w, sig


def bcp_descriptors(F, x, eigen):
    rho, grad, G = F.rho_grad_G(x[None])
    lap = float(np.sum(eigen))
    rho, G = float(rho[0]), float(G[0])
    V = lap / 4 - 2 * G
    H = G + V
    l1, l2, l3 = (float(v) for v in eigen)
    # large and small components separately
    v = orbital_values(F.mol, F.C4, x[None])[0, 0]                     # (4, k)
    rl = float(np.einsum("rk,rk,k->", v[:2].conj(), v[:2], F.occ, optimize=True).real)
    rs = float(np.einsum("rk,rk,k->", v[2:].conj(), v[2:], F.occ, optimize=True).real)
    return {"rho": rho, "laplacian": lap, "lambda1": l1, "lambda2": l2, "lambda3": l3,
            "ellipticity": (l1 / l2 - 1.0) if l2 != 0 else None, "lambda1_over_lambda3": abs(l1) / l3 if l3 else None,
            "G": G, "K": G - lap / 4, "V": V, "H": H, "abs_V_over_G": abs(V) / G if G else None,
            "G_over_rho": G / rho, "H_over_rho": H / rho, "ELF": float(F.elf(np.array([rho]), grad, np.array([G]))[0]),
            "rho_large": rl, "rho_small": rs, "gradient_norm": float(np.linalg.norm(grad[0]))}


# ------------------------------------------------------------------------------------------------ symmetry
def _frame(RA, RB):
    c = 0.5 * (RA + RB)
    u = (RB - RA) / np.linalg.norm(RB - RA)
    a = np.array([1.0, 0, 0]) if abs(u[0]) < 0.9 else np.array([0, 1.0, 0])
    e1 = np.cross(u, a); e1 /= np.linalg.norm(e1)
    e2 = np.cross(u, e1)
    return c, u, e1, e2


def classify(mol, C4, RA, RB, homonuclear, nphi=16, nr=12, nz=16):
    """Per orbital: |m| of the large-component rows (lambda; with spin-orbit coupling the dominant one), the
    projection omega = |m_j|, and the inversion parity (homonuclear only) on a cylindrical sample grid."""
    c, u, e1, e2 = _frame(RA, RB)
    R = np.linalg.norm(RB - RA)
    rr = np.linspace(0.1, 2.5, nr) * R / 2
    zz = np.linspace(-1.4, 1.4, nz) * R / 2
    ph = 2 * np.pi * np.arange(nphi) / nphi
    Rg, Zg, Pg = np.meshgrid(rr, zz, ph, indexing="ij")
    P = (c[None, :] + Zg.reshape(-1)[:, None] * u + (Rg * np.cos(Pg)).reshape(-1)[:, None] * e1
         + (Rg * np.sin(Pg)).reshape(-1)[:, None] * e2)
    v = orbital_values(mol, C4, P)[0]                                     # (p, 4, k)
    v = v.reshape(nr, nz, nphi, 4, -1)
    f = np.fft.fft(v, axis=2) / nphi                                       # Fourier in phi (spin quantized along u
    k = C4.shape[1]                                                        # only if u = z; |m| is frame-invariant)
    out = []
    m_idx = np.fft.fftfreq(nphi, 1 / nphi).astype(int)
    if homonuclear:
        vm_all = orbital_values(mol, C4, 2 * c[None, :] - P)[0][:, :2, :]     # inversion through the centre
        vp_all = v.reshape(-1, 4, k)[:, :2, :]
    for j in range(k):
        wl = np.zeros(nphi)
        for row in (0, 1):
            wl += np.sum(np.abs(f[:, :, :, row, j]) ** 2, axis=(0, 1))
        lam = int(abs(m_idx[np.argmax(wl)]))
        par = None
        if homonuclear:
            vm = vm_all[:, :, j]
            vp = vp_all[:, :, j]
            num = np.sum(np.real(np.conj(vp) * vm))
            den = np.sum(np.abs(vp) ** 2)
            par = int(np.sign(num)) if den > 0 and abs(num / den) > 0.3 else 0
        out.append({"lambda": lam, "type": LAMBDA.get(lam, f"m{lam}"),
                    "parity": {1: "g", -1: "u", 0: "?", None: ""}[par],
                    "bonding": (None if par in (None, 0) else int(par * (-1) ** lam))})
    return out


# ------------------------------------------------------------------------------------------------ partition
def prolate_grid(RA, RB, nxi=110, neta=96, nphi=24, xi_inner=1e-7):
    """Quadrature over all space in prolate spheroidal coordinates (foci RA, RB): returns points, weights and the
    sign of eta (eta > 0: the half space of RB). The mid-plane eta = 0 is a coordinate surface, so the two half
    spaces are integrated without any step error; nodes cluster at xi -> 1 and |eta| -> 1 (the nuclear cusps)."""
    c, u, e1, e2 = _frame(RA, RB)
    a = 0.5 * np.linalg.norm(RB - RA)

    def clustered(n, lo):            # nodes in (0, 1] clustered at 0, log mapping, Gauss-Legendre in log space
        x, w = np.polynomial.legendre.leggauss(n)
        t = 0.5 * (x + 1)
        lg0 = math.log(lo)
        s = np.exp(lg0 * (1 - t))                                        # lo ... 1
        ws = 0.5 * w * (-lg0) * s
        return s, ws
    # xi - 1 in (0, 1]: clustered; (1, inf): x/(1-x) map
    s1, w1 = clustered(nxi // 2, xi_inner)
    x2, wx2 = np.polynomial.legendre.leggauss(nxi - nxi // 2)
    t2 = 0.5 * (x2 + 1)
    L = 4.0
    s2 = 1.0 + L * t2 / (1 - t2 + 1e-300)
    w2 = 0.5 * wx2 * L / (1 - t2) ** 2
    xi = 1.0 + np.concatenate([s1, s2]); wxi = np.concatenate([w1, w2])
    d, wd = clustered(neta, xi_inner)                                    # 1 - |eta| in (0, 1]
    eta_pos = 1.0 - d
    phi = 2 * np.pi * np.arange(nphi) / nphi
    wphi = 2 * np.pi / nphi
    XI, ET, PH = np.meshgrid(xi, eta_pos, phi, indexing="ij")
    W = (wxi[:, None, None] * wd[None, :, None] * wphi) * a ** 3 * (XI ** 2 - ET ** 2)
    pts, wts, sgn = [], [], []
    for s in (1, -1):
        z = a * XI * (s * ET)
        rc = a * np.sqrt(np.maximum((XI ** 2 - 1) * (1 - ET ** 2), 0))
        P = (c[None, :] + z.reshape(-1)[:, None] * u + (rc * np.cos(PH)).reshape(-1)[:, None] * e1
             + (rc * np.sin(PH)).reshape(-1)[:, None] * e2)
        pts.append(P); wts.append(W.reshape(-1)); sgn.append(np.full(P.shape[0], s))
    return np.vstack(pts), np.concatenate(wts), np.concatenate(sgn)


def homonuclear_partition(mol, C4, occ, RA, RB, block=4096, **grid):
    """N, LI, DI of a homonuclear dimer (exact zero-flux surface: the mid-plane), the spinor overlap matrices of
    both half spaces and the matrix of the inversion operator beta P (large components even, small odd) in the
    orbital space, all on the prolate-spheroidal grid (each point of one half and its inversion image)."""
    P, W, sgn = prolate_grid(RA, RB, **grid)
    keep = sgn > 0
    Pp, Wp = P[keep], W[keep]
    c = 0.5 * (np.asarray(RA, float) + np.asarray(RB, float))
    k = C4.shape[1]
    SA = np.zeros((k, k), complex); SB = np.zeros((k, k), complex); PI = np.zeros((k, k), complex)
    beta = np.array([1.0, 1.0, -1.0, -1.0])
    for i0 in range(0, len(Pp), block):
        x = Pp[i0:i0 + block]
        w = Wp[i0:i0 + block]
        vp = orbital_values(mol, C4, x)[0]                                # half B (eta > 0)
        vm = orbital_values(mol, C4, 2 * c[None, :] - x)[0]               # its image in half A
        SB += np.einsum("p,prk,prl->kl", w, vp.conj(), vp, optimize=True)
        SA += np.einsum("p,prk,prl->kl", w, vm.conj(), vm, optimize=True)
        PI += np.einsum("p,prk,r,prl->kl", w, vp.conj(), beta, vm, optimize=True) + np.einsum("p,prk,r,prl->kl", w, vm.conj(), beta, vp, optimize=True)
    return {"S_A": SA, "S_B": SB, "inversion": 0.5 * (PI + PI.conj().T), "grid_points": int(2 * len(Pp))}


def partition_indices(SA, SB, occ):
    nk = np.sqrt(np.asarray(occ, float))
    Wn = np.outer(nk, nk)
    NA, NB = float(np.real(np.sum(np.diag(SA) * occ))), float(np.real(np.sum(np.diag(SB) * occ)))
    LIA = float(np.sum(Wn * np.abs(SA) ** 2)); LIB = float(np.sum(Wn * np.abs(SB) ** 2))
    DIk = 2 * np.real(np.einsum("kl,kl,lk->k", Wn, SA, SB, optimize=True))
    return {"N_A": NA, "N_B": NB, "N_total_grid": NA + NB, "LI_A": LIA, "LI_B": LIB, "DI": float(np.sum(DIk)),
            "DI_per_orbital": DIk}


def symmetry_adapt(occ, PI, tol=1e-6):
    """Unitary U that makes the orbitals eigenfunctions of the inversion inside every group of equal occupation
    (a rotation inside such a group leaves the density and every QTAIM index unchanged; degenerate core pairs
    sigma_g/sigma_u otherwise come out localized on one atom). Returns U and the parities."""
    occ = np.asarray(occ, float)
    k = len(occ)
    U = np.zeros((k, k), complex)
    order = np.argsort(-occ, kind="stable")
    groups, cur = [], [order[0]]
    for a, b in zip(order[:-1], order[1:]):
        if abs(occ[a] - occ[b]) < tol:
            cur.append(b)
        else:
            groups.append(cur); cur = [b]
    groups.append(cur)
    par = np.zeros(k)
    for g in groups:
        g = np.array(g)
        w, V = np.linalg.eigh(PI[np.ix_(g, g)])
        U[np.ix_(g, g)] = V
        par[g] = w
    return U, par


# ------------------------------------------------------------------------------------------------ maps
def plane_maps(F, RA, RB, half_width=None, n=121):
    """rho, Laplacian, ELF and H on a square grid in a plane that contains the bond (bond along the vertical axis)."""
    c, u, e1, e2 = _frame(RA, RB)
    R = np.linalg.norm(RB - RA)
    hw = half_width or (R / 2 + 4.0)
    s = np.linspace(-hw, hw, n)
    X, Y = np.meshgrid(s, s, indexing="xy")
    P = c[None, :] + X.reshape(-1)[:, None] * e1 + Y.reshape(-1)[:, None] * u
    rho, grad, G = F.rho_grad_G(P)
    lap = F.laplacian(P)
    elf = F.elf(rho, grad, G)
    H = lap / 4 - G
    sh = X.shape
    return {"x_bohr": s, "y_bohr": s, "rho": rho.reshape(sh), "laplacian": lap.reshape(sh), "ELF": elf.reshape(sh),
            "H": H.reshape(sh), "atoms_y_bohr": [-R / 2, R / 2]}


def draw_maps(maps, path, title=""):
    """Bader-style maps: rho contours (2/4/8 x 10^n), Laplacian (solid red: charge concentration, lap < 0; dashed
    blue: depletion) and ELF (white where rho < 1e-3 au)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    x = maps["x_bohr"] * BOHR_A
    fig, ax = plt.subplots(1, 3, figsize=(14.5, 5.0))
    lv = np.array([m * 10.0 ** e for e in range(-3, 3) for m in (2, 4, 8)])
    L = maps["laplacian"]
    ax[0].contour(x, x, maps["rho"], levels=lv, colors="#1E5AA8", linewidths=0.7)
    ax[0].set_title("electron density (2, 4, 8 x 10^n au)")
    ax[1].contour(x, x, L, levels=np.sort(-lv), colors="#C0392B", linewidths=0.8, linestyles="solid")
    ax[1].contour(x, x, L, levels=lv, colors="#2E6FD0", linewidths=0.6, linestyles="dashed")
    ax[1].set_title("Laplacian: red concentration (lap < 0), blue dashed depletion")
    E = np.ma.masked_where(maps["rho"] < 1e-3, maps["ELF"])
    cm = matplotlib.colormaps["viridis"].copy(); cm.set_bad("white")
    im = ax[2].imshow(E, extent=[x[0], x[-1], x[0], x[-1]], origin="lower", vmin=0, vmax=1, cmap=cm)
    ax[2].contour(x, x, maps["ELF"], levels=[0.5, 0.7, 0.85], colors="k", linewidths=0.4)
    fig.colorbar(im, ax=ax[2], fraction=0.046)
    ax[2].set_title("ELF (rho > 0.001 au)")
    for a in ax:
        a.set_aspect("equal"); a.set_xlabel("x (A)"); a.set_ylabel("bond axis (A)")
        for yv in maps["atoms_y_bohr"]:
            a.plot([0], [yv * BOHR_A], "ko", ms=3)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


# ------------------------------------------------------------------------------------------------ driver
def natural_orbitals_4c(mol, ctx, args):
    """Correlated natural orbitals (ctx['correlated_natural_orbitals'], spatial NOs of a spin-adapted solver) as
    spin-orbital columns of the common 4c layout with occupations n/2 each (picture change of the reference
    Hamiltonian); None if the step has none."""
    nos = ctx.get("correlated_natural_orbitals")
    if not nos or nos.get("kind") not in ("spatial", "unrestricted", "spin") or ctx.get("dirac") is not None:
        return None
    from catrina.scf_native import decoupling_spin_orbital
    from catrina.electronic_state import overlap4
    if nos["kind"] == "spatial":
        C = np.asarray(nos["coeff"]); n_occ = np.asarray(nos["occ"], float)
        keep = n_occ > 1e-6
        C, n_occ = C[:, keep], n_occ[keep]
        Z = np.zeros_like(C)
        Cso = np.hstack([np.vstack([C, Z]), np.vstack([Z, C])]).astype(complex)
        occ = np.concatenate([n_occ / 2, n_occ / 2])
    elif nos["kind"] == "unrestricted":              # alpha and beta natural orbitals, occupations 0..1
        cols, occ = [], []
        for sp, (Cx, ox) in enumerate(zip(nos["coeff"], nos["occ"])):
            Cx, ox = np.asarray(Cx), np.asarray(ox, float)
            k = ox > 1e-6
            blk = np.zeros((2 * Cx.shape[0], int(k.sum())), complex)
            blk[sp * Cx.shape[0]:(sp + 1) * Cx.shape[0]] = Cx[:, k]
            cols.append(blk)
            occ.append(ox[k])
        Cso, occ = np.hstack(cols), np.concatenate(occ)
    else:                                            # natural spinors (GHF references), occupations 0..1
        C = np.asarray(nos["coeff"], complex); occ = np.asarray(nos["occ"], float)
        k = occ > 1e-6
        Cso, occ = C[:, k], occ[k]
    W = decoupling_spin_orbital(mol, args.hamiltonian, ctx.get("nuclear_model"))
    if W is None:
        C4 = np.vstack([Cso, np.zeros_like(Cso)])
    else:
        X, R = W
        C4 = np.vstack([R @ Cso, X @ R @ Cso])
    S4 = overlap4(mol)
    nrm = np.real(np.einsum("pk,pq,qk->k", C4.conj(), S4, C4, optimize=True))
    return C4 / np.sqrt(nrm), occ, np.full(len(occ), np.nan), nos.get("method", "correlated")


def analyse_dimer(mol, ctx, args, i=0, j=1, maps=True, outstem=None, log=None, e_mol=None):
    """Bond analysis of the pair (i, j); with correlated natural orbitals in ctx (CASSCF, NEVPT2's CASSCF) the
    analysis uses the correlated density and gives the effective bond order, otherwise the SCF density."""
    log = log or (lambda s: None)
    corr = natural_orbitals_4c(mol, ctx, args)
    if corr is not None:
        C4, occ, eps, label = corr
        log(f"bond analysis of the {label} density (natural orbitals, fractional occupations)")
    else:
        C4, occ, eps = occupied_orbitals_4c(mol, ctx, args)
        label = None
    RA, RB = mol.atom_coord(i), mol.atom_coord(j)
    homo = mol.atom_charge(i) == mol.atom_charge(j)
    F = Fields(mol, C4, occ)
    x, w, sig = find_bcp(F, RA, RB)
    res = {"atoms": [mol.atom_pure_symbol(i) + str(i + 1), mol.atom_pure_symbol(j) + str(j + 1)],
           "density": label or "SCF",
           "R_angstrom": float(np.linalg.norm(RB - RA) * BOHR_A), "bcp_found": sig == -1,
           "bcp_signature": sig, "bcp_bohr": x.tolist(), "bcp_search": dict(getattr(find_bcp, "last", {}))}
    if sig == -1 and not res["bcp_search"].get("converged", True):
        # a (3,-1) signature at a point that is not stationary is not a bond critical point
        res["bcp_found"] = False
        log(f"bond critical point search did not converge: |grad rho| = {res['bcp_search']['gradient_norm']:.1e}")
    if sig == -1 and res["bcp_found"]:
        res["bcp"] = bcp_descriptors(F, x, w)
    part = None
    if homo:
        raw = homonuclear_partition(mol, C4, occ, RA, RB)
        U, parity = symmetry_adapt(occ, raw["inversion"])
        C4 = C4 @ U
        if eps is not None and not np.all(np.isnan(np.asarray(eps, float))):
            eps = np.real(np.einsum("kl,k,kl->l", U.conj(), np.asarray(eps, complex), U, optimize=True))   # <e> of the new orbitals
        SA, SB = U.conj().T @ raw["S_A"] @ U, U.conj().T @ raw["S_B"] @ U
        part = partition_indices(SA, SB, occ)
        part["grid_points"] = raw["grid_points"]
    cls = classify(mol, C4, RA, RB, homo)
    if homo:
        for kk, cl in enumerate(cls):                 # parity from the exact inversion matrix (not the sample grid)
            p_ = parity[kk]
            pp = 1 if p_ > 0.5 else (-1 if p_ < -0.5 else 0)
            cl["parity"] = {1: "g", -1: "u", 0: "?"}[pp]
            cl["bonding"] = None if pp == 0 else int(pp * (-1) ** cl["lambda"])
    v = orbital_values(mol, C4, x[None])[0, 0]
    rho_k = (np.abs(v) ** 2).sum(axis=0) * occ
    per = []
    for kk in range(C4.shape[1]):
        e_k = None if eps is None or kk >= len(eps) or np.isnan(float(np.real(eps[kk]))) else float(np.real(eps[kk]))
        per.append({"k": kk, "energy": e_k, "occupation": float(occ[kk]), "rho_bcp": float(rho_k[kk]), **cls[kk]})
    if homo:
        for kk, row in enumerate(per):
            row["DI"] = float(part["DI_per_orbital"][kk])
        res["partition"] = {k: v for k, v in part.items() if k in ("N_A", "N_B", "N_total_grid", "LI_A", "LI_B", "DI",
                                                                   "grid_points")}
        res["partition"]["exact_zero_flux_surface"] = "mid-plane (homonuclear dimer)"
        b = [r["bonding"] for r in per]
        if all(x_ is not None for x_ in b):
            bo = 0.5 * float(sum(o * bb for o, bb in zip(occ, b)))
            res["formal_bond_order"] = bo if label is None else round(bo)
            if label is not None:
                res["effective_bond_order"] = bo
                res["effective_bond_order_definition"] = ("Roos-Borin-Gagliardi: 1/2 sum_k n_k b_k over the natural "
                                                          "orbitals (b = +1 bonding sigma_g/pi_u/delta_g/phi_u, -1 "
                                                          "antibonding)")
        else:
            res["formal_bond_order"] = None
            res["formal_bond_order_note"] = "some orbitals without a clear inversion parity"
    groups = {}
    for r in per:
        key = r["type"] + (r["parity"] or "")
        g = groups.setdefault(key, {"n_electrons": 0.0, "rho_bcp": 0.0, "DI": 0.0, "count": 0})
        g["n_electrons"] += r["occupation"]; g["rho_bcp"] += r["rho_bcp"]; g["DI"] += r.get("DI", 0.0); g["count"] += 1
    res["by_symmetry"] = groups
    res["orbitals"] = per
    if maps and outstem:
        mp = plane_maps(F, RA, RB)
        np.savez_compressed(f"{outstem}_bond_maps.npz", **{k: np.asarray(v) for k, v in mp.items()})
        draw_maps(mp, f"{outstem}_bond_maps.png", title=f"{'-'.join(res['atoms'])}  R = {res['R_angstrom']:.4f} A")
        res["maps"] = {"npz": f"{outstem}_bond_maps.npz", "png": f"{outstem}_bond_maps.png"}
    if getattr(args, "aim_properties", False):
        if not homo:
            log("--aim-properties: the complete property set needs a homonuclear dimer (exact mid-plane interatomic "
                "surface); for other molecules use catrina-engine")
        else:
            from catrina import aim_dimer
            opts = {k for k in ("ehrenfest", "feynman", "ias", "ids", "all") if getattr(args, f"aim_{k}", False)}
            ar = aim_dimer.analyse(mol, C4, occ, i, j, E_mol=e_mol, bcp=x if sig == -1 else None,
                                   iqa=getattr(args, "_iqa_result", None), log=log, options=opts)
            if outstem:
                aim_dimer.write_sum(ar, f"{outstem}_aim.sum", partition=part)
                ar["sum_file"] = f"{outstem}_aim.sum"
            res["aim"] = ar
            ch = ar["checks"]
            msg = f"AIMAll property set written ({ar.get('sum_file', 'JSON only')}); blocks: " + \
                (", ".join(ar["options"]) or "critical points and atoms")
            if "EhF_basin_minus_surface_A" in ch:
                msg += (f"; EhF(A) basin vs surface {ch['EhF_basin_minus_surface_A']:.2e}, Vs(A) basin vs surface "
                        f"{ch['Vs_basin_minus_surface_A']:.2e}")
            log(msg)
    if res.get("bcp"):
        b_ = res["bcp"]
        log(f"bond critical point {res['atoms'][0]}-{res['atoms'][1]} (R = {res['R_angstrom']:.5f} A): rho = {b_['rho']:.6f}"
            f"  lap = {b_['laplacian']:.6f}  eps = {b_['ellipticity'] if b_['ellipticity'] is None else round(b_['ellipticity'], 5)}"
            f"  H = {b_['H']:.6f}  |V|/G = {b_['abs_V_over_G']:.4f}  ELF = {b_['ELF']:.4f}")
    else:
        log(f"no (3,-1) critical point between the nuclei (signature {sig}): the bond path is broken at this R")
    if "partition" in res:
        p_ = res["partition"]
        log(f"QTAIM (mid-plane): N(A) = {p_['N_A']:.6f}  N(B) = {p_['N_B']:.6f}  LI(A) = {p_['LI_A']:.5f}  "
            f"DI(A,B) = {p_['DI']:.5f}   formal bond order = {res.get('formal_bond_order')}"
            + (f"   effective bond order (EBO) = {res['effective_bond_order']:.4f}" if 'effective_bond_order' in res else ""))
        for k_, g in sorted(groups.items()):
            log(f"   {k_:10s} {g['count']:3d} spinors  {g['n_electrons']:7.3f} e   rho_BCP {g['rho_bcp']:.6f}   DI {g['DI']:+.5f}")
    return res
