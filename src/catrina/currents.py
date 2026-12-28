"""Magnetically induced current density (GIAO) of closed-shell states, as in GIMIC (Juselius, Sundholm & Gauss,
J. Chem. Phys. 121, 3952 (2004); Fliegl et al., Phys. Chem. Chem. Phys. 13, 20500 (2011)).

For a uniform field B the first-order current density is linear, j(r) = J(r) B, and J = dj/dB is computed per
field direction tau from the GIAO first-order density matrix of the coupled-perturbed SCF (catrina.nmr):

    j(r) = Re psi^* (-i grad) psi + A rho        (electron probability current; pi = p + A for charge -1)

with London orbitals chi_mu(B) = exp(-(i/2)(B x R_mu).r) chi_mu (PySCF's convention). To first order in B the
three contributions are

    paramagnetic (CPHF):  sum_{mu nu} D1_{mu nu} chi_mu grad chi_nu                      (D1 real antisymmetric)
    GIAO phases:          1/4 sum D0_{mu nu} [(e x (R_mu - R_nu)).r] (chi_mu grad chi_nu - chi_nu grad chi_mu)
    diamagnetic:          1/2 sum D0_{mu nu} chi_mu chi_nu  e x (r - (R_mu + R_nu)/2)

which together are independent of the gauge origin (checked in the tests by translating the molecule). The
electric current density is -j. Ring-current strengths are integrals of J.n over a half plane that cuts a bond,
in nA/T (1 au of current per au of magnetic flux density = 28.179 nA/T: CURRENT_AU_TO_NA_PER_T).

Diatropic (aromatic) ring currents circulate clockwise when the field points toward the viewer (GIMIC sign
convention for the electric current); paratropic ones counterclockwise.
"""
from __future__ import annotations

import math

import numpy as np

# 1 au of current per 1 au of magnetic flux density, in nA/T: (e E_h / hbar) / (hbar / (e a0^2))
CURRENT_AU_TO_NA_PER_T = 6.623618237510e-3 / 2.35051756758e5 * 1e9


def first_order_density(scf_obj, result, gauge="giao", h_core10=None):
    """(D1, D0): D1 (3, n, n) real antisymmetric with D(B) = D0 + i sum_tau B_tau D1[tau] for the GIAO (or
    common-origin) magnetic perturbation of a nonrelativistic RHF/RKS (closed shell) or UHF/UKS (open shell)
    state. For open shells each spin has its own coupled-perturbed equations (the imaginary perturbation has no
    Coulomb response and exchange acts within one spin, so the two spins decouple); D1 and D0 are the sums over
    the spins, and the current density, linear in them, is the sum of the alpha and beta currents."""
    from catrina import nmr
    mol = scf_obj.mol
    if (scf_obj.hamiltonian != "nr" and h_core10 is None) or scf_obj.kind not in ("r", "u"):
        raise NotImplementedError("induced current density: nonrelativistic rhf/rks/uhf/uks states (the "
                                  "scalar-relativistic current density is --current-relativistic)")
    ax = scf_obj.ax
    if scf_obj.kind == "r":
        spins = [(np.asarray(result.mo_coeff), np.asarray(result.mo_energy), np.asarray(result.mo_occ) > 0, 2.0)]
        dm0 = np.asarray(result.dm)
        dms = [0.5 * dm0, 0.5 * dm0]
    else:
        C2, e2, o2 = (np.asarray(x) for x in (result.mo_coeff, result.mo_energy, result.mo_occ))
        spins = [(C2[k], e2[k], o2[k] > 0, 1.0) for k in range(2)]
        dms = [np.asarray(result.dm)[k] for k in range(2)]
        dm0 = dms[0] + dms[1]
    if gauge == "giao":
        if h_core10 is None:
            h_core10 = -(mol.intor_asymmetric("int1e_ignuc", 3) + mol.intor("int1e_igkin", 3))
        h_one = -0.5 * mol.intor("int1e_giao_irjxp", 3) + h_core10
        # one pass over the London integrals for every density needed (total, and each spin for exchange);
        # restricted: K10[D/2] = K10[D]/2, so the total density alone is enough
        if scf_obj.kind == "r":
            vj, vk_all = nmr._giao_jk(mol, dm0)
            vk_spin = [0.5 * vk_all, 0.5 * vk_all]
        else:
            vj_all, vk_all = nmr._giao_jk(mol, np.array([dm0, dms[0], dms[1]]))
            vj, vk_spin = vj_all[0], [vk_all[1], vk_all[2]]
        vxc = None
        if scf_obj.dft:
            vxc = nmr.vxc_giao_u(scf_obj, dms) if scf_obj.kind == "u" else [0.5 * nmr.vxc_giao(scf_obj, dm0)] * 2
        s10 = -mol.intor_asymmetric("int1e_igovlp", 3)
    else:
        with mol.with_common_origin(np.asarray(gauge, float)):
            h_one = -0.5 * mol.intor("int1e_cg_irxp", 3)
        s10 = np.zeros_like(h_one)
    D1 = np.zeros((3,) + dm0.shape)
    for sp, (C, e, o, f) in enumerate(spins):
        v = ~o
        Co, Cv, eo, ev = C[:, o], C[:, v], e[o], e[v]
        if gauge == "giao":
            vk = vk_spin[sp]
            # restricted: J10[D] - a_x/2 K10[D] with D = 2 D_sigma  ==  J10[D] - a_x K10[D_sigma] per spin
            h10 = h_one + vj - ax * vk
            if vxc is not None:
                h10 = h10 - (vxc[sp] if scf_obj.kind == "u" else 2 * vxc[sp])
        else:
            h10 = h_one
        h1 = np.einsum("xpq,pi,qj->xij", h10, C, Co, optimize=True)
        s1 = np.einsum("xpq,pi,qj->xij", s10, C, Co, optimize=True)
        nocc = Co.shape[1]
        rhs = -(h1[:, v] - s1[:, v] * eo[None, None, :])
        Dd = ev[:, None] - eo[None, :]
        U = np.zeros((3, C.shape[1], nocc))
        U[:, o] = -0.5 * s1[:, o]

        def response(Uvo, Uoo, C=C, Co=Co, Cv=Cv, o=o, v=v, nocc=nocc):
            x = np.zeros((C.shape[1], nocc)); x[v] = Uvo; x[o] = Uoo
            d1 = C @ x @ Co.T                         # one spin
            d1 = d1 - d1.T
            if ax == 0:
                return np.zeros_like(Uvo)
            _, K = scf_obj.eri.jk(d1)
            return Cv.T @ (-ax * K) @ Co
        for k in range(3):
            base = response(np.zeros_like(Dd), U[k, o])
            U[k, v] = solve_cphf(lambda x: response(x, np.zeros((nocc, nocc))), Dd, rhs[k] - base, ax == 0)
        M = np.array([C @ (f * U[k]) @ Co.T for k in range(3)])
        D1 += M - M.transpose(0, 2, 1)
    return D1, dm0


class CPHFNotConverged(RuntimeError):
    """The magnetic CPHF equations were not solved to the tolerance: no magnetic property is computed from it."""


# every solve of this process: {"iterations", "residual", "tolerance", "converged", "kind"}; the programs report
# the worst one next to the property (current density, NMR, NICS, magnetizability through this solver)
CPHF_HISTORY = []


def cphf_summary(start=0):
    """Worst residual and most iterations of the solves since index ``start`` of CPHF_HISTORY."""
    h = CPHF_HISTORY[start:]
    if not h:
        return None
    # a solve converged by its absolute criterion (right-hand side zero by symmetry) is not 'the worst residual'
    rel = [x["residual"] for x in h if x.get("absolute_residual", 1.0) > x.get("absolute_tolerance", 0.0)]
    out = {"solves": len(h), "max_relative_residual": max(rel) if rel else 0.0,
           "max_iterations": max(x["iterations"] for x in h), "tolerance": h[-1]["tolerance"],
           "converged": all(x["converged"] for x in h), "kinds": sorted({x["kind"] for x in h})}
    if any(x.get("indefinite") for x in h):
        out["indefinite_hessian"] = True
        out["note"] = ("the magnetic (imaginary) orbital Hessian has a negative eigenvalue: the SCF state is not a "
                       "minimum for complex orbital rotations (an instability, common for UHF open shells and for "
                       "RHF at stretched bonds); the response was solved with MINRES and is the linear response "
                       "of that state")
    return out


def solve_cphf(resp, D, b, uncoupled=False, tol=1e-9, max_iter=200, allow_unconverged=None, atol=1e-12):
    """(D + R) x = b for the imaginary (magnetic) CPHF: R = exchange response, symmetric; preconditioned conjugate
    gradients with one Fock-like build per iteration (instead of one per virtual-occupied pair).

    ``uncoupled``: R = 0 exactly (no exact exchange: pure functionals and Hartree-free magnetic response), so
    x = b / D is the solution, not an approximation. A solve that does not reach ``tol`` within ``max_iter``, or
    breaks down (non-finite numbers, non-positive curvature), raises CPHFNotConverged; CATRINA_ALLOW_UNCONVERGED=1
    (or allow_unconverged=True) keeps the result with converged = False in CPHF_HISTORY instead.
    Converged means |r| <= tol |b| (relative) or |r| <= atol (absolute, au): a right-hand side that is zero by
    symmetry (the parallel field component of a linear molecule, |b| ~ 1e-12) cannot be solved to a relative
    1e-9 in floating point, and its solution is zero to the same accuracy."""
    if allow_unconverged is None:
        import os
        allow_unconverged = os.environ.get("CATRINA_ALLOW_UNCONVERGED") == "1"
    D = np.asarray(D)
    b = np.asarray(b)
    if not (np.all(np.isfinite(D)) and np.all(np.isfinite(b))):
        raise CPHFNotConverged("CPHF: non-finite orbital-energy differences or right-hand side")
    if np.any(D <= 0):
        raise CPHFNotConverged("CPHF: an orbital-energy difference e_a - e_i <= 0 (the reference is not the aufbau "
                               "ground state, or degenerate occupied and virtual orbitals): the magnetic Hessian is "
                               "not positive definite")
    if uncoupled:
        CPHF_HISTORY.append({"iterations": 0, "residual": 0.0, "tolerance": tol, "converged": True,
                             "kind": "uncoupled (exact: no exchange response)"})
        return b / D
    shp = D.shape
    Dv = D.reshape(-1)

    def A(x):
        return Dv * x + resp(x.reshape(shp)).reshape(-1)
    bv = b.reshape(-1)
    x = bv / Dv
    r = bv - A(x)
    z = r / Dv
    p = z.copy()
    rz = r @ z
    nb = np.linalg.norm(bv) or 1.0
    rel = np.linalg.norm(r) / nb
    it = 0
    why = None
    while rel >= tol and rel * nb > atol:
        if it >= max_iter:
            why = f"{max_iter} iterations"
            break
        Ap = A(p)
        pAp = p @ Ap
        if not np.isfinite(pAp) or pAp <= 0:
            why = f"non-positive curvature p.Ap = {pAp:.3e} at iteration {it + 1}"
            break
        alpha = rz / pAp
        x += alpha * p
        r -= alpha * Ap
        z = r / Dv
        rz_new = r @ z
        it += 1
        rel = np.linalg.norm(r) / nb
        if not np.isfinite(rel):
            why = f"non-finite residual at iteration {it}"
            break
        if rz == 0:
            break
        p = z + (rz_new / rz) * p
        rz = rz_new
    ok = why is None
    kind = "coupled (conjugate gradients)"
    extra = {}
    if not ok and not why.startswith("non-finite"):
        # an indefinite magnetic Hessian (non-positive curvature: the SCF state is a saddle point for complex
        # orbital rotations, e.g. UHF O2 or RHF of a stretched bond) or slow CG: MINRES solves symmetric
        # indefinite systems with the same products A p, from where CG stopped
        from scipy.sparse.linalg import LinearOperator, minres
        n = bv.size
        Aop = LinearOperator((n, n), matvec=A, dtype=float)
        Mop = LinearOperator((n, n), matvec=lambda v: v / Dv, dtype=float)
        nmax = int(max(2 * max_iter, 400))
        xm = x
        for _restart in range(4):                      # restarts: MINRES' recurrences lose accuracy past ~1e-9
            xm, _info = minres(Aop, bv, x0=xm, rtol=max(0.1 * tol, 1e-14), maxiter=nmax, M=Mop)
            rm = np.linalg.norm(bv - A(xm)) / nb
            if not np.isfinite(rm) or rm < tol or rm * nb <= atol:
                break
        nmax *= _restart + 1
        if np.isfinite(rm) and (rm < tol or rm * nb <= atol):
            extra = {"cg_stopped": why, "indefinite": why.startswith("non-positive")}
            x, rel, ok = xm, rm, True
            kind = "coupled (MINRES after CG: %s)" % ("indefinite Hessian" if extra["indefinite"] else "slow CG")
        else:
            why += f"; MINRES then reached {rm:.2e} in {nmax} iterations"
    CPHF_HISTORY.append(dict({"iterations": it, "residual": float(rel), "absolute_residual": float(rel * nb),
                              "rhs_norm": float(np.linalg.norm(bv)), "tolerance": tol, "absolute_tolerance": atol,
                              "converged": ok, "kind": kind}, **extra))
    if not ok:
        msg = f"CPHF not converged: relative residual {rel:.3e} > {tol:.1e} ({why})"
        if not allow_unconverged:
            raise CPHFNotConverged(msg + "; CATRINA_ALLOW_UNCONVERGED=1 keeps it, flagged")
        import warnings
        warnings.warn(msg + " (kept: CATRINA_ALLOW_UNCONVERGED=1)")
    return x.reshape(shp)


class CurrentDensity:
    """J(r)[gamma, tau] = d j_gamma / d B_tau of a closed-shell state (GIAO)."""

    # signs of the three contributions relative to the formulas of the module docstring; fixed by the tests
    # (gauge-origin independence under translation, diamagnetic atom, aromatic ring current of benzene)
    S_PARA, S_GIAO, S_DIA = -1.0, 1.0, 1.0

    def __init__(self, scf_obj, result):
        self.mol = scf_obj.mol
        self.D1, self.D0 = first_order_density(scf_obj, result, "giao")
        ao_loc = self.mol.ao_loc_nr()
        cen = np.zeros((ao_loc[-1], 3))
        for sh in range(self.mol.nbas):
            cen[ao_loc[sh]:ao_loc[sh + 1]] = self.mol.bas_coord(sh)
        self.R = cen                                                     # centre of every AO

    def tensor(self, P, block=2048):
        """(p, 3, 3) array J[p, gamma, tau] at points P (bohr)."""
        from pyscf.dft import numint
        P = np.asarray(P, float).reshape(-1, 3)
        out = np.zeros((len(P), 3, 3))
        R = self.R
        for i0 in range(0, len(P), block):
            Q = P[i0:i0 + block]
            a = numint.eval_ao(self.mol, Q, deriv=1)
            chi, g = a[0], a[1:4]                                        # (p, n), (3, p, n)
            # matrix products instead of 3- and 4-index einsums (no BLAS without contraction paths)
            cD0 = chi @ self.D0                                          # (p, n)
            rho = np.einsum("pn,pn->p", cD0, chi)
            cc = cD0 * chi                                               # D0 chi chi, summed over m later
            for tau in range(3):
                et = np.zeros(3); et[tau] = 1.0
                # paramagnetic: sum D1 chi_mu grad chi_nu
                para = np.einsum("pn,gpn->pg", chi @ self.D1[tau], g, optimize=True)
                # GIAO phase term: 1/4 sum D0 [(e x (R_mu - R_nu)).r](chi_mu grad chi_nu - chi_nu grad chi_mu)
                exR = np.cross(et, R)                                    # (n, 3): e x R_mu
                fm = Q @ exR.T                                           # (p, n): (e x R_mu).r
                # sum_mn D0 (f_m - f_n) chi_m grad chi_n  and the transposed term; D0 symmetric
                t1 = np.einsum("pn,gpn->pg", (fm * chi) @ self.D0 - cD0 * fm, g, optimize=True)
                giao = 0.25 * 2 * t1                                     # (chi_m grad chi_n - chi_n grad chi_m) doubles
                # diamagnetic: 1/2 sum D0 chi_m chi_n e x (r - (R_m + R_n)/2)
                exr = np.cross(et[None, :], Q)                           # (p, 3)
                cm = cc @ exR                                            # sum D0 chi chi (e x R_m), D0 symmetric
                dia = 0.5 * (rho[:, None] * exr - cm)                    # (R_m + R_n)/2 symmetric in m, n
                out[i0:i0 + len(Q), :, tau] = self.S_PARA * para + self.S_GIAO * giao + self.S_DIA * dia
        return out


# ------------------------------------------------------------------------------------------------ analyses
def ring_current(J, center, through, axis, rmax=10.0, zmax=8.0, nr=96, nz=96, r0=0.0):
    """Current strength (nA/T) through the half plane that starts on the axis line through ``center``, contains
    ``axis`` (the field direction) and the point ``through`` (e.g. the midpoint of a ring bond). Positive =
    diatropic (the electric current, -j, circulates clockwise seen with the field pointing to the viewer).
    Returns (total, diatropic part, paratropic part, profile along the radial coordinate)."""
    center, through, axis = (np.asarray(v, float) for v in (center, through, axis))
    axis = axis / np.linalg.norm(axis)
    u = through - center
    u = u - axis * (u @ axis)
    u /= np.linalg.norm(u)
    nvec = np.cross(axis, u)                                  # j . (axis x u) > 0  <=>  diatropic
    xr, wr = np.polynomial.legendre.leggauss(nr)
    rr = r0 + 0.5 * (rmax - r0) * (xr + 1); wr = 0.5 * (rmax - r0) * wr
    xz, wz = np.polynomial.legendre.leggauss(nz)
    zz = zmax * xz; wz = zmax * wz
    Rg, Zg = np.meshgrid(rr, zz, indexing="ij")
    P = center[None, :] + Rg.reshape(-1)[:, None] * u + Zg.reshape(-1)[:, None] * axis
    T = J.tensor(P)
    jb = np.einsum("pgt,t->pg", T, axis, optimize=True)                      # j for a unit field along the axis
    flux = (jb @ nvec).reshape(Rg.shape)
    w2 = np.outer(wr, wz)
    prof = (flux * wz[None, :]).sum(axis=1) * CURRENT_AU_TO_NA_PER_T       # dI/dr (nA/T per bohr)
    tot = float((flux * w2).sum()) * CURRENT_AU_TO_NA_PER_T
    dia = float((np.where(flux > 0, flux, 0) * w2).sum()) * CURRENT_AU_TO_NA_PER_T
    para = float((np.where(flux < 0, flux, 0) * w2).sum()) * CURRENT_AU_TO_NA_PER_T
    return {"total_nA_T": tot, "diatropic_nA_T": dia, "paratropic_nA_T": para,
            "profile_r_bohr": rr.tolist(), "profile_dI_dr_nA_T_per_bohr": prof.tolist()}


def plane_field(J, origin, e1, e2, axis, half=8.0, n=81):
    """In-plane components of j (unit field along ``axis``) on a square grid of the plane origin + s e1 + t e2."""
    origin, e1, e2, axis = (np.asarray(v, float) for v in (origin, e1, e2, axis))
    s = np.linspace(-half, half, n)
    S, Tt = np.meshgrid(s, s, indexing="xy")
    P = origin[None, :] + S.reshape(-1)[:, None] * e1 + Tt.reshape(-1)[:, None] * e2
    T = J.tensor(P)
    jb = np.einsum("pgt,t->pg", T, axis / np.linalg.norm(axis), optimize=True)
    return {"s_bohr": s, "j1": (jb @ e1).reshape(S.shape), "j2": (jb @ e2).reshape(S.shape),
            "jn": (jb @ np.cross(e1, e2)).reshape(S.shape)}


def draw_current(field, atoms2d, path, title=""):
    """Streamlines of the electric current density (-j) coloured by its modulus, atoms projected."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    s = field["s_bohr"] * 0.529177210903
    u, v = -field["j1"], -field["j2"]
    mag = np.hypot(u, v)
    fig, ax = plt.subplots(figsize=(6.4, 6.0))
    im = ax.imshow(np.log10(mag + 1e-8), extent=[s[0], s[-1], s[0], s[-1]], origin="lower", cmap="magma",
                   vmin=np.log10(mag.max()) - 3, vmax=np.log10(mag.max()))
    ax.streamplot(s, s, u, v, color="w", density=1.6, linewidth=0.6, arrowsize=0.7)
    for sym, x, y in atoms2d:
        ax.plot(x, y, "o", color="#2FB344", ms=4)
        ax.text(x, y, sym, color="w", fontsize=7, ha="left", va="bottom")
    fig.colorbar(im, ax=ax, fraction=0.046, label="log10 |J| (au per au field)")
    ax.set_xlabel("A"); ax.set_ylabel("A"); ax.set_title(title or "induced current density (field toward viewer)")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def animate_current(field, atoms2d, path, frames=96, particles=1000, seed=1, step=0.5, size=720, life=40,
                    mp4=True):
    """Animation of the flow of the induced current: tracer particles carried by the in-plane current (-j for the
    motion of the electrons' charge flow as drawn by GIMIC), with fading trails, over log|j|.

    Writes a GIF at ``path`` and, when ffmpeg is on the PATH and ``mp4`` is true, an MP4 next to it (smaller and
    sharper, for talks). The background is drawn once; particles live ``life`` frames and are reborn where the
    current is strong, so the picture does not empty out.
    """
    import shutil
    import subprocess
    import tempfile
    from matplotlib import colormaps
    from PIL import Image, ImageDraw
    from scipy.interpolate import RegularGridInterpolator
    s = field["s_bohr"]
    u, v = -field["j1"], -field["j2"]
    mag = np.hypot(u, v)
    h = s[1] - s[0]
    scale = step * h / max(np.percentile(mag, 99), 1e-12)
    iu = RegularGridInterpolator((s, s), u.T, bounds_error=False, fill_value=0.0)
    iv = RegularGridInterpolator((s, s), v.T, bounds_error=False, fill_value=0.0)
    rng = np.random.default_rng(seed)
    w = np.sqrt(mag).reshape(-1)
    w = w / w.sum()

    def spawn(n):
        k = rng.choice(mag.size, size=n, p=w)
        y2, x2 = np.unravel_index(k, mag.shape)
        return np.stack([s[x2], s[y2]], axis=1) + rng.uniform(-0.5, 0.5, size=(n, 2)) * h

    # background: log10|j| over three decades, bicubic to the frame size, drawn once
    lg = np.log10(mag + 1e-12)
    top = lg.max()
    img = colormaps["magma"](np.clip((lg - (top - 3.0)) / 3.0, 0, 1))[::-1, :, :3]
    bg = np.asarray(Image.fromarray((img * 255).astype(np.uint8)).resize((size, size), Image.BICUBIC),
                    dtype=np.float32) * 0.55
    lo, hi = s[0], s[-1]

    def to_px(p, k=1):
        return np.stack([(p[:, 0] - lo) / (hi - lo) * size * k, (hi - p[:, 1]) / (hi - lo) * size * k], axis=1)

    A = 0.529177210903
    atoms_px = to_px(np.array([[x / A, y / A] for _, x, y in atoms2d]).reshape(-1, 2)) if atoms2d else []
    pos = spawn(particles)
    age = rng.integers(0, life, particles)
    trail = np.zeros((size, size), np.float32)
    colour = np.array([200, 245, 255], np.float32)
    warm = life
    out_frames = []
    for f in range(frames + warm):
        vel = np.stack([iu(pos), iv(pos)], axis=1) * scale
        new = pos + vel
        layer = Image.new("L", (2 * size, 2 * size), 0)
        d = ImageDraw.Draw(layer)
        a, b = to_px(pos, 2), to_px(new, 2)
        fade = np.clip(np.minimum(age, life - age) / 6.0, 0, 1)
        for (x0, y0), (x1, y1), fa in zip(a, b, fade):
            d.line((x0, y0, x1, y1), fill=int(255 * fa), width=4)
        seg = np.asarray(layer.resize((size, size), Image.BILINEAR), np.float32) / 255.0
        trail = np.maximum(trail * 0.93, seg)
        pos, age = new, age + 1
        dead = (age >= life) | (np.abs(pos) > hi).any(axis=1) | (np.hypot(vel[:, 0], vel[:, 1]) < 1e-3 * h)
        if dead.any():
            pos[dead] = spawn(int(dead.sum()))
            age[dead] = 0
        if f < warm:
            continue
        fr = bg * (1 - trail[..., None]) + colour * trail[..., None]
        im = Image.fromarray(fr.clip(0, 255).astype(np.uint8))
        dd = ImageDraw.Draw(im)
        for x, y in atoms_px:
            dd.ellipse((x - 5, y - 5, x + 5, y + 5), fill=(47, 179, 68), outline=(255, 255, 255))
        out_frames.append(im)
    gif = [fr_.resize((size * 2 // 3, size * 2 // 3), Image.BILINEAR).quantize(colors=128, method=Image.MEDIANCUT)
           for fr_ in out_frames]
    gif[0].save(path, save_all=True, append_images=gif[1:], duration=50, loop=0)
    if mp4 and shutil.which("ffmpeg"):
        with tempfile.TemporaryDirectory() as td:
            for k, fr_ in enumerate(out_frames):
                fr_.save(f"{td}/f{k:04d}.png")
            mp = str(path).rsplit(".", 1)[0] + ".mp4"
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "20", "-i", f"{td}/f%04d.png",
                            "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p", "-crf", "20", mp],
                           check=False)


# ------------------------------------------------------------------------------------------------ planes and cubes
BOHR_A = 0.529177210903


def _vec(t, scale=1.0):
    v = np.array([float(q) for q in t.replace(" ", "").split(",")], float)
    if v.shape != (3,):
        raise ValueError(f"three numbers expected, got {t!r}")
    return v * scale


def plane_frame(mol, spec=""):
    """(origin, e1, e2, normal) in bohr for a plane given as

        ''                       the best plane of the molecule (least squares), origin at its centroid
        'atoms:1,2,3[,...]'      the best plane through these atoms (three or more), origin at their centroid
        'points:x,y,z;x,y,z;x,y,z'      through three points (angstrom), origin at the first point
        'vectors:ox,oy,oz;ax,ay,az;bx,by,bz'   origin (angstrom) and two vectors that lie in the plane

    e1 is along the first in-plane direction (second point - first point, or the first vector), e2 = n x e1."""
    X = mol.atom_coords()
    spec = (spec or "").strip()
    kind, _, rest = spec.partition(":")
    kind = kind.lower()
    if not spec or kind == "atoms":
        idx = [int(q) - 1 for q in rest.replace(" ", "").split(",") if q] if spec else list(range(mol.natm))
        if len(idx) < 3 and spec:
            raise ValueError("atoms: needs at least three atoms")
        Y = X[idx]
        cen = Y.mean(axis=0)
        w, V = np.linalg.eigh((Y - cen).T @ (Y - cen))
        n = V[:, 0]
        e1 = (Y[1] - Y[0]) if spec else V[:, 2]
    elif kind == "points":
        p = [_vec(t, 1 / BOHR_A) for t in rest.split(";")]
        if len(p) != 3:
            raise ValueError("points: needs three points x,y,z;x,y,z;x,y,z (angstrom)")
        cen = p[0]
        e1 = p[1] - p[0]
        n = np.cross(e1, p[2] - p[0])
    elif kind == "vectors":
        p = [_vec(t) for t in rest.split(";")]
        if len(p) != 3:
            raise ValueError("vectors: needs origin;a;b (angstrom)")
        cen = p[0] / BOHR_A
        e1 = p[1]
        n = np.cross(p[1], p[2])
    else:
        raise ValueError(f"unknown plane {spec!r}: use atoms:i,j,k  points:...  vectors:...")
    if np.linalg.norm(n) < 1e-10:
        raise ValueError("the points/vectors of the plane are collinear")
    n = n / np.linalg.norm(n)
    e1 = e1 - n * (e1 @ n)
    e1 /= np.linalg.norm(e1)
    return cen, e1, np.cross(n, e1), n


def plane_map(J, origin, e1, e2, normal, field, half=8.0, n=91, height=0.0, definition=""):
    """The current density on a plane as a CATRINA plane map (the form of catrina.planeio): grids J_u, J_v
    (in-plane components), J_n (normal component), J_abs (|J|) and J_inplane, for a unit field along ``field``.
    Re-openable in the interface and exportable to CSV, gnuplot, cube and VTK (catrina.fieldops)."""
    origin = np.asarray(origin, float) + height * np.asarray(normal, float)
    s = np.linspace(-half, half, n)
    Sg, Tg = np.meshgrid(s, s, indexing="xy")
    P = origin[None, :] + Sg.reshape(-1)[:, None] * e1 + Tg.reshape(-1)[:, None] * e2
    T = J.tensor(P)
    f = np.asarray(field, float) / np.linalg.norm(field)
    jb = np.einsum("pgt,t->pg", T, f, optimize=True)
    ju, jv, jn = (jb @ e1).reshape(Sg.shape), (jb @ e2).reshape(Sg.shape), (jb @ normal).reshape(Sg.shape)
    return {"definition": definition or "current-density plane", "spec": "",
            "origin_bohr": origin.tolist(), "u": np.asarray(e1).tolist(), "v": np.asarray(e2).tolist(),
            "normal": np.asarray(normal).tolist(), "x_bohr": s.tolist(), "y_bohr": s.tolist(),
            "grids": {"J_u": ju, "J_v": jv, "J_n": jn, "J_abs": np.sqrt(ju ** 2 + jv ** 2 + jn ** 2),
                      "J_inplane": np.hypot(ju, jv)},
            "units": {k: "au (current density per au field)" for k in ("J_u", "J_v", "J_n", "J_abs", "J_inplane")},
            "field_direction": f.tolist(), "annotations": {}}


def cube_field(J, mol, field, spacing=0.3, margin=4.0, block=4096):
    """J (unit field along ``field``) on a 3D grid around the molecule: (origin, step vectors, values (n1,n2,n3,3))."""
    X = mol.atom_coords()
    lo, hi = X.min(axis=0) - margin, X.max(axis=0) + margin
    n = np.maximum(np.ceil((hi - lo) / spacing).astype(int) + 1, 2)
    axes = [np.linspace(lo[k], lo[k] + spacing * (n[k] - 1), n[k]) for k in range(3)]
    G = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    f = np.asarray(field, float) / np.linalg.norm(field)
    out = np.empty((len(G), 3))
    for i0 in range(0, len(G), block):
        out[i0:i0 + block] = np.einsum("pgt,t->pg", J.tensor(G[i0:i0 + block]), f, optimize=True)
    return lo, np.eye(3) * spacing, out.reshape(tuple(n) + (3,))
