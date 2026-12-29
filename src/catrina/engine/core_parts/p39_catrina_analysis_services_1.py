# CATRINA engine, part p39_catrina_analysis_services_1: CATRINA analysis services: property grids on planes, cube files, atomic Laplacian | 1
# Executed by catrina/engine/core.py into the namespace of catrina.engine.core (original lines 51875-54652 of the single-file engine); not a module of its own. Edit it as part of core.
from __future__ import annotations

# ---------------------------------------------------------------------------------------
# CATRINA analysis services: property grids on planes, cube files, atomic Laplacian
# critical points and point probes.  They need only the density field of a state, so the
# analysis server (--analysis-server) runs them from the cached SCF/topology on request.
# ---------------------------------------------------------------------------------------

_CATRINA_PROPERTIES = {
    # key: (label, unit (atomic units), definition)
    "rho": ("Electron density", "e bohr^-3", "rho(r) of the analysed (positive-energy 4c) state"),
    "laplacian": ("Laplacian of rho", "e bohr^-5", "lap rho(r)"),
    "neg_laplacian": ("L = -Laplacian", "e bohr^-5", "L(r) = -lap rho(r); L > 0: charge concentration"),
    "grad_norm": ("|grad rho|", "e bohr^-4", "norm of the density gradient"),
    "G": ("Lagrangian kinetic energy density G", "Ha bohr^-3",
          "G(r) = 1/2 sum_i n_i |grad psi_i|^2 over the four spinor components"),
    "K": ("Hamiltonian kinetic energy density K", "Ha bohr^-3", "K(r) = G(r) - 1/4 lap rho(r)"),
    "V": ("Potential energy density V", "Ha bohr^-3",
          "V(r) = 1/4 lap rho(r) - 2 G(r) (non-relativistic local virial theorem)"),
    "H": ("Total energy density H", "Ha bohr^-3", "H(r) = G(r) + V(r) = 1/4 lap rho(r) - G(r)"),
    "ELF": ("Electron localization function", "dimensionless",
            "Becke-Edgecombe form 1/(1 + (D/D_h)^2) with D = sum_s [G_s - |grad rho_s|^2/(8 rho_s)], "
            "D_h = sum_s (3/10)(6 pi^2)^(2/3) rho_s^(5/3) (Kohout-Savin spin-polarized form); the spin channels "
            "s = +/- are taken along the local magnetization: rho_s = (rho +/- |m|)/2, G_s = (G +/- m^.t)/2; "
            "closed shell (m = 0): D = G - |grad rho|^2/(8 rho), D_h = (3/10)(3 pi^2)^(2/3) rho^(5/3)"),
    "LOL": ("Localized-orbital locator", "dimensionless",
            "Schmider-Becke LOL = t/(1+t), t = D_0/G, D_0 = (3/10)(3 pi^2)^(2/3) rho^(5/3) (spin-polarized: "
            "(3/10)(6 pi^2)^(2/3) sum_s rho_s^(5/3) with rho_s = (rho +/- |m|)/2)"),
    "RDG": ("Reduced density gradient s (NCI)", "dimensionless", "s = |grad rho| / (2 (3 pi^2)^(1/3) rho^(4/3))"),
    "sign_lambda2_rho": ("sign(lambda_2) rho (NCI)", "e bohr^-3",
                         "rho times the sign of the middle eigenvalue of the density Hessian"),
    "IRI": ("Interaction region indicator", "a.u.", "IRI = |grad rho| / rho^1.1 (Lu & Chen 2021)"),
    "IGMH": ("IGMH delta g", "e bohr^-4",
             "sum_A |grad(w_A rho)| - |grad rho| with Hirshfeld weights of free-atom densities (Lu & Chen 2022)"),
    "ESP": ("Molecular electrostatic potential", "Ha e^-1",
            "sum_A Z_A f_A(|r-R_A|) - int rho(r')/|r-r'| dr' (finite Gaussian nuclei; 4c density with the RKB small "
            "component)"),
    "spin_density": ("Spin magnetization density |m|", "e bohr^-3",
                     "|m(r)|, m = psi^+ Sigma psi over the large and small components (zero for closed shells)"),
    "spin_density_axis": ("Spin density along M", "e bohr^-3",
                          "m(r).M_hat, M_hat = direction of the molecular magnetization: the relativistic counterpart "
                          "of rho_alpha - rho_beta"),
    "m_x": ("Spin magnetization m_x", "e bohr^-3", "x component of m(r) = psi^+ Sigma psi"),
    "m_y": ("Spin magnetization m_y", "e bohr^-3", "y component of m(r)"),
    "m_z": ("Spin magnetization m_z", "e bohr^-3", "z component of m(r)"),
}


def _catrina_spin_axis(field):
    """Direction of the molecular magnetization of the field's state (unit vector), or z if it vanishes."""
    ax = getattr(field, "_catrina_spin_axis", None)
    if ax is not None:
        return ax
    try:
        from pyscf.dft import gen_grid
        g = gen_grid.Grids(field.mol); g.level = 3; g.build()
        M = np.zeros(3)
        for i0 in range(0, len(g.coords), 16384):
            M += g.weights[i0:i0 + 16384] @ field.spin_fields(g.coords[i0:i0 + 16384])["m"]
        n = float(np.linalg.norm(M))
        ax = M / n if n > 1e-8 else np.array([0.0, 0.0, 1.0])
    except Exception:
        ax = np.array([0.0, 0.0, 1.0])
    field._catrina_spin_axis = ax
    return ax


def _catrina_property_values(field, P, props, block=8192):
    """Values of the requested properties at the points P (bohr), in atomic units.

    Returns {key: array}.  One pass per block evaluates only what the request needs: rho;
    rho and lap rho; rho, gradient and lap rho; plus G for the energy densities and ELF.
    """
    props = [p for p in props if p in _CATRINA_PROPERTIES]
    if not props:
        raise ValueError("no known property requested; known: " + ", ".join(_CATRINA_PROPERTIES))
    P = np.asarray(P, float).reshape(-1, 3)
    need_g = any(p in ("grad_norm", "ELF", "RDG", "IRI", "IGMH") for p in props)
    need_l = any(p in ("laplacian", "neg_laplacian", "K", "V", "H") for p in props)
    need_t = any(p in ("G", "K", "V", "H", "ELF", "LOL") for p in props)
    need_h = "sign_lambda2_rho" in props
    from catrina.engine import density_descriptors as _dd
    out = {p: np.empty(len(P)) for p in props}
    for i0 in range(0, len(P), block):
        Q = P[i0:i0 + block]
        sl = slice(i0, i0 + len(Q))
        gn = lap = G = None
        hess = None
        if need_h:
            rho, grad, hess, lap = field.derivatives(Q)
            rho = np.asarray(rho, float); grad = np.asarray(grad, float); gn = np.linalg.norm(grad, axis=1)
        elif need_g:
            rho, grad = _qtaim_eval_gradient(field, Q, "catrina.property_grid")
            gn = np.linalg.norm(grad, axis=1)
            if need_l:
                _, lap = _qtaim_eval_laplacian(field, Q, "catrina.property_grid")
        elif need_l:
            rho, lap = _qtaim_eval_laplacian(field, Q, "catrina.property_grid")
        else:
            rho = _qtaim_eval_scalar(field, Q, "catrina.property_grid")
        if need_t:
            G = np.asarray(field.kinetic_density_values(Q), float)[:, 0]
        rho = np.asarray(rho, float)
        sf = None
        if any(p in ("spin_density", "spin_density_axis", "m_x", "m_y", "m_z", "ELF", "LOL") for p in props) and hasattr(field, "spin_fields"):
            sf = field.spin_fields(Q, gradients=("ELF" in props))
        for p in props:
            if p == "rho":
                out[p][sl] = rho
            elif p == "laplacian":
                out[p][sl] = lap
            elif p == "neg_laplacian":
                out[p][sl] = -lap
            elif p == "grad_norm":
                out[p][sl] = gn
            elif p == "G":
                out[p][sl] = G
            elif p == "K":
                out[p][sl] = G - 0.25 * lap
            elif p == "V":
                out[p][sl] = 0.25 * lap - 2.0 * G
            elif p == "H":
                out[p][sl] = 0.25 * lap - G
            elif p == "ELF":
                r = np.maximum(rho, 1e-300)
                D = np.maximum(G - gn * gn / (8.0 * r), 0.0)
                Dh = 0.3 * (3.0 * np.pi ** 2) ** (2.0 / 3.0) * r ** (5.0 / 3.0)
                if sf is not None:
                    mm = np.linalg.norm(sf["m"], axis=1)
                    pol = mm > 1e-10 * r
                    if np.any(pol):
                        nh = sf["m"][pol] / mm[pol, None]
                        gabs = np.einsum("pk,pdk->pd", nh, sf["grad_m"][pol])       # grad |m|
                        nt = np.einsum("pk,pk->p", nh, sf["t"][pol])
                        Dp = np.zeros(int(pol.sum())); Dhp = np.zeros(int(pol.sum()))
                        for sgn in (1.0, -1.0):
                            rs = np.maximum(0.5 * (rho[pol] + sgn * mm[pol]), 1e-300)
                            gs = 0.5 * (G[pol] + sgn * nt)
                            gr = 0.5 * (sf["grad_rho"][pol] + sgn * gabs)
                            Dp += np.maximum(gs - np.einsum("pd,pd->p", gr, gr) / (8.0 * rs), 0.0)
                            Dhp += 0.3 * (6.0 * np.pi ** 2) ** (2.0 / 3.0) * rs ** (5.0 / 3.0)
                        D = D.copy(); Dh = Dh.copy()
                        D[pol] = Dp; Dh[pol] = Dhp
                elf = 1.0 / (1.0 + (D / np.maximum(Dh, 1e-300)) ** 2)
                out[p][sl] = np.where(rho > 1e-10, elf, 0.0)
            elif p == "LOL":
                rs = None
                if sf is not None:
                    mm = np.linalg.norm(sf["m"], axis=1)
                    if np.any(mm > 1e-10 * np.maximum(rho, 1e-300)):
                        rs = (0.5 * (rho + mm), 0.5 * (rho - mm))
                out[p][sl] = _dd.lol(rho, G, rs)
            elif p == "RDG":
                out[p][sl] = _dd.reduced_density_gradient(rho, gn)
            elif p == "sign_lambda2_rho":
                out[p][sl] = _dd.sign_lambda2_rho(rho, np.asarray(hess, float))
            elif p == "IRI":
                out[p][sl] = _dd.iri(rho, gn)
            elif p == "IGMH":
                out[p][sl] = _dd.igmh(field.mol, Q, rho, np.asarray(grad, float))
            elif p == "ESP":
                if hasattr(field, "electrostatic_potential"):
                    out[p][sl] = field.electrostatic_potential(Q)
                else:
                    out[p][sl] = _dd.electrostatic_potential(field.mol, Q, dm4=field.dm, c=field.c)
            elif p in ("m_x", "m_y", "m_z"):
                out[p][sl] = sf["m"][:, "xyz".index(p[-1])] if sf is not None else 0.0
            elif p == "spin_density":
                out[p][sl] = np.linalg.norm(sf["m"], axis=1) if sf is not None else 0.0
            elif p == "spin_density_axis":
                out[p][sl] = (sf["m"] @ _catrina_spin_axis(field)) if sf is not None else 0.0
    return out


def _catrina_b64(a):
    a = np.ascontiguousarray(np.asarray(a, np.float32))
    return {"shape": list(a.shape), "dtype": "float32", "b64": base64.b64encode(a.tobytes()).decode("ascii")}


def _catrina_plane_grid(field, mol, records, bond_paths, spec, props, args, extent="auto", ngrid=240, window=None):
    """Property grids on the plane ``spec`` (plane grammar of --laplacian-plane).

    The window is chosen as for the Laplacian maps (square, anchors and nearby nuclei plus
    2 A) unless ``extent`` (half-width in A) is given.  Returns plane frame, grids (float32,
    atomic units) and the nuclei/CPs/bond paths near the plane, all in plane coordinates.
    """
    pl = _qtaim_plane_from_spec(spec, mol, records, args)
    X = np.asarray(mol.atom_coords(), float)
    o, u, v, w = (np.asarray(pl[k], float) for k in ("origin", "u", "v", "normal"))
    A = CODATA2018_BOHR_IN_ANGSTROM
    if extent is None or str(extent).lower() == "auto":
        near = np.abs((X - o) @ w) < 0.5 / A
        pts2 = [np.array([(p - o) @ u, (p - o) @ v]) for _, p in pl.get("anchors", [])]
        pts2 += [np.array([(X[i] - o) @ u, (X[i] - o) @ v]) for i in np.flatnonzero(near)]
        P2 = np.asarray(pts2) if pts2 else np.zeros((1, 2))
        margin = 2.0 / A
        xmin, ymin = P2.min(axis=0) - margin
        xmax, ymax = P2.max(axis=0) + margin
        half = max(xmax - xmin, ymax - ymin) / 2.0
        cx, cy = (xmin + xmax) / 2.0, (ymin + ymax) / 2.0
    else:
        half = float(extent) / A
        cx = cy = 0.0
    n = max(24, min(1200, int(ngrid)))
    if window is not None:
        # an explicit rectangle [x0, x1, y0, y1] (bohr, plane coordinates): the interface zooms
        # in and re-evaluates only the visible part, so a zoomed map keeps its resolution
        x0, x1, y0, y1 = (float(t) for t in window)
        if not (x1 > x0 and y1 > y0):
            raise ValueError("window must be [x0, x1, y0, y1] with x1 > x0 and y1 > y0")
        aspect = (y1 - y0) / (x1 - x0)
        nx = n if aspect <= 1 else max(24, int(round(n / aspect)))
        ny = n if aspect >= 1 else max(24, int(round(n * aspect)))
        gx = np.linspace(x0, x1, nx)
        gy = np.linspace(y0, y1, ny)
    else:
        gx = np.linspace(cx - half, cx + half, n)
        gy = np.linspace(cy - half, cy + half, n)
    GX, GY = np.meshgrid(gx, gy)
    P = o[None, :] + GX.reshape(-1, 1) * u[None, :] + GY.reshape(-1, 1) * v[None, :]
    t0 = time.perf_counter()
    want_vec = "grad_vec" in props
    props = [p for p in props if p != "grad_vec"] or ["rho"]
    vals = _catrina_property_values(field, P, props)
    if want_vec:
        # in-plane components of grad rho (analytic): the projection of the 3D gradient on the
        # plane, i.e. the 2D gradient of rho restricted to the plane
        gu = np.empty(len(P)); gw = np.empty(len(P))
        for i0 in range(0, len(P), 8192):
            _, g = _qtaim_eval_gradient(field, P[i0:i0 + 8192], "catrina.property_grid")
            g = np.asarray(g, float).reshape(-1, 3)
            gu[i0:i0 + len(g)] = g @ u
            gw[i0:i0 + len(g)] = g @ v
        vals["grad_u"] = gu
        vals["grad_v"] = gw
    data = {"origin": o, "u": u, "v": v, "normal": w, "x_bohr": gx, "y_bohr": gy}
    ann = _qtaim_laplacian_map_annotations(mol, records, bond_paths, data,
                                           tol_A=float(getattr(args, "laplacian_map_cp_tolerance", 0.25)),
                                           rings=getattr(args, "_qtaim_critical_rings", None))
    return {"definition": pl["definition"], "spec": str(spec),
            "origin_bohr": o.tolist(), "u": u.tolist(), "v": v.tolist(), "normal": w.tolist(),
            "x_bohr": gx.tolist(), "y_bohr": gy.tolist(),
            "anchors": [[lab, np.asarray(p, float).tolist()] for lab, p in pl.get("anchors", [])],
            "grids": {k: _catrina_b64(vals[k].reshape(GX.shape)) for k in vals},
            "units": {k: _CATRINA_PROPERTIES[k][1] if k in _CATRINA_PROPERTIES else "e bohr^-4" for k in vals},
            "annotations": ann, "points": int(len(P)), "eval_seconds": time.perf_counter() - t0}


def _catrina_write_cube(field, mol, prop, path, spacing=0.2, padding=4.0, max_points_per_axis=200, title=""):
    """Gaussian cube file of one property on a box around the nuclei (bohr, atomic units).

    Box: the nuclei plus ``padding`` bohr on every side; spacing ``spacing`` bohr, coarsened
    if an axis would exceed ``max_points_per_axis``.  Point order: x outer, y, z inner, six
    values per line (Gaussian cube convention).  Returns a description of the grid.
    """
    Z = np.asarray([mol.atom_charge(i) for i in range(mol.natm)], int)
    X = np.asarray(mol.atom_coords(), float)
    lo = X.min(axis=0) - float(padding)
    hi = X.max(axis=0) + float(padding)
    h = float(spacing)
    n = np.maximum(2, np.ceil((hi - lo) / h).astype(int) + 1)
    if n.max() > max_points_per_axis:
        h = float((hi - lo).max() / (max_points_per_axis - 1))
        n = np.maximum(2, np.ceil((hi - lo) / h).astype(int) + 1)
    gx, gy, gz = (lo[k] + h * np.arange(n[k]) for k in range(3))
    G = np.stack(np.meshgrid(gx, gy, gz, indexing="ij"), axis=-1).reshape(-1, 3)
    t0 = time.perf_counter()
    vals = _catrina_property_values(field, G, [prop])[prop]
    real = [i for i in range(mol.natm) if Z[i] > 0]
    label, unit, _ = _CATRINA_PROPERTIES[prop]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="ascii") as fh:
        fh.write(f"{title or 'CATRINA'} {prop}\n")
        fh.write(f"{label} ({unit}); {PROGRAM_NAME} {PROGRAM_VERSION}; bohr\n")
        fh.write(f"{len(real):5d} {lo[0]:12.6f} {lo[1]:12.6f} {lo[2]:12.6f}\n")
        for k in range(3):
            e = [0.0, 0.0, 0.0]
            e[k] = h
            fh.write(f"{n[k]:5d} {e[0]:12.6f} {e[1]:12.6f} {e[2]:12.6f}\n")
        for i in real:
            fh.write(f"{int(Z[i]):5d} {float(Z[i]):12.6f} {X[i, 0]:12.6f} {X[i, 1]:12.6f} {X[i, 2]:12.6f}\n")
        V = vals.reshape(n[0], n[1], n[2])
        for ix in range(n[0]):
            for iy in range(n[1]):
                row = V[ix, iy]
                for j0 in range(0, len(row), 6):
                    fh.write(" ".join(f"{x:13.5E}" for x in row[j0:j0 + 6]) + "\n")
    return {"path": str(path), "property": prop, "unit": unit, "origin_bohr": lo.tolist(), "spacing_bohr": h,
            "shape": [int(x) for x in n], "points": int(len(G)), "eval_seconds": time.perf_counter() - t0,
            "min": float(np.min(vals)), "max": float(np.max(vals))}


def _catrina_read_cube(path):
    """(origin, axes(3x3), values[nx,ny,nz], atoms[(Z,x,y,z)]) of a Gaussian cube file (bohr)."""
    with open(path, "r", encoding="ascii", errors="replace") as fh:
        fh.readline(); fh.readline()
        t = fh.readline().split()
        nat = int(t[0]); org = np.array([float(x) for x in t[1:4]])
        ns, axes = [], []
        for _ in range(3):
            t = fh.readline().split()
            ns.append(int(t[0])); axes.append([float(x) for x in t[1:4]])
        atoms = []
        for _ in range(abs(nat)):
            t = fh.readline().split()
            atoms.append((int(t[0]), float(t[2]), float(t[3]), float(t[4])))
        if nat < 0:
            fh.readline()
        vals = np.array(fh.read().split(), float)
    n = [abs(x) for x in ns]
    return org, np.asarray(axes), vals.reshape(n), atoms


def _catrina_fibonacci_sphere(n):
    k = np.arange(n) + 0.5
    phi = np.arccos(1.0 - 2.0 * k / n)
    th = np.pi * (1.0 + 5.0 ** 0.5) * k
    return np.column_stack([np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)])


def _catrina_negative_laplacian(field, P):
    return -np.asarray(_qtaim_eval_laplacian(field, np.asarray(P, float).reshape(-1, 3),
                                             "catrina.laplacian_cps")[1], float)


def _catrina_L_derivatives(field, P, h):
    """L = -lap rho, its gradient and Hessian at the points P by central differences of the
    analytic Laplacian (19-point stencil, step h per point)."""
    P = np.asarray(P, float).reshape(-1, 3)
    h = np.asarray(h, float).reshape(-1)
    m = len(P)
    E = np.eye(3)
    offs = [np.zeros(3)] + [s * E[i] for i in range(3) for s in (1.0, -1.0)]
    pairs = [(i, j) for i in range(3) for j in range(i + 1, 3)]
    for i, j in pairs:
        for si in (1.0, -1.0):
            for sj in (1.0, -1.0):
                offs.append(si * E[i] + sj * E[j])
    offs = np.asarray(offs)                                   # 19 x 3
    Q = P[:, None, :] + h[:, None, None] * offs[None, :, :]
    Lq = _catrina_negative_laplacian(field, Q.reshape(-1, 3)).reshape(m, len(offs))
    L0 = Lq[:, 0]
    g = np.empty((m, 3))
    H = np.empty((m, 3, 3))
    for i in range(3):
        lp, lm = Lq[:, 1 + 2 * i], Lq[:, 2 + 2 * i]
        g[:, i] = (lp - lm) / (2.0 * h)
        H[:, i, i] = (lp - 2.0 * L0 + lm) / (h * h)
    k = 7
    for i, j in pairs:
        lpp, lpm, lmp, lmm = Lq[:, k], Lq[:, k + 1], Lq[:, k + 2], Lq[:, k + 3]
        k += 4
        H[:, i, j] = H[:, j, i] = (lpp - lpm - lmp + lmm) / (4.0 * h * h)
    return L0, g, H


def _catrina_laplacian_cps(field, mol, records, atoms, args=None, include_core=False, ndir=194, nrad=140,
                           max_iter=60):
    """Critical points of L(r) = -lap rho(r) in the valence shell of the given atoms.

    For each atom A: L is scanned along ``ndir`` directions (Fibonacci sphere) on a
    geometric radial grid out to 0.75 of the nearest-neighbour distance (2.5 bohr for an
    isolated atom); the local extrema of L along each ray (only those of the outermost,
    valence, shell unless ``include_core``) seed Newton iterations on grad L = 0, with grad L
    and the Hessian of L from central differences of the analytic Laplacian.  A converged
    point is kept if it lies inside the scanned sphere and an ascent of rho from it ends at
    A (it belongs to the basin of A).  Type from the eigenvalues of the Hessian of L:
    (3,-3) maximum of L = charge concentration (CC), (3,+3) minimum = charge depletion
    (CD), (3,-1) and (3,+1) saddles.  A CC within 30 degrees of a bond path direction of A is
    'bonded', otherwise 'nonbonded' (lone-pair-like).
    """
    X_all = np.asarray(mol.atom_coords(), float)
    Z_all = np.asarray([mol.atom_charge(i) for i in range(mol.natm)], int)
    labels = [f"{mol.atom_pure_symbol(i)}{i + 1}" for i in range(mol.natm)]
    attractors = [i for i in range(mol.natm)]
    bonded = {i: [] for i in range(mol.natm)}
    for r in records or []:
        if r.get("type") == "BCP" and r.get("atoms") is not None:
            a, b = int(r["atoms"][0]), int(r["atoms"][1])
            p = np.asarray(r["position_bohr"], float)
            bonded.setdefault(a, []).append((b, p)); bonded.setdefault(b, []).append((a, p))
    dirs = _catrina_fibonacci_sphere(int(ndir))
    out = {"schema": "catrina-laplacian-cps-v1", "atoms": {}, "definition": (
        "critical points of L = -lap rho; (3,-3) charge concentration (CC), (3,+3) charge depletion (CD), "
        "(3,-1)/(3,+1) saddles; valence shell" + ("" if not include_core else " and inner shells"))}
    for A in atoms:
        A = int(A)
        R = X_all[A]
        others = [i for i in range(mol.natm) if i != A and Z_all[i] > 0]
        dnn = min((float(np.linalg.norm(X_all[i] - R)) for i in others), default=3.4)
        r_max = 0.75 * dnn
        r_min = 0.02 if Z_all[A] > 2 else 0.05
        rad = np.geomspace(r_min, r_max, int(nrad))
        Pr = R[None, None, :] + rad[None, :, None] * dirs[:, None, :]
        L = _catrina_negative_laplacian(field, Pr.reshape(-1, 3)).reshape(len(dirs), len(rad))
        seeds = []
        for d in range(len(dirs)):
            prof = L[d]
            mx = [k for k in range(1, len(rad) - 1) if prof[k] > prof[k - 1] and prof[k] >= prof[k + 1]]
            mn = [k for k in range(1, len(rad) - 1) if prof[k] < prof[k - 1] and prof[k] <= prof[k + 1]]
            if not include_core and mx:
                # valence shell: the outermost maximum of L along the ray (VSCC) and the
                # minima beyond it (valence-shell charge depletion); saddles of the VSCC are
                # reached by the Newton iterations started at the maxima
                outer = mx[-1]
                mx = [outer]
                mn = [k for k in mn if k > outer]
            for k in mx + mn:
                seeds.append(Pr[d, k])
        rec_atom = {"label": labels[A], "Z": int(Z_all[A]), "scan_radius_bohr": r_max, "seeds": len(seeds), "cps": []}
        if not seeds:
            out["atoms"][labels[A]] = rec_atom
            continue
        S = np.asarray(seeds, float)
        conv = np.zeros(len(S), bool)
        for _ in range(int(max_iter)):
            r = np.linalg.norm(S - R, axis=1)
            h = np.clip(1e-3 * r, 2e-4, 2e-3)
            L0, g, H = _catrina_L_derivatives(field, S, h)
            step = np.zeros_like(S)
            for i in range(len(S)):
                if conv[i]:
                    continue
                scale = max(1.0, abs(float(L0[i])))
                if float(np.linalg.norm(g[i])) < 1e-6 * scale / max(r[i], 0.05):
                    conv[i] = True                  # converged here: the point is not moved
                    continue
                try:
                    w_, V_ = np.linalg.eigh(0.5 * (H[i] + H[i].T))
                    # Newton step in the eigenbasis (toward a CP of any signature); directions of
                    # (near-)zero curvature, e.g. along a critical ring, are not stepped along
                    gi = V_.T @ g[i]
                    big = np.abs(w_) > 1e-6 * max(float(np.abs(w_).max()), 1e-300)
                    st = -V_ @ np.where(big, gi / np.where(big, w_, 1.0), 0.0)
                except np.linalg.LinAlgError:
                    st = -g[i] * 1e-3
                lim = 0.15 * max(r[i], 0.05)
                nrm = float(np.linalg.norm(st))
                if nrm > lim:
                    st *= lim / nrm
                if nrm < 1e-9:
                    conv[i] = True
                    continue
                step[i] = st
            S = S + step
            if np.all(conv):
                break
        # same stencil as the iterations (a different step moves the zero of the FD gradient by
        # its O(h^2) truncation error, about 1e-5 bohr near a valence-shell CC)
        L0, g, H = _catrina_L_derivatives(field, S, np.clip(1e-3 * np.linalg.norm(S - R, axis=1), 2e-4, 2e-3))
        keep = []
        for i in range(len(S)):
            ri = float(np.linalg.norm(S[i] - R))
            if not conv[i] or ri > 1.02 * r_max or ri < 0.5 * r_min:
                continue
            if float(np.linalg.norm(g[i])) > 1e-4 * max(1.0, abs(float(L0[i]))) / max(ri, 0.05):
                continue                            # not a critical point after all
            if any(float(np.linalg.norm(S[i] - S[j])) < 2e-3 for j in keep):
                continue
            keep.append(i)
        if keep:
            # basin membership: steepest ascent of rho from each candidate
            Q = S[keep].copy()
            owner = np.full(len(Q), -1)
            for _ in range(600):
                act = owner < 0
                if not act.any():
                    break
                _, gr = _qtaim_eval_gradient(field, Q[act], "catrina.laplacian_cps.ascent")
                nr = np.linalg.norm(gr, axis=1)
                dist = np.linalg.norm(Q[act][:, None, :] - X_all[None, attractors, :], axis=2)
                near = dist.min(axis=1)
                step = np.minimum(0.04, 0.5 * near)[:, None] * gr / np.maximum(nr, 1e-300)[:, None]
                Qa = Q[act] + step
                Q[act] = Qa
                dist = np.linalg.norm(Qa[:, None, :] - X_all[None, attractors, :], axis=2)
                idx = np.flatnonzero(act)
                hit = dist.min(axis=1) < 0.05
                owner[idx[hit]] = np.asarray(attractors)[dist[hit].argmin(axis=1)]
            for kk, i in enumerate(keep):
                if owner[kk] != A:
                    continue
                w_, V_ = np.linalg.eigh(0.5 * (H[i] + H[i].T))
                sig = int(np.sum(np.sign(w_)))
                kind = {-3: "CC", 3: "CD", -1: "saddle(3,-1)", 1: "saddle(3,+1)"}.get(sig, "degenerate")
                d = S[i] - R
                ri = float(np.linalg.norm(d))
                tag = None
                best = None
                for (b, pb) in bonded.get(A, []):
                    db = pb - R
                    ang = float(np.degrees(np.arccos(np.clip(d @ db / (ri * np.linalg.norm(db) + 1e-300), -1, 1))))
                    if best is None or ang < best[0]:
                        best = (ang, labels[b])
                if kind == "CC":
                    tag = "bonded" if best is not None and best[0] <= 30.0 else "nonbonded"
                rho_i = float(_qtaim_eval_scalar(field, S[i:i + 1], "catrina.laplacian_cps")[0])
                rec_atom["cps"].append({
                    "id": f"{labels[A]}_LCP_{len(rec_atom['cps']) + 1:02d}", "type": kind,
                    "signature": sig, "bonding": tag,
                    "nearest_bond": None if best is None else {"atom": best[1], "angle_deg": best[0]},
                    "position_bohr": S[i].tolist(),
                    "position_angstrom": (S[i] * CODATA2018_BOHR_IN_ANGSTROM).tolist(),
                    "r_bohr": ri, "L_au": float(L0[i]), "laplacian_au": -float(L0[i]),
                    "L_e_per_A5": float(L0[i]) * _LAP_AU_TO_E_PER_A5, "rho_au": rho_i,
                    "hessian_L_eigenvalues": [float(x) for x in w_],
                    "grad_L_norm": float(np.linalg.norm(g[i]))})
        rec_atom["cps"] = _catrina_collapse_degenerate_lcps(rec_atom["cps"])
        rec_atom["cps"].sort(key=lambda c: ({"CC": 0, "CC ring": 1, "CD": 2, "CD ring": 3}.get(c["type"], 4), -c["L_au"]))
        for n_, c in enumerate(rec_atom["cps"], 1):
            c["id"] = f"{labels[A]}_LCP_{n_:02d}"
        rec_atom["counts"] = {t: sum(1 for c in rec_atom["cps"] if c["type"] == t)
                              for t in ("CC", "CD", "saddle(3,-1)", "saddle(3,+1)", "CC ring", "CD ring", "saddle ring")}
        out["atoms"][labels[A]] = rec_atom
    return out


def _catrina_collapse_degenerate_lcps(cps, ratio=2e-3):
    """Merge the points of a degenerate (rank-2) critical ring of L into one record.

    With cylindrical symmetry (linear molecules) the critical points of L off the axis are
    circles: the curvature along the circle vanishes and Newton iterations started at
    different seeds stop at different points of the same circle.  A point whose smallest
    |eigenvalue| is below ``ratio`` times the largest is degenerate; degenerate points of the
    same atom with the same distance to the nucleus and the same L are one ring.  The record
    keeps one representative point, the number of points found on the ring and, from three
    or more points, the fitted centre, radius and normal of the circle.  Its type follows the
    two non-zero curvatures: 'CC ring' (both negative: a ring of charge concentration),
    'CD ring' (both positive) or 'saddle ring'.  A group is a ring only if it has three or
    more distinct points that lie on one circle (fitted in their plane); otherwise its points
    stay ordinary critical points (a flat region of L without symmetry is not a ring).
    """
    keep, deg = [], []
    for c in cps:
        w = np.abs(np.asarray(c["hessian_L_eigenvalues"], float))
        (deg if w.min() < ratio * max(w.max(), 1e-300) else keep).append(c)
    groups = []
    for c in deg:
        for g in groups:
            h = g[0]
            if (abs(h["r_bohr"] - c["r_bohr"]) < 3e-3 and abs(h["L_au"] - c["L_au"]) <= 1e-4 * abs(h["L_au"]) + 1e-6):
                g.append(c)
                break
        else:
            groups.append([c])
    for g in groups:
        P = np.asarray([x["position_bohr"] for x in g], float)
        circle = None
        spread = float(np.max(np.linalg.norm(P[:, None, :] - P[None, :, :], axis=2))) if len(g) > 1 else 0.0
        if len(g) >= 3 and spread > 0.05 * max(float(g[0]["r_bohr"]), 0.1):
            m = P.mean(axis=0)
            _, sv, vt = np.linalg.svd(P - m)
            e1, e2, nrm = vt[0], vt[1], vt[2]
            xy = np.column_stack(((P - m) @ e1, (P - m) @ e2))
            # algebraic (Kasa) circle fit in the plane of the points: x^2 + y^2 = a x + b y + c
            A_ = np.column_stack((xy, np.ones(len(xy))))
            sol, *_ = np.linalg.lstsq(A_, (xy ** 2).sum(axis=1), rcond=None)
            cx, cy = 0.5 * sol[0], 0.5 * sol[1]
            R2 = float(sol[2] + cx * cx + cy * cy)
            if R2 > 0:
                R = R2 ** 0.5
                ctr = m + cx * e1 + cy * e2
                dev = np.abs(np.linalg.norm(P - ctr, axis=1) - R)
                planar = float(sv[2]) / max(float(sv[0]), 1e-300)
                if dev.max() < 0.02 * R + 1e-4 and planar < 0.02:
                    circle = (ctr, R, nrm)
        if circle is None:
            # not a ring: keep the distinct points as ordinary critical points
            for c in g:
                if all(np.linalg.norm(np.asarray(c["position_bohr"]) - np.asarray(k["position_bohr"])) > 1e-3
                       for k in keep):
                    keep.append(c)
            continue
        rep = dict(g[0])
        w = np.asarray(rep["hessian_L_eigenvalues"], float)
        big = w[np.argsort(np.abs(w))[1:]]
        s2 = int(np.sum(np.sign(big)))
        rep["type"] = {-2: "CC ring", 2: "CD ring"}.get(s2, "saddle ring")
        rep["rank"] = 2
        rep["degenerate"] = True
        rep["points_found"] = len(g)
        rep["bonding"] = None
        rep["ring_center_bohr"] = circle[0].tolist()
        rep["ring_radius_bohr"] = float(circle[1])
        rep["ring_normal"] = circle[2].tolist()
        keep.append(rep)
    return keep


def _catrina_point_probe(field, P):
    """rho, gradient, Hessian (eigen-decomposed), lap rho, G and derived energy densities at points."""
    P = np.asarray(P, float).reshape(-1, 3)
    rho, g, H, lap = field.derivatives(P)
    G = np.asarray(field.kinetic_density_values(P), float)[:, 0]
    res = []
    for i in range(len(P)):
        w_, V_ = np.linalg.eigh(0.5 * (np.asarray(H[i]) + np.asarray(H[i]).T))
        res.append({"position_bohr": P[i].tolist(), "rho": float(rho[i]), "gradient": np.asarray(g[i]).tolist(),
                    "gradient_norm": float(np.linalg.norm(g[i])), "laplacian": float(lap[i]),
                    "hessian_eigenvalues": w_.tolist(), "G": float(G[i]), "K": float(G[i] - 0.25 * lap[i]),
                    "V": float(0.25 * lap[i] - 2.0 * G[i]), "H": float(0.25 * lap[i] - G[i])})
    return res


def _catrina_batch_analysis(field, mol, records, state_dir, args):
    """--laplacian-cps-atoms and --cube-properties of a batch run (after the critical points)."""
    sel = str(getattr(args, "laplacian_cps_atoms", "none") or "none").strip()
    if sel.lower() not in ("", "none"):
        try:
            labels = [f"{mol.atom_pure_symbol(i)}{i + 1}" for i in range(mol.natm)]
            if sel.lower() == "all":
                idx = [i for i in range(mol.natm) if int(mol.atom_charge(i)) > 0]
            else:
                idx = []
                for t in sel.replace(";", ",").split(","):
                    t = t.strip()
                    if not t:
                        continue
                    idx.append(int(t) - 1 if t.isdigit() else labels.index(t))
            t0 = time.perf_counter()
            res = _catrina_laplacian_cps(field, mol, records, idx, args,
                                         include_core=bool(getattr(args, "laplacian_cps_include_core", False)))
            d = Path(state_dir) / "laplacian_cps"; d.mkdir(parents=True, exist_ok=True)
            _atomic_write_json(d / "laplacian_cps.json", res)
            summ = ", ".join(f"{k}: {v['counts'].get('CC', 0)} CC/{v['counts'].get('CD', 0)} CD"
                             + (f"/{v['counts'].get('CC ring', 0) + v['counts'].get('CD ring', 0) + v['counts'].get('saddle ring', 0)} rings"
                                if any(v['counts'].get(t, 0) for t in ('CC ring', 'CD ring', 'saddle ring')) else "")
                             for k, v in res["atoms"].items())
            log(f"ATOMIC LAPLACIAN CPs ({time.perf_counter() - t0:.1f}s): {summ} -> {d / 'laplacian_cps.json'}", "QTAIM")
            _catrina_event("laplacian_cps", file=str(d / "laplacian_cps.json"))
        except Exception as exc:
            log(f"Atomic Laplacian CPs skipped: {type(exc).__name__}: {exc}", "WARN")
    props = [x.strip() for x in str(getattr(args, "cube_properties", "") or "").split(",") if x.strip()]
    for prop in props:
        try:
            name = Path(str(getattr(args, "input", "") or "molecule")).stem
            info = _catrina_write_cube(field, mol, prop, Path(state_dir) / "cubes" / f"{name}_{prop}.cube",
                                       spacing=float(getattr(args, "cube_spacing", 0.2)),
                                       padding=float(getattr(args, "cube_padding", 4.0)), title=name)
            log(f"CUBE {prop}: {info['path']} shape={info['shape']} ({info['eval_seconds']:.1f}s)", "QTAIM")
            _catrina_event("cube", file=info["path"], property=prop)
        except Exception as exc:
            log(f"Cube '{prop}' skipped: {type(exc).__name__}: {exc}", "WARN")


def _qtaim_viewer_server(field, mol, graph, state_dir, args):
    """Serve the viewer of this state and compute Laplacian maps on request (--viewer-server).

    http://127.0.0.1:<port>/molecular_graph.html is the molecular-graph viewer; its plane
    tool posts {spec, extent, grid} to /api/laplacian_map, which evaluates the map from the
    density in memory and returns it (the files are written to laplacian_maps/ as in a
    run).  The server listens on the local interface only; Ctrl-C stops it.

    CATRINA analysis API (JSON in, JSON out; used by the interface):
      GET  /api/status            molecule, state directory, properties, atoms
      POST /api/plane             {spec, properties[], extent, grid} -> property grids on a plane
      POST /api/cube              {property, spacing, padding, name?} -> writes cubes/<name>.cube
      POST /api/laplacian_cps     {atoms[] (labels or 1-based numbers), include_core} -> L CPs
      POST /api/point             {points_bohr[[x,y,z],...]} -> rho, gradient, Hessian, energy densities
      POST /api/shutdown          stops the server
    With --viewer-port 0 a free port is chosen; it is announced on stdout as the
    @@CATRINA event server_ready.
    """
    import http.server
    records, payload = graph
    bps = {i: bp for i, bp in enumerate(payload.get("bond_paths", []))}
    lock = threading.Lock()
    name = Path(str(getattr(args, "input", "") or "molecule")).stem
    port = int(getattr(args, "viewer_port", 8765))

    class Handler(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *a, **k):
            super().__init__(*a, directory=str(state_dir), **k)

        def log_message(self, fmt, *a):
            pass

        def _json(self, obj, code=200):
            body = json.dumps(obj, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path.split("?")[0].rstrip("/") in ("/api/status", "api/status"):
                return self._json({"ok": True, "molecule": name, "program": f"{PROGRAM_NAME} {PROGRAM_VERSION} (engine {SCRIPT_VERSION})",
                                   "maps": len(payload.get("laplacian_maps", [])), "state_dir": str(state_dir),
                                   "input": str(getattr(args, "input", "")),
                                   "properties": {k: {"label": v[0], "unit": v[1], "definition": v[2]}
                                                  for k, v in _CATRINA_PROPERTIES.items()},
                                   "atoms": [{"label": f"{mol.atom_pure_symbol(i)}{i + 1}", "Z": int(mol.atom_charge(i)),
                                              "position_bohr": np.asarray(mol.atom_coord(i), float).tolist()}
                                             for i in range(mol.natm)]})
            return super().do_GET()

        def _atom_indices(self, items):
            labels = [f"{mol.atom_pure_symbol(i)}{i + 1}" for i in range(mol.natm)]
            if not items or items == "all":
                return [i for i in range(mol.natm) if int(mol.atom_charge(i)) > 0]
            out = []
            for it in items:
                t = str(it).strip()
                if t.isdigit():
                    out.append(int(t) - 1)
                elif t in labels:
                    out.append(labels.index(t))
                else:
                    raise ValueError(f"unknown atom '{t}'")
            return out

        def do_POST(self):
            route = self.path.split("?")[0].rstrip("/")
            try:
                req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0) or 0)) or b"{}")
            except Exception as exc:
                return self._json({"ok": False, "error": f"bad request: {exc}"}, 400)
            if route == "/api/shutdown":
                threading.Thread(target=httpd.shutdown, daemon=True).start()
                return self._json({"ok": True})
            if route in ("/api/plane", "/api/cube", "/api/laplacian_cps", "/api/point"):
                try:
                    with lock:
                        if route == "/api/plane":
                            res = _catrina_plane_grid(field, mol, records, bps, str(req.get("spec", "")).strip(),
                                                      list(req.get("properties") or ["rho", "laplacian"]), args,
                                                      extent=req.get("extent", "auto"), ngrid=int(req.get("grid", 240) or 240),
                                                      window=req.get("window"))
                        elif route == "/api/cube":
                            prop = str(req.get("property", "rho"))
                            nm = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(req.get("name") or f"{name}_{prop}"))
                            res = _catrina_write_cube(field, mol, prop, Path(state_dir) / "cubes" / f"{nm}.cube",
                                                      spacing=float(req.get("spacing", 0.2)),
                                                      padding=float(req.get("padding", 4.0)),
                                                      max_points_per_axis=int(req.get("max_points_per_axis", 200)),
                                                      title=name)
                        elif route == "/api/laplacian_cps":
                            res = _catrina_laplacian_cps(field, mol, records, self._atom_indices(req.get("atoms")), args,
                                                         include_core=bool(req.get("include_core", False)))
                            d = Path(state_dir) / "laplacian_cps"; d.mkdir(parents=True, exist_ok=True)
                            try:
                                old = json.loads((d / "laplacian_cps.json").read_text(encoding="utf-8"))
                            except Exception:
                                old = {"schema": res["schema"], "definition": res["definition"], "atoms": {}}
                            old["atoms"].update(res["atoms"])
                            _atomic_write_json(d / "laplacian_cps.json", old)
                            res["file"] = str(d / "laplacian_cps.json")
                        else:
                            res = {"points": _catrina_point_probe(field, np.asarray(req.get("points_bohr", []), float))}
                    return self._json({"ok": True, **res})
                except Exception as exc:
                    return self._json({"ok": False, "error": f"{type(exc).__name__}: {exc}"})
            if route != "/api/laplacian_map":
                return self._json({"ok": False, "error": "unknown endpoint"}, 404)
            try:
                spec = str(req.get("spec", "")).strip()
                if not spec:
                    return self._json({"ok": False, "error": "empty plane specification"})
                with lock:
                    keep = (getattr(args, "laplacian_map_extent", "auto"), getattr(args, "laplacian_map_grid", 320))
                    args.laplacian_map_extent = str(req.get("extent", "auto") or "auto")
                    args.laplacian_map_grid = max(40, min(1200, int(req.get("grid", 320) or 320)))
                    try:
                        maps = _qtaim_laplacian_maps(field, mol, records, bps, state_dir, args, specs=[spec],
                                                     title_base=name, append=True)
                    finally:
                        args.laplacian_map_extent, args.laplacian_map_grid = keep
                if not maps:
                    return self._json({"ok": False, "error": f"no map for '{spec}' (see the program log)"})
                return self._json({"ok": True, "maps": [{**m, "files": [f"laplacian_maps/{f}" for f in m["files"]]}
                                                        for m in maps]})
            except Exception as exc:
                return self._json({"ok": False, "error": f"{type(exc).__name__}: {exc}"})

    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", port), Handler)
    port = int(httpd.server_address[1])
    if bool(getattr(args, "analysis_server", False)):
        log(f"ANALYSIS SERVER: http://127.0.0.1:{port}/api/status (maps, cubes and Laplacian critical points "
            "for the CATRINA interface)", "SUCCESS")
    else:
        log(f"VIEWER SERVER: open http://127.0.0.1:{port}/molecular_graph.html in a browser; planes defined there "
            "are computed here (Ctrl-C stops the server)", "SUCCESS")
        print(f"VIEWER: http://127.0.0.1:{port}/molecular_graph.html", flush=True)
    _catrina_event("server_ready", port=port, state_dir=str(state_dir), molecule=name)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        log("Viewer server stopped", "STATE")
    finally:
        httpd.server_close()


def _qtaim_replot_laplacian_map(npz_path, args):
    """Re-plot a saved map (--replot-laplacian-map) with other style options, no SCF."""
    d = np.load(npz_path, allow_pickle=False)
    data = {k: d[k] for k in ("x_bohr", "y_bohr", "origin_bohr", "u", "v", "normal")}
    data["lap"] = d["lap_au"]; data["rho"] = d["rho_au"]; data["origin"] = data.pop("origin_bohr")
    ann = json.loads(str(d["annotations"]))
    base = Path(npz_path).with_suffix("")
    out_base = Path(str(base) + "_replot")
    fmts = tuple(x.strip() for x in str(getattr(args, "laplacian_map_formats", "png,pdf,svg")).split(",") if x.strip())
    files = _qtaim_laplacian_map_plot(data, ann, out_base, title=str(getattr(args, "laplacian_map_title", "") or ""),
                                      units=str(getattr(args, "laplacian_map_units", "e/A^5")),
                                      style=str(getattr(args, "laplacian_map_style", "color")),
                                      vlim=float(getattr(args, "laplacian_map_vlim", 5.0)), formats=fmts,
                                      label_cps=bool(getattr(args, "laplacian_map_label_cps", False)))
    print("\n".join(str(f) for f in files))
    return files


def _qtaim_viz_plane(mol, args, spec=None):
    """Origin and in-plane orthonormal axes (u, v) of the plotting plane, or None.

    --qtaim-plane auto: molecular plane when all nuclei lie within 0.1 bohr of their
    best-fit plane (principal axes); otherwise the mirror plane of the nuclear framework
    through the most nuclei (or the plane through three nuclei holding the most nuclei),
    and the plane of the two largest principal axes only when no such plane exists;
    --qtaim-plane A,B,C: plane through atoms A, B, C (1-based); none: no map.
    """
    if spec is None:
        spec = str(getattr(args, "qtaim_plane", "auto") or "auto").split(";")[0]
    spec = str(spec).strip().lower() or "auto"
    X = np.asarray(mol.atom_coords(), float)
    if spec == "none":
        return None
    if spec != "auto":
        ids = [int(t) - 1 for t in spec.split(",") if t.strip()]
        if len(ids) != 3:
            raise ValueError("--qtaim-plane expects three atom numbers, e.g. 1,2,3")
        a, b, c = (X[i] for i in ids)
        u = b - a; u /= np.linalg.norm(u)
        w = np.cross(u, c - a); w /= max(np.linalg.norm(w), 1e-12)
        v = np.cross(w, u)
        return {"origin": (a + b + c) / 3.0, "u": u, "v": v, "normal": w, "planar": True, "definition": f"atoms {spec}"}
    cen = X.mean(axis=0)
    if len(X) < 3:
        d = (X[-1] - X[0]) if len(X) > 1 else np.array([1.0, 0, 0])
        u = d / max(np.linalg.norm(d), 1e-12)
        tmp = np.array([0, 0, 1.0]) if abs(u[2]) < 0.9 else np.array([1.0, 0, 0])
        v = np.cross(np.cross(u, tmp), u); v /= np.linalg.norm(v)
        return {"origin": cen, "u": u, "v": v, "normal": np.cross(u, v), "planar": True, "definition": "molecular axis"}
    _, s, vt = np.linalg.svd(X - cen)
    u, v, w = vt[0], vt[1], vt[2]
    dev = float(np.max(np.abs((X - cen) @ w)))
    if dev >= 0.1:
        best = _qtaim_viz_best_mirror_plane(mol, X)
        if best is not None:
            return best
    return {"origin": cen, "u": u, "v": v, "normal": w, "planar": dev < 0.1,
            "definition": "best-fit molecular plane" if dev < 0.1 else f"principal plane (out-of-plane deviation {dev:.2f} bohr)"}


def _qtaim_viz_best_mirror_plane(mol, X, tol=0.1, max_atoms=60):
    """Plane through three nuclei that contains the most nuclei, preferring mirror planes.

    On a mirror plane of the nuclear framework the density is symmetric, grad rho is
    tangent to the plane and every in-plane field line is a true gradient path; such a
    plane is the natural choice for a non-planar molecule (the Cs plane of the water dimer,
    a sigma_v plane of a metallocene, a diagonal plane of cubane).  Planes are ranked by
    (is a mirror plane, number of nuclei within tol bohr); None if no plane holds >= 3 nuclei.
    """
    import itertools
    n = len(X)
    if n < 3 or n > max_atoms:
        return None
    Z = np.array([float(mol.atom_charge(i)) for i in range(n)])
    cen = X.mean(axis=0)
    best = None; seen = []
    for i, j, k in itertools.combinations(range(n), 3):
        w = np.cross(X[j] - X[i], X[k] - X[i]); nw = np.linalg.norm(w)
        if nw < 1e-3:
            continue
        w = w / nw
        if w[np.argmax(np.abs(w))] < 0:
            w = -w
        d0 = float(w @ X[i])
        if any(abs(float(w @ w2) - 1.0) < 1e-6 and abs(d0 - d2) < tol for w2, d2 in seen):
            continue
        seen.append((w, d0))
        dist = X @ w - d0
        on = np.abs(dist) < tol
        R = X - 2.0 * np.outer(dist, w)
        D = np.linalg.norm(R[:, None, :] - X[None, :, :], axis=2)
        mirror = bool(np.all([(np.min(D[a][Z == Z[a]]) < tol) for a in range(n)]))
        score = (mirror, int(on.sum()), -abs(float(w @ cen) - d0))
        if best is None or score > best[0]:
            best = (score, w, d0, on)
    if best is None or best[0][1] < 3:
        return None
    (mirror, cnt, _), w, d0, on = best
    P = X[on]; o = P.mean(axis=0)
    _, _, vt = np.linalg.svd(P - o)
    u = vt[0] - (vt[0] @ w) * w; u /= np.linalg.norm(u)
    v = np.cross(w, u)
    return {"origin": o, "u": u, "v": v, "normal": w, "planar": False,
            "definition": (f"{'mirror' if mirror else 'densest'} plane through {cnt} nuclei "
                           f"({', '.join(str(a + 1) for a in np.flatnonzero(on)[:8])}{', ...' if cnt > 8 else ''})")}


def _qtaim_viz_plane_maps(field, cps, mol, state_dir, args, bond_paths=None):
    """Plane pictures for every plane of --qtaim-plane (several planes separated by ';',
    e.g. "auto;1,2,5"): rho map, Laplacian map and gradient-field portrait (PNG)."""
    specs = [t for t in str(getattr(args, "qtaim_plane", "auto") or "auto").split(";") if t.strip()]
    files = []
    for k, spec in enumerate(specs):
        try:
            files += _qtaim_viz_plane_maps_one(field, cps, mol, state_dir, args, bond_paths, spec,
                                               "" if k == 0 else f"_plane{k + 1}")
        except Exception as exc:
            log(f"QTAIM plane '{spec}' skipped: {type(exc).__name__}: {exc}", "WARN")
    return files


def _qtaim_viz_plane_maps_one(field, cps, mol, state_dir, args, bond_paths, spec, suffix):
    """rho map, Laplacian map and gradient-field portrait in one plane."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

    except Exception:
        return []
    pl = _qtaim_viz_plane(mol, args, spec)
    if pl is None:
        return []
    o, u, v, w = pl["origin"], pl["u"], pl["v"], pl["normal"]
    X = np.asarray(mol.atom_coords(), float)
    xy = np.column_stack(((X - o) @ u, (X - o) @ v))
    # Window: the region where rho >= rho_iso in the plane (found on a coarse probe grid),
    # plus a small margin, so that the whole display envelope is visible.
    iso = float(getattr(args, "qtaim_envelope_rho", 1e-3))
    pad = 8.0
    bx = np.linspace(xy[:, 0].min() - pad, xy[:, 0].max() + pad, 90)
    by = np.linspace(xy[:, 1].min() - pad, xy[:, 1].max() + pad, 90)
    BX, BY = np.meshgrid(bx, by)
    rb = np.asarray(_qtaim_eval_scalar(field, o[None, :] + BX.reshape(-1, 1) * u[None, :] + BY.reshape(-1, 1) * v[None, :]), float)
    inside = rb >= iso
    if np.any(inside):
        xmin, xmax = BX.ravel()[inside].min() - 0.8, BX.ravel()[inside].max() + 0.8
        ymin, ymax = BY.ravel()[inside].min() - 0.8, BY.ravel()[inside].max() + 0.8
    else:
        xmin, ymin = xy.min(axis=0) - 3.0; xmax, ymax = xy.max(axis=0) + 3.0
    ngrid = int(getattr(args, "qtaim_plane_grid", 220))
    gx = np.linspace(xmin, xmax, ngrid); gy = np.linspace(ymin, ymax, int(ngrid * (ymax - ymin) / max(xmax - xmin, 1e-6)) + 1)
    GX, GY = np.meshgrid(gx, gy)
    P = o[None, :] + GX.reshape(-1, 1) * u[None, :] + GY.reshape(-1, 1) * v[None, :]
    rho, lap = _qtaim_eval_laplacian(field, P)
    rho = np.asarray(rho, float).reshape(GX.shape); lap = np.asarray(lap, float).reshape(GX.shape)
    to2 = lambda Q: np.column_stack(((np.asarray(Q) - o) @ u, (np.asarray(Q) - o) @ v))
    nuclei = X
    files = []
    sel = _qtaim_viz_atom_selection(mol, args)

    # In-plane gradient paths from each nucleus (circle in the plane), descending.
    nper = int(getattr(args, "qtaim_plane_paths_per_atom", 36))
    th = 2.0 * np.pi * (np.arange(nper) + 0.5) / nper
    starts = np.vstack([X[A][None, :] + 0.12 * (np.cos(th)[:, None] * u + np.sin(th)[:, None] * v) for A in range(mol.natm)])
    owner = np.repeat(np.arange(mol.natm), nper)
    other = np.asarray([cp.position for cp in cps if cp.cp_type in ("BCP", "RCP", "CCP")], float).reshape(-1, 3)
    gpaths, _ = _qtaim_viz_trace(field, starts, -1.0, rho_stop=iso, nuclei=nuclei, stop_points=other,
                                 stop_radius=0.06, h0=0.05, max_length=15.0)
    # IAS traces: the two IAS paths of each BCP whose start direction lies in the plane.
    ias = []
    for cp in cps:
        if cp.cp_type != "BCP":
            continue
        ev = np.asarray(cp.eigenvalues, float); vec = np.asarray(cp.eigenvectors, float)
        e3 = vec[:, int(np.argmax(ev))]
        d = np.cross(w, e3)
        if np.linalg.norm(d) < 1e-6:
            continue
        d /= np.linalg.norm(d)
        for sgn in (-1, 1):
            ias.append(np.asarray(cp.position, float) + sgn * 0.02 * d)
    ipaths = []
    if ias:
        rcc = np.asarray([cp.position for cp in cps if cp.cp_type in ("RCP", "CCP")], float).reshape(-1, 3)
        ipaths, _ = _qtaim_viz_trace(field, np.vstack(ias), -1.0, rho_stop=iso, nuclei=nuclei,
                                     stop_points=rcc, stop_radius=0.05, h0=0.05, max_length=15.0)
    colors = [_QTAIM_CPK_COLORS.get(mol.atom_pure_symbol(A), "#ff69b4") for A in range(mol.natm)]

    def _rgb(hexc):
        hexc = hexc.lstrip("#"); return np.array([int(hexc[i:i + 2], 16) / 255.0 for i in (0, 2, 4)])

    def line_color(A):
        c = _rgb(colors[A])
        return tuple(0.55 * c) if c.sum() > 2.4 else tuple(0.8 * c)   # white/light atoms drawn darker

    def fill_color(A):
        c = _rgb(colors[A])
        if c.sum() > 2.4:
            c = np.array([0.62, 0.70, 0.82])                           # hydrogen: light slate
        return tuple(0.45 * c + 0.55)

    def decorate(ax):
        for p in ipaths:
            q = to2(p); ax.plot(q[:, 0], q[:, 1], color="#1f3a93", lw=1.4)
        for bp in (bond_paths or {}).values():
            q = to2(bp["points_bohr"]); dashed = bp.get("style") == "dashed"
            ax.plot(q[:, 0], q[:, 1], color="#5c3d1e", lw=1.3 if dashed else 1.8, ls=(0, (4, 3)) if dashed else "-")
        for cp in cps:
            c = {"BCP": "#2fb344", "RCP": "#e03131", "CCP": "#1c7ed6"}.get(cp.cp_type)
            dist = abs(float((np.asarray(cp.position) - o) @ w))
            if c and dist < 0.3:
                q = to2([cp.position])[0]; ax.plot(q[0], q[1], "o", ms=5, mfc=c, mec="k", mew=0.5)
        for A in range(mol.natm):
            if abs(float((X[A] - o) @ w)) < 0.3:
                ax.plot(xy[A, 0], xy[A, 1], "o", ms=9 if mol.atom_charge(A) > 1 else 6, mfc=colors[A], mec="k", mew=0.6)
                ax.annotate(f"{mol.atom_pure_symbol(A)}{A + 1}", xy[A], xytext=(5, 5), textcoords="offset points", fontsize=8)
        ax.set_aspect("equal"); ax.set_xlim(xmin, xmax); ax.set_ylim(ymin, ymax)
        ax.set_xlabel("bohr"); ax.set_ylabel("bohr")

    # (1) density map: optional basin filling of selected atoms + contours + paths.
    fig, ax = plt.subplots(figsize=(7.2, 7.2 * (ymax - ymin) / max(xmax - xmin, 1e-6) + 0.6), dpi=160)
    if sel and bool(getattr(args, "qtaim_plane_fill_basins", True)):
        # In-plane basin labels on a coarser grid: every point with rho >= rho_iso is
        # followed uphill (dr/ds = +grad rho/|grad rho|) until it is captured by a nucleus.
        nf = int(getattr(args, "qtaim_plane_fill_grid", 110))
        fx = np.linspace(xmin, xmax, nf); fy = np.linspace(ymin, ymax, max(8, int(nf * (ymax - ymin) / max(xmax - xmin, 1e-6))))
        FX, FY = np.meshgrid(fx, fy)
        PF = o[None, :] + FX.reshape(-1, 1) * u[None, :] + FY.reshape(-1, 1) * v[None, :]
        rf = np.asarray(_qtaim_eval_scalar(field, PF), float)
        mask = rf >= iso
        lab = np.full(len(PF), -1, int)
        if np.any(mask):
            qp, _ = _qtaim_viz_trace(field, PF[mask], +1.0, rho_stop=0.0, nuclei=nuclei, capture=0.25,
                                     h0=0.2, max_steps=300, max_length=40.0)
            ends = np.vstack([p[-1] for p in qp])
            d = np.linalg.norm(ends[:, None, :] - nuclei[None, :, :], axis=2)
            lab[mask] = np.where(np.min(d, axis=1) < 0.3, np.argmin(d, axis=1), -1)
        lab = lab.reshape(FX.shape)
        img = np.full(FX.shape + (4,), 0.0)
        for A in sel:
            img[lab == A] = list(fill_color(A)) + [0.75]
        ax.imshow(img, origin="lower", extent=(xmin, xmax, ymin, ymax), interpolation="nearest")
    levels = sorted({f * 10.0 ** k for k in range(-3, 3) for f in (1, 2, 4, 8)})
    ax.contour(GX, GY, rho, levels=levels, colors="#4a4a4a", linewidths=0.45)
    for A, p in zip(owner, gpaths):
        q = to2(p); ax.plot(q[:, 0], q[:, 1], color=line_color(A), lw=0.55, alpha=0.95)
    decorate(ax)
    ax.set_title(f"rho contours, gradient paths, IAS traces and bond paths\n({pl['definition']}; "
                 f"positive-energy 4c density, rho_iso={iso:g})", fontsize=8.5)
    fig.tight_layout(); f1 = Path(state_dir) / f"qtaim_plane_density{suffix}.png"; fig.savefig(f1); plt.close(fig); files.append(f1)

    # (2) the Laplacian map of this plane is drawn by _qtaim_laplacian_maps (laplacian_maps/).
    # (3) gradient-field portrait (phase portrait of the in-plane gradient field).
    if bool(getattr(args, "qtaim_field_portrait", True)):
        try:
            f3 = _qtaim_viz_field_portrait(field, cps, mol, state_dir, args, bond_paths, pl,
                                           (xmin, xmax, ymin, ymax), suffix)
            if f3 is not None:
                files.append(f3)
        except Exception as exc:
            log(f"QTAIM gradient-field portrait skipped: {type(exc).__name__}: {exc}", "WARN")
    _atomic_write_json(Path(state_dir) / f"qtaim_plane_definition{suffix}.json",
                       {"origin_bohr": o.tolist(), "u": u.tolist(), "v": v.tolist(), "normal": w.tolist(),
                        "planar_molecule": bool(pl["planar"]), "definition": pl["definition"],
                        "rho_iso": iso, "filled_basins_of_atoms": [a + 1 for a in sel],
                        "note": "Gradient paths are traced in 3D and projected; they stay in the plane only "
                                "when it is a symmetry plane of the density."})
    return files


def _qtaim_viz_trace_plane(field, P2, o, u, v, sign, *, window, stop2=None, stop_radius=0.04,
                           attract2=None, capture=0.05, h0=0.04, hmin=0.002, max_steps=3000, rho_stop=1e-8):
    """Batched field lines of the in-plane component of grad rho (classical RK4).

    The plane is x = o + s u + t v.  The direction field is the projection of
    sign*grad rho on the plane, normalized: on a symmetry plane of the density it is
    the true gradient field (its lines are QTAIM gradient paths); on any other plane it
    is the in-plane part of that field, whose phase portrait still shows the attractors,
    separatrices and bond paths that cross the plane.  A line stops when it leaves the
    window, reaches a CP of the plane (stop2), is captured by an attractor (attract2,
    ascent), when rho < rho_stop or when the in-plane gradient vanishes.
    """
    X = np.array(P2, dtype=float, copy=True)
    n = len(X)
    paths = [[X[k].copy()] for k in range(n)]
    active = np.ones(n, bool)
    xmin, xmax, ymin, ymax = window
    A2 = np.asarray(attract2, float).reshape(-1, 2) if attract2 is not None else np.zeros((0, 2))
    S2 = np.asarray(stop2, float).reshape(-1, 2) if stop2 is not None else np.zeros((0, 2))

    def direction(Y):
        Q = o[None, :] + Y[:, :1] * u[None, :] + Y[:, 1:2] * v[None, :]
        rho, g = _qtaim_eval_gradient(field, Q)
        g = np.asarray(g, float)
        d = np.column_stack((g @ u, g @ v)) * float(sign)
        nrm = np.linalg.norm(d, axis=1)
        return d / np.maximum(nrm, 1e-300)[:, None], nrm, np.asarray(rho, float).ravel()

    for _ in range(int(max_steps)):
        idx = np.flatnonzero(active)
        if idx.size == 0:
            break
        Y = X[idx]
        k1, n1, rho = direction(Y)
        out = (Y[:, 0] < xmin) | (Y[:, 0] > xmax) | (Y[:, 1] < ymin) | (Y[:, 1] > ymax)
        stop = out | (rho < rho_stop) | (n1 < 1e-14)
        if len(S2):
            stop |= np.min(np.linalg.norm(Y[:, None, :] - S2[None, :, :], axis=2), axis=1) < stop_radius
        dA = (np.min(np.linalg.norm(Y[:, None, :] - A2[None, :, :], axis=2), axis=1) if len(A2)
              else np.full(len(Y), 10.0))
        if sign > 0 and len(A2):
            stop |= dA < capture
        active[idx[stop]] = False
        go = ~stop
        if not np.any(go):
            continue
        Y = Y[go]; k1 = k1[go]
        h = np.clip(0.2 * dA[go], hmin, h0)[:, None]
        k2, _, _ = direction(Y + 0.5 * h * k1)
        k3, _, _ = direction(Y + 0.5 * h * k2)
        k4, _, _ = direction(Y + h * k3)
        Yn = Y + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        gi = idx[go]
        X[gi] = Yn
        for j, kk in enumerate(gi):
            paths[int(kk)].append(Yn[j].copy())
    return [np.asarray(p, float) for p in paths]


def _qtaim_viz_field_portrait(field, cps, mol, state_dir, args, bond_paths, pl, window, suffix=""):
    """Phase portrait of the gradient field of rho in a plane (PNG).

    Dense field lines of the in-plane gradient field of the QTAIM density (the
    positive-energy 4c density used throughout the program): lines descend from every
    attractor of the plane (nuclei and non-nuclear attractors) and ascend from the border
    of the window, so the whole plane is covered; where lines from two basins meet they
    accumulate along the separatrices, and the interatomic-surface traces and bond paths
    are drawn as white lines on top.  This is the gradient-field analogue of the
    Ehrenfest-force phase portraits of Martin Pendas and Hernandez-Trujillo
    (J. Chem. Phys. 137, 134101 (2012)); here the field is grad rho itself, i.e. the
    field that defines the QTAIM basins of this program.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    o, u, v, w = pl["origin"], pl["u"], pl["v"], pl["normal"]
    xmin, xmax, ymin, ymax = window
    to2 = lambda Q: np.column_stack(((np.asarray(Q, float) - o) @ u, (np.asarray(Q, float) - o) @ v))
    X = np.asarray(mol.atom_coords(), float)
    near = [A for A in range(mol.natm) if abs(float((X[A] - o) @ w)) < 0.3]
    A2 = to2(X[near]) if near else np.zeros((0, 2))
    # Seeds and capture points are the attractors themselves (the (3,-3) CPs), not the
    # nuclei: with Gaussian basis sets the maximum of rho can lie ~0.1 bohr from a light
    # nucleus (no cusp), and seeds around the nucleus would all start on one side of it.
    att = [np.asarray(cp.position, float) for cp in cps if cp.cp_type in ("NCP", "NNA")
           and abs(float((np.asarray(cp.position) - o) @ w)) < 0.3]
    T2 = to2(att) if att else A2
    cp_in = [cp for cp in cps if cp.cp_type in ("BCP", "RCP", "CCP") and abs(float((np.asarray(cp.position) - o) @ w)) < 0.3]
    S2 = to2([cp.position for cp in cp_in]) if cp_in else np.zeros((0, 2))
    nper = int(getattr(args, "qtaim_portrait_lines_per_atom", 160))
    th = 2.0 * np.pi * (np.arange(nper) + 0.5) / nper
    seeds = [T2[i][None, :] + 0.05 * np.column_stack((np.cos(th), np.sin(th))) for i in range(len(T2))]
    lines = []
    if seeds:
        lines += _qtaim_viz_trace_plane(field, np.vstack(seeds), o, u, v, -1.0, window=window,
                                        stop2=S2, attract2=T2)
    # border seeds, ascending: they fill the outer regions that diverging descent lines leave
    nb = int(getattr(args, "qtaim_portrait_border_lines", 240))
    per = 2.0 * ((xmax - xmin) + (ymax - ymin)); t = (np.arange(nb) + 0.5) / nb * per
    B = []
    for s_ in t:
        if s_ < xmax - xmin: B.append((xmin + s_, ymin))
        elif s_ < (xmax - xmin) + (ymax - ymin): B.append((xmax, ymin + s_ - (xmax - xmin)))
        elif s_ < 2 * (xmax - xmin) + (ymax - ymin): B.append((xmax - (s_ - (xmax - xmin) - (ymax - ymin)), ymax))
        else: B.append((xmin, ymax - (s_ - 2 * (xmax - xmin) - (ymax - ymin))))
    B = np.asarray(B, float)
    B = B + 1e-6 * np.sign(np.array([[0.5 * (xmin + xmax), 0.5 * (ymin + ymax)]]) - B)
    lines += _qtaim_viz_trace_plane(field, B, o, u, v, +1.0, window=window, stop2=S2, attract2=T2)
    # separatrices in the plane: the in-plane descent lines of each BCP (IAS traces)
    ias = []
    for cp in cp_in:
        if cp.cp_type != "BCP":
            continue
        ev = np.asarray(cp.eigenvalues, float); vec = np.asarray(cp.eigenvectors, float)
        e3 = vec[:, int(np.argmax(ev))]
        d = np.cross(w, e3)
        if np.linalg.norm(d) < 1e-6:
            continue
        d = to2([np.asarray(cp.position) + d / np.linalg.norm(d)])[0] - to2([cp.position])[0]
        c2 = to2([cp.position])[0]
        for sgn in (-1, 1):
            ias.append(c2 + sgn * 0.02 * d / max(np.linalg.norm(d), 1e-12))
    sep = (_qtaim_viz_trace_plane(field, np.asarray(ias), o, u, v, -1.0, window=window,
                                  stop2=to2([cp.position for cp in cp_in if cp.cp_type in ("RCP", "CCP")]) if any(
                                      cp.cp_type in ("RCP", "CCP") for cp in cp_in) else None, attract2=T2)
           if ias else [])
    fig, ax = plt.subplots(figsize=(7.2, 7.2 * (ymax - ymin) / max(xmax - xmin, 1e-6) + 0.4), dpi=200)
    ax.set_facecolor("#bdbdbd")
    for q in lines:
        if len(q) > 1:
            ax.plot(q[:, 0], q[:, 1], color="black", lw=0.28, alpha=0.9)
    for q in sep:
        if len(q) > 1:
            ax.plot(q[:, 0], q[:, 1], color="white", lw=1.1)
    for bp in (bond_paths or {}).values():
        Q = np.asarray(bp["points_bohr"], float)
        if np.max(np.abs((Q - o) @ w)) < 0.3:
            q = to2(Q); dashed = bp.get("style") == "dashed"
            ax.plot(q[:, 0], q[:, 1], color="white", lw=1.3, ls=(0, (4, 3)) if dashed else "-")
    for i, A in enumerate(near):
        ax.plot(A2[i, 0], A2[i, 1], "o", ms=3.2, mfc="white", mec="black", mew=0.5)
        ax.annotate(f"{mol.atom_pure_symbol(A)}{A + 1}", A2[i], xytext=(4, 4), textcoords="offset points",
                    fontsize=7, color="black")
    for cp, q in zip(cp_in, S2):
        ax.plot(q[0], q[1], "o", ms=2.6, mfc={"BCP": "#2fb344", "RCP": "#e03131", "CCP": "#1c7ed6"}[cp.cp_type],
                mec="black", mew=0.4)
    ax.set_xlim(xmin, xmax); ax.set_ylim(ymin, ymax); ax.set_aspect("equal")
    ax.set_xlabel("bohr"); ax.set_ylabel("bohr")
    ax.set_title(f"gradient-field portrait of rho ({pl['definition']}; positive-energy 4c density)\n"
                 "black: field lines; white: interatomic-surface traces and bond paths", fontsize=8)
    fig.tight_layout()
    f = Path(state_dir) / f"qtaim_plane_gradient_portrait{suffix}.png"
    fig.savefig(f); plt.close(fig)
    return f


def _qtaim_isolated_atom_state(field, mol, rep, args, state_dir, title=""):
    """QTAIM report of an isolated atom (natm = 1).

    For a single atom the QTAIM partition is trivial: there is no bond critical point
    and no interatomic surface, and the atomic basin is all of space.  Hence
    N(A) = N, LI(A) = N (the atomic overlap matrix of the occupied spinors is the unit
    matrix), %Loc = 100 and there are no delocalization indices.  The program still
    computes the quantities that carry information:
      * N(A) and L(A) = -1/4 int lap rho by direct quadrature (Lebedev 1202 directions x
        composite Gauss-Legendre radial panels from 1e-5 to 40 bohr) as a check of the
        density (N(A) must equal N, L(A) must vanish);
      * the kinetic energies G = K and the Dirac kinetic energy T from the analytic
        matrix traces of the 4c density;
      * rho, its Laplacian and Hessian at the nucleus;
      * the atomic envelope rho = rho_iso and basin paths for the 3D viewer.
    Returns the property dictionary written to atomic_properties.json.
    """
    state_dir = Path(state_dir); state_dir.mkdir(parents=True, exist_ok=True)
    R0 = np.asarray(mol.atom_coord(0), float)
    ang = np.asarray(MakeAngularGrid(1202), float)
    U, wang = ang[:, :3], ang[:, 3] * 4.0 * np.pi
    xg, wg = np.polynomial.legendre.leggauss(16)
    edges = [0.0, 1e-5]
    while edges[-1] < 40.0:
        edges.append(min(40.0, edges[-1] * 1.5 if edges[-1] > 1e-5 else 2e-5))
    r = np.concatenate([0.5 * (b - a) * xg + 0.5 * (b + a) for a, b in zip(edges[:-1], edges[1:])])
    wr = np.concatenate([0.5 * (b - a) * wg for a, b in zip(edges[:-1], edges[1:])]) * r * r
    N = 0.0; Lint = 0.0
    for k0 in range(0, len(r), 40):
        rr = r[k0:k0 + 40]; ww = wr[k0:k0 + 40]
        P = (R0[None, None, :] + rr[:, None, None] * U[None, :, :]).reshape(-1, 3)
        rho, lap = _qtaim_eval_laplacian(field, P)
        W = (ww[:, None] * wang[None, :]).ravel()
        N += float(np.dot(W, np.asarray(rho, float))); Lint += float(np.dot(W, np.asarray(lap, float)))
    kin = _qtaim_kinetic_total_reference(field, np.asarray(rep.dm4, complex))
    rho0, grad0, hess0, lap0 = field.derivatives(R0[None, :])
    ev = np.linalg.eigvalsh(np.asarray(hess0, float)[0])
    Ne = float(mol.nelectron)
    props = {
        "schema": "qtaim-isolated-atom-v1", "atom": f"{mol.atom_pure_symbol(0)}1",
        "partition": "trivial: the atomic basin is all space (no BCP, no interatomic surface)",
        "N(A)_quadrature": N, "N_electrons": Ne, "N(A)_error": abs(N - Ne),
        "q(A)": float(mol.atom_charge(0)) - Ne,
        "L(A)_quadrature": -0.25 * Lint,
        "LI(A)": Ne, "%Loc(A)": 100.0, "DI": "none (single atom)",
        "G(A)=K(A)_analytic": kin.get("G_total"), "T(A)_Dirac_analytic": kin.get("T_Dirac_total"),
        "rho_nucleus": float(np.asarray(rho0).ravel()[0]), "laplacian_nucleus": float(np.asarray(lap0).ravel()[0]),
        "hessian_eigenvalues_nucleus": [float(x) for x in ev],
        "quadrature": "Lebedev 1202 x composite Gauss-Legendre (16 points per panel, panels 1e-5..40 bohr, ratio 1.5)",
    }
    _atomic_write_json(state_dir / "atomic_properties.json", props)
    ok = props["N(A)_error"] <= float(getattr(args, "qtaim_aimall_auto_electron_tol", 5e-4)) and abs(props["L(A)_quadrature"]) <= 1e-3
    log(f"QTAIM ISOLATED ATOM {props['atom']}: N(A)={N:.9f} (N={Ne:.0f}, error {props['N(A)_error']:.2e}) "
        f"L(A)={props['L(A)_quadrature']:.2e} G=K={kin.get('G_total', float('nan')):.8f} "
        f"T_D={kin.get('T_Dirac_total', float('nan')):.8f} rho(nucleus)={props['rho_nucleus']:.6e} "
        f"lap(nucleus)={props['laplacian_nucleus']:.6e}", "QTAIM" if ok else "WARN")
    # Viewer: nucleus, basin paths and the rho_iso envelope (all directions belong to the atom).
    try:
        class _NCP:  # minimal critical-point record for the viewer / tracers
            cp_type = "NCP"; atoms = (0,); position = R0
        payload = _qtaim_molecular_graph_payload(mol, [], {}, args, title=title)
        payload["critical_points"] = []
        if bool(getattr(args, "qtaim_flow_lines", True)):
            args._qtaim_primary_ias_mesh = []
            flow = _qtaim_viz_flow_layers(field, [_NCP()], mol, args)
            flow["envelopes"] = [_qtaim_viz_atomic_envelope(field, mol, 0, args)]
            payload["flow"] = flow
        _atomic_write_json(state_dir / "molecular_graph.json", payload)
        _qtaim_write_molecular_graph_html(state_dir / "molecular_graph.html", payload)
    except Exception as exc:
        log(f"QTAIM isolated-atom viewer skipped: {type(exc).__name__}: {exc}", "WARN")
    props["PASS"] = bool(ok)
    return props


def _qtaim_structural_stability(records, args=None, mol=None):
    """Proximity of the molecular graph to a topological catastrophe (diagnostic only).

    A molecular graph is structurally unstable when a pair of critical points whose
    indices differ by one is about to coalesce: a BCP and an RCP (ring opening, the
    "bifurcation"/fold catastrophe of Bader, Nguyen-Dang and Tal), an RCP and a CCP, or a
    non-nuclear attractor and the BCP that links it (NNA annihilation).  Such pairs are
    the low-persistence pairs of topological data analysis (persistence = |rho_a - rho_b|;
    Edelsbrunner & Harer; Olejniczak, Severo Pereira Gomes & Tierny, Int. J. Quantum Chem.
    120, e26133 (2020)).  For each BCP the nearest RCP, for each RCP the nearest CCP and
    for each NNA its BCPs are reported with the density difference, the distance and the
    BCP ellipticity.  A pair closer than the distance tolerance (1 bohr) is flagged
    NEAR_CATASTROPHE when |d rho| < 2e-3 au, or |d rho|/rho < 5 %, or the BCP ellipticity
    exceeds 1 (lambda2 -> 0 as the BCP and RCP coalesce, so the ellipticity diverges at the
    bifurcation catastrophe; Bader, Nguyen-Dang and Tal, Rep. Prog. Phys. 44, 893 (1981)):
    such elements depend on the method, basis and geometry and need care in interpretation.
    """
    rho_tol = float(getattr(args, "qtaim_persistence_rho_tol", 2.0e-3))
    rel_tol = float(getattr(args, "qtaim_persistence_rel_tol", 0.05))
    eps_tol = float(getattr(args, "qtaim_persistence_ellipticity_tol", 1.0))
    d_tol = float(getattr(args, "qtaim_persistence_distance_tol", 1.0))
    P = {r["cp_id"]: np.asarray(r["position_bohr"], float) for r in records}
    by = lambda t: [r for r in records if r["type"] == t]
    pairs = []

    def add(a, b, kind):
        drho = abs(float(a["rho"]) - float(b["rho"])); d = float(np.linalg.norm(P[a["cp_id"]] - P[b["cp_id"]]))
        rel = drho / max(float(a["rho"]), float(b["rho"]), 1e-300)
        eps = (a.get("ellipticity") if a["type"] == "BCP" else b.get("ellipticity") if b["type"] == "BCP" else None)
        near = d < d_tol and (drho < rho_tol or rel < rel_tol or (eps is not None and float(eps) > eps_tol))
        pairs.append({"kind": kind, "cp_a": a["cp_id"], "cp_b": b["cp_id"], "persistence_rho": drho,
                      "relative_persistence": rel, "distance_bohr": d, "ellipticity_bcp": eps,
                      "flag": "NEAR_CATASTROPHE" if near else "STABLE"})

    for lo, hi, kind in (("BCP", "RCP", "BCP-RCP (ring opening)"), ("RCP", "CCP", "RCP-CCP (cage opening)")):
        H = by(hi)
        for a in by(lo):
            if H:
                b = min(H, key=lambda x: np.linalg.norm(P[x["cp_id"]] - P[a["cp_id"]]))
                add(a, b, kind)
    # a nuclear attractor can also be close to annihilation with its bond CP: weakly
    # populated hydrogen with a small basis (H3O+/x2c-SVPall: the H maximum lies 0.125 bohr
    # from the nucleus and only 0.185 bohr from the O-H BCP, rho differs by 2.5 %).  For an
    # ordinary atom rho at the nucleus is many times rho at the BCP and the pair is stable.
    n_real = int(getattr(mol, "base_natm", getattr(mol, "natm", 10**9))) if mol is not None else 10**9
    for n in by("NCP"):
        try:
            ia = int((n.get("atoms") or [-1])[0])
        except Exception:
            continue
        if ia < 0 or ia >= n_real:
            continue
        for b in by("BCP"):
            if ia in [int(a) for a in (b.get("atoms") or [])]:
                add(b, n, "NCP-BCP (nuclear attractor annihilation)")
    if mol is not None and hasattr(mol, "is_nna"):
        base = int(mol.base_natm)
        for k, X in enumerate(np.asarray(mol.nna_positions(), float).reshape(-1, 3)):
            n = min(by("NCP"), key=lambda x: np.linalg.norm(P[x["cp_id"]] - X), default=None)
            if n is None or np.linalg.norm(P[n["cp_id"]] - X) > 1e-3:
                continue
            for b in by("BCP"):
                if base + k in [int(a) for a in (b.get("atoms") or [])]:
                    add(b, n, "NNA-BCP (attractor annihilation)")
    flagged = [q for q in pairs if q["flag"] != "STABLE"]
    return {"schema": "qtaim-structural-stability-v1", "rho_tol": rho_tol, "distance_tol_bohr": d_tol,
            "pairs": pairs, "n_near_catastrophe": len(flagged),
            "min_persistence_rho": (min(q["persistence_rho"] for q in pairs) if pairs else None)}


_QTAIM_VIZ_CACHE_OPTIONS=("qtaim_flow_lines","qtaim_flow_atoms","qtaim_basin_paths_per_atom","qtaim_ias_paths_per_bcp",
    "qtaim_atomic_envelopes","qtaim_envelope_rho","qtaim_envelope_directions","qtaim_envelope_rim_bisections",
    "qtaim_plane","qtaim_field_portrait","qtaim_portrait_lines_per_atom","qtaim_portrait_border_lines",
    "qtaim_plane_grid","qtaim_plane_paths_per_atom","qtaim_plane_fill_basins","qtaim_plane_fill_grid")


def _qtaim_viz_cache_key(cps, mol, args, kind):
    """Identity of a gradient-field picture: density state, attractors, CPs and options.

    The pictures depend only on the density and its CPs, so they are computed once per
    state: the early topology export, the final export and a restarted run reuse them
    (bicyclo[1.1.1]pentane: 414 s of basin paths/envelopes and 70 s of plane maps each)."""
    fp=str(getattr(args,"_qtaim_active_state_fp","") or "")
    if not fp:
        return None
    h=hashlib.sha256()
    h.update(f"{kind}|{SCRIPT_VERSION}|{fp}".encode())
    h.update(np.ascontiguousarray(np.round(np.asarray(mol.atom_coords(),float),8)).tobytes())
    for c in cps or []:
        h.update(f"{getattr(c,'cp_type','')}:{np.round(np.asarray(getattr(c,'position',[0,0,0]),float),6).tolist()}".encode())
    for k in _QTAIM_VIZ_CACHE_OPTIONS:
        h.update(f"{k}={getattr(args,k,None)!r};".encode())
    return h.hexdigest()


def _qtaim_viz_cache_load(path, key):
    try:
        if key is None or not Path(path).exists():
            return None
        data=json.loads(Path(path).read_text(encoding="utf-8"))
        return data if data.get("key")==key else None
    except Exception:
        return None


def _qtaim_axial_critical_rings(field, mol, args):
    """Critical rings of a linear molecule whose density is cylindrically symmetric.

    For rho(r, z) independent of the azimuth, a 2D critical point (r0 > 0, z0) of rho(r, z) is
    a circle of critical points of rank 2: along the circle the curvature is (1/r) d rho/dr = 0.
    Such rings are not isolated CPs, so a 3D CP search cannot find them, yet they carry the
    bonding when pi (and delta) density forms tori around the axis: the axial point between two
    attractors is then a minimum in every direction, (3,+3), and the bond saddles lie on a ring
    (C2 at 1.2425 A, DHF/cc-pVTZ: two rings of radius 0.13 A between each C and a non-nuclear
    attractor at the bond midpoint).  A ring contributes 0 to the Poincare-Hopf sum; a symmetry
    breaking perturbation splits it into equal numbers of (3,-1) and (3,+1) points.

    Steps: (i) the molecule must be linear and rho(r, phi, z) independent of phi (checked at
    sample points, relative 1e-7); (ii) sign changes of d rho/dr and d rho/dz on a grid of the
    half plane r > 0 seed Newton iterations on the 2D gradient; (iii) the 2D Hessian classifies
    each ring (saddle ring, ring of maxima, ring of minima); (iv) from a saddle ring the two
    ascent paths along the positive-curvature direction give the attractors it links (its
    "bond surface" is the surface of revolution of these paths).
    Returns a JSON-ready dict; ``rings`` is empty when nothing applies.
    """
    out = {"schema": "qtaim-axial-critical-rings-v1", "status": "NOT_APPLICABLE", "rings": []}
    Z = np.asarray([mol.atom_charge(i) for i in range(mol.natm)], float)
    X_all = np.asarray(mol.atom_coords(), float)
    X = X_all[Z > 0]
    if len(X) < 2:
        out["reason"] = "fewer than two nuclei"
        return out
    c = X.mean(axis=0)
    _, sv, vt = np.linalg.svd(X - c)
    e = vt[0] / np.linalg.norm(vt[0])
    perp = np.linalg.norm((X - c) - np.outer((X - c) @ e, e), axis=1)
    if float(np.max(perp)) > 1e-5:
        out["reason"] = "molecule is not linear"
        return out
    k = int(np.argmin(np.abs(e)))
    e1 = np.eye(3)[k] - e[k] * e; e1 /= np.linalg.norm(e1); e2 = np.cross(e, e1)
    zn = (X - c) @ e
    zmin, zmax = float(zn.min()) - 2.0, float(zn.max()) + 2.0

    def pts(r, z, phi=0.0):
        r = np.asarray(r, float); z = np.asarray(z, float)
        return (c[None, :] + z[:, None] * e[None, :]
                + r[:, None] * (np.cos(phi) * e1 + np.sin(phi) * e2)[None, :])

    # (i) cylindrical symmetry of the density
    rs = np.array([0.3, 0.8, 1.5]); zs = np.concatenate([zn, 0.5 * (zn[:-1] + zn[1:])]) if len(zn) > 1 else zn
    R, Zs = np.meshgrid(rs, zs); R = R.ravel(); Zs = Zs.ravel()
    ref = _qtaim_eval_scalar(field, pts(R, Zs), "axial_rings.symmetry")
    dev = 0.0
    for phi in (2.0 * np.pi / 3.0, 4.0 * np.pi / 3.0, 0.37):
        val = _qtaim_eval_scalar(field, pts(R, Zs, phi), "axial_rings.symmetry")
        dev = max(dev, float(np.max(np.abs(val - ref) / np.maximum(np.abs(ref), 1e-12))))
    out["cylindrical_symmetry_max_relative_deviation"] = dev
    if dev > 1e-7:
        out.update({"status": "NOT_APPLICABLE", "reason": "density is not cylindrically symmetric"})
        return out

    def grad2(r, z):
        _, g = _qtaim_eval_gradient(field, pts(r, z), "axial_rings.gradient")
        g = np.asarray(g, float)
        return g @ e1, g @ e

    # (ii) seeds from sign changes of both components on a grid
    rg = np.concatenate([np.linspace(0.02, 0.6, 30), np.linspace(0.65, 3.0, 24)])
    zg = np.arange(zmin, zmax + 1e-9, 0.08)
    RG, ZG = np.meshgrid(rg, zg)
    gr, gz = grad2(RG.ravel(), ZG.ravel())
    gr = gr.reshape(RG.shape); gz = gz.reshape(RG.shape)

    def change(a):
        s = np.sign(a)
        return (np.minimum(np.minimum(s[:-1, :-1], s[1:, :-1]), np.minimum(s[:-1, 1:], s[1:, 1:]))
                < np.maximum(np.maximum(s[:-1, :-1], s[1:, :-1]), np.maximum(s[:-1, 1:], s[1:, 1:])))
    cell = change(gr) & change(gz)
    iz, ir = np.nonzero(cell)
    seeds = np.column_stack([0.5 * (RG[iz, ir] + RG[iz, ir + 1]), 0.5 * (ZG[iz, ir] + ZG[iz + 1, ir])])
    out["seeds"] = int(len(seeds))
    rings = []
    if len(seeds):
        S = seeds.copy(); ok = np.zeros(len(S), bool)
        for _ in range(40):
            rho, g, H, lap = field.derivatives(pts(S[:, 0], S[:, 1]))
            g = np.asarray(g, float); H = np.asarray(H, float)
            g2 = np.column_stack([g @ e1, g @ e])
            H2 = np.stack([np.stack([np.einsum("i,pij,j->p", e1, H, e1), np.einsum("i,pij,j->p", e1, H, e)], -1),
                           np.stack([np.einsum("i,pij,j->p", e, H, e1), np.einsum("i,pij,j->p", e, H, e)], -1)], 1)
            step = -np.linalg.solve(H2 + 1e-14 * np.eye(2)[None], g2[:, :, None])[:, :, 0]
            nst = np.linalg.norm(step, axis=1)
            step *= np.minimum(1.0, 0.1 / np.maximum(nst, 1e-300))[:, None]
            ok = (np.linalg.norm(g2, axis=1) <= 1e-9 * np.maximum(1.0, np.asarray(rho, float))) | (nst < 1e-11)
            if np.all(ok):
                break
            S = S + np.where(ok[:, None], 0.0, step)
            S[:, 0] = np.maximum(S[:, 0], 0.0)
        rho, g, H, lap = field.derivatives(pts(S[:, 0], S[:, 1]))
        g = np.asarray(g, float); H = np.asarray(H, float)
        for i in range(len(S)):
            r0, z0 = S[i]
            gn = float(np.hypot(g[i] @ e1, g[i] @ e))
            if not ok[i] or r0 < 0.01 or gn > 1e-7 or not (zmin <= z0 <= zmax):
                continue
            if any(np.hypot(r0 - q["radius_bohr"], z0 - q["z_bohr"]) < 1e-5 for q in rings):
                continue
            H2 = np.array([[e1 @ H[i] @ e1, e1 @ H[i] @ e], [e @ H[i] @ e1, e @ H[i] @ e]])
            w, V = np.linalg.eigh(0.5 * (H2 + H2.T))
            kind = ("saddle ring" if w[0] < 0 < w[1] else "ring of maxima" if w[1] < 0 else "ring of minima")
            rings.append({"radius_bohr": float(r0), "z_bohr": float(z0), "rho": float(rho[i]),
                          "laplacian": float(lap[i]), "gradient_norm": gn,
                          "eigenvalues_rz": [float(w[0]), float(w[1])],
                          "tangential_curvature": float(e2 @ H[i] @ e2),
                          "kind": kind, "_v_plus": V[:, 1]})
    # (iv) the attractors a saddle ring links: ascent in the (r, z) half plane
    att = [(f"{mol.atom_pure_symbol(i)}{i + 1}", 0.0, float((X_all[i] - c) @ e)) for i in range(mol.natm)
           if np.linalg.norm((X_all[i] - c) - ((X_all[i] - c) @ e) * e) < 1e-4]
    rings.sort(key=lambda q: (round(q["z_bohr"], 8), q["radius_bohr"]))
    for n, q in enumerate(rings, 1):
        q["id"] = f"RING_{n:04d}"
        if q["kind"] == "ring of maxima":
            att.append((q["id"], q["radius_bohr"], q["z_bohr"]))
    for q in rings:
        paths, links = [], []
        if q["kind"] == "saddle ring":
            for sgn in (1.0, -1.0):
                p = np.array([q["radius_bohr"], q["z_bohr"]]) + sgn * 1e-3 * q["_v_plus"]
                track = [p.tolist()]; end = None
                for _ in range(4000):
                    d = [np.hypot(p[0] - ra, p[1] - za) for _, ra, za in att]
                    j = int(np.argmin(d))
                    if d[j] < 0.03:
                        end = att[j][0]; break
                    a, b = grad2(np.array([p[0]]), np.array([p[1]]))
                    gv = np.array([float(a[0]) if p[0] > 0 else 0.0, float(b[0])])
                    nv = float(np.linalg.norm(gv))
                    if nv < 1e-10 or (len(track) > 40 and np.hypot(*(p - np.asarray(track[-40]))) < 1e-4):
                        # converged on a maximum that is not exactly at a listed position (e.g. a
                        # nuclear maximum displaced by a neighbour): accept the nearest attractor
                        end = att[j][0] if d[j] < 0.25 else None
                        break
                    h = min(0.02, 0.3 * d[j])
                    pm = p + 0.5 * h * gv / nv; pm[0] = max(pm[0], 0.0)
                    a, b = grad2(np.array([pm[0]]), np.array([pm[1]]))
                    gm = np.array([float(a[0]) if pm[0] > 0 else 0.0, float(b[0])])
                    p = p + h * gm / max(float(np.linalg.norm(gm)), 1e-300); p[0] = max(p[0], 0.0)
                    track.append(p.tolist())
                paths.append(track[::max(1, len(track) // 60)] + [track[-1]]); links.append(end)
        q.pop("_v_plus", None)
        q["links"] = links; q["ascent_paths_rz_bohr"] = paths
        q["center_bohr"] = (c + q["z_bohr"] * e).tolist()
    for q in rings:
        phi = np.linspace(0.0, 2.0 * np.pi, 49)[:-1]
        q["circle_bohr"] = np.round(np.asarray(q["center_bohr"])[None, :] + q["radius_bohr"] * (
            np.cos(phi)[:, None] * e1[None, :] + np.sin(phi)[:, None] * e2[None, :]), 6).tolist()
        q["meridians_bohr"] = [np.round(c[None, :] + np.asarray(t)[:, 1:2] * e[None, :] + np.asarray(t)[:, 0:1]
                                        * (np.cos(f) * e1 + np.sin(f) * e2)[None, :], 6).tolist()
                               for f in np.linspace(0.0, 2.0 * np.pi, 9)[:-1] for t in q["ascent_paths_rz_bohr"]]
    out.update({"status": "PASS", "axis": e.tolist(), "axis_origin_bohr": c.tolist(),
                "e1": e1.tolist(), "e2": e2.tolist(), "rings": rings,
                "poincare_hopf_contribution": 0,
                "note": ("rings of rank-2 critical points of a cylindrically symmetric density; each contributes 0 "
                         "to n-b+r-c and splits into equal numbers of (3,-1) and (3,+1) points if the symmetry "
                         "is broken")})
    return out


def _qtaim_export_molecular_graph(field, cps, mol, state_dir, args, bcp_diagnostics=None, title=""):
    """Compute CP descriptors and bond paths, then write every molecular-graph product.

    Files written to ``state_dir``:
      critical_point_properties.json / .csv   local descriptors of every CP
      molecular_graph.json                    graph document (CPs, bond paths, counts)
      molecular_graph.html                    interactive 3D viewer (open in any browser)
      molecular_graph.xyz                     nuclei + CP pseudo-atoms (angstrom)
      molecular_graph.png                     static picture (only if matplotlib exists)
    """
    state_dir = Path(state_dir)
    t0 = time.perf_counter()
    try:
        bond_paths = _qtaim_trace_bond_paths(field, cps, mol, args)
    except Exception as exc:
        log(f"QTAIM bond-path tracing failed ({type(exc).__name__}: {exc}); CP properties are still written", "WARN")
        bond_paths = {}
    records = _qtaim_critical_point_properties(field, cps, mol, bcp_diagnostics, args, bond_paths=bond_paths)
    for r in records:
        if r["type"] == "BCP":
            r["interaction_class"], r["bond_path_style"] = _qtaim_classify_interaction(r, mol)
    for idx, bp in (bond_paths or {}).items():
        rec = next((r for r in records if r["cp_id"].endswith(f"_{idx + 1:04d}") and r["type"] == "BCP"), None)
        if rec is not None:
            bp["style"] = rec.get("bond_path_style", "solid")
    try:
        cp_rows = _qtaim_write_cp_coordinates(state_dir, records, mol, title=title)
        log("QTAIM CRITICAL-POINT COORDINATES (angstrom; also critical_points.xyz and "
            "critical_point_coordinates.csv):\n" + "\n".join(
                f"  {cid:<9} {kind:<4} {label:<10} {pa[0]:13.7f} {pa[1]:13.7f} {pa[2]:13.7f}"
                for cid, kind, _s, label, pa, _pb, _r, _l in cp_rows), "QTAIM")
    except Exception as exc:
        log(f"QTAIM CP coordinate files skipped: {type(exc).__name__}: {exc}", "WARN")
    _atomic_write_json(state_dir / "critical_point_properties.json", {
        "schema": "qtaim-critical-point-properties-v2",
        "energy_density_note": ("G and K are exact for the 4c density (all four spinor components); V and H use "
                                "the nonrelativistic local virial relation V = lap/4 - 2G and are bonding indicators"),
        "records": records,
    })
    _qtaim_write_cp_property_csv(state_dir / "critical_point_properties.csv", records)
    try:
        stab = _qtaim_structural_stability(records, args, mol)
        _atomic_write_json(state_dir / "qtaim_structural_stability.json", stab)
        for q in stab["pairs"]:
            if q["flag"] != "STABLE":
                _what = ("the atom's density maximum is close to annihilation with its bond CP, so "
                         "its basin and population depend strongly on the basis set (tighter s functions "
                         "move the maximum back to the nucleus)") if str(q["kind"]).startswith("NCP-BCP") else \
                        "this element depends on method/basis/geometry"
                log(f"QTAIM structural stability: {q['kind']} {q['cp_a']}/{q['cp_b']} persistence "
                    f"|d rho|={q['persistence_rho']:.2e} au ({100.0*float(q['relative_persistence']):.1f} %), "
                    f"distance={q['distance_bohr']:.3f} bohr -> near a topological catastrophe; {_what}", "WARN")
        log(f"QTAIM structural stability: pairs={len(stab['pairs'])} near_catastrophe={stab['n_near_catastrophe']} "
            f"min_persistence={stab['min_persistence_rho']}", "QTAIM")
    except Exception as exc:
        log(f"QTAIM structural-stability diagnostic skipped: {type(exc).__name__}: {exc}", "WARN")
    rings = None
    try:
        _rkey = _qtaim_viz_cache_key(cps, mol, args, "rings")
        _rcache = _qtaim_viz_cache_load(Path(state_dir) / "critical_rings.json", _rkey)
        if _rcache is not None:
            rings = {k: v for k, v in _rcache.items() if k != "key"}
        else:
            t_r = time.perf_counter()
            rings = _qtaim_axial_critical_rings(field, mol, args)
            rings["wall_seconds"] = time.perf_counter() - t_r
            if rings.get("status") == "PASS":
                _atomic_write_json(Path(state_dir) / "critical_rings.json", {**rings, "key": _rkey})
        args._qtaim_critical_rings = rings
        if rings.get("status") == "PASS":
            A = _QTAIM_BOHR_TO_ANGSTROM
            log(f"QTAIM CRITICAL RINGS (linear molecule, cylindrically symmetric density, deviation "
                f"{rings['cylindrical_symmetry_max_relative_deviation']:.1e}): {len(rings['rings'])} ring(s)"
                + "".join(f"\n  {q['id']}  {q['kind']:<14} radius {q['radius_bohr'] * A:.4f} A  axial z "
                          f"{q['z_bohr'] * A:+.4f} A  rho={q['rho']:.6e}  lap={q['laplacian']:.6e}"
                          + (f"  links {' - '.join(str(x) for x in q['links'])}" if q.get("links") else "")
                          for q in rings["rings"]), "QTAIM")
            if any(q["kind"] == "saddle ring" for q in rings["rings"]):
                log("QTAIM: bonds of this linear molecule pass through saddle rings (rank-2 critical circles "
                    "forced by the axial symmetry): their bond paths form surfaces of revolution, and the axial "
                    "points between the linked attractors are minima, (3,+3). See critical_rings.json", "STATE")
    except Exception as exc:
        log(f"QTAIM axial critical-ring search skipped: {type(exc).__name__}: {exc}", "WARN")
    payload = _qtaim_molecular_graph_payload(mol, records, bond_paths, args, title=title)
    if isinstance(rings, dict) and rings.get("status") == "PASS" and rings.get("rings"):
        payload["critical_rings"] = [{k: q[k] for k in ("id", "kind", "radius_bohr", "z_bohr", "center_bohr", "rho",
                                                        "laplacian", "eigenvalues_rz", "links", "circle_bohr",
                                                        "meridians_bohr") if k in q} for q in rings["rings"]]
    # Gradient-path families and atomic envelopes (viewer layers), and plane maps.
    plane_files = []
    if bool(getattr(args, "qtaim_flow_lines", True)):
        try:
            _fkey = _qtaim_viz_cache_key(cps, mol, args, "flow")
            _fcache = _qtaim_viz_cache_load(Path(state_dir) / "qtaim_flow_layers_cache.json", _fkey)
            if _fcache is not None:
                flow = _fcache["flow"]
                log("QTAIM gradient-field layers: cache HIT (same density, CPs and options)", "CACHE")
            else:
                flow = _qtaim_viz_flow_layers(field, cps, mol, args)
                if _fkey is not None:
                    _atomic_write_json(Path(state_dir) / "qtaim_flow_layers_cache.json", {"key": _fkey, "flow": flow})
            payload["flow"] = flow
            log(f"QTAIM GRADIENT-FIELD LAYERS: atoms={[a + 1 for a in flow['selected_atoms']]} "
                f"basin_paths={len(flow['basin_paths'])} ias_paths={len(flow['ias_paths'])} "
                f"envelopes={len(flow['envelopes'])} rho_iso={flow['rho_iso']:g} wall={flow['wall_seconds']:.1f}s", "QTAIM")
        except Exception as exc:
            log(f"QTAIM gradient-field layers skipped: {type(exc).__name__}: {exc}", "WARN")
    if str(getattr(args, "qtaim_plane", "auto")).lower() != "none":
        try:
            _pkey = _qtaim_viz_cache_key(cps, mol, args, "plane")
            _pcache = _qtaim_viz_cache_load(Path(state_dir) / "qtaim_plane_maps_cache.json", _pkey)
            if _pcache is not None and all(Path(f).exists() for f in _pcache.get("files", [])):
                plane_files = list(_pcache["files"])
                log("QTAIM plane maps: cache HIT (same density, CPs and options)", "CACHE")
            else:
                plane_files = _qtaim_viz_plane_maps(field, cps, mol, state_dir, args, bond_paths=bond_paths)
                if _pkey is not None and plane_files:
                    _atomic_write_json(Path(state_dir) / "qtaim_plane_maps_cache.json",
                                       {"key": _pkey, "files": [str(f) for f in plane_files]})
            if plane_files:
                log("QTAIM PLANE MAPS: " + ", ".join(Path(f).name for f in plane_files), "QTAIM")
        except Exception as exc:
            log(f"QTAIM plane maps skipped: {type(exc).__name__}: {exc}", "WARN")
    if bool(getattr(args, "laplacian_maps", True)):
        try:
            # same density, CPs and map options -> the maps of the early topology export are reused
            _lkey = _qtaim_viz_cache_key(cps, mol, args, "laplacian")
            if _lkey is not None:
                _lkey = hashlib.sha256((_lkey + repr([getattr(args, k, None) for k in (
                    "laplacian_plane", "laplacian_map_qtaim_planes", "qtaim_plane", "laplacian_map_grid",
                    "laplacian_map_extent", "laplacian_map_units", "laplacian_map_style", "laplacian_map_vlim",
                    "laplacian_map_formats", "laplacian_map_cp_tolerance", "laplacian_map_label_cps")]
                    + ["critical-rings-v1"])).encode()).hexdigest()
            _lcache = _qtaim_viz_cache_load(Path(state_dir) / "laplacian_maps" / "laplacian_maps.json", _lkey)
            if _lcache is not None and all((Path(state_dir) / "laplacian_maps" / f).exists()
                                           for m in _lcache.get("maps", []) for f in m.get("files", [])):
                _lmaps = _lcache["maps"]
                log("QTAIM Laplacian maps: cache HIT (same density, CPs and options)", "CACHE")
            else:
                _lmaps = _qtaim_laplacian_maps(field, mol, records, bond_paths, state_dir, args,
                                               title_base=Path(str(getattr(args, "input", "") or "")).stem)
                if _lkey is not None:
                    _lj = Path(state_dir) / "laplacian_maps" / "laplacian_maps.json"
                    _ld = json.loads(_lj.read_text(encoding="utf-8")) if _lj.exists() else {"maps": _lmaps}
                    _ld["key"] = _lkey
                    _atomic_write_json(_lj, _ld)
            payload["laplacian_maps"] = [{**e, "files": [f"laplacian_maps/{f}" for f in e["files"]]} for e in _lmaps]
        except Exception as exc:
            log(f"QTAIM Laplacian maps skipped: {type(exc).__name__}: {exc}", "WARN")
    payload["viewer_context"] = {"input": Path(str(getattr(args, "input", "") or "")).name,
                                 "program": f"{PROGRAM_NAME} {PROGRAM_VERSION} (engine {SCRIPT_VERSION})",
                                 "dhf_interaction": str(getattr(args, "dhf_interaction", "breit"))}
    _atomic_write_json(state_dir / "molecular_graph.json", payload)
    _qtaim_write_molecular_graph_html(state_dir / "molecular_graph.html", payload)
    _qtaim_write_molecular_graph_xyz(state_dir / "molecular_graph.xyz", payload)
    png = False
    if bool(getattr(args, "qtaim_molecular_graph_png", True)):
        try:
            png = _qtaim_write_molecular_graph_png(state_dir / "molecular_graph.png", payload)
        except Exception as exc:
            log(f"QTAIM molecular-graph PNG skipped: {type(exc).__name__}: {exc}", "WARN")
    n_ok = sum(1 for bp in bond_paths.values() if bp["consistent_with_connectivity"])
    log(f"QTAIM MOLECULAR GRAPH: bond_paths={len(bond_paths)} consistent={n_ok}/{len(bond_paths)} "
        f"counts={payload['counts']} Poincare-Hopf={payload['poincare_hopf']['n-b+r-c']} "
        f"files=molecular_graph.html/.json/.xyz{'/.png' if png else ''} wall={time.perf_counter() - t0:.2f}s", "QTAIM")
    return records, payload


def _qtaim_load_aimall_cp_file(path):
    """Read the critical points of an AIMAll .sum or .mgp file into the graph schema.

    AIMAll writes one block per CP:
        CP# 3     Coords =  x  y  z            (bohr)
                  Type = (3,-1) BCP C1 H2
                  Rho =  ...
                  HessRho_EigVals =  l1  l2  l3
                  DelSqRho =  ...
                  Bond Ellipticity =  ...
    Only these fields are needed for the comparison.  Atom labels such as "C1" are
    converted to 0-based indices from their number.
    """
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    blocks = re.split(r"\n\s*CP#\s*", "\n" + text)[1:]
    num = r"[-+]?\d*\.?\d+(?:[EeDd][-+]?\d+)?"
    kind = {"(3,-3)": "NCP", "(3,-1)": "BCP", "(3,+1)": "RCP", "(3,1)": "RCP", "(3,+3)": "CCP", "(3,3)": "CCP"}
    cps = []
    for k, b in enumerate(blocks):
        m = re.search(r"Coords\s*=\s*(" + num + r")\s+(" + num + r")\s+(" + num + r")", b)
        t = re.search(r"Type\s*=\s*(\(3,\s*[-+]?\d\))\s*([A-Za-z]+)?\s*([^\n]*)", b)
        if not m or not t:
            continue
        f = lambda x: float(x.replace("D", "E").replace("d", "e"))
        ctype = kind.get(t.group(1).replace(" ", ""), "OTHER")
        labels = re.findall(r"[A-Z][a-z]?\d+", t.group(3) or "")
        atoms = [int(re.sub(r"\D", "", lab)) - 1 for lab in labels]
        def grab(key):
            g = re.search(key + r"\s*=\s*(" + num + r")", b)
            return f(g.group(1)) if g else float("nan")
        eig = re.search(r"HessRho_EigVals\s*=\s*(" + num + r")\s+(" + num + r")\s+(" + num + r")", b)
        eps = grab(r"Bond Ellipticity")
        rec = {"cp_id": f"{ctype}_{k + 1:04d}", "type": ctype,
               "position_bohr": [f(m.group(i)) for i in (1, 2, 3)],
               "rho": grab(r"\bRho"), "laplacian": grab(r"DelSqRho"),
               "eigenvalues": [f(eig.group(i)) for i in (1, 2, 3)] if eig else None,
               "ellipticity": eps if (ctype == "BCP" and np.isfinite(eps)) else None,
               "atoms": atoms or None,
               "bond": "-".join(labels[:2]) if ctype == "BCP" and len(labels) >= 2 else None}
        cps.append(rec)
    counts = {t: sum(1 for c in cps if c["type"] == t) for t in ("NCP", "BCP", "RCP", "CCP")}
    return {"schema": "aimall-cp-import", "source": str(path), "counts": counts, "critical_points": cps, "nodes": []}


def _qtaim_load_graph_any(path):
    """Load a molecular graph from CATRINA JSON or from an AIMAll .sum/.mgp file."""
    if str(path).lower().endswith((".sum", ".mgp", ".sumviz", ".mgpviz")):
        return _qtaim_load_aimall_cp_file(path)
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _qtaim_align_graphs(A, B):
    """Rigidly superimpose graph B onto A using the nuclear CPs matched by atom index (Kabsch).

    Returns B's CP positions in A's frame; the identity is used when fewer than three
    common nuclear CPs exist (both graphs are then assumed to share one frame)."""
    def ncp_map(G):
        out = {}
        for c in G.get("critical_points", []):
            if c["type"] == "NCP" and c.get("atoms"):
                out[int(c["atoms"][0])] = np.asarray(c["position_bohr"], float)
        return out
    a, b = ncp_map(A), ncp_map(B)
    common = sorted(set(a) & set(b))
    if len(common) < 3:
        return lambda x: np.asarray(x, float), {"aligned": False, "common_nuclei": len(common)}
    P = np.vstack([b[i] for i in common]); Q = np.vstack([a[i] for i in common])
    pc, qc = P.mean(axis=0), Q.mean(axis=0)
    U, _S, Vt = np.linalg.svd((P - pc).T @ (Q - qc))
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    rmsd = float(np.sqrt(np.mean(np.sum(((P - pc) @ R.T + qc - Q) ** 2, axis=1))))
    return (lambda x: (np.asarray(x, float) - pc) @ R.T + qc), {"aligned": True, "common_nuclei": len(common), "nuclear_rmsd_bohr": rmsd}


def _qtaim_compare_molecular_graphs(reference_path, target_path, tol=0.10, out_path=None):
    """Compare two molecular_graph.json files (CP creation/annihilation, descriptor changes).

    CPs of the same type are matched greedily by distance (bohr) after both graphs
    are expressed in their own coordinates (the geometries must be the same
    molecule in the same orientation, e.g. two levels of theory on one geometry).
    BCPs are additionally matched by the bonded atom pair.  The report lists
    matched CPs with the changes of rho, Laplacian and ellipticity, CPs present only
    in one graph, and bond paths that appear or disappear.
    """
    A = _qtaim_load_graph_any(reference_path)
    B = _qtaim_load_graph_any(target_path)
    to_A, align_meta = _qtaim_align_graphs(A, B)
    for c in B.get("critical_points", []):
        c["position_bohr"] = to_A(c["position_bohr"]).tolist()
    report = {"schema": "qtaim-molecular-graph-comparison-v1", "reference": str(reference_path),
              "target": str(target_path), "match_tolerance_bohr": float(tol), "alignment": align_meta,
              "counts_reference": A.get("counts"), "counts_target": B.get("counts"),
              "matched": [], "only_in_reference": [], "only_in_target": []}
    for t in ("BCP", "RCP", "CCP", "NCP"):
        ca = [c for c in A.get("critical_points", []) if c["type"] == t]
        cb = [c for c in B.get("critical_points", []) if c["type"] == t]
        used = set()
        for c in ca:
            best, bd = None, float("inf")
            for j, d in enumerate(cb):
                if j in used:
                    continue
                if t == "BCP" and c.get("atoms") and d.get("atoms") and sorted(c["atoms"]) != sorted(d["atoms"]):
                    continue
                dist = float(np.linalg.norm(np.asarray(c["position_bohr"]) - np.asarray(d["position_bohr"])))
                if dist < bd:
                    best, bd = j, dist
            if best is not None and bd <= tol:
                used.add(best); d = cb[best]
                e1, e2 = c.get("ellipticity"), d.get("ellipticity")
                report["matched"].append({
                    "type": t, "reference_cp": c["cp_id"], "target_cp": d["cp_id"], "bond": c.get("bond"),
                    "displacement_bohr": bd,
                    "delta_rho": d["rho"] - c["rho"], "delta_laplacian": d["laplacian"] - c["laplacian"],
                    "delta_ellipticity": (e2 - e1) if (e1 is not None and e2 is not None) else None,
                })
            else:
                report["only_in_reference"].append({"type": t, "cp": c["cp_id"], "bond": c.get("bond")})
        report["only_in_target"] += [{"type": t, "cp": d["cp_id"], "bond": d.get("bond")}
                                     for j, d in enumerate(cb) if j not in used]
    report["molecular_graph_changed"] = bool(report["only_in_reference"] or report["only_in_target"])
    lines = [f"Molecular-graph comparison  reference={reference_path}  target={target_path}",
             f"  counts reference={A.get('counts')}  target={B.get('counts')}  alignment={align_meta}",
             f"  topology changed: {report['molecular_graph_changed']}"]
    for m in report["matched"]:
        de = "" if m["delta_ellipticity"] is None else f" d_eps={m['delta_ellipticity']:+.3e}"
        lines.append(f"  {m['type']} {m['reference_cp']}->{m['target_cp']} {m['bond'] or ''} "
                     f"shift={m['displacement_bohr']:.3e} d_rho={m['delta_rho']:+.3e} d_lap={m['delta_laplacian']:+.3e}{de}")
    for c in report["only_in_reference"]:
        lines.append(f"  ANNIHILATED in target: {c['type']} {c['cp']} {c.get('bond') or ''}")
    for c in report["only_in_target"]:
        lines.append(f"  CREATED in target:     {c['type']} {c['cp']} {c.get('bond') or ''}")
    if out_path:
        Path(out_path).write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report, lines


def _qtaim_ias_surface_property_report(state_dir, flux, args):
    """Per-pair IAS area and zero-flux quality report from the saved IAS meshes."""
    state_dir=Path(state_dir); meta={}
    mp=state_dir/"ias_mesh_meta.json"
    if mp.exists():
        try: meta=json.loads(mp.read_text(encoding="utf-8"))
        except Exception: meta={}
    fm=meta.get("final_metrics",{}) or {}
    per_pair=[]
    mesh_path=state_dir/"ias_mesh.npz"
    if mesh_path.exists():
        try:
            meshes=_ias_load_mesh_file(mesh_path)
            for m in meshes:
                V=np.asarray(m["vertices"],float); T=np.asarray(m["triangles"],np.int32)
                area=0.0
                if len(T):
                    p0=V[T[:,0]]; p1=V[T[:,1]]; p2=V[T[:,2]]
                    area=float(0.5*np.sum(np.linalg.norm(np.cross(p1-p0,p2-p0),axis=1)))
                per_pair.append({"pair":[int(x) for x in m.get("pair",[])],"surface_area_bohr2":area,"vertices":int(len(V)),"triangles":int(len(T))})
        except Exception as exc:
            per_pair=[{"status":"UNAVAILABLE","reason":f"{type(exc).__name__}: {exc}"}]
    report={
        "schema":"qtaim-ias-surface-properties-v1",
        "surface_area_bohr2":fm.get("surface_area"),
        "vertices":meta.get("vertices"),
        "triangles":meta.get("triangles"),
        "edge_p95_bohr":fm.get("edge_p95"),
        "aspect_p95":fm.get("aspect_p95"),
        "flux_rms":None if not flux else flux.get("rms"),
        "flux_p95":None if not flux else flux.get("p95"),
        "flux_max":None if not flux else flux.get("max"),
        "excluded_area_fraction":None if not flux else flux.get("excluded_fraction"),
        "surface_source":None if not flux else flux.get("surface_source"),
        "per_pair":per_pair,
        "energy_flux":{"status":"NOT_VALIDATED","reason":"relativistic energy/stress-tensor surface flux is not validated in this production branch"},
        "ehrenfest_force":{"status":"NOT_VALIDATED","reason":"relativistic IAS Ehrenfest-force implementation is not validated in this production branch"},
    }
    if bool(getattr(args,"qtaim_surface_energy_flux",False)) and args.strict:
        fail("IAS energy flux/Ehrenfest-force was requested, but the relativistic surface-energy implementation is not validated")
    return report


def _qtaim_run_optional_property_suite(field, basin, dm, mol, cps, state_dir, flux, convergence, args, bcp_diagnostics=None):
    """Generate extensible QTAIM property artifacts without weakening scientific QC."""
    mode=_qtaim_property_suite_mode(args); capabilities=_qtaim_property_capability_report(args)
    _atomic_write_json(Path(state_dir)/"qtaim_property_capabilities.json",capabilities)
    # Critical-point descriptors, bond paths and molecular-graph files (JSON/HTML/XYZ/PNG).
    _title=f"{Path(str(getattr(args,'input','') or 'molecule')).stem}  [{Path(state_dir).name}]"
    cp_records,_graph=_qtaim_export_molecular_graph(field,cps,mol,state_dir,args,bcp_diagnostics=bcp_diagnostics,title=_title)

    extended=mode in {"extended","all"} or bool(getattr(args,"qtaim_atomic_multipoles",False)) or bool(getattr(args,"qtaim_atomic_kinetic_diagnostic",False)) or str(getattr(args,"qtaim_energy_partition","none")) in {"diagnostic","iqa"}
    atomic_extra={"suite":mode,"atoms":{},"energy_partition":{"requested":str(getattr(args,"qtaim_energy_partition","none")),"status":"NOT_REQUESTED"}}
    do_multipoles=extended and (bool(getattr(args,"qtaim_atomic_multipoles",False)) or mode in {"extended","all"})
    if do_multipoles:
        # Cross-check multipole-pass population against the same certified basin electron count.
        refN=np.zeros(int(mol.natm),float)
        c=np.asarray(basin.coords,float); w=np.asarray(basin.weights,float); lab=np.asarray(basin.assigned,np.int32)
        bsz=max(64,int(getattr(args,"qtaim_property_stream_block",256)))
        for i0 in range(0,len(c),bsz):
            i1=min(i0+bsz,len(c)); rr=field.scalar_value(c[i0:i1]); ll=lab[i0:i1]; ww=w[i0:i1]
            good=(ll>=0)&(ll<int(mol.natm))
            if np.any(good): refN += np.bincount(ll[good],weights=ww[good]*np.asarray(rr,float)[good],minlength=int(mol.natm))
        mp=_qtaim_integrate_atomic_multipoles(field,basin,mol,args,reference_populations=refN)
        for A in range(mol.natm):
            atomic_extra["atoms"].setdefault(A,{}).update(mp.get(A,{}));
        atomic_extra["multipole_max_rank"]=int(getattr(args,"qtaim_multipole_max_rank",2))
    do_k=extended and (bool(getattr(args,"qtaim_atomic_kinetic_diagnostic",False)) or mode in {"extended","all"} or getattr(args,"qtaim_energy_partition","none")=="diagnostic")
    if do_k:
        if bool(getattr(args,"qtaim_kinetic_gradient_core",False)):
            # The priority property kernel already accumulates the gradient-form kinetic
            # diagnostic during the main fused AO derivative pass. Re-evaluating the
            # entire basin here would be redundant and would reintroduce the very
            # property-field bottleneck this release is designed to remove.
            atomic_extra["energy_partition"]={"requested":"diagnostic","status":"FUSED_IN_CORE_PROPERTY_PASS","definition":"gradient-form kinetic diagnostic only; not K(A)/T(A)"}
        else:
            kd=_qtaim_atomic_kinetic_gradient_diagnostic(field,basin,dm,mol,args)
            for A,v in kd.items(): atomic_extra["atoms"].setdefault(A,{}).update(v)
            atomic_extra["energy_partition"]={"requested":"diagnostic","status":"DIAGNOSTIC_ONLY","definition":"gradient-form kinetic diagnostic only"}
    elif str(getattr(args,"qtaim_energy_partition","none"))=="iqa":
        atomic_extra["energy_partition"]={"requested":"iqa","status":"NOT_IMPLEMENTED_RELATIVISTIC","reason":"relativistic IQA is not implemented for the engine's densities (X2C/ZORA/DCB states). Four-component Dirac-Coulomb DHF IQA with point nuclei: catrina-scf --method dhf --iqa; nonrelativistic IQA: catrina-scf --iqa"}
        if args.strict: fail("IQA was requested for a relativistic density; relativistic IQA is not implemented (nonrelativistic IQA: catrina-scf --iqa)")
    else:
        atomic_extra["energy_partition"]={"requested":"none","status":"NOT_REQUESTED"}
    for A in range(mol.natm):
        atomic_extra["atoms"].setdefault(A,{})["E(A)"]={"value":None,"status":"NOT_VALIDATED","reason":"exact virial/IQA atomic energy partition is not validated for the relativistic physical-density branch"}
    atomic_extra["capabilities"]=capabilities
    _atomic_write_json(Path(state_dir)/"extended_atomic_properties.json",atomic_extra)

    ias_report=_qtaim_ias_surface_property_report(state_dir,flux,args)
    _atomic_write_json(Path(state_dir)/"ias_surface_properties.json",ias_report)
    return {"capabilities":capabilities,"critical_points":cp_records,"extended_atomic":atomic_extra,"ias_surface":ias_report}

def _qtaim_ias_mesh_degeneracy_forensics(
    vertices, triangles, ntheta, nlev, periodic_closed=True, cut_edge_index=None,
    zero_tol=1e-14, max_records=32,
):
    """Vectorized mesh forensic classifier used before authoritative topology QC.

    It distinguishes BCP-fan degeneracy from side-quad degeneracy and records the
    exact local indexing needed to reproduce the defect.  Endpoint-gap statistics
    are diagnostic only and never constitute a 0.30 acceptance predicate.
    """
    V=np.asarray(vertices,float)
    T=np.asarray(triangles,np.int32)
    result={
        "schema":"qtaim-ias-mesh-forensics-v1",
        "zero_tol":float(zero_tol),
        "vertices":int(len(V)) if V.ndim==2 else 0,
        "triangles":int(len(T)) if T.ndim>=1 else 0,
        "zero_area_triangles":0,
        "fan_zero_area_triangles":0,
        "side_zero_area_triangles":0,
        "nonfinite_triangles":0,
        "records":[],
        "outer_endpoint_gap":{"count":0,"max":None,"p95":None,"median":None,"second_max":None,"large_gap_count":0},
    }
    if V.ndim!=2 or V.shape[1]!=3 or T.ndim!=2 or T.shape[1]!=3 or len(T)==0:
        result["input_valid"]=False
        return result
    result["input_valid"]=True
    P=V[T]
    cr=np.cross(P[:,1]-P[:,0],P[:,2]-P[:,0])
    area2=np.linalg.norm(cr,axis=1)
    bad=(~np.isfinite(area2)) | (area2<=float(zero_tol))
    bad_idx=np.flatnonzero(bad)
    result["zero_area_triangles"]=int(len(bad_idx))
    result["nonfinite_triangles"]=int(np.count_nonzero(~np.isfinite(area2)))

    edges=_ias_ring_edge_indices(int(ntheta),bool(periodic_closed),cut_edge_index)
    fan_count=len(edges)
    ecount=max(len(edges),1)
    for ti in bad_idx[:int(max_records)].tolist():
        if ti<fan_count:
            region="BCP_FAN"
            q=None; radial=None; edge_pos=int(ti)
        else:
            q=int((ti-fan_count)//2)
            radial=int(q//ecount)
            edge_pos=int(q%ecount)
            region="SIDE_QUAD"
        if region=="BCP_FAN":
            result["fan_zero_area_triangles"]+=1
        else:
            result["side_zero_area_triangles"]+=1
        result["records"].append({
            "triangle_index":int(ti),
            "region":region,
            "quad_index":q,
            "radial_level":radial,
            "ring_edge_position":edge_pos,
            "vertex_ids":T[int(ti)].astype(int).tolist(),
            "area2":float(area2[int(ti)]) if np.isfinite(area2[int(ti)]) else None,
            "finite":bool(np.isfinite(area2[int(ti)])),
        })
    # If there are more bad triangles than the record cap, retain the exact counts.
    if len(bad_idx)>int(max_records):
        # The counts above are only for the retained records; recompute exact region counts.
        result["fan_zero_area_triangles"]=int(np.count_nonzero(bad_idx<fan_count))
        result["side_zero_area_triangles"]=int(np.count_nonzero(bad_idx>=fan_count))
    result["fan_triangle_count"]=int(fan_count)
    result["side_quad_count"]=int(max(0,(len(T)-fan_count)//2))

    # Outer-ring endpoint gaps are a geometry suspect metric only.
    n=int(max(0,ntheta)); lev=int(max(0,nlev))
    if n>=2 and lev>=1 and len(V)>=1+lev*n:
        outer=V[1+(lev-1)*n:1+lev*n]
        if len(outer)==n:
            gap=np.linalg.norm(outer-np.roll(outer,-1,axis=0),axis=1)
            finite=gap[np.isfinite(gap)&(gap>0.0)]
            if len(finite):
                finite=np.asarray(finite,float)
                sf=np.sort(finite)
                max_idx=int(np.argmax(gap))
                sf_idx=np.argsort(np.where(np.isfinite(gap)&(gap>0.0),gap,-np.inf))
                second_idx=int(sf_idx[-2]) if len(sf_idx)>=2 else int(max_idx)
                result["outer_endpoint_gap"]={
                    "count":int(len(finite)),
                    "max":float(np.max(finite)),
                    "p95":float(np.percentile(finite,95)),
                    "median":float(np.median(finite)),
                    "second_max":float(sf[-2]) if len(sf)>=2 else float(sf[-1]),
                    "large_gap_count":int(np.count_nonzero(finite>4.0*max(float(np.median(finite)),1e-12))),
                    "max_edge_index":int(max_idx),
                    "second_max_edge_index":int(second_idx),
                }
                med=max(float(np.median(finite)),1e-12)
                result["outer_endpoint_gap"]["max_over_median"]=float(np.max(finite)/med)
    result["status"]="PASS" if int(result["zero_area_triangles"])==0 else "FAIL"
    return result


def _qtaim_ias_mesh_component_preflight(mesh, args, forensic=None):
    """Single component gate joining cardinality, repair, and topology-suspect evidence."""
    zero_tol=float(getattr(args,"qtaim_mesh_zero_area_tol",1e-14))
    V=np.asarray(mesh.get("vertices",[]),float)
    T=np.asarray(mesh.get("triangles",[]),np.int32)
    ntheta=int(mesh.get("angular_points",0) or 0)
    # Production meshes use ``growth_levels`` and ``periodic_cut_edge_index``.
    # Keep older forensic artifacts readable without converting absent metadata
    # into a false geometry certification.
    nlev=int(mesh.get("radial_levels",mesh.get("growth_levels",0)) or 0)
    periodic_closed=bool(mesh.get("periodic_closed",True))
    cut_edge_index=_qtaim_mesh_cut_spec(mesh)
    report=forensic or _qtaim_ias_mesh_degeneracy_forensics(
        V,T,ntheta,nlev,periodic_closed,cut_edge_index,zero_tol
    )
    initial=int(mesh.get("proaim_initial_trajectories",0) or 0)
    inserted=int(mesh.get("proaim_inserted_trajectories",0) or 0)
    observed=int(mesh.get("proaim_observed_total_trajectory_records",0) or 0)
    special=int(mesh.get("proaim_rcp_special_seed_count",0) or 0)
    angular=int(mesh.get("angular_points",0) or 0)
    cardinality_ok=(
        angular>=initial and
        inserted==angular-initial and
        observed==angular+special
    )
    report["cardinality"]={
        "initial":initial,"inserted":inserted,"angular_points":angular,
        "special_records":special,"observed_total":observed,
        "PASS":bool(cardinality_ok),
    }
    conditioned=bool(mesh.get("proaim_rcp_conditioned",False))
    report["rcp_context"]={
        "rcp_conditioned":conditioned,
        "special_guidance_records":special,
        "guidance_authority":"GEOMETRIC_GUIDANCE_PLUS_TRACED_AUXILIARY_RCP_PATH",
        "actual_rcp_to_bcp_path_geometry_in_surface":False,
        "actual_rcp_local_special_path_geometry_traced":bool(mesh.get("proaim_rcp_special_path_geometry_verified",False)),
        "special_path_geometry_summary":dict(mesh.get("proaim_rcp_special_geometry_summary",{}) or {}),
    }
    suspects=[]
    if not cardinality_ok:
        suspects.append("IAS_TRAJECTORY_CARDINALITY_MISMATCH")
    if int(report.get("fan_zero_area_triangles",0))>0:
        suspects.append("BCP_FAN_DEGENERACY")
    if int(report.get("side_zero_area_triangles",0))>0:
        suspects.append("SIDE_QUAD_DEGENERACY")
    gap=report.get("outer_endpoint_gap",{}) or {}
    if conditioned and float(gap.get("max_over_median",0.0) or 0.0)>20.0:
        suspects.append("RCP_ENDPOINT_GAP_SEAM_SUSPECT")
    report["suspects"]=suspects
    report["PASS"]=bool(cardinality_ok and int(report.get("zero_area_triangles",0))==0)
    return report


def _qtaim_ias_mesh_integrated_preflight(meshes,args, write_path=None):
    """Run the complete cheap geometry audit before expensive basin/ray integration."""
    reports=[]
    for mesh in meshes or []:
        reports.append(_qtaim_ias_mesh_component_preflight(mesh,args))
    failures=[r for r in reports if not bool(r.get("PASS",False))]
    summary={
        "schema":"qtaim-ias-integrated-geometry-preflight-v1",
        "status":"PASS" if not failures else "FAIL",
        "components":reports,
        "failed_components":[r.get("pair",r.get("rcp_context",{})) for r in failures],
        "suspect_histogram":{},
    }
    hist={}
    for r in reports:
        for s in r.get("suspects",[]):
            hist[s]=hist.get(s,0)+1
    summary["suspect_histogram"]=dict(sorted(hist.items()))
    if write_path is not None:
        try:
            _atomic_write_json(Path(write_path),summary)
        except Exception:
            pass
    return summary


def _ias_mesh_topology_qc_fast(meshes,args):
    """Vectorized structural/topology QC for IAS path-family meshes.

    This computes the same observable predicates as the legacy implementation:
    duplicate vertices, zero-area triangles, nonmanifold edges and boundary edges.
    Edge incidence is built once per mesh from vectorized endpoint sorting; triangle
    areas are evaluated in one NumPy kernel. Deterministic ordering is preserved.
    """
    components=[]; ok_global=True
    dup_tol=float(getattr(args,"qtaim_mesh_duplicate_tol",1e-8))
    zero_tol=float(getattr(args,"qtaim_mesh_zero_area_tol",1e-14))
    for mesh in meshes or []:
        pair=list(map(int,mesh.get("pair",[])))
        V=np.asarray(mesh.get("vertices",[]),float)
        T=np.asarray(mesh.get("triangles",[]),np.int32)
        if T.ndim != 2 or T.shape[1] != 3 or len(T)==0:
            dup=int(len(V)-len(_qtaim_unique_float_rows(np.round(V/max(dup_tol,1e-15))*max(dup_tol,1e-15)))) if len(V) else 0
            diag={"pair":pair,"vertices":int(len(V)),"triangles":int(len(T)),
                  "duplicate_vertices":dup,"zero_area_triangles":0,
                  "nonmanifold_edges":0,"boundary_edges":0,"area_min":None,"area_max":None}
            diag["PASS"]=bool(dup==0 and len(T)==0)
            components.append(diag); ok_global &= diag["PASS"]; continue

        a=V[T[:,0]]; b=V[T[:,1]]; c=V[T[:,2]]
        cr=np.cross(b-a,c-a)
        area2=np.linalg.norm(cr,axis=1)
        zero=int(np.count_nonzero(area2<=zero_tol))
        areas=0.5*area2[area2>zero_tol]

        edges=np.concatenate((T[:,[0,1]],T[:,[1,2]],T[:,[2,0]]),axis=0)
        edges=np.sort(edges,axis=1)
        _,counts=_qtaim_unique_edge_rows(edges,return_counts=True)
        nonman=int(np.count_nonzero(counts>2))
        boundary=int(np.count_nonzero(counts==1))

        rounded=np.round(V/max(dup_tol,1e-15))*max(dup_tol,1e-15)
        _uq,_inv,_cnt=_qtaim_unique_float_rows(rounded,return_inverse=True,return_counts=True)
        dup=int(len(V)-len(_uq)) if len(V) else 0
        dup_examples=[]
        exact_dup=0
        if dup:
            _inv=np.asarray(_inv).reshape(-1)
            for _gi,_g in enumerate(np.flatnonzero(_cnt>1)):
                _ids=np.flatnonzero(_inv==_g)[:4]
                _sep=float(np.max(np.linalg.norm(V[_ids]-V[_ids[0]][None,:],axis=1)))
                if _sep==0.0:
                    exact_dup+=1
                if _gi<8:
                    dup_examples.append({"vertex_indices":[int(i) for i in _ids],
                                         "coords":[[float(x) for x in V[i]] for i in _ids],
                                         "max_separation":_sep})
        diag={"pair":pair,"vertices":int(len(V)),"triangles":int(len(T)),
              "duplicate_vertices":dup,"exact_duplicate_vertices":int(exact_dup),
              "duplicate_examples":dup_examples,"zero_area_triangles":zero,
              "nonmanifold_edges":nonman,"boundary_edges":boundary,
              "area_min":float(np.min(areas)) if len(areas) else None,
              "area_max":float(np.max(areas)) if len(areas) else None}
        # Vertices closer than dup_tol but not identical occur where neighbouring gradient
        # paths genuinely coincide for a stretch (a ridge of the IAS path family resolved by
        # very small launch-angle offsets).  They are acceptable when every triangle keeps
        # a positive area and the mesh stays manifold; identical vertices are not.
        diag["near_coincident_vertices_accepted"]=bool(dup>0 and exact_dup==0 and zero==0 and nonman==0)
        diag["PASS"]=bool(exact_dup==0 and zero==0 and nonman==0)
        components.append(diag); ok_global &= diag["PASS"]
    return {"schema":"qtaim-ias-mesh-topology-qc-v1","components":components,"PASS":bool(ok_global)}


def _attach_atomic_convergence_errors(props, convergence):
    """Attach conservative last-step absolute/relative errors to every stored scalar property."""
    if not convergence:
        return
    records=[r for r in convergence if isinstance(r,dict) and r.get("property_snapshot")]
    if not records:
        return
    last=records[-1]
    snap_cur=last.get("property_snapshot",{})
    snap_prev=records[-2].get("property_snapshot",{}) if len(records)>=2 else {}
    for A,p in props.items():
        for key,val in list(p.items()):
            if not isinstance(val,(int,float,np.floating)) or not np.isfinite(val):
                continue
            k=f"{A}:{key}"
            cur=snap_cur.get(k)
            prev=snap_prev.get(k)
            if isinstance(cur,(int,float)) and isinstance(prev,(int,float)):
                err=abs(float(cur)-float(prev))
            else:
                err=None
            if key=="N(A)":
                p["N(A)_error"]=err
            elif key=="q(A)":
                p["q(A)_error"]=err
            else:
                p[f"{key}_error"]=err

def _ias_bcp_angular_parameters(eigenvalues, args):
    """Return periodic BCP angular-launch parameters for IAS path generation.

    Strict production uses a periodic uniform angular parameterization.  The prior
    QUOTIENT map x -> x**ratio is not periodic at the 0/2*pi seam when ratio>1,
    so its seam spacing can become the dominant IAS-spacing outlier.  The quotient
    mode is retained only as an explicit non-production experiment.
    """
    eig=np.asarray(eigenvalues,float).reshape(-1)
    neg=eig[eig<0.0]
    if len(neg)!=2 or not np.all(np.isfinite(neg)):
        return {"mode":"uniform","ratio":1.0,"negative_eigenvalues":neg.tolist(),
                "requested_mode":"uniform","production_periodic_uniform":True}

    hard=float(np.min(neg)); soft=float(np.max(neg))
    raw_ratio=abs(hard)/max(abs(soft),1e-300)
    cap=max(1.0,float(getattr(args,"ias_bcp_angular_ratio_cap",32.0)))
    requested_mode=str(getattr(args,"ias_bcp_angular_sampling","uniform")).lower()
    if requested_mode not in {"uniform","quotient"}:
        requested_mode="uniform"

    strict_prod=bool(getattr(args,"strict",False))
    # Scientific production contract: only the periodic launch distribution is accepted.
    mode="uniform" if strict_prod else requested_mode
    ratio=1.0 if mode!="quotient" else float(np.clip(raw_ratio,1.0,cap))
    return {
        "mode":mode,
        "ratio":ratio,
        "negative_eigenvalues":[hard,soft],
        "hard_abs_over_soft_abs":raw_ratio,
        "ratio_cap":cap,
        "requested_mode":requested_mode,
        "production_periodic_uniform":bool(strict_prod),
    }


def _ias_bcp_angles(ntheta, angular):
    """Angles of the gradient paths launched around a BCP (uniform or graded in angle)."""
    n=max(1,int(ntheta)); x=(np.arange(n,dtype=float)+0.5)/n
    ratio=float(angular.get("ratio",1.0)); mode=str(angular.get("mode","uniform"))
    mapped=x**ratio if mode=="quotient" else x
    return 2.0*np.pi*mapped


def _build_bcp_seeded_ias_meshes(field,mol,cps,args):
    """Build independent BCP IAS families in parallel without changing the family authority.

    The numerical implementation remains _build_bcp_seeded_ias_meshes_serial().  The wrapper
    only changes execution granularity: each BCP family gets an isolated field/configuration,
    native numerical kernels are forced single-threaded inside each worker, and results are
    collected deterministically by original BCP order.  A worker failure discards the partial
    parallel result and reruns the complete family list serially through the unchanged authority.
    """
    cp_items=[cp for cp in cps if str(getattr(cp,'cp_type',''))=='BCP' and getattr(cp,'atoms',None) is not None]
    parallel_enabled=bool(getattr(args,'ias_gradient_path_parallel_enabled',True))
    if len(cp_items)<=1 or not parallel_enabled:
        return _build_bcp_seeded_ias_meshes_serial(field,mol,cps,args)
    workers=min(len(cp_items),_qtaim_auto_workers(args,len(cp_items),'ias-path-initialization'))
    if workers<=1:
        return _build_bcp_seeded_ias_meshes_serial(field,mol,cps,args)

    def one(item):
        idx,cp=item
        local=_qtaim_clone_namespace(args)
        local._qtaim_ias_worker_mesh_index=int(idx)
        local._qtaim_ias_metric_meshes=tuple()
        local._qtaim_ias_ignore_global_resume_handoff=True
        # A worker owns one numerical BCP family, but RCP conditioning is a
        # molecule-global topological fact.  Transport the immutable CP inventory
        # read-only; no extra numerical work or nested executor is introduced.
        local._qtaim_ias_global_cps=tuple(cps)
        wf=_qtaim_clone_field_for_worker(field,args)
        return int(idx),_build_bcp_seeded_ias_meshes_serial(wf,mol,[cp],local)

    started=time.perf_counter()
    results,telemetry=_qtaim_parallel_deterministic_map(
        list(enumerate(cp_items)),one,args,stage='ias-path-initialization',max_workers=workers
    )
    meshes=[]; bpts=[]; bpairs=[]; blo=[]; bhi=[]
    for payload in sorted(results,key=lambda x:int(x[0])):
        _,part=payload
        pm,pb,pp,plo,phi=part
        offset=len(meshes)
        for jj,m in enumerate(pm):
            m=dict(m)
            m['component_id']=int(offset+jj)
            meshes.append(m)
        bpts.extend(pb); bpairs.extend(pp); blo.extend(plo); bhi.extend(phi)
    try:
        args._qtaim_ias_initial_parallel_runtime={
            'enabled':bool(telemetry.get('enabled',False)),
            'workers':int(telemetry.get('workers',1)),
            'families':len(cp_items),
            'fallback':bool(telemetry.get('fallback',False)),
            'wall_seconds':float(time.perf_counter()-started),
            'deterministic_order':True,
            'native_threads':1,
            'authority':'_build_bcp_seeded_ias_meshes_serial',
        }
    except Exception:
        pass
    log(
        f"IAS BCP family parallel initialization: families={len(cp_items)} workers={telemetry.get('workers',1)} "
        f"enabled={telemetry.get('enabled',False)} fallback={telemetry.get('fallback',False)} "
        f"wall={time.perf_counter()-started:.3f}s deterministic_order=True native_threads=1",
        'QTAIM'
    )
    return meshes,bpts,bpairs,blo,bhi


def _qtaim_ias_rcp_bcp_guidance(cps, bcp, u, v, w):
    """Build deterministic RCP->BCP geometric guidance; never a basin authority."""
    pair=tuple(map(int,getattr(bcp,"atoms",()) or ()))
    if len(pair)!=2:
        return {"schema":"qtaim-ias-rcp-bcp-guidance-v1","rcp_conditioned":False,
                "ring_edge":False,"pair":list(pair),"associated_rcps":[],"guidance_angles":[]}
    lo,hi=sorted(pair)
    graph={}
    for cp in cps or []:
        if str(getattr(cp,"cp_type",""))!="BCP":
            continue
        ap=tuple(map(int,getattr(cp,"atoms",()) or ()))
        if len(ap)!=2:
            continue
        a,z=sorted(ap)
        graph.setdefault(a,set()).add(z); graph.setdefault(z,set()).add(a)
    ring_edge=False
    if lo in graph and hi in graph:
        stack=[lo]; seen={lo}
        while stack:
            cur=stack.pop()
            for nxt in sorted(graph.get(cur,set())):
                if (cur==lo and nxt==hi):
                    continue
                if nxt==hi:
                    ring_edge=True; stack=[]; break
                if nxt not in seen:
                    seen.add(nxt); stack.append(nxt)
    u=np.asarray(u,float); v=np.asarray(v,float); w=np.asarray(w,float)
    u/=max(float(np.linalg.norm(u)),1e-30)
    v/=max(float(np.linalg.norm(v)),1e-30)
    w/=max(float(np.linalg.norm(w)),1e-30)
    bpos=np.asarray(getattr(bcp,"position",[0.0,0.0,0.0]),float)
    items=[]
    for ridx,rcp in enumerate(cps or []):
        if str(getattr(rcp,"cp_type",""))!="RCP":
            continue
        d=np.asarray(getattr(rcp,"position",[0.0,0.0,0.0]),float)-bpos
        dist=float(np.linalg.norm(d))
        if not np.isfinite(dist) or dist<=1e-14:
            continue
        normal=float(np.dot(d,w))
        tang=d-normal*w
        tn=float(np.linalg.norm(tang))
        if tn<=1e-14:
            angle=None
            residual=dist
        else:
            angle=float(np.arctan2(float(np.dot(tang,v)),float(np.dot(tang,u)))%(2.0*np.pi))
            residual=abs(normal)
        items.append({
            "rcp_index":int(ridx),
            "position":[float(x) for x in np.asarray(getattr(rcp,"position",[0.0,0.0,0.0]),float)],
            "distance":dist,
            "plane_residual":float(residual),
            "plane_residual_ratio":float(residual/max(dist,1e-30)),
            "angle":angle,
        })
    items.sort(key=lambda x:(float(x["distance"]),int(x["rcp_index"])))
    return {
        "schema":"qtaim-ias-rcp-bcp-guidance-v1",
        "rcp_conditioned":bool(ring_edge and items),
        "ring_edge":bool(ring_edge),
        "pair":[int(lo),int(hi)],
        "associated_rcps":items,
        "guidance_angles":[float(x["angle"]) for x in items if x.get("angle") is not None],
        "authority":"GEOMETRIC_GUIDANCE_ONLY",
    }


def _qtaim_ias_rcp_special_guidance_records(rcp_guidance, ntheta):
    """Return the four observed RCP-local records with explicit physical/duplicate roles.

    The supplied AIMAll benzene ``.iasviz`` shows four records around the RCP azimuth:
    left flank, periodic-center duplicate, center, and right flank. The duplicate is not
    an independent physical trajectory; the left/center/right records are the three unique
    seam-closure trajectories used by the production geometry when this narrow RCP contract
    is available.
    """
    if not isinstance(rcp_guidance,dict) or not bool(rcp_guidance.get("rcp_conditioned",False)):
        return []
    n=max(8,int(ntheta))
    delta=np.pi/float(n)
    out=[]
    for item in (rcp_guidance.get("associated_rcps") or []):
        theta=item.get("angle")
        if theta is None:
            continue
        try:
            theta=float(theta)%(2.0*np.pi)
        except Exception:
            continue
        base={
            "rcp_index":int(item.get("rcp_index",-1)),
            "center_angle":theta,
            "half_seed_spacing":float(delta),
            "authority":"GEOMETRIC_GUIDANCE_ONLY",
        }
        # Match the observable AIMAll record ordering: left flank, periodic-center
        # duplicate at 2pi, center at 0, then right flank.
        for label,raw in (
            ("RCP_GUIDANCE_LEFT",theta-delta),
            ("RCP_GUIDANCE_PERIODIC_CENTER_DUPLICATE",theta+2.0*np.pi),
            ("RCP_GUIDANCE_CENTER",theta),
            ("RCP_GUIDANCE_RIGHT",theta+delta),
        ):
            rec=dict(base)
            rec["record_type"]=label
            rec["launch_angle"]=float(raw%(2.0*np.pi))
            rec["triangulate"]=False
            rec["counts_as_inserted_trajectory"]=False
            rec["periodic_duplicate"]=bool(label.endswith("DUPLICATE"))
            out.append(rec)
    return out

def _qtaim_ias_trace_rcp_special_geometry(
    field, rcp_special_guidance, center, u, v, args, envelope, step, maxsteps,
    target_radius=None, target_nuclei=None, rcp_lookup=None,
):
    """Trace the four observed RCP-local Proaim records as real gradient-path geometry.

    The supplied benzene AIMAll ``.iasviz`` contains four additional records around the
    RCP seam on every RCP-bearing interatomic surface.  They are not part of the conforming
    triangle fan, but they are real paths: two seam-flank paths and two periodic-center
    duplicates.  This routine reproduces that *observable auxiliary geometry* without
    promoting it to basin ownership or adding triangles.

    The path tracer is exactly the existing IAS geometric RK2 engine used by the authoritative
    BCP family.  Failed lanes use the existing scalar reference tracer.  No density, CP,
    ownership, quadrature, or ray-intersection rule is changed.
    """
    if not isinstance(rcp_special_guidance,(list,tuple)) or not rcp_special_guidance:
        return [], {"status":"NOT_REQUESTED","requested":0,"returned":0}

    starts=[]
    for rec in rcp_special_guidance:
        try:
            th=float(rec.get("launch_angle"))
        except Exception:
            continue
        # The helper reconstructs the exact start from the same R0 used by the normal
        # BCP seed family; no new physical launch radius is introduced.
        starts.append(np.asarray(center,float)+_qtaim_ias_rcp_special_geometry_r0(args)*(
            np.cos(th)*np.asarray(u,float)+np.sin(th)*np.asarray(v,float)
        ))

    if not starts:
        return [], {"status":"NO_VALID_REQUESTS","requested":0,"returned":0}
    starts=np.asarray(starts,float)
    paths,records=_ias_trace_paths_batch_outward(
        field,starts,args,float(envelope),float(step),int(maxsteps),
        target_radius=target_radius,target_nuclei=target_nuclei,
    )
    invalid=[]
    valid=[None]*len(starts)
    vrec=[None]*len(starts)
    for i,(pp,rr) in enumerate(zip(paths,records)):
        arr=np.asarray(pp,float)
        if arr.ndim==2 and arr.shape[1]==3 and len(arr)>=2 and np.all(np.isfinite(arr)):
            valid[i]=arr
            vrec[i]=dict(rr) if isinstance(rr,dict) else {"path_index":int(i+1)}
        else:
            invalid.append(i)
    if invalid:
        retry_starts=starts[np.asarray(invalid,np.int32)]
        retry_paths,retry_records=_ias_trace_paths_scalar_reference(
            field,retry_starts,args,float(envelope),float(step),int(maxsteps),
            target_radius=target_radius,target_nuclei=target_nuclei,
        )
        for j,idx in enumerate(invalid):
            if j<len(retry_paths):
                arr=np.asarray(retry_paths[j],float)
                if arr.ndim==2 and arr.shape[1]==3 and len(arr)>=2 and np.all(np.isfinite(arr)):
                    valid[idx]=arr
                    vrec[idx]=dict(retry_records[j]) if j<len(retry_records) and isinstance(retry_records[j],dict) else {"path_index":int(idx+1)}
    unresolved=[i for i,x in enumerate(valid) if x is None]
    if unresolved:
        raise RuntimeError(
            "AIMAll-observable RCP special path geometry unresolved: "
            f"lanes={unresolved} requested={len(starts)}"
        )

    out=[]
    proximity=[]
    for i,(guidance,path,rec) in enumerate(zip(rcp_special_guidance,valid,vrec)):
        pp=np.asarray(path,float)
        rcid=int(guidance.get("rcp_index",-1))
        rcp_pos=None
        if isinstance(rcp_lookup,dict) and rcid in rcp_lookup:
            rcp_pos=np.asarray(rcp_lookup[rcid],float)
        if rcp_pos is None or rcp_pos.shape!=(3,) or not np.all(np.isfinite(rcp_pos)):
            dmin=float("nan"); imin=-1; pclose=None
        else:
            dd=np.linalg.norm(pp-rcp_pos[None,:],axis=1)
            imin=int(np.argmin(dd)); dmin=float(dd[imin]); pclose=pp[imin]
        ds=np.linalg.norm(np.diff(pp,axis=0),axis=1)
        arc=float(np.sum(ds)) if len(ds) else 0.0
        item={
            "record_type":str(guidance.get("record_type","RCP_GUIDANCE")),
            "rcp_index":rcid,
            "launch_angle":float(guidance.get("launch_angle",float("nan"))),
            "center_angle":float(guidance.get("center_angle",float("nan"))),
            "half_seed_spacing":float(guidance.get("half_seed_spacing",float("nan"))),
            "periodic_duplicate":bool(guidance.get("periodic_duplicate",False)),
            "triangulate":False,
            "counts_as_inserted_trajectory":False,
            "path_points":int(len(pp)),
            "arc":arc,
            "termination":str((rec or {}).get("termination","UNKNOWN")),
            "endpoint_xyz":pp[-1].tolist(),
            "endpoint_rho":float((rec or {}).get("rho_end",(rec or {}).get("rho_last",float("nan")))),
            "closest_rcp_distance":dmin,
            "closest_rcp_index":imin,
            "closest_rcp_point":None if pclose is None else np.asarray(pclose,float).tolist(),
            "geometry_status":"PASS" if np.isfinite(dmin) else "NO_RCP_LOOKUP",
            # Keep the actual auxiliary path so the state/cache can be independently
            # audited. It is intentionally never fed into the triangle connectivity.
            "path":pp.tolist(),
        }
        out.append(item)
        if np.isfinite(dmin): proximity.append(dmin)

    min_d=min(proximity) if proximity else float("nan")
    summary={
        "status":"PASS" if len(out)==len(starts) else "FAIL",
        "requested":int(len(starts)),
        "returned":int(len(out)),
        "closest_rcp_distance_min":float(min_d) if np.isfinite(min_d) else None,
        "closest_rcp_distance_max":float(max(proximity)) if proximity else None,
        "actual_geometry_nontriangulated":True,
        "authority":"AUXILIARY_RCP_LOCAL_GEOMETRY_ONLY",
    }
    return out,summary


def _qtaim_ias_rcp_unique_special_paths(rcp_special_guidance, rcp_special_geometry):
    """Select the three unique AIMAll-observable RCP seam trajectories for physical geometry."""
    guidance=list(rcp_special_guidance or [])
    geometry=list(rcp_special_geometry or [])
    if len(guidance)!=len(geometry):
        return [], {"status":"CARDINALITY_MISMATCH","guidance":len(guidance),"geometry":len(geometry)}
    wanted=("RCP_GUIDANCE_LEFT","RCP_GUIDANCE_CENTER","RCP_GUIDANCE_RIGHT")
    by_label={}
    missing=[]
    for g,z in zip(guidance,geometry):
        label=str(g.get("record_type") or "")
        if label not in wanted:
            continue
        arr=np.asarray(z.get("path",[]),float) if isinstance(z,dict) else np.empty((0,3),float)
        if arr.ndim!=2 or arr.shape[1]!=3 or len(arr)<2 or not np.all(np.isfinite(arr)):
            missing.append(label)
            continue
        if label not in by_label:
            by_label[label]={
                "record_type":label,
                "launch_angle":float(g.get("launch_angle",float("nan"))),
                "center_angle":float(g.get("center_angle",float("nan"))),
                "half_seed_spacing":float(g.get("half_seed_spacing",float("nan"))),
                "path":arr,
                "geometry_record":dict(z),
                "triangulate":False,
                "counts_as_inserted_trajectory":False,
                "physical_unique":False,
                "bookkeeping_unique":True,
            }
    out=[by_label[x] for x in wanted if x in by_label]
    status="PASS" if len(out)==3 and not missing else "INCOMPLETE"
    return out,{
        "status":status,
        "unique_count":int(len(out)),
        "missing":sorted(set(missing)),
        "duplicate_count":int(max(0,len(guidance)-len(out))),
        "unique_labels":[x.get("record_type") for x in out],
    }


def _qtaim_ias_rcp_special_geometry_r0(args):
    """Return the exact BCP launch radius used by the AIMAll-observable seed family."""
    fidelity=bool(getattr(args,'qtaim_aimall_observable_fidelity',True))
    return float(min(
        max(2.5e-3,float(getattr(args,'ias_bcp_ring_radius',0.0025) if fidelity else getattr(args,'ias_bcp_ring_radius',0.05))),
        0.25*float(getattr(args,'ias_target_spacing',0.35))
    ))


def _qtaim_ias_path_family_forensics(paths, center, launch_angles=None, rcp_conditioned=False):
    """Cheap path-family diagnostic separating local shape difficulty from seam-like endpoint gaps.

    This is diagnostic telemetry only.  It does not alter path acceptance, basin assignment,
    the 0.30 observable, or the adaptive insertion budget.
    """
    valid=[]
    lengths=[]
    endpoints=[]
    starts=[]
    for i,p in enumerate(paths or []):
        arr=np.asarray(p,float)
        if arr.ndim!=2 or arr.shape[0]<2 or arr.shape[1]!=3 or not np.all(np.isfinite(arr)):
            continue
        d=np.linalg.norm(arr[1:]-arr[:-1],axis=1)
        if not np.all(np.isfinite(d)):
            continue
        valid.append(arr); lengths.append(float(np.sum(d))); endpoints.append(arr[-1]); starts.append(arr[0])
    out={
        "schema":"qtaim-ias-path-family-forensics-v1",
        "path_count":int(len(valid)),
        "valid_path_count":int(len(valid)),
        "rcp_conditioned":bool(rcp_conditioned),
        "diagnostic_only":True,
    }
    if not valid:
        out["status"]="NO_VALID_PATHS"
        return out
    L=np.asarray(lengths,float)
    E=np.asarray(endpoints,float)
    endpoint_gap=np.linalg.norm(E-np.roll(E,-1,axis=0),axis=1) if len(E)>=2 else np.empty(0)
    finite_gap=endpoint_gap[np.isfinite(endpoint_gap)&(endpoint_gap>0)]
    gap_stats={}
    if len(finite_gap):
        sf=np.sort(finite_gap)
        med=float(np.median(finite_gap))
        max_gap_idx=int(np.argmax(endpoint_gap))
        gap_stats={
            "count":int(len(finite_gap)),
            "max":float(np.max(finite_gap)),
            "p95":float(np.percentile(finite_gap,95)),
            "median":med,
            "second_max":float(sf[-2]) if len(sf)>=2 else float(sf[-1]),
            "max_over_median":float(np.max(finite_gap)/max(med,1e-12)),
            "large_gap_count":int(np.count_nonzero(finite_gap>4.0*max(med,1e-12))),
            "max_path_index":int(max_gap_idx),
            "max_next_path_index":int((max_gap_idx+1)%len(valid)),
            "max_gap_endpoint_pair":[endpoints[max_gap_idx].tolist(),endpoints[(max_gap_idx+1)%len(valid)].tolist()],
        }
    dL=np.abs(np.roll(L,-1)-L) if len(L)>=2 else np.empty(0)
    finite_dL=dL[np.isfinite(dL)] if len(dL) else np.empty(0)
    out["path_length"]={
        "min":float(np.min(L)),"median":float(np.median(L)),
        "p95":float(np.percentile(L,95)),"max":float(np.max(L)),
        "jump_max":float(np.max(finite_dL)) if len(finite_dL) else None,
        "jump_p95":float(np.percentile(finite_dL,95)) if len(finite_dL) else None,
    }
    out["endpoint_gap"]=gap_stats
    # Endpoint outlier is a suspect flag only; it is never the physical 0.30 gate.
    suspects=[]
    if gap_stats.get("max_over_median",0.0)>20.0 and bool(rcp_conditioned):
        suspects.append("RCP_SEAM_LIKE_ENDPOINT_GAP")
    if np.min(L) <= 1e-12:
        suspects.append("NEAR_ZERO_PATH_LENGTH")
    out["suspects"]=suspects
    out["status"]="PASS"
    return out


def _qtaim_rcp_adaptive_endpoint_gap_metric(terminals, launch_angles, rcp_guidance=None, exclusion_cells=1.5):
    """Measure adaptive progress only on the RCP intervals eligible for insertion.

    RCP seam neighborhoods are intentionally excluded by the insertion controller. The
    progress metric must use the same domain; otherwise one physical seam can dominate the
    cyclic endpoint-gap maximum and force pointless refinement rounds.
    """
    E=np.asarray(terminals,float)
    A=np.asarray(launch_angles,float).reshape(-1)
    n=min(len(E),len(A))
    if n<2:
        return 0.0,{"count":0,"excluded":0,"max":0.0,"all_intervals_excluded":False}
    E=E[:n]; A=np.mod(A[:n],2.0*np.pi)
    order=np.argsort(A,kind="mergesort")
    A=A[order]; E=E[order]
    gaps=np.linalg.norm(E-np.roll(E,-1,axis=0),axis=1)
    mids=(A+0.5*((np.roll(A,-1)-A)%(2.0*np.pi)))%(2.0*np.pi)
    gids=[]
    if isinstance(rcp_guidance,dict):
        for x in (rcp_guidance.get("guidance_angles") or []):
            try:
                xx=float(x)%(2.0*np.pi)
                if np.isfinite(xx): gids.append(xx)
            except Exception:
                pass
    excluded=np.zeros(n,dtype=bool)
    if gids:
        sigma=max(1.0,float(exclusion_cells))*2.0*np.pi/max(n,1)
        for i,mid in enumerate(mids):
            excluded[i]=any(abs(((float(mid)-g+np.pi)%(2.0*np.pi))-np.pi)<=sigma for g in gids)
    finite=np.isfinite(gaps)&(~excluded)
    vals=gaps[finite]
    if not len(vals):
        return 0.0,{"count":0,"excluded":int(np.count_nonzero(excluded)),"max":0.0,"all_intervals_excluded":True,
                      "max_ordered_index":None,"max_original_index_pair":None,"max_interval_angles":None}
    eligible_idx=np.flatnonzero(finite)
    local=int(np.argmax(gaps[finite]))
    k=int(eligible_idx[local]); j=(k+1)%n
    return float(gaps[k]),{
        "count":int(len(vals)),"excluded":int(np.count_nonzero(excluded)),"max":float(gaps[k]),
        "p95":float(np.percentile(vals,95)),"median":float(np.median(vals)),"all_intervals_excluded":False,
        "max_ordered_index":int(k),
        "max_original_index_pair":[int(order[k]),int(order[j])],
        "max_interval_angles":[float(A[k]),float(A[j])],
    }


def _qtaim_close_coincident_seam_ribbon(V, T, ntheta, nlev, periodic_closed, cut_edge_index, tol=1.0e-3):
    """re-close the RCP seam cut where its two lanes still coincide.

    The seam cut removes one angular edge column for ALL levels, but the two seam
    lanes (BCP->RCP separatrix, then +/-e3) coincide up to the RCP.  Cutting there
    left a slit through which a ray aimed exactly at the RCP (a symmetry direction
    that equal-weight grids can contain) saw no IAS crossing and integrated the whole
    ring centre into one carbon (+0.011 e in cyclopropane).  Quads of the cut column
    whose two lanes are within ``tol`` at both levels are restored; beyond the RCP
    the lanes separate and the column stays open."""
    V=np.asarray(V,float); T=np.asarray(T,np.int32)
    n=int(ntheta); L=int(nlev)
    if periodic_closed or cut_edge_index is None or n<3 or L<2 or len(V)<1+n*L:
        return T,0
    add=[]
    for j in sorted(_qtaim_cut_index_set(cut_edge_index,n)):
        j1=(j+1)%n
        if float(np.linalg.norm(V[1+j]-V[1+j1]))<=tol:
            add.append((0,1+j1,1+j))
        for lev in range(L-1):
            a=1+lev*n+j; b=1+lev*n+j1; c=1+(lev+1)*n+j1; d=1+(lev+1)*n+j
            if float(np.linalg.norm(V[a]-V[b]))<=tol and float(np.linalg.norm(V[d]-V[c]))<=tol:
                add.extend(((a,b,c),(a,c,d)))
            else:
                break
    if not add:
        return T,0
    return np.vstack([T,np.asarray(add,np.int32)]),len(add)
