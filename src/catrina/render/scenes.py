"""What each CATRINA quantity looks like in Blender: the surfaces of orbitals, densities, Laplacian, ELF, LOL
and NCI, and the streamlines and moving beads of the induced current density."""
from __future__ import annotations

import numpy as np

from catrina import render as R

BOHR_A = R.BOHR_A


def _surf(verts_faces, **mat):
    if verts_faces is None:
        return None
    v, f = verts_faces
    return {"verts": v, "faces": f, **mat}


def orbital_surfaces(V, origin, axes, signed=True, iso=None, frac=0.85):
    """Lobes of an orbital: +iso teal, -iso wine (ALEBRIJE), iso enclosing ``frac`` of |psi|^2 unless given;
    a spinor density |psi|^2 is one surface enclosing ``frac`` of it. Returns (surfaces, isovalue)."""
    V = np.asarray(V, float)
    if iso is None:
        iso = R.enclosed_isovalue(V, frac, density=not signed)
    out = []
    if signed:
        out.append(_surf(R.iso_mesh(V, origin, axes, iso), color=R.TEAL, roughness=0.2, metallic=0.5,
                         name="lobe_positive"))
        out.append(_surf(R.iso_mesh(V, origin, axes, -iso), color=R.WINE, roughness=0.2, metallic=0.5,
                         name="lobe_negative"))
    else:
        out.append(_surf(R.iso_mesh(V, origin, axes, iso), color=R.TEAL, roughness=0.2, metallic=0.5,
                         name="density"))
    return [s for s in out if s is not None], float(iso)


def property_surfaces(name, V, origin, axes, fields=None):
    """(surfaces, legend) of a volume property of catrina-field (keys as in its --props)."""
    V = np.asarray(V, float)
    fields = fields or {}
    n = str(name).lower()
    S, leg = [], []

    def add(level, legend, **mat):
        try:
            s = _surf(R.iso_mesh(V, origin, axes, level), **mat)
        except RuntimeError as exc:
            leg.append(f"{legend}: FAILED ({exc})")
            return
        if s is not None:
            S.append(s)
            leg.append(legend)
        else:
            leg.append(f"{legend}: no crossing in the box (field range {np.nanmin(V):.3g} .. {np.nanmax(V):.3g})")

    if n in ("rho", "density") or n.startswith("rho_"):
        add(0.25, "ρ = 0.25 au", color=R.TEAL, roughness=0.2, metallic=0.5, name="rho_025")
        add(0.05, "ρ = 0.05 au", color=R.TEAL, alpha=0.35, roughness=0.2, metallic=0.3, name="rho_005")
        add(0.002, "ρ = 0.002 au (van der Waals envelope)", color=R.GLASS, alpha=0.14, roughness=0.15, metallic=0.0,
            name="rho_0002")
    elif n in ("lap", "laplacian"):
        add(-0.5, "∇²ρ = −0.5 au (charge concentration)", color=R.TEAL, roughness=0.2, metallic=0.5, name="lap_neg")
        add(0.5, "∇²ρ = +0.5 au (depletion)", color=R.WINE, alpha=0.35, roughness=0.2, metallic=0.3, name="lap_pos")
    elif n == "elf":
        add(0.8, "ELF = 0.8", color=R.VIOLET, alpha=0.9, roughness=0.2, metallic=0.4, name="elf")
    elif n == "lol":
        add(0.6, "LOL = 0.6", color=R.VIOLET, alpha=0.9, roughness=0.2, metallic=0.4, name="lol")
    elif n in ("sl2rho", "nci") and "rdg" in fields:
        rdg = np.asarray(fields["rdg"], float)
        mask = np.abs(V) < 0.05
        vf = R.iso_mesh(rdg, origin, axes, 0.5, mask=mask)
        if vf is not None:
            cols = R.nci_colors(vf[0], origin, axes, V)
            S.append({"verts": vf[0], "faces": vf[1], "colors": cols, "roughness": 0.35, "metallic": 0.0,
                      "name": "nci"})
            leg.append("NCI: RDG = 0.5, colour sign(λ2)ρ ∈ [−0.05, 0.05] au (blue attractive, green vdW, red repulsive)")
    elif n == "rdg":
        add(0.5, "RDG = 0.5", color=R.TEAL, alpha=0.8, roughness=0.3, metallic=0.2, name="rdg")
    elif n.startswith("mo"):
        s, iso = orbital_surfaces(V, origin, axes, True)
        S += s
        leg.append(f"ψ = ±{iso:.3g} au (85 % of |ψ|²)")
    else:
        q = float(np.nanpercentile(np.abs(V), 99.5)) * 0.3 or 0.5 * float(np.nanmax(np.abs(V)))
        if np.nanmin(V) < 0 < np.nanmax(V):
            add(q, f"+{q:.3g}", color=R.TEAL, roughness=0.2, metallic=0.5, name="pos")
            add(-q, f"−{q:.3g}", color=R.WINE, roughness=0.2, metallic=0.5, name="neg")
        else:
            add(q, f"{q:.3g}", color=R.TEAL, roughness=0.2, metallic=0.5, name="iso")
    return S, "; ".join(leg)


def render_volumes(stem, origin, axes, fields, atoms_bohr, resolution="4k", samples=None, log=print,
                   background="white", names=None):
    """One Blender image per property of a catrina-field cube (stem_<prop>_blender.png). atoms: (symbol, xyz
    bohr). Returns the written paths."""
    from pathlib import Path
    from pyscf.data.elements import charge
    Z = [charge(s) for s, _ in atoms_bohr]
    X = np.array([x for _, x in atoms_bohr], float)
    mol = R.molecule_spec(Z, X)
    folder = Path(stem).parent
    job = R.Job(folder, resolution, samples=samples, background=background)
    legends = {}
    for name, V in fields.items():
        if names is not None and name not in names:
            continue
        if name == "rdg" and "sl2rho" in fields:
            continue                                        # drawn as the NCI surface of sl2rho
        S, leg = property_surfaces(name, V, origin, axes, fields)
        out = f"{stem}_{_safe(name)}_blender.png"
        job.scene(name, out, molecule=mol, surfaces=S)
        legends[name] = leg or "no isosurface in the box"
    files = job.run(log=log)
    return [files[k] for k in files], legends


def _safe(name):
    return "".join(ch if ch.isalnum() or ch in "-_+" else "_" for ch in str(name))


# ------------------------------------------------------------------------------------------------ currents
def _trilinear(F, idx):
    """F (n1,n2,n3,c) at fractional indices idx (m,3), clamped to the box."""
    sh = np.array(F.shape[:3])
    I = np.clip(idx, 0, sh - 1 - 1e-9)
    i0 = np.floor(I).astype(int)
    t = I - i0
    i1 = np.minimum(i0 + 1, sh - 1)
    out = 0.0
    for dx in (0, 1):
        wx = t[:, 0] if dx else 1 - t[:, 0]
        ix = i1[:, 0] if dx else i0[:, 0]
        for dy in (0, 1):
            wy = t[:, 1] if dy else 1 - t[:, 1]
            iy = i1[:, 1] if dy else i0[:, 1]
            for dz in (0, 1):
                wz = t[:, 2] if dz else 1 - t[:, 2]
                iz = i1[:, 2] if dz else i0[:, 2]
                out = out + (wx * wy * wz)[:, None] * F[ix, iy, iz]
    return out


STREAMLINE_DEFAULTS = {"n_seeds": 160, "step_bohr": 0.06, "max_len_bohr": 60.0, "rel_floor": 0.02, "seed": 7,
                       "integrator": "RK4 on the trilinear field, unit speed in index space"}


class _Lines(list):
    """A list of streamlines that also carries the parameters it was made with (for the JSON)."""
    params = None


def streamlines(origin, axes, Jg, field, atoms_bohr, n_seeds=160, step=0.06, max_len=60.0, rel_floor=0.02,
                seed=7):
    """Streamlines of the induced current (electric current, unit field) on a 3D grid (bohr).

    Seeds are drawn where |J| is large (probability proportional to |J| above rel_floor * max |J|); all of them
    are followed at once, both ways, with RK4 on the normalized direction until they leave the box, fall below
    the floor, or close on themselves; lines that run over cells already taken by another line are dropped.
    Every line gets its tropicity: diatropic when its magnetic moment m = 1/2 (r - c) x j . B is negative (the
    induced moment opposes B: clockwise seen from the tip of B). Returns a list of dicts {points (n,3) bohr,
    closed, tropicity +1 dia / -1 para, strength (mean |J|)}."""
    rng = np.random.default_rng(seed)
    Jg = -np.asarray(Jg, float)                              # electric current: charge -1
    ax = np.asarray(axes, float)
    org = np.asarray(origin, float)
    shape = np.array(Jg.shape[:3])
    mag = np.linalg.norm(Jg, axis=-1)
    jmax = float(mag.max()) or 1.0
    floor = rel_floor * jmax
    p = np.where(mag > floor, mag, 0.0).ravel()
    params = {"n_seeds": n_seeds, "step_bohr": step, "max_len_bohr": max_len, "rel_floor": rel_floor,
              "seed": seed, "integrator": STREAMLINE_DEFAULTS["integrator"], "max_abs_j": jmax}
    if p.sum() <= 0:
        out = _Lines()
        out.params = params
        return out
    ns = min(n_seeds * 4, int((p > 0).sum()))
    cells = rng.choice(p.size, size=ns, replace=False, p=p / p.sum())
    S0 = np.stack(np.unravel_index(cells, tuple(shape)), 1).astype(float) + rng.uniform(-0.45, 0.45, (ns, 3))
    S0 = np.clip(S0, 0, shape - 1)
    # r = origin + idx @ ax (rows of ax are the grid steps), so d idx = d r @ inv(ax): the current in index units
    # (for a skewed or rotated grid inv(ax) and inv(ax).T differ; test_render_blender checks a rotated grid)
    D = Jg @ np.linalg.inv(ax)
    hb = step / float(np.mean(np.linalg.norm(ax, axis=1)))
    nmax = int(max_len / step)
    Bn = np.asarray(field, float) / np.linalg.norm(field)
    X = np.array([x for _, x in atoms_bohr], float)

    def vel(I):
        d = _trilinear(D, I)
        return d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-300)

    def follow(sgn):
        I = S0.copy()
        alive = np.ones(ns, bool)
        closed = np.zeros(ns, bool)
        track = [I.copy()]
        nlen = np.ones(ns, int)
        for it in range(nmax):
            a = np.nonzero(alive)[0]
            if not len(a):
                break
            Ia = I[a]
            k1 = vel(Ia)
            k2 = vel(Ia + 0.5 * hb * sgn * k1)
            k3 = vel(Ia + 0.5 * hb * sgn * k2)
            k4 = vel(Ia + hb * sgn * k3)
            In = Ia + hb * sgn * (k1 + 2 * k2 + 2 * k3 + k4) / 6
            m = np.linalg.norm(_trilinear(Jg, In), axis=1)
            out = np.any(In < 0, 1) | np.any(In > shape - 1, 1) | (m < floor)
            I[a] = In
            back = (it > 60) & (np.linalg.norm(In - S0[a], axis=1) < 1.2 * hb)
            closed[a[back & ~out]] = True
            nlen[a[~out]] += 1
            alive[a[out | back]] = False
            track.append(I.copy())
        T = np.stack(track, 1)                                # (ns, steps, 3)
        return T, nlen, closed

    Tf, nf, cf = follow(1.0)
    Tb, nb, _cb = follow(-1.0)
    order = np.argsort(-mag.ravel()[cells])                   # strongest seeds first
    taken = np.zeros(tuple(shape), bool)
    lines = _Lines()
    lines.params = params
    for i in order:
        if cf[i]:
            idx = Tf[i, :nf[i]]
        else:
            idx = np.vstack([Tb[i, :nb[i]][::-1], Tf[i, 1:nf[i]]])
        if len(idx) < 12:
            continue
        ci = np.clip(np.rint(idx).astype(int), 0, shape - 1)
        if taken[ci[:, 0], ci[:, 1], ci[:, 2]].mean() > 0.3:
            continue
        taken[ci[:, 0], ci[:, 1], ci[:, 2]] = True
        P = org[None] + idx @ ax
        Jl = _trilinear(Jg, idx)
        cen = P.mean(0) if cf[i] else X[np.argmin(np.linalg.norm(X - P.mean(0), axis=1))]
        mm = 0.5 * np.mean(np.cross(P - cen, Jl) @ Bn)
        lines.append({"points": P, "closed": bool(cf[i]), "tropicity": -1 if mm > 0 else 1,
                      "strength": float(np.mean(np.linalg.norm(Jl, axis=1)))})
        if len(lines) >= n_seeds:
            break
    return lines


def _cone(base, axis, length, radius, n=32):
    """(verts, faces) of a closed cone from base along axis (A)."""
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    t = np.array([1.0, 0, 0]) if abs(a[0]) < 0.9 else np.array([0, 1.0, 0])
    u = np.cross(a, t); u /= np.linalg.norm(u)
    v = np.cross(a, u)
    ang = 2 * np.pi * np.arange(n) / n
    ring = base + radius * (np.cos(ang)[:, None] * u + np.sin(ang)[:, None] * v)
    V = np.vstack([ring, base + length * a, base])
    tip, cen = n, n + 1
    F = [(i, (i + 1) % n, tip) for i in range(n)] + [((i + 1) % n, i, cen) for i in range(n)]
    return V.astype(np.float32), np.array(F, np.int32)


def _resample(P, closed, ds):
    seg = np.linalg.norm(np.diff(np.vstack([P, P[:1]]) if closed else P, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    L = s[-1]
    if L <= 0:
        return P, s
    Q = np.vstack([P, P[:1]]) if closed else P
    t = np.arange(0, L, ds)
    return np.stack([np.interp(t, s, Q[:, k]) for k in range(3)], 1), L


def current_film(stem, origin, axes, Jg, field, atoms_bohr, rho=None, rho_axes=None, rho_origin=None,
                 frames=144, fps=24, resolution="fhd", samples=16, still_resolution="4k", still_samples=None,
                 log=print, caption="", lines=None, beads_per_line=3, degrees=360.0, film_off=False, envelope=False, background="white"):
    """Blender still (4K) and film (Full HD MP4) of the induced current: streamline tubes coloured by tropicity
    (blue diatropic, red paratropic), beads that flow along them at a speed that follows |J|, the molecule, a
    faint rho = 0.002 envelope and the camera going round. Returns {'still', 'film', 'lines', ...}."""
    from pathlib import Path
    from pyscf.data.elements import charge
    Z = [charge(s) for s, _ in atoms_bohr]
    X = np.array([x for _, x in atoms_bohr], float)
    mol = R.molecule_spec(Z, X)
    if lines is None:
        lines = streamlines(origin, axes, Jg, field, atoms_bohr)
    if not lines:
        log("current film: no streamline above the floor (zero current?)")
        return {}
    smax = max(l["strength"] for l in lines)
    curves = []
    for trop, col, nm in ((1, R.DIATROPIC, "diatropic"), (-1, R.PARATROPIC, "paratropic")):
        sel = [l for l in lines if l["tropicity"] == trop]
        if sel:
            curves.append({"lines": [l["points"] * BOHR_A for l in sel], "closed": [l["closed"] for l in sel],
                           "radius": 0.012, "color": col, "roughness": 0.35, "metallic": 0.0,
                           "emission": col, "emission_strength": 0.35, "name": nm})
    env = []
    if rho is not None and envelope:
        vf = R.iso_mesh(rho, rho_origin if rho_origin is not None else origin,
                        rho_axes if rho_axes is not None else axes, 0.002)
        if vf is not None:
            env.append({"verts": vf[0], "faces": vf[1], "color": R.GLASS, "alpha": 0.12, "roughness": 0.15,
                        "metallic": 0.0, "name": "rho_envelope"})
    # field arrow: a short thick line from the molecule centre along B
    c = X.mean(0) * BOHR_A
    ext = float(np.ptp(X * BOHR_A, axis=0).max()) * 0.5 + 2.0
    Bn = np.asarray(field, float) / np.linalg.norm(field)
    arrow = {"lines": [np.array([c - Bn * ext, c + Bn * (ext - 0.35)])], "closed": [False], "radius": 0.018,
             "color": (0.12, 0.12, 0.12), "roughness": 0.4, "metallic": 0.2, "name": "field_axis"}
    env.append(dict(zip(("verts", "faces"), _cone(c + Bn * (ext - 0.4), Bn, 0.42, 0.09)),
                    color=(0.12, 0.12, 0.12), roughness=0.4, metallic=0.2, name="field_tip"))
    folder = Path(stem).parent
    out = {"lines": len(lines),
           # a per-line estimate (sign of 1/2 <(r - c) x j> . B along the sampled line, c the loop centre or the
           # nearest nucleus); it is a picture of the streamlines drawn, not an integrated ring-current strength
           "linewise_tropicity_estimate": {
               "diatropic": sum(l["tropicity"] == 1 for l in lines),
               "paratropic": sum(l["tropicity"] == -1 for l in lines),
               "definition": "sign of m = 1/2 <(r - c) x j> . B per streamline (m < 0: diatropic); c = centroid of "
                             "a closed line or the nearest nucleus of an open one",
               "streamline_parameters": dict(getattr(lines, "params", {}) or STREAMLINE_DEFAULTS)},
           "diatropic": sum(l["tropicity"] == 1 for l in lines),
           "paratropic": sum(l["tropicity"] == -1 for l in lines)}
    frame_pts = np.vstack([l["points"] for l in lines]) * BOHR_A
    frame_pts = np.vstack([frame_pts, np.array([a[1:] for a in mol["atoms"]])])
    still = R.Job(folder, still_resolution, samples=still_samples, background=background)
    still.scene("current_still", f"{stem}_current_blender.png", molecule=mol, surfaces=env,
                curves=curves + [arrow], frame_points=frame_pts)
    if film_off or frames <= 0:
        got = still.run(log=log)
        out["still"] = got.get("current_still")
        return out
    # beads: positions frame by frame, a speed proportional to the mean current of the line
    ds = 0.02
    paths = []
    for l in lines:
        Q, L = _resample(l["points"] * BOHR_A, l["closed"], ds)
        if len(Q) < 4:
            continue
        paths.append((Q, l))
    nb = max(1, int(beads_per_line))
    trail = 3
    pos = {1: [], -1: []}
    rng = np.random.default_rng(3)
    for Q, l in paths:
        n = len(Q)
        v = (0.25 + 0.75 * l["strength"] / smax) * n / max(frames, 1) * 0.9   # ~0.9 laps per film at full speed
        ph = rng.uniform(0, n, nb)
        for b in range(nb):
            seq = []
            for f in range(frames):
                beads = []
                for t in range(trail):
                    k = ph[b] + v * f - t * 0.012 * n * (0.3 + 0.7 * l["strength"] / smax)
                    k = k % n if l["closed"] else min(max(k % n, 0), n - 1)
                    beads.append(Q[int(k)])
                seq.append(beads)
            pos[l["tropicity"]].append(np.array(seq))           # (frames, trail, 3)
    parts = []
    for trop, col in ((1, R.DIATROPIC), (-1, R.PARATROPIC)):
        if not pos[trop]:
            continue
        A = np.stack(pos[trop], 1)                              # (frames, beads, trail, 3)
        for t in range(trail):
            parts.append({"positions": A[:, :, t, :], "radius": 0.05 * (1.0 - 0.28 * t), "color": col,
                          "emission": col, "emission_strength": 1.6 - 0.4 * t, "roughness": 0.3, "metallic": 0.0})
    film = R.Job(folder, resolution, samples=samples, background=background)
    film.scene("current_film", f"{stem}_current_film.mp4", molecule=mol, surfaces=env, curves=curves + [arrow],
               particles=parts, frame_points=frame_pts,
               film={"frames": frames, "fps": fps, "caption": caption, "degrees": degrees})
    got = still.run(log=log)
    out["still"] = got.get("current_still")
    got = film.run(log=log)
    out["film"] = got.get("current_film")
    return out
