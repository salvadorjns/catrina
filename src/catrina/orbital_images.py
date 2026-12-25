"""Images of the frontier orbitals of a catrina-scf state: HOMO-k ... HOMO, LUMO ... LUMO+k, on a plane and as
isosurfaces (catrina-scf --orbital-images K).

Every Hamiltonian is drawn in the common four-component layout of CATRINA (the picture change of X2C/DKH
included, as in the bond analysis):
    rhf/rks (and scalar-relativistic)   the orbital psi itself (signed: two colours, nodes)
    uhf/uks                             alpha and beta orbitals separately, signed
    ghf/gks, dhf/dks (spinors)          the orbital density |psi|^2 summed over the components (a spinor has
                                        no single sign); the share of the beta and the small components is
                                        written in the title
Files: <outdir>/<name>_<method>_orbitals/<label>_plane.png, <label>_3d.png and orbitals.json (energies,
occupations, which orbital each label is).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

BOHR_A = 0.529177210903


def _channels(mol, ctx, args):
    """[(name, C4 (4n x m, all orbitals), occ, eps, signed)] of the state."""
    import scipy.linalg
    from catrina.electronic_state import overlap4
    from catrina.scf_native import decoupling_spin_orbital
    n = mol.nao_nr()
    d = ctx.get("dirac")
    if d is not None:
        from pyscf.symm import sph
        ca, cb = sph.sph2spinor_coeff(mol)
        U = np.vstack([ca, cb]).astype(complex)
        T = scipy.linalg.block_diag(U, U)
        nneg = int(d.n_negative_energy)
        C = T @ np.asarray(d.mo_coeff)[:, nneg:]
        eps = np.asarray(d.mo_energy)[nneg:]
        occ = np.zeros(C.shape[1])
        occ[:int(mol.nelectron)] = 1.0
        return [("", C, occ, eps, False)]
    r = ctx["result"]
    s = ctx.get("scf")
    kind = getattr(s, "kind", None) or {"rhf": "r", "rks": "r", "uhf": "u", "uks": "u"}.get(args.method, "g")
    W = decoupling_spin_orbital(mol, args.hamiltonian, ctx.get("nuclear_model"))
    S4 = overlap4(mol)

    def to4(Cso):
        C4 = np.vstack([Cso, np.zeros_like(Cso)]) if W is None else np.vstack([W[1] @ Cso, W[0] @ W[1] @ Cso])
        nrm = np.real(np.einsum("pk,pq,qk->k", C4.conj(), S4, C4, optimize=True))
        return C4 / np.sqrt(np.maximum(nrm, 1e-300))

    C, occ, eps = np.asarray(r.mo_coeff), np.asarray(r.mo_occ, float), np.asarray(r.mo_energy)
    if kind == "r":
        Cso = np.vstack([C, np.zeros_like(C)]).astype(complex)
        return [("", to4(Cso), occ, eps, True)]
    if kind == "u":
        out = []
        for sp, lab in ((0, "alpha"), (1, "beta")):
            Cx = C[sp]
            Cso = np.zeros((2 * n, Cx.shape[1]), complex)
            Cso[sp * n:(sp + 1) * n] = Cx
            out.append((lab, to4(Cso), occ[sp], eps[sp], True))
        return out
    return [("", to4(C.astype(complex)), occ, eps, False)]


def _labels(occ, k):
    occd = np.nonzero(occ > 1e-8)[0]
    if not len(occd):
        return []
    homo = int(occd.max())
    out = []
    for j in range(k, -1, -1):
        if homo - j >= 0:
            out.append(("HOMO" + (f"-{j}" if j else ""), homo - j))
    for j in range(0, k + 1):
        if homo + 1 + j < len(occ):
            out.append(("LUMO" + (f"+{j}" if j else ""), homo + 1 + j))
    return out


def _values(mol, C4, P, signed):
    """(p, k): psi (signed: the large alpha component, real) or the density |psi|^2 of the columns of C4."""
    from catrina.bonding import orbital_values
    v = orbital_values(mol, C4, P)[0]
    if signed:
        comp = np.argmax(np.sum(np.abs(v) ** 2, axis=0), axis=0)        # the component that carries each orbital
        out = np.empty((v.shape[0], v.shape[2]))
        for k in range(v.shape[2]):
            x = v[:, comp[k], k]
            ph = x[np.argmax(np.abs(x))]
            out[:, k] = np.real(x * (np.conj(ph) / abs(ph) if abs(ph) > 0 else 1.0))
        return out
    return np.sum(np.abs(v) ** 2, axis=1)


def write(mol, ctx, args, outdir, stem, k=5, plane="", points=121, cube_points=56, log=print):
    """Frontier-orbital images and orbitals.json; returns the summary dict."""
    import matplotlib
    matplotlib.use("Agg", force=False)
    from matplotlib import colors as mcolors
    from matplotlib.figure import Figure
    from catrina.currents import plane_frame
    from catrina import field_images as FI
    folder = Path(outdir) / f"{stem}_orbitals"
    folder.mkdir(parents=True, exist_ok=True)
    o, e1, e2, nrm = plane_frame(mol, plane)
    X = mol.atom_coords() - o
    size = max(np.abs(X @ e1).max(), np.abs(X @ e2).max()) * BOHR_A + 2.5
    u = np.linspace(-size, size, points) / BOHR_A
    U, V = np.meshgrid(u, u, indexing="xy")
    P = o[None] + U.reshape(-1)[:, None] * e1 + V.reshape(-1)[:, None] * e2
    lo, hi = mol.atom_coords().min(0) - 3.5, mol.atom_coords().max(0) + 3.5
    g = [np.linspace(lo[i], hi[i], cube_points) for i in range(3)]
    G = np.stack(np.meshgrid(*g, indexing="ij"), -1).reshape(-1, 3)
    step = np.diag([(hi[i] - lo[i]) / (cube_points - 1) for i in range(3)])
    atoms = [(mol.atom_pure_symbol(i), tuple(mol.atom_coord(i))) for i in range(mol.natm)]
    pm0 = {"origin_bohr": o.tolist(), "u": e1.tolist(), "v": e2.tolist(), "normal": nrm.tolist(),
           "x_bohr": u.tolist(), "y_bohr": u.tolist(), "spec": plane or "molecular plane"}
    ann = {"atoms": FI._plane_atoms(pm0, atoms)}
    summary = {"plane": pm0["spec"], "orbitals": []}
    blender = str(getattr(args, "render", "matplotlib")).lower() == "blender"
    job = None
    if blender:
        from catrina import render as RND
        if RND.find_blender() is None:
            log("orbital images: --render blender asked, but Blender was not found (catrina-render check); the 3D "
                "images are drawn with matplotlib this time")
            blender = False
        else:
            # finer grid with a wider margin for the ray-traced lobes (diffuse virtual orbitals included)
            bp = int(getattr(args, "render_points", 0) or 72)
            blo, bhi = mol.atom_coords().min(0) - 5.0, mol.atom_coords().max(0) + 5.0
            bg = [np.linspace(blo[i], bhi[i], bp) for i in range(3)]
            BG = np.stack(np.meshgrid(*bg, indexing="ij"), -1).reshape(-1, 3)
            bstep = np.diag([(bhi[i] - blo[i]) / (bp - 1) for i in range(3)])
            job = RND.Job(folder, getattr(args, "render_resolution", "4k"),
                          samples=getattr(args, "render_samples", None),
                          background=getattr(args, "render_background", "white"),
                          threads=int(getattr(args, "nprocs", 0) or 0) or None)
            molspec = RND.molecule_spec([int(mol.atom_charge(i)) for i in range(mol.natm)], mol.atom_coords())
            captions = {}
    summary["render"] = "blender" if blender else "matplotlib"
    for ch, C4, occ, eps, signed in _channels(mol, ctx, args):
        labs = _labels(occ, k)
        if not labs:
            continue
        idx = [i for _, i in labs]
        Cs = C4[:, idx]
        Zp = _values(mol, Cs, P, signed).reshape(points, points, len(idx))
        if blender:
            Zb = _values(mol, Cs, BG, signed).reshape(bp, bp, bp, len(idx))
        else:
            Zc = _values(mol, Cs, G, signed).reshape(cube_points, cube_points, cube_points, len(idx))
        n4 = mol.nao_nr()
        for j, (lab, i) in enumerate(labs):
            name = (f"{ch}_" if ch else "") + lab
            col = Cs[:, j]
            w_beta = float(np.sum(np.abs(col[n4:2 * n4]) ** 2) / max(np.sum(np.abs(col) ** 2), 1e-300))
            w_small = float(np.sum(np.abs(col[2 * n4:]) ** 2) / max(np.sum(np.abs(col) ** 2), 1e-300))
            title = f"{name}  ε = {eps[i]:.5f} Eh  occ {occ[i]:.3g}"
            if not signed:
                title += f"  |ψ|²"
            fig = Figure(figsize=(5.4, 4.6))
            data = {"x_bohr": u.tolist(), "y_bohr": u.tolist(), "annotations": ann}
            Z = Zp[:, :, j]
            if signed:
                Za = Z / BOHR_A ** 1.5
                FI._draw_signed(fig, data, Za, title + f" — {FI._plane_name(pm0)}", FI._mo_norm(Za))
            else:
                _draw_density(fig, data, Z / BOHR_A ** 3, title + f" — {FI._plane_name(pm0)}")
            fp = folder / f"{name}_plane.png"
            fig.savefig(fp, dpi=180)
            rec = {"label": name, "index": int(i) + 1, "energy_Eh": float(eps[i]),
                   "occupation": float(occ[i]), "signed": bool(signed),
                   "beta_weight": w_beta, "small_component_weight": w_small, "plane_png": fp.name}
            if blender:
                from catrina.render import scenes as RS
                # psi in a0^-3/2 (signed) or |psi|^2 in a0^-3; the lobes enclose 85 % of |psi|^2
                surf, iso = RS.orbital_surfaces(Zb[:, :, :, j], blo, bstep, signed=signed)
                out3 = folder / f"{name}_blender.png"
                job.scene(name, out3, molecule=molspec, surfaces=surf)
                lev = f"isovalue ±{iso:.3g} au" if signed else f"|ψ|² = {iso:.3g} au"
                captions[name] = (out3, f"{name}   ε = {eps[i]:.5f} Eh   occupation {occ[i]:.3g}   "
                                        f"{args.method.upper()}/{getattr(args, 'basis', '')}   "
                                        f"{lev} (85 % of |ψ|² inside)")
                rec.update({"isosurface_png": [out3.name], "isovalue_au": iso,
                            "isovalue_rule": "surface that encloses 85 % of |psi|^2 (ALEBRIJE automatic size)"})
            else:
                field = {("mo:" + name.lower()) if signed else ("density " + name): Zc[:, :, :, j]}
                if not signed:
                    field = {"rho_" + name: Zc[:, :, :, j]}
                f3 = FI.volume_images(str(folder / name), lo, step, field, atoms)
                rec["isosurface_png"] = [Path(x).name for x in f3]
            summary["orbitals"].append(rec)
    if blender and job is not None and job.scenes:
        from catrina import render as RND
        got = job.run(log=log)
        for nm, (path, cap) in captions.items():
            if nm in got and not getattr(args, "render_no_caption", False):
                RND.caption_png(path, cap)
        miss = [r["label"] for r in summary["orbitals"] if r["label"] not in got]
        for r in summary["orbitals"]:
            if r["label"] in miss:
                r["isosurface_png"] = []
        summary["blender"] = {"resolution": list(job.res), "samples": job.samples, "missing": miss,
                              "citation": RND.CITATION}
    (folder / "orbitals.json").write_text(json.dumps(summary, indent=1))
    log(f"orbital images: {len(summary['orbitals'])} orbitals (HOMO-{k} ... LUMO+{k}) in {folder}/")
    return {"folder": str(folder), "n": len(summary["orbitals"])}


def _draw_density(fig, data, Z, title):
    from matplotlib import colors as mcolors
    from catrina import plotting as P
    fig.clear()
    x = np.asarray(data["x_bohr"]) * BOHR_A
    ax = fig.add_subplot(111)
    vmax = float(np.nanmax(Z)) or 1.0
    norm = mcolors.LogNorm(vmin=vmax * 1e-4, vmax=vmax)
    im = ax.imshow(np.clip(Z, vmax * 1e-4, None), extent=(x[0], x[-1], x[0], x[-1]), origin="lower",
                   cmap="magma", norm=norm, interpolation="bicubic", rasterized=True)
    Xg, Yg = np.meshgrid(x, x)
    lv = vmax * np.array([1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3])
    ax.contour(Xg, Yg, Z, levels=lv, colors="white", linewidths=0.45, alpha=0.8)
    P.draw_overlays(ax, data["annotations"], BOHR_A, x[-1] - x[0], show_cps=False, show_paths=False)
    ax.set_aspect("equal"); ax.set_xlabel("Å"); ax.set_ylabel("Å")
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    cb.set_label(r"$|\psi|^2$ (Å$^{-3}$)")
    ax.set_title(title, fontsize=8.5)
    fig.text(0.01, 0.005, "contours 0.001, 0.003 … 0.3 × max", fontsize=6.2, color="#555555")
    fig.tight_layout(rect=(0, 0.02, 1, 1))
