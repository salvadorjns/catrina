"""Bond-length scans (dissociation curves) at any level of theory, with the bond analysis at every point.

    catrina-scf u2.xyz --method ghf --hamiltonian x2c1e --basis dyall-v2z --scan 1,2,2.0,6.0,21 --bond-analysis
    card:  %geom Scan B 0 1 = 2.0, 6.0, 21 end end        (ORCA syntax, 0-based atoms, Angstrom)

Every point is the complete step of the command or card (SCF with its Hamiltonian, nuclear model and QED
potentials, correlation, properties, --bond-analysis), started from the orbitals of the previous point
(--guess-from its checkpoint) so that the state is followed continuously along the curve. Atom J moves along
the I-J axis, atom I stays. With --optimize the other atoms are relaxed at each point with I and J frozen
(relaxed scan); a diatomic needs no relaxation.

Writes <name>_scan/ (one folder per point), <name>_scan.csv and .json (energy, relative energy, BCP descriptors,
N/LI/DI, formal bond order, symmetry-resolved electrons and DI), <name>_scan.png (curves) and, with the bond
analysis, <name>_scan_maps.gif (rho / Laplacian / ELF maps along the curve).
"""
from __future__ import annotations

import contextlib
import copy
import csv
import io
import json
from pathlib import Path

import numpy as np

BOHR_A = 0.529177210903


def parse_scan(spec):
    t = [x for x in str(spec).replace(";", ",").replace(" ", ",").split(",") if x]
    if len(t) != 5:
        raise ValueError("--scan I,J,R_start,R_end,N_points (atoms 1-based, Angstrom)")
    i, j, a, b, n = int(t[0]), int(t[1]), float(t[2]), float(t[3]), int(t[4])
    if n < 2 or i == j:
        raise ValueError("--scan: at least 2 points and two different atoms")
    return i - 1, j - 1, np.linspace(a, b, n)


def run_scan(args, parser, log=print):
    from catrina import scf_cli
    i, j, Rs = parse_scan(args.scan)
    m0, mol0, _, _ = scf_cli.build(args)
    X0 = mol0.atom_coords() * BOHR_A                       # Angstrom
    syms = list(m0.symbols)
    u = X0[j] - X0[i]
    u = u / np.linalg.norm(u)
    outdir, name = scf_cli._outdir_name(args)
    sdir = outdir / f"{name}_scan"
    sdir.mkdir(parents=True, exist_ok=True)
    rows, prev_ck = [], None
    log(f"scan of the {syms[i]}{i + 1}-{syms[j]}{j + 1} distance: {len(Rs)} points from {Rs[0]:.4f} to {Rs[-1]:.4f} A")
    for k, R in enumerate(Rs):
        X = X0.copy()
        X[j] = X[i] + R * u
        if len(syms) == 2:                                  # keep the dimer centred
            X = X - 0.5 * (X[0] + X[1])
        xyz = sdir / f"p{k:03d}.xyz"
        xyz.write_text(f"{len(syms)}\nscan point {k} R = {R:.6f} A\n" +
                       "\n".join(f"{s} {x:.10f} {y:.10f} {z:.10f}" for s, (x, y, z) in zip(syms, X)) + "\n")
        a = copy.copy(args)
        a.scan = None
        a.structure = str(xyz)
        a.outdir = str(sdir / f"p{k:03d}")
        Path(a.outdir).mkdir(parents=True, exist_ok=True)
        a.charge, a.multiplicity = m0.charge, m0.multiplicity
        if len(syms) == 2:
            a.optimize = False                              # nothing to relax in a diatomic at fixed R
        elif getattr(args, "optimize", False):
            fr = {x.strip() for x in (getattr(args, "freeze", "") or "").split(",") if x.strip()}
            fr |= {str(i + 1), str(j + 1)}
            a.freeze = ",".join(sorted(fr, key=lambda s: (len(s), s)))
        if prev_ck and Path(prev_ck).exists():
            a.guess_from = str(prev_ck)
        ctx = {"log": lambda m: None}
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                rc = scf_cli._run_with_report(a, parser, None)
        except SystemExit as exc:
            rc = exc.code
        js = sorted(Path(a.outdir).glob("*_scf.json"))
        if not js:
            log(f"  point {k}: R = {R:.4f} A  FAILED (see {a.outdir})")
            rows.append({"point": k, "R_angstrom": float(R), "status": "failed"})
            continue
        out = json.loads(js[-1].read_text())
        prev_ck = out.get("checkpoint")
        corr = out.get("correlation") or {}
        e = float(corr.get("e_total", out.get("e_final", out["e_tot"])))
        row = {"point": k, "R_angstrom": float(R), "energy": e, "e_scf": float(out["e_tot"]),
               "converged": bool(out.get("converged")), "status": "ok"}
        ba = out.get("bond_analysis") or {}
        if ba:
            b = ba.get("bcp") or {}
            row.update({f"bcp_{key}": b.get(key) for key in ("rho", "laplacian", "ellipticity", "G", "V", "H",
                                                             "abs_V_over_G", "H_over_rho", "ELF")})
            row["bcp_found"] = ba.get("bcp_found")
            p = ba.get("partition") or {}
            row.update({"N_A": p.get("N_A"), "LI_A": p.get("LI_A"), "DI": p.get("DI"),
                        "formal_bond_order": ba.get("formal_bond_order")})
            for key, g in (ba.get("by_symmetry") or {}).items():
                row[f"DI_{key}"] = g.get("DI")
                row[f"rhoBCP_{key}"] = g.get("rho_bcp")
            if ba.get("maps"):
                row["maps_png"] = ba["maps"]["png"]
        nat = out.get("natural_orbitals") or {}
        if nat.get("effective_bond_order") is not None:
            row["effective_bond_order"] = nat["effective_bond_order"]
        rows.append(row)
        log(f"  point {k:3d}: R = {R:.4f} A  E = {e:.10f} Eh" + (f"  rho_BCP = {row.get('bcp_rho'):.5f}  DI = "
                                                                f"{row.get('DI')}" if row.get("bcp_rho") else ""))
    ok = [r for r in rows if r.get("status") == "ok"]
    if ok:
        emin = min(r["energy"] for r in ok)
        for r in ok:
            r["dE_kcal_mol"] = (r["energy"] - emin) * 627.509474
            r["dE_eV"] = (r["energy"] - emin) * 27.211386
    keys = []
    for r in rows:
        for kk in r:
            if kk not in keys:
                keys.append(kk)
    with open(outdir / f"{name}_scan.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    (outdir / f"{name}_scan.json").write_text(json.dumps({"atoms": [i + 1, j + 1], "points": rows}, indent=1,
                                                         default=float))
    if ok:
        _plot(ok, outdir / f"{name}_scan.png", f"{syms[i]}{i + 1}-{syms[j]}{j + 1}")
        frames = [r["maps_png"] for r in ok if r.get("maps_png") and Path(r["maps_png"]).exists()]
        if len(frames) >= 2:
            _gif(frames, outdir / f"{name}_scan_maps.gif")
    log(f"scan written: {outdir / (name + '_scan.csv')}, .json, .png" + (", _maps.gif" if ok else ""))
    return 0 if len(ok) == len(rows) else 2


def _plot(rows, path, label):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    R = [r["R_angstrom"] for r in rows]
    panels = [("dE_kcal_mol", "E - E_min (kcal/mol)")]
    for key, lab in (("bcp_rho", "rho at BCP (au)"), ("bcp_laplacian", "Laplacian at BCP (au)"),
                     ("bcp_H", "H at BCP (au)"), ("DI", "delocalization index DI(A,B)"),
                     ("formal_bond_order", "formal / effective bond order")):
        if any(r.get(key) is not None for r in rows):
            panels.append((key, lab))
    n = len(panels)
    cols = 3 if n > 3 else n
    nrow = (n + cols - 1) // cols
    fig, ax = plt.subplots(nrow, cols, figsize=(4.4 * cols, 3.3 * nrow), squeeze=False)
    for a, (key, lab) in zip(ax.reshape(-1), panels):
        y = [r.get(key) if r.get(key) is not None else np.nan for r in rows]
        a.plot(R, y, "o-", color="#1E5AA8", ms=3.5, lw=1.4)
        if key == "formal_bond_order" and any(r.get("effective_bond_order") is not None for r in rows):
            a.plot(R, [r.get("effective_bond_order", np.nan) for r in rows], "s--", color="#E5487A", ms=3, label="EBO")
            a.legend(frameon=False)
        a.set_xlabel("R (A)"); a.set_ylabel(lab); a.grid(alpha=0.25)
    for a in ax.reshape(-1)[n:]:
        a.axis("off")
    fig.suptitle(f"{label} scan")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _gif(frames, path, ms=500):
    try:
        from PIL import Image
    except ImportError:
        return
    imgs = [Image.open(f).convert("RGB") for f in frames]
    imgs[0].save(path, save_all=True, append_images=imgs[1:], duration=ms, loop=0)
