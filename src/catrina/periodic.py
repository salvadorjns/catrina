"""catrina-periodic: crystals, surfaces and polymers with Gaussian orbitals (PySCF pbc): Hartree-Fock and Kohn-Sham
with k-point sampling, band structures along the high-symmetry path, densities of states and band gaps.

    catrina-periodic si.cif --basis gth-dzvp --pseudo gth-pade --xc lda,vwn --kmesh 3,3,3 --bands --dos
    catrina-periodic POSCAR --method rhf --basis gth-szv --pseudo gth-hf --kmesh 2,2,2
    catrina-periodic --preset si-diamond --kmesh 3,3,3 --bands

Structures: anything ASE reads (CIF, POSCAR/CONTCAR, extended XYZ with a cell) or a preset (si-diamond,
c-diamond, lih-rocksalt, mgo-rocksalt). Dimensionality: --dimension 3 (bulk), 2 (slab), 1 (chain), 0 (cluster in a
box). Density fitting is range-separated (Ye & Berkelbach, J. Chem. Phys. 154, 131104 (2021)); the exchange of
HF and hybrids uses the Ewald correction of the G = 0 term (Paier et al., J. Chem. Phys. 122, 234102 (2005)).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

EV = 27.211386245988

PRESETS = {   # lattice constants (A): Si 5.431, C 3.567, LiH 4.084, MgO 4.212 (experimental, room temperature)
    "si-diamond": ("diamond", "Si", 5.431),
    "c-diamond": ("diamond", "C", 3.567),
    "lih-rocksalt": ("rocksalt", ("Li", "H"), 4.084),
    "mgo-rocksalt": ("rocksalt", ("Mg", "O"), 4.212),
}


def preset_atoms(name):
    from ase.build import bulk
    kind, el, a = PRESETS[name]
    return bulk("".join(el) if isinstance(el, tuple) else el, kind, a=a)


def build_cell(atoms, basis, pseudo=None, dimension=3, verbose=0, precision=1e-8):
    from pyscf.pbc import gto
    c = gto.Cell()
    c.atom = [[s, tuple(p)] for s, p in zip(atoms.get_chemical_symbols(), atoms.get_positions())]
    c.a = np.asarray(atoms.get_cell())
    c.basis = basis
    if pseudo:
        c.pseudo = pseudo
    c.dimension = dimension
    c.precision = precision
    c.verbose = verbose
    c.build()
    return c


def parse_u(spec):
    """'Ni 3d=6.0, O 2p=0' -> (['Ni 3d', 'O 2p'], [6.0, 0.0]) (U in eV, Dudarev form)."""
    idx, val = [], []
    for part in (spec or "").split(","):
        if part.strip():
            k, v = part.split("=")
            idx.append(k.strip())
            val.append(float(v))
    return idx, val


def run_scf(cell, method="rks", xc="lda,vwn", kmesh=(1, 1, 1), conv=1e-9, hubbard=None, exxdiv="ewald"):
    """k-point SCF. hubbard = (labels, U in eV) gives DFT+U (Dudarev, Liechtenstein et al. 1998 form of PySCF,
    MINAO-projected local orbitals). exxdiv=None drops the exchange-divergence correction (for MP2 checks)."""
    from pyscf.pbc import dft, scf
    kpts = cell.make_kpts(kmesh)
    if hubbard and hubbard[0]:
        from pyscf.pbc.dft import krkspu
        if method != "rks":
            raise SystemExit("catrina-periodic: DFT+U needs --method rks")
        mf = krkspu.KRKSpU(cell, kpts, xc=xc, U_idx=hubbard[0], U_val=hubbard[1])
        mf.conv_tol = conv
        mf.kernel()
        if not mf.converged:
            raise SystemExit("catrina-periodic: the SCF did not converge")
        return mf
    if method == "rhf":
        mf = scf.KRHF(cell, kpts)
    elif method == "rks":
        mf = dft.KRKS(cell, kpts)
        mf.xc = xc
    else:
        raise SystemExit("catrina-periodic: --method rhf or rks")
    mf = mf.rs_density_fit()
    if method == "rhf":
        mf.exxdiv = exxdiv
    mf.conv_tol = conv
    mf.kernel()
    if not mf.converged:
        raise SystemExit("catrina-periodic: the SCF did not converge")
    return mf


def kmp2(mf):
    """Periodic MP2 with k-point sampling (PySCF KMP2), correlation energy per cell."""
    from pyscf.pbc import mp
    m = mp.KMP2(mf)
    m.verbose = 0
    m.kernel()
    return float(m.e_corr)


def kccsd(mf, conv=1e-9):
    """Periodic CCSD with k points (PySCF KRCCSD), correlation energy per cell."""
    from pyscf.pbc import cc
    c = cc.KRCCSD(mf)
    c.verbose = 0
    c.conv_tol = conv
    c.kernel()
    return float(c.e_corr)


def supercell_check(cell, kmesh, method="rhf", xc="lda,vwn", with_cc=False):
    """Translational symmetry: the k-mesh energy per cell equals the Gamma-point energy of the matching
    supercell divided by the number of cells (HF and MP2; exxdiv=None in both so they are comparable)."""
    from pyscf.pbc import mp, scf, tools
    mf = run_scf(cell, method, xc, kmesh, conv=1e-11, exxdiv=None)
    sc = tools.super_cell(cell, list(kmesh))
    ms = scf.RHF(sc).rs_density_fit()
    ms.exxdiv = None
    ms.conv_tol = 1e-11
    ms.verbose = 0
    ms.kernel()
    nc = int(np.prod(kmesh))
    out = {"e_scf_kpts": float(mf.e_tot), "e_scf_supercell_per_cell": float(ms.e_tot / nc)}
    if method == "rhf":
        sm = mp.RMP2(ms)
        sm.verbose = 0
        sm.kernel()
        out.update(e_mp2_kpts=kmp2(mf), e_mp2_supercell_per_cell=float(sm.e_corr / nc))
        if with_cc:
            from pyscf.pbc import cc
            sc_cc = cc.RCCSD(ms)
            sc_cc.verbose, sc_cc.conv_tol = 0, 1e-10
            sc_cc.kernel()
            out.update(e_ccsd_kpts=kccsd(mf, 1e-10), e_ccsd_supercell_per_cell=float(sc_cc.e_corr / nc))
    return out


def band_edges(eigs, nocc):
    """VBM, CBM and the k indices of an array of eigenvalues (nk, nbands), closed shell with nocc bands occupied."""
    e = np.asarray(eigs)
    v, c = e[:, :nocc], e[:, nocc:]
    iv, ic = int(np.argmax(v[:, -1])), int(np.argmin(c[:, 0]))
    direct = float(np.min(c[:, 0] - v[:, -1]))
    return {"vbm": float(v[iv, -1]), "cbm": float(c[ic, 0]), "k_vbm": iv, "k_cbm": ic,
            "gap": float(c[ic, 0] - v[iv, -1]), "direct_gap": direct, "indirect": iv != ic}


def kpath(atoms, path=None, npoints=60):
    """k points along the special-point path (scaled), with a linear axis of Cartesian distances (1/A). Built
    here, segment by segment, so that every special point is a vertex of the path and gets its tick."""
    sp = atoms.cell.bandpath().special_points
    if path is None:                                   # ASE's standard path, first connected segment
        path = atoms.cell.bandpath().path.split(",")[0]
    names = []
    i = 0
    while i < len(path):                              # labels like G, X, W, K, L, U, and two-letter ones
        j = i + 1
        while j < len(path) and path[j].isdigit():
            j += 1
        names.append(path[i:j])
        i = j
    B = atoms.cell.reciprocal() * 2 * np.pi
    pts = [np.array(sp[n]) for n in names]
    lens = [np.linalg.norm((b - a) @ B) for a, b in zip(pts[:-1], pts[1:])]
    tot = sum(lens)
    ks, xs, X = [pts[0]], [0.0], [0.0]
    for (pa, pb), L in zip(zip(pts[:-1], pts[1:]), lens):
        n = max(2, int(round(npoints * L / tot)))
        for t in np.linspace(0, 1, n + 1)[1:]:
            ks.append(pa + t * (pb - pa))
            xs.append(X[-1] + t * L)
        X.append(X[-1] + L)
    return np.array(ks), np.array(xs), np.array(X), names


def bands(mf, atoms, path=None, npoints=60):
    k, x, X, labels = kpath(atoms, path, npoints)
    kabs = mf.cell.get_abs_kpts(k)
    # the converged density on the k-mesh, the Fock matrix at the path points; plane-wave (FFT) density fitting
    # here, because the range-separated fitting tensors of the SCF exist only for the k-mesh
    from pyscf.pbc import df as pdf
    mf_b = mf.copy()
    mf_b.with_df = pdf.FFTDF(mf.cell, mf.kpts)
    e_kn = np.asarray(mf_b.get_bands(kabs, kpts=mf.kpts, dm_kpts=mf.make_rdm1())[0])
    return {"x": x.tolist(), "special_x": X.tolist(), "labels": labels, "energies": e_kn.tolist(),
            "path": "".join(labels), "kpts_scaled": k.tolist()}


def dos(eigs, weights=None, sigma=0.1 / EV, npts=2000, emin=None, emax=None):
    e = np.asarray(eigs).ravel()
    w = np.ones_like(e) / (np.asarray(eigs).shape[0]) if weights is None else np.repeat(weights, np.asarray(eigs).shape[1])
    emin = e.min() - 5 * sigma if emin is None else emin
    emax = e.max() + 5 * sigma if emax is None else emax
    grid = np.linspace(emin, emax, npts)
    g = (w[None, :] * np.exp(-0.5 * ((grid[:, None] - e[None, :]) / sigma) ** 2)).sum(1) / (sigma * np.sqrt(2 * np.pi))
    return grid, 2 * g                                     # two electrons per spatial band


def plot(res, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    has_dos = "dos" in res
    fig, axes = plt.subplots(1, 2 if has_dos else 1, figsize=(8.5 if has_dos else 6, 5),
                             gridspec_kw={"width_ratios": [3, 1]} if has_dos else None, sharey=True)
    axes = np.atleast_1d(axes)
    ref = res["edges"]["vbm"]
    if "bands" in res:
        b = res["bands"]
        E = (np.array(b["energies"]) - ref) * EV
        for n in range(E.shape[1]):
            axes[0].plot(b["x"], E[:, n], color="#1F7A9C" if n >= res["nocc"] else "#9B1B30", lw=1.4)
        for xv in b["special_x"]:
            axes[0].axvline(xv, color="#6E5D4C", lw=0.5)
        axes[0].set_xticks(b["special_x"])
        axes[0].set_xticklabels(["$\\Gamma$" if l == "G" else l for l in b["labels"]])
        axes[0].set_xlim(b["x"][0], b["x"][-1])
    axes[0].axhline(0, color="#B8860B", lw=0.8, ls="--")
    axes[0].set_ylabel("E - E(VBM) / eV")
    axes[0].set_ylim(-14, 10)
    if has_dos:
        g, d = np.array(res["dos"]["energy"]), np.array(res["dos"]["dos"])
        axes[1].plot(d / EV, (g - ref) * EV, color="#2E7D57")
        axes[1].set_xlabel("DOS / (states/eV/cell)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def main(argv=None):
    ap = argparse.ArgumentParser(prog="catrina-periodic", description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("structure", nargs="?", help="CIF, POSCAR or any file ASE reads")
    ap.add_argument("--preset", choices=sorted(PRESETS))
    ap.add_argument("--method", default="rks", choices=("rhf", "rks"))
    ap.add_argument("--xc", default="lda,vwn")
    ap.add_argument("--basis", default="gth-dzvp")
    ap.add_argument("--pseudo", default="gth-pade", help="'none' for all electrons")
    ap.add_argument("--kmesh", default="3,3,3")
    ap.add_argument("--dimension", type=int, default=3)
    ap.add_argument("--bands", action="store_true", help="band structure along the high-symmetry path")
    ap.add_argument("--path", default=None, help="special-point path, e.g. GXWKGLUWLK (default: ASE's)")
    ap.add_argument("--npoints", type=int, default=60)
    ap.add_argument("--dos", action="store_true")
    ap.add_argument("--mp2", action="store_true", help="periodic MP2 on the k-point RHF (needs --method rhf)")
    ap.add_argument("--ccsd", action="store_true", help="periodic CCSD on the k-point RHF (needs --method rhf)")
    ap.add_argument("--hubbard", default="", help="DFT+U, e.g. 'Ni 3d=6.0' (eV; MINAO local orbitals)")
    ap.add_argument("--json", default="")
    a = ap.parse_args(argv)
    if bool(a.structure) == bool(a.preset):
        ap.error("give a structure file or --preset")
    if a.preset:
        atoms, name = preset_atoms(a.preset), a.preset
    else:
        from ase.io import read
        atoms, name = read(a.structure), Path(a.structure).stem
    cell = build_cell(atoms, a.basis, None if a.pseudo == "none" else a.pseudo, a.dimension)
    km = tuple(int(x) for x in a.kmesh.split(","))
    print(f"catrina-periodic: {name}, {len(atoms)} atoms per cell, {a.method}{'/' + a.xc if a.method == 'rks' else ''}"
          f"/{a.basis}, k-mesh {km}")
    mf = run_scf(cell, a.method, a.xc, km, hubbard=parse_u(a.hubbard))
    nocc = cell.nelectron // 2
    res = {"name": name, "method": a.method, "xc": a.xc if a.method == "rks" else None, "basis": a.basis,
           "pseudo": a.pseudo, "kmesh": km, "e_cell": float(mf.e_tot), "nelectron": int(cell.nelectron),
           "nocc": nocc, "volume_A3": float(atoms.get_volume())}
    if a.hubbard:
        res["hubbard"] = a.hubbard
    if a.mp2:
        if a.method != "rhf":
            ap.error("--mp2 needs --method rhf")
        res["e_corr_mp2"] = kmp2(mf)
        res["e_cell_mp2"] = float(mf.e_tot + res["e_corr_mp2"])
    if a.ccsd:
        if a.method != "rhf":
            ap.error("--ccsd needs --method rhf")
        res["e_corr_ccsd"] = kccsd(mf)
        res["e_cell_ccsd"] = float(mf.e_tot + res["e_corr_ccsd"])
    eigs = np.asarray(mf.mo_energy_kpts)
    res["edges_kmesh"] = band_edges(eigs, nocc)
    res["edges"] = res["edges_kmesh"]
    if a.bands:
        res["bands"] = bands(mf, atoms, a.path, a.npoints)
        res["edges"] = band_edges(np.array(res["bands"]["energies"]), nocc)
    if a.dos:
        g, d = dos(eigs)
        res["dos"] = {"energy": g.tolist(), "dos": d.tolist(),
                      "electrons_below_vbm": float(np.trapezoid(d[g <= res["edges_kmesh"]["vbm"] + 0.2 / EV],
                                                                g[g <= res["edges_kmesh"]["vbm"] + 0.2 / EV]))}
    ed = res["edges"]
    from catrina import log_beauty as LB
    print("\n".join(LB.section("Periodic system")))
    print(f"  E(cell) = {mf.e_tot:.10f} Eh    electrons per cell {cell.nelectron}")
    if a.ccsd:
        print(f"  E(CCSD) correlation per cell = {res['e_corr_ccsd']:.10f} Eh")
    if a.mp2:
        print(f"  E(MP2) correlation per cell = {res['e_corr_mp2']:.10f} Eh   E(cell, MP2) = {res['e_cell_mp2']:.10f} Eh")
    print(f"  band gap {ed['gap'] * EV:.4f} eV ({'indirect' if ed['indirect'] else 'direct'}), smallest direct gap "
          f"{ed['direct_gap'] * EV:.4f} eV")
    jp = Path(a.json) if a.json else Path(f"{name}_periodic.json")
    jp.write_text(json.dumps(res, default=float))
    if a.bands or a.dos:
        print(f"  figure: {plot(res, jp.with_suffix('.png'))}")
    print(f"written: {jp}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
