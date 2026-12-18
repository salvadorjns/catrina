"""Real-space properties from a wave-function file of any program (AIMAll-style "start from the WFX").

Any file that catrina.wavefunction_io reads gives the basis and the orbitals with their occupations:
WFX, WFN, Molden (ORCA, Molpro, Psi4, CFOUR, Turbomole, Dalton, PySCF, CATRINA), Gaussian fchk/fch, ORCA gbw,
GAMESS dat/punch and program outputs through cclib. The density is rho = sum_i n_i |phi_i|^2 (alpha and beta
separately when the file is unrestricted), and everything below is evaluated analytically from the basis
functions and their first and second derivatives (no finite differences):

    rho        electron density
    grad       |grad rho|
    lap        Laplacian of rho
    G          positive-definite (Lagrangian) kinetic energy density  1/2 sum_i n_i |grad phi_i|^2
    K          Hamiltonian kinetic energy density  G - lap/4
    V          potential energy density (local virial theorem)  lap/4 - 2 G
    H          total energy density (Cremer-Kraka)  G + V
    elf        electron localization function (Becke-Edgecombe; spin-resolved for open shells)
    lol        localized-orbital locator (Schmider-Becke)
    rdg        reduced density gradient (NCI)
    sl2rho     sign(lambda_2) rho (NCI)
    iri        interaction region indicator (a = 1.1)
    esp        molecular electrostatic potential (nuclei - electrons)
    spin       spin density rho_alpha - rho_beta
    mo:N       orbital N (1-based; 'homo', 'lumo', 'homo-1', ...; 'a:N' / 'b:N' for alpha / beta)

The same properties on a plane (catrina.planeio map: .cplane.npz, CSV, legacy VTK, one-layer cube, DAT) or on a
3D grid (Gaussian cube, VTK XML image data .vti, legacy VTK, OpenDX .dx, XCrySDen .xsf, NumPy .npz).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from catrina.engine import density_descriptors as dd

BOHR_A = 0.529177210903
PROPS = ("rho", "grad", "lap", "G", "K", "V", "H", "elf", "lol", "rdg", "sl2rho", "iri", "esp", "spin")
UNITS = {"rho": "e/bohr^3", "grad": "e/bohr^4", "lap": "e/bohr^5", "G": "Eh/bohr^3", "K": "Eh/bohr^3",
         "V": "Eh/bohr^3", "H": "Eh/bohr^3", "elf": "1", "lol": "1", "rdg": "1", "sl2rho": "e/bohr^3",
         "iri": "au", "esp": "Eh/e", "spin": "e/bohr^3"}


class WaveFunctionField:
    """Orbitals of a file (or of a PySCF-like result) -> properties at points."""

    def __init__(self, mol, C, occ, energies=None, source=""):
        self.mol = mol
        self.C = [np.asarray(c) for c in C]
        self.occ = [np.asarray(o, float) for o in occ]
        self.energies = [np.asarray(e, float) if e is not None else None for e in (energies or [None] * len(C))]
        self.source = source
        self.unrestricted = len(self.C) == 2

    @classmethod
    def from_file(cls, path, density="auto"):
        """density: 'auto' (a correlated density stored in the file if there is one, e.g. the 'Total CC Density'
        of a Gaussian fchk; else the orbitals), 'orbitals' (the orbitals and occupations of the file), or the name
        of a stored density ('CC', 'MP2', 'CI', 'SCF', ...)."""
        from catrina import wavefunction_io as W
        wf = W.wavefunction(path)
        src = f"{wf.raw.program} {wf.raw.fmt} {Path(path).name}"
        stored = {k.split(":", 1)[1]: k for k in getattr(wf.raw, "densities", {}) if k.startswith("total:")}
        name = None
        if density == "auto":
            name = next((n for n in stored if n.upper() != "SCF"), None)
        elif density not in ("orbitals", "scf-orbitals"):
            name = next((n for n in stored if n.upper() == str(density).upper()), None)
            if name is None:
                raise ValueError(f"{Path(path).name}: no stored '{density}' density "
                                 f"(found: {', '.join(stored) or 'none'})")
        if name is None:
            return cls(wf.mol, wf.C, wf.occ, wf.energies, source=src)
        B = _file_to_pyscf(wf)
        Dt = B @ wf.raw.densities[f"total:{name}"] @ B.T
        Ds = wf.raw.densities.get(f"spin:{name}")
        S = wf.mol.intor("int1e_ovlp")
        if Ds is not None and np.max(np.abs(Ds)) > 1e-10:
            Ds = B @ Ds @ B.T
            chans = [0.5 * (Dt + Ds), 0.5 * (Dt - Ds)]
        else:
            chans = [Dt]
        C, occ = zip(*(natural_orbitals(D, S) for D in chans))
        return cls(wf.mol, list(C), list(occ), None, source=f"{src} ({name} density, natural orbitals)")

    @classmethod
    def from_density(cls, mol, dms, source="density matrix"):
        """From AO density matrices (one total or alpha, beta) through their natural orbitals."""
        S = mol.intor("int1e_ovlp")
        C, occ = zip(*(natural_orbitals(np.asarray(D), S) for D in dms))
        return cls(mol, list(C), list(occ), None, source)

    @classmethod
    def from_result(cls, mol, r, source="CATRINA SCF"):
        C, occ, e = np.asarray(r.mo_coeff), np.asarray(r.mo_occ), np.asarray(r.mo_energy)
        if C.ndim == 3:
            return cls(mol, list(C), list(occ), list(e), source)
        return cls(mol, [C], [occ], [e], source)

    # ------------------------------------------------------------------------------------ densities
    @property
    def nelectron(self):
        return float(sum(o.sum() for o in self.occ))

    def density_matrices(self):
        """AO density matrices per spin channel (one total matrix for restricted files)."""
        return [(c[:, o > 0] * o[o > 0]) @ c[:, o > 0].T for c, o in zip(self.C, self.occ)]

    def total_dm(self):
        return sum(self.density_matrices())

    def _channel(self, ao, dm):
        """rho, grad rho (3), Hessian (3x3), G of one density matrix from AO values up to second derivatives."""
        phi = ao[0]
        d1 = ao[1:4]
        # second derivatives: xx, xy, xz, yy, yz, zz
        d2 = ao[4:10]
        t0 = phi @ dm
        rho = np.einsum("pi,pi->p", t0, phi)
        grad = 2.0 * np.einsum("pi,xpi->xp", t0, d1)
        tx = np.einsum("xpi,ij->xpj", d1, dm)
        dd1 = np.einsum("xpi,ypi->xyp", tx, d1)                 # sum_ij D_ij d_x phi_i d_y phi_j
        idx = {(0, 0): 0, (0, 1): 1, (0, 2): 2, (1, 1): 3, (1, 2): 4, (2, 2): 5}
        hess = np.empty((3, 3, len(rho)))
        for (a, b), k in idx.items():
            h = 2.0 * (np.einsum("pi,pi->p", t0, d2[k]) + dd1[a, b])
            hess[a, b] = hess[b, a] = h
        G = 0.5 * (dd1[0, 0] + dd1[1, 1] + dd1[2, 2])
        return rho, grad, hess, G

    def evaluate(self, points, props=("rho",), block=4000):
        """{property: values at the points (bohr)}."""
        from pyscf.dft import numint
        P = np.asarray(points, float).reshape(-1, 3)
        props = list(props)
        need2 = any(p not in ("esp",) and not p.startswith("mo") for p in props)
        out = {p: np.empty(len(P)) for p in props}
        dms = self.density_matrices()
        mos = {p: self._mo_index(p) for p in props if p.startswith("mo") or p in ("homo", "lumo")}
        for i0 in range(0, len(P), block):
            Q = P[i0:i0 + block]
            sl = slice(i0, i0 + len(Q))
            if need2 or mos:
                ao = numint.eval_ao(self.mol, Q, deriv=2 if need2 else 0)
                ao = ao if ao.ndim == 3 else ao[None]
            if need2:
                ch = [self._channel(ao, d) for d in dms]
                rho = sum(c[0] for c in ch)
                grad = sum(c[1] for c in ch)
                hess = sum(c[2] for c in ch)
                G = sum(c[3] for c in ch)
                gn = np.linalg.norm(grad, axis=0)
                lap = hess[0, 0] + hess[1, 1] + hess[2, 2]
                vals = {"rho": rho, "grad": gn, "lap": lap, "G": G, "K": G - lap / 4, "V": lap / 4 - 2 * G,
                        "H": lap / 4 - G}
                if "elf" in props:
                    vals["elf"] = self._elf(ch, rho, grad, G)
                if "lol" in props:
                    vals["lol"] = dd.lol(rho, G, rho_spin=[c[0] for c in ch] if self.unrestricted else None)
                if "rdg" in props:
                    vals["rdg"] = dd.reduced_density_gradient(rho, gn)
                if "sl2rho" in props:
                    vals["sl2rho"] = dd.sign_lambda2_rho(rho, np.moveaxis(hess, 2, 0))
                if "iri" in props:
                    vals["iri"] = dd.iri(rho, gn)
                if "spin" in props:
                    vals["spin"] = ch[0][0] - ch[1][0] if self.unrestricted else np.zeros(len(Q))
                for p in props:
                    if p in vals:
                        out[p][sl] = vals[p]
            for p, (s, k) in mos.items():
                out[p][sl] = ao[0] @ self.C[s][:, k]
        if "esp" in props:
            out["esp"] = dd.electrostatic_potential(self.mol, P, dm=self.total_dm())
        return out

    def _elf(self, ch, rho, grad, G):
        if self.unrestricted:
            D = sum(np.maximum(c[3] - np.einsum("xp,xp->p", c[1], c[1]) / (8 * np.maximum(c[0], 1e-300)), 0.0)
                    for c in ch)
            D0 = dd.CF_SPIN * sum(np.maximum(c[0], 0.0) ** (5 / 3) for c in ch)
        else:
            D = np.maximum(G - np.einsum("xp,xp->p", grad, grad) / (8 * np.maximum(rho, 1e-300)), 0.0)
            D0 = dd.CF * np.maximum(rho, 0.0) ** (5 / 3)
        chi = D / np.maximum(D0, 1e-300)
        return np.where(rho > 1e-10, 1.0 / (1.0 + chi * chi), 0.0)

    def _mo_index(self, spec):
        """'mo:5', 'mo:homo', 'mo:lumo+1', 'mo:a:7', 'mo:b:homo' -> (spin channel, 0-based index)."""
        s = spec.split(":", 1)[1] if ":" in spec else spec
        ch = 0
        if s[:2] in ("a:", "b:"):
            ch = 0 if s[0] == "a" else 1
            s = s[2:]
        ch = min(ch, len(self.C) - 1)
        occ = self.occ[ch]
        homo = int(np.max(np.nonzero(occ > 1e-8)[0]))
        s = s.lower()
        if s.startswith("homo"):
            k = homo + int(s[4:] or 0)
        elif s.startswith("lumo"):
            k = homo + 1 + int(s[4:] or 0)
        else:
            k = int(s) - 1
        if not 0 <= k < self.C[ch].shape[1]:
            raise ValueError(f"{spec}: orbital out of range (1 ... {self.C[ch].shape[1]})")
        return ch, k

    # ------------------------------------------------------------------------------------ grids
    def atoms(self):
        X = self.mol.atom_coords()
        return [(self.mol.atom_pure_symbol(i), tuple(X[i])) for i in range(self.mol.natm)]

    def plane(self, spec="", props=("rho", "lap"), size=None, points=101, height=0.0, rect=None):
        """Plane map (catrina.planeio layout). spec as catrina.currents.plane_frame; size: half width (A);
        height: shift along the normal (A); rect = (umin, umax, vmin, vmax) in A."""
        from catrina.currents import plane_frame
        o, e1, e2, n = plane_frame(self.mol, spec)
        o = o + height / BOHR_A * n
        if rect is None:
            if size is None:
                X = self.mol.atom_coords() - o
                ext = max(np.abs(X @ e1).max(), np.abs(X @ e2).max()) * BOHR_A + 2.5
                size = float(ext)
            rect = (-size, size, -size, size)
        nu = nv = int(points)
        u = np.linspace(rect[0], rect[1], nu) / BOHR_A
        v = np.linspace(rect[2], rect[3], nv) / BOHR_A
        U, Vv = np.meshgrid(u, v, indexing="xy")
        P = o[None] + U.reshape(-1)[:, None] * e1 + Vv.reshape(-1)[:, None] * e2
        vals = self.evaluate(P, props)
        grids = {k: np.asarray(a).reshape(U.shape) for k, a in vals.items()}
        return {"definition": f"{', '.join(props)} from {self.source}", "spec": spec or "molecular plane",
                "origin_bohr": o.tolist(), "u": e1.tolist(), "v": e2.tolist(), "normal": n.tolist(),
                "x_bohr": u.tolist(), "y_bohr": v.tolist(), "grids": grids,
                "units": {k: UNITS.get(k, "au") for k in grids}, "annotations": {}}

    def box(self, spacing=0.2, margin=4.0, points=None):
        """Orthogonal grid around the molecule: (origin, axes (3x3), shape), bohr. spacing and margin in bohr;
        points = (n1, n2, n3) overrides the spacing."""
        X = self.mol.atom_coords()
        lo, hi = X.min(0) - margin, X.max(0) + margin
        if points:
            shape = tuple(int(q) for q in points)
            step = (hi - lo) / (np.array(shape) - 1)
        else:
            shape = tuple(int(np.ceil(q / spacing)) + 1 for q in hi - lo)
            step = np.array([spacing] * 3)
        return lo, np.diag(step), shape

    def cube(self, props=("rho",), spacing=0.2, margin=4.0, points=None):
        o, axes, shape = self.box(spacing, margin, points)
        g = [o[k] + axes[k, k] * np.arange(shape[k]) for k in range(3)]
        G = np.stack(np.meshgrid(*g, indexing="ij"), axis=-1).reshape(-1, 3)
        vals = self.evaluate(G, props)
        return o, axes, {k: np.asarray(a).reshape(shape) for k, a in vals.items()}


def natural_orbitals(D, S):
    """Natural orbitals of an AO density matrix: C^T S C = 1, D = C n C^T (occupations descending)."""
    w, U = np.linalg.eigh(S)
    X = U @ np.diag(w ** -0.5) @ U.T
    Sh = U @ np.diag(w ** 0.5) @ U.T
    n, V = np.linalg.eigh(Sh @ D @ Sh)
    o = np.argsort(-n)
    return X @ V[:, o], n[o]


def _file_to_pyscf(wf):
    """B with C_pyscf = B C_file (densities: D_pyscf = B D_file B^T), from the orbitals of the file."""
    Cp = np.hstack([np.asarray(c) for c in wf.C])
    Cf = np.hstack([np.asarray(c) for c in wf.raw.C])
    n = min(Cp.shape[1], Cf.shape[1])
    B, *_ = np.linalg.lstsq(Cf[:, :n].T, Cp[:, :n].T, rcond=None)
    B = B.T
    if np.max(np.abs(B @ Cf[:, :n] - Cp[:, :n])) > 1e-8:
        raise ValueError("the basis transformation of the file could not be recovered from its orbitals")
    return B


# ---------------------------------------------------------------------------------------------- volume writers
def write_dx(path, origin, axes, values, name="value"):
    """OpenDX scalar field (ParaView, VMD, PyMOL, Chimera, APBS tools). Units: bohr."""
    V = np.asarray(values, float)
    n = V.shape
    with open(path, "w") as fh:
        fh.write(f"# CATRINA {name} (bohr)\nobject 1 class gridpositions counts {n[0]} {n[1]} {n[2]}\n")
        fh.write(f"origin {origin[0]:.8e} {origin[1]:.8e} {origin[2]:.8e}\n")
        for a in axes:
            fh.write(f"delta {a[0]:.8e} {a[1]:.8e} {a[2]:.8e}\n")
        fh.write(f"object 2 class gridconnections counts {n[0]} {n[1]} {n[2]}\n")
        fh.write(f"object 3 class array type double rank 0 items {V.size} data follows\n")
        flat = V.reshape(-1)                                    # z fastest, as DX expects
        for i in range(0, flat.size, 3):
            fh.write(" ".join(f"{q:.8e}" for q in flat[i:i + 3]) + "\n")
        fh.write(f'attribute "dep" string "positions"\nobject "{name}" class field\n'
                 'component "positions" value 1\ncomponent "connections" value 2\ncomponent "data" value 3\n')
    return Path(path)


def write_xsf(path, origin, axes, fields: dict, atoms):
    """XCrySDen XSF 3D datagrids (XCrySDen, VESTA, Ovito, Jmol). Angstrom, as the format requires; the grid
    is the general (periodic-style) one, so the last point repeats the span."""
    from catrina.planeio import atomic_number
    with open(path, "w") as fh:
        fh.write("ATOMS\n")
        for s, r in atoms:
            fh.write(f"{atomic_number(s):3d} {r[0] * BOHR_A:14.8f} {r[1] * BOHR_A:14.8f} {r[2] * BOHR_A:14.8f}\n")
        fh.write("BEGIN_BLOCK_DATAGRID_3D\nCATRINA\n")
        for nm, V in fields.items():
            V = np.asarray(V, float)
            n = V.shape
            fh.write(f"BEGIN_DATAGRID_3D_{nm}\n{n[0]} {n[1]} {n[2]}\n")
            fh.write(" ".join(f"{q * BOHR_A:.8f}" for q in origin) + "\n")
            for k, a in enumerate(axes):
                span = np.asarray(a) * (n[k] - 1) * BOHR_A
                fh.write(" ".join(f"{q:.8f}" for q in span) + "\n")
            flat = np.transpose(V, (2, 1, 0)).reshape(-1)       # x fastest
            for i in range(0, flat.size, 6):
                fh.write(" ".join(f"{q:.8e}" for q in flat[i:i + 6]) + "\n")
            fh.write("END_DATAGRID_3D\n")
        fh.write("END_BLOCK_DATAGRID_3D\n")
    return Path(path)


def write_vti(path, origin, axes, fields: dict):
    """VTK XML ImageData (.vti, ParaView's native regular-grid format), several scalar fields, binary-free
    ASCII so any VTK reader opens it. Bohr."""
    first = np.asarray(next(iter(fields.values())))
    n = first.shape
    sp = [float(axes[k][k]) for k in range(3)]
    with open(path, "w") as fh:
        fh.write('<?xml version="1.0"?>\n<VTKFile type="ImageData" version="0.1" byte_order="LittleEndian">\n')
        fh.write(f'<ImageData WholeExtent="0 {n[0] - 1} 0 {n[1] - 1} 0 {n[2] - 1}" '
                 f'Origin="{origin[0]:.8e} {origin[1]:.8e} {origin[2]:.8e}" Spacing="{sp[0]:.8e} {sp[1]:.8e} {sp[2]:.8e}">\n')
        fh.write(f'<Piece Extent="0 {n[0] - 1} 0 {n[1] - 1} 0 {n[2] - 1}">\n<PointData Scalars="{next(iter(fields))}">\n')
        for nm, V in fields.items():
            flat = np.transpose(np.asarray(V, float), (2, 1, 0)).reshape(-1)
            fh.write(f'<DataArray type="Float64" Name="{nm}" format="ascii">\n')
            for i in range(0, flat.size, 6):
                fh.write(" ".join(f"{q:.8e}" for q in flat[i:i + 6]) + "\n")
            fh.write("</DataArray>\n")
        fh.write("</PointData>\n</Piece>\n</ImageData>\n</VTKFile>\n")
    return Path(path)


def write_vts_plane(path, pm):
    """VTK XML StructuredGrid (.vts) of a plane map with all its grids (ParaView)."""
    o = np.asarray(pm["origin_bohr"], float)
    u, v = np.asarray(pm["u"], float), np.asarray(pm["v"], float)
    x, y = np.asarray(pm["x_bohr"], float), np.asarray(pm["y_bohr"], float)
    X, Y = np.meshgrid(x, y)
    P = (o[None, None] + X[..., None] * u + Y[..., None] * v).reshape(-1, 3)
    nx, ny = len(x), len(y)
    with open(path, "w") as fh:
        fh.write('<?xml version="1.0"?>\n<VTKFile type="StructuredGrid" version="0.1" byte_order="LittleEndian">\n')
        fh.write(f'<StructuredGrid WholeExtent="0 {nx - 1} 0 {ny - 1} 0 0">\n<Piece Extent="0 {nx - 1} 0 {ny - 1} 0 0">\n')
        fh.write('<Points>\n<DataArray type="Float64" NumberOfComponents="3" format="ascii">\n')
        fh.write("".join(f"{p[0]:.8e} {p[1]:.8e} {p[2]:.8e}\n" for p in P))
        fh.write("</DataArray>\n</Points>\n<PointData>\n")
        from catrina.planeio import grids as _grids
        for nm, g in _grids(pm).items():         # decoded (a plane read back from .cplane.npz/.json stores them encoded)
            fh.write(f'<DataArray type="Float64" Name="{nm}" format="ascii">\n')
            fh.write("\n".join(f"{q:.8e}" for q in np.asarray(g, float).reshape(-1)) + "\n</DataArray>\n")
        fh.write("</PointData>\n</Piece>\n</StructuredGrid>\n</VTKFile>\n")
    return Path(path)


VOLUME_FORMATS = ("cube", "vti", "vtk", "dx", "xsf", "npz")
PLANE_FORMATS = ("npz", "csv", "vtk", "vts", "cube", "dat")


def safe_name(name):
    """A property name usable in file names and VTK/DX/XSF array names ('mo:homo-1' -> 'mo_homo-1')."""
    return "".join(ch if ch.isalnum() or ch in "-_+" else "_" for ch in str(name))


def save_volume(stem, origin, axes, fields: dict, atoms, formats=("cube", "vti")):
    from catrina import fieldops
    fields = {safe_name(k): v for k, v in fields.items()}
    files = []
    for f in formats:
        if f == "cube":
            for nm, V in fields.items():
                files.append(fieldops.write_cube(f"{stem}_{nm}.cube", origin, axes, V, atoms, nm))
        elif f == "vti":
            files.append(write_vti(f"{stem}.vti", origin, axes, fields))
        elif f == "vtk":
            for nm, V in fields.items():
                files.append(fieldops.save_cube_vtk(f"{stem}_{nm}.vtk", origin, axes, V, name=nm))
        elif f == "dx":
            for nm, V in fields.items():
                files.append(write_dx(f"{stem}_{nm}.dx", origin, axes, V, nm))
        elif f == "xsf":
            files.append(write_xsf(f"{stem}.xsf", origin, axes, fields, atoms))
        elif f == "npz":
            np.savez_compressed(f"{stem}.npz", origin_bohr=origin, axes_bohr=axes,
                                **{k: np.asarray(v) for k, v in fields.items()})
            files.append(Path(f"{stem}.npz"))
        else:
            raise ValueError(f"unknown volume format {f!r} ({', '.join(VOLUME_FORMATS)})")
    return files


def save_plane(stem, pm, atoms, formats=("npz", "csv", "vtk")):
    from catrina import fieldops, planeio
    pm = {**pm, "grids": {safe_name(k): v for k, v in pm["grids"].items()},
          "units": {safe_name(k): v for k, v in pm.get("units", {}).items()}}
    files = []
    for f in formats:
        if f == "npz":
            files.append(planeio.save_npz(pm, f"{stem}.cplane.npz", atoms=[[s, list(r)] for s, r in atoms]))
        elif f == "csv":
            files.append(planeio.save_csv(pm, f"{stem}.csv"))
        elif f == "vtk":
            files.append(fieldops.save_plane_vtk(pm, f"{stem}.vtk", atoms=atoms))
        elif f == "vts":
            files.append(write_vts_plane(f"{stem}.vts", pm))
        elif f == "cube":
            for nm in pm["grids"]:
                files.append(planeio.save_cube(pm, f"{stem}_{nm}.cube", nm, atoms))
        elif f == "dat":
            for nm in pm["grids"]:
                files.append(planeio.save_dat(pm, f"{stem}_{nm}.dat", nm))
        else:
            raise ValueError(f"unknown plane format {f!r} ({', '.join(PLANE_FORMATS)})")
    return files


# ---------------------------------------------------------------------------------------------- WFX / WFN export
def _primitive_expansion(mol, C, occ, energies):
    """Records (spin, index, tag, occupation, energy, coefficients on the Cartesian AOs) and the primitive table of
    the Cartesian copy of ``mol`` (AIMAll primitive types up to h)."""
    from catrina.engine import core as E
    emol = mol.copy()
    emol.cart = True
    emol.build(False, False)
    T = np.eye(mol.nao_nr()) if mol.cart else mol.cart2sph_coeff()
    unr = len(C) == 2
    recs = []
    for s, (c, o, e) in enumerate(zip(C, occ, energies or [None] * len(C))):
        spin = ("Alpha", "Beta")[s] if unr else "Alpha and Beta"
        e = np.zeros(len(o)) if e is None else e
        for i in np.nonzero(np.asarray(o) > 1e-10)[0]:
            recs.append((spin, int(i), "", float(o[i]), float(e[i]), T @ np.asarray(c)[:, i]))
    prim = E._wfn_primitive_table(emol)
    return emol, recs, prim


def write_wfx(path, mol, C, occ, energies=None, energy=0.0, title="CATRINA", virial=None):
    """AIMAll WFX file (also read by Multiwfn, Critic2, IOData, Horton) of real orbitals: restricted orbitals are
    written once with spin type 'Alpha and Beta', unrestricted ones as 'Alpha' then 'Beta'."""
    emol, recs, prim = _primitive_expansion(mol, C, occ, energies)
    Cp = np.asarray([r[5] for r in recs]) @ prim["P"]
    occs = np.asarray([r[3] for r in recs])
    nel = float(occs.sum())
    na = float(sum(r[3] for r in recs if r[0] == "Alpha")) + 0.5 * float(sum(r[3] for r in recs
                                                                           if r[0] == "Alpha and Beta"))
    nb = nel - na

    def blk(vals, per, f):
        vals = list(vals)
        return "\n".join(" ".join(f.format(v) for v in vals[i:i + per]) for i in range(0, len(vals), per))
    nat = mol.natm
    with open(path, "w", encoding="utf-8") as fh:
        def tag(t, body):
            fh.write(f"<{t}>\n{body}\n</{t}>\n")
        tag("Title", title)
        tag("Keywords", "GTO")
        tag("Number of Nuclei", str(nat))
        tag("Number of Occupied Molecular Orbitals", str(len(recs)))
        tag("Number of Perturbations", "0")
        tag("Nuclear Names", "\n".join(f"{mol.atom_pure_symbol(i)}{i + 1}" for i in range(nat)))
        tag("Atomic Numbers", "\n".join(str(int(round(mol.atom_charge(i)))) for i in range(nat)))
        tag("Nuclear Charges", "\n".join(f"{float(mol.atom_charge(i)): .14E}" for i in range(nat)))
        tag("Nuclear Cartesian Coordinates", "\n".join(" ".join(f"{x: .14E}" for x in r) for r in mol.atom_coords()))
        tag("Net Charge", str(int(round(sum(mol.atom_charges()) - nel))))
        tag("Number of Electrons", str(int(round(nel))))
        tag("Number of Alpha Electrons", str(int(round(na))))
        tag("Number of Beta Electrons", str(int(round(nb))))
        tag("Electronic Spin Multiplicity", str(int(round(na - nb)) + 1))
        tag("Number of Core Electrons", "0")
        tag("Number of Primitives", str(len(prim["centers"])))
        tag("Primitive Centers", blk(prim["centers"], 10, "{:d}"))
        tag("Primitive Types", blk(prim["types"], 10, "{:d}"))
        tag("Primitive Exponents", blk(prim["exps"], 5, "{: .14E}"))
        tag("Molecular Orbital Occupation Numbers", "\n".join(f"{o: .14E}" for o in occs))
        tag("Molecular Orbital Energies", "\n".join(f"{r[4]: .14E}" for r in recs))
        tag("Molecular Orbital Spin Types", "\n".join(r[0] for r in recs))
        fh.write("<Molecular Orbital Primitive Coefficients>\n")
        for i in range(len(recs)):
            fh.write(f"<MO Number>\n{i + 1}\n</MO Number>\n{blk(Cp[i], 5, '{: .14E}')}\n")
        fh.write("</Molecular Orbital Primitive Coefficients>\n")
        tag("Energy", f"{float(energy): .14E}")
        tag("Virial Ratio (-V/T)", f"{float(virial if virial is not None else 2.0): .14E}")
    return {"file": str(path), "orbitals": len(recs), "primitives": int(len(prim["centers"])),
            "ao_reproduction_error": prim["ao_reproduction_error"]}


def write_wfn(path, mol, C, occ, energies=None, energy=0.0, title="CATRINA", virial=None):
    """AIMPAC WFN file (AIMAll, AIM2000, Multiwfn, Critic2, DGrid, NCIPLOT). Primitive types up to g (WFN limit);
    unrestricted files list the alpha orbitals first, then the beta ones (as Gaussian's output=wfn)."""
    emol, recs, prim = _primitive_expansion(mol, C, occ, energies)
    if np.max(prim["types"]) > 35:
        raise ValueError("WFN holds primitives up to g; this basis has h functions (write a WFX file)")
    Cp = np.asarray([r[5] for r in recs]) @ prim["P"]

    def f14(x):
        return f"{x:14.7E}".replace("E", "D")
    with open(path, "w", encoding="ascii") as fh:
        fh.write(f"{title[:80]}\n")
        fh.write(f"GAUSSIAN {len(recs):14d} MOL ORBITALS {len(prim['centers']):6d} PRIMITIVES {mol.natm:8d} NUCLEI\n")
        for i, r in enumerate(mol.atom_coords()):
            fh.write(f"  {mol.atom_pure_symbol(i):<2s}{i + 1:4d}    (CENTRE{i + 1:3d}) {r[0]:12.8f}{r[1]:12.8f}"
                     f"{r[2]:12.8f}  CHARGE ={float(mol.atom_charge(i)):5.1f}\n")
        for i in range(0, len(prim["centers"]), 20):
            fh.write("CENTRE ASSIGNMENTS  " + "".join(f"{c:3d}" for c in prim["centers"][i:i + 20]) + "\n")
        for i in range(0, len(prim["types"]), 20):
            fh.write("TYPE ASSIGNMENTS    " + "".join(f"{c:3d}" for c in prim["types"][i:i + 20]) + "\n")
        for i in range(0, len(prim["exps"]), 5):
            fh.write("EXPONENTS " + "".join(f14(x) for x in prim["exps"][i:i + 5]) + "\n")
        for k, r in enumerate(recs):
            fh.write(f"MO{k + 1:5d}     MO 0.0        OCC NO = {r[3]:12.8f}  ORB. ENERGY ={r[4]:12.6f}\n")
            row = Cp[k]
            for i in range(0, len(row), 5):
                fh.write("".join(f"{x:16.8E}".replace("E", "D") for x in row[i:i + 5]) + "\n")
        fh.write("END DATA\n")
        fh.write(f" THE SCF ENERGY = {float(energy):20.12f} THE VIRIAL(-V/T)= {float(virial or 2.0):12.8f}\n")
    return {"file": str(path), "orbitals": len(recs), "primitives": int(len(prim["centers"]))}
