"""Blender renders of CATRINA results with the engine of ALEBRIJE (--render blender).

Isosurfaces of orbitals, densities and their descriptors (rho, Laplacian, ELF, LOL, NCI) and the induced
current density are rendered with Blender's path tracer (Cycles) in Full HD or 4K, in the look of ALEBRIJE 5.2:
molecules drawn by blmol, positive lobes teal (#008E94), negative lobes wine, Principled surfaces, a ring of
point lights. CATRINA builds the geometry (marching cubes on its own grids, streamlines of the current) and
writes a job (JSON + NPZ); Blender only draws it, so the same job runs with

    * the bpy module of a Python 3.13 with `pip install bpy` (CATRINA-cluster installs it in blender/), or
    * a Blender executable (3.3 LTS or newer) in background mode.

Whenever this renderer is used, cite ALEBRIJE (the log says so and the citation list of the run includes it):

    Y. Barrera, C. A. S. Jimenez-Rosas, J. I. Salazar-Barrientos, T. Rocha-Rinza, J. S. M. Anderson,
    "ALEBRIJE: Watching Where Molecules React as Electrons Flow In and Out", J. Comput. Chem. (submitted, 2026).

and Blender and blmol (C. S. Hartley, github.com/scotthartley/blmol, MIT licence).

Where Blender is looked for, in order:
    CATRINA_BLENDER          a blender executable, or a python whose `import bpy` works
    FUKUI_BLENDER            the variable of ALEBRIJE
    ALEBRIJE's choice        ~/.config/alebrije/config.json, %APPDATA%/ALEBRIJE/config.json ("blender")
    $CATRINA_HOME/blender    the render environment of CATRINA-cluster (blender/bin/python: Python 3.13 + bpy;
                             blender/bin/blender: Blender 3.3 LTS where glibc < 2.28, e.g. Miztli)
    this Python              if it can import bpy
    PATH, then the usual folders (/opt/blender*, ~/blender*, /snap/bin, /Applications, Program Files)
"""
from __future__ import annotations

import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

BOHR_A = 0.529177210903
HERE = Path(__file__).resolve().parent
SCENE_SCRIPT = HERE / "blender_scene.py"

CITATION = ("Y. Barrera, C. A. S. Jimenez-Rosas, J. I. Salazar-Barrientos, T. Rocha-Rinza, J. S. M. Anderson, "
            "\"ALEBRIJE: Watching Where Molecules React as Electrons Flow In and Out\", J. Comput. Chem. "
            "(submitted, 2026)")
CITE_NOTE = ("3D images rendered with the Blender engine of ALEBRIJE. Please cite: " + CITATION
             + "; Blender (Blender Foundation, www.blender.org) and blmol (C. S. Hartley, "
               "github.com/scotthartley/blmol).")

RESOLUTIONS = {"hd": (1280, 720), "fhd": (1920, 1080), "1080p": (1920, 1080), "qhd": (2560, 1440),
               "4k": (3840, 2160), "uhd": (3840, 2160), "2160p": (3840, 2160)}

# ALEBRIJE 5.2 colours (linear RGB, as Blender takes them)
TEAL = (0.0, 0.556, 0.580)          # positive lobes, #008E94
WINE = (0.220, 0.020, 0.060)        # negative lobes
VIOLET = (0.30, 0.10, 0.50)
GLASS = (0.55, 0.75, 0.95)
GOLD = (0.80, 0.50, 0.08)
DIATROPIC = (0.05, 0.30, 0.95)      # current circulating clockwise seen from the tip of B (aromatic sense)
PARATROPIC = (0.95, 0.12, 0.08)

_FOUND = {}


# ------------------------------------------------------------------------------------------------ Blender
def blender_env(kind="executable", base=None):
    """The environment Blender runs in. CATRINA's wrappers (and a cluster's modules) put their own Python and
    libraries on PYTHONPATH/PYTHONHOME/LD_LIBRARY_PATH (MKL of block2, gcc/python modules on Miztli); Blender's
    own Python 3.10/3.13 and its bundled libraries must not see them, or it does not start. The Blender
    wrappers of CATRINA-cluster add the libraries they need (blender/libs/lib) themselves."""
    env = dict(os.environ if base is None else base)
    for k in list(env):
        if k.startswith("PYTHON") or k in ("LD_PRELOAD", "VIRTUAL_ENV", "CONDA_PREFIX"):
            env.pop(k, None)
    if kind == "executable":
        env.pop("LD_LIBRARY_PATH", None)
    else:
        keep = [d for d in env.get("LD_LIBRARY_PATH", "").split(":") if d and not d.rstrip("/").endswith("/venv/lib")]
        if keep:
            env["LD_LIBRARY_PATH"] = ":".join(keep)
        else:
            env.pop("LD_LIBRARY_PATH", None)
    return env


def _probe(cmd, kind, why=None):
    """Version string of a candidate, or None (the reason goes to why, a list, when given)."""
    try:
        if kind == "module":
            p = subprocess.run([cmd, "-I", "-c", "import bpy, sys; sys.stdout.write(bpy.app.version_string)"],
                               capture_output=True, text=True, timeout=180, env=blender_env("module"))
            if p.returncode == 0 and p.stdout.strip():
                return p.stdout.strip().splitlines()[-1]
        else:
            # one thread for the version check: login nodes limit the threads of a user (Miztli: Blender 3.3
            # stopped with 'std::system_error: Resource temporarily unavailable' while starting its thread pool)
            env = dict(blender_env("executable"), OMP_NUM_THREADS="1", TBB_NUM_THREADS="1")
            for args in (["-t", "1", "--background", "--factory-startup", "--version"],
                         ["--background", "--factory-startup", "--version"]):
                p = subprocess.run([cmd] + args, capture_output=True, text=True, timeout=180, env=env)
                for line in p.stdout.splitlines():
                    if line.startswith("Blender "):
                        return line.split()[1]
        if why is not None:
            tail = (p.stderr or p.stdout or "").strip().splitlines()[-3:]
            hint = ""
            if "Resource temporarily unavailable" in (p.stderr or ""):
                hint = (" [this node does not let it start more threads (ulimit -u); on a cluster the compute "
                        "nodes usually do: the campaigns check it there with a short job]")
            why.append(f"exit {p.returncode}: " + " | ".join(tail)[:400] + hint)
    except subprocess.TimeoutExpired:
        if why is not None:
            why.append("no answer in 180 s (a slow file system on the first start? run it again)")
    except (OSError, subprocess.SubprocessError, IndexError) as exc:
        if why is not None:
            why.append(f"{type(exc).__name__}: {exc}")
    return None


def _candidates():
    env = os.environ
    for var in ("CATRINA_BLENDER", "FUKUI_BLENDER"):
        if env.get(var):
            yield env[var], var
    for cfg in (Path.home() / ".config" / "alebrije" / "config.json",
                Path(env.get("APPDATA", str(Path.home()))) / "ALEBRIJE" / "config.json"):
        try:
            b = json.loads(cfg.read_text()).get("blender")
            if b:
                yield b, f"ALEBRIJE ({cfg})"
        except (OSError, ValueError, AttributeError):
            pass
    homes = [env.get("CATRINA_HOME", "")] + [str(p) for p in Path(sys.prefix).parents][:2]
    for h in homes:
        if h:
            for py in ("blender/bin/python", "blender/bin/blender", "blender/venv/bin/python",
                       "blender/venv/Scripts/python.exe"):
                if (Path(h) / py).exists():
                    yield str(Path(h) / py), "CATRINA render environment"
    yield sys.executable, "this Python"
    w = shutil.which("blender")
    if w:
        yield w, "PATH"
    pats = ["/opt/blender*/blender", str(Path.home() / "blender*" / "blender"), "/snap/bin/blender",
            "/usr/local/blender*/blender", "/Applications/Blender.app/Contents/MacOS/Blender",
            r"C:\Program Files\Blender Foundation\Blender*\blender.exe"]
    for pat in pats:
        for p in sorted(glob.glob(pat), reverse=True):
            yield p, "usual folder"


def find_blender(refresh=False):
    """{'cmd', 'kind' ('module'|'executable'), 'version', 'source'} of the first Blender that works, or None."""
    if "hit" in _FOUND and not refresh:
        return _FOUND["hit"]
    hit = None
    seen = set()
    tried = []
    for cmd, src in _candidates():
        if not cmd or cmd in seen or not (os.path.exists(cmd) or shutil.which(cmd)):
            continue
        seen.add(cmd)
        name = os.path.basename(cmd).lower()
        kind = "module" if name.startswith("python") else "executable"
        why = []
        v = _probe(cmd, kind, why)
        if v is None and kind == "executable" and src != "PATH":
            v2 = _probe(cmd, "module")
            if v2:
                kind, v = "module", v2
        if v:
            hit = {"cmd": cmd, "kind": kind, "version": v, "source": src}
            break
        if src != "this Python":
            tried.append({"cmd": cmd, "source": src, "kind": kind, "why": "; ".join(why) or "no Blender version"})
    _FOUND["hit"] = hit
    _FOUND["tried"] = tried
    return hit


def tried_candidates():
    """The candidates find_blender tried and why each did not work (for catrina-render check)."""
    return list(_FOUND.get("tried", []))


def require_blender():
    b = find_blender()
    if b is None:
        raise RuntimeError("Blender was not found. Install it (CATRINA-cluster: bash CATRINA_v1.0_cluster.sh installs "
                           "the bpy module in catrina-cluster/blender; desktop: blender.org or `catrina-render "
                           "install`) or point CATRINA_BLENDER to a blender executable or to a python that can "
                           "`import bpy`. `catrina-render check` shows what is found.")
    return b


def threads_default():
    for v in ("CATRINA_RENDER_THREADS", "LSB_DJOB_NUMPROC", "SLURM_CPUS_PER_TASK", "OMP_NUM_THREADS"):
        try:
            n = int(os.environ.get(v, ""))
            if n > 0:
                return n
        except ValueError:
            pass
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except AttributeError:
        return max(1, os.cpu_count() or 1)


def resolution(spec):
    s = str(spec or "4k").lower()
    if s in RESOLUTIONS:
        return RESOLUTIONS[s]
    w, _, h = s.partition("x")
    return int(w), int(h)


def cite(log=print):
    log(CITE_NOTE)


# ------------------------------------------------------------------------------------------------ geometry
COVALENT_A = None


def _covalent(z):
    global COVALENT_A
    if COVALENT_A is None:
        from pyscf.data import radii
        COVALENT_A = np.asarray(radii.COVALENT) * BOHR_A
    return float(COVALENT_A[int(z)]) if int(z) < len(COVALENT_A) else 1.5


def molecule_spec(Z, X_bohr, bonds=None, style=None):
    """atoms (Z, x, y, z in A) and bonds (covalent radii x 1.25 unless given)."""
    X = np.asarray(X_bohr, float) * BOHR_A
    Z = [int(z) for z in Z]
    if bonds is None:
        bonds = []
        for i in range(len(Z)):
            for j in range(i + 1, len(Z)):
                if np.linalg.norm(X[i] - X[j]) < 1.25 * (_covalent(Z[i]) + _covalent(Z[j])):
                    bonds.append((i, j, 1))
    return {"atoms": [[z, *map(float, x)] for z, x in zip(Z, X)], "bonds": [list(map(int, b)) for b in bonds],
            "style": style or {}}


def enclosed_isovalue(V, frac=0.85, density=False):
    """Isovalue whose surface encloses ``frac`` of the orbital density (|psi|^2, or the density itself), the
    'automatic size of the lobes' of ALEBRIJE."""
    a = np.abs(np.asarray(V, float)).ravel()
    w = a if density else a * a
    o = np.argsort(a)[::-1]
    c = np.cumsum(w[o])
    if c[-1] <= 0:
        return 0.0
    k = int(np.searchsorted(c, frac * c[-1]))
    return float(a[o[min(k, len(o) - 1)]])


def _taubin(verts, faces, n=6, lam=0.5, mu=-0.53):
    """Taubin smoothing (no shrinking) of a marching-cubes mesh: removes the voxel terraces."""
    import scipy.sparse as sp
    nv = len(verts)
    i = np.concatenate([faces[:, 0], faces[:, 1], faces[:, 2], faces[:, 1], faces[:, 2], faces[:, 0]])
    j = np.concatenate([faces[:, 1], faces[:, 2], faces[:, 0], faces[:, 0], faces[:, 1], faces[:, 2]])
    A = sp.csr_matrix((np.ones(len(i)), (i, j)), shape=(nv, nv))
    A.data[:] = 1.0
    deg = np.asarray(A.sum(1)).ravel()
    deg[deg == 0] = 1
    W = sp.diags(1.0 / deg) @ A
    v = verts.copy()
    for _ in range(n):
        v = v + lam * (W @ v - v)
        v = v + mu * (W @ v - v)
    return v


def iso_mesh(V, origin, axes, level, upsample=2, smooth=6, mask=None):
    """(verts in A, faces) of the surface V = level on the grid origin + i*axes[0] + j*axes[1] + k*axes[2]
    (bohr). The grid is refined by cubic interpolation (upsample) before marching cubes, then Taubin-smoothed.
    ``mask``: values outside it are pushed away from the level (NCI: only where the density is small)."""
    from skimage import measure
    V = np.asarray(V, float)
    axes = np.asarray(axes, float)
    if mask is not None:
        V = np.where(mask, V, (level + abs(level) + 1.0) if level >= 0 else (level - abs(level) - 1.0))
    n0 = np.array(V.shape, float)
    # clip far from the level first: steep fields (the Laplacian near nuclei, ~1e4 au) would make the cubic
    # refinement ring over the whole grid
    w = 4.0 * max(abs(level), 1e-6)
    V = np.clip(V, level - w, level + w)
    if upsample and upsample > 1 and max(V.shape) < 220:
        from scipy import ndimage
        V = ndimage.zoom(V, float(upsample), order=3 if mask is None else 1, mode="nearest", grid_mode=False)
    if not np.all(np.isfinite(V)):
        raise RuntimeError("isosurface: the field has non-finite values")
    if not (np.nanmin(V) < level < np.nanmax(V)):
        return None                                               # no crossing of the level in the box
    try:
        vi, faces, _n, _v = measure.marching_cubes(V, level=level, allow_degenerate=False)
    except (ValueError, RuntimeError) as exc:                     # the level is inside the range: a real failure
        raise RuntimeError(f"isosurface at {level:g} failed: {exc}") from exc
    shape = np.array(V.shape, float)
    idx = vi * (n0 - 1) / np.maximum(shape - 1, 1)               # back to the indices of the original grid
    if smooth:
        idx = _taubin(idx, faces, n=int(smooth))
    X = (np.asarray(origin, float)[None] + idx @ axes) * BOHR_A
    return X.astype(np.float32), faces.astype(np.int32)


def nci_colors(verts_A, origin, axes, sl2rho, lim=0.05):
    """RGBA per vertex: sign(lambda2) rho on [-lim, lim] blue (attractive) - green (van der Waals) - red."""
    from scipy import ndimage
    axes = np.asarray(axes, float)
    idx = np.linalg.solve(axes.T, (np.asarray(verts_A, float) / BOHR_A - np.asarray(origin, float)).T)
    v = ndimage.map_coordinates(np.asarray(sl2rho, float), idx, order=1, mode="nearest")
    t = np.clip((v + lim) / (2 * lim), 0, 1)
    # NCIPLOT/VMD BGR scale
    r = np.clip(2 * t - 1, 0, 1)
    b = np.clip(1 - 2 * t, 0, 1)
    g = 1 - r - b
    c = np.stack([r, g, b, np.ones_like(t)], 1) ** 1.0
    return (c ** 2.2).astype(np.float32)                         # sRGB-like colours to linear


# ------------------------------------------------------------------------------------------------ camera
def _frame_axes(P):
    """Right, up, back unit vectors that show the points broadside: the longest extent across the image, the
    second up, a three-quarter view (ALEBRIJE-like) along the thinnest one."""
    P = np.asarray(P, float)
    c = P.mean(0)
    Q = P - c
    if len(P) >= 2 and np.linalg.norm(Q) > 1e-6:
        _u, _s, Vt = np.linalg.svd(Q, full_matrices=False)
        a1 = Vt[0]
        rest = [v for v in Vt[1:]]
        while len(rest) < 2:
            best = None
            for t in np.eye(3):
                t = t.copy()
                for v in rest + [a1]:
                    t -= (t @ v) * v
                if best is None or np.linalg.norm(t) > np.linalg.norm(best):
                    best = t
            rest.append(best / np.linalg.norm(best))
        a2, a3 = rest[0], rest[1]
        if _s.size < 2 or _s[1] < 1e-3 * max(_s[0], 1e-9):       # linear: up = world y or x, view along the other
            w = np.array([0.0, 1.0, 0.0]) if abs(a1[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
            a3 = w - (w @ a1) * a1
            a3 /= np.linalg.norm(a3)
            a2 = np.cross(a3, a1)
    else:
        a1, a2, a3 = np.eye(3)
    if a1 @ np.array([1.0, 1.0, 1.0]) < 0:
        a1 = -a1
    back = a3 + 0.42 * a2 + 0.18 * a1                               # three-quarter view
    back /= np.linalg.norm(back)
    right = a1 - (a1 @ back) * back
    right /= np.linalg.norm(right)
    up = np.cross(back, right)
    return c, right, up, back


def camera_matrix(points_A, resolution_wh, lens=70.0, margin=0.86, axes=None, distance=None, orient_points=None):
    """4x4 camera-to-world matrix (Blender camera looks along -Z, Y up) that frames all points; the view
    direction comes from orient_points (the nuclei: every image of one molecule is seen from the same side)."""
    P = np.asarray(points_A, float).reshape(-1, 3)
    if axes is None:
        O = P if orient_points is None else np.asarray(orient_points, float).reshape(-1, 3)
        c, right, up, back = _frame_axes(O)
        c = 0.5 * (P.min(0) + P.max(0)) if orient_points is not None else c
    else:
        c, right, up, back = axes
    w, h = resolution_wh
    th = 18.0 / lens * margin                                         # tan of the half field (36 mm sensor)
    tv = th * h / w
    Q = P - c
    x, y, z = Q @ right, Q @ up, Q @ back
    d = distance if distance is not None else float(np.max(np.maximum(np.abs(x) / th, np.abs(y) / tv) + z))
    d = max(d, 1.0)
    M = np.eye(4)
    M[:3, 0], M[:3, 1], M[:3, 2] = right, up, back
    M[:3, 3] = c + back * d
    return M, (c, right, up, back), d


def orbit(axes, distance, n, degrees=360.0, tilt=0.0):
    """n camera matrices on a circle around the 'up' axis of a framing."""
    c, right, up, back = axes
    out = []
    for k in range(n):
        a = np.radians(degrees) * k / n
        b = np.cos(a) * back + np.sin(a) * right
        r = np.cos(a) * right - np.sin(a) * back
        M = np.eye(4)
        M[:3, 0], M[:3, 1], M[:3, 2] = r, up, b
        M[:3, 3] = c + b * distance
        out.append(M)
    return np.array(out)


# ------------------------------------------------------------------------------------------------ the job
class Job:
    """Scenes to render in one Blender process (Blender starts once for all of them)."""

    def __init__(self, folder, resolution_spec="4k", samples=None, background="white", threads=None):
        self.folder = Path(folder).resolve()
        self.folder.mkdir(parents=True, exist_ok=True)
        self.res = resolution(resolution_spec)
        big = self.res[0] * self.res[1] > 2.5e6
        self.samples = int(samples or (48 if big else 64))
        self.background = background
        self.threads = int(threads or threads_default())
        self.scenes = []
        self.arrays = {}

    def _arr(self, a, dtype=None):
        k = "a%d" % len(self.arrays)
        self.arrays[k] = np.asarray(a, dtype) if dtype else np.asarray(a)
        return k

    def scene(self, name, output, molecule=None, surfaces=(), curves=(), particles=(), frame_points=None,
              film=None, resolution_spec=None, samples=None, lens=70.0, blend=False):
        """surfaces: dicts with verts, faces (arrays) and the material (color, alpha, roughness, metallic,
        colors per vertex); curves: dicts with lines (list of (n,3) A), closed, radius, color, emission."""
        res = resolution(resolution_spec) if resolution_spec else self.res
        output = Path(output).resolve()
        sc = {"name": name, "output": str(output), "resolution": list(res), "background": self.background,
              "samples": int(samples or self.samples), "lens": lens, "meshes": [], "curves": [], "particles": []}
        pts = []
        if molecule:
            sc["molecule"] = molecule
            pts += [a[1:] for a in molecule["atoms"]]
        for s in surfaces:
            m = {k: v for k, v in s.items() if k not in ("verts", "faces", "colors")}
            m["verts"] = self._arr(s["verts"], np.float32)
            m["faces"] = self._arr(s["faces"], np.int32)
            if s.get("colors") is not None:
                m["colors"] = self._arr(s["colors"], np.float32)
                m["vertex_colors"] = True
            sc["meshes"].append(m)
            v = np.asarray(s["verts"])
            if float(s.get("alpha", 1.0)) > 0.1 and len(v):
                pts += list(v[:: max(1, len(v) // 4000)])
        for c in curves:
            lines = [np.asarray(L, float) for L in c["lines"] if len(L) >= 2]
            if not lines:
                continue
            m = {k: v for k, v in c.items() if k not in ("lines", "closed")}
            m["points"] = self._arr(np.vstack(lines), np.float32)
            m["counts"] = self._arr([len(L) for L in lines], np.int32)
            m["closed"] = self._arr(np.asarray(c.get("closed", [False] * len(lines)), bool))
            sc["curves"].append(m)
            pts += list(np.vstack(lines)[:: max(1, sum(map(len, lines)) // 3000)])
        for p in particles:
            m = {k: v for k, v in p.items() if k != "positions"}
            P = np.asarray(p["positions"], np.float32)
            m["positions"] = self._arr(P)
            m["n"] = int(P.shape[1])
            sc["particles"].append(m)
        if frame_points is not None:
            pts = list(np.asarray(frame_points, float).reshape(-1, 3))
        if not pts:
            pts = [[0.0, 0.0, 0.0]]
        orient = [a[1:] for a in molecule["atoms"]] if molecule else None
        M, axes, dist = camera_matrix(pts, res, lens=lens, orient_points=orient)
        sc["camera"] = M.tolist()
        P = np.asarray(pts, float)
        sc["center"] = axes[0].tolist()
        sc["size"] = float(np.ptp(P, axis=0).max()) if len(P) > 1 else 3.0
        if film:
            nf = int(film["frames"])
            sc["film"] = {"n": nf, "frames": str(output.parent / (output.stem + "_frames"))}
            if film.get("orbit", True):
                sc["film"]["cameras"] = self._arr(orbit(axes, dist, nf, film.get("degrees", 360.0)))
            sc["film_meta"] = film
        if blend:
            sc["blend"] = str(Path(output).with_suffix(".blend"))
        self.scenes.append(sc)
        return sc

    def _scene_hash(self, sc):
        """SHA-256 of what a film frame depends on: the scene description (geometry keys, materials, camera,
        resolution, samples) and the bytes of every array it uses. Frames left by a cut run are reused only when
        the hash written next to them is this one."""
        h = hashlib.sha256()
        desc = {k: v for k, v in sc.items() if k not in ("film_meta",)}
        desc = dict(desc, film={k: v for k, v in sc["film"].items() if k not in ("frames", "hash")})
        txt = json.dumps(desc, sort_keys=True, default=str)
        h.update(txt.encode())
        h.update(repr((tuple(self.res), self.samples)).encode())
        for k in sorted(self.arrays):
            if json.dumps(k) in txt:
                a = np.ascontiguousarray(self.arrays[k])
                h.update(k.encode()); h.update(str(a.dtype).encode()); h.update(repr(a.shape).encode())
                h.update(a.tobytes())
        return h.hexdigest()

    def run(self, log=print, timeout=None):
        """Render every scene; returns {name: output path} of what was written (films encoded to MP4)."""
        if not self.scenes:
            return {}
        b = require_blender()
        tag = f"{os.getpid()}_{int(time.time() * 1000) % 10 ** 8}"
        jp = self.folder / f".render_{tag}.json"
        ap = self.folder / f".render_{tag}.npz"
        rp = self.folder / f".render_{tag}_report.json"
        np.savez(ap, **self.arrays)
        for s in self.scenes:
            if s.get("film"):
                s["film"]["hash"] = self._scene_hash(s)
        job = {"threads": self.threads, "arrays": str(ap), "report": str(rp),
               "scenes": [{k: v for k, v in s.items() if k != "film_meta"} for s in self.scenes]}
        jp.write_text(json.dumps(job))
        if b["kind"] == "module":
            cmd = [b["cmd"], "-I", str(SCENE_SCRIPT), str(jp)]
        else:
            cmd = [b["cmd"], "--background", "--factory-startup", "--python-exit-code", "1", "--python",
                   str(SCENE_SCRIPT), "--", str(jp)]
        t0 = time.time()
        log(f"Blender {b['version']} ({b['kind']}, {b['source']}): {len(self.scenes)} scene(s), "
            f"{self.res[0]}x{self.res[1]}, {self.samples} samples, {self.threads} threads")
        env = blender_env(b["kind"])
        # Blender's user folders next to the images, not in $HOME (a full home quota, e.g. Miztli, must not matter)
        ub = self.folder / ".blender_user"
        for k in ("BLENDER_USER_RESOURCES", "BLENDER_USER_CONFIG", "BLENDER_USER_SCRIPTS", "BLENDER_USER_DATAFILES",
                  "BLENDER_USER_EXTENSIONS"):
            env.setdefault(k, str(ub / k.split("_")[-1].lower()))
        logf = self.folder / "blender_render.log"
        with open(logf, "a") as fh:
            fh.write(f"\n==== {time.strftime('%F %T')}  {' '.join(cmd)}\n")
            fh.flush()
            p = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env, timeout=timeout,
                               cwd=str(self.folder))
        out = {}
        try:
            self.report = json.loads(rp.read_text())
        except (OSError, ValueError):
            self.report = {"scenes": []}
        for rec in self.report.get("scenes", []):
            if rec.get("blend_error"):
                log(f"{rec['name']}: the .blend scene file was not written ({rec['blend_error']})")
        for s in self.scenes:
            if s.get("film"):
                fr = [f for f in sorted(Path(s["film"]["frames"]).glob("[0-9][0-9][0-9][0-9][0-9].png"))
                      if png_complete(f)]
                if len(fr) >= s["film"]["n"]:
                    meta = s.get("film_meta", {})
                    mp4 = encode_mp4(s["film"]["frames"], s["output"], fps=int(meta.get("fps", 24)),
                                     caption=meta.get("caption", ""), log=log)
                    if mp4:
                        out[s["name"]] = mp4
                        if not meta.get("keep_frames"):
                            shutil.rmtree(s["film"]["frames"], ignore_errors=True)
            elif Path(s["output"]).exists():
                out[s["name"]] = s["output"]
        for f in (jp, ap, rp):
            try:
                f.unlink()
            except OSError:
                pass
        shutil.rmtree(ub, ignore_errors=True)
        dt = time.time() - t0
        miss = [s["name"] for s in self.scenes if s["name"] not in out]
        log(f"Blender renders: {len(out)}/{len(self.scenes)} written in {dt:.0f} s"
            + (f"; not written: {', '.join(miss)} (see {logf})" if miss else ""))
        if p.returncode != 0 and not out:
            raise RuntimeError(f"Blender failed (exit code {p.returncode}); its output is in {logf}")
        cite(log)
        return out


def png_complete(path):
    """True when the file is a whole PNG: the 8-byte signature at the start and the IEND chunk at the end (a frame
    cut by a time limit or a full disk is not)."""
    try:
        with open(path, "rb") as fh:
            head = fh.read(8)
            fh.seek(0, 2)
            n = fh.tell()
            if n < 57:
                return False
            fh.seek(n - 12)
            tail = fh.read(12)
    except OSError:
        return False
    return head == b"\x89PNG\r\n\x1a\n" and tail[4:8] == b"IEND"


def _ffmpeg():
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return shutil.which("ffmpeg")


def encode_mp4(frames_dir, output, fps=24, caption="", log=print, crf=18):
    """H.264 MP4 (yuv420p, plays everywhere) of the PNG frames; a caption is drawn on every frame."""
    ff = _ffmpeg()
    frames = sorted(Path(frames_dir).glob("[0-9][0-9][0-9][0-9][0-9].png"))
    if not frames:
        return None
    if ff is None:
        log(f"(no FFmpeg: the frames stay in {frames_dir}; pip install imageio-ffmpeg)")
        return None
    from PIL import Image
    im0 = Image.open(frames[0])
    w, h = im0.size
    w2, h2 = w - w % 2, h - h % 2
    cmd = [ff, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w2}x{h2}", "-r", str(fps),
           "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf), "-pix_fmt", "yuv420p",
           "-movflags", "+faststart", str(output)]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    over = _caption_layer((w2, h2), caption) if caption else None
    for fp in frames:
        im = Image.open(fp).convert("RGB").crop((0, 0, w2, h2))
        if over is not None:
            im.paste(over, (0, 0), over)
        p.stdin.write(im.tobytes())
    p.stdin.close()
    p.wait()
    if p.returncode == 0 and Path(output).exists():
        log(f"film written: {output} ({len(frames)} frames, {fps} fps, {w2}x{h2})")
        return str(output)
    log(f"(FFmpeg failed for {output}: exit {p.returncode})")
    return None


def _font(size):
    from PIL import ImageFont
    try:
        import matplotlib
        f = Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans.ttf"
        return ImageFont.truetype(str(f), size)
    except Exception:
        return ImageFont.load_default()


def _caption_layer(size, text):
    from PIL import Image, ImageDraw
    w, h = size
    im = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    fs = max(14, h // 40)
    f = _font(fs)
    y = h - int(fs * 1.6) * (text.count("\n") + 1) - fs // 2
    for line in text.split("\n"):
        d.text((fs, y), line, font=f, fill=(40, 40, 40, 255))
        y += int(fs * 1.6)
    return im


def caption_png(path, text):
    """Draw a caption on a rendered PNG (in place)."""
    from PIL import Image
    im = Image.open(path).convert("RGBA")
    im.alpha_composite(_caption_layer(im.size, text))
    im.convert("RGB" if im.getextrema()[3][0] == 255 else "RGBA").save(path)
