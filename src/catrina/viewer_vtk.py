"""VTK scene builder for CATRINA (BSD-3 open-source VTK; optional dependency): molecules, critical points,
isosurfaces (flying edges / marching cubes), volume rendering and cut planes of Gaussian cube files, and
normal-mode or trajectory animations. Renders on screen (through gui.vtk_view) or off screen (EGL/OSMesa) to
PNG images, PNG frame series and animated GIFs (Pillow).

When VTK is not installed the GUI falls back to CATRINA's own QPainter viewer (gui.canvas3d); this module then
raises ImportError on use, and ``available()`` returns False.
"""
from __future__ import annotations

import numpy as np

BOHR_A = 0.529177210903
CPK = {"H": (0.95, 0.95, 0.95), "C": (0.35, 0.35, 0.35), "N": (0.19, 0.31, 0.97), "O": (0.90, 0.10, 0.10),
       "F": (0.56, 0.88, 0.31), "Cl": (0.12, 0.94, 0.12), "Br": (0.65, 0.16, 0.16), "I": (0.58, 0.0, 0.58),
       "S": (1.0, 1.0, 0.19), "P": (1.0, 0.5, 0.0), "Au": (1.0, 0.82, 0.14), "Hg": (0.72, 0.72, 0.82),
       "Pt": (0.82, 0.82, 0.88), "U": (0.0, 0.56, 1.0)}
COVALENT_A = {"H": 0.31, "C": 0.76, "N": 0.71, "O": 0.66, "F": 0.57, "Cl": 1.02, "Br": 1.20, "I": 1.39,
              "S": 1.05, "P": 1.07, "Au": 1.36, "Hg": 1.32, "Pt": 1.36, "U": 1.96}
CP_COLORS = {"NCP": (0.6, 0.1, 0.6), "BCP": (0.1, 0.6, 0.1), "RCP": (0.95, 0.75, 0.0), "CCP": (0.0, 0.6, 0.9)}


def available():
    try:
        import vtkmodules.vtkRenderingCore  # noqa: F401
        return True
    except Exception:
        return False


def _vtk():
    import vtk
    return vtk


# ------------------------------------------------------------------------------------------------ cube files
def read_cube(path):
    """Gaussian cube: returns dict(origin (3,), axes (3, 3) bohr, shape (nx, ny, nz), data (nx, ny, nz),
    symbols, coords_bohr)."""
    from pyscf.data.elements import ELEMENTS
    with open(path) as fh:
        lines = fh.readlines()
    nat, *orig = lines[2].split()[:4]
    nat = int(nat)
    origin = np.array(orig, float)
    shape, axes = [], []
    for k in range(3):
        f = lines[3 + k].split()
        shape.append(int(f[0])); axes.append([float(x) for x in f[1:4]])
    axes = np.array(axes)
    if any(s < 0 for s in shape):                          # negative counts: Angstrom
        shape = [abs(s) for s in shape]; axes = axes / BOHR_A; origin = origin / BOHR_A
    syms, xyz = [], []
    start = 6
    for k in range(abs(nat)):
        f = lines[start + k].split()
        syms.append(ELEMENTS[int(f[0])]); xyz.append([float(x) for x in f[2:5]])
    body = " ".join(lines[start + abs(nat) + (1 if nat < 0 else 0):]).split()
    data = np.array(body, float)[: np.prod(shape)].reshape(shape)
    return {"origin": origin, "axes": axes, "shape": tuple(shape), "data": data, "symbols": syms,
            "coords_bohr": np.array(xyz)}


def cube_to_grid(cube):
    """Exact VTK dataset of a cube: vtkImageData for axis-aligned grids, vtkStructuredGrid with the explicit
    points origin + i a + j b + k c (Angstrom) for non-orthogonal or rotated grids."""
    axes = cube["axes"]
    if np.max(np.abs(axes - np.diag(np.diag(axes)))) <= 1e-10:
        return cube_to_image(cube)
    vtk = _vtk()
    from vtkmodules.util import numpy_support
    nx, ny, nz = cube["shape"]
    i, j, k = np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij")
    P = (cube["origin"][None, None, None, :] + i[..., None] * axes[0] + j[..., None] * axes[1]
         + k[..., None] * axes[2]) * BOHR_A
    pts = vtk.vtkPoints()
    pts.SetData(numpy_support.numpy_to_vtk(np.ascontiguousarray(P.transpose(2, 1, 0, 3).reshape(-1, 3)), deep=True))
    g = vtk.vtkStructuredGrid()
    g.SetDimensions(nx, ny, nz)
    g.SetPoints(pts)
    arr = numpy_support.numpy_to_vtk(np.ascontiguousarray(cube["data"].transpose(2, 1, 0).ravel()), deep=True,
                                     array_type=vtk.VTK_DOUBLE)
    arr.SetName("value")
    g.GetPointData().SetScalars(arr)
    return g


def _as_image(ds, cube):
    """Image data for filters that need a regular axis-aligned grid (volume rendering): a non-orthogonal grid is
    resampled (trilinear) onto an axis-aligned grid covering its bounding box with the same number of points."""
    if ds.IsA("vtkImageData"):
        return ds
    vtk = _vtk()
    r = vtk.vtkResampleToImage()
    r.SetInputDataObject(ds)
    r.SetSamplingDimensions(*cube["shape"])
    r.UseInputBoundsOn()
    r.Update()
    return r.GetOutput()


def cube_to_image(cube):
    """vtkImageData (axis-aligned grids) with point scalars, spacing in Angstrom; see cube_to_grid for others."""
    vtk = _vtk()
    from vtkmodules.util import numpy_support
    axes = cube["axes"]
    if np.max(np.abs(axes - np.diag(np.diag(axes)))) > 1e-10:
        raise ValueError("non-orthogonal cube grid: use cube_to_grid")
    img = vtk.vtkImageData()
    nx, ny, nz = cube["shape"]
    img.SetDimensions(nx, ny, nz)
    img.SetOrigin(*(cube["origin"] * BOHR_A))
    img.SetSpacing(*(np.diag(axes) * BOHR_A))
    arr = numpy_support.numpy_to_vtk(np.ascontiguousarray(cube["data"].transpose(2, 1, 0).ravel()), deep=True,
                                     array_type=vtk.VTK_DOUBLE)
    arr.SetName("value")
    img.GetPointData().SetScalars(arr)
    return img


# ------------------------------------------------------------------------------------------------ scene
class Scene:
    """A VTK renderer with molecule, CP, isosurface, volume and plane actors."""

    def __init__(self, background=(1.0, 1.0, 1.0)):
        vtk = _vtk()
        self.ren = vtk.vtkRenderer()
        self.ren.SetBackground(*background)
        self.actors = {}
        self._mol = None

    # -- molecule --------------------------------------------------------------------------------
    def set_molecule(self, symbols, coords_angstrom, ball=0.35, stick=0.12, bonds=None, key="molecule"):
        vtk = _vtk()
        X = np.asarray(coords_angstrom, float)
        self._mol = (list(symbols), X.copy(), ball, stick, bonds)
        self.remove(key)
        acts = []
        for s, x in zip(symbols, X):
            sp = vtk.vtkSphereSource()
            sp.SetCenter(*x); sp.SetRadius(ball * (0.6 if s == "H" else 1.0))
            sp.SetThetaResolution(24); sp.SetPhiResolution(24)
            acts.append(self._actor(sp, CPK.get(s, (0.8, 0.5, 0.8))))
        if bonds is None:
            bonds = [(i, j) for i in range(len(X)) for j in range(i + 1, len(X))
                     if np.linalg.norm(X[i] - X[j]) < 1.15 * (COVALENT_A.get(symbols[i], 1.4) + COVALENT_A.get(symbols[j], 1.4))]
        for i, j in bonds:
            ln = vtk.vtkLineSource(); ln.SetPoint1(*X[i]); ln.SetPoint2(*X[j])
            tb = vtk.vtkTubeFilter(); tb.SetInputConnection(ln.GetOutputPort()); tb.SetRadius(stick); tb.SetNumberOfSides(16)
            acts.append(self._actor(tb, (0.6, 0.6, 0.6)))
        self._add(key, acts)
        return len(bonds)

    def set_critical_points(self, cps, radius=0.08, key="cps"):
        """cps: iterable of (kind, xyz_angstrom), kind in NCP/BCP/RCP/CCP."""
        vtk = _vtk()
        self.remove(key)
        acts = []
        for kind, x in cps:
            sp = vtk.vtkSphereSource(); sp.SetCenter(*x); sp.SetRadius(radius)
            acts.append(self._actor(sp, CP_COLORS.get(kind, (0.3, 0.3, 0.3))))
        self._add(key, acts)

    # -- fields ------------------------------------------------------------------------------------
    def add_isosurface(self, cube, value, color=(0.2, 0.4, 0.9), opacity=0.6, key=None, both_signs=False):
        vtk = _vtk()
        img = cube_to_grid(cube) if isinstance(cube, dict) else cube
        acts, meshes = [], []
        for sgn, col in ((1, color), (-1, (0.9, 0.3, 0.2))) if both_signs else ((1, color),):
            if img.IsA("vtkImageData"):
                fe = vtk.vtkFlyingEdges3D()
                fe.SetInputData(img); fe.SetValue(0, sgn * value); fe.ComputeNormalsOn(); fe.Update()
            else:                                    # exact contour on the non-orthogonal structured grid
                fe = vtk.vtkContourFilter()
                fe.SetInputData(img); fe.SetValue(0, sgn * value); fe.ComputeNormalsOn(); fe.Update()
            a = self._actor(fe, col)
            a.GetProperty().SetOpacity(opacity)
            acts.append(a); meshes.append(fe.GetOutput())
        self._add(key or f"iso_{value}", acts)
        return meshes

    def add_volume(self, cube, vmin=None, vmax=None, key="volume", colormap="viridis", opacity_max=0.4):
        vtk = _vtk()
        import matplotlib
        img = _as_image(cube_to_grid(cube), cube) if isinstance(cube, dict) else cube
        d = cube["data"] if isinstance(cube, dict) else None
        lo = float(np.min(d)) if vmin is None and d is not None else float(vmin or 0.0)
        hi = float(np.max(d)) if vmax is None and d is not None else float(vmax or 1.0)
        ctf = vtk.vtkColorTransferFunction()
        cmap = matplotlib.colormaps[colormap]
        for t in np.linspace(0, 1, 9):
            ctf.AddRGBPoint(lo + t * (hi - lo), *cmap(t)[:3])
        otf = vtk.vtkPiecewiseFunction()
        otf.AddPoint(lo, 0.0); otf.AddPoint(hi, opacity_max)
        prop = vtk.vtkVolumeProperty(); prop.SetColor(ctf); prop.SetScalarOpacity(otf); prop.ShadeOn()
        prop.SetInterpolationTypeToLinear()
        mapper = vtk.vtkSmartVolumeMapper(); mapper.SetInputData(img)
        vol = vtk.vtkVolume(); vol.SetMapper(mapper); vol.SetProperty(prop)
        self.remove(key)
        self.ren.AddVolume(vol)
        self.actors[key] = [vol]
        return vol

    def add_plane(self, cube, normal=(0, 0, 1), origin=None, key="plane", colormap="coolwarm"):
        vtk = _vtk()
        import matplotlib
        img = cube_to_grid(cube)                      # the cutter works on structured grids exactly
        pl = vtk.vtkPlane()
        c = img.GetCenter() if origin is None else origin
        pl.SetOrigin(*c); pl.SetNormal(*normal)
        cut = vtk.vtkCutter(); cut.SetInputData(img); cut.SetCutFunction(pl); cut.Update()
        rng = cut.GetOutput().GetPointData().GetScalars().GetRange()
        lut = vtk.vtkLookupTable(); lut.SetNumberOfTableValues(256); lut.SetRange(*rng)
        cmap = matplotlib.colormaps[colormap]
        for i in range(256):
            lut.SetTableValue(i, *cmap(i / 255.0))
        lut.Build()
        m = vtk.vtkPolyDataMapper(); m.SetInputConnection(cut.GetOutputPort()); m.SetLookupTable(lut)
        m.SetScalarRange(*rng)
        a = vtk.vtkActor(); a.SetMapper(m)
        self._add(key, [a])
        return cut.GetOutput()

    # -- utilities -------------------------------------------------------------------------------
    def _actor(self, src, color):
        vtk = _vtk()
        m = vtk.vtkPolyDataMapper(); m.SetInputConnection(src.GetOutputPort())
        a = vtk.vtkActor(); a.SetMapper(m); a.GetProperty().SetColor(*color)
        a.GetProperty().SetSpecular(0.3); a.GetProperty().SetSpecularPower(20)
        return a

    def _add(self, key, acts):
        for a in acts:
            self.ren.AddActor(a)
        self.actors[key] = acts

    def remove(self, key):
        for a in self.actors.pop(key, []):
            if a.IsA("vtkVolume"):
                self.ren.RemoveVolume(a)
            else:
                self.ren.RemoveActor(a)

    def reset_camera(self, azimuth=30, elevation=20):
        self.ren.ResetCamera()
        cam = self.ren.GetActiveCamera()
        cam.Azimuth(azimuth); cam.Elevation(elevation)
        self.ren.ResetCameraClippingRange()


# ------------------------------------------------------------------------------------------------ off screen
def render_png(scene, path, size=(1200, 900), camera_reset=True):
    vtk = _vtk()
    rw = vtk.vtkRenderWindow()
    rw.SetOffScreenRendering(1)
    rw.SetSize(*size)
    rw.AddRenderer(scene.ren)
    if camera_reset:
        scene.reset_camera()
    rw.Render()
    w2i = vtk.vtkWindowToImageFilter(); w2i.SetInput(rw); w2i.ReadFrontBufferOff(); w2i.Update()
    wr = vtk.vtkPNGWriter(); wr.SetFileName(str(path)); wr.SetInputConnection(w2i.GetOutputPort()); wr.Write()
    rw.RemoveRenderer(scene.ren)
    rw.Finalize()
    return str(path)


def mode_frames(coords_angstrom, mode_cartesian, amplitude=0.25, nframes=20):
    """Displaced geometries along a normal mode (Cartesian displacement vector, normalized to the largest
    atomic displacement = amplitude in Angstrom) over one period."""
    X = np.asarray(coords_angstrom, float)
    d = np.asarray(mode_cartesian, float).reshape(X.shape)
    d = d / max(np.max(np.linalg.norm(d, axis=1)), 1e-12) * amplitude
    return [X + np.sin(2 * np.pi * k / nframes) * d for k in range(nframes)]


def animate(symbols, frames_angstrom, out, size=(800, 600), duration_ms=60, extra=None):
    """Render a molecule animation (normal mode or trajectory) to an animated GIF (``out`` ends with .gif) or to
    a numbered PNG series (``out`` is a directory). ``extra(scene)`` may add static content (isosurfaces)."""
    import os
    import tempfile
    from PIL import Image
    scene = Scene()
    pngs = []
    tmpdir = out if not str(out).lower().endswith(".gif") else tempfile.mkdtemp(prefix="catrina_anim_")
    os.makedirs(tmpdir, exist_ok=True)
    cam = None
    for k, X in enumerate(frames_angstrom):
        scene.set_molecule(symbols, X)
        if extra is not None and k == 0:
            extra(scene)
        if cam is None:
            scene.reset_camera()
            cam = True
        p = os.path.join(tmpdir, f"frame_{k:04d}.png")
        render_png(scene, p, size, camera_reset=False)
        pngs.append(p)
    if str(out).lower().endswith(".gif"):
        imgs = [Image.open(p).convert("P", palette=Image.ADAPTIVE) for p in pngs]
        imgs[0].save(out, save_all=True, append_images=imgs[1:], duration=duration_ms, loop=0)
        return str(out)
    return pngs


def main(argv=None):
    """catrina-view: off-screen pictures and animations with VTK."""
    import argparse
    import json
    p = argparse.ArgumentParser(prog="catrina-view", description=main.__doc__)
    p.add_argument("--cube", help="Gaussian cube file")
    p.add_argument("--xyz", help="structure (xyz, Angstrom) when no cube is given")
    p.add_argument("--iso", type=float, nargs="*", default=[], help="isovalues (au)")
    p.add_argument("--both-signs", action="store_true", help="also draw -iso (orbitals, Laplacian, spin)")
    p.add_argument("--volume", action="store_true", help="volume rendering of the cube")
    p.add_argument("--plane", default="", help="cut plane normal 'nx,ny,nz' through the grid centre")
    p.add_argument("--png", default="catrina_view.png")
    p.add_argument("--size", default="1200x900", help="picture size WxH in pixels, or one number = width (4:3)")
    p.add_argument("--frequencies-json", help="catrina-scf output with geometry.frequencies (normal modes)")
    p.add_argument("--mode", type=int, default=0, help="normal mode index (0-based) to animate")
    p.add_argument("--gif", default="", help="write the mode animation as a GIF")
    a = p.parse_args(argv)
    _sz = [int(float(x)) for x in str(a.size).lower().replace("*", "x").split("x") if x.strip()]
    W, H = (_sz[0], _sz[1]) if len(_sz) >= 2 else (_sz[0], max(1, round(0.75 * _sz[0])))   # "1600" = width, 4:3
    scene = Scene()
    cube = None
    if a.gif:
        syms = X = None
    elif a.cube:
        cube = read_cube(a.cube)
        syms, X = cube["symbols"], cube["coords_bohr"] * BOHR_A
    else:
        from pyscf import gto
        m = gto.M(atom=a.xyz, verbose=0)
        syms, X = [m.atom_pure_symbol(i) for i in range(m.natm)], m.atom_coords() * BOHR_A
    if a.gif:
        g = json.load(open(a.frequencies_json))["geometry"]
        mode = np.asarray(g["modes_cartesian"])[:, a.mode]
        print(animate(g["symbols"], mode_frames(np.asarray(g["coords_angstrom"]), mode), a.gif, (W, H)))
        return 0
    scene.set_molecule(syms, X)
    for v in a.iso:
        scene.add_isosurface(cube, v, both_signs=a.both_signs)
    if a.volume:
        scene.add_volume(cube)
    if a.plane:
        scene.add_plane(cube, normal=tuple(float(x) for x in a.plane.split(",")))
    print(render_png(scene, a.png, (W, H)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
