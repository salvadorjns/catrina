"""VTK viewer: cube reading, isosurface geometry (sphere of a Gaussian at a known isovalue), off-screen PNG and
normal-mode GIF rendering."""
import numpy as np
import pytest

viewer = pytest.importorskip("catrina.viewer_vtk")
if not viewer.available():
    pytest.skip("VTK not installed", allow_module_level=True)


def _gaussian_cube(path, a=1.0, n=61, L=4.0):
    x = np.linspace(-L, L, n)
    h = x[1] - x[0]
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    data = np.exp(-a * (X ** 2 + Y ** 2 + Z ** 2))
    with open(path, "w") as fh:
        fh.write("test\ncube\n")
        fh.write(f"1 {-L:.6f} {-L:.6f} {-L:.6f}\n")
        for k in range(3):
            v = [0.0, 0.0, 0.0]; v[k] = h
            fh.write(f"{n} {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
        fh.write("2 0.0 0.0 0.0 0.0\n")
        vals = data.ravel()
        for i in range(0, len(vals), 6):
            fh.write(" ".join(f"{v:.6e}" for v in vals[i:i + 6]) + "\n")
    return data


def test_cube_isosurface_and_render(tmp_path):
    import vtk
    p = tmp_path / "g.cube"
    data = _gaussian_cube(p)
    cube = viewer.read_cube(p)
    assert cube["shape"] == (61, 61, 61) and np.allclose(cube["data"], data, rtol=1e-6)
    assert cube["symbols"] == ["He"]
    sc = viewer.Scene()
    sc.set_molecule(cube["symbols"], cube["coords_bohr"] * viewer.BOHR_A)
    iso = 0.1
    mesh = sc.add_isosurface(cube, iso)[0]
    mp = vtk.vtkMassProperties(); mp.SetInputData(mesh); mp.Update()
    r = np.sqrt(np.log(1 / iso)) * viewer.BOHR_A               # sphere radius of exp(-r^2) = iso (Angstrom)
    assert abs(mp.GetVolume() - 4 / 3 * np.pi * r ** 3) / (4 / 3 * np.pi * r ** 3) < 0.01
    assert abs(mp.GetSurfaceArea() - 4 * np.pi * r ** 2) / (4 * np.pi * r ** 2) < 0.01
    sc.add_volume(cube)
    sc.add_plane(cube, normal=(0, 0, 1))
    out = viewer.render_png(sc, tmp_path / "view.png", (320, 240))
    from PIL import Image
    im = np.asarray(Image.open(out).convert("RGB"))
    assert im.shape == (240, 320, 3) and np.std(im) > 5           # something was drawn


def test_mode_animation_gif(tmp_path):
    from PIL import Image
    X = np.array([[0, 0, 0.1173], [0, 0.7572, -0.4692], [0, -0.7572, -0.4692]])
    mode = np.array([[0, 0, -0.07], [0, 0.43, 0.56], [0, -0.43, 0.56]])
    frames = viewer.mode_frames(X, mode, amplitude=0.2, nframes=8)
    assert len(frames) == 8 and abs(np.max(np.linalg.norm(frames[2] - X, axis=1)) - 0.2) < 1e-12
    gif = viewer.animate(["O", "H", "H"], frames, str(tmp_path / "mode.gif"), size=(160, 120))
    im = Image.open(gif)
    assert im.n_frames == 8


def test_non_orthogonal_cube_isosurface(tmp_path):
    """Sheared (non-orthogonal) cube of a Gaussian: the isosurface on the exact structured grid is the same sphere."""
    import vtk
    n, L = 61, 4.0
    h = 2 * L / (n - 1)
    A = np.array([[h, 0, 0], [0.4 * h, h, 0], [0.2 * h, 0.3 * h, h]])        # rows: grid step vectors (bohr)
    o = -L * (A[0] + A[1] + A[2]) / h
    I, J, K = np.meshgrid(np.arange(n), np.arange(n), np.arange(n), indexing="ij")
    P = o + I[..., None] * A[0] + J[..., None] * A[1] + K[..., None] * A[2]
    data = np.exp(-(P ** 2).sum(-1))
    p = tmp_path / "s.cube"
    with open(p, "w") as fh:
        fh.write("t\nsheared\n")
        fh.write(f"1 {o[0]:.8f} {o[1]:.8f} {o[2]:.8f}\n")
        for k in range(3):
            fh.write(f"{n} {A[k, 0]:.8f} {A[k, 1]:.8f} {A[k, 2]:.8f}\n")
        fh.write("2 0.0 0.0 0.0 0.0\n")
        vals = data.ravel()
        for i in range(0, len(vals), 6):
            fh.write(" ".join(f"{v:.8e}" for v in vals[i:i + 6]) + "\n")
    cube = viewer.read_cube(p)
    g = viewer.cube_to_grid(cube)
    assert g.IsA("vtkStructuredGrid")
    sc = viewer.Scene()
    iso = 0.1
    mesh = sc.add_isosurface(cube, iso)[0]
    mp = vtk.vtkMassProperties(); mp.SetInputData(mesh); mp.Update()
    r = np.sqrt(np.log(1 / iso)) * viewer.BOHR_A
    assert abs(mp.GetVolume() - 4 / 3 * np.pi * r ** 3) / (4 / 3 * np.pi * r ** 3) < 0.01
    c = np.array(mesh.GetCenter())
    assert np.linalg.norm(c) < 0.02                                  # centred at the origin
    sc.add_volume(cube)
    cut = sc.add_plane(cube, normal=(0, 0, 1), origin=(0, 0, 0))
    assert cut.GetNumberOfPoints() > 100
