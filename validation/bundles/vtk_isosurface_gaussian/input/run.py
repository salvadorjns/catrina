"""VTK isosurface of an analytic Gaussian cube: volume and area of the sphere."""
import json
import numpy as np

WATER = "O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692"


def emit(system, observable, results, oracle, comparisons):
    print("@@BUNDLE " + json.dumps({"system": system, "observable": observable, "results": results,
                                    "oracle": oracle, "comparisons": comparisons}, default=float))


import os
import vtk
from catrina import viewer_vtk as vv
n, L = 61, 4.0
x = np.linspace(-L, L, n); h = x[1] - x[0]
X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
data = np.exp(-(X ** 2 + Y ** 2 + Z ** 2))
with open("g.cube", "w") as fh:
    fh.write("test\ncube\n1 {0} {0} {0}\n".format(-L))
    for k in range(3):
        v = [0.0, 0.0, 0.0]; v[k] = h
        fh.write(f"{n} {v[0]} {v[1]} {v[2]}\n")
    fh.write("2 0.0 0.0 0.0 0.0\n")
    vals = data.ravel()
    for i in range(0, len(vals), 6):
        fh.write(" ".join(f"{t:.8e}" for t in vals[i:i + 6]) + "\n")
cube = vv.read_cube("g.cube")
sc = vv.Scene()
mesh = sc.add_isosurface(cube, 0.1)[0]
mp = vtk.vtkMassProperties(); mp.SetInputData(mesh); mp.Update()
r = np.sqrt(np.log(10.0)) * vv.BOHR_A
os.remove("g.cube")
emit("exp(-r^2) on a 61^3 grid, isovalue 0.1", "isosurface volume and area (A^3, A^2)",
     {"volume": mp.GetVolume(), "area": mp.GetSurfaceArea()},
     {"values": {"volume": 4 / 3 * np.pi * r ** 3, "area": 4 * np.pi * r ** 2}, "source": "analytic sphere r = sqrt(ln 10) bohr",
      "independence": "E3: analytic"},
     [{"name": "volume", "value": mp.GetVolume(), "reference": 4 / 3 * np.pi * r ** 3, "tol": 0.01 * 4 / 3 * np.pi * r ** 3, "unit": "A^3"},
      {"name": "area", "value": mp.GetSurfaceArea(), "reference": 4 * np.pi * r ** 2, "tol": 0.01 * 4 * np.pi * r ** 2, "unit": "A^2"}])
