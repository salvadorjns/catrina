#!/usr/bin/env python3
"""Which bohr radius did orca_2json use?  Compares the nuclear coordinates stored in
an ORCA 5/6 .gbw (bohr) with those of its orca_2json export (angstrom).

usage: python3 orca_bohr_factor_check.py molecule.gbw molecule.json
"""
import json, struct, sys
import numpy as np

ORCA = 0.5291772083            # ORCA manual, "Units and Conversion Factors"
CODATA2018 = 0.529177210903


def gbw_coordinates(path):
    """Nuclear coordinates (bohr) from the geometry block of an ORCA 5/6 .gbw file."""
    b = open(path, "rb").read()
    p = struct.unpack("<q", b[8:16])[0]
    n = struct.unpack("<i", b[p:p + 4])[0]
    return np.array([struct.unpack("<3d", b[p + 4 + 68 * i:p + 4 + 68 * i + 24]) for i in range(n)])


Xb = gbw_coordinates(sys.argv[1])
mol = json.load(open(sys.argv[2]))["Molecule"]
Xa = np.array([a["Coords"] for a in mol["Atoms"]], float)
print("JSON units:", mol.get("CoordinateUnits"))
for name, f in (("ORCA 0.5291772083", ORCA), ("CODATA 2018 0.529177210903", CODATA2018)):
    print(f"{name:28s} max |X_json/a0 - X_gbw| = {np.max(np.abs(Xa / f - Xb)):.3e} bohr")
big = np.abs(Xb) > 0.5
r = Xa[big] / Xb[big]
print(f"implied factor: {r.min():.13f} ... {r.max():.13f} angstrom/bohr")
