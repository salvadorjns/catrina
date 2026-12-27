"""The 23 systems of the bond formation/breaking campaign: 20 diatomics with a high (experimental or predicted)
bond order, from the second period to the actinides, and ethane, ethene and ethyne.

Every entry: starting geometry (literature or theoretical estimate; the campaign optimizes it first at 4c
Dirac-Coulomb CCSD(T)), multiplicity used for the scalar and two-component references, the scalar active space
(electrons, spatial orbitals; the spinor active space doubles the orbitals) and the source of the starting value.
The stretch coordinate of the hydrocarbons is the C-C distance with rigid CH3/CH2/CH fragments.
Python >= 3.6, standard library only."""
import math

# name: (atoms, R_start (A), multiplicity, CAS (ne, no), bond order (quoted), source of R_start / bond order)
DIATOMICS = [
    ("N2", ("N", "N"), 1.0977, 1, (6, 6), "3", "Huber & Herzberg (1979), r_e 1.09768 A"),
    ("CO", ("C", "O"), 1.1283, 1, (10, 8), "3", "Huber & Herzberg (1979), r_e 1.12832 A"),
    ("C2", ("C", "C"), 1.2425, 1, (8, 8), "2-4 (quadruple bond proposed)", "Huber & Herzberg; Shaik et al., Nat. Chem. 4, 195 (2012)"),
    ("O2", ("O", "O"), 1.2075, 3, (8, 6), "2", "Huber & Herzberg (1979), r_e 1.20752 A (X 3Sigma_g-)"),
    ("P2", ("P", "P"), 1.8934, 1, (6, 6), "3", "Huber & Herzberg (1979), r_e 1.8934 A"),
    ("As2", ("As", "As"), 2.103, 1, (6, 6), "3", "Huber & Herzberg (1979), r_e 2.103 A"),
    ("Sb2", ("Sb", "Sb"), 2.342, 1, (6, 6), "3", "Huber & Herzberg (1979), r_e 2.342 A"),
    ("Bi2", ("Bi", "Bi"), 2.6596, 1, (6, 6), "3", "Huber & Herzberg (1979), r_e 2.6596 A"),
    ("V2", ("V", "V"), 1.77, 3, (10, 12), "5 (formal)", "Spain & Morse; r_e 1.77 A, X 3Sigma_g-"),
    ("Nb2", ("Nb", "Nb"), 2.0778, 3, (10, 12), "5 (formal)", "James, Kowalczyk, Simard (1994), r_e 2.07781 A"),
    ("Cr2", ("Cr", "Cr"), 1.679, 1, (12, 12), "6 (formal), EBO 3.5", "Bondybey & English (1983); Roos, Borin, Gagliardi, Angew. Chem. 46, 1469 (2007)"),
    ("Mo2", ("Mo", "Mo"), 1.929, 1, (12, 12), "6 (formal), EBO 5.2", "Efremov et al. (1978) r_e 1.929 A; Roos et al. (2007)"),
    ("W2", ("W", "W"), 2.05, 1, (12, 12), "6 (formal), EBO 5.2", "theory: Roos, Borin, Gagliardi, Angew. Chem. 46, 1469 (2007)"),
    ("Tc2", ("Tc", "Tc"), 2.15, 3, (14, 12), "EBO 4.4", "theory: Borin, Gobbo, Roos, Mol. Phys. 107, 1035 (2009)"),
    ("Re2", ("Re", "Re"), 2.20, 3, (14, 12), "EBO 4.3", "theory: Borin, Gobbo, Roos, Mol. Phys. 107, 1035 (2009)"),
    ("Ce2", ("Ce", "Ce"), 2.65, 3, (8, 16), "> 3 (hypothesis)", "theory: Dolg et al.; Ce2- triple bond, JACS (2025) 10.1021/jacs.5c07348"),
    ("Th2", ("Th", "Th"), 2.76, 3, (8, 12), "4 (quadruple, 3Delta_g)", "theory: Roos, Malmqvist, Gagliardi, JACS 128, 17000 (2006)"),
    ("Pa2", ("Pa", "Pa"), 2.40, 3, (10, 16), "5 (quintuple)", "theory: Roos, Malmqvist, Gagliardi, JACS 128, 17000 (2006)"),
    ("U2", ("U", "U"), 2.43, 7, (12, 18), "5 (quintuple, EBO 3.7)", "theory: Gagliardi & Roos, Nature 433, 848 (2005)"),
    ("ThO", ("Th", "O"), 1.840, 1, (8, 10), "3", "Edvinsson et al.; microwave/PFI-ZEKE r_e 1.840 A"),
]

# hydrocarbons: (name, CAS, starting internal coordinates, source)
HYDROCARBONS = [
    ("ethane", (2, 2), {"rCC": 1.531, "rCH": 1.094, "aHCC": 111.2}, "1", "Harmony et al., JPCRD 8, 619 (1979)"),
    ("ethene", (4, 4), {"rCC": 1.339, "rCH": 1.086, "aHCC": 121.2}, "2", "Harmony et al., JPCRD 8, 619 (1979)"),
    ("ethyne", (6, 6), {"rCC": 1.203, "rCH": 1.063}, "3", "Harmony et al., JPCRD 8, 619 (1979)"),
]


Z = {"H": 1, "C": 6, "N": 7, "O": 8, "P": 15, "V": 23, "Cr": 24, "As": 33, "Nb": 41, "Mo": 42, "Tc": 43,
     "Sb": 51, "Ce": 58, "W": 74, "Re": 75, "Bi": 83, "Th": 90, "Pa": 91, "U": 92}


def systems():
    out = []
    for name, atoms, r, mult, cas, bo, src in DIATOMICS:
        out.append({"name": name, "kind": "diatomic", "atoms": list(atoms), "q0": {"R": r}, "mult": mult,
                    "cas": list(cas), "bond_order": bo, "source": src})
    for name, cas, q, bo, src in HYDROCARBONS:
        out.append({"name": name, "kind": name, "atoms": ["C", "C"], "q0": dict(q), "mult": 1, "cas": list(cas),
                    "bond_order": bo, "source": src})
    return out


def geometry(sysd, q, stretch=0.0):
    """[(element, x, y, z)] in angstrom; bond (atoms 1-2) along z, centred at the origin.  ``stretch`` is added to
    the bond (rigid fragments for the hydrocarbons)."""
    kind = sysd["kind"]
    if kind == "diatomic":
        R = q["R"] + stretch
        a, b = sysd["atoms"]
        return [(a, 0.0, 0.0, -R / 2), (b, 0.0, 0.0, R / 2)]
    R = q["rCC"] + stretch
    rch = q["rCH"]
    at = [("C", 0.0, 0.0, -R / 2), ("C", 0.0, 0.0, R / 2)]
    if kind == "ethyne":
        return at + [("H", 0.0, 0.0, -R / 2 - rch), ("H", 0.0, 0.0, R / 2 + rch)]
    th = math.radians(180.0 - q["aHCC"])
    rho, dz = rch * math.sin(th), rch * math.cos(th)
    if kind == "ethene":
        angs = [0.0, 180.0]
        hs = [("H", rho * math.cos(math.radians(p)), rho * math.sin(math.radians(p)), -R / 2 - dz) for p in angs]
        hs += [("H", rho * math.cos(math.radians(p)), rho * math.sin(math.radians(p)), R / 2 + dz) for p in angs]
        return at + hs
    # ethane, staggered (D3d)
    hs = [("H", rho * math.cos(math.radians(p)), rho * math.sin(math.radians(p)), -R / 2 - dz) for p in (0, 120, 240)]
    hs += [("H", rho * math.cos(math.radians(p)), rho * math.sin(math.radians(p)), R / 2 + dz) for p in (60, 180, 300)]
    return at + hs


def xyz_text(sysd, q, stretch=0.0, comment=""):
    g = geometry(sysd, q, stretch)
    return "%d\n%s\n" % (len(g), comment) + "".join("%-2s %16.10f %16.10f %16.10f\n" % t for t in g)


def coordinate_steps(sysd):
    """Finite-difference step and largest Newton step of every internal coordinate (A or degrees)."""
    return {k: ((0.01, 0.08) if k.startswith("r") or k == "R" else (1.0, 4.0)) for k in sysd["q0"]}


def frozen_core_spinors(atoms):
    """Noble-gas core of every atom, in spinors (= electrons): the --post-hf-frozen of catrina-engine (the same
    cores as catrina-scf --frozen-core auto)."""
    Z = {"H": 1, "C": 6, "N": 7, "O": 8, "P": 15, "V": 23, "Cr": 24, "As": 33, "Nb": 41, "Mo": 42, "Tc": 43,
         "Sb": 51, "Ce": 58, "W": 74, "Re": 75, "Bi": 83, "Th": 90, "Pa": 91, "U": 92}
    gas = [0, 2, 10, 18, 36, 54, 86]
    return sum(max(g for g in gas if g < Z[a]) if Z[a] > 2 else 0 for a in atoms)


def n_electrons(atoms):
    Z = {"H": 1, "C": 6, "N": 7, "O": 8, "P": 15, "V": 23, "Cr": 24, "As": 33, "Nb": 41, "Mo": 42, "Tc": 43,
         "Sb": 51, "Ce": 58, "W": 74, "Re": 75, "Bi": 83, "Th": 90, "Pa": 91, "U": 92}
    return sum(Z[a] for a in atoms)
