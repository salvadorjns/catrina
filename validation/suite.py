"""Definition of the qtaim_soc validation suite (23 molecules + 3 variant runs; v118).

Every entry gives the geometry (angstrom, experimental or standard reference values),
charge, multiplicity, what the molecule tests, the expected critical-point counts (None
when the topology itself is a result, e.g. metal clusters) and groups of
symmetry-equivalent atoms (1-based), whose atomic properties must agree.
"""

MOLECULES = [
    # name, charge, mult, geometry, purpose, expected CP counts, equivalent-atom groups
    dict(name="h2", charge=0, mult=1, xyz="H 0 0 0; H 0 0 0.7414",
         purpose="exact reference: N(A)=1, LI(A)=0.5, DI=1 by symmetry",
         cps={"NCP": 2, "BCP": 1, "RCP": 0, "CCP": 0}, equivalent=[[1, 2]]),
    dict(name="lih", charge=0, mult=1, xyz="Li 0 0 0; H 0 0 1.5957",
         purpose="ionic bond, diffuse hydride tail, cup-shaped IAS (closure + domain extension)",
         cps={"NCP": 2, "BCP": 1, "RCP": 0, "CCP": 0}, equivalent=[]),
    dict(name="hf", charge=0, mult=1, xyz="F 0 0 0; H 0 0 0.9168",
         purpose="highly polar bond, charge-depleted BCP region on H side",
         cps={"NCP": 2, "BCP": 1, "RCP": 0, "CCP": 0}, equivalent=[]),
    dict(name="h2o", charge=0, mult=1, xyz="O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692",
         purpose="standard benchmark; rotation-invariance variant", cps={"NCP": 3, "BCP": 2, "RCP": 0, "CCP": 0},
         equivalent=[[2, 3]]),
    dict(name="nh3", charge=0, mult=1,
         xyz="N 0 0 0.1162; H 0 0.9397 -0.2711; H 0.8138 -0.4699 -0.2711; H -0.8138 -0.4699 -0.2711",
         purpose="C3v equivalence of three hydrogens", cps={"NCP": 4, "BCP": 3, "RCP": 0, "CCP": 0},
         equivalent=[[2, 3, 4]]),
    dict(name="ch4", charge=0, mult=1,
         xyz="C 0 0 0; H 0.6276 0.6276 0.6276; H -0.6276 -0.6276 0.6276; H -0.6276 0.6276 -0.6276; H 0.6276 -0.6276 -0.6276",
         purpose="Td equivalence, C-H dipole decomposition", cps={"NCP": 5, "BCP": 4, "RCP": 0, "CCP": 0},
         equivalent=[[2, 3, 4, 5]]),
    dict(name="n2", charge=0, mult=1, xyz="N 0 0 0; N 0 0 1.0977",
         purpose="homonuclear triple bond, cylindrical BCP (ellipticity 0)", cps={"NCP": 2, "BCP": 1, "RCP": 0, "CCP": 0},
         equivalent=[[1, 2]]),
    dict(name="co", charge=0, mult=1, xyz="C 0 0 0; O 0 0 1.1283",
         purpose="polar triple bond, large charge transfer", cps={"NCP": 2, "BCP": 1, "RCP": 0, "CCP": 0},
         equivalent=[]),
    dict(name="c2h4", charge=0, mult=1,
         xyz="C 0 0 0.6695; C 0 0 -0.6695; H 0 0.9289 1.2321; H 0 -0.9289 1.2321; H 0 0.9289 -1.2321; H 0 -0.9289 -1.2321",
         purpose="pi bond: C=C ellipticity ~0.3; rotation-invariance variant", cps={"NCP": 6, "BCP": 5, "RCP": 0, "CCP": 0},
         equivalent=[[1, 2], [3, 4, 5, 6]]),
    dict(name="c6h6", charge=0, mult=1,
         xyz=("C 1.39700 0.00000 0;C 0.69850 1.20984 0;C -0.69850 1.20984 0;C -1.39700 0.00000 0;"
              "C -0.69850 -1.20984 0;C 0.69850 -1.20984 0;H 2.48100 0.00000 0;H 1.24050 2.14861 0;"
              "H -1.24050 2.14861 0;H -2.48100 0.00000 0;H -1.24050 -2.14861 0;H 1.24050 -2.14861 0"),
         purpose="ring CP, aromatic C-C ellipticity, D6h equivalence", cps={"NCP": 12, "BCP": 12, "RCP": 1, "CCP": 0},
         equivalent=[[1, 2, 3, 4, 5, 6], [7, 8, 9, 10, 11, 12]]),
    dict(name="c4h4", charge=0, mult=1,
         xyz=("C 0.52326 0.52326 0.52326;C -0.52326 -0.52326 0.52326;C -0.52326 0.52326 -0.52326;"
              "C 0.52326 -0.52326 -0.52326;H 1.13525 1.13525 1.13525;H -1.13525 -1.13525 1.13525;"
              "H -1.13525 1.13525 -1.13525;H 1.13525 -1.13525 -1.13525"),
         purpose="tetrahedrane: 4 ring CPs + 1 cage CP, strained curved bond paths", cps={"NCP": 8, "BCP": 10, "RCP": 4, "CCP": 1},
         equivalent=[[1, 2, 3, 4], [5, 6, 7, 8]]),
    dict(name="hbr", charge=0, mult=1, xyz="H 0 0 0; Br 0 0 1.4144",
         purpose="4p element: moderate spin-orbit coupling", cps={"NCP": 2, "BCP": 1, "RCP": 0, "CCP": 0}, equivalent=[]),
    dict(name="hi", charge=0, mult=1, xyz="H 0 0 0; I 0 0 1.6092",
         purpose="5p element: large SOC; Dirac-Coulomb vs DCB variant", cps={"NCP": 2, "BCP": 1, "RCP": 0, "CCP": 0},
         equivalent=[]),
    dict(name="auh", charge=0, mult=1, xyz="Au 0 0 0; H 0 0 1.5238",
         purpose="strongest scalar relativistic effect (6s contraction) + SOC", cps={"NCP": 2, "BCP": 1, "RCP": 0, "CCP": 0},
         equivalent=[]),
    dict(name="b2h6", charge=0, mult=1,
         xyz="B 0.881500 0.000000 0.000000; B -0.881500 0.000000 0.000000; H 0.000000 0.978492 0.000000; H 0.000000 -0.978492 0.000000; H 1.458423 0.000000 1.040797; H 1.458423 0.000000 -1.040797; H -1.458423 0.000000 1.040797; H -1.458423 0.000000 -1.040797",
         purpose="3c-2e B-H-B bridges: bridging bond paths, no B-B BCP, RCP in the B2H2 ring",
         cps={"NCP": 8, "BCP": 8, "RCP": 1, "CCP": 0},
         # near the bifurcation catastrophe: small basis sets give an Hb-Hb bond path + 2 RCPs
         cps_alternatives=[{"NCP": 8, "BCP": 9, "RCP": 2, "CCP": 0}],
         equivalent=[[1, 2], [3, 4], [5, 6, 7, 8]]),
    dict(name="bcp111", charge=0, mult=1,
         xyz="C 0.000000 0.000000 0.935000; C 0.000000 0.000000 -0.935000; H 0.000000 0.000000 2.025000; H 0.000000 0.000000 -2.025000; C 1.229959 0.000000 0.000000; H 1.855158 0.892876 0.000000; H 1.855158 -0.892876 0.000000; C -0.614980 1.065176 0.000000; H -1.700832 1.160176 0.000000; H -0.154326 2.053052 0.000000; C -0.614980 -1.065176 0.000000; H -0.154326 -2.053052 0.000000; H -1.700832 -1.160176 0.000000",
         purpose="bicyclo[1.1.1]pentane: three fused 4-rings, cage CP, no C1-C3 bond path",
         cps={"NCP": 13, "BCP": 14, "RCP": 3, "CCP": 1}, equivalent=[[1, 2], [3, 4], [5, 8, 11], [6, 7, 9, 10, 12, 13]]),
    dict(name="cubane", charge=0, mult=1,
         xyz="C 0.785500 0.785500 0.785500; C 0.785500 0.785500 -0.785500; C 0.785500 -0.785500 0.785500; C 0.785500 -0.785500 -0.785500; C -0.785500 0.785500 0.785500; C -0.785500 0.785500 -0.785500; C -0.785500 -0.785500 0.785500; C -0.785500 -0.785500 -0.785500; H 1.414812 1.414812 1.414812; H 1.414812 1.414812 -1.414812; H 1.414812 -1.414812 1.414812; H 1.414812 -1.414812 -1.414812; H -1.414812 1.414812 1.414812; H -1.414812 1.414812 -1.414812; H -1.414812 -1.414812 1.414812; H -1.414812 -1.414812 -1.414812",
         purpose="cubane: 6 ring CPs + cage CP, strained bonds, Oh equivalence",
         cps={"NCP": 16, "BCP": 20, "RCP": 6, "CCP": 1},
         equivalent=[[1, 2, 3, 4, 5, 6, 7, 8], [9, 10, 11, 12, 13, 14, 15, 16]]),
    dict(name="h2o_dimer", charge=0, mult=1, xyz="O -1.551007 -0.114520 0.000000; H -1.934259 0.762503 0.000000; H -0.599677 0.040712 0.000000; O 1.350625 0.111469 0.000000; H 1.680398 -0.373741 -0.758561; H 1.680398 -0.373741 0.758561",
         purpose="hydrogen bond O-H...O: closed-shell BCP, dashed bond path, Cs symmetry",
         cps={"NCP": 6, "BCP": 5, "RCP": 0, "CCP": 0}, equivalent=[[5, 6]]),
    dict(name="li2", charge=0, mult=1, xyz="Li 0.000000 0.000000 1.336000; Li 0.000000 0.000000 -1.336000",
         purpose="non-nuclear attractor at the bond midpoint (basis dependent): NNA pseudo-atom basin",
         cps=None, equivalent=[[1, 2]]),
    # ---- production targets (hours to days of 4c DCB; run on the cluster) ----
    dict(name="au4", charge=0, mult=1, xyz="Au 1.33000 0 0; Au -1.33000 0 0; Au 0 2.37266 0; Au 0 -2.37266 0",
         purpose="gold cluster (D2h rhombus): 6s contraction, aurophilic bonds, possible NNA/RCP pairs",
         cps=None, equivalent=[[1, 2], [3, 4]]),
    dict(name="uf6", charge=0, mult=1, xyz="U 0 0 0; F 1.996 0 0; F -1.996 0 0; F 0 1.996 0; F 0 -1.996 0; F 0 0 1.996; F 0 0 -1.996",
         purpose="actinide 5f/6d bonding, Oh equivalence, inner radial order 96",
         cps={"NCP": 7, "BCP": 6, "RCP": 0, "CCP": 0}, equivalent=[[2, 3, 4, 5, 6, 7]]),
    dict(name="hfcp2", charge=0, mult=3, xyz="Hf 0 0 0; C 1.20000 0.00000 2.20000; H 2.27000 0.00000 2.23000; C 0.37082 1.14127 2.20000; H 0.70147 2.15890 2.23000; C -0.97082 0.70534 2.20000; H -1.83647 1.33427 2.23000; C -0.97082 -0.70534 2.20000; H -1.83647 -1.33427 2.23000; C 0.37082 -1.14127 2.20000; H 0.70147 -2.15890 2.23000; C 0.97082 0.70534 -2.20000; H 1.83647 1.33427 -2.23000; C -0.37082 1.14127 -2.20000; H -0.70147 2.15890 -2.23000; C -1.20000 0.00000 -2.20000; H -2.27000 0.00000 -2.23000; C -0.37082 -1.14127 -2.20000; H -0.70147 -2.15890 -2.23000; C 0.97082 -0.70534 -2.20000; H 1.83647 -1.33427 -2.23000",
         purpose="metallocene (starting D5d geometry; optimize in ORCA first): eta5 metal-ring topology, "
                 "open shell, many RCPs, near-catastrophe metal-C paths",
         cps=None, equivalent=[]),
    dict(name="al3", charge=0, mult=2, xyz="Al 1.45492 0.00000 0;Al -0.72746 1.26000 0;Al -0.72746 -1.26000 0",
         purpose="open-shell (Kramers-unrestricted) DHF path, electronic stability; metal-cluster topology",
         cps=None, equivalent=[[1, 2, 3]]),
]

# Additional runs of the same molecules (directory name, base molecule, extra options).
VARIANTS = [
    dict(name="h2o_rot", base="h2o", rotate=True, options="",
         purpose="rotation invariance: properties must not depend on the orientation"),
    dict(name="c2h4_rot", base="c2h4", rotate=True, options="",
         purpose="rotation invariance for a pi system"),
    dict(name="hi_dc", base="hi", rotate=False, options="--dhf-interaction coulomb",
         purpose="Breit contribution: Dirac-Coulomb vs Dirac-Coulomb-Breit"),
]

# Acceptance criteria (see check_suite.py).
CRITERIA = {
    "electron_closure_abs": 5.0e-4,     # |sum_A N(A) - N|  (production acceptance)
    "electron_closure_target": 1.0e-4,  # reported as "target met"
    "laplacian_abs": 1.0e-3,            # max |L(A)| (AIMAll good-accuracy criterion)
    "equivalent_atoms_charge": 2.0e-4,  # |q(A) - q(B)| within a symmetry group
    "li_di_sum_rule": 1.0e-5,           # |N(A) - LI(A) - 1/2 sum_B DI(A,B)| (per atom: no error cancellation)
    "rotation_charge": 2.0e-4,          # |q_rot(A) - q(A)|
    "rotation_rho_bcp": 1.0e-6,         # |rho_BCP,rot - rho_BCP|
    "aimall_light_charge": 2.0e-3,      # |q(A) - q_AIMAll(A)| for light molecules (relativity ~1e-4)
    "aimall_light_rho_bcp": 5.0e-4,     # |rho_BCP - rho_BCP,AIMAll|
}

LIGHT = {"h2", "lih", "hf", "h2o", "nh3", "ch4", "n2", "co", "c2h4", "c6h6", "c4h4",
         "b2h6", "bcp111", "cubane", "h2o_dimer", "li2"}
TARGETS = {"au4", "uf6", "hfcp2"}
