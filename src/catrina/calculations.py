"""Catalog of every calculation CATRINA can run, as forms for the interface (Calculate menu and Calculations hub).

Each ``Calc`` lists the files and options the user has to give, with the file formats accepted; ``build_argv``
turns the filled form into the command of the program (catrina-scf, catrina-plot, catrina-view,
catrina-campaign, catrina-engine), and ``validate`` checks it before running. Calculations of the QTAIM
analysis engine open the full Run QTAIM dialog with the right options preset (``dialog`` presets), so that
they go through the calculation queue and the progress window like any other QTAIM run.

The catalog is pure Python (no Qt) so that it is tested without a display.
"""
from __future__ import annotations

import os
import shlex
from dataclasses import dataclass, field
from pathlib import Path

STRUCTURES = ("Molecule: structures or files of other programs (*.xyz *.mol *.sdf *.pdb *.mol2 *.cube *.gbw *.fchk "
              "*.fch *.chk *.molden *.molden.input *.wfx *.wfn *.log *.out *.dat *.gjf *.com *.inp *.nw)")
STRUCT_EXT = (".xyz", ".mol", ".sdf", ".pdb")
ANY_FILE = STRUCTURES
JSON = "CATRINA results (*_scf.json *.json)"
CUBE = "Gaussian cube files (*.cube *.cub)"
CHARGES = "Point charges (*.pc *.txt *.dat)"
CAMPAIGN = "Campaign files (*.json *.yaml *.yml)"
QTAIM_INPUTS = STRUCTURES
FIGURES = "Figures (*.pdf *.png *.svg)"
WAVEFUNCTIONS = ("Wave functions (*.wfx *.wfn *.molden *.molden.input *.fchk *.fch *.gbw *.dat *.log *.out *.json "
                 "*.cchk)")

METHODS = ("rhf", "uhf", "ghf", "rks", "uks", "gks", "dhf", "dks")
HAMILTONIANS = ("nr", "sfx2c1e", "x2c1e", "x2c1e-snso", "dkh1", "dkh2", "dkh3", "dkh4", "dkh5", "zora", "zora-so")
# every --correlation method of catrina-scf (catrina.correlation.METHODS), static and dynamic
CORRELATION = ("none", "mp2", "scs-mp2", "sos-mp2", "mp2.5", "mp3", "mp4(dq)", "mp4(sdq)", "mp4", "cisd", "cisd+q",
               "lccd", "lccsd", "cepa(1)", "cepa(3)", "acpf", "aqcc", "ccd", "qcisd", "qcisd(t)", "ccsd", "ccsd(t)",
               "bccd", "bccd(t)", "ccsdt", "ccsdt(q)", "ccsdtq", "fci", "hci", "casci", "casscf", "nevpt2", "caspt2",
               "mrcisd", "dmrg")


@dataclass(frozen=True)
class Field:
    """One entry of a form.

    key: the option ("--basis") or, for positional arguments, a name without dashes.
    kind: file | files | save | choice | int | float | bool | text | smiles | level (catrina-scf options
          passed after '--' to the programs that run catrina-scf themselves: catrina-rate, -cbs, -ga, -dock)
    """
    key: str
    kind: str
    label: str
    default: object = None
    required: bool = False
    choices: tuple = ()
    filter: str = ""
    help: str = ""
    copy: bool = True           # input files are copied into the run folder (self-contained runs)
    omit_if: object = None      # value that means "leave the option out" (e.g. multiplicity 0 = from the file)

    @property
    def positional(self) -> bool:
        return not self.key.startswith("-")


@dataclass(frozen=True)
class Calc:
    id: str
    category: str
    title: str
    summary: str
    program: str                      # catrina-scf, catrina-plot, catrina-view, catrina-campaign, catrina-engine
    fields: tuple = ()
    fixed: tuple = ()                 # options always passed
    start: str = ""                   # where the calculation starts (from scratch / from a file), in words
    example: str = ""                 # id in catrina.examples
    outputs: str = ""
    dialog: dict = field(default_factory=dict)   # catrina-engine: RunOptions preset for the Run QTAIM dialog
    action: str = ""                  # opens a window of the interface instead of a form
    slow: bool = False


# the colours of the categories are the pigments of the codices and their tints (see gui/theme.py)
CATEGORIES = [
    ("scf", "Ground state", "Hartree–Fock and Kohn–Sham energies and densities", "#1F7A9C"),
    ("rel", "Relativity", "Scalar and spin–orbit Hamiltonians, finite nuclei, QED", "#9B1B30"),
    ("dirac", "Four-component", "Dirac–Hartree–Fock, Dirac–Kohn–Sham, EPR", "#6A3D6E"),
    ("geom", "Structure", "Geometry optimization, vibrations, IR and Raman", "#2E7D57"),
    ("spectra", "Spectra", "Excited states and UV-Vis spectra", "#C2571A"),
    ("props", "Properties", "Electric and magnetic response properties", "#2C5F8A"),
    ("analysis", "Bonding analysis", "Fukui, intrinsic bonds, aromaticity, ELF", "#5E8C3A"),
    ("iqa", "IQA", "Interacting quantum atoms energy partition", "#B03A5B"),
    ("env", "Environment", "Solvent, fields, point charges, embedding", "#7A5230"),
    ("md", "Dynamics", "Born–Oppenheimer molecular dynamics", "#D07A2A"),
    ("corr", "Electron correlation", "Static and dynamic correlation, benchmark matrices", "#7E1626"),
    ("qtaim", "Relativistic QTAIM", "The topological analysis engine", "#2E8B57"),
    ("react", "Reactions and search", "Transition states, NEB, IRC, genetic algorithms, docking", "#B8860B"),
    ("tools", "Figures and tools", "Plots, 3D rendering, campaigns, checks", "#5A4E44"),
]
CATEGORY = {c[0]: c for c in CATEGORIES}

# ---------------------------------------------------------------------------------------------- field kits
STRUCT = Field("structure", "file", "Molecule", required=True, filter=STRUCTURES,
               help="From scratch: a structure (.xyz, .mol, .sdf, .pdb, .mol2); charge and multiplicity can be "
                    "written on the comment line of an .xyz file (e.g. 'charge=1 mult=2'). From a calculation of "
                    "another program: Gaussian .fchk/.chk/.log/.gjf, GAMESS .log/.dat/.inp, ORCA .gbw/.out/.inp, "
                    "Molden files, AIM .wfx/.wfn, Psi4/NWChem/Molpro/Q-Chem/Dalton/Molcas outputs: its geometry, "
                    "charge and multiplicity are used, and its orbitals (projected onto the basis chosen here) as "
                    "the starting guess.")
GUESS = Field("--guess-from", "choice", "Starting orbitals", "auto", choices=("auto", "none"),
              help="auto: when the molecule file is a calculation of another program, its orbitals are the "
                   "starting guess (fewer iterations, same state); none: CATRINA's standard guess")
BASIS = Field("--basis", "text", "Basis set", "cc-pVDZ", required=True,
              help="Basis Set Exchange name; per element with ';', e.g. 'cc-pVDZ; Au=dyall-v2z'.")
CHARGE = Field("--charge", "text", "Charge", "", 
               help="Total molecular charge; empty = from the file (comment line of an .xyz, or the calculation of "
                    "another program), else neutral.")
MULT = Field("--multiplicity", "int", "Multiplicity 2S+1", 0, omit_if=0,
             help="0 = from the comment line of the file, else the lowest compatible value.")
XC = Field("--xc", "text", "Functional (KS methods)", "b3lyp",
           help="libxc name, e.g. b3lyp, pbe0, pbe, tpss, wb97x. Ignored by Hartree–Fock methods.")
CONV = Field("--conv", "float", "SCF convergence (Eh)", 1e-8, omit_if=1e-8,
             help="Energy change and orbital-gradient threshold.")


def method(default="rks", choices=METHODS):
    return Field("--method", "choice", "Method", default, choices=tuple(choices),
                 help="r = restricted, u = unrestricted, g = generalized (two-component); hf = Hartree–Fock, "
                      "ks = Kohn–Sham DFT; dhf/dks = four-component Dirac.")


def scf_kit(m="rks", basis="cc-pVDZ", methods=METHODS, mult=None):
    b = Field("--basis", "text", "Basis set", basis, required=True, help=BASIS.help)
    mu = MULT if mult is None else Field("--multiplicity", "int", "Multiplicity 2S+1", mult, help=MULT.help)
    return (STRUCT, method(m, methods), XC, b, CHARGE, mu, GUESS)


CALCS: list[Calc] = [
    # ------------------------------------------------------------------ ground state
    Calc("scf-energy", "scf", "Energy and density (HF / DFT)",
         "Self-consistent field energy, orbitals, Mulliken charges and dipole of a molecule.",
         "catrina-scf", scf_kit() + (
             Field("--eri", "choice", "Two-electron integrals", "exact", choices=("exact", "cd", "df"),
                   help="exact four-index, cd = Cholesky decomposition, df = density fitting"),
             Field("--grid-level", "int", "DFT grid level (0–9)", 3, omit_if=3), CONV,
             Field("--max-iter", "int", "Maximum SCF iterations", 100, omit_if=100),
             Field("--wfx", "bool", "Also write WFX/WFN (AIMAll, Multiwfn)", False)),
         example="rks-b3lyp", outputs="<name>_<method>_scf.json and .log, molden file of the orbitals"),
    Calc("scf-smiles", "scf", "From a SMILES string",
         "Builds a 3D structure from SMILES (RDKit) and runs the SCF on it — no file needed.",
         "catrina-scf", (Field("smiles", "smiles", "SMILES", "C=O", required=True,
                               help="e.g. C=O (formaldehyde), c1ccccc1 (benzene), CC(=O)O (acetic acid)"),
                         method("rks"), XC, Field("--basis", "text", "Basis set", "6-31G*", required=True),
                         CHARGE, MULT),
         example="smiles-input", outputs="the generated .xyz plus the usual SCF files"),
    Calc("scf-open-shell", "scf", "Open-shell radical (UHF / UKS)",
         "Unrestricted calculation of a radical or high-spin state: spin densities and <S²>.",
         "catrina-scf", scf_kit("uhf", methods=("uhf", "uks", "ghf", "gks")),
         example="uhf-oh", outputs="SCF JSON with <S²> and spin populations"),
    # ------------------------------------------------------------------ relativity
    Calc("rel-scalar", "rel", "Scalar-relativistic SCF",
         "sfX2C-1e, DKH1 to DKH5 or ZORA one-electron Hamiltonians for molecules with heavy elements.",
         "catrina-scf", scf_kit("rhf", "dyall-v2z") + (
             Field("--hamiltonian", "choice", "Hamiltonian", "sfx2c1e",
                   choices=("nr", "sfx2c1e", "dkh1", "dkh2", "dkh3", "dkh4", "dkh5", "zora")), CONV),
         example="auh-sfx2c1e", outputs="SCF JSON and log"),
    Calc("rel-so", "rel", "Spin–orbit two-component SCF",
         "X2C-1e (with screened nuclear spin–orbit) or ZORA-SO on generalized (two-component) spinors.",
         "catrina-scf", scf_kit("gks", "dyall-v2z", ("ghf", "gks")) + (
             Field("--hamiltonian", "choice", "Hamiltonian", "x2c1e", choices=("x2c1e", "x2c1e-snso", "zora-so")),
             CONV),
         example="auh-x2c1e", outputs="SCF JSON with spinor energies"),
    Calc("rel-nucleus", "rel", "Finite nucleus and QED",
         "Gaussian or Fermi nuclear charge distributions and the Uehling vacuum-polarization potential.",
         "catrina-scf", scf_kit("rhf", "dyall-v2z") + (
             Field("--hamiltonian", "choice", "Hamiltonian", "sfx2c1e", choices=HAMILTONIANS),
             Field("--nucleus", "choice", "Nuclear model", "fermi", choices=("gaussian", "fermi")),
             Field("--uehling", "bool", "Uehling vacuum polarization (QED)", True),
             Field("--self-energy", "choice", "Electron self-energy (QED)", "none", choices=("none", "fg", "pz"),
                   omit_if="none",
                   help="fg: Flambaum–Ginges radiative potential (electric + magnetic terms); pz: Pyykkö–Zhao "
                        "Gaussian (29 ≤ Z ≤ 83)"),
             Field("--wichmann-kroll", "bool", "Wichmann–Kroll vacuum polarization", False),
             Field("--recoil", "bool", "Nuclear recoil (mass shifts)", False),
             Field("--nuclear-mass-numbers", "text", "Mass numbers (comma list)", "",
                   help="Isotopes for the nuclear radii, e.g. 197,1; empty = most abundant."), CONV),
         example="finite-nucleus-qed", outputs="SCF JSON and log"),
    # ------------------------------------------------------------------ Dirac
    Calc("dirac-scf", "dirac", "Dirac–Hartree–Fock / Dirac–Kohn–Sham",
         "Four-component SCF with Coulomb, Gaunt or full Breit electron–electron interaction.",
         "catrina-scf", scf_kit("dhf", "6-31G", ("dhf", "dks")) + (
             Field("--interaction", "choice", "Electron interaction", "coulomb", choices=("coulomb", "gaunt", "breit")),
             CONV),
         example="dhf-water", outputs="SCF JSON with positive- and negative-energy spinors"),
    Calc("dirac-gtensor", "dirac", "EPR g tensor",
         "g tensor of a Kramers doublet from a four-component open-shell state.",
         "catrina-scf", scf_kit("dhf", "6-31G", ("dhf", "dks"), mult=2), fixed=("--gtensor",),
         example="gtensor-li", outputs="g tensor and Δg (ppt) in the log and JSON"),
    Calc("dirac-hyperfine", "dirac", "Hyperfine coupling tensors",
         "Hyperfine A tensors of a Kramers doublet at the chosen nuclei.",
         "catrina-scf", scf_kit("dhf", "cc-pVTZ", ("dhf", "dks"), mult=2) + (
             Field("--hyperfine", "text", "Atoms (1-based, comma list)", "1", required=True),
             Field("--g-nuclear", "text", "Nuclear g factors (same order)", "",
                   help="e.g. 2.170951 for 7Li; empty = 1 for each atom")),
         example="hyperfine-li", outputs="A tensors (MHz) in the log and JSON"),
    # ------------------------------------------------------------------ structure
    Calc("geom-full", "geom", "Optimization + frequencies at any level",
         "Optimization and harmonic frequencies with the complete energy of the calculation — any Hamiltonian, "
         "finite nuclei and QED, correlation, solvent — with frozen atoms if wanted; reports imaginary "
         "frequencies. For diatomics also ωe xe, Be and the Dunham constants.",
         "catrina-scf", scf_kit("rhf", "cc-pVDZ") + (
             Field("--hamiltonian", "choice", "Hamiltonian", "nr", choices=HAMILTONIANS),
             Field("--correlation", "choice", "Correlation", "none",
                   choices=CORRELATION, omit_if="none"),
             Field("--cas", "text", "Active space n,m (CASSCF/NEVPT2)", ""),
             Field("--qed", "bool", "QED (Uehling + self-energy + Wichmann–Kroll)", False),
             Field("--freeze", "text", "Frozen atoms (1-based, comma list)", "",
                   help="Their coordinates do not move; the frequencies use the partial Hessian of the others."),
             Field("--frequencies", "bool", "Then compute frequencies", True)),
         fixed=("--optimize",), example="opt-freq", slow=True,
         outputs="<name>_opt.xyz, frequencies and number of imaginary frequencies in the log and JSON"),
    Calc("geom-opt", "geom", "Geometry optimization",
         "Minimum-energy structure (BFGS) with the chosen method — a CATRINA calculation by itself, no QTAIM — "
         "optionally followed by frequencies.",
         "catrina-scf", scf_kit("rks", "6-31G*") + (
             Field("--frequencies", "bool", "Then compute frequencies", False),),
         fixed=("--optimize",), example="opt-freq", outputs="optimized .xyz, SCF JSON with the trajectory"),
    Calc("geom-freq", "geom", "Vibrational frequencies and IR",
         "Harmonic frequencies, normal modes, IR intensities and thermochemistry.",
         "catrina-scf", scf_kit("rks", "6-31G*") + (
             Field("--optimize", "bool", "Optimize the geometry first", True),
             Field("--isotopes", "text", "Isotopes (atom=mass, comma list)", "",
                   help="e.g. 2=2,3=2 for D2O; empty = most abundant isotopes")),
         fixed=("--frequencies",), example="opt-freq", outputs="frequencies and modes in the JSON (Plot Studio: IR)"),
    Calc("geom-analysis", "geom", "Geometry analysis (no calculation)",
         "Bond lengths, angles, dihedrals, centre of mass, moments of inertia, rotational constants, point group "
         "and nuclear repulsion of any structure or calculation file.",
         "catrina-geom", (Field("file", "file", "Molecule", required=True, filter=ANY_FILE, copy=False),
                          Field("--bond-scale", "float", "Bond criterion (x covalent radii)", 1.2),
                          Field("--json", "save", "Also as JSON (optional)", "", filter="JSON (*.json)"),
                          Field("--xyz", "save", "Also the geometry as .xyz (optional)", "", filter="XYZ (*.xyz)")),
         outputs="report in the log; JSON and .xyz if chosen",
         start="any structure or calculation file (the last geometry of an optimization is used)"),
    Calc("geom-raman", "geom", "Raman spectrum",
         "Raman activities from polarizability derivatives (rhf/rks).",
         "catrina-scf", scf_kit("rhf", "6-31G*", ("rhf", "rks")),
         fixed=("--frequencies", "--raman"), example="raman", outputs="Raman activities in the JSON"),
    # ------------------------------------------------------------------ spectra
    Calc("spectra-uvvis", "spectra", "Excited states and UV-Vis",
         "Linear-response TDHF/TDDFT (or TDA) excitation energies, oscillator strengths and spectrum.",
         "catrina-scf", scf_kit("rks", "6-31+G*") + (
             Field("--excited", "int", "Number of states", 6, required=True),
             Field("--tda", "bool", "Tamm–Dancoff approximation", False),
             Field("--triplets", "bool", "Triplet excitations", False),
             Field("--fwhm", "float", "Broadening FWHM (eV)", 0.3)),
         example="uvvis-h2co", outputs="excitations in the JSON, spectrum PNG (Plot Studio: UV-Vis)"),
    # ------------------------------------------------------------------ properties
    Calc("props-pol", "props", "Dipole polarizability",
         "Static polarizability tensor (analytic response for rhf/rks).",
         "catrina-scf", scf_kit("rks", "aug-cc-pVDZ"), fixed=("--polarizability",), example="polarizability",
         outputs="α tensor, isotropic and anisotropic values"),
    Calc("props-efg", "props", "Electric field gradients",
         "Field gradients and nuclear quadrupole couplings at every nucleus.",
         "catrina-scf", scf_kit("rhf"), fixed=("--efg",), example="efg", outputs="EFG tensors, η and couplings"),
    Calc("props-nmr", "props", "NMR shielding (GIAO)",
         "Gauge-including NMR shielding tensors (nonrelativistic rhf/rks).",
         "catrina-scf", scf_kit("rhf", methods=("rhf", "rks")), fixed=("--nmr",), example="nmr",
         outputs="isotropic shieldings and anisotropies (ppm)"),
    Calc("props-current", "props", "Induced current density (GIAO)",
         "Magnetically induced current density, GIMIC-type: streamline map above the molecular plane, an "
         "animation of the flow, and ring-current strengths (nA/T; positive = diatropic = aromatic).",
         "catrina-scf", scf_kit("rhf", "6-31G*", ("rhf", "rks", "uhf", "uks")) + (
             Field("--hamiltonian", "choice", "Hamiltonian", "nr",
                   choices=("nr", "sfx2c1e", "dkh1", "dkh2", "dkh3", "dkh4", "dkh5")),
             Field("--current-relativistic", "bool", "Scalar-relativistic current (sfX2C/DKH orbitals)", False,
                   help="relativistic orbitals with the London derivative of the relativistic Hamiltonian; the "
                        "magnetic operators stay nonrelativistic and spin-orbit coupling is not included"),
             Field("--ring-current", "text", "Bonds cut by the integration plane (i,j[@ring atoms]; …)", "1,2",
                   help="1-based atoms of a ring bond; the half plane goes from the ring centre (centroid of the atoms "
                        "after @, default all) through it"),
             Field("--current-plane", "text", "Plane (atoms:1,2,3 | points:… | vectors:…; empty = molecule)", "",
                   help="atoms:i,j,k best plane through atoms; points:x,y,z;x,y,z;x,y,z (Å); vectors:origin;a;b (Å)"),
             Field("--current-height", "float", "Map distance from the plane (bohr)", 1.0),
             Field("--current-size", "float", "Half width of the map (bohr, 0 = automatic)", 0.0, omit_if=0.0),
             Field("--current-points", "int", "Points per side", 91),
             Field("--current-cube", "text", "3D grid spacing (bohr; empty = no cube)", "",
                   help="writes cube files Jx, Jy, Jz, |J| and a VTK vector field for ParaView"),
             Field("--current-field", "text", "Field direction x,y,z (empty = plane normal)", ""),
             Field("--no-current-animation", "bool", "No flow animation", False)),
         fixed=("--current-density",), example="current-benzene", slow=True,
         outputs="_current.png, _current_flow.gif, _current_plane.npz and ring currents in the JSON"),
    Calc("props-magnetic", "props", "Magnetic properties: NICS, magnetizability, J couplings",
         "Nucleus-independent chemical shifts at ring centres, bond midpoints or any point, NICS_zz maps (the "
         "induced magnetic field) on a plane, the GIAO magnetizability tensor, NMR spin–spin coupling constants "
         "(FC + SD + PSO + DSO) and nonrelativistic hyperfine tensors (uhf/uks).",
         "catrina-scf", scf_kit("rhf", "6-31G*", ("rhf", "rks", "uhf", "uks")) + (
             Field("--nmr", "bool", "Nuclear shieldings too", True),
             Field("--nics", "text", "NICS points (ring:1,2,3,4,5,6@0,1 | atoms:i,j | points:x,y,z;…)", "",
                   help="several separated by |; ring:… gives NICS(0) and NICS(1) with NICS_zz along the ring normal"),
             Field("--nics-plane", "text", "NICS map plane (atoms:1,2,3 | points:… | vectors:…; empty = none)", ""),
             Field("--nics-height", "float", "Map distance from the plane (Å)", 1.0),
             Field("--nics-size", "float", "Half width of the map (Å)", 5.0),
             Field("--nics-points", "int", "Points per side of the map", 41),
             Field("--magnetizability", "bool", "Magnetizability tensor (rhf/rks)", False),
             Field("--ssc", "text", "Spin–spin couplings J (all | pairs 1,2,1,3; empty = none)", "",
                   help="rhf/uhf; isotopes: the most abundant magnetic one of each element (¹H, ¹³C, ¹⁷O, ...)"),
             Field("--hyperfine", "text", "Hyperfine tensors of atoms (uhf/uks; 1,2,…)", "")),
         example="nics-benzene",
         outputs="NICS table and _nics.cplane.npz/.vtk/.csv map, χ (au and 10⁻³⁰ J/T²), J (Hz), A (MHz) in the JSON"),
    Calc("props-from-wfx", "props", "Magnetic response from a WFX / WFN / Molden file",
         "Starts from the wave function of another program (AIMAll WFX/WFN, Molden, fchk, gbw): the basis of the "
         "file is used as it is, the SCF converges from the file's density, and CATRINA computes the GIAO response "
         "the file does not contain — shieldings, NICS, induced currents — and can write the result as WFX/WFN.",
         "catrina-scf", (Field("structure", "file", "Wave-function file", required=True, filter=WAVEFUNCTIONS),
                         method("rhf", ("rhf", "rks", "uhf", "uks")), XC, CHARGE, MULT,
                         Field("--nmr", "bool", "NMR shieldings (GIAO)", True),
                         Field("--nics", "text", "NICS points (ring:… | atoms:i,j | points:…)", ""),
                         Field("--nics-plane", "text", "NICS map plane (empty = none)", ""),
                         Field("--current-density", "bool", "Induced current density map", False),
                         Field("--current-plane", "text", "Current plane (empty = molecule)", ""),
                         Field("--wfx", "bool", "Write the converged wave function as WFX/WFN", True)),
         fixed=("--basis", "file"), example="wfx-nmr-water",
         outputs="shieldings, NICS, current maps; _rhf.wfx/.wfn for AIMAll or Multiwfn"),
    Calc("props-pauli", "props", "Pauli relativistic corrections",
         "First-order mass–velocity and Darwin corrections of a nonrelativistic SCF.",
         "catrina-scf", scf_kit("rhf"), fixed=("--pauli",), example="pauli", outputs="corrections in Eh"),
    Calc("props-field", "props", "Molecule in an electric field",
         "Uniform electric field added to the Hamiltonian (finite-field properties, Stark effect).",
         "catrina-scf", scf_kit("rhf", "aug-cc-pVDZ") + (
             Field("--field", "text", "Field Fx,Fy,Fz (au)", "0,0,0.005", required=True),),
         example="electric-field", outputs="energy and dipole in the field"),
    # ------------------------------------------------------------------ analysis
    Calc("analysis-fukui", "analysis", "Fukui functions",
         "N±1 calculations and condensed Fukui indices (electrophilic, nucleophilic, radical attack).",
         "catrina-scf", scf_kit("rks", "6-31G*"), fixed=("--fukui",), example="fukui",
         outputs="Fukui table in the log, cube files of f⁺, f⁻, f⁰"),
    Calc("analysis-ibo", "analysis", "Intrinsic bond orbitals",
         "IAO charges and intrinsic bond orbitals (Knizia) — a chemist's picture of the bonds.",
         "catrina-scf", scf_kit("rks"), fixed=("--ibo",), example="ibo", outputs="IAO charges, IBO populations"),
    Calc("analysis-arom", "analysis", "Aromaticity indices",
         "Iring, MCI, PDI and HOMA of a ring from fuzzy-atom delocalization indices.",
         "catrina-scf", scf_kit("rhf", "6-31G") + (
             Field("--aromaticity", "text", "Ring atoms in order (1-based)", "1,2,3,4,5,6", required=True),
             Field("--partition", "choice", "Atom partition", "becke", choices=("becke", "hirshfeld"))),
         example="aromaticity", outputs="aromaticity indices in the log and JSON"),
    Calc("analysis-bond", "analysis", "Chemical bond of a dimer",
         "Bond critical point (ρ, ∇²ρ, G, V, H, |V|/G, ELF), exact QTAIM N, LI, DI of homonuclear dimers, "
         "σ/π/δ/φ decomposition, formal and effective bond orders (also of CASSCF natural orbitals), "
         "maps of ρ, the Laplacian, ELF and H in the bond plane.",
         "catrina-scf", scf_kit("rhf", "cc-pVTZ") + (
             Field("--hamiltonian", "choice", "Hamiltonian", "nr", choices=HAMILTONIANS),
             Field("--correlation", "choice", "Correlation", "none", choices=CORRELATION, omit_if="none"),
             Field("--cas", "text", "Active space n,m", ""),
             Field("--bond-analysis", "text", "Atoms of the bond (i,j)", "1,2", required=True),
             Field("--aim-properties", "bool", "AIMAll property set (homonuclear): CPs and atoms", False,
                   help="every CP property and the atomic properties (charges, L, K, dipoles, quadrupoles, moments, "
                        "virial energies); writes <name>_aim.sum"),
             Field("--aim-ehrenfest", "bool", "  + Ehrenfest forces and virials (costly)", False),
             Field("--aim-feynman", "bool", "  + Feynman forces", False),
             Field("--aim-ias", "bool", "  + interatomic-surface properties", False),
             Field("--aim-ids", "bool", "  + isodensity surfaces, ESP statistics, volumes (costly)", False),
             Field("--iqa", "choice", "IQA (nonrelativistic)", "", choices=("", "qtaim"), omit_if="")),
         example="bond-n2", outputs="bond descriptors in the log and JSON, map PNGs"),
    Calc("analysis-scan", "analysis", "Dissociation curve with bond analysis",
         "Stretches the bond I–J step by step (relaxed: the other atoms are optimized) and analyses the bond "
         "at every point: energy curve, BCP descriptors, DI, bond orders and an animation of the maps.",
         "catrina-scf", scf_kit("rhf", "cc-pVTZ") + (
             Field("--hamiltonian", "choice", "Hamiltonian", "nr", choices=HAMILTONIANS),
             Field("--correlation", "choice", "Correlation", "none", choices=CORRELATION, omit_if="none"),
             Field("--cas", "text", "Active space n,m", ""),
             Field("--qed", "bool", "QED (Uehling + self-energy + Wichmann–Kroll)", False),
             Field("--scan", "text", "I,J,R0,R1,N (Å)", "1,2,1.0,4.0,13", required=True)),
         example="scan-n2", slow=True, outputs="<name>_scan/: CSV, JSON, PNG curves and a GIF of the maps"),
    Calc("analysis-elf", "analysis", "ELF basins",
         "Topological analysis of the electron localization function: attractors, core and valence basins.",
         "catrina-scf", scf_kit("rks"), fixed=("--elf-basins",), example="elf-basins",
         outputs="basin populations, ELF cube"),
    # ------------------------------------------------------------------ correlation
    Calc("corr-energy", "corr", "Correlated energy (any method, any Hamiltonian)",
         "Static (CASSCF, CASCI, DMRG, HCI, FCI) and dynamic correlation (MP2…MP4, SCS/SOS-MP2, CISD(+Q), CEPA, "
         "ACPF, AQCC, CCD, CCSD(T), QCISD(T), BCCD(T), CCSDT(Q), CCSDTQ, NEVPT2, CASPT2, MRCISD) on rhf/uhf "
         "(scalar Hamiltonians), ghf (spin–orbit X2C/ZORA) or dhf (Dirac–Coulomb–Gaunt/Breit) references, with "
         "the static/dynamic indices I_ND and I_D and the T1/D1/D2/M diagnostics.",
         "catrina-scf", (STRUCT, Field("--method", "choice", "Reference", "rhf", choices=("rhf", "uhf", "ghf", "dhf"),
                                       help="rhf/uhf with scalar Hamiltonians, ghf with spin-orbit ones, dhf = "
                                            "four-component"),
                         Field("--hamiltonian", "choice", "Hamiltonian (rhf/uhf/ghf)", "nr", choices=HAMILTONIANS),
                         Field("--interaction", "choice", "Two-electron interaction (dhf)", "coulomb",
                               choices=("coulomb", "gaunt", "breit")),
                         BASIS, CHARGE, MULT,
                         Field("--correlation", "choice", "Method", "ccsd(t)", choices=CORRELATION[1:]),
                         Field("--cas", "text", "Active space n,m (multireference)", "",
                               help="electrons,orbitals: spatial orbitals for rhf/uhf, spinors for ghf/dhf"),
                         Field("--cas-guess", "choice", "CASSCF start", "auto", choices=("auto", "scf", "no"),
                               help="auto: SCF orbitals and natural orbitals, the lowest solution is kept"),
                         Field("--frozen-core", "text", "Frozen core (number or auto)", "0"),
                         Field("--corr-roots", "int", "Roots (CI/CASSCF state average)", 1),
                         Field("--hci-eps1", "float", "HCI selection threshold", 1e-4)),
         example="corr-water", outputs="energies, natural occupations, I_ND/I_D and diagnostics in the log and JSON"),
    Calc("corr-several", "corr", "Several correlation methods on one reference",
         "One SCF and a list of correlated methods on it (comma list, e.g. mp2,mp4,ccsd(t),casscf,nevpt2); a "
         "method that fails is recorded and the others go on.",
         "catrina-scf", (STRUCT, Field("--method", "choice", "Reference", "rhf", choices=("rhf", "uhf", "ghf", "dhf")),
                         Field("--hamiltonian", "choice", "Hamiltonian (rhf/uhf/ghf)", "nr", choices=HAMILTONIANS),
                         BASIS, CHARGE, MULT,
                         Field("--correlation", "text", "Methods (comma list)", "mp2,mp3,ccsd(t),casscf,nevpt2",
                               required=True),
                         Field("--cas", "text", "Active space n,m", ""),
                         Field("--frozen-core", "text", "Frozen core (number or auto)", "0")),
         example="corr-water", outputs="correlation_methods block of the JSON, one entry per method"),
    Calc("corr-benchmark", "corr", "Benchmark matrix: Hamiltonians × methods × basis sets",
         "Every Hamiltonian × correlation method (static and dynamic) × basis set, contracted and decontracted, "
         "on a structure or along a dissociation curve: energy matrix, R_e, D_e, ω_e, the static/dynamic "
         "decomposition of bond formation and breaking (E_static = CASSCF − HF, E_dynamic = NEVPT2/CASPT2/MRCI − "
         "CASSCF, I_ND, I_D) and figures; runs here in parallel or writes LSF/Slurm/PBS scripts.",
         "catrina-benchmark", (
             Field("--dimer", "text", "Dimer (two elements)", "Au,Au", help="e.g. Au,Au or Pb,O; along z"),
             Field("--distances", "text", "Distances (Å) start:stop:step or list", "2.2:3.4:0.1"),
             Field("--structures", "files", "Or structures (single points)", "", filter=STRUCTURES),
             Field("--hamiltonians", "text", "Hamiltonians (comma list or all)", "nr,sfx2c1e,dkh2,x2c1e,dc",
                   help="nr, sfx2c1e, dkh1-dkh5, zora (rhf/uhf); x2c1e, x2c1e-snso, zora-so (ghf); dc, dcg, dcb "
                        "(four-component Dirac-Coulomb, -Gaunt, -Breit)"),
             Field("--methods", "text", "Methods (comma list, hf included)", "hf,mp2,ccsd(t),casscf,nevpt2"),
             Field("--basis", "text", "Basis sets (separated by |)", "dyall-v2z"),
             Field("--contraction", "choice", "Contraction", "both", choices=("both", "contracted", "decontracted")),
             Field("--cas", "text", "Active space n,m (spatial; doubled for spinors)", "2,2"),
             Field("--frozen-core", "text", "Frozen core (number or auto)", "auto"),
             Field("--reference", "choice", "Scalar reference", "auto", choices=("auto", "rhf", "uhf")),
             Field("--charge", "text", "Charge", "", omit_if=""),
             Field("--multiplicity", "text", "Multiplicity", "", omit_if=""),
             Field("--workdir", "text", "Folder", "benchmark", required=True),
             Field("--workers", "int", "Jobs at the same time (here)", 1),
             Field("--scheduler", "choice", "Or write batch scripts for", "", choices=("", "lsf", "slurm", "pbs"),
                   omit_if=""),
             Field("--resources", "text", "Batch resources", "", omit_if="",
                   help="e.g. cpus=8,mem=32G,time=24:00,queue=q_residual"),
             Field("--dry-run", "bool", "Only write the matrix", False)),
         example="bench-lih", slow=True,
         outputs="benchmark_results.csv/.json, benchmark_report.md, curves_*.png, static_dynamic.png"),
    Calc("corr-report", "corr", "Report of a benchmark folder",
         "Collects the finished jobs of a benchmark (also after batch runs) and writes the tables, constants and "
         "figures.", "catrina-benchmark",
         (Field("--report", "text", "Benchmark folder", "benchmark", required=True),),
         outputs="benchmark_report.md, CSV, JSON, figures"),
    # ------------------------------------------------------------------ IQA
    Calc("iqa-scf", "iqa", "IQA of a HF / DFT density",
         "Interacting quantum atoms: atomic self-energies and pairwise classical and exchange-correlation "
         "interaction energies that add up to the total energy.",
         "catrina-scf", scf_kit("rhf", "6-31G", ("rhf", "uhf", "rks", "uks")) + (
             Field("--iqa", "choice", "Atoms defined by", "qtaim", choices=("qtaim", "becke"),
                   help="qtaim = zero-flux basins (Bader); becke = fuzzy Becke atoms (faster)"),
             Field("--iqa-grid", "choice", "Grid", "normal", choices=("coarse", "normal", "fine"))),
         example="iqa-qtaim", outputs="IQA tables (self, interaction, Vcl, Vxc) in the log and JSON", slow=True),
    Calc("iqa-correlated", "iqa", "IQA of a correlated wave function",
         "IQA from the MP2, CCSD, FCI or CASSCF one- and two-particle density matrices.",
         "catrina-scf", (STRUCT, Field("--basis", "text", "Basis set", "6-31G", required=True), CHARGE, MULT,
                         Field("--iqa", "choice", "Atoms defined by", "qtaim", choices=("qtaim", "becke")),
                         Field("--iqa-wavefunction", "choice", "Wave function", "fci",
                               choices=("mp2", "ccsd", "fci", "casscf")),
                         Field("--iqa-cas", "text", "CASSCF active space (electrons,orbitals)", "",
                               help="only for casscf, e.g. 4,4"),
                         Field("--iqa-grid", "choice", "Grid", "normal", choices=("coarse", "normal", "fine"))),
         fixed=("--method", "rhf"), example="iqa-fci", outputs="correlated IQA tables", slow=True),
    # ------------------------------------------------------------------ environment
    Calc("env-pcm", "env", "Implicit solvent (PCM)",
         "Polarizable continuum: C-PCM, COSMO, IEF-PCM or SS(V)PE in any solvent.",
         "catrina-scf", scf_kit("rks", "6-31G*") + (
             Field("--pcm", "choice", "Model", "IEF-PCM", choices=("C-PCM", "COSMO", "IEF-PCM", "SS(V)PE")),
             Field("--solvent", "text", "Solvent", "water", help="water, acetonitrile, dmso, methanol, …")),
         example="pcm-water", outputs="solvated energy and solvation free energy"),
    Calc("env-charges", "env", "Point-charge embedding (QM/MM)",
         "Electrostatic embedding in external point charges read from a file.",
         "catrina-scf", scf_kit("rhf", "6-31G*") + (
             Field("--point-charges", "file", "Point charges", required=True, filter=CHARGES,
                   help="Text file with one charge per line: q x y z (Å); '#' starts a comment."),),
         example="point-charges", outputs="embedded energy and the charge–charge term"),
    Calc("env-fde", "env", "Frozen-density embedding",
         "Subsystem DFT: the molecule in the frozen (or relaxed, freeze-and-thaw) density of an environment.",
         "catrina-scf", scf_kit("rks", "6-31G", ("rks", "rhf")) + (
             Field("--fde", "file", "Environment structure", required=True, filter=STRUCTURES),
             Field("--fde-charge", "int", "Environment charge", 0, omit_if=0),
             Field("--fde-kinetic", "text", "Nonadditive kinetic functional", "gga_k_lc94"),
             Field("--freeze-thaw", "bool", "Freeze-and-thaw (relax the environment too)", True)),
         example="fde-dimer", outputs="embedded energy, interaction energy"),
    # ------------------------------------------------------------------ dynamics
    Calc("md-bomd", "md", "Born–Oppenheimer molecular dynamics",
         "Velocity-Verlet trajectory on the SCF surface, with Bussi or Berendsen thermostat.",
         "catrina-scf", scf_kit("rks", "6-31G") + (
             Field("--md", "int", "Steps", 40, required=True),
             Field("--dt", "float", "Time step (au; 10 au = 0.24 fs)", 10.0),
             Field("--temperature", "float", "Temperature (K)", 300.0),
             Field("--thermostat", "choice", "Thermostat", "bussi", choices=("bussi", "berendsen")),
             Field("--tau", "float", "Coupling time (au)", 400.0)),
         example="md-bussi", outputs="trajectory .xyz, energies in the JSON (Plot Studio: MD)", slow=True),
    # ------------------------------------------------------------------ QTAIM engine (Run QTAIM dialog)
    Calc("qtaim-run", "qtaim", "Relativistic QTAIM analysis",
         "Critical points, bond paths, basins and atomic properties of the four-component density.",
         "catrina-engine", dialog={}, example="qtaim-water",
         outputs="results folder: open it in the 3D viewer, tables and maps"),
    Calc("qtaim-states", "qtaim", "QTAIM of several SCF states",
         "Compare the topology of DHF with HF/DFT densities of the same molecule.",
         "catrina-engine", dialog={"scf_states": "rhf,rks/b3lyp"}, example="qtaim-scf-states"),
    Calc("qtaim-correlated", "qtaim", "Correlated QTAIM (post-HF)",
         "QTAIM of relativistic MP2, CCSD, CI or CASSCF densities, with delocalization indices from the "
         "pair density.", "catrina-engine", dialog={"density": "gccsd"}, example="qtaim-ccsd", slow=True),
    Calc("qtaim-maps", "qtaim", "Laplacian, maps and cube files",
         "Laplacian critical points of every atom, contour maps on molecular planes and cube files.",
         "catrina-engine", dialog={"laplacian_cps_atoms": "all", "laplacian_maps": True,
                                   "cubes": ["rho", "laplacian"]}, example="qtaim-maps-cubes"),
    Calc("qtaim-gbw", "qtaim", "QTAIM of an ORCA calculation",
         "Analyse ORCA .gbw wave functions (X2C, DKH, ZORA or nonrelativistic) with the same engine.",
         "catrina-engine", dialog={}),
    # ------------------------------------------------------------------ tools
    Calc("tool-plot", "tools", "Publication figure of a spectrum",
         "UV-Vis, IR, Raman, SCF convergence or MD figures from one or more result files.",
         "catrina-plot", (Field("results", "files", "Result files", required=True, filter=JSON, copy=False),
                          Field("--kind", "choice", "Figure", "uvvis",
                                choices=("uvvis", "ir", "raman", "convergence", "md")),
                          Field("--style", "choice", "Style", "journal-1col",
                                choices=("journal-1col", "journal-2col", "presentation")),
                          Field("--overlay", "bool", "Overlay several files in one axis", False),
                          Field("--labels", "text", "Series labels (comma list)", ""),
                          Field("--fwhm", "float", "Broadening FWHM", 0.3),
                          Field("--shape", "choice", "Line shape", "gaussian", choices=("gaussian", "lorentzian")),
                          Field("--out", "save", "Figure file", "figure.pdf", required=True, filter=FIGURES)),
         example="plot-uvvis", outputs="PDF/PNG/SVG figure with provenance metadata"),
    Calc("tool-wfn-plane", "tools", "Plane maps from a wave-function file",
         "As AIMAll does from a WFX: ρ, ∇ρ, ∇²ρ, G, K, V, H, ELF, LOL, RDG, sign(λ₂)ρ, IRI, ESP, spin density and "
         "orbitals on any plane, from WFX, WFN, Molden, fchk, gbw or CATRINA files, exported for ParaView, VisIt, "
         "Excel/Origin and CATRINA's Plot Studio.",
         "catrina-field", (Field("subcommand", "choice", "Grid", "plane", choices=("plane",)),
                           Field("wavefunction", "file", "Wave-function file", required=True, filter=WAVEFUNCTIONS),
                           Field("--plane", "text", "Plane (atoms:1,2,3 | points:… | vectors:…; empty = molecule)", ""),
                           Field("--props", "text", "Properties", "rho,lap,elf,H",
                                 help="rho,grad,lap,G,K,V,H,elf,lol,rdg,sl2rho,iri,esp,spin,mo:homo,mo:lumo,mo:N"),
                           Field("--points", "int", "Points per side", 151),
                           Field("--height", "float", "Shift along the normal (Å)", 0.0, omit_if=0.0),
                           Field("--size", "text", "Half width (Å; empty = automatic)", ""),
                           Field("--formats", "text", "Formats (npz,csv,vtk,vts,cube,dat)", "npz,csv,vtk,vts")),
         example="wfx-plane-water", outputs="_plane.cplane.npz (Plot Studio), .vtk/.vts (ParaView), .csv, cubes"),
    Calc("tool-wfn-cube", "tools", "3D grids from a wave-function file",
         "Cubes of any density property or orbital of a WFX, WFN, Molden, fchk or gbw file, in the common volume "
         "formats: Gaussian cube, VTK XML (.vti, ParaView), OpenDX (.dx: VMD, PyMOL, Chimera), XCrySDen (.xsf: "
         "VESTA, Ovito) and NumPy.",
         "catrina-field", (Field("subcommand", "choice", "Grid", "cube", choices=("cube",)),
                           Field("wavefunction", "file", "Wave-function file", required=True, filter=WAVEFUNCTIONS),
                           Field("--props", "text", "Properties", "rho,elf"),
                           Field("--spacing", "float", "Grid step (bohr)", 0.2),
                           Field("--margin", "float", "Space around the nuclei (bohr)", 4.0),
                           Field("--formats", "text", "Formats (cube,vti,vtk,dx,xsf,npz)", "cube,vti")),
         example="wfx-cube-water", outputs="cube/.vti/.dx/.xsf files of each property"),
    Calc("tool-cube", "tools", "Render a cube file (VTK)",
         "Isosurfaces, volume rendering or a cut plane of a cube file, as a high-resolution picture.",
         "catrina-view", (Field("--cube", "file", "Cube file", required=True, filter=CUBE, copy=False),
                          Field("--iso", "text", "Isovalues (au, space separated)", "0.05"),
                          Field("--both-signs", "bool", "Also the negative isovalue", True),
                          Field("--volume", "bool", "Volume rendering", False),
                          Field("--plane", "text", "Cut plane normal nx,ny,nz", ""),
                          Field("--size", "int", "Picture size (px)", 1600),
                          Field("--png", "save", "Picture", "render.png", required=True, filter="PNG (*.png)")),
         outputs="PNG picture"),
    Calc("tool-mode", "tools", "Animate a vibrational mode",
         "Off-screen animation (GIF) and picture of a normal mode from a frequencies calculation.",
         "catrina-view", (Field("--frequencies-json", "file", "Frequencies result", required=True, filter=JSON,
                                copy=False),
                          Field("--mode", "int", "Mode index (0-based)", 0),
                          Field("--gif", "save", "Animation", "mode.gif", filter="GIF (*.gif)"),
                          Field("--png", "save", "Picture", "mode.png", filter="PNG (*.png)")),
         example="view-mode", outputs="GIF animation and PNG"),
    Calc("tool-campaign", "tools", "Run a campaign of jobs",
         "A dependency graph of CATRINA jobs, cached and run in parallel, locally, with MPI or on a cluster.",
         "catrina-campaign", (Field("campaign", "file", "Campaign file", required=True, filter=CAMPAIGN),
                              Field("--workers", "int", "Parallel workers", 2),
                              Field("--dry-run", "bool", "Only show the order and cache keys", False),
                              Field("--force", "bool", "Ignore the cache", False),
                              Field("--mpi", "bool", "Distribute over MPI ranks", False),
                              Field("--scheduler", "choice", "Write batch scripts for", "",
                                    choices=("", "slurm", "pbs", "lsf"))),
         example="campaign-ladder", outputs="one folder per job and a manifest.json"),
    Calc("tool-inspect", "tools", "Read a file of another program",
         "What a file of Gaussian, GAMESS, ORCA, Molden, AIM (.wfx/.wfn), Psi4, NWChem, Molpro, Q-Chem, ... holds "
         "(geometry, basis, orbitals, check), and its conversion to .xyz, Molden or the CATRINA source container.",
         "catrina-convert", (Field("file", "file", "File", required=True, filter=ANY_FILE, copy=False),
                             Field("--xyz", "save", "Geometry as .xyz (optional)", "", filter="XYZ (*.xyz)"),
                             Field("--molden", "save", "Wave function as Molden (optional)", "",
                                   filter="Molden (*.molden)"),
                             Field("--container", "save", "CATRINA source container (optional)", "",
                                   filter="JSON (*.json)")),
         outputs="a description in the log; the files chosen",
         start="a file of another program (nothing is calculated)"),
    Calc("tool-selftest", "tools", "Self-test of the engine",
         "Quick check that the analysis engine and its numerical libraries work on this computer.",
         "catrina-engine", fixed=("--self-test",), outputs="PASS/FAIL report in the console"),
    # ------------------------------------------------------------------ reactions and search
    Calc("react-ts", "react", "Transition state from a guess (P-RFO, like OptTS / Opt=TS)",
         "Saddle-point search by partitioned rational-function steps with Bofill Hessian updates, then the "
         "frequencies (exactly one imaginary) and, optionally, the IRC down to both minima. Any Hamiltonian: "
         "analytic gradients for rhf/uhf/rks/uks with nr or sfx2c1e, finite differences of the complete energy "
         "otherwise (dhf, dks, 2c, correlation, QED, solvent).",
         "catrina-ts", (STRUCT, method("rhf"), XC, Field("--hamiltonian", "choice", "Hamiltonian", "nr",
                                                         choices=HAMILTONIANS),
                        Field("--basis", "text", "Basis set", "def2-SVP", required=True, help=BASIS.help), CHARGE,
                        MULT, Field("--irc", "int", "IRC steps per direction (0 = none)", 20, omit_if=0),
                        Field("--ts-mode", "int", "Hessian mode to follow (0 = lowest)", 0, omit_if=0),
                        Field("--recalc-hessian", "int", "Exact Hessian every N steps (0 = only at the start)", 0,
                              omit_if=0)),
         example="ts-hcn", start="a guess of the transition-state structure",
         outputs="<name>_ts.xyz, _ts_mode.xyz (imaginary mode), _irc.xyz, _ts.json, _profile.png"),
    Calc("react-qst", "react", "Transition state from reactant and product (NEB-CI + P-RFO, like QST2 / NEB-TS)",
         "The nudged elastic band with climbing image between two minima (same atom order), then P-RFO from the "
         "climbing image along the band, the frequencies and the IRC.",
         "catrina-ts", (Field("--reactant", "file", "Reactant", required=True, filter=STRUCTURES),
                        Field("--product", "file", "Product", required=True, filter=STRUCTURES), method("rhf"), XC,
                        Field("--hamiltonian", "choice", "Hamiltonian", "nr", choices=HAMILTONIANS),
                        Field("--basis", "text", "Basis set", "def2-SVP", required=True, help=BASIS.help), CHARGE,
                        MULT, Field("--images", "int", "Interior NEB images", 8),
                        Field("--irc", "int", "IRC steps per direction (0 = none)", 0, omit_if=0)),
         example="ts-qst3", start="reactant and product structures", slow=True,
         outputs="<name>_neb.xyz (band), _ts.xyz, _ts.json, _profile.png"),
    Calc("react-ga", "react", "Global minimum of a cluster (genetic algorithm)",
         "Cut-and-splice genetic algorithm with local relaxation (Deaven-Ho) for clusters of one or more elements, "
         "on model potentials or at any CATRINA level (options in Extra options after '--').",
         "catrina-ga", (Field("composition", "text", "Composition (Au8, Au4Ag4, LJ13)", "LJ13", required=True),
                        Field("--potential", "choice", "Energy", "lj", choices=("lj", "morse", "qm")),
                        Field("--prescreen", "int", "qm: relax the K best model minima", 0, omit_if=0),
                        Field("--population", "int", "Population", 20),
                        Field("--generations", "int", "Maximum generations", 200),
                        Field("--seed", "int", "Random seed (0 = random)", 0, omit_if=0)),
         example="ga-lj13", start="only the composition",
         outputs="<name>_ga_best.xyz, _ga_minima.xyz, _ga.json, _ga_history.png"),
    Calc("react-dock", "react", "Docking of a ligand to a host, with quantum rescoring",
         "Lamarckian GA over position, orientation and torsions; UFF + Coulomb score; the best poses rescored by "
         "the quantum interaction energy (catrina-scf options in Extra options after '--').",
         "catrina-dock", (Field("host", "file", "Host / receptor", required=True, filter=STRUCTURES),
                          Field("ligand", "file", "Ligand", required=True, filter=STRUCTURES),
                          Field("--box", "float", "Box half-size (A, 0 = automatic)", 0.0, omit_if=0.0),
                          Field("--runs", "int", "Independent runs", 5),
                          Field("--rescore", "int", "Quantum rescoring of the K best poses", 0, omit_if=0)),
         example="dock-na-benzene", start="host and ligand structures (files or smiles:...)",
         outputs="<host>_<ligand>_dock_poses.xyz, _dock.json"),
    Calc("react-rate", "react", "Rate constant: transition-state theory with tunnelling (Wigner, Eckart)",
         "k(T) = kappa (kB T/h) exp(-dG/RT) from the Gibbs energies of the reactants and the transition state "
         "(rigid rotor, harmonic oscillator, 1 bar); kappa by Wigner or the exact asymmetric Eckart barrier. "
         "Give JSON results (catrina-scf --frequencies, catrina-ts) or .xyz files: these are computed first at "
         "the level below (minima optimized with frequencies, the transition state searched from the guess).",
         "catrina-rate", (Field("--reactant", "file", "Reactant (.json or .xyz)", required=True,
                                filter=STRUCTURES + ";;" + JSON),
                          Field("--ts", "file", "Transition state (.json or .xyz guess)", required=True,
                                filter=STRUCTURES + ";;" + JSON),
                          Field("--product", "file", "Product (optional: asymmetric Eckart)",
                                filter=STRUCTURES + ";;" + JSON),
                          Field("--temperatures", "text", "Temperatures (K): list or a:b:step", "298.15"),
                          Field("--e-ts", "float", "Single-point energy of the TS (Eh, optional)", None),
                          Field("level", "level", "Level for .xyz inputs (catrina-scf options)",
                                "--method rhf --basis def2-SVP")),
         example="rate-hcn", start="reactant, transition state and product: results or structures",
         outputs="the rate table in the log; --json for the numbers"),
    Calc("corr-cbs", "corr", "Complete-basis-set limit (Helgaker X^-3, Karton-Martin)",
         "catrina-scf once per basis of a correlation-consistent series, then the SCF and correlation energies "
         "extrapolated separately to the basis-set limit.",
         "catrina-cbs", (STRUCT, Field("--family", "text", "Basis family ({X} = cardinal letter)", "cc-pV{X}Z"),
                         Field("--cardinals", "text", "Cardinal numbers", "3,4"),
                         Field("--scf-scheme", "choice", "SCF extrapolation", "karton-martin",
                               choices=("karton-martin", "feller", "power", "none")),
                         Field("--corr-scheme", "choice", "Correlation extrapolation", "helgaker",
                               choices=("helgaker", "power")),
                         Field("level", "level", "Level (catrina-scf options, with --correlation)",
                               "--method rhf --correlation ccsd(t)")),
         example="cbs-he", start="a structure", outputs="the extrapolation table in the log"),
    Calc("corr-cp", "corr", "Interaction energy with counterpoise correction (Boys-Bernardi)",
         "E(AB) - E(A) - E(B) with every monomer also in the basis of the whole complex (ghost atoms): the "
         "basis-set superposition error and the corrected interaction energy at SCF and correlated levels.",
         "catrina-cp", (Field("structure", "file", "Complex", required=True, filter=STRUCTURES),
                        Field("--fragments", "text", "Fragments: two 1-based atom ranges", "1-3,4-6", required=True),
                        Field("--method", "choice", "Method", "rhf", choices=("rhf", "uhf", "rks", "uks")),
                        Field("--xc", "text", "Functional", "pbe0"),
                        Field("--basis", "text", "Basis set", "aug-cc-pVDZ", required=True),
                        Field("--correlation", "choice", "Correlation", "", choices=("", "mp2", "ccsd", "ccsd(t)")),
                        Field("--hamiltonian", "choice", "Hamiltonian", "nr", choices=("nr", "sfx2c1e")),
                        Field("--all-electron", "bool", "Correlate the cores too", False)),
         example="cp-water-dimer", start="the complex (the fragments are atom ranges)",
         outputs="the interaction-energy table in the log"),
    Calc("react-reactivity", "react", "Reactivity along a reaction path (reaction force, electronic flux, works)",
         "At every point of an IRC (the JSON of catrina-ts, or a multi-frame .xyz): E, the reaction force "
         "F = -dE/dxi, mu, eta, omega, the reaction electronic flux J = -dmu/dxi, the Hirshfeld charges and the "
         "condensed Fukui functions; the reaction works W1..W4 of the reactant, transition and product regions.",
         "catrina-reactivity", (Field("path", "file", "IRC (catrina-ts JSON or .xyz frames)", required=True,
                                      filter=JSON + ";;Structures (*.xyz)"),
                                Field("--descriptors", "choice", "Descriptors", "delta-scf",
                                      choices=("delta-scf", "koopmans")),
                                Field("--every", "int", "Analyse every k-th point", 2),
                                Field("--reactant", "choice", "Reactant end", "lower",
                                      choices=("lower", "backward", "forward")),
                                Field("level", "level", "Level (catrina-scf options)", "--method rhf --basis def2-SVP")),
         example="reactivity-hcn", start="the IRC of a transition-state search",
         outputs="<name>_reactivity.json, _reactivity.png (E, F, mu, J against xi)"),
    Calc("spectra-rt", "spectra", "Real-time electron dynamics (RT-TDHF / RT-TDDFT): spectrum or a laser pulse",
         "The density matrix propagated in time after a weak kick (absorption spectrum from the induced dipole) "
         "or under a sin^2 pulse; charges, orbital populations, dipole and the frontier descriptors mu, eta, "
         "omega of the instantaneous Fock matrix at every step.",
         "catrina-rt", (STRUCT, Field("--basis", "text", "Basis set", "def2-SVP", required=True),
                        Field("--method", "choice", "Method", "rhf", choices=("rhf", "rks")),
                        Field("--xc", "text", "Functional (rks; no range-separated hybrids)", "pbe0"),
                        Field("--kick", "float", "Kick strength (au; 0 = use the pulse)", 1e-4, omit_if=0.0),
                        Field("--field", "float", "Pulse amplitude E0 (au; 0 = kick)", 0.0, omit_if=0.0),
                        Field("--omega", "float", "Pulse frequency (Eh)", 0.3),
                        Field("--cycles", "float", "Pulse length (cycles)", 6.0),
                        Field("--axis", "choice", "Axis", "z", choices=("x", "y", "z")),
                        Field("--dt", "float", "Time step (au)", 0.1),
                        Field("--steps", "int", "Steps", 4000)),
         example="rt-water-kick", start="a closed-shell structure", slow=True,
         outputs="<name>_<method>_rt.json (dipole, energy, charges, populations, descriptors per step)"),
    Calc("corr-methods", "corr", "More methods: ROHF/ROKS, XPS (MOM), ADC, GW, BSE, RPA, AGF2, MC-PDFT, ZFS, beta, SMD",
         "Methods run through PySCF inside CATRINA's workflow, each with the check that admits it (see the "
         "capability atlas): restricted open shell, core ionization by Delta-SCF with the maximum-overlap method, "
         "ADC(2)/ADC(3), G0W0/evGW, GW-BSE, direct RPA, AGF2, MC-PDFT, spin-spin ZFS, the first "
         "hyperpolarizability, SMD solvation and electron-phonon couplings.",
         "catrina-methods", (Field("task", "choice", "Method", "rohf",
                                   choices=("rohf", "roks", "xps", "adc", "gw", "bse", "rpa", "agf2", "mcpdft",
                                            "zfs", "hyperpol", "smd", "eph")),
                             STRUCT, Field("--basis", "text", "Basis set", "def2-SVP", required=True),
                             CHARGE, Field("--multiplicity", "int", "Multiplicity (0 = from the file)", 0, omit_if=0),
                             Field("--method", "choice", "Reference", "rhf", choices=("rhf", "uhf", "rks", "uks")),
                             Field("--xc", "text", "Functional", "pbe0"),
                             Field("--atom", "int", "xps: atom whose core is ionized", 1),
                             Field("--type", "choice", "adc: IP, EA or EE", "ip", choices=("ip", "ea", "ee")),
                             Field("--adc-method", "choice", "adc: order", "adc(2)",
                                   choices=("adc(2)", "adc(2)-x", "adc(3)")),
                             Field("--cas", "text", "mcpdft: electrons,orbitals", "2,2"),
                             Field("--solvent", "text", "smd: solvent", "water")),
         example="methods-xps-water", start="a structure", outputs="<name>_<task>.json"),
    Calc("tools-periodic", "tools", "Crystals and surfaces: periodic HF/DFT, band structure, DOS",
         "Kohn-Sham or Hartree-Fock with k points and Gaussian orbitals (GTH pseudopotentials), the band structure "
         "along the high-symmetry path, the density of states and the band gap.",
         "catrina-periodic", (Field("structure", "file", "Crystal (CIF, POSCAR, extended XYZ)",
                                    filter="Crystals (*.cif *.vasp POSCAR* CONTCAR* *.xyz)"),
                              Field("--preset", "choice", "or a preset", "",
                                    choices=("", "si-diamond", "c-diamond", "lih-rocksalt", "mgo-rocksalt")),
                              Field("--method", "choice", "Method", "rks", choices=("rks", "rhf")),
                              Field("--xc", "text", "Functional", "lda,vwn"),
                              Field("--basis", "text", "Basis", "gth-dzvp"),
                              Field("--pseudo", "text", "Pseudopotential ('none' = all electrons)", "gth-pade"),
                              Field("--kmesh", "text", "k-point mesh", "3,3,3"),
                              Field("--bands", "bool", "Band structure", True),
                              Field("--dos", "bool", "Density of states", True)),
         example="periodic-si", start="a crystal structure or a preset", slow=True,
         outputs="<name>_periodic.json, _periodic.png (bands and DOS)"),
    Calc("tools-atlas", "tools", "Capability atlas: what CATRINA does and with what evidence",
         "Every method family with its status (native, delegated, external, partial, absent), the command that "
         "runs it and the level of evidence (E0-E3); Verify checks the table against the program itself.",
         "catrina-atlas", (Field("--verify", "bool", "Verify every route and test", True),
                           Field("--absent", "bool", "Only what is missing", False),
                           Field("--family", "choice", "Family", "", choices=("", "scf", "correlation",
                                 "relativity", "basis", "spectroscopy", "topology", "extended", "dynamics",
                                 "environment", "properties", "ml", "data"))),
         example="atlas", start="nothing", outputs="the atlas in the log"),
    # ------------------------------------------------------------------ windows of the interface
    Calc("win-generate", "tools", "Build or draw a molecule",
         "Draw a molecule, paste XYZ or SMILES, and write CATRINA or ORCA inputs.", "", action="generate"),
    Calc("win-plotstudio", "tools", "Plot Studio (interactive)",
         "Interactive spectra, convergence and MD plots with styles and export.", "", action="plot_studio"),
    Calc("win-vtk", "tools", "VTK viewer (interactive)",
         "Volumes, isosurfaces and normal-mode animation in an interactive window.", "", action="vtk"),
    Calc("win-examples", "tools", "Examples gallery",
         "Every calculation as a ready-to-run example with the output recorded for the manual.", "",
         action="examples"),
]
BY_ID = {c.id: c for c in CALCS}


def start_text(calc: Calc) -> str:
    """Where a calculation starts, for the form."""
    if calc.start:
        return calc.start
    if calc.program == "catrina-scf":
        return ("from scratch with a structure or SMILES, or from a calculation of another program (its geometry, "
                "charge and multiplicity; its orbitals as the starting guess)")
    if calc.program == "catrina-engine" and not calc.fixed:
        return ("from scratch with a structure (CATRINA computes the reference orbitals in the basis you choose), "
                "or from a calculation of another program: its orbitals (checked) or only its geometry")
    return ""


def gives_text(calc: Calc) -> str:
    """What the user gives, for the form."""
    out = []
    for f in calc.fields:
        if f.kind in ("file", "files", "smiles"):
            fmt = f.filter.split("(", 1)[1].rstrip(")") if "(" in f.filter else ""
            if f.filter == STRUCTURES:
                out.append(f"{f.label}: a structure (.xyz .mol .sdf .pdb .mol2) or a file of another program "
                           "(Gaussian .fchk/.chk/.log, GAMESS .log/.dat, ORCA .gbw/.out, Molden, .wfx/.wfn, inputs)")
            else:
                out.append(f"{f.label}{' (' + fmt + ')' if fmt else ''}")
    if calc.program == "catrina-engine" and not calc.fixed:
        out.append("structures or calculation files of other programs")
    return "; ".join(out) or "nothing"


def by_category():
    """[(key, title, description, colour, [Calc...]), ...] in the order of CATEGORIES."""
    return [(k, t, d, col, [c for c in CALCS if c.category == k]) for k, t, d, col in CATEGORIES]


def defaults(calc: Calc) -> dict:
    return {f.key: f.default for f in calc.fields}


def _is_empty(v) -> bool:
    return v is None or (isinstance(v, str) and not v.strip()) or (isinstance(v, (list, tuple)) and not v)


def validate(calc: Calc, values: dict) -> list[str]:
    """Problems that prevent running, in words for the user (empty list = ready)."""
    errs = []
    for f in calc.fields:
        v = values.get(f.key, f.default)
        if f.required and _is_empty(v):
            errs.append(f"{f.label}: required")
            continue
        if _is_empty(v):
            continue
        if f.kind == "file":
            p = Path(str(v)).expanduser()
            if not p.is_file():
                errs.append(f"{f.label}: file not found ({v})")
            elif f.filter and "*" in f.filter:
                exts = [e.strip("*)( ") for e in f.filter.split("(")[1].split() if e.startswith("*")]
                if exts and not any(p.name.lower().endswith(e.lstrip("*").lower()) for e in exts):
                    errs.append(f"{f.label}: expected {f.filter}")
        elif f.kind == "files":
            for x in v:
                if not Path(str(x)).expanduser().is_file():
                    errs.append(f"{f.label}: file not found ({x})")
        elif f.kind == "int":
            try:
                int(v)
            except (TypeError, ValueError):
                errs.append(f"{f.label}: an integer is needed")
        elif f.kind == "float":
            try:
                float(v)
            except (TypeError, ValueError):
                errs.append(f"{f.label}: a number is needed")
        elif f.kind == "choice" and f.choices and v not in f.choices:
            errs.append(f"{f.label}: one of {', '.join(c or '(none)' for c in f.choices)}")
    return errs


def example_values(calc: Calc, args, folder) -> tuple[dict, list]:
    """Form values of a worked example (catrina.examples) and the arguments left for Extra options; the part
    after '--' goes to the calculation's level field when it has one."""
    folder = Path(folder)
    args = list(args)
    keys = {f.key: f for f in calc.fields}
    lvl_key = next((f.key for f in calc.fields if f.kind == "level"), None)
    vals, tail = {}, []
    if "--" in args and lvl_key:
        i = args.index("--")
        args, tail = args[:i], args[i + 1:]
        vals[lvl_key] = " ".join(shlex.quote(t) for t in tail)
    pos = [k for k, f in keys.items() if f.positional]
    i = 0
    while i < len(args):
        a = args[i]
        if a == "--":
            break
        if a.startswith("--"):
            f = keys.get(a)
            if f is not None and f.kind == "bool":
                vals[a] = True
                i += 1
                continue
            if f is not None and i + 1 < len(args):
                vals[a] = args[i + 1]
            i += 2 if (i + 1 < len(args) and not args[i + 1].startswith("--")) else 1
        else:
            if pos:
                k = pos.pop(0)
                f = keys[k]
                if f.kind == "smiles":
                    vals[k] = a.split(":", 1)[1]
                elif f.kind == "files":
                    vals[k] = [str((folder / a).resolve())]
                else:
                    vals[k] = str((folder / a).resolve()) if (folder / a).exists() else a
            i += 1
    rest, i = [], 0
    while i < len(args):
        a = args[i]
        if a == "--":
            rest += args[i:]
            break
        if a.startswith("--") and a not in vals and a not in calc.fixed:
            rest.append(a)
            if i + 1 < len(args) and not args[i + 1].startswith("--"):
                rest.append(args[i + 1]); i += 1
        i += 1
    return vals, rest


def build_argv(calc: Calc, values: dict, extra: str = "", folder=None) -> list[str]:
    """Program arguments (without the program name). Files to be copied into ``folder`` are referred to by
    name when ``folder`` is given (the caller copies them, see ``inputs_to_copy``)."""
    pos, opt, level = [], [], []
    meth = str(values.get("--method", dict(zip(calc.fixed[::2], calc.fixed[1::2])).get("--method", "")))
    for f in calc.fields:
        v = values.get(f.key, f.default)
        if f.key == "--xc" and not meth.endswith("ks"):
            continue                                     # Hartree-Fock: no functional
        if f.kind == "bool":
            if v:
                opt.append(f.key)
            continue
        if f.kind == "level":
            level = shlex.split(str(v or ""))
            continue
        if f.key == "--guess-from" and v == "auto":
            continue
        if _is_empty(v) or (f.omit_if is not None and _same(v, f.omit_if)):
            continue
        if f.kind == "smiles":
            vals = [f"smiles:{str(v).strip()}"]
        elif f.kind == "file":
            vals = [Path(str(v)).name if (folder is not None and f.copy) else str(Path(str(v)).expanduser())]
        elif f.kind == "files":
            vals = [str(Path(str(x)).expanduser()) for x in v]
        elif f.key == "--iso":
            vals = str(v).replace(",", " ").split()
        else:
            vals = [_fmt(v)]
        if f.positional:
            pos += vals
        else:
            opt += [f.key] + vals
    args = pos + list(calc.fixed) + opt
    if calc.program in ("catrina-scf", "catrina-ts", "catrina-ga", "catrina-dock") and folder is not None:
        args += ["--outdir", "."]
    if extra.strip():
        args += shlex.split(extra)
    if level:
        args += ["--"] + level
    return args


COMPANIONS = (".dat", ".log", ".out", ".inp", ".gjf", ".com", ".fchk")


def _campaign_inputs(path: Path) -> list[Path]:
    """Relative input files named by the jobs of a campaign file that live next to it."""
    try:
        if path.suffix.lower() == ".json":
            import json as _j
            data = _j.loads(path.read_text())
        else:
            import yaml as _y
            data = _y.safe_load(path.read_text())
    except Exception:
        return []
    found = []
    for job in (data or {}).get("jobs", []) or []:
        cmd = job.get("command", []) if isinstance(job, dict) else []
        if isinstance(cmd, str):
            cmd = shlex.split(cmd)
        for tok in cmd:
            t = str(tok)
            if t and not t.startswith("-") and not os.path.isabs(t) and (path.parent / t).is_file():
                found.append(path.parent / t)
    return list(dict.fromkeys(found))


def inputs_to_copy(calc: Calc, values: dict) -> list[Path]:
    """Input files to copy into the run folder, with the companion files of another program's run that
    hold part of its data (a GAMESS .log needs its .dat for full-precision orbitals, a .dat needs the .log
    for the basis set, an ORCA .gbw is accompanied by its .inp)."""
    out = []
    for f in calc.fields:
        v = values.get(f.key, f.default)
        if f.kind == "file" and f.copy and not _is_empty(v):
            p = Path(str(v)).expanduser()
            out.append(p)
            if calc.program == "catrina-campaign" and p.suffix.lower() in (".json", ".yaml", ".yml"):
                out += _campaign_inputs(p)            # the files its jobs read, kept next to the campaign
            if p.suffix.lower() not in (".xyz", ".mol", ".sdf", ".pdb", ".mol2"):
                out += [p.with_suffix(e) for e in COMPANIONS if p.with_suffix(e) != p and p.with_suffix(e).is_file()]
    return out


def command_line(calc: Calc, values: dict, extra: str = "", folder=None) -> str:
    return " ".join(shlex.quote(x) for x in [calc.program] + build_argv(calc, values, extra, folder))


def _same(a, b) -> bool:
    try:
        return float(a) == float(b)
    except (TypeError, ValueError):
        return str(a) == str(b)


def _fmt(v) -> str:
    if isinstance(v, float):
        return f"{v:g}"
    return str(v).strip()


def scf_option_help() -> dict:
    """Every catrina-scf option with its help text, for the "All options" part of the forms."""
    from catrina.scf_cli import build_parser
    out = {}
    for a in build_parser()._actions:
        if a.option_strings and a.option_strings[0] != "-h":
            out[a.option_strings[0]] = {"help": a.help or "", "choices": tuple(a.choices or ()),
                                        "flag": a.nargs == 0, "default": a.default}
    return out
