"""Papers to cite for each kind of CATRINA calculation (the "SUGGESTED CITATIONS FOR THIS RUN" section
of the .log files and the .bibtex file written next to them).

Entries are grouped by priority as in ORCA's output: essential (CATRINA and the code it runs on), high
(the methods that produced the numbers of this run), suggested (the surrounding methods and libraries).
Functional references come from Libxc and basis-set references from the Basis Set Exchange, so they are
exact for the functional and basis of the run.
"""
from __future__ import annotations

import re

# key: (authors, title, journal, year, volume, pages, doi)
DB = {
    "PySCF2018": ("Sun, Q.; Berkelbach, T. C.; Blunt, N. S.; et al.", "PySCF: the Python-based simulations of chemistry framework",
                  "WIREs Comput. Mol. Sci.", 2018, "8", "e1340", "10.1002/wcms.1340"),
    "PySCF2020": ("Sun, Q.; Zhang, X.; Banerjee, S.; et al.", "Recent developments in the PySCF program package",
                  "J. Chem. Phys.", 2020, "153", "024109", "10.1063/5.0006074"),
    "Libcint2015": ("Sun, Q.", "Libcint: An efficient general integral library for Gaussian basis functions",
                    "J. Comput. Chem.", 2015, "36", "1664-1671", "10.1002/jcc.23981"),
    "Libxc2018": ("Lehtola, S.; Steigemann, C.; Oliveira, M. J. T.; Marques, M. A. L.",
                  "Recent developments in Libxc - A comprehensive library of functionals for density functional theory",
                  "SoftwareX", 2018, "7", "1-5", "10.1016/j.softx.2017.11.002"),
    "BSE2019": ("Pritchard, B. P.; Altarawy, D.; Didier, B.; Gibson, T. D.; Windus, T. L.",
                "New Basis Set Exchange: An Open, Up-to-Date Resource for the Molecular Sciences Community",
                "J. Chem. Inf. Model.", 2019, "59", "4814-4820", "10.1021/acs.jcim.9b00725"),
    "zquatev2017": ("Shiozaki, T.", "An efficient solver for large structured eigenvalue problems in relativistic quantum chemistry",
                    "Mol. Phys.", 2017, "115", "5-12", "10.1080/00268976.2016.1158423"),
    "Pulay1980": ("Pulay, P.", "Convergence acceleration of iterative sequences. The case of SCF iteration",
                  "Chem. Phys. Lett.", 1980, "73", "393-398", "10.1016/0009-2614(80)80396-4"),
    "Pulay1982": ("Pulay, P.", "Improved SCF convergence acceleration", "J. Comput. Chem.", 1982, "3", "556-560",
                  "10.1002/jcc.540030413"),
    "Becke1988grid": ("Becke, A. D.", "A multicenter numerical integration scheme for polyatomic molecules",
                      "J. Chem. Phys.", 1988, "88", "2547-2553", "10.1063/1.454033"),
    "Treutler1995": ("Treutler, O.; Ahlrichs, R.", "Efficient molecular numerical integration schemes",
                     "J. Chem. Phys.", 1995, "102", "346-354", "10.1063/1.469408"),
    "Mulliken1955": ("Mulliken, R. S.", "Electronic Population Analysis on LCAO-MO Molecular Wave Functions. I",
                     "J. Chem. Phys.", 1955, "23", "1833-1840", "10.1063/1.1740588"),
    "Lowdin1950": ("Löwdin, P.-O.", "On the Non-Orthogonality Problem Connected with the Use of Atomic Wave Functions "
                   "in the Theory of Molecules and Crystals", "J. Chem. Phys.", 1950, "18", "365-375", "10.1063/1.1747632"),
    "Mayer1983": ("Mayer, I.", "Charge, bond order and valence in the ab initio SCF theory", "Chem. Phys. Lett.", 1983,
                  "97", "270-274", "10.1016/0009-2614(83)80005-0"),
    "Dyall1997": ("Dyall, K. G.", "Interfacing relativistic and nonrelativistic methods. I. Normalized elimination of the "
                  "small component in the modified Dirac equation", "J. Chem. Phys.", 1997, "106", "9618-9626",
                  "10.1063/1.473860"),
    "Kutzelnigg2005": ("Kutzelnigg, W.; Liu, W.", "Quasirelativistic theory equivalent to fully relativistic theory",
                       "J. Chem. Phys.", 2005, "123", "241102", "10.1063/1.2137315"),
    "Ilias2007": ("Iliaš, M.; Saue, T.", "An infinite-order two-component relativistic Hamiltonian by a simple one-step "
                  "transformation", "J. Chem. Phys.", 2007, "126", "064102", "10.1063/1.2436882"),
    "Boettger2000": ("Boettger, J. C.", "Approximate two-electron spin-orbit coupling term for density-functional-theory "
                     "DFT calculations using the Douglas-Kroll-Hess transformation", "Phys. Rev. B", 2000, "62",
                     "7809-7815", "10.1103/PhysRevB.62.7809"),
    "Douglas1974": ("Douglas, M.; Kroll, N. M.", "Quantum electrodynamical corrections to the fine structure of helium",
                    "Ann. Phys.", 1974, "82", "89-155", "10.1016/0003-4916(74)90333-9"),
    "Hess1986": ("Hess, B. A.", "Relativistic electronic-structure calculations employing a two-component no-pair "
                 "formalism with external-field projection operators", "Phys. Rev. A", 1986, "33", "3742-3748",
                 "10.1103/PhysRevA.33.3742"),
    "vanLenthe1993": ("van Lenthe, E.; Baerends, E. J.; Snijders, J. G.", "Relativistic regular two-component Hamiltonians",
                      "J. Chem. Phys.", 1993, "99", "4597-4610", "10.1063/1.466059"),
    "vanLenthe1994": ("van Lenthe, E.; Baerends, E. J.; Snijders, J. G.", "Relativistic total energy using regular "
                      "approximations", "J. Chem. Phys.", 1994, "101", "9783-9792", "10.1063/1.467943"),
    "Visscher1997": ("Visscher, L.; Dyall, K. G.", "Dirac-Fock atomic electronic structure calculations using different "
                     "nuclear charge distributions", "At. Data Nucl. Data Tables", 1997, "67", "207-224",
                     "10.1006/adnd.1997.0751"),
    "Uehling1935": ("Uehling, E. A.", "Polarization Effects in the Positron Theory", "Phys. Rev.", 1935, "48", "55-63",
                    "10.1103/PhysRev.48.55"),
    "Breit1929": ("Breit, G.", "The Effect of Retardation on the Interaction of Two Electrons", "Phys. Rev.", 1929, "34",
                  "553-573", "10.1103/PhysRev.34.553"),
    "Gaunt1929": ("Gaunt, J. A.", "IV. The triplets of helium", "Proc. R. Soc. Lond. A", 1929, "122", "513-532",
                  "10.1098/rspa.1929.0037"),
    "Stanton1984": ("Stanton, R. E.; Havriliak, S.", "Kinetic balance: A partial solution to the problem of variational "
                    "safety in Dirac calculations", "J. Chem. Phys.", 1984, "81", "1910-1918", "10.1063/1.447865"),
    "Sikkema2009": ("Sikkema, J.; Visscher, L.; Saue, T.; Iliaš, M.", "The molecular mean-field approach for correlated "
                    "relativistic calculations", "J. Chem. Phys.", 2009, "131", "124116", "10.1063/1.3239505"),
    "Tomasi2005": ("Tomasi, J.; Mennucci, B.; Cammi, R.", "Quantum Mechanical Continuum Solvation Models", "Chem. Rev.",
                   2005, "105", "2999-3094", "10.1021/cr9904009"),
    "Cances1997": ("Cancès, E.; Mennucci, B.; Tomasi, J.", "A new integral equation formalism for the polarizable "
                   "continuum model", "J. Chem. Phys.", 1997, "107", "3032-3041", "10.1063/1.474659"),
    "Klamt1993": ("Klamt, A.; Schüürmann, G.", "COSMO: a new approach to dielectric screening in solvents with explicit "
                  "expressions for the screening energy and its gradient", "J. Chem. Soc., Perkin Trans. 2", 1993, "",
                  "799-805", "10.1039/P29930000799"),
    "Barone1998": ("Barone, V.; Cossi, M.", "Quantum Calculation of Molecular Energies and Energy Gradients in Solution "
                   "by a Conductor Solvent Model", "J. Phys. Chem. A", 1998, "102", "1995-2001", "10.1021/jp9716997"),
    "Chipman2000": ("Chipman, D. M.", "Reaction field treatment of charge penetration", "J. Chem. Phys.", 2000, "112",
                    "5558-5565", "10.1063/1.481133"),
    "Wesolowski1993": ("Wesolowski, T. A.; Warshel, A.", "Frozen density functional approach for ab initio calculations "
                       "of solvated molecules", "J. Phys. Chem.", 1993, "97", "8050-8053", "10.1021/j100132a040"),
    "Knizia2013": ("Knizia, G.", "Intrinsic Atomic Orbitals: An Unbiased Bridge between Quantum Theory and Chemical "
                   "Concepts", "J. Chem. Theory Comput.", 2013, "9", "4834-4843", "10.1021/ct400687b"),
    "Parr1984": ("Parr, R. G.; Yang, W.", "Density functional approach to the frontier-electron theory of chemical "
                 "reactivity", "J. Am. Chem. Soc.", 1984, "106", "4049-4050", "10.1021/ja00326a036"),
    "Yang1986": ("Yang, W.; Mortier, W. J.", "The use of global and local molecular parameters for the analysis of the "
                 "gas-phase basicity of amines", "J. Am. Chem. Soc.", 1986, "108", "5708-5711", "10.1021/ja00279a008"),
    "Runge1984": ("Runge, E.; Gross, E. K. U.", "Density-Functional Theory for Time-Dependent Systems", "Phys. Rev. Lett.",
                  1984, "52", "997-1000", "10.1103/PhysRevLett.52.997"),
    "Hirata1999": ("Hirata, S.; Head-Gordon, M.", "Time-dependent density functional theory within the Tamm-Dancoff "
                   "approximation", "Chem. Phys. Lett.", 1999, "314", "291-299", "10.1016/S0009-2614(99)01149-5"),
    "Wolinski1990": ("Wolinski, K.; Hinton, J. F.; Pulay, P.", "Efficient implementation of the gauge-independent atomic "
                     "orbital method for NMR chemical shift calculations", "J. Am. Chem. Soc.", 1990, "112",
                     "8251-8260", "10.1021/ja00179a005"),
    "Ditchfield1974": ("Ditchfield, R.", "Self-consistent perturbation theory of diamagnetism. I. A gauge-invariant LCAO "
                       "method for N.M.R. chemical shifts", "Mol. Phys.", 1974, "27", "789-807",
                       "10.1080/00268977400100711"),
    "Bussi2007": ("Bussi, G.; Donadio, D.; Parrinello, M.", "Canonical sampling through velocity rescaling",
                  "J. Chem. Phys.", 2007, "126", "014101", "10.1063/1.2408420"),
    "Berendsen1984": ("Berendsen, H. J. C.; Postma, J. P. M.; van Gunsteren, W. F.; DiNola, A.; Haak, J. R.",
                      "Molecular dynamics with coupling to an external bath", "J. Chem. Phys.", 1984, "81", "3684-3690",
                      "10.1063/1.448118"),
    "Blanco2005": ("Blanco, M. A.; Martín Pendás, A.; Francisco, E.", "Interacting Quantum Atoms: A Correlated Energy "
                   "Decomposition Scheme Based on the Quantum Theory of Atoms in Molecules", "J. Chem. Theory Comput.",
                   2005, "1", "1096-1109", "10.1021/ct0501093"),
    "Bader1990": ("Bader, R. F. W.", "Atoms in Molecules: A Quantum Theory", "Oxford University Press, Oxford", 1990, "",
                  "", ""),
    "Fradera1999": ("Fradera, X.; Austen, M. A.; Bader, R. F. W.", "The Lewis Model and Beyond", "J. Phys. Chem. A",
                    1999, "103", "304-314", "10.1021/jp983362q"),
    "Becke1990ELF": ("Becke, A. D.; Edgecombe, K. E.", "A simple measure of electron localization in atomic and molecular "
                     "systems", "J. Chem. Phys.", 1990, "92", "5397-5403", "10.1063/1.458517"),
    "Silvi1994": ("Silvi, B.; Savin, A.", "Classification of chemical bonds based on topological analysis of electron "
                  "localization functions", "Nature", 1994, "371", "683-686", "10.1038/371683a0"),
    "Bultinck2005": ("Bultinck, P.; Ponec, R.; Van Damme, S.", "Multicenter bond indices as a new measure of aromaticity "
                     "in polycyclic aromatic hydrocarbons", "J. Phys. Org. Chem.", 2005, "18", "706-718",
                     "10.1002/poc.922"),
    "Giambiagi2000": ("Giambiagi, M.; de Giambiagi, M. S.; dos Santos Silva, C. D.; de Figueiredo, A. P.",
                      "Multicenter bond indices as a measure of aromaticity", "Phys. Chem. Chem. Phys.", 2000, "2",
                      "3381-3392", "10.1039/b002009p"),
    "Poater2003": ("Poater, J.; Fradera, X.; Duran, M.; Solà, M.", "The Delocalization Index as an Electronic "
                   "Aromaticity Criterion: Application to a Series of Planar Polycyclic Aromatic Hydrocarbons",
                   "Chem. Eur. J.", 2003, "9", "400-406", "10.1002/chem.200390041"),
    "Kruszewski1972": ("Kruszewski, J.; Krygowski, T. M.", "Definition of aromaticity basing on the harmonic oscillator "
                       "model", "Tetrahedron Lett.", 1972, "13", "3839-3842", "10.1016/S0040-4039(01)94175-9"),
    "Hirshfeld1977": ("Hirshfeld, F. L.", "Bonded-atom fragments for describing molecular charge densities",
                      "Theor. Chim. Acta", 1977, "44", "129-138", "10.1007/BF00549096"),
    "Beebe1977": ("Beebe, N. H. F.; Linderberg, J.", "Simplifications in the generation and transformation of "
                  "two-electron integrals in molecular calculations", "Int. J. Quantum Chem.", 1977, "12", "683-705",
                  "10.1002/qua.560120408"),
    "Whitten1973": ("Whitten, J. L.", "Coulombic potential energy integrals and approximations", "J. Chem. Phys.", 1973,
                    "58", "4496-4501", "10.1063/1.1679012"),
    "Weigend2006": ("Weigend, F.", "Accurate Coulomb-fitting basis sets for H to Rn", "Phys. Chem. Chem. Phys.", 2006,
                    "8", "1057-1065", "10.1039/b515623h"),
    "Moller1934": ("Møller, C.; Plesset, M. S.", "Note on an Approximation Treatment for Many-Electron Systems",
                   "Phys. Rev.", 1934, "46", "618-622", "10.1103/PhysRev.46.618"),
    "Purvis1982": ("Purvis, G. D.; Bartlett, R. J.", "A full coupled-cluster singles and doubles model: The inclusion of "
                   "disconnected triples", "J. Chem. Phys.", 1982, "76", "1910-1918", "10.1063/1.443164"),
    "Stanton1993": ("Stanton, J. F.; Bartlett, R. J.", "The equation of motion coupled-cluster method. A systematic "
                    "biorthogonal approach to molecular excitation energies, transition probabilities, and excited "
                    "state properties", "J. Chem. Phys.", 1993, "98", "7029-7039", "10.1063/1.464746"),
    "Roos1980": ("Roos, B. O.; Taylor, P. R.; Siegbahn, P. E. M.", "A complete active space SCF method (CASSCF) using a "
                 "density matrix formulated super-CI approach", "Chem. Phys.", 1980, "48", "157-173",
                 "10.1016/0301-0104(80)80045-0"),
    "Zhai2023block2": ("Zhai, H.; Larsson, H. R.; Lee, S.; et al.", "Block2: A comprehensive open source framework to "
                       "develop and apply state-of-the-art DMRG algorithms in electronic structure and beyond",
                       "J. Chem. Phys.", 2023, "159", "234801", "10.1063/5.0180424"),
    "cclib2008": ("O'Boyle, N. M.; Tenderholt, A. L.; Langner, K. M.", "cclib: A library for package-independent "
                  "computational chemistry algorithms", "J. Comput. Chem.", 2008, "29", "839-845", "10.1002/jcc.20823"),
    "ALEBRIJE2026": ("Barrera, Y.; Jiménez-Rosas, C. A. S.; Salazar-Barrientos, J. I.; Rocha-Rinza, T.; Anderson, J. S. M.",
                     "ALEBRIJE: Watching Where Molecules React as Electrons Flow In and Out",
                     "J. Comput. Chem. (submitted)", 2026, "", "", ""),
    "Blender": ("Blender Online Community", "Blender - a 3D modelling and rendering package (www.blender.org)",
                "software", 2025, "", "", ""),
    "blmol2015": ("Hartley, C. S.", "blmol: a script for importing molecular geometries into Blender "
                  "(github.com/scotthartley/blmol)", "software", 2015, "", "", ""),
    "Juselius2004": ("Jusélius, J.; Sundholm, D.; Gauss, J.", "Calculation of current densities using gauge-including "
                     "atomic orbitals", "J. Chem. Phys.", 2004, "121", "3952-3963", "10.1063/1.1773136"),
    "Fliegl2011": ("Fliegl, H.; Taubert, S.; Lehtonen, O.; Sundholm, D.", "The gauge including magnetically induced "
                   "current method", "Phys. Chem. Chem. Phys.", 2011, "13", "20500-20518", "10.1039/C1CP21812C"),
    "Neese2022": ("Neese, F.", "Software update: The ORCA program system - Version 5.0", "WIREs Comput. Mol. Sci.",
                  2022, "12", "e1606", "10.1002/wcms.1606"),
}


def _catrina_entry():
    from catrina import citation as C
    s = C.SOFTWARE
    auth = "; ".join(f"{a}, {b}" for a, b in s["authors"])
    return (auth, s["title"] + f", version {s['version']}", "software", s["year"], "", "", s.get("doi") or "")


def features_from_scf(args, out) -> dict:
    """Which methods a catrina-scf run used (for the citations)."""
    m = getattr(args, "method", "")
    f = {"scf": True, "method": m, "xc": getattr(args, "xc", None) if m.endswith("ks") else None,
         "hamiltonian": getattr(args, "hamiltonian", "nr"), "basis": getattr(args, "basis", ""),
         "four_component": m in ("dhf", "dks"), "interaction": getattr(args, "interaction", "coulomb"),
         "nucleus": getattr(args, "nucleus", "gaussian"), "uehling": getattr(args, "uehling", False),
         "eri": getattr(args, "eri", "exact"), "pcm": getattr(args, "pcm", None), "fde": bool(getattr(args, "fde", None)),
         "excited": bool(getattr(args, "excited", 0)), "tda": getattr(args, "tda", False),
         "nmr": getattr(args, "nmr", False), "ibo": getattr(args, "ibo", False), "fukui": getattr(args, "fukui", False),
         "aromaticity": bool(getattr(args, "aromaticity", None)), "elf": getattr(args, "elf_basins", False),
         "iqa": getattr(args, "iqa", None), "iqa_wavefunction": getattr(args, "iqa_wavefunction", None),
         "md": bool(getattr(args, "md", 0)), "thermostat": getattr(args, "thermostat", None),
         "blender": str(getattr(args, "render", "")).lower() == "blender" or bool(getattr(args, "current_film", False)),
         "current": bool(getattr(args, "current_density", False) or getattr(args, "ring_current", "")),
         "imported": "imported" in str(out.get("molecule", {}).get("source", "")).lower()}
    return f


def collect(features: dict, elements=None):
    """(essential, high, suggested) lists of citation keys/entries for the features of a run."""
    ess = ["CATRINA", "PySCF2020", "PySCF2018", "Libcint2015"]
    high, sug = [], ["Pulay1980", "Pulay1982"]
    if features.get("xc"):
        high += ["Libxc2018"]
        sug += ["Becke1988grid", "Treutler1995"]
    if features.get("basis"):
        sug.append("BSE2019")
    h = str(features.get("hamiltonian") or "nr").lower()
    if h in ("sfx2c1e", "x2c1e", "x2c1e-snso"):
        high += ["Dyall1997", "Kutzelnigg2005", "Ilias2007"]
        if h == "x2c1e-snso":
            high.append("Boettger2000")
    if h.startswith("dkh"):
        high += ["Douglas1974", "Hess1986"]
    if h.startswith("zora"):
        high += ["vanLenthe1993", "vanLenthe1994"]
    if features.get("four_component") or features.get("qtaim"):
        ess.append("zquatev2017")
        high += ["Stanton1984", "Visscher1997"]
        inter = str(features.get("interaction") or "coulomb").lower()
        if inter in ("gaunt", "breit") or features.get("dcb"):
            high.append("Gaunt1929")
        if inter == "breit" or features.get("dcb"):
            high.append("Breit1929")
    if features.get("nucleus") == "gaussian" and not features.get("four_component"):
        sug.append("Visscher1997")
    if features.get("uehling"):
        high.append("Uehling1935")
    if features.get("eri") == "cd":
        high.append("Beebe1977")
    if features.get("eri") == "df":
        high += ["Whitten1973", "Weigend2006"]
    pcm = str(features.get("pcm") or "")
    if pcm:
        high.append("Tomasi2005")
        high += {"IEF-PCM": ["Cances1997"], "COSMO": ["Klamt1993"], "C-PCM": ["Barone1998"],
                 "SS(V)PE": ["Chipman2000"]}.get(pcm, [])
    if features.get("fde"):
        high.append("Wesolowski1993")
    if features.get("excited"):
        high.append("Runge1984")
        if features.get("tda"):
            high.append("Hirata1999")
    if features.get("nmr"):
        high += ["Ditchfield1974", "Wolinski1990"]
    if features.get("ibo"):
        high.append("Knizia2013")
    if features.get("fukui"):
        high += ["Parr1984", "Yang1986"]
    if features.get("aromaticity"):
        high += ["Giambiagi2000", "Bultinck2005", "Poater2003", "Kruszewski1972"]
    if features.get("elf"):
        high += ["Becke1990ELF", "Silvi1994"]
    if features.get("iqa"):
        high += ["Blanco2005", "Bader1990"]
    wf = str(features.get("iqa_wavefunction") or features.get("correlation") or "").lower()
    if "mp2" in wf:
        high.append("Moller1934")
    if "cc" in wf:
        high.append("Purvis1982")
    if "eom" in wf:
        high.append("Stanton1993")
    if "cas" in wf:
        high.append("Roos1980")
    if "dmrg" in wf:
        high.append("Zhai2023block2")
    if features.get("blender"):
        ess.append("ALEBRIJE2026")
        sug += ["Blender", "blmol2015"]
    if features.get("current"):
        high += ["Juselius2004", "Fliegl2011"]
    if features.get("md"):
        high.append({"bussi": "Bussi2007", "berendsen": "Berendsen1984"}.get(features.get("thermostat"), "Bussi2007"))
    if features.get("qtaim"):
        high += ["Bader1990", "Fradera1999", "Sikkema2009"]
    if features.get("populations", True):
        sug += ["Mulliken1955", "Lowdin1950", "Mayer1983"]
    if features.get("imported"):
        sug.append("cclib2008")
    if features.get("orca"):
        sug.append("Neese2022")

    def uniq(x, seen):
        out = []
        for k in x:
            if k not in seen:
                seen.add(k)
                out.append(k)
        return out
    seen = set()
    return uniq(ess, seen), uniq(high, seen), uniq(sug, seen)


def entry(key):
    return _catrina_entry() if key == "CATRINA" else DB[key]


def format_text(key, n) -> str:
    a, t, j, y, v, p, d = entry(key)
    ref = f"{j}, {y}" + (f", {v}" if v else "") + (f", {p}" if p else "")
    return f"  {n:2d}. {a}\n      {t}\n      {ref}" + (f"\n      doi.org/{d}" if d else "")


def bibtex(key) -> str:
    a, t, j, y, v, p, d = entry(key)
    authors = " and ".join(x.strip() for x in a.replace("et al.", "others").split(";"))
    kind = "misc" if j == "software" else ("book" if "University Press" in j else "article")
    f = [f"  author = {{{authors}}}", f"  title = {{{t}}}", f"  year = {{{y}}}"]
    if kind == "article":
        f += [f"  journal = {{{j}}}"] + ([f"  volume = {{{v}}}"] if v else []) + ([f"  pages = {{{p}}}"] if p else [])
    elif kind == "book":
        f.append(f"  publisher = {{{j}}}")
    else:
        f.append("  note = {software}")
    if d:
        f.append(f"  doi = {{{d}}}")
    return f"@{kind}{{{key},\n" + ",\n".join(f) + "\n}\n"


def functional_references(xc) -> list[str]:
    """References of a functional, from Libxc (through PySCF)."""
    if not xc:
        return []
    try:
        from pyscf.dft import libxc
        refs = libxc.xc_reference(xc)
        return [re.sub(r"\s+", " ", r).strip() for r in refs]
    except Exception:
        return []


def basis_references(basis, elements):
    """(text, bibtex) of the basis-set references from the Basis Set Exchange."""
    if not basis or not elements:
        return "", ""
    try:
        import basis_set_exchange as bse
        names = [b.split("=")[-1].strip() for b in str(basis).split(";")]
        txt, bib = [], []
        for nm in dict.fromkeys(names):
            try:
                txt.append(bse.get_references(nm, elements=elements, fmt="txt"))
                bib.append(bse.get_references(nm, elements=elements, fmt="bib"))
            except Exception:
                continue
        return "\n".join(txt), "\n".join(bib)
    except Exception:
        return "", ""


def section(features, elements=None, bibfile=None) -> str:
    """The SUGGESTED CITATIONS section (text) and, if ``bibfile`` is given, the .bibtex file."""
    ess, high, sug = collect(features, elements)
    L = ["--------------------------------", "SUGGESTED CITATIONS FOR THIS RUN", "--------------------------------", "",
         "Below are the papers relevant to this CATRINA run. CATRINA is free software built on the work of many",
         "people; citing the methods you used (in the main text, not only in the supporting information) is what",
         "keeps that work going.",
         f"The same list is in BibTeX format in {bibfile.name}." if bibfile else "", "",
         "List of essential papers (the minimum for any result of CATRINA):", ""]
    L += [format_text(k, i + 1) for i, k in enumerate(ess)]
    if high:
        L += ["", "List of papers to cite with high priority (the methods that produced the numbers of this run):", ""]
        L += [format_text(k, i + 1) for i, k in enumerate(high)]
    fr = functional_references(features.get("xc"))
    if fr:
        L += ["", f"The exchange-correlation functional ({features.get('xc')}), as given by Libxc:", ""]
        L += [f"  {i + 1:2d}. {r}" for i, r in enumerate(fr)]
    btxt, bbib = basis_references(features.get("basis"), elements)
    if btxt.strip():
        L += ["", f"The basis set ({features.get('basis')}), as given by the Basis Set Exchange:", ""]
        L += ["  " + x for x in btxt.strip().splitlines() if x.strip()]
    if sug:
        L += ["", "List of suggested additional citations (the surrounding methods and libraries):", ""]
        L += [format_text(k, i + 1) for i, k in enumerate(sug)]
    if bibfile:
        body = "".join(bibtex(k) + "\n" for k in ess + high + sug)
        if bbib.strip():
            body += "\n% ---- basis set references (Basis Set Exchange)\n" + bbib
        if fr:
            body += "\n% ---- functional references (Libxc), as text:\n" + "".join(f"% {r}\n" for r in fr)
        bibfile.write_text(body)
    return "\n".join(L) + "\n"
