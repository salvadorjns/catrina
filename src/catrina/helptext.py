"""Short explanations shown next to every property and object in CATRINA.

Each entry: (title, what it is, how to read it).  Kept short on purpose: the manual has the
full definitions and references.  Sources: R. F. W. Bader, Atoms in Molecules (OUP 1990);
Bader, MacDougall & Lau, JACS 106 (1984) 1594; Cremer & Kraka, Angew. Chem. 23 (1984) 627;
Espinosa et al., J. Chem. Phys. 117 (2002) 5529; Becke & Edgecombe, J. Chem. Phys. 92 (1990)
5397; Gillespie & Popelier, Chemical Bonding and Molecular Geometry (OUP 2001).
"""
from __future__ import annotations

HELP: dict[str, tuple[str, str, str]] = {
    # ------------------------------------------------------------------ scalar fields
    "rho": ("Electron density ρ",
            "The number of electrons per unit volume (e bohr⁻³). It has maxima at the nuclei and decays "
            "exponentially away from them. Every QTAIM quantity is derived from ρ.",
            "At a bond critical point, larger ρ means more electrons shared between the two atoms: about 0.2–0.4 au "
            "for covalent bonds, below 0.05 au for hydrogen bonds and other weak contacts."),
    "laplacian": ("Laplacian of the density ∇²ρ",
                  "The sum of the three curvatures of ρ (e bohr⁻⁵). ∇²ρ < 0 where electrons are locally "
                  "concentrated, ∇²ρ > 0 where they are depleted.",
                  "Around each atom it alternates in shells (one pair per electron shell). At a BCP, ∇²ρ < 0 "
                  "indicates a shared (covalent) interaction; ∇²ρ > 0 a closed-shell one (ionic, hydrogen bond, "
                  "van der Waals) — read it together with H."),
    "neg_laplacian": ("L = −∇²ρ",
                      "The negative Laplacian, used so that charge concentrations are maxima (L > 0).",
                      "Maxima of L in the valence shell are the bonded and lone-pair charge concentrations of the "
                      "VSEPR model; depletions (L < 0, 'holes') are where nucleophiles approach."),
    "grad_norm": ("Gradient norm |∇ρ|",
                  "How fast ρ changes (e bohr⁻⁴). It is zero exactly at the critical points.",
                  "Dark valleys of |∇ρ| on a map run through the critical points and along the bond paths."),
    "G": ("Kinetic energy density G",
          "The positive-definite (Lagrangian) kinetic energy density, G = ½ Σ nᵢ |∇ψᵢ|² (Eₕ bohr⁻³). "
          "Here evaluated with the four-component spinors.",
          "Large G/ρ at a BCP (≳ 1) is typical of closed-shell interactions."),
    "K": ("Kinetic energy density K",
          "The Hamiltonian kinetic energy density, K = G − ¼∇²ρ. It differs from G only by the Laplacian term "
          "and integrates to the same kinetic energy over an atomic basin.",
          "K can be negative where ∇²ρ is large and positive (between electron shells)."),
    "V": ("Potential energy density V",
          "From the local virial theorem: V = ¼∇²ρ − 2G (Eₕ bohr⁻³). Always negative.",
          "|V|/G at a BCP: < 1 closed shell, 1–2 intermediate (polar, dative, metal–ligand), > 2 shared "
          "shell (Espinosa et al. 2002)."),
    "H": ("Total energy density H",
          "H = G + V = ¼∇²ρ − G (Eₕ bohr⁻³).",
          "H < 0 at a BCP means the potential energy dominates: the interaction has covalent character "
          "(Cremer–Kraka criterion); H > 0 a closed-shell interaction."),
    "ELF": ("Electron localization function",
            "A number between 0 and 1 that compares the local Pauli kinetic energy with that of a uniform "
            "electron gas (Becke–Edgecombe form, here with the 4c G).",
            "Values near 1 mark localized electron pairs (cores, bonds, lone pairs); 0.5 is gas-like. Not "
            "drawn where ρ < 10⁻⁴ au, where it is meaningless."),
    "ellipticity": ("Ellipticity ε",
                    "ε = λ₁/λ₂ − 1 at a BCP, from the two negative curvatures (|λ₁| ≥ |λ₂|).",
                    "0 for a cylindrical bond (single or triple bond); larger for π character (ethylene ≈ 0.3) "
                    "or for structurally unstable bonds."),
    "abs_V_over_G": ("|V|/G",
                     "Ratio of the potential and kinetic energy densities at a BCP.",
                     "< 1 pure closed shell, between 1 and 2 intermediate, > 2 shared shell (covalent)."),
    "eigenvalues": ("Curvatures λ₁, λ₂, λ₃",
                    "Eigenvalues of the Hessian of ρ at the critical point; their signs give the type.",
                    "At a BCP, λ₁, λ₂ < 0 (ρ is a maximum across the bond) and λ₃ > 0 (a minimum along it)."),
    # ------------------------------------------------------------------ critical points of rho
    "BCP": ("Bond critical point (3,−1)",
            "A saddle of ρ: a minimum along the bond path and a maximum in the two other directions.",
            "Two atoms joined by a bond path through a BCP are bonded in QTAIM. Its ρ, ∇²ρ, H and ε "
            "characterise the interaction."),
    "RCP": ("Ring critical point (3,+1)",
            "A minimum of ρ in a ring surface and a maximum perpendicular to it.",
            "Appears inside rings of bonded atoms (benzene, cyclopropane)."),
    "CCP": ("Cage critical point (3,+3)",
            "A local minimum of ρ.", "Appears inside cages (cubane, P₄)."),
    "NNA": ("Non-nuclear attractor (3,−3)",
            "A maximum of ρ that is not at a nucleus; it has its own basin.",
            "Found in some metal clusters, homonuclear dimers and electrides."),
    "critical_ring": ("Critical ring",
                      "In a linear molecule (cylindrical symmetry) a critical point of ρ that is not on the axis "
                      "repeats all around it: the 'point' is a whole circle (a degenerate critical point of rank 2).",
                      "It replaces the BCP or RCP that a 3D search cannot isolate; it only exists in exactly "
                      "linear molecules such as C₂, N₂ or HCN at linear geometries."),
    "bond_path": ("Bond path",
                  "The two gradient paths of ρ that run from a BCP up to the two nuclei.",
                  "The set of bond paths is the molecular graph. Dashed paths are weak closed-shell contacts "
                  "(hydrogen bonds, van der Waals)."),
    "basin_paths": ("Atomic basin paths",
                    "Gradient paths of ρ that end at a nucleus: they fill the atomic basin.",
                    "Their envelope shows the shape of the atom in the molecule."),
    "ias_paths": ("Interatomic-surface paths",
                  "Gradient paths that end at a BCP: they span the zero-flux surface that separates two atoms.",
                  "The surface is the boundary of the atoms in QTAIM."),
    "envelopes": ("Atomic envelopes (ρ = 0.001 au)",
                  "The outer surface of each atom, cut at the ρ = 0.001 au contour (Bader's van der Waals-like envelope).",
                  "Shows how much space each atom occupies in the molecule."),
    "poincare_hopf": ("Poincaré–Hopf relation",
                      "For an isolated molecule n − b + r − c = 1 (nuclei and attractors, bonds, rings, cages).",
                      "If it is not 1, a critical point is missing or spurious."),
    # ------------------------------------------------------------------ atomic Laplacian CPs
    "LCP_CC": ("Charge concentration, (3,−3) of L",
               "A local maximum of L = −∇²ρ in the valence shell of an atom.",
               "Bonded CCs point to a bond partner; nonbonded CCs are the lone pairs of the Lewis/VSEPR model "
               "and the sites where electrophiles (protons, metals) attack (Lewis base sites)."),
    "LCP_CD": ("Minimum of L, (3,+3)",
               "A local minimum of L: a point of maximal charge depletion.",
               "Usually lies just outside the valence shell, behind a (3,+1) hole or opposite a bond."),
    "LCP_S1": ("Saddle (3,−1) of L",
               "A saddle that joins two charge concentrations along the valence shell (an edge of the atomic graph).",
               "With the CCs and the (3,+1) points it forms the atomic graph: V − E + F = 2 for one valence shell."),
    "LCP_S3": ("Charge depletion (3,+1) of L",
               "A minimum of L on the valence-shell surface (a face of the atomic graph): a 'hole' in the valence "
               "shell charge concentration.",
               "Holes are Lewis acid sites: nucleophiles approach along them (e.g. above and below the carbonyl "
               "carbon; the empty p orbital of BH₃)."),
    "LCP_ring": ("Ring of Laplacian critical points",
                 "In a linear molecule a critical point of L off the axis is a whole circle; it is listed once.",
                 "A ring of concentration around a nitrogen of N₂ or HCN, for example."),
    # ------------------------------------------------------------------ integrated atomic properties
    "charge_e": ("Atomic charge q(A) (QTAIM)",
                 "q(A) = Z_A − N(A): nuclear charge minus the electrons integrated over the atomic basin, the "
                 "region bounded by zero-flux surfaces of ∇ρ. It is NOT a Mulliken, Löwdin, Hirshfeld, CM5 or "
                 "NBO charge: no basis functions are assigned to atoms and no promolecule is used.",
                 "QTAIM charges are larger in magnitude than Hirshfeld charges (O in H₂O ≈ −1.2 e vs ≈ −0.3 e) "
                 "and change little with the basis set; they add up to the molecular charge."),
    "population_e": ("Electron population N(A)",
                     "N(A) = ∫_A ρ dτ, the number of electrons in the atomic basin (numerical quadrature).",
                     "The populations of all atoms add up to the number of electrons; the difference is the "
                     "quadrature error reported in the log (usually < 10⁻⁴ e)."),
    "LI": ("Localization index λ(A)",
           "The number of electrons localized in the basin of A (exchange-correlation hole kept inside A). For "
           "the Dirac–Hartree–Fock state λ(A) = Re Tr[(D S_A)²] with the four-component density matrix D and the "
           "atomic overlap matrix S_A; for a correlated state λ(A) = N(A)² − ∫_A∫_A ρ₂, from the pair density "
           "(Bader & Stephens 1975).",
           "N(A) = λ(A) + ½ Σ_B δ(A,B). %loc = 100 λ(A)/N(A): close to 100 % for ions and cores."),
    "percent_loc": ("Percent localization",
                    "%loc = 100 λ(A)/N(A) and %deloc = 100·½Σδ/N(A); they add up to 100 %.",
                    "High %loc (> 90 %) means ionic or core-like electrons; low values mean shared electrons."),
    "DI_sum": ("Sum of delocalization indices",
               "Σ_B δ(A,B): electrons A shares with all other atoms.",
               "δ(A,B) ≈ bond order for nonpolar bonds (≈1 single, 2 double, 3 triple); smaller for polar bonds."),
    "DI_pair": ("Delocalization index δ(A,B)",
                "The number of electron pairs shared between the basins of A and B (Fradera, Austen & Bader 1999). "
                "Dirac–Hartree–Fock state: δ(A,B) = 2 Re Tr[(D S_A)(D S_B)] with the 4c density matrix; correlated "
                "state: δ(A,B) = 2[N(A)N(B) − ∫_A∫_B ρ₂], from the pair density.",
                "≈ 1, 2, 3 for nonpolar single, double, triple bonds at the Hartree–Fock level; reduced by bond "
                "polarity and by electron correlation. Defined for every pair, bonded or not."),
    "volume_bohr3": ("Atomic volume", "See V(A), ρ ≥ 0.001.", ""),
    "volume_rho001": ("Atomic volume V(A), ρ ≥ 0.001 au",
                      "The volume of the part of the atomic basin where ρ ≥ 0.001 au (Bader et al., JACS 109 "
                      "(1987) 7968): the basin is open to infinity, so its volume is cut at this outer envelope.",
                      "This is the atomic volume of the QTAIM literature and of AIMAll ('Vol001'). Anions have "
                      "large volumes; atoms in compressed environments small ones."),
    "volume_domain": ("Volume in the integration domain (diagnostic)",
                      "The volume of the basin inside the finite region where CATRINA integrates (out to where ρ "
                      "is negligible).",
                      "Depends on where the integration grid stops; use V(A), ρ ≥ 0.001 for chemistry."),
    "L_A": ("L(A) = −¼ ∫_A ∇²ρ dτ",
            "The basin integral of the Laplacian; zero for a basin bounded by zero-flux surfaces (Gauss theorem).",
            "Its size measures the numerical integration error (|L(A)| < 10⁻³ au is good; AIMAll uses the same test)."),
    "G_A": ("Kinetic energy of the atom G(A), K(A)",
            "G(A) = ∫_A G dτ and K(A) = ∫_A K dτ; equal because ∫_A ∇²ρ dτ = 0 for a zero-flux basin.",
            "Their difference is another check of the integration. Bader's atomic energy E(A) = −T(A) needs the "
            "virial theorem to hold exactly, which it does not for a non-optimized geometry."),
    "T_A": ("Dirac kinetic energy of the atom T(A)",
            "The basin integral of the four-component kinetic energy density cα·p + (β−1)c² (relativistic).",
            "Smaller than G(A) by the relativistic (mass–velocity-like) correction, which grows as Z⁴."),
    "T_dirac": ("Dirac kinetic energy density t_D",
                "The kinetic energy density of the Dirac operator cα·p + (β − 1)mc², in Hermitian form.",
                "Equals G in the nonrelativistic limit; differs near heavy nuclei."),
    "rho_small": ("Large- and small-component densities",
                  "ρ = ρ_L + ρ_S: the four-component density split into its large (upper two) and small (lower "
                  "two) spinor components.",
                  "ρ_S/ρ is at most of the order of (Zα/2)² (α ≈ 1/137), reached at a nucleus of charge Z: below 10⁻³ "
                  "for first-row atoms, several percent at a gold or mercury nucleus, tiny in bonding regions."),
    "lambda_ratio": ("|λ₁|/λ₃",
                     "Ratio of the largest perpendicular contraction to the parallel curvature at a BCP.",
                     "> 1 for shared-shell interactions, ≪ 1 for closed-shell ones (Bader 1990)."),
    "NCP": ("Nuclear critical point",
            "The (3,−3) maximum of ρ that belongs to a nucleus. With a finite basis it can lie slightly off the "
            "nucleus; the distance is reported.",
            "A displacement larger than ≈ 0.01 bohr (H atoms with small basis sets) warns that the basis lacks "
            "tight s functions; the atom is then near a topological catastrophe."),
    "mu_intra": ("Atomic polarization dipole μ_intra(A)",
                 "μ_intra(A) = −∫_A (r − R_A) ρ dτ: the first moment of the basin density about its own nucleus.",
                 "It measures the distortion of the atom's density; the molecular dipole is Σ_A [q(A) R_A + "
                 "μ_intra(A)]."),
    "mu_bond": ("Bond (charge-transfer) dipole and total atomic dipole",
                "μ_bond(A) assigns the charge transfer q(A) to the bonds of A, through the bond critical points "
                "(minimum-norm bond charge flow); μ(A) = μ_intra(A) + μ_bond(A).",
                "Σ_A μ(A) reproduces the molecular dipole; the split is a convention, the sum is not."),
    "variance": ("Fluctuation of the atomic population σ²(N_A)",
                 "σ²(N_A) = ⟨N_A²⟩ − ⟨N_A⟩² = N(A) − λ(A): how much the number of electrons in the basin of A "
                 "fluctuates (Bader & Stephens 1975). Equal to ½ Σ_B δ(A,B).",
                 "Small for ions and cores, large for atoms in covalent bonds. Correlation usually lowers it "
                 "(electrons avoid each other)."),
    "correlated_sharing": ("Sharing indices of a correlated state",
                           "LI/DI method tells how λ and δ were obtained. 2rdm: exact, from the pair density of the "
                           "correlated state. The columns δ(Müller) and δ(1-RDM) are approximations kept for "
                           "comparison: the Müller natural-spinor formula and the single-determinant formula applied "
                           "to the correlated one-particle density matrix.",
                           "Only the pair-density values satisfy N(A) = λ(A) + ½Σδ exactly. The Müller approximation "
                           "reproduces correlated DIs poorly (Ruiz et al., Theor. Chem. Acc. 2016); the 1-RDM formula "
                           "overestimates them."),
    "magnetization": ("Atomic spin magnetization M(A)",
                      "M(A) is the integral over the atomic basin of the spin magnetization density "
                      "m(r) = ψ†Σψ (large and small components, four-component Pauli/Dirac spin matrices), in "
                      "electrons. M_x, M_y, M_z are its components, |M(A)| its length and 'M(A) along M' its "
                      "projection on the direction of the molecular magnetization (the sign tells parallel or "
                      "antiparallel spin polarization).",
                      "Zero for closed shells and for the equal-weight average of a degenerate manifold "
                      "(e.g. both components of a Kramers doublet). The atomic values add up to the molecular "
                      "magnetization; the closure error is in the run log. Noncollinear: the spin axis is not "
                      "fixed, because spin-orbit coupling mixes spin directions."),
    "spin_density": ("Spin magnetization density at a critical point",
                     "|m| is the length of the spin magnetization density vector m(r) = ψ†Σψ at the point; "
                     "'m along M' is its projection on the molecular magnetization direction (signed).",
                     "Only nonzero for open-shell states with a net magnetization (one component of a "
                     "degenerate manifold, or an unrestricted reference)."),
    "closure": ("Closure N(A) = λ(A) + ½ Σ δ(A,B)",
                "The difference between the population and the localized plus half the shared electrons.",
                "Zero in exact arithmetic; its size is the quadrature error of the atomic overlap matrices."),
    # ------------------------------------------------------------------ maps
    "gradient_paths_map": ("Gradient paths of ρ",
                           "Trajectories of ∇ρ in the plane, started on a small circle around each nucleus.",
                           "They fill the atomic basins; the thick orange lines are the interatomic surfaces that "
                           "separate the atoms, the black lines the bond paths."),
    "gradL_map": ("Field lines of ∇L",
                  "Trajectories of the gradient of L = −∇²ρ in the plane.",
                  "They run up to the maxima of L: the nuclei and the valence-shell charge concentrations."),
    "isosurface": ("Isosurface",
                   "The surface where a property has one chosen value.",
                   "ρ = 0.001 au gives the molecular envelope; ∇²ρ = 0 shows the boundary between concentration "
                   "and depletion."),
}


def html(key: str) -> str:
    """Rich text for a tooltip or an info box."""
    t = HELP.get(key)
    if t is None:
        return ""
    from html import escape
    title, what, how = (escape(x, quote=False) for x in t)
    s = f"<b>{title}</b><br>{what}"
    if how:
        s += f"<br><i>How to read it:</i> {how}"
    return s


def plain(key: str) -> str:
    t = HELP.get(key)
    if t is None:
        return ""
    return " ".join(x for x in t if x)
