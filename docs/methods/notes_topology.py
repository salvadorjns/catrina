"""Compendium notes: chemical and topological analysis; extended systems."""
NOTES = {
"QTAIM: critical points, bond paths, basins, properties (four-component, X2C, NR)": dict(
    eq=r"""\nabla\rho(\mathbf r_c) = 0,\ \ (\omega,\sigma) \text{ from the eigenvalues of } \nabla\nabla\rho,\qquad
\Omega_A:\ \nabla\rho\cdot\mathbf n = 0 \text{ on } \partial\Omega_A,\qquad N(A) = \int_{\Omega_A}\rho,\ \ \rho^{4c} = \sum_i n_i\big(|\psi_i^L|^2 + |\psi_i^S|^2\big)""",
    how=r"""CATRINA's engine: the density of the chosen Hamiltonian (four-component with both components, X2C with
picture-change corrected density, or nonrelativistic), critical points by Newton search from nuclei, midpoints and
rings, bond paths by gradient lines, atomic basins by interatomic-surface tracing and radial quadrature, AIMAll-style
summary of every atomic property.""",
    pros="Atoms, bonds and their properties defined from the density alone; the same partition for every Hamiltonian, including 4c.",
    limits="Non-nuclear attractors and flat densities need finer grids; integration errors are reported per atom (L(A))."),
"IQA (nonrelativistic)": dict(
    eq=r"E = \sum_A E^A_{\mathrm{self}} + \sum_{A<B}E^{AB}_{\mathrm{int}},\quad E^{AB}_{\mathrm{int}} = V_{nn}^{AB} + V_{ne}^{AB} + V_{en}^{AB} + V_{ee,C}^{AB} + V_{ee,xc}^{AB}",
    how="Basin-pair integrals of the one-particle density and of the pair density (Coulomb and exchange-correlation parts) on the QTAIM basins.",
    pros="Chemical energy decomposition without reference states; covalent (xc) and ionic (classical) parts of each bond.",
    limits="Six-dimensional integrals: costly and grid-sensitive."),
"Relativistic IQA: four-component Dirac-Hartree-Fock": dict(
    eq=r"T_A = \int_{\Omega_A}\Big[c\,\psi^{\dagger}\boldsymbol\alpha\cdot\mathbf p\,\psi + (\beta - 1)c^2|\psi|^2\Big],\qquad \sum_A E^A_{\mathrm{self}} + \sum_{A<B}E^{AB}_{\mathrm{int}} = E_{\mathrm{DHF}}",
    how="The four-component kinetic-energy density and the four-component pair density of DHF integrated over QTAIM basins; closure to the DHF energy is checked.",
    pros="Relativistic energy decomposition of bonds of heavy elements.",
    limits="DHF only (no correlated or DKS IQA); X2C/DKH have nonlocal one-electron operators that do not partition this way."),
"ELF topology (attractors, basins, synaptic order)": dict(
    eq=r"\mathrm{ELF} = \frac{1}{1 + (D/D_h)^2},\quad D = \tau - \frac{|\nabla\rho|^2}{8\rho},\ D_h = \tfrac{3}{10}(3\pi^2)^{2/3}\rho^{5/3}",
    how="ELF on grids, its attractors and basins by gradient ascent, basin populations and synaptic order.",
    pros="Lone pairs, bonds and shells as basins of a scalar field.",
    limits="Relativistic generalizations of ELF are not unique."),
"LOL, NCI/RDG, IRI, IGMH, MEP": dict(
    eq=r"s = \frac{|\nabla\rho|}{2(3\pi^2)^{1/3}\rho^{4/3}},\quad \mathrm{IRI} = \frac{|\nabla\rho|}{\rho^{a}},\quad \delta g = |\textstyle\sum_i\nabla\rho_i| - |\nabla\rho|,\quad V(\mathbf r) = \sum_A\frac{Z_A}{|\mathbf r - \mathbf R_A|} - \int\frac{\rho(\mathbf r')}{|\mathbf r - \mathbf r'|}",
    how="Fields on planes and cubes from the wave function (any Hamiltonian's density), exported as VTK/cube/PNG.",
    pros="Noncovalent interactions and reactivity maps.",
    limits="Qualitative analyses; isovalue choices matter."),
"Natural bond orbitals: Lewis structure, hybrids, E(2)": dict(
    eq=r"\mathbf P^{\mathrm{NAO}}\to\text{NHOs}\to\text{NBOs},\qquad E^{(2)}_{i\to j^*} = -q_i\frac{F_{ij}^2}{\varepsilon_{j^*} - \varepsilon_i}",
    how="Own NBO implementation: natural atomic orbitals by occupancy-weighted symmetric orthogonalization, Lewis search, hybrids, second-order donor--acceptor energies.",
    pros="Lewis-structure language for any SCF density.",
    limits="Basis-set dependent; Lewis search heuristics for delocalized systems."),
"IAO/IBO": dict(
    eq=r"\text{IAOs: } |\rho_i\rangle = \hat O\hat{\tilde O}|p_i\rangle + (1 - \hat O)(1 - \hat{\tilde O})\hat P_{12}|p_i\rangle,\quad \text{IBOs: } \max\sum_{iA}(q_A^i)^4",
    how="Intrinsic atomic orbitals from a minimal reference basis, intrinsic bond orbitals by Pipek--Mezey-like localization.",
    pros="Basis-insensitive charges and chemically intuitive orbitals.",
    limits="Depends on the reference minimal basis."),
"Laplacian of the density, source function, stress tensor": dict(
    eq=r"\nabla^2\rho,\qquad \rho(\mathbf r) = \int\frac{-\nabla^2\rho(\mathbf r')}{4\pi|\mathbf r - \mathbf r'|}d\mathbf r' = \sum_A S(\mathbf r,\Omega_A),\qquad \boldsymbol\sigma(\mathbf r) = -\tfrac14\big[(\nabla\nabla + \nabla'\nabla') - (\nabla\nabla' + \nabla'\nabla)\big]\gamma",
    how="Analytic second derivatives of the density, the source function by basin integration, the quantum stress tensor from the one-particle density matrix.",
    pros="Charge concentrations (VSCC), the atomic origin of the density at a point, and electronic forces.",
    limits="The stress tensor is not unique (a chosen form is used)."),
"Delocalization, multicenter and aromaticity indices (DI, MCI, Iring, PDI, HOMA)": dict(
    eq=r"\delta(A,B) = 2\sum_{ij}S_{ij}(A)S_{ji}(B)\ (\text{single det.}),\quad I_{\mathrm{ring}} = \sum_{i_1\ldots i_n}S_{i_1i_2}(A_1)\cdots S_{i_ni_1}(A_n),\quad \mathrm{HOMA} = 1 - \frac{\alpha}{n}\sum(R_{\mathrm{opt}} - R_i)^2",
    how="Atomic overlap matrices on QTAIM or fuzzy-atom basins; multicenter indices by sums over ring permutations; PDI from para delocalization; HOMA from geometry.",
    pros="Electron sharing between any atoms and aromaticity in several definitions.",
    limits="Indices depend on the partition and the level of theory."),
"Localization-delocalization matrices (LDM): closure, superatoms, eigenvalues, Frobenius and spectrum distances, reaction paths, delocalization network": dict(
    eq=r"\zeta_{AA} = \mathrm{LI}(A),\ \ \zeta_{AB} = \tfrac12\mathrm{DI}(A,B),\qquad \sum_B\zeta_{AB} = N(A),\ \ \sum_{AB}\zeta_{AB} = N,\qquad d(\zeta,\zeta') = \|\zeta - P\zeta'P^{\mathsf T}\|_F",
    how=r"\texttt{catrina-ldm} reads the LI and DI of any QTAIM state folder (NR, X2C, 4c, correlated through the 2-RDM), checks the closure per row, groups atoms into superatoms by $P\zeta P^{\mathsf T}$, finds the element-preserving permutation that minimizes the Frobenius distance, and tabulates paths.",
    pros="A molecule's whole electron-sharing pattern in one matrix: fingerprints, similarity, reaction tracking.",
    limits="No PCA or regression of LDM sets yet; inherits the QTAIM integration error."),
"Charges: Mulliken, NPA, Hirshfeld, VDD, CHELPG, MSK, QTAIM": dict(
    eq=r"q_A^{\mathrm{Mull}} = Z_A - \sum_{\mu\in A}(\mathbf{DS})_{\mu\mu},\quad q_A^{\mathrm H} = Z_A - \int w_A\rho,\ w_A = \frac{\rho_A^0}{\sum_B\rho_B^0},\quad \text{ESP: } \min\sum_k\Big(V_k - \sum_A\frac{q_A}{r_{kA}}\Big)^2",
    how="Population analysis from the density matrix; Hirshfeld/VDD with spherical pro-atoms; CHELPG/MSK by least-squares fits to the electrostatic potential on grids/shells; QTAIM from the basins.",
    pros="Several complementary charge definitions side by side.",
    limits="Charges are not observables; Mulliken is basis-set unstable."),
"Loewdin charges (all Hamiltonians, 4c layout)": dict(
    eq=r"q_A = Z_A - \sum_{\mu\in A}\big(\mathbf S^{1/2}\mathbf D\mathbf S^{1/2}\big)_{\mu\mu}\quad(\text{4c: large and small components assigned to their atom})",
    how="Symmetric orthogonalization of the density matrix in the native layout of each Hamiltonian.",
    pros="More stable than Mulliken; defined for 4c densities.",
    limits="Still basis dependent."),
"CM5 charges (Hirshfeld mapped by Charge Model 5)": dict(
    eq=r"q_k^{\mathrm{CM5}} = q_k^{\mathrm H} + \sum_{k'\ne k}T_{kk'}B_{kk'},\quad B_{kk'} = \exp[-\alpha(R_{kk'} - R_{Z_k} - R_{Z_{k'}})]",
    how="Hirshfeld charges corrected with the published CM5 parameters.",
    pros="Charges reproducing dipole moments across basis sets.",
    limits="Parametrized for neutral organic and main-group molecules."),
"Iterative Hirshfeld (Hirshfeld-I) charges": dict(
    eq=r"w_A^{(n)} = \frac{\rho_A^{0}(N_A^{(n)})}{\sum_B\rho_B^0(N_B^{(n)})},\qquad N_A^{(n+1)} = \int w_A^{(n)}\rho\ \ \text{until self-consistent}",
    how="Pro-atom densities interpolated between integer-charge spherical atoms, iterated to the fixed point.",
    pros="Less dependent on the promolecule than Hirshfeld; larger, more chemical charges.",
    limits="Anion pro-atoms need care; convergence can be slow."),
"Becke fuzzy-atom populations": dict(
    eq=r"N_A = \int w_A^{\mathrm{Becke}}(\mathbf r)\rho(\mathbf r)\,d\mathbf r,\qquad w_A = \frac{P_A}{\sum_BP_B},\ P_A = \prod_{B\ne A}s(\mu_{AB})",
    how="Becke cells used for delocalization indices and IQA cross-checks.",
    pros="Smooth, cheap partition.",
    limits="Not offered as a charge scheme of its own."),
"Conceptual DFT: Fukui functions (condensed, on a grid)": dict(
    eq=r"f^+(\mathbf r) = \rho_{N+1}(\mathbf r) - \rho_N(\mathbf r),\quad f^-(\mathbf r) = \rho_N - \rho_{N-1},\quad f^0 = \tfrac12(f^+ + f^-)",
    how="Finite differences of the densities of the N, N+1 and N-1 systems at fixed geometry; condensed by any charge scheme.",
    pros="Where a molecule accepts or donates electrons.",
    limits="Finite-difference approximation of a derivative."),
"Conceptual DFT: chemical potential, hardness, softness, electrophilicity, local softness": dict(
    eq=r"\mu = -\tfrac12(I + A),\quad \eta = I - A,\quad S = 1/\eta,\quad \omega = \frac{\mu^2}{2\eta},\quad s(\mathbf r) = S f(\mathbf r)",
    how="Vertical I and A by Delta-SCF with the same method and Hamiltonian.",
    pros="Global reactivity descriptors from first principles.",
    limits="Negative electron affinities make A ill-defined in finite bases."),
"Conceptual DFT: dN_max, electrodonating/electroaccepting powers, nucleofugality, electrofugality": dict(
    eq=r"\Delta N_{\max} = -\mu/\eta,\quad \omega^\pm = \frac{(I + 3A)^2}{16(I - A)},\ \frac{(3I + A)^2}{16(I - A)},\quad \Delta E_n = \frac{(\mu + \eta)^2}{2\eta},\ \Delta E_e = \frac{(\mu - \eta)^2}{2\eta}",
    how="From I and A; the identities between them are checked.",
    pros="Charge-transfer propensities.",
    limits="Same as the global descriptors."),
"Conceptual DFT: dual descriptor, philicity, relative electro/nucleophilicity, Parr functions, frontier-orbital Fukui, Koopmans variants": dict(
    eq=r"\Delta f(\mathbf r) = f^+ - f^-,\quad \omega(\mathbf r) = \omega f(\mathbf r),\quad P^\pm(\mathbf r) = \rho^{\mathrm{spin}}_{\text{radical anion/cation}},\quad f^\pm_{\mathrm{FO}} = |\phi_{\mathrm{LUMO/HOMO}}|^2",
    how="Densities and spin densities of the ions; orbital approximations for comparison.",
    pros="Site selectivity in several conventions.",
    limits="Conventions differ in the literature."),
"Conceptual DFT: condensed linear response function, Fukui potential": dict(
    eq=r"\chi(\mathbf r,\mathbf r') = \Big(\frac{\delta\rho(\mathbf r)}{\delta v(\mathbf r')}\Big)_N,\quad \chi_{AB} = \frac{\partial N_A}{\partial v_B},\qquad v_f^\pm(\mathbf r) = \int\frac{f^\pm(\mathbf r')}{|\mathbf r - \mathbf r'|}d\mathbf r'",
    how="Coupled-perturbed response to atom-condensed potential perturbations; the Fukui potential by Coulomb integration.",
    pros="Polarizability between atoms; checked symmetric, row sums zero, negative semidefinite.",
    limits="Depends on the condensation scheme."),
"SAPT0 (all terms: elst10, exch10 S^inf and S^2, ind20,r, exch-ind20,r, delta HF, disp20, exch-disp20)": dict(
    eq=r"E_{\mathrm{int}}^{\mathrm{SAPT0}} = E^{(10)}_{\mathrm{elst}} + E^{(10)}_{\mathrm{exch}} + E^{(20)}_{\mathrm{ind,r}} + E^{(20)}_{\mathrm{exch-ind,r}} + \delta E_{\mathrm{HF}} + E^{(20)}_{\mathrm{disp}} + E^{(20)}_{\mathrm{exch-disp}}",
    how="Own SAPT0 on monomer HF wave functions in the dimer basis, all terms; checked against Psi4 to about 0.01 mEh.",
    pros="Interaction energy split into physical components.",
    limits="SAPT0 lacks intramonomer correlation (no SAPT2+)."),
"Bond analysis of dimers (all AIMAll properties, Ehrenfest/Feynman forces)": dict(
    eq=r"\mathbf F^{\mathrm{Ehr}}_A = -\oint_{\partial\Omega_A}\boldsymbol\sigma\cdot d\mathbf S,\qquad \mathbf F^{\mathrm{Feyn}}_A = -Z_A\nabla_A\Big[\sum_{B}\frac{Z_B}{R_{AB}} - \int\frac{\rho}{|\mathbf r - \mathbf R_A|}\Big]",
    how="The exact mid-plane interatomic surface of homonuclear dimers, every atomic property, Ehrenfest force from the stress tensor and Feynman force from the density.",
    pros="Complete bond characterization along dissociation curves (the Miztli campaign).",
    limits="Exact surface only for homonuclear dimers; other molecules through the general QTAIM engine."),
"Molecules, ions, radicals, complexes, clusters": dict(
    eq=r"\text{finite systems: } N\text{ electrons, any charge and multiplicity, Cartesian or Z-matrix geometry}",
    how="Every method of CATRINA applies; geometry readers for xyz, Z-matrix and other programs' files.",
    pros="The general case.",
    limits="Periodicity needs the periodic entries."),
"Crystals, slabs, chains (1D/2D/3D) with Gaussian orbitals and GTH pseudopotentials: HF and KS with k-point sampling": dict(
    eq=r"\psi_{n\mathbf k}(\mathbf r) = \sum_\mu c_{\mu n}(\mathbf k)\sum_{\mathbf T}e^{i\mathbf k\cdot\mathbf T}\chi_\mu(\mathbf r - \mathbf T),\qquad \mathbf F(\mathbf k)\mathbf C(\mathbf k) = \mathbf S(\mathbf k)\mathbf C(\mathbf k)\boldsymbol\varepsilon(\mathbf k)",
    how=r"PySCF's PBC module (GTH pseudopotentials, FFT or Gaussian density fitting) driven by \texttt{catrina-periodic}.",
    pros="Solids and surfaces with the same Gaussian machinery.",
    limits="Pseudopotentials only; large cells are expensive."),
"Band structures and densities of states": dict(
    eq=r"\varepsilon_n(\mathbf k) \text{ along high-symmetry paths},\qquad g(E) = \frac{1}{N_k}\sum_{n\mathbf k}\delta_\sigma(E - \varepsilon_{n\mathbf k})",
    how="Non-self-consistent k-path diagonalizations and Gaussian-broadened DOS.",
    pros="Gaps and band dispersions.",
    limits="KS gaps underestimate (use hybrids)."),
"Periodic MP2 (k points) and DFT+U": dict(
    eq=r"E^{(2)} = \frac{1}{N_k^3}\sum_{\mathbf k_i\mathbf k_j\mathbf k_a}\sum_{ijab}\frac{(ia|jb)\big[2(ai|bj) - (bi|aj)\big]}{\varepsilon_i + \varepsilon_j - \varepsilon_a - \varepsilon_b}\ (\mathbf k_b = \mathbf k_i + \mathbf k_j - \mathbf k_a),\qquad E_{\mathrm{DFT+U}} = E_{\mathrm{DFT}} + \frac U2\sum_\sigma\mathrm{Tr}[\mathbf n^\sigma(1 - \mathbf n^\sigma)]",
    how="PySCF's KMP2 and DFT+U (Dudarev) driven by CATRINA.",
    pros="Correlation in solids; localized d/f states.",
    limits="KMP2 cost grows steeply with k points."),
"Periodic CCSD (k points)": dict(
    eq=r"\hat T_2 = \tfrac14\sum t_{i\mathbf k_i\,j\mathbf k_j}^{a\mathbf k_a\,b\mathbf k_b}\,a_{a\mathbf k_a}^\dagger a_{b\mathbf k_b}^\dagger a_{j\mathbf k_j}a_{i\mathbf k_i},\quad \mathbf k_i + \mathbf k_j - \mathbf k_a - \mathbf k_b = \mathbf G",
    how="PySCF's KCCSD.",
    pros="Coupled-cluster accuracy for small cells.",
    limits="Very expensive; small meshes only."),
}
