"""Compendium notes: relativistic Hamiltonians and effects; basis sets."""
NOTES = {
"Kramers-paired spinor geminals: two-component (X2C-1e) spinor DOCI with spin-orbit coupling": dict(
    eq=r"""\Psi = \sum_S c_S\prod_{p\in S}a_p^\dagger a_{\bar p}^\dagger|\rangle,\ \ \bar p = \hat K p,\qquad
\langle S|\hat H|S\rangle = \sum_{u\in O}h_{uu} + \tfrac12\sum_{u,v\in O}\langle uv\|uv\rangle,\quad
\langle S - p + q|\hat H|S\rangle = \langle q\bar q\|p\bar p\rangle""",
    how=r"Kramers pairs built from the X2C-RHF spinors with the time-reversal operator $\hat K = -i\sigma_y\hat K_0$ (degenerate groups re-paired and orthonormalized), X2C-1e integrals in those spinors, the complex Hermitian pair Hamiltonian diagonalized.",
    pros=r"Pair correlation with spin--orbit coupling included variationally; with Kramers-restricted orbital optimization ($\kappa = \begin{pmatrix}A & B\\ -B^* & A^*\end{pmatrix}$, $A$ anti-Hermitian, $B$ complex symmetric; analytic gradient from the seniority-zero spinor RDMs) the relativistic analogue of OO-DOCI, exact for two electrons.",
    limits=r"X2C-1e (no two-electron picture change yet); combinatorial pair space; BFGS needs hundreds of iterations."),
"Nonrelativistic Schroedinger": dict(
    eq=r"\hat H = -\sum_i\tfrac12\nabla_i^2 - \sum_{iA}\frac{Z_A}{r_{iA}} + \sum_{i<j}\frac{1}{r_{ij}} + \sum_{A<B}\frac{Z_AZ_B}{R_{AB}}",
    how=r"The default Hamiltonian; every method runs on it; it is the $c\to\infty$ limit checked by the relativistic tests.",
    pros=r"Fast and adequate for light elements.",
    limits=r"Relativistic effects grow as $Z^2$ (scalar) and $Z^4$ (spin--orbit, inner shells)."),
"First-order Pauli corrections (mass-velocity, Darwin)": dict(
    eq=r"\hat H_{\mathrm{MV}} = -\frac{1}{8c^2}\sum_i\nabla_i^4,\qquad \hat H_{\mathrm D} = \frac{\pi}{2c^2}\sum_{iA}Z_A\delta(\mathbf r_{iA})",
    how=r"First-order expectation values over the nonrelativistic density.",
    pros=r"Quick estimate of scalar relativistic effects in light molecules.",
    limits=r"Variationally unstable as operators; only first order."),
"Breit-Pauli spin-orbit mean field (SOMF, perturbative)": dict(
    eq=r"\hat H_{\mathrm{SO}} = \frac{\alpha^2}{2}\Big[\sum_{iA}\frac{Z_A}{r_{iA}^3}\hat{\mathbf l}_{iA}\cdot\hat{\mathbf s}_i - \sum_{i\ne j}\Big(\frac{\mathbf r_{ij}\times\mathbf p_i}{r_{ij}^3}\Big)\cdot(\hat{\mathbf s}_i + 2\hat{\mathbf s}_j)\Big]\ \to\ \text{mean field over the SCF density}",
    how=r"One- and two-electron Breit--Pauli integrals, contracted with the SCF density into an effective one-electron operator, used in state-interaction and perturbation steps.",
    pros=r"Spin--orbit splittings and couplings (phosphorescence, intersystem crossing) at low cost.",
    limits=r"Perturbative; poor for heavy elements (use X2C or 4c)."),
"Douglas-Kroll-Hess DKH1-DKH5 (scalar)": dict(
    eq=r"\hat H_{\mathrm{DKH}n} = \hat U_n\cdots\hat U_1\hat U_0\,\hat D\,\hat U_0^\dagger\hat U_1^\dagger\cdots\hat U_n^\dagger\Big|_{++} + O(V^{n+1}),\quad \hat U_k = \exp(\hat W_k)",
    how=r"Successive unitary decoupling in the eigenbasis of $p^2$ of the (decontracted) basis, scalar part, to the order requested.",
    pros=r"A well-tested scalar Hamiltonian with matching DK basis sets.",
    limits=r"Converges to X2C as the order grows; spin--orbit not included here."),
"ZORA scalar and spin-orbit": dict(
    eq=r"\hat H^{\mathrm{ZORA}} = \boldsymbol\sigma\cdot\mathbf p\,\frac{c^2}{2c^2 - V}\,\boldsymbol\sigma\cdot\mathbf p + V",
    how=r"Model-potential ZORA kernel integrated on a grid (scalar part and, in two components, the spin--orbit part).",
    pros=r"Simple, variationally stable; standard in DFT codes.",
    limits=r"Gauge dependence of the potential; inferior to X2C for core properties."),
"Spin-free X2C-1e": dict(
    eq=r"\hat h^{\mathrm{X2C}} = \mathbf R^\dagger\big(\mathbf h^{LL} + \mathbf h^{LS}\mathbf X + \mathbf X^\dagger\mathbf h^{SL} + \mathbf X^\dagger\mathbf h^{SS}\mathbf X\big)\mathbf R,\quad \mathbf C^S = \mathbf X\mathbf C^L,\ \mathbf R = (\mathbf S^{-1}\tilde{\mathbf S})^{-1/2}",
    how=r"Exact block diagonalization of the one-electron Dirac matrix in the decontracted basis, spin-free part, projected back to the contracted basis.",
    pros=r"Exact one-electron scalar relativity at nonrelativistic cost.",
    limits=r"Two-electron picture change neglected (X2C-1e)."),
"X2C-1e with spin-orbit": dict(
    eq=r"\hat h^{\mathrm{X2C}} = \hat h^{\mathrm{sf}} + i\boldsymbol\sigma\cdot\hat{\mathbf h}^{\mathrm{SO}}\quad(\text{same decoupling with the spin-dependent Dirac matrix})",
    how=r"The full one-electron Dirac matrix decoupled exactly; two-component SCF (GHF/GKS) and every spinor correlation method on top.",
    pros=r"Spin--orbit to all orders at two-component cost.",
    limits=r"Without amfX2C-type corrections the two-electron spin--orbit screening is missing (too large SO splittings)."),
"amfX2C and eamfX2C: two-electron scalar and spin-orbit picture-change corrections from atomic 4c densities": dict(
    eq=r"""\mathbf F^{2c} = \mathbf h^{\mathrm{X2C}} + \mathbf G^{2c}[\mathbf D] + \Delta\mathbf F,\qquad
\Delta\mathbf F = \mathbf R^\dagger\big(\mathbf G_{LL} + \mathbf G_{LS}\mathbf X + \mathbf X^\dagger\mathbf G_{SL} + \mathbf X^\dagger\mathbf G_{SS}\mathbf X\big)[\mathbf D^{4c}_\oplus]\mathbf R - \mathbf G^{2c}[\mathbf R^{-1}\mathbf D^{4c}_{\oplus,LL}\mathbf R^{-\dagger}],\quad
E = E^{2c}[\mathbf D] - \tfrac12\mathrm{Tr}(\Delta\mathbf F\,\mathbf D)""",
    how=r"""Average-of-configuration four-component DHF of every element in the decontracted basis; eamfX2C: their
superposition $\mathbf D^{4c}_\oplus$ in the molecule, one four-component Fock build, the molecular X2C matrices
$\mathbf X$, $\mathbf R$; amfX2C: the same per atom with atomic $\mathbf X$, $\mathbf R$, placed in the atomic
blocks. The fixed correction enters the two-component Fock matrix (PySCF's spinor X2C SCF, or CATRINA's own GHF
through \texttt{catrina-scf --hamiltonian x2c1e --amfx2c eamf}, where $\Delta\mathbf F$ is carried from the
$j$-adapted spinor basis to the spin-orbital one with the unitary spinor transformation) and counts once in the
energy; in the correlated Hamiltonian it is added to the one-electron operator and $\tfrac12\mathrm{Tr}(\Delta\mathbf F\mathbf D)$
is removed from the core energy.""",
    pros="Four-component quality (mEh in the energy, sub-mEh in spinor energies) at two-component cost: the missing two-electron spin--orbit screening of X2C-1e is restored.",
    limits="SCF and spinor single-reference correlation (MP2 to CCSD(T)) only (standalone route and catrina-scf GHF); not yet in the property routes or with DFT references; Dirac--Coulomb atomic densities (no Gaunt)."),
"Screened-nucleus spin-orbit (SNSO)": dict(
    eq=r"\hat h^{\mathrm{SO}}_{\mathrm{SNSO}} = \sum_A\sum_l\Big(1 - \sqrt{Q_l(Z_A)/Z_A}\Big)\,\hat h^{\mathrm{SO}}_{A,l}\quad(\text{nuclear spin--orbit term of atom } A \text{ in shell } l)",
    how=r"The one-electron X2C spin--orbit operator scaled shell by shell with Boettger's screening charges $Q_l$.",
    pros=r"Recovers most of the two-electron spin--orbit screening at no cost.",
    limits=r"Empirical screening parameters."),
"Dirac-Coulomb": dict(
    eq=r"\hat H_{\mathrm{DC}} = \sum_i\big[c\,\boldsymbol\alpha_i\cdot\mathbf p_i + \beta_i c^2 + V_{\mathrm{nuc}}(\mathbf r_i)\big] + \sum_{i<j}\frac{1}{r_{ij}}\quad(\text{no-pair projected})",
    how=r"Four-component SCF with all integral classes; correlated methods on the positive-energy spinors.",
    pros=r"The standard relativistic many-electron Hamiltonian.",
    limits=r"Misses the magnetic (Gaunt) and retardation (gauge) parts of the electron--electron interaction."),
"Dirac-Coulomb-Gaunt": dict(
    eq=r"\hat g_{ij} = \frac{1}{r_{ij}} - \frac{\boldsymbol\alpha_i\cdot\boldsymbol\alpha_j}{r_{ij}}",
    how=r"Gaunt integrals in the four-component Fock build (SCF level).",
    pros=r"Most of the Breit correction to fine structure and core energies.",
    limits=r"SCF only; not in magnetic response."),
"Dirac-Coulomb-Breit": dict(
    eq=r"\hat g_{ij} = \frac{1}{r_{ij}} - \frac{1}{2r_{ij}}\Big[\boldsymbol\alpha_i\cdot\boldsymbol\alpha_j + \frac{(\boldsymbol\alpha_i\cdot\mathbf r_{ij})(\boldsymbol\alpha_j\cdot\mathbf r_{ij})}{r_{ij}^2}\Big]",
    how=r"Gaunt plus gauge term in the four-component Fock build.",
    pros=r"Complete lowest-order QED electron--electron interaction (frequency-independent).",
    limits=r"SCF only; frequency-dependent Breit absent."),
"Effective QED: Uehling, Flambaum-Ginges self-energy, Wichmann-Kroll": dict(
    eq=r"V_{\mathrm{Ueh}}(r) = -\frac{2\alpha Z}{3\pi r}\int_1^\infty dt\,\Big(1 + \frac{1}{2t^2}\Big)\frac{\sqrt{t^2-1}}{t^2}e^{-2ctr},\qquad V_{\mathrm{SE}} = V_{\mathrm{mag}} + V_{\mathrm{el}}^{\mathrm{high}} + V_{\mathrm{el}}^{\mathrm{low}}",
    how=r"Radial potentials of the finite nucleus added to the one-electron operator of 4c (and picture-change transformed 2c) calculations.",
    pros=r"Leading QED corrections for heavy and superheavy elements.",
    limits=r"Effective potentials, not bound-state QED; self-energy models differ by up to 20 percent."),
"Finite nucleus: Gaussian and Fermi": dict(
    eq=r"\rho_{\mathrm G}(r) = Z\Big(\frac{\zeta}{\pi}\Big)^{3/2}e^{-\zeta r^2},\qquad \rho_{\mathrm F}(r) = \frac{\rho_0}{1 + e^{(r - c)/a}}",
    how=r"Nuclear potentials of the chosen distribution (radii from the isotope tables) in every Hamiltonian.",
    pros=r"Removes the point-nucleus singularity of the Dirac equation; required for 4c and for superheavy elements.",
    limits=r"Small model dependence (Gaussian vs Fermi) of core properties."),
"Nuclear recoil (normal and specific mass shifts)": dict(
    eq=r"\hat H_{\mathrm{rec}} = \frac{1}{2M}\Big(\sum_i\mathbf p_i\Big)^2 = \frac{1}{2M}\sum_i p_i^2 + \frac{1}{M}\sum_{i<j}\mathbf p_i\cdot\mathbf p_j",
    how=r"Expectation values of the normal and specific mass-shift operators over the SCF/correlated density.",
    pros=r"Isotope shifts of atomic spectra.",
    limits=r"Nonrelativistic form of the recoil operator."),
"Picture-change corrections of operators and densities": dict(
    eq=r"\langle\hat O\rangle = \mathrm{Tr}\big[\mathbf D^{2c}\,\mathbf U^\dagger\mathbf O^{4c}\mathbf U\big] \ne \mathrm{Tr}\big[\mathbf D^{2c}\mathbf O^{\mathrm{NR}}\big],\quad \mathbf U = \begin{pmatrix}\mathbf R\\ \mathbf X\mathbf R\end{pmatrix}",
    how=r"Operators (and the density for QTAIM) transformed with the X2C decoupling matrices before they are evaluated.",
    pros=r"Two-component properties near the nucleus (EFG, contact densities, QTAIM) consistent with 4c.",
    limits=r"Exact for one-electron operators; two-electron picture change is not included."),
"Superheavy elements Z = 119-172": dict(
    eq=r"\varepsilon_{1s} \to -c^2 \text{ as } Z\to Z_{\mathrm{cr}}\approx 170\ \text{(finite nucleus)},\qquad \text{point nucleus: } \gamma = \sqrt{\kappa^2 - (Z/c)^2}\ \text{real only for } Z<137|\kappa|",
    how=r"Four-component SCF with a finite nucleus, even-tempered bases and the supercritical checks of the radial Dirac equation.",
    pros=r"Chemistry beyond the known periodic table, where only 4c is meaningful.",
    limits=r"QED effects grow large; nuclear radii are extrapolated."),
"Factorial decomposition of relativistic effects (SR, SO1, SO2, 4c, Gaunt, Breit)": dict(
    eq=r"P_{\mathrm{DCB}} - P_{\mathrm{NR}} = \underbrace{(P_{\mathrm{sf}} - P_{\mathrm{NR}})}_{\mathrm{SR}} + \underbrace{(P_{\mathrm{X2C}} - P_{\mathrm{sf}})}_{\mathrm{SO}} + (P_{\mathrm{DC}} - P_{\mathrm{X2C}}) + (P_{\mathrm{DCG}} - P_{\mathrm{DC}}) + (P_{\mathrm{DCB}} - P_{\mathrm{DCG}})",
    how=r"The same property computed along the ladder of Hamiltonians; the steps add up exactly.",
    pros=r"Shows which relativistic effect controls a property.",
    limits=r"The split depends on the order of the steps."),
"Spin-orbit in correlated and excited states": dict(
    eq=r"\hat H = \hat H^{\mathrm{sf}} + \hat H^{\mathrm{SO}}\ \text{in the correlated (spinor) method, or } \langle\Psi_I^{S M}|\hat H^{\mathrm{SO}}|\Psi_J^{S'M'}\rangle\ \text{(state interaction)}",
    how=r"Either variationally (every spinor method on 2c/4c Hamiltonians) or by state interaction with SOMF couplings.",
    pros=r"Fine-structure splittings and spin-forbidden transitions.",
    limits=r"State interaction is limited by the number of states included."),
"Spin-orbit in NMR shielding (four-component DHF, all orders)": dict(
    eq=r"\sigma_{K,uv} = \frac{\partial^2 E}{\partial B_u\,\partial m_{K,v}},\quad \hat h(\mathbf B,\mathbf m_K) = c\,\boldsymbol\alpha\cdot(\mathbf p + \mathbf A_B + \mathbf A_{m_K}) + \beta c^2 + V",
    how=r"See the four-component NMR entries: spin--orbit is part of the Dirac Hamiltonian, so every 4c shielding includes it to all orders (DHF and DKS; X2C-1e by finite fields).",
    pros=r"Heavy-atom effects on light-atom shifts (HALA) included exactly.",
    limits=r"No Gaunt/Breit in the response."),
"Gaussian bases of the Basis Set Exchange (Pople, cc, def2, ANO, Dyall, x2c, -DK), offline": dict(
    eq=r"\chi_\mu(\mathbf r) = N\,x^ly^mz^n\sum_k d_{k\mu}\,e^{-\alpha_k r^2}\quad\text{(contracted Cartesian or spherical Gaussians)}",
    how=r"Basis Set Exchange data shipped with CATRINA (works offline), with per-element provenance recorded in the log.",
    pros=r"Every standard family, including relativistic (Dyall, x2c, -DK) sets.",
    limits=r"Gaussians miss the cusp; large sets are needed for high accuracy (use CBS or F12)."),
"Decontracted bases, kinetic balance (RKB) of contracted bases": dict(
    eq=r"\chi^S_\mu = \frac{1}{2c}\boldsymbol\sigma\cdot\mathbf p\,\chi^L_\mu,\qquad \text{contracted large component} \Rightarrow \text{decontract or balance per primitive}",
    how=r"Basis decontraction on request (and automatically where kinetic balance requires it), restricted kinetic balance of the small component.",
    pros=r"Avoids variational collapse and contraction errors in 4c calculations.",
    limits=r"Decontraction increases the basis size."),
"User bases (ORCA newgto, NWChem, Gaussian files)": dict(
    eq=r"\text{per-element shells read from the file: } \{l, \alpha_k, d_k\}",
    how=r"Parsers for ORCA %basis/newgto blocks, NWChem and Gaussian basis files, with the source in the log.",
    pros=r"Any published or custom basis can be used.",
    limits=r"The user is responsible for the quality of the basis."),
"GIAO (London orbitals)": dict(
    eq=r"\chi_\mu(\mathbf r;\mathbf B) = \exp\Big[-\frac{i}{2}(\mathbf B\times\mathbf R_\mu)\cdot\mathbf r\Big]\chi_\mu(\mathbf r)",
    how=r"London phase factors in the magnetic integrals (nonrelativistic, X2C finite fields with a common origin, 4c RMB).",
    pros=r"Gauge-origin-independent magnetic properties with fast basis convergence.",
    limits=r"Integrals with the London derivative are needed for every new operator (none for Gaunt in libcint)."),
"Auxiliary bases for RI/DF": dict(
    eq=r"(\mu\nu| \approx \sum_P C_{\mu\nu}^P\,(P|,\qquad \mathbf C = (\mu\nu|Q)\,\mathbf V^{-1}",
    how=r"Standard JK/RI fitting sets, or PySCF's even-tempered generator when none exists for an element.",
    pros=r"Fast and compact integral approximations.",
    limits=r"Generated sets are less accurate than optimized ones."),
"Complete-basis-set extrapolation (X^-3, power, Karton-Martin, Feller)": dict(
    eq=r"E_X = E_\infty + A X^{-3}\ \ (\text{correlation}),\qquad E_X = E_\infty + Be^{-\alpha X}\ \ (\text{Feller, HF}),\qquad E_X = E_\infty + A(X+1)e^{-9\sqrt X}\ \ (\text{Karton--Martin})",
    how=r"\texttt{catrina-cbs} runs the cardinal series and fits each component with its formula.",
    pros=r"Removes most of the basis-set error from two or three basis sets.",
    limits=r"Needs a consistent basis family; extrapolation can amplify noise."),
"Counterpoise correction of BSSE (Boys-Bernardi)": dict(
    eq=r"\Delta E^{\mathrm{CP}} = E_{AB}^{AB} - E_A^{AB} - E_B^{AB}\quad(\text{monomers in the dimer basis, ghost atoms})",
    how=r"\texttt{catrina-cp} runs the dimer and the monomers with ghost functions at the dimer geometry.",
    pros=r"Removes the basis-set superposition error of interaction energies.",
    limits=r"Overcorrects in small basis sets; for large bases the effect vanishes."),
"Explicitly correlated (F12) bases": dict(
    eq=r"\text{orbital basis cc-pVXZ-F12} + \text{OptRI CABS} + \text{RI-MP2 fitting set},\quad \gamma(X) = 0.9, 1.0, 1.0\ a_0^{-1}",
    how=r"The F12 basis families with their matching CABS and fitting sets and the recommended geminal exponents.",
    pros=r"Designed for F12: near-CBS correlation energies with X = 2 or 3.",
    limits=r"Larger than standard sets of the same X."),
}
