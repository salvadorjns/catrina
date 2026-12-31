"""Compendium notes: spectroscopy and magnetic response."""
NOTES = {
"IR: harmonic frequencies, normal modes, intensities": dict(
    eq=r"\mathbf H^{\mathrm{mw}}_{AB} = \frac{1}{\sqrt{M_AM_B}}\frac{\partial^2E}{\partial x_A\partial x_B},\quad \mathbf H^{\mathrm{mw}}\mathbf L = \mathbf L\boldsymbol\omega^2,\qquad I_k \propto \Big|\frac{\partial\boldsymbol\mu}{\partial Q_k}\Big|^2",
    how=r"Hessian by central differences of analytic (or numerical) gradients at any level, projection of translations and rotations, dipole derivatives for intensities.",
    pros=r"Works for every method and Hamiltonian, including 4c.",
    limits=r"Harmonic; the cost is 6N gradients."),
"Raman activities": dict(
    eq=r"S_k = 45\,\alpha_k'^2 + 7\,\gamma_k'^2,\qquad \alpha_k' = \tfrac13\mathrm{Tr}\,\frac{\partial\boldsymbol\alpha}{\partial Q_k}",
    how=r"Polarizability derivatives along the normal modes by finite differences.",
    pros=r"Complements IR selection rules.",
    limits=r"Static (off-resonance) polarizabilities."),
"UV-Vis: TDHF/TDDFT (RPA, TDA), singlets/triplets, spin-orbit": dict(
    eq=r"\begin{pmatrix}\mathbf A & \mathbf B\\ \mathbf B^* & \mathbf A^*\end{pmatrix}\begin{pmatrix}\mathbf X\\ \mathbf Y\end{pmatrix} = \omega\begin{pmatrix}\mathbf 1 & 0\\ 0 & -\mathbf 1\end{pmatrix}\begin{pmatrix}\mathbf X\\ \mathbf Y\end{pmatrix},\quad A_{ia,jb} = \delta_{ij}\delta_{ab}(\varepsilon_a - \varepsilon_i) + (ia|jb) + (ia|f_{\mathrm{xc}}|jb) - c_x(ij|ab)",
    how=r"Davidson solution of linear response (RPA or TDA), singlet and triplet blocks, spinor version for spin--orbit; oscillator strengths from the transition densities.",
    pros=r"Valence excitation spectra of large molecules.",
    limits=r"Charge-transfer and Rydberg states depend strongly on the functional."),
"Fluorescence (excited-state minimum, emission, Stokes shift, radiative rate); T1 emission energy": dict(
    eq=r"k_r = \frac{4\omega^3}{3c^3}|\boldsymbol\mu_{0n}|^2\ \ (\text{au}),\qquad \Delta_{\mathrm{Stokes}} = \omega_{\mathrm{abs}}(R_0) - \omega_{\mathrm{em}}(R_n^*)",
    how=r"Excited-state geometry optimization with analytic TDDFT/TDA gradients, emission energy and Einstein coefficient at the excited-state minimum.",
    pros=r"Emission spectra and lifetimes from first principles.",
    limits=r"Vertical approximation (no vibronic band shape)."),
"Phosphorescence rates (SOMF couplings, TDA states, first-order perturbation; SO-CIS check)": dict(
    eq=r"\boldsymbol\mu(T_1^{M}\to S_0) = \sum_n\frac{\langle S_0|\boldsymbol\mu|S_n\rangle\langle S_n|\hat H_{\mathrm{SO}}|T_1^M\rangle}{E_{T_1} - E_{S_n}} + \sum_m\frac{\langle S_0|\hat H_{\mathrm{SO}}|T_m\rangle\langle T_m|\boldsymbol\mu|T_1^M\rangle}{E_{S_0} - E_{T_m}}",
    how=r"SOMF couplings between TDA singlets and triplets, first-order perturbation over the sublevels, rates by the Einstein formula; checked against exact spin--orbit CIS.",
    pros=r"Spin-forbidden radiative rates (OLED emitters).",
    limits=r"First-order perturbation; converged sums over states are needed."),
"NMR shielding (GIAO), NICS": dict(
    eq=r"\sigma_{K,uv} = \frac{\partial^2 E}{\partial B_u\partial m_{K,v}} = \sigma^{\mathrm{dia}} + \sigma^{\mathrm{para}},\qquad \mathrm{NICS}(\mathbf r) = -\tfrac13\mathrm{Tr}\,\boldsymbol\sigma(\mathbf r)",
    how=r"Coupled-perturbed HF/KS with London orbitals (PySCF properties), shielding at nuclei or at ghost points (NICS).",
    pros=r"Chemical shifts and aromaticity indices with gauge-origin independence.",
    limits=r"Nonrelativistic; heavy elements need the 4c route."),
"Orbital NMR shielding of open shells (UHF/UKS, GIAO)": dict(
    eq=r"\sigma^{\mathrm{orb}} = \sum_{\sigma=\alpha,\beta}\big(\sigma^{\mathrm{dia}}_\sigma + \sigma^{\mathrm{para}}_\sigma\big)\quad\text{with separate } \alpha,\beta \text{ responses}",
    how=r"GIAO response of both spin densities (PySCF's UHF NMR corrected for $n_\alpha\ne n_\beta$).",
    pros=r"The orbital part of paramagnetic NMR.",
    limits=r"Hyperfine contributions are in the paramagnetic NMR entry."),
"Frequency-dependent magnetizability (TDHF/RPA, common gauge)": dict(
    eq=r"\xi(\omega) = \xi^{\mathrm{dia}} + \sum_n\frac{2\omega_n|\langle 0|\hat{\mathbf L}/2|n\rangle|^2}{\omega^2 - \omega_n^2}",
    how=r"Linear-response equations at real frequency, solved directly; the static limit equals PySCF's magnetizability.",
    pros=r"Dynamic magnetic response and its poles.",
    limits=r"Common gauge origin (slow basis convergence)."),
"Paramagnetic NMR shielding (orbital + contact + pseudocontact, ZFS for S > 1/2)": dict(
    eq=r"\boldsymbol\sigma = \boldsymbol\sigma^{\mathrm{orb}} - \frac{\mu_B}{g_N\mu_N k T}\,\mathbf g\,\langle\mathbf S\mathbf S\rangle\,\mathbf A\quad(\text{Moon--Patchkovskii; Soncini--Van den Heuvel with ZFS})",
    how=r"Orbital shielding, g and A tensors and ZFS from the SCF, combined through the spin-Hamiltonian thermal average.",
    pros=r"pNMR shifts of radicals and transition-metal complexes.",
    limits=r"Spin-Hamiltonian validity; ZFS spin--orbit part not used (PySCF 2.15 defect)."),
"NMR spin-spin couplings": dict(
    eq=r"J_{KL} = \frac{h\gamma_K\gamma_L}{4\pi^2}\frac{\partial^2E}{\partial m_K\partial m_L} = J^{\mathrm{DSO}} + J^{\mathrm{PSO}} + J^{\mathrm{FC}} + J^{\mathrm{SD}}",
    how=r"PySCF properties (all four terms); the Fermi-contact term checked by finite-field UHF.",
    pros=r"Indirect couplings for structure assignment.",
    limits=r"Nonrelativistic; FC needs core-flexible basis sets."),
"Relativistic NMR shielding: four-component DHF, restricted magnetic balance, London orbitals": dict(
    eq=r"\chi^S_\mu(\mathbf B) = \frac{1}{2c}\boldsymbol\sigma\cdot\big(\mathbf p + \mathbf A_B\big)\chi^L_\mu,\qquad \sigma = \mathrm{Tr}\Big[\mathbf D\frac{\partial^2\mathbf h}{\partial B\partial m}\Big] + \mathrm{Tr}\Big[\frac{\partial\mathbf D}{\partial B}\frac{\partial\mathbf h}{\partial m}\Big]",
    how=r"PySCF's RMB/GIAO four-component response on CATRINA's DHF state (CATRINA checks that PySCF's Fock operator is diagonal in its spinors first).",
    pros=r"Shielding with spin--orbit and scalar relativity to all orders.",
    limits=r"Closed shells, Dirac--Coulomb only."),
"Four-component DKS NMR shielding (London orbitals, RMB, XC basis terms, multicollinear kernel)": dict(
    eq=r"\mathbf h^{(B)}_{\mathrm{xc}} = \Big\langle\frac{\partial\chi}{\partial B}\Big|v_{\mathrm{xc}}\Big|\chi\Big\rangle + \mathrm{h.c.},\qquad \mathbf v^{(1)}_{\mathrm{xc}} = \int f_{\mathrm{xc}}^{\mathrm{mcol}}[\rho,\mathbf m]\,\delta\mathbf m\ (\text{multicollinear kernel})",
    how=r"CATRINA builds the exchange--correlation basis-derivative terms on the grid (London phase and RMB parts, checked against analytic integrals to 1e-10), adds them to PySCF's one-electron and Coulomb/exchange parts, and solves the response with mcfun's multicollinear kernel.",
    pros=r"DFT-quality relativistic shieldings of heavy-element compounds.",
    limits=r"Closed shells; no range-separated hybrids; no independent 4c DKS program compared."),
"Two-component (X2C-1e) NMR shielding by finite fields with field-dependent decoupling": dict(
    eq=r"\sigma_{K,uv} \approx \frac{E(h_u,k_v) - E(h_u,-k_v) - E(-h_u,k_v) + E(-h_u,-k_v)}{4h_uk_v},\quad \mathbf h^{\mathrm{X2C}}(\mathbf B,\mathbf m) \text{ decoupled at every field}",
    how=r"The magnetically balanced Dirac matrix at finite field and nuclear moment, exact decoupling at each point, self-consistent 2c energy, mixed central differences with Richardson extrapolation (moment step 100 times smaller than the field step).",
    pros=r"Spin--orbit NMR at two-component cost; independent check of the 4c code.",
    limits=r"X2C-1e (no 2e spin--orbit picture change); common gauge at the nucleus (no GIAO)."),
"EPR g tensor (four-component Kramers doublets)": dict(
    eq=r"\mathbf G = \mathbf g\mathbf g^{\mathsf T},\qquad G_{uv} = \frac{2}{\mu_B^2}\sum_{a,b\in\{\Psi,\bar\Psi\}}\langle a|\hat\mu_u|b\rangle\langle b|\hat\mu_v|a\rangle,\quad \hat{\boldsymbol\mu} = -\partial\hat h/\partial\mathbf B",
    how=r"Matrix elements of the magnetic-moment operator over the Kramers pair of the 4c (or 2c) open-shell state, the g tensor from $G = gg^{\mathsf T}$.",
    pros=r"g shifts of heavy-element radicals to all orders in spin--orbit.",
    limits=r"One unpaired electron (Kramers doublets)."),
"EPR hyperfine A tensor (four-component)": dict(
    eq=r"A_{uv} = \frac{1}{\langle S_v\rangle}\langle\Psi|c\,\boldsymbol\alpha\cdot\frac{\mathbf m_{K}\times\mathbf r_K}{r_K^3}|\Psi\rangle\Big|_u\quad(\text{4c: contact and dipolar together})",
    how=r"The 4c hyperfine operator over the Kramers pair.",
    pros=r"Relativistic hyperfine constants without separating FC and SD.",
    limits=r"Spin polarization of the core needs an unrestricted or correlated reference."),
"Zero-field splitting (spin-spin part)": dict(
    eq=r"D^{\mathrm{SS}}_{uv} = \frac{g_e^2\alpha^2}{4S(2S-1)}\sum_{i\ne j}\Big\langle\frac{r_{ij}^2\delta_{uv} - 3r_{ij,u}r_{ij,v}}{r_{ij}^5}(2s_{iz}s_{jz} - s_{ix}s_{jx} - s_{iy}s_{jy})\Big\rangle",
    how=r"Spin--spin dipolar ZFS tensor from the UHF/UKS spin density (PySCF).",
    pros=r"The dominant ZFS of organic triplets.",
    limits=r"Spin--orbit part not used (broken in PySCF 2.15)."),
"Moessbauer: quadrupole splitting (EFG)": dict(
    eq=r"\Delta E_Q = \frac{eQV_{zz}}{2}\sqrt{1 + \eta^2/3},\qquad \eta = \frac{V_{xx}-V_{yy}}{V_{zz}}",
    how=r"EFG tensor at the nucleus (all Hamiltonians, picture-change corrected), diagonalized.",
    pros=r"Interpretation of 57Fe and 119Sn spectra.",
    limits=r"Isomer shift (contact density) not implemented."),
"Electronic circular dichroism (rotatory strengths, length and velocity forms)": dict(
    eq=r"R_{0n} = \mathrm{Im}\big[\langle 0|\boldsymbol\mu|n\rangle\cdot\langle n|\hat{\mathbf m}|0\rangle\big],\qquad R^{\mathrm{vel}}_{0n} = -\frac{1}{\omega_n}\mathrm{Re}\big[\langle 0|\nabla|n\rangle\cdot\langle n|\hat{\mathbf L}|0\rangle\big]/2",
    how=r"TDDFT transition moments (PySCF) in length and velocity gauges.",
    pros=r"Absolute configuration of chiral molecules.",
    limits=r"Length form is origin dependent in finite bases (compare with velocity)."),
"XPS core binding energies (Delta-SCF/MOM, CVS-ADC(2))": dict(
    eq=r"\mathrm{BE} = E^{N-1}_{\text{core hole}} - E^N\ \ (\Delta\mathrm{SCF}),\qquad \text{or the CVS-ADC(2) ionization poles}",
    how=r"MOM-constrained core-hole SCF or CVS-ADC(2) (PySCF).",
    pros=r"Chemical shifts of core levels.",
    limits=r"Relativistic shifts need a relativistic Hamiltonian for heavy elements."),
"XAS (CVS-TDA/TDDFT) and XES (core-hole ground-state-orbital model)": dict(
    eq=r"\text{CVS: } \mathbf A\mathbf X = \omega\mathbf X \text{ with } i \in \{\text{core}\},\qquad \text{XES: } \omega = \varepsilon_{\mathrm{core}} - \varepsilon_v \text{ in the core-hole state}",
    how=r"Core-valence-separated TDA/TDDFT (own implementation), Delta-SCF edge alignment, XES by the ground-state-orbital model.",
    pros=r"K-edge spectra at the cost of a few roots.",
    limits=r"Orbital relaxation only approximate; no L-edge spin--orbit splitting without 2c."),
"PES: ionization energies (EOM-IP, delta-SCF)": dict(
    eq=r"\mathrm{IE}_k = E^{N-1}_k - E^N_0\quad(\text{EOM-IP-CCSD poles or }\Delta\mathrm{SCF})",
    how=r"EOM-IP-CCSD or Delta-SCF on any Hamiltonian.",
    pros=r"Valence photoelectron spectra with correlation.",
    limits=r"Satellites poorly described."),
"Rotational constants": dict(
    eq=r"B = \frac{h}{8\pi^2 c\,I},\qquad \mathbf I = \sum_A M_A(R_A^2\mathbf 1 - \mathbf R_A\mathbf R_A^{\mathsf T})\ (\text{isotopic masses})",
    how=r"Principal moments of inertia of the optimized geometry with isotopic masses.",
    pros=r"Direct comparison with microwave spectroscopy (equilibrium constants).",
    limits=r"Vibrational averaging not included."),
"Magnetically induced current density (GIAO), plane integrals, 2D/3D maps": dict(
    eq=r"\mathbf J^{B_\tau}(\mathbf r) = \frac{\partial\mathbf j(\mathbf r)}{\partial B_\tau},\quad \mathbf j = \tfrac{i}{2}\sum_i(\psi_i^*\nabla\psi_i - \psi_i\nabla\psi_i^*) - \mathbf A\rho,\qquad I = \int_S\mathbf J\cdot d\mathbf S",
    how=r"GIAO first-order orbitals, current on planes and cubes, ring currents by integration through a half-plane, streamline films.",
    pros=r"Aromaticity and ring currents visualized and quantified.",
    limits=r"Static field; closed shells and UHF."),
"Current density of open shells (UHF) and its spin part": dict(
    eq=r"\mathbf J = \mathbf J^\alpha + \mathbf J^\beta,\qquad \mathbf J^{\mathrm{spin}} = \mathbf J^\alpha - \mathbf J^\beta",
    how=r"UHF GIAO response of both spins.",
    pros=r"Currents of radicals.",
    limits=r"Separate spin-current maps not yet drawn."),
"Scalar-relativistic current density (sfX2C, DKH)": dict(
    eq=r"\mathbf J^{\mathrm{sf}} \text{ from scalar-relativistic orbitals with the nonrelativistic current operator}",
    how=r"Scalar-relativistic orbitals and the London term of the scalar-relativistic one-electron operator.",
    pros=r"Scalar relativistic contraction of currents of heavy molecules.",
    limits=r"No picture change of the magnetic operators, no spin--orbit (use the 4c current)."),
"Four-component induced current density (RMB, London spinors, spin-orbit to all orders)": dict(
    eq=r"\mathbf j(\mathbf r) = c\,\psi^\dagger\boldsymbol\alpha\psi = 2c\,\mathrm{Re}\big(\psi^{L\dagger}\boldsymbol\sigma\psi^S\big),\qquad \sigma_{K} = \alpha^2\int\frac{(\mathbf r - \mathbf R_K)\times\mathbf J(\mathbf r)}{|\mathbf r - \mathbf R_K|^3}d\mathbf r",
    how=r"First-order RMB/GIAO spinors of the 4c DHF or DKS response; the field-independent current operator applied to them; Biot--Savart reproduces the shielding.",
    pros=r"Currents with spin--orbit coupling to all orders (heavy-element aromaticity).",
    limits=r"Closed shells, Dirac--Coulomb; Gaunt/Breit NMR is refused: the common-gauge RKB correction is verified by finite fields but not basis-converged, and the RMB/GIAO Gaunt terms are not implemented (Section~\ref{sec:twelfthround})."),
"Four-component NMR shielding with the Gaunt interaction (native UKB Dirac-Hartree-Fock, atoms)": dict(
    eq=r"""\sigma_{kl}=\frac{\partial\langle h_{B,k}\rangle}{\partial m_l},\quad
h_B=\tfrac c2\,\mathbf B\cdot\langle g|(\mathbf r-\mathbf O)\times\boldsymbol\sigma|h\rangle,\quad
h_m=\tfrac1c\,\mathbf m\cdot\Big\langle g\Big|\frac{(\mathbf r-\mathbf R)\times\boldsymbol\sigma}{|\mathbf r-\mathbf R|^3}\Big|h\Big\rangle,\quad
V^{\rm G}=-\sum_k\frac{\alpha_k(1)\alpha_k(2)}{r_{12}}""",
    how=r"""A Dirac--Hartree--Fock written in CATRINA in a scalar Gaussian basis: large functions $g$, small functions
$h$ = Cartesian shells $l\pm1$ of every primitive (unrestricted kinetic balance), so that every integral, the Gaunt
$(LS|LS)$ ones included, is an ordinary scalar libcint integral combined with Pauli matrices; Kramers-unrestricted
complex SCF with DIIS; the shielding by finite nuclear moments (Hellmann--Feynman in the field, since the basis does
not depend on it).""",
    pros="The Gaunt term enters the SCF and the response self-consistently; the small basis contains the magnetic balance, so the Gaunt correction converges with the basis (Ne: +0.134, +0.147 ppm), unlike common-gauge RKB.",
    limits="Common gauge origin at the nucleus (exact for atoms only); full SS|SS integrals in memory (small systems); no Breit retardation term."),
}
