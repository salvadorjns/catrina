"""Compendium notes: environment, properties, machine learning / quantum computing, data and certification."""
NOTES = {
"C-PCM, COSMO, IEF-PCM, SS(V)PE": dict(
    eq=r"\mathbf K\mathbf q = -\mathbf R\mathbf V_{\mathrm{solute}},\quad \text{C-PCM/COSMO: } \mathbf K = f(\varepsilon)^{-1}\mathbf S,\ f = \frac{\varepsilon - 1}{\varepsilon + x},\qquad \text{IEF-PCM: } \mathbf K = \mathbf S - \tfrac{f_\varepsilon}{2\pi}\mathbf D\mathbf A\mathbf S",
    how="Apparent surface charges on a tessellated molecular cavity (switching Gaussians), solved at every SCF iteration and added to the Fock operator.",
    pros="Bulk electrostatic solvation at almost no cost.",
    limits="No specific solute--solvent interactions; cavity-radius dependence."),
"SMD solvation free energies": dict(
    eq=r"\Delta G_{\mathrm{solv}} = \Delta G_{\mathrm{ENP}} + G_{\mathrm{CDS}},\quad G_{\mathrm{CDS}} = \sum_k\sigma_k A_k(\mathbf R, R_Z + r_s)",
    how="SMD electrostatics (IEF-PCM with SMD radii) plus the cavity--dispersion--solvent-structure term, through PySCF's solvent module.",
    pros="Solvation free energies within about 1 kcal/mol for neutral solutes (benchmarked, E4).",
    limits="Parametrized for specific functionals and solvent descriptors."),
"COSMO-RS family: COSMO-SAC 2002 and COSMO-SAC-dsp activity coefficients": dict(
    eq=r"\ln\Gamma_s(\sigma_m) = -\ln\Big[\sum_n p_s(\sigma_n)\Gamma_s(\sigma_n)\exp\Big(\frac{-\Delta W(\sigma_m,\sigma_n)}{RT}\Big)\Big],\quad \ln\gamma_i = n_i\sum_m p_i(\sigma_m)[\ln\Gamma_S - \ln\Gamma_i] + \ln\gamma^{\mathrm{SG}}_i + \ln\gamma^{\mathrm{dsp}}_i",
    how="Sigma profiles from COSMO surface charges, the segment activity equations solved self-consistently, Staverman--Guggenheim and dispersion terms.",
    pros="Activity coefficients and phase equilibria of mixtures from first principles (E4 against NIST).",
    limits="Parametrized model."),
"Electrostatic embedding (point charges, QM/MM without the MM part)": dict(
    eq=r"\hat h \to \hat h - \sum_K\frac{q_K}{|\mathbf r - \mathbf R_K|},\qquad E \mathrel{+}= \sum_{A,K}\frac{Z_Aq_K}{R_{AK}}",
    how="External point charges added to the one-electron operator of any Hamiltonian (also 4c).",
    pros="Environment polarization of the wave function.",
    limits="No repulsion or dispersion from the charges."),
"ONIOM2 with hydrogen link atoms (any two PySCF levels)": dict(
    eq=r"E^{\mathrm{ONIOM}} = E^{\mathrm{high}}(\mathrm{model}) + E^{\mathrm{low}}(\mathrm{real}) - E^{\mathrm{low}}(\mathrm{model}),\quad \mathbf R_{\mathrm{H}} = \mathbf R_{\mathrm{QM}} + g(\mathbf R_{\mathrm{MM}} - \mathbf R_{\mathrm{QM}})",
    how="Subtractive two-layer scheme with hydrogen link atoms placed by the g factor.",
    pros="High-level chemistry of an active site inside a large molecule.",
    limits="Mechanical embedding only; boundary choice."),
"QM/MM electrostatic embedding in TIP3P water": dict(
    eq=r"E = E_{\mathrm{QM}}[\rho; q_{\mathrm{MM}}] + E_{\mathrm{MM}} + E_{\mathrm{LJ}}^{\mathrm{QM/MM}},\qquad \mathbf F_{\mathrm{MM}} = -\nabla_{\mathrm{MM}}E\ (\text{analytic in the charges})",
    how="QM region polarized by TIP3P charges, Lennard-Jones QM--MM terms, analytic gradients for dynamics.",
    pros="Solutes in explicit water at QM quality.",
    limits="Nonpolarizable water; TIP3P only."),
"Frozen-density embedding": dict(
    eq=r"v_{\mathrm{emb}}(\mathbf r) = v_{\mathrm{nuc}}^B + \int\frac{\rho_B(\mathbf r')}{|\mathbf r - \mathbf r'|} + \frac{\delta E_{\mathrm{xc}}[\rho_A + \rho_B]}{\delta\rho_A} - \frac{\delta E_{\mathrm{xc}}[\rho_A]}{\delta\rho_A} + \frac{\delta T_s^{\mathrm{nad}}}{\delta\rho_A}",
    how="The density of subsystem B frozen; subsystem A solved in the embedding potential with a kinetic-energy functional for the nonadditive part.",
    pros="Local properties in large environments.",
    limits="Approximate nonadditive kinetic energy."),
"Density matrix embedding theory (one-shot, FCI impurity solver, chemical-potential fit)": dict(
    eq=r"\text{bath} = \text{SVD of } \mathbf D_{\mathrm{frag,env}},\quad \hat H_{\mathrm{imp}} = \hat H_{\mathrm{frag+bath}} - \mu\hat N_{\mathrm{frag}},\quad \sum_x N_x(\mu) = N",
    how="See the DMET correlation entry (same implementation).",
    pros="Local strong correlation with exact limits.",
    limits="Fragment size."),
"Uniform electric field (all Hamiltonians, before decoupling)": dict(
    eq=r"\hat h(\mathbf F) = \hat h + \mathbf F\cdot\mathbf r\quad(\text{added to the Dirac matrix before X2C/DKH decoupling})",
    how="The field enters the one-electron operator of every Hamiltonian; for X2C/DKH before the decoupling so that the picture change is consistent.",
    pros="Finite-field properties for any method and Hamiltonian.",
    limits="Large fields lead to ionization (field-induced continuum)."),
"Dipole moment (finite field, all Hamiltonians)": dict(
    eq=r"\mu_u = -\frac{\partial E}{\partial F_u} \approx -\frac{E(F_u) - E(-F_u)}{2F_u},\qquad \mu^{\mathrm{SCF}} = -\mathrm{Tr}[\mathbf D\mathbf r] + \sum_A Z_A\mathbf R_A",
    how="Expectation value for SCF densities, finite-field derivative for correlated methods without relaxed densities.",
    pros="Relaxed dipoles for every method.",
    limits="Finite-field step error (Richardson extrapolation available)."),
"Static polarizability (analytic and finite field)": dict(
    eq=r"\alpha_{uv} = -\frac{\partial^2E}{\partial F_u\partial F_v} = 2\sum_{ia}\mu_{u,ia}X_{v,ia}\ \ (\text{CPHF/CPKS})",
    how="Coupled-perturbed SCF (PySCF) or finite differences for correlated methods.",
    pros="Response properties at any level.",
    limits="Diffuse functions are needed."),
"Static first hyperpolarizability beta": dict(
    eq=r"\beta_{uvw} = -\frac{\partial^3E}{\partial F_u\partial F_v\partial F_w}",
    how="Analytic CPHF (PySCF) cross-checked by finite differences of the dipole.",
    pros="Nonlinear optics.",
    limits="Static limit; strong basis dependence."),
"Molecular electron-phonon couplings": dict(
    eq=r"g_{pq}^\nu = \Big\langle\phi_p\Big|\frac{\partial\hat F}{\partial Q_\nu}\Big|\phi_q\Big\rangle\sqrt{\frac{\hbar}{2\omega_\nu}}",
    how="PySCF's electron--phonon module (analytic derivative of the Fock matrix along normal modes).",
    pros="Vibronic couplings for transport and spectroscopy.",
    limits="Needs a converged minimum."),
"Electric field gradients (NR, X2C, 4c)": dict(
    eq=r"V_{uv}(\mathbf R_K) = \sum_{A\ne K}Z_A\frac{3R_{AK,u}R_{AK,v} - R_{AK}^2\delta_{uv}}{R_{AK}^5} - \int\rho(\mathbf r)\frac{3r_{K,u}r_{K,v} - r_K^2\delta_{uv}}{r_K^5}",
    how="EFG integrals in the native layout of each Hamiltonian; X2C with the picture-change-transformed operator.",
    pros="Quadrupole couplings (NQR, Moessbauer) including relativistic effects.",
    limits="Core polarization requires flexible core basis functions."),
"Magnetizability (GIAO)": dict(
    eq=r"\xi_{uv} = -\frac{\partial^2E}{\partial B_u\partial B_v}",
    how="PySCF properties with London orbitals; common-origin results checked against a finite complex field.",
    pros="Magnetic susceptibility and aromaticity criteria.",
    limits="Nonrelativistic."),
"Orbital-relaxed correlated properties (MP2, CCSD)": dict(
    eq=r"\langle\hat O\rangle = \mathrm{Tr}[\mathbf D^{\mathrm{rel}}\mathbf O],\quad \mathbf D^{\mathrm{rel}} = \mathbf D^{\mathrm{unrel}} + \mathbf z\ \ (\text{Z-vector of the orbital response})",
    how="Relaxed one-particle densities from the Z-vector (Lagrangian) equations, checked against finite fields.",
    pros="Correlated dipoles, EFGs and QTAIM of correlated densities.",
    limits="Implemented for MP2 and CCSD."),
"Geometry optimization (any level)": dict(
    eq=r"\mathbf q_{k+1} = \mathbf q_k - \mathbf H_k^{-1}\mathbf g_k\ \ (\text{RFO step, BFGS update, redundant internals})",
    how="Analytic or numerical gradients of any method and Hamiltonian; rational-function steps in redundant internal coordinates; frozen atoms on request.",
    pros="Minima at every level, including 4c and correlated relativistic levels.",
    limits="Numerical gradients are expensive for large molecules."),
"Thermochemistry (ZPE, H, S, G; RRHO)": dict(
    eq=r"G = E_{\mathrm{el}} + \mathrm{ZPE} + \Delta H(T) - TS,\quad S_{\mathrm{vib}} = R\sum_k\Big[\frac{x_k}{e^{x_k} - 1} - \ln(1 - e^{-x_k})\Big],\ x_k = \frac{h\nu_k}{k_BT}",
    how="Rigid-rotor harmonic-oscillator partition functions from the frequencies, symmetry numbers and isotopic masses.",
    pros="Free energies and equilibrium constants from one frequency calculation.",
    limits="Harmonic; low modes may need quasi-RRHO treatment."),
"Equilibrium constants K_p, K_c from thermochemistry": dict(
    eq=r"K_p = \exp\Big(-\frac{\Delta G^\circ}{RT}\Big),\qquad K_c = K_p\Big(\frac{c^\circ RT}{p^\circ}\Big)^{-\Delta n}",
    how="From the thermochemistry of reactants and products.",
    pros="Direct link between energies and equilibria.",
    limits="Inherits the RRHO approximations."),
"Natural orbitals and occupations": dict(
    eq=r"\boldsymbol\gamma\mathbf U = \mathbf U\mathbf n,\qquad \gamma_{pq} = \langle\Psi|a_p^\dagger a_q|\Psi\rangle",
    how="Diagonalization of correlated one-particle densities (spin-free or spinor).",
    pros="Active-space selection and diagnostics of static correlation.",
    limits="Unrelaxed densities differ from relaxed ones."),
"Gaussian-process potential-energy surfaces (Matern-5/2 ARD, analytic forces)": dict(
    eq=r"E(\mathbf x) = \mathbf k(\mathbf x)^{\mathsf T}(\mathbf K + \sigma_n^2\mathbf 1)^{-1}\mathbf y,\quad k(r) = \sigma^2\Big(1 + \sqrt5r + \tfrac53r^2\Big)e^{-\sqrt5r},\ r^2 = \sum_d\frac{(x_d - x'_d)^2}{\ell_d^2}",
    how="Gaussian-process regression in internal coordinates with Matern-5/2 automatic-relevance kernels, hyperparameters by marginal likelihood, analytic forces of the posterior mean.",
    pros="Surfaces from tens of ab initio points with an uncertainty estimate.",
    limits="One molecule's surface; scaling with the number of points."),
"Active learning and uncertainty quantification of GP surfaces": dict(
    eq=r"\mathbf x_{\mathrm{next}} = \arg\max_{\mathbf x}\sigma(\mathbf x),\quad \sigma^2(\mathbf x) = k(\mathbf x,\mathbf x) - \mathbf k^{\mathsf T}(\mathbf K + \sigma_n^2)^{-1}\mathbf k",
    how="Largest-variance sampling, calibrated error bars checked on held-out points.",
    pros="Fewer ab initio points for the same accuracy.",
    limits="The variance is a model estimate."),
"Quantum computing: Jordan-Wigner qubit Hamiltonian, Pauli strings, VQE-UCCSD, phase estimation (exact state-vector simulation)": dict(
    eq=r"a_p^\dagger = \Big(\prod_{q<p}Z_q\Big)\frac{X_p - iY_p}{2},\quad E_{\mathrm{VQE}} = \min_\theta\langle 0|U^\dagger(\theta)\hat H U(\theta)|0\rangle,\ U = e^{\hat T - \hat T^\dagger}",
    how="Jordan--Wigner mapping of CATRINA's Hamiltonians, exact state-vector simulation of VQE-UCCSD and phase estimation.",
    pros="Reference results for quantum algorithms on small molecules.",
    limits="Classical simulation only (no hardware)."),
"Wave-function files: Molden, WFX/WFN, cube, CATRINA checkpoints": dict(
    eq=r"\text{orbitals } \{C_{\mu i}, \varepsilon_i, n_i\} + \text{basis} \to \text{file};\ \ \text{4c: large and small components written as separate primitives (WFX)}",
    how="Writers and readers of each format; the 4c WFX layout carries both components so that other QTAIM programs read the relativistic density.",
    pros="Exchange of wave functions with AIMAll, Multiwfn and other programs.",
    limits="Formats without spinor support lose spin--orbit information."),
"Readers of ORCA .gbw and other programs' files": dict(
    eq=r"\text{file} \to \{\text{geometry, basis, orbitals, occupations}\} \to \text{CATRINA's internal wave function}",
    how="Own .gbw reader, Gaussian fchk, Molden, WFX, and IOData/cclib for outputs of GAMESS, Firefly, Psi4, Q-Chem, NWChem, Molpro, Turbomole, Dalton, Molcas; each is normalized to one internal representation.",
    pros="CATRINA analyses results of other programs (QTAIM of an ORCA or Gaussian calculation).",
    limits="What is recovered depends on the file (some give only geometry and energy)."),
"QCSchema output (AtomicResult of catrina-scf results)": dict(
    eq=r"\{\text{molecule, model, driver, return\_result, properties, provenance}\}\ \text{(MolSSI schema)}",
    how="catrina-scf results written as QCSchema AtomicResult and validated with qcelemental.",
    pros="Machine-readable results for workflow tools.",
    limits="Output only (input to come)."),
"TREXIO export of any wave function CATRINA reads": dict(
    eq=r"\text{TREXIO groups: nucleus, basis, ao, mo, electron (HDF5 or text back end)}",
    how="pyscf.tools.trexio writer; the SCF energy is rebuilt from the file alone as a check.",
    pros="Interchange with QMC codes (QMCPACK, CHAMP) and Quantum Package.",
    limits="Export only."),
"Per-result certificate (what was checked and what was not)": dict(
    eq=r"\text{checks: } |\Delta E_{\mathrm{SCF}}|,\ \|[\mathbf F,\mathbf D]\|,\ N_{\mathrm{grid}} - N,\ \textstyle\sum_A L(A),\ \ldots \to \text{PASS / NOT VALIDATED}",
    how="The Amoxtli summary at the end of every log and in the HTML report lists every check of that run and every one not done.",
    pros="Each result says how far it can be trusted.",
    limits="Partial: not every method reports every check."),
"Memory guard and admission: orderly stop instead of a crash, suggested memory, forced runs": dict(
    eq=r"\text{stop if } \mathrm{RSS}_{\mathrm{tree}} > M_{\mathrm{budget}} \text{ or } M_{\mathrm{free}} < \max(200\,\mathrm{MB}, 0.03\,M_{\mathrm{total}}),\qquad M_{\mathrm{suggested}} = \lceil 1.25\,M_{\mathrm{need}} + 600\,\mathrm{MB}\rceil_{\mathrm{GB}}",
    how=r"A watchdog thread in every command-line program samples the resident memory of the process and its children every 0.5 s; past the budget (--memory, the scheduler grant or 85 \% of the free memory) or the machine floor it terminates the largest child, interrupts the program and writes a diagnostic; stages with a memory estimate stop before they start, with the suggestion, unless forced.",
    pros="A calculation never takes a small machine down; the user learns how much memory to ask for.",
    limits="Forced runs can still fail to allocate (then exit 75 with the size needed); a C library that ignores failed allocations cannot be protected by a hard limit, which is therefore off by default."),
"Reproducible validation of the atlas on an installation (catrina-validate: report per entry)": dict(
    eq=r"\text{verdict}(x) = f(\text{route parses}, \text{tests ran}, \text{E2 identities}, \text{E3 references})\quad\forall\,x\in\text{atlas}",
    how="The installers ship the test suite; catrina-validate runs the tests of every atlas entry on the installed copy and writes a report per entry.",
    pros="Any user can reproduce the evidence on their own machine.",
    limits="Slow tests run only with --full."),
"Input cards in three spellings: ORCA-style keywords, CATRINA keywords (%options), YAML/JSON": dict(
    eq=r"\text{card} \to \text{steps} \to \text{commands of catrina-scf / catrina-engine (identical for the three spellings)}",
    how="One parser per spelling, one resolver, a converter between them, and the card editor of the interface.",
    pros="ORCA users start without learning new syntax; YAML for workflows.",
    limits="Not every ORCA keyword exists in CATRINA (unknown ones are reported with suggestions)."),
"Exact one-electron Dirac and QED references": dict(
    eq=r"E_{n\kappa} = c^2\Big[1 + \frac{(Z/c)^2}{(n - |\kappa| + \sqrt{\kappa^2 - (Z/c)^2})^2}\Big]^{-1/2} - c^2\quad(\text{point nucleus})",
    how="Analytic Dirac energies and radial solutions (also finite nucleus by radial integration) used as references by the tests.",
    pros="Exact anchors for the relativistic code.",
    limits="One-electron systems."),
"Platform check: atlas, self-test, validation, environment and a scheduler round trip in one archive": dict(
    eq=r"\text{zip} = \{\text{atlas verify}, \text{self-test}, \text{validation report}, \text{environment}, \text{scheduler test}\}",
    how=r"\texttt{catrina-platform-check} runs everything on the machine and packs it for the developers.",
    pros="One command to certify a new platform (Windows, clusters, GPU).",
    limits="Has to be run by the user on each platform."),
"Distributed-memory (MPI) SCF of one molecule over several nodes (RHF/UHF/RKS/UKS)": dict(
    eq=r"\mathbf J + \mathbf K = \sum_{\mathrm{rank}}(\mathbf J + \mathbf K)_{\mathrm{rank}}\quad(\text{shell quartets distributed over MPI ranks})",
    how="mpi4pyscf (GPL, fetched by the user) under mpirun.",
    pros="SCF of molecules too large for one node.",
    limits="SCF only; correlated methods stay on one node."),
"Benchmark sets from ACCDB (GMTKN55, W4-11/W4-17, MGCDB84, Minnesota): fetch, run, statistics": dict(
    eq=r"\mathrm{MD} = \frac1n\sum(E_i - E_i^{\mathrm{ref}}),\quad \mathrm{MAD} = \frac1n\sum|E_i - E_i^{\mathrm{ref}}|,\quad \mathrm{WTMAD\text{-}2} = \frac{1}{\sum N_j}\sum_j N_j\frac{56.84}{\overline{|\Delta E|}_j}\mathrm{MAD}_j",
    how="ACCDB fetched by the user (GPL), every reaction run with the chosen method, statistics against the reference values.",
    pros="Method assessment against standard databases.",
    limits="Full GMTKN55 campaigns have not been run here."),
"IQA/QTAIM of one molecule distributed over MPI ranks (mpirun catrina-scf --iqa)": dict(
    eq=r"""M^{AB}=\sum_g w_A(g)\,W_g\sum_{rs}Y_{rs}(g)\,u^{B}_{rs}(g),\quad
Y_{rs}=\sum_{pq}\phi_p\phi_q\,\Gamma_{pq,rs},\quad \nabla^2u^B_{rs}=-4\pi\,w_B\,\phi_r\phi_s""",
    how=r"""Every rank repeats the SCF and the grid; the gradient paths of the grid points are traced in contiguous
slices and the basin labels gathered; the multicentre Poisson solves are split by basin (classical part) and by
blocks of orbital pairs (exchange and 2-RDM parts); the partial matrices are summed with Allreduce. Only rank 0
writes. The pair blocks also bound the memory of a single process.""",
    pros="The same tables as the serial run (bit for bit for two ranks) with the work of the expensive IQA steps divided between processes on several nodes; mpi4py is BSD-licensed.",
    limits="The SCF is not distributed (catrina-mpi does that through the GPL mpi4pyscf); the ray-based QTAIM of catrina-engine and the four-component IQA are not distributed."),
}
