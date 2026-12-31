"""Compendium notes: dynamics, reactions, kinetics and tunnelling."""
NOTES = {
"Born-Oppenheimer MD (velocity Verlet), Bussi and Berendsen thermostats": dict(
    eq=r"\mathbf R(t+\Delta t) = \mathbf R + \mathbf v\Delta t + \frac{\mathbf F}{2M}\Delta t^2,\quad \mathbf v(t+\Delta t) = \mathbf v + \frac{\mathbf F(t) + \mathbf F(t+\Delta t)}{2M}\Delta t,\quad \mathbf F = -\nabla E_{\mathrm{el}}",
    how="Velocity Verlet on the forces of any electronic-structure level; Bussi's stochastic velocity rescaling (canonical) or Berendsen's weak coupling.",
    pros="Finite-temperature dynamics on ab initio surfaces.",
    limits="Classical nuclei; cost of one gradient per step."),
"Fewest-switches surface hopping and Ehrenfest dynamics (two-state models), exact wave packets": dict(
    eq=r"i\dot c_k = \sum_j\big(V_{kj} - i\dot{\mathbf R}\cdot\mathbf d_{kj}\big)c_j,\quad g_{k\to j} = \max\Big(0, \frac{-2\,\mathrm{Re}(c_k^*c_j\dot{\mathbf R}\cdot\mathbf d_{kj})\Delta t}{|c_k|^2}\Big)",
    how="Tully's FSSH with momentum rescaling, Ehrenfest mean-field dynamics, and exact split-operator wave packets on the same models as reference.",
    pros="Nonadiabatic population transfer with a built-in exact check.",
    limits="Model potentials in this entry; overcoherence of FSSH without decoherence corrections."),
"Nonadiabatic dynamics on ab initio curves (FCI + finite-difference-overlap couplings, diatomics)": dict(
    eq=r"d_{12}(R) \approx \frac{\langle\Psi_1(R)|\Psi_2(R+\delta)\rangle - \langle\Psi_1(R)|\Psi_2(R-\delta)\rangle}{2\delta}",
    how="FCI states along the bond, couplings from overlaps of neighbouring CI vectors, FSSH/Ehrenfest and exact wave packets on the resulting diabatic matrix.",
    pros="Ab initio nonadiabatic dynamics with an exact quantum reference.",
    limits="Diatomics (one coordinate)."),
"Multidimensional surface hopping (any dimension; EDC decoherence); on-the-fly SA-CASSCF couplings": dict(
    eq=r"c_k \to c_k\exp\Big[-\frac{\Delta t}{\tau_{kj}}\Big],\quad \tau_{kj} = \frac{\hbar}{|E_k - E_j|}\Big(1 + \frac{C}{E_{\mathrm{kin}}}\Big)\quad(\text{energy-based decoherence})",
    how="FSSH in any number of dimensions with the energy-based decoherence correction; SA-CASSCF energies, gradients and overlap couplings computed on the fly.",
    pros="Photochemistry through conical intersections.",
    limits="Independent trajectories; SA-CASSCF quality of the surfaces."),
"Path-integral MD (PILE thermostat, normal modes), centroid-virial kinetic energy": dict(
    eq=r"H_n = \sum_{k=1}^n\Big[\frac{p_k^2}{2m} + \frac12m\omega_n^2(q_k - q_{k+1})^2 + V(q_k)\Big],\ \omega_n = \frac{n}{\beta\hbar},\quad \langle T\rangle_{\mathrm{cv}} = \frac{1}{2\beta} + \Big\langle\frac{1}{2n}\sum_k(q_k - \bar q)V'(q_k)\Big\rangle",
    how="Ring-polymer MD in normal-mode coordinates with the PILE Langevin thermostat; centroid-virial estimator.",
    pros="Quantum statistics of nuclei (zero point, tunnelling in equilibrium).",
    limits="Static properties only (dynamics need RPMD/CMD)."),
"Reactivity along the reaction path: reaction force, reaction electronic flux, reaction works, profiles of mu, eta, omega, charges and Fukui functions": dict(
    eq=r"F(\xi) = -\frac{dE}{d\xi},\quad J(\xi) = -\frac{d\mu}{d\xi},\quad W_1 = -\int_{\xi_R}^{\xi_1}F\,d\xi,\ W_2 = -\int_{\xi_1}^{0}F\,d\xi",
    how="Properties computed at every IRC point and differentiated numerically along the path.",
    pros="Partitions a barrier into structural and electronic stages.",
    limits="Depends on the quality of the IRC."),
"Real-time TDHF/TDDFT (fixed nuclei): kick spectra, laser pulses, time-dependent charges, populations and frontier descriptors": dict(
    eq=r"i\frac{d\mathbf P'}{dt} = [\mathbf F'(t), \mathbf P'],\quad \mathbf P'(t+\Delta t) = e^{-i\mathbf F'\Delta t}\mathbf P'(t)e^{i\mathbf F'\Delta t}\ (\text{midpoint}),\quad \sigma(\omega) \propto \omega\,\mathrm{Im}\,\alpha(\omega)",
    how="Orthonormal-basis density propagation with the modified midpoint unitary scheme, delta kicks or laser fields, Fourier analysis of the dipole.",
    pros="Whole spectra and strong-field response in one run.",
    limits="Adiabatic functionals; fixed nuclei."),
"Classical MD of rigid TIP3P water (RATTLE, NVE / stochastic velocity rescaling), g_OO(r)": dict(
    eq=r"E = \sum_{i<j}\Big[\frac{q_iq_j}{r_{ij}} + 4\epsilon\Big(\frac{\sigma^{12}}{r_{OO}^{12}} - \frac{\sigma^6}{r_{OO}^6}\Big)\Big],\quad \text{RATTLE: } |\mathbf r_{ij}| = d_{ij},\ \mathbf v_{ij}\cdot\mathbf r_{ij} = 0",
    how="Own rigid-water MD with RATTLE constraints, periodic box, radial distribution function.",
    pros="Solvent environments for QM/MM and a verified MD core.",
    limits="TIP3P only."),
"General force fields for organic molecules (MMFF94/94s, UFF) and their MD": dict(
    eq=r"E = \sum E_{\mathrm{bond}} + E_{\mathrm{angle}} + E_{\mathrm{tors}} + E_{\mathrm{vdW}} + E_{\mathrm{elec}}",
    how="RDKit's MMFF94/UFF energies and gradients, CATRINA's integrator.",
    pros="Fast conformer searches and pre-equilibration.",
    limits="Force-field quality; no reactive chemistry."),
"Transition-state search (P-RFO, Bofill)": dict(
    eq=r"\Delta\mathbf q = -\sum_k\frac{F_k}{b_k - \lambda_k}\mathbf V_k,\ \ \lambda \text{ maximized along one mode, minimized along the others};\quad \mathbf H \leftarrow \text{Bofill update}",
    how="Partitioned rational-function optimization in redundant internal coordinates with Bofill Hessian updates; frequency check of the saddle.",
    pros="First-order saddle points at any level.",
    limits="Needs a reasonable start (use NEB or GSM)."),
"NEB with climbing image (QST2/QST3)": dict(
    eq=r"\mathbf F_i = -\nabla E|_\perp + k(|\mathbf R_{i+1} - \mathbf R_i| - |\mathbf R_i - \mathbf R_{i-1}|)\hat\tau_i,\quad \mathbf F_{\mathrm{CI}} = -\nabla E + 2(\nabla E\cdot\hat\tau)\hat\tau",
    how="Nudged elastic band with improved tangents and a climbing image.",
    pros="Minimum-energy paths and saddle guesses from two (or three) structures.",
    limits="Many gradients; image count limits resolution."),
"Intrinsic reaction coordinate": dict(
    eq=r"\frac{d\mathbf x}{ds} = -\frac{\mathbf g(\mathbf x)}{|\mathbf g(\mathbf x)|}\quad(\text{mass-weighted}),\ \ \mathbf x(0) = \text{saddle}",
    how="Mass-weighted steepest-descent path from the saddle in both directions (predictor--corrector steps).",
    pros="Connects a saddle to its minima; the path of VTST and tunnelling.",
    limits="Step size controls accuracy."),
"Reaction networks: master equation (exact), rate equations, kinetic Monte Carlo, time scales": dict(
    eq=r"\frac{d\mathbf c}{dt} = \mathbf K\mathbf c\ \ \Rightarrow\ \ \mathbf c(t) = e^{\mathbf Kt}\mathbf c(0),\qquad \text{KMC: } \Delta t = -\frac{\ln u}{\sum_j k_j}",
    how="Linear networks by matrix exponential (exact), nonlinear ones by stiff ODE integration, stochastic ones by Gillespie KMC.",
    pros="From rate constants to concentration profiles and time scales.",
    limits="Mass-action kinetics."),
"Canonical variational TST along the IRC (projected Hessians)": dict(
    eq=r"k^{\mathrm{CVT}}(T) = \min_s k^{\mathrm{GT}}(T,s),\quad k^{\mathrm{GT}} = \frac{\sigma k_BT}{h}\frac{Q^{\mathrm{GT}}(T,s)}{\Phi^R(T)}e^{-V_{\mathrm{MEP}}(s)/k_BT}",
    how="Hessians projected onto the space orthogonal to the path at each IRC point, generalized TST rates, minimization along s.",
    pros="Removes the recrossing error of conventional TST for broad barriers.",
    limits="Harmonic projected frequencies; one path."),
"Double-ended growing-string method with climbing node": dict(
    eq=r"\text{nodes added from both ends; each relaxed with } -\nabla E_\perp;\ \text{the highest node climbs}",
    how="Strings grown from reactant and product, reparametrized at equal arc length, climbing node to the saddle.",
    pros="Fewer gradients than NEB for unknown paths.",
    limits="May miss intermediates on complicated surfaces."),
"Multidimensional nuclear tunnelling along the IRC: zero- and small-curvature (ZCT, SCT)": dict(
    eq=r"\theta(E) = \frac{1}{\hbar}\int_{s_<}^{s_>}\sqrt{2\mu_{\mathrm{eff}}(s)[V_a^G(s) - E]}\,ds,\quad P(E) = \frac{1}{1 + e^{2\theta}},\quad \kappa = \frac{\int P(E)e^{-E/k_BT}dE}{\int_{V^{\ddagger}}^{\infty}e^{-E/k_BT}dE}",
    how=r"Vibrationally adiabatic ground-state potential along the IRC, $\mu_{\mathrm{eff}} = \mu$ (ZCT) or reduced by the reaction-path curvature (SCT, Skodje--Truhlar--Garrett), Boltzmann average of the semiclassical transmission.",
    pros="Multidimensional tunnelling from a few Hessians along the path.",
    limits="Small-curvature assumption; compared with the exact 2D result (E2)."),
"One-dimensional tunnelling: exact quantum kappa, uniform semiclassical kappa, ring-polymer instanton": dict(
    eq=r"\kappa(T) = \frac{\int_0^\infty P(E)e^{-\beta E}dE}{\int_{V^\ddagger}^\infty e^{-\beta E}dE},\quad P_{\mathrm{exact}}: -\tfrac{\hbar^2}{2m}\psi'' + V\psi = E\psi \text{ scattered},\quad P_{\mathrm{sc}} = [1 + e^{2\theta(E)}]^{-1}",
    how="Numerically exact transmission through any 1D barrier, the uniform semiclassical transmission, and the ring-polymer instanton below the crossover temperature.",
    pros="Exact references for every approximate tunnelling method.",
    limits="One dimension."),
"RPMD rate theory (Bennett-Chandler, centroid PMF by exact free-ring-polymer sampling)": dict(
    eq=r"k_{\mathrm{RPMD}} = k_{\mathrm{QTST}}(\xi^\ddagger)\,\kappa(t\to\infty),\quad k_{\mathrm{QTST}} \propto \frac{e^{-\beta W(\xi^\ddagger)}}{\int_R e^{-\beta W(\xi)}d\xi},\quad \kappa = \frac{\langle\dot\xi(0)h[\xi(t) - \xi^\ddagger]\rangle}{\langle\dot\xi(0)h[\dot\xi(0)]\rangle}",
    how="Potential of mean force of the centroid by exact sampling of free ring polymers, recrossing factor from ring-polymer trajectories.",
    pros="Exact for a parabolic barrier, classical at high T, good in deep tunnelling.",
    limits="1D here (see the D-dimensional entry)."),
"Multidimensional ring-polymer instanton (N beads, D dimensions, fluctuation prefactor)": dict(
    eq=r"k_{\mathrm{inst}} = \frac{1}{\beta_N\hbar}\sqrt{\frac{B_N}{2\pi\beta_N\hbar^2}}\frac{\prod'\eta_k^{-1}}{\prod\eta_k^{R,-1}}e^{-S_N/\hbar},\quad S_N = \beta_N\hbar\sum_k\Big[\frac{m(\mathbf q_{k+1} - \mathbf q_k)^2}{2\beta_N^2\hbar^2} + V(\mathbf q_k)\Big]",
    how="Saddle of the discretized Euclidean action in N beads and D dimensions, fluctuation determinants of the ring-polymer Hessian.",
    pros="Deep-tunnelling rates with corner cutting, at a fixed number of energy evaluations.",
    limits="Below the crossover temperature only; analytic potentials (no on-the-fly yet)."),
"Exact 2D quantum cumulative reaction probability and thermal rate (coupled channels)": dict(
    eq=r"N(E) = \sum_{nn'}|S_{n'n}(E)|^2,\qquad k(T) = \frac{1}{2\pi\hbar Q_R(T)}\int N(E)e^{-\beta E}dE",
    how="Numerov propagation along the reaction coordinate with a sinc-DVR in the transverse coordinate, exact discrete channel boundary conditions, unitary S matrix.",
    pros="The exact reference for ZCT, SCT, LCT, instantons and RPMD in two dimensions.",
    limits="Two dimensions."),
"RPMD in D dimensions (planar centroid surface, mean-force integration, MCMC, recrossing)": dict(
    eq=r"W(\xi) = -\int^\xi\langle F_\xi\rangle_{\xi'}d\xi',\qquad \text{replicas: } \sigma(\ln K) = \frac{\mathrm{sd}(\ln K_r)}{\sqrt{n_r}}",
    how="Constrained centroid sampling in normal modes with prior-preserving refreshes of the lowest modes, thermodynamic integration of the mean force, recrossing trajectories; independent replicas give the error.",
    pros="Multidimensional RPMD with an honest error bar.",
    limits="Unreliable with strong curvature and below 200 K (E2); planar dividing surface, analytic potentials."),
"Semiclassical transition-state theory (SCTST): VPT2 at the saddle point, Miller's multidimensional anharmonic transmission": dict(
    eq=r"""\Delta E = V_0 + \sum_k\omega_k(n_k + \tfrac12) + \sum_{k\le l}x_{kl}(n_k + \tfrac12)(n_l + \tfrac12) - E = \Omega_{\mathrm{eff}}\frac{\theta}{\pi} + x_{FF}\frac{\theta^2}{\pi^2},\quad
\theta = \frac{2\pi\Delta E}{\Omega_{\mathrm{eff}} + \sqrt{\Omega_{\mathrm{eff}}^2 + 4x_{FF}\Delta E}},\quad N(E) = \sum_{\mathbf n}\frac{1}{1 + e^{2\theta(E,\mathbf n)}}""",
    how=r"Normal modes of the saddle, cubic and semi-diagonal quartic force constants by finite differences of gradients along the modes, Mills' VPT2 anharmonic constants with the complex frequency of the reaction mode ($x_{kF}$ imaginary, $x_{FF}$ real), the cumulative reaction probability summed over bound-mode states and Boltzmann-integrated.",
    pros="Multidimensional, anharmonic tunnelling without a reaction path: only the saddle point is needed.",
    limits="Local (VPT2) expansion: large corner cutting is overestimated (factor 3.8 on the strongly curved model at 200 K); no Coriolis terms yet."),
"Large-curvature tunnelling (straight lines) and muOMT along the IRC": dict(
    eq=r"\theta_{\mathrm{LC}}(E) = \frac{1}{\hbar}\int_0^{\xi_{\max}}\sqrt{2\mu[V_{\mathrm{eff}}(\xi) - E]}\,d\xi\ \ (\text{straight lines between } V_a^G(s_<) = V_a^G(s_>)),\quad P^{\mu\mathrm{OMT}} = \max(P^{\mathrm{SCT}}, P^{\mathrm{LCT}})",
    how="Tunnelling along straight lines between equal-energy points of the adiabatic potential, the full potential plus local zero-point energy on each line, the microcanonical optimized choice.",
    pros="Heavy--light--heavy reactions with large corner cutting.",
    limits="Straight-line paths; compared with the exact 2D result (E2)."),
"Electron-transfer rates: Marcus, Marcus-Levich-Jortner, exact golden rule of displaced oscillators, Landau-Zener transmission and adiabaticity, McConnell superexchange": dict(
    eq=r"k_{\mathrm{M}} = \frac{2\pi}{\hbar}|H_{AB}|^2\frac{1}{\sqrt{4\pi\lambda k_BT}}e^{-(\Delta G + \lambda)^2/4\lambda k_BT},\quad k_{\mathrm{MLJ}} = \frac{2\pi}{\hbar}\frac{|H_{AB}|^2}{\sqrt{4\pi\lambda_sk_BT}}\sum_v e^{-S}\frac{S^v}{v!}e^{-(\Delta G + \lambda_s + v\hbar\omega)^2/4\lambda_sk_BT}",
    how="Classical and semiclassical rate formulas, the exact golden-rule rate of displaced oscillators by time integration, Landau--Zener and McConnell expressions.",
    pros="ET rates with quantum vibrational modes and adiabaticity checks.",
    limits="Golden-rule (nonadiabatic) regime unless the Landau--Zener correction applies."),
"Electronic couplings: two-state splitting and generalized Mulliken-Hush from SA-CASSCF/NEVPT2": dict(
    eq=r"H_{AB} = \frac{|\mu_{12}|\,\Delta E_{12}}{\sqrt{(\Delta\mu_{12})^2 + 4|\mu_{12}|^2}}\ \ (\text{GMH}),\qquad H_{AB} = \tfrac12\Delta E_{\min}\ \ (\text{splitting})",
    how="Adiabatic states and transition dipoles from SA-CASSCF (optionally NEVPT2 energies).",
    pros="Couplings of hole and electron transfer from multireference states.",
    limits="Two-state model."),
"Relativistic scattering and tunnelling: one-dimensional Dirac equation, stationary (transfer matrix) and time-dependent (split operator), transmission, reflection, Klein regime": dict(
    eq=r"\big[-ic\sigma_x\partial_x + \sigma_zmc^2 + V(x)\big]\psi = E\psi,\quad T + R = 1,\quad \text{Klein: } V_0 > E + mc^2",
    how="Transfer matrices for piecewise-constant potentials and split-operator propagation of wave packets.",
    pros="Relativistic tunnelling and the Klein paradox with exact limits.",
    limits="One-dimensional model, not molecular."),
"Transition-state theory rate constants; Wigner and Eckart tunnelling": dict(
    eq=r"k_{\mathrm{TST}} = \kappa\frac{k_BT}{h}\frac{Q^\ddagger}{Q_R}e^{-\Delta E^\ddagger/k_BT},\quad \kappa_{\mathrm W} = 1 + \frac{1}{24}\Big(\frac{\hbar\omega^\ddagger}{k_BT}\Big)^2,\quad \kappa_{\mathrm E}\ \text{from the exact Eckart transmission}",
    how=r"\texttt{catrina-rate} from the thermochemistry of reactant and saddle, with Wigner or Eckart transmission.",
    pros="Rates in seconds from two frequency calculations.",
    limits="No recrossing; 1D tunnelling."),
"Bond scans (dissociation curves)": dict(
    eq=r"E(R_k),\ R_k = R_0 + k\Delta R,\ \ \text{each point started from the previous one}",
    how="Every step of a calculation repeated along a distance, with the previous wave function as guess.",
    pros="Potential curves and their properties at any level.",
    limits="Discontinuities if the SCF solution changes character."),
"Genetic algorithm for clusters": dict(
    eq=r"\text{population} \to \text{selection by fitness } e^{-(E - E_{\min})/\Delta},\ \text{cut-and-splice crossover, mutation, local relaxation}",
    how="Deaven--Ho cut-and-splice GA with local optimization at the chosen level.",
    pros="Global minima of clusters.",
    limits="No guarantee of the global minimum."),
"Docking (Lamarckian GA, quantum rescoring)": dict(
    eq=r"\text{score} = E_{\mathrm{inter}}(\text{pose}),\ \text{Lamarckian GA: local minimization written back into the genotype}",
    how="Lamarckian genetic search of ligand poses with a classical score, best poses rescored quantum mechanically.",
    pros="Binding poses with a quantum final ranking.",
    limits="Rigid receptor; scoring-function quality."),
"RPMD below the crossover temperature (1D): mean-force centroid PMF, free-energy-maximum dividing surface, MC-started recrossing": dict(
    eq=r"""\kappa_{\rm RPMD}=e^{-\beta[W(q^*)-V^\ddagger]}\,\kappa_r(q^*),\quad
\frac{dW}{d\bar q}=\Big\langle\frac1n\sum_j V'(q_j)\Big\rangle_{\bar q},\quad
\mathbf Q'=\sqrt{1-s^2}\,\mathbf Q+s\,\boldsymbol\xi\,\boldsymbol\sigma_{\rm free}""",
    how=r"""The centroid potential of mean force is integrated from the reactant side; each mean force comes from a
Markov chain at fixed centroid whose proposals (preconditioned Crank--Nicolson) leave the free ring polymer
invariant, so only the potential enters the acceptance. The dividing surface is placed at the maximum of $W$, and
the recrossing factor is computed from trajectories started from the same chains.""",
    pros=r"No importance weights, so it holds in deep tunnelling: it reproduces the published RPMD transmission coefficients of the asymmetric Eckart barrier up to $\beta=12$.",
    limits=r"One dimension; the statistical error grows at the lowest temperatures ($\pm32\,\%$ in the static factor at $\beta=12$ with five replicas)."),
"RPMD in D dimensions below the crossover (pCN chains, spline mean-force integration, free-energy-maximum plane)": dict(
    eq=r"""\ln\rho_c(\xi)=\ln\rho_c(\xi_R)-\beta\int_{\xi_R}^{\xi}\Big\langle\frac1n\sum_j\mathbf n\cdot\nabla V(\mathbf q_j)\Big\rangle_{\xi'}d\xi',\quad
K=\frac{2\pi}{\sqrt{2\pi\beta\mu}}\,\rho_c(\xi^*)\,\kappa_r""",
    how=r"""Many fixed-centroid chains per plane, preconditioned Crank--Nicolson moves of the internal modes with a
Gaussian prior that includes the transverse curvature, Metropolis moves of the transverse centroid; the planes
are followed from the reactant valley (harmonic there, analytic $\rho_c$); the mean force is integrated with a
cubic spline; the dividing plane at the free-energy maximum; recrossing from the chains on that plane.""",
    pros="Holds below the crossover temperature; reproduces the exact separable RPMD to about 1 % at 300 and 200 K.",
    limits="Planar dividing surfaces, analytic potentials; on-the-fly molecular RPMD is not wired."),
}
