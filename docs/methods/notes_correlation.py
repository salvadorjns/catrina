"""Compendium notes: electron correlation. Spin-orbital notation: i,j,k occupied, a,b,c virtual, p,q,r,s any;
<pq||rs> antisymmetrized integrals, D_{ij}^{ab} = e_i + e_j - e_a - e_b."""
NOTES = {
"MP2 (RMP2, UMP2, spinor MP2)": dict(
    eq=r"E^{(2)} = \frac14\sum_{ijab}\frac{|\langle ij\|ab\rangle|^2}{\varepsilon_i+\varepsilon_j-\varepsilon_a-\varepsilon_b}",
    how=r"Spin-adapted (RMP2), unrestricted, or in spinors of any Hamiltonian (GHF, X2C, 4c no-pair) from CATRINA's own integral transformation; density-fitted for large closed shells.",
    pros=r"The cheapest correlated method ($N^5$); 80--95\,\% of the correlation energy near equilibrium.",
    limits=r"Diverges for small gaps; overestimates dispersion in pi stacks."),
"SCS-MP2, SOS-MP2": dict(
    eq=r"E^{\mathrm{SCS}} = c_{\mathrm{os}}E^{(2)}_{\mathrm{os}} + c_{\mathrm{ss}}E^{(2)}_{\mathrm{ss}},\quad (c_{\mathrm{os}},c_{\mathrm{ss}}) = (6/5, 1/3)\ \text{(SCS)},\ (1.3, 0)\ \text{(SOS)}",
    how=r"The opposite- and same-spin MP2 parts are kept separately and scaled.",
    pros=r"Better reaction and interaction energies than MP2 at the same cost; SOS-MP2 can be made quartic.",
    limits=r"Empirical scaling factors."),
"MP2.5, MP3": dict(
    eq=r"E^{(3)} = \tfrac18\sum t_{ij}^{ab*}\langle ab\|cd\rangle t_{ij}^{cd} + \tfrac18\sum t_{ij}^{ab*}\langle kl\|ij\rangle t_{kl}^{ab} + \sum t_{ij}^{ab*}\langle kb\|cj\rangle t_{ik}^{ac},\quad t_{ij}^{ab} = \frac{\langle ab\|ij\rangle}{D_{ij}^{ab}},\quad E_{\mathrm{MP2.5}} = E^{(2)} + \tfrac12E^{(3)}",
    how=r"Third-order energy from the first-order amplitudes (particle--particle, hole--hole and ring terms).",
    pros=r"MP2.5 corrects MP2's overbinding of noncovalent complexes at $N^6$.",
    limits=r"MP3 alone is often worse than MP2."),
"MP4(DQ), MP4(SDQ), MP4(SDTQ)": dict(
    eq=r"E^{(4)} = E^{(4)}_S + E^{(4)}_D + E^{(4)}_T + E^{(4)}_Q,\qquad E^{(4)}_T = \sum_{ijkabc}\frac{|W_{ijk}^{abc}|^2}{D_{ijk}^{abc}}",
    how=r"Fourth-order Moller--Plesset by the second-order amplitudes; the triples term is the $N^7$ step.",
    pros=r"Order-by-order analysis of perturbation series; reference values for (T)-like corrections.",
    limits=r"Slow convergence of the MP series; CCSD(T) is preferred."),
"RO-MP2 (RMP2 of Knowles et al.)": dict(
    eq=r"E^{\mathrm{RMP2}} = \sum_{ia}\frac{|f_{ia}|^2}{\varepsilon_i - \varepsilon_a} + \frac14\sum\frac{|\langle ij\|ab\rangle|^2}{D_{ij}^{ab}}\quad(\text{semicanonical ROHF orbitals})",
    how=r"PySCF's ROMP2 cross-checked against CATRINA's orbital-invariant route.",
    pros=r"Spin-pure reference for open-shell perturbation theory.",
    limits=r"Not spin-pure at first order."),
"CCSD(T)+F12 in the decoupled (additive) approximation, (T*) scaling": dict(
    eq=r"""E_c = E_c^{\mathrm{CCSD}} + E^{\mathrm{F12}}_{\mathrm{doubles}} + E_{\mathrm{CABS\,singles}}
+ E_{(T)}\,\frac{E_c^{\mathrm{MP2}} + E^{\mathrm{F12}}_{\mathrm{doubles}}}{E_c^{\mathrm{MP2}}}""",
    how=r"""CCSD and (T) in the orbital basis (PySCF RCCSD with CATRINA's frozen core); the geminal doubles and the
CABS singles from CATRINA's MP2-F12/3C(FIX) with the exact Slater geminal; the triples scaled by the ratio of the
MP2-F12 to the MP2 doubles correlation (the (T*) of Knizia, Adler and Werner).""",
    pros="Near-quintuple-zeta CCSD(T) at triple-zeta cost: for Ne the TZ-F12 result is within 3 mEh of the limit, closer than conventional CCSD(T)/cc-pV5Z.",
    limits="The geminal is not coupled to the CC amplitudes (CCSD-F12a/b do that), so the correction is the MP2 one and overshoots by a few mEh; closed shell and nonrelativistic only."),
"MP2-F12/3C(FIX) with CABS singles": dict(
    eq=r"""\Psi^{(1)} = \sum \tfrac12 t_{ij}^{ab}|\Phi_{ij}^{ab}\rangle + \sum c\,\hat Q_{12}f(r_{12})|\Phi_{ij}^{kl}\rangle,\quad f(r_{12}) = -\frac{1}{\gamma}e^{-\gamma r_{12}},\qquad
E^{\mathrm{F12}} = \sum_{ij}\big[2\,\mathbf c_{ij}^{\mathsf T}\mathbf V_{ij} + \mathbf c_{ij}^{\mathsf T}(\mathbf B - (\varepsilon_i+\varepsilon_j)\mathbf X)\mathbf c_{ij}\big],\ \ \mathbf c \text{ fixed by the cusp } (1/2, 1/4)""",
    how=r"Exact Slater-geminal integrals from libcint built with its F12 code (\texttt{catrina-f12 build}), the complementary auxiliary basis (CABS), approximation 3C with the fixed SP amplitudes of Ten-no, and the CABS singles correction of the HF energy.",
    pros=r"Basis-set error of a triple-zeta MP2 at double-zeta cost; the $r_{12}$ cusp is built in.",
    limits=r"Closed-shell RHF, nonrelativistic; no CCSD(T)-F12 yet."),
"CASPT2 (internally contracted)": dict(
    eq=r"\hat H_0 = \hat P\hat F\hat P + \hat Q\hat F\hat Q,\quad (\hat H_0 - E_0)|\Psi^{(1)}\rangle = -\hat Q\hat H|\Psi^{(0)}\rangle,\quad E^{(2)} = \langle\Psi^{(0)}|\hat H|\Psi^{(1)}\rangle",
    how=r"The first-order space of the internally contracted excitations out of CASSCF, solved with the generalized Fock operator; optional IPEA shift and level shift.",
    pros=r"Dynamic correlation on a multireference wave function; the workhorse of excited states and bond breaking.",
    limits=r"Intruder states (level shift needed); IPEA dependence."),
"NEVPT2 (strongly contracted)": dict(
    eq=r"\hat H_0^{\mathrm{Dyall}} = \sum_{i}\varepsilon_i\hat E_{ii} + \sum_a\varepsilon_a\hat E_{aa} + \hat H_{\mathrm{act}},\qquad E^{(2)} = \sum_{l,k}\frac{|\langle\Psi_l^{(k)}|\hat V|\Psi^{(0)}\rangle|^2}{E_0 - E_l^{(k)}}",
    how=r"Strongly contracted perturbers of the eight excitation classes, from the 1--4-body active density matrices (PySCF route for scalar references, CATRINA's spin-orbital route for frozen-core and spinor cases).",
    pros=r"Intruder-free, size-consistent, no empirical shift.",
    limits=r"The 4-RDM limits the active space (about 16 orbitals)."),
"MS-CASPT2 and XMS-CASPT2 on SCF or SA-CASSCF orbitals (SS-SR contraction, level shift)": dict(
    eq=r"H^{\mathrm{eff}}_{PQ} = E_P\delta_{PQ} + \tfrac12\big(\langle P|\hat H|\Psi^{(1)}_Q\rangle + \langle\Psi^{(1)}_P|\hat H|Q\rangle\big),\qquad \text{XMS: } \hat H_0 \text{ from the state-averaged Fock, model states rotated to diagonalize it}",
    how=r"State-specific first-order functions in the single-state single-reference contraction; the effective Hamiltonian is diagonalized; XMS rotates the model space first.",
    pros=r"Correct avoided crossings and conical intersections where single-state CASPT2 fails.",
    limits=r"Cost grows with the number of states; XMS depends on the model space chosen."),
"QD-NEVPT2 and PC-NEVPT2 (fully internally contracted, Dyall H0)": dict(
    eq=r"H^{\mathrm{eff}}_{PQ} = \langle P|\hat H|Q\rangle + \tfrac12\sum_\mu\Big[\frac{\langle P|\hat V|\mu\rangle\langle\mu|\hat V|Q\rangle}{E_Q - E_\mu} + \frac{\langle P|\hat V|\mu\rangle\langle\mu|\hat V|Q\rangle}{E_P - E_\mu}\Big]",
    how=r"Fully internally contracted first-order space with Dyall's zeroth-order Hamiltonian, built and solved in determinant space (exact, no RDM approximations); quasidegenerate and partially contracted variants.",
    pros=r"Multistate NEVPT2 without intruders; equals Prism to 1e-8 Eh.",
    limits=r"The determinant formulation is exact but costly beyond about 30 orbitals (6-31G water: 90 s; cc-pVDZ: $>15$ min)."),
"CIS": dict(
    eq=r"A_{ia,jb} = (\varepsilon_a - \varepsilon_i)\delta_{ij}\delta_{ab} + \langle aj\|ib\rangle,\qquad \mathbf A\mathbf X = \omega\mathbf X",
    how=r"Davidson diagonalization of the singles matrix (spin-adapted or spinor).",
    pros=r"Cheapest excited-state wave function; qualitative states and transition densities.",
    limits=r"Excitation energies 1--2 eV too high; no double excitations."),
"CISD, CISD+Q (Davidson)": dict(
    eq=r"\Psi = c_0\Phi_0 + \sum c_i^a\Phi_i^a + \sum c_{ij}^{ab}\Phi_{ij}^{ab},\qquad \Delta E_Q = (1 - c_0^2)E_c^{\mathrm{CISD}}",
    how=r"Davidson diagonalization in the singles-and-doubles space; the Davidson correction estimates quadruples.",
    pros=r"Variational; a correlated density and natural orbitals.",
    limits=r"Not size-extensive (+Q is an a posteriori fix)."),
"Truncated CI of any level: CID, CISDT, CISDTQ, CISDTQP": dict(
    eq=r"\Psi = \sum_{n\le N_{\max}}\sum_{\mathrm{rank}\,n} c_I\Phi_I,\qquad E = \min_c \langle\Psi|\hat H|\Psi\rangle/\langle\Psi|\Psi\rangle",
    how=r"Determinant-based CI restricted by excitation rank (CATRINA's GAS machinery), any spinor Hamiltonian.",
    pros=r"Systematic convergence to FCI; benchmark of approximate methods on small systems.",
    limits=r"Combinatorial growth; not size-extensive."),
"FCI": dict(
    eq=r"\hat H\Psi = E\Psi,\quad \Psi = \sum_{I\in\text{all determinants}} c_I\Phi_I",
    how=r"Davidson diagonalization with string-based sigma vectors (PySCF for scalar Hamiltonians; CATRINA's own spinor FCI otherwise); the memory admission estimates the CI vectors before starting.",
    pros=r"Exact within the basis: the reference for every approximate method.",
    limits=r"Exponential cost (about $10^9$ determinants on a large node)."),
"Heat-bath selected CI + PT2": dict(
    eq=r"\text{add } D_a \text{ if } |H_{ai}c_i| > \epsilon_1 \text{ for some } i\in\mathcal V;\qquad E \approx E_{\mathcal V} + \sum_{a\notin\mathcal V}\frac{|\sum_i H_{ai}c_i|^2}{E_{\mathcal V} - H_{aa}}",
    how=r"Heat-bath selection with sorted integrals, variational diagonalization, Epstein--Nesbet second-order correction.",
    pros=r"Near-FCI energies for 30--50 orbitals.",
    limits=r"Extrapolation needed; deterministic PT2 memory grows quickly."),
"CIPSI (selection by the second-order energy, extrapolation to E_PT2 = 0)": dict(
    eq=r"e_a^{(2)} = \frac{|\langle D_a|\hat H|\Psi_{\mathcal V}\rangle|^2}{E_{\mathcal V} - \langle D_a|\hat H|D_a\rangle},\qquad E_{\mathrm{FCI}} \approx \lim_{E_{\mathrm{PT2}}\to 0}\big(E_{\mathcal V} + E_{\mathrm{PT2}}\big)",
    how=r"Iterative selection of the determinants with the largest second-order contributions, linear extrapolation of $E_{\mathcal V}+E_{\mathrm{PT2}}$ against $E_{\mathrm{PT2}}$; any spinor Hamiltonian.",
    pros=r"FCI quality for systems far beyond conventional FCI.",
    limits=r"The extrapolation can be uncertain for strongly correlated cases."),
"CASCI, CASSCF, RASSCF, GASSCF": dict(
    eq=r"E = \min_{\kappa, c}\langle\Psi(\kappa,c)|\hat H|\Psi(\kappa,c)\rangle,\quad \Psi = e^{-\hat\kappa}\sum_{I\in\mathrm{CAS/RAS/GAS}}c_I\Phi_I,\qquad g_{pq} = 2(F_{pq} - F_{qp})",
    how=r"Scalar: PySCF's second-order CASSCF. Two- and four-component: CATRINA's own GAS-CI with orbital rotations by BFGS on the generalized-Fock gradient (complex spinors, Kramers pairs not imposed).",
    pros=r"Static correlation; the reference of multireference perturbation theory.",
    limits=r"Active-space choice; local minima are possible (check a second start when the energy matters)."),
"MRCISD (uncontracted)": dict(
    eq=r"\Psi = \sum_{I\in\mathrm{CAS}}c_I\Phi_I + \sum_{J\in\{\text{singles, doubles of the CAS}\}} c_J\Phi_J",
    how=r"Uncontracted singles and doubles of every reference determinant, Davidson diagonalization.",
    pros=r"Accurate potential curves of multireference systems.",
    limits=r"Not size-consistent; the uncontracted space grows fast."),
"CCD, CCSD": dict(
    eq=r"\Psi = e^{\hat T_1+\hat T_2}\Phi_0,\qquad \langle\Phi_{ij}^{ab}|e^{-\hat T}\hat He^{\hat T}|\Phi_0\rangle = 0,\quad E = \langle\Phi_0|e^{-\hat T}\hat He^{\hat T}|\Phi_0\rangle",
    how=r"PySCF's RCCSD/UCCSD for scalar Hamiltonians; CATRINA's own spin-orbital (complex) CCSD for spinor Hamiltonians, DIIS on the amplitudes, factorized or Cholesky integrals.",
    pros=r"Size-extensive, accurate for single-reference systems; analytic properties via Lambda.",
    limits=r"$N^6$; fails for strong static correlation."),
"CCSD(T)": dict(
    eq=r"E_{(T)} = \frac{1}{36}\sum_{ijkabc}\frac{\overline{W}_{ijk}^{abc}\,(W+V)_{ijk}^{abc}}{D_{ijk}^{abc}},\quad W_{ijk}^{abc} = P\Big[\sum_d\langle bc\|dk\rangle t_{ij}^{ad} - \sum_l\langle lc\|jk\rangle t_{il}^{ab}\Big]",
    how=r"Perturbative triples from converged CCSD amplitudes, batched over occupied triples to stay inside the memory budget (the triples memory test).",
    pros=r"The gold standard of chemical accuracy near equilibrium.",
    limits=r"$N^7$; breaks down for multireference cases."),
"CCSDT, CCSDT(Q), CCSDTQ (general order)": dict(
    eq=r"\Psi = e^{\hat T_1+\cdots+\hat T_n}\Phi_0,\qquad \langle\Phi_\mu|e^{-\hat T}\hat He^{\hat T}|\Phi_0\rangle = 0\ \ (\mathrm{rank}\,\mu\le n)",
    how=r"Determinant-based general-order coupled cluster (any excitation rank, any spinor Hamiltonian), the (Q) correction by perturbation theory.",
    pros=r"Converges to FCI; benchmarks for CCSD(T) on small molecules.",
    limits=r"Steep cost; small systems only."),
"QCISD, QCISD(T)": dict(
    eq=r"\langle\Phi_i^a|\hat H(\hat T_1 + \hat T_2 + \hat T_1\hat T_2)|\Phi_0\rangle_c = a_i^a E_c,\quad \langle\Phi_{ij}^{ab}|\hat H(1 + \hat T_2 + \tfrac12\hat T_2^2)|\Phi_0\rangle_c = a_{ij}^{ab}E_c",
    how=r"Quadratic CI equations solved iteratively, triples as in CCSD(T).",
    pros=r"Historic composite methods (G2, G3) use it.",
    limits=r"Less robust than CCSD(T) for difficult cases."),
"Brueckner CCD, BCCD(T)": dict(
    eq=r"\text{rotate the orbitals until } t_i^a = 0,\qquad E = E_{\mathrm{CCD}}[\text{Brueckner orbitals}]",
    how=r"PySCF's Brueckner iterations: CCSD, rotate by $T_1$, repeat.",
    pros=r"Orbitals adapted to correlation; robust for symmetry-breaking cases.",
    limits=r"Several CCSD solutions per run."),
"Coupled-pair: LCCD, LCCSD (CEPA(0)), CEPA(1), CEPA(3), ACPF, AQCC": dict(
    eq=r"\langle\Phi_\mu|\hat H - E_0|\Psi\rangle = \Delta_\mu E_c\,c_\mu,\qquad \Delta_\mu = 0\ (\mathrm{CEPA}(0)),\ \tfrac{2}{N}\ (\mathrm{ACPF}),\ 1-\tfrac{(N-3)(N-2)}{N(N-1)}\ (\mathrm{AQCC})",
    how=r"Linearized CC / shifted CI equations solved iteratively with the shift of each variant.",
    pros=r"Approximately size-extensive at CISD cost.",
    limits=r"Can be unstable for small gaps."),
"EOM-EE-CCSD (energies, transition moments)": dict(
    eq=r"\bar H = e^{-\hat T}\hat He^{\hat T},\quad \bar H\hat R_k|\Phi_0\rangle = E_k\hat R_k|\Phi_0\rangle,\quad \langle\Phi_0|\hat L_k\bar H = E_k\langle\Phi_0|\hat L_k,\quad f_k = \tfrac23\omega_k\langle\Phi_0|\hat L_0\bar{\boldsymbol\mu}\hat R_k|\Phi_0\rangle\cdot\langle\Phi_0|\hat L_k\bar{\boldsymbol\mu}|\Phi_0\rangle",
    how=r"Davidson diagonalization of the similarity-transformed Hamiltonian; left and right eigenvectors give the transition moments.",
    pros=r"Excitation energies of 0.1--0.3 eV accuracy for singly excited states.",
    limits=r"Doubly excited states are poor; non-Hermitian."),
"EOM-IP/EA-CCSD, Fock-space (0,1)/(1,0)": dict(
    eq=r"\hat R^{\mathrm{IP}} = \sum r_i a_i + \sum r_{ij}^a a_a^\dagger a_ja_i,\qquad \hat R^{\mathrm{EA}} = \sum r^a a_a^\dagger + \sum r_i^{ab}a_a^\dagger a_b^\dagger a_i",
    how=r"EOM on the N-1 and N+1 sectors (scalar and spinor Hamiltonians).",
    pros=r"Ionization and attachment energies with correlation; Koopmans-like assignments.",
    limits=r"Satellites and shake-up states are poorly described."),
"Orbital-optimized MP2 (OMP2)": dict(
    eq=r"\mathcal L(\kappa, t) = \langle 0|\hat H(\kappa)|0\rangle + \langle 0|(\hat W\hat T_2 + \hat T_2^\dagger\hat W)|0\rangle + \langle 0|\hat T_2^\dagger(\hat F\hat T_2 + \hat W)|0\rangle,\quad \partial\mathcal L/\partial\kappa = 0",
    how=r"Spin-orbital Lagrangian with the exact analytic orbital gradient (checked against finite differences); closed shells by density-fitted OMP2.",
    pros=r"Repairs spin contamination and symmetry breaking of the reference; better radicals and open shells.",
    limits=r"Can collapse for small gaps (like MP2)."),
"Pair CC (pCCD/AP1roG) and DOCI": dict(
    eq=r"\Psi_{\mathrm{pCCD}} = \exp\Big(\sum_{ia}t_i^a\,a_{a\alpha}^\dagger a_{a\beta}^\dagger a_{i\beta}a_{i\alpha}\Big)\Phi_0,\qquad \Psi_{\mathrm{DOCI}} = \sum_{S}c_S\prod_{p\in S}a_{p\alpha}^\dagger a_{p\beta}^\dagger|\rangle",
    how=r"pCCD: the CCD residual of PySCF with only the pair amplitudes kept; DOCI: full CI in the pair configurations (sparse Lanczos).",
    pros=r"Polynomial-cost description of strong pair correlation (bond breaking) when the orbitals are optimized.",
    limits=r"Seniority-zero only: no dynamic correlation of broken pairs; orbital dependence."),
"Local natural orbital CCSD(T) (LNO-CCSD(T))": dict(
    eq=r"E_c = \sum_i E_c^{(i)},\qquad E_c^{(i)} \text{ from CCSD(T) in the local natural orbitals of the MP2 density of orbital } i \ (\text{threshold } \tau)",
    how=r"pyscf-forge's LNO-CCSD(T) driven by CATRINA (optional dependency).",
    pros=r"CCSD(T) for 100+ atoms with controlled error; the error falls with the threshold.",
    limits=r"Closed shells; not on Windows."),
"PNO-LMP2 (pair natural orbitals, Delta E_PNO, pair prescreening)": dict(
    eq=r"\mathbf D^{ij} = \tfrac{1}{1+\delta_{ij}}(\tilde{\mathbf T}^{ij\dagger}\mathbf T^{ij} + \tilde{\mathbf T}^{ij}\mathbf T^{ij\dagger}),\quad \text{keep PNOs with } n > T_{\mathrm{CutPNO}},\quad \Delta E_{\mathrm{PNO}} = E^{(2)}_{\mathrm{full}} - E^{(2)}_{\mathrm{PNO}}",
    how=r"Semicanonical pair amplitudes, pair density, PNO truncation per pair, local MP2 iterations in the PNO spaces, with the truncation energy correction and pair prescreening.",
    pros=r"MP2 with a compact virtual space per pair; the basis of DLPNO-type methods.",
    limits=r"PNOs built in the full virtual space (no PAO domains): the memory saving is per pair, not linear scaling."),
"Frozen natural orbitals / spinors": dict(
    eq=r"\mathbf D^{\mathrm{vv}}_{ab} = \sum_{ijc}t_{ij}^{ac*}t_{ij}^{bc},\quad \text{keep virtual natural orbitals with occupation} > \tau\ (\text{or a fraction of the occupation})",
    how=r"MP2 virtual density, truncation of the virtual space, MP2 correction of the dropped part; in spinors for 2c/4c.",
    pros=r"CCSD(T) cost cut by factors of 5--20 with sub-mEh errors.",
    limits=r"Threshold-dependent; properties need care."),
"DMRG (MPS/MPO)": dict(
    eq=r"|\Psi\rangle = \sum_{\{n\}} \mathbf A^{n_1}\mathbf A^{n_2}\cdots\mathbf A^{n_L}|n_1\cdots n_L\rangle,\quad \text{sweep: } \min_{\mathbf A^{n_k}}\langle\Psi|\hat H|\Psi\rangle\ \text{at bond dimension } M",
    how=r"block2 driven by CATRINA (when available on the platform), with orbital ordering and the bond dimension from the card.",
    pros=r"Active spaces of 50--100 orbitals with strong correlation.",
    limits=r"Convergence with $M$ must be checked; dynamic correlation needs a perturbative addition."),
"DMET, one-shot and self-consistent (FCI impurity solver)": dict(
    eq=r"\hat H_{\mathrm{emb}} = \hat H_{\mathrm{frag+bath}} - \mu\sum_{p\in\mathrm{frag}}\hat n_p,\qquad \text{bath from the SVD of } \mathbf D_{\mathrm{frag,env}},\quad \min_{\mathbf u}\|\mathbf D^{\mathrm{high}}_{\mathrm{frag}} - \mathbf D^{\mathrm{low}}_{\mathrm{frag}}[\mathbf u]\|",
    how=r"Fragment-plus-bath Hamiltonians solved by FCI, chemical potential fitted to the electron count, correlation potential updated to match the fragment density (self-consistent version).",
    pros=r"Strong local correlation in large systems at the cost of small FCIs.",
    limits=r"Fragment choice; FCI limits the fragment size."),
"Automatic active-space selection": dict(
    eq=r"\text{active} = \{p : 0.02 < n_p < 1.98\}\ \text{of SCF or MP2/UHF natural orbitals, size given}",
    how=r"Natural orbitals of MP2 or UHF, the most fractional ones kept for the requested size.",
    pros=r"A start that reaches the global CASSCF minimum in the cases tested.",
    limits=r"The size is not chosen automatically."),
"Phaseless AFQMC (RHF/UHF trial) with blocking error bars": dict(
    eq=r"e^{-\Delta\tau\hat H} = \int d\mathbf x\,p(\mathbf x)\,\hat B(\mathbf x),\quad |\phi_w\rangle \to \hat B(\mathbf x - \bar{\mathbf x})|\phi_w\rangle,\ \ w \to w\,\max(0,\cos\Delta\theta)|I(\mathbf x)|",
    how=r"ipie driven by CATRINA, with the trial wave function from CATRINA's SCF and blocking analysis of the energy.",
    pros=r"Near-CCSD(T) accuracy with a cubic-quartic cost and good parallelism.",
    limits=r"Phaseless and timestep biases (reported, not removed)."),
"Initiator FCIQMC (integer walkers, shift and projected energy)": dict(
    eq=r"\frac{dc_I}{d\tau} = -(H_{II} - S)c_I - \sum_{J\ne I}H_{IJ}c_J,\qquad E_{\mathrm{proj}} = E_0 + \sum_{J}\frac{H_{0J}\,\langle N_J\rangle}{\langle N_0\rangle}",
    how=r"Integer walkers with spawning, death and annihilation (Numba kernels), the initiator rule, shift and projected energies with blocking.",
    pros=r"FCI-quality energies without storing the CI vector.",
    limits=r"Initiator bias at low walker numbers; statistical error."),
"VMC and fixed-node DMC (Slater-Jastrow, tau -> 0)": dict(
    eq=r"E_L(\mathbf R) = \frac{\hat H\Psi_T}{\Psi_T},\quad \Psi_T = e^{J}\det[\phi^\alpha]\det[\phi^\beta],\qquad f(\mathbf R,\tau) = \Psi_T\Phi \text{ evolves under drift-diffusion-branching}",
    how=r"Metropolis VMC with a Jastrow factor, then fixed-node DMC with the nodes of the trial function and timestep extrapolation.",
    pros=r"Variational upper bounds with nearly exact correlation inside the fixed-node approximation.",
    limits=r"Fixed-node error; statistical error; all-electron runs need small timesteps."),
"Orbital-optimized DOCI (seniority-zero geminals, Newton orbital steps)": dict(
    eq=r"E = \sum_{pq}h_{pq}\gamma_{pq} + \tfrac12\sum_{pqrs}(pq|rs)\Gamma_{pqrs},\quad \Gamma_{pppp} = 2\langle N_p\rangle,\ \Gamma_{pprr} = 4\langle N_pN_r\rangle,\ \Gamma_{prrp} = -2\langle N_pN_r\rangle,\ \Gamma_{prpr} = 2\langle P_p^\dagger P_r\rangle",
    how=r"DOCI in the current orbitals, its seniority-zero RDMs, the generalized-Fock gradient $g_{pq}=2(F_{pq}-F_{qp})$, Newton steps with a finite-difference Hessian and a line search.",
    pros=r"Variational pair wave function; for two electrons it is the FCI (L\"owdin--Shull).",
    limits=r"The finite-difference Hessian limits it to small molecules (water/6-31G: 15 min on 2 cores)."),
"Multiconfiguration pair-density functional theory (MC-PDFT)": dict(
    eq=r"E = V_{nn} + \sum h_{pq}D_{pq} + \tfrac12\sum (pq|rs)D_{pq}D_{rs} + E_{\mathrm{ot}}[\rho, \Pi],\quad \Pi(\mathbf r) = \text{on-top pair density}",
    how=r"PySCF's MC-PDFT (pyscf-forge) on CATRINA's CASSCF.",
    pros=r"Dynamic correlation of a CAS wave function at DFT cost.",
    limits=r"On-top functionals are translated GGAs; no systematic improvement."),
"Direct RPA correlation energy": dict(
    eq=r"E_c^{\mathrm{dRPA}} = \frac{1}{2\pi}\int_0^\infty d\omega\,\mathrm{Tr}\big[\ln(1 - \chi_0(i\omega)v) + \chi_0(i\omega)v\big] = \tfrac12\sum_n(\Omega_n - A_{nn})",
    how=r"PySCF's density-fitted frequency integration, checked against CATRINA's plasmon formula.",
    pros=r"Dispersion and metallic screening without empirical parameters.",
    limits=r"Self-correlation error; poor absolute correlation energies."),
"G0W0 and evGW quasiparticle energies": dict(
    eq=r"\varepsilon_p^{\mathrm{QP}} = \varepsilon_p + \langle\phi_p|\Sigma(\varepsilon_p^{\mathrm{QP}}) - v_{\mathrm{xc}}|\phi_p\rangle,\qquad \Sigma = iGW,\ W = (1 - v\chi_0)^{-1}v",
    how=r"PySCF's GW (analytic continuation or contour deformation) on CATRINA's KS orbitals.",
    pros=r"Ionization energies and gaps much better than Kohn--Sham eigenvalues.",
    limits=r"Starting-point dependence (G0W0)."),
"GW-BSE excitations (BSE@G0W0)": dict(
    eq=r"\begin{pmatrix}\mathbf A & \mathbf B\\ -\mathbf B^* & -\mathbf A^*\end{pmatrix}\mathbf X = \Omega\mathbf X,\quad A_{ia,jb} = (\varepsilon_a^{\mathrm{QP}} - \varepsilon_i^{\mathrm{QP}})\delta + 2(ia|jb) - W_{ij,ab}",
    how=r"PySCF's BSE solver on G0W0 quasiparticle energies; the limit $W=v$ with HF energies reproduces TDHF.",
    pros=r"Charge-transfer and excitonic states with screened interaction.",
    limits=r"Static screening; no double excitations."),
"ADC(2), ADC(2)-X, ADC(3): IP, EA, EE, CVS-IP": dict(
    eq=r"\mathbf M\mathbf Y = \mathbf Y\boldsymbol\Omega,\quad \mathbf M = \mathbf M^{(0)} + \mathbf M^{(1)} + \mathbf M^{(2)}\ (+\mathbf M^{(3)}),\quad \text{CVS: core excitations only}",
    how=r"PySCF's ADC driven by CATRINA, core-valence separation for X-ray ionization.",
    pros=r"Hermitian, size-consistent excited states; good for core spectroscopy (CVS).",
    limits=r"ADC(2) errors of 0.3 eV; ADC(3) not systematically better."),
"AGF2 (auxiliary second-order Green's function)": dict(
    eq=r"\Sigma(\omega) \approx \sum_\alpha\frac{|v_{p\alpha}|^2}{\omega - \epsilon_\alpha},\quad \text{auxiliary states compressed by moments; self-consistent}",
    how=r"PySCF's AGF2.",
    pros=r"Ionization energies with self-consistent second-order self-energy at low cost.",
    limits=r"Second order only."),
"Particle-particle RPA (correlation, double ionization/addition, excitations from N-2)": dict(
    eq=r"\begin{pmatrix}\mathbf A & \mathbf B\\ \mathbf B^\dagger & \mathbf C\end{pmatrix}\begin{pmatrix}\mathbf X\\ \mathbf Y\end{pmatrix} = \omega\begin{pmatrix}\mathbf 1 & 0\\ 0 & -\mathbf 1\end{pmatrix}\begin{pmatrix}\mathbf X\\ \mathbf Y\end{pmatrix},\quad E_c^{\mathrm{pp}} = \sum_n\omega_n^{N+2} - \mathrm{Tr}\,\mathbf A",
    how=r"CATRINA's own pp-RPA eigenproblem in spin orbitals, checked against ladder CCD solved independently; PySCF's spin-adapted solver for large closed shells.",
    pros=r"Double ionization energies, diradicals and states of N-2 systems.",
    limits=r"Ladder diagrams only."),
"RPA + SOSEX (ring CCD)": dict(
    eq=r"\mathbf B + \mathbf A\mathbf T + \mathbf T\mathbf A + \mathbf T\mathbf B\mathbf T = 0\ (\text{ring CCD}),\quad E_c^{\mathrm{dRPA}} = \tfrac12\mathrm{Tr}[\mathbf B\mathbf T],\quad E_c^{\mathrm{SOSEX}} = \tfrac12\mathrm{Tr}[\mathbf B^{\mathrm x}\mathbf T]",
    how=r"Ring-CCD amplitudes solved iteratively; the direct term equals the plasmon formula, the exchange term is SOSEX.",
    pros=r"Removes most of RPA's self-correlation error (zero for one electron).",
    limits=r"$N^5$--$N^6$ with exact integrals."),
"Static/dynamic correlation diagnostics (T1, D1, D2, NOON)": dict(
    eq=r"T_1 = \frac{\|\mathbf t_1\|}{\sqrt{N}},\quad D_1 = \|\mathbf T_1\|_2,\quad D_2 = \|\mathbf T_2\|_2,\quad \text{NOON: occupations of natural orbitals}",
    how=r"From the CC amplitudes and the correlated one-particle density (\texttt{catrina.correlation\_diagnostics}).",
    pros=r"Tells when a single-reference method is not enough.",
    limits=r"Thresholds are rules of thumb."),
"Relativistic correlation (2c, 4c no-pair)": dict(
    eq=r"\hat H_+ = \sum_{pq}h_{pq}a_p^\dagger a_q + \tfrac14\sum_{pqrs}\langle pq\|rs\rangle a_p^\dagger a_q^\dagger a_sa_r,\quad p,q,r,s\in\{\text{positive-energy spinors}\}",
    how=r"Every spin-orbital method runs on the no-pair Hamiltonian of a four-component SCF (or the spinor Hamiltonian of a 2c one), complex arithmetic, frozen core folded into the one-electron part, virtual cutoff.",
    pros=r"One implementation of each method serves every Hamiltonian (method x Hamiltonian matrix of 33 methods).",
    limits=r"Complex algebra and the number of correlated spinors make it expensive; no Breit in the correlation step beyond the SCF."),
"THC-CCSD: least-squares tensor hypercontraction of the particle-particle ladder (nonrelativistic and X2C spinors)": dict(
    eq=r"""(ae|bf) \approx \sum_{PQ}\rho_P(ae)Z_{PQ}\rho_Q(bf),\quad \rho_P(ae)=\sum_\sigma X^*_{aP\sigma}X_{eP\sigma},\quad
\mathbf Z = (\mathbf R^{T})^{+}\,\mathbf B^{T}\mathbf B\,\mathbf R^{+},\quad
\sum_{ef}\tau^{ef}_{ij}(ae|bf)=\sum_{PQ}X^*_{aP}X^*_{bQ}Z_{PQ}\sum_{ef}\tau^{ef}_{ij}X_{eP}X_{fQ}""",
    how=r"""Spin-orbital (or X2C spinor) values on a pruned DFT grid, weighted by $w^{1/4}$; the THC points are the
first pivots of a column-pivoted QR of the pair-density matrix (interpolative decomposition, as in ISDF); $\mathbf Z$
is the least-squares fit to the density-fitted integrals with the SVD pseudoinverse of $\mathbf R$ (not of
$\mathbf R\mathbf R^\dagger$, which would square its condition number). The CCSD equations are those of the
factorized spinor CCSD; only the ladder uses the THC factors, in blocks of $ij$ pairs of bounded memory.""",
    pros=r"The $O(o^2v^4)$ step becomes $O(o^2v^2N_P + o^2vN_P^2)$ and the $v^4$ tensor is never formed; the THC error is controlled by $N_P$ and vanishes at full rank; works for complex two-component spinors.",
    limits=r"Only the ladder is hypercontracted (the other blocks need $O(ov^3)$ memory); Python code, so small molecules run slower than PySCF's CCSD; no (T)."),
"CCSD(T)-F12a and CCSD(T)-F12b (geminal coupled to the CC doubles residual)": dict(
    eq=r"""R^{ij}_{ab}\mathrel{+}=\sum_{mn}\big[V^{mn}_{ab}+C^{mn}_{ab}\big]T^{ij}_{mn},\quad
E=E_{\rm CCSD}(\mathbf D)+\sum(2T-\tilde T)\big[2V+(\mathbf B-\epsilon\mathbf X)T+\mathbf C\mathbf D\big]
\;\big(+\sum(2T-\tilde T)\,\mathrm{tr}[(\mathbf W-\mathbf K(\mathbf F))\mathbf D]\ \text{for F12b}\big)""",
    how=r"""The constant coupling term is added to PySCF's closed-shell CCSD amplitude update (divided by the orbital
energy denominators); $V^{mn}_{ab}=\langle ab|r_{12}^{-1}Q_{12}F_{12}|mn\rangle$ with the projector $1-|rs\rangle\langle rs|$,
$C$ the Fock coupling of the 3C ansatz; the F12 energy is evaluated with the converged coupled amplitudes in
CATRINA's MP2-F12/3C(FIX) machinery; the (T) is scaled by $E_{\rm MP2-F12}/E_{\rm MP2}$.""",
    pros="Near-CBS CCSD(T) at triple-zeta cost with the coupling that the additive scheme lacks; reproduces the published F12a/F12b values.",
    limits="Closed shell, nonrelativistic; the F12 terms of the singles residual are not included."),
}
