"""Compendium notes: self-consistent field and density functionals (keys = atlas items)."""
NOTES = {
"RHF": dict(
    eq=r"""E &= \sum_{\mu\nu} D_{\mu\nu}\,h_{\mu\nu} + \tfrac12\sum_{\mu\nu\lambda\sigma} D_{\mu\nu}D_{\lambda\sigma}
\big[(\mu\nu|\lambda\sigma) - \tfrac12(\mu\lambda|\nu\sigma)\big] + E_{\mathrm{nuc}},\qquad
\mathbf F\mathbf C = \mathbf S\mathbf C\boldsymbol\varepsilon,\quad D = 2\,C_{\mathrm{occ}}C_{\mathrm{occ}}^{\mathsf T}""",
    how=r"""CATRINA's own SCF (\texttt{catrina.scf\_native}): Fock builds from exact, density-fitted or
Cholesky-decomposed integrals, DIIS extrapolation on the commutator $\mathbf{FDS}-\mathbf{SDF}$, level shift and
damping when DIIS stalls, the orbital energies of the last diagonalization.""",
    pros=r"The reference of every correlated closed-shell method; variational, size-consistent, cheap ($N^4$, $N^3$ with fitting).",
    limits=r"No static correlation: dissociation and near-degenerate states need a multireference method."),
"UHF": dict(
    eq=r"""\mathbf F^\alpha\mathbf C^\alpha = \mathbf S\mathbf C^\alpha\boldsymbol\varepsilon^\alpha,\quad
F^\alpha_{\mu\nu} = h_{\mu\nu} + \sum_{\lambda\sigma}\big[(D^\alpha+D^\beta)_{\lambda\sigma}(\mu\nu|\lambda\sigma)
- D^\alpha_{\lambda\sigma}(\mu\lambda|\nu\sigma)\big]""",
    how=r"Same driver as RHF with two spin densities; $\langle S^2\rangle$ is reported from the overlap of the $\alpha$ and $\beta$ orbitals.",
    pros=r"Open shells at mean-field cost; correct dissociation of single bonds (with spin contamination).",
    limits=r"Not an eigenfunction of $S^2$; spin contamination can bias correlated energies built on it."),
"ROHF": dict(
    eq=r"""E_{\mathrm{ROHF}} = \min_{C}\langle \Phi_{S,M_S=S}|\hat H|\Phi_{S,M_S=S}\rangle,\quad
\text{doubly, singly and unoccupied shells share spatial orbitals}""",
    how=r"PySCF's ROHF (effective Fock operator of Roothaan type) driven by \texttt{catrina-methods rohf}.",
    pros=r"Spin eigenfunction; the reference of RO-MP2 and of high-spin open-shell CC.",
    limits=r"Higher energy than UHF; the effective Fock operator is not unique (orbital energies depend on the choice)."),
"GHF (generalized, spinor)": dict(
    eq=r"""\psi_i(\mathbf r) = \begin{pmatrix}\phi_i^\alpha(\mathbf r)\\ \phi_i^\beta(\mathbf r)\end{pmatrix},\qquad
\mathbf F^{\mathrm{GHF}} = \begin{pmatrix}\mathbf F^{\alpha\alpha} & \mathbf F^{\alpha\beta}\\ \mathbf F^{\beta\alpha} & \mathbf F^{\beta\beta}\end{pmatrix}""",
    how=r"""CATRINA's SCF in the two-component spinor layout; with spin--orbit one-electron operators (X2C,
ZORA, SNSO) it is the two-component relativistic SCF.""",
    pros=r"Spin is not a good quantum number: noncollinear magnetism, spin--orbit coupling in two components.",
    limits=r"Breaks spin symmetry even when it should not; complex arithmetic doubles the cost of UHF."),
"DHF (four-component Dirac-Hartree-Fock)": dict(
    eq=r"""\begin{pmatrix} \mathbf V & c\,\boldsymbol\Pi\\ c\,\boldsymbol\Pi^\dagger & \tfrac{1}{4c^2}\mathbf W - \mathbf T\end{pmatrix}
\begin{pmatrix}\mathbf C^L\\ \mathbf C^S\end{pmatrix} =
\begin{pmatrix}\mathbf S & 0\\ 0 & \tfrac{1}{2c^2}\mathbf T\end{pmatrix}\begin{pmatrix}\mathbf C^L\\ \mathbf C^S\end{pmatrix}\varepsilon,
\quad W_{\mu\nu} = \langle\chi_\mu|(\boldsymbol\sigma\cdot\mathbf p)V(\boldsymbol\sigma\cdot\mathbf p)|\chi_\nu\rangle""",
    how=r"""Own four-component SCF (\texttt{scf\_dirac}) in a restricted-kinetically-balanced basis
($\chi^S = \boldsymbol\sigma\cdot\mathbf p\,\chi^L/2c$), Coulomb, Gaunt or Breit two-electron operator,
point, Gaussian or Fermi nucleus, the $(SS|SS)$ class exact or approximated; positive-energy spinors occupied
(no-pair).""",
    pros=r"Spin--orbit and scalar relativity to all orders: the reference for heavy elements and for every 2c approximation.",
    limits=r"About 30--100 times the cost of RHF; the $(SS|SS)$ integrals dominate (see the Cholesky entry)."),
"RKS / UKS / GKS": dict(
    eq=r"""E[\rho] = T_s + \int v_{\mathrm{ext}}\rho + J[\rho] + E_{\mathrm{xc}}[\rho] ,\qquad
\big(-\tfrac12\nabla^2 + v_{\mathrm{ext}} + v_J + v_{\mathrm{xc}}\big)\phi_i = \varepsilon_i\phi_i,\quad
v_{\mathrm{xc}} = \frac{\delta E_{\mathrm{xc}}}{\delta\rho}""",
    how=r"CATRINA's SCF with the exchange--correlation potential integrated on Becke--Treutler grids by PySCF's \texttt{numint} (functionals from libxc).",
    pros=r"Correlation at mean-field cost; good geometries and energetics for most of the periodic table.",
    limits=r"Self-interaction and delocalization errors; results depend on the functional."),
"DKS (four-component Kohn-Sham)": dict(
    eq=r"""E_{\mathrm{xc}}[\rho, \mathbf m],\qquad \rho = \psi^\dagger\psi,\quad \mathbf m = \psi^\dagger\boldsymbol\Sigma\psi
\ \ (\text{noncollinear}),\qquad \hat h^{\mathrm{D}} = c\,\boldsymbol\alpha\cdot\mathbf p + \beta c^2 + v_{\mathrm{ext}} + v_J + v_{\mathrm{xc}}""",
    how=r"The four-component SCF with the exchange--correlation of the four-component density and spin magnetization (collinear in the SCF; the multicollinear kernel of mcfun in response).",
    pros=r"Spin--orbit to all orders with DFT-quality correlation for heavy elements.",
    limits=r"No relativistic exchange--correlation functional is used (nonrelativistic functionals of the 4c density)."),
"ROKS": dict(
    eq=r"E_{\mathrm{ROKS}} = \min E_{\mathrm{KS}}[\rho^\alpha,\rho^\beta]\ \text{ with spin-restricted orbitals}",
    how=r"PySCF's ROKS driven by \texttt{catrina-methods roks}.",
    pros=r"Spin-pure Kohn--Sham determinant for high-spin states.",
    limits=r"The same nonuniqueness of the effective Fock operator as ROHF."),
"LDA, GGA, meta-GGA, hybrids, range-separated hybrids": dict(
    eq=r"""E_{\mathrm{xc}} = \int f(\rho, \nabla\rho, \tau)\,d\mathbf r + a_x E_x^{\mathrm{HF}}
+ b\,E_x^{\mathrm{HF,lr}}[\omega],\qquad \frac{1}{r_{12}} = \frac{\operatorname{erfc}(\omega r_{12})}{r_{12}} + \frac{\operatorname{erf}(\omega r_{12})}{r_{12}}""",
    how=r"Any libxc functional by name; the exact-exchange fraction and range separation are taken from libxc and applied in the Fock build.",
    pros=r"Jacob's ladder from LDA to range-separated hybrids in one code path.",
    limits=r"Meta-GGAs need finer grids; no self-interaction correction schemes."),
"Double hybrids (B2PLYP, DSD-*)": dict(
    eq=r"E = E_{\mathrm{KS}}[a_x, a_c] + c_{\mathrm{os}}E^{(2)}_{\mathrm{os}} + c_{\mathrm{ss}}E^{(2)}_{\mathrm{ss}},\qquad E^{(2)}_{\mathrm{os}} = -\sum_{ij}\sum_{ab}\frac{(ia|jb)^2}{\varepsilon_a+\varepsilon_b-\varepsilon_i-\varepsilon_j}",
    how=r"Hybrid KS orbitals and energies, then the MP2-like term (\texttt{correlation.double\_hybrid\_pt2}) with the functional's opposite- and same-spin scalings.",
    pros=r"Highest rung of standard DFT; thermochemistry close to CCSD(T) at MP2 cost.",
    limits=r"Basis-set dependence of MP2; the $N^5$ step."),
"Dispersion D3(0/BJ/M/OP, ATM), D4": dict(
    eq=r"E_{\mathrm{disp}} = -\sum_{A<B}\sum_{n=6,8} s_n\frac{C_n^{AB}}{R_{AB}^n}f_{\mathrm{damp},n}(R_{AB}) + E_{\mathrm{ATM}},\quad f^{\mathrm{BJ}}_n = \frac{R^n}{R^n + (a_1R_0^{AB}+a_2)^n}",
    how=r"simple-dftd3 and dftd4 through pyscf-dispersion, with the functional's published parameters.",
    pros=r"London dispersion at negligible cost; D4 adds charge-dependent $C_6$.",
    limits=r"Empirical; no many-body polarization beyond the three-body ATM term."),
"Spin-DFT": dict(
    eq=r"E_{\mathrm{xc}}[\rho_\alpha,\rho_\beta],\qquad v_{\mathrm{xc}}^\sigma = \delta E_{\mathrm{xc}}/\delta\rho_\sigma",
    how=r"UKS (the same entry).",
    pros=r"Open shells and magnetic states in DFT.",
    limits=r"Spin contamination of the KS determinant has no rigorous meaning."),
"Maximum-overlap method (core holes, Delta-SCF)": dict(
    eq=r"""\text{occupy } k = \arg\max_j \sum_{i\in\mathrm{occ}}|\langle\phi_i^{\mathrm{old}}|S|\phi_j^{\mathrm{new}}\rangle|^2,\qquad
\mathrm{BE} = E(N-1,\text{core hole}) - E(N)""",
    how=r"PySCF's MOM keeps the core hole through the SCF; \texttt{catrina-methods xps} takes the energy difference.",
    pros=r"Core binding energies with orbital relaxation (much better than Koopmans).",
    limits=r"Variational collapse is possible; no relativistic core-hole shift unless a relativistic Hamiltonian is chosen."),
"Initial guesses (minao, SAP, Hueckel, atom)": dict(
    eq=r"\mathbf F^{(0)} = \mathbf h + \mathbf V_{\mathrm{SAP}}\ \ \text{or}\ \ \mathbf D^{(0)} = \bigoplus_A \mathbf D_A^{\mathrm{atom}}",
    how=r"The guess sets the first density: superposition of atomic potentials (SAP), of atomic densities (atom, minao) or an extended-Hueckel Fock matrix.",
    pros=r"A good start avoids wrong SCF solutions and saves iterations, above all for heavy elements.",
    limits=r"No guess guarantees the lowest solution; check the stability or try several."),
"Density fitting, Cholesky, seminumerical exchange": dict(
    eq=r"""(\mu\nu|\lambda\sigma) \approx \sum_{PQ}(\mu\nu|P)[\mathbf V^{-1}]_{PQ}(Q|\lambda\sigma),\qquad
(\mu\nu|\lambda\sigma) \approx \sum_{K} L^K_{\mu\nu}L^K_{\lambda\sigma}\ \ (\text{error}\le\tau)""",
    how=r"Density fitting with the RI basis of the orbital basis; pivoted Cholesky decomposition with a stated threshold (also of the four-component $(LL|LL)$, $(LL|SS)$, $(SS|SS)$ classes); integral stores on disk when memory is short.",
    pros=r"Memory from $N^4$ to $N^3$ and faster Fock builds; Cholesky has a rigorous error bound.",
    limits=r"Fitting errors of about 50 microhartree per atom (DF); seminumerical exchange is grid-dependent."),
"SCF convergence safeguards (level shift, damping, DIIS reset, rescue)": dict(
    eq=r"\mathbf F \to \mathbf F + \lambda\,\mathbf S(\mathbf 1 - \tfrac12\mathbf D\mathbf S),\qquad \mathbf D^{(k+1)} \to (1-\beta)\mathbf D^{(k+1)} + \beta\mathbf D^{(k)}",
    how=r"When the error stalls or oscillates, CATRINA raises the level shift, damps, restarts DIIS, and as a last resort restarts from another guess; every action is written in the log.",
    pros=r"Difficult cases (transition metals, 4c DKS of heavy dimers) converge without user tuning.",
    limits=r"A converged SCF is not necessarily the lowest; the log says which safeguards acted."),
}
