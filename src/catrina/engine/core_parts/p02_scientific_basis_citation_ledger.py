# CATRINA engine, part p02_scientific_basis_citation_ledger: SCIENTIFIC BASIS / CITATION LEDGER
# Executed by catrina/engine/core.py into the namespace of catrina.engine.core (original lines 738-2243 of the single-file engine); not a module of its own. Edit it as part of core.
from __future__ import annotations

# -----------------------------------------------------------------------------
# SCIENTIFIC BASIS / CITATION LEDGER
# -----------------------------------------------------------------------------
# Every non-trivial methodological choice is linked here to the
# primary source, official documentation, or foundational text that defines the
# mathematical/computational idea.  The audit artifacts copy this registry verbatim
# so that a result is never detached from the literature basis that motivated it.
#
# [REF-PYSCF-X2C] PySCF SpinOrbitalX2CHelper: 2c X2C including spin-free and
# spin-dependent terms; documented xuncontract/get_xmol behavior; J/K explicitly
# non-relativistic (no SSO/SOO).
# https://pyscf.org/pyscf_api_docs/pyscf.x2c.html
# https://pyscf.org/_modules/pyscf/x2c/x2c.html
#
# [REF-PYSCF-GTO-GRID] PySCF eval_gto: derivative component layouts and non0tab
# shell-screening interface for grid AO evaluation.
# https://pyscf.org/pyscf_api_docs/pyscf.gto.html
# https://pyscf.org/_modules/pyscf/gto/eval_gto.html
#
# [REF-PYSCF-SPINOR-GRAD-KERNEL] Official PySCF eval_gto implementation: spinor
# evaluators return (2,*,N,nao) for derivative operators; GTOval_spinor_deriv1
# has four components [value,x,y,z], while GTOval_ipsp_spinor has three
# Cartesian derivative components. This contract is enforced by the DHF 4c
# fused-gradient regression audit below.
# https://pyscf.org/_modules/pyscf/gto/eval_gto.html
#
# [REF-ORCA-2JSON] ORCA 6.0 manual, §7.58: 1e/relativistic 1e/2e AO/MO/RI
# export, FullTrafo/OrbWin semantics, Vaux, JSON/BSON configuration.
# https://www.faccts.de/docs/orca/6.0/manual/contents/detailed/orca_2json.html
#
# [REF-BADER-1990] R. F. W. Bader, Atoms in Molecules: A Quantum Theory,
# Oxford University Press (1990).
# https://academic.oup.com/book/53229
#
# [REF-RODRIGUEZ-2009] J. I. Rodríguez et al., J. Comput. Chem. 30, 1082–1092
# (2009), DOI 10.1002/jcc.21134: grid partition by steepest-density-ascent,
# cellular acceleration, and QTAIM atomic properties.
# https://onlinelibrary.wiley.com/doi/10.1002/jcc.21134
#
# [REF-SIKKEMA-2009] J. Sikkema, L. Visscher, T. Saue, M. Iliaš,
# J. Chem. Phys. 131, 124116 (2009), DOI 10.1063/1.3239505: molecular mean-field
# strategy, 4c reference first and 2c transformation afterward for correlated work.
# https://pubmed.ncbi.nlm.nih.gov/19791861/
#
# [REF-LIU-CHENG-2018] J. Liu, L. Cheng, J. Chem. Phys. 148, 144108 (2018),
# DOI 10.1063/1.5023750: SOX2CAMF, X2C 1e + Coulomb 2e + AMF two-electron SOC;
# no molecular relativistic 2e integrals required for the mean-field approximation.
# https://pubmed.ncbi.nlm.nih.gov/29655325/
#
# [REF-LIU-SHEN-ASTHANA-CHENG-2018] J. Liu, Y. Shen, A. Asthana, L. Cheng,
# J. Chem. Phys. 148, 034106 (2018), DOI 10.1063/1.5009177: two-component
# relativistic CCSD/CCSD(T) using mean-field spin-orbit integrals.
# https://doi.org/10.1063/1.5009177
#
# [REF-KNECHT-2022] S. Knecht, M. Repisky, H. J. A. Jensen, T. Saue,
# J. Chem. Phys. 157, 114106 (2022), DOI 10.1063/5.0095112: amfX2C/eamfX2C
# and two-electron picture-change corrections.
# https://pubmed.ncbi.nlm.nih.gov/36137811/
#
# [REF-ZHANG-2024] C. Zhang, K. A. Peterson, K. G. Dyall, L. Cheng, A new computational
# framework for spinor-based relativistic exact two-component calculations using
# contracted basis functions, J. Chem. Phys. 161(5), 054105 (2024); arXiv:2405.04008:
# generally contracted X2CAMF basis sets with separate (j-adapted) contraction
# coefficients for j = l +/- 1/2; contraction treated as a SOC representation
# design variable rather than merely a memory optimization.
# https://arxiv.org/abs/2405.04008
#
# [REF-CHENG-2026] X. Wang, S. Wang, Y. Wu, L. Cheng, Relativistic complete active space
# self-consistent-field method with a hierarchy of exact two-component Hamiltonians,
# J. Chem. Theory Comput. 22(8), 3988 (2026); arXiv:2602.24236: X2C-1e, X2CMMF,
# X2CMP, X2CAMF and X2Ccorr (fluctuation-potential picture-change correction,
# spin-spin coupling), with QED corrections reported separately.
# https://arxiv.org/abs/2602.24236
#
# [REF-DORMAND-PRINCE-1980] Dormand & Prince 1980 embedded RK5(4) reference integrator for local error control.
# [REF-LINUX-PSS] Linux procfs PSS/smaps_rollup proportional memory accounting.
# [REF-H5PY-MULTIPROCESS] h5py multiprocessing guidance: open HDF5 independently in each process; opening before fork may cause issues.
# [REF-LINUX-CGROUP-MEMORY] Linux cgroup v1/v2 memory.current/memory.max job memory accounting.
#
# [REF-PYSCF-GCCSD] PySCF GCCSD/GCCSD-RDM source and API: AO-representation
# correlated 1-RDM and GHF/GCCSD(T) implementation.
# https://pyscf.org/_modules/pyscf/cc/gccsd.html
# https://pyscf.org/_modules/pyscf/cc/gccsd_rdm.html
#
# [REF-PYSCF-GMP2] PySCF GMP2 interface: GHF -> GMP2 route.
# https://pyscf.org/_modules/pyscf/mp.html

# [REF-HELLMANN-FEYNMAN-2025] Hellmann-Feynman theorem (R. P. Feynman, Forces in
# molecules, Phys. Rev. 56, 340 (1939)): dE/dlambda = <dH/dlambda> for a variational
# state; used here only as a response interpretation aid for the lambda scan, not as
# a substitute for a finite-difference validation.  (The key keeps its historical name.)
# https://doi.org/10.1103/PhysRev.56.340

#
# [REF-AIMALL-CPSEARCH] AIMAll version history and AIMQB manual (version 19.10.12): CP
# connectivity search options (basic/moderate/...) and repeated robustness improvements of
# the CP and RCP-to-BCP connectivity searches.  The pair-directed seed stages used here follow
# what AIMAll CP-search output shows; neither a damped Newton solver nor pair-line searches
# are documented by AIMAll, so they are our design.  Acceptance remains QTAIM/Hessian/
# Poincare-Hopf based.
# https://aim.tkgristmill.com/versionhistory.html
# https://aim.tkgristmill.com/manual/aimqb/aimqb.html
#
# [REF-RADON-1948] J. Radon, Zur mechanischen Kubatur, Monatsh. Math. 52, 286-300 (1948):
# the 7-point degree-5 rule on a triangle used on each spherical triangle of the adaptive
# label-PROAIM angular rule.  https://doi.org/10.1007/BF01525334
# [REF-LI-JIAO-2023] Y. Li, X. Jiao, ARPIST: Provably accurate and stable numerical
# integration over spherical triangles, J. Comput. Appl. Math. 420, 114822 (2023): the
# radial projection of a flat triangle onto its spherical triangle and its Jacobian.
# https://doi.org/10.1016/j.cam.2022.114822
# [REF-BECKE-1988] A. D. Becke, A multicenter numerical integration scheme for polyatomic
# molecules, J. Chem. Phys. 88, 2547-2553 (1988): fuzzy-cell partition of the all-space grid
# used by the closure completion (PySCF Grids).  https://doi.org/10.1063/1.454033
# [REF-TREUTLER-AHLRICHS-1995] O. Treutler, R. Ahlrichs, Efficient molecular numerical
# integration schemes, J. Chem. Phys. 102, 346-354 (1995): radial grids of PySCF Grids.
# https://doi.org/10.1063/1.469408

SCIENTIFIC_CITATIONS = {
    "REF-BECKE-1988": {
        "type": "journal_article",
        "citation": "A. D. Becke, A multicenter numerical integration scheme for polyatomic molecules, J. Chem. Phys. 88, 2547-2553 (1988).",
        "doi": "10.1063/1.454033",
        "used_for": ["fuzzy-cell partition of the all-space molecular grid of the label-PROAIM closure completion"],
    },
    "REF-TREUTLER-AHLRICHS-1995": {
        "type": "journal_article",
        "citation": "O. Treutler, R. Ahlrichs, Efficient molecular numerical integration schemes, J. Chem. Phys. 102, 346-354 (1995).",
        "doi": "10.1063/1.469408",
        "used_for": ["radial grids of the PySCF molecular grid used by the closure completion"],
    },
    "REF-RADON-1948": {
        "type": "journal_article",
        "citation": "J. Radon, Zur mechanischen Kubatur, Monatsh. Math. 52, 286-300 (1948).",
        "doi": "10.1007/BF01525334",
        "used_for": ["7-point degree-5 triangle rule of the adaptive spherical-triangle angular quadrature (label-PROAIM)"],
    },
    "REF-LI-JIAO-2023": {
        "type": "journal_article",
        "citation": "Y. Li, X. Jiao, ARPIST: Provably accurate and stable numerical integration over spherical triangles, J. Comput. Appl. Math. 420, 114822 (2023).",
        "doi": "10.1016/j.cam.2022.114822",
        "used_for": ["radial projection of flat triangles onto spherical triangles and its solid-angle Jacobian"],
    },
    "REF-PYSCF-X2C": {
        "type": "official_software_documentation",
        "citation": "PySCF X2C API and source: SpinOrbitalX2CHelper, xuncontract/get_xmol, get_hcore, get_jk.",
        "urls": [
            "https://pyscf.org/pyscf_api_docs/pyscf.x2c.html",
            "https://pyscf.org/_modules/pyscf/x2c/x2c.html",
        ],
        "used_for": ["x2c contracted/uncontracted audit", "spin-free/SOC decomposition", "lambda scaling Hamiltonian construction"],
    },
    "REF-PYSCF-GTO-GRID": {
        "type": "official_software_documentation",
        "citation": "PySCF eval_gto API and source: derivative component layouts and non0tab shell screening for grid AO evaluation.",
        "urls": ["https://pyscf.org/pyscf_api_docs/pyscf.gto.html", "https://pyscf.org/_modules/pyscf/gto/eval_gto.html"],
        "used_for": ["AO evaluation on QTAIM grids and rays"],
    },
    "REF-PYSCF-SPINOR-GRAD-KERNEL": {
        "type": "official_software_source",
        "citation": "PySCF eval_gto source: spinor evaluators return (2,*,N,nao); GTOval_spinor_deriv1 has components [value,x,y,z], GTOval_ipsp_spinor three Cartesian derivative components.",
        "url": "https://pyscf.org/_modules/pyscf/gto/eval_gto.html",
        "used_for": ["4c fused-gradient kernel layout contract"],
    },
    "REF-HELLMANN-FEYNMAN-2025": {
        "type": "journal_article",
        "citation": "Hellmann-Feynman theorem: R. P. Feynman, Forces in molecules, Phys. Rev. 56, 340 (1939). (The key keeps its historical name.)",
        "url": "https://doi.org/10.1103/PhysRev.56.340",
        "used_for": ["interpretation of the lambda-scaled SOC response scan (diagnostic only)"],
    },
    "REF-ORCA-2JSON": {
        "type": "official_software_documentation",
        "citation": "ORCA 6.0 Manual, §7.58 orca_2json.",
        "urls": ["https://www.faccts.de/docs/orca/6.0/manual/contents/detailed/orca_2json.html"],
        "used_for": ["integral export profiles", "1elIntegralsRel semantics", "AO_PQRS/RI representations", "FullTrafo/OrbWin isolation"],
    },
    "REF-BADER-1990": {
        "type": "book",
        "citation": "R. F. W. Bader, Atoms in Molecules: A Quantum Theory, Oxford University Press (1990).",
        "doi": "10.1093/oso/9780198551683.001.0001",
        "used_for": ["QTAIM basin/critical-point conceptual definitions"],
    },
    "REF-TANG-2009": {
        "type": "journal_article",
        "citation": "W. Tang, E. Sanville, G. Henkelman, J. Phys.: Condens. Matter 21, 084204 (2009), DOI 10.1088/0953-8984/21/8/084204.",
        "url": "https://pubmed.ncbi.nlm.nih.gov/21817356/",
        "used_for": ["grid-point ascent terminated at previously assigned seeds", "linear-scaling grid-based basin assignment", "continuous/off-grid path representation"],
    },
    "REF-CHEVREAU-PILME-2023": {
        "type": "journal_article",
        "citation": "H. Chevreau, J. Pilmé, Promising insights in parallel grid-based algorithms for quantum chemical topology, J. Comput. Chem. 44, 1505-1516 (2023), DOI 10.1002/jcc.27105.",
        "url": "https://onlinelibrary.wiley.com/doi/10.1002/jcc.27105",
        "used_for": ["density-ordered near-grid acceleration", "mixed-near-grid basin assignment", "local-neighbor acceleration with off-grid boundary treatment"],
    },
    "REF-RODRIGUEZ-2009": {
        "type": "journal_article",
        "citation": "J. I. Rodríguez et al., J. Comput. Chem. 30, 1082–1092 (2009), DOI 10.1002/jcc.21134.",
        "url": "https://onlinelibrary.wiley.com/doi/10.1002/jcc.21134",
        "used_for": ["steepest-ascent grid basin assignment", "cellular/off-grid acceleration"],
    },
    "REF-AIMALL-BASIN-INTEGRATION": {
        "type": "official_software_documentation",
        "citation": "AIMAll AIMQB manual (version 19.10.12): Auto/Proaim/Promega (1st and 5th order) basin integration, IAS mesh (maximum spacing 10 % above target), Beta sphere inner region, outer angular quadrature Auto (GS4 start), maximum integration radius (default 13 au) and problem-atom recalculation.",
        "url": "https://aim.tkgristmill.com/manual/aimqb/aimqb.html",
        "used_for": ["IAS-first basin integration architecture", "ray/IAS intersections", "Beta-sphere inner region", "Auto per-atom escalation", "Promega problem-atom fallback", "atomic Lagrangian L(A) quadrature/zero-flux convergence"],
    },
    "REF-AIMALL-CPSEARCH": {
        "type": "official_software_documentation",
        "citation": "AIMAll version history and AIMQB manual (version 19.10.12): CP connectivity search options and robustness improvements of the CP/RCP-to-BCP searches; the pair-directed seed stages here are our design, guided by AIMAll CP-search output.",
        "urls": [
            "https://aim.tkgristmill.com/versionhistory.html",
            "https://aim.tkgristmill.com/manual/aimqb/aimqb.html",
        ],
        "used_for": ["pair-directed BCP recovery seeds", "damped Newton CP-search robustness", "CP-search diagnostics"],
    },
    "REF-SIKKEMA-2009": {
        "type": "journal_article",
        "citation": "J. Sikkema et al., J. Chem. Phys. 131, 124116 (2009), DOI 10.1063/1.3239505.",
        "url": "https://pubmed.ncbi.nlm.nih.gov/19791861/",
        "used_for": ["4c-reference-first molecular mean-field philosophy", "correlated relativistic roadmap"],
    },
    "REF-LIU-CHENG-2018": {
        "type": "journal_article",
        "citation": "J. Liu, L. Cheng, J. Chem. Phys. 148, 144108 (2018), DOI 10.1063/1.5023750.",
        "url": "https://pubmed.ncbi.nlm.nih.gov/29655325/",
        "used_for": ["SOX2CAMF", "AMF two-electron SOC strategy", "mean-field 2e-SOC without molecular relativistic 2e integrals"],
    },
    "REF-LIU-SHEN-ASTHANA-CHENG-2018": {
        "type": "journal_article",
        "citation": "J. Liu, Y. Shen, A. Asthana, L. Cheng, J. Chem. Phys. 148, 034106 (2018), DOI 10.1063/1.5009177.",
        "url": "https://doi.org/10.1063/1.5009177",
        "used_for": ["two-component SO-CCSD/CCSD(T) roadmap", "mean-field spin-orbit integrals in correlated calculations"],
    },
    "REF-KNECHT-2022": {
        "type": "journal_article",
        "citation": "S. Knecht et al., J. Chem. Phys. 157, 114106 (2022), DOI 10.1063/5.0095112.",
        "url": "https://pubmed.ncbi.nlm.nih.gov/36137811/",
        "used_for": ["amfX2C/eamfX2C", "two-electron picture-change corrections"],
    },
    "REF-ZHANG-2024": {
        "type": "journal_article_preprint_record",
        "citation": "C. Zhang, K. A. Peterson, K. G. Dyall, L. Cheng, A new computational framework for spinor-based relativistic exact two-component calculations using contracted basis functions, J. Chem. Phys. 161(5), 054105 (2024); arXiv:2405.04008.",
        "url": "https://arxiv.org/abs/2405.04008",
        "used_for": ["spin-orbit-adapted j-contracted X2C basis strategy"],
    },
    "REF-CHENG-2026": {
        "type": "journal_article",
        "citation": "X. Wang, S. Wang, Y. Wu, L. Cheng, Relativistic complete active space self-consistent-field method with a hierarchy of exact two-component Hamiltonians, J. Chem. Theory Comput. 22(8), 3988 (2026); arXiv:2602.24236.",
        "url": "https://arxiv.org/abs/2602.24236",
        "used_for": ["X2C hierarchy (X2C-1e, X2CMMF, X2CMP, X2CAMF, X2Ccorr)", "2e-SOC/picture-change roadmap"],
    },
    "REF-PYSCF-GCCSD": {
        "type": "official_software_source",
        "citation": "PySCF GCCSD/GCCSD-RDM documented implementation.",
        "urls": ["https://pyscf.org/_modules/pyscf/cc/gccsd.html", "https://pyscf.org/_modules/pyscf/cc/gccsd_rdm.html"],
        "used_for": ["correlated 1-RDM AO representation", "GCCSD/GCCSD(T) foundation"],
    },
    "REF-DORMAND-PRINCE-1980": {
        "type": "journal_article",
        "citation": "J. R. Dormand, P. J. Prince, J. Comput. Appl. Math. 6, 19-26 (1980), DOI 10.1016/0771-050X(80)90013-3.",
        "url": "https://doi.org/10.1016/0771-050X(80)90013-3",
        "used_for": ["embedded RK5(4) reference validation of adaptive gradient-path integration"],
    },
    "REF-LINUX-PSS": {
        "type": "official_os_documentation",
        "citation": "Linux kernel proc filesystem documentation: PSS and /proc/PID/smaps_rollup.",
        "url": "https://docs.kernel.org/filesystems/proc.html",
        "used_for": ["proportional memory accounting under fork/CoW", "worker residency telemetry"],
    },
    "REF-LINUX-CGROUP-MEMORY": {
        "type": "official_os_documentation",
        "citation": "Linux kernel proc/cgroup memory controls: memory.max and memory.current for cgroup v2, with analogous cgroup v1 memory limits/usage.",
        "url": "https://docs.kernel.org/admin-guide/cgroup-v2.html",
        "used_for": ["job/container memory budget hardening"],
    },
    "REF-H5PY-MULTIPROCESS": {
        "type": "official_software_documentation",
        "citation": "h5py documentation: parallel read access should open files independently in each process; opening before fork may cause issues.",
        "url": "https://docs.h5py.org/en/stable/mpi.html",
        "used_for": ["HDF5 pre-fork safety guard", "process-local cache reads"],
    },
    "REF-LOWDIN-1956": {
        "type": "journal_article",
        "citation": "P.-O. Löwdin and H. Shull, Phys. Rev. 101, 1730 (1956), Natural Orbitals in the Quantum Theory of Two-Electron Systems, DOI 10.1103/PhysRev.101.1730.",
        "url": "https://doi.org/10.1103/PhysRev.101.1730",
        "used_for": ["natural-orbital definition", "natural occupation eigenvalues of the first-order density matrix"],
    },
    "REF-NATURAL-ORBITAL-METRIC": {
        "type": "journal_article",
        "citation": "P.-O. Löwdin, On the non-orthogonality problem connected with the use of atomic wave functions in the theory of molecules and crystals, J. Chem. Phys. 18, 365-375 (1950): symmetric orthogonalization S^(-1/2); natural orbitals of an AO density matrix follow from S^(1/2) D S^(1/2).",
        "url": "https://doi.org/10.1063/1.1747632",
        "used_for": ["AO metric transformation of the 1-RDM", "S^(1/2) D S^(1/2) natural-orbital construction"],
    },
    "REF-NONORTHOGONAL-METRIC-PROJECTION": {
        "type": "mathematical_method",
        "citation": "Metric-orthogonal projectors in a non-orthogonal basis: P = C C^† S with C^† S C = 1 satisfies P^2 = P and S P = P^† S (elementary linear algebra); projections and partitioning in non-orthogonal bases are discussed by M. Soriano and J. J. Palacios, Phys. Rev. B 90, 075128 (2014).",
        "url": "https://doi.org/10.1103/PhysRevB.90.075128",
        "used_for": ["positive-energy 4c->2c projector construction", "S-metric projection diagnostics", "retained-subspace electron-number invariant"],
    },
    "REF-PYSCF-GMP2": {
        "type": "official_software_source",
        "citation": "PySCF GMP2/GHF interface.",
        "url": "https://pyscf.org/_modules/pyscf/mp.html",
        "used_for": ["GMP2 foundation"],
    },
    "REF-HUTCHEON-TEALE-2022": {
        "type": "journal_article",
        "citation": "M. J. Hutcheon, A. M. Teale, J. Chem. Theory Comput. 18, 6077-6091 (2022), DOI 10.1021/acs.jctc.2c00649.",
        "url": "https://pubs.acs.org/doi/10.1021/acs.jctc.2c00649",
        "used_for": ["arbitrary-grid neighborhood graph acceleration", "O(N log N) graph topology strategy"],
    },
}

TWO_ELECTRON_SOC_ROADMAP = {
    "none": {
        "status": "implemented_as_current_baseline",
        "hamiltonian_level": "X2C-1e spin-dependent + nonrelativistic Coulomb J/K",
        "claims": ["1e-SOC only", "no 2e-SOC", "no 2e picture-change correction"],
        "scientific_basis": ["REF-PYSCF-X2C"],
    },
    "somf_amfi": {
        "status": "roadmap_not_implemented",
        "hamiltonian_level": "X2C-1e + Coulomb 2e + atomic mean-field 2e-SOC (SOX2CAMF/SOMF-like)",
        "requirements": ["atomic 4c mean-field SOC data", "molecular AO->2c SOC mapping", "consistent density-dependent mean-field contraction"],
        "scientific_basis": ["REF-LIU-CHENG-2018"],
    },
    "mmf": {
        "status": "roadmap_not_implemented",
        "hamiltonian_level": "molecular mean-field 4c-first -> 2c transformed relativistic correlation",
        "requirements": ["4c reference", "two-electron interaction transformation/projection", "positive-energy correlated Hamiltonian"],
        "scientific_basis": ["REF-SIKKEMA-2009"],
    },
    "amfx2c": {
        "status": "roadmap_not_implemented",
        "hamiltonian_level": "X2C with mean-field two-electron picture-change corrections",
        "requirements": ["atomic mean-field PCE matrices", "SCF-model-specific correction assembly"],
        "scientific_basis": ["REF-KNECHT-2022"],
    },
    "explicit_2e_soc": {
        "status": "roadmap_not_implemented",
        "hamiltonian_level": "explicit molecular two-electron SOC operator",
        "requirements": ["validated molecular 2e-SOC integral/provider", "spinor AO ordering/provenance", "2e-SOC contraction/PCE mapping"],
        "scientific_basis": ["REF-LIU-CHENG-2018", "REF-KNECHT-2022"],
    },
    "x2ccorr": {
        "status": "roadmap_not_implemented",
        "hamiltonian_level": "X2C hierarchy including fluctuation-potential picture-change and resolved 2e-SOC/spin-spin/QED contributions",
        "requirements": ["correlation-dependent PCE", "2e-SOC", "spin-spin and QED bookkeeping where enabled"],
        "scientific_basis": ["REF-CHENG-2026"],
    },
}


# [REF-HUTCHEON-TEALE-2022] M. J. Hutcheon, A. M. Teale, J. Chem. Theory Comput. 18, 6077-6091 (2022), DOI 10.1021/acs.jctc.2c00649: arbitrary-grid topological analysis using neighborhood graphs; O(N log N) graph construction and basin/topology analysis.
# https://pubs.acs.org/doi/10.1021/acs.jctc.2c00649


SCIENTIFIC_CITATIONS_VERSION = "scientific-citation-ledger-v1"


LOG_FILE: Optional[Path] = None
CHECKPOINT_SCHEMA = "qtaim-checkpoint-v3"
IAS_MESH_SCHEMA = "qtaim-ias-mesh-v15-tail-handoff-ray-capture-core-convergence"
ATOMIC_PROPERTIES_SCHEMA = "qtaim-atomic-properties-v7"
QUADRATURE_RECORD_SCHEMA = "qtaim-quadrature-level-v11"
FIELD_EVALUATOR_CONTRACT_SCHEMA = "qtaim-field-evaluator-contract-v1"
MOLECULAR_GRAPH_SCHEMA = "qtaim-molecular-graph-v2"
FINAL_MANIFEST_SCHEMA = "qtaim-final-manifest-v6"
ARTIFACT_LAYOUT_SCHEMA = "qtaim-artifact-layout-v5"
ORCA_INTEGRAL_CACHE_SCHEMA = "orca-integral-cache-v1"
ORCA_INTEGRAL_MANIFEST_SCHEMA = "orca-integral-manifest-v1"

SHELL_MAP_6_0 = {"s":0, "p":1, "d":2, "f":3, "g":4, "h":5, "i":6, "j":7, "k":8}
SHELL_MAP_6_1 = {"s":0, "p":1, "d":2, "f":3, "g":4, "h":5, "i":6, "k":7}
ANGULAR_M_ORDER = lambda l: [0] + sum(([m, -m] for m in range(1, l+1)), [])

def shell_to_l(label: str, orca_version: str = "unknown") -> int:
    """Angular momentum quantum number of an ORCA shell label ('s', 'p', ..., or a digit).

    ORCA 6.1 changed the letters used beyond 'i' (j/k ambiguity), so the ORCA version is
    used to choose the mapping; an ambiguous label raises instead of guessing.
    """
    lab = str(label).strip().lower()
    if lab.isdigit():
        l = int(lab)
        if 0 <= l <= 10:
            return l
    major_minor = None
    m = re.match(r"^(\d+)\.(\d+)", str(orca_version))
    if m:
        major_minor = (int(m.group(1)), int(m.group(2)))
    if major_minor is None and lab in {"j", "k"}:
        raise ValueError("ORCA version is required to disambiguate j/k angular-momentum labels")
    mapping = SHELL_MAP_6_1 if major_minor and major_minor >= (6,1) else SHELL_MAP_6_0
    if lab not in mapping:
        raise ValueError(f"Unsupported/ambiguous ORCA shell label '{label}' for ORCA version {orca_version}")
    return mapping[lab]

DP_A = (
    (),
    (1 / 5,),
    (3 / 40, 9 / 40),
    (44 / 45, -56 / 15, 32 / 9),
    (19372 / 6561, -25360 / 2187, 64448 / 6561, -212 / 729),
    (9017 / 3168, -355 / 33, 46732 / 5247, 49 / 176, -5103 / 18656),
    (35 / 384, 0.0, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84),
)
DP_B5 = (35 / 384, 0.0, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84, 0.0)
DP_B4 = (5179 / 57600, 0.0, 7571 / 16695, 393 / 640, -92097 / 339200,
         187 / 2100, 1 / 40)
GL2_X, GL2_W = np.polynomial.legendre.leggauss(2)  # module constant
GL3_X, GL3_W = np.polynomial.legendre.leggauss(3)


@functools.lru_cache(maxsize=256)
def _qtaim_leggauss_cached(n):
    """Gauss-Legendre nodes/weights on [-1, 1] (read-only arrays, cached by n)."""
    x,w=np.polynomial.legendre.leggauss(int(n))
    x.setflags(write=False); w.setflags(write=False)
    return x,w


def _qtaim_leggauss(n):
    """memoized Gauss-Legendre rule (np.polynomial.legendre.leggauss);
    returns fresh copies, identical values."""
    x,w=_qtaim_leggauss_cached(int(n))
    return x.copy(),w.copy()


DEFAULTS = _make_defaults(_PYSCF_AUTO_THREADS, CHECKPOINT_SCHEMA, IAS_MESH_SCHEMA)


# DEBUG telemetry is always retained in LOG_FILE, but is hidden from the terminal
# during normal production runs. --ias-debug enables it for troubleshooting.
_QTAIM_TERMINAL_DEBUG = False

# Persistent trace dashboard state. The monitor thread is deliberately separated from
# the worker-supervision loop so a long-running worker cannot make the terminal appear
# frozen. All terminal/dashboard writes share this lock with log().
_QTAIM_PROGRESS_LOCK = threading.RLock()
_QTAIM_PROGRESS_MONITOR_STOP = None
_QTAIM_PROGRESS_MONITOR_THREAD = None
_QTAIM_PROGRESS_STATE = None


def _catrina_event(event: str, **fields) -> None:
    """One machine-readable progress line for the CATRINA interface.

    Printed to stdout as ``@@CATRINA {"event": ..., ...}`` (one JSON object per line); the
    interface reads these lines from the engine subprocess.  They do not go to the run log.
    """
    try:
        rec = {"event": str(event), "time": time.time()}
        rec.update({k: (v if isinstance(v, (str, int, float, bool, type(None), list, dict)) else str(v))
                    for k, v in fields.items()})
        sys.stdout.write("@@CATRINA " + json.dumps(rec, default=str) + "\n")
        sys.stdout.flush()
    except Exception:
        pass


def log(message: str, level: str = "INFO") -> None:
    """Write one time-stamped line to the terminal and to the run log file.

    Messages are bounded in length (the full text of an oversized message is saved
    as an evidence file).  Terminal output is coordinated with live progress bars so
    that log lines and progress lines do not interleave.

    Args:
        message: text of the log line.
        level: tag shown in brackets (INFO, OK, WARN, FATAL, QTAIM, ...).
    """
    # Root-level diagnostic bound: no log site may flood terminal/log files with an
    # unbounded Python representation. The full payload is preserved as evidence.
    try:
        message = _qtaim_bounded_failure_text(str(message), category="log_overflow")
    except Exception:
        message = str(message)
    entry = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}][{level}] {message}\n"
    terminal_debug = bool(globals().get("_QTAIM_TERMINAL_DEBUG", False))
    quiet_levels = {"DEBUG", "DEBUG_PATH", "PARALLEL"}
    lock = globals().get("_QTAIM_PROGRESS_LOCK")
    def _emit_terminal():
        trace_active = bool(globals().get("_QTAIM_TRACE_PROGRESS_TTY_ACTIVE", False))
        stage_active = bool(globals().get("_QTAIM_STAGE_PROGRESS_ACTIVE", False))
        cleared = False
        if trace_active:
            prev = str(globals().get("_QTAIM_TRACE_PROGRESS_LAST_TEXT", ""))
            if prev:
                sys.stdout.write("\r" + (" " * len(prev)) + "\r")
            globals()["_QTAIM_TRACE_PROGRESS_LAST_RENDER"] = 0.0
        if stage_active:
            prev = str(globals().get("_QTAIM_STAGE_PROGRESS_LAST_TEXT", ""))
            if prev:
                sys.stdout.write("\r" + (" " * len(prev)) + "\r")
            globals()["_QTAIM_STAGE_PROGRESS_LAST_RENDER"] = 0.0
        print(entry, end="")
    if level not in quiet_levels or terminal_debug:
        if lock is not None:
            with lock:
                _emit_terminal()
        else:
            _emit_terminal()
    if LOG_FILE is not None:
        LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
        with LOG_FILE.open("a", encoding="utf-8") as fh:
            fh.write(entry)


QTAIM_MAX_FATAL_MESSAGE_CHARS = 12000
QTAIM_FATAL_PERSIST_CATEGORY = "runtime_failure"

def _qtaim_persist_unbounded_failure(message: str, *, category: str = QTAIM_FATAL_PERSIST_CATEGORY):
    """Save an oversized diagnostic text to qtaim_failure_artifacts/ and return its location.

    Returns (path, error, sha256, number of characters); the file name contains the
    digest, so identical payloads are written only once.
    """
    raw=str(message)
    digest=hashlib.sha256(raw.encode("utf-8",errors="replace")).hexdigest()
    root=Path(os.environ.get(
        "QTAIM_FAILURE_ARTIFACT_DIR",
        str(Path.cwd()/"qtaim_failure_artifacts")
    ))
    filename=f"{re.sub(r'[^A-Za-z0-9_.-]+','_',str(category))}_{digest[:20]}.txt"
    path=root/filename
    err=None
    try:
        root.mkdir(parents=True,exist_ok=True)
        if not path.exists():
            path.write_text(raw,encoding="utf-8")
    except Exception as exc:
        err=f"{type(exc).__name__}: {exc}"
    return path,err,digest,len(raw)

def _qtaim_bounded_failure_text(message: str, *, limit: int = QTAIM_MAX_FATAL_MESSAGE_CHARS,
                                category: str = QTAIM_FATAL_PERSIST_CATEGORY) -> str:
    """Return ``message`` truncated to ``limit`` characters with a pointer to the full text.

    The complete text is persisted by _qtaim_persist_unbounded_failure so no evidence
    is lost while terminal and log lines stay readable.
    """
    raw=str(message)
    lim=max(2048,int(limit))
    if len(raw)<=lim:
        return raw
    path,err,digest,nchars=_qtaim_persist_unbounded_failure(raw,category=category)
    suffix=(
        "\n[FULL_FAILURE_PAYLOAD_PERSISTED] "
        f"chars={nchars} sha256={digest} evidence_path={path}"
        "\n[TERMINAL_MESSAGE_TRUNCATED_BY_QTAIM_FATAL_BOUND]"
    )
    head=max(256,lim-len(suffix)-1)
    out=raw[:head]+suffix
    if len(out)>lim:
        out=out[:max(1,lim-1)]+"…"
    if err:
        out += f"\n[evidence_write_error={err}]"
    return out

# Log level of fail().  An expected, caught failure (the alternative orientation of an open
# shell that is no separate minimum) is logged as a warning, so that a FATAL line always
# means that the run stopped.
_QTAIM_FAIL_LOG_LEVEL = "FATAL"


def fail(message: str) -> None:
    """Log ``message`` at FATAL level and raise RuntimeError (the standard hard stop)."""
    bounded=_qtaim_bounded_failure_text(str(message))
    log(bounded, _QTAIM_FAIL_LOG_LEVEL)
    raise RuntimeError(bounded)


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    """SHA-256 hex digest of a file, read in 1 MiB chunks."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            block = fh.read(chunk_size)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def _script_sha256() -> Optional[str]:
    """SHA-256 of the engine source: core.py and its parts in load order (provenance record); None if
    unreadable."""
    try:
        h = hashlib.sha256()
        for f in [Path(__file__).resolve()] + [Path(p["file"]) for p in globals().get("ENGINE_PARTS", [])]:
            h.update(f.read_bytes())
        return h.hexdigest()
    except Exception:
        return None


def _numpy_blas_manifest() -> dict:
    """BLAS/LAPACK build information reported by numpy (for the environment record)."""
    out = {}
    try:
        cfg = np.__config__
        for name in ("blas_ilp64_opt_info", "openblas64__info", "blas_opt_info", "lapack_ilp64_opt_info"):
            value = getattr(cfg, name, None)
            if value:
                out[name] = value
    except Exception:
        pass
    return out


def env_manifest() -> dict:
    """Snapshot of the software and hardware environment written into the run artifacts."""
    vm = _qtaim_virtual_memory()
    return {
        "script_version": SCRIPT_VERSION,
        "release_revision": RELEASE_REVISION,
        "script_sha256": _script_sha256(),
        "python": sys.version,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "hostname": platform.node(),
        "pyscf_version": getattr(pyscf, "__version__", "unknown"),
        "scipy_version": getattr(scipy, "__version__", "unknown"),
        "numpy_version": np.__version__,
        "physical_memory_mb": int(vm.total / 2**20),
        "available_memory_mb_at_manifest": int(vm.available / 2**20),
        "cpu_count_logical": os.cpu_count(),
        "cpu_count_physical": psutil.cpu_count(logical=False),
        "blas": _numpy_blas_manifest(),
    }

def normalize_key(s: str) -> str:
    """Lower-case a key and drop non-alphanumerics (tolerant JSON key matching)."""
    return re.sub(r"[^a-z0-9]+", "", str(s).lower())


def recursive_find(obj: Any, targets: Sequence[str], path: str = "") -> List[Tuple[str, Any]]:
    """Find every value in a nested JSON object whose key matches one of ``targets``.

    Key comparison uses normalize_key, so 'S-Matrix', 'SMatrix' and 's_matrix' match.
    Returns a list of (dotted path, value) pairs in document order.
    """
    targetset = {normalize_key(t) for t in targets}
    out: List[Tuple[str, Any]] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            p = f"{path}.{k}" if path else str(k)
            if normalize_key(k) in targetset:
                out.append((p, v))
            out.extend(recursive_find(v, targets, p))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            out.extend(recursive_find(v, targets, f"{path}[{i}]"))
    return out


def as_matrix(value: Any) -> Optional[np.ndarray]:
    """Best-effort conversion of common ORCA JSON matrix encodings."""
    if isinstance(value, np.ndarray):
        arr = np.asarray(value)
    elif isinstance(value, list):
        try:
            arr = np.asarray(value, dtype=float)
        except Exception:
            return None
    elif isinstance(value, dict):
        for key in ("Values", "Matrix", "Data", "Array", "elements"):
            if key in value:
                arr = as_matrix(value[key])
                if arr is not None:
                    break
        else:
            return None
    else:
        return None
    if arr.ndim == 2 and arr.shape[0] == arr.shape[1] and np.all(np.isfinite(arr)):
        return arr.astype(float)
    return None


@dataclass
class SourceOrbitals:
    """Orbitals of the source (ORCA) calculation, used as the initial guess of the 4c SCF.

    Attributes hold the method label, ORCA HF type, MO coefficients/energies/
    occupations, the coefficient layout (RHF/UHF/2c), and the source one-electron
    matrices (S, H, T, V, Fock) when exported.
    """
    method: str
    hftyp: str
    coeff: Any
    energy: Any
    occ: Any
    layout: str
    source_overlap: Optional[np.ndarray]
    source_h: Optional[np.ndarray]
    source_t: Optional[np.ndarray]
    source_v: Optional[np.ndarray]
    source_fock: Optional[np.ndarray]


class QTAIMRuntimeNamespace:
    """Immutable configuration + isolated mutable execution state.

    Public configuration values come from the parsed CLI and are never overwritten;
    runtime-derived values are stored separately. This preserves the historical
    ``args.foo`` API while removing configuration drift from worker snapshots.
    """
    __slots__=("_config","_runtime")
    def __init__(self, config):
        """Store the parsed CLI configuration; runtime attributes start empty."""
        object.__setattr__(self,"_config",dict(config))
        object.__setattr__(self,"_runtime",{})
    @classmethod
    def from_namespace(cls, ns):
        """Build from an argparse.Namespace."""
        return cls(vars(ns))
    def __getattr__(self,name):
        """Runtime attributes shadow configuration values of the same name."""
        if name in self._runtime:
            return self._runtime[name]
        if name in self._config:
            return self._config[name]
        raise AttributeError(name)
    def __setattr__(self,name,value):
        """New attributes always go to the runtime layer; the configuration stays immutable."""
        if name in {"_config","_runtime"}:
            object.__setattr__(self,name,value); return
        self._runtime[name]=value
    def __getstate__(self):
        """Pickle only stable configuration for spawn/forkserver workers.

        Runtime state may contain caches, process-local objects, and partially
        initialized attributes. Serializing it is unnecessary for worker launch
        and, combined with __getattr__, can recurse during forkserver unpickling.
        Workers receive scientific execution state explicitly through PoolGuard.
        """
        return {"_config": dict(self._config)}

    def __setstate__(self, state):
        """Restore a safe worker-facing namespace without invoking __getattr__."""
        config = dict(state.get("_config", {})) if isinstance(state, dict) else {}
        object.__setattr__(self, "_config", config)
        object.__setattr__(self, "_runtime", {})

    def as_namespace(self, include_runtime=True):
        """Plain argparse.Namespace copy (configuration plus, optionally, runtime state)."""
        d=dict(self._config)
        if include_runtime:
            d.update(self._runtime)
        return argparse.Namespace(**d)
    def config_dict(self):
        """Copy of the user configuration."""
        return dict(self._config)
    def runtime_dict(self):
        """Copy of the runtime state."""
        return dict(self._runtime)
    def items(self):
        """Items of configuration merged with runtime state (runtime wins)."""
        d=self.config_dict(); d.update(self._runtime); return d.items()


def _qtaim_clone_namespace(args, include_runtime=True):
    """Return a real argparse.Namespace from either legacy argparse args or QTAIMRuntimeNamespace.

    QTAIMRuntimeNamespace intentionally has no __dict__, so direct vars(args) is invalid.
    All worker/reference-probe clones must pass through this adapter.
    """
    if isinstance(args, QTAIMRuntimeNamespace):
        return args.as_namespace(include_runtime=include_runtime)
    if isinstance(args, argparse.Namespace):
        return argparse.Namespace(**vars(args))
    if hasattr(args, "config_dict") and hasattr(args, "as_namespace"):
        return args.as_namespace(include_runtime=include_runtime)
    try:
        return argparse.Namespace(**vars(args))
    except TypeError as exc:
        raise TypeError(f"Cannot clone QTAIM configuration object of type {type(args).__name__}") from exc


@contextlib.contextmanager
def _qtaim_native_single_thread_context():
    """Temporarily constrain native BLAS/PySCF execution to one thread.

    QTAIM task pools are themselves the parallel layer.  Changing the native thread
    budget only while the pool is active prevents nested 30x30 oversubscription.
    The context is process-local and guarded by the QTAIM pool lock; it is never used
    concurrently with the 4c SCF controller.
    """
    old_native=None
    try:
        if hasattr(lib, "num_threads"):
            old_native=int(lib.num_threads())
            lib.num_threads(1)
    except Exception:
        old_native=None
    ctl=None
    try:
        ctl=_threadpool_limits(limits=1) if _threadpool_limits is not None else contextlib.nullcontext()
        with ctl:
            yield
    finally:
        if old_native is not None:
            try:
                lib.num_threads(int(old_native))
            except Exception:
                pass


_QTAIM_MAIN_THREAD_POLICY_STATE={"applied":False}


def _qtaim_apply_main_native_thread_policy(args, stage="qtaim"):
    """native-thread policy of the main process during the QTAIM phase.

    Every QTAIM kernel that is large enough to profit from parallelism already runs
    in a worker pool whose members are single-threaded; the main process itself
    issues many small field evaluations (1-512 points: gradient-path traces, Newton
    blocks, DP54 lanes).  With 30 OpenMP/BLAS threads per call those small calls are
    dominated by thread start/stop and by spin-waiting of the several BLAS runtimes
    that numpy, scipy and PySCF each load.  The main process therefore runs the QTAIM
    phase with ``qtaim_main_native_threads`` (default 1) native threads.  The 4c
    SCF/X2C stages before it keep the configured thread count.
    """
    n=int(getattr(args,"qtaim_main_native_threads",1) or 0)
    if n<=0 or _QTAIM_MAIN_THREAD_POLICY_STATE.get("applied"):
        return dict(_QTAIM_MAIN_THREAD_POLICY_STATE)
    info={"applied":True,"threads":n,"stage":str(stage)}
    try:
        if hasattr(lib,"num_threads"):
            info["pyscf_threads_before"]=int(lib.num_threads())
            lib.num_threads(n)
    except Exception as exc:
        info["pyscf_error"]=f"{type(exc).__name__}: {exc}"
    try:
        if _threadpool_limits is not None:
            _QTAIM_MAIN_THREAD_POLICY_STATE["_limiter"]=_threadpool_limits(limits=n)
            info["threadpoolctl"]=True
    except Exception as exc:
        info["threadpoolctl_error"]=f"{type(exc).__name__}: {exc}"
    info["blas_control_backend"]=_QTAIM_THREADPOOLCTL_BACKEND
    try:
        info["blas_threads_after"]=_qtaim_blas_thread_state()
    except Exception as exc:
        info["blas_threads_after"]=f"{type(exc).__name__}: {exc}"
    try:
        info["loadavg"]=[round(float(v),2) for v in os.getloadavg()]
    except Exception:
        info["loadavg"]=None
    _QTAIM_MAIN_THREAD_POLICY_STATE.update(info)
    log(f"QTAIM main-process native threads: {n} for the QTAIM phase (pools stay the parallel layer; "
        f"PySCF before={info.get('pyscf_threads_before')}; BLAS control={info.get('blas_control_backend')} "
        f"BLAS threads now={info.get('blas_threads_after')}; loadavg={info.get('loadavg')}; "
        f"set --qtaim-main-native-threads to change)","SYSTEM")
    try:
        _la=info.get("loadavg") or [0.0]
        _ncpu=max(1,int(_qtaim_available_logical_cpus()))
        if float(_la[0])>0.5*_ncpu:
            log(f"QTAIM machine load warning: 1-min load average {float(_la[0]):.1f} on {_ncpu} logical CPUs before the QTAIM phase; "
                "other processes are competing for the cores and all wall times below will be inflated","WARN")
    except Exception:
        pass
    return info


def _qtaim_clone_field_for_worker(field, args):
    """Clone a QTAIM field without sharing mutable production caches.

    Known authoritative field classes are reconstructed from their immutable/state
    inputs.  Unknown fields are shallow-copied and their mutable caches are detached
    when those attributes are present; otherwise the caller must use the serial path.
    """
    try:
        if isinstance(field, PhysicalDensity4C):
            worker=PhysicalDensity4C(field.rep, _qtaim_clone_namespace(args))
            if getattr(field, "_occupied_scalar_factor", None) is not None:
                worker._occupied_scalar_factor=np.ascontiguousarray(field._occupied_scalar_factor)
            worker._occupied_derivatives_enabled=bool(getattr(field,"_occupied_derivatives_enabled",True))
            return worker
    except NameError:
        pass
    try:
        if isinstance(field, DHFPhysicalDensity4C):
            return DHFPhysicalDensity4C(field.mol, np.asarray(field.dm, complex).copy())
    except NameError:
        pass
    try:
        worker=copy.copy(field)
        for name in ("_field_cache", "_density_forensic"):
            if hasattr(worker,name):
                try:
                    setattr(worker,name,copy.deepcopy(getattr(field,name)))
                except Exception:
                    if name=="_field_cache":
                        setattr(worker,name,OrderedDict())
        if hasattr(worker,"_active_forensic_coords"):
            worker._active_forensic_coords=None
        return worker
    except Exception as exc:
        raise TypeError(f"Unsupported non-cloneable QTAIM field: {type(field).__name__}: {exc}") from exc


def _qtaim_thread_local_field_clone(field, args):
    """Return one isolated field clone per QTAIM worker thread.

    Scientific contract:
      * the authoritative field object is unchanged;
      * no mutable field cache is shared between threads;
      * point order and density definition are unchanged.

    Performance contract:
      The previous scalar streaming worker cloned the complete field object for
      every 8192-point block (393 clones for the 3,217,952-point benzene stage).
      ThreadPoolExecutor already reuses its worker threads, so one isolated clone
      per thread removes that O(N_blocks) reconstruction overhead without changing
      the numerical operation performed on any point.
    """
    tls=_QTAIM_PARALLEL_EXECUTION_TLS
    cache=getattr(tls,"field_clone_cache",None)
    if cache is None:
        cache={}
        tls.field_clone_cache=cache
    key=(id(field),str(type(field).__name__))
    clone=cache.get(key)
    if clone is None:
        clone=_qtaim_clone_field_for_worker(field,args)
        cache[key]=clone
    return clone

def _qtaim_clear_thread_local_field_clones():
    """Drop the per-thread field clones created for thread pools of the current thread."""
    tls=_QTAIM_PARALLEL_EXECUTION_TLS
    cache=getattr(tls,"field_clone_cache",None)
    if isinstance(cache,dict):
        cache.clear()
    try:
        delattr(tls,"field_clone_cache")
    except AttributeError:
        pass

def _qtaim_parallel_deterministic_map(items, worker, args, *, stage, max_workers=None):
    """Execute independent tasks with deterministic collection and serial fallback.

    ``worker(item)`` must be side-effect free with respect to shared scientific state.
    The returned list is always ordered by the original item position.  Any executor
    failure discards partial parallel output and reruns the complete job list serially,
    preserving the pre-existing authority rather than accepting a partial result.
    """
    seq=list(items)
    n=len(seq)
    if n<=1:
        return [worker(x) for x in seq], {"enabled":False,"workers":1,"reason":"ONE_OR_ZERO_TASKS","fallback":False,"wall_seconds":0.0}
    requested=max(1,int(max_workers if max_workers is not None else _qtaim_auto_workers(args,n,stage)))
    requested=min(requested,n)
    if requested<=1:
        return [worker(x) for x in seq], {"enabled":False,"workers":1,"reason":"WORKER_CAP_1","fallback":False,"wall_seconds":0.0}
    t0=time.perf_counter()
    outputs=[]
    with _QTAIM_QTAIM_PARALLEL_EXECUTION_LOCK:
        try:
            with _qtaim_native_single_thread_context():
                def _invoke(item):
                    prev_depth=int(getattr(_QTAIM_PARALLEL_EXECUTION_TLS,"depth",0))
                    _QTAIM_PARALLEL_EXECUTION_TLS.depth=prev_depth+1
                    try:
                        return worker(item)
                    finally:
                        _QTAIM_PARALLEL_EXECUTION_TLS.depth=prev_depth
                with ThreadPoolExecutor(max_workers=requested, thread_name_prefix=f"qtaim-{stage}") as ex:
                    futs={ex.submit(_invoke,item):i for i,item in enumerate(seq)}
                    tmp=[]
                    for fut in as_completed(futs):
                        idx=futs[fut]
                        tmp.append((idx,fut.result()))
                    outputs=[x[1] for x in sorted(tmp,key=lambda z:z[0])]
            return outputs,{"enabled":True,"workers":requested,"reason":"PARALLEL","fallback":False,"wall_seconds":time.perf_counter()-t0,"deterministic_order":True}
        except Exception as exc:
            outputs=[]
            for item in seq:
                outputs.append(worker(item))
            return outputs,{"enabled":False,"workers":1,"reason":f"PARALLEL_EXCEPTION:{type(exc).__name__}","fallback":True,"wall_seconds":time.perf_counter()-t0,"deterministic_order":True}


@dataclass(frozen=True)
class RunConfigSnapshot:
    """Immutable, serializable public configuration snapshot for workers."""
    values: Tuple[Tuple[str, Any], ...]

    @classmethod
    def from_namespace(cls, args):
        """Freeze the public, JSON-serializable part of a configuration namespace."""
        source = args.config_dict() if isinstance(args, QTAIMRuntimeNamespace) else vars(args)
        public = {str(k):v for k,v in source.items() if not str(k).startswith("_") and _is_config_value_serializable(v)}
        return cls(tuple(sorted(public.items())))

    def namespace(self):
        """Return the frozen configuration as an argparse.Namespace."""
        return argparse.Namespace(**dict(self.values))

    def as_dict(self):
        """Return the frozen configuration as a dict."""
        return dict(self.values)


def _is_config_value_serializable(value):
    """True if ``value`` is made only of JSON-compatible scalars, lists, tuples and dicts."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return True
    if isinstance(value, (list, tuple)):
        return all(_is_config_value_serializable(v) for v in value)
    if isinstance(value, dict):
        return all(
            isinstance(k, (str, int, float, bool)) and _is_config_value_serializable(v)
            for k, v in value.items()
        )
    return False


DENSITY_AUDIT_SCHEMA = "qtaim-x2c-density-audit-v2-independent-stratified"

@dataclass
class SourceTransfer:
    """Result of mapping the source orbitals onto the PySCF AO basis and the 4c guess.

    Records the AO permutation/sign/scale transform, overlap residuals before/after
    the mapping, metric errors of the source orbitals, the checkpoint used for the
    DHF projection, and the electron-number/time-reversal checks of the 4c guess.
    """
    ao_transform: Any
    ao_signs: List[float]
    ao_scales: List[float]
    overlap_error_before: float
    overlap_error_after: float
    source_metric_error: float
    occupied_metric_error: float
    projection_method: str
    checkpoint: str
    source_density_electron_error: float
    projected_4c_reference_electron_error: float
    checkpoint_projection_roundtrip_residual: float
    time_reversal_residual: float
    full_4c_guess_electron_error: float
    full_4c_guess_idempotency_error: float


@dataclass
class CriticalPoint:
    """A critical point of the electron density (grad rho = 0).

    Attributes:
        cp_type: 'NCP' (nuclear attractor, (3,-3)), 'BCP' (3,-1), 'RCP' (3,+1), 'CCP' (3,+3).
        rank, signature: rank and signature of the Hessian (number of non-zero
            eigenvalues and sum of their signs).
        position: Cartesian coordinates in bohr.
        rho, gradient_norm, laplacian: density, |grad rho| and lap rho at the CP.
        eigenvalues, eigenvectors: Hessian eigenpairs (eigenvectors as columns).
        atoms: bonded atom pair of a BCP (after connectivity) or (atom,) of an NCP.
    """
    cp_type: str
    rank: int
    signature: int
    position: List[float]
    rho: float
    gradient_norm: float
    laplacian: float
    eigenvalues: List[float]
    eigenvectors: List[List[float]]
    atoms: Optional[Tuple[int, int]] = None


_EINSUM_PATH_CACHE = {}


def _cached_einsum_path(Fi, D, Fj):
    """Cache the contraction path for the repeated spinor density contraction.

    NumPy documents that contraction-path search can be amortized across iterative
    evaluations by computing the path once and passing it back to einsum.
    """
    key=(tuple(Fi.shape[1:]), tuple(D.shape), tuple(Fj.shape[1:]))
    path=_EINSUM_PATH_CACHE.get(key)
    if path is None:
        path=np.einsum_path("pab,bc,pac->p", Fi, D, Fj.conj(), optimize="greedy")[0]
        _EINSUM_PATH_CACHE[key]=path
    return path


@dataclass
class DensityRepresentation:
    """The decoupled positive-energy density in both pictures.

    Attributes:
        xmol: PySCF molecule of the representation.
        dm2: 2c (X2C picture) density matrix; overlap2: its metric S2.
        dm4: reconstructed physical 4c density D4 = U dm2 U^H; overlap4: 4c metric S4.
        U: 4c<-2c embedding (U^H S4 U = S2); xmat, rmat: X2C X and R matrices.
        nao_u: number of scalar AOs; contraction: contraction matrix (identity if contracted).
        metric_error, electron_error_2c/4c, idempotency_error_4c, hermiticity_error_2c/4c:
            certificates of the decoupling.
        projection_diagnostics: decoupling and projection certificates (persisted).
    """
    xmol: object
    dm2: np.ndarray
    dm4: np.ndarray
    U: np.ndarray
    nao_u: int
    overlap2: np.ndarray
    overlap4: np.ndarray
    xmat: np.ndarray
    rmat: np.ndarray
    contraction: np.ndarray
    metric_error: float
    electron_error_2c: float
    electron_error_4c: float
    idempotency_error_4c: float
    hermiticity_error_2c: float
    hermiticity_error_4c: float
    projection_diagnostics: Optional[dict] = None


@dataclass(frozen=True)
class GridEvaluationPlan:
    """Immutable grid-evaluation execution plan.

    This object controls only memory/scheduling details. It never changes the
    mathematical grid, AO basis, density, or acceptance criteria.
    """
    level: int
    derivative_order: int
    block_size: int
    bytes_per_point: int
    ao_screening: bool
    ao_screening_cutoff: float


@dataclass(frozen=True)
class GridExecutionContext:
    """Immutable per-level execution context with auditable identity.

    Scientific arrays (coordinates, weights, labels, rho, gradients, properties)
    are level-specific and are never reused through this context. Only execution
    metadata and exact cache identities may be reused.
    """
    level: int
    points: int
    block_size: int
    bytes_per_point: int
    ao_screening: bool
    ao_screening_cutoff: float
    requested_workers: int
    effective_workers: int
    available_mb: float
    parent_rss_mb: float
    emergency_reserve_mb: float
    observed_worker_rss_mb: float
    worker_slot_mb: float
    safety_factor: float
    memory_mode: str
    swap_ratio: float
    created_utc: str
    geometry_hash: str = ""
    basis_hash: str = ""
    grid_hash: str = ""
    identity_hash: Optional[str] = None

    def as_dict(self):
        """Return the execution context as a plain dict."""
        return asdict(self)

def _qtaim_grid_gradient_block_size(n_points, mol, args):
    """Choose a memory-aware rho/gradient block from the stage worker slot."""
    n = max(0, int(n_points))
    level = int(getattr(args, "_qtaim_current_grid_level", getattr(args, "grid_level", 6)))
    bpp = max(2048, int(getattr(args, "qtaim_grid_gradient_bytes_per_point", 8192)))
    cutoff = float(getattr(args, "qtaim_grid_ao_screening_cutoff", 1e-15))
    if n == 0:
        return 1, GridEvaluationPlan(level=level, derivative_order=2, block_size=1,
                                     bytes_per_point=bpp, ao_screening=False,
                                     ao_screening_cutoff=cutoff)
    frac = min(0.70, max(0.20, float(getattr(args, "qtaim_grid_gradient_block_safety_fraction", 0.45))))
    # Requested worker count is based on CPU policy. The residency model then
    # determines the safe worker slot and the block receives only a fraction of
    # that slot so temporary AO arrays have room to coexist.
    usable = _qtaim_usable_qtaim_cpu_slots(args)
    target = max(1, int(math.ceil(float(getattr(args, "qtaim_grid_gradient_cpu_fraction", getattr(args, "qtaim_cpu_fraction", 1.0))) * usable)))
    cap = int(getattr(args, "qtaim_max_workers", 0)) or usable
    requested = max(1, min(target, cap, n))
    mem = _qtaim_memory_residency_model(args, requested, "grid-derivatives")
    block_memory_mb = max(32.0, float(mem["worker_slot_mb"]) * frac)
    desired = int((block_memory_mb * 2**20) / bpp)
    lo = max(512, int(getattr(args, "qtaim_grid_gradient_block_min", 2048)))
    hi = max(lo, int(getattr(args, "qtaim_grid_gradient_block_max", 32768)))
    block = max(lo, min(desired, hi, n))
    nbas = int(getattr(mol, "nbas", 0))
    screening = bool(getattr(args, "qtaim_grid_ao_screening", True)) and (
        nbas >= int(getattr(args, "qtaim_grid_ao_screening_min_nbas", 16))
        and n >= int(getattr(args, "qtaim_grid_ao_screening_min_points", 2048))
    )
    plan = GridEvaluationPlan(level=level, derivative_order=2, block_size=int(block),
                              bytes_per_point=bpp, ao_screening=bool(screening),
                              ao_screening_cutoff=cutoff)
    return int(block), plan


def _qtaim_get_grid_execution_context(level, n_points, mol, args, requested_workers=None):
    """Return a same-level shared GridExecutionContext.

    The context is cached only by the exact requested level and point count.
    Quadrature coordinates, weights and labels remain level-specific scientific
    data and are never reused across different levels by this cache.
    """
    level = int(level)
    n_points = int(n_points)
    cache = getattr(args, "_qtaim_grid_execution_contexts", {})
    if not isinstance(cache, dict):
        cache = {}
    try:
        _, plan = _qtaim_grid_gradient_block_size(n_points, mol, args)
    except Exception:
        plan = GridEvaluationPlan(
            level=level,
            derivative_order=2,
            block_size=max(512, min(n_points, int(getattr(args, "grid_block_size", 512)))),
            bytes_per_point=int(getattr(args, "qtaim_grid_gradient_bytes_per_point", 8192)),
            ao_screening=False,
            ao_screening_cutoff=float(getattr(args, "qtaim_grid_ao_screening_cutoff", 1e-15)),
        )
    req = int(requested_workers) if requested_workers is not None else int(
        getattr(args, "qtaim_workers", 0) or
        max(1, int(math.ceil((float(getattr(args, "qtaim_grid_gradient_cpu_fraction", args.qtaim_cpu_fraction)) *
                              _qtaim_usable_qtaim_cpu_slots(args)))))
    )
    mem = _qtaim_memory_residency_model(args, max(1, req), "grid-derivatives")
    geometry_hash=""
    basis_hash=""
    try:
        if mol is not None:
            geom=np.asarray(mol.atom_coords(),dtype=np.float64)
            geometry_hash=hashlib.sha256(np.ascontiguousarray(geom).tobytes()).hexdigest()
            basis_hash=hashlib.sha256(json.dumps({
                "nbas":int(getattr(mol,"nbas",0)),
                "nao":int(getattr(mol,"nao_nr",lambda:0)()),
                "basis":getattr(mol,"basis",None),
            },sort_keys=True,default=str,separators=(",",":")).encode()).hexdigest()
    except Exception:
        geometry_hash=basis_hash=""
    # Exact grid identity is attached later by the stage once coordinates are known.
    identity_payload = {
        "script_version": SCRIPT_VERSION,
        "level": level,
        "points": n_points,
        "block_size": int(plan.block_size),
        "bytes_per_point": int(plan.bytes_per_point),
        "ao_screening": bool(plan.ao_screening),
        "ao_screening_cutoff": float(plan.ao_screening_cutoff),
        "mol_nbas": int(getattr(mol, "nbas", 0)) if mol is not None else 0,
        "geometry_hash":geometry_hash,
        "basis_hash":basis_hash,
    }
    identity = hashlib.sha256(json.dumps(identity_payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    key = (level, n_points, identity)
    if key in cache:
        ctx = cache[key]
    else:
        ctx_obj = GridExecutionContext(
            level=level,
            points=n_points,
            block_size=int(plan.block_size),
            bytes_per_point=int(plan.bytes_per_point),
            ao_screening=bool(plan.ao_screening),
            ao_screening_cutoff=float(plan.ao_screening_cutoff),
            requested_workers=int(mem["requested_workers"]),
            effective_workers=int(mem["effective_workers"]),
            available_mb=float(mem["available_mb"]),
            parent_rss_mb=float(mem["parent_rss_mb"]) if mem["parent_rss_mb"] is not None else float("nan"),
            emergency_reserve_mb=float(mem["emergency_reserve_mb"]),
            observed_worker_rss_mb=float(mem["observed_worker_rss_mb"]) if mem["observed_worker_rss_mb"] is not None else float("nan"),
            worker_slot_mb=float(mem["worker_slot_mb"]),
            safety_factor=float(mem["safety_factor"]),
            memory_mode=str(mem["mode"]),
            swap_ratio=float(mem["swap_ratio"]),
            created_utc=datetime.now(timezone.utc).isoformat(),
            geometry_hash=geometry_hash,
            basis_hash=basis_hash,
            grid_hash="",
            identity_hash=identity,
        )
        ctx = ctx_obj.as_dict()
        cache[key] = ctx
    args._qtaim_grid_execution_contexts = cache
    args._qtaim_current_grid_execution_context = dict(ctx)
    return dict(ctx)

def _qtaim_grid_ao_screen_equivalence_probe(field, mol, coords, args):
    """Deterministic proof that PySCF non0tab screening preserves rho/gradient.

    This is a performance guard only. The screening path is enabled only when the
    field explicitly accepts non0tab. A strict run aborts if the screened and
    unscreened results differ beyond a tight floating-point threshold.
    """
    if not bool(getattr(args, "qtaim_grid_ao_screening_equivalence_probe", True)):
        return {"enabled": False, "reason": "disabled"}
    nprobe=max(1,int(getattr(args,"qtaim_grid_ao_screening_equivalence_probe_points",16)))
    pts=np.asarray(coords[:nprobe],float)
    if len(pts)==0:
        return {"enabled": False, "reason": "no_points"}
    mask=_qtaim_make_non0tab(mol,pts,args)
    if mask is None:
        return {"enabled": False, "reason": "screening_not_applicable"}
    try:
        r0,g0=field.gradient_values(pts)
        r1,g1=field.gradient_values(pts,non0tab=mask)
    except TypeError:
        return {"enabled": False, "reason": "field_does_not_accept_non0tab"}
    except Exception as exc:
        result={"enabled":True,"PASS":False,"reason":f"{type(exc).__name__}: {exc}"}
        if getattr(args,"strict",False):
            fail(f"Grid AO-screening equivalence probe failed to evaluate: {result}")
        return result
    r0=np.asarray(r0,float); r1=np.asarray(r1,float)
    g0=np.asarray(g0,float); g1=np.asarray(g1,float)
    dr=float(np.max(np.abs(r0-r1))) if r0.size else 0.0
    dg=float(np.max(np.abs(g0-g1))) if g0.size else 0.0
    rs=max(1.0,float(np.max(np.abs(r0))) if r0.size else 1.0)
    gs=max(1.0,float(np.max(np.abs(g0))) if g0.size else 1.0)
    tr=max(1e-12,512*np.finfo(float).eps*rs)
    tg=max(1e-12,1024*np.finfo(float).eps*gs)
    passed=bool(np.isfinite(dr) and np.isfinite(dg) and dr<=tr and dg<=tg)
    result={"enabled":True,"points":int(len(pts)),"rho_max_abs_diff":dr,"gradient_max_abs_diff":dg,
            "rho_tol":tr,"gradient_tol":tg,"PASS":passed}
    if getattr(args,"strict",False) and not passed:
        fail(f"Grid AO-screening equivalence probe failed: {result}")
    return result

def _qtaim_make_non0tab(mol, coords, args, derivative_order=None):
    """Return PySCF shell-zero mask using an exact content-addressed same-level cache."""
    arr=np.asarray(coords,float)
    if arr.ndim!=2 or len(arr)<int(getattr(args,"qtaim_grid_ao_screening_min_points",2048)):
        return None
    if not bool(getattr(args,"qtaim_grid_ao_screening",True)):
        return None
    if int(getattr(mol,"nbas",0)) < int(getattr(args,"qtaim_grid_ao_screening_min_nbas",16)):
        return None
    deriv=int(getattr(args,"ao_deriv_order",3) if derivative_order is None else derivative_order)
    cutoff=float(getattr(args,"qtaim_grid_ao_screening_cutoff",1e-15))
    cache_enabled=bool(getattr(args,"qtaim_non0tab_cache",True))
    key=None
    if cache_enabled:
        try:
            grid_hash=hashlib.sha256(np.ascontiguousarray(arr,dtype=np.float64).tobytes()).hexdigest()
            basis_hash=hashlib.sha256(
                json.dumps({
                    "nbas":int(getattr(mol,"nbas",0)),
                    "nao":int(getattr(mol,"nao_nr",lambda:0)()),
                    "basis":getattr(mol,"basis",None),
                },sort_keys=True,default=str,separators=(",",":")).encode()
            ).hexdigest()
            key=(basis_hash,grid_hash,round(cutoff,18),deriv)
            cache=dict(getattr(args,"_qtaim_non0tab_cache_data",{}) or {})
            if key in cache:
                args._qtaim_non0tab_cache_hits=int(getattr(args,"_qtaim_non0tab_cache_hits",0))+1
                return np.asarray(cache[key],dtype=np.uint8).copy()
        except Exception:
            key=None
            cache={}
    try:
        mask=dft.gen_grid.make_mask(mol,arr,cutoff=cutoff)
        mask=np.asarray(mask,dtype=np.uint8)
    except Exception:
        return None
    if key is not None:
        try:
            max_entries=max(8,int(getattr(args,"qtaim_non0tab_cache_max_entries",128)))
            if len(cache)>=max_entries:
                cache.pop(next(iter(cache)))
            cache[key]=mask.copy()
            args._qtaim_non0tab_cache_data=cache
            args._qtaim_non0tab_cache_misses=int(getattr(args,"_qtaim_non0tab_cache_misses",0))+1
        except Exception:
            pass
    return mask

@dataclass(frozen=True)
class PropertyPlan:
    """Immutable, small property-evaluation plan shared by worker batches."""
    natm: int
    n4: int
    atom_coords: Tuple[Tuple[float, float, float], ...]
    atom_charges: Tuple[float, ...]
    rho_threshold: float
    volume_convergence_exclude: bool
    ao_screening: bool
    ao_screening_min_points: int
    ao_screening_min_nbas: int
    ao_screening_cutoff: float
    compute_kinetic_diagnostic: bool
    use_aom_gemm: bool
    aom_gemm_full_audit: bool
    aom_gemm_equivalence_rtol: float
    aom_gemm_equivalence_atol: float
    aom_component_block_gemm: bool
    fused_unscreened_basis: bool
    use_occupied_mo_kernel: bool = False
    occupied_coefficients: Any = None
    inner_beta_radii: Any = None

    @classmethod
    def from_molecule(cls, mol, args, n4: int, *, occupied_coefficients=None, use_occupied_mo_kernel=False):
        """Build the immutable plan of the property kernel for ``mol``.

        The plan carries the atomic coordinates/charges, thresholds, AO screening and
        AOM settings, the occupied spinor coefficients (when the occupied-MO kernel is
        used) and the inner beta-sphere radii for the Gauss-theorem Laplacian.
        """
        coords = tuple(tuple(float(x) for x in np.asarray(mol.atom_coord(A), float))
                       for A in range(int(mol.natm)))
        charges = tuple(float(mol.atom_charge(A)) for A in range(int(mol.natm)))
        min_points=int(getattr(args,"qtaim_grid_ao_screening_min_points",2048))
        min_nbas=int(getattr(args,"qtaim_grid_ao_screening_min_nbas",16))
        _ibr=getattr(args,"_qtaim_property_inner_beta_radii",None)
        try:
            _ibr=None if _ibr is None else tuple(float(x) for x in _ibr)
            if _ibr is not None and len(_ibr)!=int(mol.natm):
                _ibr=None
        except Exception:
            _ibr=None
        return cls(
            natm=int(mol.natm),
            n4=int(n4),
            atom_coords=coords,
            atom_charges=charges,
            rho_threshold=float(getattr(args, "qtaim_volume_rho_threshold", 0.0)),
            volume_convergence_exclude=bool(getattr(args, "qtaim_volume_convergence_exclude", True)),
            ao_screening=bool(getattr(args, "qtaim_grid_ao_screening", True) and int(getattr(mol, "nbas", 0)) >= min_nbas),
            ao_screening_min_points=min_points,
            ao_screening_min_nbas=min_nbas,
            ao_screening_cutoff=float(getattr(args,"qtaim_grid_ao_screening_cutoff",1e-15)),
            # Gradient-form kinetic tau is diagnostic-only. Fuse it into the main
            # property pass only when the caller explicitly requests a kinetic/energy
            # diagnostic or an extended property suite. Core QTAIM does not pay for it.
            # atomic kinetic energies G(A), K(A)=G(A)+L(A) and the Dirac
            # electron kinetic energy T(A) are core reported properties.  The kinetic
            # densities reuse the AO derivatives already evaluated for the Laplacian.
            compute_kinetic_diagnostic=bool(getattr(args,"qtaim_atomic_kinetic_energy",True)),
            use_aom_gemm=bool(getattr(args,"qtaim_property_aom_gemm",True)),
            aom_component_block_gemm=bool(getattr(args,"qtaim_property_aom_component_block_gemm",True)),
            fused_unscreened_basis=bool(getattr(args,"qtaim_property_fused_unscreened_basis",True)),
            aom_gemm_full_audit=bool(getattr(args,"qtaim_property_aom_gemm_full_audit",False)),
            aom_gemm_equivalence_rtol=float(getattr(args,"qtaim_property_aom_gemm_equivalence_rtol",5e-12)),
            aom_gemm_equivalence_atol=float(getattr(args,"qtaim_property_aom_gemm_equivalence_atol",5e-11)),
            use_occupied_mo_kernel=bool(use_occupied_mo_kernel),
            occupied_coefficients=(None if occupied_coefficients is None else np.asarray(occupied_coefficients,complex)),
            inner_beta_radii=_ibr,
        )

    def as_dict(self):
        """Serializable summary of the plan (for logs and artifacts)."""
        return {
            "natm": self.natm,
            "n4": self.n4,
            "atom_coords": self.atom_coords,
            "atom_charges": self.atom_charges,
            "rho_threshold": self.rho_threshold,
            "volume_convergence_exclude": self.volume_convergence_exclude,
            "ao_screening": self.ao_screening,
            "ao_screening_min_points": self.ao_screening_min_points,
            "ao_screening_min_nbas": self.ao_screening_min_nbas,
            "ao_screening_cutoff": self.ao_screening_cutoff,
            "compute_kinetic_diagnostic": self.compute_kinetic_diagnostic,
            "use_aom_gemm": self.use_aom_gemm,
            "aom_gemm_full_audit": self.aom_gemm_full_audit,
            "aom_gemm_equivalence_rtol": self.aom_gemm_equivalence_rtol,
            "aom_gemm_equivalence_atol": self.aom_gemm_equivalence_atol,
            "aom_component_block_gemm": self.aom_component_block_gemm,
            "fused_unscreened_basis": self.fused_unscreened_basis,
            "use_occupied_mo_kernel": bool(self.use_occupied_mo_kernel),
            "occupied_count": int(self.occupied_coefficients.shape[1]) if self.occupied_coefficients is not None else 0,
        }

@dataclass
class BasinResult:
    """Quadrature of the atomic basins.

    Attributes:
        coords, weights: quadrature points (bohr) and weights (including r^2 dr dOmega).
        assigned: index of the atom that owns each point (-1 = unassigned).
        boundary_points/boundary_pairs: samples of the basin boundary and their atom pairs.
        unresolved_fraction and trajectory statistics of the assignment.
        (further fields record boundary brackets and backend metadata)
    """
    coords: np.ndarray
    weights: np.ndarray
    assigned: np.ndarray
    boundary_points: np.ndarray
    boundary_pairs: np.ndarray
    unresolved_fraction: float
    min_step: float
    max_step: float
    mean_steps: float
    max_steps: int
    path_length_mean: float
    cell_count: int
    # Certified volume points that bracket each boundary sample on the two
    # corresponding sides of the IAS.  These make edge-refinement possible
    # without returning to the 3-D quadrature grid.
    boundary_side_lo: Optional[np.ndarray] = None
    boundary_side_hi: Optional[np.ndarray] = None
