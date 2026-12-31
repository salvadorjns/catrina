"""Command-line parser of catrina-engine (extracted from core.py; options unchanged)."""
import argparse



def parser():
    from catrina.engine.core import DEFAULTS
    """Build the command-line interface.

    Every option is registered here with its default taken from DEFAULTS, so the
    defaults have a single source.  Option groups (in order): input and source
    Hamiltonian, ORCA export and integral cache, 4c DCB SCF, X2C decoupling and audits,
    QTAIM critical points, IAS construction, basin quadrature (rays, shells, beta
    spheres), property suite, molecular graph, parallel execution, caches and debug.
    """
    p=argparse.ArgumentParser(description="Maximum-rigor ORCA-GBW -> orbital-transfer -> 4c DHF -> X2C audit -> QTAIM workflow")
    p.add_argument("input", nargs="?", help="ORCA .gbw")
    p.add_argument("--self-test", action="store_true", help="Run internal code/trace-engine contracts and exit without loading a .gbw")
    p.add_argument("--source-method", choices=["auto","NR","ZORA","DKH2","DKH","X2C"], default="auto")
    p.add_argument("--strict", action="store_true", default=True)
    p.add_argument("--non-strict", dest="strict", action="store_false")
    p.add_argument("--export-2e", action="store_true", help="Force exact ORCA AO_PQRS 2e integral export")
    p.add_argument("--reuse-json", action="store_true")
    p.add_argument("--integral-source", choices=["auto","orca","pyscf"], default=DEFAULTS["integral_source"],
                   help="Production integral source; auto prefers validated ORCA export/cache")
    p.add_argument("--orca-integral-mode", choices=["auto","none","ao","ri","mo"], default=DEFAULTS["orca_integral_mode"],
                   help="ORCA 6.0 2e export representation")
    p.add_argument("--orca-integral-thresh", type=float, default=DEFAULTS["orca_integral_thresh"])
    p.add_argument("--orca-integral-export-nonredundant", action="store_true", default=DEFAULTS["orca_integral_export_nonredundant"])
    p.add_argument("--orca-integral-rebuild", action="store_true", default=DEFAULTS["orca_integral_rebuild"])
    p.add_argument("--no-orca-integral-cache", dest="orca_integral_cache", action="store_false", default=DEFAULTS["orca_integral_cache"])
    p.add_argument("--orca-integral-audit", dest="orca_integral_audit", action="store_true", default=DEFAULTS["orca_integral_audit"], help="Audit the ORCA integral cache metadata/availability")
    p.add_argument("--no-orca-integral-audit", dest="orca_integral_audit", action="store_false", help="Disable ORCA integral cache auditing")
    p.add_argument("--orca-integral-audit-samples", type=int, default=DEFAULTS["orca_integral_audit_samples"], help="Maximum deterministic samples for integral cache audits")
    p.add_argument("--orca-integral-require-exact", action="store_true", default=DEFAULTS["orca_integral_require_exact"])
    p.add_argument("--gpu", choices=["auto","on","off"], default=DEFAULTS["gpu"],
                   help="Use a CUDA graphics card (CuPy) for the dense products of the density evaluation: auto = "
                        "only if a double-precision self-test passes and it is faster than the CPU; on = whenever the "
                        "self-test passes; off = never. Results are identical to double-precision rounding.")
    p.add_argument("--process-priority", choices=["low","idle","normal"], default=DEFAULTS["process_priority"],
                   help="Scheduler priority of the calculation: low (default) keeps the desktop responsive and costs "
                        "nothing on an idle computer; idle runs only when nothing else wants the processor")
    p.add_argument("--post-hf", type=str, default=DEFAULTS["post_hf"],
                   help="Correlated, multiconfigurational and excited states analysed with QTAIM after the DHF state: "
                        "none, or one or more of gmp2, gcisd, gccsd, gccsd_t (ground state), cis, cisd_ci, casci, "
                        "mrcisd, fci (configuration interaction, several roots), casscf (state-specific or state-averaged), "
                        "dmrg (needs block2) separated by commas (e.g. gccsd,casscf). Each state is a separate QTAIM "
                        "state qtaim_x2c_<method>[_ex<k>] with its own topology, basins and properties")
    p.add_argument("--post-hf-interaction", choices=["scf","coulomb"], default=DEFAULTS["post_hf_interaction"],
                   help="Two-electron interaction of the correlation step: scf = the one of the SCF (Coulomb, Gaunt or "
                        "Breit) in the orbitals and in the correlation; coulomb = Coulomb fluctuation potential with Breit "
                        "in the mean field only (RELCCSD partition)")
    p.add_argument("--post-hf-eri", choices=["exact","cd"], default=DEFAULTS["post_hf_eri"],
                   help="Two-electron integrals of the correlation step: exact four-index AO tensors, or cd = pivoted "
                        "Cholesky decomposition of the Dirac-Coulomb integrals in the spinor pair space (memory n2c^2 M "
                        "instead of n2c^4; every residual integral below --post-hf-cd-tau)")
    p.add_argument("--post-hf-cd-tau", type=float, default=DEFAULTS["post_hf_cd_tau"],
                   help="Cholesky threshold of --post-hf-eri cd (default 1e-9)")
    p.add_argument("--scf-states", type=str, default=DEFAULTS["scf_states"],
                   help="Comma list of states of CATRINA's own SCF to compute in the basis and nuclear model of the run "
                        "and analyse with the same QTAIM/property code as the DHF state: method[/functional][/hamiltonian] "
                        "with method rhf, uhf, ghf, rks, uks, gks, dhf, dks and hamiltonian nr, sfx2c1e, x2c1e "
                        "(e.g. 'rks/b3lyp,gks/pbe0/x2c1e,dks/b3lyp'). X2C densities are picture-changed with the "
                        "one-electron decoupling; results in catrina_scf_states.json and <state>_electronic_state.h5")
    p.add_argument("--verbose-scf", action="store_true", help="log every iteration of the --scf-states SCF runs")
    p.add_argument("--x2c-amf-comparison", type=str, default=DEFAULTS["x2c_amf_comparison"],
                   help="Compare two-component Hamiltonians with the converged 4c DHF state: none, all, or a comma list of "
                        "x2c1e, amfi (X2C-1e + AMFI spin-orbit mean field), x2camf (atomic mean-field spin-orbit), amfx2c, "
                        "eamfx2c (atomic / extended atomic mean-field X2C, Knecht et al. 2022). Energies, spinor energies "
                        "and densities are written to two_component_hamiltonian_comparison.json")
    p.add_argument("--x2c-amf-qtaim", action=argparse.BooleanOptionalAction, default=DEFAULTS["x2c_amf_qtaim"],
                   help="Also analyse the picture-changed density of each compared 2c Hamiltonian by QTAIM (states x2c_<name>)")
    p.add_argument("--post-hf-orbitals", choices=["auto","dhf","aoc"], default=DEFAULTS["post_hf_orbitals"],
                   help="Spinors of the multiconfigurational methods (casci, casscf, mrcisd, dmrg): dhf = the DHF spinors; "
                        "aoc = average-of-configuration spinors (fractional occupation of the active space, Kramers "
                        "symmetric); auto = aoc for open shells, dhf otherwise")
    p.add_argument("--post-hf-active-spinors", type=str, default=DEFAULTS["post_hf_active_spinors"],
                   help="Active spinors of --post-hf-cas, 1-based indices of the positive-energy DHF spinors in energy order "
                        "(see active_space_selection.json); default: Kramers pairs around the Fermi level, open pairs first")
    p.add_argument("--post-hf-roots", type=int, default=DEFAULTS["post_hf_roots"],
                   help="Number of electronic energy levels (lowest degenerate manifolds, e.g. a Kramers doublet "
                        "counts once) of the CI, CASSCF and DMRG methods; 1 = ground state only")
    p.add_argument("--post-hf-state-analysis", choices=["manifold","roots"], default=DEFAULTS["post_hf_state_analysis"],
                   help="manifold: each degenerate level is analysed as the equal-weight ensemble of its roots (the "
                        "density of a degenerate state without external field); roots: every root separately")
    p.add_argument("--post-hf-degeneracy-tol", type=float, default=DEFAULTS["post_hf_degeneracy_tol"],
                   help="Energy window (hartree) within which roots form one degenerate manifold")
    p.add_argument("--post-hf-degeneracy-extra-roots", type=int, default=DEFAULTS["post_hf_degeneracy_extra_roots"],
                   help="Extra roots computed to complete the last degenerate manifold")
    p.add_argument("--post-hf-state-weights", type=str, default=DEFAULTS["post_hf_state_weights"],
                   help="Weights of the state-averaged CASSCF roots, comma separated (default equal)")
    p.add_argument("--post-hf-max-determinants", type=int, default=DEFAULTS["post_hf_max_determinants"],
                   help="Largest CI expansion accepted (determinants)")
    p.add_argument("--casscf-ep-rotations", action=argparse.BooleanOptionalAction, default=DEFAULTS["casscf_ep_rotations"],
                   help="Optimize the electron-positron rotations in CASSCF (minimax; Jensen et al. 1996)")
    p.add_argument("--casscf-max-iter", type=int, default=DEFAULTS["casscf_max_iter"], help="CASSCF macro-iterations")
    p.add_argument("--casscf-gtol", type=float, default=DEFAULTS["casscf_gtol"], help="CASSCF orbital-gradient threshold")
    p.add_argument("--casscf-sa-multiplet-tol", type=float, default=DEFAULTS["casscf_sa_multiplet_tol"],
                   help="State-averaged CASSCF: CASCI roots within this energy window (hartree) belong to one multiplet "
                        "and are always averaged together")
    p.add_argument("--dmrg-bond-dim", type=int, default=DEFAULTS["dmrg_bond_dim"], help="DMRG bond dimension (final sweeps)")
    p.add_argument("--qtaim-atomic-magnetization", action=argparse.BooleanOptionalAction,
                   default=DEFAULTS["qtaim_atomic_magnetization"],
                   help="Integrate the spin magnetization density over every basin (atomic spin populations)")
    p.add_argument("--post-hf-reference", choices=["nopair4c","mmf2c","x2c1e"], default=DEFAULTS["post_hf_reference"],
                   help="Hamiltonian of the correlation step. nopair4c: positive-energy spinors of the converged 4c DCB "
                        "Fock operator with no-pair Dirac-Coulomb integrals over all four components (Visscher, Lee & "
                        "Dyall 1996); mmf2c: the same orbitals with large-component Coulomb integrals only (molecular "
                        "mean-field X2C, Sikkema et al. 2009); x2c1e: legacy independent X2C-1e GHF reference (no "
                        "two-electron spin-orbit coupling; needs ORCA AO integrals)")
    p.add_argument("--post-hf-cas", type=str, default=DEFAULTS["post_hf_cas"],
                   help="Active space of casci, casscf, mrcisd and dmrg as 'electrons,spinors' (e.g. 2,4 for stretched H2: "
                        "two spinors per spatial orbital). Default: chosen automatically, the open Kramers pairs plus the pair below "
                        "and the pair above the Fermi level (closed shell 2,4; doublet 3,6)")
    p.add_argument("--post-hf-strict", action="store_true", default=DEFAULTS["post_hf_strict"],
                   help="Stop at startup when a requested correlated method cannot run (too many determinants, too "
                        "much memory, block2 missing); by default such methods are skipped with a warning")
    p.add_argument("--post-hf-virtual-cutoff", type=float, default=DEFAULTS["post_hf_virtual_cutoff"],
                   help="Drop virtual spinors with orbital energy above this value in hartree from the correlation "
                        "space (0 = keep all positive-energy virtuals)")
    p.add_argument("--post-hf-max-memory-mb", type=float, default=DEFAULTS["post_hf_max_memory_mb"],
                   help="Memory allowed for the correlation integrals and RDMs (0 = 70 %% of the free memory)")
    p.add_argument("--qtaim-correlated-sharing", choices=["2rdm","muller","1rdm"], default=DEFAULTS["qtaim_correlated_sharing"],
                   help="Localization/delocalization indices of correlated states: 2rdm = exact, from the pair density "
                        "(Bader & Stephens 1975; Fradera et al. 1999); muller and 1rdm are labelled approximations")
    p.add_argument("--post-hf-max-cycle", type=int, default=DEFAULTS["post_hf_max_cycle"],
                   help="Maximum iterations of the CISD/CCSD/Lambda equations")
    p.add_argument("--post-hf-conv-tol", type=float, default=DEFAULTS["post_hf_conv_tol"],
                   help="Energy convergence threshold of CISD and CCSD (hartree)")
    p.add_argument("--post-hf-frozen", type=int, default=DEFAULTS["post_hf_frozen"],
                   help="Number of lowest occupied spinors kept uncorrelated (frozen core; two per closed shell, "
                        "e.g. 2 for the 1s of O); they remain fully occupied in both reduced density matrices")
    p.add_argument("--no-post-hf-require-cached-eri", dest="post_hf_require_cached_eri", action="store_false", default=DEFAULTS["post_hf_require_cached_eri"],
                   help="Legacy x2c1e reference only: allow integrals that are not cached from ORCA")
    p.add_argument("--require-zquatev", dest="require_zquatev", action="store_true", default=DEFAULTS["require_zquatev"], help="Require zquatev for closed-shell Kramers-restricted RDHF production")
    p.add_argument("--bootstrap-zquatev", action="store_true", default=DEFAULTS["bootstrap_zquatev"], help="Explicitly install zquatev with this interpreter, then restart; never automatic by default")
    p.add_argument("--no-require-zquatev", dest="require_zquatev", action="store_false", help="Allow diagnostic execution without zquatev; never use this for production relativistic results")
    p.add_argument("--orca-x2c-hcore-policy", choices=["audit_only"], default=DEFAULTS["orca_x2c_hcore_policy"], help="ORCA SF-X2C hcore is audit-only; production X2C-SOC hcore remains PySCF SpinOrbitalX2C")
    p.add_argument("--no-qtaim-x2c-forensic-operator-audit", dest="qtaim_x2c_forensic_operator_audit", action="store_false", default=DEFAULTS["qtaim_x2c_forensic_operator_audit"])
    p.add_argument("--qtaim-x2c-forensic-operator-strict", action="store_true", default=DEFAULTS["qtaim_x2c_forensic_operator_strict"], help="Fail closed if the X2C forensic operator audit is unresolved.")
    p.add_argument("--qtaim-x2c-stability-candidate-firewall", action=argparse.BooleanOptionalAction, default=DEFAULTS["qtaim_x2c_stability_candidate_firewall"])
    p.add_argument("--qtaim-x2c-stability-require-kramers", action=argparse.BooleanOptionalAction, default=DEFAULTS["qtaim_x2c_stability_require_kramers"])
    p.add_argument("--qtaim-x2c-stability-kramers-warn", type=float, default=DEFAULTS["qtaim_x2c_stability_kramers_warn"])
    p.add_argument("--qtaim-x2c-stability-kramers-fail", type=float, default=DEFAULTS["qtaim_x2c_stability_kramers_fail"])
    p.add_argument("--qtaim-x2c-stability-energy-jump-tol", type=float, default=DEFAULTS["qtaim_x2c_stability_energy_jump_tol"])
    p.add_argument("--qtaim-x2c-stability-energy-jump-rel", type=float, default=DEFAULTS["qtaim_x2c_stability_energy_jump_rel"])
    p.add_argument("--qtaim-x2c-stability-symmetrize-retry", action=argparse.BooleanOptionalAction, default=DEFAULTS["qtaim_x2c_stability_symmetrize_retry"])
    p.add_argument("--qtaim-x2c-forensic-kramers-pair-tol", type=float, default=DEFAULTS["qtaim_x2c_forensic_kramers_pair_tol"])
    p.add_argument("--no-qtaim-x2c-forensic-eigenvalue-audit", dest="qtaim_x2c_forensic_eigenvalue_audit", action="store_false", default=DEFAULTS["qtaim_x2c_forensic_eigenvalue_audit"])
    p.add_argument("--no-qtaim-x2c-forensic-component-audit", dest="qtaim_x2c_forensic_component_audit", action="store_false", default=DEFAULTS["qtaim_x2c_forensic_component_audit"])
    p.add_argument("--qtaim-x2c-forensic-operator-tol", type=float, default=DEFAULTS["qtaim_x2c_forensic_operator_tol"])
    p.add_argument("--no-qtaim-x2c-forensic-reference-expectation", dest="qtaim_x2c_forensic_reference_expectation", action="store_false", default=DEFAULTS["qtaim_x2c_forensic_reference_expectation"], help="Disable the contracted/uncontracted self-consistent 1e-SOC expectation ladder")
    p.add_argument("--qtaim-x2c-forensic-expectation-max-nao", type=int, default=DEFAULTS["qtaim_x2c_forensic_expectation_max_nao"])
    p.add_argument("--qtaim-x2c-forensic-expectation-tol", type=float, default=DEFAULTS["qtaim_x2c_forensic_expectation_tol"])
    p.add_argument("--qtaim-x2c-forensic-expectation-strict", action="store_true", default=DEFAULTS["qtaim_x2c_forensic_expectation_strict"],
                   help="Treat same-state/relaxed 1e-SOC representation sensitivity above tolerance as a hard forensic failure")
    p.add_argument("--no-qtaim-x2c-forensic-lambda-scan", dest="qtaim_x2c_forensic_lambda_scan", action="store_false",
                   default=DEFAULTS["qtaim_x2c_forensic_lambda_scan"], help="Disable the controlled lambda-scaling SOC audit")
    p.add_argument("--qtaim-x2c-forensic-lambda-values", default=DEFAULTS["qtaim_x2c_forensic_lambda_values"],
                   help="Comma-separated SOC scaling factors in [0,1], e.g. 0,0.25,0.5,0.75,1.0")
    p.add_argument("--qtaim-x2c-forensic-lambda-max-nao", type=int, default=DEFAULTS["qtaim_x2c_forensic_lambda_max_nao"])
    p.add_argument("--no-qtaim-x2c-forensic-common-space-lambda-scan", dest="qtaim_x2c_forensic_common_space_lambda_scan", action="store_false", default=DEFAULTS["qtaim_x2c_forensic_common_space_lambda_scan"], help="Disable the common-space projected-uncontracted 1e-SOC response audit")
    p.add_argument("--qtaim-x2c-forensic-common-space-lambda-zero-tol", type=float, default=DEFAULTS["qtaim_x2c_forensic_common_space_lambda_zero_tol"], help="Common-space lambda=0 energy-equivalence tolerance")
    p.add_argument("--qtaim-x2c-forensic-common-space-lambda-response-tol", type=float, default=DEFAULTS["qtaim_x2c_forensic_common_space_lambda_response_tol"], help="Absolute response comparison tolerance for the common-space SOC audit")
    p.add_argument("--qtaim-x2c-forensic-common-space-lambda-max-nao", type=int, default=DEFAULTS["qtaim_x2c_forensic_common_space_lambda_max_nao"], help="Maximum AO dimension for common-space lambda response audit")
    p.add_argument("--qtaim-x2c-forensic-time-reversal-tol", type=float, default=DEFAULTS["qtaim_x2c_forensic_time_reversal_tol"])
    p.add_argument("--no-qtaim-x2c-forensic-time-reversal-audit", dest="qtaim_x2c_forensic_time_reversal_audit", action="store_false",
                   default=DEFAULTS["qtaim_x2c_forensic_time_reversal_audit"])
    p.add_argument("--qtaim-x2c-forensic-time-reversal-strong", type=float, default=DEFAULTS["qtaim_x2c_forensic_time_reversal_strong"],
                   help="Time-reversal residual below this threshold is classified PASS_STRONG")
    p.add_argument("--qtaim-x2c-forensic-time-reversal-warn", type=float, default=DEFAULTS["qtaim_x2c_forensic_time_reversal_warn"],
                   help="Time-reversal residual above this threshold is classified FAIL")
    p.add_argument("--no-qtaim-x2c-forensic-store-operators", dest="qtaim_x2c_forensic_store_operators", action="store_false", default=DEFAULTS["qtaim_x2c_forensic_store_operators"])
    p.add_argument("--qtaim-x2c-forensic-store-max-nao", type=int, default=DEFAULTS["qtaim_x2c_forensic_store_max_nao"])
    p.add_argument("--qtaim-x2c-forensic-eigenvalue-tol", type=float, default=DEFAULTS["qtaim_x2c_forensic_eigenvalue_tol"])
    p.add_argument("--qtaim-convergence-baseline-mode", choices=["diagnostic","gate"], default=DEFAULTS["qtaim_convergence_baseline_mode"])
    p.add_argument("--no-qtaim-convergence-require-two-successive", dest="qtaim_convergence_require_two_successive", action="store_false", default=DEFAULTS["qtaim_convergence_require_two_successive"])
    p.add_argument("--no-qtaim-convergence-require-electron-closure", dest="qtaim_convergence_require_electron_closure", action="store_false", default=DEFAULTS["qtaim_convergence_require_electron_closure"])
    p.add_argument("--no-qtaim-convergence-require-monotone-tail", dest="qtaim_convergence_require_monotone_tail", action="store_false", default=DEFAULTS["qtaim_convergence_require_monotone_tail"])
    p.add_argument("--no-orca-integral-reference-audit", dest="orca_integral_reference_audit", action="store_false", default=DEFAULTS["orca_integral_reference_audit"])
    p.add_argument("--orca-integral-full-audit-max-nao", type=int, default=DEFAULTS["orca_integral_full_audit_max_nao"])
    p.add_argument("--orca-integral-reference-samples", type=int, default=DEFAULTS["orca_integral_reference_samples"])
    p.add_argument("--no-post-hf-auto-reoptimize-x2c", dest="post_hf_auto_reoptimize_x2c", action="store_false", default=DEFAULTS["post_hf_auto_reoptimize_x2c"],
                   help="Legacy x2c1e reference only: do not converge the X2C-1e GHF reference automatically")
    p.add_argument("--no-post-hf-require-ao-eri", dest="post_hf_require_ao_eri", action="store_false", default=DEFAULTS["post_hf_require_ao_eri"],
                   help="Legacy x2c1e reference only: do not require ORCA's AO two-electron integrals")
    p.add_argument("--target-nuclear-model", choices=["point","gaussian"], default="gaussian")
    p.add_argument("--speed-of-light", type=float, default=DEFAULTS["c_orca"])
    p.add_argument("--allow-nonrelativistic-basis", action="store_true")
    p.add_argument("--heavy-z-threshold", type=int, default=DEFAULTS["heavy_z_threshold"])
    p.add_argument("--use-transferred-guess", action="store_true", default=True)
    p.add_argument("--no-transferred-guess", dest="use_transferred_guess", action="store_false")
    p.add_argument("--scf-tol", type=float, default=DEFAULTS["scf_tol"])
    p.add_argument("--scf-max-cycle", type=int, default=DEFAULTS["scf_max_cycle"])
    p.add_argument("--qtaim-dhf-fullspace-positive-floor", type=float,
                    default=DEFAULTS["qtaim_dhf_fullspace_positive_floor"],
                    help="Strict positive-definiteness floor for the 4C overlap; no positive direction is truncated by this controller.")
    p.add_argument("--qtaim-dhf-fullspace-bootstrap-max-cycle", type=int,
                    default=DEFAULTS["qtaim_dhf_fullspace_bootstrap_max_cycle"])
    p.add_argument("--qtaim-dhf-fullspace-bootstrap-dm-tol", type=float,
                    default=DEFAULTS["qtaim_dhf_fullspace_bootstrap_dm_tol"])
    p.add_argument("--qtaim-dhf-fullspace-bootstrap-energy-tol", type=float,
                    default=DEFAULTS["qtaim_dhf_fullspace_bootstrap_energy_tol"])
    p.add_argument("--stability-tol", type=float, default=DEFAULTS["stability_tol"])
    p.add_argument("--qtaim-ray-domain-adaptive-extension", action=argparse.BooleanOptionalAction,
                   default=DEFAULTS["qtaim_ray_domain_adaptive_extension"],
                   help="Extend the integration domain beyond the default ceiling while outer shells still carry electrons")
    p.add_argument("--qtaim-ray-domain-adaptive-max-radius", type=float, default=DEFAULTS["qtaim_ray_domain_adaptive_max_radius"])
    p.add_argument("--qtaim-ray-domain-adaptive-step", type=float, default=DEFAULTS["qtaim_ray_domain_adaptive_step"])
    p.add_argument("--qtaim-h2-reference-tol", type=float, default=DEFAULTS["qtaim_h2_reference_tol"],
                   help="Per-atom tolerance of the symmetric-H2 N/LI/DI reference check (electrons)")
    p.add_argument("--qtaim-flow-lines", action=argparse.BooleanOptionalAction, default=DEFAULTS["qtaim_flow_lines"],
                   help="Compute atomic basin paths, IAS paths and atomic envelopes for the 3D viewer")
    p.add_argument("--qtaim-flow-atoms", default=DEFAULTS["qtaim_flow_atoms"],
                   help="Atoms for the gradient-field layers, envelopes and filled plane basins: 'all' or e.g. '1,3,5-7' (1-based)")
    p.add_argument("--qtaim-basin-paths-per-atom", type=int, default=DEFAULTS["qtaim_basin_paths_per_atom"])
    p.add_argument("--qtaim-ias-paths-per-bcp", type=int, default=DEFAULTS["qtaim_ias_paths_per_bcp"])
    p.add_argument("--qtaim-atomic-envelopes", action=argparse.BooleanOptionalAction, default=DEFAULTS["qtaim_atomic_envelopes"],
                   help="Compute the rho = rho_iso envelope of each selected atomic basin")
    p.add_argument("--qtaim-envelope-rho", type=float, default=DEFAULTS["qtaim_envelope_rho"],
                   help="Isodensity value (au) of envelopes and of the end of displayed gradient paths")
    p.add_argument("--qtaim-envelope-directions", type=int, default=DEFAULTS["qtaim_envelope_directions"])
    p.add_argument("--qtaim-plane", default=DEFAULTS["qtaim_plane"],
                   help="Plane(s) of the 2D maps: 'auto' (molecular/principal plane), 'A,B,C' (three atoms, 1-based) "
                        "or 'none'; several planes separated by ';' (e.g. 'auto;1,2,5')")
    p.add_argument("--qtaim-cleanup", choices=["auto","none","full"], default=DEFAULTS["qtaim_cleanup"],
                   help="auto: remove spinor/density intermediates always and stage caches after a successful run; "
                        "full: also after a failure; none: keep everything")
    p.add_argument("--qtaim-early-molecular-graph", action=argparse.BooleanOptionalAction,
                   default=DEFAULTS["qtaim_early_molecular_graph"],
                   help="Write CP coordinates, molecular graph and plane pictures right after the CP search")
    p.add_argument("--qtaim-field-portrait", action=argparse.BooleanOptionalAction, default=DEFAULTS["qtaim_field_portrait"],
                   help="Draw the gradient-field portrait of rho in each plane (field lines of grad rho, IAS traces, bond paths)")
    p.add_argument("--qtaim-persistence-rho-tol", type=float, default=DEFAULTS["qtaim_persistence_rho_tol"],
                   help="CP pairs (BCP-RCP, RCP-CCP, NNA-BCP) with |d rho| below this (au) and closer than "
                        "--qtaim-persistence-distance-tol are reported as near a topological catastrophe")
    p.add_argument("--qtaim-persistence-distance-tol", type=float, default=DEFAULTS["qtaim_persistence_distance_tol"])
    p.add_argument("--qtaim-persistence-rel-tol", type=float, default=DEFAULTS["qtaim_persistence_rel_tol"])
    p.add_argument("--qtaim-persistence-ellipticity-tol", type=float, default=DEFAULTS["qtaim_persistence_ellipticity_tol"])
    p.add_argument("--qtaim-portrait-lines-per-atom", type=int, default=DEFAULTS["qtaim_portrait_lines_per_atom"])
    p.add_argument("--qtaim-portrait-border-lines", type=int, default=DEFAULTS["qtaim_portrait_border_lines"])
    p.add_argument("--qtaim-plane-grid", type=int, default=DEFAULTS["qtaim_plane_grid"])
    p.add_argument("--qtaim-plane-paths-per-atom", type=int, default=DEFAULTS["qtaim_plane_paths_per_atom"])
    p.add_argument("--qtaim-plane-fill-basins", action=argparse.BooleanOptionalAction, default=DEFAULTS["qtaim_plane_fill_basins"],
                   help="Fill the in-plane basins of the selected atoms in the density map")
    p.add_argument("--qtaim-plane-fill-grid", type=int, default=DEFAULTS["qtaim_plane_fill_grid"])
    p.add_argument("--qtaim-trace-low-gradient-rel", type=float, default=DEFAULTS["qtaim_trace_low_gradient_rel"],
                   help="Gradient-path lanes count as low-gradient only if |grad rho| < this x rho (and < the absolute floor)")
    p.add_argument("--qtaim-closure-angular-escalation", action=argparse.BooleanOptionalAction,
                   default=DEFAULTS["qtaim_closure_angular_escalation"],
                   help="Rebuild the basin with more angular directions when only the electron closure fails")
    p.add_argument("--qtaim-closure-angular-multipliers", default=DEFAULTS["qtaim_closure_angular_multipliers"],
                   help="Comma-separated multipliers of the per-atom direction counts for that rebuild (default 2,4)")
    p.add_argument("--dhf-open-shell-stability", action=argparse.BooleanOptionalAction,
                   default=DEFAULTS["dhf_open_shell_stability"],
                   help="Electronic (no-pair) stability check of open-shell DHF references (default on)")
    p.add_argument("--dhf-no-pair-stability-threshold", type=float, default=DEFAULTS["dhf_no_pair_stability_threshold"],
                   help="Lowest acceptable eigenvalue of the electronic orbital Hessian (hartree)")
    p.add_argument("--dhf-no-pair-stability-roots", type=int, default=DEFAULTS["dhf_no_pair_stability_roots"])
    p.add_argument("--dhf-stability-hessian", choices=["coulomb","full"], default=DEFAULTS["dhf_stability_hessian"],
                   help="Two-electron kernel of the stability Hessian: Dirac-Coulomb (default, cheaper) or full DCB")
    p.add_argument("--dhf-no-pair-stability-max-cycle", type=int, default=DEFAULTS["dhf_no_pair_stability_max_cycle"])
    p.add_argument("--dhf-stability-energy-tol", type=float, default=DEFAULTS["dhf_stability_energy_tol"],
                   help="Open shell: a following round that lowers E by less than this (hartree) marks a flat direction")
    p.add_argument("--dhf-stability-follow-rounds", type=int, default=DEFAULTS["dhf_stability_follow_rounds"],
                   help="Open shell: how many times an electronic instability is followed and re-converged")
    p.add_argument("--dhf-open-shell-plain-cycles", type=int, default=DEFAULTS["dhf_open_shell_plain_cycles"],
                   help="Open shell: cycles of plain DIIS before the damping/level-shift ladder starts")
    p.add_argument("--dhf-open-shell-soscf", action=argparse.BooleanOptionalAction, default=DEFAULTS["dhf_open_shell_soscf"],
                   help="Open shell: finish the convergence ladder with a second-order SCF restricted to no-pair rotations")
    p.add_argument("--dhf-open-shell-soscf-cycles", type=int, default=DEFAULTS["dhf_open_shell_soscf_cycles"],
                   help="Open shell: macro-iterations of the no-pair second-order SCF rung")
    p.add_argument("--dhf-soscf-hessian", choices=["coulomb","full"], default=DEFAULTS["dhf_soscf_hessian"],
                   help="Two-electron response in the second-order SCF Hessian (the gradient is always the full DCB one)")
    p.add_argument("--dhf-diis-stagnation-window", type=int, default=DEFAULTS["dhf_diis_stagnation_window"],
                   help="Open shell: stop plain DIIS when |g| has not improved by 30%% in this many cycles")
    p.add_argument("--dhf-cache-warm-start", action=argparse.BooleanOptionalAction, default=DEFAULTS["dhf_cache_warm_start"],
                   help="When the persistent DCB cache matches the molecule and Hamiltonian but was produced by another "
                        "SCF-engine revision, use its density as the initial guess of the final DCB stage")
    p.add_argument("--dhf-transverse-lag", action=argparse.BooleanOptionalAction, default=DEFAULTS["dhf_transverse_lag"],
                   help="Final DCB/DCG stage: Dirac-Coulomb micro-iterations with the Gaunt/Breit potential updated in "
                        "an outer loop until self-consistent (same solution, 2-4 transverse builds instead of one per cycle)")
    p.add_argument("--dhf-transverse-lag-max-outer", type=int, default=DEFAULTS["dhf_transverse_lag_max_outer"])
    p.add_argument("--dhf-transverse-incremental", action=argparse.BooleanOptionalAction,
                   default=DEFAULTS["dhf_transverse_incremental"],
                   help="Build the transverse potential of later outer iterations from the density change")
    p.add_argument("--dhf-progress-log", action=argparse.BooleanOptionalAction, default=DEFAULTS["dhf_progress_log"],
                   help="Log every 4c Fock build (wall time, level, density change)")
    p.add_argument("--qtaim-dcb-activation-gaunt-split", action=argparse.BooleanOptionalAction, default=DEFAULTS["qtaim_dcb_activation_gaunt_split"],
                    help="DCB operator activation audit: also split the transverse mean field into Gaunt and Breit gauge parts "
                         "with a separate Gaunt-only build (forensic; the Coulomb and transverse parts come from the SCF).")
    p.add_argument("--dhf-full-fock-every", type=int, default=DEFAULTS["dhf_full_fock_every"],
                    help="4c SCF: rebuild the two-electron potential from the full density after this many incremental "
                         "builds (ORCA DirectResetFreq); 0 disables the periodic rebuild.")
    p.add_argument("--dhf-full-fock-confirmations", type=int, default=DEFAULTS["dhf_full_fock_confirmations"],
                    help="4c SCF: when the gradient test is met and the energy test is not, decide the energy test on two "
                         "consecutive full Fock builds, at most this many times per SCF stage.")
    p.add_argument("--dhf-noise-floor-acceptance", action=argparse.BooleanOptionalAction, default=DEFAULTS["dhf_noise_floor_acceptance"],
                    help="Final 4c SCF stages: accept a state whose orbital gradient is below the threshold in every one of the "
                         "last --dhf-noise-floor-window cycles while the energy stays in a band of --dhf-noise-floor-energy-band "
                         "hartree and max|dD| <= --dhf-noise-floor-max-ddm, when round-off keeps the per-cycle energy change above "
                         "--scf-tol (recorded as NUMERICAL_FLOOR).")
    p.add_argument("--dhf-noise-floor-window", type=int, default=DEFAULTS["dhf_noise_floor_window"],
                    help="Cycles over which the numerical-floor acceptance is tested.")
    p.add_argument("--dhf-noise-floor-energy-band", type=float, default=DEFAULTS["dhf_noise_floor_energy_band"],
                    help="Largest energy band (hartree) of the numerical-floor window (ORCA VeryTightSCF TolE: 1e-9).")
    p.add_argument("--dhf-noise-floor-max-ddm", type=float, default=DEFAULTS["dhf_noise_floor_max_ddm"],
                    help="Largest max|dD| of the numerical-floor window (ORCA TightSCF TolMaxP: 1e-7).")
    p.add_argument("--dhf-noise-floor-min-cycles", type=int, default=DEFAULTS["dhf_noise_floor_min_cycles"],
                    help="Cycles before the numerical-floor acceptance is considered.")
    p.add_argument("--dhf-open-shell-orientation-check", choices=["linear","off"], default=DEFAULTS["dhf_open_shell_orientation_check"],
                    help="Linear open-shell molecules: also converge the other magnetization orientation (axis or perpendicular) "
                         "and keep the lower energy (Kramers-unrestricted solutions differ by the direction of M).")
    p.add_argument("--dhf-kinetic-balance", choices=["auto","uncontract","off"], default=DEFAULTS["dhf_kinetic_balance"],
                    help="Kinetic balance of the 4c basis: the RKB small component of a contracted shell set is tested on the "
                         "bare-nucleus one-electron ion; auto replaces the failing sets (heavy-atom s, p, d) by their primitives, "
                         "uncontract replaces every contracted set, off keeps the source contraction (sensitivity study; failing sets are labelled).")
    p.add_argument("--dhf-kinetic-balance-tol", type=float, default=DEFAULTS["dhf_kinetic_balance_tol"],
                    help="Largest relative kinetic-balance error (E_mixed - E_contracted)/|E_primitive| of the lowest level "
                         "of a contracted shell set (default 1e-4; lower values also decontract light atoms such as S, which "
                         "enlarges their valence basis).")
    p.add_argument("--dhf-checkpoint-restart", action=argparse.BooleanOptionalAction, default=DEFAULTS["dhf_checkpoint_restart"],
                   help="Restart an interrupted 4c SCF from the latest PySCF checkpoint of the same molecule in the cache")
    p.add_argument("--qtaim-rdhf-forensic-stability", action=argparse.BooleanOptionalAction, default=DEFAULTS["qtaim_rdhf_forensic_stability"],
                    help="Run expensive unrestricted-DHF stability diagnostic after converged RDHF; disabled by default because it is forensic-only for Kramers-restricted production.")
    p.add_argument("--source-mo-metric-tol", type=float, default=DEFAULTS["source_mo_metric_tol"])
    p.add_argument("--ao-overlap-tol", type=float, default=DEFAULTS["ao_overlap_tol"])
    p.add_argument("--ao-mapping-tol", type=float, default=DEFAULTS["ao_mapping_tol"])
    p.add_argument("--qtaim-ao-global-so3-multistart", type=int, default=DEFAULTS["qtaim_ao_global_so3_multistart"])
    p.add_argument("--qtaim-ao-global-so3-max-nfev", type=int, default=DEFAULTS["qtaim_ao_global_so3_max_nfev"])
    p.add_argument("--qtaim-ao-global-so3-xtol", type=float, default=DEFAULTS["qtaim_ao_global_so3_xtol"])
    p.add_argument("--qtaim-ao-global-so3-ftol", type=float, default=DEFAULTS["qtaim_ao_global_so3_ftol"])
    p.add_argument("--qtaim-ao-global-so3-gtol", type=float, default=DEFAULTS["qtaim_ao_global_so3_gtol"])
    p.add_argument("--qtaim-ao-deterministic-identity-tol", type=float, default=DEFAULTS["qtaim_ao_deterministic_identity_tol"])
    p.add_argument("--qtaim-ao-multioperator-audit", action=argparse.BooleanOptionalAction, default=DEFAULTS["qtaim_ao_multioperator_audit"])
    p.add_argument("--phase-graph-tol", type=float, default=DEFAULTS["phase_graph_tol"])
    p.add_argument("--phase-opt-sweeps", type=int, default=DEFAULTS["phase_opt_sweeps"])
    p.add_argument("--source-projection-residual-warning", type=float, default=0.25, help="Deprecated compatibility option; old scalar-LL residual is no longer a QC gate")
    p.add_argument("--source-projection-residual-fail", type=float, default=0.75, help="Compatibility scale for the checkpoint/direct 4c projection gate")
    p.add_argument("--scf-damping", type=float, default=DEFAULTS["scf_damping"])
    p.add_argument("--scf-level-shift", type=float, default=DEFAULTS["scf_level_shift"])
    p.add_argument("--density-negative-tol", type=float, default=DEFAULTS["density_negative_tol"])
    p.add_argument("--coordinate-unit", choices=["auto","bohr","angstrom"], default=DEFAULTS["coordinate_unit"])
    p.add_argument("--laplacian-maps", action=argparse.BooleanOptionalAction, default=DEFAULTS["laplacian_maps"],
                   help="Draw lap rho contour maps (PNG/PDF/SVG, data in .npz) in the planes of --laplacian-plane and --qtaim-plane")
    p.add_argument("--laplacian-plane", action="append", default=DEFAULTS["laplacian_plane"],
                   help="Plane of a lap rho map (repeat for several): 'atoms:C3,C4,B5' (atom labels, 1-based numbers or "
                        "CP ids such as BCP_0004; two atoms, e.g. 'atoms:Cr1,Cr2', give a plane containing that axis), "
                        "'points:x,y,z;x,y,z;x,y,z' (angstrom; add @bohr for bohr), "
                        "'vectors:O;ux,uy,uz;vx,vy,vz' (origin = atom, CP or x,y,z; two in-plane vectors) or 'auto'")
    p.add_argument("--laplacian-map-qtaim-planes", action=argparse.BooleanOptionalAction,
                   default=DEFAULTS["laplacian_map_qtaim_planes"],
                   help="Also draw the lap rho map in every --qtaim-plane plane (default auto plane)")
    p.add_argument("--laplacian-map-grid", type=int, default=DEFAULTS["laplacian_map_grid"],
                   help="Grid points along the first plane axis")
    p.add_argument("--laplacian-map-extent", default=DEFAULTS["laplacian_map_extent"],
                   help="Half-width of the map window in angstrom, or auto (anchor points and nuclei in the plane + 2 A)")
    p.add_argument("--laplacian-map-units", choices=["e/A^5","au"], default=DEFAULTS["laplacian_map_units"])
    p.add_argument("--laplacian-map-style", choices=["color","color-white","mono"], default=DEFAULTS["laplacian_map_style"],
                   help="color: diverging colour fill + dark contours; color-white: colour fill + white contours; "
                        "mono: black contours only")
    p.add_argument("--laplacian-map-vlim", type=float, default=DEFAULTS["laplacian_map_vlim"],
                   help="Colour saturation |lap rho| in e/A^5 (default 5)")
    p.add_argument("--laplacian-map-formats", default=DEFAULTS["laplacian_map_formats"],
                   help="Comma-separated output formats (png, pdf, svg)")
    p.add_argument("--laplacian-map-cp-tolerance", type=float, default=DEFAULTS["laplacian_map_cp_tolerance"],
                   help="CPs and nuclei closer than this to the plane (angstrom) are drawn on it")
    p.add_argument("--laplacian-map-label-cps", action=argparse.BooleanOptionalAction, default=DEFAULTS["laplacian_map_label_cps"],
                   help="Write the lap rho value next to every CP of the plane")
    p.add_argument("--laplacian-map-title", default=DEFAULTS["laplacian_map_title"], help="Title of a re-plotted map")
    p.add_argument("--viewer-server", action=argparse.BooleanOptionalAction, default=DEFAULTS["viewer_server"],
                   help="After the critical points, serve the molecular-graph viewer on http://127.0.0.1:PORT and "
                        "compute the lap rho maps of the planes defined in it (no basin integration)")
    p.add_argument("--viewer-port", type=int, default=DEFAULTS["viewer_port"],
                   help="Port of the viewer/analysis server (0: a free port, announced on stdout)")
    p.add_argument("--laplacian-cps-atoms", default=DEFAULTS["laplacian_cps_atoms"], metavar="ATOMS",
                   help="Atomic Laplacian critical points (CPs of L = -lap rho in the valence shell) of these atoms: "
                        "'all', 'none' or a comma list of labels/numbers (O1,H2 or 1,2); written to laplacian_cps/")
    p.add_argument("--laplacian-cps-include-core", action=argparse.BooleanOptionalAction,
                   default=DEFAULTS["laplacian_cps_include_core"],
                   help="Also search the inner shells for Laplacian critical points")
    p.add_argument("--cube-properties", default=DEFAULTS["cube_properties"], metavar="LIST",
                   help="Write Gaussian cube files of these properties after the critical points "
                        "(comma list of rho, laplacian, neg_laplacian, grad_norm, G, K, V, H, ELF, LOL, RDG, sign_lambda2_rho, IRI, IGMH, ESP)")
    p.add_argument("--cube-spacing", type=float, default=DEFAULTS["cube_spacing"], help="Cube grid spacing (bohr)")
    p.add_argument("--cube-padding", type=float, default=DEFAULTS["cube_padding"], help="Cube box padding around the nuclei (bohr)")
    p.add_argument("--cc-engine", choices=["catrina","pyscf"], default=DEFAULTS["cc_engine"],
                   help="CCSD solver for --post-hf gccsd: CATRINA's own spinor CCSD with Lambda and densities "
                        "(default) or PySCF's GCCSD (independent cross-check)")
    p.add_argument("--eom-ccsd-roots", type=int, default=DEFAULTS["eom_ccsd_roots"],
                   help="With --post-hf gccsd (CATRINA engine): also compute this many EOM-CCSD excitation energies "
                        "(eigenvalues of the CC Jacobian; energies only, no excited-state densities)")
    p.add_argument("--basis", type=str, default=DEFAULTS["basis"],
                   help="Native calculation from a structure (input .xyz/.mol/.sdf/.pdb or 'smiles:...'): basis from the "
                        "Basis Set Exchange library, e.g. 'dyall-v2z' or 'cc-pVDZ; Og=dyall-v2z' (append ':uncontracted' "
                        "to remove the contraction). All-electron only.")
    p.add_argument("--charge", type=str, default=DEFAULTS["charge"],
                   help="Native calculation: molecular charge (default: from the structure file, else 0)")
    p.add_argument("--multiplicity", type=str, default=DEFAULTS["multiplicity"],
                   help="Native calculation: spin multiplicity 2S+1 (default: lowest compatible with the electron count)")
    p.add_argument("--import-mode", choices=["auto","orbitals","geometry"], default=DEFAULTS["import_mode"],
                   help="Input from another program (Gaussian .fchk/.chk/.log, GAMESS .log/.dat, Molden, .wfx/.wfn, "
                        "ORCA .out, ...): 'orbitals' uses its geometry and orbitals (checked, as the starting point of "
                        "the 4c calculation); 'geometry' uses only its geometry and starts from scratch with --basis; "
                        "'auto' (default) uses the orbitals when the file has usable all-electron orbitals, otherwise its "
                        "geometry with --basis")
    p.add_argument("--reference-scf", choices=["auto","rhf","uhf","rohf"], default=DEFAULTS["reference_scf"],
                   help="Native calculation: nonrelativistic reference SCF that provides the starting orbitals of the 4c DHF "
                        "(auto: RHF for closed shells, UHF for open shells)")
    p.add_argument("--nuclear-mass-numbers", type=str, default=DEFAULTS["nuclear_mass_numbers"],
                   help="Mass numbers A of the Gaussian nuclear model, e.g. 'Og=294,Pb=208' (default: main isotope; "
                        "longest-lived isotope for Z=110-118)")
    p.add_argument("--analysis-state", type=str, default=DEFAULTS["analysis_state"],
                   help="State served by --analysis-server (e.g. x2c_gccsd, x2c_casscf_ex1); default the DHF state")
    p.add_argument("--analysis-server", action=argparse.BooleanOptionalAction, default=DEFAULTS["analysis_server"],
                   help="Like --viewer-server, for the CATRINA interface: after the critical points, serve "
                        "property grids on planes, cube files, atomic Laplacian critical points and point "
                        "probes from the density in memory (JSON API on 127.0.0.1)")
    p.add_argument("--replot-laplacian-map", default=DEFAULTS["replot_laplacian_map"], metavar="NPZ",
                   help="Re-draw a saved laplacian_map_NN.npz with the --laplacian-map-* style options (no calculation)")
    p.add_argument("--wavefunction-export", action=argparse.BooleanOptionalAction, default=DEFAULTS["wavefunction_export"],
                   help="Write the folder <name>_wavefunction with the occupied 4c spinors in the Anderson GKS-component "
                        "convention: complete 4c density as WFX (AIMAll) and Molden, large components as Molden, "
                        "norms, AO overlap and exact spinors")
    p.add_argument("--wavefunction-dir", default=DEFAULTS["wavefunction_dir"],
                   help="Folder of the wavefunction files (default: <name>_wavefunction next to the .gbw)")
    p.add_argument("--orca-coordinate-convention", choices=["auto","orca","codata2018"],
                   default=DEFAULTS["orca_coordinate_convention"],
                   help="Angstrom->bohr factor for the ORCA coordinates. auto (default): ORCA's own factor "
                        "(0.5291772083), except when this molecule's SCF cache was written with the legacy "
                        "CODATA 2018 factor of v118.2.1 and earlier, which is then kept so the cache stays exact.")
    p.add_argument("--dhf-interaction", choices=["coulomb","gaunt","breit"], default="breit", help="4c DHF interelectronic interaction; production default is Dirac-Coulomb-Breit")
    p.add_argument("--dhf-solver", choices=["auto","rdhf","dhf"], default="auto", help="4c reference solver; auto selects Kramers-restricted RDHF for closed-shell even-electron targets")
    p.add_argument("--allow-unrestricted-closed-shell-dhf", action="store_true", help="Allow unrestricted DHF fallback for a closed-shell target when RDHF/zquatev is unavailable; diagnostic only")
    p.add_argument("--nprocs", "--cores", dest="nprocs", type=int, default=DEFAULTS["nprocs"],
                   help="CPU cores for the whole run (PySCF/BLAS threads and QTAIM workers); default: the batch "
                        "scheduler allocation, CATRINA_NPROCS, or the cores this process may use")
    p.add_argument("--force-memory", action="store_true",
                   help="run although the memory estimate says the job does not fit (catrina.memguard)")
    p.add_argument("--memory", "--ram", dest="memory", default=DEFAULTS["memory"],
                   help="memory for the whole run, e.g. 16GB or 4000MB (SCF max_memory, QTAIM RAM guard, correlated "
                        "methods); default: the scheduler allocation, CATRINA_MEMORY, or the machine's memory")
    p.add_argument(
        "--pyscf-threads",
        type=int,
        default=DEFAULTS["pyscf_threads"],
        help="PySCF/lib thread count for the 4C SCF; default=CPUs available to this process minus 2. Use 1 for strict single-thread reproducibility",
    )
    p.add_argument("--qtaim-state", choices=["dhf","x2c","both"], default="x2c", help="QTAIM state: x2c = DHF-derived decoupled X2C; dhf = 4c audit; both = both")
    p.add_argument("--qtaim-only", action="store_true", default=False,
                   help="Reuse a validated persistent DCB/QTAIM-input state; never launch a fresh SCF. Fail closed on cache miss.")
    p.add_argument("--qtaim-authoritative-state", dest="qtaim_authoritative_state", choices=["dhf","x2c","both"], default=DEFAULTS["qtaim_authoritative_state"], help="Authoritative QTAIM density: x2c (default), dhf audit, or both.")
    p.add_argument("--qtaim-density-picture-change-mode", choices=["reconstructed_4c_physical_density"], default=DEFAULTS["qtaim_density_picture_change_mode"], help="Authoritative X2C QTAIM density is evaluated by reconstructing the positive-energy state to 4c and applying the physical 4c density operator; this avoids an uncorrected 2c density operator.")
    p.add_argument("--no-qtaim-require-density-projection-audit", dest="qtaim_require_density_projection_audit", action="store_false", default=DEFAULTS["qtaim_require_density_projection_audit"])
    p.add_argument("--skip-x2c", action="store_true", help="Skip the X2C branch; useful for pure 4c DHF QTAIM validation")
    p.add_argument("--x2c-reoptimize", action="store_true", default=DEFAULTS["x2c_reoptimize"], help="Optional independent X2C-GHF reoptimization audit; never replaces the DHF-derived decoupled-X2C state")
    p.add_argument("--stability-energy-artifact-tol", type=float, default=DEFAULTS["stability_energy_artifact_tol"])
    p.add_argument("--natural-occupation-tol", type=float, default=DEFAULTS["natural_occupation_tol"])
    p.set_defaults(x2c_natural_fractionality_role=DEFAULTS["x2c_natural_fractionality_role"])
    p.add_argument("--export-natural-orbitals", action="store_true", default=DEFAULTS["export_natural_orbitals"])
    p.add_argument("--no-export-natural-orbitals", dest="export_natural_orbitals", action="store_false")
    p.add_argument("--export-natural-orbitals-molden", action="store_true", default=DEFAULTS["export_natural_orbitals_molden"])
    p.add_argument("--qtaim-cpu-fraction", type=float, default=DEFAULTS["qtaim_cpu_fraction"])
    p.add_argument("--qtaim-main-native-threads", type=int, default=DEFAULTS["qtaim_main_native_threads"],
                   help="Native (OpenMP/BLAS) threads of the main process during the QTAIM phase; worker pools are the parallel layer (0 = keep the SCF setting).")
    p.add_argument("--qtaim-cpu-reserve-logical", type=int, default=DEFAULTS["qtaim_cpu_reserve_logical"],
                   help="Logical CPUs reserved for the OS/desktop/monitoring; QTAIM targets the remainder.")
    p.add_argument("--compare-molecular-graphs", nargs=2, metavar=("REFERENCE_JSON", "TARGET_JSON"), default=None,
                   help="Compare two molecular_graph.json files (created/annihilated CPs, changes of rho, Laplacian, ellipticity) and exit.")
    p.add_argument("--molgraph-match-tol", type=float, default=DEFAULTS["molgraph_match_tol"],
                   help="Distance (bohr) within which two CPs of the same type are considered the same CP when comparing graphs.")
    p.add_argument("--qtaim-molecular-graph-png", action=argparse.BooleanOptionalAction,
                   default=DEFAULTS["qtaim_molecular_graph_png"],
                   help="Also write a static molecular_graph.png (requires matplotlib).")
    p.add_argument("--qtaim-load-aware-threads", action=argparse.BooleanOptionalAction,
                   default=DEFAULTS["qtaim_load_aware_threads"],
                   help="Limit native threads and QTAIM workers to the cores idle at start-up (1-min load average).")
    p.add_argument("--qtaim-workers", type=int, default=DEFAULTS["qtaim_workers"])
    p.add_argument("--qtaim-max-workers", type=int, default=DEFAULTS["qtaim_max_workers"])
    p.add_argument("--qtaim-block-size", type=int, default=DEFAULTS["qtaim_block_size"])
    p.add_argument("--qtaim-boundary-bisections", type=int, default=DEFAULTS["qtaim_boundary_bisections"])
    p.add_argument("--qtaim-boundary-fast-cap", type=int, default=DEFAULTS["qtaim_boundary_fast_cap"])
    p.add_argument("--qtaim-boundary-fallback-cap", type=int, default=DEFAULTS["qtaim_boundary_fallback_cap"])
    p.add_argument("--qtaim-boundary-strategy", choices=["auto","fast","full","bcp_growth"], default=DEFAULTS["qtaim_boundary_strategy"])
    p.add_argument("--qtaim-convergence-reuse-boundary", dest="qtaim_convergence_reuse_boundary", action="store_true", default=DEFAULTS["qtaim_convergence_reuse_boundary"])
    p.add_argument("--no-qtaim-convergence-reuse-boundary", dest="qtaim_convergence_reuse_boundary", action="store_false")
    p.add_argument("--qtaim-progress-seconds", type=float, default=DEFAULTS["qtaim_progress_seconds"])
    p.add_argument("--qtaim-elastic-resources", dest="qtaim_elastic_resources", action="store_true", default=DEFAULTS["qtaim_elastic_resources"])
    p.add_argument("--no-qtaim-elastic-resources", dest="qtaim_elastic_resources", action="store_false")
    p.add_argument("--qtaim-elastic-low-watermark-mb", type=int, default=DEFAULTS["qtaim_elastic_low_watermark_mb"])
    p.add_argument("--qtaim-elastic-high-watermark-mb", type=int, default=DEFAULTS["qtaim_elastic_high_watermark_mb"])
    p.add_argument("--qtaim-property-stream-block", type=int, default=DEFAULTS["qtaim_property_stream_block"])
    p.add_argument("--qtaim-reference-property-block", type=int, default=DEFAULTS["qtaim_reference_property_block"])
    p.add_argument("--qtaim-property-batch-blocks", type=int, default=DEFAULTS["qtaim_property_batch_blocks"], help="Number of property blocks per elastic worker batch")
    p.add_argument("--qtaim-burst-min-available-mb", type=int, default=DEFAULTS["qtaim_burst_min_available_mb"], help="Minimum available RAM for burst-target worker allocation")
    p.add_argument("--qtaim-property-log-every", type=int, default=DEFAULTS["qtaim_property_log_every"], help="Emit streaming property progress every N blocks")
    p.add_argument("--qtaim-property-suite", choices=["core","extended","all"], default=DEFAULTS["qtaim_property_suite"], help="QTAIM property bundle: core (validated), extended (adds multipoles/diagnostic energies), all (all currently implemented diagnostics)")
    p.add_argument("--qtaim-atomic-multipoles", dest="qtaim_atomic_multipoles", action="store_true", default=DEFAULTS["qtaim_atomic_multipoles"], help="Compute nucleus-centered electronic dipole/quadrupole basin moments")
    p.add_argument("--no-qtaim-atomic-multipoles", dest="qtaim_atomic_multipoles", action="store_false")
    p.add_argument("--qtaim-multipole-max-rank", type=int, choices=[1,2], default=DEFAULTS["qtaim_multipole_max_rank"], help="Highest implemented atomic electronic multipole rank (1=dipole, 2=quadrupole)")
    p.add_argument("--qtaim-atomic-kinetic-diagnostic", dest="qtaim_atomic_kinetic_diagnostic", action="store_true", default=DEFAULTS["qtaim_atomic_kinetic_diagnostic"], help="Compute gradient-form kinetic diagnostic; not a validated relativistic Dirac kinetic energy")
    p.add_argument("--qtaim-cp-energy-diagnostic", dest="qtaim_cp_energy_diagnostic", action="store_true", default=DEFAULTS["qtaim_cp_energy_diagnostic"], help="Compute local G/V/H diagnostic quantities at CPs; these never gate scientific PASS")
    p.add_argument("--qtaim-energy-partition", choices=["none","diagnostic","iqa"], default=DEFAULTS["qtaim_energy_partition"], help="Atomic energy partition capability: diagnostic uses gradient kinetic only; relativistic IQA is not implemented for the engine's densities and fails closed in strict mode (IQA: catrina-scf --iqa; four-component DHF: catrina-scf --method dhf --iqa)")
    p.add_argument("--qtaim-surface-energy-flux", dest="qtaim_surface_energy_flux", action="store_true", default=DEFAULTS["qtaim_surface_energy_flux"], help="Request IAS energy-flux/Ehrenfest-force capability report; strict mode currently rejects this unvalidated quantity")
    p.add_argument("--qtaim-property-worker-guarded", dest="qtaim_property_worker_guarded", action="store_true", default=DEFAULTS["qtaim_property_worker_guarded"])
    p.add_argument("--qtaim-li-di-debug", action="store_true", default=DEFAULTS["qtaim_li_di_debug"], help="Log atomic S_A/LI/DI diagnostics before QTAIM closure validation")
    p.add_argument("--qtaim-aom-crosscheck-convergence", action="store_true", default=DEFAULTS["qtaim_aom_crosscheck_convergence"], help="Run the redundant occupied-spinor AOM cross-check at intermediate quadrature-convergence levels")
    p.add_argument("--qtaim-aom-crosscheck-strict", dest="qtaim_aom_crosscheck_strict", action="store_true", default=DEFAULTS["qtaim_aom_crosscheck_strict"], help="Require occupied-spinor AOM factorization to reproduce the direct density-matrix AOM populations and DI")
    p.add_argument("--qtaim-aom-crosscheck-production", dest="qtaim_aom_crosscheck_production", action="store_true", default=DEFAULTS["qtaim_aom_crosscheck_production"], help="Run the occupied-spinor AOM cross-check during normal production; off by default because direct density-matrix AOM is authoritative.")
    p.add_argument("--qtaim-kinetic-gradient-core", dest="qtaim_kinetic_gradient_core", action="store_true", default=DEFAULTS["qtaim_kinetic_gradient_core"], help="Fuse the gradient-form kinetic diagnostic only when an explicit kinetic/energy diagnostic is requested")
    p.add_argument("--no-qtaim-kinetic-gradient-core", dest="qtaim_kinetic_gradient_core", action="store_false")
    p.add_argument("--qtaim-property-worker-mb", type=int, default=DEFAULTS["qtaim_property_worker_mb"], help="Stage-local RAM budget estimate per property-field worker (MiB).")
    p.add_argument("--qtaim-property-pool-reuse", dest="qtaim_property_pool_reuse", action="store_true", default=DEFAULTS["qtaim_property_pool_reuse"])
    p.add_argument("--no-qtaim-property-pool-reuse", dest="qtaim_property_pool_reuse", action="store_false")
    p.add_argument("--qtaim-property-adaptive-block", dest="qtaim_property_adaptive_block", action="store_true", default=DEFAULTS["qtaim_property_adaptive_block"])
    p.add_argument("--no-qtaim-property-adaptive-block", dest="qtaim_property_adaptive_block", action="store_false")
    p.add_argument("--qtaim-property-bytes-per-point-floor", type=int, default=DEFAULTS["qtaim_property_bytes_per_point_floor"])
    p.add_argument("--qtaim-property-block-safety-fraction", type=float, default=DEFAULTS["qtaim_property_block_safety_fraction"])
    p.add_argument("--qtaim-property-aom-gemm", dest="qtaim_property_aom_gemm", action="store_true", default=DEFAULTS["qtaim_property_aom_gemm"], help="Use weighted-BLAS GEMM for basin overlap S_A after field-specific equivalence screening")
    p.add_argument("--no-qtaim-property-aom-gemm", dest="qtaim_property_aom_gemm", action="store_false")
    p.add_argument("--qtaim-property-aom-gemm-equivalence-probe", dest="qtaim_property_aom_gemm_equivalence_probe", action="store_true", default=DEFAULTS["qtaim_property_aom_gemm_equivalence_probe"])
    p.add_argument("--qtaim-property-aom-component-block-gemm", dest="qtaim_property_aom_component_block_gemm", action="store_true", default=DEFAULTS["qtaim_property_aom_component_block_gemm"])
    p.add_argument("--no-qtaim-property-aom-component-block-gemm", dest="qtaim_property_aom_component_block_gemm", action="store_false")
    p.add_argument("--qtaim-property-fused-unscreened-basis", dest="qtaim_property_fused_unscreened_basis", action="store_true", default=DEFAULTS["qtaim_property_fused_unscreened_basis"])
    p.add_argument("--no-qtaim-property-fused-unscreened-basis", dest="qtaim_property_fused_unscreened_basis", action="store_false")
    p.add_argument("--qtaim-property-occupied-mo-kernel", dest="qtaim_property_occupied_mo_kernel", action="store_true", default=DEFAULTS["qtaim_property_occupied_mo_kernel"])
    p.add_argument("--no-qtaim-property-occupied-mo-kernel", dest="qtaim_property_occupied_mo_kernel", action="store_false")
    p.add_argument("--qtaim-property-occupied-mo-dm-identity-tolerance", dest="qtaim_property_occupied_mo_dm_identity_tolerance", type=float, default=DEFAULTS["qtaim_property_occupied_mo_dm_identity_tolerance"])
    p.add_argument("--qtaim-property-occupied-mo-equivalence-probe", dest="qtaim_property_occupied_mo_equivalence_probe", action="store_true", default=DEFAULTS["qtaim_property_occupied_mo_equivalence_probe"])
    p.add_argument("--no-qtaim-property-occupied-mo-equivalence-probe", dest="qtaim_property_occupied_mo_equivalence_probe", action="store_false")
    p.add_argument("--no-qtaim-property-aom-gemm-equivalence-probe", dest="qtaim_property_aom_gemm_equivalence_probe", action="store_false")
    p.add_argument("--qtaim-property-aom-gemm-equivalence-probe-blocks", type=int, default=DEFAULTS["qtaim_property_aom_gemm_equivalence_probe_blocks"])
    p.add_argument("--qtaim-property-aom-gemm-full-audit", action="store_true", default=DEFAULTS["qtaim_property_aom_gemm_full_audit"], help="Run full-basin GEMM-vs-einsum S_A equivalence audit; validation mode only")
    p.add_argument("--qtaim-property-equivalence-probe", dest="qtaim_property_equivalence_probe", action="store_true", default=DEFAULTS["qtaim_property_equivalence_probe"])
    p.add_argument("--no-qtaim-property-equivalence-probe", dest="qtaim_property_equivalence_probe", action="store_false")
    p.add_argument("--qtaim-property-equivalence-probe-points", dest="qtaim_property_equivalence_probe_points", type=int, default=DEFAULTS["qtaim_property_equivalence_probe_points"], help="Number of deterministic points used by the strict property-kernel equivalence probe")
    p.add_argument("--qtaim-grid-gradient-parallel", dest="qtaim_grid_gradient_parallel", action="store_true", default=DEFAULTS["qtaim_grid_gradient_parallel"])
    p.add_argument("--no-qtaim-grid-gradient-parallel", dest="qtaim_grid_gradient_parallel", action="store_false")
    p.add_argument("--qtaim-grid-gradient-equivalence-probe", dest="qtaim_grid_gradient_equivalence_probe", action="store_true", default=DEFAULTS["qtaim_grid_gradient_equivalence_probe"])
    p.add_argument("--no-qtaim-grid-gradient-equivalence-probe", dest="qtaim_grid_gradient_equivalence_probe", action="store_false")
    p.add_argument("--qtaim-grid-gradient-equivalence-points", type=int, default=DEFAULTS["qtaim_grid_gradient_equivalence_points"])
    p.add_argument("--qtaim-grid-gradient-worker-mb", type=int, default=DEFAULTS["qtaim_grid_gradient_worker_mb"], help="Stage-local RAM budget estimate per grid-gradient worker (MiB)")
    p.add_argument("--qtaim-grid-gradient-cpu-fraction", type=float, default=DEFAULTS["qtaim_grid_gradient_cpu_fraction"], help="CPU fraction target for the grid-gradient prepass; memory guard may still throttle.")
    p.add_argument("--qtaim-grid-rho-first", action=argparse.BooleanOptionalAction, default=DEFAULTS["qtaim_grid_rho_first"], help="Evaluate rho first and defer expensive gradients to the unresolved boundary layer; this is a performance-only basin-assignment acceleration.")
    p.add_argument("--qtaim-multipole-population-tol", type=float, default=DEFAULTS["qtaim_multipole_population_tol"], help="Strict population cross-check tolerance for optional basin multipoles.")
    p.add_argument("--qtaim-grid-gradient-block-min", type=int, default=DEFAULTS["qtaim_grid_gradient_block_min"])
    p.add_argument("--qtaim-grid-scalar-block-max", type=int, default=DEFAULTS["qtaim_grid_scalar_block_max"])
    p.add_argument("--qtaim-scalar-block-workspace-mb", type=float, default=DEFAULTS["qtaim_scalar_block_workspace_mb"])
    p.add_argument("--qtaim-grid-gradient-block-max", type=int, default=DEFAULTS["qtaim_grid_gradient_block_max"])
    p.add_argument("--qtaim-grid-gradient-bytes-per-point", type=int, default=DEFAULTS["qtaim_grid_gradient_bytes_per_point"])
    p.add_argument("--qtaim-grid-gradient-block-safety-fraction", type=float, default=DEFAULTS["qtaim_grid_gradient_block_safety_fraction"])
    p.add_argument("--qtaim-grid-ao-screening", dest="qtaim_grid_ao_screening", action="store_true", default=DEFAULTS["qtaim_grid_ao_screening"])
    p.add_argument("--no-qtaim-grid-ao-screening", dest="qtaim_grid_ao_screening", action="store_false")
    p.add_argument("--qtaim-grid-ao-screening-min-nbas", type=int, default=DEFAULTS["qtaim_grid_ao_screening_min_nbas"])
    p.add_argument("--qtaim-grid-ao-screening-min-points", type=int, default=DEFAULTS["qtaim_grid_ao_screening_min_points"])
    p.add_argument("--qtaim-grid-ao-screening-cutoff", type=float, default=DEFAULTS["qtaim_grid_ao_screening_cutoff"])
    p.add_argument("--qtaim-grid-ao-screening-equivalence-probe", dest="qtaim_grid_ao_screening_equivalence_probe", action="store_true", default=DEFAULTS["qtaim_grid_ao_screening_equivalence_probe"])
    p.add_argument("--no-qtaim-grid-ao-screening-equivalence-probe", dest="qtaim_grid_ao_screening_equivalence_probe", action="store_false")
    p.add_argument("--qtaim-grid-ao-screening-equivalence-probe-points", type=int, default=DEFAULTS["qtaim_grid_ao_screening_equivalence_probe_points"])
    p.add_argument("--qtaim-cp-newton-gradient-line-search", dest="qtaim_cp_newton_gradient_line_search", action="store_true", default=DEFAULTS["qtaim_cp_newton_gradient_line_search"])
    p.add_argument("--no-qtaim-cp-newton-gradient-line-search", dest="qtaim_cp_newton_gradient_line_search", action="store_false")
    p.add_argument("--qtaim-cp-newton-batch-solve", dest="qtaim_cp_newton_batch_solve", action="store_true", default=DEFAULTS["qtaim_cp_newton_batch_solve"])
    p.add_argument("--no-qtaim-cp-newton-batch-solve", dest="qtaim_cp_newton_batch_solve", action="store_false")
    p.add_argument("--qtaim-grid-assignment-mode", choices=["hybrid_offgrid","offgrid","legacy"], default=DEFAULTS["qtaim_grid_assignment_mode"])
    p.add_argument("--qtaim-cellular-vectorized", dest="qtaim_cellular_vectorized", action="store_true", default=DEFAULTS["qtaim_cellular_vectorized"])
    p.add_argument("--no-qtaim-cellular-vectorized", dest="qtaim_cellular_vectorized", action="store_false")
    p.add_argument("--qtaim-cellular-max-rounds", type=int, default=DEFAULTS["qtaim_cellular_max_rounds"])
    p.add_argument("--qtaim-cellular-batch-size", type=int, default=DEFAULTS["qtaim_cellular_batch_size"])
    p.add_argument("--qtaim-parallel-diagnostics", dest="qtaim_parallel_diagnostics", action="store_true", default=DEFAULTS["qtaim_parallel_diagnostics"])
    p.add_argument("--no-qtaim-parallel-diagnostics", dest="qtaim_parallel_diagnostics", action="store_false")
    p.add_argument("--qtaim-parallel-telemetry-seconds", type=float, default=DEFAULTS["qtaim_parallel_telemetry_seconds"])
    p.add_argument("--qtaim-parallel-start-method", choices=["auto","fork","forkserver","spawn"], default=DEFAULTS["qtaim_parallel_start_method"])
    p.add_argument("--qtaim-hdf5-prefork-guard", dest="qtaim_hdf5_prefork_guard", action="store_true", default=DEFAULTS["qtaim_hdf5_prefork_guard"])
    p.add_argument("--no-qtaim-hdf5-prefork-guard", dest="qtaim_hdf5_prefork_guard", action="store_false")
    p.add_argument("--qtaim-parallel-smoke-test", dest="qtaim_parallel_smoke_test", action="store_true", default=DEFAULTS["qtaim_parallel_smoke_test"])
    p.add_argument("--no-qtaim-parallel-smoke-test", dest="qtaim_parallel_smoke_test", action="store_false")
    p.add_argument("--qtaim-parallel-concurrency-barrier", dest="qtaim_parallel_concurrency_barrier", action="store_true", default=DEFAULTS["qtaim_parallel_concurrency_barrier"])
    p.add_argument("--no-qtaim-parallel-concurrency-barrier", dest="qtaim_parallel_concurrency_barrier", action="store_false")
    p.add_argument("--qtaim-parallel-probe-seconds", type=float, default=DEFAULTS["qtaim_parallel_probe_seconds"])
    p.add_argument("--qtaim-parallel-probe-timeout", type=float, default=DEFAULTS["qtaim_parallel_probe_timeout"])
    p.add_argument("--qtaim-parallel-audit", dest="qtaim_parallel_audit", action="store_true", default=DEFAULTS["qtaim_parallel_audit"])
    p.add_argument("--no-qtaim-parallel-audit", dest="qtaim_parallel_audit", action="store_false")
    p.add_argument("--qtaim-parallel-audit-points", type=int, default=DEFAULTS["qtaim_parallel_audit_points"])
    p.add_argument("--qtaim-parallel-audit-label-tol", type=float, default=DEFAULTS["qtaim_parallel_audit_label_tol"])
    p.add_argument("--qtaim-parallel-audit-arc-abs-tol", type=float, default=DEFAULTS["qtaim_parallel_audit_arc_abs_tol"])
    p.add_argument("--qtaim-parallel-audit-arc-rel-tol", type=float, default=DEFAULTS["qtaim_parallel_audit_arc_rel_tol"])
    p.add_argument("--qtaim-parallel-chunksize", type=int, default=DEFAULTS["qtaim_parallel_chunksize"])
    p.add_argument("--qtaim-parallel-min-tasks-per-worker", type=int, default=DEFAULTS["qtaim_parallel_min_tasks_per_worker"])
    p.add_argument("--qtaim-parallel-dynamic-chunk-factor", type=int, default=DEFAULTS["qtaim_parallel_dynamic_chunk_factor"])
    p.add_argument("--qtaim-parallel-worker-rss-safety-factor", type=float, default=DEFAULTS["qtaim_parallel_worker_rss_safety_factor"])
    p.add_argument("--qtaim-parallel-rss-warn-mb", type=float, default=DEFAULTS["qtaim_parallel_rss_warn_mb"])
    p.add_argument("--qtaim-parallel-profile", dest="qtaim_parallel_profile", action="store_true", default=DEFAULTS["qtaim_parallel_profile"])
    p.add_argument("--no-qtaim-parallel-profile", dest="qtaim_parallel_profile", action="store_false")
    p.add_argument("--qtaim-recovery-parallel", action=argparse.BooleanOptionalAction, default=DEFAULTS["qtaim_recovery_parallel"],
                    help="Use the validated QTAIM multiprocessing pool for unresolved-point recovery.")
    p.add_argument("--qtaim-recovery-worker-factor", type=int, default=DEFAULTS["qtaim_recovery_worker_factor"],
                    help="Conservative multiplier for recovery pool size relative to proven active workers.")
    p.add_argument("--qtaim-recovery-integrator", choices=["silvi_rk2","rk45_scalar","adaptive_heun_vectorized"],
                    default=DEFAULTS["qtaim_recovery_integrator"],
                    help="Recovery backend; strict production uses the literature-based Silvi off-grid RK2 path, with scalar Dormand--Prince RK45 as independent fallback/reference.")
    p.add_argument("--qtaim-recovery-strict-fallback-to-rk45", dest="qtaim_recovery_strict_fallback_to_rk45",
                    action="store_true", default=DEFAULTS["qtaim_recovery_strict_fallback_to_rk45"],
                    help="When strict recovery-vectorized validation fails, switch automatically to scalar RK45.")
    p.add_argument("--no-qtaim-recovery-strict-fallback-to-rk45", dest="qtaim_recovery_strict_fallback_to_rk45",
                    action="store_false")
    p.add_argument("--qtaim-recovery-terminal-progress", action=argparse.BooleanOptionalAction, default=DEFAULTS["qtaim_recovery_terminal_progress"])
    p.add_argument("--qtaim-recovery-terminal-refresh-seconds", type=float, default=DEFAULTS["qtaim_recovery_terminal_refresh_seconds"])
    p.add_argument("--qtaim-recovery-plain-status-seconds", type=float, default=DEFAULTS["qtaim_recovery_plain_status_seconds"])
    p.add_argument("--qtaim-recovery-live-state", action=argparse.BooleanOptionalAction, default=DEFAULTS["qtaim_recovery_live_state"])
    p.add_argument("--qtaim-recovery-checkpoint", action=argparse.BooleanOptionalAction, default=DEFAULTS["qtaim_recovery_checkpoint"])
    p.add_argument("--qtaim-recovery-checkpoint-every", type=int, default=DEFAULTS["qtaim_recovery_checkpoint_every"])
    p.add_argument("--qtaim-trace-progress-seconds", type=float, default=DEFAULTS["qtaim_trace_progress_seconds"])
    p.add_argument("--qtaim-trace-watchdog-seconds", type=float, default=DEFAULTS["qtaim_trace_watchdog_seconds"])
    p.add_argument("--qtaim-trace-terminal-progress", action=argparse.BooleanOptionalAction, default=DEFAULTS["qtaim_trace_terminal_progress"])
    p.add_argument("--qtaim-trace-terminal-refresh-seconds", type=float, default=DEFAULTS["qtaim_trace_terminal_refresh_seconds"])
    p.add_argument("--qtaim-trace-plain-status-seconds", type=float, default=DEFAULTS["qtaim_trace_plain_status_seconds"], help="Emit a low-rate human-readable trace heartbeat even when terminal carriage-return rendering is unavailable.")
    p.add_argument("--qtaim-trace-live-state-seconds", type=float, default=DEFAULTS["qtaim_trace_live_state_seconds"], help="Persist an atomic grid_trace_live.json snapshot at this cadence.")
    p.add_argument("--qtaim-trace-watchdog-terminal-warnings", action=argparse.BooleanOptionalAction, default=DEFAULTS["qtaim_trace_watchdog_terminal_warnings"])
    p.add_argument("--qtaim-trace-watchdog-repeat-seconds", type=float, default=DEFAULTS["qtaim_trace_watchdog_repeat_seconds"])
    p.add_argument("--qtaim-trace-timeout-seconds", type=float, default=DEFAULTS["qtaim_trace_timeout_seconds"])
    p.add_argument("--qtaim-trace-step-budget-per-block", type=int, default=DEFAULTS["qtaim_trace_step_budget_per_block"])
    p.add_argument("--qtaim-trace-min-block-points", type=int, default=DEFAULTS["qtaim_trace_min_block_points"])
    p.add_argument("--qtaim-trace-large-system-ao", type=int, default=DEFAULTS["qtaim_trace_large_system_ao"])
    p.add_argument("--qtaim-trace-stagnation-reverse-steps", type=int, default=DEFAULTS["qtaim_trace_stagnation_reverse_steps"])
    p.add_argument("--qtaim-trace-stagnation-dot", type=float, default=DEFAULTS["qtaim_trace_stagnation_dot"])
    p.add_argument("--qtaim-trace-cp-gradient-trigger", type=float, default=DEFAULTS["qtaim_trace_cp_gradient_trigger"])
    p.add_argument("--qtaim-trace-low-gradient-continue", type=float, default=DEFAULTS["qtaim_trace_low_gradient_continue"])
    p.add_argument("--qtaim-trace-low-gradient-reg-floor", type=float, default=DEFAULTS["qtaim_trace_low_gradient_reg_floor"])
    p.add_argument("--qtaim-trace-low-gradient-max-steps", type=int, default=DEFAULTS["qtaim_trace_low_gradient_max_steps"])
    p.add_argument("--qtaim-trace-low-gradient-rho-progress-tol", type=float, default=DEFAULTS["qtaim_trace_low_gradient_rho_progress_tol"])
    p.add_argument("--qtaim-trace-low-gradient-backtrack-limit", type=int, default=DEFAULTS["qtaim_trace_low_gradient_backtrack_limit"])
    p.add_argument("--qtaim-trace-low-gradient-step-cap", type=float, default=DEFAULTS["qtaim_trace_low_gradient_step_cap"])
    p.add_argument("--qtaim-trace-low-gradient-direction-memory", action=argparse.BooleanOptionalAction, default=DEFAULTS["qtaim_trace_low_gradient_direction_memory"])
    p.add_argument("--qtaim-trace-validation-require-terminal-nuclear", action=argparse.BooleanOptionalAction, default=DEFAULTS["qtaim_trace_validation_require_terminal_nuclear"])
    p.add_argument("--qtaim-trace-dependency-quarantine", action=argparse.BooleanOptionalAction, default=DEFAULTS["qtaim_trace_dependency_quarantine"])
    p.add_argument("--qtaim-trace-partition-reconciliation-strict", action=argparse.BooleanOptionalAction, default=DEFAULTS["qtaim_trace_partition_reconciliation_strict"])
    p.add_argument("--qtaim-trace-timeout-progress-step-threshold", type=int, default=DEFAULTS["qtaim_trace_timeout_progress_step_threshold"])
    p.add_argument("--qtaim-trace-timeout-progress-grace-factor", type=float, default=DEFAULTS["qtaim_trace_timeout_progress_grace_factor"])
    p.add_argument("--qtaim-trace-heartbeat-seconds", type=float, default=DEFAULTS["qtaim_trace_heartbeat_seconds"])
    p.add_argument("--qtaim-trace-heartbeat-steps", type=int, default=DEFAULTS["qtaim_trace_heartbeat_steps"])
    p.add_argument("--qtaim-trace-max-inflight-factor", type=int, default=DEFAULTS["qtaim_trace_max_inflight_factor"])
    p.add_argument("--qtaim-trace-checkpoint", dest="qtaim_trace_checkpoint", action="store_true", default=DEFAULTS["qtaim_trace_checkpoint"])
    p.add_argument("--no-qtaim-trace-checkpoint", dest="qtaim_trace_checkpoint", action="store_false")
    p.add_argument("--qtaim-trace-resume", dest="qtaim_trace_resume", action="store_true", default=DEFAULTS["qtaim_trace_resume"])
    p.add_argument("--no-qtaim-trace-resume", dest="qtaim_trace_resume", action="store_false")
    p.add_argument("--qtaim-trace-resume-strict", dest="qtaim_trace_resume_strict", action="store_true", default=DEFAULTS["qtaim_trace_resume_strict"])
    p.add_argument("--no-qtaim-trace-resume-strict", dest="qtaim_trace_resume_strict", action="store_false")
    p.add_argument("--qtaim-swap-guard-fraction", type=float, default=DEFAULTS["qtaim_swap_guard_fraction"])
    p.add_argument("--qtaim-kdtree-workers", type=int, default=DEFAULTS["qtaim_kdtree_workers"], help="Native cKDTree query workers; 0 selects the QTAIM CPU target")
    p.add_argument("--qtaim-neighbor-count", type=int, default=DEFAULTS["qtaim_neighbor_count"])
    p.add_argument("--qtaim-neighbor-min-consensus", type=int, default=DEFAULTS["qtaim_neighbor_min_consensus"])
    p.add_argument("--qtaim-neighbor-consensus-fraction", type=float, default=DEFAULTS["qtaim_neighbor_consensus_fraction"])
    p.add_argument("--qtaim-neighbor-distance-factor", type=float, default=DEFAULTS["qtaim_neighbor_distance_factor"])
    p.add_argument("--qtaim-density-ordered-graph-rescue", action=argparse.BooleanOptionalAction, default=DEFAULTS["qtaim_density_ordered_graph_rescue"])
    p.add_argument("--qtaim-graph-rescue-min-higher", type=int, default=DEFAULTS["qtaim_graph_rescue_min_higher"])
    p.add_argument("--qtaim-graph-rescue-density-eps", type=float, default=DEFAULTS["qtaim_graph_rescue_density_eps"])
    p.add_argument("--qtaim-graph-rescue-dcomp-bohr", type=float, default=DEFAULTS["qtaim_graph_rescue_dcomp_bohr"])
    p.add_argument("--qtaim-graph-rescue-validation", action=argparse.BooleanOptionalAction, default=DEFAULTS["qtaim_graph_rescue_validation"])
    p.add_argument("--qtaim-graph-rescue-validation-points", type=int, default=DEFAULTS["qtaim_graph_rescue_validation_points"])
    p.add_argument("--qtaim-graph-rescue-eta-window", type=int, default=DEFAULTS["qtaim_graph_rescue_eta_window"])
    p.add_argument("--qtaim-recovery-wavefront-rescue", action=argparse.BooleanOptionalAction, default=DEFAULTS["qtaim_recovery_wavefront_rescue"])
    p.add_argument("--qtaim-discrete-ascent-seed-cache", action=argparse.BooleanOptionalAction, default=DEFAULTS["qtaim_discrete_ascent_seed_cache"])
    p.add_argument("--qtaim-discrete-ascent-top-paths", type=int, default=DEFAULTS["qtaim_discrete_ascent_top_paths"])
    p.add_argument("--qtaim-discrete-ascent-max-hops", type=int, default=DEFAULTS["qtaim_discrete_ascent_max_hops"])
    p.add_argument("--qtaim-discrete-ascent-dcomp-bohr", type=float, default=DEFAULTS["qtaim_discrete_ascent_dcomp_bohr"])
    p.add_argument("--qtaim-discrete-ascent-max-hop-factor", type=float, default=DEFAULTS["qtaim_discrete_ascent_max_hop_factor"])
    p.add_argument("--qtaim-discrete-ascent-density-eps", type=float, default=DEFAULTS["qtaim_discrete_ascent_density_eps"])
    p.add_argument("--qtaim-discrete-ascent-min-endpoint-consensus", type=int, default=DEFAULTS["qtaim_discrete_ascent_min_endpoint_consensus"])
    p.add_argument("--qtaim-discrete-ascent-validate", action=argparse.BooleanOptionalAction, default=DEFAULTS["qtaim_discrete_ascent_validate"])
    p.add_argument("--qtaim-discrete-ascent-validate-points", type=int, default=DEFAULTS["qtaim_discrete_ascent_validate_points"])
    p.add_argument("--qtaim-discrete-ascent-require-dual-path", action=argparse.BooleanOptionalAction, default=DEFAULTS["qtaim_discrete_ascent_require_dual_path"])
    p.add_argument("--qtaim-discrete-ascent-gradient-gate", action=argparse.BooleanOptionalAction, default=DEFAULTS["qtaim_discrete_ascent_gradient_gate"])
    p.add_argument("--qtaim-discrete-ascent-gradient-cosine-min", type=float, default=DEFAULTS["qtaim_discrete_ascent_gradient_cosine_min"])
    p.add_argument("--qtaim-discrete-ascent-gradient-margin", type=float, default=DEFAULTS["qtaim_discrete_ascent_gradient_margin"])
    p.add_argument("--qtaim-trace-seed-capture", action=argparse.BooleanOptionalAction, default=DEFAULTS["qtaim_trace_seed_capture"])
    p.add_argument("--qtaim-trace-seed-capture-radius", type=float, default=DEFAULTS["qtaim_trace_seed_capture_radius"])
    p.add_argument("--qtaim-trace-seed-capture-cosine-min", type=float, default=DEFAULTS["qtaim_trace_seed_capture_cosine_min"])
    p.add_argument("--qtaim-trace-seed-capture-min-same-label", type=int, default=DEFAULTS["qtaim_trace_seed_capture_min_same_label"])
    p.add_argument("--qtaim-trace-seed-capture-k", type=int, default=DEFAULTS["qtaim_trace_seed_capture_k"])
    p.add_argument("--qtaim-trace-seed-capture-margin", type=float, default=DEFAULTS["qtaim_trace_seed_capture_margin"])
    p.add_argument("--qtaim-trace-seed-capture-rho-eps", type=float, default=DEFAULTS["qtaim_trace_seed_capture_rho_eps"])
    p.add_argument("--qtaim-trace-seed-capture-check-every", type=int, default=DEFAULTS["qtaim_trace_seed_capture_check_every"])
    p.add_argument("--qtaim-tail-screening", dest="qtaim_tail_screening", action="store_true", default=DEFAULTS["qtaim_tail_screening"])
    p.add_argument("--no-qtaim-tail-screening", dest="qtaim_tail_screening", action="store_false")
    p.add_argument("--qtaim-tail-electron-budget", type=float, default=DEFAULTS["qtaim_tail_electron_budget"])
    p.add_argument("--qtaim-tail-moment-budget", type=float, default=DEFAULTS["qtaim_tail_moment_budget"])
    p.add_argument("--qtaim-tail-gradient-tol", type=float, default=DEFAULTS["qtaim_tail_gradient_tol"])
    p.add_argument("--qtaim-tail-rho-floor", type=float, default=DEFAULTS["qtaim_tail_rho_floor"])
    p.add_argument("--qtaim-trust-sphere", dest="qtaim_trust_sphere", action="store_true", default=DEFAULTS["qtaim_trust_sphere"])
    p.add_argument("--no-qtaim-trust-sphere", dest="qtaim_trust_sphere", action="store_false")
    p.add_argument("--qtaim-trust-sphere-angle-deg", type=float, default=DEFAULTS["qtaim_trust_sphere_angle_deg"])
    p.add_argument("--qtaim-trust-sphere-shell-start", type=float, default=DEFAULTS["qtaim_trust_sphere_shell_start"])
    p.add_argument("--qtaim-trust-sphere-shell-step", type=float, default=DEFAULTS["qtaim_trust_sphere_shell_step"])
    p.add_argument("--qtaim-trust-sphere-shell-max", type=float, default=DEFAULTS["qtaim_trust_sphere_shell_max"])
    p.add_argument("--qtaim-trust-sphere-angular-points", type=int, default=DEFAULTS["qtaim_trust_sphere_angular_points"])
    p.add_argument("--qtaim-trust-sphere-min-radius", type=float, default=DEFAULTS["qtaim_trust_sphere_min_radius"])
    p.add_argument("--qtaim-trust-sphere-angular-stability", action=argparse.BooleanOptionalAction, default=DEFAULTS["qtaim_trust_sphere_angular_stability"])
    p.add_argument("--qtaim-trust-sphere-angular-stability-fraction", type=float, default=DEFAULTS["qtaim_trust_sphere_angular_stability_fraction"])
    p.add_argument("--qtaim-trust-sphere-stability-gate", action=argparse.BooleanOptionalAction, default=DEFAULTS["qtaim_trust_sphere_stability_gate"],
                   help="Promote high/low trust-sphere stability disagreement to a strict forensic gate; production default is diagnostic-only.")
    p.add_argument("--qtaim-trust-sphere-radial-closure-tol", type=float, default=DEFAULTS["qtaim_trust_sphere_radial_closure_tol"])
    p.add_argument("--qtaim-trust-sphere-audit-cache", action=argparse.BooleanOptionalAction,
                   default=DEFAULTS["qtaim_trust_sphere_audit_cache"])
    p.add_argument("--qtaim-trust-sphere-log-shells", action=argparse.BooleanOptionalAction,
                   default=DEFAULTS["qtaim_trust_sphere_log_shells"])
    p.add_argument("--qtaim-trust-sphere-boundary-refinement", action=argparse.BooleanOptionalAction,
                   default=DEFAULTS["qtaim_trust_sphere_boundary_refinement"])
    p.add_argument("--qtaim-trust-sphere-boundary-refinement-steps", type=int,
                   default=DEFAULTS["qtaim_trust_sphere_boundary_refinement_steps"])

    p.add_argument("--cp-solver", choices=["vectorized_newton","least_squares"], default=DEFAULTS["cp_solver"])
    p.add_argument("--cp-newton-block", type=int, default=DEFAULTS["cp_newton_block"])
    p.add_argument("--cp-newton-max-iter", type=int, default=DEFAULTS["cp_newton_max_iter"])
    p.add_argument("--cp-newton-backtrack", type=float, default=DEFAULTS["cp_newton_backtrack"])
    p.add_argument("--cp-newton-armijo", type=float, default=DEFAULTS["cp_newton_armijo"])
    p.add_argument("--cp-newton-max-step", type=float, default=DEFAULTS["cp_newton_max_step"])
    p.add_argument("--cp-newton-screen-grad", type=float, default=DEFAULTS["cp_newton_screen_grad"])
    p.add_argument("--cp-newton-strict-grad", type=float, default=DEFAULTS["cp_newton_strict_grad"])
    p.add_argument("--cp-newton-step-tol", type=float, default=DEFAULTS["cp_newton_step_tol"],
                   help="A CP is also converged when the Newton step |H^-1 grad rho| is below this (bohr); needed near heavy nuclei")
    p.add_argument("--cp-seed-grid-primary", type=float, default=DEFAULTS["cp_seed_grid_primary"])
    p.add_argument("--cp-seed-grid-secondary", type=float, default=DEFAULTS["cp_seed_grid_secondary"])
    p.add_argument("--cp-seed-grid-recovery", type=float, default=DEFAULTS["cp_seed_grid_recovery"])
    p.add_argument("--cp-pair-directed-enabled", dest="cp_pair_directed_enabled", action="store_true", default=DEFAULTS["cp_pair_directed_enabled"])
    p.add_argument("--no-cp-pair-directed-enabled", dest="cp_pair_directed_enabled", action="store_false")
    p.add_argument("--cp-pair-directed-points", type=int, default=DEFAULTS["cp_pair_directed_points"])
    p.add_argument("--cp-pair-directed-bracket-tol", type=float, default=DEFAULTS["cp_pair_directed_bracket_tol"])
    p.add_argument("--cp-pair-directed-min-rho", type=float, default=DEFAULTS["cp_pair_directed_min_rho"])
    p.add_argument("--cp-pair-directed-fallback-candidates-per-pair", type=int, default=DEFAULTS["cp_pair_directed_fallback_candidates_per_pair"])
    p.add_argument("--cp-production-enable-pair-low-gradient-fallback", action="store_true", default=DEFAULTS["cp_production_enable_pair_low_gradient_fallback"], help="Enable lowest-gradient fallback seeds on all production atom pairs; recovery mode retains this tier automatically.")
    p.add_argument("--cp-pair-directed-use-scipy-polish", dest="cp_pair_directed_use_scipy_polish", action="store_true", default=DEFAULTS["cp_pair_directed_use_scipy_polish"])
    p.add_argument("--no-cp-pair-directed-use-scipy-polish", dest="cp_pair_directed_use_scipy_polish", action="store_false")
    p.add_argument("--cp-pair-directed-max-nfev", type=int, default=DEFAULTS["cp_pair_directed_max_nfev"])
    p.add_argument("--cp-pair-directed-diatomic-fastpath", dest="cp_pair_directed_diatomic_fastpath", action="store_true", default=DEFAULTS["cp_pair_directed_diatomic_fastpath"])
    p.add_argument("--no-cp-pair-directed-diatomic-fastpath", dest="cp_pair_directed_diatomic_fastpath", action="store_false")
    p.add_argument("--cp-pair-directed-max-pairs", type=int, default=DEFAULTS["cp_pair_directed_max_pairs"])
    p.add_argument("--cp-evidence-pair-distance", type=float, default=DEFAULTS["cp_evidence_pair_distance"])
    p.add_argument("--cp-evidence-recovery-pair-distance", type=float, default=DEFAULTS["cp_evidence_recovery_pair_distance"])
    p.add_argument("--cp-evidence-pair-line-points", type=int, default=DEFAULTS["cp_evidence_pair_line_points"])
    p.add_argument("--cp-evidence-recovery-pair-line-points", type=int, default=DEFAULTS["cp_evidence_recovery_pair_line_points"])
    p.add_argument("--cp-trust-radius", type=float, default=DEFAULTS["cp_trust_radius"])
    p.add_argument("--cp-seed-adaptive", dest="cp_seed_adaptive", action="store_true", default=DEFAULTS["cp_seed_adaptive"])
    p.add_argument("--no-cp-seed-adaptive", dest="cp_seed_adaptive", action="store_false")
    p.add_argument("--cp-seed-min-confirmations", type=int, default=DEFAULTS["cp_seed_min_confirmations"])
    p.add_argument("--no-qtaim-property-worker-guarded", dest="qtaim_property_worker_guarded", action="store_false")
    p.add_argument("--qtaim-ias-mesh-reuse", dest="qtaim_ias_mesh_reuse", action="store_true", default=DEFAULTS["qtaim_ias_mesh_reuse"])
    p.add_argument("--no-qtaim-ias-mesh-reuse", dest="qtaim_ias_mesh_reuse", action="store_false")
    p.add_argument("--qtaim-ias-mesh-require-persistent", dest="qtaim_ias_mesh_require_persistent", action="store_true", default=DEFAULTS["qtaim_ias_mesh_require_persistent"], help="Require a disk-persisted, validated IAS mesh in strict mode")
    p.add_argument("--no-qtaim-ias-mesh-require-persistent", dest="qtaim_ias_mesh_require_persistent", action="store_false")
    p.add_argument("--qtaim-ias-mesh-validate-on-write", dest="qtaim_ias_mesh_validate_on_write", action="store_true", default=DEFAULTS["qtaim_ias_mesh_validate_on_write"])
    p.add_argument("--qtaim-mesh-zero-area-tol", type=float, default=DEFAULTS["qtaim_mesh_zero_area_tol"], help="Minimum allowed IAS triangle area in strict persisted-mesh validation")
    p.add_argument("--qtaim-mesh-duplicate-tol", type=float, default=DEFAULTS["qtaim_mesh_duplicate_tol"])
    p.add_argument("--ias-adaptive", dest="ias_adaptive", action="store_true", default=DEFAULTS["ias_adaptive"], help="Enable adaptive IAS mesh refinement and surface-convergence QC")
    p.add_argument("--qtaim-compact-oneshot-ias", dest="qtaim_compact_oneshot_ias", action=argparse.BooleanOptionalAction, default=DEFAULTS["qtaim_compact_oneshot_ias"], help="Use AIMAll/Proaim-inspired one-shot compact-diatomic IAS spacing construction")
    p.add_argument("--qtaim-compact-oneshot-defer-flux-diagnostics", dest="qtaim_compact_oneshot_defer_flux_diagnostics", action="store_true", default=DEFAULTS["qtaim_compact_oneshot_defer_flux_diagnostics"])
    p.add_argument("--no-qtaim-compact-oneshot-defer-flux-diagnostics", dest="qtaim_compact_oneshot_defer_flux_diagnostics", action="store_false")
    p.add_argument("--no-ias-adaptive", dest="ias_adaptive", action="store_false")
    p.add_argument("--ias-target-spacing", type=float, default=DEFAULTS["ias_target_spacing"])
    p.add_argument("--qtaim-ias-allow-small-system-open-ray-completion", action=argparse.BooleanOptionalAction,
                   default=DEFAULTS["qtaim_ias_allow_small_system_open_ray_completion"])
    p.add_argument("--qtaim-ias-open-ray-max-atoms", type=int,
                   default=DEFAULTS["qtaim_ias_open_ray_max_atoms"])
    p.add_argument("--qtaim-ias-auto-open-ray-local-probe", action=argparse.BooleanOptionalAction,
                   default=DEFAULTS["qtaim_ias_auto_open_ray_local_probe_enabled"])
    p.add_argument("--qtaim-ias-auto-open-ray-local-validation-points", type=int,
                   default=DEFAULTS["qtaim_ias_auto_open_ray_local_validation_points"])
    p.add_argument("--ias-bcp-angular-sampling", choices=("uniform","quotient"), default=DEFAULTS["ias_bcp_angular_sampling"])
    p.add_argument("--ias-bcp-angular-ratio-cap", type=float, default=DEFAULTS["ias_bcp_angular_ratio_cap"])
    p.add_argument("--ias-min-refinement-levels", type=int, default=DEFAULTS["ias_min_refinement_levels"])
    p.add_argument("--ias-max-refinement-levels", type=int, default=DEFAULTS["ias_max_refinement_levels"])
    p.add_argument("--ias-max-vertices", type=int, default=DEFAULTS["ias_max_vertices"])
    p.add_argument("--ias-gradient-regeneration-max-vertices", type=int, default=DEFAULTS["ias_gradient_regeneration_max_vertices"])
    p.add_argument("--ias-gradient-regeneration-max-angular-points", type=int, default=DEFAULTS["ias_gradient_regeneration_max_angular_points"], help="Maximum IAS gradient-path angular lanes available to the spacing planner; the measured spacing demand remains authoritative.")
    p.add_argument("--ias-area-rtol", type=float, default=DEFAULTS["ias_area_rtol"])
    p.add_argument("--ias-area-atol", type=float, default=DEFAULTS["ias_area_atol"])
    p.add_argument("--ias-flux-rms-tol", type=float, default=DEFAULTS["ias_flux_rms_tol"])
    p.add_argument("--qtaim-zero-flux-surface-weighted-p95", dest="qtaim_zero_flux_surface_weighted_p95", action="store_true", default=DEFAULTS["qtaim_zero_flux_surface_weighted_p95"])
    p.add_argument("--no-qtaim-zero-flux-surface-weighted-p95", dest="qtaim_zero_flux_surface_weighted_p95", action="store_false")
    p.add_argument("--ias-flux-max-tol", type=float, default=DEFAULTS["ias_flux_max_tol"])
    p.add_argument("--qtaim-ray-seam-label-routing", action=argparse.BooleanOptionalAction,
                   default=DEFAULTS["qtaim_ray_seam_label_routing"],
                   help="Classify rays that cross the interatomic surfaces within --qtaim-ray-seam-label-radius of a "
                        "bounding ring CP by gradient-path labels (bisection) instead of by the mesh crossing")
    p.add_argument("--qtaim-ray-seam-label-radius", type=float, default=DEFAULTS["qtaim_ray_seam_label_radius"],
                   help="Radius (bohr) of the seam zone around ring CPs (default 0.6)")
    p.add_argument("--ias-unresolved-lane-label-band", action=argparse.BooleanOptionalAction,
                   default=DEFAULTS["ias_unresolved_lane_label_band"],
                   help="Remove the few IAS lanes whose descent stalls and classify rays next to them by labels")
    p.add_argument("--ias-unresolved-lane-max-fraction", type=float, default=DEFAULTS["ias_unresolved_lane_max_fraction"])
    p.add_argument("--qtaim-ray-nna-label-routing", action=argparse.BooleanOptionalAction,
                   default=DEFAULTS["qtaim_ray_nna_label_routing"],
                   help="Classify every ray that crosses a surface of a non-nuclear attractor by gradient-path labels")
    p.add_argument("--ias-flux-robust-screen", action=argparse.BooleanOptionalAction, default=DEFAULTS["ias_flux_robust_screen"],
                   help="Accept the pre-volume zero-flux sample on robust statistics (p95, mean, gradient-weighted rms, "
                        "area fraction above --ias-flux-max-tol) when only rms/max fail on low-gradient seams")
    p.add_argument("--ias-flux-bad-area-fraction-tol", type=float, default=DEFAULTS["ias_flux_bad_area_fraction_tol"])
    p.add_argument("--ias-max-edge-factor", type=float, default=DEFAULTS["ias_max_edge_factor"])
    p.add_argument("--ias-max-aspect", type=float, default=DEFAULTS["ias_max_aspect"])
    p.add_argument("--ias-min-triangle-angle-deg", type=float, default=DEFAULTS["ias_min_triangle_angle_deg"])
    p.add_argument("--ias-refine-fraction", type=float, default=DEFAULTS["ias_refine_fraction"])
    p.add_argument("--ias-min-edge-refine", type=float, default=DEFAULTS["ias_min_edge_refine"])
    p.add_argument("--ias-flux-p95-tol", type=float, default=DEFAULTS["ias_flux_p95_tol"])
    p.add_argument("--ias-flux-area-tol", type=float, default=DEFAULTS["ias_flux_area_tol"])
    p.add_argument("--ias-edge-p95-factor", type=float, default=DEFAULTS["ias_edge_p95_factor"])
    p.add_argument("--ias-aspect-p95", type=float, default=DEFAULTS["ias_aspect_p95"])
    p.add_argument("--ias-min-angular-separation-fraction", type=float, default=DEFAULTS["ias_min_angular_separation_fraction"])
    p.add_argument("--ias-surface-probe-min", type=float, default=DEFAULTS["ias_surface_probe_min"])
    p.add_argument("--ias-surface-probe-max-fraction", type=float, default=DEFAULTS["ias_surface_probe_max_fraction"])
    p.add_argument("--ias-surface-probe-growth", type=float, default=DEFAULTS["ias_surface_probe_growth"])
    p.add_argument("--ias-surface-event-displacement-factor", type=float, default=DEFAULTS["ias_surface_event_displacement_factor"])
    p.add_argument("--ias-envelope-rho-tol", type=float, default=DEFAULTS["ias_envelope_rho_tol"],
                   help="Density envelope: retain low-density IAS tail in the mesh but exclude it from surface-quality and zero-flux gates.")
    p.add_argument("--ias-surface-model", choices=["pca_plane","quadratic_mls"], default=DEFAULTS["ias_surface_model"])
    p.add_argument("--ias-quadratic-surface", dest="ias_quadratic_surface", action="store_true", default=DEFAULTS["ias_quadratic_surface"])
    p.add_argument("--no-ias-quadratic-surface", dest="ias_quadratic_surface", action="store_false")
    p.add_argument("--ias-bcp-ring-points", type=int, default=DEFAULTS["ias_bcp_ring_points"])
    p.add_argument("--ias-proaim-infinite-density-rho-cutoff", type=float, default=DEFAULTS["ias_proaim_infinite_density_rho_cutoff"])
    p.add_argument("--ias-proaim-surface-path-step", type=float, default=DEFAULTS["ias_proaim_surface_path_step"])
    p.add_argument("--ias-proaim-surface-path-max-points", type=int, default=DEFAULTS["ias_proaim_surface_path_max_points"])
    p.add_argument("--ias-proaim-initial-trajectories", type=int, default=DEFAULTS["ias_proaim_initial_trajectories"])
    p.add_argument("--ias-proaim-rcp-adaptive-endpoint-gap-priority", action=argparse.BooleanOptionalAction, default=DEFAULTS["ias_proaim_rcp_adaptive_endpoint_gap_priority"])
    p.add_argument("--ias-proaim-max-surface-trajectory-spacing", type=float, default=DEFAULTS["ias_proaim_max_surface_trajectory_spacing"])
    p.add_argument("--ias-proaim-triangulation-spacing", type=float, default=DEFAULTS["ias_proaim_triangulation_spacing"])
    p.add_argument("--ias-proaim-micro-insertion-limit", type=int, default=DEFAULTS["ias_proaim_micro_insertion_limit"])
    p.add_argument("--ias-proaim-gap-refinement-rounds", type=int, default=DEFAULTS["ias_proaim_gap_refinement_rounds"],
                   help="Maximum halving rounds of over-spaced IAS endpoint intervals")
    p.add_argument("--ias-proaim-rcp-targeted-spacing-rounds", type=int, default=DEFAULTS["ias_proaim_rcp_targeted_spacing_rounds"],
                   help="Maximum halving rounds of over-spaced endpoint intervals on ring-bounded IAS")
    p.add_argument("--ias-rcp-segment-fill-ratio", type=float, default=DEFAULTS["ias_rcp_segment_fill_ratio"],
                   help="RCP hole/BCP-RCP distance above which the hole is filled from a segment instead of a circle")
    p.add_argument("--qtaim-aimall-observable-fidelity", action=argparse.BooleanOptionalAction, default=DEFAULTS["qtaim_aimall_observable_fidelity"])
    p.add_argument("--ias-aimall-fidelity-force-instantaneous-gradient-direction", action=argparse.BooleanOptionalAction,
                   default=DEFAULTS["ias_aimall_fidelity_force_instantaneous_gradient_direction"],
                   help="In AIMAll-observable IAS fidelity mode, follow the instantaneous normalized density gradient in the tail instead of direction-memory blending.")
    p.add_argument("--ias-aimall-fidelity-max-ode-step", type=float, default=DEFAULTS["ias_aimall_fidelity_max_ode_step"],
                   help="Maximum physical IAS gradient-path ODE step in AIMAll-observable fidelity mode (bohr); 0.025 bohr remains the representation/resampling scale.")
    p.add_argument("--ias-bcp-ring-radius", type=float, default=DEFAULTS["ias_bcp_ring_radius"])
    p.add_argument("--ias-growth-factor", type=float, default=DEFAULTS["ias_growth_factor"])
    p.add_argument("--ias-min-growth-levels", type=int, default=DEFAULTS["ias_min_growth_levels"])
    p.add_argument("--ias-max-growth-levels", type=int, default=DEFAULTS["ias_max_growth_levels"])
    p.add_argument("--ias-growth-edge-factor", type=float, default=DEFAULTS["ias_growth_edge_factor"])
    p.add_argument("--ias-quadratic-samples-per-edge", type=int, default=DEFAULTS["ias_quadratic_samples_per_edge"])
    p.add_argument("--ias-surface-fit-neighbors", type=int, default=DEFAULTS["ias_surface_fit_neighbors"])
    p.add_argument("--ias-surface-fit-ridge", type=float, default=DEFAULTS["ias_surface_fit_ridge"])
    p.add_argument("--ias-surface-fit-condition-max", type=float, default=DEFAULTS["ias_surface_fit_condition_max"])
    p.add_argument("--ias-surface-fit-min-pca-ratio", type=float, default=DEFAULTS["ias_surface_fit_min_pca_ratio"])
    p.add_argument("--ias-surface-fit-weighted", dest="ias_surface_fit_weighted", action="store_true", default=DEFAULTS["ias_surface_fit_weighted"])
    p.add_argument("--no-ias-surface-fit-weighted", dest="ias_surface_fit_weighted", action="store_false")
    p.add_argument("--ias-new-vertex-flux-tol", type=float, default=DEFAULTS["ias_new_vertex_flux_tol"])
    p.add_argument("--ias-new-vertex-displacement-factor", type=float, default=DEFAULTS["ias_new_vertex_displacement_factor"])
    p.add_argument("--ias-candidate-basin-certification", choices=["final_only","per_candidate"], default=DEFAULTS["ias_candidate_basin_certification"])
    p.add_argument("--ias-edge-local-root", dest="ias_edge_local_root_enabled", action=argparse.BooleanOptionalAction, default=DEFAULTS["ias_edge_local_root_enabled"])
    p.add_argument("--ias-root-insertion-enabled", dest="ias_root_insertion_enabled", action=argparse.BooleanOptionalAction, default=DEFAULTS["ias_root_insertion_enabled"])
    p.add_argument("--ias-candidate-expensive-fallback", dest="ias_candidate_expensive_fallback", action=argparse.BooleanOptionalAction, default=DEFAULTS["ias_candidate_expensive_fallback"])
    p.add_argument("--ias-candidate-rk45-fallback-max-per-level", type=int, default=DEFAULTS["ias_candidate_rk45_fallback_max_per_level"])
    p.add_argument("--ias-candidate-progress-report-every", type=int, default=DEFAULTS["ias_candidate_progress_report_every"])
    p.add_argument("--ias-candidate-progress-seconds", type=float, default=DEFAULTS["ias_candidate_progress_seconds"])
    p.add_argument("--ias-mesh-update-mode", choices=["bcp_gradient_regeneration","conforming_edge_split","retriangulate"], default=DEFAULTS["ias_mesh_update_mode"])
    p.add_argument("--ias-stagnation-patience", type=int, default=DEFAULTS["ias_stagnation_patience"])
    p.add_argument("--ias-stagnation-worsening-factor", type=float, default=DEFAULTS["ias_stagnation_worsening_factor"])
    p.add_argument("--ias-stagnation-min-improvement", type=float, default=DEFAULTS["ias_stagnation_min_improvement"])
    p.add_argument("--ias-max-candidates-per-level", type=int, default=DEFAULTS["ias_max_candidates_per_level"])
    p.add_argument("--ias-production-allow-conforming-edge-refinement", dest="ias_production_allow_conforming_edge_refinement", action=argparse.BooleanOptionalAction, default=DEFAULTS["ias_production_allow_conforming_edge_refinement"], help="Allow conforming-edge IAS refinement in the production path; disabled by default because gradient-path regeneration is the primary Proaim-like geometry constructor.")
    p.add_argument("--ias-surface-relax-enabled", dest="ias_surface_relax_enabled", action=argparse.BooleanOptionalAction, default=DEFAULTS["ias_surface_relax_enabled"])
    p.add_argument("--ias-surface-relax-sweeps", type=int, default=DEFAULTS["ias_surface_relax_sweeps"])
    p.add_argument("--ias-surface-relax-step-fraction", type=float, default=DEFAULTS["ias_surface_relax_step_fraction"])
    p.add_argument("--ias-surface-relax-max-displacement", type=float, default=DEFAULTS["ias_surface_relax_max_displacement"])
    p.add_argument("--ias-surface-relax-fd-step", type=float, default=DEFAULTS["ias_surface_relax_fd_step"])
    p.add_argument("--ias-surface-relax-min-gradient", type=float, default=DEFAULTS["ias_surface_relax_min_gradient"])
    p.add_argument("--ias-skip-relax-if-raw-zero-flux-passes", action=argparse.BooleanOptionalAction, default=DEFAULTS["ias_skip_relax_if_raw_zero_flux_passes"])
    p.add_argument("--ias-surface-relax-line-search", type=int, default=DEFAULTS["ias_surface_relax_line_search"])
    p.add_argument("--ias-checkpoint-every", type=int, default=DEFAULTS["ias_checkpoint_every"])
    p.add_argument("--ias-debug", dest="ias_debug", action="store_true", default=DEFAULTS["ias_debug"])
    p.add_argument("--no-ias-debug", dest="ias_debug", action="store_false")
    p.add_argument("--ias-debug-terminal", dest="ias_debug_terminal", action="store_true", default=DEFAULTS["ias_debug_terminal"],
                   help="Show verbose IAS DEBUG telemetry on the terminal; normally forensic detail remains in LOG_FILE.")
    p.add_argument("--no-ias-debug-terminal", dest="ias_debug_terminal", action="store_false")
    p.add_argument("--ias-debug-interval-seconds", type=float, default=DEFAULTS["ias_debug_interval_seconds"])
    p.add_argument("--ias-debug-candidate-interval", type=int, default=DEFAULTS["ias_debug_candidate_interval"])
    p.add_argument("--ias-debug-memory", dest="ias_debug_memory", action="store_true", default=DEFAULTS["ias_debug_memory"])
    p.add_argument("--no-ias-debug-memory", dest="ias_debug_memory", action="store_false")
    p.add_argument("--ias-parallel-certification", dest="ias_parallel_certification", action="store_true", default=DEFAULTS["ias_parallel_certification"])
    p.add_argument("--no-ias-parallel-certification", dest="ias_parallel_certification", action="store_false")
    p.add_argument("--ias-thread-workers", type=int, default=DEFAULTS["ias_thread_workers"], help="Thread workers for independent IAS candidate certification; 0 derives a safe count")
    p.add_argument("--ias-thread-min-candidates", type=int, default=DEFAULTS["ias_thread_min_candidates"])
    p.add_argument("--ias-thread-memory-reserve-mb", type=int, default=DEFAULTS["ias_thread_memory_reserve_mb"])
    p.add_argument("--ias-fast-path", dest="ias_fast_path", action="store_true", default=DEFAULTS["ias_fast_path"],
                   help="Use direct local zero-flux IAS candidate prediction with strict validation and RK45 fallback")
    p.add_argument("--no-ias-fast-path", dest="ias_fast_path", action="store_false")
    p.add_argument("--ias-fast-zero-flux-tol", type=float, default=DEFAULTS["ias_fast_zero_flux_tol"])
    p.add_argument("--ias-fast-root-tol", type=float, default=DEFAULTS["ias_fast_root_tol"])
    p.add_argument("--ias-fast-max-iter", type=int, default=DEFAULTS["ias_fast_max_iter"])
    p.add_argument("--ias-fast-probe-fraction", type=float, default=DEFAULTS["ias_fast_probe_fraction"])
    p.add_argument("--ias-fast-normal-tol-deg", type=float, default=DEFAULTS["ias_fast_normal_tol_deg"])
    p.add_argument("--ias-fast-surface-rmse-factor", type=float, default=DEFAULTS["ias_fast_surface_rmse_factor"])
    p.add_argument("--ias-microbenchmark", dest="ias_microbenchmark", action="store_true", default=DEFAULTS["ias_microbenchmark"],
                   help="Benchmark one IAS candidate with the direct fast path versus the legacy RK45/bisection fallback")
    p.add_argument("--no-ias-microbenchmark", dest="ias_microbenchmark", action="store_false")
    p.add_argument("--ias-microbenchmark-replicates", type=int, default=DEFAULTS["ias_microbenchmark_replicates"])
    p.add_argument("--no-qtaim-ias-mesh-validate-on-write", dest="qtaim_ias_mesh_validate_on_write", action="store_false")
    p.add_argument("--qtaim-memory-per-worker-mb", type=int, default=DEFAULTS["qtaim_memory_per_worker_mb"])
    p.add_argument("--qtaim-memory-residency-metric", choices=["pss","rss","auto"], default=DEFAULTS["qtaim_memory_residency_metric"])
    p.add_argument("--qtaim-level9-cpu-fraction", type=float, default=DEFAULTS["qtaim_level9_cpu_fraction"])
    p.add_argument("--qtaim-level9-memory-per-worker-mb", type=int, default=DEFAULTS["qtaim_level9_memory_per_worker_mb"])
    p.add_argument("--qtaim-execution-profile", choices=["production","forensic"], default=DEFAULTS["qtaim_execution_profile"], help="QTAIM execution profile: production keeps only the authoritative QTAIM path; forensic enables expensive cross-representation audits explicitly.")
    p.add_argument("--qtaim-memory-fraction", type=float, default=DEFAULTS["qtaim_memory_fraction"], help="Maximum fraction of total RAM reserved for parallel QTAIM worker budget")
    p.add_argument("--qtaim-dynamic-memory-guard", dest="qtaim_dynamic_memory_guard", action="store_true", default=DEFAULTS["qtaim_dynamic_memory_guard"],
                   help="Dynamically throttle QTAIM workers/block sizes when system RAM becomes unsafe")
    p.add_argument("--no-qtaim-dynamic-memory-guard", dest="qtaim_dynamic_memory_guard", action="store_false",
                   help="Disable runtime RAM guard; unsafe for low-memory systems")
    p.add_argument("--qtaim-memory-guard-min-available-mb", type=int, default=DEFAULTS["qtaim_memory_guard_min_available_mb"])
    p.add_argument("--qtaim-memory-guard-emergency-available-mb", type=int, default=DEFAULTS["qtaim_memory_guard_emergency_available_mb"])
    p.add_argument("--qtaim-memory-guard-emergency-fraction", type=float, default=DEFAULTS["qtaim_memory_guard_emergency_fraction"])
    p.add_argument("--qtaim-memory-guard-emergency-min-mb", type=int, default=DEFAULTS["qtaim_memory_guard_emergency_min_mb"])
    p.add_argument("--qtaim-memory-guard-emergency-max-mb", type=int, default=DEFAULTS["qtaim_memory_guard_emergency_max_mb"])
    p.add_argument("--qtaim-memory-guard-parent-growth-factor", type=float, default=DEFAULTS["qtaim_memory_guard_parent_growth_factor"])
    p.add_argument("--qtaim-memory-guard-worker-hysteresis", type=float, default=DEFAULTS["qtaim_memory_guard_worker_hysteresis"])
    p.add_argument("--qtaim-cp-newton-eigen-floor", type=float, default=DEFAULTS["qtaim_cp_newton_eigen_floor"])
    p.add_argument("--qtaim-cp-newton-trust-radius", type=float, default=DEFAULTS["qtaim_cp_newton_trust_radius"])
    p.add_argument("--qtaim-x2c-representation-audit", dest="qtaim_x2c_representation_audit", action="store_true", default=DEFAULTS["qtaim_x2c_representation_audit"])
    p.add_argument("--no-qtaim-x2c-representation-audit", dest="qtaim_x2c_representation_audit", action="store_false")
    p.add_argument("--qtaim-x2c-representation-audit-tol", type=float, default=DEFAULTS["qtaim_x2c_representation_audit_tol"])
    p.add_argument("--qtaim-x2c-soc-representation-policy", choices=["strict","warn","auto_uncontract"], default=DEFAULTS["qtaim_x2c_soc_representation_policy"])
    p.add_argument("--qtaim-x2c-soc-relative-fail", type=float, default=DEFAULTS["qtaim_x2c_soc_relative_fail"])
    p.add_argument("--qtaim-x2c-soc-absolute-fail-ha", type=float, default=DEFAULTS["qtaim_x2c_soc_absolute_fail_ha"])
    p.add_argument("--qtaim-x2c-soc-auto-uncontract-max-nao", type=int, default=DEFAULTS["qtaim_x2c_soc_auto_uncontract_max_nao"])
    p.add_argument("--qtaim-x2c-time-reversal-policy", choices=["strict","warn","diagnostic"], default=DEFAULTS["qtaim_x2c_time_reversal_policy"])
    p.add_argument("--qtaim-x2c-time-reversal-fail", type=float, default=DEFAULTS["qtaim_x2c_forensic_time_reversal_fail"])
    p.add_argument("--qtaim-x2c-time-reversal-abs-fail", type=float, default=DEFAULTS["qtaim_x2c_forensic_time_reversal_abs_fail"])
    p.add_argument("--qtaim-x2c-property-audit", dest="qtaim_x2c_property_audit", action="store_true", default=DEFAULTS["qtaim_x2c_property_audit"])
    p.add_argument("--no-qtaim-x2c-property-audit", dest="qtaim_x2c_property_audit", action="store_false")
    p.add_argument("--qtaim-x2c-property-audit-points", type=int, default=DEFAULTS["qtaim_x2c_property_audit_points"])
    p.add_argument("--qtaim-x2c-property-audit-li-di", dest="qtaim_x2c_property_audit_li_di", action="store_true", default=DEFAULTS["qtaim_x2c_property_audit_li_di"])
    p.add_argument("--no-qtaim-x2c-property-audit-li-di", dest="qtaim_x2c_property_audit_li_di", action="store_false")
    p.add_argument("--qtaim-x2c-property-audit-strict", dest="qtaim_x2c_property_audit_strict", action="store_true", default=DEFAULTS["qtaim_x2c_property_audit_strict"])
    p.add_argument("--no-qtaim-x2c-property-audit-strict", dest="qtaim_x2c_property_audit_strict", action="store_false")
    p.add_argument("--qtaim-memory-guard-worker-safety-factor", type=float, default=DEFAULTS["qtaim_memory_guard_worker_safety_factor"])
    p.add_argument("--qtaim-worker-rss-quantile", type=float, default=DEFAULTS["qtaim_worker_rss_quantile"])
    p.add_argument("--qtaim-worker-rss-ema-alpha", type=float, default=DEFAULTS["qtaim_worker_rss_ema_alpha"])
    p.add_argument("--qtaim-worker-rss-highwater-factor", type=float, default=DEFAULTS["qtaim_worker_rss_highwater_factor"])
    p.add_argument("--qtaim-worker-hysteresis-up", type=float, default=DEFAULTS["qtaim_worker_hysteresis_up"])
    p.add_argument("--qtaim-worker-hysteresis-down", type=float, default=DEFAULTS["qtaim_worker_hysteresis_down"])
    p.add_argument("--qtaim-parent-gc-before-level", type=int, default=DEFAULTS["qtaim_parent_gc_before_level"])
    p.add_argument("--qtaim-quadrature-telemetry", dest="qtaim_quadrature_telemetry", action="store_true", default=DEFAULTS["qtaim_quadrature_telemetry"])
    p.add_argument("--no-qtaim-quadrature-telemetry", dest="qtaim_quadrature_telemetry", action="store_false")
    p.add_argument("--qtaim-non0tab-cache", dest="qtaim_non0tab_cache", action="store_true", default=DEFAULTS["qtaim_non0tab_cache"])
    p.add_argument("--no-qtaim-non0tab-cache", dest="qtaim_non0tab_cache", action="store_false")
    p.add_argument("--qtaim-non0tab-cache-max-entries", type=int, default=DEFAULTS["qtaim_non0tab_cache_max_entries"])
    p.add_argument("--qtaim-force-cpu-target", action="store_true", default=True, help="Startup worker target is based on CPU fraction; runtime memory guard is always allowed to throttle below the target")
    p.add_argument("--no-qtaim-force-cpu-target", dest="qtaim_force_cpu_target", action="store_false")
    p.add_argument("--bcp-path-offset", type=float, default=0.02)
    p.add_argument("--cp-seed-spacings", type=float, nargs="+", default=DEFAULTS["cp_seed_spacings"])
    p.add_argument("--cp-grad-tol", type=float, default=DEFAULTS["cp_grad_tol"])
    p.add_argument("--cp-eig-tol", type=float, default=DEFAULTS["cp_eig_tol"])
    p.add_argument("--cp-duplicate-tol", type=float, default=DEFAULTS["cp_duplicate_tol"])
    p.add_argument("--cp-nuclear-guard-fraction", type=float, default=DEFAULTS["cp_nuclear_guard_fraction"])
    p.add_argument("--cp-nuclear-guard-min", type=float, default=DEFAULTS["cp_nuclear_guard_min"])
    p.add_argument("--cp-recovery-attempts", type=int, default=DEFAULTS["cp_recovery_attempts"])
    p.add_argument("--bcp-connectivity-offsets", type=float, nargs="+", default=[0.005,0.01,0.02,0.04,0.08,0.16])
    p.add_argument("--bcp-nuclear-event-radii", type=float, nargs="+", default=[0.16,0.08,0.04,0.02], help="Nuclear event radii used to certify BCP gradient-path termination")
    p.add_argument("--cp-random-seed-count", type=int, default=DEFAULTS["cp_random_seed_count"])
    p.add_argument("--cp-convergence-tol", type=float, default=DEFAULTS["cp_convergence_tol"])
    p.add_argument("--basin-rtol", type=float, default=DEFAULTS["basin_rtol"])
    p.add_argument("--basin-atol", type=float, default=DEFAULTS["basin_atol"])
    p.add_argument("--basin-h0", type=float, default=DEFAULTS["basin_h0"])
    p.add_argument("--basin-hmin", type=float, default=DEFAULTS["basin_hmin"])
    p.add_argument("--basin-hmax", type=float, default=DEFAULTS["basin_hmax"])
    p.add_argument("--basin-max-steps", type=int, default=DEFAULTS["basin_max_steps"])
    p.add_argument("--basin-max-arclength", type=float, default=DEFAULTS["basin_max_arclength"])
    p.add_argument("--attractor-radius", type=float, default=DEFAULTS["attractor_radius"])
    p.add_argument("--gradient-floor", type=float, default=DEFAULTS["gradient_floor"])
    p.add_argument("--cp-trace-gradient-floor", type=float, default=DEFAULTS["cp_trace_gradient_floor"])
    p.add_argument("--rho-floor", type=float, default=DEFAULTS["rho_floor"])
    p.add_argument("--basin-integration-method", choices=["grid","octree"], default=DEFAULTS["basin_integration_method"],
                    help="Legacy QTAIM basin backend used by the independent/fallback route")
    p.add_argument("--qtaim-integration", choices=["auto","proaim","promega1","promega5"], default=DEFAULTS["qtaim_integration"],
                    help="Atomic-basin integration algorithm, as in AIMAll: proaim (rays cut at the interatomic surfaces "
                         "traced from the bond critical points; fastest), promega1 (rays classified by first-order "
                         "gradient paths in the bulk, fifth order at the surfaces), promega5 (fifth-order paths everywhere; "
                         "most robust, most expensive) or auto (default: "
                         "Proaim, escalated per case to the label partition with second-order paths in the bulk and "
                         "fifth-order paths at the surfaces, then fifth-order paths everywhere)")
    p.add_argument("--qtaim-label-tracer", choices=["auto","euler","rk2","dp45"], default=DEFAULTS["qtaim_label_tracer"],
                    help="Integrator of the gradient paths of the bulk samples of the label partition: euler (first "
                         "order), rk2 (Heun, second order), dp45 (Dormand-Prince fifth order) or auto (rk2; a rung that "
                         "fails is recomputed with dp45 everywhere). Samples next to a surface, bisection midpoints and "
                         "beta-sphere checks always use dp45")
    p.add_argument("--qtaim-euler-hmax", type=float, default=DEFAULTS["qtaim_euler_hmax"],
                    help="Largest step (bohr) of the first-order gradient paths")
    p.add_argument("--qtaim-euler-h0", type=float, default=DEFAULTS["qtaim_euler_h0"],
                    help="First step (bohr) of the first-order gradient paths")
    p.add_argument("--qtaim-primary-basin-backend", choices=["ias_auto","grid","label_proaim"], default=DEFAULTS["qtaim_primary_basin_backend"],
                    help="Primary QTAIM basin backend. 'ias_auto' is the explicit IAS/ray path; 'label_proaim' is the mesh-free PROAIM ray quadrature with gradient-path label bisection (also the automatic safety net of ias_auto); 'grid' is the Rodríguez/Ayers steepest-ascent + cellular path.")
    p.add_argument("--qtaim-label-proaim-polish", action=argparse.BooleanOptionalAction, default=DEFAULTS["qtaim_label_proaim_polish"],
                    help="After label-PROAIM acceptance, recompute basins with |L(A)| above a quarter of the tolerance with the next Lebedev rung (default on).")
    p.add_argument("--qtaim-label-proaim-adaptive", action=argparse.BooleanOptionalAction, default=DEFAULTS["qtaim_label_proaim_adaptive"],
                    help="Rebuild label-PROAIM basins that rays leave and re-enter (NNAs, cage atoms) on an adaptive "
                         "spherical-triangle angular rule instead of the next Lebedev rung (default on).")
    p.add_argument("--qtaim-nna-basin-backend", choices=["label_proaim","ias_auto"], default=DEFAULTS["qtaim_nna_basin_backend"],
                    help="Basin backend when the density has non-nuclear attractors and --qtaim-primary-basin-backend is ias_auto: "
                         "label_proaim (default; a single NNA basin is closure-completed, several use the adaptive angular rule) or ias_auto (IAS-first surfaces).")
    p.add_argument("--qtaim-label-proaim-adaptive-reentry-electrons", type=float, default=DEFAULTS["qtaim_label_proaim_adaptive_reentry_electrons"],
                    help="Electrons in re-entered ray intervals above which a rebuilt basin uses the adaptive angular rule (default 1e-3; 1e-5 on the last Lebedev rung).")
    p.add_argument("--qtaim-label-proaim-adaptive-target", type=float, default=DEFAULTS["qtaim_label_proaim_adaptive_target"],
                    help="Estimated error allowed for an adaptive basin, as a fraction of the electron-closure and L(A) tolerances (default 0.5; a basin rebuilt again gets a four times smaller target).")
    p.add_argument("--qtaim-label-proaim-adaptive-max-rays", type=int, default=DEFAULTS["qtaim_label_proaim_adaptive_max_rays"],
                    help="Ray budget of one adaptive basin (default 60000).")
    p.add_argument("--qtaim-label-proaim-closure-completion", action=argparse.BooleanOptionalAction, default=DEFAULTS["qtaim_label_proaim_closure_completion"],
                    help="When exactly one label-PROAIM basin fails its angular checks and every other basin is certified "
                         "(two rungs, small L), obtain it as all space minus the other basins (default on; e.g. the fins "
                         "of a central atom in a high-coordination complex, or a non-nuclear attractor).")
    p.add_argument("--qtaim-closure-completion-grid-level", type=int, default=DEFAULTS["qtaim_closure_completion_grid_level"],
                    help="PySCF grid level of the all-space quadrature that gives the dipole, core volume and kinetic "
                         "energies of a closure-completed basin (N, LI and DI use exact totals; default 7).")
    p.add_argument("--qtaim-label-proaim-fallback", action=argparse.BooleanOptionalAction, default=DEFAULTS["qtaim_label_proaim_fallback"],
                    help="When the IAS-first construction fails, integrate the basins with the mesh-free label-PROAIM backend instead of stopping (default on).")
    p.add_argument("--qtaim-incomplete-topology-continue", action=argparse.BooleanOptionalAction, default=DEFAULTS["qtaim_incomplete_topology_continue"],
                    help="When the CP inventory does not close (Poincare-Hopf != 1) but every attractor is found, integrate the basins with label-PROAIM and finish with PASS_WITH_WARNINGS instead of stopping (default on).")
    p.add_argument("--qtaim-label-proaim-angular", default=DEFAULTS["qtaim_label_proaim_angular"],
                    help="Lebedev direction counts of the label-PROAIM angular escalation (default 1202,2030,3074,5810).")
    p.add_argument("--qtaim-label-proaim-label-step", type=float, default=DEFAULTS["qtaim_label_proaim_label_step"],
                    help="Spacing (bohr) of the gradient-path label samples along each label-PROAIM ray inside the molecule (default 0.25).")
    p.add_argument("--qtaim-label-proaim-bisection-tol", type=float, default=DEFAULTS["qtaim_label_proaim_bisection_tol"],
                    help="Relative radial tolerance of the label bisection that locates the basin boundary (default 1e-6).")
    p.add_argument("--qtaim-label-proaim-fast-profile", action=argparse.BooleanOptionalAction, default=DEFAULTS["qtaim_label_proaim_fast_profile"],
                    help="Coarse RK45 step profile for label samples and wide bisection brackets (default on).")
    p.add_argument("--qtaim-label-proaim-bracket-electron-tol", type=float, default=DEFAULTS["qtaim_label_proaim_bracket_electron_tol"],
                    help="A label bracket stops when moving its boundary point by its width changes the populations by less than this (electrons, default 1e-8).")
    p.add_argument("--qtaim-allow-legacy-grid-production", action=argparse.BooleanOptionalAction, default=DEFAULTS["qtaim_allow_legacy_grid_production"],
                    help="Explicitly permit legacy GRID as strict production; disabled by default because IAS-first is authoritative.")
    p.add_argument("--qtaim-ray-outer-max-radius", type=float, default=DEFAULTS["qtaim_ray_outer_max_radius"],
                    help="Initial finite QTAIM work-domain radius; later domain extensions are incremental shells.")
    p.add_argument("--qtaim-ray-domain-initial-radius", type=float, default=DEFAULTS["qtaim_ray_domain_initial_radius"],
                    help="Explicit initial finite QTAIM work-domain radius. The controller may raise it only to contain certified IAS geometry.")
    p.add_argument("--qtaim-ray-domain-auto-min-radius", type=float, default=DEFAULTS["qtaim_ray_domain_auto_min_radius"])
    p.add_argument("--qtaim-ray-domain-auto-max-radius", type=float, default=DEFAULTS["qtaim_ray_domain_auto_max_radius"])
    p.add_argument("--qtaim-ray-domain-ias-clearance", type=float, default=DEFAULTS["qtaim_ray_domain_ias_clearance"])
    p.add_argument("--qtaim-ias-initial-target-radius", type=float, default=DEFAULTS["qtaim_ias_initial_target_radius"],
                    help="Finite IAS construction/intersection radius. Independent of the radial work/tail domain.")
    p.add_argument("--qtaim-ray-domain-auto-select", action=argparse.BooleanOptionalAction, default=DEFAULTS["qtaim_ray_domain_auto_select"])
    p.add_argument(
        "--qtaim-ray-single-pass-small-system",
        action=argparse.BooleanOptionalAction,
        default=DEFAULTS["qtaim_ray_single_pass_small_system"],
        help=("Use the existing compact one-pass shortcut; pass --no-qtaim-ray-single-pass-small-system "
              "to run the configured incremental radial-domain shell schedule. This is useful for "
              "strict domain-convergence diagnostics; no density, threshold, or QC gate is changed."),
    )
    p.add_argument("--qtaim-ray-domain-stop-on-tail-certification", action=argparse.BooleanOptionalAction, default=DEFAULTS["qtaim_ray_domain_stop_on_tail_certification"])
    p.add_argument("--qtaim-ray-domain-require-tail-bound-before-ceiling-acceptance", action=argparse.BooleanOptionalAction,
                    default=DEFAULTS["qtaim_ray_domain_require_tail_bound_before_ceiling_acceptance"])
    p.add_argument("--qtaim-ias-integration-radius", dest="qtaim_ray_domain_initial_radius",
                   type=float, help=argparse.SUPPRESS)
    p.add_argument("--qtaim-ray-domain-radii", type=float, nargs="+", default=DEFAULTS["qtaim_ray_domain_radii"],
                    help="Optional incremental domain endpoints. The first point is the work radius; later values are shell endpoints.")
    p.add_argument("--qtaim-ray-tail-probe-radius", type=float, default=DEFAULTS["qtaim_ray_tail_probe_radius"])
    p.add_argument("--qtaim-ray-tail-rel-electron-tol", type=float, default=DEFAULTS["qtaim_ray_tail_rel_electron_tol"])
    p.add_argument("--qtaim-convergence-electron-target-tol", type=float, default=DEFAULTS["qtaim_convergence_electron_target_tol"])
    p.add_argument("--qtaim-aimall-auto-electron-acceptance", action=argparse.BooleanOptionalAction, default=DEFAULTS["qtaim_aimall_auto_electron_acceptance"])
    p.add_argument("--qtaim-aimall-auto-electron-tol", type=float, default=DEFAULTS["qtaim_aimall_auto_electron_tol"])
    p.add_argument("--aimall-reference-dir", default=DEFAULTS["aimall_reference_dir"],
                   help="Optional AIMAll *_atomicfiles directory or parent. Enables external .iasviz audit.")
    p.add_argument("--aimall-reference-required", action=argparse.BooleanOptionalAction,
                   default=DEFAULTS["aimall_reference_required"],
                   help="Require the supplied AIMAll reference audit to pass.")
    p.add_argument("--aimall-reference-auto-policy", choices=("observed_ch4","documented_generic"),
                   default=DEFAULTS["aimall_reference_auto_policy"])
    p.add_argument("--aimall-reference-iasviz-required", action=argparse.BooleanOptionalAction,
                   default=DEFAULTS["aimall_reference_iasviz_required"])
    p.add_argument("--aimall-reference-ab-strict", action=argparse.BooleanOptionalAction,
                   default=DEFAULTS["aimall_reference_ab_strict"])
    p.add_argument("--qtaim-ray-tail-nodes", type=int, default=DEFAULTS["qtaim_ray_tail_nodes"])
    p.add_argument("--qtaim-ray-outer-composite-panels", action=argparse.BooleanOptionalAction, default=DEFAULTS["qtaim_ray_outer_composite_panels"])
    p.add_argument("--qtaim-ray-outer-panel-order", type=int, default=DEFAULTS["qtaim_ray_outer_panel_order"])
    p.add_argument("--qtaim-ray-outer-panel-initial-width", type=float, default=DEFAULTS["qtaim_ray_outer_panel_initial_width"])
    p.add_argument("--qtaim-ray-outer-panel-growth", type=float, default=DEFAULTS["qtaim_ray_outer_panel_growth"])
    p.add_argument("--qtaim-ray-outer-panel-max-width", type=float, default=DEFAULTS["qtaim_ray_outer_panel_max_width"])
    p.add_argument("--qtaim-ray-outer-panel-max-count", type=int, default=DEFAULTS["qtaim_ray_outer_panel_max_count"])
    p.add_argument("--qtaim-ray-tail-composite-panels", action=argparse.BooleanOptionalAction, default=DEFAULTS["qtaim_ray_tail_composite_panels"])
    p.add_argument("--qtaim-ray-endpoint-audit-authoritative", action=argparse.BooleanOptionalAction, default=DEFAULTS["qtaim_ray_endpoint_audit_authoritative"])
    p.add_argument("--qtaim-ray-frontier-endpoint-audit", action=argparse.BooleanOptionalAction, default=DEFAULTS["qtaim_ray_frontier_endpoint_audit"])
    p.add_argument("--qtaim-ray-frontier-endpoint-audit-max-points", type=int, default=DEFAULTS["qtaim_ray_frontier_endpoint_audit_max_points"])
    p.add_argument("--qtaim-ray-frontier-endpoint-authority-in-convergence", action=argparse.BooleanOptionalAction, default=DEFAULTS["qtaim_ray_frontier_endpoint_authority_in_convergence"])
    p.add_argument("--qtaim-ray-frontier-endpoint-authority-max-rays", type=int, default=DEFAULTS["qtaim_ray_frontier_endpoint_authority_max_rays"])
    p.add_argument("--qtaim-ray-small-system-full-audit", action=argparse.BooleanOptionalAction, default=DEFAULTS["qtaim_ray_small_system_full_audit"])
    p.add_argument("--qtaim-rk2-cardinality-debug-path", default=DEFAULTS["qtaim_rk2_cardinality_debug_path"], help="Append machine-readable RK2 field-stage cardinality violations here.")

    p.add_argument("--qtaim-ray-exhaustive-open-endpoint-certification", dest="qtaim_ray_exhaustive_open_endpoint_certification", action=argparse.BooleanOptionalAction, default=DEFAULTS["qtaim_ray_exhaustive_open_endpoint_certification"])
    p.add_argument("--qtaim-ray-endpoint-certification-cache", dest="qtaim_ray_endpoint_certification_cache", action=argparse.BooleanOptionalAction, default=DEFAULTS["qtaim_ray_endpoint_certification_cache"])
    p.add_argument("--qtaim-ray-endpoint-certification-dual-integrator", dest="qtaim_ray_endpoint_certification_dual_integrator", action=argparse.BooleanOptionalAction, default=DEFAULTS["qtaim_ray_endpoint_certification_dual_integrator"])
    p.add_argument("--qtaim-ray-endpoint-certification-refine-factor", type=float, default=DEFAULTS["qtaim_ray_endpoint_certification_refine_factor"])
    p.add_argument("--qtaim-ray-endpoint-certification-max-steps", type=int, default=DEFAULTS["qtaim_ray_endpoint_certification_max_steps"])
    p.add_argument("--qtaim-ray-endpoint-audit-stage-final-only", action=argparse.BooleanOptionalAction, default=DEFAULTS["qtaim_ray_endpoint_audit_stage_final_only"])
    p.add_argument("--qtaim-ray-run-final-endpoint-certification", action=argparse.BooleanOptionalAction, default=DEFAULTS["qtaim_ray_run_final_endpoint_certification"],
                    help="Run the post-convergence endpoint certification stage; OFF is the fast Proaim production default.")
    p.add_argument("--qtaim-ray-tail-density-diagnostic-final", action=argparse.BooleanOptionalAction, default=DEFAULTS["qtaim_ray_tail_density_diagnostic_final"],
                    help="Run direct far-tail angular density diagnostics in the final stage; diagnostic-only.")
    p.add_argument("--qtaim-ray-small-system-max-atoms", type=int, default=DEFAULTS["qtaim_ray_small_system_max_atoms"])
    p.add_argument("--qtaim-ray-require-all-audits-resolved", action=argparse.BooleanOptionalAction, default=DEFAULTS["qtaim_ray_require_all_audits_resolved"])
    p.add_argument("--qtaim-ray-require-audit-resolution", action=argparse.BooleanOptionalAction, default=DEFAULTS["qtaim_ray_require_audit_resolution"])
    p.add_argument("--qtaim-ray-forensic-full-endpoint-audit", action=argparse.BooleanOptionalAction, default=DEFAULTS["qtaim_ray_forensic_full_endpoint_audit"])
    p.add_argument("--qtaim-ray-forensic-endpoint-audit-fraction", type=float, default=DEFAULTS["qtaim_ray_forensic_endpoint_audit_fraction"])
    p.add_argument("--qtaim-ray-forensic-problem-atom-rerun", action=argparse.BooleanOptionalAction, default=DEFAULTS["qtaim_ray_forensic_problem_atom_rerun"])
    p.add_argument("--qtaim-ray-forensic-jump-factor", type=float, default=DEFAULTS["qtaim_ray_forensic_jump_factor"])
    p.add_argument("--qtaim-ray-intersection-rel-tol", type=float, default=DEFAULTS["qtaim_ray_intersection_rel_tol"])
    p.add_argument("--qtaim-ray-endpoint-parity-check", action=argparse.BooleanOptionalAction, default=DEFAULTS["qtaim_ray_endpoint_parity_check"])
    p.add_argument("--qtaim-ray-auto-refine-max-passes", type=int, default=DEFAULTS["qtaim_ray_auto_refine_max_passes"])
    p.add_argument("--qtaim-ray-auto-refine-angular-factor", type=float, default=DEFAULTS["qtaim_ray_auto_refine_angular_factor"])
    p.add_argument("--qtaim-ray-auto-refine-radial-increment", type=int, default=DEFAULTS["qtaim_ray_auto_refine_radial_increment"])
    p.add_argument("--qtaim-ray-independent-audit-boundary-fraction", type=float, default=DEFAULTS["qtaim_ray_independent_audit_boundary_fraction"])
    p.add_argument("--qtaim-ray-independent-audit-seed", type=int, default=DEFAULTS["qtaim_ray_independent_audit_seed"])
    p.add_argument("--qtaim-ray-bvh-leaf-size", type=int, default=DEFAULTS["qtaim_ray_bvh_leaf_size"])
    p.add_argument("--qtaim-ray-use-bvh", action=argparse.BooleanOptionalAction, default=DEFAULTS["qtaim_ray_use_bvh"])
    p.add_argument("--qtaim-ray-require-all-hard-failures-zero", action=argparse.BooleanOptionalAction, default=DEFAULTS["qtaim_ray_require_all_hard_failures_zero"])
    p.add_argument("--qtaim-ray-forensic-endpoint-crosscheck", action=argparse.BooleanOptionalAction, default=DEFAULTS["qtaim_ray_forensic_endpoint_crosscheck"])
    p.add_argument("--qtaim-ray-forensic-endpoint-crosscheck-max-points", type=int, default=DEFAULTS["qtaim_ray_forensic_endpoint_crosscheck_max_points"])
    p.add_argument("--qtaim-ray-cellular-batch-size", type=int, default=DEFAULTS["qtaim_ray_cellular_batch_size"])
    p.add_argument("--qtaim-ray-forensic-dump-all-problem-rays", action=argparse.BooleanOptionalAction, default=DEFAULTS["qtaim_ray_forensic_dump_all_problem_rays"])
    p.add_argument("--qtaim-ray-forensic-crosscheck-step", type=float, default=DEFAULTS["qtaim_ray_forensic_crosscheck_step"])
    p.add_argument("--qtaim-ray-bvh-audit-fraction", type=float, default=DEFAULTS["qtaim_ray_bvh_audit_fraction"])
    p.add_argument("--qtaim-ray-bvh-audit-authoritative", action=argparse.BooleanOptionalAction, default=DEFAULTS["qtaim_ray_bvh_audit_authoritative"])
    p.add_argument("--qtaim-ray-bvh-empty-fullscan-fallback", action=argparse.BooleanOptionalAction, default=DEFAULTS["qtaim_ray_bvh_empty_fullscan_fallback"])
    p.add_argument("--qtaim-ray-cache-require-certified", action=argparse.BooleanOptionalAction, default=DEFAULTS["qtaim_ray_cache_require_certified"])
    p.add_argument("--qtaim-ray-cache-reject-failed", action=argparse.BooleanOptionalAction, default=DEFAULTS["qtaim_ray_cache_reject_failed"])
    p.add_argument("--qtaim-ias-mesh-orientation-audit", action=argparse.BooleanOptionalAction, default=DEFAULTS["qtaim_ias_mesh_orientation_audit"])
    p.add_argument("--qtaim-ias-mesh-self-intersection-audit", action=argparse.BooleanOptionalAction, default=DEFAULTS["qtaim_ias_mesh_self_intersection_audit"])
    p.add_argument("--qtaim-ias-mesh-self-intersection-max-candidates", type=int, default=DEFAULTS["qtaim_ias_mesh_self_intersection_max_candidates"])
    p.add_argument("--qtaim-ias-mesh-self-intersection-pair-cap", type=int, default=DEFAULTS["qtaim_ias_mesh_self_intersection_pair_cap"])
    p.add_argument("--qtaim-ias-mesh-topology-strict", action=argparse.BooleanOptionalAction, default=DEFAULTS["qtaim_ias_mesh_topology_strict"])
    p.add_argument("--qtaim-ias-mesh-report-all-failures", action=argparse.BooleanOptionalAction, default=DEFAULTS["qtaim_ias_mesh_report_all_failures"])
    p.add_argument("--qtaim-ray-outer-hard-max-radius", type=float, default=DEFAULTS["qtaim_ray_outer_hard_max_radius"])
    p.add_argument("--qtaim-ray-tail-rho-tol", type=float, default=DEFAULTS["qtaim_ray_tail_rho_tol"])
    p.add_argument("--qtaim-motor-debug", dest="qtaim_motor_debug", action="store_true", default=True,
                    help="Emit QTAIM motor diagnostics using already-computed values; no extra field/ODE work.")
    p.add_argument("--no-qtaim-motor-debug", dest="qtaim_motor_debug", action="store_false")
    p.add_argument("--qtaim-ray-tail-check", action=argparse.BooleanOptionalAction, default=DEFAULTS["qtaim_ray_tail_check"])
    p.add_argument("--qtaim-ray-tail-certification-scope", choices=("domain_shell","ray_local"),
                    default=DEFAULTS["qtaim_ray_tail_certification_scope"])
    p.add_argument("--qtaim-ray-local-tail-forensics-enabled", action=argparse.BooleanOptionalAction,
                    default=DEFAULTS["qtaim_ray_local_tail_forensics_enabled"])
    p.add_argument("--qtaim-ray-classification-cache-enabled", action=argparse.BooleanOptionalAction,
                    default=DEFAULTS["qtaim_ray_classification_cache_enabled"])

    p.add_argument("--qtaim-ray-npolar", type=int, default=DEFAULTS["qtaim_ray_npolar"])
    p.add_argument("--qtaim-ray-nazimuth", type=int, default=DEFAULTS["qtaim_ray_nazimuth"])
    p.add_argument("--qtaim-ray-angular-rule", choices=["lebedev","product_gl"], default=DEFAULTS["qtaim_ray_angular_rule"])
    p.add_argument("--qtaim-ray-angular-production-mode", choices=["fixed_certified","strict_convergence"],
                   default=DEFAULTS["qtaim_ray_angular_production_mode"],
                   help="Angular policy: fixed_certified uses one explicit outer rule after structural IAS/radial certification; strict_convergence runs the full successive angular sequence.")
    p.add_argument("--qtaim-ray-production-outer-angular-points", type=int,
                   default=DEFAULTS["qtaim_ray_production_outer_angular_points"],
                   help="Requested outer angular points for fixed_certified mode; product_gl uses the configured tensor shape, Lebedev maps to a supported grid.")
    p.add_argument("--qtaim-ray-domain-shell-auto-angular-recovery", dest="qtaim_ray_domain_shell_auto_angular_recovery",
                   action=argparse.BooleanOptionalAction,
                   default=DEFAULTS["qtaim_ray_domain_shell_auto_angular_recovery"])
    p.add_argument("--qtaim-shell-ias-recovery-rounds", type=int,
                   default=DEFAULTS["qtaim_shell_ias_recovery_rounds"],
                   help="Bounded IAS-geometry recovery attempts after angular/L(A) diagnostics; default 1.")
    p.add_argument("--qtaim-ray-domain-shell-auto-max-angular-points", type=int,
                   default=DEFAULTS["qtaim_ray_domain_shell_auto_max_angular_points"])
    p.add_argument("--qtaim-ray-domain-shell-auto-max-retries", type=int,
                   default=DEFAULTS["qtaim_ray_domain_shell_auto_max_retries"])
    p.add_argument("--qtaim-ray-shell-endpoint-forensic-audit", dest="qtaim_ray_shell_endpoint_forensic_audit",
                   action=argparse.BooleanOptionalAction,
                   default=DEFAULTS["qtaim_ray_shell_endpoint_forensic_audit"],
                   help="Run the exhaustive shell endpoint ODE witness explicitly for forensics; never part of normal Fast-Proaim closure.")
    p.add_argument("--qtaim-ray-domain-shell-auto-stability-tol", type=float,
                   default=DEFAULTS["qtaim_ray_domain_shell_auto_stability_tol"])
    p.add_argument("--qtaim-compact-local-L-samples", type=int, default=DEFAULTS["qtaim_compact_local_L_samples"])
    p.add_argument("--qtaim-compact-local-L-routing-tol", type=float, default=DEFAULTS["qtaim_compact_local_L_routing_tol"])
    p.add_argument("--qtaim-compact-local-recovery-max-angular-points", type=int, default=DEFAULTS["qtaim_compact_local_recovery_max_angular_points"])
    p.add_argument("--qtaim-production-fast-qtaim-only", action=argparse.BooleanOptionalAction, default=DEFAULTS["qtaim_production_fast_qtaim_only"])
    p.add_argument("--qtaim-ray-inner-radial-order", type=int, default=DEFAULTS["qtaim_ray_inner_radial_order"])
    p.add_argument("--qtaim-ray-inner-angular-points", type=int, default=DEFAULTS["qtaim_ray_inner_angular_points"],
                   help="Angular grid for the fixed Beta-sphere inner region; outer angular convergence does not refine this grid.")
    p.add_argument("--qtaim-ray-inner-polar-order", type=int, default=20)
    p.add_argument("--qtaim-ray-inner-azimuth-order", type=int, default=16)
    p.add_argument("--qtaim-ray-outer-radial-order", type=int, default=DEFAULTS["qtaim_ray_outer_radial_order"])
    p.add_argument("--qtaim-ray-max-intersections", type=int, default=DEFAULTS["qtaim_ray_max_intersections"])
    p.add_argument("--qtaim-ray-problem-fraction", type=float, default=DEFAULTS["qtaim_ray_problem_fraction"])
    p.add_argument("--qtaim-ray-single-crossing-fastpath", action=argparse.BooleanOptionalAction, default=DEFAULTS["qtaim_ray_single_crossing_fastpath"],
                    help="Use certified single-crossing basin parity as the production fast path; audit a deterministic subset with endpoint RK45.")
    p.add_argument("--qtaim-ray-single-crossing-audit-fraction", type=float, default=DEFAULTS["qtaim_ray_single_crossing_audit_fraction"])
    p.add_argument("--qtaim-ray-endpoint-batch-enabled", action=argparse.BooleanOptionalAction, default=DEFAULTS["qtaim_ray_endpoint_batch_enabled"])
    p.add_argument("--qtaim-ray-endpoint-batch-size", type=int, default=DEFAULTS["qtaim_ray_endpoint_batch_size"])
    p.add_argument("--qtaim-ray-endpoint-batch-min-points", type=int, default=DEFAULTS["qtaim_ray_endpoint_batch_min_points"])
    p.add_argument("--qtaim-ray-endpoint-batch-scalar-fallback", action=argparse.BooleanOptionalAction, default=DEFAULTS["qtaim_ray_endpoint_batch_scalar_fallback"])
    p.add_argument("--qtaim-ray-cellular-seed-enabled", action=argparse.BooleanOptionalAction, default=DEFAULTS["qtaim_ray_cellular_seed_enabled"])
    p.add_argument("--qtaim-ray-cellular-seed-grid-level", type=int, default=DEFAULTS["qtaim_ray_cellular_seed_grid_level"])
    p.add_argument("--qtaim-ray-cellular-seed-max-rounds", type=int, default=DEFAULTS["qtaim_ray_cellular_seed_max_rounds"])
    p.add_argument("--qtaim-ray-cellular-seed-min-consensus", type=int, default=DEFAULTS["qtaim_ray_cellular_seed_min_consensus"])
    p.add_argument("--qtaim-ray-cellular-seed-consensus-fraction", type=float, default=DEFAULTS["qtaim_ray_cellular_seed_consensus_fraction"])
    p.add_argument("--qtaim-ray-cellular-seed-distance-factor", type=float, default=DEFAULTS["qtaim_ray_cellular_seed_distance_factor"])
    p.add_argument("--qtaim-ray-cellular-seed-radius", type=float, default=DEFAULTS["qtaim_ray_cellular_seed_radius"])
    p.add_argument("--qtaim-ray-cellular-capture-enabled", action=argparse.BooleanOptionalAction, default=DEFAULTS["qtaim_ray_cellular_capture_enabled"])
    p.add_argument("--qtaim-ray-cellular-open-ray-challenge", action=argparse.BooleanOptionalAction, default=DEFAULTS["qtaim_ray_cellular_open_ray_challenge"], help="Use existing cellular/off-grid endpoint labels only to challenge zero-hit IAS rays; never directly assign production intervals.")
    p.add_argument("--qtaim-compact-open-frontier-preflight", dest="qtaim_compact_open_frontier_preflight_enabled", action=argparse.BooleanOptionalAction, default=DEFAULTS["qtaim_compact_open_frontier_preflight_enabled"], help="Run the legacy all-atom compact-open geometry preflight; diagnostic-only and disabled by default in production.")
    p.add_argument("--qtaim-ray-cellular-capture-dcomp-bohr", type=float, default=DEFAULTS["qtaim_ray_cellular_capture_dcomp_bohr"])
    p.add_argument("--qtaim-ray-cellular-neargrid-capture", action=argparse.BooleanOptionalAction, default=DEFAULTS["qtaim_ray_cellular_neargrid_capture"])
    p.add_argument("--qtaim-ray-cellular-neargrid-k", type=int, default=DEFAULTS["qtaim_ray_cellular_neargrid_k"])
    p.add_argument("--qtaim-ray-cellular-neargrid-min-consensus", type=int, default=DEFAULTS["qtaim_ray_cellular_neargrid_min_consensus"])
    p.add_argument("--qtaim-ray-cellular-neargrid-max-distance", type=float, default=DEFAULTS["qtaim_ray_cellular_neargrid_max_distance"])
    p.add_argument("--qtaim-ray-cellular-neargrid-cosine-min", type=float, default=DEFAULTS["qtaim_ray_cellular_neargrid_cosine_min"])
    p.add_argument("--qtaim-ray-cellular-neargrid-density-eps", type=float, default=DEFAULTS["qtaim_ray_cellular_neargrid_density_eps"])
    p.add_argument("--qtaim-ray-cellular-endpoint-validation-points", type=int, default=DEFAULTS["qtaim_ray_cellular_endpoint_validation_points"])
    p.add_argument("--qtaim-ray-cellular-capture-step", type=float, default=DEFAULTS["qtaim_ray_cellular_capture_step"])
    p.add_argument("--qtaim-ray-cellular-capture-max-steps", type=int, default=DEFAULTS["qtaim_ray_cellular_capture_max_steps"])
    p.add_argument("--qtaim-ray-cellular-validation-points", type=int, default=DEFAULTS["qtaim_ray_cellular_validation_points"])
    p.add_argument("--qtaim-ray-cellular-disable-on-validation-mismatch", action=argparse.BooleanOptionalAction, default=DEFAULTS["qtaim_ray_cellular_disable_on_validation_mismatch"])
    p.add_argument("--qtaim-persistent-stage-cache", action=argparse.BooleanOptionalAction, default=DEFAULTS["qtaim_persistent_stage_cache"])
    p.add_argument("--qtaim-stage-cache-max-mb", type=float, default=DEFAULTS["qtaim_stage_cache_max_mb"])
    p.add_argument("--qtaim-seed-cache-persist", action=argparse.BooleanOptionalAction, default=DEFAULTS["qtaim_seed_cache_persist"])
    p.add_argument("--qtaim-ray-geometry-cache-persist", action=argparse.BooleanOptionalAction, default=DEFAULTS["qtaim_ray_geometry_cache_persist"])
    p.add_argument("--qtaim-ray-endpoint-cache-persist", action=argparse.BooleanOptionalAction, default=DEFAULTS["qtaim_ray_endpoint_cache_persist"])
    p.add_argument("--qtaim-ias-trial-cache-persist", action=argparse.BooleanOptionalAction, default=DEFAULTS["qtaim_ias_trial_cache_persist"])
    p.add_argument("--qtaim-ias-metrics-cache-persist", action=argparse.BooleanOptionalAction, default=DEFAULTS["qtaim_ias_metrics_cache_persist"])
    p.add_argument("--qtaim-ias-relax-cache-persist", action=argparse.BooleanOptionalAction, default=DEFAULTS["qtaim_ias_relax_cache_persist"])
    p.add_argument("--qtaim-cache-failed-stages", action=argparse.BooleanOptionalAction, default=DEFAULTS["qtaim_cache_failed_stages"])
    p.add_argument("--qtaim-rk45-batch-enabled", action=argparse.BooleanOptionalAction, default=DEFAULTS["qtaim_rk45_batch_enabled"])
    p.add_argument("--qtaim-rk45-batch-size", type=int, default=DEFAULTS["qtaim_rk45_batch_size"])
    p.add_argument("--qtaim-rk45-batch-min-active", type=int, default=DEFAULTS["qtaim_rk45_batch_min_active"])
    p.add_argument("--qtaim-rk45-batch-scalar-retry", action=argparse.BooleanOptionalAction, default=DEFAULTS["qtaim_rk45_batch_scalar_retry"])
    p.add_argument("--qtaim-rk45-batch-progress", action=argparse.BooleanOptionalAction, default=DEFAULTS["qtaim_rk45_batch_progress"])
    p.add_argument("--qtaim-ray-structural-failure-abort-fraction", type=float, default=DEFAULTS["qtaim_ray_structural_failure_abort_fraction"])
    p.add_argument("--qtaim-ray-structural-failure-dominant-reason-fraction", type=float, default=DEFAULTS["qtaim_ray_structural_failure_dominant_reason_fraction"])
    p.add_argument("--qtaim-ray-problem-max-rays", type=int, default=DEFAULTS["qtaim_ray_problem_max_rays"])
    p.add_argument("--qtaim-ray-boundary-bisection-steps", type=int, default=DEFAULTS["qtaim_ray_boundary_bisection_steps"])
    p.add_argument("--qtaim-exact-repair-transition-batch", dest="qtaim_exact_repair_transition_batch_enabled", action=argparse.BooleanOptionalAction, default=DEFAULTS["qtaim_exact_repair_transition_batch_enabled"], help="Enable the verified EXACT_REPAIR transition pre-batch accelerator for targeted ZERO_HIT rays; production defaults to enabled because the corrected batch is the vectorized cold-path accelerator and the existing parallel exact-repair worker remains the fallback.")
    p.add_argument("--qtaim-ray-parallel-fallback-enabled", action=argparse.BooleanOptionalAction, default=DEFAULTS["qtaim_ray_parallel_fallback_enabled"])
    p.add_argument("--qtaim-ray-parallel-fallback-workers", type=int, default=DEFAULTS["qtaim_ray_parallel_fallback_workers"])
    p.add_argument("--qtaim-ray-parallel-fallback-max-rays", type=int, default=DEFAULTS["qtaim_ray_parallel_fallback_max_rays"])
    p.add_argument("--qtaim-ray-endpoint-trace-max-arc", type=float, default=DEFAULTS["qtaim_ray_endpoint_trace_max_arc"])
    p.add_argument("--qtaim-ray-endpoint-trace-max-steps", type=int, default=DEFAULTS["qtaim_ray_endpoint_trace_max_steps"])
    p.add_argument("--qtaim-ray-capture-enabled", action=argparse.BooleanOptionalAction, default=DEFAULTS["qtaim_ray_capture_enabled"])
    p.add_argument("--qtaim-ray-independent-grid-audit", action=argparse.BooleanOptionalAction, default=DEFAULTS["qtaim_ray_independent_grid_audit"])
    p.add_argument("--qtaim-ray-independent-audit-points", type=int, default=DEFAULTS["qtaim_ray_independent_audit_points"])
    p.add_argument("--qtaim-ray-independent-audit-max-mismatch", type=int, default=DEFAULTS["qtaim_ray_independent_audit_max_mismatch"])
    p.add_argument("--qtaim-ray-independent-audit-max-unclassified", type=float, default=DEFAULTS["qtaim_ray_independent_audit_max_unclassified"])

    p.add_argument("--qtaim-global-density-volume-witness", dest="qtaim_global_density_volume_witness", action=argparse.BooleanOptionalAction, default=DEFAULTS["qtaim_global_density_volume_witness"])
    p.add_argument("--qtaim-independent-grid-mass-witness", dest="qtaim_independent_grid_mass_witness", action=argparse.BooleanOptionalAction, default=DEFAULTS["qtaim_independent_grid_mass_witness"])
    p.add_argument("--qtaim-independent-grid-mass-witness-level", type=int, default=DEFAULTS["qtaim_independent_grid_mass_witness_level"])
    p.add_argument("--qtaim-independent-grid-mass-witness-max-level", type=int, default=DEFAULTS["qtaim_independent_grid_mass_witness_max_level"])
    p.add_argument("--qtaim-independent-grid-mass-witness-tol", type=float, default=DEFAULTS["qtaim_independent_grid_mass_witness_tol"])
    p.add_argument("--qtaim-independent-grid-mass-witness-strict", dest="qtaim_independent_grid_mass_witness_strict", action=argparse.BooleanOptionalAction, default=DEFAULTS["qtaim_independent_grid_mass_witness_strict"])
    p.add_argument("--qtaim-independent-grid-mass-witness-force-after-ray-failure", dest="qtaim_independent_grid_mass_witness_force_after_ray_failure", action=argparse.BooleanOptionalAction, default=DEFAULTS["qtaim_independent_grid_mass_witness_force_after_ray_failure"])
    p.add_argument("--qtaim-diatomic-ias-partition-witness", dest="qtaim_diatomic_ias_partition_witness", action=argparse.BooleanOptionalAction, default=DEFAULTS["qtaim_diatomic_ias_partition_witness"])
    p.add_argument("--qtaim-diatomic-ias-partition-witness-npolar", dest="qtaim_diatomic_ias_partition_witness_npolar", type=int, default=DEFAULTS["qtaim_diatomic_ias_partition_witness_npolar"])
    p.add_argument("--qtaim-diatomic-ias-partition-witness-nazimuth", dest="qtaim_diatomic_ias_partition_witness_nazimuth", type=int, default=DEFAULTS["qtaim_diatomic_ias_partition_witness_nazimuth"])
    p.add_argument("--qtaim-diatomic-ias-partition-witness-radial-order", dest="qtaim_diatomic_ias_partition_witness_radial_order", type=int, default=DEFAULTS["qtaim_diatomic_ias_partition_witness_radial_order"])
    p.add_argument("--qtaim-diatomic-ias-partition-witness-min-radius", dest="qtaim_diatomic_ias_partition_witness_min_radius", type=float, default=DEFAULTS["qtaim_diatomic_ias_partition_witness_min_radius"])
    p.add_argument("--qtaim-diatomic-ias-partition-witness-max-points", dest="qtaim_diatomic_ias_partition_witness_max_points", type=int, default=DEFAULTS["qtaim_diatomic_ias_partition_witness_max_points"])
    p.add_argument("--qtaim-independent-grid-lagrangian-witness", dest="qtaim_independent_grid_lagrangian_witness", action=argparse.BooleanOptionalAction, default=DEFAULTS["qtaim_independent_grid_lagrangian_witness"])
    p.add_argument("--qtaim-independent-grid-lagrangian-tol", type=float, default=DEFAULTS["qtaim_independent_grid_lagrangian_tol"])
    p.add_argument("--grid-level", type=int, default=DEFAULTS["grid_level"])
    p.add_argument("--qtaim-grid-level-cache", dest="qtaim_grid_level_cache", action="store_true", default=DEFAULTS["qtaim_grid_level_cache"])
    p.add_argument("--no-qtaim-grid-level-cache", dest="qtaim_grid_level_cache", action="store_false")
    p.add_argument("--debug-grid", action="store_true", default=True, help="Print concise grid-attractor assignment diagnostics (enabled by default)")
    p.add_argument("--grid-convergence-increment", type=int, default=DEFAULTS["grid_convergence_increment"])
    p.add_argument("--grid-convergence-max-level", type=int, default=DEFAULTS["grid_convergence_max_level"],
                    help="Maximum requested grid convergence level before bounded automatic extension.")
    p.add_argument("--grid-convergence-auto-extend", action="store_true", default=DEFAULTS["grid_convergence_auto_extend"],
                    help="Permit bounded continuation beyond the requested convergence cap when the baseline error is demonstrably decreasing.")
    p.add_argument("--grid-convergence-auto-extend-max-level", type=int, default=DEFAULTS["grid_convergence_auto_extend_max_level"],
                    help="Hard ceiling for automatic grid convergence extension.")
    p.add_argument("--grid-convergence-reference", choices=["successive","baseline"], default=DEFAULTS["grid_convergence_reference"])
    p.add_argument("--grid-convergence-require-monotone-tail", dest="grid_convergence_require_monotone_tail", action="store_true", default=DEFAULTS["grid_convergence_require_monotone_tail"])
    p.add_argument("--no-grid-convergence-require-monotone-tail", dest="grid_convergence_require_monotone_tail", action="store_false")
    p.add_argument("--grid-convergence-store-snapshot", dest="grid_convergence_store_snapshot", action="store_true", default=DEFAULTS["grid_convergence_store_snapshot"])
    p.add_argument("--no-grid-convergence-store-snapshot", dest="grid_convergence_store_snapshot", action="store_false")
    p.add_argument("--grid-convergence-tail-factor", type=float, default=DEFAULTS["grid_convergence_tail_factor"])
    p.add_argument("--grid-convergence-cache-schema", default=DEFAULTS["grid_convergence_cache_schema"])
    p.add_argument("--qtaim-convergence-predictor", dest="qtaim_convergence_predictor", action="store_true", default=DEFAULTS["qtaim_convergence_predictor"])
    p.add_argument("--no-qtaim-convergence-predictor", dest="qtaim_convergence_predictor", action="store_false")
    p.add_argument("--quad-property-rel-tol", type=float, default=DEFAULTS["quad_property_rel_tol"])
    p.add_argument("--quad-property-abs-tol", type=float, default=DEFAULTS["quad_property_abs_tol"])
    p.add_argument("--ias-flux-max-excluded-fraction", type=float, default=DEFAULTS["ias_flux_max_excluded_fraction"])
    p.add_argument("--ias-surface-identity-scale-rms", type=float, default=DEFAULTS["ias_surface_identity_scale_rms"])
    p.add_argument("--ias-surface-identity-scale-hausdorff", type=float, default=DEFAULTS["ias_surface_identity_scale_hausdorff"])
    p.add_argument("--qtaim-checkpoint-require-scientific-pass", dest="qtaim_checkpoint_require_scientific_pass", action="store_true", default=DEFAULTS["qtaim_checkpoint_require_scientific_pass"])
    p.add_argument("--no-qtaim-checkpoint-require-scientific-pass", dest="qtaim_checkpoint_require_scientific_pass", action="store_false")
    p.add_argument("--qtaim-problem-atom-max-fraction", type=float, default=DEFAULTS["qtaim_problem_atom_max_fraction"])
    p.add_argument("--qtaim-volume-rho-threshold", type=float, default=DEFAULTS["qtaim_volume_rho_threshold"],
                   help="Density threshold used only for diagnostic thresholded basin volume; never an electronic convergence gate")
    p.add_argument("--qtaim-volume-convergence-exclude", dest="qtaim_volume_convergence_exclude", action="store_true", default=DEFAULTS["qtaim_volume_convergence_exclude"])
    p.add_argument("--no-qtaim-volume-convergence-exclude", dest="qtaim_volume_convergence_exclude", action="store_false")
    p.add_argument("--qtaim-require-final-ias-for-flux", dest="qtaim_require_final_ias_for_flux", action="store_true", default=DEFAULTS["qtaim_require_final_ias_for_flux"])
    p.add_argument("--qtaim-production-require-triangle-flux-qc", dest="qtaim_production_require_triangle_flux_qc", action=argparse.BooleanOptionalAction, default=DEFAULTS["qtaim_production_require_triangle_flux_qc"], help="Promote discrete triangle-face normalized-flux diagnostics to a production gate.")
    p.add_argument("--qtaim-diagnostic-triangle-flux-after-shell", dest="qtaim_diagnostic_triangle_flux_after_shell", action=argparse.BooleanOptionalAction, default=DEFAULTS["qtaim_diagnostic_triangle_flux_after_shell"], help="Run the exhaustive triangle-face flux diagnostic after shell failure; never changes production unless explicitly promoted.")

    p.add_argument("--no-qtaim-require-final-ias-for-flux", dest="qtaim_require_final_ias_for_flux", action="store_false")
    p.add_argument("--ias-surface-identity-rms-tol", type=float, default=DEFAULTS["ias_surface_identity_rms_tol"])
    p.add_argument("--ias-surface-identity-hausdorff-tol", type=float, default=DEFAULTS["ias_surface_identity_hausdorff_tol"])
    p.add_argument("--ias-surface-identity-normal-tol-deg", type=float, default=DEFAULTS["ias_surface_identity_normal_tol_deg"])
    p.add_argument("--ias-surface-identity-require-topology", dest="ias_surface_identity_require_topology", action="store_true", default=DEFAULTS["ias_surface_identity_require_topology"])
    p.add_argument("--no-ias-surface-identity-require-topology", dest="ias_surface_identity_require_topology", action="store_false")
    p.add_argument("--ias-surface-identity-min-consecutive", type=int, default=DEFAULTS["ias_surface_identity_min_consecutive"], help="Consecutive IAS surface-QC passes required before final IAS acceptance")
    p.add_argument("--qtaim-cp-first-strict", dest="qtaim_cp_first_strict", action="store_true", default=DEFAULTS["qtaim_cp_first_strict"])
    p.add_argument("--no-qtaim-cp-first-strict", dest="qtaim_cp_first_strict", action="store_false")
    p.add_argument("--qtaim-problem-atom-refinement", dest="qtaim_problem_atom_refinement", action="store_true", default=DEFAULTS["qtaim_problem_atom_refinement"])
    p.add_argument("--no-qtaim-problem-atom-refinement", dest="qtaim_problem_atom_refinement", action="store_false")
    p.add_argument("--qtaim-problem-atom-tol", type=float, default=DEFAULTS["qtaim_problem_atom_tol"])
    p.add_argument("--grid-convergence-window", type=int, default=DEFAULTS["grid_convergence_window"], help="Recent level window for oscillation-aware quadrature convergence")
    p.add_argument("--grid-convergence-min-passes-in-window", type=int, default=DEFAULTS["grid_convergence_min_passes_in_window"], help="Minimum baseline-qualified levels in the recent window")
    p.add_argument("--grid-convergence-min-consecutive", type=int, default=DEFAULTS["grid_convergence_min_consecutive"],
                   help="Consecutive passing transitions required; strict production default is 2.")
    p.add_argument("--cp-require-inventory-stability", dest="cp_require_inventory_stability", action="store_true", default=DEFAULTS["cp_require_inventory_stability"])
    p.add_argument("--no-cp-require-inventory-stability", dest="cp_require_inventory_stability", action="store_false")
    p.add_argument("--cp-inventory-stability-count", type=int, default=DEFAULTS["cp_inventory_stability_count"])
    p.add_argument("--cp-position-stability-tol", type=float, default=DEFAULTS["cp_position_stability_tol"])
    p.add_argument("--qtaim-store-property-level-history", dest="qtaim_store_property_level_history", action="store_true", default=DEFAULTS["qtaim_store_property_level_history"])
    p.add_argument("--no-qtaim-store-property-level-history", dest="qtaim_store_property_level_history", action="store_false")
    p.add_argument("--x2c-density-audit-samples", type=int, default=DEFAULTS["x2c_density_audit_samples"])
    p.add_argument("--x2c-density-audit-rho-rel-tol", type=float, default=DEFAULTS["x2c_density_audit_rho_rel_tol"])
    p.add_argument("--x2c-density-audit-grad-rel-tol", type=float, default=DEFAULTS["x2c_density_audit_grad_rel_tol"])
    p.add_argument("--x2c-density-audit-lap-rel-tol", type=float, default=DEFAULTS["x2c_density_audit_lap_rel_tol"])
    p.add_argument("--grid-block-size", type=int, default=DEFAULTS["grid_block_size"])
    p.add_argument("--grid-rk-step", type=float, default=DEFAULTS["grid_rk_step"])
    p.add_argument("--qtaim-trace-integrator", choices=["silvi_rk2","adaptive_heun","fixed_rk2","rk45_reference"], default=DEFAULTS["qtaim_trace_integrator"])
    p.add_argument("--qtaim-trace-initial-step", type=float, default=DEFAULTS["qtaim_trace_initial_step"])
    p.add_argument("--qtaim-trace-min-step", type=float, default=DEFAULTS["qtaim_trace_min_step"])
    p.add_argument("--qtaim-trace-max-step", type=float, default=DEFAULTS["qtaim_trace_max_step"])
    p.add_argument("--qtaim-trace-atol", type=float, default=DEFAULTS["qtaim_trace_atol"])
    p.add_argument("--qtaim-trace-rtol", type=float, default=DEFAULTS["qtaim_trace_rtol"])
    p.add_argument("--grid-trust-radius", type=float, default=DEFAULTS["grid_trust_radius"])
    p.add_argument("--grid-max-steps", type=int, default=DEFAULTS["grid_max_steps"])
    p.add_argument("--grid-gradient-floor", type=float, default=DEFAULTS["grid_gradient_floor"])
    p.add_argument("--grid-negative-weight-tol", type=float, default=DEFAULTS["grid_negative_weight_tol"])
    p.add_argument("--grid-density-prune-tol", type=float, default=DEFAULTS["grid_density_prune_tol"], help="Optional auditable density-tail pruning tolerance; 0 disables pruning")
    p.add_argument("--quad-max-depth", type=int, default=DEFAULTS["quad_max_depth"])
    p.add_argument("--quad-max-cells", type=int, default=DEFAULTS["quad_max_cells"])
    p.add_argument("--quad-margin", type=float, default=DEFAULTS["quad_margin"])
    p.add_argument("--quad-margin-step", type=float, default=DEFAULTS["quad_margin_step"])
    p.add_argument("--quad-rtol", type=float, default=DEFAULTS["quad_rtol"])
    p.add_argument("--quad-atol", type=float, default=DEFAULTS["quad_atol"])
    p.add_argument("--quad-property-tol", type=float, default=DEFAULTS["quad_property_tol"])
    p.add_argument("--charge-tol", type=float, default=DEFAULTS["charge_tol"])
    p.add_argument("--laplacian-tol", type=float, default=DEFAULTS["laplacian_tol"])
    p.add_argument("--idempotency-tol", type=float, default=DEFAULTS["idempotency_tol"])
    p.add_argument("--metric-tol", type=float, default=DEFAULTS["metric_tol"])
    p.add_argument("--x2c-dhf-projection-tol", type=float, default=DEFAULTS["x2c_dhf_projection_tol"], help="Maximum allowed DHF-derived X2C 4c reconstruction residual")
    p.add_argument("--li-di-tol", type=float, default=DEFAULTS["li_di_tol"])
    p.add_argument("--tail-tol", type=float, default=DEFAULTS["tail_tol"])
    p.add_argument("--density-hermiticity-tol", type=float, default=DEFAULTS["density_hermiticity_tol"])
    p.add_argument("--flux-neighbors", type=int, default=DEFAULTS["flux_neighbors"])
    p.add_argument("--flux-rms-tol", type=float, default=DEFAULTS["flux_rms_tol"])
    p.add_argument("--flux-max-tol", type=float, default=DEFAULTS["flux_max_tol"])
    p.add_argument("--boundary-bisect-tol", type=float, default=DEFAULTS["boundary_bisect_tol"])
    p.add_argument("--ias-flux-polish-enabled", dest="ias_flux_polish_enabled", action="store_true", default=DEFAULTS["ias_flux_polish_enabled"])
    p.add_argument("--no-ias-flux-polish-enabled", dest="ias_flux_polish_enabled", action="store_false")
    p.add_argument("--boundary-min-samples", type=int, default=DEFAULTS["boundary_min_samples"])
    p.add_argument("--monge-ridge", type=float, default=DEFAULTS["monge_ridge"])
    p.add_argument("--monge-svd-rcond", type=float, default=DEFAULTS["monge_svd_rcond"])
    p.add_argument("--use-smearing-preconditioner", action="store_true")
    p.add_argument("--smearing-sigma", type=float, default=DEFAULTS["smearing_sigma"])
    p.add_argument("--two-electron-soc", choices=["none","external"], default="none")
    p.add_argument("--require-two-electron-soc", action="store_true")
    p.add_argument("--no-convergence-validation", action="store_true")
    p.add_argument("--stop-after", choices=["transfer","dhf","x2c","wavefunction","topology","qtaim","all"], default="all",
                   help="Stop after a stage. wavefunction: after the wavefunction folder; topology: after the critical "
                        "points, molecular graph and plane maps (no basin integration)")
    p.add_argument("--x2c-soc-benchmark-only", action="store_true", default=DEFAULTS["x2c_soc_benchmark_only"],
                   help="Run ORCA->RDHF->X2C forensic SOC benchmark only; skip QTAIM and terminate after the X2C forensic audit.")
    p.add_argument("--soc-benchmark-files", nargs="+", default=None,
                   help="Run a sequential common-space 1e-SOC benchmark over multiple .gbw files and aggregate results into CSV/JSON.")
    p.add_argument("--soc-benchmark-outdir", default=DEFAULTS["soc_benchmark_outdir"],
                   help="Output directory for the aggregated multi-system SOC benchmark.")
    p.add_argument("--soc-benchmark-labels", default=DEFAULTS["soc_benchmark_labels"],
                   help="Comma-separated benchmark labels corresponding to --soc-benchmark-files.")
    p.add_argument("--restart", dest="restart", action="store_true", default=True,
                   help="Reuse valid QTAIM checkpoints by default; incompatible or stale checkpoints are ignored")
    p.add_argument("--no-restart", dest="restart", action="store_false",
                   help="Force recomputation of QTAIM stages even when a valid checkpoint exists")
    p.add_argument("--outdir", default=None, help="Output/provenance directory; defaults to <input-stem>_catrina_v<version>_artifacts")

    # Scientific hardening controls (fail-closed gates).
    p.add_argument("--x2c-density-audit-preflight", dest="x2c_density_audit_preflight_enabled",
                   action="store_true", default=DEFAULTS["x2c_density_audit_preflight_enabled"])
    p.add_argument("--no-x2c-density-audit-preflight", dest="x2c_density_audit_preflight_enabled",
                   action="store_false")
    p.add_argument("--x2c-density-audit-seed", type=int, default=DEFAULTS["x2c_density_audit_seed"])
    p.add_argument("--x2c-density-audit-quantile", type=float, default=DEFAULTS["x2c_density_audit_quantile"])
    p.add_argument("--qtaim-dhf-gradient-kernel-audit", dest="qtaim_dhf_gradient_kernel_audit_enabled",
                   action="store_true", default=DEFAULTS["qtaim_dhf_gradient_kernel_audit_enabled"])
    p.add_argument("--no-qtaim-dhf-gradient-kernel-audit", dest="qtaim_dhf_gradient_kernel_audit_enabled", action="store_false")
    p.add_argument("--qtaim-dhf-gradient-kernel-audit-samples", type=int, default=DEFAULTS["qtaim_dhf_gradient_kernel_audit_samples"])
    p.add_argument("--qtaim-dhf-gradient-kernel-audit-abs-tol", type=float, default=DEFAULTS["qtaim_dhf_gradient_kernel_audit_abs_tol"])
    p.add_argument("--qtaim-dhf-gradient-kernel-audit-rel-tol", type=float, default=DEFAULTS["qtaim_dhf_gradient_kernel_audit_rel_tol"])
    p.add_argument("--x2c-density-audit-min-samples-per-stratum", type=int, default=DEFAULTS["x2c_density_audit_min_samples_per_stratum"])
    p.add_argument("--qtaim-x2c-density-contract-audit", dest="qtaim_x2c_density_contract_audit", action="store_true", default=DEFAULTS["qtaim_x2c_density_contract_audit"])
    p.add_argument("--no-qtaim-x2c-density-contract-audit", dest="qtaim_x2c_density_contract_audit", action="store_false")
    p.add_argument("--qtaim-x2c-density-contract-samples", type=int, default=DEFAULTS["qtaim_x2c_density_contract_samples"])
    p.add_argument("--qtaim-field-injection-witness-samples", type=int, default=DEFAULTS["qtaim_field_injection_witness_samples"])
    p.add_argument("--qtaim-laplacian-failure-auto-forensics", dest="qtaim_laplacian_failure_auto_forensics", action=argparse.BooleanOptionalAction, default=DEFAULTS["qtaim_laplacian_failure_auto_forensics"], help="On a strict primary basin-Laplacian failure, automatically persist a budget-capped atom-stratified Laplacian audit, pointwise finite-difference witness and report-only IAS triangle sample. Set audit max-points=0 only when an exhaustive audit is intended. Does not relax QC.")
    p.add_argument("--qtaim-laplacian-reference-route-recovery", dest="qtaim_laplacian_reference_route_recovery", action=argparse.BooleanOptionalAction, default=DEFAULTS["qtaim_laplacian_reference_route_recovery"], help="If strict Laplacian QC fails, permit the unscreened AO-reference integral to replace the optimized property-route integral only when the full same-basin audit is complete and every atom passes the unchanged Laplacian tolerance. Any missing, non-finite, incomplete or failing reference leaves strict QC failed.")
    p.add_argument("--qtaim-laplacian-resolution-retry", dest="qtaim_laplacian_resolution_retry", action=argparse.BooleanOptionalAction, default=DEFAULTS["qtaim_laplacian_resolution_retry"], help="On a Laplacian-only strict failure, try one higher-order radial integration and, if it still fails, one bounded angular-resolution refinement on the same IAS mesh. Every strict gate and tolerance remains unchanged.")
    p.add_argument("--qtaim-laplacian-retry-inner-radial-order", dest="qtaim_laplacian_retry_inner_radial_order", type=int, default=DEFAULTS["qtaim_laplacian_retry_inner_radial_order"], help="Inner radial order for the single bounded Laplacian retry (default 48).")
    p.add_argument("--qtaim-laplacian-retry-outer-radial-order", dest="qtaim_laplacian_retry_outer_radial_order", type=int, default=DEFAULTS["qtaim_laplacian_retry_outer_radial_order"], help="Outer radial order for the single bounded Laplacian retry (default 48).")
    p.add_argument("--qtaim-laplacian-retry-angular-multiplier", dest="qtaim_laplacian_retry_angular_multiplier", type=int, default=DEFAULTS["qtaim_laplacian_retry_angular_multiplier"], help="Topology-tier angular-cardinality multiplier for the second strict Laplacian-only retry (default 2; valid 2..4).")
    p.add_argument("--qtaim-laplacian-followup-radial-orders", dest="qtaim_laplacian_followup_radial_orders", type=int, nargs="+", default=DEFAULTS["qtaim_laplacian_followup_radial_orders"], help="Failure-only additional radial orders after the standard radial/angular retries (default 64 80); candidates must pass every non-Laplacian gate and only a full strict PASS may be committed.")
    p.add_argument("--qtaim-laplacian-domain-convergence-diagnostic", dest="qtaim_laplacian_domain_convergence_diagnostic", action=argparse.BooleanOptionalAction, default=DEFAULTS["qtaim_laplacian_domain_convergence_diagnostic"], help="After radial/angular retries fail only the Laplacian gate, evaluate a report-only incremental outer-shell integral trend on a private copy of the IAS/basin. Cannot authorize PASS.")
    p.add_argument("--qtaim-laplacian-domain-probe-radii", dest="qtaim_laplacian_domain_probe_radii", type=float, nargs="+", default=DEFAULTS["qtaim_laplacian_domain_probe_radii"], help="Outer-domain endpoints for the failure-only Laplacian shell diagnostic (default 9.5 10.5 bohr; further radii must be explicitly requested).")
    p.add_argument("--qtaim-ray-laplacian-audit", dest="qtaim_ray_laplacian_audit", action=argparse.BooleanOptionalAction, default=DEFAULTS["qtaim_ray_laplacian_audit"], help="Reevaluate the Laplacian field on the final basin; a capped sample is diagnostic-only, while a completed full audit is conjunctive with the primary integral gate.")
    p.add_argument("--qtaim-ray-laplacian-audit-max-points", dest="qtaim_ray_laplacian_audit_max_points", type=int, default=DEFAULTS["qtaim_ray_laplacian_audit_max_points"], help="Maximum deterministic atom-stratified basin points; selected-bin weights conserve each atom’s total quadrature weight; 0 requests the full basin and makes completion mandatory in strict QC.")
    p.add_argument("--qtaim-independent-ias-flux-audit", dest="qtaim_independent_ias_flux_audit", action=argparse.BooleanOptionalAction, default=DEFAULTS["qtaim_independent_ias_flux_audit"], help="Direct physical-gradient diagnostic on a deterministic triangle sample of the persisted final IAS mesh; report-only, never a full-surface certificate by itself.")
    p.add_argument("--qtaim-independent-ias-flux-audit-max-triangles", dest="qtaim_independent_ias_flux_audit_max_triangles", type=int, default=DEFAULTS["qtaim_independent_ias_flux_audit_max_triangles"], help="Maximum triangle count for flux diagnostics. Default 4096 is sampled; 0 explicitly requests every triangle.")
    p.add_argument("--qtaim-require-prevolume-ias-flux-screen", dest="qtaim_require_prevolume_ias_flux_screen", action=argparse.BooleanOptionalAction, default=DEFAULTS["qtaim_require_prevolume_ias_flux_screen"], help="In strict IAS-first mode require a finite, tolerance-passing direct-gradient triangle sample before basin-volume quadrature. The sample is a necessary screen, never a full-surface certificate.")
    p.add_argument("--qtaim-field-injection-witness-full-fd", dest="qtaim_field_injection_witness_full_fd", action=argparse.BooleanOptionalAction, default=DEFAULTS["qtaim_field_injection_witness_full_fd"], help="Run independent finite-difference gradient and Laplacian checks at deterministic field points.")
    p.add_argument("--qtaim-field-injection-witness-grad-abs-tol", type=float, default=DEFAULTS["qtaim_field_injection_witness_grad_abs_tol"])
    p.add_argument("--qtaim-field-injection-witness-grad-rel-tol", type=float, default=DEFAULTS["qtaim_field_injection_witness_grad_rel_tol"])
    p.add_argument("--qtaim-field-injection-witness-lap-rel-tol", type=float, default=DEFAULTS["qtaim_field_injection_witness_lap_rel_tol"])
    p.add_argument("--qtaim-x2c-density-contract-rho-abs-tol", type=float, default=DEFAULTS["qtaim_x2c_density_contract_rho_abs_tol"])
    p.add_argument("--qtaim-x2c-density-contract-rho-rel-tol", type=float, default=DEFAULTS["qtaim_x2c_density_contract_rho_rel_tol"])
    p.add_argument("--qtaim-x2c-density-contract-grad-abs-tol", type=float, default=DEFAULTS["qtaim_x2c_density_contract_grad_abs_tol"])
    p.add_argument("--qtaim-x2c-density-contract-grad-rel-tol", type=float, default=DEFAULTS["qtaim_x2c_density_contract_grad_rel_tol"])
    p.add_argument("--qtaim-x2c-density-contract-lap-abs-tol", type=float, default=DEFAULTS["qtaim_x2c_density_contract_lap_abs_tol"])
    p.add_argument("--qtaim-x2c-density-contract-lap-rel-tol", type=float, default=DEFAULTS["qtaim_x2c_density_contract_lap_rel_tol"])
    p.add_argument("--qtaim-x2c-density-export-components", dest="qtaim_x2c_density_export_components", action="store_true", default=DEFAULTS["qtaim_x2c_density_export_components"])
    p.add_argument("--no-qtaim-x2c-density-export-components", dest="qtaim_x2c_density_export_components", action="store_false")
    p.add_argument("--x2c-projection-condition-warn", type=float, default=DEFAULTS["x2c_projection_condition_warn"])
    p.add_argument("--x2c-projection-condition-fail", type=float, default=DEFAULTS["x2c_projection_condition_fail"])
    p.add_argument("--x2c-projection-raw-hermiticity-tol", type=float, default=DEFAULTS["x2c_projection_raw_hermiticity_tol"])
    p.add_argument("--wfx-export", dest="export_wfx", action="store_true", default=DEFAULTS["export_wfx"],
                   help="Export an explicitly labelled density-equivalent scalar decomposition to WFX.")
    p.add_argument("--wfx-include-virtuals", action="store_true", default=DEFAULTS["wfx_include_virtuals"])
    p.add_argument("--wfx-individual-spinors", action="store_true", default=DEFAULTS["wfx_individual_spinors"])
    p.add_argument("--wfx-no-verify", dest="wfx_verify", action="store_false", default=DEFAULTS["wfx_verify"])
    p.add_argument("--wfx-strict", dest="wfx_strict", action="store_true", default=DEFAULTS["wfx_strict"], help="Fail the whole workflow if the optional WFX exporter is unavailable or verification fails.")
    p.add_argument("--wfx-component-threshold", type=float, default=DEFAULTS["wfx_component_threshold"])
    p.add_argument("--wfx-output", default=None, help="Combined WFX output path. Default: <artifacts>/<state>_density_equivalent_spinors.wfx")
    p.add_argument("--qtaim-property-convergence-scale-floor", type=float, default=DEFAULTS["qtaim_property_convergence_scale_floor"])
    p.add_argument("--qtaim-ias-require-basin-side-certificate", dest="qtaim_ias_require_basin_side_certificate",
                   action="store_true", default=DEFAULTS["qtaim_ias_require_basin_side_certificate"])
    p.add_argument("--no-qtaim-ias-require-basin-side-certificate", dest="qtaim_ias_require_basin_side_certificate", action="store_false")
    p.add_argument("--qtaim-ias-basin-certificate-max-trace-steps", type=int, default=DEFAULTS["qtaim_ias_basin_certificate_max_trace_steps"])
    p.add_argument("--qtaim-ias-basin-certificate-max-vertices", type=int, default=DEFAULTS["qtaim_ias_basin_certificate_max_vertices"])
    # every runtime performance knob must have
    # an explicit CLI destination so DEFAULTS -> argparse -> runtime cannot drift.
    p.add_argument("--qtaim-ias-basin-fast-rk2", dest="qtaim_ias_basin_fast_rk2", action="store_true", default=DEFAULTS["qtaim_ias_basin_fast_rk2"],
                   help="Enable dual-resolution RK2 fast-path IAS basin certification with RK45 fallback.")
    p.add_argument("--no-qtaim-ias-basin-fast-rk2", dest="qtaim_ias_basin_fast_rk2", action="store_false",
                   help="Disable the RK2 IAS basin-certification fast path and force the robust fallback.")
    p.add_argument("--qtaim-ias-basin-fast-rk2-step", type=float, default=DEFAULTS["qtaim_ias_basin_fast_rk2_step"],
                   help="Coarse RK2 step used by the IAS basin fast-path trajectory audit.")
    p.add_argument("--qtaim-ias-basin-fast-rk2-refine-factor", type=float, default=DEFAULTS["qtaim_ias_basin_fast_rk2_refine_factor"],
                   help="Refinement factor for the second RK2 trajectory used for fast-path certification.")
    p.add_argument("--qtaim-ias-basin-fast-rk2-batch-size", type=int, default=DEFAULTS["qtaim_ias_basin_fast_rk2_batch_size"],
                   help="Number of IAS basin-side points processed as one vectorized RK2 batch.")
    p.add_argument("--qtaim-ias-final-certificate-worker-mb", type=int, default=DEFAULTS["qtaim_ias_final_certificate_worker_mb"],
                   help="Stage-local RAM budget estimate per IAS final-certification worker (MiB).")
    p.add_argument("--qtaim-ias-candidate-certificate-worker-mb", type=int, default=DEFAULTS["qtaim_ias_candidate_certificate_worker_mb"],
                   help="Stage-local RAM budget estimate per IAS candidate-certification worker (MiB).")
    p.add_argument("--qtaim-ias-final-certificate-chunksize", type=int, default=DEFAULTS["qtaim_ias_final_certificate_chunksize"],
                   help="Multiprocessing chunksize for batched IAS final basin-side certification tasks.")
    p.add_argument("--qtaim-stage-progress-refresh-seconds", dest="qtaim_stage_progress_refresh_seconds", type=float, default=DEFAULTS["qtaim_stage_progress_refresh_seconds"],
                   help="Refresh interval for compact in-place progress dashboards.")
    p.add_argument("--qtaim-ias-path-progress-refresh-seconds", dest="qtaim_ias_path_progress_refresh_seconds", type=float, default=DEFAULTS["qtaim_ias_path_progress_refresh_seconds"],
                   help="TTY refresh cadence for the compact IAS gradient-path progress dashboard (seconds)")
    p.add_argument("--ias-gradient-path-batch-enabled", action=argparse.BooleanOptionalAction, default=DEFAULTS["ias_gradient_path_batch_enabled"])
    p.add_argument("--ias-gradient-path-batch-size", type=int, default=DEFAULTS["ias_gradient_path_batch_size"])
    p.add_argument("--ias-gradient-path-batch-min-paths", type=int, default=DEFAULTS["ias_gradient_path_batch_min_paths"])
    p.add_argument("--ias-gradient-path-batch-scalar-retry", action=argparse.BooleanOptionalAction, default=DEFAULTS["ias_gradient_path_batch_scalar_retry"])
    p.add_argument("--ias-same-resolution-reuse", action=argparse.BooleanOptionalAction, default=DEFAULTS["ias_same_resolution_reuse"])
    p.add_argument("--ias-path-endpoint-continuation", dest="ias_path_endpoint_continuation_enabled", action=argparse.BooleanOptionalAction, default=DEFAULTS["ias_path_endpoint_continuation_enabled"],
                   help="Resume a validated IAS gradient-path family from certified outer endpoints when angular/start geometry is unchanged; otherwise use full BCP regeneration.")
    p.add_argument("--ias-path-endpoint-continuation-endpoint-tol", type=float, default=DEFAULTS["ias_path_endpoint_continuation_endpoint_tol"])
    p.add_argument("--ias-path-endpoint-continuation-min-radius-increment", type=float, default=DEFAULTS["ias_path_endpoint_continuation_min_radius_increment"])
    p.add_argument("--ias-gradient-path-integrator", choices=["geometric_rk2","dp54","legacy_rk2"], default=DEFAULTS["ias_gradient_path_integrator"],
                   help="IAS outward path integrator. geometric_rk2 is the production normalized-gradient scaffold; dp54 is an independent higher-order audit; legacy_rk2 is scalar compatibility/forensic mode.")
    p.add_argument("--ias-geometric-rk2-min-step", type=float, default=DEFAULTS["ias_geometric_rk2_min_step"])
    p.add_argument("--ias-geometric-rk2-max-retries", type=int, default=DEFAULTS["ias_geometric_rk2_max_retries"])
    p.add_argument("--ias-geometric-rk2-tangent-cos-min", type=float, default=DEFAULTS["ias_geometric_rk2_tangent_cos_min"])
    p.add_argument("--ias-geometric-rk2-gradient-direction-floor", type=float, default=DEFAULTS["ias_geometric_rk2_gradient_direction_floor"])
    p.add_argument("--ias-geometric-rk2-tail-local-error-tol", type=float, default=DEFAULTS["ias_geometric_rk2_tail_local_error_tol"])
    p.add_argument("--ias-geometric-rk2-tail-step-doubling-factor", type=float, default=DEFAULTS["ias_geometric_rk2_tail_step_doubling_factor"])
    p.add_argument("--ias-geometric-rk2-tail-max-step-doublings", type=int, default=DEFAULTS["ias_geometric_rk2_tail_max_step_doublings"])
    p.add_argument("--ias-geometric-rk2-tail-endpoint-field-tol", type=float, default=DEFAULTS["ias_geometric_rk2_tail_endpoint_field_tol"])
    p.add_argument("--ias-geometric-rk2-tail-grad-threshold", type=float, default=DEFAULTS["ias_geometric_rk2_tail_grad_threshold"])
    p.add_argument("--qtaim-aimall-iasviz-fixture-dir", default=None, help="Optional directory of supplied AIMAll .iasviz behavioral fixtures for --self-test")
    p.add_argument("--ias-geometric-rk2-tail-min-step", type=float, default=DEFAULTS["ias_geometric_rk2_tail_min_step"])
    p.add_argument("--ias-geometric-rk2-rho-increase-abs-tol", type=float, default=DEFAULTS["ias_geometric_rk2_rho_increase_abs_tol"])
    p.add_argument("--ias-geometric-rk2-rho-increase-rel-tol", type=float, default=DEFAULTS["ias_geometric_rk2_rho_increase_rel_tol"])
    p.add_argument("--ias-geometric-rk2-tail-rho-increase-abs-tol", type=float, default=DEFAULTS["ias_geometric_rk2_tail_rho_increase_abs_tol"])
    p.add_argument("--ias-geometric-rk2-tail-rho-increase-rel-tol", type=float, default=DEFAULTS["ias_geometric_rk2_tail_rho_increase_rel_tol"])
    p.add_argument("--ias-geometric-rk2-tail-radius-increase-tol", type=float, default=DEFAULTS["ias_geometric_rk2_tail_radius_increase_tol"])
    p.add_argument("--ias-geometric-rk2-step-shrink", type=float, default=DEFAULTS["ias_geometric_rk2_step_shrink"])
    p.add_argument("--ias-geometric-rk2-step-grow", type=float, default=DEFAULTS["ias_geometric_rk2_step_grow"])
    p.add_argument("--ias-geometric-rk2-accept-cos", type=float, default=DEFAULTS["ias_geometric_rk2_accept_cos"])
    p.add_argument("--ias-geometric-rk2-local-defect-tol-fraction", type=float, default=DEFAULTS["ias_geometric_rk2_local_defect_tol_fraction"])
    p.add_argument("--ias-geometric-rk2-min-speed-ratio", type=float, default=DEFAULTS["ias_geometric_rk2_min_speed_ratio"])
    p.add_argument("--ias-geometric-rk2-step-safety", type=float, default=DEFAULTS["ias_geometric_rk2_step_safety"])
    p.add_argument("--ias-geometric-rk2-step-grow-max", type=float, default=DEFAULTS["ias_geometric_rk2_step_grow_max"])
    p.add_argument("--qtaim-ray-path-fallback-continuation", action=argparse.BooleanOptionalAction, default=DEFAULTS["qtaim_ray_path_fallback_continuation"])
    p.add_argument("--qtaim-tail-dp54-escalation-enabled", action=argparse.BooleanOptionalAction, default=DEFAULTS["qtaim_tail_dp54_escalation_enabled"])
    p.add_argument("--qtaim-tail-dp54-escalate-on-direction-scale-reversal", action=argparse.BooleanOptionalAction, default=DEFAULTS["qtaim_tail_dp54_escalate_on_direction_scale_reversal"])
    p.add_argument("--qtaim-tail-dp54-escalation-min-remaining-radius", type=float, default=DEFAULTS["qtaim_tail_dp54_escalation_min_remaining_radius"])
    p.add_argument("--qtaim-tail-dp54-escalation-max-probe-lanes", type=int, default=DEFAULTS["qtaim_tail_dp54_escalation_max_probe_lanes"])
    p.add_argument("--qtaim-tail-full-fd-oracle-enabled", action=argparse.BooleanOptionalAction, default=DEFAULTS["qtaim_tail_full_fd_oracle_enabled"])
    p.add_argument("--qtaim-tail-full-fd-oracle-stride", type=int, default=DEFAULTS["qtaim_tail_full_fd_oracle_stride"])
    p.add_argument("--qtaim-tail-full-fd-oracle-step", type=float, default=DEFAULTS["qtaim_tail_full_fd_oracle_step"])
    p.add_argument("--qtaim-tail-full-fd-sample-every", type=int, default=DEFAULTS["qtaim_tail_full_fd_sample_every"])
    p.add_argument("--qtaim-tail-full-fd-max-lanes", type=int, default=DEFAULTS["qtaim_tail_full_fd_max_lanes"])
    p.add_argument("--qtaim-tail-full-fd-abs-tol", type=float, default=DEFAULTS["qtaim_tail_full_fd_abs_tol"])
    p.add_argument("--qtaim-tail-full-fd-rel-tol", type=float, default=DEFAULTS["qtaim_tail_full_fd_rel_tol"])
    p.add_argument("--qtaim-tail-radial-reparameterization-enabled", action=argparse.BooleanOptionalAction, default=DEFAULTS["qtaim_tail_radial_reparameterization_enabled"])
    p.add_argument("--qtaim-tail-radial-reparameterization-min-projection", type=float, default=DEFAULTS["qtaim_tail_radial_reparameterization_min_projection"])
    p.add_argument("--qtaim-tail-radial-reparameterization-initial-dR", type=float, default=DEFAULTS["qtaim_tail_radial_reparameterization_initial_dR"])
    p.add_argument("--qtaim-tail-radial-reparameterization-max-dR", type=float, default=DEFAULTS["qtaim_tail_radial_reparameterization_max_dR"])
    p.add_argument("--qtaim-tail-radial-reparameterization-min-dR", type=float, default=DEFAULTS["qtaim_tail_radial_reparameterization_min_dR"])
    p.add_argument("--qtaim-tail-radial-reparameterization-max-steps", type=int, default=DEFAULTS["qtaim_tail_radial_reparameterization_max_steps"])
    p.add_argument("--qtaim-tail-radial-reparameterization-bisection-steps", type=int, default=DEFAULTS["qtaim_tail_radial_reparameterization_bisection_steps"])
    p.add_argument("--qtaim-tail-resolution-controller-enabled", action=argparse.BooleanOptionalAction, default=DEFAULTS["qtaim_tail_resolution_controller_enabled"])
    p.add_argument("--qtaim-tail-resolution-probe-cos-min", type=float, default=DEFAULTS["qtaim_tail_resolution_probe_cos_min"])
    p.add_argument("--qtaim-tail-resolution-probe-derivative-rel-tol", type=float, default=DEFAULTS["qtaim_tail_resolution_probe_derivative_rel_tol"])
    p.add_argument("--qtaim-tail-resolution-probe-defect-fraction", type=float, default=DEFAULTS["qtaim_tail_resolution_probe_defect_fraction"])
    p.add_argument("--qtaim-tail-direction-defect-hard-gate", action=argparse.BooleanOptionalAction, default=DEFAULTS["qtaim_tail_direction_defect_hard_gate"])
    p.add_argument("--qtaim-tail-direction-stage-cos-hard-min", type=float, default=DEFAULTS["qtaim_tail_direction_stage_cos_hard_min"])
    p.add_argument("--qtaim-tail-min-step-failure-is-terminal", action=argparse.BooleanOptionalAction, default=DEFAULTS["qtaim_tail_min_step_failure_is_terminal"])
    p.add_argument("--qtaim-tail-current-telemetry-enabled", action=argparse.BooleanOptionalAction, default=DEFAULTS["qtaim_tail_current_telemetry_enabled"])
    p.add_argument("--qtaim-tail-geometric-resolution-enabled", action=argparse.BooleanOptionalAction, default=DEFAULTS["qtaim_tail_geometric_resolution_enabled"])
    p.add_argument("--qtaim-tail-geometric-min-chord-ratio", type=float, default=DEFAULTS["qtaim_tail_geometric_min_chord_ratio"])
    p.add_argument("--qtaim-tail-geometric-min-stage-direction-cos", type=float, default=DEFAULTS["qtaim_tail_geometric_min_stage_direction_cos"])
    p.add_argument("--qtaim-tail-dp54-pilot-steps", type=int, default=DEFAULTS["qtaim_tail_dp54_pilot_steps"])
    p.add_argument("--qtaim-tail-dp54-pilot-min-radial-efficiency", type=float, default=DEFAULTS["qtaim_tail_dp54_pilot_min_radial_efficiency"])
    p.add_argument("--qtaim-tail-dp54-pilot-min-chord-ratio", type=float, default=DEFAULTS["qtaim_tail_dp54_pilot_min_chord_ratio"])
    p.add_argument("--qtaim-tail-dp54-pilot-min-success-fraction", type=float, default=DEFAULTS["qtaim_tail_dp54_pilot_min_success_fraction"])
    p.add_argument("--ias-tail-recovery-progress-seconds", type=float, default=DEFAULTS["ias_tail_recovery_progress_seconds"])
    p.add_argument("--ias-tail-recovery-checkpoint-seconds", type=float, default=DEFAULTS["ias_tail_recovery_checkpoint_seconds"])
    p.add_argument("--ias-tail-recovery-pre-tail-checkpoint", action=argparse.BooleanOptionalAction, default=DEFAULTS["ias_tail_recovery_pre_tail_checkpoint"])
    p.add_argument("--ias-tail-recovery-live-state", action=argparse.BooleanOptionalAction, default=DEFAULTS["ias_tail_recovery_live_state"])
    p.add_argument("--ias-tail-recovery-checkpoint-reuse", action=argparse.BooleanOptionalAction, default=DEFAULTS["ias_tail_recovery_checkpoint_reuse"])
    p.add_argument("--qtaim-ray-path-fallback-probe-count", type=int, default=DEFAULTS["qtaim_ray_path_fallback_probe_count"])
    p.add_argument("--qtaim-ray-path-fallback-probe-min-success-fraction", type=float, default=DEFAULTS["qtaim_ray_path_fallback_probe_min_success_fraction"])
    p.add_argument("--qtaim-ray-path-fallback-min-steps", type=int, default=DEFAULTS["qtaim_ray_path_fallback_min_steps"])
    p.add_argument("--qtaim-ray-path-fallback-max-steps-cap", type=int, default=DEFAULTS["qtaim_ray_path_fallback_max_steps_cap"])
    p.add_argument("--qtaim-ray-path-fallback-budget-safety", type=float, default=DEFAULTS["qtaim_ray_path_fallback_budget_safety"])
    p.add_argument("--qtaim-ray-path-fallback-join-tol", type=float, default=DEFAULTS["qtaim_ray_path_fallback_join_tol"])
    p.add_argument("--ias-dp54-parameterization", choices=["auto","normalized_gradient","raw_gradient"], default=DEFAULTS["ias_dp54_parameterization"],
                   help="DP54 parameterization; auto uses normalized-gradient arclength for finite-domain IAS paths.")
    p.add_argument("--ias-dp54-initial-step-factor", type=float, default=DEFAULTS["ias_dp54_initial_step_factor"])
    p.add_argument("--ias-dp54-min-step", type=float, default=DEFAULTS["ias_dp54_min_step"])
    p.add_argument("--ias-dp54-max-step", type=float, default=DEFAULTS["ias_dp54_max_step"])
    p.add_argument("--ias-dp54-atol", type=float, default=DEFAULTS["ias_dp54_atol"])
    p.add_argument("--ias-dp54-rtol", type=float, default=DEFAULTS["ias_dp54_rtol"])
    p.add_argument("--ias-dp54-max-rejects", type=int, default=DEFAULTS["ias_dp54_max_rejects"])
    p.add_argument("--ias-dp54-gradient-floor", type=float, default=DEFAULTS["ias_dp54_gradient_floor"])
    p.add_argument("--ias-dp54-raw-speed-floor", type=float, default=DEFAULTS["ias_dp54_raw_speed_floor"])
    p.add_argument("--ias-dp54-raw-tau-max", type=float, default=DEFAULTS["ias_dp54_raw_tau_max"])
    p.add_argument("--ias-dp54-rho-increase-abs-tol", type=float, default=DEFAULTS["ias_dp54_rho_increase_abs_tol"])
    p.add_argument("--ias-dp54-rho-increase-rel-tol", type=float, default=DEFAULTS["ias_dp54_rho_increase_rel_tol"])
    p.add_argument("--ias-dp54-domain-bisection-steps", type=int, default=DEFAULTS["ias_dp54_domain_bisection_steps"])
    p.add_argument("--ias-dp54-domain-bisection-tol", type=float, default=DEFAULTS["ias_dp54_domain_bisection_tol"])
    p.add_argument("--ias-dp54-require-domain-coverage", action=argparse.BooleanOptionalAction, default=DEFAULTS["ias_dp54_require_domain_coverage"])
    p.add_argument("--ias-dp54-require-rho-monotonicity", action=argparse.BooleanOptionalAction, default=DEFAULTS["ias_dp54_require_rho_monotonicity"])
    p.add_argument("--ias-dp54-forensic-log-every", type=int, default=DEFAULTS["ias_dp54_forensic_log_every"])
    p.add_argument("--ias-dp54-record-trajectory", action=argparse.BooleanOptionalAction, default=DEFAULTS["ias_dp54_record_trajectory"])
    p.add_argument("--ias-dp54-record-step-diagnostics", action=argparse.BooleanOptionalAction, default=DEFAULTS["ias_dp54_record_step_diagnostics"])
    p.add_argument("--ias-dp54-step-diagnostic-stride", type=int, default=DEFAULTS["ias_dp54_step_diagnostic_stride"])
    p.add_argument("--ias-dp54-emit-path-summary", action=argparse.BooleanOptionalAction, default=DEFAULTS["ias_dp54_emit_path_summary"])
    p.add_argument("--ias-dp54-emit-step-summary", action=argparse.BooleanOptionalAction, default=DEFAULTS["ias_dp54_emit_step_summary"])
    p.add_argument("--ias-dp54-reference-probe-enabled", action=argparse.BooleanOptionalAction, default=DEFAULTS["ias_dp54_reference_probe_enabled"])
    p.add_argument("--ias-dp54-reference-probe-paths", type=int, default=DEFAULTS["ias_dp54_reference_probe_paths"])
    p.add_argument("--ias-dp54-reference-probe-rtol", type=float, default=DEFAULTS["ias_dp54_reference_probe_rtol"])
    p.add_argument("--ias-dp54-reference-probe-atol", type=float, default=DEFAULTS["ias_dp54_reference_probe_atol"])
    p.add_argument("--ias-dp54-reference-probe-max-step", type=float, default=DEFAULTS["ias_dp54_reference_probe_max_step"])
    p.add_argument("--ias-dp54-reference-probe-endpoint-tol", type=float, default=DEFAULTS["ias_dp54_reference_probe_endpoint_tol"])
    p.add_argument("--ias-dp54-reference-probe-arc-tol", type=float, default=DEFAULTS["ias_dp54_reference_probe_arc_tol"])
    p.add_argument("--ias-dp54-controller-use-component-scale", action=argparse.BooleanOptionalAction, default=DEFAULTS["ias_dp54_controller_use_component_scale"])
    p.add_argument("--ias-dp54-reject-at-hmin", action=argparse.BooleanOptionalAction, default=DEFAULTS["ias_dp54_reject_at_hmin"])
    p.add_argument("--ias-dp54-path-failure-repeat-abort", action=argparse.BooleanOptionalAction, default=DEFAULTS["ias_dp54_path_failure_repeat_abort"])
    p.add_argument("--ias-dp54-path-failure-repeat-levels", type=int, default=DEFAULTS["ias_dp54_path_failure_repeat_levels"])

    p.add_argument("--qtaim-ias-final-certificate-progress-batches", dest="qtaim_ias_final_certificate_progress_batches", type=int, default=DEFAULTS["qtaim_ias_final_certificate_progress_batches"],
                   help="Force terminal progress refresh every N completed IAS final-certification batches.")
    p.add_argument("--qtaim-ias-final-certificate-heartbeat-seconds", dest="qtaim_ias_final_certificate_heartbeat_seconds", type=float, default=DEFAULTS["qtaim_ias_final_certificate_heartbeat_seconds"],
                   help="Persistent heartbeat interval for IAS final basin-side certification.")
    p.add_argument("--qtaim-ias-final-certificate-parallel", dest="qtaim_ias_final_certificate_parallel", action="store_true", default=DEFAULTS["qtaim_ias_final_certificate_parallel"], help="Enable process-parallel final IAS basin-side certification when resources permit")
    p.add_argument("--qtaim-ias-final-certificate-parallel-min-samples", type=int, default=DEFAULTS["qtaim_ias_final_certificate_parallel_min_samples"])
    p.add_argument("--qtaim-ias-final-certificate-parallel-min-batches", type=int, default=DEFAULTS["qtaim_ias_final_certificate_parallel_min_batches"])
    p.add_argument("--no-qtaim-ias-final-certificate-parallel", dest="qtaim_ias_final_certificate_parallel", action="store_false", help="Disable process-parallel final IAS basin-side certification and use the serial path.")
    p.add_argument("--qtaim-convergence-record-observed-order", action="store_true", default=DEFAULTS["qtaim_convergence_record_observed_order"])
    return p
