# Evidence levels of CATRINA's tests

Levels (as in the independent audit, revision 2):

* **E1** contract/unit: an identity, invariant, sum rule or analytic special case of CATRINA's own formulas.
* **E2** cross-implementation: comparison with another implementation (PySCF, PySCF-properties, another
  CATRINA algorithm) of the same quantity.
* **E3** independent physical reference: analytic solution, radial Dirac/ZORA equation solved on a grid,
  published table, experiment.
* **E4** domain validation: a representative series of elements, states, bases and geometries with
  convergence and an uncertainty budget. **No CATRINA family is at E4 yet.**

What the oracle shares with CATRINA matters: an E2 comparison with PySCF checks CATRINA's formulation,
algebra and assembly, but an error common to both in libcint integrals, Libxc functionals, the basis
definition, the DFT grid or the nuclear model would not be detected. The column *shared* lists those
components; "—" means the reference shares none of them.

| Test file | What is checked | Oracle | Level | Shared with the oracle |
|---|---|---|---|---|
| `test_scf_native.py` | own RHF/UHF/GHF/RKS/UKS/GKS, X2C, DHF energies | PySCF | E2 | libcint, Libxc, basis, grid |
| `test_electronic_state.py` | common 4c layout, traces, compatibility registry | identities | E1 | — |
| `test_hamiltonians.py` | DKH order pattern; Gaunt/Breit DHF/DKS; isotopes; Uehling Z = 50/80/92 | radial Dirac (DKH); PySCF (Gaunt/Breit); Yerokhin–Shabaev table (Uehling) | E3 / E2 / E3 | basis (DKH: none for the radial reference) |
| `test_zora_pauli.py` | ZORA in a basis vs radial ZORA (Hg⁷⁹⁺); Pauli first order; SNSO | own radial ZORA solver; analytic | E3 | — |
| `test_nuclear.py`, `test_superheavy_dirac.py` | Fermi/Gaussian nuclei, superheavy 1s energies | radial Dirac equation on a grid | E3 | nuclear model definition |
| `test_cholesky_4c.py`, `test_integral_store.py`, `test_ccsd_factorized.py` | Cholesky/DF vs exact, HDF5 store, factorized CCSD | exact integrals (same code path otherwise) | E1/E2 | libcint |
| `test_ccsd.py` | own CCSD, Λ, RDMs, (T), EOM-EE energies | PySCF; FCI for two electrons | E2 (E3-like for 2e) | libcint, basis |
| `test_cc_general.py` | general-order CC: CCSD, CCSDT (3 e⁻), complete level | PySCF CCSD, PySCF FCI | E2 | libcint, basis |
| `test_eom_properties.py` | EOM-CCSD left vectors, transition moments | PySCF FCI (H₂: EOM-CCSD exact) | E2 | libcint, basis |
| `test_eom_ip_ea.py` | IP/EA-EOM-CCSD | PySCF EOM-IP/EA | E2 | libcint, basis |
| `test_mcscf2c.py` | CASSCF/RASSCF, RAS-CI, SC-NEVPT2 | PySCF CASSCF, projected PySCF FCI matrix, PySCF NEVPT2; finite differences | E2 / E1 | libcint, basis |
| `test_caspt2.py` | IC-CASPT2 | PySCF 2.15 `mrpt.caspt2` | E2 | libcint, basis |
| `test_selected_ci.py` | HCI + EN-PT2 → FCI | PySCF FCI | E2 | libcint, basis |
| `test_correlated_properties.py` | relaxed CCSD dipole (finite field, Z-vector) | PySCF RCCSD finite field (Richardson) | E2 | libcint, basis |
| `test_properties.py` | finite-field dipole, polarizability, EFG, Raman, QM/MM | analytic dipole (E1); PySCF response, `pyscf.prop.efg`, `pyscf.qmmm` | E1/E2 | libcint, basis |
| `test_nmr.py` | GIAO shielding, GIAO xc term, translation invariance | pyscf-properties; invariance | E2/E1 | libcint, Libxc, basis, grid |
| `test_epr.py` | 4c g tensor | exact Dirac g factors of H-like ions (analytic); Li experiment | E3 | — (basis only) |
| `test_hyperfine.py` | 4c hyperfine A tensor | exact Dirac hyperfine of H-like 1s (analytic) | E3 | — (basis only) |
| `test_tddft.py`, `test_response.py` | TDHF/TDDFT (RPA/TDA), matrix-free open-shell/generalized response | PySCF TDSCF | E2 | libcint, Libxc, grid |
| `test_picture_change.py` | ZORA/DKH/X2C picture-changed densities and transition dipoles | Dirac solution in the same basis; 4c expectation values | E3 | basis |
| `test_density_descriptors.py`, `test_elf_topology.py` | LOL, RDG, IRI, IGMH, Fukui, ESP; ELF basins | PySCF numint; literature ranges (ELF) | E2/E3 (ranges) | libcint, grid |
| `test_chemical_indices.py`, `test_orbital_analysis.py` | sharing/aromaticity indices, source function, stress tensor; IAO/IBO | textbook formulas, sum rules, Poisson; PySCF `lo` | E1/E2 | libcint, grid |
| `test_solvation.py` | PCM models | `pyscf.solvent.pcm` | E2 | libcint, surface parameters (Bondi radii, ξ constants) |
| `test_embedding.py` | FDE potential (LDA/GGA), electrostatics, kinetic functionals; freeze-and-thaw water dimer | finite differences; supermolecular integrals; analytic TF; counterpoise-corrected supermolecular PBE (own SCF) | E1 / E2 | libcint, Libxc, grid |
| `test_recoil.py` | normal/specific mass shift | reduced-mass shift (analytic); He ⟨p₁·p₂⟩ (published exact value) | E3 | basis |
| `test_dynamics.py` | BOMD; Bussi and Berendsen thermostats | PySCF NVE; exact canonical moments of a harmonic model (Gamma-distributed K, equipartition) | E2 / E3 | libcint, basis (none for the model) |
| `test_molecule.py`, `test_basis_registry.py` | readers, SMILES, BSE | files/RDKit/BSE | E1 | — |
| `test_native.py` | end-to-end native QTAIM | internal QC certificates | E1 | — |
| `test_viewer_vtk.py`, `test_plot_studio.py` | isosurface geometry (orthogonal and sheared grids), figures, provenance metadata | analytic sphere; broadening area; SHA-256 of inputs | E1/E3 | VTK |
| `test_campaign.py`, `test_offline_install.py` | workflows, Slurm/PBS scripts (fake scheduler), installation | behaviour | E1 | — |
| `tools/clean_install_check.py` | wheelhouse → empty venv (no site packages, network blocked) → import, self-test, H2 RHF energy, GUI import → uninstall | PySCF H2 energy | E1 | — |

Benchmark bundles (`validation/bundles/*/oracle/oracle.json`) state the same information for each
calculation in the field `independence`.
