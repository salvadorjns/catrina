> **Historical document (qtaim_soc v118).** This is the validation protocol of the ORCA-based predecessor
> (ORCA -> optional AIMAll -> qtaim_soc). It is kept for traceability of the results obtained then; it is
> not the validation of CATRINA 1.0 (see `README.md`). The scripts it names are `validation/suite.py`,
> `make_inputs.py`, `check_suite.py`, `report_to_tex.py`, `make_synthetic_export.py` (this folder) and the
> independent QTAIM references in the repository's top-level `tools/` folder (`tools/qtaim_reference_*.py`).

# qtaim_soc validation suite (v118)

Twenty-three molecules plus three variant runs that test every part of the program:
exact references (H2), ionic and polar bonds (LiH, HF, CO), symmetry equivalence
(H2O, NH3, CH4, N2, C2H4, C6H6), ring and cage critical points (C6H6, C4H4),
heavy elements and spin-orbit coupling (HBr, HI, AuH), an open-shell metal cluster
(Al3), rotation invariance (H2O, C2H4 rotated) and the Breit term (HI, DC vs DCB).
v118 adds multicentre and cage topologies (B2H6 3c-2e bridges, bicyclo[1.1.1]pentane, cubane),
a hydrogen bond (water dimer, dashed bond path), a non-nuclear attractor (Li2) and three
production targets for the cluster (Au4, UF6, Hf(C5H5)2; hours to days of 4c DCB each).

| file | purpose |
|---|---|
| `suite.py` | geometries, expected critical-point counts, symmetry groups, acceptance criteria |
| `make_inputs.py` | writes ORCA inputs and `run_suite.sh` (ORCA -> optional AIMAll -> qtaim_soc) |
| `check_suite.py` | evaluates criteria A-J, writes `validation_report.md` and `.json` |
| `report_to_tex.py` | turns the report into a LaTeX table |
| `make_synthetic_export.py` | orca_2json-like export from PySCF (tests without ORCA) |

```bash
python3 make_inputs.py --outdir suite --nprocs 16                    # x2c-TZVPall
python3 make_inputs.py --outdir suite --basis-file my_zora_tzvp.bas  # your ZORA TZVP basis
bash suite/run_suite.sh
python3 check_suite.py suite
```

Criteria: run completed with PASS_INTERNAL_QC; electron closure <= 5e-4 e (target 1e-4);
max |L(A)| <= 1e-3 au; expected CP counts and Poincare-Hopf = 1; symmetry-equivalent
charges within 2e-4 e; LI/DI sum rule within max(1e-5, 2 x closure); density provenance
certificate with non-zero SOC spin-flip ratio; rotation invariance (|dq| <= 2e-4 e,
|d rho_BCP| <= 1e-6 au); light molecules within 2e-3 e of AIMAll on the ORCA HF
wavefunction (when `<name>.sum` exists); Breit effect reported.

Light molecules take minutes; HBr, HI, AuH and Al3 take hours (4c DCB with heavy atoms, whose
contracted s, p and d shells the kinetic-balance test replaces by their primitives).
See section "Validation protocol" of the manual for the results obtained during development.

Independent references (top-level `tools/` folder, they share no code with qtaim_soc.py):
`qtaim_reference_promega.py` integrates every basin from Lebedev rays and gradient-path
labels (any molecule); `qtaim_reference_axisym.py` traces the exact interatomic surfaces of
a linear molecule as steepest-descent curves from its BCPs and integrates the basins with
adaptive 1D quadratures (Li2 NNA, HCN, Ne2, O2, AuH, HgH); `qtaim_reference_wedge_oh.py`
integrates the central atom of an octahedral molecule over the Oh-irreducible wedge in
coordinates aligned with its fin plane (SF6: N(S) = 11.65991 e; label-PROAIM with closure
completion 11.659978, IAS-first 11.660365).
