# Validation of CATRINA 1.0

Three layers of evidence, kept apart on purpose:

1. **Unit and contract tests** — `python -m pytest tests` (add `--run-slow` for the long ones). Each test
   states its oracle; the evidence level and the independence of every oracle are listed in
   `docs/frontier/EVIDENCE_LEVELS.md` (E1 identity/contract, E2 cross-implementation, E3 independent
   physical reference: analytic, radial Dirac, published table or experiment).
2. **Engine self-test** — `catrina-engine --self-test` (59 internal contracts of the QTAIM engine and of
   CATRINA's own SCF and CCSD).
3. **Reproducible benchmark bundles** — `validation/bundles/<name>/`, made with `tools/benchmark_bundle.py`.
   Every bundle carries everything needed to repeat it from scratch:

   | path | content |
   |---|---|
   | `input/run.py` | the calculation script (the exact commands; reads nothing outside the bundle) |
   | `run/run.out` | the complete output of the run |
   | `oracle/oracle.json` | reference values, their source and the independence note |
   | `results/results.json` | CATRINA's values |
   | `manifest.json` | comparisons with absolute tolerances and units, PASS/FAIL, wall time |
   | `environment.lock` | Python, platform, CPU, versions of every package |
   | `source_hashes.json` | SHA-256 of every CATRINA source file used |
   | `checksums.sha256` | SHA-256 of every file of the bundle |

   `python tools/benchmark_bundle.py run <name>` repeats a bundle; `python tools/benchmark_bundle.py verify
   <name>` checks its checksums and whether the current source tree is the one that produced it.

The ORCA-based validation suite of the predecessor program (qtaim_soc v118) is documented separately in
`HISTORICAL_v118_ORCA_VALIDATION.md`; its scripts remain in this folder for traceability.
