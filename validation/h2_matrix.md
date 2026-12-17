# CATRINA test matrix on h2.gbw

70/70 cases pass.

| case | program | status | time (s) | message |
|---|---|---|---|---|
| scf-energy | catrina-scf | PASS | 1.8 |  |
| scf-smiles | catrina-scf | PASS | 3.4 |  |
| scf-open-shell | catrina-scf | PASS | 1.1 |  |
| rel-scalar | catrina-scf | PASS | 1.2 |  |
| rel-so | catrina-scf | PASS | 3.5 |  |
| rel-nucleus | catrina-scf | PASS | 13.2 |  |
| dirac-scf | catrina-scf | PASS | 1.0 |  |
| dirac-gtensor | catrina-scf | PASS | 1.1 |  |
| dirac-hyperfine | catrina-scf | PASS | 2.2 |  |
| geom-opt | catrina-scf | PASS | 78.8 |  |
| geom-freq | catrina-scf | PASS | 309.5 |  |
| geom-analysis | catrina-geom | PASS | 0.4 |  |
| geom-raman | catrina-scf | PASS | 27.9 |  |
| spectra-uvvis | catrina-scf | PASS | 3.3 |  |
| props-pol | catrina-scf | PASS | 5.8 |  |
| props-efg | catrina-scf | PASS | 1.5 |  |
| props-nmr | catrina-scf | PASS | 1.6 |  |
| props-pauli | catrina-scf | PASS | 1.5 |  |
| props-field | catrina-scf | PASS | 1.2 |  |
| analysis-fukui | catrina-scf | PASS | 10.5 |  |
| analysis-ibo | catrina-scf | PASS | 2.2 |  |
| analysis-arom | catrina-scf | PASS | 1.5 |  |
| analysis-elf | catrina-scf | PASS | 61.6 |  |
| iqa-scf | catrina-scf | PASS | 18.5 |  |
| iqa-correlated | catrina-scf | PASS | 26.9 |  |
| env-pcm | catrina-scf | PASS | 2.2 |  |
| env-charges | catrina-scf | PASS | 1.4 |  |
| env-fde | catrina-scf | PASS | 9.3 |  |
| md-bomd | catrina-scf | PASS | 74.6 |  |
| tool-plot | catrina-plot | PASS | 0.5 |  |
| tool-cube | catrina-view | PASS | 1.5 |  |
| tool-mode | catrina-view | PASS | 7.4 |  |
| tool-campaign | catrina-campaign | PASS | 2.1 |  |
| tool-inspect | catrina-convert | PASS | 0.4 |  |
| e-base | catrina-engine | PASS | 21.3 | [2026-12-10 20:55:15][SYSTEM] Density products computed on: cpu (CuPy not installed (ModuleNotFoundError); CPU only; 0 of 18374 products on the GPU) |
| e-int-proaim | catrina-engine | PASS | 20.7 | [2026-12-10 21:06:54][SYSTEM] Density products computed on: cpu (CuPy not installed (ModuleNotFoundError); CPU only; 0 of 18374 products on the GPU) |
| e-int-promega1 | catrina-engine | PASS | 21.3 | [2026-12-10 21:07:15][SYSTEM] Density products computed on: cpu (CuPy not installed (ModuleNotFoundError); CPU only; 0 of 46538 products on the GPU) |
| e-int-promega5 | catrina-engine | PASS | 28.1 | [2026-12-10 21:07:43][SYSTEM] Density products computed on: cpu (CuPy not installed (ModuleNotFoundError); CPU only; 0 of 79116 products on the GPU) |
| e-int-grid | catrina-engine | PASS | 171.9 | [2026-12-10 21:10:35][SYSTEM] Density products computed on: cpu (CuPy not installed (ModuleNotFoundError); CPU only; 0 of 1369558 products on the GPU) |
| e-dhf-coulomb | catrina-engine | PASS | 20.8 | [2026-12-10 21:10:56][SYSTEM] Density products computed on: cpu (CuPy not installed (ModuleNotFoundError); CPU only; 0 of 18364 products on the GPU) |
| e-dhf-gaunt | catrina-engine | PASS | 20.5 | [2026-12-10 21:11:16][SYSTEM] Density products computed on: cpu (CuPy not installed (ModuleNotFoundError); CPU only; 0 of 18374 products on the GPU) |
| e-scf-states | catrina-engine | PASS | 385.2 | [2026-12-10 21:17:40][SYSTEM] Density products computed on: cpu (CuPy not installed (ModuleNotFoundError); CPU only; 0 of 18374 products on the GPU) |
| e-x2c-amf | catrina-engine | PASS | 21.5 | [2026-12-10 21:18:03][SYSTEM] Density products computed on: cpu (CuPy not installed (ModuleNotFoundError); CPU only; 0 of 18374 products on the GPU) |
| e-maps | catrina-engine | PASS | 22.6 | [2026-12-10 21:18:26][SYSTEM] Density products computed on: cpu (CuPy not installed (ModuleNotFoundError); CPU only; 0 of 18596 products on the GPU) |
| e-wfn-export | catrina-engine | PASS | 21.2 | [2026-12-10 21:18:48][SYSTEM] Density products computed on: cpu (CuPy not installed (ModuleNotFoundError); CPU only; 0 of 18374 products on the GPU) |
| e-posthf-gmp2 | catrina-engine | PASS | 66.5 | [2026-12-10 21:19:54][SYSTEM] Density products computed on: cpu (CuPy not installed (ModuleNotFoundError); CPU only; 0 of 18374 products on the GPU) |
| e-posthf-gcisd | catrina-engine | PASS | 66.4 | [2026-12-10 21:21:01][SYSTEM] Density products computed on: cpu (CuPy not installed (ModuleNotFoundError); CPU only; 0 of 18374 products on the GPU) |
| e-posthf-gccsd | catrina-engine | PASS | 79.2 | [2026-12-10 21:22:20][SYSTEM] Density products computed on: cpu (CuPy not installed (ModuleNotFoundError); CPU only; 0 of 18374 products on the GPU) |
| e-posthf-gccsd_t | catrina-engine | PASS | 68.0 | [2026-12-10 21:23:28][SYSTEM] Density products computed on: cpu (CuPy not installed (ModuleNotFoundError); CPU only; 0 of 18374 products on the GPU) |
| e-posthf-cis | catrina-engine | PASS | 67.9 | [2026-12-10 21:24:36][SYSTEM] Density products computed on: cpu (CuPy not installed (ModuleNotFoundError); CPU only; 0 of 18374 products on the GPU) |
| e-posthf-cisd_ci | catrina-engine | PASS | 69.1 | [2026-12-10 21:25:45][SYSTEM] Density products computed on: cpu (CuPy not installed (ModuleNotFoundError); CPU only; 0 of 18374 products on the GPU) |
| e-posthf-casci | catrina-engine | PASS | 69.7 | [2026-12-10 21:26:54][SYSTEM] Density products computed on: cpu (CuPy not installed (ModuleNotFoundError); CPU only; 0 of 18374 products on the GPU) |
| e-posthf-casscf | catrina-engine | PASS | 71.5 | [2026-12-10 21:28:06][SYSTEM] Density products computed on: cpu (CuPy not installed (ModuleNotFoundError); CPU only; 0 of 18374 products on the GPU) |
| e-posthf-mrcisd | catrina-engine | PASS | 66.0 | [2026-12-10 21:29:12][SYSTEM] Density products computed on: cpu (CuPy not installed (ModuleNotFoundError); CPU only; 0 of 18374 products on the GPU) |
| e-posthf-fci | catrina-engine | PASS | 61.9 | [2026-12-10 21:30:14][SYSTEM] Density products computed on: cpu (CuPy not installed (ModuleNotFoundError); CPU only; 0 of 18374 products on the GPU) |
| e-posthf-dmrg | catrina-engine | PASS | 67.4 | [2026-12-10 21:31:21][SYSTEM] Density products computed on: cpu (CuPy not installed (ModuleNotFoundError); CPU only; 0 of 18374 products on the GPU) |
| e-posthf-mmf2c | catrina-engine | PASS | 73.0 | [2026-12-10 21:32:34][SYSTEM] Density products computed on: cpu (CuPy not installed (ModuleNotFoundError); CPU only; 0 of 18374 products on the GPU) |
| e-posthf-sharing | catrina-engine | PASS | 63.1 | [2026-12-10 21:33:38][SYSTEM] Density products computed on: cpu (CuPy not installed (ModuleNotFoundError); CPU only; 0 of 18374 products on the GPU) |
| e-posthf-roots | catrina-engine | PASS | 162.3 | [2026-12-10 21:36:20][SYSTEM] Density products computed on: cpu (CuPy not installed (ModuleNotFoundError); CPU only; 0 of 18374 products on the GPU) |
| e-user-command | catrina-engine | PASS | 455.1 | [2026-12-10 21:43:53][SYSTEM] Density products computed on: cpu (CuPy not installed (ModuleNotFoundError); CPU only; 0 of 18536 products on the GPU) |
| e-selftest | catrina-engine | PASS | 52.3 |  |
| e-dialog-qtaim-states | catrina-engine | PASS | 107.5 | [2026-12-10 21:46:35][SYSTEM] Density products computed on: cpu (CuPy not installed (ModuleNotFoundError); CPU only; 0 of 18552 products on the GPU) |
| e-dialog-qtaim-correlated | catrina-engine | PASS | 68.3 | [2026-12-10 21:47:43][SYSTEM] Density products computed on: cpu (CuPy not installed (ModuleNotFoundError); CPU only; 0 of 18552 products on the GPU) |
| e-dialog-qtaim-maps | catrina-engine | PASS | 21.3 | [2026-12-10 21:48:05][SYSTEM] Density products computed on: cpu (CuPy not installed (ModuleNotFoundError); CPU only; 0 of 18596 products on the GPU) |
| aim-qb | catrina-qb | PASS | 19.0 | [2026-12-10 21:48:24][SYSTEM] Density products computed on: cpu (CuPy not installed (ModuleNotFoundError); CPU only; 0 of 18374 products on the GPU) |
| aim-sum | catrina-sum | PASS | 0.1 |  |
| aim-ext | catrina-ext | PASS | 0.1 |  |
| aim-int | catrina-int | PASS | 0.1 |  |
| aim-util-gbw | catrina-util | PASS | 0.1 |  |
| aim-util-convert | catrina-util | PASS | 0.4 |  |
