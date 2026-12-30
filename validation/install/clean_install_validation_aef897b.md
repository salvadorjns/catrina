# CATRINA clean-install validation (build aef897b; delivered build 81b0f96)

Installer `CATRINA_v1.0_desktop.sh` (build aef897b) run in an empty home (HOME=/tmp/cleanhome7), then
`catrina-validate` (every atlas test file in the installed copy), `catrina-engine --self-test` and
`catrina-atlas --verify`. Build 81b0f96 differs from aef897b in src/ only by atlas wording (5 lines of
src/catrina/atlas.py) and in the manual.

- atlas verification: 254 entries, 0 problems
- self-test: QTAIM STARTUP CONTRACT SUITE (FULL_FORENSIC): 59/59 PASS; failures=0
- test suite of the development tree (same code): 855 passed, 30 skipped, 1 failed (test_examples, which
  imported examples.py before the new worked examples were added; it passes when run again)

## Summary

| verdict | entries |
|---|---|
| partly reproduced | 54 |
| reproduced | 148 |
| absent | 51 |
| not reproduced | 1 |

## Libraries that differ from the tested set (constraints/tested-versions.txt)

- imageio-ffmpeg: tested 0.6.0, installed 0.7.0
- jax: tested 0.12.1, installed 0.12.2
- jaxlib: tested 0.12.1, installed 0.12.2
- numpy: tested 2.5.3, installed 2.5.5
- pillow: tested 13.0.0.post1, installed 13.0.0
- pyyaml: tested 6.0.3, installed 6.0.5
- threadpoolctl: tested 3.7.0, installed 3.8.0
- vtk: tested 9.7.2, installed 9.7.3


The one "not reproduced" entry is MPI SCF: its tests are skipped because mpi4pyscf (GPL) is fetched by the user
and was not fetched in the empty home.

## Smoke run of the atlas commands: partial

The worker process was restarted during the smoke run; it was restarted from the beginning and stopped after
31 commands (one timeout at 600 s: QD-NEVPT2 on a test molecule, which takes about 5 minutes on its own
and longer while the test suite runs in parallel).

```
  ran                          1.5 s  catrina-scf mol.xyz --method rhf --basis def2-svp
  ran                          1.8 s  catrina-scf mol.xyz --method uhf --basis def2-svp
  ran                          0.9 s  catrina-methods rohf mol.xyz --multiplicity 3
  ran                          1.0 s  catrina-scf mol.xyz --method ghf --basis def2-svp
  ran                         10.0 s  catrina-scf mol.xyz --method dhf --basis dyall-v2z
  ran                          1.7 s  catrina-scf mol.xyz --method rks --xc pbe0 --basis def2-svp
  ran                         26.8 s  catrina-scf mol.xyz --method dks --xc pbe0 --basis dyall-v2z
  ran                          1.1 s  catrina-methods roks mol.xyz --multiplicity 3 --xc pbe0
  ran                          1.5 s  catrina-scf mol.xyz --method rks --xc wb97x
  ran                          1.4 s  catrina-scf mol.xyz --method rks --xc b2plyp --basis def2-svp
  ran                          1.4 s  catrina-scf mol.xyz --method rks --xc pbe0 --dispersion d3bj
  ran                          1.8 s  catrina-scf mol.xyz --method uks --xc pbe0
  ran                          0.8 s  catrina-methods xps mol.xyz --atom 1
  ran                          0.8 s  catrina-scf mol.xyz --method rhf --guess sap
  ran                          1.0 s  catrina-scf mol.xyz --method rhf --eri cd
  ran                         25.7 s  catrina-scf mol.xyz --method dks --xc pbe --basis dyall-v2z
  ran                          1.3 s  catrina-scf mol.xyz --method rhf --basis cc-pvdz --correlation mp2
  ran                          1.0 s  catrina-scf mol.xyz --method rhf --basis cc-pvdz --correlation scs-mp2
  ran                          3.2 s  catrina-scf mol.xyz --method rhf --basis cc-pvdz --correlation mp3
  ran                          4.0 s  catrina-scf mol.xyz --method rhf --basis cc-pvdz --correlation mp4
  ran                          0.8 s  catrina-methods romp2 mol.xyz --multiplicity 2
  ran                          9.7 s  catrina-scf mol.xyz --method rhf --basis cc-pvdz-f12 --frozen-core auto --correlation mp2-
  ran                        170.3 s  catrina-scf mol.xyz --method rhf --basis cc-pvdz --correlation caspt2 --cas 2,2
  ran                          1.5 s  catrina-scf mol.xyz --method rhf --basis cc-pvdz --correlation nevpt2 --cas 2,2
  ran                        347.7 s  catrina-scf mol.xyz --method rhf --basis cc-pvdz --point-nucleus --correlation xms-caspt2 
  timeout (600 s)            600.1 s  catrina-scf mol.xyz --method rhf --basis cc-pvdz --point-nucleus --correlation qd-nevpt2 -
  ran                          2.8 s  catrina-scf mol.xyz --method rhf --basis def2-svp --excited 5 --tda
  ran                         17.1 s  catrina-scf mol.xyz --method rhf --basis cc-pvdz --correlation cisd+q
  ran                          0.7 s  catrina-methods ci mol.xyz --basis sto-3g --ci-level cisdtq --frozen-core
  ran                         12.4 s  catrina-scf mol.xyz --method rhf --basis 6-31g --correlation fci
  ran                        294.9 s  catrina-scf mol.xyz --method rhf --basis 6-31g --correlation hci
```
