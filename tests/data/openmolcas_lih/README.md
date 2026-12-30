OpenMolcas 23.10 (LGPL-2.1, Debian/Ubuntu package `openmolcas`) reference for MS-/XMS-CASPT2 on SA-CASSCF orbitals.

    pymolcas lih_MULTistate.input  > lih_MULTistate.log     # MS-CASPT2 (state-specific Fock)
    pymolcas lih_XMULtistate.input > lih_XMULtistate.log    # XMS-CASPT2 (state-averaged Fock)

The *.summary files are the lines starting with `::` of the two logs (the energies Molcas prints for checking).
Same molecule in CATRINA: `catrina-scf lih.xyz --basis cc-pvdz --point-nucleus --correlation ms-caspt2 --cas 2,2
--corr-roots 2 --pt2-orbitals sa-casscf` (tests/unit/test_ms_caspt2.py).
