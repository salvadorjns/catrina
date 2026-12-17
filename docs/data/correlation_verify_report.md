# CATRINA benchmark matrix: lih-verify

Hamiltonians: nr, sfx2c1e, dkh1, dkh2, dkh3, dkh4, dkh5, zora, x2c1e, x2c1e-snso, zora-so, dc, dcg, dcb  
Methods: hf, mp2, scs-mp2, sos-mp2, mp2.5, mp3, mp4(dq), mp4(sdq), mp4, cisd, cisd+q, lccd, lccsd, cepa(1), cepa(3), acpf, aqcc, ccd, qcisd, qcisd(t), ccsd, ccsd(t), bccd, bccd(t), ccsdt, ccsdt(q), ccsdtq, fci, hci, casci, casscf, nevpt2, caspt2, mrcisd, dmrg  
Basis sets: sto-3g (contracted, decontracted)

Status: n/a 45, ok 890

## Not applicable

- scs-mp2 with x2c1e (ghf): spin-adapted solver: rhf/uhf references only
- sos-mp2 with x2c1e (ghf): spin-adapted solver: rhf/uhf references only
- bccd with x2c1e (ghf): spin-adapted solver: rhf/uhf references only
- bccd(t) with x2c1e (ghf): spin-adapted solver: rhf/uhf references only
- ccsdt with x2c1e (ghf): spin-adapted solver: rhf/uhf references only
- ccsdt(q) with x2c1e (ghf): spin-adapted solver: rhf/uhf references only
- ccsdtq with x2c1e (ghf): spin-adapted solver: rhf/uhf references only
- casscf with x2c1e (ghf): two-component CASSCF: use casci/nevpt2/caspt2 (CASCI orbitals), mrcisd, dmrg or dhf
- scs-mp2 with x2c1e-snso (ghf): spin-adapted solver: rhf/uhf references only
- sos-mp2 with x2c1e-snso (ghf): spin-adapted solver: rhf/uhf references only
- bccd with x2c1e-snso (ghf): spin-adapted solver: rhf/uhf references only
- bccd(t) with x2c1e-snso (ghf): spin-adapted solver: rhf/uhf references only
- ccsdt with x2c1e-snso (ghf): spin-adapted solver: rhf/uhf references only
- ccsdt(q) with x2c1e-snso (ghf): spin-adapted solver: rhf/uhf references only
- ccsdtq with x2c1e-snso (ghf): spin-adapted solver: rhf/uhf references only
- casscf with x2c1e-snso (ghf): two-component CASSCF: use casci/nevpt2/caspt2 (CASCI orbitals), mrcisd, dmrg or dhf
- scs-mp2 with zora-so (ghf): spin-adapted solver: rhf/uhf references only
- sos-mp2 with zora-so (ghf): spin-adapted solver: rhf/uhf references only
- bccd with zora-so (ghf): spin-adapted solver: rhf/uhf references only
- bccd(t) with zora-so (ghf): spin-adapted solver: rhf/uhf references only
- ccsdt with zora-so (ghf): spin-adapted solver: rhf/uhf references only
- ccsdt(q) with zora-so (ghf): spin-adapted solver: rhf/uhf references only
- ccsdtq with zora-so (ghf): spin-adapted solver: rhf/uhf references only
- casscf with zora-so (ghf): two-component CASSCF: use casci/nevpt2/caspt2 (CASCI orbitals), mrcisd, dmrg or dhf
- scs-mp2 with dc (dhf): spin-adapted solver: rhf/uhf references only
- sos-mp2 with dc (dhf): spin-adapted solver: rhf/uhf references only
- bccd with dc (dhf): spin-adapted solver: rhf/uhf references only
- bccd(t) with dc (dhf): spin-adapted solver: rhf/uhf references only
- ccsdt with dc (dhf): spin-adapted solver: rhf/uhf references only
- ccsdt(q) with dc (dhf): spin-adapted solver: rhf/uhf references only
- ccsdtq with dc (dhf): spin-adapted solver: rhf/uhf references only
- scs-mp2 with dcg (dhf): spin-adapted solver: rhf/uhf references only
- sos-mp2 with dcg (dhf): spin-adapted solver: rhf/uhf references only
- bccd with dcg (dhf): spin-adapted solver: rhf/uhf references only
- bccd(t) with dcg (dhf): spin-adapted solver: rhf/uhf references only
- ccsdt with dcg (dhf): spin-adapted solver: rhf/uhf references only
- ccsdt(q) with dcg (dhf): spin-adapted solver: rhf/uhf references only
- ccsdtq with dcg (dhf): spin-adapted solver: rhf/uhf references only
- scs-mp2 with dcb (dhf): spin-adapted solver: rhf/uhf references only
- sos-mp2 with dcb (dhf): spin-adapted solver: rhf/uhf references only
- bccd with dcb (dhf): spin-adapted solver: rhf/uhf references only
- bccd(t) with dcb (dhf): spin-adapted solver: rhf/uhf references only
- ccsdt with dcb (dhf): spin-adapted solver: rhf/uhf references only
- ccsdt(q) with dcb (dhf): spin-adapted solver: rhf/uhf references only
- ccsdtq with dcb (dhf): spin-adapted solver: rhf/uhf references only

## Energies

| Hamiltonian | basis | contraction | geometry | method | E (Eh) | E_corr (Eh) | I_ND | I_D |
|---|---|---|---|---|---|---|---|---|
| nr | sto-3g | contracted | lih-verify | hf | -7.8620082428 | 0.0000000000 | - | - |
| nr | sto-3g | contracted | lih-verify | mp2 | -7.8748768077 | -0.0128685648 | 0.01768 | 0.10533 |
| nr | sto-3g | contracted | lih-verify | scs-mp2 | -7.8774498001 | -0.0154415572 | - | - |
| nr | sto-3g | contracted | lih-verify | sos-mp2 | -7.8787362963 | -0.0167280534 | - | - |
| nr | sto-3g | contracted | lih-verify | mp2.5 | -7.8771529340 | -0.0151446912 | 0.01752 | 0.10495 |
| nr | sto-3g | contracted | lih-verify | mp3 | -7.8794290604 | -0.0174208176 | 0.01752 | 0.10495 |
| nr | sto-3g | contracted | lih-verify | mp4(dq) | -7.8810753510 | -0.0190671082 | 0.01752 | 0.10495 |
| nr | sto-3g | contracted | lih-verify | mp4(sdq) | -7.8811406256 | -0.0191323828 | 0.01752 | 0.10495 |
| nr | sto-3g | contracted | lih-verify | mp4 | -7.8811444396 | -0.0191361967 | 0.01752 | 0.10495 |
| nr | sto-3g | contracted | lih-verify | cisd | -7.8823811017 | -0.0203728589 | 0.04446 | 0.13534 |
| nr | sto-3g | contracted | lih-verify | cisd+q | -7.8829031706 | -0.0208949277 | 0.04723 | 0.15027 |
| nr | sto-3g | contracted | lih-verify | lccd | -7.8823806015 | -0.0203723587 | 0.04282 | 0.13325 |
| nr | sto-3g | contracted | lih-verify | lccsd | -7.8829478088 | -0.0209395660 | 0.05168 | 0.15650 |
| nr | sto-3g | contracted | lih-verify | cepa(1) | -7.8823865224 | -0.0203782796 | 0.04727 | 0.15033 |
| nr | sto-3g | contracted | lih-verify | cepa(3) | -7.8823849742 | -0.0203767313 | 0.04726 | 0.15032 |
| nr | sto-3g | contracted | lih-verify | acpf | -7.8826524890 | -0.0206442461 | 0.04925 | 0.15317 |
| nr | sto-3g | contracted | lih-verify | aqcc | -7.8824692124 | -0.0204609696 | 0.04787 | 0.15120 |
| nr | sto-3g | contracted | lih-verify | ccd | -7.8819479530 | -0.0199397102 | 0.04099 | 0.13139 |
| nr | sto-3g | contracted | lih-verify | qcisd | -7.8823841755 | -0.0203759327 | - | - |
| nr | sto-3g | contracted | lih-verify | qcisd(t) | -7.8823922271 | -0.0203839843 | - | - |
| nr | sto-3g | contracted | lih-verify | ccsd | -7.8823839243 | -0.0203756815 | 0.04447 | 0.13539 |
| nr | sto-3g | contracted | lih-verify | ccsd(t) | -7.8823923181 | -0.0203840752 | 0.04447 | 0.13539 |
| nr | sto-3g | contracted | lih-verify | bccd | -7.8823838147 | -0.0203755719 | - | - |
| nr | sto-3g | contracted | lih-verify | bccd(t) | -7.8823921866 | -0.0203839438 | - | - |
| nr | sto-3g | contracted | lih-verify | ccsdt | -7.8823942925 | -0.0203860497 | - | - |
| nr | sto-3g | contracted | lih-verify | ccsdt(q) | -7.8823944313 | -0.0203861885 | - | - |
| nr | sto-3g | contracted | lih-verify | ccsdtq | -7.8823944273 | -0.0203861844 | - | - |
| nr | sto-3g | contracted | lih-verify | fci | -7.8823944266 | -0.0203861837 | - | - |
| nr | sto-3g | contracted | lih-verify | hci | -7.8823944266 | -0.0203861837 | - | - |
| nr | sto-3g | contracted | lih-verify | casci | -7.8622701541 | -0.0002619112 | 0.00081 | 0.01934 |
| nr | sto-3g | contracted | lih-verify | casscf | -7.8811113934 | -0.0191031506 | 0.04272 | 0.10343 |
| nr | sto-3g | contracted | lih-verify | nevpt2 | -7.8818577842 | -0.0198495414 | 0.04272 | 0.10343 |
| nr | sto-3g | contracted | lih-verify | caspt2 | -7.8822040928 | -0.0201958500 | 0.04272 | 0.10343 |
| nr | sto-3g | contracted | lih-verify | mrcisd | -7.8823850706 | -0.0203768278 | 0.04449 | 0.13544 |
| nr | sto-3g | contracted | lih-verify | dmrg | -7.8622701541 | -0.0002619112 | 0.04272 | 0.10343 |
| nr | sto-3g | decontracted | lih-verify | hf | -7.8870829042 | 0.0000000000 | - | - |
| nr | sto-3g | decontracted | lih-verify | mp2 | -7.9172554682 | -0.0301725640 | 0.02128 | 0.18165 |
| nr | sto-3g | decontracted | lih-verify | scs-mp2 | -7.9229907143 | -0.0359078101 | - | - |
| nr | sto-3g | decontracted | lih-verify | sos-mp2 | -7.9258583374 | -0.0387754332 | - | - |
| nr | sto-3g | decontracted | lih-verify | mp2.5 | -7.9202669090 | -0.0331840048 | 0.02105 | 0.18080 |
| nr | sto-3g | decontracted | lih-verify | mp3 | -7.9232783497 | -0.0361954455 | 0.02105 | 0.18080 |
| nr | sto-3g | decontracted | lih-verify | mp4(dq) | -7.9249024498 | -0.0378195456 | 0.02105 | 0.18080 |
| nr | sto-3g | decontracted | lih-verify | mp4(sdq) | -7.9251180566 | -0.0380351524 | 0.02105 | 0.18080 |
| nr | sto-3g | decontracted | lih-verify | mp4 | -7.9251616730 | -0.0380787688 | 0.02105 | 0.18080 |
| nr | sto-3g | decontracted | lih-verify | cisd | -7.9260091467 | -0.0389262425 | 0.04637 | 0.21673 |
| nr | sto-3g | decontracted | lih-verify | cisd+q | -7.9270265970 | -0.0399436928 | 0.04872 | 0.22869 |
| nr | sto-3g | decontracted | lih-verify | lccd | -7.9261686070 | -0.0390857028 | 0.04564 | 0.21596 |
| nr | sto-3g | decontracted | lih-verify | lccsd | -7.9271674482 | -0.0400845440 | 0.05791 | 0.24146 |
| nr | sto-3g | decontracted | lih-verify | cepa(1) | -7.9265112635 | -0.0394283593 | 0.05226 | 0.23391 |
| nr | sto-3g | decontracted | lih-verify | cepa(3) | -7.9264859316 | -0.0394030274 | 0.05214 | 0.23372 |
| nr | sto-3g | decontracted | lih-verify | acpf | -7.9265487392 | -0.0394658350 | 0.05259 | 0.23436 |
| nr | sto-3g | decontracted | lih-verify | aqcc | -7.9261819065 | -0.0390990023 | 0.04990 | 0.23046 |
| nr | sto-3g | decontracted | lih-verify | ccd | -7.9256667479 | -0.0385838437 | 0.04342 | 0.21317 |
| nr | sto-3g | decontracted | lih-verify | qcisd | -7.9264728132 | -0.0393899090 | - | - |
| nr | sto-3g | decontracted | lih-verify | qcisd(t) | -7.9265531294 | -0.0394702252 | - | - |
| nr | sto-3g | decontracted | lih-verify | ccsd | -7.9264649647 | -0.0393820605 | 0.04901 | 0.21998 |
| nr | sto-3g | decontracted | lih-verify | ccsd(t) | -7.9265513392 | -0.0394684350 | 0.04901 | 0.21998 |
| nr | sto-3g | decontracted | lih-verify | bccd | -7.9264580842 | -0.0393751800 | - | - |
| nr | sto-3g | decontracted | lih-verify | bccd(t) | -7.9265498834 | -0.0394669792 | - | - |
| nr | sto-3g | decontracted | lih-verify | ccsdt | -7.9265712564 | -0.0394883522 | - | - |
| nr | sto-3g | decontracted | lih-verify | ccsdt(q) | -7.9265713878 | -0.0394884836 | - | - |
| nr | sto-3g | decontracted | lih-verify | ccsdtq | -7.9265713848 | -0.0394884806 | - | - |
| nr | sto-3g | decontracted | lih-verify | fci | -7.9265713694 | -0.0394884652 | - | - |
| nr | sto-3g | decontracted | lih-verify | hci | -7.9265711669 | -0.0394882627 | - | - |
| nr | sto-3g | decontracted | lih-verify | casci | -7.8872102709 | -0.0001273667 | 0.00040 | 0.01375 |
| nr | sto-3g | decontracted | lih-verify | casscf | -7.9036330947 | -0.0165501905 | 0.03976 | 0.10123 |
| nr | sto-3g | decontracted | lih-verify | nevpt2 | -7.9223869412 | -0.0353040370 | 0.03976 | 0.10123 |
| nr | sto-3g | decontracted | lih-verify | caspt2 | -7.9232332773 | -0.0361503731 | 0.03976 | 0.10123 |
| nr | sto-3g | decontracted | lih-verify | mrcisd | -7.9260752481 | -0.0389923439 | 0.04701 | 0.21795 |
| nr | sto-3g | decontracted | lih-verify | dmrg | -7.8872102709 | -0.0001273667 | 0.03976 | 0.10123 |
| sfx2c1e | sto-3g | contracted | lih-verify | hf | -7.8624338021 | 0.0000000000 | - | - |
| sfx2c1e | sto-3g | contracted | lih-verify | mp2 | -7.8753039111 | -0.0128701090 | 0.01768 | 0.10534 |
| sfx2c1e | sto-3g | contracted | lih-verify | scs-mp2 | -7.8778772103 | -0.0154434082 | - | - |
| sfx2c1e | sto-3g | contracted | lih-verify | sos-mp2 | -7.8791638599 | -0.0167300578 | - | - |
| sfx2c1e | sto-3g | contracted | lih-verify | mp2.5 | -7.8775804698 | -0.0151466678 | 0.01753 | 0.10495 |
| sfx2c1e | sto-3g | contracted | lih-verify | mp3 | -7.8798570285 | -0.0174232264 | 0.01753 | 0.10495 |
| sfx2c1e | sto-3g | contracted | lih-verify | mp4(dq) | -7.8815037359 | -0.0190699338 | 0.01753 | 0.10495 |
| sfx2c1e | sto-3g | contracted | lih-verify | mp4(sdq) | -7.8815690724 | -0.0191352704 | 0.01753 | 0.10495 |
| sfx2c1e | sto-3g | contracted | lih-verify | mp4 | -7.8815728858 | -0.0191390837 | 0.01753 | 0.10495 |
| sfx2c1e | sto-3g | contracted | lih-verify | cisd | -7.8828102197 | -0.0203764177 | 0.04448 | 0.13535 |
| sfx2c1e | sto-3g | contracted | lih-verify | cisd+q | -7.8833326047 | -0.0208988027 | 0.04725 | 0.15029 |
| sfx2c1e | sto-3g | contracted | lih-verify | lccd | -7.8828095194 | -0.0203757173 | 0.04283 | 0.13326 |
| sfx2c1e | sto-3g | contracted | lih-verify | lccsd | -7.8833772942 | -0.0209434922 | 0.05170 | 0.15652 |
| sfx2c1e | sto-3g | contracted | lih-verify | cepa(1) | -7.8828156390 | -0.0203818369 | 0.04728 | 0.15035 |
| sfx2c1e | sto-3g | contracted | lih-verify | cepa(3) | -7.8828140904 | -0.0203802884 | 0.04728 | 0.15034 |
| sfx2c1e | sto-3g | contracted | lih-verify | acpf | -7.8830817766 | -0.0206479745 | 0.04927 | 0.15319 |
| sfx2c1e | sto-3g | contracted | lih-verify | aqcc | -7.8828983843 | -0.0204645823 | 0.04789 | 0.15122 |
| sfx2c1e | sto-3g | contracted | lih-verify | ccd | -7.8823766585 | -0.0199428565 | 0.04100 | 0.13140 |
| sfx2c1e | sto-3g | contracted | lih-verify | qcisd | -7.8828132925 | -0.0203794905 | - | - |
| sfx2c1e | sto-3g | contracted | lih-verify | qcisd(t) | -7.8828213444 | -0.0203875423 | - | - |
| sfx2c1e | sto-3g | contracted | lih-verify | ccsd | -7.8828130410 | -0.0203792390 | 0.04449 | 0.13540 |
| sfx2c1e | sto-3g | contracted | lih-verify | ccsd(t) | -7.8828214354 | -0.0203876333 | 0.04449 | 0.13540 |
| sfx2c1e | sto-3g | contracted | lih-verify | bccd | -7.8828129314 | -0.0203791293 | - | - |
| sfx2c1e | sto-3g | contracted | lih-verify | bccd(t) | -7.8828213037 | -0.0203875016 | - | - |
| sfx2c1e | sto-3g | contracted | lih-verify | ccsdt | -7.8828234097 | -0.0203896076 | - | - |
| sfx2c1e | sto-3g | contracted | lih-verify | ccsdt(q) | -7.8828235484 | -0.0203897464 | - | - |
| sfx2c1e | sto-3g | contracted | lih-verify | ccsdtq | -7.8828235444 | -0.0203897423 | - | - |
| sfx2c1e | sto-3g | contracted | lih-verify | fci | -7.8828235437 | -0.0203897416 | - | - |
| sfx2c1e | sto-3g | contracted | lih-verify | hci | -7.8828235437 | -0.0203897416 | - | - |
| sfx2c1e | sto-3g | contracted | lih-verify | casci | -7.8626962006 | -0.0002623985 | 0.00081 | 0.01936 |
| sfx2c1e | sto-3g | contracted | lih-verify | casscf | -7.8815404275 | -0.0191066254 | 0.04274 | 0.10345 |
| sfx2c1e | sto-3g | contracted | lih-verify | nevpt2 | -7.8822868154 | -0.0198530134 | 0.04274 | 0.10345 |
| sfx2c1e | sto-3g | contracted | lih-verify | caspt2 | -7.8826331818 | -0.0201993797 | 0.04274 | 0.10345 |
| sfx2c1e | sto-3g | contracted | lih-verify | mrcisd | -7.8828141894 | -0.0203803873 | 0.04450 | 0.13545 |
| sfx2c1e | sto-3g | contracted | lih-verify | dmrg | -7.8626962006 | -0.0002623985 | 0.04274 | 0.10345 |
| sfx2c1e | sto-3g | decontracted | lih-verify | hf | -7.8875252694 | 0.0000000000 | - | - |
| sfx2c1e | sto-3g | decontracted | lih-verify | mp2 | -7.9177106116 | -0.0301853422 | 0.02128 | 0.18167 |
| sfx2c1e | sto-3g | decontracted | lih-verify | scs-mp2 | -7.9234484615 | -0.0359231921 | - | - |
| sfx2c1e | sto-3g | decontracted | lih-verify | sos-mp2 | -7.9263173865 | -0.0387921170 | - | - |
| sfx2c1e | sto-3g | decontracted | lih-verify | mp2.5 | -7.9207232498 | -0.0331979804 | 0.02106 | 0.18082 |
| sfx2c1e | sto-3g | decontracted | lih-verify | mp3 | -7.9237358881 | -0.0362106187 | 0.02106 | 0.18082 |
| sfx2c1e | sto-3g | decontracted | lih-verify | mp4(dq) | -7.9253605128 | -0.0378352434 | 0.02106 | 0.18082 |
| sfx2c1e | sto-3g | decontracted | lih-verify | mp4(sdq) | -7.9255762118 | -0.0380509424 | 0.02106 | 0.18082 |
| sfx2c1e | sto-3g | decontracted | lih-verify | mp4 | -7.9256198461 | -0.0380945766 | 0.02106 | 0.18082 |
| sfx2c1e | sto-3g | decontracted | lih-verify | cisd | -7.9264672839 | -0.0389420145 | 0.04637 | 0.21675 |
| sfx2c1e | sto-3g | decontracted | lih-verify | cisd+q | -7.9274853033 | -0.0399600339 | 0.04873 | 0.22871 |
| sfx2c1e | sto-3g | decontracted | lih-verify | lccd | -7.9266270711 | -0.0391018017 | 0.04565 | 0.21598 |
| sfx2c1e | sto-3g | decontracted | lih-verify | lccsd | -7.9276262852 | -0.0401010158 | 0.05792 | 0.24148 |
| sfx2c1e | sto-3g | decontracted | lih-verify | cepa(1) | -7.9269698396 | -0.0394445702 | 0.05227 | 0.23393 |
| sfx2c1e | sto-3g | decontracted | lih-verify | cepa(3) | -7.9269444926 | -0.0394192232 | 0.05215 | 0.23374 |
| sfx2c1e | sto-3g | decontracted | lih-verify | acpf | -7.9270071881 | -0.0394819187 | 0.05260 | 0.23438 |
| sfx2c1e | sto-3g | decontracted | lih-verify | aqcc | -7.9266401412 | -0.0391148718 | 0.04990 | 0.23048 |
| sfx2c1e | sto-3g | decontracted | lih-verify | ccd | -7.9261250129 | -0.0385997435 | 0.04343 | 0.21318 |
| sfx2c1e | sto-3g | decontracted | lih-verify | qcisd | -7.9269313569 | -0.0394060875 | - | - |
| sfx2c1e | sto-3g | decontracted | lih-verify | qcisd(t) | -7.9270117167 | -0.0394864473 | - | - |
| sfx2c1e | sto-3g | decontracted | lih-verify | ccsd | -7.9269235069 | -0.0393982375 | 0.04902 | 0.22000 |
| sfx2c1e | sto-3g | decontracted | lih-verify | ccsd(t) | -7.9270099262 | -0.0394846568 | 0.04902 | 0.22000 |
| sfx2c1e | sto-3g | decontracted | lih-verify | bccd | -7.9269166246 | -0.0393913552 | - | - |
| sfx2c1e | sto-3g | decontracted | lih-verify | bccd(t) | -7.9270084703 | -0.0394832009 | - | - |
| sfx2c1e | sto-3g | decontracted | lih-verify | ccsdt | -7.9270298410 | -0.0395045716 | - | - |
| sfx2c1e | sto-3g | decontracted | lih-verify | ccsdt(q) | -7.9270299731 | -0.0395047037 | - | - |
| sfx2c1e | sto-3g | decontracted | lih-verify | ccsdtq | -7.9270299698 | -0.0395047004 | - | - |
| sfx2c1e | sto-3g | decontracted | lih-verify | fci | -7.9270299692 | -0.0395046998 | - | - |
| sfx2c1e | sto-3g | decontracted | lih-verify | hci | -7.9270297762 | -0.0395045068 | - | - |
| sfx2c1e | sto-3g | decontracted | lih-verify | casci | -7.8876527382 | -0.0001274688 | 0.00040 | 0.01376 |
| sfx2c1e | sto-3g | decontracted | lih-verify | casscf | -7.9040777907 | -0.0165525213 | 0.03977 | 0.10124 |
| sfx2c1e | sto-3g | decontracted | lih-verify | nevpt2 | -7.9228430257 | -0.0353177563 | 0.03977 | 0.10124 |
| sfx2c1e | sto-3g | decontracted | lih-verify | caspt2 | -7.9236894204 | -0.0361641510 | 0.03977 | 0.10124 |
| sfx2c1e | sto-3g | decontracted | lih-verify | mrcisd | -7.9265334501 | -0.0390081807 | 0.04702 | 0.21797 |
| sfx2c1e | sto-3g | decontracted | lih-verify | dmrg | -7.8876527382 | -0.0001274688 | 0.03977 | 0.10124 |
| dkh1 | sto-3g | contracted | lih-verify | hf | -7.8624346947 | 0.0000000000 | - | - |
| dkh1 | sto-3g | contracted | lih-verify | mp2 | -7.8753048044 | -0.0128701097 | 0.01768 | 0.10534 |
| dkh1 | sto-3g | contracted | lih-verify | scs-mp2 | -7.8778781037 | -0.0154434090 | - | - |
| dkh1 | sto-3g | contracted | lih-verify | sos-mp2 | -7.8791647534 | -0.0167300587 | - | - |
| dkh1 | sto-3g | contracted | lih-verify | mp2.5 | -7.8775813633 | -0.0151466686 | 0.01753 | 0.10495 |
| dkh1 | sto-3g | contracted | lih-verify | mp3 | -7.8798579222 | -0.0174232274 | 0.01753 | 0.10495 |
| dkh1 | sto-3g | contracted | lih-verify | mp4(dq) | -7.8815046297 | -0.0190699349 | 0.01753 | 0.10495 |
| dkh1 | sto-3g | contracted | lih-verify | mp4(sdq) | -7.8815699663 | -0.0191352716 | 0.01753 | 0.10495 |
| dkh1 | sto-3g | contracted | lih-verify | mp4 | -7.8815737796 | -0.0191390849 | 0.01753 | 0.10495 |
| dkh1 | sto-3g | contracted | lih-verify | cisd | -7.8828111139 | -0.0203764192 | 0.04448 | 0.13535 |
| dkh1 | sto-3g | contracted | lih-verify | cisd+q | -7.8833334990 | -0.0208988043 | 0.04725 | 0.15029 |
| dkh1 | sto-3g | contracted | lih-verify | lccd | -7.8828104134 | -0.0203757186 | 0.04283 | 0.13326 |
| dkh1 | sto-3g | contracted | lih-verify | lccsd | -7.8833781885 | -0.0209434938 | 0.05170 | 0.15652 |
| dkh1 | sto-3g | contracted | lih-verify | cepa(1) | -7.8828165331 | -0.0203818384 | 0.04728 | 0.15035 |
| dkh1 | sto-3g | contracted | lih-verify | cepa(3) | -7.8828149846 | -0.0203802898 | 0.04728 | 0.15034 |
| dkh1 | sto-3g | contracted | lih-verify | acpf | -7.8830826708 | -0.0206479761 | 0.04927 | 0.15319 |
| dkh1 | sto-3g | contracted | lih-verify | aqcc | -7.8828992785 | -0.0204645837 | 0.04789 | 0.15122 |
| dkh1 | sto-3g | contracted | lih-verify | ccd | -7.8823775524 | -0.0199428577 | 0.04100 | 0.13140 |
| dkh1 | sto-3g | contracted | lih-verify | qcisd | -7.8828141866 | -0.0203794919 | - | - |
| dkh1 | sto-3g | contracted | lih-verify | qcisd(t) | -7.8828222385 | -0.0203875438 | - | - |
| dkh1 | sto-3g | contracted | lih-verify | ccsd | -7.8828139351 | -0.0203792404 | 0.04449 | 0.13540 |
| dkh1 | sto-3g | contracted | lih-verify | ccsd(t) | -7.8828223295 | -0.0203876348 | 0.04449 | 0.13540 |
| dkh1 | sto-3g | contracted | lih-verify | bccd | -7.8828138255 | -0.0203791308 | - | - |
| dkh1 | sto-3g | contracted | lih-verify | bccd(t) | -7.8828221978 | -0.0203875031 | - | - |
| dkh1 | sto-3g | contracted | lih-verify | ccsdt | -7.8828243028 | -0.0203896081 | - | - |
| dkh1 | sto-3g | contracted | lih-verify | ccsdt(q) | -7.8828244416 | -0.0203897469 | - | - |
| dkh1 | sto-3g | contracted | lih-verify | ccsdtq | -7.8828244376 | -0.0203897428 | - | - |
| dkh1 | sto-3g | contracted | lih-verify | fci | -7.8828244378 | -0.0203897431 | - | - |
| dkh1 | sto-3g | contracted | lih-verify | hci | -7.8828244378 | -0.0203897431 | - | - |
| dkh1 | sto-3g | contracted | lih-verify | casci | -7.8626970936 | -0.0002623989 | 0.00081 | 0.01936 |
| dkh1 | sto-3g | contracted | lih-verify | casscf | -7.8815413215 | -0.0191066268 | 0.04274 | 0.10345 |
| dkh1 | sto-3g | contracted | lih-verify | nevpt2 | -7.8822877094 | -0.0198530147 | 0.04274 | 0.10345 |
| dkh1 | sto-3g | contracted | lih-verify | caspt2 | -7.8826340759 | -0.0201993811 | 0.04274 | 0.10345 |
| dkh1 | sto-3g | contracted | lih-verify | mrcisd | -7.8828150835 | -0.0203803888 | 0.04450 | 0.13545 |
| dkh1 | sto-3g | contracted | lih-verify | dmrg | -7.8626970936 | -0.0002623989 | 0.04274 | 0.10345 |
| dkh1 | sto-3g | decontracted | lih-verify | hf | -7.8875261637 | 0.0000000000 | - | - |
| dkh1 | sto-3g | decontracted | lih-verify | mp2 | -7.9177115077 | -0.0301853439 | 0.02128 | 0.18167 |
| dkh1 | sto-3g | decontracted | lih-verify | scs-mp2 | -7.9234493580 | -0.0359231943 | - | - |
| dkh1 | sto-3g | decontracted | lih-verify | sos-mp2 | -7.9263182832 | -0.0387921195 | - | - |
| dkh1 | sto-3g | decontracted | lih-verify | mp2.5 | -7.9207241460 | -0.0331979823 | 0.02106 | 0.18082 |
| dkh1 | sto-3g | decontracted | lih-verify | mp3 | -7.9237367844 | -0.0362106207 | 0.02106 | 0.18082 |
| dkh1 | sto-3g | decontracted | lih-verify | mp4(dq) | -7.9253614093 | -0.0378352455 | 0.02106 | 0.18082 |
| dkh1 | sto-3g | decontracted | lih-verify | mp4(sdq) | -7.9255771082 | -0.0380509445 | 0.02106 | 0.18082 |
| dkh1 | sto-3g | decontracted | lih-verify | mp4 | -7.9256207425 | -0.0380945787 | 0.02106 | 0.18082 |
| dkh1 | sto-3g | decontracted | lih-verify | cisd | -7.9264681804 | -0.0389420167 | 0.04637 | 0.21675 |
| dkh1 | sto-3g | decontracted | lih-verify | cisd+q | -7.9274861999 | -0.0399600362 | 0.04873 | 0.22871 |
| dkh1 | sto-3g | decontracted | lih-verify | lccd | -7.9266279676 | -0.0391018039 | 0.04565 | 0.21598 |
| dkh1 | sto-3g | decontracted | lih-verify | lccsd | -7.9276271819 | -0.0401010181 | 0.05792 | 0.24148 |
| dkh1 | sto-3g | decontracted | lih-verify | cepa(1) | -7.9269707361 | -0.0394445724 | 0.05227 | 0.23393 |
| dkh1 | sto-3g | decontracted | lih-verify | cepa(3) | -7.9269453892 | -0.0394192255 | 0.05215 | 0.23374 |
| dkh1 | sto-3g | decontracted | lih-verify | acpf | -7.9270080847 | -0.0394819209 | 0.05260 | 0.23438 |
| dkh1 | sto-3g | decontracted | lih-verify | aqcc | -7.9266410378 | -0.0391148740 | 0.04990 | 0.23048 |
| dkh1 | sto-3g | decontracted | lih-verify | ccd | -7.9261259094 | -0.0385997456 | 0.04343 | 0.21318 |
| dkh1 | sto-3g | decontracted | lih-verify | qcisd | -7.9269322535 | -0.0394060897 | - | - |
| dkh1 | sto-3g | decontracted | lih-verify | qcisd(t) | -7.9270126132 | -0.0394864495 | - | - |
| dkh1 | sto-3g | decontracted | lih-verify | ccsd | -7.9269244035 | -0.0393982398 | 0.04902 | 0.22000 |
| dkh1 | sto-3g | decontracted | lih-verify | ccsd(t) | -7.9270108228 | -0.0394846590 | 0.04902 | 0.22000 |
| dkh1 | sto-3g | decontracted | lih-verify | bccd | -7.9269175212 | -0.0393913574 | - | - |
| dkh1 | sto-3g | decontracted | lih-verify | bccd(t) | -7.9270093669 | -0.0394832032 | - | - |
| dkh1 | sto-3g | decontracted | lih-verify | ccsdt | -7.9270307375 | -0.0395045738 | - | - |
| dkh1 | sto-3g | decontracted | lih-verify | ccsdt(q) | -7.9270308697 | -0.0395047059 | - | - |
| dkh1 | sto-3g | decontracted | lih-verify | ccsdtq | -7.9270308663 | -0.0395047026 | - | - |
| dkh1 | sto-3g | decontracted | lih-verify | fci | -7.9270308658 | -0.0395047021 | - | - |
| dkh1 | sto-3g | decontracted | lih-verify | hci | -7.9270306414 | -0.0395044776 | - | - |
| dkh1 | sto-3g | decontracted | lih-verify | casci | -7.8876536327 | -0.0001274689 | 0.00040 | 0.01376 |
| dkh1 | sto-3g | decontracted | lih-verify | casscf | -7.9040786859 | -0.0165525221 | 0.03977 | 0.10124 |
| dkh1 | sto-3g | decontracted | lih-verify | nevpt2 | -7.9228439222 | -0.0353177584 | 0.03977 | 0.10124 |
| dkh1 | sto-3g | decontracted | lih-verify | caspt2 | -7.9236903169 | -0.0361641531 | 0.03977 | 0.10124 |
| dkh1 | sto-3g | decontracted | lih-verify | mrcisd | -7.9265343467 | -0.0390081829 | 0.04702 | 0.21797 |
| dkh1 | sto-3g | decontracted | lih-verify | dmrg | -7.8876536327 | -0.0001274689 | 0.03977 | 0.10124 |
| dkh2 | sto-3g | contracted | lih-verify | hf | -7.8624337362 | 0.0000000000 | - | - |
| dkh2 | sto-3g | contracted | lih-verify | mp2 | -7.8753038452 | -0.0128701091 | 0.01768 | 0.10534 |
| dkh2 | sto-3g | contracted | lih-verify | scs-mp2 | -7.8778771444 | -0.0154434083 | - | - |
| dkh2 | sto-3g | contracted | lih-verify | sos-mp2 | -7.8791637940 | -0.0167300578 | - | - |
| dkh2 | sto-3g | contracted | lih-verify | mp2.5 | -7.8775804039 | -0.0151466678 | 0.01753 | 0.10495 |
| dkh2 | sto-3g | contracted | lih-verify | mp3 | -7.8798569626 | -0.0174232265 | 0.01753 | 0.10495 |
| dkh2 | sto-3g | contracted | lih-verify | mp4(dq) | -7.8815036700 | -0.0190699339 | 0.01753 | 0.10495 |
| dkh2 | sto-3g | contracted | lih-verify | mp4(sdq) | -7.8815690066 | -0.0191352704 | 0.01753 | 0.10495 |
| dkh2 | sto-3g | contracted | lih-verify | mp4 | -7.8815728199 | -0.0191390838 | 0.01753 | 0.10495 |
| dkh2 | sto-3g | contracted | lih-verify | cisd | -7.8828101539 | -0.0203764177 | 0.04448 | 0.13535 |
| dkh2 | sto-3g | contracted | lih-verify | cisd+q | -7.8833325389 | -0.0208988027 | 0.04725 | 0.15029 |
| dkh2 | sto-3g | contracted | lih-verify | lccd | -7.8828094535 | -0.0203757174 | 0.04283 | 0.13326 |
| dkh2 | sto-3g | contracted | lih-verify | lccsd | -7.8833772284 | -0.0209434922 | 0.05170 | 0.15652 |
| dkh2 | sto-3g | contracted | lih-verify | cepa(1) | -7.8828155731 | -0.0203818370 | 0.04728 | 0.15035 |
| dkh2 | sto-3g | contracted | lih-verify | cepa(3) | -7.8828140246 | -0.0203802884 | 0.04728 | 0.15034 |
| dkh2 | sto-3g | contracted | lih-verify | acpf | -7.8830817108 | -0.0206479746 | 0.04927 | 0.15319 |
| dkh2 | sto-3g | contracted | lih-verify | aqcc | -7.8828983185 | -0.0204645823 | 0.04789 | 0.15122 |
| dkh2 | sto-3g | contracted | lih-verify | ccd | -7.8823765927 | -0.0199428565 | 0.04100 | 0.13140 |
| dkh2 | sto-3g | contracted | lih-verify | qcisd | -7.8828132267 | -0.0203794905 | - | - |
| dkh2 | sto-3g | contracted | lih-verify | qcisd(t) | -7.8828212785 | -0.0203875424 | - | - |
| dkh2 | sto-3g | contracted | lih-verify | ccsd | -7.8828129752 | -0.0203792390 | 0.04449 | 0.13540 |
| dkh2 | sto-3g | contracted | lih-verify | ccsd(t) | -7.8828213695 | -0.0203876333 | 0.04449 | 0.13540 |
| dkh2 | sto-3g | contracted | lih-verify | bccd | -7.8828128656 | -0.0203791294 | - | - |
| dkh2 | sto-3g | contracted | lih-verify | bccd(t) | -7.8828212379 | -0.0203875017 | - | - |
| dkh2 | sto-3g | contracted | lih-verify | ccsdt | -7.8828233429 | -0.0203896067 | - | - |
| dkh2 | sto-3g | contracted | lih-verify | ccsdt(q) | -7.8828234817 | -0.0203897455 | - | - |
| dkh2 | sto-3g | contracted | lih-verify | ccsdtq | -7.8828234776 | -0.0203897414 | - | - |
| dkh2 | sto-3g | contracted | lih-verify | fci | -7.8828234778 | -0.0203897417 | - | - |
| dkh2 | sto-3g | contracted | lih-verify | hci | -7.8828234778 | -0.0203897417 | - | - |
| dkh2 | sto-3g | contracted | lih-verify | casci | -7.8626961347 | -0.0002623986 | 0.00081 | 0.01936 |
| dkh2 | sto-3g | contracted | lih-verify | casscf | -7.8815403616 | -0.0191066255 | 0.04274 | 0.10345 |
| dkh2 | sto-3g | contracted | lih-verify | nevpt2 | -7.8822867496 | -0.0198530134 | 0.04274 | 0.10345 |
| dkh2 | sto-3g | contracted | lih-verify | caspt2 | -7.8826331159 | -0.0201993798 | 0.04274 | 0.10345 |
| dkh2 | sto-3g | contracted | lih-verify | mrcisd | -7.8828141235 | -0.0203803874 | 0.04450 | 0.13545 |
| dkh2 | sto-3g | contracted | lih-verify | dmrg | -7.8626961347 | -0.0002623986 | 0.04274 | 0.10345 |
| dkh2 | sto-3g | decontracted | lih-verify | hf | -7.8875252302 | 0.0000000000 | - | - |
| dkh2 | sto-3g | decontracted | lih-verify | mp2 | -7.9177105749 | -0.0301853447 | 0.02128 | 0.18167 |
| dkh2 | sto-3g | decontracted | lih-verify | scs-mp2 | -7.9234484253 | -0.0359231951 | - | - |
| dkh2 | sto-3g | decontracted | lih-verify | sos-mp2 | -7.9263173506 | -0.0387921204 | - | - |
| dkh2 | sto-3g | decontracted | lih-verify | mp2.5 | -7.9207232134 | -0.0331979832 | 0.02106 | 0.18082 |
| dkh2 | sto-3g | decontracted | lih-verify | mp3 | -7.9237358518 | -0.0362106216 | 0.02106 | 0.18082 |
| dkh2 | sto-3g | decontracted | lih-verify | mp4(dq) | -7.9253604766 | -0.0378352464 | 0.02106 | 0.18082 |
| dkh2 | sto-3g | decontracted | lih-verify | mp4(sdq) | -7.9255761756 | -0.0380509454 | 0.02106 | 0.18082 |
| dkh2 | sto-3g | decontracted | lih-verify | mp4 | -7.9256198098 | -0.0380945796 | 0.02106 | 0.18082 |
| dkh2 | sto-3g | decontracted | lih-verify | cisd | -7.9264672476 | -0.0389420174 | 0.04637 | 0.21675 |
| dkh2 | sto-3g | decontracted | lih-verify | cisd+q | -7.9274852671 | -0.0399600369 | 0.04873 | 0.22871 |
| dkh2 | sto-3g | decontracted | lih-verify | lccd | -7.9266270349 | -0.0391018047 | 0.04565 | 0.21598 |
| dkh2 | sto-3g | decontracted | lih-verify | lccsd | -7.9276262490 | -0.0401010188 | 0.05792 | 0.24148 |
| dkh2 | sto-3g | decontracted | lih-verify | cepa(1) | -7.9269698034 | -0.0394445731 | 0.05227 | 0.23393 |
| dkh2 | sto-3g | decontracted | lih-verify | cepa(3) | -7.9269444564 | -0.0394192262 | 0.05215 | 0.23374 |
| dkh2 | sto-3g | decontracted | lih-verify | acpf | -7.9270071519 | -0.0394819217 | 0.05260 | 0.23438 |
| dkh2 | sto-3g | decontracted | lih-verify | aqcc | -7.9266401050 | -0.0391148748 | 0.04990 | 0.23048 |
| dkh2 | sto-3g | decontracted | lih-verify | ccd | -7.9261249767 | -0.0385997465 | 0.04343 | 0.21318 |
| dkh2 | sto-3g | decontracted | lih-verify | qcisd | -7.9269313207 | -0.0394060905 | - | - |
| dkh2 | sto-3g | decontracted | lih-verify | qcisd(t) | -7.9270116805 | -0.0394864502 | - | - |
| dkh2 | sto-3g | decontracted | lih-verify | ccsd | -7.9269234707 | -0.0393982405 | 0.04902 | 0.22000 |
| dkh2 | sto-3g | decontracted | lih-verify | ccsd(t) | -7.9270098900 | -0.0394846598 | 0.04902 | 0.22000 |
| dkh2 | sto-3g | decontracted | lih-verify | bccd | -7.9269165884 | -0.0393913582 | - | - |
| dkh2 | sto-3g | decontracted | lih-verify | bccd(t) | -7.9270084341 | -0.0394832039 | - | - |
| dkh2 | sto-3g | decontracted | lih-verify | ccsdt | -7.9270298048 | -0.0395045745 | - | - |
| dkh2 | sto-3g | decontracted | lih-verify | ccsdt(q) | -7.9270299369 | -0.0395047067 | - | - |
| dkh2 | sto-3g | decontracted | lih-verify | ccsdtq | -7.9270299336 | -0.0395047034 | - | - |
| dkh2 | sto-3g | decontracted | lih-verify | fci | -7.9270299330 | -0.0395047028 | - | - |
| dkh2 | sto-3g | decontracted | lih-verify | hci | -7.9270297146 | -0.0395044844 | - | - |
| dkh2 | sto-3g | decontracted | lih-verify | casci | -7.8876526990 | -0.0001274688 | 0.00040 | 0.01376 |
| dkh2 | sto-3g | decontracted | lih-verify | casscf | -7.9040777515 | -0.0165525213 | 0.03977 | 0.10124 |
| dkh2 | sto-3g | decontracted | lih-verify | nevpt2 | -7.9228429891 | -0.0353177589 | 0.03977 | 0.10124 |
| dkh2 | sto-3g | decontracted | lih-verify | caspt2 | -7.9236893837 | -0.0361641535 | 0.03977 | 0.10124 |
| dkh2 | sto-3g | decontracted | lih-verify | mrcisd | -7.9265334139 | -0.0390081837 | 0.04702 | 0.21797 |
| dkh2 | sto-3g | decontracted | lih-verify | dmrg | -7.8876526990 | -0.0001274688 | 0.03977 | 0.10124 |
| dkh3 | sto-3g | contracted | lih-verify | hf | -7.8624337361 | 0.0000000000 | - | - |
| dkh3 | sto-3g | contracted | lih-verify | mp2 | -7.8753038451 | -0.0128701091 | 0.01768 | 0.10534 |
| dkh3 | sto-3g | contracted | lih-verify | scs-mp2 | -7.8778771443 | -0.0154434082 | - | - |
| dkh3 | sto-3g | contracted | lih-verify | sos-mp2 | -7.8791637939 | -0.0167300578 | - | - |
| dkh3 | sto-3g | contracted | lih-verify | mp2.5 | -7.8775804039 | -0.0151466678 | 0.01753 | 0.10495 |
| dkh3 | sto-3g | contracted | lih-verify | mp3 | -7.8798569626 | -0.0174232265 | 0.01753 | 0.10495 |
| dkh3 | sto-3g | contracted | lih-verify | mp4(dq) | -7.8815036699 | -0.0190699339 | 0.01753 | 0.10495 |
| dkh3 | sto-3g | contracted | lih-verify | mp4(sdq) | -7.8815690065 | -0.0191352704 | 0.01753 | 0.10495 |
| dkh3 | sto-3g | contracted | lih-verify | mp4 | -7.8815728198 | -0.0191390838 | 0.01753 | 0.10495 |
| dkh3 | sto-3g | contracted | lih-verify | cisd | -7.8828101538 | -0.0203764177 | 0.04448 | 0.13535 |
| dkh3 | sto-3g | contracted | lih-verify | cisd+q | -7.8833325388 | -0.0208988027 | 0.04725 | 0.15029 |
| dkh3 | sto-3g | contracted | lih-verify | lccd | -7.8828094535 | -0.0203757174 | 0.04283 | 0.13326 |
| dkh3 | sto-3g | contracted | lih-verify | lccsd | -7.8833772283 | -0.0209434922 | 0.05170 | 0.15652 |
| dkh3 | sto-3g | contracted | lih-verify | cepa(1) | -7.8828155730 | -0.0203818370 | 0.04728 | 0.15035 |
| dkh3 | sto-3g | contracted | lih-verify | cepa(3) | -7.8828140245 | -0.0203802884 | 0.04728 | 0.15034 |
| dkh3 | sto-3g | contracted | lih-verify | acpf | -7.8830817107 | -0.0206479746 | 0.04927 | 0.15319 |
| dkh3 | sto-3g | contracted | lih-verify | aqcc | -7.8828983184 | -0.0204645823 | 0.04789 | 0.15122 |
| dkh3 | sto-3g | contracted | lih-verify | ccd | -7.8823765926 | -0.0199428565 | 0.04100 | 0.13140 |
| dkh3 | sto-3g | contracted | lih-verify | qcisd | -7.8828132266 | -0.0203794905 | - | - |
| dkh3 | sto-3g | contracted | lih-verify | qcisd(t) | -7.8828212784 | -0.0203875424 | - | - |
| dkh3 | sto-3g | contracted | lih-verify | ccsd | -7.8828129751 | -0.0203792390 | 0.04449 | 0.13540 |
| dkh3 | sto-3g | contracted | lih-verify | ccsd(t) | -7.8828213694 | -0.0203876333 | 0.04449 | 0.13540 |
| dkh3 | sto-3g | contracted | lih-verify | bccd | -7.8828128655 | -0.0203791294 | - | - |
| dkh3 | sto-3g | contracted | lih-verify | bccd(t) | -7.8828212378 | -0.0203875017 | - | - |
| dkh3 | sto-3g | contracted | lih-verify | ccsdt | -7.8828233428 | -0.0203896067 | - | - |
| dkh3 | sto-3g | contracted | lih-verify | ccsdt(q) | -7.8828234816 | -0.0203897455 | - | - |
| dkh3 | sto-3g | contracted | lih-verify | ccsdtq | -7.8828234775 | -0.0203897414 | - | - |
| dkh3 | sto-3g | contracted | lih-verify | fci | -7.8828234778 | -0.0203897417 | - | - |
| dkh3 | sto-3g | contracted | lih-verify | hci | -7.8828234778 | -0.0203897417 | - | - |
| dkh3 | sto-3g | contracted | lih-verify | casci | -7.8626961346 | -0.0002623986 | 0.00081 | 0.01936 |
| dkh3 | sto-3g | contracted | lih-verify | casscf | -7.8815403615 | -0.0191066255 | 0.04274 | 0.10345 |
| dkh3 | sto-3g | contracted | lih-verify | nevpt2 | -7.8822867495 | -0.0198530134 | 0.04274 | 0.10345 |
| dkh3 | sto-3g | contracted | lih-verify | caspt2 | -7.8826331158 | -0.0201993798 | 0.04274 | 0.10345 |
| dkh3 | sto-3g | contracted | lih-verify | mrcisd | -7.8828141235 | -0.0203803874 | 0.04450 | 0.13545 |
| dkh3 | sto-3g | contracted | lih-verify | dmrg | -7.8626961346 | -0.0002623986 | 0.04274 | 0.10345 |
| dkh3 | sto-3g | decontracted | lih-verify | hf | -7.8875252301 | 0.0000000000 | - | - |
| dkh3 | sto-3g | decontracted | lih-verify | mp2 | -7.9177105748 | -0.0301853447 | 0.02128 | 0.18167 |
| dkh3 | sto-3g | decontracted | lih-verify | scs-mp2 | -7.9234484253 | -0.0359231951 | - | - |
| dkh3 | sto-3g | decontracted | lih-verify | sos-mp2 | -7.9263173505 | -0.0387921204 | - | - |
| dkh3 | sto-3g | decontracted | lih-verify | mp2.5 | -7.9207232133 | -0.0331979832 | 0.02106 | 0.18082 |
| dkh3 | sto-3g | decontracted | lih-verify | mp3 | -7.9237358517 | -0.0362106216 | 0.02106 | 0.18082 |
| dkh3 | sto-3g | decontracted | lih-verify | mp4(dq) | -7.9253604765 | -0.0378352464 | 0.02106 | 0.18082 |
| dkh3 | sto-3g | decontracted | lih-verify | mp4(sdq) | -7.9255761755 | -0.0380509454 | 0.02106 | 0.18082 |
| dkh3 | sto-3g | decontracted | lih-verify | mp4 | -7.9256198098 | -0.0380945796 | 0.02106 | 0.18082 |
| dkh3 | sto-3g | decontracted | lih-verify | cisd | -7.9264672476 | -0.0389420174 | 0.04637 | 0.21675 |
| dkh3 | sto-3g | decontracted | lih-verify | cisd+q | -7.9274852670 | -0.0399600369 | 0.04873 | 0.22871 |
| dkh3 | sto-3g | decontracted | lih-verify | lccd | -7.9266270348 | -0.0391018047 | 0.04565 | 0.21598 |
| dkh3 | sto-3g | decontracted | lih-verify | lccsd | -7.9276262489 | -0.0401010188 | 0.05792 | 0.24148 |
| dkh3 | sto-3g | decontracted | lih-verify | cepa(1) | -7.9269698033 | -0.0394445731 | 0.05227 | 0.23393 |
| dkh3 | sto-3g | decontracted | lih-verify | cepa(3) | -7.9269444563 | -0.0394192262 | 0.05215 | 0.23374 |
| dkh3 | sto-3g | decontracted | lih-verify | acpf | -7.9270071518 | -0.0394819217 | 0.05260 | 0.23438 |
| dkh3 | sto-3g | decontracted | lih-verify | aqcc | -7.9266401049 | -0.0391148748 | 0.04990 | 0.23048 |
| dkh3 | sto-3g | decontracted | lih-verify | ccd | -7.9261249766 | -0.0385997465 | 0.04343 | 0.21318 |
| dkh3 | sto-3g | decontracted | lih-verify | qcisd | -7.9269313206 | -0.0394060905 | - | - |
| dkh3 | sto-3g | decontracted | lih-verify | qcisd(t) | -7.9270116804 | -0.0394864502 | - | - |
| dkh3 | sto-3g | decontracted | lih-verify | ccsd | -7.9269234706 | -0.0393982405 | 0.04902 | 0.22000 |
| dkh3 | sto-3g | decontracted | lih-verify | ccsd(t) | -7.9270098899 | -0.0394846598 | 0.04902 | 0.22000 |
| dkh3 | sto-3g | decontracted | lih-verify | bccd | -7.9269165883 | -0.0393913582 | - | - |
| dkh3 | sto-3g | decontracted | lih-verify | bccd(t) | -7.9270084341 | -0.0394832039 | - | - |
| dkh3 | sto-3g | decontracted | lih-verify | ccsdt | -7.9270298047 | -0.0395045745 | - | - |
| dkh3 | sto-3g | decontracted | lih-verify | ccsdt(q) | -7.9270299368 | -0.0395047067 | - | - |
| dkh3 | sto-3g | decontracted | lih-verify | ccsdtq | -7.9270299335 | -0.0395047034 | - | - |
| dkh3 | sto-3g | decontracted | lih-verify | fci | -7.9270299330 | -0.0395047028 | - | - |
| dkh3 | sto-3g | decontracted | lih-verify | hci | -7.9270297578 | -0.0395045277 | - | - |
| dkh3 | sto-3g | decontracted | lih-verify | casci | -7.8876526989 | -0.0001274688 | 0.00040 | 0.01376 |
| dkh3 | sto-3g | decontracted | lih-verify | casscf | -7.9040777514 | -0.0165525213 | 0.03977 | 0.10124 |
| dkh3 | sto-3g | decontracted | lih-verify | nevpt2 | -7.9228429890 | -0.0353177589 | 0.03977 | 0.10124 |
| dkh3 | sto-3g | decontracted | lih-verify | caspt2 | -7.9236893836 | -0.0361641535 | 0.03977 | 0.10124 |
| dkh3 | sto-3g | decontracted | lih-verify | mrcisd | -7.9265334138 | -0.0390081837 | 0.04702 | 0.21797 |
| dkh3 | sto-3g | decontracted | lih-verify | dmrg | -7.8876526989 | -0.0001274688 | 0.03977 | 0.10124 |
| dkh4 | sto-3g | contracted | lih-verify | hf | -7.8624337361 | 0.0000000000 | - | - |
| dkh4 | sto-3g | contracted | lih-verify | mp2 | -7.8753038451 | -0.0128701091 | 0.01768 | 0.10534 |
| dkh4 | sto-3g | contracted | lih-verify | scs-mp2 | -7.8778771443 | -0.0154434082 | - | - |
| dkh4 | sto-3g | contracted | lih-verify | sos-mp2 | -7.8791637939 | -0.0167300578 | - | - |
| dkh4 | sto-3g | contracted | lih-verify | mp2.5 | -7.8775804039 | -0.0151466678 | 0.01753 | 0.10495 |
| dkh4 | sto-3g | contracted | lih-verify | mp3 | -7.8798569626 | -0.0174232265 | 0.01753 | 0.10495 |
| dkh4 | sto-3g | contracted | lih-verify | mp4(dq) | -7.8815036699 | -0.0190699339 | 0.01753 | 0.10495 |
| dkh4 | sto-3g | contracted | lih-verify | mp4(sdq) | -7.8815690065 | -0.0191352704 | 0.01753 | 0.10495 |
| dkh4 | sto-3g | contracted | lih-verify | mp4 | -7.8815728198 | -0.0191390838 | 0.01753 | 0.10495 |
| dkh4 | sto-3g | contracted | lih-verify | cisd | -7.8828101538 | -0.0203764177 | 0.04448 | 0.13535 |
| dkh4 | sto-3g | contracted | lih-verify | cisd+q | -7.8833325388 | -0.0208988027 | 0.04725 | 0.15029 |
| dkh4 | sto-3g | contracted | lih-verify | lccd | -7.8828094535 | -0.0203757174 | 0.04283 | 0.13326 |
| dkh4 | sto-3g | contracted | lih-verify | lccsd | -7.8833772283 | -0.0209434922 | 0.05170 | 0.15652 |
| dkh4 | sto-3g | contracted | lih-verify | cepa(1) | -7.8828155730 | -0.0203818370 | 0.04728 | 0.15035 |
| dkh4 | sto-3g | contracted | lih-verify | cepa(3) | -7.8828140245 | -0.0203802884 | 0.04728 | 0.15034 |
| dkh4 | sto-3g | contracted | lih-verify | acpf | -7.8830817107 | -0.0206479746 | 0.04927 | 0.15319 |
| dkh4 | sto-3g | contracted | lih-verify | aqcc | -7.8828983184 | -0.0204645823 | 0.04789 | 0.15122 |
| dkh4 | sto-3g | contracted | lih-verify | ccd | -7.8823765926 | -0.0199428565 | 0.04100 | 0.13140 |
| dkh4 | sto-3g | contracted | lih-verify | qcisd | -7.8828132266 | -0.0203794905 | - | - |
| dkh4 | sto-3g | contracted | lih-verify | qcisd(t) | -7.8828212784 | -0.0203875424 | - | - |
| dkh4 | sto-3g | contracted | lih-verify | ccsd | -7.8828129751 | -0.0203792390 | 0.04449 | 0.13540 |
| dkh4 | sto-3g | contracted | lih-verify | ccsd(t) | -7.8828213694 | -0.0203876333 | 0.04449 | 0.13540 |
| dkh4 | sto-3g | contracted | lih-verify | bccd | -7.8828128655 | -0.0203791294 | - | - |
| dkh4 | sto-3g | contracted | lih-verify | bccd(t) | -7.8828212378 | -0.0203875017 | - | - |
| dkh4 | sto-3g | contracted | lih-verify | ccsdt | -7.8828233428 | -0.0203896067 | - | - |
| dkh4 | sto-3g | contracted | lih-verify | ccsdt(q) | -7.8828234816 | -0.0203897455 | - | - |
| dkh4 | sto-3g | contracted | lih-verify | ccsdtq | -7.8828234775 | -0.0203897414 | - | - |
| dkh4 | sto-3g | contracted | lih-verify | fci | -7.8828234778 | -0.0203897417 | - | - |
| dkh4 | sto-3g | contracted | lih-verify | hci | -7.8828234778 | -0.0203897417 | - | - |
| dkh4 | sto-3g | contracted | lih-verify | casci | -7.8626961346 | -0.0002623986 | 0.00081 | 0.01936 |
| dkh4 | sto-3g | contracted | lih-verify | casscf | -7.8815403615 | -0.0191066255 | 0.04274 | 0.10345 |
| dkh4 | sto-3g | contracted | lih-verify | nevpt2 | -7.8822867495 | -0.0198530134 | 0.04274 | 0.10345 |
| dkh4 | sto-3g | contracted | lih-verify | caspt2 | -7.8826331158 | -0.0201993798 | 0.04274 | 0.10345 |
| dkh4 | sto-3g | contracted | lih-verify | mrcisd | -7.8828141235 | -0.0203803874 | 0.04450 | 0.13545 |
| dkh4 | sto-3g | contracted | lih-verify | dmrg | -7.8626961346 | -0.0002623986 | 0.04274 | 0.10345 |
| dkh4 | sto-3g | decontracted | lih-verify | hf | -7.8875252301 | 0.0000000000 | - | - |
| dkh4 | sto-3g | decontracted | lih-verify | mp2 | -7.9177105748 | -0.0301853447 | 0.02128 | 0.18167 |
| dkh4 | sto-3g | decontracted | lih-verify | scs-mp2 | -7.9234484253 | -0.0359231951 | - | - |
| dkh4 | sto-3g | decontracted | lih-verify | sos-mp2 | -7.9263173505 | -0.0387921204 | - | - |
| dkh4 | sto-3g | decontracted | lih-verify | mp2.5 | -7.9207232133 | -0.0331979832 | 0.02106 | 0.18082 |
| dkh4 | sto-3g | decontracted | lih-verify | mp3 | -7.9237358517 | -0.0362106216 | 0.02106 | 0.18082 |
| dkh4 | sto-3g | decontracted | lih-verify | mp4(dq) | -7.9253604765 | -0.0378352464 | 0.02106 | 0.18082 |
| dkh4 | sto-3g | decontracted | lih-verify | mp4(sdq) | -7.9255761755 | -0.0380509454 | 0.02106 | 0.18082 |
| dkh4 | sto-3g | decontracted | lih-verify | mp4 | -7.9256198098 | -0.0380945796 | 0.02106 | 0.18082 |
| dkh4 | sto-3g | decontracted | lih-verify | cisd | -7.9264672476 | -0.0389420174 | 0.04637 | 0.21675 |
| dkh4 | sto-3g | decontracted | lih-verify | cisd+q | -7.9274852670 | -0.0399600369 | 0.04873 | 0.22871 |
| dkh4 | sto-3g | decontracted | lih-verify | lccd | -7.9266270348 | -0.0391018047 | 0.04565 | 0.21598 |
| dkh4 | sto-3g | decontracted | lih-verify | lccsd | -7.9276262489 | -0.0401010188 | 0.05792 | 0.24148 |
| dkh4 | sto-3g | decontracted | lih-verify | cepa(1) | -7.9269698033 | -0.0394445731 | 0.05227 | 0.23393 |
| dkh4 | sto-3g | decontracted | lih-verify | cepa(3) | -7.9269444563 | -0.0394192262 | 0.05215 | 0.23374 |
| dkh4 | sto-3g | decontracted | lih-verify | acpf | -7.9270071518 | -0.0394819217 | 0.05260 | 0.23438 |
| dkh4 | sto-3g | decontracted | lih-verify | aqcc | -7.9266401049 | -0.0391148748 | 0.04990 | 0.23048 |
| dkh4 | sto-3g | decontracted | lih-verify | ccd | -7.9261249766 | -0.0385997465 | 0.04343 | 0.21318 |
| dkh4 | sto-3g | decontracted | lih-verify | qcisd | -7.9269313206 | -0.0394060905 | - | - |
| dkh4 | sto-3g | decontracted | lih-verify | qcisd(t) | -7.9270116804 | -0.0394864502 | - | - |
| dkh4 | sto-3g | decontracted | lih-verify | ccsd | -7.9269234706 | -0.0393982405 | 0.04902 | 0.22000 |
| dkh4 | sto-3g | decontracted | lih-verify | ccsd(t) | -7.9270098899 | -0.0394846598 | 0.04902 | 0.22000 |
| dkh4 | sto-3g | decontracted | lih-verify | bccd | -7.9269165883 | -0.0393913582 | - | - |
| dkh4 | sto-3g | decontracted | lih-verify | bccd(t) | -7.9270084341 | -0.0394832039 | - | - |
| dkh4 | sto-3g | decontracted | lih-verify | ccsdt | -7.9270298047 | -0.0395045745 | - | - |
| dkh4 | sto-3g | decontracted | lih-verify | ccsdt(q) | -7.9270299368 | -0.0395047067 | - | - |
| dkh4 | sto-3g | decontracted | lih-verify | ccsdtq | -7.9270299335 | -0.0395047034 | - | - |
| dkh4 | sto-3g | decontracted | lih-verify | fci | -7.9270299330 | -0.0395047028 | - | - |
| dkh4 | sto-3g | decontracted | lih-verify | hci | -7.9270296974 | -0.0395044673 | - | - |
| dkh4 | sto-3g | decontracted | lih-verify | casci | -7.8876526989 | -0.0001274688 | 0.00040 | 0.01376 |
| dkh4 | sto-3g | decontracted | lih-verify | casscf | -7.9040777514 | -0.0165525213 | 0.03977 | 0.10124 |
| dkh4 | sto-3g | decontracted | lih-verify | nevpt2 | -7.9228429890 | -0.0353177589 | 0.03977 | 0.10124 |
| dkh4 | sto-3g | decontracted | lih-verify | caspt2 | -7.9236893836 | -0.0361641535 | 0.03977 | 0.10124 |
| dkh4 | sto-3g | decontracted | lih-verify | mrcisd | -7.9265334138 | -0.0390081837 | 0.04702 | 0.21797 |
| dkh4 | sto-3g | decontracted | lih-verify | dmrg | -7.8876526989 | -0.0001274688 | 0.03977 | 0.10124 |
| dkh5 | sto-3g | contracted | lih-verify | hf | -7.8624337361 | 0.0000000000 | - | - |
| dkh5 | sto-3g | contracted | lih-verify | mp2 | -7.8753038451 | -0.0128701091 | 0.01768 | 0.10534 |
| dkh5 | sto-3g | contracted | lih-verify | scs-mp2 | -7.8778771443 | -0.0154434082 | - | - |
| dkh5 | sto-3g | contracted | lih-verify | sos-mp2 | -7.8791637939 | -0.0167300578 | - | - |
| dkh5 | sto-3g | contracted | lih-verify | mp2.5 | -7.8775804039 | -0.0151466678 | 0.01753 | 0.10495 |
| dkh5 | sto-3g | contracted | lih-verify | mp3 | -7.8798569626 | -0.0174232265 | 0.01753 | 0.10495 |
| dkh5 | sto-3g | contracted | lih-verify | mp4(dq) | -7.8815036699 | -0.0190699339 | 0.01753 | 0.10495 |
| dkh5 | sto-3g | contracted | lih-verify | mp4(sdq) | -7.8815690065 | -0.0191352704 | 0.01753 | 0.10495 |
| dkh5 | sto-3g | contracted | lih-verify | mp4 | -7.8815728198 | -0.0191390838 | 0.01753 | 0.10495 |
| dkh5 | sto-3g | contracted | lih-verify | cisd | -7.8828101538 | -0.0203764177 | 0.04448 | 0.13535 |
| dkh5 | sto-3g | contracted | lih-verify | cisd+q | -7.8833325388 | -0.0208988027 | 0.04725 | 0.15029 |
| dkh5 | sto-3g | contracted | lih-verify | lccd | -7.8828094535 | -0.0203757174 | 0.04283 | 0.13326 |
| dkh5 | sto-3g | contracted | lih-verify | lccsd | -7.8833772283 | -0.0209434922 | 0.05170 | 0.15652 |
| dkh5 | sto-3g | contracted | lih-verify | cepa(1) | -7.8828155730 | -0.0203818370 | 0.04728 | 0.15035 |
| dkh5 | sto-3g | contracted | lih-verify | cepa(3) | -7.8828140245 | -0.0203802884 | 0.04728 | 0.15034 |
| dkh5 | sto-3g | contracted | lih-verify | acpf | -7.8830817107 | -0.0206479746 | 0.04927 | 0.15319 |
| dkh5 | sto-3g | contracted | lih-verify | aqcc | -7.8828983184 | -0.0204645823 | 0.04789 | 0.15122 |
| dkh5 | sto-3g | contracted | lih-verify | ccd | -7.8823765926 | -0.0199428565 | 0.04100 | 0.13140 |
| dkh5 | sto-3g | contracted | lih-verify | qcisd | -7.8828132266 | -0.0203794905 | - | - |
| dkh5 | sto-3g | contracted | lih-verify | qcisd(t) | -7.8828212784 | -0.0203875424 | - | - |
| dkh5 | sto-3g | contracted | lih-verify | ccsd | -7.8828129751 | -0.0203792390 | 0.04449 | 0.13540 |
| dkh5 | sto-3g | contracted | lih-verify | ccsd(t) | -7.8828213694 | -0.0203876333 | 0.04449 | 0.13540 |
| dkh5 | sto-3g | contracted | lih-verify | bccd | -7.8828128655 | -0.0203791294 | - | - |
| dkh5 | sto-3g | contracted | lih-verify | bccd(t) | -7.8828212378 | -0.0203875017 | - | - |
| dkh5 | sto-3g | contracted | lih-verify | ccsdt | -7.8828233428 | -0.0203896067 | - | - |
| dkh5 | sto-3g | contracted | lih-verify | ccsdt(q) | -7.8828234816 | -0.0203897455 | - | - |
| dkh5 | sto-3g | contracted | lih-verify | ccsdtq | -7.8828234775 | -0.0203897414 | - | - |
| dkh5 | sto-3g | contracted | lih-verify | fci | -7.8828234778 | -0.0203897417 | - | - |
| dkh5 | sto-3g | contracted | lih-verify | hci | -7.8828234778 | -0.0203897417 | - | - |
| dkh5 | sto-3g | contracted | lih-verify | casci | -7.8626961346 | -0.0002623986 | 0.00081 | 0.01936 |
| dkh5 | sto-3g | contracted | lih-verify | casscf | -7.8815403615 | -0.0191066255 | 0.04274 | 0.10345 |
| dkh5 | sto-3g | contracted | lih-verify | nevpt2 | -7.8822867495 | -0.0198530134 | 0.04274 | 0.10345 |
| dkh5 | sto-3g | contracted | lih-verify | caspt2 | -7.8826331158 | -0.0201993798 | 0.04274 | 0.10345 |
| dkh5 | sto-3g | contracted | lih-verify | mrcisd | -7.8828141235 | -0.0203803874 | 0.04450 | 0.13545 |
| dkh5 | sto-3g | contracted | lih-verify | dmrg | -7.8626961346 | -0.0002623986 | 0.04274 | 0.10345 |
| dkh5 | sto-3g | decontracted | lih-verify | hf | -7.8875252301 | 0.0000000000 | - | - |
| dkh5 | sto-3g | decontracted | lih-verify | mp2 | -7.9177105748 | -0.0301853447 | 0.02128 | 0.18167 |
| dkh5 | sto-3g | decontracted | lih-verify | scs-mp2 | -7.9234484253 | -0.0359231951 | - | - |
| dkh5 | sto-3g | decontracted | lih-verify | sos-mp2 | -7.9263173505 | -0.0387921204 | - | - |
| dkh5 | sto-3g | decontracted | lih-verify | mp2.5 | -7.9207232133 | -0.0331979832 | 0.02106 | 0.18082 |
| dkh5 | sto-3g | decontracted | lih-verify | mp3 | -7.9237358517 | -0.0362106216 | 0.02106 | 0.18082 |
| dkh5 | sto-3g | decontracted | lih-verify | mp4(dq) | -7.9253604765 | -0.0378352464 | 0.02106 | 0.18082 |
| dkh5 | sto-3g | decontracted | lih-verify | mp4(sdq) | -7.9255761755 | -0.0380509454 | 0.02106 | 0.18082 |
| dkh5 | sto-3g | decontracted | lih-verify | mp4 | -7.9256198098 | -0.0380945796 | 0.02106 | 0.18082 |
| dkh5 | sto-3g | decontracted | lih-verify | cisd | -7.9264672476 | -0.0389420174 | 0.04637 | 0.21675 |
| dkh5 | sto-3g | decontracted | lih-verify | cisd+q | -7.9274852670 | -0.0399600369 | 0.04873 | 0.22871 |
| dkh5 | sto-3g | decontracted | lih-verify | lccd | -7.9266270348 | -0.0391018047 | 0.04565 | 0.21598 |
| dkh5 | sto-3g | decontracted | lih-verify | lccsd | -7.9276262489 | -0.0401010188 | 0.05792 | 0.24148 |
| dkh5 | sto-3g | decontracted | lih-verify | cepa(1) | -7.9269698033 | -0.0394445731 | 0.05227 | 0.23393 |
| dkh5 | sto-3g | decontracted | lih-verify | cepa(3) | -7.9269444563 | -0.0394192262 | 0.05215 | 0.23374 |
| dkh5 | sto-3g | decontracted | lih-verify | acpf | -7.9270071518 | -0.0394819217 | 0.05260 | 0.23438 |
| dkh5 | sto-3g | decontracted | lih-verify | aqcc | -7.9266401049 | -0.0391148748 | 0.04990 | 0.23048 |
| dkh5 | sto-3g | decontracted | lih-verify | ccd | -7.9261249766 | -0.0385997465 | 0.04343 | 0.21318 |
| dkh5 | sto-3g | decontracted | lih-verify | qcisd | -7.9269313206 | -0.0394060905 | - | - |
| dkh5 | sto-3g | decontracted | lih-verify | qcisd(t) | -7.9270116804 | -0.0394864502 | - | - |
| dkh5 | sto-3g | decontracted | lih-verify | ccsd | -7.9269234706 | -0.0393982405 | 0.04902 | 0.22000 |
| dkh5 | sto-3g | decontracted | lih-verify | ccsd(t) | -7.9270098899 | -0.0394846598 | 0.04902 | 0.22000 |
| dkh5 | sto-3g | decontracted | lih-verify | bccd | -7.9269165883 | -0.0393913582 | - | - |
| dkh5 | sto-3g | decontracted | lih-verify | bccd(t) | -7.9270084341 | -0.0394832039 | - | - |
| dkh5 | sto-3g | decontracted | lih-verify | ccsdt | -7.9270298047 | -0.0395045745 | - | - |
| dkh5 | sto-3g | decontracted | lih-verify | ccsdt(q) | -7.9270299368 | -0.0395047067 | - | - |
| dkh5 | sto-3g | decontracted | lih-verify | ccsdtq | -7.9270299335 | -0.0395047034 | - | - |
| dkh5 | sto-3g | decontracted | lih-verify | fci | -7.9270299330 | -0.0395047028 | - | - |
| dkh5 | sto-3g | decontracted | lih-verify | hci | -7.9270296974 | -0.0395044673 | - | - |
| dkh5 | sto-3g | decontracted | lih-verify | casci | -7.8876526989 | -0.0001274688 | 0.00040 | 0.01376 |
| dkh5 | sto-3g | decontracted | lih-verify | casscf | -7.9040777514 | -0.0165525213 | 0.03977 | 0.10124 |
| dkh5 | sto-3g | decontracted | lih-verify | nevpt2 | -7.9228429890 | -0.0353177589 | 0.03977 | 0.10124 |
| dkh5 | sto-3g | decontracted | lih-verify | caspt2 | -7.9236893836 | -0.0361641535 | 0.03977 | 0.10124 |
| dkh5 | sto-3g | decontracted | lih-verify | mrcisd | -7.9265334138 | -0.0390081837 | 0.04702 | 0.21797 |
| dkh5 | sto-3g | decontracted | lih-verify | dmrg | -7.8876526989 | -0.0001274688 | 0.03977 | 0.10124 |
| zora | sto-3g | contracted | lih-verify | hf | -7.8627025782 | 0.0000000000 | - | - |
| zora | sto-3g | contracted | lih-verify | mp2 | -7.8755718793 | -0.0128693010 | 0.01768 | 0.10534 |
| zora | sto-3g | contracted | lih-verify | scs-mp2 | -7.8781450174 | -0.0154424391 | - | - |
| zora | sto-3g | contracted | lih-verify | sos-mp2 | -7.8794315864 | -0.0167290082 | - | - |
| zora | sto-3g | contracted | lih-verify | mp2.5 | -7.8778481899 | -0.0151456117 | 0.01752 | 0.10495 |
| zora | sto-3g | contracted | lih-verify | mp3 | -7.8801245005 | -0.0174219223 | 0.01752 | 0.10495 |
| zora | sto-3g | contracted | lih-verify | mp4(dq) | -7.8817709417 | -0.0190683635 | 0.01752 | 0.10495 |
| zora | sto-3g | contracted | lih-verify | mp4(sdq) | -7.8818362570 | -0.0191336788 | 0.01752 | 0.10495 |
| zora | sto-3g | contracted | lih-verify | mp4 | -7.8818400696 | -0.0191374914 | 0.01752 | 0.10495 |
| zora | sto-3g | contracted | lih-verify | cisd | -7.8830770589 | -0.0203744807 | 0.04447 | 0.13535 |
| zora | sto-3g | contracted | lih-verify | cisd+q | -7.8835992842 | -0.0208967060 | 0.04724 | 0.15028 |
| zora | sto-3g | contracted | lih-verify | lccd | -7.8830764008 | -0.0203738225 | 0.04283 | 0.13325 |
| zora | sto-3g | contracted | lih-verify | lccsd | -7.8836439484 | -0.0209413702 | 0.05169 | 0.15651 |
| zora | sto-3g | contracted | lih-verify | cepa(1) | -7.8830824767 | -0.0203798985 | 0.04727 | 0.15034 |
| zora | sto-3g | contracted | lih-verify | cepa(3) | -7.8830809286 | -0.0203783504 | 0.04727 | 0.15033 |
| zora | sto-3g | contracted | lih-verify | acpf | -7.8833485302 | -0.0206459520 | 0.04926 | 0.15318 |
| zora | sto-3g | contracted | lih-verify | aqcc | -7.8831651962 | -0.0204626180 | 0.04788 | 0.15121 |
| zora | sto-3g | contracted | lih-verify | ccd | -7.8826436550 | -0.0199410768 | 0.04099 | 0.13140 |
| zora | sto-3g | contracted | lih-verify | qcisd | -7.8830801310 | -0.0203775528 | - | - |
| zora | sto-3g | contracted | lih-verify | qcisd(t) | -7.8830881808 | -0.0203856026 | - | - |
| zora | sto-3g | contracted | lih-verify | ccsd | -7.8830798797 | -0.0203773015 | 0.04448 | 0.13540 |
| zora | sto-3g | contracted | lih-verify | ccsd(t) | -7.8830882718 | -0.0203856936 | 0.04448 | 0.13540 |
| zora | sto-3g | contracted | lih-verify | bccd | -7.8830797702 | -0.0203771920 | - | - |
| zora | sto-3g | contracted | lih-verify | bccd(t) | -7.8830881403 | -0.0203855620 | - | - |
| zora | sto-3g | contracted | lih-verify | ccsdt | -7.8830902446 | -0.0203876664 | - | - |
| zora | sto-3g | contracted | lih-verify | ccsdt(q) | -7.8830903833 | -0.0203878051 | - | - |
| zora | sto-3g | contracted | lih-verify | ccsdtq | -7.8830903793 | -0.0203878011 | - | - |
| zora | sto-3g | contracted | lih-verify | fci | -7.8830903795 | -0.0203878013 | - | - |
| zora | sto-3g | contracted | lih-verify | hci | -7.8830903795 | -0.0203878013 | - | - |
| zora | sto-3g | contracted | lih-verify | casci | -7.8629648379 | -0.0002622597 | 0.00081 | 0.01935 |
| zora | sto-3g | contracted | lih-verify | casscf | -7.8818072526 | -0.0191046744 | 0.04273 | 0.10344 |
| zora | sto-3g | contracted | lih-verify | nevpt2 | -7.8825536363 | -0.0198510581 | 0.04273 | 0.10344 |
| zora | sto-3g | contracted | lih-verify | caspt2 | -7.8829000025 | -0.0201974243 | 0.04273 | 0.10344 |
| zora | sto-3g | contracted | lih-verify | mrcisd | -7.8830810270 | -0.0203784488 | 0.04449 | 0.13545 |
| zora | sto-3g | contracted | lih-verify | dmrg | -7.8629648379 | -0.0002622597 | 0.04273 | 0.10344 |
| zora | sto-3g | decontracted | lih-verify | hf | -7.8877967543 | 0.0000000000 | - | - |
| zora | sto-3g | decontracted | lih-verify | mp2 | -7.9179727205 | -0.0301759662 | 0.02128 | 0.18165 |
| zora | sto-3g | decontracted | lih-verify | scs-mp2 | -7.9237087207 | -0.0359119664 | - | - |
| zora | sto-3g | decontracted | lih-verify | sos-mp2 | -7.9265767209 | -0.0387799665 | - | - |
| zora | sto-3g | decontracted | lih-verify | mp2.5 | -7.9209844595 | -0.0331877051 | 0.02105 | 0.18080 |
| zora | sto-3g | decontracted | lih-verify | mp3 | -7.9239961984 | -0.0361994441 | 0.02105 | 0.18080 |
| zora | sto-3g | decontracted | lih-verify | mp4(dq) | -7.9256204442 | -0.0378236899 | 0.02105 | 0.18080 |
| zora | sto-3g | decontracted | lih-verify | mp4(sdq) | -7.9258360833 | -0.0380393290 | 0.02105 | 0.18080 |
| zora | sto-3g | decontracted | lih-verify | mp4 | -7.9258797011 | -0.0380829468 | 0.02105 | 0.18080 |
| zora | sto-3g | decontracted | lih-verify | cisd | -7.9267272136 | -0.0389304592 | 0.04637 | 0.21673 |
| zora | sto-3g | decontracted | lih-verify | cisd+q | -7.9277448405 | -0.0399480861 | 0.04872 | 0.22869 |
| zora | sto-3g | decontracted | lih-verify | lccd | -7.9268867353 | -0.0390899809 | 0.04565 | 0.21596 |
| zora | sto-3g | decontracted | lih-verify | lccsd | -7.9278857358 | -0.0400889814 | 0.05791 | 0.24146 |
| zora | sto-3g | decontracted | lih-verify | cepa(1) | -7.9272294531 | -0.0394326988 | 0.05226 | 0.23392 |
| zora | sto-3g | decontracted | lih-verify | cepa(3) | -7.9272041200 | -0.0394073657 | 0.05215 | 0.23372 |
| zora | sto-3g | decontracted | lih-verify | acpf | -7.9272669036 | -0.0394701493 | 0.05259 | 0.23437 |
| zora | sto-3g | decontracted | lih-verify | aqcc | -7.9269000037 | -0.0391032493 | 0.04990 | 0.23046 |
| zora | sto-3g | decontracted | lih-verify | ccd | -7.9263848125 | -0.0385880582 | 0.04343 | 0.21317 |
| zora | sto-3g | decontracted | lih-verify | qcisd | -7.9271909942 | -0.0393942398 | - | - |
| zora | sto-3g | decontracted | lih-verify | qcisd(t) | -7.9272713183 | -0.0394745640 | - | - |
| zora | sto-3g | decontracted | lih-verify | ccsd | -7.9271831462 | -0.0393863918 | 0.04901 | 0.21998 |
| zora | sto-3g | decontracted | lih-verify | ccsd(t) | -7.9272695285 | -0.0394727742 | 0.04901 | 0.21998 |
| zora | sto-3g | decontracted | lih-verify | bccd | -7.9271762660 | -0.0393795117 | - | - |
| zora | sto-3g | decontracted | lih-verify | bccd(t) | -7.9272680728 | -0.0394713185 | - | - |
| zora | sto-3g | decontracted | lih-verify | ccsdt | -7.9272894326 | -0.0394926782 | - | - |
| zora | sto-3g | decontracted | lih-verify | ccsdt(q) | -7.9272895644 | -0.0394928100 | - | - |
| zora | sto-3g | decontracted | lih-verify | ccsdtq | -7.9272895610 | -0.0394928066 | - | - |
| zora | sto-3g | decontracted | lih-verify | fci | -7.9272895604 | -0.0394928061 | - | - |
| zora | sto-3g | decontracted | lih-verify | hci | -7.9272893399 | -0.0394925855 | - | - |
| zora | sto-3g | decontracted | lih-verify | casci | -7.8879242106 | -0.0001274562 | 0.00040 | 0.01376 |
| zora | sto-3g | decontracted | lih-verify | casscf | -7.9043477872 | -0.0165510329 | 0.03976 | 0.10124 |
| zora | sto-3g | decontracted | lih-verify | nevpt2 | -7.9231045274 | -0.0353077730 | 0.03976 | 0.10124 |
| zora | sto-3g | decontracted | lih-verify | caspt2 | -7.9239509017 | -0.0361541474 | 0.03976 | 0.10124 |
| zora | sto-3g | decontracted | lih-verify | mrcisd | -7.9267933436 | -0.0389965893 | 0.04701 | 0.21796 |
| zora | sto-3g | decontracted | lih-verify | dmrg | -7.8879242106 | -0.0001274562 | 0.03976 | 0.10124 |
| x2c1e | sto-3g | contracted | lih-verify | hf | -7.8624338021 | 0.0000000000 | - | - |
| x2c1e | sto-3g | contracted | lih-verify | mp2 | -7.8753039112 | -0.0128701091 | 0.01768 | 0.10534 |
| x2c1e | sto-3g | contracted | lih-verify | mp2.5 | -7.8775804699 | -0.0151466678 | 0.01753 | 0.10495 |
| x2c1e | sto-3g | contracted | lih-verify | mp3 | -7.8798570286 | -0.0174232265 | 0.01753 | 0.10495 |
| x2c1e | sto-3g | contracted | lih-verify | mp4(dq) | -7.8815037360 | -0.0190699339 | 0.01753 | 0.10495 |
| x2c1e | sto-3g | contracted | lih-verify | mp4(sdq) | -7.8815690725 | -0.0191352704 | 0.01753 | 0.10495 |
| x2c1e | sto-3g | contracted | lih-verify | mp4 | -7.8815728859 | -0.0191390838 | 0.01753 | 0.10495 |
| x2c1e | sto-3g | contracted | lih-verify | cisd | -7.8828102198 | -0.0203764177 | 0.04448 | 0.13535 |
| x2c1e | sto-3g | contracted | lih-verify | cisd+q | -7.8833326048 | -0.0208988027 | 0.04725 | 0.15029 |
| x2c1e | sto-3g | contracted | lih-verify | lccd | -7.8828095195 | -0.0203757174 | 0.04283 | 0.13326 |
| x2c1e | sto-3g | contracted | lih-verify | lccsd | -7.8833772943 | -0.0209434922 | 0.05170 | 0.15652 |
| x2c1e | sto-3g | contracted | lih-verify | cepa(1) | -7.8828156391 | -0.0203818370 | 0.04728 | 0.15035 |
| x2c1e | sto-3g | contracted | lih-verify | cepa(3) | -7.8828140902 | -0.0203802881 | 0.04728 | 0.15034 |
| x2c1e | sto-3g | contracted | lih-verify | acpf | -7.8830817767 | -0.0206479747 | 0.04927 | 0.15319 |
| x2c1e | sto-3g | contracted | lih-verify | aqcc | -7.8828983844 | -0.0204645823 | 0.04789 | 0.15122 |
| x2c1e | sto-3g | contracted | lih-verify | ccd | -7.8823766586 | -0.0199428565 | 0.04100 | 0.13140 |
| x2c1e | sto-3g | contracted | lih-verify | qcisd | -7.8828132924 | -0.0203794903 | - | - |
| x2c1e | sto-3g | contracted | lih-verify | qcisd(t) | -7.8828213442 | -0.0203875421 | - | - |
| x2c1e | sto-3g | contracted | lih-verify | ccsd | -7.8828130410 | -0.0203792389 | 0.04449 | 0.13540 |
| x2c1e | sto-3g | contracted | lih-verify | ccsd(t) | -7.8828214355 | -0.0203876334 | 0.04449 | 0.13549 |
| x2c1e | sto-3g | contracted | lih-verify | fci | -7.8828235437 | -0.0203897416 | 0.04455 | 0.13563 |
| x2c1e | sto-3g | contracted | lih-verify | hci | -7.8828235436 | -0.0203897415 | - | - |
| x2c1e | sto-3g | contracted | lih-verify | casci | -7.8626962006 | -0.0002623985 | 0.00081 | 0.01936 |
| x2c1e | sto-3g | contracted | lih-verify | nevpt2 | -7.8729264258 | -0.0104926237 | - | - |
| x2c1e | sto-3g | contracted | lih-verify | caspt2 | -7.8754870725 | -0.0130532704 | - | - |
| x2c1e | sto-3g | contracted | lih-verify | mrcisd | -7.8828141894 | -0.0203803873 | 0.04450 | 0.13545 |
| x2c1e | sto-3g | contracted | lih-verify | dmrg | -7.8626962006 | -0.0002623985 | - | - |
| x2c1e | sto-3g | decontracted | lih-verify | hf | -7.8875252695 | 0.0000000000 | - | - |
| x2c1e | sto-3g | decontracted | lih-verify | mp2 | -7.9177106117 | -0.0301853422 | 0.02128 | 0.18167 |
| x2c1e | sto-3g | decontracted | lih-verify | mp2.5 | -7.9207232499 | -0.0331979804 | 0.02106 | 0.18082 |
| x2c1e | sto-3g | decontracted | lih-verify | mp3 | -7.9237358882 | -0.0362106187 | 0.02106 | 0.18082 |
| x2c1e | sto-3g | decontracted | lih-verify | mp4(dq) | -7.9253605130 | -0.0378352435 | 0.02106 | 0.18082 |
| x2c1e | sto-3g | decontracted | lih-verify | mp4(sdq) | -7.9255762119 | -0.0380509424 | 0.02106 | 0.18082 |
| x2c1e | sto-3g | decontracted | lih-verify | mp4 | -7.9256198462 | -0.0380945767 | 0.02106 | 0.18082 |
| x2c1e | sto-3g | decontracted | lih-verify | cisd | -7.9264672840 | -0.0389420145 | 0.04637 | 0.21675 |
| x2c1e | sto-3g | decontracted | lih-verify | cisd+q | -7.9274853034 | -0.0399600339 | 0.04873 | 0.22871 |
| x2c1e | sto-3g | decontracted | lih-verify | lccd | -7.9266270712 | -0.0391018017 | 0.04565 | 0.21598 |
| x2c1e | sto-3g | decontracted | lih-verify | lccsd | -7.9276262853 | -0.0401010158 | 0.05792 | 0.24148 |
| x2c1e | sto-3g | decontracted | lih-verify | cepa(1) | -7.9269698397 | -0.0394445702 | 0.05227 | 0.23393 |
| x2c1e | sto-3g | decontracted | lih-verify | cepa(3) | -7.9269444786 | -0.0394192091 | 0.05215 | 0.23374 |
| x2c1e | sto-3g | decontracted | lih-verify | acpf | -7.9270071882 | -0.0394819187 | 0.05260 | 0.23438 |
| x2c1e | sto-3g | decontracted | lih-verify | aqcc | -7.9266401413 | -0.0391148718 | 0.04990 | 0.23048 |
| x2c1e | sto-3g | decontracted | lih-verify | ccd | -7.9261250130 | -0.0385997435 | 0.04343 | 0.21318 |
| x2c1e | sto-3g | decontracted | lih-verify | qcisd | -7.9269313529 | -0.0394060834 | - | - |
| x2c1e | sto-3g | decontracted | lih-verify | qcisd(t) | -7.9270117126 | -0.0394864431 | - | - |
| x2c1e | sto-3g | decontracted | lih-verify | ccsd | -7.9269235070 | -0.0393982375 | 0.04902 | 0.22000 |
| x2c1e | sto-3g | decontracted | lih-verify | ccsd(t) | -7.9270099268 | -0.0394846573 | 0.04906 | 0.22126 |
| x2c1e | sto-3g | decontracted | lih-verify | fci | -7.9270299694 | -0.0395046999 | 0.04955 | 0.22126 |
| x2c1e | sto-3g | decontracted | lih-verify | hci | -7.9270297238 | -0.0395044543 | - | - |
| x2c1e | sto-3g | decontracted | lih-verify | casci | -7.8876527383 | -0.0001274688 | 0.00040 | 0.01376 |
| x2c1e | sto-3g | decontracted | lih-verify | nevpt2 | -7.9149661749 | -0.0274409054 | - | - |
| x2c1e | sto-3g | decontracted | lih-verify | caspt2 | -7.9178025433 | -0.0302772738 | - | - |
| x2c1e | sto-3g | decontracted | lih-verify | mrcisd | -7.9265334502 | -0.0390081807 | 0.04702 | 0.21797 |
| x2c1e | sto-3g | decontracted | lih-verify | dmrg | -7.8876527383 | -0.0001274688 | - | - |
| x2c1e-snso | sto-3g | contracted | lih-verify | hf | -7.8624338021 | 0.0000000000 | - | - |
| x2c1e-snso | sto-3g | contracted | lih-verify | mp2 | -7.8753039111 | -0.0128701091 | 0.01768 | 0.10534 |
| x2c1e-snso | sto-3g | contracted | lih-verify | mp2.5 | -7.8775804698 | -0.0151466678 | 0.01753 | 0.10495 |
| x2c1e-snso | sto-3g | contracted | lih-verify | mp3 | -7.8798570285 | -0.0174232265 | 0.01753 | 0.10495 |
| x2c1e-snso | sto-3g | contracted | lih-verify | mp4(dq) | -7.8815037359 | -0.0190699338 | 0.01753 | 0.10495 |
| x2c1e-snso | sto-3g | contracted | lih-verify | mp4(sdq) | -7.8815690725 | -0.0191352704 | 0.01753 | 0.10495 |
| x2c1e-snso | sto-3g | contracted | lih-verify | mp4 | -7.8815728858 | -0.0191390837 | 0.01753 | 0.10495 |
| x2c1e-snso | sto-3g | contracted | lih-verify | cisd | -7.8828102197 | -0.0203764177 | 0.04447 | 0.13535 |
| x2c1e-snso | sto-3g | contracted | lih-verify | cisd+q | -7.8833326047 | -0.0208988027 | 0.04725 | 0.15029 |
| x2c1e-snso | sto-3g | contracted | lih-verify | lccd | -7.8828095194 | -0.0203757173 | 0.04283 | 0.13326 |
| x2c1e-snso | sto-3g | contracted | lih-verify | lccsd | -7.8833772942 | -0.0209434922 | 0.05170 | 0.15652 |
| x2c1e-snso | sto-3g | contracted | lih-verify | cepa(1) | -7.8828156390 | -0.0203818369 | 0.04728 | 0.15035 |
| x2c1e-snso | sto-3g | contracted | lih-verify | cepa(3) | -7.8828140904 | -0.0203802883 | 0.04728 | 0.15034 |
| x2c1e-snso | sto-3g | contracted | lih-verify | acpf | -7.8830817766 | -0.0206479746 | 0.04927 | 0.15319 |
| x2c1e-snso | sto-3g | contracted | lih-verify | aqcc | -7.8828983843 | -0.0204645823 | 0.04789 | 0.15122 |
| x2c1e-snso | sto-3g | contracted | lih-verify | ccd | -7.8823766585 | -0.0199428565 | 0.04100 | 0.13140 |
| x2c1e-snso | sto-3g | contracted | lih-verify | qcisd | -7.8828132923 | -0.0203794902 | - | - |
| x2c1e-snso | sto-3g | contracted | lih-verify | qcisd(t) | -7.8828213442 | -0.0203875421 | - | - |
| x2c1e-snso | sto-3g | contracted | lih-verify | ccsd | -7.8828130410 | -0.0203792390 | 0.04449 | 0.13540 |
| x2c1e-snso | sto-3g | contracted | lih-verify | ccsd(t) | -7.8828214354 | -0.0203876333 | 0.04449 | 0.13549 |
| x2c1e-snso | sto-3g | contracted | lih-verify | fci | -7.8828235437 | -0.0203897416 | 0.04455 | 0.13563 |
| x2c1e-snso | sto-3g | contracted | lih-verify | hci | -7.8828235441 | -0.0203897421 | - | - |
| x2c1e-snso | sto-3g | contracted | lih-verify | casci | -7.8626962006 | -0.0002623985 | 0.00081 | 0.01936 |
| x2c1e-snso | sto-3g | contracted | lih-verify | nevpt2 | -7.8729264258 | -0.0104926237 | - | - |
| x2c1e-snso | sto-3g | contracted | lih-verify | caspt2 | -7.8754870724 | -0.0130532704 | - | - |
| x2c1e-snso | sto-3g | contracted | lih-verify | mrcisd | -7.8828141894 | -0.0203803873 | 0.04450 | 0.13545 |
| x2c1e-snso | sto-3g | contracted | lih-verify | dmrg | -7.8626962006 | -0.0002623985 | - | - |
| x2c1e-snso | sto-3g | decontracted | lih-verify | hf | -7.8875252694 | 0.0000000000 | - | - |
| x2c1e-snso | sto-3g | decontracted | lih-verify | mp2 | -7.9177106116 | -0.0301853422 | 0.02128 | 0.18167 |
| x2c1e-snso | sto-3g | decontracted | lih-verify | mp2.5 | -7.9207232499 | -0.0331979804 | 0.02106 | 0.18082 |
| x2c1e-snso | sto-3g | decontracted | lih-verify | mp3 | -7.9237358881 | -0.0362106187 | 0.02106 | 0.18082 |
| x2c1e-snso | sto-3g | decontracted | lih-verify | mp4(dq) | -7.9253605129 | -0.0378352434 | 0.02106 | 0.18082 |
| x2c1e-snso | sto-3g | decontracted | lih-verify | mp4(sdq) | -7.9255762118 | -0.0380509424 | 0.02106 | 0.18082 |
| x2c1e-snso | sto-3g | decontracted | lih-verify | mp4 | -7.9256198461 | -0.0380945766 | 0.02106 | 0.18082 |
| x2c1e-snso | sto-3g | decontracted | lih-verify | cisd | -7.9264672840 | -0.0389420145 | 0.04637 | 0.21675 |
| x2c1e-snso | sto-3g | decontracted | lih-verify | cisd+q | -7.9274853033 | -0.0399600339 | 0.04873 | 0.22871 |
| x2c1e-snso | sto-3g | decontracted | lih-verify | lccd | -7.9266270711 | -0.0391018017 | 0.04565 | 0.21598 |
| x2c1e-snso | sto-3g | decontracted | lih-verify | lccsd | -7.9276262852 | -0.0401010158 | 0.05792 | 0.24148 |
| x2c1e-snso | sto-3g | decontracted | lih-verify | cepa(1) | -7.9269698396 | -0.0394445702 | 0.05227 | 0.23393 |
| x2c1e-snso | sto-3g | decontracted | lih-verify | cepa(3) | -7.9269444908 | -0.0394192214 | 0.05215 | 0.23374 |
| x2c1e-snso | sto-3g | decontracted | lih-verify | acpf | -7.9270071881 | -0.0394819187 | 0.05260 | 0.23438 |
| x2c1e-snso | sto-3g | decontracted | lih-verify | aqcc | -7.9266401413 | -0.0391148718 | 0.04990 | 0.23048 |
| x2c1e-snso | sto-3g | decontracted | lih-verify | ccd | -7.9261250129 | -0.0385997435 | 0.04343 | 0.21318 |
| x2c1e-snso | sto-3g | decontracted | lih-verify | qcisd | -7.9269313528 | -0.0394060834 | - | - |
| x2c1e-snso | sto-3g | decontracted | lih-verify | qcisd(t) | -7.9270117125 | -0.0394864431 | - | - |
| x2c1e-snso | sto-3g | decontracted | lih-verify | ccsd | -7.9269235069 | -0.0393982375 | 0.04902 | 0.22000 |
| x2c1e-snso | sto-3g | decontracted | lih-verify | ccsd(t) | -7.9270099268 | -0.0394846573 | 0.04906 | 0.22126 |
| x2c1e-snso | sto-3g | decontracted | lih-verify | fci | -7.9270299694 | -0.0395046999 | 0.04955 | 0.22126 |
| x2c1e-snso | sto-3g | decontracted | lih-verify | hci | -7.9270297224 | -0.0395044529 | - | - |
| x2c1e-snso | sto-3g | decontracted | lih-verify | casci | -7.8876527383 | -0.0001274688 | 0.00040 | 0.01376 |
| x2c1e-snso | sto-3g | decontracted | lih-verify | nevpt2 | -7.9149661748 | -0.0274409054 | - | - |
| x2c1e-snso | sto-3g | decontracted | lih-verify | caspt2 | -7.9178025432 | -0.0302772738 | - | - |
| x2c1e-snso | sto-3g | decontracted | lih-verify | mrcisd | -7.9265334502 | -0.0390081807 | 0.04702 | 0.21797 |
| x2c1e-snso | sto-3g | decontracted | lih-verify | dmrg | -7.8876527383 | -0.0001274688 | - | - |
| zora-so | sto-3g | contracted | lih-verify | hf | -7.8627025782 | 0.0000000000 | - | - |
| zora-so | sto-3g | contracted | lih-verify | mp2 | -7.8755718793 | -0.0128693011 | 0.01768 | 0.10534 |
| zora-so | sto-3g | contracted | lih-verify | mp2.5 | -7.8778481899 | -0.0151456117 | 0.01752 | 0.10495 |
| zora-so | sto-3g | contracted | lih-verify | mp3 | -7.8801245006 | -0.0174219223 | 0.01752 | 0.10495 |
| zora-so | sto-3g | contracted | lih-verify | mp4(dq) | -7.8817709417 | -0.0190683635 | 0.01752 | 0.10495 |
| zora-so | sto-3g | contracted | lih-verify | mp4(sdq) | -7.8818362570 | -0.0191336788 | 0.01752 | 0.10495 |
| zora-so | sto-3g | contracted | lih-verify | mp4 | -7.8818400697 | -0.0191374914 | 0.01752 | 0.10495 |
| zora-so | sto-3g | contracted | lih-verify | cisd | -7.8830770589 | -0.0203744806 | 0.04447 | 0.13535 |
| zora-so | sto-3g | contracted | lih-verify | cisd+q | -7.8835992843 | -0.0208967060 | 0.04724 | 0.15028 |
| zora-so | sto-3g | contracted | lih-verify | lccd | -7.8830764008 | -0.0203738226 | 0.04283 | 0.13325 |
| zora-so | sto-3g | contracted | lih-verify | lccsd | -7.8836439485 | -0.0209413702 | 0.05169 | 0.15651 |
| zora-so | sto-3g | contracted | lih-verify | cepa(1) | -7.8830824767 | -0.0203798985 | 0.04727 | 0.15034 |
| zora-so | sto-3g | contracted | lih-verify | cepa(3) | -7.8830809286 | -0.0203783504 | 0.04727 | 0.15033 |
| zora-so | sto-3g | contracted | lih-verify | acpf | -7.8833485303 | -0.0206459520 | 0.04926 | 0.15318 |
| zora-so | sto-3g | contracted | lih-verify | aqcc | -7.8831651963 | -0.0204626180 | 0.04788 | 0.15121 |
| zora-so | sto-3g | contracted | lih-verify | ccd | -7.8826436550 | -0.0199410768 | 0.04099 | 0.13140 |
| zora-so | sto-3g | contracted | lih-verify | qcisd | -7.8830801308 | -0.0203775526 | - | - |
| zora-so | sto-3g | contracted | lih-verify | qcisd(t) | -7.8830881806 | -0.0203856024 | - | - |
| zora-so | sto-3g | contracted | lih-verify | ccsd | -7.8830798797 | -0.0203773015 | 0.04448 | 0.13540 |
| zora-so | sto-3g | contracted | lih-verify | ccsd(t) | -7.8830882718 | -0.0203856936 | 0.04448 | 0.13548 |
| zora-so | sto-3g | contracted | lih-verify | fci | -7.8830903796 | -0.0203878013 | 0.04454 | 0.13563 |
| zora-so | sto-3g | contracted | lih-verify | hci | -7.8830903799 | -0.0203878016 | - | - |
| zora-so | sto-3g | contracted | lih-verify | casci | -7.8629648379 | -0.0002622597 | 0.00081 | 0.01935 |
| zora-so | sto-3g | contracted | lih-verify | nevpt2 | -7.8731943915 | -0.0104918132 | - | - |
| zora-so | sto-3g | contracted | lih-verify | caspt2 | -7.8757549151 | -0.0130523369 | - | - |
| zora-so | sto-3g | contracted | lih-verify | mrcisd | -7.8830810270 | -0.0203784488 | 0.04449 | 0.13545 |
| zora-so | sto-3g | contracted | lih-verify | dmrg | -7.8629648379 | -0.0002622597 | - | - |
| zora-so | sto-3g | decontracted | lih-verify | hf | -7.8877967544 | 0.0000000000 | - | - |
| zora-so | sto-3g | decontracted | lih-verify | mp2 | -7.9179727205 | -0.0301759662 | 0.02128 | 0.18165 |
| zora-so | sto-3g | decontracted | lih-verify | mp2.5 | -7.9209844595 | -0.0331877051 | 0.02105 | 0.18080 |
| zora-so | sto-3g | decontracted | lih-verify | mp3 | -7.9239961985 | -0.0361994441 | 0.02105 | 0.18080 |
| zora-so | sto-3g | decontracted | lih-verify | mp4(dq) | -7.9256204443 | -0.0378236899 | 0.02105 | 0.18080 |
| zora-so | sto-3g | decontracted | lih-verify | mp4(sdq) | -7.9258360834 | -0.0380393290 | 0.02105 | 0.18080 |
| zora-so | sto-3g | decontracted | lih-verify | mp4 | -7.9258797011 | -0.0380829468 | 0.02105 | 0.18080 |
| zora-so | sto-3g | decontracted | lih-verify | cisd | -7.9267272136 | -0.0389304592 | 0.04637 | 0.21673 |
| zora-so | sto-3g | decontracted | lih-verify | cisd+q | -7.9277448405 | -0.0399480861 | 0.04872 | 0.22869 |
| zora-so | sto-3g | decontracted | lih-verify | lccd | -7.9268867353 | -0.0390899809 | 0.04565 | 0.21596 |
| zora-so | sto-3g | decontracted | lih-verify | lccsd | -7.9278857358 | -0.0400889814 | 0.05791 | 0.24146 |
| zora-so | sto-3g | decontracted | lih-verify | cepa(1) | -7.9272294532 | -0.0394326988 | 0.05226 | 0.23392 |
| zora-so | sto-3g | decontracted | lih-verify | cepa(3) | -7.9272041192 | -0.0394073648 | 0.05215 | 0.23372 |
| zora-so | sto-3g | decontracted | lih-verify | acpf | -7.9272669037 | -0.0394701493 | 0.05259 | 0.23437 |
| zora-so | sto-3g | decontracted | lih-verify | aqcc | -7.9269000037 | -0.0391032493 | 0.04990 | 0.23046 |
| zora-so | sto-3g | decontracted | lih-verify | ccd | -7.9263848126 | -0.0385880582 | 0.04343 | 0.21317 |
| zora-so | sto-3g | decontracted | lih-verify | qcisd | -7.9271909901 | -0.0393942357 | - | - |
| zora-so | sto-3g | decontracted | lih-verify | qcisd(t) | -7.9272713142 | -0.0394745599 | - | - |
| zora-so | sto-3g | decontracted | lih-verify | ccsd | -7.9271831462 | -0.0393863918 | 0.04901 | 0.21998 |
| zora-so | sto-3g | decontracted | lih-verify | ccsd(t) | -7.9272695291 | -0.0394727747 | 0.04905 | 0.22124 |
| zora-so | sto-3g | decontracted | lih-verify | fci | -7.9272895606 | -0.0394928062 | 0.04954 | 0.22124 |
| zora-so | sto-3g | decontracted | lih-verify | hci | -7.9272892093 | -0.0394924549 | - | - |
| zora-so | sto-3g | decontracted | lih-verify | casci | -7.8879242106 | -0.0001274562 | 0.00040 | 0.01376 |
| zora-so | sto-3g | decontracted | lih-verify | nevpt2 | -7.9152284655 | -0.0274317111 | - | - |
| zora-so | sto-3g | decontracted | lih-verify | caspt2 | -7.9180646392 | -0.0302678848 | - | - |
| zora-so | sto-3g | decontracted | lih-verify | mrcisd | -7.9267933437 | -0.0389965893 | 0.04701 | 0.21796 |
| zora-so | sto-3g | decontracted | lih-verify | dmrg | -7.8879242106 | -0.0001274562 | - | - |
| dc | sto-3g | contracted | lih-verify | hf | -7.8625838180 | 0.0000000000 | - | - |
| dc | sto-3g | contracted | lih-verify | mp2 | -7.8754533857 | -0.0128695677 | 0.01768 | 0.10534 |
| dc | sto-3g | contracted | lih-verify | mp2.5 | -7.8777298314 | -0.0151460134 | 0.01752 | 0.10495 |
| dc | sto-3g | contracted | lih-verify | mp3 | -7.8800062771 | -0.0174224591 | 0.01752 | 0.10495 |
| dc | sto-3g | contracted | lih-verify | mp4(dq) | -7.8816528841 | -0.0190690661 | 0.01752 | 0.10495 |
| dc | sto-3g | contracted | lih-verify | mp4(sdq) | -7.8817182140 | -0.0191343960 | 0.01752 | 0.10495 |
| dc | sto-3g | contracted | lih-verify | mp4 | -7.8817220269 | -0.0191382090 | 0.01752 | 0.10495 |
| dc | sto-3g | contracted | lih-verify | cisd | -7.8829592613 | -0.0203754434 | 0.04447 | 0.13535 |
| dc | sto-3g | contracted | lih-verify | cisd+q | -7.8834815798 | -0.0208977618 | 0.04725 | 0.15029 |
| dc | sto-3g | contracted | lih-verify | lccd | -7.8829585551 | -0.0203747372 | 0.04283 | 0.13325 |
| dc | sto-3g | contracted | lih-verify | lccsd | -7.8835262589 | -0.0209424410 | 0.05170 | 0.15651 |
| dc | sto-3g | contracted | lih-verify | cepa(1) | -7.8829646795 | -0.0203808616 | 0.04728 | 0.15035 |
| dc | sto-3g | contracted | lih-verify | cepa(3) | -7.8829631308 | -0.0203793129 | 0.04727 | 0.15033 |
| dc | sto-3g | contracted | lih-verify | acpf | -7.8832307826 | -0.0206469647 | 0.04927 | 0.15319 |
| dc | sto-3g | contracted | lih-verify | aqcc | -7.8830474146 | -0.0204635966 | 0.04788 | 0.15121 |
| dc | sto-3g | contracted | lih-verify | ccd | -7.8825257451 | -0.0199419271 | 0.04100 | 0.13140 |
| dc | sto-3g | contracted | lih-verify | qcisd | -7.8829623332 | -0.0203785152 | - | - |
| dc | sto-3g | contracted | lih-verify | qcisd(t) | -7.8829703840 | -0.0203865661 | - | - |
| dc | sto-3g | contracted | lih-verify | ccsd | -7.8829620819 | -0.0203782639 | 0.04448 | 0.13540 |
| dc | sto-3g | contracted | lih-verify | ccsd(t) | -7.8829704752 | -0.0203866572 | 0.04449 | 0.13548 |
| dc | sto-3g | contracted | lih-verify | fci | -7.8829725832 | -0.0203887652 | 0.04455 | 0.13563 |
| dc | sto-3g | contracted | lih-verify | hci | -7.8829725833 | -0.0203887653 | - | - |
| dc | sto-3g | contracted | lih-verify | casci | -7.8628461953 | -0.0002623773 | 0.00081 | 0.01936 |
| dc | sto-3g | contracted | lih-verify | casscf | -7.8816894831 | -0.0191056651 | - | - |
| dc | sto-3g | contracted | lih-verify | nevpt2 | -7.8730760255 | -0.0104922075 | - | - |
| dc | sto-3g | contracted | lih-verify | caspt2 | -7.8756365274 | -0.0130527095 | - | - |
| dc | sto-3g | contracted | lih-verify | mrcisd | -7.8829632302 | -0.0203794122 | 0.04450 | 0.13545 |
| dc | sto-3g | contracted | lih-verify | dmrg | -7.8628461953 | -0.0002623773 | - | - |
| dc | sto-3g | decontracted | lih-verify | hf | -7.8876535575 | 0.0000000000 | - | - |
| dc | sto-3g | decontracted | lih-verify | mp2 | -7.9178268172 | -0.0301732597 | 0.02128 | 0.18165 |
| dc | sto-3g | decontracted | lih-verify | mp2.5 | -7.9208388540 | -0.0331852965 | 0.02106 | 0.18080 |
| dc | sto-3g | decontracted | lih-verify | mp3 | -7.9238508908 | -0.0361973332 | 0.02106 | 0.18080 |
| dc | sto-3g | decontracted | lih-verify | mp4(dq) | -7.9254753634 | -0.0378218059 | 0.02106 | 0.18080 |
| dc | sto-3g | decontracted | lih-verify | mp4(sdq) | -7.9256910221 | -0.0380374646 | 0.02106 | 0.18080 |
| dc | sto-3g | decontracted | lih-verify | mp4 | -7.9257346429 | -0.0380810853 | 0.02106 | 0.18080 |
| dc | sto-3g | decontracted | lih-verify | cisd | -7.9265823673 | -0.0389288098 | 0.04637 | 0.21674 |
| dc | sto-3g | decontracted | lih-verify | cisd+q | -7.9276000280 | -0.0399464705 | 0.04873 | 0.22869 |
| dc | sto-3g | decontracted | lih-verify | lccd | -7.9267418078 | -0.0390882503 | 0.04565 | 0.21596 |
| dc | sto-3g | decontracted | lih-verify | lccsd | -7.9277409320 | -0.0400873745 | 0.05792 | 0.24146 |
| dc | sto-3g | decontracted | lih-verify | cepa(1) | -7.9270845880 | -0.0394310305 | 0.05227 | 0.23392 |
| dc | sto-3g | decontracted | lih-verify | cepa(3) | -7.9270592512 | -0.0394056936 | 0.05215 | 0.23373 |
| dc | sto-3g | decontracted | lih-verify | acpf | -7.9271220761 | -0.0394685186 | 0.05260 | 0.23437 |
| dc | sto-3g | decontracted | lih-verify | aqcc | -7.9267551632 | -0.0391016057 | 0.04990 | 0.23046 |
| dc | sto-3g | decontracted | lih-verify | ccd | -7.9262398469 | -0.0385862894 | 0.04343 | 0.21317 |
| dc | sto-3g | decontracted | lih-verify | qcisd | -7.9270461180 | -0.0393925605 | - | - |
| dc | sto-3g | decontracted | lih-verify | qcisd(t) | -7.9271264518 | -0.0394728943 | - | - |
| dc | sto-3g | decontracted | lih-verify | ccsd | -7.9270382730 | -0.0393847155 | 0.04901 | 0.21998 |
| dc | sto-3g | decontracted | lih-verify | ccsd(t) | -7.9271246663 | -0.0394711087 | 0.04906 | 0.22124 |
| dc | sto-3g | decontracted | lih-verify | fci | -7.9271447030 | -0.0394911455 | 0.04955 | 0.22124 |
| dc | sto-3g | decontracted | lih-verify | hci | -7.9271444063 | -0.0394908488 | - | - |
| dc | sto-3g | decontracted | lih-verify | casci | -7.8877810402 | -0.0001274827 | 0.00040 | 0.01376 |
| dc | sto-3g | decontracted | lih-verify | casscf | -7.9042052122 | -0.0165516547 | - | - |
| dc | sto-3g | decontracted | lih-verify | nevpt2 | -7.9150825539 | -0.0274289964 | - | - |
| dc | sto-3g | decontracted | lih-verify | caspt2 | -7.9179187606 | -0.0302652031 | - | - |
| dc | sto-3g | decontracted | lih-verify | mrcisd | -7.9266485031 | -0.0389949456 | 0.04702 | 0.21796 |
| dc | sto-3g | decontracted | lih-verify | dmrg | -7.8877810402 | -0.0001274827 | - | - |
| dcg | sto-3g | contracted | lih-verify | hf | -7.8623136780 | 0.0000000000 | - | - |
| dcg | sto-3g | contracted | lih-verify | mp2 | -7.8754532983 | -0.0128694726 | 0.01768 | 0.10534 |
| dcg | sto-3g | contracted | lih-verify | mp2.5 | -7.8777297112 | -0.0151458854 | 0.01752 | 0.10495 |
| dcg | sto-3g | contracted | lih-verify | mp3 | -7.8800061240 | -0.0174222983 | 0.01752 | 0.10495 |
| dcg | sto-3g | contracted | lih-verify | mp4(dq) | -7.8816527055 | -0.0190688798 | 0.01752 | 0.10495 |
| dcg | sto-3g | contracted | lih-verify | mp4(sdq) | -7.8817180266 | -0.0191342008 | 0.01752 | 0.10495 |
| dcg | sto-3g | contracted | lih-verify | mp4 | -7.8817218402 | -0.0191380145 | 0.01752 | 0.10495 |
| dcg | sto-3g | contracted | lih-verify | cisd | -7.8829592634 | -0.0203754377 | 0.04447 | 0.13535 |
| dcg | sto-3g | contracted | lih-verify | cisd+q | -7.8834816236 | -0.0208977978 | 0.04725 | 0.15029 |
| dcg | sto-3g | contracted | lih-verify | lccd | -7.8829583408 | -0.0203745151 | 0.04283 | 0.13325 |
| dcg | sto-3g | contracted | lih-verify | lccsd | -7.8835263150 | -0.0209424892 | 0.05170 | 0.15652 |
| dcg | sto-3g | contracted | lih-verify | cepa(1) | -7.8829646869 | -0.0203808612 | 0.04728 | 0.15035 |
| dcg | sto-3g | contracted | lih-verify | cepa(3) | -7.8829631385 | -0.0203793128 | 0.04728 | 0.15034 |
| dcg | sto-3g | contracted | lih-verify | acpf | -7.8832308091 | -0.0206469834 | 0.04927 | 0.15319 |
| dcg | sto-3g | contracted | lih-verify | aqcc | -7.8830474253 | -0.0204635995 | 0.04789 | 0.15122 |
| dcg | sto-3g | contracted | lih-verify | ccd | -7.8825255473 | -0.0199417216 | 0.04100 | 0.13140 |
| dcg | sto-3g | contracted | lih-verify | qcisd | -7.8829623413 | -0.0203785156 | - | - |
| dcg | sto-3g | contracted | lih-verify | qcisd(t) | -7.8829703961 | -0.0203865704 | - | - |
| dcg | sto-3g | contracted | lih-verify | ccsd | -7.8829620886 | -0.0203782628 | 0.04448 | 0.13540 |
| dcg | sto-3g | contracted | lih-verify | ccsd(t) | -7.8829704852 | -0.0203866595 | 0.04449 | 0.13548 |
| dcg | sto-3g | contracted | lih-verify | fci | -7.8829725928 | -0.0203887671 | 0.04455 | 0.13563 |
| dcg | sto-3g | contracted | lih-verify | hci | -7.8829725926 | -0.0203887669 | - | - |
| dcg | sto-3g | contracted | lih-verify | casci | -7.8628461867 | -0.0002623610 | 0.00081 | 0.01936 |
| dcg | sto-3g | contracted | lih-verify | casscf | -7.8814220582 | -0.0188382325 | - | - |
| dcg | sto-3g | contracted | lih-verify | nevpt2 | -7.8730760439 | -0.0104922182 | - | - |
| dcg | sto-3g | contracted | lih-verify | caspt2 | -7.8756365856 | -0.0130527599 | - | - |
| dcg | sto-3g | contracted | lih-verify | mrcisd | -7.8829632428 | -0.0203794170 | 0.04450 | 0.13545 |
| dcg | sto-3g | contracted | lih-verify | dmrg | -7.8628461867 | -0.0002623610 | - | - |
| dcg | sto-3g | decontracted | lih-verify | hf | -7.8873973873 | 0.0000000000 | - | - |
| dcg | sto-3g | decontracted | lih-verify | mp2 | -7.9178272729 | -0.0301737243 | 0.02128 | 0.18165 |
| dcg | sto-3g | decontracted | lih-verify | mp2.5 | -7.9208393675 | -0.0331858189 | 0.02106 | 0.18080 |
| dcg | sto-3g | decontracted | lih-verify | mp3 | -7.9238514621 | -0.0361979135 | 0.02106 | 0.18080 |
| dcg | sto-3g | decontracted | lih-verify | mp4(dq) | -7.9254759517 | -0.0378224032 | 0.02106 | 0.18080 |
| dcg | sto-3g | decontracted | lih-verify | mp4(sdq) | -7.9256916452 | -0.0380380966 | 0.02106 | 0.18080 |
| dcg | sto-3g | decontracted | lih-verify | mp4 | -7.9257352675 | -0.0380817190 | 0.02106 | 0.18080 |
| dcg | sto-3g | decontracted | lih-verify | cisd | -7.9265823480 | -0.0389287994 | 0.04637 | 0.21674 |
| dcg | sto-3g | decontracted | lih-verify | cisd+q | -7.9275999611 | -0.0399464125 | 0.04873 | 0.22869 |
| dcg | sto-3g | decontracted | lih-verify | lccd | -7.9267423986 | -0.0390888500 | 0.04565 | 0.21596 |
| dcg | sto-3g | decontracted | lih-verify | lccsd | -7.9277408648 | -0.0400873163 | 0.05792 | 0.24146 |
| dcg | sto-3g | decontracted | lih-verify | cepa(1) | -7.9270845252 | -0.0394309766 | 0.05227 | 0.23392 |
| dcg | sto-3g | decontracted | lih-verify | cepa(3) | -7.9270591885 | -0.0394056400 | 0.05215 | 0.23373 |
| dcg | sto-3g | decontracted | lih-verify | acpf | -7.9271220134 | -0.0394684648 | 0.05260 | 0.23437 |
| dcg | sto-3g | decontracted | lih-verify | aqcc | -7.9267551043 | -0.0391015557 | 0.04990 | 0.23046 |
| dcg | sto-3g | decontracted | lih-verify | ccd | -7.9262404340 | -0.0385868854 | 0.04343 | 0.21317 |
| dcg | sto-3g | decontracted | lih-verify | qcisd | -7.9270460494 | -0.0393925008 | - | - |
| dcg | sto-3g | decontracted | lih-verify | qcisd(t) | -7.9271264036 | -0.0394728551 | - | - |
| dcg | sto-3g | decontracted | lih-verify | ccsd | -7.9270382639 | -0.0393847153 | 0.04901 | 0.21998 |
| dcg | sto-3g | decontracted | lih-verify | ccsd(t) | -7.9271246725 | -0.0394711239 | 0.04906 | 0.22124 |
| dcg | sto-3g | decontracted | lih-verify | fci | -7.9271447119 | -0.0394911633 | 0.04955 | 0.22124 |
| dcg | sto-3g | decontracted | lih-verify | hci | -7.9271443798 | -0.0394908313 | - | - |
| dcg | sto-3g | decontracted | lih-verify | casci | -7.8877810124 | -0.0001274638 | 0.00040 | 0.01376 |
| dcg | sto-3g | decontracted | lih-verify | casscf | -7.9039513578 | -0.0162978092 | - | - |
| dcg | sto-3g | decontracted | lih-verify | nevpt2 | -7.9150829997 | -0.0274294511 | - | - |
| dcg | sto-3g | decontracted | lih-verify | caspt2 | -7.9179192254 | -0.0302656768 | - | - |
| dcg | sto-3g | decontracted | lih-verify | mrcisd | -7.9266484930 | -0.0389949445 | 0.04702 | 0.21796 |
| dcg | sto-3g | decontracted | lih-verify | dmrg | -7.8877810124 | -0.0001274638 | - | - |
| dcb | sto-3g | contracted | lih-verify | hf | -7.8623151833 | 0.0000000000 | - | - |
| dcb | sto-3g | contracted | lih-verify | mp2 | -7.8754532909 | -0.0128694652 | 0.01768 | 0.10534 |
| dcb | sto-3g | contracted | lih-verify | mp2.5 | -7.8777297022 | -0.0151458766 | 0.01752 | 0.10495 |
| dcb | sto-3g | contracted | lih-verify | mp3 | -7.8800061135 | -0.0174222879 | 0.01752 | 0.10495 |
| dcb | sto-3g | contracted | lih-verify | mp4(dq) | -7.8816526934 | -0.0190688678 | 0.01752 | 0.10495 |
| dcb | sto-3g | contracted | lih-verify | mp4(sdq) | -7.8817180144 | -0.0191341888 | 0.01752 | 0.10495 |
| dcb | sto-3g | contracted | lih-verify | mp4 | -7.8817218280 | -0.0191380024 | 0.01752 | 0.10495 |
| dcb | sto-3g | contracted | lih-verify | cisd | -7.8829592633 | -0.0203754377 | 0.04447 | 0.13535 |
| dcb | sto-3g | contracted | lih-verify | cisd+q | -7.8834816214 | -0.0208977958 | 0.04725 | 0.15029 |
| dcb | sto-3g | contracted | lih-verify | lccd | -7.8829583266 | -0.0203745010 | 0.04283 | 0.13325 |
| dcb | sto-3g | contracted | lih-verify | lccsd | -7.8835263125 | -0.0209424869 | 0.05170 | 0.15652 |
| dcb | sto-3g | contracted | lih-verify | cepa(1) | -7.8829646839 | -0.0203808583 | 0.04728 | 0.15036 |
| dcb | sto-3g | contracted | lih-verify | cepa(3) | -7.8829631355 | -0.0203793099 | 0.04728 | 0.15034 |
| dcb | sto-3g | contracted | lih-verify | acpf | -7.8832308063 | -0.0206469807 | 0.04927 | 0.15319 |
| dcb | sto-3g | contracted | lih-verify | aqcc | -7.8830474222 | -0.0204635966 | 0.04789 | 0.15122 |
| dcb | sto-3g | contracted | lih-verify | ccd | -7.8825255339 | -0.0199417083 | 0.04100 | 0.13140 |
| dcb | sto-3g | contracted | lih-verify | qcisd | -7.8829623383 | -0.0203785127 | - | - |
| dcb | sto-3g | contracted | lih-verify | qcisd(t) | -7.8829703931 | -0.0203865675 | - | - |
| dcb | sto-3g | contracted | lih-verify | ccsd | -7.8829620885 | -0.0203782629 | 0.04448 | 0.13540 |
| dcb | sto-3g | contracted | lih-verify | ccsd(t) | -7.8829704851 | -0.0203866595 | 0.04449 | 0.13548 |
| dcb | sto-3g | contracted | lih-verify | fci | -7.8829725927 | -0.0203887671 | 0.04455 | 0.13563 |
| dcb | sto-3g | contracted | lih-verify | hci | -7.8829725926 | -0.0203887670 | - | - |
| dcb | sto-3g | contracted | lih-verify | casci | -7.8628461818 | -0.0002623561 | 0.00081 | 0.01936 |
| dcb | sto-3g | contracted | lih-verify | casscf | -7.8814232022 | -0.0188393766 | - | - |
| dcb | sto-3g | contracted | lih-verify | nevpt2 | -7.8730760271 | -0.0104922015 | - | - |
| dcb | sto-3g | contracted | lih-verify | caspt2 | -7.8756365761 | -0.0130527505 | - | - |
| dcb | sto-3g | contracted | lih-verify | mrcisd | -7.8829632427 | -0.0203794171 | 0.04450 | 0.13545 |
| dcb | sto-3g | contracted | lih-verify | dmrg | -7.8628461818 | -0.0002623561 | - | - |
| dcb | sto-3g | decontracted | lih-verify | hf | -7.8873984273 | 0.0000000000 | - | - |
| dcb | sto-3g | decontracted | lih-verify | mp2 | -7.9178272856 | -0.0301737371 | 0.02128 | 0.18165 |
| dcb | sto-3g | decontracted | lih-verify | mp2.5 | -7.9208393808 | -0.0331858323 | 0.02106 | 0.18080 |
| dcb | sto-3g | decontracted | lih-verify | mp3 | -7.9238514760 | -0.0361979275 | 0.02106 | 0.18080 |
| dcb | sto-3g | decontracted | lih-verify | mp4(dq) | -7.9254759652 | -0.0378224167 | 0.02106 | 0.18080 |
| dcb | sto-3g | decontracted | lih-verify | mp4(sdq) | -7.9256916584 | -0.0380381099 | 0.02106 | 0.18080 |
| dcb | sto-3g | decontracted | lih-verify | mp4 | -7.9257352811 | -0.0380817326 | 0.02106 | 0.18080 |
| dcb | sto-3g | decontracted | lih-verify | cisd | -7.9265823476 | -0.0389287991 | 0.04637 | 0.21674 |
| dcb | sto-3g | decontracted | lih-verify | cisd+q | -7.9275999597 | -0.0399464112 | 0.04873 | 0.22869 |
| dcb | sto-3g | decontracted | lih-verify | lccd | -7.9267424115 | -0.0390888630 | 0.04565 | 0.21596 |
| dcb | sto-3g | decontracted | lih-verify | lccsd | -7.9277408638 | -0.0400873153 | 0.05792 | 0.24146 |
| dcb | sto-3g | decontracted | lih-verify | cepa(1) | -7.9270845232 | -0.0394309746 | 0.05227 | 0.23392 |
| dcb | sto-3g | decontracted | lih-verify | cepa(3) | -7.9270591772 | -0.0394056287 | 0.05215 | 0.23373 |
| dcb | sto-3g | decontracted | lih-verify | acpf | -7.9271220114 | -0.0394684629 | 0.05260 | 0.23437 |
| dcb | sto-3g | decontracted | lih-verify | aqcc | -7.9267551021 | -0.0391015535 | 0.04990 | 0.23046 |
| dcb | sto-3g | decontracted | lih-verify | ccd | -7.9262404468 | -0.0385868983 | 0.04343 | 0.21317 |
| dcb | sto-3g | decontracted | lih-verify | qcisd | -7.9270460476 | -0.0393924991 | - | - |
| dcb | sto-3g | decontracted | lih-verify | qcisd(t) | -7.9271264014 | -0.0394728529 | - | - |
| dcb | sto-3g | decontracted | lih-verify | ccsd | -7.9270382642 | -0.0393847157 | 0.04901 | 0.21998 |
| dcb | sto-3g | decontracted | lih-verify | ccsd(t) | -7.9271246726 | -0.0394711241 | 0.04906 | 0.22124 |
| dcb | sto-3g | decontracted | lih-verify | fci | -7.9271447119 | -0.0394911634 | 0.04955 | 0.22124 |
| dcb | sto-3g | decontracted | lih-verify | hci | -7.9271443462 | -0.0394907976 | - | - |
| dcb | sto-3g | decontracted | lih-verify | casci | -7.8877810122 | -0.0001274637 | 0.00040 | 0.01376 |
| dcb | sto-3g | decontracted | lih-verify | casscf | -7.9039520732 | -0.0162985247 | - | - |
| dcb | sto-3g | decontracted | lih-verify | nevpt2 | -7.9150830160 | -0.0274294675 | - | - |
| dcb | sto-3g | decontracted | lih-verify | caspt2 | -7.9179192407 | -0.0302656922 | - | - |
| dcb | sto-3g | decontracted | lih-verify | mrcisd | -7.9266484937 | -0.0389949451 | 0.04702 | 0.21796 |
| dcb | sto-3g | decontracted | lih-verify | dmrg | -7.8877810122 | -0.0001274637 | - | - |

## Multireference flags (T1 > 0.02, D1 > 0.05, D2 > 0.18, M > 0.10, c0² < 0.90)

- nr / sto-3g / contracted / lih-verify / cisd+q: T1_diagnostic = 0.0277 > 0.02; D2_diagnostic = 0.2154 > 0.18
- nr / sto-3g / contracted / lih-verify / lccd: D2_diagnostic = 0.2112 > 0.18
- nr / sto-3g / contracted / lih-verify / lccsd: T1_diagnostic = 0.0339 > 0.02; D2_diagnostic = 0.2231 > 0.18
- nr / sto-3g / contracted / lih-verify / cepa(1): T1_diagnostic = 0.0277 > 0.02; D2_diagnostic = 0.2155 > 0.18
- nr / sto-3g / contracted / lih-verify / cepa(3): T1_diagnostic = 0.0277 > 0.02; D2_diagnostic = 0.2154 > 0.18
- nr / sto-3g / contracted / lih-verify / acpf: T1_diagnostic = 0.0305 > 0.02; D2_diagnostic = 0.2190 > 0.18
- nr / sto-3g / contracted / lih-verify / aqcc: T1_diagnostic = 0.0285 > 0.02; D2_diagnostic = 0.2166 > 0.18
- nr / sto-3g / contracted / lih-verify / ccd: D2_diagnostic = 0.2064 > 0.18
- nr / sto-3g / decontracted / lih-verify / cisd+q: T1_diagnostic = 0.0262 > 0.02; D2_diagnostic = 0.2103 > 0.18
- nr / sto-3g / decontracted / lih-verify / lccd: D2_diagnostic = 0.2088 > 0.18
- nr / sto-3g / decontracted / lih-verify / lccsd: T1_diagnostic = 0.0379 > 0.02; D1_diagnostic = 0.0535 > 0.05; D2_diagnostic = 0.2267 > 0.18
- nr / sto-3g / decontracted / lih-verify / cepa(1): T1_diagnostic = 0.0306 > 0.02; D2_diagnostic = 0.2171 > 0.18
- nr / sto-3g / decontracted / lih-verify / cepa(3): T1_diagnostic = 0.0305 > 0.02; D2_diagnostic = 0.2168 > 0.18
- nr / sto-3g / decontracted / lih-verify / acpf: T1_diagnostic = 0.0310 > 0.02; D2_diagnostic = 0.2177 > 0.18
- nr / sto-3g / decontracted / lih-verify / aqcc: T1_diagnostic = 0.0277 > 0.02; D2_diagnostic = 0.2126 > 0.18
- nr / sto-3g / decontracted / lih-verify / ccd: D2_diagnostic = 0.2030 > 0.18
- nr / sto-3g / decontracted / lih-verify / ccsd: T1_diagnostic = 0.0214 > 0.02
- nr / sto-3g / decontracted / lih-verify / ccsd(t): T1_diagnostic = 0.0214 > 0.02
- sfx2c1e / sto-3g / contracted / lih-verify / cisd+q: T1_diagnostic = 0.0277 > 0.02; D2_diagnostic = 0.2154 > 0.18
- sfx2c1e / sto-3g / contracted / lih-verify / lccd: D2_diagnostic = 0.2112 > 0.18
- sfx2c1e / sto-3g / contracted / lih-verify / lccsd: T1_diagnostic = 0.0339 > 0.02; D2_diagnostic = 0.2232 > 0.18
- sfx2c1e / sto-3g / contracted / lih-verify / cepa(1): T1_diagnostic = 0.0277 > 0.02; D2_diagnostic = 0.2155 > 0.18
- sfx2c1e / sto-3g / contracted / lih-verify / cepa(3): T1_diagnostic = 0.0277 > 0.02; D2_diagnostic = 0.2155 > 0.18
- sfx2c1e / sto-3g / contracted / lih-verify / acpf: T1_diagnostic = 0.0305 > 0.02; D2_diagnostic = 0.2191 > 0.18
- sfx2c1e / sto-3g / contracted / lih-verify / aqcc: T1_diagnostic = 0.0285 > 0.02; D2_diagnostic = 0.2166 > 0.18
- sfx2c1e / sto-3g / contracted / lih-verify / ccd: D2_diagnostic = 0.2065 > 0.18
- sfx2c1e / sto-3g / decontracted / lih-verify / cisd+q: T1_diagnostic = 0.0262 > 0.02; D2_diagnostic = 0.2103 > 0.18
- sfx2c1e / sto-3g / decontracted / lih-verify / lccd: D2_diagnostic = 0.2088 > 0.18
- sfx2c1e / sto-3g / decontracted / lih-verify / lccsd: T1_diagnostic = 0.0379 > 0.02; D1_diagnostic = 0.0535 > 0.05; D2_diagnostic = 0.2268 > 0.18
- sfx2c1e / sto-3g / decontracted / lih-verify / cepa(1): T1_diagnostic = 0.0306 > 0.02; D2_diagnostic = 0.2171 > 0.18
- sfx2c1e / sto-3g / decontracted / lih-verify / cepa(3): T1_diagnostic = 0.0305 > 0.02; D2_diagnostic = 0.2168 > 0.18
- sfx2c1e / sto-3g / decontracted / lih-verify / acpf: T1_diagnostic = 0.0310 > 0.02; D2_diagnostic = 0.2177 > 0.18
- sfx2c1e / sto-3g / decontracted / lih-verify / aqcc: T1_diagnostic = 0.0277 > 0.02; D2_diagnostic = 0.2126 > 0.18
- sfx2c1e / sto-3g / decontracted / lih-verify / ccd: D2_diagnostic = 0.2030 > 0.18
- sfx2c1e / sto-3g / decontracted / lih-verify / ccsd: T1_diagnostic = 0.0214 > 0.02
- sfx2c1e / sto-3g / decontracted / lih-verify / ccsd(t): T1_diagnostic = 0.0214 > 0.02
- dkh1 / sto-3g / contracted / lih-verify / cisd+q: T1_diagnostic = 0.0277 > 0.02; D2_diagnostic = 0.2154 > 0.18
- dkh1 / sto-3g / contracted / lih-verify / lccd: D2_diagnostic = 0.2112 > 0.18
- dkh1 / sto-3g / contracted / lih-verify / lccsd: T1_diagnostic = 0.0339 > 0.02; D2_diagnostic = 0.2232 > 0.18
- dkh1 / sto-3g / contracted / lih-verify / cepa(1): T1_diagnostic = 0.0277 > 0.02; D2_diagnostic = 0.2155 > 0.18
- dkh1 / sto-3g / contracted / lih-verify / cepa(3): T1_diagnostic = 0.0277 > 0.02; D2_diagnostic = 0.2155 > 0.18
- dkh1 / sto-3g / contracted / lih-verify / acpf: T1_diagnostic = 0.0305 > 0.02; D2_diagnostic = 0.2191 > 0.18
- dkh1 / sto-3g / contracted / lih-verify / aqcc: T1_diagnostic = 0.0285 > 0.02; D2_diagnostic = 0.2166 > 0.18
- dkh1 / sto-3g / contracted / lih-verify / ccd: D2_diagnostic = 0.2065 > 0.18
- dkh1 / sto-3g / decontracted / lih-verify / cisd+q: T1_diagnostic = 0.0262 > 0.02; D2_diagnostic = 0.2103 > 0.18
- dkh1 / sto-3g / decontracted / lih-verify / lccd: D2_diagnostic = 0.2088 > 0.18
- dkh1 / sto-3g / decontracted / lih-verify / lccsd: T1_diagnostic = 0.0379 > 0.02; D1_diagnostic = 0.0535 > 0.05; D2_diagnostic = 0.2268 > 0.18
- dkh1 / sto-3g / decontracted / lih-verify / cepa(1): T1_diagnostic = 0.0306 > 0.02; D2_diagnostic = 0.2171 > 0.18
- dkh1 / sto-3g / decontracted / lih-verify / cepa(3): T1_diagnostic = 0.0305 > 0.02; D2_diagnostic = 0.2168 > 0.18
- dkh1 / sto-3g / decontracted / lih-verify / acpf: T1_diagnostic = 0.0310 > 0.02; D2_diagnostic = 0.2177 > 0.18
- dkh1 / sto-3g / decontracted / lih-verify / aqcc: T1_diagnostic = 0.0277 > 0.02; D2_diagnostic = 0.2126 > 0.18
- dkh1 / sto-3g / decontracted / lih-verify / ccd: D2_diagnostic = 0.2030 > 0.18
- dkh1 / sto-3g / decontracted / lih-verify / ccsd: T1_diagnostic = 0.0214 > 0.02
- dkh1 / sto-3g / decontracted / lih-verify / ccsd(t): T1_diagnostic = 0.0214 > 0.02
- dkh2 / sto-3g / contracted / lih-verify / cisd+q: T1_diagnostic = 0.0277 > 0.02; D2_diagnostic = 0.2154 > 0.18
- dkh2 / sto-3g / contracted / lih-verify / lccd: D2_diagnostic = 0.2112 > 0.18
- dkh2 / sto-3g / contracted / lih-verify / lccsd: T1_diagnostic = 0.0339 > 0.02; D2_diagnostic = 0.2232 > 0.18
- dkh2 / sto-3g / contracted / lih-verify / cepa(1): T1_diagnostic = 0.0277 > 0.02; D2_diagnostic = 0.2155 > 0.18
- dkh2 / sto-3g / contracted / lih-verify / cepa(3): T1_diagnostic = 0.0277 > 0.02; D2_diagnostic = 0.2155 > 0.18
- dkh2 / sto-3g / contracted / lih-verify / acpf: T1_diagnostic = 0.0305 > 0.02; D2_diagnostic = 0.2191 > 0.18
- dkh2 / sto-3g / contracted / lih-verify / aqcc: T1_diagnostic = 0.0285 > 0.02; D2_diagnostic = 0.2166 > 0.18
- dkh2 / sto-3g / contracted / lih-verify / ccd: D2_diagnostic = 0.2065 > 0.18
- dkh2 / sto-3g / decontracted / lih-verify / cisd+q: T1_diagnostic = 0.0262 > 0.02; D2_diagnostic = 0.2103 > 0.18
- dkh2 / sto-3g / decontracted / lih-verify / lccd: D2_diagnostic = 0.2088 > 0.18
- dkh2 / sto-3g / decontracted / lih-verify / lccsd: T1_diagnostic = 0.0379 > 0.02; D1_diagnostic = 0.0535 > 0.05; D2_diagnostic = 0.2268 > 0.18
- dkh2 / sto-3g / decontracted / lih-verify / cepa(1): T1_diagnostic = 0.0306 > 0.02; D2_diagnostic = 0.2171 > 0.18
- dkh2 / sto-3g / decontracted / lih-verify / cepa(3): T1_diagnostic = 0.0305 > 0.02; D2_diagnostic = 0.2168 > 0.18
- dkh2 / sto-3g / decontracted / lih-verify / acpf: T1_diagnostic = 0.0310 > 0.02; D2_diagnostic = 0.2177 > 0.18
- dkh2 / sto-3g / decontracted / lih-verify / aqcc: T1_diagnostic = 0.0277 > 0.02; D2_diagnostic = 0.2126 > 0.18
- dkh2 / sto-3g / decontracted / lih-verify / ccd: D2_diagnostic = 0.2030 > 0.18
- dkh2 / sto-3g / decontracted / lih-verify / ccsd: T1_diagnostic = 0.0214 > 0.02
- dkh2 / sto-3g / decontracted / lih-verify / ccsd(t): T1_diagnostic = 0.0214 > 0.02
- dkh3 / sto-3g / contracted / lih-verify / cisd+q: T1_diagnostic = 0.0277 > 0.02; D2_diagnostic = 0.2154 > 0.18
- dkh3 / sto-3g / contracted / lih-verify / lccd: D2_diagnostic = 0.2112 > 0.18
- dkh3 / sto-3g / contracted / lih-verify / lccsd: T1_diagnostic = 0.0339 > 0.02; D2_diagnostic = 0.2232 > 0.18
- dkh3 / sto-3g / contracted / lih-verify / cepa(1): T1_diagnostic = 0.0277 > 0.02; D2_diagnostic = 0.2155 > 0.18
- dkh3 / sto-3g / contracted / lih-verify / cepa(3): T1_diagnostic = 0.0277 > 0.02; D2_diagnostic = 0.2155 > 0.18
- dkh3 / sto-3g / contracted / lih-verify / acpf: T1_diagnostic = 0.0305 > 0.02; D2_diagnostic = 0.2191 > 0.18
- dkh3 / sto-3g / contracted / lih-verify / aqcc: T1_diagnostic = 0.0285 > 0.02; D2_diagnostic = 0.2166 > 0.18
- dkh3 / sto-3g / contracted / lih-verify / ccd: D2_diagnostic = 0.2065 > 0.18
- dkh3 / sto-3g / decontracted / lih-verify / cisd+q: T1_diagnostic = 0.0262 > 0.02; D2_diagnostic = 0.2103 > 0.18
- dkh3 / sto-3g / decontracted / lih-verify / lccd: D2_diagnostic = 0.2088 > 0.18
- dkh3 / sto-3g / decontracted / lih-verify / lccsd: T1_diagnostic = 0.0379 > 0.02; D1_diagnostic = 0.0535 > 0.05; D2_diagnostic = 0.2268 > 0.18
- dkh3 / sto-3g / decontracted / lih-verify / cepa(1): T1_diagnostic = 0.0306 > 0.02; D2_diagnostic = 0.2171 > 0.18
- dkh3 / sto-3g / decontracted / lih-verify / cepa(3): T1_diagnostic = 0.0305 > 0.02; D2_diagnostic = 0.2168 > 0.18
- dkh3 / sto-3g / decontracted / lih-verify / acpf: T1_diagnostic = 0.0310 > 0.02; D2_diagnostic = 0.2177 > 0.18
- dkh3 / sto-3g / decontracted / lih-verify / aqcc: T1_diagnostic = 0.0277 > 0.02; D2_diagnostic = 0.2126 > 0.18
- dkh3 / sto-3g / decontracted / lih-verify / ccd: D2_diagnostic = 0.2030 > 0.18
- dkh3 / sto-3g / decontracted / lih-verify / ccsd: T1_diagnostic = 0.0214 > 0.02
- dkh3 / sto-3g / decontracted / lih-verify / ccsd(t): T1_diagnostic = 0.0214 > 0.02
- dkh4 / sto-3g / contracted / lih-verify / cisd+q: T1_diagnostic = 0.0277 > 0.02; D2_diagnostic = 0.2154 > 0.18
- dkh4 / sto-3g / contracted / lih-verify / lccd: D2_diagnostic = 0.2112 > 0.18
- dkh4 / sto-3g / contracted / lih-verify / lccsd: T1_diagnostic = 0.0339 > 0.02; D2_diagnostic = 0.2232 > 0.18
- dkh4 / sto-3g / contracted / lih-verify / cepa(1): T1_diagnostic = 0.0277 > 0.02; D2_diagnostic = 0.2155 > 0.18
- dkh4 / sto-3g / contracted / lih-verify / cepa(3): T1_diagnostic = 0.0277 > 0.02; D2_diagnostic = 0.2155 > 0.18
- dkh4 / sto-3g / contracted / lih-verify / acpf: T1_diagnostic = 0.0305 > 0.02; D2_diagnostic = 0.2191 > 0.18
- dkh4 / sto-3g / contracted / lih-verify / aqcc: T1_diagnostic = 0.0285 > 0.02; D2_diagnostic = 0.2166 > 0.18
- dkh4 / sto-3g / contracted / lih-verify / ccd: D2_diagnostic = 0.2065 > 0.18
- dkh4 / sto-3g / decontracted / lih-verify / cisd+q: T1_diagnostic = 0.0262 > 0.02; D2_diagnostic = 0.2103 > 0.18
- dkh4 / sto-3g / decontracted / lih-verify / lccd: D2_diagnostic = 0.2088 > 0.18
- dkh4 / sto-3g / decontracted / lih-verify / lccsd: T1_diagnostic = 0.0379 > 0.02; D1_diagnostic = 0.0535 > 0.05; D2_diagnostic = 0.2268 > 0.18
- dkh4 / sto-3g / decontracted / lih-verify / cepa(1): T1_diagnostic = 0.0306 > 0.02; D2_diagnostic = 0.2171 > 0.18
- dkh4 / sto-3g / decontracted / lih-verify / cepa(3): T1_diagnostic = 0.0305 > 0.02; D2_diagnostic = 0.2168 > 0.18
- dkh4 / sto-3g / decontracted / lih-verify / acpf: T1_diagnostic = 0.0310 > 0.02; D2_diagnostic = 0.2177 > 0.18
- dkh4 / sto-3g / decontracted / lih-verify / aqcc: T1_diagnostic = 0.0277 > 0.02; D2_diagnostic = 0.2126 > 0.18
- dkh4 / sto-3g / decontracted / lih-verify / ccd: D2_diagnostic = 0.2030 > 0.18
- dkh4 / sto-3g / decontracted / lih-verify / ccsd: T1_diagnostic = 0.0214 > 0.02
- dkh4 / sto-3g / decontracted / lih-verify / ccsd(t): T1_diagnostic = 0.0214 > 0.02
- dkh5 / sto-3g / contracted / lih-verify / cisd+q: T1_diagnostic = 0.0277 > 0.02; D2_diagnostic = 0.2154 > 0.18
- dkh5 / sto-3g / contracted / lih-verify / lccd: D2_diagnostic = 0.2112 > 0.18
- dkh5 / sto-3g / contracted / lih-verify / lccsd: T1_diagnostic = 0.0339 > 0.02; D2_diagnostic = 0.2232 > 0.18
- dkh5 / sto-3g / contracted / lih-verify / cepa(1): T1_diagnostic = 0.0277 > 0.02; D2_diagnostic = 0.2155 > 0.18
- dkh5 / sto-3g / contracted / lih-verify / cepa(3): T1_diagnostic = 0.0277 > 0.02; D2_diagnostic = 0.2155 > 0.18
- dkh5 / sto-3g / contracted / lih-verify / acpf: T1_diagnostic = 0.0305 > 0.02; D2_diagnostic = 0.2191 > 0.18
- dkh5 / sto-3g / contracted / lih-verify / aqcc: T1_diagnostic = 0.0285 > 0.02; D2_diagnostic = 0.2166 > 0.18
- dkh5 / sto-3g / contracted / lih-verify / ccd: D2_diagnostic = 0.2065 > 0.18
- dkh5 / sto-3g / decontracted / lih-verify / cisd+q: T1_diagnostic = 0.0262 > 0.02; D2_diagnostic = 0.2103 > 0.18
- dkh5 / sto-3g / decontracted / lih-verify / lccd: D2_diagnostic = 0.2088 > 0.18
- dkh5 / sto-3g / decontracted / lih-verify / lccsd: T1_diagnostic = 0.0379 > 0.02; D1_diagnostic = 0.0535 > 0.05; D2_diagnostic = 0.2268 > 0.18
- dkh5 / sto-3g / decontracted / lih-verify / cepa(1): T1_diagnostic = 0.0306 > 0.02; D2_diagnostic = 0.2171 > 0.18
- dkh5 / sto-3g / decontracted / lih-verify / cepa(3): T1_diagnostic = 0.0305 > 0.02; D2_diagnostic = 0.2168 > 0.18
- dkh5 / sto-3g / decontracted / lih-verify / acpf: T1_diagnostic = 0.0310 > 0.02; D2_diagnostic = 0.2177 > 0.18
- dkh5 / sto-3g / decontracted / lih-verify / aqcc: T1_diagnostic = 0.0277 > 0.02; D2_diagnostic = 0.2126 > 0.18
- dkh5 / sto-3g / decontracted / lih-verify / ccd: D2_diagnostic = 0.2030 > 0.18
- dkh5 / sto-3g / decontracted / lih-verify / ccsd: T1_diagnostic = 0.0214 > 0.02
- dkh5 / sto-3g / decontracted / lih-verify / ccsd(t): T1_diagnostic = 0.0214 > 0.02
- zora / sto-3g / contracted / lih-verify / cisd+q: T1_diagnostic = 0.0277 > 0.02; D2_diagnostic = 0.2154 > 0.18
- zora / sto-3g / contracted / lih-verify / lccd: D2_diagnostic = 0.2112 > 0.18
- zora / sto-3g / contracted / lih-verify / lccsd: T1_diagnostic = 0.0339 > 0.02; D2_diagnostic = 0.2231 > 0.18
- zora / sto-3g / contracted / lih-verify / cepa(1): T1_diagnostic = 0.0277 > 0.02; D2_diagnostic = 0.2155 > 0.18
- zora / sto-3g / contracted / lih-verify / cepa(3): T1_diagnostic = 0.0277 > 0.02; D2_diagnostic = 0.2155 > 0.18
- zora / sto-3g / contracted / lih-verify / acpf: T1_diagnostic = 0.0305 > 0.02; D2_diagnostic = 0.2191 > 0.18
- zora / sto-3g / contracted / lih-verify / aqcc: T1_diagnostic = 0.0285 > 0.02; D2_diagnostic = 0.2166 > 0.18
- zora / sto-3g / contracted / lih-verify / ccd: D2_diagnostic = 0.2064 > 0.18
- zora / sto-3g / decontracted / lih-verify / cisd+q: T1_diagnostic = 0.0262 > 0.02; D2_diagnostic = 0.2103 > 0.18
- zora / sto-3g / decontracted / lih-verify / lccd: D2_diagnostic = 0.2088 > 0.18
- zora / sto-3g / decontracted / lih-verify / lccsd: T1_diagnostic = 0.0379 > 0.02; D1_diagnostic = 0.0535 > 0.05; D2_diagnostic = 0.2268 > 0.18
- zora / sto-3g / decontracted / lih-verify / cepa(1): T1_diagnostic = 0.0306 > 0.02; D2_diagnostic = 0.2171 > 0.18
- zora / sto-3g / decontracted / lih-verify / cepa(3): T1_diagnostic = 0.0305 > 0.02; D2_diagnostic = 0.2168 > 0.18
- zora / sto-3g / decontracted / lih-verify / acpf: T1_diagnostic = 0.0310 > 0.02; D2_diagnostic = 0.2177 > 0.18
- zora / sto-3g / decontracted / lih-verify / aqcc: T1_diagnostic = 0.0277 > 0.02; D2_diagnostic = 0.2126 > 0.18
- zora / sto-3g / decontracted / lih-verify / ccd: D2_diagnostic = 0.2030 > 0.18
- zora / sto-3g / decontracted / lih-verify / ccsd: T1_diagnostic = 0.0214 > 0.02
- zora / sto-3g / decontracted / lih-verify / ccsd(t): T1_diagnostic = 0.0214 > 0.02
- x2c1e / sto-3g / contracted / lih-verify / cisd+q: T1_diagnostic = 0.0277 > 0.02; D2_diagnostic = 0.2154 > 0.18
- x2c1e / sto-3g / contracted / lih-verify / lccd: D2_diagnostic = 0.2112 > 0.18
- x2c1e / sto-3g / contracted / lih-verify / lccsd: T1_diagnostic = 0.0339 > 0.02; D2_diagnostic = 0.2232 > 0.18
- x2c1e / sto-3g / contracted / lih-verify / cepa(1): T1_diagnostic = 0.0277 > 0.02; D2_diagnostic = 0.2155 > 0.18
- x2c1e / sto-3g / contracted / lih-verify / cepa(3): T1_diagnostic = 0.0277 > 0.02; D2_diagnostic = 0.2155 > 0.18
- x2c1e / sto-3g / contracted / lih-verify / acpf: T1_diagnostic = 0.0305 > 0.02; D2_diagnostic = 0.2191 > 0.18
- x2c1e / sto-3g / contracted / lih-verify / aqcc: T1_diagnostic = 0.0285 > 0.02; D2_diagnostic = 0.2166 > 0.18
- x2c1e / sto-3g / contracted / lih-verify / ccd: D2_diagnostic = 0.2065 > 0.18
- x2c1e / sto-3g / decontracted / lih-verify / cisd+q: T1_diagnostic = 0.0262 > 0.02; D2_diagnostic = 0.2103 > 0.18
- x2c1e / sto-3g / decontracted / lih-verify / lccd: D2_diagnostic = 0.2088 > 0.18
- x2c1e / sto-3g / decontracted / lih-verify / lccsd: T1_diagnostic = 0.0379 > 0.02; D1_diagnostic = 0.0535 > 0.05; D2_diagnostic = 0.2268 > 0.18
- x2c1e / sto-3g / decontracted / lih-verify / cepa(1): T1_diagnostic = 0.0306 > 0.02; D2_diagnostic = 0.2171 > 0.18
- x2c1e / sto-3g / decontracted / lih-verify / cepa(3): T1_diagnostic = 0.0305 > 0.02; D2_diagnostic = 0.2168 > 0.18
- x2c1e / sto-3g / decontracted / lih-verify / acpf: T1_diagnostic = 0.0310 > 0.02; D2_diagnostic = 0.2177 > 0.18
- x2c1e / sto-3g / decontracted / lih-verify / aqcc: T1_diagnostic = 0.0277 > 0.02; D2_diagnostic = 0.2126 > 0.18
- x2c1e / sto-3g / decontracted / lih-verify / ccd: D2_diagnostic = 0.2030 > 0.18
- x2c1e-snso / sto-3g / contracted / lih-verify / cisd+q: T1_diagnostic = 0.0277 > 0.02; D2_diagnostic = 0.2154 > 0.18
- x2c1e-snso / sto-3g / contracted / lih-verify / lccd: D2_diagnostic = 0.2112 > 0.18
- x2c1e-snso / sto-3g / contracted / lih-verify / lccsd: T1_diagnostic = 0.0339 > 0.02; D2_diagnostic = 0.2232 > 0.18
- x2c1e-snso / sto-3g / contracted / lih-verify / cepa(1): T1_diagnostic = 0.0277 > 0.02; D2_diagnostic = 0.2155 > 0.18
- x2c1e-snso / sto-3g / contracted / lih-verify / cepa(3): T1_diagnostic = 0.0277 > 0.02; D2_diagnostic = 0.2155 > 0.18
- x2c1e-snso / sto-3g / contracted / lih-verify / acpf: T1_diagnostic = 0.0305 > 0.02; D2_diagnostic = 0.2191 > 0.18
- x2c1e-snso / sto-3g / contracted / lih-verify / aqcc: T1_diagnostic = 0.0285 > 0.02; D2_diagnostic = 0.2166 > 0.18
- x2c1e-snso / sto-3g / contracted / lih-verify / ccd: D2_diagnostic = 0.2065 > 0.18
- x2c1e-snso / sto-3g / decontracted / lih-verify / cisd+q: T1_diagnostic = 0.0262 > 0.02; D2_diagnostic = 0.2103 > 0.18
- x2c1e-snso / sto-3g / decontracted / lih-verify / lccd: D2_diagnostic = 0.2088 > 0.18
- x2c1e-snso / sto-3g / decontracted / lih-verify / lccsd: T1_diagnostic = 0.0379 > 0.02; D1_diagnostic = 0.0535 > 0.05; D2_diagnostic = 0.2268 > 0.18
- x2c1e-snso / sto-3g / decontracted / lih-verify / cepa(1): T1_diagnostic = 0.0306 > 0.02; D2_diagnostic = 0.2171 > 0.18
- x2c1e-snso / sto-3g / decontracted / lih-verify / cepa(3): T1_diagnostic = 0.0305 > 0.02; D2_diagnostic = 0.2168 > 0.18
- x2c1e-snso / sto-3g / decontracted / lih-verify / acpf: T1_diagnostic = 0.0310 > 0.02; D2_diagnostic = 0.2177 > 0.18
- x2c1e-snso / sto-3g / decontracted / lih-verify / aqcc: T1_diagnostic = 0.0277 > 0.02; D2_diagnostic = 0.2126 > 0.18
- x2c1e-snso / sto-3g / decontracted / lih-verify / ccd: D2_diagnostic = 0.2030 > 0.18
- zora-so / sto-3g / contracted / lih-verify / cisd+q: T1_diagnostic = 0.0277 > 0.02; D2_diagnostic = 0.2154 > 0.18
- zora-so / sto-3g / contracted / lih-verify / lccd: D2_diagnostic = 0.2112 > 0.18
- zora-so / sto-3g / contracted / lih-verify / lccsd: T1_diagnostic = 0.0339 > 0.02; D2_diagnostic = 0.2231 > 0.18
- zora-so / sto-3g / contracted / lih-verify / cepa(1): T1_diagnostic = 0.0277 > 0.02; D2_diagnostic = 0.2155 > 0.18
- zora-so / sto-3g / contracted / lih-verify / cepa(3): T1_diagnostic = 0.0277 > 0.02; D2_diagnostic = 0.2155 > 0.18
- zora-so / sto-3g / contracted / lih-verify / acpf: T1_diagnostic = 0.0305 > 0.02; D2_diagnostic = 0.2191 > 0.18
- zora-so / sto-3g / contracted / lih-verify / aqcc: T1_diagnostic = 0.0285 > 0.02; D2_diagnostic = 0.2166 > 0.18
- zora-so / sto-3g / contracted / lih-verify / ccd: D2_diagnostic = 0.2064 > 0.18
- zora-so / sto-3g / decontracted / lih-verify / cisd+q: T1_diagnostic = 0.0262 > 0.02; D2_diagnostic = 0.2103 > 0.18
- zora-so / sto-3g / decontracted / lih-verify / lccd: D2_diagnostic = 0.2088 > 0.18
- zora-so / sto-3g / decontracted / lih-verify / lccsd: T1_diagnostic = 0.0379 > 0.02; D1_diagnostic = 0.0535 > 0.05; D2_diagnostic = 0.2268 > 0.18
- zora-so / sto-3g / decontracted / lih-verify / cepa(1): T1_diagnostic = 0.0306 > 0.02; D2_diagnostic = 0.2171 > 0.18
- zora-so / sto-3g / decontracted / lih-verify / cepa(3): T1_diagnostic = 0.0305 > 0.02; D2_diagnostic = 0.2168 > 0.18
- zora-so / sto-3g / decontracted / lih-verify / acpf: T1_diagnostic = 0.0310 > 0.02; D2_diagnostic = 0.2177 > 0.18
- zora-so / sto-3g / decontracted / lih-verify / aqcc: T1_diagnostic = 0.0277 > 0.02; D2_diagnostic = 0.2126 > 0.18
- zora-so / sto-3g / decontracted / lih-verify / ccd: D2_diagnostic = 0.2030 > 0.18
- dc / sto-3g / contracted / lih-verify / cisd+q: T1_diagnostic = 0.0277 > 0.02; D2_diagnostic = 0.2154 > 0.18
- dc / sto-3g / contracted / lih-verify / lccd: D2_diagnostic = 0.2112 > 0.18
- dc / sto-3g / contracted / lih-verify / lccsd: T1_diagnostic = 0.0339 > 0.02; D2_diagnostic = 0.2232 > 0.18
- dc / sto-3g / contracted / lih-verify / cepa(1): T1_diagnostic = 0.0277 > 0.02; D2_diagnostic = 0.2155 > 0.18
- dc / sto-3g / contracted / lih-verify / cepa(3): T1_diagnostic = 0.0277 > 0.02; D2_diagnostic = 0.2155 > 0.18
- dc / sto-3g / contracted / lih-verify / acpf: T1_diagnostic = 0.0305 > 0.02; D2_diagnostic = 0.2191 > 0.18
- dc / sto-3g / contracted / lih-verify / aqcc: T1_diagnostic = 0.0285 > 0.02; D2_diagnostic = 0.2166 > 0.18
- dc / sto-3g / contracted / lih-verify / ccd: D2_diagnostic = 0.2065 > 0.18
- dc / sto-3g / decontracted / lih-verify / cisd+q: T1_diagnostic = 0.0262 > 0.02; D2_diagnostic = 0.2103 > 0.18
- dc / sto-3g / decontracted / lih-verify / lccd: D2_diagnostic = 0.2088 > 0.18
- dc / sto-3g / decontracted / lih-verify / lccsd: T1_diagnostic = 0.0379 > 0.02; D1_diagnostic = 0.0535 > 0.05; D2_diagnostic = 0.2268 > 0.18
- dc / sto-3g / decontracted / lih-verify / cepa(1): T1_diagnostic = 0.0306 > 0.02; D2_diagnostic = 0.2171 > 0.18
- dc / sto-3g / decontracted / lih-verify / cepa(3): T1_diagnostic = 0.0305 > 0.02; D2_diagnostic = 0.2168 > 0.18
- dc / sto-3g / decontracted / lih-verify / acpf: T1_diagnostic = 0.0310 > 0.02; D2_diagnostic = 0.2177 > 0.18
- dc / sto-3g / decontracted / lih-verify / aqcc: T1_diagnostic = 0.0277 > 0.02; D2_diagnostic = 0.2126 > 0.18
- dc / sto-3g / decontracted / lih-verify / ccd: D2_diagnostic = 0.2030 > 0.18
- dcg / sto-3g / contracted / lih-verify / cisd+q: T1_diagnostic = 0.0277 > 0.02; D2_diagnostic = 0.2154 > 0.18
- dcg / sto-3g / contracted / lih-verify / lccd: D2_diagnostic = 0.2112 > 0.18
- dcg / sto-3g / contracted / lih-verify / lccsd: T1_diagnostic = 0.0339 > 0.02; D2_diagnostic = 0.2232 > 0.18
- dcg / sto-3g / contracted / lih-verify / cepa(1): T1_diagnostic = 0.0277 > 0.02; D2_diagnostic = 0.2155 > 0.18
- dcg / sto-3g / contracted / lih-verify / cepa(3): T1_diagnostic = 0.0277 > 0.02; D2_diagnostic = 0.2155 > 0.18
- dcg / sto-3g / contracted / lih-verify / acpf: T1_diagnostic = 0.0305 > 0.02; D2_diagnostic = 0.2191 > 0.18
- dcg / sto-3g / contracted / lih-verify / aqcc: T1_diagnostic = 0.0286 > 0.02; D2_diagnostic = 0.2166 > 0.18
- dcg / sto-3g / contracted / lih-verify / ccd: D2_diagnostic = 0.2065 > 0.18
- dcg / sto-3g / decontracted / lih-verify / cisd+q: T1_diagnostic = 0.0262 > 0.02; D2_diagnostic = 0.2103 > 0.18
- dcg / sto-3g / decontracted / lih-verify / lccd: D2_diagnostic = 0.2088 > 0.18
- dcg / sto-3g / decontracted / lih-verify / lccsd: T1_diagnostic = 0.0379 > 0.02; D1_diagnostic = 0.0535 > 0.05; D2_diagnostic = 0.2268 > 0.18
- dcg / sto-3g / decontracted / lih-verify / cepa(1): T1_diagnostic = 0.0306 > 0.02; D2_diagnostic = 0.2171 > 0.18
- dcg / sto-3g / decontracted / lih-verify / cepa(3): T1_diagnostic = 0.0305 > 0.02; D2_diagnostic = 0.2168 > 0.18
- dcg / sto-3g / decontracted / lih-verify / acpf: T1_diagnostic = 0.0310 > 0.02; D2_diagnostic = 0.2177 > 0.18
- dcg / sto-3g / decontracted / lih-verify / aqcc: T1_diagnostic = 0.0277 > 0.02; D2_diagnostic = 0.2126 > 0.18
- dcg / sto-3g / decontracted / lih-verify / ccd: D2_diagnostic = 0.2030 > 0.18
- dcb / sto-3g / contracted / lih-verify / cisd+q: T1_diagnostic = 0.0277 > 0.02; D2_diagnostic = 0.2154 > 0.18
- dcb / sto-3g / contracted / lih-verify / lccd: D2_diagnostic = 0.2112 > 0.18
- dcb / sto-3g / contracted / lih-verify / lccsd: T1_diagnostic = 0.0339 > 0.02; D2_diagnostic = 0.2232 > 0.18
- dcb / sto-3g / contracted / lih-verify / cepa(1): T1_diagnostic = 0.0277 > 0.02; D2_diagnostic = 0.2155 > 0.18
- dcb / sto-3g / contracted / lih-verify / cepa(3): T1_diagnostic = 0.0277 > 0.02; D2_diagnostic = 0.2155 > 0.18
- dcb / sto-3g / contracted / lih-verify / acpf: T1_diagnostic = 0.0305 > 0.02; D2_diagnostic = 0.2191 > 0.18
- dcb / sto-3g / contracted / lih-verify / aqcc: T1_diagnostic = 0.0286 > 0.02; D2_diagnostic = 0.2166 > 0.18
- dcb / sto-3g / contracted / lih-verify / ccd: D2_diagnostic = 0.2065 > 0.18
- dcb / sto-3g / decontracted / lih-verify / cisd+q: T1_diagnostic = 0.0262 > 0.02; D2_diagnostic = 0.2103 > 0.18
- dcb / sto-3g / decontracted / lih-verify / lccd: D2_diagnostic = 0.2088 > 0.18
- dcb / sto-3g / decontracted / lih-verify / lccsd: T1_diagnostic = 0.0379 > 0.02; D1_diagnostic = 0.0535 > 0.05; D2_diagnostic = 0.2268 > 0.18
- dcb / sto-3g / decontracted / lih-verify / cepa(1): T1_diagnostic = 0.0306 > 0.02; D2_diagnostic = 0.2171 > 0.18
- dcb / sto-3g / decontracted / lih-verify / cepa(3): T1_diagnostic = 0.0305 > 0.02; D2_diagnostic = 0.2168 > 0.18
- dcb / sto-3g / decontracted / lih-verify / acpf: T1_diagnostic = 0.0310 > 0.02; D2_diagnostic = 0.2177 > 0.18
- dcb / sto-3g / decontracted / lih-verify / aqcc: T1_diagnostic = 0.0277 > 0.02; D2_diagnostic = 0.2126 > 0.18
- dcb / sto-3g / decontracted / lih-verify / ccd: D2_diagnostic = 0.2030 > 0.18
