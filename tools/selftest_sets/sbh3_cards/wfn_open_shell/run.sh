#!/bin/bash
# UHF SbH3+ -> WFX -> spin density on a plane and a cube
set -u
ok=1
n=0

step() { n=$((n+1)); out="step$n.out"; echo "\$ $*"; t0=$(date +%s.%N); "$@" > "$out" 2>&1; rc=$?; t1=$(date +%s.%N); printf "  -> return code %d in %.1f s; output %s\n" "$rc" "$(awk -v a="$t0" -v b="$t1" 'BEGIN{print b-a}')" "$out"; tail -n 25 "$out" | sed "s/^/  | /"; [ $rc -eq 0 ] || ok=0; return 0; }

step catrina-scf sbh3_cation.xyz --method uhf --hamiltonian sfx2c1e --basis x2c-SVPall --wfx --outdir .
step catrina-field plane sbh3_cation_uhf.wfx --plane atoms:1,2,3 --props rho,spin,elf,lol -o open
step catrina-field cube sbh3_cation_uhf.wfx --props spin --spacing 0.3 --formats cube,vti -o open

ls -la > files.txt
if [ $ok = 1 ]; then echo "****CATRINA TERMINATED NORMALLY****"; exit 0; else echo "****CATRINA TERMINATED WITH ERRORS****"; exit 1; fi
