#!/bin/bash
# Molden file of CATRINA -> starting guess and properties
set -u
ok=1
n=0

step() { n=$((n+1)); out="step$n.out"; echo "\$ $*"; t0=$(date +%s.%N); "$@" > "$out" 2>&1; rc=$?; t1=$(date +%s.%N); printf "  -> return code %d in %.1f s; output %s\n" "$rc" "$(awk -v a="$t0" -v b="$t1" 'BEGIN{print b-a}')" "$out"; tail -n 25 "$out" | sed "s/^/  | /"; [ $rc -eq 0 ] || ok=0; return 0; }

step catrina-scf sbh3.xyz --method rks --xc pbe0 --basis x2c-SVPall --outdir a
step catrina-scf a/sbh3_scf.molden --method rks --xc pbe0 --basis x2c-SVPall --outdir b
step catrina-field plane a/sbh3_scf.molden --props rho,elf --points 61 -o molden

ls -la > files.txt
if [ $ok = 1 ]; then echo "****CATRINA TERMINATED NORMALLY****"; exit 0; else echo "****CATRINA TERMINATED WITH ERRORS****"; exit 1; fi
