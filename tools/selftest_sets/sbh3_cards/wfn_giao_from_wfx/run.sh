#!/bin/bash
# WFX file -> CATRINA computes the GIAO response the file lacks (shieldings, NICS, currents)
set -u
ok=1
n=0

step() { n=$((n+1)); out="step$n.out"; echo "\$ $*"; t0=$(date +%s.%N); "$@" > "$out" 2>&1; rc=$?; t1=$(date +%s.%N); printf "  -> return code %d in %.1f s; output %s\n" "$rc" "$(awk -v a="$t0" -v b="$t1" 'BEGIN{print b-a}')" "$out"; tail -n 25 "$out" | sed "s/^/  | /"; [ $rc -eq 0 ] || ok=0; return 0; }

step catrina-scf sbh3.xyz --method rhf --basis x2c-SVPall --wfx --outdir .
step catrina-scf sbh3_rhf.wfx --basis file --method rhf --nmr --nics 'atoms:1,2|points:0,0,1' --nics-plane atoms:2,3,4 --nics-points 21 --current-density --current-plane atoms:2,3,4 --no-current-animation --outdir giao

ls -la > files.txt
if [ $ok = 1 ]; then echo "****CATRINA TERMINATED NORMALLY****"; exit 0; else echo "****CATRINA TERMINATED WITH ERRORS****"; exit 1; fi
