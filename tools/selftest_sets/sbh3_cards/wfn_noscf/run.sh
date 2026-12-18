#!/bin/bash
# WFX file used as it is: IBO, natural orbitals, export (no new SCF)
set -u
ok=1
n=0

step() { n=$((n+1)); out="step$n.out"; echo "\$ $*"; t0=$(date +%s.%N); "$@" > "$out" 2>&1; rc=$?; t1=$(date +%s.%N); printf "  -> return code %d in %.1f s; output %s\n" "$rc" "$(awk -v a="$t0" -v b="$t1" 'BEGIN{print b-a}')" "$out"; tail -n 25 "$out" | sed "s/^/  | /"; [ $rc -eq 0 ] || ok=0; return 0; }

step catrina-scf sbh3.xyz --method rhf --hamiltonian sfx2c1e --basis x2c-SVPall --wfx --outdir .
step catrina-scf sbh3_rhf.wfx --basis file --method rhf --no-scf --ibo --wfx --outdir noscf

ls -la > files.txt
if [ $ok = 1 ]; then echo "****CATRINA TERMINATED NORMALLY****"; exit 0; else echo "****CATRINA TERMINATED WITH ERRORS****"; exit 1; fi
