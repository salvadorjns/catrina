#!/bin/bash
# four-component QTAIM -> WFX of the density -> planes and cubes from it
set -u
ok=1
n=0

step() { n=$((n+1)); out="step$n.out"; echo "\$ $*"; t0=$(date +%s.%N); "$@" > "$out" 2>&1; rc=$?; t1=$(date +%s.%N); printf "  -> return code %d in %.1f s; output %s\n" "$rc" "$(awk -v a="$t0" -v b="$t1" 'BEGIN{print b-a}')" "$out"; tail -n 25 "$out" | sed "s/^/  | /"; [ $rc -eq 0 ] || ok=0; return 0; }

step catrina-engine sbh3.xyz --basis x2c-SVPall --wfx-export --wfx-output sbh3_4c.wfx
step catrina-field plane sbh3_4c.wfx --plane atoms:1,2,3 --props rho,lap,elf -o w4c
step catrina-field cube sbh3_4c.wfx --props rho --spacing 0.3 -o w4c

ls -la > files.txt
if [ $ok = 1 ]; then echo "****CATRINA TERMINATED NORMALLY****"; exit 0; else echo "****CATRINA TERMINATED WITH ERRORS****"; exit 1; fi
