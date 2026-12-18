#!/bin/bash
# SCF -> WFX/WFN -> planes, cubes and points of every property, in every format
set -u
ok=1
n=0

step() { n=$((n+1)); out="step$n.out"; echo "\$ $*"; t0=$(date +%s.%N); "$@" > "$out" 2>&1; rc=$?; t1=$(date +%s.%N); printf "  -> return code %d in %.1f s; output %s\n" "$rc" "$(awk -v a="$t0" -v b="$t1" 'BEGIN{print b-a}')" "$out"; tail -n 25 "$out" | sed "s/^/  | /"; [ $rc -eq 0 ] || ok=0; return 0; }

step catrina-scf sbh3.xyz --method rhf --hamiltonian sfx2c1e --basis x2c-SVPall --wfx --outdir .
step test -s sbh3_rhf.wfx
step test -s sbh3_rhf.wfn
step catrina-field plane sbh3_rhf.wfx --plane atoms:1,2,3 --props rho,grad,lap,G,K,V,H,elf,lol,rdg,sl2rho,iri,esp,mo:homo,mo:lumo --points 121 --formats npz,csv,vtk,vts,cube,dat -o wfx
step catrina-field plane sbh3_rhf.wfn --plane atoms:2,3,4 --height -0.5 --props rho,lap,elf -o wfn
step catrina-field cube sbh3_rhf.wfx --props rho,elf,esp,mo:homo --spacing 0.25 --formats cube,vti,vtk,dx,xsf,npz -o wfx
step catrina-field points sbh3_rhf.wfx --at '0,0,0;0,0,1.0;0.5,0.5,-0.5' --props rho,grad,lap,G,K,V,H,elf,lol,rdg,sl2rho,iri,esp,mo:homo,mo:lumo --json points.json
step catrina-field points sbh3_scf.molden --at '0,0,1.0' --props rho,lap,elf
step catrina-field integrate wfx_grid_rho.cube
step catrina-field stats wfx_grid_elf.cube
step catrina-field calc 'A - B' A=wfx_grid_rho.cube B=wfx_grid_elf.cube -o diff.cube
step catrina-field convert wfx_grid_rho.cube --to vti -o rho_conv
step catrina-field convert wfx_grid_rho.cube --to dx -o rho_conv
step catrina-field convert wfx_grid_rho.cube --to xsf -o rho_conv
step catrina-field convert wfx_plane.cplane.npz --to vts --prop rho -o plane_conv
step catrina-convert sbh3_rhf.wfx --xyz back.xyz --molden back.molden --container back.json
step catrina-geom sbh3_rhf.wfx

ls -la > files.txt
if [ $ok = 1 ]; then echo "****CATRINA TERMINATED NORMALLY****"; exit 0; else echo "****CATRINA TERMINATED WITH ERRORS****"; exit 1; fi
