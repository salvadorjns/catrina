"""catrina-external: run a step with another program of the cluster (ORCA, Gaussian) - CATRINA as master of ceremonies.

In an input file a step written as an ``%orca`` or ``%gaussian`` block is given to that program, exactly as
written, with the geometry, cores and memory filled in by CATRINA:

    ! QTAIM                              # optional: CATRINA's QTAIM on the wave function the program wrote
    %orca
      ! CCSD(T) DKH2 cc-pVTZ-DK TightSCF
      %scf
        maxiter 300
      end
    end
    * read

CATRINA loads the program's module (the newest ``orca`` / ``gaussian`` module of the cluster, or the ones named on a
line ``@load intel/2017 mpi/openmpi-4.1.1 orca/6`` inside the block), writes ``<name>_stepN_orca.inp``, runs it
(ORCA with its full path, as its parallel runs need), and reads the final energy, the optimized geometry and the
wave-function file (.gbw, or .fchk through formchk) so that the next steps (``* read``, QTAIM) continue from them.
"""
from __future__ import annotations

import argparse
import json
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path

BOHR = 0.529177210903


def _xyz_block(xyz: Path):
    lines = xyz.read_text().splitlines()
    n = int(lines[0].split()[0])
    return [l.split()[:4] for l in lines[2:2 + n]]


def _shell(cmd, loads, cwd, out):
    pre = "".join(f"module load {m} >/dev/null 2>&1 || {{ echo 'CATRINA: module {m} could not be loaded' >&2; exit 96; }}; "
                  for m in loads)
    # the program's output goes to its own file AND, line by line as it is written, to the job's .log
    import sys
    with open(out, "w") as fh:
        pr = subprocess.Popen(["bash", "-lc", "set -o pipefail; " + pre + cmd], cwd=cwd, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, errors="replace", bufsize=1)
        for line in pr.stdout:
            fh.write(line)
            fh.flush()
            sys.stdout.write(line)
            sys.stdout.flush()
        return pr.wait()


def _newest_module(prefix):
    p = subprocess.run(["bash", "-lc", "type module >/dev/null 2>&1 && module -t avail 2>&1"], capture_output=True,
                       text=True, timeout=300)
    mods = sorted({l.strip().replace("(default)", "").replace("(D)", "").strip()
                   for l in (p.stdout + p.stderr).splitlines() if l.strip().lower().startswith(prefix + "/")},
                  key=lambda m: [int(x) if x.isdigit() else 0 for x in re.split(r"[./_-]", m.split("/", 1)[-1])])
    return mods[-1] if mods else None


def _loads(program, directives):
    loads = []
    for d in directives:
        if d.lower().startswith("@load"):
            loads += d.split()[1:]
    if loads:
        return loads
    exe = {"orca": "orca", "gaussian": "g16"}[program]
    if subprocess.run(["bash", "-lc", f"command -v {exe}"], capture_output=True).returncode == 0:
        return []
    m = _newest_module(program)
    return [m] if m else []


def run_orca(lines, xyz, charge, mult, nprocs, memory_mb, stem, cwd, directives):
    body = [l for l in lines]
    low = "\n".join(body).lower()
    head = []
    if nprocs and nprocs > 1 and "%pal" not in low and "pal" not in re.findall(r"!\s*(\w+)", low):
        head.append(f"%pal nprocs {nprocs} end")
    if memory_mb and "%maxcore" not in low:
        head.append(f"%maxcore {int(0.75 * memory_mb / max(nprocs or 1, 1))}")
    geo = [f"* xyz {charge} {mult}"] + [f"  {a[0]:<3s} {a[1]:>16s} {a[2]:>16s} {a[3]:>16s}" for a in _xyz_block(xyz)] + ["*"]
    inp = cwd / f"{stem}.inp"
    inp.write_text("\n".join(body + head + geo) + "\n")
    loads = _loads("orca", directives)
    rc = _shell(f'ORCA=$(command -v orca) || {{ echo "CATRINA: orca not found" >&2; exit 95; }}; '
                f'"$ORCA" {shlex.quote(inp.name)}', loads, cwd, cwd / f"{stem}.out")
    out = (cwd / f"{stem}.out").read_text(errors="replace")
    e = re.findall(r"FINAL SINGLE POINT ENERGY\s+(-?\d+\.\d+)", out)
    res = {"program": "orca", "modules": loads, "input": inp.name, "output": f"{stem}.out", "return_code": rc,
           "normal_termination": "ORCA TERMINATED NORMALLY" in out, "e_tot": float(e[-1]) if e else None,
           "wavefunction": f"{stem}.gbw" if (cwd / f"{stem}.gbw").exists() else None}
    opt = cwd / f"{stem}.xyz"                 # ORCA writes the last geometry of an optimization here
    res["geometry_file"] = opt.name if opt.exists() and opt.resolve() != xyz.resolve() else xyz.name
    return res


def run_gaussian(lines, xyz, charge, mult, nprocs, memory_mb, stem, cwd, directives):
    route = [l for l in lines if l.strip().startswith("#")]
    other = [l for l in lines if not l.strip().startswith("#") and not l.strip().startswith("%")]
    link0 = [l for l in lines if l.strip().startswith("%")]
    low = " ".join(link0).lower()
    if nprocs and "nproc" not in low:
        link0.append(f"%nprocshared={nprocs}")
    if memory_mb and "%mem" not in low:
        link0.append(f"%mem={int(0.75 * memory_mb)}MB")
    if "%chk" not in low:
        link0.append(f"%chk={stem}.chk")
    if not route:
        raise SystemExit("%gaussian: write the route line (# ...)")
    geo = [f" {a[0]:<3s} {a[1]:>16s} {a[2]:>16s} {a[3]:>16s}" for a in _xyz_block(xyz)]
    title = " ".join(other) if other else f"{stem} (CATRINA)"
    inp = cwd / f"{stem}.gjf"
    inp.write_text("\n".join(link0 + route + ["", title, "", f"{charge} {mult}"] + geo + ["", ""]))
    loads = _loads("gaussian", directives)
    # g16 must exist after the module loads (an empty $G would run nothing and look like success); Gaussian
    # also needs a scratch folder: the job folder unless GAUSS_SCRDIR is set
    rc = _shell("G=$(command -v g16 || command -v g09) || { echo \"CATRINA: neither g16 nor g09 is on PATH after "
                f"loading [{' '.join(loads) or 'no module'}]; Gaussian modules here: $(module -t avail 2>&1 | grep -i "
                "gauss | tr '\\n' ' ')\"; exit 97; }; export GAUSS_SCRDIR=${GAUSS_SCRDIR:-$PWD}; "
                f"echo \"CATRINA: running $G (GAUSS_SCRDIR=$GAUSS_SCRDIR)\"; "
                f"\"$G\" < {shlex.quote(inp.name)} | tee {shlex.quote(stem)}.log && "
                f"formchk {shlex.quote(stem)}.chk {shlex.quote(stem)}.fchk", loads, cwd, cwd / f"{stem}.run.out")
    log = (cwd / f"{stem}.log").read_text(errors="replace") if (cwd / f"{stem}.log").exists() else ""
    e = re.findall(r"SCF Done:\s+E\(\S+\)\s+=\s+(-?\d+\.\d+)", log)
    for pat in (r"CCSD\(T\)=\s*(-?\d+\.\d+D[+-]\d+)", r"E\(CORR\)=\s*(-?\d+\.\d+)", r"EUMP2\s*=\s*(-?\d+\.\d+D[+-]\d+)"):
        m = re.findall(pat, log)
        if m:
            e = [m[-1].replace("D", "E")]
            break
    res = {"program": "gaussian", "modules": loads, "input": inp.name, "output": f"{stem}.log", "return_code": rc,
           "normal_termination": "Normal termination" in log, "e_tot": float(e[-1]) if e else None,
           "wavefunction": f"{stem}.fchk" if (cwd / f"{stem}.fchk").exists() else None}
    geo_out = cwd / f"{stem}_final.xyz"
    try:                                          # last geometry of the log (optimizations)
        import cclib
        d = cclib.io.ccread(str(cwd / f"{stem}.log"))
        from pyscf.data.elements import ELEMENTS
        sy = [ELEMENTS[int(z)] for z in d.atomnos]
        geo_out.write_text(f"{len(sy)}\n{stem} final geometry\n" + "".join(
            f"{s} {x:.10f} {y:.10f} {z:.10f}\n" for s, (x, y, z) in zip(sy, d.atomcoords[-1])))
        res["geometry_file"] = geo_out.name
    except Exception:
        res["geometry_file"] = xyz.name
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(prog="catrina-external", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("program", choices=["orca", "gaussian"])
    ap.add_argument("block", help="file with the lines of the %%orca / %%gaussian block")
    ap.add_argument("xyz", help="geometry (xyz, angstrom)")
    ap.add_argument("--charge", type=int, default=0)
    ap.add_argument("--multiplicity", type=int, default=1)
    ap.add_argument("--nprocs", "--cores", type=int, default=None)
    ap.add_argument("--memory", "--ram", default=None)
    ap.add_argument("--name", required=True, help="stem of the files written (<name>.inp, <name>.out, ...)")
    a = ap.parse_args(argv)
    from catrina.resources import parse_memory
    cwd = Path.cwd()
    raw = Path(a.block).read_text().splitlines()
    directives = [l.strip() for l in raw if l.strip().startswith("@")]
    lines = [l for l in raw if not l.strip().startswith("@")]
    mem = parse_memory(a.memory, "MB") if a.memory else None
    t0 = time.time()
    fn = run_orca if a.program == "orca" else run_gaussian
    res = fn(lines, Path(a.xyz), a.charge, a.multiplicity, a.nprocs, mem, a.name, cwd, directives)
    res["seconds"] = time.time() - t0
    out = {"e_tot": res["e_tot"], "converged": res["normal_termination"], "external": res,
           "geometry": {"optimized_xyz": res["geometry_file"]}}
    (cwd / f"{a.name}_scf.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(res, indent=1))
    if not res["normal_termination"]:
        tail_ = ""
        for f in sorted(Path(a.workdir if hasattr(a, "workdir") else ".").glob("*.run.out")):
            tail_ = " | ".join(l.strip() for l in f.read_text(errors="replace").splitlines()[-4:] if l.strip())
        print(f"catrina-external: {a.program} did not terminate normally (see {res['output']})"
              + (f"; last lines: {tail_}" if tail_ else ""), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
