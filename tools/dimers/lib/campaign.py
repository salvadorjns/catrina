#!/usr/bin/env python3
"""Bond formation/breaking campaign: the levels of theory, the job scripts, the reference optimization and the
stretched points.  Used by the controller (controller.py) and inside the LSF jobs.

    campaign.py opt DIR            (inside an optimization job) optimize the system of DIR at 4c DC-CCSD(T)
    campaign.py points ROOT SYS    write the stretched points of SYS from its optimized geometry
    campaign.py jobs ROOT          list every job of the campaign that exists now (one per line)
    campaign.py levels             print the levels of theory of one point
    campaign.py harvest ROOT JOB   collect the small result files of a finished job into results/

Every job is a folder with run.sh (LSF script) made of steps; each step leaves .done_<step> when it worked,
.fail_<step> when it ended with an error, and counts its attempts in .tries_<step>.  A job that is sent again
(preempted, killed, out of time) runs only the steps that are not done, so it goes on from the last file that can
be rescued; a step that failed or was killed twice is not tried again (it stays in the inventory as failed, with
its log).  Python >= 3.6, standard library only."""
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import systems as SY  # noqa: E402

DEFAULTS = {
    # bases of the stretched points (contracted ANO-RCC: H-Cm, DZ/TZ with polarization)
    "bases": {"dz": "ano-rcc-vdzp", "tz": "ano-rcc-vtzp"},
    # reference optimization: 4c Dirac-Coulomb CCSD(T), first contracted QZ, then QZ with a virtual cutoff, then TZ
    "opt_levels": [["ano-rcc-vqzp", 0], ["ano-rcc-vqzp", "vc"], ["ano-rcc-vtzp", 0], ["ano-rcc-vtzp", "vc"]],
    "virtual_cutoff": 20.0,         # Eh: spinor correlation drops virtuals above this (2c, 4c; 0 = all)
    # the reference optimizations in a large-memory queue (empty = the queue of the points)
    "opt_queue": "q_16p_256g", "opt_cores": 16, "opt_mem_mb": 235000,
    # large-memory hosts of an ordinary queue (Miztli: q_residual has nodes with 256 GB): LSF picks them with
    # select[maxmem>...] and reserves the memory with rusage; empty queue = not used. The optimizations go to
    # whichever of opt_queue and this one has fewer of them waiting; the high-level jobs below always go here.
    "bigmem": {"queue": "q_residual", "select": "select[maxmem>200000]", "cores": 8, "mem_mb": 235000},
    "bigmem_levels": "^(4c-coulomb|4c-gaunt|4c-breit|4c-qed)$",   # regex of level ids sent to bigmem ...
    "bigmem_bases": ["tz"],                                       # ... in these bases
    # do not wait for the optimizations: a system still optimizing gets its points from the best geometry known
    # (last converged level, else the literature value); when the reference arrives and moved more than
    # provisional_tolerance_A, those points are made again from it (the old ones kept in superseded/)
    "provisional_points": True, "provisional_tolerance_A": 0.01,
    "stretches": [0.0, 0.4, 0.8, 1.2, 1.6, 2.0, 2.4, 2.8],
    "max_tries_step": 2,            # a step that failed or was killed this many times is not tried again
    "max_submits": 12,              # LSF submissions of one job (preemptions not counted)
    "max_determinants": 2000000,    # above this the active space goes to DMRG instead of CASSCF
    "dmrg_bond_dim": 500,
    "xc": "pbe0",
    "fno": 0.0,                     # > 0: MP2 frozen natural orbitals/spinors for MP2/CCSD/CCSD(T) (e.g. 1e-5); 0 = all
    # 3D images: Blender with the engine of ALEBRIJE (cite it) for orbitals, isosurfaces and the current density;
    # 'matplotlib' only if Blender is missing. The film of the current goes with the points and bases listed.
    # redo_finished: an upgrade that brings Blender sends the finished jobs again for the render steps only
    "render": {"engine": "blender", "resolution": "4k", "resolution_stretched": "fhd", "samples": 32, "cube_spacing": 0.15,
               "film_stretches": [0.0], "film_bases": ["tz"], "film_frames": 144, "film_resolution": "fhd",
               "redo_finished": True},
    # magnetic properties of the nonrelativistic SCF states: NMR shieldings, magnetizability, NICS at the bond
    # midpoint and spin-spin couplings (closed shell), spin-spin couplings and hyperfine tensors (open shell)
    "magnetic": True,
    # memory: once two jobs of the same system, basis and level (or level family) have finished, the next ones
    # ask LSF for 1.5 x the most they used + 4 GB (reserved with rusage) instead of the whole large-memory node;
    # a job that needs less than 80 % of the ordinary limit leaves the large-memory hosts. A job killed for memory
    # (TERM_MEMLIMIT) goes again with twice as much (up to the configured value), without losing a try
    "auto_memory": True, "auto_memory_min_mb": 16000,
    # at most this many of our jobs waiting (PEND) per target (points / bigmem): the others are sent to the
    # targets that have room instead of waiting behind them
    "max_pending_per_target": 16,
    # optimizations whose dense spinor CCSD(T) does not fit in memory run with frozen natural spinors (threshold)
    "opt_fno": 1e-4,
    # an optimization pending this many hours in opt_queue is taken back and sent where there is room
    "reroute_pending_opt_hours": 6,
}

SCALAR = ["nr", "sfx2c1e", "dkh2", "dkh4", "zora"]
TWO_C = ["x2c1e", "x2c1e-snso", "zora-so"]
FOUR_C = ["coulomb", "gaunt", "breit"]


def _dump(obj, path, indent=1):
    """json.dump to a temporary file and os.replace: a job killed by its time limit never leaves a cut JSON
    (the energies of a scan, the job list) behind."""
    tmp = "%s.tmp%d" % (path, os.getpid())
    with open(tmp, "w") as fh:
        json.dump(obj, fh, indent=indent)
    os.replace(tmp, path)


def settings(root):
    s = json.loads(json.dumps(DEFAULTS))
    p = os.path.join(root, "settings.json")
    if os.path.exists(p):
        s.update(json.load(open(p)))
    return s


def sysdict(name):
    for s in SY.systems():
        if s["name"] == name:
            return s
    raise KeyError(name)


def point_label(d):
    return "opt" if abs(d) < 1e-9 else ("%.1f" % d)


def levels():
    """The levels of one point and basis: (level id, family, parameter)."""
    out = [("scalar-" + h, "scalar", h) for h in SCALAR]
    out += [("2c-" + h, "2c", h) for h in TWO_C]
    out += [("4c-" + i, "4c", i) for i in FOUR_C]
    out += [("4c-qed", "qed", "breit")]
    return out


def ndet(ne, no, mult, spinor):
    def c(n, k):
        return math.factorial(n) // (math.factorial(k) * math.factorial(n - k)) if 0 <= k <= n else 0
    if spinor:
        return c(no, ne) if ne <= no else 0
    s2 = mult - 1
    na, nb = (ne + s2) // 2, (ne - s2) // 2
    return c(no, na) * c(no, nb)


def q(x):
    return "'" + str(x).replace("'", "'\\''") + "'"


# ------------------------------------------------------------------------------------------- job scripts
HEADER = """#!/bin/bash
# {title}
#BSUB -J {jobname}
#BSUB -q {queue}
#BSUB -n {cores}
#BSUB -R "{rreq}"
#BSUB -M {mem_limit}
#BSUB -o job.%J.out
#BSUB -e job.%J.err
{wall}
cd {dir}
rm -rf catrina_scratch_* 2>/dev/null     # scratch of a run killed before it could clean up (integrals, CC files)
trap 'rm -rf catrina_scratch_* 2>/dev/null' EXIT
trap '' USR1                       # LSF's warning signal is for CATRINA (it saves its checkpoint); the script goes on
source {catrina_home}/catrina-env.sh
export CATRINA_NPROCS={cores} OMP_NUM_THREADS={cores} PYTHONUNBUFFERED=1
MEM={mem_gb}GB
MEMMB=$(( {mem_gb} * 1024 ))
export CATRINA_MEMORY=$MEM
# caches go to the job folder's file system, never to the home directory (whose quota can be full)
export MPLCONFIGDIR="$PWD/.cache/mpl" XDG_CACHE_HOME="$PWD/.cache" NUMBA_CACHE_DIR="$PWD/.cache/numba"
mkdir -p "$MPLCONFIGDIR"
NP={cores}
PY={py}
MAXTRY={max_tries}
echo "job $(basename {dir}) on $(hostname), LSF job ${{LSB_JOBID:-local}}, $(date '+%F %T')" >> history.log
step() {{   # step NAME command...: runs once until it works; a failed or killed step is tried MAXTRY times
    local n=$1; shift
    [ -f .done_$n ] && return 0
    local t; t=$(cat .tries_$n 2>/dev/null || echo 0)
    if [ "$t" -ge "$MAXTRY" ]; then echo "$(date '+%F %T') $n: not tried again ($t attempts)" >> history.log; return 1; fi
    echo $((t + 1)) > .tries_$n
    echo "$n" > .running
    echo "$(date '+%F %T') $n: start (attempt $((t + 1)))" >> history.log
    local T0; T0=$(date +%s)
    if [ "${{CATRINA_DIMERS_FAKE:-0}}" = 1 ] && [ "$n" != opt ]; then echo "fake: $*" > $n.log; sleep 1; true; else "$@" > $n.log 2> $n.err; fi
    local rc=$?
    rm -f .running
    echo "$(date '+%F %T') $n: rc=$rc after $(( $(date +%s) - T0 )) s" >> history.log
    if [ $rc = 0 ]; then touch .done_$n; rm -f .fail_$n; else echo $rc > .fail_$n; fi
    return $rc
}}
"""

FOOTER = """
"$PY" {lib}/campaign.py jobstatus {dir} "${{LSB_JOBID:-local}}" > /dev/null 2>&1
exit 0
"""


def _common(sysd, basis, nprocs="$NP", mem="$MEM"):
    return ["--basis", basis, "--charge", "0", "--multiplicity", str(sysd["mult"]), "--nprocs", nprocs,
            "--memory", mem]


def _cmd(argv):
    return " ".join(a if a.startswith("$") else q(a) for a in argv)


def _res(st):
    """4K at the reference point, resolution_stretched (Full HD) at the stretched ones."""
    r = st.get("render") or {}
    if abs(float(st.get("_stretch", 0.0))) < 1e-9:
        return str(r.get("resolution", "4k"))
    return str(r.get("resolution_stretched", r.get("resolution", "4k")))


def render_args(st):
    """catrina-scf options of the orbital images (Blender when the campaign renders with it)."""
    r = st.get("render") or {}
    if r.get("engine") != "blender":
        return []
    return ["--render", "blender", "--render-resolution", _res(st), "--render-samples", str(int(r.get("samples", 32)))]


def cube_formats(st):
    r = st.get("render") or {}
    if r.get("engine") == "blender":
        return ["--formats", "cube,vti,blender", "--spacing", str(r.get("cube_spacing", 0.15)),
                "--render-resolution", _res(st), "--render-samples", str(int(r.get("samples", 32)))]
    return ["--formats", "cube,vti,png"]


def film_args(st):
    r = st.get("render") or {}
    if r.get("engine") != "blender":
        return []
    a = ["--render", "blender", "--render-resolution", _res(st), "--render-samples", str(int(r.get("samples", 32)))]
    if st.get("_film"):
        a += ["--current-film", "--current-film-frames", str(int(r.get("film_frames", 144))),
              "--current-film-resolution", str(r.get("film_resolution", "fhd"))]
    return a


def level_steps(sysd, family, param, basis, st):
    """[(step name, argv)] of one level; the structure file is mol.xyz in the job folder."""
    S = []
    RA = render_args(st)
    mult = sysd["mult"]
    closed = mult == 1
    SPIN = ",spin" if mult > 1 else ""
    ne, no = sysd["cas"]
    vc = str(st["virtual_cutoff"])
    nat = 2 if sysd["kind"] == "diatomic" else len(SY.geometry(sysd, sysd["q0"]))
    com = _common(sysd, basis)
    plane = "vectors:0,0,0;1,0,0;0,0,1"        # the xz plane: contains the bond (z) axis
    if family in ("scalar", "2c"):
        if family == "scalar":
            hf, ks = ("rhf", "rks") if closed else ("uhf", "uks")
        else:
            hf, ks = "ghf", "gks"
        base = ["catrina-scf", "mol.xyz", "--hamiltonian", param] + com
        S.append(("hf", base + ["--method", hf, "--wfx", "--aim-all", "--bond-analysis", "1,2", "--orbital-images", "5", "--orbital-plane", "vectors:0,0,0;1,0,0;0,0,1"] + RA + ["--outdir", "hf"]))
        if family == "scalar" and param != "zora":
            # induced current density (GIAO): nonrelativistic, or scalar-relativistic (sfX2C, DKH); the current with
            # spin-orbit coupling is the four-component one (step current-4c); none with ZORA or two-component
            S.append(("current", base + ["--method", hf, "--current-density", "--current-plane", plane,
                                         "--no-current-animation", "--outdir", "current"]
                      + (["--current-relativistic"] if param != "nr" else []) + film_args(st)))
        if family == "scalar" and param == "nr" and st.get("magnetic", True):
            mag = (["--nmr", "--magnetizability", "--nics", "atoms:1,2", "--ssc", "all"] if closed
                   else ["--ssc", "all", "--hyperfine", "1,2"])
            S.append(("magnetic", base + ["--method", hf] + mag + ["--outdir", "magnetic"]))
        if family == "scalar" and param == "nr":
            S.append(("iqa", base + ["--method", hf, "--iqa", "qtaim", "--outdir", "iqa"]))
        cut = ["--virtual-cutoff", vc] if family == "2c" else []
        fno = ["--fno", str(st["fno"])] if float(st.get("fno", 0) or 0) > 0 else []
        S.append(("hf-cc", base + ["--method", hf, "--correlation", "mp2,ccsd,ccsd(t)", "--frozen-core", "auto",
                                   "--bond-analysis", "1,2", "--outdir", "cc"] + cut + fno))
        S.append(("dft", base + ["--method", ks, "--xc", st["xc"], "--wfx", "--aim-all", "--bond-analysis", "1,2", "--orbital-images", "5", "--orbital-plane", "vectors:0,0,0;1,0,0;0,0,1"]
                                 + RA + ["--outdir", "dft"]))
        spinor = family == "2c"
        cas = (ne, 2 * no) if spinor else (ne, no)
        if ndet(cas[0], cas[1], mult, spinor) <= st["max_determinants"]:
            mr = "casscf,nevpt2,caspt2"
        else:
            mr = "dmrg"
        S.append(("mr", base + ["--method", hf, "--correlation", mr, "--cas", "%d,%d" % cas, "--frozen-core", "auto",
                                "--dmrg-bond-dim", str(st["dmrg_bond_dim"]), "--bond-analysis", "1,2",
                                "--outdir", "mr"] + cut))
        for src, wfx in (("hf", "hf/mol_%s.wfx" % hf), ("dft", "dft/mol_%s.wfx" % ks)):
            S.append(("fields-" + src, ["catrina-field", "plane", wfx, "--plane", plane,
                                        "--props", "rho,grad,lap,G,K,V,H,elf,lol,rdg,sl2rho,iri,esp" + SPIN, "--formats", "npz,vts,cube,dat,png",
                                        "-o", "fields/%s_xz" % src]))
            S.append(("cube-" + src, ["catrina-field", "cube", wfx, "--props", "rho,lap,elf,lol,rdg,sl2rho"]
                                     + cube_formats(st) + ["-o", "fields/%s" % src]))
        return S
    nfc = str(SY.frozen_core_spinors([a for a, *_ in SY.geometry(sysd, sysd["q0"])]))
    if family == "4c":
        eng = ["catrina-engine", "mol.xyz", "--basis", basis, "--charge", "0", "--multiplicity", str(mult),
               "--dhf-interaction", param, "--nprocs", "$NP", "--memory", "$MEM",
               "--laplacian-plane", "atoms:1,2", "--qtaim-plane", "auto", "--cube-properties", "rho,laplacian,ELF,H",
               "--outdir", "engine"]
        S.append(("dhf-qtaim", eng))
        # the engine's own default budget is 70 % of the node's free memory, not the job's limit: give it the job's
        S.append(("dhf-cc", eng + ["--post-hf", "gmp2,gccsd,gccsd_t", "--post-hf-frozen", nfc,
                                   "--post-hf-virtual-cutoff", vc, "--post-hf-max-memory-mb", "$MEMMB"]))
        cas = (ne, 2 * no)
        mr = "casscf" if ndet(cas[0], cas[1], mult, True) <= st["max_determinants"] else "dmrg"
        S.append(("dhf-mr", eng + ["--post-hf", mr, "--post-hf-cas", "%d,%d" % cas, "--post-hf-frozen", nfc,
                                   "--dmrg-bond-dim", str(st["dmrg_bond_dim"]), "--post-hf-max-memory-mb", "$MEMMB"]))
        base = ["catrina-scf", "mol.xyz", "--method", "dhf", "--interaction", param] + com
        S.append(("dhf", base + ["--wfx", "--aim-all", "--bond-analysis", "1,2", "--orbital-images", "5", "--orbital-plane", "vectors:0,0,0;1,0,0;0,0,1"] + RA + ["--outdir", "dhf"]))
        if closed and param == "coulomb" and st.get("current_4c", True):
            # four-component induced current (RMB, London spinors, spin-orbit to all orders): closed-shell
            # Dirac-Coulomb DHF only; Gaunt/Breit magnetic response does not exist in CATRINA
            S.append(("current-4c", base + ["--current-density", "--current-plane", plane, "--no-current-animation",
                                            "--outdir", "current4c"] + film_args(st)))
        S.append(("dks", ["catrina-scf", "mol.xyz", "--method", "dks", "--xc", st["xc"], "--interaction", param] + com
                  + ["--wfx", "--aim-all", "--bond-analysis", "1,2", "--orbital-images", "5", "--orbital-plane", "vectors:0,0,0;1,0,0;0,0,1"] + RA + ["--outdir", "dks"]))
        for src, wfx in (("dhf", "dhf/mol_dhf_wavefunction/mol_dhf_4c.wfx"),
                         ("dks", "dks/mol_dks_wavefunction/mol_dks_4c.wfx")):
            S.append(("fields-" + src, ["catrina-field", "plane", wfx, "--plane", plane,
                                        "--props", "rho,grad,lap,G,K,V,H,elf,lol,rdg,sl2rho,iri,esp" + SPIN, "--formats", "npz,vts,cube,dat,png",
                                        "-o", "fields/%s_xz" % src]))
            S.append(("cube-" + src, ["catrina-field", "cube", wfx, "--props", "rho,lap,elf,lol,rdg,sl2rho"]
                                     + cube_formats(st) + ["-o", "fields/%s" % src]))
        return S
    # QED: Dirac-Coulomb-Breit + vacuum polarization and self-energy, Fermi nucleus (catrina-scf)
    base = ["catrina-scf", "mol.xyz", "--method", "dhf", "--interaction", param, "--qed", "--nucleus", "fermi"] + com
    S.append(("dhf", base + ["--wfx", "--aim-all", "--bond-analysis", "1,2", "--orbital-images", "5", "--orbital-plane", "vectors:0,0,0;1,0,0;0,0,1"] + RA + ["--outdir", "dhf"]))
    fno = ["--fno", str(st["fno"])] if float(st.get("fno", 0) or 0) > 0 else []
    S.append(("dhf-cc", base + ["--correlation", "mp2,ccsd,ccsd(t)", "--frozen-core", "auto", "--virtual-cutoff", vc,
                                "--bond-analysis", "1,2", "--outdir", "cc"] + fno))
    cas = (ne, 2 * no)
    mr = "casscf" if ndet(cas[0], cas[1], mult, True) <= st["max_determinants"] else "dmrg"
    S.append(("dhf-mr", base + ["--correlation", mr, "--cas", "%d,%d" % cas, "--frozen-core", "auto",
                                "--virtual-cutoff", vc, "--dmrg-bond-dim", str(st["dmrg_bond_dim"]),
                                "--bond-analysis", "1,2", "--outdir", "mr"]))
    S.append(("fields-dhf", ["catrina-field", "plane", "dhf/mol_dhf_wavefunction/mol_dhf_4c.wfx", "--plane", plane,
                             "--props", "rho,grad,lap,G,K,V,H,elf,lol,rdg,sl2rho,iri,esp" + SPIN, "--formats", "npz,vts,cube,dat,png",
                             "-o", "fields/dhf_xz"]))
    S.append(("cube-dhf", ["catrina-field", "cube", "dhf/mol_dhf_wavefunction/mol_dhf_4c.wfx", "--props", "rho,lap,elf,lol,rdg,sl2rho"]
                          + cube_formats(st) + ["-o", "fields/dhf"]))
    return S


def render(cfg, jobdir, title, jobname, body, max_tries=None):
    wall = ""
    if int(cfg.get("wall_minutes", 0) or 0) > 0:
        wall = "#BSUB -W %d\n#BSUB -wa USR1\n#BSUB -wt 10" % int(cfg["wall_minutes"])
    rreq = " ".join(x for x in (cfg.get("select", ""), ("rusage[mem=%d]" % int(cfg["mem_mb"]))
                                                           if cfg.get("select") or cfg.get("reserve") else "",
                                "span[ptile=%d]" % int(cfg["cores"])) if x)
    txt = HEADER.format(title=title, jobname=jobname, queue=cfg["queue"], cores=cfg["cores"], rreq=rreq,
                        mem_limit=cfg["mem_limit"], wall=wall, dir=q(jobdir), catrina_home=q(cfg["catrina_home"]),
                        mem_gb=max(1, int(int(cfg["mem_mb"]) * 0.85 / 1024)), py=q(cfg["py"]),
                        max_tries=max_tries or cfg.get("max_tries_step", 2))
    txt += body + FOOTER.format(lib=q(cfg["lib"]), dir=q(jobdir))
    with open(os.path.join(jobdir, "run.sh"), "w") as fh:
        fh.write(txt)
    os.chmod(os.path.join(jobdir, "run.sh"), 0o755)


def target_cfg(cfg, st, target, mem_mb=None):
    """Queue, cores and memory of a job: 'points' (the campaign's queue), 'opt' (settings opt_queue) or 'bigmem'
    (large-memory hosts of settings bigmem). mem_mb: the memory measured for this kind of job (auto_memory), which
    is then also reserved (rusage), so that LSF puts as many jobs on a node as fit."""
    unit = float(cfg["mem_limit"]) / float(cfg["mem_mb"]) if float(cfg.get("mem_mb", 0) or 0) else 1024.0
    if mem_mb:
        out = target_cfg(cfg, st, target)
        out.update(mem_mb=int(mem_mb), reserve=True)
        if target != "bigmem":
            out["select"] = ""
        out["mem_limit"] = int(out["mem_mb"] * unit)
        return out
    if target == "opt" and st.get("opt_queue"):
        out = dict(cfg, queue=st["opt_queue"], cores=int(st.get("opt_cores") or cfg["cores"]),
                   mem_mb=int(st.get("opt_mem_mb") or cfg["mem_mb"]), select="")
    elif target == "bigmem" and (st.get("bigmem") or {}).get("queue"):
        b = st["bigmem"]
        out = dict(cfg, queue=b["queue"], cores=int(b.get("cores") or cfg["cores"]),
                   mem_mb=int(b.get("mem_mb") or cfg["mem_mb"]), select=b.get("select", ""))
    else:
        return dict(cfg, select="")
    out["mem_limit"] = int(out["mem_mb"] * unit)
    return out


def level_target(st, bkey, lid):
    """'bigmem' for the high-level jobs (settings bigmem_levels, bigmem_bases), else 'points'."""
    if not (st.get("bigmem") or {}).get("queue"):
        return "points"
    if bkey in (st.get("bigmem_bases") or []) and re.search(st.get("bigmem_levels") or "$^", lid):
        return "bigmem"
    return "points"


def write_level_job(root, cfg, st, sysd, label, bkey, lev, target=None, mem_mb=None):
    lid, fam, par = lev
    pdir = os.path.join(root, sysd["name"], "%s-%s" % (sysd["name"], label))
    jdir = os.path.join(pdir, "%s_%s" % (bkey, lid))
    os.makedirs(jdir, exist_ok=True)
    shutil.copy(os.path.join(pdir, "geometry.xyz"), os.path.join(jdir, "mol.xyz"))
    r = st.get("render") or {}
    try:
        stretch = float(json.load(open(os.path.join(pdir, "point.json"))).get("stretch_A", -1))
    except (OSError, ValueError):
        stretch = -1.0
    film = (any(abs(stretch - float(x)) < 1e-6 for x in r.get("film_stretches", [0.0]))
            and bkey in r.get("film_bases", ["tz"]))
    st = dict(st, _film=film, _stretch=stretch if stretch >= 0 else 0.0)
    steps = level_steps(sysd, fam, par, st["bases"][bkey], st)
    engine = r.get("engine", "matplotlib")
    old = {}
    try:
        old = json.load(open(os.path.join(jdir, "job.json")))
    except (OSError, ValueError):
        pass
    extras = [tuple(x) for x in old.get("extras", [])]          # render steps of a job finished before Blender
    if engine == "blender" and old and old.get("render_engine") != "blender" and r.get("redo_finished", True):
        extras = blender_extras(jdir, steps, st)
    names = {n for n, _ in steps}
    steps = steps + [(n, list(a)) for n, a in extras if n not in names]
    body = "".join("step %s %s\n" % (n, _cmd(a)) for n, a in steps)
    json.dump({"steps": [n for n, _ in steps], "system": sysd["name"], "point": label, "basis": st["bases"][bkey],
               "basis_key": bkey, "level": lid, "render_engine": engine, "film": film,
               "extras": [list(x) for x in extras]},
              open(os.path.join(jdir, "job.json"), "w"), indent=1)
    cfg = target_cfg(cfg, st, target or level_target(st, bkey, lid), mem_mb=mem_mb)
    render(cfg, jdir, "%s %s %s %s" % (sysd["name"], label, st["bases"][bkey], lid),
           "cd_%s_%s_%s_%s" % (sysd["name"], label, bkey, lid), body)
    return jdir


SCF_STEPS = ("hf", "dft", "dhf", "dks")


def blender_extras(jdir, steps, st):
    """Steps that a job finished before the Blender build needs for its 3D images: the SCF again from its
    checkpoint (a few iterations) for the orbitals, the isosurfaces of the cubes already written, and the current
    density again with its Blender still (and film). The other results of the finished steps are kept."""
    done = {n for n, _ in steps if os.path.exists(os.path.join(jdir, ".done_" + n))}
    out = []
    for n, a in steps:
        if n not in done:
            continue
        if n in SCF_STEPS and a and a[0] == "catrina-scf":
            od = a[a.index("--outdir") + 1] if "--outdir" in a else "."
            meth = a[a.index("--method") + 1] if "--method" in a else n
            keep, i = [], 0
            drop1 = {"--wfx", "--aim-all"}
            drop2 = {"--bond-analysis", "--outdir", "--orbital-images", "--orbital-plane", "--render",
                     "--render-resolution", "--render-samples"}
            while i < len(a):
                if a[i] in drop1:
                    i += 1
                elif a[i] in drop2:
                    i += 2
                else:
                    keep.append(a[i])
                    i += 1
            ck = "%s/mol_%s.cchk" % (od, meth)
            out.append(("blender-" + n, keep + ["--guess-from", ck, "--orbital-images", "5", "--orbital-plane",
                                               "vectors:0,0,0;1,0,0;0,0,1"] + render_args(st)
                        + ["--outdir", "blender-" + od]))
        elif n == "current":
            out.append(("blender-current", _strip_render(a) + film_args(st)))
        elif n == "current-4c":
            out.append(("blender-current4c", _strip_render(a) + film_args(st)))
    if any(n.startswith("cube-") for n in done):
        r = st.get("render") or {}
        out.append(("blender-cubes", ["catrina-field", "render", "--engine", "blender", "fields",
                                      "--render-resolution", _res(st),
                                      "--render-samples", str(int(r.get("samples", 32)))]))
    return out


def _strip_render(a):
    out, i = [], 0
    flags1 = {"--current-film"}
    flags2 = {"--render", "--render-resolution", "--render-samples", "--current-film-frames", "--current-film-resolution"}
    while i < len(a):
        if a[i] in flags1:
            i += 1
        elif a[i] in flags2:
            i += 2
        else:
            out.append(a[i])
            i += 1
    return out


def write_opt_job(root, cfg, sysd, target="opt"):
    jdir = os.path.join(root, sysd["name"], "%s-opt" % sysd["name"], "optimization")
    os.makedirs(jdir, exist_ok=True)
    with open(os.path.join(jdir, "start.xyz"), "w") as fh:
        fh.write(SY.xyz_text(sysd, sysd["q0"], 0.0, "%s starting geometry (%s)" % (sysd["name"], sysd["source"])))
    json.dump({"steps": ["opt"], "system": sysd["name"], "point": "opt", "level": "optimization 4c DC-CCSD(T)",
               "max_tries": 40},
              open(os.path.join(jdir, "job.json"), "w"), indent=1)
    st = settings(root)
    # the reference optimization needs much more memory than the points (4c CCSD(T) in QZ: >130 GB for N2):
    # its own queue (opt_queue) or the large-memory hosts (bigmem)
    cfg = target_cfg(cfg, st, target)
    render(cfg, jdir, "%s reference optimization: 4c Dirac-Coulomb CCSD(T), QZ then TZ" % sysd["name"],
           "cd_%s_opt" % sysd["name"], "step opt \"$PY\" %s opt %s\n" % (q(os.path.join(cfg["lib"], "campaign.py")),
                                                                        q(jdir)), max_tries=40)
    return jdir


# ------------------------------------------------------------------------------------------- the optimization
E_RE = re.compile(r"correlation CCSD\(T\): .*E\(total\) = (-?\d+\.\d+)")


def kb_tag(sysd):
    """Prefix of the cached 4c energies and levels of systems with atoms beyond Zn: from build e50f813+1 the 4c SCF
    replaces the contracted shell sets that fail restricted kinetic balance by their primitives (contracted
    ANO-RCC put the 1s of Sb 65 Eh below the exact Dirac level), so energies made before are not reused."""
    # the nuclear charges from systems.py (standard library): importing PySCF here took ~25 s of CPU on the
    # login node, and Miztli's login node killed the upgrade that did it
    syms = [a[0] if isinstance(a, (list, tuple)) else str(a).split()[0] for a in sysd.get("atoms", [])]
    return "kb1|" if any(SY.Z.get(s, 0) > 30 for s in syms) else ""


def _energy(jdir, sysd, qv, basis, vc, st):
    """4c DC-CCSD(T) energy at internal coordinates qv; cached in energies.json (key: basis, cutoff, geometry)."""
    db_p = os.path.join(jdir, "energies.json")
    db = json.load(open(db_p)) if os.path.exists(db_p) else {}
    key = kb_tag(sysd) + "%s|%g|" % (basis, vc) + ",".join("%s=%.6f" % (k, qv[k]) for k in sorted(qv))
    if key in db:
        return db[key]
    h = hashlib.sha1(key.encode()).hexdigest()[:10]
    edir = os.path.join(jdir, "points", h)
    os.makedirs(edir, exist_ok=True)
    with open(os.path.join(edir, "mol.xyz"), "w") as fh:
        fh.write(SY.xyz_text(sysd, qv, 0.0, key))
    if os.environ.get("CATRINA_DIMERS_FAKE") == "1":                     # controller self-test: a model surface
        e = sum((qv[k] - sysd["q0"][k] * 0.98) ** 2 * (2.0 if k.startswith("r") or k == "R" else 1e-3)
                for k in qv) - 100.0
    else:
        nprocs = os.environ.get("CATRINA_NPROCS", "8")
        mem = os.environ.get("CATRINA_OPT_MEMORY", "")
        argv = ["catrina-scf", "mol.xyz", "--method", "dhf", "--basis", basis, "--charge", "0",
                "--multiplicity", str(sysd["mult"]), "--correlation", "ccsd(t)", "--frozen-core", "auto",
                "--wfx", "--nprocs", nprocs, "--outdir", "."]
        if vc:
            argv += ["--virtual-cutoff", str(vc)]
        if float(st.get("fno", 0) or 0) > 0:
            argv += ["--fno", str(st["fno"])]
        if mem:
            argv += ["--memory", mem]
        pref = kb_tag(sysd) + "%s|%g|" % (basis, vc)
        known = sorted(k for k in db if k.startswith(pref) and "|fno=" in k)
        if known and "--fno" not in argv:
            # earlier points of this level needed frozen natural spinors: the same threshold from the start
            fno0 = known[-1].split("|fno=")[1]
            if key + "|fno=" + fno0 in db:
                return db[key + "|fno=" + fno0]
            argv += ["--fno", fno0]
            key = key + "|fno=" + fno0
        with open(os.path.join(edir, "run.log"), "w") as lo, open(os.path.join(edir, "run.err"), "w") as le:
            rc = subprocess.call(argv, cwd=edir, stdout=lo, stderr=le)
        txt = open(os.path.join(edir, "run.log")).read()
        m = E_RE.findall(txt)
        for fno in (float(st.get("opt_fno", 1e-4)), 10 * float(st.get("opt_fno", 1e-4))):
            if not ((rc != 0 or not m) and "correlation needs about" in txt.split("=== the correlation")[-1]):
                break
            # the dense spinor CCSD(T) does not fit (Sb2 TZ: 1.9 TB, ethane QZ: 6.9 TB for 200 GB): frozen natural
            # spinors (occupation threshold opt_fno = 1e-4, then 1e-3) shrink the virtual space; the energy is
            # cached under its own key, and every point of a level gets the same threshold (each fails alike)
            db = json.load(open(db_p)) if os.path.exists(db_p) else {}
            kf = key.split("|fno=")[0] + "|fno=%g" % fno
            if kf in db:
                return db[kf]
            argv = [a for i, a in enumerate(argv) if a != "--fno" and (i == 0 or argv[i - 1] != "--fno")]
            argv += ["--fno", str(fno)]
            with open(os.path.join(edir, "run.log"), "a") as lo, open(os.path.join(edir, "run.err"), "a") as le:
                lo.write("\n=== the correlation did not fit in memory: again with frozen natural spinors (--fno %g)\n"
                         % fno)
                lo.flush()
                rc = subprocess.call(argv, cwd=edir, stdout=lo, stderr=le)
            txt = open(os.path.join(edir, "run.log")).read()
            m = E_RE.findall(txt)
            key = kf
        if rc != 0 or not m:
            tail = [x for x in txt.splitlines() if x.strip()][-1:] or [""]
            raise RuntimeError("CCSD(T) energy not obtained (rc %s) in %s: %s" % (rc, edir, tail[0][:200]))
        e = float(m[-1])
    db = json.load(open(db_p)) if os.path.exists(db_p) else {}
    db[key] = e
    _dump(db, db_p)
    return e


def optimize(jdir):
    """Newton on the symmetric internal coordinates (central differences, diagonal Hessian), every energy cached:
    an interrupted optimization goes on from the energies it already has.  Levels (basis, cutoff) from settings:
    a level is abandoned after two failed energies or three interrupted attempts."""
    root = os.path.dirname(os.path.dirname(os.path.dirname(jdir)))
    st = settings(root)
    meta = json.load(open(os.path.join(jdir, "job.json")))
    sysd = sysdict(meta["system"])
    steps = SY.coordinate_steps(sysd)
    lst_p = os.path.join(jdir, "levels.json")
    lst = json.load(open(lst_p)) if os.path.exists(lst_p) else {}
    log = open(os.path.join(jdir, "optimization.log"), "a")

    def say(s):
        log.write("%s %s\n" % (time.strftime("%F %T"), s))
        log.flush()
    db_p = os.path.join(jdir, "energies.json")
    for basis, vc in st["opt_levels"]:
        vcv = float(st["virtual_cutoff"]) if vc == "vc" else float(vc)
        lk = kb_tag(sysd) + "%s|%g" % (basis, vcv)
        L = lst.setdefault(lk, {"starts": 0, "stalled": 0, "failures": 0, "state": "open"})
        if L["state"] == "failed":
            continue
        if L["state"] == "converged":
            return finish_opt(jdir, sysd, L, basis, vcv)
        # a job killed in the middle of an energy (memory, time, node) comes back here: three returns in a row
        # without one new energy of this level and the level is abandoned
        have = sum(1 for k in (json.load(open(db_p)) if os.path.exists(db_p) else {}) if k.startswith(lk + "|"))
        L["stalled"] = L["stalled"] + 1 if (L["starts"] and have == L.get("energies_at_start", -1)) else 0
        L["starts"] += 1
        L["energies_at_start"] = have
        if L["stalled"] >= 3:
            L["state"] = "failed"; L["why"] = "interrupted three times without a new energy (memory or time limit?)"
        _dump(lst, lst_p)
        while L["state"] == "open":
            qv = dict(L.get("q") or sysd["q0"])
            say("level %s: start from %s" % (lk, qv))
            try:
                for it in range(L.get("iterations", 0) + 1, 16):
                    e0 = _energy(jdir, sysd, qv, basis, vcv, st)
                    big = 0.0
                    for k in sorted(qv):
                        h, cap = steps[k]
                        qp, qm = dict(qv), dict(qv)
                        qp[k] += h; qm[k] -= h
                        ep = _energy(jdir, sysd, qp, basis, vcv, st)
                        em = _energy(jdir, sysd, qm, basis, vcv, st)
                        g = (ep - em) / (2 * h)
                        H = (ep - 2 * e0 + em) / h ** 2
                        dx = -g / H if H > 0 else -math.copysign(cap / 2, g)
                        dx = max(-cap, min(cap, dx))
                        qv[k] = round(qv[k] + dx, 6)
                        big = max(big, abs(dx) / (1.0 if k.startswith("r") or k == "R" else 50.0))
                    L["q"] = qv; L["iterations"] = it
                    _dump(lst, lst_p)
                    say("level %s iteration %d: E = %.10f  q = %s  (largest step %.2e)" % (lk, it, e0, qv, big))
                    if big < 5e-4:
                        L["energy"] = _energy(jdir, sysd, qv, basis, vcv, st)
                        L["state"] = "converged"
                        _dump(lst, lst_p)
                        return finish_opt(jdir, sysd, L, basis, vcv)
                L["state"] = "failed"; L["why"] = "not converged in 15 iterations"
            except Exception as exc:              # an energy failed: once more at this level, then the next level
                L["failures"] += 1
                L["why"] = str(exc)[:400]
                say("level %s: %s" % (lk, L["why"]))
                if L["failures"] >= 2:
                    L["state"] = "failed"
            _dump(lst, lst_p)
        say("level %s abandoned: %s" % (lk, L.get("why")))
    # every level failed: the starting (literature or theoretical) geometry is the reference, with a note
    res = {"system": sysd["name"], "q": sysd["q0"], "level": "none: every 4c CCSD(T) level failed",
           "basis": None, "virtual_cutoff": None, "energy": None, "fallback": True,
           "note": "reference geometry = starting value from %s" % sysd["source"], "levels": lst}
    _dump(res, os.path.join(jdir, "reference.json"))
    say("every level failed: the starting geometry is used as the reference")
    return 0


def finish_opt(jdir, sysd, L, basis, vc):
    res = {"system": sysd["name"], "q": L["q"], "level": "4c Dirac-Coulomb CCSD(T)", "basis": basis,
           "virtual_cutoff": vc, "energy": L.get("energy"), "iterations": L.get("iterations"), "fallback": False}
    _dump(res, os.path.join(jdir, "reference.json"))
    with open(os.path.join(jdir, "%s_opt.xyz" % sysd["name"]), "w") as fh:
        fh.write(SY.xyz_text(sysd, L["q"], 0.0, "%s optimized 4c DC-CCSD(T)/%s, E = %s Eh" % (sysd["name"], basis,
                                                                                        L.get("energy"))))
    return 0


def provisional_reference(root, name):
    """The best geometry known while the optimization of NAME still runs: the last converged level of its
    optimization (levels.json), else the literature starting value of systems.py."""
    sysd = sysdict(name)
    lp = os.path.join(root, name, "%s-opt" % name, "optimization", "levels.json")
    best = None
    if os.path.exists(lp):
        try:
            for lk, L in json.load(open(lp)).items():
                if L.get("state") == "converged" and L.get("q"):
                    best = {"q": L["q"], "level": "provisional: converged 4c CCSD(T) level %s" % lk}
                    break
        except Exception:
            best = None
    if best is None:
        best = {"q": dict(sysd["q0"]), "level": "provisional: starting value (%s)" % sysd["source"]}
    best.update(system=name, basis=None, energy=None, fallback=False, provisional=True)
    return best


def make_points(root, name, ref=None):
    """The point folders of NAME from its reference geometry (the optimized one, frozen when stretched)."""
    sysd = sysdict(name)
    if ref is None:
        ref = json.load(open(os.path.join(root, name, "%s-opt" % name, "optimization", "reference.json")))
    st = settings(root)
    out = []
    for d in st["stretches"]:
        lab = point_label(d)
        pdir = os.path.join(root, name, "%s-%s" % (name, lab))
        os.makedirs(pdir, exist_ok=True)
        key = "R" if "R" in ref["q"] else "rCC"
        with open(os.path.join(pdir, "geometry.xyz"), "w") as fh:
            fh.write(SY.xyz_text(sysd, ref["q"], d, "%s %s: %s = %.6f A (+%.1f A from the reference; %s)"
                                 % (name, lab, "R" if key == "R" else "C-C", ref["q"][key] + d, d, ref["level"])))
        _dump({"stretch_A": d, "reference": ref}, os.path.join(pdir, "point.json"))
        out.append(pdir)
    return out


# ------------------------------------------------------------------------------------------- job status
def job_state(jdir, max_tries=2):
    """done: every step done; failed: every step done or exhausted, one at least exhausted; else incomplete."""
    meta = json.load(open(os.path.join(jdir, "job.json")))
    max_tries = int(meta.get("max_tries", max_tries))
    st = {}
    for n in meta["steps"]:
        if os.path.exists(os.path.join(jdir, ".done_" + n)):
            st[n] = "done"
        else:
            t = int(open(os.path.join(jdir, ".tries_" + n)).read().strip() or 0) \
                if os.path.exists(os.path.join(jdir, ".tries_" + n)) else 0
            st[n] = ("failed" if t >= max_tries else ("error" if os.path.exists(os.path.join(jdir, ".fail_" + n))
                                                     else ("todo" if t == 0 else "interrupted")))
    if meta["steps"] == ["opt"]:
        if os.path.exists(os.path.join(jdir, "reference.json")):
            return "done", st
        return ("failed" if st["opt"] == "failed" else "incomplete"), st
    if all(v == "done" for v in st.values()):
        return "done", st
    if all(v in ("done", "failed") for v in st.values()):
        return "failed", st
    return "incomplete", st


def jobstatus(jdir, jid):
    s, st = job_state(jdir)
    _dump({"state": s, "steps": st, "jobid": jid, "time": time.strftime("%F %T")}, os.path.join(jdir, "status.json"))
    return 0


LOG_MAX = 8 * 2 ** 20           # larger outputs keep their first and last 4 MB


def _copy_text(src, dst):
    size = os.path.getsize(src)
    if size <= LOG_MAX:
        shutil.copy(src, dst)
        return
    with open(src, "rb") as f, open(dst, "wb") as g:
        g.write(f.read(LOG_MAX // 2))
        g.write(b"\n\n[... %d bytes left out: the whole file is in the archive ...]\n\n" % (size - LOG_MAX))
        f.seek(size - LOG_MAX // 2)
        g.write(f.read())


def harvest(root, jdir):
    """Copy the small result files of a job to results/: JSON, .sum and .csv files, the job's history, and the
    output of every step (<step>.log/.err and the CATRINA .log files of the step folders, the largest cut to
    their first and last 4 MB). This is the inventory of numbers that stays loose when the folder is
    compressed, and it is refreshed each time the job ends."""
    rel = os.path.relpath(jdir, root)
    dest = os.path.join(root, "results", rel)
    os.makedirs(dest, exist_ok=True)
    for dp, dn, fn in os.walk(jdir):
        dn[:] = [x for x in dn if not x.startswith(("catrina_scratch", ".cache")) and not x.endswith("_frames")]
        for f in fn:
            p = os.path.join(dp, f)
            rp = os.path.join(dest, os.path.relpath(p, jdir).replace(os.sep, "__"))
            try:
                if f.endswith((".json", ".sum", ".csv")) and os.path.getsize(p) < 4 * 2 ** 20:
                    shutil.copy(p, rp)
                elif f.endswith((".log", ".err", ".out")) or f in ("history.log", "optimization.log"):
                    _copy_text(p, rp)
                elif f.endswith((".png", ".svg")) and os.path.getsize(p) < 40 * 2 ** 20:
                    _copy_new(p, rp)                   # the images of planes, isosurfaces and orbitals (4K Blender)
                elif f.endswith(".mp4") and os.path.getsize(p) < 600 * 2 ** 20:
                    _copy_new(p, rp)                   # the films of the induced current
                elif f.endswith(WAVEFUNCTION_FILES) and os.path.getsize(p) < 2 * 2 ** 30:
                    # the wave functions (WFX/WFN, Molden, CATRINA checkpoints, the 4c folder), gzip-compressed
                    wd = os.path.join(dest, "wavefunctions")
                    os.makedirs(wd, exist_ok=True)
                    _gzip_new(p, os.path.join(wd, os.path.basename(rp) + ".gz"))
            except OSError:
                pass
    return dest


WAVEFUNCTION_FILES = (".wfx", ".wfn", ".molden", ".cchk", ".fchk", ".molden.input")


def _copy_new(src, dst):
    if os.path.exists(dst) and os.path.getmtime(dst) >= os.path.getmtime(src) \
            and os.path.getsize(dst) == os.path.getsize(src):
        return
    shutil.copy(src, dst)


def _gzip_new(src, dst):
    import gzip
    if os.path.exists(dst) and os.path.getmtime(dst) >= os.path.getmtime(src):
        return
    tmp = dst + ".part"
    with open(src, "rb") as f, gzip.open(tmp, "wb", compresslevel=6) as g:
        shutil.copyfileobj(f, g, 2 ** 22)
    os.replace(tmp, dst)


def main(argv):
    if len(argv) < 2:
        print(__doc__)
        return 1
    c = argv[1]
    if c == "opt":
        return optimize(os.path.abspath(argv[2]))
    if c == "points":
        for p in make_points(os.path.abspath(argv[2]), argv[3]):
            print(p)
        return 0
    if c == "levels":
        for lev in levels():
            print(*lev)
        return 0
    if c == "jobstatus":
        return jobstatus(os.path.abspath(argv[2]), argv[3] if len(argv) > 3 else "")
    if c == "harvest":
        print(harvest(os.path.abspath(argv[2]), os.path.abspath(argv[3])))
        return 0
    print(__doc__)
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
