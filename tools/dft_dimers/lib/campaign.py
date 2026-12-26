#!/usr/bin/env python3
"""DFT bond formation/breaking campaign on Nibi (Slurm): the 23 systems of the Miztli campaign, 100 functionals
+ 20 dispersion-corrected variants, the same 12 Hamiltonians and 2 bases, 8 frozen points from the 4c
Dirac-Coulomb CCSD(T) reference geometry (R_e, +0.4 ... +2.8 A), and at every point: the Kohn-Sham SCF, the
wave-function file, the seven population schemes, QTAIM (bond critical point, basins, the complete AIMAll set for
homonuclear dimers), delocalization indices, the orbital decomposition of the bond, planes of rho, its gradient,
Laplacian, G, K, V, H, ELF, LOL and RDG, cubes of rho, Laplacian and ELF, and the induced current density where
CATRINA has it (scalar Hamiltonians but ZORA).

    campaign.py opt DIR             (inside a reference job) 4c DC-CCSD(T) optimization, as on Miztli
    campaign.py levels              the 12 Hamiltonian levels
    campaign.py jobstatus DIR JID   (end of every job) state of its steps
    campaign.py harvest ROOT JOB    small result files of a job into results/

One job = one system x one functional x one Hamiltonian, both bases and the 8 points (16 Kohn-Sham calculations
and their analyses), as steps: a step that worked leaves .done_<step>; a sent-again job runs only what is not done.
A step killed or stopped for lack of memory leaves .need_more_memory: the controller sends the job again with
8 GB more per core. Python >= 3.6, standard library only."""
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
import functionals as FN  # noqa: E402

DEFAULTS = {
    "bases": {"dz": "ano-rcc-vdzp", "tz": "ano-rcc-vtzp"},
    "stretches": [0.0, 0.4, 0.8, 1.2, 1.6, 2.0, 2.4, 2.8],
    # reference geometry when none was imported from Miztli: 4c Dirac-Coulomb CCSD(T), QZ, then TZ
    "opt_levels": [["ano-rcc-vqzp", 0], ["ano-rcc-vqzp", "vc"], ["ano-rcc-vtzp", 0], ["ano-rcc-vtzp", "vc"]],
    "virtual_cutoff": 20.0,
    "max_tries_step": 2,
    "max_submits": 10,              # Slurm submissions of one job that end unfinished (time limit, node failure)
    "mem_per_core_gb": [8, 16, 24, 32],   # the memory ladder: 8 cores x 8 GB first, +8 GB per core each time a
                                          # job runs out of memory, up to 256 GB in total
    "grid_level": 3,
    "cube_spacing": 0.15,           # bohr
    "cubes": True,
    "planes": True,
    "current": True,
    "iqa_nr": True,                 # IQA (QTAIM) of the nonrelativistic scalar level
    "only_functionals": "",         # regex: run only these functional ids (empty = all)
    # do not wait for the 4c CCSD(T) optimizations: DFT jobs start from the best geometry known (last converged
    # level, else the literature value); a reference that moves more than this sends them again
    "provisional_points": True,
    "provisional_tolerance_A": 0.01,
    "mirror_dir": "",               # e.g. "~/projects/def-xxx/USER/catrina-dft-results": copy of results/ and archive/
    "only_levels": "",              # regex on the level ids
    # 3D images with Blender, engine of ALEBRIJE (cite it): 4K at the reference point, Full HD at the stretched
    # ones (resolution_stretched: "4k" for every point); the film of the current at the reference point, in these
    # bases and levels. redo_finished: an upgrade that finds Blender sends finished jobs again for those steps only
    "render": {"engine": "blender", "resolution": "4k", "resolution_stretched": "fhd", "samples": 32,
               "film_stretches": [0.0], "film_bases": ["tz"], "film_levels": ["scalar-nr"], "film_frames": 144,
               "film_resolution": "fhd", "redo_finished": True},
    # magnetic properties of the nonrelativistic KS states: NMR shieldings, magnetizability and NICS at the bond
    # midpoint (closed shell), hyperfine tensors (open shell)
    "magnetic": True,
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


def levels():
    out = [("scalar-" + h, "scalar", h) for h in SCALAR]
    out += [("2c-" + h, "2c", h) for h in TWO_C]
    out += [("4c-" + i, "4c", i) for i in FOUR_C]
    out += [("4c-qed", "qed", "breit")]
    return out


def point_label(d):
    return "re" if abs(d) < 1e-9 else ("%.1f" % d)


def q(x):
    return "'" + str(x).replace("'", "'\\''") + "'"


def _cmd(argv):
    return " ".join(a if a.startswith("$") else q(a) for a in argv)


def provisional_reference(root, name):
    """Best geometry known while the 4c CCSD(T) optimization of NAME runs: its last converged level, else the
    literature starting value."""
    sysd = sysdict(name)
    lp = os.path.join(root, "references", name, "levels.json")
    if os.path.exists(lp):
        try:
            for lk, L in json.load(open(lp)).items():
                if L.get("state") == "converged" and L.get("q"):
                    return {"system": name, "q": L["q"], "level": "provisional: converged level %s" % lk,
                            "provisional": True, "source": "nibi"}
        except Exception:
            pass
    return {"system": name, "q": dict(sysd["q0"]), "level": "provisional: starting value (%s)" % sysd["source"],
            "provisional": True, "source": "systems.py"}


def homonuclear_diatomic(sysd):
    return sysd["kind"] == "diatomic" and sysd["atoms"][0] == sysd["atoms"][1]


# ------------------------------------------------------------------------------------------- support table
def support(root):
    """What the probe (lib/support.json, measured with the CATRINA build of the package) says each family can do:
    {"functionals": {id: {family: true|false}}, "options": {...}}; missing = allowed."""
    for p in (os.path.join(root, "state", "support.json"), os.path.join(HERE, "support.json")):
        if os.path.exists(p):
            return json.load(open(p))
    return {"functionals": {}, "options": {}}


def functional_ok(sup, fid, family):
    f = FN.by_id(fid)
    base = fid
    if f.get("disp"):
        base = [d[1] for d in FN.DISPERSION if d[0] == fid][0]
    fam = {"scalar": None, "2c": "2c", "4c": "4c", "qed": "4c"}[family]
    t = sup.get("functionals", {}).get(base, {})
    if fam is None:
        return t.get("scalar-r", True) and t.get("scalar-u", True)
    return t.get(fam, True)


# ------------------------------------------------------------------------------------------- job scripts
HEADER = """#!/bin/bash
# {title}
#SBATCH --job-name={jobname}
#SBATCH --account={account}
#SBATCH --time={wall}
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task={cores}
#SBATCH --mem-per-cpu={mem_gb}G
#SBATCH --output=job.%j.out
#SBATCH --error=job.%j.err
#SBATCH --signal=B:USR1@600
cd {dir}
rm -rf catrina_scratch_* 2>/dev/null     # scratch of a run killed before it could clean up
trap 'rm -rf catrina_scratch_* 2>/dev/null' EXIT
trap '' USR1                             # the time-limit warning is for CATRINA (checkpoints); the script goes on
source {catrina_home}/catrina-env.sh
export CATRINA_NPROCS={cores} OMP_NUM_THREADS={cores} PYTHONUNBUFFERED=1
export CATRINA_SCRATCH="${{SLURM_TMPDIR:-$PWD}}"      # node-local disk when Slurm gives one (removed at the end)
MEM={mem_cat}GB
export CATRINA_MEMORY=$MEM CATRINA_DFT_MEM_TOP={top}
# caches go to the job folder's file system, never to the home directory (whose quota can be full)
export MPLCONFIGDIR="$PWD/.cache/mpl" XDG_CACHE_HOME="$PWD/.cache" NUMBA_CACHE_DIR="$PWD/.cache/numba"
mkdir -p "$MPLCONFIGDIR"
NP={cores}
PY={py}
MAXTRY={max_tries}
rm -f .need_more_memory
echo "job $(basename {dir}) on $(hostname), Slurm job ${{SLURM_JOB_ID:-local}}, {cores} cores x {mem_gb} GB, $(date '+%F %T')" >> history.log
oom() {{   # did the step run out of memory? (Python MemoryError, numpy/BLAS allocation, the kernel's OOM killer)
    grep -qsE 'MemoryError|Unable to allocate|std::bad_alloc|Cannot allocate memory|oom[-_ ]kill|Out Of Memory|out of memory' "$1.err" "$1.log"
}}
step() {{   # step NAME command...: once until it works; a failed step is tried MAXTRY times; out of memory ->
            # the job stops and asks for more memory (the attempt is not counted)
    local n=$1; shift
    [ -f .done_$n ] && return 0
    local t; t=$(cat .tries_$n 2>/dev/null || echo 0)
    if [ "$t" -ge "$MAXTRY" ]; then echo "$(date '+%F %T') $n: not tried again ($t attempts)" >> history.log; return 1; fi
    echo $((t + 1)) > .tries_$n
    echo "$n" > .running
    echo "$(date '+%F %T') $n: start (attempt $((t + 1)))" >> history.log
    local T0; T0=$(date +%s)
    if [ "${{CATRINA_DFT_FAKE:-0}}" = 1 ] && [ "$n" != opt ]; then
        echo "fake: $*" > $n.log; : > $n.err
        if [ -f .fake_oom_$n ]; then echo MemoryError > $n.err; false; else true; fi
    else "$@" > $n.log 2> $n.err; fi
    local rc=$?
    rm -f .running
    echo "$(date '+%F %T') $n: rc=$rc after $(( $(date +%s) - T0 )) s" >> history.log
    if [ $rc = 0 ]; then touch .done_$n; rm -f .fail_$n; return 0; fi
    if [ "$CATRINA_DFT_MEM_TOP" != 1 ] && {{ [ -f .need_more_memory ] || oom $n; }}; then
        echo $t > .tries_$n
        echo "$n" > .need_more_memory
        echo "$(date '+%F %T') $n: out of memory with {mem_gb} GB per core: the job stops and asks for more" >> history.log
        "$PY" {lib}/campaign.py jobstatus {dir} "${{SLURM_JOB_ID:-local}}" > /dev/null 2>&1
        exit 0
    fi
    oom $n && echo "$(date '+%F %T') $n: out of memory at the top of the memory ladder ({mem_gb} GB per core): counted as a failed attempt" >> history.log
    echo $rc > .fail_$n
    return $rc
}}
"""

FOOTER = """
"$PY" {lib}/campaign.py jobstatus {dir} "${{SLURM_JOB_ID:-local}}" > /dev/null 2>&1
exit 0
"""


def render(cfg, jobdir, title, jobname, body, mem_gb, max_tries=None):
    ladder = [int(x) for x in cfg.get("mem_ladder", DEFAULTS["mem_per_core_gb"])]
    txt = HEADER.format(top=1 if mem_gb >= max(ladder) else 0, title=title, jobname=jobname, account=cfg["account"], wall=cfg["wall"], cores=cfg["cores"],
                        mem_gb=mem_gb, dir=q(jobdir), catrina_home=q(cfg["catrina_home"]),
                        mem_cat=max(1, int(int(cfg["cores"]) * mem_gb * 0.85)), py=q(cfg["py"]), lib=q(cfg["lib"]),
                        max_tries=max_tries or cfg.get("max_tries_step", 2))
    txt += body + FOOTER.format(lib=q(cfg["lib"]), dir=q(jobdir))
    with open(os.path.join(jobdir, "run.sh"), "w") as fh:
        fh.write(txt)
    os.chmod(os.path.join(jobdir, "run.sh"), 0o755)


def _stretch_of(st, lab):
    for d in st["stretches"]:
        if point_label(d) == lab:
            return float(d)
    return -1.0


def render_args(st, stretch):
    r = st.get("render") or {}
    if r.get("engine") != "blender":
        return []
    res = r.get("resolution", "4k") if abs(stretch) < 1e-9 else r.get("resolution_stretched", r.get("resolution", "4k"))
    return ["--render", "blender", "--render-resolution", str(res), "--render-samples", str(int(r.get("samples", 32)))]


def point_steps(sysd, func, lev, basis, bkey, lab, st, sup):
    """[(step, argv)] of one point and basis, run inside the job folder (geometry: geom/<label>.xyz)."""
    lid, fam, par = lev
    stretch = _stretch_of(st, lab)
    RA = render_args(st, stretch)
    r = st.get("render") or {}
    film = (bool(RA) and any(abs(stretch - float(x)) < 1e-6 for x in r.get("film_stretches", [0.0]))
            and bkey in r.get("film_bases", ["tz"]) and lid in r.get("film_levels", ["scalar-nr"]))
    closed = sysd["mult"] == 1
    xyz = "geom/%s.xyz" % lab
    od = "%s/%s" % (bkey, lab)
    SPIN = ",spin" if sysd["mult"] > 1 else ""
    com = ["--basis", basis, "--charge", "0", "--multiplicity", str(sysd["mult"]), "--nprocs", "$NP",
           "--memory", "$MEM", "--xc", func["xc"], "--grid-level", str(st["grid_level"])]
    if fam == "scalar":
        meth = ["--method", "rks" if closed else "uks", "--hamiltonian", par]
        wfx = "%s/scf/%s_%s.wfx" % (od, lab, "rks" if closed else "uks")
    elif fam == "2c":
        meth = ["--method", "gks", "--hamiltonian", par]
        wfx = "%s/scf/%s_gks.wfx" % (od, lab)
    else:
        meth = ["--method", "dks", "--interaction", par]
        if fam == "qed":
            meth += ["--qed", "--nucleus", "fermi"]
        wfx = "%s/scf/%s_dks_wavefunction/%s_dks_4c.wfx" % (od, lab, lab)
    disp = ["--dispersion", func["disp"], "--dispersion-xc", func["disp_xc"]] if func.get("disp") else []
    ana = ["--wfx", "--charges", "all", "--bond-analysis", "1,2", "--orbital-images", str(st.get("orbital_images", 5)),
           "--orbital-plane", "vectors:0,0,0;1,0,0;0,0,1"] + RA
    if homonuclear_diatomic(sysd):
        ana += ["--aim-all"]
    opts = sup.get("options", {}).get(fam, {})
    if opts.get("elf-basins", True):
        ana += ["--elf-basins"]
    if fam == "scalar" and par == "nr" and st.get("iqa_nr", True) and opts.get("iqa", True):
        ana += ["--iqa", "qtaim"]
    S = [("%s-%s-scf" % (bkey, lab), ["catrina-scf", xyz] + meth + com + disp + ana + ["--outdir", od + "/scf"])]
    if st.get("current", True) and fam == "scalar" and par != "zora" and opts.get("current", True):
        S.append(("%s-%s-current" % (bkey, lab),
                  ["catrina-scf", xyz] + meth + com + ["--current-density", "--current-plane",
                                                       "vectors:0,0,0;1,0,0;0,0,1", "--no-current-animation",
                                                       "--outdir", od + "/current"]
                  + (["--current-relativistic"] if par != "nr" else []) + RA
                  + (["--current-film", "--current-film-frames", str(int(r.get("film_frames", 144))),
                      "--current-film-resolution", str(r.get("film_resolution", "fhd"))] if film else [])))
    if st.get("magnetic", True) and fam == "scalar" and par == "nr" and opts.get("magnetic", True):
        mag = ["--nmr", "--magnetizability", "--nics", "atoms:1,2"] if closed else ["--hyperfine", "1,2"]
        S.append(("%s-%s-magnetic" % (bkey, lab), ["catrina-scf", xyz] + meth + com + disp + mag
                  + ["--outdir", od + "/magnetic"]))
    if st.get("planes", True):
        S.append(("%s-%s-plane" % (bkey, lab), ["catrina-field", "plane", wfx, "--plane", "vectors:0,0,0;1,0,0;0,0,1",
                                                "--props", "rho,grad,lap,G,K,V,H,elf,lol,rdg,sl2rho,iri,esp" + SPIN,
                                                "--formats", "npz,vts,cube,dat,png", "-o", od + "/fields/xz"]))
    if st.get("cubes", True):
        S.append(("%s-%s-cube" % (bkey, lab), ["catrina-field", "cube", wfx, "--props", "rho,lap,elf,lol,rdg,sl2rho",
                                               "--spacing", str(st["cube_spacing"]),
                                               "--formats", "cube,blender" if RA else "cube,png"]
                  + (RA[2:] if RA else []) + ["-o", od + "/fields/mol"]))
    return S


def job_dir(root, sysname, fid, lid):
    return os.path.join(root, sysname, FN.slug(fid), lid)


def write_job(root, cfg, st, sysd, fid, lev, ref, mem_gb):
    """The folder and run.sh of one (system, functional, level) job; the 8 geometries from the reference."""
    func = FN.by_id(fid)
    sup = support(root)
    jdir = job_dir(root, sysd["name"], fid, lev[0])
    os.makedirs(os.path.join(jdir, "geom"), exist_ok=True)
    for d in st["stretches"]:
        lab = point_label(d)
        key = "R" if "R" in ref["q"] else "rCC"
        with open(os.path.join(jdir, "geom", lab + ".xyz"), "w") as fh:
            fh.write(SY.xyz_text(sysd, ref["q"], d, "%s %s: %s = %.6f A (+%.1f A from the 4c CCSD(T) reference)"
                                 % (sysd["name"], lab, key, ref["q"][key] + d, d)))
    steps = []
    for bkey in sorted(st["bases"], key=lambda k: ["dz", "tz", "qz"].index(k) if k in ("dz", "tz", "qz") else 9):
        for d in st["stretches"]:
            steps += point_steps(sysd, func, lev, st["bases"][bkey], bkey, point_label(d), st, sup)
    r = st.get("render") or {}
    engine = r.get("engine", "matplotlib")
    try:
        old = json.load(open(os.path.join(jdir, "job.json")))
    except (OSError, ValueError):
        old = {}
    extras = [tuple(x) for x in old.get("extras", [])]          # render steps of a job finished before Blender
    if engine == "blender" and old and old.get("render_engine") != "blender" and r.get("redo_finished", True):
        extras = blender_extras(jdir, steps, st)
    names = {n for n, _ in steps}
    steps = steps + [(n, list(a)) for n, a in extras if n not in names]
    body = "".join("step %s %s\n" % (n, _cmd(a)) for n, a in steps)
    json.dump({"steps": [n for n, _ in steps], "system": sysd["name"], "functional": fid, "xc": func["xc"],
               "dispersion": func.get("disp"), "level": lev[0], "reference": ref, "bases": st["bases"],
               "stretches": st["stretches"], "render_engine": engine, "extras": [list(x) for x in extras]},
              open(os.path.join(jdir, "job.json"), "w"), indent=1)
    render(cfg, jdir, "%s %s %s (both bases, 8 points)" % (sysd["name"], fid, lev[0]),
           "cdft_%s_%s_%s" % (sysd["name"], FN.slug(fid), lev[0]), body, mem_gb)
    return jdir


def blender_extras(jdir, steps, st):
    """Steps that a job finished before the Blender build needs for its 3D images: each SCF again from its
    checkpoint (a few iterations) for the orbitals, the isosurfaces of the cubes already written, and the current
    density again with its Blender still (and film). The other results of the finished steps are kept."""
    done = {n for n, _ in steps if os.path.exists(os.path.join(jdir, ".done_" + n))}
    out = []
    for n, a in steps:
        if n not in done:
            continue
        if n.endswith("-scf") and a and a[0] == "catrina-scf":
            od = a[a.index("--outdir") + 1]
            meth = a[a.index("--method") + 1]
            lab = os.path.splitext(os.path.basename(a[1]))[0]
            keep, i = [], 0
            drop1 = {"--wfx", "--aim-all", "--elf-basins"}
            drop2 = {"--charges", "--bond-analysis", "--outdir", "--orbital-images", "--orbital-plane", "--iqa",
                     "--render", "--render-resolution", "--render-samples"}
            while i < len(a):
                if a[i] in drop1:
                    i += 1
                elif a[i] in drop2:
                    i += 2
                else:
                    keep.append(a[i])
                    i += 1
            stretch = _stretch_of(st, lab)
            out.append((n[:-4] + "-blender", keep + ["--guess-from", "%s/%s_%s.cchk" % (od, lab, meth),
                                                     "--orbital-images", str(st.get("orbital_images", 5)),
                                                     "--orbital-plane", "vectors:0,0,0;1,0,0;0,0,1"]
                        + render_args(st, stretch) + ["--outdir", od.rsplit("/", 1)[0] + "/blender"]))
        elif n.endswith("-current"):
            out.append((n + "-blender", list(a)))                  # the new step already has its render options
        elif n.endswith("-cube"):
            od = a[a.index("-o") + 1].rsplit("/", 1)[0]
            lab = n.split("-", 1)[1].rsplit("-", 1)[0]
            ra = render_args(st, _stretch_of(st, lab))
            out.append((n + "-blender", ["catrina-field", "render", "--engine", "blender", od] + ra[2:]))
    return out


# ------------------------------------------------------------------------------------------- the reference
def write_opt_job(root, cfg, sysd, mem_gb):
    jdir = os.path.join(root, "references", sysd["name"])
    os.makedirs(jdir, exist_ok=True)
    with open(os.path.join(jdir, "start.xyz"), "w") as fh:
        fh.write(SY.xyz_text(sysd, sysd["q0"], 0.0, "%s starting geometry (%s)" % (sysd["name"], sysd["source"])))
    _dump({"steps": ["opt"], "system": sysd["name"], "level": "optimization 4c DC-CCSD(T)", "max_tries": 40}, os.path.join(jdir, "job.json"))
    render(cfg, jdir, "%s reference: 4c Dirac-Coulomb CCSD(T) optimization, QZ then TZ" % sysd["name"],
           "cdft_ref_%s" % sysd["name"], "step opt \"$PY\" %s opt %s\n" % (q(os.path.join(cfg["lib"], "campaign.py")),
                                                                        q(jdir)), mem_gb, max_tries=40)
    return jdir


E_RE = re.compile(r"correlation CCSD\(T\): .*E\(total\) = (-?\d+\.\d+)")
OOM_RE = re.compile(r"MemoryError|Unable to allocate|std::bad_alloc|Cannot allocate memory|oom[-_ ]kill|out of memory",
                    re.I)


def kb_tag(sysd):
    """Prefix of the cached 4c energies and levels of systems with atoms beyond Zn: from build e50f813+1 the 4c SCF
    replaces the contracted shell sets that fail restricted kinetic balance by their primitives (contracted
    ANO-RCC put the 1s of Sb 65 Eh below the exact Dirac level), so energies made before are not reused."""
    from pyscf.data.elements import charge
    syms = [a[0] if isinstance(a, (list, tuple)) else str(a).split()[0] for a in sysd.get("atoms", [])]
    return "kb1|" if any(charge(s) > 30 for s in syms) else ""


def _energy(jdir, sysd, qv, basis, vc):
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
    if os.environ.get("CATRINA_DFT_FAKE") == "1":
        e = sum((qv[k] - sysd["q0"][k] * 0.98) ** 2 * (2.0 if k.startswith("r") or k == "R" else 1e-3)
                for k in qv) - 100.0
    else:
        argv = ["catrina-scf", "mol.xyz", "--method", "dhf", "--basis", basis, "--charge", "0",
                "--multiplicity", str(sysd["mult"]), "--correlation", "ccsd(t)", "--frozen-core", "auto",
                "--nprocs", os.environ.get("CATRINA_NPROCS", "8"), "--outdir", "."]
        if vc:
            argv += ["--virtual-cutoff", str(vc)]
        if os.environ.get("CATRINA_MEMORY"):
            argv += ["--memory", os.environ["CATRINA_MEMORY"]]
        with open(os.path.join(edir, "run.log"), "w") as lo, open(os.path.join(edir, "run.err"), "w") as le:
            rc = subprocess.call(argv, cwd=edir, stdout=lo, stderr=le)
        txt = open(os.path.join(edir, "run.log")).read()
        err = open(os.path.join(edir, "run.err")).read()
        m = E_RE.findall(txt)
        if rc != 0 or not m:
            if OOM_RE.search(err + txt[-4000:]) or rc in (-9, 137):
                raise MemoryError("CCSD(T) energy out of memory (rc %s) in %s" % (rc, edir))
            raise RuntimeError("CCSD(T) energy not obtained (rc %s) in %s" % (rc, edir))
        e = float(m[-1])
    db = json.load(open(db_p)) if os.path.exists(db_p) else {}
    db[key] = e
    _dump(db, db_p)
    return e


def optimize(jdir):
    """The Miztli reference optimization (Newton on the symmetric internal coordinates, energies cached), levels
    QZ -> QZ with cutoff -> TZ -> TZ with cutoff. Out of memory: the job asks for more memory (exit; the
    controller sends it again with 8 GB more per core) until the top of the ladder; there the level fails."""
    root = os.path.dirname(os.path.dirname(jdir))
    st = settings(root)
    meta = json.load(open(os.path.join(jdir, "job.json")))
    sysd = sysdict(meta["system"])
    steps = SY.coordinate_steps(sysd)
    lst_p = os.path.join(jdir, "levels.json")
    lst = json.load(open(lst_p)) if os.path.exists(lst_p) else {}
    top = os.environ.get("CATRINA_DFT_MEM_TOP", "1") == "1"
    log = open(os.path.join(jdir, "optimization.log"), "a")

    def say(s):
        log.write("%s %s\n" % (time.strftime("%F %T"), s))
        log.flush()
    for basis, vc in st["opt_levels"]:
        vcv = float(st["virtual_cutoff"]) if vc == "vc" else float(vc)
        lk = kb_tag(sysd) + "%s|%g" % (basis, vcv)
        L = lst.setdefault(lk, {"failures": 0, "state": "open"})
        if L["state"] == "failed":
            continue
        if L["state"] == "converged":
            return finish_opt(jdir, sysd, L, basis, vcv)
        qv = dict(L.get("q") or sysd["q0"])
        try:
            for it in range(L.get("iterations", 0) + 1, 16):
                e0 = _energy(jdir, sysd, qv, basis, vcv)
                big = 0.0
                for k in sorted(qv):
                    h, cap = steps[k]
                    qp, qm = dict(qv), dict(qv)
                    qp[k] += h
                    qm[k] -= h
                    ep = _energy(jdir, sysd, qp, basis, vcv)
                    em = _energy(jdir, sysd, qm, basis, vcv)
                    g = (ep - em) / (2 * h)
                    H = (ep - 2 * e0 + em) / h ** 2
                    dx = -g / H if H > 0 else -math.copysign(cap / 2, g)
                    dx = max(-cap, min(cap, dx))
                    qv[k] = round(qv[k] + dx, 6)
                    big = max(big, abs(dx) / (1.0 if k.startswith("r") or k == "R" else 50.0))
                L["q"], L["iterations"] = qv, it
                _dump(lst, lst_p)
                say("level %s iteration %d: E = %.10f q = %s (largest step %.2e)" % (lk, it, e0, qv, big))
                if big < 5e-4:
                    L["energy"] = _energy(jdir, sysd, qv, basis, vcv)
                    L["state"] = "converged"
                    _dump(lst, lst_p)
                    return finish_opt(jdir, sysd, L, basis, vcv)
            L["state"], L["why"] = "failed", "not converged in 15 iterations"
        except MemoryError as exc:
            if not top:
                say("level %s: %s -> the job asks for more memory" % (lk, exc))
                open(os.path.join(jdir, ".need_more_memory"), "w").write("opt\n")
                _dump(lst, lst_p)
                return 75
            L["state"], L["why"] = "failed", "out of memory at the top of the memory ladder"
        except Exception as exc:
            L["failures"] += 1
            L["why"] = str(exc)[:400]
            if L["failures"] >= 2:
                L["state"] = "failed"
        _dump(lst, lst_p)
        say("level %s: %s (%s)" % (lk, L["state"], L.get("why")))
        if L["state"] != "failed":
            return 1                                   # try the same level again in the next submission
    res = {"system": sysd["name"], "q": sysd["q0"], "level": "none: every 4c CCSD(T) level failed", "basis": None,
           "energy": None, "fallback": True, "note": "reference = starting value from %s" % sysd["source"],
           "source": "nibi"}
    _dump(res, os.path.join(jdir, "reference.json"))
    return 0


def finish_opt(jdir, sysd, L, basis, vc):
    res = {"system": sysd["name"], "q": L["q"], "level": "4c Dirac-Coulomb CCSD(T)", "basis": basis,
           "virtual_cutoff": vc, "energy": L.get("energy"), "iterations": L.get("iterations"), "fallback": False,
           "source": "nibi"}
    _dump(res, os.path.join(jdir, "reference.json"))
    return 0


def import_references(root, src):
    """reference.json files of the Miztli campaign (its folder, its results/, or a copy of them) -> references/."""
    names = {s["name"] for s in SY.systems()}
    got = {}
    for dp, dn, fn in os.walk(src):
        for f in fn:
            if not (f == "reference.json" or f.endswith("__reference.json")):
                continue
            try:
                r = json.load(open(os.path.join(dp, f)))
            except Exception:
                continue
            if r.get("system") in names and isinstance(r.get("q"), dict):
                old = got.get(r["system"])
                if old is None or (old.get("fallback") and not r.get("fallback")):
                    got[r["system"]] = dict(r, source="miztli", imported_from=os.path.join(dp, f))
    for name, r in got.items():
        d = os.path.join(root, "references", name)
        os.makedirs(d, exist_ok=True)
        _dump(r, os.path.join(d, "reference.json"))
    return got


# ------------------------------------------------------------------------------------------- job status
def job_state(jdir, max_tries=2):
    meta = json.load(open(os.path.join(jdir, "job.json")))
    max_tries = int(meta.get("max_tries", max_tries))
    st = {}
    for n in meta["steps"]:
        if os.path.exists(os.path.join(jdir, ".done_" + n)):
            st[n] = "done"
        else:
            p = os.path.join(jdir, ".tries_" + n)
            t = int(open(p).read().strip() or 0) if os.path.exists(p) else 0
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
    json.dump({"state": s, "steps": st, "jobid": jid, "time": time.strftime("%F %T"),
               "need_more_memory": os.path.exists(os.path.join(jdir, ".need_more_memory"))},
              open(os.path.join(jdir, "status.json"), "w"), indent=1)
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
                    wd = os.path.join(dest, "wavefunctions")  # WFX/WFN, Molden, checkpoints: gzip-compressed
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
