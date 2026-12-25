#!/bin/bash
# =============================================================================================================
# catrina-dft-dimers.sh - DFT bond formation/breaking campaign of CATRINA on Nibi (Alliance Canada, Slurm)
#
# The 23 systems of the Miztli campaign (N2 ... U2, ThO, ethane, ethene, ethyne) x 120 functionals (100 from
# Slater's LDA to r2SCAN, wB97M-V and revM11, + 20 with D3/D4 dispersion) x the same 12 Hamiltonians (scalar
# NR, sfX2C, DKH2, DKH4, ZORA; 2c X2C, X2C-SNSO, ZORA-SO; 4c DC, DCG, DCB; DCB + QED with a Fermi nucleus) x 2
# bases (ANO-RCC DZP, TZP) x 8 points: the 4c Dirac-Coulomb CCSD(T) equilibrium distance (QZ, else TZ) and
# +0.4 ... +2.8 A, frozen. At every point: Kohn-Sham SCF, wave-function file, atomic charges by the seven
# schemes (Mulliken, NPA, Hirshfeld, VDD, CHELPG, MSK, QTAIM), QTAIM / bond analysis (BCP, basins, DI,
# sigma/pi/delta), ELF basins, IQA (NR), planes (rho, grad, Laplacian, G, K, V, H, ELF, LOL, RDG, ESP), cubes
# (rho, Laplacian, ELF), induced current density (scalar Hamiltonians but ZORA).
#
# Resources: 8 cores per job, 8 GB per core first; a job that runs out of memory is sent again with 16, 24 and
# 32 GB per core (256 GB in total); 7 days per job; at most 32 jobs of the campaign in Slurm at a time.
# A check every 10 minutes keeps it going when you log out, in two independent ways (both on):
#   * a loop on the login node (nohup + setsid), and
#   * a "keeper" Slurm job (1 core, 2 GB, 30 min) that runs one check and sends the next keeper to start 10
#     minutes later (survives logouts and login-node reboots). A lock lets only one check run at a time.
#
# Commands:
#   ./catrina-dft-dimers.sh start --account def-xxx   set up and start (or continue)
#   ./catrina-dft-dimers.sh import-references DIR      reference geometries of the Miztli campaign (its folder,
#                                                      its results/, or any copy of their reference.json files)
#   ./catrina-dft-dimers.sh status | watch             summary now | live view (Ctrl+C leaves; the campaign goes on)
#   ./catrina-dft-dimers.sh retry                      send again the jobs that failed
#   ./catrina-dft-dimers.sh redo-references [REGEX]    optimize again the systems left at the starting geometry
#   ./catrina-dft-dimers.sh upgrade                    after installing a new CATRINA build and unzipping the new
#                                                      package over this folder
#   ./catrina-dft-dimers.sh stop [--kill]              stop the checks (--kill: also scancel the campaign's jobs)
#   ./catrina-dft-dimers.sh renders                    finished jobs made before Blender: sent again for their
#                                                      Blender images, magnetic properties and current film only
#   ./catrina-dft-dimers.sh blender                    is Blender usable here? (catrina-render check --test)
#   ./catrina-dft-dimers.sh results-pack               results-<date>.tar.gz (without wave functions and films)
#   ./catrina-dft-dimers.sh wavefunctions-pack         wavefunctions-<date>.tar (gzipped wave functions, films)
#   ./catrina-dft-dimers.sh plan                       number of jobs and what each one does
# 3D images are rendered with Blender, with the engine of ALEBRIJE: cite Y. Barrera, C. A. S. Jimenez-Rosas,
# J. I. Salazar-Barrientos, T. Rocha-Rinza, J. S. M. Anderson, J. Comput. Chem. (submitted, 2026).
#   ./catrina-dft-dimers.sh selftest                   the controller with a simulated Slurm (no CATRINA run)
# Options of start (or environment variables): --account NAME (required on Nibi), --catrina DIR, --max-jobs N
# (32), --cores N (8), --poll MIN (10), --only REGEX (systems), --no-keeper-job, --no-login-loop.
# settings.json (optional, next to this script) changes bases, points, the memory ladder, the analyses, ...
# =============================================================================================================
set -u
USER=${USER:-$(id -un)}; export USER
ROOT=$(cd "$(dirname "$0")" && pwd)
ST="$ROOT/state"
LIB="$ROOT/lib"
SELF="$ROOT/$(basename "$0")"
mkdir -p "$ST"
CMD=${1:-help}; shift || true
ts() { date '+%F %T'; }
say() { echo "$(ts) $*" >> "$ST/controller.log"; [ -t 1 ] && echo "$*"; return 0; }

find_catrina() {
    local c
    for c in "${CATRINA_HOME:-}" "$ROOT/../catrina-cluster" "$ROOT/../../catrina-cluster" \
             "${PROJECT:-/nonexistent}/catrina-cluster" "${PROJECT:-/nonexistent}/$USER/catrina-cluster" \
             "$HOME/projects/"*/"$USER"/catrina-cluster "$HOME/projects/"*/catrina-cluster \
             "${SCRATCH:-/nonexistent}/catrina-cluster" "$HOME/catrina-cluster" \
             "$(dirname "$(dirname "$(command -v catrina-scf 2>/dev/null || echo /x/x/x)")")"; do
        [ -n "$c" ] && [ -f "$c/catrina-env.sh" ] && { (cd "$c" && pwd); return 0; }
    done
    return 1
}
cfg() { [ -f "$ST/config.sh" ] && . "$ST/config.sh"; }

setup() {
    cfg
    ACCOUNT=${ACCOUNT:-}; MAX_JOBS=${MAX_JOBS:-32}; CORES=${CORES:-8}; POLL=${POLL:-10}; ONLY=${ONLY:-}
    KEEPER_JOB=${KEEPER_JOB:-1}; LOGIN_LOOP=${LOGIN_LOOP:-1}; CH=${CATRINA_HOME:-}
    while [ $# -gt 0 ]; do
        case "$1" in
            --account) ACCOUNT=$2; shift ;; --catrina) CH=$2; shift ;; --max-jobs) MAX_JOBS=$2; shift ;;
            --cores) CORES=$2; shift ;; --poll) POLL=$2; shift ;; --only) ONLY=$2; shift ;;
            --no-keeper-job) KEEPER_JOB=0 ;; --no-login-loop) LOGIN_LOOP=0 ;;
            *) echo "unknown option $1"; exit 1 ;;
        esac; shift
    done
    [ -n "$ACCOUNT" ] || { echo "Nibi needs the Slurm account: ./catrina-dft-dimers.sh start --account def-yourprof"; exit 1; }
    [ -n "$CH" ] || CH=$(find_catrina) || { echo "CATRINA-cluster not found: --catrina /path/to/catrina-cluster"; exit 1; }
    [ -f "$CH/catrina-env.sh" ] || { echo "$CH/catrina-env.sh not found"; exit 1; }
    command -v sbatch > /dev/null || { echo "sbatch not found: run this on a Nibi login node"; exit 1; }
    if [ -x "$CH/python/bin/python3" ]; then PY="$CH/python/bin/python3"
    elif [ -x "$CH/venv/bin/python" ]; then
        printf '#!/bin/bash\n. "%s/catrina-modules.sh" > /dev/null 2>&1\nexec "%s/venv/bin/python" "$@"\n' "$CH" "$CH" > "$ST/py"
        chmod +x "$ST/py"; PY="$ST/py"
    else PY=$(command -v python3); fi
    {   echo "# written by catrina-dft-dimers.sh $(date)"
        printf 'ACCOUNT=%q\nMAX_JOBS=%q\nCORES=%q\nPOLL=%q\nONLY=%q\nKEEPER_JOB=%q\nLOGIN_LOOP=%q\nCATRINA_HOME=%q\nPY=%q\n' \
            "$ACCOUNT" "$MAX_JOBS" "$CORES" "$POLL" "$ONLY" "$KEEPER_JOB" "$LOGIN_LOOP" "$CH" "$PY"
        printf 'export PATH=%q\n' "$PATH"
    } > "$ST/config.sh"
    "$PY" - "$ST/config.json" "$CH" "$PY" "$ACCOUNT" "$CORES" "$MAX_JOBS" "$POLL" "$ONLY" <<'PYEOF'
import json, os, sys
a = sys.argv[1:]
d = json.load(open(a[0])) if os.path.exists(a[0]) else {}
d.update(catrina_home=a[1], py=a[2], account=a[3], cores=int(a[4]), max_active=int(a[5]), poll_minutes=int(a[6]),
         wall="7-00:00:00")
d.setdefault("only", a[7])
json.dump(d, open(a[0], "w"), indent=1)
PYEOF
    local inst want
    inst=$("$PY" -c "from catrina._build import build; print(build().split()[0])" 2>/dev/null)
    want=$(cat "$ROOT/BUILD" 2>/dev/null)
    echo "CATRINA-cluster : $CH  (build ${inst:-unknown}; this package expects ${want:-any})"
    if [ -n "$inst" ] && [ -n "$want" ] && [ "$inst" != "$want" ]; then
        echo "STOP            : install the CATRINA build of this package first (it has --charges, --dispersion,"
        echo "                  range-separated 4c DKS, VV10):   cp CATRINA_v1.0_cluster.sh $CH/ && (cd $CH && bash CATRINA_v1.0_cluster.sh)"
        echo "                  ALLOW_OLD_BUILD=1 runs it anyway."
        [ "${ALLOW_OLD_BUILD:-0}" = 1 ] || exit 3
    fi
    [ -f "$LIB/support.json" ] && cp "$LIB/support.json" "$ST/support.json"
    echo "account         : $ACCOUNT;  $CORES cores per job, 8/16/24/32 GB per core (256 GB at most), 7 days;"
    echo "                  at most $MAX_JOBS jobs in Slurm; a check every $POLL minutes"
}

keeper_job() {
    cfg
    [ "${KEEPER_JOB:-1}" = 1 ] || return 0
    { [ -f "$ST/FINISHED" ] || [ -f "$ST/STOPPED" ]; } && return 0
    local mine="${SLURM_JOB_ID:-none}"
    squeue -u "$USER" -h -o '%i|%j' 2>/dev/null | awk -F'|' -v m="$mine" '$2=="cdft_keeper" && $1!=m' | grep -q . && return 0
    cat > "$ST/keeper.sh" <<EOF
#!/bin/bash
#SBATCH --job-name=cdft_keeper
#SBATCH --account=$ACCOUNT
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --output=$ST/keeper.out
#SBATCH --open-mode=append
"$SELF" cycle
"$SELF" keeper-next
EOF
    (cd "$ST" && sbatch --parsable --begin=now+${POLL}minutes keeper.sh > "$ST/keeper.jid" 2>> "$ST/controller.log") \
        || say "could not send the keeper job (the login-node loop goes on)"
}

login_loop() {
    cfg
    echo "$(hostname) $$" > "$ST/loop.pid"
    trap 'say "login-node loop stopped (signal)"; exit 0' TERM INT
    trap '' HUP
    say "login-node loop started on $(hostname), pid $$: a check every $POLL minutes"
    while :; do
        [ -f "$ST/STOPPED" ] && { say "login-node loop: stopped"; exit 0; }
        [ -f "$ST/FINISHED" ] && { say "login-node loop: everything finished"; exit 0; }
        [ "$(cat "$ST/loop.pid" 2>/dev/null)" = "$(hostname) $$" ] || exit 0
        "$SELF" cycle >> "$ST/controller.out" 2>&1
        keeper_job
        sleep $(( POLL * 60 ))
    done
}

start_keepers() {
    cfg
    rm -f "$ST/STOPPED" "$ST/FINISHED"
    "$SELF" cycle
    if [ "${LOGIN_LOOP:-1}" = 1 ]; then
        nohup setsid "$SELF" loop > /dev/null 2>&1 < /dev/null &
        sleep 2; echo "login-node loop : running (nohup + setsid, pid $(cut -d' ' -f2 "$ST/loop.pid" 2>/dev/null)); it survives closing the terminal"
    fi
    if [ "${KEEPER_JOB:-1}" = 1 ]; then
        keeper_job
        echo "keeper job      : a 1-core Slurm job runs a check every $POLL minutes and sends the next one (survives logouts and reboots)"
    fi
}

beat_age() { [ -f "$ST/heartbeat" ] && echo $(( $(date +%s) - $(stat -c %Y "$ST/heartbeat") )) || echo 999999; }

case "$CMD" in
start)
    setup "$@"
    "$PY" "$LIB/controller.py" check-blender "$ROOT" || true
    start_keepers
    echo
    echo "Follow it: ./catrina-dft-dimers.sh watch (or status). Results: REPORT.txt, INVENTORY.csv, results/, archive/." ;;
import-references)
    cfg; [ -n "${1:-}" ] || { echo "give the folder of the Miztli campaign (or of its results)"; exit 1; }
    "${PY:-python3}" - "$ROOT" "$1" <<'PYEOF'
import sys
sys.path.insert(0, sys.argv[1] + "/lib")
import campaign as CP
got = CP.import_references(sys.argv[1], sys.argv[2])
for k, v in sorted(got.items()):
    key = "R" if "R" in v["q"] else "rCC"
    print("%-8s %s = %.5f A  %s%s" % (k, key, v["q"][key], v.get("level", ""), "  (FALLBACK: starting value)" if v.get("fallback") else ""))
print("%d references imported into references/; the missing systems get a 4c CCSD(T) optimization job on Nibi" % len(got))
PYEOF
    ;;
cycle)
    cfg; "$PY" "$LIB/controller.py" cycle "$ROOT" ;;
loop)
    login_loop ;;
keeper-next)
    keeper_job ;;
status)
    cfg; "$PY" "$LIB/controller.py" report "$ROOT"; sed -n '1,45p' "$ROOT/REPORT.txt"
    echo; echo "last check $(beat_age) s ago; login loop: $(cat "$ST/loop.pid" 2>/dev/null || echo none); keeper: $(cat "$ST/keeper.jid" 2>/dev/null || echo none)" ;;
watch)
    cfg
    while true; do
        clear 2>/dev/null || printf '\n\n'
        sed -n '1,5p' "$ROOT/REPORT.txt" 2>/dev/null
        echo; echo "IN SLURM NOW:"
        squeue -u "$USER" -h -o '  %.10i %.9T %.11M  %j' 2>/dev/null | grep cdft_ | head -40
        echo; echo "LAST EVENTS:"; tail -14 "$ST/controller.log" 2>/dev/null | cut -c1-170
        echo; echo "(every 30 s; Ctrl+C leaves the view, the campaign goes on)"; sleep 30
    done ;;
retry)
    cfg; "$PY" "$LIB/controller.py" retry "$ROOT" ;;
upgrade)
    [ -f "$ST/jobs.json" ] || { echo "no campaign here yet: ./catrina-dft-dimers.sh start --account ..."; exit 1; }
    setup
    "$PY" "$LIB/controller.py" upgrade "$ROOT" "$(cat "$ROOT/BUILD" 2>/dev/null)"
    [ "$(beat_age)" -lt 1800 ] || start_keepers ;;
redo-references)
    cfg; "$PY" "$LIB/controller.py" redo-references "$ROOT" "${1:-}" ;;
renders)
    cfg; "$PY" "$LIB/controller.py" renders "$ROOT" ;;
blender)
    cfg; "$CATRINA_HOME/bin/catrina-render" check --test ;;
results-pack)
    cfg; out="$ROOT/../catrina-dft-dimers-results-$(date +%Y%m%d-%H%M).tar.gz"
    (cd "$ROOT" && tar -czf "$out" --exclude="*/wavefunctions" --exclude="*.mp4" results REPORT.txt state/jobs.json state/controller.log 2>/dev/null)
    ls -lh "$out" ;;
wavefunctions-pack)
    cfg; out="$ROOT/../catrina-dft-dimers-wavefunctions-$(date +%Y%m%d-%H%M).tar"
    (cd "$ROOT" && find results \( -path "*/wavefunctions/*" -o -name "*.mp4" \) -print0 | tar --null -cf "$out" -T -)
    ls -lh "$out" ;;
stop)
    touch "$ST/STOPPED"; cfg
    [ -f "$ST/keeper.jid" ] && scancel "$(cut -d';' -f1 "$ST/keeper.jid")" 2>/dev/null
    if [ "${1:-}" = "--kill" ]; then
        squeue -u "$USER" -h -o '%i|%j' | awk -F'|' '$2 ~ /^cdft_/ {print $1}' | xargs -r scancel
        echo "the campaign's jobs were cancelled"
    fi
    echo "checks stopped; ./catrina-dft-dimers.sh start --account ... continues later" ;;
plan)
    cfg; "${PY:-python3}" - "$ROOT" <<'PYEOF'
import sys, json, os
sys.path.insert(0, sys.argv[1] + "/lib")
import campaign as CP, functionals as FN, systems as SY
st = CP.settings(sys.argv[1])
F = FN.functionals(); L = CP.levels(); S = SY.systems()
print("%d systems x %d functionals x %d Hamiltonians = %d jobs; each: %d bases x %d points" % (
    len(S), len(F), len(L), len(S) * len(F) * len(L), len(st["bases"]), len(st["stretches"])))
for f in F: print("  %-18s %-28s %d" % (f["id"], f["rung"], f["year"]))
print("Hamiltonians:", ", ".join(l[0] for l in L))
PYEOF
    ;;
selftest)
    "${PY:-python3}" "$LIB/selftest.py" ;;
*)
    sed -n '2,40p' "$0" ;;
esac
