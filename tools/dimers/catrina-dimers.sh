#!/bin/bash
# CATRINA bond formation/breaking campaign on Miztli (LSF): 20 diatomics with high bond orders (N2 ... U2, ThO)
# and ethane, ethene, ethyne. Each system: reference optimization at 4c Dirac-Coulomb CCSD(T) (contracted QZ,
# else TZ), then 8 points (R_e, +0.4 ... +2.8 A, frozen) x 2 bases (DZ, TZ) x 12 Hamiltonians (scalar NR, sfX2C,
# DKH2, DKH4, ZORA; 2c X2C, X2C-SNSO, ZORA-SO; 4c DC, DCG, DCB; DCB+QED with a Fermi nucleus), each with HF, DFT,
# MP2/CCSD/CCSD(T), CASSCF/NEVPT2/CASPT2 (DMRG for large active spaces), QTAIM, planes and cubes of rho, the
# Laplacian, ELF, H, ..., induced-current planes, and the wave-function files (WFX/Molden; for 4c the folder of the
# Anderson script).
#
#   ./catrina-dimers.sh redo-references [REGEX]   optimize again the systems left with the starting geometry
#   ./catrina-dimers.sh analyze                   ANALYSIS/: curves, bond data, checks of everything in results/
#   ./catrina-dimers.sh failures                  FAILURES_SUMMARY.txt (by cause, retry or not), FAILURES.txt and
#                                                 failures-<date>.tar.gz with the logs of every failed step
#   ./catrina-dimers.sh doctor                    all of it in one file to download: failures, USAGE.txt (memory and
#                                                 time per level), PRODUCTS.txt (images, films, wave functions),
#                                                 GEOMETRY.txt (bond lengths of every point), BLENDER.txt
#   ./catrina-dimers.sh cores N                   at most N cores of jobs at a time (e.g. cores 880)
#   ./catrina-dimers.sh retry [REGEX]             send again the failed jobs (only those matching REGEX)
#   ./catrina-dimers.sh images                    PNG previews (matplotlib) of planes and cubes of finished jobs
#   ./catrina-dimers.sh renders                   finished jobs made before Blender: sent again for their Blender
#                                                 images (4K), magnetic properties and current film only
#   ./catrina-dimers.sh blender                   is Blender usable here? (catrina-render check --test)
#   ./catrina-dimers.sh results-pack              results-<date>.tar.gz: results/, ANALYSIS/, reports (to download;
#                                                 without the wave functions and films)
#   ./catrina-dimers.sh wavefunctions-pack        wavefunctions-<date>.tar: the gzipped wave functions and films
#
# 3D images are rendered with Blender, with the engine of ALEBRIJE: cite Y. Barrera, C. A. S. Jimenez-Rosas,
# J. I. Salazar-Barrientos, T. Rocha-Rinza, J. S. M. Anderson, J. Comput. Chem. (submitted, 2026).
#   ./catrina-dimers.sh rebalance                 pending optimizations and high-level jobs to their queues again
#                                                 (opt_queue / large-memory hosts of q_residual)
#   ./catrina-dimers.sh start          start (or continue): at most 16 jobs in q_residual, checked every 10 min
#   ./catrina-dimers.sh status         summary now (REPORT.txt; INVENTORY.csv has every job)
#   ./catrina-dimers.sh watch          live view (Ctrl+C leaves it; the campaign goes on)
#   ./catrina-dimers.sh retry          send again the jobs that failed (their archives are opened again)
#   ./catrina-dimers.sh upgrade        after installing a new CATRINA build and unzipping the new package over
#                                      this folder: jobs in LSF are left alone, failed ones are sent again
#   ./catrina-dimers.sh stop [--kill]  stop the controller (--kill also removes the campaign's jobs from LSF)
#   ./catrina-dimers.sh plan           systems, levels and the number of jobs
#   ./catrina-dimers.sh selftest       checks the controller here with a simulated LSF (seconds; no CATRINA run)
#
# Settings (environment variables, before the first start):
#   CATRINA_HOME=/path/catrina-cluster   QUEUE=q_residual  CORES=8  MAX_ACTIVE=16  POLL=600 (s)
#   MEM_MB=(the most a node of the queue has)  WALL_MINUTES=0 (no run limit)  ONLY=REGEX (only these systems)
#   settings.json (optional) changes bases, stretches, the optimization levels, the virtual cutoff, ...
set -u
USER=${USER:-$(id -un)}; export USER
ROOT=$(cd "$(dirname "$0")" && pwd)
ST="$ROOT/state"
LIB="$ROOT/lib"
mkdir -p "$ST"
CMD=${1:-start}
find_catrina() {
    # CATRINA_HOME first; then folders the compute nodes see (/tmpu on Miztli) before the others (/baul1 is
    # not mounted on Miztli's compute nodes)
    local c
    for c in "${CATRINA_HOME:-}" "$ROOT/../catrina-cluster" "$ROOT/../../catrina-cluster" /tmpu/*/"$USER"/catrina-cluster \
             "$(dirname "$(dirname "$(command -v catrina 2>/dev/null || echo /x/x/x)")")" \
             "$HOME/catrina-cluster" /baul*/*/"$USER"/catrina-cluster; do
        [ -n "$c" ] && [ -f "$c/catrina-env.sh" ] && { (cd "$c" && pwd); return 0; }
    done
    return 1
}
lsf_unit() {   # unit of #BSUB -M: LSF_UNIT_FOR_LIMITS of lsf.conf (LSF 9.1 without it: KB)
    local conf b u
    for conf in "${LSF_ENVDIR:+$LSF_ENVDIR/lsf.conf}" /etc/lsf.conf; do [ -n "$conf" ] && [ -r "$conf" ] && break; conf=""; done
    if [ -z "$conf" ] && b=$(command -v bsub 2>/dev/null); then
        conf="$(dirname "$(dirname "$(dirname "$(dirname "$b")")")")/conf/lsf.conf"; [ -r "$conf" ] || conf=""
    fi
    [ -z "$conf" ] && { echo "MB lsf.conf-not-found:assumed-MB"; return; }
    u=$(awk -F= '$0 !~ /^[[:space:]]*#/ {k=$1; gsub(/[[:space:]]/,"",k); if (k=="LSF_UNIT_FOR_LIMITS") {v=$2; gsub(/["[:space:]]/,"",v); val=toupper(v)}} END{print val}' "$conf")
    case "$u" in KB|MB|GB|TB) echo "$u LSF_UNIT_FOR_LIMITS=$u($conf)" ;; *) echo "KB LSF_UNIT_FOR_LIMITS-absent-in-$conf:LSF-default" ;; esac
}
to_mb() {   # LSF sizes: 192G, 187.5G, 196608M, 201326592K, 192 GB, plain number = MB
    echo "$1" | awk '{v=$1; u=toupper($2 $1); gsub(/[0-9.]/,"",u); n=v; gsub(/[^0-9.]/,"",n);
        if (u ~ /^T/) n*=1048576; else if (u ~ /^G/) n*=1024; else if (u ~ /^K/) n/=1024; printf "%d\n", n}'
}
detect_mem() {   # the most memory a job of the queue can ask for: queue MEMLIMIT, else the smallest node of the queue
    local ml hosts h mins=0 m g
    ml=$(bqueues -l "$QUEUE" 2>/dev/null | awk '/MEMLIMIT/{getline; print $1, $2; exit}')
    if [ -n "$ml" ]; then to_mb "$ml"; return; fi
    hosts=$(bqueues -l "$QUEUE" 2>/dev/null | awk -F: '/^HOSTS:/{print $2; exit}' | tr -d '+/' )
    local list=""
    for h in $hosts; do
        [ "$h" = "all" ] && { list="all"; break; }
        g=$(bmgroup -w "$h" 2>/dev/null | awk 'NR>1{for(i=2;i<=NF;i++) print $i}' | tr -d '/')
        list="$list ${g:-$h}"
    done
    if [ "$list" = "all" ] || [ -z "$list" ]; then
        m=$(lshosts -w 2>/dev/null | awk 'NR>1 && $6 ~ /[0-9]/ {print $6}')
    else
        m=$(lshosts -w $list 2>/dev/null | awk 'NR>1 && $6 ~ /[0-9]/ {print $6}')
    fi
    for h in $m; do
        g=$(to_mb "$h"); [ "$g" -gt 0 ] && { [ $mins = 0 ] || [ "$g" -lt $mins ]; } && mins=$g
    done
    [ $mins -gt 0 ] && echo $(( mins * 90 / 100 )) || echo ""
}

setup() {
    [ -n "${MAX_ACTIVE:-}" ] && MAX_ACTIVE_SET=1
    QUEUE=${QUEUE:-q_residual}; CORES=${CORES:-8}; MAX_ACTIVE=${MAX_ACTIVE:-16}; POLL=${POLL:-600}
    CH=$(find_catrina) || { echo "CATRINA-cluster not found. Give it:  CATRINA_HOME=/path/to/catrina-cluster ./catrina-dimers.sh"; exit 1; }
    command -v bsub > /dev/null || { echo "bsub not found: this runs on a login node of Miztli (LSF)"; exit 1; }
    if [ -x "$CH/python/bin/python3" ]; then PY="$CH/python/bin/python3"
    elif [ -x "$CH/venv/bin/python" ]; then
        printf '#!/bin/bash\n. "%s/catrina-modules.sh" > /dev/null 2>&1\nexec "%s/venv/bin/python" "$@"\n' "$CH" "$CH" > "$ST/py"
        chmod +x "$ST/py"; PY="$ST/py"
    else PY=$(command -v python3); fi
    if [ -f "$ST/config.json" ] && [ -z "${MAX_ACTIVE_SET:-}" ]; then        # keep the limit chosen before
        MAX_ACTIVE=$("$PY" -c "import json,sys; print(json.load(open(sys.argv[1])).get('max_active', $MAX_ACTIVE))" "$ST/config.json")
    fi
    if [ -f "$ST/config.json" ] && [ -z "${MEM_MB:-}" ]; then
        MEM_MB=$("$PY" -c "import json,sys; print(json.load(open(sys.argv[1]))['mem_mb'])" "$ST/config.json")
        MEMSRC="as before (state/config.json)"
    elif [ -z "${MEM_MB:-}" ]; then
        MEM_MB=$(detect_mem)
        if [ -z "$MEM_MB" ] || [ "$MEM_MB" -lt 4000 ]; then MEM_MB=64000; MEMSRC="default (could not read the queue or its nodes)"
        else MEMSRC="the most a node of $QUEUE has (90%)"; fi
    else MEMSRC="MEM_MB"; fi
    set -- $(lsf_unit); LIMIT_UNIT=$1; local usrc="${2:-}"
    case "$LIMIT_UNIT" in KB) MEM_LIMIT=$((MEM_MB * 1024)) ;; GB) MEM_LIMIT=$(((MEM_MB + 1023) / 1024)) ;;
                          TB) MEM_LIMIT=1 ;; *) MEM_LIMIT=$MEM_MB ;; esac
    {   echo "# written by catrina-dimers.sh $(date)"
        printf 'export PATH=%q\n' "$PATH"
        env | grep -E '^(LSF_|LSB_|LS_)[A-Z_]*=' | grep -vE '^LSB_(JOBID|JOBINDEX|JOBNAME)=' | \
            while IFS='=' read -r k v; do printf 'export %s=%q\n' "$k" "$v"; done
        printf 'ROOT=%q\nPY=%q\nPOLL=%q\nCH=%q\n' "$ROOT" "$PY" "$POLL" "$CH"
    } > "$ST/env.sh"
    "$PY" - "$ST/config.json" "$CH" "$PY" "$QUEUE" "$CORES" "$MAX_ACTIVE" "$MEM_MB" "$POLL" "$MEMSRC" "$LIMIT_UNIT" \
        "$MEM_LIMIT" "${WALL_MINUTES:-0}" "${ONLY:-}" <<'PYEOF'
import json, os, sys
a = sys.argv[1:]
p = a[0]
d = json.load(open(p)) if os.path.exists(p) else {}
d.update(catrina_home=a[1], py=a[2], queue=a[3], cores=int(a[4]), max_active=int(a[5]), mem_mb=int(a[6]),
         poll=int(a[7]), mem_source=a[8], limit_unit=a[9], mem_limit=int(a[10]), wall_minutes=int(a[11]))
if "only" not in d:
    d["only"] = a[12]
json.dump(d, open(p, "w"), indent=1)
PYEOF
    local inst want
    inst=$("$PY" -c "from catrina._build import build; print(build().split()[0])" 2>/dev/null)
    want=$(cat "$ROOT/BUILD" 2>/dev/null)
    echo "CATRINA-cluster : $CH  (build ${inst:-unknown})"
    if [ -n "$inst" ] && [ -n "$want" ] && [ "$inst" != "$want" ] && [ "$inst" != unknown ]; then
        echo "STOP            : this campaign was made with CATRINA build $want; the one the compute nodes will use"
        echo "                  ($CH) is build $inst: the jobs need the new one. Nothing was changed (the controller"
        echo "                  that was running still runs). Update CATRINA-cluster with the installer of build $want"
        echo "                  (head -2 CATRINA_v1.0_cluster.sh must say 'build $want'; Python and libraries stay):"
        echo ""
        echo "    cp CATRINA_v1.0_cluster.sh $CH/ && (cd $CH && bash CATRINA_v1.0_cluster.sh)"
        echo "    ./catrina-dimers.sh $CMD"
        echo ""
        echo "                  ALLOW_OLD_BUILD=1 ./catrina-dimers.sh $CMD runs it anyway."
        [ "${ALLOW_OLD_BUILD:-0}" = 1 ] || exit 3
    fi
    echo "queue           : $QUEUE, $CORES cores per job, at most $MAX_ACTIVE jobs in LSF at a time, check every $POLL s"
    echo "memory per job  : $MEM_MB MB  ($MEMSRC) -> #BSUB -M $MEM_LIMIT ($LIMIT_UNIT: $usrc)"
    case "$CH$ROOT" in /baul*) echo "WARNING         : /baul1 is not visible from Miztli's compute nodes: put CATRINA-cluster and this folder"
                                echo "                  in /tmpu (the first job, a 1-minute probe, checks it and stops everything if not)" ;; esac
}

install_clock() {
    local line="*/10 * * * * $ROOT/catrina-dimers.sh ensure >> $ST/cron.log 2>&1 # catrina-dimers:$ROOT"
    if ( crontab -l 2>/dev/null | grep -v "catrina-dimers:$ROOT"; echo "$line" ) | crontab - 2>/dev/null; then
        echo "clock           : cron checks every 10 minutes that the controller is alive and restarts it if not"
    else
        echo "clock           : crontab is not allowed here; the controller runs with nohup (if the login node"
        echo "                  restarts, run ./catrina-dimers.sh start again: it continues where it was)"
    fi
}

start_daemon() {
    rm -f "$ST/STOPPED" "$ST/FINISHED" "$ROOT/PROBLEM.txt"
    nohup setsid "$PY" "$LIB/controller.py" run "$ROOT" > "$ST/controller.out" 2>&1 < /dev/null &
    sleep 3
    echo "controller      : running in the background ($(cat "$ST/controller.pid" 2>/dev/null)); log: state/controller.log"
}

take_controller() {
    # stop the controller if it runs on this login node; a pid file of a controller that already left (stop, a
    # crash, a reboot) is cleared. Only a controller that beats on ANOTHER login node stops the command (returns 1)
    TOOK=0
    [ -f "$ST/controller.pid" ] || return 0
    read -r h p < "$ST/controller.pid"
    if [ "${h%%.*}" = "$(hostname -s 2>/dev/null || hostname)" ] || [ "$h" = "$(hostname)" ]; then
        if kill -0 "$p" 2>/dev/null; then
            kill "$p" 2>/dev/null
            for _ in 1 2 3 4 5 6 7 8 9 10; do kill -0 "$p" 2>/dev/null || break; sleep 1; done
            TOOK=1
        fi
        rm -f "$ST/controller.pid" "$ST/heartbeat"
        return 0
    fi
    if [ "$(beat_age)" -lt 1500 ]; then
        echo "the controller runs on $h (pid $p): log in to $h to run this (ssh $h)"; return 1
    fi
    rm -f "$ST/controller.pid" "$ST/heartbeat"          # it left long ago
    return 0
}

pause_daemon() {
    # commands that change state/jobs.json stop the controller first (it keeps the jobs in memory and would write
    # its copy over theirs), then start it again: nothing in LSF is touched
    take_controller || exit 1
    PAUSED=$TOOK
}

resume_daemon() {
    [ -f "$ST/STOPPED" ] && [ "$PAUSED" != 1 ] && return 0
    install_clock >/dev/null
    start_daemon
}

beat_age() { [ -f "$ST/heartbeat" ] && echo $(( $(date +%s) - $(stat -c %Y "$ST/heartbeat") )) || echo 999999; }

case "$CMD" in
start)
    setup
    "$PY" "$LIB/controller.py" check-blender "$ROOT" || true
    install_clock
    start_daemon
    echo
    echo "Follow it: ./catrina-dimers.sh watch (or status). Results: REPORT.txt, INVENTORY.csv, results/ (small files),"
    echo "archive/<system>/<system>-<point>.tar.xz (everything of a finished point, wave functions included)."
    ;;
ensure)
    . "$ST/env.sh"
    if [ -f "$ST/FINISHED" ] || [ -f "$ST/STOPPED" ]; then
        crontab -l 2>/dev/null | grep -v "catrina-dimers:$ROOT" | crontab - 2>/dev/null; exit 0
    fi
    if [ "$(beat_age)" -lt $(( 2 * POLL + 300 )) ]; then exit 0; fi
    inst=$("$PY" -c "from catrina._build import build; print(build().split()[0])" 2>/dev/null)
    if [ -n "$inst" ] && [ "$inst" != "$(cat "$ROOT/BUILD" 2>/dev/null)" ] && [ "${ALLOW_OLD_BUILD:-0}" != 1 ]; then
        echo "$(date '+%F %T') cron: not restarting the controller: CATRINA-cluster is build $inst, this campaign needs $(cat "$ROOT/BUILD") (update it, then ./catrina-dimers.sh upgrade)" >> "$ST/controller.log"
        exit 0
    fi
    echo "$(date '+%F %T') cron: the controller was not beating (last beat $(beat_age) s ago): starting it again on $(hostname)" >> "$ST/controller.log"
    nohup setsid "$PY" "$LIB/controller.py" run "$ROOT" > "$ST/controller.out" 2>&1 < /dev/null &
    ;;
status)
    . "$ST/env.sh"; "$PY" "$LIB/controller.py" report "$ROOT"; sed -n '1,40p' "$ROOT/REPORT.txt"
    echo; echo "controller: last beat $(beat_age) s ago ($(cat "$ST/controller.pid" 2>/dev/null))"; echo "details: $ROOT/REPORT.txt, $ROOT/INVENTORY.csv" ;;
watch)
    . "$ST/env.sh"
    while true; do
        clear 2>/dev/null || printf '\n\n'
        sed -n '1,6p' "$ROOT/REPORT.txt" 2>/dev/null
        echo; echo "IN LSF NOW:"
        "$PY" -c "
import json,sys,time
d=json.load(open(sys.argv[1]))
for j,r in sorted(d['jobs'].items()):
    if r['state']=='queued': print('  %-60s job %-9s %5d min' % (j, r['lsf'], (time.time()-r['submitted'])/60))" "$ST/jobs.json" 2>/dev/null
        echo; echo "LAST EVENTS:"
        tail -12 "$ST/controller.log" 2>/dev/null | cut -c1-160
        echo; echo "(refreshes every 30 s; Ctrl+C leaves the view, the campaign goes on)"
        sleep 30
    done ;;
retry)
    . "$ST/env.sh"; pause_daemon
    "$PY" "$LIB/controller.py" retry "$ROOT" "${2:-}"
    rm -f "$ST/STOPPED"; resume_daemon ;;
cores)
    # ./catrina-dimers.sh cores 880: at most 880 cores of jobs at a time (880 / cores per job); taken at the next check
    . "$ST/env.sh"
    [ -n "${2:-}" ] || { echo "usage: ./catrina-dimers.sh cores N"; exit 1; }
    "$PY" "$LIB/controller.py" cores "$ROOT" "$2" ;;
usage)
    . "$ST/env.sh"; pause_daemon
    "$PY" "$LIB/controller.py" usage "$ROOT"
    resume_daemon ;;
products)
    . "$ST/env.sh"; "$PY" "$LIB/controller.py" products "$ROOT" ;;
geometry)
    . "$ST/env.sh"; "$PY" "$LIB/controller.py" geometry "$ROOT" ;;
doctor)
    # everything to look at, in one file to download: failures by cause and their logs, memory/time, products,
    # geometries, the report and the controller log
    . "$ST/env.sh"; pause_daemon
    "$PY" "$LIB/controller.py" usage "$ROOT" > /dev/null
    resume_daemon >/dev/null
    "$PY" "$LIB/controller.py" report "$ROOT"
    "$PY" "$LIB/controller.py" products "$ROOT" > /dev/null
    "$PY" "$LIB/controller.py" geometry "$ROOT" > /dev/null
    CH=${CH:-$("$PY" -c "import json,sys; print(json.load(open(sys.argv[1]))['catrina_home'])" "$ST/config.json")}
    { "$CH/bin/catrina-render" check; echo; echo "== Blender probe on a compute node:";
      cat "$ST/blender_probe.result" 2>/dev/null || echo "(not run yet)"; } > "$ROOT/BLENDER.txt" 2>&1 || true
    "$PY" "$LIB/controller.py" failures "$ROOT"
    echo
    echo "download (on your PC):  scp -J ivan@132.248.11.145 cajr_a@132.247.177.99:$ROOT/failures-*.tar.gz ." ;;
upgrade)
    # after: CATRINA_v1.0_cluster.sh of the new build installed, and this package unzipped over the campaign
    # folder (unzip -o: lib/, catrina-dimers.sh, BUILD change; state/, settings.json and every job stay)
    [ -f "$ST/jobs.json" ] || { echo "no campaign here yet: use ./catrina-dimers.sh start"; exit 1; }
    # first the build check (setup stops when CATRINA-cluster is older than this package): the running
    # controller is left alone until the new one can really start
    setup
    take_controller || exit 1
    [ "$TOOK" = 1 ] && echo "controller of the old version stopped"
    . "$ST/env.sh"
    # Blender in its own process, with a time limit (a test render on the login node)
    timeout 900 "$PY" "$LIB/controller.py" check-blender "$ROOT" || echo "Blender check: see ./catrina-dimers.sh blender"
    "$PY" "$LIB/controller.py" upgrade "$ROOT" "$(cat "$ROOT/BUILD")"
    rc=$?
    if [ "$rc" -ne 0 ]; then
        echo "the upgrade step stopped (exit $rc$([ "$rc" = 137 ] && echo ': killed, by the login node limits?')): it is"
        echo "safe to run ./catrina-dimers.sh upgrade again, it continues"
    fi
    install_clock
    start_daemon ;;
redo-references)
    # systems whose reference is the starting value: optimize again (large-memory queue of settings.json) and
    # make their points again from the new reference (old point folders -> superseded/, kept)
    [ -f "$ST/jobs.json" ] || { echo "no campaign here yet"; exit 1; }
    setup
    take_controller || exit 1
    "$PY" "$LIB/controller.py" redo-references "$ROOT" "${2:-}"
    rm -f "$ST/STOPPED"
    install_clock
    start_daemon ;;
analyze)
    setup; . "$ST/env.sh"
    "$PY" "$LIB/controller.py" harvest-all "$ROOT"
    "$PY" "$LIB/analyze.py" "$ROOT/results" "$ROOT/ANALYSIS" ;;
images)
    setup; . "$ST/env.sh"
    . "$CH/catrina-env.sh"
    nohup "$PY" "$LIB/controller.py" images "$ROOT" > "$ST/images.log" 2>&1 &
    echo "drawing in the background (nice 19): tail -f $ST/images.log" ;;
renders)
    setup; . "$ST/env.sh"; pause_daemon
    "$PY" "$LIB/controller.py" renders "$ROOT"
    resume_daemon ;;
blender)
    setup; . "$ST/env.sh"
    "$CH/bin/catrina-render" check --test ;;
wavefunctions-pack)
    setup; . "$ST/env.sh"
    "$PY" "$LIB/controller.py" harvest-all "$ROOT"
    out="$ROOT/../catrina-dimers-wavefunctions-$(date +%Y%m%d-%H%M).tar"
    (cd "$ROOT" && find results \( -path "*/wavefunctions/*" -o -name "*.mp4" \) -print0 | tar --null -cf "$out" -T -)
    ls -lh "$out" ;;
failures)
    setup; . "$ST/env.sh"
    "$PY" "$LIB/controller.py" failures "$ROOT" ;;
results-pack)
    setup; . "$ST/env.sh"
    "$PY" "$LIB/controller.py" harvest-all "$ROOT"
    "$PY" "$LIB/analyze.py" "$ROOT/results" "$ROOT/ANALYSIS" >/dev/null
    "$PY" "$LIB/controller.py" failures "$ROOT" >/dev/null
    "$PY" "$LIB/controller.py" products "$ROOT" >/dev/null
    out="$ROOT/../catrina-dimers-results-$(date +%Y%m%d-%H%M).tar.gz"
    (cd "$ROOT" && tar -czf "$out" --exclude="*/wavefunctions" --exclude="*.mp4" results ANALYSIS FAILURES.txt FAILURES_SUMMARY.txt REPORT.txt INVENTORY.csv PRODUCTS.txt state/jobs.json state/controller.log $(ls USAGE.txt GEOMETRY.txt 2>/dev/null))
    ls -lh "$out" ;;
rebalance)
    [ -f "$ST/jobs.json" ] || { echo "no campaign here yet"; exit 1; }
    setup
    take_controller || exit 1
    "$PY" "$LIB/controller.py" rebalance "$ROOT"
    rm -f "$ST/STOPPED"
    install_clock
    start_daemon ;;
stop)
    touch "$ST/STOPPED"
    take_controller || echo "(it leaves at its next check)"
    crontab -l 2>/dev/null | grep -v "catrina-dimers:$ROOT" | crontab - 2>/dev/null
    if [ "${2:-}" = "--kill" ]; then
        . "$ST/env.sh"
        "$PY" -c "
import json,sys
d=json.load(open(sys.argv[1]))
print(' '.join(r['lsf'] for r in d['jobs'].values() if r['state']=='queued' and r['lsf']))" "$ST/jobs.json" | xargs -r bkill
    fi
    echo "controller stopped; ./catrina-dimers.sh start (or upgrade) continues later" ;;
plan)
    "${PY:-python3}" "$LIB/plan.py" ;;
selftest)
    "${PY:-python3}" "$LIB/selftest.py" ;;
*)
    sed -n '2,44p' "$0" ;;
esac
