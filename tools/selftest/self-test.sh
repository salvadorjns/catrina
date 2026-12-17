#!/bin/bash
# CATRINA self-test on Miztli (LSF): every combination of what CATRINA computes, on water, one LSF job per card.
#
#   ./self-test.sh                start (or continue): sends the cases, at most 8 jobs in q_residual at a time
#   ./self-test.sh watch          live view (the clock): progress, jobs running, last results (Ctrl+C leaves it)
#   ./self-test.sh status         the summary now (REPORT.txt has everything)
#   ./self-test.sh only REGEX     start with only the cases whose id matches REGEX (e.g. 'corr_dhf|qed_')
#   ./self-test.sh retry-failed   send again the cases that failed
#   ./self-test.sh stop [--kill]  stop the controller (--kill also removes this self-test's jobs from LSF)
#   ./self-test.sh list           the cases, by category
#
# Settings (environment variables, before the first start):
#   CATRINA_HOME=/path/catrina-cluster   where CATRINA-cluster is (default: found by itself)
#   QUEUE=q_residual  CORES=8  MAX_ACTIVE=8  MEM_MB=(the most a node of the queue has, see below)  POLL=60
#   DEADLINE=06:45 (everything is over and reported by then)  WALL_CAP=150 (minutes, longest single case)
set -u
USER=${USER:-$(id -un)}; export USER
ROOT=$(cd "$(dirname "$0")" && pwd)
ST="$ROOT/state"
mkdir -p "$ST" "$ROOT/runs" "$ROOT/logs/PASS" "$ROOT/logs/FAIL" "$ROOT/logs/GAP" "$ROOT/logs/TIMEOUT"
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
    QUEUE=${QUEUE:-q_residual}; CORES=${CORES:-8}; MAX_ACTIVE=${MAX_ACTIVE:-8}; POLL=${POLL:-60}
    CH=$(find_catrina) || { echo "CATRINA-cluster not found. Give it:  CATRINA_HOME=/path/to/catrina-cluster ./self-test.sh"; exit 1; }
    command -v bsub > /dev/null || { echo "bsub not found: this runs on a login node of Miztli (LSF)"; exit 1; }
    if [ -x "$CH/python/bin/python3" ]; then PY="$CH/python/bin/python3"
    elif [ -x "$CH/venv/bin/python" ]; then
        printf '#!/bin/bash\n. "%s/catrina-modules.sh" > /dev/null 2>&1\nexec "%s/venv/bin/python" "$@"\n' "$CH" "$CH" > "$ST/py"
        chmod +x "$ST/py"; PY="$ST/py"
    else PY=$(command -v python3); fi
    if [ -z "${MEM_MB:-}" ]; then
        MEM_MB=$(detect_mem)
        if [ -z "$MEM_MB" ] || [ "$MEM_MB" -lt 4000 ]; then
            MEM_MB=64000; MEMSRC="default (could not read the queue or its nodes)"
        else MEMSRC="the most a node of $QUEUE has (90%)"; fi
    else MEMSRC="MEM_MB"; fi
    {   echo "# written by self-test.sh $(date)"
        printf 'export PATH=%q\n' "$PATH"
        env | grep -E '^(LSF_|LSB_|LS_)[A-Z_]*=' | grep -vE '^LSB_(JOBID|JOBINDEX|JOBNAME)=' | \
            while IFS='=' read -r k v; do printf 'export %s=%q\n' "$k" "$v"; done
        printf 'ROOT=%q\nPY=%q\nQUEUE=%q\nCORES=%q\nMAX_ACTIVE=%q\nMEM_MB=%q\nPOLL=%q\n' \
            "$ROOT" "$PY" "$QUEUE" "$CORES" "$MAX_ACTIVE" "$MEM_MB" "$POLL"
    } > "$ST/env.sh"
    "$PY" -c "import json,sys; json.dump(dict(catrina_home=sys.argv[1], py=sys.argv[2], queue=sys.argv[3], cores=int(sys.argv[4]), max_active=int(sys.argv[5]), mem_mb=int(sys.argv[6]), poll=int(sys.argv[7]), mem_source=sys.argv[8]), open(sys.argv[9],'w'), indent=1)" \
        "$CH" "$PY" "$QUEUE" "$CORES" "$MAX_ACTIVE" "$MEM_MB" "$POLL" "$MEMSRC" "$ST/config.json"
    local inst want
    inst=$("$PY" -c "from catrina._build import build; print(build().split()[0])" 2>/dev/null)
    want=$("$PY" -c "import json,sys; print(json.load(open(sys.argv[1])).get('catrina_build',''))" "$ROOT/manifest.json" 2>/dev/null)
    echo "CATRINA-cluster : $CH  (build ${inst:-unknown})"
    if [ -n "$inst" ] && [ -n "$want" ] && [ "$inst" != "$want" ] && [ "$inst" != unknown ]; then
        echo "STOP            : this self-test was made with CATRINA build $want; the one the compute nodes will use"
        echo "                  ($CH) is build $inst. Fixes made since $inst would be missing and their failures"
        echo "                  would show up again, so the self-test does not start."
        local other="" d
        for d in /baul*/*/"$USER"/catrina-cluster /baul*/"$USER"/catrina-cluster "$HOME"/catrina-cluster; do
            [ -f "$d/CATRINA_v1.0_cluster.sh" ] && [ "$d" != "$CH" ] && { other="$d/CATRINA_v1.0_cluster.sh"; break; }
        done
        echo "                  Update that folder (seconds; Python and libraries stay):"
        echo ""
        if [ -n "$other" ]; then
            echo "    cp $other $CH/"
        else
            echo "    cp CATRINA_v1.0_cluster.sh $CH/        # the installer of build $want"
        fi
        echo "    (cd $CH && bash CATRINA_v1.0_cluster.sh)"
        echo "    ./self-test.sh"
        echo ""
        [ -n "$other" ] && echo "                  (the copy in ${other%/CATRINA_v1.0_cluster.sh} cannot be used: the compute nodes do not see /baul1)"
        echo "                  ALLOW_OLD_BUILD=1 ./self-test.sh runs it anyway."
        [ "${ALLOW_OLD_BUILD:-0}" = 1 ] || exit 3
    fi
    echo "queue           : $QUEUE, $CORES cores per job, at most $MAX_ACTIVE jobs in the queue at a time"
    set -- $(lsf_unit); LIMIT_UNIT=$1; local usrc="${2:-}"
    case "$LIMIT_UNIT" in KB) MEM_LIMIT=$((MEM_MB * 1024)) ;; GB) MEM_LIMIT=$(((MEM_MB + 1023) / 1024)) ;;
                          TB) MEM_LIMIT=1 ;; *) MEM_LIMIT=$MEM_MB ;; esac
    printf 'LIMIT_UNIT=%q\nMEM_LIMIT=%q\n' "$LIMIT_UNIT" "$MEM_LIMIT" >> "$ST/env.sh"
    # DEADLINE=HH:MM (login-node clock): every job gets a run limit that ends before it, no job is sent in its
    # last 10 minutes, and at the deadline the report is closed; WALL_CAP = longest run of one case (minutes)
    DL_EPOCH=0
    MANI() { "$PY" -c "import json,sys; v=json.load(open(sys.argv[1])).get(sys.argv[2], ''); print('' if v is None else v)" "$ROOT/manifest.json" "$1" 2>/dev/null; }
    DEADLINE=${DEADLINE-$(MANI default_deadline)}
    WALL_CAP=${WALL_CAP:-$(MANI wall_cap)}
    if [ -n "${DEADLINE:-}" ]; then
        DL_EPOCH=$(date -d "today ${DEADLINE}" +%s 2>/dev/null || echo 0)
        [ "$DL_EPOCH" -gt 0 ] && [ "$DL_EPOCH" -le "$(date +%s)" ] && DL_EPOCH=$(date -d "tomorrow ${DEADLINE}" +%s)
    fi
    printf 'DEADLINE_EPOCH=%q\nWALL_CAP=%q\n' "$DL_EPOCH" "${WALL_CAP:-150}" >> "$ST/env.sh"
    "$PY" -c "import json,sys; d=json.load(open(sys.argv[1])); d.update(deadline=int(sys.argv[2]), wall_cap=int(sys.argv[3])); json.dump(d, open(sys.argv[1],'w'), indent=1)" "$ST/config.json" "$DL_EPOCH" "${WALL_CAP:-150}"
    [ "$DL_EPOCH" -gt 0 ] && echo "deadline        : $(date -d @"$DL_EPOCH" '+%a %H:%M') - every job ends before it; at most ${WALL_CAP:-150} min per case"
    "$PY" -c "import json,sys; d=json.load(open(sys.argv[1])); d.update(limit_unit=sys.argv[2], mem_limit=int(sys.argv[3])); json.dump(d, open(sys.argv[1],'w'), indent=1)" "$ST/config.json" "$LIMIT_UNIT" "$MEM_LIMIT"
    echo "memory per job  : $MEM_MB MB  ($MEMSRC; MEM_MB=... to change it) -> #BSUB -M $MEM_LIMIT ($LIMIT_UNIT: $usrc)"
    case "$CH$ROOT" in /baul*) echo "WARNING         : /baul1 is not visible from Miztli's compute nodes: put CATRINA-cluster and this folder"
                                echo "                  in /tmpu (the first job, a 1-minute probe, checks it and stops everything if not)" ;; esac
}

install_clock() {
    local line="*/10 * * * * $ROOT/selftest/daemon.sh --ensure $ROOT >> $ST/cron.log 2>&1 # catrina-selftest:$ROOT"
    if ( crontab -l 2>/dev/null | grep -v "catrina-selftest:$ROOT"; echo "$line" ) | crontab - 2>/dev/null; then
        echo "clock           : cron checks the controller every 10 minutes and restarts it if it stopped"
    else
        echo "clock           : crontab is not allowed here; the controller runs with nohup (if the login node"
        echo "                  restarts, run ./self-test.sh again: it continues where it was)"
    fi
}

start_daemon() {
    rm -f "$ST/STOPPED" "$ST/FINISHED" "$ST/probe.ok" "$ST/probe.jid" "$ST/probe.result" "$ST/quickfail" "$ROOT/PROBLEM.txt"
    nohup setsid "$ROOT/selftest/daemon.sh" "$ROOT" > /dev/null 2>&1 < /dev/null &
    sleep 3
    echo "controller      : running in the background ($(cat "$ST/daemon.pid" 2>/dev/null)); log: state/controller.log"
}

ids_all() { "${PY:-python3}" -c "import json,sys; [print(c['id']) for c in json.load(open(sys.argv[1]))['cases']]" "$ROOT/manifest.json"; }

case "$CMD" in
start|only)
    setup
    if [ "$CMD" = only ]; then
        ids_all | grep -E "${2:?give a regular expression}" > "$ST/todo.txt"
    elif [ ! -s "$ST/todo.txt" ]; then
        ids_all > "$ST/todo.txt"
    fi
    echo "cases           : $(wc -l < "$ST/todo.txt") (list: ./self-test.sh list)"
    install_clock
    start_daemon
    echo
    echo "Results while it runs: ./self-test.sh watch   (or status). Everything finished: REPORT.txt, logs/PASS,"
    echo "logs/FAIL (FAILURE.txt explains each failure) and catrina-selftest-logs.tar.gz to send back."
    ;;
retry-failed)
    . "$ST/env.sh"
    n=0
    for f in "$ROOT"/runs/*/status.json; do
        [ -e "$f" ] || continue
        if grep -q '"status": "FAIL"' "$f"; then
            id=$(basename "$(dirname "$f")"); rm -f "$ST/$id.jobid" "$ST/$id.done" "$ST/$id.refused" "$f"; n=$((n + 1))
        fi
    done
    echo "$n failed cases will be sent again"
    install_clock; start_daemon ;;
stop)
    touch "$ST/STOPPED"
    crontab -l 2>/dev/null | grep -v "catrina-selftest:$ROOT" | crontab - 2>/dev/null
    if [ "${2:-}" = "--kill" ]; then
        for f in "$ST"/*.jobid; do
            [ -e "$f" ] || continue; id=$(basename "$f" .jobid); [ -f "$ST/$id.done" ] || bkill "$(cat "$f")" 2>/dev/null
        done
    fi
    echo "controller stopped (it leaves within $(grep -o 'POLL=[0-9]*' "$ST/env.sh" 2>/dev/null | cut -d= -f2) s); ./self-test.sh continues later" ;;
status)
    . "$ST/env.sh"; "$PY" "$ROOT/selftest/report.py" "$ROOT"; echo; echo "details: $ROOT/REPORT.txt" ;;
watch)
    . "$ST/env.sh"
    while true; do
        clear 2>/dev/null || printf '\n\n'
        "$PY" "$ROOT/selftest/report.py" "$ROOT" | head -4
        echo
        echo "IN THE QUEUE NOW:"
        for f in "$ST"/*.jobid; do
            [ -e "$f" ] || continue; id=$(basename "$f" .jobid); [ -f "$ST/$id.done" ] && continue
            s=$(cat "$ST/$id.lsf" 2>/dev/null); t=$(( $(date +%s) - $(cat "$ST/$id.submitted" 2>/dev/null || date +%s) ))
            printf '  %-36s %-5s job %-8s %3d min   %s\n' "$id" "${s:-?}" "$(cat "$f")" $((t / 60)) \
                "$(tail -1 "$ROOT/runs/$id/card.log" 2>/dev/null | cut -c1-60)"
        done
        echo
        echo "LAST RESULTS:"
        grep -E 'finished|bsub did not|probe|STOPPED|preempted|WARNING' "$ST/controller.log" 2>/dev/null | tail -12 | cut -c1-150
        echo
        echo "(refreshes every 20 s; Ctrl+C leaves the view, the tests go on)"
        sleep 20
    done ;;
list)
    python3 -c "
import json,sys
m=json.load(open(sys.argv[1])); cat=None
for c in m['cases']:
    if c['cat']!=cat: cat=c['cat']; print(); print(cat)
    print('  %-36s %s' % (c['id'], c['title']))" "$ROOT/manifest.json" ;;
*)
    sed -n '2,17p' "$0" ;;
esac
