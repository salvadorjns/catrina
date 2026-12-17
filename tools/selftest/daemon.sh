#!/bin/bash
# CATRINA self-test controller ("the clock"): keeps at most MAX_ACTIVE jobs in the queue, sends the next case as
# soon as one ends, checks every finished job, copies its files into logs/PASS or logs/FAIL and rewrites the
# report.  Runs in the background (nohup), 24/7, until every case is finished; cron restarts it if it dies.
#
#   daemon.sh ROOT              run the loop (self-test.sh starts it)
#   daemon.sh --ensure ROOT     (cron, every 10 minutes) start the loop if it is not beating
ENSURE=0
if [ "$1" = "--ensure" ]; then ENSURE=1; shift; fi
ROOT=${1:-$(cd "$(dirname "$0")/.." && pwd)}
ST="$ROOT/state"
[ -f "$ST/env.sh" ] || { echo "no $ST/env.sh: run self-test.sh first"; exit 1; }
. "$ST/env.sh"
LOG="$ST/controller.log"
HB="$ST/heartbeat"
say() { echo "$(date '+%Y-%m-%d %H:%M:%S') $*" >> "$LOG"; }
beat_age() { [ -f "$HB" ] && echo $(( $(date +%s) - $(stat -c %Y "$HB") )) || echo 999999; }
uncron() { crontab -l 2>/dev/null | grep -v "catrina-selftest:$ROOT" | crontab - 2>/dev/null; }

if [ $ENSURE = 1 ]; then
    if [ -f "$ST/FINISHED" ] || [ -f "$ST/STOPPED" ]; then uncron; exit 0; fi
    if [ "$(beat_age)" -lt $(( 3 * POLL + 120 )) ]; then exit 0; fi
    say "cron: the controller was not beating (last beat $(beat_age) s ago): starting it again on $(hostname)"
    nohup setsid "$ROOT/selftest/daemon.sh" "$ROOT" > /dev/null 2>&1 < /dev/null &
    exit 0
fi

# one controller only: another one beating means this one leaves
if [ "$(beat_age)" -lt $(( 2 * POLL + 30 )) ] && [ -f "$ST/daemon.pid" ] && [ "$(cat "$ST/daemon.pid")" != "$(hostname) $$" ]; then
    echo "a controller is already running: $(cat "$ST/daemon.pid")"; exit 0
fi
echo "$(hostname) $$" > "$ST/daemon.pid"
rm -f "$ST/STOPPED"
say "controller started on $(hostname), pid $$: at most $MAX_ACTIVE jobs in $QUEUE, $CORES cores, $MEM_MB MB each"
trap 'say "controller stopped (signal)"; exit 0' TERM INT HUP

own_status() {   # $1 id, $2 LSF job id: runs/<id>/status.json was written by that job
    grep -qs "\"jobid\": \"$2\"" "$ROOT/runs/$1/status.json"
}

stop_all() {   # $1 = message: stop the controller with an explicit reason (in the log, PROBLEM.txt and the report)
    say "STOPPED: $1"
    { echo "CATRINA self-test stopped $(date '+%F %T')"; echo; echo "$1"; } > "$ROOT/PROBLEM.txt"
    touch "$ST/STOPPED"; uncron
    "$PY" "$ROOT/selftest/report.py" "$ROOT" > "$ST/last_summary.txt" 2>> "$LOG"
    exit 0
}

probe() {   # one job on a compute node checks that it sees CATRINA and this folder: 0 ok, 1 wait
    [ -f "$ST/probe.ok" ] && return 0
    local jid stat
    if [ ! -f "$ST/probe.jid" ]; then
        local CH; CH=$("$PY" -c "import json,sys; print(json.load(open(sys.argv[1]))['catrina_home'])" "$ST/config.json")
        cat > "$ST/probe.sh" <<EOF
#!/bin/bash
#BSUB -J ct_probe
#BSUB -q $QUEUE
#BSUB -n $CORES
#BSUB -R "span[ptile=$CORES]"
#BSUB -M ${MEM_LIMIT:-$MEM_MB}
#BSUB -W 15
#BSUB -o $ST/probe.%J.out
#BSUB -e $ST/probe.%J.err
P=""
for f in "$CH/catrina-env.sh" "$CH/bin/catrina" "$ROOT/selftest/check.py" "$ROOT/manifest.json" "$PY"; do
    [ -r "\$f" ] || P="\$P cannot-read:\$f"
done
. "$CH/catrina-env.sh" 2>/dev/null && catrina-job --help > /dev/null 2>&1 || P="\$P CATRINA-does-not-start-there"
"$PY" -c 1 2>/dev/null || P="\$P python-does-not-run:$PY"
echo "host=\$(hostname) problems=\${P:-none}" > "$ST/probe.result"
EOF
        rm -f "$ST/probe.result"
        jid=$(bsub < "$ST/probe.sh" 2>&1 | sed -n 's/.*Job <\([0-9][0-9]*\)>.*/\1/p' | head -1)
        [ -n "$jid" ] || { say "bsub did not accept the probe job (state/probe.sh); trying again next round"; return 1; }
        echo "$jid" > "$ST/probe.jid"; date +%s > "$ST/probe.submitted"
        say "sent the probe job $jid: a compute node checks that it sees CATRINA ($CH) and this folder before the cases go"
        return 1
    fi
    jid=$(cat "$ST/probe.jid")
    stat=$(awk -v j="$jid" '$1==j {print $3}' "$ST/bjobs.txt")
    case "$stat" in PEND|RUN|PSUSP|USUSP|SSUSP) return 1 ;; esac
    if [ -z "$stat" ] && [ $(( $(date +%s) - $(cat "$ST/probe.submitted") )) -lt 120 ]; then return 1; fi
    if grep -q 'problems=none' "$ST/probe.result" 2>/dev/null; then
        touch "$ST/probe.ok"; say "probe OK on $(sed -n 's/^host=\([^ ]*\).*/\1/p' "$ST/probe.result"): the cases go"; return 0
    fi
    if [ -f "$ST/probe.result" ]; then
        stop_all "The probe job $jid ran on a compute node and found: $(cut -d' ' -f2- "$ST/probe.result"). The compute nodes must see CATRINA-cluster and this folder (on Miztli: /tmpu, not /baul1). Fix it and run ./self-test.sh again."
    fi
    stop_all "The probe job $jid ended ($stat) without writing $ST/probe.result: the compute nodes cannot write in this folder ($ROOT), or the job died at once (LSF output: $ST/probe.$jid.out / .err if they exist; else LSF mailed it). On Miztli the folder and CATRINA-cluster must be under /tmpu (the compute nodes do not see /baul1). Move them there and run ./self-test.sh again."
}

finish() {   # $1 = id: the job left LSF
    local id=$1
    local jid; jid=$(cat "$ST/$id.jobid" 2>/dev/null)
    # q_residual is preemptable (TERMINATE_WHEN=PREEMPT): a preempted case is sent again, it did not fail
    if grep -qs 'TERM_PREEMPT' "$ROOT/runs/$id/job.$jid.out" && [ "$(cat "$ST/$id.preempted" 2>/dev/null || echo 0)" -lt 5 ]; then
        echo $(( $(cat "$ST/$id.preempted" 2>/dev/null || echo 0) + 1 )) > "$ST/$id.preempted"
        rm -f "$ST/$id.jobid" "$ST/$id.lsf" "$ROOT/runs/$id/status.json"
        say "preempted $id (job $jid, q_residual is preemptable): it goes again"
        return
    fi
    # the job's own verdict counts when it is for this LSF job (by job id, not by file times: the clocks of
    # Miztli's compute nodes and of its login node differ by minutes)
    if ! own_status "$id" "$jid"; then
        "$PY" "$ROOT/selftest/check.py" "$ROOT" "$id" --post-mortem > /dev/null 2>&1
    fi
    local v
    v=$("$PY" "$ROOT/selftest/report.py" "$ROOT" --collect "$id" 2>&1 | tail -1)
    touch "$ST/$id.done"
    # a run of jobs that end without CATRINA even starting means a setup problem, not 326 failures
    if [ "$v" = "FAIL" ] && [ ! -s "$ROOT/runs/$id/card.log" ]; then
        echo $(( $(cat "$ST/quickfail" 2>/dev/null || echo 0) + 1 )) > "$ST/quickfail"
    else
        echo 0 > "$ST/quickfail"
    fi
    local why=""
    [ "$v" != "PASS" ] && why=" - $("$PY" -c "import json,sys; d=json.load(open(sys.argv[1])); print('; '.join(d.get('reasons', []))[:300])" "$ROOT/runs/$id/status.json" 2>/dev/null)"
    say "finished $id: $v$why"
}

submit() {   # $1 = id
    local id=$1 out jid
    if ! "$PY" "$ROOT/selftest/mkjob.py" "$ROOT" "$id" >> "$LOG" 2>&1; then
        say "could not prepare $id (mkjob.py failed)"; touch "$ST/$id.done"; return 1
    fi
    out=$(cd "$ROOT/runs/$id" && bsub < job.sh 2>&1)
    jid=$(echo "$out" | sed -n 's/.*Job <\([0-9][0-9]*\)>.*/\1/p' | head -1)
    if [ -z "$jid" ]; then
        local n=$(( $(cat "$ST/$id.refused" 2>/dev/null || echo 0) + 1 ))
        echo $n > "$ST/$id.refused"
        say "bsub did not accept $id (try $n of 3): $(echo "$out" | tr '\n' ' ')"
        if [ $n -ge 3 ]; then     # give up on this case, explicitly, and go on with the others
            "$PY" -c "import json,sys; json.dump({'id':sys.argv[2],'status':'FAIL','reasons':['LSF refused the job 3 times: '+sys.argv[3]]},open(sys.argv[1],'w'))" \
                "$ROOT/runs/$id/status.json" "$id" "$(echo "$out" | tr '\n' ' ')"
            echo refused > "$ST/$id.jobid"; date +%s > "$ST/$id.submitted"
            "$PY" "$ROOT/selftest/report.py" "$ROOT" --collect "$id" > /dev/null 2>&1
            touch "$ST/$id.done"
            say "finished $id: FAIL - LSF refused it 3 times"
            return 0
        fi
        return 1
    fi
    echo "$jid" > "$ST/$id.jobid"
    date +%s > "$ST/$id.submitted"
    rm -f "$ST/$id.done" "$ST/$id.lsf"
    say "sent $id as LSF job $jid"
}

while true; do
    touch "$HB"
    [ -f "$ST/STOPPED" ] && { say "controller stopped (self-test.sh stop)"; exit 0; }
    bjobs -a -w > "$ST/bjobs.txt" 2> "$ST/bjobs.err"
    BJ_OK=$?
    grep -qiE 'no (unfinished )?job found' "$ST/bjobs.err" && BJ_OK=0      # "No job found" is an answer too
    active=0
    for f in "$ST"/*.jobid; do
        [ -e "$f" ] || continue
        id=$(basename "$f" .jobid)
        [ -f "$ST/$id.done" ] && continue
        jid=$(cat "$f")
        stat=$(awk -v j="$jid" '$1==j {print $3}' "$ST/bjobs.txt")
        echo "$stat" > "$ST/$id.lsf"
        case "$stat" in
            DONE|EXIT) finish "$id" ;;
            "")  # not (or no longer) listed by bjobs
                 sub=$(cat "$ST/$id.submitted" 2>/dev/null || echo 0)
                 if own_status "$id" "$jid"; then finish "$id"
                 elif [ $BJ_OK = 0 ] && [ $(( $(date +%s) - sub )) -gt 900 ]; then finish "$id"
                 else active=$((active + 1)); fi ;;
            PEND)
                 active=$((active + 1))
                 sub=$(cat "$ST/$id.submitted" 2>/dev/null || echo 0)
                 if [ $(( $(date +%s) - sub )) -gt 7200 ] && [ ! -f "$ST/$id.pendwarn" ]; then
                     touch "$ST/$id.pendwarn"
                     say "WARNING $id (job $jid) has been pending for more than 2 h: $(bjobs -p -l "$jid" 2>/dev/null | grep -iE 'reason|memory|slot' | head -2 | tr -s ' ' | tr '\n' ' ')- if the memory asked for ($MEM_MB MB) is more than a free node has, stop, set MEM_MB lower and start again"
                 fi ;;
            *) active=$((active + 1)) ;;
        esac
    done
    if [ "${DEADLINE_EPOCH:-0}" -gt 0 ] && [ "$(date +%s)" -ge "$DEADLINE_EPOCH" ]; then
        n=0
        while read -r id; do
            [ -z "$id" ] && continue
            [ -f "$ST/$id.done" ] && continue
            [ -f "$ST/$id.jobid" ] && bkill "$(cat "$ST/$id.jobid")" > /dev/null 2>&1
            mkdir -p "$ROOT/runs/$id"
            "$PY" -c "import json,sys; json.dump({'id':sys.argv[2],'status':'NOT RUN','reasons':['not finished by the deadline '+sys.argv[3]+' (still queued, running or never sent): run it again with ./self-test.sh only']},open(sys.argv[1],'w'))" \
                "$ROOT/runs/$id/status.json" "$id" "$(date -d @"$DEADLINE_EPOCH" '+%H:%M')"
            touch "$ST/$id.done"; n=$((n + 1))
        done < "$ST/todo.txt"
        say "deadline reached: $n cases not finished are reported as NOT RUN"
    fi
    if [ "$(cat "$ST/quickfail" 2>/dev/null || echo 0)" -ge 4 ]; then
        stop_all "4 jobs in a row ended without CATRINA writing anything (see runs/<id>/job.*.err and logs/FAIL/<id>/FAILURE.txt). It is a setup problem (paths, modules, memory limit), so the controller stopped instead of sending the rest. Fix it and run ./self-test.sh again (finished cases are kept)."
    fi
    # first a probe job; then the next cases, in the order of the list, while fewer than MAX_ACTIVE are in the queue
    probe
    PROBE=$?
    LATE=0
    [ "${DEADLINE_EPOCH:-0}" -gt 0 ] && [ $(( DEADLINE_EPOCH - $(date +%s) )) -lt 600 ] && LATE=1
    if [ $PROBE = 0 ] && [ $LATE = 0 ] && [ $active -lt "$MAX_ACTIVE" ]; then
        while read -r id; do
            [ -z "$id" ] && continue
            [ -f "$ST/$id.jobid" ] && continue
            [ $active -ge "$MAX_ACTIVE" ] && break
            if submit "$id"; then active=$((active + 1)); else break; fi
        done < "$ST/todo.txt"
    fi
    "$PY" "$ROOT/selftest/report.py" "$ROOT" > "$ST/last_summary.txt" 2>> "$LOG"
    left=0
    while read -r id; do
        [ -z "$id" ] && continue
        [ -f "$ST/$id.done" ] || left=$((left + 1))
    done < "$ST/todo.txt"
    if [ $left = 0 ]; then
        say "every case finished: see REPORT.txt, logs/ and catrina-selftest-logs.tar.gz"
        touch "$ST/FINISHED"
        "$PY" "$ROOT/selftest/report.py" "$ROOT" > "$ST/last_summary.txt" 2>> "$LOG"
        uncron
        exit 0
    fi
    sleep "$POLL"
done
