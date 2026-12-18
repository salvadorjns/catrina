#!/usr/bin/env bash
# =============================================================================================================
# catrina-nibi-test.sh  -  CATRINA validation on Nibi (Alliance Canada, Slurm): every case of manifest.json
# (cards/<id>/card.cin) as its own Slurm job, at most MAX_JOBS (15) in the queue at a time, 8 cores and 256 GB
# each. A check every POLL minutes (10) sends the next case as soon as one ends, decides PASS/FAIL/GAP/TIMEOUT with
# the reasons (selftest/check.py), copies its files into logs/ and rewrites REPORT.txt. When every case is
# finished, one Slurm job packs everything into a single .tar.xz (xz -9e) and removes the loose files.
#
# It keeps going when the terminal is closed, in two independent ways (both on by default):
#   * a loop on the login node (nohup + setsid), and
#   * a "keeper" Slurm job (1 core, 2 GB, 20 min) that runs one check and sends the next keeper with
#     --begin=now+POLL: it survives logouts and login-node reboots. A lock (mkdir) makes them take turns.
#
# Commands:
#   ./catrina-nibi-test.sh start [options]   set up and start (or continue) the campaign
#   ./catrina-nibi-test.sh status            summary now (REPORT.txt has everything)
#   ./catrina-nibi-test.sh watch             live view, refreshed every 60 s (Ctrl-C leaves it; the campaign goes on)
#   ./catrina-nibi-test.sh list              the cases by category
#   ./catrina-nibi-test.sh only REGEX        run only the cases whose id matches REGEX (e.g. 'corr_dhf|qtaim_')
#   ./catrina-nibi-test.sh retry-failed      send again the FAIL/TIMEOUT cases (after an update of CATRINA)
#   ./catrina-nibi-test.sh stop [--kill]     stop the checks (--kill: also scancel this campaign's jobs)
#   ./catrina-nibi-test.sh archive           pack now (normally automatic at the end)
#   ./catrina-nibi-test.sh cycle             one check by hand (what the keepers run)
#   ./catrina-nibi-test.sh self-test         the controller itself with fake sbatch/squeue/sacct (no Slurm needed)
#
# Options of start (also as environment variables):
#   --catrina DIR      CATRINA-cluster folder (default: found by itself; $CATRINA_HOME)
#   --account NAME     Slurm account            (default def-ayers)
#   --max-jobs N       jobs in the queue at once (default 15)
#   --cores N          cores per job            (default 8)
#   --mem SIZE         memory per job           (default 256G)
#   --poll MIN         minutes between checks   (default 10)
#   --wall-factor F    multiply every case's run limit (default 1)
#   --count-scope S    campaign (default: only this campaign's jobs count) | user (all your jobs count)
#   --keep-files       do not remove runs/ and logs/ after the final .tar.xz is verified
#   --no-keeper-job / --no-login-loop    switch off one of the two ways of keeping it going
# =============================================================================================================
set -u
USER=${USER:-$(id -un)}; export USER
VERSION="1.0"
ROOT=$(cd "$(dirname "$0")" && pwd)
ST="$ROOT/state"
SELF="$ROOT/$(basename "$0")"
mkdir -p "$ST"
CMD=${1:-help}; shift || true

ts() { date '+%F %T'; }
say() { echo "$(ts) $*" >> "$ST/controller.log"; [ -t 1 ] && echo "$*"; return 0; }
err() { echo "ERROR: $*" >&2; }
cfg() { [ -f "$ST/config.sh" ] && . "$ST/config.sh"; }

# --------------------------------------------------------------------------------------------- set up
find_catrina() {
    local c
    for c in "${CATRINA_HOME:-}" "$ROOT/../catrina-cluster" "$ROOT/../../catrina-cluster" \
             "${PROJECT:-/nonexistent}/catrina-cluster" "${PROJECT:-/nonexistent}/$USER/catrina-cluster" \
             "$HOME/projects/"*/"$USER"/catrina-cluster "${SCRATCH:-/nonexistent}/catrina-cluster" \
             "$HOME/catrina-cluster" "$(dirname "$(dirname "$(command -v catrina 2>/dev/null || echo /x/x/x)")")"; do
        [ -n "$c" ] && [ -f "$c/catrina-env.sh" ] && { (cd "$c" && pwd); return 0; }
    done
    return 1
}

setup() {
    local CH="${CATRINA_HOME:-}" ACC="${ACCOUNT:-def-ayers}" MJ="${MAX_JOBS:-15}" CO="${CORES:-8}" ME="${MEM:-256G}"
    local PO="${POLL:-10}" WF="${WALL_FACTOR:-1}" SC="${COUNT_SCOPE:-campaign}" KF="${KEEP_FILES:-0}"
    local KJ="${KEEPER_JOB:-1}" LL="${LOGIN_LOOP:-1}"
    while [ $# -gt 0 ]; do case "$1" in
        --catrina) CH="$2"; shift 2;;   --account) ACC="$2"; shift 2;;   --max-jobs) MJ="$2"; shift 2;;
        --cores) CO="$2"; shift 2;;     --mem) ME="$2"; shift 2;;        --poll) PO="$2"; shift 2;;
        --wall-factor) WF="$2"; shift 2;; --count-scope) SC="$2"; shift 2;; --keep-files) KF=1; shift;;
        --no-keeper-job) KJ=0; shift;;  --no-login-loop) LL=0; shift;;
        *) err "unknown option $1"; exit 2;;
    esac; done
    if [ -f "$ST/config.sh" ] && [ -z "$CH" ]; then . "$ST/config.sh"; CH="$CATRINA_HOME_CFG"; fi
    [ -n "$CH" ] || CH=$(find_catrina) || { err "CATRINA-cluster not found: give it with --catrina /path/to/catrina-cluster"; exit 1; }
    [ -f "$CH/catrina-env.sh" ] || { err "$CH has no catrina-env.sh (is it a CATRINA-cluster folder?)"; exit 1; }
    for c in sbatch squeue sacct scancel; do command -v $c >/dev/null || { err "$c not found: run this on a Nibi login node"; exit 1; }; done
    local PY
    if [ -x "$CH/python/bin/python3" ]; then PY="$CH/python/bin/python3"
    elif [ -x "$CH/venv/bin/python" ]; then
        printf '#!/bin/bash\n. "%s/catrina-modules.sh" > /dev/null 2>&1\nexec "%s/venv/bin/python" "$@"\n' "$CH" "$CH" > "$ST/py"
        chmod +x "$ST/py"; PY="$ST/py"
    else PY=$(command -v python3); fi
    case "$ROOT" in /home/*) echo "NOTE: this folder is in /home; Nibi's /scratch or /project is better for many large outputs";; esac
    cat > "$ST/config.sh" <<EOF
# written by catrina-nibi-test.sh $VERSION on $(ts)
CATRINA_HOME_CFG=$(printf %q "$CH")
PY=$(printf %q "$PY")
ACCOUNT=$(printf %q "$ACC")
MAX_JOBS=$MJ
CORES=$CO
MEM=$(printf %q "$ME")
POLL=$PO
WALL_FACTOR=$WF
COUNT_SCOPE=$SC
KEEP_FILES=$KF
KEEPER_JOB=$KJ
LOGIN_LOOP=$LL
PREFIX=ct_
EOF
    "$PY" - "$ST/config.json" "$CH" "$PY" "$ACC" "$MJ" "$CO" "$ME" "$PO" "$WF" <<'EOF'
import json, sys
f, ch, py, acc, mj, co, me, po, wf = sys.argv[1:]
mb = float(me[:-1]) * (1024 if me[-1].upper() == "G" else 1048576 if me[-1].upper() == "T" else 1) if me[-1].isalpha() else float(me)
json.dump({"catrina_home": ch, "py": py, "account": acc, "max_active": int(mj), "cores": int(co), "mem": me,
           "mem_mb": int(mb), "poll_minutes": int(po), "wall_factor": float(wf), "prefix": "ct_",
           "queue": "nibi (Slurm, account %s)" % acc, "wall_default": 1440}, open(f, "w"), indent=1)
EOF
    local inst want
    inst=$("$PY" -c "from catrina._build import build; print(build().split()[0])" 2>/dev/null)
    want=$("$PY" -c "import json,sys; print(json.load(open(sys.argv[1])).get('catrina_build') or '')" "$ROOT/manifest.json" 2>/dev/null)
    echo "CATRINA-cluster : $CH (build ${inst:-unknown}; this test was made with build ${want:-?})"
    if [ -n "$inst" ] && [ -n "$want" ] && [ "$inst" != "$want" ] && [ "${ALLOW_OLD_BUILD:-0}" != 1 ]; then
        echo "STOP            : the CATRINA that the jobs would use is build $inst, not $want. Update it:"
        echo "                    cd $CH && bash CATRINA_v1.0_cluster.sh     (the installer of build $want)"
        echo "                  or run anyway with ALLOW_OLD_BUILD=1 ./catrina-nibi-test.sh start"
        exit 3
    fi
    echo "Slurm           : account $ACC, $CO cores and $ME per job, at most $MJ jobs at a time ($SC jobs count)"
    echo "checks          : every $PO minutes"
}

# --------------------------------------------------------------------------------------------- the lock
lock() {   # mkdir is atomic on Nibi's file systems; a lock older than 30 minutes is a dead one
    local i
    for i in 1 2 3; do
        if mkdir "$ST/lock.d" 2>/dev/null; then echo "$(hostname) $$ $(date +%s)" > "$ST/lock.d/owner"; return 0; fi
        if [ -n "$(find "$ST/lock.d" -maxdepth 0 -mmin +30 2>/dev/null)" ]; then
            say "removing a dead lock ($(cat "$ST/lock.d/owner" 2>/dev/null))"; rm -rf "$ST/lock.d"; continue
        fi
        sleep 5
    done
    return 1
}
unlock() { rm -rf "$ST/lock.d"; }
unlock_if_mine() { [ "$(cut -d' ' -f1,2 "$ST/lock.d/owner" 2>/dev/null)" = "$(hostname) $$" ] && unlock; return 0; }

# --------------------------------------------------------------------------------------------- queue helpers
snapshot() {
    squeue -u "$USER" -h -o '%i|%T|%j|%r' > "$ST/squeue.new" 2> "$ST/squeue.err" || { say "squeue failed: $(head -c 300 "$ST/squeue.err")"; return 1; }
    mv "$ST/squeue.new" "$ST/squeue.txt"
}
active_count() {
    if [ "$COUNT_SCOPE" = user ]; then awk -F'|' -v k="${PREFIX}keeper" '$3!=k' "$ST/squeue.txt" | grep -c .
    else awk -F'|' -v p="$PREFIX" -v k="${PREFIX}keeper" 'index($3,p)==1 && $3!=k' "$ST/squeue.txt" | grep -c .; fi
}
sacct_line() {   # State|ExitCode|Elapsed|MaxRSS|ReqMem|NodeList of a job (largest MaxRSS of its steps)
    sacct -j "$1" -n -P -o JobID,State,ExitCode,Elapsed,MaxRSS,ReqMem,NodeList 2>/dev/null | awk -F'|' -v id="$1" '
      function mb(v,  u,n){ if (v=="") return 0; u=substr(v,length(v)); n=v+0; if(u=="K")return n/1024; if(u=="M")return n; if(u=="G")return n*1024; if(u=="T")return n*1048576; return n/1048576 }
      $1==id { st=$2; ex=$3; el=$4; rq=$6; nd=$7 }
      { r=mb($5); if (r>mx) mx=r }
      END { if (st!="") printf "%s|%s|%s|%.0fMB|%s|%s\n", st, ex, el, mx, rq, nd }'
}
ids_all() { "$PY" -c "import json,sys; [print(c['id']) for c in json.load(open(sys.argv[1]))['cases']]" "$ROOT/manifest.json"; }
case_wall() { "$PY" -c "import json,sys; print([c for c in json.load(open(sys.argv[1]))['cases'] if c['id']==sys.argv[2]][0].get('wall', 1440))" "$ROOT/manifest.json" "$1"; }
allow_rc_case() { "$PY" -c "import json,sys; print(1 if [c for c in json.load(open(sys.argv[1]))['cases'] if c['id']==sys.argv[2]][0].get('allow_rc') else 0)" "$ROOT/manifest.json" "$1"; }

# --------------------------------------------------------------------------------------------- probe
probe() {   # first a short job checks on a compute node that CATRINA starts there and sees this folder
    [ -f "$ST/probe.ok" ] && return 0
    if [ ! -f "$ST/probe.jid" ]; then
        cat > "$ST/probe.sh" <<EOF
#!/bin/bash
#SBATCH --job-name=${PREFIX}probe
#SBATCH --account=$ACCOUNT
#SBATCH --time=00:20:00
#SBATCH --cpus-per-task=$CORES
#SBATCH --mem=$MEM
#SBATCH --output=$ST/probe-%j.out
P=""
for f in "$CATRINA_HOME_CFG/catrina-env.sh" "$ROOT/selftest/check.py" "$ROOT/manifest.json" "$PY"; do [ -r "\$f" ] || P="\$P cannot-read:\$f"; done
. "$CATRINA_HOME_CFG/catrina-env.sh" 2>/dev/null && catrina-job --help > /dev/null 2>&1 || P="\$P CATRINA-does-not-start-there"
"$PY" -c 1 2>/dev/null || P="\$P python-does-not-run:$PY"
touch "$ST/probe.write" 2>/dev/null || P="\$P cannot-write-in:$ST"
echo "host=\$(hostname) slurm_tmpdir=\${SLURM_TMPDIR:-none} problems=\${P:-none}" > "$ST/probe.result"
EOF
        local jid; jid=$(cd "$ST" && sbatch --parsable probe.sh 2>"$ST/probe.sbatch.err" | cut -d';' -f1)
        [ -n "$jid" ] || { say "sbatch refused the probe job: $(head -c 400 "$ST/probe.sbatch.err")"; return 1; }
        echo "$jid" > "$ST/probe.jid"; say "sent the probe job $jid (checks CATRINA on a compute node before the cases go)"
        return 1
    fi
    local jid; jid=$(cat "$ST/probe.jid")
    grep -q "^$jid|" "$ST/squeue.txt" && return 1
    if grep -qs 'problems=none' "$ST/probe.result"; then
        touch "$ST/probe.ok"; say "probe OK ($(cat "$ST/probe.result")): the cases go"; return 0
    fi
    local why; why=$(cat "$ST/probe.result" 2>/dev/null || echo "no probe.result: the job did not run, see $ST/probe-$jid.out; sacct: $(sacct_line "$jid")")
    echo "CATRINA validation stopped $(ts): the probe job found: $why" > "$ROOT/PROBLEM.txt"
    touch "$ST/STOPPED"; say "STOPPED by the probe: $why"; return 1
}

# --------------------------------------------------------------------------------------------- one case
submit() {   # $1 id [$2 minutes]
    local id=$1 out jid tm
    tm=$("$PY" "$ROOT/selftest/mkjob_slurm.py" "$ROOT" "$id" ${2:-} 2>>"$ST/controller.log") || { say "could not prepare $id"; return 1; }
    out=$(cd "$ROOT/runs/$id" && sbatch --parsable job.sh 2>&1); jid=$(echo "$out" | tail -n 1 | cut -d';' -f1 | tr -d '[:space:]')
    if ! [[ "$jid" =~ ^[0-9]+$ ]]; then
        local n=$(( $(cat "$ST/$id.refused" 2>/dev/null || echo 0) + 1 )); echo $n > "$ST/$id.refused"
        say "sbatch refused $id (try $n of 3): $(echo "$out" | tr '\n' ' ' | cut -c1-300)"
        if [ $n -ge 3 ]; then
            "$PY" -c "import json,sys; json.dump({'id':sys.argv[2],'status':'FAIL','reasons':['sbatch refused the job 3 times: '+sys.argv[3]]},open(sys.argv[1],'w'))" \
                "$ROOT/runs/$id/status.json" "$id" "$(echo "$out" | tr '\n' ' ')"
            "$PY" "$ROOT/selftest/report.py" "$ROOT" --collect "$id" >/dev/null 2>&1; touch "$ST/$id.done"; echo refused > "$ST/$id.jobid"
            say "finished $id: FAIL - sbatch refused it 3 times"; return 0
        fi
        return 1
    fi
    echo "$jid" > "$ST/$id.jobid"; date +%s > "$ST/$id.submitted"; rm -f "$ST/$id.done" "$ST/$id.unknown"
    echo "PENDING" > "$ST/$id.lsf"
    printf '%s\tsubmitted job %s, --time %s\n' "$(ts)" "$jid" "$tm" >> "$ROOT/runs/$id/attempts.txt"
    say "sent $id as job $jid (--time $tm)"
}

own_status() { grep -qs "\"jobid\": \"$2\"" "$ROOT/runs/$1/status.json"; }

finish() {   # $1 id: its job is no longer in squeue
    local id=$1 jid sline state v why n
    jid=$(cat "$ST/$id.jobid"); sline=$(sacct_line "$jid"); state=${sline%%|*}; state=${state%% *}
    if [ -z "$sline" ] && ! own_status "$id" "$jid"; then          # sacct can lag a few minutes behind squeue
        n=$(( $(cat "$ST/$id.unknown" 2>/dev/null || echo 0) + 1 )); echo $n > "$ST/$id.unknown"
        [ $n -lt 3 ] && return 1
    fi
    [ -n "$sline" ] && echo "$sline" > "$ROOT/runs/$id/sched.txt"
    printf '%s\tjob %s ended: %s\n' "$(ts)" "$jid" "${sline:-sacct has no record}" >> "$ROOT/runs/$id/attempts.txt"
    case "$state" in
        NODE_FAIL|PREEMPTED|BOOT_FAIL|REQUEUED)     # not the case's fault: send it again (at most 3 times)
            n=$(( $(cat "$ST/$id.resent" 2>/dev/null || echo 0) + 1 )); echo $n > "$ST/$id.resent"
            if [ $n -le 3 ]; then rm -f "$ST/$id.jobid"; say "job $jid of $id ended $state: sent again ($n of 3)"; return 0; fi ;;
        TIMEOUT)                                   # once more with twice the time (at most 7 days)
            if [ ! -f "$ST/$id.timeout_retry" ] && [ "$(allow_rc_case "$id")" = 0 ]; then
                local w; w=$(( $(case_wall "$id") * 2 )); [ $w -gt 10080 ] && w=10080
                if [ "$w" -gt "$(case_wall "$id")" ]; then
                    echo "$w" > "$ST/$id.timeout_retry"; rm -f "$ST/$id.jobid"
                    cp -p "$ROOT/runs/$id/card.log" "$ST/$id.first_attempt.log" 2>/dev/null
                    say "job $jid of $id reached its time limit: sent again with $w minutes"; echo "$w" > "$ST/$id.nextwall"
                    return 0
                fi
            fi ;;
    esac
    own_status "$id" "$jid" || "$PY" "$ROOT/selftest/check.py" "$ROOT" "$id" --post-mortem >/dev/null 2>&1
    v=$("$PY" "$ROOT/selftest/report.py" "$ROOT" --collect "$id" 2>&1 | tail -1)
    touch "$ST/$id.done"; echo "$state" > "$ST/$id.lsf"
    why=""; [ "$v" != PASS ] && why=" - $("$PY" -c "import json,sys; print('; '.join(json.load(open(sys.argv[1])).get('reasons', []))[:300])" "$ROOT/runs/$id/status.json" 2>/dev/null)"
    say "finished $id: $v (job $jid, ${sline:-no sacct record})$why"
    # a run of jobs that end without CATRINA writing anything is a setup problem, not many failures
    if [ "$v" = FAIL ] && [ ! -s "$ROOT/runs/$id/card.log" ]; then
        echo $(( $(cat "$ST/quickfail" 2>/dev/null || echo 0) + 1 )) > "$ST/quickfail"
    else echo 0 > "$ST/quickfail"; fi
    return 0
}

# --------------------------------------------------------------------------------------------- one check
cycle() {
    cfg || { err "not set up: ./catrina-nibi-test.sh start"; return 2; }
    touch "$ST/heartbeat"
    [ -f "$ST/STOPPED" ] && return 0
    [ -f "$ST/FINISHED" ] && return 0
    lock || { say "another check is running (lock); skipped"; return 0; }
    cycle_body; local r=$?
    unlock
    return $r
}
cycle_body() {
    snapshot || return 1
    if [ -f "$ST/archive.jid" ] && [ -f "$ST/archive.ok" ]; then check_archive; return 0; fi
    local id jid row
    for f in "$ST"/*.jobid; do
        [ -e "$f" ] || continue; id=$(basename "$f" .jobid); [ -f "$ST/$id.done" ] && continue
        jid=$(cat "$f"); [ "$jid" = refused ] && continue
        row=$(awk -F'|' -v j="$jid" '$1==j {print $2; exit}' "$ST/squeue.txt")
        if [ -n "$row" ]; then echo "$row" > "$ST/$id.lsf"; continue; fi
        finish "$id"
    done
    if [ "$(cat "$ST/quickfail" 2>/dev/null || echo 0)" -ge 4 ]; then
        echo "CATRINA validation stopped $(ts): 4 jobs in a row ended without CATRINA writing anything (see logs/FAIL/*/FAILURE.txt and runs/*/slurm-*.out). A setup problem (path, account, module, memory), so nothing more is sent. Fix it and run ./catrina-nibi-test.sh start again." > "$ROOT/PROBLEM.txt"
        touch "$ST/STOPPED"; say "STOPPED: 4 jobs in a row without output"; return 0
    fi
    snapshot || return 1
    if probe; then
        local active; active=$(active_count)
        while read -r id; do
            [ -z "$id" ] && continue
            [ "$active" -ge "$MAX_JOBS" ] && break
            [ -f "$ST/$id.jobid" ] && continue
            if submit "$id" "$(cat "$ST/$id.nextwall" 2>/dev/null)"; then active=$((active + 1)); else break; fi
        done < "$ST/todo.txt"
    fi
    "$PY" "$ROOT/selftest/report.py" "$ROOT" > "$ST/last_summary.txt" 2>> "$ST/controller.log"
    local left=0
    while read -r id; do [ -z "$id" ] && continue; [ -f "$ST/$id.done" ] || left=$((left + 1)); done < "$ST/todo.txt"
    if [ $left = 0 ] && [ ! -f "$ST/archive.jid" ]; then
        say "every case finished: final report written; packing everything"
        send_archive
    elif [ -f "$ST/archive.jid" ]; then
        check_archive
    fi
    return 0
}

# --------------------------------------------------------------------------------------------- final archive
send_archive() {
    local name="catrina-validation-$(basename "$ROOT")-$(date +%Y%m%d)"
    cat > "$ST/archive.sh" <<EOF
#!/bin/bash
#SBATCH --job-name=${PREFIX}archive
#SBATCH --account=$ACCOUNT
#SBATCH --time=1-00:00:00
#SBATCH --cpus-per-task=$CORES
#SBATCH --mem=64G
#SBATCH --output=$ST/archive-%j.out
cd "$ROOT" || exit 1
"$PY" selftest/report.py "$ROOT" > /dev/null
find runs -type f \( -name '*.tmp' -o -name '*.tmp.*' -o -name 'tmp*.h5' -o -name '*.swp' \) -delete
OUT="$name.tar.xz"
# everything the cases wrote, the reports and the controller's diary, at the highest xz compression
tar --sort=name -cf - runs logs REPORT.txt report.csv report.json manifest.json state/controller.log state/config.json \
    \$(ls state/*.first_attempt.log 2>/dev/null) | xz -9e -T$CORES > "\$OUT.part" || { echo "tar/xz failed"; exit 2; }
xz -t "\$OUT.part" || { echo "the archive does not verify"; exit 3; }
N_IN=\$(find runs logs -type f | wc -l)
N_AR=\$(xz -dc "\$OUT.part" | tar -tf - | grep -vc '/\$')
mv "\$OUT.part" "\$OUT"
{ echo "archive   : \$OUT"; echo "size      : \$(du -h "\$OUT" | cut -f1)"; echo "sha256    : \$(sha256sum "\$OUT" | cut -d' ' -f1)"
  echo "files     : \$N_AR in the archive (\$N_IN under runs/ and logs/)"; echo "made      : \$(date '+%F %T') on \$(hostname)"; } > ARCHIVE.txt
if [ "$KEEP_FILES" != 1 ] && [ "\$N_AR" -ge "\$N_IN" ]; then
    rm -rf runs logs && echo "loose files removed: runs/ and logs/ are inside \$OUT" >> ARCHIVE.txt
else
    echo "loose files kept (--keep-files, or the file count did not match)" >> ARCHIVE.txt
fi
echo done > "$ST/archive.ok"
EOF
    local jid; jid=$(cd "$ST" && sbatch --parsable archive.sh 2>>"$ST/controller.log" | cut -d';' -f1)
    if [ -n "$jid" ]; then echo "$jid" > "$ST/archive.jid"; say "sent the archive job $jid (tar + xz -9e of everything)"
    else say "sbatch refused the archive job; trying again at the next check"; fi
}
check_archive() {
    local jid; jid=$(cat "$ST/archive.jid")
    grep -q "^$jid|" "$ST/squeue.txt" && return 0
    if [ -f "$ST/archive.ok" ]; then
        touch "$ST/FINISHED"; say "FINISHED: $(tr '\n' ' ' < "$ROOT/ARCHIVE.txt")"
    else
        say "the archive job $jid ended without finishing ($(sacct_line "$jid")); see $ST/archive-$jid.out; sending it again"
        rm -f "$ST/archive.jid"
    fi
}

# --------------------------------------------------------------------------------------------- keepers
keeper_job() {   # send the next keeper (one only) to start POLL minutes from now
    [ "$KEEPER_JOB" = 1 ] || return 0
    [ -f "$ST/FINISHED" ] || [ -f "$ST/STOPPED" ] && return 0
    local mine="${SLURM_JOB_ID:-none}"
    squeue -u "$USER" -h -o '%i|%j' 2>/dev/null | awk -F'|' -v k="${PREFIX}keeper" -v m="$mine" '$2==k && $1!=m' | grep -q . && return 0
    cat > "$ST/keeper.sh" <<EOF
#!/bin/bash
#SBATCH --job-name=${PREFIX}keeper
#SBATCH --account=$ACCOUNT
#SBATCH --time=00:20:00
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
    echo "$(hostname) $$" > "$ST/loop.pid"
    trap 'say "login-node loop stopped (signal)"; exit 0' TERM INT HUP
    say "login-node loop started on $(hostname), pid $$: a check every $POLL minutes"
    while :; do
        [ -f "$ST/STOPPED" ] && { say "login-node loop: stopped"; exit 0; }
        [ -f "$ST/FINISHED" ] && { say "login-node loop: everything finished"; exit 0; }
        [ "$(cat "$ST/loop.pid" 2>/dev/null)" = "$(hostname) $$" ] || exit 0     # a newer loop took over
        "$SELF" cycle >> "$ST/controller.log" 2>&1
        keeper_job
        sleep $(( POLL * 60 ))
    done
}
start_keepers() {
    rm -f "$ST/STOPPED" "$ROOT/PROBLEM.txt"
    "$SELF" cycle >> "$ST/controller.log" 2>&1         # the first check now (probe job, or the first cases)
    if [ "$LOGIN_LOOP" = 1 ]; then
        nohup setsid "$SELF" loop > /dev/null 2>&1 < /dev/null &
        sleep 2; echo "login-node loop : running (nohup, pid $(cut -d' ' -f2 "$ST/loop.pid" 2>/dev/null)); it survives closing the terminal"
    fi
    if [ "$KEEPER_JOB" = 1 ]; then
        keeper_job
        echo "keeper job      : a 1-core job runs a check every $POLL minutes and sends the next one (survives logouts and reboots)"
    fi
}

# --------------------------------------------------------------------------------------------- self-test
self_test() {
    local T; T=$(mktemp -d "${TMPDIR:-/tmp}/ctnibi.XXXXXX"); local fail=0
    ok() { echo "  ok  - $1"; }; ko() { echo "  FAIL - $1"; fail=1; }
    mkdir -p "$T/bin" "$T/cat/bin" "$T/pkg"
    cp -r "$ROOT/selftest" "$SELF" "$T/pkg/"; mkdir -p "$T/pkg/cards"
    for k in 1 2 3 4 5 6 7 8 9; do mkdir -p "$T/pkg/cards/c$k"; echo "! RHF" > "$T/pkg/cards/c$k/card.cin"; done
    python3 - "$T/pkg/manifest.json" <<'EOF'
import json, sys
c = [{"id": "c%d" % k, "cat": "01 Test", "title": "case %d" % k, "expect": [], "wall": 30} for k in range(1, 10)]
c[2]["error"] = "refused"
json.dump({"cases": c, "catrina_build": None}, open(sys.argv[1], "w"))
EOF
    printf 'export PATH="%s/bin:$PATH"\n' "$T/cat" > "$T/cat/catrina-env.sh"
    cat > "$T/cat/bin/catrina" <<'EOF'
#!/bin/bash
case "$(basename "$PWD")" in
  c2) echo "Traceback (most recent call last):"; echo "  File \"x.py\", line 1"; echo "ValueError: broken"; exit 1;;
  c3) echo "this input is refused: clear message" ; exit 1;;
  *) echo "SUMMARY OF THE STEPS"; echo "  step 1 E = -1.5 Eh"; echo "****CATRINA TERMINATED NORMALLY****";;
esac
EOF
    printf '#!/bin/bash\n[ "$1" = --help ] && exit 0\n' > "$T/cat/bin/catrina-job"
    chmod +x "$T/cat/bin/"*
    # fake Slurm: sbatch runs nothing; the test "runs" jobs by hand and edits the fake squeue/sacct
    cat > "$T/bin/sbatch" <<EOF
#!/bin/bash
n=\$(( \$(cat "$T/ctr" 2>/dev/null || echo 100) + 1 )); echo \$n > "$T/ctr"
s="\${@: -1}"; name=\$(sed -n 's/^#SBATCH --job-name=//p' "\$s")
echo "\$n|PENDING|\$name|None" >> "$T/q"; echo "\$PWD/\$s" > "$T/script_\$n"; echo \$n
EOF
    touch "$T/q" "$T/sacct"
    printf '#!/bin/bash\nif [[ "$*" == *"%%i|%%j"* ]]; then cut -d"|" -f1,3 "%s/q"; else cat "%s/q"; fi\nexit 0\n' "$T" "$T" > "$T/bin/squeue"
    printf '#!/bin/bash\ngrep -h "^$2|" "%s/sacct" 2>/dev/null\n' "$T" > "$T/bin/sacct"
    printf '#!/bin/bash\necho "$@" >> "%s/scancel"\n' "$T" > "$T/bin/scancel"
    chmod +x "$T/bin/"*
    local P0=$PATH; export PATH="$T/bin:$PATH"
    run_job() {   # run the fake job $1 as Slurm would, and record it finished in sacct with state $2
        local s; s=$(cat "$T/script_$1"); SLURM_JOB_ID=$1 bash "$s" > /dev/null 2>&1
        grep -v "^$1|" "$T/q" > "$T/q2"; mv "$T/q2" "$T/q"; echo "$1|$2|0:0|00:01:00|100M|256G|nc001" >> "$T/sacct"
    }
    ( cd "$T/pkg" && CATRINA_HOME="$T/cat" MAX_JOBS=4 POLL=1 KEEPER_JOB=0 LOGIN_LOOP=0 ./catrina-nibi-test.sh start > "$T/start.out" 2>&1 )
    [ -f "$T/pkg/state/probe.jid" ] && ok "a probe job goes first" || ko "probe: $(cat "$T/start.out")"
    run_job "$(cat "$T/pkg/state/probe.jid")" COMPLETED
    ( cd "$T/pkg" && ./catrina-nibi-test.sh cycle > /dev/null 2>&1 )
    [ "$(ls "$T/pkg/state/"*.jobid 2>/dev/null | wc -l)" = 4 ] && ok "after the probe: 4 jobs (MAX_JOBS=4), never more" || ko "jobs sent: $(ls "$T/pkg/state/"*.jobid | wc -l)"
    grep -q -- "--mem=256G" "$T/pkg/runs/c1/job.sh" && grep -q -- "--cpus-per-task=8" "$T/pkg/runs/c1/job.sh" && grep -q "account=def-ayers" "$T/pkg/runs/c1/job.sh" \
        && ok "job script: 8 cores, 256G, account def-ayers, USR1 10 min before the limit" || ko "job script"
    for k in 1 2 3; do run_job "$(cat "$T/pkg/state/c$k.jobid")" COMPLETED; done
    local j4; j4=$(cat "$T/pkg/state/c4.jobid"); grep -v "^$j4|" "$T/q" > "$T/q2"; mv "$T/q2" "$T/q"
    echo "$j4|TIMEOUT|0:15|00:30:00|2G|256G|nc002" >> "$T/sacct"
    ( cd "$T/pkg" && ./catrina-nibi-test.sh cycle > /dev/null 2>&1 )
    grep -q '"status": "PASS"' "$T/pkg/runs/c1/status.json" && ok "c1 PASS" || ko "c1: $(cat "$T/pkg/runs/c1/status.json" 2>/dev/null)"
    grep -q 'ValueError' "$T/pkg/runs/c2/status.json" && [ -f "$T/pkg/logs/FAIL/c2/FAILURE.txt" ] && ok "c2 FAIL with the Python exception as reason, FAILURE.txt" || ko "c2"
    grep -q '"status": "PASS"' "$T/pkg/runs/c3/status.json" && ok "c3 refused as expected = PASS" || ko "c3"
    grep -q 'sent again with 60 minutes' "$T/pkg/state/controller.log" && ok "TIMEOUT: sent again with twice the time" || ko "timeout retry"
    [ "$(awk -F'|' '$3 ~ /^ct_c/' "$T/q" | wc -l)" -le 4 ] && ok "the queue never holds more than MAX_JOBS" || ko "queue"
    local guard=0
    while [ ! -f "$T/pkg/state/archive.jid" ] && [ $guard -lt 20 ]; do
        guard=$((guard + 1))
        for j in $(awk -F'|' '$3 ~ /^ct_c/ {print $1}' "$T/q"); do run_job "$j" COMPLETED; done
        ( cd "$T/pkg" && ./catrina-nibi-test.sh cycle > /dev/null 2>&1 )
    done
    [ -f "$T/pkg/state/archive.jid" ] && ok "every case finished: the archive job is sent" || ko "no archive job"
    run_job "$(cat "$T/pkg/state/archive.jid")" COMPLETED
    ( cd "$T/pkg" && ./catrina-nibi-test.sh cycle > /dev/null 2>&1 )
    local ar; ar=$(ls "$T/pkg/"*.tar.xz 2>/dev/null | head -1)
    [ -n "$ar" ] && xz -t "$ar" && [ ! -d "$T/pkg/runs" ] && [ -f "$T/pkg/state/FINISHED" ] && [ -f "$T/pkg/REPORT.txt" ] \
        && ok "one .tar.xz (verified), loose runs/ and logs/ removed, REPORT.txt kept, FINISHED" || ko "archive: $(ls "$T/pkg")"
    [ -n "$ar" ] && xz -dc "$ar" | tar -tf - | grep -q 'runs/c2/FAILURE.txt' && ok "the archive holds every run with its FAILURE.txt" || ko "archive content"
    export PATH=$P0
    if [ $fail = 0 ]; then rm -rf "$T"; echo "SELF-TEST: PASS (fake Slurm; not evidence about Nibi itself)"; return 0; fi
    echo "SELF-TEST: FAILED (files in $T)"; return 1
}

# --------------------------------------------------------------------------------------------- commands
case "$CMD" in
start)
    setup "$@"; cfg; mkdir -p "$ROOT/runs" "$ROOT/logs"
    [ -s "$ST/todo.txt" ] || ids_all > "$ST/todo.txt"
    echo "cases           : $(wc -l < "$ST/todo.txt") (./catrina-nibi-test.sh list)"
    start_keepers
    echo; echo "Progress: ./catrina-nibi-test.sh status | watch   Diary: state/controller.log   At the end: REPORT.txt and one .tar.xz" ;;
only)
    cfg || { setup; cfg; }; ids_all | grep -E "${1:?give a regular expression}" > "$ST/todo.txt"
    echo "cases selected: $(wc -l < "$ST/todo.txt")"; rm -f "$ST/archive.jid" "$ST/archive.ok" "$ST/FINISHED"; start_keepers ;;
retry-failed)
    cfg || exit 2; n=0
    for f in "$ROOT"/runs/*/status.json; do
        [ -e "$f" ] || continue
        if grep -qE '"status": "(FAIL|TIMEOUT)"' "$f"; then id=$(basename "$(dirname "$f")")
            rm -f "$ST/$id".{jobid,done,refused,unknown,resent,timeout_retry,nextwall} "$f"; n=$((n + 1)); fi
    done
    rm -f "$ST/archive.jid" "$ST/archive.ok" "$ST/FINISHED"; echo "$n cases will be sent again"; start_keepers ;;
cycle) trap unlock_if_mine EXIT; cycle ;;
keeper-next) cfg && keeper_job ;;
loop) cfg && login_loop ;;
stop)
    cfg || exit 2; touch "$ST/STOPPED"
    [ -f "$ST/keeper.jid" ] && scancel "$(cut -d';' -f1 "$ST/keeper.jid")" 2>/dev/null
    if [ "${1:-}" = --kill ]; then
        for f in "$ST"/*.jobid; do [ -e "$f" ] || continue; id=$(basename "$f" .jobid); [ -f "$ST/$id.done" ] || scancel "$(cat "$f")" 2>/dev/null; done
        echo "the campaign's jobs were cancelled"
    fi
    echo "stopped; ./catrina-nibi-test.sh start continues where it was (finished cases are kept)" ;;
status)
    cfg || exit 2; "$PY" "$ROOT/selftest/report.py" "$ROOT"; echo; echo "details: $ROOT/REPORT.txt   diary: $ST/controller.log" ;;
watch)
    cfg || exit 2
    while :; do
        clear 2>/dev/null || printf '\n\n'
        "$PY" "$ROOT/selftest/report.py" "$ROOT" | head -4
        echo; echo "IN THE QUEUE NOW:"
        for f in "$ST"/*.jobid; do
            [ -e "$f" ] || continue; id=$(basename "$f" .jobid); [ -f "$ST/$id.done" ] && continue
            printf '  %-34s %-10s job %-9s %s\n' "$id" "$(cat "$ST/$id.lsf" 2>/dev/null)" "$(cat "$f")" \
                "$(tail -n 1 "$ROOT/runs/$id/card.log" 2>/dev/null | cut -c1-70)"
        done
        echo; echo "LAST EVENTS:"; grep -E 'finished|sent again|refused|STOPPED|probe|FINISHED|archive' "$ST/controller.log" | tail -n 12 | cut -c1-160
        echo; echo "(every 60 s; Ctrl-C leaves this view, the campaign goes on)"; sleep 60
    done ;;
list)
    python3 -c "
import json,sys
m=json.load(open(sys.argv[1])); cat=None
for c in m['cases']:
    if c['cat']!=cat: cat=c['cat']; print(); print(cat)
    print('  %-34s %5d min  %s' % (c['id'], c.get('wall',1440), c['title']))" "$ROOT/manifest.json" ;;
archive) cfg || exit 2; send_archive ;;
self-test) self_test ;;
*) sed -n '2,40p' "$0" ;;
esac
