#!/bin/bash
# v22-H10 nohup watcher (copy of v22-H9 watch_h9.sh; R64 copy of banany338 small-experiments V2, measured 0.740). Runs without Claude.
# Notebook ntl-v22-h10-banany2 (T4x2) and, only if it sits QUEUED 10 min, script ntl-v22-h10-banany2s (R45'', same cell bytes; a missing kernel just never matches).
# expq's 0.5h timeout counts QUEUED time, so this watcher asks Kaggle directly every POLL s (default 300):
#   first COMPLETE -> download its output, check submission.parquet exists (FAST_COMMIT preview = 3 rows) ->
#     delete the other kernel if not COMPLETE -> write req/submit_banany2_auto.json (kernel = the COMPLETE one, s1_decision true,
#     requester S1 so S1 gets the expq submit notice) -> expq submit -> log + end marker + one Orca status.
#   a kernel in ERROR/CANCEL is dropped; both dropped, or WAIT_H hours (default 12) without COMPLETE -> delete both, no submit, end.
# Log: out/v22/H10/watch.log. End marker: out/v22/H10/watch_end.txt.
#   nohup setsid bash analysis_v22/H10_banany2/watch_h10.sh > /dev/null 2>&1 &
cd /home/ubuntu/develop/jungwoo/cau/26_2/name-that-llm || exit 1
H=analysis_v22/H10_banany2
LOG=out/v22/H10/watch.log
END=out/v22/H10/watch_end.txt
POLL=${POLL:-300}
DEADLINE=$(( $(date +%s) + ${WAIT_H:-12} * 3600 ))
K1=blkbeansoymilk/ntl-v22-h10-banany2
K2=blkbeansoymilk/ntl-v22-h10-banany2s
ORCA=/home/ubuntu/.orca/cli/bin/orca
mkdir -p out/v22/H10
say() { echo "[$(date '+%F %T')] $*" >> "$LOG"; }
status() { timeout 120 .venv/bin/kaggle kernels status "$1" 2>&1 | tail -1; }
notify() {
    $ORCA orchestration send --from term_94c3ad8d-9341-49cf-8d63-e3ca137ea90c --type status --subject "$1" --body "$2" \
        --task-id task_31cf54bfb5fa --dispatch-id ctx_4d0b9d1b2181 >> "$LOG" 2>&1 || say "orca send failed"
}
end() { say "H10 WATCH END: $1"; echo "H10 WATCH END: $1 $(date '+%F %T')" > "$END"; notify "v22-H10 감시 끝(자동): ${1:0:80}" "$1 (log out/v22/H10/watch.log)"; exit 0; }

A1=1; A2=1
say "start, POLL $POLL s, deadline $(date -d @$DEADLINE '+%F %T')"
while :; do
    for n in 1 2; do
        k=$([ $n = 1 ] && echo $K1 || echo $K2); other=$([ $n = 1 ] && echo $K2 || echo $K1)
        alive=$([ $n = 1 ] && echo $A1 || echo $A2); [ "$alive" = 1 ] || continue
        s=$(status $k); say "$k: $s"
        case "$s" in
          *COMPLETE*)
            out=out/v22/H10/kernel_out_watch_$n; rm -rf $out; mkdir -p $out
            timeout 1800 .venv/bin/kaggle kernels output "$k" -p "$out" >> "$LOG" 2>&1
            rows=$(.venv/bin/python -I -c "import pandas as pd;print(len(pd.read_parquet('$out/submission.parquet')))" 2>>"$LOG")
            if [ -z "$rows" ]; then say "$k COMPLETE without submission.parquet -> dropped"; [ $n = 1 ] && A1=0 || A2=0; continue; fi
            say "$k COMPLETE, submission.parquet rows $rows"
            so=$(status $other); case "$so" in *COMPLETE*) ;; *) say "delete other $other ($so)"; timeout 120 .venv/bin/kaggle kernels delete -y "$other" >> "$LOG" 2>&1 ;; esac
            .venv/bin/python -I - "$k" >> "$LOG" 2>&1 <<'E'
import json, sys
p = "analysis_v22/H10_banany2/req/submit_banany2.json"; r = json.load(open(p))
r.update(kernel=sys.argv[1], kernel_version=1, job_id="v22_h10_banany2_submit", requester_name="S1", requester_dispatch="ctx_e33261833b1a",
         title=r["title"].replace("ntl-v22-h10-banany2 v1", sys.argv[1].split("/")[1] + " v1") + " [watch_h10.sh 자동]")
json.dump(r, open("analysis_v22/H10_banany2/req/submit_banany2_auto.json", "w"), indent=2, ensure_ascii=False)
print("submit request:", json.dumps(r, ensure_ascii=False))
E
            sub=$(.venv/bin/python tools/exp_queue/expq.py submit --file $H/req/submit_banany2_auto.json 2>&1 | tail -2 | tr '\n' ' ')
            end "COMPLETE $k (rows $rows) -> expq submit: $sub" ;;
          *ERROR*|*CANCEL*)
            say "$k dropped ($s)"; [ $n = 1 ] && A1=0 || A2=0 ;;
        esac
    done
    if [ $A1 = 0 ] && [ $A2 = 0 ]; then end "both kernels dropped (ERROR/CANCEL), no submit"; fi
    if [ $(date +%s) -ge $DEADLINE ]; then
        for k in $K1 $K2; do timeout 120 .venv/bin/kaggle kernels delete -y "$k" >> "$LOG" 2>&1; done
        end "WAIT_H reached, both still not COMPLETE -> deleted both, no submit"
    fi
    sleep $POLL
done
