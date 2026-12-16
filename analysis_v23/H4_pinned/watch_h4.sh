#!/bin/bash
# v23-H4 nohup watcher (watch_h9.sh form; R100 pinned copies). Runs without Claude. Each kernel is handled on its own (both get submitted):
#   COMPLETE -> download output, check submission.parquet -> check `kaggle kernels pull -m` docker_image has 2757e0c7 (pin really applied)
#     -> write req/submit_<key>_auto.json (kernel = current slug, requester S1 so S1 gets the expq notice) -> expq submit -> log + Orca status.
#   ERROR/CANCEL, missing parquet or wrong image -> that kernel dropped, no submit.  WAIT_H hours (default 6) -> stop, no submit for the rest.
# Slugs can be overridden after R45 (same bytes, new slug): KAL=blkbeansoymilk/... DEN=blkbeansoymilk/...
# Log: out/v23/H4/watch.log. End marker: out/v23/H4/watch_end.txt.
#   nohup setsid bash analysis_v23/H4_pinned/watch_h4.sh > /dev/null 2>&1 &
cd /home/ubuntu/develop/jungwoo/cau/26_2/name-that-llm || exit 1
H=analysis_v23/H4_pinned
LOG=out/v23/H4/watch.log
END=out/v23/H4/watch_end.txt
POLL=${POLL:-300}
DEADLINE=$(( $(date +%s) + ${WAIT_H:-6} * 3600 ))
KAL=${KAL:-blkbeansoymilk/ntl-v23-h4-kalv5pin}
DEN=${DEN:-blkbeansoymilk/ntl-v23-h4-den42pin}
ORCA=/home/ubuntu/.orca/cli/bin/orca
mkdir -p out/v23/H4
echo $$ > out/v23/H4/watch.pid
say() { echo "[$(date '+%F %T')] $*" >> "$LOG"; }
status() { timeout 120 .venv/bin/kaggle kernels status "$1" 2>&1 | tail -1; }
notify() {
    $ORCA orchestration send --from term_22dba7ac-8b47-4094-b726-008c8369c91a --type status --subject "$1" --body "$2" \
        --task-id task_7cd5bcdc02f1 --dispatch-id ctx_c425bb64b62e >> "$LOG" 2>&1 || say "orca send failed"
}
declare -A K=([kalv5pin]=$KAL [den42pin]=$DEN) ALIVE=([kalv5pin]=1 [den42pin]=1) RES=()
finish() { [ "${ALIVE[$1]}" = 1 ] || return; ALIVE[$1]=0; RES[$1]="$2"; say "$1 END: $2"; notify "v23-H4 $1 감시(자동): ${2:0:80}" "$2 (log $LOG)"; }

say "start pid $$, POLL $POLL s, deadline $(date -d @$DEADLINE '+%F %T'), kal=$KAL den=$DEN"
while :; do
    for key in kalv5pin den42pin; do
        [ "${ALIVE[$key]}" = 1 ] || continue
        k=${K[$key]}; s=$(status $k); say "$k: $s"
        case "$s" in
          *COMPLETE*)
            out=out/v23/H4/watch_out_$key; rm -rf $out; mkdir -p $out
            timeout 1800 .venv/bin/kaggle kernels output "$k" -p "$out" >> "$LOG" 2>&1
            rows=$(.venv/bin/python -I -c "import pandas as pd;print(len(pd.read_parquet('$out/submission.parquet')))" 2>>"$LOG")
            if [ -z "$rows" ]; then finish $key "$k COMPLETE without submission.parquet -> no submit"; continue; fi
            pm=out/v23/H4/watch_pullm_$key; rm -rf $pm; mkdir -p $pm
            timeout 300 .venv/bin/kaggle kernels pull "$k" -p "$pm" -m >> "$LOG" 2>&1
            img=$(.venv/bin/python -I -c "import json;print(json.load(open('$pm/kernel-metadata.json')).get('docker_image',''))" 2>>"$LOG")
            say "$k COMPLETE, submission.parquet rows $rows, docker_image $img"
            case "$img" in *2757e0c7d1e0a9cb43da657b97e223c321a98f5014bdf64f44f2f6b083ad2b2f*) ;;
              *) finish $key "$k image NOT pinned ($img) -> no submit (decision needed)"; continue ;; esac
            .venv/bin/python -I - "$key" "$k" >> "$LOG" 2>&1 <<'E'
import json, sys
key, k = sys.argv[1:]
p = f"analysis_v23/H4_pinned/req/submit_{key}.json"; r = json.load(open(p))
r.update(kernel=k, kernel_version=1, job_id=f"v23_h4_{key}_submit", requester_name="S1", requester_dispatch="ctx_e33261833b1a",
         title=r["title"].replace(f"ntl-v23-h4-{key} v1", k.split("/")[1] + " v1") + " [watch_h4.sh 자동]")
json.dump(r, open(f"analysis_v23/H4_pinned/req/submit_{key}_auto.json", "w"), indent=2, ensure_ascii=False)
print("submit request:", json.dumps(r, ensure_ascii=False))
E
            sub=$(.venv/bin/python tools/exp_queue/expq.py submit --file $H/req/submit_${key}_auto.json 2>&1 | tail -2 | tr '\n' ' ')
            finish $key "COMPLETE $k (rows $rows, image 2757e0c7 pinned) -> expq submit: $sub" ;;
          *ERROR*|*CANCEL*)
            finish $key "$k dropped ($s), no submit" ;;
        esac
    done
    if [ "${ALIVE[kalv5pin]}" = 0 ] && [ "${ALIVE[den42pin]}" = 0 ]; then
        say "H4 WATCH END: kal: ${RES[kalv5pin]} | den: ${RES[den42pin]}"; echo "H4 WATCH END $(date '+%F %T')" > "$END"; exit 0
    fi
    if [ $(date +%s) -ge $DEADLINE ]; then
        for key in kalv5pin den42pin; do finish $key "WAIT_H reached, ${K[$key]} not COMPLETE -> no submit (kernel left as is)"; done
        echo "H4 WATCH END (deadline) $(date '+%F %T')" > "$END"; exit 0
    fi
    sleep $POLL
done
