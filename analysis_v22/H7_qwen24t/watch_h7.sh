#!/bin/bash
# v22-H7 nohup watcher (S1 R95″ gap plan, 12-14 22:2x): runs without Claude.
# Every POLL s (default 1800) asks Kaggle for the kernel status.
#   COMPLETE          -> download output, run judge_h7.py (design ff81248 thresholds), write result.md (auto_result_h7.py),
#                        commit + push our own paths, write the end marker, try one Orca status to the coordinator (S1).
#   ERROR / CANCEL    -> push the same bytes once more (same slug, new version; no new slug), then keep watching.
#   QUEUED / RUNNING  -> if WAIT_H hours (12, queue included) pass since the last push: push once more as above; after the second
#                        push times out too, write a 'no result' result.md and stop.
# Log: out/v22/H7/watch.log. End marker: line 'H7 WATCH END: <state>' in the log and file out/v22/H7/watch_end.txt.
#   nohup bash analysis_v22/H7_qwen24t/watch_h7.sh > /dev/null 2>&1 &
cd /home/ubuntu/develop/jungwoo/cau/26_2/name-that-llm || exit 1
K=blkbeansoymilk/ntl-v22-h7-qwen24tb
KD=analysis_v22/H7_qwen24t/kernel_h7b
H=analysis_v22/H7_qwen24t
OUT=out/v22/H7/kernel_out_w
LOG=out/v22/H7/watch.log
END=out/v22/H7/watch_end.txt
POLL=${POLL:-1800}
WAIT_S=$(( ${WAIT_H:-12} * 3600 ))
PUSH_T=${PUSH_T0:-$(date +%s)}
PUSHES=1
ORCA=/home/ubuntu/.orca/cli/bin/orca
mkdir -p out/v22/H7
say() { echo "[$(date '+%F %T')] $*" >> "$LOG"; }

finish() {
    local state=$1 gpu='?'
    [ -f "$OUT/h7/summary.json" ] && gpu=$(.venv/bin/python -I -c "import json;print(round(json.load(open('$OUT/h7/summary.json')).get('wall_s',0)/60,1))" 2>/dev/null)
    .venv/bin/python -I $H/auto_result_h7.py --dir "$OUT/h7" --kernel "$K" --state "$state" --gpu-min "$gpu" --pushes "$PUSHES" >> "$LOG" 2>&1
    local files="$H/result.md"
    for f in $H/logs/judge_h7.json $H/logs/judge_h7.log; do [ -f "$f" ] && files="$files $f"; done
    git add $files >> "$LOG" 2>&1
    git commit -q -m "v22-H7 결과(자동, 서버 감시 watch_h7.sh): $state — 판정 스크립트 숫자 그대로(design ff81248 문턱)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" -- $files >> "$LOG" 2>&1
    for k in 1 2 3; do
        (git pull -q --ff-only --rebase=false || git pull -q --no-rebase --no-edit) >> "$LOG" 2>&1
        git push -q >> "$LOG" 2>&1 && break
        sleep 60
    done
    local line
    line=$(grep -h '^판정 입력' $H/result.md | head -1)
    say "H7 WATCH END: $state | commit $(git log --oneline -1 -- $H/result.md | cut -c1-12) | $line"
    echo "H7 WATCH END: $state $(date '+%F %T') $line" > "$END"
    $ORCA orchestration send --from term_368f95a9-44c6-4988-bc0e-6a4db7def573 --type status \
        --subject "v22-H7 감시 끝(자동): $state" \
        --body "watch_h7.sh가 끝났습니다. result.md 커밋 $(git log --oneline -1 -- $H/result.md | cut -c1-8). ${line:0:1500}" \
        --task-id task_1a4ead4806b2 --dispatch-id ctx_9984b70c588b >> "$LOG" 2>&1 || say "orca send failed (result is committed)"
    exit 0
}

repush() {
    if [ "$PUSHES" -ge 2 ]; then finish "$1(두 번째 push도)"; fi
    say "repush same bytes ($1): kaggle kernels push -p $KD"
    timeout 300 .venv/bin/kaggle kernels push -p "$KD" >> "$LOG" 2>&1
    PUSHES=2; PUSH_T=$(date +%s)
}

say "watch start: kernel $K poll ${POLL}s wait ${WAIT_S}s push_t $(date -d @$PUSH_T '+%F %T')"
while true; do
    s=$(timeout 120 .venv/bin/kaggle kernels status "$K" 2>&1 | tail -1)
    say "status: $s"
    case "$s" in
        *COMPLETE*)
            rm -rf "$OUT"; mkdir -p "$OUT"
            timeout 3600 .venv/bin/kaggle kernels output "$K" -p "$OUT" >> "$LOG" 2>&1
            if [ -f "$OUT/h7/pooled.npz" ] && [ -f "$OUT/h7/summary.json" ]; then
                say "output ok: $(ls -la $OUT/h7 | tr '\n' ' ' | cut -c1-600)"
                if OMP_NUM_THREADS=1 timeout 3600 nice -n 10 .venv/bin/python -I -W ignore $H/judge_h7.py --dir "$OUT/h7" > $H/logs/judge_h7.log 2>&1; then
                    finish judged
                else
                    say "judge failed: $(tail -3 $H/logs/judge_h7.log | tr '\n' ' ')"; finish judge_error
                fi
            else
                say "COMPLETE without pooled.npz: $(ls -R $OUT 2>/dev/null | tr '\n' ' ' | cut -c1-400)"
                finish complete_no_pooled
            fi ;;
        *ERROR*|*CANCEL*)
            repush "kaggle_error" ;;
        *QUEUED*|*RUNNING*)
            if [ $(( $(date +%s) - PUSH_T )) -gt "$WAIT_S" ]; then repush "timeout_${WAIT_H:-12}h"; fi ;;
        *) ;;  # auth / network hiccup: try again next poll
    esac
    sleep "$POLL"
done
