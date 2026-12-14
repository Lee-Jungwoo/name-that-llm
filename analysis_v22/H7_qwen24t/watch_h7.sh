#!/bin/bash
# v22-H7 nohup watcher (S1 R95″ gap plan 12-14 22:2x; two kernels since design 8장 b464638, S1 msg_28882e0fdd27). Runs without Claude.
# Every POLL s (default 1800) asks Kaggle for the status of the 1-T4 script kernel (qwen24ts) and the T4x2 kernel (qwen24tb).
#   First COMPLETE with pooled.npz -> run judge_h7.py on it (design ff81248 thresholds, ① on its own devices), write result.md
#     (auto_result_h7.py), delete the other kernel if it is not COMPLETE (GPU approval 1h), commit + push our own paths,
#     write the end marker, try one Orca status to the coordinator (S1).
#   1-T4: ERROR/CANCEL or COMPLETE without pooled -> dropped (no re-push), keep watching the T4x2 kernel.
#   T4x2: COMPLETE without pooled -> dropped. ERROR/CANCEL, or WAIT_H hours (12, queue included) since its last push -> push the same bytes once more (same slug);
#     after the second push fails too -> dropped. Both dropped -> 'no result' result.md and stop.
# Log: out/v22/H7/watch.log. End marker: line 'H7 WATCH END: <state>' in the log and file out/v22/H7/watch_end.txt.
#   PUSH_T0=<epoch of the T4x2 push> nohup setsid bash analysis_v22/H7_qwen24t/watch_h7.sh > /dev/null 2>&1 &
cd /home/ubuntu/develop/jungwoo/cau/26_2/name-that-llm || exit 1
KS=blkbeansoymilk/ntl-v22-h7-qwen24ts
KB=blkbeansoymilk/ntl-v22-h7-qwen24tb
KDB=analysis_v22/H7_qwen24t/kernel_h7b
H=analysis_v22/H7_qwen24t
LOG=out/v22/H7/watch.log
END=out/v22/H7/watch_end.txt
POLL=${POLL:-1800}
WAIT_S=$(( ${WAIT_H:-12} * 3600 ))
PUSH_T=${PUSH_T0:-$(date +%s)}
PUSHES=1
ALIVE_S=1; ALIVE_B=1
ORCA=/home/ubuntu/.orca/cli/bin/orca
mkdir -p out/v22/H7
say() { echo "[$(date '+%F %T')] $*" >> "$LOG"; }

finish() {   # $1 state, $2 kernel, $3 output dir
    local state=$1 k=$2 out=$3 gpu='?'
    [ -f "$out/h7/summary.json" ] && gpu=$(.venv/bin/python -I -c "import json;print(round(json.load(open('$out/h7/summary.json')).get('wall_s',0)/60,1))" 2>/dev/null)
    .venv/bin/python -I $H/auto_result_h7.py --dir "$out/h7" --kernel "$k" --state "$state" --gpu-min "$gpu" --pushes "$PUSHES" >> "$LOG" 2>&1
    local files="$H/result.md"
    for f in $H/logs/judge_h7.json $H/logs/judge_h7.log; do [ -f "$f" ] && files="$files $f"; done
    git add $files >> "$LOG" 2>&1
    git commit -q -m "v22-H7 결과(자동, 서버 감시 watch_h7.sh): $state · $k — 판정 스크립트 숫자 그대로(design ff81248 · b464638 문턱)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" -- $files >> "$LOG" 2>&1
    for i in 1 2 3; do
        (git pull -q --ff-only --rebase=false || git pull -q --no-rebase --no-edit) >> "$LOG" 2>&1
        git push -q >> "$LOG" 2>&1 && break
        sleep 60
    done
    local line
    line=$(grep -h '^판정 입력' $H/result.md | head -1)
    say "H7 WATCH END: $state $k | commit $(git log --oneline -1 -- $H/result.md | cut -c1-12) | $line"
    echo "H7 WATCH END: $state $k $(date '+%F %T') $line" > "$END"
    $ORCA orchestration send --from term_368f95a9-44c6-4988-bc0e-6a4db7def573 --type status \
        --subject "v22-H7 감시 끝(자동): $state" \
        --body "watch_h7.sh가 끝났습니다($k). result.md 커밋 $(git log --oneline -1 -- $H/result.md | cut -c1-8). ${line:0:1500}" \
        --task-id task_1a4ead4806b2 --dispatch-id ctx_9984b70c588b >> "$LOG" 2>&1 || say "orca send failed (result is committed)"
    exit 0
}

on_complete() {   # $1 kernel, $2 output dir, $3 other kernel; returns 1 if no pooled output
    local k=$1 out=$2 other=$3
    rm -rf "$out"; mkdir -p "$out"
    timeout 3600 .venv/bin/kaggle kernels output "$k" -p "$out" >> "$LOG" 2>&1
    if [ -f "$out/h7/pooled.npz" ] && [ -f "$out/h7/summary.json" ]; then
        say "output ok ($k): $(ls -la $out/h7 | tr '\n' ' ' | cut -c1-600)"
        so=$(timeout 120 .venv/bin/kaggle kernels status "$other" 2>&1 | tail -1)
        case "$so" in *COMPLETE*) ;; *) say "delete other kernel $other ($so)"; timeout 120 .venv/bin/kaggle kernels delete -y "$other" >> "$LOG" 2>&1 ;; esac
        if OMP_NUM_THREADS=1 timeout 3600 nice -n 10 .venv/bin/python -I -W ignore $H/judge_h7.py --dir "$out/h7" > $H/logs/judge_h7.log 2>&1; then
            finish judged "$k" "$out"
        else
            say "judge failed: $(tail -3 $H/logs/judge_h7.log | tr '\n' ' ')"; finish judge_error "$k" "$out"
        fi
    fi
    say "COMPLETE without pooled.npz ($k): $(ls -R $out 2>/dev/null | tr '\n' ' ' | cut -c1-400)"
    return 1
}

say "watch start (two kernels): $KS + $KB poll ${POLL}s wait ${WAIT_S}s T4x2 push_t $(date -d @$PUSH_T '+%F %T')"
while true; do
    if [ "$ALIVE_S" = 1 ]; then
        s=$(timeout 120 .venv/bin/kaggle kernels status "$KS" 2>&1 | tail -1); say "1-T4 status: $s"
        case "$s" in
            *COMPLETE*) on_complete "$KS" out/v22/H7/kernel_out_ws "$KB" || ALIVE_S=0 ;;
            *ERROR*|*CANCEL*) say "1-T4 dropped ($s)"; ALIVE_S=0 ;;
        esac
    fi
    if [ "$ALIVE_B" = 1 ]; then
        s=$(timeout 120 .venv/bin/kaggle kernels status "$KB" 2>&1 | tail -1); say "T4x2 status: $s"
        again=0
        case "$s" in
            *COMPLETE*) on_complete "$KB" out/v22/H7/kernel_out_w "$KS" || { say "T4x2 dropped (COMPLETE without pooled, same bytes would fail again)"; ALIVE_B=0; } ;;
            *ERROR*|*CANCEL*) again=1 ;;
            *QUEUED*|*RUNNING*) [ $(( $(date +%s) - PUSH_T )) -gt "$WAIT_S" ] && again=1 ;;
        esac
        if [ "$again" = 1 ]; then
            if [ "$PUSHES" -ge 2 ]; then say "T4x2 dropped after the second push ($s)"; ALIVE_B=0
            else say "T4x2 repush same bytes ($s)"; timeout 300 .venv/bin/kaggle kernels push -p "$KDB" >> "$LOG" 2>&1; PUSHES=2; PUSH_T=$(date +%s); fi
        fi
    fi
    if [ "$ALIVE_S" = 0 ] && [ "$ALIVE_B" = 0 ]; then finish no_result "$KB" out/v22/H7/kernel_out_w; fi
    sleep "$POLL"
done
