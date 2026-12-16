#!/bin/bash
# R98 공백 자동 조종 (v22-H11): Claude 주간 한도 공백 동안 서버에서 pub_measured_watch.py tick을 POLL초(기본 300)마다 부름.
# tick 안에서 실측은 1h에 한 번, 띄운 사본(inflight)은 매 tick 상태 확인. 상한 UNTIL(기본 2026-12-23 15:00 KST = 다음 주간 리셋, v24-H1).
# v24-H1(12-16): 사본 = make_h4 꼴 고정 사본(R100), 관문 ①(den42pin/V27 모듈 비율 ≥ 0.50) · ⑥(이미지 · 고정 · 입력 판 = 원본 채점 런).
# 끝 표시: out/v22/autopilot/watch.log의 'AUTOPILOT END'. 멈추기: kill <pid> (pid는 out/v22/autopilot/watch.pid).
#   nohup setsid bash tools/workflow/pub_measured_watch.sh > /dev/null 2>&1 &
cd /home/ubuntu/develop/jungwoo/cau/26_2/name-that-llm || exit 1
OUT=out/v22/autopilot
LOG=$OUT/watch.log
POLL=${POLL:-300}
UNTIL=${UNTIL:-"2026-12-23 15:00 KST"}
DEADLINE=$(TZ=Asia/Seoul date -d "$UNTIL" +%s) || exit 1
mkdir -p $OUT
echo $$ > $OUT/watch.pid
say() { echo "[$(date '+%F %T')] $*" >> "$LOG"; }
trap 'say "AUTOPILOT END: 신호로 멈춤 (pid $$)"; exit 0' TERM INT
say "AUTOPILOT START pid $$, POLL $POLL s, 상한 $(TZ=Asia/Seoul date -d @$DEADLINE '+%F %T KST')"
while [ "$(date +%s)" -lt "$DEADLINE" ]; do
    timeout 3000 .venv/bin/python -I tools/workflow/pub_measured_watch.py tick >> $OUT/tick.out 2>&1 \
        || say "tick 종료 코드 $? (tick.out 끝: $(tail -1 $OUT/tick.out | cut -c1-160))"
    sleep "$POLL"
done
say "AUTOPILOT END: 상한 $(TZ=Asia/Seoul date -d @$DEADLINE '+%F %T KST') 닿음"
