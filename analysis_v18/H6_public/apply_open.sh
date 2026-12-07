#!/usr/bin/env bash
# v18-H6 할 일 4: expq 출처 허용 목록을 2026-12-10 00:00 KST에 푸는 패치 (design 8장). S1이 적용·커밋한다.
#   --check  : 적용할 수 있는지만 봄(아무것도 바꾸지 않음)
#   --apply  : 패치 적용 → tools/exp_queue 단위 시험(60개) → 해제 상태 출력. 커밋은 하지 않음(출력된 명령으로 S1이 커밋)
#   --revert : 되돌림 → 단위 시험(59개)
# 주의: 도는 expq 데몬은 옛 expq.py 코드를 메모리에 들고 있습니다. 적용 뒤 **데몬을 한 번 다시 띄워야** 새 코드(시각 해제)가 push 단계에 반영됩니다
#       (PROTOCOL: 데몬 재시작은 오케스트레이터가 함). 재시작 전에 남의 출처가 든 커널 요청을 넣지 마십시오(데몬 접수 단계가 옛 가드로 거절·오류).
#       패치는 시각으로 잠겨 있어(open_sources_from 2026-12-10T00:00:00+09:00) 그 전에 적용·재시작해도 00:00까지는 지금 규칙과 똑같이 거절합니다.
set -euo pipefail
cd "$(dirname "$0")/../.."
P=analysis_v18/H6_public/allowlist_open.patch
PY=.venv/bin/python
mode=${1:---check}
state() {
  $PY - <<'EOF'
import sys
sys.path.insert(0, "tools/exp_queue")
import expq
f = getattr(expq, "open_sources_from", None)
print("해제 시각:", f() if f else "(패치 없음)", "| 지금 열림:", expq.sources_open() if hasattr(expq, "sources_open") else False)
EOF
}
case "$mode" in
  --check)
    git apply --check "$P" && echo "적용 가능 (아직 적용 안 함)"
    state ;;
  --apply)
    git apply --check "$P"
    git apply "$P"
    (cd tools/exp_queue && ../../$PY -m unittest test_expq 2>&1 | tail -3)
    state
    echo "커밋: git commit -m 'expq: 출처 허용 목록 12-10 00:00 KST 해제(사용자 결정 12-08, v18-H6 패치)' -- tools/exp_queue/expq.py tools/exp_queue/source_allowlist.json tools/exp_queue/test_expq.py"
    echo "다음: 오케스트레이터에 expq 데몬 재시작 요청 (Orca 터미널 expq)" ;;
  --revert)
    git apply -R --check "$P"
    git apply -R "$P"
    (cd tools/exp_queue && ../../$PY -m unittest test_expq 2>&1 | tail -3)
    state ;;
  *) echo "사용: $0 --check|--apply|--revert"; exit 2 ;;
esac
