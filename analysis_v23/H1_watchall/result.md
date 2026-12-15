# v23-H1 결과 — R98′ autopilot 감시 점수 순 전체 (kernel id)

- design 커밋 1e29d8d (결과 전 실패 기준: 목록 0 · 오류 · 감시 < 8 → 옛 판으로).
- dry-run 1회 (12-15 16:23:57 ~ 16:25:19, 제출 0, state 안 씀) — `out/v22/autopilot/watch.log`:
  - 감시 목록: 웹 170개(점수·날짜 순 2쪽씩) · 후보 77 → 조회 30 · 고른 이유 {목록≥문턱 0, 기억 id 0, PUB_WATCH 9, 상위 근처 9, 48h·점수 없음 59}
  - 목록 최고: 0.741 kozykappa V51, 0.740 lightningv08 v62, 0.740 banany338 small-experiments
  - 실측 회차: 30개 커널 · 우리 최고 0.741 (COMPLETE 59891383) · 문턱 0.742 · 걸린 판 0
- 감시 수 8 → 30 (dushiqi2026/ntl-0-741-fork-gpt-sibling-calibration id 152277050 v2 채점 중 포함). ≥ 0.742 판: 없음.
- 실패 기준: 셋 다 해당 없음 → 새 판 유지. 실행 중 autopilot(pid 4066629)은 매 tick 새 python이라 다음 회차부터 새 코드.
- 남은 한계: 48h·점수 없음 59개 중 최근 12개만 판 조회(상한 30); 나머지는 채점되면 목록 best로 잡힘(≥ 문턱이면 우선 0).
- 삭제함: 없음(코드만).
