# v23-H1 R98′ autopilot 감시를 점수 순 전체로 (kernel id 기준)

- 가설: R98 autopilot(`tools/workflow/pub_measured_watch.py`)이 PUB_WATCH 저자 커널만 보아 V51 fork 위 단계 판(dushiqi2026 'GPT sibling calibration' 등)을 놓친다. 웹 API ListKernels(competitionId 170484, SCORE_DESCENDING 1 ~ 2쪽 + DATE_RUN 1 ~ 2쪽, pageSize 50)로 넓히면 놓침이 없어진다.
- 바꾸는 요소 하나: `watch_refs()`의 감시 대상 고르기. 관문(R80 5개) · 하루 1칸 · 띄운 사본 · 상한(12-16 18:00 KST) · 제출 경로는 그대로.
- 근거: S8 39회 3.1(`out/orchestration/reflection_20261215-1620.md`), spec_v23 덧붙임 1 R98′.
- 외부 가중치: 없음(코드만). 제출 0. 서버 CPU. 받기 ≤ 50MB(목록 JSON 4쪽 + 판 조회).

## 새 감시 규칙
1. 웹 목록 4쪽(최대 200개)을 kernel id로 모음. 목록의 bestPublicScore ≥ 문턱(우리 최고 + 0.001)이면 저자와 상관없이 실측(GetKernelViewModel로 판 번호) → 기존 handle(관문)으로.
2. 실측(감시) 대상, 우선순위 순 · 한 회차 최대 30개:
   ① 목록 best ≥ 문턱 ② state.json `kernels`에 기억한 id(이전에 문턱을 넘었던 것; slug가 바뀌면 목록의 id로 새 ref를 따라감)
   ③ PUB_WATCH 저자 + 48h 안 실행(옛 감시, 미리 pull 우선순위) ④ 목록 best ≥ 우리 최고 − 0.003(상위 근처, 새 판이 넘을 수 있음)
   ⑤ 48h 안 실행 · best 없음(채점 중/첫 판, dushiqi2026류) 최근 순.
3. 처리 키는 kernel id 기준(`id<kid>/<판>`) — slug가 바뀌어도 같은 판을 두 번 다루지 않음.
4. 웹 목록이 실패하면 그 회차는 옛 방식(kaggle CLI PUB_WATCH 48h)으로 감시하고 watch.log에 적음.

## 결과 전 실패 기준 (이 커밋에 먼저 고정)
- 첫 회차(dry-run 포함)에서 웹 목록 0개 · 오류(예외/조회 실패) · 감시 커널 수 < 8 중 하나라도 → 옛 판 코드로 되돌려 커밋(git revert 아님, 이전 코드로 고쳐 커밋).
- 옛 판 감시 수 = 8(12-15 15:29 회차).
- 기대 효과 +0.0004(hypotheses_v23 표), 판정은 S1.

## 시간
- 서버 CPU 30분(코드 + dry-run 1회). 회차당 추가 요청: 목록 4 + 판 조회 ≤ 30(1.5 s 간격).
