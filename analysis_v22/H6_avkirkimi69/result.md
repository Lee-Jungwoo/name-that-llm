# v22-H6 result: Avkir + Kimi L69 조기 종료 문 — **보류(R97, S1 22:2x · S8 36회)**

결론: **빌드 · R80 dry-run은 PASS입니다. R88 리허설은 Kaggle T4×2 대기로 한 번도 돌지 못했고, S8 36회 결정으로 보류합니다.**
- 보류 까닭(S1 msg_c64ea3a5344c): 'Avkir 채점 런에서 Kimi 문 닫힘(S10 6.70h)'은 잰 적 없는 장부 상수입니다(R97). 그리고 kirilltym 절제표로 보면 Kimi + L69가 그 코드의 채점 런에서 이미 돌 수 있습니다(R96″: 이미 든 몫은 빼야 함).
- **다시 열 조건**: 공개 채점 런 시간 실측이 S10 장부(우리 노드 Kimi 남음 2,242 s · 664 s)와 맞을 때. 그때는 아래 '다시 열 때'대로 같은 바이트로 리허설만 돌리면 됩니다.
- P0-E2-1(S1 요청 CPU, 결과 전 덧붙임 `ec670fe`): 정직 L69 18-class probe를 Avkir 규칙으로 붙이면 Kimi 아닌 행 Δ +0.0005 [0.0, +0.0015]였습니다(2,094행 중 2행 바뀜). 문턱 +0.003에 못 미치므로 **중간**입니다.

- 2026-12-14 19:0x ~ 22:2x KST. T1 v22-H6(task_1691310c2700, dispatch ctx_07bf06fda898).
- 커밋:
  - design **`2dd013d`**(결과 전).
  - 빌드 · R80 · 리허설 요청서 `b622052`.
  - 덧붙임 P0-E2-1 design `ec670fe`(결과 전), P0-E2-1 결과 `b3d51a0`.
- 쓴 것:
  - Kaggle GPU **약 0.02h**: 탐침 `ntl-v22-h6-probe` 1회 COMPLETE(nvidia-smi · torch.cuda). 리허설 셋은 모두 QUEUED에서 지웠습니다.
  - 서버 CPU 약 15분: make · dry-run 36 s × 2 · 장부 · P0-E2-1 2회.
  - 제출 0.

## 0. 고침(S1 요청): +0.0111은 보드가 아니라 CV
- design 머리의 'R94″ 공개 보드 실측 Kimi L69 +0.0111'은 **CV 값**입니다. 출처는 토론 767293의 'L69 probe CV +0.0111 · 합 +0.0141'입니다(agy R2 · R3 E2 줄).
- 보드 실측은 둘입니다:
  - 토론 767293의 Kimi(full) 보드 +0.007.
  - **kirilltym 12-14 절제표: Avkir와 같은 코드에서 Kimi INT3 + L69 probe가 V26 0.726 → V29 0.733, 보드 +0.007**(agy `out/orchestration/research/R1_kaggle_public_agy_20261214-2154.md` ②).
- 그래서 R94″ 자격은 보드 +0.007(≥ +0.004)로 여전히 채워집니다. 다만 E는 R96′대로 보수적으로 **0.007 × 0.5 × p**로 고칩니다. design의 p ≈ 0.25를 넣으면 **+0.0009**입니다(design의 +0.0014에서 내림).
- 그리고 R96″: 이 +0.007이 V27(= Avkir) 채점 런에서 이미 든 몫이라면(Kimi가 그 런에서 돌았다면) 우리 판이 더하는 몫은 0입니다. 이것이 보류 까닭입니다.

## 1. 한 것(결과 전 설계대로)
- **Avkirkimi69**(`kernel_Avkirkimi69`, 슬러그 `ntl-v22-h6-avkirkimi69`, ipynb sha `6991c3700099`):
  - Avkir 셀 92개 중 91개는 바이트 그대로입니다.
  - 셀 71에는 줄 7개만 더했습니다: `kimi_plan.PROBE_SECONDS = 2_180`과 주석입니다. 원래 줄은 모두 남아 있습니다.
  - 입력 35와 metadata는 Avkir와 같습니다(`logs/make_h6.log` 29 PASS).
- **리허설**(`kernel_rehearsal`, sha `7a8c55d30587`, 100셀): Avkirkimi69 92셀 바이트 그대로 + R 셀 8개(H84 R0 ~ R3 + R4′ ~ R7′).
  - R4′는 Kimi 시계를 H84 e_kimi 7.877h(남음 2,242 s)로 고정하고 `apply_vote` 기록기를 감쌉니다.
  - R5′는 T_reh · P_reh로 채점 Kimi 시간을 투영합니다.
  - R6′는 ATLAS 줄을 Kimi 있음 · 없음 둘로 셉니다.
  - R7′는 문턱 ① ~ ⑤를 봅니다.
- **R80 dry-run PASS**(`logs/dryrun_h6.log`, 8길): 진짜 `kimi_apply` · `kimi_plan` · 셀 71 바이트로 돌렸습니다.

| 길 | 결과 |
|---|---|
| A 남음 2,242 s | 열림 → probe only → applied(큐 53 · 바뀜 3), worker 기한 2,241.6 s, 문턱 ① ~ ⑤ PASS(가짜 결과로) |
| B worker crash | skipped, OUT 그대로, ①만 FAIL |
| C 남음 2,100 s | `Insufficient time for Kimi` |
| C2 남음 2,500 s | applied(원래 문 3,000이면 닫혔을 칸) |
| F in-sample 뒤집기 | `Too many changes` → OUT 그대로, ① 규칙대로 PASS, ATLAS keep_kimi False |
| G 기한 넘김 | 20 s에 TimeoutExpired로 죽임, OUT 그대로, CLM · ATLAS 셀 그대로 |
| D 스위치 0 | Avkirkimi69 커밋 짧은 길 3행 |
| E rerun env | 무동작 |

- 시간 장부(결과 전, `logs/ledger_h6_pre.log`):
  - 문이 열리는 S10은 H84 노드 ≤ 6.717h, H1 노드 ≤ 6.279h입니다.
  - 열린 칸에서 Kimi L69 필요 시간은 scaled 1,311 s · cap 1,823 s입니다.
  - 모든 칸에서 V1 1,350행(33.3 %) · CLM 돎 · ATLAS 9.8 % 완주이고, 끝은 ≤ 8.51h입니다.

## 2. 리허설: 돌지 못함(Kaggle T4×2 대기)

| 슬러그 | push | 상태 | 처리 |
|---|---|---|---|
| `ntl-v22-h6-avkirkimi69rehearsal` | 19:11 | QUEUED 11분 | R45로 지움, expq 취소 |
| `…rehearsal2`(같은 바이트) | 19:23 | QUEUED **2h25m** | 지움(expq timeout 1.4h는 대기 시간까지 셈 → failed) |
| `…rehearsal3`(같은 바이트) | 21:49 | QUEUED 약 35분 | S8 36회 결정으로 S1이 지움, expq 취소 |
| 탐침 `ntl-v22-h6-probe`(스크립트 · 단일 T4 · 입력 0) | 19:33 | 곧바로 RUNNING → COMPLETE | — |
| 탐침 2 `ntl-v22-h6-probe2`(리허설과 같은 ipynb metadata · 입력 0) | 20:02 | 6분 QUEUED | 지움 |

- 진단: 입력(35개 모두 12-12 이전 판, 커널 입력 estopadilla 11-15)이나 슬러그 문제가 아닙니다. **T4×2 노트북 자리 막힘**입니다. 할당량은 약 5h 남아 있었습니다(S1 표).
- 그래서 리허설 문턱 ① ~ ⑤는 **판정 없음**입니다. T_reh(Avkir worker의 L69 실제 시간)도 재지 못했습니다.

## 3. 덧붙임 P0-E2-1(CPU, `logs/p0e21_h6.log` · `p0e21_h6.json`)

| 무엇 | 값 |
|---|---|
| 행 | pooled L69 2,094행(H35 · H58 · v22-H5, kimi 150), B0 fold |
| 정직 probe | 표준화 → PCA 18 → LR C 0.1(공개 kprobe 꼴). 단독 18-class BA 0.3636 · Kimi 아닌 17-class BA **0.3809**(바탕 0.724) |
| Avkir 규칙(큐 191행, w 0.10, 상한 걸리지 않음) | **Kimi 아닌 행 Δ +0.0005 [0.0, +0.0015], 고침 1 · 망침 0** → 중간(문턱 +0.003) · 전체 Δ +0.0005 · kimi 행 Δ 0 |
| 조밀 융합(w를 fold 안에서 고름: 0.05 × 4, 0.5 × 1) | Kimi 아닌 행 Δ −0.0015 [−0.0051, +0.0015], 고침 4 · 망침 7 |

- 읽기(추정):
  - 우리 정직 probe는 바탕 위에서 w 0.10으로 거의 아무 행도 바꾸지 않습니다(바뀜 2 / 191).
  - 조밀하게 붙이면 오히려 망칩니다.
  - 그러니 대리 B 바탕에서는 '공개 CV +0.0111'이 Kimi 아닌 행으로 재현되지 않습니다.
- 한계(추정):
  - 공개 probe는 train 2,699행 전부로 맞췄고, 우리 정직 probe는 fold마다 약 1,675행으로 맞췄습니다. 그래서 probe가 약할 수 있습니다.
  - 바탕(대리 B 0.711)은 Avkir 결정 점수가 아닙니다. 로짓 크기가 다르면 w 0.10의 효과가 달라집니다.
  - pooled L69가 없는 train 605행은 빠졌습니다.

## 4. 다음 수(S1 요청 두 줄 + 이 카드의 것)
- **P0-E2-1(위 3장)**: 중간(+0.0005). GPU로 나머지 605행을 읽어 2,699행 전부로 다시 재는 길(agy R3 원안 '1,531행 조기 종료 약 30분')은 E가 작습니다. Kimi 아닌 행 신호가 +0.003에 한참 못 미치기 때문입니다. 띄우지 않기를 권합니다.
- **P0-E1-1(agy R3 3번)**: Kimi INT3 한 패스 대배치 N = 600 / 2,000 / 4,053, L0 ~ 15 · ≤ 45분으로 s/행을 늘려 잽니다.
  - L69 ≤ 0.69 s/행이면 이 카드의 문 여유가 커집니다.
  - 지금 우리 수치는 H5 L69 2,033 s / 1,011 test 행 = 2.01 s/행이고, 위치 상한 103,487이면 1,823 s(추정)입니다.
  - 이 카드가 다시 열릴 때(아래 조건)만 값이 있습니다. 보류 동안은 E ≈ 0입니다(R96″).
- **다시 열 때**:
  - `req/rehearsal3.json` 꼴로 새 슬러그 하나를 냅니다(`make_h6.py <slug> <dir>`, 같은 바이트 sha `7a8c55d30587`).
  - expq `timeout_h`는 대기까지 세므로 2.5 이상으로 둡니다.
  - PASS면 Avkirkimi69 FAST_COMMIT · 제출 요청서를 만듭니다(design 4장 · 5장 문턱 그대로).
- **B안(design 6장, 설계만)**: Flash INT4로 train 표를 다시 뽑아 V1 엔진을 바꾸면 Kimi full 문이 열립니다. GPU 약 2.1h, E × p ≈ +0.0016(추정).
  - 단 R96″로 같은 의심이 있습니다(Kimi가 채점 런에서 이미 돈다면 0). S8 36회에서 함께 보류입니다.

## 판정 입력
`판정 입력: v22-H6 | 보류(R97, S8 36회 — Avkir 채점 런 Kimi 닫힘은 잰 적 없는 장부 상수, kirilltym 절제표 Kimi+L69 보드 +0.007(V26 0.726→V29 0.733)이 V27 채점 런에 이미 들었을 수 있음 R96″) | 빌드 PASS(Avkirkimi69 sha 6991c3700099, 셀 71 +7줄 PROBE_SECONDS 2,180) · R80 dry-run 8길 PASS | 리허설 미실행: T4×2 QUEUED(rehearsal 11분 · rehearsal2 2h25m · rehearsal3 약 35분, 1-T4 탐침 COMPLETE · T4×2 빈 탐침 QUEUED) | P0-E2-1 정직 L69 18-class probe · Avkir 규칙 Kimi 아닌 행 Δ +0.0005 [0.0, +0.0015](2행/191) 중간, 조밀 −0.0015 | E 고침: CV +0.0111 → 보드 0.007 × 0.5 × p(0.25) ≈ +0.0009 | GPU 0.02h · 제출 0 | design 2dd013d`

## 삭제함
- scratchpad `dry_h6`(dry-run 가짜 나무, 약 30 MB)는 dry-run이 스스로 지웠습니다. scratchpad `sm`(dataset metadata 1개, 4 KB)도 지웠습니다.
- 같은 바이트 사본 `kernel_rehearsal2/` · `kernel_rehearsal3/`(각 약 600 KB, 커밋 안 함)는 지웠습니다. 다시 열 때 `make_h6.py`로 다시 만듭니다.
- Kaggle: 리허설 슬러그 셋 · 탐침 2(모두 QUEUED)를 지웠습니다(rehearsal3은 S1이 지움). 탐침 1(COMPLETE)은 남겼습니다.
- 체크포인트 · 캐시는 만들지 않았습니다. 커널 출력도 없습니다(리허설이 돌지 않음).
