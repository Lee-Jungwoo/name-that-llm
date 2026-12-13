# v22-H1 result: Avkir + q38r(R94 단계 하나) 빌드 + R88 리허설

결론: **R88 리허설 PASS(①~④ 모두)입니다. Avkirq38(`ntl-v22-h1-avkirq38`)은 커밋 · 제출 요청서까지 준비했습니다.** push(커밋) · 제출은 S1이 하고, Av734q38b2 LB ≥ 0.736일 때만입니다.
- 채점 길(V1 · 형제 · Kimi 문 · CLM · ATLAS 뒤, 시계 8.44h)에서 q38r은 600행 중 150행을 고르고 150행을 매겼습니다. 판독기 env `import bitsandbytes`는 rc 0(0.50.2)이고, 출력은 600행 = 입력 600행입니다.
- V1(INT4 240 · Flash 240)과 ATLAS(read 59)는 H84와 같은 행 수입니다.
- **자리는 ATLAS 뒤(셀 88 앞)입니다.** 브리프의 '마지막 융합 앞'에서 한 칸 뒤로 옮겼습니다. ATLAS 앞이면 q38r이 바꾼 행이 ATLAS 줄(`a == current`)에서 빠지기 때문입니다(design 0장, 결과 전).
- 장부상 다른 단계 덮개 변화는 0입니다. 우리 S10 추정 6.70h에서 q38r 덮개는 1,014행(1.00)입니다.

- 2026-12-14 06:2x ~ 07:4x KST. T1 v22-H1(task_bd18df7b5947, dispatch ctx_be4fd2ffd0f7).
- 커밋:
  - design **`2e8a2bd`**(결과 전).
  - 빌드 · R80 dry-run · 리허설 요청서 `8c4ae05`.
- 쓴 것:
  - Kaggle GPU 약 0.85h(리허설 v1 06:35 push → 곧바로 RUNNING → 약 07:26 COMPLETE, expq 50분 49초).
  - 서버 CPU 약 5분(make · dry-run 13 s × 2 · 장부).
  - 제출 0.

## 1. 빌드 · R80(결과 전, `logs/make_h1.log` · `logs/dryrun_h1.log`, 둘 다 PASS)
- **Avkirq38**(`kernel_Avkirq38`, ipynb sha `b5a4153c574d`, 95셀):
  - Avkir 셀 92개는 바이트 · 순서 그대로입니다.
  - 새 셀은 셋입니다: Q0(자리 3), Q1(자리 88), Q2(자리 91).
  - 입력 36 = Avkir 35 + `blkbeansoymilk/ntl-v21-h37-q38r-ds`. ipynb metadata는 Avkir 그대로입니다.
  - Q1의 bnb 줄은 `BNB_SNIPPET_P75B` 바이트입니다.
- **리허설**(`kernel_rehearsal`, sha `a6577caf404d`, 104셀):
  - Avkirq38 95셀은 바이트 그대로입니다.
  - R 셀은 아홉입니다: H84 R0 ~ R6, R7a(ATLAS 뒤, 시계 = 채점 ATLAS 끝), R7b(Q1 뒤).
- dry-run 여섯 길, 모두 PASS:

| 길 | 결과 |
|---|---|
| A 정상 | used 150/150, PASS |
| B 판독기 crash | SKIPPED, OUT 그대로, ①만 FAIL |
| C 시계 8.80h | 가드 SKIPPED |
| F R54 | w 1.2 → 0.6 |
| D 스위치 0 | Avkirq38 커밋: Q0 통과, variant-proof `not run (FAST_COMMIT)` |
| E rerun env | 무동작 |

- 조용한 pip 실패 grep은 0건입니다.

## 2. 리허설 결과(`logs/rehearsal/report.json` · `kernel_stdout.txt` · `variant-proof.json`)

| # | 문턱(결과 전) | 값 | 판정 |
|---|---|---|---|
| ① | q38r used ∧ rows_scored > 0 ∧ 판독기 env bnb rc 0 | **used, 150/150**, reader_rc 0, 판독기 env **rc 0(0.50.2)**. 주 env는 rc 1 `ModuleNotFoundError`(기대값) | PASS |
| ② | V1 applied ∧ INT4 ≥ 240 ∧ Flash ≥ 240 | applied, **240 · 240** | PASS |
| ③ | ATLAS applied ∧ read ≥ 59 | applied, **read 59**(positions 16,116, 바꾼 행 11) | PASS |
| ④ | OUT 행 = 입력 600 ∧ id 순서 ∧ 유일 | **600/600**, 같음, 유일. 커밋 꼬리는 `Verified rows 3` · `Public example only` | PASS |

- 커널 로그 원문:
  - `Q38R commit check: …ntl-v21-h37-q38r-ds/q38r_reader.py | full sha ok True | shards [2542796928, …, 849400424] | bitsandbytes wheels 1 […lightningv08/…/qwen38-offline-linux/bitsandbytes-0.50.2-py3-none-manylinux_2_24_x86_64.whl]`
  - `Q38R plan: 150/600 rows (513 eligible), elapsed 8.44 h, estimate 200 rows 0.10 h (all 0.10 h), stop 8.833 h`
  - `Q38R bnb for the reader: {'wheels': 1, …, 'pip_rc': 0, 'pip_err': '', 'installed': True}`
  - `== Q38R DONE {"load_s": 161.4, "total_s": 269.4} {"halvings": 0, "deadline_hit": false, "score_s": 105.7, "rows": 150, "scored": 150, "nonfinite": 0, "s_per_row": 0.7045…} ==`
  - `Q38R used: rows 150/150 scored, weight 1.2, changed 48 (share of scored 0.320), blocked 3 (GLM / typography), q38r agrees with the current answer on 0.547, 4.6 min`
  - `H1 REHEARSAL: … verdict=PASS`
- 고를 수 있는 행은 513/600(0.855)입니다. 잠긴 행 70(GLM), 앞 단계가 고친 행 17입니다. R54는 발동하지 않았습니다(0.32 < 0.618).
- 단계별 실제 시간:
  - 준비 248.6 s.
  - V1 2,185 s: INT4 522 s, **Flash 1,613.6 s**.
  - 형제 2.7 s, Kimi 0.2 s(skipped `Insufficient time for Kimi`), CLM 119.5 s, ATLAS 36.5 s(load 7.7 s).
  - q38r 275 s: 올리기 161.4 s, 매기기 105.7 s, 0.705 s/행.
  - 합계 48.2분.
- 판정 밖 참고:
  - 리허설 행은 train이라 in-sample입니다. q38r 150행 정확도 0.96, q38r 전 · 후 전체 정확도 0.7683 → 0.8383. 해석하지 않습니다.
  - GPU T4 × 2, `/kaggle/tmp` 남은 디스크 2,681.9 GB.
  - expq는 `failed`로 적었습니다. 사유 'Traceback'은 report에 옮겨 적은 주 env bnb import 실패 문구입니다(커널 stdout 안 Traceback 1개 = 그것뿐). 커널은 COMPLETE입니다.

## 3. 장부 다시 셈(`logs/ledger_h1_post.log`, 이번 리허설 실측)
- 이번 노드의 V1 Flash는 1,613.6 s였습니다(H84 1,096.4 s, ×1.47). 그래서 V1 끝 추정이 7.876h에서 **8.315h**(S10 6.70h)로 늦어졌습니다.
- 그 결과는 q38r과 무관합니다: Kimi 문 남음 664 s(닫힘), ATLAS 예산 1,633 s(필요 201 s, 완주 덮개 9.8 %).
- q38r 칸:

| S10(h) | V1 끝(h) | ATLAS 예산 s | q38r 시작(h) | q38r 행(덮개) 가드 값 | H83 속도 | q38r 끝(h) |
|---|---|---|---|---|---|---|
| 6.0(Kimi 열림) | 7.615 | 1,153 | 8.569 | 849(0.84) | 999(0.99) | 8.804 |
| 6.5 | 8.115 | 1,800 | 8.235 | 1,014(1.00) | 1,014(1.00) | 8.504 |
| **6.7** | **8.315** | **1,633** | **8.435** | **1,014(1.00)** | 1,014(1.00) | **8.704** |
| 7.0 | 8.459 | 1,115 | 8.579 | 800(0.79) | 945(0.93) | 8.804 |

- 실측 속도(161.4 s, 0.705 s/행)로는 6.70h에서 1,014행, 끝 8.683h입니다.
- 두 장부(H84 노드 · 이번 노드) 모두 **다른 단계 덮개 변화 0**(구조), **V1 덮개 33.3 %(1,350행) @6.70h**(R43 ≥ 20 %)입니다.

## 4. 낼 판(S1용)
- `req/avkirq38.json`: kaggle_kernel FAST_COMMIT, requester S1, done_marker `Public example only…`, fail_marker `Q38R commit check FAIL`.
- `req/submit_avkirq38.json`: kernel `blkbeansoymilk/ntl-v22-h1-avkirq38` v1, `s1_decision: true`.
- 조건: Av734q38b2 LB ≥ 0.736 ∧ 이 리허설 PASS ∧ 커밋 COMPLETE(Q0 줄 확인).
- LB 문턱(결과 전, design 5장): ≥ 0.739 채택 · 0.738 두 번째 읽기 · 0.736 ~ 0.737 묶음 · ≤ 0.735 닫음.
- 주의:
  - 리허설 커널과 Avkirq38은 같은 ipynb metadata(Avkir 5열쇠 다듬은 꼴)라서 같은 이미지입니다(추정). 리허설은 곧바로 RUNNING이었습니다.
  - 채점 노드가 이번처럼 Flash가 느리면 ATLAS 예산은 줄지만 완주합니다. q38r 덮개는 S10 ≤ 6.9h에서 1.00입니다(추정).

## 판정 입력
`판정 입력: v22-H1 | R88 리허설 PASS ①~④(ntl-v22-h1-avkirq38rehearsal v1: train 600행 · 대리 B · S10 6.70h 시계 → V1 240/240 · Kimi skipped · CLM applied · ATLAS read 59 → q38r(ATLAS 뒤, 시계 8.44h) used 150/150 · 판독기 env bnb 0.50.2 rc 0(주 env rc 1) · 출력 600=입력 600, load 161.4 s · 0.705 s/행 · 고를 수 있는 행 0.855 · changed 48 in-sample) | 자리 = ATLAS 뒤(앞이면 ATLAS 줄 a==current에서 q38r 행이 빠짐) → 다른 단계 덮개 변화 0, q38r 덮개 @6.70h 1,014행(1.00) · 이번 노드 V1 Flash ×1.47로 끝 8.70h | Avkirq38 sha b5a4153c574d, req/avkirq38.json · req/submit_avkirq38.json 준비(push · 제출 S1, q38b2 LB ≥ 0.736일 때) | design 2e8a2bd`

## 삭제함
- scratchpad `dry_h1`(dry-run 가짜 나무, 약 2 MB)는 dry-run이 스스로 지웠습니다.
- scratchpad `h1_kernel_stdout.txt`(140 KB)는 `logs/rehearsal/kernel_stdout.txt`로 옮겼습니다.
- 남김: `out/v22/H1/kernel_out`(916 K: report · variant-proof · 판독기 npz · v1 · clm 출력, gitignore).
- 체크포인트 · 캐시는 만들지 않았습니다.
