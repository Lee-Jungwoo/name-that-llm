결론: **R88 리허설 PASS(①~④ 모두)입니다. q38b는 제출할 수 있습니다. 다만 제출할 판은 다듬은 판 `ntl-v21-h83-av734q38b2` v1(커밋 COMPLETE)입니다.** 채점 길(셀 9 준비 · 바퀴 줄 · 셀 29 가드 · 판독기 env bnb)에서 q38r은 1,000행 중 250행을 매겼습니다(덮개 0.25). 판독기 env `import bitsandbytes`는 성공했고(0.50.2), 출력은 1,000행 = 입력 1,000행입니다.
- 옛 Av734q38b(`ntl-v21-h76-av734q38b`)는 19:27부터 3h 넘게 QUEUED였습니다. 원인은 ipynb `metadata.kaggle`의 이미지 핀(dockerImageVersionId 31523 + dataSources)으로 봅니다. 그래서 S1 승인(22:4x)을 받아 지웠습니다.
- 다듬은 판은 셀 바이트가 그대로입니다. 리허설 판도 같은 다듬기를 했으므로 두 판은 같은 이미지에서 돌았습니다. 그 이미지는 torch 2.11.0+cu130 · transformers 5.20.2이고, TRPRE 열쇠 env도 q14v5 · q8v5 모두 맞습니다.

# v21-H83 result: Av734q38b R88 채점 환경 덮개 탐침(리허설)

- 2026-12-13 22:2x ~ 23:0x KST. T1 v21-H83(task_296d7f5a50c7, dispatch ctx_d7dae7dfc1aa).
- 커밋:
  - design **`3edca8a`**(결과 전).
  - 빌드 · R80 dry-run `10bd710`.
  - QUEUED 고침(다듬은 metadata, S1 승인) `a861746`.
- 쓴 것:
  - Kaggle GPU 약 0.35h: 리허설 c 22:41 → 22:56 약 0.25h, q38b2 FAST_COMMIT 약 0.09h. QUEUED에서 지운 둘은 0입니다.
  - 서버 CPU 약 5분(make · dry-run · trim).
  - 제출 0.

## 1. 빌드 · R80(결과 전)
- `make_h83.py`(`logs/make_h83.log`, PASS):
  - 바탕 Av734q38b(sha `368917966b03`)에서 바뀐 바탕 셀은 **셀 9 한 줄뿐**입니다: `V1_REHEARSAL_N = globals().get('Q38R_REHEARSAL_N', 0)`.
  - 새 셀은 넷입니다(R0 · R1 · R2 · R3). 셀 28 · 29는 바이트 그대로이고, 입력은 49입니다. ipynb sha는 `3845784bd7c5`입니다.
- `dryrun_h83.py`(`logs/dryrun_h83.log`, **PASS**). 가짜 /kaggle 나무를 쓰고, 노트북 셀을 차례로 실행했습니다(셀 2 → R0 → 셀 9 리허설 머리 → … → 커밋 꼬리 셀 40). 네 길을 봤습니다:
  - A 정상: PASS.
  - B prefit 대역 + 120행 부분 덮개: PASS(덮개 0.12).
  - C 판독기 crash: report FAIL(①②). 꼬리는 셀 40까지 끝났습니다.
  - D 스위치 0: 리허설 없음, variant-proof `not run (FAST_COMMIT)`.
- `trim_h83.py`(`logs/trim_h83.log`, PASS):
  - metadata.kaggle를 {accelerator, isInternetEnabled, language, sourceType, isGpuEnabled true}로 다듬었습니다. 셀은 바이트 그대로이고, kernel-metadata 입력 49도 그대로입니다.
  - 리허설 c: sha `7682d16246b8`.
  - **Av734q38b2**: sha `32d22c267dcf`, 셀 = Av734q38b 그대로.

## 2. 슬러그 이력(R45)

| 슬러그 | 결과 |
|---|---|
| `ntl-v21-h83-q38brehearsal` | 22:30 push, QUEUED 9분 → 지움 |
| `…q38brehearsalb` | 22:39 push(같은 바이트), QUEUED → 지움(S1 승인 다듬기) |
| **`…q38brehearsalc` v1** | 다듬은 metadata. 22:41 push → **곧바로 RUNNING** → 22:56 COMPLETE |
| `ntl-v21-h76-av734q38b`(S1) | 19:27 ~ QUEUED 3h+ → S1 승인으로 지움 |
| **`ntl-v21-h83-av734q38b2` v1** | 다듬은 Av734q38b. 22:41 push → 22:46 COMPLETE |

- expq는 리허설 c를 `failed`로 적었습니다. 사유 "로그에 Traceback"은 report 안에 옮겨 적은 **주 env bnb import 실패 문구**입니다(기대한 값). 커널은 COMPLETE이고, 다른 Traceback은 없습니다(`logs/rehearsal_c/kernel_stdout.txt`).

## 3. 리허설 결과(`logs/rehearsal_c/report.json`, 커널 stdout)

| # | 문턱(결과 전) | 값 | 판정 |
|---|---|---|---|
| ① | rows_scored > 0 ∧ status used | **250**, `used`, reader_rc 0 | PASS |
| ② | 덮개 = rows_scored / 1,000 ≥ 0.10 | **0.250** | PASS |
| ③ | 판독기 env `import bitsandbytes` rc 0 | **rc 0, 0.50.2**. 주 env는 rc 1 `ModuleNotFoundError`(A 셀 9 그대로, 기대값) | PASS |
| ④ | 셀 29 뒤 OUT 행 = 입력 행 ∧ id 순서 ∧ 유일 | **1,000 / 1,000**, same_ids True, unique True | PASS |

- 셀 29 로그:
  - `Q38R plan: 250/1000 rows, elapsed 6.80 h, estimate 200 rows 0.11 h (all 0.12 h), V1 must start by 6.975 h`. 경과 6.80h는 옛 가드라면 건너뛰는 칸이므로, anytime 가드가 GPU에서 처음 지났습니다.
  - `Q38R bnb for the reader: {'wheels': 2, …nlm-offline-wheels/bitsandbytes-0.50.2-py3-none-manylinux_2_24_x86_64.whl, 'pip_rc': 0, 'installed': True}`
  - `== Q38R DONE {"load_s": 172.8, "total_s": 380.0} {"halvings": 0, "deadline_hit": false, "score_s": 164.8, "rows": 250, "scored": 250, "nonfinite": 0, "s_per_row": 0.659…, "mean_tokens": 134.952} ==`
  - `Q38R used: rows 250/250 scored, weight 1.2, changed 0 (share of scored 0.000), q38r agrees with S10 on 0.912, 6.6 min`
  - `Q38R REHEARSAL: scored_rows=250 cover=0.250 bnb_reader_rc=0 bnb_main_rc=1 rows_out=1000/1000 verdict=PASS`
- 단계별 시간:
  - 셀 3 ~ 26: 379.1 s(셀 9 `setup 364 s`: llama `/tmp` 복사 · prefit 풀기 · deberta 복사 포함).
  - S10 대역: 10.8 s.
  - 셀 28 · 29: 394.2 s(q38r 6.57분: load 172.8 s + score 164.8 s, 0.659 s/행).
  - OOM 반감 0, deadline 안 닿음.
  - 장부 값(load 204.5 s, 0.7382 s/행)보다 빨랐습니다.
- 판정 밖 참고:
  - S10 대역(prefit core votes)은 train으로 맞춘 것이라 in-sample입니다. 정확도 0.999라 **q38r이 바꾼 행은 0**입니다. 채점 때의 바뀐 행 수 · 무게 효과는 이 탐침이 재지 않습니다.
  - q38r 250행 정확도 0.912(in-sample).
  - GPU T4 × 2. 남은 디스크: /kaggle/tmp · /tmp 2,497.8 GB, /kaggle/working 19.5 GB.
  - 커밋 꼬리: 셀 30 ~ 40은 짧은 경로로 끝났습니다. variant-proof.json `q38r` = 위 proof(status used, rows_scored 250), rows 3.

## 4. Av734q38b2 커밋(S1용, `logs/variant-proof_av734q38b2_commit.json`)
- expq `v21_h83_av734q38b2` done(22:46):
  - `inputs checked: 37 absent: [] | models missing: []`
  - `Q38R commit check: …ntl-v21-h37-q38r-ds/q38r_reader.py | full sha ok True | shards [2542796928, 3967729339, 3973498949, 3992447326, 4000148996, 98537568, 849400424]`
  - `rows: [245586] (v20 = 245,586)`
  - `TRPRE env check: {'torch': '2.11.0+cu130', 'transformers': '5.20.2', 'gpu': 'Tesla T4'} | match: {'q14v5': True, 'q8v5': True}`
  - variant-proof `q38r: "not run (FAST_COMMIT)"`.
- 제출 요청서: `req/submit_av734q38b2.json`. kernel `blkbeansoymilk/ntl-v21-h83-av734q38b2`, kernel_version 1, `s1_decision: true`. LB 문턱은 H76 그대로입니다(≥ 0.736 채택 · 0.735 v22 · 0.733 ~ 0.734 묶음 · ≤ 0.732 닫음).
- 옛 `req/submit_av734q38b.json`(H76)은 지운 커널을 가리키므로 쓰지 않습니다.

## 판정 입력
`판정 입력: v21-H83 | R88 리허설 PASS ①~④(q38brehearsalc v1: train 1,000행 test 자리 · 셀 9 채점 길 · 경과 6.80h anytime 가드 → q38r rows_scored 250/250 · 덮개 0.250 · 판독기 env bnb 0.50.2 rc 0(주 env rc 1) · 출력 1,000=입력 1,000, load 172.8 s · 0.659 s/행 · OOM 0) | 대역 in-sample이라 changed 0(무게 효과는 안 잼) | QUEUED 원인 ipynb 이미지 핀 → 다듬은 판 Av734q38b2 v1 커밋 COMPLETE(셀 바이트 = Av734q38b, TRPRE match True) → q38b 제출 가능, 12-14 첫 칸 = req/submit_av734q38b2.json | design 3edca8a`

## 삭제함
- 서버:
  - scratchpad `h83dry`(dry-run 가짜 나무, 약 1 MB)는 dry-run이 스스로 지웠습니다.
  - scratchpad `h83c.txt`(커널 stdout, 76 KB)는 `logs/rehearsal_c/`로 옮긴 뒤 지웠습니다.
- Kaggle: QUEUED였던 `ntl-v21-h83-q38brehearsal` · `…q38brehearsalb` · `ntl-v21-h76-av734q38b`(S1 승인)를 지웠습니다.
- 남김: `out/v21/H83/kernel_out_c`(396 K: report · 판독기 npz · variant-proof · 로그), `out/v21/H83/kernel_out_Av734q38b2`(264 K).
- 체크포인트 · 캐시는 만들지 않았습니다.
