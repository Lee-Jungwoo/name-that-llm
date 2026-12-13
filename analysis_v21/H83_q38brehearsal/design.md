# v21-H83 design: Av734q38b R88 채점 환경 덮개 탐침(리허설) (결과 전)

- **R84**: (a) 이 카드는 LB 판이 아니라 Av734q38b(H76, E × p ≈ +0.0018) 제출의 R88 관문입니다. PASS면 곧바로 q38b를 12-14 첫 칸에 낼 수 있습니다. (b) 검정력 줄은 해당 없습니다(되느냐/안 되느냐를 가르는 탐침).
- 2026-12-13 22:3x KST. T1 v21-H83(task_296d7f5a50c7, dispatch ctx_d7dae7dfc1aa). 상위 S1. 근거: S8 32회 `out/orchestration/reflection_20261213-2220.md` ② · spec_v21 덧붙임 6 **R88**.
- 비교 기준(R18): v21 = Av734p20(LB 0.734). 대상 판: **Av734q38b**(`ntl-v21-h76-av734q38b` v1, ipynb sha `368917966b03`, 커밋 19:27 ~ 지금 QUEUED).
- 외부 가중치: 새것 없음. Av734q38b의 입력 49개 그대로(q38r__full.pt siddhantrajhans Apache-2.0 sha `ec82e95e…`, 베이스 lightningv08 `qwen38-27b-nf4` = greghavens/Qwen3.8-27B-bnb-4bit rev `26157380225e` Apache-2.0, bnb 0.50.2 wheel 두 벌).
- 승인: Kaggle GPU ≤ 1h(이 탐침 push 하나 T4×2 ≤ 0.8h), 서버 CPU ≤ 0.5h, 제출 0.

## 0. 왜 필요한가
- Av734q38b의 커밋은 FAST_COMMIT 짧은 경로입니다. 셀 9(바퀴 줄 · 준비) · 셀 29(q38r)가 돌지 않습니다. 그래서 커밋 로그는 R88 증거가 아닙니다.
- H76 P75는 판독기 명령만 따로 돌린 탐침입니다. 셀 9 준비(llama 16 GB `/tmp` 복사, prefit 풀기, deberta 복사) 뒤 디스크 · 셀 29의 가드 · 바퀴 조각 · 섞기 · `Q38R_PROOF`를 **노트북 안에서 한 줄로** 지난 적은 없습니다.

## 1. 리허설 판 `ntl-v21-h83-q38brehearsal`(제출 안 함)
- 바탕: `analysis_v21/H76_q38b/kernel_Av734q38b/ntl-v21-h76-av734q38b.ipynb`(sha `368917966b03…`). 입력 49 · `kernel-metadata.json` · ipynb `metadata`는 그대로이고, id · title · code_file만 새 슬러그입니다.
- **스위치 하나**: 새 셀 R0의 `Q38R_REHEARSAL_N = 1000`. 0이면 새 셀 넷은 아무것도 하지 않고, 노트북은 Av734q38b와 같게 돕니다(CPU 점검으로 확인).
- 바꾸는 것(나머지 셀은 바이트 그대로):

| 자리 | 무엇 | 채점 때와 같은가 |
|---|---|---|
| R0(셀 2 뒤, 새 셀) | 리허설이면(커밋 런 · N > 0) `FAST_COMMIT = False`. 셀 5 ~ 9가 채점 길을 탑니다 | 셀 3(커밋 전용 점검)은 건너뜀 = 채점과 같음 |
| 셀 9 한 줄 | `V1_REHEARSAL_N = 0` → `V1_REHEARSAL_N = globals().get('Q38R_REHEARSAL_N', 0)` | **A 자신의 V1_REHEARSAL 길**: test.csv 자리에 `train.sample(1000, random_state=0)[['id','text']]`, 나머지 파일은 symlink. 바퀴 줄(모든 wheel 한 번에 pip) · llama 복사 · prefit · deberta 복사 · 입력 assert 모두 채점 길 그대로 |
| R1(셀 27 앞, 새 셀) | 리허설이면 `FAST_COMMIT = True` → 셀 27(S10 infer.py, 4,053행에 약 6.5h)을 건너뜀 | **다름**(예산 0.8h). S10 대신 R2 |
| R2(셀 27 뒤, 새 셀) | S10 대역: 셀 9가 푼 A 자신의 prefit core votes(`ntl660_readout.core_votes`: svc4 · tfidf · distort, CPU)를 더한 18열 로짓을 `FINAL_LOGITS`(ids · labels · logits)와 `OUT`(argmax)에 씀. 실패하면 고정 seed 난수 로짓(기록에 표시). 그다음 `FAST_COMMIT = False`, **`NB_T0 = 지금 − 6.80h`** | 셀 29가 보는 파일 꼴 · 경과 시각만 맞춤 |
| 셀 28 · 셀 29 | **바이트 그대로**(셀 28 assert, 셀 29 = 25 % 고르기 · anytime 가드 · 바퀴 조각 · 판독기 env · deadline · R54 · `Q38R_PROOF`) | 같음 |
| R3(셀 29 뒤, 새 셀) | 리허설 기록(`/kaggle/working/q38r_rehearsal/report.json`) → 그다음 커밋 상태로 되돌림(DATA 진짜, `NTL_REHEARSAL_DATA` 지움, `FAST_COMMIT = True`, 셀 2처럼 진짜 test 3행 OUT). 셀 30 ~ 40은 보통 커밋 짧은 경로이고, 셀 40의 variant-proof.json `q38r` 열쇠에 **리허설 Q38R_PROOF**가 들어갑니다 | — |

- **경과 6.80h를 고른 이유**: H76 장부의 나쁜 쪽 S10 끝입니다. 옛 가드(6.596h)는 건너뛰고 새 anytime 가드(≤ 6.867h)는 도는 칸이라, H76이 바꾼 가드를 GPU에서 처음 지납니다. 판독기 deadline = NB_T0 + 6.975h − 120 s → 셀 29 시작 뒤 약 510 s입니다. 250행(1,000 × 25 %)은 실측(올리기 152 ~ 170 s + 0.63 ~ 0.74 s/행 ≈ 310 ~ 355 s)으로 다 들어갈 것(추정)입니다. 늦으면 짧은 글부터 부분 덮개가 됩니다(그것도 채점 길).
- R3이 적는 것:
  - `Q38R_PROOF` 전부(status · rows_selected · rows_scored · reader_rc · reader_load_s · reader_score{s_per_row, halvings, deadline_hit} · elapsed_h · est · weight · changed · minutes).
  - **bnb import 결과**: `python -c "import bitsandbytes"`를 (i) 주 프로세스 env(A 바퀴 줄 뒤, 기대 실패) (ii) 셀 29의 판독기 env `_qenv`로 각각 돌린 rc · 판 · 오류 끝.
  - 출력 행 수: 셀 29 뒤 `OUT` 행 수 · id 순서 = 리허설 test.csv(1,000행).
  - 단계별 시간: R0 → R1(셀 3 ~ 26, 셀 9 준비 포함), R1 → R2(S10 대역), R2 → R3(셀 28 · 29), 판독기 load_s · s/행.
  - 참고(판정 밖): scored 행의 q38r argmax 정확도(train 라벨; q38r은 train으로 학습했으니 in-sample), 대역 로짓 정확도, GPU 이름, `/kaggle/tmp` · `/tmp` 남은 디스크.
  - 판독기 출력 npz 사본(250 × 18).
  - 마지막 줄 `Q38R REHEARSAL: scored_rows=… cover=… bnb_reader=… rows_out=…/… verdict=PASS|FAIL`, 그 뒤 `== H83 REHEARSAL REPORT ==`.

## 2. 문턱(결과 전)

| # | 조건 | 근거 |
|---|---|---|
| ① | `Q38R_PROOF.rows_scored` > 0 ∧ status = `used` | R88 |
| ② | 덮개 = rows_scored / 리허설 행(1,000) ≥ **0.10** | S1 스펙 |
| ③ | 판독기 env `import bitsandbytes` rc 0 | H37 원인 줄 |
| ④ | 셀 29 뒤 OUT 행 = 입력 행(1,000) ∧ id 순서 같음 ∧ 유일 | S1 스펙 |

- **PASS(넷 다)** → S1에 status "q38b 제출 가능"(12-14 첫 칸).
- **FAIL** → 원인 한 줄(어느 문턱, 로그 원문) + 고칠 수 있는지(CPU로 고치고 남은 GPU 승인 안에서 한 번 더 리허설이 되는지). 문턱은 결과 뒤 바꾸지 않습니다(R55: 코드 일치 고침만).
- 판정 밖 참고: 커널 전체가 Kaggle 쪽에서 ERROR로 끝나도 R3 기록이 있으면 그것으로 판정합니다. R3 기록이 없으면(셀 9 등에서 죽음) FAIL이고, 원인 셀을 로그로 적습니다.

## 3. 실행 · 시간
- `make_h83.py`: 바탕 sha 확인 → 셀 9 한 줄 · 새 셀 넷 → compile → **N = 0이면 새 셀이 아무것도 안 함**(정적 + 실행) → kernel 폴더 · `req/rehearsal.json`(expq kaggle_kernel, requester 이 T1, timeout 1.0h) → `expq.validate` 0.
- **R80 CPU dry-run** `dryrun_h83.py`(1코어 약 3분, 직접): 가짜 /kaggle 나무(진짜 train.csv, 3행 test, 가짜 style 파일, 가짜 bnb wheel 두 벌, `import bitsandbytes`를 요구하는 가짜 판독기). 노트북 셀을 차례로 실행합니다: 셀 2 → R0 → 셀 9의 리허설 머리(진짜 바이트, DATA · FAST_COMMIT 줄) → 셀 16(진짜 ntl660_readout 쓰기, core_votes는 가짜 prefit이 없으니 대역 실패 → 난수 길, 그리고 stub 성공 길 둘) → R1 → 셀 27 → R2 → 셀 28 → 셀 29 → R3 → 셀 38 · 39 · 40(커밋 꼬리). 기대: report.json의 ①~④ PASS, variant-proof.json `q38r.status = used`, 셀 40 assert 통과(진짜 test 3행). 음의 길: 판독기 crash → report FAIL(① 깨짐) 이고 셀 30 ~ 40은 그대로 끝남.
- Kaggle GPU: 셀 9 준비 약 5 ~ 12분(추정) + 대역 약 1 ~ 2분 + q38r 약 6 ~ 9분 + 커밋 꼬리(셀 39 LinearSVC 약 1분) ≈ **0.3 ~ 0.45h**, 상한 0.8h(expq timeout 1.0h는 QUEUED 포함). R45: QUEUED 10분(우리 다른 커널 RUNNING이면 5분)이면 같은 바이트 새 슬러그.
- 주의: Av734q38b 커밋이 19:27부터 QUEUED입니다. QUEUED도 2세션 한도에 듭니다(이 탐침이 두 번째 자리).
- 서버 CPU: make · dry-run 약 10분.

## 4. 삭제 계획
- dry-run 가짜 나무(scratchpad)는 점검 뒤 지움. 커널 출력(report · variant-proof · 판독기 npz)은 근거로 남김. 체크포인트 · 캐시 없음.
