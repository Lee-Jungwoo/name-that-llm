# v22-H1 design: Avkir + q38r(R94 단계 하나) 빌드 + R88 리허설 (결과 전, R93)

- 2026-12-14 06:3x KST. T1 v22-H1(task_bd18df7b5947, dispatch ctx_be4fd2ffd0f7). 상위 S1(ctx_e33261833b1a). 근거: `analysis_v22/hypotheses_v22.md` 12-14 결정 나무 · spec_v22 · spec_v21 R88 · R93 · R94.
- **R84**: (a) E × p(LB) ≈ +0.002 × 0.3(S1 카드) ≈ +0.0006. 이 카드는 LB 판을 **결과 전에 지어 두는** R93 카드입니다(낼지는 09:02 Av734q38b2 LB가 정함). (b) 검정력 줄은 해당 없습니다(되느냐를 가르는 리허설).
- **비교 기준(R18)**: v22 = **Avkir**(`blkbeansoymilk/ntl-v21-h41-avkir` v1, ipynb sha `af2b6d0aad7b`, 제출 59807275 **LB 0.737**). 대상 판 = Avkir + q38r 단계 하나(R94).
- **R73 grep**: hypotheses_v21 · v22에서 'Avkir 위 q38r'을 닫은 줄은 없습니다. q38r 줄은 H76 · H83에서 A 위로만 지었고, A 위 첫 LB(Av734q38b2)는 12-14 09:02에 나옵니다.
- **외부 가중치**: 새것 없음. Avkir 입력 35개 그대로 + 우리 `blkbeansoymilk/ntl-v21-h37-q38r-ds`(H37 · H76 · H83에서 쓴 판 그대로: `q38r_reader.py`, q38r__full.pt = siddhantrajhans Apache-2.0 sha `ec82e95e…`). 베이스 `qwen38-27b-nf4`(= greghavens/Qwen3.8-27B-bnb-4bit rev `26157380225e`, Apache-2.0)와 bitsandbytes 0.50.2 wheel은 Avkir에 이미 붙은 `lightningv08/ntl-olmo2-native24-final-inference-assets` 안(`name-that-llm-artifacts/qwen38-27b-nf4`, `…/qwen38-offline-linux/`)에 있습니다. 입력 35 → 36.
- **승인**: Kaggle GPU ≤ 1.5h(리허설 하나 ≤ 1h), 서버 CPU ≤ 1h, 제출 0. Avkirq38 커밋 push · 제출은 S1(q38b2 LB ≥ 0.736일 때만).

## 0. 자리: ATLAS 뒤, 셀 88(Kaggle이 읽는 파일 점검) 앞 — 브리프의 '마지막 융합 앞'에서 한 칸 뒤로

- 브리프는 '마지막 융합(ATLAS 결투) 앞, 다른 단계 덮개를 줄이지 않는 자리'를 요구했습니다. 코드를 읽으니 **ATLAS 앞에 두면 ATLAS 덮개를 시간이 아니라 행으로 줄입니다.**
  - `atlas_rules.request`는 `a == current`(결정 로짓 1위 = 지금 OUT 라벨)인 행만 줄에 넣습니다. Kimi(`kimi_plan.candidates`)도 같은 규칙입니다.
  - q38r이 OUT 라벨을 바꾼 행은 그래서 ATLAS 줄에서 빠집니다. q38r은 확신 낮은 25 %를 읽고, ATLAS는 1·2위 차 < 1.75 행을 읽습니다. 둘이 크게 겹칩니다(추정).
  - 시간으로 막아도(q38r을 9h − 600 − 1,800 s = 8.333h에 끊기) 이 행 줄음은 남습니다.
- **ATLAS 뒤**에 두면:
  - S10 · V1 · 형제 · Kimi · CLM · ATLAS가 모두 q38r보다 먼저 끝납니다. 그들의 가드는 q38r 시간을 보지 않고, 줄(행)도 q38r의 영향을 받지 않습니다. **다른 단계 덮개 변화 = 0(구조로)**.
  - q38r 창은 ATLAS 끝 → 9h − 600 s(= ATLAS 자신의 FINAL_RESERVE, 저자가 '노트북 끝에 10분'으로 남긴 값)입니다. Kimi가 닫힌 칸(우리 노드 S10 6.70h)에서는 Kimi 예약 시간과 끝 여유가 이 창이 됩니다.
  - 브리프의 '마지막 융합'을 'OUT에 쓰는 마지막 단계'로 읽으면, 이 자리는 그 단계(셀 88 점검) 바로 앞입니다. 결과 전에 바꾼 것이고, 보고에 적습니다.
- Kimi가 열리는 칸(S10 ≤ 6.48h)에서는 Kimi가 먼저 돌고, q38r은 남은 시간만 씁니다(anytime). Kimi 덮개는 줄지 않습니다.

## 1. 바꾸는 것: 새 셀 셋, Avkir 셀 92개는 바이트 그대로(R94 단계 하나)

| 새 셀 | 자리 | 무엇 |
|---|---|---|
| **Q0** | 셀 2 뒤 | 커밋(FAST_COMMIT)에서만: `q38r_reader.locate()` · q38r__full.pt sha · 샤드 일곱 크기 · bnb wheel ≥ 1 확인(A 셀 3의 q38r 점검 그대로 + wheel 수). 실패면 커밋이 멈춤(채점 전에 압니다) |
| **Q1** | 셀 86(ATLAS) 뒤 | q38r 단계(아래). 실패 · 시간 부족이면 OUT 바이트 그대로 |
| **Q2** | 셀 88 뒤 | `variant-proof.json`(rows · sha256 · `q38r` = Q38R_PROOF, 커밋이면 `not run (FAST_COMMIT)`) |

- `kernel-metadata.json`: Avkir 그대로 + dataset_sources에 `blkbeansoymilk/ntl-v21-h37-q38r-ds`. ipynb metadata(5열쇠 다듬은 꼴)는 Avkir 그대로입니다.

### Q1 = Av734q38b2 셀 29의 q38r을 Avkir 흐름에 맞춤
- **그대로 옮긴 것**(H76 · H83): Q38R_SHARE 0.25 · W 1.2 · R54(바뀐 몫 > CMAX 0.618이면 w/2 한 번) · anytime 가드(200행이 들어가면 돎; LOAD_S 204.5 · S_ROW 0.7382) · 판독기 env bnb(`q38b_common.BNB_SNIPPET_P75B` 바이트, `--target /kaggle/temp/q38r_bnb`, 판독기 env만 PYTHONPATH) · 판독기 명령(`--rows --out --deadline-epoch --eos 248046`) · `Q38R_PROOF`.
- **Avkir에 맞춘 것**(R52: 그 단계 자리의 데이터 고르기 규칙을 옮김):
  - 기준 로짓 D = `kimi_plan.decision_scores(refined_lp, base_lp, labels, _post 또는 None)` — Kimi · ATLAS가 쓰는 '타이포 점검 직전 결정 점수'와 같은 값입니다. A는 S10 FINAL_LOGITS였습니다.
  - 고를 수 있는 행 = `~locked ∧ (지금 OUT 라벨 = D 1위) ∧ D 1위가 GLM 아님`. Kimi 후보 규칙과 같은 꼴입니다: 앞 단계(형제 · 활자 · V1 GLM · Kimi · CLM · ATLAS)가 고친 행과 V1이 가진 GLM 행은 건드리지 않습니다.
  - 그중 D 1·2위 차가 작은 순서로 ⌈0.25 × 전체 행⌉(4,053행이면 1,014)을 읽습니다.
  - 섞기: N = D + w × q38r 로그확률(scored 행). 새 라벨이 GLM이거나 `kimi_plan.can_write`(활자 규칙)를 어기면 그 행은 바꾸지 않습니다(막은 수는 기록).
  - 쓰기: Avkir 꼴(임시 파일 → `validate_submission` → `os.replace`).
- **시간**: `Q38R_STOP_H` = 9h − 600 s = 8.833h. 판독기 deadline = STOP − 120 s, subprocess는 STOP에서 죽입니다(A는 deadline + 600 s였음; 여기서는 노트북 끝을 지키려고 줄임).

## 2. 시간 장부(R43, 결과 전): `h1_ledger.py`(H84 장부 함수 + q38r 칸), `logs/ledger_h1_pre.log`

H84 리허설 실측(V1 · 형제 · CLM · ATLAS)으로 채점 4,053행을 셉니다. q38r 칸은 가드 값(204.5 s, 0.7382 s/행) · H83 실측(172.8 s, 0.659 s/행) 두 속도입니다.

| S10(h) | V1 끝(h) · 행 | Kimi 문 | ATLAS 시작(h) · 예산 s · 덮개 | ATLAS 끝 = q38r 시작(h) | q38r 행(덮개) 가드 값 | H83 속도 | q38r 끝(h) | 9h까지 남음 s |
|---|---|---|---|---|---|---|---|---|
| 5.5 | 6.676 · 1,350 | 열림 | 7.852 · 1,800 · 0.098 | 7.913 | 1,014(1.00) | 1,014(1.00) | 8.182 | 2,945 |
| 6.0 | 7.176 · 1,350 | 열림 | 8.352 · 1,731 · 0.098 | 8.413 | 1,014(1.00) | 1,014(1.00) | 8.682 | 1,145 |
| 6.16 | 7.336 · 1,350 | 열림 | 8.512 · 1,155 · 0.098 | 8.573 | 829(0.82) | 977(0.96) | 8.804 | 706 |
| 6.5 | 7.676 · 1,350 | 닫힘 | 7.741 · 1,800 · 0.098 | 7.802 | 1,014(1.00) | 1,014(1.00) | 8.071 | 3,344 |
| **6.7** | **7.876 · 1,350** | **닫힘** | **7.941 · 1,800 · 0.098** | **8.002** | **1,014(1.00)** | 1,014(1.00) | **8.271** | **2,624** |
| 7.0 | 8.097 · 1,224 | 닫힘 | 8.162 · 1,800 · 0.098 | 8.222 | 1,014(1.00) | 1,014(1.00) | 8.491 | 1,832 |
| 7.5 | 8.124 · 476 | 닫힘 | 8.189 · 1,800 · 0.098 | 8.250 | 1,014(1.00) | 1,014(1.00) | 8.519 | 1,732 |

- **V1 덮개(R43)**: 33.3 %(1,350행 @6.70h). q38r이 V1 뒤라 그대로입니다. 20 % 아래로 가는 칸이 없습니다(S10 ≥ 7.25h의 V1 줄음은 Avkir 자체 값이고 q38r과 무관).
- **다른 단계 덮개 변화 = 0**: 왼쪽 일곱 열은 H84 장부(`L.ledger`)와 숫자 하나까지 같습니다(로그 마지막 줄).
- q38r 덮개는 우리 S10 추정 6.70h에서 1.00(1,014행 = 시험 25 %)이고, 끝은 8.27h(9h까지 44분)입니다. 덮개가 1 아래로 가는 칸은 Kimi가 열려 늦게 끝나는 6.16h 근처뿐입니다.
- 위의 1,014행은 '고를 수 있는 행 ≥ 1,014'를 가정합니다. 리허설이 고를 수 있는 행 몫을 재서, 장부를 다시 셉니다(결과 줄).

## 3. 빌드(`make_h1.py`)

1. **Avkirq38**(`kernel_Avkirq38`, 슬러그 `ntl-v22-h1-avkirq38`):
   - 바탕 sha `af2b6d0aad7b` 확인 → Q0 · Q1 · Q2 끼움 → compile.
   - 바탕 셀 92개 바이트 · 순서 같음, metadata 같음, 입력 = Avkir 35 + q38r-ds.
   - Q1의 bnb 줄 = `BNB_SNIPPET_P75B` 바이트 확인.
2. **리허설**(`kernel_rehearsal`, 슬러그 `ntl-v22-h1-avkirq38rehearsal`) = **Avkirq38 + H84의 R 셀**(H84 꼴):
   - Avkirq38 셀 95개는 바이트 그대로입니다(Q0 · Q1 · Q2 포함 = 채점에서 도는 바이트).
   - R0 ~ R6은 H84 바이트 그대로입니다(설계 해시 문자열만 다름).
   - R7을 둘로 나눕니다:
     - **R7a**(셀 86 뒤, Q1 앞): ATLAS 숫자 · 채점 장부 → **시계 = 채점 ATLAS 끝 추정**(S10 6.70h면 8.00h). 실제 시간 가드: 리허설 70분 넘으면 q38r 건너뜀(기록).
     - **R7b**(Q1 뒤): q38r 숫자, 채점 q38r 추정(`h1_ledger.q38r_full`, 고를 수 있는 행 몫 실측) → 문턱 · report.json · 마지막 줄 → 커밋 상태로 되돌림(H84 R7 꼬리 그대로).
   - bnb import: 주 env와 판독기 env(`_qenv`) 각각 rc · 판(H83 꼴).
   - **스위치**(H83 꼴): `H84_REHEARSAL_N = 600`. 0이거나 rerun env면 새 R 셀은 무동작이고 노트북은 Avkirq38입니다.
   - 행 · 대역은 H84와 같습니다(대리 B 600행, rng 0; S10_PROJ 6.70h). V1 · ATLAS 행을 H84 값과 바로 견줄 수 있습니다.
3. **R80 CPU 점검**(`dryrun_h1.py`, H84 dry-run 꼴, 가짜 /kaggle 나무). 진짜 바이트는 셀 2 · Q0 · R0 ~ R7b · Q1 · 64 · 71 · 86 · 88 · Q2이고, 가짜는 판독기(`import bitsandbytes`를 요구) · bnb wheel · q38r-ds · 샤드입니다. 길은 여섯입니다:
   - A 정상: q38r used, proof · variant-proof.
   - B 판독기 crash: SKIPPED, OUT 바이트 그대로.
   - C 시간 부족(시계 8.80h): 가드 SKIPPED.
   - D 스위치 0: Avkirq38 커밋 = Q0 통과, Q2 `not run (FAST_COMMIT)`.
   - E rerun env: 무동작.
   - F R54: 가짜 판독기가 모두 뒤집음 → w 0.6.
   - 점검: 조용한 pip 실패를 grep합니다(`pip_rc` ≠ 0 · `installed False` · `ResolutionImpossible` · `ERROR:`). 판독기 env에서 bnb import rc 0, 주 env는 rc ≠ 0을 기대합니다.
   - `expq.validate` 0.

## 4. 리허설 문턱(결과 전, R88 · 브리프)

| # | 조건 | 근거 |
|---|---|---|
| ① | `Q38R_PROOF.status = used` ∧ `rows_scored` > 0 ∧ 판독기 env `import bitsandbytes` rc 0 | R88 · H83 ③ |
| ② | V1 report `applied` ∧ INT4 행 ≥ **240** ∧ Flash 행 ≥ **240** | H84 값 |
| ③ | ATLAS `applied` ∧ read ≥ **59** | H84 값 |
| ④ | Q1 뒤 OUT 행 = 입력 600 ∧ id 순서 같음 ∧ 유일(그리고 커밋 꼬리 셀 88 · Q2 통과) | 브리프 |

- **PASS(넷 다)** → Avkirq38 FAST_COMMIT 요청서 · 제출 요청서(새 슬러그)를 만들고 S1에 보냅니다. push(커밋) · 제출은 S1이 하고, q38b2 LB ≥ 0.736일 때만입니다.
- **FAIL** → 원인 한 줄(어느 문턱, 로그 원문)과 고칠 수 있는지를 적습니다. 문턱은 결과 뒤 바꾸지 않습니다(R55: 코드 일치 고침만). ②·③은 q38r보다 앞 단계라 q38r이 바꿀 수 없습니다. 이것이 FAIL이면 V1 · ATLAS 재현 문제(GPU 비결정성 등)로 적고, 그대로 FAIL입니다.
- 판정 밖 참고:
  - 리허설 행은 train(in-sample)이라 q38r · V1 · ATLAS가 바꾼 행 수는 해석하지 않습니다.
  - 고를 수 있는 행 몫 · 막은 수(GLM · 활자) · R54 발동 여부 · 단계별 시간 · 디스크 · GPU 이름을 적습니다.

## 5. 낸 뒤 LB 문턱(결과 전, spec_v22)
- **≥ 0.739**: 채택(v23).
- **0.738**: v23 후보 → 두 번째 읽기 평균 > 0.737이면 v23.
- **0.736 ~ 0.737**: 묶음(잡음 0.002 안).
- **≤ 0.735**: 닫음. 그때 A 위 q38b2 결과와 함께 'q38r은 큰 판독기 위에서 겹친다'로 적습니다.

## 6. 실행 · 시간
- 서버 CPU: make · dry-run 약 10분(1코어, 직접).
- Kaggle GPU: 리허설 H84 실측 40.7분 + q38r(bnb · 스테이징 · 올리기 약 3분 + 150행 × 0.66 s 약 2분) ≈ **0.75 ~ 0.85h(추정)**, expq timeout 1.2h. R45: QUEUED 10분(우리 다른 커널 RUNNING이면 5분)이면 같은 바이트로 새 슬러그.
- Avkirq38 FAST_COMMIT(S1 push)은 약 0.1h입니다. 합해서 ≤ 1.5h 승인 안입니다.

## 7. 삭제 계획
- dry-run 가짜 나무(scratchpad)는 점검 뒤 지웁니다. 커널 출력(report · variant-proof · 판독기 npz)은 근거로 남깁니다. 체크포인트 · 캐시는 없습니다.
