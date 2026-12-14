# v22-H6 design: Avkir + Kimi L69 조기 종료 문(R94 단계 하나 · R94″ 자격) 빌드 + R88 리허설 (결과 전)

- 2026-12-14 19:3x KST. T1 v22-H6(task_1691310c2700, dispatch ctx_07bf06fda898). 상위 S1(ctx_e33261833b1a).
- 근거: v22-H5 `result.md`(⑥ L69 2,033 s ± 30 @137,828 위치, ⑦ L69 ΔAUC +0.037), v21-H84(우리 노드 장부, Kimi 남음 2,242 s @S10 6.70h), v22-H1(두 번째 노드: V1 Flash ×1.47, Kimi 남음 664 s), v21-H87(미리 계산으로는 문이 안 열림).
- **R84 / R96′**: E = 공개 보드 실측 Kimi L69 +0.0111 × 0.5 × p. p는 아래 2장에서 셉니다. 우리 셈으로 p ≈ 0.25, 그래서 **E ≈ +0.0014**입니다. S1 카드 값(p 0.3)은 +0.0017입니다.
- **비교 기준(R18)**: v22 = **Avkir**(`blkbeansoymilk/ntl-v21-h41-avkir` v1, ipynb sha `af2b6d0aad7b`, 제출 59807275, **LB 0.737**). 대상 판 = Avkir + 'Kimi L69 문'(단계 하나, R94).
- **R73 grep**: v21-H87은 '미리 계산 몫으로 시간을 벌어 Kimi 문 열기'를 닫았습니다(관문 0.181h < 0.25h). 이 카드는 그 길이 아닙니다. 시간을 벌지 않고 **문 상수를 실측으로 낮춥니다**. hypotheses_v21 · v22에 '문 상수 낮추기'를 닫은 줄은 없습니다.
- **R94″ 자격(외부 실측)**: Kaggle 토론 767293(12-12)에서 Kimi 보드 +0.007, L69 probe CV +0.0111, 합 +0.0141입니다. 출처는 agy W1 `out/orchestration/research/R2_papers_agy_20261214-1751.md` E2 · W1-P0-2 줄입니다. +0.0111 ≥ +0.004이므로 (b) 자격을 채웁니다.
- **외부 가중치**: 새로 붙이는 것은 없습니다. 입력 35개는 Avkir 그대로이고, 커널 metadata · ipynb metadata도 같습니다.
  - Kimi 모델: `andy2709/kimi-k3-int3-t4`(Kimi K3 License, 8 parts, manifest sha는 `kimi_plan.PART_HASHES`). Avkir에 이미 붙어 있습니다.
  - L69 probe: `siddhantrajhans/name-that-llm-pipeline-weights` `kprobe_d9_69_c01.npz`(Apache-2.0, sha256 `f132c238…0165`).
  - 융합 식: Avkir `kimi_plan.update`(PROBE_WEIGHT 0.10, 원래 1·2위 안에서만 투표).
  - probe 가중치와 융합 식은 바꾸지 않습니다.
- **승인**: Kaggle GPU ≤ 1.5h(리허설 하나), 서버 CPU ≤ 1h, 제출 0. Avkirkimi69 커밋 push와 제출은 S1이 합니다.

## 0. 바꾸는 것: 셀 71(Kimi 문 셀) 하나. Avkir 셀 91개는 바이트 그대로(R94 단계 하나)

Avkir 셀 71(`run_kimi` 부르는 셀)에 두 줄과 주석만 더합니다. 부르기 앞에 `kimi_plan.PROBE_SECONDS`를 3,000 → **2,180 s**로 바꿉니다.

```python
        import kimi_plan as _k69
        _k69.PROBE_SECONDS = KIMI_L69_DOOR_S = 2_180
```

- `kimi_apply.run`은 `plan.PROBE_SECONDS`를 부를 때 읽습니다(`import kimi_plan as plan`, 노트북 프로세스의 같은 모듈). 그래서 이 두 줄이 문 하나만 바꿉니다.
- 저자 경로는 그대로입니다:
  - 남은 시간 = 9h − 1,800 s − 경과입니다. 이 값이 worker 예산이자 죽이는 기한(`stop = start + min(5,000, 남음)`)입니다.
  - full 문 4,000 s(probe + 우도 대조)는 그대로입니다.
  - 큐 규칙(`candidates`, ≥ 24행), 위치 상한 104,000(`KIMI_POSITIONS`), probe 가중치 0.10, 바꿈 상한(읽은 행 25 % · 시험 8 %), GLM · 활자 잠금도 그대로입니다.
- **2,180 ≤ 남음 < 4,000이면 worker가 층 69에서 멈춥니다**(`layers = PROBE_LAYER + 1`, probe만). 이것이 '조기 종료 · probe만' 길입니다. 남음 ≥ 4,000이면 저자의 full 길이 그대로 돕니다.
- **실패해도 Avkir 그대로**: 남음 < 2,180이면 지금처럼 `Insufficient time for Kimi`로 건너뜁니다. worker가 기한을 넘기면 `subprocess.run(timeout)`이 죽입니다. 확인이 실패해도 마찬가지로 OUT은 바이트 그대로입니다(저자 코드).
- **CLM · ATLAS 보호(구조)**: Kimi는 9h − 1,800 s를 넘지 못합니다. 그래서 Kimi가 기한까지 다 써도 CLM 시작 시 남음은 1,500 s ≥ 1,200 → 돎이고, ATLAS 예산은 약 969 s ≥ 780 → 완주(필요 약 219 s)입니다(H84 장부 함수, 추정).
- **덮개 변화(구조, 저자 설계)**:
  - V1 · 형제 칸은 Kimi보다 먼저 돌므로 변화 0입니다.
  - CLM · ATLAS는 시간으로는 줄지 않습니다(위 보호). 행으로는 저자 V27 설계대로 바뀝니다. Kimi가 바꾼 행은 ATLAS 줄(`a == current`)에서 빠지고, Kimi applied면 kimi-k3 짝은 ATLAS가 건너뜁니다(`keep_kimi`).
  - 이것은 공개 V27이 Kimi를 켠 채 낸 구조 그대로입니다. 리허설 문턱 ③에 반영합니다(5장).

## 1. 문 상수 2,180 s(결과 전)

- 2,180 = **2,033**(v22-H5 ⑥, L69 조기 종료 @137,828 위치) + **30**(H5 ±) + **120**(Avkir worker의 층 루프 밖 몫, 추정).
  - 120 s 몫: torch import, `verify_inputs`(manifest 8 · 산출물 3 sha), 큐 토큰화, `torch.compile` 첫 점검입니다. H5 노트북은 siddhant 판독기라서 이 몫의 20 s만 쟀습니다.
- 2,033 s를 잰 137,828 위치는 이 worker의 상한(104,000 − 513 = **103,487**)보다 큽니다. 그래서 상한까지 채운 큐에도 약 330 s 여유가 있습니다(H5 기울기 0.00962 s/위치, 추정).
- 기울기 0.00962 s/위치 = H5 full 두 점 맞춤 0.0135 × L69 몫 2,033 / 2,852입니다.
- 브리프의 '2,033 s + 여유'를 따른 값입니다. 문을 더 낮추면 열리는 S10 폭은 넓어집니다(예: 1,900이면 H84 노드에서 S10 ≤ 6.79h). 그러나 결과 전 근거(H5 한 점)로는 정하지 않습니다. 리허설의 T_reh로 다시 셀 수 있게 2장 장부에 남깁니다.

## 2. 시간 장부(R43, 결과 전): `h6_ledger.py` → `logs/ledger_h6_pre.log`

- 채점 Kimi 큐 위치는 두 값으로 셉니다:
  - scaled: H84 리허설 큐 50행 / 600 × 4,053 × 148.8 토큰/행 = **50,271**.
  - cap: worker 상한 **103,487**.
- Kimi L69 시간(H5 모형) = 2,033 + 120 + 0.00962 × (P − 137,828)입니다. scaled 1,311 s, cap **1,823 s**입니다.
- V1 · CLM · ATLAS는 H84 함수와 노드 실측입니다.

| 노드 | S10(h) | V1 끝(h) · 행 | Kimi 남음 s | Kimi(scaled · cap) | ATLAS 예산 · 덮개(scaled / cap) | 끝(h) scaled / cap |
|---|---|---|---|---|---|---|
| H84(Flash 1,096 s) | 6.5 | 7.676 · 1,350 | 2,962 | L69 applied 1,311 · 1,823 | 1,800 · 0.098 / 1,800 · 0.098 | 8.166 / 8.309 |
| H84 | 6.6 | 7.776 · 1,350 | 2,602 | L69 applied | 1,800 / 1,748 · 0.098 | 8.266 / 8.409 |
| **H84** | **6.7** | **7.876 · 1,350** | **2,242** | **L69 applied(여유 931 / 419 s)** | 1,800 / 1,388 · 0.098 | **8.366 / 8.509** |
| H84 | 6.72 | 7.896 · 1,350 | 2,170 | **닫힘** | 1,800 · 0.098 | 8.022 |
| H1(Flash 1,614 s) | 6.25 | 7.865 · 1,350 | 2,284 | L69 applied | 1,800 / 1,430 · 0.098 | 8.35 / 8.492 |
| **H1** | **6.7** | 8.315 · 1,350 | **664** | **닫힘** | 1,633 · 0.098 | 8.435 |

- **문이 열리는 S10**: H84 노드 ≤ **6.717h**, H1 노드 ≤ **6.279h**입니다. H84 노드에서 S10 ≤ 약 6.2h(남음 ≥ 4,000)이면 저자 full 길입니다.
- **다른 단계 덮개(시간)**: 모든 칸에서 V1 1,350행(33.3 %, R43 ≥ 20 %), CLM 돎, ATLAS applied 9.8 %로 Kimi를 켜지 않은 H84 장부와 같습니다. 끝 시각은 모두 < 8.9h(최대 8.51h)입니다.
- **p(결과 전 추정)**:
  - 문 열림은 우리 S10 추정 6.70h(재지 않은 값)와 노드에 달렸습니다.
    - H84꼴 빠른 노드(두 리허설 중 하나)에서 S10 ≤ 6.717h일 확률은 약 0.5입니다.
    - H1꼴 느린 노드에서는 S10 ≤ 6.28h가 필요해서 약 0.1입니다.
    - 그래서 p(열림) ≈ 0.5 × 0.5 + 0.5 × 0.1 = 0.30입니다.
  - 열렸을 때 기한 안에 끝날 확률은 약 0.85(cap 여유 419 s)입니다.
  - **p ≈ 0.25 → E ≈ 0.0111 × 0.5 × 0.25 = +0.0014**(추정).
  - 열리지 않는 칸에서는 판이 Avkir와 바이트 같은 출력입니다(LB 0.737 기대). 그러니 아래로 갈 위험은 Kimi가 돈 칸의 바꿈만입니다(저자 바꿈 상한 8 %).

## 3. 빌드(`make_h6.py`)

1. **Avkirkimi69**(`kernel_Avkirkimi69`, 슬러그 `ntl-v22-h6-avkirkimi69`):
   - 바탕 sha `af2b6d0aad7b`를 확인하고 셀 71 하나만 바꿉니다(원래 바이트에 위 두 줄 · 주석 삽입). compile을 확인합니다.
   - 셀 92개 순서는 같고 91개는 바이트가 같습니다. 셀 71 diff는 더한 줄만입니다(원래 줄 모두 남음).
   - 입력 35, kernel-metadata(슬러그 · 제목 · code_file만 다름), ipynb metadata(Avkir 5열쇠 다듬은 꼴)는 그대로입니다.
2. **리허설**(`kernel_rehearsal`, 슬러그 `ntl-v22-h6-avkirkimi69rehearsal`) = Avkirkimi69 92셀 바이트 그대로 + R 셀:
   - R0 ~ R3은 H84 바이트입니다(R0에 설계 해시와 `h6_ledger.py` 소스만 더함). R0은 600 train 행 · 대리 B 대역 · S10 6.70h 시계를 둡니다.
   - **R4′**(셀 71 앞): Kimi 시계를 **H84 실측 e_kimi = 28,357.9 s(7.877h, 남음 2,242 s)로 고정**합니다.
     - 이 노드 V1 투영값이 아니라 고정값을 씁니다. 리허설이 H84 노드 시계에서 Kimi 길 자체(입력 확인 · worker · 층 69 · probe · 적용)를 재게 하려는 것입니다.
     - 이 노드 투영값은 장부에 따로 적습니다(H1처럼 느린 노드면 그 노드에서는 닫힘).
     - 큐 행 · 위치 · 잠금 수를 기록합니다. `kimi_apply.apply_vote`에 기록기를 감쌉니다(리허설 셀 안에서만): worker 출력 행 수 · probe 유한 · contrast 수 · 투표가 바꿀 행 수를 남기고, 원래 함수를 그대로 부릅니다.
     - USE_KIMI는 끄지 않습니다(H84 R4는 껐음).
   - **R5′**(셀 71 뒤): Kimi report · 실제 시간 T_reh · 큐 위치 P_reh를 기록합니다.
     - 채점 Kimi 시간 = T_reh + 0.00962 × (P − P_reh), P는 scaled · cap입니다.
     - CLM 시계 = e_kimi + min(남음, cap 투영)입니다(보수 쪽).
     - 실제 시간 가드: 리허설 78분 넘으면 CLM 건너뜀입니다(H84 62분 → Kimi 몫만큼 늘림).
   - **R6′**(셀 86 앞): H84 R6 + ATLAS 가드 82분.
     - ATLAS 줄 수를 둘로 셉니다(`atlas_rules.request`, duel_apply와 같은 입력):
       - n_noK = Kimi 전 OUT 사본 · `keep_kimi` False.
       - n_K = 지금 OUT · 실제 `keep_kimi`.
     - 이 둘로 Kimi가 저자 설계대로 줄인 ATLAS 행 수를 셉니다.
   - **R7′**(셀 86 뒤): H84 R7 꼴 기록 · 장부 · 문턱 · report.json · 마지막 줄을 남기고, 커밋 상태로 되돌립니다(H84 R7 꼬리 바이트).
   - 스위치 `H84_REHEARSAL_N = 600`입니다. 0이거나 rerun env면 R 셀은 무동작이고 노트북은 Avkirkimi69입니다.
3. **R80 CPU 점검**(`dryrun_h6.py`, H1 dry-run 꼴, 가짜 /kaggle 나무).
   - 진짜 바이트: 셀 2 · R0 ~ R7′ · 33 · 35 · 60 · 64 · **71′(진짜 kimi_apply · kimi_plan)** · 86(진짜 duel_apply → 묶음 없음 → skipped 뒤 가짜 report) · 88.
   - 가짜: `verify_inputs`(Kimi 마운트 없음), `kimi_worker.py`(진짜 plan.candidates로 큐를 만들고 가짜 probe를 씀), V1 · CLM · ATLAS 결과.
   - 길:
     - **A 정상**: 남음 2,242 → 열림 → probe only → applied.
     - **B worker crash**: skipped, OUT 그대로, ①만 FAIL.
     - **C 남음 2,100**(< 2,180): 닫힘.
     - **C2 남음 2,500**: 원래 문 3,000이면 닫혔을 칸이 열림. 문 상수가 실제로 바뀌었는지 확인합니다.
     - **F in-sample 뒤집기**: `Too many changes` → skipped, ① 규칙대로 PASS, ATLAS keep_kimi False.
     - **G 기한 넘김**: 가짜 worker가 잠들고 남음이 작음(dry-run에서만 문 상수 10 s로 바꿈) → 죽임 → skipped, OUT 그대로, CLM · ATLAS 셀은 그대로 돎.
     - **D 스위치 0**: Avkirkimi69 커밋 = 짧은 길 3행.
     - **E rerun env**: 무동작.
   - `expq.validate`는 0이어야 합니다.

## 4. 리허설 문턱(결과 전, R88 · 브리프)

| # | 조건 | 근거 |
|---|---|---|
| ① | Kimi 문 열림(시계 7.877h, 남음 ≥ 2,180) ∧ worker 출력 **scored_rows > 0**(apply_vote 기록: 행 > 0, probe 유한) ∧ kimi_report `applied` 또는 사유 `Too many changes`(아래) | 브리프 · R88 |
| ② | V1 report `applied` ∧ INT4 행 ≥ **240** ∧ Flash 행 ≥ **240** | H84 값(Kimi 앞 단계라 Kimi가 바꿀 수 없음) |
| ③ | ATLAS 줄 n_noK ≥ **59**(H84 값 재현) ∧ [ATLAS `applied` ∧ read = n_K(줄을 다 읽음)] 또는 [n_K < 48 ∧ 사유 `Too few close pairs`] | H84 값 + 저자 설계의 Kimi → ATLAS 행 빠짐 |
| ④ | 출력 행 = 입력 600 ∧ id 순서 같음 ∧ 유일(그리고 커밋 꼬리 셀 88 통과) | 브리프 |
| ⑤ | 채점 투영 끝 시각 < **8.9h**(cap 투영, S10 6.70h, H84 노드 시계) | 브리프 |

- `Too many changes`를 ①에서 허용하는 까닭: siddhant probe는 train 전체로 맞춘 것입니다(H5: in-sample AUC 1.000). 리허설 600행은 train이라 in-sample probe가 큐의 25 %를 넘게 바꿀 수 있습니다. 그러면 저자 가드가 통째로 버립니다. 이것은 리허설 행이 train이라서 생기는 일이고 채점 행에는 해당하지 않습니다. 그때도 worker 출력 · probe 계산 · 적용 함수 호출은 끝까지 돈 것입니다. 이 밖의 사유(입력 확인 · worker rc · 정렬 · 시간)는 FAIL입니다.
- ③을 'read ≥ 59' 그대로 두지 않는 까닭: Kimi가 applied면 저자 설계대로 Kimi가 바꾼 행과 kimi-k3 짝이 ATLAS 줄에서 빠집니다. 600행 리허설에서는 줄이 48(저자 최소) 아래로 갈 수 있습니다. 채점 4,053행에서는 줄이 약 6.8배라 이 일이 없습니다(추정). n_noK ≥ 59로 '다른 단계 덮개 변화 0'을 보고, read = n_K로 ATLAS가 Kimi 뒤 시간 안에 다 읽었는지 봅니다.
- **판정 밖, 낼지 정하는 줄(결과 전)**: 채점 투영 Kimi(scaled) 필요 시간 + 60 ≤ 2,242 s. 실패면 '이 노드 속도로는 채점에서 Kimi가 기한에 죽음 → E ≈ 0'으로 적고 제출을 권하지 않습니다. cap 투영도 함께 적습니다.
- **PASS(① ~ ⑤)** → Avkirkimi69 FAST_COMMIT 요청서와 제출 요청서(새 슬러그)를 만들어 S1에 보냅니다. push(커밋)와 제출은 S1이 합니다.
- **FAIL** → 어느 문턱인지와 로그 원문, 고칠 수 있는지를 적습니다. 문턱은 결과 뒤 바꾸지 않습니다(R55: 코드 일치 고침만).
- 판정 밖 참고: T_reh, P_reh, 층 시간(worker 로그 8층마다), `torch.compile` 성공 여부, 디스크 · GPU 이름, in-sample 바꿈 수(해석 안 함).

## 5. 낸 뒤 LB 문턱(결과 전, 브리프 · spec_v22)
- **≥ 0.739**: 채택(v23).
- **0.738**: 두 번째 읽기 → 평균 > 0.737이면 v23.
- **0.736 ~ 0.737**: 묶음(잡음 0.002 안). 문이 안 열린 칸이면 Avkir와 같은 출력이라 0.737이 기대값입니다. 그래서 0.737은 'Kimi가 돌았는지 모름'으로 적습니다.
- **≤ 0.735**: 닫음.

## 6. B안(설계만): Flash INT4로 train 표를 다시 뽑아 V1 엔진 교체 → Kimi full 문
- 할 일:
  - PB-115 train 표 2,699행을 test와 같은 엔진으로 다시 뽑습니다: Flash INT4 층 스트리밍(H5 `flash_reader`) + GLM-5.3 INT4 토큰 점수(p:* 35열).
  - 정직 교차 맞춤으로 INT4 표 대 siddhant IQ3 표의 GLM 이진 · 18-way BA를 견줍니다.
  - 같거나 나으면 Avkir V1의 Flash IQ3(3,226 s)를 INT4(약 837 s)로 바꾸고, PB-115 맞춤 · W · 온도를 새 표로 다시 맞춥니다(R51 꼴, 단계 하나).
- 그러면 Kimi 남음이 2,242 + 2,389 ≈ **4,631 s ≥ full 문 4,000**이 됩니다. 이 H6 문 없이도 full(probe + 우도 대조)이 돕니다.
- **GPU**: Flash INT4 약 395k 위치 = 2패스 × 약 840 s, GLM INT4 2패스 × 약 1,000 s. 합 약 **1.1h** + 리허설 약 1h = **약 2.1h**(추정).
- **E × p** = Kimi 보드 +0.007(full, 토론 767293) × 0.5 × p(새 표가 IQ3 표만큼 맞음 0.5 × 문 열림 0.9) ≈ **+0.0016**(추정). H6이 이미 L69를 넣은 판 위라면 더 얻는 몫은 우도 대조(+0.003 = 합 0.0141 − L69 0.0111) × 0.5 × 0.45 ≈ +0.0007입니다.
- H6 리허설이 PASS이고 H6 LB가 나온 뒤에 S1이 정합니다. 커널과 요청서는 이 카드에서 짓지 않습니다(설계만).

## 7. 실행 · 시간
- 서버 CPU: make · dry-run · 장부 약 10분(1코어, 직접).
- Kaggle GPU: 리허설 약 **1.0 ~ 1.15h(추정)**, expq timeout 1.4h.
  - H84 37분 / H1 48분에 Kimi 몫이 더해집니다. Kimi 몫 = INT3 1.19 TB의 70/93 ≈ 0.9 TB 읽기 ≈ 1,000 ~ 1,100 s + worker 시작 + 큐 약 7.5k 위치 ≈ 17 ~ 22분입니다.
  - R45: QUEUED 10분(우리 다른 커널 RUNNING이면 5분)이면 같은 바이트로 새 슬러그를 씁니다.
- Avkirkimi69 FAST_COMMIT(S1 push)은 약 0.1h입니다. 합해서 ≤ 1.5h 승인 안입니다.

## 8. 삭제 계획
- dry-run 가짜 나무(scratchpad)는 점검 뒤 지웁니다.
- 커널 출력(report · kimi 기록 · v1 · clm 출력)은 근거로 남깁니다.
- 체크포인트 · 캐시는 만들지 않습니다.

## 9. 덧붙임(결과 전, 12-14 22:1x, S1 요청 msg_bee4d3d9648e): P0-E2-1 — 정직 L69 18-class probe가 Kimi 아닌 행에도 더하는가(CPU)
- 까닭: Avkir의 Kimi 단계는 probe 18열 전체를 원래 1·2위 안 투표에 씁니다. 그래서 kimi-k3가 아닌 행도 바뀝니다. H5 ⑦은 kimi 대 나머지 AUC만 봤습니다. 리허설은 train 행이라 siddhant probe가 in-sample입니다. 그래서 '이 단계가 Kimi 아닌 행에서 정확도를 올리느냐'는 우리 정직 probe로만 잴 수 있습니다.
- 행: pooled L69가 있는 train 2,094행(H35 · H58 · v22-H5, kimi 150)과 B0 fold. 새 GPU는 쓰지 않습니다.
- 정직 probe: fold j마다 fold ≠ j 행으로 맞춥니다. 표준화 → PCA **18** → 다항 LR **C 0.1**(공개 `kprobe_d9_69_c01` 꼴: comps 18 × 7168, coef 18 × 18) → fold j 로짓 → 행 평균을 뺌.
- 바탕(Avkir 결정 점수 대역): 대리 B OOF 로그확률(v21-H34, BA 0.7109, H84 대역과 같음).
- **주 지표(Avkir 규칙 그대로)**: `kimi_plan.candidates`(잠금 = 바탕 1위 GLM, 참조 없음) 큐 → `kimi_plan.update`(PROBE_WEIGHT 0.10, 1·2위 안, 활자 `can_write`, 바꿈 상한 25 % · 8 %).
  - **Kimi 아닌 행(참 라벨 ≠ kimi-k3) 18-way 정확도 Δ**를 봅니다. 고침 · 망침과 행 bootstrap 2,000회 95 % 구간을 함께 적습니다.
  - 바꿈 상한이 걸리면 Δ = 0('상한')으로 적고, 상한을 뺀 값은 참고로만 둡니다.
- **문턱(S1 · agy R3 P0-E2-1)**:
  - Kimi 아닌 행 Δ ≥ **+0.003**이면 PASS('L69 신호가 Kimi 밖에서도 더함').
  - Δ ≤ 0이면 FAIL.
  - 그 사이는 중간입니다.
  - 전체 2,094행 Δ와 구간도 적습니다.
- 참고(판정 밖):
  - (a) 조밀 융합: 바탕 + w × probe, w ∈ {0.05, 0.1, 0.2, 0.3, 0.5}를 fold 안에서 고릅니다. Kimi 아닌 행 Δ를 적습니다.
  - (b) probe 단독 17-class BA(Kimi 아닌 행, kimi 열 뺌).
  - (c) kimi 행 Δ.
- 이 덧붙임은 리허설 문턱(4장)과 LB 문턱(5장)을 바꾸지 않습니다. 결과는 result '다음 수'에 둡니다(P0-E1-1 Kimi 대배치 s/행과 함께).

## 10. 고침(결과 뒤 12-14 22:2x, 출처 표기만 — 문턱 · 빌드 그대로, S1 요청)
- 머리의 'R94″ 공개 보드 실측 Kimi L69 +0.0111'은 **CV**입니다(토론 767293). 보드 실측은 kirilltym 12-14 절제표의 Kimi INT3 + L69 **+0.007**(V26 0.726 → V29 0.733, agy R1 ②)입니다. E = 0.007 × 0.5 × p. 9장 머리의 '22:1x'는 실제 21:5x입니다. result.md 0장을 보세요.
