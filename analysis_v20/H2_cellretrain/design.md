# v20-H2 설계: A 칸을 같은 구조·같은 출력 꼴로 다시 학습할 수 있나 (조사, CPU만, GPU 0)

작성: T1 "실험 v20-H2" (task_4228879cc3a3, dispatch ctx_d22825add0af), 2026-12-10 KST. 근거: S8 반성 18회 3.1, R51·R52, `analysis_v20/hypotheses_v20.md` v20-H2 줄.
비교 기준 줄: v20 = Av20c(`ntl-v19-h3-av20c` v1, LB 0.729).
외부 가중치(이 카드가 쓸 것): 베이스 `qwen-lm/qwen-3-embedding/Transformers/8b/1`(Apache 2.0), `qwen-lm/qwen-3/Transformers/14b-base/1`(Apache 2.0). 공개 칸 가중치(`lightningv08/ntl-olmo2-native24-final-inference-assets`, `dhruvtibarewal/nlm-l24-adapters-v5` MIT)는 비교 대상·구조 확인용으로만 씀. 이 카드에서는 큰 가중치를 받지 않음(메타·OOF·split 같은 작은 파일만).

## 1. 가설 한 줄
A의 판독기 칸 하나(native Q8 또는 q14v5)를 **같은 구조·같은 출력 꼴**(같은 파일 이름·키·shape·calibration)로 우리 데이터(공식 + Open Pool 판 20 중 안 본 행 또는 closest-first 행)로 다시 학습하면 칸 단독 품질이 오르고, A의 몫(native 0.40, q14v5 3.0/10.5)을 거쳐 LB가 오른다.
- 바꾸는 요소 하나: 그 칸의 학습 가중치(구조·몫·후처리·다른 칸 그대로).
- 기대(추정, S1): 몫 0.40 × 단독 +0.01 ~ +0.03 = +0.004 ~ +0.012, 성공 약 30%. 반대 근거: q25_14 OOF 0.569 → 0.605 교체에 LB 0.651 → 0.647(`analysis_v18/H7_beyond73/survey.md` #5).

## 2. 이 카드(조사)에서 확인하는 것 — 후보별 (a) ~ (e)
후보: (1) native Q8 = `ntl-native-q8-multidepth-fivefold-0679`(셀 8 `NATIVE`, 셀 14 `native_q8.py`, 셀 23 `native_stage`), (2) q14v5 = `dhruvtibarewal/nlm-l24-adapters-v5` `q14v5_f0..f4` + `q14v5`(셀 8 `AQ14V5`, 셀 23 `l24_predict`·`run_l24`, 셀 26).
- (a) 학습 코드·레시피 공개 여부(노트북·데이터셋 설명·ORIGIN/manifest 파일·토론).
- (b) 학습 데이터(공식 2,699 / Open Pool 몇 판·몇 행), 우리가 더할 데이터가 남는가(판 20 안 본 행, closest-first). 판 22 ystsuji codex·claude_code 행은 뺌.
- (c) 공개 OOF와 fold 나눔(공식 fold와 같은가), 정직한 OOF 비교 방법.
- (d) T4×2 5 fold 학습 시간(추정, 근거 비례식).
- (e) A가 그 칸을 읽는 이름·꼴, 우리 비공개 데이터셋으로 바꿔 끼우기(입력 ≤ 50, docker_image 고정 금지), 바꿀 바이트.

## 3. 판정 기준 (결과 전에 고정)
- **(a) 통과**: 학습 코드가 공개돼 있거나, 공개 파일(추론 코드 + manifest·ORIGIN·calibration·설명)만으로 학습 대상 파라미터 집합·손실·데이터·fold 나눔·calibration 만드는 법을 모두 다시 짤 수 있다. 하나라도(특히 calibration 상태값 `selected_centered_weight`·`plain_scale`·`centered_scale`, 또는 gauss 머리 입력) 만드는 법을 알 수 없고 추정으로도 같은 꼴을 못 만들면 **실패**.
- **(e) 통과**: A의 읽기 코드가 파일 이름·키·shape를 glob·assert로만 고정하고, 우리 비공개 데이터셋에 같은 이름·shape 파일을 두면 셀 8·kernel-metadata.json의 작은 바꿈(≤ 약 1 KB, 입력 수 ≤ 50)으로 바꿔 끼울 수 있다. 공개 칸 데이터셋 전체를 떼야 하는데 그 안의 다른 칸(GSQ·prefit·group_embed 등)이 같은 데이터셋에 묶여 있어 떼면 다른 칸이 깨지는 경우, 경로 우선순위로 우리 것만 먼저 잡히게 할 수 있으면 통과, 아니면 실패.
- (a) 또는 (e) 실패 → 그 후보 닫음. 둘 다 닫히면 카드 닫음 → S1이 K2 B안 (나) A′-full.
- **(d)**: 다음 주 남는 쿼터 = K2 P0 PASS면 약 6h, FAIL이면 약 22h. 5 fold 추정이 남는 쿼터를 넘으면 fold 줄인 판(1~3 fold + 전체 학습 없음) 시간을 셈. 1 fold도 22h에 안 들면 "사용자 결정(유료 컴퓨트) 재료"로만 적고 그 후보는 이번 주 길에서 닫음.
- **(b)·(c)는 실패 조건이 아님**(기대값만 바꿈): 공개 칸이 이미 Open Pool 판 20 전체를 봤으면 "더할 데이터 없음" → 기대를 S1 추정의 아래 끝(+0.004)으로 내림. 공개 OOF가 없으면 다음 카드 P0 비교는 "공개 칸 fold k 가중치를 공식 fold k 행에 추론한 값"으로 대체(학습에 그 행이 들어갔는지 split.json 등으로 확인한 경우만 정직 비교로 셈).
- **다음 GPU 카드 P0 문턱(통과 후보가 있을 때 그대로 옮김)**: 같은 fold 0 행에서 다시 학습한 칸 단독 BA − 공개 칸 단독 BA(공개 OOF) ≥ +0.010, bootstrap 95% 구간 아래 끝 > 0 → 5 fold로. 0 < Δ < +0.010 → 묶음(다시 안 돌림). Δ ≤ 0 → 기각. 학습 중간 점검(단독 BA) 4번 이상 로그.
- 다음 GPU 카드 LB 판정은 spec_v20 띠: 바꾼 판 − 0.729 ≥ +0.005 채택 후보, ≤ −0.004 닫음.

## 4. 데이터·예산
- CPU만(서버 4코어), GPU·TPU push 0. 받는 파일은 작은 메타·OOF·split·calibration(합 < 50 MB 예상). 5 GB 넘으면 먼저 df. 큰 가중치는 받지 않음.
- 시간 약 3 ~ 4h. 산출: `survey.md`(후보별 근거 표), 통과 후보가 있으면 `next_gpu_card.md`(K0식 탐침 ≤ 0.2h → 1 fold P0 → 5 fold, R43 시간 장부·V1 덮개).

## 5. R43 시간 장부 틀(통과 후보가 있을 때 채움)
칸을 **바꾸는** 판이므로(더하지 않음) 추론 시간은 A와 같아야 함: 같은 구조·같은 max len·같은 fold 수면 S10·V1 시간이 그대로, V1 덮개도 A와 같음(H39 실측 합 ≤ 7시간 31분, V1 덮개 40% 상한). 학습 데이터만 바뀌면 추론 시간 차 0이 기대값이고, 다르면 장부를 다시 적음.
