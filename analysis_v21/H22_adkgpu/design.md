# v21-H22 design: adisak 신호 GPU판 — 무리 안 head를 n-gram 대신 DeBERTa-v3-large로 (결과 전 커밋)

T1 카드(S1 12-13 03:2x, task_14a9da04b9f7 / 자기 dispatch ctx_60f094988888). 기준(R18) v21 = Av734p20(LB 0.734).
대리 = H17 틀 그대로: B0 A 근사 OOF(`analysis_v20/H20_sibclm/judge_h20.py` `load_base`, L24 세 칸 평균, BA 0.6402, 2,699행) 위 **무리 안 결정(H20 decide 꼴)**.
비교 대상 = v21-H17 K1 대리(M6 `adk_rt`, Δ **+0.0119** [+0.0037, +0.0204], 2 SD 0.0094, 고침 97 / 망침 65; result `06b9676`). K1은 v21-H19로 LB 탐침 중.

## 1. 가설 한 줄
adisak 글로만 학습한 무리 안 head를 TF-IDF n-gram + SGD에서 **미세조정한 인코더(DeBERTa-v3-large)**로 바꾸면, 같은 결정(rt head + adisak head, W 0.5)에서 무리 안 고침이 더 늘어 대리 Δ가 K1보다 +0.003 이상 오른다.

## 2. 바꾸는 요소 하나
H17 M6의 `p_adk`(n-gram head) 자리만 `p_gpu`로 바꿉니다. 나머지(rt head = 문체 48 + 같은 prompt z-점수 48 + 토크나이저 42, fold 교차 맞춤 · W 0.5 · MAXCH 0.25 · Gemini는 adisak head 끔 · B0 분할 · `paired` bootstrap)는 `measure_h17.py` · `measure_m6.py`와 같은 코드(`measure_h22.py`가 import)입니다.

- 모델: `microsoft/deberta-v3-large`(Microsoft, MIT, HF main 12-13 03:26 받음, `pytorch_model.bin` sha256 `dd5b5d93e2db101aaf281df0ea1216c07ad73620ff59c5b42dccac4bf2eef5b5`, 435M). 토크나이저는 같은 저장소 `spm.model`을 sentencepiece로 직접 씀(PC venv의 transformers 5.24는 spm → fast 변환에 protobuf · tiktoken이 없어 실패; [CLS] 1 · [SEP] 2 · [PAD] 0 확인).
- 출력: 12열(GPT 5 · Claude 5 · GLM 2). 손실 = **정답 무리 열만 남긴 softmax CE**(무리 안 결정만 쓰므로), 무리 안 class 균형 무게(M3 `class_weight='balanced'` 꼴).
- 데이터: H17 M3와 같은 adisak 사본 `out/v20/H18/ds/rows_h18_adisak.parquet`(adisak `name-that-llm-generated-passages-18-models`, CC BY 4.0, 109,060행, sha256 `6cb36dfd…`, train 글 정확 일치 0) 중 무리 셋 81,131행. dev = `prompt_group` md5 < 0.03인 묶음에서 1,200행(학습에서 뺌) → 학습 78,813행. 대회 train 글 · 라벨은 학습에 쓰지 않음(점검 로그에만 읽음, 고르기에 안 씀) → 2,699행 전체 Δ가 정직.
  - 카드 본문의 `out/v20/H17/strict_new_rows.parquet`(145,235행, 여러 공개 자료 엄격 셈)가 아니라 H17 K1이 쓴 adisak 사본을 씁니다: 바꾸는 요소를 head 모델 하나로 묶기 위해서입니다.
- 학습: bf16 autocast, bnb AdamW8bit(β 0.9/0.98, wd 0.01), lr 1.5e-5, warmup 5 % · 선형 감소, 토큰 예산 2,048 × accum 2(길이 정렬 묶음, 최대 512 토큰; adisak p50 128 · p99 309), 1 epoch(약 3,200 step 추정), 시드 0. clip 1.0.
- 시간 맞춤: 40 step 뒤 s/step을 재어 deadline(학습 시작 + 2h) 안에 끝나도록 전체 step을 줄이고 LR 일정도 그 길이로 맞춤(데이터 앞쪽만 씀). 잘리면 meta에 남김.
- 중간 점검(25 · 50 · 75 · 100 %, 4번): adisak dev 무리 안 BA + **공식 train 무리 안 BA**(GPT · Claude · GLM 정답 행 ≈ 1,800행; 판단에는 안 씀). `curve.json`.
- 읽기: train 2,699행 12열 로짓 `train_logits.npz`.

## 3. 판정 (결과 전 숫자, `measure_h22.py`)
- 주 판 **g6** = `logA[F] + 0.5·log p_rt + 0.5·log p_gpu`(Gemini 무리는 rt만), H17 M6와 같은 길. 뒤섞음 대조 = rt 특징 행과 GPU 확률 행을 정답 무리 안에서 뒤섞음(시드 7). 자기 대조 W = 0 → Δ ≡ 0(아니면 중단; selftest: 무작위 로짓 g3 Δ −0.0026 FAIL, 정답 누설 로짓 g3 Δ +0.0463 고침 127 / 망침 2 PASS — 판정 길이 실제로 행을 바꿈).
- **PASS**: H17 판정 3장(Δ ≥ 2 SD ∧ 95 % 아래 끝 > 0 ∧ 고침 > 1.3 × 망침 ∧ Δ − Δ뒤섞음 ≥ 2 SD) **∧ Δ ≥ +0.0149**(= K1 +0.0119 + 0.003).
- **묶음**: 0 < Δ이고 PASS 아님(H17 문턱은 넘었지만 +0.0149 아래 포함 — K1과 같은 급, GPU판 이득 없음). 다시 돌리지 않음.
- **FAIL**: Δ ≤ 0.
- **미결(예산 부족)**: 학습이 잘렸고(deadline 또는 시간 맞춤으로 1 epoch 미만) 마지막 1/4 구간 공식 무리 안 BA(셋 평균) 오름 > 0.02, 그리고 PASS 아님.
- 코드 일치(K0꼴, 판정 전 확인): `--with_adk`에서 같은 `run`에 n-gram head를 넣으면 K1 Δ +0.0119(±0.0006)가 나와야 함 — 어긋나면 판정을 내지 않고 고침.
- 참고(판정 아님): g3(GPU head만, W 0.5 · 0.25; 비교 M3 Gemini 끔 +0.0078), g6 W 0.25 · 1.0(비교 K1 W 0.25 +0.0133), 작은 묶음 rel m 2 · 3 · 6 × W 0.5 · 0.25(비교 K1 W 0.25 +0.0115), rt + GPU + adk 셋(W 0.5), head 단독 무리 안 BA.

## 4. 닫힌 길과 다른 점 — H13 · H20과 숫자로 (R73)
grep: `analysis_v21/hypotheses_v21.md` H1 ~ H20, 키워드 adisak · head · class LM · deberta · 인코더 · 판독기.
| 카드 | head | 쓴 자리 | head 단독(공식 행) vs A | 결과 |
|---|---|---|---|---|
| v20-H20 Gemini class LM | 생성형 태그 LM(4B LoRA), 0에서 | Gemini 넷 무리 안 | 4-way BA **0.555** < A 0.69 | fold 0 Δ −0.0037 FAIL |
| v21-H13 gpt-5.5 ↔ kimi 짝 LM | 생성형 태그 LM(4B, sanpier 어댑터 이어) | 무리 **밖** 짝 | 2-way **0.800** < A 짝 안 0.847; dev(adisak) 0.92 | 18-way Δ 0(바뀐 행 0) FAIL |
| v21-H17 M3 n-gram | TF-IDF + SGD(adisak) | 무리 셋 안, A에 **더함** | GPT 0.5547 · Claude 0.6273 · GLM 0.55 < A 0.664 · 0.7006 · 0.3433(GLM만 위) | 단독 +0.0052 묶음, rt와 더해 **+0.0119** PASS(K1) |
| **v21-H22(이것)** | 판별 인코더(DeBERTa-v3-large 미세조정, adisak) | K1과 같은 자리 · 같은 무게 | ? (점검 로그에 4번) | ? |
- 다른 점: H13 · H20은 (1) 생성형 class LM을 (2) A보다 단독으로 약한 채 A 답을 **대신 고르는** 단계(H13은 무리 밖 짝)로 썼습니다. 여기는 단독으로 A보다 약해도 보탬이 됨을 H17에서 이미 본 **더하기 head 자리**에 같은 adisak 자료로 head 모델만 바꿉니다. "공개 글로 학습한 LM이 train 행에서 약함"(H13 dev 0.92 → 공식 0.800)은 그대로 위험이고, 점검 로그의 dev vs 공식 무리 안 BA 차이로 바로 봅니다.
- v20 판독기 재학습(R65 다섯 번 FAIL)과 다른 점: A 판독기를 바꾸지 않고, 18-way가 아닌 무리 안 작은 head만, A 결정 뒤 무리 안 순위만 바꿉니다(무리를 못 옮김).

## 5. 자원 · 시간
- PC 3060: 받기 0.87GB(03:26, 끝남), 코드 smoke 2번(T1, 03:28 · 03:33, GPU 합 < 2분, 가장 긴 묶음 최대 메모리 8.78GB · 1.7 ~ 2.1 s/step). `run_pc.sh`: smoke 3 step(≈ 1분) → 학습 ≤ 2h(추정 3,200 step × 1.4 ~ 1.9 s ≈ 75 ~ 100분) → 읽기 1분. **상한 3h**(스크립트 timeout, 학습 deadline = 학습 시작 + 2h, 시작 + 3h − 25분 안). 다시 띄우면 ckpt(400 step마다)에서 재개, 새 deadline은 그 run 기준 — 재개는 S1 판단(승인 3h 안).
- PC 상태(03:35 확인): GPU를 다른 카드 `H16_pcprep/feats_q8.py`(Qwen3-8B, 03:32~, 10.7GB · 100 %)가 쓰고 있고 Qwen3-14B-Base 받기(25GB+)가 돌아 df 71 %. → `run_pc.sh`는 GPU가 빌 때까지 기다리고(최대 6h), **3h 상한은 GPU가 빈 뒤부터** 잽니다. df 문턱 75 %는 기다린 뒤에 잽니다.
- PC 디스크: 이 카드 최대 + 약 4GB(ckpt 2.6GB · final bf16 0.87GB · 로짓 < 1MB). df ≥ 75 %면 시작 안 함.
- 서버 CPU: `measure_h22.py`(`nice -n 10`, 스레드 2) ≈ 25분(adk n-gram 다시 맞춤 15 ~ 20분 포함). Kaggle GPU 0, 제출 0.
- LB 길(PASS일 때만, 이 카드 밖): Av734p20 사본의 K1 셀(H19)에서 n-gram head를 DeBERTa head로 바꾼 판 — Kaggle T4에서 A가 무리 셋으로 답한 test 행(약 4,000 × 0.6 ≈ 2,400행) 읽기 ≈ 3 ~ 5분 GPU(R43 장부 + 5분), 가중치 0.87GB를 우리 Kaggle 데이터셋으로. R48: H19 LB가 나오기 전이면 K1 없는 판도 함께.

## 6. 삭제
- run_pc.sh 끝: PC `out/v21/H22/enc/ckpt.pt`(≈ 2.6GB) · smoke 폴더. T1 smoke 폴더 `out/v21/H22/smk/`(PC, ≈ 0.9GB)는 커밋 전에 지움.
- 판정 뒤: PASS면 `final_bf16.safetensors`(0.87GB) 남김(LB 길 재료), 아니면 지움. 남김: train_logits · dev_logits · curve · meta · 로그. 베이스 `/home/linux/jw/models/deberta-v3-large`는 남김(W팀장 규칙).
