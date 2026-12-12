# v20-H20 design: 형제 무리 class-tagged LM — Gemini 넷 (결과 전 커밋)

- 날짜: 2026-12-12 11:1x KST. T1 v20-H20 (task task_ba258c4e2e16, dispatch ctx_cceab9661d5f). 상위 S1 ctx_e33261833b1a.
- 근거: `out/orchestration/reflection_20261212-1020.md` 3.3 (S8 반성 26회), R53 고침(native P0 FAIL 22e772e → GPU 칸 1).
- **가설 한 줄**: sanpier 4-tag GPT sibling LM과 같은 꼴(Qwen3-4B-Base + LoRA r16, `Model: <class>\n` 태그 조건 우도의 판별 학습 → 54 특징 → 다항 로지스틱 → `log p_stack + 0.5 · log p_head`, 무리 안에서만 다시 고름)을 **Gemini 넷**(3.1-pro-preview · 3.6-flash · 3.7-flash · 3.8-flash)에 우리가 학습하면, A가 Gemini로 본 행의 무리 안 오답이 줄어든다.
- **바꾸는 요소 하나**: A 결정 맨 끝에 Gemini 무리 class LM 단계 하나를 더함(GPT 넷 단계와 같은 꼴, 다른 무리). 새 판독기이므로 R47 예외(브리프).
- **외부 가중치**: 베이스만 — `qwen-lm/qwen-3/Transformers/4b-base/1`(Qwen/Qwen3-4B-Base, Qwen 팀, Apache 2.0, Kaggle 모델 판 1; A · Av734에 이미 붙어 있음). LoRA는 우리가 0에서 학습. sanpier 어댑터 · head는 쓰지 않음(코드 꼴만 읽음).
- 비교 기준(R18): 판정 시점 v 기준 = v20 Av20c(LB 0.729). 이 카드의 P0는 A 칸 OOF 위 단계 비교라 기준은 아래 "A 근사 OOF"입니다. Av734가 v21 기준이 되어도 이 단계는 GPT 넷 단계와 겹치지 않는 행(Gemini)만 만지므로 P0 기준은 그대로 둡니다.

## 1. CPU 첫 단계 (11:0x, 결과)

### (a) A 정직 OOF 무리 안 오답 → **Gemini**

- A 전체 스택의 정직 OOF는 공개돼 있지 않습니다. 쓸 수 있는 A 칸 정직 OOF는 L24 세 칸의 B0 분할 OOF입니다(v20-H7, `out/v20/H7/kaushik_ref/judge_{q8v5,ll8v5,q14v5}/*_oof_B0.npz`, 열 = ntl_eval 순서, y = oof_v4 y 일치 assert). **A 근사 OOF = 세 칸 log-softmax 평균(mean3)**: 18-way BA 0.6402, B0 fold 0 BA 0.6426. 라벨 순서는 문자열로 맞춤(label-order 주의 반영).
- 무리 안 오답 = 정답 무리 = 예측 무리인데 모델이 틀린 행(2,699행 전체, B0 5 fold OOF):

| 무리 (클래스 수) | 행 | mean3 무리 안 오답 | 비율 | q8v5 | ll8v5 | q14v5 | 무리 밖 오답(mean3) | mean3 fold 0 무리 안 오답 | 무리 안 강제 4·5·2-way BA (fold 0) |
|---|---|---|---|---|---|---|---|---|---|
| GPT 넷 (sanpier가 가림, 따로) | 600 | 170 | 0.283 | 179 | 191 | 167 | 62 | 41 | 0.677 (0.633) |
| **Gemini 넷** | 600 | **185** | **0.308** | 198 | 208 | 199 | 4 | 34 | 0.690 (0.717) |
| Claude 다섯 | 749 | 121 | 0.162 | 142 | 135 | 114 | 103 | 15 | 0.784 (0.820) |
| GLM 둘 | 300 | 89 | 0.297 | 77 | 85 | 72 | 108 | 14 | 0.563 (0.550) |
| gpt-6-astra · kimi-k3 · qwen3.8-max | 150씩 | 0 | — | — | — | — | 20 · 76 · 33 | — | — |

- Gemini 넷 혼동(mean3, 행 = 정답): 3.7-flash → 3.8 43 · → 3.6 24, 3.8-flash → 3.7 49 · → 3.6 10, 3.6 → 3.8 14 · 3.7 11 · 3.1 10. **오답의 절반(92/185)이 3.7 ↔ 3.8**입니다. 무리 밖으로 새는 행은 4개뿐이라(라우팅이 거의 완벽) "무리 안에서만 다시 고름" 꼴에 맞습니다.
- 고른 무리: **Gemini 넷**(GPT 빼고 가장 많음, 세 칸 모두 1위). 다음 무리(FAIL 때 하나까지만): **Claude 다섯**(121). GLM 둘은 L24 칸 오답이 많지만 A에는 실제 GLM-5.3 우도 단계가 있어 A 스택에서의 오답은 이보다 적다고 봅니다(추정, A 스택 OOF 없음).
- **위험(결과 전 기록)**: sanpier 노트북 셀 0: "The same recipe for the five Claude classes and for Gemini 3.7 / 3.8 did **not** help: there the stack already separates the siblings better than the tagged LM, and the two err on the same texts." sanpier는 Gemini 3.7 / 3.8 **2-way**를 해 봤고 실패했습니다. 우리 판의 차이는 (i) 4-way 전체 무리, (ii) 학습 데이터(Open Pool 판 20 + adisak), (iii) 우리 A 근사 OOF의 Gemini 4-way BA 0.690이 sanpier 스택 GPT 4-way 0.713보다 낮음입니다. 이것을 반영해 PASS 확률을 **약 20%**(추정)로 적습니다.

### (b) sanpier 학습 꼴 (공개 학습 코드 없음 → 노트북 글 · head.json · clm_member.py에서 거꾸로 세움)

| 항목 | sanpier 값 | 출처 | 우리 판 |
|---|---|---|---|
| 베이스 | Qwen3-4B-Base (`qwen-lm/qwen-3/Transformers/4b-base/1`) | head.json `base_model` | 같음 |
| LoRA | r 16, 모든 투영(q k v o gate up down × 36층 = **252 모듈**), scale **2.0**(α 32 추정) | 셀 0 글, head.json `lora_modules` · `lora_scale` | 같음 |
| 태그 꼴 | `Model: {c}\n` 앞에 붙임, 글 토큰 최대 **288**, 최소 16 | head.json `prefix` · `max_text_tokens` · `min_text_tokens` | 같음(클래스 이름만 Gemini 넷) |
| 손실 | 네 태그 조건 우도에 대한 **판별 CE**("the true tag must explain the text best") | 셀 0 글 | 같음. 점수 = 태그별 글 토큰 log-prob 합(추정; 평균인지 합인지 공개 안 됨) |
| 학습 행 | **8,690 완전 4-way 패널 = 34,760글**, 39 공개 데이터셋, 공식 train 프롬프트 가까운 글(프롬프트 유사도 또는 글 cos ≥ 0.3) 뺌, **공식 글은 LM이 안 봄** | 셀 0 글 | 아래 (c). 완전 패널 대신 2-way 이상 패널(차이 · 예상 손실은 (c)) |
| epoch · lr · batch | 공개 안 됨 | — | **(추정)** 1 epoch, AdamW lr 1e-4, cosine · warmup 3%, 실효 batch 16글(64 시퀀스), wd 0, LoRA dropout 0 |
| 정밀도 | 추론 fp16(T4), fp32 누적 | clm_member.py | 학습: fp16 베이스 고정 + fp32 LoRA, autocast fp16 + GradScaler, gradient checkpointing, DDP 2×T4 |
| head | 54 특징(태그 평균 뺀 per-token lp의 평균 · sd · 분위 5 · 앞 16/32/64 · 뒤 절반 · 최고 비율 × 4 + 쌍 t 6) → StandardScaler + 다항 로지스틱, C 격자 {0.01, 0.03, 0.1, 0.3, 1} 안쪽 CV logloss로 고름(sanpier C 0.03), 공식 GPT 600행 프롬프트 묶음 fold | head.json, clm_member.py `feats` | 같은 함수 · 같은 격자. 맞춤 행 = **B0 fold 1 ~ 4의 정답 Gemini 480행**(fold 0 밖만) |
| 결정 | 스택 답이 GPT 넷인 행만, `argmax_4 (log p_stack + 0.5 · log p_head)`, 바뀐 비율 > 0.25면 단계 전체 건너뜀 | 셀 36 `CLM_W 0.5, CLM_MAX_CHANGED 0.25` | 같음(Gemini 넷) |
| 학습 시간 | 공개 안 됨. 추론 0.2 ~ 0.35 s/글(4태그, T4 fp16) | 셀 0 글 | 아래 3장 추정 |

### (c) Gemini 학습 행 수

| 출처 | 규칙 | 3.1-pro | 3.6-flash | 3.7-flash | 3.8-flash | 합 |
|---|---|---|---|---|---|---|
| Open Pool 판 20 (`data/aug_pairs/open_pool_20261130/ntl_open_pool.parquet`, 245,586행) Gemini 전부 | — | 10,572 | 18,744 | 6,959 | 27,019 | 63,294 |
| └ `flag_kb_proxy_after_ruling` 뺌(5,032), `max_sim_train_prompt` ≥ 0.3 또는 `max_cos_train` ≥ 0.3 뺌(621, sanpier 규칙) | | 9,517 | 16,717 | 6,952 | 24,511 | 57,697 |
| └ 같은 (source_dataset, prompt_group)에 Gemini 2종 이상(패널 ≥ 2) | | 7,018 | 12,283 | 6,117 | 18,251 | 43,669 (15,311 묶음) |
| └ 패널 ≥ 3 / 완전 4-way | | 4,422 / 291 | 4,881 / 291 | 647 / 291 | 4,619 / 291 | 14,569 / 1,164 |
| adisak (`out/v20/H18/ds/rows_h18_adisak.parquet`, reroute 표시 행 이미 뺌) Gemini | | 5,935 | 6,133 | 2,644 | 130 | 14,842 |
| └ 같은 prompt_group에 Gemini 2종 이상 | | 5,932 | 5,932 | 2,643 | 130 | 14,637 |
| 대회 train Gemini (B0 fold ≠ 0) | LM 학습에 **안 씀**(sanpier 규칙: LM은 공식 글을 안 봄) → head 맞춤에만 | 120 | 120 | 120 | 120 | 480 |

- **LM 학습 행 (고정)**: 패널 ≥ 2 행(pool + adisak)에서 묶음을 패널 크기 큰 순(같으면 `RandomState(0)` 순)으로 돌며 묶음마다 클래스당 1행씩 넣고, 클래스마다 **4,000행**에서 멈춤 → **16,000글**(64,000 시퀀스). 3.7-flash가 가장 적어(8,760) 상한을 정합니다. 이것과 겹치지 않는 묶음에서 dev 클래스당 100행(400글)을 먼저 떼어 학습 중간 점검에 씁니다.
- **R52 차이 · 예상 손실**: sanpier는 완전 4-way 패널만 썼습니다(태그가 출처 · 주제를 대신할 수 없음). 우리 pool의 완전 패널은 291묶음뿐이라 패널 ≥ 2를 씁니다. 묶음 안에서는 같은 프롬프트 · 같은 출처를 둘 이상 클래스가 나누므로 주제 단서는 대부분 막히지만, 클래스별 출처 비율이 다르면(예: adisak 3.8 130행) 태그가 출처를 일부 배울 수 있습니다. 예상 손실은 head 단독 4-way BA로 −0.01 ~ −0.03(추정). 대회 B0 fold 0 판정은 출처 차이와 무관한 공식 글이라 이 손실은 Δ에 그대로 보입니다(숨지 않음).
- B0 fold 0 프롬프트 묶음 제외: LM은 공식 글을 전혀 안 보고, pool 행은 모든 train 프롬프트에 대해 유사도 ≥ 0.3을 뺐으므로 fold 0 프롬프트도 빠집니다. adisak은 공식 프롬프트로 생성한 행이 있을 수 있어(H18 표: prompt 대부분 12 ~ 15 모델 공통, 출처는 자기 프롬프트) **adisak 행 중 글이 train 글 2,699개 어느 것과 TF-IDF(단어 1 ~ 2gram) cos ≥ 0.3인 행도 뺍니다**(train에 프롬프트 글이 없어 글 cos만 씀, sanpier의 '글 cos ≥ 0.3'과 같은 꼴; 빌드 때 수를 적음).

## 2. P0 · 판정 틀 (결과 전 고정)

- **P0**: Gemini LM 하나 학습(위 16,000글, 공식 글 없음) → 대회 train 2,699행 전부를 네 태그로 읽어 54 특징 → head를 **B0 fold 1 ~ 4 정답 Gemini 480행**으로 맞춤(C는 그 480행 안 프롬프트 묶음 5-fold logloss로 격자에서 고름) → **B0 fold 0 행(540) 중 A 근사 OOF argmax가 Gemini인 행**만 `argmax_4(log p_A + 0.5 · log p_head)`로 다시 고름. 바뀐 비율 > 0.25면 단계 전체 건너뜀(= Δ 0). `log p_A` = mean3 log-softmax의 Gemini 네 열(재정규화 없음, sanpier처럼 스택 로그 확률 그대로). w 0.5 · 문턱 0.25는 맞추지 않음(sanpier 값 그대로).
- B0 분할: `sorted(train.prompt_id)`를 `RandomState(0)`으로 섞어 `i % 5`(v20-H7 judge.py와 같은 식, fold 0 = 540행 · Gemini 120행).
- **Δ** = 18-way BA(fold 0 540행, 새 답) − 18-way BA(같은 행, A 근사 OOF) (`tools/eval/ntl_eval.wba` · 프롬프트 묶음 paired bootstrap 95% 구간 2,000회). 고침 · 망침 = 행 단위 정답 변화. **f = (고침 + 망침) / 540, SD = √(f / 540)**.
- 미리 적는 f · SD 추정: A가 Gemini로 본 fold 0 행 약 120, sanpier GPT 비율(600행 중 49행 바뀜 = 8.2%)이면 바뀜 약 10행 → **f ≈ 0.0185, SD ≈ 0.0059, 2 SD ≈ 0.0117**(BA 단위; 고침 − 망침 ≈ 6 이상).
- **PASS**: Δ ≥ 2 · √(f/540)(실제 f로 계산) **그리고** 고침 > 망침 × 1.5 → S1에 "5 fold 또는 full 학습 뒤 Av734 위에 붙여 제출" 제안. 이 판은 LM이 공식 글을 안 보므로 **LM 다시 학습 없이** full head(2,699 중 정답 Gemini 600행)만 다시 맞춰 Av734 노트북 class LM 셀 뒤에 Gemini 단계를 붙이면 됩니다(빌드는 PASS 뒤).
- **FAIL**: Δ ≤ 0 → Gemini 닫고 다음 무리 Claude 다섯 하나까지만(같은 커널, 클래스 · 행만 바꿈).
- **묶음(0 < Δ < 2 SD 또는 고침 ≤ 망침 × 1.5)**: 다시 돌리지 않음. 아래 참고 지표와 함께 S1 판단.
- **참고(판정 아님, 결과 전 정함)**: LM이 공식 글을 안 보므로 head를 B0 5 fold 교차 맞춤하면 2,699행 전체의 정직 Δ를 같은 GPU로 얻습니다. Δ5, 고침 · 망침, f5, SD5 = √(f5/2,699)를 함께 적습니다. head 단독 4-way BA(정답 Gemini 600행, 5 fold 교차)도 적습니다(sanpier GPT 0.672 대비).
- 학습 중간 점검: dev 400글(학습 묶음과 겹치지 않는 pool · adisak)의 태그 우도 argmax 4-way BA를 학습 0 · 25 · 50 · 75 · 100% 지점(5번)에 로그로 남김. 0%(학습 전) 값은 우연 수준(≈ 0.25 ~ 0.35)이어야 함.
- **자기 대조(빌드 때)**: 판정 스크립트에 p_head = 균등(또는 w = 0)을 넣으면 Δ = 0, 고침 = 망침 = 0, A 근사 OOF BA 0.6402 · fold 0 0.6426이 재현되어야 함.

## 3. GPU 시간 (T4×2, 칸 1)

- 근거: sanpier 추론 0.2 ~ 0.35 s/글(4태그, fp16, bs 8, T4 한 장). 학습(순전파 + LoRA 역전파 + checkpointing 재계산) ≈ 추론 × 3.5 → 0.7 ~ 1.2 s/글/카드, DDP 2장 → 0.35 ~ 0.6 s/글.
- 학습 16,000글 × 1 epoch: **1.6 ~ 2.7h**. 중간 점검 5 × 400글 ≈ 0.1 ~ 0.2h. 적재 · 병합 ≈ 0.1h. train 2,699행 읽기(두 장 나눔) ≈ 0.1 ~ 0.15h.
- 합 **약 2.0 ~ 3.2h**(추정). 스스로 학습 멈춤 6.0h(그 지점 어댑터 저장 후 읽기 진행), 노트북 hard 7.0h, expq timeout 7.5h(≤ 9h). 브리프 상한 9h 안.
- 칸 2 K2-s2(약 18:3x까지)는 멈추지 않음. Kaggle 주 쿼터: 이번 주 남은 30h(12-12 09:0x 갱신) 중 native P0 1.77h · K2-s2 8.3h 이내를 빼도 이 카드 최대 7.5h는 50% 아래.

## 4. R43 시간 장부 · V1 덮개 (PASS 뒤 제출 판에만 해당, 미리 적음)

- 시험 약 4,000행 중 A가 Gemini로 볼 행 ≈ 4,000 × 600/2,699 ≈ 890글. 읽기 0.2 ~ 0.35 s/글 ÷ 2장 ≈ 1.5 ~ 2.6분 + 적재 3분 → **약 5 ~ 6분**. sanpier 단계(GPT 약 900글)와 같은 크기라 두 단계 합 약 12분, 둘 다 20분 여유 가드 안. 9h 상한 장부: Av734 판 + 약 0.1h.
- V1(GLM 단계) 덮개는 이 단계가 GLM 뒤 마지막이고 GLM 행을 만지지 않으므로 그대로(바뀜 0%p).

## 5. 빌드 · 실행

- 데이터셋 `blkbeansoymilk/ntl-v20h20-data`(비공개): `rows_gem.parquet`(학습 16,000 + dev 400; 열 text · model · split · src · group; pool CC BY-SA 4.0 · adisak CC BY 4.0 → 데이터셋 라이선스 CC BY-SA 4.0). **대회 train 글은 넣지 않음**(커널이 대회 입력에서 읽음).
- 커널 `blkbeansoymilk/ntl-v20-h20-gemp0`(비공개, 인터넷 끔, T4×2, docker_image 고정 없음): 셀 `%%writefile sibtrain.py`(torchrun DDP 학습) · `%%writefile sibscore.py`(clm_member.py 읽기 꼴 일반화, 어댑터 병합 fp16) · 실행 셀(hard 7.0h, 끝 표시 `== H20 P0 DONE`, 실패 `== H20 FAIL`). 입력: 대회, 우리 데이터셋, 모델 `qwen-lm/qwen-3/Transformers/4b-base/1`. 남의 학습 가중치 없음.
- 출력: `sib/adapter.safetensors`(약 132MB, lora_A · lora_B, clm_member.merge_lora 꼴), `sib/train_feats.npz`(2,699 × 54 특징 · 태그 평균 lp · 합 lp), `sib/curve.json`(중간 점검 5번 · loss), `sib/train_log.txt`.
- 판정 스크립트 `judge_h20.py`(결과 전 커밋, 자기 대조 Δ 0 확인). expq 요청서 `req/p0.json`(kind kaggle_kernel, 요청자 T1 v20-H20 ctx_cceab9661d5f, timeout_h 7.5).
- 로컬 CPU smoke: `out/venv_torch/venv` + 작은 베이스(로컬 `Qwen/Qwen2.5-Coder-0.5B-Instruct`, 같은 투영 이름), 글 8 · 몇 step · 64 토큰 → 학습 · 저장 · 병합 읽기 · 특징 · 판정 길 확인.
- **push 조건(브리프 4)**: H19 Av734 LB(제출 59727891, 11:03 PENDING)가 ≥ 0.731로 나와 있으면 expq에 넣음. 아직이면 넣지 않고 S1에 "빌드 PASS, push 대기" 보고.

## 6. 외부 자료 표

| 무엇 | slug | 올린 이 | 라이선스 | 판 |
|---|---|---|---|---|
| 베이스 | `qwen-lm/qwen-3/Transformers/4b-base/1` (Qwen/Qwen3-4B-Base) | Qwen 팀 | Apache 2.0 | Kaggle 모델 판 1 |
| 레시피 · 코드 꼴(읽기만) | `sanpier/0-734-glm-ramp-class-tagged-gpt-sibling-lm` 셀 0 · 34 · 36 (`analysis_v20/H19_av734/src_sanpier/`) | sanpier (Saner Turhaner) | Kaggle 공개 노트북(Apache 2.0) | CLI 판 2 (12-12 10:24 KST 받음) |
| head 메타(읽기만) | `sanpier/ntl-classlm-gpt4` 파일 `ntl_classlm_head.json` 9,225 B | sanpier | Apache 2.0 | 판 1 (12-11). 어댑터는 받지도 쓰지도 않음 |
| 학습 행 | `crtproduction/name-that-llm-open-pool` Kaggle 판 20 (우리 사본 `blkbeansoymilk/ntl-open-pool-v20`, sha256 135ab360…) | crtproduction | CC BY-SA 4.0 | 판 20, 245,586행 |
| 학습 행 | `adisak/name-that-llm-generated-passages-18-models` (우리 H18 행 `rows_h18_adisak.parquet`) | adisak | CC BY 4.0 | 2026-12-03 판, sha256 38013e04… |
| A 근사 OOF | `kaushikkaushik/ntl-honest-oof-l24-readers` → v20-H7 B0 변환 | kaushikkaushik (원 어댑터 dhruvtibarewal MIT) | 데이터셋 표기대로 | 11-29 판 |

## 7. 삭제 계획

- 판정 입력이 나오면: 커널 출력의 재개용 체크포인트(있으면 `sib/ckpt_*`), smoke 산출물(`out/v20/H20/smoke/`), 로컬 캐시를 지우고 result.md "삭제함"에 경로 · 크기. 남김: 최종 어댑터(PASS면 다음 단계 재료, FAIL이면 지움 — 132MB), train_feats.npz, curve.json, 로그.

## 8. 빌드 때 고침 (결과 전, 12-12 11:2x; 문턱 · 판정 틀은 그대로)

- **학습 행 규칙을 바꿈(1(c) "LM 학습 행" 대체)**: 첫 규칙(패널 ≥ 2 묶음, 클래스당 4,000)으로 뽑아 보니 3.7-flash의 66%가 adisak, 3.8-flash의 adisak은 3%였습니다. 3.7 ↔ 3.8이 오답의 절반인데 태그가 "adisak 문체 = 3.7"을 배울 수 있는 꼴이라 버렸습니다. 출처 안에서만 4-way를 완전히 맞추면 클래스당 818행뿐이었습니다(3.7을 가진 출처가 적음).
- **새 규칙**(`rows_gem.py`, 출력 sha256 `0c16b5e2…`): 묶음 8%를 dev로 먼저 뗌 → 출처(pool `source_dataset` · adisak)마다 후보 클래스 C_s = 그 출처 행이 max(30, 0.2 × 가장 많은 클래스) 이상인 클래스(2종 이상), 클래스당 수 = min(행, 2 × C_s 최소)(출처 안 2:1 상한) → 클래스 합이 4,000을 넘으면 그 클래스를 모든 출처에서 같은 비율로 줄임. **학습 CE는 행의 C_s 안에서만 계산**(그 출처에 없는 클래스와는 겨루지 않음 → 출처 단서로 손실을 줄일 수 없음). sanpier 완전 패널(태그가 출처를 대신 못 함)의 대응입니다(R52).
- 결과 행: 학습 **15,950글**(3.1 3,987 · 3.6 3,983 · 3.7 3,999 · 3.8 3,981), dev 400(100씩), 39 출처. 후보 집합: {3.1, 3.6, 3.8} 6,178 · {3.1, 3.6, 3.7} 3,744 · {3.7, 3.8} 3,493 · {3.6, 3.8} 1,396 · 넷 1,021 · {3.1, 3.8} 118. 쌍마다 감독 행: 3.7~3.8 **4,114**, 3.6~3.8 5,789, 3.1~3.6 7,211, 3.1~3.8 4,657, 3.1~3.7 3,321, 3.6~3.7 2,822. adisak 몫: 3.1 0.389 · 3.6 0.263 · 3.7 0.286 · 3.8 0. 필터로 빠진 행: pool kb_proxy_after_ruling 5,032, 유사도 ≥ 0.3 565, adisak 글 cos ≥ 0.3 0.
- 3.7 ↔ 3.8 감독의 주 출처: `c0nn1e/ntl-gemini-37-38-flash-matched-pairs`(3.7 1,481 · 3.8 630), `davidpiln/ntl-vertex-gemini-gen`(946 · 436), `alperen5252525/...`(300 · 137), `lxdlxdlxd/...`(127 · 57) — 모두 Open Pool 판 20 안(CC BY-SA 4.0 묶음).
- 시간 추정은 그대로(15,950글, 평균 후보 수 2.9 → 시퀀스 약 46,000, 4태그 기준보다 약 28% 적음 → 1.2 ~ 2.0h로 줄 수 있음(추정)).
- 데이터셋 `blkbeansoymilk/ntl-v20h20-data`(비공개, CC BY-SA 4.0) 12-12 11:2x 올림: `rows_gem.parquet` 7,939,099 B + `rows_gem.json`. 대회 train 글 없음.
