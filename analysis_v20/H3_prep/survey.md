# v20-H3 할 일 2: A(Av20c) 셀 8이 읽는 칸 — R51(같은 구조·같은 출력 꼴로 다시 학습) 후보 표 (12-10 16시 조회)

작성: T1 "실험 v20-H3" (task_5ac1aeb81ff7). design **da4d8fc**(문턱 먼저).
근거: `analysis_v18/H6_public/sources.md`(12-08 조회), `analysis_v20/H2_cellretrain/survey.md`(native·q14v5), 오늘 kaggle CLI 조회.
- `datasets files`: `nishantdahal/ntl-handwriting-blend`, `nuridudak/ntl-q14-lora(-v4)`, `lumibee/ntl-prefixb-full-115`, `dhruvtibarewal/nlm-l24-adapters-v5`.
- 작은 파일 받음: `meta.json` 5개, `spec.json`, GSQ `final.json`·`COMPLETE.json`.
- 노트북 pull: `nishantdahal/two-stage-lora-part-two`·`two-stage-lora-on-the-public-pool`, `nuridudak/0-624-two-stage-lora-encoders-typoguard`, `lumibee/0-724-pb-115-likelihood-unlocked-glm-coverage`.
- 원자료는 `out/v20/H3/meta/`, `out/v20/H3/pull/`에 있습니다(커밋 안 함).
- 판(버전): 커널은 판을 고정하지 않고 최신판을 붙입니다. 아래 "판" 칸은 오늘 조회한 최신판의 파일 날짜입니다.

## 판정 규칙 (design 2장 그대로)
- **통과**는 넷 다 될 때입니다: (i) 레시피 공개, (ii) 공식 fold와 행 단위로 같은 공개 OOF(또는 fold가 공식과 같다는 확인), (iii) 바꿔 끼우기, (iv) T4×2 5 fold ≤ 12h(추정).
- 하나라도 안 되면 **닫음**. 몫 0인 칸도 닫습니다.

## 표

시간 셈 근거(추정, H2 survey 3장 방식): 27B NF4 LoRA 실측 2.758 ~ 3.251 s/행에 학습 몸통 파라미터 비례, 위 끝 ×1.25.
- Qwen3-8B 24층 ≈ 4.6B → 0.47 ~ 0.69 s/행.
- Llama-3.1-8B 24층 ≈ 5.2B → 0.53 ~ 0.78 s/행.
- Qwen3-14B 27층 ≈ 8.9B → 0.91 ~ 1.34 s/행(H2).
- Qwen2.5-14B 32층 ≈ 9.4B → 0.96 ~ 1.42 s/행.
- warm-start는 "추가 5k행 + 공식 학습 행 1 epoch"(native P0와 같은 꼴), 어댑터마다 셉니다.

| # | 칸(셀 8 이름) | 공개 출처(slug · 판 · 올린 이 · 라이선스) | 모델·크기 | 몫(A 안 가중) | 공개 OOF · fold | 레시피 공개 | T4×2 5 fold(추정) | 판정 |
|---|---|---|---|---|---|---|---|---|
| 1 | **native Q8** (`NATIVE`) | `lightningv08/ntl-olmo2-native24-final-inference-assets` 안 `ntl-native-q8-multidepth-fivefold-0679` (12-08 조회 판, 1,076파일) · 원 작성 CHEN Han(concyclics) · other / 원 노트북 Apache 2.0 계열(추정) | Qwen3-Embedding-8B 36층 LoRA r16 + 8깊이 머리 | 최종 블렌드 몫 0.40 | **있음** `oof_reference.npz`, **fold = 공식**(5×5 대각) | 학습 코드 4/8 해시 일치·공개, worker 하나 다시 짬 | warm-start 5 fold 8.7 ~ 12.3h(H2) | **통과**(H2 그대로) |
| 2 | q14v5 (`AQ14V5`, 5 fold + 전체) | `dhruvtibarewal/nlm-l24-adapters-v5` · 파일 10-25 · Dhruv Tibarewal · MIT | Qwen3-14B-Base 27층 L24 LoRA | w 3.0 / 10.5 + twin 0.35 + gauss 0.70 | 없음 · fold 모름(GroupKFold ≠ 공식, H2) | 글만(`train_l24.py` 비공개), 같은 구조 코드는 lucasboesen | 레시피 67 ~ 99h, warm-start 6어댑터 11.8 ~ 17.2h | **닫음**(H2 그대로: (ii) 없음, (iv) 넘음) |
| 3 | q8v5 (`AQ8V5`) | 같은 데이터셋 · 10-25 · MIT | Qwen3-8B-Base 24층 L24 LoRA | w 2.0 / 10.5 + twin 0.35 + gauss 0.44 | 없음(데이터셋 54파일 = 3칸 × 6어댑터 × 3파일, OOF 파일 없음) · fold 모름 | q14v5와 같음 | 레시피 stage 1 239,798 행·회 × 0.47 ~ 0.69 = 31 ~ 46h. warm-start 6 × 7,159 × 0.47 ~ 0.69 = 5.6 ~ 8.2h | **닫음**: (ii) 없음. fold 확인 GPU 탐침이 먼저 필요(아래 3장). 반대 근거 753177 |
| 4 | ll8v5 (`ALL8V5`) | 같은 데이터셋 · 10-25 · MIT(모델은 Llama 3.1 Community) | Llama-3.1-8B 24층 L24 LoRA | w 1.0 / 10.5 + twin 0.35 | 없음 · fold 모름 | q14v5와 같음 | 레시피 35 ~ 52h, warm-start 6.3 ~ 9.3h | **닫음**: 3번과 같은 이유 |
| 5 | n14b_clean ① OQ4 | `nuridudak/ntl-q14-lora-v4` · 10-26 · Nuri DUDAK · other | Qwen3-14B-Base 27층, **전체 학습 어댑터 하나**(fold 어댑터 없음) | n14b_clean w 2.5 중 0.72 | 없음. `meta.json`에 "OOF plain BA 0.6361" 글만 있음 · fold 모름 | `meta.json` cfg(lr 5e-5/5e-4, 2 epoch, 묶음 3)만. stage 1 풀 "prompt-disjoint pool v4 193k"는 비공개 → R52 고르기 규칙 못 옮김 | stage 1 193k × 1 × 0.91 ~ 1.34 = 49 ~ 72h. warm-start라도 정직 비교에는 5 fold + 전체 = 6 × 7,699 × 0.91 ~ 1.34 = 11.7 ~ 17.2h | **닫음**: (ii) 없음, fold 어댑터 없음, (iv) 넘음, 풀 비공개 |
| 6 | n14b_clean ② N14B | `nishantdahal/ntl-handwriting-blend` `lora_qwen3_14b` · 10-23 · Nishant Dahal · CC BY-SA 4.0 | Qwen3-14B-Base 27층, 전체 학습 하나 | n14b_clean 중 0.28 | 없음. 설명에 "Alone 0.611, 5-fold CV split by prompt"(나눔 방법 안 밝힘) | 노트북 글(stage 1 1 epoch lr 1e-4/1e-3, stage 2 2 epoch 5e-5/5e-4), 코드 없음. 풀 83,827행 판은 공개 안 됨(공개는 75,783행 판) | stage 1 83,827 × 0.91 ~ 1.34 = 21 ~ 31h | **닫음**: (ii) 없음, (iv) 넘음 |
| 7 | q25_14 (`Q25_14`) | 같은 데이터셋 `lora_qwen25_14b` · 10-23 · CC BY-SA 4.0 | Qwen2.5-14B 32층, 전체 학습 하나 | w 1.0 / 10.5 + twin 0.35 | 없음(글 "0.569") | 노트북 글 | stage 1 35k × 0.96 ~ 1.42 = 9.3 ~ 13.8h, 정직 비교용 5 fold + 전체면 더 큼 | **닫음**: (ii) 없음. **반대 근거가 바로 이 칸**(토론 753177: 다시 학습 OOF 0.569 → 0.605인데 교체 LB 0.651 → 0.647) |
| 8 | deb (`DEB`) | 같은 데이터셋 `deberta_v3_large` · 10-23 · CC BY-SA 4.0 | DeBERTa-v3-large 전체 미세조정(435M), 전체 학습 하나 | w 1.0 / 10.5 | 없음(글 "0.546") | 노트북 글(stage 1 2 epoch × 61,486행 lr 1.5e-5/1e-3, stage 2 3 epoch 1e-5/5e-4, max 384, 마지막 층 평균), 코드 없음 | stage 1(풀만, fold 공유) 123k 행·회 × 0.05 ~ 0.08 s = 1.7 ~ 2.7h + stage 2 6회 약 40k 행·회 0.6 ~ 0.9h = **2.3 ~ 3.6h**(추정: 6 × 435M × 384토큰 ≈ 1 TFLOP/행, T4 fp16 효율 20 ~ 30%) | **닫음**: (ii) 없음(전체 학습 하나, 공개 OOF 없음). (iii)·(iv)는 됨. 기대도 작음(몫 ≈ 0.095 × 단독 +0.02 → LB +0.001 안팎, 추정). 반대 근거: 753177 HALX2158 ModernBERT 더하기 −0.004 |
| 9 | OQ1 | `nuridudak/ntl-q14-lora` · 10-23 · other | Qwen3-14B-Base 27층 | **0**(셀 8에서 찾아 출력만 함. `MODELS`에 없음) | — | — | — | **닫음**: 몫 0 |
| 10 | GSQ-27B (`GSQ_ASSETS`) | lightningv08 assets `gsq120k-trained` · 12-08 조회 판 · Vladislav Lavrentev(lightningv08) · Apache 2.0(sources.md) | Qwen3.8-27B GSQ3, 끝 8층 LoRA(64층 다 돎) | gsq_share 0.0325 | **없음**(`COMPLETE.json`: `official_OOF_available false`, `official_holdout_rows 0`) | 메타(외부 119,899 + 공식 2 epoch, 6,962 업데이트, 학습 39,205초(기기 모름))만, 코드 없음 | 125,297행 × 약 1.7 ~ 3.3 s(27B 실측, 끝 8층만 역전파라 아래 끝 낮춤, 추정) = 59 ~ 115h | **닫음**: (ii) 없음, (iv) 넘음, 구조도 우리 K2와 다름(20-H1) |
| 11 | prefit 코어 svc4·tfidf·distort (`PREFIT`) | assets `ntl666-prefit` 조각 | SVC·로지스틱 | **0**(`--svc_w 0 --tfidf_w 0 --distort_w 0`, FAST_COMMIT 미리보기에만 씀) | — | — | — | **닫음**: 몫 0 |
| 12 | PB-115 머리 (`PB115_DIR`) | `lumibee/ntl-prefixb-full-115` · 11-24 · LumiBee · CC0 | LR + LGB(3-seed) on 115 특징 | V1 GLM 큐 순위(hybrid alpha 0.50) | 커널이 셀 9에서 자체 OOF를 만듦 | — | — | **닫음**: 바꿀 학습 가중치가 없습니다. 머리는 실행마다 커널 안에서 train 특징으로 다시 맞춥니다(셀 29·31 `fit_and_predict_pb115`). 고정 입력은 train 쪽 GLM 우도 특징표뿐이고, 다시 만들려면 GLM 조각 395.7 GB를 돌려야 합니다 |
| 13 | Open Pool·extra matched (`POOL`, `EXTRA`) | `blkbeansoymilk/ntl-open-pool-v20`(우리 사본) | 데이터 | — | — | — | — | 대상 아님(학습 칸 아님. pool 판 바꾸기는 R47·R51로 닫힘) |
| 14 | 베이스 B8·B14·B25_14·BL·NATIVE_BASE, 묶음 임베딩(`group_embed`) | Kaggle Models 공식 | 사전학습 몸통 | — | — | — | — | 대상 아님(학습 안 한 몸통) |

## 결론
- **통과 칸: native Q8 하나**(H2). 새로 통과한 칸은 0입니다. → **"A 안 다시 학습 길은 native 하나"**.
- 닫는 이유는 칸마다 같은 꼴입니다. native 말고는 **어느 칸도 공식 fold와 맞는 공개 OOF가 없습니다**(ii).
  - fold 어댑터가 있는 칸(q14v5·q8v5·ll8v5)은 fold 나눔을 모릅니다.
  - 나머지 칸(OQ4·N14B·q25_14·deb·GSQ)은 전체 학습 어댑터 하나뿐입니다.
  - 그래서 "다시 학습한 칸 − 공개 칸"을 같은 행에서 정직하게 잴 수 없습니다(R47).
- R52: 통과 칸이 없어 학습 행을 새로 고르지 않았습니다. 판 22 ystsuji 행은 어디에도 쓰지 않았습니다.
- 12-11 사라지는 쿼터 0.86h: **이 카드가 낼 탐침은 없습니다**(통과 0 → 빌드 안 함, design 규칙).

## 3. 규칙 밖 메모 (S1 참고, 빌드 안 함)
- (ii)를 바꿀 수 있는 유일한 싼 길은 **v5 어댑터 fold 확인 탐침**입니다(sources.md 3장 B0 방법).
  - 방법: q8v5_f0..f4를 train 2,699행에 추론합니다. fold k 어댑터가 유독 낮은 행이 그 어댑터가 안 본 fold입니다.
  - 시간(추정): 8B 24층 추론 0.12 ~ 0.17 s/행 × 13,495 = 0.45 ~ 0.64h. 0.86h 안에 듭니다.
  - 얻는 것: q8v5·ll8v5(·q14v5)의 공개 OOF를 다시 만들 수 있으면 3번·4번이 (ii)를 채웁니다. warm-start 5.6 ~ 9.3h는 (iv) 안입니다.
  - 기대값은 작습니다(추정). 몫 2.0/10.5 ≈ 0.19, 같은 계열 반대 근거 753177. q14v5 기대 +0.0005(H2)보다 작거나 비슷합니다.
  - 권고: **내지 않음**(빈 칸은 손실이 아님, R47). S1이 0.86h를 정보 얻기에 쓰겠다면 이 탐침이 후보입니다.
- deb는 (iii)·(iv)가 되고 2.3 ~ 3.6h로 쌉니다. 다만 공개 OOF가 없습니다.
  - 정직 비교를 하려면 "레시피 복제 5 fold(대조)"와 "우리 데이터 5 fold"를 둘 다 학습해야 합니다(약 4.6 ~ 7.2h, 추정).
  - 대조가 공개 칸과 같은 가중치가 아니므로 R51 뜻("그 칸을 다시 학습")에서 한 걸음 벗어납니다. 기대도 +0.001 안팎이라 길로 올리지 않습니다.
