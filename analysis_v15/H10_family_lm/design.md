# 실험 v15-H10 설계: 라벨 가문의 작은 공식 오픈 모델 우도 특징 — 소표본 선별

작성: T1 "실험 v15-H10" (task_f6121dab5738, dispatch ctx_3964b9baaaff, 상위 S1 ctx_e33261833b1a), 2026-12-06 05:47 KST.
**결과 전에 커밋합니다.** 1 ~ 8장은 커널 출력·특징·평가 값을 보기 전에 적었고 뒤에 바꾸지 않습니다. 결과는 `result.md`에 적습니다.
학습한 신경망 가중치는 없습니다(동결한 공식 모델의 순전파만). **제출하지 않습니다.** 판정은 S1이 합니다.

## 1. 한 줄과 바꾸는 것

- 한 줄: **라벨 가문마다 그 가문의 공식 오픈 모델(GLM-4 ↔ glm, Qwen3 ↔ qwen, gpt-oss ↔ gpt)로 지문 앞 256토큰의 토큰별 log 확률·순위·엔트로피 통계를 나란히 재서, 이 특징의 18라벨 LR 확률을 넷째 분기로 더하면 v15 블렌드 뒤에 이득이 남는지 싸게 고른다.**
- 바꾸는 요소 하나: **넷째 분기 = 가문 모델 우도 통계 LR**(`ntl_eval.py --mode add`, 몫은 lora에서). n-gram·4B LoRA·DeBERTa·게이트·G2·Sinkhorn은 그대로.
- 닫힌 계열과 다른 점: v12-H8(Qwen3-4B **하나**의 통계 26개, SK +0.0000)·v14-H16(라벨별 미세조정 1.7B 우도비, gem 쌍 AUC 0.5813)은 가문과 무관한 모델 하나였습니다. 이번은 **가문마다 그 가문의 공식 모델**을 나란히 놓아 "어느 가문 모델이 이 글을 더 그럴듯하게 보나"를 봅니다. 그래서 "Qwen 하나만" 대조(2.4)를 같이 잽니다.
- 기대 이득(S1 카드, 추정): +0.000 ~ +0.006, 근거 약함.

## 2. 외부 가중치, 데이터, 특징

### 2.1 외부 가중치 (개발사 공식 범용 모델만, 사용자 결정 12-05)

| 가문 | 모델 | 출처·revision | 받는 곳 | 형식 |
|---|---|---|---|---|
| qwen | `Qwen/Qwen3-8B-Base` | HF revision `49e3418fbbbca6ecbdf9608b4d22e5a407081db4` (Apache-2.0) | Kaggle Models `qwen-lm/qwen-3/Transformers/8b-base/1`(공식, 허용 목록에 있음) | fp16 |
| glm | `zai-org/GLM-4-9B-0414` | HF revision `645b8482494e31b6b752272bf7f7f273ef0f3caf` (MIT, gated 아님) | 커널 안에서 HF `snapshot_download(revision=…)` | fp16 (유한하지 않으면 bf16로 한 번 다시) |
| gpt | `openai/gpt-oss-20b` | HF revision `6cee5e81ee83917806bbde320786a8fb61efebee` (Apache-2.0, gated 아님) | 커널 안에서 HF, `original/` 폴더 뺌 | 공식 MXFP4 그대로(전문가 층), 나머지 bf16 |
| gemini | `google/gemma-3-12b-pt` | HF revision `295efb63…` | **건너뜀**: Kaggle Models 파일 목록 403(우리 계정 Gemma 라이선스 미동의), HF gated=manual, 서버에 HF 토큰 없음. S1에 알림(msg_201acb9ddccd) → S1 답 "기본값대로 셋으로"(msg_fc2c97abe7a1). 동의가 오면 Gemma 단계만 같은 커널 틀로 따로(남은 GPU 승인 안에서) | — |

- safetensors 파일마다 HF가 낸 sha256(LFS)을 `hf_manifest.json`에 적었습니다(이 폴더). 커널이 받은 파일의 sha256을 계산해 같은지 봅니다. GLM·gpt-oss는 다르면 그 모델을 쓰지 않습니다. Qwen은 Kaggle 사본이라 다르면 적기만 합니다(Kaggle 공식 사본).
- 제3자 GGUF·양자화판·미세조정판은 쓰지 않습니다. 과제용(AI 글 탐지) 모델도 없습니다. GLM-4-9B-0414와 gpt-oss-20b는 개발사가 낸 범용 대화 모델입니다(과제용 미세조정 아님).
- 커널 `model_sources`는 `qwen-lm/qwen-3/Transformers/8b-base/1` 하나, `dataset_sources`는 우리 계정 둘(`ntl-h41-proxy`, `ntl-v15-r7-proxy-data`, 본문만 씀). 남이 학습한 가중치 없음. HF 모델 두 개는 인터넷으로 받습니다(그래서 커널은 `enable_internet: true`).

### 2.2 데이터

| 표본 | 행 | 쓰는 곳 |
|---|---|---|
| OOF = `train.csv` 전부 | 2,699 | 특징 LR(prompt로 묶인 커널 fold 5개, `analysis_v4/oof_v4.npz`의 `fold`; 프롬프트 150개가 모두 한 fold에만 있음을 확인함) → `ntl_eval.py` |
| 넓힌 대리 B = H41 2,700 + R7 새 3,595 | 6,295 | 대리 전이(5장). 순서·묶음 키는 `out/v15/H3n/proxy_ds/h3k_proxy_saved.npz`(md5 4bd31110…, 읽기만)와 R7 고친 프롬프트 키 |

### 2.3 "프롬프트 조건부 판"은 하지 않음
- `train.csv`에는 `prompt_id`만 있고 프롬프트 본문이 없습니다. `test.csv`는 `id`, `text`뿐입니다. 숨은 test에서 계산할 수 없는 특징이라 스펙의 조건부 판은 하지 않습니다(S1 확인, msg_fc2c97abe7a1).

### 2.4 토큰 값과 특징 (모델마다 같은 식)

- 입력 = 앞 토큰 + `tok(text, add_special_tokens=False)[:256]`. 앞 토큰: `tok("", add_special_tokens=True)`가 비어 있지 않으면 그것(GLM의 `[gMASK]<sop>` 같은), 비어 있으면 `bos_token`, 없으면 `<|endoftext|>`(Qwen은 v12-H8과 같음), 그것도 없으면 `eos_token`. 쓴 앞 토큰을 로그에 적습니다.
- 텍스트 토큰 x_1 … x_n(n ≤ 256)마다, 위치 t−1의 logits를 float32로 바꿔 전체 어휘 log_softmax: lp = log p(x_t), H(엔트로피), V(Σ p (log p + H)²), r(순위, 1 = 1위), m(최대 확률), ws(단어 시작 토큰). 식은 `analysis_v12/H8_lm_stats/lm_tokens.py`의 `token_values` 원문을 그대로 옮깁니다.
- 배치: 길이로 정렬해 토큰 예산 4,096 안에서 묶고 오른쪽 패딩 + attention mask(v12-H8과 같음).
- 재현 점검 R2(v12-H8과 같음): 앞 20개 지문에서 배치 계산 mean lp와 `model(labels=)`의 −loss(지문 하나씩)의 최대 차이 ≤ 2e-3(fp16) / ≤ 2e-2(MXFP4·bf16, 낮은 정밀도). 넘으면 그 모델은 쓰지 않습니다.
- 행마다 특징: `analysis_v12/H8_lm_stats/h8lib.py`의 `lm_feats`(앞 8토큰을 뺀 토큰의 통계 **26개**, 이름 고정: lp 평균·표준편차·분위수 6개, 엔트로피 평균·표준편차·중앙값, mean(lp + H), Fast-DetectGPT 판정량, V 평균, top-1·5·10 비율, 순위 > 100 비율, log 순위 평균·표준편차, 최대 확률 평균, 실제 토큰 확률 평균, lp < log 0.01 비율, 뒤 − 앞 절반 lp, 단어 시작 토큰 lp 평균·top-1 비율). 모델 M개면 26 × M개를 옆으로 붙입니다. NaN(단어 시작 토큰 없음)은 fold 밖 행의 중앙값으로 채웁니다.
- 모델 사이의 차이(예: lp 평균 GLM − Qwen)는 따로 만들지 않습니다(표준화 뒤 선형 LR이 같은 것을 배움).

### 2.5 LR (고정값, 고르지 않음)
- fold k마다 fold 밖 행으로 `StandardScaler` → `LogisticRegression(C = 1.0, max_iter 5000)`(v12-H8 `lr_oof` 원문) → fold k 행의 log 확률. 이것이 후보 OOF 로짓(2,699 × 18, `ids`·`y`·`fold` 포함)입니다.
- 이름: **FAM** = 측정한 가문 모델 전부, **QW** = Qwen3-8B 하나만(v12-H8 꼴의 대조, 보고만), 그리고 모델마다 하나씩(보고만).
- 대리 행 확률: 2,699행 전부로 한 번 맞춘 LR(같은 C)로 대리 행을 예측합니다.

## 3. 커널 (Kaggle T4 × 2, 비공개, 제출 안 함, GPU 승인 3시간)

- 커널 `blkbeansoymilk/ntl-v15-h10-famlm`, `enable_internet: true`, `machine_shape: NvidiaTeslaT4`(두 장). 노트북은 `make_h10_kernel.py`가 `famlm.py`(토큰 값 계산 원문)로 만듭니다. 서버 CPU smoke(작은 무작위 Qwen3·GLM4 꼴 모델)가 같은 코드를 돌립니다.
- 순서: Qwen3-8B(Kaggle 입력) → GLM-4-9B → gpt-oss-20b. HF 받기·sha256은 커널 시작 때 백그라운드로 시작해 Qwen 계산과 겹칩니다(디스크가 모자라면 하나씩).
- 모델마다 **OOF 2,699행 먼저, 그다음 대리 6,295행.** 모델은 `device_map="auto"`로 두 장에 나눠 올립니다(8B fp16 16.4GB는 한 장에 안 들어감).
- gpt-oss-20b: 공식 MXFP4로 올라가고 모든 파라미터가 GPU에 있을 때만 씁니다(transformers가 bf16로 풀어 CPU로 넘기면 건너뜀). `kernels` 패키지가 없으면 pip로 설치를 한 번 시도합니다. T4에서 안 되면 Colab A100(S4, 1시간 안, H8·H9가 두 줄을 잡고 있어 빈 때만)이고, 그것도 안 되면 **둘(GLM·Qwen)로 판정**하고 적습니다.
- **시간 규칙(미리 적음)**: 커널 경과 시각 기준. 모델 단계는 "경과 + 그 모델 예상 시간 ≤ 2.80시간"일 때만 시작합니다(예상 = 앞 모델의 실측 초/토큰 × 크기 비, gpt-oss는 처음 100행 실측). 배치 사이에 2.85시간을 넘으면 그 모델의 남은 행을 NaN으로 두고 저장한 뒤 다음으로 갑니다. 그래서 커널 전체가 **3시간 안**입니다. 대리 행이 모든 모델에서 다 안 되면 5장은 모든 모델이 끝낸 행만 씁니다.
- 출력: 모델마다 `famlm_<모델>.npz`(토큰 값: ids, offsets, lp, H, V, r, m, ws, tok, n_tok, 앞 토큰, sha, dtype, R2, 초), `h10_report.json`(환경, sha256 대조, 단계별 시간, 초/행), 로그. 끝 표시 `== H10 DONE ==`, 실패 `== H10 FAIL ==`.
- 예상 시간(추정): 8B 급 T4 순전파 약 0.15 ~ 0.25초/행(R7 8B 18층 384토큰 0.127초/행에서 층·토큰 수로 셈) → 8,994행 모델당 25 ~ 40분. Qwen·GLM 합 약 1.2시간, gpt-oss 약 0.3 ~ 1.0시간, 받기·올리기 약 0.3시간. 합 **약 1.8 ~ 2.5시간**.
- CPU: 특징·LR·평가 약 20분(expq cpu 1건). smoke는 1GB·5분 안이면 직접, 넘으면 expq.

## 4. 선별 (ii) OOF — 판정 입력 (미리 적은 숫자)

- 주 지표: `tools/eval/ntl_eval.py --cand FAM=… --mode add --w 0.1,0.2,0.3 --take lora`(게이트 입력 base)의 **nested SK Δ 대 V11**(0.6446), 프롬프트 150개 paired bootstrap 구간, 고침·망침, f, **작은 묶음 경로 Δ**.
- **띄움**: nested SK Δ ≥ **+0.007** 이고 작은 묶음 경로 Δ > 0 → 본 학습/통합 카드로(커널 시간 셈 6장과 함께). 이때 95% 구간 아래 끝 > 0이면 공통 틀의 "채택 후보", 아니면 "띄움(구간 0 포함)"으로 적습니다.
- **묶음 후보**: +0.003 ≤ nested SK Δ < +0.007 (잡음 안).
- **기각, "가문 우도" 계열 닫음**: nested SK Δ < +0.003. 단 측정한 가문 모델이 **셋 미만**이면 "기각(부분: 측정한 가문 n개)"로 적고 빠진 가문(gemini, 필요하면 gpt)은 닫지 않습니다.
- 함께 보고(판정 안 바꿈):
  - **E1 위 더하기**: lora 자리를 E1 판독기 앙상블(4B v9 `analysis_v10/oof_v10.npz:lora_logits` + H3m 두 시드 평균 `out/v15/H3/s1042/oof_mean2.npz:oof`, 각자 `best_t` 온도의 log 확률을 **0.5 / 0.5 고정**으로 평균해 다시 정규화)로 교체한 구성에 FAM을 `--cand2 … --w2 0.1,0.2,0.3`(nested, 몫 0 포함)으로 더함. 값: 대 V11 nested SK Δ, 그리고 **(E1 + FAM) − E1**을 `ntl_eval`의 `Base.delta`(같은 bootstrap)로. 섞은 판독기는 `e1mix.py`가 만들고 `--cand`로 넣습니다(`--readers`는 아직 커밋 전 기능이라 쓰지 않음).
  - QW 하나만, 모델 하나씩의 같은 줄(가문을 나란히 놓은 몫 = FAM − QW).
  - 18라벨 LR 단독 OOF BA, 기준 세 분기와의 1순위 다름.

## 5. 선별 (i) 쌍 AUC와 (iii) 대리 전이 (보고, 판정 안 바꿈)

### (i) 쌍 AUC (`h8lib.pair_lr_auc`: 두 라벨 행만으로 fold 밖 이진 LR, C 1.0 → AUC)
- H22 네 쌍: gem(gemini-3.7·3.8), glm(glm-5.3·flash), fg53(claude-fable-5·glm-5.3), fgfl(claude-fable-5·glm-5.3-flash). 비교: v12-H8 LMS 0.5740 / 0.5112 / 0.5468 / 0.5781, v14-H16 gem 0.5813.
- 가문 안: gemini 4개의 6쌍, gpt 6개의 15쌍 평균·최소·최대, glm 1쌍.
- 가문 대 가문(이진 LR, 가문 라벨로 묶음): gemini 대 gpt, gemini 대 glm, gpt 대 glm, gpt 대 claude, glm 대 claude.
- 학습 없는 점수 AUC: 두 가문 모델이 모두 있으면 "lp 평균(가문 A 모델) − lp 평균(가문 B 모델)"로 줄 세운 AUC(예: gpt 대 glm = gpt-oss − GLM).
- 모든 줄을 FAM과 QW로 나란히 적습니다.

### (iii) 대리 전이 (넓힌 대리 B 6,295행)
- 경로: v15 경로(저장된 n-gram·4B fold 평균·DeBERTa → 게이트 → G2 중심화 → Sinkhorn) 대 **v15 + FAM 더하기 w\***. w\* = OOF nested에서 다섯 fold가 가장 많이 고른 몫(같으면 작은 쪽). FAM 온도는 OOF에서 `best_t`. 게이트 입력은 기준 세 분기(ntl_eval base와 같음).
- 계산: H3n 커널 노트북 사본(`analysis_v15/R15_h3m_proxy/ref/ntl-v15-h3n.ipynb`, md5 32d255d0…)의 셀 원문 `h3k_gate_path`·`h3k_final_path`를 exec(R15 `r15_eval.py` 방식). 배선 점검: v15 경로 게이트 뒤 1순위 = 저장 G3(다른 행 0), 끝 1순위가 저장값과 다른 행 ≤ 0.2%.
- bootstrap: `tools/eval/proxy_boot.py`의 `paired_group_boot`, R7 고친 프롬프트 키, 2,000회.
- 미리 적은 해석: P(Δ > 0) ≥ 0.90 "대리로 넘어감" / ≤ 0.10 "안 넘어감" / 사이 "못 가림". 띄움이어도 "안 넘어감"이면 보고 첫 줄에 경고로 적습니다(판정은 S1).

## 6. 띄움일 때 통합 커널 시간 셈
- 숨은 test(약 4,000행, R5 가정)에서 모델 M개 순전파 = 실측 초/행 × 4,000 + 모델 올리기 실측. 여기에 판독기 앙상블 커널(4B + 8B, R5 실측 1.29시간 + H3s 실측이 있으면 그 값)을 더해 **≤ 9시간**인지 적습니다. 띄움이 아니어도 실측 초/행은 적습니다.

## 7. 삭제 (판정 입력이 나온 뒤)
- 지움: smoke 산출물(`out/v15/H10/smoke/`), 커널 안에서만 쓴 임시 파일(서버로 안 받음).
- 남김: 토큰 값 npz, 특징 npz, 후보 OOF 로짓 npz, 대리 확률, 로그, 커널 출력, result.md.

## 8. 실행 일지
- 05:4x S1에 Gemma 라이선스 상태 보냄 → "기본값대로 셋" 답 받음.
