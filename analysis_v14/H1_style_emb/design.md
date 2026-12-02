# 실험 14-H1 설계: 동결 문체 임베딩(StyleDistance) LR 분기를 v11 블렌드에 섞기

작성: S2 "실험 설계 v14-H1" (dispatch ctx_57f10c0414db), 2026-12-02. 상위: S1 "가설 제안" (v14, ctx_e33261833b1a). 출처: 자체(새 아키텍처).
**실행 전에 쓴 문서입니다. 7장의 판정 기준과 3·4장의 고정값(모델·리비전, 풀 표본, C, w, 학습 가중치)은 결과를 본 뒤 바꾸지 않습니다.**

## 1. 가설과 바꾸는 요소

- 가설: 지금 세 분기(n-gram v8, LoRA v9, DeBERTa H4)는 모두 내용과 문체를 함께 배웁니다. **저자 식별용으로 대조 학습된 문체 임베딩**(같은 문체를 가깝게, 내용은 무시하도록 학습된 인코더)을 동결해 쓰고, 그 위의 작은 LR 분기를 v11에 섞으면 기존 분기와 **오차가 덜 겹쳐** 게이트 + Sinkhorn(SK) OOF와 G2 test 경로가 오릅니다.
- 바꾸는 요소는 **동결 문체 임베딩 + LR 분기 하나를 블렌드에 더하는 것** 하나입니다. 세 분기, 분기별 온도, 블렌드 비(0.6 / 0.2 / 0.2), 회사 게이트, G2 γ(n_c), Sinkhorn(ρ 0.35)은 v11 그대로입니다.
- 섞는 방식은 v12-H8·H10·H12와 같은 틀(`MIX = 0.9 · BLEND + 0.1 · M` → 회사 게이트)입니다. 그래서 숫자를 바로 비교할 수 있습니다.

## 2. 모델 선택 (고정)

| 후보 | 라이선스 | 가중치 형식 | 원격 코드 | 판단 |
|---|---|---|---|---|
| **`StyleDistance/styledistance`** | **MIT** (모델 카드 `license: mit`) | `model.safetensors` | 없음 (`RobertaModel`, sentence-transformers 평균 풀링) | **고름** |
| `AnnaWegmann/Style-Embedding` | 카드에 라이선스 없음 | `pytorch_model.bin` (pickle) | 없음 | 라이선스가 적혀 있지 않아 대회 규칙(공개·무료 외부 모델) 판단이 어렵습니다. 뺍니다 |
| `rrivera1849/LUAR-MUD` | Apache-2.0 | safetensors | **있음** (`auto_map` → `model.py`, `config.py`) | `trust_remote_code`가 필요해 뺍니다 |
| `StyleDistance/mstyledistance` | MIT | safetensors | 없음 | 다국어(XLM-R)판입니다. 지문이 영어라 영어판을 씁니다 |

- 고른 모델: `StyleDistance/styledistance`, **리비전 `b7df5f0b0480773c097ba3121d83ca32b71015ca`** 고정. RoBERTa-base(125M), 768차원, 평균 풀링, `max_seq_length` 512.
- 학습 데이터(모델 카드): 합성 평행 데이터 SynthSTEL(같은 내용, 문체 40가지를 바꾼 짝)과 Wegmann의 Reddit 저자 데이터를 함께 써서 대조 학습했습니다. 그래서 내용과 분리된 문체 표현을 목표로 합니다(Patel et al. 2025, arXiv 2410.12757).
- 받는 파일(가중치와 설정만): `config.json`, `model.safetensors`, `tokenizer.json`, `tokenizer_config.json`, `special_tokens_map.json`, `vocab.json`, `merges.txt`, `modules.json`, `sentence_bert_config.json`, `1_Pooling/config.json`, `README.md`(라이선스 기록). `.py` 파일은 받지 않습니다.
- 받은 뒤 점검(F1): `config.json`에 `auto_map`이 없고 `architectures == ["RobertaModel"]`, `1_Pooling/config.json`이 `pooling_mode_mean_tokens: true`, 받은 폴더에 `.py`·`.bin`·`.pkl`이 없음. `model.safetensors` sha256을 로그에 적습니다.
- 계산은 `transformers`의 `AutoModel`·`AutoTokenizer`(`trust_remote_code` 쓰지 않음, `use_safetensors=True`)와 손으로 쓴 평균 풀링입니다. sentence-transformers는 설치하지 않습니다.

## 3. 임베딩과 데이터 (고정)

### 3.1 지문

| 묶음 | 행 수 | 정의 |
|---|---|---|
| train | 2,699 | `data/name-that-llm/train.csv`의 `text`, `analysis_v10/oof_v10.npz`의 `ids` 순서 |
| 풀 표본 | 36,000 (라벨당 2,000) | `analysis_corpus/common.py`의 `load_pool()`(라벨 18개, train과 정규화 텍스트가 같은 지문 제외: 노트북과 같은 필터) → `sample_pool(pool, 2000, seed=0)`(match_weight 비례, 노트북과 같은 논리). 라벨마다 2,000개 이상 있습니다(가장 적은 gemini-3.7-flash 3,541행). 풀의 `flag_near_train_prompt`·`flag_train_prompt_regen`은 전체에서 0행입니다(설계 전 확인) |
| 공개 test | 3 | `data/name-that-llm/test.csv` (셀 동작 점검용) |

- 풀 표본은 실험 전에 고정합니다: 표본 행의 풀 `id`, `model`, `text` sha1을 `out/v14/H1/pool_sample.parquet`에 저장하고, 임베딩은 이 파일 순서를 따릅니다.

### 3.2 임베딩

- `tokenizer(text, truncation=True, max_length=512, padding=True)`, `model(**batch).last_hidden_state`를 attention mask로 평균 → 768차원 float32. 정규화하지 않은 값을 저장합니다.
- CPU, `torch.set_num_threads(4)`, `model.eval()`, `torch.inference_mode()`, 배치 32, 토큰 길이로 정렬해 배치를 만들고 원래 순서로 되돌립니다.
- 512 토큰에서 잘린 행 수를 셉니다(train 최장 약 1,900자라 0행으로 예상, 추정).
- 저장 `out/v14/H1/se_emb.npz`: `train_ids`, `X_train`(2,699 × 768), `pool_ids`, `y_pool`, `X_pool`(36,000 × 768), `test_ids`, `X_test`(3 × 768), `n_trunc_train`, `n_trunc_pool`, `revision`, `safetensors_sha256`, `torch_version`, `transformers_version`.
- 비용(추정): RoBERTa-base CPU 4스레드에서 약 15~45분(약 3.9만 행). 메모리 2~3GB.

### 3.3 LR 분기 (고정)

- 입력 전처리: 행마다 L2 정규화(문체 임베딩은 코사인 기준으로 학습됨) → fold 학습 행으로 `StandardScaler`.
- fold k마다(`analysis_v4/oof_v4.npz`의 `fold`, `h1lib.load_base()["folds"]`): 학습 = **fold 밖 train 행(가중치 12) + 풀 표본 36,000행 전부(가중치 1)**, 예측 = fold k train 행. train 가중치 12는 v8 n-gram 분기(풀 표본 + train 가중치 12)와 같습니다. 풀은 라벨마다 같은 수라 라벨 균형 가중치는 따로 주지 않습니다.
- `LogisticRegression(C=1.0, max_iter=3000)`(lbfgs, 다항 18라벨), `sample_weight`로 위 가중치. fold k 행에 `predict_log_proba`.
- 온도: `T_M = h1lib.best_t(LR OOF log 확률, y)`, `M = h1lib.lsm(LR OOF log 확률, T_M)`.
- 섞기: `MIX = (1 − w) · BLEND + w · M`, **w = 0.1 고정**. 그다음 회사 게이트를 v11 그대로(`Blend.gate(MIX)`). 게이트의 회사별 특화 LR 입력에는 M을 넣지 않습니다.
- 코드는 `analysis_v12/H12_rep_tail/`의 `h12lib.py`, `h12_eval.py`, `sim_h12.py`, `run_h12.sh`를 **복사해** 피처 입력과 풀 행 처리만 바꿉니다(import 금지). `h1lib`(analysis_v12/H1_blend_w)·`h7lib`(analysis_v12/H7_trio_stylo)·`analysis_corpus/common.py`는 import만 합니다.

## 4. 군 (고정)

| 군 | M | 역할 |
|---|---|---|
| **BASE** | 없음: v11 gate(BLEND) | 기준 |
| **SES** | 문체 임베딩 768, train + 풀 (3.3) | **판정군** |
| SER | SES와 같고, 임베딩을 길이에서 뺀 잔차로: fold k마다 학습 행(train + 풀)으로 차원마다 OLS `x_j ~ 1 + logwc + lognc`(L2 정규화 뒤, Scaler 전), 모든 행에 잔차 적용 | 길이 아닌 몫 (C5). logwc = log(단어 수, `[A-Za-z’']+`), lognc = log(문자 수) |
| SET | 문체 임베딩 768, train만 (풀 없음, 가중치 1) | 참고: 풀 몫 |
| STYP | 문체 통계량 27개(`features.feats`, log1p, h7lib), train + 풀, 같은 가중치·Scaler·LR | P0 비교 기준(같은 데이터) |
| STY | 문체 통계량 27개, train만 | 참고 (v12-H12 STY와 같아야 함, R9) |
| 참고 w 표 | SES에서 w ∈ {0.05, 0.1, 0.2, 0.3}, nested w(4개 fold SK로 고름) | 판정에 안 씀 |
| 참고 C 표 | SES에서 C ∈ {0.01, 0.1, 1.0} (w 0.1) | 판정에 안 씀 |

- DeBERTa: **판정 = H4**(`out/v11/H4/ntl_deb_v11h4_oof.npz`). 가드 = C0(`out/v11/H4/c0/ntl_deb_v11c0_oof.npz`), 참고 = v10(`oof_v10.npz`의 `deb_logits`). M은 그대로 두고 블렌드·게이트만 그 DeBERTa로 다시 계산합니다(BASE·SES만).

## 5. 지표

### 5.1 사전 점검 P0 (블렌드보다 먼저 봄)

**(a) 단독 성능**
- 18라벨 M 단독 OOF BA(argmax): SES, SER, SET, STYP, STY. 우연 수준은 1/18 = 0.056입니다.
- 쌍 AUC: docs/08 8쌍 각각, 두 라벨 행에서 `M[:, A] − M[:, B]`로 줄 세운 AUC(라벨 A = 1). `pair_v10_v11.py`의 `pair_stats`와 같은 정의입니다.
- **목표 4쌍**: claude-fable-5 · glm-5.3-flash(v11 게이트 뒤 상호 오답 57), claude-fable-5 · glm-5.3(58), glm-5.3 · glm-5.3-flash(70), gemini-3.7-flash · gemini-3.8-flash(86).

**(b) 오차 겹침** (v11 = BASE의 SK 예측 argmax, 2,699행)
- 비교 분기: NG(n-gram v8), LoRA(v9), DEB(H4), 각각 `Blend.L`의 온도 뒤 log 확률의 argmax. 그리고 SES, SER, SET, STYP. 참고로 v12에서 효과가 없던 바깥 분기 `out/v12/H12/rt_oof.npz`의 `M_RTS`(반복·꼬리 21개), `out/v12/H8/lm_oof.npz`의 `M_LMS`(LM 통계)도 같은 표에 넣습니다.
- 분기 b마다:
  - **구제율** R_b = P(b 맞음 | v11 SK 틀림) — v11 SK 오답 중 b 단독이 맞히는 비율.
  - **겹침 비** ρ_b = P(b 맞음 | v11 SK 틀림) / P(b 맞음 | v11 SK 맞음). 오차가 v11과 완전히 겹치면 0, 서로 독립이면 1입니다(무작위 분기도 1이라 (a)의 단독 성능과 함께 읽습니다).
  - **1순위 불일치율**: b argmax ≠ v11 SK argmax인 행 비율, 그리고 b argmax ≠ v11 BLEND(게이트 전) argmax인 행 비율.
  - 정답 log 확률 상관: Spearman(b의 log p(y), BLEND의 log p(y)).
  - 같은 표를 목표 4쌍 행(두 라벨 중 하나가 정답인 행)으로도 냅니다.
- NG·LoRA·DEB는 v11 블렌드 안에 들어 있어 ρ가 낮게 나오는 쪽으로 치우칩니다. 그래서 바깥 분기(RTS, LMS, STYP)도 함께 적습니다.

**(c) 내용 분리 점검 (참고)**
- train에서 L2 정규화한 SES 임베딩의 평균 코사인: 같은 프롬프트·다른 모델 / 같은 모델·다른 프롬프트 / 둘 다 다름. 문체 임베딩이라면 둘째가 첫째보다 커야 합니다(추정). 판정에 쓰지 않습니다.

**P0 규칙 (실험 전 고정). 하나라도 거짓이면 블렌드 결과를 보지 않고 기각합니다.** (5.2 이후는 같은 작업에서 계산하더라도 판정에 쓰지 않습니다.)

| # | 조건 | 기준 |
|:-:|---|---|
| P0-1 | SES 단독 OOF BA | ≥ 0.200 (우연 0.056의 약 3.6배. 참고: v12-H12 STY 0.2997, RTS 0.1208) |
| P0-2 | 목표 4쌍 쌍 AUC 평균: SES vs STYP(같은 train + 풀, 같은 LR) | SES ≥ STYP |
| P0-3 | 겹침 비 ρ (전체 2,699행) | ρ_SES > max(ρ_NG, ρ_LoRA, ρ_DEB) |

### 5.2 OOF (v12-H12 h12_eval.py 방식)

- **SK (주) = 게이트 + Sinkhorn OOF BA**: gate(MIX) → `sinkhorn_balance`(ρ 0.35, n_iter 10, damping 0.5, OOF 2,699행 전체, h1lib) → argmax. v11(BASE) 값 0.6446.
- M1 = 블렌드(게이트 전) BA, M2 = 게이트 뒤 BA(v11 0.6420).
- Δ: 같은 행에서 짝지은 BA 차이. 95% 구간과 P(Δ > 0)는 프롬프트 150개 단위 paired bootstrap 1,000회(rng seed 0, h12_eval.py와 같은 BOOT 생성 순서). fold 부호: fold별 BA 차이 > 0인 fold 수.
- **G2 test 경로**: `sim_h12.py`를 복사해 군만 BASE · SES · SER로(M은 `out/v14/H1/se_oof.npz`, w 0.1). 시나리오 17개, 난수 규칙, Δ̄(P 6개 m18, m12, m9, m6, m3, mvar 평균 Δ의 평균), P 7개(+ imb) 시나리오 평균 Δ의 최솟값, bootstrap은 그대로입니다.
- **8쌍 지표**: `pair_stats`(옮겨 씀)로 게이트 뒤 점수와 SK 점수의 상호 오답, 두 recall, 쌍 AUC.

### 5.3 재현·정합 점검 (하나라도 어긋나면 멈추고 S2에 알림. R5만 기록)

| # | 점검 | 기대값 | 허용 |
|:-:|---|---|---|
| F1 | 받은 모델 폴더 (2장) | `auto_map` 없음, `RobertaModel`, 평균 풀링, `.py`·`.bin`·`.pkl` 없음, 리비전 일치 | 정확히 |
| R1 | H4 BASE: M1 / M2 / SK | 0.6342 / 0.6420 / 0.6446 | ±0.0005 |
| R1b | v10 DeBERTa BASE: M1 / M2 / SK | 0.6320 / 0.6383 / 0.6390 | ±0.0005 |
| R2 | 임베딩 결정성·패딩 무관: train 앞 64행을 배치 1과 배치 32(긴 지문과 섞어)로 다시 계산해 저장값과 비교 | 같음 | 최대 절대 차이 ≤ 1e-4 |
| R3 | 모델 카드 예시 1·2(위젯 문장): cos(원문, 같은 문체·다른 내용) > cos(원문, 같은 내용·다른 문체) | 참 | 기록만 (거짓이면 S2에 알림) |
| R4 | test 경로: BASE의 (시나리오, seed)별 BA = `out/v12/H12/sim_runs.csv` BASE 줄 | 같음 | ≤ 1e-9 |
| R5 | BASE 8쌍 줄 = `pair_v10_v11.log` "v11 게이트 뒤" (8쌍 합 418, 전체 오답 966) | 같음 | 기록만 |
| R6 | 누수: fold마다 LR·Scaler·잔차 OLS 학습 train 행과 예측 행의 prompt_id 교집합 | 0개 | 0 |
| R7 | 정렬: `se_emb.npz` train_ids = `oof_v10.npz` ids, 모든 값 유한, 행 노름 > 0 | 같음 | 정확히 |
| R8 | 풀 표본: 라벨마다 2,000행, train 텍스트와 정규화 텍스트가 같은 행 0개, `pool_sample.parquet`을 다시 뽑아 같음 | 같음 | 정확히 |
| R9 | STY(train만) M 단독 BA = v12-H12 STY 0.2997, T 1 | 같음 | ±0.0005 |

- selftest: 임베딩 자리에 가짜 입력(난수 768열, seed 0, train·풀 모두)을 넣고 **w = 0**으로 SES = SER = SET = STYP = BASE를 만들어 모든 Δ(OOF, test 경로)가 정확히 0인지 봅니다.

## 6. 함께 보고할 것 (판정에 안 씀)

- P0 표 전부: 5개 M 단독 BA·OOF NLL·T, 8쌍 쌍 AUC(SES, SER, SET, STYP, STY, 참고 RTS), 오차 겹침 표(전체, 목표 4쌍 행), 내용 분리 점검.
- 요약 표(H4): BASE / SES / SER / SET / STYP의 M1, M2, SK와 fold별 SK. 차이 줄 SES − BASE, SER − BASE, SET − BASE, STYP − BASE, **SES − STYP** (SK·M2 각각 점 추정, 95% 구간, P, fold별 Δ).
- 가드 표: C0, v10에서 BASE / SES의 M2, SK와 Δ.
- 바뀐 지문 수, 고침, 망침 (M2·SK 각각).
- 8쌍 표(BASE → SER → SES, 게이트 뒤와 SK), 8쌍 합과 전체 오답, 라벨별 SK recall 변화.
- w 표, nested w, C 표.
- G2 test 경로: 시나리오별 평균 Δ(SES − BASE, SER − BASE), Δ̄의 bootstrap 구간, m18의 목표 4쌍 상호 오답.
- 임베딩 정보: 걸린 시간, 잘린 행 수, 최대 RSS, safetensors sha256.

## 7. 판정 기준 (실행 전 고정. 결과를 본 뒤 바꾸지 않음)

DeBERTa = H4. Δ는 같은 DeBERTa의 BASE 대비입니다. 문턱 근거: LoRA 시드만 바꿔도 게이트 + Sinkhorn이 −0.0015 / −0.0044 움직였습니다(v12-H4). LR 분기는 결정적(lbfgs, 고정 풀 표본)이라 분기 자체의 재학습 잡음은 없고, DeBERTa 재학습 잡음은 C0 가드(G1)로 봅니다.

| # | 조건 | 기준 | 판정 |
|:-:|---|---|---|
| P0 | 5.1 P0-1, P0-2, P0-3 | 모두 참 | 아니면 바로 기각 |
| **C1 (주)** | Δ_SK(SES − BASE), P(Δ > 0), Δ > 0인 fold 수 | Δ ≥ +0.0040, P ≥ 0.90, ≥ 4/5 | 채택 조건 |
| **C2** | G2 test 경로 P 6개 Δ̄(SES − BASE) | > 0 | 채택 조건 |
| **C3** | G2 test 경로 P 7개 시나리오 평균 Δ(SES − BASE)의 최솟값 | ≥ −0.0030 | 채택 조건 |
| C5 | Δ_SK(SER − BASE) (길이를 뺀 임베딩으로도 이득) | > 0 | 채택 조건 |
| G1 | 가드: C0 DeBERTa에서 Δ_SK(SES − BASE) | ≥ 0 | 채택 조건 |

- C5 이유: 길이 신호는 train에만 있습니다(docs/08 5.7절). test 경로 시뮬레이션은 train 행을 다시 묶는 것이라 길이 분포 차이를 보지 못합니다. 그래서 길이를 뺀 판도 이득이 있어야 합니다.

결론 규칙:
- **기각**: P0 거짓, **또는** Δ_SK(SES − BASE) ≤ 0, **또는** C2의 Δ̄ < −0.0020.
- **채택(LB 후보)**: C1, C2, C3, C5, G1 모두 참. → 8장 후보를 만들고 S1에 올립니다.
- **보류**: 그 밖. 숫자와 함께 S1에 올립니다.
- 임베딩·평가가 끝나지 못하면(코드·환경 실패가 고쳐지지 않음) 판정하지 않고 `failed`로 보고합니다.
- 목표 4쌍의 상호 오답 변화는 함께 보고하지만 조건에 넣지 않습니다(재실행 잡음 ±2~3 안이 대부분이었음, v12-H5·H9).

## 8. 채택되면: v14 후보 (커널 준비까지만)

1. 비공개 Kaggle 데이터셋 `blkbeansoymilk/ntl-styledistance-v14h1`(새로 만듦, `kaggle datasets create`는 기본 비공개, `--public` 쓰지 않음): 2장의 모델 파일(리비전 고정본, `README.md` 포함) + `se_pool.npz`(풀 표본 36,000행의 `X_pool` float32, `y_pool`, `pool_ids`). 풀은 미리 임베딩해 두고 커널은 train·test만 임베딩합니다. 업로드는 expq `cpu` 작업으로 합니다.
2. 노트북 `name_that_llm_v14_H1.ipynb` = `name_that_llm_v11.ipynb`에 **문체 임베딩 셀 하나**를 블렌드 셀 앞에 넣고, 블렌드 셀의 OOF·test 블렌드에 `0.9 · blend + 0.1 · M`을 적용하는 줄을 넣고, 셀 0 머리말 한 줄을 바꿉니다. 생성 도구 `analysis_v14/H1_style_emb/make_v14_H1.py`(v11 `make_v11.py` 방식, 끝에 v11과 코드 셀 줄 단위 diff 출력).
   - 셀: 데이터셋에서 모델을 `AutoModel.from_pretrained(..., use_safetensors=True)`로 읽고(GPU가 있으면 GPU, fp32) train·test를 3.2대로 임베딩합니다. OOF는 `cv_folds`로 3.3대로 M_oof와 T_M, test는 train 2,699행(가중치 12) + 풀 36,000행 전체로 Scaler·LR 학습 → M_test(같은 T_M).
   - 출력: train 임베딩 평균 노름(로컬 값과 비교용), 잘린 행 수, M 단독 OOF BA, MIX 블렌드·게이트 뒤 OOF BA, 걸린 시간.
3. 커널 폴더 `analysis_v14/H1_style_emb/kernel/`: `kernel-metadata.json`(id `blkbeansoymilk/name-that-llm-v14-h1`, `"is_private": true`, `dataset_sources`에 위 데이터셋을 더하고 나머지는 `analysis_v11/v11_final/kernel/kernel-metadata.json`과 같게), `name-that-llm-v14-h1.ipynb`(노트북 사본, 바이트까지 같음).
4. 로컬 점검: 노트북 셀의 임베딩·LR 코드를 뽑아 CPU로 돌려 `se_emb.npz`의 X_train과 같은지(최대 절대 차이 ≤ 1e-4), SES M2·SK가 평가 값과 같은지(±0.0005), 공개 test 3행에서 셀이 오류 없이 도는지 확인합니다. GPU에서 계산한 임베딩은 CPU와 조금 다를 수 있습니다(추정). 커널 실행 뒤 OOF SK가 평가 값 ±0.001인지가 S1의 제출 전 점검(R1)입니다.
5. **커널 push·실행, 대회 제출은 하지 않습니다.** S2가 후보를 S1에 `worker_done`으로 올리고, S1이 정합니다.

## 9. 파일과 비용

| 항목 | 위치 |
|---|---|
| 설계(S2) | `analysis_v14/H1_style_emb/design.md`, S3 스펙 `spec_S3.md` |
| 모델 받기(S3) | `fetch_model.py` → `out/v14/H1/styledistance/` (F1) |
| 표본·임베딩(S3) | `prep_pool.py`(.venv, R8, `pool_sample.parquet`), `embed.py`(torch venv, R2·R3·R7, `se_emb.npz`) |
| 평가(S3, .venv) | `h1se_lib.py`(h12lib 복사 + 풀 행·임베딩 입력), `h1se_eval.py`(5.1·5.2 OOF, R1·R5~R9), `sim_h1se.py`(test 경로, R4), `run_h1se.sh` |
| 로그 | `analysis_v14/H1_style_emb/logs/` |
| 결과 요약 | `analysis_v14/H1_style_emb/result.md` (S3가 숫자를 로그에서 그대로 옮김, 판정은 S2) |
| 산출물(git 제외) | `out/v14/H1/styledistance/`, `pool_sample.parquet`, `se_emb.npz`, `se_oof.npz`(ids, M_SES·M_SER·M_SET·M_STYP·M_STY, T), `sim_runs.csv` |

- 파이썬: 평가는 공유 `.venv`(torch 없음), 임베딩은 torch가 있는 `out/v11/H4/smoke/venv/bin/python`(torch 2.15.0+cpu, transformers 5.24.1, 설계 전 확인)을 씁니다. 패키지는 설치하지 않습니다.
- **GPU: 쓰지 않습니다.** 인터넷은 모델 받기(약 0.5GB)에만 씁니다.
- expq 작업: (1) 모델 받기 + 풀 표본(가벼움, est_mem_gb 2, est_cores 1, timeout_h 1), (2) 임베딩(est_mem_gb 4, **est_cores 4** → 혼자 돎, timeout_h 4), (3) selftest, (4) 본 평가(est_mem_gb 4, est_cores 4, timeout_h 3).
