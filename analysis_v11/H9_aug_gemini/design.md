# 실험 11-H9 설계: gemini-3.7 · 3.8 공개 짝 데이터를 n-gram 풀에 더하기

작성: S2 "실험 설계 H9" (dispatch ctx_85c83f1cfa97), 2026-11-30. 출처: 자체(S5 데이터 증강, `docs/09_aug_pairs.md`, 커밋 a980fb0).
판단 기준은 실험 전에 정했고, 결과가 나온 뒤 바꾸지 않습니다.

## 1. 가설

v10에서 가장 많이 헷갈리는 쌍은 gemini-3.7-flash · gemini-3.8-flash입니다(상호 오답 82, 1위, docs/08 2.1절).
S5가 찾은 공개 데이터셋 두 개에서 gemini-3.7·3.8 행을 걸러 **n-gram 분기의 풀 표본에 더하면**, 이 쌍의 쌍 AUC와 v10 블렌드 + 게이트 뒤 OOF BA가 오릅니다.

바꾸는 요소는 하나입니다. n-gram 풀 표본에 걸러 낸 gemini-3.7·3.8 공개 행을 더합니다.
다른 라벨용 데이터(kimi-k3, qwen3.8-max, glm-5.3, S5 제안 B), 블렌드 가중치, 게이트, 중심화, Sinkhorn, LoRA·DeBERTa는 v10 그대로 둡니다.

| 근거 (S5 보고) | 값 |
|---|---|
| c0nn1e `generations.csv` | Vertex AI, 3.7 4,377행 · 3.8 4,371행, CC BY-SA 4.0. 같은 프롬프트로 두 모델을 짝지음 |
| c0nn1e 누수 | sim_train_prompt ≥ τ1(0.184) 0.89%(78행), train 지문 코사인 ≥ 0.30 0건, train·풀 정확 중복 0건 |
| markbarney `passages.csv` gemini-3.7 | 999행(em dash 없는 행 851). sim_train_prompt ≥ τ1 8.78%(5개 라벨 전체), cos_train ≥ 0.30 8행 |
| em dash 3.8 | SVC 인식률 0.068. em dash를 빼면(clean) 0.211, Open Pool v17 0.213과 같음 |
| 이진 TF-IDF + LR 사전 점검 | 풀 + c0nn1e(em dash 없음) + markbarney 3.7(em dash 없음): train 전이 AUC 0.6044 → 0.6557, 짝 정확도 0.6133 → 0.6600 |
| docs/08 5.4절 | 풀 안에서 이 쌍은 출처만으로 AUC 0.940. 두 모델이 함께 있는 출처 4곳 |

위험: v8에서 n-gram 단독 이득이 블렌드에서 절반 이하로 줄었습니다. 실험 8에서 외부 Response Corpus가 블렌드를 내렸습니다. gemini-3.8을 과대 예측할 수 있습니다.

## 2. 더할 행 (필터, 실험 전에 고정)

S5 제안 A를 따릅니다. `clean_pair` 판은 쓰지 않습니다(사전 점검 최고값 0.6557이 나온 판이 제안 A이기 때문입니다).

| 단계 | c0nn1e (3.7·3.8) | markbarney (gemini-3.7-flash만) |
|---|---|---|
| 라벨 | `model` ∈ {gemini-3.7-flash, gemini-3.8-flash} | `model == "gemini-3.7-flash"` |
| 형식 | `format_ok == True` | (열 없음) |
| em dash | `has_em_dash == False` (열 값이 `text.str.contains("—")`와 같은지 확인) | `~text.str.contains("—", regex=False)` |
| 단어 수 | `text.str.split().str.len()` ∈ [36, 275] (S5 `hygiene_stats`와 같은 정의) | 같음 |
| 누수: 프롬프트 | sim_train_prompt < 0.1840 | 같음 |
| 누수: 지문 | (cos_train ≥ 0.30 0건이라 걸지 않음. 값은 기록) | cos_train < 0.30 |
| 중복 | 정규화 텍스트(`common.norm`)가 train, 11/18 풀(필터 뒤), 더할 행 안 다른 행과 같으면 뺌 (S5 기준 모두 0건) | 같음 |

- sim_train_prompt: `analysis_v11/H3_pool1125/h3_pool.py`의 `leak_space()`와 같은 공간(내용어 TF-IDF, 어휘는 train + 11/18 판 필터 뒤 풀, train 프롬프트 150개 중심)에서 중심과의 최대 코사인. τ1은 상수 0.1840으로 고정하고, 다시 잰 τ1이 0.184 ± 0.0005인지 확인합니다.
- cos_train: 같은 공간에서 train 지문 2,699개 각각과의 최대 코사인(S5 `check_public_aug.py`의 `sim_tr`와 같음).
- 기대 행 수(S5 숫자로 셈): c0nn1e 3.7 [3,581, 3,659], 3.8 [3,836, 3,914], markbarney 3.7 [600, 851]. 범위를 벗어나면 fit 전에 멈추고 S3이 S2에게 묻습니다.
- 행마다 `source`(c0nn1e / markbarney), `id`, 필터 값(n_words, sim, cos)을 남깁니다.

## 3. 풀 표본 규칙 (실험 전에 고정)

**상한 밖에 따로 더합니다.**

1. 기본 표본은 v10과 똑같이 뽑습니다. 11/18 판, 노트북 필터(라벨 18개, train 정규화 중복 제외), `sample_pool(5000, seed=s)`. 이 단계는 더할 행을 보지 않으므로 18개 라벨 모두 v10(같은 시드)과 같은 행, 같은 순서입니다.
2. 그 뒤에 2장의 행을 모두 붙입니다(`pd.concat([기본 표본, 더할 행])`, 추출 없음). 더할 행은 시드와 관계없이 같습니다.
3. 가중치: train 행 12(그대로). 풀 행은 라벨 균형이되 **라벨별 가중치 합을 기본 표본 기준 R0/K로 고정**합니다. 행 가중치 = R0 / 18 / (그 라벨의 행 수), R0 = 기본 표본 행 수(88,107).
   - 그래서 다른 16개 라벨의 행 가중치, train 가중치, 전체 가중치 합(곧 LinearSVC의 실효 C)이 v10과 같습니다.
   - gemini-3.7·3.8은 라벨 가중치 합이 그대로이고, 행이 늘어난 만큼 행당 가중치가 줄어듭니다. 바뀌는 것은 "두 라벨 안의 구성"뿐입니다.
   - 더할 행이 0개이면 v10 식(`len(y_pool) / K / counts`)과 같습니다.
4. 표본 뒤의 처리(4-View TF-IDF 어휘를 표본에 다시 맞춤, 문체 블록 α 0.2, LinearSVC C 0.1, fold `analysis_v4/oof_v4.npz`)는 v10 셀 그대로입니다. 어휘가 더한 행에 따라 조금 바뀌는 것은 "행을 더하는 것"에 포함된 효과로 봅니다.

예상 표본: 3.7 약 3,541 + 4,300 ≈ 7,800행, 3.8 약 5,000 + 3,880 ≈ 8,900행, 전체 약 96,300행(추정).

## 4. 실험 군

| 군 | 기본 표본 시드 | 더할 행 | OOF | 비용 |
|---|---|---|---|---|
| A0 (BASE) | 0 | 없음 | 기존 `out/pool/ngram_oof_n5000_bal.npz` (읽기만) | 없음 |
| A1 (시드 대조) | 1 | 없음 | 기존 H3 `out/v11_H3/A1/ngram_oof_n5000_bal.npz` (읽기만, H3과 같은 설정) | 없음 |
| B0 | 0 | 있음 | 새로 `out/v11_H9/B0/` | prepare 약 7분 + fit 약 25분 |
| B1 | 1 | 있음 | 새로 `out/v11_H9/B1/` | 같음 |

- A1은 H3이 같은 v10 n-gram 설정(11/18 판, `sample_pool` 시드 1, `n5000_bal`)으로 이미 만든 OOF입니다. 다시 fit하지 않습니다.
- 판 효과 Δ = ½[(B0 − A0) + (B1 − A1)]. 시드 잡음 = ½[|A1 − A0| + |B1 − B0|] (H3과 같은 정의).

### 4.1 재현 점검 (큰 fit 전에, 하나라도 어긋나면 멈춤)

1. 표본: 감싼 노트북 셀로 더할 행 없이 시드 0, 1을 뽑으면 `out/pool/cache_n5000`, `out/v11_H3/A1/cache_n5000`의 표본과 같은 행·같은 순서(H3 `check_aligned`와 같은 방식). 더할 행을 붙인 B0·B1 표본의 앞 R0행도 같은 확인.
2. 가중치: 더할 행 0개일 때 새 가중치 식이 v10 식과 비트 단위로 같음.
3. fit 코드: A0 캐시로 fold 0만 새 fit 코드를 돌려 `out/pool/ngram_oof_n5000_bal.npz`의 fold 0 행과 최대 절대 차이 ≤ 1e-6, argmax 다른 행 0개(약 5분).
4. 평가: `gated(A0)` 게이트 뒤 BA 0.6390, n-gram 단독 0.5012, `gated(z["ng_logits"])`(v10 커널 n-gram) 0.6387, `gated(A1)` 0.6379 (소수 넷째 자리, H3 `result.md`·`ngram_source_balance_eval.log`).

## 5. 지표

블렌드·게이트·온도는 `analysis_hard_pairs/ngram_source_balance_eval.py`와 같습니다(분기별 OOF NLL 온도, LoRA 0.6 / DeBERTa 0.2 / n-gram 0.2, 회사 게이트, LoRA·DeBERTa 로짓은 `analysis_v10/oof_v10.npz`). n-gram 로짓만 군별 OOF로 바꿉니다.

| 지표 | 정의 |
|---|---|
| **M2 게이트 뒤 BA (주 지표)** | v10 블렌드 + 회사 게이트 뒤 argmax의 balanced accuracy (train 2,699개, 18개 라벨 recall 평균) |
| 쌍 AUC (게이트 뒤) | gemini-3.7·3.8 정답 지문 300개에서 게이트 뒤 log p(3.7) − log p(3.8)로 줄 세운 AUC (`pair_aucs`와 같은 계산) |
| gemini 4개 recall | gemini-3.1-pro-preview, 3.6, 3.7, 3.8의 게이트 뒤 recall, 각각과 평균 |
| 다른 회사 recall | gemini가 아닌 14개 라벨의 게이트 뒤 평균 recall |
| gemini-3.8 예측 수 | 게이트 뒤 argmax가 gemini-3.8-flash인 지문 수 (정답 150). gemini-3.7 예측 수도 |
| 3.7 ↔ 3.8 상호 오답 | 게이트 뒤 3.7 → 3.8 오답 수 + 3.8 → 3.7 오답 수 (v10 82) |
| M0 n-gram 단독 BA, n-gram 단독 쌍 AUC | 보고만 |
| M3 test 경로 BA (참고) | M2 점수에 v10 test 후처리(`analysis_v11/H1_assign/common.py`의 `base_lp`)를 건 값. 보고만 |
| 95% 구간 | 프롬프트 150개 단위 paired bootstrap 1,000회(seed 0, `boot()`와 같은 방식). 매 회 같은 프롬프트 표본으로 네 군을 모두 재고 Δ를 계산. P = P(Δ > 0) |

모든 Δ는 위 판 효과 Δ 식(두 시드 짝 평균)으로 계산하고, 두 짝(B0 − A0, B1 − A1)도 따로 적습니다.

## 6. 판정 기준 (미리 정함)

| 판정 | 조건 |
|---|---|
| **채택** | 아래 (1)~(6) 모두 참 |
| **기각** | M2 Δ ≤ 0, 또는 M2 Δ의 95% 구간 상한 < +0.0020 |
| **보류** | 채택도 기각도 아님 |

| 번호 | 채택 조건 |
|---|---|
| (1) | M2 Δ ≥ +0.0020 |
| (2) | B0 − A0 > 0 이고 B1 − A1 > 0 (M2) |
| (3) | M2 Δ > 시드 잡음 (M2) |
| (4) | M2 bootstrap P(Δ > 0) ≥ 0.90 |
| (5) | gemini-3.7·3.8 게이트 뒤 쌍 AUC Δ > 0 |
| (6) | 다른 회사(14개 라벨) 게이트 뒤 평균 recall Δ ≥ −0.005 |

- 문턱 +0.0020은 H3과 같습니다(n-gram 표본 실험의 구간 폭 약 ±0.005, H3 시드 잡음 0.0017). 커널에 데이터셋 두 개를 붙이는 비용이 있어 0보다 조금 큰 문턱을 둡니다.
- gemini-3.8 예측 수, gemini 4개 recall, 상호 오답은 판정에 쓰지 않고 위험(과대 예측)의 증거로 적습니다. 3.8 예측 수가 Δ +30 이상 늘면 결과 보고에 "과대 예측 경고"를 붙입니다.
- 가설의 부분 주장 "이 쌍이 나아진다": 쌍 AUC Δ > 0 이고 두 짝 모두 양수이면 "지지", Δ ≤ 0이면 "지지 안 됨", 그 사이는 "불분명".

## 7. 진단 (판정에 쓰지 않음)

1. 더할 행: 출처·라벨별 단계마다 남은 행 수(라벨 → 형식 → em dash → 단어 수 → 누수 → 중복), sim·cos 분포(최대, 99%), 기본 표본 3.7·3.8의 em dash 비율과 더한 행의 비율(0).
2. 표본: 군마다 라벨별 행 수, 행 가중치(3.7·3.8과 다른 라벨), 특성 수, train 대 표본 AUC.
3. 바뀐 지문: A0 대 B0 게이트 뒤 예측이 다른 지문 수, 고친 수, 망친 수, 그중 3.7·3.8 정답 지문.
4. n-gram 온도: 군별로 고른 T_ng.

## 8. 다음 단계와 범위 밖

- 채택되면 v11 후보: `name_that_llm_v11_H9.ipynb`(v10 노트북의 n-gram 풀 로딩에 2장의 필터와 3장의 붙이기·가중치를 더함, CFG `ngram_aug_gemini`)와 비공개 Kaggle 커널 폴더 `analysis_v11/H9_aug_gemini/kernel/`(v10 가중치 데이터셋 + `c0nn1e/ntl-gemini-37-38-flash-matched-pairs` + `markbarney/ntl-matched-passages-five-models-1k`, `"is_private": true`). 노트북 셀 OOF가 B0과 같은지 점검합니다. **커널 실행·push·제출은 하지 않습니다.** 제출은 S1이 정합니다.
- 두 데이터셋이 Kaggle에서 공개이고 커널 입력으로 붙일 수 있는지는 실험 단계에서 확인만 합니다(`kaggle datasets files`).
- 통과하면 S1에게 "같은 데이터를 LoRA·DeBERTa Stage 1에도 넣을지"를 다음 가설 후보로 적습니다(이 가설 범위 밖).
- S5 데이터 파일(`data/aug_pairs/`)은 읽기만 합니다.

## 9. 비용과 산출물

- CPU만. 필터 약 5분(누수 공간 TF-IDF), 재현 점검 약 6분, B0·B1 각각 prepare 약 7분 + fit 약 25분. 합계 약 1시간 20분(추정).
- 메모리: H3 실측 최대 RSS 7.83GB(88,107행). 행이 약 9% 늘어 expq `est_mem_gb` 8.5, `est_cores` 4, `timeout_h` 4.

| 무엇 | 위치 |
|---|---|
| 설계·S3 스펙 (S2) | `analysis_v11/H9_aug_gemini/design.md`, `spec_S3.md` |
| 코드·로그·결과 요약 (S3) | `analysis_v11/H9_aug_gemini/` (`h9_pool.py`, `h9_eval.py`, `run_h9.sh`, `logs/`, `result.md`) |
| 캐시·OOF | `out/v11_H9/` (git 제외) |
| 판정 | `EXPERIMENTS.md` "실험 11-H9" (S2) |
