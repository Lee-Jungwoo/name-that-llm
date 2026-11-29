# 9. 난제 쌍 데이터 증강 조사 및 신규 공개 데이터셋 품질 점검

[← 전체 문서](README.md)

v10에서 가장 많이 헷갈리는 모델 쌍([08_hard_pairs.md](08_hard_pairs.md))의 학습 데이터를 늘릴 수 있는지 조사하고, 대회 규칙에 맞는 신규 공개 데이터셋 2종을 확보해 품질을 점검했습니다. 결론은 네 가지입니다.

1. **Kaggle Benchmarks Model Proxy로 학습 데이터를 새로 생성하는 경로는 중단했습니다(비용 $0.00).** 대회 호스트(`MartynaPlomecka`)가 포럼 [Discussion #752084](https://www.kaggle.com/competitions/name-that-llm/discussion/752084)(2026-10-28, 10-29)에서 *"The Benchmarks proxy quota is reserved for benchmark evaluation runs, not for generating competition training data"*라고 명시했습니다. 반면 **공개 커뮤니티 데이터셋 학습**과 **외부 API 소액 자체 생성**은 허용됩니다.
2. **2026-11-30 기준 무료 외부 API는 5개 모델(`glm-5.3`, `glm-5.3-flash`, `kimi-k3`, `gemini-3.6/3.8-flash`, `qwen3.8-max`)에만 제한적으로 있으며, 모두 사용자 키가 필요합니다.** OpenRouter의 `:free` 목록에는 대회 18개 모델이 **0개**이고, LLM7.io의 해당 모델은 전부 유료(`"tier": "pro"`)입니다. Claude 5종, GPT 5종, `gemini-3.7-flash`는 무료 외부 API가 없습니다.
3. **Open Pool v17(11-25) 이후 공개된 Kaggle 데이터셋 2종(총 13,712행, 무료·규칙 준수)을 확보했습니다.** `c0nn1e/ntl-gemini-37-38-flash-matched-pairs`(11-29, 8,748행, CC BY-SA 4.0)와 `markbarney/ntl-matched-passages-five-models-1k`(11-26, 4,964행, 편집물 CC BY 4.0)입니다. 둘 다 `train.csv`, Open Pool 11/18·11/25와 **정확 중복이 0건**이고 `served_model` 불일치도 **0건**입니다.
4. **품질 점검 결과, `c0nn1e`(em dash 제외)와 `markbarney` 중 4개 라벨(`kimi-k3`, `qwen3.8-max`, `gemini-3.7-flash` em dash 제외, `glm-5.3`)은 바로 실험 후보가 됩니다.** 특히 `c0nn1e` + `markbarney` 3.7(em dash 제외)을 Open Pool v17에 더한 이진 TF-IDF+LR 사전 점검에서 `gemini-3.7 · 3.8`의 `train.csv` 전이 AUC가 **0.6044 → 0.6557(+0.0513)**으로 올랐고, `markbarney`의 `kimi-k3`(reasoning high)는 train 학습 4-view LinearSVC 인식률 **0.273**(충실도 비 **1.05**, Open Pool v17 평균 **0.43**)으로 매우 높았습니다. 반대로 `markbarney`의 `glm-5.3-flash`(`temperature=0.3`)는 설정 불일치로 단독 `glm-5.3 · flash` 전이 AUC가 **0.4531**로 떨어져 제외를 권장합니다.

---

## 1. 대회 규칙 및 공식 호스트 판정

근거: 대회 규칙 원문(`out/aug_pairs/comp_pages/rules.clean.txt`)과 공식 호스트 답변(`out/aug_pairs/thread_752084.json`, Discussion #752084 `MartynaPlomecka`).

| 항목 | 규칙 및 호스트 판정 | 근거 | 판단 |
|---|---|---|---|
| 외부 데이터·공개 데이터셋 | 공개 커뮤니티 데이터셋(프록시 생성분 포함) 학습 허용. *"Public community datasets on Kaggle (including those generated via the proxy) are fine to train on."* | rules 6.a, #752084 (2026-10-29) | **허용** |
| 외부 API 자체 생성 | 상금($5,000) 대비 합리적 소액 비용이면 허용. 공개 의무·마감 없음(*"Self-generated training data (within reasonable cost) does not need to be made public"*) | rules 6.b, #752084 (2026-10-28, 10-29) | **허용** |
| **Kaggle Benchmarks Model Proxy** | *"The Benchmarks proxy quota is reserved for benchmark evaluation runs, not for generating competition training data."* 10-29 추가 답변에서 기존 사용자 소급 제재만 면제(*"who have already used it"*) | #752084 (2026-10-28, 10-29) | **신규 학습 데이터 생성 중단(비용 $0.00)** |
| 대회 데이터 외부 전송 | *"agree not to transmit ... the Competition Data to any party not participating"* | rules 4.a.2 | **`train.csv` 지문·프롬프트는 외부 API에 보내지 않음** |
| `gemini-3.7-flash` 진위 | *"The `gemini-3.7-flash` passages were generated before 2026-10-08 and were not rerouted to `gemini-3.8-flash`."* | #752084 (2026-11-26) | 3.7 추가 시 Vertex AI 등 진품 경로 필수 |
| 입상 시 재현성 | 데이터 출처·프롬프트·모델 ID·설정·날짜 기록 | rules 5.b | 모든 출처·라이선스·필터 기록 |

- 참고로 Open Pool v17(11-25)에는 10-28 판정 이후 프록시로 생성된 행을 표시하는 `flag_kb_proxy_after_ruling` 열이 있습니다. 공개 데이터셋의 해당 행을 학습에 써도 되는지에 대한 11-26 추가 질문은 아직 호스트 답변이 없습니다.

---

## 2. 외부 무료 API 실시간 조사 (2026-11-30)

2026-11-30에 OpenRouter(`https://openrouter.ai/api/v1/models`, 475개), NVIDIA NIM(`https://integrate.api.nvidia.com/v1/models`, 30개), AIHubMix(`https://aihubmix.com/v1/models`, 676개), LLM7.io(`https://api.llm7.io/v1/models`, 87개)의 공개 모델 목록을 직접 조회하고, Google AI Studio·Alibaba DashScope 국제판 정책을 함께 확인했습니다. 이 서버에는 외부 LLM API 키가 없으며, 가입이나 결제는 하지 않았습니다.

### 2.1 대회 18개 모델별 무료 외부 API 현황

| 대회 라벨 | 무료 외부 API 제공처 | 정확한 모델 ID | 무료 한도 | 키 필요·발급처 | 동일 버전 근거 및 주의점 |
|---|---|---|---|---|---|
| `glm-5.3-flash` | **NVIDIA NIM** | `z-ai/glm-5.3-flash` | ~40 RPM (카드 불필요, 전화 인증) | 필요 (`build.nvidia.com`) | NIM 공식 카탈로그 직접 확인. 제3자 서빙 문체 검증 필요 |
| `glm-5.3-flash` | **AIHubMix** | `coding-glm-5.3-flash-free` | 5 RPM, 100 RPD, 1M tok/day | 필요 (`aihubmix.com`) | `owned_by: Z.AI`. 신규 계정은 ~10회 체험 후 $1 충전이 필요할 수 있음. `coding-` 숨은 프롬프트 검증 필요 |
| `glm-5.3` | **AIHubMix** | `coding-glm-5.3-free` | 5 RPM, 100 RPD, 1M tok/day | 필요 (`aihubmix.com`) | `owned_by: Z.AI`. 위와 동일 주의 (`coding-` 경로 검증 필요) |
| `kimi-k3` | **AIHubMix** | `coding-kimi-k3-free` | 5 RPM, 100 RPD, 1M tok/day | 필요 (`aihubmix.com`) | `owned_by: Moonshot AI`. `reasoning=high` 지원 여부 확인 필수(Open Pool v14 기준) |
| `gemini-3.6-flash` | **Google AI Studio** | `gemini-3.6-flash` | 동적 ~5–15 RPM, ~20–1,500 RPD (카드 불필요) | 필요 (`aistudio.google.com/apikey`) | 공식 1차 경로. 단 Open Pool v17 경고: 11월 생성 Gemini는 em dash 20~70% 드리프트(train 0~1%) |
| `gemini-3.8-flash` | **Google AI Studio** | `gemini-3.8-flash` | 동적 ~5–15 RPM, ~20–1,500 RPD (카드 불필요) | 필요 (`aistudio.google.com/apikey`) | 공식 1차 경로. 위와 동일(11월 em dash 드리프트 주의) |
| `qwen3.8-max` | **Alibaba DashScope (국제·싱가포르)** | `qwen3.8-max` | 신규 모델당 1M 토큰(90일, 1회) | 필요 (`modelstudio.console.alibabacloud.com`) | 공식 1차 경로. **소진 후 자동 과금되므로 "Free Quota Only" 스위치 필수** |
| `gemini-3.7-flash` | **무료 경로 없음** | — | — | — | AI Studio는 2026-10-08 이후 `3.8-flash`로 자동 리라우팅. Vertex AI 유료만 진품 서빙 |
| `gemini-3.1-pro-preview` | 제한적 체험만 | `gemini-3.1-pro-preview` | Vertex AI 신규 90일 체험 | Google Cloud 계정 | C등급(v8 recall 0.840)이라 우선순위 낮음 |
| `claude-fable-5` | **무료 경로 없음** | — | — | — | Anthropic API 유료만(출력 $50/1M) |
| `claude-opus-4-6`, `4-8`, `5`, `sonnet-5` | **무료 경로 없음** | — | — | — | Anthropic API 유료만(일부 신규 계정 소액 체험 크레딧 제외) |
| `gpt-5.5`, `gpt-5.6-luna/sol/terra`, `gpt-6-astra` | **무료 경로 없음** | — | — | — | OpenAI API 유료만(데이터 공유 무료 토큰은 $5 이상 충전 필수) |

### 2.2 제외 확인된 무료 후보 (2026-11-30 실시간 조회)

- **OpenRouter**: 475개 모델 중 18개 대회 모델은 모두 유료입니다. `:free` 목록(13개)에는 `gemma-4`, `nemotron-3.5`, `ernie-5.5` 등만 있고 **`z-ai/glm-5.3-flash:free`는 현재 존재하지 않습니다**(유료 `z-ai/glm-5.3-flash`만 $0.15/$0.50 per 1M).
- **LLM7.io**: 목록에 있는 대회 모델(`claude-*`, `gpt-5.6-*`, `glm-5.3`, `gemini-3.*`)이 전부 `"tier": "pro"` 유료 토큰 과금이며, 제3자 프록시라 모델 진위 검증 위험이 있습니다.
- **NVIDIA NIM의 Kimi**: `moonshotai/kimi-k3.1-pro`만 있고 대회 모델인 `kimi-k3`는 없습니다(다른 버전). `glm-5.3`도 없습니다.

---

## 3. 신규 공개 데이터셋 2종 확보 (A안)

Open Pool v17(2026-11-25, 238,750행) 이후 Kaggle에 공개된 난제 쌍 타깃 데이터셋 2종을 내려받았습니다. 기존 파일은 수정하지 않았습니다.

| 데이터셋 (Kaggle 슬러그) | 공개일 (UTC) | 라이선스 | 저장 경로 | 행 수 | 대상 모델·생성 경로 |
|---|---|---|---|---:|---|
| [c0nn1e/ntl-gemini-37-38-flash-matched-pairs](https://www.kaggle.com/datasets/c0nn1e/ntl-gemini-37-38-flash-matched-pairs) | 2026-11-29 | **CC BY-SA 4.0** | `data/aug_pairs/c0nn1e_gemini_37_38/generations.csv` | 8,748 | `gemini-3.7-flash` 4,377, `gemini-3.8-flash` 4,371. Google Cloud **Vertex AI** `global`, 동일 프롬프트·동일 목표 길이(40~250단어 로그균등) 4,371쌍 |
| [markbarney/ntl-matched-passages-five-models-1k](https://www.kaggle.com/datasets/markbarney/ntl-matched-passages-five-models-1k) | 2026-11-26 | 편집물·문서 **CC BY 4.0** (Kaggle 메타 표기 `other`, 생성 텍스트는 각 제공사 약관 적용) | `data/aug_pairs/markbarney_five_models_1k/passages.csv` | 4,964 | `gemini-3.7-flash` 999(Vertex), `glm-5.3` 998(Z.AI, `reasoning=low`), `glm-5.3-flash` 979(Z.AI, `temp=0.3`), `kimi-k3` 989(Moonshot AI, `reasoning=high`), `qwen3.8-max` 999(Alibaba `0902`). OpenRouter 제공사 직결(fallback 꺼짐) |

- 두 데이터셋 모두 Open Pool `prompt_canon`의 공개 프롬프트에 `{prompt}\n\nWrite a single paragraph of about {N} words, with no title or headings.` 형식을 붙였고 시스템 프롬프트는 없습니다.
- `c0nn1e`는 `pilot`(255프롬프트) + `batch1`(1,549프롬프트)이 Open Pool v16에 Gemini 3.7/3.8이 없던 프롬프트이고, `batch2`(2,573프롬프트)는 이미 있던 프롬프트에 새 목표 길이로 다시 생성한 배치입니다. `clean_pair=True`는 두 지문 모두 형식 통과(`format_ok=True`)이면서 em dash(`—`)가 없는 **3,418쌍(6,836행)**입니다(`pilot` 197쌍, `batch1` 1,171쌍, `batch2` 2,050쌍).

---

## 4. 품질 점검 결과

점검 코드: [check_public_aug.py](../analysis_v11/AUG_pairs/check_public_aug.py). 전체 로그: `out/aug_pairs/quality_check.log`, 수치 JSON: `out/aug_pairs/quality_check.json`.

### 4.1 형식 및 모델 ID 일치

| 데이터셋 | 행 수 | 빈 행 | 36–275단어 외 | 개행 | 거절 | 마크다운 | 끝 문장부호 오류 | `served_model` 불일치 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `train.csv` (기준) | 2,699 | 0 | 0 | 0 | 0 | 0 | 2 | — |
| `c0nn1e` 전체 | 8,748 | 0 | 1 | 1 | 1 | 0 | 4 | **0** |
| `c0nn1e` `clean_pair` | 6,836 | 0 | **0** | **0** | **0** | **0** | **0** | **0** |
| `markbarney` 전체 | 4,964 | 0 | 3 | 0 | 0 | 0 | 0 | **0** |

- `c0nn1e`의 `format_ok=True`이면서 em dash 없는 개별 행은 `gemini-3.7-flash` **3,659행**, `gemini-3.8-flash` **3,914행**입니다.
- `markbarney`의 36–275단어 범위 외 3건은 모두 275단어 소폭 초과(`glm-5.3` 277·281단어, `kimi-k3` 290단어)입니다.

### 4.2 중복·거의 중복 및 train 누수 점검

정규화 텍스트 기준(`re.sub(r"\W+", " ", s.lower()).strip()`) 정확 중복, 단어 8-gram 겹침, 그리고 [h3_pool.py](../analysis_v11/H3_pool1125/h3_pool.py)와 동일한 내용어 TF-IDF 누수 공간(`train + pool18` 어휘, 같은 프롬프트 train 지문의 1%·5% 분위 `τ1 = 0.1840`, `τ5 = 0.2617`)으로 점검했습니다.

| 지표 | `c0nn1e` (8,748행) | `markbarney` (4,964행) | 비교: Open Pool v17 대상 6라벨 (67,419행) |
|---|---:|---:|---:|
| 정확 중복 (`train` / `pool18` / `pool25` / 내부 / 교차) | **0 / 0 / 0 / 0 / 0** | **0 / 0 / 0 / 0 / 0** | 0 (train 제외 기준) |
| 고유 프롬프트 수 (Open Pool v17 `prompt_canon` 일치) | 4,377 (4,377) | 1,000 (1,000) | — |
| Open Pool v17에 없던 신규 `(prompt_canon, model)` 셀 | **5,410** (3.7: 3,568, 3.8: 1,842) | **964** (3.7: 860, qwen: 82, flash: 9, kimi: 9, glm5.3: 4) | — |
| `train`과 단어 8-gram 겹침 (≥1개 / ≥2개 / 최대) | 1 / **0** / 1 | 9 / 2 / 3 | — |
| Open Pool v17 대상 6라벨과 8-gram 겹침 (≥1 / ≥2 / ≥5 / 최대) | 1,542 / 1,056 / 363 / 25 | 1,693 / 1,217 / 476 / 49 | — |
| `train` 지문 내용어 코사인 (최대 / ≥0.30 / ≥0.50) | 0.2650 / **0** / 0 | 0.3516 / **8** / 0 | — |
| `train` 프롬프트 중심 유사도 (최대 / p99) | 0.2819 / 0.1820 | 0.4169 / 0.3145 | — |
| `train` 프롬프트 유사도 ≥ `τ1`(0.1840) 건수 (비율) | **78 (0.89%)** | **436 (8.78%)** | 4,025 (5.97%) |
| `train` 프롬프트 유사도 ≥ `τ5`(0.2617) 건수 (비율) | **3 (0.03%)** | **153 (3.08%)** | 1,460 (2.17%) |

- **정확 중복은 전 구간 0건입니다.** Open Pool v17과의 8-gram 겹침(최대 25·49개)은 같은 `prompt_canon`에 같은 모델이 새로 생성하면서 도입부·주제 표현이 일부 겹친 결과로 보입니다(정확 중복 0건, 추정).
- **`c0nn1e`는 누수 측면에서 매우 깨끗합니다.** `train` 지문 코사인 ≥ 0.30이 0건, 8-gram ≥ 2가 0건, `≥ τ1` 비율이 0.89%로 Open Pool v17(5.97%)보다 훨씬 낮습니다.
- **`markbarney`는 `≥ τ1` 비율이 8.78%(436행), `cos_train ≥ 0.30`이 8행으로 Open Pool v17(5.97%)보다 높습니다.** 학습에 넣을 때 `max_cos_train < 0.30`과 `sim_train_prompt < 0.1840` 누수 필터를 거는 것이 안전합니다.
- **18-모델 완전 패널 수(Open Pool v17 결합 시):** `pool25` 단독 **718개** → `+ c0nn1e clean_pair` **932개(+214)** → `+ markbarney` **1,536개(+818)** → `+ 둘 다` **1,545개(+827, 2.15배)**.

### 4.3 길이 및 문체 표지 비교

각 라벨의 단어 수 평균(중앙값), 평균 문장 길이(sl), 평균 단어 길이(wl), 핵심 문체 표지 DF(해당 표지가 한 번 이상 나온 지문 비율), 그리고 27개 문체 피처로 `train`과 신규 출처를 가르는 5-fold 로지스틱 회귀 AUC(`drift AUC`, 0.5에 가까울수록 `train`과 비슷함)입니다.

| 라벨 | 출처 | 행 수 | 단어 수 평균 (중앙) | sl | wl | em dash `—` | 띄어 쓴 ` — ` | 하이픈 단어 | 곧은 `'` | 곱은 `’` | 콜론 `:` | 괄호 `(` | drift AUC |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `gemini-3.7-flash` | `train` | 150 | 117.1 (101.5) | 23.9 | 5.93 | 0.007 | 0.000 | 0.180 | 0.140 | 0.307 | 0.227 | 0.007 | — |
| | `pool25` | 3,541 | 108.0 (92.0) | 22.6 | 5.74 | 0.000 | 0.000 | 0.507 | 0.211 | 0.373 | 0.225 | 0.031 | 0.7680 |
| | `c0nn1e` 전체 | 4,377 | 112.6 (100.0) | 22.6 | 5.66 | **0.164** | 0.004 | 0.475 | 0.188 | 0.399 | 0.235 | 0.032 | 0.8011 |
| | `c0nn1e` `clean` | 3,418 | 102.2 (88.0) | 22.0 | 5.69 | **0.000** | 0.000 | 0.425 | 0.181 | 0.376 | 0.208 | 0.028 | **0.7709** |
| | `markbarney` | 999 | 116.7 (102.0) | 22.2 | 5.60 | **0.148** | 0.001 | 0.376 | 0.134 | 0.345 | 0.237 | 0.016 | 0.7767 |
| `gemini-3.8-flash` | `train` | 150 | 100.7 (84.0) | 22.8 | 5.89 | 0.000 | 0.000 | 0.100 | 0.113 | 0.247 | 0.180 | 0.000 | — |
| | `pool25` | 23,601 | 104.8 (91.0) | 21.9 | 5.73 | 0.000 | 0.000 | 0.439 | 0.183 | 0.395 | 0.236 | 0.014 | 0.7570 |
| | `c0nn1e` 전체 | 4,371 | 113.0 (101.0) | 21.9 | 5.63 | **0.104** | 0.001 | 0.411 | 0.173 | 0.415 | 0.263 | 0.022 | 0.7959 |
| | `c0nn1e` `clean` | 3,418 | 102.3 (88.0) | 21.3 | 5.67 | **0.000** | 0.000 | 0.360 | 0.166 | 0.383 | 0.229 | 0.020 | **0.7631** |
| `glm-5.3` | `train` | 150 | 110.3 (96.0) | 23.8 | 5.29 | 0.820 | 0.033 | 0.420 | 0.580 | 0.000 | 0.620 | 0.013 | — |
| | `pool25` | 12,450 | 112.7 (97.0) | 23.7 | 5.21 | 0.725 | 0.031 | 0.468 | 0.639 | 0.000 | 0.568 | 0.083 | 0.7050 |
| | `markbarney` | 998 | 118.1 (107.0) | 24.1 | 5.21 | 0.715 | 0.003 | 0.413 | 0.613 | 0.002 | 0.613 | 0.040 | **0.6796** |
| `glm-5.3-flash` | `train` | 150 | 119.2 (112.0) | 23.7 | 5.32 | 0.793 | 0.020 | 0.427 | 0.673 | 0.000 | 0.653 | 0.000 | — |
| | `pool25` | 12,745 | 114.9 (103.0) | 23.2 | 5.22 | 0.741 | 0.033 | 0.490 | 0.657 | 0.000 | 0.573 | 0.072 | 0.7300 |
| | `markbarney` | 979 | 114.0 (96.0) | 22.4 | 5.13 | 0.740 | **0.072** | 0.401 | 0.585 | 0.000 | 0.638 | 0.029 | 0.7075 |
| `kimi-k3` | `train` | 150 | 107.4 (89.0) | 26.1 | 5.26 | 0.520 | 0.000 | 0.387 | 0.233 | 0.320 | 0.773 | 0.007 | — |
| | `pool25` | 10,516 | 108.6 (97.0) | 21.9 | 5.28 | 0.571 | 0.010 | 0.464 | 0.274 | 0.322 | 0.532 | 0.075 | 0.8150 |
| | `markbarney` | 989 | 114.9 (101.0) | **24.3** | 5.15 | **0.510** | 0.008 | **0.389** | 0.162 | **0.320** | **0.694** | 0.022 | **0.6694** |
| `qwen3.8-max` | `train` | 150 | 108.3 (98.5) | 22.4 | 5.42 | 0.033 | 0.000 | 0.380 | 0.120 | 0.287 | 0.473 | 0.000 | — |
| | `pool25` | 4,566 | 111.0 (98.0) | 21.5 | 5.31 | 0.057 | 0.002 | 0.389 | 0.046 | 0.467 | 0.463 | 0.011 | 0.7118 |
| | `markbarney` | 999 | 111.0 (96.0) | 21.3 | 5.25 | **0.034** | 0.001 | 0.272 | 0.030 | 0.442 | **0.460** | 0.004 | **0.6917** |

- **Gemini 11월 em dash 드리프트 확인**: `c0nn1e` 전체(3.7 16.4%, 3.8 10.4%)와 `markbarney` 3.7(14.8%) 모두 `train`(0.7% / 0.0%)보다 em dash가 크게 늘었습니다. `c0nn1e`에서 em dash 행을 빼면(`clean_pair`) drift AUC가 `0.8011 → 0.7709`, `0.7959 → 0.7631`로 낮아져 Open Pool v17(`0.7680`, `0.7570`)과 같은 수준이 됩니다.
- **`markbarney` `kimi-k3`가 특히 `train`에 가깝습니다.** Open Pool v17 전체의 `kimi-k3`(reasoning off·default 혼재)는 drift AUC 0.8150이지만, `markbarney`(`reasoning=high`)는 **0.6694**로 크게 낮아졌고 문장 길이(24.3 vs train 26.1), 콜론(0.694 vs 0.773), 세미콜론(0.630 vs 0.613, pool25는 0.373), em dash(0.510 vs 0.520) 모두 `train`과 맞습니다.
- **`markbarney` `qwen3.8-max`(Alibaba `0902`)는 Open Pool v17이 거절한 `coltondowning` 사례(em dash 57%, 곱은 아포스트로피 0%)와 완전히 다릅니다.** em dash 3.4%(train 3.3%), 곱은 아포스트로피 44.2%, 콜론 46.0%(train 47.3%)로 정상입니다.

### 4.4 train 학습 18-클래스 n-gram 인식률 (충실도 점검)

오직 `train.csv`(2,699행)로만 학습한 18-클래스 분류기 두 개로 각 출처의 원래 모델 인식률과 충실도 비(`fidelity = 신규 인식률 / train 5-fold prompt-grouped OOF recall`)를 쟀습니다.
- **SVC**: 저장소 v5~v10 n-gram 분기와 동일한 4-view TF-IDF(`char 3–5`, `word 1–2`, `shape 2–6`, `func 1–3`) + `LinearSVC(C=0.1)` (train 5-fold OOF BA **0.3726**).
- **LR**: Open Pool v14 충실도 점검과 유사한 `word(1–2) + char_wb(2–5)` + `LogisticRegression(C=2.0)` (train 5-fold OOF BA **0.3163**).

| 라벨 | 출처 | 행 수 | SVC 인식률 (train OOF) | SVC 충실도 비 | LR 인식률 (train OOF) | LR 충실도 비 | SVC 상위 예측 라벨 (비율) |
|---|---|---:|---:|---:|---:|---:|---|
| `gemini-3.7-flash` | `pool25` 표본 | 3,000 | 0.354 (0.427) | 0.83 | 0.291 (0.353) | 0.82 | 3.7(0.354), 3.1-pro(0.246), 3.8(0.143) |
| | `c0nn1e` 전체 | 4,377 | 0.342 (0.427) | 0.80 | 0.284 (0.353) | 0.81 | 3.7(0.342), 3.1-pro(0.232), 3.8(0.144) |
| | `c0nn1e` `clean` | 3,418 | 0.326 (0.427) | 0.76 | 0.265 (0.353) | 0.75 | 3.7(0.326), 3.1-pro(0.253), 3.8(0.165) |
| | `c0nn1e` `has_em_dash` | 717 | 0.407 (0.427) | 0.95 | 0.378 (0.353) | 1.07 | 3.7(0.407), 3.1-pro(0.121), **opus-4-6(0.093), sonnet-5(0.088)** |
| | `markbarney` 전체 | 999 | 0.359 (0.427) | **0.84** | 0.300 (0.353) | **0.85** | 3.7(0.359), 3.1-pro(0.264), 3.8(0.146) |
| | `markbarney` no em dash | 851 | 0.345 (0.427) | 0.81 | 0.280 (0.353) | 0.79 | 3.7(0.345), 3.1-pro(0.289), 3.8(0.158) |
| `gemini-3.8-flash` | `pool25` 표본 | 3,000 | 0.213 (0.420) | 0.51 | 0.287 (0.327) | 0.88 | 3.7(0.362), 3.1-pro(0.213), 3.8(0.213) |
| | `c0nn1e` 전체 | 4,371 | 0.189 (0.420) | 0.45 | 0.265 (0.327) | 0.81 | 3.7(0.332), 3.1-pro(0.224), 3.8(0.189) |
| | `c0nn1e` `clean` | 3,418 | **0.211** (0.420) | **0.50** | **0.268** (0.327) | **0.82** | 3.7(0.297), 3.1-pro(0.246), 3.8(0.211) |
| | `c0nn1e` `has_em_dash` | 456 | **0.068** (0.420) | **0.16** | 0.239 (0.327) | 0.73 | 3.7(0.445), 3.1-pro(0.103), 3.8(0.068), **opus-4-6(0.064)** |
| `glm-5.3` | `pool25` 표본 | 3,000 | 0.167 (0.193) | 0.86 | 0.122 (0.153) | 0.80 | opus-5(0.193), glm-5.3(0.167), sonnet-5(0.162) |
| | `markbarney` | 998 | 0.151 (0.193) | 0.78 | 0.117 (0.153) | 0.77 | sonnet-5(0.187), opus-5(0.164), glm-5.3(0.151) |
| `glm-5.3-flash` | `pool25` 표본 | 3,000 | 0.128 (0.167) | 0.77 | 0.115 (0.173) | 0.67 | opus-5(0.217), glm-5.3(0.170), sonnet-5(0.160), flash(0.128) |
| | `markbarney` | 979 | 0.124 (0.167) | 0.74 | 0.101 (0.173) | **0.58** | opus-5(0.244), glm-5.3(0.187), flash(0.124) |
| `kimi-k3` | `pool25` 표본 | 3,000 | 0.111 (0.260) | 0.43 | 0.129 (0.300) | 0.43 | kimi-k3(0.111), sonnet-5(0.095), glm-5.3(0.092) |
| | `markbarney` | 989 | **0.273** (0.260) | **1.05** | **0.269** (0.300) | **0.90** | **kimi-k3(0.273)**, gpt-5.5(0.124), gpt-5.6-sol(0.080) |
| `qwen3.8-max` | `pool25` 표본 | 3,000 | 0.313 (0.467) | 0.67 | 0.137 (0.247) | 0.56 | qwen3.8-max(0.313), gpt-5.5(0.137), gpt-6-astra(0.137) |
| | `markbarney` | 999 | **0.382** (0.467) | **0.82** | **0.187** (0.247) | **0.76** | **qwen3.8-max(0.382)**, gpt-6-astra(0.143), gpt-5.5(0.119) |

- **em dash 필터의 필요성**: `c0nn1e`에서 em dash가 들어간 `gemini-3.8-flash`(456행)는 SVC 인식률이 **0.068(충실도 비 0.16)**로 급락하고, `gemini-3.7-flash`(717행)에서도 Claude 계열(`opus-4-6` 9.3%, `sonnet-5` 8.8%) 오분류가 뜁니다. em dash를 뺀 `c0nn1e clean_pair`에서는 `3.8-flash` SVC 인식률이 **0.211**로 Open Pool v17(**0.213**)과 같아집니다.
- **`markbarney`의 `kimi-k3`(SVC 충실도 1.05, LR 0.90)와 `qwen3.8-max`(SVC 0.82, LR 0.76)는 Open Pool v17 평균(0.43 / 0.67)을 크게 웃돕니다.**

### 4.5 같은 프롬프트 짝 비교 및 이진 TF-IDF+LR train 전이 사전 점검

**같은 프롬프트 짝(A · B)의 짝 효과 크기(`dz`)와 train-only 4-view SVC 쌍 점수 분리력:**

| 쌍 (A · B) | 출처 | 짝 수 | 단어 수 `dz` | 길이비 중앙 (B/A) | 문장 길이 `dz` | 단어 길이 `dz` | 9글자+ `dz` | 하이픈 DF (A / B) | train SVC 쌍 AUC / 짝 정확도 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `gemini-3.7 · 3.8` | `train` | 150 | +0.2126 | 0.8257 | +0.1658 | +0.1121 | +0.1557 | 0.180 / 0.100 | 0.6183 / 0.6200 |
| | `c0nn1e` 전체 | 4,371 | −0.1058 | 1.0000 | +0.1302 | +0.0908 | +0.0899 | 0.475 / 0.411 | 0.5446 / 0.5644 |
| | `c0nn1e` `clean` | 3,418 | −0.1329 | 1.0000 | **+0.1672** | **+0.0716** | **+0.0760** | **0.425 / 0.360** | 0.5456 / 0.5655 |
| `glm-5.3 · flash` | `train` | 150 | −0.1066 | 1.0836 | +0.0138 | −0.0788 | −0.0076 | 0.420 / 0.427 | 0.4663 / 0.4733 |
| | `markbarney` | 977 | **+0.0454** | **0.9459** | **+0.2148** | **+0.2190** | **+0.2420** | 0.408 / 0.401 | 0.4705 / 0.4780 |

- **`c0nn1e` `clean_pair`는 길이 외의 핵심 문체 방향이 `train`과 일치합니다.** 문장 길이 `dz`(+0.1672 vs train +0.1658), 단어 길이 `dz`(+0.0716 vs +0.1121), 하이픈 복합어(3.7이 +6.5%p 높음 vs train +8.0%p) 모두 같은 방향입니다. 단어 수 길이비가 1.000으로 맞춰져 있어, 길이 편향 없이 순수 문체 신호를 보강할 수 있습니다.
- **`markbarney`의 `glm-5.3 · flash` 짝은 생성 설정 차이(`glm-5.3` `reasoning=low` vs `flash` `temperature=0.3`)가 문체 차이로 짙게 나타납니다.** `train`에서는 단어 길이·9글자+ 단어 비율 `dz`가 −0.08 / −0.01로 거의 차이가 없는데, `markbarney`에서는 **+0.219 / +0.242**로 반대 방향의 큰 차이가 생겼습니다(추정: `temp=0.3`의 보수적 샘플링 영향).

**이진 TF-IDF+LR(`08_hard_pairs.md` 5.4절과 동일 설정)의 `train.csv` 전이 AUC 사전 점검:**

외부 데이터만으로 두 라벨 이진 분류기를 학습해 `train.csv`의 해당 두 라벨(300지문, 150짝)에서 잰 쌍 AUC와 같은 프롬프트 짝 정확도입니다.

| 쌍 (A · B) | 외부 학습 구성 | 행 수 (A / B) | `train` 쌍 AUC | `train` 짝 정확도 | 기준(`pool25`) 대비 AUC |
|---|---|---:|---:|---:|---:|
| `gemini-3.7 · 3.8` | `pool25` 단독 | 3,541 / 23,601 | 0.6044 | 0.6133 | — |
| | `c0nn1e` `clean_pair` 단독 | 3,418 / 3,418 | 0.6148 | 0.6333 | +0.0104 |
| | `c0nn1e` 전체 단독 | 4,377 / 4,371 | 0.6338 | 0.6667 | +0.0294 |
| | `pool25 + c0nn1e clean_pair` | 6,959 / 27,019 | 0.6262 | 0.6133 | +0.0218 |
| | **`pool25 + c0nn1e(no em) + mb 3.7(no em)`** | **8,051 / 27,515** | **0.6557** | **0.6600** | **+0.0513** |
| `gpt-5.5 · kimi-k3` | `pool25` 단독 | 14,361 / 10,516 | 0.8490 | 0.8733 | — |
| | **`pool25 + markbarney kimi-k3`** | 14,361 / 11,505 | **0.8611** | **0.8800** | **+0.0121** |
| `fable-5 · glm-5.3` | `pool25` 단독 | 12,773 / 12,450 | 0.6092 | 0.6443 | — |
| | `pool25 + markbarney glm-5.3` | 12,773 / 13,448 | 0.6170 | 0.6510 | +0.0078 |
| `glm-5.3 · flash` | `pool25` 단독 | 12,450 / 12,745 | 0.6001 | 0.5667 | — |
| | `markbarney` 단독 | 998 / 979 | **0.4531** | **0.4467** | **−0.1470** |
| | `pool25 + markbarney` | 13,448 / 13,724 | 0.5973 | 0.5867 | −0.0028 |

- `gemini-3.7 · 3.8`에서 `c0nn1e(no em) + markbarney 3.7(no em)` 추가 시 `3.7` 행 수가 3,541 → **8,051행(2.27배)**으로 늘어나며, 이진 TF-IDF+LR의 `train` 전이 AUC가 **0.6044 → 0.6557(+0.0513)**, 짝 정확도가 **0.6133 → 0.6600(+0.0467)**으로 가장 크게 올랐습니다. (18-클래스 학습에서는 em dash가 Claude 오분류를 유발하므로 4.4절 근거대로 **em dash 제외 필터**를 유지해야 합니다.)
- `glm-5.3 · flash`에서는 `markbarney` 단독 전이 AUC가 **0.4531**로 찍기(0.50)보다 낮아, **`markbarney`의 `glm-5.3-flash`(`temp=0.3`)는 제외**하는 것이 맞습니다.

---

## 5. 다음 단계: 외부 무료 API 키 확보 시 가능 범위 (B안 참고)

지금 단계에서는 외부 API 가입·키 발급을 하지 않았습니다. 추후 자체 무료 생성이 필요해 사용자가 직접 키를 발급해 `out/aug_pairs/secrets/`(git 제외, 권한 600)에 넣는다면 아래 범위까지 무료 생성이 가능합니다.

| 키(서비스) | 발급처 | 가능 모델 | 무료 한도 | 예상 활용 및 주의점 |
|---|---|---|---|---|
| **NVIDIA NIM 키** | `https://build.nvidia.com` | `z-ai/glm-5.3-flash` | ~40 RPM, 전화 인증·카드 불필요 | `glm-5.3-flash`를 `temp=1` 기본 설정으로 대량 보강 가능. `glm-5.3`·`kimi-k3`는 없음 |
| **AIHubMix 키** | `https://aihubmix.com` | `coding-glm-5.3-free`, `coding-glm-5.3-flash-free`, `coding-kimi-k3-free` | 5 RPM, 100 RPD (신규 ~10회 체험 후 $1 충전 필요 가능) | `glm-5.3`·`flash`·`kimi-k3` 동일 설정 짝 생성 가능(일 100건). `coding-` 문체 파일럿(30~50건) 검증 필수 |
| **Google AI Studio 키** | `https://aistudio.google.com/apikey` | `gemini-3.6-flash`, `gemini-3.8-flash` | 동적 ~5–15 RPM, ~20–1,500 RPD | `3.8`은 이미 풀 23k+이고 `3.7`은 리라우팅되므로 실익 작음. 11월 em dash 드리프트 주의 |
| **Alibaba DashScope (싱가포르) 키** | `https://modelstudio.console.alibabacloud.com` | `qwen3.8-max` | 신규 1M 토큰(90일, 1회) | "Free Quota Only" 스위치 필수. `markbarney` +999행으로 1차 보강 후 필요 시 검토 |

- **`claude-fable-5`, `claude-opus-4-6/4-8/5`, `gpt-5.6-luna/sol/terra`, `gemini-3.7-flash`는 무료 외부 API가 없습니다.** 이 중 `gemini-3.7-flash`는 이번 공개 데이터(`c0nn1e` + `markbarney`)로 +4,510행(em dash 제외 기준)을 무료 확보했습니다. `claude-opus` 3종은 Open Pool v17(11-25)에 `tadeuhayashida/ntl-gen003-claude-panel`(5,927행)이 이미 추가되었습니다.

---

## 6. S1에 대한 다음 가설 제안

아래 두 가설은 모두 **추가 비용 $0**, 호스트 판정 100% 준수, 기존 데이터셋에 덮어쓰기 없이 즉시 실험 가능합니다.

### 제안 A (최우선): `gemini-3.7 · 3.8` 보강 (`c0nn1e` + `markbarney` 3.7, em dash 제외)

- **추가 데이터**:
  - `c0nn1e` 중 `format_ok=True` & `has_em_dash=False` & `sim_train_prompt < 0.1840` (`gemini-3.7-flash` 최대 3,659행, `gemini-3.8-flash` 최대 3,914행; 또는 균형 짝 `clean_pair=True` 각 3,418행).
  - `markbarney` 중 `gemini-3.7-flash` & `has_em_dash=False` & `max_cos_train < 0.30` & `sim_train_prompt < 0.1840` (최대 851행).
  - 합계: `gemini-3.7-flash` 약 **+4,400행**(기존 3,541 → 약 **7,900행**, 2.2배), `gemini-3.8-flash` 약 **+3,400~3,900행**.
- **검증 단계·비용·시간**:
  1. **1차 CPU n-gram 검증 (`expq`, 약 25분, RAM ~6.5GB)**: H3 기준선(Open Pool v17 n-gram)에 위 행만 추가(또는 `gemini-3.7-flash` 표본 상한을 3,541 → 5,000으로 채움)해 5-fold OOF 비교. 판단 기준: `gemini-3.7 · 3.8` 쌍 AUC 증가 및 v10 블렌드·게이트 뒤 OOF BA 개선(프롬프트 150개 paired bootstrap).
  2. **2차 GPU 검증 (1차 통과 시, Colab/Kaggle T4)**: DeBERTa 또는 LoRA Stage 1에 추가해 `gemini-3.7 · 3.8` 쌍 AUC(v10 현재 0.690)와 `gemini-3.7` recall 개선 확인.

### 제안 B (선택 보강): `markbarney` 고품질 3라벨(`kimi-k3`, `qwen3.8-max`, 선택 `glm-5.3`) 추가

- **추가 데이터**: `markbarney`에서 `glm-5.3-flash`(`temp=0.3`, 979행)는 **제외**하고, `words ∈ [36, 275]`·`max_cos_train < 0.30`·`sim_train_prompt < 0.1840` 필터를 통과한 **`kimi-k3`(최대 988행, 충실도 1.05)**, **`qwen3.8-max`(최대 999행, 충실도 0.82)**, 선택적으로 **`glm-5.3`(최대 996행)**만 추가.
- **기대 효과·비용·시간**: Open Pool v17에서 `kimi-k3`는 reasoning 혼재로 충실도(0.43)가 가장 낮고, `qwen3.8-max`는 4,566행으로 2번째로 적은 라벨입니다. 1차 검증은 제안 A와 묶거나 단독으로 CPU n-gram(`expq`, 약 25분, ~6.5GB)에서 `kimi-k3` recall(v10 0.473)·`gpt-5.5 · kimi-k3` 쌍 AUC·`qwen3.8-max` recall 변화를 확인합니다.

---

## 7. 파일과 재현

| 경로 | 용도 | 비고 |
|---|---|---|
| [analysis_v11/AUG_pairs/mp_client.py](../analysis_v11/AUG_pairs/mp_client.py) | 초기 조사 시 만든 Model Proxy 클라이언트 | 호스트 판정에 따라 학습 데이터 생성에 미사용 |
| [analysis_v11/AUG_pairs/probe_models.py](../analysis_v11/AUG_pairs/probe_models.py) | 초기 Model Proxy 모델 조회 스크립트 | 위와 동일 |
| [analysis_v11/AUG_pairs/check_public_aug.py](../analysis_v11/AUG_pairs/check_public_aug.py) | 신규 공개 데이터셋 2종 형식·중복·누수·문체·n-gram·짝·이진 전이 점검 | 재현 시 최대 RSS 약 5.7GB(27분)이므로 **`expq`로 제출** |
| `data/aug_pairs/c0nn1e_gemini_37_38/generations.csv` | `c0nn1e` 원본 데이터(11MB, CC BY-SA 4.0) | `data/`는 git 제외 |
| `data/aug_pairs/markbarney_five_models_1k/passages.csv` | `markbarney` 원본 데이터(5.1MB, 편집물 CC BY 4.0) | `data/`는 git 제외 |
| `out/aug_pairs/thread_752084.json` | Discussion #752084 호스트 판정 원문 JSON | `out/`은 git 제외 |
| `out/aug_pairs/quality_check.log`, `quality_check.json` | 품질 점검 전체 로그·수치 JSON | `out/`은 git 제외 |
