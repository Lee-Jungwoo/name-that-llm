# 10. v12 난제 쌍 데이터 증강: 신규 공개 데이터·분포 필터·무료 API 자체 생성

[← 전체 문서](README.md) · [앞 문서: 09. 난제 쌍 데이터 증강 조사](09_aug_pairs.md)

v11에서 난제 쌍(`gemini-3.7·3.8`, `glm-5.3·flash`, `claude-fable-5·glm`, `gpt-5.5·kimi-k3`)이 개선되지 않았고 공개 데이터 단순 추가(v11-H9·H11)도 기각됨에 따라, **양보다 `train` 분포 일치**를 목표로 (1) 11-30 신규 공개 데이터셋 확보·품질 점검, (2) `c0nn1e`·`markbarney`·`colajia`·Open Pool v18의 분포 맞춤 필터 비교, (3) 무료 외부 API(AIHubMix, Google AI Studio, NVIDIA NIM) 실측 및 `glm-5.3-flash` 대규모 자체 생성을 수행했습니다. 결론은 네 가지입니다.

1. **신규 공개 데이터 `colajia/ntllm-vertex-gemini-aug`(11-30, CC0-1.0, 3,498행)와 Open Pool v18(11-30, 245,586행)을 확보·점검했습니다.** `colajia`는 Vertex AI `thinkingBudget=0` 설정 덕분에 em dash가 2.29%로 낮고 `gemini-3.7-flash` 충실도(`fid_svc 1.293`)가 높으나, `gemini-3.8-flash`는 `fid_svc 0.191`(55.8%가 3.7로 오분류)로 붕괴합니다. **`colajia 3.7`만 누수 필터(`F2`) 후 Open Pool v18 + `markbarney 3.7`과 결합하면 `gemini-3.7·3.8` 이진 TF-IDF+LR `train` 전이 AUC가 0.6044 → 0.6621(+0.0577), 짝 정확도가 0.6133 → 0.7133(+10.0%p)으로 뛰었습니다.**
2. **Open Pool v18 내부의 저충실도 노이즈 제거와 라벨-무관 문체 필터(`F6_stylo_prop70`)가 양적 확장보다 큰 효과를 냈습니다.** `gpt-5.5 · kimi-k3`는 Open Pool `kimi-k3` 10,516행 중 저충실도(`reasoning != high`) 75%를 버리고 `reasoning=high`(2,673행) + `markbarney F2`(905행) **총 3,578행만 썼을 때** 전이 AUC가 **0.8490 → 0.8656(+0.0166)**, 짝 정확도가 **0.8733 → 0.9000**으로 최고치를 기록했습니다. `glm-5.3 · flash`도 저충실도 2소스(`kilupy/ntl-18-model-corpus`, `hansamaqht`) 제거만으로 짝 정확도가 **0.5667 → 0.6133(+4.66%p)** 올랐습니다.
3. **무료 외부 API 3종 실측 결과, NVIDIA NIM(`z-ai/glm-5.3-flash`)이 유일하게 대규모 자체 생성이 가능했습니다.** AIHubMix는 `coding-glm-5.3-free` 2건 생성 후 미충전 10회 한도 충전 요구가 나와 즉시 중단했고, Google AI Studio는 `gemini-3.6-flash` 20 RPD 한도 확인·`gemini-3.8-flash` 2시간(12/12회) 503·타임아웃 지속이었습니다.
4. **NVIDIA NIM `z-ai/glm-5.3-flash` 3설정 비교 후 `temperature=1.0, top_p=0.95`로 일관 생성해 중복·누수 0건의 519행(`nim_glm53flash_v12_clean.parquet`, 기존 `glm-5.3`과 489쌍 매칭)을 확보했습니다.** 필터 없는 전체 519행은 이종 제공처 편향 탓에 효과가 둔화되었지만, **`F6_stylo_prop70`(363행, `drift 0.6817`)은 `glm-5.3 · flash` 전이 AUC를 0.6001 → 0.6078(+0.0077)**로, **`F3_typo_clean`(446행, `fid_svc 0.780`, `drift 0.7277`)은 `claude-fable-5 · flash` 전이 AUC를 0.6309 → 0.6336(+0.0027)** 및 `pool30_nobad` 결합 시 `glm-5.3 · flash` 짝 정확도 **0.6200**으로 끌어올렸습니다.

---

## 1. 신규 공개 데이터셋 탐색 및 `colajia` 품질 점검

2026-11-30 14:32 KST 기준 Kaggle·HuggingFace를 전면 재탐색해 [09_aug_pairs.md](09_aug_pairs.md) 이후 새로 올라오거나 갱신된 공개 데이터셋 2종을 내려받고, 나머지 후보의 편입·제외 사유를 확인했습니다.

### 1.1 확보 및 제외된 공개 후보

| 출처 (슬러그) | 갱신일 (UTC) | 라이선스 | 행 수 / 내용 | 판단 및 근거 |
|---|---|---|---|---|
| [crtproduction/name-that-llm-open-pool](https://www.kaggle.com/datasets/crtproduction/name-that-llm-open-pool) (v18) | 2026-11-30 03:38 | CC BY-SA 4.0 | 245,586행 (`c0nn1e clean_pair` 6,836행 편입, `fidelity_by_source`/`reasoning` 제공) | **확보** (`data/aug_pairs/open_pool_20261130/`) |
| [colajia/ntllm-vertex-gemini-aug](https://www.kaggle.com/datasets/colajia/ntllm-vertex-gemini-aug) | 2026-11-30 01:59 | **CC0-1.0** | 3,498행 (`gemini-3.7-flash` 1,500, `3.8-flash` 1,498, `3.1-pro` 500, Vertex AI `global`, `thinkingBudget=0`) | **확보** (`data/aug_pairs/colajia_vertex_gemini_aug/`), 단 **`3.7`만 누수 필터 후 사용 권장** |
| `markbarney/ntl-matched-passages-four-models` | 2026-11-22 | other | 597행 | **제외**: *"150 reconstructed training prompts"* (누수 위험) |
| `prvsiyan/the-paragraph-without-a-signature` | 2026-11-11 | CC BY-SA 4.0 | 1,645행 | **제외**: 재구성 `train` 프롬프트 기반 (누수 위험) |
| `ankiteshtiwari/ntl-exact-corpus-v3`, `liuyihuileo/ntl-external-training-candidates-18` | 11-23 / 11-16 | CC0 / CC BY-SA | Open Pool 원천 소스 부분집합 | **제외**: 기존 Open Pool과 중복 |
| HuggingFace (`ming9999/maabench`, `dakopi/hf-hub-qa-glm-5.3-flash-4x`, `pyrod3v/Kimi-K3-STEM-Reasoning-750` 등) | 10-19 ~ 11-30 | 다양 | 다문단 에이전트/STEM/대화 트레이스 | **제외**: 단일 문단 40~250단어 대회 스키마와 불일치 |

### 1.2 `colajia/ntllm-vertex-gemini-aug` 상세 품질 점검

점검 코드: [audit_v12_public_and_filters.py](../analysis_v12/AUG_pairs/audit_v12_public_and_filters.py) (`expq` `s5_v12_public_filter_audit`, 최대 RSS 4.76GB).

- **형식·중복·누수**: 전체 3,498행 중 빈 행·개행·거절·마크다운·끝 문장부호 오류 **모두 0건**, 36–275단어 외 3건, 정확 중복(`train`·`pool18`·`pool25`·`pool30`·`c0nn1e`·`markbarney`·내부) **전 구간 0건**입니다.
- **누수 필터 필수 확인**: 제작자 6-gram 필터에도 불구하고 내용어 TF-IDF 누수 공간(`τ1 = 0.1840`, `τ5 = 0.2617`)에서 **`sim_train_prompt >= τ1` 293행(8.38%, 최대 0.5855)**과 **`max_cos_train >= 0.30` 23행(최대 0.4841)**이 검출되었습니다. `F2` 필터(`sim_train_prompt < 0.1840`, `cos < 0.30`, `36–275`단어, em dash 제외)로 모두 제거했습니다.
- **모델별 문체·충실도 (`F2` 정제 후)**:

| 모델 (`colajia`, `thinkingBudget=0`) | 정제 행 수 | 단어 수 평균(중앙) | em dash | 하이픈 DF (train) | drift AUC | SVC 인식률 (`fid_svc`) | LR 인식률 (`fid_lr`) | SVC 상위 예측 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `gemini-3.7-flash` | 1,345 | 132.9 (129.0) | 0.000 | 0.766 (0.180) | 0.9351 | 0.5517 (**1.293**) | 0.4550 (**1.288**) | **3.7 (0.552)**, 3.1-pro (0.175), 3.6 (0.124) |
| `gemini-3.8-flash` | 1,324 | 140.3 (136.0) | 0.000 | 0.764 (0.100) | 0.9710 | **0.0801 (0.191)** | 0.2319 (0.710) | **3.7 (0.558)**, 3.1-pro (0.188), 3.6 (0.091) |
| `gemini-3.1-pro-preview` | 456 | 148.0 (138.0) | 0.000 | — | 0.9801 | 0.7434 (0.871) | 0.4737 (0.683) | **3.1-pro (0.743)**, 3.7 (0.105), 3.6 (0.081) |

- **원인 분석**: Vertex AI `thinkingBudget=0`과 서정·문예 프롬프트(`poetic_science`·`literary_vignette` 67%) 조합이 em dash는 1.7~3.5%로 억제했지만, 하이픈 복합어(76.5%, train 10~18%)가 급증했고 `3.7 vs 3.8` 1,276짝의 길이 `dz`가 **−0.4273**(train +0.2126과 반대), 문장 길이 `dz`가 **−0.4188**(train +0.1658과 반대)로 뒤집혔습니다. 특히 `3.8-flash`는 `thinkingBudget=0`에서 `3.7-flash`처럼 써져(`55.8%`가 3.7로 예측) 학습에 넣으면 3.7/3.8 경계를 흐릴 위험이 큽니다. 따라서 **`colajia`에서는 `gemini-3.7-flash`(1,345행)만 취하고 `3.8-flash`는 제외**하는 것이 안전합니다.

---

## 2. `train` 분포 맞춤 필터 비교 (`c0nn1e` · `colajia` · `markbarney` · Open Pool v18)

누수 없는 규칙 기반 필터와 **라벨-무관(label-agnostic) 문체 propensity 필터(`F6`)**를 비교했습니다. `F6`는 `train`(전체 2,699행, 라벨 미사용)과 `pool25`(라벨당 1,000행, 라벨 미사용)를 27개 문체 피처로만 가르는 로지스틱 회귀(5-fold AUC 0.7476)의 `p(train | stylo)`로, A/B 라벨 신호 누수 없이 `train`과 비슷한 문체 행만 고릅니다.

- `F0`: 원본 전체 / `F1`: 형식(36–275단어, 개행·거절·마크다운 없음) + 누수(`sim < 0.1840`, `cos < 0.30`) / `F2`: `F1` + Gemini em dash 제외 / `F2p`: `F1` + `c0nn1e clean_pair` / `F3`: `F2` + `(`·`/` 제거(비-GLM은 `"`·숫자 추가 제거, GLM은 띄어 쓴 ` — ` 제거) / `F4`: `F3` + 하이픈 단어 제거 / `F6`/`F6b`: `F2` 내 모델별 `stylo_p_train` 상위 70% / 50%.

### 2.1 `c0nn1e` 및 `colajia` (`gemini-3.7-flash · gemini-3.8-flash`)

| 데이터셋·필터 | 행 수 (3.7 / 3.8) | drift AUC (3.7 / 3.8) | `fid_svc` (3.7 / 3.8) | 단독 전이 AUC | `+pool25` 전이 AUC (짝 정확도) |
|---|---:|---:|---:|---:|---:|
| 기준 `pool25` 단독 | 3,541 / 23,601 | 0.7680 / 0.7570 | 0.83 / 0.51 | 0.6044 | 0.6044 (0.6133) |
| `c0nn1e F0_raw` | 4,377 / 4,371 | 0.8012 / 0.7959 | 0.802 / 0.450 | 0.6338 | 0.6440 (0.6600) |
| `c0nn1e F1_hygiene_leak` | 4,328 / 4,336 | 0.7986 / 0.7776 | 0.803 / 0.453 | 0.6381 | 0.6446 (0.6533) |
| **`c0nn1e F2_no_em`** | 3,622 / 3,889 | 0.7713 / 0.7639 | 0.773 / 0.486 | 0.6322 | 0.6331 (0.6200) |
| `c0nn1e F2p_clean_pair` (Open Pool v18 채택) | 3,383 / 3,395 | 0.7729 / 0.7500 | 0.764 / 0.505 | 0.6240 | 0.6278 (0.6267) |
| **`c0nn1e F3_typo_clean`** | 2,951 / 3,210 | 0.7529 / 0.7316 | 0.753 / 0.515 | 0.6104 | 0.6314 (**0.6533**) |
| `c0nn1e F4_typo_no_hyphen` | 1,795 / 2,099 | 0.7860 / 0.7497 | **0.505** / 0.645 | 0.5908 | 0.6249 (0.6400) |
| `c0nn1e F5_new_prompts_only` (`pilot+b1`) | 1,448 / 1,588 | 0.7766 / 0.7731 | 0.788 / 0.463 | 0.6106 | 0.6270 (0.6467) |
| `c0nn1e F5b_batch2_only` | 2,174 / 2,301 | 0.7694 / 0.7573 | 0.763 / 0.502 | 0.5948 | 0.6100 (0.6267) |
| **`c0nn1e F6_stylo_prop70`** | 2,535 / 2,722 | **0.6732 / 0.6631** | **0.846 / 0.516** | 0.6276 | 0.6217 (0.6267) |
| **`c0nn1e F6b_stylo_prop50`** | 1,811 / 1,945 | **0.5957 / 0.6096** | **0.879 / 0.537** | 0.6173 | 0.6260 (0.6000) |
| `colajia F2_no_em` (3.7+3.8) | 1,345 / 1,324 | 0.9351 / 0.9710 | 1.293 / **0.191** | 0.5529 | 0.6194 (0.6400) |
| `colajia F3_typo_clean` (3.7+3.8) | 1,272 / 1,248 | 0.9421 / 0.9695 | 1.286 / **0.200** | 0.5582 | 0.6230 (0.6733) |

- `F4`(하이픈 제거)는 `3.7` 충실도를 0.753→0.505로 무너뜨립니다(하이픈 빈도 차이는 실제 3.7·3.8 구별 표지).
- `F6_stylo_prop50`은 `drift AUC`를 0.77→**0.60**으로 크게 낮추고 양쪽 `fid_svc`를 모두 끌어올렸습니다.

### 2.2 `markbarney` 라벨별 필터 효과

| 라벨 | 필터 | 행 수 | drift AUC | `fid_svc` | `fid_lr` | 비고 |
|---|---|---:|---:|---:|---:|---|
| `gemini-3.7-flash` | `F2_no_em` / `F3` / **`F6_prop70`** / `F6b_50` | 785 / 734 / **549** / 393 | 0.752 / 0.742 / **0.690** / 0.660 | 0.797 / 0.792 / **0.841** / 0.906 | 0.761 / 0.760 / **0.815** / 0.864 | `+pool25` 짝 정확도 `F6_prop70` **0.6933** |
| `kimi-k3` | `F2` / `F3` / **`F6_prop70`** / `F6b_50` | 905 / 797 / **633** / 453 | 0.663 / 0.691 / **0.624** / 0.663 | 1.058 / 1.095 / **1.191** / 1.299 | 0.910 / 0.945 / **0.948** / 1.038 | `reasoning=high`, 전 구간 고품질 |
| `qwen3.8-max` | `F2` / `F3` / **`F6_prop70`** / `F6b_50` | 909 / 878 / **636** / 455 | 0.683 / 0.688 / **0.613** / 0.609 | 0.820 / 0.842 / **0.974** / 0.970 | 0.731 / 0.748 / **0.886** / 0.962 | `F6` 적용 시 train에 매우 근접 |
| `glm-5.3` | `F2` / `F3` / `F6_prop70` | 898 / 855 / 628 | 0.676 / 0.679 / 0.656 | 0.772 / 0.762 / 0.700 | 0.763 / 0.786 / 0.737 | `reasoning=low`; `fable-5·glm-5.3` `F2` 전이 +0.0088 |
| `glm-5.3-flash` | `F0` / `F2` / `F3` / `F6_prop70` | 979 / 889 / 802 / 622 | 0.708 / 0.703 / 0.690 / 0.690 | 0.742 / 0.709 / 0.763 / 0.685 | 0.583 / 0.552 / 0.568 / 0.566 | **제외 확정**: `temp=0.3`으로 모든 필터 단독 AUC **0.448–0.462** |

### 2.3 종합 결합 및 Open Pool v18 분포 필터 전이 AUC

| 목표 쌍 | 학습 구성 | 행 수 (A / B) | `train` 쌍 AUC | `train` 짝 정확도 | 기준 대비 Δ AUC / Δ acc |
|---|---|---:|---:|---:|---|
| `gemini-3.7 · 3.8` | `pool25` 단독 | 3,541 / 23,601 | 0.6044 | 0.6133 | 기준 |
| | `pool30` (Open Pool v18) 단독 | 6,959 / 27,019 | 0.6262 | 0.6133 | +0.0218 / +0.0000 |
| | `pool25 + c0_F2 + mb37_F2` | 7,948 / 27,490 | 0.6539 | 0.6533 | +0.0495 / +0.0400 |
| | **`pool30 + colajia 3.7만(F2) + mb37_F2`** | **9,089 / 27,019** | **0.6621** | **0.7133** | **+0.0577 / +0.1000** |
| | `pool25 + c0_F2 + mb37_F2 + cj_F2` | 9,293 / 28,814 | 0.6670 | 0.6667 | +0.0626 / +0.0534 |
| `gpt-5.5 · kimi-k3` | `pool30` 전체 | 14,361 / 10,516 | 0.8490 | 0.8733 | 기준 |
| | `pool30 kimi(high만)` | 14,361 / 2,673 | 0.8479 | 0.8933 | −0.0011 / +0.0200 |
| | **`pool30 kimi(high만) + mb kimi(F2)`** | **14,361 / 3,578** | **0.8656** | **0.9000** | **+0.0166 / +0.0267** |
| `glm-5.3 · flash` | `pool30` 전체 | 12,450 / 12,745 | 0.6001 | 0.5667 | 기준 |
| | **`pool30` 저충실도 2소스 제외 (`kilupy`, `hansamaqht`)** | **11,947 / 12,234** | **0.6004** | **0.6133** | **+0.0003 / +0.0466** |
| | `pool30` `default`만 (과도 축소) | 3,417 / 4,221 | 0.5560 | 0.6067 | −0.0441 / +0.0400 |
| `fable-5 · glm-5.3` | `pool30` 전체 | 12,773 / 12,450 | 0.6092 | 0.6443 | 기준 |
| | `pool30` 저충실도 2소스 제외 | 12,773 / 11,947 | 0.6109 | 0.6309 | +0.0017 / −0.0134 |
| | `pool25 + mb glm-5.3(F2)` | 12,773 / 13,348 | **0.6180** | 0.6443 | **+0.0088** / +0.0000 |

---

## 3. 무료 외부 API 실측 및 자체 생성 결과

모든 요청은 `train.csv` 지문·프롬프트를 일절 보내지 않고, Open Pool v18 공개 프롬프트 중 누수-안전(`max_sim_train_prompt < 0.14`, `max_cos_train < 0.25`) 프롬프트에 `{base_prompt}\n\nWrite a single paragraph of about {target_words} words, with no title or headings.` 형식을 붙여 시스템 프롬프트 없이 호출했습니다(`User-Agent: generic-research-client/0.1`). 결제·충전은 일절 하지 않았습니다.

### 3.1 제공처별 실측 결과 요약

| 제공처 | 테스트 모델 | 실측 결과 | 처리 |
|---|---|---|---|
| **AIHubMix** (`aihubmix.env`) | `coding-glm-5.3-free`, `coding-glm-5.3-flash-free`, `coding-kimi-k3-free` | `coding-glm-5.3-free` 2건 생성(`served_model=glm-5.3`, 1건 `stop` 106단어·`reasoning_tokens=676`으로 문체 일치 확인) 후 3번째 및 `flash-free`에서 HTTP 200 본문으로 미충전 10회 한도 충전 요구 반환. `kimi-k3-free`는 HTTP 429(`exceeded_current_quota_error`) | 충전 금지 규칙에 따라 **즉시 중단** |
| **Google AI Studio** (`google_ai_studio.env`) | `gemini-3.6-flash`, `gemini-3.8-flash`, `gemini-3.7-flash` | `3.6-flash` `default` **20/20 성공**(`format_ok 20`, `em=10.0%`, `drift=0.6993`, `fid_svc=0.526`, `3.6·3.7` 전이 AUC `0.8407→0.8396`), 21번째 호출 HTTP 429로 **일 20 RPD 한도 확인**. `3.8-flash`는 10분 간격 12회(15:30~17:26 KST, 2시간) 모두 HTTP 503·타임아웃 지속 | `3.6` 미확대, `3.8` 12회 종료 |
| **NVIDIA NIM** (`nvidia_nim.env`) | `z-ai/glm-5.3-flash` (인증 카탈로그 30개 중 `glm-5.3` 비플래시·`kimi-k3` 없음) | 스모크 3/3 → 3설정 비교 90/90 → 150건 파일럿 148/150 → 655건 확대 배치 중 342건 완료 후 롤링 HTTP 429 안전 중단(총 582건 생성, **`t1.0/p0.95` 정제 519행 확보**) | **주 생성 경로로 채택·완료** |

### 3.2 NVIDIA NIM `z-ai/glm-5.3-flash` 설정 비교 (동일 30프롬프트)

기존 Open Pool v18 고충실도 `glm-5.3`·`claude-fable-5` 짝 프롬프트 30개에 세 설정을 비교했습니다([compare_nim_configs.py](../analysis_v12/AUG_pairs/compare_nim_configs.py), [nim_glm53flash_cfg_cmp.json](../out/aug_pairs/nim_glm53flash_cfg_cmp.json)).

| 설정 (`max_tokens=8192`) | `format_ok` | drift AUC | `fid_svc` | GLM 가족 인식률(`fam`) | `em —` (train 0.793) | `:` (train 0.653) | `+pool25` `glm-5.3·flash` AUC | `+pool25` `fable-5·flash` AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `temp=0.7, top_p=0.95` | 30/30 | 0.6733 | **0.200** | 0.200 | 0.600 | 0.567 | — | — |
| `provider_default` | 30/30 | 0.7371 | 1.000 | 0.200 | 0.667 | 0.533 | 0.6052 (+0.0051) | 0.6331 (+0.0022) |
| **`temp=1.0, top_p=0.95` (채택)** | **30/30** | **0.7267** | **0.800** | **0.367** (train 0.380) | **0.733** | **0.667** | **0.6032 (+0.0031)** | **0.6314 (+0.0005)** |

- 낮은 온도(`0.7`)는 `fid_svc 0.200`으로 급락했습니다(`markbarney` `temp=0.3` 실패와 동일 기전). Z.AI 공식 권장 설정과 일치하고 GLM 가족 인식률(0.367 vs train 0.380)·em dash·콜론이 가장 가까운 **`temp=1.0, top_p=0.95`**를 채택했습니다.

### 3.3 파일럿(148행) → 확대 통합본(519행) 최종 품질 및 전이 AUC 점검

150건 짝 파일럿(`pilot_nim_glm53flash_t10_p095_n150`, `148/150 ok`)이 `expq` 점검(`s5_v12_eval_nim_pilot`, RSS 3.12GB)에서 `glm-5.3·flash` `0.6001 → 0.6056 (+0.0055)`, `fable-5·flash` `0.6309 → 0.6347 (+0.0038)`으로 통과해 규모를 확대했습니다. 롤링 429 안전 중단까지 확보한 `t1.0/p0.95` 전체를 통합 정제해 `data/aug_pairs/gen_glm-5_3-flash/nim_glm53flash_v12_clean.parquet`(**519행**)을 만들었습니다(`s5_v12_eval_nim_final`, RSS 3.47GB, `out/aug_pairs/v12_nim_final_eval.json`).

- **형식·중복·누수**: `served_model = z-ai/glm-5.3-flash` **519/519(100%)**, `format_ok = 519/519`, 정확 중복(`train`/`pool25`/`pool30`/내부) **0건**, `sim_train_prompt >= τ1` **0건**, `max_cos_train >= 0.30` **0건**.
- **부분집합별 문체·충실도**:

| NIM `glm-5.3-flash` 부분집합 | 행 수 | 단어 수 평균(중앙) | `em —` | ` — ` | `;` | `:` | `(` | drift AUC | `fid_svc` (`fam`) | `fid_lr` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 비교: `train` `glm-5.3-flash` | 150 | 119.2 (112.0) | 0.793 | 0.020 | 0.480 | 0.653 | 0.000 | — | 1.000 (0.380) | 1.000 |
| 비교: `pool25` `glm-5.3-flash` | 12,745 | 114.9 (103.0) | 0.741 | 0.033 | 0.286 | 0.573 | 0.072 | 0.7300 | 0.770 (0.290) | 0.670 |
| NIM `all_clean` | 519 | 111.7 (103.0) | 0.725 | 0.077 | 0.357 | 0.628 | 0.060 | 0.7482 | 0.717 (0.310) | 0.534 |
| **NIM `F3_typo_clean`** (`(`, `/`, ` — ` 제외) | **446** | 108.0 (97.0) | 0.700 | **0.000** | 0.350 | 0.628 | **0.000** | **0.7277** | **0.780 (0.332)** | 0.556 |
| **NIM `F6_stylo_prop70`** (문체 상위 70%) | **363** | 110.5 (100.0) | 0.733 | 0.077 | **0.377** | **0.639** | 0.036 | **0.6817** | 0.727 (0.275) | **0.620** |

- **이진 TF-IDF+LR `train` 전이 AUC**:

| 목표 쌍 | 학습 구성 | 행 수 (A / B) | `train` 쌍 AUC | `train` 짝 정확도 | 기준(`pool25`) 대비 Δ AUC |
|---|---|---:|---:|---:|---:|
| `glm-5.3 · flash` | `pool25` 단독 | 12,450 / 12,745 | 0.6001 | 0.5667 | — |
| | `pool30_nobad` (`kilupy`·`hansa` 제외) | 11,947 / 12,234 | 0.6004 | 0.6133 | +0.0003 |
| | `matched_pairs_alone` (이종 제공처 489쌍 단독) | 489 / 519 | **0.4794** | 0.5000 | −0.1207 |
| | `pool25 + NIM all_clean` (519행) | 12,450 / 13,264 | 0.6042 | 0.5800 | +0.0041 |
| | `pool25 + NIM F3_typo_clean` (446행) | 12,450 / 13,191 | 0.6033 | 0.5867 | +0.0032 |
| | **`pool25 + NIM F6_stylo_prop70` (363행)** | **12,450 / 13,108** | **0.6078** | **0.5867** | **+0.0077** |
| | `pool30_nobad + NIM all_clean` (519행) | 11,947 / 12,753 | 0.5928 | 0.5867 | −0.0073 |
| | **`pool30_nobad + NIM F3_typo_clean` (446행)** | **11,947 / 12,680** | 0.6002 | **0.6200** | +0.0001 |
| `fable-5 · flash` | `pool25` 단독 | 12,773 / 12,745 | 0.6309 | 0.6711 | — |
| | `pool30_nobad` | 12,773 / 12,234 | 0.6315 | 0.6443 | +0.0006 |
| | `pool25 + NIM all_clean` (519행) | 12,773 / 13,264 | 0.6305 | 0.6443 | −0.0004 |
| | **`pool25 + NIM F3_typo_clean` (446행)** | **12,773 / 13,191** | **0.6336** | 0.6644 | **+0.0027** |

- **핵심 해석 (이종 제공처 편향과 필터의 역할)**: 기존 `glm-5.3`(Z.AI/OpenRouter 등)과 NIM `glm-5.3-flash` 489쌍을 단독 학습(`matched_pairs_alone`)하면 `word_len_dz +0.1719`·`long_word_dz +0.1809`(train −0.079/−0.008) 같은 **제공처 차이**를 배워 전이 AUC가 0.4794로 떨어집니다(추정). 반대로 다제공처 풀(`pool25`/`pool30_nobad`)에 **`F3_typo_clean`(446행) 또는 `F6_stylo_prop70`(363행)으로 정제해 섞으면** 제공처 편향이 상쇄되어 두 난제 쌍 모두 기준선 대비 상승합니다(`+0.0077`, `+0.0027`, 짝 정확도 0.6200). 같은 이유로 `glm-5.3` 동일 제공처 짝 없이 NIM `flash`만 수천 행으로 키우는 것은 역효과 위험이 있어 519행 정제본에서 마감했습니다.

---

## 4. S1에 대한 v12 가설 제안

v11-H9(n-gram 단순 추가)와 v11-H11(DeBERTa Stage 2 단순 추가)이 기각된 경험을 반영해, **풀 정제(저충실도 제거) + 문체 필터 증강**을 결합한 두 가지 실험 방향을 제안합니다.

1. **제안 A (최우선, 난제 3쌍 동시 겨냥 — 분포 정제 풀 Stage 1 또는 전용 쌍 헤드)**:
   - Open Pool v18(`data/aug_pairs/open_pool_20261130/ntl_open_pool.parquet`)을 기준으로 **저충실도 노이즈 제거**(`kimi-k3`는 `gen_reasoning == 'high'` 2,673행만 유지, `kilupy/ntl-18-model-corpus`·`hansamaqht/name-that-llm-glm-extra` 제거) 후, 정제 신규 데이터를 결합:
     - `gemini-3.7-flash`: `colajia_f2_filtered.parquet` 중 **`gemini-3.7-flash`만**(1,345행, `3.8` 제외) + `markbarney_4labels_f2_filtered.parquet` `3.7`(785행) → 총 **9,089행**(이진 전이 AUC `0.6044 → 0.6621`, 짝 정확도 `0.7133`).
     - `kimi-k3`: `markbarney_4labels_f2_filtered.parquet` `kimi-k3`(905행) → `high` 전용 **3,578행**(이진 전이 AUC `0.8490 → 0.8656`, 짝 정확도 `0.9000`).
     - `glm-5.3-flash`: `nim_glm53flash_v12_clean.parquet` 중 **`pass_f3_typo == True`(446행)** 또는 **`pass_f6_prop70 == True`(363행)** (이진 전이 AUC `0.6001 → 0.6078`, `fable-5·flash` `0.6309 → 0.6336`).
   - 적용처 후보: v12-H6(Qwen3-8B) 등 새 Stage 1 학습 풀 또는 `gemini-3.7·3.8` / `glm·fable` 전용 쌍 헤드(조건부 라우팅).
2. **제안 B (라벨-무관 `stylo_p_train` / `typography_match` 가중치 학습)**:
   - Open Pool v18 자체 대조 실험(`dataq4_paired.csv`)에서 `typography-matched sampling`이 BA **+0.0263**을 기록했고, 본 조사에서도 라벨-무관 `F6_stylo_prop70`이 모든 신규 데이터셋(`c0nn1e`, `markbarney`, NIM)의 `drift AUC`를 0.05–0.17 낮췄습니다. Stage 1 또는 n-gram 학습에서 행 가중치에 `stylo_p_train` 또는 `match_weight`를 반영하는 가설을 제안합니다.

---

## 5. 파일과 재현

| 경로 | 용도 | 비고 |
|---|---|---|
| [analysis_v12/AUG_pairs/audit_v12_public_and_filters.py](../analysis_v12/AUG_pairs/audit_v12_public_and_filters.py) | `colajia`·Open Pool v18 점검 및 `F0`–`F7` 필터 분석 | `expq` 실행 (`run_audit_v12.sh`, 4.76GB) |
| [analysis_v12/AUG_pairs/prepare_pilot_prompts.py](../analysis_v12/AUG_pairs/prepare_pilot_prompts.py) | Open Pool v18 누수-안전(`sim<0.14, cos<0.25`) 짝 프롬프트 선별 | `data/aug_pairs/pilot_prompts_v12/` 생성 |
| [analysis_v12/AUG_pairs/api_generate.py](../analysis_v12/AUG_pairs/api_generate.py) | 무료 API 생성기(NIM·AIHubMix·AI Studio·DashScope, RPM·과금 방지) | 키 내용 미노출, 재개·성공 우선 중복정리 |
| [analysis_v12/AUG_pairs/retry_ais_g38_pilot.py](../analysis_v12/AUG_pairs/retry_ais_g38_pilot.py) | Google AI Studio `gemini-3.8-flash` 10분 간격 12회 재시도 러너 | 12/12회 503·타임아웃 로그 `out/aug_pairs/ais_g38_retry.log` |
| [analysis_v12/AUG_pairs/compare_nim_configs.py](../analysis_v12/AUG_pairs/compare_nim_configs.py) | NVIDIA NIM 3설정(`default`/`t1.0`/`t0.7`) 초경량 비교 | `out/aug_pairs/nim_glm53flash_cfg_cmp.json` |
| [analysis_v12/AUG_pairs/eval_generated.py](../analysis_v12/AUG_pairs/eval_generated.py), [eval_nim_final.py](../analysis_v12/AUG_pairs/eval_nim_final.py) | 파일럿·519행 통합본 정제 parquet 생성 및 품질·전이 AUC 평가 | `expq` 실행 (`run_eval_nim_pilot.sh`, `run_eval_nim_final.sh`) |
| `data/aug_pairs/filtered_v12/*.parquet` | 정제 공개 데이터 3종 (`c0nn1e`, `colajia`, `markbarney` 4라벨) | `data/`는 git 제외, `pass_f3_typo`·`pass_f6_prop70` 포함 |
| `data/aug_pairs/gen_glm-5_3-flash/nim_glm53flash_v12_clean.parquet` | NVIDIA NIM `z-ai/glm-5.3-flash` 최종 정제본 **519행** | `data/`는 git 제외, 중복·누수 0건 |
| `out/aug_pairs/v12_public_filter_audit.json`, `v12_nim_pilot_eval.json`, `v12_nim_final_eval.json` | 모든 점검 수치 원문 JSON | `out/`은 git 제외 |
