# 12. v14 난제 쌍 데이터 증강: 11/30 이후 신규 공개 데이터 확보·무료 API 완속 수집·제공처 편향 정제

[← 전체 문서](README.md) · [앞 문서: 10. v12 난제 쌍 데이터 증강](10_aug_pairs_v12.md)

실험 12-H9(정제 풀 + S5 v12 데이터 DeBERTa Stage 1b, 게이트+Sinkhorn OOF −0.0056 기각)의 교훈인 **고드리프트·편측 출처 추가의 역효과**를 반영해, v14 무한 실험에서 목표 5개 난제 쌍(`gemini-3.7·3.8`, `glm-5.3·flash`, `claude-fable-5·glm-5.3`, `claude-fable-5·glm-5.3-flash`, `gpt-5.5·kimi-k3`)의 데이터를 다시 확보·정제했습니다. 2026-11-30 이후 새로 공개된 Kaggle·HuggingFace 데이터셋을 전수 탐색·점검하고, 무료 외부 API 3종을 재실측해 NVIDIA NIM `z-ai/glm-5.3-flash`를 완속 수집했으며, 모든 후보를 **누수·중복·충실도·이진 TF-IDF+LR `train` 전이 쌍 AUC**로 검증했습니다. 결론은 다섯 가지입니다.

1. **`claude-fable-5 · GLM` 두 쌍의 핵심 병목을 비용 $0으로 해소했습니다 (`ystsuji/ntl-stage1-pool-union-meta`, 2026-12-02 14:45 UTC, CC BY-SA 4.0).** Open Pool v16 외 신규 72,829행(`pool30`·기존 외부 중복 0건) 중 공식 Claude Code 생성 `claude-fable-5` **+2,785행**(`F6_prop70` 1,949행 `drift AUC 0.5881`로 역대 최저 드리프트; 기존 `pool30` GLM 2종과 **1,646개 신규 3자 짝** 즉시 완성)과 동일 출처 `maniceet` GLM 2종(**`glm-5.3` +1,694행 `fid_svc 0.910`**, **`glm-5.3-flash` +2,680행 `fid_svc 0.725`**)을 확보했습니다. 결합 결과 `claude-fable-5 · glm-5.3` 통합 3자 짝(4,838쌍, 엄격 누수 제거) 단독 전이 쌍 AUC가 **`0.6092 → 0.6420 (+0.0328)`**(짝 정확도 `0.6443 → 0.6846`), `claude-fable-5 · glm-5.3-flash` 정제 풀 전이 쌍 AUC가 **`0.6309 → 0.6492 (+0.0183)`**(정제 기준선 `0.6197` 대비 `+0.0295`)으로 크게 올랐습니다.
2. **`gpt-5.5 · kimi-k3` 쌍은 신규 공개 `adisak/kimi-k3-reasoning-passages`(2026-12-02 05:49 UTC, CC BY 4.0, Moonshot AI 고정)로 무료 해결했습니다.** 중복·누수 0건의 `reasoning_effort == 'high'` `F2` **2,097행**(`drift AUC 0.6779`, `fid_svc 1.330`, `F6_prop70` 1,468행 `drift 0.6189 / fid_svc 1.520`)은 기존 모든 `kimi-k3` 출처를 크게 웃도는 역대 최고 충실도입니다. `pool30 kimi(high만) + markbarney F2`에 더하면 `gpt-5.5 · kimi-k3` 전이 쌍 AUC가 기준 `0.8490 → 0.8738 (+0.0248)`(`F3_typo` 짝 정확도 `0.8733 → 0.9067`)으로 상승했습니다. 반면 `low` 2,080행은 `fid_svc 0.753` 및 음성 대조 짝 정확도 하락(−2.67%p)으로 제외를 확정했습니다.
3. **NVIDIA NIM `z-ai/glm-5.3-flash` 완속 수집(`workers=3, rpm=6`)으로 HTTP 오류·429 0건에 304행을 추가해 총 823행(`nim_glm53flash_v14_clean.parquet`)을 확보했으나, 단일 제공처 포화를 확인해 추가 확대를 마감했습니다.** v14 신규 304행 단독 `fid_svc 0.928`로 개별 품질은 높았고 `fable-5 · flash` 전이 AUC는 `F6_prop70`(576행)에서 `0.6309 → 0.6349 (+0.0040)`로 계속 올랐지만, `glm-5.3 · flash`는 v12 363행(`0.6078`) 대비 576행(`0.6035`)에서 포화가 시작되어 동일 제공처 `glm-5.3` 짝 없이 `flash`만 키우지 않는 원칙을 지켰습니다.
4. **Open Pool v18 내부의 저충실도 소스·설정 정제만으로 `glm-5.3 · flash`와 `gemini-3.7 · 3.8`이 크게 개선되었습니다.** `glm-5.3`의 `gen_reasoning == 'low'`(1,876행, `fidelity 0.678` vs `default 0.861`)와 저충실도 2소스(`kilupy/ntl-18-model-corpus`, `hansamaqht`)를 빼고 NIM v12 `F6_prop70`을 더하면 `glm-5.3 · flash` 짝 정확도가 **`0.5667 → 0.6467 (+8.00%p)`**(쌍 AUC `0.6087`)으로 뛰었습니다. `gemini-3.7 · 3.8`은 고드리프트 `colajia` 없이 `prvsiyan 3.7`·`adurey/bingli/kilupy 3.8` 제거 + 저드리프트 `markbarney 3.7`만으로 **`0.6262 → 0.6488 (+0.0226)`**(짝 정확도 `0.6133 → 0.6867`)을 기록했습니다.
5. **전수 감사로 오염·역효과 후보 4종을 사전에 차단했습니다.** `colajia v2`(drift `0.94`, `3.8` 붕괴 `fid_svc 0.288`, v12 최고 대비 전이 −0.0081), `ystsuji nlm_pool_v5`의 `gemini-3.7`(−0.0234, 10-08 이후 AI Studio 리라우팅 위험 출처 혼입)·`kimi-k3`(`fid 0.303`)·`ayhampar`(`fid 0.33`), 그리고 `ystsuji openai_codex_gen`(drift `0.81–0.86`, `gpt-5.6-sol·terra` −0.0132)은 학습 제외를 확정했습니다.

---

## 1. 11/30 이후 신규 공개 데이터셋 전수 탐색 결과

2026-12-02 18:22 KST부터 12-03 03:46 KST까지 Kaggle·HuggingFace 전체와 주요 NTL 기여자 계정을 반복 탐색해 신규·갱신 데이터셋 7종을 모두 확인·분류했습니다.

| 데이터셋 (슬러그) | 갱신일 (UTC) | 라이선스 | 규모 / 내용 | 처리 및 판단 근거 |
|---|---|---|---|---|
| [adisak/kimi-k3-reasoning-passages](https://www.kaggle.com/datasets/adisak/kimi-k3-reasoning-passages) | 2026-12-02 05:49 | **CC BY 4.0** | `kimi-k3` 4,516행(`high` 2,258 + `low` 2,258, Moonshot AI 고정, 기존 풀 중복 0) | **채택(`high`만)**: `adisak_kimi_k3_f2_filtered.parquet` (`high` 2,097행, 역대 최고 충실도) |
| [ystsuji/ntl-stage1-pool-union-meta](https://www.kaggle.com/datasets/ystsuji/ntl-stage1-pool-union-meta) | 2026-12-02 14:45 | **CC BY-SA 4.0** | 296,669행 중 Open Pool v16 외 신규 **72,829행**(`claude_code_gen` 15,113 + `nlm_pool_v5` 22,584 + `openai_codex_gen` 35,132, `pool30` 중복 0) | **선별 채택**: `claude_code_gen`(14,005행, `fable-5` 2,785 포함) + `maniceet` GLM(4,374행) 강력 추천. `nlm_v5` 3.7·kimi·ayhampar·prvsiyan 및 `codex` 제외 |
| [colajia/ntllm-vertex-gemini-aug](https://www.kaggle.com/datasets/colajia/ntllm-vertex-gemini-aug) (v2) | 2026-12-02 01:07 | CC0-1.0 | 신규 `batch=v2` 2,099행(`3.7` 699 / `3.8` 700 / `3.1-pro` 700, `pool30` 중복 0) | **제외 권장**: `drift 0.94`, `3.8` `fid_svc 0.288`, v12 최고 대비 전이 −0.0081 |
| `dhananjayk2609/ntl-panel-gap-passages-kaggle-benchmarks` | 2026-11-30 07:58 | CC BY 4.0 | 2,103행(12모델, KB proxy) | **제외**: 1,942/2,103행 이미 Open Pool v18 포함(잔여 161행은 em dash 등 제외행) |
| `HLDKNotFound/name-that-llm-dataset` (HF) | 2026-11-30 18:08 | — | `clean_pool` 등 49k행 | **제외**: `open_pool` + `official_gold` 부분집합 확인 |
| `hark99/name-that-llm-datasets` | 2026-12-02 13:59 | — | `ming9999_maabench.parquet` 등 | **제외**: docs/10 기제외 다문단 에이전트 트레이스 |
| `cyx061124/ntl-pool-v2`, `baroodstore/ntl-open-pool-v18-subset` | 12-01 | other | Open Pool 부분집합 | **제외**: 출처 불명 또는 기존 풀 부분집합 |

---

## 2. 신규 공개 데이터 3종 품질·누수·충실도·전이 AUC 점검

점검 기준은 [09_aug_pairs.md](09_aug_pairs.md)·[10_aug_pairs_v12.md](10_aug_pairs_v12.md)와 완전히 동일합니다. 내용어 TF-IDF 누수 공간(`train + pool18`, `τ1 = 0.1840`, `max_cos_train < 0.30`), 라벨-무관 27개 문체 `stylo_p_train`(`F6_prop70`, `F6b_prop50`), `F3_typo_clean`, train-only 4-view LinearSVC(`C=0.1`)·word+char LR(`C=2.0`) 충실도 비(`fid_svc`, `fid_lr`), 이진 TF-IDF+LR `train` 전이 쌍 AUC를 모두 `expq`에서 계산했습니다.

### 2.1 `adisak/kimi-k3-reasoning-passages` (`gpt-5.5 · kimi-k3`)

코드: [audit_v14_public.py](../analysis_v14/AUG_pairs/audit_v14_public.py) (`expq` `s5_v14_public_audit_r2`, RSS 4.63GB, `out/aug_pairs/v14_public_audit.json`).

- **중복·누수**: `train` / `pool18` / `pool25` / `pool30` / `markbarney` / 내부 정확 중복 **전 구간 0건**. 원본 4,516행 중 형식 오류(`len_out` 3, `refusal` 9, `bad_end` 9)와 누수(`sim >= 0.1840` 318행, `cos >= 0.30` 10행)를 `F2`로 제거했습니다.
- **설정별 문체·충실도 (`train` `kimi-k3` OOF SVC 0.260 / LR 0.300 대비)**:

| 부분집합 (`adisak`, Moonshot AI) | 행 수 | 단어 평균(중앙) | 문장 길이 | em `—` | `'` / `’` | `:` | `;` | drift AUC | `fid_svc` | `fid_lr` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 비교: `train` `kimi-k3` | 150 | 107.4 (89.0) | 26.1 | 0.520 | 0.233 / 0.320 | 0.773 | 0.613 | — | 1.000 | 1.000 |
| 비교: `pool30` 평균 / `markbarney F2` | 10,516 / 905 | 108.6 / 114.9 | 21.9 / 24.3 | 0.571 / 0.510 | — | 0.532 / 0.694 | 0.373 / 0.630 | 0.815 / 0.663 | 0.430 / 1.058 | 0.430 / 0.910 |
| **`adisak high F2`** | **2,097** | 111.8 (98.0) | 24.2 | 0.702 | 0.210 / 0.382 | 0.698 | 0.538 | **0.6779** | **1.330** | **1.197** |
| **`adisak high F3_typo`** | **1,587** | 107.0 (90.0) | 23.9 | 0.669 | 0.169 / 0.379 | 0.674 | 0.551 | **0.6680** | **1.413** | **1.298** |
| **`adisak high F6_prop70`** | **1,468** | 110.4 (93.0) | 25.4 | 0.687 | 0.166 / 0.387 | 0.749 | 0.583 | **0.6189** | **1.520** | **1.292** |
| `adisak high F6b_prop50` | 1,049 | 109.7 (89.0) | 26.1 | 0.669 | 0.144 / 0.372 | 0.772 | 0.622 | 0.6454 | 1.588 | 1.316 |
| `adisak low F2` (제외) | 2,080 | 113.9 (100.0) | 23.8 | 0.782 | **0.429 / 0.192** | 0.641 | 0.401 | 0.7219 | **0.753** | **0.686** |

- **전이 AUC (`gpt-5.5 · kimi-k3`, `train` 150쌍)**:

| 학습 구성 | 행 수 (`gpt-5.5` / `kimi-k3`) | `train` 쌍 AUC | `train` 짝 정확도 | 기준 대비 Δ AUC |
|---|---:|---:|---:|---:|
| 기준 `pool30` 전체 | 14,361 / 10,516 | 0.8490 | 0.8733 | 기준 |
| v12 최고 `pool30(high만) + mb F2` | 14,361 / 3,578 | 0.8656 | 0.9000 | +0.0166 |
| **`pool30(high만) + mb F2 + adisak high F2`** | **14,361 / 5,675** | **0.8738** | **0.9000** | **+0.0248** |
| **`pool30(high만) + mb F2 + adisak high F3`** | **14,361 / 5,165** | **0.8730** | **0.9067** | **+0.0240** |
| 음성 대조 `+ adisak low F2` | 14,361 / 5,658 | 0.8664 | **0.8733** | +0.0174 (짝 −2.67%p) |
| 엄격 누수 제거 `pool30_clean(high만) + mb + adisak high F2` | 13,034 / 5,603 | **0.8595** | **0.8933** | (+0.0218 vs `pool30_clean` 0.8377) |

### 2.2 `colajia/ntllm-vertex-gemini-aug` v2 (`batch=v2`, 제외 확정)

- 원본 2,099행 중 `pool30`·`colajia v1` 정확 중복은 0건이나 누수(`sim >= 0.1840` 174행, `cos >= 0.30` 33행)가 존재합니다.
- `F2` 정제 후에도 `v1`과 동일하게 **극단적 문체 드리프트(`drift AUC 0.9407 / 0.9441`, 하이픈 72.7% vs train 18.0%, 콜론 0.5% vs 22.7%, 곱은 `’` 3.5% vs 30.7%)**가 유지되며, `gemini-3.8-flash`는 `fid_svc 0.288`(50.9%가 3.7로 오분류), 602짝 `ws_dz −0.5121`·`sent_len_dz −0.4703`(train +0.2126 / +0.1658과 반대)으로 붕괴했습니다.
- v12 최고 구성(`pool30 + cj1_37 + mb37`, AUC `0.6621`, 짝 `0.7133`)에 `colajia v2 3.7`을 추가하면 **AUC `0.6540 (−0.0081)`, 짝 `0.6800 (−3.33%p)`**로 오히려 하락합니다. 12-H9에서 `gemini-3.7-flash` 단독 recall −0.060이 난 핵심 기전이 `colajia`(drift 0.94) 편측 추가였을 가능성이 높으므로(추정) **18-클래스 학습에서 `colajia` v1·v2 모두 제외**를 권장합니다.

### 2.3 `ystsuji/ntl-stage1-pool-union-meta` 신규 72,829행 전수 점검

코드: [audit_v14_ystsuji.py](../analysis_v14/AUG_pairs/audit_v14_ystsuji.py) (`expq` `s5_v14_ystsuji_audit`, 1h14m, RSS 5.28GB, `out/aug_pairs/v14_ystsuji_audit.json`). Open Pool v16 외 신규 출처 3종(`claude_code_gen` 15,113, `nlm_pool_v5` 22,584, `openai_codex_gen` 35,132) 모두 `pool30`·`train`·`c0nn1e`·`markbarney`·`adisak` 정확 중복이 **0건**이었습니다.

| 출처 (`pool_origin`) | 모델 / 세부 출처 | `F2` 행 수 | `F2` drift AUC | `F2` `fid_svc` / `fid_lr` | `F6_prop70` drift / `fid_svc` | 판정 |
|---|---|---:|---:|---:|---:|---|
| **`claude_code_gen`** | **`claude-fable-5`** | **2,785** | **0.6925** | 0.669 / 0.726 | **0.5881** / 0.738 | **강력 채택** (`pool30` GLM과 1,646개 신규 3자 짝) |
| (Claude Code `--effort high`) | `claude-opus-4-6` | 2,778 | 0.7139 | **0.983** / 0.690 | 0.6116 / **1.037** | **채택** (`opus-4-6·4-8` `0.9391→0.9471`) |
| | `claude-opus-5` | 2,850 | 0.7084 | **0.990 / 1.125** | 0.6207 / 0.946 | **채택** (`opus-4-8·5` `0.9800→0.9839`, 짝 **1.000**) |
| | `claude-sonnet-5` | 2,780 | 0.7217 | 0.890 / 0.826 | 0.6280 / 0.961 | **채택** |
| | `claude-opus-4-8` | 2,812 | 0.7005 | 0.568 / 0.456 | 0.6142 / 0.654 | 선택 채택(짝 전이는 양수, 단독 충실도 낮음) |
| **`nlm_pool_v5`** | **`maniceet` `glm-5.3`** | **1,694** | **0.7283** | **0.910** / — | — | **강력 채택** (`ystsuji_maniceet_glm_f2_filtered.parquet`) |
| (소스별 정밀 분해) | **`maniceet` `glm-5.3-flash`** | **2,680** | 0.7693 | **0.725** / — | — | **강력 채택** (동일 출처 GLM 쌍 보강) |
| | `nlm_v5` `gemini-3.7-flash` | 2,504 | 0.7902 | 0.738 / 0.669 | 0.7132 / 0.782 | **제외 확정**: `3.7·3.8` 전이 **`0.6318→0.6084 (−0.0234)`** (10-08 리라우팅 위험 출처) |
| | `nlm_v5` `kimi-k3` (`prvsiyan` 등) | 737 | 0.8797 | **0.303** / 0.403 | 0.8456 / 0.350 | **제외 확정** |
| | `nlm_v5` `ayhampar` GLM 2종 | 186 | 0.87–0.95 | **0.327–0.330** | — | **제외 확정** |
| `openai_codex_gen` | `gpt-5.6-luna / sol / terra` | 7,454–8,057 | 0.806–0.818 | 0.633–0.899 | 0.768–0.791 | **보류/제외**: system+developer 프롬프트 드리프트, **`sol·terra` `0.7609→0.7477 (−0.0132)`** |
| | `gpt-6-astra` | 8,677 | 0.8604 | 0.710 / 0.618 | 0.8272 / 0.679 | 보류 |

---

## 3. 무료 외부 API 재실측 및 NVIDIA NIM 완속 수집 (총 823행)

모든 호출은 `train.csv` 지문·프롬프트를 일절 보내지 않고 Open Pool v18 누수-안전 프롬프트(`sim < 0.14, cos < 0.25`)만 사용했습니다. 키 파일(`out/aug_pairs/secrets/*.env`) 내용은 출력·복사·커밋하지 않았습니다.

### 3.1 제공처별 2026-12-02 실시간 실측 결과

| 제공처 (키 파일) | 실측 모델 | 결과 | 처리 |
|---|---|---|---|
| **NVIDIA NIM** (`nvidia_nim.env`) | `z-ai/glm-5.3-flash` (카탈로그 30개 중 `glm-5.3`·`kimi-k3` 없음) | 11/30 롤링 한도 해제 확인. 잔여 T1+T3 3자 짝 316건을 완속(`workers=3, rpm=6, temp=1.0, top_p=0.95, max_tokens=8192`) 수집 → **`304/316 ok` (`format_ok 304/304`, `empty 9`, `refusal 3`, HTTP 오류·429 0건, 831,728토큰)** | v12 519행과 합산 **823행** 정제 완료 후 단일 제공처 포화 확인으로 마감 |
| **Google AI Studio** (`google_ai_studio.env`) | `gemini-3.8-flash` (`thinkingBudget=512`), `gemini-3.7-flash` | `3.8-flash` 단건 200 OK 확인 후 50건 파일럿 실행 → HTTP 503 반복 뒤 누적 **20 RPD 한도(HTTP 429)** 도달. `3.7-flash`는 HTTP 503 및 10-08 리라우팅으로 사용 금지 | 무료 확대 불가 확정 |
| **AIHubMix** (`aihubmix.env`) | `coding-glm-5.3-free`, `coding-kimi-k3-free` | 미충전 계정 10회 체험 한도 벽 지속(HTTP 200 본문 충전 요구) | 충전 대행 금지 규칙에 따라 중단(자기 Run에 $1 충전 옵션 보고) |
| **OpenRouter** (키 없음) | 공개 `/endpoints` 조회 | 대회 18모델 `:free` **0개**. 유료 공식 제공처 고정(`Z.AI z-ai/fp8`, `Google Vertex flex`, `Anthropic`) 단가 산출 | 자기 Run에 $6~$14 소액 유료 옵션 보고(`msg_f757abe3be7a`) |

### 3.2 NVIDIA NIM v12(519행) + v14(304행) 통합 823행 품질 및 포화 진단

코드: [eval_nim_v14.py](../analysis_v14/AUG_pairs/eval_nim_v14.py) (`expq` `s5_v14_nim_eval`, RSS 3.67GB, `out/aug_pairs/v14_nim_eval.json`). 저장 경로: `data/aug_pairs/gen_glm-5_3-flash/nim_glm53flash_v14_clean.parquet` (**823행**, `served_model=z-ai/glm-5.3-flash` 100%, 중복·누수 0건, 기존 `glm-5.3`과 793짝 매칭).

| NIM 부분집합 | 행 수 | `drift AUC` | `fid_svc` (`fam`) | `fid_lr` | `+pool25` `glm-5.3·flash` AUC (짝) | `+pool25` `fable-5·flash` AUC |
|---|---:|---:|---:|---:|---:|---:|
| 기준 `pool25` 단독 | — | — | — | — | 0.6001 (0.5667) | 0.6309 |
| v12 `F6_stylo_prop70` (참고) | 363 | 0.6817 | 0.727 (0.275) | 0.620 | **0.6078** (0.5867) | 0.6336 (`F3` 446행) |
| v14 신규 304행 단독 | 304 | 0.7530 | **0.928** (0.306) | **0.664** | — | — |
| v14 통합 `all_clean` | 823 | 0.7541 | 0.795 (0.309) | 0.582 | 0.5997 (0.6067) | 0.6300 |
| v14 통합 `F3_typo_clean` | 712 | 0.7388 | **0.860** (0.329) | 0.600 | 0.5966 (0.5733) | 0.6325 |
| **v14 통합 `F6_stylo_prop70`** | **576** | **0.6861** | 0.802 (0.278) | **0.661** | **0.6035** (**0.6000**) | **0.6349 (+0.0040)** |
| v14 통합 `F6b_stylo_prop50` | 412 | **0.6441** | 0.772 (0.272) | 0.574 | 0.6035 (0.5933) | — |

- **포화 해석**: v14 신규 304행 자체의 충실도(`fid_svc 0.928`)는 v12보다 높았고 `fable-5 · flash`는 576행에서 `0.6349`로 계속 상승했습니다. 그러나 같은 계열인 `glm-5.3 · flash`는 단일 제공처 `flash` 비중이 커지자 363행(`0.6078`) → 576행(`0.6035`) → 823행(`0.5997`)으로 포화했습니다. **한 제공처로 한 라벨만 과도하게 키우지 않는 원칙**에 따라 NIM 추가 생성을 여기서 마감했습니다.

---

## 4. 5개 난제 쌍 최종 정제·결합 레시피 및 전이 AUC 요약

코드: [build_matched_pairs_v14.py](../analysis_v14/AUG_pairs/build_matched_pairs_v14.py) (`expq` `s5_v14_matched_pairs`, RSS 3.26GB), [eval_v14_combined_recipes.py](../analysis_v14/AUG_pairs/eval_v14_combined_recipes.py) (`expq` `s5_v14_combined_recipes`, RSS 4.21GB).

### 4.1 Open Pool v18 저충실도 정제 규칙 (모델별 검증)

- **제거 확정**:
  - `kilupy/ntl-18-model-corpus` **전 라벨 제거** (`fidelity_ratio`: `kimi-k3 0.043`, `glm-5.3 0.110`, `flash 0.320`, `gpt-5.5 0.367`, `gemini-3.8 0.461`).
  - `hansamaqht/name-that-llm-glm-extra` (`glm-5.3 0.423`, `flash 0.467`), `prvsiyan` `gemini-3.7-flash` (`0.334`, 266행), `adurey/ntl-proxy-gen-20261031`·`bingli283/ntl-gen-pilot-v1` `gemini-3.8-flash` (`0.421 / 0.436`), `bingli283` `claude-fable-5`.
  - **`glm-5.3` `gen_reasoning == 'low'` (1,876행)** 제거 (`fidelity 0.678` vs `default 0.861`; 단독 제거만으로 `glm-5.3·flash` 짝 정확도 `0.6067 → 0.6200`, NIM v12 `F6` 결합 시 **`0.6467`**).
  - **`kimi-k3` `gen_reasoning != 'high'`** 제거(`high` 2,673행만 유지).
- **유지 필수**: `kilupy/ntl-claude-family-passages`(3,187행, `fable-5` 25%)는 제거하면 `fable·glm53`(`0.5918→0.5857`)·`fable·flash`(`0.6197→0.6123`)가 모두 하락하므로 **반드시 유지**합니다.
- **짝 비교 발견**: 4개 쌍 모두 **동일 소스 같은 프롬프트 짝**이 이종 소스 짝보다 전이 AUC가 높았습니다(`gemini`: `0.6219 vs 0.6177`, `glm`: `0.5823 vs 0.5704`, `fable·glm53`: `0.5929 vs 0.5809`, `fable·flash`: `0.6190 vs 0.5949`).

### 4.2 5개 목표 쌍 최종 전이 AUC 비교표 (`train.csv` 150쌍 기준)

| 목표 쌍 | 기준 (`pool30` 원본) AUC / 짝 | 엄격 누수 정제 기준 (`pool30_clean`) | **v14 추천 최종 구성** | 행 수 (A / B) | **최종 `train` 쌍 AUC / 짝 정확도** | 기준 대비 Δ AUC / Δ 짝 |
|---|---:|---:|---|---:|---:|---|
| **`claude-fable-5 · glm-5.3`** | 0.6092 / 0.6443 | 0.5918 / 0.6309 | **신규 통합 3자 짝 (`triples_fable_glm53_flash_v14.parquet`, `cc_fable` 포함)** | **4,838 / 4,838** | **0.6420 / 0.6846** | **+0.0328 / +4.03%p** (정제 대비 **+0.0502**) |
| | | | 전체 풀: `pool30_clean + cc_fable F2 + maniceet glm-5.3` | 14,566 / 13,079 | **0.6138** / 0.6577 (`+cc_fable` 단독 짝 **0.6980**) | +0.0046 (정제 대비 **+0.0220**) |
| **`claude-fable-5 · glm-5.3-flash`** | 0.6309 / 0.6711 | 0.6197 / 0.6644 | **`pool30_clean + cc_fable F2 + maniceet flash F2`** | **14,566 / 14,143** | **0.6492 / 0.6779** | **+0.0183 / +0.68%p** (정제 대비 **+0.0295**) |
| **`glm-5.3 · glm-5.3-flash`** | 0.6001 / 0.5667 | 0.6058 / 0.6067 | **`pool30_nolow + NIM v12 F6_prop70`** | **9,328 / 11,826** | **0.6087 / 0.6467** | **+0.0086 / +8.00%p** |
| | | | 균형 확장: `pool30_nolow + maniceet GLM F2` | 11,022 / 14,143 | **0.6070** / 0.6067 | +0.0069 / +4.00%p |
| **`gpt-5.5 · kimi-k3`** | 0.8490 / 0.8733 | 0.8377 / 0.8867 | **`pool30(high) + mb F2 + adisak high F2 / F3`** | **14,361 / 5,675** (엄격 13,034 / 5,603) | **0.8738 / 0.9067** (엄격 **0.8595 / 0.8933**) | **+0.0248 / +3.34%p** (정제 대비 **+0.0218**) |
| **`gemini-3.7 · 3.8`** | 0.6262 / 0.6133 | 0.6318 / 0.6600 | **`pool30_clean + markbarney 3.7 F2` (`colajia`·`nlm_v5 3.7` 제외)** | **7,330 / 24,966** | **0.6488 / 0.6867** | **+0.0226 / +7.34%p** |

---

## 5. S1에 대한 v14 가설 제안

1. **제안 1 (최우선 — `claude-fable-5 · GLM` 전용 쌍/3자 대조 학습 또는 새 백본 Stage 1 정제 풀)**:
   - 지금까지 신규 데이터가 0건이던 `claude-fable-5`에 공식 Claude Code **+2,785행(`F6 drift 0.5881`)**과 **1,646개 신규 3자 짝**이 생겼고, 동일 출처 `maniceet` GLM 2종(**+4,374행**)이 추가되었습니다.
   - `triples_fable_glm53_flash_v14.parquet`(4,838 3자 짝 = 14,514행)는 `fable-5 · glm-5.3` 전이 AUC를 **0.6420(짝 0.6846)**까지 끌어올렸으므로, 전용 3-way/쌍 전문가(`v14-H9` 등)나 대조 학습 분기에 즉시 투입할 가치가 큽니다.
2. **제안 2 (`glm-5.3` `gen_reasoning == 'low'` 제거 + 저충실도 소스 일괄 제거)**:
   - `v14-H7` 등 정제 풀 실험에서 `glm-5.3` `low`(1,876행), `kilupy/ntl-18-model-corpus`(전 라벨), `prvsiyan 3.7`, `colajia` v1·v2(drift 0.94)를 빼고, `adisak high` + `ystsuji claude_code` + `maniceet GLM` + `markbarney`(`flash` 제외) + `NIM F6_prop70`(상한 363~576행)의 **저드리프트·균형 증강 풀**을 검증할 것을 권합니다.
3. **제안 3 (동일 제공처 짝 추가가 더 필요할 경우 — 사용자 승인 대기 옵션)**:
   - 무료 API로는 `glm-5.3`·`gemini-3.7-flash`의 동일 제공처 짝 생성이 불가하므로, `v14-H7/H9` 결과 후에도 추가 데이터가 필요하면 오케스트레이터에 이미 보고한(`msg_f757abe3be7a`) AIHubMix $1 충전 또는 OpenRouter $6~$14(공식 `Z.AI z-ai/fp8` + `Google Vertex flex` 1,000쌍) 경로를 준비된 [api_generate_v14.py](../analysis_v14/AUG_pairs/api_generate_v14.py)로 즉시 실행할 수 있습니다.

---

## 6. 파일과 재현

| 경로 | 용도 | 비고 |
|---|---|---|
| [analysis_v14/AUG_pairs/smoke_apis_v14.py](../analysis_v14/AUG_pairs/smoke_apis_v14.py) | 기존 무료 API 3종 실시간 상태 스모크 점검 | 키 내용 미노출 |
| [analysis_v14/AUG_pairs/api_generate_v14.py](../analysis_v14/AUG_pairs/api_generate_v14.py) | v14 API 생성기(NIM·AIHubMix·OpenRouter 제공처 고정·달러 하드캡) | `prepare_prompts_v14.py`와 연동 |
| [analysis_v14/AUG_pairs/audit_v14_public.py](../analysis_v14/AUG_pairs/audit_v14_public.py) | `adisak kimi-k3`, `colajia v2` 품질·누수·전이 점검 | `expq` `s5_v14_public_audit_r2` (RSS 4.63GB) |
| [analysis_v14/AUG_pairs/build_matched_pairs_v14.py](../analysis_v14/AUG_pairs/build_matched_pairs_v14.py) | 5개 난제 쌍 저충실도 정제·같은 프롬프트 짝 구축 및 점검 | `expq` `s5_v14_matched_pairs` (RSS 3.26GB) |
| [analysis_v14/AUG_pairs/eval_nim_v14.py](../analysis_v14/AUG_pairs/eval_nim_v14.py) | NIM v12+v14 통합 823행 정제·품질·포화 점검 | `expq` `s5_v14_nim_eval` (RSS 3.67GB) |
| [analysis_v14/AUG_pairs/audit_v14_ystsuji.py](../analysis_v14/AUG_pairs/audit_v14_ystsuji.py) | `ystsuji` 신규 72,829행 출처별 전수 품질·전이 점검 | `expq` `s5_v14_ystsuji_audit` (RSS 5.28GB) |
| [analysis_v14/AUG_pairs/eval_v14_combined_recipes.py](../analysis_v14/AUG_pairs/eval_v14_combined_recipes.py) | 최종 결합 레시피 및 4,838개 3자 짝 전이 AUC 검증 | `expq` `s5_v14_combined_recipes` (RSS 4.21GB) |
| `data/aug_pairs/filtered_v14/adisak_kimi_k3_f2_filtered.parquet` | `adisak` `kimi-k3` 정제본 (`high` 2,097행 권장, `low` 제외) | `data/`는 git 제외 |
| `data/aug_pairs/filtered_v14/ystsuji_claude_code_f2_filtered.parquet` | `ystsuji` 공식 Claude Code 5모델 정제본 14,005행 (`fable-5` 2,785) | `data/`는 git 제외 |
| `data/aug_pairs/filtered_v14/ystsuji_maniceet_glm_f2_filtered.parquet` | `ystsuji` 동일 출처 `maniceet` GLM 2종 정제본 4,374행 | `data/`는 git 제외 |
| `data/aug_pairs/gen_glm-5_3-flash/nim_glm53flash_v14_clean.parquet` | NVIDIA NIM `z-ai/glm-5.3-flash` 통합 정제본 823행 (`F6` 576행) | `data/`는 git 제외 |
| `data/aug_pairs/matched_v14/triples_fable_glm53_flash_v14.parquet` | `fable-5 + glm-5.3 + glm-5.3-flash` 통합 3자 짝 4,838쌍(14,514행) | `data/`는 git 제외 |
| `data/aug_pairs/matched_v14/pair_*_v14*.parquet` | 5개 난제 쌍 정제 같은 프롬프트 짝 parquet 5종 | `data/`는 git 제외 |
| `out/aug_pairs/v14_*.json` | 모든 점검 수치 원문 JSON 5종 | `out/`은 git 제외 |
