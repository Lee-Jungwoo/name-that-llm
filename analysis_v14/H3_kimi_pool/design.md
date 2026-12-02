# 실험 14-H3 설계: n-gram 분기의 kimi-k3 풀 행을 reasoning=high 정제 출처로 바꾸기

작성: S2 "실험 설계 v14-H3" (dispatch ctx_bf1c3524a6dd), 2026-12-02. 상위: S1 "가설 제안" (v14, ctx_e33261833b1a). 출처: 자체(새 데이터, S5 v14 1차 보고).
**실행 전에 쓴 문서입니다. 2장의 kimi 풀 구성, 3장의 표본·가중치 규칙, 6장의 판정 기준은 결과를 본 뒤 바꾸지 않습니다.**

## 1. 가설과 바꾸는 요소

- 가설: v11 n-gram 분기(4-View TF-IDF + LinearSVC, 풀 표본 라벨당 5,000, train 가중치 12, 문체 27개 α 0.2)의 **kimi-k3 풀 행만** 정제 구성(2장)으로 바꾸면, gpt-5.5 · kimi-k3 혼동이 줄고 kimi-k3 recall이 올라 게이트 + Sinkhorn(SK) OOF와 G2 test 경로가 오릅니다.
- 바꾸는 요소는 **n-gram 분기 kimi-k3 풀 구성 하나**입니다. 다른 17개 라벨의 풀 행, 표본 크기, train 가중치, 문체 블록, LinearSVC C, fold, LoRA v9, DeBERTa H4, 분기별 온도, 블렌드 0.6 / 0.2 / 0.2, 회사 게이트, G2 γ(n_c), Sinkhorn은 v11 그대로입니다.
- 넣는 자리가 n-gram인 이유(S1): 한 라벨, drift가 낮은 출처만 넣습니다. v11-H9(n-gram에 gemini 공개 짝)와 v12-H9(여러 출처를 한꺼번에 DeBERTa Stage 1b)에는 drift 0.94인 colajia 같은 출처가 섞였습니다. 이번에는 그런 출처가 없습니다.

### 근거 (S5 v14 1차, `analysis_v14/AUG_pairs/audit_v14_public.py`, `out/aug_pairs/v14_public_audit.json`)

| 항목 | 값 |
|---|---|
| adisak/kimi-k3-reasoning-passages | Kaggle 2026-12-02 공개, CC BY 4.0, 제공처 Moonshot AI 고정. train·풀과 정규화 중복 0, 누수 행(sim ≥ τ1, cos ≥ 0.30) 제거됨 |
| train kimi 대비 drift AUC | adisak high F3 0.6680 (풀30 평균 0.8150, markbarney 0.663) |
| fid_svc (train-only SVC kimi 인식률 / train OOF kimi recall) | adisak high F3 1.413 |
| 이진 TF-IDF+LR train 전이 쌍 AUC (gpt-5.5 · kimi) | 풀30 0.8490 → kimi high + markbarney 0.8656 → **+ adisak high F3 0.8730** |
| 같은 프롬프트 짝 정확도 | 0.8733 → 0.9067 (위 마지막 판) |
| 음성 대조: + adisak low | 0.8664 / 0.8733 |
| v11 게이트 뒤 | kimi-k3 recall 0.473, gpt-5.5 · kimi-k3 상호 오답 37 (v12 쌍 표) |

### 위험 (미리 적어 둠)

- n-gram은 블렌드 몫이 0.2입니다. v11-H9에서는 n-gram 단독 쌍 AUC가 +0.023 올랐지만 게이트 뒤 BA는 −0.0028이었습니다. **쌍 AUC는 올랐는데 BA가 안 오르면 그 사실을 결과에 따로 적습니다**(6장 끝).
- S5 근거는 이진 분류기의 전이 AUC입니다. 18라벨 LinearSVC에서 같은 크기로 나타난다는 보장은 없습니다.
- kimi 행이 바뀌면 4-View 어휘·IDF가 조금 바뀌어 다른 라벨 점수도 조금 움직입니다. 이 효과는 "kimi 행을 바꾸는 것"에 포함된 것으로 봅니다(v11-H9와 같은 처리).
- G2(test 경로)는 v11에서 gpt-5.5 · kimi를 32 → 39로 나쁘게 했습니다. 그래서 test 경로 쌍 표(m18)도 함께 봅니다.
- 기대 크기(추정, 판정과 무관): SK −0.003 ~ +0.003.

## 2. 새 kimi-k3 풀 (S1 고정 구성)

| 출처 | 파일 | 조건 | 행 수 (설계 전 직접 셈) |
|---|---|---|---|
| Open Pool 11/18 판 kimi-k3 | `data/open-pool/ntl_open_pool.parquet` (md5 `10d1c13b5a9f9a8c3c2cf64a1d4508b8`, 231,036행) | 노트북 필터(라벨 18개, train과 정규화 텍스트가 같은 행 제외) 뒤 `model == "kimi-k3"` & `gen_reasoning == "high"` | **2,673** |
| markbarney kimi F2 | `data/aug_pairs/filtered_v12/markbarney_4labels_f2_filtered.parquet` | `model == "kimi-k3"` (파일이 이미 F2 필터 뒤) | **905** |
| adisak high F3 | `data/aug_pairs/filtered_v14/adisak_kimi_k3_f2_filtered.parquet` | `reasoning_effort == "high"` & `pass_f3_typo` | **1,587** |
| **합계** | | | **5,165** |

- v11 n-gram이 쓰는 풀은 **11/18 판**입니다(커널 `dataset_sources`의 `blkbeansoymilk/ntl-open-pool-20261118`). S5 숫자는 11/30 판(풀30)으로 쟀지만, kimi high 행 수는 두 판 모두 2,673입니다(docs/10과 같음).
- 11/18 판 kimi-k3 노트북 필터 뒤 10,516행의 `gen_reasoning`: default 3,656 / high 2,673 / unknown 2,054 / off 1,702 / other 374 / low 57.
- **정규화 중복 점검**(`common.norm`): 5,165행 안, train 2,699행, 11/18 판 풀(필터 뒤, kimi 밖 라벨)과 같은 텍스트가 있으면 **세고 멈춥니다**(S5 필터상 0행 기대). 0이 아니면 S3이 S2에 ask합니다. 설계 전 직접 셈: 5,165행 안 0, train 0, 다른 라벨 풀 0, 외부 2,492행이 11/18 풀에 있는 경우 0.
- F2·F6 판(adisak high F2 2,097행, F6 등)은 진단으로만 남기고 군으로 만들지 않습니다(S1 고정).
- 저장: `out/v14/H3/kimi_pool.parquet` (열 `text`, `model`(= kimi-k3), `source`(pool18_high / markbarney_f2 / adisak_high_f3), `src_id`, `n_words`, text sha1). 행 순서는 위 표 순서(출처 안에서는 파일 순서)로 고정합니다.

## 3. 풀 표본 규칙 (실험 전 고정)

1. 기본 표본은 v11과 똑같이 뽑습니다. 11/18 판, 노트북 필터, `sample_pool(5000, seed=s)`(노트북과 같은 함수). 이 단계는 새 kimi 풀을 보지 않으므로 18개 라벨 모두 v11(같은 시드)과 같은 행, 같은 순서입니다. 행 수 R0 = 88,107.
   - kimi 풀을 표본 **전에** 바꾸면 `groupby("model")` 순서상 kimi 뒤의 qwen3.8-max 표본이 rng 상태 때문에 바뀝니다. 그래서 표본 **뒤에** 바꿉니다.
2. 기본 표본에서 kimi-k3 행(5,000행)을 빼고, 2장의 kimi 풀 **전부**를 끝에 붙입니다: `pd.concat([base[base.model != "kimi-k3"], KIMI_ROWS])`. 추출하지 않습니다. 다른 17개 라벨 행은 기본 표본에서의 상대 순서를 지킵니다.
3. 가중치(v11-H9 식): train 행 12(그대로). 풀 행 가중치 = R0 / 18 / (그 라벨의 행 수), R0 = 88,107.
   - 다른 17개 라벨의 행 가중치(88,107 / 18 / 5,000 = 0.9790)와 전체 풀 가중치 합(88,107)은 v11과 같습니다. 그래서 LinearSVC의 실효 C도 같습니다.
   - kimi-k3는 라벨 가중치 합이 그대로이고, 행 가중치만 88,107 / 18 / 5,165 = 0.9477로 바뀝니다.
   - kimi 행을 바꾸지 않으면 이 식은 v11 식(`len(y_pool) / 18 / counts`)과 비트 단위로 같습니다.
4. 표본 뒤 처리(4-View TF-IDF 어휘를 표본에 맞춤, 문체 블록 α 0.2, LinearSVC C 0.1, fold `analysis_v4/oof_v4.npz`, fit 순서)는 v11 노트북 n-gram 셀 그대로입니다. v11 노트북의 n-gram 셀은 v8 셀과 글자까지 같습니다(설계 전 확인, 9,617자).

표본 크기: 88,107 − 5,000 + 5,165 = **88,272행**.

## 4. 군 (고정)

| 군 | 기본 표본 시드 | kimi-k3 풀 | n-gram OOF | 역할 |
|---|---|---|---|---|
| **V11** | (커널) | v11 | `analysis_v10/oof_v10.npz` `ng_logits` (커널 v8 n-gram, 읽기만) | v11 기준값 (R1) |
| **C0** | 0 | v11 그대로 | `out/pool/ngram_oof_n5000_bal.npz` (로컬 재적합, 읽기만) | 같은 조건 대조 |
| **C1** | 1 | v11 그대로 | `out/v11_H3/A1/ngram_oof_n5000_bal.npz` (로컬, 읽기만) | 시드 대조 |
| **K0** | 0 | 2장 (5,165행) | 새로 `out/v14/H3/K0/` | **판정군** |
| **K1** | 1 | 2장 (5,165행) | 새로 `out/v14/H3/K1/` | **판정군** (시드 반복) |
| KH0 | 0 | 11/18 판 kimi high만 (2,673행) | 새로 `out/v14/H3/KH0/` | 진단: "저충실도 빼기" 몫과 "외부 행 더하기" 몫을 나눔. 판정에 안 씀 |

- 비교는 **같은 로컬 적합끼리** 합니다(K0 − C0, K1 − C1). 로컬 재적합 n-gram(C0)은 커널 n-gram(V11)과 조금 다릅니다: n-gram 단독 OOF BA 0.5012 vs 0.5016, 로짓 최대 절대 차이 0.0205, argmax가 다른 행 10개(설계 전 확인, sklearn·BLAS 판 차이로 봄(추정)). 그래서 K0 − V11은 참고로만 적습니다.
- **판 효과 Δ = ½[(K0 − C0) + (K1 − C1)]** (v11-H9와 같은 정의). **시드 잡음** = ½[|C1 − C0| + |K1 − K0|].
- DeBERTa는 모든 군에서 H4(`out/v11/H4/ntl_deb_v11h4_oof.npz`), LoRA는 v9(`oof_v10.npz` `lora_logits`)입니다. 군마다 n-gram 로짓만 바뀌고, 블렌드 온도 T_ng와 게이트의 회사별 특화 LR(분기 log 확률을 입력으로 씀)은 그 n-gram으로 다시 계산합니다(v11 노트북과 같음).

### 4.1 재현 점검 (큰 fit 전에. 하나라도 어긋나면 멈추고 S2에 알림. R7만 기록)

| # | 점검 | 기대값 | 허용 |
|:-:|---|---|---|
| R0 | v11 노트북(`name_that_llm_v11.ipynb`) n-gram 셀 = `pool_oof.nb_cell("FUNCTION_WORDS")`가 읽는 셀 | 같음 | 글자까지 |
| R1 | V11: M1 / M2 / SK (h1lib Blend, H4 DeBERTa) | 0.6342 / 0.6420 / 0.6446 | ±0.0005 |
| R2 | 감싼 노트북 셀로 kimi를 바꾸지 않고 뽑은 시드 0 · 1 표본 = `out/pool/cache_n5000`, `out/v11_H3/A1/cache_n5000` (같은 행, 같은 순서, 88,107행. v11-H9 `check_aligned` 방식) | 같음 | 정확히 |
| R3 | K0·K1·KH0 표본: kimi 밖 17개 라벨 행이 R2 표본의 kimi 밖 행과 같은 행·같은 상대 순서, 끝이 kimi 풀 그대로. 라벨별 행 수 = 5,000 × 17 + 5,165 (KH0은 + 2,673) | 같음 | 정확히 |
| R4 | 가중치: kimi를 바꾸지 않을 때 3장 식 = v11 식 (비트 단위). K0에서 kimi 밖 행 가중치 = v11과 같음, 전체 합 = 88,107 | 같음 | 정확히 / 1e-6 상대 |
| R5 | fit 코드: C0 캐시(`out/pool/cache_n5000`)로 fold 0만 새 fit 코드를 돌린 값 = `out/pool/ngram_oof_n5000_bal.npz` fold 0 행 (v11-H9 점검 3) | 같음 | 최대 절대 차이 ≤ 1e-6, argmax 다른 행 0 |
| R6 | test 경로: V11의 (시나리오, seed)별 BA = `out/v12/H3/sim_runs.csv` BASE 줄 | 같음 | ≤ 1e-9 |
| R7 | V11 8쌍 줄 = `analysis_v12/pair_table/logs/pair_v10_v11.log` "v11 게이트 뒤" (8쌍 합 418, 전체 오답 966) | 같음 | 기록만 |
| R8 | C0 단독 n-gram OOF BA 0.5012, C1 0.5068 (v11-H9 result) | 같음 | ±0.0005 |

- selftest(실행 전): K0 = K1 = C0, KH0 = C0로 평가·시뮬레이션 경로를 돌려 Δ(OOF, test 경로)가 모두 정확히 0인지 봅니다.

## 5. 지표

### 5.1 OOF (v12-H9 `h9_eval.py` 방식, DeBERTa 대신 n-gram을 바꿈)

- **SK (주) = 게이트 + Sinkhorn OOF BA**: Blend(ng = 군의 n-gram, lora, deb = H4) → 블렌드 0.6 / 0.2 / 0.2 → 회사 게이트 → `sinkhorn_balance`(ρ 0.35, n_iter 10, damping 0.5, OOF 2,699행 전체, h1lib) → argmax. V11 값 0.6446.
- M0 = n-gram 단독 BA(argmax), M1 = 블렌드(게이트 전) BA, M2 = 게이트 뒤 BA.
- Δ: 같은 행에서 짝지은 BA 차이. 판 효과 Δ는 4장 식. 95% 구간과 P(Δ > 0)는 프롬프트 150개 단위 paired bootstrap 1,000회(rng seed 0, h4_eval.py `BOOT`와 같은 표본). 매 회 같은 프롬프트 표본으로 모든 군을 재고 판 효과 Δ를 계산합니다. fold 부호: fold별 판 효과 Δ > 0인 fold 수.
- **G2 test 경로**: v12-H9 `sim_h9.py`를 복사해 군만 V11 · C0 · C1 · K0 · K1 · KH0로(n-gram만 바꿈, Blend는 H1 `common._lsm`). 시나리오 17개, 난수 규칙, 반복 20회 그대로. **Δ̄** = P 6개(m18, m12, m9, m6, m3, mvar) 시나리오 평균 판 효과 Δ의 평균, **P7 최솟값** = P 7개(+ imb) 시나리오 평균 판 효과 Δ의 최솟값.
- **쌍·라벨 지표**(`analysis_v12/pair_table/pair_v10_v11.py`의 `pair_stats`를 옮겨 씀): 게이트 뒤 점수와 SK 점수 각각에서
  - gpt-5.5 · kimi-k3 상호 오답(A→B + B→A), 두 recall, 쌍 AUC(두 라벨 정답 행에서 log p(gpt-5.5) − log p(kimi-k3)로 줄 세운 AUC).
  - 8쌍 전체 표와 8쌍 합, 전체 오답 수.
  - **건드리지 않은 16개 라벨**(gpt-5.5, kimi-k3 밖) SK recall 평균의 판 효과 Δ.
  - n-gram 단독 gpt-5.5 · kimi-k3 쌍 AUC와 **같은 프롬프트 짝 정확도**(프롬프트마다 kimi 행과 gpt-5.5 행이 하나씩일 때 s = (z_kimi[kimi 행] − z_gpt[kimi 행]) − (z_kimi[gpt 행] − z_gpt[gpt 행]) > 0인 비율; v12-H9 `h9_eval.py` 7절과 같은 정의).

### 5.2 진단 (판정에 안 씀)

- D1: 2장 단계별 행 수, 중복 수, 출처별 단어 수 평균, em dash 비율.
- D2: S5 방식 이진 전이(`analysis_v12/AUG_pairs/eval_generated.py`의 `binary_transfer`, import): gpt-5.5 · kimi-k3, 학습 행 = 각 군 표본의 gpt-5.5 행 + kimi 행(C0 / K0 / KH0). train 전이 AUC와 짝 정확도. S5 값(0.8490 → 0.8730)과 같은 방향인지 봅니다.
- D3: 표본 정보(라벨별 행 수, 행 가중치, 특성 수, train 대 표본 AUC), fit 정보(liblinear 반복 수, fold별 분, 최대 메모리), T_ng.
- D4: C0 → K0 예측이 바뀐 지문 수, 고침, 망침(SK 기준), 그중 gpt-5.5 · kimi-k3 정답 지문.
- D5: K0 − V11(커널 n-gram) SK·M2 (참고).

## 6. 판정 기준 (실행 전 고정. 결과를 본 뒤 바꾸지 않음)

Δ는 4장 판 효과 Δ(두 시드 짝 평균)입니다. 문턱 +0.0040은 S1 지시값이고, LoRA 시드만 바꿔도 SK가 −0.0015 / −0.0044 움직인 크기(v12-H4)와 같은 수준입니다.

| # | 조건 | 기준 | 판정 |
|:-:|---|---|---|
| **C1 (주)** | Δ_SK, P(Δ > 0), Δ > 0인 fold 수 | Δ ≥ **+0.0040**, P ≥ **0.90**, ≥ **4/5** | 채택 조건 |
| **C2** | G2 test 경로 P 6개 Δ̄ | **> 0** | 채택 조건 |
| **C3** | G2 test 경로 P 7개 시나리오 평균 Δ의 최솟값 | **≥ −0.0030** | 채택 조건 |
| C4 | 두 짝 모두 같은 방향: Δ_SK(K0 − C0) > 0 이고 Δ_SK(K1 − C1) > 0 | 참 | 채택 조건 |
| C5 | 건드리지 않은 16개 라벨 SK recall 평균 Δ | ≥ −0.005 | 채택 조건 |

결론 규칙:
- **채택(LB 후보)**: C1 ~ C5 모두 참. → 8장 후보를 만들고 S1에 `worker_done`으로 올립니다.
- **기각**: Δ_SK ≤ 0, **또는** C2의 Δ̄ < −0.0020.
- **보류**: 그 밖. 숫자와 함께 S1에 올립니다.
- 표본·fit·평가가 끝나지 못하면(코드·환경 실패가 고쳐지지 않음) 판정하지 않고 `failed`로 보고합니다. K1이 없으면 C4를 볼 수 없으므로 채택하지 않습니다(최대 보류).
- 부 지표(조건에 넣지 않고 꼭 보고): kimi-k3·gpt-5.5 게이트 뒤·SK recall, gpt-5.5 · kimi-k3 상호 오답(게이트 뒤, SK, test 경로 m18), 쌍 AUC.
- **쌍 AUC는 올랐는데 BA가 안 오르면**: "n-gram 단독(또는 게이트 뒤) gpt-5.5 · kimi 쌍 AUC Δ > 0이고 Δ_SK ≤ 0"을 결과에 한 줄로 적습니다(v11-H9와 같은 꼴인지 S1이 볼 수 있게).
- 가설의 부분 주장 "gpt-5.5 · kimi 혼동이 준다": SK 상호 오답 판 효과 < 0 이고 두 짝 모두 줄면 "지지", ≥ 0이면 "지지 안 됨", 그 사이는 "불분명".

## 7. 비용과 실행

- CPU만. GPU·Colab 없음. 인터넷 없음(데이터는 모두 로컬에 있음).
- 시간(v11-H9 실측으로 추정): kimi 풀 만들기 2분, 점검 R2~R5 약 7분(R5 fold 0 fit 약 5분), 군마다 prepare 약 7분 + fit 약 26분 × 3군(K0, K1, KH0), 평가 약 3분, 시뮬레이션 약 10분. 합계 약 2시간(추정).
- 메모리: v11-H9 실측 최대 RSS 8.01GB(96,403행). 이번 88,272행이라 expq `est_mem_gb` 8.5, `est_cores` 4(무거운 작업, 혼자 돎), `timeout_h` 5.
- expq 작업: (1) 점검(kimi 풀 + R0·R2~R5 + selftest), (2) 본 실행(prepare·fit K0 → K1 → KH0 → 평가 → 시뮬레이션). 같은 로그 경로를 두 작업이 함께 쓰지 않습니다.

## 8. 채택되면: v14 후보 (커널 준비까지만)

1. 비공개 Kaggle 데이터셋 `blkbeansoymilk/ntl-kimi-pool-v14h3`(새로 만듦, 기본 비공개, `--public` 쓰지 않음): `kimi_pool_v14h3.parquet` = 2장의 5,165행(`text`, `model`, `source`, `src_id`)과 출처·라이선스를 적은 `README.md`(adisak CC BY 4.0, markbarney CC BY 4.0, Open Pool 행은 11/18 판 `source_license` 열 값). 업로드는 expq `cpu` 작업으로 합니다.
2. 노트북 `name_that_llm_v14_H3.ipynb` = `name_that_llm_v11.ipynb`에서 n-gram 셀의 표본 한 줄 뒤에 kimi 교체 두 줄(3장 2번)을 넣고, 풀 행 가중치 한 줄을 3장 3번 식으로 바꾸고, 셀 0 머리말 한 줄을 바꿉니다. 생성 도구 `analysis_v14/H3_kimi_pool/make_v14_H3.py`(v11 `make_v11.py` 방식, 끝에 v11과 코드 셀 줄 단위 diff 출력). 다른 셀은 바꾸지 않습니다.
3. 커널 폴더 `analysis_v14/H3_kimi_pool/kernel/`: `kernel-metadata.json`(id `blkbeansoymilk/name-that-llm-v14-h3`, `"is_private": true`, `dataset_sources`에 위 데이터셋을 더하고 나머지는 `analysis_v11/v11_final/kernel/kernel-metadata.json`과 같게), `name-that-llm-v14-h3.ipynb`(노트북 사본, 바이트까지 같음).
4. 로컬 점검: 후보 노트북의 n-gram 셀을 `pool_oof.run_notebook`으로 감싸 돌린 표본·fold 0 OOF가 K0과 같은지(최대 절대 차이 ≤ 1e-6). 커널 실행 뒤 OOF SK가 K0 SK와 같은 쪽(커널 n-gram 차이만큼, 약 ±0.001)인지가 S1의 제출 전 점검(R1)입니다.
5. **데이터셋은 만들되 커널 push·실행, 대회 제출은 하지 않습니다.** S2가 후보를 S1에 `worker_done`으로 올리고, S1이 정합니다.

## 9. 파일

| 항목 | 위치 |
|---|---|
| 설계(S2) | `analysis_v14/H3_kimi_pool/design.md`, S3 스펙 `spec_S3.md` |
| 코드(S3) | `h3k_pool.py`(kimi 풀 · 점검 · prepare · fit, v11-H9 `h9_pool.py` 복사), `h3k_eval.py`(v12-H9 `h9_eval.py` 복사), `sim_h3k.py`(v12-H9 `sim_h9.py` 복사), `run_h3k.sh` |
| 로그 | `analysis_v14/H3_kimi_pool/logs/` |
| 결과 요약 | `analysis_v14/H3_kimi_pool/result.md` (S3가 숫자를 로그에서 그대로 옮김, 판정은 S2) |
| 산출물(git 제외) | `out/v14/H3/` (`kimi_pool.parquet`, `input_1118/`, `K0/`·`K1/`·`KH0/` 캐시와 OOF, `scores.npz`, `sim_runs.csv`, `selftest/`) |
| 판정 | `EXPERIMENTS.md` "실험 14-H3" (S2) |
