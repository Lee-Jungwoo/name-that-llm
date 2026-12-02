# 실험 14-H7 설계: n-gram 풀의 목표 5개 라벨을 같은 프롬프트 짝 우선으로 뽑기 (+ S5 NIM glm-5.3-flash 행)

작성: S2 "실험 설계 v14-H7" (dispatch ctx_81eeafba2737), 2026-12-03. 상위: S1 "가설 제안" (v14, ctx_e33261833b1a). 출처: 자체 + S5 v14 (새 데이터).
**실행 전에 쓴 문서입니다. 2장의 후보·정제 규칙, 3장의 추출 규칙, 4장의 군, 6장의 판정 기준은 결과를 본 뒤 바꾸지 않습니다.**

## 1. 가설과 바꾸는 요소

- 가설: v11 n-gram 분기(4-View TF-IDF + LinearSVC, 풀 표본 라벨당 5,000, train 가중치 12, 문체 27개 α 0.2)에서 **목표 5개 라벨(claude-fable-5, glm-5.3, glm-5.3-flash, gemini-3.7-flash, gemini-3.8-flash)의 풀 행을 같은 프롬프트 짝이 있는 행부터 뽑고**(S5 정제 규칙, colajia 없음), S5 NIM glm-5.3-flash 행을 더하면, 목표 쌍에서 내용 차이 대신 문체 차이를 배워 게이트 + Sinkhorn(SK) OOF와 G2 test 경로가 오릅니다.
- 바꾸는 요소는 **목표 5개 라벨의 풀 행 선택 규칙 하나**(+ NIM 행)입니다. 다른 13개 라벨의 풀 행(kimi-k3 포함, v14-H3과 겹치지 않음), 라벨별 가중치 합, train 가중치, 문체 블록, LinearSVC C, fold, LoRA v9, DeBERTa H4, 분기별 온도, 블렌드 0.6 / 0.2 / 0.2, 회사 게이트, G2 γ(n_c), Sinkhorn은 v11 그대로입니다.

### 근거와 반대 근거 (S5 v14, 이진 TF-IDF+LR train 전이: 쌍 AUC / 같은 프롬프트 짝 정확도)

| 쌍 | 풀 전체(raw) | 같은 프롬프트 짝만 (1차, 정제 전) | 정제 + 짝 (2차 `matched_clean`) | 출처 |
|---|---|---|---|---|
| fable-5 · glm-5.3 | 0.6092 / 0.6443 | **0.6349** / 0.6510 | 0.5809 / 0.6040 | `audit_v14_public_r2.log` 62행, `matched_pairs_v14.log` |
| fable-5 · glm-5.3-flash | 0.6309 / 0.6711 | 0.5862 / 0.5973 | 0.5949 / 0.6040 | 같음 |
| glm-5.3 · glm-5.3-flash | 0.6001 / 0.5667 | 0.5940 / 0.5800 | 0.5704 / 0.5467 | 같음 |
| gemini-3.7 · 3.8 | 0.6262 / 0.6133 | 0.6288 / 0.6200 | 0.6177 / 0.6200 (+ markbarney 3.7) | 같음 |

- S1 가설의 근거(0.6092 → 0.6349)는 네 쌍 중 한 쌍입니다. 다른 쌍은 짝만 쓰면 내려가거나 비슷했습니다. 2차(정제 + 짝)는 네 쌍 모두 raw보다 낮습니다.
- 다만 S5 비교는 **행 수가 다릅니다**(짝만 쓰면 행이 절반 안팎으로 줄어듦). 이번 설계는 라벨별 행 수를 v11과 같게 두고 **어떤 행을 뽑는지만** 바꿉니다. 그래서 S5 숫자로 결과를 미리 알 수 없고, 같은 행 수의 무작위 추출(음성 대조 Q)과 P0에서 먼저 비교합니다.
- NIM glm-5.3-flash(S5 2차 headline): glm 쌍 짝 정확도 0.5667 → 0.6467(풀 정제 + glm-5.3 low 제외 + NIM v12 F6_prop70). glm-5.3 low 제외는 이 가설 요소가 아니라 넣지 않습니다.

### 위험 (미리 적어 둠)

- n-gram 블렌드 몫은 0.2입니다. v11-H9(n-gram에 gemini 공개 짝)는 n-gram 단독 쌍 AUC +0.023이었지만 게이트 뒤 BA −0.0028이었습니다. **쌍 AUC는 올랐는데 BA가 안 오르면 따로 적습니다**(6장).
- 목표 라벨 행이 바뀌면 4-View 어휘·IDF가 바뀌어 다른 라벨 점수도 조금 움직입니다. 이 효과는 요소에 포함된 것으로 봅니다(v11-H9·v14-H3과 같은 처리). 그래서 C5(손대지 않은 13개 라벨 recall)를 봅니다.
- 짝 우선 추출은 프롬프트 다양성을 줄입니다(fable 5,000행이 약 4,300개 프롬프트에서 나옴, v11 무작위는 더 많음, 추정). 이게 손해일 수 있습니다.
- 기대 크기(추정, 판정과 무관): SK −0.003 ~ +0.003.

## 2. 후보 행과 정제 (S5 규칙 그대로)

### 2.1 풀 (11/18 판, v11 n-gram이 쓰는 판)
- `data/open-pool/ntl_open_pool.parquet` (md5 `10d1c13b5a9f9a8c3c2cf64a1d4508b8`, 231,036행). 노트북 필터(라벨 18개, train과 정규화 텍스트가 같은 행 제외) 뒤, 목표 5개 라벨에만 아래 정제를 적용합니다.
- **S5 정제 규칙** (`analysis_v14/AUG_pairs/build_matched_pairs_v14.py`의 `LOW_FID_BY_MODEL`과 `leak_ok`, 그대로 옮김):
  - 저충실도 출처 제외: gemini-3.7 `prvsiyan/prvsiyans-extended-name-that-llm-dataset` / gemini-3.8 `adurey/ntl-proxy-gen-20261031`, `bingli283/ntl-gen-pilot-v1`, `kilupy/ntl-18-model-corpus` / glm-5.3·glm-5.3-flash `kilupy/ntl-18-model-corpus`, `hansamaqht/name-that-llm-glm-extra` / claude-fable-5 `bingli283/ntl-gen-pilot-v1`.
  - 누수 제외: `max_sim_train_prompt` < 0.1840, `max_cos_train` < 0.30, `flag_near_train_prompt`·`flag_train_prompt_regen` 거짓 (결측은 S5처럼 0·거짓).
  - **glm-5.3 `gen_reasoning == "low"` 제외** (2026-12-03 S5 2차 보고 반영, 실행 전 추가. 11/18 판 1,933행, 다른 필터 전). S5 2차 glm 쌍 최고 구성의 규칙입니다. M과 Q가 같은 후보를 쓰므로 M − Q(짝 추출 몫)에는 영향이 없습니다.
  - `kilupy/ntl-18-model-corpus`: S5는 전 라벨 제거를 권했지만, 목표 밖 13개 라벨은 v11 그대로 둡니다(요소 하나 규칙). 목표 5개 라벨에서는 위 저충실도 목록에 이미 들어 있습니다(fable-5는 이 출처 행 0).
- colajia v1·v2: 11/18 판 목표 라벨에 colajia 출처 행은 0행입니다(설계 전 셈). 외부 colajia 파일은 쓰지 않습니다. S3는 선택된 행의 `source_dataset`에 "colajia"가 없음을 확인합니다.
- markbarney gemini-3.7(S5 2차 gemini 짝 파일에 들어 있음, S5 2차 권장 785행)은 이 가설 요소(목표 라벨 선택 규칙 + NIM)가 아닌 새 데이터라 넣지 않습니다.

설계 전 직접 셈 (glm-5.3 low 제외 **전** 숫자) (train 정규화 중복 제외 **전**, 풀 열만 읽음):

| 라벨 | 노트북 필터 전 | 저충실도 | 누수 | 정제 후 | v11 표본 행 수 |
|---|---|---|---|---|---|
| claude-fable-5 | 12,773 | 48 | 954 | 11,781 | 5,000 |
| glm-5.3 | 12,450 | 503 | 783 | 11,204 | 5,000 |
| glm-5.3-flash | 12,745 | 511 | 825 | 11,463 | 5,000 |
| gemini-3.7-flash | 3,541 | 266 | 115 | 3,162 | 3,107 (전부) |
| gemini-3.8-flash | 23,542 | 772 | 1,319 | 21,519 | 5,000 |

- 정제 후 같은 프롬프트(`prompt_canon`) 수: fable · glm-5.3 · glm-5.3-flash 셋 다 있는 프롬프트 4,312개, 셋 중 둘 이상 7,546개 / gemini-3.7 · 3.8 둘 다 2,946개.

### 2.2 NIM glm-5.3-flash 행 (S5 2차)
- 1순위: `data/aug_pairs/gen_glm-5_3-flash/nim_glm53flash_v14_clean.parquet`(S5 expq `s5_v14_nim_eval`이 만드는 v12 + v14 통합 정제본, 823행) 중 `pass_f6_prop70 == True` **576행**(2026-12-03 확인, S5 2차 권장과 같음). F6_prop70은 S5 2차 glm 쌍 최고 구성의 필터입니다.
- 그 작업이 실패했거나 파일이 없으면(대체): `nim_glm53flash_v12_clean.parquet`의 `pass_f6_prop70 == True` 363행만 씁니다. 어느 쪽을 썼는지 로그와 result.md에 적습니다. (expq가 FIFO라 `s5_v14_nim_eval`은 이 실험 작업보다 먼저 돕니다.)
- 추가 점검(S3): `format_ok` 참, 텍스트 비어 있지 않음, `sim_train_prompt` < 0.1840, `max_cos_train` < 0.30, 정규화 텍스트가 train·11/18 판 풀(필터 뒤 전체)과 겹치지 않음. 걸리는 행은 빼고 수를 적습니다(S5 필터상 0행 기대).
- NIM 행의 `prompt_canon`은 11/18 판 프롬프트와 같은 체계입니다(설계 전 셈: v14 304행은 304개 모두 fable·glm-5.3 풀 프롬프트와 겹침, v12 519행은 415 / 489개). `match_weight`는 1.0으로 둡니다.
- 저장: `out/v14/H7/nim_rows.parquet` (열 `text`, `model`, `prompt_canon`, `source`(= nim_v14clean 또는 nim_v12clean), `src_id`, `n_words`, text sha1).

## 3. 추출 규칙 (실험 전 고정)

### 3.1 기본 표본과 바꾸기 (v14-H3 방식)
1. 기본 표본: v11과 똑같이 `sample_pool(5000, seed=s)`(노트북 함수, 11/18 판, 노트북 필터). 18개 라벨 모두 v11 같은 시드와 같은 행·순서. R0 = 88,107행.
2. 기본 표본에서 목표 5개 라벨 행을 빼고, 3.2(M) 또는 3.3(Q)로 뽑은 목표 라벨 행을 끝에 붙입니다(라벨 순서는 2.1 표 순서, 라벨 안에서는 뽑힌 순서). 다른 13개 라벨 행은 기본 표본 안 상대 순서를 지킵니다.
3. 라벨별 목표 행 수 n_l = min(5,000, 그 라벨 후보 행 수). 후보 = 2.1 정제 뒤 + train 중복 제외 뒤 + `match_weight` > 0 (glm-5.3-flash는 + NIM 행). gemini-3.7은 후보 전부(약 2,750행 추정, v11 3,107행)입니다.
4. 가중치(v14-H3 식): train 행 12. 풀 행 가중치 = R0 / 18 / (그 라벨 행 수), R0 = 88,107. 라벨별 가중치 합과 전체 합은 v11과 같습니다. 목표 라벨을 바꾸지 않으면 v11 식과 비트 단위로 같습니다.
5. 표본 뒤 처리(4-View 어휘를 표본에 맞춤, 문체 블록 α 0.2, LinearSVC C 0.1, fold `analysis_v4/oof_v4.npz`, fit 순서)는 v11 노트북 n-gram 셀 그대로입니다.

### 3.2 M: 같은 프롬프트 짝 우선 공동 추출 (판정 대상)
- 묶음 G1 = {claude-fable-5, glm-5.3, glm-5.3-flash}, G2 = {gemini-3.7-flash, gemini-3.8-flash}. 묶음마다 따로 합니다.
- 프롬프트 p의 짝 수 k(p) = 묶음 라벨 중 p에 후보 행이 하나라도 있는 라벨 수(빈 `prompt_canon` 행은 k = 1로 봄).
- 층: k = |G| → |G|−1 → … → 1 순서. 층 안의 프롬프트 순서는 `np.random.default_rng(1000 + s)`로 한 번 섞고, **묶음의 모든 라벨이 같은 순서**를 씁니다(그래서 라벨들이 같은 프롬프트를 고릅니다).
- 라벨마다: 위 층부터, 층 안에서 1회차는 프롬프트마다 한 행, 2회차는 남은 행에서 프롬프트마다 한 행, … 층이 바닥나면 다음 층. n_l에 닿으면 멈춥니다. 한 프롬프트 안에서 행 고르기는 같은 rng로 `match_weight` 비례 추출입니다.
- glm-5.3-flash의 NIM 행은 **0층**: 다른 행보다 먼저 전부 넣습니다(n_l 안에 셈). NIM 행의 프롬프트도 k(p) 계산에 넣습니다.
- 예상(설계 전 셈, 추정): G1은 셋 다 있는 프롬프트 4,312개에서 1회차 4,312행 + 2회차로 5,000행을 거의 다 채웁니다. G2는 gemini-3.8 5,000행 중 약 2,946행 이상이 3.7과 같은 프롬프트에서 나옵니다.

### 3.3 Q: 음성 대조 (같은 행 수, 무작위)
- M_s와 라벨별 행 수가 같고, glm-5.3-flash NIM 행도 M과 같이 전부 넣습니다. 나머지는 같은 후보(2.1 정제 뒤)에서 `match_weight` 비례 무작위(`sample_pool` 방식, rng `default_rng(2000 + s)`)로 뽑습니다.
- 그래서 **M − Q = 짝 우선 추출만의 몫**, Q − C = 정제 + NIM의 몫입니다.

## 4. 군 (고정)

| 군 | 기본 표본 시드 | 목표 5개 라벨 | n-gram OOF | 역할 |
|---|---|---|---|---|
| **V11** | (커널) | v11 | `analysis_v10/oof_v10.npz` `ng_logits` (읽기만) | v11 기준값 (R1) |
| **C0** | 0 | v11 그대로 | `out/pool/ngram_oof_n5000_bal.npz` (읽기만) | 같은 조건 대조 |
| **C1** | 1 | v11 그대로 | `out/v11_H3/A1/ngram_oof_n5000_bal.npz` (읽기만) | 시드 대조 |
| **M0** | 0 | 3.2 (s = 0) | 새로 `out/v14/H7/M0/` | **판정군** |
| **M1** | 1 | 3.2 (s = 1) | 새로 `out/v14/H7/M1/` | **판정군** (시드 반복) |
| Q0 | 0 | 3.3 (s = 0) | 새로 `out/v14/H7/Q0/` | 음성 대조(기제 확인). 판정에 안 씀 |

- **판 효과 Δ = ½[(M0 − C0) + (M1 − C1)]**. 시드 잡음 = ½[|C1 − C0| + |M1 − M0|]. 기제 몫 = M0 − Q0 (참고).
- DeBERTa는 모든 군에서 H4(`out/v11/H4/ntl_deb_v11h4_oof.npz`), LoRA는 v9(`oof_v10.npz` `lora_logits`). 군마다 n-gram 로짓만 바뀌고, T_ng와 게이트 회사별 LR은 그 n-gram으로 다시 계산합니다(v11 노트북과 같음).

### 4.1 재현 점검 (C0 재현 먼저. 하나라도 어긋나면 멈추고 S2에 알림. R7만 기록)

v14-H3 design.md 4.1의 R0 ~ R8을 그대로 씁니다(같은 기준값). 바뀌는 곳만:
- R3: M0·M1·Q0 표본의 목표 밖 13개 라벨 행이 R2 표본의 같은 라벨 행과 같은 행·같은 상대 순서. 목표 5개 라벨 행 수 = 3.1-3의 n_l. M_s와 Q_s의 라벨별 행 수가 같음. NIM 행이 M·Q 모두에 전부 있음. 선택 행에 colajia 출처 0, 저충실도 출처 0, 누수 행 0.
- R4: 목표 라벨을 바꾸지 않을 때 3.1-4 식 = v11 식(비트 단위). M0에서 목표 밖 행 가중치 = v11과 같음, 전체 합 = 88,107(1e-6 상대).
- 결정성: 같은 s로 M·Q 표본을 두 번 뽑아 같은지(행 id·순서) 봅니다.
- selftest(실행 전): M0 = M1 = Q0 = C0(M1 = C1)로 넣고 평가·시뮬레이션 경로의 모든 Δ가 정확히 0인지 봅니다.

## 5. P0 (본 fit 전, 문턱. 결과 뒤 안 바꿈)

목표 4쌍(gemini-3.7 · 3.8, glm-5.3 · glm-5.3-flash, fable-5 · glm-5.3, fable-5 · glm-5.3-flash)마다, 군 C_s·Q_s·M_s(s = 0, 1) **표본의** 그 두 라벨 행으로 S5의 `binary_transfer`(`analysis_v12/AUG_pairs/eval_generated.py`, import)를 돌립니다. 지표: train 전이 쌍 AUC, 같은 프롬프트 짝 정확도. 24회.

- **P0-a**: 4쌍 · 2시드 평균 쌍 AUC Δ(M − C) > 0.
- **P0-b** (음성 대조): 4쌍 · 2시드 평균 쌍 AUC Δ(M − Q) > 0.
- **P0 = P0-a 그리고 P0-b.** P0가 거짓이면 본 fit을 하지 않고 **기각**(P0 거짓)입니다. 짝 정확도, 쌍별 값은 판정과 별개로 모두 적습니다.
- 이유: 기제(같은 프롬프트 짝 → 문체 차이)가 같은 행 수 무작위보다 나은지 싸게 먼저 봅니다. S5 2차 반대 근거(1장)가 있어서 문턱을 둡니다.
- 사후 P0(본 fit 뒤, 판정에 안 씀): 18라벨 n-gram 단독 OOF에서 4쌍의 쌍 AUC(두 라벨 정답 행에서 log p(A) − log p(B)로 줄 세운 AUC)와 같은 프롬프트 짝 정확도(v14-H3 5.1과 같은 정의), V11·C0·C1·M0·M1·Q0.

## 6. 지표

- v14-H3 design.md 5.1과 같습니다(SK 주, M0·M1·M2, 프롬프트 150개 paired bootstrap 1,000회 rng seed 0, fold 부호, G2 test 경로 Δ̄(P 6개)·P7 최솟값, 쌍·라벨 지표). 군 이름만 K → M, KH0 → Q0.
- 쌍 표는 목표 4쌍(게이트 뒤, SK, test 경로 m18): 상호 오답, 두 recall, 쌍 AUC. 8쌍 합, 전체 오답.
- **손대지 않은 13개 라벨**(목표 5개 밖) SK recall 평균의 판 효과 Δ.
- 진단(판정에 안 씀): D1 후보·정제 단계별 행 수, 층별 뽑힌 행 수, 라벨별 뽑힌 프롬프트 수(다양성), 묶음 안 라벨 간 프롬프트 겹침 비율(M·Q·C), 단어 수 평균, em dash 비율. D3 표본·fit 정보. D4 C0 → M0 고침·망침(SK). D5 M0 − V11(참고).

## 7. 판정 기준 (실행 전 고정. 결과를 본 뒤 바꾸지 않음)

Δ는 4장 판 효과 Δ(두 시드 짝 평균)입니다.

| # | 조건 | 기준 | 판정 |
|:-:|---|---|---|
| P0 | 5장 P0-a 그리고 P0-b | 참 | 거짓이면 본 fit 없이 기각 |
| **C1 (주)** | Δ_SK, P(Δ > 0), Δ > 0인 fold 수 | Δ ≥ **+0.0040**, P ≥ **0.90**, ≥ **4/5** | 채택 조건 |
| **C2** | G2 test 경로 P 6개 Δ̄ | **> 0** | 채택 조건 |
| **C3** | G2 test 경로 P 7개 시나리오 평균 Δ의 최솟값 | **≥ −0.0030** | 채택 조건 |
| C4 | Δ_SK(M0 − C0) > 0 그리고 Δ_SK(M1 − C1) > 0 | 참 | 채택 조건 |
| C5 (부) | 손대지 않은 13개 라벨 SK recall 평균 Δ | ≥ −0.005 | 채택 조건 |

결론 규칙:
- **채택(LB 후보)**: P0와 C1 ~ C5 모두 참. → 8장 후보를 만들고 S1에 `worker_done`으로 올립니다.
- **기각**: P0 거짓, **또는** Δ_SK ≤ 0, **또는** C2의 Δ̄ < −0.0020.
- **보류**: 그 밖.
- 표본·fit·평가가 끝나지 못하면 판정하지 않고 `failed`로 보고합니다. M1이 없으면 C4를 볼 수 없으므로 최대 보류입니다.
- 꼭 보고(조건 아님): 목표 4쌍 상호 오답(게이트 뒤, SK, m18)과 쌍 AUC, 목표 5개 라벨 recall, M0 − Q0(SK, 4쌍 상호 오답 합).
- **쌍 AUC는 올랐는데 BA가 안 오르면**: "n-gram 단독 4쌍 평균 쌍 AUC Δ > 0이고 Δ_SK ≤ 0"을 한 줄로 적습니다.
- 가설의 부분 주장 "짝 추출 자체가 도움": M0 − Q0 SK > 0이고 4쌍 상호 오답 합(SK) M0 < Q0이면 "지지", 둘 다 반대면 "지지 안 됨", 그 밖은 "불분명".

## 8. 비용과 실행

- CPU만. GPU·Colab·인터넷 없음.
- 시간(v14-H3 실측과 v11-H9로 추정): 점검 작업(후보·NIM·표본 만들기, R0·R2~R5, P0 24회, selftest) 약 45분. 본 작업(prepare·fit M0 → M1 → Q0, 평가, 시뮬레이션) 약 2시간.
- 메모리: v14-H3과 같은 규모(약 88,000행) → expq `est_mem_gb` 8.5, `est_cores` 4(무거운 작업), `timeout_h` 점검 2 / 본 5.
- P0가 거짓이면 본 작업을 내지 않습니다.

## 9. 채택되면: v14 후보 (커널 준비까지만)

1. 비공개 Kaggle 데이터셋 `blkbeansoymilk/ntl-nim-flash-v14h7`(새로 만듦, 기본 비공개): `nim_rows.parquet`(2.2 행)과 출처를 적은 README(NVIDIA NIM `z-ai/glm-5.3-flash` 생성, 프롬프트는 Open Pool `prompt_canon`, 설정 temp 1.0 top_p 0.95). 업로드는 expq `cpu` 작업.
2. 노트북 `name_that_llm_v14_H7.ipynb` = `name_that_llm_v11.ipynb`의 n-gram 셀 표본 줄 뒤에 3.1-2·3.2 교체 코드(정제 규칙 포함, 11/18 판 풀 열만 씀)를 넣고 풀 가중치 한 줄을 3.1-4 식으로. 생성 도구 `analysis_v14/H7_matched_pool/make_v14_H7.py`(끝에 v11과 코드 셀 diff 출력). 다른 셀은 그대로.
3. 커널 폴더 `analysis_v14/H7_matched_pool/kernel/`(id `blkbeansoymilk/name-that-llm-v14-h7`, `"is_private": true`, 데이터셋 소스에 위 데이터셋 추가).
4. 로컬 점검: 후보 노트북 n-gram 셀을 감싸 뽑은 표본·fold 0 OOF = M0 (최대 절대 차이 ≤ 1e-6).
5. **커널 push·실행, 대회 제출은 하지 않습니다.** S1이 정합니다.

## 10. 파일

| 항목 | 위치 |
|---|---|
| 설계(S2) | `analysis_v14/H7_matched_pool/design.md`, S3 스펙 `spec_S3.md` |
| 코드(S3) | `h7_pool.py`(후보·NIM·표본·점검·P0·prepare·fit, v14-H3 `h3k_pool.py` 복사), `h7_eval.py`(`h3k_eval.py` 복사), `sim_h7.py`(`sim_h3k.py` 복사), `run_h7.sh` |
| 로그 | `analysis_v14/H7_matched_pool/logs/` |
| 결과 요약 | `analysis_v14/H7_matched_pool/result.md` (S3, 숫자는 로그에서 그대로, 판정은 S2) |
| 산출물(git 제외) | `out/v14/H7/` (`nim_rows.parquet`, `cand.parquet`, `input_1118/`, `M0/`·`M1/`·`Q0/` 캐시와 OOF, `p0.json`, `scores.npz`, `sim_runs.csv`, `selftest/`) |
| 판정 | `EXPERIMENTS.md` "실험 14-H7" (S2) |
