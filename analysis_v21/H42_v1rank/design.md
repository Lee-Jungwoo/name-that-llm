# v21-H42 design: V1 GLM 순위 통계 되살리기(R2b-01) · V1이 읽을 행 고르기(R2b-03) — CPU P0(결과 전 커밋)

- **R73 (닫힌 길 grep, HEAD 8d7e641)**: `hypotheses_v21.md` · `hypotheses_v20.md`에서 "순위 · rank · 엔트로피 순 · priority · 읽을 행" grep → H42 자기 줄(74행)만 나옵니다. v21-H36(71d9db5 design, 결과 '묶음 + 시간 카드')은 공개 INT4 표를 **그대로** 썼고 죽은 열을 적지 않았습니다. H4 · H8 · H11은 덮개 '몇 행'(시간), H36 · H38은 '무엇으로 · 얼마나 길게'였습니다. '어느 행'(순서)을 바꾼 카드, 순위 열을 채운 카드는 없습니다.
- **R75 (실행 중 무게 · 바뀐 행)**: A(Av734p20) V1 켜짐. 셀 31 `--hybrid-alpha 0.50` · `--max-cover 0.40`, ll_model W 1.5, PB-115 머리(LR 0.55 + LGBM 셋 0.45), 실효 덮개 **0.243**(v21-H8). 읽을 행 순서는 셀 29 `prefix_variant_stage.py` 209행 `order = np.argsort(-mass, kind='stable')`(mass = glm-5.3 + flash 확률). H36 대리에서 IQ3-A@0.243이 바탕 대비 287행을 바꿨습니다(H36 result 2장). 무게 0 · 바뀐 행 0이 아니므로 카드를 짓습니다.
- **R76**: 새 외부 산출물 없음. H36이 대조한 공개 표(`pb_train_int4_d9.parquet` sha256 472a3a7b…a933)와 lumibee PB-115(`out/v20/H5/pb115_public`)만 다시 읽습니다. 받기 0.
- T1 task_feb41f6337ad, dispatch ctx_fcb2279dd7bd, 12-13 06:5x KST. 근거: `out/orchestration/research/R2_papers_20261213-0652.md` R2b-01 · R2b-03.
- 비교 기준 줄(R18): **v21 = Av734p20(`ntl-v20-h19-av734p20` v1, LB 0.734)**. 대리 바탕 = B0 A 근사 OOF 2,699행(`analysis_v20/H20_sibclm/judge_h20.py` load_base, BA 0.6402). 틀 = H36 `p0_int4.py`(함수를 import해 그대로 씀: `fit_pb115` · `v1_update` · `head_metrics` · `ledger`), paired = `judge_h20.paired`(프롬프트 묶음 bootstrap 2,000).

## 0. 결과 전 확인(CPU 5분, 이 커밋 전에 한 것 — 판정 숫자 아님)

- `pb_train_int4_d9.parquet` 115열 중 **상수 4열**: `glm53:top5` · `glm53:top20` · `glm53:rank_ge100` · `p:excl_t5_f`(값 1 · 1 · 0 · 0).
- 원인: `glm_reader.py` 441행 `out['top1'] = (lpr.argmax(-1) == t)` — 전체 순위를 세지 않고 top-1 표시만 저장. `glm_stage.py --cols4`가 "rank as 0 for a top-1 token and 1 otherwise"로 순위 칸을 채움. 그래서 상수 4열 외에 **뒤틀린 8열**도 있습니다(값이 top-1 표시의 함수로 줄어듦): `glm53:logrank_mean`(= log 2 × (1 − top1)) · `glm53:logrk_hi_ent` · `d:logrank_mean` · `p:dlrk_mean` · `p:dlrk_std` · `p:dlrk_tstat` · `p:excl_t5_g` · `p:excl_t5_diff`(8열; `excl_t5_g`는 GLM 쪽이 늘 top-5라 'flash가 top-5 밖' 비율로 바뀜).

## 1. R2b-01: 순위 열 채운 INT4 판

### 가설 한 줄
H36 INT4 판의 GLM 이진 BA −0.0200은 GLM-5.3 순위 통계가 죽은(상수 · 뒤틀린) 탓이고, 그 열을 순위가 살아 있는 값으로 채우면 H36 PASS 조건이 모두 선다.

### 바꾸는 요소 하나
INT4 115열 표의 **순위 유래 열만** IQ3 값(lumibee 표, 같은 train 2,699행, 맞춤 · 읽기 모두 같은 값)으로 바꿉니다. 나머지 열 · 머리 · V1 갱신 · 덮개는 H36 INT4 팔 그대로입니다. 이것은 "`glm_reader.py`가 전체 순위를 세면"의 **대리**입니다(IQ3 GGUF 순위 ≠ INT4 순위, 384 ≠ 512토큰; 진짜 고침은 Kaggle T4 다시 읽기, 이번 승인 밖).

### 팔 (H36 틀: B0 5 fold로 PB-115를 다른 fold에 맞추고 남긴 fold를 읽음, LGBM 1스레드)

| 팔 | 특징 | 덮개 |
|---|---|---|
| `int4`(재현) | H36 INT4 그대로 — H36 `p0_ll18.npz`의 `int4`와 같아야 함(K0 탐침: 최대 절대 차 < 1e-6) | c_int4 = 0.3272 |
| **`int4_fill4`**(주) | 상수 4열을 lumibee 값으로 | 0.3272 |
| `int4_fillr`(둘째) | 상수 4열 + 뒤틀린 8열(위 0장) = 12열을 lumibee 값으로 | 0.3272 |
| `iq3A_kill4`(원인 진단) | IQ3-A 팔(lumibee 맞춤 · 160토큰 읽기)에서 같은 4열을 INT4 상수로 덮음 | 0.243 |
| 비교 기준 `iq3_A` | H36 `p0_ll18.npz`의 `iq3_A` | 0.243 |

### 판정(결과 전 숫자, H36 design 4장 그대로)
- 주 비교 = **`int4_fill4`@0.3272 − `iq3_A`@0.243** 18-way BA(V1 갱신 뒤 argmax).
- **H36 PASS로 바뀜** = Δ ≥ 2 SD ∧ 95 % 아래 > 0 ∧ 고침 > 망침 × 1.3 ∧ **GLM 이진 BA Δ > 0**(V1 갱신 전 머리, `int4_fill4` − `iq3_A`, 참 GLM 300행) ∧ c_int4 ≥ 0.20. 하나라도 깨지면 "H36 그대로(묶음 + 시간 카드)".
- 교정 관문(H36 R55 고침 그대로): `iq3_A` loss3 0.2096 ± 0.010(H36 0.2099), `int4` loss3 0.1808 ± 0.010. 섞음 대조는 H36의 +0.0007(42 / 40)을 그대로 적습니다 — 이 틀의 성질이라 새로 재지 않습니다. 그래서 글자 그대로의 H36 판정은 섞음 관문 때문에 "대리 무효(미결)"에 머물 수 있고, H42의 답은 **성능 조건이 서는가**입니다(둘 다 result에 적음).
- 원인 확인(보고 + 해석 규칙): `iq3A_kill4`의 GLM 이진 BA가 `iq3_A`보다 내려가면(≤ −0.0067 = 2행/300) "순위 열이 GLM 형제 판별에 쓰인다"를 지지, 그대로면 원인 후보에서 약해짐. `int4_fill4` GLM 이진 BA − `int4` GLM 이진 BA > 0이면 "채우면 되찾는다".
- 둘째 팔 `int4_fillr`도 같은 조건으로 적되, 주 판정은 `int4_fill4`(사후 선택 없음).
- 열 신호 보고(카드 문턱 ①의 대리): lumibee 4열 각각 glm-5.3 대 나머지 · flash 대 나머지 AUC(max(AUC, 1 − AUC)). 카드 문턱 ≥ 0.65.

## 2. R2b-03: V1이 읽을 행 순서

### 가설 한 줄
V1이 읽을 행을 GLM 질량 큰 순 대신 3-way [비GLM, glm-5.3, flash](A 근사 확률) **엔트로피 큰 순**으로 고르면, 같은 덮개에서 V1이 결정을 뒤집을 행을 더 많이 읽어 18-way BA가 오른다.

### 바꾸는 요소 하나
셀 29의 `order = np.argsort(-mass)` 한 줄 → `order = np.argsort(-H3)`, H3 = −Σ p log p, p = [1 − m, p_53, p_f](logA softmax). LL · 머리 · W · α · 덮개 그대로. compute_hybrid_delta의 온도는 logA 전체로 맞추므로 행 선택과 무관합니다(확인: `match_temperature(zl, …)`, zl = 모든 행).

### 팔 (LL은 H36 `p0_ll18.npz` 재사용, 새 맞춤 없음)
- 순서: `mass`(지금 A) · **`ent3`**(주) · `lrgain`(둘째: 다항 LR {망침, 그대로, 고침}을 다른 4 fold 행의 '덮개 1.0 갱신 결과'로 맞추고 남긴 fold에 점수 P(고침) − P(망침); 입력 4열 = 질량 m, |p_53 − p_f|, logA top-2 차, log 글자 수; StandardScaler + C 1.0. 다른 fold 행의 LL은 남긴 fold 라벨을 본 머리에서 나왔으므로 약한 누설이 있음 — 보고만, 둘째 팔).
- LL 팔: **`iq3_full`@0.243**(주, 카드 그대로: lumibee 표는 2,699행 모두 있음) · `iq3_A`@0.243 · `int4`@0.3272(보고).
- 덮개 0.243은 ramp 구간(0.30 ~ 0.40) 아래라 ramp 없음. int4@0.3272에서는 ramp가 순서 위치로 걸림(A 그대로).

### 판정(결과 전 숫자, 카드 문턱)
- 주 비교 = 같은 LL(`iq3_full`) · 같은 덮개 0.243에서 **`ent3` − `mass`** 18-way BA, paired(두 순서 예측끼리의 고침 · 망침, SD = √(f / 2,699)).
- **채택 후보(셀 29 한 줄 바꿈)**: Δ ≥ 2 SD ∧ 고침 > 망침 × 1.3 ∧ V1 갱신 뒤 GLM 이진 BA(참 GLM 300행, glm-5.3 · flash 두 열 argmax의 2-class BA) Δ ≥ 0 ∧ **시간 맞춘 팔의 Δ > 0**.
- 시간 맞춘 팔: 선택 행의 토큰 합(INT4 표 `glm53:n_tok`, 512 캡 · H36 장부와 같은 단위)이 `mass` 순서보다 5 % 넘게 크면, `ent3` 덮개를 `mass`@0.243의 토큰 합에 맞춘 행 수로 줄인 팔을 함께 잽니다(5 % 안이면 주 팔 = 시간 맞춘 팔).
- **묶음**: 0 < Δ < 2 SD. **기각**: Δ ≤ 0. `lrgain`은 같은 문턱으로 적되 주 판정에 쓰지 않습니다(사후 선택 없음).
- 보고: 세 LL 팔 × 세 순서의 BA · 바뀐 행 · glm 재현율 · 두 순서 선택 행 겹침 비율 · 선택 행 토큰 합.

## 3. 자원 · 시간 추정

- 서버 CPU ≈ 20 ~ 25분(R2b-01 맞춤 4팔 × 5 fold × LGBM 3, H36 실측 4팔 16분 55초; R2b-03 맞춤 없음 < 2분), `nice -n 10`, 1스레드, RSS < 1 GB. expq로 냄. GPU 0, 제출 0, 받기 0.
- 외부 자료(H36과 같음): `siddhantrajhans/name-that-llm-pipeline-code` v1(Apache-2.0, `pb_train_int4_d9.parquet` sha256 472a3a7b…), lumibee PB-115(`out/v20/H5/pb115_public`, v20-H5 기록), teddybrown414 160토큰 흔적(CC BY 4.0, H29 사본). 외부 가중치 칸: 없음(공개 특징표만).
- 다음 단계(결과 뒤, 이번 승인 밖): R2b-01 PASS면 `glm_reader.py` 한 줄 `rank = (lpr > lpr.gather(1, t[:, None])).sum(-1)` + Kaggle T4 ≤ 1h 600행 다시 읽기(카드 첫 단계). R2b-03 PASS면 Av734p20 셀 29 한 줄 판(LB 탐침은 S1 결정).
