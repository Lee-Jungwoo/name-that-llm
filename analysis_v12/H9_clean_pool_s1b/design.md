# 실험 12-H9 설계: 정제한 풀 + 새 외부 데이터로 DeBERTa Stage 1b

작성: S2 "실험 설계 v12-H9" (dispatch ctx_3fb91c4e39d8), 2026-11-30. 상위: S1 "가설 제안" (v12, ctx_c46b8714a863). 출처: 자체 (S5 v12 데이터, `docs/10_aug_pairs_v12.md` 3a790e4).
**실행 전에 쓴 문서입니다. 6장의 판정 기준은 결과를 본 뒤 바꾸지 않습니다.**

## 1. 가설과 바꾸는 요소

- 가설: v11 DeBERTa(H4)는 v10 Stage 1 가중치에서 **정제하지 않은 풀 전체**로 1 epoch를 더 학습했습니다(Stage 1b). 같은 Stage 1b를 **S5 v12 필터로 정제한 풀 + 새 외부 데이터**로 하면, Stage 2 뒤 DeBERTa가 어려운 쌍을 더 잘 가릅니다. 그래서 v11의 게이트 뒤 + Sinkhorn OOF BA가 오릅니다.
- 바꾸는 요소는 **Stage 1b 학습 데이터 하나**입니다(2장 표의 행 집합).
- 그대로 두는 것: 시작 가중치(v10 Stage 1), Stage 1b 학습 설정(H4와 같음: 본체 lr 1e-5, 헤드 × 20, warmup 5%, cosine, 1 epoch, 라벨 균형 가중치, label smoothing 0.05, 배치 순서 seed 43, 실효 배치 16, fp16), Stage 2(fold 5개 + 전체, v10·H4와 같음), n-gram(v8), LoRA(v9), 블렌드 0.6/0.2/0.2, 분기별 온도, 회사 게이트, G2 γ(n_c), Sinkhorn.
- 풀 판은 H4와 같은 **11/18 고정판**(md5 `10d1c13b5a9f9a8c3c2cf64a1d4508b8`)입니다. S5가 권한 Open Pool v18로 바꾸면 요소가 둘이 되므로 쓰지 않습니다.
- 1 epoch이므로 행 수가 바뀌면 스텝 수도 바뀝니다(14,435 → 14,563, +0.9%). 이것은 데이터 요소에 딸린 것으로 봅니다.

### 목표 쌍과 방향

| 쌍 | v11 게이트 뒤 상호 오답 | 데이터를 바꾼 라벨 | 역할 |
|---|:-:|---|---|
| gemini-3.7-flash · gemini-3.8-flash | 86 | 3.7 +5,752행, 3.8 +3,889행 | 목표 |
| glm-5.3 · glm-5.3-flash | 70 | 저충실도 2소스 제거, flash +363행 | 목표 |
| gpt-5.5 · kimi-k3 | 37 | kimi reasoning ≠ high 제거, +905행 | 목표 |
| claude-fable-5 · glm-5.3-flash | 57 | (fable-5 그대로) | 부 지표 |
| claude-fable-5 · glm-5.3 | 58 | (fable-5 그대로) | 부 지표 |

- 방향: **다른 방향(데이터 품질)**. v11-H9(n-gram 풀)와 v11-H11(DeBERTa Stage 2)은 양을 더하는 방식이었고 둘 다 기각됐습니다. 이번에는 train 분포와 맞는 데이터만 남기고, 넣는 자리도 Stage 1b로 다릅니다.

## 2. 데이터 규칙 (실행 전 고정)

### 2.1 근거 (S5, 이진 TF-IDF+LR의 train 전이 AUC / 같은 프롬프트 짝 정확도)

| 쌍 | 구성 | 전이 AUC | 짝 정확도 | 출처 |
|---|---|:-:|:-:|---|
| gemini-3.7 · 3.8 | pool25 단독 | 0.6044 | 0.6133 | docs/10 2.3절 |
| | pool25 + c0nn1e F2 + markbarney 3.7 F2 | 0.6539 | 0.6533 | 같음 |
| | pool30 + colajia 3.7(F2) + markbarney 3.7 F2 | 0.6621 | 0.7133 | 같음 |
| gpt-5.5 · kimi-k3 | pool30 전체 | 0.8490 | 0.8733 | 같음 |
| | kimi high만 + markbarney kimi F2 (3,578행) | 0.8656 | 0.9000 | 같음 |
| glm-5.3 · flash | pool25 단독 | 0.6001 | 0.5667 | 같음 |
| | 저충실도 2소스(kilupy, hansamaqht) 제외 | 0.6004 | 0.6133 | 같음 |
| | pool25 + NIM F6 (363행) | 0.6078 | 0.5867 | docs/10 3.3절 |

- 우리 11/18 판의 kimi-k3(10,516), glm-5.3(12,450), glm-5.3-flash(12,745), gemini-3.7(3,541) 행 수는 S5 표의 pool25·pool30 행 수와 같습니다. 그래서 S5의 정제 근거가 이 판에 그대로 맞습니다(직접 확인).
- 우리 판에는 c0nn1e가 없습니다(v18에는 clean_pair 6,836행이 들어 있음). 그래서 S5의 "pool30 + colajia 3.7 + markbarney 3.7"에 해당하는 구성은 "11/18 + c0nn1e F2 + colajia 3.7 F2 + markbarney 3.7 F2"입니다. 이 정확한 구성의 전이 AUC는 S5가 재지 않았으므로 S3이 데이터 점검 D3으로 잽니다(판정에 안 씀).

### 2.2 규칙

**풀 정제 (S5가 근거를 보인 라벨에만):**

| # | 대상 | 규칙 | 뺀 행 |
|:-:|---|---|--:|
| P0 | 전체 | H4와 같음: `prompt_group` 끝 id가 train prompt_id와 같은 행 제거 | 86 (231,036 → 230,950) |
| P1 | kimi-k3 | `gen_reasoning == "high"`만 남김 (default 3,656, unknown 2,054, off 1,702, other 374, low 57 제거) | 7,843 |
| P2 | glm-5.3, glm-5.3-flash | `source_dataset` ∈ {`kilupy/ntl-18-model-corpus`, `hansamaqht/name-that-llm-glm-extra`} 제거 | 1,014 (glm-5.3 503, flash 511) |

- 다른 15개 라벨의 풀 행은 H4와 **같은 행**입니다. 풀의 누수 표시(`max_sim_train_prompt` 등)로 더 거르지 않습니다(H4와 같게).

**새 데이터 (모두 `data/aug_pairs/` 아래, 읽기만):**

| # | 파일 | 라벨 | 필터 | 행 |
|:-:|---|---|---|--:|
| A1 | `filtered_v12/colajia_f2_filtered.parquet` | gemini-3.7-flash만 | F2 (파일 그대로) | 1,345 |
| A2 | `filtered_v12/markbarney_4labels_f2_filtered.parquet` | gemini-3.7-flash | F2 | 785 |
| A3 | 같은 파일 | kimi-k3 (`reasoning_setting` high) | F2 | 905 |
| A4 | `filtered_v12/c0nn1e_f2_filtered.parquet` | gemini-3.7-flash / gemini-3.8-flash | F2 | 3,622 / 3,889 |
| A5 | `gen_glm-5_3-flash/nim_glm53flash_v12_clean.parquet` | glm-5.3-flash | F6 (`pass_f6_prop70 == True`) | 363 |

- 넣지 않는 것: colajia gemini-3.8-flash(충실도 `fid_svc` 0.191), colajia gemini-3.1-pro, markbarney glm-5.3·qwen3.8-max(S5 제안 A에 없음, 목표 라벨 밖), markbarney glm-5.3-flash(temp 0.3, S5 제외 확정), NIM F6 밖 156행.
- **누수 필터(필수)**: 새 행 모두 `sim_train_prompt < 0.184` **그리고** `max_cos_train < 0.30`. F2 파일과 NIM 파일에 이미 들어 있지만, 준비 스크립트가 다시 걸고 뺀 수를 출력합니다(기대 0). 실측 최댓값: c0nn1e 0.18393 / 0.24945, colajia 0.18391 / 0.23124, markbarney 0.18379 / 0.23136, NIM 0.16217 / 0.16876.
- 중복: 새 행이 11/18 풀, train 지문과 정확히 같은 경우 0건(공백 제거 후 비교, 직접 확인). 준비 스크립트가 다시 확인합니다(같은 지문이 있으면 새 행 쪽을 뺌).
- 새 행의 `prompt_group`은 `v12h9_<출처>:<출처 행 id>`로 둡니다. P0 규칙이 새 행에 걸리면 그대로 빠지고 수를 출력합니다(기대 0).

### 2.3 결과 행 수 (직접 계산, S3 준비 스크립트가 같아야 함)

| 라벨 | H4 | H9 | 차이 | 라벨 균형 가중치 H4 → H9 |
|---|--:|--:|--:|---|
| gemini-3.8-flash | 23,537 | 27,426 | +3,889 | 0.545 → 0.472 |
| gpt-5.6-luna | 18,874 | 18,874 | 0 | 0.680 → 0.686 |
| gemini-3.6-flash | 18,447 | 18,447 | 0 | 0.696 → 0.702 |
| gpt-5.6-terra | 15,697 | 15,697 | 0 | 0.817 → 0.825 |
| gpt-5.6-sol | 14,720 | 14,720 | 0 | 0.872 → 0.879 |
| gpt-5.5 | 14,315 | 14,315 | 0 | 0.896 → 0.904 |
| claude-sonnet-5 | 13,218 | 13,218 | 0 | 0.971 → 0.979 |
| claude-fable-5 | 12,764 | 12,764 | 0 | 1.005 → 1.014 |
| glm-5.3-flash | 12,745 | 12,597 | −148 | 1.007 → 1.028 |
| glm-5.3 | 12,450 | 11,947 | −503 | 1.031 → 1.083 |
| claude-opus-4-8 | 12,158 | 12,158 | 0 | 1.055 → 1.065 |
| gpt-6-astra | 11,841 | 11,841 | 0 | 1.084 → 1.093 |
| claude-opus-4-6 | 11,168 | 11,168 | 0 | 1.149 → 1.159 |
| kimi-k3 | 10,516 | 3,578 | −6,938 | 1.220 → 3.618 |
| gemini-3.1-pro-preview | 10,513 | 10,513 | 0 | 1.220 → 1.231 |
| claude-opus-5 | 9,880 | 9,880 | 0 | 1.299 → 1.310 |
| qwen3.8-max | 4,566 | 4,566 | 0 | 2.810 → 2.835 |
| gemini-3.7-flash | 3,541 | 9,293 | +5,752 | 3.623 → 1.393 |
| **합계** | **230,950** | **233,002** | +2,052 | 최소 0.545 → 0.472, 최대 3.623 → 3.618 |

- 라벨 균형 가중치 때문에 **라벨마다 받는 전체 가중치는 H4와 같습니다(1/18)**. 바뀌는 것은 그 몫을 어떤 행이 채우는가입니다. kimi-k3는 행이 1/3로 줄어 행마다 약 3배 가중치를 받습니다. gemini-3.7은 고유 행이 2.6배가 됩니다.
- **데이터를 건드리지 않은 라벨(13개)**: gpt-5.5, gpt-5.6-luna, gpt-5.6-sol, gpt-5.6-terra, gpt-6-astra, gemini-3.1-pro-preview, gemini-3.6-flash, claude-fable-5, claude-opus-4-6, claude-opus-4-8, claude-opus-5, claude-sonnet-5, qwen3.8-max. 이 라벨들의 가중치는 +0.6~0.9% 바뀝니다(합계 행 수 변화 몫).
- 스텝: ⌈233,002 / 16⌉ = **14,563**, warmup 5% = **728**스텝(H4 14,435 / 721).

### 2.4 풀 파일

- 준비 스크립트(S3, CPU)가 위 규칙으로 `out/v12/H9/ntl_pool_v12h9.parquet`를 만듭니다. 열은 11/18 풀과 같게 두고(새 행에 없는 열은 결측), `source_dataset`에 새 행의 출처(`v12h9/colajia` 등)를 적습니다. 행 순서: 정제한 풀 행(원래 순서) 뒤에 A1~A5 순서.
- 매니페스트 `out/v12/H9/pool_manifest.json`: md5, 규칙별 뺀 수·더한 수, 라벨별 행 수, 누수 필터로 뺀 수, 중복으로 뺀 수. **2.3 표와 한 행이라도 다르면 멈추고 S2에 알립니다.**
- 학습 노트북은 이 파일을 Stage 1b 풀로 읽고 md5를 확인합니다. 11/18 원본(`data/open-pool/`)은 읽기만 합니다.

## 3. 학습 설정

### 3.1 비교 대상

| 이름 | Stage 1b 데이터 | Stage 2 | OOF | 쓰는 곳 |
|---|---|---|---|---|
| **V11** | 11/18 풀 전체 (H4) | v11 실행분 | `out/v11/H4/ntl_deb_v11h4_oof.npz` | 기준 |
| **C0h5** | 11/18 풀 전체 (H4 Stage 1b 가중치) | Stage 2만 재실행 (v12-H5 Colab VM) | `out/v12/H5/ntl_deb_v12h5c0_oof.npz` | V11의 두 번째 Stage 2 실현 (새로 학습 안 함) |
| **H9** | **정제 풀 + 새 데이터 (2장)** | v10·H4와 같은 설정 | `out/v12/H9/ntl_deb_v12h9_oof.npz` | **판정**, 채택 후보 |
| **H9r** | H9 Stage 1b 가중치 | Stage 2 fold 5개만 같은 VM에서 다시 | `out/v12/H9/ntl_deb_v12h9r_oof.npz` | H9 쪽 Stage 2 잡음 대조 |

### 3.2 잡음 대조 결정 (실행 전)

**같은 VM에서 V11 재실행 C0는 돌리지 않습니다. 대신 H9의 Stage 2를 한 번 더 돌립니다(H9r).**

- V11 쪽 Stage 2 실현은 이미 둘 있습니다: V11 자체와 v12-H5의 C0(H4 Stage 1b에서 Stage 2만 Colab에서 재실행). 게이트 뒤 + Sinkhorn(SK)은 둘 다 0.6446입니다(v12-H5 `result.md` 2장). 세 번째를 돌려도 얻는 정보가 적습니다.
- 알려진 Stage 2 재실행 잡음(SK 기준):

| Stage 1 | 실현 | SK | 범위 | 출처 |
|---|---|---|:-:|---|
| v10 Stage 1 | BASE / C0a / C0b | 0.6390 / 0.6353 / 0.6353 | 0.0037 | `h4_eval.log`, v11-H11 `h11_eval` |
| H4 Stage 1b | V11 / C0h5 | 0.6446 / 0.6446 | 0.0000 | `h4_eval.log`, v12-H5 `h5_eval.log` |

- 그래서 **잡음 크기 N = 0.0037(관측 최대 범위) → 문턱 +0.0040**으로 둡니다.
- 비어 있는 쪽은 **H9 자신의 Stage 2 운**입니다. H9 한 번이 좋은 쪽으로 뽑혔을 수 있으므로, 같은 H9 Stage 1b 가중치에서 Stage 2 fold 5개를 한 번 더 돌린 H9r로 확인합니다(약 31분, C0와 같은 비용).
- Stage 1b 자체의 재실행 잡음은 재지 않습니다(4.8시간이 더 듦). 이 몫은 H9 − V11 차이에 섞여 있습니다(추정, 위험으로 적음).

### 3.3 Stage 1b (H4와 같은 설정, 데이터만 다름)

| 항목 | 값 |
|---|---|
| 시작 가중치 | `out/v10/ntl_deb_v10_stage1.pt` (md5 `5bd3cb4c0fcaeeb13d4a0e556e40e2a9`, 읽기만) |
| 데이터 | `out/v12/H9/ntl_pool_v12h9.parquet` **233,002행** (2장) |
| 손실 | CE, label smoothing 0.05, 라벨 균형 가중치 (최소 0.472 / 최대 3.618, 평균 1) |
| epoch / 스텝 | 1 / **14,563** (실효 배치 16 = 8 × 2) |
| 학습률·일정 | 본체 1e-5, 헤드 × 20, warmup 5% (**728**스텝) + cosine으로 0까지, 새 AdamW (weight decay 0.01), 새 GradScaler |
| 배치 순서 | `make_batches(..., seed = 42 + 1)` = 43 |
| 기타 | fp16 autocast, gradient checkpointing, max_len 512, mean pooling, 검증 곡선 train 2,699개 30점(기록만), 30분 체크포인트 |
| 필수 점검 | **0스텝 검증 = 손실 1.1683 ± 0.003, BA 0.5572 ± 0.003** (H4 곡선 0스텝과 같아야 함). 다르면 멈춤 |

### 3.4 Stage 2 (H4와 같음)

- fp16으로 저장한 H9 Stage 1b 가중치(`ntl_deb_v12h9_stage1.pt`)를 다시 불러 시작. fold 5개 + 전체. 2 epoch, 본체 lr 1e-5, 헤드 × 20, warmup 10% + cosine, 실효 배치 16, label smoothing 0.05, 가중치 없음, 배치 seed 42. fold = `analysis_v4/oof_v4.npz`의 `fold`.
- H9r: 같은 노트북의 두 번째 실행 사본. Stage 1b 건너뜀(H9 Stage 1b 파일을 그대로 씀), 접두어 `ntl_deb_v12h9r_`, fold 5개만(전체 모델 안 만듦).

### 3.5 파일 이름 (모두 `out/v12/H9/`)

| 용도 | 이름 |
|---|---|
| 풀 / 매니페스트 | `ntl_pool_v12h9.parquet` / `pool_manifest.json` |
| Stage 1b 가중치 / 체크포인트 | `ntl_deb_v12h9_stage1.pt` / `ntl_deb_v12h9_stage1_ckpt.pt` |
| OOF (부분 / 최종) | `ntl_deb_v12h9_oof_partial.npz` / `ntl_deb_v12h9_oof.npz` (키 `oof`, `ids`, `y`, `fold`) |
| 전체 모델 | `ntl_deb_v12h9_full.pt` |
| H9r OOF | `ntl_deb_v12h9r_oof.npz` |
| 곡선 | `deb_curve_v12h9.csv`, `deb_curve_v12h9r.csv` |

- `out/v10/`, `out/v11/`, `out/v12/H5/`는 **읽기만** 합니다.

### 3.6 실행 환경과 비용

- **Colab T4 한 대**(Kaggle GPU는 v12-H6이 사용 중). 도구는 H4 Colab 사본(`analysis_v11/H4_deb_stage1_ep2/colab/`)을 `analysis_v12/H9_clean_pool_s1b/colab/`에 복사해 고칩니다. 바꾸는 것: 세션 이름 `ntl-v12h9`, 서버 저장 위치 `out/v12/H9/`, 받을 파일 이름, VM에 올릴 입력(v10 Stage 1 가중치 + **H9 풀 파일**), 실행 순서(H9 → H9r).
- 예상 GPU 시간 (H4 실측: Stage 1b + Stage 2 = 326.8분, C0 fold 5개 = 32.8분):

| 단계 | 시간 (추정) |
|---|---|
| VM 준비, 업로드(풀 약 120MB, 가중치 약 0.9GB), 토크나이즈 | 약 25분 |
| H9 Stage 1b (14,563스텝, H4 대비 +0.9%) | 약 4.8시간 |
| H9 Stage 2 fold 5개 + 전체 | 약 38분 |
| H9r Stage 2 fold 5개 | 약 33분 |
| **합계** | **약 6.4시간** (판정에 필요한 것 전부) |

- `NTL_STOP_AT` = VM 시작 + 7.3시간. 넘으면 체크포인트를 받아 두고 새 VM에서 이어 합니다. H9r은 H9가 끝난 뒤 남은 VM 수명 ≥ 45분일 때만 돌립니다. 모자라면 S1이 정하는 대로 새 VM에서 H9r만 돌립니다(약 45분).
- CPU: 풀 준비(약 2GB, 1코어, 수 분)와 평가(약 2GB, 2코어, 약 40분)는 expq `cpu`.

## 4. 판정 지표

- **SK = 게이트 뒤 + Sinkhorn OOF BA** (주). v11 블렌드(DeBERTa만 바꿈) → 회사 게이트 → Sinkhorn(ρ 0.35, OOF 2,699행 전체) → argmax. V11 값 0.6446.
- 다른 지표는 h4_eval.py 정의: M0 DeBERTa 단독, M1 블렌드, M2 게이트 뒤, M3 게이트 뒤 + 점수 중심화 0.5.
- 차이 Δ: 같은 행의 짝지은 BA 차이. 구간과 P(Δ > 0)는 프롬프트 150개 단위 paired bootstrap 1,000회(rng seed 0, h4_eval.py `BOOT`와 같은 표본). fold 부호: fold별 BA 차이 > 0인 fold 수.
- **G2 test 경로**: v12-H5 `sim_h5.py`(= v12-H3 `sim_h3.py`)와 같은 방식. 군만 V11 / C0h5 / H9 / H9r. Δ̄ = P 6개(m18, m12, m9, m6, m3, mvar) 평균 Δ의 같은 가중 평균.
- **쌍 지표**: `analysis_v12/pair_table/pair_v10_v11.py`의 `pair_stats`(게이트 뒤 상호 오답 A→B + B→A, 두 recall, 쌍 AUC = A·B 정답 행에서 log p(A) − log p(B)로 줄 세운 AUC). **목표 3쌍** = gemini-3.7-flash · gemini-3.8-flash, glm-5.3 · glm-5.3-flash, gpt-5.5 · kimi-k3. 부 지표 2쌍 = claude-fable-5 · glm-5.3-flash, claude-fable-5 · glm-5.3.
- **건드리지 않은 13개 라벨 recall 변화**: 2.3절의 13개 라벨 각각의 게이트 뒤 recall(H9 − V11)의 단순 평균.

## 5. 평가 방법과 재현 점검

- `analysis_v12/H9_clean_pool_s1b/h9_eval.py`: v12-H5 `h5_eval.py`를 복사해 군을 V11 / C0h5 / H9 / H9r로 바꾸고, 13개 라벨 recall 평균과 목표 쌍 표를 넣습니다. `analysis_v12/H1_blend_w/h1lib.py`는 import만 합니다.
- `analysis_v12/H9_clean_pool_s1b/sim_h9.py`: v12-H5 `sim_h5.py`를 복사해 군만 바꿉니다.
- 다른 가설의 파일은 import·복사만 하고 고치지 않습니다.

| # | 점검 | 기대값 | 허용 |
|:-:|---|---|---|
| R1 | V11: M0 / M1 / M2 / SK | 0.5972 / 0.6342 / 0.6420 / 0.6446 | ±0.0005 |
| R2 | C0h5: M0 / M2 / SK | 0.6039 / 0.6431 / 0.6446 (v12-H5 `result.md`) | ±0.0005 |
| R3 | V11 8쌍 줄 = `pair_v10_v11.log` "v11 게이트 뒤" (합 418, 전체 오답 966) | 같음 | 정확히 |
| R4 | test 경로: V11의 (시나리오, seed)별 BA = `out/v12/H3/sim_runs.csv` BASE 줄 | 같음 | ≤ 1e-9 |
| D1 | 풀 매니페스트 = 2.3 표 (라벨별 행 수, 합계 233,002) | 같음 | 정확히. 다르면 멈춤 |
| D2 | 새 행 누수 필터·중복으로 뺀 수 | 0 | 기록만 |
| D3 | 데이터 점검(판정에 안 씀): 목표 3쌍의 이진 TF-IDF+LR train 전이 AUC, H4 풀 vs H9 풀 (S5 `audit_v12_public_and_filters.py`의 계산을 import·복사) | H9 ≥ H4 기대 | 기록만 |
| D4 | 학습 로그: 행 수 233,002, 가중치 최소 0.472 / 최대 3.618, 스텝 14,563, warmup 728, 배치 seed 43, fold 분할 커널과 같음, Stage 1b 0스텝 검증 1.1683 / 0.5572 (±0.003) | 같음 | 어긋나면 멈추고 S2에 알림 |

- selftest(실행 전, CPU): H9 = H9r = V11 OOF로 h9_eval·sim_h9 경로를 돌립니다. Δ(H9 − V11)가 정확히 0이어야 합니다.

## 6. 판정 기준 (실행 전 고정. 결과를 본 뒤 바꾸지 않음)

| # | 조건 | 기준 | 판정 |
|:-:|---|---|---|
| **C1 (주)** | Δ_SK(H9 − V11), P(Δ > 0), Δ > 0인 fold 수 | Δ ≥ **+0.0040**, P ≥ 0.90, ≥ 4/5 | 채택 조건 |
| C2 | Δ_SK(H9 − C0h5) | ≥ +0.0040 | 채택 조건 |
| C3 | Δ_SK(H9r − V11) | > 0 | 채택 조건 |
| C4 | G2 test 경로 P 6개 Δ̄(H9 − V11) | ≥ 0 | 채택 조건 |
| C5 | G2 test 경로 P 7개(+ imb) 시나리오 평균 Δ(H9 − V11)의 최솟값 | ≥ −0.0030 | 채택 조건 |
| C6 | 목표 3쌍 중 게이트 뒤 상호 오답이 V11보다 줄어든 쌍 수 | ≥ 2/3 | 채택 조건 |
| C7 | 건드리지 않은 13개 라벨 게이트 뒤 recall 평균 변화(H9 − V11) | ≥ −0.005 | 채택 조건 |

결론 규칙:
- **채택**: C1~C7 모두 참. → 8장 후보를 만듭니다.
- **기각**: Δ_SK(H9 − V11) ≤ 0, **또는** Δ_SK(H9 − C0h5) ≤ 0, **또는** C4의 Δ̄ < −0.0020.
- **보류**: 그 밖. 숫자와 함께 S1에 올립니다(S1이 다음을 정함).
- H9 학습(Stage 1b + Stage 2 fold 5개)이 끝나지 못하면(코드·환경 실패가 고쳐지지 않음) 판정하지 않고 `failed`로 보고합니다. H9r이 없으면 C3를 볼 수 없으므로 채택하지 않습니다(최대 보류).

## 7. 함께 보고할 것 (판정에 안 씀)

- 요약 표: V11 / C0h5 / H9 / H9r의 M0, M1, M2, SK, M3, nested. 차이 줄: H9 − V11, H9 − C0h5, H9r − V11, H9 − H9r, C0h5 − V11 (점 추정, 95% 구간, P, fold별 Δ).
- **DeBERTa 단독 BA(M0)** 변화와 라벨별 단독 recall. H4는 단독 +0.021이었습니다.
- G2 test 경로: 시나리오별 평균 Δ(H9 − V11, H9 − C0h5, H9r − V11), Δ̄의 bootstrap 구간.
- 8쌍 표(V11 → C0h5 → H9 → H9r): 게이트 뒤 상호 오답, A→B / B→A, 두 recall, 쌍 AUC. 목표 3쌍과 fable-5·GLM 두 쌍은 따로 강조. 8쌍 합과 전체 오답 수. 같은 표를 test 경로(m18)로도. 목표 3쌍의 DeBERTa 단독 쌍 AUC와 같은 프롬프트 짝 정확도(v12-H5 기전 점검과 같은 정의).
- 라벨별 게이트 뒤 recall(18개), 데이터를 바꾼 5개 라벨과 건드리지 않은 13개 라벨 평균을 따로.
- Stage 1b 곡선: 0스텝 / 30점 검증 손실·BA, 끝 값과 H4 끝 값의 차이, 학습 손실, fp16 overflow, 건너뛴 손실, 시간. Stage 2 fold별 BA(H9, H9r, V11 0.6019 / 0.5889 / 0.6056 / 0.5899 / 0.6000).
- D3 전이 AUC.

### 위험 (미리 적어 둠)

- 정제로 kimi-k3 고유 행이 1/3이 됩니다. 행마다 가중치가 약 3배라 같은 행을 강하게 외울 수 있습니다(추정). 라벨별 recall로 봅니다.
- 새 gemini 행(c0nn1e, colajia, markbarney)은 문체가 train과 다릅니다(colajia drift AUC 0.935, 하이픈 76.5%). F2 필터를 거쳤어도 3.7 쪽에 출처 표지를 배울 수 있습니다(추정).
- S5의 근거는 이진 TF-IDF+LR의 전이 AUC입니다. 18-way DeBERTa에서 같은 크기로 나타난다는 보장은 없습니다. 또 H4 이득(단독 +0.021)이 블렌드 뒤에는 게이트 뒤 +0.0037로 줄었습니다. 데이터 품질 이득도 블렌드 뒤에 많이 줄 수 있습니다(추정).
- Stage 1b 재실행 잡음은 재지 않습니다.
- 기대 크기(추정, 판정과 무관): DeBERTa 단독 −0.005 ~ +0.010, SK −0.004 ~ +0.005.

## 8. 채택되면: v12 후보 (커널 준비까지만)

1. 노트북 `name_that_llm_v12_H9.ipynb`(후보) = `name_that_llm_v11.ipynb`에서 **DeBERTa 가중치·OOF 파일만** v12-H9 것으로 바꿉니다(`ntl_deb_v12h9_full.pt`, `ntl_deb_v12h9_oof.npz`, `ntl_deb_base/`). 생성 도구 `analysis_v12/H9_clean_pool_s1b/make_v12_H9_kernel.py`(끝에 v11과 코드 셀 줄 단위 diff 출력). 다른 셀은 바꾸지 않습니다. 학습용 노트북은 `name_that_llm_v12_H9_train.ipynb`로 이름을 나눕니다.
2. 비공개 데이터셋 폴더 `out/v12/H9/kaggle_ds/`(`dataset-metadata.json` id 예 `blkbeansoymilk/ntl-deberta-v12h9`)와 커널 폴더 `analysis_v12/H9_clean_pool_s1b/kernel/`(`kernel-metadata.json` id `blkbeansoymilk/name-that-llm-v12-h9`, `"is_private": true`, 나머지는 v11 커널과 같게)를 만듭니다.
3. 로컬 점검: 커널 노트북이 읽을 OOF로 h9_eval의 H9 M2·SK와 같은 값이 나오는지(±0.0005).
4. **데이터셋 업로드, 커널 push·실행, 대회 제출은 하지 않습니다.** S2가 후보를 S1에 `worker_done`으로 올리고, S1이 정합니다.

## 9. 파일

- 설계(S2): `analysis_v12/H9_clean_pool_s1b/design.md`, S3 스펙 `spec_S3.md`.
- 코드·로그(S3): `analysis_v12/H9_clean_pool_s1b/` (`prep_pool_h9.py`, `make_v12_H9.py`, `colab/`, `smoke_cpu.py`, `h9_eval.py`, `sim_h9.py`, `logs/`, `result.md`). 학습 노트북 `name_that_llm_v12_H9_train.ipynb`(H4 노트북에서 만듦). 채택 뒤 후보 노트북 `name_that_llm_v12_H9.ipynb`.
- 산출물(git 제외): `out/v12/H9/`.

## 10. GPU 결정 (S1, 2026-11-30, 실행 전)

- S1이 **Colab T4 1대, 약 6.4시간**을 승인했습니다. v12-H8(최대 45분) 다음 순서로 S4에 요청하고 requests.md에 적습니다. Kaggle은 쓰지 않습니다.
- S1 조건:
  1. Stage 1b 30분 체크포인트와 이어 하기를 켭니다. VM이 끊기면 끝난 단계부터 다시 합니다. H9r은 마지막에 두고, 시간이 모자라면 뺄 수 있습니다. H9r이 빠지면 결과에 그 사실을 적고 최대 '보류'로 판정합니다(6장 규칙과 같음).
  2. V11 재실행 C0를 새로 돌리지 않고 기존 두 실현(V11, C0h5)을 잡음으로 쓰는 것, 문턱 +0.004를 받아들였습니다.
  3. 데이터 표(2장: 제거·추가 행 수, 233,002행)는 고정된 그대로 씁니다.
- 판정 기준(6장)은 바꾸지 않습니다.
