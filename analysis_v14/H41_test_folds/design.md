# 실험 설계 v14-H41: test 추론 방식 바꾸기 (LoRA 전체 학습 모델 → fold 5개 평균)

S2 "실험 설계 v14-H41" (dispatch ctx_e4fd081fabde), 2026-12-03. 상위 S1 ctx_e33261833b1a.
출처: v12 대기 5번(`out/orchestration/hypotheses_v12.md` 30행), 리포트 §7 nlm-v27 'Fold-averaged'.

## 1. 가설

v11은 LoRA test 로짓을 train 전체로 Stage 2를 한 번 더 학습한 모델 1개(`full`)에서 가져옵니다. 온도·블렌드·게이트·G2·Sinkhorn은 fold 모델 OOF에 맞춘 값입니다. full 모델은 fold 모델과 학습량(676 vs 540스텝)과 학습 환경(아래 2장)이 달라 test 로짓 분포가 OOF와 어긋날 수 있습니다. fold 5개 평균으로 바꾸면 OOF를 만든 바로 그 모델들로 test를 예측하므로 보정이 맞고, 5개 앙상블 효과도 얻습니다. 이것이 LB를 올린다는 가설입니다.

- 바꾸는 요소 하나: **LoRA 분기 test 로짓 출처** (`CFG["lora_test"]` `"full"` → `"folds"`).
- 그대로: n-gram, DeBERTa H4, 블렌드 0.6/0.2/0.2, 온도, 회사 게이트, G2 γ(n_c), Sinkhorn ρ 0.35. OOF는 한 자리도 바뀌지 않습니다.

## 2. P0-0 조사 결과 (비용 0, 이 설계에서 끝냄)

근거: `name_that_llm_v11.ipynb` 셀 8(CFG)·16(n-gram)·19(LoRA)·21(DeBERTa), 커널 로그 `out/v11/final_kernel_out/name-that-llm-v11.log`.

| 분기 | v11 test 로짓 출처 | 근거 (로그·코드) | fold 모델 | H41에서 |
|---|---|---|---|---|
| n-gram (v8, 0.2) | train 전체 + 풀 표본으로 다시 맞춘 SVC 1개 | `ng_test = svc_scores(fit_svc(np.arange(len(train)), ngram_w), ...)` | fold SVC는 OOF용으로만 맞추고 버림. 옵션 없음 | 그대로 |
| LoRA v9 (0.6) | **full** (`ntl_lora_v9_full.pt`) | `lora_test="full"`, 로그 "저장된 전체 학습 가중치를 사용합니다", "테스트 로짓: train 전체로 학습한 모델 1개" | **있음**: `ntl_lora_v9_fold{0..4}.pt`가 커널 입력 `ntl-lora-weights-v9-fullpool`과 서버 `out/v9/`에 있음. v11 커널은 이미 이 5개로 OOF와 fold 평균 test 로짓을 계산한 뒤(`cv_from_saved`) full 로짓으로 덮어씀 | **folds로 바꿈** |
| DeBERTa H4 (0.2) | **full** (`ntl_deb_v11h4_full.pt`) | `deb_test="full"`, 로그 "테스트 로짓: train 전체로 학습한 모델 1개" | **없음** (`deb_save_folds=False`, OOF는 `ntl_deb_v11h4_oof.npz`로만 있음). 만들려면 Stage 2 재학습 | 그대로 (LoRA만 바꾸는 판) |

full과 fold 모델의 차이 (LoRA v9, `EXPERIMENTS.md` v9 절·`out/v9/v9.log`):

| 항목 | fold 모델 5개 | full 모델 |
|---|---|---|
| Stage 2 데이터 | train의 80% (약 2,160행) | train 전체 2,699행 |
| 스텝 | fold당 540 (2 epoch) | 676 (2 epoch) |
| 조기 종료·검증 | 없음 (고정 2 epoch) | 없음 |
| 학습 환경 | Colab T4, torch 2.14.1 / transformers 5.22.1 | **Kaggle T4**, torch 2.11 (`ntl-v9-lora-full-train` v1). EXPERIMENTS "약한 점 2: 학습 환경이 섞였습니다… 확인하지는 않았습니다" |
| 온도·블렌드·게이트를 맞춘 대상 | 이 모델들의 OOF | 맞춘 적 없음 |

앞선 근거:
- **같은 비교를 v4에서 한 번 했습니다** (EXPERIMENTS "실험 4"): v4 folds LB 0.543, v4 full 0.545 (차이 0.002, "우열을 가리기 어렵습니다"). 그 뒤로 full을 썼습니다. 그때는 게이트·DeBERTa·풀 전체 Stage 1이 없었고, fold와 full의 학습 환경이 같았습니다.
- v12 S1은 같은 기제(Stage 2 변형 평균)인 v12-H4 시드 평균이 +0.0007이었다는 이유로 LB 잡음 아래로 보았습니다(추정).
- 사전 기대(추정): |ΔLB| < 0.005로 기각 쪽이 유력합니다. 그래도 하는 이유: 비용이 작고(커널 1회, 학습 없음), 환경 차이라는 v4 때 없던 이유가 있고, v12 대기 5번을 닫습니다.

## 3. 이 가설의 지표가 OOF로 안 되는 이유

test 로짓 출처는 OOF에 들어가지 않습니다. 그래서 게이트 + Sinkhorn OOF와 G2 test 경로(Δ̄, P7)는 **구성상 v11과 똑같습니다**(Δ = 0). v14 규칙 'G2 test 경로 Δ̄ > 0, P7 ≥ −0.003일 때만 LB'는 적용할 수 없습니다. S1이 이 스펙으로 제출 1회를 승인했습니다. 대신 아래 P0-b(대리 test)로 "LB가 정보를 줄 만큼 예측이 바뀌는지"와 "뚜렷이 나빠지지 않는지"를 제출 전에 봅니다.

## 4. P0 (로컬 근사) — 왜 커널 출력으로 하는가

- 서버에 Qwen3-4B 가중치가 없습니다. CPU에서 18층(약 1.7B, fp32 약 8.5GB) 모델 6개로 수천 행을 돌리면 몇 시간짜리 무거운 작업(expq 단독)이 됩니다(추정).
- train 행의 full 모델 로짓은 학습에 쓴 행이라(in-sample) OOF와 비교할 수 없습니다.
- 그래서 **P1 커널의 커밋 실행(공개 test 3행)** 에서 대리 test 행의 분기별 로짓을 함께 저장하고(T4로 약 5분 추가, 추정), 분석과 판정은 서버 CPU에서 합니다. 제출은 그 뒤입니다. 커널 1회·제출 1회 예산 그대로입니다.

### 4.1 대리 test 집합 (P0-b 입력, S3가 CPU로 만듦)

v9 LoRA Stage 1·Stage 2, DeBERTa H4, n-gram 어느 것도 본 적 없는 라벨 있는 행입니다.

- 후보: `data/aug_pairs/open_pool_20261130/ntl_open_pool.parquet`(갱신 풀 245,586행) 중 고정 풀 `data/open-pool/ntl_open_pool.parquet`(231,036행, v9·v10 Stage 1과 n-gram 표본의 출처)에 없는 행, 그리고 `data/aug_pairs/ystsuji_pool_union/ntl_stage1_pool_union.parquet` 중 `pool_origin`이 `nlm_pool_v5` 또는 `claude_code_gen`인 행.
- 제외: 정규화한 본문(소문자, 공백 하나로)의 sha1이 고정 풀 또는 train에 있는 행; `prompt_group`/`prompt_canon`이 train 프롬프트와 같거나 `flag_train_prompt_regen`·`flag_near_train_prompt`가 참인 행; `source`가 `openai_codex_stage1_gap_fill_*`인 행(v14-H11에서 대회 분포와 다름); 단어 수가 train 범위(36~274) 밖인 행; 18라벨 밖.
- 추출: 라벨당 최대 150행, 난수 `zlib.crc32(b"h41_proxy")`. 같은 프롬프트 행은 함께 뽑히도록 프롬프트 단위로 섞어 고릅니다(G2 묶음과 bootstrap 단위).
- 기록: 라벨별 행 수, 출처별 행 수, 프롬프트 수, 프롬프트당 행 수 분포. 50행 이상 라벨이 12개 미만이면 그대로 적고 BA는 있는 라벨만으로 냅니다.
- 이 집합은 대회 test와 분포가 다릅니다(풀 출처 중심). 절대 점수가 아니라 **두 판의 차이**만 봅니다.

### 4.2 커널에 더하는 저장 (submission에는 영향 없음)

- 공개 test 행: LoRA full 로짓과 fold 5개 각각의 로짓을 모두 `h41_test_logits.npz`(키 `lora_full`, `lora_folds`[5, N, 18], `ids`)에 저장. 제출에는 `lora_folds.mean(0)`을 씁니다.
- 대리 행 (커밋 실행에서만: `KAGGLE_IS_COMPETITION_RERUN`이 없고 `len(test) < CFG["sinkhorn_min_rows"]`일 때): n-gram full SVC 점수, LoRA full + fold 5개, DeBERTa full 로짓을 `h41_proxy_logits.npz`(키 `ng`, `lora_full`, `lora_folds`, `deb`, `ids`)로 저장. 모델이 메모리에 있을 때(각 분기 셀 안) 계산합니다. 대리 부분은 `try/except`로 감싸 실패해도 제출 경로는 그대로 가고, 실패하면 로그에 `H41 PROXY FAILED`와 예외를 찍습니다.
- 채점 재실행(숨은 test)에서는 대리 계산을 하지 않습니다. v11도 fold 5개 test 로짓과 full 로짓을 모두 계산했으므로 채점 시간은 v11과 거의 같습니다(full 추론 1회만큼 차이, 추정).

### 4.3 P0-b 분석 (서버 CPU, 커널 출력으로)

v11 test 경로를 노트북 셀 코드 그대로(`exec`, H29 `check_cell.py` 방식) 대리 행에 돌립니다. 온도는 커널 로그 값(n-gram 0.2, LoRA 1, DeBERTa 1), 게이트 특화 분류기는 train OOF 전체로 다시 맞춤(노트북과 같음), G2는 대리 본문의 `topic_clusters`, Sinkhorn은 대리 행 ≥ 200이면 적용(노트북과 같음). 두 판:

- **V11**: LoRA = `lora_full`
- **H41**: LoRA = `lora_folds.mean(0)`

| 지표 | 정의 | 쓰임 |
|---|---|---|
| D_path | 전체 test 경로(블렌드 → 게이트 → G2 → Sinkhorn) 1순위가 두 판에서 다른 대리 행 비율 | **정보 문턱** |
| D_lora | LoRA 단독 1순위가 다른 비율 | 참고 |
| ΔBA_path | 대리 BA(있는 라벨의 recall 평균) H41 − V11, 프롬프트 단위 paired bootstrap 2,000회, 구간 95%, P(Δ > 0) | **해 문턱**, 참고 |
| 보정 | LoRA 단독: 평균 엔트로피, 평균 최대 확률, NLL(T=1); fold 모델 하나 / fold 평균 / full을 OOF(각 fold 모델의 자기 검증 행)와 비교 | 가설의 기제(보정 어긋남)가 있는지 서술 |
| 라벨 비율 | 경로 끝 예측 라벨 수 최소·최대, 균등 대비 KL | 서술 |
| 3행 | 공개 test 3행의 1순위 변화 수 | 서술 |

## 5. P1 커널과 제출

- 노트북 `name_that_llm_v14_H41.ipynb` = `name_that_llm_v11.ipynb`(고치지 않음) + 머리말 한 줄 + `lora_test="folds"` + 4.2 저장. 그 밖은 글자 그대로. 생성 스크립트가 v11과의 코드 줄 단위 비교를 출력합니다.
- 비공개 커널 `blkbeansoymilk/name-that-llm-v14-h41`, 메타데이터는 `analysis_v11/v11_final/kernel/kernel-metadata.json` 바탕(id·title·code_file만 바꿈, `"is_private": true`, 입력 데이터셋에 대리 행 데이터셋 하나 추가).
- 대리 행은 비공개 Kaggle 데이터셋 `blkbeansoymilk/ntl-h41-proxy`(parquet, 수 MB)로 올립니다.
- 시간 추정: v11 커밋 실행 32.0분 + 대리 추론(LoRA 6 × 약 2,700행, OOF 속도 약 16ms/행 → 약 4~5분, DeBERTa·n-gram 1~2분) ≈ **40분** (추정). 채점 재실행은 v11과 비슷. 9시간 한도에 충분히 들어갑니다. expq `timeout_h` 8 (Kaggle GPU 대기 포함).

## 6. 판정 기준 (실험 전 고정)

### 6.1 제출 전 점검 (커널 출력으로, 하나라도 틀리면 제출하지 않고 S2에 escalation)

| 점검 | 기준 |
|---|---|
| R1 | 커널 로그 OOF가 v11 커널 로그와 같음: n-gram 0.5016, LoRA 0.6072, DeBERTa 0.5972, 블렌드 0.6342, 게이트 0.6427, Sinkhorn ρ 0.35 0.6446 |
| R2 | 로그에 "테스트 로짓: fold 모델 5개 평균", 저장한 LoRA test = `lora_folds.mean(0)` (최대 차이 ≤ 1e-5) |
| R3 | 3행 `lora_full`과 v11 커널 저장 test 로짓(`out/v11/final_kernel_out/ntl_lora_v9_oof.npz` 키 `test`)의 최대 절대 차이 ≤ 0.05 (fp16 비결정성, 값 기록) |
| R4 | 노트북 코드 차이가 머리말·`lora_test`·4.2 저장뿐 |
| R5 | `submission.parquet` 3행, 형식 맞음 |

### 6.2 제출 문턱 (P0-b)

1. 대리 계산이 실패했거나 대리 행 < 1,000 → S2가 S1에 ask(사실과 v4 선례를 붙여) 후 결정.
2. **정보 문턱**: D_path < 1.0% → "LB 정보가 적음"으로 S2가 S1에 ask. S1이 내라고 하면 냄.
3. **해 문턱**: ΔBA_path ≤ −0.010 이고 P(Δ > 0) ≤ 0.05 → 제출하지 않음. 판정 **기각(대리 test에서 뚜렷이 나쁨)**.
4. 그 밖 → 제출 1회 (S1 승인 받음, `"s1_decision": true`).

### 6.3 LB 판정 (Public LB, 소수 셋째 자리)

| Public LB | 판정 |
|---|---|
| ≥ 0.615 (v11 0.610 + 0.005) | **채택 후보** — v15 기준 후보로 S1이 결정 |
| ≤ 0.614 | **기각** |

- 공개 LB 잡음이 큽니다. v14-H29는 G2 경로 Δ̄ +0.0038(P 1.000)이 LB 0.606(−0.004)으로 나왔습니다. v13-H1은 SK +0.0033이 LB 0.605였습니다. v4 folds/full 차이는 0.002였습니다. 그래서 0.611~0.614도 "이득 근거 없음"으로 기각합니다. 0.605 이하라도 "full이 낫다"는 결론은 내지 않고 "잡음 범위 또는 나쁨"으로만 적습니다.
- P0-b 숫자(D_path, ΔBA_path)는 판정에 쓰지 않고 함께 적습니다. 결과를 본 뒤 기준을 바꾸지 않습니다.

## 7. 비용·산출물

- CPU: 대리 집합 만들기(parquet 두 개 읽기, 1GB 넘으면 expq `cpu`), P0-b 분석(가벼움).
- Kaggle: GPU 커널 1회(약 40분, 추정) + 제출 1회. Kaggle GPU를 쓰는 H39와 expq가 순서를 맞춥니다.
- 코드 `analysis_v14/H41_test_folds/`, 노트북 `name_that_llm_v14_H41.ipynb`, 산출물 `out/v14/H41/` (`proxy/`, `kernel_out/`, `p0b/`).
- 디스크: 수십 MB. 삭제 후보는 result.md에 적습니다.

## 8. 하지 않는 것

- DeBERTa fold 평균: fold 가중치가 없어 Stage 2 재학습(GPU)이 필요합니다. 요소 둘이 되므로 이 가설에서 뺍니다. LB가 채택 후보면 다음 가설 후보로 S1에 적습니다.
- n-gram fold SVC 평균: 같은 이유(요소 하나)로 뺍니다.
- 온도 다시 맞추기: fold 평균 로짓의 온도를 OOF로 맞출 수 없습니다(평균 모델의 OOF가 없음). v11 온도 그대로.
