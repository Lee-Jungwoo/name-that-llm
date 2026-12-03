# 실험 14-H48 설계: LoRA v9 Stage 1을 풀에서 1 epoch 더 (공개 계단 레시피 중 안 해 본 가장 큰 요소)

작성: S2 "실험 설계 v14-H48" (dispatch ctx_efb703df0b5a), 2026-12-03. 상위: S1 "가설 제안" (ctx_e33261833b1a). 출처: v14-H39 p00.md 5장(AC 14·25·36).
**실행 전에 쓴 문서입니다. 3장의 학습 설정, 5장의 P0, 6장의 판정 기준은 결과를 본 뒤 바꾸지 않습니다.**

## 1. 가설과 바꾸는 요소

- P0-0(`p00.md`)에서 세 공개 계단의 학습 레시피를 우리 v9 LoRA와 요소별로 비교했습니다.
  - 'Teach More, Keep the Signature'(+0.033)는 학습 레시피가 아니었습니다. 공개 가중치 앙상블에 동결 특징 판독기 10%를 더한 것이라 옮길 것이 없습니다.
  - 공개 노트북에 **따로 잰 Δ가 있고 우리가 LoRA에서 안 해 본 요소는 하나**입니다. dhruvtibarewal(nlm-v27 계열)이 적은 "Two stage-1 epochs beat one by +1.1 on the 8B; three were worse"입니다.
- **가설**: v9 LoRA Stage 1은 풀 230,950행을 1 epoch만 봤고 끝까지 손실이 내려가고 있었습니다(실험 9 약한 점 4). **같은 풀을 1 epoch 더 학습**하면 LoRA 단독 BA가 오르고, 블렌드 몫 0.6을 거쳐 게이트 + Sinkhorn(SK) OOF와 G2 test 경로가 오릅니다. 같은 처방(Stage 1b)은 DeBERTa에서 단독 +0.021을 냈고(v11-H4), v11이 됐습니다.
- **바꾸는 요소 하나**: v9 Stage 1 가중치 → **Stage 1b(같은 v9 풀 전체, 새 섞기 순서, 1 epoch)** → Stage 2. Stage 2(2 epoch, lr 5e-5), n-gram v8, DeBERTa H4, 블렌드 0.6/0.2/0.2, 회사 게이트, G2 γ(n_c), Sinkhorn은 v11 그대로입니다.
- 다시 학습하는 것은 우리 코드와 우리 데이터뿐입니다. 공개 가중치·어댑터는 쓰지 않습니다(사용자 12-03 결정).

### 1.1 두 epoch를 "이어 학습"으로 하는 이유

- 처음부터 2 epoch(cosine 한 번)는 T4 약 27시간이고, 같은 조건 대조도 처음부터 다시 해야 합니다(하루 넘음).
- 이어 학습은 v9 Stage 1 가중치에서 1 epoch만 더 하므로 약 13.3시간입니다. 대조 C0는 Stage 2만 다시 돌리면 됩니다(같은 v9 Stage 1). **축소판 없이 풀 전체로** 잽니다.
- lr 최고값은 v9 Stage 1(2e-4)의 절반인 **1e-4**입니다. cosine 2 epoch 일정에서 둘째 epoch는 최고값의 절반에서 시작해 0으로 내려가므로, 그 구간을 흉내 낸 값입니다. v11-H4(DeBERTa)와 v14-H12(LoRA)의 Stage 1b도 절반을 썼습니다.

### 1.2 위험 (미리 적음)

- v14-H12는 v9 Stage 1에서 이어 27% 표본(63k, 새 행 23%)을 1 epoch 학습했고, LoRA 단독이 V11보다 **−0.0081**, SK +0.0022였습니다. 같은 행 대조 C0가 없어서 이어 학습 자체의 몫인지 새 행의 몫인지 모릅니다. 이어 학습이 단독을 깎을 수 있습니다.
- 공개 Δ(+0.011)는 8B, 120k 풀, 처음부터 2 epoch에서 잰 값입니다. 우리 풀은 2배 크고(이미 1 epoch에 더 많은 스텝), 백본은 4B입니다. 이득이 더 작을 수 있습니다(추정).
- LoRA Stage 2 시드 잡음이 큽니다. fold 0 단독 BA는 시드만 바꿔도 0.0166, fold 0 SK는 0.011 움직였습니다(v14-H14 2장). 5-fold SK는 −0.0015 / −0.0044(v12-H4 S43·S44). 그래서 **같은 시드끼리 짝지어 두 시드**로 잽니다.
- 기대 크기(추정, 판정과 무관): LoRA 단독 −0.008 ~ +0.011, SK −0.002 ~ +0.006.

## 2. P0-0 요약

`p00.md` 4장 표 참고. 고른 요소는 2번(Stage 1 epoch 1 → 2)입니다.
- 이미 함: 풀 크기(v9).
- 해 봄: 백본 8B·다른 계열(v12-H6, H25, H6, H46 진행), 같은 프롬프트 묶음 손실(H14·v12-H5·H26, S1이 닫음), Stage 2 풀 섞기(H20).
- 다른 가설 몫: 풀 정제(H49 대기, H12), fold 평균 test 추론(H41 진행).
- 다음 후보(안 함): LoRA를 MLP(gate·up·down)에도, 층 수 18 → 24. 둘 다 Stage 1을 처음부터 해야 합니다.

## 3. 학습 설정

### 3.1 Stage 1b

| 항목 | 값 |
|---|---|
| 시작 가중치 | v9 Stage 1 `ntl_lora_v9_stage1.pt` (md5 `8dc7e64718c355674cf5af37126e1fa7`, Kaggle 데이터셋 `blkbeansoymilk/ntl-lora-weights-v9-fullpool`, 읽기만) |
| 데이터 | **v9 Stage 1과 같은 풀**: Open Pool 11/18 판(`ntl_open_pool.parquet`, md5 `10d1c13b5a9f9a8c3c2cf64a1d4508b8`, 비공개 데이터셋 `ntl-open-pool-20261118` 또는 같은 md5 사본), 노트북 필터 + `lora_drop_train_prompt_ids` → **230,950행**. 새 행·정제 없음 |
| 손실 가중치 | v9와 같은 라벨 균형 가중치(`lora_pool_balance`, 0.545 ~ 3.623, 평균 1) |
| 섞기 순서 | `make_batches(seed = CFG["seed"] + 1)` = 43 (v9 Stage 1 epoch 0은 42. v9 코드의 "epoch 1"과 같은 규칙). `torch.manual_seed(1042)`, `torch.cuda.manual_seed_all(1042)` (H12와 같음) |
| 일정 | 1 epoch, **28,869스텝**(실효 배치 8 = 4 × 누적 2), 새 AdamW·새 GradScaler, lr 최고 **1e-4**(헤드 ×5), warmup 5%(1,443스텝) + cosine 0까지 |
| 그대로 | Qwen3-4B-Base 앞 18층, LoRA r16/α32/dropout 0.05 (q·k·v·o), 깊이 [2, 4, 6, 9, 12, 15, 18], echo, max_len 384, label smoothing 0.05, fp16 + GradScaler, gradient clip 1.0 |
| 체크포인트 | 10분마다(가중치, AdamW, 스케줄러, GradScaler, 위치). 세션이 끊기면 이어 함(v9 코드 그대로) |
| 기록 | 200스텝마다 학습 손실 이동 평균(v9 곡선과 같은 식), 스텝 시간. 끝난 뒤 **Stage 1b만 fold 0 BA**(Stage 2 전) |

### 3.2 Stage 2와 군

| 군 | LoRA | 단계 | 역할 |
|---|---|---|---|
| **V11** | v9 (`analysis_v10/oof_v10.npz` `lora_logits`, Colab seed 42) | 있음, 읽기만 | 기준 (LB와 같은 구성) |
| **C0_s** (s = 42, 43) | v9 Stage 1 → Stage 2 seed s | P0: fold 0. P1: C0_42 fold 1~4 | 같은 조건 대조 (같은 커널 코드·같은 플랫폼) |
| (참고) **S43** | v12-H4 `out/v12/H4/s43/` 5-fold OOF (Kaggle, 같은 Stage 2 코드) | 있음, 읽기만 | P1에서 C0_43 자리 |
| **H48_s** (s = 42, 43) | v9 Stage 1 → **Stage 1b** → Stage 2 seed s | P0: fold 0. P1: fold 1~4 + H48_42 full | **판정군** |

- Stage 2는 v12-H4 노트북 그대로입니다: 2 epoch, lr 5e-5, fold `analysis_v4/oof_v4.npz`(StratifiedGroupKFold, fold당 540스텝), full 676스텝, `lora_stage2_seed` = s.
- H48의 fold·full 모델은 모두 **같은 Stage 1b 가중치**에서 시작합니다(시작 상태 해시를 출력).

### 3.3 노트북

- `name_that_llm_v14_H48.ipynb`(저장소 루트) = **`name_that_llm_v14_H12.ipynb`**(v12-H4 노트북 + Stage 1b)에 새 키를 더한 것. 생성 도구 `analysis_v14/H48_recipe/make_v14_H48.py`가 H12 노트북과의 코드 셀 diff를 출력합니다.
  - `lora_stage1b_mode`: `None`(= H12 동작) | `"v9pool"`(이번). `"v9pool"`이면 Stage 1b 데이터를 v9 Stage 1과 **같은 함수**로 만들고(풀 전체 + 라벨 균형 가중치), `make_batches`의 epoch 번호를 1로 씁니다.
  - `lora_stage1b_lr = 1e-4`, `lora_stage1b_budget_h`(세션마다), 체크포인트 경로, `NTL_STOP_AT`.
  - `lora_stage1b_mode = None` 그리고 `lora_stage1b_file = None`이면 v12-H4와 같은 동작(C0)입니다.

## 4. 지표

모두 `analysis_v12/H1_blend_w/h1lib.py`를 import해서 씁니다(고치지 않음).

- **LoRA 단독 BA**: 18라벨 argmax BA.
- **SK**: V11 블렌드(lora 0.6 / deb H4 0.2 / ng v8 0.2)에서 LoRA 로짓만 군의 로짓으로 바꾸고, 군마다 Blend를 새로 만들어(T_lora·회사별 특화 LR 다시 계산) → 게이트 → Sinkhorn(ρ 0.35, 10회, damping 0.5) → argmax.
  - P0(fold 0만): fold 0 행의 LoRA 로짓만 바꾸고 다른 fold는 V11 그대로입니다(v14-H14 `p0_eval.py`와 같은 정의). fold 0 540행에서 BA를 잽니다.
  - P1(5-fold): 모든 행을 바꿉니다(v14-H12 `h12_eval.py`와 같은 정의).
- **고침 / 망침**: 비교군은 틀리고 이 군은 맞힌 수 / 반대.
- **P(Δ > 0)**: 프롬프트 150개 단위 paired bootstrap 1,000회(rng seed 0, h4_eval.py BOOT와 같은 표본).
- **G2 test 경로**: `analysis_v14/H12_lora_s1b_clean/sim_h12.py`와 같은 식(시나리오 17개, G2 γ(n_c), 지문 200개 이상이면 Sinkhorn). Δ̄ = P 6개 시나리오 평균 Δ의 평균, P7 최솟값 = P 7개(+ imb) 시나리오 평균 Δ 중 최솟값.
- **목표 4쌍 쌍 안 정확도**(보고): fable·glm-5.3, fable·glm-5.3-flash, glm-5.3·flash, gemini-3.7·3.8. 정답이 A 또는 B인 행에서 z[A] > z[B]가 정답 쪽인 비율.

## 5. P0 (GPU, fold 0, 두 시드. 문턱은 결과 뒤 안 바꿈)

모든 Δ는 같은 시드끼리 **H48_s − C0_s**입니다. "두 시드 평균" = (Δ_42 + Δ_43) / 2.

| # | 지표 | 기준 |
|:-:|---|---|
| P0-a | LoRA 단독 fold 0 BA Δ, 두 시드 평균 | **> 0** |
| P0-b | fold 0 SK BA Δ, 두 시드 평균 | **> 0** |
| P0-c | fold 0 SK (고침 − 망침), 두 시드 합 | **> 0** |
| **P0** | P0-a 그리고 P0-b 그리고 P0-c | 거짓이면 P1 없이 **기각** |

함께 보고(조건 아님): Stage 1b만 fold 0 BA(v9 Stage 1만 0.5611과 비교), Stage 1b 끝 손실(v9 끝 1.342와 비교), 단독 BA H48_s − V11, G2 경로 Δ(fold 0 행만 바꾼 식, H48_s − C0_s와 H48_s − V11), 목표 4쌍 쌍 안 정확도, 고침/망침 표.

## 6. 판정 기준 (P1, 5-fold. 실행 전 고정)

문턱 **+0.0044** = max(공통 기준 +0.004, 알려진 LoRA Stage 2 SK 잡음 0.0044(v12-H4 S44)). v14-H12와 같은 규칙입니다.

| # | 조건 | 기준 |
|:-:|---|---|
| **C1 (주)** | Δ_SK(H48_42 − C0_42), P(Δ > 0), Δ > 0인 fold 수 | Δ ≥ **+0.0044**, P ≥ **0.90**, ≥ **4/5** |
| C2 | Δ_SK(H48_43 − S43) (시드 반복) | **> 0** |
| C3 | G2 test 경로 Δ̄(H48_42 − V11) | **> 0** |
| C4 | G2 test 경로 P7 최솟값(H48_42 − V11) | **≥ −0.0030** |
| C5 | Δ_SK(H48_42 − V11) | **> 0** |

결론 규칙:
- **채택(LB 후보)**: P0와 C1 ~ C5 모두 참. → 7장 후보를 만들고 S1에 `worker_done`으로 올립니다(제출은 S1이 정함).
- **기각**: P0 거짓, **또는** Δ_SK(H48_42 − C0_42) ≤ 0, **또는** C3의 Δ̄ < −0.0020.
- **보류**: 그 밖. 숫자와 함께 S1에 올립니다.
- H48 Stage 1b가 끝나지 못하면 판정하지 않고 `failed`로 보고합니다.
- 꼭 보고(조건 아님): LoRA 단독 5-fold BA Δ(H48_42 − C0_42, 공개 +0.011과 비교), Δ_SK(C0_42 − V11)(플랫폼·재실행 몫), G2 경로 Δ̄(H48_42 − C0_42), T 8쌍 상호 오답(SK), 18라벨 SK recall Δ.

## 7. LB 후보 (채택일 때만)

- H48_42 full 모델(Stage 1b → Stage 2 full 676스텝, seed 42)과 test 로짓을 P1 커널에서 함께 만듭니다.
- 제출 노트북: v11 노트북(`name_that_llm_v11.ipynb`)에서 LoRA 가중치만 H48 full로 바꾼 사본 `name_that_llm_v14_H48_sub.ipynb`(OOF 블렌드·게이트는 H48 OOF로 다시 맞춤). 제출 여부·시점은 S1이 정합니다.

## 8. 실행 계획·비용 (Kaggle T4 우선, expq `kaggle_kernel`)

v9 실측: Stage 1 스텝당 1.56 ~ 1.77초, Stage 2 fold당 16.0 ~ 16.2분(Kaggle 15.6 ~ 15.8분), full 19.4분.

| 단계 | 내용 | GPU 시간 (추정) |
|---|---|---|
| P0 세션 1 | 준비 0.3h + Stage 1b 0 → 약 11h 지점(체크포인트 저장, `NTL_STOP_AT` = 시작 + 11.3h) | 약 11.3h |
| P0 세션 2 | 체크포인트에서 Stage 1b 끝까지(약 1.5 ~ 3h) + Stage 1b만 fold 0 BA + H48_42·H48_43 fold 0 + C0_42·C0_43 fold 0 | 약 3 ~ 4.5h |
| **P0 합계** | | **약 15h (12.5 ~ 15.8h)** |
| P1 (P0 통과 + S1 승인 뒤) | H48_42 fold 1~4 + full + test, H48_43 fold 1~4, C0_42 fold 1~4 (Stage 1b 가중치는 P0 산출) | 약 3.8h (T4 두 장 동시면 약 2h) |

- T4 두 장이면 C0 fold 0 학습을 둘째 GPU에서 세션 1과 동시에 돌려도 됩니다(같은 코드, `CUDA_VISIBLE_DEVICES=1`). 그렇게 하면 세션 2가 약 0.55h 줄어듭니다. S3가 정하고 기록합니다.
- 세션 사이 체크포인트(LoRA + AdamW + 스케줄러, 약 80MB 추정)는 비공개 데이터셋으로 올려 세션 2에 붙입니다.
- Colab(S4)으로 바꿀 때는 VM 2개(각 7.3h)로 나눕니다. 두 군은 **같은 플랫폼**에서 돌립니다(C0도 같은 플랫폼).
- 디스크: 산출물은 1GB 아래입니다(추정). 서버 남은 공간 25GB.
- **S1 GPU 결정(2026-12-03, 결과 전, msg_41207d68fe0e)**: Kaggle 15h는 주간 한도(H39·H41과 공유) 때문에 승인 안 됨. **Colab T4(S4)로 승인**, VM 2개(각 8h 안) 체크포인트 이어 하기 + fold 0 H48·C0 두 시드씩, 합계 약 16h 안. Colab GPU 세션은 한 번에 하나라 C0도 같은 VM에서 차례로 돌립니다. 판정 기준은 그대로입니다.

## 9. 학습 점검 (어긋나면 S3가 멈추고 S2에 알림)

| # | 점검 | 기대 |
|:-:|---|---|
| T1 | fold 분할 = `analysis_v4/oof_v4.npz` fold, fold 0 = 540행 | 같음 |
| T2 | v9 Stage 1 md5, 불러온 뒤 Stage 1만 fold 0 BA | `8dc7e647…` / 0.5611 ± 0.003 |
| T3 | Stage 1b 행 230,950, 라벨별 수 = 실험 9(`out/v9/v9_run1.log`), 가중치 범위 0.545 ~ 3.623, 스텝 28,869, warmup 1,443, 첫 배치 순서 해시 ≠ seed 42 순서, 건너뛴 손실 0회 | 같음 |
| T4 | 이어 하기: 이어 한 직후 손실이 끊기기 전 이동 평균과 연속(차이 ≤ 0.02) | 같음 |
| T5 | Stage 2 fold 0 540스텝, full 676스텝, 건너뜀 0회 | 같음 |
| T6 | 재현: C0_42·C0_43 fold 0 로짓이 v14-H14 C0_42·C0_43(`out/v14/H14/p0/`, Kaggle, 같은 코드)와 같은지. 단독 BA 차이 | ≤ 0.005 (넘으면 기록하고 계속) |
| T7 | 시작 상태 해시: H48 fold·full은 모두 같은 Stage 1b 해시, C0는 v9 Stage 1 해시 | 같음 / 다름 |
| T8 | 속도: Stage 1b 처음 200스텝 평균 s/스텝 | ≤ 2.0 (넘으면 멈추고 보고, 시간 다시 계산) |
| T9 | OOF 파일의 `fold`, `y`, `ids` = `analysis_v10/oof_v10.npz` | 같음 |

## 10. 산출물

- `out/v14/H48/`: `pull/`(P0-0 원문), `p0/`(군별 fold 0 로짓·특징 npz, Stage 1b 곡선, info json), `p1/`(군별 5-fold OOF npz, H48_42 full·test), 평가 json·로그.
- 코드 `analysis_v14/H48_recipe/`: `make_v14_H48.py`, `p0_eval.py`(v14-H14 `p0_eval.py` 복사·수정), `h48_eval.py`·`sim_h48.py`(v14-H12 `h12_eval.py`·`sim_h12.py` 복사·수정), `kernel_p0/`, `kernel_p1/`, `logs/`, `result.md`.

## 11. v15 워크플로우 개정 적용 (2026-12-04, S1 msg_e27eb9c66b1f, P0 결과 전)

`out/orchestration/spec_v15.md` "v15 이어 받기"에 따라, 이 가설은 **위 5·6장의 판정 기준과 S2 + S3 구조 그대로** 끝냅니다. 아래만 지금부터 바뀝니다.

1. **보고**: 모든 Δ에 고침·망침 수와 f(바뀐 예측 비율)를 함께 적습니다. |Δ| < +0.007이면 "잡음 안"이라고 적습니다.
2. **"보류" → "묶음 후보"**: 6장 결론 규칙의 "보류"가 나오면 "묶음 후보"로 적고, 이 가설만 따로 다시 돌리지 않습니다(시드 반복 없음).
3. **LB 후보(7장 대체)**: 제출은 v15 판(`CFG["lora_test"] = "folds"`, 커널 `blkbeansoymilk/name-that-llm-v14-h41` v1에서 시작)으로 합니다.
   - test 로짓 = H48_42 fold 0 ~ 4 모델의 test 로짓 평균입니다(fold 0은 P0 실행분, fold 1 ~ 4는 P1). **H48_42 full 모델은 만들지 않습니다**(P1 약 0.3h 줄어듦).
   - 제출 전에 `tools/workflow/mde.py --fix <고침> --broke <망침>`(C5, H48_42 − V11의 SK 고침·망침)으로 예상 SD를 계산하고, 해석 띠 **"채택 = 기준 LB 평균 대비 Δ ≥ +2 SD, 그 안은 차이 없음"**을 이 파일에 적어 **제출 전에 커밋**합니다. 제출 여부는 S1이 정합니다.
4. **평가 대조**: P1 OOF로 `tools/eval/ntl_eval.py --cand H48_42=<npz> --mode replace --slot lora`도 돌려 h48_eval의 C5와 같은지 확인하고, 작은 묶음 경로(m3·m2·m1 평균) Δ를 **보고만** 합니다(판정은 6장 C3·C4 그대로).
5. **보고 방식**: `ask`를 쓰지 않습니다. S3 → S2, S2 → S1 모두 `send --type status`이고, 결정이 필요하면 제목 "결정 요청: …", 본문 첫 줄에 **답이 없을 때의 기본값**을 적습니다. P1 GPU(승인 범위 밖)의 기본값은 "돌리지 않고 기다림"입니다.
6. **삭제**: 판정이 끝나면 S3가 재개용 체크포인트(`*_ckpt*.pt`, VM에서 받은 이어 하기 파일), smoke·selftest 산출물(`out/v14/H48/smoke/`)을 승인 없이 지우고 result.md "삭제함"에 경로·크기를 적습니다. 최종 가중치(fold), OOF·로짓 npz, 로그, 학습 곡선은 남깁니다. 그 파일을 읽는 작업이 없는지 먼저 봅니다.
7. **Colab 순서(12-03 23:27, S1)**: H51 → H50이 먼저이고, H48 P0는 그 뒤에 체크포인트(Stage 1b 4,574 / 28,869스텝, md5 `c28a1bba…`, 이동 평균 손실 1.2750)에서 이어 합니다. VM 1 사용 2.2h. 남은 P0 GPU 약 11.7h(추정), 승인 범위(약 16h) 안입니다.
