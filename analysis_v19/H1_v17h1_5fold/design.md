# v19-H1 설계: v19 커널의 V17H1 test 평균을 fold 0·1·2 → fold 0~4로 (학습 없음)

T1 "실험 v19-H1" (task_e717ba6196b0, dispatch ctx_c9b14d0dd3cb). 스펙 `out/orchestration/spec_T1_v19_H1.md`, 카드 `analysis_v19/hypotheses_v19.md` v19-H1 줄.

## 1. 가설 한 줄
v19 커널(`blkbeansoymilk/ntl-v17-h1-k3-s`, ref 59534928, LB 0.659)은 V17H1(14B 앞 27층 둘째 epoch)의 test 로짓을 fold 0·1·2 세 모델로만 평균합니다. 다섯 fold를 모두 평균하면 test 예측 분산이 줄어 LB가 +0.001~+0.005 오른다고 봅니다(추정).

## 2. 바꾸는 요소 하나
- V17H1 test 평균 fold 수: 3 → 5. 커널 설정 `r22_h17_folds` 한 줄만 바꿉니다.
- 그대로 두는 것: 가중 H9 0.3 / V17H1 0.7, 게이트 입력 mix, clean3 X 슬롯, H9 fold 5개, 온도·X T, `h3s_budget_h` 8.0, fp16 일치 기준 0.98, 시간 규칙(k = min(들어가는 fold 수, 상한)).
- 고친 줄(diff 원문, `logs/kernel_diff.txt`):

```diff
--- analysis_v17/H1_14b_ep2/kernel/kernel_k3_s/ntl-v17-h1-k3-s.py
+++ analysis_v19/H1_v17h1_5fold/kernel/kernel_s/ntl-v19-h1-s.py
@@ -169,7 +169,7 @@
     h17_rest_h=0.25,             # v17-H1: V17H1 추론 뒤 남은 구간 여유 (H11의 h14_rest_h와 같음)
     h17_min_folds=1,
     r22_h14_folds=3,             # v17-H1 R22(결과 전 고정, S8 반성 9회): 12B 이상은 fold 3 (0·1·2), 7~8B(H9)는 fold 5 — 판독기 수를 fold 수보다 먼저 지킴
-    r22_h17_folds=3,
+    r22_h17_folds=5,             # v19-H1: V17H1 fold 0~4 다섯 개 (커널 시간 안이면 R22 fold 3 안 씀, design.md)
     r22_next_fixed_s=300.0,      # 뒤 14B 판독기 몫의 고정 부분(...)
```

- 이 값을 읽는 곳은 커널 3044행(`_k = min(_kfit, CFG["r22_h17_folds"])`)과 3049행(숨은 test 예상 `rerun_est_h_r22`)뿐입니다(grep). `h14_run`은 False라 `r22_h14_folds`(H11)는 쓰이지 않습니다.
- kernel-metadata.json은 id·title·code_file만 `ntl-v19-h1-s`로 바꿨습니다. `docker_image` 키 없음, `is_private: true`, `machine_shape: NvidiaTeslaT4`(k3 실행에서 T4 두 장).

## 3. 외부 가중치·소스 점검 (kernel-metadata.json을 직접 열어 확인)
- 외부 가중치: **없음**.
- `dataset_sources` 8개 모두 우리 계정 `blkbeansoymilk/` 비공개 데이터셋: ntl-open-pool-20261118, ntl-lora-weights-v9-fullpool, ntl-deberta-v11h4, ntl-v15-h3k-weights, ntl-v15-h3s-xenc, ntl-v15-h9-weights, ntl-v15-h11-weights, ntl-v17-h1-weights (모두 우리가 학습·만든 것).
- `model_sources` 3개 모두 공식 `qwen-lm/qwen-3/Transformers/{4b,8b,14b}-base/1`(Qwen 공식 베이스 사전학습 모델).
- `kernel_sources` 빈 목록, `competition_sources` name-that-llm.

## 4. V17H1 fold 3·4 LoRA (데이터셋 확인)
- `blkbeansoymilk/ntl-v17-h1-weights` 현재 판에 fold 0~4 다섯 개와 OOF가 모두 있습니다(12-08 19:2x `kaggle datasets files` 다시 확인, 각 59,982,427바이트). 올린 작업: `analysis_v17/H1_14b_ep2/kernel/upload_v17h1_ds.sh`(fold 0~4 점검 후 하드 링크로 올림), 로그 `logs/upload_v17_ds_v2.log`.
- md5(`out/v17/H1/v17ds_md5.txt`, 올리기 전 로컬): fold3 `21c28250499eb31178b4ea7b6cb46825`, fold4 `1d85183275bf988acf3e87b2be7f5d23` (fold0~2는 k3 커널 로그의 md5와 같음: 9c5057ce…, 02cd9ac4…, 0a641673…). 커널이 읽을 때 찍는 md5를 result.md에서 이 값과 대조합니다.
- 새 판 올리기 필요 없음.

## 5. 시간 (숨은 test, 9h 한도)
### 5.1 k3 숨은 test 실측
- 제출 2026-12-08 08:06:23 UTC = **17:06 KST**(`kaggle competitions submissions`, ref 59534928).
- 18:47 감사(`out/orchestration/audit/orch_audit_20261208-1847.md`)에 아직 PENDING, S1이 19:22에 LB 0.659 확인.
- → k3(V17H1 fold 3) 채점 재실행 **약 1.68 ~ 2.27시간**(두 시각 사이, 확인 간격이 있어 범위로 적음).
- k3 커널 자체 예상(커밋 실행 로그 `analysis_v17/H1_14b_ep2/kernel/logs/k3_kernel.log`): V17H1 검증 0.3109초/행(fp16-split, 두 장이 한 단위), fold 5개 예상 4,000행 1.727h / 6,000행 2.591h → **fold 하나 0.345h(4,000행) / 0.518h(6,000행)**, 어댑터 읽기 0.1초.

### 5.2 5 fold일 때
| 숨은 test | k3 실측 범위 + fold 2개 | 
|---|---|
| 4,000행 가정 | 1.68~2.27 + 0.69 = **2.37 ~ 2.96시간** |
| 6,000행 가정 | 1.68~2.27 + 1.04 = **2.72 ~ 3.31시간** |

- 가장 큰 값 3.31h < 커널 안 예산 `h3s_budget_h` 8.0h < Kaggle 9h. **넘치지 않으므로 R22(커널 시간이 넘칠 때만 ≥12B fold 3)를 쓰지 않고 5 fold**로 갑니다. 결정 요청 없음.
- 커널 안 안전장치는 그대로: 시간 규칙 k = min(남은 시간에 들어가는 fold 수, 5), 그리고 fold마다 "경과 + 평균 > 예산 − 0.25h"면 남은 fold 건너뜀(끝낸 fold만 평균).

### 5.3 이 카드가 쓰는 GPU·CPU
- Kaggle T4×2 커밋 실행 1번: 공개 test 3행이라 k3 실측 36.7분 + V17H1 fold 2개 × 3행(몇 초) ≈ **약 40분**. expq 2번(smoke 1 + 커밋 1)까지 승인됨.
- smoke: 커널 코드는 k3와 한 줄만 다르고, Kaggle 스크립트 커널은 push가 곧 실행이라 **따로 Kaggle smoke를 돌리지 않고 커밋 실행 한 번이 smoke 점검(fp16 일치·출력 모양·OOF 점검)을 겸합니다**. 로컬 smoke = py_compile 통과·diff 한 줄 확인(1분 안, 직접). 커밋 실행이 점검을 못 넘으면 두 번째 실행 몫(승인 2번째)을 원인 고친 판에 씁니다.
- CPU: 결과 정리뿐(수 분).

## 6. 같은 예산 비교 대상·주 입력 비교 기준 (R18)
- 비교 기준 = **판정 시점의 v19 기준 구성**: H9 0.3 / V17H1 0.7(fold 0·1·2) + clean3 X, 게이트 mix, 커널 `ntl-v17-h1-k3-s` v1, OOF SK 0.690186(nested 0.6880), **LB 0.659**.
- OOF는 fold마다 한 판(각 행은 자기 fold 모델 하나로만 예측)이라 test fold 수와 무관합니다 → **OOF·SK Δ는 정의상 0**, `ntl_eval.py` SK로는 잴 수 없습니다(spec_v19 "판정": OOF가 기준과 같은 가설은 "제출" 규칙으로 판정). 판정은 LB 띠로 S1이 합니다.

## 7. 판정 기준 (결과 전 고정)
### 7.1 커밋 실행 점검 = "제출 준비 끝" 조건 (모두 참이어야 함)
1. 로그에 `== H3S DONE ==`, `FAIL ==`·Traceback 없음, `submission.parquet` 있음(공개 test 3행, 열 모양 k3과 같음).
2. `[V17]` fp16 검증 1순위 일치 ≥ 0.98, 0으로 바꾼 행 0, 은닉 NaN·inf 0 (k3: 0.9944).
3. `[V17]` 시간 규칙 줄 `fold 수 k = 5` 이고 `끝낸 fold [0, 1, 2, 3, 4], 건너뜀 0개, 뺌 []`.
4. 커널이 찍는 V17H1 fold 3·4 md5 = 4절 값.
5. 커널 안 OOF 점검 `sk 0.690186 (기대 0.690186)`, 차이 최대 ≤ 0.0005(허용값, k3 0.000371) — fold 수로 바뀌지 않아야 맞음.
6. 숨은 test 예상 줄(`rerun_est_h_r22`)의 6,000행 값 + n-gram·DeBERTa·X 약 0.8h < 8.0h.
- 하나라도 거짓이면 제출 준비로 올리지 않고 원인과 함께 S1에 보고(기각 아님, 커널 문제).

### 7.2 LB 띠 (S1이 `analysis_v15/lb_calibration.md` "제출 전 띠: v19-H1"에 결과 전에 적음, 그대로 옮김)
- LB 1회 차이 SD 0.0054(추정, v17-H1 mde 값 재사용).
- **> 0.659 → v20 출발점(R3)**, **≥ 0.670(+2 SD) 확실한 개선**, **≤ 0.648(−2 SD) 멈춤 신호**(fold 3·4 LoRA·fp16 일치 다시 봄), 0.649~0.659는 잡음 안(fold 수 결정 안 함, 기록만).
- spec 판정 틀 숫자(SK Δ ≥ +0.007 채택 후보 등)는 OOF Δ가 0이라 해당 없음.

## 8. 삭제 (판정 뒤)
- 이 카드가 만드는 smoke 산출물은 로컬 `__pycache__`뿐(만들자마자 지움). Kaggle 커널 출력 `out/v19/H1/kernel_out/`은 커널 출력이라 남김(spec_v19 삭제 절). 재개용 체크포인트·캐시 없음.

## 9. 순서
1. 이 design.md 커밋(결과 로그보다 먼저) → 2. expq `kaggle_kernel` 커밋 실행(`req/commit.json`, QUEUED 30분 넘으면 탐침 → 지우기 → 새 슬러그) → 3. 7.1 점검 → result.md·EXPERIMENTS.md 커밋 → 4. S1에 status "제출 준비 끝"(커널 ref·판 번호·숨은 test 예상) → 5. worker_done(자기 dispatch).
