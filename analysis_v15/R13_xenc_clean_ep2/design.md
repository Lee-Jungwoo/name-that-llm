# 재는 일 v15-R13 설계: clean 교차 인코더 학습 2 epoch (seed 42)

작성: T1 "재는 일 v15-R13" (task_8c73c0ae29f2, 상위 S1 ctx_e33261833b1a), 2026-12-05 21시.
**결과 전에 커밋합니다.** 2 epoch 모델의 점수를 하나도 계산하지 않은 상태에서 적었고, 결과가 나온 뒤 바꾸지 않습니다.
가설이 아니라 **재는 일**입니다. 제출은 없습니다. 판정은 S1이 합니다.

## 1. 무엇을 왜 재는가

- X 슬롯(H22 쌍 교차 인코더)은 블렌드 요소 가운데 대리 test로 넘어가는 유일한 것입니다(대리 표본 B에서 점수가 더한 몫: R8 clean s42 +0.0037 P 1.000, R11 clean avg2 +0.0033 P 1.000). 크기를 키울 손잡이를 찾습니다.
- 짝 넓히기는 새 짝 777개(3.5%)뿐이라 띄우지 않았습니다(v15-H5). 남은 손잡이는 학습 예산입니다. H22·R8·R11은 1 epoch(1,328스텝)만 돌렸습니다(H9 E1과 맞추려고).
- **R8 곡선(`analysis_v15/R8_xenc_clean/logs/curve_clean.csv`, 검증 짝 1,203개 대칭화 정확도·손실)**: 0 → 0.6334 / 0.6435, 396 → 0.7648 / 0.4605, 924 → 0.7830 / 0.4396, 1188 → 0.7797 / 0.4390, 1328 → **0.7814 / 0.4385**. 마지막 1/4(스텝 996 ~ 1,328)에서 정확도는 오르지 않았고 손실은 0.001쯤 내렸습니다. R11(seed 142)도 924 → 0.7756 / 0.4393, 1328 → 0.7814 / 0.4349로 같은 모양입니다.
  이 평평함은 cosine 일정이 끝에서 lr을 0으로 내린 탓도 섞여 있어(추정) "더 학습해도 안 오른다"는 뜻으로 읽지 않습니다. 그래서 2 epoch를 직접 잽니다.

| 항목 | 값 |
|---|---|
| 바꾸는 요소 (하나) | 학습 **epoch 1 → 2** (cosine·warmup 일정을 전체 스텝 2,656에 맞춤: warmup 10% = 265스텝) |
| 그대로인 것 | 노트북 `name_that_llm_v14_H22.ipynb`, 시작 가중치, **R8과 같은 clean 짝 22,445개**(학습 21,242짝, 검증 1,203짝), **seed 42**(R8과 같음), lr 1e-5·머리 × 20, label smoothing 0.05, max_length 640, 마이크로 배치 4 × 누적 4, OOF 추론 순서쌍 14,344개, 대리 순서쌍 h41 448 + r7 920개 |
| epoch 2의 순서 | 짝·동전(순서 방향)은 epoch 1과 같고, 짝 순서만 `np.random.default_rng(42 + 1000)`의 permutation으로 다시 섞습니다. epoch 1의 순서는 R8과 같습니다(같은 seed, 같은 짝) |
| 비교 대상 | **R8 clean seed 42** (`out/v15/R8/clean/xenc_scores_clean.parquet`, 대리 `out/v15/R8/clean/r8_pxs_h41.parquet` + `out/v15/R8/px/r8_pxs_r7.parquet`). 같은 짝·같은 seed·1 epoch |
| 같은 실행 안의 비교 (보고만) | 1 epoch 끝(스텝 1,328) 가중치로 OOF·대리 순서쌍을 따로 추론해 저장합니다. 이 점수는 **lr 일정이 R8과 다릅니다**(1,328스텝에서 lr은 최고값의 약 반, cosine 중간). "1 epoch 대 2 epoch"를 같은 일정으로 잰 것이 아닙니다 |
| 제출 | 없음 |

## 2. 외부 가중치

| 칸 | 값 |
|---|---|
| 외부 가중치 | **없음.** 남이 학습한 가중치·어댑터·임베딩 없음 |
| 시작 가중치 | 우리 v11-H4 DeBERTa Stage 1b `out/v11/H4/ntl_deb_v11h4_stage1.pt`(md5 `7e8c71a25a23d3d0ec04957bab563d6c`). 베이스 `microsoft/deberta-v3-large`(공식 원본)를 우리 풀로 학습한 것. H22·R8·R11과 같은 파일 |
| VM에 올리는 것 | R11과 같음(위 가중치, config·토크나이저, 대회 파일, 짝 파일, R8의 대리 목록) + R8이 만든 학습 전 점수 `out/v15/R8/clean/h22_s1h_clean.npz`(md5 `34e1e28d…`, R11 것과 md5가 같음: 학습 전 점수는 seed와 무관) |

## 3. 코드

`analysis_v15/R11_xenc_clean_s142/`를 **복사**해 `analysis_v15/R13_xenc_clean_ep2/`에 둡니다. R8·R11 폴더와 `out/v15/R8/`·`out/v15/R11/`은 읽기만 합니다. 산출은 `out/v15/R13/`에만 씁니다.

| 파일 | R11 것과 다른 점 |
|---|---|
| `colab/make_deb_run.py` | `h22_seed` 42, `h22_epochs` 2, `h22_curve_points` 20(곡선 간격 132스텝, R8과 같은 격자), 꼬리표 `clean_ep2`, 가중치 `xenc_clean_ep2_seed42.pt`. `h22_train`을 epoch 고리로 고침(아래). 실행 사본 `out/v15/R13/run/clean_ep2.ipynb` |
| `colab/` 나머지 | 저장 위치 `out/v15/R13/`, 세션 이름 `ntl-v15r13`, 파일 이름, 1 epoch 산출과 이어 하기 파일 받기·올리기, `STOP_H` 기본 3.7 |
| `smoke_cpu.py`, `run_smoke.sh` | 2 epoch 실행 점검, epoch 경계 멈춤 → 이어 하기가 끊김 없는 실행과 같은 점수를 내는지 |
| `check_recv.py`, `run_eval.sh`, `r11_proxy_eval.py` | 결과가 온 뒤 R13 표로 맞춤(평가 식은 그대로) |

### `h22_train`의 바뀌는 곳 (그 밖의 학습 코드는 원문 그대로)

1. 마이크로 배치 고리를 `for ep in range(h22_epochs)`로 감쌉니다. ep 0은 원래 순서, ep ≥ 1은 위 permutation. 누적·clip·GradScaler·sched는 그대로이고 sched는 전체 2,656스텝 기준입니다(원 코드가 이미 `n_steps = h22_epochs × 스텝/epoch`로 셈).
2. epoch 1 끝(스텝 1,328)에서: 곡선 한 점 → **1 epoch 가중치** `xenc_clean_ep2e1_seed42.pt`(fp16, 학습 끝 가중치와 같은 저장 함수) → **이어 하기 파일** `xenc_clean_ep2resume_seed42.pt`(fp32 모델, AdamW·GradScaler·sched 상태, 스텝·손실 기록, torch RNG; 약 5.2GB) → 1 epoch 가중치를 읽어 OOF 순서쌍 14,344개·검증 짝·대리 순서쌍 추론(`xenc_scores_clean_ep2_e1.parquet`, `val_scores_clean_ep2_e1.parquet`, `r8_pxs_e1_<이름>.parquet`) → fp32 상태로 되돌려 epoch 2.
   fp16 가중치로 추론하는 것은 학습 끝 추론과 같은 방식입니다(원 코드가 저장된 fp16 가중치를 다시 읽어 추론).
3. **epoch 경계 시간 점검**: 남은 시간(NTL_STOP_AT까지) < epoch 1 학습 시간 × 1.05 + 1 epoch 추론 시간 + 10분이면 epoch 2를 시작하지 않고 멈춥니다("== H22 FAIL == epoch 경계 멈춤"). 1 epoch 산출과 이어 하기 파일은 남습니다.
4. 이어 하기: 작업 폴더에 이어 하기 파일이 있으면 그것을 읽고 epoch 2부터 시작합니다(곡선 파일은 지우지 않고 이어 씀).

## 4. 실행과 자원

| 항목 | 값 |
|---|---|
| 경로 | S4(`ctx_ea59e09f0ee3`) 요청 + `out/orchestration/requests.md`. 세션 `ntl-v15r13`. **R12(`ntl-v15r12`)가 끝난 뒤**(약 23:50, 추정). `pgv4-*`와 모르는 세션은 건드리지 않음 |
| VM 시간 (추정) | 준비 약 6 ~ 15분 + 읽기 1분 + 학습 전 점수 0분(R8 npz를 올림) + 학습 2 × (80 ~ 91분, R8 3.60 / R11 4.10초/스텝, 곡선 밀도 같음) + 1 epoch 추론·저장 약 10분 + 학습 끝 추론 약 9 ~ 10분 ≈ **3.1 ~ 3.6시간** |
| 멈춤 | `STOP_H` **3.7** (스펙 한도) |
| GPU 승인 (스펙) | **Colab T4, VM 1개, 3.7시간 안.** VM 하나에 안 들어가면 1 epoch 끝 이어 하기 파일을 서버로 받고 S1에 "결정 요청"(기본값: VM 2로 이어 하기, **합 4.5시간 안**). VM 2는 epoch 2 학습(약 80 ~ 91분) + 추론(약 10분) + 준비(이어 하기 파일 5.2GB 올리기 포함 약 30분, 추정) |
| VM이 epoch 2 중에 사라지면 | 이어 하기 파일이 서버에 받아져 있으면 위와 같은 VM 2 이어 하기(결정 요청, 기본값 이어 하기, 합 4.5시간 안). 없으면 멈추고 결정 요청(기본값: 1 epoch 산출로만 보고) |
| CPU | smoke 약 6분(1코어, 2GB 아래), 평가 약 6분 |
| 디스크 | 서버에 약 7GB 추가(이어 하기 5.2GB, 가중치 2 × 0.87GB). 남은 공간 29GB. 이어 하기 파일은 판정 입력이 나오면 지웁니다 |

중간 점검: 검증 짝 1,203개 대칭화 정확도·손실을 132스텝마다(+ 1,328스텝) 22번 로그에 남깁니다(쌍 분류기라 18라벨 단독 BA는 없음. R8과 같음).

## 5. 평가와 미리 적는 해석

평가 식은 `tools/eval/ntl_eval.py`(OOF)와 `tools/eval/proxy_boot.py` + 커널 셀 원문(`r8lib.py`, 대리)만 씁니다. 숫자는 도구 출력(소수 넷째 자리)을 그대로 옮깁니다. +0.007보다 작은 Δ에는 "잡음 안"이라고 적습니다.

### 5.1 ① OOF (2,699행) — 판정 입력

```bash
.venv/bin/python -I tools/eval/ntl_eval.py --xslot clean_ep2=out/v15/R13/clean/xenc_scores_clean_ep2.parquet
.venv/bin/python -I tools/eval/ntl_eval.py --xslot clean=out/v15/R8/clean/xenc_scores_clean.parquet          # R8 clean s42, 같은 도구 판으로 다시 (기록 +0.0082)
```

**차이_ep = (2 epoch X 슬롯 SK Δ) − (R8 clean s42 X 슬롯 SK Δ)**, 출력값끼리 뺍니다.

| 차이_ep | 적는 말 |
|---|---|
| ≥ +0.0030 | **"2 epoch가 OOF X 이득을 올림"** |
| \|차이_ep\| < 0.0030 | **"못 가림"** (시드 잡음 ±0.003, R11) |
| ≤ −0.0030 | **"2 epoch가 OOF X 이득을 낮춤"** |

- 함께 적는 값: 2 epoch의 SK Δ·95% 구간·P·고침·망침·f·작은 묶음 경로 Δ·규칙 적용 줄, 검증 짝 대칭화 정확도 곡선(1 epoch 끝 → 2 epoch 끝), 진짜 짝 정확도(`p0_eval.py`).
- 보고만: 같은 실행 1 epoch 끝 표(`xenc_scores_clean_ep2_e1.parquet`)의 SK Δ와 2 epoch − 1 epoch 끝 차이(일정이 다름을 함께 적음), clean s42 + ep2 평균 표, R11 clean s142 + ep2 평균 표.
- 2 epoch 단독으로 채택·묶음 판정을 하지 않습니다. X 슬롯을 무엇으로 쓸지는 S1이 정합니다.

### 5.2 ② 대리 표본 B 6,295행 — 판정 입력

R11 설계 5.3과 같은 정의·같은 경로·같은 bootstrap(`paired_group_boot`, 프롬프트 단위 paired, 2,000회, R7의 고친 프롬프트 키)입니다. T는 각 점수 표의 OOF 표로 고른 전체 OOF T(`h22lib.nested_T`가 돌려주는 값)입니다.

- 주 값: **(v15 + X[ep2]) − (v15 + X[R8 clean s42])** 의 ΔBA_path 짝 차이, 그 bootstrap P(차이 > 0의 비율).
  = (ep2가 더한 몫) − (s42가 더한 몫). 둘 다 (v15 + X[점수 0])을 빼면 같은 값입니다.

| P | 적는 말 |
|---|---|
| ≥ 0.90 | **"대리 몫을 키움"** |
| ≤ 0.10 | **"대리 몫을 줄임"** |
| 그 사이 | **"못 가림"** |

- 함께 적는 값: (v15 + X[ep2]) − (v15 + X[점수 0]) Δ·구간·P·고침·망침·f(R8 s42 +0.0037과 견줌), 겹친 212행을 뺀 값, 같은 실행 1 epoch 끝 표의 같은 몫(보고만).
- 재현 점검 V1 ~ V3(R8 설계 6.2)이 통과해야 값을 냅니다.

## 6. 점검

| 때 | 점검 |
|---|---|
| CPU smoke (작은 무작위 DeBERTa, 쌍마다 학습 짝 50개 → epoch마다 13스텝) | 실행 사본 diff(바뀐 줄이 3장 목록뿐), NTL_CFG(R8 대비 h22_epochs·h22_curve_points만 다름), T4·T4c·T7, 스텝 수 = 2 × epoch당 스텝, sched가 마지막 스텝에서 0, 1 epoch 산출 이름·행 수, 이어 하기: epoch 경계에서 멈춘 실행 + 이어 한 실행의 학습 끝 점수 = 끊김 없는 실행의 점수(CPU, 최대 차이 ≤ 1e-5), 곡선 파일이 이어짐, 학습 전 점수 npz를 넣으면 다시 계산하지 않음 |
| GPU 실행 중 | 노트북의 T1 ~ T7, T4c, 시간 멈춤(스텝 5 ~ 55가 7.5초/스텝 초과), epoch 경계 시간 점검 |
| 받은 뒤 | R11 `check_recv.py`(1a5a1fd의 T1 확인 포함) 사본: 산출 표 14,344행 키·id·needed·true_pair가 R8 표와 같음, `s_s1h` 최대 차이 0, times json(seed 42, epoch 2, 스텝 2,656), 끝 표시, Traceback 없음, 서버 md5 = VM md5. 1 epoch 표도 같은 점검. 평가 도구의 기준 재현 줄 |

## 7. 삭제 (보고 전)

| 지우는 것 | 남기는 것 |
|---|---|
| 이어 하기 파일 `out/v15/R13/weights/xenc_clean_ep2resume_seed42.pt`(약 5.2GB), smoke 산출물 `out/v15/R13/smoke/`, 작업 폴더 `out/v15/R13/work_*/`, fetcher 임시 폴더 | 최종 가중치 `xenc_clean_ep2_seed42.pt`, 1 epoch 가중치 `xenc_clean_ep2e1_seed42.pt`, 점수 표(OOF·대리, 1 epoch·2 epoch), 곡선, times json, 로그, 실행된 노트북, 평가 로그, result.md |

## 8. 결과 칸

(비어 있음. 결과는 `result.md`에 적습니다.)
