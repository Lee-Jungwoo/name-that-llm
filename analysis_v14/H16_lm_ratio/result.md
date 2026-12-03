# 실험 14-H16 결과 (S3 "v14 실험 H16", 판정은 S2)

작성: S3 (task task_df777a2dcb46, dispatch ctx_0f89a8148d6b), 2026-12-03. 설계 `design.md`. 숫자는 로그에서 그대로 옮겼습니다. 판정은 쓰지 않습니다.

## 1. 요약

- 진행: data(R7) → smoke(CPU) → 평가 selftest → **P0 커널(Kaggle GPU)** → `p0_eval`.
- **P0 판정 입력**: P0-1과 P0-2가 **둘 다 거짓**입니다(`logs/p0_eval.log` 끝 줄 `P0 거짓`).
- design 5.1절·7장에 따라 **본 1(kernel_m1)·본 2(kernel_m2)는 돌리지 않았습니다.** 그래서 C1 ~ C6 입력값과 G2 test 경로는 없습니다.

| # | 조건 | 값 | 기준 | 결과 |
|:-:|---|---|---|---|
| P0-1 | gem S 215행에서 섞은 d′ 쌍 안 정확도 | **0.6419 (138/215)** | ≥ 0.6765 (146행) | 거짓 |
| P0-2 | gem P 300행에서 z̃ 단독 쌍 AUC | **0.5813** | ≥ 0.6913 | 거짓 |

참고: V11은 0.6465 / 0.6913, C4 섞은 쌍 안 정확도는 0.6698입니다. fold 0만 보면 P0-1 0.5778, P0-2 0.5456입니다.

## 2. P0 함께 보고 (design 5.3절, `logs/p0_eval.log`)

| 항목 | H16 (E2 OOF, seed 0) | H16e1 (E1, train 안 봄) |
|---|---|---|
| fold별 b_k | -0.2025 / -0.211 / -0.0612 / -0.1535 / -0.2154 | -0.1762 / -0.1628 / -0.16 / -0.1521 / -0.1753 |
| fold별 T_k | 15 / 15 / 15 / 10 / 15 | 15 / 15 / 30 / 20 / 30 |
| 섞은 d′ 쌍 안 정확도 (S 215) | 0.6419 (138) | 0.6372 (137) |
| z̃ 단독 쌍 AUC (P 300) | 0.5813 (보정 전 z 0.5837) | 0.5464 (보정 전 z 0.5527) |
| z̃ 단독 쌍 안 정확도 (S) | 0.5488 | 0.5256 |
| 섞은 쌍 AUC (P) | 0.6921 | 0.6875 |
| 쌍 안 오답 겹침 vs V11 G | **0.4211 (32/76)** | 0.4474 (34/76) |
| 쌍 안 오답 겹침 vs v9 4B | 0.4304 (34/79) | 0.4684 (37/79) |
| Spearman(z̃, G_a − G_b) / (z̃, n-gram) / (z̃, v4), P 300행 | 0.1669 / 0.1464 / 0.1521 | 0.1531 / 0.1264 / 0.0976 |
| gem만 재분배: 게이트 뒤 / SK BA | 0.6416 / 0.6438 | 0.6413 / 0.6438 |
| S에서 SK 고침 / 망침 | 8 / 10 | 6 / 8 |

- 비교 기준: V11 게이트 뒤 0.6420 / SK 0.6446, C4 gem만 SK 0.6457.
- 다른 후보의 오답 겹침(design 2.2절 표): v4 0.7632, n-gram 0.6974, v9 0.8158, DeBERTa 0.5789.
- T_k는 격자 끝(50)에 걸리지 않았습니다. 최대값은 30(H16e1)입니다.

fold별 값 (H16, E2):

| fold | S 행 | V11 쌍 안 정확도 | 섞은 d′ 쌍 안 정확도 | z̃ 쌍 AUC |
|---|---|---|---|---|
| 0 | 45 | 0.5556 | 0.5778 | 0.5456 |
| 1 | 42 | 0.7619 | 0.7381 | 0.5722 |
| 2 | 42 | 0.6905 | 0.6667 | 0.6678 |
| 3 | 41 | 0.5854 | 0.5366 | 0.5233 |
| 4 | 45 | 0.6444 | 0.6889 | 0.6333 |

LM 정보:

- train 지문의 평균 s_e2(nats/토큰), 3.7 LM / 3.8 LM / z 평균:
  - 정답 gemini-3.7-flash: -2.8903 / -2.8932 / 0.293
  - 정답 gemini-3.8-flash: -3.0128 / -3.0065 / -0.630
  - 다른 라벨: z 평균 -2.586 ~ +0.651. 전체 표는 로그 3장에 있습니다.
- n_x(글 토큰 수): 평균 146.8, 백분위 5/25/50/75/95 = 59 / 85 / 130 / 198 / 283. 511에서 잘린 train 지문 0개, 잘린 E1 행 0/7,148.
- E1 손실: 3.7은 3.0708에서 마지막 10% 2.6719로, 3.8은 3.3094에서 2.7939로 내려갔습니다.
- E1 곡선(1/10/25/50/75/100% 지점):
  - 3.7: 3.1744 / 2.6800 / 2.6459 / 2.6932 / 2.7530 / 2.6261
  - 3.8: 3.2744 / 2.9633 / 2.7446 / 2.7589 / 2.6923 / 2.7385
- GradScaler 건너뜀: 3.7 0, 3.8 1 (0.0022). 첫 갱신 LoRA B grad norm: 1.176 / 1.227.
- E2 fold: 학습 120행, 30스텝, 약 35 ~ 41초. 학습 행 중 fold k 지문은 0개입니다.

## 3. 재현 점검

| # | 결과 | 근거 |
|:-:|---|---|
| R1 | 맞음: 0.6072 / 0.6342 / 0.6420 / 0.6446 | p0_eval.log, h16_eval_selftest.log |
| R2 | 맞음: β = 0일 때 G′ − G 4.4e-16, argmax 차이 0 | 같음 |
| R3 | 맞음: 일부 시나리오(m18·m6·imb, R 2) 5표본, 최대 차이 0 | sim_h16_selftest.log (selftest만, 본 sim은 안 함) |
| R4 | 맞음: C4 0.6457 / 0.6468, gem 0.6698, gem만 SK 0.6457, C4b 0.6475 | h16_eval_selftest.log, p0_eval.log(gem) |
| R5 | 맞음: 4쌍 A/S/P, V11 정확도·AUC가 2.2절 표와 같음 | h16_eval_selftest.log, p0_eval.log(gem) |
| R6 | 맞음: nested 누수 없음 | 같음 |
| R7 | 맞음 (23/23): F 39,761행 표가 H13과 같음, gem U md5, G 7,148 × 2 · F 11,022 × 3 (seed 0·1), train 중복 0, colajia 0, E2 fold 누수 0 | build_data.log |
| R8 | 맞음: config qwen3 28층 / 2048 / 6144 / 16·8 × 128 / 151936, LoRA 17,432,576, 잘린 지문 0, 첫 B grad norm > 0, npz ids·y·fold 같음, 값 유한 | kernel_p0_stdout.log, p0_eval.log |
| selftest | 맞음: v4 로짓 / 100 가짜 점수로 만든 H16이 C4b와 같음 (G′ 차이 6.7e-16, SK argmax 같음). CPU smoke 24/24 | h16_eval_selftest.log, smoke_cpu.log |

## 4. 실행 기록

| 작업 id | 종류 | 시작 → 끝 | 시간 | 메모리 | 메모 |
|---|---|---|---|---|---|
| v14_h16_data | cpu | 08:35:26 → 08:36:03 | 37초 | RSS 0.74 GB | build_data는 끝(R7 23/23)남. 데이터셋 create·업로드도 됨. 그 뒤 상태 확인 줄에서 `pipefail` 때문에 종료 코드 1로 expq failed. 직접 `datasets files`로 5개 파일을 확인했고, 공개 검색에는 안 보입니다(비공개). 스크립트는 고침 |
| v14_h16_smoke | cpu | 08:42:27 → 09:05:50 | 23분 23초 | RSS 1.34 GB | 점검 24/24 |
| v14_h16_selftest | cpu | 09:06:00 → 09:07:50 | 1분 49초 | RSS 0.46 GB | R1 ~ R6, selftest 맞음 |
| v14_h16_k_p0 | kaggle_kernel | 09:06:32 → 09:47:14 | 40분 41초 (커널 안 0.59h) | GPU 최대 allocated 11.01 / 10.56 GiB | `blkbeansoymilk/ntl-v14h16-p0` **버전 1**, **Tesla T4 × 2** (라벨 하나씩), torch 2.11.0+cu130, transformers 5.20.2 |
| v14_h16_p0eval | cpu | 09:47:45 → 09:47:48 | 3초 | RSS 0.19 GB | P0 거짓 |

- 탐침(gemini-3.7 E1, s/스텝):
  - 16×1, 8×2는 checkpointing을 끄면 OOM이었습니다.
  - 4×4 끔: 2.494 (11.79 GiB). 2×8 끔: 2.470 (9.12 GiB). 두 값이 5% 안이라 규칙대로 큰 마이크로 배치를 골랐습니다.
  - 선택: **4×4, checkpointing 끔**.
- 예상 시간 0.66h, 실제 0.59h. Kaggle GPU 사용은 이 커널 하나로 약 0.6시간 × GPU 2개입니다.

## 5. 디스크 삭제 후보 (지우지 않음)

| 경로 | 크기 | 내용 |
|---|---|---|
| `out/v14/H16/k_p0/adapters/` | 약 135 MB (70 MB × 2) | G E1 어댑터 (seed 0) |
| `out/v14/H16/smoke/` | 58 MB | CPU smoke 임시 (작은 모델, 가짜 입력) |
| `out/v14/H16/data/` | 65 MB | f_rows.parquet, kds/ 학습 행 (Kaggle 데이터셋 `ntl-v14h16-data`에도 있음) |
| `out/v14/H16/selftest/` | 1.7 MB | 가짜 점수 selftest |
| Kaggle 비공개 데이터셋 `blkbeansoymilk/ntl-v14h16-data` | 40 MB | 학습 행 |
| Kaggle 비공개 커널 `blkbeansoymilk/ntl-v14h16-p0` 출력 | 약 140 MB | 위 k_p0와 같음 |

## 6. 파일

- 코드:
  - `build_data.py`, `h16_train.py`(커널 모듈), `make_v14_H16.py` → `name_that_llm_v14_H16.ipynb`, `kernel_p0/`, `kernel_m1/`, `kernel_m2/`
  - `smoke_cpu.py`, `h16lib.py`, `p0_eval.py`, `h16_eval.py`, `sim_h16.py`, `run_h16.sh`
- 로그 (`logs/`):
  - `build_data.log`, `run_data.log`
  - `make_v14_H16.log`, `smoke_cpu.log`, `run_smoke.log`
  - `h16_eval_selftest.log`, `p0_eval_selftest.log`, `sim_h16_selftest.log`, `run_selftest.log`
  - `kernel_p0_stdout.log`(커널 출력 원문), `p0_eval.log`, `run_p0.log`
- 산출물 (git 제외): `out/v14/H16/` (`p0.json`, `k_p0/`)
