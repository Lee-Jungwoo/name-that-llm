# 실험 14-H5 S3 결과: 문장 창 MIL 분기 — P0에서 멈춤

작성: S3 "v14 실험 H5" (dispatch ctx_b02c906bb24f), 2026-12-03. 상위: S2 "실험 설계 v14-H5" (ctx_99410c8064a4).
숫자는 로그에서 그대로 옮겼습니다. **판정은 S2가 합니다.** P0 조건 하나 이상이 거짓이라 스펙대로 main(fold 1~4, 시드 1, h5_eval, sim_h5)은 돌리지 않았습니다.

## 1. 실행 기록

| 단계 | expq 작업 id | 시각 | 걸린 시간 | 최대 메모리 | 결과 |
|---|---|---|---|---|---|
| selftest (1회차) | v14_h5_selftest | 07:42:48 | 38초 | 1.40GB | 실패: pandas 3에서 `index.npz`의 id 열이 object 배열로 저장됨 → 고침 |
| selftest (2회차) | v14_h5_selftest_r2 | 07:44:19 ~ 07:49:50 | 5.5분 | 1.9GB (h5_mil selftest) | 통과 |
| P0 | v14_h5_p0 | 07:50:19 ~ 08:01:20 | 11분 0초 | 7.51GB (expq), fit 단계 VmRSS 7.5GB | done, P0 거짓 |

- P0 세부: prepare s0 5.5분(표본 0.2, 분할 0.1, 4뷰 맞춤 4.9, transform 0.2), 최대 RssAnon 6.2GB / VmRSS 6.3GB, 캐시 1.64GB. fit fold 0 5.3분, liblinear 반복 34, 학습 행 160,292, 학습 nnz 217,628,571, 최대 RssAnon 5.9GB / VmRSS 7.5GB. agg 2초, p0_eval 4초.
- 디스크 확인(P0 전 `df -h`): 남은 공간 29G.
- 로그: `logs/run_h5_selftest.log`, `logs/h5_mil_selftest.log`, `logs/{p0_eval,h5_eval,sim_h5}_selftest*.log`, `logs/run_h5_p0.log`, `logs/h5_mil_prepare_s0.log`, `logs/h5_mil_fit_s0.log`, `logs/h5_mil_agg_p0.log`, `logs/p0_eval.log`.

## 2. 재현 점검 (설계 6.3절)

| # | 결과 (로그 그대로) | 판정 |
|:-:|---|---|
| R1 | V11 4B 단독 0.6072(h5_eval selftest), M1 0.6342, M2 0.6420, SK 0.6446 | 맞음 |
| R2 | 시드 0 표본 88,107행이 `out/pool/cache_n5000` 표본과 같음 (라벨 전부 + 문체 40행, `check_aligned`) | 맞음 |
| R3 | w = 0: V11과 argmax 다른 지문 M2 0개, SK 0개 / test 경로 V11 (scen, seed) 302개 vs `out/v12/H3/sim_runs.csv` 최대 절대 차이 0 | 맞음 |
| R4 | D10: 0.5426 / 40 / (a) 2·4 / (b) −0.0004, NG10: 0.4796 / 35 / (a) 1·5 / (b) −0.0044 | 맞음 |
| R5 | train 창 4,435, 분포 1,319 / 1,060 / 285 / 34 / 1; 풀 시드 0 창 합 156,726 vs 근사 156,982 (상대 차이 0.0016) | 맞음 |
| R6 | 창 가중치 합 = 글 가중치 합 최대 상대 차이 7.40e-14; fold 0 fit 학습 창의 fold 0 글 0개, prompt_id 교집합 0개 | 맞음 |
| R7 | 작은 표본 fold 0 fit 두 번 decision 최대 절대 차이 0 (따로 부른 fit과도 0) | 맞음 |

- 그 밖 selftest: `stack_blocks`(빈 문체 블록) = scipy vstack float64 비트 단위 같음, 집계 식(z = ½ mean ℓ + ½ max ℓ, 창 1개면 z = ℓ) 직접 확인 맞음, 이어 하기(완료 fold 다시 부르면 건너뜀) 확인.
- 노트북 표본 셀은 `pool_oof.nb_cell`(v5 노트북 n-gram 셀, v14-H3 R0에서 v11 셀과 w_pool 블록·주석 말고 같음 확인)을 씁니다. fit 직전 `np.random.seed(42)`(LinearSVC random_state 기본값이 전역 난수에서 liblinear 시드를 뽑으므로, fold마다 같은 시작 상태).

## 3. P0 (설계 5.3절, fold 0 540행; τ·T_H5는 fold 0 행으로 맞춤)

| # | 조건 | 값 | 기준 | 결과 |
|:-:|---|---|---|---|
| P0-1 | H5 단독 fold 0 BA (z argmax) | 0.4741 | ≥ 0.45 | 참 |
| P0-2 | V11 SK 오답 200개 중 H5 단독 정답 | 35 | ≥ 40 | **거짓** |
| P0-3 | 1순위 불일치율 vs n-gram v8 | 0.1556 | ≥ 0.30 | **거짓** |
| P0-4 | fold 0 행만 w 0.1로 섞은 SK 고침 / 망침 | 3 / 6 (바뀐 14, fold 0 SK BA Δ −0.0056) | 고침 > 망침 | **거짓** |

**P0 거짓 (로그 마지막 줄 `P0 거짓`).**

### 함께 보고 (판정 안 함, fold 0)

| 분기 | T | 단독 BA | SK 오답 중 정답 | 불일치 vs n-gram v8 / v9 4B / DeBERTa H4 | 정답 log 확률 Spearman vs n-gram v8 / v9 4B / DeBERTa H4 | (a) 바뀐/고침/망침, Δ |
|---|---|---|---|---|---|---|
| H5 | 0.75 | 0.4741 | 35 | 0.1556 / 0.4944 / 0.5148 | 0.9534 / 0.6028 / 0.5449 | 14 / 3 / 6, −0.0056 |
| H5mean | 0.75 | 0.4759 | 38 | 0.1519 / 0.5000 / 0.5185 | 0.9627 / 0.6005 / 0.5471 | 11 / 2 / 4, −0.0037 |
| H5max | 0.75 | 0.4537 | 31 | 0.2093 / 0.5111 / 0.5352 | 0.9209 / 0.5895 / 0.5308 | 15 / 3 / 6, −0.0056 |

- 참고 fold 0 단독 BA: n-gram v8 0.4796, v9 4B 0.5870, DeBERTa H4 0.6019.
- 목표 4쌍 fold 0 단독 쌍 AUC (H5 vs n-gram v8): gemini-3.7·3.8 0.646 vs 0.604, glm-5.3·flash 0.567 vs 0.586, fable-5·glm-5.3-flash 0.599 vs 0.572, fable-5·glm-5.3 0.619 vs 0.659 (각 60행).
- 창 수로 나눔 (H5doc1): 창 1개 273행 H5 단독 BA 0.3993 (n-gram v8 0.4054), 고침 12, 불일치 vs n-gram v8 0.1355 | 창 2개 이상 267행 0.5498 (0.5463), 고침 23, 불일치 0.1760.
- 창 단위 OOF BA (fold 0 창 869개) 0.4218, τ 0.2, T_H5 0.75.
- 창 분할: 풀 시드 0 창 156,726개(글의 1.779배, 창 1개 0.446), 특성 493,699 (뷰별 250,000 / 150,000 / 54,182 / 39,517), 풀 nnz 212,282,617.

## 4. C1 ~ C6
main을 돌리지 않아 없습니다(P0 거짓). selftest(MIL 자리 = v9 4B 가짜 입력)의 C 숫자는 경로 점검용이라 옮기지 않습니다.

## 5. 디스크 삭제 후보 (재생성 가능, 삭제하지 않음)

| 경로 | 크기 | 비고 |
|---|---|---|
| `out/v14/H5/cache_s0/` | 1.7G | 창 행렬 캐시, `h5_mil.py prepare 0`(약 5.5분)으로 다시 만듦 |
| `out/v14/H5/selftest/` | 121M | selftest 작은 캐시·산출 |
| (작음) `out/v14/H5/win_dec_s0.npz`, `ntl_mil_v14h5_oof*.npz`, `input_1118/`(심볼릭 링크) | 약 3.5MB | P0 산출 |
