# 실험 14-H2 결과: 문자 수준 인코더 CANINE-C (P0)

작성: S3 "v14 실험 H2" (dispatch ctx_728497a7251c), 2026-12-02. 숫자는 로그에서 그대로 옮겼습니다. **판정은 S2가 합니다**(이 문서에는 쓰지 않습니다).
P0만 진행했습니다. 본 학습(4장)과 본 평가(5장)는 하지 않았습니다.

## 1. 실행

| 항목 | 값 |
|---|---|
| 노트북 | `name_that_llm_v14_H2.ipynb` (생성 `make_v14_H2.py`, v11-H4 노트북 md5 aeb225d1…에서 DeBERTa 셀의 백본만 CANINE-C) |
| 실행 사본 | `out/v14/H2/run/p0.ipynb` (`colab/make_deb_run.py all`) |
| GPU | Colab T4, 세션 ntl-v14h2p0 (S4), VM 20:15:34 ~ 20:46:25 KST (30분 51초), 체인 26분 29초 |
| 환경 | torch 2.14.1+cu130, transformers 5.22.1, scikit-learn 1.6.1 |
| 산출물 | `out/v14/H2/p0/` (`ntl_canine_v14h2p0_oof_fold0.npz` md5 81606019155d7ca381c769d361e2c2d5, `probe.json`, `canine_curve_v14h2p0.csv`, `ntl_canine_v14h2p0_times.json`, `p0.log`, `chain.log`) |
| 끝 표시 | `p0.log` "== H2 P0 DONE == 26.0분", `chain.log` "== CHAIN DONE: P0 DONE ==", Traceback·"== H2 FAIL ==" 없음 |

## 2. P0 판정 입력 (설계 3.4절 기준, 출처 `logs/s2_p0_check.log`)

fold 0은 540행, V11 SK(게이트 뒤 + Sinkhorn) 오답 200개입니다.

| # | 조건 | 값 | 기준 | 참/거짓 |
|:-:|---|---|---|:-:|
| P0-1 | 단독 fold 0 BA | 0.3593 | ≥ 0.4926 | 거짓 |
| P0-2 | fold 0 1순위 불일치율 vs v9 4B | 0.5796 | ≥ 0.3167 | 참 |
| P0-3 | V11 SK 오답 200개 중 단독 정답 수 | 36 | ≥ 40 | 거짓 |
| P0-4 | fold 0 1순위 불일치율 vs n-gram | 0.6093 | ≥ 0.40 | 참 |

- 함께 보고: fold 0 1순위 불일치율 vs DeBERTa H4 0.6111.
- 같은 숫자가 노트북 로그에도 있습니다: `p0.log` "CANINE fold 0 BA (540행): 0.3593".
- 기준 숫자 재계산(R5): `logs/p0_eval_selftest.log` (v4 4B fold 0: 0.5426 / 0.3167 / 0.5056 / 40, 맞음).
- `p0_eval.py`의 본 실행(`v14_h2_p0_eval`)은 S2 지시로 취소했습니다(큐에서 다른 작업을 막지 않으려고). Spearman과 목표 4쌍 쌍 AUC는 계산하지 않았습니다.

## 3. 학습 점검 (`p0.log`)

| # | 점검 | 값 |
|:-:|---|---|
| T1 | 분할이 Kaggle 커널 분할과 같음 | True (scikit-learn 1.6.1), 프롬프트 그룹 KFold BA 0.3145 |
| T2 | model_type / hidden / downsampling_rate | canine / 768 / 4 (층 12) |
| T3 | Stage 1 행 | 44,984개 (sample), 라벨별 최소 2,496 / 최대 2,500 |
| T4 | Stage 1 스텝, 건너뜀, 미완료 | 2,812/2,812 (44,984 ÷ 16 올림), 비정상 손실로 건너뜀 0회, fp16 overflow 1회, 미완료 False |
| T5 | 2,048자 넘어 잘린 비율 | train 0개 (0.0000%), Stage 1 풀 1개 (0.0022%) |
| 입력 | numpy 변환 = CanineTokenizer 출력 | 72개 중 다른 것 0개 |

- Stage 1: 44,984행, 2,812스텝, warmup 281, 최대 lr 본체 3e-5 / 헤드 6e-4, 배치 seed 42. Stage 2 fold 0: 2,159행, 270스텝, warmup 27, lr 2e-5 / 4e-4.
- 표본 풀은 v12-H6 Stage 1 표본과 같습니다(CPU smoke: 44,984행, 지문 md5 순서·라벨까지 같음).

## 4. 탐침 (`probe.json`)

| 정밀도 | 마이크로 배치 | OOM | 최대 메모리 (2,048자 입력 3번 학습) | s/스텝 (실제 배치 30스텝, 앞 5스텝 제외) | 비정상 손실 | 최대 메모리 (속도 측정) |
|---|---|---|---|---|---|---|
| auto (fp16) | 16 × 1 | True | — | — | — | — |
| auto (fp16) | 8 × 2 (고름) | False | 12.062GiB | 0.3933 | 0 | 9.818GiB |

- 예상 P0 Stage 1 시간 0.307시간(2,812스텝) < 시간 멈춤 기준 2.0시간. fp32 전환은 없었습니다.

## 5. 곡선 (`canine_curve_v14h2p0.csv`, 기록만)

Stage 1 (fold 0 540행):

| 스텝 | 0 | 281 | 562 | 843 | 1124 | 1405 | 1686 | 1967 | 2248 | 2529 | 2812 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 검증 손실 | 2.8923 | 2.1449 | 2.1206 | 1.9825 | 1.9372 | 1.8670 | 1.7825 | 1.7942 | 1.7282 | 1.7183 | 1.7145 |
| 검증 BA | 0.0574 | 0.2019 | 0.2019 | 0.2667 | 0.2667 | 0.3130 | 0.3574 | 0.2963 | 0.3593 | 0.3370 | 0.3556 |

- Stage 1 끝 fold 0 BA 0.3556 (`p0.log` "CANINE Stage 1 fold 0 BA: 0.3556").

Stage 2 fold 0 (검증 = fold 0 540행):

| 스텝 | 0 | 27 | 54 | 81 | 108 | 135 | 162 | 189 | 216 | 243 | 270 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 검증 손실 | 1.7145 | 1.7817 | 1.7952 | 1.7857 | 1.8174 | 1.6707 | 1.7164 | 1.7429 | 1.6849 | 1.6755 | 1.6761 |
| 검증 BA | 0.3556 | 0.3333 | 0.3222 | 0.3204 | 0.3167 | 0.3611 | 0.3481 | 0.3185 | 0.3444 | 0.3630 | 0.3593 |

## 6. 시간 (`ntl_canine_v14h2p0_times.json`)

| 항목 | 값 |
|---|---|
| Stage 1 (학습만) | 21.64분 |
| Stage 1 + 준비 | 22.18분 |
| Stage 2 fold 0 | 2.82분 (단계 2.9분) |
| CANINE 구간 합계 | 25.08분 (노트북 전체 25.96분) |
| GPU 메모리 최대 | 12.187GiB |
| 배치 / 정밀도 | 8 × 2 / auto(fp16) |

## 7. CPU 점검

| 작업 | 결과 | 로그 |
|---|---|---|
| smoke (`v14_h2_smoke`, expq failed) | 점검 40개 중 38개 맞음. 틀린 2개는 점검식 오류입니다: T1은 서버 scikit-learn 1.9.1이라 분할 비교가 False(v12-H9 smoke도 같음, Colab은 True), fold 0 조각 키 순서를 잘못 적음(`sorted` 결과는 ids, idx). 고친 뒤 산출물로 직접 확인했습니다 | `logs/smoke_cpu.log` |
| p0_eval selftest (CANINE 자리 = v4 4B) | R5 맞음, V11 SK 0.6446 | `logs/p0_eval_selftest.log` |
| 본 평가 selftest (`run_h2.sh selftest`) | R1·R2·R3·R4·R5·R6 맞음 | `logs/h2_selftest.log`, `logs/h2_eval_selftest.log`, `logs/sim_h2_selftest.log` |
