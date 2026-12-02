# 실험 14-H4 결과: ModernBERT-large 분기 (P0)

작성: S3 "v14 실험 H4" (dispatch ctx_b2820ddea83d), 2026-12-02. 숫자는 로그에서 그대로 옮겼습니다. **판정은 S2가 합니다**(이 문서에는 쓰지 않습니다).
P0만 진행했습니다. 설계 3.4절 규칙상 P0가 하나라도 거짓이면 본 학습을 하지 않으므로, 본 학습(4장)과 본 평가(5장)는 하지 않았습니다.

## 1. 실행

| 항목 | 값 |
|---|---|
| 노트북 | `name_that_llm_v14_H4.ipynb` (생성 `make_v14_H4.py`, v11-H4 노트북 md5 aeb225d1…에서 DeBERTa 셀의 백본만 ModernBERT-large) |
| 실행 사본 | `out/v14/H4/run/p0.ipynb` (`colab/make_deb_run.py all`) |
| GPU | Colab T4, 세션 ntl-v14h4p0 (S4), VM_START 21:42:12 KST, 체인 21:44:02 ~ 22:23:31 (39분 29초), 노트북 38.86분 |
| 환경 | torch 2.14.1+cu130, transformers 5.22.1, scikit-learn 1.6.1 |
| 산출물 | `out/v14/H4/p0/` (`ntl_mbert_v14h4p0_oof_fold0.npz` md5 5dd305c7284659c990e1879d0193148e, `probe.json`, `mbert_curve_v14h4p0.csv`, `ntl_mbert_v14h4p0_times.json`, `p0.log`, `chain.log`) |
| 끝 표시 | `p0.log` "== H4 P0 DONE == 38.9분", `chain.log` "== CHAIN DONE: P0 DONE ==", Traceback·"== H4 FAIL ==" 없음 |

## 2. P0 판정 입력 (설계 3.4절 기준, 출처 S2 `logs/s2_p0_check.log`, 같은 값이 `logs/p0_eval.log`에도 있음)

fold 0은 540행, V11 SK(게이트 뒤 + Sinkhorn) 오답 200개입니다. V11 SK OOF BA 0.6446 재현(맞음).

| # | 조건 | 값 | 기준 | 참/거짓 |
|:-:|---|---|---|:-:|
| P0-1 | 단독 fold 0 BA | 0.5185 | ≥ 0.4926 | 참 |
| P0-2 | fold 0 1순위 불일치율 vs v9 4B | 0.4019 (217/540) | ≥ 0.3167 | 참 |
| P0-3 | V11 SK 오답 200개 중 단독 정답 수 | 38 | ≥ 40 | 거짓 |
| P0-4 | fold 0 1순위 불일치율 vs n-gram | 0.5093 (275/540) | ≥ 0.40 | 참 |
| P0-5 | fold 0 1순위 불일치율 vs DeBERTa H4 | 0.4500 (243/540) | ≥ 0.4278 | 참 |

- `p0_eval.log` 마지막 줄: "P0 (모두 참) -> 거짓 | 재현 점검 R5 맞음".
- 기준 숫자 재계산(R5): v4 4B fold 0 0.5426 / 0.3167 / 0.5056 / 40 / 0.4278, 맞음 (`logs/p0_eval.log`, `logs/p0_eval_selftest.log`).
- S2 계산 `logs/s2_p0_check.log`: "P0-1 BA 0.5185 >= 0.4926 / P0-2 dis v9 0.4019 >= 0.3167 / P0-3 SKwrong 200 fixed 38 >= 40 / P0-4 dis ng 0.5093 >= 0.40 / P0-5 dis deb 0.45 >= 0.4278".
- `p0_eval.py`는 expq가 막혀 있어(앞에 7~8개, v14_h1_embed 4코어 실행 중) S2에게 물었고, 답이 오기 전에 코디네이터 중단 알림을 받아 **expq 밖에서 직접** 한 번 돌렸습니다(1코어, 약 10초, 22:24). 그 뒤 S2가 "p0_eval은 따로 돌리지 않음"이라고 답했습니다. 값은 S2 계산과 같습니다. 큐 작업은 모두 취소했습니다.

## 3. 함께 보고 (판정 안 함, `logs/p0_eval.log`)

- 정답 클래스 log 확률 Spearman (fold 0): vs v9 4B 0.7474, vs DeBERTa H4 0.6692, vs n-gram 0.6376.
- 목표 4쌍 fold 0 단독 쌍 AUC (log p(A) − log p(B)로 줄 세운 AUC, 각 60행):

| 쌍 | ModernBERT | v9 4B | DeBERTa H4 | n-gram |
|---|---|---|---|---|
| gemini-3.7-flash · gemini-3.8-flash | 0.566 | 0.534 | 0.578 | 0.604 |
| glm-5.3 · glm-5.3-flash | 0.676 | 0.608 | 0.569 | 0.586 |
| claude-fable-5 · glm-5.3-flash | 0.719 | 0.696 | 0.697 | 0.572 |
| claude-fable-5 · glm-5.3 | 0.676 | 0.691 | 0.666 | 0.659 |

## 4. 학습 점검 (`p0.log`)

| # | 점검 | 값 |
|:-:|---|---|
| T1 | 분할이 Kaggle 커널 분할과 같음 | True (scikit-learn 1.6.1) |
| T2 | model_type / hidden / 층 | modernbert / 1024 / 28 (파라미터 394,800,146개) |
| T3 | Stage 1 행 | 44,984개 (sample), 라벨별 최소 2,496 / 최대 2,500 |
| T4 | Stage 1 스텝, 건너뜀, 미완료 | 2,812/2,812 (44,984 ÷ 16 올림), 비정상 손실로 건너뜀 0회, fp16 overflow 8회, 미완료 False |
| T5 | 512토큰 넘어 잘린 비율 | train 0개 (0.0000%, 최대 396토큰), Stage 1 풀 0개 (0.0000%, 최대 415토큰) |
| T7 | 어텐션 구현 / compile | sdpa / 끔 (reference_compile=False, 컴파일된 모듈 False) |

- Stage 1: 44,984행, 2,812스텝, warmup 281, 최대 lr 본체 3e-5 / 헤드 6e-4, 배치 seed 42. Stage 2 fold 0: 2,159행, 270스텝, warmup 27, lr 2e-5 / 4e-4, fp16 overflow 6회.
- 표본 풀 일치 확인(v14-H2 표본과 지문 md5 순서까지)은 CPU smoke에서 하려 했으나 smoke를 돌리지 않았습니다(아래 7장). T3의 행 수·라벨별 수는 v14-H2 P0(44,984, 2,496 / 2,500)와 같습니다.

## 5. 탐침 (`probe.json`)

| 백본 | 정밀도 | 마이크로 배치 × 누적 | checkpointing | OOM | 최대 메모리 (512토큰 3번) | s/스텝 (실제 배치 30스텝, 앞 5스텝 제외) | 비정상 손실 | 최대 메모리 (속도 측정) |
|---|---|---|---|---|---|---|---|---|
| ModernBERT-large | auto (fp16) | 16 × 1 | 끔 | True | — | — | — | — |
| ModernBERT-large | auto (fp16) | 8 × 2 (고름) | 끔 | False | 11.535GiB | 0.6148 | 0 | 9.188GiB |

- 예상 P0 Stage 1 시간 0.48시간(2,812스텝) < 시간 멈춤 기준 2.0시간. fp32 전환·대체 백본(ModernBERT-base) 전환은 없었습니다.

## 6. 곡선 (`mbert_curve_v14h4p0.csv`, 기록만)

Stage 1 (fold 0 540행):

| 스텝 | 0 | 281 | 562 | 843 | 1124 | 1405 | 1686 | 1967 | 2248 | 2529 | 2812 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 검증 손실 | 2.9475 | 2.0747 | 1.8969 | 1.6383 | 1.5567 | 1.5107 | 1.4558 | 1.4541 | 1.3775 | 1.3524 | 1.3488 |
| 검증 BA | 0.0685 | 0.2259 | 0.3185 | 0.4000 | 0.4167 | 0.4426 | 0.4518 | 0.4796 | 0.4963 | 0.5130 | 0.5000 |

- Stage 1 끝 fold 0 BA 0.4981 (`p0.log` "ModernBERT Stage 1 fold 0 BA: 0.4981", 저장한 fp16 가중치로 다시 잰 값).

Stage 2 fold 0 (검증 = fold 0 540행):

| 스텝 | 0 | 27 | 54 | 81 | 108 | 135 | 162 | 189 | 216 | 243 | 270 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 검증 손실 | 1.3488 | 1.3690 | 1.4396 | 1.3720 | 1.3465 | 1.3388 | 1.3083 | 1.3335 | 1.2940 | 1.2886 | 1.2894 |
| 검증 BA | 0.4981 | 0.4870 | 0.4574 | 0.5056 | 0.4963 | 0.5130 | 0.5037 | 0.4981 | 0.5167 | 0.5093 | 0.5185 |

## 7. 시간 (`ntl_mbert_v14h4p0_times.json`, `logs/p0_eval.log`)

| 항목 | 값 |
|---|---|
| Stage 1 (학습만) | 32.12분 |
| Stage 1 + 준비 | 33.85분 |
| Stage 2 fold 0 | 4.11분 (단계 3.98분) |
| ModernBERT 구간 합계 | 37.96분 (노트북 전체 38.86분) |
| GPU 메모리 최대 | 10.613GiB |
| 배치 / 정밀도 | 8 × 2 / auto(fp16), checkpointing 끔 |
| 본 학습 예상 (참고, 추정) | Stage 1 14,435스텝 2.75시간 + Stage 2 fold 5개 + 전체 0.41시간 + H4s 0.33시간 + 준비 약 0.37시간 = 약 3.86시간 (Colab VM 하나 안) |

## 8. CPU 점검

| 작업 | 결과 | 로그 |
|---|---|---|
| 노트북·스크립트 정적 점검 (정의 안 된 이름) | 없음 | — |
| p0_eval selftest (ModernBERT 자리 = v4 4B) | R5 맞음, V11 SK 0.6446 | `logs/p0_eval_selftest.log` |
| smoke (`v14_h4_smoke`) | 취소 (시작 전): expq 대기 중에 P0가 먼저 끝났고 P0 거짓이라 본 학습이 없음 (S2 지시) | — |
| 본 평가 selftest (`v14_h4_selftest`) | 취소 (시작 전), 같은 이유 | — |
| p0_eval (`v14_h4_p0_eval`, `v14_h4_p0_selftest`) | 큐 작업 취소, 직접 실행분 로그만 남음 | `logs/p0_eval.log`, `logs/p0_eval_selftest.log` |
