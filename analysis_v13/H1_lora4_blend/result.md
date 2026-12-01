# 실험 13-H1 결과: v4 4B LoRA를 네 번째 분기 0.2로 섞음 (S3 정리, 판정 없음)

작성: S3 "v13 실험 H1" (dispatch ctx_9a99dc83e5d6), 2026-12-02. 설계 `design.md`. 판정은 S2가 합니다.
블렌드: ng 0.2 / LoRA v9 0.4 / LoRA v4 0.2 / DeBERTa H4 0.2 (v11: ng 0.2 / v9 0.6 / deb 0.2). 게이트·G2·Sinkhorn은 v11 그대로입니다.

## 1. 진행

| 단계 | 결과 | 로그 |
|:-:|---|---|
| P1 | 노트북 `name_that_llm_v13_H1.ipynb` = 커널 사본 (md5 `972e8c5d97679692fc531ff960b41d9b` 같음). v11 대비 바뀐 코드 셀 8 (CFG), 20 (새 v4 추론 셀), 25 (블렌드), 마크다운 셀 0. 게이트 셀은 그대로 | `logs/make_v13_H1.log` |
| P2 | 셀 점검 모두 통과. 노트북 셀 = h1lib D4B (M1·M2·SK argmax 차이 0개 / 2,699행), lora4 몫 0 = V11 (차이 0개, v11 노트북 셀과 게이트 뒤 log 확률 최대 차이 0), v4 온도 1, v4 로더 assert 11가지·npz 키·GPU 없음/가중치 없음 예외 | `logs/check_cell.log` |
| P3 | 커널 `blkbeansoymilk/name-that-llm-v13-h1` **버전 1** complete. expq `v13_h1_kernel` 40분 18초 (push 02:32 → done 03:12 KST), 커널 로그 "총 37.3분" | expq `out/orchestration/queue/jobs/v13_h1_kernel.log` |
| P4 | **R1 통과** (아래 2장) | `logs/h1_r1.log` |
| P5 | 제출 **ref 59217965** (2026-12-02 03:13 KST, expq `v13_h1_submit`, 커널 v1, "3 submissions remaining today") | expq `v13_h1_submit.log` |
| P6 | 부 지표 (아래 4장) | `logs/h6_eval_v4k.log`, `logs/sim_h6_v4k.log` |
| P7 | **Public LB 0.605** (ref 59217965 COMPLETE, 04:30 KST 확인. 5분 간격 확인이라 채점은 제출 뒤 약 72~77분) | `kaggle competitions submissions` |

## 2. R1 (커널 OOF를 로컬 h1lib로 잼)

| 항목 | 값 | 기준 | 결과 |
|---|---|---|---|
| D4B 쪽 SK (게이트 뒤 + Sinkhorn rho 0.35 OOF BA) | 0.6479 | 0.6479 ± 0.001 | 맞음 |
| V11 쪽 SK | 0.6446 | 0.6446 ± 0.001 | 맞음 |
| D4B M1 블렌드 / M2 게이트 뒤 | 0.6375 / 0.6446 | (보고) | |
| V11 M1 / M2 | 0.6342 / 0.6420 | (보고) | |

함께 보고:

| 항목 | 값 |
|---|---|
| 커널 ng·v9·deb 로짓 vs 로컬 (`analysis_v10/oof_v10.npz`, `out/v11/H4/ntl_deb_v11h4_oof.npz`) | 최대 차이 0, argmax 차이 0개 (세 분기 모두) |
| 커널 v4 OOF vs `analysis_v4/oof_v4.npz` `lora_oof` | 최대 차이 0, argmax 차이 0개 / 2,699 |
| 커널 로그 v4 LoRA OOF BA | 0.5631 (fold 0: 0.5426; fold별 0.5426 / 0.5759 / 0.5815 / 0.5598 / 0.5556) |
| 커널 로그 온도 | n-gram 0.2, LoRA 1, DeBERTa 1, v4 LoRA 1 |
| 커널 로그 블렌드 → 게이트 | OOF BA 블렌드 0.6375 → 게이트 0.6442 (로컬 h1lib 0.6446. v11 때처럼 커널과 로컬의 sklearn 판 차이로 봅니다(추정)) |
| 커널 로그 SK 줄 (rho 0.35) | BA 0.6479, 클래스별 예측 수 최소 97 / 최대 173 |

## 3. 커널과 제출

| 항목 | 값 |
|---|---|
| 커널 | `blkbeansoymilk/name-that-llm-v13-h1` 버전 1 (비공개, T4) |
| commit 실행 시간 | 37.3분 (커널 로그. 설계 추정 약 37분). v4 구간: v9 LoRA 끝 32.7분 → v4 OOF 끝 36.8분 |
| 산출물 | `out/v13/H1/kernel_out/` `submission.parquet`, `oof_v10.npz`(키 `lora4_logits` 있음), `ntl_lora_v4_oof.npz` |
| 제출 ref | 59217965 |
| Public LB | **0.605** (v11 0.610, ref 59129199) |

## 4. 부 지표 (판정에 안 씀, 로그의 "H6" 군 = 커널 v4 분기)

`h6_eval.py --h6 out/v13/H1/kernel_out/ntl_lora_v4_oof.npz`: H6 군과 D4B 군의 값이 모두 같습니다(커널 v4 = 로컬 v4).

| 지표 (OOF BA, n = 2,699) | V11 | 새 블렌드 | Δ [95% 구간] | P(Δ>0) | fold별 Δ | Δ>0 fold |
|---|---|---|---|---|---|---|
| M1 블렌드 | 0.6342 | 0.6375 | +0.0033 [−0.0026, +0.0100] | 0.825 | −0.0037 / +0.0056 / +0.0111 / −0.0035 / +0.0074 | 3/5 |
| M2 게이트 뒤 | 0.6420 | 0.6446 | +0.0026 [−0.0026, +0.0082] | 0.835 | −0.0056 / +0.0093 / +0.0093 / +0.0020 / −0.0019 | 3/5 |
| SK 게이트 뒤 + Sinkhorn | 0.6446 | 0.6479 | +0.0033 [−0.0022, +0.0089] | 0.896 | −0.0019 / +0.0093 / +0.0130 / +0.0002 / −0.0037 | 3/5 |

| 항목 | 값 |
|---|---|
| G2 test 경로 P 6개 Δ̄ (새 블렌드 − V11) | −0.0004 (bootstrap 2.5 / 97.5 백분위수 −0.0036 / +0.0028) |
| P 7개 시나리오 평균 Δ 최솟값 | −0.0018 (m18 −0.0018, m12 −0.0006, m9 −0.0017, m6 +0.0005, m3 +0.0003, mvar +0.0008, imb +0.0006) |
| 8쌍 상호 오답 합, SK 경로 | 415 → 406 (전체 오답 959 → 950) |
| 8쌍 상호 오답 합, 게이트 뒤 | 418 → 408 (전체 오답 966 → 959) |
| SK 최종 예측 새 블렌드 vs V11 | 다른 지문 89개, 고침 30개, 망침 21개 |
| 참고 nested (v4 몫을 fold 밖에서 고름) | 고른 몫 [0.3, 0.3, 0.2, 0.2, 0.2], nested SK 0.6453 (V11 대비 +0.0007, P 0.595) |
| 재현 점검 | h6_eval R1·R2·R4·R5 맞음, sim_h6 R3·R6 맞음 |

## 5. 남은 것

- 판정 (S2). 설계 5장 기준표에 Public LB 0.605를 넣는 일입니다. EXPERIMENTS.md "실험 13-H1" 기록.
