# v21-H14 design: Av734e2 = Av734p20 + E2(묶음 안 라벨 중복 없음) 한 단계 — LB 탐침(R67), 결과 전 커밋

- T1 v21-H14(v21-H9 E2를 S1이 받음, 12-12 23:1x), dispatch ctx_2e6c8cd95fa5. R47 예외는 열지 않음, **R67(칸이 비면 Δ > 0 묶음 후보 중 가장 큰 것을 LB 탐침)**으로 냄. 제출은 S1.
- 기준: v21 = Av734p20(`blkbeansoymilk/ntl-v20-h19-av734p20` v1, LB 0.734). 외부 가중치: Av734p20과 같음(입력 한 칸도 안 바꿈).
- 근거(v21-H9 2db3f8c): B0 A 근사 OOF에서 묶음 안 Hungarian, m = 3 현실 판 450행 +0.0050 [−0.0008, +0.0109], 4,000행 판 +0.0059 [−0.0034, +0.0152], 8번 모두 ≥ 0. m = 6이면 +0.030. 2 SD 아래(묶음 후보).

## 1. 바꾸는 요소 하나 (E2 규칙)

`e2_assign(pred, S, G)`: 크기 2 ~ 18인 묶음 중 **라벨이 겹치는 묶음만** 골라, 각 행의 지금 라벨 점수를 그 행의 최댓값(+1e-6)으로 올린 S로 묶음 안 Hungarian(최대 합)을 풉니다. 라벨이 안 겹치는 묶음은 바뀌지 않습니다(증명: 지금 라벨이 각 행 최댓값이라 그대로가 최적). 겹치는 묶음에서는 옮기는 비용(log 점수 차)이 가장 작은 행이 옮깁니다.

- 자리 ① **infer.py**(셀 24): `write_pred(pred, tag)`에 점수 `S`를 넘겨 e2_assign을 거친 라벨을 씀(`write`: decide_scores(P), native: log probs). 묶음 G = 그때의 `Gte`(TF-IDF capped_agglo thr 0.15, Qwen 임베딩 묶음이 되면 그것, 둘 다 크기 ≤ 18). Gte를 `/kaggle/temp/e2_gte.npy`로 저장. **FINAL_LOGITS(save_final_logits)는 안 바꿈** → V1 · 셀 34의 입력 점수는 그대로입니다. 셀 34가 GLM 밖 행을 refined_lp argmax로 다시 매기므로 ①은 대부분 덮입니다(추정). 효과는 ②가 냅니다.
- 자리 ② **셀 34(잔차 · 활자 후처리) 바로 뒤 새 셀**: OUT 최종 라벨에 같은 규칙. 점수 = 셀 34의 `P_final`(활자 가면 뒤, V1 선택 행은 V1 사후)의 log, 열 순서 = 셀 34 `labels`. 묶음 = ①이 저장한 Gte. 무엇이든 없거나 실패하면 **라벨 그대로 두고 로그만**(채점 런을 멈추지 않음). 셀 37(GPT 넷 class LM · 짝 규칙)은 그 뒤에 그대로 돎.
- FAST_COMMIT에서는 ②가 합성 자료로 e2_assign 자체 시험만 하고 `E2 selftest ok` 줄을 찍음(scipy 확인). 채점 경로가 아님.
- 그 밖의 바이트는 Av734p20과 같음(pool 판 20 assert 셀 포함).

## 2. LB 판정 (결과 전 고정, S1 지시)

- **LB ≥ 0.736 → 채택**(v21 기준 교체 제안), **0.733 ~ 0.735 → 묶음**(기준 그대로, E2는 묶음 후보로 둠), **≤ 0.732 → 닫음**.
- 참고 SD: 바뀌는 행 몫 f ≈ 0.01 ~ 0.03(추정)이면 √(f/1600) ≈ 0.0025 ~ 0.0043 → 한 번으로 +0.002 크기는 못 가름.

## 3. 커밋 전 CPU 점검(check_av734e2.py, PASS 아니면 push 안 함)

- N: Av734p20 노트북과 비교해 바뀐 것 = 셀 24의 지정 줄 + 새 셀 하나뿐, 마크다운 · 다른 셀 · 노트북 metadata 같음, pool assert 셀 그대로(245,586).
- M: kernel-metadata 차이 = id · title · code_file뿐(입력 같음), 비공개 · 인터넷 끔 · T4.
- F(가짜 test): (F1) 겹침 없는 묶음 → 라벨 그대로, (F2) 겹치는 묶음 → 묶음 안 라벨이 모두 다르게 바뀜, 바뀐 행은 옮기는 비용 최소, (F3) 묶음 없음(모두 1행) → 그대로, (F4) 크기 > 18 묶음 → 건너뜀, (F5) 새 셀을 가짜 OUT · P_final · Gte 파일로 돌려 F1 ~ F3이 그대로 나옴, Gte 파일이 없으면 OUT 바이트 그대로, (F6) 패치한 infer.py가 compile되고 write_pred가 e2_assign을 부름.
- R: expq 요청서 validate 오류 0, 요청자 = 이 dispatch.

## 4. 커밋 실행

- expq `kaggle_kernel`, T4×2, timeout 0.3h, FAST_COMMIT 짧은 경로 그대로(Av734p20 5분 18초). done_marker = pool assert 줄, 로그에 `E2 selftest ok` 확인.
