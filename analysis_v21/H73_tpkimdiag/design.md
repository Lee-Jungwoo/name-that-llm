# v21-H73 design: H56 Av734tpkim LB 0.684(−0.050) 원인 찾기 (결과 전)

- 2026-12-13 17:4x KST. T1 v21-H73(task_413adaa640ec, dispatch ctx_ba9fbb2e7992). 스펙 `out/orchestration/spec_T1_v21_H73.md`.
- 비교 기준 줄(R18): v21 = Av734p20(LB 0.734). 진단 대상: 제출 59786511 = `blkbeansoymilk/ntl-v21-h56-av734tpkim` v2(`req/submit_av734tpkim_v.json`), LB 0.684.
- 승인: 서버 CPU ≤ 1.5h(`nice -n 10`), Kaggle 출력 받기만, push 0, 제출 0, GPU 0.

## 0. 먼저 본 사실(코드 · 커밋 산출, 결과 숫자 전)

- 커밋 런은 FAST_COMMIT(보이는 시험 3행, `variant-proof.json` "calibration")이라 V1 · APEX · Kimi · CLM 셀이 **돌지 않음**. 커밋 산출로는 채점 경로를 볼 수 없음 → 코드 추적 + 대리 숫자로 가름.
- 공개 기준점: `analysis_v21/H4_ideas/result.md:22` "공개 queue-ramp v14, GLM 우도 단계 끔(덮개 0) **0.684** vs 0.729(−0.045)". A의 V1 시작 셀 주석도 "after the 0.684 S10".
- H56 셀 46은 A의 V1 tar 파일 위에 V27 `v1_stage · run_pipeline · features · segio · v1_token_features · paired_reader · …`를 덮어씀. AST 비교: features · segio 같음, v1_token_features `allow_pickle` 하나, run_pipeline `--locked-tokens` · id str · 점수 검사, v1_stage는 main()만(streamed 분기) 다름. `ll_model.json`(A)은 V27 것과 같음.

## 1. 후보 원인과 판정 숫자(결과 전)

대리 = H56 R78 대리 틀 그대로(`cq_base.load()` 바탕 Bn · Cq, `p0_int4.v1_update` = A V1 갱신 식, `p0_ll18.npz` 팔 `iq3_A` · `int4`). LB 환산 = A V1 몫: **LB 눈금 k = 0.045 / (BA(X_A) − BA(바탕))** (공개 V1 끔 −0.045). 예측 LB = 0.734 + k × (BA(시나리오) − BA(X_A)).

| 칸 | 무엇 | 채점 때만 타는 길 |
|---|---|---|
| S0 | V1 안 붙음(`fallback_s10`) — Kimi 몫 0 | streamed 길이 늦게 실패(INT4 2,200 s 시간 초과 · Flash 예산 초과 exit 3 · 검사 실패) → IQ3 대체 길이 시간 없어 S10 그대로 |
| S1 | IQ3 대체 덮개 작음 c ∈ {0.034, 0.08, 0.146} | streamed가 2,200 s(INT4 시간 초과) 또는 Flash 끝 근처에서 실패 → 남은 시간으로 A IQ3 |
| S2 | INT4 성공 @ c_kim 0.2946 / 0.3272 | 설계대로 |
| S3 | INT4 성공이지만 test 특징이 train과 어긋남(쓰레기 투표: ll 행 섞음) @ 0.2946 | 우리 노드 stream_author 수치 ≠ siddhant 학습 표 |
| S4 | INT4 성공 + glm-5.3 ↔ flash 열 뒤바뀜 @ 0.2946 | 라벨 순서 함정(v20-H7류) |
| S5 | Kimi 최악(가드 상한 8 % · 25 % 안 바뀜 전부 망침) | Kimi 라벨 순서 |

- **맞음 판정**: 예측 LB ∈ **[0.674, 0.694]**(관측 0.684 ± 0.010, LB 잡음 × 3).
- **배제**: 예측 LB > 0.700 또는 < 0.668.
- 코드 판정(숫자 없이): (a) 라벨 순서 — 각 단계 입력 · 출력 열 순서를 코드로 따라가 "같음/다름". (b) 덮개 0 · 전부 분기 — NaN · 균등 · 0 가중. (c) 시간 가드 — 실패 시각별 남는 시간으로 IQ3 대체 덮개를 장부 식(A `prefix_variant_stage` 식 그대로)으로 셈.
- 여러 칸이 맞으면 코드상 "exit 0 + 그 꼴" 길이 있는 칸만 남기고, 남은 칸 수와 다음 수(가르는 탐침)를 적음.

## 2. q38kim 영향 · 다음 수
- 같은 셀 46 · 47 · 50 바이트(H56 make 로그: 두 판 `%%writefile` 13개 같음)인지 diff로 확인 → 같으면 같은 위험.
- 고친 판은 설계만(빌드 · 제출 S1). 기본 방향(결과 전): V1 streamed 길이 실패할 때 **A IQ3 길이 쓸 시간을 먼저 보장**(streamed 시작 전 A IQ3 덮개 ≥ 0.20을 남기는 시간 상한), 그리고 채점 런의 V1 · Kimi 보고를 submission 밖 신호로 남길 수 없으므로 같은 바이트 Kimi 끈 판(R83)으로 가름.

## 3. 삭제
- 산출물: `logs/diag_h73.log` · `logs/diag_h73.json`만. 체크포인트 · 캐시 없음.
