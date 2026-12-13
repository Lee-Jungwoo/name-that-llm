# v21-H69 design: 쌓기 고치기(R2e-01 OvO meta · R2e-03 계층 축소, R2e-06 Dirichlet 참고)로 H64 11단계 다시 + q38r 프로파일 PC(R2e-02)

- T1 task_0d69d2fb2d73 (dispatch ctx_625330ee8f26), S1 12-13 15:4x. 근거: 웹 조사 R2 papers 5회차 `out/orchestration/research/R2_papers_20261213-1543.md`(R2e-01 · 03 · 06을 CPU T1 하나로, R2e-02 PC).
- **이 파일과 코드(`stack_h69.py`, `prof_h69.py`, `run_pc69.sh`)는 새 숫자를 하나도 재기 전에 커밋한다.** 결과 로그 없음.
- 기준(R18): 판정 시점 v21 = Av734p20(LB 0.734). 대리 바탕 R78: Bn = log_softmax(B/3)(BA 0.7109) · Cq = Bn + 1.2 · q38r4[Bn 낮은 확신 25 %](BA 0.7302), `H54_cqerr/cq_base.py`. q38(H37 59782111) LB는 이 글 쓸 때 채점 중.
- R75: 이 카드가 바꾸는 단계(H64 묶음 재고의 쌓기)는 실행 중 A(Av734p20)에 없음(무게 0, 바뀐 행 0) → A 단계를 고치는 카드가 아니라 **A 밖 묶음 재고의 대리 재측정**. PASS일 때만 빌드 카드(H64 design 5 · 7장 틀).
- R73 grep(`hypotheses_v21.md` a4f6713 · `hypotheses_v20.md` 0332a12): "one-vs-one" 0 · "pairwise" 0 · "StackingC" 0 · "hierarchical" 0 · "NNLS" 0 · "Dirichlet" 0 · "ODIR" 0 · "profiler" 0 · "dequant" 0 (v21의 "OvO" · "축소" · "프로파일" 각 1건 = 이 카드 줄 자신). H64(1b66a25)는 판독기를 **차례 nested**로만 더했고, H43은 무리 밖 짝 **글 n-gram** head, H7 K3 · K5는 18-way 편향 벡터 · 온도(행렬 아님).
- 외부 가중치: 없음(새 순전파 없음). 쓰는 공개 산출은 H64 6장 그대로. PC 프로파일은 greghavens/Qwen3.8-27B-bnb-4bit rev 26157380225e(Apache-2.0, PC에 있음) + siddhantrajhans q38r LoRA(Apache-2.0, H37 pc_in) — H37 PC 관문과 같은 바이트.

## 1. CPU 부분: 가설 · 바꾸는 요소
- 가설: H64 합친 판의 몫이 단독 합의 절반으로 준 것(Cq: 판독기 넷 차례 nested +0.0063 → +0.0030)은 **쌓기 방식** 탓이다. 판독기 무게를 (a) 한꺼번에 축소해 맞추고, (b) 무리마다 다르되 공통 사전으로 당기고(계층), (c) 혼동 짝마다 따로 두면(OvO), 같은 11단계 재고로 합친 Δ가 문턱을 넘는다.
- 바꾸는 요소 하나: **H64 11단계의 쌓기 방식**(재고 · 단계 코드 · 순서 · 문턱은 H64 그대로).

## 2. 쌓기 방법 (결과 전 고정)
공통: 바탕 X(Bn 또는 Cq), 판독기 더하기 행렬 A_r = lp_r · rows_r(r = H64 1 ~ 4단계: sd_q14_seth · am_d_mt_lgb · jj_qwen3_1_7b_l24 · rs_exp020_linear, H64 `READ` 그대로). 바깥 fold k(H64와 같은 prompt 묶음 5 fold): fold ≠ k 행으로 맞추고 fold k 행에 적용. 손실 = **BA 가중 NLL**(행 무게 1 / (18 · n_{y}), 맞추는 행 안에서 합 1) of softmax(Z). λ는 **안쪽 4 fold(바깥 학습 fold들을 하나씩 뺌)의 BA 가중 NLL 평균**이 가장 작은 값(동점이면 큰 λ). 최적화 scipy L-BFGS-B(해석적 기울기).
- **HIER (R2e-03 b, 계층 · 축소)**: 무리 g(i) = argmax X의 회사(claude · gemini · gpt · glm · kimi · qwen, 6). Z_i = (μ_0 + δ_{g,0}) X_i + Σ_r (μ_r + δ_{g,r}) A_{r,i}. 벌점 λ_δ Σ δ² + 1e-4 Σ_{r ≥ 1} μ_r². λ_δ ∈ {1e-4, 1e-3, 1e-2, 1e-1, 1}. 경계 μ_0 ≥ 0.1, μ_r ≥ 0(δ는 자유).
- **NNLS (R2e-03 a, 동시 · 축소, 참고)**: Z = a X + Σ_r w_r A_r, a ≥ 0.1, w_r ≥ 0, 벌점 λ Σ w_r², λ ∈ 같은 격자.
- **OVO (R2e-01, 짝 meta)**: 짝 목록은 커밋된 H54 표(`analysis_v21/H54_cqerr/logs/tab_h54.log` 3장, Cq 오류 상위 20 방향 짝)에서 순서 없는 짝으로:
  - **K10** = 상위 10 방향 짝의 순서 없는 짝 7개: 3.7↔3.8 · sol↔terra · fable↔glm-5.3 · kimi↔gpt-5.5 · 3.7↔3.6 · sol↔luna · fable↔glm-flash.
  - **K20** = 상위 20 → 12개: K10 + opus-4-8↔sonnet-5 · terra↔gpt-5.5 · 3.6↔3.8 · terra↔luna · fable↔opus-5.
  - 행 고르기: 그 시점 Z의 1 · 2위 집합 = {a, b}(한 행은 많아야 한 짝). 특징: Z_a − Z_b, X_a − X_b, 판독기 10개(바탕 부품 q14v5 · q8v5 · ll8v5 · nq8 · PBmt · q38r4(`atlas_base` · `cq_base`와 같은 파일) + H64 판독기 4)의 (lp_a − lp_b) · 덮음, 덮개가 전 행이 아닌 판독기는 덮음 표시 열 하나 더. 표준화(학습 행으로) + L2 로지스틱 C = 0.3, sample_weight = BA 무게(1 / n_class). 학습 행 = fold ≠ k ∧ 고른 행 ∧ y ∈ {a, b}; 20행 미만이거나 한쪽 5행 미만이면 그 짝은 건너뜀. 적용: m = logsumexp(Z_a, Z_b), Z_a = m + log p, Z_b = m + log(1 − p)(p ∈ [1e-6, 1 − 1e-6]).
- **DIR (R2e-06, ODIR Dirichlet, 참고만)**: Z' = W · log_softmax(Z) + b, W 18 × 18(처음 I), 벌점 λ(Σ 비대각 W² + Σ b²), 대각 자유, λ ∈ {1e-4, 1e-3, 1e-2, 1e-1}. 진단: 고른 λ에서 비대각 RMS < 1e-3이면 "벡터 보정과 같음 → 닫음(H7 K3)".

## 3. 합친 판 (결과 전 고정) — H64 3장 순서에서 쌓기만 바꿈
바탕 X에서 Z = X로 시작:
1. 단계 1 ~ 4: **HIER**(H64: `nested62` 차례 넷).
2. 5(H49) · 6(H61) · 7(H53 Glo): H64 코드 그대로.
3. **OVO**(K10 또는 K20) on Z.
4. argmax → 8(H43 짝) · 9 + 10(H19 셀 + H33 LM) · 11(H31 결투): H64 코드 그대로.
- **판정 판 M = 위 1 ~ 4.** K10 · K20 두 판을 모두 재고, **합친 Δ가 작은 쪽**을 판정에 쓴다(그 판의 2SD · 구간 그대로; 카드 "작은 쪽을 판정에").
- 참고 판(판정 밖, 결과 전 정함): S0 = H64 합친 판 재현(코드 일치, +0.0193 · +0.0093이어야 함) · Hn = HIER만(OVO 없음) · Nn = NNLS만 · O = H64 차례 + OVO · M+D = M에 OVO 뒤 DIR · DIR 단독(X 위) · HIER 판독기 넷만(5 ~ 11 없음, H64 누적 경로 4단계 +0.0030과 견줌).

## 4. 판정 (결과 전 숫자, H64 4장 문턱 그대로)
- 바탕마다: **PASS = Δ(M) ≥ max 단독 + 2SD(M) ∧ M 95 % 구간 아래 > 0.** max 단독 = max(H64 단독 11개(H64 코드로 이 실행에서 다시 잼; H64 값 Bn sd_q14_seth +0.0152 · Cq +0.0063), OVO K10 단독, OVO K20 단독(X 위)).
- FAIL = 그 밖. 판정 바탕: H64와 같음 — q38 LB ≥ 0.736 → Cq, 그 밖 → Bn. 두 바탕 모두 적는다.
- 참고 판이 문턱을 넘고 M이 못 넘으면 PASS가 아니다(사후 선택 금지) — 새 카드로만 S1에 적음.
- 평가 `judge_h20.paired`(H64와 같은 함수: prompt 묶음 paired bootstrap 95 %, 고침 · 망침, 2SD = 2√(f/N)), 18-way 가중 BA. ntl_eval.py가 아닌 까닭은 H64와 같음(결정 층 8 ~ 11 포함).

## 5. CPU 예산
- H64 judge 1.2분 + HIER · NNLS 맞춤(바탕 2 × 바깥 5 × (안쪽 4 × λ 5 + 1)) · DIR(× λ 4) · OVO 수 초. 합 약 15 ~ 30분(추정). `nice -n 10`, OMP 2. 승인 1.5h. GPU 0, 제출 0.

## 6. PC 부분: R2e-02 q38r 프로파일
- 질문: Kaggle T4 q38r가 0.86 ~ 0.93 s/행으로 계산 상한(27B × 2 × 약 140토큰 ≈ 7.6 TFLOP/행 → T4 0.2 ~ 0.3 s/행, 추정)의 약 3배. 어디서 오나 — NF4 탈양자화(batch마다 층 전체를 fp16으로 풂) · 순수 torch Gated DeltaNet(`triangular_chunk_gated_delta_rule`) · fp32 LoRA 훅 · 그 밖.
- 장비 · 꼴: PC 3060(12 GB), H37 PC 판 그대로 두 토막(`q38r_split.py make` · `load_half` · `Half`, 층 0 ~ 31 / 32 ~ 63, 토막 차례), 베이스 `/home/linux/jw/models/Qwen3.8-27B-bnb-4bit`(sha 점검), LoRA `out/v21/H37/pc_in/q38r__full.pt`.
- 재는 것(`prof_h69.py`, train 64행 random_state 3, eos 248046):
  - **P1 벽시계**: 토막마다 bs ∈ {4, 8, 16} × LoRA {off, full}, 64행 s/행(cuda sync; 한 batch 덥히기 뒤). OOM이면 그 칸 'oom'.
  - **P2 torch.profiler(bs 16, full, 32행)**: 커널 device 시간을 이름으로 묶음 — dequant(`dequant|kDequantize`) · gemm(`gemm|gemv|cutlass|sm8|ampere|xmma|s16816|Kernel2`) · 삼각 풀이(`trsm|triangular`) · attention(`flash|fmha|attention|softmax`) · 그 밖(원소별 등) + GPU 빈 시간(벽 − 커널 합). record_function 범위: LIN4(Linear4bit.forward = dequant + matmul) · LORA(훅) · DELTA(gated delta rule) · SDPA.
  - **P3 범주 벽시계(bs 16, full, 32행)**: 위 네 범위 앞뒤 cuda sync 타이머 합(+ 나머지).
  - 계산 상한 대비: 이룬 TFLOPS = 2 × 26.9e9(언어 모델 파라미터, 추정) × 토큰 / 시간.
- **문턱(결과 전, 카드 그대로)**: P2 범주 하나가 GPU 시간(토막 둘 합)의 **≥ 40 %** 이면 그 범주의 레버 카드 하나만 S1에 냄(dequant → batch 토큰 예산 키우기 · 두 T4 파이프라인 / DeltaNet → fla 커널 / LoRA → 병합 · fp16 훅 / 빈 시간 → 겹치기). 어느 것도 < 40 %이면 "계산 상한 근처, 엔지니어링 길 닫음".
- **덮개 한 줄 규칙(결과 전)**: 덮개 ≈ 25 % × (0.86 / s_new), s_new = 0.86 × (PC에서 잰 가장 빠른 설정 s/행 ÷ PC bs 4 full s/행)(T4로 옮기는 비율은 같다고 둠, 추정). 2배면 약 50 %.
- 시간: 토막 만들기 약 5분 + GPU 기다림(< 1.5 GB, 최대 2h) + 재기 하드 40분(추정 15 ~ 20분). GPU ≤ 0.75h(승인). df 규칙: 토막 전 < 73 %, 매 단계 < 80 %; 끝나면 토막(약 16 GB) 지움, 베이스는 남김.
- 띄우기: **S1**(ssh, 아래 명령). 끝 표시 `out/v21/H69/pc/run.log`의 `== H69 PC DONE` 또는 `== H69 PC FAIL: …`, 결과 `out/v21/H69/pc/prof_h69.json`.
  `ssh linux@6p-wsl 'cd /home/linux/jw/name-that-llm && git pull -q --ff-only --rebase=false && nohup bash analysis_v21/H69_stack/run_pc69.sh > /dev/null 2>&1 &'`
- CPU smoke(R80 정신): `test_prof_h69.py` — 작은 무작위 Qwen3.5(64층, H37 test_split 꼴)로 토막 만들기 → `prof_h69.py --smoke` CPU 8행. 로그 `logs/test_prof_h69.log`.

## 7. 삭제
- 서버: 이 카드는 체크포인트 · 캐시를 만들지 않음(`out/v21/H69/` judge json만). PC: 토막은 스크립트가 지움.
