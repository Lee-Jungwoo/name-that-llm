# v21-H66 design: 우리 손 판독기 fold 더하기 · PC 재학습(아이디어, PC 3060) — 카드 3장, K1 PC 1h 스크립트

- T1 v21-H66 (task task_7d06ef1d9235, dispatch ctx_be2688cf7343), 12-13 14:4x KST. 상위 S1 ctx_e33261833b1a.
- 기준(R18): v21 = **Av734p20(LB 0.734)**. 대리 바탕 R78 **Cq 0.7302**(= Bn + 1.2 · q38r4[Bn 1 · 2위 차 낮은 25 %], `analysis_v21/H54_cqerr/cq_base.py`), 가드 **Cql**(Cq + lora24 nested, H63 0.7283). 판정 틀 = v21-H62/H63 규칙 그대로(nested 0 ~ 3/0.05, 프롬프트 묶음 paired bootstrap, 2SD = 2√(f/2699)).
- 승인: 서버 CPU 1h, PC GPU ≤ 1.5h(S1이 띄움), 받기 ≤ 20 GB, 제출 0.
- R73 닫힌 길 grep(hypotheses_v21 H1 ~ H64): 우도 통계 · 증류(H9 · H10 · H28 · H32 · H40 · H53 · H59), 자료만 늘린 head(H39 · H46), 묶음 할당(H14), gauss OOF(H18 · H20), **PC fold OOF(H55 · H57 q8v7 · glm9v3 Cq · Bq 위 0 이하)**, 27B 중간층 head(H54 K2), cardia **공개** oof_probs(H55 K3: 대리 PASS였으나 R76 재현 FAIL → '참 prompt 묶음 중심화' 몫 의심, 판정에서 뺌). **cardia abs 머리만의 정직 OOF는 닫힌 줄 없음**(H55 카드 1 'K5'로 적혔고, 스크립트는 안 지어짐).

## 카드 표

| 카드 | 가설 · 바꾸는 요소 하나 | E × p(추정) | 자원 | 상태 |
|---|---|---|---|---|
| **K1** | cardia 5-fold LoRA(Qwen3-8B-Base, 36층 전부 LoRA r16, 깊이 18 · 27 · 36 읽기)의 **abs 머리만**(묶음 중심화 없음) 정직 OOF가 Cq 위에 몫을 남긴다 | 대리 +0.004 ~ +0.008 → LB +0.0015 × p 0.15 = **+0.0002** | P0a 서버 CPU 10분 · P0b PC 3060 약 30 ~ 50분(하드 1.25h), 받기 0(PC에 베이스 있음; 서버 → PC 1.0 GB) | **스크립트 · R80 dry-run PASS** |
| K2 | A L24(q8v5) fold 어댑터 위 **깊은 층 28 · 32 · 36**(keep 24 밖 = 베이스 층) 풀링 + 우리 LR 머리 | +0.003 × 0.07 = +0.0002 | PC 1h(36층은 3060 fp16에 안 들어감 → NF4) | 안 지음(아래) |
| K3 | q38r4 낮은 확신 25 % 행 **eos 두 판 평균(TTA)**, 시드 평균 대신 | +0.002 × 0.1 = +0.0002 | PC 27B 두 토막 약 20분 | 안 지음(아래) |

### H55 · H57(Cq · Bq 위 0)과 무엇이 다른가 — 숫자(H55 measure_pub_h55.log, H57 result)
| 판독기 | 구조 | 단독 BA | Bq 일치 | 오류 φ | Bq 틀린 행 정확도 | Bq 위 Δ | Gemini 4종 Δ |
|---|---|---|---|---|---|---|---|
| q8v7(H57) | Qwen3-8B keep 24 LoRA24, 층 2 ~ 24 읽기 = A L24와 같은 꼴 | 0.6209 | — | — | — | **+0.0000** | — |
| ut_lora_v3_q8(H55) | 같은 L24 꼴 | 0.5594 | 0.640 | 0.460 | 0.183 | −0.0018 | −0.0033 |
| ar_model1_q8i(H55) | 8B instruct 36층 8깊이 | 0.5405 | 0.615 | 0.452 | 0.169 | −0.0022 | −0.0017 |
| **cardia 공개 OOF(H55)** | 8B-Base **36층 전부 LoRA**, 깊이 18 · 27 · 36, abs + rel 머리 | 0.5293 | 0.526 | **0.290** | **0.291** | **+0.0137** | **+0.0367** |

- 다름: cardia는 오류 상관 φ 0.29(다른 8B 0.45 ~ 0.46), Bq가 틀린 행을 29 % 맞힘(다른 것 17 ~ 18 %), 몫이 Gemini 무리에 큼 — Cq 남은 오류 1위가 Gemini 3.7 ↔ 3.8(H54). 걱정: 그 몫이 rel 머리의 참 prompt 묶음 중심화에서 왔을 가능성(H55 재현 관문: abs만 argmax 일치 0.63, 참 묶음 rel 섞으면 0.81). **K1은 바로 이것을 가른다: abs만(test에서 그대로 낼 수 있는 몫)으로 다시 잰다.**

## K1 — cardia abs-only 정직 OOF

- 외부 가중치: `fcscardia/cardia-qwen3-lora-v1`(Kaggle, 올린 사람 fcscardia, **Apache-2.0**, 2026-12-05 판 — `lora_fold0/adapter_model.safetensors` sha256 앞 16 `ccefae0830be1dfb`, 전체 sha는 `out/v21/H66/pc_in/SHA256SUMS`). 베이스 = adapter_config `base_model_name_or_path` `/kaggle/input/models/qwen-lm/qwen-3/transformers/8b-base/1` = Qwen3-8B-Base(Apache-2.0, PC `/home/linux/jw/models/Qwen3-8B-Base`). LoRA 504 키(36층 × 7모듈, r 16, α 32, modules_to_save 없음). 머리 `head_fold{k}.pt`(norm/head abs · rel). 그쪽 학습 코드 · 풀링 설명 없음.
- 바꾸는 요소 하나: 공개 oof_probs(abs + rel 섞음, 묶음 정보 의심) → **우리가 fold 어댑터로 낸 abs 머리 OOF**(행마다 그 행을 안 본 어댑터 하나).
- **P0a(서버 CPU, 이 design 커밋 뒤)**: 공개 `oof_features.npy`(2,699 × 12,288)로 대리 셋 — (a) `pubfeat_lr`: 표준화 + 다항 LR(C 격자 안쪽 GroupKFold로 고름)을 B0 5 fold로 맞춘 OOF(묶음 정보 0) · (b) `pubabs_mean5`: 공개 abs 머리 5개 평균(참고, 머리가 행을 봤을 수 있어 낙관) · (c) `pubabs_fold`: 행마다 공개 oof_probs에 가장 맞는 머리의 abs(참고, 고름이 정답과 얽혀 낙관). **판정 입력은 (a)만.**
  - 띄우기 관문(결과 전 고정): (a) Cq 위 Δ > 0(점 추정) → K1 P0b 띄움 권함. (a) Δ ≤ 0이면 기본값 "P0b 안 띄움"(공개 특징이 정직 OOF 특징이라면 PC 판도 같은 몫이라 추정; 그래도 S1이 원하면 띄울 수 있게 스크립트는 둠).
- **P0b(PC 3060)**: `run_pc66.sh` → `probe_cardia.py`. NF4 4-bit 베이스 + LoRA 훅(out += s · B(A x), 병합 없음) · 5 어댑터 × 2,699행 4쿼터(20 단위 = 중간 점검 줄 20개, 각 단위에 공개 특징과 코사인) · 풀링 후보 6(평균 전부 · BOS 뺀 평균 · 마지막 토큰 × 깊이 36 final norm 전 · 후) · 시간 가드 1.0h · 하드 1.25h.
  - G1(재현): 행마다 5 어댑터 중 공개 oof_features와 코사인 최대 → 중앙값 ≥ **0.99**면 fold = 코사인 최대 어댑터, 아니면 v20-H7 judge 규칙(정답 확률 가장 낮은 어댑터). fold 묶음은 prompt-disjoint여야 함(아니면 GATE-FAIL).
  - G0: OOF abs 단독 BA 0.40 ~ 0.62(공개 0.529; > 0.76 누수 경보).
  - **판정(H62 규칙, 결과 전 고정)**: 후보 `pc_oof_abs` — **PASS** = Cq 위 Δ ≥ 2SD ∧ 95 % 아래 끝 > 0 ∧ Cql 가드 Δ > 0 · **BUNDLE** = Δ > 0 ∧ 아래 끝 > −0.002 · 그 밖 **FAIL**. 참고 줄(판정 안 씀): `pc_feat_lr`(우리 특징 OOF로 (a)와 같은 LR), low25만, Bn 위, Gemini 4종 Δ.
  - 미결 조건: 20 단위 중 완전한 쿼터 < 2(시간 가드) → 미결(예산 부족), 체크포인트 = feats_all.npy 남김.
- **PASS 뒤(R43 · R51 · R75, 아직 안 지음)**: A에 없는 새 칸(무게 0 → 더함). 8B NF4 36층 5 어댑터 × 낮은 확신 1,000행 2×T4 ≈ 0.12 ~ 0.2h(H55 추정) — q38r 칸과 합치면 V1 여유 0.44h를 넘음 → 어댑터 1 ~ 2개 또는 행 나누기 판만, V1 덮개 ≥ 20 % 지킴. R80 커널 CPU dry-run은 그때.
- GPU 시간 추정: H57 q8v7(keep 24 fp16)이 20 단위 17분 → 36층 NF4는 약 1.7 ~ 2.5배 = **30 ~ 45분**(추정). 하드 1.25h < 승인 1.5h.
- 받기: 서버 Kaggle 1.0 GB(끝남) → PC push 1.0 GB. 베이스 받기 0. PC 디스크: feats_all.npy 약 1.3 GB(5 × 2,699 × 6 × 12,288 fp16), df < 75 % 가드.
- 삭제(판정 입력 뒤): PC `out/v21/H66/pc/feats_all.npy`(약 1.3 GB) · PC/서버 `out/v21/H66/pc_in/cardia`(1.0 GB, 미결이면 남김). 남김: cardia_oof_lp.npz · cardia_oof_feat.npy · 로그.

## K2 — A L24 어댑터 위 깊은 층(안 지음)
- q8v5 어댑터는 keep 24(LoRA 키 24층 밖 0, H55 dryrun 168키)라 28 · 32 · 36층은 **베이스 층 그대로**, 입력만 L24 적응 상태. A L24 머리는 이미 층 2 ~ 24 여덟 깊이를 읽음 → 새 정보는 '베이스 깊은 층'뿐인데, 같은 꼴 탐침(H54 K2 27B 베이스 중간층 무리 안 head: GPT Δ 0.0000 · Gemini −0.0011)이 FAIL. 3060에 36층 fp16 안 들어감(약 15.6 GB) → NF4 필요(어댑터 병합 대신 K1의 훅 길 재사용 가능). **K1 결과 뒤**: K1 PASS(깊은 층 몫 있음)면 K2를 K1 코드로 1h 판, FAIL이면 닫음 제안.

## K3 — q38r4 eos TTA(안 지음)
- 시드 평균(브리프 예) 불가: q38r4 = 27B LoRA(3060 학습 불가) · q14_seth = 외부 자료 학습, 코드 비공개. 대신 추론 쪽 분산 줄이기: H37 R 관문에서 eos 248044 판은 248046 판과 argmax 0.9688 일치 · 중앙 |Δlp| 0.73 → 두 판 평균이 다른 '보기'. 그러나 Cq의 q38r4는 공개 OOF(fold 판)이고 우리가 PC에서 낼 수 있는 건 stage1(train 안 본 판)뿐 → 같은 판 TTA가 아니라 판이 섞임. E × p 작음, **안 지음**.

## 시간 · 판정 순서
1. 이 design 커밋(해시는 result.md에).
2. P0a CPU(`p0a_h66.py`, nice 10, 2스레드, 약 10분) → `logs/p0a_h66.log`.
3. S1 dispatch에 status: K1 띄우기 명령 · 끝 표시(P0a 결과와 기본값 함께).
4. P0b 결과가 오면(S1이 받아 줌) `measure_h66.py`로 판정 입력 → result.md · worker_done.
