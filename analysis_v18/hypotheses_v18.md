# v18 가설 목록

기준: **v18 = v16-H7** — H9(8B 2 epoch) 0.4 + **H11(14B 앞 27층)** 0.6 판독기 앙상블(게이트 입력 mix) + clean3 X. 커널 `blkbeansoymilk/ntl-v16-h7-s` v1, ref 59468641, **Public LB 0.655**(v17 0.621 대비 +0.034, '≥ 0.635 확실한 개선'). nested OOF SK 0.6724. 규칙은 `out/orchestration/spec_v18.md`(spec_v17 이어받기, 기준 줄만 바꿈).

닫힌 계열 표·예산 사다리·근거는 `analysis_v15/hypotheses_v15.md`·`analysis_v16/`·`analysis_v17/hypotheses_v17.md`, `analysis_v15/budget_ladder.md`를 그대로 씁니다.

## 진행 중 (앞 번호로 끝냄, v18 기준 위에서 다시 잼)
| H | 이름 | 상태 |
|---|---|---|
| v16-H6 | Mistral-7B-v0.3 앞 24층 bf16 (Colab) | **끝(17:51): 단독 OOF 0.6205**(fold 0.6007~0.6407), fp16 일치 0.9944, GPU 8.58h(A100 4.96 + L4 3.62, R15 L4 두 번). 평가·v17-H3 커널로 |
| v17-H1 | **14B 둘째 epoch**(H11 stage1.pt에서 이어) (Colab A100) | smoke 22/22, H6 다음 대기 1 — 14B가 기준의 핵심이라 가장 먼저 |
| v17-H3 | H9 + H11 + Mistral 앙상블 제출 커널 (Kaggle) | **기각**: 주 입력 H3(1/3) − v18 기준 −0.0030 [−0.0122, +0.0059] P 0.249 fold 2/5; 커밋 실행 1은 기록만, 제출 없음 |
| v16-H4 | 14B 둘째 시드 (Colab A100) | **대기 3**(R19·R20: 시드 축 LB 전이 0) |
| v16-H5 | Llama-3.1-8B 앞 24층 nf4 (PC) | 학습 중, 12-08 07시경 끝 |
| v17-H2 | OLMo-2-1124-7B 앞 24층 nf4 (PC) | 설계·smoke 끝, H5 뒤 |

## v18 가설
| H | 이름 | 축 | 상태 |
|---|---|---|---|
| v18-H1 | Mistral-Nemo-Base-2407 12B 앞 27층 bf16 풀 전체 1 epoch | 크기 + 다른 계열 (Colab 대기 2, L4에도 들어감 R21) | 설계·smoke 중(ctx_dd7891fbe664). 기대 단독 0.62~0.635, LB +0.005~+0.020(추정). 커널은 fold 3(R22) |
| v18-K2 | Llama-3.1-8B 공식 base를 우리 비공개 Kaggle 데이터셋으로(라이선스 1.b) | v16-H5 커널 반입 준비 | **끝(8145276)**: `blkbeansoymilk/ntl-llama31-8b-base` ready(공식 13파일 + NOTICE·LICENSE·USE_POLICY, Built with Llama), safetensors sha256 = HF = PC, 서버 사본 지움 |

## GPU 줄별 대기
| 줄 | 진행 | 대기 |
|---|---|---|
| Colab 한 줄 (사용자 12-06: 동시 1세션, A100 > L4 > T4; R15·R21: A100 3연속 거절·60분이면 L4 되는 카드) | **v18-H1** Nemo 12B — L4 VM 1(18:20~20:20, R21, 탐침 P3 18.81GiB l4_ok), Stage 1 약 8%까지 | 대기 1 **v17-H1** 14B 둘째 epoch(queued, A100 대기 — 17:51~18:12 3연속 거절) · 대기 3 v16-H4. 20:20 뒤 A100 다시(v17-H1 먼저), 안 되면 v18-H1 L4 이어 감 |
| Kaggle (동시 GPU 세션 2, docker_image 고정 금지) | **v17-H3** 커밋 실행 1(ntl-v17-h3-s, 같은 가중 1/3) RUNNING — **기록만**(주 입력 −0.0030 → 기각, 제출 없음) | 다음: Llama(v16-H5) 넣은 커널(H5 끝 12-08 07시경 + 데이터셋 ntl-llama31-8b-base ready) |
| WSL 3060 | **v16-H5** Llama-3.1-8B(끝 12-08 07시경) | **v17-H2** OLMo-2-7B |

## 근거
- **v18 시작(12-07 15:22)**: v16-H7(H9 0.4 + H11 14B 0.6 + X) LB **0.655** — v17 0.621 대비 +0.034(LB 1회 SD 0.0069의 약 5배, 미리 적은 '≥ 0.635 확실한 개선'). OOF nested +0.0108(대 (b″))의 약 3배가 LB로 넘어감(지금까지 가장 큰 전이; v9 1.4배와 같은 쪽). 14B 판독기(풀 전체·27층·lr 1e-4, S8 반성 2회의 공개 설정 묶음)가 핵심. 우선순위: 14B 둘째 epoch(v17-H1) > Mistral 넣은 커널(v17-H3) > 14B 둘째 시드(v16-H4) > 다른 계열(Llama·OLMo).
- **S8 반성 7회(12-07 16:20)**: ① H6 끝 → v17-H3 push, E1 가중으로 제출. ② Colab 대기 2 = v18-H1 Nemo 12B(크기 + 계열, L4 가능), v16-H4는 대기 3. ③ R22(≥ 12B fold 3, 판독기 수 우선)를 v17-H3 design에 결과 전 고정 지시; Llama 반입 데이터셋(v18-K2) 지금. PC outbox(H5 50% 곡선 BA 0.4907 > H3m 0.4741, v17-H2 ready = OLMo-2-1124-7B)는 서버로 pull 안 돼 있었음 → pull함. R20·R21·R22는 spec_v18.md.
- **v16-H6 판정(S1, 12-07 18시, bbab80f): 기각.** Mistral-7B 단독 0.6205지만 주 입력(R18, 결과 전 528b882) nested(H9+H11+H6)+X − v18 기준 = **−0.0037 [−0.0082, +0.0007] P 0.038, fold 0/5**; nested가 몫을 준 fold 1개. 1순위 불일치 H9와 0.2849·H11과 0.2738로 Qwen끼리(0.2912)보다 크지 않음 → **계열을 바꿔도 오류 겹침이 줄지 않음**(같은 데이터·같은 레시피로 학습한 판독기는 계열보다 데이터가 오류를 정함, 추정). 결과: v17-H3(Mistral 넣은 커널)은 주 입력 ≤ 0이면 제출 안 함; 계열 다양성만 노린 카드(v17-H2 OLMo)는 v16-H5 Llama 결과로 S8 3.3 실패 기준(둘 다 < +0.002면 취소)을 봄; v18-H1 Nemo는 크기 축(12B)이 있어 그대로. 공식 Mistral 베이스 서버 사본 base_ds 14G 지움(Kaggle 비공개 데이터셋 ready, 다시 받을 수 있는 캐시) → 디스크 79%.
- v17-H3 끝(3678f5f): 기각(제출 없음). 커밋 실행 1(1.89h) 커널 OOF 0.674241 = 기대. **중요: 우리 비공개 데이터셋(Mistral 공식 사본 14GB) 첫 읽기가 73.6분**(Kaggle Models 공식 14B는 34초) → Llama(ntl-llama31-8b-base 16GB)·Nemo(19.6GB) 커널은 읽기 시간 약 1.2~1.7h를 시간 셈에 넣어야 함(R22 fold 수 셈 전).
