# v18 가설 목록

기준: **v18 = v16-H7** — H9(8B 2 epoch) 0.4 + **H11(14B 앞 27층)** 0.6 판독기 앙상블(게이트 입력 mix) + clean3 X. 커널 `blkbeansoymilk/ntl-v16-h7-s` v1, ref 59468641, **Public LB 0.655**(v17 0.621 대비 +0.034, '≥ 0.635 확실한 개선'). nested OOF SK 0.6724. 규칙은 `out/orchestration/spec_v18.md`(spec_v17 이어받기, 기준 줄만 바꿈).

닫힌 계열 표·예산 사다리·근거는 `analysis_v15/hypotheses_v15.md`·`analysis_v16/`·`analysis_v17/hypotheses_v17.md`, `analysis_v15/budget_ladder.md`를 그대로 씁니다.

## 진행 중 (앞 번호로 끝냄, v18 기준 위에서 다시 잼)
| H | 이름 | 상태 |
|---|---|---|
| v16-H6 | Mistral-7B-v0.3 앞 24층 bf16 (Colab) | VM 3 L4(R15, 13:46~15:46), Stage 1 거의 끝 → 다음 A100에서 Stage 2 |
| v17-H1 | **14B 둘째 epoch**(H11 stage1.pt에서 이어) (Colab A100) | smoke 22/22, H6 다음 대기 1 — 14B가 기준의 핵심이라 가장 먼저 |
| v17-H3 | H9 + H11 + Mistral 앙상블 제출 커널 (Kaggle) | 틀·smoke 23/23, H6 끝나면 push |
| v16-H4 | 14B 둘째 시드 (Colab A100) | 대기 2(R19) |
| v16-H5 | Llama-3.1-8B 앞 24층 nf4 (PC) | 학습 중, 12-08 07시경 끝 |
| v17-H2 | OLMo-2-1124-7B 앞 24층 nf4 (PC) | 설계·smoke 끝, H5 뒤 |

## v18 가설
| H | 이름 | 축 | 상태 |
|---|---|---|---|

## GPU 줄별 대기
| 줄 | 진행 | 대기 |
|---|---|---|
| Colab 한 줄 (사용자 12-06: 동시 1세션, A100 > L4 > T4; R15: A100 3연속 거절·60분이면 L4) | **v16-H6** Mistral(L4 VM 3 13:46~15:46 → 다음 A100에서 Stage 2) | 대기 1 **v17-H1** 14B 둘째 epoch · 대기 2 v16-H4 14B 둘째 시드 |
| Kaggle (동시 GPU 세션 2, docker_image 고정 금지) | 빔(R8) — v16-H7 제출 채점 끝(0.655) | **v17-H3** H9 + H11 + Mistral 커널(H6 끝나면 push) |
| WSL 3060 | **v16-H5** Llama-3.1-8B(끝 12-08 07시경) | **v17-H2** OLMo-2-7B |

## 근거
- **v18 시작(12-07 15:22)**: v16-H7(H9 0.4 + H11 14B 0.6 + X) LB **0.655** — v17 0.621 대비 +0.034(LB 1회 SD 0.0069의 약 5배, 미리 적은 '≥ 0.635 확실한 개선'). OOF nested +0.0108(대 (b″))의 약 3배가 LB로 넘어감(지금까지 가장 큰 전이; v9 1.4배와 같은 쪽). 14B 판독기(풀 전체·27층·lr 1e-4, S8 반성 2회의 공개 설정 묶음)가 핵심. 우선순위: 14B 둘째 epoch(v17-H1) > Mistral 넣은 커널(v17-H3) > 14B 둘째 시드(v16-H4) > 다른 계열(Llama·OLMo).
