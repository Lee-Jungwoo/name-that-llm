# v17 가설 목록

기준: **v17 = v15-H3s (b″)** — 4B + H3m(8B 두 시드) + H9(8B 2 epoch) 같은 가중 1/3 판독기 앙상블(게이트 입력 mix) + clean3 X. 커널 `blkbeansoymilk/ntl-v15-h3s-b3` v1, ref 59446834, **Public LB 0.621**(v16 0.619 대비 +0.002, 띠 안), 커널 안 OOF SK 0.6620. 규칙은 `out/orchestration/spec_v17.md`(spec_v16 이어받기, 기준 줄만 바꿈).

닫힌 계열 표·예산 사다리·근거는 `analysis_v15/hypotheses_v15.md`, `analysis_v16/hypotheses_v16.md`, `analysis_v15/budget_ladder.md`를 그대로 씁니다.

## 진행 중 (앞 번호로 끝냄, v17 기준 위에서 다시 잼)
| H | 이름 | 상태 |
|---|---|---|
| v15-H11 | Qwen3-14B 앞 27층 bf16 풀 전체 (Colab A100) | 75% BA 0.5593, ckpt 22,467/28,869, GPU 5.90/12h. VM 3 A100 01:46부터 9연속 Bad Gateway, 15분 간격 재시도 |
| v16-H2 | 14B 앞 27층 T4×2 추론 실측 (Kaggle) | 1차 끝(0.3152초/행·fold, 16x768만 OOM). **2차는 R16으로 취소** — 긴 배치 위험은 H7 커널 코드(batches_budget·OOM 반 나누기)로 막음 |
| v16-H5 | Llama-3.1-8B 앞 24층 nf4 풀 전체 (PC) | 학습 중 |
| v16-H6 | Mistral-7B-v0.3 앞 24층 bf16 (Colab A100) | 실행 워커 ctx_c90790c053f5: 요청서 S4에 보냄, H11 다음(같은 VM 잇기 R7), A100 가뭄 6h 넘으면 L4 2h VM으로 밀기(R15) |
| v16-H7 | 4B + 8B + 14B 판독기 앙상블 제출 커널 (Kaggle) | 틀·smoke 19/19 끝, H11 어댑터·OOF 기다림 |
| v16-H4 | 14B 둘째 시드 | 보류(R13) |

## v17 가설
| H | 이름 | 축 | 상태 |
|---|---|---|---|

## GPU 줄별 대기
| 줄 | 진행 | 대기 |
|---|---|---|
| Colab 한 줄 (사용자 12-06: 동시 1세션, A100 > L4 > T4) | **v15-H11** 14B 앞 27층 bf16 — VM 3 A100 할당 대기(01:46부터 Bad Gateway 연속, 15분 간격 재시도), ckpt 22,467/28,869, GPU 5.90/12h | **v16-H6** Mistral-7B-v0.3 앞 24층 bf16(A100만, 6.3~7.6h, 요청서 analysis_v16/H6_family2/req/s4_request.md) — H11 뒤. v16-H4(14B 둘째 시드)는 R13 조건 뒤만 |
| Kaggle (동시 GPU 세션 2, docker_image 고정 금지) | v16-H2 2차 취소(R16); 비어 있음 | **v16-H7** 4B + 8B + 14B 앙상블 제출 커널(틀·smoke 19/19 끝, H11 어댑터·OOF 오면 커밋 실행 → 제출) |
| WSL 3060 (사용자 12-06 저녁 "pc도 써 이제") | **v16-H5** Llama-3.1-8B 앞 24층 nf4 풀 전체(약 30h, 12-06 19:2x 위임) | 끝나면 판독기 앙상블 구성원(E1 next) → Llama 넣은 제출 커널 |

## 근거
- v17 시작(12-07 03:52): (b″) LB 0.621이 기준 0.619를 넘음(R3, 사용자 결정 12-03). 띠 안(+0.4 SD)이라 '확실한 개선'은 아님. 같은 계열 8B 판독기(H9)를 같은 가중으로 더한 몫이 LB로도 플러스(약). 다음 커널(v16-H7 4B + 8B + 14B)은 (b″) 위에 쌓음.
- **S8 반성 5회(12-07 04:20)**: 처리량 — ① H2 둘째 측정 취소(R16), H7 커널에 긴 배치 쪼갬·OOM 대체를 넣고 H11 받은 뒤 1시간 안 push. ② H6 Mistral 실행 워커 띄움(H11 다음, 같은 VM 잇기, A100 가뭄 6h면 L4 2h). ③ Llama(v16-H5) Kaggle 경로: Kaggle Models `metaresearch/llama-3.1/transformers/8b`는 우리 계정 403(라이선스 미동의). 기본값: H5 끝나면 PC의 공식 가중치(HF 동의된 계정으로 받은 원본)를 서버로 옮겨 라이선스 사본과 함께 **우리 비공개 데이터셋**으로 올림(Llama 3.1 License 1.b 재배포 조건: 라이선스 사본·"Built with Llama" 표기). 사용자가 Kaggle에서 Llama 3.1 동의를 해 주면 그 경로가 더 간단. 규칙 R15·R16·R17·R14′는 spec_v17.md.
