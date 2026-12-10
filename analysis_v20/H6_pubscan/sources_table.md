| # | 노트북 (올린 이/slug) | 최신 판 | 12-08 06시 뒤 판(완료) | 라이선스 | 주장 점수(제목·첫 셀) | 근거: Kaggle 커널 best LB | 0.730 줄기 대비 바뀐 것 | 입력 수 | 커밋 실행 최대(h) |
|---|---|---|---|---|---|---|---|---|---|
| 1 | `aikhmelnytskyy/0-730-glm-queue-ramp-tiebreak-cl6-cl5` | v15 | 15 (12) | Apache 2.0 | 제목 0.730 | 0.730 | V8 스택 그대로 + 작은 판독기 cl6(Llama-3.2-3B)·cl5(4개) 형제 동률 깨기(차 < 0.3, 우리 p ≥ 0.7, 0.3 cl6 + 0.7 cl5), 입력 +3(49) | 49 | 1.41 GPU |
| 2 | `dennis6886/name-that-llm-glm-review-and-sibling-odds` | v14 | 5 (4) | Apache 2.0 | — | 0.730 | V22 ±2.5 가지 + 형제 margin 문턱을 GLM 지지 1.00 / 아니면 0.65(결정 층) | 46 | 0.01 GPU |
| 3 | `dhananjayk2609/name-that-llm-style-fingerprints-llm-ensemble` | v35 | 1 (1) | Apache 2.0 | — | 0.730 | 스타일 지문 설명 + part B = 공개 스택 그대로 실행(v27 V22 0.728, v32 frogness) | 46 | 0.10 GPU |
| 4 | `flexonafft/ntl-when-the-ensemble-disagrees` | v33 | 10 (9) | Apache 2.0 | — | 0.730 | Exp 89: GLM 우도 조정 크기를 우도 머리 확신도로 0.85~1.15배(결정 층) | 46 | 0.01 GPU |
| 5 | `ozertuu/0-730-residual-sibling-gating-pb115-hybrid` | v117 | 2 (2) | Apache 2.0 | 제목 0.730; 첫 셀 0.731+/0.730 | 0.730 | v114~117: PB-115 C 0.020·LGB5·alpha 0.50→0.62·mw 1.2·Sinkhorn 0.35(머리·결정 층) | 46 | 0.00 GPU |
| 6 | `ramprasadatluri/name-that-llm-multi-backbone-hybrid-ensemble` | v4 | 1 (1) | Apache 2.0 | 첫 셀 0.728/0.730/0.731+ | 0.730 | native-first Stage 1 + CPU 스타일 LGBM + PB-115 + 이웃 충돌(제목 목표 0.731+) | 47 | 0.10 GPU |
| 7 | `arbaazk/name-that-llm-apex-sota-705-grandmaster-ensemble` | v37 | 5 (1) | Apache 2.0 | — | 0.729 | hcluo8888 동의 가드 램프 + 프롬프트 밖 스타일 거부, 자체 학습 입력 3개(49) | 49 | 0.17 GPU |
| 8 | `ghazarosbarseghyan91/ntl-0730-queue-ramp` | v16 | 5 (5) | Apache 2.0 | 첫 셀 0.729 | 0.729 | 연구 노트 + 바닥판 v3 = kozykappa 0.731exp 바이트 사본(LB 0.729); v4·v5 다른 0.731 제목 사본 0.723·0.721 | 46 | 0.01 GPU |
| 9 | `haomingyang0629/ntl-0731-quotemask-20261207` | v2 | 0 (0) | Apache 2.0 | 첫 셀 0.730 | 0.729 | V8 + 따옴표 마스크(옛 판, 12-08 뒤 새 판 없음) | 46 | 0.00 GPU |
| 10 | `huanansu/ntl-dennis` | v1 | 1 (1) | Apache 2.0 | 첫 셀 0.730 | 0.729 | V8 + dennis 형제 odds 변형 | 46 | 0.01 GPU |
| 11 | `huanansu/ntl-xspaced` | v1 | 1 (1) | Apache 2.0 | 첫 셀 0.730 | 0.729 | V8 대조 변형 | 46 | 0.01 GPU |
| 12 | `jessiemccree/ntl724a-sibgate2-reh-a50` | v2 | 1 (1) | Apache 2.0 | 첫 셀 0.724 | 0.729 | 0.724 PB-115 판에서 한 값 바꾸기 격자(nshare·sink·svc4·gauss·pbramp·pb5seed·pbc020·reh300·sibgate2·poolbank) | 46 | 1.39 GPU |
| 13 | `mzishran/name-that-llm-the-actual-challenger` | v12 | 6 (1) | Apache 2.0 | 첫 셀 0.730/0.729/0.783 | 0.729 | V5.1 프롬프트 사이 구절 증거(결정 층), 입력 43 | 43 | 0.01 GPU |
| 14 | `ye070301/name-that-llm-w13-pb115-lineup-v7` | v23 | 16 (12) | Apache 2.0 | — | 0.729 | Stage-3 같은 프롬프트 묶음 안 헝가리안 유일 라벨 배정(TF-IDF 유사도 ≥ 0.92, 6~18 묶음) | 46 | 0.12 GPU |
| 15 | `ye070301/name-that-llm-w14-v16-glm-coverage-60` | v17 | 16 (16) | Apache 2.0 | — | 0.729 | V1 GLM 덮개 상한 55% → 60% | 46 | 0.01 GPU |
| 16 | `asteriospanoras/0-728-which-llms-look-alike-error-map-and-ideas` | v45 | 1 (1) | Apache 2.0 | 제목 0.728 | 0.728 | 오류 지도 + areebbb 0.730 lineup 코드 그대로 | 47 | 0.09 GPU |
| 17 | `bigbag1983/ntl-0730-forkd` | v1 | 1 (1) | Apache 2.0 | — | 0.728 | lightningv08 계열 사본 | 46 | 0.04 GPU |
| 18 | `elvisgem/ntl-0731-repro` | v1 | 1 (1) | Apache 2.0 | 첫 셀 0.730 | 0.728 | V8 + 형제 odds 문턱 0.8 → 0.6 | 46 | 0.01 GPU |
| 19 | `jessiemccree/ntl724a-pbramp3-reh-a50` | v1 | 1 (1) | Apache 2.0 | 첫 셀 0.724 | 0.728 | 0.724 PB-115 판에서 한 값 바꾸기 격자(nshare·sink·svc4·gauss·pbramp·pb5seed·pbc020·reh300·sibgate2·poolbank) | 46 | 1.58 GPU |
| 20 | `xiaohuab/ntl-0734x-compw0` | v1 | 1 (1) | Apache 2.0 | 첫 셀 0.730 | 0.728 | V8 + 둘째 타이포그래피(따옴표) 마스크(결정 층) | 46 | 0.01 GPU |
| 21 | `mobeenfatimah/0-730-qwen3-8-27b-pb115-54-feature-glm-vote` | v4 | 1 (1) | Apache 2.0 | 제목 0.730 | 0.727 | lightningv08 V22 계열 사본 | 46 | 0.01 GPU |
| 22 | `yiyanghhh/ntl-0-730-tiebreak-cl6-cl5-guarded` | v1 | 1 (1) | Apache 2.0 | 제목 0.730 | 0.727 | 위 tie-break 사본 + 가드 | 49 | 0.15 GPU |
| 23 | `yiyanghhh/ntl-0730-stack` | v1 | 1 (1) | Apache 2.0 | 첫 셀 0.730 | 0.727 | lightningv08 최신판 사본 | 46 | 0.01 GPU |
| 24 | `zhurunda/name-that-llm-k26-public-0730` | v2 | 0 (0) | Apache 2.0 | 첫 셀 0.730+/0.730 | 0.727 | lightningv08 V22 계열 사본 | 46 | 0.00 GPU |
| 25 | `zangty/ntl724a-pbramp3-reh-a50` | v1 | 1 (1) | Apache 2.0 | 첫 셀 0.724 | 0.726 | 0.724 PB-115 판에서 한 값 바꾸기 격자(nshare·sink·svc4·gauss·pbramp·pb5seed·pbc020·reh300·sibgate2·poolbank) | 46 | 1.46 GPU |
| 26 | `huanansu/ntl-mix20` | v1 | 1 (1) | Apache 2.0 | 첫 셀 0.730 | 0.725 | V8 대조(입력만 바꿈) 변형 | 46 | 0.01 GPU |
| 27 | `huanansu/ntl-sink28` | v1 | 1 (1) | Apache 2.0 | 첫 셀 0.730 | 0.725 | V8 Sinkhorn 0.28 | 46 | 0.01 GPU |
| 28 | `navigator63/ntl-repro730-pack` | v1 | 1 (1) | Apache 2.0 | 첫 셀 0.730 | 0.725 | 0.730 + V1 --pack(우리 A′와 같은 생각, 커널 best 0.725) | 46 | 0.01 GPU |
| 29 | `yiyanghhh/ntl-0-730-v26-guarded` | v3 | 3 (3) | Apache 2.0 | 제목 0.730; 첫 셀 0.730 | 0.724 | lightningv08 최신판(V22 + GPT 형제 보정, Qwen 동의 조건) 사본 | 46 | 0.01 GPU |
| 30 | `darkspaceqyf/ntl-0731` | v1 | 1 (1) | Apache 2.0 | 첫 셀 0.731+/0.730 | 0.723 | frogness 0.731+ 사본 | 46 | 0.09 GPU |
| 31 | `frogness/ntl-731-upgrade-fork` | v3 | 3 (3) | Apache 2.0 | 첫 셀 0.731+/0.730/0.731 | 0.723 | V8 + Guarded Bagged PB-115 + tanh/4 램프 감쇠 + 5-ban 따옴표 마스크(제목 0.731+) | 46 | 0.09 GPU |
| 32 | `kouxiang/ntl-r51-flexonafft-oof-calib-fork` | v1 | 1 (1) | Apache 2.0 | — | 0.723 | flexonafft Exp 82: 공개 L24 OOF로 맞춘 LR 보정 40% 섞기(결정 층), 입력 47 | 47 | 0.01 GPU |
| 33 | `zhurunda/name-that-llm-k27-public-0731` | v1 | 1 (1) | Apache 2.0 | 첫 셀 0.731+/0.730 | 0.723 | frogness 0.731+ 사본 | 46 | 0.10 GPU |
| 34 | `huanansu/ntl-oz` | v1 | 1 (1) | Apache 2.0 | 첫 셀 0.731+/0.730 | 0.722 | ozertuu v114 사본 | 46 | 0.10 GPU |
| 35 | `huanansu/ntl-sink35` | v1 | 1 (1) | Apache 2.0 | 첫 셀 0.730 | 0.722 | V8 Sinkhorn 0.35 | 46 | 0.01 GPU |
| 36 | `xiewenwei29/name-that-llm-w13-margin-veto` | v4 | 2 (2) | Apache 2.0 | 첫 셀 0.730 | 0.722 | kozykappa 줄기 사본 + margin veto 연구 | 46 | 0.07 GPU |
| 37 | `xiewenwei29/name-that-llm-w14-public-code` | v1 | 1 (1) | Apache 2.0 | 첫 셀 0.730 | 0.722 | kozykappa 줄기 사본 | 46 | 0.01 GPU |
| 38 | `huanansu/ntl-sink32` | v1 | 1 (1) | Apache 2.0 | 첫 셀 0.730 | 0.721 | V8 Sinkhorn 0.32 | 46 | 0.01 GPU |
| 39 | `jessiemccree/ntl724a-nshare55-a50` | v1 | 1 (1) | Apache 2.0 | 첫 셀 0.724 | 0.718 | 0.724 PB-115 판에서 한 값 바꾸기 격자(nshare·sink·svc4·gauss·pbramp·pb5seed·pbc020·reh300·sibgate2·poolbank) | 46 | 0.17 GPU |
| 40 | `zangty/ntl724a-nshare25-a50` | v2 | 1 (1) | Apache 2.0 | 첫 셀 0.724 | 0.716 | 0.724 PB-115 판에서 한 값 바꾸기 격자(nshare·sink·svc4·gauss·pbramp·pb5seed·pbc020·reh300·sibgate2·poolbank) | 46 | 0.12 GPU |
| 41 | `ozertuu/llm-dual-embedding-lora-qwen3-8-27b-gsq` | v77 | 1 (1) | Apache 2.0 | — | 0.684 | 0.684 옛 계열 재실행(입력 33) | 33 | 0.00 GPU |
| 42 | `navigator63/ntl-qwen38-27b-reader-evidence` | v1 | 1 (1) | Apache 2.0 | 첫 셀 0.711 | 0.648 | 27B Run 6A-closest fold0 어댑터 하나만(혼자 LB 0.648, fold0 정직 BA 0.711) | 7 | 0.07 GPU |
| 43 | `andreshzapke/qwen3-lora-checkpoint-inference-submission` | v18 | 18 (6) | Apache 2.0 | — | 0.430 | 자체 Qwen3 LoRA·스타일 연구(0.43 줄) | 2 | 0.04 TPU |
| 44 | `andreshzapke/qwen3-lora-classifier-train-from-scratch` | v32 | 4 (3) | Apache 2.0 | — | 0.426 | 자체 Qwen3 LoRA·스타일 연구(0.43 줄) | 3 | 3.25 GPU |
| 45 | `gaoyingbo/identify-llm` | v33 | 3 (2) | Apache 2.0 | — | 0.426 | 0.730 줄기 아님(자체·연습) | 4 | 0.73 GPU |
| 46 | `juna1013/name-that-llm-debert` | v17 | 14 (9) | Apache 2.0 | — | 0.422 | 0.730 줄기 아님(자체·연습) | 1 | 1.04 GPU |
| 47 | `quydoanm/who-s-that-llm` | v5 | 5 (5) | Apache 2.0 | — | 0.418 | 0.730 줄기 아님(자체·연습) | 0 | 0.99 CPU |
| 48 | `hmnshudhmn24/name-that-llm` | v2 | 2 (2) | Apache 2.0 | — | 0.356 | 0.730 줄기 아님(자체·연습) | 0 | 0.04 CPU |
| 49 | `hansleestahl/name-that-llm-v24a-w14-claude-gate` | v1 | 1 (1) | Apache 2.0 | — | 0.350 | CPU 게이트 판(0.35 줄) | 0 | 0.71 CPU |
| 50 | `salmankhan81611/notebook877d7f13f1` | v5 | 1 (1) | Apache 2.0 | — | 0.304 | 0.730 줄기 아님(자체·연습) | 2 | 0.09 GPU |
| 51 | `afantihust/ntl-0730-canonical-fork` | v1 | 1 (1) | Apache 2.0 | 첫 셀 0.730 | 없음(제출 연결 없음) | lightningv08 최신판 사본 | 46 | 0.01 GPU |
| 52 | `aikhmelnytskyy/name-that-llm-build-pool-publicv2` | v2 | 2 (2) | Apache 2.0 | — | 없음(제출 연결 없음) | 공개 데이터로 풀 짓기(CPU) | 46 | 0.37 CPU |
| 53 | `aikhmelnytskyy/name-that-llm-cl5-selected-tpu-public` | v3 | 3 (3) | Apache 2.0 | — | 없음(제출 연결 없음) | cl5 작은 판독기 5개 TPU 5-fold 학습 | 1 | 0.00 TPU |
| 54 | `aikhmelnytskyy/name-that-llm-cl6-llama3b-lora24-tpu-public` | v2 | 2 (2) | Apache 2.0 | — | 없음(제출 연결 없음) | cl6 Llama-3.2-3B LoRA24 TPU 5-fold 학습(OOF 0.593) | 1 | 0.00 TPU |
| 55 | `andreshzapke/dataset-inspection-and-shared-split` | v1 | 1 (1) | Apache 2.0 | — | 없음(제출 연결 없음) | 자체 Qwen3 LoRA·스타일 연구(0.43 줄) | 1 | 0.02 CPU |
| 56 | `andreshzapke/probability-ensemble` | v3 | 3 (3) | Apache 2.0 | — | 없음(제출 연결 없음) | 자체 Qwen3 LoRA·스타일 연구(0.43 줄) | 3 | 0.01 CPU |
| 57 | `andreshzapke/qwen3-lora-classifier-train-from-checkpoint` | v24 | 24 (3) | Apache 2.0 | — | 없음(제출 연결 없음) | 자체 Qwen3 LoRA·스타일 연구(0.43 줄) | 3 | 5.36 GPU |
| 58 | `andreshzapke/stacking-training-and-live-submission` | v3 | 3 (0) | Apache 2.0 | — | 없음(제출 연결 없음) | 자체 Qwen3 LoRA·스타일 연구(0.43 줄) | 5 | 0.30 GPU |
| 59 | `andreshzapke/stylometric-classification` | v1 | 1 (1) | Apache 2.0 | — | 없음(제출 연결 없음) | 자체 Qwen3 LoRA·스타일 연구(0.43 줄) | 1 | 0.49 CPU |
| 60 | `andreshzapke/which-qwen-layer-combination-performs-best` | v3 | 3 (1) | Apache 2.0 | — | 없음(제출 연결 없음) | 자체 Qwen3 LoRA·스타일 연구(0.43 줄) | 3 | 2.04 GPU |
| 61 | `andreshzapke/which-qwen-layer-contains-the-most-information` | v3 | 3 (1) | Apache 2.0 | — | 없음(제출 연결 없음) | 자체 Qwen3 LoRA·스타일 연구(0.43 줄) | 4 | 0.74 GPU |
| 62 | `arbaazk/name-that-llm-q14-two-stage-qlora-v2` | v1 | 1 (1) | Apache 2.0 | — | 없음(제출 연결 없음) | Qwen3-14B-Base 2단 NF4 QLoRA 이어 학습(10.6h): plain OOF 0.5601, k18 결합 0.6602 | 9 | 10.58 GPU |
| 63 | `arbaazk/name-that-llm-qwen3-embed-8b-trainer` | v1 | 1 (1) | Apache 2.0 | — | 없음(제출 연결 없음) | Qwen3-Embedding-8B 2단 QLoRA 학습(7.2h): plain OOF 0.5246, k18 결합 0.6290 | 8 | 7.18 GPU |
| 64 | `bigbag1983/ntl-0730-forkc` | v1 | 1 (1) | Apache 2.0 | — | 없음(제출 연결 없음) | ozertuu v110 사본(셋째 추첨) | 46 | 0.11 GPU |
| 65 | `hansleestahl/name-that-llm-v24-dual-column-gate` | v1 | 1 (1) | Apache 2.0 | — | 없음(제출 연결 없음) | CPU 게이트 판(0.35 줄) | 0 | 1.35 CPU |
| 66 | `hansleestahl/name-that-llm-v24c-w34-dual-gate` | v1 | 1 (1) | Apache 2.0 | — | 없음(제출 연결 없음) | CPU 게이트 판(0.35 줄) | 0 | 1.22 CPU |
| 67 | `hansleestahl/name-that-llm-v24d-triple-gate` | v1 | 1 (1) | Apache 2.0 | — | 없음(제출 연결 없음) | CPU 게이트 판(0.35 줄) | 0 | 1.31 CPU |
| 68 | `hansleestahl/name-that-llm-v24e-w11-dual-gate` | v1 | 1 (1) | Apache 2.0 | — | 없음(제출 연결 없음) | CPU 게이트 판(0.35 줄) | 0 | 1.27 CPU |
| 69 | `huang70/67canteen` | v2 | 2 (2) | Apache 2.0 | — | 없음(제출 연결 없음) | 위와 같은 계열 학습(6.1h) | 1 | 6.12 GPU |
| 70 | `jessiemccree/ntl724a-gauss-n14b-a50` | v1 | 1 (1) | Apache 2.0 | 첫 셀 0.724 | 없음(제출 연결 없음) | 0.724 PB-115 판에서 한 값 바꾸기 격자(nshare·sink·svc4·gauss·pbramp·pb5seed·pbc020·reh300·sibgate2·poolbank) | 46 | 0.12 GPU |
| 71 | `jessiemccree/ntl724a-pb5seed-reh-a50` | v2 | 2 (2) | Apache 2.0 | 첫 셀 0.724 | 없음(제출 연결 없음) | 0.724 PB-115 판에서 한 값 바꾸기 격자(nshare·sink·svc4·gauss·pbramp·pb5seed·pbc020·reh300·sibgate2·poolbank) | 46 | 1.48 GPU |
| 72 | `jessiemccree/ntl724a-pbc020-reh-a50` | v2 | 2 (2) | Apache 2.0 | 첫 셀 0.724 | 없음(제출 연결 없음) | 0.724 PB-115 판에서 한 값 바꾸기 격자(nshare·sink·svc4·gauss·pbramp·pb5seed·pbc020·reh300·sibgate2·poolbank) | 46 | 1.48 GPU |
| 73 | `jessiemccree/ntl724a-poolbank-a50` | v1 | 1 (1) | Apache 2.0 | 첫 셀 0.724 | 없음(제출 연결 없음) | 0.724 PB-115 판에서 한 값 바꾸기 격자(nshare·sink·svc4·gauss·pbramp·pb5seed·pbc020·reh300·sibgate2·poolbank) | 48 | 0.14 GPU |
| 74 | `jessiemccree/ntl724a-reh300-a50` | v1 | 1 (1) | Apache 2.0 | 첫 셀 0.724 | 없음(제출 연결 없음) | 0.724 PB-115 판에서 한 값 바꾸기 격자(nshare·sink·svc4·gauss·pbramp·pb5seed·pbc020·reh300·sibgate2·poolbank) | 46 | 1.57 GPU |
| 75 | `jessiemccree/ntl724a-sink35-a50` | v1 | 1 (1) | Apache 2.0 | 첫 셀 0.724 | 없음(제출 연결 없음) | 0.724 PB-115 판에서 한 값 바꾸기 격자(nshare·sink·svc4·gauss·pbramp·pb5seed·pbc020·reh300·sibgate2·poolbank) | 46 | 0.18 GPU |
| 76 | `jessiemccree/ntl724a-svc4-a50` | v1 | 1 (1) | Apache 2.0 | 첫 셀 0.724 | 없음(제출 연결 없음) | 0.724 PB-115 판에서 한 값 바꾸기 격자(nshare·sink·svc4·gauss·pbramp·pb5seed·pbc020·reh300·sibgate2·poolbank) | 46 | 0.15 GPU |
| 77 | `jessiemccree/ntl724a-svc4pool-a50` | v1 | 1 (1) | Apache 2.0 | 첫 셀 0.724 | 없음(제출 연결 없음) | 0.724 PB-115 판에서 한 값 바꾸기 격자(nshare·sink·svc4·gauss·pbramp·pb5seed·pbc020·reh300·sibgate2·poolbank) | 46 | 0.14 GPU |
| 78 | `knightfork/name-that-llm-balanced-accuracy-toolkit` | v1 | 1 (1) | Apache 2.0 | — | 없음(제출 연결 없음) | 0.730 줄기 아님(자체·연습) | 0 | 0.01 CPU |
| 79 | `leoprovorov/better-call-pool-0-730-pinned` | v23 | 5 (4) | Apache 2.0 | 제목 0.730; 첫 셀 0.730 | 없음(제출 연결 없음) | V22 바이트 사본 + Open Pool 판 20 고정(비공개 사본), GLM 조각 jinghengwu — 우리 Av20c와 같은 생각 | 46 | 0.05 GPU |
| 80 | `masumhuq/ntl-consensus-fork-1207` | v1 | 0 (0) | Apache 2.0 | 첫 셀 0.731+/0.730 | 없음(제출 연결 없음) | ozertuu v114 사본 | 46 | 0.00 GPU |
| 81 | `meganagibator228/namethatllm` | v7 | 1 (0) | Apache 2.0 | — | 없음(제출 연결 없음) | 0.730 줄기 아님(자체·연습) | 1 | 0.17 CPU |
| 82 | `navigator63/ntl-kimi-ystsuji-probe` | v1 | 1 (1) | Apache 2.0 | — | 없음(제출 연결 없음) | CPU 탐침: ystsuji 행이 Kimi만 돕나 | 1 | 0.05 CPU |
| 83 | `navigator63/ntl-openpool-v20-effect` | v2 | 2 (2) | Apache 2.0 | — | 없음(제출 연결 없음) | CPU 탐침: 풀 판 19 vs 20 TF-IDF SVC | 1 | 0.16 CPU |
| 84 | `navigator63/ntl-qwen38-27b-fold0-oof` | v1 | 1 (1) | Apache 2.0 | 첫 셀 0.711 | 없음(제출 연결 없음) | 위 어댑터로 fold0 540행 OOF 로짓 내기 | 7 | 0.15 GPU |
| 85 | `orel1986/auto-name-that-0-730-qwen3-8-27b-20261209` | v1 | 1 (1) | Apache 2.0 | 첫 셀 0.730 | 없음(제출 연결 없음) | lightningv08 최신판 사본 | 46 | 0.01 GPU |
| 86 | `qiuzilang/67canteen` | v10 | 10 (2) | Apache 2.0 | — | 없음(제출 연결 없음) | Qwen3.8-27B 52층 FullTwin 학습 전용(6.5h) | 3 | 6.47 GPU |
| 87 | `rakiyayusufmaina/2nd-s-scon-lora` | v3 | 3 (1) | Apache 2.0 | — | 없음(제출 연결 없음) | 0.730 줄기 아님(자체·연습) | 9 | 1.08 GPU |
| 88 | `rikuraito/feature-engineering-among-model` | v1 | 1 (1) | Apache 2.0 | — | 없음(제출 연결 없음) | 0.730 줄기 아님(자체·연습) | 0 | 0.02 CPU |
| 89 | `rikuraito/feature-engineering-lightgbm` | v3 | 3 (3) | Apache 2.0 | — | 없음(제출 연결 없음) | 0.730 줄기 아님(자체·연습) | 0 | 0.03 CPU |
| 90 | `serzhharutyunyan777/name-that-llm-starter-notebook` | v5 | 5 (1) | Apache 2.0 | — | 없음(제출 연결 없음) | 옛 Apex 계열 시작 노트북(입력 38) | 38 | 0.24 GPU |
| 91 | `souhardyatalukdar/ntl-data-prep` | v3 | 0 (0) | Apache 2.0 | — | 없음(제출 연결 없음) | 0.730 줄기 아님(자체·연습) | 11 | 0.00 CPU |
| 92 | `souvikdbiswas/ntl-0731-pb115-byod` | v1 | 1 (1) | Apache 2.0 | 첫 셀 0.731+/0.730 | 없음(제출 연결 없음) | ozertuu v114 사본(BYOD 이미지) | 46 | 0.10 GPU |
| 93 | `souvikdbiswas/ntl-0731-pb115-gated` | v1 | 1 (1) | Apache 2.0 | 첫 셀 0.731+/0.730 | 없음(제출 연결 없음) | ozertuu v114 사본 | 46 | 0.11 GPU |
| 94 | `souvikdbiswas/ntl-0731-sota-cv` | v1 | 1 (1) | Apache 2.0 | 첫 셀 0.731+/0.730/0.731 | 없음(제출 연결 없음) | frogness 0.731+ 사본 | 46 | 0.09 GPU |
| 95 | `souvikdbiswas/ntl-probe-img-byod` | v1 | 1 (1) | Apache 2.0 | — | 없음(제출 연결 없음) | 이미지 탐침(입력 0) | 0 | 0.02 CPU |
| 96 | `souvikdbiswas/ntl-probe-img-std` | v1 | 1 (1) | Apache 2.0 | — | 없음(제출 연결 없음) | 이미지 탐침(입력 0) | 0 | 0.01 CPU |
| 97 | `souvikdbiswas/ntl-probe-t3` | v1 | 1 (1) | Apache 2.0 | 첫 셀 0.731+/0.730 | 없음(제출 연결 없음) | ozertuu v114 사본(탐침) | 46 | 0.16 CPU |
| 98 | `takahirookayama/ntl-0721-prefixc` | v3 | 3 (1) | Apache 2.0 | 첫 셀 0.720/0.721 | 없음(제출 연결 없음) | 0.716~0.721 계열 연구(prefixC) | 48 | 0.14 GPU |
| 99 | `xiewenwei29/name-that-llm-w13-analysis` | v3 | 1 (1) | Apache 2.0 | — | 없음(제출 연결 없음) | 0.730 줄기 아님(자체·연습) | 0 | 0.01 CPU |
| 100 | `zangty/ntl724a-gauss-n14b-a50` | v1 | 1 (1) | Apache 2.0 | 첫 셀 0.724 | 없음(제출 연결 없음) | 0.724 PB-115 판에서 한 값 바꾸기 격자(nshare·sink·svc4·gauss·pbramp·pb5seed·pbc020·reh300·sibgate2·poolbank) | 46 | 0.14 GPU |
| 101 | `zangty/ntl724a-pb5seed-reh-a50` | v1 | 1 (1) | Apache 2.0 | 첫 셀 0.724 | 없음(제출 연결 없음) | 0.724 PB-115 판에서 한 값 바꾸기 격자(nshare·sink·svc4·gauss·pbramp·pb5seed·pbc020·reh300·sibgate2·poolbank) | 46 | 1.30 GPU |
| 102 | `zangty/ntl724a-pbc020-reh-a50` | v1 | 1 (1) | Apache 2.0 | 첫 셀 0.724 | 없음(제출 연결 없음) | 0.724 PB-115 판에서 한 값 바꾸기 격자(nshare·sink·svc4·gauss·pbramp·pb5seed·pbc020·reh300·sibgate2·poolbank) | 46 | 1.50 GPU |
| 103 | `zangty/ntl724a-poolbank-a50` | v1 | 1 (1) | Apache 2.0 | 첫 셀 0.724 | 없음(제출 연결 없음) | 0.724 PB-115 판에서 한 값 바꾸기 격자(nshare·sink·svc4·gauss·pbramp·pb5seed·pbc020·reh300·sibgate2·poolbank) | 48 | 0.12 GPU |
| 104 | `zangty/ntl724a-reh300-a50` | v1 | 1 (1) | Apache 2.0 | 첫 셀 0.724 | 없음(제출 연결 없음) | 0.724 PB-115 판에서 한 값 바꾸기 격자(nshare·sink·svc4·gauss·pbramp·pb5seed·pbc020·reh300·sibgate2·poolbank) | 46 | 1.30 GPU |
| 105 | `zangty/ntl724a-sink35-a50` | v1 | 1 (1) | Apache 2.0 | 첫 셀 0.724 | 없음(제출 연결 없음) | 0.724 PB-115 판에서 한 값 바꾸기 격자(nshare·sink·svc4·gauss·pbramp·pb5seed·pbc020·reh300·sibgate2·poolbank) | 46 | 0.15 GPU |
| 106 | `zangty/ntl724a-svc4-a50` | v1 | 1 (1) | Apache 2.0 | 첫 셀 0.724 | 없음(제출 연결 없음) | 0.724 PB-115 판에서 한 값 바꾸기 격자(nshare·sink·svc4·gauss·pbramp·pb5seed·pbc020·reh300·sibgate2·poolbank) | 46 | 0.16 GPU |
| 107 | `zangty/ntl724a-svc4pool-a50` | v1 | 1 (1) | Apache 2.0 | 첫 셀 0.724 | 없음(제출 연결 없음) | 0.724 PB-115 판에서 한 값 바꾸기 격자(nshare·sink·svc4·gauss·pbramp·pb5seed·pbc020·reh300·sibgate2·poolbank) | 46 | 0.13 GPU |
| 108 | `zhurunda/name-that-llm-k28-public-0730` | v1 | 1 (1) | Apache 2.0 | 첫 셀 0.730 | 없음(제출 연결 없음) | mathleteutd V8 깨끗한 재현 + 동반 5-fold OOF 데이터셋 | 46 | 0.01 GPU |
