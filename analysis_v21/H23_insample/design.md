# v21-H23 design: A의 다른 in-sample 머리 · 단계를 정직 OOF로 다시 맞추기 (PC 카드)

- 2026-12-13 03:2x KST. T1 v21-H23 (task task_92f29a755e09, dispatch ctx_27d5c6dee829). 상위 S1 ctx_e33261833b1a.
- 비교 기준(R18): **v21 = Av734p20**(LB 0.734). 대리 기준은 H16 카드 3과 같습니다. A 근사 L_A는 q14v5 · q8v5 · ll8v5 B0 정직 OOF 등가중이고, q8v5 몫 1/3은 A의 3 / 2 / 1 중 2/6과 같습니다.
- 근거: v21-H16 카드 3(117fe45)과 H18 안정성(STABLE)입니다. 둘 다 "train in-sample 특징에 맞춘 gauss 머리를 정직 OOF 특징에 다시 맞추면 오른다"를 보였습니다(q8v5, 쌓기 +0.0032).
- 외부 가중치: q8v5_f0..f4 어댑터는 `dhruvtibarewal/nlm-l24-adapters-v5`(Dhruv Tibarewal, MIT, Kaggle 판 id 12836595, A가 붙이는 그 판, sha = `analysis_v21/H16_pcprep/adapters_q8v5.sha256`)이고, 베이스는 Qwen/Qwen3-8B-Base(Apache-2.0)입니다. 이미 PC에 있어 받기는 0 B입니다.

## 1. A(Av734p20)에서 train으로 맞추는 머리 · 단계 전수 (사본 `analysis_v20/H19_av734/src/` 셀 8 · 10 · 13 ~ 36 읽음)

"in-sample" = 맞춤 입력이 **그 행으로 학습한 판독기의 특징**인 경우입니다. 그때 train 특징은 test 특징보다 깨끗합니다.

| # | 머리 · 단계 (셀) | 맞춤 입력 | in-sample? | A 무게 | PC 3060에서 OOF 특징? | 상태 |
|---|---|---|---|---|---|---|
| 1 | q8v5 gauss (infer.py `run_l24`, `gauss.fit(Ztr)`) | full 어댑터 train 특징 | **예** | 0.44 | 예(8B) | **H18 Av734oof 채점 중** |
| 2 | q14v5 gauss (같은 곳) | full 어댑터 train 특징 | **예** | 0.70 | fp16 17 GB > 12 GB | H20(Kaggle) · H21(PC 층 나눠 올리기) |
| 3 | **q8v5 plain 머리**(`heads.pt` plain, 어댑터 6벌 f0..f4 · full 각자 머리, test에서 6벌 평균) | 어댑터 학습 때 **같은 행으로 함께 학습** | **예** | **2.0**(L24 몫 최대급) | **예**(공개 fold 어댑터 5벌 · B0 OOF 있음) | **이 카드 P0** |
| 4 | q8v5 centered 머리(twin, 묶인 test 행) | 위와 같음(묶음 중심화 특징) | 예 | 2.0 × 0.35 | 예 | 3번 PASS 뒤(묶음 대리 필요) |
| 5 | q14v5 plain · centered 머리 | 위와 같음 | 예 | 3.0 · 3.0 × 0.35 | H20 · H21 특징을 그대로 씀(GPU 0) | 3번 PASS 뒤, H20/H21 특징 남기기 요청 |
| 6 | ll8v5 plain · centered 머리 | 위와 같음 | 예 | 1.0 · 0.35 | fold 어댑터는 공개(kaushik 참조). 다만 Llama-3.1-8B 베이스가 PC에 없음(16 GB, 게이트 라이선스) | 3번 PASS 뒤 |
| 7 | n14b_clean(OQ4 0.72 + N14B 0.28) · q25_14 · deb 머리 | 함께 학습 | 예(추정) | 2.5 · 1.0 · 1.0 | **공개 fold 어댑터 없음**, 14B | 못 함 |
| 8 | native q8(Qwen3-Embedding-8B 5 fold, 몫 0.40) | fold별 보정 json | 아니오(`outer_labels_used False`, fold 평균) | 0.40 | — | 해당 없음 |
| 9 | GSQ 27B | 학습된 머리, 다시 맞춤 없음 | — | 0.0325 | 27B | 해당 없음 |
| 10 | V1 PB-115 LR + LGB(셀 29) | GLM 베이스 우도(train으로 학습 안 함) | 아니오 | V1 | — | 해당 없음 |
| 11 | APEX Residual(셀 10 · 33) | 글 문체 특징 | 아니오 | 0.10 | — | 해당 없음(H16 1장 1.05 s) |
| 12 | CLM GPT 4-tag(셀 34 · 36, sanpier) | 외부 39개 데이터셋 LoRA(대회 train 안 씀, H12 design) → train 특징 정직, 머리는 교차 맞춤 | 아니오 | 0.5 | — | 해당 없음 |
| 13 | prefit core tfidf · svc · distort | — | — | 0 | — | 꺼짐 |
| 14 | Sinkhorn prior(train 클래스 수), PROMPT_LINK_MODEL(고정 계수) | 특징 맞춤 아님 | — | — | — | 해당 없음 |
| 15 | 블렌드 무게(w · twin · gauss · native_share · gsq_share) | 공개 저자 선택 | 모름 | — | — | R47 · R51로 닫음(블렌드 새 판) |

- 결론: in-sample 맞춤은 **L24 판독기 머리(gauss · plain · centered)에만** 있습니다. gauss 둘은 H18 · H20 · H21이 맡고 있습니다. 남은 것 가운데 PC에서 공개 fold 어댑터로 셀 수 있고 무게가 가장 큰 것은 **3번 q8v5 plain 머리**입니다.
- R51: 같은 구조 · 같은 출력 꼴입니다. `heads.pt`의 plain.weight · bias(18 × 32,768)만 바뀌고, 어댑터 · norms · featurize는 그대로입니다. 배포 때 6벌 heads.pt plain을 모두 같은 OOF 머리로 바꿉니다(사본 데이터셋 1개). test 계산은 같아서 R43 장부(V1 덮개)는 바뀌지 않습니다.

## 2. 카드 (E × p)

| 카드 | 가설 한 줄 | 바꾸는 요소 하나 | 기대 LB(조건부) | p | E × p |
|---|---|---|---|---|---|
| **H23-P q8v5 plain 머리 정직 OOF 맞춤** | 어댑터와 함께 in-sample로 학습한 plain 머리는 test(OOF 같은) 특징에 덜 맞는다 → OOF 특징에 다항 LR로 다시 맞추면 오름 | plain 머리 가중치(맞춤 입력 in-sample → OOF) | +0.002(−0.002 ~ +0.006) | 0.2 | **+0.0004** |

- 위험: 공동 학습한 머리는 LoRA와 함께 맞춰져 있습니다. 그래서 LR로 다시 맞추는 절차 자체가 손해일 수 있습니다. 대조 팔(같은 LR을 in-sample 특징에)로 이것을 가릅니다.

## 3. P0 (PC GPU, `run_pc23.sh` → `head_oof.py`) — 문턱은 결과 전 고정

- 특징: `analysis_v21/H16_pcprep/feats_q8.py` 그대로 씁니다(A featurize, keep 24, LAYERS 2 ~ 24, max_len 384, fp16, 비유한 배치는 bf16). q8v5_f0..f4 5벌 × train 2,699행 전부입니다.
- 대리(H16 카드 3 꼴): B0 fold k를 test로, f_k를 full로 봅니다. I = fold ≠ k 행, H = fold k 행입니다.
  - **기준** = f_k 자기 plain 머리 × f_k(H). 저장된 q8v5 B0 OOF 로짓이며, A의 머리와 같은 꼴입니다.
  - **후보** = 다항 LR(L2, 표준화를 머리에 접어 넣음, LBFGS 300)을 Zoof[I]에 맞춥니다. Zoof는 fold j 행이면 f_j 특징입니다. 그 머리를 f_k(H)에 씁니다. λ ∈ {0.001 … 3.0}(8개)는 I 안쪽 프롬프트 묶음 3-fold mean log-loss로 고릅니다.
  - **대조**(참고) = 같은 LR 절차를 in-sample Z_k[I]에 맞춥니다.
  - 스택 = L_A 안 q8v5 몫만 바꿉니다(L_A + (L_cand − L_q8) / 3).
- **관문 K0(코드 일치)**: 내 특징 × f_k heads plain의 argmax와 저장된 B0 OOF의 일치가 fold마다 ≥ 0.97이어야 합니다. 아니면 GATE_FAIL로 판정하지 않습니다.
- **PASS** = 스택 Δ(후보 − 기준) ≥ max(2 SD, +0.003) ∧ 묶음 bootstrap 95 % 구간 아래 > 0. `measure_h9.paired` 꼴로 2,699행 전부(행마다 한 번), 프롬프트 묶음 bootstrap 2,000번을 씁니다. **FAIL** = Δ ≤ 0. 그 사이는 **BUNDLE**입니다.
- 참고(판정에 안 씀): 머리 단독 Δ, 후보 − 대조(OOF 효과), 대조 − 기준(다시 맞춤 절차 효과), 확신도(스택 · 머리 평균 max-p, NLL).
- R54 가드(배포 때): 스택 평균 max-p 변화가 |0.03|을 넘으면, 배포 머리에 온도 하나만 둡니다(기준 머리의 평균 max-p에 맞춤).
- 대리의 한계(결과 전 적음): (1) A는 test에서 6벌 머리 평균을 쓰지만 대리는 한 벌씩입니다. 평균은 기준 · 후보에 같은 꼴로 들어가므로 Δ 부호는 옮겨진다고 봅니다(추정). 크기는 줄 수 있습니다. (2) Zoof[I]의 f_j는 fold k를 보고 학습했습니다(간접 누설, H16과 같음). (3) 후보 머리는 섞인 5벌 특징 공간에 맞추고 f_k 공간에 씁니다. 이것은 후보에 불리한 쪽입니다.
- 미결(예산 부족)은 해당 없습니다(학습 곡선 없음, 결정론 맞춤).

## 4. 자원 · 상한

- PC GPU: 특징 5벌 약 17 ~ 35분(H16 벌당 204 s) + LR 맞춤 약 280번(GPU, 각 1 ~ 3 s) 약 10 ~ 20분 → **약 0.5 ~ 1h**. 스크립트 상한은 시작부터 2.5h입니다(GPU 빔 기다림 ≤ 60분 포함). 승인은 3h입니다.
- PC 받기 0 B. 디스크는 특징 0.9 GB(df < 75 % 확인, 판정 뒤 지움)입니다. 서버 CPU는 smoke 몇 초뿐입니다(PC CPU에서 가짜 특징으로 smoke). Kaggle 0, 제출 0.
- 끝 표시: PC `out/v21/H23/run.log`의 `== H23 DONE <판정>` 또는 `== H23 FAIL: <까닭>`. 산출물은 `out/v21/H23/p0/{head_oof.json, feats_info.json, q8v5_oofplain_B0.npz, plain_head_oof_q8v5.npz}`입니다.

## 5. PASS 뒤 (S1 결정)

1. 배포: `plain_head_oof_q8v5.npz`(Zoof 2,699행 전부, λ는 B0 5-fold)를 q8v5 6벌 heads.pt plain에 넣은 어댑터 사본 데이터셋(약 0.7 GB)을 만들고, Av734oof(H18) 위에 AQ8V5 경로만 바꿉니다. R67 LB 탐침 1회. 문턱(그때 결과 전에 적음)은 H18 꼴입니다: ≥ 0.736 채택 · > 0.734면 v22 · ≤ 0.732 닫음. R48: H18 LB가 먼저입니다.
2. 같은 바꾸기를 q14v5(5번, H20/H21 OOF 특징 재사용, GPU 0)와 centered 머리(4번)로 넓힙니다.
- FAIL이면 L24 머리 다시 맞춤 계열(3 ~ 6번)을 닫습니다. gauss(1 · 2번)는 그대로 둡니다.
