# v21-H85 PC 밤샘 큰 판독기: Gemma-2-9B NF4 LoRA 18-way, 정직 5 fold OOF — design (결과 전)

- **R84 (a) E × p(LB) ≈ +0.0014**:
  - 성공(PASS) 때 Bn 위 nested Δ는 약 +0.009로 봅니다. LB로는 약 +0.0045입니다(대리 → LB 비 0.5, 추정).
  - p(PASS)는 약 0.3으로 봅니다. 근거는 공개 richardyliu `gemma2_9b_v5` 18-way OOF입니다(H80 측정: 단독 0.6457, Bn 위 +0.0067 [−0.0019, +0.0145], 2 SD 0.0086 → 묶음). 같은 계열 · 크기에서 문턱 바로 아래였습니다.
- **R84 (b) 검정력 줄**: 기대 대리 Δ +0.006 / 2 SD 약 0.0086 ≈ **0.7**.
- PC(무료) 줄이라 R84 'PC는 채움, E × p 큰 순'을 따릅니다. 띄우는 것은 S1입니다(오케스트레이터 23:33, R10: 5 fold 큰 판독기 32h째 0개).
- 가설 한 줄: A 입력에 없는 계열(Google **Gemma-2**) 베이스로 우리 손으로 학습한 18-way 판독기가 있습니다. 이 판독기의 정직 5 fold OOF를 Bn에 nested로 더하면 2 SD 넘게 오릅니다. 근거는 셋입니다.
  - 토크나이저와 사전학습 자료가 Qwen · GLM · OLMo · Kimi · DeBERTa와 다릅니다.
  - Gemma와 Gemini는 같은 회사이고 토크나이저 계열도 같습니다. Cq에서 남은 손실이 가장 큰 칸은 Gemini(0.063)입니다.
  - 공개 Gemma-2-9B OOF의 err φ는 0.500으로, Qwen 판독기(0.49 ~ 0.51)와 비슷하게 낮습니다.
- 바꾸는 요소 하나: **판독기 베이스 계열**. 학습 틀은 우리 L24 꼴 LoRA 분류(H77 코드 계열)입니다.
- **외부 가중치**: `google/gemma-2-9b` 공식 사전학습 base, rev `33c193028431c2fde6c6e51f29e6f17b60cbfac6`. Gemma Terms of Use(HF gated, PC 토큰 승인 200 확인)를 따릅니다. 조각 1 ~ 5/8의 sha256은 HF LFS 값입니다(`run_pc85.sh`에 박음). 남이 학습한 가중치 · 어댑터는 쓰지 않습니다.
- 비교 기준 줄(R18): **v21 = Av734p20(`ntl-v20-h19-av734p20` v1, LB 0.734)**.
  - 대리 바탕은 R78 A 눈금 **Bn = log_softmax(B/3)**(BA 0.7109, 주 입력)입니다.
  - 겹침 가드 Bnl은 Bn + nested `lora24_public`입니다(H80과 같음).
  - Cq(0.7302)는 참고로만 적습니다.
- **R79 해당 없음**: 행마다 따로 점수를 매기는 판독기이고, 묶음 특징 · 묶음 구조 가정이 없습니다.
- **R73 grep**(hypotheses_v20 · v21, `d8f00bc` 기준): Gemma 무리 안 닫힌 줄은 아래와 같고, **우리가 학습한 Gemma 18-way LoRA 판독기 줄은 없습니다**.

  | 줄 | 내용 | 결과 |
  |---|---|---|
  | v20-H9 K3 | 공개 Gemma Run 5A OOF | 닫음 |
  | v21-H28 | 같은 회사 우도 Gemma→Gemini | −0.0004, 닫음 |
  | v21-H80 `ay_g4deep` | 공개 frozen Gemma-4-12B | FAIL |
  | v21-H80 `rl_gemma2_9b_v5` | 공개, LICENSE 없음 → 진단만 | 묶음 +0.0067 |

  Llama(v16-H5 0.6379, nested +0.0007)와 Mistral-7B(v16-H6, −0.0037)는 v18 기준 위에서 이미 잰 계열이라 고르지 않았습니다.

## 1. 베이스 고르기
| 후보 | 고름 | 까닭 |
|---|---|---|
| **Gemma-2-9B** | **예** | 우리가 학습한 판독기 0개(새 계열). 공개 같은 꼴 OOF가 Bn +0.0067로 가장 가까운 사전 증거. Kaggle Models에 공식 판이 있음(Kaggle 길) |
| Gemma-3-12B | 아니오 | 다중 모달 `Gemma3ForConditionalGeneration` 꼴이라 글 몸통만 읽는 길이 새 코드. 12B는 밤 10h 안 5 fold가 빠듯함 |
| Mistral-Nemo-12B | 아니오 | v18-H1 L4 36.9 %에서 멈춤(전달 위험). 같은 Mistral 계열 7B가 v16-H6 −0.0037 |
| Llama-3.1-8B | 아니오 | v16-H5 5 fold 있음(nested +0.0007), 공개 ab_ll8 Bn −0.0052 |

## 2. 자료 (서버 CPU `make_h85.py`, 로그 `logs/make_h85.log`)
- **Stage 1 = Open Pool 표본**입니다. 모든 fold에 대해 정직하도록 만들었고, train.csv 행은 0입니다.
  - 원본: `data/open-pool/ntl_open_pool.parquet`(md5 `10d1c13b…`, PC에도 같은 파일).
  - 거르기(결과 전): `flag_near_train_prompt` · `flag_train_prompt_regen` 아님, `max_cos_train` < 0.30, KB 프록시 두 깃발 아님(금지), `flag_gemini37_routing_risk` 아님, ystsuji 출처 아님(R52), 30 ~ 300단어, train · test 글과 정규화 일치 0, 중복 0.
  - 남은 행 143,070 가운데 **라벨당 2,500행씩 45,000행**(seed 85)을 뽑았습니다.
  - 행 순서는 라벨을 번갈아 놓았습니다. 그래서 어느 앞부분을 잘라도 라벨이 고릅니다(시간 맞춤이 앞부분만 씀).
  - 라벨당 마지막 50행(900행)은 pool dev(감시용)입니다.
  - `out/v21/H85/data/h85_s1.parquet` sha256 `ccfbf79f…e31d1136`. 23:4x에 PC로 push했고 sha256 일치를 확인했습니다.
- **Stage 2 = train.csv, B0 prompt 묶음 fold**입니다.
  - fold 파일은 `out/v20/H7/kaushik_ref/judge_q8v5/q8v5_oof_B0.npz`(sha256 `299bdef9…`)입니다. A 판독기 정직 OOF가 쓰는 v19 · v20 fold 파일 그대로입니다.
  - `cq_base` fold와 같고(assert), 묶음이 fold를 넘는 prompt는 0, fold 크기는 540 / 539 / 540 / 540 / 540입니다.
  - fold k 모델은 fold ≠ k 행만 학습합니다. 누수는 0입니다.

## 3. 학습 (PC 3060, `h85_train.py` · `run_pc85.sh`)
- **몸통**: Gemma-2-9B 앞 **26 / 42층**(L24 / 36 판독기 깊이 비율 0.67에 가깝게 0.62; 받기 승인 25 GB 안에 들도록 — 26층까지가 조각 1 ~ 5에 다 있음, 287 열쇠 확인).
  - nf4 double quant, compute bf16. 주의(attention)는 **eager**입니다(Gemma-2 softcapping).
  - BOS를 붙입니다. max_len 512, 오른쪽 padding.
  - 마지막 RMSNorm 척도는 0으로 둡니다(= 순수 RMS norm). 그 척도는 42층 출력용이고, 그 텐서가 든 조각 8은 받지 않습니다(**조각 1 ~ 5만, 24.66 GB**). 걸러 낸 index로 읽습니다(v18-H1 Nemo 선례).
- **LoRA**: r 16 / α 32 / dropout 0.05, q · k · v · o 26층(104개, fp32, H77 자기 코드).
- **머리**: 가림 평균 풀링 → fp32 Linear(3584, 18). CE, 라벨 스무딩 0.05. AdamW(wd 0.01), clip 1.0, bf16 autocast, gradient checkpointing, seed 85.
- **H77 교훈 기본값**: **bs 4**, warmup 5 % 뒤 **선형 lr 축소**(cosine 아님). WSL GPU mapping 오류를 피하려는 것입니다.
- **Stage 1**(공유):
  - lr 1e-4 · 머리 5e-4. pool 표본을 저장 순서대로, 최대 1 epoch(11,025스텝) 돌립니다.
  - **시간 맞춤**: 20스텝 뒤 s/스텝을 잽니다. 스텝 수 = min(1 epoch, (540분 − 지난 시간 − Stage 2 · 점수 추정 − 15분 여유) / s/스텝)이고, 최소 1,500스텝입니다.
  - **점검 다섯**(12.5 · 25 · 50 · 75 · 100 %): train.csv 고정 감시 900행(라벨당 50, seed 85) 18-way BA와 pool dev 900행 BA를 잽니다. Stage 1은 train.csv를 보지 않으므로 감시 900행도 정직합니다.
  - **R1′ 곡선 출구**: 50 % 점 BA < 12.5 % 점 BA + 0.04이면 Stage 1을 거기서 끝냅니다. Stage 2는 그대로 돕니다.
  - 끝 산출: `s1_lora_head.pt`. 그리고 Stage-1 판독기로 train.csv 2,699행 전부를 매긴 `s1_train_logits.npz`(train 행 0 학습 → 정직 참고 줄)입니다.
- **Stage 2**(fold마다):
  - Stage-1 가중치에서 새 AdamW로 시작합니다. lr 5e-5 · 머리 2.5e-4, fold ≠ k 행(약 2,159)을 **2 epoch**(1,080스텝) 돌립니다. perm seed는 85 + k(+100 · epoch)입니다.
  - 점검은 50 % · 100 %(fold k 검증 BA18)입니다. 늘 마지막 가중치를 씁니다.
  - fold k 행을 점수 매겨 `fold{k}.npz` + `fold{k}_lora_head.pt`(약 48 MB)로 둡니다. 다섯이 모두 있으면 `h85_oof.npz`를 만듭니다.
- **밤에 끊길 때**: 다시 띄우면 받기를 건너뛰고(`.h85_ready`), Stage 1 끝 가중치가 있으면 Stage 1도 건너뜁니다. 끝난 fold도 건너뜁니다. Stage 1 도중에 끊기면 Stage 1부터 다시입니다(같은 무작위 초기값 `init_w.pt`). 점검 때마다 `s1_ckpt_w.pt`(가중치만, 진단용)를 남깁니다.
- **시간(추정)**:

  | 단계 | 분 | 셈 |
  |---|---|---|
  | 받기 | 10 ~ 40 | GPU 아님 |
  | 적재 | 약 5 | — |
  | Stage 2 | 약 150 | 5 × 1,080스텝 × 약 1.4 s(H77 Qwen3-8B L24 bs 4 실측 1.03 ~ 1.4 s × 26 / 24층 × 길이) |
  | 점수 | 약 15 | — |
  | Stage 1 | 나머지 약 350 | 약 15,000스텝 ≈ 1 epoch 이상이면 1 epoch에서 멈춤 |

  - GPU 합은 **약 9h 이하**로 봅니다(시간 맞춤 상한 540분, 단단한 끝 590분).
- **디스크**: 지금 df 70 %(246 G 중 162 G)입니다. 받기 뒤 df가 75 % 이상이 될 것 같으면, `run_pc85.sh`가 **`/home/linux/jw/models/Qwen3.8-27B-bnb-4bit`(19 G)를 먼저 지우고 크기를 run.log에 적습니다**(S1 승인).
  - 계산: 162 + 24.7 = 186.7 G → 76 %이므로 지웁니다. 지운 뒤 약 68 %입니다.
  - 출력 · 가중치는 약 0.3 GB입니다.

## 4. 판정 (`judge_h85.py`, 결과 전 고정; nested · g3 · paired는 H80 줄 그대로)
- 주 줄: `h85_oof.npz`(5 fold 정직)의 log_softmax를 Bn에 nested로 더합니다. 격자는 0 ~ 3 / 0.05이고, 바깥 fold k마다 fold ≠ k에서 BA로 w를 고릅니다.
- 판정은 위에서부터 차례로 적용합니다.

  | 판정 | 조건 |
  |---|---|
  | **PASS** | Bn 위 nested Δ ≥ **2 SD** ∧ 95 % 아래 끝 > 0 ∧ Bnl 위 Δ > 0 ∧ G3 ρ ≥ 0.5 ∧ 단독 BA ≤ 0.76(누수 가드) |
  | **미결(예산 부족)** | PASS가 아니고, Stage 1 감시 BA 곡선의 마지막 1/4(75 → 100 %) 오름 > +0.02 |
  | **묶음** | 그 밖에 Δ > 0 |
  | **기각** | Δ ≤ 0, 또는 GATE-FAIL |

- 함께 적음(판정 밖):
  - spec 틀 표시(Δ ≥ +0.007 ∧ 아래 > 0).
  - Cq 위 Δ.
  - 단독 BA · fold별 BA, err φ, Bn 틀린 행에서 맞힌 비율.
  - 참고 줄 Stage-1만(`s1_train_logits.npz`)의 같은 표.
  - 공개 rl_gemma2_9b_v5(+0.0067)와 비교.
- R12: 판정 문턱 · 멈춤 규칙은 결과를 본 뒤 느슨하게 바꾸지 않습니다.

## 5. R80 CPU dry-run (`dryrun_h85.sh`, 로그 `logs/r80_dryrun.log` · `logs/judge_dry.log`)
- 작은 무작위 Gemma-2를 만들었습니다(CausalLM 저장 꼴 `model.` 열쇠, 조각 3개, 실제 Gemma-2 토크나이저 rev 33c19302).
- `model.norm.weight` 조각을 지운 뒤 `run_pc85.sh`와 같은 index 거르기 코드(45 / 46 열쇠)를 돌리고, 4층 중 3층만 읽었습니다.
- `run_pc85.sh`를 그대로 돌린 세 길이 모두 통과했습니다.
  - (i) 디스크 가드 FAIL 길: `== H85 PC FAIL: disk 85%`.
  - (ii) 끝까지: sha256 셋 → Stage 1 점검 → R1′ 출구 작동 → S1SCORED → fold 0 ~ 4 → OOFDONE → `== H85 PC DONE`.
  - (iii) 다시 띄우기: Stage 1 · fold 0 ~ 2를 건너뛰고 fold 3 · 4만 돌림.
- 적재 때 층 3 열쇠는 UNEXPECTED(버려짐)였고, norm은 0으로 확인했습니다(`norm|w| 0.0`).
- `judge_h85.py --dry`도 끝까지 돌았습니다(판정 입력 줄 꼴 확인).
- dry-run 뒤 바꾼 상수(결과 전, 23:5x): 받기 승인 25 GB에 맞춰 keep 28 → **26**, 받는 조각 1 ~ 6 → **1 ~ 5**, 디스크 셈 +31 → +26 GB. 코드 길은 같습니다(dry-run은 `--keep 3`을 넘겨 돌았음).
- dry-run이 못 덮는 것: nf4 · CUDA · bnb 길과 실제 받기(hf CLI, 토큰).
  - nf4 · CUDA · bnb 길은 H77 · H81에서 같은 venv · 같은 nf4 설정으로 돌았습니다.
  - 받기 실패는 `== H85 PC FAIL: download`로 끝납니다.

## 6. PASS일 때 Kaggle 판 길 (설계만, 빌드 · 제출은 S1)
- 칸: A(사본) 위 Bn 꼴로 fold 어댑터 5개의 test 로짓을 평균해 log_softmax → nested w 평균(5 fold)으로 더합니다.
- 베이스: Kaggle Models `google/gemma-2/transformers/gemma-2-9b`(공식). 조각 1 ~ 5 + 걸러 낸 index를 쓰고, 공식 판과 sha256을 대조합니다(R76).
- 어댑터는 5 × 48 MB = 240 MB이고, 우리 계정 데이터셋에 올립니다.
- **R43 시간 장부(추정)**: 적재 약 4분, 그리고 T4 nf4 eager 약 0.12 s/행 × 4,000행 × 5 fold ≈ 40분 → **약 0.75h**.
  - 시간이 모자라면 fold 2개(R22) 또는 Stage-1 한 모델로 줄입니다. V1 덮개 영향은 PASS 숫자로 다시 적습니다.
- 그 전에 R80 커널 CPU dry-run과 **R88 채점 환경 덮개 탐침**(train 부분 행 점수 매긴 행 수 > 0)을 합니다.

## 7. 자원 · 띄우기 · 삭제
- 승인: PC GPU ≤ 10h(S1이 띄움), 받기 ≤ 25 GB · PC df < 75 %(실제 받기 24.66 GB, 27B를 지운 뒤 df 약 68 %), PC 27B 삭제 허용, 서버 CPU 1h, 제출 0.
- 띄우기(S1):
  - `h85_s1.parquet`는 T1이 이미 push했습니다.
  - 명령: `ssh linux@6p-wsl 'cd /home/linux/jw/name-that-llm && git pull -q --ff-only --rebase=false && nohup bash analysis_v21/H85_overnight/run_pc85.sh > /dev/null 2>&1 &'`
- 끝 표시: `out/v21/H85/pc/run.log`의 `== H85 PC DONE` / `FAIL`.
- 받기와 판정: `tools/workflow/wsl_sync.sh pull out/v21/H85/pc` → `judge_h85.py out/v21/H85/pc`.
- 삭제(판정 뒤):
  - 지움: `init_w.pt` · `s1_ckpt_w.pt` 같은 재개용 파일, 서버 scratchpad `dry85`.
  - 남김: `s1_lora_head.pt` · `fold*_lora_head.pt`(최종 가중치), npz · 곡선 · 로그.
  - PC의 Gemma-2-9B 베이스(24.7 GB)는 PASS · 미결이면 남기고, 기각 · 묶음이면 지움 제안을 S1에 올립니다(다른 카드가 쓸 수 있음).

## 덧붙임 A1 (12-14 00:0x, 곡선 점 0개 — 결과 전)
- 첫 띄움(S1 23:45, git 33fbdc5) 기록:
  - 27B 베이스를 지웠습니다(19 G, df 70 → 62 %).
  - 받기는 9분, 23 G였습니다. sha256 다섯 조각 OK, 걸러 낸 index는 292 / 464 열쇠, df 72 %입니다.
  - 적재(26 / 42층, LoRA 104, 학습 11,140,114, nf4, eager, norm 0)는 되었습니다.
  - **첫 forward의 bnb dequant에서 `CUDA driver error: device not ready / Failed to create GPU mapping`**(23:56)이 났습니다. H77 띄움 1 · 2(bs 8 · max_len 320)와 같은 WSL 오류입니다.
- 고침(하나): **max_len 512 → 256**. H77 · H81에서 끝까지 돈 설정(bs 4 · max_len 256)입니다.
  - 대회 글은 평균 약 150토큰이라 대부분 그대로 들어갑니다. 300단어에 가까운 pool 행만 뒤쪽이 잘립니다.
  - 판정 문턱 · 학습 규칙은 그대로입니다.
- 다시 띄우면 받기는 건너뜁니다(`.h85_ready`). GPU 시간은 23:56 실패까지 약 1분 썼습니다.

## 덧붙임 A2 (12-14 04:5x, R18 — fold OOF · 판정 숫자 전)
- 기준이 **v22 = Avkir**(`ntl-v21-h41-avkir` v1, 제출 59807275, LB 0.737; `spec_v22.md`)로 바뀌었습니다.
- spec_v22에 따르면 Avkir에는 정직 OOF가 없습니다. 그래서 대리 바탕은 **Bn(v21 바탕) 그대로**이고, 판정 줄 · 문턱(§4)도 바꾸지 않습니다. 이 대리 PASS는 'Avkir 위 단계 후보'라는 뜻입니다.
- LB 길은 R94(단계 하나) · R88(리허설)을 거쳐 S1이 정합니다. 문턱은 ≥ 0.739 채택, ≤ 0.735 닫음입니다. §6 Kaggle 판 길의 바탕도 A 대신 Avkir로 읽습니다.
- 지금까지 본 것은 Stage 1 감시 곡선 넷(0.349 · 0.426 · 0.488 · 0.510)뿐입니다. fold OOF와 Bn Δ는 아직 없습니다.
