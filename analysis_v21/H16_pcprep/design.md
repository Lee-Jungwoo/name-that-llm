# v21-H16 design: PC 3060 카드 찾기 — 카드 1 "keep 층만 담은 기반 모델 사본" P0 (결과 전)

- 2026-12-13 02:0x KST. T1 v21-H16 (task task_105714857d52, dispatch ctx_25c8012243b3). 상위 S1(02:0x 지시, 01:5x "첫 PC 카드 02:35까지").
- 비교 기준(R18): v21 = Av734p20(`ntl-v20-h19-av734p20` v1, LB 0.734). 시간 장부는 `analysis_v21/H4_ideas/result.md` 1.4 ~ 1.6, `analysis_v21/H11_s10pre/result.md` 2 · 4장.
- 외부 가중치: 새것 없음. PC에 이미 있는 `Qwen/Qwen3-8B-Base`(Apache 2.0, /home/linux/jw/models)를 읽고 잘라 쓰기만 함. Kaggle 쪽 다음 단계도 A가 이미 쓰는 공식 베이스(`qwen-lm/qwen-3` 8b · 14b-base, `qwen2.5` 14b, `llama-3-1-8b-base`)의 우리 파생 사본만.

## 1. (ii) 갈래 다시 보기: Av734p20 채점 런의 test와 무관한 계산 (셀 9 ~ 37 읽음, CPU 잼)

| 무엇 | 어디 | 크기 | 판단 |
|---|---|---|---|
| q14v5 · q8v5 gauss train 패스 + fit | 셀 24 `run_l24` | 0.167h/런(K2 실측) | **H11에서 이미 미리 계산**(Av734tp = H15 채점 중) |
| APEX `Residual.fit`(train 2,699행 문체 특징 + LR 4개) | 셀 34, V1 뒤 | **1.05 s**(서버 CPU 1스레드 실측, 특징 1.00 s) | 아낄 것 없음 → 카드 안 냄 |
| PB-115 LR18 · LGB fit(2,699 × 115) | 셀 30 `fit_and_predict_pb115`, V1 창 안 | 초 단위(추정, 2,699 × 115 LR) | 아낄 것 없음(추정) |
| CLM 참조 행 점검(train 글 4태그 읽기) | 셀 35 · 37, V1 뒤 | 참조 행 수 × 4태그(추정 1분 안) | V1 창 밖. 9h 가드(H4 카드 4) 쪽이라 카드 안 냄 |
| native · qwen_groups 기반 모델 staging | 셀 15 · 23 | 조각은 **symlink**(복사 아님), 작은 파일만 복사 | 아낄 것 없음 → 카드 안 냄 |
| V1 고정비 Flash 638 s + GLM-5.3 1,326 s | 셀 29 `V1_COST` | 0.55h | GGUF 조각 읽기 I/O(노드 쪽). PC로 미리 못 셈. prefetch는 H8 FAIL |
| **판독기 기반 모델 올리기(keep 층만 씀)** | 셀 24 `l24_predict` `AutoModel.from_pretrained` | K2 로그: q14v5 올리기 약 41 s, q8v5(dp 2벌) 약 35 s(빠른 노드) | **카드 1**: 안 쓰는 층까지 읽는지 아무도 안 잼 |

- 결론: H11 뒤 (ii)에 남은 것은 **모델 올리기 I/O 한 가지**입니다. 다른 train 쪽 계산은 초 단위입니다.

## 2. 카드 1 P0: keep 층 사본이 올리기 읽기 바이트 · 시간을 줄이는가 (PC, GPU 약 5분)

- **가설 한 줄**: A는 판독기마다 `cfg.num_hidden_layers = keep`으로 기반 모델을 올립니다(q14v5 keep 27/40, q8v5 · ll8v5 keep 24/36 · 24/32, n14b · q25는 N14BC · Q25_14C keep). 그런데 transformers가 checkpoint의 안 쓰는 층(keep 위)과 `lm_head`까지 디스크에서 읽는다면, keep 층만 담은 사본으로 바꾸면 S10 올리기 I/O가 약 1/3 줄고 그 시간이 V1 창으로 갑니다.
- **바꾸는 요소 하나**: 판독기 `path`(B8 · B14 · BL · B25_14)를 "같은 키 이름 · 같은 dtype · 같은 config, keep 위 층과 lm_head만 뺀" 사본으로. 올라온 매개변수는 바이트까지 같아야 합니다(R51 같은 구조 · 같은 출력).
- **P0(PC)**: Qwen3-8B-Base, keep 24(q8v5와 같음). `trunc_probe.py build`로 사본(약 10.5GB, 끝나면 지움) → 매 올리기 전 sync + `posix_fadvise(DONTNEED)`로 page cache 비움 → 원판 · 사본을 번갈아 2번씩 새 프로세스에서 A와 같은 꼴(fp16, device_map {'':0})로 올림. 잴 것: `/proc/self/io` read_bytes 차, 올리기 초, 매개변수 sha256, train 4글 L24 평균 특징 sha256.
- **문턱(결과 전 고정, `judge_h16.py`)**:
  - 관문 V(측정 유효): 원판 read_bytes 중앙값 ≥ 0.5 × keep 텐서 바이트. 못 넘으면 **INVALID**(page cache가 안 비워짐). 그러면 판정하지 않고 결정 요청을 보냅니다.
  - **PASS = 셋 모두**: (a) 네 번 모두 매개변수 sha256이 같고 특징 sha256도 같음, (b) 사본 read_bytes 중앙값 ≤ 0.80 × 원판, (c) 사본 올리기 초 중앙값 ≤ 0.85 × 원판.
  - **FAIL**: (b)를 못 넘으면 loader가 이미 안 쓰는 층을 읽지 않는다는 뜻입니다 → 카드 1을 닫습니다. (a)를 못 넘어도 닫습니다.
- **PASS 뒤(S1 결정, 기본값 = 하지 않음 → 결정 요청)**: Kaggle CPU 커널(GPU 쿼터 0)이 B14(keep = max(27, N14BC keep)) · B8 · BL · B25_14 사본을 만들어 비공개 데이터셋으로 내놓습니다. Av734 판은 셀 9 경로 네 줄만 바꿉니다. 점검은 H11 K2 꼴로 GPU 약 0.3h를 씁니다(72행 가짜 test에서 원판 · 사본 LP 바이트 같음).
- **장부(추정)**: 빠른 노드(K2)에서는 판독기 올리기 합이 약 3분이고, 아낄 수 있는 몫은 많아야 1/3인 약 1분(0.02h)입니다. 느린 노드(H7 133 MB/s)에서는 안 쓰는 바이트를 약 25 ~ 30GB로 보면 0.05 ~ 0.06h입니다. H11 장부 비례로 ΔBA 대리는 nominal 노드 +0.0002, s 1.06 노드 +0.001 안팎입니다. **E × p ≈ +0.0001**(p 0.3 = loader가 다 읽음 0.5 × Kaggle에서도 그 바이트가 진짜 I/O 0.6).
- 자원: PC GPU 약 5분(올리기 4번 + 4글), 디스크 +10.5GB 잠깐(75 % 넘으면 지우고 멈춤), 전체 25분 안팎, 상한 1h. 서버 CPU 0. 제출 0.
- R73: grep `truncat|keep 층|잘라낸|층 사본|안 쓰는 층` → hypotheses_v19 · v20 · v21, EXPERIMENTS, reflection_20261212-2220에서 0건(HEAD 867212e). 가까운 길은 `올리기`(15-R5 "8B 모델 올리기 21.8초", 잰 값일 뿐 카드 아님)와 H8 prefetch입니다. H8은 V1 GGUF 조각 읽기를 앞당기는 길이었고 FAIL했습니다. 이 카드는 S10 판독기 safetensors의 **읽을 바이트 자체를 줄이는** 길이라 다릅니다.

## 3. 나머지 카드는 result.md에 (03:15까지)
- (iii) 새 특징 · (i) 같은 꼴 다시 학습 카드는 닫힌 길 표(H7 · H9 · H10 · H13 · H20 · R65)를 피해 result.md에 적고, CPU 대리가 있으면 이 파일에 문턱을 덧붙여 커밋한 뒤 잽니다.

## 4. 카드 2 CPU 대리 (02:1x 덧붙임, 결과 전): "묶음 되찾기 상한(oracle gap)"
- 카드 2 가설: A의 test 묶음 되찾기(capped_agglo thr 0.15 + qwen_groups sim 0.70; H9 잼: 쌍 정밀도 0.94 ~ 0.98, **재현 0.77 ~ 0.84**)를 PC에서 학습한 "같은 프롬프트" 임베딩으로 바꾸면, 묶음을 쓰는 칸(twin 중심화 · gauss 머리 · H14 E2 할당)이 오른다. 바꾸는 요소 하나는 Gte(묶음 번호, 같은 출력 꼴)입니다.
- 대리 `grp_gap.py`: A 근사 OOF(L24 세 칸 B0, A 무게 3/2/1)에서 H9 e2_real과 같은 가짜 test를 만듭니다(프롬프트마다 m개, m ∈ {2, 3, 6}, 5번). 그 위에 묶음 안 로짓 중심화 항 L + λ·(L − 묶음 평균)을 더합니다(λ = 0.35, A twin 무게와 같은 값으로 미리 고정). 묶음 G는 셋입니다. (가) 없음, (나) capped_agglo(A 그대로), (다) 참 prompt_id. 같은 방식으로 Hungarian(E2)도 (나) · (다)로 잽니다.
- 잴 것: **gap = BA(다) − BA(나)**. 어떤 더 나은 grouper라도 이 칸에서 얻을 수 있는 상한입니다. paired 구간은 measure_h9.paired로 냅니다.
- 문턱(결과 전): m = 3 pooled gap(중심화)이 **≥ +0.004이고 구간 아래 끝 > 0**이면 카드 2를 엽니다(PC P0 = 같은 프롬프트 대조 학습). **< +0.002**이면 카드 2를 닫습니다. 그 사이면 "낮은 순위"로 둡니다. 판정에는 m = 3을 쓰고, m = 2 · 6은 참고로 적습니다(test m은 모름, H9).

## 5. 카드 3 P0 (02:1x 덧붙임, 결과 전): gauss 머리를 정직 OOF 특징으로 맞추기 (PC GPU 약 30분 + CPU 5분)
- **가설 한 줄**: A의 gauss 머리(q14v5 몫 0.70 · q8v5 0.44)는 train 2,699행을 **그 행으로 학습한 full 어댑터**로 읽은 특징(in-sample, Ztr)에 맞춥니다. 그래서 클래스 · 프롬프트 공분산이 test(처음 보는 글)보다 좁게 잡힙니다. 각 train 행을 그 행을 안 본 fold 어댑터로 읽은 정직 OOF 특징에 맞추면 test 쪽 퍼짐과 맞아 gauss 점수가 오릅니다.
- **바꾸는 요소 하나**: gauss.fit의 입력 특징(in-sample Ztr → OOF Ztr). 머리 구조 · cfg · T1 = Tg = 3.0 · test 쪽 Zte · 무게는 그대로입니다(R51 같은 구조 · 같은 출력 꼴). 배포는 H11 `--gauss_pre` 틀에서 prm 파일만 바꿉니다(채점 런 GPU 0, H11처럼 train 패스도 없음).
- **P0(PC, q8v5만; 14B는 3060 fp16에 안 들어감)**: `feats_q8.py`가 Qwen3-8B-Base keep 24 fp16으로 q8v5_f0..f4 · full 6벌의 train 2,699행 특징을 셉니다(A featurize 그대로, bs 4). 그 뒤 `gauss_oof.py`(CPU)가 B0 fold k마다 어댑터 f_k를 "full 어댑터 대역"으로 씁니다.
  - 기준(A 꼴): fit(Z_k[fold ≠ k]) — f_k 기준 in-sample.
  - 후보: fit(Zoof[fold ≠ k]) — 각 행을 자기 fold 어댑터로 읽은 특징.
  - 둘 다 Z_k[fold k] 행을 점수 매깁니다(프롬프트마다 m = 3, 5번, H9 표본 규칙). 묶음은 참 prompt_id입니다(카드 2: 되찾기 gap +0.001).
  - 쌓기: L_A(L24 세 칸 B0 등가중) + W_G · gauss, W_G = 0.073으로 미리 고정(A 비례).
- **문턱(결과 전 고정)**:
  - 관문 K0(코드 일치): 내 특징 × heads plain의 argmax와 저장된 q8v5 B0 OOF 로짓의 일치가 fold마다 ≥ 0.97. 못 넘으면 GATE_FAIL이고 판정하지 않습니다.
  - **PASS**: 쌓기 Δ(후보 − 기준) ≥ max(2 SD, +0.003)이고 95 % 구간 아래 끝 > 0.
  - **FAIL**: Δ ≤ 0. 그 사이면 묶음 후보이고 다시 돌리지 않습니다. gauss 단독 Δ는 참고로 적습니다.
- **PASS 뒤(S1 결정)**: q14v5 OOF 특징은 Kaggle K1 꼴 커널(GPU 약 0.6h, H11 kernel_trpre 고침)로 셉니다. 그다음 prm 두 개 데이터셋 → Av734tp의 TRPRE만 바꾼 판 FAST_COMMIT → R67 LB 탐침 1회. 문턱은 H15 꼴(≥ 0.735 기준 교체)입니다.
- 기대(추정): 조건부 LB +0.002(0 ~ +0.006), p 0.2 → **E × p ≈ +0.0004**. 자원: PC GPU 약 0.5h, 디스크 +1.1GB 잠깐, 상한 2h. 서버 CPU 0(작은 smoke만), 제출 0.
- 외부 가중치: A가 이미 쓰는 `dhruvtibarewal/nlm-l24-adapters-v5`(MIT, sha `adapters_q8v5.sha256`) + Qwen3-8B-Base(Apache 2.0). 새것은 없습니다.
- R73: grep `gauss` → hypotheses_v19 · v20 · v21, EXPERIMENTS에서 시간(H11 train 패스 미리 계산)과 칸 바꾸기(C″) 줄만 나옵니다. grep `in-sample|과적합 특징|OOF 특징` 0건(HEAD 867212e). **gauss fit 데이터를 바꾼 판은 없음.** H11은 같은 prm을 미리 센 것이고, 이 카드는 prm 자체를 바꿉니다. R65(새 데이터 warm-start)와도 다릅니다. 어댑터는 그대로 두고 머리 맞춤 데이터만 정직 OOF로 바꾸기 때문입니다.
