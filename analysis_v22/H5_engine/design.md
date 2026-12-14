# v22-H5 design: 엔진 s/행 P0 — GLM-5.3-Flash INT4 층 스트리밍(P0-1) · Kimi-K3 INT3 한 패스 + L69 조기 종료(P0-2)

- 2026-12-14 18:0x KST, T1 v22-H5(task_055f1a3fe46d, dispatch ctx_3f5ef7ea6348). 상위 S1(ctx_e33261833b1a).
- 근거: agy W1 `out/orchestration/research/R2_papers_agy_20261214-1751.md` E1-04 · W1-P0-1 · W1-P0-2(E1 엔진 근거 11건).
- 비교 기준(R18): **v22 = Avkir**(`blkbeansoymilk/ntl-v21-h41-avkir` v1, LB 0.737). Avkir에는 정직 OOF가 없어서 이 카드는 **LB 대리를 쓰지 않는 시간 · 엔진 카드**입니다(R96′: E = 남의 보드 실측 × 0.5).
- 승인 범위: Kaggle GPU ≤ 2.5h(탐침 둘), 서버 CPU ≤ 1h, 제출 0.

## 0. 물음 · 바꾸는 요소 하나
- **가설 한 줄**: Avkir V1의 Flash 읽기(llama.cpp IQ3 `ntl-segrun`, 우리 노드 채점 추정 3,226 s = V1의 76 %, v21-H84)를 **INT4 층 스트리밍 판독기**로 바꾸면, 같은 184k 위치를 ≤ 900 s에 읽는다. 출력 특징은 IQ3 특징을 대신할 수 있다(PB-115 train 표를 그대로 씀). 그러면 S10을 건드리지 않고 Kimi 문(셀 71)이 열린다.
- **바꾸는 요소**: V1 Flash 엔진 하나(IQ3 GGUF 행 우선 → INT4 층 우선). 토큰 열(GLM-5.3 tokenizer, 29토큰 prefix, 512 자름), 4열 점수 꼴(log p · 엔트로피 · m2 · 순위), PB-115 train 표는 그대로입니다.
- P0-2는 그 열린 시간에 들어갈 Kimi 단계의 실제 크기를 잽니다: 한 패스 행 수 · 시간과 L69 조기 종료 시간, 그리고 L69 probe 신호입니다.

## 1. 외부 가중치 · 코드 (출처 · 라이선스 · 판)
| 무엇 | slug · 올린 사람 | 라이선스 | 판 |
|---|---|---|---|
| GLM-5.3-Flash INT4 g64 층 저장소(P0-1) | `rameshln/ntl-glm53-flash-int4-store` PyTorch `int4-g64-p1/2/3` · Ramesh Arvind | MIT(저장소 LICENSE · README) | 각 v1. 원본 `zai-org/GLM-5.3-Flash` rev `46a050bec13002ad29ee795c16e61cf4fa3c4a9c`(ntl_store.json). 45층 · 층마다 파일 1개 · 전문가 `::q` U8 · `::scale` F16 · `::zp` U8(GLM-5.3 저장소와 같은 `ntl-int4-g64` 꼴) |
| Kimi-K3 INT3 T4 저장소(P0-2) | `andy2709/kimi-k3-int3-t4` PyTorch `int3-t4-p0..p6` v1 · `p7` v2 | Kimi K3 License | H35 · H58과 같은 판 |
| 판독 코드 · train 특징 표 | `siddhantrajhans/name-that-llm-pipeline-code` v1(`kimi_reader.py` · `kimi_stage.py` · `kimi_prefix.txt` · `pb_train_int4_d9.parquet` · `glm_prefix_ids.txt`) | Apache-2.0 | v1, H35 · H58 sha256 그대로 |
| L69 probe | `siddhantrajhans/name-that-llm-pipeline-weights` `kprobe_d9_69_c01.npz` | Apache-2.0 | sha256 `f132c238…0165` |
| Flash 층 수식 기준(서버 CPU 대조에만) | `transformers` 5.24.1 `models/glm5_next/modeling_glm5_next.py`(HF) | Apache-2.0 | 서버 `out/venv_torch` 설치본 |

- **새 코드는 `flash_reader.py` 하나입니다**(이 폴더, 우리가 씀). 저장소 읽기(`Store` · `Prefetch` · `dequant4`)는 siddhant `glm_reader.py`(Apache-2.0) 꼴을 옮깁니다. 층 수식은 HF `glm5_next`를 따릅니다:
  - KDA 선형 어텐션 34층: 짧은 conv 4, 하한 −5 망각 게이트, l2norm q · k, 청크 델타 규칙.
  - DSA(MLA, NoPE) 11층: 위치 ≤ 541 < index_topk 2,048이라 모든 인과 키가 보입니다. 그래서 dense 인과 어텐션입니다(1.3).
  - mHC 4흐름: Sinkhorn 20회.
  - MoE: 288 전문가 · top-8 · sigmoid + 보정 편향 · ×2.5 · SwiGLU clamp 10.
  - 마지막: 4흐름 평균 → norm → lm_head.
- **Flash tokenizer = GLM-5.3 tokenizer**: sha256 `19e77364…a82d`로 둘이 같습니다(siddhant `flash__tokenizer.json` = `glm53__tokenizer.json`). 그래서 `--locked-tokens`와 같은 토큰 열을 씁니다.

## 1.3 R80 CPU 점검(결과 전, push 전 필수)
- **C1 수식 대조**: HF `Glm5NextTextModel`을 작은 무작위 설정으로 만듭니다(KDA · DSA · dense · MoE 층 섞음, hc_mult 4, index_topk 2,048). 전문가 가중치는 우리 int4 g64로 양자화한 뒤 되돌린 값을 넣습니다. 같은 무작위 가중치를 저장소 꼴(`layer_XXX.safetensors` · `top.safetensors`)로 씁니다.
  - `flash_reader`(CPU, fp32 · prefix 캐시 · 오른쪽 채움 묶음)의 토큰마다 log p를 HF(fp32, 행마다 prefix + 글 통째)와 견줍니다.
  - **PASS: |Δ log p| 최대 ≤ 2e-3**, 엔트로피 · 순위도 같은 문턱입니다. fp16 경로는 |Δ| 중앙값 ≤ 2e-2만 봅니다(참고).
- **C2 커널 dry-run**: 가짜 `/kaggle/input` 나무(작은 저장소 + 진짜 train.csv 몇 행)에서 노트북 셀이 끝 표시까지 갑니다. P0-2 노트북은 H58 셀 그대로라(행 목록만 다름) H58 dry-run 꼴로 봅니다.
- C1 또는 C2가 FAIL이면 push하지 않습니다.

## 2. P0-1 Flash INT4 탐침 (Kaggle T4×2, GPU ≤ 0.75h, 벽시계 가드 3,000 s)
- **행**: train.
  - 먼저 H74 600행(`analysis_v21/H74_streamprobe/rows_h74.txt`, IQ3 재실행 잡음 바닥이 잰 행)을 넣습니다.
  - 그 뒤 나머지 train을 `RandomState(5)` 순서로, 위치 합 Σ(n_tok + 1) ≤ **184,000**까지 채웁니다. n_tok은 siddhant 표 `flash:n_tok`이고, 이것이 V1 `TOKEN_LIMIT`입니다.
  - 채점 V1 큐 1,350행 = 184k 위치(v21-H84)와 **같은 위치 수**입니다. train 글이 조금 길어서 행 수는 약 1,250입니다(추정).
- **커널**: 입력 = Flash INT4 3 instance + siddhant code v1 + 대회 자료입니다. 라벨은 보내지 않습니다(id만).
  - `flash_reader` 한 패스, 기기 2개에 글을 통째로 나눕니다(GLM `stream_author` 꼴).
  - 출력: `flash_int4_scores.npz`(scores · offsets · tokens · ids), `report.json`.
  - report에 넣는 값: 단계 벽시계 `T_f`(판독 시작 → 점수 저장, 저장소 열기 · 임베딩 · 45층 · 마지막 포함), 층마다 시간, GB/s, 기기별 VRAM 정점, RAM 정점, OOM 여부.
  - 메모리 대비: 첫 시도가 OOM이면 잔차 흐름을 bf16으로 두고 묶음을 줄여 한 번 더 합니다. 이때 report에 두 시도를 모두 적고, `T_f`는 성공한 시도만, 재시도 사실은 판정 줄에 적습니다.
- **판정(결과 전 숫자)**:

| | 무엇 | PASS | FAIL |
|---|---|---|---|
| ① 시간 | `T_f` @ 184k 위치 | **≤ 900 s** | > 1,800 s |
| ② 자원 | OOM · RAM | OOM 0(성공 시도) ∧ RAM 정점 < 25 GiB | 두 시도 모두 OOM |
| ③ 대체(열) | flash:* 37열 + d:* 6열(= Flash에 기대는 PB-115 43열). INT4 특징(`features.one` + `_single_extra`, d:* = INT4 flash − siddhant glm53) vs siddhant IQ3 표, 같은 id Spearman | **모든 열이 ≥ 0.95이거나, 그 열의 H74 IQ3 재실행 ρ − 0.02 이상** | 열 중앙값 < 0.95(쓰레기 특징) |
| ④ 대체(모형) | GLM 이진 BA: v21-H74 ④와 같은 5묶음 교차 맞춤 PB-115. 예측 XT = siddhant X에서 flash:* · d:*만 INT4 값으로 바꿈(p:* 35열은 GLM 토큰 점수가 필요해 siddhant 값 그대로). 대조 = 같은 맞춤의 siddhant X | **≥ 0.90 ∧ ≥ 대조 − 0.01** | < 0.90 |

  - **글자 그대로의 과제 문턱('열마다 ≥ 0.95')도 한 줄로 따로 적습니다.** 다만 v21-H74에서 **같은 Flash IQ3 바이너리를 다른 T4에서 다시 돌려도** 아래 7열이 0.95 아래였습니다(`logs/eval_h74.json` rho_by_col). 그래서 ③은 잡음 바닥을 문턱에 넣었습니다(결과 전).
    - `flash:top1_hi_ent` 0.829 · `flash:z_q90` 0.885 · `d:top1` 0.896 · `d:lp_q50` 0.914 · `flash:z_q10` 0.936 · `flash:z_hi_ent` 0.940 · `flash:z_q50` 0.946.
  - **판정**:
    - **PASS** = ①∧②∧③∧④.
    - **FAIL** = ① > 1,800 s, 또는 ② FAIL, 또는 ③ 중앙값 < 0.95, 또는 ④ < 0.90.
    - 그 밖은 **부분**이고 셋으로 가릅니다:
      - 시간만 900 ~ 1,800 s: Kimi 문 셈(3장)으로 갑니다.
      - ③ 열 몇 개만 미달: 그 열 목록과 ④를 보고 S1이 정합니다.
      - '③ 미달 ∧ ④ PASS': **train 표를 INT4로 다시 뽑는 B안**을 적습니다(Flash 2,699행 + GLM INT4 토큰 점수, 추정 GPU 0.5h). 빌드하지 않습니다.
- 참고(판정 밖): 행마다 `flash:lp_mean` INT4 − IQ3 평균 · SD, 토큰마다 log p 분포, s/위치 · 고정 시간 두 점(층 시간 합 대 읽기).

## 3. Kimi 문 장부 (R43 · R50, 결과 전 식)
- v21-H84 장부 @S10 6.70h: V1 = INT4 948 s + Flash IQ3 3,226 s(1,350행 · 184k 위치)이고, Kimi 셀에서 남음 2,242 s입니다. 문은 probe ≥ 3,000 s, full ≥ 4,000 s입니다(Avkir `kimi_plan` 상수).
- Flash INT4로 바꾸면 남음 = 2,242 + 3,226 − T_f(Flash INT4 저장소 3칸을 붙이는 셀 15 I/O는 0으로 둠, 추정)입니다.
  - **probe 문은 T_f ≤ 2,468 s에서 열립니다.**
  - **full 문은 T_f ≤ 1,468 s에서 열립니다.**
  - 문턱 900 s면 남음 4,568 s(full 문 + 568 s)입니다.
- V1 덮개는 그대로 33 %입니다(V1은 184k 위치 상한에서 멈추고, 시간 상한이 아님). V1 덮개 ≥ 20 %(R43)는 그대로입니다.
- Kimi가 실제로 쓰는 시간은 P0-2 실측 `T_k`로 셈하고, 끝 시각 · ATLAS 예산(1,800 s)을 다시 적습니다. ATLAS 필요 219 s.

## 4. P0-2 Kimi INT3 탐침 (Kaggle T4×2, GPU ≤ 0.85h, 가드 4,500 s)
- **노트북**: v21-H58 `nb_h35.py` 셀 그대로입니다(siddhant 코드 sha 점검, `--pool_layers 69 --full_rows N`, CAP_TOK 138,000 = `group_tokens` 70k × 2 − 2k, 한 패스). 바뀐 것은 행 목록 · 출력 경로 이름뿐입니다.
- **행**: H35 · H58이 읽지 않은 train 1,531행을 `RandomState(55)` 순서로, 138k 토큰(Kimi tokenizer, 행마다 +1)까지 채웁니다. 약 900행입니다(추정).
  - 채점 행 길이(184k / 1,350 = 136 위치/행)로 환산하면 **138k ≈ 1,015 test 행 = '1,000행 한 패스'**입니다.
  - 라벨은 보내지 않습니다.
- **판정(결과 전)**:

| | 무엇 | PASS | FAIL |
|---|---|---|---|
| ⑤ 한 패스 | `kimi_stage` rc 0 · 읽은 행 ≥ 95 % · `T_k`(stage_s) | **≤ 2,400 s** | > 3,200 s 또는 rc ≠ 0 |
| ⑥ L69 조기 종료 | 층 로그(8층마다) 선형 보간: `t69 = t64 + 5/8 × (t72 − t64)` | **≤ 1,800 s** | > 2,400 s |
| ⑦ 신호 | 이 판 + H35 + H58 행(약 2,070행, 모두 pooled L69), B0 fold. (a) 정직 L69 probe(fold 안 표준화 → PCA 32 → LR C 0.1, `judge_h35.honest_probe` 꼴, 모든 읽은 행으로 맞춤) kimi 대 나머지 AUC. (b) F1 4열(`judge_h35` k_mean · k_tail · g_mean · g_tail) 교차 맞춤 AUC 대 F1 + (a) 점수 AUC의 차, 행 bootstrap 2,000회 95 % | **(a) ≥ 0.90**이면 신호 PASS. **(b) 아래 끝 > 0**이면 'L69가 우도 위에 더함' | (a) < 0.80 |

  - 공개 kprobe(`kprobe_d9_69_c01`) AUC는 적되 판정에 쓰지 않습니다. siddhant가 train 전체로 맞춘 것이라 in-sample 낙관입니다.
  - ⑥은 보간 오차(층 시간 약 25 ~ 30 s)가 있어서 ±30 s로 적습니다. 따로 조기 종료 패스는 돌리지 않습니다(GPU 1h 안).
- **P0-2 PASS** = ⑤ ∧ ⑥. ⑦은 Kimi 단계 무게를 위한 참고 줄입니다(Kimi 단계 자격은 R94″ 외부 보드 +0.007로 이미 있음).

## 5. PASS 뒤 판 설계(빌드는 S1 승인 뒤)
- **판 이름(가칭)**: `Avkirfi4` = Avkir + V1 Flash 엔진 교체.
- **R94 단계 하나의 정의**: '`paired_reader.flash_command`(Flash IQ3 `run_pipeline` 부름)를 `flash_reader` INT4 한 패스로 바꿈'이 한 단계입니다.
  - 같은 `rows[:n]` 토큰을 쓰고, 같은 4열 점수 npz를 냅니다. 순위 열은 정수, `check_scores` `allow_shrink` 길 그대로입니다.
  - PB-115 train 표(siddhant IQ3)는 그대로 씁니다.
  - 입력: Flash INT4 3칸을 더하고, Flash IQ3 GGUF 입력은 둡니다(대체 길, 탈출용).
  - **Kimi 셀 71 · `kimi_plan`은 바이트 그대로**입니다. 문은 Avkir 자기 시간 가드가 엽니다. Kimi가 도는 것은 이 단계의 결과이지 둘째 단계가 아닙니다. 그래서 LB 한 번은 '엔진 교체 + Kimi 열림'의 합을 읽습니다.
  - 따로 가르는 판(Kimi 끈 엔진 교체)은 R48대로 같이 짓되, 내는 것은 S1이 정합니다.
- **기대(R96′)**:
  - E = Kimi 보드 +0.007(siddhant 767293, R94″ 자격) × 0.5 = **+0.0035**.
  - p(시간이 실제로 풀림) = P0-1 · P0-2 실측으로 정합니다.
  - 엔진 교체 자체의 손실은 ④가 대조 − 0.01 안이면 0으로 둡니다(추정).
- **R88 리허설 계획**: v21-H84 리허설 꼴입니다.
  - train 600행이 test 자리에 들어가고, S10 대역 B, 가드 시계 = 채점 4,053행 추정 경과(S10 6.70h)입니다.
  - 문턱:
    - V1 applied · `member_mode`에 Flash INT4 표시 · Flash 240행.
    - Kimi 셀 71 **applied**(문 열림, `Insufficient time` 아님) · 읽은 행 > 0.
    - CLM · ATLAS applied.
    - 출력 600 = 입력 600.
    - 리허설 벽시계 ≤ 1.2h.
  - GPU 약 1h입니다.
- P0-1 FAIL이면 판 설계는 없습니다. P0-2 숫자는 다른 시간 카드(어댑터 줄이기 K3 등)의 Kimi 칸 장부로만 남깁니다.

## 6. 시간 · 예산 추정
- 서버 CPU:
  - C1 대조 약 5분.
  - C2 dry-run 둘 약 10분.
  - 판정 둘 약 5분(1코어).
  - 합 ≤ 0.5h.
- Kaggle GPU:
  - P0-1 약 0.3 ~ 0.6h(저장소 172 GB 읽기 약 3 ~ 5분 + 계산, 추정).
  - P0-2 약 0.7h(H58 2,187 s 기준, 토큰 1.5배라 계산 몫이 늘 수 있음).
  - 합 ≤ 1.4h. P0-1 코드 버그 다시 내기 1회를 넣어도 2.5h 안입니다.
- 둘은 동시에 돌립니다(Kaggle GPU 2칸). 다른 우리 커널이 RUNNING이면 R45(QUEUED 5분 → 새 슬러그)를 따릅니다.

## 7. 산출 · 삭제
- 코드 · 노트북 · 판정은 `analysis_v22/H5_engine/`에 둡니다. 커널 출력은 `out/v22/H5/`(gitignore)에 둡니다.
- 삭제: C1 · C2 임시 저장소(scratchpad), 커널 출력 중 큰 점수 npz는 남깁니다(판정 입력). 체크포인트는 없습니다.
