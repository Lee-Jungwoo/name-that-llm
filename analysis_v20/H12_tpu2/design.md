# v20-H12 design: TPU2 "세션 꽉 채우기" — q8v5 칸 베이스부터, stage 1을 8칩 데이터 병렬로 한 번(판 20 전체), 남는 시간에 ll8v5 칸

작성: T1 "실험 v20-H12" (task_6307e5bead81, 자기 dispatch ctx_3ec750ca9964), 2026-12-11 10:3x KST. **결과 전 커밋**(빌드·업로드·push 전).
상위: S1 "가설 제안"(ctx_e33261833b1a). 근거: S8 반성 22회 1.2·1.3·3.2·3.3(`out/orchestration/reflection_20261211-1020.md`), spec_v20 R49·R50(덧붙임 고침)·R51·R52·R55·**R58**.
바탕 코드: v20-H11(`analysis_v20/H11_tpul24/`, design a9c0b57, 빌드 a518582) — 복사해서 고침. 다른 가설 폴더는 읽기만.

## 1. 가설 한 줄
A q8v5 칸과 **같은 구조·같은 출력 꼴**(R51: Qwen3-8B-Base 앞 24층, PEFT LoRA r16 α32 7투영 × 24층, 8깊이 평균 풀링 + LayerNorm + plain·centered 머리)을 **베이스부터** Open Pool 판 20의 쓸 수 있는 행 전부(155,836행, tpul24의 2.0배) + B0 학습 fold로 학습하면, B0 5 fold OOF 단독 BA가 공개 q8v5 정직 OOF(0.6142)보다 높다.

## 2. 바꾸는 요소 (tpul24 대비)
하나의 축 = **stage 1의 데이터 양과 돌리는 방식**(같은 데이터를 칩마다 6번 → 8칩 데이터 병렬로 한 번, 77,820행 → 155,836행). 구조·출력 꼴·stage 2·A `l24_predict` 꼴은 tpul24와 같음. 세션의 남는 시간에는 둘째 칸(ll8v5)과 이음 판(q8v5e2)을 붙임(R58).

## 3. 무엇을 돌리나

### 3.1 데이터 (`make_pool.py`, CPU, 10:2x 실측)
- Open Pool 판 20(`blkbeansoymilk/ntl-open-pool-v20` = 로컬 `out/v20/T/pool20/ntl_open_pool.parquet`, sha256 `135ab360…`, 245,586행)에서
  - `flag_kb_proxy` 89,750행 뺌(`flag_train_prompt_regen` 0행), train·test 글 키(NFKC·공백·casefold sha256) 겹침 0행 뺌, 빈 글·키 중복 뺌 → **155,836행**. ystsuji 0행.
  - 클래스: gemini-3.8-flash 20,016 … qwen3.8-max 4,268(최소). 클래스 가중 N/(K·n_c) 상한 5가 불균형을 맡음(레시피 그대로).
  - **nlm_pool_v2·v5와 겹친 행(73,247 + 일부)도 넣음**: 베이스부터라 공개 v5 칸이 본 행과 겹쳐도 누수가 아님(누수는 train·test 글뿐). tpul24의 77,820행은 이 집합의 부분집합.
- **R52 차이**: 공개 cl6 레시피는 공개 build-pool 노트북의 `pool_sample`(303k, 그 노트북의 고르기 규칙) 전부를 씀(`POOL_PER_CLASS None`) → 우리는 "판 20 전부(거르개 뒤)"라 "자르지 않고 전부"는 같고 고르는 출처만 다름. 공개 q8v5(v5 저자)의 학습 데이터(nlm_pool_v5 약 12만 행 추정)·epoch·lr는 모름. 예상 손실/이득 부호 모름(추정 ±0.01). closest-first 자르기는 전부를 쓰므로 해당 없음.
- 비공개 새 데이터셋 `blkbeansoymilk/ntl-v20h12-data`: `pool_h12.parquet`(text, model, prompt_group, source_dataset, max_sim_train_prompt, key) + `fold_B0.csv`(id·prompt_id·fold; train 글 없음). train·test 겹침 0 점검 뒤 올림.

### 3.2 칸 (A `l24_predict` 줄과 같음)
| 칸 | 베이스(Kaggle Model = A가 쓰는 같은 바이트) | keep | depths | 출력 폴더(A 이름) | 기준 OOF |
|---|---|---|---|---|---|
| **q8v5**(본 칸) | `qwen-lm/qwen-3/Transformers/8b-base/1` | 24 / 36 | [2,4,6,8,12,16,20,24] | `q8v5_f0..f4`, `q8v5` | `out/v20/H7/judge/q8v5_oof_B0.npz` **0.6142** |
| **ll8v5**(남는 시간) | `alexchilton/llama-3-1-8b-base/Transformers/default/1` | 24 / 32 | 같음 | `ll8v5_f0..f4`, `ll8v5` | bank `m_ll8v5` **0.5968**(`out/v20/H9/dl/stage1_10model_oof_bank.npz`, v5 저자 fold = B0로 둠: H7이 q8v5에서 확인, ll8v5는 같은 저자·같은 코드라 옮김) |
| **q8v5e2**(그래도 남으면) | q8v5와 같음 | | | `q8v5e2_f0..f4`, `q8v5e2` | 0.6142 (보조) |

- 손잡이 = tpul24 ①′ 그대로: n_train 0(LoRA r16 α32 dropout 0.05를 24층 전부 q,k,v,o,gate,up,down), final norm 켬, EOS 안 붙임, 첫 토큰 항상 뺌(Llama는 BOS, Qwen3는 첫 내용 토큰 = A `mask[:,0]=0`), 글 정리 없음, max 384, 길이 통 8개.
- ll8v5 A 줄(Av20c 셀 26): `keep 24, layers LAYERS, max_len 384`, `eos_id`·`no_final_norm` 없음 → q8v5와 같은 손잡이. PAD = eos(A: `tok.pad_token or eos`).

### 3.3 stage 1 — 8칩 데이터 병렬로 한 번 (새 코드 `src/ntl_dp.py`)
- `torch_xla.launch`(없으면 `xmp.spawn`)로 칩마다 프로세스 1개, 8개. 모든 rank가 **같은 seed로 같은 전역 배치**(8 × 15행 = 같은 프롬프트 3개 묶음 40개)를 뽑고 자기 조각만 계산. **길이 통은 전역 배치 최댓값** → 8 rank가 같은 모양 = 같은 그래프(서로 다른 그래프의 all-reduce 짝 맞추기 위험을 없앰).
- 기울기: `xm.reduce_gradients`(rank 평균) → clip 1.0 → AdamW step. 시작 때 `xm.broadcast_master_param`으로 rank 0 값을 퍼뜨림(LoRA 초기값·머리를 같게). dropout RNG만 rank마다 다름.
- 1 epoch = ⌈155,836 / 120⌉ = **1,299 step**. **전역 배치 120(tpul24 15의 8배) → lr × 2**(LoRA 2e-4, 머리 2e-3; Adam √배치 규칙 2.83을 낮춰 잡음), warm-up 10 %(130 step) → cosine 10 %. **R52 차이**: 공개 레시피는 배치 15·5k+ step. 큰 배치·적은 step의 손실 부호 모름(추정 −0.01 ~ 0).
- 점검: stage 1 중 4번(325·650·975·1,299 step) **2,699행 전부**에서 stage-1 BA(stage 1은 풀만 보므로 train 전 행이 held-out) — rank마다 행을 나눠 예측, rank 0이 모음 → `s1_<model>.npz`. 끝에 rank 0이 LoRA+머리 저장(`WORK/stage1/<model>_s1.pt`).
- 재컴파일 가드: step 120 ~ 300 사이 새 컴파일 ≥ 5면 멈춤(첫 점검 325 전). 멈춤·시간 판단은 `xm.mesh_reduce`로 8 rank가 같이 함(한 rank만 멈춰 다른 rank가 all-reduce에서 기다리는 일 막음). 시간 판단은 20 step마다.
- OOM 등 실패 시 한 번 더: 칩당 배치 9(전역 72), lr 그대로.

### 3.4 stage 2 — 칸마다 6일을 6칩에 (tpul24 ntl_tpu.py, stage 1을 건너뛰고 공유 가중치 적재)
- B0 f0..f4 + full, 칩당 1일, 2 epoch, **tpul24와 같은 lr**(LoRA 5e-5·머리 5e-4 = 레시피 1e-4 × 0.5; stage 1의 DP lr × 2는 stage 2에 옮기지 않음), 배치 15, 끝에 held-out 점검 1번 → A 꼴 폴더 + 원 `.pt`. tpul24와 같은 export·같은 OOF 파일 꼴.
- 남는 2칩: 다음 칸 준비(CPU: 모델 복사·자르기·토큰화)는 stage 1 중에 미리 함(`PREP_AHEAD 2`).

### 3.5 세션 채우기 순서 (R58, 큐 `main_queue.py` 새로 씀)
1. 준비 q8v5 (ll8v5 준비는 뒤에서 이어서) → **q8v5 stage 1 DP** → **q8v5 stage 2 ×6**.
2. 남은 시간 ≥ **3.0h**이면 **ll8v5**: stage 1 epoch = min(1, 맞춤)(맞춤 = (남은 − ll8v5 stage 2 추정 × 1.3 − 0.4h) / (q8v5 stage 1 실측 h × 1.15)), 맞춤 < 0.25면 건너뜀 → stage 2 ×6.
3. 그래도 남은 시간 ≥ **1.5h**이면 **q8v5e2**: q8v5 stage 1 가중치에서 이어 stage 1을 epoch = min(2, 맞춤)만큼 더(lr × 0.5, 새 warm-up/cosine), 맞춤 < 0.5면 건너뜀 → stage 2 ×6 → `q8v5e2_*`.
4. 안전 멈춤 `TIME_LIMIT_H 8.3`(push 시 min(8.3, 남은 TPU − 0.3)). 칸마다 끝나면 A 꼴 폴더·OOF가 디스크에 있음(뒤 칸이 멈춰도 앞 칸 결과는 남음).

## 4. 시간 셈 (추정; 근거 cl6b2 실측 Llama-3B 19층 19.8 rows/s/칩, 비임베딩 파라미터 비례 → Qwen3-8B 24층 4.63B ≈ 8 rows/s/칩, Llama-3.1-8B 24층 5.23B ≈ 7)
| 단계 | 8 rows/s/칩 | 4 rows/s/칩(반 속도) |
|---|---|---|
| 준비(복사 16GB·자르기·토큰화 158k·컴파일) | 0.5h | 0.5h |
| q8v5 stage 1 DP 155,836행 ÷ 64 rows/s | **0.68h** | 1.35h |
| q8v5 stage 2 ×6 병렬(최대 2,699 × 2 epoch = 5.4k행) + 적재 | 0.35h | 0.55h |
| ll8v5 stage 1 + stage 2 | 0.8 + 0.4h | 1.55 + 0.6h(맞춤으로 줄 수 있음) |
| q8v5e2(최대 2 epoch) + stage 2 | 1.4 + 0.35h | 남은 시간 맞춤(약 2.2h) |
| 결과·복사 | 0.1h | 0.1h |
| **합** | **약 4.6h(55 %)** | **약 8.2h(99 %)** |

- **R58 70 %를 못 채울 수 있는 까닭(8 rows/s 경우)**: 칩 하나(16.9GB)에 들어가는 A의 L24 칸은 q8v5·ll8v5 둘뿐입니다(q14v5 앞 24층은 bf16 가중치만 16.8GB → 2칩 나누기 필요 = TPU3 몫). 같은 데이터로 epoch를 더 늘리는 것은 근거 없는 손잡이라 q8v5e2(이음 2 epoch까지, 보조)로만 둡니다. 비교 후보를 더 늘리면 다중 비교가 커집니다.
- 메모리(추정): q8v5 bf16 24층 + 임베딩 10.5GB + LoRA fp32·AdamW 0.5GB + checkpoint 출력 1.1GB + 한 층 재계산 약 1GB ≈ 13GB / 16.9GB. ll8v5 11.5 + 0.5 + 1.2 + 1.5 ≈ 14.7GB(빠듯 → 재시도 배치 9).
- 출력(추정): A 꼴 폴더 칸당 6 × 121MB + 원 `.pt` 같은 크기 → 칸 3개 약 4.4GB + npz·로그.

## 5. 판정 (결과 전 고정, R55)
- **실행 판정(먼저)**: 칸마다 stage 1 DP 끝(멈춤이면 "부분") + stage 2 6일 중 ≥ 5 done, 재컴파일 가드 멈춤 0.
- **q8v5(주)**: 5 fold OOF(stage 2 plain log-prob, 2,699행) 단독 BA vs `q8v5_oof_B0.npz`(0.6142), `ntl_eval.Base.delta`(프롬프트 paired bootstrap 95 %), `judge_h12.py`(= judge_h11 꼴).
  - **A 칸 바꾸기 후보**: Δ ≥ **+0.010**이고 구간 아래 > 0 → GPU 0.3h check_swap + R54 확신도 가드(문턱은 그때 결과 전에 적음).
  - **묶음**: 0 < Δ < +0.010. **FAIL**: Δ ≤ 0.
- **ll8v5**: 같은 틀, 기준 bank `m_ll8v5`(0.5968). 다만 ll8v5 칸 몫은 NQ8 위 nested −0.0037(v20-H9)이라 PASS여도 A 넣기는 S1 결정(기본: q8v5 결과 뒤).
- **q8v5e2(보조)**: 같은 틀·같은 기준. 미리 적는 규칙: q8v5가 후보이고 e2도 후보면 OOF가 높은 쪽 하나를 A 후보로. q8v5가 후보가 아니고 e2만 후보면 "묶음(재확인 필요)"으로 적고 A 후보로 올리지 않음(두 번 비교한 선택 편향).
- 보조(판정 밖): stage 1 끝 2,699행 BA(칸마다), tpul24 OOF 대비 Δ(같은 fold, 데이터 2배의 효과), fold별 BA, 고침·망침.
- 중간 점검 ≥ 4번: stage 1 4번(2,699행) + stage 2 끝 6번(칸마다).

## 6. push 문턱 (결과 전 고정, S8 22회 3.2) — **push는 S1이 tpul24 판정 뒤에 함, 이 T1은 push 안 함**
- tpul24(`ntl-v20-h11-tpul24`) OOF ≥ **0.600** → 12-12 주 첫 TPU로 TPU2 push.
- tpul24 PASS(Δ ≥ +0.010) → 그대로 push(같은 판정 문턱).
- tpul24 < **0.580** 또는 실행 실패 → 내지 않음(TPU 베이스부터 계열 값 다시 매김, R50).
- 0.580 ~ 0.600 → S1 결정 요청(기본: 내지 않음).
- tpul24가 끝나기 전에는 내지 않음(TPU 동시 1세션: tpul24 QUEUED가 칸을 잡음, R49 12-13 04:49 전 지우지 않음).

## 7. 실패 기준 (빌드 단계, 결과 전 고정)
- **CPU 시험 길 병렬 일치**: 같은 seed·같은 행 작은 판에서 (a) 데이터 병렬 world 2·4(gloo) vs (b) 칩 하나 + 기울기 누적(같은 전역 배치)의 stage 1 끝 2,699행 logit(QUICK에서는 고른 train 행) **max |Δ| ≤ 1e-2**(fp32, dropout 0). 넘으면 병렬을 버리고 **"칩마다 다른 칸"**(q8v5·ll8v5 각자 stage 1 전체 + 그 칸 stage 2, 칩 2개 + stage 2 칩 6개 공유) 판으로 바꿈. 그것도 CPU 시험을 못 넘으면 **tpul24 바이트 그대로 12-12 주에 한 번 더**(설계에만 적음).
- A 꼴 일치: 칸마다 A Av20c `l24_predict` 원문(fp32로 바꿈)이 학습 코드 stage 2 예측과 max |Δlog p| < 1e-3, argmax 같음(tpul24 (b)와 같은 점검). Llama 꼴(BOS 있음) 작은 몸통으로도 확인.
- 가능하면 torch_xla CPU(PJRT_DEVICE=CPU) 또는 Kaggle CPU 커널(쿼터 0)로 `torch_xla.launch`·`reduce_gradients`·`mesh_reduce`·`broadcast_master_param` import/작은 실행 확인. 못 하면 result.md에 "안 함"과 까닭.

## 8. 예산·외부 자료
- TPU 0(이 T1은 push 안 함), GPU 0, 제출 0, CPU 4 ~ 6h. 큰 가중치는 받지 않음(디스크 84 %, CPU 시험은 작은 몸통).
- 외부 자료(카드 칸): 코드 `aikhmelnytskyy/name-that-llm-cl6-llama3b-lora24-tpu-public`(apache-2.0, 12-08 판; LoRA24 부분 elevenp1gff/name-that-llm-research MIT), 베이스 Qwen3-8B-Base(Apache 2.0, Kaggle `qwen-lm/qwen-3/Transformers/8b-base/1`)·Llama-3.1-8B(Llama 3.1 Community License, Kaggle `alexchilton/llama-3-1-8b-base/Transformers/default/1` = A가 붙인 같은 판), 풀 Open Pool 판 20(`crtproduction` 원, 우리 사본 `blkbeansoymilk/ntl-open-pool-v20`, CC BY-SA 4.0, sha256 `135ab360…`), 기준 amanatar bank(CC BY-SA 4.0, sha256 `b966a2f0…`)·`q8v5_oof_B0.npz`(우리 H7 출력). 남이 학습한 가중치는 학습에 쓰지 않음(베이스부터).
- 기대(추정, S8 22회 3.2): PASS 확률 약 0.3 × A 위 +0.002 ~ +0.006 ≈ **E +0.001**, GPU 0(커밋 0.3h는 결과 뒤).
- 커널: 새 슬러그 `blkbeansoymilk/ntl-v20-h12-tpu2`, TpuV5E8, internet 켬, 입력 = 대회 + `ntl-v20h12-data` + 두 Kaggle Model.
