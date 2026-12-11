# v20-H13 design: TPU3 — q14v5 칸(Qwen3-14B-Base 앞 24층) 베이스부터, 2칩 나누기(SPMD 4 데이터 × 2 모델), TPU2 코드·데이터 재사용

작성: T1 "실험 v20-H13" (task_ce889d5a9d44, 자기 dispatch ctx_06d97a2cc8fc), 2026-12-11 16:4x KST. **결과 전 커밋**(빌드·CPU 시험·push 전).
상위: S1 "가설 제안"(ctx_e33261833b1a). 근거: S8 반성 23회 3.1(`out/orchestration/reflection_20261211-1620.md`), spec_v20 R49 ~ R59(덧붙임 6·7: R58 세션 채우기, R59 줄 세우기).
바탕 코드: v20-H12 TPU2(`analysis_v20/H12_tpu2/`, design 7f56087, 빌드 317e2af·11c4807) — 복사해서 고침. 다른 가설 폴더는 읽기만.

## 1. 가설 한 줄
A q14v5 칸과 **같은 구조·같은 출력 꼴**(R51: Qwen3-14B-Base 앞 24층, PEFT LoRA r16 α32 7투영 × 24층, 8깊이 평균 풀링 + LayerNorm + plain·centered 머리)을 **베이스부터** Open Pool 판 20의 쓸 수 있는 행 전부(155,836행, TPU2와 같은 데이터) + B0 학습 fold로 학습하면, B0 5 fold OOF 단독 BA가 공개 q14v5 B0 정직 OOF(**0.6346**)보다 높다.

## 2. 바꾸는 요소 (TPU2 대비)
하나의 축 = **칸(베이스 모델)**: Qwen3-8B 앞 24층 → Qwen3-14B 앞 24층. 이것 때문에 생기는 실행 차이 하나 = **모델을 2칩에 나눔**(bf16 몸통 + 임베딩 17.4GB > 칩 하나 16.9GB). 데이터·stage 1 DP 수학(전역 120행 = 15행 조각 8개, 조각마다 손실 평균)·stage 2 레시피·A 꼴 내보내기는 TPU2 그대로.

## 3. 나누기 방식: torch_xla **SPMD**, 메시 (4 데이터, 2 모델), 프로세스 1개 — 고른 까닭
| | SPMD 4 × 2 (고름) | 층 나누기 × 데이터 병렬 4묶음 |
|---|---|---|
| 수학 | 프로그램은 칩 하나 판 그대로, 나누기는 주석(`xs.mark_sharding`)뿐. GSPMD 나누기는 값을 바꾸지 않음(메모리·속도만 바뀜) → 일치 위험은 **내가 고친 학습 고리**에만 있고, 그것은 CPU에서 TPU2 코드와 비교 가능 | 2칩 사이 활성·기울기 주고받기를 손으로 짬 |
| 집합 연산 | 데이터 축 기울기 평균을 컴파일러가 넣음(손 all-reduce·rendezvous·mesh_reduce 없음) | torch_xla 다중 프로세스에 프로세스 사이 p2p send/recv API가 없음. 한 프로세스가 칩 2개를 갖는 판은 v5e-8(2×4)에서 `TPU_CHIPS_PER_PROCESS_BOUNDS` 조합을 실측 없이 맞춰야 함 |
| CPU 시험 | PJRT CPU 가상 장치 8개(`CPU_NUM_DEVICES=8`)에서 같은 SPMD 프로그램이 돎(Kaggle CPU 커널; 이 서버는 aarch64라 torch_xla 휠 없음) | gloo로 흉내는 되나 TPU 길과 코드가 다름 |
→ SPMD를 고릅니다.

- **나누기 주석**(Megatron 꼴): q·k·v·gate·up 몸통 `weight[out,in]` → ('model', None), LoRA B[out,r] → ('model', None), LoRA A 복제. o·down 몸통 → (None, 'model'), LoRA A[r,in] → (None, 'model'), LoRA B 복제. 임베딩 [V, D] → ('model', None). 정규화·머리 복제. 입력 ids·mask [B, L] → ('data', None). heads 40 / 2 = 20, kv 8 / 2 = 4 → 나눠짐.
- **장치 올리기**: 몸통 전체를 한 번에 `.to(xla)` 하면 SPMD에서 칩마다 복제(17.4GB) → OOM. **파라미터 하나씩** 올리고 바로 나누기 주석(가장 큰 한 개 178MB만 잠깐 복제).
- **stage 1**: 전역 배치 = TPU2 BandSampler 그대로 15행 조각 8개(같은 seed → 같은 행), 이어 붙여 120행 한 텐서(데이터 축 4로 나뉘어 묶음마다 30행). 손실 = 조각마다 TPU2 손실(plain 가중 평균 + centered, A 행렬은 조각 안 묶음만) → 8조각 평균 = TPU2 `reduce_gradients`(rank 평균)와 같은 기울기. lr × 2(TPU2와 같음), 1 epoch = 1,299 step, warm-up 10 %, 점검 4번(2,699행). 재시도: 조각 9행 × 8 = 72(묶음마다 18행), lr 그대로(TPU2 BS_RETRY 9와 같음).
- **stage 2**: 6일(f0..f4, full)을 **차례로** 8칩 전부에서(칩 2개짜리 일을 4개 동시에 띄우는 프로세스 경계가 없어서). 레시피 그대로 배치 15행(GroupSampler, ntl_tpu.py와 같은 seed) + 가중치 0인 덧댐 1행 = 16행(데이터 축 4로 나눔). 덧댐 행은 손실 가중 0·centered keep 0·자기 묶음만이라 값이 같음. 몸통은 한 번만 올리고, 일마다 LoRA·머리를 stage 1 가중치로 되돌린 뒤 새 옵티마이저. 끝에 held-out 점검 1번 → A 꼴 폴더 + 원 `.pt`(TPU2와 같은 꼴).
- **A 꼴과의 관계(keep 27)**: A Av20c 셀 26 q14v5 줄은 `keep 27, layers [2..24], max_len 384, eos 없음, no_final_norm 없음`. keep 27에서 final norm은 hs[27]에만 걸리고 hs[2..24]는 층 출력 그대로 → **학습은 END 24 + final norm 끔**(hs[24] = 층 23 출력)과 수학적으로 같고 24 ~ 26층 계산(12.5 %)을 아낌. 우리 어댑터는 0 ~ 23층 LoRA만 가짐(A 로더는 있는 키만 합침). CPU 시험에서 **A `l24_predict` 원문을 keep 27**로 돌려 확인(작은 몸통 30층).
- **베이스 읽기**: Kaggle Model `qwen-lm/qwen-3/Transformers/14b-base/1`(= A 판, 8 shard)에서 0 ~ 23층·임베딩이 든 shard 1 ~ 5(19.7GB)만 임시 디스크로 복사, index를 그 키로 줄여 바로 적재(TPU2의 자르기 저장 17GB 단계 없음). 없으면 HF `Qwen/Qwen3-14B-Base`(같은 파일).
- dtype: 몸통 bf16, LoRA·머리 fp32, bf16 autocast, torch_xla checkpoint(층마다) — TPU2와 같음. CPU 일치 시험만 fp32(`H13_FP32=1`).

## 4. 데이터
- 기본 = TPU2와 같은 **155,836행**(`blkbeansoymilk/ntl-v20h12-data` v1 재사용: `pool_h12.parquet` sha256 `52b4e4b7…`, `fold_B0.csv` `d975679e…`). 토크나이저는 Qwen3-8B와 같은 어휘(14B 판 것을 씀).
- **판 22 정리판(정보만, 쓸지는 S1이 tpul24·TPU2 결과 뒤 정함)**: 로컬 `out/v20/T/pool22/ntl_open_pool.parquet`(348,023행, crtproduction CC BY-SA 4.0, 12-08 판)에 `cosmorin/how-to-clean-the-ntl-open-pool-two-filters`(Apache 2.0) 규칙(① `flag_kb_proxy_after_ruling`·`flag_train_prompt_regen`·served-model 불일치 뺌 → ② filter A: fable × `abdullah1afify/ntl-generations` 뺌 → ③ filter B: TF-IDF(단어, stop_words english, sublinear, train+풀 fit) train 최대 cos ≥ 0.3 뺌) + 우리 거르개(train·test 글 키 겹침, 빈 글·중복)를 CPU로 셈(`pool22_count.py`). **R52 대조 조건**: ystsuji `openai_codex_gen`·`claude_code_gen` 출처 행을 뺀 판과 넣은 판의 행 수·클래스 수를 함께 적고, 쓸 때는 "뺀 판"이 기본(넣은 판은 뺀 판과의 대조 run이 있을 때만). 결과는 result.md에 적음(이 design의 판정·관문과 무관).

## 5. 세션 채우기 (R58, `main_queue.py` 새로 씀)
1. 준비 q14v5(shard 복사·토큰화 158k) → **q14v5 stage 1 SPMD**(1 epoch) → **stage 2 ×6 차례로**.
2. 남은 시간 ≥ **2.0h**이면 **q14v5e2**: q14v5 stage 1 가중치에서 이어 stage 1을 epoch = min(2, 맞춤)(맞춤 = (남은 − stage 2 실측 × 1.3 − 0.35h) / q14v5 stage 1 실측 h/epoch), 맞춤 < **0.3**이면 건너뜀, lr × 1, 새 warm-up/cosine → stage 2 ×6 → `q14v5e2_*`. (TPU2 q8v5e2와 같은 규칙, 보조)
3. 안전 멈춤 `TIME_LIMIT_H 8.3`(push 시 min(8.3, 남은 TPU − 0.3)), stage 1 멈춤 = 끝 − (stage 2 추정 × 1.3 + 10분). 칸마다 끝나면 A 꼴 폴더·OOF가 디스크에 남음. 실패 재시도: 1차 조각 15 → 2차 조각 9(stage 1이 이미 끝났으면 남은 stage 2 일만).
- 다른 칸(q8v5·ll8v5)을 남는 시간에 붙이지 않는 까닭: TPU2가 같은 세션 주에 그 둘을 이미 돎(같은 데이터) — 겹침. 판 22 데이터 판은 S1 결정 전이라 넣지 않음.

## 6. 시간 셈 (추정; 근거 cl6b2 실측 Llama-3B 19층(비임베딩 1.91B) 19.8 rows/s/칩, 계산량 비례 → Qwen3-14B 24층 7.93B ≈ **4.8 rows/s/칩**, 텐서 나누기 통신 효율 0.75 → 전역 약 **28.6 rows/s**)
| 단계 | 전역 28.6 rows/s | 반 속도 14.3 rows/s |
|---|---|---|
| 준비(shard 5개 19.7GB 복사, 토큰화 158k, 장치 올리기) | 0.6h | 0.6h |
| 컴파일(stage 1 길이 통 8 + 점검 꼴 + stage 2 통 8, 14B SPMD 꼴당 1 ~ 3분) | 0.5h | 1.0h |
| q14v5 stage 1: 155,836행 = 1,299 step × 120 | **1.51h** | 3.03h |
| q14v5 stage 2 ×6 차례로(학습 27.0k행, 배치 16이라 stage 1의 60 % 속도) + 점검 | 0.44h | 0.87h |
| q14v5e2(남은 ≥ 2h, 맞춤) + stage 2 | 2.0 epoch 3.02 + 0.44h | 0.36 epoch 1.08 + 0.87h |
| 결과·복사 | 0.15h | 0.15h |
| **합 / 상한 8.3h** | **약 6.7h(81 %)** | **약 7.6h(91 %)** |
- 맞춤 문턱 0.3을 0.5(TPU2)보다 낮춘 까닭: 반 속도에서 e2가 0.36 epoch라 0.5면 건너뛰어 5.6h(68 %)로 R58 70 % 아래가 됨.
- **메모리(추정, 칩당)**: 몸통 7.93B × 2B / 2 = 7.9GB + 임베딩 1.56 / 2 = 0.8GB + LoRA 38.6M fp32·기울기·Adam 0.6GB + checkpoint 층 입력(묶음 30행 × 384 × 5120 bf16 = 118MB × 24, 모델 축에서 복제) 2.8GB + 한 층 재계산(주의 점수 30 × 20머리 × 384² fp32 354MB, MLP 중간 30 × 384 × 8704 bf16 × 3 = 0.6GB) 약 1.5GB ≈ **13.6GB / 16.9GB**. 재시도(묶음 18행) ≈ 12.0GB. stage 2(묶음 4행) ≈ 9.5GB.
- 출력(추정): A 꼴 폴더 칸당 6 × 어댑터(38.6M fp32 = 154MB) + 원 `.pt` 같은 크기 → 칸 2개 약 3.8GB + npz·로그.

## 7. 관문 (결과 전 고정, R59) — **push는 S1, 이 T1은 push 안 함**
- tpul24(`ntl-v20-h11-tpul24`) OOF ≥ **0.600** → **TPU2 COMPLETE 30분 안에 TPU3 push**(TPU2 판정 안 기다림).
- tpul24 < **0.580** 또는 실행 실패 → TPU3 내지 않음(TPU 베이스부터 계열 다시 매김, R50).
- 0.580 ~ 0.600 → S1 결정(기본: 내지 않음; TPU2 문턱과 같은 띠).
- TPU2가 **코드로** 실패하면 고친 TPU2가 TPU3보다 먼저. (TPU2가 메모리·시간으로 부분 실패해도 TPU3 코드 길은 따로라 TPU3는 관문대로.)
- 커널 바이트에 이미 구운 것: tpul24·TPU2 결과에 따라 바뀌는 값 없음(데이터 = 판 20). S1이 판 22를 고르면 데이터셋만 바꾼 새 판을 지음(그때 이 design에 덧붙임 커밋).

## 8. 판정 (결과 전 고정, R55)
- **실행 판정(먼저)**: q14v5 stage 1 끝(멈춤이면 "부분") + stage 2 6일 중 ≥ 5 done.
- **q14v5(주)**: 5 fold OOF(stage 2 plain log-prob, 2,699행) 단독 BA vs 공개 q14v5 B0 정직 OOF `out/v20/H7/kaushik_ref/judge_q14v5/q14v5_oof_B0.npz`(**0.6346**, sha256 `be6466f3…`, H7 judge가 B0 순도 1.000 확인), `ntl_eval.Base.delta`(프롬프트 paired bootstrap 95 %), `judge_h13.py`(= judge_h12 꼴).
  - **A 칸 바꾸기 후보**: Δ ≥ **+0.010**이고 구간 아래 > 0 → GPU 0.3h check_swap + R54 확신도 가드(문턱은 그때 결과 전에 적음).
  - **묶음**: 0 < Δ < +0.010. **FAIL**: Δ ≤ 0.
- **q14v5e2(보조)**: 같은 틀·같은 기준. q14v5가 후보이고 e2도 후보면 OOF 높은 쪽 하나를 A 후보로. q14v5가 후보가 아니고 e2만 후보면 "묶음(재확인 필요)"(선택 편향).
- 보조(판정 밖): stage 1 끝 2,699행 BA, TPU2 q8v5 OOF 대비 Δ(같은 데이터, 칸 크기 효과), fold별 BA, 고침·망침.
- 중간 점검 ≥ 4번: stage 1 4번(2,699행) + stage 2 끝 6번(칸마다).

## 9. 실패 기준 (빌드 단계, 결과 전 고정)
- **나누기 일치**(작은 몸통, fp32, LoRA dropout 0, 같은 seed·같은 행): (a) SPMD 메시 (4, 2) on PJRT CPU 가상 장치 8개 vs (b) 같은 코드 나누지 않은 판(torch CPU) — stage 1 끝 점검 logit과 stage 2 held-out logit **max |Δ| ≤ 1e-2**. 덧붙여 로컬에서 (b) vs TPU2 코드(`ntl_dp.py single accum 8` + `ntl_tpu.py`) ≤ 1e-2(내가 고친 학습 고리 = TPU2 수학 확인).
  - (a)가 1e-2를 넘거나, Kaggle CPU에서 가상 장치 ≥ 2개 SPMD를 돌릴 수 없어 (a)를 못 재면 → **나누기를 버리고 대체 판**: TPU2 코드 그대로 **ll8v5·q8v5 판 22 데이터 판**(칩 하나에 드는 칸, 판 22 정리판에서 ystsuji codex·claude_code 뺀 판, 새 데이터셋·새 슬러그)을 TPU3로 지음. (b) vs TPU2 코드가 넘으면 내 고리를 고쳐 다시(코드 일치 탐침, R55 K0류).
- **A 꼴 일치**: A Av20c `l24_predict` 원문(fp32로 바꿈, **keep 27**) vs 학습 코드 stage 2 예측 max |Δlog p| < 1e-3, argmax 같음. 대조: keep 27에서 우리 어댑터가 `no_final_norm` 판과 같아야 함(hs[24] 앞에 norm 없음 확인).
- **XLA 길**: Kaggle CPU 커널(쿼터 0, expq)에서 torch_xla 2.8.0 SPMD로 노트북 셀 전부(QUICK, 작은 몸통 bf16) → A 꼴 폴더 12개 + oof.npz. 못 하면 result.md에 "안 함"과 까닭.
- **어느 쪽이든 TPU2 COMPLETE 시각에 push할 카드 하나**(q14v5 SPMD 판 또는 대체 판)를 result.md에 슬러그·명령으로 둠.

## 10. 예산·외부 자료
- TPU 0(push 안 함), GPU 0, 제출 0, CPU 4 ~ 6h(로컬 시험 + Kaggle CPU 커널 쿼터 0). 14B 가중치는 받지 않음(디스크 84 %, config·index만 HF에서 받음 40KB).
- 외부 자료(카드 칸): 베이스 **Qwen3-14B-Base**(Qwen, Apache 2.0, Kaggle `qwen-lm/qwen-3/Transformers/14b-base/1` 2025-04-28 판 = A가 붙인 판; HF `Qwen/Qwen3-14B-Base` 대체), 코드 `aikhmelnytskyy/name-that-llm-cl6-llama3b-lora24-tpu-public`(apache-2.0, 12-08 판; LoRA24 부분 elevenp1gff MIT) → TPU2 경유, 풀 Open Pool 판 20(crtproduction CC BY-SA 4.0, 우리 사본 sha256 `135ab360…`), 판 22 정리 규칙 `cosmorin/how-to-clean-the-ntl-open-pool-two-filters`(Apache 2.0, 12-11 판; 필터 원작 nishantdahal), 기준 q14v5 B0 OOF(공개 `kaushikkaushik/ntl-honest-oof-l24-readers` → 우리 H7 변환, `dhruvtibarewal/nlm-l24-adapters-v5` 출력, MIT). 남이 학습한 가중치는 학습에 쓰지 않음(베이스부터).
- 기대(추정, 반성 23회 3.1): A 위 +0.001 ~ +0.002(2칩 코드 위험 0.5 반영). A q14v5 몫 3.0/10.5 = 0.29 > q8v5 0.19.
- 커널: 새 슬러그 `blkbeansoymilk/ntl-v20-h13-tpu3`, TpuV5E8, internet 켬, 입력 = 대회 + `ntl-v20h12-data` + Kaggle Model `qwen-lm/qwen-3/Transformers/14b-base/1`.
