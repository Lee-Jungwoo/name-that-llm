# v20-H16 design: TPU warm-start 묶음 — 공개 v5 어댑터에서 시작해 A 칸 q8v5 · ll8v5 · q14v5의 5 fold + full을 한 TPU 세션에

작성: T1 "실험 v20-H16"(task_582a9984d286, 자기 dispatch ctx_6da8df8b1a3d), 2026-12-12 02:3x KST. **결과 전 커밋**(빌드 · CPU 시험 · push 전).
상위: S1 "가설 제안"(ctx_e33261833b1a). 근거: v20-H11 FAIL(a06b18c, 베이스부터 −0.0745), #4 K0 PASS(v20-H10), spec_v20 R49 ~ R61(덧붙임 6 · 7 · 8).
바탕 코드(복사해서 고침, 원 폴더는 읽기만): v20-H12 TPU2(칩마다 프로세스 1개, A 꼴 내보내기), v20-H13 TPU3(SPMD 4 × 2, shard만 복사), v20-H10 `q8ws.py`(warm-start 레시피 · K0), v20-H15(q14v5 keep 24 + final norm 끔 = A keep 27).
비교 기준 줄(R18): 판정 시점 v 기준 구성 = v20(Av20c, LB 0.729). 이 카드는 칸 단독 비교이고, 기준은 같은 칸의 공개 정직 B0 OOF입니다.

## 1. 가설 한 줄
A의 L24 세 칸(q8v5 · ll8v5 · q14v5)의 fold 어댑터 `<칸>_fk`를 공개 `<칸>_fk`에서 이어 학습하면(#4 레시피: 추가 행 5,004 × 1 → B0 fold k를 뺀 대회 행 × 1), 칸마다 B0 5 fold OOF 단독 BA(A `l24_predict` fp16 꼴)가 공개 정직 OOF보다 +0.010 이상 오른다. full 어댑터(`<칸>`)는 공개 full에서 같은 레시피(대회 행 전부)로 이어 학습한다. 출력은 같은 구조 · 같은 꼴(R51).
- **바꾸는 요소 하나**: 칸의 학습 가중치(LoRA A · B + heads.pt 20개). 구조 · 키 · shape · dtype · 토큰화 · 풀링 · 머리 · A 가중은 그대로. q14v5 24 ~ 26층 LoRA 42개는 공개 바이트 그대로(H15 3장).
- H11과 다른 점: **베이스부터가 아니라 공개 어댑터에서 시작**, 학습 데이터 = #4와 같은 추가 행 5,004 + 대회 행(판 20 77,820행 아님), 손실 · 묶음 · lr = H10 레시피(cl6 레시피 아님).
- 누수: 공개 `<칸>_fk`는 B0 fold k를 뺐습니다(v20-H7: q8v5 짝 [0..4] 순도 150/150; ll8v5 · q14v5 kaushik_ref judge "fold 다름 PASS(B0)"). fold k 일은 fold k 행을 학습에 쓰지 않습니다.

## 2. 외부 자료 칸

| 자산 | slug | 올린 이 | 라이선스 | 판 |
|---|---|---|---|---|
| 시작 가중치 q8v5 · ll8v5 · q14v5 (각 full + f0..f4) | `dhruvtibarewal/nlm-l24-adapters-v5` | Dhruv Tibarewal | MIT | 파일 날짜 2026-10-25 04:46 UTC(A가 붙이는 판), PEFT 0.21.2, r 16, α 32, dropout 0.05, 7 모듈. 키: q8v5 · ll8v5 336(0 ~ 23층), q14v5 378(0 ~ 26층), fp32. heads.pt 20개, meta.json 없음(A LABELS 순서) |
| 베이스 q8v5 | `qwen-lm/qwen-3/Transformers/8b-base/1` (Qwen/Qwen3-8B-Base) | Qwen | Apache 2.0 | 1(A `B8`과 같음) |
| 베이스 ll8v5 | `alexchilton/llama-3-1-8b-base/Transformers/default/1` (Meta Llama 3.1 8B base, 어댑터 config `unsloth/Meta-Llama-3.1-8B`) | alexchilton(재업로드), Meta(원) | **Llama 3.1 Community License** | 1(A `BL`과 같음, Av20c `model_sources`) |
| 베이스 q14v5 | `qwen-lm/qwen-3/Transformers/14b-base/1` (Qwen/Qwen3-14B-Base) | Qwen | Apache 2.0 | 1(A `B14`와 같음) |
| 추가 행 5,004 | 우리 `out/v20/H2/rows_nq8_p0.parquet`(= `blkbeansoymilk/ntl-v20h2-data` v1, #4 P0 · H15와 같은 파일) ← Open Pool 판 20 | crtproduction(원), 우리(고름) | CC BY-SA 4.0 | 판 20 |
| 기준 OOF | `out/v20/H7/judge/q8v5_oof_B0.npz`, `out/v20/H7/kaushik_ref/judge_{ll8v5,q14v5}/*_oof_B0.npz` (= bank `amanatar/ntl-pb115-depth512-and-multifamily-oof-bank` `m_*`) | amanatar(bank), 우리(변환) | CC BY-SA 4.0 | bank 12-09 05:54 UTC, sha256 `b966a2f0…` |
| 코드 바탕 | `aikhmelnytskyy/name-that-llm-cl6-llama3b-lora24-tpu-public`(cl6 TPU, H11 ~ H13 경유) | aikhmelnytskyy | apache-2.0(LoRA24 부분 elevenp1gff MIT) | 12-08 판 |

- 새 비공개 데이터셋 `blkbeansoymilk/ntl-v20h16-data`: `rows_nq8_p0.parquet`(바이트 그대로), `fold_B0.csv`(H7, train 글 없음), `pub_oof_B0.npz`(세 칸 공개 OOF, **A LABELS 순서로 바꿔** ids · lp). 8B · 14B 가중치는 서버에 받지 않습니다(디스크 85 %).

## 3. 레시피와 TPU 실행 꼴

### 3.1 학습 레시피 (H10 3장 그대로, TPU로 옮기며 바뀐 곳만)
- 망: cl6_load(H11 ~ H13)와 같은 계산 = A `l24_predict`: keep 24, 층 [2,4,6,8,12,16,20,24] 첫 토큰 가린 평균 풀링, 깊이마다 LayerNorm, plain · centered Linear, LoRA r16 α32 dropout 0.05 × 7투영 × 24층(fp32 인자, 활성 dtype으로 곱함). q8v5 · ll8v5 = final norm 켬(A 줄 keep 24, `no_final_norm` 없음). q14v5 = END 24 + final norm 끔(A keep 27과 같은 수, H13 · H15). EOS 없음, max 384, 글 정리 없음. Llama는 BOS가 첫 토큰(가림).
- 시작: 공개 `<칸>_fk`(full 일은 공개 `<칸>`)의 LoRA A · B와 heads.pt를 그대로 읽음.
- 순서: **추가 행 5,004 × 1 epoch → 대회 행(B0 fold ≠ k; full은 2,699행 전부) × 1 epoch**. 단계마다 새 옵티마이저 · 새 일정.
- 묶음: H10 `micro_batches` 그대로(프롬프트 묶음 안에서 3행씩 자른 micro, 남는 1 ~ 2행 그대로, 순서 섞음). **업데이트 = micro 6개(accum 6), 최대 18행.**
- 손실: micro마다 CE(plain(drop z)) 평균 + (micro ≥ 2행이면) CE(centered(drop(z − micro 평균))) 평균, 업데이트 안 micro 수로 나눔. 머리 dropout 0.1, class weight 없음, smoothing 없음.
- 옵티마이저: AdamW(β 0.9 / 0.999, eps 1e-8, wd 0.01 두 그룹), LoRA 5e-5, 머리 · norm 5e-4, warmup 10 % → 코사인(0까지), clip 1.0.
- **TPU로 옮기며 바뀐 곳**(값이 같은 것과 다른 것을 나눔):
  - (같음) 업데이트 하나 = 고정 꼴 조각 여럿의 기울기 합. micro마다 3칸(모자란 칸은 가중 0, 자기 묶음), 행 가중 1/(micro 행 수 × 업데이트 micro 수). centered는 micro 안 평균(A 행렬, H11 ~ H13과 같은 꼴). 그래서 조각 크기와 상관없이 H10의 업데이트 기울기와 같은 식입니다(CPU 시험 4장 (b)에서 H10 식으로 다시 셈한 손실과 비교).
  - (같음) 8B: 조각 = micro 3개 = 9행 × accum 2(**H11 실측: BS 15는 컴파일 때 HBM 초과 16.07 / 15.75 GB, BS 9 peak 12.09 GB**). 재시도(OOM) = micro 2개 = 6행 × accum 3.
  - (같음) q14v5 SPMD: 조각 = micro 6개 = 18행 + 가중 0 덧댐 2행 = 20행(데이터 묶음 4개 × 5행), accum 1. 재시도 = 9행 + 3 덧댐 = 12행 × accum 2.
  - (다름) 정밀도: 몸통 bf16 + bf16 autocast(TPU; H10은 fp16 autocast + GradScaler). GradScaler 없음 → "건너뜀 > 2 %면 멈춤"은 "손실 비유한 업데이트 > 2 %면 그 일 멈춤"으로 바꿈(비유한 업데이트는 옵티마이저 걸음을 건너뜀). 판정은 fp16 A 꼴로 다시 잼(R61, 6장).
  - (다름) 층마다 checkpointing은 torch_xla checkpoint(preserve_rng_state False: 재계산의 LoRA dropout 마스크가 다름, H11과 같은 작은 기울기 잡음).
- 중간 점검(B0 fold k 단독 BA, 학습 꼴): 시작 1(= K0 예측) + 추가 단계 2 + 대회 단계 3 = **6점**(H10과 같음). full 일은 held-out이 없어 점검 없음.

### 3.2 일마다 K0 문 (커널 안, 결과 전 고정)
- fold k 일: 공개 `<칸>_fk`를 읽은 직후, 업데이트 전 학습 꼴(bf16) 예측으로 fold k 행 전부(약 540행)를 셉니다. 공개 OOF(`pub_oof_B0.npz` 같은 행, A LABELS 순서)와 **행 중심 cos 중앙값 ≥ K0_COS(0.999)이고 argmax 일치 ≥ K0_ARG(0.98)**가 아니면 그 일을 멈추고 `k0_<칸>_fk.json`에 적습니다(내보내기 없음, 나머지 일은 계속).
- full 일: 비교할 정직 OOF가 없습니다. 같은 칸 fold 일들의 K0 결과 파일을 학습 전 최대 20분 기다리고, **하나라도 PASS면 진행, 모두 FAIL이면 멈춤**, 하나도 안 나오면 진행하고 "K0 미확인"으로 적습니다.
- 이 문은 로더 · 키 대응 · 라벨 순서 · final norm · BOS 처리 버그를 잡는 장치입니다. H11 FAIL이 부분적으로 길 문제였는지도 이것으로 봅니다(q8v5 K0가 PASS면 cl6 길의 순방향 계산은 A와 같다는 뜻 → H11 FAIL은 학습 쪽 원인).
- **bf16 여유(K0류, R55 허용 범위를 미리 적음)**: 공개 OOF는 fp16 A 꼴이고 TPU 예측은 bf16입니다. 빌드 단계의 실가중치 CPU 점검(5장 (r))에서 **fp32 경로 cos 최소 ≥ 0.999인데 bf16 경로만 문턱 아래**이면(코드는 맞고 정밀도 차), 그 칸의 K0_COS · K0_ARG를 bf16 실측값 − 여유(cos 0.002, argmax 0.03)로 내려 커널에 굽고 커밋에 "결과 전, K0류 정밀도 고침"으로 적습니다. 그래도 문의 바닥은 cos 중앙값 0.995 · argmax 0.90입니다(그 아래는 정밀도로 설명이 안 됨 → 버그).

### 3.3 H11 stage 2 첫 step "loss nan" 원인 (H11 로그로 확인함)
- **무해함, 로그 자리표시**: `ntl_tpu.py` 진행 줄은 `REC['loss%d'][-1] if REC[...] else float('nan')`로 손실을 찍는데, 손실은 100 step마다(또는 끝에) 평균해 `REC`에 넣습니다. 진행 줄은 시작 직후(lastp = 0) 한 번 찍히므로 step 1에서는 `REC`가 비어 nan이 찍힙니다. stage 1 step 1 · step 12 줄도 같은 이유로 nan입니다(각 일 try2 로그에 3건씩).
- 근거: 6일 `job_*.npz`의 `loss1`(87점) · `loss2`(5 ~ 6점)가 **모두 유한**(첫 값 3.73 · 3.95 · 3.81 · 3.77 · 3.77 · 3.84, stage 2 첫 값 3.12 ~ 3.36). stage 2 step 287 줄은 loss 2.4693으로 정상.
- 고침: H16 진행 줄은 버퍼가 비면 "loss -"로 찍고, 손실 유한 검사는 버퍼의 실제 값으로 합니다.
- 덧붙여 H11 로그에서 본 것: **6일 모두 try 1(BS 15)이 컴파일 때 HBM 초과**(16.07 / 15.75 GB)로 죽고 try 2(BS 9)로 돌았습니다. 그래서 H16 8B 조각은 처음부터 9행입니다.

## 4. 일 목록 · 칩 배치 · 시간 (R58)

### 4.1 일 목록 (우선순위 순)
| 순서 | 묶음 | 일 | 실행 꼴 |
|---|---|---|---|
| 1 | q8v5 | f0..f4, full (6) | 칩 하나씩(프로세스 6개 동시) |
| 2 | ll8v5 | f0..f4, full (6) | 칩 하나씩 |
| 3 | q14v5 | f0..f4, full (6) | SPMD 1 프로세스, 8칩, 메시 (4 데이터, 2 모델), 일은 차례로 |
| 4 | q8v5x2 | f0..f4, full (6) — 추가 행 × 2 epoch, 나머지 같음 | 칩 하나씩 |
| 5 | ll8v5x2 | 같음 | 칩 하나씩 |
| 6 | q14v5x2 | 같음 | SPMD |
- 칩 배치 규칙: 칩 하나 일은 빈 칩에 순서대로. SPMD 묶음은 8칩이 모두 빌 때만 시작. 다음 차례가 SPMD인데 칩 일부가 바쁘면, 뒤 순서의 칩 하나 일을 빈 칩에 당겨 넣되(채우기) **그 일의 예상 끝이 지금 도는 일의 가장 늦은 예상 끝 + 0.35h 안**일 때만.
- x2 변형(4 ~ 6)은 R58 70 % 채우기 몫입니다. 판정에서는 보조(6장).

### 4.2 시간 셈 (추정; H11 실측 **7.3 rows/s/칩**(8B 24층, 9행 조각, checkpointing) 기준)
- 칸(조각 칸) 수: 추가 행 5,004행 = 프롬프트 묶음 1,756개 → micro 2,535개 → 업데이트 423 · 칸 7,605. 대회 행 fold 일 약 2,159행 → micro 약 760 · 칸 약 2,280(full 2,699행 → 약 2,850). **fold 일 약 9.9k 칸**(실제 행 7.2k, 채움 72 %).
- 8B fold 일: 9.9k / 7.3 = 0.38h(Llama × 1.15 = 0.43h) + 적재 · 컴파일 약 0.15h + 점검 6 × 540행(추론 약 3배 빠름) 0.04h + 내보내기 0.01h → **q8v5 약 0.6h, ll8v5 약 0.65h**. x2 변형은 +0.29h(Llama +0.33h).
- q14v5 SPMD: 업데이트마다 20칸 전역, 속도 약 18 rows/s 전역(14B 계산 1.73배, 2칩 나누기 효율 0.75, 묶음마다 5행이라 효율 0.8; 추정) → fold 일 550 업데이트 × 20 / 18 = 0.17h + 점검 0.03h → 일 0.2h, 6일 1.2h + 올리기 · 컴파일 0.3h = **1.5h**(반 속도 2.7h). x2 6일 약 1.9h.
- 준비: 8B 두 벌은 필요한 shard만 임시 디스크 복사(약 16 · 17 GB, H13 방식, 자르기 저장 없음), 14B shard 1 ~ 5(19.7 GB)는 1 · 2번 도는 동안 미리 복사. 토큰화는 7,703행 × 3이라 몇 초.

| 시각(추정, h) | 칩 0 ~ 5 | 칩 6 ~ 7 |
|---|---|---|
| 0 ~ 0.2 | 준비(q8v5 · ll8v5 shard 복사) | 준비 |
| 0.2 ~ 0.8 | q8v5 f0..f4, full | ll8v5 f0, f1 |
| 0.85 ~ 1.5 | ll8v5 f2, f3, f4, full(칩 4개) + q8v5x2 f0..f3 채우기(칩 4개, 0.9h, 예상 끝 +0.25h 안) | |
| 1.8 ~ 3.3 | **q14v5 SPMD 6일**(8칩) | |
| 3.3 ~ 4.3 | ll8v5x2 ×6 + q8v5x2 f4, full | |
| 4.3 ~ 6.2 | **q14v5x2 SPMD 6일** | |
| 6.2 ~ 6.35 | 결과 셀 | |
- **합 약 6.35h / 8.3h = 77 %**(R58 70 % 넘음). 반 속도면 우선순위 1 ~ 3이 약 5.5h, x2 변형은 시간 맞춤으로 잘림(일을 시작하기 전 남은 시간 < 예상 × 1.2 + 0.1h면 시작 안 함).
- 안전 멈춤: `TIME_LIMIT_H` = push 때 min(8.3, 남은 TPU − 0.3). 일 안에서는 마감 전 멈추면 그 일은 "부분"으로 적고 내보내지 않습니다(부분 어댑터는 판정에 안 씀).
- 칩 메모리(추정): q8v5 9행 조각 = H11 실측 peak 12.09 GB. ll8v5 = 몸통 +1.0 GB, MLP 활성 +17 % → 약 13.3 GB / 15.75. q14v5 칩당 몸통 8.7 GB + checkpoint 입력 약 0.5 GB + 재계산 약 1 GB ≈ 10.5 GB.
- 출력(추정): A 꼴 폴더 8B 121 MB × 24 + 14B 180 MB × 12 ≈ 5.1 GB + npz · 로그. 원 `.pt`는 쓰지 않음(A 꼴이 원 가중치를 그대로 담음: fp32 LoRA + fp32 머리).

## 5. 빌드 단계 점검 · 실패 기준 (결과 전 고정)
- (c) **CPU 시험 길**(작은 Qwen3 · 작은 Llama · 작은 Qwen3 30층, 진짜 토크나이저, 가짜 공개 어댑터 = 무작위 LoRA · 머리를 공개 파일 꼴로 저장): 노트북 셀 전부(QUICK, `REQUIRE_XLA 0`, q14v5 = backend cpu). 확인: 일 18개 done(x2 제외 판), K0 문이 가짜 공개 OOF(같은 코드로 미리 만든 예측)에 PASS, 일부러 라벨 순서를 바꾼 OOF에 FAIL, 내보낸 폴더 = 공개 파일 셋(config 바이트 · 키 순서 · shape · dtype, q14v5 24 ~ 26층 42개 바이트 그대로), **A `l24_predict` 원문(fp32로 바꿈)으로 읽은 예측 vs 학습 코드 끝 예측 최대 |Δlog p| < 1e-3**, argmax 같음(q14v5는 A keep 27).
- (b) **H10 식 일치**: 같은 seed · 같은 micro 순서 · fp32 · dropout 0에서, 내 조각 · accum 학습(9행 × 2, 6행 × 3, SPMD 꼴 20행 × 1)의 첫 3 업데이트 뒤 LoRA · 머리가 H10 식(micro마다 손실 / micro 수, 6 micro 합 뒤 한 걸음)으로 직접 돌린 값과 최대 차 < 1e-4.
- (x) **XLA 길**: Kaggle CPU 커널(expq, 쿼터 0, torch_xla 2.8.0, PJRT CPU 가상 장치 8)에서 노트북 셀 전부(QUICK, 작은 몸통 bf16, SPMD 포함). 못 하면 result에 "안 함"과 까닭.
- (r) **실가중치 적재 점검**(브리프 실패 기준): Kaggle CPU 커널(쿼터 0)에 세 베이스 · 공개 어댑터를 붙이고, 우리 학습 코드 길로 공개 `<칸>_f0`를 읽어 B0 fold 0 행 32개(`RandomState(0)`)를 예측 → 공개 OOF와 비교. q8v5 · ll8v5: fp32 경로 **cos 최소 ≥ 0.999**, bf16 경로 cos 중앙값 · argmax(3.2 bf16 여유 근거). q14v5: fp32가 CPU 메모리(30 GB)에 안 들어 bf16만 → **cos 중앙값 ≥ 0.999**(H15 (b′)와 같은 꼴). **cos가 문턱 아래인 칸은 커널에서 뺌**(나머지로 지음). 셋 다 안 되면 push할 카드 없음으로 보고.
- (r)를 이 T1 시간 안에 못 끝내면: 커널 바이트는 세 칸 그대로 두고, 커널 안 K0 문이 같은 일을 TPU에서 합니다(그 칸 일만 멈춤). result에 "(r) 대기"로 적고 S1에 넘깁니다.

## 6. 판정 (결과 전 고정, R55: 성능 문턱은 결과 뒤 안 고침)
- **실행 판정(먼저)**: 칸마다 6일 중 ≥ 5 done(K0 PASS + 끝까지). f0..f4 중 빠진 fold가 있으면 그 fold를 뺀 행에서만 재고 "부분"으로 적음(문턱 같음).
- **주 입력 = A 꼴 fp16 OOF**(R61): TPU 출력의 A 꼴 폴더를 GPU 확인 커널 `ntl-v20-h16-astyle`(T4 × 2, A Av20c 셀 23 `l24_predict` = H7 `probe_v5` · H15 `probe_q14` 몸통 그대로, A 셀 26 칸 줄 spec, 어댑터 `<칸>_fk`는 B0 fold k 행만)으로 다시 셉니다. 약 0.5 ~ 0.9h GPU(추정), push는 S1(TPU COMPLETE 뒤). **1차 읽기**는 TPU 학습 꼴(bf16) OOF로 바로 하고, 둘이 판정 칸을 가르면 fp16 쪽으로 정합니다(H15와 같음).
- 칸마다 5 fold OOF 단독 BA(argmax, ntl_eval `wba`) vs 공개 B0 OOF, `ntl_eval.Base.delta`(프롬프트 paired bootstrap 1,000회) — `judge_h16.py`(블렌드 · bootstrap 새로 안 씀, 라벨은 A 순서 → ntl_eval 순서로 바꿈).

| 칸 | 기준(공개 B0 OOF, 전체 / fold 0) | 후보(A 칸 바꾸기) | 묶음 | FAIL |
|---|---|---|---|---|
| q8v5 → AQ8 | **0.6142** / 0.6241 | Δ ≥ +0.010이고 95 % 구간 아래 > 0 | 0 < Δ < +0.010 | Δ ≤ 0 |
| ll8v5 → AL8 | **0.5968** / 0.5870 | 같음 | 같음 | 같음 |
| q14v5 → AQ14 | **0.6346** / 0.6278 | 같음 | 같음 | 같음 |
- 후보면 다음은 A 칸 바꾸기 판(check_swap + R54 분포 가드: B0 OOF에서 우리 vs 공개 (i) 최대 확률 평균 차 ≤ 0.05 (ii) top1 − top2 중앙값 차 ≤ 0.08 (iii) 클래스 평균 확률 차 최대 ≤ 0.02, 넘으면 온도 하나만, 그래도 넘으면 안 냄; 이 카드 밖, 값은 result에 적음).
- **fold 0 값(R60 "먼저 끝난 쪽")**: 칸마다 fold 0만 따로 #4 GPU · PC P0와 같은 문턱(Δ ≥ +0.010이고 구간 아래 > 0, q8v5 vs 0.6241 / ll8v5 vs 0.5870 / q14v5 vs 0.6278)으로 적습니다. #4(v20-H14 PC) · #13(v20-H15 PC)과 두 결과가 다 나오면 먼저 끝난 쪽으로 판정, 늦은 쪽은 재현 확인.
- **x2 변형(보조)**: 같은 틀 · 같은 기준. 주(×1)와 x2가 둘 다 후보면 OOF 높은 쪽 하나. 주가 후보가 아니고 x2만 후보면 "묶음(재확인 필요, 선택 편향)".
- **K0 결과**(판정 밖, 정보): 칸마다 5 fold의 cos 중앙값 · argmax 일치. q8v5 K0 PASS면 "cl6 길 순방향 = A"(H11 FAIL은 학습 원인), FAIL이면 H11 판정도 길 문제 의심으로 S1에 적음.
- 보조(판정 밖): fold별 BA, 곡선 6점, 고침 · 망침, ntl_eval `--readers` 표.

## 7. R43 장부 · 기대 · 예산
- R43: 이 카드는 A 칸을 **바꾸는** 판(AQ8 · AL8 · AQ14)으로만 갑니다. 구조 · max_len · 어댑터 수 · bs · dp가 A와 같아 S10 · L24 · V1 시간 차 0(추정), V1 덮개도 A와 같음(H10 7장).
- 기대(budget_5w): #4 +0.0007, #5 +0.0004, #13 +0.0008 → 셋 합 약 **+0.0019**(같은 칸 GPU · PC 판과 서로 대신함: 칸마다 OOF 높은 판 하나만). TPU 판의 값: GPU T4 장부로 #4 나머지 5.0 ~ 7.1h, #5 6.8 ~ 9.8h, #13 12.3 ~ 17.7h(또는 PC 9.2 ~ 12.2h)를 한 세션으로 바꿈.
- 반대 근거: 753177(다시 학습한 칸 교체 LB −0.004), H11 −0.0745(베이스부터; warm-start는 시작이 공개 칸이라 같은 낙폭은 아님, 추정).
- 예산: TPU 0(push는 S1), GPU 0(astyle 확인 커널은 S1이 TPU 뒤 push, 약 0.5 ~ 0.9h), CPU 2 ~ 3h(빌드 · 로컬 시험) + Kaggle CPU 커널(쿼터 0). 제출 0.
- 커널: 새 슬러그 `blkbeansoymilk/ntl-v20-h16-tpuws`, TpuV5E8, internet 켬, 입력 = 대회 + `ntl-v20h16-data` + `dhruvtibarewal/nlm-l24-adapters-v5` + 모델 3개. `kernel_sources` 없음.

## 8. 삭제
판정 입력이 나오면 지우고 result.md "삭제함"에 적음: CPU 시험 산출물(scratchpad), Kaggle CPU 점검 출력 중 작은 모델 폴더. FAIL 칸의 A 꼴 폴더(받은 사본). 남김: 후보 · 묶음 칸 A 꼴 폴더, OOF npz, 로그, 곡선, K0 json.
