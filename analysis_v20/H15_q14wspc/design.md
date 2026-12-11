# v20-H15 설계: #13 q14v5 warm-start PC판(nf4 학습, 판정은 fp16 A 꼴) — PC 카드 줄

작성: T1 "실험 v20-H15"(task_9b9f9239b880, 자기 dispatch ctx_eede0f9a67d7). 상위 S1 "가설 제안"(ctx_e33261833b1a).
근거: S8 반성 24회 3.2(`out/orchestration/reflection_20261211-2220.md`), R60 · R61, budget_5w #13 줄 · 6b PC 장부, v20-H10 design(29c8335), v20-H14 K0-PC PASS(b377997).
이 파일은 결과(PC 실행 출력) 보기 전에 커밋합니다(R55). 결과 뒤에는 K0 (d) 식(코드 일치 · 시간류)만 고칠 수 있고 커밋에 "결과 뒤 고침(K0 s/행)"이라고 적습니다. P0 성능 문턱은 고치지 않습니다.
비교 기준 줄(R18): 판정 시점 v 기준 구성 = v20(Av20c, LB 0.729). 이 카드의 P0는 칸 단독 비교이고, 기준은 같은 칸의 공개 정직 OOF입니다.

## 1. 가설 한 줄
A의 q14v5 칸(L24 LoRA, Qwen3-14B-Base, A 줄 keep 27 · 층 [2..24]) fold 0 어댑터를 공개 q14v5_f0에서 이어 학습하면, 그 어댑터가 안 본 B0 fold 0 행에서 단독 BA가 공개 정직 OOF(**0.6278**)보다 +0.010 이상 오릅니다. 학습은 PC 3060에서 베이스를 **nf4**로 적재해 하고(R61), 판정은 **fp16 베이스 + 어댑터 합침(A `l24_predict` 꼴)** 출력으로 합니다.
- **바꾸는 요소 하나**: q14v5_f0의 학습 가중치. 0 ~ 23층 LoRA A·B 336개와 heads.pt 20개입니다. 24 ~ 26층 LoRA 42개는 바이트 그대로 둡니다(아래 3장).
- 구조 · 키 · shape · dtype · 토큰화 · 풀링 · 머리 · A의 가중(w 3.0, twin 0.35, gauss 0.70, bs 8)은 그대로입니다(R51).
- 누수: q14v5_f**k**는 B0 fold k를 뺐습니다(H7 kaushik_ref judge_q14v5: B0 짝 `pair_fold_to_adapter` [0 1 2 3 4]). f0에서 시작해 B0 fold 1 ~ 4만 더 학습하므로 fold 0 행은 학습에 들어가지 않습니다.

## 2. 외부 자료 칸

| 자산 | slug | 올린 이 | 라이선스 | 판 |
|---|---|---|---|---|
| 시작 가중치 q14v5 · q14v5_f0..f4 | `dhruvtibarewal/nlm-l24-adapters-v5` | Dhruv Tibarewal | MIT | 파일 날짜 2026-10-25 04:46 UTC(A가 붙이는 판). PEFT 0.21.2, r 16, α 32, dropout 0.05, 7 모듈, base `Qwen/Qwen3-14B-Base` |
| 베이스(PC) | `Qwen/Qwen3-14B-Base` | Qwen | Apache 2.0 | PC 사본 `/home/linux/jw/models/Qwen3-14B-Base`, rev `0b0bd373…`(v17-H6 · v18-H4가 받고 sha256 8개 대조). **새로 받지 않음** |
| 베이스(Kaggle 확인 커널) | `qwen-lm/qwen-3/Transformers/14b-base/1` | Qwen | Apache 2.0 | 1(A `B14`와 같음) |
| 추가 행 5,004 | `out/v20/H2/rows_nq8_p0.parquet`(md5 `423328f8…`) ← Open Pool 판 20 `crtproduction` | crtproduction(원), 우리(고름) | CC BY-SA 4.0 | 판 20 |
| 기준 OOF | `out/v20/H7/kaushik_ref/judge_q14v5/q14v5_oof_B0.npz`(sha256 `be6466f3…`) = `amanatar/ntl-pb115-depth512-and-multifamily-oof-bank` `stage1_10model_oof_bank.npz` `m_q14v5` | amanatar | CC BY-SA 4.0 | 12-09 05:54 UTC, sha256 `b966a2f0…` |

- 받은 것(서버, PC에 넘길 것): `out/v20/H15/adapters_v5/{q14v5,q14v5_f0..f4}/` 6 × 179.7 MB(md5는 inbox `H15v20.md`). B안용 `ll8v5_f0/` 130.9 MB. **14B 가중치는 서버에 받지 않습니다**(디스크 85%).
- q14v5 어댑터 키는 **0 ~ 26층 27층 × 7 모듈 = 378개**, fp32입니다. A q14v5 줄이 keep 27이기 때문입니다. heads.pt는 OrderedDict 20개(norms.0..7, plain, centered, 은닉 5120)이고 meta.json은 없습니다(A LABELS 순서).
- **기준 다시 셈(T1, 결과 전 CPU)**: `fold_B0.csv` B0 fold 0(540행)에서 bank `m_q14v5` 단독 BA = **0.627778**입니다. H7 npz도 같고 argmax 일치 1.000입니다. fold 1 ~ 4는 0.6418 · 0.6389 · 0.6407 · 0.6241, 전체 0.6346입니다. 같은 방법으로 q8v5 fold 0 0.6241(H10과 같음), ll8v5 fold 0 0.5870입니다.
- **bank가 A식 fp16 출력과 같은지**(결과 전 CPU): bank `m_q8v5` vs 우리 H7 커널 A식 q8v5 출력(B0 fold 0 540행)의 행 중심 cos는 최소 0.999997입니다. H14 PC fp16 탐침 128행 vs bank는 최소 0.999998입니다. 그래서 bank를 fp16 A식 기준으로 씁니다. 반올림 3자리라 lp 최대 차는 0.033입니다.

## 3. 학습 레시피 (H10 3장 그대로, 바뀐 곳만)
- 코드: `q14ws.py` = H10 `q8ws.py` 복사 + 인자 `--quant nf4|fp16`, `--keep`, `--no_final_norm`, `--embed_cpu`, `--name`, `--astyle_chunk`, `--astyle_bs`. 학습 루프 · 손실 · 묶음 · 옵티마 · 저장 꼴 · 점검은 그대로입니다.
- **몸통 적재(PC 학습)**: `BitsAndBytesConfig(load_in_4bit, nf4, compute fp16, double quant 끔)`, 비양자화 부분(임베딩 · norm) fp16. LoRA 래퍼는 fp32(H10과 같음), 학습 때 fp16 autocast + gradient checkpointing + GradScaler(256)입니다.
- **층 수**: A q14v5 줄은 keep 27 · 층 [2,4,6,8,12,16,20,24] · final norm 있음입니다. keep 27에서 final norm은 hs[27]에만 걸리므로 hs[24]는 24번째 층 출력 그대로입니다. 그래서 학습 · 예측은 **keep 24 + final norm 끔**(`--keep 24 --no_final_norm 1`)으로 같은 수를 셉니다. H13 design과 같은 판단이고, 24 ~ 26층 계산을 아낍니다.
  - 24 ~ 26층 LoRA 42개는 특징에 영향이 없습니다(A에서도 그 층 출력은 hs[25..27]로만 감). 그래서 읽은 값 그대로 저장합니다. 파일 키 378개, 순서 · shape · dtype은 공개 파일과 같습니다.
- 학습 순서 · 손실 · 하이퍼파라미터는 H10과 같습니다: 공개 f0 → 추가 행 5,004 × 1 epoch → B0 fold 1 ~ 4 대회 행 2,159 × 1 epoch. micro 3, accum 6, LoRA 5e-5, 머리 5e-4, wd 0.01, warmup 0.1 + 코사인, clip 1.0, 건너뜀 > 2%면 멈춤, 머리 dropout 0.1입니다.
- R52 차이 · 예상 손실: H10 3장과 같습니다(i ~ iii). 추가 하나:
  - (iv) **nf4 몸통 위 학습**: LoRA가 nf4 양자화 오차까지 맞추고, fp16에 붙이면 그 몫이 어긋납니다. 손실 −0.005 ~ 0(추정)입니다. P0 판정을 fp16 A 꼴로 재므로 이 손실은 판정에 그대로 들어갑니다.
- **fp16 A 꼴 예측(PC, 새 길)**: 14B 24층 fp16은 약 17.4 GB(24 × 0.66 GB + 임베딩 1.56 GB, 추정)라 3060에 한 번에 안 듭니다. 그래서 **층 묶음 스트리밍**으로 A와 같은 수를 셉니다.
  - 묶음(기본 6층)마다 fp16 몸통 조각을 GPU에 만들고, 그 층 가중치를 safetensors에서 읽습니다.
  - A처럼 `W += ((B.float() @ A.float()) * α/r).to(fp16)`로 합친 뒤 모든 행을 그 조각에 통과시킵니다. 다음 조각은 앞 조각의 출력 hidden(fp16, CPU 보관)을 `inputs_embeds`로 받습니다.
  - 토큰화 · 길이 정렬 배치(bs 8) · 첫 토큰 가린 평균 풀링 · CPU LayerNorm · plain 머리는 A `l24_predict`와 같습니다.
  - 같은 장치 · 같은 배치 꼴이면 층 계산이 한 번에 돌린 몸통과 같아야 합니다. CPU 시험에서 한 번에 돌린 A식 대비 일치를 확인합니다(5장).
  - 학습 몸통(nf4)을 내린 뒤에 돌립니다. GPU 약 4 + 1.6 GB, RAM 행 hidden 540행 약 1.7 GB(추정).
  - 이 길이 PC에서 돌면 **P0 판정은 PC fp16 A 꼴 출력**으로 합니다(R61, 브리프의 "fp16이 PC에 안 들 때" 갈래를 쓰지 않음).

## 4. K0-PC (≤ 0.3h, 결과 전 고정) — `q14ws.py probe`
같은 코드로 nf4 적재 → (a′) 업데이트 전 nf4 학습 꼴 128행 → 4 업데이트 → 저장 · 다시 읽기 → 학습 몸통 내림 → fp16 A 꼴 스트리밍(공개 f0 128행 + 탐침 어댑터 32행) 순서입니다. 행 = B0 fold 0 중 `RandomState(0)` 128행(H10과 같은 규칙)입니다.
- **(a) 메모리**: 학습 4 업데이트 동안 `max_memory_allocated` **≤ 11.3 GiB**(H14와 같음).
- **(b) 코드 일치(fp16)**: 공개 q14v5_f0를 fp16 A 꼴 스트리밍으로 읽은 예측 vs 기준 OOF 같은 128행. 행 중심 cos **최소 ≥ 0.999**(H7 · H10 탐침 방식)입니다.
  - 실패하면 nf4와 무관한 코드 문제이므로 고쳐 K0를 한 번 더 냅니다(K0류).
- **(b′) nf4 충실도**: 업데이트 전 nf4 학습 꼴 예측 vs 같은 기준 128행. 행 중심 cos **중앙값 ≥ 0.999**이고 argmax 일치 **≥ 0.95**여야 합니다. 최소 · 5분위는 적기만 합니다.
  - 브리프 기본값(cos ≥ 0.999)을 nf4 비교에 거는 판입니다. 최소가 아니라 중앙값을 쓰는 까닭: nf4 오차는 행마다 흩어지는 잡음이라 128행 최소는 여유가 작은 몇 행이 정합니다. 학습이 옮겨 가는지는 몸통 전체의 어긋남(중앙값 · argmax)이 좌우합니다.
  - **(b′) 실패 → nf4 학습판 버림 → 부록 B(#5 ll8v5 fp16 판)를 다음 PC 카드로**(브리프 실패 기준).
- **(c)** 4 업데이트 건너뜀 0, 손실 유한, LoRA B · 머리 변화 > 0, 저장 · 다시 읽기 일치입니다.
  - 일치 = 키 집합(378) · 순서 · shape · dtype이 공개 f0와 같고, 값이 메모리와 비트 단위로 같고, 24 ~ 26층 42개는 공개 값과 비트 단위로 같고, config 바이트가 같음.
  - 탐침 어댑터 fp16 A 꼴(32행) vs nf4 학습 꼴 cos는 적기만 합니다. 값은 (b′)와 같은 크기일 것으로 봅니다(추정).
- **(d)** s/행 실측(nf4 학습 · nf4 추론 · fp16 스트리밍 추론, 적재 시간)으로 P0 stop을 정합니다:
  `stop = 적재 + 7,163 × 학습 s/행 × 1.15 + 6 × 540 × nf4 추론 s/행 × 1.2 + (2 × 540 × fp16 s/행 + fp16 적재) × 1.2 + 0.1` h, 소수 둘째 자리 올림. hard = stop + 0.1h. stop이 3.5h를 넘으면 S1에 결정 요청(장부 2.9h보다 큼).
- 판정: (a) · (b) · (b′) · (c) 모두 맞으면 **K0 PASS** → P0. (a) 실패면 micro 3 → 2(accum 9, 같은 전역 배치)로 한 번 더 냅니다. (b) 실패 → 코드 고침 1회. (b′) 실패 → 부록 B. 시간에 잘려 못 재면 미결입니다.

## 5. P0 (fold 0) — 판정 기준 (결과 전 고정, 결과 뒤 고치지 않음)
- 후보: P0 끝 어댑터(`q14v5ws_f0/`)를 **fp16 A 꼴 스트리밍**으로 읽은 B0 fold 0(540행) plain 로그 확률(npz 키 `lp`)입니다. 같은 실행이 공개 f0도 fp16 A 꼴로 다시 셉니다(`lp_pub_fp16`, 0.6278 재현 확인, 참고).
- 기준: `q14v5_oof_B0.npz` 같은 540행(단독 BA **0.6278**).
- 잼: `judge_p0.py`가 `ntl_eval.Base.delta`(프롬프트 paired bootstrap 1,000회, 같은 행 mask)로 argmax BA Δ와 95% 구간을 셉니다.
- **PASS(채택 후보)**: Δ ≥ **+0.010**이고 95% 구간 아래 끝 > 0 → 나머지 5 어댑터(f1 ~ f4 + full)로 갑니다.
- **묶음 띠**: 0 < Δ < +0.010(또는 구간이 0 포함) → 다시 돌리지 않습니다.
- **FAIL**: Δ ≤ 0 또는 건너뜀 > 2%로 멈춤 → **q14v5 warm-start 계열 닫음**.
- **미결(예산 부족)**: 공식 단계 미완, 또는 공식 단계 마지막 점검 구간 오름 > (+0.010 − Δ)(H10 judge와 같은 식).
- 학습 중간 점검(B0 fold 0 단독 BA, nf4 학습 꼴, 싸게): 시작 1 + 추가 단계 2 + 공식 단계 3 = **6점**(`CURVE` 줄)입니다. 끝에 nf4 학습 꼴 BA(`lp_nf4`)도 적습니다(참고).
- **PC fp16 스트리밍이 돌지 않을 때만**(OOM · 오류, 또는 K0 (b)를 두 번 못 넘김) 브리프 갈래를 씁니다.
  - PC nf4 학습 꼴로 1차 판정(같은 문턱)을 합니다.
  - 이어서 **Kaggle A식 fp16 재추론 1회**(`kernel_q14fp16chk`, 슬러그 `blkbeansoymilk/ntl-v20-h15-q14chk`, 빌드만, push는 S1)로 확인합니다. 커널은 A `l24_predict` 원문 꼴(H7 `probe_v5.py`), keep 27, bs 8, T4×2입니다. 공개 f0와 우리 어댑터를 B0 fold 0 540행에 돌리고, 우리 어댑터는 S1이 데이터셋 `blkbeansoymilk/ntl-v20h15-q14ws`로 올립니다.
  - 둘이 갈리면 fp16 쪽으로 판정합니다.
- R54 분포 가드(뒤 AQ14 판의 문턱, 지금 고정, P0 판정 밖): H10 5장과 같은 (i) |최대 확률 평균 차| ≤ 0.05 (ii) |top1 − top2 중앙값 차| ≤ 0.08 (iii) 클래스 평균 확률 차 최대 ≤ 0.02입니다.

## 6. 순서 · 시간 장부 (PC 3060, R53 · R59 PC판)
- 순서: **#4(v20-H14) P0 PASS → #4 나머지 → #13 K0-PC → P0**. #4 FAIL · 묶음 → 바로 #13 K0-PC → P0. v18-H4(14B nf4 이어 하기)는 A 칸 P0가 남는 동안 넣지 않습니다.
- s/행 근거(추정):
  - v18-H4 PC 14B nf4 탐침 6.58 s/스텝(8행, 27층, attention LoRA) ≈ 0.82 s/행.
  - H14 q8v5 fp16 24층 PC 실측 0.412 s/행. 14B 층당 연산은 1.71배, nf4 풀기 비용은 1.2 ~ 1.4배.
  - → **0.7 ~ 1.0 s/행**. nf4 추론 0.2 ~ 0.3 s/행, fp16 스트리밍 0.15 ~ 0.3 s/행 + 조각 읽기 17.4 GB(약 1 ~ 3분).
- **K0-PC**: 적재 2 ~ 4분 + (a′) 128행 약 0.5분 + 72행 학습 약 1분 + 저장 · 다시 읽기 약 1분 + 스트리밍 160행 약 3 ~ 5분 ≈ **0.15 ~ 0.25h**. stop 0.3h(hard).
- **P0**: 적재 0.07 + 학습 7,163 × (0.7 ~ 1.0) = 1.4 ~ 2.0 + 점검 6 × 540 × 0.25 = 0.23 + fp16 1,080행 ≈ 0.1 + 저장 0.02 → **약 1.8 ~ 2.4h**. 빌드 기본 stop 2.9h, hard 3.0h이고, K0 (d)로 고칩니다.
- **나머지(PASS면)**: f1 ~ f4 각 약 1.8 ~ 2.4h, full(대회 행 2,699)은 약 2.0 ~ 2.6h → **약 9.2 ~ 12.2h**. 커밋(Kaggle AQ14 판)은 이 카드 밖입니다.
- Kaggle 0(확인 커널은 PC fp16이 안 될 때만, 약 0.25h). CPU(서버) 2 ~ 3h(빌드 · smoke · 판정).
- PC 디스크: 새 베이스 받기 없음(있는 사본). 출력 어댑터 6 × 180 MB + 스트리밍 임시 0.

## 7. R43 시간 장부 · V1 덮개
- 이 카드는 A의 q14v5 칸을 **바꾸는** 판(AQ14)으로 갑니다. 구조 · keep 27 · max_len 384 · 어댑터 6개 · bs 8은 A와 같습니다. 그래서 S10 · L24 · V1 시간 차는 0(추정)이고, V1 덮개도 A와 같습니다(20% 아래로 안 감). 바꾼 판 커널에서 `l24 q14v5` 시간 줄로 다시 확인합니다(카드 밖).

## 8. 기대값 (budget_5w #13 그대로, R50)
- 몫 0.29, NQ8 위 q14v5 칸 nested +0.0015 → **E +0.0008**(PASS 갈래 +0.0013, FAIL 갈래 +0.0004, 추정)입니다. nf4 학습 손실(iv)로 성공 확률은 #4보다 조금 낮게 봅니다(추정).
- 반대 근거: 753177(다시 학습한 칸 교체 LB −0.004).
- Kaggle 장부 효과: #13을 PC로 옮겨 Kaggle 12.3 ~ 17.7h가 0이 됩니다.

## 9. 실패 · B안 (R50)
- K0 (b′) 실패 → nf4 학습판 버림 → **부록 B #5 ll8v5 fp16 판**을 PC 다음 카드로(스크립트 `run_k0pc_ll8.sh` · `run_p0pc_ll8.sh` 지어 둠).
- P0 FAIL → q14v5 warm-start 계열 닫음. 묶음 → 다시 돌리지 않음.
- PC fp16 스트리밍 실패 → 5장 Kaggle 확인 커널 갈래.

## 10. 삭제
판정 입력이 나오면 지우고 result.md "삭제함" 줄에 적습니다.
- 서버 smoke 산출물(scratchpad `h15smoke/`)과 smoke용 bitsandbytes · accelerate 사본(scratchpad)
- K0 탐침 어댑터 사본(`probe_adapter/`)
- P0 FAIL이면 서버 · PC의 공개 q14v5 사본(`out/v20/H15/adapters_v5/`). PASS면 나머지에 쓰므로 남깁니다.

남기는 것: K0 `probe.json` · 로그 · lp npz, P0 어댑터 · OOF npz · 로그 · 곡선.

## 부록 B. #5 ll8v5 fp16 판 (K0 (b′) 실패 때 다음 PC 카드)
- 칸: A ll8v5 줄 = Llama-3.1-8B base keep 24 · 층 [2..24] · final norm 있음 · bs 16 · max_len 384 · EOS 없음. 어댑터 키 336개(0 ~ 23층).
- 시작: 공개 `ll8v5_f0`(같은 데이터셋, MIT, 10-25 판, `base_model_name_or_path` unsloth/Meta-Llama-3.1-8B). PC 베이스 `/home/linux/jw/models/Llama-3.1-8B`(rev `d04e592b…`, v16-H5가 받고 sha256 대조).
- 같은 코드: `q14ws.py --quant fp16 --keep 24 --no_final_norm 0 --embed_cpu 1 --name ll8v5 --astyle_bs 16`.
  - fp16 24층 약 11.5 GB(추정)라 임베딩(1.05 GB)을 CPU에 둡니다(`--embed_cpu 1`). 그러면 GPU 적재가 약 9.7 GiB입니다(추정).
  - A식 예측은 H10과 같은 제자리 합침(`--astyle_chunk 0`)입니다.
- K0: (a) peak ≤ 11.3 GiB. (b) 업데이트 전 학습 꼴 vs bank `m_ll8v5`(= `out/v20/H7/kaushik_ref/judge_ll8v5/ll8v5_oof_B0.npz`) 128행 cos 최소 ≥ 0.999. 이것이 B0 짝 확인(f0가 fold 0을 안 봄)도 겸합니다. (c) · (d)는 H10과 같습니다.
- P0: B0 fold 0 기준 **0.5870**, Δ ≥ +0.010이고 구간 아래 > 0 → PASS. 나머지 규칙은 5장과 같습니다.
- 몫 · E: budget_5w #5 줄. #4 FAIL이면 같이 멈춤(H10 9장 B안 그대로).
