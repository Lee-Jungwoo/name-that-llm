# v19-H5 A′ = Av20c + V1 `--pack` (2×T4 seq-batch 경합 고침) — 설계 (결과 전)

- 세션: T1 실험 v19-H5 (task_09fe8d75f0f3, dispatch ctx_030754ede0f5). 상위 S1(ctx_e33261833b1a).
- 근거: S8 반성 15회(`out/orchestration/reflection_20261209-1620.md`), survey #2(`analysis_v18/H7_beyond73/survey.md` 21행), Kaggle 토론 765688(원문 `out/v18/H7/disc/all_msgs.txt` 1005행).
- 외부 가중치: **A(Av20c)와 같음**(공개 입력 47개, 12-09 14:2x 사용자 완전 허용). 새로 더하는 입력 없음.

## 1. 가설 한 줄
V1 단계의 `ntl-segrun`을 `--pack`으로 돌리면 2×T4 파이프라인 병렬 경합으로 깨지던 test 토큰(글 약 2.6%, 토큰 0.35%)이 없어지고 V1 행 처리가 약 1.4배 빨라진다. 점수는 A와 같거나 조금 높고(+0.000 ~ +0.004, 추정), 커널 시간 약 0.37h(추정)가 남는다.

## 2. 바꾸는 요소 하나 (코드 근거)
- `kernel_Av20c` 셀 28 한 줄: `V1_PACK, V1_UBATCH_DIV, V1_SEQ_BATCH, V1_PREFETCH = False, 1, 8, False` → **`True, 1, 8, False`**. 나머지 바이트는 Av20c와 같음(`make_apack.py` 점검 13/13 PASS, `logs/make_apack.log`).
- 흐름: 셀 31 `_cmd += ['--pack'] if V1_PACK` → 셀 29 `prefix_variant_stage.py`(= 실제 v1_stage) `if a.pack: cmd.append('--pack')` → V1 payload(sha 고정) `run_pipeline.py` `if a.pack: cmd.append('--pack')` → `ntl-segrun run --pack --split-mid --seq-batch 8`. `--ubatch-div`은 1 그대로(stage 설명 글: "`--pack --ubatch-div 2`: NOT exact on GPU").
- 원인(토론 765688): llama.cpp b12247 + segment 패치, 2 GPU면 pipeline parallel(scheduler 사본 4개). seq-batch 8 decode가 ubatch 여럿으로 나뉠 때 GPU→GPU 복사가 받는 쪽을 기다리지 않아 ubatch u+4가 u의 입력 칸을 덮음(upstream 62d6c8cb, 11-25 고침). `--pack`은 decode당 ubatch 하나 → 칸 재사용 없음. 저자 2×T4 재현(첫 segment): seq-batch 8은 매 회 266 ~ 273행 다름, **`--pack` 0행 다름, 약 1,280 vs 900 행/초**. seq-batch 4도 0행 다름(속도 측정 없음).
- `--pack`을 고른 까닭: 값이 시간(속도)이라서. seq-batch 4는 깨짐은 없애지만 빨라진다는 근거가 없음.

### 2.1 train 특징을 다시 세야 하나 → **아니오(상수 하나로 끝남)**
- V1 머리의 train 쪽은 모두 고정 입력: PB-115 train 특징 `lumibee/ntl-prefixb-full-115`(PB115_DIR, 2,699행), 54특징 대체 머리 `ll_model.json`(payload 안). 커널은 train GLM 우도를 다시 계산하지 않음(`fit_and_predict_pb115`가 고정 train 특징 + 이번 test 점수로 맞춤). 그래서 test 쪽만 바뀌고 커널은 그대로 돈다.
- 남는 것은 분포 차이: train 특징은 깨진 공개 실행(seq-batch 8, 글 2.6%) 그대로, test는 깨끗해짐. 토론: 깨진 토큰을 빼면 PB-115 머리 **+0.000**(−0.006 ~ +0.005), 54특징 머리 +0.010 ~ +0.012. A의 주 머리는 PB-115이고 54특징은 PB-115 실패 때 대체뿐 → 차이 영향 ≈ 0(추정). test 97.4%는 원래 깨끗한 train 대다수와 같은 모양.
- train까지 맞추려면 GLM-5.3 + Flash를 train 2,699행에 다시: T4×2 약 3.2h(토론 757199 실측 4,724 s + 6,828 s) > 2h 실패 기준 → **이번에는 하지 않음**(필요하면 S1이 따로 카드).

### 2.2 위험 하나 (결과 전에 적음)
- `run_pipeline.py`: `can_shrink = a.shrink_min > 0 and len(chunks) == 1 and not a.pack` → **`--pack`이면 호출 안 shrink(V1_ROBUST)가 꺼짐.** Flash 또는 GLM-5.3이 예산을 넘으면 exit 3 → `fallback_s10`(그 실행은 V1 없이 A 스택 그대로, V1 몫 약 +0.03 OOF를 잃음).
- 그러나 글 수 계획은 바꾸지 않은 옛 상수(`V1_COST`, seq-batch 8 실측)에 10% 여유로 함. `--pack`이 1.4배 빠르면 행 부분 여유가 약 1.1 × 1.4 ≈ 1.5배 → 넘칠 가능성은 A보다 작음(추정). GLM-5.3 앞 다시 계획(stage 단계 `glm53_shrunk`)은 그대로 살아 있음. 그래서 `V1_COST`는 **일부러 그대로** 둠(덮개를 늘리지 않고 시간을 남김).

## 3. V1 덮개 셈 (추정, 시험 약 4,000글·S10 약 6.7h, `analysis_v19/H2_D/design.md` 13.3 같은 가정)
| | 계획 글당(1.1×0.0312×154행) | V1 창 | 고르는 글 | 덮개 | 실제 V1 시간(고정 1,964 s + 글당 실측) |
|---|---|---|---|---|---|
| A(Av20c) | 5.3초 | 2.1h | 약 980 | 24.5% | 1,964 + 980×4.80 ≈ 6,670 s(1.85h) |
| **A′(Apack)** | 5.3초(상수 그대로) | 2.1h | 약 980 | 24.5% | 1,964 + 980×3.43 ≈ 5,330 s(1.48h) — **약 0.37h 남음** |
| (참고) 상수도 ÷1.4 | 3.8초 | 2.1h | 약 1,380 | 34.5% | 덮개 20% 위는 OOF 이득 없음(15% +0.030, 20% +0.0315, 전체 +0.029) → 하지 않음 |
- 남는 0.37h의 쓰임: A′ 단독에서는 마감 전 여유일 뿐. 값은 D″(27B를 V1 앞에)·Kimi 칸에 A′를 밑판으로 쓸 때 V1 덮개를 덜 깎는 것(D″ 0.25h 몫이면 덮개 20.3% → 약 24%로 회복, 추정).
- 1.4배는 첫 segment 작은 시험(저자) 값. 전체 segment·글 길이 분포에서 다를 수 있음(추정). 채점 실행의 V1 report.json은 볼 수 없어 이 실험으로 속도를 직접 재지 못함.

## 4. 비교 대상과 판정 (결과 전 고정)
- 주 비교: **LB(A′) − LB(Av20c)**(같은 공개 test, 같은 스택, 한 줄 차이). OOF가 없어 `ntl_eval.py` 입력은 없음(LB만).
- R18 기준 구성: v19 기준 = H9 0.3 / V17H1 0.7 + clean3 X(LB 0.659). A′의 v19 위 기대는 A와 같음(+0.065 ~ +0.071, A LB에 달림). 판정 시점에 A 계열이 기준이 되면 그 Av20c LB를 주 비교로 씀.
- 기대(A 대비): **+0.000 ~ +0.004(추정)**. + 근거: test 깨짐 2.6% 없앰, 54특징 대체 길에서는 +0.010. − 근거: 주 머리 PB-115는 +0.000, train 특징은 깨진 채라 분포가 조금 어긋남, shrink 꺼짐 위험.
- **띠**:
  - Δ ≥ **+0.005** → 채택 후보(A′를 A 계열 밑판으로).
  - Δ ≤ **−0.004** → 닫음(`--pack` 계열 닫음; 원인 후보: shrink 꺼짐 → fallback, 또는 train/test 분포 차이).
  - −0.004 < Δ < +0.005 → **차이 없음**. 이 경우 점수 차이는 없고 시간 0.37h(추정)만 남으므로 밑판으로 쓸지는 S1이 정함. 다시 내지 않음.
- LB 잡음: v15 규칙(재제출 ×2)은 S1이 정함.

## 5. 예산·시간
- CPU: 빌드·점검 1분 안(직접). GPU 학습 0.
- Kaggle: 커밋 실행 FAST_COMMIT 짧은 길 약 5분(쿼터 약 0.1h). 채점 약 7.5h(쿼터 밖). QUEUED 20분이면 같은 바이트 새 슬러그로 나란히, 먼저 도는 쪽만 남김.
- 제출은 S1(12-10 UTC 하루 몫). 이 세션은 제출하지 않음.

## 6. 파일
- `make_apack.py`(빌드 + 바뀐 줄 diff 점검 + expq.validate), `logs/make_apack.log`(== MAKE APACK PASS (13/13) ==)
- `kernel_Apack/`(슬러그 `blkbeansoymilk/ntl-v19-h5-apack`, 입력 47, docker_image 없음), `req/commit_Apack.json`(requester S1 ctx_e33261833b1a, job `v19_h5_apack_commit`)
