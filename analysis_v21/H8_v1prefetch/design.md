# v21-H8 design: V1 `--prefetch` P0 — 같은 노드에서 prefetch 없음 / 있음 시간 · 점수 바이트 · RAM (결과 전)

- 날짜: 2026-12-12 22:4x KST. T1 v21-H8(task task_b9fe11b0d3d7, dispatch ctx_eff9dfe71d78). 출처 카드: v21-H4 카드 1(result 2568df3 · 63b09d5).
- 비교 기준: **v21 = Av734p20**(`ntl-v20-h19-av734p20` v1, LB 0.734). 바꾸는 요소 하나: 셀 29 `V1_PREFETCH` False → True. 그러면 v1_stage가 run_pipeline에 `--prefetch`(Flash 호출에는 `--prefetch-after <GLM-5.3 첫 조각>`도)를 붙입니다.
- 외부 가중치: 새로 넣지 않습니다. A와 같은 GLM 조각 `tbn12321/glm53-iq3xxs-segs-a-mirror2` · `-b-mirror2` · `glm53-flash-iq3xxs-segs-mirror2`(판 1, 노트북 링크; GLM 원 라이선스 사본), payload · ntl-segrun은 Av734p20 셀 31 그대로(sha 고정).

## 1. 가설
- 채점 노드의 V1은 조각 읽기 I/O(올리기, segment 뒤 65 ~ 70 s 멈춤)에 묶여 계획보다 덜 읽습니다(v21-H4 1.6 모의: 실효 0.204 ~ 0.077 < 계획 0.247).
- `--prefetch`는 다음 조각을 page cache에 미리 읽습니다. run_pipeline docstring은 이것을 "The same bytes, only earlier: scores are unchanged."라고 적습니다. 그래서 V1 시간이 줄고 점수는 바이트까지 같아야 합니다.

## 2. 탐침 (P0, 커널 1개, T4×2)
- 꼴: v19-H7 `kernel_v1probe2` 틀(probe_run.py로 ntl-segrun 호출마다 "context ready" 시각 · 호출 시간 · nvidia-smi 1초 표본) + v21-H2 P0의 A 입력 · payload 고정.
- 글: train에서 seed 0으로 200개를 뽑고 그 앞 **N = 80**개를 씁니다(v19-H7 표본의 앞부분).
  - S1 카드 문구는 400글이었지만, GPU ≤ 1.6h(가드 1.8h) 안에 네 판을 넣으려고 줄였습니다.
  - 장부(v19-H7 읽기 C): 없음 판 쌍 ≈ GLM-5.3 1,324 + 3.5 s × N, Flash 1,285 + 1.73 s × N. N = 80이면 쌍 약 3,030 s입니다.
  - 네 판 합: prefetch 이득이 0이면 약 6,200 s(1.72h), −25 %면 약 5,450 s(1.51h)입니다(추정).
  - 글이 적으면 segment당 계산 시간이 짧아, 다음 조각 읽기를 숨길 틈이 실제 V1(약 800 ~ 1,000글)보다 작습니다. 곧 **이 탐침은 prefetch 이득을 덜 잽니다(보수적)**.
- 판 4개(순서 고정): ① Flash prefetch(`--prefetch-after` GLM-5.3 첫 조각, v1_stage와 같음) → ② GLM-5.3 prefetch → ③ Flash 없음 → ④ GLM-5.3 없음.
  - prefetch 판을 먼저 돌립니다. 차가운 첫 tokenize와 남은 page cache가 없음 판 쪽에 유리하게 하여, 보수적으로 잽니다.
  - 매 판 앞에서 `sync; echo 3 > /proc/sys/vm/drop_caches`를 시도하고 성공 여부를 적습니다.
- 호출: A V1 호출 그대로입니다(seq-batch 8, state auto, 160토큰, ll_model prefix + user_template, no pack, ubatch-div 1, `--split-mid`는 run_pipeline이 붙임). `--budget-s`는 커널 가드(1.75h)까지 남은 시간이고, `--shrink-min`은 없습니다(시간 비교가 같은 글 수여야 함).
- RAM: 1초마다 `/proc/meminfo`에서 MemTotal − MemAvailable(사용 RAM, 회수 가능한 page cache 뺌)과 Cached를 적습니다.
- 읽기 속도: prefetch 판 `timing.json`의 `prefetch_s`(파일별 읽기 초)와 파일 크기로 데이터셋별 MB/s를 냅니다.

## 3. 판정 (결과 전 고정, S1 문턱 그대로)
- **PASS** = 아래 셋을 모두 만족할 때.
  - (a) **점수 바이트 같음**: 두 모델 모두 prefetch 판과 없음 판의 `*_scores.npz`에서 ids · offsets · tokens · scores(float32)가 `np.array_equal`이고, `*_features.csv`의 바이트가 같아야 합니다.
  - (b) **(Flash + GLM-5.3) 전체 시간 −15 % 이상**: T = Σ 두 모델 `timing.json` total_s, (T_없음 − T_prefetch) / T_없음 ≥ 0.15.
  - (c) **RAM 최대 < 27 GB**: prefetch 두 판 동안 (MemTotal − MemAvailable) 최대 < 27 GiB.
- 하나라도 어기면 **FAIL** → 카드 1을 닫습니다. (a)만 어기고 차이가 아주 작을 때(max |Δ| ≤ 1e-4)는 PASS로 바꾸지 않고 "결정 요청"으로 S1에 올립니다. 문턱은 결과 뒤 고치지 않습니다(R55).
- 판이 덜 돌면(가드 · 오류로 네 판 중 하나라도 없음) **미결**입니다. 같은 바이트 새 슬러그로 다시 내지 않고 S1에 올립니다.
- 보고(판정 밖): 판별 load · 멈춤 · 계산 분해, 데이터셋별 MB/s, v21-H4 `v1_regime.py` 식에 실측 값을 넣은 실제 V1(창 2.10h · 1.80h) 실효 덮개 모의(없음 / prefetch). 카드 2(`--gsq_deadline`) · 3(train 패스)의 p는 이 노드 속도로 다시 적습니다.

## 4. PASS 뒤 (제출은 S1)
- `Av734p20`에서 셀 29의 `V1_PREFETCH` 한 줄만 바꾼 사본을 만듭니다. 빌드는 `analysis_v20/H19_av734/make_av734.py` 꼴로 하고, `check_av734.py`(pool 판 20 assert 245,586)와 diff 점검(바뀐 줄 1 + 메타 id · title · code_file)을 거칩니다.
- FAST_COMMIT 커밋 실행은 expq로 합니다. 제출은 S1이 R69 빈 칸 1회로 정합니다. LB 판정: Δ ≥ −2 SD면 "나빠지지 않음"입니다. 바이트가 같은 판이라 f ≈ 0 ~ 0.01입니다.

## 5. 자원 · 순서
- GPU: P0 커널 1개, 가드 1.75h(판 시작 · `--budget-s`), expq timeout 1.8h + 여유. 예상 1.5 ~ 1.7h. CPU: 빌드 · 점검 · 판정 각 1분 안.
- R70: Kaggle GPU가 우리 커널 없이도 QUEUED이므로(v21-H2 qprobe3 22:30 QUEUED), expq에 넣기 전에 5분 GPU probe(`ntl-v21-h8-qprobe1`)를 먼저 냅니다.
  - 10분 안에 RUNNING이면 P0를 expq로 넣습니다(칸 1, R53: E × p +0.0014 > v21-H2 +0.0002).
  - probe가 30분 QUEUED면 지우고, hypotheses_v21 GPU 줄에 "빔 · 다음 probe 시각"을 적은 뒤 +1h에 다시 냅니다.
- 판정 코드: 커널 안 summary(위 3장 식 그대로) + 서버 `judge_h8.py`(받은 summary.json · npz로 다시 셈, 같은 식).
