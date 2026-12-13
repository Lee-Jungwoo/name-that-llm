# v21-H74 design: INT4 streamed V1 가르는 탐침 P → 고친 판 Av734tpkim2 (결과 전)

- 2026-12-13 18:2x KST. T1 v21-H74(task_ec2ef8e84b41, dispatch ctx_2f12e83b36f7). 상위 S1. 스펙 `out/orchestration/spec_T1_v21_H74.md`. 근거 v21-H73 result 5장.
- **R84**: (a) E × p(LB) ≈ +0.007 × 0.3 ≈ **+0.002**(S1 스펙 값). (b) 검정력 줄: 탐침은 LB 판이 아니라 길 가르기 진단입니다. 문턱 ①~④는 "되느냐/안 되느냐"를 가르는 크기(시간 2배 · 특징 쓰레기 Spearman ≈ 0)라 600행으로 충분합니다. PASS면 곧바로 LB 판(Av734tpkim2 · q38kim2)으로 빌드됩니다.
- 비교 기준 줄(R18): v21 = Av734p20(LB 0.734). 대리 바탕 = v21-H36 B0(A 근사 OOF 0.6402, X_A = IQ3-A@0.243 0.6861).
- 승인: Kaggle GPU ≤ 1.5h(탐침 1 + 커밋 ≤ 2), 서버 CPU 1h, 제출 0.
- 외부 가중치(카드 칸): `rameshln/ntl-glm53-int4-store` int4-g64-p1..p6 판 1(GLM-5.3 License), `tbn12321/glm53-flash-iq3xxs-segs-mirror2`(= V27 `jinghengwu/ntl-flash-iq3xxs-segs`와 이름 · 크기 같음), `estopadilla/ntl-glm-prefix-ab` 커널 출력(ntl-segrun sha `a9e071e1…`), `siddhantrajhans/name-that-llm-pipeline-code` v1(Apache-2.0, pb_train_int4_d9 `472a3a7b…` · glm_prefix_ids), `lumibee/ntl-prefixb-full-115`(spec.json). 코드 = H56 `mods/`(kirilltym V27 Apache-2.0 + H56 표시 고침) 바이트 그대로.

## 1. 탐침 P (H73 5장 ① 그대로)

- **도는 것**: H56 `mods/paired_reader.paired_read`(= `v1_stage --streamed` 안에서 부르는 함수 그대로)를 작은 드라이버 `probe_h74.py`가 부릅니다. `predict = v1_stage.predict_pb115`(V27 streamed 머리). IQ3 대체 · APEX · Kimi · CLM은 돌지 않습니다(`NTL_KIMI=0`, `base_logits=None`).
- **test 자리**: train 600행(`select_h74.py` → `rows_h74.txt`, sha `51a9bec6…`, `logs/select_h74.log`): **참 GLM 300행 전부(glm-5.3 150 · flash 150) + B0 GLM 질량 위 300 비GLM 행**(채점 큐가 담는 행 꼴). 큐 순서 = B0 GLM 질량. INT4 위치 합 Σ(n+1) = **83,596**(채점 큐 164k ~ 184k의 약 절반), Flash 행 Σ(n+29) = 100,396.
- **마감**: 채점과 같게 V1 창 — `left()` = V1 시작 + 8,161 s − 지금 − 180(= 시작 때 **7,981 s**), `GPT_RESERVE` 960 · `FIT_RESERVE` 145 · `STREAM_PLAN` 1,450 그대로. `--max-cover` 1.0(600행 모두 후보; `queue_size`가 600 모두 받음, 계획 Flash 2,269 s).
- 상수: A의 `fixed_s_flash` 638.4 · `row_s_flash` 0.01172 · `min_texts` 50. Flash 조각 6 · ntl-segrun · CUDA 13 lib은 A 셀 46과 같은 방법으로 찾고 sha 확인.
- **드라이버가 남기는 것**(`/kaggle/working/probe/`): `report.json`(상태 차례 `reading_int4` → `reading_flash` → `paired_complete` | `use_iq3_fallback` + 이유, 시각), `int4_seconds` · Flash 초 · fit 초, INT4 · Flash 점수 npz 사본(`check_scores` 직전에 복사), `XT.npy`(115열, 커널이 만든 특징) · `ids_kept.txt` · `ll.npy`(커널 안 PB-115 투표; 같은 행이 맞춤에 들어가 in-sample → 판정 밖, 경로 점검만), stdout 로그.
- **탐침 벽시계**: 드라이버 시작 + **4,500 s**에 죽임(GPU 예산). INT4 ≤ 1,800 s이고 Flash 계획 2,269 s면 약 4,250 s에 끝납니다. 4,500 s를 넘어 죽으면 Flash가 계획의 1.1배를 넘은 것이므로 **② FAIL(시간)** 로 셉니다.

### 1.1 문턱 (결과 전)

| # | 무엇 | PASS 조건 | 깨지면 |
|---|---|---|---|
| ① | INT4 한 패스(`int4_seconds` = `paired_read` 시작 → `reading_flash`, 자산 확인 · 토큰화 포함) | **≤ 1,800 s** | (i) 시간 |
| ② | Flash(`run_pipeline --locked-tokens`) | **exit 0 ∧ shrink 뒤 ≥ 50행** ∧ `check_scores` 통과 ∧ 벽시계 4,500 s 안 | (i) 시간 |
| ③ | 같은 train id의 115열 특징(XT) vs siddhant `pb_train_int4_d9`(X) | 상수 아닌 **열마다 Spearman ≥ 0.98** ∧ `glm53:*` 열마다 \|평균(XT − X)\| ≤ **0.1 × SD**(SD = 그 열의 train 2,699행 SD) | (ii) 특징 |
| ④ | 600행 PB-115 투표의 **GLM 이진 BA**(참 GLM 행, glm-5.3 대 flash 두 열 argmax) | **≥ 0.90** | (ii) 특징 |

- ④는 서버에서 정직하게 잽니다(`eval_h74.py`): 600 probe id를 5 묶음(고정 seed 0)으로 나눠, 묶음마다 그 묶음을 뺀 train 행의 siddhant X로 `predict_pb115`를 맞추고 그 묶음의 **커널 XT**를 예측. 참고 줄 = 같은 맞춤으로 siddhant X를 예측한 BA(H36 INT4 머리 0.9367과 비슷해야 함).
- ② 실패로 Flash 열이 없으면 ③은 INT4만으로 만들 수 있는 `glm53:*` 단독 열(`features.one` · `_single_extra`)로만 재고 ④는 "잴 수 없음"입니다. 이때 판정 = (i).
- **분류**: ①② 중 하나라도 깨짐 = **(i) 시간**, ③④ 중 하나라도 깨짐 = **(ii) 특징**, 둘 다면 둘 다 적음. 넷 다 통과 = **PASS**. 커널이 자산 · 환경 오류(import, 조각 수, sha)로 INT4에 닿지 못하면 = **(iii) 환경**(코드 결함 → 고쳐 한 번 더 push는 예산 안에서만, 0.3h 이하로 끝나는 경우).
- 결과 뒤 고치지 않습니다(R55: 코드 일치 탐침의 기준 고침만, 커밋에 적음).

## 2. PASS일 때: Av734tpkim2 · Av734q38kim2 (빌드 · CPU 점검 · 커밋 요청서까지, 제출 S1)

### 2.1 대리가 정한 제약 (결과 전, `cap_proxy_h74.py` → `logs/cap_proxy_h74.log`, B0 바탕)

| V1 | BA | Δ vs X_A [95 %] |
|---|---|---|
| INT4만 @0.08 · 0.10 · 0.12 | 0.6676 · 0.6746 · 0.6791 | −0.0185 · −0.0115 · −0.0070 |
| INT4만 @0.15 · **0.20** · 0.243 · 0.2946 | 0.6831 · **0.6917** · 0.6928 · 0.6931 | −0.0029 · **+0.0056** [−0.0007, +0.0115] · +0.0067 · +0.0071 |
| INT4 @0.10 + IQ3-A 다음 행 → 0.243 | 0.6883 | +0.0022 |

- **H73 (b) 글자 그대로(streamed 벽시계 상한 V1 시작 + 3,300 s)** 는 큐를 그 안에 맞춰야 하므로 INT4 덮개가 약 0.10(Flash 약 62k 행)으로 줄고, 대리 **−0.0115**로 A보다 낮습니다(성공해도). 그래서 (b)는 아래 (b′)로 바꿔 짓고, 3,300 s 판의 예측은 기록만 합니다(S1 판단 몫).

### 2.2 고침 (V27 `paired_reader` · `v1_stage`에 "ours v21-H74" 표시)

- **(a) 기준 글 24개 동치 검사**: `rows_h74.txt` 첫 24행 중 참 GLM 12 · 비GLM 12(고정 목록)를 INT4 · Flash 큐 끝에 함께 넣음(Kimi `side` 행처럼 V1 투표에는 안 씀). INT4 패스 직후 `glm53:*` 단독 열로 1차 검사, Flash 뒤 115열 전부 2차 검사: **열 Spearman 중앙값 ≥ 0.98 ∧ 최소 ≥ 0.90 ∧ `glm53:*` \|평균 차\| ≤ 0.25 SD**(24행이라 ③보다 느슨). 실패 → `use_iq3_fallback`(1차 실패면 IQ3에 큰 시간이 남음).
- **(b′) 계획 기반 벽시계 상한**: `STREAM_PLAN` = max(1,450, 1.15 × T₁ × max(1, P/83,596))(T₁ = 탐침 `int4_seconds`, P = 계획 위치 수, 위치에 비례로 늘린 상한 — 보수적), Flash 계획 = 탐침 실측 Flash 초/행으로 다시 맞춘 값 × 1.25. streamed 큐 덮개 상한 **c_s = 0.20**(대리에서 X_A를 넘는 가장 작은 덮개, `--max-cover`는 IQ3 길에 그대로 0.40). "INT4 앞 행 + IQ3 다음 행" 섞은 판은 짓지 않습니다(코드 변경이 크고 대리 +0.0022). streamed 벽시계 상한 = V1 시작 + 1.10 × (STREAM_PLAN + 145 + Flash 계획(c_s)); 넘으면 죽이고 `use_iq3_fallback`.
- **(c) Flash timeout** = Flash 예산 + 60 s(`subprocess.run(timeout=…)`), INT4는 V27 그대로(`min(2,200, …)`).
- q38kim2 = 같은 고침을 H56 A안(Av734q38 바탕) 셀에 얹음(H73 4장: 셀 바이트 같음). make 스크립트 하나(`make_h74.py`의 빌드 부분)가 두 판을 짓습니다. Kimi 셀 · R43 가드는 H56 그대로.

### 2.3 빌드 관문 (결과 전 숫자)

- 탐침 실측 T₁ · Flash 초/행으로 H56 `ledger_h56` 식(B nominal V1 시작 6.533h, 시험 4,053행)에서 c_s = 0.20 큐의 streamed 시간 S와 상한 S_cap를 계산 → 실패 시 IQ3 left = 7,981 − S_cap → H73 식으로 IQ3 덮개 c_f.
- **관문 G**: 대리 E = 0.85 × Δ(INT4@0.20) + 0.15 × Δ(IQ3-A@c_f)(실패 확률 0.15는 미리 정한 값, (추정)) **≥ +0.002** ∧ S_cap ≤ 7,021 s. 통과하면 두 판 빌드 · CPU 점검 · FAST_COMMIT 요청서(커밋은 S1이 자리 정함, 커밋 ≤ 2는 이 카드 GPU 안). 못 넘으면 빌드하지 않고 줄을 닫음(아래 3장과 같은 처리).
- LB 문턱(제출 때, H56과 같음): ≥ 0.736 채택 · > 0.734 v22 · 0.733 ~ 0.734 묶음 · ≤ 0.732 닫음. **R83**: ≤ 0.730이면 "A의 PB-115 머리 눈금이 INT4 특징에도 맞다"는 가정이 같은 방향 → INT4 streamed 줄 닫음.

## 3. FAIL일 때

- **INT4 streamed V1 줄을 닫습니다**((i) · (ii) 어느 쪽이든). q38kim은 `--streamed`를 뺀 판(= Av734q38 + Kimi probe만, GLM INT4 기준 없음)만 **설계**합니다(빌드 없음, 대리에서 잰 적 없음을 적음).

## 4. 실행 · R80

- `make_h74.py`: 탐침 커널 `kernel_probe/`(ipynb `metadata.kaggle` 5열쇠 꼴, T4×2, private, internet off, docker 고정 없음, 입력 = 대회 1 · 데이터셋 3 · 커널 1 · 모델 6 = 11), 모듈 8개는 H56 `mods/` 바이트 그대로 `%%writefile`(sha 표 대조), 드라이버 · rows 파일, expq 요청서 `req/probe.json`(timeout 1.6h).
- **R80 CPU dry-run** `dryrun_h74.py` → `logs/dryrun_h74.log`: H56 가짜 /kaggle/input(INT4 저장소 실제 크기 희소 파일 + 실제 머리 · tokenizer) + 가짜 Flash 조각 6 · ntl-segrun · lib · pb115 spec. 노트북 셀을 차례로 실행(GPU 두 프로그램만 같은 꼴 가짜) → 드라이버 끝까지(`paired_complete`, XT · npz · report) + `eval_h74.py`가 가짜 출력으로 표를 냄 + 음의 길(INT4 예외 → `use_iq3_fallback` 기록, 벽시계 죽임 기록). 모두 PASS여야 push.
- 시간 추정: GPU 탐침 약 1.0 ~ 1.25h(설정 5분 + INT4 ≤ 30분 + Flash 약 30 ~ 38분, 벽시계 4,500 s), 커밋 2 × 약 0.05h. 서버 CPU: dry-run 약 5분, eval 약 10분(LGB 1스레드 × 10 맞춤), 빌드 · 점검 약 15분.

## 5. 삭제 계획
- 가짜 /kaggle/input · dry-run 산출물(scratch)은 점검 뒤 지움. 커널 출력(점수 npz · XT · 로그)은 근거로 남김. 체크포인트 · 캐시 없음.
