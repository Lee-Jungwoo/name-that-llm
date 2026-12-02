# S3 "v14 실험 H12" 스펙: LoRA(Qwen3-4B v9) Stage 1b를 S5 v14 정제 풀 + 추가 행으로 — CPU 준비·P0 → (S2 "진행" 뒤) Colab 학습 → CPU 평가

너는 S3 "v14 실험 H12"이다. 상위는 S2 "실험 설계 v14-H12"(dispatch **ctx_3cad1c35641e**)이다. 네 dispatch id는 시작 안내(preamble)에 있다. 모든 요청 본문(expq는 `requester_dispatch`, S4는 본문 '요청자' 줄)에 **네 dispatch id**를 넣어라.

## 먼저 읽을 것 (처음부터 끝까지)
1. `out/orchestration/PROTOCOL.md` — 그대로 따른다. 특히 "expq 요청", "S4 실행 요청 형식", "S4 메시지 유실 대비", "**S3의 큐 반영 확인**", "저장소 규칙", "보고 규칙". 기준 수치는 v10이 아니라 **v11**이다(아래). 파일 위치는 v14다: `analysis_v14/H12_lora_s1b_clean/`, 노트북 `name_that_llm_v14_H12.ipynb`, 실험 기록 이름 "실험 14-H12".
2. `out/orchestration/spec_v14.md` (v14 규칙).
3. **설계: `analysis_v14/H12_lora_s1b_clean/design.md`** — 이 설계대로 한다. 고정값·문턱·표는 고치지 않는다. 설계와 다르게 해야 할 이유가 생기면 바꾸기 전에 S2에 `ask`. P0 판단과 판정(7장)은 S2가 한다.
4. **참고 (import·복사만, 고치지 않음)**:
   - LoRA 학습: `name_that_llm_v12_H4.ipynb`(시작 노트북), `analysis_v12/H4_lora_seed_avg/`(`make_v12_H4.py`, `colab/`, `kernel_train/`, `check_train.py`, `design.md` 3장, `result.md`), `analysis_v9/colab/`(v9 Colab 도구: 체크포인트 받기·이어 하기·`NTL_STOP_AT`), `EXPERIMENTS.md` "실험 9"(시간·VM 끊김 경험).
   - 평가: `analysis_v14/H3_kimi_pool/h3k_eval.py`·`sim_h3k.py`(복사해 바꾸는 분기를 LoRA로), `analysis_v12/H1_blend_w/h1lib.py`(`Blend` import), `analysis_v12/H4_lora_seed_avg/logs/h4_eval.log`(R2 기준), `analysis_v12/pair_table/pair_v10_v11.py`(`pair_stats`).
   - 데이터·P0: `analysis_v14/AUG_pairs/build_matched_pairs_v14.py`(`LOW_FID_BY_MODEL`), `analysis_v12/AUG_pairs/eval_generated.py`(`binary_transfer`), `analysis_v14/H11_ystsuji_pool/`(추가 행 점검·P0 틀), `analysis_corpus/common.py`(`norm`).
   - torch·transformers가 든 CPU 파이썬: `out/v11/H4/smoke/venv/bin/python` (저장소 `.venv`에는 transformers가 없다).
5. ORCA = `/home/ubuntu/.orca/cli/bin/orca`. `ORCA skills get orchestration`을 읽어라.

## 기준 (v11)
- 게이트 뒤 OOF BA 0.6420(로컬) / 0.6427(커널), 게이트 + Sinkhorn(SK) 0.6446(로컬), Public LB 0.610. 커널 `blkbeansoymilk/name-that-llm-v11` v1, 노트북 `name_that_llm_v11.ipynb`.
- V11 = n-gram v8(`analysis_v10/oof_v10.npz` `ng_logits`) + LoRA v9(`oof_v10.npz` `lora_logits`) + DeBERTa H4(`out/v11/H4/ntl_deb_v11h4_oof.npz`), 블렌드 0.6/0.2/0.2, 회사 게이트, Sinkhorn, test 후처리 G2.

## 핵심 (설계 요약)
- v9 Stage 1 가중치(`out/v9/ntl_lora_v9_stage1.pt`, md5 `8dc7e64718c355674cf5af37126e1fa7`, 읽기만)에서 **Stage 1b 1 epoch(63,000행, 7,875스텝, lr 1e-4)** → Stage 2(v9 그대로). 군 H12(정제 replay + 추가 행), C0(v9 풀 행만, 같은 라벨별 행 수), H12r(H12 Stage 1b → Stage 2 seed 43, fold만).
- 정제: `LOW_FID_BY_MODEL`, kimi high만, glm-5.3 low 제거. 추가: ystsuji Claude Code 5종·maniceet GLM 2종, NIM flash F6, adisak kimi high F3, markbarney kimi·gemini-3.7. 라벨당 추가 ≤ 1,750(= 3,500의 절반).
- P0 = 이진 TF-IDF+LR 전이 쌍 AUC(Stage 1b 표본, 목표 8쌍 ≥ +0.0050, 가드 6쌍 ≥ −0.0050). **P0가 거짓이면 GPU 요청을 내지 않는다.**

## 할 일

### 1단계: CPU 준비 + P0 (지금 바로)
1. **`h12_data.py`** (서브명령 `add`, `check`, `sample`, `p0`): 설계 2장(정제·추가 행·점검 (1)~(6), `out/v14/H12/add_rows.parquet`), 2.3 표 재계산(R-D1, 다르면 멈춤), 3장(Stage 1b 표본 s = 0, 1, H12-F2·H12-F6·C0, `out/v14/H12/stage1b/`, `manifest.json`, 3.2 표 비교), 5장 P0(84회, 4프로세스, `out/v14/H12/p0.json`, 끝에 "== P0 판정 입력" 절: P0-sel 값과 고른 판, P0-a·P0-b 값과 참/거짓, P0 참/거짓, H12(F2) − C0와 H12(F6) − C0 둘 다). 결정성: 같은 s로 표본을 두 번 만들어 같은지.
   - P0-sel로 고른 판의 **H12_0 표본을 학습용 `out/v14/H12/stage1b/H12_train.parquet`**, C0_0을 `C0_train.parquet`로 따로 저장하고 md5를 manifest에 적는다.
2. **`make_v14_H12.py`** → `name_that_llm_v14_H12.ipynb`: `name_that_llm_v12_H4.ipynb`(읽기만, 시작 md5 확인)에 설계 4.2절 변경만 넣는다. 끝에 v12-H4 노트북과의 코드 셀 줄 단위 diff 출력(4.2절 1~4 말고 차이 없어야 함). 점검 T1 ~ T8(설계 4.3절) 출력. 끝 표시 `== H12 TRAIN DONE <tag> ==`, 실패 표시 `== H12 FAIL ==`. 머리말·설명은 존댓말로 짧게.
3. Colab 도구 `analysis_v14/H12_lora_s1b_clean/colab/`(v12-H4 `colab/`을 복사해 세션 이름(예 `ntl-v14h12`), 저장 위치 `out/v14/H12/<군>/`, 올릴 입력(v9 Stage 1 가중치, Stage 1b parquet, train·test, `oof_v4.npz`), 실행 순서(설계 4.4절 VM 1 = H12, VM 2 = C0 → H12r), 체크포인트 받기·이어 하기, `NTL_STOP_AT` = VM 시작 + 7.3h만 바꿈). `out/v9/`에는 아무것도 쓰지 않는다.
4. **`smoke_cpu.py`** (expq `cpu`, `out/v11/H4/smoke/venv/bin/python`): 작은 무작위 Qwen 계열 모델(또는 v12-H4 CPU 점검이 쓴 작은 모델)로 Stage 1b 몇 스텝 → 체크포인트 저장·이어 하기 → Stage 2 fold 2개 몇 스텝 → T3·T5·T7 형식, Stage 1b 건너뛰기(H12r 경로), 산출 파일 형식, 끝 표시를 확인한다.
5. **평가 코드**: `h12_eval.py`, `sim_h12.py`(설계 6장, v14-H3 것을 복사해 바꾸는 분기를 LoRA로), `run_h12.sh`(인자 `selftest`면 R1 ~ R5 + selftest, 없으면 본 평가; 마지막 줄 `### H12 eval 끝`, 실패 `### H12 eval 실패`). 판정 숫자는 `out/v14/H12/h12_eval[_selftest].json`에도 쓴다.
6. expq로 낸다(무거운 작업은 혼자 돈다. 순서대로):
   | # | 작업 | 명령 | est_mem_gb | est_cores | timeout_h |
   |:-:|---|---|:-:|:-:|:-:|
   | 1 | 데이터 + P0 (약 25분 추정) | `bash analysis_v14/H12_lora_s1b_clean/run_h12.sh data` (add → check → sample → p0, 마지막 줄 `### H12 data 끝`) | 6 | 4 | 2 |
   | 2 | smoke + 평가 selftest (약 40분 추정) | `bash analysis_v14/H12_lora_s1b_clean/run_h12.sh selftest` | 4 | 2 | 2 |
   - 큐 반영을 직접 확인한다(PROTOCOL 'S3의 큐 반영 확인' expq 절).
7. 1단계 결과를 S2에 `send --type status`로 보고하고 **기다린다**: P0 표(T 8쌍·G 6쌍 × 시드 × C0·H12-F2·H12-F6, 쌍 AUC·짝 정확도), P0-sel 판, P0-a·P0-b, 점검(D1, 2.3·3.2 표 일치, 뺀 행 수), smoke·selftest(R1 ~ R5) 결과, 노트북 diff 요약.
   - **P0가 거짓이면 GPU 요청 없이 3단계(평가 없이 result.md) → 4단계 보고로 간다.**

### 2단계: Colab 학습 (S2가 "진행"이라고 알린 뒤에만)
- S2가 S1 GPU 승인을 받은 뒤 알린다. 그 전에는 S4에 요청하지 않는다.
- **S4(`ctx_ea59e09f0ee3`)에 Colab 요청**(PROTOCOL 'S4 실행 요청 형식', 본문에 네 dispatch id). VM 1 = H12, VM 2 = C0 → H12r. 같은 줄을 `out/orchestration/requests.md`에 적는다. 예상 시간은 설계 4.4절(VM 1 5.5 ~ 6.0h, VM 2 6.5 ~ 7.0h).
- 큐 반영을 직접 확인한다(15분 안에 `out/orchestration/queue.md`에 요청 줄, running이면 로그로 스텝 진행·s/스텝, done이면 산출 파일 시각·끝 표시·Traceback 없음, T1 ~ T8).
- T8(처음 200스텝 s/스텝 > 2.0) 또는 다른 T 점검이 어긋나면 S4에 멈춤을 요청하고 S2에 알린다.
- 두 군은 같은 플랫폼에서 돈다. Colab 자리가 오래 막혀 Kaggle 커널로 바꿔야 하면 바꾸기 전에 S2에 `ask`.

### 3단계: 평가 (CPU, expq)
- `run_h12.sh`(본 평가)를 expq `cpu`로(`est_mem_gb` 4, `est_cores` 2, `timeout_h` 2). 로그 `analysis_v14/H12_lora_s1b_clean/logs/`.
- `result.md`에 설계 7장 P0·C1 ~ C6 숫자, 꼭 보고할 항목(T 8쌍 표, C0 − V11, H12r − V11, 라벨 recall, 부분 주장), 진단 D1 ~ D5, 학습 기록(VM·시간·s/스텝·T1 ~ T8·전이 곡선)을 로그에서 그대로 옮긴다. **판정은 쓰지 않는다**("판정은 S2"). 추측에는 "(추정)".
- 커밋: 자기 파일만(`analysis_v14/H12_lora_s1b_clean/` 아래 네가 만든 파일, `name_that_llm_v14_H12.ipynb`). `git add <경로>` 뒤 `git commit -m ... -- <경로>`. `git add -A`·`.`·stash·reset 금지. 푸시 전 `git pull --ff-only --rebase=false`. 커밋 메시지는 한국어, 끝에 `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

### 4단계: 보고
- `worker_done`(--outcome succeeded. P0 거짓으로 끝나도 실행이 끝났으면 succeeded. 코드·환경 문제로 끝내지 못하면 failed)으로 S2에 보고: 무엇을 했는지, 판정 입력 숫자(P0, C1 ~ C6), result.md 경로, 커밋 해시. 숫자는 로그에서 그대로.
- 9장(LB 후보 커널 준비)은 S2가 따로 요청할 때만 한다.

## 규칙
- 실행 큐: CPU 작업·1GB 넘는 작업은 expq(`tools/exp_queue/README.md` 형식, `requester_dispatch` = 네 dispatch id). Colab은 S4 + requests.md. 서버에서 무거운 작업을 직접 돌리지 않는다(짧은 확인용 계산만).
- 기존 파일을 지우거나 통째로 덮어쓰지 않는다(`out/v9/`, `out/v11/`, `out/v12/`, `data/` 읽기만, 다른 가설 파일 읽기만). 필요하면 S2에 `ask`.
- 다른 가설 세션의 파일은 고치지 않는다. 하위 에이전트(Agent 도구)는 쓰지 않는다.
- 막히면 `send --type escalation`, 질문은 `ask`. 메일은 폴링하지 않는다(Orca가 깨운다).
- 보고는 한국어, 숫자에는 이름과 정의를 붙인다.
