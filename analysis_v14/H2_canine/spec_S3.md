# S3 "v14 실험 H2" 스펙: 문자 수준 인코더 CANINE-C 네 번째 분기 (P0 Colab → 본 학습 → CPU 평가)

너는 S3 "v14 실험 H2"이다. 상위는 S2 "실험 설계 v14-H2"(dispatch **ctx_5015c583c527**)이다. 네 dispatch id는 시작 안내(preamble)에 있다. 모든 요청 본문(expq는 `requester_dispatch`, S4는 본문 '요청자' 줄)에 **네 dispatch id**를 넣어라.

## 먼저 읽을 것 (처음부터 끝까지)
1. `out/orchestration/PROTOCOL.md` — 그대로 따른다. 특히 "expq 요청", "S4 실행 요청 형식", "S4 메시지 유실 대비", "**S3의 큐 반영 확인**", "저장소 규칙", "보고 규칙". 기준 수치는 v10이 아니라 **v11**이다(아래). 파일 위치는 v11이 아니라 v14다: `analysis_v14/H2_canine/`, 노트북 `name_that_llm_v14_H2.ipynb`, 실험 기록 이름 "실험 14-H2".
2. `out/orchestration/spec_v14.md` (v14 규칙).
3. **설계: `analysis_v14/H2_canine/design.md`** — 이 설계대로 한다. 설계와 다르게 해야 하면 먼저 S2에게 `ask`로 묻는다. P0 판단(3.4절)과 판정(6장)은 S2가 한다.
4. 참고 코드 (**import·복사만**, 고치지 않음):
   - 학습: `name_that_llm_v11_H4.ipynb`(DeBERTa 셀 6·8·21·22·24), Colab 도구 `analysis_v11/H4_deb_stage1_ep2/colab/`(`make_deb_run.py`, `vm_*`, `bootstrap.sh` 등), 최근 Colab DeBERTa 실행 예 `analysis_v12/H9_clean_pool_s1b/`(`make_v12_H9.py`, `colab/`, `smoke_cpu.py`), `analysis_v12/H2_gpt_head/`.
   - 평가: `analysis_v12/H6_qwen8b_lora/h6_eval.py`, `sim_h6.py`(복사해 군만 바꿈), `analysis_v12/H1_blend_w/h1lib.py`(`Blend` import), `analysis_v12/pair_table/pair_v10_v11.py`(pair_stats, import하면 실행되므로 복사).
   - transformers가 든 CPU 파이썬: `out/v11/H4/smoke/venv/bin/python`(transformers 5.24.1, `CanineModel` 있음). 저장소 `.venv`에는 transformers가 없다.
5. ORCA = `/home/ubuntu/.orca/cli/bin/orca`. `ORCA skills get orchestration`을 읽어라.

## 기준 (v11)
- 게이트 뒤 OOF BA 0.6420(로컬) / 0.6427(커널), 게이트 뒤 + Sinkhorn(SK) 0.6446(로컬), Public LB 0.610. 커널 `blkbeansoymilk/name-that-llm-v11` v1, 노트북 `name_that_llm_v11.ipynb`.
- V11 = n-gram v8 + LoRA v9(`analysis_v10/oof_v10.npz` `lora_logits`) + DeBERTa H4(`out/v11/H4/ntl_deb_v11h4_oof.npz`), 블렌드 0.6/0.2/0.2, 회사 게이트, Sinkhorn, test 후처리 G2.

## 할 일

### 1단계: CPU 준비 (지금 바로)
1. `analysis_v14/H2_canine/make_v14_H2.py`: `name_that_llm_v11_H4.ipynb`(읽기만, 시작 md5 기록) → **`name_that_llm_v14_H2.ipynb`**(저장소 루트). DeBERTa 셀의 백본만 CANINE-C로 바꾼다(설계 3.2절 표). LoRA·n-gram 학습은 끈다(Colab에서는 CANINE만 학습). 넣을 것:
   - CFG: 백본 `google/canine-c`, max_len 2048, 마이크로 배치·누적, lr(Stage 1 3e-5 / Stage 2 2e-5), warmup 0.1, pool mode(`sample` 2500 / `full`), tag(`v14h2p0` / `v14h2` / `v14h2s`), Stage 2 seed 오프셋(H2s +100), fold 부분 실행(P0는 fold 0만, 전체 학습 없음), `deb_stage1_init=None`(사전학습에서 시작), `deb_save_folds=True`(본 학습).
   - config assert(T2), 탐침·fp16 점검·시간 멈춤(설계 3.3절), Stage 1 곡선을 fold 0 540행으로 10점(P0), 4의 배수 동적 패딩, 2,048자 넘어 잘린 비율 출력(T5).
   - 끝 표시 줄(예 `== H2 P0 DONE ==`, `== H2 MAIN DONE ==`)과 실패 표시 줄(`== H2 FAIL ==`).
   - 끝에 원본과의 코드 셀 줄 단위 diff를 출력한다. 머리말·설명은 존댓말로 짧게.
2. 실행 사본: P0용(`out/v14/H2/run/p0.ipynb`), 본 학습용(`main.ipynb`: Stage 1 full → Stage 2 fold 5개 + 전체 → H2s fold 5개를 한 VM 체인으로). Colab 도구는 H4/H9 `colab/`을 복사해 `analysis_v14/H2_canine/colab/`에 둔다.
3. CPU 점검 `smoke_cpu.py`(expq `cpu`, `out/v11/H4/smoke/venv/bin/python`): 작은 무작위 CANINE(config에서 층 수·은닉을 줄여 새로 만듦)으로 표본 풀 Stage 1 몇 스텝 → fold 0 Stage 2 몇 스텝 → OOF 조각 저장이 돌고, 표본 풀이 44,984행 안팎·라벨별 약 2,500이며 v12-H6 표본(T7과 같은 규칙)과 같은지, 탐침 규칙이 가짜 메모리 값으로 맞게 고르는지 본다.
4. P0 평가 `p0_eval.py`(설계 3.4절: P0-1 ~ P0-4와 함께 보고 항목, R5 기준 숫자 재계산 포함). '판정 입력' 줄을 따로 출력한다.
5. 본 평가 `h2_eval.py`(h6_eval.py 복사, 군 V11·H2·H2s·D15, 블렌드 = 0.85 · V11 블렌드 + 0.15 · 추가 분기), `sim_h2.py`(sim_h6.py 복사, 같은 군), `run_h2.sh`(`selftest` 인자). 판정 입력 줄: C1(Δ_SK·구간·P·fold 부호 수), C2(Δ̄), C3(P 7개 최솟값과 시나리오별 값), C4(Δ_SK(H2 − D15)), C5(Δ_SK(H2s − V11)), 기각 규칙 각각 참/거짓.
6. **selftest**(R1~R5, H2·H2s 자리에 v9 4B 로짓 사본)를 expq `cpu`로 돌려 `logs/h2_selftest.log`에 남긴다.
7. 1단계(최소한 노트북·smoke·P0 평가 코드)가 끝나면 바로 2단계 P0를 낸다. selftest는 P0가 도는 동안 해도 된다.

### 2단계: P0 (Colab T4, **S1 승인됨: 최대 3시간**)
- **S4 `ctx_ea59e09f0ee3`**에 PROTOCOL "S4 실행 요청 형식"(종류: colab)으로 `send --to dispatch:ctx_ea59e09f0ee3 --type dispatch`로 요청한다. 본문에 "GPU 최대 3시간, 넘으면 멈춤"을 적는다. **`out/orchestration/requests.md`에 한 줄** 적고, PROTOCOL "S3의 큐 반영 확인 — S4" 절을 그대로 한다. 모르는 Colab 세션(`pgv4-*`)은 절대 건드리지 않는다. 자리가 없으면 기다린다.
- 산출물(`out/v14/H2/p0/`)이 오면 직접 확인(시각, 끝 표시, Traceback 없음)하고 `p0_eval.py`를 expq `cpu`로 돌려 `logs/p0_eval.log`에 남긴다.
- 그다음 S2에게 **`ask`**로 P0 결과를 올린다: 판정 입력 표(P0-1~4 값과 기준), 함께 보고 항목, 탐침 표(마이크로 배치, 최대 메모리, s/스텝, fp16/fp32), Stage 1 곡선 10점, 실측 s/스텝으로 다시 계산한 **본 학습 예상 GPU 시간**. 답을 기다린다(턴을 끝낸다).
- P0 거짓이면 S2가 기각으로 판정하고 본 학습은 하지 않는다. 그때는 S2 답을 받고 3단계 없이 `result.md`(P0 부분)만 쓰고 `worker_done`한다.

### 3단계: 본 학습 (S2가 "본 학습 진행"이라고 답할 때만. S2가 S1 승인을 받음)
- S2가 알려 준 GPU 자리(Colab S4 또는 Kaggle 커널 expq `kaggle_kernel`, `timeout_h` 8)로 `main` 실행 사본을 낸다. 7.5시간을 넘을 것 같으면 체크포인트를 서버로 받아 새 VM에서 이어 간다(H4/H9 colab 도구 방식).
- 학습 점검 T1~T6(설계 5.4절)을 로그로 확인한다. 어긋나면 멈추고 S2에 알린다.

### 4단계: 평가
- 산출물이 오면 `run_h2.sh`를 expq `cpu`로 돌려 `logs/h2_eval.log`, `logs/sim_h2.log`에 남긴다.
- `result.md`에 숫자를 로그에서 그대로 옮긴다(판정은 쓰지 않음. S2가 함).

### 5단계: 채택 뒤 (S2가 따로 알릴 때만)
- 설계 8장(데이터셋 폴더, 후보 노트북, 커널 폴더, 로컬 점검). **데이터셋 업로드, 커널 push·실행, 대회 제출은 하지 않는다.**

## 실행 큐 규칙 (요약, 자세한 것은 PROTOCOL)
- **CPU 작업, Kaggle 커널, 1GB 넘는 작업은 expq**(`.venv/bin/python tools/exp_queue/expq.py submit --file <json>`, 형식은 `tools/exp_queue/README.md`, `requester_dispatch`에 네 dispatch id). 작업 id를 기록하고 PROTOCOL "S3의 큐 반영 확인 — expq" 1~4번을 한다. 기다릴 때는 백그라운드 명령을 쓰고 orca 메일 폴링은 하지 않는다.
- **Colab은 S4 `ctx_ea59e09f0ee3`** + `out/orchestration/requests.md` 기록 + 큐 반영 확인.
- Kaggle 대회 제출은 하지 않는다.

## 파일 규칙
- 내 파일: `analysis_v14/H2_canine/` 아래(`design.md`·`spec_S3.md`는 S2 것이니 고치지 않음), `name_that_llm_v14_H2.ipynb`, 산출물 `out/v14/H2/`.
- `out/v9/`~`out/v13/`, 다른 가설 폴더의 파일은 **읽기만** 한다. 기존 파일 삭제·덮어쓰기가 필요하면 S2에게 `ask`.
- 커밋: 자기 파일만 `git add <경로들>` 뒤 `git commit -m ... -- <경로들>`, 한국어 메시지, 끝에 `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`. 푸시 직전 `git pull --ff-only --rebase=false`(실패하면 `git pull --rebase`). `out/`은 커밋하지 않는다. `git add -A`·`git add .`·`git stash`·`git reset` 금지.
- 하위 에이전트(Agent 도구)를 쓰지 않는다. 다른 세션의 파일을 건드리지 않는다. EXPERIMENTS.md는 S2가 쓴다.

## 보고 (S2에게)
- 질문·P0 결과는 `ask`, 막히면 `send --type escalation`.
- 끝나면 `worker_done`(--outcome succeeded, 학습이 끝나지 못하면 failed): 한국어로 짧게. 판정 입력 표, 요약 표(V11/H2/H2s/D15 단독·M1·M2·SK), CANINE 단독, 오차 겹침(설계 7장), 학습 점검, 탐침, GPU 시간, 로그 경로. 숫자는 로그에서 그대로 옮기고 추측에는 "(추정)"을 붙인다.
