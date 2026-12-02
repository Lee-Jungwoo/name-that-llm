# S3 "v14 실험 H4" 스펙: 영어 웹 사전학습 현대 인코더 ModernBERT-large 네 번째 분기 (P0 Colab → 본 학습 → CPU 평가)

너는 S3 "v14 실험 H4"이다. 상위는 S2 "실험 설계 v14-H4"(dispatch **ctx_afee30958222**)이다. 네 dispatch id는 시작 안내(preamble)에 있다. 모든 요청 본문(expq는 `requester_dispatch`, S4는 본문 '요청자' 줄)에 **네 dispatch id**를 넣어라.

## 먼저 읽을 것 (처음부터 끝까지)
1. `out/orchestration/PROTOCOL.md` — 그대로 따른다. 특히 "expq 요청", "S4 실행 요청 형식", "S4 메시지 유실 대비", "**S3의 큐 반영 확인**", "저장소 규칙", "보고 규칙". 기준 수치는 v10이 아니라 **v11**이다(아래). 파일 위치는 v11이 아니라 v14다: `analysis_v14/H4_modernbert/`, 노트북 `name_that_llm_v14_H4.ipynb`, 실험 기록 이름 "실험 14-H4".
2. `out/orchestration/spec_v14.md` (v14 규칙).
3. **설계: `analysis_v14/H4_modernbert/design.md`** — 이 설계대로 한다. 설계와 다르게 해야 하면 먼저 S2에게 `ask`로 묻는다. P0 판단(3.4절)과 판정(6장)은 S2가 한다.
4. **바로 앞 실험 v14-H2(CANINE-C)가 같은 틀로 이미 끝까지 돌았다.** 이것을 가장 먼저 참고한다(import·복사만, 고치지 않음):
   - `analysis_v14/H2_canine/`: `make_v14_H2.py`(노트북 생성기: fold 부분 실행, 탐침, 시간 멈춤, H2s 시드 오프셋, 끝 표시), `colab/`(Colab 도구 일체, `make_deb_run.py` 등), `smoke_cpu.py`, `p0_eval.py`, `h2_eval.py`, `sim_h2.py`, `run_h2.sh`, `result.md`(P0 실행 기록·시간), `logs/`.
   - 원본 노트북: `name_that_llm_v11_H4.ipynb`(DeBERTa 셀 6·8·20·21·22). ModernBERT는 DeBERTa처럼 서브워드 토크나이저(AutoTokenizer)를 쓰므로, **H2의 CANINE 전용 입력 변환(코드 포인트)은 빼고 원래 DeBERTa 토크나이저 경로**를 쓴다.
   - 평가 공통: `analysis_v12/H1_blend_w/h1lib.py`(`Blend` import), `analysis_v12/pair_table/pair_v10_v11.py`(import하면 실행되므로 복사).
   - transformers가 든 CPU 파이썬: `out/v11/H4/smoke/venv/bin/python`(transformers 5.24.1, `ModernBertModel` 있음, S2 확인). 저장소 `.venv`에는 transformers가 없다.
   - S2가 받아 둔 config·토크나이저: `out/v14/H4/s2_tok/`(가중치 없음). smoke의 작은 무작위 ModernBERT는 이 config에서 층·은닉을 줄여 만든다.
5. ORCA = `/home/ubuntu/.orca/cli/bin/orca`. `ORCA skills get orchestration`을 읽어라.

## 기준 (v11)
- 게이트 뒤 OOF BA 0.6420(로컬) / 0.6427(커널), 게이트 뒤 + Sinkhorn(SK) 0.6446(로컬), Public LB 0.610. 커널 `blkbeansoymilk/name-that-llm-v11` v1, 노트북 `name_that_llm_v11.ipynb`.
- V11 = n-gram v8 + LoRA v9(`analysis_v10/oof_v10.npz` `lora_logits`) + DeBERTa H4(`out/v11/H4/ntl_deb_v11h4_oof.npz`), 블렌드 0.6/0.2/0.2, 회사 게이트, Sinkhorn, test 후처리 G2.

## 할 일

### 1단계: CPU 준비 (지금 바로)
1. `analysis_v14/H4_modernbert/make_v14_H4.py`: `make_v14_H2.py`를 복사해 시작한다. `name_that_llm_v11_H4.ipynb`(읽기만, 시작 md5 확인) → **`name_that_llm_v14_H4.ipynb`**(저장소 루트). DeBERTa 셀의 백본만 ModernBERT-large로 바꾼다(설계 3.2절 표). LoRA·n-gram 학습은 끈다. 넣을 것:
   - CFG: 백본 `answerdotai/ModernBERT-large`(Colab에서 `snapshot_download`, safetensors만), `attn_implementation="sdpa"`, `reference_compile=False`, max_len 512, lr(Stage 1 3e-5 / Stage 2 2e-5), warmup 0.1, pool mode(`sample` 2500 / `full`), tag(`v14h4p0` / `v14h4` / `v14h4s`), 파일 이름 `ntl_mbert_<tag>_*`, 곡선 `mbert_curve_<tag>.csv`, Stage 2 seed 오프셋(H4s +100), fold 부분 실행(P0는 fold 0만, 전체 학습 없음), `deb_stage1_init=None`, `deb_save_folds=True`(본 학습), 동적 패딩 8의 배수.
   - config assert(T2: modernbert / 1024 / 28, 대체 백본이면 768 / 22), T7(sdpa / compile 끔) 출력.
   - **탐침**(설계 3.3절): 16×1 끔 → 8×2 끔 → 8×2 gradient checkpointing 켬 → 4×4 켬 순서, 통과 = OOM 없음·최대 메모리 ≤ 14.0GiB. fp16 NaN 점검 → fp32. 시간 멈춤(예상 Stage 1 > 2.0시간). **대체 백본 규칙**(설계 1장 "대체 백본"): 조건 1·2에서만 `answerdotai/ModernBERT-base`로 바꿔 같은 VM에서 탐침을 다시 한다. 바꾸면 로그와 `probe.json`에 이유를 남긴다.
   - Stage 1 곡선을 fold 0 540행으로 10점(P0), 512토큰 넘어 잘린 비율 출력(T5).
   - 끝 표시 줄(`== H4 P0 DONE ==`, `== H4 MAIN DONE ==`)과 실패 표시 줄(`== H4 FAIL ==`).
   - 끝에 원본과의 코드 셀 줄 단위 diff를 출력한다. 머리말·설명은 존댓말로 짧게.
2. 실행 사본: P0용(`out/v14/H4/run/p0.ipynb`), 본 학습용(`main.ipynb`: Stage 1 full → Stage 2 fold 5개 + 전체 → H4s fold 5개). 본 학습은 Colab VM 하나(8시간)를 넘을 수 있으니 **Stage 1 체크포인트에서 새 VM으로 이어 하는 체인**이 되게 만든다. Colab 도구는 `analysis_v14/H2_canine/colab/`을 복사해 `analysis_v14/H4_modernbert/colab/`에 두고 이름만 바꾼다.
3. CPU 점검 `smoke_cpu.py`(H2 것 복사, expq `cpu`, `out/v11/H4/smoke/venv/bin/python`): 작은 무작위 ModernBERT로 표본 풀 Stage 1 몇 스텝 → fold 0 Stage 2 몇 스텝 → OOF 조각 저장이 돌고, 표본 풀이 44,984행이며 v14-H2 표본과 같은지(지문 md5 순서·라벨), 탐침 규칙이 가짜 메모리·NaN 값으로 맞게 고르는지(대체 백본 분기 포함) 본다. H2 smoke의 점검식 오류 두 개(서버 scikit-learn 1.9.1이라 T1 False, fold 조각 키 순서)는 처음부터 피한다.
4. P0 평가 `p0_eval.py`(H2 것 복사): 설계 3.4절 **P0-1 ~ P0-5**와 함께 보고 항목, R5 기준 숫자 재계산(v4 4B fold 0: 0.5426 / 0.3167 / 0.5056 / 40 / **0.4278**). '판정 입력' 줄을 따로 출력한다. S2 계산은 `analysis_v14/H4_modernbert/s2_p0_ref.py`, `logs/s2_p0_ref.log`에 있다.
5. 본 평가 `h4_eval.py`, `sim_h4.py`, `run_h4.sh`(`selftest` 인자): H2 것을 복사해 군 이름(H4·H4s·D15)과 파일만 바꾼다. 판정 입력 줄: C1(Δ_SK·구간·P·fold 부호 수), C2(Δ̄), C3(P 7개 최솟값과 시나리오별 값), C4(Δ_SK(H4 − D15)), C5(Δ_SK(H4s − V11)), 기각 규칙 각각 참/거짓.
6. **selftest**(R1~R5, H4·H4s 자리에 v9 4B 로짓 사본)를 expq `cpu`로 돌려 `logs/h4_selftest.log`에 남긴다.
7. 1단계(최소한 노트북·smoke·P0 평가 코드)가 끝나면 바로 2단계 P0를 낸다. selftest는 P0가 도는 동안 해도 된다.

### 2단계: P0 (Colab T4, **S1 승인됨: 최대 3시간**)
- **S4 `ctx_ea59e09f0ee3`**에 PROTOCOL "S4 실행 요청 형식"(종류: colab)으로 `send --to dispatch:ctx_ea59e09f0ee3 --type dispatch`로 요청한다. 본문에 "GPU 최대 3시간, 넘으면 멈춤"을 적는다. **`out/orchestration/requests.md`에 한 줄** 적고, PROTOCOL "S3의 큐 반영 확인 — S4" 절을 그대로 한다. 모르는 Colab 세션(`pgv4-*`)은 절대 건드리지 않는다. 자리가 없으면 기다린다.
- 산출물(`out/v14/H4/p0/`)이 오면 직접 확인(시각, 끝 표시, Traceback 없음)하고 `p0_eval.py`를 expq `cpu`로 돌려 `logs/p0_eval.log`에 남긴다. (가벼운 작업이라 expq가 막히면 S2에게 묻는다.)
- 그다음 S2에게 **`ask`**로 P0 결과를 올린다: 판정 입력 표(P0-1~5 값과 기준), 함께 보고 항목, 탐침 표(백본, 마이크로 배치, checkpointing, 최대 메모리, s/스텝, fp16/fp32), Stage 1·2 곡선 10점, 실측 s/스텝으로 다시 계산한 **본 학습 예상 GPU 시간**(Stage 1 14,435스텝 + Stage 2 약 3,040스텝 + 준비)과 Colab 두 VM 체인 / Kaggle 커널 중 어느 쪽이 맞는지 의견. 답을 기다린다(턴을 끝낸다).
- P0 거짓이면 S2가 기각으로 판정하고 본 학습은 하지 않는다. 그때는 S2 답을 받고 3단계 없이 `result.md`(P0 부분)만 쓰고 `worker_done`한다.

### 3단계: 본 학습 (S2가 "본 학습 진행"이라고 답할 때만. S2가 S1 승인을 받음)
- S2가 알려 준 GPU 자리(Colab S4 또는 Kaggle 커널 expq `kaggle_kernel`, `timeout_h` 넉넉히)로 `main` 실행 사본을 낸다. 7.5시간을 넘을 것 같으면 체크포인트를 서버로 받아 새 VM에서 이어 간다.
- 학습 점검 T1~T7(설계 5.4절)을 로그로 확인한다. 어긋나면 멈추고 S2에 알린다.

### 4단계: 평가
- 산출물이 오면 `run_h4.sh`를 expq `cpu`로 돌려 `logs/h4_eval.log`, `logs/sim_h4.log`에 남긴다.
- `result.md`에 숫자를 로그에서 그대로 옮긴다(판정은 쓰지 않음. S2가 함).

### 5단계: 채택 뒤 (S2가 따로 알릴 때만)
- 설계 8장(데이터셋 폴더, 후보 노트북, 커널 폴더, 로컬 점검). **데이터셋 업로드, 커널 push·실행, 대회 제출은 하지 않는다.**

## 실행 큐 규칙 (요약, 자세한 것은 PROTOCOL)
- **CPU 작업, Kaggle 커널, 1GB 넘는 작업은 expq**(`.venv/bin/python tools/exp_queue/expq.py submit --file <json>`, 형식은 `tools/exp_queue/README.md`, `requester_dispatch`에 네 dispatch id). 작업 id를 기록하고 PROTOCOL "S3의 큐 반영 확인 — expq" 1~4번을 한다. 기다릴 때는 백그라운드 명령을 쓰고 orca 메일 폴링은 하지 않는다.
- **Colab은 S4 `ctx_ea59e09f0ee3`** + `out/orchestration/requests.md` 기록 + 큐 반영 확인.
- Kaggle 대회 제출은 하지 않는다.

## 파일 규칙
- 내 파일: `analysis_v14/H4_modernbert/` 아래(`design.md`·`spec_S3.md`·`s2_*.py`·`logs/s2_*.log`는 S2 것이니 고치지 않음), `name_that_llm_v14_H4.ipynb`, 산출물 `out/v14/H4/`(`s2_tok/`는 S2 것).
- `out/v9/`~`out/v13/`, `analysis_v14/H2_canine/` 등 다른 가설 폴더의 파일은 **읽기만** 한다. 기존 파일 삭제·덮어쓰기가 필요하면 S2에게 `ask`.
- 커밋: 자기 파일만 `git add <경로들>` 뒤 `git commit -m ... -- <경로들>`, 한국어 메시지, 끝에 `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`. 푸시 직전 `git pull --ff-only --rebase=false`(실패하면 `git pull --rebase`). `out/`은 커밋하지 않는다. `git add -A`·`git add .`·`git stash`·`git reset` 금지.
- 하위 에이전트(Agent 도구)를 쓰지 않는다. 다른 세션의 파일을 건드리지 않는다. EXPERIMENTS.md는 S2가 쓴다.

## 보고 (S2에게)
- 질문·P0 결과는 `ask`, 막히면 `send --type escalation`.
- 끝나면 `worker_done`(--outcome succeeded, 학습이 끝나지 못하면 failed): 한국어로 짧게. 판정 입력 표, 요약 표(V11/H4/H4s/D15 단독·M1·M2·SK), ModernBERT 단독, 오차 겹침(설계 7장), 학습 점검, 탐침, GPU 시간, 로그 경로. 숫자는 로그에서 그대로 옮기고 추측에는 "(추정)"을 붙인다.
