# S3 "v12 실험 H4" 스펙: LoRA Stage 2 시드 2개 재학습 + 시드 3개 평균

너는 S3 "v12 실험 H4"이다. 상위는 S2 "실험 설계 v12-H4"(dispatch **ctx_4982ff164a88**)이다. 네 dispatch id는 시작 안내(preamble)에 있다. 모든 요청 본문(expq는 `requester_dispatch`, S4는 본문 '요청자' 줄)에 **네 dispatch id**를 넣어라.

## 먼저 읽을 것 (처음부터 끝까지)
1. `out/orchestration/PROTOCOL.md` — 그대로 따른다. 특히 "expq 요청", "S4 실행 요청 형식", "S4 메시지 유실 대비", "**S3의 큐 반영 확인**", "저장소 규칙", "보고 규칙". 단, 기준 수치는 v10이 아니라 **v11**이다(아래).
2. `out/orchestration/spec_v12.md` (v12 규칙).
3. **설계: `analysis_v12/H4_lora_seed_avg/design.md`** — 이 설계대로 한다. 설계와 다르게 해야 하면 먼저 S2에게 `ask`로 묻는다. 판정(5장)은 S2가 한다.
4. 참고 코드 (**import·복사만**, 고치지 않음): `analysis_v9/` (`make_v9.py`, `colab/`, `logs/colab_lora_t4_run2.log`, `kernel_train/`), `analysis_v12/H1_blend_w/` (`h1lib.py`, `h1_eval.py`, `sim_h1.py`, `run_h1.sh`, `result.md`의 R6 주의), `analysis_v11/H4_deb_stage1_ep2/h4_eval.py`, `analysis_v11/H6_gamma_nc/`, `analysis_v11/H1_assign/`.
5. ORCA = `/home/ubuntu/.orca/cli/bin/orca`. `ORCA skills get orchestration`을 읽어라.

## 기준 (v11)
- 게이트 뒤 OOF BA 0.6420(로컬) / 0.6427(커널), Public LB 0.610. 커널 `blkbeansoymilk/name-that-llm-v11` v1, 노트북 `name_that_llm_v11.ipynb`.
- BASE = n-gram v8 + LoRA v9(`analysis_v10/oof_v10.npz` `lora_logits`) + DeBERTa H4(`out/v11/H4/ntl_deb_v11h4_oof.npz`), 블렌드 0.6/0.2/0.2, 회사 게이트, test 후처리 G2.

## 할 일

### 1단계: CPU 준비 (GPU 요청 전에 끝냄)
1. `analysis_v12/H4_lora_seed_avg/make_v12_H4.py`: `name_that_llm_v9.ipynb`(읽기만, 시작 md5 기록) → **`name_that_llm_v12_H4.ipynb`** (학습 노트북, 저장소 루트). 설계 3.1·3.2절:
   - CFG 새 키 `lora_stage2_seed=42`, `lora_file_tag="v9"`. **`CFG["seed"]`(42)는 바꾸지 않는다**(fold 분할을 정함).
   - `train_stage`: 이름이 `stage2`로 시작하면 배치 seed = `lora_stage2_seed + epoch`, 시작할 때 `torch.manual_seed`·`torch.cuda.manual_seed_all(lora_stage2_seed)`. Stage 1 경로는 그대로.
   - 첫 epoch 배치 순서 해시를 출력한다(설계 T4: seed 42와 실행 seed를 둘 다 출력).
   - fold·full·OOF 파일 이름을 `ntl_lora_{lora_file_tag}_...`로. `STAGE1_FILE`은 `ntl_lora_v9_stage1.pt` 그대로.
   - 끝에 v9 노트북과의 코드 셀 줄 단위 diff를 출력(설계 3.2절의 변경만 있어야 함). 머리말·4장 설명은 존댓말로 짧게.
2. `analysis_v12/H4_lora_seed_avg/colab/`: `analysis_v9/colab/`을 복사해 H4용으로 고친다. 세션 이름 `ntl-v12h4`, 서버 저장 위치 `out/v12/H4/s43/`, `out/v12/H4/s44/`. 실행 사본은 `make_lora_run.py` 방식, NTL_CFG는 설계 3.2절 끝의 JSON(마이크로 배치 4 × 누적 2). Stage 1 가중치 `out/v9/ntl_lora_v9_stage1.pt`(md5 `8dc7e64718c355674cf5af37126e1fa7`, **읽기만**)를 VM의 입력 폴더에 올린다. **Open Pool은 받지 않는다**(Stage 1을 안 함. 준비 셀의 풀 다운로드는 실행 사본에서만 건너뛰게). 실행 폴더는 시드마다 빈 새 폴더. 순서: s43 → s44 (같은 VM).
3. CPU 점검: Qwen3-0.6B 같은 작은 모델이나 가짜 모델로 Stage 2 fold 하나를 몇 스텝 돌려, 시드 해시가 바뀌는지, 파일 이름·OOF 키·모양([2,699 × 18])이 맞는지 본다. 1GB 넘거나 오래 걸리면 expq로 낸다.
4. 평가 코드 `h4_eval.py`(설계 4.1·4.2·4.4절), `sim_h4.py`(4.3절), `run_h4.sh`. `h1lib.py`의 `Blend` 등을 import한다(복사해도 됨, 원본은 고치지 않음). 판정 입력 줄(C1의 Δ·구간·P·fold 부호 수, C2의 Δ̄·최솟값, C3의 평균 이득)과 잡음 보고 표를 따로 출력한다.
5. **selftest**(설계 R1·R2·R3, s43 = s44 = v9 가짜 입력)를 expq `cpu`로 돌려 `logs/h4_selftest.log`에 남긴다.
6. 1단계가 끝나면 S2에게 `send --to dispatch:ctx_4982ff164a88 --type status`로 짧게 알린다(selftest 로그 끝, 실행 사본 경로).

### 2단계: GPU 실행 — **S1이 Kaggle GPU 커널로 승인함 (2026-11-30, S1 msg_000d2da8ec38)**
- 1단계(selftest 포함)가 끝나면 바로 **Kaggle 경로**로 낸다. Colab(S4)에는 요청하지 않는다(v12-H2가 쓰는 중).
- S1 조건:
  - 비공개 커널 하나로 두 시드를 차례로(s43 → s44) 돌린다. **시드 하나가 끝날 때마다 그 시드의 fold·full 가중치와 OOF npz를 `/kaggle/working`(출력)에 저장**해, 중간에 끊겨도 첫 시드가 남게 한다.
  - expq `kaggle_kernel`의 `timeout_h`는 **9**.
  - **Kaggle에서 3시간 넘게 QUEUED이면 다시 push하지 말고** 그 커널을 그대로 둔 채 S2에게 `ask`한다(S2가 S1에 올려 Colab으로 옮길지 정함).
- 아래 "Kaggle이면" 절차를 따른다. "Colab이면" 절은 S2가 Colab으로 옮기라고 알릴 때만 쓴다.
- **Colab이면** (S2가 따로 알릴 때만): **S4 `ctx_ea59e09f0ee3`**에 PROTOCOL "S4 실행 요청 형식"(종류: colab)으로 `send --to dispatch:ctx_ea59e09f0ee3 --type dispatch` 요청하고, 본문은 `out/v12/H4/req/s4_request.md`에 둔다. **`out/orchestration/requests.md`에 한 줄 적는다**(시각, 요청자 이름·dispatch id, 제목, 실행물 경로). 예상: GPU 약 3.9시간, VRAM은 v9 Stage 2 수준(T4 16GB 안), `NTL_STOP_AT` = VM 시작 + 7.3시간. 지금 v12-H2가 Colab을 쓰고 있으므로 그 뒤 순서다.
- PROTOCOL "S3의 큐 반영 확인 — S4" 절을 그대로 한다(15분 안에 queue.md 줄 확인, 없으면 재전송 + requests.md "재전송" 줄, running이면 세션 이름·로그 확인, done이면 산출물 시각·완료 문자열·Traceback 없음 직접 확인). 기다릴 때는 백그라운드 명령을 쓰고 orca 메일 폴링은 하지 않는다.
- **Kaggle이면**: `make_lora_run.py`의 `kaggle` 모드로 실행 사본을 만들고(두 시드를 한 노트북에서 차례로), 비공개 커널 폴더(`"is_private": true`, 입력 = 대회 데이터, `blkbeansoymilk/ntl-lora-weights-v9-fullpool`, `qwen-lm/qwen-3/Transformers/4b-base/1`, T4)를 expq `kaggle_kernel`(timeout_h 9, `download_dir`는 빈 새 폴더)로 낸다. PROTOCOL "S3의 큐 반영 확인 — expq" 1~4번을 한다.
- 모르는 Colab 세션(`pgv4-*`)은 절대 건드리지 않는다. 3시간 넘게 자리가 안 나면 S2에게 알린다.
- 학습 점검 T1~T6(설계 3.6절)을 로그로 확인한다. 어긋나면 멈추고 S2에 알린다.

### 3단계: 평가
- 산출물이 서버에 오면 `run_h4.sh`를 expq `cpu`(est_mem_gb 1.5, est_cores 1)로 돌려 `logs/h4_eval.log`, `logs/sim_h4.log`에 남긴다. Colab(또는 Kaggle) 로그는 `logs/`에 복사한다.
- `result.md`에 숫자를 로그에서 그대로 옮긴다(판정은 쓰지 않음. S2가 함).

### 4단계: 채택 뒤 (S2가 따로 알릴 때만)
- 설계 6장(후보 노트북 `name_that_llm_v12_H4_kernel.ipynb`, 데이터셋 폴더, 커널 폴더, 로컬 점검). **데이터셋 업로드, 커널 push·실행, 대회 제출은 하지 않는다.**

## 실행 큐 규칙 (요약, 자세한 것은 PROTOCOL)
- **CPU 작업, Kaggle 커널, 1GB 넘는 작업은 expq**(`.venv/bin/python tools/exp_queue/expq.py submit --file <json>`, 형식은 `tools/exp_queue/README.md`, `requester_dispatch`에 네 dispatch id). 작업 id를 기록하고 PROTOCOL "S3의 큐 반영 확인 — expq" 1~4번을 한다.
- **Colab은 S4 `ctx_ea59e09f0ee3`** + requests.md 기록.
- Kaggle 대회 제출은 하지 않는다.

## 파일 규칙
- 내 파일: `analysis_v12/H4_lora_seed_avg/` 아래(`design.md`·`spec_S3.md`는 S2 것이니 고치지 않음), `name_that_llm_v12_H4.ipynb`, 산출물 `out/v12/H4/`.
- `out/v9/`, `out/v10/`, `out/v11/`, `out/v12/H1/`, 다른 가설 폴더의 파일은 **읽기만** 한다. 기존 파일 삭제·덮어쓰기가 필요하면 S2에게 `ask`.
- 커밋: 자기 파일만 `git add <경로들>` 뒤 `git commit -m ... -- <경로들>`, 한국어 메시지, 끝에 `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`. 푸시 직전 `git pull --ff-only --rebase=false`(실패하면 `git pull --rebase`). `out/`은 커밋하지 않는다.
- 하위 에이전트(Agent 도구)를 쓰지 않는다. 다른 세션의 파일을 건드리지 않는다.

## 보고 (S2에게)
- 질문은 `ask`, 막히면 `send --type escalation`.
- 끝나면 `worker_done`(--outcome succeeded, 학습이 끝나지 못하면 failed): 한국어로 짧게. 판정 입력 표(C1 Δ·구간·P·fold 부호, C2 Δ̄·최솟값, C3 평균 이득), 잡음 보고 표(시드별 LoRA 단독·게이트 뒤 BA, 범위, 표준편차, 1순위 불일치), 학습 점검 T1~T6, 로그 경로. 숫자는 로그에서 그대로 옮기고 추측에는 "(추정)"을 붙인다.
