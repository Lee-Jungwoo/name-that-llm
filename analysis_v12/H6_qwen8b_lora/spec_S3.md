# S3 "v12 실험 H6" 스펙: Qwen3-8B-Base LoRA 네 번째 분기 (Kaggle GPU 커널 두 개 + CPU 평가)

너는 S3 "v12 실험 H6"이다. 상위는 S2 "실험 설계 v12-H6"(dispatch **ctx_53d1f5fbc537**)이다. 네 dispatch id는 시작 안내(preamble)에 있다. 모든 요청 본문(expq는 `requester_dispatch`, S4는 본문 '요청자' 줄)에 **네 dispatch id**를 넣어라.

## 먼저 읽을 것 (처음부터 끝까지)
1. `out/orchestration/PROTOCOL.md` — 그대로 따른다. 특히 "expq 요청", "S4 실행 요청 형식", "S4 메시지 유실 대비", "**S3의 큐 반영 확인**", "저장소 규칙", "보고 규칙". 단, 기준 수치는 v10이 아니라 **v11**이다(아래).
2. `out/orchestration/spec_v12.md` (v12 규칙).
3. **설계: `analysis_v12/H6_qwen8b_lora/design.md`** — 이 설계대로 한다. 설계와 다르게 해야 하면 먼저 S2에게 `ask`로 묻는다. 판정(6장)은 S2가 한다.
4. 참고 코드 (**import·복사만**, 고치지 않음):
   - 학습: `name_that_llm_v12_H4.ipynb`, `analysis_v12/H4_lora_seed_avg/` (`make_v12_H4.py`, `kernel_train/`, `cpu_check.py`, `cpu_check.sh`), `name_that_llm_v9.ipynb`, `analysis_v9/` (`make_v9.py`, `colab/make_lora_run.py`, `kernel_train/`, `logs/`).
   - 평가: `analysis_v12/H1_blend_w/h1lib.py`(`Blend` import), `analysis_v12/H5_pair_rank/h5_eval.py`(SK·bootstrap·pair_stats 구성), `analysis_v12/H3_gbdt_meta/sim_h3.py`(G2 test 경로), `analysis_v12/pair_table/pair_v10_v11.py`(pair_stats, import하면 실행되므로 복사), `analysis_v11/H4_deb_stage1_ep2/h4_eval.py`.
5. ORCA = `/home/ubuntu/.orca/cli/bin/orca`. `ORCA skills get orchestration`을 읽어라.

## 기준 (v11)
- 게이트 뒤 OOF BA 0.6420(로컬) / 0.6427(커널), 게이트 뒤 + Sinkhorn(SK) 0.6446(로컬), Public LB 0.610. 커널 `blkbeansoymilk/name-that-llm-v11` v1, 노트북 `name_that_llm_v11.ipynb`.
- V11 = n-gram v8 + LoRA v9(`analysis_v10/oof_v10.npz` `lora_logits`) + DeBERTa H4(`out/v11/H4/ntl_deb_v11h4_oof.npz`), 블렌드 0.6/0.2/0.2, 회사 게이트, Sinkhorn, test 후처리 G2.

## 할 일

### 1단계: CPU 준비 (지금 바로. GPU 승인 전에 끝낸다)
1. `analysis_v12/H6_qwen8b_lora/make_v12_H6.py`: `name_that_llm_v12_H4.ipynb`(또는 v9, 읽기만, 시작 md5 기록) → **`name_that_llm_v12_H6.ipynb`**(저장소 루트). 설계 5장의 1~5 변경만 넣는다. 끝에 원본과의 코드 셀 줄 단위 diff를 출력한다. 머리말·설명은 존댓말로 짧게.
   - 메모리 탐침과 고르는 규칙: 설계 3.3절 그대로(후보 P1/P2/P3, 가장 긴 지문 배치 3번 + 갱신 20번, 최대 메모리 ≤ 14.0GiB 중 가장 빠른 것, 동률 5% 안이면 P1 → P2 → P3, 예상 Stage 1 > 10.0시간이거나 셋 다 안 되면 Stage 1을 시작하지 않고 실패 표시). 탐침 뒤 LoRA·헤드·옵티마이저는 처음 상태로 되돌린다. 결과를 `probe.json`으로 저장한다.
   - gradient checkpointing(P3): `trunk.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})`. LoRA 기울기가 실제로 흐르는지(LoRA B의 grad norm > 0) 첫 갱신에서 출력한다.
   - 예산(`stage1_budget_h` 10.5)에 닿으면: 체크포인트만 출력에 남기고 Stage 1 가중치 파일은 쓰지 않으며 "STAGE1 미완료"를 출력한다(설계 3.5절).
   - K2용: `lora_fold_subset`(예 `[0,1,2]`, `[3,4,"full"]`)으로 일부 fold만 학습, fold마다 가중치와 OOF 조각(`ntl_lora_v12h6_8b_oof_fold{k}.npz`: 그 fold 행의 로짓, ids, fold) 저장, 합치기 단계에서 OOF [2,699 × 18] npz(v9와 같은 키)를 만든다.
2. Kaggle 커널 폴더 두 개(설계 3.5절):
   - `analysis_v12/H6_qwen8b_lora/kernel_stage1/`: id `blkbeansoymilk/ntl-v12h6-8b-stage1`, `"is_private": true`, `enable_gpu` true, `enable_internet` false, `machine_shape` `NvidiaTeslaT4`, 입력 = 대회 `name-that-llm`, 데이터셋 `blkbeansoymilk/ntl-open-pool-20261118`, 모델 `qwen-lm/qwen-3/Transformers/8b-base/1`. docker_image는 `analysis_v12/H4_lora_seed_avg/kernel_train/kernel-metadata.json`과 같게.
   - `analysis_v12/H6_qwen8b_lora/kernel_stage2/`: id `blkbeansoymilk/ntl-v12h6-8b-stage2`, 입력 = 대회, 모델 8b-base, `kernel_sources` = `blkbeansoymilk/ntl-v12h6-8b-stage1`. 두 프로세스(GPU0: fold 0,1,2 / GPU1: fold 3,4,full, `CUDA_VISIBLE_DEVICES`로 나눔, 모델 읽기가 겹치지 않게 두 번째는 몇 분 늦게 시작) → 합치기. `torch.cuda.device_count() < 2`이면 순차. 각 프로세스 로그를 출력 폴더에 따로 남긴다. 탐침이 고른 설정(K1 `probe.json`)을 읽어 그대로 쓴다.
   - 실행 사본은 `make_lora_run.py`의 `kaggle` 모드 방식(H4 `kernel_train` 참고)으로 만든다. 출력은 `/kaggle/working`. 끝 표시 줄(예 `== H6 STAGE1 DONE ==`, `== H6 STAGE2 DONE ==`)과 실패 표시 줄을 넣는다.
3. CPU 점검 `cpu_check.py` + `cpu_check.sh`(설계 5장 네 항목): 작은 가짜 Qwen3(`out/v12/H4/cpu_check/tiny_qwen3`을 `out/v12/H6/cpu_check/`로 복사해 씀. hidden 4096 assert는 CPU 점검에서만 끔)와 실제 고정판 풀로 돈다. expq `cpu`로 낸다(메모리·시간을 먼저 재고 넉넉히 잡는다).
4. 평가 코드 `h6_eval.py`(설계 4.1·4.2·4.3절, 7장 보고 항목), `sim_h6.py`(sim_h3.py 복사, 군만 V11·H6·D4B), `run_h6.sh`(`selftest` 인자). 판정 입력 줄을 따로 출력한다: C1(Δ_SK·구간·P·fold 부호 수, N_L 값과 출처), C2(Δ_SK(H6 − D4B)), C3(Δ̄), C4(최솟값), C5(목표 쌍 4개 각각 V11 → H6 SK 상호 오답, 줄어든 쌍 수).
5. **selftest**(설계 R1~R5, 8B 자리에 v9 4B 로짓을 넣은 가짜 입력)를 expq `cpu`로 돌려 `logs/h6_selftest.log`에 남긴다.
6. 1단계가 끝나면 S2에게 `send --to dispatch:ctx_53d1f5fbc537 --type status`로 짧게 알린다(CPU 점검·selftest 로그 끝, D4B 숫자, 커널 폴더 경로). 그다음 S2의 GPU 알림을 기다린다(턴을 끝낸다).

### 2단계: GPU 실행 — **S1 승인됨 (2026-11-30, 설계 3.7절 조건)**
- S1이 승인했다. 1단계(selftest 포함)가 끝나고 **v12-H4 Kaggle 커널이 끝난 뒤**(`out/orchestration/cpu_queue.md`의 `v12_h4_kaggle_train` 줄이 done/failed) K1을 낸다. Kaggle GPU는 v12-H4가 18:40쯤까지 쓴다.
- S1 조건(설계 3.7절): Stage 1 체크포인트 **1시간마다**(`stage1_ckpt_min` 60) 출력에 저장. K1은 Stage 1 스텝의 10%마다 train fold 0(540행)으로 검증 손실·BA를 재서 로그에 남긴다(10점). **K1이 끝나면 K2를 내기 전에** 그 10점을 S2에게 status로 보내고 **S2의 "K2 진행" 답을 기다린다**(S2가 S1에 한 줄 알린 뒤 답함).
- K1: expq `kaggle_kernel`(`kernel_dir` = `analysis_v12/H6_qwen8b_lora/kernel_stage1`, `download_dir` = 빈 새 폴더 `out/v12/H6/stage1/`, `timeout_h` **12**, `done_marker` = K1 끝 표시 줄). PROTOCOL "S3의 큐 반영 확인 — expq" 1~4번을 한다.
  - K1 로그에서 탐침 결과(T9)를 보면 바로 S2에게 status로 알린다(고른 설정, s/스텝, 예상 Stage 1 시간, 그것으로 다시 계산한 K2 예상 시간).
  - "STAGE1 미완료"면 K1 출력을 `kernel_sources`로 받는 이어 하기 커널 K1b(id `blkbeansoymilk/ntl-v12h6-8b-stage1b`)를 S2에게 알리고 낸다.
  - 탐침 멈춤(설계 3.3절)이면 멈추고 S2에게 escalation.
- K2: K1(또는 K1b)이 끝나고 Stage 1 가중치를 직접 확인한 뒤 낸다(`download_dir` = `out/v12/H6/stage2/`, `timeout_h` **8**). K2의 `kernel_sources`가 K1b면 metadata를 그에 맞게 바꾼다.
- Kaggle에서 3시간 넘게 QUEUED이면 다시 push하지 말고 S2에게 `ask`한다.
- 학습 점검 T1~T9(설계 4.4절)를 로그로 확인한다. 어긋나면 멈추고 S2에 알린다.
- **Colab(S4)은 S2가 따로 알릴 때만** 쓴다. 그때는 **S4 `ctx_ea59e09f0ee3`**에 PROTOCOL "S4 실행 요청 형식"(종류: colab)으로 `send --to dispatch:ctx_ea59e09f0ee3 --type dispatch`로 요청하고, **`out/orchestration/requests.md`에 한 줄** 적고, PROTOCOL "S3의 큐 반영 확인 — S4" 절을 그대로 한다. 모르는 Colab 세션(`pgv4-*`)은 절대 건드리지 않는다.

### 3단계: 평가
- 산출물이 서버에 오면 `run_h6.sh`를 expq `cpu`로 돌려 `logs/h6_eval.log`, `logs/sim_h6.log`에 남긴다. Kaggle 로그는 `logs/`에 복사한다.
- N_L: v12-H4 평가 로그(`analysis_v12/H4_lora_seed_avg/logs/h4_eval.log`)가 있으면 설계 4.2절 식으로 계산하고, 없으면 0.004로 둔다. 어느 쪽인지 판정 입력 줄에 적는다.
- `result.md`에 숫자를 로그에서 그대로 옮긴다(판정은 쓰지 않음. S2가 함).

### 4단계: 채택 뒤 (S2가 따로 알릴 때만)
- 설계 8장(데이터셋 폴더, 후보 노트북 `name_that_llm_v12_H6_kernel.ipynb`, 커널 폴더 `analysis_v12/H6_qwen8b_lora/kernel/`, 로컬 점검). **데이터셋 업로드, 커널 push·실행, 대회 제출은 하지 않는다.**

## 실행 큐 규칙 (요약, 자세한 것은 PROTOCOL)
- **CPU 작업, Kaggle 커널, 1GB 넘는 작업은 expq**(`.venv/bin/python tools/exp_queue/expq.py submit --file <json>`, 형식은 `tools/exp_queue/README.md`, `requester_dispatch`에 네 dispatch id). 작업 id를 기록하고 PROTOCOL "S3의 큐 반영 확인 — expq" 1~4번을 한다. 기다릴 때는 백그라운드 명령을 쓰고 orca 메일 폴링은 하지 않는다.
- **Colab은 S4 `ctx_ea59e09f0ee3`** + requests.md 기록 (S2가 알릴 때만).
- Kaggle 대회 제출은 하지 않는다.

## 파일 규칙
- 내 파일: `analysis_v12/H6_qwen8b_lora/` 아래(`design.md`·`spec_S3.md`는 S2 것이니 고치지 않음), `name_that_llm_v12_H6.ipynb`, 산출물 `out/v12/H6/`.
- `out/v9/`, `out/v10/`, `out/v11/`, `out/v12/H1/`~`H5/`, 다른 가설 폴더의 파일은 **읽기만** 한다. 기존 파일 삭제·덮어쓰기가 필요하면 S2에게 `ask`.
- 커밋: 자기 파일만 `git add <경로들>` 뒤 `git commit -m ... -- <경로들>`, 한국어 메시지, 끝에 `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`. 푸시 직전 `git pull --ff-only --rebase=false`(실패하면 `git pull --rebase`). `out/`은 커밋하지 않는다. `git add -A`·`git add .`·`git stash`·`git reset` 금지.
- 하위 에이전트(Agent 도구)를 쓰지 않는다. 다른 세션의 파일을 건드리지 않는다.

## 보고 (S2에게)
- 질문은 `ask`, 막히면 `send --type escalation`.
- 끝나면 `worker_done`(--outcome succeeded, 학습이 끝나지 못하면 failed): 한국어로 짧게. 판정 입력 표(C1~C5), 요약 표(V11/H6/D4B 단독·M1·M2·SK), 8B 단독 vs v4·v9, 오차 겹침(설계 7장), 학습 점검 T1~T9, 탐침 표, 커널 시간, 로그 경로. 숫자는 로그에서 그대로 옮기고 추측에는 "(추정)"을 붙인다.
