# S3 "v14 실험 H32" 스펙: train 지문 문장 섞기·자르기 증강으로 DeBERTa Stage 2 — P0 fold 0 두 시드 (Kaggle T4 × 2)

너는 S3 "v14 실험 H32"다. 상위는 S2 "실험 설계 v14-H32"(dispatch **ctx_2e7905fe580d**, 너를 띄운 세션)다. 네 coordinator가 S2다: 질문은 `ask`, 막히면 `send --type escalation`, 끝나면 `worker_done`(preamble의 명령 그대로). 중간 보고는 필요 없다. 단, 아래 "S2에 알림" 표시가 있는 곳은 `send --type status`로 짧게 알린다.

## 먼저 읽을 것 (처음부터 끝까지)
1. **설계: `analysis_v14/H32_sent_aug/design.md`** — 이 설계대로 한다. 설계와 다르게 해야 하면 먼저 S2에게 `ask`로 묻는다. P0 판단(5장)과 판정(7장)은 S2가 한다. 너는 숫자를 로그에서 그대로 옮긴다.
2. `out/orchestration/PROTOCOL.md` — 저장소 규칙·보고 규칙·승인 규칙·**expq 요청 절과 'S3의 큐 반영 확인' 절**을 그대로 따른다. 기준 수치는 v10이 아니라 **v11**이다. 파일 위치는 v14다: `analysis_v14/H32_sent_aug/`, 노트북이 필요하면 `name_that_llm_v14_H32.ipynb`, 실험 기록 이름 "실험 14-H32".
3. `out/orchestration/spec_v14.md` (v14 규칙).
4. `tools/exp_queue/README.md` (expq 요청 형식).
5. ORCA = `/home/ubuntu/.orca/cli/bin/orca`. `ORCA skills get orchestration`을 읽어라.

## 기준 (v11)
- 게이트 뒤 OOF BA 0.6420(로컬) / 0.6427(커널), 게이트 뒤 + Sinkhorn(SK) 0.6446(로컬), Public LB 0.610.
- V11 = n-gram v8 + LoRA v9(`analysis_v10/oof_v10.npz`) + DeBERTa H4(`out/v11/H4/ntl_deb_v11h4_oof.npz`, md5 `0a60a248727c24690b0f29f8a5097108`), 블렌드 0.6/0.2/0.2, 회사 게이트, Sinkhorn(ρ 0.35), test 후처리 G2.
- 재현 코드: `analysis_v11/H4_deb_stage1_ep2/h4_eval.py`, `analysis_v11/H6_gamma_nc/`, `analysis_v11/H1_assign/sim.py`. 다른 가설 파일은 import·복사만 한다(고치지 않는다).
- V11 DeBERTa fold 0 단독 BA 0.6019 (fold = `analysis_v4/oof_v4.npz`).

## 복사·import해 쓸 원본 (읽기만)
- 학습 셀: `name_that_llm_v11_H4.ipynb` (설정 `import gc, glob, json`, 데이터 `COMP = locate_competition_dir()`, fold `cv_folds = list(`, LoRA 함수 `import torch\nfrom torch import nn`, DeBERTa 함수 `# v11-H4: 파일 이름을`). `deb_train_stage`(인자 `seed_offset` 있음), `deb_predict`, `build_deberta`, `make_batches`를 그대로 쓴다.
- 셀 exec 틀: `analysis_v14/H30_tta/h30_gpu.py`의 `load_cells`·`run_cells`·`FOLD_CELL`(oof_v4 fold 강제, 풀 읽기 끔, matplotlib 끔). **Kaggle T4는 노트북 "auto"가 fp16을 고르므로 amp 치환은 필요 없다**(로그에 "연산 정밀도 torch.float16"을 확인).
- Kaggle 커널 생성기 틀: `analysis_v14/H27_pool_iw/make_kernel_H27.py` (비공개, T4 2대, 인터넷 없음, 단계별 하위 프로세스, GPU마다 하나).
- P0 평가 틀: `analysis_v14/H30_tta/h30_p0_eval.py` (하이브리드 B2, 고침/망침 B3, 쌍 AUC B7, R4, selftest T5). `analysis_v12/H1_blend_w/h1lib.py`는 import만.
- 4쌍 쌍 안 정확도 정의: `analysis_v14/H14_pair_supcon/p0_eval.py`.
- 본 단계 평가 틀(승인 뒤에만): `analysis_v12/H5_pair_rank/h5_eval.py`, `sim_h5.py`, `run_eval.sh`.

## 할 일

### 1단계 (서버 CPU, GPU 쓰기 전)
1. `h32_aug.py`: 설계 2장 규칙 그대로 증강 파일 `out/v14/H32/aug/h32_aug.parquet` + `manifest.json`을 만들고, 3.4절 점검 A1~A7을 로그(`logs/h32_aug.log`)에 낸다. A2 개수가 설계 2.3절과 다르면 멈추고 S2에 알린다. **대회 지문 원문을 로그·문서에 옮기지 않는다**(무작위 5행 눈 점검은 화면으로만 하고 result.md에 "봤음"만).
2. `h32_gpu.py`: 노트북 셀 exec + 군 하나를 학습·예측하는 스크립트. 인자: 모드(`p0`/`main`), 군 이름(C0·H32·C0r·H32sh), 시드(42/1042), fold 목록. 설계 3.1·3.2절 그대로(시드 규칙: seed_offset 0/1000, 학습 직전 `torch.manual_seed`·`torch.cuda.manual_seed_all`·`np.random.seed`를 42 또는 1042로). 증강 행은 fold k 학습 행의 변형만 붙이고 `src_row` 누수를 assert(A4). 4장 기제 지표 ③(순서 민감도)을 위해 fold 0 검증 지문의 섞은 판(rng `[3232, i]`, 2장 shuf 규칙, 섞을 수 없는 행은 원본 그대로)도 함께 예측해 저장한다.
3. `make_kernel_H32.py` → `kernel_smoke/`, `kernel_p0/` (id 예 `blkbeansoymilk/ntl-v14h32-p0`, `"is_private": true`, `machine_shape` NvidiaTeslaT4, 인터넷 없음, docker는 H27과 같게). GPU 0: C0_42 → H32_42 → C0r_42, GPU 1: C0_1042 → H32_1042 → H32sh_42(설계 3.3절). 커널 안 멈춤: 시작 + 2.75시간.
4. `smoke_cpu.py`: 작은 DeBERTa(`out/v11/H4/smoke/tiny_base`, CPU, fp32)로 h32_gpu.py 경로를 몇 스텝 돌려 군·시드·fold·누수 assert·저장 형식을 확인한다.
5. `p0_eval.py` + `run_h32_p0.sh`: 설계 4장 지표, 5장 P0-1~3 입력 줄, 5.1절 R1·R3·R4·R5. selftest(R5: H32 = C0로 넣으면 Δ 정확히 0)를 먼저 돌린다. 결과 JSON `out/v14/H32/p0_eval.json`, 로그 `logs/p0_eval.log`. 판정 입력 줄은 R4 점검 앞에 출력한다.
6. Kaggle 비공개 입력 데이터셋 `blkbeansoymilk/ntl-v14h32-in`(Stage 1b 가중치 `out/v11/H4/ntl_deb_v11h4_stage1.pt` 0.87GB, `h32_aug.parquet`, `manifest.json`, `oof_v4.npz`의 fold 배열, 스크립트)을 만든다. **업로드는 expq `cpu` 작업**으로 낸다(1GB 가까운 작업). 원본 파일은 복사하거나 링크만 하고 지우거나 덮어쓰지 않는다.
7. 1단계 코드 파일을 커밋·푸시한다(코드만, `out/` 제외).

### 2단계 (Kaggle GPU P0 — S1 승인됨, ≤ 3시간)
1. 먼저 smoke 커널(군마다 20스텝 정도, 몇 분)을 expq `kaggle_kernel`로 내서 경로·데이터셋·메모리·fp16·두 GPU 동시 실행을 확인한다. 시간 추정을 로그에 낸다. **예상 P0 합계가 2.75시간을 넘으면 본 커널을 내지 말고 S2에 ask.**
2. P0 커널을 expq `kaggle_kernel`로 낸다(`timeout_h` 8 — Kaggle GPU 대기가 몇 시간 걸릴 수 있음). 요청 JSON의 `requester_dispatch`에는 **네 자기 dispatch id**를 넣는다.
3. PROTOCOL 'S3의 큐 반영 확인'대로 직접 확인한다: submit 종료 코드·작업 id, 1분 안에 `out/orchestration/cpu_queue.md` 줄(요청자 id·종류·커널 이름), running이면 커널 상태, done이면 산출물 시각·끝 표시·Traceback 없음. 기다릴 때는 백그라운드 `until ... sleep 60` 명령을 쓴다(orca 메일 폴링 금지).
4. 처음 로그에서 R2(설계 5.1절: 행·스텝·warmup·lr·배치 seed·시작 md5·float16·fold·증강 md5)를 확인한다. 어긋나면 S2에 알린다.
5. GPU 메모리가 모자라면(OOM) gradient checkpointing만 확인한다(이미 켬). 다른 설정(배치·max_len·lr)은 바꾸지 않는다. 바꿔야 하면 S2에 ask.
6. 산출물을 `out/v14/H32/p0/`로 받는다: `h32_fold0_logits.npz`(ids, y, 군마다 [540 × 18] fp32 로짓 + 섞은 검증판 로짓), 군별 곡선 csv, 학습 로그, 시간. 5GB가 넘을 일은 없지만 받기 전에 `df -h`를 본다.
7. 서버에서 `run_h32_p0.sh`로 평가한다(`.venv/bin/python`).

### 3단계 (보고)
- `analysis_v14/H32_sent_aug/result.md`에 P0 숫자(로그에서 그대로), R1~R5, 시간, Kaggle 커널 이름·버전, GPU 시간을 적고, **삭제 후보와 크기**(서버 `out/v14/H32/`, Kaggle 데이터셋 `ntl-v14h32-in`)를 적는다. 기존 파일은 지우지 않는다.
- 커밋·푸시(자기 파일만: `git add <경로들>` 뒤 `git commit -F <메시지 파일> -- <경로들>`, 푸시 전 `git pull --ff-only --rebase=false`). `git add -A`·`.`·stash·reset 금지. 커밋 메시지 한국어, 끝에 `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- S2에 `worker_done`(--outcome succeeded, 학습·평가가 끝났으면 P0 결과와 무관하게)으로 보고한다. 본문: P0-1~3 숫자(시드별·평균), 고침/망침, R1, 4쌍 쌍 안 정확도 Δ, 기제 지표 요약, GPU 시간, result.md 경로. 학습이 끝나지 못하면 `--outcome failed`.
- **본 단계(5 fold)는 S2가 S1 승인을 받아 따로 보낼 때만** 한다. 그때는 설계 6장대로 `kernel_main/`, `h32_eval.py`, `sim_h32.py`, `run_h32.sh`를 만든다.

## 실행 큐 규칙 (PROTOCOL 요약)
- CPU 작업(> 6GB 또는 4코어는 혼자 돔), Kaggle 커널, 1GB 넘는 작업은 **expq**: `.venv/bin/python tools/exp_queue/expq.py submit --file <json>`. 필수 `title`, `requester_name`("v14 실험 H32"), `requester_dispatch`(**네 dispatch id**), `kind`. cpu는 `cmd`, `log`, `est_mem_gb`, `est_cores`, `outputs`, `done_marker`, `fail_marker`, `timeout_h`. 스크립트는 `set -e`와 끝 표시 줄을 넣는다. 같은 로그 경로를 두 작업이 함께 쓰지 않는다.
- `kaggle_kernel`은 `kernel-metadata.json`에 `"is_private": true`, `download_dir`는 없거나 빈 폴더.
- 가벼운 CPU 작업(증강 만들기, selftest, P0 평가: 수 분·1~2GB)은 직접 돌려도 된다. 무거우면 expq.
- **Colab은 쓰지 않는다**(이 실험은 Kaggle). Colab이 꼭 필요해지면 S2에 ask(Colab 요청은 S4 `ctx_ea59e09f0ee3` + `out/orchestration/requests.md` 기록, 본문에 네 dispatch id).
- 대회 제출은 하지 않는다. GPU 추가 사용·제출은 S1이 정한다.

## 금지
- 다른 가설 세션의 파일 수정, 기존 파일 삭제·덮어쓰기(`out/v11/H4/` 등). 하위 에이전트(Agent 도구) 사용. train 지문을 외부 API로 보내기.
