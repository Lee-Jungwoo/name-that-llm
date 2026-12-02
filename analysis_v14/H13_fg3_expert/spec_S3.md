# S3 "v14 실험 H13 (WSL)" 스펙: fable-5 · glm-5.3 · glm-5.3-flash 3라벨 Qwen3-4B LoRA 전문가 + 세 라벨 질량 보존 재분배 (이 PC GPU P0 → H13s → 평가)

너는 S3 "v14 실험 H13 (WSL)"이다. 상위는 S2 "실험 설계 v14-H13 (WSL)"(너를 띄운 세션, task task_eec4b24df7cc)이다. 네 coordinator가 S2다: 질문은 `ask`, 막히면 `send --type escalation`, 끝나면 `worker_done`(preamble의 명령 그대로).

## 이 PC 경로 치환 (아래 문서들의 서버 경로 대신. 이것이 우선한다)
- 저장소: `/home/linux/jw/name-that-llm` (main). 서버 경로 `/home/ubuntu/develop/jungwoo/cau/26_2/name-that-llm`는 쓰지 않는다.
- ORCA: `/home/linux/.orca/cli/bin/orca` (서버 `/home/ubuntu/.orca/...` 대신). worker-start에는 `--environment local`을 붙인다.
- 가상 환경: `/home/linux/jw/venv-ntl` (Python 3.12.16, torch 2.15.0+cu132, transformers 5.24.1, sklearn 1.9.1, numpy 2.5.5, pandas 3.1.1 설치됨). peft·accelerate·bitsandbytes 등이 필요하면 `uv pip install --python /home/linux/jw/venv-ntl/bin/python <패키지>`로 설치한다(설치한 버전을 design.md에 적는다).
- GPU: RTX 3060 12GB(빈 메모리 약 10.8GiB), bf16 됨. 한 번에 GPU 작업 하나, S3가 `nohup`으로 돌린다. expq·S4·Colab·Kaggle은 쓰지 않는다.
- "S1에 ask"는 모두 W팀장에게 `ask`로 한다. 판정은 W팀장에게 `worker_done`.
- Hugging Face 라이선스 동의·로그인이 필요하면 W팀장에게 ask(사용자 조치가 필요하다고 명시). HF 토큰이 이 PC에 있는지는 `/home/linux/jw/venv-ntl/bin/python -c "from huggingface_hub import whoami; print(whoami())"`로 먼저 확인해 본다.
- git: 커밋 전 `git pull --ff-only --rebase=false`, 자기 파일만 `git add <경로>` + `git commit -m ... -- <경로>`, 그다음 push. `git add -A`·stash·reset·force push 금지. 커밋 메시지 한국어, 끝에 `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- `out/`·`data/`는 git 제외. OOF·로짓은 `out/v14/H13/`에 두면 서버가 rsync로 가져간다. 더 필요한 서버 파일은 경로를 적어 W팀장에게 ask.
- 학습 데이터 생성에 외부 API를 쓰지 않는다. train.csv 내용을 외부로 보내지 않는다.

S3에 대한 덧붙임:
- 위 줄의 "W팀장에게 ask"는 S3인 너에게는 **S2(네 coordinator)에게 ask**로 읽는다. S2가 W팀장에게 올린다.
- 백본은 S2가 받아 두었다: `/home/linux/jw/models/Qwen3-4B-Base/`(revision 906bfd4b, Apache 2.0). HF 로그인·추가 패키지 설치는 필요 없다(LoRA는 v9 자체 구현, 4-bit 안 씀).
- git 사용자 설정이 없다. 설정을 바꾸지 말고 커밋마다 저장소 기존 작성자를 넘긴다: `git -c user.name=lee-jungwoo -c user.email=dlwjddn0225@gmail.com commit -F <메시지 파일> -- <경로들>`.

## 먼저 읽을 것 (처음부터 끝까지)
1. **설계: `analysis_v14/H13_fg3_expert/design.md`** — 이 설계대로 한다. 설계와 다르게 해야 하면 먼저 S2에게 `ask`로 묻는다. P0 판단(4.4절)과 판정(7장)은 S2가 한다.
2. `out/orchestration/PROTOCOL.md` — 저장소·보고·승인 규칙을 따른다. **expq·S4·Colab 절은 이 PC에서 쓰지 않는다**(GPU·CPU 작업 모두 이 PC에서 `nohup`). 기준은 v10이 아니라 **v11**. 파일 위치 `analysis_v14/H13_fg3_expert/`, 실험 기록 이름 "실험 14-H13".
3. `out/orchestration/spec_v14.md` (v14 규칙).
4. 복사해 쓸 원본 (읽기만, 고치지 않음):
   - 학습 코드: `name_that_llm_v12_H6.ipynb` 셀 18(`LoRALinear`, `add_lora`, `StyleClassifier`, `build_classifier`, `set_grad_ckpt`, `lora_b_grad_norm`, `batch_order_hash`, `tokenize_all`, `collate`, `train_stage`, `predict_logits`, `trainable_state`, `load_lora`, 탐침 `mem_probe`·`choose_probe_config`, 체크포인트·시간 예산) 과 셀 8(CFG). 이 PC 실행 예: `analysis_v14/H6_gemma_lora/train_h6.py`(같은 셀을 스크립트로 옮긴 것. Gemma 부분은 쓰지 않는다), `analysis_v14/H13_fg3_expert/s2_feas.py`(S2가 이 GPU에서 Qwen3-4B 18층 + LoRA + 3칸 머리를 돌린 코드).
   - 평가: `analysis_v14/H9_pair_expert/`의 `h9lib.py`, `p0_eval.py`, `h9_eval.py`, `sim_h9.py`, `run_h9.sh`(쌍 재분배 틀). `analysis_v12/H1_blend_w/h1lib.py`는 import만.
   - S2 기준 계산: `analysis_v14/H13_fg3_expert/s2_p0_ref.py`(`redistribute3`, `temp3`, 기준 숫자), 로그 `logs/s2_p0_ref.log`. 재분배·온도는 이 함수와 **같은 계산**이어야 한다(R4).
   - E1 학습 행: `out/v14/H13/data/e1_rows.parquet`(S2가 `build_e1.py`로 만듦, md5 `7dcd559cbff7cdcdbeda62e49e1b759d`). 다시 만들지 말고 읽기만 한다.
5. ORCA = `/home/linux/.orca/cli/bin/orca`. `ORCA skills get orchestration`을 읽어라.

## 기준 (v11)
- 게이트 뒤 OOF BA 0.6420(서버 로컬) / 0.6427(커널), 게이트 뒤 + Sinkhorn(SK) 0.6446, Public LB 0.610.
- V11 = n-gram v8 + LoRA v9(`analysis_v10/oof_v10.npz` `lora_logits`) + DeBERTa H4(`out/v11/H4/ntl_deb_v11h4_oof.npz`), 블렌드 0.6/0.2/0.2, 회사 게이트, Sinkhorn, test 후처리 G2.
- 이 PC는 BLAS 차이로 게이트 뒤 BA가 0.6431로 나온다(SK 0.6446은 같음). 판정 평가(7장)는 서버에서 한다(설계 6.3절).

## 이 PC에서 정해진 것 (S2 확인)
- fold: `analysis_v4/oof_v4.npz` `fold`로 만든다(ids·y = `analysis_v10/oof_v10.npz` assert). 로컬 StratifiedGroupKFold를 쓰지 않는다(T1).
- train: `data/name-that-llm/train.csv`. 로컬 test.csv는 3행뿐이다(형식 점검용으로만 예측).
- 탐침 S2 점검(`logs/s2_feas_each.log`): P1 3×3·P2 9×1(ckpt)·P4 3×3(ckpt) OOM, **P3 1×9 6.29GiB 1.588초/스텝**. 추론 8.2행/초(배치 16).
- GPU 상태: `/usr/lib/wsl/lib/nvidia-smi`.

## 할 일

### 1단계: CPU 준비 (지금 바로)
1. **`analysis_v14/H13_fg3_expert/train_h13.py`**: 원본 셀을 복사해 설계 1장 표·3.1·3.3절만 바꾼다.
   - 백본 `NTL_BASE_MODEL=/home/linux/jw/models/Qwen3-4B-Base`, 앞 18층, bf16 + sdpa, 메모리 상한 10.5GiB, T2 assert(qwen3 / 2560 / 36 / 18 / 72 / 학습 파라미터 5,987,843).
   - 머리 3칸(순서 claude-fable-5, glm-5.3, glm-5.3-flash). 초기화 전 `torch.manual_seed(seed)`.
   - E1: `e1_rows.parquet`(md5 확인, T3), 라벨 균형 행 가중치, unit 묶음 스텝(실효 9행, 3자 짝을 스텝 사이에 나누지 않음; 설계 3.1절), 1 epoch, lr 2e-4, 30분 체크포인트·이어 하기, 곡선 10점(train 세 라벨 449행).
   - 탐침 P1 3×3 끔 → P2 9×1 켬 → P3 1×9 끔 → P4 3×3 켬, 통과 = OOM 없음·최대 ≤ 10.0GiB, 5% 동률이면 순서. 시간 멈춤 = 예상 E1 > 3.0시간이면 E1을 시작하지 않고 `== H13 FAIL ==` + S2에 알림. `probe.json`.
   - E2: fold 0~4 + full(seed 42만), 2 epoch, lr 5e-5, 행 순서 seed + epoch. fold k 모델로 fold k 지문 540행 전부 예측. E1 z는 2,699행 전부.
   - 인자 `--seed 42 --work out/v14/H13/run --out out/v14/H13/ntl_fg3_v14h13_oof.npz` (P0) / `--seed 142 --work out/v14/H13/h13s --out out/v14/H13/h13s/ntl_fg3_v14h13s_oof.npz --no-full` (H13s).
   - 산출 npz 키: `z`, `z_e1`([2,699 × 3]), `labels3`, `ids`, `y`, `fold`, `test_z`, `test_ids`. `times.json`.
   - 점검 T1 ~ T8(설계 4.3절)을 로그에 한 줄씩 출력한다.
   - 끝 표시: `== H13 P0 DONE ==`(seed 42), `== H13S DONE ==`(seed 142), 실패 `== H13 FAIL ==`(예외를 잡아 출력 후 종료 코드 1).
   - 원본 셀과의 줄 단위 diff를 `logs/train_h13_diff.log`에 남긴다. 주석은 존댓말로 짧게.
2. **`smoke_cpu.py`**: 작은 무작위 Qwen3 모델(실제 config에서 층 4·은닉 64 등으로 줄여 `out/v14/H13/smoke/`에 저장, 토크나이저는 진짜)로 CPU에서: e1_rows 앞 300행(3자 짝 포함)으로 unit 묶음(나뉜 짝 0, 스텝 수), E1 몇 스텝 → 예산 0.001시간 끊기·이어 하기 같은 결과, E2 fold 2개, 산출 npz 키·모양·ids·fold, seed 142가 unit 순서 해시를 바꾸는지, 탐침 규칙(가짜 메모리 값으로 고르기와 시간 멈춤).
3. **평가 코드** (`analysis_v14/H13_fg3_expert/`): `h13lib.py`(H9 `h9lib.py` 복사 → `redistribute3`·`temp3`·A1·β 0.5), `p0_eval.py`(설계 4.4절 P0-1~3 '판정 입력' 줄과 함께 보고 항목, fold 0 값, 오답 겹침 표, R5), `h13_eval.py`, `sim_h13.py`, `run_h13.sh`(`selftest` 인자. 군 V11·H13·H13s·D4T·H13e1, 설계 6장). 파이썬 경로는 `PY` 환경 변수(기본 `/home/linux/jw/venv-ntl/bin/python`, 서버에서는 `.venv/bin/python`)로 받는다. 판정 숫자는 `out/v14/H13/h13_eval[_selftest].json`에도 쓴다. '판정 입력' 줄: C1(Δ_SK·구간·P·fold 부호 수), C2(Δ̄), C3(P 7개 최솟값과 시나리오별 값), C4, C5, C6, 기각 규칙 각각 참/거짓.
4. **selftest**(R1~R5, H13·H13s 자리에 v9 4B 세 칸 로짓)를 CPU로 돌려 `logs/h13_selftest.log`에 남긴다(`nohup`, GPU 작업과 함께 돌아도 된다). 이 PC에서는 R1 M2·R3이 어긋나는 것이 알려져 있다(표시만 하고 진행).
5. 1·2(train_h13.py, smoke 통과)가 끝나면 바로 2단계 P0를 낸다. 3·4는 P0가 도는 동안 해도 된다.

### 2단계: P0 (이 PC GPU, **S1 승인: P0 최대 4시간**, S2 점검이 약 0.3시간을 이미 씀)
- `nohup /home/linux/jw/venv-ntl/bin/python analysis_v14/H13_fg3_expert/train_h13.py --seed 42 ... > out/v14/H13/run/p0.log 2>&1 &`. 시작 전에 nvidia-smi로 GPU가 비었는지 본다.
- 기다릴 때는 백그라운드 명령(예: `until grep -q '== H13 P0 DONE ==\|== H13 FAIL ==' out/v14/H13/run/p0.log; do sleep 60; done`)을 쓰고, orca 메일을 폴링하지 않는다. 도는 동안 `ps`, 로그 크기, nvidia-smi로 진짜 도는지 본다.
- 끝나면 직접 확인(산출물 시각, 끝 표시, Traceback 없음, T1~T8)하고 `p0_eval.py`를 돌려 `logs/p0_eval.log`에 남긴다.
- **P0 결과는 S2에게 `ask`로 올리고 답을 기다린다(턴을 끝낸다)**: P0-1~3 값과 기준, 함께 보고 항목, 탐침 표, E1 곡선 10점, 실측 s/스텝으로 다시 계산한 H13s 예상 GPU 시간.
- P0 거짓이면 S2가 기각으로 판정한다. 그때는 S2 답을 받고 3단계 없이 `result.md`(P0 부분)만 쓰고 커밋한 뒤 `worker_done`한다.

### 3단계: H13s (S2가 "H13s 진행"이라고 답할 때만)
- seed 142로 처음부터(`--no-full`). 학습 점검 T1~T8을 로그로 확인한다. 어긋나면 멈추고 S2에 알린다.

### 4단계: 평가 (이 PC는 참고값)
- `bash analysis_v14/H13_fg3_expert/run_h13.sh`를 이 PC에서 돌려 `logs/h13_eval_wsl.log`, `logs/sim_h13_wsl.log`에 남긴다(참고값, 재현 점검 어긋남 표시 그대로).
- 서버 판정용: 스크립트·`run_h13.sh`를 커밋·푸시하고, OOF 두 파일 경로·md5와 서버 실행 명령을 worker_done에 적는다. S2가 W팀장에게 서버 실행을 요청한다.
- `result.md`에 숫자를 로그에서 그대로 옮긴다(판정은 쓰지 않음. S2가 함).
- 자기 파일을 커밋·푸시한다(design.md·spec_S3.md·s2_*·build_e1.py·`logs/s2_*`·`logs/build_e1.log`는 S2 것이니 고치지 않음).

### 5단계: 채택 뒤 (S2가 따로 알릴 때만)
- 설계 9장. **데이터셋 업로드, 커널 push·실행, 대회 제출은 하지 않는다.**

## 파일 규칙
- 내 파일: `analysis_v14/H13_fg3_expert/` 아래(S2 파일 제외), 산출물 `out/v14/H13/`(`data/`는 S2 것, 읽기만).
- `/home/linux/jw/models/Qwen3-4B-Base/`는 읽기만 하고 `out/` 아래로 옮기거나 복사하지 않는다(서버 rsync에 섞임).
- 다른 가설 폴더·`out/v9/`~`out/v14/`의 남의 파일은 **읽기만** 한다. 기존 파일 삭제·덮어쓰기가 필요하면 S2에게 `ask`.
- 하위 에이전트(Agent 도구)를 쓰지 않는다. 다른 세션의 파일을 건드리지 않는다. EXPERIMENTS.md는 S2가 쓴다.

## 보고 (S2에게)
- 질문·P0 결과는 `ask`, 막히면 `send --type escalation`.
- 끝나면 `worker_done`(--outcome succeeded, 학습이 끝나지 못하면 failed): 한국어로 짧게. 이 PC 참고 판정 입력 표, 요약 표(V11/H13/H13s/D4T 게이트 뒤·SK), 세 라벨 표, 학습 점검, 탐침, GPU 시간, OOF 경로·md5, 커밋 해시, 로그 경로. 숫자는 로그에서 그대로 옮기고 추측에는 "(추정)"을 붙인다.

Placement: this machine (local), the user named it.
