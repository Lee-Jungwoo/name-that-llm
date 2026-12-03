# S3 "v14 실험 H35 (WSL)" 스펙: DeBERTa Stage 2 가중치 평균(EMA·SWA) — P0 fold 0, 시드 두 개 (이 PC GPU)

너는 S3 "v14 실험 H35 (WSL)"이다. 상위는 S2 "실험 설계 v14-H35 (WSL)"(너를 띄운 세션, task task_5eb6b4e4f1c4)이다. 네 coordinator가 S2다: 질문은 `ask`, 막히면 `send --type escalation`, 끝나면 `worker_done`(preamble의 명령 그대로).

## 이 PC 경로 치환 (아래 문서들의 서버 경로 대신. 이것이 우선한다)
- 저장소: `/home/linux/jw/name-that-llm` (main). 서버 경로 `/home/ubuntu/develop/jungwoo/cau/26_2/name-that-llm`는 쓰지 않는다.
- ORCA: `/home/linux/.orca/cli/bin/orca` (서버 `/home/ubuntu/.orca/...` 대신). worker-start에는 `--environment local`을 붙인다.
- 가상 환경: `/home/linux/jw/venv-ntl` (Python 3.12.16, torch 2.15.0+cu132, transformers 5.24.1, sklearn 1.9.1, numpy 2.5.5, pandas 3.1.1 설치됨). peft·accelerate·bitsandbytes 등이 필요하면 `uv pip install --python /home/linux/jw/venv-ntl/bin/python <패키지>`로 설치한다(설치한 버전을 design.md에 적는다).
- GPU: RTX 3060 12GB(빈 메모리 약 10.8GiB), bf16 됨. 한 번에 GPU 작업 하나, S3가 `nohup`으로 돌린다. expq·S4·Colab·Kaggle은 쓰지 않는다.
- "S1에 ask"는 모두 W팀장에게 `ask`로 한다. 판정은 W팀장에게 `worker_done`.
- Hugging Face 라이선스 동의·로그인이 필요하면 W팀장에게 ask(사용자 조치가 필요하다고 명시). HF 토큰이 이 PC에 있는지는 `/home/linux/jw/venv-ntl/bin/python -c "from huggingface_hub import whoami; print(whoami())"`로 먼저 확인해 본다.
- git: 커밋 전 `git pull --ff-only --rebase=false`, 자기 파일만 `git add <경로>` + `git commit -m ... -- <경로>`, 그다음 push. `git add -A`·stash·reset·force push 금지. 커밋 메시지 한국어, 끝에 `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- `out/`·`data/`는 git 제외. OOF·로짓은 `out/v14/H35/`에 두면 서버가 rsync로 가져간다. 더 필요한 서버 파일은 경로를 적어 W팀장에게 ask.
- 학습 데이터 생성에 외부 API를 쓰지 않는다. train.csv 내용을 외부로 보내지 않는다.

S3에 대한 덧붙임 (git): 이 PC에는 git 사용자 설정이 없다. 설정을 바꾸지 말고 커밋마다 저장소 기존 작성자를 그대로 넘긴다: `git -c user.name=lee-jungwoo -c user.email=dlwjddn0225@gmail.com commit -F <메시지 파일> -- <경로들>`.

S3에 대한 덧붙임: 위 줄의 "W팀장에게 ask"는 S3인 너에게는 **S2(네 coordinator)에게 ask**로 읽는다. S2가 W팀장에게 올린다. 이 실험은 HF 내려받기가 없다(가중치·구조 모두 `out/v11/H4/`에 있음). 새 패키지 설치도 필요 없다(`torch.optim.swa_utils` 안 씀, 누적은 직접 구현).

## 먼저 읽을 것 (처음부터 끝까지)
1. **설계: `analysis_v14/H35_wavg/design.md`** — 이 설계대로 한다. 설계와 다르게 해야 하면 먼저 S2에게 `ask`로 묻는다. P0 판단(5.4절)과 판정(7장)은 S2가 한다. 너는 숫자를 로그에서 그대로 옮긴다.
2. `out/orchestration/PROTOCOL.md` — 저장소 규칙·보고 규칙·승인 규칙을 따른다. **expq·S4·Colab 관련 절(expq 요청, S4 실행 요청, S3의 큐 반영 확인)은 이 PC에서는 쓰지 않는다**(위 치환: GPU·CPU 작업 모두 이 PC에서 `nohup`). 기준 수치는 v10이 아니라 **v11**이다. 파일 위치는 v14다: `analysis_v14/H35_wavg/`, 노트북을 만들 일이 생기면 `name_that_llm_v14_H35.ipynb`, 실험 기록 이름 "실험 14-H35".
3. `out/orchestration/spec_v14.md` (v14 규칙).
4. 복사·import해 쓸 원본 (읽기만, 고치지 않음):
   - **GPU 틀: `analysis_v14/H30_tta/h30_gpu.py`** — `load_cells`, `run_cells`, `FOLD_CELL`, 치환 3개(matplotlib, 풀, amp fp16), `train_fold`, `md5`, `say`. 복사해서 `h35_gpu.py`를 만들고, 설계 3.1절의 **훅 치환 하나**(`"            step += 1\n"` → 그 뒤에 `_h35_hook(model, step, n_steps)` 줄, assert count == 1)를 더한다. 적응 코드는 필요 없다.
   - 학습 셀 원본: `name_that_llm_v11_H4.ipynb` (`deb_train_stage`, `deb_predict`, `load_deb`, `deb_state`, `build_deberta`, `make_batches`).
   - **P0 평가 틀: `analysis_v14/H30_tta/h30_p0_eval.py`** (B1·B2·B3, 하이브리드, bootstrap, R1·R2·R4, R6, 판정 입력 줄을 R4 앞에 출력), `run_h30_p0.sh`. `analysis_v12/H1_blend_w/h1lib.py`는 import만.
   - **G2 근사: `analysis_v14/H23_topic_grl/sim_h23.py`** — P 시나리오 7개 코드(`sub_m`, `plain`, `make`, `clusters_for`, `arm_lp`, γ 셀 exec)를 복사해 설계 4장 "G2 경로 fold 0 근사"를 만든다. `analysis_v11/H1_assign/common.py`는 import만.
   - 본 단계 평가 틀(승인 뒤에만): `analysis_v14/H23_topic_grl/h23_eval.py`, `sim_h23.py`, `run_h23.sh`.
5. ORCA = `/home/linux/.orca/cli/bin/orca`. `ORCA skills get orchestration`을 읽어라.

## 기준 (v11)
- 게이트 뒤 OOF BA 0.6420(로컬) / 0.6427(커널), 게이트 뒤 + Sinkhorn(SK) 0.6446(로컬), Public LB 0.610.
- V11 = n-gram v8 + LoRA v9(`analysis_v10/oof_v10.npz` `lora_logits`) + DeBERTa H4(`out/v11/H4/ntl_deb_v11h4_oof.npz`), 블렌드 0.6/0.2/0.2, 회사 게이트, Sinkhorn, test 후처리 G2.
- V11 DeBERTa fold 0 단독 BA 0.6019 (fold = `analysis_v4/oof_v4.npz`).

## 이 PC에서 정해진 것 (S2 확인)
- 입력(서버가 넣음, 읽기만): `out/v11/H4/ntl_deb_v11h4_stage1.pt` (md5 7e8c71a25a23d3d0ec04957bab563d6c), `out/v11/H4/ntl_deb_v11h4_oof.npz` (md5 0a60a248727c24690b0f29f8a5097108), `out/v11/H4/kaggle_ds/ntl_deb_base/` (config·토크나이저만), 재현 참고 `out/v14/H30/h30_fold0_logits.npz` (`B0`, md5 f0f0f9a96c7cfe25dbda397abbcd5876). **이 파일들을 지우거나 덮어쓰지 않는다.**
- 데이터: `NTL_INPUT=data`이면 `locate_competition_dir()`가 `data/name-that-llm/`를 찾는다. 풀은 필요 없다(풀 읽기 끔).
- fold: `cv_folds`는 반드시 `analysis_v4/oof_v4.npz`의 `fold`로(`FOLD_CELL`). 이 PC sklearn의 `StratifiedGroupKFold`는 Kaggle 분할과 다르다.
- 정밀도: amp를 fp16으로 고정하는 치환(H30과 같음). gradient checkpointing 켬, `deb_stage2_budget_h=2.0`, `deb_file_tag="v14h35"`.
- H30 실측(이 PC): Stage 2 fold 0 4.4분, GPU 최대 8.08GiB, 예측 540행 4.5초, 모델 파라미터 434,030,610개(fp32 사본 1.62GiB). RAM 빈 공간 약 21GB.
- S2가 CPU로 확인: DeBERTa 구조에 `_BatchNorm` 0개, LayerNorm 50개, 버퍼는 `embeddings.position_ids`(int64) 하나. GPU 실행에서도 R6로 다시 적는다.
- 파이썬: `/home/linux/jw/venv-ntl/bin/python`. 저장소 `.venv`는 없다. 서버용 스크립트는 `PY=${PY:-.venv/bin/python}`로 써서 서버에서는 `.venv`, 이 PC에서는 `PY=/home/linux/jw/venv-ntl/bin/python`으로 돈다.
- GPU 상태: `/usr/lib/wsl/lib/nvidia-smi`.
- 이 PC 평가는 **참고값**이다(H6·H30: OpenBLAS 차이로 R4 M2가 어긋났고 H30 B2는 이 PC −0.0074 / 서버 −0.0093). 판정용 평가는 S2가 W팀장을 거쳐 서버에서 돌린다. 그래서 평가 스크립트가 이 PC에서 R4가 어긋나 멈추더라도, **판정 입력 줄(B2·B3·B4, P0-1~3, 군마다)은 R4 점검 앞에** 출력되게 만든다. G2 근사의 R4(`out/v12/H3/sim_runs.csv` 비교)도 판정 입력 줄을 낸 뒤에 본다.

## 할 일

### 1단계 (CPU, GPU 쓰기 전)
1. `analysis_v14/H35_wavg/h35_gpu.py`: 모드 `p0`(설계 5.1절: 시드 42 → 1042 → 2042 → 3042, 시드마다 C0·EMA·SWA, 시드 42·1042는 변형 EMA98·EMA995·SWA75와 평평함 대리 B7) / `main`(승인 뒤: 시드 42·1042 × fold 1~4, C0·EMA·SWA, 이어 하기 가능). 훅은 설계 3.2절 정의(편향 보정 EMA, ⌊T/2⌋ + 1부터 고른 SWA, fp32 누적, 버퍼는 마지막 모델 것). 시드 설정은 설계 3.1절(배치 seed_offset = s − 42, 학습 직전 torch·cuda·numpy·random 시드). 메모리가 모자라면 설계 3.3절 순서로 변형부터 뺀다(로그에 적음). 시작 + 2.5시간이 넘으면 끝난 시드까지 저장하고 멈춘다.
2. `selftest_cpu.py`: 설계 3.4절 T1~T5를 작은 DeBERTa(`out/v11/H4/smoke/tiny_base`)로. T4(훅 켬/끔 마지막 가중치 차이 0)는 CPU 결정적 실행으로.
3. `h35_p0_eval.py` + `run_h35_p0.sh`: 설계 4장 지표, 5.2절 B1~B9, 5.3절 R1·R1b·R2·R3·R4·R5·R6, 5.4절 판정 입력 줄(군 EMA·SWA 각각 P0-1~3 참/거짓). T6(selftest 모드: 모든 X = C0)를 먼저 돌려 Δ가 정확히 0인지 본다. 결과 JSON `out/v14/H35/p0_eval.json`, 로그 `logs/h35_p0_eval.log`. 지문 원문은 출력하지 않는다.
4. 1단계 파일을 커밋·푸시한다(코드만).

### 2단계 (GPU P0, 이 PC, `nohup`)
- `run_h35_gpu.sh p0`를 `nohup`으로 돌린다(H30 `run_h30_gpu.sh` 틀). 로그 `out/v14/H35/h35_gpu.log`, 끝 표시 "== H35 P0 GPU DONE ==", 실패는 Traceback 또는 "== H35 FAIL ==".
- 처음 몇 분 안에: R2(행 2,159, 스텝 270, warmup 27, lr, 배치 seed 42, 시작 md5, float16, fold 분할)와 R6(BatchNorm 0, 부동소수 버퍼 0), 누적기 위치·GPU 메모리를 로그에서 확인한다. 어긋나면 바로 멈추고 S2에 알린다.
- OOM이면 누적기를 CPU로 옮기고, 그래도 모자라면 변형을 뺀다. 다른 설정은 바꾸지 않는다(바꿔야 하면 S2에 ask).
- 기다릴 때는 백그라운드 명령(예: `until grep -q "== H35 P0 GPU DONE ==\|== H35 FAIL ==\|Traceback" out/v14/H35/h35_gpu.log; do sleep 60; done`)을 쓴다. orca 메일 폴링은 하지 않는다.

### 3단계 (CPU 평가, 이 PC 참고값)
- `PY=/home/linux/jw/venv-ntl/bin/python bash analysis_v14/H35_wavg/run_h35_p0.sh`. 로그를 `logs/`에 남긴다.
- `analysis_v14/H35_wavg/result.md`에 숫자를 로그에서 그대로 옮긴다(판정은 쓰지 않음). `out/v14/H35/`의 파일 목록·크기·**md5**(특히 `h35_fold0_logits.npz`), 서버에서 돌릴 명령(`bash analysis_v14/H35_wavg/run_h35_p0.sh`)과 서버에 필요한 입력 목록, 시드당 실측 시간(본 단계 추정용), 삭제 후보와 크기를 적는다.
- 코드·로그·result.md를 커밋·푸시한다.
- S2에 `worker_done`으로 보고한다(본문: 군 EMA·SWA의 P0 입력 숫자 B2·B3·B4(이 PC 참고), B1, B5 시드 잡음 요약, R1, 시드당 시간, md5, 커밋 해시). **본 단계(5 fold)는 S2가 승인을 받아 따로 지시할 때만 한다.** worker_done 뒤 S2가 `send`로 본 단계를 맡기면 그때 4단계를 한다.

### 4단계 (본 단계, S2 지시가 있을 때만)
- 설계 6장. `h35_gpu.py main`, `h35_eval.py`, `sim_h35.py`, `run_h35.sh`(서버용). 이 PC 평가는 참고값.

## 보고
- 한국어. 숫자에는 그 양의 이름과 정의를 붙이고, 로그에서 그대로 옮긴다. 추측에는 "(추정)".
- 다른 가설 세션의 파일은 건드리지 않는다(H30·H32 파일은 읽기만). 하위 에이전트(Agent 도구)는 쓰지 않는다.
- 기존 파일 삭제는 하지 않는다. 삭제 후보와 크기를 result.md에 적는다.

Placement: this machine (local), the user named it.
