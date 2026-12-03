# S3 "v14 실험 H30 (WSL)" 스펙: DeBERTa 비지도 test 적응(TENT류, LayerNorm만) — P0 fold 0 (이 PC GPU)

너는 S3 "v14 실험 H30 (WSL)"이다. 상위는 S2 "실험 설계 v14-H30 (WSL)"(너를 띄운 세션, task task_5a913f1f93d9)이다. 네 coordinator가 S2다: 질문은 `ask`, 막히면 `send --type escalation`, 끝나면 `worker_done`(preamble의 명령 그대로).

## 이 PC 경로 치환 (아래 문서들의 서버 경로 대신. 이것이 우선한다)
- 저장소: `/home/linux/jw/name-that-llm` (main). 서버 경로 `/home/ubuntu/develop/jungwoo/cau/26_2/name-that-llm`는 쓰지 않는다.
- ORCA: `/home/linux/.orca/cli/bin/orca` (서버 `/home/ubuntu/.orca/...` 대신). worker-start에는 `--environment local`을 붙인다.
- 가상 환경: `/home/linux/jw/venv-ntl` (Python 3.12.16, torch 2.15.0+cu132, transformers 5.24.1, sklearn 1.9.1, numpy 2.5.5, pandas 3.1.1 설치됨). peft·accelerate·bitsandbytes 등이 필요하면 `uv pip install --python /home/linux/jw/venv-ntl/bin/python <패키지>`로 설치한다(설치한 버전을 design.md에 적는다).
- GPU: RTX 3060 12GB(빈 메모리 약 10.8GiB), bf16 됨. 한 번에 GPU 작업 하나, S3가 `nohup`으로 돌린다. expq·S4·Colab·Kaggle은 쓰지 않는다.
- "S1에 ask"는 모두 W팀장에게 `ask`로 한다. 판정은 W팀장에게 `worker_done`.
- Hugging Face 라이선스 동의·로그인이 필요하면 W팀장에게 ask(사용자 조치가 필요하다고 명시). HF 토큰이 이 PC에 있는지는 `/home/linux/jw/venv-ntl/bin/python -c "from huggingface_hub import whoami; print(whoami())"`로 먼저 확인해 본다.
- git: 커밋 전 `git pull --ff-only --rebase=false`, 자기 파일만 `git add <경로>` + `git commit -m ... -- <경로>`, 그다음 push. `git add -A`·stash·reset·force push 금지. 커밋 메시지 한국어, 끝에 `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- `out/`·`data/`는 git 제외. OOF·로짓은 `out/v14/H30/`에 두면 서버가 rsync로 가져간다. 더 필요한 서버 파일은 경로를 적어 W팀장에게 ask.
- 학습 데이터 생성에 외부 API를 쓰지 않는다. train.csv 내용을 외부로 보내지 않는다.

S3에 대한 덧붙임 (git): 이 PC에는 git 사용자 설정이 없다. 설정을 바꾸지 말고 커밋마다 저장소 기존 작성자를 그대로 넘긴다: `git -c user.name=lee-jungwoo -c user.email=dlwjddn0225@gmail.com commit -F <메시지 파일> -- <경로들>`.

S3에 대한 덧붙임: 위 줄의 "W팀장에게 ask"는 S3인 너에게는 **S2(네 coordinator)에게 ask**로 읽는다. S2가 W팀장에게 올린다. 이 실험은 HF 내려받기가 없다(가중치·구조 모두 `out/v11/H4/`에 있음). 새 패키지 설치도 필요 없다.

## 먼저 읽을 것 (처음부터 끝까지)
1. **설계: `analysis_v14/H30_tta/design.md`** — 이 설계대로 한다. 설계와 다르게 해야 하면 먼저 S2에게 `ask`로 묻는다. P0 판단(4.4절)과 판정(6장)은 S2가 한다. 너는 숫자를 로그에서 그대로 옮긴다.
2. `out/orchestration/PROTOCOL.md` — 저장소 규칙·보고 규칙·승인 규칙을 따른다. **expq·S4·Colab 관련 절은 이 PC에서는 쓰지 않는다**(위 치환: GPU·CPU 작업 모두 이 PC에서 `nohup`). 기준 수치는 v10이 아니라 **v11**이다. 파일 위치는 v14다: `analysis_v14/H30_tta/`, 노트북을 만들 일이 생기면 `name_that_llm_v14_H30.ipynb`, 실험 기록 이름 "실험 14-H30".
3. `out/orchestration/spec_v14.md` (v14 규칙).
4. 복사·import해 쓸 원본 (읽기만, 고치지 않음):
   - 학습 셀: `name_that_llm_v11_H4.ipynb` (코드 셀 2 설정 `import gc, glob, json`, 3 데이터 `COMP = locate_competition_dir()`, 9 DeBERTa 함수 `# v11-H4: 파일 이름을`, 10 실행 `deb_oof, deb_test = None, None`). `deb_cv`의 fold 학습 부분, `deb_train_stage`, `deb_predict`, `load_deb`, `save_deb`, `build_deberta`, `make_batches`를 그대로 쓴다.
   - 셀 exec 틀: `analysis_v14/H23_topic_grl/h23_train.py` (`load_cells`, `run_cells`, `FOLD_CELL`: oof_v4 fold 강제). 이것을 복사해 `h30_gpu.py`를 만든다.
   - P0 평가 틀: `analysis_v14/H23_topic_grl/p0b_eval.py` (B1~B3, 하이브리드, R6). `analysis_v12/H1_blend_w/h1lib.py`는 import만(`Blend`, `sinkhorn_balance`, `load_base`, `bas`).
   - 본 단계 평가 틀(승인 뒤에만): `analysis_v14/H23_topic_grl/h23_eval.py`, `sim_h23.py`, `run_h23.sh`.
5. ORCA = `/home/linux/.orca/cli/bin/orca`. `ORCA skills get orchestration`을 읽어라.

## 기준 (v11)
- 게이트 뒤 OOF BA 0.6420(로컬) / 0.6427(커널), 게이트 뒤 + Sinkhorn(SK) 0.6446(로컬), Public LB 0.610.
- V11 = n-gram v8 + LoRA v9(`analysis_v10/oof_v10.npz` `lora_logits`) + DeBERTa H4(`out/v11/H4/ntl_deb_v11h4_oof.npz`), 블렌드 0.6/0.2/0.2, 회사 게이트, Sinkhorn, test 후처리 G2.
- V11 DeBERTa fold 0 단독 BA 0.6019 (S2 재계산, fold = `analysis_v4/oof_v4.npz`).

## 이 PC에서 정해진 것 (S2 확인)
- 입력(서버가 넣음, 읽기만): `out/v11/H4/ntl_deb_v11h4_stage1.pt` (md5 7e8c71a25a23d3d0ec04957bab563d6c), `out/v11/H4/ntl_deb_v11h4_oof.npz` (md5 0a60a248727c24690b0f29f8a5097108), `out/v11/H4/kaggle_ds/ntl_deb_base/` (config·토크나이저만). **이 파일들을 지우거나 덮어쓰지 않는다.**
- 데이터: `NTL_INPUT=data`이면 `locate_competition_dir()`가 `data/name-that-llm/`를 찾는다. 풀(`data/open-pool/`)은 Stage 1을 건너뛰므로 필요 없다.
- **fold**: 이 PC sklearn 1.9.1의 `StratifiedGroupKFold`는 Kaggle 분할과 다르다. `cv_folds`는 반드시 `analysis_v4/oof_v4.npz`의 `fold`로 만든다(h23_train.py `FOLD_CELL` 방식).
- **정밀도**: 노트북 `build_deberta`는 cc ≥ 8이면 bf16을 고른다. RTX 3060은 cc 8.6이므로 **fp16으로 고정하는 치환**을 한다(`amp = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16` → `amp = torch.float16`, assert count == 1). v11은 T4 fp16이었다.
- gradient checkpointing은 켜도 된다(`CFG["deb_grad_ckpt"]=True`, 수치 같음). `deb_stage2_budget_h`는 2.0으로(멈춤 조건만).
- 파이썬: `/home/linux/jw/venv-ntl/bin/python`. 저장소 `.venv`는 없다. 서버용 스크립트는 `PY=${PY:-.venv/bin/python}`처럼 써서 서버에서는 `.venv`, 이 PC에서는 `PY=/home/linux/jw/venv-ntl/bin/python`으로 돈다.
- GPU 상태: `/usr/lib/wsl/lib/nvidia-smi`.
- 이 PC 평가는 **참고값**이다(v14-H6: OpenBLAS 차이로 R1 M2·R3 어긋남). 판정용 평가는 S2가 W팀장을 거쳐 서버에서 돌린다. 그래서 평가 스크립트가 이 PC에서 R4가 어긋나 멈추더라도, 판정 입력 줄(B1~B3)은 그 **앞에** 출력되게 만든다(멈추기 전에 숫자를 남김).

## 할 일

### 1단계 (CPU, GPU 쓰기 전)
1. `analysis_v14/H30_tta/h30_gpu.py` 작성: 노트북 셀 exec(위 원본), 모드 `p0`(Stage 2 fold 0 → B0 → 적응 A + 변형 9개 → 시간 재기) / `main`(승인 뒤: fold 1~4, A_s1 포함). 설계 3.1·3.2·3.4·4.1절 그대로. 적응 함수는 설계 3.2절의 대리 손실(① no_grad p̄, ② 마이크로 배치 누적, ③ 한 step)로 짠다.
2. `selftest_cpu.py`: 설계 3.3절 T1~T4를 작은 DeBERTa(`out/v11/H4/smoke/tiny_base`, 2층·hidden 32, 무작위 초기화, fp32, CPU)로. T3은 m = 2와 4 둘 다.
3. `h30_p0_eval.py` + `run_h30_p0.sh`: 설계 4.2절 B1~B7, 4.3절 R1·R3·R4, 4.4절 판정 입력 줄. T5(selftest 모드: A = B0)를 먼저 돌려 Δ가 정확히 0인지 본다. 결과 JSON은 `out/v14/H30/p0_eval.json`, 로그 `logs/h30_p0_eval.log`. 지문 원문은 출력하지 않는다.
4. 1단계 파일을 커밋·푸시한다(코드만).

### 2단계 (GPU P0, 이 PC, `nohup`)
- `run_h30_gpu.sh p0`를 `nohup`으로 돌린다. 로그 `out/v14/H30/h30_gpu.log`, 끝 표시 "== H30 P0 GPU DONE ==", 실패는 Traceback 또는 "== H30 FAIL ==".
- 처음 몇 분 안에: R2(행 2,159, 스텝 270, warmup 27, lr, seed 42, 시작 md5, float16, fold 분할)를 로그에서 확인한다. 어긋나면 바로 멈추고 S2에 알린다.
- GPU 메모리가 모자라면(OOM) gradient checkpointing·적응 마이크로 배치 m(8 → 4 → 2)만 줄인다. 다른 설정은 바꾸지 않는다(바꿔야 하면 S2에 ask).
- 시작 + 2.5시간이 넘으면 끝난 것까지 저장하고 멈춘다(B0·A 먼저, 변형은 그 뒤).
- 기다릴 때는 백그라운드 명령(예: `until grep -q "== H30 P0 GPU DONE ==\|== H30 FAIL ==\|Traceback" out/v14/H30/h30_gpu.log; do sleep 60; done`)을 쓴다. orca 메일 폴링은 하지 않는다.

### 3단계 (CPU 평가, 이 PC 참고값)
- `PY=/home/linux/jw/venv-ntl/bin/python bash analysis_v14/H30_tta/run_h30_p0.sh`. 로그를 `logs/`에 남긴다.
- 커널 시간 추정(설계 4.5절)을 실측으로 계산한다.
- `analysis_v14/H30_tta/result.md`에 숫자를 로그에서 그대로 옮긴다(판정은 쓰지 않음). `out/v14/H30/`의 파일 목록·크기·**md5**(특히 `h30_fold0_logits.npz`), 서버에서 돌릴 명령(`bash analysis_v14/H30_tta/run_h30_p0.sh`), 삭제 후보와 크기를 적는다.
- 코드·로그·result.md를 커밋·푸시한다.
- S2에 `worker_done`으로 보고한다(본문: P0 입력 숫자 B1·B2·B3, R1, 붕괴 표시, 커널 시간 추정, md5, 커밋 해시). **본 단계(5 fold)는 S2가 승인을 받아 따로 지시할 때만 한다.** worker_done 뒤 S2가 `send`로 본 단계를 맡기면 그때 4단계를 한다.

### 4단계 (본 단계, S2 지시가 있을 때만)
- 설계 5장. `h30_gpu.py main`, `h30_eval.py`, `sim_h30.py`, `run_h30.sh`(서버용). 이 PC 평가는 참고값.

## 보고
- 한국어. 숫자에는 그 양의 이름과 정의를 붙이고, 로그에서 그대로 옮긴다. 추측에는 "(추정)".
- 다른 가설 세션의 파일은 건드리지 않는다. 하위 에이전트(Agent 도구)는 쓰지 않는다.
- 기존 파일 삭제는 하지 않는다. 삭제 후보와 크기를 result.md에 적는다.

Placement: this machine (local), the user named it.
