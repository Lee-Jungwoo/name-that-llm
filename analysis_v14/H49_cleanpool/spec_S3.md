# S3 "v14 실험 H49 (WSL)" 스펙: 공개 정제 데이터(`nlm_pool_v5`)로 DeBERTa Stage 1·1b 다시 학습 + 같은 스텝 대조 — P0 fold 0 (이 PC GPU)

너는 S3 "v14 실험 H49 (WSL)"이다. 상위는 S2 "실험 설계 v14-H49 (WSL)"(너를 띄운 세션, task task_e7bb04f82b6b)이다. 네 coordinator가 S2다: 질문은 `ask`, 막히면 `send --type escalation`, 끝나면 `worker_done`(preamble의 명령 그대로).

## 이 PC 경로 치환 (아래 문서들의 서버 경로 대신. 이것이 우선한다)
- 저장소: `/home/linux/jw/name-that-llm` (main). 서버 경로 `/home/ubuntu/develop/jungwoo/cau/26_2/name-that-llm`는 쓰지 않는다.
- ORCA: `/home/linux/.orca/cli/bin/orca` (서버 `/home/ubuntu/.orca/...` 대신). worker-start에는 `--environment local`을 붙인다.
- 가상 환경: `/home/linux/jw/venv-ntl` (Python 3.12.16, torch 2.15.0+cu132, transformers 5.24.1, sklearn 1.9.1, numpy 2.5.5, pandas 3.1.1 설치됨). peft·accelerate·bitsandbytes 등이 필요하면 `uv pip install --python /home/linux/jw/venv-ntl/bin/python <패키지>`로 설치한다(설치한 버전을 design.md에 적는다).
- GPU: RTX 3060 12GB(빈 메모리 약 10.8GiB), bf16 됨. 한 번에 GPU 작업 하나, S3가 `nohup`으로 돌린다. expq·S4·Colab·Kaggle은 쓰지 않는다.
- "S1에 ask"는 모두 W팀장에게 `ask`로 한다. 판정은 W팀장에게 `worker_done`.
- Hugging Face 라이선스 동의·로그인이 필요하면 W팀장에게 ask(사용자 조치가 필요하다고 명시). HF 토큰이 이 PC에 있는지는 `/home/linux/jw/venv-ntl/bin/python -c "from huggingface_hub import whoami; print(whoami())"`로 먼저 확인해 본다.
- git: 커밋 전 `git pull --ff-only --rebase=false`, 자기 파일만 `git add <경로>` + `git commit -m ... -- <경로>`, 그다음 push. `git add -A`·stash·reset·force push 금지. 커밋 메시지 한국어, 끝에 `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- `out/`·`data/`는 git 제외. OOF·로짓은 `out/v14/H49/`에 두면 서버가 rsync로 가져간다. 더 필요한 서버 파일은 경로를 적어 W팀장에게 ask.
- 학습 데이터 생성에 외부 API를 쓰지 않는다. train.csv 내용을 외부로 보내지 않는다.

S3에 대한 덧붙임:
- 위 줄의 "W팀장에게 ask"는 S3인 너에게는 **S2(네 coordinator)에게 ask**로 읽는다. S2가 W팀장에게 올린다.
- git: 이 PC에는 git 사용자 설정이 없다. 설정을 바꾸지 말고 커밋마다 저장소 기존 작성자를 넘긴다: `git -c user.name=lee-jungwoo -c user.email=dlwjddn0225@gmail.com commit -F <메시지 파일> -- <경로들>`. 여러 줄 텍스트는 파일로 써서 넘긴다(heredoc 쓰지 않음).
- 이 실험은 새 HF 내려받기가 없다(사전학습 DeBERTa는 S2가 `out/v14/H49/base/deberta-v3-large/`에 받아 둠). 새 패키지 설치도 없다.
- **`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`를 쓰지 않는다**(이 PC WSL에서 "Failed to create GPU mapping"으로 죽음, `logs/s2_feas_try1_expandable.log`). GPU 상태는 `/usr/lib/wsl/lib/nvidia-smi`.
- 기존 파일 삭제는 하지 않는다. 삭제 후보와 크기를 result.md에 적는다. 자기가 만든 임시 파일·체크포인트(이번 실행의 `…_ckpt.pt`)는 노트북처럼 단계가 끝나면 지워도 된다.

## 먼저 읽을 것 (처음부터 끝까지)
1. **설계: `analysis_v14/H49_cleanpool/design.md`** — 이 설계대로 한다. 설계와 다르게 해야 하면 먼저 S2에게 `ask`로 묻는다. P0 판정(5.4절)은 S2가 한다. 너는 숫자를 로그에서 그대로 옮긴다.
2. `out/orchestration/PROTOCOL.md` — 저장소·보고·승인 규칙을 따른다. **expq·S4·Colab 관련 절(expq 요청, S4 실행 요청, S3의 큐 반영 확인)은 이 PC에서는 쓰지 않는다**(GPU·CPU 모두 이 PC에서 `nohup`). 기준 수치는 v10이 아니라 **v11**이다. 파일 위치는 `analysis_v14/H49_cleanpool/`, 노트북을 만들 일이 생기면 `name_that_llm_v14_H49.ipynb`, 실험 기록 이름 "실험 14-H49".
3. `out/orchestration/spec_v14.md` (v14 규칙).
4. 복사·import해 쓸 원본 (읽기만, 고치지 않음):
   - **GPU 틀: `analysis_v14/H30_tta/h30_gpu.py`**, `analysis_v14/H35_wavg/h35_gpu.py` — `load_cells`, `run_cells`, `FOLD_CELL`, 치환 3개(matplotlib 끔, 풀 읽기 끔, amp fp16), Stage 2 시드 정의(H35 3.1절), `md5`, `say`. 복사해서 `h49_gpu.py`를 만든다. 풀은 노트북 셀에서 읽지 않고, 군 데이터(3.2·3.3절)를 만들어 exec 네임스페이스의 `pool`에 넣은 뒤 `deb_stage1_pool()`을 부른다(행 수 assert). Stage 1은 H4 노트북 Stage 1 셀의 `deb_train_stage(...)` 호출과 같은 모양으로, 설계 3.1절 표의 인자(lr·warmup·seed_offset·val_points 10·`ckpt_path`)를 준다. 사전학습 시작은 `build_deberta(<사전학습 폴더>)`(가중치가 있으면 `from_pretrained`) 전에 설계 3.1절 시드 4개.
   - 학습 셀 원본: `name_that_llm_v11_H4.ipynb` (`deb_train_stage`, `deb_predict`, `save_deb`, `load_deb`, `deb_state`, `build_deberta`, `deb_stage1_pool`, `make_batches`).
   - **P0 평가 틀: `analysis_v14/H35_wavg/h35_p0_eval.py`**(B1~B4, 하이브리드, bootstrap, G2 근사, 판정 입력 줄을 R4 앞에 출력), `run_h35_p0.sh`. 군 이름만 바꾼다: X = `H49_s`, 기준 = `C_s`, 참고 `V11s1_s` = `out/v14/H35/h35_fold0_logits.npz`의 `C0_42`·`C0_1042`(없으면 건너뜀). `analysis_v12/H1_blend_w/h1lib.py`, `analysis_v11/H1_assign/common.py`는 import만.
   - **누수 계산: `analysis_v14/AUG_pairs/audit_v14_public.py`** 113~123·219~221행(내용어 TF-IDF, train 프롬프트 중심 코사인, train 지문 최대 코사인).
   - 본 단계 평가 틀(S2 지시 뒤에만): `analysis_v14/H23_topic_grl/h23_eval.py`, `sim_h23.py`, `run_h23.sh`.
5. ORCA = `/home/linux/.orca/cli/bin/orca`. `ORCA skills get orchestration`을 읽어라.

## 기준 (v11)
- 게이트 뒤 OOF BA 0.6420(로컬) / 0.6427(커널), 게이트 뒤 + Sinkhorn(SK) 0.6446(로컬), Public LB 0.610.
- V11 = n-gram v8 + LoRA v9(`analysis_v10/oof_v10.npz` `lora_logits`) + DeBERTa H4(`out/v11/H4/ntl_deb_v11h4_oof.npz`), 블렌드 0.6/0.2/0.2, 회사 게이트, Sinkhorn, test 후처리 G2. V11 DeBERTa fold 0 단독 BA 0.6019 (fold = `analysis_v4/oof_v4.npz`).

## 이 PC에서 정해진 것 (S2 확인)
- 입력(읽기만, **지우거나 덮어쓰지 않는다**):
  - 공개 데이터(서버가 넣음): `data/nlm-matched-clean/nlm_pool_v5.parquet` (md5 `caa4624d3a12868225cb2ac41af84881`, 119,899행, 열 text·model·prompt_key·src·w_host), 같은 폴더 `nlm_pool_v2.parquet`·`nlm_matched_clean.parquet`·`dataset-metadata.json`(감사에만). `data/open-pool-v13/`(이름과 달리 v18 판 = pool30, 감사에만).
  - 우리 풀: `data/open-pool/ntl_open_pool.parquet` (md5 `10d1c13b5a9f9a8c3c2cf64a1d4508b8`, 231,036행 → Stage 1 230,950행).
  - 사전학습: `out/v14/H49/base/deberta-v3-large/` (`pytorch_model.bin` md5 `917265658911f15661869fc4c06bb23c`). 토크나이저는 `out/v11/H4/kaggle_ds/ntl_deb_base/`(v11 것, 토큰 id 같은지 R2로 확인).
  - 평가: `out/v11/H4/ntl_deb_v11h4_oof.npz` (md5 `0a60a248727c24690b0f29f8a5097108`), `out/v14/H35/h35_fold0_logits.npz` (md5 `ef4a96dce8b0d9dd02ebcb1620d87621`, 참고 V11s1).
- S2 사전 확인(`logs/s2_quick_audit.log`): v5 18라벨 밖 0, train 텍스트 같음 0, 중복 0, `prompt_key` = train `prompt_id` 0, 우리 풀과 겹침 97,310(밖 22,589). 우리 풀은 v18(open-pool-v13 폴더)의 부분집합(230,950 전부). 우리 풀 `flag_train_prompt_regen`·`flag_near_train_prompt` 0행.
- 메모리·속도(S2 실측 `out/v14/H49/s2_feas.json`): gradient checkpointing **켬**, 마이크로 배치 8 × 누적 2 → 최대 8.1GiB, 우리 풀 지문 20.3행/초. 끄면 15.6~19.5GiB라 안 들어감. **반드시 `model.train()` 상태에서 grad ckpt가 켜졌는지 로그로 확인**(S2 점검 때 eval 모드라 꺼져 있었던 실수가 있었음; 노트북 `deb_train_stage`는 `model.train()`을 부름).
- fold: `cv_folds`는 반드시 `analysis_v4/oof_v4.npz`의 `fold`로(`FOLD_CELL`).
- 정밀도: amp fp16 고정 치환(H30과 같음), `deb_grad_ckpt=True`, `deb_stage1_ckpt_min=30`, `deb_stage1_budget_h=14`, `deb_stage2_budget_h=2.0`, `deb_val_points=[10, 10]`, `deb_file_tag`는 군마다 `v14h49_H49` / `v14h49_C`.
- H30·H35 실측(이 PC): Stage 2 fold 0 약 4.4분, 예측 540행 약 4.5초.
- 이 PC 평가는 블렌드·SK·G2 값에 대해 **참고값**이다(H46: 이 PC R4 M2 0.6431로 어긋남). 단독 BA(argmax)는 이 PC 값으로 판정한다. 평가 스크립트는 **판정 입력 줄(B1~B4, P0-1~4)을 R4 점검 앞에** 출력한다.

## 할 일

### 1단계 (CPU, GPU 쓰기 전)
1. `p00_audit.py`: 모드 `arms`(설계 3.2·3.3절 → `out/v14/H49/arms.npz`, N, 단계별 제거 수. 3.2절 5번에서 우리 풀 밖 행의 5% 넘게 빠지면 멈추고 S2에 ask) / `audit`(설계 4장 A1~A7 → `out/v14/H49/p00_audit.json`, 로그 `logs/p00_audit.log`). 지문 원문은 출력하지 않는다.
2. `h49_gpu.py` + `run_h49_gpu.sh`: 모드 `p0`(설계 3.4절 2번 순서: H49 Stage 1 → 1b → Stage 2 시드 42·1042 → C 같은 순서, 이어 하기 가능 — 다시 실행하면 저장된 Stage 1·1b 가중치·체크포인트·끝난 Stage 2 로짓을 건너뜀) / `main`(S2 지시 뒤에만, 설계 6장). 끝 표시 "== H49 P0 GPU DONE ==", 실패는 Traceback 또는 "== H49 FAIL ==".
3. `selftest_cpu.py`: 작은 DeBERTa(`out/v11/H4/smoke/tiny_base`)로 (a) 군 데이터 만들기가 결정적인지(두 번 만들어 같은 index), (b) 짝 초기화 R5(두 군 0스텝 로짓 같음), (c) Stage 1 → 저장 → 1b → Stage 2 흐름이 작은 데이터로 끝까지 도는지, (d) 평가 R6(H49 = C면 모든 Δ 0, 고침 = 망침 = 0).
4. `h49_p0_eval.py` + `run_h49_p0.sh`(서버용 `PY=${PY:-.venv/bin/python}`, 이 PC는 `PY=/home/linux/jw/venv-ntl/bin/python`): 설계 5.2절 B1~B8, 5.3절 R1~R6, 5.4절 판정 입력 줄. 결과 `out/v14/H49/p0_eval.json`, 로그 `logs/h49_p0_eval.log`.
5. 1단계 코드를 커밋·푸시한다.

### 2단계 (GPU P0, 이 PC, `nohup`)
- `p00_audit.py arms` → `run_h49_gpu.sh p0`를 `nohup`으로. `p00_audit.py audit`은 GPU와 함께 돌려도 된다(`OMP_NUM_THREADS=4` 이하).
- 처음 몇 분 안에 R2(행 N 같음, 스텝, warmup, lr, 배치 seed, md5, 토크나이저 일치, float16, grad ckpt 켬)와 R5, GPU 메모리를 로그에서 확인한다. 어긋나면 바로 멈추고 S2에 알린다. OOM이면 S2에 ask(마이크로 배치를 줄이고 누적으로 실효 16을 맞추는 것만 허용, 그 밖은 바꾸지 않음).
- **첫 군 Stage 1의 실측 속도로 총시간이 12시간을 넘을 것 같으면 S2에 알린다**(설계 추정 약 7.5시간).
- 기다릴 때는 백그라운드 명령(예: `until grep -q "== H49 P0 GPU DONE ==\|== H49 FAIL ==\|Traceback" out/v14/H49/h49_gpu.log; do sleep 120; done`)을 쓴다. orca 메일 폴링은 하지 않는다.

### 3단계 (CPU 평가, 이 PC)
- `PY=/home/linux/jw/venv-ntl/bin/python bash analysis_v14/H49_cleanpool/run_h49_p0.sh`. 로그를 `logs/`에 남긴다.
- `analysis_v14/H49_cleanpool/result.md`에 숫자를 로그에서 그대로 옮긴다(판정은 쓰지 않음): P0-0 감사 표, N, B1~B8, R1~R6, 단계별 실측 시간·메모리, `out/v14/H49/` 파일 목록·크기·**md5**(특히 `h49_fold0_logits.npz`), 서버에서 돌릴 명령(`bash analysis_v14/H49_cleanpool/run_h49_p0.sh`)과 서버에 필요한 입력 목록, 삭제 후보와 크기.
- 코드·로그·result.md를 커밋·푸시한다.
- S2에 `worker_done`으로 보고한다(본문: N, B1(이 PC, 판정용), B2·B3·B4(이 PC 참고), B6, B7, R1·R5, 총 GPU 시간, md5, 커밋 해시). **본 단계(5 fold)는 S2가 따로 지시할 때만 한다.**

### 4단계 (본 단계, S2 지시가 있을 때만)
- 설계 6장.

## 보고
- 한국어. 숫자에는 그 양의 이름과 정의를 붙이고, 로그에서 그대로 옮긴다. 추측에는 "(추정)".
- 다른 가설 세션의 파일은 건드리지 않는다(H30·H35·H46 파일은 읽기만). 하위 에이전트(Agent 도구)는 쓰지 않는다.

Placement: this machine (local), the user named it.
