# S3 "v14 실험 H6 (WSL)" 스펙: 다른 계열 디코더 Gemma-4-E4B LoRA 네 번째 분기 (이 PC GPU P0 → 본 학습 → CPU 평가)

너는 S3 "v14 실험 H6 (WSL)"이다. 상위는 S2 "실험 설계 v14-H6 (WSL)"(너를 띄운 세션, task task_408481cf8424)이다. 네 coordinator가 S2다: 질문은 `ask`, 막히면 `send --type escalation`, 끝나면 `worker_done`(preamble의 명령 그대로).

## 이 PC 경로 치환 (아래 문서들의 서버 경로 대신. 이것이 우선한다)
- 저장소: `/home/linux/jw/name-that-llm` (main). 서버 경로 `/home/ubuntu/develop/jungwoo/cau/26_2/name-that-llm`는 쓰지 않는다.
- ORCA: `/home/linux/.orca/cli/bin/orca` (서버 `/home/ubuntu/.orca/...` 대신). worker-start에는 `--environment local`을 붙인다.
- 가상 환경: `/home/linux/jw/venv-ntl` (Python 3.12.16, torch 2.15.0+cu132, transformers 5.24.1, sklearn 1.9.1, numpy 2.5.5, pandas 3.1.1 설치됨). peft·accelerate·bitsandbytes 등이 필요하면 `uv pip install --python /home/linux/jw/venv-ntl/bin/python <패키지>`로 설치한다(설치한 버전을 design.md에 적는다).
- GPU: RTX 3060 12GB(빈 메모리 약 10.8GiB), bf16 됨. 한 번에 GPU 작업 하나, S3가 `nohup`으로 돌린다. expq·S4·Colab·Kaggle은 쓰지 않는다.
- "S1에 ask"는 모두 W팀장에게 `ask`로 한다. 판정은 W팀장에게 `worker_done`.
- Hugging Face 라이선스 동의·로그인이 필요하면 W팀장에게 ask(사용자 조치가 필요하다고 명시). HF 토큰이 이 PC에 있는지는 `/home/linux/jw/venv-ntl/bin/python -c "from huggingface_hub import whoami; print(whoami())"`로 먼저 확인해 본다.
- git: 커밋 전 `git pull --ff-only --rebase=false`, 자기 파일만 `git add <경로>` + `git commit -m ... -- <경로>`, 그다음 push. `git add -A`·stash·reset·force push 금지. 커밋 메시지 한국어, 끝에 `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- `out/`·`data/`는 git 제외. OOF·로짓은 `out/v14/H6/`에 두면 서버가 rsync로 가져간다. 더 필요한 서버 파일은 경로를 적어 W팀장에게 ask.
- 학습 데이터 생성에 외부 API를 쓰지 않는다. train.csv 내용을 외부로 보내지 않는다.

S3에 대한 덧붙임 (git): 이 PC에는 git 사용자 설정이 없다. 설정을 바꾸지 말고 커밋마다 저장소 기존 작성자를 그대로 넘긴다: `git -c user.name=lee-jungwoo -c user.email=dlwjddn0225@gmail.com commit -F <메시지 파일> -- <경로들>`.

S3에 대한 덧붙임: 위 줄의 "W팀장에게 ask"는 S3인 너에게는 **S2(네 coordinator)에게 ask**로 읽는다. S2가 W팀장에게 올린다. 백본은 이미 받아 두었으므로 HF 로그인은 필요 없다(Apache 2.0, 게이트 없음).

## 먼저 읽을 것 (처음부터 끝까지)
1. **설계: `analysis_v14/H6_gemma_lora/design.md`** — 이 설계대로 한다. 설계와 다르게 해야 하면 먼저 S2에게 `ask`로 묻는다. P0 판단(3.4절)과 판정(6장)은 S2가 한다.
2. `out/orchestration/PROTOCOL.md` — 저장소 규칙·보고 규칙·승인 규칙을 따른다. **expq·S4·Colab 관련 절은 이 PC에서는 쓰지 않는다**(위 치환: GPU·CPU 작업 모두 이 PC에서 `nohup`). 기준 수치는 v10이 아니라 **v11**이다. 파일 위치는 v14다: `analysis_v14/H6_gemma_lora/`, 실험 기록 이름 "실험 14-H6".
3. `out/orchestration/spec_v14.md` (v14 규칙).
4. 복사해 쓸 원본 (읽기만, 고치지 않음):
   - 학습 코드: `name_that_llm_v12_H6.ipynb` 셀 8(CFG·공통), 10(데이터), 14(fold), 16의 `sample_pool`, 18(LoRA 함수·탐침·fold 부분 실행·merge), 19(실행부). v9 LoRA 셀 + v12-H6 탐침·체크포인트·fold 부분 실행이 들어 있다.
   - Gemma 몸통 읽기: `analysis_v14/H6_gemma_lora/s2_feas.py`(S2가 이 PC GPU에서 돌려 확인한 코드: text_config로 18층 `Gemma4TextModel`을 meta에서 만들고 safetensors에서 앞 18층·잘린 PLE를 assign으로 읽음, rotary·embed_scale 버퍼 다시 만들기, 임베딩 두 표 CPU, `inputs_embeds` + `per_layer_inputs`로 forward). 로그 `logs/s2_feas.log`.
   - 평가: `analysis_v14/H4_modernbert/`의 `p0_eval.py`, `h4_eval.py`, `sim_h4.py`, `run_h4.sh`(v14-H2 것을 복사한 것, selftest 통과). `analysis_v12/H1_blend_w/h1lib.py`는 import만. `analysis_v12/pair_table/pair_v10_v11.py`는 import하면 실행되므로 복사.
   - S2 기준 숫자: `analysis_v14/H6_gemma_lora/s2_p0_ref.py`, `logs/s2_p0_ref.log`(이 PC에서 R5 숫자 재현됨).
5. ORCA = `/home/linux/.orca/cli/bin/orca`. `ORCA skills get orchestration`을 읽어라.

## 기준 (v11)
- 게이트 뒤 OOF BA 0.6420(로컬) / 0.6427(커널), 게이트 뒤 + Sinkhorn(SK) 0.6446(로컬), Public LB 0.610.
- V11 = n-gram v8 + LoRA v9(`analysis_v10/oof_v10.npz` `lora_logits`) + DeBERTa H4(`out/v11/H4/ntl_deb_v11h4_oof.npz`), 블렌드 0.6/0.2/0.2, 회사 게이트, Sinkhorn, test 후처리 G2.

## 이 PC에서 정해진 것 (S2 확인)
- 백본: `/home/linux/jw/models/gemma-4-E4B/` (저장소 밖. `NTL_BASE_MODEL` 환경 변수로 넘긴다. revision 11b8250e). **이 폴더를 `out/` 아래로 옮기거나 복사하지 않는다**(16GB가 서버 rsync에 섞임).
- 데이터: `NTL_INPUT=data`이면 `locate_competition_dir()`가 `data/name-that-llm/`를, `find_optional("ntl_open_pool.parquet")`가 `data/open-pool/ntl_open_pool.parquet`(md5 10d1c13b…, 고정판)를 찾는다. 그래도 경로는 스크립트에서 명시해도 된다.
- **fold**: 이 PC scikit-learn 1.9.1의 `StratifiedGroupKFold`는 Kaggle 분할과 **다르다**(S2 확인). `cv_folds`는 반드시 `analysis_v4/oof_v4.npz`의 `fold`로 만든다(ids·y가 `analysis_v10/oof_v10.npz`와 같은지 assert). T1.
- 파이썬: `/home/linux/jw/venv-ntl/bin/python`. 저장소 `.venv`는 없다. 복사한 평가 스크립트의 `.venv/bin/python`을 이것으로 바꾼다.
- GPU 상태: `/usr/lib/wsl/lib/nvidia-smi`.

## 할 일

### 1단계: CPU 준비 (지금 바로)
1. **`analysis_v14/H6_gemma_lora/train_h6.py`**: 원본 셀을 복사해 설계 1장 "Gemma 때문에 바꾸는 것" 1~6번과 3.2·3.3절만 바꾼다.
   - CFG: `keep_layers=18`, `depths=[2,4,6,9,12,15,18]`, `lora_pool_mode="sample"`, `lora_pool_per_label=2500`, `stage1_budget_h=3.2`, `stage1_ckpt_min=30`, `lora_file_tag`(`v14h6` / H6s는 `v14h6s`), `lora_stage2_seed`(42 / H6s 142), `lora_fold_subset`, `lora_stage1_eval_points=10`, `lora_test="full"`, 그 밖은 v12-H6 값 그대로(lr 2e-4 / 5e-5, 헤드 × 5, r 16 등). 실행 인자나 `NTL_CFG`로 단계(P0 / 본 학습 / H6s)를 고른다.
   - 백본 읽기는 `s2_feas.py` 방식(T2 assert 포함), BOS 붙이기, 임베딩 CPU 조회, bf16(GradScaler 없음), sdpa, `torch.cuda.set_per_process_memory_fraction`으로 10.5GiB 상한.
   - 탐침 후보 P1 2×4 끔 → P2 4×2 켬 → P3 1×8 끔 → P4 8×1 켬, 통과 = OOM 없음·최대 메모리 ≤ 10.0GiB, 5% 동률이면 순서. 시간 멈춤 = 예상 Stage 1 > 3.0시간. `probe.json`.
   - 끝 표시 줄: `== H6 P0 DONE ==`, `== H6 MAIN DONE ==`, `== H6S DONE ==`, 실패 `== H6 FAIL ==`(예외를 잡아 출력 후 종료 코드 1).
   - 원본 셀과의 줄 단위 diff를 `logs/train_h6_diff.log`에 남긴다(작은 도구 `diff_train_h6.py`). 주석은 존댓말로 짧게.
2. **`smoke_cpu.py`**: 작은 무작위 Gemma4 텍스트 모델(실제 config에서 층 6·은닉 64·PLE 16 등으로 줄여 만든 safetensors, `out/v14/H6/smoke/`)로 CPU에서: 잘라 읽기(키 누락 0), 표본 풀 44,984행·라벨별 수(S2 `logs/s2_tok_len.log`와 같음), 탐침 규칙(가짜 메모리 값으로 P1~P4 고르기와 멈춤), Stage 1 몇 스텝 → 예산 0.001시간 끊기·이어 하기, fold 부분 실행 두 번 뒤 merge 모양·키·ids·fold, H6s seed가 배치 순서 해시를 바꾸는지.
3. **T2b 동등성 점검** `t2b_check.py`(CPU, RAM 약 16GB 씀. 다른 큰 작업이 없을 때): 공식 모델 `AutoModelForCausalLM.from_pretrained(NTL_BASE_MODEL, dtype=bfloat16)`(안 되면 `Gemma4ForConditionalGeneration`)과 잘린 몸통의 은닉 상태(깊이 1~18)를 train 지문 3개로 비교, 깊이마다 코사인 ≥ 0.9999. 실패하면 멈추고 S2에 알린다. 로그 `logs/t2b_check.log`.
4. **평가 코드**: `p0_eval.py`(H4 것 복사: 입력 `out/v14/H6/run/ntl_lora_v14h6_oof_fold0.npz`, P0-1~P0-5와 함께 보고 항목, **P0-6 참고 = vs v4 4B 불일치율과 8B 값 0.3148**, 목표 4쌍 쌍 AUC를 v4 4B·8B와 나란히, R5), `h6_eval.py`, `sim_h6.py`, `run_h6.sh`(`selftest` 인자). 군 이름 H6·H6s·D15, 파일 `out/v14/H6/ntl_lora_v14h6_oof.npz`, `out/v14/H6/h6s/ntl_lora_v14h6s_oof.npz`. '판정 입력' 줄: C1(Δ_SK·구간·P·fold 부호 수), C2(Δ̄), C3(P 7개 최솟값과 시나리오별 값), C4(Δ_SK(H6 − D15)), C5(Δ_SK(H6s − V11)), 기각 규칙 각각 참/거짓. 오차 겹침에 vs v4 4B·8B(`out/v12/H6/stage2/ntl_lora_v12h6_8b_oof.npz`가 있으면) 열을 더한다.
5. **selftest**(R1~R5, H6·H6s 자리에 v9 4B 로짓 사본)를 CPU로 돌려 `logs/h6_selftest.log`에 남긴다(`nohup`, GPU 작업과 함께 돌아도 된다).
6. 1~3(최소한 train_h6.py·smoke·T2b)이 끝나면 바로 2단계 P0를 낸다. 4·5는 P0가 도는 동안 해도 된다.

### 2단계: P0 (이 PC GPU, **S1 승인: P0 최대 4시간**, S2 점검이 약 0.2시간을 이미 씀)
- `nohup /home/linux/jw/venv-ntl/bin/python analysis_v14/H6_gemma_lora/train_h6.py --stage p0 > out/v14/H6/run/p0.log 2>&1 &` 같은 식으로 돌린다(작업 폴더 `out/v14/H6/run/`). 시작 전에 nvidia-smi로 GPU가 비었는지 본다.
- 기다릴 때는 백그라운드 명령(예: `until grep -q '== H6 P0 DONE ==\|== H6 FAIL ==' out/v14/H6/run/p0.log; do sleep 60; done`)을 쓰고, orca 메일을 폴링하지 않는다. 도는 동안 `ps`, 로그 크기, nvidia-smi로 진짜 도는지 본다.
- 끝나면 직접 확인(산출물 시각, 끝 표시, Traceback 없음, T1~T8)하고 `p0_eval.py`를 돌려 `logs/p0_eval.log`에 남긴다.
- **P0 결과는 S2에게 `ask`로 올리고 답을 기다린다(턴을 끝낸다)**: 판정 입력 표(P0-1~5 값과 기준), P0-6 참고와 함께 보고 항목, 탐침 표, Stage 1 곡선 10점, 실측 s/스텝으로 다시 계산한 본 학습 예상 GPU 시간.
- P0 거짓이면 S2가 기각으로 판정한다. 그때는 S2 답을 받고 3단계 없이 `result.md`(P0 부분)만 쓰고 `worker_done`한다.

### 3단계: 본 학습 (S2가 "본 학습 진행"이라고 답할 때만)
- 같은 작업 폴더에서 Stage 1 가중치를 읽어 fold 1~4 + 전체(`--stage main`) → 합치기(`ntl_lora_v14h6_oof.npz`를 `out/v14/H6/`에) → H6s fold 0~4(`--stage h6s`, 작업 폴더 `out/v14/H6/h6s/`, Stage 1은 `out/v14/H6/run/ntl_lora_v14h6_stage1.pt`를 읽음). 한 번에 하나씩 `nohup`.
- 학습 점검 T1~T8(설계 5.4절)을 로그로 확인한다. 어긋나면 멈추고 S2에 알린다.

### 4단계: 평가
- `bash analysis_v14/H6_gemma_lora/run_h6.sh`를 돌려 `logs/h6_eval.log`, `logs/sim_h6.log`에 남긴다.
- `result.md`에 숫자를 로그에서 그대로 옮긴다(판정은 쓰지 않음. S2가 함).
- 자기 파일(`analysis_v14/H6_gemma_lora/`의 S3 파일, `logs/`)을 커밋·푸시한다(design.md·spec_S3.md·s2_*는 S2 것이니 고치지 않음).

### 5단계: 채택 뒤 (S2가 따로 알릴 때만)
- 설계 8장. **데이터셋 업로드, 커널 push·실행, 대회 제출은 하지 않는다.**

## 파일 규칙
- 내 파일: `analysis_v14/H6_gemma_lora/` 아래(`design.md`·`spec_S3.md`·`s2_*.py`·`logs/s2_*.log`는 S2 것이니 고치지 않음), 산출물 `out/v14/H6/`(`s2_cfg/`, `s2_feas.json`은 S2 것).
- `/home/linux/jw/models/gemma-4-E4B/`는 읽기만 한다.
- `out/v9/`~`out/v13/`, 다른 가설 폴더의 파일은 **읽기만** 한다. 기존 파일 삭제·덮어쓰기가 필요하면 S2에게 `ask`.
- 커밋: 위 git 규칙. `out/`은 커밋하지 않는다.
- 하위 에이전트(Agent 도구)를 쓰지 않는다. 다른 세션의 파일을 건드리지 않는다. EXPERIMENTS.md는 S2가 쓴다.

## 보고 (S2에게)
- 질문·P0 결과는 `ask`, 막히면 `send --type escalation`.
- 끝나면 `worker_done`(--outcome succeeded, 학습이 끝나지 못하면 failed): 한국어로 짧게. 판정 입력 표, 요약 표(V11/H6/H6s/D15 단독·M1·M2·SK), Gemma 단독, 오차 겹침(설계 7장), 학습 점검, 탐침, GPU 시간, 로그 경로. 숫자는 로그에서 그대로 옮기고 추측에는 "(추정)"을 붙인다.

Placement: this machine (local), the user named it.
