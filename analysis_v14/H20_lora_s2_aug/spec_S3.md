# S3 "v14 실험 H20 (WSL)" 스펙: LoRA v9 Stage 2 + 외부 행 E (라벨 균형, 가중 0.5) — P0 fold 0, 시드 세 개 (이 PC GPU)

너는 S3 "v14 실험 H20 (WSL)"이다. 상위는 S2 "실험 설계 v14-H20 (WSL)"(너를 띄운 세션, task task_cc47a763d8e5)이다. 네 coordinator가 S2다: 질문은 `ask`, 막히면 `send --type escalation`, 끝나면 `worker_done`(preamble의 명령 그대로).

## 이 PC 경로 치환 (아래 문서들의 서버 경로 대신. 이것이 우선한다)
- 저장소: `/home/linux/jw/name-that-llm` (main). 서버 경로 `/home/ubuntu/develop/jungwoo/cau/26_2/name-that-llm`는 쓰지 않는다.
- ORCA: `/home/linux/.orca/cli/bin/orca` (서버 `/home/ubuntu/.orca/...` 대신). worker-start에는 `--environment local`을 붙인다.
- 가상 환경: `/home/linux/jw/venv-ntl` (Python 3.12.16, torch 2.15.0+cu132, transformers 5.24.1, sklearn 1.9.1, numpy 2.5.5, pandas 3.1.1 설치됨). peft·accelerate·bitsandbytes 등이 필요하면 `uv pip install --python /home/linux/jw/venv-ntl/bin/python <패키지>`로 설치한다(설치한 버전을 design.md에 적는다).
- GPU: RTX 3060 12GB(빈 메모리 약 10.8GiB), bf16 됨. 한 번에 GPU 작업 하나, S3가 `nohup`으로 돌린다. expq·S4·Colab·Kaggle은 쓰지 않는다.
- "S1에 ask"는 모두 W팀장에게 `ask`로 한다. 판정은 W팀장에게 `worker_done`.
- Hugging Face 라이선스 동의·로그인이 필요하면 W팀장에게 ask(사용자 조치가 필요하다고 명시). HF 토큰이 이 PC에 있는지는 `/home/linux/jw/venv-ntl/bin/python -c "from huggingface_hub import whoami; print(whoami())"`로 먼저 확인해 본다.
- git: 커밋 전 `git pull --ff-only --rebase=false`, 자기 파일만 `git add <경로>` + `git commit -m ... -- <경로>`, 그다음 push. `git add -A`·stash·reset·force push 금지. 커밋 메시지 한국어, 끝에 `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- `out/`·`data/`는 git 제외. OOF·로짓은 `out/v14/H20/`에 두면 서버가 rsync로 가져간다. 더 필요한 서버 파일은 경로를 적어 W팀장에게 ask.
- 학습 데이터 생성에 외부 API를 쓰지 않는다. train.csv 내용을 외부로 보내지 않는다.

S3에 대한 덧붙임 (git): 이 PC에는 git 사용자 설정이 없다. 설정을 바꾸지 말고 커밋마다 저장소 기존 작성자를 그대로 넘긴다: `git -c user.name=lee-jungwoo -c user.email=dlwjddn0225@gmail.com commit -F <메시지 파일> -- <경로들>`.

S3에 대한 덧붙임: 위 줄의 "W팀장에게 ask"는 S3인 너에게는 **S2(네 coordinator)에게 ask**로 읽는다. S2가 W팀장에게 올린다. 이 실험은 HF 내려받기가 없다(백본은 `/home/linux/jw/models/Qwen3-4B-Base/`에 있고 S2가 v9와 맞는지 확인함). 새 패키지 설치도 필요 없다(LoRA는 v9 자체 구현, 4-bit 안 씀). 백본 폴더는 지우지 않는다.

## 먼저 읽을 것 (처음부터 끝까지)
1. **설계: `analysis_v14/H20_lora_s2_aug/design.md`** — 이 설계대로 한다. 설계와 다르게 해야 하면 먼저 S2에게 `ask`로 묻는다. P0 판단(6.3절)과 판정(8장)은 S2가 한다. 너는 숫자를 로그에서 그대로 옮긴다.
2. `out/orchestration/PROTOCOL.md` — 저장소 규칙·보고 규칙·승인 규칙을 따른다. **expq·S4·Colab 관련 절(expq 요청, S4 실행 요청, S3의 큐 반영 확인)은 이 PC에서는 쓰지 않는다**(위 치환: GPU·CPU 작업 모두 이 PC에서 `nohup`). 기준 수치는 v10이 아니라 **v11**이다. 파일 위치는 v14다: `analysis_v14/H20_lora_s2_aug/`, 노트북을 만들 일이 생기면 `name_that_llm_v14_H20.ipynb`, 실험 기록 이름 "실험 14-H20".
3. `out/orchestration/spec_v14.md` (v14 규칙).
4. 복사·import해 쓸 원본 (읽기만, 고치지 않음):
   - **학습 틀: `analysis_v14/H13_fg3_expert/train_h13.py`** — v9 셀을 이 PC로 옮긴 코드(`LoRALinear`, `add_lora`, `StyleClassifier`, `build_classifier`, `tokenize_all`, `collate`, `predict_logits`, `trainable_state`, 메모리 상한). 복사해 `h20_gpu.py`를 만들고 바꾼다: 머리 18칸(라벨 순서 = v9 Stage 1 `ck["labels"]` = `oof_v4.npz` `labels`), 몸통 dtype **fp16**(3060에서도 강제), v9 Stage 1 가중치 읽기(`out/v9/ntl_lora_v9_stage1.pt`, md5 `8dc7e647…`, `strict=False`, 남는 키 0), **학습 루프는 v9 노트북 `train_stage` 그대로**(`name_that_llm_v9.ipynb`: `make_batches(lengths, 4, True, seed=s + epoch)`, 누적 2, `(per_row · w).mean()` / 누적, 마지막 남은 마이크로 배치 처리, GradScaler, clip 1.0, warmup 스텝 // 20 + cosine, AdamW wd 0.01, 머리·norm lr × 5) + gradient checkpointing(`use_reentrant=False`). H13의 unit 묶음·실효 9행 스텝·E1/E2는 쓰지 않는다.
   - S2 실현성 점검 `analysis_v14/H20_lora_s2_aug/s2_feas.py`(같은 모델을 fp16으로 짓고 v9 Stage 1을 얹어 Stage-1만 fold 0 BA 0.5611을 냄) — 모델 짓기가 맞는지 대조용.
   - 외부 행: `out/v14/H20/data/ext_rows.parquet` (S2가 만듦, md5 `1aab056f554d725c6e62b85536cd39fc`, 1,050행). 다시 만들지 말고 읽기만. 만든 코드 `build_ext.py`.
   - **P0 평가 틀: `analysis_v14/H35_wavg/h35_p0_eval.py`, `run_h35_p0.sh`** — DeBERTa 자리 교체를 **LoRA 자리 교체**로 바꾼다(하이브리드: `D["lora"]`의 fold 0 행만 군 로짓, DeBERTa = H4 그대로). B2(교체 블렌드 SK)·B3(고침/망침)·B4(G2 경로 fold 0 근사) 코드와 판정 입력 줄을 R4 점검 앞에 내는 순서를 그대로 쓴다. `analysis_v12/H1_blend_w/h1lib.py`, `analysis_v11/H1_assign/common.py`는 import만.
   - 본 단계 평가 틀(승인 뒤에만): `analysis_v14/H12_lora_s1b_clean/h12_eval.py`, `sim_h12.py`, `run_h12.sh` (LoRA 자리 군 비교).
5. ORCA = `/home/linux/.orca/cli/bin/orca`. `ORCA skills get orchestration`을 읽어라.

## 기준 (v11)
- 게이트 뒤 OOF BA 0.6420(로컬) / 0.6427(커널), 게이트 뒤 + Sinkhorn(SK) 0.6446(로컬), Public LB 0.610.
- V11 = n-gram v8 + LoRA v9(`analysis_v10/oof_v10.npz` `lora_logits`) + DeBERTa H4(`out/v11/H4/ntl_deb_v11h4_oof.npz`), 블렌드 0.6/0.2/0.2, 회사 게이트, Sinkhorn, test 후처리 G2.
- **V11 LoRA fold 0 단독 BA 0.5870** (fold = `analysis_v4/oof_v4.npz`). v9 Stage-1만 fold 0 BA 0.5611.

## 이 PC에서 정해진 것 (S2 확인)
- 입력(읽기만, 지우거나 덮어쓰지 않음): `out/v9/ntl_lora_v9_stage1.pt` (md5 8dc7e64718c355674cf5af37126e1fa7), `out/v13/H1/kernel_out/ntl_lora_v9_oof.npz` (md5 3ffbf5735165b64187ee6727359bd093, `oof_v10.npz` `lora_logits`와 최대 차이 0), `out/v11/H4/ntl_deb_v11h4_oof.npz`, `analysis_v10/oof_v10.npz`, `analysis_v4/oof_v4.npz`, `out/v12/H3/sim_runs.csv`, `data/name-that-llm/train.csv`, 백본 `/home/linux/jw/models/Qwen3-4B-Base/`.
- S2 탐침(`logs/s2_feas_fp16.log`): fp16, 마이크로 배치 4 × 누적 2, gradient checkpointing 켬 → GPU 최대 5.19GiB, **1.149초/스텝**. 끄면 4 × 2는 OOM. 추론 배치 16 길이순 16.3행/초. 학습 파라미터 6,256,658.
- 데이터: train은 `data/name-that-llm/train.csv`(열 id, prompt_id, text, model). 풀은 필요 없다.
- fold: 반드시 `analysis_v4/oof_v4.npz`의 `fold`. 이 PC sklearn의 `StratifiedGroupKFold`는 Kaggle 분할과 다르다.
- 파이썬: `/home/linux/jw/venv-ntl/bin/python`. 저장소 `.venv`는 없다. 서버용 스크립트는 `PY=${PY:-.venv/bin/python}`로 써서 서버에서는 `.venv`, 이 PC에서는 `PY=/home/linux/jw/venv-ntl/bin/python`으로 돈다.
- GPU 상태: `/usr/lib/wsl/lib/nvidia-smi`.
- 이 PC 평가는 **참고값**이다(H6·H30·H35: OpenBLAS 차이로 R4 M2가 0.6431로 어긋남). 판정용 평가는 S2가 W팀장을 거쳐 서버에서 돌린다. 그래서 평가 스크립트가 이 PC에서 R4가 어긋나 멈추더라도, **판정 입력 줄(P0-1~4)은 R4 점검 앞에** 출력되게 만든다.

## 할 일

### 1단계 (CPU, GPU 쓰기 전)
1. `analysis_v14/H20_lora_s2_aug/h20_gpu.py`: 모드 `p0`(설계 6.1절: 시드 42 → 1042 → 2042, 시드마다 C0 → H20 fold 0, Stage-1만 fold 0 점검은 맨 앞 한 번) / `main`(승인 뒤: 시드 42·1042 × fold 1~4 × {C0, H20}, 이어 하기 가능, H20_42 fold 가중치 저장). 시드 설정·행 구성·가중·사전 보정 b(k)는 설계 3.3·4.1절. 학습 점검 T1~T8(설계 4.2절)을 로그에 적고 어긋나면 멈춘다. 시작 + 3.5시간이 넘으면 끝난 군까지 저장하고 멈춘다.
2. `selftest_cpu.py`: 작은 무작위 Qwen3(config만, 2층·hidden 64 정도, CPU fp32)로 h20_gpu.py의 학습 루프가 v9 `train_stage`와 같은지 본다: (a) 같은 입력·시드로 v9 노트북 셀의 `train_stage`(exec)와 h20 루프의 마지막 가중치 차이 0(gradient checkpointing 끔·켬 둘 다), (b) 스텝 수 식 2 × ⌈⌈N/4⌉/2⌉, warmup, (c) 가중 벡터(train 1.0, E 0.5), (d) b(k) 값(설계 3.3절), (e) fold 0 학습 행에 fold 0 지문 0개.
3. `h20_p0_eval.py` + `run_h20_p0.sh`: 설계 5장 지표, 6.2절 R1·R3·R4·R5, 6.3절 판정 입력 줄(P0-1~4 참/거짓, 판정 군 H20; H20raw는 같은 값을 보고만). selftest 모드(H20 = C0)를 먼저 돌려 Δ가 정확히 0인지 본다. 결과 JSON `out/v14/H20/p0_eval.json`, 로그 `logs/h20_p0_eval.log`. 지문 원문은 출력하지 않는다.
4. 1단계 파일을 커밋·푸시한다(코드만).

### 2단계 (GPU P0, 이 PC, `nohup`)
- `run_h20_gpu.sh p0`를 `nohup`으로 돌린다. 로그 `out/v14/H20/h20_gpu.log`, 끝 표시 `== H20 P0 GPU DONE ==`, 실패는 Traceback 또는 `== H20 FAIL ==`.
- 처음 몇 분 안에: T2(Stage-1만 fold 0 BA 0.5611 ± 0.003), T3(E md5), T4(C0 2,159행 540스텝 warmup 27), T6(fp16, 스케일러, checkpointing, grad norm), GPU 메모리를 로그에서 확인한다. 어긋나면 바로 멈추고 S2에 알린다.
- 기다릴 때는 백그라운드 명령(예: `until grep -q "== H20 P0 GPU DONE ==\|== H20 FAIL ==\|Traceback" out/v14/H20/h20_gpu.log; do sleep 60; done`)을 쓴다. orca 메일 폴링은 하지 않는다.

### 3단계 (CPU 평가, 이 PC 참고값)
- `PY=/home/linux/jw/venv-ntl/bin/python bash analysis_v14/H20_lora_s2_aug/run_h20_p0.sh`. 로그를 `logs/`에 남긴다.
- `analysis_v14/H20_lora_s2_aug/result.md`에 숫자를 로그에서 그대로 옮긴다(판정은 쓰지 않음). R1(C0_42 단독 BA vs 0.5870, 규칙대로), `out/v14/H20/`의 파일 목록·크기·**md5**(특히 `h20_fold0_logits.npz`), 서버에서 돌릴 명령(`bash analysis_v14/H20_lora_s2_aug/run_h20_p0.sh`)과 서버에 필요한 입력 목록, 군·시드당 실측 시간(본 단계 추정용), 삭제 후보와 크기를 적는다.
- 코드·로그·result.md를 커밋·푸시한다.
- S2에 `worker_done`으로 보고한다(본문: P0-1~4 입력 숫자(이 PC 참고), 시드 2042, H20raw, R1, 군·시드당 시간, md5, 커밋 해시). **본 단계(5 fold)는 S2가 승인을 받아 따로 지시할 때만 한다.** worker_done 뒤 S2가 `send`로 본 단계를 맡기면 그때 4단계를 한다.

### 4단계 (본 단계, S2 지시가 있을 때만)
- 설계 7장. `h20_gpu.py main`, `h20_eval.py`, `sim_h20.py`, `run_h20.sh`(서버용). 이 PC 평가는 참고값.

## 보고
- 한국어. 숫자에는 그 양의 이름과 정의를 붙이고, 로그에서 그대로 옮긴다. 추측에는 "(추정)".
- 다른 가설 세션의 파일은 건드리지 않는다(H12·H13·H35 파일은 읽기만). 하위 에이전트(Agent 도구)는 쓰지 않는다.
- 기존 파일 삭제는 하지 않는다. 삭제 후보와 크기를 result.md에 적는다.

Placement: this machine (local), the user named it.
