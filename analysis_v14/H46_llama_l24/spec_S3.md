# S3 "v14 실험 H46 (WSL)" 스펙: Llama-3.1-8B base 앞 24층 nf4 LoRA 판독기 — P0 fold 0 (이 PC GPU)

너는 S3 "v14 실험 H46 (WSL)"이다. 상위는 S2 "실험 설계 v14-H46 (WSL)"(너를 띄운 세션, task task_da6bc2edbf97)이다. 네 coordinator가 S2다: 질문은 `ask`, 막히면 `send --type escalation`, 끝나면 `worker_done`(preamble의 명령 그대로).

## 이 PC 경로 치환 (아래 문서들의 서버 경로 대신. 이것이 우선한다)
- 저장소: `/home/linux/jw/name-that-llm` (main). 서버 경로 `/home/ubuntu/develop/jungwoo/cau/26_2/name-that-llm`는 쓰지 않는다.
- ORCA: `/home/linux/.orca/cli/bin/orca` (서버 `/home/ubuntu/.orca/...` 대신). worker-start에는 `--environment local`을 붙인다.
- 가상 환경: `/home/linux/jw/venv-ntl` (Python 3.12.16, torch 2.15.0+cu132, transformers 5.24.1, sklearn 1.9.1, numpy 2.5.5, pandas 3.1.1 설치됨). peft·accelerate·bitsandbytes 등이 필요하면 `uv pip install --python /home/linux/jw/venv-ntl/bin/python <패키지>`로 설치한다(설치한 버전을 design.md에 적는다).
- GPU: RTX 3060 12GB(빈 메모리 약 10.8GiB), bf16 됨. 한 번에 GPU 작업 하나, S3가 `nohup`으로 돌린다. expq·S4·Colab·Kaggle은 쓰지 않는다.
- "S1에 ask"는 모두 W팀장에게 `ask`로 한다. 판정은 W팀장에게 `worker_done`.
- Hugging Face 라이선스 동의·로그인이 필요하면 W팀장에게 ask(사용자 조치가 필요하다고 명시). HF 토큰이 이 PC에 있는지는 `/home/linux/jw/venv-ntl/bin/python -c "from huggingface_hub import whoami; print(whoami())"`로 먼저 확인해 본다.
- git: 커밋 전 `git pull --ff-only --rebase=false`, 자기 파일만 `git add <경로>` + `git commit -m ... -- <경로>`, 그다음 push. `git add -A`·stash·reset·force push 금지. 커밋 메시지 한국어, 끝에 `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- `out/`·`data/`는 git 제외. OOF·로짓은 `out/v14/H46/`에 두면 서버가 rsync로 가져간다. 더 필요한 서버 파일은 경로를 적어 W팀장에게 ask.
- 학습 데이터 생성에 외부 API를 쓰지 않는다. train.csv 내용을 외부로 보내지 않는다.

S3에 대한 덧붙임:
- 위 줄의 "W팀장에게 ask"는 S3인 너에게는 **S2(네 coordinator)에게 ask**로 읽는다. S2가 W팀장에게 올린다.
- git: 이 PC에는 git 사용자 설정이 없다. 설정을 바꾸지 말고 커밋마다 저장소 기존 작성자를 넘긴다: `git -c user.name=lee-jungwoo -c user.email=dlwjddn0225@gmail.com commit -F <메시지 파일> -- <경로들>`.
- **베이스 가중치는 이미 받아 확인했다**: `/home/linux/jw/models/Llama-3.1-8B/`(HF `meta-llama/Llama-3.1-8B` 공식 base, revision d04e592b, safetensors 4개 sha256 = HF LFS). 다시 받지 말고, 이 폴더를 지우거나 고치지 않는다. 다른 사본·남의 어댑터·미세조정 가중치는 초기값으로도 쓰지 않는다(사용자 결정).
- 패키지: bitsandbytes 0.50.2, accelerate 1.16.0은 S2가 설치했다. peft는 쓰지 않는다(LoRA는 v9 자체 구현을 Linear4bit에 감쌈). 더 설치하지 않는다(필요하면 S2에 ask).
- **GPU 승인 범위는 fold 0 P0까지**다. P0가 끝나면 멈추고 보고한다. 본 단계(5 fold)는 S2가 승인을 받아 `send`로 맡길 때만 한다.

## 먼저 읽을 것 (처음부터 끝까지)
1. **설계: `analysis_v14/H46_llama_l24/design.md`** — 이 설계대로 한다. 설계와 다르게 해야 하면 먼저 S2에게 `ask`로 묻는다. P0 판단(6.2절)과 판정(8장)은 S2가 한다. 너는 숫자를 로그에서 그대로 옮긴다.
2. `out/orchestration/PROTOCOL.md` — 저장소 규칙·보고 규칙·승인 규칙을 따른다. **expq·S4·Colab 관련 절은 이 PC에서는 쓰지 않는다**(GPU·CPU 작업 모두 이 PC에서 `nohup`). 기준 수치는 v10이 아니라 **v11**이다. 파일 위치는 v14다: `analysis_v14/H46_llama_l24/`, 노트북을 만들 일이 생기면 `name_that_llm_v14_H46.ipynb`, 실험 기록 이름 "실험 14-H46".
3. `out/orchestration/spec_v14.md` (v14 규칙).
4. 복사·import해 쓸 원본 (읽기만, 고치지 않음):
   - **학습 틀: `analysis_v14/H6_gemma_lora/train_h6.py`** (v9·v12-H6 셀을 이 PC 스크립트로 옮긴 것: `sample_pool`, `lora_stage1_pool`, `LoRALinear`, `add_lora`, `StyleClassifier`, `make_batches`, `tokenize_all`, `collate`, `train_stage`(체크포인트·이어 하기·eval_fn), `predict_logits`, `trainable_state`, 메모리 상한, 탐침, T1~T8 로그 방식). 복사해 `train_h46.py`를 만들고 **design.md 2.3절 표의 차이만** 바꾼다: 몸통은 `s2_feas.py`처럼 `LlamaModel.from_pretrained(..., config.num_hidden_layers=24, quantization_config=nf4, dtype=bf16, device_map={"": 0}, attn_implementation="sdpa", output_loading_info=True)`(Gemma 잘라 읽기·CPU 임베딩 코드는 버림), `trunk.norm = Identity`, LoRA A·B는 base와 같은 장치에 fp32로 만들고 **모델 전체에 `.to(device)`를 부르지 않는다**(4비트 가중치), 깊이 `[2, 4, 6, 8, 12, 16, 20, 24]`, echo 끔, BOS 128000 + 지문(최대 384), pad 128001, 풀링 마스크 = attention_mask에서 BOS 자리 0, bf16 autocast, gradient checkpointing 켬. 파일 tag `v14h46`.
   - **S2 실현성 점검 `analysis_v14/H46_llama_l24/s2_feas.py`** — 몸통 읽기·LoRA 감싸기·탐침이 이 PC에서 돈 코드(결과 `logs/s2_feas.log`, `out/v14/H46/s2_feas.json`). 모델 짓기 대조용.
   - **P0 평가 틀**: `analysis_v14/H20_lora_s2_aug/h20_p0_eval.py`, `run_h20_p0.sh`(하이브리드 fold 0, B2 SK·B3 고침/망침·B4 G2 경로 fold 0 근사, 판정 입력 줄을 R4 앞에 냄, 서버용 `PY`), `analysis_v14/H6_gemma_lora/p0_eval.py`(1순위 불일치율·Spearman·쌍 AUC, 8B·v4 4B 비교), **`analysis_v14/H46_llama_l24/s2_p0_ref.py`(설계 5장 4분기 블렌드·nested w 계산 그대로. 이 함수를 옮겨 쓴다)**. `analysis_v12/H1_blend_w/h1lib.py`, `analysis_v11/H1_assign/common.py`는 import만.
   - 본 단계 평가 틀(승인 뒤에만): `analysis_v14/H6_gemma_lora/h6_eval.py`, `sim_h6.py`, `run_h6.sh`.
5. ORCA = `/home/linux/.orca/cli/bin/orca`. `ORCA skills get orchestration`을 읽어라.

## 기준 (v11)
- 게이트 뒤 OOF BA 0.6420(로컬) / 0.6427(커널), 게이트 뒤 + Sinkhorn(SK) 0.6446(로컬), Public LB 0.610.
- V11 = n-gram v8 + LoRA v9(`analysis_v10/oof_v10.npz` `lora_logits`) + DeBERTa H4(`out/v11/H4/ntl_deb_v11h4_oof.npz`), 블렌드 0.6/0.2/0.2, 회사 게이트, Sinkhorn, test 후처리 G2.
- **v9 LoRA fold 0 단독 BA 0.5870**, V11 fold 0 SK 0.6296(오답 200) (fold = `analysis_v4/oof_v4.npz`).

## 이 PC에서 정해진 것 (S2 확인)
- 입력(읽기만, 지우거나 덮어쓰지 않음): 백본 `/home/linux/jw/models/Llama-3.1-8B/`, `data/name-that-llm/train.csv`, `data/open-pool/ntl_open_pool.parquet`(md5 `10d1c13b5a9f9a8c3c2cf64a1d4508b8`), `analysis_v4/oof_v4.npz`, `analysis_v10/oof_v10.npz`, `out/v11/H4/ntl_deb_v11h4_oof.npz`, `out/v12/H3/sim_runs.csv`, `out/v12/H6/stage2/ntl_lora_v12h6_8b_oof.npz`, `out/v14/H6/ntl_lora_v14h6_oof.npz`, `out/v14/H6/run/ntl_lora_v14h6_stage1_rows.npz`(Stage 1 표본 md5 대조).
- Stage 1 표본: H6과 같은 규칙(라벨당 2,500, seed 42, match_weight 비례 비복원, train 지문 정규화 같음 제외, train 프롬프트 id 행 16개 제외) → **44,984행, H6 표본 md5와 같음**(S2 확인).
- S2 탐침(design.md 3장): gradient checkpointing 켬, 실효 배치 8. 결과와 고르는 규칙은 design.md 3장 그대로 쓴다(S3도 시작 때 다시 재서 `run/probe.json`에 적고 규칙대로 고른다).
- fold: 반드시 `analysis_v4/oof_v4.npz`의 `fold`. 이 PC sklearn의 `StratifiedGroupKFold`는 Kaggle 분할과 다르다.
- 파이썬: `/home/linux/jw/venv-ntl/bin/python`. 저장소 `.venv`는 없다. 서버용 스크립트는 `PY=${PY:-.venv/bin/python}`로 써서 서버에서는 `.venv`, 이 PC에서는 `PY=/home/linux/jw/venv-ntl/bin/python`으로 돈다.
- GPU 상태: `/usr/lib/wsl/lib/nvidia-smi`. WSL은 GPU 메모리를 넘기면 OOM 대신 느려지므로 `set_per_process_memory_fraction`으로 10.5GiB 상한을 건다.
- 이 PC 평가는 **참고값**이다(H6·H20·H30·H35: OpenBLAS 차이로 R4 M2가 0.6431로 어긋남). 판정용 평가는 S2가 W팀장을 거쳐 서버에서 돌린다. 그래서 평가 스크립트가 이 PC에서 R4가 어긋나 멈추더라도, **판정 입력 줄(P0-1~4)은 R4 점검 앞에** 출력되게 만든다.

## 할 일

### 1단계 (CPU, GPU 쓰기 전)
1. `analysis_v14/H46_llama_l24/train_h46.py` (+ `run_h46_gpu.sh`): 모드 `p0`(design.md 4.1절: 탐침 → Stage 1 → Stage-1만 fold 0 로짓 → Stage 2 fold 0 시드 42 → 1042, 산출물 4.1절 표) / `main`·`h46s`(승인 뒤: 7장). 학습 점검 T1~T8(4.2절)을 로그에 적고 어긋나면 멈춘다. 멈춤 규칙 4.1-4.
2. `smoke_cpu.py`: 작은 무작위 Llama(config만, 4층·hidden 64 정도, CPU fp32, 양자화 없이 `nn.Linear`)로 `train_h46.py`의 경로를 짧게 돌린다: 층 자르기(keep = 3, 깊이 탭 자동 축소), LoRA 개수, 풀링 마스크(BOS·패딩 제외), 스텝 수 식, 체크포인트 이어 하기, fold 0 학습 행에 fold 0 지문 0개, 산출 npz 키·모양. "### H46 SMOKE 통과"를 출력한다.
3. `h46_p0_eval.py` + `run_h46_p0.sh`: 설계 5장 지표, 6.1절 R1~R5, 6.2절 판정 입력 줄(P0-1~4 참/거짓), 6.4절 참고 분기 표를 같은 코드로 다시 계산해 나란히. `--selftest`(R2: X = v9 사본 → Δ 정확히 0, R3: X = v4 4B → S2 값과 같음)를 먼저 돌린다. 결과 JSON `out/v14/H46/p0_eval.json`, 로그 `logs/h46_p0_eval.log`. 지문 원문은 출력하지 않는다.
4. 1단계 파일을 커밋·푸시한다(코드만).

### 2단계 (GPU P0, 이 PC, `nohup`)
- `run_h46_gpu.sh p0`를 `nohup`으로 돌린다. 로그 `out/v14/H46/h46_gpu.log`, 끝 표시 `== H46 P0 GPU DONE ==`, 실패는 Traceback 또는 `== H46 FAIL ==`.
- 처음 몇 분 안에: T1·T2·T3·T5·T6·T7, 탐침 선택, 예상 Stage 1 시간(> 7.0시간이면 멈춤)을 로그에서 확인한다. 어긋나면 바로 멈추고 S2에 알린다.
- 기다릴 때는 백그라운드 명령(예: `until grep -q "== H46 P0 GPU DONE ==\|== H46 FAIL ==\|Traceback" out/v14/H46/h46_gpu.log; do sleep 60; done`)을 쓴다. orca 메일 폴링은 하지 않는다.

### 3단계 (CPU 평가, 이 PC 참고값)
- `PY=/home/linux/jw/venv-ntl/bin/python bash analysis_v14/H46_llama_l24/run_h46_p0.sh`. 로그를 `logs/`에 남긴다.
- `analysis_v14/H46_llama_l24/result.md`에 숫자를 로그에서 그대로 옮긴다(판정은 쓰지 않음): P0-1~4 입력, 시드별 값, 오답 겹침, 참고 분기 표, Stage 1 곡선, 탐침 표, 시간(Stage 1·Stage 2 시드당 실측, 본 단계 추정), GPU 최대 메모리, `out/v14/H46/`의 파일 목록·크기·**md5**(특히 `h46_fold0_logits.npz`, `h46_gpu.json`), **서버로 옮길 파일 목록**과 서버에서 돌릴 명령(`bash analysis_v14/H46_llama_l24/run_h46_p0.sh`), 서버에 이미 있어야 하는 입력 목록, **삭제 후보와 크기**(Stage 1 체크포인트 등; 지우지 않는다).
- 코드·로그·result.md를 커밋·푸시한다.
- S2에 `worker_done`으로 보고한다(본문: P0-1~4 입력 숫자(이 PC 참고), 시드별, 시간, md5, 커밋 해시). **본 단계(5 fold)는 S2가 승인을 받아 따로 지시할 때만 한다.**

### 4단계 (본 단계, S2 지시가 있을 때만)
- 설계 7장. `train_h46.py main`·`h46s`, `h46_eval.py`, `sim_h46.py`, `run_h46.sh`(서버용). 이 PC 평가는 참고값.

## 보고
- 한국어. 숫자에는 그 양의 이름과 정의를 붙이고, 로그에서 그대로 옮긴다. 추측에는 "(추정)".
- 다른 가설 세션의 파일은 건드리지 않는다(H6·H20 파일은 읽기만). 하위 에이전트(Agent 도구)는 쓰지 않는다.
- 기존 파일 삭제는 하지 않는다. 삭제 후보와 크기를 result.md에 적는다.

Placement: this machine (local), the user named it.
