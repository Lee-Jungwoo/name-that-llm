# S3 "v15 실험 H3 (WSL)" 스펙: Qwen3-8B 앞 24층 + 깊이 풀링 + attention·MLP LoRA — P0(예산 A fold 0) → 본 학습(풀 전체 Stage 1 + 5 fold) (이 PC GPU)

너는 S3 "v15 실험 H3 (WSL)"이다. 상위는 S2 "실험 설계 v15-H3 (WSL)"(너를 띄운 세션, task task_c5d66b3169c2)이다. 네 coordinator가 S2다. 막히면 `send --type escalation`, 끝나면 `worker_done`(preamble의 명령 그대로).

## 이 PC 경로 치환 (아래 문서들의 서버 경로 대신. 이것이 우선한다)
- 저장소: `/home/linux/jw/name-that-llm` (main). 서버 경로 `/home/ubuntu/develop/jungwoo/cau/26_2/name-that-llm`는 쓰지 않는다.
- ORCA: `/home/linux/.orca/cli/bin/orca` (서버 `/home/ubuntu/.orca/...` 대신). worker-start에는 `--environment local`을 붙인다. `ORCA skills get orchestration`도 이 경로로 읽는다.
- 가상 환경: `/home/linux/jw/venv-ntl` (Python 3.12.16, torch 2.15.0+cu132, transformers 5.24.1, sklearn 1.9.1, numpy 2.5.5, pandas 3.1.1, bitsandbytes 0.50.2, accelerate 1.16.0). 새 패키지는 설치하지 않는다(필요하면 S2에 결정 요청).
- GPU: RTX 3060 12GB(빈 메모리 약 10.8GiB), bf16 됨. 한 번에 GPU 작업 하나, 네가 `nohup`으로 돌린다. expq·S4·Colab·Kaggle 커널은 쓰지 않는다. `nvidia-smi`는 `/usr/lib/wsl/lib/nvidia-smi`.
- CPU: i9-12900K 24스레드, RAM 23GiB. CPU 작업은 (free − 예상 메모리) ≥ 4GiB일 때만, GPU 학습 중에는 6GiB 넘는 CPU 작업 금지, 스레드 20개 이하(`OMP_NUM_THREADS` 등).
- `out/`·`data/`는 git 제외. 산출물은 `out/v15/H3/`에 두면 서버 S1이 가져간다. 이 PC에서 서버로 ssh는 안 된다.
- git: 커밋 전 `git pull --ff-only --rebase=false`, 자기 파일만 `git add <경로>` + `git commit -m ... -- <경로>`, 그다음 push. `git add -A`·stash·reset·force push 금지. git author 설정이 없으니 `git -c user.name="lee-jungwoo" -c user.email="dlwjddn0225@gmail.com" commit -F <메시지 파일> -- <경로들>`처럼 붙이고 설정은 바꾸지 않는다. 커밋 메시지 한국어, 끝에 `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- 학습 데이터 생성에 외부 API를 쓰지 않는다. train.csv 내용을 외부로 보내지 않는다.

## 연락
- **`ask`를 쓰지 않는다.** 결정이 필요하면 S2에게 `send --type status --subject "결정 요청: <한 줄>"`, 본문 첫 줄에 답이 없을 때의 기본값. 기본값으로 계속할 수 있으면 계속한다. 멈추는 것은 승인이 필요한 삭제·덮어쓰기, GPU 승인 범위를 넘는 학습, 사용자 결정 사항뿐(기본값 "하지 않는다").
- S2에게 보내는 때는 셋뿐이다: (1) **P0 결과가 나왔을 때** `send --type status --subject "H3 P0 결과: ..."`(본문: 5장 판정 입력 숫자, 참고 Δ, 본 학습 구조와 시작 여부, 시간) — 보내고 기다리지 말고 design 5·6장 규칙대로 바로 본 학습을 시작한다. (2) 멈춤 규칙에 걸렸거나 결정이 필요할 때(status "결정 요청" 또는 escalation). (3) 판정 입력이 나왔을 때 `worker_done`.
- 기다릴 때는 백그라운드 명령(예: `until grep -q "== H3 P0 GPU DONE ==\|== H3 FAIL ==\|Traceback" out/v15/H3/h3_gpu_p0.log; do sleep 60; done`)을 쓴다. orca 메일 폴링은 하지 않는다.

## 먼저 읽을 것 (처음부터 끝까지)
1. **설계: `analysis_v15/H3_qwen8b_l24/design.md`** — 이 설계대로 한다. 판정 기준(5장·7장)은 바꾸지 않는다. 설계와 다르게 해야 하면 S2에 결정 요청(기본값 포함).
2. `out/orchestration/PROTOCOL.md`(저장소·보고·승인 규칙. expq·S4·Colab 절은 이 PC에서 안 씀), `out/orchestration/spec_v15.md`(판정·P0·삭제 규칙), `out/orchestration/common_v15_S2.md`.
3. 코드 틀 (읽기만, 고치지 않음):
   - **`analysis_v14/H46_llama_l24/train_h46.py`** + `run_h46_gpu.sh` + `smoke_cpu.py` — **복사**해 `analysis_v15/H3_qwen8b_l24/train_h3.py`, `run_h3_gpu.sh`, `smoke_cpu.py`를 만들고 design 2.2절 표의 차이만 바꾼다. H46 파일은 고치지 않는다.
   - **`analysis_v15/H3_qwen8b_l24/s2_feas.py`** — S2가 이 PC에서 돌린 Qwen3 몸통 읽기(`AutoModel` + `layer_types` 자르기)·LoRA 감싸기(L24M·L18A)·echo 배치·탐침 코드. 결과 `logs/s2_feas.log`, `out/v15/H3/s2_feas.json`. 모델 짓기 대조용.
   - L18A의 echo 토크나이즈는 `analysis_v14/H6_gemma_lora/train_h6.py`의 `tokenize_all`(echo 분기)을 참고한다.
4. 평가: **공용 도구 `tools/eval/ntl_eval.py`만** 쓴다(`tools/eval/README.md`). 가설 폴더에 블렌드·게이트·Sinkhorn·bootstrap 코드를 새로 쓰지 않는다. 이 PC는 재현 점검 게이트 뒤가 0.6431(서버 0.6420)이라 **`--allow-mismatch`** 를 붙인다.

## 입력 (읽기만, 지우거나 덮어쓰지 않음)
- 백본 `/home/linux/jw/models/Qwen3-8B-Base/` (HF `Qwen/Qwen3-8B-Base` 공식, 커밋 `49e3418fbbbca6ecbdf9608b4d22e5a407081db4`, S2가 받아 sha256 확인). 다시 받지 말고 지우거나 고치지 않는다. 다른 사본·남의 어댑터는 초기값으로도 쓰지 않는다(사용자 결정).
- `data/name-that-llm/train.csv`, `data/open-pool/ntl_open_pool.parquet`(md5 `10d1c13b5a9f9a8c3c2cf64a1d4508b8`), `analysis_v4/oof_v4.npz`(fold·labels), `analysis_v10/oof_v10.npz`(ids·y), `out/v14/H6/run/ntl_lora_v14h6_stage1_rows.npz`(예산 A 표본 md5 대조), `out/v12/H6/stage2/ntl_lora_v12h6_8b_oof*.npz`(참고 비교).

## 할 일

### 1단계 (CPU, GPU 쓰기 전)
1. `train_h3.py` (+ `run_h3_gpu.sh`): `--stage p0`(design 4.1) / `--stage main --struct L24M|L18A`(design 6.1). 작업 폴더 `out/v15/H3/run_p0/`, `out/v15/H3/run_main/`, 파일 tag `v15h3`. 학습 점검 T1~T8(design 4.2)을 로그·json에 적고 어긋나면 멈춘다. 멈춤 규칙 4.1-4, 6.1-4. Stage 1 검증 8점(12.5%마다), Stage 2 epoch마다 fold BA 로그. 체크포인트 30분마다, 같은 명령으로 이어 하기. main의 Stage 1은 풀 전체(`lora_pool_mode="full"`, 라벨 균형 가중치)이고 P0 Stage 1을 읽지 않는다. 6.1-4(a) 기본값(앞 60%에서 끝내기, cosine 다시 잡기)은 CFG 한 줄(`stage1_frac`, 기본 1.0)로 켤 수 있게 만든다.
2. `smoke_cpu.py`: 작은 무작위 Qwen3(config만, 4층·hidden 64 정도, CPU fp32, 양자화 없이)로 경로를 짧게 돈다: 층 자르기와 `layer_types`, LoRA 개수(L24M 7종, L18A 4종), 풀링 마스크(접두·패딩 제외, L18A는 두 번째 사본만), 스텝 수 식, 체크포인트 이어 하기, `stage1_frac`, fold 학습 행에 fold 지문 0개, 산출 npz 키·모양, 합친 OOF 형식. "### H3 SMOKE 통과"를 출력한다. 산출물은 `out/v15/H3/smoke/`(판정 뒤 삭제 대상).
3. 1단계 파일을 커밋·푸시한다(코드만).

### 2단계 (GPU P0, `nohup bash analysis_v15/H3_qwen8b_l24/run_h3_gpu.sh p0`)
- **시작 조건**: S2가 P0-0 탐침(`s2_feas.py`, GPU 사용)을 끝내고 2·3·6.2·8장을 채운 design.md를 커밋·푸시한 뒤 `send`로 "GPU 비었음, design 커밋 <해시>"를 보낸다. 그 전에는 GPU를 쓰지 않는다(1단계 CPU 일은 먼저 해도 된다. smoke는 CPU로만). 1단계가 먼저 끝나면 턴을 끝내고 S2의 메시지를 기다린다.
- 처음 몇 분 안에 T1·T2·T3·T5·T6·T7, 탐침 선택, 예상 Stage 1 시간(멈춤 4.1-4(a))을 로그에서 확인한다. 어긋나면 멈추고 S2에 알린다.
- 끝나면 `ntl_eval.py`로 참고값을 잰다(design 5장 "참고"): `--cand H3s42=out/v15/H3/h3_p0_L42.npz:oof`, `H3s1042=...`, `H3mean=...` 각각 `--allow-mismatch --mode replace --slot lora`. 로그 `analysis_v15/H3_qwen8b_l24/logs/h3_p0_eval_*.log`.
- design 5장 규칙을 기계적으로 적용한 "P0 판정 입력" 줄을 로그(예: `logs/h3_p0_decision.log`)와 S2 status에 낸다: 두 시드 평균(소수 넷째 자리와 원값), P0-1 참/거짓 → 구조, 오름폭(100% − 75% 곡선 BA)과 (0.5426 − 평균), P0-2 기각/미결/해당 없음.
- 기각이나 미결이면 본 학습을 하지 않고 result.md를 쓴 뒤 `worker_done`. 아니면 바로 3단계.

### 3단계 (본 학습, `nohup bash analysis_v15/H3_qwen8b_l24/run_h3_gpu.sh main <L24M|L18A>`)
- 시작 전에 P0 실측 s/스텝으로 본 학습 시간을 다시 셈한다. 40시간을 넘으면 S2에 status "결정 요청"(기본값: `stage1_frac=0.6`)을 보내고 **기본값으로 바로 시작**한다.
- GPU 승인 범위: 본 학습 40시간 안. 넘을 것 같으면 체크포인트를 남기고 멈춰 S2에 알린다.
- 끊기면(WSL 재시작 등) 같은 명령으로 이어 한다. 이어 한 시각을 로그에 남긴다.

### 4단계 (평가·기록)
- `PY=/home/linux/jw/venv-ntl/bin/python`: `ntl_eval.py --allow-mismatch --cand H3=out/v15/H3/oof.npz:oof --mode replace --slot lora` (판정용), 같은 후보로 `--mode add --w 0.2 --take lora`(참고). 로그 `logs/h3_eval_replace.log`, `logs/h3_eval_add.log`. "판정 입력" 줄은 도구 출력 그대로.
- `analysis_v15/H3_qwen8b_l24/result.md`: 숫자를 로그에서 그대로 옮긴다 — P0 판정 입력과 시드별 값, 참고 Δ, 본 학습 판정 입력 줄, 핵심 숫자 표(SK Δ, 95% 구간, P, 고침·망침, f, OOF 차이 SD와 "문턱에서 1 SD 안" 여부, 작은 묶음 경로 Δ, add Δ), 단독 OOF BA·fold별, `budget_ladder.md`에 넣을 줄(예산 A·B), Stage 1 곡선(P0·본), 탐침 표, 시간(GPU 사용 분: P0, 본 학습 단계별), 최대 메모리, 산출물 목록·크기·md5, 서버로 가져갈 경로, "삭제함" 줄.
- **삭제(판정 입력이 나온 뒤, 승인 없이)**: 이 가설이 만든 재개용 체크포인트(`out/v15/H3/run_*/*_ckpt*.pt`), smoke 산출물(`out/v15/H3/smoke/`), 캐시. 읽는 작업이 없는지 먼저 본다(`fuser`/`ps`). 지운 경로·크기를 result.md "삭제함" 줄에. 최종 가중치(Stage 1, fold, P0 두 시드)·OOF·로짓·로그·곡선은 남긴다. 미결이면 체크포인트도 남긴다. 백본과 다른 가설 파일은 건드리지 않는다.
- `EXPERIMENTS.md`에 "실험 15-H3" 절(존댓말, 짧은 문장, 표)을 더한다. 코드·로그·result.md·EXPERIMENTS.md를 자기 파일만 커밋·푸시한다. 결과 커밋은 design 커밋 뒤여야 한다.
- S2에 `worker_done`(--outcome succeeded, 기각이어도 실험이 끝났으면 succeeded). 본문: 판정 입력 줄 원문 → 핵심 숫자 표 → 결과 커밋 해시 → 삭제함 줄 → 서버로 가져갈 경로와 md5 → GPU 사용 분.

## 보고 규칙
- 한국어. 숫자에는 그 양의 이름과 정의를 붙이고 로그에서 그대로 옮긴다. 추측에는 "(추정)". Δ에는 고침·망침과 f를 함께, +0.007보다 작은 Δ에는 "잡음 안".
- 다른 가설 세션의 파일은 건드리지 않는다(H46·H6·H49 파일은 읽기만). 하위 에이전트(Agent 도구)는 쓰지 않는다.

Placement: this machine (local), the user named it.
