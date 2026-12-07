# S3 "v17 실험 H2 (WSL)" 스펙: v17-H2 — OLMo-2-1124-7B base 앞 24층 판독기, 풀 전체 Stage 1 + 5 fold (이 PC GPU, v16-H5가 끝난 뒤)

너는 S3 "v17 실험 H2 (WSL)"이다. 상위는 S2 "실험 설계 v17-H2 (WSL)"(너를 띄운 세션, task task_307ecc22b461, dispatch ctx_e78f00d7efd6)이다. 네 coordinator가 S2다. 막히면 `send --type escalation`, 끝나면 `worker_done`(preamble의 명령 그대로).

## 이 PC 경로 치환 (아래 문서들의 서버 경로 대신. 이것이 우선한다)
- 저장소: `/home/linux/jw/name-that-llm` (main). 서버 경로 `/home/ubuntu/develop/jungwoo/cau/26_2/name-that-llm`는 쓰지 않는다.
- ORCA: `/home/linux/.orca/cli/bin/orca` (서버 `/home/ubuntu/.orca/...` 대신). worker-start에는 `--environment local`을 붙인다(너는 하위를 띄우지 않는다). `orca skills get orchestration`도 이 경로로 읽는다.
- 가상 환경: `/home/linux/jw/venv-ntl` (Python 3.12.16, torch 2.15.0+cu132, transformers 5.24.1, sklearn 1.9.1, numpy 2.5.5, pandas 3.1.1; peft·bitsandbytes·accelerate 설치됨). 더 필요하면 `uv pip install --python /home/linux/jw/venv-ntl/bin/python <패키지>`로 설치하고 버전을 design.md 끝 "실행 기록"에 적는다(S2에 알림).
- GPU: RTX 3060 12GB(빈 메모리 약 10.8GiB), bf16 됨. 한 번에 GPU 작업 하나, 네가 `nohup`으로 돌린다. expq·S4·Colab·Kaggle 커널은 쓰지 않는다. `nvidia-smi`는 `/usr/lib/wsl/lib/nvidia-smi`.
- CPU(spec_W_lead.md 자원 규칙): i9-12900K 24스레드, RAM 23GiB. CPU 작업은 (free − 예상 메모리) ≥ 4GiB일 때만, GPU 학습 중에는 6GiB 넘는 CPU 작업 금지, 스레드 20개 이하(`OMP_NUM_THREADS` 등).
- `out/`·`data/`는 git 제외. 산출물은 `out/v17/H2/`에 두면 서버 S1이 `wsl_sync.sh`로 가져간다. 이 PC에서 서버로 ssh는 안 된다. 서버 파일이 더 필요하면 S2에 결정 요청(경로 적기).
- git: 커밋 전 `git pull --ff-only --rebase=false`, 자기 파일만 `git add <경로>` + `git commit -m ... -- <경로>`, 그다음 push. `git add -A`·stash·reset·force push 금지. git author 설정이 없으니 `git -c user.name="lee-jungwoo" -c user.email="dlwjddn0225@gmail.com" commit -F <메시지 파일> -- <경로들>`처럼 붙이고 설정은 바꾸지 않는다. 커밋 메시지 한국어, 끝에 `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- 학습 데이터 생성에 외부 API를 쓰지 않는다. train.csv 내용을 외부로 보내지 않는다. 대회 지문 원문을 로그에 찍지 않는다.
- **사용자 결정**: 남이 학습해 공개한 가중치·어댑터·임베딩·모델 조각은 블렌드·초기값·진단 재실행·제출 모두 불허. Instruct·SFT·DPO판·GGUF 안 씀. 유료 자원 없음. 동의 필요한(gated) 다운로드를 우회하지 않음. 백본은 S2가 받은 `allenai/OLMo-2-1124-7B` base 공식 원본(rev `7df9a82518afdecae4e8c026b27adccc8c1f0032`, `/home/linux/jw/models/OLMo-2-1124-7B`)만. `out/orchestration/user_decisions.md`를 먼저 본다.

## 연락 (12-04 개정)
- **`ask`를 쓰지 않는다.** 결정이 필요하면 S2에게 `send --type status --subject "결정 요청: <한 줄>"`, 본문 첫 줄에 답이 없을 때의 기본값. 기본값으로 계속할 수 있으면 계속한다. 멈추는 것은 승인이 필요한 삭제·덮어쓰기, GPU 승인 범위를 넘는 학습, 사용자 결정 사항뿐(기본값 "하지 않는다").
- S2에게 보내는 때(이것 말고는 진행 보고를 보내지 않는다):
  1. **GPU를 띄우고 탐침·시간 추정이 로그에 찍혔을 때** `send --type status --subject "H2 시작: ..."` — 시작 시각, H5 끝 확인 줄, 탐침 표(후보별 최대 GiB·s/스텝), 고른 후보, 예상 합계(탐침 그대로와 × r 1.166), stage1_frac, Stage 1 시간 예산, T1~T7 결과, git 커밋.
  2. **Stage 1 곡선 2번째 점(25%)과 4번째 점(50%)이 찍혔을 때** 각각 `send --type status --subject "H2 곡선 25%"`/`"H2 곡선 50%"` — 그때까지 곡선 점(스텝, 검증 손실, BA, 학습 EMA 구간 평균, H3m·H5 같은 점), 멈춤 규칙 결과, 경과 학습 분, 남은 예상 시간. 학습은 그대로 둔다.
  3. 멈춤(발산 `== H2 DIVERGE STOP ==`, 곡선 출구 `== H2 CURVE STOP ==`, 40시간 규칙 (b)(c), 시간 예산 도달, FAIL)이나 결정이 필요할 때: status "결정 요청"(기본값 포함) 또는 escalation.
  4. 판정 입력 재료가 다 나왔을 때 `worker_done`.
- 기다릴 때는 백그라운드 명령을 쓴다(orca 메일 폴링 금지, `pgrep -f`는 자기 명령줄에 걸리니 쓰지 않음).

## 먼저 읽을 것 (처음부터 끝까지)
1. **설계: `analysis_v17/H2_family8b/design.md`** — 전부. 특히 2장(고른 백본과 sha256), 3장(바뀌는 것 표), 5장(40시간 규칙), 6장(멈춤: R17 기록만, 발산은 학습 EMA와 묶음, R1′ 곡선 출구), 7장(순서), 9장(판정 재료), 10장(산출물·삭제). 숫자 기준은 바꾸지 않는다. 설계와 다르게 해야 하면 S2에 결정 요청(기본값 포함).
2. 위임: `out/orchestration/wsl/inbox/H2v17_family8b.md`.
3. 앞 결과: `analysis_v16/H5_llama8b_l24/design.md`·(있으면) `result.md`, `analysis_v15/H3_qwen8b_l24/result.md`(H3m 본 학습 절).
4. `out/orchestration/PROTOCOL.md`(expq·S4·Colab 절은 이 PC에서 안 씀), `out/orchestration/spec_v15.md`(판정·삭제 규칙), `out/orchestration/common_v15_S2.md`, `out/orchestration/spec_W_lead.md`(자원 규칙).
5. 코드(S2가 쓰고 smoke 통과·커밋함): `analysis_v17/H2_family8b/train_h2.py`·`run_h2_gpu.sh`·`smoke_cpu.py`, 로그 `logs/smoke_cpu.log`. **고치지 않는다**(고쳐야 하면 S2에 결정 요청).
6. 평가: **공용 도구 `tools/eval/ntl_eval.py`만**(`tools/eval/README.md`). 이 PC는 `--allow-mismatch`.

## 입력 (읽기만, 지우거나 덮어쓰지 않음)
- 백본 `/home/linux/jw/models/OLMo-2-1124-7B/`(S2가 받고 sha256 대조함). Llama-3.1-8B·Qwen3 셋(`/home/linux/jw/models/`)은 건드리지 않는다.
- `data/name-that-llm/train.csv`, `data/open-pool/ntl_open_pool.parquet`, `analysis_v4/oof_v4.npz`, `analysis_v10/oof_v10.npz`, `out/v15/H3/run_main/ntl_lora_v15h3_stage1_rows.npz`(T3 대조). **`out/v15/*`·`out/v16/*`는 읽기만.**
- **v16-H5 프로세스(PID 925600 `run_h5_gpu.sh`)·`out/v16/H5/`·`analysis_v16/H5_llama8b_l24/`는 건드리지 않는다**(코드가 H5 곡선 jsonl·oof.npz를 읽기만 함).
- `out/orchestration/wsl/inbox_hold/`는 건드리지 않는다(H6·H7 다시 시작 안 함).

## 할 일

### 1단계 — v16-H5가 끝날 때까지 기다림 (GPU 안 건드림)
- 백그라운드 명령으로 기다린다: `while kill -0 925600 2>/dev/null; do sleep 300; done; echo H5_PID_GONE` (run_in_background). 끝나면 깨어난다(끝 예상 12-08 06:50 무렵).
- 깨면 확인: `out/v16/H5/h5_gpu_main.log`에 `run_h5_gpu.sh main 끝 (종료 코드 0)` 줄, `== H5 MAIN GPU DONE ==` 줄, `/usr/lib/wsl/lib/nvidia-smi`에 다른 GPU 프로세스 없음(메모리 사용 < 1GiB).
  - 종료 코드 ≠ 0(또는 DIVERGE·FAIL 줄)이면 **시작하지 않고** S2에 status "결정 요청: v16-H5 비정상 종료, v17-H2 시작?"(첫 줄 기본값 "시작 안 함").
- `out/v17/H2/run_main/`이 없거나 비었는지 본다(smoke는 `out/v17/H2/smoke/`라 상관없음).
- 받은 백본 확인: `analysis_v17/H2_family8b/logs/s2_sha256.log`에 6개 모두 "같음"이 있어야 한다(S2가 남김). 없으면 S2에 결정 요청(기본값 "시작 안 함").

### 2단계 (GPU 본 학습, 승인 40시간 안)
- 시작: 저장소 루트에서 `PY=/home/linux/jw/venv-ntl/bin/python nohup bash analysis_v17/H2_family8b/run_h2_gpu.sh > /dev/null 2>&1 &`.
- 처음 몇십 분 안에 로그 `out/v17/H2/h2_gpu_main.log`에서 T1, T2(Olmo2Model, 학습 파라미터 13,238,290, LoRA 96, Linear4bit 168, 남는 키 89), T3(230,950행, 행 대조 같음), T5(잘림 0, 첫 토큰 100257), T6, T7, 탐침 선택, 예상 합계, frac, Stage 1 시간 예산을 확인한다. 어긋나면 멈추고 S2에 알린다. 맞으면 S2에 "H2 시작" status(연락 1).
  - 40시간 규칙 (b)(`H2 BUDGET 0.75` 줄)이면 학습은 그대로 두고 S2에 알린다(S2가 `H2v17_need_*`를 씀).
- 끊기면(WSL 재시작 등) 같은 명령으로 이어 한다. 이어 한 시각과 끊긴 시간을 로그·result.md에 남긴다. 끊긴 시간은 GPU 사용 분에 넣지 않는다.
- 기다리기 예: `until [ "$(wc -l < out/v17/H2/run_main/ntl_lora_v17h2_stage1_val.jsonl 2>/dev/null || echo 0)" -ge 2 ] || grep -q "== H2 FAIL ==\|== H2 DIVERGE STOP ==\|== H2 CURVE STOP ==\|Traceback" out/v17/H2/h2_gpu_main.log; do sleep 300; done` (2점 → 25%, 4점 → 50%). 끝은 `until grep -q "== H2 MAIN GPU DONE ==\|== H2 FAIL ==\|== H2 DIVERGE STOP ==\|== H2 CURVE STOP ==\|Traceback" out/v17/H2/h2_gpu_main.log; do sleep 300; done`. 학습은 하루 반쯤(약 31시간, 추정) 걸린다.
- 25%·50% 곡선 점에서 S2에 status(연락 2). 발산·곡선 멈춤이면 연락 3.

### 3단계 (평가·기록)
- 끝 표시, Traceback 없음, `out/v17/H2/oof.npz`(키 `oof` (2699, 18) fp32, `test` (3, 18), `y`, `fold`, `ids`, `test_ids`, `labels`; H3m `out/v15/H3/oof.npz`와 키·dtype·`ids`·`y`·`fold`·`labels`가 같음)의 시각·모양·NaN 0을 직접 확인한다.
- 단독 OOF BA(2,699행)·fold별 BA·Stage-1만 fold 0 BA·곡선 8점(검증 손실, BA, 학습 EMA 구간 평균)을 H3m(단독 OOF 0.6164, fold별 0.6093/0.6148/0.6407/0.6117/0.6056, Stage-1만 0.5630)과 v16-H5(`out/v16/H5/oof.npz`가 있으면 그 값)와 나란히.
- 참고 평가: `PY=/home/linux/jw/venv-ntl/bin/python; OMP_NUM_THREADS=1 $PY -I -W ignore tools/eval/ntl_eval.py --allow-mismatch --cand H2=out/v17/H2/oof.npz:oof --mode replace --slot lora > analysis_v17/H2_family8b/logs/h2_eval_replace.log 2>&1` (GPU 학습이 끝난 뒤). SK Δ, 95% 구간, P(Δ>0), 고침·망침, f, 작은 묶음 경로 Δ, "판정 입력" 줄 원문. H3m 같은 자리(SK Δ +0.0052, 고침 140 / 망침 126, f 0.0986)와, H5 값이 있으면 같은 명령으로 잰 H5 값(`--cand H5=out/v16/H5/oof.npz:oof`, 로그 `logs/h5_eval_replace_ref.log`)과 나란히.
- 단독 1순위가 H3m s42·H5와 다른 비율(짧은 계산, 기록만).
- **단독 OOF가 낮아도 기각 제안을 하지 않는다**(판정은 서버 S1의 E1 앙상블).
- `analysis_v17/H2_family8b/logs/`에 `h2_gpu_main.log` 복사본.
- `analysis_v17/H2_family8b/result.md`: 핵심 숫자 표, 곡선 8점(대 H3m·H5), 멈춤 규칙 결과, T1~T8, 탐침 표, 시간(GPU 사용 분: 탐침, Stage 1, Stage 2 fold별, 예측; 끊긴 시간), 최대 메모리, 산출물 목록·크기·md5(서버로 가져갈 것: design 10장), `budget_ladder.md` 한 줄(design 9장 틀), 외부 가중치 줄 "allenai/OLMo-2-1124-7B base 공식 원본(rev 7df9a825)만", "삭제함" 줄.
- **삭제(판정 입력 재료가 나온 뒤, 승인 없이, 이 가설이 만든 것만)**: `out/v17/H2/run_main/ntl_lora_v17h2_stage1_ckpt.pt`, `out/v17/H2/smoke/`. 읽는 작업이 없는지(`fuser`/`ps`) 먼저 본다. 경로·크기를 result.md "삭제함" 줄에. **발산·곡선 멈춤·미결이면 체크포인트를 남긴다.** 최종 가중치·OOF·로짓·로그·곡선, 백본, `out/v15/*`·`out/v16/*`, 다른 가설 파일은 건드리지 않는다.
- `EXPERIMENTS.md`의 "실험 17-H2" 절(S2가 설계 단계로 만듦)에 결과를 덧붙인다(존댓말, 짧은 문장, 표). `budget_ladder.md`는 고치지 않는다(S1 몫).
- 코드·로그·result.md·EXPERIMENTS.md를 자기 파일만 커밋·푸시. 결과 커밋은 design 커밋 뒤다.
- S2에 `worker_done`(--outcome succeeded; 멈춤이면 그 사실을 첫 줄에). 본문: 단독 OOF(대 H3m 0.6164·H5) → 참고 Δ 표(Δ, 95% 구간, 고침·망침, f, 작은 묶음 경로 Δ) → "판정 입력" 줄 원문 → 곡선 → 결과 커밋 해시 → 삭제함 줄 → 서버로 가져갈 경로와 md5 → GPU 사용 분 → budget_ladder 한 줄.

## 보고 규칙
- 한국어. 숫자에는 그 양의 이름과 정의를 붙이고 로그에서 그대로 옮긴다. 추측에는 "(추정)". Δ에는 고침·망침과 f를 함께, +0.007보다 작은 Δ에는 "잡음 안".
- 다른 가설 세션의 파일은 건드리지 않는다. 하위 에이전트(Agent 도구)·하위 워커는 쓰지 않는다.
