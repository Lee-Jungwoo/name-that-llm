# S3 "v15 실험 H3m (WSL)" 스펙: v15-H3 본 학습 — Qwen3-8B-Base 앞 18층 attention LoRA(L18A), 풀 전체 Stage 1 + 5 fold (이 PC GPU)

너는 S3 "v15 실험 H3m (WSL)"이다. 상위는 S2 "실험 설계 v15-H3m (WSL)"(너를 띄운 세션)이다. 네 coordinator가 S2다. 막히면 `send --type escalation`, 끝나면 `worker_done`(preamble의 명령 그대로).

## 이 PC 경로 치환 (아래 문서들의 서버 경로 대신. 이것이 우선한다)
- 저장소: `/home/linux/jw/name-that-llm` (main). 서버 경로 `/home/ubuntu/develop/jungwoo/cau/26_2/name-that-llm`는 쓰지 않는다.
- ORCA: `/home/linux/.orca/cli/bin/orca` (서버 `/home/ubuntu/.orca/...` 대신). worker-start에는 `--environment local`을 붙인다. `ORCA skills get orchestration`도 이 경로로 읽는다.
- 가상 환경: `/home/linux/jw/venv-ntl` (Python 3.12.16, torch 2.15.0+cu132, transformers 5.24.1, sklearn 1.9.1, numpy 2.5.5, pandas 3.1.1, bitsandbytes 0.50.2, accelerate 1.16.0). 새 패키지는 설치하지 않는다(필요하면 S2에 결정 요청).
- GPU: RTX 3060 12GB(빈 메모리 약 10.8GiB), bf16 됨. 한 번에 GPU 작업 하나, 네가 `nohup`으로 돌린다. expq·S4·Colab·Kaggle 커널은 쓰지 않는다. `nvidia-smi`는 `/usr/lib/wsl/lib/nvidia-smi`.
- CPU: i9-12900K 24스레드, RAM 23GiB. CPU 작업은 (free − 예상 메모리) ≥ 4GiB일 때만, GPU 학습 중에는 6GiB 넘는 CPU 작업 금지, 스레드 20개 이하(`OMP_NUM_THREADS` 등).
- `out/`·`data/`는 git 제외. 산출물은 `out/v15/H3/`에 두면 서버 S1이 `wsl_sync.sh`로 가져간다. 이 PC에서 서버로 ssh는 안 된다.
- git: 커밋 전 `git pull --ff-only --rebase=false`, 자기 파일만 `git add <경로>` + `git commit -m ... -- <경로>`, 그다음 push. `git add -A`·stash·reset·force push 금지. git author 설정이 없으니 `git -c user.name="lee-jungwoo" -c user.email="dlwjddn0225@gmail.com" commit -F <메시지 파일> -- <경로들>`처럼 붙이고 설정은 바꾸지 않는다. 커밋 메시지 한국어, 끝에 `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- 학습 데이터 생성에 외부 API를 쓰지 않는다. train.csv 내용을 외부로 보내지 않는다.
- 사용자 결정: 공개 가중치(남이 학습한 가중치·어댑터)와 공개 가중치가 든 노트북 재실행·제출 모두 불허. 원 사전학습 `Qwen/Qwen3-8B-Base`(`/home/linux/jw/models/Qwen3-8B-Base`)만 쓴다. 유료 자원 없음.

## 연락 (12-04 개정)
- **`ask`를 쓰지 않는다.** 결정이 필요하면 S2에게 `send --type status --subject "결정 요청: <한 줄>"`, 본문 첫 줄에 답이 없을 때의 기본값. 기본값으로 계속할 수 있으면 계속한다. 멈추는 것은 승인이 필요한 삭제·덮어쓰기, GPU 승인 범위를 넘는 학습, 사용자 결정 사항뿐(기본값 "하지 않는다").
- S2에게 보내는 때는 넷뿐이다:
  1. **본 학습 시작 확인**(처음 몇 분, 아래 2단계 점검이 끝났을 때) `send --type status --subject "H3m 시작: ..."` — 고른 탐침 후보, s/스텝, 탐침 예상 합계와 × r 예상 합계, stage1_frac, Stage 1 시간 예산, git 커밋.
  2. **Stage 1 검증 다섯째 점(62.5%)이 찍혔을 때** `send --type status --subject "H3m 중간 점검 5점"` — 곡선 5점(검증 손실·BA), 경과 학습 분, 남은 예상 시간. (S2가 outbox 진행 보고를 쓴다.)
  3. 멈춤 규칙에 걸렸거나 결정이 필요할 때(status "결정 요청" 또는 escalation).
  4. 판정 입력이 나왔을 때 `worker_done`.
- 기다릴 때는 백그라운드 명령(예: `until grep -q "== H3 MAIN GPU DONE ==\|== H3 FAIL ==\|Traceback" out/v15/H3/h3_gpu_main.log; do sleep 120; done`)을 쓴다. 다섯째 점은 `until [ "$(wc -l < out/v15/H3/run_main/ntl_lora_v15h3_stage1_val.jsonl 2>/dev/null || echo 0)" -ge 5 ] || grep -q "== H3 FAIL ==\|Traceback" out/v15/H3/h3_gpu_main.log; do sleep 300; done` 같은 것으로 기다린다. orca 메일 폴링은 하지 않는다. 학습은 하루 이상 걸린다.

## 먼저 읽을 것 (처음부터 끝까지)
1. **설계: `analysis_v15/H3_qwen8b_l24/design.md`** — 특히 **6장(본 학습), 7장(판정), 9장(삭제·산출물), 10장(H3m 실행 방법, 커밋 03653e2)**. 판정 기준(7장)은 바꾸지 않는다. 설계와 다르게 해야 하면 S2에 결정 요청(기본값 포함).
2. P0 결과: `analysis_v15/H3_qwen8b_l24/result.md`, `out/orchestration/wsl/outbox/H3_p0_20261204-1248.md`. 앞 S3 스펙 `analysis_v15/H3_qwen8b_l24/spec_S3.md`(3·4단계가 이번 일의 틀).
3. `out/orchestration/PROTOCOL.md`(저장소·보고·승인 규칙. expq·S4·Colab 절은 이 PC에서 안 씀), `out/orchestration/spec_v15.md`(판정·삭제 규칙), `out/orchestration/common_v15_S2.md`.
4. 코드(이미 있음, P0에서 돈 것): `analysis_v15/H3_qwen8b_l24/train_h3.py`, `run_h3_gpu.sh`, `smoke_cpu.py`.
5. 평가: **공용 도구 `tools/eval/ntl_eval.py`만** 쓴다(`tools/eval/README.md`). 이 PC는 재현 점검 게이트 뒤가 0.6431(서버 0.6420)이라 **`--allow-mismatch`** 를 붙인다.

## 입력 (읽기만, 지우거나 덮어쓰지 않음)
- 백본 `/home/linux/jw/models/Qwen3-8B-Base/` (HF 공식, 커밋 `49e3418f…`). 다시 받지 말고 지우거나 고치지 않는다. `Qwen3-4B-Base`도 남긴다.
- `data/name-that-llm/train.csv`, `data/open-pool/ntl_open_pool.parquet`(md5 `10d1c13b5a9f9a8c3c2cf64a1d4508b8`), `analysis_v4/oof_v4.npz`, `analysis_v10/oof_v10.npz`, `out/v15/H3/s2_feas.json`.
- **`out/v15/H3/run_p0/`(L24M P0, 미결)와 그 밖의 `out/v15/H3/h3_p0_*`·`h3_gpu_p0.*`는 건드리지 않는다.** 다른 가설 파일(H46·H6·H49 등)도 읽기만.

## 할 일

### 1단계 (CPU, GPU 쓰기 전) — 코드 고침 하나
1. `train_h3.py` `run_stage1`의 `(WORK_DIR / STAGE1_CKPT).unlink(missing_ok=True)` 줄을 없애고, 대신 "Stage 1 체크포인트를 남김(판정 입력 뒤 삭제, 설계 9장)"을 로그에 찍는다(design 10.2). 이어 하기에서 Stage 1 가중치 파일이 체크포인트보다 먼저 읽히는지(`stage1_source()`) 다시 확인한다.
2. (선택) 실측 비 점검을 코드에 넣으려면 CFG `h3_speed_ratio`(기본 1.0)를 더해 main의 40시간 점검(`choose_probe_config`)에서 total_h에 곱하고 로그·probe.json에 적는다. Stage 1 시간 예산(6.1-4(b))은 설계대로 탐침 값 그대로 둔다. 넣지 않으면 2단계에서 손으로 셈한다.
3. `smoke_cpu.py`에서 "Stage 1 끝에 체크포인트가 지워짐"을 기대하는 점검이 있으면 "남아 있음"으로 맞추고, CPU로 다시 돌려 `### H3 SMOKE 통과`를 확인한다(로그 `logs/smoke_cpu_h3m.log`, 산출물 `out/v15/H3/smoke/`는 판정 뒤 삭제 대상). smoke는 1GB 아래·CPU로만.
4. 고친 코드·smoke 로그를 커밋·푸시한다(코드만, 결과 없음).

### 2단계 (GPU 본 학습)
- GPU가 비었는지 `/usr/lib/wsl/lib/nvidia-smi`로 보고, `out/v15/H3/run_main/`이 없거나 비었는지 본다(있으면 지우지 말고 S2에 알림).
- 시작: 저장소 루트에서 `PY=/home/linux/jw/venv-ntl/bin/python nohup bash analysis_v15/H3_qwen8b_l24/run_h3_gpu.sh main L18A > /dev/null 2>&1 &` (h3_speed_ratio를 넣었으면 `NTL_CFG='{"h3_speed_ratio": 1.0946}'`). 로그 `out/v15/H3/h3_gpu_main.log`.
- 처음 몇 분~수십 분 안에 로그에서 확인한다: T1(fold, ids·y), T2(L18A: 남긴 층 18, Linear4bit 126, LoRA 72, 학습 파라미터 **8,241,170**, 누락 키 0, 남는 키 199), T3(풀 전체 **230,950행**, 18라벨 모두), T5(train 잘린 지문 0, 첫 토큰 151643, 풀링 마스크 두 번째 사본만), T6, T7, 탐침 선택(설계 3장 규칙), 예상 합계, Stage 1 시간 예산. 어긋나면 멈추고 S2에 알린다.
- **40시간 점검(design 10.1)**: 탐침이 고른 후보의 예상 합계 × r(= 1.0946, P0 실측 2.3686 ÷ P0 탐침 2.1638)이 40시간을 넘으면, 체크포인트가 생기기 전(시작 30분 안)에 프로세스를 멈추고 `NTL_CFG='{"stage1_frac": 0.6}'`(h3_speed_ratio를 넣었으면 함께)로 **바로 다시 시작**한 뒤 S2에 status "결정 요청: Stage 1 앞 60%"(첫 줄 기본값 "Stage 1을 풀 전체의 앞 60%에서 멈추고 그 체크포인트로 Stage 2", 숫자 포함)를 보낸다. 그때 `run_main/`에 남은 `stage1_val.jsonl` 등 이번 실행이 만든 파일이 섞이지 않게 정리한다(이 실행이 만든 파일만). 40시간 안이면 그대로 둔다(설계 예상 약 30.8시간).
- S2에 "H3m 시작" status를 보낸다(위 연락 1).
- 끊기면(WSL 재시작 등) 같은 명령(같은 NTL_CFG)으로 이어 한다. 이어 한 시각과 끊긴 시간을 로그·result.md에 남긴다. 끊긴 시간은 GPU 사용 분에 넣지 않는다.
- GPU 승인 범위: 본 학습 **40시간 안**(끊긴 시간 제외). 넘을 것 같으면 체크포인트를 남기고 멈춰 S2에 알린다(6.1-4(b)는 코드가 함).
- 다섯째 검증 점이 찍히면 S2에 "H3m 중간 점검 5점" status(위 연락 2). 그 뒤에도 학습은 그대로 둔다.

### 3단계 (평가·기록)
- 끝 표시 `== H3 MAIN GPU DONE ==`, Traceback 없음, `out/v15/H3/oof.npz`(키 `oof` (2699, 18), `test`, `y`, `fold`, `ids`, `test_ids`, `labels`)의 시각·모양·NaN 0을 직접 확인한다.
- `PY=/home/linux/jw/venv-ntl/bin/python`, `$PY -I -W ignore tools/eval/ntl_eval.py --allow-mismatch --cand H3=out/v15/H3/oof.npz:oof --mode replace --slot lora` (판정용) → `analysis_v15/H3_qwen8b_l24/logs/h3_eval_replace.log`. 같은 후보로 `--mode add --w 0.2 --take lora`(참고) → `logs/h3_eval_add.log`. "판정 입력" 줄은 도구 출력 그대로.
- 판정 제안은 design 7장 그대로: 채택 후보(SK Δ ≥ +0.007, 95% 구간 아래 끝 > 0) / 묶음 후보(0 < Δ < +0.007, 잡음 안) / 기각(Δ ≤ 0). |Δ − 0.007| < s 또는 |Δ| < s(s = 도구의 "OOF 차이의 SD")이면 "문턱에서 1 SD 안"이라고 적는다.
- `logs/`에 `h3_gpu_main.log` 복사본을 둔다(P0처럼).
- `analysis_v15/H3_qwen8b_l24/result.md`: **지우지 말고 뒤에 "본 학습 (H3m, L18A)" 절을 더한다.** 숫자는 로그에서 그대로: 본 학습 판정 입력 줄, 핵심 숫자 표(SK Δ, 95% 구간, P(Δ>0), 고침·망침, f, OOF 차이 SD와 1 SD 표기, 게이트 뒤·블렌드 Δ, Δ > 0 fold 수, 작은 묶음 경로 Δ, add Δ), 단독 OOF BA와 fold별 BA(예산 B 4B v9 0.6072와 나란히), 같은 예산 8B(v12-H6) 교체 Δ −0.0033과 나란히, 구조가 L18A라는 것, `budget_ladder.md` 예산 B 표에 넣을 한 줄(`| Qwen3-8B-Base 앞 18층 nf4 LoRA attention, echo (L18A) | Stage 1만 fold 0 | 단독 fold 0 | 단독 OOF | v15-H3m (PC) |`), Stage 1 곡선 8점, 탐침 표, 시간(GPU 사용 분: 탐침, Stage 1, Stage 2 fold별, 예측; 끊긴 시간), 최대 메모리, 산출물 목록·크기·md5, 서버로 가져갈 경로, "삭제함" 줄.
- **삭제(판정 입력이 나온 뒤, 승인 없이)**: 이 실행이 만든 재개용 체크포인트 `out/v15/H3/run_main/*_ckpt*.pt`, smoke 산출물 `out/v15/H3/smoke/`, 캐시. 읽는 작업이 없는지 먼저 본다(`fuser`/`ps`). 지운 경로·크기를 result.md "삭제함" 줄에. 최종 가중치(Stage 1, fold 0~4)·OOF·로짓·로그·곡선은 남긴다. `run_p0/`, 백본 두 개, 다른 가설 파일은 건드리지 않는다.
- `EXPERIMENTS.md` "실험 15-H3" 절 끝에 "본 학습 (H3m, L18A)" 소절(존댓말, 짧은 문장, 표)을 더한다. `budget_ladder.md`는 고치지 않는다(S1 몫).
- 코드·로그·result.md·EXPERIMENTS.md를 자기 파일만 커밋·푸시한다. 결과 커밋은 design 커밋(03653e2) 뒤다.
- S2에 `worker_done`(--outcome succeeded, 기각이어도 실험이 끝났으면 succeeded). 본문: 판정 입력 줄 원문 → 핵심 숫자 표 → 결과 커밋 해시 → 삭제함 줄 → 서버로 가져갈 경로와 md5 → GPU 사용 분 → budget_ladder 한 줄.

## 보고 규칙
- 한국어. 숫자에는 그 양의 이름과 정의를 붙이고 로그에서 그대로 옮긴다. 추측에는 "(추정)". Δ에는 고침·망침과 f를 함께, +0.007보다 작은 Δ에는 "잡음 안".
- 다른 가설 세션의 파일은 건드리지 않는다. 하위 에이전트(Agent 도구)는 쓰지 않는다.
- 이 PC에서 앞서 기각된 가설: H6, H13, H30, H35, H20, H46, H49. 공통 교훈: 단독 지표가 올라도 블렌드 뒤 이득이 사라지거나, 단독이 낮아 망침 > 고침. 판정은 블렌드·게이트·SK 뒤 Δ로만 한다.
