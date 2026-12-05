# S3 "v15 실험 H4 (WSL)" 스펙: 주 분기 8B L18A(H3m) Stage 1을 새 공개 행 38,193행으로 1 epoch 이어 학습 + Stage 2 5 fold (이 PC GPU)

너는 S3 "v15 실험 H4 (WSL)"이다. 상위는 S2 "실험 설계 v15-H4 (WSL)"(너를 띄운 세션)이다. 네 coordinator가 S2다. 막히면 `send --type escalation`, 끝나면 `worker_done`(preamble의 명령 그대로).

## 이 PC 경로 치환 (아래 문서들의 서버 경로·서버 절차 대신. 이것이 우선한다)
- 저장소: `/home/linux/jw/name-that-llm` (main). 서버 경로 `/home/ubuntu/develop/jungwoo/cau/26_2/name-that-llm`는 쓰지 않는다.
- ORCA: `/home/linux/.orca/cli/bin/orca` (서버 `/home/ubuntu/.orca/...` 대신). worker-start에는 `--environment local`을 붙인다. `ORCA skills get orchestration`도 이 경로로 읽는다.
- 가상 환경: `/home/linux/jw/venv-ntl` (Python 3.12.16, torch 2.15.0+cu132, transformers 5.24.1, sklearn 1.9.1, numpy 2.5.5, pandas 3.1.1, bitsandbytes·accelerate 설치됨). 더 필요하면 `uv pip install --python /home/linux/jw/venv-ntl/bin/python <패키지>`로 설치하고 버전을 result.md에 적는다.
- GPU: RTX 3060 12GB(빈 메모리 약 10.8GiB), bf16 됨. 한 번에 GPU 작업 하나, 네가 `nohup`으로 돌린다. expq·S4·Colab·Kaggle 커널은 쓰지 않는다. `nvidia-smi`는 `/usr/lib/wsl/lib/nvidia-smi`.
- CPU: i9-12900K 24스레드, RAM 23GiB. CPU 작업은 (free − 예상 메모리) ≥ 4GiB일 때만, GPU 학습 중에는 6GiB 넘는 CPU 작업 금지, 스레드 20개 이하(`OMP_NUM_THREADS` 등).
- `out/`·`data/`는 git 제외. 산출물은 `out/v15/H4/`에 두면 서버 S1이 `wsl_sync.sh`로 가져간다. 이 PC에서 서버로 ssh는 안 된다.
- git: 커밋 전 `git pull --ff-only --rebase=false`, 자기 파일만 `git add <경로>` + `git commit -m ... -- <경로>`, 그다음 push. `git add -A`·stash·reset·force push 금지. git author 설정이 없으니 `git -c user.name="lee-jungwoo" -c user.email="dlwjddn0225@gmail.com" commit -F <메시지 파일> -- <경로들>`처럼 붙이고 설정은 바꾸지 않는다. 커밋 메시지 한국어, 끝에 `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- 학습 데이터 생성에 외부 API를 쓰지 않는다. train.csv 내용을 외부로 보내지 않는다.
- 사용자 결정: 남이 학습해 공개한 가중치·어댑터·임베딩·모델 조각은 블렌드·초기값·진단 재실행·제출 모두 불허. **외부 가중치는 `Qwen/Qwen3-8B-Base`(`/home/linux/jw/models/Qwen3-8B-Base`, rev 49e3418f) + 우리 H3m Stage 1 어댑터뿐.** 새 행은 공개 데이터. 유료 자원 없음.

## 연락 (12-04 개정)
- **`ask`를 쓰지 않는다.** 결정이 필요하면 S2에게 `send --type status --subject "결정 요청: <한 줄>"`, 본문 첫 줄에 답이 없을 때의 기본값. 기본값으로 계속할 수 있으면 계속한다. 멈추는 것은 승인이 필요한 삭제·덮어쓰기, GPU 승인 범위를 넘는 학습, 사용자 결정 사항뿐(기본값 "하지 않는다").
- S2에게 보내는 때는 넷뿐이다(S2는 폴링하지 않고 네 메시지로 깬다):
  1. **GPU 시작 확인 + 12.5% 점 다시 셈**: 첫째 검증 점(12.5%)이 찍힌 뒤 `send --type status --subject "H4 시작: ..."` — T1~T7·T9 결과, 0% 점 BA·손실, 12.5% 점 BA·손실, 실측 초/스텝, (Stage 1b 경과 학습 분 ÷ 0.125) + 2.4시간 예상 합계, git 커밋.
  2. **Stage 1b 끝(곡선 9점)**: `send --type status --subject "H4 Stage 1b 끝"` — 곡선 9점(검증 손실·BA), Stage 1b 분, 남은 예상. (S2가 outbox 진행 보고를 쓴다.)
  3. 멈춤 규칙에 걸렸거나(`== H4 OVER BUDGET ==`, `== H4 FAIL ==`, T 점검 실패) 결정이 필요할 때(status "결정 요청" 또는 escalation).
  4. 판정 입력이 나왔을 때 `worker_done`.
- 기다릴 때는 백그라운드 명령(예: `until grep -q "== H4 MAIN GPU DONE ==\|== H4 FAIL ==\|== H4 OVER BUDGET ==\|Traceback" out/v15/H4/h4_gpu_main.log; do sleep 120; done`)을 쓴다. 곡선 점은 `until [ "$(wc -l < out/v15/H4/run_main/ntl_lora_v15h4_stage1_val.jsonl 2>/dev/null || echo 0)" -ge 2 ] || grep -q "== H4 FAIL ==\|== H4 OVER BUDGET ==\|Traceback" out/v15/H4/h4_gpu_main.log; do sleep 300; done`처럼(0% 점 포함이라 12.5% 점은 둘째 줄, 100% 점은 아홉째 줄). orca 메일 폴링은 하지 않는다.

## 먼저 읽을 것 (처음부터 끝까지)
1. **설계: `analysis_v15/H4_newrows/design.md`** (전부. 5장 판정 기준은 바꾸지 않는다. 설계와 다르게 해야 하면 S2에 결정 요청(기본값 포함)).
2. 위임문 `out/orchestration/wsl/inbox/H4_data.md`.
3. H3m 설계·결과: `analysis_v15/H3_qwen8b_l24/design.md` 6·7·10·11장, `result.md`(H3m·H3m2 절), 앞 S3 스펙 `analysis_v15/H3_qwen8b_l24/spec_S3_H3m.md`(이번 일의 틀).
4. `out/orchestration/PROTOCOL.md`(저장소·보고·승인 규칙. expq·S4·Colab 절은 이 PC에서 안 씀), `out/orchestration/spec_v15.md`(판정·삭제 규칙), `out/orchestration/common_v15_S2.md`.
5. 코드(복사해 쓸 것): `analysis_v15/H3_qwen8b_l24/train_h3.py`, `run_h3_gpu.sh`, `smoke_cpu.py`.
6. 평가: **공용 도구 `tools/eval/ntl_eval.py`만** 쓴다(`tools/eval/README.md`). 이 PC는 재현 점검 게이트 뒤가 0.6431(서버 0.6420)이라 **`--allow-mismatch`** 를 붙인다. 짝 비교는 `analysis_v15/R6_8b_seed3/pair2.py`(읽기만, 고치지 않음).

## 입력 (읽기만, 지우거나 덮어쓰지 않음)
- `out/v15/H4/h4_new_rows.parquet` (md5 39fab83b6ee42043ab5fec22001ca586, S1 입력).
- `out/v15/H3/run_main/ntl_lora_v15h3_stage1.pt` (md5 9087ff0e8b1426e67f1b6b1ba90b0a82), `out/v15/H3/run_main/probe.json` (md5 6f79b94b4a0335446f67f5d786d7ab51), `out/v15/H3/oof.npz` (md5 e39e490fb23003f211fb0d1db4218b66). **`out/v15/H3/` 안의 파일은 모두 읽기만**(H3m·H3m2·run_p0).
- 백본 `/home/linux/jw/models/Qwen3-8B-Base/`. 다시 받지 말고 지우거나 고치지 않는다. `Qwen3-4B-Base`도 남긴다.
- `data/name-that-llm/train.csv`, `data/open-pool/ntl_open_pool.parquet`(md5 10d1c13b5a9f9a8c3c2cf64a1d4508b8, 겹침 검사용), `analysis_v4/oof_v4.npz`, `analysis_v10/oof_v10.npz`.

## 할 일

### 1단계 (CPU, GPU 쓰기 전) — 코드
1. `train_h3.py` → `analysis_v15/H4_newrows/train_h4.py`, `run_h3_gpu.sh` → `run_h4_gpu.sh`, `smoke_cpu.py` → `smoke_cpu_h4.py`로 **복사**해 design 3장 표의 "H4에서 바꾸는 것"만 고친다. H3 원본은 고치지 않는다. 요점:
   - tag `v15h4`, 작업 폴더 `out/v15/H4/run_main`, 산출 `out/v15/H4`, GPU json·로그 `h4_gpu_main.*`, 끝 표시 `== H4 MAIN GPU DONE ==`, 실패 `== H4 FAIL ==`, 예산 초과 `== H4 OVER BUDGET ==`. `--stage main --struct L18A`만 쓰면 된다(p0 경로는 남겨도 되고 막아도 됨).
   - `lora_pool_mode="newrows"`: 고정 풀 대신 새 행 parquet(md5 확인)을 읽고, 본문 sha1(`sha1(" ".join(text.lower().split()))`) 38,193행 일치 확인, 18라벨 밖·train 정규화 본문 같음·고정 풀 정규화 본문 같음 행을 빼고 수를 T3에 적는다(기대 0, 0, 0 → 38,193행, 17라벨, 라벨별 수 design 2장). 라벨 균형 가중치는 H3m 식 그대로(최소 0.362 ~ 최대 27.74, 평균 1.000). `h4_cap_per_label`(기본 None)이 있으면 라벨마다 그 수를 넘는 라벨만 `np.random.default_rng(42)`로 비복원 추출, 원래 순서 유지.
   - Stage 1 시작점: Stage 1b 가중치 파일이 없으면 H3m 어댑터(md5 확인)를 읽는다. 이 읽기의 pool mode 검사는 저장값 `"full"`을 기대한다(구조·echo·파라미터 수·누락 키 검사는 그대로). 그다음 Stage 1b 체크포인트가 있으면 그 상태로 이어 한다. AdamW·스케줄은 새로.
   - 탐침을 돌리지 않는다: `run_h4_gpu.sh`가 H3m `run_main/probe.json`을 `out/v15/H4/run_main/probe.json`으로 **복사**(심볼릭 링크 아님)하고, 코드는 그 파일이 있으면 `apply_probe`만 한다(P3 8 × 1, checkpointing). `stage1_budget_h`는 CFG로 13.2 고정(복사본의 H3m 값을 쓰지 않음).
   - Stage 1 warmup = max(1, ⌊`stage1_warmup_frac` 0.03 × 스텝⌋) = 143(Stage 1만; Stage 2는 H3m 그대로 ⌊n/20⌋ = 27).
   - Stage 1 곡선: 학습 전 **0% 점** 하나를 더한다(step 0, 같은 jsonl, `frac_point` 0). **T9**: 어댑터 md5, 0% 점 BA가 0.5630과 차이 ≤ 0.01, 손실이 1.1614와 차이 ≤ 0.01. 어긋나면 `== H4 FAIL ==`로 멈춘다.
   - 12.5% 점에서 (Stage 1b 경과 학습 분 ÷ 0.125)/60 + 2.4시간을 로그에 찍고, 16시간(`main_budget_h`)을 넘으면 체크포인트를 저장하고 `== H4 OVER BUDGET ==`로 멈춘다(design 4장).
   - Stage 1b가 끝나도 체크포인트 `ntl_lora_v15h4_stage1_ckpt.pt`는 지우지 않는다(판정 입력 뒤 삭제).
   - 시작 줄에 외부 가중치(백본 경로·revision, 어댑터 경로·md5)를 찍는다.
2. `smoke_cpu_h4.py`: H3 smoke 틀(작은 무작위 Qwen3, CPU, 양자화 없음)로 newrows 읽기·걸러내기·가중치, cap 옵션, 어댑터에서 이어 시작(작은 가짜 어댑터로), warmup 3%, 0% 점, 체크포인트 이어 하기, 예산 초과 멈춤, Stage 2·oof.npz 키를 점검한다. 산출 `out/v15/H4/smoke/`, 로그 `analysis_v15/H4_newrows/logs/smoke_cpu_h4.log`, 통과 표시 `### H4 SMOKE 통과`. 1GB 아래·CPU로만.
3. 코드·smoke 로그를 커밋·푸시한다(결과 없음). design 커밋 뒤여야 한다.

### 2단계 (GPU)
- GPU가 비었는지 `/usr/lib/wsl/lib/nvidia-smi`로 보고, `out/v15/H4/run_main/`이 없거나 비었는지 본다(있으면 지우지 말고 S2에 알림).
- 시작: 저장소 루트에서 `PY=/home/linux/jw/venv-ntl/bin/python nohup bash analysis_v15/H4_newrows/run_h4_gpu.sh > /dev/null 2>&1 &`. 로그 `out/v15/H4/h4_gpu_main.log`.
- 처음 몇 분 안에 T1·T2·T3·T5·T7·T9(0% 점)를 로그에서 확인한다. 어긋나면 멈추고 S2에 알린다. 12.5% 점 뒤 S2에 "H4 시작" status(연락 1).
- `== H4 OVER BUDGET ==`이면 S2에 알리고 기다린다(S2가 need 파일을 쓰고 기본값 `NTL_CFG='{"h4_cap_per_label": 3000}'`으로 다시 시작하라고 답한다. 앞 실행의 체크포인트·곡선은 지우지 말고 이름을 바꿔 남긴다).
- 끊기면(WSL 재시작 등) 같은 명령으로 이어 한다. 이어 한 시각과 끊긴 시간을 로그·result.md에 남기고, 끊긴 시간은 GPU 사용 분에 넣지 않는다.
- **GPU 승인 범위 16시간 안**(끊긴 시간 제외). 넘을 것 같으면 체크포인트를 남기고 멈춰 S2에 알린다.
- Stage 1b가 끝나면(곡선 9점) S2에 "H4 Stage 1b 끝" status(연락 2). 학습은 그대로 둔다.

### 3단계 (평가·기록)
- 끝 표시 `== H4 MAIN GPU DONE ==`, Traceback 없음, `out/v15/H4/oof.npz`(키 oof (2699, 18), test (3, 18), y, fold, ids, test_ids, labels)의 시각·모양·NaN 0, fold·ids·y가 oof_v4·oof_v10과 같음을 직접 확인한다.
- design 5장 표 E1~E4를 그대로 돌린다(`mkdir -p out/v15/H4/eval`; 로그는 `analysis_v15/H4_newrows/logs/`). E2가 H3m 7장 값(SK Δ +0.0052, 고침 140 / 망침 126)을 다시 내는지 본다. CPU 평가는 GPU 학습이 끝난 뒤 돌린다.
- 판정 제안은 design 5.1 그대로: 채택 후보(SK Δ ≥ +0.007, 95% 구간 아래 끝 > 0) / 묶음 후보(0 < Δ < +0.007, 잡음 안) / 기각(Δ ≤ 0). 1 SD 표기(s = E1의 "OOF 차이의 SD"). 짝 비교는 5.2(P ≥ 0.90이면 "새 행이 더함").
- `logs/`에 `h4_gpu_main.log` 복사본을 둔다.
- `analysis_v15/H4_newrows/result.md`: 숫자는 로그에서 그대로. 판정 입력 줄 원문, 핵심 숫자 표(E1: SK Δ, 95% 구간, P(Δ>0), 고침·망침, f, OOF 차이 SD와 1 SD 표기, 게이트 뒤·블렌드 Δ, Δ > 0 fold 수, 작은 묶음 경로 Δ와 m3·m2·m1; E2; E3 짝; E4 nested·w별), 단독 OOF BA·fold별(H3m과 나란히), Stage 1b 곡선 9점·마지막 1/4 오름폭, 단독 1순위가 H3m과 다른 비율, T1~T9, 시간(GPU 사용 분: Stage 1b, Stage 2 fold별, 예측; 끊긴 시간), 최대 메모리, 산출물 목록·크기·md5, 서버로 가져갈 경로, `budget_ladder.md` 한 줄(design 5.3-6), "외부 가중치:" 줄, "삭제함" 줄.
- **삭제(판정 입력이 나온 뒤, 승인 없이)**: 이 가설이 만든 `out/v15/H4/run_main/*_ckpt*.pt`와 `out/v15/H4/smoke*/`만. 읽는 작업이 없는지 먼저 본다(`fuser`/`ps`). 지운 경로·크기를 result.md "삭제함" 줄에. 최종 가중치(Stage 1b, fold 0~4)·OOF·로짓·로그·곡선·`eval/`·`h4_new_rows.parquet`은 남긴다. `out/v15/H3/` 전부, 백본 두 개, 다른 가설 파일은 건드리지 않는다.
- `EXPERIMENTS.md`에 "실험 15-H4" 절(존댓말, 짧은 문장, 표)을 더한다. `budget_ladder.md`·`hypotheses_v15.md`는 고치지 않는다(S1 몫).
- 코드·로그·result.md·EXPERIMENTS.md를 자기 파일만 커밋·푸시한다.
- S2에 `worker_done`(--outcome succeeded, 기각이어도 실험이 끝났으면 succeeded). 본문: 판정 입력 줄 원문 → 핵심 숫자 표 → 짝 비교 → 결과 커밋 해시 → 삭제함 줄 → 서버로 가져갈 경로와 md5 → GPU 사용 분 → budget_ladder 한 줄.

## 보고 규칙
- 한국어. 숫자에는 그 양의 이름과 정의를 붙이고 로그에서 그대로 옮긴다. 추측에는 "(추정)". Δ에는 고침·망침과 f를 함께, +0.007보다 작은 Δ에는 "잡음 안".
- 다른 가설 세션의 파일은 건드리지 않는다. 하위 에이전트(Agent 도구)는 쓰지 않는다.
- 이 PC에서 앞서 기각된 가설: H6, H13, H30, H35, H20, H46, H49. 교훈: 단독 지표가 올라도 블렌드 뒤 이득이 작다. 고침·망침을 꼭 같이 본다. H3m(+0.0052)·H3m2(+0.0045)는 묶음 후보였다.

Placement: this machine (local), the user named it.
