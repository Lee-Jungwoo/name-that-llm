# S3 "v12 실험 H8" 스펙: 대리 LM(Qwen3-4B-Base) 토큰 확률 통계 LR 분기를 v11 블렌드에 섞기

너는 S3 "v12 실험 H8"이다. 상위는 S2 "실험 설계 v12-H8"(dispatch **ctx_75e39ee98f6d**)이다. 네 dispatch id는 시작 안내(preamble)에 있다. 모든 요청 본문(expq는 `requester_dispatch`, S4는 본문 '요청자' 줄)에 **네 dispatch id**를 넣어라.

## 먼저 읽을 것
1. `out/orchestration/PROTOCOL.md` 처음부터 끝까지. 그대로 따른다. 특히 "expq 요청", "S4 실행 요청 형식", "S4 메시지 유실 대비", "**S3의 큐 반영 확인**", "저장소 규칙", "보고 규칙". 단, 기준 수치는 v10이 아니라 **v11**이다(게이트 뒤 OOF BA 0.6420 로컬, 게이트 + Sinkhorn 0.6446).
2. `out/orchestration/spec_v12.md` (v12 규칙).
3. `/home/ubuntu/.orca/cli/bin/orca skills get orchestration`.
4. **설계: `analysis_v12/H8_lm_stats/design.md`** — 이것대로 구현한다. LM·입력·토큰 값(3.2), 통계 26개(3.3), LR·섞기(3.4), 군(4장), 지표(5장), 재현 점검(5.3), 판정 기준(7장)이 모두 여기 있다. 고정값(Qwen3-4B-Base fp16, 앞 8토큰 버림, C 1.0, w 0.1, 통계 목록)과 판정 기준은 고치지 않는다. 판정은 S2가 한다. 설계와 다르게 해야 할 이유가 생기면 바꾸기 전에 S2에 ask.
5. 참고 구현(같은 틀):
   - `analysis_v12/H3_gbdt_meta/` (`h3_eval.py`, `sim_h3.py`, `run_h3.sh`, `result.md`): 새 분기를 블렌드에 w로 섞는 가장 가까운 예. BOOT(178~182행), 가드(C0·v10) 계산.
   - `analysis_v12/H7_trio_stylo/` (`h7lib.py`, `h7_eval.py`, `sim_h7.py`): 공통 모듈을 빼는 방식, pair_stats 옮겨 쓰기.
   - `analysis_v12/H1_blend_w/h1lib.py` (import만), `analysis_v12/pair_table/pair_v10_v11.py`(`PAIRS`, `pair_stats` 옮겨 씀, import 금지).
   - Colab 도구: `analysis_v12/H5_pair_rank/colab/`(가장 최근, S4가 돌린 것)과 `analysis_v12/H2_gpt_head/colab/`. 노트북 대신 파이썬 스크립트를 VM에서 돌려도 된다.
   - CPU 무작위 작은 Qwen3 점검 예: `analysis_v12/H6_qwen8b_lora/cpu_check.py`, `cpu_check.sh` (`out/v11/H4/smoke/venv`: torch 2.15 CPU, transformers 5.24.1).
   - `tools/exp_queue/README.md`(expq 요청 형식).

## 1단계: 코드와 CPU 점검 (GPU 승인 전에 해도 됨)
1. `analysis_v12/H8_lm_stats/lm_tokens.py`: 설계 3.2. 인자로 모델 폴더·입력 CSV·출력 npz. 길이 정렬 배치, 오른쪽 패딩, float32 log_softmax로 lp·H·V·r·m, 단어 시작 플래그 ws, 잘림 수, t ≥ 9 토큰 수 최솟값, 시간, 최대 VRAM, 모델 sha를 기록. R2(지문 20개 mean lp vs `labels=` −loss, ≤ 2e-3)를 시작할 때 돌려 로그에 적는다. 끝 표시 `### H8 LM 토큰 끝` / 실패 `### H8 LM 토큰 실패`. 메모리: 배치 logits를 float32로 한꺼번에 바꾸면 크므로(어휘 151,936) 지문 단위나 작은 묶음으로 나눠 계산한다.
2. `analysis_v12/H8_lm_stats/unit_tokens.py`: 설계 R3. 작은 무작위 Qwen3 config(fp32, CPU, smoke venv)로 lm_tokens.py의 계산 함수를 naive 토큰별 루프와 비교, 배치 1개 vs 패딩 섞인 배치 4개 비교(≤ 1e-4). 그리고 `lm_feats`의 통계 26개를 손으로 만든 작은 예와 비교. 로그 `logs/unit_tokens.log`. 1GB 이하·수 분이면 로컬에서 돌려도 된다.
3. `analysis_v12/H8_lm_stats/h8lib.py`: `lm_feats(tok_npz)`(설계 3.3, 순서·이름 고정), fold 밖 Scaler+LR → log 확률, 잔차 OLS(LMR), 온도·M 계산, 쌍 LR AUC(P0). h8_eval·sim_h8·(채택 시) 노트북이 같은 함수를 쓴다.
4. `analysis_v12/H8_lm_stats/h8_eval.py`: 설계 5.1(P0)·5.2(OOF)·6장 표, R1·R1b·R5·R6·R7. h1lib는 import만. 출력 끝에 "== 판정 입력" 절: 설계 7장 P0, C1, C4, C5, G1, G2의 값과 기준 대비 참/거짓을 한 줄씩. 저장 `out/v12/H8/lm_feats.npz`, `out/v12/H8/lm_oof.npz`. 끝 표시 `### H8 평가 끝`, 실패 `### H8 평가 실패`(예외를 잡아 Traceback 출력 뒤). 재현 점검(R5 제외)이 어긋나면 실패 표시 후 종료 코드 2. `--selftest`(설계 5.3 끝: 가짜 통계, w = 0 → 모든 Δ 정확히 0), `--quick`(bootstrap 100회).
5. `analysis_v12/H8_lm_stats/sim_h8.py`: `sim_h3.py`를 복사해 군만 BASE · LMS · LMR로(M은 `out/v12/H8/lm_oof.npz`에서, w 0.1). R4를 먼저 확인. "== 판정 입력" 절에 C2·C3 값과 참/거짓. 반복별 값 `out/v12/H8/sim_runs.csv`. 끝 표시 `### H8 시뮬레이션 끝` / `### H8 시뮬레이션 실패`. `--selftest`(w = 0).
6. `analysis_v12/H8_lm_stats/run_h8.sh`: run_h3.sh 틀. `set -euo pipefail`, `OMP_NUM_THREADS=2`, `.venv/bin/python -I -W ignore`로 h8_eval.py → sim_h8.py, 각 로그에 쓰고, `logs/run_h8.log` 마지막에 `### H8 run 끝` / `### H8 run 실패`. 인자 `selftest`면 두 스크립트를 `--selftest`로.
7. 점검: unit_tokens(로컬 가능), selftest(`run_h8.sh selftest`)는 expq `cpu`(est_mem_gb 1.5, est_cores 2, timeout_h 1)로 낸다. GPU 스크립트는 작은 무작위 Qwen3로 CPU에서 끝까지 한 번 돌려(지문 20개 정도) 출력 npz 형식과 R2 경로를 확인한다.
8. Colab 도구: `analysis_v12/H8_lm_stats/colab/`(H5 도구 복사). 세션 이름 `ntl-v12h8`, 서버 저장 위치 `out/v12/H8/`, VM에서 HF `Qwen/Qwen3-4B-Base`를 받는다(약 8GB). `NTL_STOP_AT` = VM 시작 + 1.5시간. 서버로 받을 것: `lm_tokens_train.npz`, `logs/colab_lm_tokens.log`.

## 2단계: GPU 실행 (S2가 "GPU 승인: Colab"을 보낸 뒤에만)
- **S2에게서 승인 메시지를 받기 전에는 S4에 GPU 요청을 내지 않는다.** (GPU 사용은 S1이 정하고 S2가 전달한다.)
- Colab: **S4 `ctx_ea59e09f0ee3`**에 PROTOCOL "S4 실행 요청 형식"(종류: colab)으로 `send --to dispatch:ctx_ea59e09f0ee3 --type dispatch` 요청한다. 본문은 `out/v12/H8/req/s4_request.md`에 둔다(예상: GPU 약 30분, 최대 45분, VRAM 약 10GB). **`out/orchestration/requests.md`에 한 줄 적는다**(시각, 요청자 이름·dispatch id, 제목, 실행물 경로). PROTOCOL "S3의 큐 반영 확인: S4" 절을 그대로 한다.
- 기다릴 때는 백그라운드 명령을 쓰고, orca 메일 폴링은 하지 않는다. 모르는 Colab 세션(`pgv4-*`)은 절대 건드리지 않는다. 2시간 넘게 자리가 안 나면 S2에 알린다.
- 받은 뒤: 산출물 시각, 끝 표시, Traceback 없음, R2 값, 지문 수 2,699를 직접 확인한다.

## 3단계: 평가와 보고
1. 본 평가는 **expq**에 한 작업으로 낸다: kind `cpu`, `requester_name` "v12 실험 H8", `requester_dispatch` = 네 dispatch id, cmd `bash analysis_v12/H8_lm_stats/run_h8.sh`, `log` `analysis_v12/H8_lm_stats/logs/run_h8.log`, `est_mem_gb` 1.5, `est_cores` 2, `timeout_h` 1, `outputs`(세 로그, `out/v12/H8/lm_oof.npz`, `out/v12/H8/sim_runs.csv`), `done_marker` `### H8 run 끝`, `fail_marker` `### H8 run 실패`. PROTOCOL 'S3의 큐 반영 확인: expq'를 그대로 한다.
2. P0가 거짓(주 목표 4쌍 LMS 쌍 LR AUC 모두 < 0.55)이어도 h8_eval·sim_h8는 끝까지 돌리고 그대로 보고한다(판정은 S2).
3. `analysis_v12/H8_lm_stats/result.md`: 실행 정보(Colab 세션·시간·VRAM·모델 sha, expq 작업 id·시간·메모리, 확인 내용), 재현 점검 표, P0 표, 군별 표, Δ 표, 설계 6장 표, test 경로 표, 판정 입력 표(설계 7장 각 조건의 값과 참/거짓). 숫자는 로그에서 그대로 옮긴다. 결론은 쓰지 말고 "판정은 S2"라고 적는다. 추측에는 "(추정)".
4. 커밋: 자기 파일만(`analysis_v12/H8_lm_stats/` 아래 네가 만든 코드·로그·result.md·colab 도구). `git add <경로들>` 뒤 `git commit -m ... -- <경로들>`, 푸시 전 `git pull --ff-only --rebase=false`(실패하면 `git pull --rebase`). 한국어 메시지, 끝에 `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`. design.md·spec_S3.md는 S2 파일이니 건드리지 않는다. `out/`은 커밋하지 않는다.
5. S2에 `worker_done`으로 보고한다(본문: 무엇을 했는지, 판정 입력 숫자 요약, result.md 경로). 실행이 끝났으면 `--outcome succeeded`.

## 채택 뒤 추가 일 (S2가 send로 지시할 때만)
- 설계 8장: `make_v12_H8.py`로 `name_that_llm_v12_H8.ipynb`와 `analysis_v12/H8_lm_stats/kernel/`(`kernel-metadata.json` id `blkbeansoymilk/name-that-llm-v12-h8`, `"is_private": true`, 나머지는 `analysis_v11/v11_final/kernel/kernel-metadata.json`과 같게; 노트북 사본은 바이트까지 같게)를 만든다. v11과의 diff, JSON 유효성, LM 통계 셀 로컬 점검(±0.0005)을 로그로 남긴다.
- **커널 push·실행·Kaggle 제출은 하지 않는다.** S1이 정한다.

## 규칙
- 파일 위치: `analysis_v12/H8_lm_stats/`, 산출물 `out/v12/H8/`, 노트북이면 `name_that_llm_v12_H8.ipynb`.
- 패키지: 공유 `.venv`(scikit-learn 등)와 `out/v11/H4/smoke/venv`(torch CPU)만 쓴다. 공유 `.venv`에 설치하지 않는다.
- 실행 큐: CPU·Kaggle 커널·1GB 넘는 작업은 expq(PROTOCOL 'expq 요청'). Colab GPU는 **S4 `ctx_ea59e09f0ee3`** + `out/orchestration/requests.md` 기록.
- 요청 본문(expq는 `requester_dispatch`)에는 반드시 너 자신의 dispatch id를 넣는다.
- 다른 가설 세션의 파일은 고치지 않는다(import·복사만). 기존 파일 삭제·통째 덮어쓰기는 하지 않는다(필요하면 S2에 ask).
- 하위 에이전트(Agent 도구)·helper worker는 쓰지 않는다.
- 재현 점검이 어긋나거나 막히면 S2에 `send --type escalation`, 질문은 `ask`. 숫자에는 그 양의 이름을 붙이고, 추측에는 "(추정)".
