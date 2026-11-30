# S3 "v12 실험 H10" 스펙: 계열별 토크나이저 효율 피처 LR 분기를 v11 블렌드에 섞기

너는 S3 "v12 실험 H10"이다. 상위는 S2 "실험 설계 v12-H10"(dispatch **ctx_26fb9c903335**)이다. 네 dispatch id는 시작 안내(preamble)에 있다. 모든 요청 본문(expq는 `requester_dispatch`)에 **네 dispatch id**를 넣어라.

## 먼저 읽을 것
1. `out/orchestration/PROTOCOL.md` 처음부터 끝까지. 그대로 따른다. 특히 "expq 요청", "**S3의 큐 반영 확인**", "저장소 규칙", "보고 규칙". 단, 기준 수치는 v10이 아니라 **v11**이다(게이트 뒤 OOF BA 0.6420 로컬, 게이트 + Sinkhorn 0.6446).
2. `out/orchestration/spec_v12.md` (v12 규칙).
3. `/home/ubuntu/.orca/cli/bin/orca skills get orchestration`.
4. **설계: `analysis_v12/H10_tok_eff/design.md`** — 이것대로 구현한다. 토크나이저 목록·커밋·sha256(3.1), 토큰 단위 값(3.2), 피처 42개(3.3), 문체 27개(3.4), LR·섞기(3.5), 군(4장), 지표(5장), 재현 점검(5.3), 판정 기준(7장)이 모두 여기 있다. 고정값(토크나이저 6개, 피처 목록, C 1.0, w 0.1)과 판정 기준은 고치지 않는다. 판정은 S2가 한다. 설계와 다르게 해야 할 이유가 생기면(예: 파일 sha256이 다름, 토크나이저가 안 올라감) 바꾸기 전에 S2에 ask.
5. 참고 구현(같은 틀, **복사해서 피처만 바꾼다**, import 금지):
   - `analysis_v12/H8_lm_stats/` (`h8lib.py`, `h8_eval.py`, `sim_h8.py`, `run_h8.sh`, `result.md`): 새 피처 LR 분기를 블렌드에 w로 섞는 바로 앞 실험. P0 쌍 LR AUC, LMR(길이 잔차), LEN, 가드(C0·v10), BOOT, selftest, "== 판정 입력" 절이 모두 있다.
   - `analysis_v12/H7_trio_stylo/h7lib.py`: 문체 27개(`load_features_module`, `stylo_from_features`, `notebook_stylo_raw`), R3(=이번 R8) 방식. h7lib는 import해도 된다.
   - `analysis_v12/H1_blend_w/h1lib.py` (import만), `analysis_v12/pair_table/pair_v10_v11.py`(`PAIRS`, `pair_stats` 옮겨 씀, import 금지).
   - `tools/exp_queue/README.md`(expq 요청 형식).

## 1단계: 토크나이저 받기 (S3가 직접, 인터넷)
1. `analysis_v12/H10_tok_eff/fetch_tokenizers.py`: 설계 3.1 표의 URL(HF는 커밋 고정 `resolve/<commit>/<file>`)로 파일 6개 + Kimi repo의 `LICENSE`(있으면)를 `out/v12/H10/tokenizers/<키>/`에 받는다. 각 파일 sha256·크기·URL·받은 시각을 `out/v12/H10/tokenizers/manifest.json`과 `logs/fetch.log`에 적는다. **sha256이 설계 표와 다르면(R2a) 멈추고 S2에 escalation.** 받은 파일은 데이터로만 다룬다(실행하지 않음). 파이썬은 `-I`로 돌리고 받은 폴더 안에서 실행하지 않는다.
2. Kimi `tokenization_kimi.py`는 받거나 실행하지 않는다. `pat_str`는 그 파일(커밋 c7945ea, 54~63행)을 읽어 상수로 옮긴다(읽기는 curl로 텍스트를 보는 것만). o200k·cl100k `pat_str`는 smoke venv의 tiktoken 0.14.0 `tiktoken_ext/openai_public.py`에서 옮긴다.

## 2단계: 코드와 CPU 점검
1. `analysis_v12/H10_tok_eff/h10tok.py` (smoke venv `out/v11/H4/smoke/venv`: tokenizers 0.23.3, tiktoken 0.14.0): `load_tokenizers(dir)`(설계 3.1, 순서 `glm, qwen, gemma, kimi, o200k, cl100k`; 인터넷 없이 파일만), `encode(tok, text) -> (ids, spans)`(3.2), `tok_feats(texts, toks) -> X(n × 42), names, logwc, lognc, ntok`(3.3, 이름·순서 고정). 노트북이 이 함수를 그대로 복사할 수 있게 표준 라이브러리 + numpy + tokenizers + tiktoken만 쓴다.
2. `analysis_v12/H10_tok_eff/unit_tok.py`: 설계 R3(손으로 만든 지문 3개, 토큰 목록을 직접 세어 42개 비교 ≤ 1e-12, tiktoken 구간이 text를 빈틈없이 덮는지). 로그 `logs/unit_tok.log`. 가벼우면 로컬에서 돌려도 된다.
3. `analysis_v12/H10_tok_eff/tokenize_train.py` (smoke venv): train text를 oof_v10 ids 순서로 맞춰 R2a(sha256 다시), R2b(o200k·cl100k 파일 Encoding vs `tiktoken.get_encoding` ids, 2,699개 전부), R2c(왕복 수), 토크나이저별 V_k·총 토큰 수·평균 tpw·id-빈도 Spearman ρ(5.1 참고)·시간·최대 RSS를 로그에 쓰고 `out/v12/H10/tok_feats.npz`(설계 3.3 키)를 저장한다. 끝 표시 `### H10 토큰화 끝` / 실패 `### H10 토큰화 실패`. smoke venv에 sklearn이 없으면 Spearman은 numpy 순위로 직접 계산한다.
4. `analysis_v12/H10_tok_eff/h10lib.py`: `h8lib.py`를 복사해 피처 이름·입력만 바꾼다(lr_oof, to_M, resid_fit/apply(잔차 변수 logwc + lognc), pair_lr_auc, pair_dz). 문체 27개 로딩.
5. `analysis_v12/H10_tok_eff/h10_eval.py` (.venv): `h8_eval.py`를 복사해 설계 5.1(P0: LEN, STY, TOK, STY+TOK, LEN+TOK, TOKR 여섯 가지 입력과 d_P, 토크나이저별 쌍 AUC, "자기 계열" 점검표, dz, 상관, 겹침)·5.2(군 BASE, TKS, TKR, STY, STK, LEN과 w 표·C 표·토크나이저 하나 빼기)·6장 표, R1·R1b·R5·R6·R7·R8. 출력 끝 "== 판정 입력" 절: 설계 7장 P0, C1, C4, C5, C6, G1, G2의 값과 기준 대비 참/거짓을 한 줄씩. 저장 `out/v12/H10/tok_oof.npz`. 끝 표시 `### H10 평가 끝`, 실패 `### H10 평가 실패`(예외를 잡아 Traceback 출력 뒤). 재현 점검(R5 제외)이 어긋나면 실패 표시 후 종료 코드 2. `--selftest`(설계 5.3 끝: 가짜 42열, w = 0 → 모든 Δ 정확히 0), `--quick`(bootstrap 100회).
6. `analysis_v12/H10_tok_eff/sim_h10.py`: `sim_h8.py`를 복사해 군만 BASE · TKS · TKR로(M은 `out/v12/H10/tok_oof.npz`, w 0.1). R4(기준 `out/v12/H8/sim_runs.csv` BASE 줄)를 먼저 확인. "== 판정 입력" 절에 C2·C3 값과 참/거짓. 반복별 값 `out/v12/H10/sim_runs.csv`. 끝 표시 `### H10 시뮬레이션 끝` / `### H10 시뮬레이션 실패`. `--selftest`(w = 0).
7. `analysis_v12/H10_tok_eff/run_h10.sh`: run_h8.sh 틀. `set -euo pipefail`, `OMP_NUM_THREADS=2`, `.venv/bin/python -I -W ignore`로 h10_eval.py → sim_h10.py, 각 로그에 쓰고, `logs/run_h10.log` 마지막에 `### H10 run 끝` / `### H10 run 실패`. 인자 `selftest`면 두 스크립트를 `--selftest`로.

## 3단계: 실행 (모두 expq, GPU 없음)
1. `tokenize_train.py`: expq kind `cpu`, cmd는 smoke venv 파이썬 경로(`out/v11/H4/smoke/venv/bin/python -I analysis_v12/H10_tok_eff/tokenize_train.py ...`), `log` `analysis_v12/H10_tok_eff/logs/tokenize_train.log`, `est_mem_gb` 2, `est_cores` 1, `timeout_h` 1, `outputs` `out/v12/H10/tok_feats.npz`, done/fail marker. (R2b의 `get_encoding`은 tiktoken 캐시를 위해 인터넷을 쓴다. 캐시 폴더는 `out/v12/H10/.tiktoken_cache`로 `TIKTOKEN_CACHE_DIR`를 지정한다.)
2. selftest: `run_h10.sh selftest`를 expq `cpu`(est_mem_gb 1.5, est_cores 2, timeout_h 1).
3. 본 평가: expq `cpu`, `requester_name` "v12 실험 H10", `requester_dispatch` = 네 dispatch id, cmd `bash analysis_v12/H10_tok_eff/run_h10.sh`, `log` `analysis_v12/H10_tok_eff/logs/run_h10.log`, `est_mem_gb` 1.5, `est_cores` 2, `timeout_h` 1, `outputs`(세 로그, `out/v12/H10/tok_oof.npz`, `out/v12/H10/sim_runs.csv`), `done_marker` `### H10 run 끝`, `fail_marker` `### H10 run 실패`.
4. 각 작업마다 PROTOCOL 'S3의 큐 반영 확인: expq'를 그대로 한다(submit 종료 코드와 작업 id, 1분 안에 `cpu_queue.md` 줄, running이면 `ps`·로그 크기, done 뒤 산출물 시각·끝 표시·Traceback 없음). 기다릴 때는 백그라운드 명령을 쓰고 orca 메일 폴링은 하지 않는다.
5. P0가 거짓(주 목표 4쌍 d_P 모두 < +0.010)이어도 h10_eval·sim_h10은 끝까지 돌리고 그대로 보고한다(판정은 S2).

## 4단계: 보고
1. `analysis_v12/H10_tok_eff/result.md`: 실행 정보(토크나이저 manifest 표: 키·출처·커밋·sha256·라이선스·V_k, expq 작업 id·시간·메모리, 확인 내용), 재현 점검 표, P0 표(여섯 입력 × 8쌍, d_P), "자기 계열" 점검표, 군별 표, Δ 표(STK − STY 포함), 설계 6장 표, test 경로 표, 판정 입력 표(설계 7장 각 조건의 값과 참/거짓). 숫자는 로그에서 그대로 옮긴다. 결론은 쓰지 말고 "판정은 S2"라고 적는다. 추측에는 "(추정)".
2. 커밋: 자기 파일만(`analysis_v12/H10_tok_eff/` 아래 네가 만든 코드·로그·result.md). `git add <경로들>` 뒤 `git commit -m ... -- <경로들>`, 푸시 전 `git pull --ff-only --rebase=false`(실패하면 `git pull --rebase`). 한국어 메시지, 끝에 `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`. design.md·spec_S3.md는 S2 파일이니 건드리지 않는다. `out/`(토크나이저 파일 포함)은 커밋하지 않는다.
3. S2에 `worker_done`으로 보고한다(본문: 무엇을 했는지, 판정 입력 숫자 요약, result.md 경로). 실행이 끝났으면 `--outcome succeeded`.

## 채택 뒤 추가 일 (S2가 send로 지시할 때만)
- 설계 8장: `make_v12_H10.py`로 `name_that_llm_v12_H10.ipynb`, `analysis_v12/H10_tok_eff/kaggle_dataset/`(메타데이터·README, 파일은 out/ 사본 경로), `analysis_v12/H10_tok_eff/kernel/`(`kernel-metadata.json` id `blkbeansoymilk/name-that-llm-v12-h10`, `"is_private": true`, 나머지는 `analysis_v11/v11_final/kernel/kernel-metadata.json`과 같게 + 토크나이저 데이터셋; 노트북 사본은 바이트까지 같게)를 만든다. v11과의 diff, JSON 유효성, 네트워크 없이 돌린 로컬 점검(X ≤ 1e-9, M2·SK ±0.0005)을 로그로 남긴다.
- **데이터셋 업로드, 커널 push·실행, Kaggle 제출은 하지 않는다.** S1이 정한다.

## 규칙
- 파일 위치: `analysis_v12/H10_tok_eff/`, 산출물 `out/v12/H10/`, 노트북이면 `name_that_llm_v12_H10.ipynb`.
- 패키지: 공유 `.venv`(scikit-learn 등)와 `out/v11/H4/smoke/venv`(tokenizers, tiktoken)만 쓴다. 공유 `.venv`에 설치하지 않는다.
- 실행 큐: CPU·Kaggle 커널·1GB 넘는 작업은 expq(PROTOCOL 'expq 요청'). 이 실험은 Colab·GPU를 쓰지 않는다(Colab이 필요해지면 S2에 먼저 ask; Colab은 **S4 `ctx_ea59e09f0ee3`** + `out/orchestration/requests.md` 기록).
- 요청 본문(expq는 `requester_dispatch`)에는 반드시 너 자신의 dispatch id를 넣는다.
- 다른 가설 세션의 파일은 고치지 않는다(import·복사만). 기존 파일 삭제·통째 덮어쓰기는 하지 않는다(필요하면 S2에 ask).
- 하위 에이전트(Agent 도구)·helper worker는 쓰지 않는다.
- 재현 점검이 어긋나거나 막히면 S2에 `send --type escalation`, 질문은 `ask`. 숫자에는 그 양의 이름을 붙이고, 추측에는 "(추정)".
