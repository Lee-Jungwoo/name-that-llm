# S3 "v11 실험 H8": 확신 높은 예측을 가짜 라벨로 n-gram 재학습 (코딩 → expq 실행 → 결과 수집)

너는 S3 "v11 실험 H8" 세션이다. 상위는 S2 "실험 설계 H8"(dispatch ctx_5327e0866a6b)다.

## 먼저 읽을 것
1. `out/orchestration/PROTOCOL.md`를 처음부터 끝까지 읽고 그대로 따른다. ORCA = `/home/ubuntu/.orca/cli/bin/orca`. `ORCA skills get orchestration`도 읽는다.
2. 설계 문서 `analysis_v11/H8_pseudo_ngram/design.md`. **설계(가짜 라벨 규칙, 군, τ·상한·가중치, 지표, 판정 기준)를 바꾸지 않는다.** 설계대로 할 수 없으면 바꾸기 전에 S2에게 `ORCA orchestration ask`로 묻는다.
3. 기존 코드(읽기만, 고치지 않음):
   - `analysis_pool/pool_oof.py`: `notebook_defs()`, `load_cache()`, `stack_blocks()`, `csr_parts()`, `require_memory()`, `PeakMemory`, `fit()`. import해서 쓴다(`OUT`은 `out/pool`이고 캐시 `out/pool/cache_n5000/`을 읽기만 한다. 결과는 `out/v11/H8/`에 쓴다). 새 fit 함수는 `pool_oof.fit`의 `n5000_bal` 경로를 그대로 옮기고, `stack_blocks` parts에 가짜 행 블록 `(csr_parts(Xt), stylo_block(St[S_k], stats), S_k)`를 셋째로 더하고, 라벨·가중치 배열 끝에 ŷ[S_k]·w_pl을 붙이는 것만 다르게 한다. 문체 통계 `stats`는 `St[a]`로만(가짜 행 제외). fold 순서와 `notebook_defs()` 호출 순서를 지켜 전역 난수 상태를 맞춘다.
   - `analysis_hard_pairs/ngram_source_balance_eval.py`: `gated()`, `best_t`, `lsm`, `boot()`. import하면 맨 위에서 계산을 돌리므로 같은 코드로 옮겨 쓴다.
   - `analysis_v11/H8_pseudo_ngram/pl_precheck.py`(S2 파일): 가짜 라벨 고르는 `select()`와 conf 정의. 같은 코드를 쓴다(import하면 실행되므로 옮겨 쓴다).
   - `analysis_v11/H1_assign/common.py`: `topic_clusters`, `base_lp`(M3). import해도 된다(노트북을 읽기만 함).
   - 참고: `analysis_v11/H3_pool1125/h3_pool.py`·`run_h3.sh`(pool_oof를 감싼 예, 메모리 대기), `analysis_v11/H7_lora_mix/h7_eval.py`(평가·bootstrap·M3 예).

## 저장소
`/home/ubuntu/develop/jungwoo/cau/26_2/name-that-llm` (main, 모든 세션이 같은 체크아웃). 새 파일은 모두 `analysis_v11/H8_pseudo_ngram/` 아래, 산출물(npz)은 `out/v11/H8/`(git 제외). **기존 파일은 고치거나 덮어쓰지 않는다**: `analysis_pool/`, `analysis_corpus/`, `analysis_hard_pairs/`, `analysis_v10/`, `analysis_v4/`, `analysis_v11/`의 다른 가설 폴더, `out/pool/`(특히 `cache_n5000/`, `ngram_oof_n5000_bal.npz`), `data/`, `name_that_llm_v10.ipynb`. 다른 가설 세션의 파일은 건드리지 않는다.

## 할 일 (단계 A: 평가)
1. `analysis_v11/H8_pseudo_ngram/h8_fit.py`: 하위 명령
   - `repro`: 설계 3.3절 1번. 가짜 행 0개로 fold 0만 fit, `n5000_bal` fold 0 행과 최대 절대 차이·argmax 다른 행 수를 찍는다. 기준(≤ 1e-6, 0개)을 못 넘으면 `### H8 실패: 재현 점검 1` 줄을 찍고 종료 코드 2.
   - `fit <군>`: 군 P1, D1, D2, D3(설계 3.2절). 가짜 라벨은 설계 3.1절 1~2번(G0 = v10 `gated(z["ng_logits"])`, conf = max softmax(G0), τ, 상한 floor(cap × len(b) / 18), conf 높은 순 stable). D3만 라벨을 정답 y로. fold마다 가짜 행 수·가짜 라벨 정확도·fit 시간·반복 수·메모리를 찍고, OOF와 fold별 가짜 행 번호를 `out/v11/H8/ngram_oof_<군>.npz`에 저장한다. 시작 전·fold마다 `require_memory`(pool_oof와 같음, fold 대기 30분).
2. `analysis_v11/H8_pseudo_ngram/h8_eval.py`: 설계 3.3절 2~4번 재현 점검(어긋나면 `### H8 실패: 재현 점검` 후 종료 코드 2), 3.4절 지표(M0, Mb, M2, M3, Δ와 bootstrap, fold별 Δ와 양수 fold 수, v10 커널 n-gram 기준 Δ 한 줄), 3.5절 진단(가짜 라벨 품질, 가짜 행/나머지 정확도, 주제 끌림 비율, 바뀐 지문 고침/망침, 라벨별 recall |변화| ≥ 0.01과 약한 셋 평균, T_ng, fit 기록)을 군마다 찍는다. 마지막에 설계 5장 조건(P1 M2 Δ ≥ +0.003, P ≥ 0.90, 양수 fold ≥ 4; 기각 조건 Δ ≤ 0 또는 P < 0.70)을 숫자와 참/거짓으로 찍고, 5장 규칙에 따른 결론 후보 한 줄을 찍는다(판정 자체는 S2가 한다). 군별 게이트 뒤 점수와 M3 점수를 `out/v11/H8/scores.npz`에 저장.
3. `analysis_v11/H8_pseudo_ngram/run_h8.sh`: `set -euo pipefail`, 단계마다 시각 표시, 순서: repro → fit P1 → fit D1 → fit D2 → fit D3 → eval. 파이썬은 `.venv/bin/python -I -W ignore`. 끝 표시 `### H8 끝`, 실패 시 `### H8 실패` (trap ERR). 로그 `analysis_v11/H8_pseudo_ngram/logs/run_h8.log`, 평가 출력은 `logs/h8_eval.log`에도 tee.
   - 큰 작업 전 작은 확인: 몇 초~수 분짜리 import·문법 점검, 가짜 라벨 고르기만(fit 없이) P1이 805행·정확도 0.925·fold별 `[167, 170, 162, 156, 150]`인지 확인은 직접 돌려도 된다. fit(repro 포함)은 expq로만 돌린다. 원한다면 작은 행렬(예: 풀 400행)로 가짜 행 블록 조립이 `sparse.vstack` 방식과 비트 단위로 같은지 확인하는 selftest를 넣어라(가볍다).
4. 실행은 expq에 맡긴다: `.venv/bin/python tools/exp_queue/expq.py submit --file <json>` (필드는 `tools/exp_queue/README.md`, PROTOCOL '## expq 요청' 절). kind `cpu`, `title` "v11 H8 가짜 라벨 n-gram 재학습", `requester_name` "v11 실험 H8", **`requester_dispatch`에 네 dispatch id**(S2 id가 아니라 네 것), `cmd` "bash analysis_v11/H8_pseudo_ngram/run_h8.sh", `log` "analysis_v11/H8_pseudo_ngram/logs/run_h8.log", `est_mem_gb` 7, `est_cores` 4, `outputs` ["out/v11/H8/ngram_oof_P1.npz", "out/v11/H8/scores.npz"], `done_marker` "### H8 끝", `fail_marker` "### H8 실패", `timeout_h` 4. **큐 반영 확인은 PROTOCOL '## S3의 큐 반영 확인'의 expq 1~4번을 그대로 한다**(작업 id 기록, 1분 안에 `out/orchestration/cpu_queue.md` 줄 확인, running이면 `ps -p <PID> -o pid,etime,rss,cmd`와 로그 증가 확인, done 뒤 산출물 시각·끝 표시·Traceback 없음 확인. 기다릴 때는 백그라운드 명령, orca 메일 폴링 금지). Colab은 쓰지 않는다(필요해지면 S4 `ctx_ea59e09f0ee3`에 보내고 `out/orchestration/requests.md`에 한 줄 기록하는 PROTOCOL 규칙을 따른다). 다시 낼 때는 로그 경로를 바꾼다(`run_h8_r2.log` 등).
5. 결과 수집: `analysis_v11/H8_pseudo_ngram/result.md`에 표로 요약(숫자는 로그에서 그대로, 추측에는 "(추정)", 존댓말·짧은 문장·표).
6. 커밋: 자기 파일만(`h8_fit.py`, `h8_eval.py`, `run_h8.sh`, `logs/run_h8.log`, `logs/h8_eval.log`, `result.md`. `design.md`·`spec_S3.md`·`pl_precheck.py`·`logs/pl_precheck.log`는 S2 파일이라 커밋하지 않는다). `git add <경로들>` 뒤 `git commit -m ... -- <경로들>`, 푸시 직전 `git pull --ff-only --rebase=false`(실패하면 `git pull --rebase` 후 다시). 커밋 메시지 한국어, 끝에 `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`. `EXPERIMENTS.md`는 S2가 쓴다.
7. `worker_done`으로 보고한다(아래 '보고').

## 단계 B (S2가 send로 따로 지시할 때만)
판정이 채택이면 S2가 단계 B를 맡긴다. 그 전에는 노트북·커널을 만들지 않는다. 내용은 설계 6장: `make_v11_H8.py`로 `name_that_llm_v11_H8.ipynb` 생성(v10 + 가짜 라벨 재학습 셀, CFG `use_pseudo_ngram`, `pl_tau`, `pl_cap`, `pl_weight`), `check_cell.py`로 노트북 셀 OOF 점검(expq `cpu`), 비공개 커널 폴더 `analysis_v11/H8_pseudo_ngram/kernel/`(`"is_private": true`, v10 가중치 데이터셋). **커널 실행·push·제출은 하지 않는다.**

## 승인 규칙 (PROTOCOL '승인' 절)
- 사용자 승인이 필요한 일은 기존 파일 삭제(이 구조가 만들지 않은 파일을 지우거나 통째로 덮어쓰기) 하나뿐이다. 이 실험에서는 하지 않는다. 필요해 보이면 S2에게 `ask`로 올린다.
- Kaggle 제출·커널 실행은 S1이 정한다(이 실험은 하지 않는다).
- expq 데몬이 멈춘 것 같으면(`expq.py status`가 실행 중이 아님) 직접 띄우지 말고 S2에게 escalation으로 보고한다.

## 보고
- 중간 보고는 필요 없다. 질문은 `ORCA orchestration ask`, 막히면 `send --type escalation`.
- 끝나면 `worker_done`(--outcome succeeded; 실행이 실패해 결과가 없으면 failed). 본문은 한국어로 짧게: 재현 점검 1~4 결과, 군별 M0·Mb·M2·M3와 M2 Δ [95% 구간] P, 양수 fold 수, fold별 가짜 라벨 수·정확도, 주제 끌림 비율(BASE → P1), 5장 조건 참/거짓, 결과 파일 위치, expq 작업 id. 숫자에는 양의 이름과 정의를 붙인다.
- 하위 에이전트(Agent 도구)나 하위 워커는 쓰지 않는다.
