# S3 "v11 실험 H9": gemini-3.7 · 3.8 공개 짝 데이터를 n-gram 풀에 더하기 (코딩 → expq 실행 → 결과 수집)

너는 S3 "v11 실험 H9" 세션이다. 상위는 S2 "실험 설계 H9"(dispatch ctx_85c83f1cfa97)다.

## 먼저 읽을 것
1. `out/orchestration/PROTOCOL.md`를 처음부터 끝까지 읽고 그대로 따른다. ORCA = `/home/ubuntu/.orca/cli/bin/orca`. `ORCA skills get orchestration`도 읽는다.
2. 설계 문서 `analysis_v11/H9_aug_gemini/design.md`. **설계(필터, 풀 표본 규칙, 가중치, 군, 지표, 판정 기준)를 바꾸지 않는다.** 설계대로 할 수 없으면 바꾸기 전에 S2에게 `ORCA orchestration ask`로 묻는다.
3. 기존 코드(읽기만, 고치지 않음):
   - `analysis_v11/H3_pool1125/h3_pool.py`·`run_h3.sh`·`h3_eval.py`: pool_oof를 감싼 예(입력 폴더 심볼릭 링크, `patch_seed`, `check_aligned`, `leak_space`, 메모리 대기). import해서 써도 된다(`leak_space`, `check_aligned` 등). 고치지 않는다.
   - `analysis_pool/pool_oof.py`: `prepare`, `fit`, `notebook_defs`, `load_cache`, `stack_blocks`, `csr_parts`, `run_notebook`, `nb_cell`, `require_memory`, `PeakMemory`. `pool_oof.OUT`을 `out/v11_H9/<군>/`으로 바꿔 쓴다.
     - prepare: n-gram 셀의 `ng_pool = sample_pool(CFG["ngram_pool_per_label"])` 한 줄을 `ng_pool = pd.concat([sample_pool(CFG["ngram_pool_per_label"], seed=<s>), AUG_ROWS], ignore_index=True)`로 바꾼다(`AUG_ROWS`는 `run_notebook`의 extra로 넣는다. 열은 `text`, `model`, `match_weight`(1.0)). 기본 표본 행 수 R0도 meta에 남긴다.
     - fit: `pool_oof.fit`의 `n5000_bal` 경로를 그대로 옮기고 `w_pool` 한 줄만 설계 3장 3번 식(R0 / 18 / counts)으로 바꾼다. fold 순서와 `notebook_defs()` 호출 순서를 지켜 전역 난수 상태를 맞춘다. train 가중치 12.
   - `analysis_hard_pairs/ngram_source_balance_eval.py`: `gated()`, `best_t`, `lsm`, `pair_aucs`, `boot()`. import하면 맨 위에서 계산을 돌리므로 H3 `h3_eval.py`처럼 잘라 exec하거나 옮겨 쓴다.
   - `analysis_v11/AUG_pairs/check_public_aug.py`(S5): 열 이름, em dash, 단어 수, `sim_tr`(cos_train) 계산 방식 참고. import하지 말고 같은 계산을 옮겨 쓴다.
   - `analysis_v11/H1_assign/common.py`: `topic_clusters`, `base_lp`(M3, 참고 지표). import해도 된다.
4. 데이터(읽기만): `data/aug_pairs/c0nn1e_gemini_37_38/generations.csv`, `data/aug_pairs/markbarney_five_models_1k/passages.csv`, `data/open-pool/ntl_open_pool.parquet`(11/18, md5 `10d1c13b5a9f9a8c3c2cf64a1d4508b8`), `data/name-that-llm/`. S5 결과 `out/aug_pairs/quality_check.json`.

## 저장소
`/home/ubuntu/develop/jungwoo/cau/26_2/name-that-llm` (main, 모든 세션이 같은 체크아웃). 새 파일은 모두 `analysis_v11/H9_aug_gemini/` 아래, 산출물은 `out/v11_H9/`(git 제외). **기존 파일은 고치거나 덮어쓰지 않는다**: `analysis_pool/`, `analysis_corpus/`, `analysis_hard_pairs/`, `analysis_v10/`, `analysis_v4/`, `analysis_v11/`의 다른 폴더(H3, AUG_pairs 포함), `out/pool/`, `out/v11_H3/`, `data/`, `name_that_llm_v10.ipynb`. 다른 가설 세션의 파일은 건드리지 않는다.

## 할 일 (단계 A: 실험)
1. `analysis_v11/H9_aug_gemini/h9_pool.py` 하위 명령:
   - `filter`: 설계 2장 필터. 단계마다 출처·라벨별 남은 행 수, sim·cos 최대와 99% 분위, 다시 잰 τ1을 찍는다. `has_em_dash` 열이 `text.str.contains("—")`와 같은지 확인한다. 결과를 `out/v11_H9/aug_rows.parquet`(text, model, source, id, n_words, sim, cos)로 저장. 행 수가 설계 2장 기대 범위를 벗어나거나 τ1이 0.184 ± 0.0005가 아니면 `### H9 실패: 필터` 줄을 찍고 종료 코드 2.
   - `check`: 설계 4.1절 1·2번(벡터화 없음). 표본 재현(시드 0 → `out/pool/cache_n5000`, 시드 1 → `out/v11_H3/A1/cache_n5000`), B0·B1 표본의 앞 R0행이 같은지, 더할 행 0개일 때 가중치 식이 v10 식과 같은지.
   - `repro`: 설계 4.1절 3번. A0 캐시로 fold 0만 새 fit 코드를 돌려 기존 OOF fold 0 행과 비교(최대 절대 차이 ≤ 1e-6, argmax 다른 행 0개). 못 넘으면 `### H9 실패: 재현 점검 3`, 종료 코드 2.
   - `prepare B0|B1`, `fit B0|B1`: 설계 3·4장. 시작 전·fold마다 메모리 검사(H3처럼 최대 120분 기다림, fold 대기 30분). fit 기록(fold별 시간, 반복 수, 최대 메모리)을 찍는다.
2. `analysis_v11/H9_aug_gemini/h9_eval.py`: 설계 4.1절 4번 재현 점검(어긋나면 `### H9 실패: 재현 점검 4`, 종료 코드 2), 5장 지표(M2, 쌍 AUC, gemini 4개 recall, 다른 회사 14개 평균 recall, 3.7·3.8 예측 수, 상호 오답, M0, n-gram 단독 쌍 AUC, M3 참고)를 군마다 찍고, Δ·두 짝·시드 잡음·bootstrap 95% 구간·P를 찍는다. 7장 진단. 라벨별 게이트 뒤 recall 18개 표. 마지막에 설계 6장 조건 (1)~(6)과 기각 조건을 숫자와 참/거짓으로 찍고 결론 후보 한 줄(판정은 S2가 한다). 군별 게이트 뒤 점수를 `out/v11_H9/scores.npz`에 저장.
3. Kaggle 데이터셋 확인(가벼움, 직접 해도 됨): `kaggle datasets files c0nn1e/ntl-gemini-37-38-flash-matched-pairs`, `kaggle datasets files markbarney/ntl-matched-passages-five-models-1k`가 되는지(공개·파일 이름) 확인하고 결과만 적는다. 받지 않는다.
4. `analysis_v11/H9_aug_gemini/run_h9.sh`: `set -euo pipefail`, 단계마다 시각 표시, 순서: filter → check → repro → prepare B0 → fit B0 → prepare B1 → fit B1 → eval. 파이썬은 `.venv/bin/python -I -W ignore`. 끝 표시 `### H9 끝`, 실패 시 `### H9 실패` (trap ERR). 로그 `analysis_v11/H9_aug_gemini/logs/run_h9.log`, 평가 출력은 `logs/h9_eval.log`에도 tee, 필터 출력은 `logs/h9_filter.log`에도 tee.
   - 몇 초~수 분짜리 import·문법 점검, `check`(벡터화 없음)는 직접 돌려도 된다. `filter`(TF-IDF 누수 공간, 약 3GB), `repro`, prepare, fit은 expq로만 돌린다.
5. 실행은 expq에 맡긴다: `.venv/bin/python tools/exp_queue/expq.py submit --file <json>` (필드는 `tools/exp_queue/README.md`, PROTOCOL '## expq 요청' 절). kind `cpu`, `title` "v11 H9 gemini 3.7·3.8 공개 데이터 n-gram 풀", `requester_name` "v11 실험 H9", **`requester_dispatch`에 네 dispatch id**(S2 id가 아니라 네 것), `cmd` "bash analysis_v11/H9_aug_gemini/run_h9.sh", `log` "analysis_v11/H9_aug_gemini/logs/run_h9.log", `est_mem_gb` 8.5, `est_cores` 4, `outputs` ["out/v11_H9/B0/ngram_oof_n5000_bal.npz", "out/v11_H9/B1/ngram_oof_n5000_bal.npz", "out/v11_H9/scores.npz"], `done_marker` "### H9 끝", `fail_marker` "### H9 실패", `timeout_h` 4. **큐 반영 확인은 PROTOCOL '## S3의 큐 반영 확인'의 expq 1~4번을 그대로 한다**(작업 id 기록, 1분 안에 `out/orchestration/cpu_queue.md` 줄 확인, running이면 `ps -p <PID> -o pid,etime,rss,cmd`와 로그 증가 확인, done 뒤 산출물 시각·끝 표시·Traceback 없음 확인. 기다릴 때는 백그라운드 명령, orca 메일 폴링 금지). Colab은 쓰지 않는다(필요해지면 S4 `ctx_ea59e09f0ee3`에 보내고 `out/orchestration/requests.md`에 한 줄 기록하는 PROTOCOL 규칙을 따른다). 다시 낼 때는 로그 경로를 바꾼다(`run_h9_r2.log` 등).
6. 결과 수집: `analysis_v11/H9_aug_gemini/result.md`에 표로 요약(숫자는 로그에서 그대로, 추측에는 "(추정)", 존댓말·짧은 문장·표).
7. 커밋: 자기 파일만(`h9_pool.py`, `h9_eval.py`, `run_h9.sh`, `logs/*.log`, `result.md`. `design.md`·`spec_S3.md`는 S2 파일이라 커밋하지 않는다). `git add <경로들>` 뒤 `git commit -m ... -- <경로들>`, 푸시 직전 `git pull --ff-only --rebase=false`(실패하면 `git pull --rebase` 후 다시). 커밋 메시지 한국어, 끝에 `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`. `EXPERIMENTS.md`는 S2가 쓴다.
8. `worker_done`으로 보고한다(아래 '보고').

## 단계 B (S2가 send로 따로 지시할 때만)
판정이 채택이면 S2가 단계 B를 맡긴다. 그 전에는 노트북·커널을 만들지 않는다. 내용은 설계 8장: `name_that_llm_v11_H9.ipynb`(v10 + n-gram 풀 로딩에 필터·붙이기·가중치, CFG `ngram_aug_gemini`), 노트북 셀 OOF가 B0과 같은지 점검(expq `cpu`), 비공개 커널 폴더 `analysis_v11/H9_aug_gemini/kernel/`(`"is_private": true`, v10 가중치 데이터셋 + 두 공개 데이터셋). **커널 실행·push·제출은 하지 않는다.**

## 승인 규칙 (PROTOCOL '승인' 절)
- 사용자 승인이 필요한 일은 기존 파일 삭제(이 구조가 만들지 않은 파일을 지우거나 통째로 덮어쓰기) 하나뿐이다. 이 실험에서는 하지 않는다. 필요해 보이면 S2에게 `ask`로 올린다.
- Kaggle 제출·커널 실행은 S1이 정한다(이 실험은 하지 않는다).
- expq 데몬이 멈춘 것 같으면(`expq.py status`가 실행 중이 아님) 직접 띄우지 말고 S2에게 escalation으로 보고한다.

## 보고
- 중간 보고는 필요 없다. 질문은 `ORCA orchestration ask`, 막히면 `send --type escalation`.
- 끝나면 `worker_done`(--outcome succeeded; 실행이 실패해 결과가 없으면 failed). 본문은 한국어로 짧게: 필터 뒤 행 수(출처·라벨별), 재현 점검 1~4 결과, 군별 M2·쌍 AUC·M0, M2 Δ [95% 구간] P·두 짝·시드 잡음, 쌍 AUC Δ, 다른 회사 recall Δ, 3.8 예측 수 변화, 6장 조건 참/거짓, Kaggle 데이터셋 확인 결과, 결과 파일 위치, expq 작업 id. 숫자에는 양의 이름과 정의를 붙인다.
- 하위 에이전트(Agent 도구)나 하위 워커는 쓰지 않는다.
