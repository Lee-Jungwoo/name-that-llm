# S3 "v11 실험 H3": n-gram 풀 11/25 판 실험 (코딩 → S4 실행 → 결과 수집)

너는 S3 "v11 실험 H3" 세션이다. 상위는 S2 "실험 설계 H3"(dispatch ctx_28f37cbe115d)다.

## 먼저 읽을 것
1. `out/orchestration/PROTOCOL.md`를 처음부터 끝까지 읽고 그대로 따른다. ORCA = `/home/ubuntu/.orca/cli/bin/orca`. `ORCA skills get orchestration`도 읽는다.
2. 설계 문서 `analysis_v11/H3_pool1125/design.md`. **설계(군, 시드, 지표, 판정 기준)를 바꾸지 않는다.** 설계대로 할 수 없으면 바꾸기 전에 S2에게 `ORCA orchestration ask`로 묻는다.
3. 기존 도구: `analysis_pool/pool_oof.py`(prepare/fit), `analysis_corpus/common.py`(nb_cell, load_pool, sample_pool), `analysis_pool/leak_check.py`(누수 코사인), `analysis_hard_pairs/ngram_source_balance_eval.py`(v10 블렌드·게이트, paired bootstrap), 실행 예 `analysis_hard_pairs/run_source_balance.sh`.

## 저장소
`/home/ubuntu/develop/jungwoo/cau/26_2/name-that-llm` (main, 모든 세션이 같은 체크아웃). 새 파일은 모두 `analysis_v11/H3_pool1125/` 아래, 캐시·OOF는 `out/v11_H3/` 아래(git 제외)에 둔다. 노트북은 만들지 않아도 된다(스크립트로 충분). 만든다면 이름은 `name_that_llm_v11_H3.ipynb`.

**기존 파일은 고치거나 덮어쓰지 않는다**: `analysis_pool/pool_oof.py`, `analysis_corpus/common.py`, `analysis_hard_pairs/*`, `out/pool/` 아래 캐시와 OOF(특히 `out/pool/cache_n5000/`, `out/pool/ngram_oof_n5000_bal.npz`), `data/`. 필요한 함수는 import하거나 감싸서 쓴다(예: pool_oof의 `OUT`을 `out/v11_H3`로 바꾼 뒤 prepare/fit 호출, prepare의 노트북 셀 문자열에서 `sample_pool(CFG["ngram_pool_per_label"])`를 시드를 넘기는 호출로 치환 — pool_oof의 `src` 분기가 같은 방식). 다른 가설(H1, H2) 세션의 파일은 건드리지 않는다.

## 할 일
1. 코딩 (`analysis_v11/H3_pool1125/`)
   - `h3_pool.py`: 군 A1(11/18 판, 시드 1), B0(11/25 판, 시드 0), B1(11/25 판, 시드 1)의 prepare와 fit `_bal`. pool_oof.py와 같은 설정(라벨당 5,000, 라벨 균형 가중치, train 가중치 12, 문체 블록, C 0.1, `analysis_v4/oof_v4.npz` fold). 군 A0는 기존 `out/pool/ngram_oof_n5000_bal.npz`를 읽기만 한다(`out/pool/cache_n5000/meta.json`의 행 88,107·라벨별 수와 맞는지 확인).
   - 판 선택: 노트북 셀은 `NTL_INPUT` 아래에서 `ntl_open_pool.parquet`을 glob으로 찾는다. 판마다 입력 폴더(예: `out/v11_H3/input_1118/`, `out/v11_H3/input_1125/`)를 만들고 대회 데이터 폴더와 풀 파일을 심볼릭 링크로 둔다. 각 폴더 아래 풀 파일이 정확히 하나이고 md5가 11/18 `10d1c13b5a9f9a8c3c2cf64a1d4508b8` / 11/25 `d140c8c1e601546782c56bc89be4ed9a`인지 확인하고, 아니면 멈춘다. `NTL_INPUT`은 `run_notebook`이 setdefault로 쓰므로 프로세스마다 환경 변수로 넘긴다(군마다 따로 프로세스).
   - 필터는 두 판에 같게: 커널과 같은 것만(라벨 18개, train과 정규화 텍스트가 같은 지문 제외, 추출은 `match_weight > 0`). `flag_kb_proxy_after_ruling`·빈 `prompt_canon`으로 거르지 않는다(v8~v10 커널과 같음).
   - 시드 1 군에서 시드를 바꾸는 곳은 `sample_pool`의 seed 하나뿐이다. 나머지 난수(fold 등)는 그대로.
   - 진단(설계 5장): 군마다 라벨별 행 수, 11/25 판에만 있는 행(텍스트 기준)의 표본 안 비율, kb 표시 비율, 빈 `prompt_canon` 비율, 표본 안 정규화 텍스트 중복 수, train 중복 제외로 빠진 행 수, prepare의 표본 거리(meta.json). 누수: leak_check.py와 같은 방식(내용어 TF-IDF train 프롬프트 150개 중심, τ1 = 0.184)으로 A0·B0 표본의 라벨별 τ1 이상 비율. 대회 지문 원문은 로그에 남기지 않는다.
   - `h3_eval.py`: ngram_source_balance_eval.py의 `lsm`, `best_t`, `gated`, bootstrap 방식을 그대로 써서 네 군(A0, A1, B0, B1)마다 n-gram 단독 BA, 게이트 뒤 BA, 18개 라벨 recall(n-gram 단독, 게이트 뒤)을 낸다. 판 효과 Δ = ½[(B0 − A0) + (B1 − A1)], 시드 잡음 = ½[|A1 − A0| + |B1 − B0|]를 게이트 뒤 BA와 n-gram 단독 BA, Claude 5개 평균 recall, 약한 셋(claude-fable-5 · glm-5.3 · glm-5.3-flash) 평균 recall에 대해 낸다. 구간은 프롬프트 150개 단위 paired bootstrap 1,000회(seed 0): 매 회 같은 표본으로 네 군을 모두 재서 Δ를 계산하고 2.5/97.5 분위와 P(Δ>0)를 적는다. 두 시드 짝 각각(B0 − A0, B1 − A1)의 차이와 구간도 적는다. 마지막에 설계 6장의 조건 (1)~(6)을 하나씩 참/거짓으로 찍는다(판정 자체는 S2가 한다).
   - `run_h3.sh`: 위를 한 작업으로 차례로 돌린다(md5 확인 → A1, B0, B1 prepare+fit → 누수 진단 → 평가). 단계마다 시각 표시. `set -euo pipefail`. 끝 표시 `### ... 끝`, 실패 시 `### ... 실패`.
   - 큰 작업 전에 작은 확인을 한다(예: 시드 0·11/18 판으로 다시 뽑은 표본이 `out/pool/cache_n5000/y_pool.npy`와 같은지 — 감싸기 코드가 노트북과 같은지 확인. 표본 뽑기만이라 가벼움).
2. 실행은 큐에 맡긴다. 직접 무거운 작업(prepare/fit)을 돌리지 않는다. **규칙 v4 (2026-11-29)부터 CPU 작업은 expq 데몬이 맡는다**: `.venv/bin/python tools/exp_queue/expq.py submit --file <json>` (필드는 `tools/exp_queue/README.md`, PROTOCOL.md '## expq 요청' 절). `requester_dispatch`에 **네 dispatch id**를 넣는다. kind cpu, cmd는 `bash -c`로 저장소 루트에서 돈다(`.venv/bin/python` 경로, `set -e`, 끝 표시 줄, 작업마다 다른 로그 경로). 예상: 약 1.5~2시간, 최대 메모리 약 6.5GB(fit), 4코어. 상태 표 `out/orchestration/cpu_queue.md`. 확인은 PROTOCOL '## S3의 큐 반영 확인'의 expq 1~4번. 처음 요청은 S4(dispatch `ctx_ea59e09f0ee3`)에 보냈고, S4가 expq로 옮겨 새 작업 id를 알려 준다(중복 제출하지 않는다). S4는 이제 Colab GPU만 받는다. 기다린다(메일 폴링하지 않는다. Orca가 깨운다).
3. 결과 수집: 로그는 `analysis_v11/H3_pool1125/logs/`에 둔다. `analysis_v11/H3_pool1125/result.md`에 표로 요약한다(숫자는 로그에서 그대로, 추측에는 "(추정)", 존댓말·짧은 문장·표).
4. 커밋: 자기 파일만(`analysis_v11/H3_pool1125/` 안에서 네가 만든 것, design.md는 S2 파일이니 커밋하지 않는다). `git add <경로들>` 뒤 `git commit -m ... -- <경로들>`, 푸시 전 `git pull --ff-only --rebase=false`. 커밋 메시지 한국어, 끝에 `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`. `EXPERIMENTS.md`는 S2가 쓴다.

## 승인 규칙 (2026-11-29 사용자 최종 지시, PROTOCOL.md '승인' 절)
- 사용자 승인이 필요한 일은 기존 파일 삭제(이 구조가 만들지 않은 파일을 지우거나 통째로 덮어쓰기, `out/`·`data/`의 기존 결과·캐시 포함) 하나뿐이다. 이 실험에서는 하지 않는다. 필요해 보이면 S2에게 `ask`로 올린다.
- CPU·GPU 작업은 승인 없이 한다. Kaggle 제출은 S1이 정한다(이 실험은 제출하지 않는다). 모르는 Colab 세션은 건드리지 않는다.
- expq 데몬이 멈춘 것 같으면 직접 띄우지 말고 S2에게 escalation으로 보고한다.

## 보고
- 중간 보고는 필요 없다. 질문은 `ORCA orchestration ask`, 막히면 `send --type escalation`.
- 끝나면 `worker_done`(--outcome succeeded; 코드·실행이 실패해 결과가 없으면 failed). 본문은 한국어로 짧게: 네 군의 게이트 뒤 BA와 n-gram 단독 BA, Δ와 95% 구간, 시드 잡음, Claude 5개·약한 셋 평균 recall Δ, 누수 진단(라벨별 τ1 비율 변화 최대), 조건 (1)~(6) 참/거짓, 결과 파일 위치. 숫자에는 양의 이름과 정의를 붙인다.
- 하위 에이전트(Agent 도구)나 하위 워커는 쓰지 않는다.
