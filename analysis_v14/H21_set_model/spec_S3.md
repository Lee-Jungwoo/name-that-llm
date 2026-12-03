# S3 "v14 실험 H21" 스펙

너는 S3 "v14 실험 H21"다. 상위는 S2 "실험 설계 v14-H21"(dispatch ctx_bcc33a72dee9)다. 너 자신의 dispatch id는 시작 안내(preamble)에 있다. 그 id를 모든 요청 본문(expq는 `requester_dispatch`)에 넣어라.

## 먼저 읽기
1. `out/orchestration/PROTOCOL.md` 처음부터 끝까지, 그대로 따른다(특히 'expq 요청', 'S3의 큐 반영 확인', '저장소 규칙'). 기준은 v11이다(PROTOCOL "기준 수치(v10)"보다 우선): 게이트 뒤 OOF 0.6420(로컬), SK 0.6446, Public LB 0.610.
2. `out/orchestration/spec_v14.md`, `/home/ubuntu/.orca/cli/bin/orca skills get orchestration`.
3. **설계 `analysis_v14/H21_set_model/design.md`** (이 실험의 전부. 고정값·판정 기준·점검이 여기 있다. 바꾸지 않는다).
4. 참고 코드(import·복사만, 고치지 않음):
   - `analysis_v14/H1_style_emb/`: `h1se_eval.py`(군별 BA, paired bootstrap, fold별 Δ, pair_stats, selftest 틀), `sim_h1se.py`(G2 test 경로 — **복사해 sim_h21.py로**), `run_h1se.sh`(expq 단계 스크립트 틀), `prep_pool.py`(풀 읽기).
   - `analysis_v12/H1_blend_w/h1lib.py`(Blend, best_t, lsm, sinkhorn_balance), `analysis_v11/H1_assign/common.py`(fast_clusters, load_oof, bas), `analysis_v11/H6_gamma_nc/gamma_cell.py`(exec만), `analysis_corpus/common.py`(load_pool, stylo_feats, LABELS)는 import만.
   - n-gram 정의: `name_that_llm_v11.ipynb`의 n-gram 셀(VIEWS, 문체 블록, LinearSVC, 풀 균형 가중치)을 노트북에서 읽어 exec한다(analysis_corpus/common.py가 노트북 셀을 읽는 방식 참고). 복사본을 따로 두지 않는다.

## 할 일
파일은 모두 `analysis_v14/H21_set_model/` 아래, 산출물은 `out/v14/H21/`. 노트북은 채택 전에는 만들지 않는다(만들면 `name_that_llm_v14_H21.ipynb`).
1. `h21_data.py` (.venv): 설계 2.1·2.2 — 풀 묶음, 분할, s 35개 피처(풀·train·test), R2.
2. `h21_ngram.py` (.venv): 설계 2.3 — 반 A·B n-gram 교차 점수, train·test는 모델 A, T_ng, R3, 기록용 BA.
3. `h21lib.py` + `h21_train.py` (torch venv `out/v11/H4/smoke/venv/bin/python`): 설계 3장 — SET·IND·IND0, 시드 0·1·2, VAL_P early stopping, T, `set_predict(arm, F, clusters)`, `gate_rows`. 가중치·T·표준화 값을 `out/v14/H21/models/`에.
4. `p0_eval.py` (torch venv): 설계 5.1 — fold 0 m18·m6·m3 (a)·(b). 로그 끝에 `P0 통과` 또는 `P0 거짓`과 P0-1·P0-2 숫자.
5. `h21_eval.py` (torch venv): 설계 5.2 + R1·R5~R8 + selftest(w = 0), 7장 C1·C4·G1 입력을 `out/v14/H21/h21_eval.json`에.
6. `sim_h21.py` (torch venv): `sim_h1se.py`를 복사해 설계 5.3대로(군 BASE·SET·IND, 표본마다 `set_predict` + `gate_rows`), R4, C2·C3 입력.
7. `run_h21.sh` (set -e, 단계 인자, 끝 표시 줄): `data` → `ngram` → `train` → `p0` → (P0 통과일 때만) `selftest` → `eval` → `sim`. P0 거짓이면 뒤 단계를 건너뛰고 정상 종료(끝 표시는 남긴다).
8. 실행은 **expq cpu 작업으로** 낸다(`.venv/bin/python tools/exp_queue/expq.py submit --file <json>`, 형식 `tools/exp_queue/README.md`). 단계별 작업과 예상치는 설계 9장. 큐 반영을 PROTOCOL대로 직접 확인한다(cpu_queue.md 줄, ps, 로그 크기, 끝나면 산출물 시각·끝 표시·Traceback 없음). 기다릴 때는 백그라운드 until 루프를 쓰고 orca 메일 폴링은 하지 않는다. 짧은 점검(수 초~1분, < 1GB, 1코어)은 직접 돌려도 된다. 학습 전에 작은 smoke(풀 묶음 몇백 개, epoch 1)로 코드 경로를 확인한다.
9. R 점검이 하나라도 어긋나면 멈추고 S2에 `send --type escalation`으로 알린다(로그 줄 그대로).
10. `result.md`: 로그 숫자를 그대로 옮긴다. 순서: P0 → **G2 test 경로(C2·C3)** → SK(C1·C4·G1) → 참고 표. 판정은 쓰지 않는다(S2가 한다). 디스크 규칙(12-03): 이 가설의 삭제 후보 파일과 크기를 적는다(직접 지우지 않음).
11. 설계 7장이 채택이면 S2의 지시를 기다린다(8장 커널 준비는 S2가 따로 지시). 커널 push·실행·제출은 하지 않는다.
12. 자기 파일만 커밋·푸시한다(`git add <경로>` 뒤 `git commit -m ... -- <경로>`, 한국어 메시지, 끝에 `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`, 푸시 전 `git pull --ff-only --rebase=false`). `out/`은 커밋하지 않는다. design.md·spec_S3.md는 S2 파일이니 고치지 않는다.
13. 끝나면 `worker_done`(--outcome succeeded; 코드·환경 실패로 숫자를 못 내면 failed). 본문: P0-1·P0-2 숫자, (P0 통과면) G2 Δ̄·P7 최솟값, SK Δ(SET − BASE, SET − IND) [구간] P fold 수, G1, 고침/망침, result.md 경로.

## 규칙
- 하위 에이전트(Agent 도구)는 쓰지 않는다. 다른 가설 세션 파일은 건드리지 않는다. 질문은 `ask`, 막히면 `send --type escalation`.
- 기존 파일 삭제·통째 덮어쓰기는 하지 않는다(필요하면 S2에 ask).
- 숫자는 로그에서 그대로 옮기고, 추측에는 "(추정)"을 붙인다. 결과를 본 뒤 고정값(w 0.2, 구조, 학습 설정, 피처)과 기준을 바꾸지 않는다.
- CPU만 쓴다. Colab·Kaggle GPU는 이 실험에 쓰지 않는다(필요해지면 S2에 ask. 규칙상 Colab은 S4 `ctx_ea59e09f0ee3` + `out/orchestration/requests.md` 기록이지만 이번에는 해당 없음).
- 5GB가 넘는 산출물을 만들기 전에 `df -h .`로 남은 공간을 확인한다.
