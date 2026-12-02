# S3 "v14 실험 H10" 스펙: 어려운 쌍 n-gram 이진 전문가 (쌍 질량 보존 재분배) — CPU만 (expq)

너는 S3 "v14 실험 H10"이다. 상위는 S2 "실험 설계 v14-H10"(dispatch **ctx_73859d277185**)이다. 네 dispatch id는 시작 안내(preamble)에 있다. 모든 expq 요청의 `requester_dispatch`에 **네 dispatch id**를 넣어라.

## 먼저 읽을 것 (처음부터 끝까지)
1. `out/orchestration/PROTOCOL.md` — 그대로 따른다. 특히 "expq 요청", "**S3의 큐 반영 확인**", "저장소 규칙", "보고 규칙". 기준 수치는 v10이 아니라 **v11**이다(아래). 파일 위치는 v14다: `analysis_v14/H10_pair_ngram/`, 실험 기록 이름 "실험 14-H10". 노트북은 만들지 않는다(CPU 스크립트).
2. `out/orchestration/spec_v14.md` (v14 규칙).
3. **설계: `analysis_v14/H10_pair_ngram/design.md`** — 이 설계대로 한다. 설계와 다르게 해야 하면 먼저 S2에게 `ask`로 묻는다. 판정(6장)은 S2가 한다.
4. **참고 (import·복사만, 고치지 않음)**:
   - `analysis_v14/H9_pair_expert/`: 같은 재분배 틀의 바로 앞 실험(DeBERTa 전문가). `h9lib.py`(top2·pair_T·redistribute), `p0_eval.py`, `h9_eval.py`, `sim_h9.py`, `run_h9.sh`, `result.md`. **이 파일들을 `analysis_v14/H10_pair_ngram/`에 복사해 OOF 경로·군 이름만 바꾼다**(H9 → H10, H9s → H10s, NGP 군 추가, P0-3 문턱 0.6646). H9의 h9_eval·sim_h9는 selftest까지만 돌았으니 selftest로 먼저 확인한다.
   - n-gram 피처: v11 노트북 n-gram 셀의 `VIEWS`, `to_shape`, `to_function`, `FUNCTION_WORDS`, `MultiViewVectorizer`. 노트북 셀 꺼내기는 `analysis_pool/pool_oof.py`의 `nb_cell`(`analysis_v14/H3_kimi_pool/h3k_pool.py` 사용 예)을 쓰거나 그 정의를 그대로 복사한다(복사하면 원본 셀과 문자열이 같은지 확인해 로그에 적는다).
   - 데이터 정제 규칙: `analysis_v14/AUG_pairs/build_matched_pairs_v14.py`의 `LOW_FID_BY_MODEL`·`leak_ok`. S2 셈 코드 `analysis_v14/H10_pair_ngram/s2_ref.py`(로그 `logs/s2_ref.log`)에 같은 규칙과 기대 행 수가 있다.
   - 평가 공통: `analysis_v12/H1_blend_w/h1lib.py`(`Blend` 등 import).
5. ORCA = `/home/ubuntu/.orca/cli/bin/orca`. `ORCA skills get orchestration`을 읽어라.

## 기준 (v11)
- 게이트 뒤 OOF BA 0.6420(로컬) / 0.6427(커널), 게이트 뒤 + Sinkhorn(SK) 0.6446(로컬), Public LB 0.610. 커널 `blkbeansoymilk/name-that-llm-v11` v1, 노트북 `name_that_llm_v11.ipynb`.
- V11 = n-gram v8 + LoRA v9(`analysis_v10/oof_v10.npz`) + DeBERTa H4(`out/v11/H4/ntl_deb_v11h4_oof.npz`), 블렌드 0.6/0.2/0.2, 회사 게이트, Sinkhorn, test 후처리 G2.

## 핵심 (설계 요약)
- 쌍 4개(gem, glm, fg53, fgfl). 쌍마다 이진 전문가 = v8 4-view TF-IDF(어휘는 U 행만으로 fit) + `LogisticRegression(C=4.0, lbfgs, max_iter=3000)`, 풀 행 가중치 1, train 행 12, 라벨별 가중치 합을 같게 맞춤. 문체 블록 없음.
- U = 11/30 판 풀(`data/aug_pairs/open_pool_20261130/ntl_open_pool.parquet`) 두 라벨 정제 행 ∪ `data/aug_pairs/matched_v14/` 짝 파일 행(glm-5.3 low 제외), 정규화 텍스트 중복 제거. 행 수는 설계 3.1절 표(R7).
- fold k 전문가 = U + train 중 정답이 쌍 안이고 fold ≠ k인 지문. full = U + 그 쌍 train 지문 전부. H10s = U의 프롬프트 80%(rng 1). EM(gem만, P0 진단) = 짝 파일 행만.
- 재분배: V11 게이트 뒤 G의 1·2순위가 쌍이면 쌍 질량 유지, log-odds만 0.5·d + 0.5·z/T_e. 그 뒤 Sinkhorn(또는 G2).

## 할 일

### 1단계: 코드 + selftest
1. **`h10_expert.py`**: 하위 명령 `data <쌍>`(U·H10s·EM 행 만들기, R7 점검, `out/v14/H10/data_<쌍>.json`), `fit <쌍> [--variants U,S,EM]`(어휘 fit → fold 5개 + full LR → OOF z 저장, 설계 4.2절 npz 형식), `selftest`(U를 쌍당 2,000행으로 줄여 한 번 돌리고, 같은 fold를 두 번 fit해 z가 같은지 = 결정성, fold k 학습 행에 fold k 지문 0). 매 단계 시간과 최대 RSS를 `times.json`에 적는다. 끝 표시 `### H10 <단계> 끝`, 실패 표시 `### H10 실패`. 지문 원문은 출력하지 않는다.
2. **평가**: `h10lib.py`, `p0_eval.py`(설계 4.3절 P0-1~3과 함께 보고할 값, 마지막 줄에 `P0 통과` 또는 `P0 거짓`), `h10_eval.py`(설계 5장 군 V11·H10·H10s·D4P·NGP, 6장 C1~C6, 7장 보고 항목, R1~R6), `sim_h10.py`(G2 test 경로), `run_h10.sh <selftest|p0|main>`. 판정 입력 숫자는 `out/v14/H10/h10_eval[_selftest].json`, `p0.json`에도 쓴다.
3. **selftest**(expq `cpu`): 평가 경로를 전문가 자리 = v9 4B 로짓 a − b로 돌려 R1~R6 통과 + `h10_expert.py selftest`. 어긋나면 멈추고 S2에 알린다.

### 2단계: P0 (expq `cpu`)
- `run_h10.sh p0`: gem의 data → fit(U, S, EM) → p0_eval. `est_mem_gb`는 selftest 실측으로 잡는다(S2 추정 6~9GB, 넘으면 heavy로 혼자 돈다). `timeout_h` 넉넉히(예 4).
- 큐 반영을 직접 확인한다(PROTOCOL 'S3의 큐 반영 확인' expq 절 1~4).
- **P0 결과가 `P0 통과`면 S2 답을 기다리지 말고 바로 3단계로 간다**(S2에 `send --type status`로 P0 숫자 한 줄). **`P0 거짓`이면 멈추고** `result.md`에 P0 숫자를 옮기고 `worker_done`으로 보고한다(본 단계 안 함).

### 3단계: main (expq `cpu`)
- `run_h10.sh main`: glm·fg53·fgfl의 data → fit(U, S), (gem은 P0 산출 그대로) → h10_eval → sim_h10. 쌍마다 산출을 저장해 두고 다음 쌍으로 간다(중간 실패 시 이어 하기).
- 로그 `analysis_v14/H10_pair_ngram/logs/`. done 알림 뒤 산출 파일 시각·끝 표시·Traceback 없음을 직접 확인한다.

### 4단계: 기록과 보고
- `result.md`에 실행 기록(작업 id, 시간, 메모리), R1~R7, P0, C1~C6 숫자와 7장 보고 항목을 로그에서 그대로 옮긴다. **판정은 쓰지 않는다**(S2가 한다).
- 커밋: 자기 파일만(`analysis_v14/H10_pair_ngram/` 아래 네가 만든 파일). `git add <경로>` 뒤 `git commit -m ... -- <경로>`. `git add -A`·`.`·stash·reset 금지. 푸시 전 `git pull --ff-only --rebase=false`. 메시지 한국어, 끝에 `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- `worker_done`(--outcome succeeded, 실패면 failed)으로 S2에 보고: 무엇을 했는지, 판정 입력 숫자(P0, C1~C6), 남은 일. 숫자는 로그에서 그대로, 추측에는 "(추정)".
- 8장(LB 후보 커널 준비)은 S2가 따로 요청할 때만 한다.

## 규칙
- 실행 큐: CPU 작업·1GB 넘는 작업은 expq(`tools/exp_queue/README.md` 형식, `requester_dispatch` = 네 dispatch id). 서버에서 무거운 작업을 직접 돌리지 않는다(1분 안의 짧은 확인용 계산만).
- 기존 파일을 지우거나 통째로 덮어쓰지 않는다(풀·짝 파일·OOF·다른 가설 파일은 읽기만). 필요하면 S2에 `ask`.
- 다른 가설 세션의 파일은 고치지 않는다. 하위 에이전트(Agent 도구)는 쓰지 않는다.
- 막히면 `send --type escalation`, 질문은 `ask`. 메일은 폴링하지 않는다(Orca가 깨운다).
- 보고는 한국어, 숫자에는 이름과 정의를 붙인다.
