# S3 "v11 실험 H10": 동결 DeBERTa Stage 1 피처 위 LR 분기 추가 (코딩 → expq 실행 → 결과 수집)

너는 S3 "v11 실험 H10" 세션이다. 상위는 S2 "실험 설계 H10"(dispatch ctx_6245ca646215)다.

## 먼저 읽을 것
1. `out/orchestration/PROTOCOL.md`를 처음부터 끝까지 읽고 그대로 따른다. ORCA = `/home/ubuntu/.orca/cli/bin/orca`. `ORCA skills get orchestration`도 읽는다.
2. 설계 문서 `analysis_v11/H10_deb_feat_lr/design.md`. **설계(피처, LR, C 격자, 군, w, 지표, 재현 점검, 판정 기준)를 바꾸지 않는다.** 설계대로 할 수 없으면 바꾸기 전에 S2에게 `ORCA orchestration ask`로 묻는다.
3. 기존 코드(읽기만):
   - `analysis_hard_pairs/deb_stage1_train_logits.py`: 피처 추출의 바탕. 모델 정의, 토큰화, 길이순 bs 16.
   - `analysis_v11/H7_lora_mix/h7_eval.py`: 가장 가까운 평가 틀. `lsm`, `best_t`, `gated`, `boot`, fold별 Δ, m 시나리오, 조건 출력. 옮겨 쓰되 H7 파일은 고치지 않는다.
   - `analysis_hard_pairs/ngram_source_balance_eval.py`: v10 `gated()`, `boot()`의 원본. import하면 맨 위 계산이 돌므로 import하지 않는다.
   - `analysis_v11/H1_assign/common.py`: import해서 쓴다(`topic_clusters`, `base_lp`, `sinkhorn_balance`, `fast_clusters`, `bas` 등).
   - `analysis_v11/H6_gamma_nc/gamma_cell.py`: import 가능, `G2`.
   - `analysis_v11/H1_assign/logs/sim.log`: 재현 기준.
   - 단계 B 참고: `analysis_v11/H1_assign/check_cell.py`·`make_v11_H1.py`, `analysis_v11/H6_gamma_nc/make_v11_H6.py`·`check_cell.py`.

## 저장소
- 경로: `/home/ubuntu/develop/jungwoo/cau/26_2/name-that-llm` (main, 모든 세션이 같은 체크아웃).
- 새 파일은 모두 `analysis_v11/H10_deb_feat_lr/` 아래에 둔다. 산출물(npz, csv)은 `out/v11/H10/`(git 제외)에 둔다.
- **기존 파일은 고치거나 덮어쓰지 않는다:** `out/v10/`, `out/v11/H4/`(venv는 실행만 함), `analysis_v10/`, `analysis_v4/`, `analysis_hard_pairs/`, `analysis_v11/`의 다른 가설 폴더, `data/`, `name_that_llm_v10.ipynb`. 다른 가설 세션의 파일은 건드리지 않는다.

## 할 일 (단계 A: 추출 + 평가)

### 1. `extract_feats.py` (설계 3.1절, 3.5절 E1~E3)
- 파이썬은 `out/v11/H4/smoke/venv/bin/python`(torch 2.15 CPU, transformers 5.24)이다. `-I`로 돌릴 때 import가 되는지 먼저 짧게 확인한다(H4가 이 venv에 `-I`용 패키지를 설치한 적이 있다).
- `torch.set_num_threads(4)`, float32, eval 모드. `output_hidden_states=True`로 한 번만 통과시킨다.
- 저장 파일은 `out/v11/H10/feats_stage1_train.npz`다. 키: `feat` [2699,1024] float32, `feat_layers` [2699,5,1024] float16(깊이 8,12,16,20,24), `head_logits` [2699,18] float32, `ids`, `tok_len`, `depths`.
- 진행 줄은 20배치마다 찍는다. 끝에 E1~E3를 숫자로 찍는다. 하나라도 어긋나면 `### H10 추출 실패: 재현 점검`을 찍고 종료 코드 2로 멈춘다(피처 파일은 저장한 뒤 점검). 정상이면 `### H10 추출 끝`을 찍는다.
- 몇 행짜리 작은 시험(예: `--limit 32`, 저장 경로 다르게)은 직접 돌려도 된다. 단 4스레드를 오래 쓰지 않는다. 본 실행은 expq로만 한다.
- 실행 스크립트는 `run_extract.sh`다: `set -euo pipefail`, 시각 표시, 실패 시 `### H10 추출 실패`(trap). 로그는 `analysis_v11/H10_deb_feat_lr/logs/extract.log`.

### 2. `h10_eval.py` (설계 3.2~3.5절, 4·5장)
- 입력:
  - `out/v11/H10/feats_stage1_train.npz`
  - `analysis_v10/oof_v10.npz`(ng_logits, lora_logits, deb_logits, y, ids)
  - `analysis_v4/oof_v4.npz`(fold, prompt_id)
  - `analysis_hard_pairs/out/deb_stage1_train_logits.npz`(점검용)
- `fit_fr(X, y, fold, c_grid)`: fold 밖 표준화와 nested C(내부 4-fold NLL 최소, 같으면 작은 C)로 `LogisticRegression(C, max_iter=5000)`을 학습해 OOF 로그 확률과 C_k를 돌려준다. 단계 B 노트북 셀이 같은 코드를 쓰게 함수 하나로 둔다. 4코어까지 써도 된다(fold 병렬 가능, 결과가 같아야 함).
- 블렌드: blend_w = (1 − w)·(0.2 L_ng + 0.6 L_lora + 0.2 L_deb) + w·L_fr. 게이트는 v10 그대로 둔다. 입력은 ng·lora·deb 셋이고 fold 밖에서 학습한다.
- 처음에 재현 점검 1~4(설계 3.5절)를 찍는다. 어긋나면 `### H10 평가 실패: 재현 점검`을 찍고 종료 코드 2로 멈춘다.
- 군: BASE, **C1(w 0.2)**, **N1**(fold 밖 게이트 전 blend argmax BA로 W = {0, 0.05, 0.1, 0.15, 0.2, 0.3}에서 고름, 같으면 작은 w. w_k를 찍음). 진단: D-w, D-C, D-head, D-layer, D-gate4(설계 3.3절 표).
- 군마다 낼 것: M1, Mb, M2, M3, T_fr, C_k. M2 Δ는 BASE 대비 bootstrap(프롬프트 150개 단위 1,000회, seed 0: 점 추정, 95% 구간, P(Δ>0))으로 낸다. 그 밖에 fold별 Δ와 양수 fold 수, 게이트 뒤 예측이 바뀐 지문 수(고침/망침), 라벨별 recall 변화(|변화| ≥ 0.01), 회사 안 정확도. D-C와 D-layer는 M1·M2만.
- **지문 겹침 지표 F1~F5**(설계 3.4절 표)는 C1의 fr로 반드시 찍는다.
- m 시나리오(설계 3.4절): BASE, C1, N1의 게이트 뒤 점수로 P 6개 + imb + m2를 돌린다. R 20(m18은 1), T-v10과 T-G2. 반복별 값은 `out/v11/H10/sim_runs.csv`에 둔다.
- 마지막에 설계 4장 조건(C1 M2 Δ ≥ +0.003, P ≥ 0.90, 양수 fold ≥ 4, N1 M2 Δ > 0; 기각 조건 Δ ≤ 0 또는 P < 0.70)과 5장 후보 조건 1~3을 하나씩 숫자와 참/거짓으로 찍는다. 이어서 결론 후보 한 줄을 찍는다(판정은 S2가 한다).
- 군별 게이트 뒤 점수, M3 점수, L_fr, C_k를 `out/v11/H10/scores.npz`에 저장한다.
- 끝 표시는 `### H10 평가 끝`, 예외면 `### H10 평가 실패`.
- 실행 스크립트는 `run_h10.sh`다: `set -euo pipefail`, 시각, `.venv/bin/python -I -W ignore analysis_v11/H10_deb_feat_lr/h10_eval.py`, trap. 로그는 `analysis_v11/H10_deb_feat_lr/logs/h10_eval.log`.
- 공유 `.venv`(torch 없음)로 돈다. 피처 npz만 읽는다.
- 피처 파일이 나오기 전에는 가짜 피처(예: 무작위 행렬, 저장 경로 다르게)로 코드 경로와 재현 점검 2~4만 직접 짧게 확인해도 된다.

### 3. 실행은 expq에 맡긴다
`.venv/bin/python tools/exp_queue/expq.py submit --file <json>`으로 낸다. 필드는 `tools/exp_queue/README.md`와 PROTOCOL '## expq 요청' 절에 있다. **`requester_dispatch`에는 S2 id가 아니라 네 dispatch id**를 넣는다. `requester_name`은 "v11 실험 H10"이다.

| 작업 | title | cmd | log | est_mem_gb | est_cores | outputs | done/fail | timeout_h |
|---|---|---|---|---|---|---|---|---|
| 추출 | "v11 H10 DeBERTa Stage 1 피처 추출 (CPU 4코어 약 90분)" | `bash analysis_v11/H10_deb_feat_lr/run_extract.sh` | `.../logs/extract.log` | 5 | 4 | `["out/v11/H10/feats_stage1_train.npz"]` | `### H10 추출 끝` / `### H10 추출 실패` | 3 |
| 평가 | "v11 H10 피처 LR 분기 평가" | `bash analysis_v11/H10_deb_feat_lr/run_h10.sh` | `.../logs/h10_eval.log` | 4 | 4 | `["out/v11/H10/scores.npz", "out/v11/H10/sim_runs.csv"]` | `### H10 평가 끝` / `### H10 평가 실패` | 1 |

- 평가는 추출이 done이 되고 산출물을 직접 확인한 뒤에 낸다.
- **큐 반영 확인은 PROTOCOL '## S3의 큐 반영 확인'의 expq 1~4번을 그대로 한다.**
  1. 작업 id를 기록한다.
  2. 1분 안에 `out/orchestration/cpu_queue.md`에 줄이 생겼는지 확인한다.
  3. running이면 `ps -p <PID> -o pid,etime,rss,cmd`와 로그가 커지는지 확인한다.
  4. done 뒤에는 산출물 시각, 끝 표시, Traceback이 없는지 확인한다.
- 기다릴 때는 백그라운드 명령을 쓴다. orca 메일 폴링은 하지 않는다. 다른 가설의 무거운 작업 뒤에서 기다릴 수 있다(FIFO).
- Colab은 쓰지 않는다. 필요해지면 S4 `ctx_ea59e09f0ee3`에 보내고 `out/orchestration/requests.md`에 한 줄 적는 PROTOCOL 규칙을 따른다.

### 4. 결과 수집과 커밋
- 결과 수집: `analysis_v11/H10_deb_feat_lr/result.md`에 표로 요약한다. 숫자는 로그에서 그대로 옮기고, 추측에는 "(추정)"을 붙인다. 존댓말, 짧은 문장, 표로 쓴다.
- 커밋: 자기 파일만 커밋한다(`extract_feats.py`, `run_extract.sh`, `h10_eval.py`, `run_h10.sh`, `logs/extract.log`, `logs/h10_eval.log`, `result.md`). design.md·spec_S3.md는 S2 파일이라 커밋하지 않는다.
  - `git add <경로들>` 뒤 `git commit -m ... -- <경로들>`로 커밋한다.
  - 푸시 직전에 `git pull --ff-only --rebase=false`를 하고, 실패하면 `git pull --rebase` 뒤 다시 푸시한다.
  - 커밋 메시지는 한국어로 쓰고 끝에 `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`를 붙인다.
  - `EXPERIMENTS.md`는 S2가 쓴다.
- `worker_done`으로 보고한다(아래 '보고').

## 단계 B (S2가 send로 따로 지시할 때만)
판정이 채택이고 설계 5장 후보 조건을 모두 통과하면 S2가 단계 B를 맡긴다. 그 전에는 데이터셋·노트북·커널을 만들지 않는다. 내용은 설계 6장이다.
- 비공개 Kaggle 데이터셋 `ntl-deberta-v10-stage1`(파일 `ntl_deb_v10_stage1.pt`)을 만든다. 원본 파일은 복사본(`out/v11/H10/kaggle_ds/`)이나 하드링크로 올린다.
- `make_v11_H10.py`로 `name_that_llm_v11_H10.ipynb`를 만든다.
- `check_cell.py`로 셀을 점검한다. C1과 게이트 뒤 예측이 완전히 같아야 한다.
- 비공개 커널 폴더 `analysis_v11/H10_deb_feat_lr/kernel/`을 만든다(`"is_private": true`, `dataset_sources`에 `blkbeansoymilk/ntl-deberta-v10-stage1` 추가).
- **커널 실행·push·제출은 하지 않는다.** GPU가 필요한 셀은 로컬에서 돌릴 수 없다. 그래서 점검은 셀 코드를 로컬 피처에 적용하는 방식으로 한다.

## 승인 규칙 (PROTOCOL '승인' 절)
- 사용자 승인이 필요한 일은 기존 파일 삭제 하나뿐이다. 이 구조가 만들지 않은 파일을 지우거나 통째로 덮어쓰는 일이다. 이 실험에서는 하지 않는다. 필요해 보이면 S2에게 `ask`로 올린다.
- Kaggle 제출·커널 실행은 S1이 정한다. 이 실험에서는 하지 않는다.
- expq 데몬이 멈춘 것 같으면 직접 띄우지 말고 S2에게 escalation으로 보고한다.

## 보고
- 중간 보고는 필요 없다. 질문은 `ORCA orchestration ask`로 하고, 막히면 `send --type escalation`을 보낸다.
- 끝나면 `worker_done`을 보낸다. --outcome은 succeeded이고, 실행이 실패해 결과가 없으면 failed다.
- 본문은 한국어로 짧게 쓴다. 숫자에는 양의 이름과 정의를 붙인다. 넣을 것:
  - 추출 점검 E1~E3, 평가 재현 점검 1~4
  - 군별 M1·Mb·M2·M3, M2 Δ [95% 구간] P, 양수 fold 수, C_k, N1의 w_k
  - F1~F5, 진단 군 요약
  - m 시나리오 T-v10·T-G2의 P 평균 Δ̄와 imb Δ
  - 4장·5장 조건 참/거짓
  - 결과 파일 위치, expq 작업 id 두 개
- 하위 에이전트(Agent 도구)나 하위 워커는 쓰지 않는다.
