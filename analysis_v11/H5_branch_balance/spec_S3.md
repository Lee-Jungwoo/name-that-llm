# S3 "v11 실험 H5": 분기별 예측 비율 보정 뒤 블렌드 (코딩 → expq 실행 → 결과 수집)

너는 S3 "v11 실험 H5" 세션이다. 상위는 S2 "실험 설계 H5"(dispatch ctx_e279aee81609)다.

## 먼저 읽을 것
1. `out/orchestration/PROTOCOL.md`를 처음부터 끝까지 읽고 그대로 따른다. ORCA = `/home/ubuntu/.orca/cli/bin/orca`. `ORCA skills get orchestration`도 읽는다.
2. 설계 문서 `analysis_v11/H5_branch_balance/design.md`. **설계(군, 매개변수, 지표, 판정 기준)를 바꾸지 않는다.** 설계대로 할 수 없으면 바꾸기 전에 S2에게 `ORCA orchestration ask`로 묻는다.
3. 기존 코드(읽기만, import해서 씀): `analysis_hard_pairs/ngram_source_balance_eval.py`(v10 블렌드·게이트 `gated()`, `best_t`, `lsm`, `boot()`), `analysis_v11/H1_assign/common.py`(노트북 셀 30·32의 `topic_clusters`, `center_by_cluster`, `sinkhorn_balance`를 노트북에서 읽는 방식, `base_lp`, `fast_clusters`, 빠른 `bas`), `analysis_v11/H1_assign/sim.py`(`imb` 시나리오 규칙), `analysis_v11/H1_assign/check_cell.py`·`make_v11_H1.py`(노트북 셀 점검·생성 방식). eval 스크립트는 import하면 맨 위에서 출력·계산을 돌리므로, 필요한 함수는 같은 코드로 옮겨 쓰거나 H1 `common.py`를 import한다(H1 `common.py`는 import 시 노트북을 읽기만 한다).

## 저장소
`/home/ubuntu/develop/jungwoo/cau/26_2/name-that-llm` (main, 모든 세션이 같은 체크아웃). 새 파일은 모두 `analysis_v11/H5_branch_balance/` 아래, 산출물(npz 등)은 `out/v11/H5/`(git 제외). **기존 파일은 고치거나 덮어쓰지 않는다** (`analysis_v10/`, `analysis_v4/`, `analysis_hard_pairs/`, `analysis_v11/H1_assign/` 등 다른 가설 폴더, `data/`, `name_that_llm_v10.ipynb`). 다른 가설(H1~H4) 세션의 파일은 건드리지 않는다.

## 할 일 (단계 A: 평가)
1. `analysis_v11/H5_branch_balance/h5_eval.py`: 설계 3장을 그대로 구현한다.
   - 입력: `analysis_v10/oof_v10.npz`(ng_logits, lora_logits, deb_logits, y, ids), `analysis_v4/oof_v4.npz`의 `fold`, `prompt_id`. 군집은 train 2,699 지문에 `topic_clusters`(거리 0.9)(또는 H1의 `fast_clusters` — 같은 분할인지 `same_partition`으로 확인하고 로그에 적음). 197묶음이 나와야 한다.
   - 보정: 분기마다 v10 온도로 L_k를 만든 뒤 fold마다 그 fold 행만으로 `log_softmax(sinkhorn_balance(L_k[행], ρ, n_iter, damping))`. 200행 미만이면 보정하지 않음. 보정된 L_k로 블렌드(ng 0.2 / lora 0.6 / deb 0.2)와 회사 게이트(게이트 LR 입력도 보정된 L_k, fold 밖 학습). 진단 D-nogate만 게이트 입력을 보정 전 L_k로.
   - 군: BASE, C1(ρ 0.35, 10회, damping 0.5, 세 분기), C2(ρ 1.0, 50회, damping 0.5, 세 분기), 진단 D-deb, D-nogate, D-all(2,699행 한 번에), D-ρ(0.5, 0.7).
   - 먼저 재현 점검(설계 3.6절) 세 가지를 찍고, 하나라도 어긋나면 `### H5 평가 실패: 재현 점검` 줄을 찍고 멈춘다.
   - 군마다: M2, M3, Δ(BASE 대비)와 bootstrap(프롬프트 150개 단위 1,000회, seed 0: 점 추정, 95% 구간, P(Δ>0)), fold별 Δ와 양수 fold 수, 게이트 뒤 예측이 바뀐 지문 수(고침/망침), 라벨별 recall 변화(게이트 뒤, |변화| ≥ 0.01).
   - Dev 표(평균 |예측 수 − 정답 수|, 예측 수 최소/최대): 분기 셋 보정 전·후, 블렌드, 게이트 뒤, M3 최종. 분기 단독 BA(M1) 보정 전·후. 보정 뒤 softmax 평균의 균등과의 최대 차이(C2 수렴 확인).
   - imb 진단(설계 3.5절): R 20, seed 0~19, BASE와 C1의 M2·M3 Δ 평균, 최소·최대, Δ>0 비율.
   - 마지막에 설계 4장 조건(M2 Δ ≥ +0.003, P ≥ 0.90, 양수 fold ≥ 4, 기각 조건 Δ ≤ 0 또는 P < 0.70)과 5장 후보 조건(M3 Δ ≥ 0, imb M2·M3 평균 Δ ≥ 0)을 하나씩 참/거짓으로 찍는다(판정 자체는 S2가 한다). 군별 최종 점수(M2, M3 점수 행렬)를 `out/v11/H5/scores.npz`에 저장.
   - 끝 표시 `### H5 평가 끝`. 실패 시 `### H5 평가 실패`.
2. `analysis_v11/H5_branch_balance/run_h5.sh`: `set -euo pipefail`, 시각 표시, `.venv/bin/python -I -W ignore analysis_v11/H5_branch_balance/h5_eval.py`, 실패 시 `### H5 평가 실패` (trap). 로그 `analysis_v11/H5_branch_balance/logs/h5_eval.log`.
3. 실행은 expq에 맡긴다(직접 돌리지 않는다. 몇 초짜리 import·문법 확인은 해도 된다): `.venv/bin/python tools/exp_queue/expq.py submit --file <json>` (필드는 `tools/exp_queue/README.md`, PROTOCOL '## expq 요청' 절). kind `cpu`, `requester_name` "v11 실험 H5", **`requester_dispatch`에 네 dispatch id**, `cmd` "bash analysis_v11/H5_branch_balance/run_h5.sh", `log` 위 경로, `est_mem_gb` 3, `est_cores` 2, `outputs` ["out/v11/H5/scores.npz"], `done_marker` "### H5 평가 끝", `fail_marker` "### H5 평가 실패", `timeout_h` 1. 큐 반영 확인은 PROTOCOL '## S3의 큐 반영 확인'의 expq 1~4번을 그대로 한다(기다릴 때는 백그라운드 명령, 메일 폴링 금지). Colab은 쓰지 않는다(필요해지면 S4 `ctx_ea59e09f0ee3`에 보내고 `out/orchestration/requests.md`에 기록하는 규칙을 따른다).
4. 결과 수집: `analysis_v11/H5_branch_balance/result.md`에 표로 요약(숫자는 로그에서 그대로, 추측에는 "(추정)", 존댓말·짧은 문장·표).
5. 커밋: 자기 파일만(`h5_eval.py`, `run_h5.sh`, `logs/h5_eval.log`, `result.md`. design.md·spec_S3.md는 S2 파일이라 커밋하지 않는다). `git add <경로들>` 뒤 `git commit -m ... -- <경로들>`, 푸시 전 `git pull --ff-only --rebase=false`(실패하면 `git pull --rebase` 후 다시). 커밋 메시지 한국어, 끝에 `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`. `EXPERIMENTS.md`는 S2가 쓴다.
6. `worker_done`으로 보고한다(아래 '보고').

## 단계 B (S2가 따로 지시할 때만)
판정이 채택이고 설계 5장 후보 조건을 모두 통과하면 S2가 `send`로 단계 B를 맡긴다. 그 전에는 노트북·커널을 만들지 않는다. 단계 B 내용: `make_v11_H5.py`로 `name_that_llm_v11_H5.ipynb`(v10 + 분기별 보정 셀 하나, CFG에 `use_branch_balance` 등 키) 생성, OOF 점검(노트북 셀이 h5_eval의 C1과 같은 점수인지, H1 `check_cell.py` 방식), 비공개 커널 폴더 `analysis_v11/H5_branch_balance/kernel/`(`"is_private": true`, v10 가중치로 추론만). 커널 실행·push·제출은 하지 않는다.

## 승인 규칙 (PROTOCOL '승인' 절)
- 사용자 승인이 필요한 일은 기존 파일 삭제(이 구조가 만들지 않은 파일을 지우거나 통째로 덮어쓰기) 하나뿐이다. 이 실험에서는 하지 않는다. 필요해 보이면 S2에게 `ask`로 올린다.
- Kaggle 제출은 S1이 정한다(이 실험은 제출하지 않는다).
- expq 데몬이 멈춘 것 같으면 직접 띄우지 말고 S2에게 escalation으로 보고한다.

## 보고
- 중간 보고는 필요 없다. 질문은 `ORCA orchestration ask`, 막히면 `send --type escalation`.
- 끝나면 `worker_done`(--outcome succeeded; 실행이 실패해 결과가 없으면 failed). 본문은 한국어로 짧게: 재현 점검 결과, 군별 M2·M3와 Δ [95% 구간] P, 양수 fold 수, 분기별 Dev 보정 전·후, imb 진단 평균 Δ, 4장·5장 조건 참/거짓, 결과 파일 위치, expq 작업 id. 숫자에는 양의 이름과 정의를 붙인다.
- 하위 에이전트(Agent 도구)나 하위 워커는 쓰지 않는다.
