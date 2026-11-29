# S3 "v11 실험 H7": LoRA 분기 안에 v4 LoRA 섞기 (코딩 → expq 실행 → 결과 수집)

너는 S3 "v11 실험 H7" 세션이다. 상위는 S2 "실험 설계 H7"(dispatch ctx_22a87367c46d)다.

## 먼저 읽을 것
1. `out/orchestration/PROTOCOL.md`를 처음부터 끝까지 읽고 그대로 따른다. ORCA = `/home/ubuntu/.orca/cli/bin/orca`. `ORCA skills get orchestration`도 읽는다.
2. 설계 문서 `analysis_v11/H7_lora_mix/design.md`. **설계(섞는 방법, 군, 매개변수, 지표, 판정 기준)를 바꾸지 않는다.** 설계대로 할 수 없으면 바꾸기 전에 S2에게 `ORCA orchestration ask`로 묻는다.
3. 기존 코드(읽기만): `analysis_hard_pairs/ngram_source_balance_eval.py`(v10 블렌드·게이트 `gated()`, `best_t`, `lsm`, `boot()`. import하면 맨 위에서 계산을 돌리므로 같은 코드로 옮겨 쓴다), `analysis_v11/H1_assign/common.py`(import해서 씀: `fast_clusters`, `topic_clusters`, `center_by_cluster`, `sinkhorn_balance`, `base_lp`, `bas`, `same_partition`. import 시 노트북을 읽기만 한다), `analysis_v11/H1_assign/sim.py`(시나리오 규칙. import하면 실행되므로 같은 코드로 옮겨 쓴다. 난수 규칙 `default_rng([crc32(이름), seed])`를 바꾸지 않는다), `analysis_v11/H6_gamma_nc/sim_h6.py`·`gamma_cell.py`(시나리오를 옮겨 쓴 예, `G2`, `center_by_cluster_gamma` — `gamma_cell.py`는 import해도 된다), `analysis_v11/H1_assign/logs/sim.log`(재현 기준), `analysis_v11/H1_assign/check_cell.py`·`make_v11_H1.py`, `analysis_v11/H6_gamma_nc/make_v11_H6.py`·`check_cell.py`(단계 B 참고).

## 저장소
`/home/ubuntu/develop/jungwoo/cau/26_2/name-that-llm` (main, 모든 세션이 같은 체크아웃). 새 파일은 모두 `analysis_v11/H7_lora_mix/` 아래, 산출물(npz, csv)은 `out/v11/H7/`(git 제외). **기존 파일은 고치거나 덮어쓰지 않는다** (`analysis_v10/`, `analysis_v8/`, `analysis_v4/`, `analysis_hard_pairs/`, `analysis_v11/`의 다른 가설 폴더, `data/`, `name_that_llm_v10.ipynb`, `out/v11_H1/`). 다른 가설 세션의 파일은 건드리지 않는다.

## 할 일 (단계 A: 평가)
1. `analysis_v11/H7_lora_mix/h7_eval.py`: 설계 3장을 그대로 구현한다.
   - 입력: `analysis_v10/oof_v10.npz`(ng_logits, lora_logits = v9, deb_logits, y, ids), `analysis_v8/oof_v8.npz`의 `lora_logits`(= v4), `analysis_v4/oof_v4.npz`의 `fold`, `prompt_id`, `lora_oof`(재현 점검용).
   - 섞기(설계 3.1절): T9 = best_t(S9), T4 = best_t(S4), M_w = (1 − w)·lsm(S9, T9) + w·lsm(S4, T4). M_w를 v10의 `lora_logits` 자리에 넣고, 그 뒤는 v10 `gated()`와 같다(LoRA 온도 M_w에서 다시 고름, 블렌드 0.2/0.6/0.2, 회사 게이트 LR 입력 ng·lora·deb, fold 밖 학습). 함수 하나 `mix_lora(S9, S4, w)`로 두어 단계 B 노트북 셀과 같은 코드를 쓸 수 있게 한다.
   - 군: BASE(w 0), **C1(w 0.2)**, **N1**(fold k 밖 4개 fold에서 W = {0, 0.1, 0.2, 0.3, 0.4, 0.5} 중 M_w의 LoRA 단독 argmax BA 최고, 같으면 작은 w. 고른 w_k 다섯 개를 찍음), 진단 D-w(0.1, 0.3, 0.5, 1.0), D-raw(온도 없이 0.8·log_softmax(S9) + 0.2·log_softmax(S4)), D-gate2(C1 블렌드 그대로, 게이트 입력 ng·v9·v4·deb 넷).
   - 먼저 재현 점검(설계 3.5절) 1~6을 찍는다. 1~4번이나 6번이 어긋나면 `### H7 평가 실패: 재현 점검` 줄을 찍고 종료 코드 2로 멈춘다. 5번만 어긋나면 멈추지 말고 로그에 적는다.
   - 군마다(설계 3.3절): M1, Mb, M2, M3, T_lora, Δ(BASE 대비)와 bootstrap(프롬프트 150개 단위 1,000회, seed 0: 점 추정, 95% 구간, P(Δ>0)), fold별 Δ와 양수 fold 수, 게이트 뒤 예측이 바뀐 지문 수(고침/망침), 라벨별 recall 변화(게이트 뒤, |변화| ≥ 0.01), 회사 안 정확도(게이트 뒤, 회사 넷).
   - m 시나리오(설계 3.4절): BASE와 C1(그리고 N1)의 게이트 뒤 점수 G로 P 6개 + imb + m2, R 20(m18은 1). 후처리 T-v10(γ 0.5)과 T-G2. 시나리오마다 평균 Δ [최소, 최대] Δ>0 비율, P 평균 Δ̄. 반복별 값은 `out/v11/H7/sim_runs.csv`.
   - 마지막에 설계 4장 조건(C1 M2 Δ ≥ +0.003, P ≥ 0.90, 양수 fold ≥ 4, N1 M2 Δ > 0; 기각 조건 Δ ≤ 0 또는 P < 0.70)과 5장 후보 조건(M3 Δ ≥ 0, T-v10 P 평균 Δ̄ ≥ 0, T-v10 imb 평균 Δ ≥ −0.003)을 하나씩 숫자와 참/거짓으로 찍고, 4장 규칙에 따른 결론 후보 한 줄을 찍는다(판정 자체는 S2가 한다). 군별 게이트 뒤 점수 행렬과 M3 점수를 `out/v11/H7/scores.npz`에 저장.
   - 끝 표시 `### H7 평가 끝`. 예외로 끝나면 `### H7 평가 실패`.
   - 몇 초~수 분짜리 import·문법 점검과 작은 부분 실행(예: m 시나리오 없이 재현 점검만)은 직접 돌려도 된다. 본 실행은 expq로만.
2. `analysis_v11/H7_lora_mix/run_h7.sh`: `set -euo pipefail`, 시각 표시, `.venv/bin/python -I -W ignore analysis_v11/H7_lora_mix/h7_eval.py`, 실패 시 `### H7 평가 실패` (trap). 로그 `analysis_v11/H7_lora_mix/logs/h7_eval.log`.
3. 실행은 expq에 맡긴다: `.venv/bin/python tools/exp_queue/expq.py submit --file <json>` (필드는 `tools/exp_queue/README.md`, PROTOCOL '## expq 요청' 절). kind `cpu`, `title` "v11 H7 LoRA 섞기 평가", `requester_name` "v11 실험 H7", **`requester_dispatch`에 네 dispatch id**(S2 id가 아니라 네 것), `cmd` "bash analysis_v11/H7_lora_mix/run_h7.sh", `log` 위 경로, `est_mem_gb` 3, `est_cores` 2, `outputs` ["out/v11/H7/scores.npz", "out/v11/H7/sim_runs.csv"], `done_marker` "### H7 평가 끝", `fail_marker` "### H7 평가 실패", `timeout_h` 1. **큐 반영 확인은 PROTOCOL '## S3의 큐 반영 확인'의 expq 1~4번을 그대로 한다**(작업 id 기록, 1분 안에 `out/orchestration/cpu_queue.md` 줄 확인, running이면 `ps`와 로그 증가 확인, done 뒤 산출물 시각·끝 표시·Traceback 없음 확인. 기다릴 때는 백그라운드 명령, orca 메일 폴링 금지). Colab은 쓰지 않는다(필요해지면 S4 `ctx_ea59e09f0ee3`에 보내고 `out/orchestration/requests.md`에 한 줄 기록하는 PROTOCOL 규칙을 따른다).
4. 결과 수집: `analysis_v11/H7_lora_mix/result.md`에 표로 요약(숫자는 로그에서 그대로, 추측에는 "(추정)", 존댓말·짧은 문장·표).
5. 커밋: 자기 파일만(`h7_eval.py`, `run_h7.sh`, `logs/h7_eval.log`, `result.md`. design.md·spec_S3.md는 S2 파일이라 커밋하지 않는다). `git add <경로들>` 뒤 `git commit -m ... -- <경로들>`, 푸시 직전 `git pull --ff-only --rebase=false`(실패하면 `git pull --rebase` 후 다시). 커밋 메시지 한국어, 끝에 `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`. `EXPERIMENTS.md`는 S2가 쓴다.
6. `worker_done`으로 보고한다(아래 '보고').

## 단계 B (S2가 send로 따로 지시할 때만)
판정이 채택이고 설계 5장 후보 조건을 모두 통과하면 S2가 단계 B를 맡긴다. 그 전에는 노트북·커널을 만들지 않는다. 내용은 설계 6장: `make_v11_H7.py`로 `name_that_llm_v11_H7.ipynb` 생성(v10 + v4 LoRA 추론·섞기 셀, CFG `use_lora_mix`, `lora_mix_w` 등), `check_cell.py`로 노트북 셀 OOF 점검(C1과 게이트 뒤 예측 완전히 같음), 비공개 커널 폴더 `analysis_v11/H7_lora_mix/kernel/`(`"is_private": true`, `dataset_sources`에 `blkbeansoymilk/ntl-lora-weights-v4-echo-cv` 추가). **커널 실행·push·제출은 하지 않는다.** 노트북에서 GPU가 필요한 셀은 로컬에서 돌릴 수 없으니, 점검은 셀 코드를 OOF에 적용하는 방식(H1·H6 `check_cell.py`)으로 한다.

## 승인 규칙 (PROTOCOL '승인' 절)
- 사용자 승인이 필요한 일은 기존 파일 삭제(이 구조가 만들지 않은 파일을 지우거나 통째로 덮어쓰기) 하나뿐이다. 이 실험에서는 하지 않는다. 필요해 보이면 S2에게 `ask`로 올린다.
- Kaggle 제출·커널 실행은 S1이 정한다(이 실험은 하지 않는다).
- expq 데몬이 멈춘 것 같으면 직접 띄우지 말고 S2에게 escalation으로 보고한다.

## 보고
- 중간 보고는 필요 없다. 질문은 `ORCA orchestration ask`, 막히면 `send --type escalation`.
- 끝나면 `worker_done`(--outcome succeeded; 실행이 실패해 결과가 없으면 failed). 본문은 한국어로 짧게: 재현 점검 1~6 결과, 군별 M1·Mb·M2·M3와 M2 Δ [95% 구간] P, 양수 fold 수, N1의 w_k, m 시나리오 T-v10·T-G2 P 평균 Δ̄와 imb Δ, 4장·5장 조건 참/거짓, 결과 파일 위치, expq 작업 id. 숫자에는 양의 이름과 정의를 붙인다.
- 하위 에이전트(Agent 도구)나 하위 워커는 쓰지 않는다.
